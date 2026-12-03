import ast
import inspect
import json
import math
import os
import sys
import tempfile
from typing import List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from safetensors.torch import load_file as load_safetensors_file

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import (
    AsymmetricNextClauseHeadCUDA,
    MultiViewReconstructionHeadsCUDA,
)
from model.phase0_god_encoder_v4_cuda import (
    FixedMuveraSimHashPartitionerCUDA,
    FrozenSonarOnlineTeacherCUDA,
    HierarchicalGodEncoderV4CUDA,
    HierarchicalGodUnfolderV4CUDA,
)
from model.phase1_charencoder_v3_cuda import (
    HolographicCharEncoderV3CUDA,
    HolographicSlotPoolerV3CUDA,
    TinyCharEncoderV3CUDA,
)
from tools.extract_embeddings_sonar_cuda import (
    extract_sonar_and_muvera,
    get_extract_sonar_parser,
)
from training.core.char_tokenizer import CharTokenizer
from training.data.alignment_dataloader import validate_npz_archive
from training.losses.phase0_god_manifold_v4_loss import (
    GodManifoldV4LossWeights,
    ManifoldFIFOQueue,
    compute_god_v4_manifold_loss,
)
from training.losses.phase1_char_encoder_v2_loss import CharSubspaceAnchorHeadCUDA
from training.losses.phase1_char_encoder_v3_loss import (
    Phase1V3LossWeights,
    compute_phase1_v3_distill_loss,
    compute_role_swap_unfold_metrics,
    evaluate_phase1_v3_health,
)
from training.train_phase0_v4_cuda import save_phase0_v4_checkpoint
from training.train_phase1_v3_charencoder_cuda import (
    PHASE0_V4_TEACHER_ARTIFACTS,
    assert_colab_drive_mounted,
    get_phase1_v3_parser,
    load_frozen_phase0_v4_teacher,
    prune_old_phase1_v3_checkpoints,
    resolve_latest_phase1_v3_checkpoint,
    resolve_phase0_v4_teacher_checkpoint,
    run_phase1_v3_training,
    save_phase1_v3_checkpoint,
    sync_phase0_v4_best_if_newer,
)


def _get_test_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _MockSonarTokenizer:
    def __init__(self):
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.eos_token = "</s>"
        self.eos_token_id = 2
        self.src_lang = "zho_Hans"

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ):
        encoded = []
        for text in texts:
            ids = [10 + (ord(ch) % 240) for ch in str(text)][: max(1, max_length - 1)]
            ids.append(self.eos_token_id)
            encoded.append(ids)
        max_len = max(len(seq) for seq in encoded) if padding else len(encoded[0])
        input_ids = []
        attention_mask = []
        for seq in encoded:
            pad_n = max_len - len(seq)
            input_ids.append(seq + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(seq) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class _MockSonarEncoder(nn.Module):
    def __init__(self, vocab_size: int = 260, d_model: int = 1024):
        super().__init__()
        self.config = type("Cfg", (), {"d_model": d_model, "hidden_size": d_model})()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(512, d_model)
        self.proj = nn.Linear(d_model, d_model)
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, std=0.5)
            nn.init.normal_(self.pos_embed.weight, std=0.25)
            nn.init.orthogonal_(self.proj.weight)
            self.proj.bias.zero_()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.proj(self.embed(input_ids % self.embed.num_embeddings) + self.pos_embed(pos_ids))
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        return type("Out", (), {"last_hidden_state": h})()


def test_auto_masking_trailing_pad_and_sphere_norm():
    print("\n--- [Test 1] Auto-Masking, Trailing-<PAD> Invariance, All-<PAD> Safety & Sphere Norm ---")
    torch.manual_seed(8601)
    assert TinyCharEncoderV3CUDA is HolographicCharEncoderV3CUDA

    vocab_size = 512
    pad_id = 256
    z_dim = 128
    student = HolographicCharEncoderV3CUDA(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=4,
        n_layers=2,
        max_seq_len=64,
        z_dim=z_dim,
        d_sub=32,
        pad_token_id=pad_id,
        num_slots=16,
        slot_code_dim=32,
        num_pos_freqs=8,
        slot_attn_heads=4,
        sphere_scale=True,
    )
    student.eval()

    # Build batch with variable lengths AND an explicit all-<PAD> row (row 3)
    x_short = torch.full((4, 12), pad_id, dtype=torch.long)
    x_short[0, :8] = torch.tensor([258, 12, 35, 44, 71, 88, 95, 259])
    x_short[1, :5] = torch.tensor([258, 44, 71, 12, 259])
    x_short[2, :12] = torch.tensor([258, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 259])
    # x_short[3] remains all pad_id

    explicit_mask = (x_short != pad_id).float()

    with torch.no_grad():
        h_auto = student.encode_tokens(x_short, None)
        h_expl = student.encode_tokens(x_short, explicit_mask)
        assert float((h_auto - h_expl).abs().max().item()) == 0.0

        dual_auto = student.encode_dual(x_short, None, return_slot_info=True)
        dual_expl = student.encode_dual(x_short, explicit_mask, return_slot_info=True)
        for key in ("z_god", "s_pool", "h_sub", "slot_mass", "slot_pos", "slot_presence"):
            diff = float((dual_auto[key] - dual_expl[key]).abs().max().item())
            assert diff == 0.0, f"Auto vs explicit mask mismatch on {key}: {diff}"

        z_fwd = student(x_short)
        assert float((z_fwd - dual_auto["z_god"]).abs().max().item()) == 0.0

        # Trailing <PAD> invariance: pad L=12 -> L=32 with trailing pad_id
        x_long = torch.full((4, 32), pad_id, dtype=torch.long)
        x_long[:, :12] = x_short
        dual_long = student.encode_dual(x_long, None, return_slot_info=True)

        z_pad_diff = float((dual_auto["z_god"] - dual_long["z_god"]).abs().max().item())
        s_pad_diff = float((dual_auto["s_pool"] - dual_long["s_pool"]).abs().max().item())
        h_sub_diff = float((dual_auto["h_sub"] - dual_long["h_sub"][:, :12]).abs().max().item())
        assert z_pad_diff < 1e-5, f"Trailing-PAD z_god diff too large: {z_pad_diff:.2e}"
        assert s_pad_diff < 1e-5, f"Trailing-PAD s_pool diff too large: {s_pad_diff:.2e}"
        assert h_sub_diff < 1e-5, f"Trailing-PAD h_sub diff too large: {h_sub_diff:.2e}"

        # Exact zero on padded positions & all-PAD slot presence
        assert float(dual_long["h_sub"][:, 12:].abs().max().item()) == 0.0
        assert float(dual_auto["slot_mass"][3].abs().max().item()) == 0.0
        assert float(dual_auto["slot_presence"][3].abs().max().item()) == 0.0

        # Sphere norm == sqrt(z_dim)
        z_norms = dual_auto["z_god"].float().norm(dim=-1)
        expected_r = math.sqrt(float(z_dim))
        norm_err = float((z_norms - expected_r).abs().max().item())
        assert norm_err < 1e-3, f"Expected ||z_god||_2 == {expected_r:.4f}, max_err={norm_err:.2e}"

    # All-<PAD> row finite forward & backward across every parameter
    student.train()
    student.zero_grad(set_to_none=True)
    dual_tr = student.encode_dual(x_short)
    assert torch.isfinite(dual_tr["z_god"]).all()
    assert torch.isfinite(dual_tr["h_sub"]).all()
    loss_all = dual_tr["z_god"].pow(2).mean() + dual_tr["h_sub"].pow(2).mean()
    loss_all.backward()
    for name, param in student.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"

    print(
        f"  [OK] Auto-mask diff=0.0, trailing-PAD diff={z_pad_diff:.2e} (<1e-5), "
        f"sphere norm_err={norm_err:.2e}, all-<PAD> forward/backward strictly finite."
    )


def test_frozen_unfolder_zero_skip_and_grad_penetration():
    print("\n--- [Test 2] Strict Zero-Skip (#049) & Frozen Unfolder / Next-Head Gradient Penetration ---")
    torch.manual_seed(8602)

    z_dim = 128
    emb_dims = [64, 64, 128]
    partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=128, num_l1_bits=3, num_l2_bits=1, sketch_dim=32, seed=42
    )
    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=128)
    god_enc = HierarchicalGodEncoderV4CUDA(
        d_model=128, z_dim=z_dim, num_l1_buckets=8, num_l2_subbuckets=2, sketch_dim=32, slot_code_dim=32
    )
    god_unf = HierarchicalGodUnfolderV4CUDA(
        z_dim=z_dim, num_l1_buckets=8, num_l2_subbuckets=2, sketch_dim=32, hidden_dim=64, unmix_steps=2
    )
    next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim)

    # Strict #049 zero-skip signature check
    assert list(inspect.signature(god_unf.forward).parameters.keys()) == ["z_god"]
    assert list(inspect.signature(god_unf.unfold_level1).parameters.keys()) == ["z_god"]
    assert list(inspect.signature(god_unf.unfold_level2).parameters.keys()) == ["z_god", "s_l1"]

    # Freeze all teacher/unfolder/next-head modules and snapshot their parameters
    frozen_modules = [partitioner, fuser, god_enc, god_unf, next_head]
    frozen_snapshots = []
    for mod in frozen_modules:
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
            frozen_snapshots.append((p, p.detach().clone()))

    student = HolographicCharEncoderV3CUDA(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        n_layers=2,
        max_seq_len=32,
        z_dim=z_dim,
        d_sub=32,
        pad_token_id=0,
        num_slots=16,
        slot_code_dim=32,
    )
    char_anchor = CharSubspaceAnchorHeadCUDA(d_sub=32, vocab_size=256, chunk_tokens=32)

    tok = torch.randint(4, 250, (8, 10), dtype=torch.long)
    tok[:, 0] = 2
    tok[:, -2:] = 0
    mask = (tok != 0).float()
    seq_embs = torch.randn(8, 8, 128)
    seq_mask = torch.ones(8, 8)
    bt = partitioner(seq_embs, seq_mask)
    teacher_embs = [torch.randn(8, d) for d in emb_dims]
    with torch.no_grad():
        z_teacher = god_enc(fuser(teacher_embs), bucket_targets=bt)
    contig_pairs = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.long)

    # (a) Isolated unfolding-only loss must penetrate frozen god_unfolder_v4 -> holo_pooler & backbone
    student.zero_grad(set_to_none=True)
    w_unf_only = Phase1V3LossWeights(
        w_distill=0.0, w_rel=0.0, w_unfold_l1=1.5, w_unfold_l2=2.0, w_next=0.0, w_char_iso=0.0, w_char_id=0.0
    )
    loss_unf, _ = compute_phase1_v3_distill_loss(
        student=student,
        token_inputs=tok,
        attention_mask=mask,
        z_god_teacher=z_teacher,
        bucket_targets=bt,
        frozen_god_unfolder=god_unf,
        teacher_embs=teacher_embs,
        char_anchor_head=None,
        frozen_next_clause_head=None,
        contiguous_pairs=None,
        weights=w_unf_only,
        update_ema=False,
    )
    loss_unf.backward()
    for probe_name, probe_param in (
        ("tok_emb.weight", student.tok_emb.weight),
        ("layers.0.query_proj.weight", student.layers[0].query_proj.weight),
        ("holo_pooler.holo_dict", student.holo_pooler.holo_dict),
        ("holo_pooler.slot_queries", student.holo_pooler.slot_queries),
        ("holo_pooler.pos_mlp.0.weight", student.holo_pooler.pos_mlp[0].weight),
        ("holo_pooler.route_key_proj.weight", student.holo_pooler.route_key_proj.weight),
    ):
        assert probe_param.grad is not None, f"Missing unfolding grad on {probe_name}"
        assert torch.isfinite(probe_param.grad).all(), f"Non-finite unfolding grad on {probe_name}"
        assert float(probe_param.grad.abs().sum().item()) > 0.0, f"Zero unfolding grad on {probe_name}"

    # (b) Isolated next-clause continuity loss must penetrate frozen next_head -> student
    student.zero_grad(set_to_none=True)
    w_next_only = Phase1V3LossWeights(
        w_distill=0.0, w_rel=0.0, w_unfold_l1=0.0, w_unfold_l2=0.0, w_next=1.0, w_char_iso=0.0, w_char_id=0.0
    )
    loss_nxt, _ = compute_phase1_v3_distill_loss(
        student=student,
        token_inputs=tok,
        attention_mask=mask,
        z_god_teacher=z_teacher,
        bucket_targets=bt,
        frozen_god_unfolder=god_unf,
        frozen_next_clause_head=next_head,
        contiguous_pairs=contig_pairs,
        weights=w_next_only,
        update_ema=False,
    )
    loss_nxt.backward()
    assert student.holo_pooler.holo_dict.grad is not None
    assert float(student.holo_pooler.holo_dict.grad.abs().sum().item()) > 0.0

    # (c) Full 4-track loss + optimizer step -> student & char_subspace_proj get grads; frozen untouched
    opt = optim.AdamW(list(student.parameters()) + list(char_anchor.parameters()), lr=1e-3)
    opt.zero_grad(set_to_none=True)
    loss_full, metrics_full = compute_phase1_v3_distill_loss(
        student=student,
        token_inputs=tok,
        attention_mask=mask,
        z_god_teacher=z_teacher,
        bucket_targets=bt,
        frozen_god_unfolder=god_unf,
        teacher_embs=teacher_embs,
        char_anchor_head=char_anchor,
        frozen_next_clause_head=next_head,
        contiguous_pairs=contig_pairs,
        update_ema=True,
    )
    assert torch.isfinite(loss_full)
    loss_full.backward()
    assert student.char_subspace_proj.weight.grad is not None
    assert float(student.char_subspace_proj.weight.grad.abs().sum().item()) > 0.0
    opt.step()

    for p, snap in frozen_snapshots:
        assert p.grad is None, "Frozen teacher/unfolder/next_head parameter unexpectedly got a gradient!"
        assert torch.equal(p, snap), "Frozen teacher/unfolder/next_head parameter unexpectedly mutated!"

    expected_keys = {
        "loss_total", "loss_distill", "loss_rel", "loss_unfold_l1", "loss_unfold_l2",
        "loss_next", "loss_char_iso", "loss_char_id", "loss_ortho", "z_god_cos",
        "l1_gate_acc", "l1_active_cos", "l1_pos_mae", "l2_gate_acc", "l2_active_cos",
        "l2_pos_mae", "subspace_pc1_var_ratio", "subspace_participation_ratio",
        "subspace_char_top1_acc", "next_top1_acc", "next_fwd_vs_rev_acc",
    }
    assert expected_keys.issubset(set(metrics_full.keys()))
    print("  [OK] Zero-skip #049 signature, frozen unfolder/next-head grad penetration & immutability verified.")


def test_bf16_autocast_fp32_guards_and_grad_ckpt_chunked_ce():
    print("\n--- [Test 3] BF16 Autocast FP32 Guards (#072), Grad-Ckpt & Chunked Anchor CE Parity (#071) ---")
    torch.manual_seed(8603)

    z_dim = 128
    emb_dims = [64, 64, 128]
    partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=128, num_l1_bits=3, num_l2_bits=1, sketch_dim=32, seed=42
    )
    god_unf = HierarchicalGodUnfolderV4CUDA(
        z_dim=z_dim, num_l1_buckets=8, num_l2_subbuckets=2, sketch_dim=32, hidden_dim=64, unmix_steps=2
    ).eval()
    next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim).eval()
    for m in (god_unf, next_head):
        for p in m.parameters():
            p.requires_grad_(False)

    s_plain = HolographicCharEncoderV3CUDA(
        vocab_size=256, d_model=96, n_heads=4, n_layers=3, max_seq_len=32,
        z_dim=z_dim, d_sub=32, pad_token_id=0, num_slots=16, slot_code_dim=32,
    )
    s_ckpt = HolographicCharEncoderV3CUDA(
        vocab_size=256, d_model=96, n_heads=4, n_layers=3, max_seq_len=32,
        z_dim=z_dim, d_sub=32, pad_token_id=0, num_slots=16, slot_code_dim=32,
    )
    s_ckpt.load_state_dict(s_plain.state_dict())
    s_plain.set_gradient_checkpointing(False)
    s_ckpt.set_gradient_checkpointing(True)
    s_plain.train()
    s_ckpt.train()

    ah_full = CharSubspaceAnchorHeadCUDA(d_sub=32, vocab_size=256, chunk_tokens=4096)
    ah_chunk = CharSubspaceAnchorHeadCUDA(d_sub=32, vocab_size=256, chunk_tokens=16)
    ah_chunk.load_state_dict(ah_full.state_dict())

    tok = torch.randint(4, 250, (8, 12), dtype=torch.long)
    for b, vlen in enumerate((10, 8, 12, 9, 11, 7, 10, 9)):
        tok[b, 0] = 2
        tok[b, vlen - 1] = 3
        if vlen < 12:
            tok[b, vlen:] = 0
    mask = (tok != 0).float()
    z_t = F.normalize(torch.randn(8, z_dim), p=2, dim=-1) * math.sqrt(float(z_dim))
    bt = partitioner(torch.randn(8, 8, 128), torch.ones(8, 8))
    t_embs = [torch.randn(8, d) for d in emb_dims]
    contig_pairs = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.long)

    # (a) Exact parity: grad_checkpoint=False + chunk_tokens=4096 vs grad_checkpoint=True + chunk_tokens=16
    loss_plain, _ = compute_phase1_v3_distill_loss(
        student=s_plain, token_inputs=tok, attention_mask=mask, z_god_teacher=z_t,
        bucket_targets=bt, frozen_god_unfolder=god_unf, teacher_embs=t_embs,
        char_anchor_head=ah_full, frozen_next_clause_head=next_head,
        contiguous_pairs=contig_pairs, update_ema=False,
    )
    loss_ckpt, _ = compute_phase1_v3_distill_loss(
        student=s_ckpt, token_inputs=tok, attention_mask=mask, z_god_teacher=z_t,
        bucket_targets=bt, frozen_god_unfolder=god_unf, teacher_embs=t_embs,
        char_anchor_head=ah_chunk, frozen_next_clause_head=next_head,
        contiguous_pairs=contig_pairs, update_ema=False,
    )
    loss_diff = float((loss_plain - loss_ckpt).abs().item())
    assert loss_diff < 1e-5, f"Expected grad_ckpt + chunked CE loss parity < 1e-5, got {loss_diff:.2e}"

    loss_plain.backward()
    loss_ckpt.backward()

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(
        list(s_plain.named_parameters()) + list(ah_full.named_parameters()),
        list(s_ckpt.named_parameters()) + list(ah_chunk.named_parameters()),
    ):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        gd = float((p1.grad - p2.grad).abs().max().item())
        max_grad_diff = max(max_grad_diff, gd)
        assert gd < 1e-5, f"Grad mismatch on {n1}: {gd:.2e}"

    # (b) CPU BF16 autocast FP32 guards (#072: eigvalsh, loss dtype, finite grads, health eval)
    s_ckpt.zero_grad(set_to_none=True)
    ah_chunk.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        loss_bf16, metrics_bf16 = compute_phase1_v3_distill_loss(
            student=s_ckpt, token_inputs=tok, attention_mask=mask, z_god_teacher=z_t,
            bucket_targets=bt, frozen_god_unfolder=god_unf, teacher_embs=t_embs,
            char_anchor_head=ah_chunk, frozen_next_clause_head=next_head,
            contiguous_pairs=contig_pairs, update_ema=True,
        )
        assert loss_bf16.dtype == torch.float32, f"Expected float32 loss under bf16, got {loss_bf16.dtype}"
        assert torch.isfinite(loss_bf16)
        assert torch.isfinite(metrics_bf16["subspace_pc1_var_ratio"])
        assert torch.isfinite(metrics_bf16["subspace_participation_ratio"])

    loss_bf16.backward()
    for name, p in list(s_ckpt.named_parameters()) + list(ah_chunk.named_parameters()):
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite BF16 grad on {name}"

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        health_bf16 = evaluate_phase1_v3_health(
            student=s_ckpt, token_inputs=tok, attention_mask=mask, z_god_teacher=z_t,
            bucket_targets=bt, frozen_god_unfolder=god_unf, teacher_embs=t_embs,
            char_anchor_head=ah_chunk, frozen_next_clause_head=next_head,
            contiguous_pairs=contig_pairs,
        )
    assert math.isfinite(health_bf16["z_god_cos"])
    assert math.isfinite(health_bf16["subspace_participation_ratio"])
    assert health_bf16["masked_vs_auto_mask_max_diff"] == 0.0

    print(
        f"  [OK] Grad-ckpt + chunked CE max_grad_diff={max_grad_diff:.2e} (<1e-5); "
        f"CPU BF16 autocast loss=float32, eigvalsh & grads finite."
    )


def test_synthetic_holographic_convergence_and_role_swap():
    print("\n--- [Test 4] Synthetic Holographic Convergence, Role-Swap Position Flip & 32-D Subspace ---")
    torch.manual_seed(8604)
    np.random.seed(8604)
    device = _get_test_device()

    vocab_size = 64
    pad_id = 0
    bos_id = 2
    eos_id = 3
    seq_dim = 128
    d_model = 128
    z_dim = 128
    d_sub = 32
    emb_dims = [64, 64, seq_dim]

    # Deterministic distinct unit vector per token ID so swapping tokens keeps the SAME active
    # MUVERA leaves while flipping their relative intra-clause positions from ~0.18 to ~0.82.
    gen = torch.Generator(device="cpu").manual_seed(404)
    vocab_vecs = F.normalize(torch.randn(vocab_size, seq_dim, generator=gen), p=2, dim=-1)

    # 4 explicit role-swap pairs (8 sentences) + 16 diverse clauses = 24 clauses total
    raw_seqs: List[List[int]] = [
        # Pair 0: [A1, A2] verb [B1, B2] vs [B1, B2] verb [A1, A2]
        [bos_id, 10, 11, 12, 13, 14, eos_id],
        [bos_id, 13, 14, 12, 10, 11, eos_id],
        # Pair 1
        [bos_id, 15, 16, 17, 18, 19, eos_id],
        [bos_id, 18, 19, 17, 15, 16, eos_id],
        # Pair 2
        [bos_id, 20, 21, 22, 23, 24, eos_id],
        [bos_id, 23, 24, 22, 20, 21, eos_id],
        # Pair 3
        [bos_id, 25, 26, 27, 28, 29, eos_id],
        [bos_id, 28, 29, 27, 25, 26, eos_id],
    ]
    for s_idx in range(16):
        seq_len_i = 5 + (s_idx % 4)
        body = [30 + ((s_idx * 5 + j * 3) % 30) for j in range(seq_len_i)]
        raw_seqs.append([bos_id] + body + [eos_id])

    bsz = len(raw_seqs)
    max_len = max(len(s) for s in raw_seqs)
    token_inputs = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    seq_embs = torch.zeros((bsz, max_len, seq_dim), dtype=torch.float32)

    for b, seq in enumerate(raw_seqs):
        t_len = len(seq)
        token_inputs[b, :t_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[b, :t_len] = 1.0
        for pos_i, tid in enumerate(seq):
            seq_embs[b, pos_i] = vocab_vecs[tid]

    e_sonar = (
        seq_embs.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    ) * math.sqrt(float(seq_dim))
    e_sonar_u = F.normalize(e_sonar, p=2, dim=-1)
    teacher_embs_cpu = []
    for dim_m in emb_dims[:-1]:
        proj = torch.randn(seq_dim, dim_m, generator=gen) / math.sqrt(float(seq_dim))
        teacher_embs_cpu.append(F.normalize(e_sonar_u @ proj, p=2, dim=-1) * math.sqrt(float(dim_m)))
    teacher_embs_cpu.append(e_sonar)

    token_inputs = token_inputs.to(device)
    attention_mask = attention_mask.to(device)
    teacher_embs = [e.to(device) for e in teacher_embs_cpu]

    partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=seq_dim, num_l1_bits=3, num_l2_bits=1, sketch_dim=32, seed=42
    ).to(device)
    bucket_targets = partitioner(seq_embs.to(device), attention_mask)

    # Step 1: Warm up compact toy Phase 0 v4 teacher + unfolder
    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model).to(device)
    god_enc = HierarchicalGodEncoderV4CUDA(
        d_model=d_model, z_dim=z_dim, num_l1_buckets=8, num_l2_subbuckets=2,
        sketch_dim=32, slot_code_dim=32, sphere_scale=True,
    ).to(device)
    god_unf = HierarchicalGodUnfolderV4CUDA(
        z_dim=z_dim, num_l1_buckets=8, num_l2_subbuckets=2,
        sketch_dim=32, hidden_dim=64, unmix_steps=2,
    ).to(device)
    recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=z_dim, emb_dims=emb_dims).to(device)
    next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim).to(device)

    p0_params = (
        list(fuser.parameters())
        + list(god_enc.parameters())
        + list(god_unf.parameters())
        + list(recon_heads.parameters())
        + list(next_head.parameters())
    )
    p0_opt = optim.AdamW(p0_params, lr=3e-3, weight_decay=1e-4)
    p0_weights = GodManifoldV4LossWeights(
        w_recon=2.0, w_rel=1.5, w_cloud=0.5, w_iso=0.5, w_unif=0.2,
        w_unfold_l1=2.5, w_unfold_l2=3.0, w_fde_ip=0.3, w_momentum=0.1, w_next=0.2,
        modality_drop_prob=0.05, bucket_keep_prob_view_b=0.95,
    )
    p0_queue = ManifoldFIFOQueue(max_size=128)
    for _step in range(70):
        p0_opt.zero_grad(set_to_none=True)
        loss_p0, _, _ = compute_god_v4_manifold_loss(
            fuser=fuser, god_encoder=god_enc, god_unfolder=god_unf, recon_heads=recon_heads,
            teacher_embs=teacher_embs, bucket_targets=bucket_targets, next_clause_head=next_head,
            weights=p0_weights, manifold_queue=p0_queue, enqueue_to_queue=True,
        )
        loss_p0.backward()
        torch.nn.utils.clip_grad_norm_(p0_params, 1.0)
        p0_opt.step()

    # Freeze Phase 0 v4 teacher + unfolder + next_head completely
    for mod in (fuser, god_enc, god_unf, next_head):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

    with torch.no_grad():
        z_god_teacher = god_enc(fuser(teacher_embs), bucket_targets=bucket_targets).float()

    # Step 2: Train compact HolographicCharEncoderV3CUDA student
    student = HolographicCharEncoderV3CUDA(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2,
        max_seq_len=max_len,
        z_dim=z_dim,
        d_sub=d_sub,
        pad_token_id=pad_id,
        num_slots=16,
        slot_code_dim=32,
        num_pos_freqs=8,
        slot_attn_heads=4,
        sphere_scale=True,
    ).to(device)
    char_anchor = CharSubspaceAnchorHeadCUDA(d_sub=d_sub, vocab_size=vocab_size, chunk_tokens=128).to(
        device
    )

    stu_params = list(student.parameters()) + list(char_anchor.parameters())
    stu_opt = optim.AdamW(stu_params, lr=3e-3, weight_decay=1e-4)
    v3_weights = Phase1V3LossWeights(
        w_distill=2.5,
        w_rel=2.0,
        w_unfold_l1=1.5,
        w_unfold_l2=2.5,
        w_next=0.3,
        w_char_iso=2.0,
        w_char_id=1.5,
        ema_momentum=0.1,
    )
    contig_pairs = torch.tensor([[i, i + 1] for i in range(8, bsz - 1, 2)], dtype=torch.long, device=device)

    student.train()
    char_anchor.train()
    for step in range(1, 151):
        stu_opt.zero_grad(set_to_none=True)
        loss_s, _ = compute_phase1_v3_distill_loss(
            student=student,
            token_inputs=token_inputs,
            attention_mask=attention_mask,
            z_god_teacher=z_god_teacher,
            bucket_targets=bucket_targets,
            frozen_god_unfolder=god_unf,
            teacher_embs=teacher_embs,
            char_anchor_head=char_anchor,
            frozen_next_clause_head=next_head,
            contiguous_pairs=contig_pairs,
            weights=v3_weights,
            update_ema=True,
        )
        assert torch.isfinite(loss_s), f"Non-finite student loss at step {step}: {loss_s}"
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(stu_params, 1.0)
        stu_opt.step()

    swap_token_pairs = [
        (token_inputs[0 : 1, : len(raw_seqs[0])], token_inputs[1 : 2, : len(raw_seqs[1])]),
        (token_inputs[2 : 3, : len(raw_seqs[2])], token_inputs[3 : 4, : len(raw_seqs[3])]),
        (token_inputs[4 : 5, : len(raw_seqs[4])], token_inputs[5 : 6, : len(raw_seqs[5])]),
        (token_inputs[6 : 7, : len(raw_seqs[6])], token_inputs[7 : 8, : len(raw_seqs[7])]),
    ]
    health = evaluate_phase1_v3_health(
        student=student,
        token_inputs=token_inputs,
        attention_mask=attention_mask,
        z_god_teacher=z_god_teacher,
        bucket_targets=bucket_targets,
        frozen_god_unfolder=god_unf,
        teacher_embs=teacher_embs,
        char_anchor_head=char_anchor,
        frozen_next_clause_head=next_head,
        contiguous_pairs=contig_pairs,
        role_swap_token_pairs=swap_token_pairs,
    )

    print(
        f"  [150-Step Student Health] z_god_cos={health['z_god_cos']:.4f} | "
        f"l1_acc={health['l1_gate_acc']:.4f} | l2_acc={health['l2_gate_acc']:.4f} | "
        f"l2_pos_mae={health['l2_pos_mae']:.4f} | swap_max_dpos={health['role_swap_max_delta_pos']:.4f} | "
        f"pc1={health['subspace_pc1_var_ratio']:.4f} | pr={health['subspace_participation_ratio']:.2f} | "
        f"char_top1={health['subspace_char_top1_acc']:.4f}"
    )

    assert health["z_god_cos"] > 0.85, f"z_god_cos={health['z_god_cos']:.4f} <= 0.85"
    assert health["l1_gate_acc"] > 0.90, f"l1_gate_acc={health['l1_gate_acc']:.4f} <= 0.90"
    assert health["l2_gate_acc"] > 0.90, f"l2_gate_acc={health['l2_gate_acc']:.4f} <= 0.90"
    assert health["l2_pos_mae"] < 0.08, f"l2_pos_mae={health['l2_pos_mae']:.4f} >= 0.08"
    assert health["role_swap_max_delta_pos"] > 0.25, (
        f"role_swap_max_delta_pos={health['role_swap_max_delta_pos']:.4f} <= 0.25"
    )
    assert health["subspace_pc1_var_ratio"] < 0.15, (
        f"subspace_pc1_var_ratio={health['subspace_pc1_var_ratio']:.4f} >= 0.15"
    )
    assert health["subspace_participation_ratio"] > 18.0, (
        f"subspace_participation_ratio={health['subspace_participation_ratio']:.2f} <= 18.0"
    )
    assert health["subspace_char_top1_acc"] > 0.90, (
        f"subspace_char_top1_acc={health['subspace_char_top1_acc']:.4f} <= 0.90"
    )
    assert health["masked_vs_auto_mask_max_diff"] == 0.0

    print("  [OK] Synthetic holographic convergence, role-swap Δpos flip & 32-D subspace passed.")


def test_online_offline_trainer_resume_prune_and_teacher_sync():
    print("\n--- [Test 5] Teacher Sync, Online/Offline Trainer Smoke, Safetensors Parity, Resume & Prune ---")
    torch.manual_seed(8605)
    np.random.seed(8605)

    # Mount guard rejects unmounted /content/drive
    try:
        assert_colab_drive_mounted("/content/drive/MyDrive/hollyshit/p1_v3", mounts_file="/nonexistent")
        raise AssertionError("Expected RuntimeError for unmounted /content/drive path")
    except RuntimeError:
        pass

    base_models = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
    base_dims = [32, 64, 48, 40, 48]
    sonar_dim = 1024
    all_dims_6 = base_dims + [sonar_dim]
    d_model_t = 128
    z_dim_t = 128
    n_rows = 16
    sentences = [
        "猫追老鼠跑过客厅",
        "老鼠追猫躲进角落",
        "消防员救出老人离开火场",
        "老人救出消防员引发感动",
        "哥哥借给弟弟一本旧书",
        "弟弟借给哥哥一本旧书",
        "清晨咖啡香气飘进书房",
        "海浪拍打着古老的礁石",
        "程序员认真检查梯度范数",
        "秋风起时树叶纷纷飘落",
        "孩子们在操场上追逐风筝",
        "山间小溪清澈见底流淌",
        "列车穿越长长的隧道驶向北方",
        "古老图书馆保存着珍贵手稿",
        "星光点亮了漆黑的夜空",
        "微风轻拂湖面泛起阵阵涟漪",
    ]

    mock_sonar_tok = _MockSonarTokenizer()
    mock_sonar_enc = _MockSonarEncoder(vocab_size=260, d_model=sonar_dim)
    mock_sonar = FrozenSonarOnlineTeacherCUDA(
        encoder=mock_sonar_enc, tokenizer=mock_sonar_tok, max_seq_len=64, dtype=torch.float32
    )
    char_tok = CharTokenizer()

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Build mock Phase 0 v4 root with stale best (step=4840) vs fresh step_48000 (13 files)
        p0_root = os.path.join(tmp_dir, "p0_v4")
        fuser_t = SensoryFuserCUDA(emb_dims=all_dims_6, d_model=d_model_t)
        enc_t = HierarchicalGodEncoderV4CUDA(d_model=d_model_t, z_dim=z_dim_t, sphere_scale=True)
        unf_t = HierarchicalGodUnfolderV4CUDA(z_dim=z_dim_t)
        part_t = FixedMuveraSimHashPartitionerCUDA(seq_dim=sonar_dim, seed=42)
        recon_t = MultiViewReconstructionHeadsCUDA(z_dim=z_dim_t, emb_dims=all_dims_6)
        next_t = AsymmetricNextClauseHeadCUDA(z_dim=z_dim_t)

        class _DummyDL:
            def state_dict(self):
                return {"current_epoch": 2, "active_macro_idx_ptr": 12, "macro_chunk_indices": [0], "active_micro_ptr": 0, "seed_snapshot": 42}

        stale_step = save_phase0_v4_checkpoint(
            p0_root, "p0_v4_muvera_sonar", 4840, fuser_t, enc_t, unf_t, part_t,
            recon_heads=recon_t, next_clause_head=next_t, dataloader=_DummyDL(),
            args=get_phase1_v3_parser().parse_args([]),
        )
        best_dir = os.path.join(p0_root, "p0_v4_muvera_sonar_best")
        os.rename(stale_step, best_dir)
        # Drop optimizer.pt from best if any; save fresh step_48000
        step_48k = save_phase0_v4_checkpoint(
            p0_root, "p0_v4_muvera_sonar", 48000, fuser_t, enc_t, unf_t, part_t,
            recon_heads=recon_t, next_clause_head=next_t, dataloader=_DummyDL(),
            args=get_phase1_v3_parser().parse_args([]),
            health_metrics={"participation_ratio": 150.84, "l2_pos_mae": 0.009},
        )
        assert resolve_phase0_v4_teacher_checkpoint(p0_root) == step_48k

        synced = sync_phase0_v4_best_if_newer(p0_root, prefix="p0_v4_muvera_sonar")
        assert os.path.abspath(synced) == os.path.abspath(best_dir)
        for fn in PHASE0_V4_TEACHER_ARTIFACTS:
            assert os.path.isfile(os.path.join(best_dir, fn)), f"Missing synced artifact {fn}"
        assert not os.path.exists(os.path.join(best_dir, "optimizer.pt"))
        ms_best = torch.load(os.path.join(best_dir, "manifold_stats.pt"), map_location="cpu", weights_only=False)
        assert int(ms_best["global_step"]) == 48000

        loaded_teacher = load_frozen_phase0_v4_teacher(p0_root, device=torch.device("cpu"))
        assert loaded_teacher["global_step"] == 48000
        for mk in ("fuser", "god_encoder_v4", "god_unfolder_v4", "next_clause_head"):
            assert loaded_teacher[mk] is not None
            assert all(not p.requires_grad for p in loaded_teacher[mk].parameters())

        # 2. Prepare synthetic Parquet + 5 base .npz chunks + offline SONAR/MUVERA 2D .npz chunks
        parquet_path = os.path.join(tmp_dir, "clauses.parquet")
        pd.DataFrame({"chunks": [sentences[:8], sentences[8:]]}).to_parquet(parquet_path)

        data_dir = os.path.join(tmp_dir, "embs")
        os.makedirs(data_dir, exist_ok=True)
        patterns = {
            "bge": "bge_m3/bge_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "qwen": "gte_qwen/gte_qwen2_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "xiaobu": "xiaobu/xiaobu_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "youtu": "youtu/youtu_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "conan_v1": "conan/conan_v1_embeddings_chunk_{start:07d}_{end:07d}.npz",
        }
        rng = np.random.default_rng(86)
        for m_name, dim in zip(base_models, base_dims):
            rel = patterns[m_name].format(start=0, end=n_rows)
            p = os.path.join(data_dir, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(p, features=rng.standard_normal((n_rows, dim)).astype(np.float16))

        ext_args = get_extract_sonar_parser().parse_args([
            "--parquet_path", parquet_path,
            "--out_dir", data_dir,
            "--batch_size", "8",
            "--chunk_size", str(n_rows),
            "--extract_muvera",
        ])
        ext_res = extract_sonar_and_muvera(ext_args, teacher=mock_sonar)
        assert ext_res["written_rows"] == n_rows
        muvera_npz = os.path.join(data_dir, f"sonar_muvera/sonar_muvera_chunk_0000000_{n_rows:07d}.npz")
        assert validate_npz_archive(muvera_npz) == ((n_rows, 2112), "float16")

        # 3. Online trainer smoke test + auto-resume (2 steps -> resume -> 4 steps)
        cfg_online = os.path.join(tmp_dir, "ds_online.json")
        with open(cfg_online, "w", encoding="utf-8") as f:
            json.dump({
                "default_source": "local",
                "base_models": base_models,
                "chunk_name_patterns": patterns,
                "emb_dims": base_dims,
                "parquet_path": parquet_path,
            }, f)

        out_online = os.path.join(tmp_dir, "ckpt_p1_v3_online")
        p3 = get_phase1_v3_parser()
        args_online_1 = p3.parse_args([
            "--teacher_ckpt", p0_root,
            "--sonar_mode", "online",
            "--sonar_batch_size", "4",
            "--config_file", cfg_online,
            "--data_source", "local",
            "--data_dir", data_dir,
            "--parquet_path", parquet_path,
            "--out_dir", out_online,
            "--batch_size", "8",
            "--chunk_size", str(n_rows),
            "--epochs", "3",
            "--max_steps", "2",
            "--student_d_model", "64",
            "--student_n_heads", "4",
            "--student_n_layers", "2",
            "--student_d_sub", "16",
            "--num_slots", "16",
            "--slot_code_dim", "32",
            "--log_steps", "1",
            "--eval_steps", "2",
            "--save_steps", "2",
            "--no-auto_resume",
            "--no-prefetch",
        ])
        res_on_1 = run_phase1_v3_training(args_online_1, sonar_teacher=mock_sonar, tokenizer_override=char_tok)
        assert res_on_1["global_step"] == 2
        assert os.path.isdir(res_on_1["final_dir"])
        assert "role_swap_max_delta_pos" in res_on_1["last_health"]

        # Auto-resume from step 2 -> step 4
        args_online_2 = p3.parse_args([
            "--teacher_ckpt", p0_root,
            "--sonar_mode", "online",
            "--sonar_batch_size", "4",
            "--config_file", cfg_online,
            "--data_source", "local",
            "--data_dir", data_dir,
            "--parquet_path", parquet_path,
            "--out_dir", out_online,
            "--batch_size", "8",
            "--chunk_size", str(n_rows),
            "--epochs", "3",
            "--max_steps", "4",
            "--student_d_model", "64",
            "--student_n_heads", "4",
            "--student_n_layers", "2",
            "--student_d_sub", "16",
            "--num_slots", "16",
            "--slot_code_dim", "32",
            "--log_steps", "2",
            "--eval_steps", "4",
            "--save_steps", "2",
            "--auto_resume",
            "--no-prefetch",
        ])
        res_on_2 = run_phase1_v3_training(args_online_2, sonar_teacher=mock_sonar, tokenizer_override=char_tok)
        assert res_on_2["global_step"] == 4

        # 4. Offline trainer smoke test (7 routes incl. packed 2D (N, 2112) sonar_muvera) + safetensors parity
        patterns_v4 = dict(patterns)
        patterns_v4["sonar"] = "sonar/sonar_embeddings_chunk_{start:07d}_{end:07d}.npz"
        patterns_v4["sonar_muvera"] = "sonar_muvera/sonar_muvera_chunk_{start:07d}_{end:07d}.npz"
        cfg_offline = os.path.join(tmp_dir, "ds_offline.json")
        with open(cfg_offline, "w", encoding="utf-8") as f:
            json.dump({
                "default_source": "local",
                "base_models": base_models + ["sonar", "sonar_muvera"],
                "chunk_name_patterns": patterns_v4,
                "emb_dims": all_dims_6,
                "muvera_route": "sonar_muvera",
                "muvera_packed_dim": 2112,
                "parquet_path": parquet_path,
            }, f)

        out_offline = os.path.join(tmp_dir, "ckpt_p1_v3_offline")
        args_offline = p3.parse_args([
            "--teacher_ckpt", p0_root,
            "--sonar_mode", "offline",
            "--config_file", cfg_offline,
            "--data_source", "local",
            "--data_dir", data_dir,
            "--parquet_path", parquet_path,
            "--out_dir", out_offline,
            "--batch_size", "8",
            "--chunk_size", str(n_rows),
            "--epochs", "1",
            "--max_steps", "2",
            "--student_d_model", "64",
            "--student_n_heads", "4",
            "--student_n_layers", "2",
            "--student_d_sub", "16",
            "--num_slots", "16",
            "--slot_code_dim", "32",
            "--log_steps", "1",
            "--eval_steps", "2",
            "--save_steps", "2",
            "--no-auto_resume",
            "--no-prefetch",
        ])
        res_off = run_phase1_v3_training(args_offline, tokenizer_override=char_tok)
        assert res_off["global_step"] == 2
        off_ckpt = res_off["final_dir"]

        for fn in (
            "phase1_v3_charencoder.safetensors",
            "phase1_charencoder.safetensors",
            "student.safetensors",
            "student.pt",
            "char_anchor_head.pt",
            "char_subspace_stats.pt",
            "dataloader.json",
            "training_args.json",
            "optimizer.pt",
        ):
            fp = os.path.join(off_ckpt, fn)
            assert os.path.isfile(fp) and os.path.getsize(fp) > 0, f"Missing {fn}"

        stats_obj = torch.load(os.path.join(off_ckpt, "char_subspace_stats.pt"), map_location="cpu", weights_only=False)
        assert stats_obj["version"] == 3
        assert stats_obj["arch_config"]["version"] == 3
        assert stats_obj["z_dim"] == z_dim_t

        # Exact reload parity (< 1e-6) from safetensors
        orig_student = res_off["student"].eval()
        dev_ref = next(orig_student.parameters()).device
        reloaded = HolographicCharEncoderV3CUDA(
            vocab_size=char_tok.vocab_size, d_model=64, n_heads=4, n_layers=2,
            max_seq_len=256, z_dim=z_dim_t, d_sub=16, pad_token_id=char_tok.pad_token_id,
            num_slots=16, slot_code_dim=32,
        ).to(dev_ref).eval()
        reloaded.load_state_dict(
            load_safetensors_file(os.path.join(off_ckpt, "phase1_v3_charencoder.safetensors")),
            strict=True,
        )
        sample_ids = torch.tensor(
            [char_tok.encode("猫追老鼠", add_special_tokens=True) + [char_tok.pad_token_id] * 4],
            dtype=torch.long,
            device=dev_ref,
        )
        with torch.no_grad():
            d_orig = orig_student.encode_dual(sample_ids)
            d_re = reloaded.encode_dual(sample_ids)
        z_diff = float((d_orig["z_god"] - d_re["z_god"]).abs().max().item())
        h_diff = float((d_orig["h_sub"] - d_re["h_sub"]).abs().max().item())
        assert max(z_diff, h_diff) < 1e-6, f"Safetensors reload diff too large: {max(z_diff, h_diff):.2e}"

        # 5. Rolling prune & emergency tie-breaking
        prune_root = os.path.join(tmp_dir, "ckpt_prune")
        prefix = "charencoder_pt_v3"
        p100 = save_phase1_v3_checkpoint(prune_root, prefix, 100, orig_student)
        p200 = save_phase1_v3_checkpoint(prune_root, prefix, 200, orig_student)
        p300 = save_phase1_v3_checkpoint(prune_root, prefix, 300, orig_student)
        pe350 = save_phase1_v3_checkpoint(prune_root, prefix, 350, orig_student, is_emergency=True)
        assert resolve_latest_phase1_v3_checkpoint(prune_root, prefix) == pe350
        p400 = save_phase1_v3_checkpoint(prune_root, prefix, 400, orig_student)

        removed = prune_old_phase1_v3_checkpoints(prune_root, prefix, keep_last=2)
        assert set(removed) == {p100, p200, pe350}
        assert resolve_latest_phase1_v3_checkpoint(prune_root, prefix) == p400

        pe450 = save_phase1_v3_checkpoint(prune_root, prefix, 450, orig_student, is_emergency=True)
        assert resolve_latest_phase1_v3_checkpoint(prune_root, prefix) == pe450
        p450 = save_phase1_v3_checkpoint(prune_root, prefix, 450, orig_student)
        assert resolve_latest_phase1_v3_checkpoint(prune_root, prefix) == p450

    print(
        f"  [OK] Teacher sync (48000 -> best), online+resume (step 2->4), offline 7-route, "
        f"safetensors parity ({max(z_diff, h_diff):.2e}), and prune/tie-breaker passed."
    )


def test_colab_notebook_v3_structure_and_ast():
    print("\n--- [Test 6] Colab Notebook HollyShit_Phase1_v3.ipynb Structure, Markers & Python AST ---")
    nb_path = os.path.join(PROJECT_ROOT, "notebooks", "HollyShit_Phase1_v3.ipynb")
    assert os.path.isfile(nb_path), f"Missing notebook: {nb_path}"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    assert nb.get("nbformat") == 4
    assert len(nb["cells"]) == 8
    assert nb["cells"][0]["cell_type"] == "markdown"
    for idx in range(1, 8):
        assert nb["cells"][idx]["cell_type"] == "code", f"Cell {idx} must be code"

    meta = nb.get("metadata", {})
    assert meta.get("accelerator") == "GPU"
    assert meta.get("colab", {}).get("machine_shape") == "hm"
    assert meta.get("colab", {}).get("gpuType") == "L4"

    joined_all = "\n".join("".join(c["source"]) for c in nb["cells"])
    required_markers = [
        "os.path.ismount('/content/drive')",
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
        "train_phase1_v3_charencoder_cuda.py",
        "sync_phase0_v4_best_if_newer",
        "resolve_phase0_v4_teacher_checkpoint",
        "ACTIVE_TEACHER_CKPT",
        "SONAR_MODE",
        "ACTIVE_CONFIG_FILE",
        "ACTIVE_PARQUET_PATH",
        "P1_V3_BATCH_SIZE",
        "P1_V3_SONAR_BATCH",
        "P1_V3_LR",
        "P1_V3_WARMUP",
        "--teacher_ckpt",
        "--sonar_batch_size",
        "--no-prefetch",
        "--eval_steps 200",
        "--save_steps 2000",
        "--keep_last_ckpts 3",
        "--auto_resume",
        "charencoder_pt_v3_best",
        "phase1_v3_charencoder.safetensors",
        "phase1_charencoder.safetensors",
        "role_swap_max_delta_pos",
        "drive.flush_and_unmount()",
        "if flush_ok:",
    ]
    for marker in required_markers:
        assert marker in joined_all, f"Missing marker in HollyShit_Phase1_v3.ipynb: {marker}"

    cell6_src = "".join(nb["cells"][6]["source"])
    assert cell6_src.index("assert os.path.ismount('/content/drive')") < cell6_src.index(
        "PYTORCH_CUDA_ALLOC_CONF"
    )
    assert cell6_src.index("PYTORCH_CUDA_ALLOC_CONF") < cell6_src.index("%cd /content/HollyShit")
    assert cell6_src.index("%cd /content/HollyShit") < cell6_src.index(
        "training/train_phase1_v3_charencoder_cuda.py"
    )

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        cleaned = []
        in_cont = False
        for line in cell["source"]:
            s = line.strip()
            if in_cont:
                cleaned.append("# " + line)
                if not s.endswith("\\"):
                    in_cont = False
            elif s.startswith(("!", "%")):
                cleaned.append("# " + line)
                if s.endswith("\\"):
                    in_cont = True
            else:
                cleaned.append(line)

        fixed = []
        lines = "".join(cleaned).splitlines()
        for l_idx, l in enumerate(lines):
            fixed.append(l)
            if not l.strip().startswith("#") and l.strip().endswith(":"):
                has_body = False
                for nxt in lines[l_idx + 1 :]:
                    if not nxt.strip() or nxt.strip().startswith("#"):
                        continue
                    if len(nxt) - len(nxt.lstrip()) > len(l) - len(l.lstrip()):
                        has_body = True
                    break
                if not has_body:
                    indent = len(l) - len(l.lstrip()) + 4
                    fixed.append(" " * indent + "pass")

        ast.parse("\n".join(fixed), filename=f"<HollyShit_Phase1_v3_cell_{idx}>")

    print("  [OK] HollyShit_Phase1_v3.ipynb 8-cell structure, Cell 6 ordering & AST verified.")


if __name__ == "__main__":
    test_auto_masking_trailing_pad_and_sphere_norm()
    test_frozen_unfolder_zero_skip_and_grad_penetration()
    test_bf16_autocast_fp32_guards_and_grad_ckpt_chunked_ce()
    test_synthetic_holographic_convergence_and_role_swap()
    test_online_offline_trainer_resume_prune_and_teacher_sync()
    test_colab_notebook_v3_structure_and_ast()
    print("\n✅ ALL PHASE 1 V3 HOLOGRAPHIC DUAL-HEAD CHARENCODER TESTS PASSED!")
