import ast
import inspect
import json
import math
import os
import sys
import tempfile
from typing import Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
from tools.extract_embeddings_sonar_cuda import (
    extract_sonar_and_muvera,
    get_extract_sonar_parser,
)
from training.data.alignment_dataloader import validate_npz_archive
from training.losses.phase0_god_manifold_v4_loss import (
    GodManifoldV4LossWeights,
    ManifoldFIFOQueue,
    compute_god_v4_manifold_loss,
    evaluate_god_v4_health,
)
from training.train_phase0_v4_cuda import (
    assert_colab_drive_mounted,
    build_phase0_v4_dataloader,
    encode_sonar_and_muvera_microbatched,
    get_phase0_v4_parser,
    load_phase0_v4_checkpoint,
    prune_old_phase0_v4_checkpoints,
    resolve_latest_phase0_v4_checkpoint,
    resolve_or_fetch_parquet_path,
    run_phase0_v4_training,
    save_phase0_v4_checkpoint,
)


def _get_test_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _MockCharTokenizer:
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


def test_simhash_ortho_and_2d_npz_roundtrip():
    print("\n--- [Test 1] SimHash Orthonormality, Empty/Zero Safety & 2D .npz Round-Trip ---")
    torch.manual_seed(42)
    partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=1024, num_l1_bits=4, num_l2_bits=1, sketch_dim=64, seed=42
    )
    assert partitioner.packed_2d_dim == 2112

    h_mat = partitioner.hyperplanes
    assert h_mat.shape == (5, 1024)
    h_err = (h_mat @ h_mat.T - torch.eye(5)).abs().max().item()
    assert h_err < 1e-5, f"Expected H @ H.T == I_5 (<1e-5), got max_err={h_err:.2e}"

    p_unscaled = partitioner.sketch_proj / math.sqrt(1024.0 / 64.0)
    assert p_unscaled.shape == (64, 1024)
    p_err = (p_unscaled @ p_unscaled.T - torch.eye(64)).abs().max().item()
    assert p_err < 1e-5, f"Expected P @ P.T == I_64 (<1e-5), got max_err={p_err:.2e}"

    # Non-empty variable-length sequence round-trip
    bsz, seq_len = 8, 18
    seq_embs = torch.randn(bsz, seq_len, 1024) * 0.5
    mask = torch.ones(bsz, seq_len)
    mask[0, 5:] = 0.0
    mask[1, 1:] = 0.0
    mask[2, :] = 0.0  # empty attention_mask row
    seq_embs[3] = 0.0  # all-zero embedding row

    direct = partitioner(seq_embs, mask)
    packed_f32 = partitioner.pack_to_2d(seq_embs, mask)
    assert packed_f32.shape == (bsz, 2112)
    assert torch.isfinite(packed_f32).all()

    # Empty & all-zero rows must have zero active buckets and zero NaNs
    assert direct.alpha_l1[2].sum().item() == 0.0
    assert direct.beta_l2[2].sum().item() == 0.0
    assert direct.alpha_l1[3].sum().item() == 0.0
    assert direct.beta_l2[3].sum().item() == 0.0

    unpacked_f32 = partitioner.unpack_from_2d(packed_f32)
    for field in ("alpha_l1", "c_l1", "pos_l1", "beta_l2", "u_l2", "pos_l2"):
        diff_f32 = (getattr(direct, field) - getattr(unpacked_f32, field)).abs().max().item()
        assert diff_f32 < 1e-6, f"FP32 round-trip diff on {field}: {diff_f32}"

    packed_f16 = packed_f32.half()
    unpacked_f16 = partitioner.unpack_from_2d(packed_f16)
    for field in ("alpha_l1", "c_l1", "pos_l1", "beta_l2", "u_l2", "pos_l2"):
        diff_f16 = (getattr(direct, field) - getattr(unpacked_f16, field)).abs().max().item()
        assert diff_f16 < 1e-3, f"FP16 round-trip diff on {field}: {diff_f16}"

    with tempfile.TemporaryDirectory() as tmp_dir:
        npz_path = os.path.join(tmp_dir, "sonar_muvera_chunk_0000000_0000008.npz")
        np.savez_compressed(npz_path, features=packed_f16.numpy())
        shape, dtype_str = validate_npz_archive(npz_path)
        assert shape == (bsz, 2112), f"Unexpected 2D npz shape: {shape}"
        assert dtype_str == "float16", f"Unexpected 2D npz dtype: {dtype_str}"

    print(
        f"  [OK] H ortho max_err={h_err:.2e}, P ortho max_err={p_err:.2e}, "
        f"2D .npz round-trip validated (shape=({bsz}, 2112), float16)."
    )


def test_role_swap_separation():
    print("\n--- [Test 2] Role-Swap Separation & All-Zero Encoder/Unfolder Safety ---")
    torch.manual_seed(123)
    device = _get_test_device()
    seq_dim = 1024
    z_dim = 1024

    partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=seq_dim, num_l1_bits=4, num_l2_bits=1, sketch_dim=64, seed=42
    ).to(device)
    god_encoder = HierarchicalGodEncoderV4CUDA(
        d_model=seq_dim, z_dim=z_dim, sphere_scale=True
    ).to(device)
    god_unfolder = HierarchicalGodUnfolderV4CUDA(z_dim=z_dim).to(device)

    # Build deterministic distinct character embeddings
    chars = list("猫追老鼠今天下大雨")
    gen = torch.Generator(device="cpu").manual_seed(999)
    char_vecs = {
        ch: F.normalize(torch.randn(seq_dim, generator=gen), p=2, dim=-1) for ch in chars
    }

    def encode_phrase(text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        embs = torch.stack([char_vecs[ch] for ch in text], dim=0).unsqueeze(0).to(device)
        mask = torch.ones((1, len(text)), device=device)
        targets = partitioner(embs, mask)
        f_global = embs.mean(dim=1)  # Bag-of-words mean identical for swapped order!
        z = god_encoder(f_global, bucket_targets=targets)
        return z.squeeze(0), targets

    with torch.no_grad():
        z_cat_chases_mouse, _ = encode_phrase("猫追老鼠")
        z_mouse_chases_cat, _ = encode_phrase("老鼠追猫")
        z_heavy_rain, _ = encode_phrase("今天下大雨")

        cos_swap = float(
            F.cosine_similarity(z_cat_chases_mouse.unsqueeze(0), z_mouse_chases_cat.unsqueeze(0)).item()
        )
        cos_unrelated = float(
            F.cosine_similarity(z_cat_chases_mouse.unsqueeze(0), z_heavy_rain.unsqueeze(0)).item()
        )

    assert cos_swap < 0.96, f"Role-swap cos too high (BOW collapse): {cos_swap:.4f} >= 0.96"
    assert cos_swap > cos_unrelated, (
        f"Expected cos('猫追老鼠','老鼠追猫')={cos_swap:.4f} > cos('猫追老鼠','今天下大雨')={cos_unrelated:.4f}"
    )

    # Verify unfold_active returns sorted active buckets & empty/all-zero rows don't produce NaN in forward/backward
    active_list = god_unfolder.unfold_active(z_cat_chases_mouse, threshold=0.0)
    assert len(active_list) == 1
    l2_positions = [item["pos"] for item in active_list[0]["l2"]]
    assert l2_positions == sorted(l2_positions) and len(l2_positions) > 0

    zero_seq = torch.zeros((2, 6, seq_dim), device=device)
    zero_mask = torch.zeros((2, 6), device=device)
    zero_targets = partitioner(zero_seq, zero_mask)
    zero_f = torch.zeros((2, seq_dim), device=device, requires_grad=True)
    z_zero = god_encoder(zero_f, bucket_targets=zero_targets)
    unf_zero = god_unfolder(z_zero)
    loss_zero = z_zero.pow(2).mean() + unf_zero["gate_logits_l1"].pow(2).mean()
    loss_zero.backward()
    assert torch.isfinite(z_zero).all() and torch.isfinite(zero_f.grad).all()
    for p in list(god_encoder.parameters()) + list(god_unfolder.parameters()):
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    print(
        f"  [OK] cos('猫追老鼠','老鼠追猫')={cos_swap:.4f} < 0.96, "
        f"cos('猫追老鼠','今天下大雨')={cos_unrelated:.4f}; zero-row forward/backward NaN-free."
    )


def _build_synthetic_6teacher_and_muvera_batch(
    bsz: int,
    emb_dims: list[int],
    partitioner: FixedMuveraSimHashPartitionerCUDA,
    device: torch.device,
    seed: int = 42,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seq_len = 10
    seq_dim = partitioner.seq_dim

    # Rich full-rank ordered token sequences of varying valid lengths (4..10)
    base_dir = F.normalize(torch.randn(bsz, seq_dim, generator=gen), p=2, dim=-1)
    token_noise = F.normalize(torch.randn(bsz, seq_len, seq_dim, generator=gen), p=2, dim=-1)
    pos_waves = torch.linspace(0.0, 1.0, seq_len).view(1, seq_len, 1)
    seq_embs = F.normalize(
        0.70 * base_dir.unsqueeze(1) + 0.55 * token_noise + 0.35 * pos_waves * token_noise.roll(1, dims=1),
        p=2,
        dim=-1,
    )

    lengths = torch.randint(4, seq_len + 1, (bsz,), generator=gen)
    mask = torch.arange(seq_len).unsqueeze(0) < lengths.unsqueeze(1)
    mask_f = mask.float()
    seq_embs = seq_embs * mask_f.unsqueeze(-1)

    e_sonar = (seq_embs.sum(dim=1) / mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)) * math.sqrt(float(seq_dim))
    e_sonar_unit = F.normalize(e_sonar, p=2, dim=-1)

    teacher_embs = []
    for m_idx, dim_m in enumerate(emb_dims[:-1]):
        proj = torch.randn(seq_dim, dim_m, generator=gen) / math.sqrt(float(seq_dim))
        scale_m = math.sqrt(float(dim_m))
        teacher_embs.append((F.normalize(e_sonar_unit @ proj, p=2, dim=-1) * scale_m).to(device))
    teacher_embs.append(e_sonar.to(device))

    bucket_targets = partitioner(seq_embs.to(device), mask_f.to(device))
    return teacher_embs, bucket_targets


def test_zero_skip_and_40step_6teacher_convergence():
    print("\n--- [Test 3] Strict Zero-Skip (#049), 40-Step 6-Teacher Convergence & AMP Safety ---")
    torch.manual_seed(42)
    np.random.seed(42)
    device = _get_test_device()

    emb_dims = [1024, 3584, 1792, 2048, 1792, 1024]
    d_model = 1024
    z_dim = 1024
    bsz = 32

    partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=1024, num_l1_bits=4, num_l2_bits=1, sketch_dim=64, seed=42
    ).to(device)
    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model).to(device)
    god_encoder = HierarchicalGodEncoderV4CUDA(
        d_model=d_model, z_dim=z_dim, sphere_scale=True
    ).to(device)
    god_unfolder = HierarchicalGodUnfolderV4CUDA(z_dim=z_dim).to(device)
    recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=z_dim, emb_dims=emb_dims).to(device)
    next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim).to(device)

    # Strict Zero-Skip Rule (#049) signature assertions
    assert list(inspect.signature(god_unfolder.forward).parameters.keys()) == ["z_god"]
    assert list(inspect.signature(god_unfolder.unfold_level1).parameters.keys()) == ["z_god"]
    assert list(inspect.signature(god_unfolder.unfold_level2).parameters.keys()) == ["z_god", "s_l1"]

    teacher_embs, bucket_targets = _build_synthetic_6teacher_and_muvera_batch(
        bsz=bsz, emb_dims=emb_dims, partitioner=partitioner, device=device, seed=42
    )

    all_params = (
        list(fuser.parameters())
        + list(god_encoder.parameters())
        + list(god_unfolder.parameters())
        + list(recon_heads.parameters())
        + list(next_head.parameters())
    )
    optimizer = optim.AdamW(all_params, lr=2e-3, weight_decay=1e-4)
    manifold_queue = ManifoldFIFOQueue(max_size=256)
    weights = GodManifoldV4LossWeights(
        w_recon=2.5,
        w_rel=2.0,
        sonar_rel_boost=1.5,
        w_cloud=1.0,
        w_iso=1.0,
        w_unif=0.5,
        w_unfold_l1=2.0,
        w_unfold_l2=1.5,
        w_fde_ip=0.5,
        w_momentum=0.2,
        w_next=0.3,
        modality_drop_prob=0.10,
    )

    init_loss_val = None
    last_metrics = None
    for step in range(1, 41):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics, aux = compute_god_v4_manifold_loss(
            fuser=fuser,
            god_encoder=god_encoder,
            god_unfolder=god_unfolder,
            recon_heads=recon_heads,
            teacher_embs=teacher_embs,
            bucket_targets=bucket_targets,
            next_clause_head=next_head,
            weights=weights,
            manifold_queue=manifold_queue,
            enqueue_to_queue=(step >= 5),
        )
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
        if init_loss_val is None:
            init_loss_val = float(loss.item())
        loss.backward()
        for p in all_params:
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient at step {step}"
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()
        last_metrics = metrics

    final_loss_val = last_metrics["total_loss"]
    health = evaluate_god_v4_health(
        fuser=fuser,
        god_encoder=god_encoder,
        god_unfolder=god_unfolder,
        recon_heads=recon_heads,
        teacher_embs=teacher_embs,
        bucket_targets=bucket_targets,
        next_clause_head=next_head,
        z_eval_pool=manifold_queue.get(),
        modality_drop_prob=0.10,
    )

    with torch.no_grad():
        z_check = god_encoder(fuser(teacher_embs), bucket_targets=bucket_targets)
        assert torch.isfinite(z_check).all()
        z_norms = z_check.float().norm(dim=-1)
        expected_norm = math.sqrt(float(z_dim))
        norm_err = (z_norms - expected_norm).abs().max().item()
        assert norm_err <= 1e-3, f"Expected norm {expected_norm} +/- 1e-3, got max_err={norm_err:.4e}"

    print(
        f"  [40-Step Summary] init_loss={init_loss_val:.4f} -> final_loss={final_loss_val:.4f} | "
        f"l1_cos={health['l1_active_cos']:.4f} | l1_acc={health['l1_gate_acc']:.4f} | "
        f"l2_cos={health['l2_active_cos']:.4f} | l2_acc={health['l2_gate_acc']:.4f} | "
        f"recon_cos={health['mean_teacher_recon_cos']:.4f}"
    )

    assert final_loss_val < 0.45 * init_loss_val, (
        f"Expected final_loss ({final_loss_val:.4f}) < 0.45 * init_loss ({0.45 * init_loss_val:.4f})"
    )
    assert health["l1_active_cos"] > 0.88, f"Expected l1_active_cos > 0.88, got {health['l1_active_cos']:.4f}"
    assert health["l1_gate_acc"] > 0.92, f"Expected l1_gate_acc > 0.92, got {health['l1_gate_acc']:.4f}"
    assert health["l2_active_cos"] > 0.82, f"Expected l2_active_cos > 0.82, got {health['l2_active_cos']:.4f}"
    assert health["l2_gate_acc"] > 0.90, f"Expected l2_gate_acc > 0.90, got {health['l2_gate_acc']:.4f}"
    assert health["mean_teacher_recon_cos"] > 0.85, (
        f"Expected recon_cos_mean > 0.85, got {health['mean_teacher_recon_cos']:.4f}"
    )

    # AMP BF16 overflow safety check on CPU
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        teacher_cpu = [t.cpu() for t in teacher_embs]
        bt_cpu = bucket_targets.to(device="cpu")
        f_cpu = fuser.cpu()
        e_cpu = god_encoder.cpu()
        u_cpu = god_unfolder.cpu()
        r_cpu = recon_heads.cpu()
        n_cpu = next_head.cpu()
        loss_bf16, _, _ = compute_god_v4_manifold_loss(
            fuser=f_cpu,
            god_encoder=e_cpu,
            god_unfolder=u_cpu,
            recon_heads=r_cpu,
            teacher_embs=teacher_cpu,
            bucket_targets=bt_cpu,
            next_clause_head=n_cpu,
        )
    assert torch.isfinite(loss_bf16), f"Non-finite BF16 autocast loss: {loss_bf16}"
    print("  [OK] 40-step 6-teacher convergence, zero-skip rule, sphere norm & BF16 safety passed.")


def test_trainer_online_offline_smoke_and_checkpoint_parity():
    print("\n--- [Test 4] Extractor + Online/Offline Trainer Smoke Loop & Checkpoint Reload Parity ---")
    torch.manual_seed(7)
    np.random.seed(7)

    # Verify Colab mount guard safety check on unmounted /content/drive
    try:
        assert_colab_drive_mounted("/content/drive/MyDrive/hollyshit/p0_v4", mounts_file="/nonexistent")
        raise AssertionError("Expected RuntimeError for unmounted /content/drive path")
    except RuntimeError:
        pass

    base_models = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
    base_dims = [32, 64, 48, 40, 48]
    sonar_dim = 1024
    n_rows = 16
    sentences = [
        "猫追老鼠跑过客厅",
        "老鼠追猫躲进角落",
        "今天下大雨打雷了",
        "春风吹绿江南岸柳枝",
        "夜深人静月光洒满院子",
        "科学家在实验室调试激光器",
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

    mock_tokenizer = _MockCharTokenizer()
    mock_encoder = _MockSonarEncoder(vocab_size=260, d_model=sonar_dim)
    mock_teacher = FrozenSonarOnlineTeacherCUDA(
        encoder=mock_encoder, tokenizer=mock_tokenizer, max_seq_len=64, dtype=torch.float32
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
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
        rng = np.random.default_rng(11)
        for m_name, dim in zip(base_models, base_dims):
            rel = patterns[m_name].format(start=0, end=n_rows)
            p = os.path.join(data_dir, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(p, features=rng.standard_normal((n_rows, dim)).astype(np.float16))

        # 1. Run offline extractor (SONAR + MUVERA)
        ext_parser = get_extract_sonar_parser()
        ext_args = ext_parser.parse_args(
            [
                "--parquet_path",
                parquet_path,
                "--out_dir",
                data_dir,
                "--batch_size",
                "8",
                "--chunk_size",
                str(n_rows),
                "--extract_muvera",
            ]
        )
        ext_res = extract_sonar_and_muvera(ext_args, teacher=mock_teacher)
        assert ext_res["written_rows"] == n_rows
        sonar_npz = os.path.join(data_dir, f"sonar/sonar_embeddings_chunk_0000000_{n_rows:07d}.npz")
        muvera_npz = os.path.join(
            data_dir, f"sonar_muvera/sonar_muvera_chunk_0000000_{n_rows:07d}.npz"
        )
        assert validate_npz_archive(sonar_npz) == ((n_rows, sonar_dim), "float16")
        assert validate_npz_archive(muvera_npz) == ((n_rows, 2112), "float16")

        # 2. Online trainer smoke loop (5 base teachers + live mock SONAR)
        cfg_online = os.path.join(tmp_dir, "ds_online.json")
        with open(cfg_online, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "default_source": "local",
                    "base_models": base_models,
                    "chunk_name_patterns": patterns,
                    "emb_dims": base_dims,
                    "parquet_path": parquet_path,
                },
                f,
            )

        out_online = os.path.join(tmp_dir, "ckpt_online")
        p4 = get_phase0_v4_parser()
        args_online = p4.parse_args(
            [
                "--sonar_mode",
                "online",
                "--config_file",
                cfg_online,
                "--data_source",
                "local",
                "--data_dir",
                data_dir,
                "--parquet_path",
                parquet_path,
                "--out_dir",
                out_online,
                "--batch_size",
                "8",
                "--triplet_batch_size",
                "4",
                "--chunk_size",
                str(n_rows),
                "--epochs",
                "1",
                "--max_steps",
                "2",
                "--d_model",
                "128",
                "--z_dim",
                "128",
                "--log_steps",
                "1",
                "--eval_steps",
                "2",
                "--save_steps",
                "2",
                "--no-auto_resume",
                "--no-prefetch",
            ]
        )
        res_online = run_phase0_v4_training(args_online, sonar_teacher=mock_teacher)
        assert res_online["global_step"] == 2
        assert os.path.isdir(res_online["final_dir"])

        # Verify online mode fails loudly when text_chunks is empty
        empty_parquet = os.path.join(tmp_dir, "empty.parquet")
        pd.DataFrame({"chunks": pd.Series([], dtype="object")}).to_parquet(empty_parquet)
        args_empty = p4.parse_args(
            [
                "--sonar_mode",
                "online",
                "--config_file",
                cfg_online,
                "--data_source",
                "local",
                "--data_dir",
                data_dir,
                "--parquet_path",
                empty_parquet,
                "--out_dir",
                os.path.join(tmp_dir, "ckpt_empty"),
                "--no-auto_resume",
                "--no-prefetch",
            ]
        )
        try:
            run_phase0_v4_training(args_empty, sonar_teacher=mock_teacher)
            raise AssertionError("Expected RuntimeError when online text_chunks is empty")
        except RuntimeError:
            pass

        # 3. Offline trainer smoke loop (7 .npz routes including sonar + sonar_muvera) + exact reload parity
        patterns_v4 = dict(patterns)
        patterns_v4["sonar"] = "sonar/sonar_embeddings_chunk_{start:07d}_{end:07d}.npz"
        patterns_v4["sonar_muvera"] = "sonar_muvera/sonar_muvera_chunk_{start:07d}_{end:07d}.npz"
        cfg_offline = os.path.join(tmp_dir, "ds_offline.json")
        with open(cfg_offline, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "default_source": "local",
                    "base_models": base_models + ["sonar", "sonar_muvera"],
                    "chunk_name_patterns": patterns_v4,
                    "emb_dims": base_dims + [sonar_dim],
                    "muvera_route": "sonar_muvera",
                    "muvera_packed_dim": 2112,
                    "parquet_path": "/nonexistent/not_used_in_offline.parquet",
                },
                f,
            )

        out_offline = os.path.join(tmp_dir, "ckpt_offline")
        args_offline = p4.parse_args(
            [
                "--sonar_mode",
                "offline",
                "--config_file",
                cfg_offline,
                "--data_source",
                "local",
                "--data_dir",
                data_dir,
                "--out_dir",
                out_offline,
                "--batch_size",
                "8",
                "--triplet_batch_size",
                "4",
                "--chunk_size",
                str(n_rows),
                "--epochs",
                "1",
                "--max_steps",
                "2",
                "--d_model",
                "128",
                "--z_dim",
                "128",
                "--log_steps",
                "1",
                "--eval_steps",
                "2",
                "--save_steps",
                "2",
                "--no-auto_resume",
                "--no-prefetch",
            ]
        )
        res_offline = run_phase0_v4_training(args_offline)
        assert res_offline["global_step"] == 2
        ckpt_dir = res_offline["final_dir"]

        for expected_file in (
            "sense_fuser.pt",
            "sense_fuser.safetensors",
            "god_encoder_v4.pt",
            "god_encoder_v4.safetensors",
            "god_unfolder_v4.pt",
            "god_unfolder_v4.safetensors",
            "muvera_partitioner.pt",
            "muvera_partitioner.safetensors",
            "recon_heads.pt",
            "next_clause_head.pt",
            "optimizer.pt",
            "dataloader.json",
            "training_args.json",
            "manifold_stats.pt",
        ):
            assert os.path.isfile(os.path.join(ckpt_dir, expected_file)), f"Missing {expected_file}"

        # Exact reload parity (< 1e-6)
        all_dims_6 = base_dims + [sonar_dim]
        device_ref = next(res_offline["god_encoder_v4"].parameters()).device
        fuser_re = SensoryFuserCUDA(emb_dims=all_dims_6, d_model=128).to(device_ref)
        enc_re = HierarchicalGodEncoderV4CUDA(d_model=128, z_dim=128, sphere_scale=True).to(device_ref)
        unf_re = HierarchicalGodUnfolderV4CUDA(z_dim=128).to(device_ref)
        part_re = FixedMuveraSimHashPartitionerCUDA(seq_dim=sonar_dim, seed=42).to(device_ref)
        rec_re = MultiViewReconstructionHeadsCUDA(z_dim=128, emb_dims=all_dims_6).to(device_ref)
        next_re = AsymmetricNextClauseHeadCUDA(z_dim=128).to(device_ref)

        load_phase0_v4_checkpoint(
            ckpt_dir=ckpt_dir,
            fuser=fuser_re,
            god_encoder_v4=enc_re,
            god_unfolder_v4=unf_re,
            muvera_partitioner=part_re,
            recon_heads=rec_re,
            next_clause_head=next_re,
            device=device_ref,
        )

        test_embs = [torch.randn(4, d, device=device_ref) for d in all_dims_6]
        test_seq = torch.randn(4, 6, sonar_dim, device=device_ref)
        with torch.no_grad():
            bt_orig = res_offline["muvera_partitioner"](test_seq)
            bt_re = part_re(test_seq)
            z_orig = res_offline["god_encoder_v4"](res_offline["fuser"](test_embs), bt_orig)
            z_re = enc_re(fuser_re(test_embs), bt_re)
            u_orig = res_offline["god_unfolder_v4"](z_orig)
            u_re = unf_re(z_re)
            rec_orig = res_offline["recon_heads"](z_orig)
            rec_re_out = rec_re(z_re)
            next_orig = res_offline["next_clause_head"](z_orig)
            next_re_out = next_re(z_re)

        diffs = [
            (z_orig - z_re).abs().max().item(),
            (next_orig - next_re_out).abs().max().item(),
        ]
        for k in u_orig:
            diffs.append((u_orig[k] - u_re[k]).abs().max().item())
        for ro, rr in zip(rec_orig, rec_re_out):
            diffs.append((ro - rr).abs().max().item())

        max_diff = max(diffs)
        assert max_diff < 1e-6, f"Expected checkpoint reload parity < 1e-6, got max_diff={max_diff:.2e}"

    print(
        f"  [OK] Offline extractor, online/offline trainer smoke loops, and checkpoint reload parity "
        f"verified (max_diff={max_diff:.2e})."
    )


def test_colab_notebook_v4_and_microbatched_sonar_parity():
    print(
        "\n--- [Test 5] Colab Notebook v4, Micro-Batched SONAR Parity, "
        "Parquet Auto-Resolve & Checkpoint Pruning ---"
    )
    torch.manual_seed(17)
    np.random.seed(17)
    device = _get_test_device()

    sonar_dim = 1024
    mock_tokenizer = _MockCharTokenizer()
    mock_encoder = _MockSonarEncoder(vocab_size=260, d_model=sonar_dim)
    mock_teacher = FrozenSonarOnlineTeacherCUDA(
        encoder=mock_encoder, tokenizer=mock_tokenizer, max_seq_len=256, dtype=torch.float32
    ).to(device)
    partitioner = FixedMuveraSimHashPartitionerCUDA(seq_dim=sonar_dim, seed=42).to(device)

    # (a) Micro-batched SONAR + MUVERA parity on 11 variable-length clauses (~3 to ~120 chars) + empty input
    var_clauses = [
        "清晨风",
        "在星辰闪烁与海浪低语交替的漫长夜晚里，研究者们安静地校准每一束高灵敏度光学干涉信号，仔细记录流形几何曲率变化以及所有相邻子句之间跨越长程语境的连续语义演化轨迹，并将关键的层级全息投影误差收敛曲线完整地保存进安全可靠的分布式云盘检查点档案之中。",
        "春风吹绿江南岸的柳枝",
        "古老图书馆的木质长桌上整齐摆放着泛黄手稿，微弱灯光照亮了密密麻麻的批注与跨世纪流传下来的手绘几何拓扑草图。",
        "海浪拍礁石",
        "程序员深夜反复核对多模态教师对齐损失、对比关系矩阵以及双向全息解包器的残差迭代次数，确保高维超球面流形在高并发训练下依然保持稳定各向同性与非退化谱分布特性。",
        "实验室激光束精准穿过棱镜",
        "月光落窗前",
        "山谷深处清澈的溪水沿着青苔覆满的鹅卵石蜿蜒向下游奔流，穿过浓密竹林与安静的古村落，在清晨薄雾渐渐散去之际汇入宽阔而平静的镜湖，倒映出远方连绵起伏的雪峰轮廓与刚刚升起的金色朝阳。",
        "咖啡香气缓缓弥漫在整间安静的书房里，让人忍不住停下思绪望向窗外飘落的秋叶。",
        "当黎明前最后一缕微弱的蓝光掠过寂静无声的射电望远镜阵列时，值守工程师从容地归档了全部连续观测波形数据并准备迎接新一轮清晨校准任务。",
    ]
    assert len(var_clauses) == 11
    assert min(len(c) for c in var_clauses) == 3
    assert max(len(c) for c in var_clauses) >= 115

    e_mb, bt_mb = encode_sonar_and_muvera_microbatched(
        var_clauses,
        sonar_teacher=mock_teacher,
        partitioner=partitioner,
        device=device,
        sonar_batch_size=3,
    )
    e_full, bt_full = encode_sonar_and_muvera_microbatched(
        var_clauses,
        sonar_teacher=mock_teacher,
        partitioner=partitioner,
        device=device,
        sonar_batch_size=64,
    )
    assert not e_mb.is_inference() and not e_full.is_inference()
    assert e_mb.shape == (11, sonar_dim) and e_full.shape == (11, sonar_dim)

    bt_fields = ("alpha_l1", "c_l1", "pos_l1", "beta_l2", "u_l2", "pos_l2")
    diffs = [(e_mb - e_full).abs().max().item()]
    for field in bt_fields:
        t_mb = getattr(bt_mb, field)
        t_full = getattr(bt_full, field)
        assert not t_mb.is_inference() and not t_full.is_inference()
        assert t_mb.shape == t_full.shape
        diffs.append((t_mb - t_full).abs().max().item())
    sonar_mb_diff = max(diffs)
    assert sonar_mb_diff < 1e-6, f"Expected micro-batch parity < 1e-6, got {sonar_mb_diff:.2e}"

    e_empty, bt_empty = encode_sonar_and_muvera_microbatched(
        [],
        sonar_teacher=mock_teacher,
        partitioner=partitioner,
        device=device,
        sonar_batch_size=3,
    )
    assert e_empty.shape == (0, mock_teacher.hidden_size)
    for field in bt_fields:
        assert getattr(bt_empty, field).shape[0] == 0

    base_models = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
    base_dims = [32, 64, 48, 40, 48]
    patterns = {
        "bge": "bge_m3/bge_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "qwen": "gte_qwen/gte_qwen2_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "xiaobu": "xiaobu/xiaobu_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "youtu": "youtu/youtu_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "conan_v1": "conan/conan_v1_embeddings_chunk_{start:07d}_{end:07d}.npz",
    }
    sentences_16 = var_clauses + [
        "微风轻拂湖面泛起涟漪",
        "列车穿越山间隧道驶向远方",
        "科学家调试新型多波长激光雷达",
        "秋叶随风飘落铺满石板小路",
        "星光点亮了深邃宁静的夜空",
    ]
    n_rows = len(sentences_16)

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Mock Drive layout: <tmp>/mock_hollyshit/embs + <tmp>/mock_hollyshit/data/Basic_ZH/chunked_mixed_omni.parquet
        mock_drive_root = os.path.join(tmp_dir, "mock_hollyshit")
        mock_embs_dir = os.path.join(mock_drive_root, "embs")
        mock_parquet_path = os.path.join(
            mock_drive_root, "data", "Basic_ZH", "chunked_mixed_omni.parquet"
        )
        os.makedirs(mock_embs_dir, exist_ok=True)
        os.makedirs(os.path.dirname(mock_parquet_path), exist_ok=True)
        pd.DataFrame({"chunks": [sentences_16[:8], sentences_16[8:]]}).to_parquet(mock_parquet_path)

        rng = np.random.default_rng(29)
        for m_name, dim in zip(base_models, base_dims):
            rel = patterns[m_name].format(start=0, end=n_rows)
            p = os.path.join(mock_embs_dir, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(p, features=rng.standard_normal((n_rows, dim)).astype(np.float16))

        cfg_dir = os.path.join(tmp_dir, "configs")
        os.makedirs(cfg_dir, exist_ok=True)
        cfg_online_mb = os.path.join(cfg_dir, "ds_online_mb.json")
        ds_online_cfg = {
            "default_source": "gdrive",
            "base_models": base_models,
            "chunk_name_patterns": patterns,
            "emb_dims": base_dims,
            "gdrive_dir": mock_embs_dir,
            "parquet_path": "data/Basic_ZH/chunked_mixed_omni.parquet",
        }
        with open(cfg_online_mb, "w", encoding="utf-8") as f:
            json.dump(ds_online_cfg, f)

        p4 = get_phase0_v4_parser()
        cache_dir = os.path.join(tmp_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        # Online training smoke run with --sonar_batch_size 3
        out_online_mb = os.path.join(tmp_dir, "ckpt_online_mb")
        args_online_mb = p4.parse_args(
            [
                "--sonar_mode",
                "online",
                "--sonar_batch_size",
                "3",
                "--config_file",
                cfg_online_mb,
                "--data_source",
                "local",
                "--data_dir",
                mock_embs_dir,
                "--parquet_path",
                mock_parquet_path,
                "--out_dir",
                out_online_mb,
                "--batch_size",
                "8",
                "--triplet_batch_size",
                "4",
                "--chunk_size",
                str(n_rows),
                "--epochs",
                "1",
                "--max_steps",
                "2",
                "--d_model",
                "128",
                "--z_dim",
                "128",
                "--log_steps",
                "1",
                "--eval_steps",
                "2",
                "--save_steps",
                "2",
                "--no-auto_resume",
                "--no-prefetch",
            ]
        )
        res_online_mb = run_phase0_v4_training(args_online_mb, sonar_teacher=mock_teacher)
        assert res_online_mb["global_step"] == 2
        assert os.path.isdir(res_online_mb["final_dir"])

        # (b) build_phase0_v4_dataloader in online mode with parquet_path="" + sibling Drive Parquet
        args_drive = p4.parse_args(
            [
                "--sonar_mode",
                "online",
                "--config_file",
                cfg_online_mb,
                "--data_source",
                "gdrive",
                "--gdrive_dir",
                mock_embs_dir,
                "--data_dir",
                cache_dir,
                "--download_cache_dir",
                cache_dir,
                "--parquet_path",
                "",
                "--batch_size",
                "4",
                "--chunk_size",
                str(n_rows),
                "--no-prefetch",
            ]
        )
        resolved_pq = resolve_or_fetch_parquet_path("", args_drive, ds_online_cfg)
        assert os.path.isfile(resolved_pq) and os.path.getsize(resolved_pq) > 0
        colab_default_pq = "/content/drive/MyDrive/hollyshit/data/Basic_ZH/chunked_mixed_omni.parquet"
        if not os.path.exists(colab_default_pq):
            assert os.path.samefile(resolved_pq, mock_parquet_path)

        loader, muvera_idx = build_phase0_v4_dataloader(args_drive, ds_config=ds_online_cfg)
        try:
            assert muvera_idx is None
            assert loader.text_chunks is not None and len(loader.text_chunks) == n_rows
            if not os.path.exists(colab_default_pq):
                assert list(loader.text_chunks) == sentences_16
        finally:
            if hasattr(loader, "close"):
                loader.close()

        # (c) resolve_latest_phase0_v4_checkpoint & prune_old_phase0_v4_checkpoints precedence + tie-breaker
        ckpt_root = os.path.join(tmp_dir, "ckpt_prune")
        ckpt_prefix = "p0_v4_muvera_sonar"
        fuser_c = SensoryFuserCUDA(emb_dims=[16, 16], d_model=32)
        enc_c = HierarchicalGodEncoderV4CUDA(d_model=32, z_dim=32, sphere_scale=True)
        unf_c = HierarchicalGodUnfolderV4CUDA(z_dim=32)
        part_c = FixedMuveraSimHashPartitionerCUDA(seq_dim=16, seed=42)

        p_100 = save_phase0_v4_checkpoint(ckpt_root, ckpt_prefix, 100, fuser_c, enc_c, unf_c, part_c)
        p_200 = save_phase0_v4_checkpoint(ckpt_root, ckpt_prefix, 200, fuser_c, enc_c, unf_c, part_c)
        p_300 = save_phase0_v4_checkpoint(ckpt_root, ckpt_prefix, 300, fuser_c, enc_c, unf_c, part_c)
        p_e350 = save_phase0_v4_checkpoint(
            ckpt_root, ckpt_prefix, 350, fuser_c, enc_c, unf_c, part_c, is_emergency=True
        )
        p_400 = save_phase0_v4_checkpoint(ckpt_root, ckpt_prefix, 400, fuser_c, enc_c, unf_c, part_c)

        removed = prune_old_phase0_v4_checkpoints(ckpt_root, ckpt_prefix, keep_last=2)
        assert not os.path.exists(p_100)
        assert not os.path.exists(p_200)
        assert not os.path.exists(p_e350)
        assert os.path.isdir(p_300)
        assert os.path.isdir(p_400)
        assert set(removed) == {p_100, p_200, p_e350}
        assert resolve_latest_phase0_v4_checkpoint(ckpt_root, ckpt_prefix) == p_400

        p_e450 = save_phase0_v4_checkpoint(
            ckpt_root, ckpt_prefix, 450, fuser_c, enc_c, unf_c, part_c, is_emergency=True
        )
        assert resolve_latest_phase0_v4_checkpoint(ckpt_root, ckpt_prefix) == p_e450
        removed_after_e450 = prune_old_phase0_v4_checkpoints(ckpt_root, ckpt_prefix, keep_last=2)
        assert removed_after_e450 == []
        assert os.path.isdir(p_e450)

        # Tie-breaker: regular step_450 must win over emergency at identical step=450
        p_450 = save_phase0_v4_checkpoint(ckpt_root, ckpt_prefix, 450, fuser_c, enc_c, unf_c, part_c)
        assert resolve_latest_phase0_v4_checkpoint(ckpt_root, ckpt_prefix) == p_450

    # (d) Notebook structure, markers, Cell 6 ordering, and Python AST validation
    nb_path = os.path.join(PROJECT_ROOT, "notebooks", "HollyShit_Phase0_v4.ipynb")
    assert os.path.isfile(nb_path), f"Missing notebook: {nb_path}"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    assert nb.get("nbformat") == 4
    assert len(nb["cells"]) == 8
    assert nb["cells"][0]["cell_type"] == "markdown"
    for cell_idx in range(1, 8):
        assert nb["cells"][cell_idx]["cell_type"] == "code"

    joined_all = "\n".join("".join(c["source"]) for c in nb["cells"])
    required_markers = [
        "os.path.ismount('/content/drive')",
        "PYTORCH_CUDA_ALLOC_CONF",
        "SONAR_MODE",
        "ACTIVE_CONFIG_FILE",
        "ACTIVE_PARQUET_PATH",
        "--sonar_batch_size",
        "P0_V4_BATCH_SIZE",
        "P0_V4_SONAR_BATCH",
        "--save_steps 2000",
        "--no-prefetch",
        "--auto_resume",
        "p0_v4_muvera_sonar_best",
        "sense_fuser.safetensors",
        "god_encoder_v4.safetensors",
        "god_unfolder_v4.safetensors",
        "muvera_partitioner.safetensors",
        "drive.flush_and_unmount()",
        "version={ms.get('version')}",
    ]
    for marker in required_markers:
        assert marker in joined_all, f"Missing marker in HollyShit_Phase0_v4.ipynb: {marker}"

    cell6_src = "".join(nb["cells"][6]["source"])
    assert "expandable_segments:True" in cell6_src
    assert cell6_src.index("assert os.path.ismount('/content/drive')") < cell6_src.index(
        "PYTORCH_CUDA_ALLOC_CONF"
    )
    assert cell6_src.index("PYTORCH_CUDA_ALLOC_CONF") < cell6_src.index("%cd /content/HollyShit")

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

        ast.parse("\n".join(fixed), filename=f"<HollyShit_Phase0_v4_cell_{idx}>")

    print(
        f"  [OK] Micro-batched SONAR parity (max_diff={sonar_mb_diff:.2e}), Drive Parquet auto-resolve, "
        f"checkpoint pruning/tie-breaker, and HollyShit_Phase0_v4.ipynb AST verified."
    )


if __name__ == "__main__":
    test_simhash_ortho_and_2d_npz_roundtrip()
    test_role_swap_separation()
    test_zero_skip_and_40step_6teacher_convergence()
    test_trainer_online_offline_smoke_and_checkpoint_parity()
    test_colab_notebook_v4_and_microbatched_sonar_parity()
    print("\n✅ ALL PHASE 0 V4 MUVERA+SONAR HIERARCHICAL GOD TESTS PASSED!")
