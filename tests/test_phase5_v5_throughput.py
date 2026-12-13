#!/usr/bin/env python3
"""Verification & equivalence tests for Phase 5 v5 Training Throughput Optimization (#103).

Covers:
  1. 100% `state_dict()`, shape, dtype, `get_config()`, and hot-resume compatibility on the
     exact 1.6M production architecture (`d_mamba=768, cond_dim=768, 4+4+4 layers, K=4, r=128`).
  2. Bit-exact (`max_abs_diff < 1e-6`) equivalence of vectorized `KnowledgeSelectorV5`
     (`compute_alignment_loss` & `compute_alignment_loss_batched`) vs loop reference, plus
     Graveyard `#040` candidate-span permutation invariance.
  3. Mathematical equivalence (`< 1e-5` across all 8 loss components, `cos > 0.9999` gradients,
     and identical `branch_load_ema`) of batched `Phase5V5RightBrain.compute_loss`, same-step
     neighbor isolation audit, `scheduled_cavity_rollout_prob=0.30`, and BF16 `autocast` split.
  4. Length-sorted / trailing-pad-trimmed `_encode_flat_ids_zgod` equivalence (`< 1e-5`),
     `BatchPrefetcher` step-3 interrupt/resume bit-identity, and end-to-end trainer resume smoke.
  5. Wall-clock 5-step forward+backward micro-benchmark reporting empirical speedup.
"""

from __future__ import annotations

import argparse
import importlib
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from training.core.char_tokenizer import CharTokenizer


def _load_orig_and_draft_modules() -> Tuple[Any, Any, Any, Any, bool]:
    """Load original modules and `_task_103` draft modules (falling back cleanly post-merge)."""
    orig_model = importlib.import_module("model.phase5_v5_pure_zgod_right_brain_cuda")
    orig_train = importlib.import_module("training.train_phase5_v5_right_brain_cuda")

    draft_model_path = os.path.join(
        _REPO_ROOT, "model", "phase5_v5_pure_zgod_right_brain_cuda_task_103.py"
    )
    draft_train_path = os.path.join(
        _REPO_ROOT, "training", "train_phase5_v5_right_brain_cuda_task_103.py"
    )
    if os.path.isfile(draft_model_path) and os.path.isfile(draft_train_path):
        opt_model = importlib.import_module("model.phase5_v5_pure_zgod_right_brain_cuda_task_103")
        saved_mod = sys.modules.get("model.phase5_v5_pure_zgod_right_brain_cuda")
        try:
            sys.modules["model.phase5_v5_pure_zgod_right_brain_cuda"] = opt_model
            opt_train = importlib.import_module(
                "training.train_phase5_v5_right_brain_cuda_task_103"
            )
        finally:
            if saved_mod is not None:
                sys.modules["model.phase5_v5_pure_zgod_right_brain_cuda"] = saved_mod
        return orig_model, orig_train, opt_model, opt_train, True

    return orig_model, orig_train, orig_model, orig_train, False


ORIG_MODEL, ORIG_TRAIN, OPT_MODEL, OPT_TRAIN, HAS_SEPARATE_DRAFTS = _load_orig_and_draft_modules()


def _reference_loop_selector_loss(
    selector: Any,
    z_macro_wht: torch.Tensor,
    z_chunk_wht: torch.Tensor,
    pool: Any,
    target_ids: torch.Tensor,
    target_valid_mask: torch.Tensor,
    vocab_size: int = 8000,
) -> torch.Tensor:
    """Reference `#101` loop-based `KnowledgeSelectorV5.compute_alignment_loss`."""
    scores = selector.score_spans(z_macro_wht, z_chunk_wht, pool)
    all_logits = scores["all_logits"]
    bsz, s_plus_1 = all_logits.shape
    s_cnt = s_plus_1 - 1
    device = all_logits.device

    t_ids = target_ids.to(device=device, dtype=torch.long).clamp(0, int(vocab_size) - 1)
    t_valid = (
        target_valid_mask.to(device=device)
        if target_valid_mask.dtype == torch.bool
        else (target_valid_mask.to(device=device) > 0.5)
    )
    flat_valid = t_ids[t_valid]
    if flat_valid.numel() == 0:
        return torch.zeros((), device=device, dtype=torch.float32)

    counts = torch.bincount(flat_valid, minlength=int(vocab_size)).float()
    inv_freq = 1.0 / (counts + 1.0).sqrt()

    p_ids = pool.span_ids.to(device=device, dtype=torch.long).clamp(0, int(vocab_size) - 1)
    p_mask = pool.span_tok_mask.to(device=device).bool()
    p_valid = pool.span_valid.to(device=device).bool()

    target_dist = torch.zeros((bsz, s_plus_1), device=device, dtype=torch.float32)
    for b in range(bsz):
        row_toks = t_ids[b][t_valid[b]]
        if row_toks.numel() == 0 or not bool(p_valid[b].any()):
            target_dist[b, s_cnt] = 1.0
            continue
        uniq_t = torch.unique(row_toks)
        matches = (p_ids[b].unsqueeze(-1) == uniq_t.view(1, 1, -1)) & p_mask[b].unsqueeze(-1)
        span_hit_u = matches.any(dim=1).float() * p_valid[b].float().unsqueeze(-1)
        overlap_score = torch.matmul(span_hit_u, inv_freq[uniq_t])
        tot = float(overlap_score.sum().item())
        if tot > 0.35:
            target_dist[b, :s_cnt] = (overlap_score / tot) * 0.90
            target_dist[b, s_cnt] = 0.10
        else:
            target_dist[b, s_cnt] = 1.0

    log_probs = F.log_softmax(all_logits, dim=-1)
    valid_prob_terms = torch.where(
        target_dist > 0.0, target_dist * log_probs, torch.zeros_like(log_probs)
    )
    return -valid_prob_terms.sum(dim=-1).mean()


@torch.no_grad()
def _reference_untrimmed_encode_flat_ids_zgod(
    encoder: Any,
    flat_ids: torch.Tensor,
    pad_id: int,
    device: torch.device,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Reference `#101` unsorted/untrimmed `_encode_flat_ids_zgod`."""
    n = int(flat_ids.size(0))
    d_z = int(encoder.z_dim)
    if n == 0:
        return torch.zeros((0, d_z), device=device, dtype=torch.float32)
    out_z = torch.empty((n, d_z), device=device, dtype=torch.float32)
    for st in range(0, n, chunk_size):
        ed = min(st + chunk_size, n)
        sub_ids = flat_ids[st:ed].to(device=device, dtype=torch.long)
        sub_mask = (sub_ids != int(pad_id)).float()
        z = encoder.encode_dual(sub_ids, attention_mask=sub_mask, return_hidden=False)["z_god"]
        out_z[st:ed] = z.float()
    return out_z


def _make_synthetic_batch(
    pool_cls: Any,
    bsz: int = 4,
    s_max: int = 4,
    m_max: int = 5,
    d_z: int = 128,
    k_spans: int = 8,
    l_span: int = 10,
    l_beat: int = 8,
    vocab_size: int = 512,
    seed: int = 1234,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    dev = torch.device("cpu") if device is None else device
    g = torch.Generator().manual_seed(seed)
    radius = float(d_z) ** 0.5

    def _rand_sphere(shape: Tuple[int, ...]) -> torch.Tensor:
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        return (radius * F.normalize(x, p=2, dim=-1, eps=1e-6)).to(dev)

    ctx_z_raw = _rand_sphere((bsz, d_z))
    sent_macro_z_raw = _rand_sphere((bsz, s_max, d_z))
    beat_z_raw = _rand_sphere((bsz, s_max, m_max, d_z))

    # Variable sentence counts (e.g. [4, 3, 2, 1] for bsz=4) and variable beat counts
    sent_valid = torch.zeros((bsz, s_max), dtype=torch.bool)
    beat_valid = torch.zeros((bsz, s_max, m_max), dtype=torch.bool)
    for b in range(bsz):
        n_s = max(1, s_max - (b % s_max))
        sent_valid[b, :n_s] = True
        for s in range(n_s):
            n_m = max(1, m_max - ((b + s) % m_max))
            beat_valid[b, s, :n_m] = True

    turn_ends = torch.tensor(
        [(b % 2 == 0) for b in range(bsz)], device=dev, dtype=torch.bool
    )

    span_z_wht = _rand_sphere((bsz, k_spans, d_z))
    span_valid = torch.ones((bsz, k_spans), device=dev, dtype=torch.bool)
    span_valid[:, -1] = False  # include invalid padded KB span slot
    if bsz >= 4:
        span_valid[3, :] = False  # include an item with zero valid KB spans

    span_ids = torch.randint(10, vocab_size, (bsz, k_spans, l_span), generator=g).to(dev)
    span_tok_mask = torch.ones((bsz, k_spans, l_span), device=dev, dtype=torch.bool)
    span_tok_mask[:, :, -2:] = False
    span_tokens = torch.randn((bsz, k_spans, l_span, 16), generator=g, dtype=torch.float32).to(dev)

    pool = pool_cls.from_preencoded(
        span_z_wht=span_z_wht,
        span_valid=span_valid,
        span_tokens=span_tokens,
        span_ids=span_ids,
        span_tok_mask=span_tok_mask,
        source_tag="turn_start_frozen",
    )

    beat_target_ids = torch.randint(10, vocab_size, (bsz, s_max, m_max, l_beat), generator=g).to(
        dev
    )
    # Inject realistic overlap hits & repeated tokens on alternating beats
    for b in range(bsz):
        for s in range(s_max):
            for k in range(m_max):
                if (b + s + k) % 2 == 0:
                    copied = span_ids[b, (s + k) % max(1, k_spans - 1), : min(4, l_beat)]
                    beat_target_ids[b, s, k, : copied.numel()] = copied
                    if l_beat >= 6:
                        # Duplicate valid token within same beat to test unique-token deduplication
                        beat_target_ids[b, s, k, 4] = copied[0]
                        beat_target_ids[b, s, k, 5] = copied[1]

    beat_target_mask = torch.ones((bsz, s_max, m_max, l_beat), device=dev, dtype=torch.bool)
    beat_target_mask[:, :, :, -1] = False

    return {
        "ctx_z_raw": ctx_z_raw,
        "sent_macro_z_raw": sent_macro_z_raw,
        "sent_valid": sent_valid.to(dev),
        "beat_z_raw": beat_z_raw,
        "beat_valid": beat_valid.to(dev),
        "turn_ends_at_last_sent": turn_ends,
        "knowledge_pool": pool,
        "beat_target_ids": beat_target_ids,
        "beat_target_mask": beat_target_mask,
        "vocab_size": vocab_size,
    }


class TestPhase5V5ThroughputTask103(unittest.TestCase):
    """Comprehensive verification suite for `#103` lossless Phase 5 v5 throughput optimizations."""

    def test_01_state_dict_and_1p6m_resume_compatibility(self) -> None:
        """Verify 100% exact `state_dict` keys, shapes, dtypes & hot-resume on 1.6M production config."""
        prod_kwargs = dict(
            d_z=1024,
            d_mamba=768,
            cond_dim=768,
            principal_rank=128,
            num_modes=4,
            num_macro_layers=4,
            num_micro_layers=4,
            num_flow_layers=4,
            train_ode_steps=4,
            max_beats_per_sent=16,
            use_fuel_gauge=True,
            flat_single_rate=False,
        )
        torch.manual_seed(2026)
        orig_planner = ORIG_MODEL.Phase5V5RightBrain(**prod_kwargs)
        torch.manual_seed(2026)
        draft_planner = OPT_MODEL.Phase5V5RightBrain(**prod_kwargs)

        orig_sd = orig_planner.state_dict()
        draft_sd = draft_planner.state_dict()

        self.assertEqual(set(orig_sd.keys()), set(draft_sd.keys()))
        self.assertEqual(list(orig_sd.keys()), list(draft_sd.keys()))
        for k, v_orig in orig_sd.items():
            v_draft = draft_sd[k]
            self.assertEqual(
                tuple(v_orig.shape),
                tuple(v_draft.shape),
                msg=f"Shape mismatch on {k}: {v_orig.shape} vs {v_draft.shape}",
            )
            self.assertEqual(
                v_orig.dtype,
                v_draft.dtype,
                msg=f"Dtype mismatch on {k}: {v_orig.dtype} vs {v_draft.dtype}",
            )

        self.assertEqual(orig_planner.get_config(), draft_planner.get_config())

        # Strict bidirectional load_state_dict (simulating Colab L4 resume_phase5_v5_1p6m.pt hot-resume)
        draft_planner.load_state_dict(orig_sd, strict=True)
        orig_planner.load_state_dict(draft_planner.state_dict(), strict=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            sf_path, cfg_path = OPT_MODEL.export_phase5_v5_safetensors(
                out_dir=tmpdir,
                planner=draft_planner,
                filename_stem="phase5_v5_right_brain_1p6m",
            )
            self.assertTrue(os.path.isfile(sf_path))
            self.assertTrue(os.path.isfile(cfg_path))
            loaded = OPT_MODEL.load_phase5_v5_right_brain(tmpdir, device="cpu")
            self.assertEqual(loaded["planner"].get_config(), orig_planner.get_config())

    def test_02_vectorized_knowledge_selector_bit_exact_and_perm_invariant(self) -> None:
        """Compare loop reference vs vectorized single-step & batched KnowledgeSelectorV5 (`< 1e-6`)."""
        torch.manual_seed(77)
        d_z = 64
        vocab_size = 256
        sel_ref = ORIG_MODEL.KnowledgeSelectorV5(d_z=d_z, d_sel=32)
        sel_opt = OPT_MODEL.KnowledgeSelectorV5(d_z=d_z, d_sel=32)
        sel_opt.load_state_dict(sel_ref.state_dict(), strict=True)

        syn = _make_synthetic_batch(
            OPT_MODEL.FrozenKnowledgePool,
            bsz=6,
            s_max=3,
            m_max=3,
            d_z=d_z,
            k_spans=7,
            l_span=9,
            l_beat=8,
            vocab_size=vocab_size,
            seed=88,
        )
        pool = syn["knowledge_pool"]
        # Inject an empty target row & an all-empty step to exercise all edge branches
        t_ids_3d = syn["beat_target_ids"].reshape(6, 9, 8).transpose(0, 1).contiguous()  # (T=9, B=6, L=8)
        t_mask_3d = syn["beat_target_mask"].reshape(6, 9, 8).transpose(0, 1).contiguous()
        t_mask_3d[1, 2, :] = False  # single empty target row inside active step
        t_mask_3d[4, :, :] = False  # active step where all rows have zero valid target tokens

        act_3d = (
            (syn["beat_valid"] & syn["sent_valid"].unsqueeze(-1))
            .reshape(6, 9)
            .transpose(0, 1)
            .contiguous()
        )
        act_3d[5, :] = False  # completely inactive step

        g = torch.Generator().manual_seed(99)
        zm_steps = torch.randn((9, 6, d_z), generator=g)
        zc_steps = torch.randn((9, 6, d_z), generator=g)

        step_ref_losses: List[torch.Tensor] = []
        for t in range(9):
            mask_t = act_3d[t]
            if not bool(mask_t.any()):
                continue
            idx = torch.nonzero(mask_t, as_tuple=False).squeeze(-1)
            sub_pool = OPT_MODEL.FrozenKnowledgePool(
                span_z_wht=pool.span_z_wht[idx],
                span_valid=pool.span_valid[idx],
                span_tokens=pool.span_tokens[idx],
                span_ids=pool.span_ids[idx],
                span_tok_mask=pool.span_tok_mask[idx],
                span_content_hashes=tuple(pool.span_content_hashes[int(i.item())] for i in idx),
                source_tag=pool.source_tag,
            )
            l_ref = _reference_loop_selector_loss(
                sel_ref,
                zm_steps[t, idx],
                zc_steps[t, idx],
                sub_pool,
                t_ids_3d[t, idx],
                t_mask_3d[t, idx],
                vocab_size=vocab_size,
            )
            l_single_opt = sel_opt.compute_alignment_loss(
                zm_steps[t, idx],
                zc_steps[t, idx],
                sub_pool,
                t_ids_3d[t, idx],
                t_mask_3d[t, idx],
                vocab_size=vocab_size,
            )
            diff_t = float((l_ref - l_single_opt).abs().item())
            self.assertLess(diff_t, 1e-6, msg=f"Step {t} single-step selector diff={diff_t}")
            step_ref_losses.append(l_ref)

        mean_ref = torch.stack(step_ref_losses).mean()
        sel_ref.zero_grad(set_to_none=True)
        mean_ref.backward()

        sel_opt.zero_grad(set_to_none=True)
        mean_batched = sel_opt.compute_alignment_loss_batched(
            z_macro_wht_steps=zm_steps,
            z_chunk_wht_steps=zc_steps,
            pool=pool,
            target_ids_steps=t_ids_3d,
            target_valid_mask_steps=t_mask_3d,
            active_mask=act_3d,
            vocab_size=vocab_size,
        )
        mean_batched.backward()

        batched_diff = float((mean_ref.detach() - mean_batched.detach()).abs().item())
        self.assertLess(batched_diff, 1e-6, msg=f"Batched selector diff={batched_diff}")

        for (n1, p1), (n2, p2) in zip(sel_ref.named_parameters(), sel_opt.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertIsNotNone(p1.grad)
            self.assertIsNotNone(p2.grad)
            g_diff = float((p1.grad - p2.grad).abs().max().item())
            self.assertLess(g_diff, 1e-5, msg=f"Selector grad mismatch on {n1}: {g_diff}")

        # Graveyard #040 permutation invariance check
        s_cnt = pool.span_z_wht.size(1)
        perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(314))
        pool_perm = OPT_MODEL.FrozenKnowledgePool.from_preencoded(
            span_z_wht=pool.span_z_wht[:, perm],
            span_valid=pool.span_valid[:, perm],
            span_tokens=pool.span_tokens[:, perm],
            span_ids=pool.span_ids[:, perm],
            span_tok_mask=pool.span_tok_mask[:, perm],
        )
        loss_perm = sel_opt.compute_alignment_loss_batched(
            z_macro_wht_steps=zm_steps,
            z_chunk_wht_steps=zc_steps,
            pool=pool_perm,
            target_ids_steps=t_ids_3d,
            target_valid_mask_steps=t_mask_3d,
            active_mask=act_3d,
            vocab_size=vocab_size,
        )
        self.assertLess(float((mean_batched.detach() - loss_perm.detach()).abs().item()), 1e-6)

        tok_a, ids_a, mask_a, _ = sel_opt.select_and_pack(zm_steps[0], zc_steps[0], pool)
        tok_b, ids_b, mask_b, _ = sel_opt.select_and_pack(zm_steps[0], zc_steps[0], pool_perm)
        self.assertTrue(torch.equal(ids_a, ids_b))
        self.assertTrue(torch.equal(mask_a, mask_b))
        self.assertLess(float((tok_a - tok_b).abs().max().item()), 1e-6)

    def test_03_batched_right_brain_compute_loss_equivalence_and_bf16_autocast(self) -> None:
        """Verify batched `Phase5V5RightBrain.compute_loss` matches per-beat reference (`< 1e-5`)."""
        cfg = dict(
            d_z=128,
            d_mamba=96,
            cond_dim=96,
            principal_rank=32,
            num_modes=4,
            num_macro_layers=2,
            num_micro_layers=2,
            num_flow_layers=2,
            train_ode_steps=4,
            max_beats_per_sent=8,
            use_fuel_gauge=True,
            flat_single_rate=False,
            d_sel=32,
        )
        torch.manual_seed(4242)
        orig_p = ORIG_MODEL.Phase5V5RightBrain(**cfg)
        # Fit non-trivial whitening stats & orthonormal Principal-32 basis + non-uniform EMA loads
        z_cal = (128.0 ** 0.5) * F.normalize(torch.randn(128, 128), p=2, dim=-1)
        orig_p.whitener.fit(z_cal)
        orig_p.macro_flow_head.branch_load_ema.copy_(torch.tensor([0.40, 0.25, 0.20, 0.15]))
        orig_p.micro_flow_head.branch_load_ema.copy_(torch.tensor([0.15, 0.35, 0.30, 0.20]))

        draft_p = OPT_MODEL.Phase5V5RightBrain(**cfg)
        draft_p.load_state_dict(orig_p.state_dict(), strict=True)

        # Deterministic zero prior noise (`prior_noise_scale=0.0`) isolates exact ODE & loss math
        orig_p.macro_flow_head.prior_noise_scale = 0.0
        orig_p.micro_flow_head.prior_noise_scale = 0.0
        draft_p.macro_flow_head.prior_noise_scale = 0.0
        draft_p.micro_flow_head.prior_noise_scale = 0.0
        orig_p.train()
        draft_p.train()

        batch_orig = _make_synthetic_batch(
            ORIG_MODEL.FrozenKnowledgePool,
            bsz=4,
            s_max=4,
            m_max=5,
            d_z=128,
            vocab_size=512,
            seed=5150,
        )
        batch_draft = _make_synthetic_batch(
            OPT_MODEL.FrozenKnowledgePool,
            bsz=4,
            s_max=4,
            m_max=5,
            d_z=128,
            vocab_size=512,
            seed=5150,
        )

        orig_p.zero_grad(set_to_none=True)
        loss_orig, m_orig = orig_p.compute_loss(
            ctx_z_raw=batch_orig["ctx_z_raw"],
            sent_macro_z_raw=batch_orig["sent_macro_z_raw"],
            sent_valid=batch_orig["sent_valid"],
            beat_z_raw=batch_orig["beat_z_raw"],
            beat_valid=batch_orig["beat_valid"],
            knowledge_pool=batch_orig["knowledge_pool"],
            beat_target_ids=batch_orig["beat_target_ids"],
            beat_target_mask=batch_orig["beat_target_mask"],
            scheduled_cavity_rollout_prob=0.0,
            vocab_size=batch_orig["vocab_size"],
            turn_ends_at_last_sent=batch_orig["turn_ends_at_last_sent"],
        )
        loss_orig.backward()

        draft_p.zero_grad(set_to_none=True)
        loss_draft, m_draft = draft_p.compute_loss(
            ctx_z_raw=batch_draft["ctx_z_raw"],
            sent_macro_z_raw=batch_draft["sent_macro_z_raw"],
            sent_valid=batch_draft["sent_valid"],
            beat_z_raw=batch_draft["beat_z_raw"],
            beat_valid=batch_draft["beat_valid"],
            knowledge_pool=batch_draft["knowledge_pool"],
            beat_target_ids=batch_draft["beat_target_ids"],
            beat_target_mask=batch_draft["beat_target_mask"],
            scheduled_cavity_rollout_prob=0.0,
            vocab_size=batch_draft["vocab_size"],
            turn_ends_at_last_sent=batch_draft["turn_ends_at_last_sent"],
        )
        loss_draft.backward()

        for key in (
            "loss_micro_flow",
            "loss_macro_flow",
            "loss_micro_nce",
            "loss_macro_nce",
            "loss_beat_stop",
            "loss_turn_stop",
            "loss_selector",
            "loss_total",
        ):
            diff = abs(float(m_orig[key]) - float(m_draft[key]))
            self.assertLess(
                diff,
                1e-5,
                msg=f"Loss component {key} diverged: orig={m_orig[key]:.7f} vs draft={m_draft[key]:.7f} (diff={diff:.2e})",
            )

        self.assertLess(
            float(
                (
                    orig_p.micro_flow_head.branch_load_ema
                    - draft_p.micro_flow_head.branch_load_ema
                )
                .abs()
                .max()
                .item()
            ),
            1e-6,
        )
        self.assertLess(
            float(
                (
                    orig_p.macro_flow_head.branch_load_ema
                    - draft_p.macro_flow_head.branch_load_ema
                )
                .abs()
                .max()
                .item()
            ),
            1e-6,
        )

        grads_orig: List[torch.Tensor] = []
        grads_draft: List[torch.Tensor] = []
        for (n1, p1), (n2, p2) in zip(orig_p.named_parameters(), draft_p.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertIsNotNone(p1.grad, msg=f"Missing orig grad on {n1}")
            self.assertIsNotNone(p2.grad, msg=f"Missing draft grad on {n2}")
            self.assertTrue(bool(torch.isfinite(p2.grad).all()), msg=f"Non-finite grad on {n2}")
            grads_orig.append(p1.grad.detach().reshape(-1).float())
            grads_draft.append(p2.grad.detach().reshape(-1).float())

        g_vec_orig = torch.cat(grads_orig, dim=0)
        g_vec_draft = torch.cat(grads_draft, dim=0)
        grad_cos = float(F.cosine_similarity(g_vec_orig, g_vec_draft, dim=0).item())
        self.assertGreater(grad_cos, 0.9999, msg=f"Global gradient cosine={grad_cos:.6f}")

        # Same-step neighbor isolation audit: orthogonal batch rows within each step, but
        # high cosine (0.85) across adjacent steps t=0 and t=1 of the SAME batch item.
        head = draft_p.micro_flow_head
        head.eval()
        e0 = F.normalize(torch.randn(1, 128), dim=-1)
        e1 = F.normalize(torch.randn(1, 128), dim=-1)
        e1 = F.normalize(e1 - (e1 * e0).sum() * e0, dim=-1)  # orthogonal to e0 (cos == 0 < 0.12!)
        z_t0 = torch.cat([e0, e1], dim=0) * (128.0 ** 0.5)
        # Step 1 has vectors at cos ~ 0.85 to Step 0 of the same chain (would match if cross-step leaked!)
        e2 = F.normalize(0.85 * e0 + (1.0 - 0.85 ** 2) ** 0.5 * torch.randn(1, 128), dim=-1)
        e3 = F.normalize(-e2, dim=-1)
        z_t1 = torch.cat([e2, e3], dim=0) * (128.0 ** 0.5)
        cond_2 = torch.randn(2, 2, 96)
        z_2 = torch.stack([z_t0, z_t1], dim=0)
        mask_2 = torch.ones((2, 2), dtype=torch.bool)
        l_step0, _ = head.compute_loss(z_t0, cond_2[0], draft_p.whitener)
        l_step1, _ = head.compute_loss(z_t1, cond_2[1], draft_p.whitener)
        l_both, _ = head.compute_loss_batched(z_2, cond_2, draft_p.whitener, mask_2)
        self.assertLess(float(((0.5 * (l_step0 + l_step1)) - l_both).abs().item()), 1e-5)

        # Scheduled cavity rollout (0.30) + stochastic prior noise (0.85) + BF16 autocast precision check
        draft_p.train()
        draft_p.macro_flow_head.prior_noise_scale = 0.85
        draft_p.micro_flow_head.prior_noise_scale = 0.85
        draft_p.zero_grad(set_to_none=True)

        observed_vel_dtypes: List[torch.dtype] = []
        observed_sphere_dtypes: List[torch.dtype] = []

        h1 = draft_p.micro_flow_head.vel_net.blocks[0].mlp[0].register_forward_hook(
            lambda _m, _inp, out: observed_vel_dtypes.append(out.dtype)
        )
        h2 = draft_p.anti_stag_nce.register_forward_hook(
            lambda _m, _inp, out: observed_sphere_dtypes.append(out.dtype)
        )
        try:
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                loss_amp, m_amp = draft_p.compute_loss(
                    ctx_z_raw=batch_draft["ctx_z_raw"],
                    sent_macro_z_raw=batch_draft["sent_macro_z_raw"],
                    sent_valid=batch_draft["sent_valid"],
                    beat_z_raw=batch_draft["beat_z_raw"],
                    beat_valid=batch_draft["beat_valid"],
                    knowledge_pool=batch_draft["knowledge_pool"],
                    beat_target_ids=batch_draft["beat_target_ids"],
                    beat_target_mask=batch_draft["beat_target_mask"],
                    scheduled_cavity_rollout_prob=0.30,
                    vocab_size=batch_draft["vocab_size"],
                    turn_ends_at_last_sent=batch_draft["turn_ends_at_last_sent"],
                )
            self.assertEqual(loss_amp.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(loss_amp)))
            self.assertIn(torch.bfloat16, observed_vel_dtypes)
            self.assertTrue(all(dt == torch.float32 for dt in observed_sphere_dtypes))
            loss_amp.backward()
            for name, param in draft_p.named_parameters():
                self.assertIsNotNone(param.grad, msg=f"Missing AMP grad on {name}")
                self.assertTrue(
                    bool(torch.isfinite(param.grad).all()), msg=f"Non-finite AMP grad on {name}"
                )
            for mk, mv in m_amp.items():
                self.assertTrue(
                    float("-inf") < float(mv) < float("inf"), msg=f"Non-finite metric {mk}={mv}"
                )
        finally:
            h1.remove()
            h2.remove()

    def test_04_length_trimmed_p1_encoding_and_prefetcher_resume_determinism(self) -> None:
        """Verify trimmed/sorted `_encode_flat_ids_zgod` (`< 1e-5`) & `BatchPrefetcher` resume."""
        tokenizer = CharTokenizer()
        pad_id = int(tokenizer.pad_token_id)
        torch.manual_seed(303)
        encoder = HolographicCharEncoderV3CUDA(
            vocab_size=tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=2,
            max_seq_len=128,
            z_dim=64,
            d_sub=16,
            pad_token_id=pad_id,
            num_slots=4,
            slot_code_dim=16,
            num_pos_freqs=4,
            slot_attn_heads=2,
        ).eval()

        # Build n=40 (>32 triggers length-sort + unsort) variable-length sequences in L=96
        g = torch.Generator().manual_seed(404)
        n_rows, seq_cap = 40, 96
        flat_ids = torch.full((n_rows, seq_cap), pad_id, dtype=torch.long)
        for i in range(n_rows):
            ln = int(torch.randint(1, 60, (1,), generator=g).item())
            row_toks = torch.randint(300, 900, (ln,), generator=g, dtype=torch.long)
            flat_ids[i, :ln] = row_toks
        # Include an internal-pad edge case to ensure only trailing pure-pad columns are trimmed
        flat_ids[7, :6] = torch.tensor([310, 311, pad_id, 315, 316, pad_id], dtype=torch.long)

        z_ref = _reference_untrimmed_encode_flat_ids_zgod(
            encoder, flat_ids, pad_id, torch.device("cpu"), chunk_size=16
        )
        z_opt_big = OPT_TRAIN._encode_flat_ids_zgod(
            encoder, flat_ids, pad_id, torch.device("cpu"), chunk_size=17
        )
        z_opt_small = OPT_TRAIN._encode_flat_ids_zgod(
            encoder, flat_ids[:16], pad_id, torch.device("cpu"), chunk_size=512
        )
        self.assertLess(float((z_ref - z_opt_big).abs().max().item()), 1e-5)
        self.assertLess(float((z_ref[:16] - z_opt_small).abs().max().item()), 1e-5)

        # Deterministic BatchPrefetcher interrupt-at-step-3 and resume verification
        with tempfile.TemporaryDirectory() as tmpdir:
            val_path = os.path.join(tmpdir, "tiny_val.jsonl")
            omni_path = os.path.join(tmpdir, "tiny_omni.jsonl")
            with open(val_path, "w", encoding="utf-8") as vf:
                for idx in range(24):
                    dom = ("qa", "dialogue", "code")[idx % 3]
                    vf.write(
                        f'{{"doc_id":"v{idx}","domain":"{dom}","ctx_text":"验证问题{idx}是什么？",'
                        f'"target_text":"这是严格隔离的验证回答第{idx}号句子。"}}\n'
                    )
            with open(omni_path, "w", encoding="utf-8") as of:
                for idx in range(60):
                    of.write(
                        f'{{"prompt":"训练上下文提示词第{idx}条：解释量子几何与流形规划。",'
                        f'"target":"第一句阐述球面测地线流的基本定义。第二句说明主子空间降噪的优势！第三句总结双脑闭环停止条件。"}}\n'
                    )

            sampler = OPT_TRAIN.OmniHierarchicalChainSampler(
                tokenizer=tokenizer,
                omni_jsonl_path=omni_path,
                val_corpus_path=val_path,
                mix_50k_prob=0.20,
                max_sentences=4,
                max_beats_per_sent=6,
                seed=777,
            )

            # Uninterrupted 6-batch run
            rng_full = random.Random(9001)
            full_batches: List[Dict[str, Any]] = []
            with OPT_TRAIN.BatchPrefetcher(
                sampler=sampler,
                batch_size=4,
                py_rng=rng_full,
                num_workers=2,
                prefetch_batches=4,
            ) as pf_full:
                for _ in range(6):
                    b_dict, _ = pf_full.next_batch()
                    full_batches.append(b_dict)

            # Interrupted at batch 3, then resumed from saved `consumed_py_rng_state`
            rng_part1 = random.Random(9001)
            saved_snap = None
            with OPT_TRAIN.BatchPrefetcher(
                sampler=sampler,
                batch_size=4,
                py_rng=rng_part1,
                num_workers=2,
                prefetch_batches=4,
            ) as pf_part1:
                for _ in range(3):
                    _, saved_snap = pf_part1.next_batch()

            self.assertIsNotNone(saved_snap)
            rng_resumed = random.Random(0)
            rng_resumed.setstate(saved_snap)
            resumed_batches: List[Dict[str, Any]] = []
            with OPT_TRAIN.BatchPrefetcher(
                sampler=sampler,
                batch_size=4,
                py_rng=rng_resumed,
                num_workers=2,
                prefetch_batches=4,
            ) as pf_part2:
                for _ in range(3):
                    b_dict, _ = pf_part2.next_batch()
                    resumed_batches.append(b_dict)

            tensor_keys = (
                "ctx_ids",
                "sent_ids",
                "sent_valid",
                "beat_ids",
                "beat_tok_mask",
                "beat_valid",
                "turn_ends_at_last_sent",
                "kb_span_ids",
                "kb_span_tok_mask",
                "kb_span_valid",
            )
            for offset in range(3):
                b_exp = full_batches[3 + offset]
                b_got = resumed_batches[offset]
                for tk in tensor_keys:
                    self.assertTrue(
                        torch.equal(b_exp[tk], b_got[tk]),
                        msg=f"Prefetcher resume mismatch at step {4 + offset} key={tk}",
                    )
                self.assertEqual(b_exp["prompts"], b_got["prompts"])
                self.assertEqual(b_exp["kb_span_hashes"], b_got["kb_span_hashes"])

            # End-to-end trainer smoke test (step 1 -> save resume -> hot-resume to step 2)
            tok_unit = F.normalize(encoder.tok_emb.weight.detach().float(), p=2, dim=-1)
            broca = SimplexFlowBrocaV43(
                d_z=64,
                d_model=64,
                d_macro=64,
                d_ctx=64,
                d_flow=32,
                d_ptr=16,
                n_layers=1,
                n_heads=2,
                vocab_size=tokenizer.vocab_size,
                max_beats=16,
                tok_emb_unit=tok_unit,
                stabilize_bf16=True,
            ).eval()
            len_pred = AnchorV4ChunkLengthPredictor(
                d_z=64, d_model=64, d_macro=64, d_ctx=64, d_beat=16, hidden_dim=32, max_beats=16
            ).eval()
            left_bundle = {
                "broca": broca,
                "length_predictor": len_pred,
                "stats": {"g_mean": torch.zeros(64), "g_std": torch.ones(64)},
                "config": {"num_rounds": 1, "ode_steps_per_round": 2},
                "format": "safetensors",
            }
            out_dir = os.path.join(tmpdir, "ckpt_smoke")
            os.makedirs(out_dir, exist_ok=True)
            planner_a = OPT_MODEL.Phase5V5RightBrain(
                d_z=64,
                d_mamba=48,
                cond_dim=48,
                principal_rank=16,
                num_modes=4,
                num_macro_layers=1,
                num_micro_layers=1,
                num_flow_layers=1,
                train_ode_steps=2,
            )
            cal_raw = sampler.sample_chain_batch(4, random.Random(11))
            cal_enc = OPT_TRAIN.encode_hierarchical_batch(
                encoder, planner_a.whitener, cal_raw, pad_id, torch.device("cpu")
            )
            cl_prompts = [
                {
                    "doc_id": "v0",
                    "domain": "qa",
                    "ctx_text": "验证问题0是什么？",
                    "target_text": "这是严格隔离的验证回答第0号句子。",
                    "ref_beats": 2,
                }
            ]
            whitener_info = {
                "explained_var_ratio": 0.9,
                "participation_ratio": 8.0,
                "ortho_max_err": 1e-7,
            }
            args_1 = argparse.Namespace(
                steps=1,
                batch_size=4,
                grad_accum=1,
                lr=2e-4,
                min_lr=2e-5,
                warmup_steps=1,
                scheduled_cavity_rollout_prob=0.30,
                save_every=1,
                first_eval_step=100,
                eval_every=100,
                k_simplex_rerank=1,
                max_sentences=4,
                max_beats_per_sent=6,
                max_sent_chars=88,
                max_ctx_len=64,
                max_active_len=96,
                prefetch_workers=2,
                prefetch_batches=3,
                out_dir=out_dir,
                seed=123,
            )
            OPT_TRAIN.train_phase5_v5_1p6m(
                planner=planner_a,
                left_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                sampler=sampler,
                cal_enc=cal_enc,
                val_enc=cal_enc,
                cl_prompts=cl_prompts,
                whitener_info=whitener_info,
                args=args_1,
                device=torch.device("cpu"),
            )
            resume_pt = os.path.join(out_dir, "resume_phase5_v5_1p6m.pt")
            self.assertTrue(os.path.isfile(resume_pt))

            planner_b = OPT_MODEL.Phase5V5RightBrain(
                d_z=64,
                d_mamba=48,
                cond_dim=48,
                principal_rank=16,
                num_modes=4,
                num_macro_layers=1,
                num_micro_layers=1,
                num_flow_layers=1,
                train_ode_steps=2,
            )
            args_2 = argparse.Namespace(**{**vars(args_1), "steps": 2})
            res_2 = OPT_TRAIN.train_phase5_v5_1p6m(
                planner=planner_b,
                left_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                sampler=sampler,
                cal_enc=cal_enc,
                val_enc=cal_enc,
                cl_prompts=cl_prompts,
                whitener_info=whitener_info,
                args=args_2,
                device=torch.device("cpu"),
            )
            self.assertEqual(int(res_2["final_eval"]["step"]), 2)

    def test_05_wall_clock_micro_benchmark(self) -> None:
        """Measure 5 forward+backward steps of original vs optimized `Phase5V5RightBrain.compute_loss`."""
        device = torch.device("cpu")
        bench_cfg = dict(
            d_z=256,
            d_mamba=192,
            cond_dim=192,
            principal_rank=64,
            num_modes=4,
            num_macro_layers=2,
            num_micro_layers=2,
            num_flow_layers=3,
            train_ode_steps=4,
            max_beats_per_sent=16,
            use_fuel_gauge=True,
            flat_single_rate=False,
            d_sel=64,
        )
        torch.manual_seed(2027)
        p_orig = ORIG_MODEL.Phase5V5RightBrain(**bench_cfg).to(device).train()
        p_opt = OPT_MODEL.Phase5V5RightBrain(**bench_cfg).to(device).train()
        p_opt.load_state_dict(p_orig.state_dict(), strict=True)

        b_orig = _make_synthetic_batch(
            ORIG_MODEL.FrozenKnowledgePool,
            bsz=16,
            s_max=4,
            m_max=8,
            d_z=256,
            k_spans=12,
            l_span=16,
            l_beat=12,
            vocab_size=2000,
            seed=2028,
            device=device,
        )
        b_opt = _make_synthetic_batch(
            OPT_MODEL.FrozenKnowledgePool,
            bsz=16,
            s_max=4,
            m_max=8,
            d_z=256,
            k_spans=12,
            l_span=16,
            l_beat=12,
            vocab_size=2000,
            seed=2028,
            device=device,
        )

        def _run_one(model: Any, batch_d: Dict[str, Any]) -> None:
            model.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(
                ctx_z_raw=batch_d["ctx_z_raw"],
                sent_macro_z_raw=batch_d["sent_macro_z_raw"],
                sent_valid=batch_d["sent_valid"],
                beat_z_raw=batch_d["beat_z_raw"],
                beat_valid=batch_d["beat_valid"],
                knowledge_pool=batch_d["knowledge_pool"],
                beat_target_ids=batch_d["beat_target_ids"],
                beat_target_mask=batch_d["beat_target_mask"],
                scheduled_cavity_rollout_prob=0.30,
                vocab_size=batch_d["vocab_size"],
                turn_ends_at_last_sent=batch_d["turn_ends_at_last_sent"],
            )
            loss.backward()

        # Warmup 1 step each
        _run_one(p_orig, b_orig)
        _run_one(p_opt, b_opt)

        n_bench = 5
        t0 = time.perf_counter()
        for _ in range(n_bench):
            _run_one(p_orig, b_orig)
        orig_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(n_bench):
            _run_one(p_opt, b_opt)
        opt_s = time.perf_counter() - t1

        speedup = orig_s / max(opt_s, 1e-9)
        print(
            f"\n[BENCHMARK #103] device={device} (separate_drafts={HAS_SEPARATE_DRAFTS}) | "
            f"{n_bench} fwd+bwd steps (B=16, S=4, M=8): "
            f"orig={orig_s:.3f}s ({orig_s / n_bench * 1000:.1f} ms/step) -> "
            f"opt={opt_s:.3f}s ({opt_s / n_bench * 1000:.1f} ms/step) | "
            f"speedup={speedup:.2f}x",
            flush=True,
        )
        if HAS_SEPARATE_DRAFTS:
            self.assertGreater(
                speedup,
                1.10,
                msg=f"Expected speedup > 1.10x on CPU micro-benchmark, got {speedup:.2f}x",
            )


if __name__ == "__main__":
    unittest.main()
