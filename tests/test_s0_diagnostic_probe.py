"""CPU-only unit & synthetic smoke tests for Phase 5 v6.3 S0 Diagnostic Probe Suite (#131).

Verifies:
  1. Exact 2-vector Gram-Schmidt parallel-vs-orthogonal decomposition identities
     (||u_par||^2 + ||u_orth||^2 == 1, u_par ⊥ u_orth, par + orth == total_wht_cos < 1e-5,
     and orthogonal_dir_cos == 0.0 when prediction equals u_prev or u_ctx).
  2. Conditional-mean math helper: averaging M vectors sharing anchor `a` with mutually
     orthogonal payloads monotonically increases cos(mean, a) toward 1.0 and drops pre-norm
     length as M grows.
  3. Runtime pointer ablation context manager cleanly overrides `copy_snap_threshold` and
     `no_ptr` (`pi=0`, disabling pointer fusion & A_active narrowing) and strictly restores
     original planner state + removes hooks even on exception.
  4. End-to-end synthetic CPU smoke test of all 4 sub-probes (`s0_1`, `s0_2`, `s0_3`, `s0_4`)
     plus `s0_report.json` & `s0_report.md` generation using tiny synthetic models (no real
     checkpoints required).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from typing import Any, Dict, List
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import experiments.phase5_v6_reasoning.s0_diagnostic_probe_task_131 as s0_probe
except ModuleNotFoundError:
    import experiments.phase5_v6_reasoning.s0_diagnostic_probe as s0_probe

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v6_reasoning_deltanet import Phase5V6ReasoningPlanner
from training.core.char_tokenizer import CharTokenizer
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
from training.train_phase5_v6_reasoning_cuda import (
    _build_pure_prompt_beats_and_micros,
    decompose_target_into_macro_and_beats,
    encode_reasoning_batch,
)


# ---------------------------------------------------------------------------
# Tiny Synthetic Test Fixtures (CPU-Only, Fast)
# ---------------------------------------------------------------------------


class _TinyP1Encoder(nn.Module):
    """Minimal deterministic P1-compatible encoder over CharTokenizer vocab."""

    def __init__(self, vocab_size: int = 8000, d_model: int = 32, z_dim: int = 128) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_z = int(z_dim)
        self.z_dim = int(z_dim)
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_z)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.emb(ids) * attention_mask.float().unsqueeze(-1)

    def encode_dual(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden: bool = False,
        center_subspace: bool = True,
    ) -> Dict[str, torch.Tensor]:
        _ = center_subspace
        m = attention_mask.float().unsqueeze(-1)
        h_tok = self.emb(ids) * m
        pooled = h_tok.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        z_raw = math.sqrt(float(self.d_z)) * F.normalize(
            self.proj(pooled), p=2, dim=-1, eps=1e-6
        )
        out: Dict[str, torch.Tensor] = {"z_god": z_raw}
        if return_hidden:
            out["h_tokens"] = h_tok
        return out


def _make_tiny_planner(d_z: int = 128, num_modes: int = 4) -> Phase5V6ReasoningPlanner:
    return Phase5V6ReasoningPlanner(
        backbone_mode="gated_deltanet_ptrgen",
        d_z=d_z,
        d_model=48,
        cond_dim=48,
        principal_rank=32,
        num_modes=num_modes,
        num_macro_layers=1,
        num_micro_layers=1,
        num_flow_layers=1,
        train_ode_steps=2,
        max_beats_per_sent=4,
        max_think_beats=3,
        deltanet_heads=4,
        deltanet_d_k=12,
        deltanet_d_v=12,
        d_sel=24,
        d_ptr=24,
        pure_scalar_gate=True,
        use_soft_gs=True,
        a_ids_min_floor_spans=2,
        use_bilingual_chunker=True,
        max_en_chunk_tokens=24,
        copy_snap_threshold=0.55,
    ).eval()


def _make_tiny_left_bundle(
    tokenizer: CharTokenizer,
    d_z: int = 128,
    d_model: int = 32,
) -> Dict[str, Any]:
    broca = SimplexFlowBrocaV43(
        d_z=d_z,
        d_model=d_model,
        d_macro=d_z,
        d_ctx=d_model,
        d_flow=32,
        d_ptr=16,
        n_layers=1,
        n_heads=4,
        vocab_size=tokenizer.vocab_size,
        max_beats=8,
        stabilize_bf16=True,
    ).eval()
    len_pred = AnchorV4ChunkLengthPredictor(
        d_z=d_z, d_model=d_model, d_macro=d_z, d_ctx=d_model, hidden_dim=32, max_beats=8
    ).eval()
    pca = PrincipalSubspaceBasis(d_z=d_z)
    pca.fit(torch.randn(64, d_z))
    return {
        "broca": broca,
        "length_predictor": len_pred,
        "stats": {
            "g_mean": torch.zeros(d_z, dtype=torch.float32),
            "g_std": torch.ones(d_z, dtype=torch.float32),
        },
        "config": {
            "num_rounds": 1,
            "ode_steps_per_round": 2,
            "warm_start_t": 0.35,
            "max_canvas_len": 8,
            "max_canvas_len_en": 10,
            "canvas_margin": 2,
        },
        "pca": pca,
        "v46_model": None,
        "v46_zh_k128_mode": "exact",
    }


def _build_synthetic_val_batch(
    tokenizer: CharTokenizer,
    encoder: _TinyP1Encoder,
    planner: Phase5V6ReasoningPlanner,
    val_recs: List[Dict[str, str]],
) -> Dict[str, Any]:
    pad_id = int(tokenizer.pad_token_id)
    unk_id = int(tokenizer.unk_token_id)
    bsz = len(val_recs)
    s_max, m_max, l_ck, l_kb, l_sent = 2, 3, 24, 32, 64

    ctx_ids = torch.full((bsz, 48), pad_id, dtype=torch.long)
    prompt_beat_ids = torch.full((bsz, 6, l_kb), pad_id, dtype=torch.long)
    prompt_beat_role = torch.zeros((bsz, 6), dtype=torch.long)
    prompt_beat_mask = torch.zeros((bsz, 6), dtype=torch.bool)
    prompt_micro_ids = torch.full((bsz, 8, l_ck), pad_id, dtype=torch.long)
    prompt_micro_role = torch.zeros((bsz, 8), dtype=torch.long)
    prompt_micro_mask = torch.zeros((bsz, 8), dtype=torch.bool)
    need_think = torch.zeros((bsz,), dtype=torch.float32)
    think_beat_ids = torch.full((bsz, 2, l_kb), pad_id, dtype=torch.long)
    think_beat_valid = torch.zeros((bsz, 2), dtype=torch.bool)
    ans_sent_ids = torch.full((bsz, s_max, l_sent), pad_id, dtype=torch.long)
    ans_sent_valid = torch.zeros((bsz, s_max), dtype=torch.bool)
    ans_beat_ids = torch.full((bsz, s_max, m_max, l_ck), pad_id, dtype=torch.long)
    ans_beat_tok_mask = torch.zeros((bsz, s_max, m_max, l_ck), dtype=torch.bool)
    ans_beat_valid = torch.zeros((bsz, s_max, m_max), dtype=torch.bool)
    turn_ends = torch.ones((bsz,), dtype=torch.bool)
    kb_span_ids = torch.full((bsz, 6, l_kb), pad_id, dtype=torch.long)
    kb_span_tok_mask = torch.zeros((bsz, 6, l_kb), dtype=torch.bool)
    kb_span_valid = torch.zeros((bsz, 6), dtype=torch.bool)

    for b, rec in enumerate(val_recs):
        p_txt = rec["ctx_text"]
        t_txt = rec["target_text"]
        c_ids = tokenizer.encode(p_txt, add_special_tokens=False)[:48] or [unk_id]
        ctx_ids[b, : len(c_ids)] = torch.tensor(c_ids, dtype=torch.long)

        pb_ids, pb_roles, pm_ids, pm_roles, kb_ids = _build_pure_prompt_beats_and_micros(
            prompt_text=p_txt,
            tokenizer=tokenizer,
            max_prompt_beats=6,
            max_prompt_micro_beats=8,
            kb_span_tokens=l_kb,
            target_chunk_tokens=8,
            max_chunk_tokens=l_ck,
            unk_id=unk_id,
            use_bilingual_chunker=True,
        )
        for pi, (seq, rl) in enumerate(zip(pb_ids[:6], pb_roles[:6])):
            prompt_beat_ids[b, pi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            prompt_beat_role[b, pi] = rl
            prompt_beat_mask[b, pi] = True
        for mi, (seq, rl) in enumerate(zip(pm_ids[:8], pm_roles[:8])):
            prompt_micro_ids[b, mi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            prompt_micro_role[b, mi] = rl
            prompt_micro_mask[b, mi] = True
        for ki, seq in enumerate(kb_ids[:6]):
            kb_span_ids[b, ki, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            kb_span_tok_mask[b, ki, : len(seq)] = True
            kb_span_valid[b, ki] = True

        sents = decompose_target_into_macro_and_beats(
            t_txt,
            tokenizer,
            max_sent_chars=64,
            max_beats_per_sent=m_max,
            target_chunk_tokens=6,
            max_chunk_tokens=l_ck,
            use_bilingual_chunker=True,
        )
        for si, (m_txt, beats) in enumerate(sents[:s_max]):
            s_seq = tokenizer.encode(m_txt, add_special_tokens=False)[:l_sent] or [unk_id]
            ans_sent_ids[b, si, : len(s_seq)] = torch.tensor(s_seq, dtype=torch.long)
            ans_sent_valid[b, si] = True
            for bi, b_txt in enumerate(beats[:m_max]):
                b_seq = tokenizer.encode(b_txt, add_special_tokens=False)[:l_ck] or [unk_id]
                ans_beat_ids[b, si, bi, : len(b_seq)] = torch.tensor(b_seq, dtype=torch.long)
                ans_beat_tok_mask[b, si, bi, : len(b_seq)] = True
                ans_beat_valid[b, si, bi] = True

    raw_batch = {
        "ctx_ids": ctx_ids,
        "prompt_beat_ids": prompt_beat_ids,
        "prompt_beat_role": prompt_beat_role,
        "prompt_beat_mask": prompt_beat_mask,
        "prompt_micro_ids": prompt_micro_ids,
        "prompt_micro_role": prompt_micro_role,
        "prompt_micro_mask": prompt_micro_mask,
        "need_think": need_think,
        "think_beat_ids": think_beat_ids,
        "think_beat_valid": think_beat_valid,
        "ans_sent_ids": ans_sent_ids,
        "ans_sent_valid": ans_sent_valid,
        "ans_beat_ids": ans_beat_ids,
        "ans_beat_tok_mask": ans_beat_tok_mask,
        "ans_beat_valid": ans_beat_valid,
        "turn_ends_at_last_sent": turn_ends,
        "kb_span_ids": kb_span_ids,
        "kb_span_tok_mask": kb_span_tok_mask,
        "kb_span_valid": kb_span_valid,
    }
    return encode_reasoning_batch(
        encoder=encoder,
        whitener=planner.whitener,
        batch=raw_batch,
        pad_id=pad_id,
        device=torch.device("cpu"),
        use_bf16=False,
    )


class TestS0DiagnosticProbe(unittest.TestCase):
    def _assert_all_finite(self, obj: Any, path: str = "root") -> None:
        if isinstance(obj, float):
            self.assertTrue(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_all_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                self._assert_all_finite(v, f"{path}[{i}]")

    # ------------------------------------------------------------------
    # 1. Gram-Schmidt Orthogonal Decomposition Identities
    # ------------------------------------------------------------------
    def test_gram_schmidt_orthogonal_decomposition_identities(self) -> None:
        torch.manual_seed(13101)
        n, d = 32, 128
        u_ctx = F.normalize(torch.randn(n, d), p=2, dim=-1)
        u_prev = F.normalize(torch.randn(n, d), p=2, dim=-1)
        u_gt = F.normalize(torch.randn(n, d), p=2, dim=-1)
        u_pred = F.normalize(torch.randn(n, d), p=2, dim=-1)

        res = s0_probe.decompose_parallel_orthogonal(u_pred, u_gt, u_ctx, u_prev)
        self.assertLess(res["max_orth_dot_err"], 1e-5)
        self.assertLess(res["max_pythagorean_err"], 1e-5)
        self.assertLess(res["max_cos_decomp_err"], 1e-5)
        self.assertAlmostEqual(
            res["parallel_contribution"] + res["orthogonal_contribution"],
            res["total_wht_cos"],
            places=5,
        )
        self.assertAlmostEqual(
            res["gt_parallel_energy_frac"] + res["gt_orth_energy_frac"], 1.0, places=5
        )
        self.assertAlmostEqual(
            res["pred_parallel_energy_frac"] + res["pred_orth_energy_frac"], 1.0, places=5
        )

        # Exact zero orthogonal_dir_cos when prediction == u_prev or prediction == u_ctx
        res_copy_prev = s0_probe.decompose_parallel_orthogonal(u_prev, u_gt, u_ctx, u_prev)
        self.assertAlmostEqual(res_copy_prev["orthogonal_dir_cos"], 0.0, places=6)
        self.assertAlmostEqual(res_copy_prev["pred_parallel_energy_frac"], 1.0, places=5)
        self.assertAlmostEqual(res_copy_prev["orthogonal_contribution"], 0.0, places=5)

        res_copy_ctx = s0_probe.decompose_parallel_orthogonal(u_ctx, u_gt, u_ctx, u_prev)
        self.assertAlmostEqual(res_copy_ctx["orthogonal_dir_cos"], 0.0, places=6)
        self.assertAlmostEqual(res_copy_ctx["pred_parallel_energy_frac"], 1.0, places=5)

        # Degenerate cases: zero u_prev (step 0) and collinear u_prev == u_ctx
        res_zero_prev = s0_probe.decompose_parallel_orthogonal(
            u_pred, u_gt, u_ctx, torch.zeros_like(u_prev)
        )
        self.assertLess(res_zero_prev["max_orth_dot_err"], 1e-5)
        self.assertLess(res_zero_prev["max_pythagorean_err"], 1e-5)
        self.assertLess(res_zero_prev["max_cos_decomp_err"], 1e-5)

        res_collinear = s0_probe.decompose_parallel_orthogonal(u_pred, u_gt, u_ctx, u_ctx.clone())
        self.assertLess(res_collinear["max_orth_dot_err"], 1e-5)
        self.assertLess(res_collinear["max_pythagorean_err"], 1e-5)
        self.assertLess(res_collinear["max_cos_decomp_err"], 1e-5)

    # ------------------------------------------------------------------
    # 2. Conditional-Mean Math Helper (Anchor Amplification + Norm Drop)
    # ------------------------------------------------------------------
    def test_conditional_mean_math_helper_monotonic_anchor_amplification(self) -> None:
        d = 64
        eye = torch.eye(d, dtype=torch.float32)
        anchor = eye[0]
        alpha = 0.5
        beta = math.sqrt(1.0 - alpha * alpha)
        u_conts = torch.stack([alpha * anchor + beta * eye[i + 1] for i in range(8)], dim=0)

        stats = s0_probe.compute_conditional_mean_stats(u_conts, anchor, m_values=(1, 2, 4, 8))
        self.assertEqual(set(stats.keys()), {1, 2, 4, 8})

        prev_cos = -1.0
        prev_norm = 2.0
        for m in (1, 2, 4, 8):
            expected_norm = math.sqrt(alpha * alpha + (beta * beta) / float(m))
            expected_cos_anchor = alpha / expected_norm
            self.assertAlmostEqual(stats[m]["pre_norm_length"], expected_norm, places=5)
            self.assertAlmostEqual(stats[m]["cos_mean_prompt"], expected_cos_anchor, places=5)
            self.assertAlmostEqual(stats[m]["cos_single_gt_prompt"], alpha, places=5)
            self.assertGreater(stats[m]["cos_mean_prompt"], prev_cos)
            self.assertLess(stats[m]["pre_norm_length"], prev_norm)
            prev_cos = stats[m]["cos_mean_prompt"]
            prev_norm = stats[m]["pre_norm_length"]

        self.assertGreater(stats[8]["cos_mean_prompt"], 0.85)
        self.assertAlmostEqual(stats[8]["mean_copy_prev_trap"], 1.0, places=6)
        self.assertAlmostEqual(stats[1]["mean_copy_prev_trap"], 0.0, places=6)

    # ------------------------------------------------------------------
    # 3. Pointer Ablation Context Manager & Exception Safety
    # ------------------------------------------------------------------
    def test_pointer_inference_mode_toggle_no_ptr_and_exception_restore(self) -> None:
        torch.manual_seed(13103)
        d_z = 128
        planner = _make_tiny_planner(d_z=d_z, num_modes=4)
        orig_thr = float(planner.copy_snap_threshold)
        self.assertAlmostEqual(orig_thr, 0.55)

        bsz, m_p = 2, 4
        q_state = torch.randn(bsz, planner.d_model)
        r_prompt = torch.randn(bsz, planner.d_model)
        u_gen = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        prompt_u = F.normalize(torch.randn(bsz, m_p, d_z), p=2, dim=-1)
        prompt_role = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=torch.long)
        prompt_mask = torch.ones((bsz, m_p), dtype=torch.bool)

        out_base = planner.prompt_pointer_head(
            q_state=q_state,
            r_prompt=r_prompt,
            u_gen_prior=u_gen,
            prompt_u=prompt_u,
            prompt_role=prompt_role,
            prompt_mask=prompt_mask,
            level_id=1,
        )
        self.assertGreater(float(out_base["pi"].max().item()), 0.0)

        # Blend-only threshold override + stats recording
        stats_rec: Dict[str, List[float]] = {}
        with s0_probe.pointer_inference_mode(
            planner, copy_snap_threshold=1.01, disable_pointer=False, record_stats=stats_rec
        ):
            self.assertAlmostEqual(planner.copy_snap_threshold, 1.01)
            out_blend = planner.prompt_pointer_head(
                q_state=q_state,
                r_prompt=r_prompt,
                u_gen_prior=u_gen,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                level_id=1,
            )
            _, _, _, snap_blend = planner._apply_pointer_fusion_inference(out_blend, u_gen)
            self.assertFalse(bool(snap_blend.any()))
        self.assertAlmostEqual(planner.copy_snap_threshold, orig_thr)
        self.assertEqual(len(stats_rec.get("micro_pi", [])), bsz)
        self.assertEqual(sum(stats_rec.get("micro_snap", [])), 0.0)

        # no_ptr forces pi=0, has_any_eff=False, pure u_gen output
        with s0_probe.pointer_inference_mode(
            planner, copy_snap_threshold=1.01, disable_pointer=True
        ):
            out_noptr = planner.prompt_pointer_head(
                q_state=q_state,
                r_prompt=r_prompt,
                u_gen_prior=u_gen,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                level_id=1,
            )
            self.assertEqual(float(out_noptr["pi"].abs().max().item()), 0.0)
            self.assertFalse(bool(out_noptr["has_any_eff"].any()))
            u_out, _, _, snap_out = planner._apply_pointer_fusion_inference(out_noptr, u_gen)
            self.assertFalse(bool(snap_out.any()))
            self.assertLess(float((u_out - u_gen).abs().max().item()), 1e-5)
        self.assertAlmostEqual(planner.copy_snap_threshold, orig_thr)

        # Strict restoration even on exception (both threshold override and hook cleanup)
        with self.assertRaisesRegex(RuntimeError, "synthetic_boom"):
            with s0_probe.pointer_inference_mode(
                planner, copy_snap_threshold=0.88, disable_pointer=False
            ):
                self.assertAlmostEqual(planner.copy_snap_threshold, 0.88)
                raise RuntimeError("synthetic_boom")
        self.assertAlmostEqual(planner.copy_snap_threshold, orig_thr)

        with self.assertRaisesRegex(RuntimeError, "synthetic_boom_noptr"):
            with s0_probe.pointer_inference_mode(
                planner, copy_snap_threshold=0.88, disable_pointer=True
            ):
                self.assertAlmostEqual(planner.copy_snap_threshold, 1.01)
                self.assertEqual(len(planner.prompt_pointer_head._forward_hooks), 1)
                raise RuntimeError("synthetic_boom_noptr")

        self.assertAlmostEqual(planner.copy_snap_threshold, orig_thr)
        self.assertEqual(len(planner.prompt_pointer_head._forward_hooks), 0)
        out_after = planner.prompt_pointer_head(
            q_state=q_state,
            r_prompt=r_prompt,
            u_gen_prior=u_gen,
            prompt_u=prompt_u,
            prompt_role=prompt_role,
            prompt_mask=prompt_mask,
            level_id=1,
        )
        self.assertLess(float((out_after["pi"] - out_base["pi"]).abs().max().item()), 1e-6)

    # ------------------------------------------------------------------
    # 4. End-to-End Synthetic CPU Smoke Test of All 4 Probes + Reports
    # ------------------------------------------------------------------
    def test_end_to_end_synthetic_cpu_smoke_all_four_probes(self) -> None:
        torch.manual_seed(13104)
        device = torch.device("cpu")
        tokenizer = CharTokenizer()
        d_z = 128
        encoder = _TinyP1Encoder(vocab_size=tokenizer.vocab_size, d_model=32, z_dim=d_z).eval()
        planner = _make_tiny_planner(d_z=d_z, num_modes=4)
        left_bundle = _make_tiny_left_bundle(tokenizer, d_z=d_z, d_model=32)

        val_recs = [
            {
                "doc_id": "v0",
                "domain": "qa",
                "ctx_text": "什么是哈希表？平均复杂度是多少？",
                "target_text": "哈希表用散列函数映射键值对。平均查找复杂度为O(1)。",
            },
            {
                "doc_id": "v1",
                "domain": "qa",
                "ctx_text": "What is the boiling point of water?",
                "target_text": "Water boils at 100 degrees Celsius. Under 1 atm pressure it turns to steam.",
            },
            {
                "doc_id": "v2",
                "domain": "dialogue",
                "ctx_text": "一个水池每小时进水12吨排水4吨容量48吨。",
                "target_text": "每小时净进水8吨。装满水池总共需要6小时。",
            },
            {
                "doc_id": "v3",
                "domain": "code",
                "ctx_text": "In Python, what is sum([x*2 for x in [1,2,3,4] if x%2==0])?",
                "target_text": "Even elements are 2 and 4. Doubling gives 4 and 8, so sum is 12.",
            },
        ]
        val_enc = _build_synthetic_val_batch(tokenizer, encoder, planner, val_recs)
        cl_prompts = [
            {
                "doc_id": r["doc_id"],
                "domain": r["domain"],
                "ctx_text": r["ctx_text"],
                "target_text": r["target_text"],
                "ref_beats": 2,
            }
            for r in val_recs[:2]
        ]
        thresholds = {
            "need_think_threshold": 0.50,
            "think_stop_threshold": 0.50,
            "beat_stop_threshold": 0.50,
            "turn_stop_threshold": 0.50,
        }
        eval_args = argparse.Namespace(
            seed=42,
            bf16=False,
            batch_size=2,
            eval_val_chains=4,
            eval_closed_loop_prompts=2,
            k_simplex_rerank=1,
            eval_coarse_proj_k=64,
            max_think_beats=2,
            max_sentences=1,
            max_beats_per_sent=2,
            target_chunk_tokens=8,
            max_chunk_tokens=24,
            max_sent_chars=64,
            max_ctx_len=48,
            max_active_len=96,
        )

        # CLI defaults & probe list parsing check
        cli_defaults = s0_probe.build_arg_parser().parse_args([])
        self.assertEqual(cli_defaults.v46_zh_k128_mode, "exact")
        self.assertEqual(cli_defaults.eval_coarse_proj_k, 128)
        self.assertEqual(s0_probe.parse_probe_list("all"), ["s0_1", "s0_2", "s0_3", "s0_4"])
        self.assertEqual(s0_probe.parse_probe_list("s0_2,s0_4"), ["s0_2", "s0_4"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            report = s0_probe.run_s0_probe_suite(
                planner=planner,
                left_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                val_enc=val_enc,
                cl_prompts=cl_prompts,
                val_recs=val_recs,
                thresholds=thresholds,
                eval_args=eval_args,
                probes=("s0_1", "s0_2", "s0_3", "s0_4"),
                device=device,
                out_dir=tmp_dir,
                meta={"v6_ckpt": "synthetic_test"},
                cot_sample_path=None,
                k_corpus_groups=2,
                flow_steps=2,
                seed=42,
                use_bf16=False,
            )

            for key in ("s0_1", "s0_2", "s0_3", "s0_4"):
                self.assertIn(key, report)
            self._assert_all_finite(report)

            # S0-1: all 4 arms executed and no_ptr has pi == 0 and snap_rate == 0
            arms_by_name = {a["arm"]: a for a in report["s0_1"]["arms"]}
            self.assertEqual(
                set(arms_by_name.keys()), {"baseline_v63", "snap_080", "blend_only", "no_ptr"}
            )
            self.assertAlmostEqual(arms_by_name["no_ptr"]["mean_pi"], 0.0, places=6)
            self.assertAlmostEqual(arms_by_name["no_ptr"]["snap_rate"], 0.0, places=6)
            self.assertAlmostEqual(arms_by_name["blend_only"]["snap_rate"], 0.0, places=6)
            self.assertEqual(len(arms_by_name["baseline_v63"]["showcase"]), 6)

            # S0-2: curated 4 groups + corpus-mined groups
            self.assertEqual(report["s0_2"]["curated"]["n_groups"], 4)
            self.assertIn("1", report["s0_2"]["curated"]["summary_by_m"])
            self.assertIn("8", report["s0_2"]["curated"]["summary_by_m"])
            self.assertIsNotNone(report["s0_2"]["corpus_mined"])
            self.assertGreaterEqual(report["s0_2"]["corpus_mined"]["n_groups"], 1)

            # S0-3: micro + macro branch audits + all 6 showcase prompts with 4 branches each
            self.assertEqual(len(report["s0_3"]["micro_flow_head"]["branch_load_ema"]), 4)
            self.assertEqual(len(report["s0_3"]["macro_flow_head"]["branch_load_ema"]), 4)
            self.assertEqual(len(report["s0_3"]["showcase_first_answer_beat"]), 6)
            self.assertEqual(len(report["s0_3"]["showcase_first_answer_beat"][0]["branches"]), 4)

            # S0-4: micro_all, micro_with_prev, macro_all all satisfy decomposition identity
            for bucket_key in ("micro_all", "micro_with_prev", "macro_all"):
                sub = report["s0_4"][bucket_key]
                self.assertIsNotNone(sub)
                for pred_name in ("mu_u", "u_energy_top1", "u_oracle_best4", "u_fused"):
                    st = sub[pred_name]
                    self.assertLess(st["max_cos_decomp_err"], 1e-5)
                    self.assertLess(st["max_pythagorean_err"], 1e-5)

            # Verify written JSON & Markdown files
            json_path = os.path.join(tmp_dir, "s0_report.json")
            md_path = os.path.join(tmp_dir, "s0_report.md")
            self.assertTrue(os.path.isfile(json_path) and os.path.getsize(json_path) > 100)
            self.assertTrue(os.path.isfile(md_path) and os.path.getsize(md_path) > 100)

            with open(json_path, "r", encoding="utf-8") as jf:
                loaded = json.load(jf)
            self.assertEqual(set(loaded["meta"]["probes"]), {"s0_1", "s0_2", "s0_3", "s0_4"})
            with open(md_path, "r", encoding="utf-8") as mf:
                md_text = mf.read()
            for heading in ("Probe S0-1", "Probe S0-2", "Probe S0-3", "Probe S0-4"):
                self.assertIn(heading, md_text)

    # ------------------------------------------------------------------
    # 5. Phase 4 v4.6 Adapter Loading: MPS-Safe CPU Load & BF16 -> FP32 Cast
    # ------------------------------------------------------------------
    def test_v46_load_adapter_weights_mps_safe_cpu_load_and_bf16_cast(self) -> None:
        from unittest import mock
        from safetensors.torch import load_file as real_load_file
        from model.p15_en_bpe_cartridge import AlphaBPECartridge

        try:
            import model.phase4_v46_cartridge_left_brain_task_131 as v46_mod
        except ModuleNotFoundError:
            import model.phase4_v46_cartridge_left_brain as v46_mod

        torch.manual_seed(13105)
        tokenizer = CharTokenizer()
        d_z, d_model = 128, 32
        beats = [
            "Service Atlas calls Broker Nova.",
            "Broker Nova routes to Cache Helix.",
            "Water boils at 100 degrees Celsius.",
            "The quick brown fox jumps over the lazy dog.",
        ] * 6
        cart = AlphaBPECartridge.build(
            word_freq=None,
            train_beats=beats,
            vocab_size=180,
            min_frequency=1,
            max_passthrough=128,
            char_tok=tokenizer,
        )

        def _make_v46_pair() -> Any:
            lb = _make_tiny_left_bundle(tokenizer, d_z=d_z, d_model=d_model)
            return v46_mod.CartridgeLeftBrainV46(
                base=lb["broca"],
                length_predictor=lb["length_predictor"],
                stats=lb["stats"],
                lora_r=4,
                lora_alpha=4.0,
                lora_len_pred=True,
            )

        src = _make_v46_pair()
        piece_desc = torch.randn(cart.n_pieces, 32)
        piece_zgod = torch.randn(cart.n_pieces, d_model)
        src.mount_cartridge(cart, piece_desc=piece_desc, piece_zgod=piece_zgod)
        # Put non-zero values into LoRA B / gate / EN heads so round-trip is non-trivial
        with torch.no_grad():
            for p in src.trainable_parameters("all"):
                if p.is_floating_point():
                    p.normal_(mean=0.0, std=0.1)
        expected_bf16_ref = {
            k: (v.detach().cpu().to(torch.bfloat16).float() if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in src.adapter_state().items()
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            sf_path = os.path.join(tmp_dir, "v46_adapters_bf16.safetensors")
            src.save_adapter_weights(sf_path, storage_dtype=torch.bfloat16)

            # Confirm file on disk actually stores bfloat16 floating tensors
            raw_on_disk = real_load_file(sf_path, device="cpu")
            float_dtypes = {v.dtype for v in raw_on_disk.values() if v.is_floating_point()}
            self.assertEqual(float_dtypes, {torch.bfloat16})

            dst = _make_v46_pair()
            dst.mount_cartridge(cart, piece_desc=torch.zeros_like(piece_desc), piece_zgod=torch.zeros_like(piece_zgod))

            called_devices: List[Any] = []

            def _guarded_load_file(p: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
                called_devices.append(device)
                # Reject any non-CPU device (such as "mps" / "mps:0") just like safetensors_rust
                self.assertEqual(
                    device,
                    "cpu",
                    f"load_adapter_weights must always call safetensors load_file(..., device='cpu'), got {device!r}",
                )
                return real_load_file(p, device="cpu")

            with mock.patch("safetensors.torch.load_file", side_effect=_guarded_load_file):
                dst.load_adapter_weights(sf_path, strict=True)

            self.assertEqual(called_devices, ["cpu"])
            # All loaded params/buffers stay float32 and match bf16-rounded source exactly
            loaded_state = dst.adapter_state()
            self.assertEqual(set(loaded_state.keys()), set(expected_bf16_ref.keys()))
            for k, v in loaded_state.items():
                ref = expected_bf16_ref[k]
                if v.is_floating_point():
                    self.assertEqual(v.dtype, torch.float32, f"{k} expected float32, got {v.dtype}")
                    self.assertTrue(torch.isfinite(v).all(), f"{k} contains non-finite values")
                    self.assertLess(
                        float((v.cpu() - ref).abs().max().item()),
                        1e-6,
                        f"bf16->fp32 mismatch on {k}",
                    )

    # ------------------------------------------------------------------
    # 6. MPS-Safe `_encode_flat_ids_zgod`, `_encode_masked_grid` & Guard
    # ------------------------------------------------------------------
    def test_mps_safe_encode_flat_and_masked_grid_scatter_and_health_guard(self) -> None:
        import inspect

        try:
            import training.train_phase5_v6_reasoning_cuda_task_131 as train_mod
        except ModuleNotFoundError:
            import training.train_phase5_v6_reasoning_cuda as train_mod

        try:
            import model.phase5_v6_reasoning_deltanet_task_131 as dn_mod
        except ModuleNotFoundError:
            import model.phase5_v6_reasoning_deltanet as dn_mod

        # Static AST check: zero `.index_copy_` calls and zero literal `non_blocking=True` kwargs
        import ast
        import textwrap

        def _assert_no_unsafe_mps_calls(fn_obj: Any, label: str) -> None:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn_obj)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "index_copy_":
                    self.fail(f"{label} must not call .index_copy_()")
                if isinstance(node, ast.keyword) and node.arg == "non_blocking":
                    if isinstance(node.value, ast.Constant) and node.value.value is True:
                        self.fail(f"{label} must gate non_blocking=(device.type == 'cuda')")

        for fn in (
            train_mod._encode_flat_ids_zgod,
            train_mod._encode_masked_grid,
            train_mod.encode_reasoning_batch,
        ):
            _assert_no_unsafe_mps_calls(fn, fn.__name__)
        _assert_no_unsafe_mps_calls(
            dn_mod.Phase5V6ReasoningPlanner.compute_loss, "Phase5V6ReasoningPlanner.compute_loss"
        )

        torch.manual_seed(13106)
        device = torch.device("cpu")
        pad_id = 256
        d_z = 128
        encoder = _TinyP1Encoder(vocab_size=512, d_model=32, z_dim=d_z).eval()

        # 1) _encode_flat_ids_zgod with n = 53 > 32 (exercises length-sort + inverse scatter)
        n_rows, seq_cap = 53, 16
        flat_ids = torch.full((n_rows, seq_cap), pad_id, dtype=torch.long)
        for i in range(n_rows):
            ln = 1 + ((i * 7 + 3) % seq_cap)
            flat_ids[i, :ln] = torch.randint(1, 200, (ln,), dtype=torch.long)
        z_flat = train_mod._encode_flat_ids_zgod(
            encoder, flat_ids, pad_id=pad_id, device=device, chunk_size=13, use_bf16=False
        )
        self.assertEqual(tuple(z_flat.shape), (n_rows, d_z))
        # Direct reference without length-sorting
        z_ref = encoder.encode_dual(flat_ids, attention_mask=(flat_ids != pad_id).float())[
            "z_god"
        ].float()
        self.assertLess(float((z_flat - z_ref).abs().max().item()), 1e-5)
        self.assertTrue(bool((z_flat.norm(p=2, dim=-1) > 1.0).all().item()))

        # 2) _encode_masked_grid on 3D grid (B=4, S=5, L=12) with arbitrary mask (including empty row)
        ids_3d = torch.full((4, 5, 12), pad_id, dtype=torch.long)
        mask_3d = torch.tensor(
            [
                [True, False, True, False, True],
                [False, False, False, False, False],
                [False, True, True, True, False],
                [True, True, False, False, True],
            ],
            dtype=torch.bool,
        )
        for b in range(4):
            for s in range(5):
                if mask_3d[b, s]:
                    ln = 2 + ((b * 5 + s) % 10)
                    ids_3d[b, s, :ln] = torch.randint(1, 200, (ln,), dtype=torch.long)
        z_3d = train_mod._encode_masked_grid(
            encoder, ids_3d, mask_3d, pad_id=pad_id, device=device, use_bf16=False
        )
        self.assertEqual(tuple(z_3d.shape), (4, 5, d_z))
        for b in range(4):
            for s in range(5):
                if mask_3d[b, s]:
                    row_ids = ids_3d[b, s : s + 1]
                    ref = encoder.encode_dual(row_ids, attention_mask=(row_ids != pad_id).float())[
                        "z_god"
                    ].float()[0]
                    self.assertLess(float((z_3d[b, s] - ref).abs().max().item()), 1e-5)
                else:
                    self.assertEqual(float(z_3d[b, s].abs().max().item()), 0.0)

        # 3) _encode_masked_grid on 4D grid (B=3, S=4, M=5, L=10) with >32 valid entries
        ids_4d = torch.full((3, 4, 5, 10), pad_id, dtype=torch.long)
        mask_4d = torch.zeros((3, 4, 5), dtype=torch.bool)
        valid_cnt = 0
        for b in range(3):
            for s in range(4):
                for m in range(5):
                    if (b + s * 2 + m) % 5 != 0:
                        mask_4d[b, s, m] = True
                        ln = 1 + ((b * 13 + s * 5 + m * 3) % 10)
                        ids_4d[b, s, m, :ln] = torch.randint(1, 200, (ln,), dtype=torch.long)
                        valid_cnt += 1
        self.assertGreater(valid_cnt, 32)
        z_4d = train_mod._encode_masked_grid(
            encoder, ids_4d, mask_4d, pad_id=pad_id, device=device, use_bf16=False
        )
        self.assertEqual(tuple(z_4d.shape), (3, 4, 5, d_z))
        for b in range(3):
            for s in range(4):
                for m in range(5):
                    if mask_4d[b, s, m]:
                        row_ids = ids_4d[b, s, m : m + 1]
                        ref = encoder.encode_dual(
                            row_ids, attention_mask=(row_ids != pad_id).float()
                        )["z_god"].float()[0]
                        self.assertLess(float((z_4d[b, s, m] - ref).abs().max().item()), 1e-5)
                    else:
                        self.assertEqual(float(z_4d[b, s, m].abs().max().item()), 0.0)

        # 4) Health guard passes on valid batch and raises loudly on zeroed/NaN valid row
        healthy = {
            "ctx_z_raw": z_flat[:3],
            "ans_beat_z_raw": z_4d,
            "ans_beat_valid": mask_4d,
            "ans_sent_macro_z_raw": z_3d[:3, :4],
            "ans_sent_valid": mask_3d[:3, :4],
            "prompt_micro_z_raw": z_3d[:3],
            "prompt_micro_mask": mask_3d[:3],
        }
        s0_probe.assert_encoded_batch_healthy(healthy, min_norm=1e-3)

        broken_zero = dict(healthy)
        z_bad = z_4d.clone()
        # Zero out one valid entry
        first_valid = torch.nonzero(mask_4d, as_tuple=False)[1]
        z_bad[first_valid[0], first_valid[1], first_valid[2]] = 0.0
        broken_zero["ans_beat_z_raw"] = z_bad
        with self.assertRaisesRegex(RuntimeError, "ans_beat_z_raw"):
            s0_probe.assert_encoded_batch_healthy(broken_zero, min_norm=1e-3)

        broken_nan = dict(healthy)
        z_nan = z_4d.clone()
        z_nan[first_valid[0], first_valid[1], first_valid[2], 0] = float("nan")
        broken_nan["ans_beat_z_raw"] = z_nan
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            s0_probe.assert_encoded_batch_healthy(broken_nan, min_norm=1e-3)


if __name__ == "__main__":
    unittest.main()
