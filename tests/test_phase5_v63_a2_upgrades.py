"""Offline unit tests for Phase 5 v6.3 Route A Stage A2 Right-Brain Upgrades (#121).

Covers:
  1. Legacy v6 strict backward compatibility (zero extra state_dict keys when `use_soft_gs=False`).
  2. Warm-start compatibility (legacy v6 `.safetensors` / `.pt` -> v6.3 planner with ONLY
     `soft_gs_alpha_logit` missing and zero unexpected keys).
  3. Differentiable Soft Gram-Schmidt macro progression (`SoftTurnSpokenSubspaceDeflatorV6`,
     finite non-zero gradients to `soft_gs_alpha_logit`, bounded alpha, closed-loop & latent rollout).
  4. Non-empty `a_ids` floor (`a_ids_min_floor_spans=2`) under `sink_prob > 0.99` & `ptr_pi=0.0`
     plus strict `#040` permutation invariance (`max_diff == 0`).
  5. Margin-based whole-clause answer pointer supervision (`0.65/0.52/0.10` vs legacy `0.80/0.72/None`).
  6. Bilingual chunker + Phase 4 v4.5 closed-loop integration (`whole_word_lock`,
     `en_lexicon_penalty_weight`, `context_allowlist_texts`, `max_canvas_len`, `canvas_margin`,
     native Route A `coarse_proj_k` PCA projection) + `--v63_preset` CLI parsing + `.safetensors`
     export/load round-trip.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from typing import Any, Dict, List
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
    SoftTurnSpokenSubspaceDeflatorV6,
    build_clause_intact_knowledge_pool,
    export_phase5_v6_safetensors,
    load_phase5_v6_planner,
)
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
import training.train_phase5_v6_reasoning_cuda as train_v6


class _MockTinyTokenizer:
    pad_token_id = 256
    unk_token_id = 0
    vocab_size = 300

    @staticmethod
    def encode(text: str, add_special_tokens: bool = False) -> List[int]:
        _ = add_special_tokens
        return [int(b) for b in (text or "").encode("utf-8")]

    @staticmethod
    def decode(token_ids: List[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        raw = bytes([int(t) for t in token_ids if 0 <= int(t) < 256])
        return raw.decode("utf-8", errors="replace")


class _MockTinyP1Encoder(nn.Module):
    def __init__(self, vocab_size: int = 300, d_model: int = 64, z_dim: int = 64) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_z = int(z_dim)
        self.z_dim = int(z_dim)
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_z)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.emb(ids.clamp(0, self.vocab_size - 1)) * attention_mask.float().unsqueeze(-1)

    def encode_dual(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden: bool = False,
        center_subspace: bool = True,
    ) -> Dict[str, torch.Tensor]:
        _ = center_subspace
        m = attention_mask.float().unsqueeze(-1)
        h_tok = self.emb(ids.clamp(0, self.vocab_size - 1)) * m
        pooled = h_tok.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        z_raw = math.sqrt(float(self.d_z)) * F.normalize(
            self.proj(pooled), p=2, dim=-1, eps=1e-6
        )
        out: Dict[str, torch.Tensor] = {"z_god": z_raw}
        if return_hidden:
            out["h_tokens"] = h_tok
        return out


def _make_tiny_planner(**overrides: Any) -> Phase5V6ReasoningPlanner:
    cfg: Dict[str, Any] = dict(
        backbone_mode="gated_deltanet_ptrgen",
        d_z=64,
        d_model=64,
        cond_dim=64,
        principal_rank=16,
        num_modes=2,
        num_macro_layers=1,
        num_micro_layers=1,
        num_flow_layers=1,
        train_ode_steps=2,
        max_beats_per_sent=6,
        max_think_beats=4,
        deltanet_heads=4,
        deltanet_d_k=16,
        deltanet_d_v=16,
        d_sel=32,
        d_ptr=32,
        pure_scalar_gate=True,
    )
    cfg.update(overrides)
    return Phase5V6ReasoningPlanner(**cfg)


def _make_tiny_left_brain_bundle(
    d_z: int = 64,
    d_model: int = 64,
    vocab_size: int = 300,
    config_overrides: Dict[str, Any] | None = None,
    pca_basis: PrincipalSubspaceBasis | None = None,
) -> Dict[str, Any]:
    broca = SimplexFlowBrocaV43(
        d_z=d_z,
        d_model=d_model,
        d_macro=d_z,
        d_ctx=d_model,
        d_flow=64,
        d_ptr=32,
        n_layers=1,
        n_heads=4,
        vocab_size=vocab_size,
        max_beats=8,
        stabilize_bf16=True,
    ).eval()
    len_pred = AnchorV4ChunkLengthPredictor(
        d_z=d_z, d_model=d_model, d_macro=d_z, d_ctx=d_model, hidden_dim=64, max_beats=8
    ).eval()
    cfg: Dict[str, Any] = {
        "warm_start_t": 0.35,
        "max_canvas_len": 16,
        "canvas_margin": 4,
        "whole_word_lock": False,
        "en_lexicon_penalty_weight": 0.0,
    }
    if config_overrides:
        cfg.update(config_overrides)
    bundle: Dict[str, Any] = {
        "broca": broca,
        "length_predictor": len_pred,
        "config": cfg,
    }
    if pca_basis is not None:
        bundle["pca"] = pca_basis
    return bundle


def _make_multisent_batch(
    bsz: int = 3,
    d_z: int = 64,
    m_p: int = 5,
    s_max: int = 3,
    m_max: int = 2,
    t_th: int = 2,
) -> Dict[str, torch.Tensor]:
    rad = math.sqrt(float(d_z))
    p_z = rad * F.normalize(torch.randn(bsz, m_p, d_z), p=2, dim=-1)
    p_role = torch.zeros(bsz, m_p, dtype=torch.long)
    p_role[:, -1] = 1
    p_mask = torch.ones(bsz, m_p, dtype=torch.bool)
    need_think = torch.tensor([1.0 if i % 2 == 0 else 0.0 for i in range(bsz)])
    th_z = rad * F.normalize(torch.randn(bsz, t_th, d_z), p=2, dim=-1)
    th_val = torch.zeros(bsz, t_th, dtype=torch.bool)
    for i in range(bsz):
        if need_think[i] > 0.5:
            th_val[i, :] = True
    ans_macro = rad * F.normalize(torch.randn(bsz, s_max, d_z), p=2, dim=-1)
    ans_s_val = torch.ones(bsz, s_max, dtype=torch.bool)
    ans_beat = rad * F.normalize(torch.randn(bsz, s_max, m_max, d_z), p=2, dim=-1)
    ans_b_val = torch.ones(bsz, s_max, m_max, dtype=torch.bool)
    return {
        "prompt_beat_z_raw": p_z,
        "prompt_beat_role": p_role,
        "prompt_beat_mask": p_mask,
        "need_think": need_think,
        "think_beat_z_raw": th_z,
        "think_beat_valid": th_val,
        "ans_sent_macro_z_raw": ans_macro,
        "ans_sent_valid": ans_s_val,
        "ans_beat_z_raw": ans_beat,
        "ans_beat_valid": ans_b_val,
    }


class TestPhase5V63A2Upgrades(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261224)

    # ------------------------------------------------------------------
    # 1. Legacy v6 strict backward compatibility
    # ------------------------------------------------------------------
    def test_1_legacy_v6_backward_compatibility(self) -> None:
        torch.manual_seed(101)
        legacy_a = _make_tiny_planner(use_soft_gs=False)
        sd_a = legacy_a.state_dict()
        self.assertNotIn("soft_gs_alpha_logit", sd_a)
        self.assertEqual(float(legacy_a.current_soft_gs_alpha().item()), 0.0)
        self.assertEqual(legacy_a.a_ids_min_floor_spans, 0)
        self.assertFalse(legacy_a.use_bilingual_chunker)
        self.assertAlmostEqual(legacy_a.ans_copy_hi_thresh, 0.80, places=6)
        self.assertAlmostEqual(legacy_a.ans_copy_lo_thresh, 0.72, places=6)
        self.assertIsNone(legacy_a.ans_copy_margin_thresh)

        # Strict load into fresh default planner
        legacy_b = _make_tiny_planner()
        legacy_b.load_state_dict(sd_a, strict=True)
        self.assertEqual(set(legacy_a.state_dict().keys()), set(legacy_b.state_dict().keys()))

        # Export & reload without config JSON (pure state-dict inference)
        with tempfile.TemporaryDirectory() as td:
            sf_path, cfg_path = export_phase5_v6_safetensors(legacy_a, td, stem="legacy_v6")
            os.remove(cfg_path)
            loaded = load_phase5_v6_planner(sf_path, device="cpu")
            p_loaded = loaded["planner"]
            self.assertFalse(p_loaded.use_soft_gs)
            self.assertNotIn("soft_gs_alpha_logit", p_loaded.state_dict())
            for k, v in sd_a.items():
                self.assertTrue(torch.allclose(v, p_loaded.state_dict()[k], atol=1e-6))

    # ------------------------------------------------------------------
    # 2. Warm-start compatibility (legacy v6 -> v6.3)
    # ------------------------------------------------------------------
    def test_2_warm_start_legacy_into_v63(self) -> None:
        torch.manual_seed(202)
        legacy = _make_tiny_planner(use_soft_gs=False)
        legacy_sd = {k: v.detach().clone() for k, v in legacy.state_dict().items()}

        with tempfile.TemporaryDirectory() as td:
            sf_path, _ = export_phase5_v6_safetensors(legacy, td, stem="step_007000")
            pt_path = os.path.join(td, "resume_step_007000.pt")
            torch.save({"step": 7000, "planner_state_dict": legacy_sd}, pt_path)

            for ckpt_p in (sf_path, pt_path):
                v63 = _make_tiny_planner(
                    use_soft_gs=True,
                    soft_gs_alpha_max=0.58,
                    soft_gs_alpha_init_logit=0.25,
                    a_ids_min_floor_spans=2,
                    use_bilingual_chunker=True,
                    ans_copy_hi_thresh=0.65,
                    ans_copy_lo_thresh=0.52,
                    ans_copy_margin_thresh=0.10,
                    copy_snap_threshold=0.55,
                )
                ws_info = train_v6.load_warm_start_v6_weights(v63, ckpt_p)
                self.assertEqual(ws_info["missing_keys"], ["soft_gs_alpha_logit"])
                self.assertEqual(ws_info["unexpected_keys"], [])
                self.assertAlmostEqual(float(v63.soft_gs_alpha_logit.item()), 0.25, places=6)
                for k, v in legacy_sd.items():
                    self.assertTrue(
                        torch.allclose(v, v63.state_dict()[k], atol=1e-6),
                        f"Mismatch on warm-started key {k}",
                    )

            # Negative guard: unexpected key must raise RuntimeError
            bad_pt = os.path.join(td, "bad_unexpected.pt")
            bad_sd = dict(legacy_sd)
            bad_sd["rogue_extra_param"] = torch.zeros(1)
            torch.save({"planner_state_dict": bad_sd}, bad_pt)
            v63_bad = _make_tiny_planner(use_soft_gs=True)
            with self.assertRaises(RuntimeError):
                train_v6.load_warm_start_v6_weights(v63_bad, bad_pt)

            # Negative guard: disallowed missing key must raise RuntimeError
            bad_miss_pt = os.path.join(td, "bad_missing.pt")
            miss_sd = dict(legacy_sd)
            miss_sd.pop("ctx_proj.1.weight")
            torch.save({"planner_state_dict": miss_sd}, bad_miss_pt)
            with self.assertRaises(RuntimeError):
                train_v6.load_warm_start_v6_weights(v63_bad, bad_miss_pt)

    # ------------------------------------------------------------------
    # 3. Differentiable Soft Gram-Schmidt progression & rollouts
    # ------------------------------------------------------------------
    def test_3_soft_gs_progression_grads_and_rollout(self) -> None:
        # 3a. Direct SoftTurnSpokenSubspaceDeflatorV6 properties
        defl = SoftTurnSpokenSubspaceDeflatorV6(batch_size=2, d_z=32, r_max=8)
        e0 = F.normalize(torch.randn(2, 32), p=2, dim=-1)
        defl.push(e0)
        # Construct vector with known overlap to e0 + orthogonal component
        e1_raw = torch.randn(2, 32)
        e1_orth = F.normalize(e1_raw - (e1_raw * e0).sum(-1, keepdim=True) * e0, p=2, dim=-1)
        u_mix = F.normalize(0.8 * e0 + 0.6 * e1_orth, p=2, dim=-1)
        alpha_t = torch.tensor(0.5, requires_grad=True)
        u_soft, rho_abs = defl.soft_deflate(u_mix, alpha=alpha_t)
        self.assertTrue(torch.allclose(u_soft.norm(p=2, dim=-1), torch.ones(2), atol=1e-5))
        # Soft deflation reduces overlap with e0 while strictly preserving shared topic > 0
        cos_before = (u_mix * e0).sum(-1)
        cos_after = (u_soft * e0).sum(-1)
        self.assertTrue(bool((cos_after < cos_before).all()))
        self.assertTrue(bool((cos_after > 0.1).all()))
        self.assertTrue(torch.allclose(rho_abs, torch.full((2,), 0.6), atol=1e-4))
        (1.0 - (u_soft * e1_orth).sum(-1)).mean().backward()
        self.assertIsNotNone(alpha_t.grad)
        self.assertTrue(bool(torch.isfinite(alpha_t.grad)))
        self.assertGreater(abs(float(alpha_t.grad.item())), 1e-6)

        # 3b. Multi-sentence compute_loss gradient & alpha bounds
        torch.manual_seed(303)
        planner = _make_tiny_planner(
            use_soft_gs=True,
            soft_gs_alpha_max=0.58,
            soft_gs_alpha_init_logit=0.0,
            soft_gs_loss_weight=0.25,
        )
        alpha_init = float(planner.current_soft_gs_alpha().item())
        self.assertAlmostEqual(alpha_init, 0.29, places=5)
        self.assertGreater(alpha_init, 0.0)
        self.assertLess(alpha_init, 0.58)

        batch = _make_multisent_batch(bsz=3, d_z=64, m_p=5, s_max=3, m_max=2, t_th=2)
        loss, metrics = planner.compute_loss(**batch)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIn("loss_soft_gs", metrics)
        self.assertIn("soft_gs_alpha", metrics)
        self.assertGreater(metrics["loss_soft_gs"], 0.0)
        self.assertAlmostEqual(metrics["soft_gs_alpha"], 0.29, places=5)
        loss.backward()
        self.assertIsNotNone(planner.soft_gs_alpha_logit.grad)
        self.assertTrue(bool(torch.isfinite(planner.soft_gs_alpha_logit.grad)))
        self.assertGreater(abs(float(planner.soft_gs_alpha_logit.grad.item())), 1e-7)

        # Extreme logits remain strictly bounded in (0, soft_gs_alpha_max)
        with torch.no_grad():
            planner.soft_gs_alpha_logit.fill_(20.0)
            a_hi = float(planner.current_soft_gs_alpha().item())
            planner.soft_gs_alpha_logit.fill_(-20.0)
            a_lo = float(planner.current_soft_gs_alpha().item())
            planner.soft_gs_alpha_logit.fill_(0.0)
        self.assertLessEqual(a_hi, 0.58)
        self.assertGreater(a_hi, 0.57)
        self.assertGreaterEqual(a_lo, 0.0)
        self.assertLess(a_lo, 1e-5)

        # 3c. Latent multi-sentence rollout & closed-loop rollout: s==0 undistorted, s>=1 deflated
        planner.eval()
        planner_off = _make_tiny_planner(use_soft_gs=False).eval()
        sd_no_sgs = {k: v for k, v in planner.state_dict().items() if k != "soft_gs_alpha_logit"}
        planner_off.load_state_dict(sd_no_sgs, strict=True)

        lat_on = planner.rollout_latent_answer(
            prompt_beat_z_raw=batch["prompt_beat_z_raw"],
            prompt_beat_role=batch["prompt_beat_role"],
            prompt_beat_mask=batch["prompt_beat_mask"],
            force_zero_think=True,
            max_ans_sentences=3,
            max_ans_beats=2,
            turn_stop_threshold=1.1,
            flow_steps=2,
            deterministic=True,
            seed=77,
        )
        lat_off = planner_off.rollout_latent_answer(
            prompt_beat_z_raw=batch["prompt_beat_z_raw"],
            prompt_beat_role=batch["prompt_beat_role"],
            prompt_beat_mask=batch["prompt_beat_mask"],
            force_zero_think=True,
            max_ans_sentences=3,
            max_ans_beats=2,
            turn_stop_threshold=1.1,
            flow_steps=2,
            deterministic=True,
            seed=77,
        )
        # s == 0 macro MUST be identical (undistorted)
        self.assertTrue(torch.allclose(lat_on["u_macro_0"], lat_off["u_macro_0"], atol=1e-6))
        self.assertEqual(tuple(lat_on["ans_macros_u"].shape), (3, 3, 64))
        self.assertTrue(bool(torch.isfinite(lat_on["ans_macros_u"]).all()))

        # Closed-loop multi-sentence rollout runs cleanly with use_soft_gs=True
        tok = _MockTinyTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=300, d_model=64, z_dim=64).eval()
        lb = _make_tiny_left_brain_bundle(d_z=64, d_model=64, vocab_size=300)
        cl_out = planner.rollout_reasoning_closed_loop(
            prompt_texts=["Alpha routes to Beta. What is Beta?", "什么是哈希表？"],
            left_brain_bundle=lb,
            encoder=enc,
            tokenizer=tok,
            force_zero_think=True,
            max_ans_sentences=3,
            max_ans_beats_per_sent=1,
            max_ans_total_beats=3,
            beat_stop_threshold=0.0,
            turn_stop_threshold=1.1,
            k_simplex_candidates=1,
            num_rounds=1,
            ode_steps_per_round=2,
            flow_steps=2,
            deterministic_right_brain=True,
            seed=99,
        )
        self.assertEqual(len(cl_out["beat_traces"]), 3)
        self.assertEqual(len(cl_out["natural_texts"]), 2)

    # ------------------------------------------------------------------
    # 4. Non-empty a_ids floor + #040 permutation invariance
    # ------------------------------------------------------------------
    def test_4_a_ids_floor_and_permutation_invariance(self) -> None:
        torch.manual_seed(404)
        planner = _make_tiny_planner(a_ids_min_floor_spans=2).eval()
        # Force selector sink_prob > 0.99
        with torch.no_grad():
            planner.knowledge_selector.sink_logit.fill_(20.0)

        tok = _MockTinyTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=300, d_model=64, z_dim=64).eval()
        prompts = [
            "Alpha node connects to Beta gateway. Beta status is degraded. Gamma is healthy. Delta is standby. What is Alpha?"
        ]
        pool = build_clause_intact_knowledge_pool(
            prompt_texts=prompts,
            external_knowledge_texts=None,
            encoder=enc,
            tokenizer=tok,
            whitener=planner.whitener,
            device=torch.device("cpu"),
            max_span_tokens=32,
            pad_token_id=tok.pad_token_id,
        )
        s_cnt = int(pool.span_valid.sum().item())
        self.assertGreaterEqual(s_cnt, 4)

        z_m = torch.randn(1, 64)
        z_c = torch.randn(1, 64)
        ptr_u = F.normalize(torch.randn(1, 64), p=2, dim=-1)
        ptr_pi = torch.zeros(1)

        # Verify sink_prob really exceeds 0.99
        sc = planner.knowledge_selector.score_spans(z_m, z_c, pool)
        self.assertGreater(float(sc["sink_prob"].item()), 0.99)

        # Legacy floor=0 -> empty a_ids early-exit
        _, _, _, info_legacy = planner._select_and_pack_with_pointer(
            z_macro_sel_eff=z_m,
            z_chunk_sel_eff=z_c,
            frozen_pool=pool,
            ptr_u_copy=ptr_u,
            ptr_pi=ptr_pi,
            min_floor_spans=0,
        )
        self.assertEqual(info_legacy["active_token_lens"], [0])

        # v6.3 default floor=2 -> non-empty a_ids packing at least 2 top prompt spans
        a_tok_0, a_ids_0, a_mask_0, info_floor = planner._select_and_pack_with_pointer(
            z_macro_sel_eff=z_m,
            z_chunk_sel_eff=z_c,
            frozen_pool=pool,
            ptr_u_copy=ptr_u,
            ptr_pi=ptr_pi,
        )
        self.assertGreater(info_floor["active_token_lens"][0], 0)
        # Expect at least the sum of 2 spans' token lengths (shortest 2 valid spans)
        span_lens = sorted(int(pool.span_tok_mask[0, s].sum().item()) for s in range(s_cnt))
        self.assertGreaterEqual(info_floor["active_token_lens"][0], span_lens[0] + span_lens[1])

        # #040 strict permutation invariance across multiple random span permutations
        for perm_seed in (17, 42, 91, 137):
            perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(perm_seed))
            pool_perm = FrozenKnowledgePool.from_preencoded(
                span_z_wht=pool.span_z_wht[:, perm],
                span_valid=pool.span_valid[:, perm],
                span_tokens=pool.span_tokens[:, perm],
                span_ids=pool.span_ids[:, perm],
                span_tok_mask=pool.span_tok_mask[:, perm],
            )
            a_tok_p, a_ids_p, a_mask_p, info_p = planner._select_and_pack_with_pointer(
                z_macro_sel_eff=z_m,
                z_chunk_sel_eff=z_c,
                frozen_pool=pool_perm,
                ptr_u_copy=ptr_u,
                ptr_pi=ptr_pi,
            )
            self.assertEqual(info_p["active_token_lens"], info_floor["active_token_lens"])
            self.assertEqual(int((a_ids_0 - a_ids_p).abs().max().item()), 0)
            self.assertTrue(bool(torch.equal(a_mask_0, a_mask_p)))
            self.assertEqual(float((a_tok_0 - a_tok_p).abs().max().item()), 0.0)

    # ------------------------------------------------------------------
    # 5. Margin-based whole-clause pointer supervision
    # ------------------------------------------------------------------
    def test_5_margin_based_pointer_supervision(self) -> None:
        planner = _make_tiny_planner(
            ans_copy_hi_thresh=0.65,
            ans_copy_lo_thresh=0.52,
            ans_copy_margin_thresh=0.10,
        )
        d_z = 64
        # Build orthonormal basis vectors e0, e1, e2, e3
        eye = torch.eye(d_z)
        e0, e1, e2, e3 = eye[0], eye[1], eye[2], eye[3]

        # Row 0: best_sim=0.60, second_sim=0.45 (margin=0.15 >= 0.10) -> v6.3 copy, legacy non-copy!
        # Row 1: best_sim=0.60, second_sim=0.56 (margin=0.04 < 0.10) -> non-copy in both!
        # Row 2: best_sim=0.70, second_sim=0.68 (>= 0.65 hi_thresh) -> v6.3 copy, legacy non-copy!
        u_tgt = torch.stack([e0, e0, e0], dim=0)  # (3, d_z)

        def _vec_with_cos(c: float, orth_dir: torch.Tensor) -> torch.Tensor:
            return c * e0 + math.sqrt(max(1.0 - c * c, 0.0)) * orth_dir

        prompt_u = torch.stack(
            [
                torch.stack([_vec_with_cos(0.45, e1), _vec_with_cos(0.60, e2), _vec_with_cos(0.10, e3)]),
                torch.stack([_vec_with_cos(0.60, e1), _vec_with_cos(0.56, e2), _vec_with_cos(0.10, e3)]),
                torch.stack([_vec_with_cos(0.68, e1), _vec_with_cos(0.10, e2), _vec_with_cos(0.70, e3)]),
            ],
            dim=0,
        )  # (3, 3, d_z)
        prompt_mask = torch.ones(3, 3, dtype=torch.bool)
        active_mask = torch.ones(3, dtype=torch.bool)
        ptr_out = {
            "all_logits": torch.zeros(3, 4),
            "ptr_gate_logit": torch.zeros(3),
            "pi": torch.full((3,), 0.5),
            "u_copy_unit": u_tgt.clone(),
            "has_any_eff": torch.ones(3, dtype=torch.bool),
        }

        # Legacy thresholds (0.80 / 0.72 / None)
        _, _, _, _, best_idx_leg, is_copy_leg = planner._compute_pointer_step_losses(
            ptr_out=ptr_out,
            u_tgt=u_tgt,
            mu_gen=u_tgt,
            prompt_u=prompt_u,
            prompt_mask=prompt_mask,
            active_mask=active_mask,
            copy_hi_thresh=0.80,
            copy_lo_thresh=0.72,
            margin_thresh=None,
        )
        self.assertEqual(is_copy_leg.tolist(), [False, False, False])

        # v6.3 thresholds (0.65 / 0.52 / 0.10)
        _, _, _, _, best_idx_v63, is_copy_v63 = planner._compute_pointer_step_losses(
            ptr_out=ptr_out,
            u_tgt=u_tgt,
            mu_gen=u_tgt,
            prompt_u=prompt_u,
            prompt_mask=prompt_mask,
            active_mask=active_mask,
            copy_hi_thresh=planner.ans_copy_hi_thresh,
            copy_lo_thresh=planner.ans_copy_lo_thresh,
            margin_thresh=planner.ans_copy_margin_thresh,
        )
        self.assertEqual(is_copy_v63.tolist(), [True, False, True])
        self.assertEqual(best_idx_v63.tolist(), [1, 0, 2])
        self.assertEqual(best_idx_leg.tolist(), [1, 0, 2])

    # ------------------------------------------------------------------
    # 6. Bilingual chunker + v4.5 closed-loop + Route A coarse proj + CLI + round-trip
    # ------------------------------------------------------------------
    def test_6_bilingual_v45_closed_loop_cli_and_safetensors_roundtrip(self) -> None:
        tok = _MockTinyTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=300, d_model=64, z_dim=64).eval()

        # 6a. Bilingual chunker keeps English whole words <=36t & Chinese <=12t
        en_text = "Lamborghini Aventador accelerates rapidly along the coastal highway."
        zh_text = "人工智能正在快速改变现代软件工程与科学研究的工作方式。"
        en_decomposed = train_v6.decompose_target_into_macro_and_beats(
            en_text, tok, max_sent_chars=120, max_beats_per_sent=8,
            target_chunk_tokens=10, max_chunk_tokens=36, use_bilingual_chunker=True,
        )
        en_beats = [b for _, bs in en_decomposed for b in bs]
        self.assertEqual("".join(en_beats), en_text)
        # Whole words intact (Lamborghini is 11 chars, Aventador 9 chars, accelerates 11 chars)
        self.assertTrue(any("Lamborghini" in b for b in en_beats))
        self.assertTrue(any("Aventador" in b for b in en_beats))
        self.assertLessEqual(len(en_beats), 3)

        zh_decomposed = train_v6.decompose_target_into_macro_and_beats(
            zh_text, tok, max_sent_chars=120, max_beats_per_sent=12,
            target_chunk_tokens=10, max_chunk_tokens=36, use_bilingual_chunker=True,
        )
        zh_beats = [b for _, bs in zh_decomposed for b in bs]
        self.assertEqual("".join(zh_beats), zh_text)
        for zb in zh_beats:
            self.assertLessEqual(len(tok.encode(zb)), 12)

        # 6b. Phase 4 v4.5 closed-loop integration + native Route A coarse projection
        v63 = _make_tiny_planner(
            use_soft_gs=True,
            soft_gs_alpha_max=0.58,
            soft_gs_alpha_init_logit=0.35,
            soft_gs_loss_weight=0.25,
            a_ids_min_floor_spans=2,
            use_bilingual_chunker=True,
            max_en_chunk_tokens=36,
            ans_copy_hi_thresh=0.65,
            ans_copy_lo_thresh=0.52,
            ans_copy_margin_thresh=0.10,
            copy_snap_threshold=0.55,
        ).eval()

        pca = PrincipalSubspaceBasis(d_z=64)
        pca.fit(torch.randn(128, 64))
        lb = _make_tiny_left_brain_bundle(
            d_z=64,
            d_model=64,
            vocab_size=300,
            config_overrides={
                "whole_word_lock": True,
                "en_lexicon_penalty_weight": 0.15,
                "max_canvas_len": 40,
                "canvas_margin": 6,
            },
            pca_basis=pca,
        )

        # Spy on sample_simplex_best_of_k_p1 and pca.truncate_and_lift
        captured_kwargs: List[Dict[str, Any]] = []
        orig_sample_fn = sys.modules["model.phase5_v6_reasoning_deltanet"].sample_simplex_best_of_k_p1
        pca_calls: List[int] = []
        orig_trunc = pca.truncate_and_lift

        def _spy_sample(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            captured_kwargs.append(dict(kwargs))
            return orig_sample_fn(*args, **kwargs)

        def _spy_trunc(z_wht: torch.Tensor, k: int, whitener: Any) -> Any:
            pca_calls.append(int(k))
            return orig_trunc(z_wht, k, whitener)

        prompts = ["Service Atlas calls Broker Nova.", "什么是哈希表？"]
        with (
            mock.patch.object(
                sys.modules["model.phase5_v6_reasoning_deltanet"],
                "sample_simplex_best_of_k_p1",
                side_effect=_spy_sample,
            ),
            mock.patch.object(pca, "truncate_and_lift", side_effect=_spy_trunc),
        ):
            roll = v63.rollout_reasoning_closed_loop(
                prompt_texts=prompts,
                left_brain_bundle=lb,
                encoder=enc,
                tokenizer=tok,
                force_zero_think=True,
                max_ans_sentences=2,
                max_ans_beats_per_sent=1,
                max_ans_total_beats=2,
                beat_stop_threshold=0.0,
                turn_stop_threshold=1.1,
                k_simplex_candidates=1,
                num_rounds=1,
                ode_steps_per_round=2,
                flow_steps=2,
                deterministic_right_brain=True,
                coarse_proj_k=16,
                coarse_pi_threshold=1.1,  # force free-gen projection check
                seed=123,
            )

        self.assertGreaterEqual(len(captured_kwargs), 2)
        for kw in captured_kwargs:
            self.assertTrue(kw["whole_word_lock"])
            self.assertAlmostEqual(kw["en_lexicon_penalty_weight"], 0.15, places=6)
            self.assertEqual(kw["max_canvas_len"], 40)
            self.assertEqual(kw["canvas_margin"], 6)
            self.assertEqual(list(kw["context_allowlist_texts"]), prompts)
        self.assertGreaterEqual(len(pca_calls), 2)
        self.assertTrue(all(k == 16 for k in pca_calls))
        self.assertEqual(len(roll["beat_traces"]), 2)

        # Verify attach_p4_pca_basis_if_present reads pca.* from safetensors
        with tempfile.TemporaryDirectory() as td:
            from safetensors.torch import save_file

            p4_sf = os.path.join(td, "broca_v45.safetensors")
            save_file(pca.to_safetensors_dict(), p4_sf)
            bundle_probe: Dict[str, Any] = {}
            loaded_pca = train_v6.attach_p4_pca_basis_if_present(
                bundle_probe, p4_sf, torch.device("cpu")
            )
            self.assertIsNotNone(loaded_pca)
            self.assertIn("pca", bundle_probe)
            self.assertTrue(torch.allclose(loaded_pca.V_all, pca.V_all, atol=1e-6))

        # 6c. --v63_preset CLI parsing (defaults, preset, and explicit override precedence)
        legacy_args = train_v6.parse_args(["--p1_ckpt", "p1.pt", "--p4_ckpt", "p4.sf"])
        self.assertFalse(legacy_args.v63_preset)
        self.assertFalse(legacy_args.use_soft_gs)
        self.assertEqual(legacy_args.a_ids_min_floor_spans, 0)
        self.assertFalse(legacy_args.use_bilingual_chunker)
        self.assertAlmostEqual(legacy_args.ans_copy_hi_thresh, 0.80, places=6)
        self.assertAlmostEqual(legacy_args.ans_copy_lo_thresh, 0.72, places=6)
        self.assertIsNone(legacy_args.ans_copy_margin_thresh)
        self.assertAlmostEqual(legacy_args.copy_snap_threshold, 0.80, places=6)
        self.assertEqual(legacy_args.max_sent_chars, 88)
        self.assertEqual(legacy_args.kb_span_tokens, 28)
        self.assertEqual(legacy_args.max_chunk_tokens, 12)
        self.assertIsNone(legacy_args.eval_coarse_proj_k)

        v63_args = train_v6.parse_args(["--p1_ckpt", "p1.pt", "--p4_ckpt", "p4.sf", "--v63_preset"])
        self.assertTrue(v63_args.v63_preset)
        self.assertTrue(v63_args.use_soft_gs)
        self.assertEqual(v63_args.a_ids_min_floor_spans, 2)
        self.assertTrue(v63_args.use_bilingual_chunker)
        self.assertAlmostEqual(v63_args.ans_copy_hi_thresh, 0.65, places=6)
        self.assertAlmostEqual(v63_args.ans_copy_lo_thresh, 0.52, places=6)
        self.assertAlmostEqual(v63_args.ans_copy_margin_thresh, 0.10, places=6)
        self.assertAlmostEqual(v63_args.copy_snap_threshold, 0.55, places=6)
        self.assertEqual(v63_args.max_sent_chars, 120)
        self.assertEqual(v63_args.kb_span_tokens, 40)
        self.assertEqual(v63_args.max_chunk_tokens, 36)
        self.assertEqual(v63_args.eval_coarse_proj_k, 128)

        # Explicit user overrides beat --v63_preset
        override_args = train_v6.parse_args(
            [
                "--p1_ckpt", "p1.pt",
                "--p4_ckpt", "p4.sf",
                "--v63_preset",
                "--no-use_soft_gs",
                "--copy_snap_threshold", "0.62",
                "--a_ids_min_floor_spans", "3",
            ]
        )
        self.assertFalse(override_args.use_soft_gs)
        self.assertAlmostEqual(override_args.copy_snap_threshold, 0.62, places=6)
        self.assertEqual(override_args.a_ids_min_floor_spans, 3)
        self.assertTrue(override_args.use_bilingual_chunker)  # untouched preset flag stays True

        # 6d. export_phase5_v6_safetensors / load_phase5_v6_planner full round-trip
        with tempfile.TemporaryDirectory() as td:
            sf_path, cfg_path = export_phase5_v6_safetensors(v63, td, stem="v63_roundtrip")
            loaded = load_phase5_v6_planner(sf_path, device="cpu")
            p2 = loaded["planner"]
            self.assertTrue(p2.use_soft_gs)
            self.assertAlmostEqual(p2.soft_gs_alpha_max, 0.58, places=6)
            self.assertAlmostEqual(p2.soft_gs_alpha_init_logit, 0.35, places=6)
            self.assertAlmostEqual(p2.soft_gs_loss_weight, 0.25, places=6)
            self.assertEqual(p2.a_ids_min_floor_spans, 2)
            self.assertTrue(p2.use_bilingual_chunker)
            self.assertEqual(p2.max_en_chunk_tokens, 36)
            self.assertAlmostEqual(p2.ans_copy_hi_thresh, 0.65, places=6)
            self.assertAlmostEqual(p2.ans_copy_lo_thresh, 0.52, places=6)
            self.assertAlmostEqual(p2.ans_copy_margin_thresh, 0.10, places=6)
            self.assertAlmostEqual(p2.copy_snap_threshold, 0.55, places=6)
            self.assertAlmostEqual(
                float(p2.soft_gs_alpha_logit.item()),
                float(v63.soft_gs_alpha_logit.item()),
                places=6,
            )

            # Even without config JSON, load_phase5_v6_planner infers use_soft_gs from state_dict!
            os.remove(cfg_path)
            loaded_nocfg = load_phase5_v6_planner(sf_path, device="cpu")
            self.assertTrue(loaded_nocfg["planner"].use_soft_gs)
            self.assertAlmostEqual(
                float(loaded_nocfg["planner"].soft_gs_alpha_logit.item()),
                float(v63.soft_gs_alpha_logit.item()),
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
