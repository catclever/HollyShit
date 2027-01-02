#!/usr/bin/env python3
"""CPU Unit Tests for Task #148 Pure t=0 Masked Simplex T2 (b=1) Causal Diagnosis Probe."""

from __future__ import annotations

import ast
import json
import math
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from experiments.phase5_v6_reasoning import (
        pure_mask_t2_causal_diagnosis_probe_task_148 as diag_mod,
    )
    from experiments.phase5_v6_reasoning.pure_mask_t2_causal_diagnosis_probe_task_148 import (
        LONG_POS_BUCKETS,
        SHORT_POS_BUCKETS,
        _aggregate_positional_buckets,
        _build_synthetic_external_audit,
        _build_synthetic_pair_dataset,
        build_arg_parser,
        build_deranged_swap_indices,
        build_or_load_gt_zgod_cache,
        build_temperature_sweep_specs,
        compute_crossover_length,
        compute_multi_table_bigram_hits,
        compute_noise_vs_capacity_attribution,
        compute_phrase_repetition_metrics,
        encode_external_long_beats,
        evaluate_long_beat_decode_and_half_split_condswap,
        evaluate_positional_z_dependency,
        run_module2_reaudit_146_report,
        run_t2_causal_diagnosis_probe,
        split_utf8_safe_halves,
        temporary_ladder_sampling_config,
        train_t2_oraclegt_b1,
        whiten_z_god,
    )
except ImportError:
    from experiments.phase5_v6_reasoning import (
        pure_mask_t2_causal_diagnosis_probe as diag_mod,
    )
    from experiments.phase5_v6_reasoning.pure_mask_t2_causal_diagnosis_probe import (
        LONG_POS_BUCKETS,
        SHORT_POS_BUCKETS,
        _aggregate_positional_buckets,
        _build_synthetic_external_audit,
        _build_synthetic_pair_dataset,
        build_arg_parser,
        build_deranged_swap_indices,
        build_or_load_gt_zgod_cache,
        build_temperature_sweep_specs,
        compute_crossover_length,
        compute_multi_table_bigram_hits,
        compute_noise_vs_capacity_attribution,
        compute_phrase_repetition_metrics,
        encode_external_long_beats,
        evaluate_long_beat_decode_and_half_split_condswap,
        evaluate_positional_z_dependency,
        run_module2_reaudit_146_report,
        run_t2_causal_diagnosis_probe,
        split_utf8_safe_halves,
        temporary_ladder_sampling_config,
        train_t2_oraclegt_b1,
        whiten_z_god,
    )

from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import _build_synthetic_tiny_env
from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
    _max_base_param_abs_diff,
    _snapshot_base_params_cpu,
)
from experiments.phase5_v6_reasoning.semi_parallel_lora_probe import (
    _is_token_seq_strict_utf8,
    build_cond_swap_pairs,
)
from model.pure_mask_block_ladder_lora_v1 import (
    ARM_T2_B1,
    PureMaskBlockLadderBrocaV1,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import set_seed


class TestPureMaskT2CausalDiagnosisProbe148(unittest.TestCase):
    """6 targeted CPU unit tests covering all 3 diagnostic modules, #120, zero-leak & MPS AST safety."""

    def _assert_all_finite(self, obj: Any, path: str = "root") -> None:
        if isinstance(obj, float):
            self.assertTrue(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_all_finite(v, path=f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                self._assert_all_finite(v, path=f"{path}[{i}]")

    def _make_tiny_bundle(self, seed: int = 148) -> Dict[str, Any]:
        set_seed(seed)
        device = torch.device("cpu")
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=seed)
        encoder = syn["encoder"].eval()
        left_bundle = syn["left_bundle"]
        g_mean = left_bundle["stats"]["g_mean"].detach().float().cpu().reshape(-1)
        g_std = left_bundle["stats"]["g_std"].detach().float().cpu().reshape(-1)
        ladder = PureMaskBlockLadderBrocaV1(
            base=left_bundle["broca"],
            length_predictor=left_bundle.get("length_predictor"),
            lora_r=4,
            lora_alpha=4.0,
            identical_adapter_init=True,
        ).eval()
        pair_ds, train_recs = _build_synthetic_pair_dataset(
            encoder=encoder,
            tokenizer=tokenizer,
            g_mean=g_mean,
            g_std=g_std,
            n_train=12,
            n_val=8,
            seed=seed,
        )
        return {
            "device": device,
            "tokenizer": tokenizer,
            "syn": syn,
            "encoder": encoder,
            "left_bundle": left_bundle,
            "g_mean": g_mean,
            "g_std": g_std,
            "ladder": ladder,
            "pair_ds": pair_ds,
            "train_recs": train_recs,
        }

    # ------------------------------------------------------------------
    # Test 1: Module 1 3x2 Attribution Math + Frozen #098 + Pure t=0 Pre-Hook Zero Leak
    # ------------------------------------------------------------------
    def test_1_module1_3x2_attribution_frozen_098_and_pure_t0_prehook(self) -> None:
        def _mock_mat(
            arm1_arm1: float,
            arm1_gt: float,
            ora_gt: float,
            ora_arm1: float,
        ) -> Dict[str, Dict[str, Dict[str, Any]]]:
            return {
                "S0_Frozen098": {"Eval_Arm1": {"val_ce_t0": 7.8}, "Eval_GT": {"val_ce_t0": 7.5}},
                "T2_Arm1_B1": {"Eval_Arm1": {"val_ce_t0": arm1_arm1}, "Eval_GT": {"val_ce_t0": arm1_gt}},
                "T2_OracleGT_B1": {"Eval_Arm1": {"val_ce_t0": ora_arm1}, "Eval_GT": {"val_ce_t0": ora_gt}},
            }

        # Case A: Primarily Right Brain
        a_rb = compute_noise_vs_capacity_attribution(_mock_mat(4.30, 3.10, 2.30, 4.70))
        self.assertEqual(a_rb["verdict"], "BOTTLENECK_PRIMARILY_RIGHT_BRAIN")
        self.assertAlmostEqual(a_rb["right_brain_noise_drop_nats"], 2.00, places=6)
        self.assertAlmostEqual(a_rb["distribution_mismatch_penalty_nats"], 0.80, places=6)
        self.assertAlmostEqual(a_rb["right_brain_noise_pct_of_excess_above_2"], 2.00 / 2.30, places=5)

        # Case B: Primarily Left Brain
        a_lb = compute_noise_vs_capacity_attribution(_mock_mat(4.20, 4.00, 3.90, 4.30))
        self.assertEqual(a_lb["verdict"], "BOTTLENECK_PRIMARILY_LEFT_BRAIN")
        self.assertAlmostEqual(a_lb["right_brain_noise_drop_nats"], 0.30, places=6)

        # Case C: Joint Both
        a_jt = compute_noise_vs_capacity_attribution(_mock_mat(4.30, 3.50, 3.00, 4.50))
        self.assertEqual(a_jt["verdict"], "BOTTLENECK_JOINT_BOTH")

        # Verify GT z_god cache + Pure t=0 zero-leak forward pre-hook + #120 frozen base diff == 0.0
        b = self._make_tiny_bundle(seed=101)
        ladder = b["ladder"]
        base_snap = _snapshot_base_params_cpu(ladder)

        with tempfile.TemporaryDirectory() as tmpd:
            gt_cache_path = os.path.join(tmpd, "gt_cache.pt")
            gt_cache = build_or_load_gt_zgod_cache(
                pair_dataset=b["pair_ds"],
                encoder=b["encoder"],
                g_mean=b["g_mean"],
                g_std=b["g_std"],
                cache_path=gt_cache_path,
                device=b["device"],
                batch_size=8,
                rebuild=True,
            )
            self.assertTrue(os.path.isfile(gt_cache_path))
            # Reload check
            gt_reloaded = build_or_load_gt_zgod_cache(
                pair_dataset=b["pair_ds"],
                encoder=b["encoder"],
                g_mean=b["g_mean"],
                g_std=b["g_std"],
                cache_path=gt_cache_path,
                device=b["device"],
                batch_size=8,
                rebuild=False,
            )
            self.assertTrue(
                torch.allclose(
                    gt_cache["train"]["z_chunk_gt_wht"],
                    gt_reloaded["train"]["z_chunk_gt_wht"],
                    atol=1e-6,
                )
            )
            # Verify exact whitening formula match
            wht_check = whiten_z_god(gt_cache["val"]["z_chunk_gt_raw"], b["g_mean"], b["g_std"])
            self.assertTrue(torch.allclose(wht_check, gt_cache["val"]["z_chunk_gt_wht"], atol=1e-6))

            # Forward pre-hook asserting strict zero #142 leak (z_t == 0 and t_slot == 0 on all unlocked slots)
            hook_calls = 0

            def _zero_leak_prehook(_mod: Any, args: Any, kwargs: Any) -> None:
                nonlocal hook_calls
                hook_calls += 1
                z_t = args[0]
                t_slot = args[1]
                locked_mask = kwargs.get("locked_mask")
                self.assertIsNotNone(locked_mask)
                unlocked = locked_mask < 0.5
                if bool(unlocked.any()):
                    self.assertEqual(float(z_t[unlocked].abs().max().item()), 0.0)
                    self.assertEqual(float(t_slot[unlocked].abs().max().item()), 0.0)

            handle = ladder.base.register_forward_pre_hook(_zero_leak_prehook, with_kwargs=True)
            try:
                ckpt_path = os.path.join(tmpd, "t2_oraclegt_b1_lora.pt")
                summary = train_t2_oraclegt_b1(
                    ladder_broca=ladder,
                    train_split=b["pair_ds"]["train"],
                    z_chunk_gt_wht_train=gt_cache["train"]["z_chunk_gt_wht"],
                    encoder=b["encoder"],
                    device=b["device"],
                    steps=2,
                    batch_size=4,
                    lr=3e-4,
                    max_train_canvas_len=24,
                    oracle_ckpt_path=ckpt_path,
                    retrain=True,
                    seed=42,
                )
            finally:
                handle.remove()

            self.assertEqual(hook_calls, 2)
            self.assertTrue(os.path.isfile(ckpt_path))
            self.assertFalse(summary["reused_checkpoint"])
            self.assertEqual(_max_base_param_abs_diff(ladder, base_snap), 0.0)

    # ------------------------------------------------------------------
    # Test 2: External Bigram + Phrase-Loop Metrics Catching Clause Loops Where NonStut == 1.0
    # ------------------------------------------------------------------
    def test_2_external_bigram_and_phrase_loop_metrics_and_146_reaudit(self) -> None:
        clean_zh = "人工智能系统通过多层结构学习语义并生成自然流畅的中文句子。"
        m_clean = compute_phrase_repetition_metrics(clean_zh)
        self.assertAlmostEqual(m_clean["char_non_stut"], 1.0, places=6)
        self.assertEqual(m_clean["rep_2gram_rate"], 0.0)
        self.assertEqual(m_clean["rep_3gram_rate"], 0.0)
        self.assertEqual(m_clean["rep_4gram_rate"], 0.0)
        self.assertEqual(m_clean["max_span_loop_len"], 0.0)

        # Prompt example: 2-gram phrase repetition with ZERO adjacent char stutter
        phrase_loop_2g = "需要先准确评估，需先是准确的诊断，需要准确诊断"
        m_p2 = compute_phrase_repetition_metrics(phrase_loop_2g)
        self.assertAlmostEqual(m_p2["char_non_stut"], 1.0, places=6)
        self.assertGreater(m_p2["rep_2gram_rate"], 0.20)
        self.assertLess(m_p2["unique_char_ratio"], 0.60)

        # Clause-level loop (4+ char span repeat) with ZERO adjacent char stutter (`NonStut == 1.0`)
        clause_loop = "需要先准确诊断，需先是准确的诊断，需要先准确诊断"
        m_cl = compute_phrase_repetition_metrics(clause_loop)
        self.assertAlmostEqual(m_cl["char_non_stut"], 1.0, places=6)
        self.assertGreater(m_cl["rep_3gram_rate"], 0.15)
        self.assertGreater(m_cl["rep_4gram_rate"], 0.10)
        self.assertGreaterEqual(m_cl["max_span_loop_len"], 4.0)

        # Real #146 showcase loop example ("所以时间为25" repeats across 7 chars, NonStut == 1.0)
        real_146_loop = "每小时为25吨，所以时间为25小时，所以时间为25分"
        m_146 = compute_phrase_repetition_metrics(real_146_loop)
        self.assertAlmostEqual(m_146["char_non_stut"], 1.0, places=6)
        self.assertGreater(m_146["rep_3gram_rate"], 0.15)
        self.assertGreater(m_146["rep_4gram_rate"], 0.10)
        self.assertGreaterEqual(m_146["max_span_loop_len"], 7.0)

        # Multi-table bigram inflation check: Train_BgHit inflated relative to Ext_BgHit_ge5
        train_tbl = frozenset({"准确", "诊断", "评估", "需先"})
        ext_ge2 = frozenset({"准确", "诊断", "评估"})
        ext_ge5 = frozenset({"准确", "诊断"})
        hits = compute_multi_table_bigram_hits([phrase_loop_2g], ext_ge2, ext_ge5, train_tbl)
        self.assertGreater(hits["train_bghit"], hits["ext_bghit_ge5"])
        self.assertGreater(hits["train_minus_ext_ge5"], 0.0)

        # Mock #146 report JSON re-audit check
        with tempfile.TemporaryDirectory() as tmpd:
            mock_path = os.path.join(tmpd, "mock_146.json")
            with open(mock_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "arms": [
                            {
                                "arm": "S0_Frozen098",
                                "zh_showcase": [{"reference_text": clean_zh, "answer_text": real_146_loop}],
                                "zh_val_samples": [{"reference_text": clean_zh, "answer_text": clause_loop}],
                            },
                            {
                                "arm": "T2_PureMask_B1",
                                "zh_showcase": [{"reference_text": clean_zh, "answer_text": clause_loop}],
                                "zh_val_samples": [{"reference_text": clean_zh, "answer_text": phrase_loop_2g}],
                            },
                        ]
                    },
                    f,
                    ensure_ascii=False,
                )
            reaud = run_module2_reaudit_146_report(mock_path, ext_ge2, ext_ge5, train_tbl)
            self.assertTrue(reaud["available"])
            self.assertEqual([r["arm"] for r in reaud["rows"]], ["GT_Natural_ZH", "S0_Frozen098", "T2_PureMask_B1"])
            self.assertGreaterEqual(reaud["rows"][2]["combined"]["max_span_loop_len"], 3.0)

    # ------------------------------------------------------------------
    # Test 3: Temperature Sweep `top_k=vocab_size` Non-Truncation & Greedy Determinism
    # ------------------------------------------------------------------
    def test_3_temperature_sweep_full_softmax_non_truncation_and_greedy_determinism(self) -> None:
        b = self._make_tiny_bundle(seed=103)
        ladder = b["ladder"]
        v_size = int(ladder.vocab_size)

        specs = build_temperature_sweep_specs(v_size)
        self.assertEqual(len(specs), 4)
        for sp in specs:
            self.assertGreaterEqual(int(sp["top_k"]), 1, "top_k must NEVER be 0 (clamps to 1 greedy!)")
        full_sp = specs[-1]
        self.assertAlmostEqual(float(full_sp["sample_temp"]), 1.0, places=6)
        self.assertEqual(int(full_sp["top_k"]), v_size)

        # Verify `_apply_topk_gumbel_perturbation` with top_k=vocab_size actually samples tail tokens
        # (non-truncation) whereas top_k=1 collapses to deterministic argmax
        probs = torch.full((4, 6, v_size), 1.0 / float(v_size), dtype=torch.float32)
        probs[:, :, 300] = 0.05
        probs = probs / probs.sum(dim=-1, keepdim=True)
        samp_mask = torch.tensor([True, True, True, True], dtype=torch.bool)
        g_a = torch.Generator(device="cpu").manual_seed(77)
        p_top1 = ladder._apply_topk_gumbel_perturbation(
            probs, samp_mask, sample_temp=1.0, top_k=1, pad_idx=256, generator=g_a
        )
        g_b = torch.Generator(device="cpu").manual_seed(77)
        p_full = ladder._apply_topk_gumbel_perturbation(
            probs, samp_mask, sample_temp=1.0, top_k=v_size, pad_idx=256, generator=g_b
        )
        # top_k=1 forces token 300 to win every single slot
        self.assertTrue(bool((p_top1.argmax(dim=-1) == 300).all()))
        # top_k=vocab_size allows diverse non-300 tokens across the full vocabulary
        self.assertGreater(int((p_full.argmax(dim=-1) != 300).sum().item()), 0)

        # Verify K=1, T=0.0 pure greedy determinism across different seeds + context restoration
        orig_t = float(ladder.default_sample_temp)
        orig_k = int(ladder.default_top_k)
        ladder.set_arm_mode(ARM_T2_B1)
        zc = b["pair_ds"]["val"]["z_chunk_arm1_wht"][:2]
        with temporary_ladder_sampling_config(ladder, sample_temp=0.0, top_k=1):
            self.assertEqual(float(ladder.default_sample_temp), 0.0)
            self.assertEqual(int(ladder.default_top_k), 1)
            out1 = ladder.sample_batch_revisable(
                z_chunk_wht=zc,
                use_true_len=True,
                true_len=torch.tensor([6, 6], dtype=torch.long),
                max_canvas_len=12,
                tokenizer=b["tokenizer"],
                generator=torch.Generator(device="cpu").manual_seed(111),
            )
            out2 = ladder.sample_batch_revisable(
                z_chunk_wht=zc,
                use_true_len=True,
                true_len=torch.tensor([6, 6], dtype=torch.long),
                max_canvas_len=12,
                tokenizer=b["tokenizer"],
                generator=torch.Generator(device="cpu").manual_seed(999),
            )
            self.assertTrue(torch.equal(out1["gen_ids"], out2["gen_ids"]))
        self.assertEqual(float(ladder.default_sample_temp), orig_t)
        self.assertEqual(int(ladder.default_top_k), orig_k)
        ladder.set_arm_mode(None)

    # ------------------------------------------------------------------
    # Test 4: Per-Position `ΔCE(pos)` Zero-Leak & Bucket Aggregation on L<=20 and L=40
    # ------------------------------------------------------------------
    def test_4_positional_z_dependency_zero_leak_short_and_long_40(self) -> None:
        # Analytical bucket aggregation & slope test
        d_map = {p: [2.0 - 0.05 * (p - 1)] for p in range(1, 21)}
        t_map = {p: [2.5] for p in range(1, 21)}
        s_map = {p: [2.5 + d_map[p][0]] for p in range(1, 21)}
        w_map = {p: [1.0] for p in range(1, 21)}
        agg = _aggregate_positional_buckets(d_map, t_map, s_map, w_map, SHORT_POS_BUCKETS)
        self.assertAlmostEqual(agg["delta_ce_slope_per_pos"], -0.05, places=6)
        self.assertLess(agg["delta_ce_late_vs_early_ratio"], 1.0)
        self.assertEqual(len(agg["buckets"]), len(SHORT_POS_BUCKETS))

        # Derangement verification (`j != i` everywhere)
        z_rand = torch.randn(16, 32)
        sw_idx, mean_cos = build_deranged_swap_indices(z_rand, max_cos=0.55, seed=42)
        self.assertEqual(len(sw_idx), 16)
        self.assertTrue(all(sw_idx[i] != i for i in range(16)))
        self.assertTrue(math.isfinite(mean_cos))

        # Live forward pre-hook zero-leak check on BOTH L<=20 and L=40 long beats
        b = self._make_tiny_bundle(seed=104)
        ladder = b["ladder"]
        ladder.set_arm_mode(ARM_T2_B1)

        ext_audit = _build_synthetic_external_audit(n_long=6)
        # Ensure at least one beat hits exact L=40
        long_40_str = "人工智能技术近年来在自然语言处理与计算机视觉领域取得了显著突破和广泛应用以及发展"
        self.assertEqual(len(long_40_str), 40)
        ext_audit["long_beats"][0]["text"] = long_40_str
        ext_audit["long_beats"][0]["len"] = 40
        long_bundle = encode_external_long_beats(
            long_beats=ext_audit["long_beats"],
            encoder=b["encoder"],
            tokenizer=b["tokenizer"],
            g_mean=b["g_mean"],
            g_std=b["g_std"],
            device=b["device"],
            max_len=40,
            batch_size=4,
        )
        self.assertEqual(int(long_bundle["len_max"]), 40)

        prehook_count = 0

        def _strict_zero_leak_hook(_mod: Any, args: Any, kwargs: Any) -> None:
            nonlocal prehook_count
            prehook_count += 1
            z_t = args[0]
            t_slot = args[1]
            locked_mask = kwargs.get("locked_mask")
            unlocked = locked_mask < 0.5
            if bool(unlocked.any()):
                self.assertEqual(float(z_t[unlocked].abs().max().item()), 0.0)
                self.assertEqual(float(t_slot[unlocked].abs().max().item()), 0.0)

        h = ladder.base.register_forward_pre_hook(_strict_zero_leak_hook, with_kwargs=True)
        try:
            short_res = evaluate_positional_z_dependency(
                ladder_broca=ladder,
                tgt_ids_cpu=b["pair_ds"]["val"]["tgt_ids"][:4],
                valid_len_cpu=b["pair_ds"]["val"]["valid_len"][:4],
                z_chunk_true_wht_cpu=b["pair_ds"]["val"]["z_chunk_arm1_wht"][:4],
                z_chunk_true_raw_cpu=b["pair_ds"]["val"]["z_chunk_arm1_raw"][:4],
                device=b["device"],
                buckets=SHORT_POS_BUCKETS,
                z_macro_true_wht_cpu=b["pair_ds"]["val"]["z_macro_wht"][:4],
                beat_idx_cpu=b["pair_ds"]["val"]["beat_idx"][:4],
                encoder=b["encoder"],
                max_canvas_len=24,
                batch_size=4,
                seed=42,
            )
            long_res = evaluate_positional_z_dependency(
                ladder_broca=ladder,
                tgt_ids_cpu=long_bundle["tgt_ids"][:4],
                valid_len_cpu=long_bundle["valid_len"][:4],
                z_chunk_true_wht_cpu=long_bundle["z_gt_wht"][:4],
                z_chunk_true_raw_cpu=long_bundle["z_gt_raw"][:4],
                device=b["device"],
                buckets=LONG_POS_BUCKETS,
                max_canvas_len=48,
                batch_size=4,
                seed=42,
            )
        finally:
            h.remove()
            ladder.set_arm_mode(None)

        self.assertGreater(prehook_count, 40)
        self._assert_all_finite(short_res)
        self._assert_all_finite(long_res)
        # Verify the L=33..40 bucket is populated on long_res
        b_map = {row["bucket"]: row for row in long_res["buckets"]}
        self.assertGreater(int(b_map["33..40"]["n_tokens"]), 0)

    # ------------------------------------------------------------------
    # Test 5: Long-Beat Half-Split CondSwap & Latency Crossover Interpolation
    # ------------------------------------------------------------------
    def test_5_long_beat_half_split_condswap_and_latency_crossover_interpolation(self) -> None:
        # 1. UTF-8 safe half-splitting on multi-byte raw UTF-8 sequences
        raw_utf8_bytes = list("人工智能深度学习".encode("utf-8"))
        h1, h2 = split_utf8_safe_halves(raw_utf8_bytes, len(raw_utf8_bytes))
        self.assertTrue(_is_token_seq_strict_utf8(h1))
        self.assertTrue(_is_token_seq_strict_utf8(h2))
        self.assertEqual(h1 + h2, raw_utf8_bytes)

        # 2. Latency & forward-pass crossover piecewise-linear interpolation
        curve_fwd = [
            {"L": 8, "s0_fwd": 24.0, "t2_fwd": 8.0},
            {"L": 16, "s0_fwd": 24.0, "t2_fwd": 16.0},
            {"L": 24, "s0_fwd": 24.0, "t2_fwd": 24.0},
            {"L": 32, "s0_fwd": 24.0, "t2_fwd": 32.0},
        ]
        fx = compute_crossover_length(curve_fwd, "s0_fwd", "t2_fwd")
        self.assertAlmostEqual(float(fx["crossover_L"]), 24.0, places=6)
        self.assertEqual(fx["status"], "interpolated_in_range")

        curve_wall = [
            {"L": 16, "s0_ms": 10.0, "t2_ms": 8.0},
            {"L": 24, "s0_ms": 10.0, "t2_ms": 12.0},
        ]
        wx = compute_crossover_length(curve_wall, "s0_ms", "t2_ms")
        self.assertAlmostEqual(float(wx["crossover_L"]), 20.0, places=6)

        curve_never = [
            {"L": 8, "s0_ms": 20.0, "t2_ms": 6.0},
            {"L": 16, "s0_ms": 20.0, "t2_ms": 10.0},
        ]
        nx = compute_crossover_length(curve_never, "s0_ms", "t2_ms")
        self.assertIsNone(nx["crossover_L"])
        self.assertAlmostEqual(float(nx["extrapolated_L"]), 36.0, places=5)

        # 3. Live Long-Beat Decode + Half-Split CondSwap on tiny CPU model (`L=24..40`, `max_canvas_len=48`)
        b = self._make_tiny_bundle(seed=105)
        ladder = b["ladder"]
        ladder.set_arm_mode(ARM_T2_B1)
        ext_audit = _build_synthetic_external_audit(n_long=6)
        long_bundle = encode_external_long_beats(
            long_beats=ext_audit["long_beats"],
            encoder=b["encoder"],
            tokenizer=b["tokenizer"],
            g_mean=b["g_mean"],
            g_std=b["g_std"],
            device=b["device"],
            max_len=40,
            batch_size=4,
        )
        pairs, _ = build_cond_swap_pairs(long_bundle["z_gt_raw"], max_pairs=4, max_pair_cos=0.95, seed=42)
        res = evaluate_long_beat_decode_and_half_split_condswap(
            model_name="T2_OracleGT_B1",
            ladder_broca=ladder,
            length_predictor=b["left_bundle"].get("length_predictor"),
            long_bundle=long_bundle,
            swap_pairs=pairs,
            ext_ge2_table=ext_audit["bigrams_ge2"],
            ext_ge5_table=ext_audit["bigrams_ge5"],
            train_bigram_table=ext_audit["bigrams_ge2"],
            encoder=b["encoder"],
            tokenizer=b["tokenizer"],
            device=b["device"],
            k_candidates=2,
            num_rounds=1,
            ode_steps_per_round=2,
            max_canvas_len=48,
            eval_batch_size=4,
            seed=42,
        )
        ladder.set_arm_mode(None)
        self._assert_all_finite(res)
        self.assertEqual(len(res["verbatim_examples"]), 4)
        self.assertAlmostEqual(float(res["utf8_valid_rate"]), 1.0, places=6)
        self.assertGreaterEqual(float(res["cond_swap_first_half_win_rate"]), 0.0)
        self.assertLessEqual(float(res["cond_swap_second_half_win_rate"]), 1.0)

    # ------------------------------------------------------------------
    # Test 6: MPS & float64 AST Regression Lock + End-to-End `--smoke` Run
    # ------------------------------------------------------------------
    def test_6_mps_float64_ast_safety_lock_and_end_to_end_smoke(self) -> None:
        src_path = os.path.abspath(diag_mod.__file__)
        with open(src_path, "r", encoding="utf-8") as f:
            src_text = f.read()
        tree = ast.parse(src_text, filename=src_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotEqual(
                    node.attr,
                    "float64",
                    f"Forbidden float64 attribute at line {node.lineno} in {src_path}",
                )
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "non_blocking":
                        is_const_true = isinstance(kw.value, ast.Constant) and kw.value.value is True
                        self.assertFalse(
                            is_const_true,
                            f"Forbidden non_blocking=True at line {node.lineno} in {src_path}",
                        )
                if isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    self.assertNotEqual(
                        attr,
                        "index_copy_",
                        f"Forbidden .index_copy_ at line {node.lineno} in {src_path}",
                    )
                    self.assertNotEqual(
                        attr,
                        "double",
                        f"Forbidden .double() at line {node.lineno} in {src_path}",
                    )
                    if attr == "to":
                        kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                        self.assertFalse(
                            ("device" in kw_names and "dtype" in kw_names),
                            f"Forbidden coupled .to(device=..., dtype=...) at line {node.lineno} in {src_path}",
                        )
                        self.assertLess(
                            len(node.args),
                            2,
                            f"Forbidden positional coupled .to(dev, dtype) at line {node.lineno} in {src_path}",
                        )

        # End-to-End `--smoke` CPU verification
        with tempfile.TemporaryDirectory() as tmpd:
            out_dir = os.path.join(tmpd, "diag_148_smoke")
            args = build_arg_parser().parse_args(
                [
                    "--smoke",
                    "--steps",
                    "2",
                    "--batch_size",
                    "4",
                    "--out_dir",
                    out_dir,
                    "--seed",
                    "42",
                ]
            )
            report = run_t2_causal_diagnosis_probe(args)

            json_path = os.path.join(out_dir, "t2_causal_diagnosis_report.json")
            md_path = os.path.join(out_dir, "t2_causal_diagnosis_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            self._assert_all_finite(loaded)
            self.assertEqual(float(loaded["meta"]["base_weights_max_abs_diff"]), 0.0)
            self.assertIn(
                loaded["module1_noise_vs_capacity"]["attribution"]["verdict"],
                {
                    "BOTTLENECK_PRIMARILY_RIGHT_BRAIN",
                    "BOTTLENECK_PRIMARILY_LEFT_BRAIN",
                    "BOTTLENECK_JOINT_BOTH",
                },
            )
            self.assertEqual(len(loaded["module1_noise_vs_capacity"]["matrix_3x2"]), 3)
            self.assertGreater(
                len(loaded["module2_unbiased_eval_and_temp_sweep"]["temperature_sweep"]["rows"]),
                0,
            )
            self.assertIn("K=1", loaded["module3_positional_long_and_latency"]["latency_crossover"])

            for token in (
                "Module 1 (Pitfall 1)",
                "Module 2 (Pitfall 2)",
                "Module 3 (Pitfall 3)",
                "T2_OracleGT_B1",
                "T2_Arm1_B1",
                "S0_Frozen098",
                "RightBrain_Noise_Drop",
                "Distribution_Mismatch_Penalty",
                "Half1 Win (Margin)",
                "Half2 Win (Margin)",
                "Speedup (S0/T2)",
            ):
                self.assertIn(token, md_text)
            _ = report


if __name__ == "__main__":
    unittest.main()
