#!/usr/bin/env python3
"""Unit tests for Task #140 NAT Commitment Scaling & Top-3 Phrasing Scaffold Probe."""

from __future__ import annotations

import ast
import json
import math
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from experiments.phase5_v6_reasoning import (
        nat_commitment_scaffold_probe_task_140 as probe_mod,
    )
    from experiments.phase5_v6_reasoning.nat_commitment_scaffold_probe_task_140 import (
        ScaffoldKnowledgeSelectorWrapper,
        attach_scaffold_selector_ctx,
        build_arg_parser,
        compute_beat_scaffold_metrics,
        compute_scaffold_copy_metrics,
        evaluate_commitment_scaffold_gates,
        reconstruct_train_micro_texts_for_planner,
        run_nat_commitment_scaffold_probe,
        verify_train_micro_bank_alignment,
    )
except ModuleNotFoundError:
    from experiments.phase5_v6_reasoning import (
        nat_commitment_scaffold_probe as probe_mod,
    )
    from experiments.phase5_v6_reasoning.nat_commitment_scaffold_probe import (
        ScaffoldKnowledgeSelectorWrapper,
        attach_scaffold_selector_ctx,
        build_arg_parser,
        compute_beat_scaffold_metrics,
        compute_scaffold_copy_metrics,
        evaluate_commitment_scaffold_gates,
        reconstruct_train_micro_texts_for_planner,
        run_nat_commitment_scaffold_probe,
        verify_train_micro_bank_alignment,
    )

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import ManifoldSnapBank
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    _extract_split_states,
    split_train_val_records,
)
from model.phase5_v6_reasoning_deltanet import build_clause_intact_knowledge_pool
from training.core.char_tokenizer import CharTokenizer


class TestNatCommitmentScaffoldProbe140(unittest.TestCase):
    """CPU unit tests for `#140` (zero training, MPS/float64 safe, exact 1-to-1 bank alignment)."""

    def _assert_all_finite(self, obj: Any, path: str = "root") -> None:
        if isinstance(obj, float):
            self.assertTrue(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_all_finite(v, path=f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                self._assert_all_finite(v, path=f"{path}[{i}]")

    # ------------------------------------------------------------------
    # Test 1: Exact 1-to-1 Train Micro-Beat Text Bank Reconstruction
    # ------------------------------------------------------------------
    def test_1_reconstruct_train_micro_texts_alignment(self) -> None:
        device = torch.device("cpu")
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=42)
        encoder = syn["encoder"]
        planner = syn["planner"]
        records = syn["records"]

        train_recs, val_recs = split_train_val_records(records, n_val_turns=4, seed=42)
        self.assertGreater(len(train_recs), 0)
        self.assertEqual(len(val_recs), 4)

        extract_bs = 4
        extracted = _extract_split_states(
            records=train_recs,
            planner=planner,
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            batch_size=extract_bs,
            include_think_micro=True,
            use_bf16=False,
            split_name="train",
        )
        u_gt_bank = extracted["micro"]["u_gt"]

        tok_ids, texts = reconstruct_train_micro_texts_for_planner(
            train_records=train_recs,
            planner=planner,
            tokenizer=tokenizer,
            batch_size=extract_bs,
            include_think_micro=True,
        )
        self.assertEqual(len(tok_ids), int(u_gt_bank.size(0)))
        self.assertEqual(len(texts), int(u_gt_bank.size(0)))

        pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        align = verify_train_micro_bank_alignment(
            train_micro_tok_ids=tok_ids,
            u_gt_bank=u_gt_bank,
            encoder=encoder,
            whitener=planner.whitener,
            pad_id=pad_id,
            device=device,
            n_checks=8,
            min_mean_cos=0.999,
            min_single_cos=0.999,
        )
        self.assertTrue(align["aligned"])
        self.assertGreaterEqual(align["mean_cos_wht"], 0.999)
        self.assertGreaterEqual(align["min_cos_wht"], 0.999)

        # Deliberately misaligned (reversed) rows MUST be caught by verify_train_micro_bank_alignment
        reversed_tok_ids = list(reversed(tok_ids))
        with self.assertRaises(RuntimeError):
            verify_train_micro_bank_alignment(
                train_micro_tok_ids=reversed_tok_ids,
                u_gt_bank=u_gt_bank,
                encoder=encoder,
                whitener=planner.whitener,
                pad_id=pad_id,
                device=device,
                n_checks=8,
                min_mean_cos=0.995,
                min_single_cos=0.990,
            )

        # Length mismatch MUST also raise RuntimeError
        with self.assertRaises(RuntimeError):
            verify_train_micro_bank_alignment(
                train_micro_tok_ids=tok_ids[:-1],
                u_gt_bank=u_gt_bank,
                encoder=encoder,
                whitener=planner.whitener,
                pad_id=pad_id,
                device=device,
            )

    # ------------------------------------------------------------------
    # Test 2: ScaffoldKnowledgeSelectorWrapper & Non-Invasive Context Restore
    # ------------------------------------------------------------------
    def test_2_scaffold_knowledge_selector_wrapper(self) -> None:
        device = torch.device("cpu")
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=42)
        encoder = syn["encoder"]
        planner = syn["planner"]
        pad_id = int(getattr(tokenizer, "pad_token_id", 256))

        # Construct a tiny bank with an intentional duplicate string at index 0 & 1 to verify deduplication
        sc_texts = [
            "哈希表使用散列函数",
            "哈希表使用散列函数",  # duplicate of idx 0
            "平均查找复杂度为O(1)",
            "水池每小时净进水8吨",
            "装满水池需要6小时",
            "网关当前处于降级状态",
        ]
        sc_tok_ids = [tokenizer.encode(t, add_special_tokens=False) for t in sc_texts]
        max_l = max(len(s) for s in sc_tok_ids)
        ids_mat = torch.full((len(sc_tok_ids), max_l), pad_id, dtype=torch.long)
        mask_mat = torch.zeros((len(sc_tok_ids), max_l), dtype=torch.float32)
        for i, seq in enumerate(sc_tok_ids):
            ids_mat[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask_mat[i, : len(seq)] = 1.0
        with torch.no_grad():
            z_raw = encoder.encode_dual(ids_mat, attention_mask=mask_mat, return_hidden=False)["z_god"].float()
            u_bank = planner.whitener.whiten_unit(z_raw)

        bank = ManifoldSnapBank(
            u_bank_full=u_bank.detach().cpu().float(),
            principal_basis=planner.whitener.principal_basis.detach().cpu().float(),
            device=device,
        )

        prompt_texts = ["什么是哈希表？请说明复杂度。", "一个水池进水12吨排水4吨，几小时装满？"]
        pool = build_clause_intact_knowledge_pool(
            prompt_texts=prompt_texts,
            external_knowledge_texts=None,
            encoder=encoder,
            tokenizer=tokenizer,
            whitener=planner.whitener,
            device=device,
            max_span_tokens=40,
            pad_token_id=pad_id,
            source_tag="turn_start_frozen",
            use_bilingual_chunker=True,
        )

        z_macro = F.normalize(torch.randn(2, planner.d_z), p=2, dim=-1)
        z_chunk = u_bank[[0, 3]].clone()
        z_chunk_before = z_chunk.clone()

        orig_selector = planner.knowledge_selector
        orig_a_toks, orig_a_ids, orig_a_mask, _ = orig_selector.select_and_pack(
            z_macro, z_chunk, pool, max_active_len=192, top_m_spans=6, min_span_prob=0.0, pad_token_id=pad_id
        )

        # Normal context usage: verify prompt preservation, top-3 distinct scaffolds, z_chunk untouched
        with attach_scaffold_selector_ctx(
            planner=planner,
            bank=bank,
            train_micro_tok_ids=sc_tok_ids,
            train_micro_texts=sc_texts,
            encoder=encoder,
            tokenizer=tokenizer,
            top_k=3,
            max_scaffold_tokens=48,
        ) as wrapper:
            self.assertIsInstance(planner.knowledge_selector, ScaffoldKnowledgeSelectorWrapper)
            comb_toks, comb_ids, comb_mask, sel_info = planner.knowledge_selector.select_and_pack(
                z_macro,
                z_chunk,
                pool,
                max_active_len=192,
                top_m_spans=6,
                min_span_prob=0.0,
                pad_token_id=pad_id,
            )

            # z_chunk MUST be 100% untouched
            self.assertTrue(torch.equal(z_chunk, z_chunk_before))
            self.assertEqual(int(comb_toks.size(0)), 2)
            self.assertEqual(int(comb_toks.size(2)), int(orig_a_toks.size(2)))
            self.assertTrue(bool(torch.isfinite(comb_toks).all().item()))
            self.assertLessEqual(int(comb_ids.size(1)), 192)

            tel = wrapper.pop_telemetry()
            self.assertEqual(len(tel), 1)
            for b in range(2):
                orig_p_toks = orig_a_ids[b][orig_a_mask[b]].tolist()
                comb_b_toks = comb_ids[b][comb_mask[b]].tolist()
                # All original prompt tokens preserved verbatim as exact prefix
                self.assertEqual(comb_b_toks[: len(orig_p_toks)], orig_p_toks)
                # Scaffolds appended strictly after prompt tokens
                self.assertGreater(len(comb_b_toks), len(orig_p_toks))
                self.assertLessEqual(len(comb_b_toks) - len(orig_p_toks), 48)
                # Top-3 distinct strings (duplicate index 1 deduplicated!)
                ret_b = tel[0]["retrieved_texts"][b]
                self.assertEqual(len(ret_b), 3)
                self.assertEqual(len(set(s.strip() for s in ret_b)), 3)
                self.assertEqual(ret_b[0], sc_texts[0 if b == 0 else 3])

            # Tight budget test: prompt tokens NEVER crowded out even when max_active_len is tight
            p0_len = len(orig_a_ids[0][orig_a_mask[0]].tolist())
            tight_max = p0_len + 4
            _, tight_ids, tight_mask, _ = planner.knowledge_selector.select_and_pack(
                z_macro[:1],
                z_chunk[:1],
                build_clause_intact_knowledge_pool(
                    prompt_texts=prompt_texts[:1],
                    external_knowledge_texts=None,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    whitener=planner.whitener,
                    device=device,
                    max_span_tokens=40,
                    pad_token_id=pad_id,
                    source_tag="turn_start_frozen",
                    use_bilingual_chunker=True,
                ),
                max_active_len=tight_max,
                top_m_spans=6,
                min_span_prob=0.0,
                pad_token_id=pad_id,
            )
            tight_toks_0 = tight_ids[0][tight_mask[0]].tolist()
            self.assertEqual(len(tight_toks_0), tight_max)
            self.assertEqual(tight_toks_0[:p0_len], orig_a_ids[0][orig_a_mask[0]].tolist())

            # Also verify _select_and_pack_with_pointer intercepts and injects scaffolds on v6.3 ptrgen
            ptr_toks, ptr_ids, ptr_mask, ptr_info = planner._select_and_pack_with_pointer(
                z_macro_sel_eff=z_macro,
                z_chunk_sel_eff=z_chunk,
                frozen_pool=pool,
                ptr_u_copy=z_chunk,
                ptr_pi=torch.zeros(2, device=device),
                max_active_len=192,
                pad_token_id=pad_id,
            )
            self.assertIn("scaffold_texts", ptr_info)
            self.assertTrue(bool(torch.isfinite(ptr_toks).all().item()))
            self.assertGreater(int(ptr_mask.sum().item()), 0)

        # Clean restoration after exiting context
        self.assertIs(planner.knowledge_selector, orig_selector)
        self.assertNotIn("_select_and_pack_with_pointer", planner.__dict__)

        # Clean restoration even if an exception is raised inside the context
        with self.assertRaises(RuntimeError):
            with attach_scaffold_selector_ctx(
                planner=planner,
                bank=bank,
                train_micro_tok_ids=sc_tok_ids,
                train_micro_texts=sc_texts,
                encoder=encoder,
                tokenizer=tokenizer,
            ):
                raise RuntimeError("boom")
        self.assertIs(planner.knowledge_selector, orig_selector)
        self.assertNotIn("_select_and_pack_with_pointer", planner.__dict__)

    # ------------------------------------------------------------------
    # Test 3: Exact Copy, LCS High-Overlap & Reuse Metrics
    # ------------------------------------------------------------------
    def test_3_scaffold_copy_and_lcs_metrics(self) -> None:
        # Case A: Exact verbatim match -> 1.0
        m_exact = compute_beat_scaffold_metrics(
            gen_beat="哈希表平均复杂度O(1)",
            scaffolds=["水池每小时进水8吨", "哈希表平均复杂度O(1)", "网关处于降级状态"],
        )
        self.assertTrue(m_exact["exact_copy"])
        self.assertTrue(m_exact["high_overlap_copy"])
        self.assertAlmostEqual(m_exact["lcs_ratio_max"], 1.0, places=6)
        self.assertAlmostEqual(m_exact["char_jaccard_max"], 1.0, places=6)
        self.assertAlmostEqual(m_exact["scaffold_token_reuse_rate"], 1.0, places=6)

        # Case B: Partial edit -> exact LCS ratio 6/12 = 0.50 (in [0.4, 0.6]), not exact/high-overlap
        # "节点1234处于降级状态" (len 12) vs "节点ABCD处于正常状态" (len 12): LCS="节点处于状态" (6) -> 6/12 = 0.50
        m_partial = compute_beat_scaffold_metrics(
            gen_beat="节点1234处于降级状态",
            scaffolds=["节点ABCD处于正常状态", "今天天气不错"],
        )
        self.assertFalse(m_partial["exact_copy"])
        self.assertFalse(m_partial["high_overlap_copy"])
        self.assertAlmostEqual(m_partial["lcs_ratio_max"], 0.50, places=6)
        self.assertGreater(m_partial["scaffold_token_reuse_rate"], 0.0)
        self.assertLess(m_partial["scaffold_token_reuse_rate"], 1.0)

        # Case C: Completely unrelated -> 0.0
        m_unrel = compute_beat_scaffold_metrics(
            gen_beat="今天晴空万里",
            scaffolds=["水池每小时进水8吨", "哈希表散列函数"],
        )
        self.assertFalse(m_unrel["exact_copy"])
        self.assertFalse(m_unrel["high_overlap_copy"])
        self.assertAlmostEqual(m_unrel["lcs_ratio_max"], 0.0, places=6)
        self.assertAlmostEqual(m_unrel["char_jaccard_max"], 0.0, places=6)
        self.assertAlmostEqual(m_unrel["scaffold_token_reuse_rate"], 0.0, places=6)

        # Aggregate check across the 3 beats
        agg = compute_scaffold_copy_metrics(
            [
                ("哈希表平均复杂度O(1)", ["水池每小时进水8吨", "哈希表平均复杂度O(1)"]),
                ("节点1234处于降级状态", ["节点ABCD处于正常状态"]),
                ("今天晴空万里", ["水池每小时进水8吨"]),
            ]
        )
        self.assertEqual(agg["n_beats"], 3)
        self.assertAlmostEqual(agg["scaffold_exact_copy_rate"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(agg["scaffold_high_overlap_rate"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(agg["mean_lcs_ratio_max"], 0.5, places=6)

    # ------------------------------------------------------------------
    # Test 4: Strict MPS & float64 Safety AST Audit
    # ------------------------------------------------------------------
    def test_4_mps_and_float64_ast_safety_audit(self) -> None:
        src_path = os.path.abspath(probe_mod.__file__)
        with open(src_path, "r", encoding="utf-8") as f:
            src_text = f.read()
        tree = ast.parse(src_text, filename=src_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check keyword non_blocking=True (unconditional)
                for kw in node.keywords:
                    if kw.arg == "non_blocking":
                        is_const_true = isinstance(kw.value, ast.Constant) and kw.value.value is True
                        self.assertFalse(
                            is_const_true,
                            f"Forbidden unconditional non_blocking=True at line {node.lineno} in {src_path}",
                        )
                if isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    self.assertNotEqual(
                        attr,
                        "index_copy_",
                        f"Forbidden .index_copy_ call at line {node.lineno} in {src_path}",
                    )
                    self.assertNotEqual(
                        attr,
                        "double",
                        f"Forbidden .double() call at line {node.lineno} in {src_path}",
                    )
                    if attr == "to":
                        kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                        self.assertFalse(
                            ("device" in kw_names and "dtype" in kw_names),
                            f"Forbidden coupled .to(device=..., dtype=...) at line {node.lineno} in {src_path}",
                        )
                        call_seg = ast.get_source_segment(src_text, node) or ""
                        self.assertNotIn(
                            "float64",
                            call_seg,
                            f"Forbidden float64 in .to(...) at line {node.lineno} in {src_path}: {call_seg}",
                        )

    # ------------------------------------------------------------------
    # Test 5: End-to-End --synthetic_tiny Smoke Test & R/K Propagation
    # ------------------------------------------------------------------
    def test_5_end_to_end_synthetic_tiny_and_arg_propagation(self) -> None:
        device = torch.device("cpu")
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=42)

        # Spy on broca.sample_batch_revisable to prove num_rounds & k_candidates propagate!
        broca = syn["left_bundle"]["broca"]
        orig_sample = broca.sample_batch_revisable
        observed_calls: List[Tuple[int, int]] = []

        def _spy_sample(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            z_wht = args[0] if args else kwargs["z_chunk_wht"]
            n_rounds = int(kwargs.get("num_rounds", 4))
            observed_calls.append((n_rounds, int(z_wht.size(0))))
            return orig_sample(*args, **kwargs)

        broca.sample_batch_revisable = _spy_sample  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as tmpd:
            args = build_arg_parser().parse_args(
                ["--synthetic_tiny", "--out_dir", tmpd, "--seed", "42"]
            )
            report = run_nat_commitment_scaffold_probe(args, env_override=syn)

            json_path = os.path.join(tmpd, "nat_commitment_scaffold_report.json")
            md_path = os.path.join(tmpd, "nat_commitment_scaffold_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            # Verify R and K actually propagated into broca.sample_batch_revisable
            observed_rounds = {r for r, _ in observed_calls}
            observed_bszs = {b for _, b in observed_calls}
            self.assertTrue(
                {1, 2, 3}.issubset(observed_rounds),
                f"Expected num_rounds {{1, 2, 3}} to propagate, observed {observed_rounds}",
            )
            # Showcase has bsz=3 -> k=1 gives 3, k=2 gives 6; Val has bsz=4 -> k=1 gives 4, k=2 gives 8
            self.assertTrue(
                (6 in observed_bszs) or (8 in observed_bszs),
                f"Expected k_candidates=2 expanded batch size (6 or 8), observed {observed_bszs}",
            )

            # Verify all 4 arms and reports
            arm_names = [a["arm"] for a in loaded["arms"]]
            self.assertEqual(
                arm_names,
                [
                    "S0_Baseline_R4_K4",
                    "S1a_Commit_R8_K16",
                    "S1b_Commit_R12_K16",
                    "S2_Scaffold_Top3_R4_K4",
                ],
            )
            self.assertTrue(bool(loaded["train_bank_alignment"]["aligned"]))
            self.assertIn(
                loaded["gates"]["decision"],
                ("GO_COLAB_141", "STOP_NAT_LIMIT_ASK_USER_FOR_AR_DECISION"),
            )

            s2_arm = loaded["arms"][3]
            val_sc = s2_arm["val_zh_closed_loop"]["scaffold_copy_metrics"]
            sh_sc = s2_arm["zh_showcase_metrics"]["scaffold_copy_metrics"]
            self.assertIsNotNone(val_sc)
            self.assertIsNotNone(sh_sc)
            self.assertGreater(int(val_sc["n_beats"]), 0)
            self.assertGreater(int(sh_sc["n_beats"]), 0)
            self.assertIsNotNone(s2_arm["scaffold_showcase_samples"])
            self.assertEqual(len(s2_arm["scaffold_showcase_samples"]), 3)

            for tok in (
                "S0_Baseline_R4_K4",
                "S1a_Commit_R8_K16",
                "S1b_Commit_R12_K16",
                "S2_Scaffold_Top3_R4_K4",
                "zh_direct_qa",
                "zh_logic_math",
                "zh_multihop_entity",
                "Gate_Lift_For_Colab141",
            ):
                self.assertIn(tok, md_text)

            self._assert_all_finite(loaded, path="report")
            _ = report

        # Gate logic unit verification: GO_COLAB_141 vs STOP_NAT_LIMIT_ASK_USER_FOR_AR_DECISION
        mock_s0 = {
            "arm": "S0_Baseline_R4_K4",
            "val_zh_closed_loop": {
                "mean_rt_cos": 0.780,
                "non_stutter": 0.98,
                "utf8_valid_rate": 1.0,
                "train_bank_vcr": 0.01,
                "scaffold_copy_metrics": None,
            },
        }
        mock_go = {
            "arm": "S2_Scaffold_Top3_R4_K4",
            "val_zh_closed_loop": {
                "mean_rt_cos": 0.870,
                "non_stutter": 0.98,
                "utf8_valid_rate": 1.0,
                "train_bank_vcr": 0.05,
                "scaffold_copy_metrics": {
                    "scaffold_exact_copy_rate": 0.04,
                    "scaffold_high_overlap_rate": 0.12,
                },
            },
        }
        mock_copy_fail = {
            "arm": "S2_Scaffold_Top3_R4_K4",
            "val_zh_closed_loop": {
                "mean_rt_cos": 0.890,
                "non_stutter": 0.99,
                "utf8_valid_rate": 1.0,
                "train_bank_vcr": 0.10,
                "scaffold_copy_metrics": {
                    "scaffold_exact_copy_rate": 0.20,
                    "scaffold_high_overlap_rate": 0.45,  # violates < 0.30 gate!
                },
            },
        }
        g_pass = evaluate_commitment_scaffold_gates(mock_s0, [mock_go])
        self.assertEqual(g_pass["decision"], "GO_COLAB_141")
        self.assertTrue(g_pass["per_arm"]["S2_Scaffold_Top3_R4_K4"]["full_pass"])

        g_stop = evaluate_commitment_scaffold_gates(mock_s0, [mock_copy_fail])
        self.assertEqual(g_stop["decision"], "STOP_NAT_LIMIT_ASK_USER_FOR_AR_DECISION")
        self.assertFalse(g_stop["per_arm"]["S2_Scaffold_Top3_R4_K4"]["gate_non_copy"]["pass"])


if __name__ == "__main__":
    unittest.main()
