#!/usr/bin/env python3
"""CPU Unit Tests for Phase 5 v6.3 Prompt-Grounded vs Knowledge-Wall Bucket Audit (Task #156)."""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from experiments.phase5_v6_reasoning import (
        v63_prompt_grounded_vs_knowledge_wall_audit_task_156 as probe156,
    )
except ImportError:
    from experiments.phase5_v6_reasoning import (
        v63_prompt_grounded_vs_knowledge_wall_audit as probe156,
    )

from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
)
from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
    _max_base_param_abs_diff,
    _snapshot_base_params_cpu,
)
from experiments.phase5_v6_reasoning.same_turn_discrete_readout_probe import (
    compute_weights_max_abs_diff,
    snapshot_model_weights,
)
from model.pure_mask_block_ladder_lora_v1 import (
    ARM_T2_B1,
    PureMaskBlockLadderBrocaV1,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import set_seed


class TestV63PromptGroundedVsKnowledgeWallAudit(unittest.TestCase):
    def test_1_grounding_classifier_math_derivation_and_bullet_filtering(self) -> None:
        """Verify 48吨水池 derived ['8','6'], Orion->Lyra entity extraction, 哈希表/好莱坞/中医血尿 knowledge, and bullet exclusion."""
        # 1. All 5 classic benchmark prompts must match expected buckets
        bm5 = probe156.verify_5_benchmark_prompts()
        self.assertEqual(len(bm5), 5)
        by_tag = {b["tag"]: b for b in bm5}

        math_b = by_tag["zh_logic_math"]
        self.assertTrue(math_b["matches_expected"])
        self.assertEqual(math_b["actual_bucket"], "Bucket_Grounded")
        self.assertEqual(math_b["actual_sub_bucket"], "Sub_MathLogic")
        self.assertIn("8", math_b["derived_arith_nums"])
        self.assertIn("6", math_b["derived_arith_nums"])
        self.assertEqual(set(math_b["verbatim_prompt_nums"]), {"12", "4", "48"})

        ent_b = by_tag["zh_multihop_entity"]
        self.assertTrue(ent_b["matches_expected"])
        self.assertEqual(ent_b["actual_bucket"], "Bucket_Grounded")
        self.assertEqual(ent_b["actual_sub_bucket"], "Sub_EntityExtraction")
        self.assertGreaterEqual(ent_b["content_cov"], 0.50)

        hash_b = by_tag["zh_direct_qa"]
        self.assertTrue(hash_b["matches_expected"])
        self.assertEqual(hash_b["actual_bucket"], "Bucket_Knowledge")
        # Big-O notation O(1) must NOT be counted as an arithmetic number
        self.assertEqual(hash_b["ans_nums"], [])

        holly_b = by_tag["zh_hollywood_editing"]
        self.assertTrue(holly_b["matches_expected"])
        self.assertEqual(holly_b["actual_bucket"], "Bucket_Knowledge")

        tcm_b = by_tag["zh_tcm_hematuria"]
        self.assertTrue(tcm_b["matches_expected"])
        self.assertEqual(tcm_b["actual_bucket"], "Bucket_Knowledge")
        # Must expose the leading symptom-echo prefix vs external diagnosis/prescription payload!
        self.assertGreater(tcm_b["raw_content_cov"], 0.20)
        self.assertLess(tcm_b["payload_content_cov"], 0.05)

        # 2. Structural enumeration bullets MUST NOT be miscounted as math numbers
        bullet_prose = (
            "1. 方案一：加强团队协作沟通\n"
            "2. 方案二：完善代码评审机制\n"
            "(1) 第一步需要明确权责边界；(2) 第二步建立复盘制度；③ 第三阶段持续优化。"
        )
        self.assertEqual(probe156.extract_clean_math_numbers(bullet_prose), [])
        cls_bullet = probe156.classify_turn_grounding(
            "在大型软件工程中：1. 如何提升代码质量？2. 如何减少线上故障？",
            bullet_prose,
        )
        self.assertNotEqual(cls_bullet["sub_bucket"], "Sub_MathLogic")
        self.assertEqual(cls_bullet["bucket"], "Bucket_Knowledge")

        # True decimal math numbers (e.g. 1.5, 2.5, 3.75) MUST still be preserved!
        dec_nums = [k for k, _ in probe156.extract_clean_math_numbers("底边长1.5米，高2.5米，面积为3.75平方米。")]
        self.assertEqual(dec_nums, ["1.5", "2.5", "3.75"])

    def test_2_chance_matched_pool64_semr1_and_beat1_echo_metrics(self) -> None:
        """Verify Pool64 always uses exact 64 candidates regardless of bucket size and Beat1/Derived metrics separate real answers from B2a echo."""
        set_seed(42)
        d_z = 32

        # Case A: N_total = 100 (>= 64), uneven buckets of size 7, 23, 70
        gt_100 = F.normalize(torch.randn((100, d_z)), p=2, dim=-1)
        pool_100, n_ext_100 = probe156.build_deterministic_pool64_indices(
            n_turns=100, gt_texts=[f"gt_{i}" for i in range(100)], pool_size=64, seed=42
        )
        self.assertEqual(n_ext_100, 0)
        self.assertEqual(tuple(pool_100.shape), (100, 64))
        for i in range(100):
            row = pool_100[i].tolist()
            self.assertEqual(row[0], i)
            self.assertEqual(len(set(row)), 64)

        r1_exact = probe156.compute_pool64_sem_r1_per_turn(gt_100, gt_100, pool_100)
        for sub_idx in ([0, 1, 2, 3, 4, 5, 6], list(range(7, 30)), list(range(30, 100))):
            self.assertAlmostEqual(float(r1_exact[sub_idx].mean().item()), 1.0, places=6)

        # Case B: N_total = 6 (< 64) -> padded with 58 deterministic distractors so pool width is STILL 64
        gt_6 = F.normalize(torch.randn((6, d_z)), p=2, dim=-1)
        pool_6, n_ext_6 = probe156.build_deterministic_pool64_indices(
            n_turns=6, gt_texts=[f"s_{i}" for i in range(6)], pool_size=64, seed=42
        )
        self.assertEqual(n_ext_6, 58)
        self.assertEqual(tuple(pool_6.shape), (6, 64))
        ext_6 = probe156.make_deterministic_extra_distractors(n_ext_6, d_z=d_z, seed=99)
        for i in range(6):
            self.assertEqual(int(pool_6[i, 0].item()), i)
            self.assertEqual(len(set(pool_6[i].tolist())), 64)
        r1_6 = probe156.compute_pool64_sem_r1_per_turn(gt_6, gt_6, pool_6, extra_distractors=ext_6)
        self.assertAlmostEqual(float(r1_6.mean().item()), 1.0, places=6)

        # Beat-1 Echo Rate & DerivedNumRec: Real Grounded Answer vs Ref_B2a_CopyPrompt
        u_prm = F.normalize(torch.randn((2, d_z)), p=2, dim=-1)
        noise_orth = F.normalize(torch.randn((2, d_z)), p=2, dim=-1)
        u_gt_b1 = F.normalize(0.35 * u_prm + 0.90 * noise_orth, p=2, dim=-1)
        u_gt_mac = F.normalize(0.30 * u_prm + 0.92 * noise_orth, p=2, dim=-1)
        pool_2, n_ext_2 = probe156.build_deterministic_pool64_indices(2, ["a", "b"], 64, seed=7)
        ext_2 = probe156.make_deterministic_extra_distractors(n_ext_2, d_z=d_z, seed=11)

        prm_txts = [
            "一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问装满需要几小时？",
            "节点Orion连向网关Lyra；网关Lyra状态为降级。请问节点Orion处于何种状态？",
        ]
        gt_b1_txts = [
            "水池每小时净进水12减4等于8吨，48除以8等于6小时。",
            "节点Orion最终处于降级状态。",
        ]

        # B2a copies u_prm -> Beat1_Beats_PromptEcho_Rate == 0.0, CopyPromptTrap == 1.0
        b1_b2a = probe156.compute_beat1_per_turn_tensors(
            arm_name="Ref_B2a_CopyPrompt",
            pred_micro_u=u_prm,
            pred_macro_u=u_prm,
            pred_beat1_snap_texts=prm_txts,
            u_prompt_all=u_prm,
            u_gt_mic0_all=u_gt_b1,
            u_gt_mac0_all=u_gt_mac,
            gt_beat1_texts=gt_b1_txts,
            prompt_texts=prm_txts,
            pool64_indices=pool_2,
            extra_distractors=ext_2,
        )
        s_b2a = probe156.summarize_beat1_on_slice(b1_b2a, [0, 1])
        self.assertEqual(s_b2a["beat1_beats_prompt_echo_rate"], 0.0)
        self.assertEqual(s_b2a["beat1_copy_prompt_trap"], 1.0)

        # Real oracle Beat-1 -> Beat1_Beats_PromptEcho_Rate == 1.0, CopyPromptTrap == 0.0
        b1_real = probe156.compute_beat1_per_turn_tensors(
            arm_name="Oracle_Real",
            pred_micro_u=u_gt_b1,
            pred_macro_u=u_gt_mac,
            pred_beat1_snap_texts=gt_b1_txts,
            u_prompt_all=u_prm,
            u_gt_mic0_all=u_gt_b1,
            u_gt_mac0_all=u_gt_mac,
            gt_beat1_texts=gt_b1_txts,
            prompt_texts=prm_txts,
            pool64_indices=pool_2,
            extra_distractors=ext_2,
        )
        s_real = probe156.summarize_beat1_on_slice(b1_real, [0, 1])
        self.assertEqual(s_real["beat1_beats_prompt_echo_rate"], 1.0)
        self.assertEqual(s_real["beat1_copy_prompt_trap"], 0.0)

        # Verify DerivedNumRec on B2a (0.0%) vs Real Answer (100.0%)
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=torch.device("cpu"), seed=42)
        cls_list = [probe156.classify_turn_grounding(p, g) for p, g in zip(prm_txts, gt_b1_txts)]

        d_enc = int(syn["planner"].d_z)
        u_prm_e = F.normalize(torch.randn((2, d_enc)), p=2, dim=-1)
        u_gt_e = F.normalize(torch.randn((2, d_enc)), p=2, dim=-1)
        ext_e = probe156.make_deterministic_extra_distractors(n_ext_2, d_z=d_enc, seed=19)

        def _wrap_rows(ans_list: list[str], u_list: torch.Tensor) -> list[dict]:
            return [
                {
                    "tag": f"t_{i}",
                    "lang": "zh",
                    "domain": "test",
                    "prompt": prm_txts[i],
                    "gt_text": gt_b1_txts[i],
                    "answer_text": ans_list[i],
                    "ans_beats": [ans_list[i]],
                    "ans_u_trace": [u_list[i]],
                    "ans_bank_ids": [i],
                    "u_ctx": u_prm_e[i],
                }
                for i in range(2)
            ]

        cl_b2a = probe156.compute_closed_loop_per_turn_bundle(
            "Ref_B2a_CopyPrompt",
            _wrap_rows(prm_txts, u_prm_e),
            None,
            cls_list,
            syn["encoder"].eval(),
            tokenizer,
            u_gt_e,
            u_gt_e,
            pool_2,
            ext_e,
            ext_e,
        )
        cl_real = probe156.compute_closed_loop_per_turn_bundle(
            "Oracle_Real",
            _wrap_rows(gt_b1_txts, u_gt_e),
            None,
            cls_list,
            syn["encoder"].eval(),
            tokenizer,
            u_gt_e,
            u_gt_e,
            pool_2,
            ext_e,
            ext_e,
        )
        sum_b2a = probe156.summarize_closed_loop_on_slice(cl_b2a, [0, 1])
        sum_real = probe156.summarize_closed_loop_on_slice(cl_real, [0, 1])
        self.assertEqual(sum_b2a["prompt_num_rec"], 1.0)
        self.assertEqual(sum_b2a["derived_num_rec"], 0.0)
        self.assertEqual(sum_real["derived_num_rec"], 1.0)

    def test_3_verdict_logic_and_quartile_invariance(self) -> None:
        """Verify both deterministic verdict branches AND Q4 vs Q1 quartile partition invariance."""
        # 1. Quartile split invariance check on 20 synthetic classifications
        fake_cls = [
            {
                "bucket": "Bucket_Grounded" if i >= 12 else ("Bucket_Mixed" if i >= 8 else "Bucket_Knowledge"),
                "sub_bucket": "Sub_MathLogic" if i >= 16 else ("Sub_EntityExtraction" if i >= 12 else "Sub_Knowledge"),
                "grounding_score": float(i) * 0.05,
                "content_cov": float(i) * 0.04,
                "entity_overlap": float(i) * 0.03,
            }
            for i in range(20)
        ]
        slices = probe156.build_bucket_and_quartile_slices(fake_cls)
        q4 = slices["Q4_Top100_Grounded"]
        q1 = slices["Q1_Bottom100_Knowledge"]
        self.assertEqual(len(q4), 5)
        self.assertEqual(len(q1), 5)
        self.assertEqual(len(set(q4) & set(q1)), 0)
        self.assertGreaterEqual(
            min(fake_cls[i]["grounding_score"] for i in q4),
            max(fake_cls[i]["grounding_score"] for i in q1),
        )

        # 2. Verify both verdict branches: VERDICT_KNOWLEDGE_WALL_ONLY vs VERDICT_PROMPT_READING_ALSO_BROKEN
        def _ci(delta: float, lo: float, hi: float) -> dict:
            return {"delta": delta, "ci_low": lo, "ci_high": hi, "ci_excludes_zero": (lo > 0 or hi < 0), "n": 50}

        def _did_ci(did: float, lo: float, hi: float) -> dict:
            return {
                "mean_grounded_delta": did,
                "mean_knowledge_delta": 0.0,
                "did": did,
                "ci_low": lo,
                "ci_high": hi,
                "ci_excludes_zero": (lo > 0 or hi < 0),
                "n_grounded": 50,
                "n_knowledge": 50,
            }

        def _make_stub(grounded_tf_wins: bool) -> tuple[dict, dict, dict]:
            tf_g_sem = 0.68 if grounded_tf_wins else 0.34
            tf_g_der = 0.45 if grounded_tf_wins else 0.12
            tf_g_neg = 0.42 if grounded_tf_wins else 0.09

            def _arm_cl(sem: float, der: float, neg: float) -> dict:
                return {
                    "n_turns": 100,
                    "pool64_sem_r1": sem,
                    "pool64_latent_sem_r1": sem,
                    "derived_num_rec": der,
                    "grounded_ent_rec": 0.35,
                    "non_echo_grounded_ent_rec": neg,
                    "novel_ans_ent_rec": 0.10,
                }

            g_slice = {
                "Ref_B1a_PromptSim_1NN": _arm_cl(0.42, 0.18, 0.12),
                "Ref_B2a_CopyPrompt": _arm_cl(0.48, 0.00, 0.95),
                "Arm_Frozen_v63": _arm_cl(0.35, 0.15, 0.11),
                "Arm_TF_1Step": _arm_cl(tf_g_sem, tf_g_der, tf_g_neg),
                "Arm_Rollout_3Beat": _arm_cl(0.33, 0.14, 0.10),
            }
            k_slice = {
                "Ref_B1a_PromptSim_1NN": _arm_cl(0.44, 0.0, 0.0),
                "Ref_B2a_CopyPrompt": _arm_cl(0.30, 0.0, 0.0),
                "Arm_Frozen_v63": _arm_cl(0.31, 0.0, 0.0),
                "Arm_TF_1Step": _arm_cl(0.35, 0.0, 0.0),
                "Arm_Rollout_3Beat": _arm_cl(0.30, 0.0, 0.0),
            }
            cl_by_slice = {
                "Bucket_Grounded": g_slice,
                "Bucket_Knowledge": k_slice,
                "Q4_Top100_Grounded": g_slice,
                "Q1_Bottom100_Knowledge": k_slice,
            }
            b1_arm_stub = {
                an: {"beat1_pool64_sem_r1": 0.25, "beat1_beats_prompt_echo_rate": 0.30}
                for an in probe156.ARM_NAMES_ALL
            }
            b1_by_slice = {k: b1_arm_stub for k in cl_by_slice}

            win_ci = _ci(0.20, 0.08, 0.32) if grounded_tf_wins else _ci(-0.08, -0.18, 0.02)
            lose_ci = _ci(-0.07, -0.17, 0.03)
            p_slice = {
                "Arm_Frozen_v63_minus_Ref_B1a": {"pool64_sem_r1": lose_ci},
                "Arm_Frozen_v63_minus_Ref_B2a": {"pool64_sem_r1": lose_ci},
                "Arm_TF_1Step_minus_Ref_B1a": {"pool64_sem_r1": win_ci},
                "Arm_TF_1Step_minus_Ref_B2a": {"pool64_sem_r1": win_ci},
                "Arm_Rollout_3Beat_minus_Ref_B1a": {"pool64_sem_r1": lose_ci},
                "Arm_Rollout_3Beat_minus_Ref_B2a": {"pool64_sem_r1": lose_ci},
            }
            paired_did = {
                "paired_by_slice": {
                    "Bucket_Grounded": p_slice,
                    "Bucket_Knowledge": p_slice,
                    "Q4_Top100_Grounded": p_slice,
                    "Q1_Bottom100_Knowledge": p_slice,
                },
                "difference_in_differences": {
                    "Rule_Grounded_vs_Knowledge": {
                        "Arm_Frozen_v63_minus_Ref_B1a": {"pool64_sem_r1": _did_ci(-0.02, -0.12, 0.08)},
                        "Arm_TF_1Step_minus_Ref_B1a": {
                            "pool64_sem_r1": _did_ci(0.35, 0.18, 0.52)
                            if grounded_tf_wins
                            else _did_ci(-0.01, -0.11, 0.09)
                        },
                        "Arm_Rollout_3Beat_minus_Ref_B1a": {"pool64_sem_r1": _did_ci(-0.03, -0.13, 0.07)},
                    }
                },
            }
            return cl_by_slice, b1_by_slice, paired_did

        v_kw = probe156.compute_bucket_audit_verdict(*_make_stub(grounded_tf_wins=True))
        self.assertEqual(v_kw["verdict_code"], "VERDICT_KNOWLEDGE_WALL_ONLY")
        self.assertTrue(v_kw["quartile_invariant"])

        v_broken = probe156.compute_bucket_audit_verdict(*_make_stub(grounded_tf_wins=False))
        self.assertEqual(v_broken["verdict_code"], "VERDICT_PROMPT_READING_ALSO_BROKEN")
        self.assertTrue(v_broken["quartile_invariant"])

    def test_4_ast_safety_and_zero_model_mutation_lock(self) -> None:
        """AST check for CPU/MPS & zero-training safety + bit-exact zero mutation lock on Frozen_v63 and #098 base."""
        src_path = probe156.__file__
        with open(src_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)

        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("float64", "optim"):
                violations.append(f"L{node.lineno}: forbidden .{node.attr} reference")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in ("double", "index_copy_", "backward"):
                    violations.append(f"L{node.lineno}: forbidden .{attr}() call")
                if attr == "to":
                    kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                    if "device" in kw_names and "dtype" in kw_names:
                        violations.append(f"L{node.lineno}: forbidden coupled .to(device=..., dtype=...)")
                for kw in node.keywords:
                    if kw.arg == "non_blocking":
                        if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            violations.append(f"L{node.lineno}: forbidden unconditional non_blocking=True")

        self.assertEqual(violations, [], msg="AST safety violations:\n" + "\n".join(violations))

        # CPU-only enforcement check
        self.assertEqual(probe156.enforce_cpu_only("cpu"), torch.device("cpu"))
        with self.assertRaises(ValueError):
            probe156.enforce_cpu_only("mps")
        with self.assertRaises(ValueError):
            probe156.enforce_cpu_only("cuda")

        # Bit-exact zero weight mutation check on synthetic Frozen_v63 + T2_OracleGT_B1 (#098 base)
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=torch.device("cpu"), seed=42)
        planner_frozen = syn["planner"].eval()
        snap_v63 = snapshot_model_weights(planner_frozen)

        ladder_broca = PureMaskBlockLadderBrocaV1(
            base=syn["left_bundle"]["broca"],
            length_predictor=syn["left_bundle"].get("length_predictor"),
            lora_r=4,
            lora_alpha=16.0,
            identical_adapter_init=True,
            default_sample_temp=0.55,
            default_top_k=12,
        )
        ladder_broca.set_arm_mode(ARM_T2_B1)
        ladder_broca.eval()
        snap_098_base = _snapshot_base_params_cpu(ladder_broca)

        left_t2 = {**syn["left_bundle"], "broca": ladder_broca, "v46_model": None}
        mini_sc = [
            {
                "tag": "zh_logic_math",
                "title": "48吨水池",
                "prompt": "一个水池每小时进水12吨，同时排水4吨；总容量48吨。几小时装满？",
                "gt_text": "水池每小时净进水8吨，需要6小时。",
            }
        ]
        _ = probe156.decode_showcases_with_t2_oraclegt_cpu(
            arm_name="Arm_Frozen_v63",
            planner=planner_frozen,
            showcases=mini_sc,
            left_bundle_t2=left_t2,
            encoder=syn["encoder"].eval(),
            tokenizer=tokenizer,
            thresholds=syn["thresholds"],
            k_simplex_candidates=1,
            num_rounds=1,
            ode_steps_per_round=2,
            flow_steps=2,
            max_think_beats=1,
            max_ans_sentences=1,
            max_ans_beats_per_sent=2,
            max_ans_total_beats=2,
            seed=42,
        )
        self.assertEqual(compute_weights_max_abs_diff(planner_frozen, snap_v63), 0.0)
        self.assertEqual(_max_base_param_abs_diff(ladder_broca, snap_098_base), 0.0)

    def test_5_end_to_end_smoke_report(self) -> None:
        """Run `--smoke` end-to-end on synthetic turns and confirm JSON + Markdown report generation."""
        with tempfile.TemporaryDirectory() as td:
            parser = probe156.build_arg_parser()
            args = parser.parse_args(
                [
                    "--smoke",
                    "--device",
                    "cpu",
                    "--batch_size",
                    "4",
                    "--n_boot",
                    "25",
                    "--out_dir",
                    td,
                ]
            )
            report = probe156.run_audit(args)

            json_path = os.path.join(td, "v63_bucket_audit_report.json")
            md_path = os.path.join(td, "v63_bucket_audit_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as fj:
                rep_disk = json.load(fj)
            with open(md_path, "r", encoding="utf-8") as fm:
                md_text = fm.read()

            self.assertEqual(rep_disk["meta"]["device"], "cpu")
            self.assertEqual(rep_disk["meta"]["pool64_width"], 64)
            self.assertEqual(rep_disk["meta"]["frozen_v63_max_abs_diff"], 0.0)
            self.assertEqual(rep_disk["meta"]["left_brain_base_max_abs_diff"], 0.0)

            self.assertIn(
                rep_disk["verdict"]["verdict_code"],
                ("VERDICT_PROMPT_READING_ALSO_BROKEN", "VERDICT_KNOWLEDGE_WALL_ONLY"),
            )
            self.assertTrue(all(b["matches_expected"] for b in rep_disk["benchmark_5_verification"]))

            for s_name in probe156.BUCKET_SLICE_ORDER:
                self.assertIn(s_name, rep_disk["section1_beat1_by_bucket"])
                self.assertIn(s_name, rep_disk["section2_closed_loop_by_bucket"])
                for aname in probe156.ARM_NAMES_ALL:
                    self.assertIn(aname, rep_disk["section1_beat1_by_bucket"][s_name])
                    self.assertIn(aname, rep_disk["section2_closed_loop_by_bucket"][s_name])

            self.assertEqual(len(rep_disk["section3_showcases_8"]), 8)
            n_grounded_sc = sum(
                1 for x in rep_disk["section3_showcases_8"] if x["group"] == "Grounded"
            )
            n_knowledge_sc = sum(
                1 for x in rep_disk["section3_showcases_8"] if x["group"] == "Knowledge"
            )
            self.assertEqual(n_grounded_sc, 4)
            self.assertEqual(n_knowledge_sc, 4)

            self.assertIn("Section 1", md_text)
            self.assertIn("Section 2", md_text)
            self.assertIn("Section 3", md_text)
            self.assertIn("Difference-in-Differences", md_text)
            self.assertIn("48吨水池", md_text)
            self.assertIn("Orion->Lyra", md_text)
            self.assertEqual(report["verdict"]["verdict_code"], rep_disk["verdict"]["verdict_code"])


if __name__ == "__main__":
    unittest.main()
