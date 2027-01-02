#!/usr/bin/env python3
"""CPU Unit Tests for Unfrozen Phase 5 v6.3 3-Beat Self-Rollout Probe (Task #155)."""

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
        v63_unfrozen_3beat_self_rollout_probe_task_155 as probe155,
    )
except ImportError:
    from experiments.phase5_v6_reasoning import (
        v63_unfrozen_3beat_self_rollout_probe as probe155,
    )

from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
)
from experiments.phase5_v6_reasoning.same_turn_discrete_readout_probe import (
    compute_weights_max_abs_diff,
    evaluate_closed_loop_rows,
    snapshot_model_weights,
)
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import set_seed


def _build_tiny_planner(seed: int = 42) -> Phase5V6ReasoningPlanner:
    set_seed(seed)
    planner = Phase5V6ReasoningPlanner(
        backbone_mode="gated_deltanet_ptrgen",
        d_z=64,
        d_model=32,
        cond_dim=32,
        principal_rank=16,
        num_modes=2,
        num_macro_layers=1,
        num_micro_layers=1,
        num_flow_layers=1,
        train_ode_steps=2,
        max_beats_per_sent=6,
        max_think_beats=4,
        deltanet_heads=2,
        deltanet_d_k=16,
        deltanet_d_v=16,
        deltanet_ffn_mult=2.0,
        d_sel=16,
        d_ptr=16,
        pure_scalar_gate=True,
        use_soft_gs=True,
        use_bilingual_chunker=False,
    )
    # Orthogonal principal basis
    q, _ = torch.linalg.qr(torch.randn(64, 16))
    planner.whitener.principal_basis.copy_(q)
    planner.whitener.g_mean.zero_()
    planner.whitener.g_std.fill_(1.0)
    return planner


def _build_tiny_batch(bsz: int = 2, d_z: int = 64, seed: int = 123) -> dict:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    s_max = 3
    m_max = 3
    p_len = 3
    pm_len = 4
    th_len = 2

    def _unit_raw(shape: tuple) -> torch.Tensor:
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        return 32.0 * F.normalize(x, p=2, dim=-1, eps=1e-6)

    kb_pool = FrozenKnowledgePool.from_preencoded(
        span_z_wht=torch.randn((bsz, 1, d_z), generator=g, dtype=torch.float32),
        span_valid=torch.ones((bsz, 1), dtype=torch.bool),
        span_tokens=torch.zeros((bsz, 1, 1, 1), dtype=torch.float32),
        span_ids=torch.zeros((bsz, 1, 1), dtype=torch.long),
        span_tok_mask=torch.zeros((bsz, 1, 1), dtype=torch.bool),
        source_tag="turn_start_frozen",
    )
    return {
        "ctx_z_raw": _unit_raw((bsz, d_z)),
        "prompt_beat_z_raw": _unit_raw((bsz, p_len, d_z)),
        "prompt_beat_role": torch.tensor([[0, 0, 1]] * bsz, dtype=torch.long),
        "prompt_beat_mask": torch.ones((bsz, p_len), dtype=torch.bool),
        "prompt_micro_z_raw": _unit_raw((bsz, pm_len, d_z)),
        "prompt_micro_role": torch.tensor([[0, 0, 0, 1]] * bsz, dtype=torch.long),
        "prompt_micro_mask": torch.ones((bsz, pm_len), dtype=torch.bool),
        "need_think": torch.tensor([1.0 if i % 2 == 0 else 0.0 for i in range(bsz)], dtype=torch.float32),
        "think_beat_z_raw": _unit_raw((bsz, th_len, d_z)),
        "think_beat_valid": torch.tensor(
            [[True, True] if i % 2 == 0 else [False, False] for i in range(bsz)], dtype=torch.bool
        ),
        "ans_sent_macro_z_raw": _unit_raw((bsz, s_max, d_z)),
        "ans_sent_valid": torch.ones((bsz, s_max), dtype=torch.bool),
        "ans_beat_z_raw": _unit_raw((bsz, s_max, m_max, d_z)),
        "ans_beat_valid": torch.ones((bsz, s_max, m_max), dtype=torch.bool),
        "knowledge_pool": kb_pool,
    }


def _build_tiny_encoded_split(n_turns: int = 6, d_z: int = 64, seed: int = 77) -> dict:
    b = _build_tiny_batch(bsz=n_turns, d_z=d_z, seed=seed)
    return {
        "ctx_z_raw": b["ctx_z_raw"].half(),
        "prompt_beat_z_raw": b["prompt_beat_z_raw"].half(),
        "prompt_beat_role": b["prompt_beat_role"],
        "prompt_beat_mask": b["prompt_beat_mask"],
        "prompt_micro_z_raw": b["prompt_micro_z_raw"].half(),
        "prompt_micro_role": b["prompt_micro_role"],
        "prompt_micro_mask": b["prompt_micro_mask"],
        "need_think": b["need_think"],
        "think_beat_z_raw": b["think_beat_z_raw"].half(),
        "think_beat_valid": b["think_beat_valid"],
        "ans_sent_macro_z_raw": b["ans_sent_macro_z_raw"].half(),
        "ans_sent_valid": b["ans_sent_valid"],
        "ans_beat_z_raw": b["ans_beat_z_raw"].half(),
        "ans_beat_valid": b["ans_beat_valid"],
        "kb_mean_z_wht": b["knowledge_pool"].span_z_wht[:, 0, :].half(),
        "kb_has_valid": b["knowledge_pool"].span_valid[:, 0],
    }


class TestV63Unfrozen3BeatSelfRolloutProbe(unittest.TestCase):
    def test_1_rollout3_onpolicy_feedback_and_bptt_gradient_flow(self) -> None:
        """Verify 3-beat on-policy feedback, 3-step BPTT gradient flow, and horizon=1 TF parity."""
        planner = _build_tiny_planner(seed=42)
        batch = _build_tiny_batch(bsz=2, d_z=64, seed=123)
        planner.train()

        # 1a. Run rollout_3beat (horizon=3) with diagnostic trace
        set_seed(999)
        loss_r3, m_r3 = probe155.compute_v63_self_rollout_loss(
            planner=planner,
            batch=batch,
            mode="rollout_3beat",
            rollout_horizon=3,
            return_rollout_trace=True,
        )
        self.assertTrue(bool(torch.isfinite(loss_r3).all().item()))
        trace = m_r3["_rollout_trace"]

        # Beat 1 MUST receive beat 0's normalized predicted prior (NOT GT!)
        mu0_unit = F.normalize(trace["micro_mu_steps"][0].float(), p=2, dim=-1, eps=1e-6)
        mu1_unit = F.normalize(trace["micro_mu_steps"][1].float(), p=2, dim=-1, eps=1e-6)
        u_gt_0 = planner.whitener.whiten_unit(batch["ans_beat_z_raw"][:, 0, 0, :])
        self.assertTrue(torch.allclose(trace["micro_uprev_steps"][1], mu0_unit, atol=1e-5))
        self.assertTrue(torch.allclose(trace["micro_uprev_steps"][2], mu1_unit, atol=1e-5))
        self.assertGreater(float((trace["micro_uprev_steps"][1] - u_gt_0).abs().max().item()), 1e-3)

        # Macro sentence 1 & 2 MUST receive predicted macro compasses (NOT GT!)
        mac0_unit = F.normalize(trace["macro_mu_eff_steps"][0].float(), p=2, dim=-1, eps=1e-6)
        mac1_unit = F.normalize(trace["macro_mu_eff_steps"][1].float(), p=2, dim=-1, eps=1e-6)
        self.assertTrue(torch.allclose(trace["macro_umacro_for_micro_steps"][0], mac0_unit, atol=1e-5))
        self.assertTrue(torch.allclose(trace["macro_uprev_steps"][1], mac0_unit, atol=1e-5))
        self.assertTrue(torch.allclose(trace["macro_uprev_steps"][2], mac1_unit, atol=1e-5))

        # Step 2 loss MUST propagate nonzero BPTT gradient back to step 0's mu_pred!
        u_gt_2 = planner.whitener.whiten_unit(batch["ans_beat_z_raw"][:, 0, 2, :])
        step2_loss = (1.0 - (trace["micro_mu_steps"][2] * u_gt_2).sum(dim=-1)).mean()
        grad_step2_wrt_mu0 = torch.autograd.grad(
            step2_loss, trace["micro_mu_steps"][0], retain_graph=True
        )[0]
        self.assertTrue(bool(torch.isfinite(grad_step2_wrt_mu0).all().item()))
        self.assertGreater(float(grad_step2_wrt_mu0.abs().max().item()), 1e-7)

        # Full backward must deliver finite nonzero gradients into GatedDeltaNet streams!
        planner.zero_grad(set_to_none=True)
        loss_r3.backward()
        mic_grads = [
            p.grad.abs().max().item()
            for p in planner.micro_stream.parameters()
            if p.grad is not None
        ]
        mac_grads = [
            p.grad.abs().max().item()
            for p in planner.macro_stream.parameters()
            if p.grad is not None
        ]
        self.assertTrue(len(mic_grads) > 0 and max(mic_grads) > 0.0)
        self.assertTrue(len(mac_grads) > 0 and max(mac_grads) > 0.0)
        for p in planner.parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()))

        # 1b. Compare against tf_1step & rollout_horizon=1 (identical seed => exact TF parity!)
        planner.eval()
        set_seed(777)
        loss_tf, _ = probe155.compute_v63_self_rollout_loss(
            planner=planner, batch=batch, mode="tf_1step", rollout_horizon=1
        )
        set_seed(777)
        loss_h1, m_h1 = probe155.compute_v63_self_rollout_loss(
            planner=planner,
            batch=batch,
            mode="rollout_3beat",
            rollout_horizon=1,
            return_rollout_trace=True,
        )
        self.assertTrue(bool(torch.isfinite(loss_h1).all().item()))
        self.assertAlmostEqual(float(loss_tf.item()), float(loss_h1.item()), places=4)
        self.assertTrue(torch.allclose(m_h1["_rollout_trace"]["micro_uprev_steps"][1], u_gt_0, atol=1e-5))
        # Rollout horizon=3 must differ from TF 1-step when mu != u_gt
        self.assertGreater(abs(float(loss_r3.detach().item()) - float(loss_tf.detach().item())), 1e-4)

    def test_2_unfrozen_weight_update_and_frozen_baseline_isolation(self) -> None:
        """Verify unfrozen training updates weights, preserves whitener, and isolates Frozen_v63."""
        planner_frozen = _build_tiny_planner(seed=42)
        for p in planner_frozen.parameters():
            p.requires_grad_(False)
        frozen_snap = snapshot_model_weights(planner_frozen)
        base_sd = {k: v.detach().cpu().clone() for k, v in planner_frozen.state_dict().items()}
        train_enc = _build_tiny_encoded_split(n_turns=4, d_z=64, seed=88)
        step_idx = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as td:
            ckpt_tf = os.path.join(td, "arm_tf_1step.pt")
            ckpt_r3 = os.path.join(td, "arm_rollout_3beat.pt")

            pl_tf, info_tf = probe155.train_unfrozen_v63_arm(
                arm_name="Arm_TF_1Step",
                mode="tf_1step",
                base_state_dict=base_sd,
                planner_template=planner_frozen,
                train_encoded=train_enc,
                step_batch_indices=step_idx,
                device=torch.device("cpu"),
                lr=1e-3,
                rollout_horizon=1,
                ckpt_path=ckpt_tf,
                retrain=True,
                seed=42,
            )
            pl_r3, info_r3 = probe155.train_unfrozen_v63_arm(
                arm_name="Arm_Rollout_3Beat",
                mode="rollout_3beat",
                base_state_dict=base_sd,
                planner_template=planner_frozen,
                train_encoded=train_enc,
                step_batch_indices=step_idx,
                device=torch.device("cpu"),
                lr=1e-3,
                rollout_horizon=3,
                ckpt_path=ckpt_r3,
                retrain=True,
                seed=42,
            )

            self.assertGreater(info_tf["weights_max_abs_diff"], 0.0)
            self.assertGreater(info_r3["weights_max_abs_diff"], 0.0)
            self.assertEqual(info_tf["whitener_max_abs_diff"], 0.0)
            self.assertEqual(info_r3["whitener_max_abs_diff"], 0.0)
            self.assertEqual(compute_weights_max_abs_diff(planner_frozen, frozen_snap), 0.0)

            # Verify TF and Rollout_3Beat diverged due to on-policy feedback
            tf_snap = snapshot_model_weights(pl_tf)
            self.assertGreater(compute_weights_max_abs_diff(pl_r3, tf_snap), 0.0)

            # Verify checkpoint auto-reuse works cleanly
            pl_r3_reused, info_reused = probe155.train_unfrozen_v63_arm(
                arm_name="Arm_Rollout_3Beat",
                mode="rollout_3beat",
                base_state_dict=base_sd,
                planner_template=planner_frozen,
                train_encoded=train_enc,
                step_batch_indices=step_idx,
                device=torch.device("cpu"),
                lr=1e-3,
                rollout_horizon=3,
                ckpt_path=ckpt_r3,
                retrain=False,
                seed=42,
            )
            self.assertTrue(info_reused["reused_checkpoint"])
            r3_snap = snapshot_model_weights(pl_r3)
            self.assertEqual(compute_weights_max_abs_diff(pl_r3_reused, r3_snap), 0.0)

    def test_3_apples_to_apples_eval_and_verdict_logic(self) -> None:
        """Verify `#150` eval/paired-CI wiring AND all 3 deterministic verdict branches."""
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=torch.device("cpu"), seed=42)
        encoder = syn["encoder"].eval()
        whitener = syn["planner"].whitener
        d_z = int(whitener.d_z)

        # Build 4 synthetic closed-loop rows across all 4 arms and run `#150` evaluator
        prompts = [
            "什么是哈希表？",
            "水池容量48吨，每小时净进水8吨，几小时装满？",
            "What is the boiling point of water?",
            "Service Atlas calls Cache Helix. Status?",
        ]
        gts = [
            "哈希表平均查找时间复杂度为O(1)。",
            "48除以8等于6小时。",
            "Water boils at 100 degrees Celsius.",
            "Final status is throttled.",
        ]
        u_refs = F.normalize(torch.randn((4, d_z)), p=2, dim=-1)

        def _make_rows(answers: list[str]) -> list[dict]:
            return [
                {
                    "tag": f"val_{i:02d}",
                    "lang": "zh" if i < 2 else "en",
                    "domain": "qa",
                    "prompt": prompts[i],
                    "gt_text": gts[i],
                    "answer_text": answers[i],
                    "ans_beats": [answers[i]],
                    "macro_texts": [answers[i]],
                    "ans_u_trace": [u_refs[i], u_refs[(i + 1) % 4]],
                    "ans_bank_ids": [i, i + 4],
                    "macro_bank_ids": [i],
                    "ans_is_ptr": [False, False],
                    "u_ctx": u_refs[i],
                    "actual_think_beats": 0,
                    "n_ans_beats": 2,
                    "turn_stopped": True,
                }
                for i in range(4)
            ]

        per_turn_by_arm = {}
        for idx_a, aname in enumerate(probe155.ARM_NAMES_ALL):
            ans = gts if aname == "Arm_Rollout_3Beat" else [gts[(i + idx_a + 1) % 4] for i in range(4)]
            summ, pt = evaluate_closed_loop_rows(
                arm_name=aname,
                rows=_make_rows(ans),
                encoder=encoder,
                whitener=whitener,
                tokenizer=tokenizer,
                u_ref_raw_all=u_refs,
                u_ref_wht_all=u_refs,
                n_boot=30,
                seed=42 + idx_a,
            )
            self.assertIn("sem_r1", summ)
            self.assertIn("ans_ent_rec_micro", summ)
            self.assertIn("novel_ans_ent_rec_micro", summ)
            self.assertIn("ans_num_rec_micro", summ)
            self.assertIn("cl_trap", summ)
            self.assertIn("top10_hub_share", summ)
            per_turn_by_arm[aname] = pt

        paired = probe155.compute_v63_paired_arm_deltas(per_turn_by_arm, n_boot=30, seed=42)
        self.assertIn("Arm_Rollout_3Beat_minus_Ref_B1a", paired)
        self.assertIn("Arm_Rollout_3Beat_minus_Arm_Frozen_v63", paired)
        self.assertIn("Arm_Rollout_3Beat_minus_Arm_TF_1Step", paired)

        # Verify all 3 deterministic verdict branches cleanly
        def _ci(delta: float, lo: float, hi: float) -> dict:
            return {"delta": delta, "ci_low": lo, "ci_high": hi, "ci_excludes_zero": (lo > 0 or hi < 0)}

        def _base_metrics(r3_sem: float, tf_sem: float, b1a_sem: float = 0.453) -> dict:
            return {
                "Ref_B1a_PromptSim_1NN": {"sem_r1": b1a_sem, "top10_hub_share": 0.03},
                "Arm_Frozen_v63": {"sem_r1": 0.312, "top10_hub_share": 0.07},
                "Arm_TF_1Step": {"sem_r1": tf_sem, "top10_hub_share": 0.07},
                "Arm_Rollout_3Beat": {"sem_r1": r3_sem, "top10_hub_share": 0.06},
            }

        def _paired_stub(r3_b1a_sem: tuple, r3_tf_sem: tuple, r3_tf_novel: tuple = (0.0, -0.02, 0.02)) -> dict:
            zero_ci = _ci(0.0, -0.02, 0.02)
            return {
                "Arm_Rollout_3Beat_minus_Ref_B1a": {
                    "sem_r1": _ci(*r3_b1a_sem),
                    "ans_ent_rec": zero_ci,
                    "novel_ans_ent_rec": zero_ci,
                    "ans_num_rec": zero_ci,
                    "gen_gt_cos": zero_ci,
                },
                "Arm_Rollout_3Beat_minus_Arm_TF_1Step": {
                    "sem_r1": _ci(*r3_tf_sem),
                    "ans_ent_rec": zero_ci,
                    "novel_ans_ent_rec": _ci(*r3_tf_novel),
                    "ans_num_rec": zero_ci,
                    "gen_gt_cos": zero_ci,
                },
                "Arm_Rollout_3Beat_minus_Arm_Frozen_v63": {
                    "sem_r1": _ci(0.10, 0.01, 0.19),
                    "ans_ent_rec": zero_ci,
                    "novel_ans_ent_rec": zero_ci,
                    "ans_num_rec": zero_ci,
                    "gen_gt_cos": zero_ci,
                },
            }

        v_pass = probe155.compute_v63_rollout3_verdict(
            _base_metrics(r3_sem=0.58, tf_sem=0.38),
            _paired_stub(r3_b1a_sem=(0.127, 0.03, 0.22), r3_tf_sem=(0.20, 0.08, 0.31)),
        )
        self.assertEqual(v_pass["verdict_code"], "PASS_ROLLOUT3_BEATS_B1A")

        v_partial = probe155.compute_v63_rollout3_verdict(
            _base_metrics(r3_sem=0.42, tf_sem=0.31),
            _paired_stub(r3_b1a_sem=(-0.033, -0.14, 0.07), r3_tf_sem=(0.11, 0.02, 0.20)),
        )
        self.assertEqual(v_partial["verdict_code"], "PARTIAL_IMPROVES_OVER_TF_STILL_BELOW_B1A")

        v_fail = probe155.compute_v63_rollout3_verdict(
            _base_metrics(r3_sem=0.33, tf_sem=0.32),
            _paired_stub(r3_b1a_sem=(-0.123, -0.24, -0.01), r3_tf_sem=(0.01, -0.08, 0.10)),
        )
        self.assertEqual(v_fail["verdict_code"], "FAIL_ROLLOUT3_INSUFFICIENT")

    def test_4_mps_float64_and_index_copy_ast_safety_lock(self) -> None:
        """Strict AST scan banning float64/.double(), coupled .to(device, dtype), .index_copy_, and non_blocking=True."""
        src_path = probe155.__file__
        with open(src_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)

        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "float64":
                violations.append(f"L{node.lineno}: forbidden torch.float64 reference")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "double":
                    violations.append(f"L{node.lineno}: forbidden .double() call")
                if attr == "index_copy_":
                    violations.append(f"L{node.lineno}: forbidden .index_copy_() call")
                if attr == "to":
                    kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                    if "device" in kw_names and "dtype" in kw_names:
                        violations.append(f"L{node.lineno}: forbidden coupled .to(device=..., dtype=...)")
                for kw in node.keywords:
                    if kw.arg == "non_blocking":
                        if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            violations.append(f"L{node.lineno}: forbidden unconditional non_blocking=True")

        self.assertEqual(violations, [], msg="MPS AST safety violations:\n" + "\n".join(violations))

    def test_5_end_to_end_smoke_report_generation(self) -> None:
        """Run `--smoke` end-to-end and verify JSON + Markdown reports, tables, and 4 showcases."""
        with tempfile.TemporaryDirectory() as td:
            parser = probe155.build_arg_parser()
            args = parser.parse_args(
                [
                    "--smoke",
                    "--steps",
                    "2",
                    "--batch_size",
                    "2",
                    "--n_cl_val",
                    "4",
                    "--n_boot",
                    "20",
                    "--out_dir",
                    td,
                ]
            )
            report = probe155.run_probe(args)

            json_path = os.path.join(td, "v63_rollout3_report.json")
            md_path = os.path.join(td, "v63_rollout3_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as fj:
                rep_disk = json.load(fj)
            with open(md_path, "r", encoding="utf-8") as fm:
                md_text = fm.read()

            self.assertEqual(rep_disk["meta"]["frozen_v63_max_abs_diff"], 0.0)
            self.assertEqual(rep_disk["meta"]["left_brain_base_max_abs_diff"], 0.0)
            self.assertGreater(rep_disk["training"]["Arm_TF_1Step"]["weights_max_abs_diff"], 0.0)
            self.assertGreater(rep_disk["training"]["Arm_Rollout_3Beat"]["weights_max_abs_diff"], 0.0)
            self.assertEqual(rep_disk["training"]["Arm_TF_1Step"]["whitener_max_abs_diff"], 0.0)
            self.assertEqual(rep_disk["training"]["Arm_Rollout_3Beat"]["whitener_max_abs_diff"], 0.0)

            self.assertIn(
                rep_disk["verdict"]["verdict_code"],
                (
                    "PASS_ROLLOUT3_BEATS_B1A",
                    "PARTIAL_IMPROVES_OVER_TF_STILL_BELOW_B1A",
                    "FAIL_ROLLOUT3_INSUFFICIENT",
                ),
            )
            self.assertEqual(len(rep_disk["showcases_4_zh"]), 4)
            for sc_item in rep_disk["showcases_4_zh"]:
                self.assertIn("Ref_B1a_PromptSim_1NN", sc_item["snapped"])
                for aname in probe155.NEURAL_ARM_NAMES:
                    self.assertIn(aname, sc_item["snapped"])
                    self.assertIn(aname, sc_item["t2_continuous"])

            self.assertIn("View A", md_text)
            self.assertIn("View B", md_text)
            self.assertIn("好莱坞剪辑权", md_text)
            self.assertIn("中医血尿", md_text)
            self.assertIn("哈希表", md_text)
            self.assertIn("48吨水池", md_text)
            self.assertEqual(report["verdict"]["verdict_code"], rep_disk["verdict"]["verdict_code"])


if __name__ == "__main__":
    unittest.main()
