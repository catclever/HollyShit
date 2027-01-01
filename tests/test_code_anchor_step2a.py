"""Unit & invariant test suite for `code_anchor/` Step-2A Execute-and-Repair & L3-Decouple (#143).

Covers:
1. `PromptResidualEncoder` & `evaluate_candidate_on_prompt_io` numerical and runtime-error
   stability (`ZeroDivisionError`, `OverflowError`, `StepLimit`, `SyntaxError`, `NameError`,
   `None`/`bool` returns, `NaN`/`Inf` tensor inputs -> finite `(B, 4, 256)` unit-sphere frames).
2. Strict signature & runtime anti-cheat isolation proving `unseen_grade_io` (`grade_inputs`)
   is NEVER accepted and NEVER executed during `synthesize_with_prompt_repair` (and `Arm_0`
   blind Top-1 performs `0` sandbox calls even on `prompt_io`).
3. Occam parsimony & vacuous-branch anti-overfit tie-breaker (`#141` `L1_0077` guard).
4. Unified recurrent `UniversalRepairDeltaNetRightBrain` teacher-forced vs step-by-step
   rollout equivalence (`< 1e-5` across mixed Round-0 + variable-length Repair sequences).
5. L3 `exec_mse` subspace & trunk gradient decoupling check (`0.0` direct gradient on
   `h_sem` / `CallosumIndep4SlotHead`, and `<= 0.15x` trunk gradient on L3 beats vs L1 beats).
6. MPS safety AST hygiene check across all `code_anchor/` `.py` files + `model/` & `training/`
   zero reverse-import boundary guard.
"""

from __future__ import annotations

import ast
import inspect
import os
import unittest
from typing import List, Tuple
from unittest import mock

import torch

from code_anchor.cartridges.body_ast_cartridge import CallSiteBehaviorRightBrain
from code_anchor.probes.exec_repair_loop import (
    PromptResidualEncoder,
    UniversalRepairDeltaNetRightBrain,
    compute_candidate_selection_key,
    evaluate_candidate_on_prompt_io,
    synthesize_with_prompt_repair,
)
from code_anchor.probes.universal_brain_harness import (
    NonARSimplexCodeLeftBrain,
    UniversalSlotAnchorBank,
)
from code_anchor.protocol import UniversalAnchorSpec
from code_anchor.trace_sandbox import exec_tracer
from code_anchor.trace_sandbox.balanced_g2_and_goal_tasks import (
    GRADE_INPUTS_L1,
    GRADE_INPUTS_L3,
    PROMPT_INPUTS_L1,
    PROMPT_INPUTS_L3,
)

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestCodeAnchorStep2A(unittest.TestCase):
    """Comprehensive Step-2A unit, anti-cheat, gradient decoupling, and boundary tests."""

    def test_prompt_residual_encoder_numerical_and_runtime_error_stability(self) -> None:
        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        enc = PromptResidualEncoder(spec=spec, hidden_dim=96).to(device)
        prompt_io = ((6, 2, 2), (3, 7, -6), (5, 4, -1), (2, 8, -8))

        adversarial_programs = (
            "def solve(x, y):\n    return 1 / 0",
            "def solve(x, y):\n    t0 = -1\n    return x / (t0 + 1)",
            "def solve(x, y):\n    t0 = -x\n    return y / (t0 + x)",
            "def solve(x, y):\n    return 10 ** 300",
            "def solve(x, y):\n    while True:\n        x += 1",
            "def solve(x, y):\n    return undefined_ghost_var + x",
            "def solve(x, y):\n    broken syntax ===",
            "def solve(x, y):\n    return None",
            "def solve(x, y):\n    return True",
        )
        batch_feats = []
        for prog in adversarial_programs:
            obs = evaluate_candidate_on_prompt_io(prog, prompt_io, max_steps=60)
            self.assertEqual(obs.prompt_passed_count, 0)
            self.assertFalse(obs.passed_all_prompt)
            t_f = torch.tensor(obs.per_io_features, dtype=torch.float32)
            self.assertEqual(tuple(t_f.shape), (4, 48))
            self.assertTrue(torch.isfinite(t_f).all(), f"Non-finite residual features for:\n{prog}")
            t_tx = torch.tensor(obs.hop2_tx_beh_seq, dtype=torch.float32)
            t_ty = torch.tensor(obs.hop2_ty_beh_seq, dtype=torch.float32)
            self.assertTrue(torch.isfinite(t_tx).all() and torch.isfinite(t_ty).all())
            batch_feats.append(t_f)

        res_batch = torch.stack(batch_feats, dim=0)
        # Inject explicit NaN / Inf into tensor input to verify encoder sanitization
        res_noisy = res_batch.clone()
        res_noisy[0, 0, 0] = float("nan")
        res_noisy[1, 2, 3] = float("inf")
        res_noisy[2, 1, 4] = float("-inf")

        c_l3 = torch.nn.functional.normalize(torch.randn(10, 256), p=2, dim=-1)
        tx_e = torch.zeros(len(adversarial_programs), 256)
        ty_e = torch.randn(len(adversarial_programs), 256)
        h2_v = torch.ones(len(adversarial_programs))

        frames = enc(res_noisy, hop2_tx_emb=tx_e, hop2_ty_emb=ty_e, hop2_valid=h2_v, l3_bank=c_l3)
        self.assertEqual(tuple(frames.shape), (len(adversarial_programs), 4, 256))
        self.assertTrue(torch.isfinite(frames).all())
        norms = frames.norm(p=2, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

    def test_parsimony_vacuous_branch_tiebreaker(self) -> None:
        """Verify `#141` `L1_0077`-style vacuous branch is penalized vs clean straight-line."""
        prompt_io = ((6, 2, 2), (3, 7, -6), (5, 4, -1), (2, 8, -8))
        clean_src = "def solve(x, y):\n    t0 = x - y\n    t1 = t0 - 2\n    return t1"
        vacuous_src = (
            "def solve(x, y):\n"
            "    t0 = x - y\n"
            "    if t0 > 4:\n"
            "        t0 = 4\n"
            "    t1 = t0 - 2\n"
            "    return t1"
        )
        obs_clean = evaluate_candidate_on_prompt_io(clean_src, prompt_io)
        obs_vac = evaluate_candidate_on_prompt_io(vacuous_src, prompt_io)
        self.assertTrue(obs_clean.passed_all_prompt)
        self.assertTrue(obs_vac.passed_all_prompt)
        self.assertFalse(obs_clean.has_vacuous_branch)
        self.assertTrue(obs_vac.has_vacuous_branch)
        self.assertGreater(
            compute_candidate_selection_key(obs_clean),
            compute_candidate_selection_key(obs_vac),
        )

    def test_strict_signature_and_runtime_isolation_from_unseen_grade_io(self) -> None:
        """Prove `synthesize_with_prompt_repair` cannot accept and never executes `unseen_grade_io`."""
        sig = inspect.signature(synthesize_with_prompt_repair)
        forbidden_params = {
            "unseen_grade_io",
            "grade_inputs",
            "grade_outputs",
            "grade_io",
            "gt_source",
            "task",
        }
        self.assertEqual(set(sig.parameters.keys()) & forbidden_params, set())

        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        bank = UniversalSlotAnchorBank(spec=spec).to(device)
        lb = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=96, num_flow_steps=2).to(device)
        m_l1 = UniversalRepairDeltaNetRightBrain(
            spec=spec, hidden_dim=128, exec_slice_dim=32, num_layers=1, use_l3_cross_attn=False
        ).to(device)
        m_l3 = UniversalRepairDeltaNetRightBrain(
            spec=spec, hidden_dim=128, exec_slice_dim=32, num_layers=1, use_l3_cross_attn=True
        ).to(device)
        rb_beh = CallSiteBehaviorRightBrain(hidden_dim=64, slot_dim=256, num_layers=1).to(device)

        l1_prompt = tuple((x, y, x + y + 999) for x, y in PROMPT_INPUTS_L1)
        l3_prompt = tuple((x, y, x * y + 999) for x, y in PROMPT_INPUTS_L3)
        l1_allowed_xy = set(PROMPT_INPUTS_L1)
        l3_allowed_xy = set(PROMPT_INPUTS_L3)
        forbidden_l1_grade = set(GRADE_INPUTS_L1)
        forbidden_l3_grade = set(GRADE_INPUTS_L3)

        # 1. Arm_0 Blind Top-1 must make ZERO sandbox calls altogether!
        orig_trace = exec_tracer.trace_function_execution
        orig_exec = exec_tracer.execute_pure_function

        def _forbid_any(*args, **kwargs):
            raise AssertionError("Sandbox was called during Arm_0 Blind Top-1 rollout!")

        with mock.patch("code_anchor.probes.exec_repair_loop.trace_function_execution", side_effect=_forbid_any), \
             mock.patch.object(exec_tracer, "trace_function_execution", side_effect=_forbid_any), \
             mock.patch.object(exec_tracer, "execute_pure_function", side_effect=_forbid_any):
            res_blind = synthesize_with_prompt_repair(
                model=m_l1,
                left_brain=lb,
                anchor_bank=bank,
                prompt_io=l1_prompt,
                allowed_ops={"ASSIGN_ADD", "ASSIGN_SUB", "RETURN_VAL"},
                device=device,
                max_repair_rounds=0,
                use_prompt_filter=False,
            )
        self.assertEqual(res_blind.total_prompt_sandbox_evals, 0)

        # 2. Multi-round repair (R=3) on BOTH L1 and L3Comp must ONLY execute `prompt_io` inputs
        observed_l1_args: List[Tuple[int, int]] = []
        observed_l3_args: List[Tuple[int, int]] = []

        def _spy_l1(source_code: str, func_name: str, args=(), **kwargs):
            xy = (int(args[0]), int(args[1]))
            if xy in forbidden_l1_grade:
                raise AssertionError(f"ILLEGAL grading input executed in L1 repair: {xy}")
            observed_l1_args.append(xy)
            return orig_trace(source_code, func_name, args=args, **kwargs)

        with mock.patch("code_anchor.probes.exec_repair_loop.trace_function_execution", side_effect=_spy_l1), \
             mock.patch.object(exec_tracer, "execute_pure_function", side_effect=orig_exec):
            res_l1 = synthesize_with_prompt_repair(
                model=m_l1,
                left_brain=lb,
                anchor_bank=bank,
                prompt_io=l1_prompt,
                allowed_ops={"ASSIGN_ADD", "ASSIGN_SUB", "RETURN_VAL"},
                device=device,
                max_repair_rounds=3,
                use_prompt_filter=True,
                max_beats=4,
            )
        self.assertGreater(len(observed_l1_args), 0)
        self.assertTrue(set(observed_l1_args).issubset(l1_allowed_xy))
        self.assertEqual(set(observed_l1_args) & forbidden_l1_grade, set())
        self.assertEqual(res_l1.rounds_used, 3)

        c_l3 = torch.nn.functional.normalize(torch.randn(12, 256), p=2, dim=-1)
        fn_ids = [f"fn_{i:02d}" for i in range(1, 7)]
        helpers = [f"def fn_{i:02d}(v0, v1):\n    return v0 + {i} * v1" for i in range(1, 7)]

        def _spy_l3(source_code: str, func_name: str, args=(), **kwargs):
            xy = (int(args[0]), int(args[1]))
            if xy in forbidden_l3_grade:
                raise AssertionError(f"ILLEGAL grading input executed in L3 repair: {xy}")
            observed_l3_args.append(xy)
            return orig_trace(source_code, func_name, args=args, **kwargs)

        with mock.patch("code_anchor.probes.exec_repair_loop.trace_function_execution", side_effect=_spy_l3):
            res_l3 = synthesize_with_prompt_repair(
                model=m_l3,
                left_brain=lb,
                anchor_bank=bank,
                prompt_io=l3_prompt,
                allowed_ops={"ASSIGN_CALL_2", "ASSIGN_ADD", "RETURN_VAL"},
                device=device,
                max_repair_rounds=3,
                use_prompt_filter=True,
                max_beats=4,
                is_l3_mode=True,
                c_l3_mounted=c_l3,
                repo_fn_ids=fn_ids,
                helper_sources=helpers,
                rb_beh_frozen=rb_beh,
            )
        self.assertGreater(len(observed_l3_args), 0)
        self.assertTrue(set(observed_l3_args).issubset(l3_allowed_xy))
        self.assertEqual(set(observed_l3_args) & forbidden_l3_grade, set())
        self.assertEqual(res_l3.rounds_used, 3)

    def test_l3_exec_mse_subspace_and_trunk_gradient_decoupling(self) -> None:
        """Verify `exec_mse` produces 0 gradient on `h_sem`/`callosum` and <= 0.15x trunk grad on L3 beats."""
        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        model = UniversalRepairDeltaNetRightBrain(
            spec=spec,
            hidden_dim=128,
            exec_slice_dim=32,
            num_layers=2,
            use_l3_cross_attn=True,
            l1_exec_weight=3.0,
            l3_trunk_grad_scale=0.05,
        ).to(device)
        model.train()

        # 1. Direct hidden-state slice check: h_sem [:96] receives exact 0.0 gradient from exec_mse
        h_probe = torch.randn(2, 128, requires_grad=True)
        tgt_exec = torch.randn(2, 64)
        loss_l1 = model.exec_state_head.compute_loss(
            h_probe[0:1], tgt_exec[0:1], is_l3_beat_flat=torch.tensor([False])
        )
        g_l1 = torch.autograd.grad(loss_l1, h_probe, retain_graph=True)[0][0]
        self.assertEqual(float(g_l1[: model.sem_dim].abs().max().item()), 0.0)
        self.assertGreater(float(g_l1[model.sem_dim :].norm().item()), 0.0)

        loss_l3 = model.exec_state_head.compute_loss(
            h_probe[0:1], tgt_exec[0:1], is_l3_beat_flat=torch.tensor([True])
        )
        g_l3 = torch.autograd.grad(loss_l3, h_probe)[0][0]
        self.assertEqual(float(g_l3[: model.sem_dim].abs().max().item()), 0.0)
        ratio = float(g_l3[model.sem_dim :].norm().item()) / float(g_l1[model.sem_dim :].norm().item())
        self.assertLessEqual(ratio, 0.15)
        self.assertAlmostEqual(ratio, 0.05, places=5)

        # 2. Full trunk backprop check: Callosum parameters receive ZERO gradient from exec_mse,
        #    and recurrent DeltaNet trunk gradient norm on L3 beats is <= 0.15x of L1 beats
        goal_io = torch.randn(1, 4, 32)
        c_l3 = torch.nn.functional.normalize(torch.randn(8, 256), p=2, dim=-1)
        tgt_frames = torch.nn.functional.normalize(torch.randn(1, 2, 4, 256), p=2, dim=-1)
        tgt_mask = torch.ones(1, 2, dtype=torch.bool)
        exec_t = torch.randn(1, 64)

        model.zero_grad()
        h_seq_l1 = model.forward_unified_teacher_forced(goal_io, tgt_frames, tgt_mask, l3_bank=c_l3)
        l_exec_l1 = model.exec_state_head.compute_loss(
            h_seq_l1[:, 1, :], exec_t, is_l3_beat_flat=torch.tensor([False])
        )
        l_exec_l1.backward()
        for p in model.callosum.parameters():
            self.assertTrue(p.grad is None or float(p.grad.abs().max().item()) == 0.0)
        trunk_norm_l1 = sum(
            float(p.grad.norm().item()) for p in model.deltanet.parameters() if p.grad is not None
        )

        model.zero_grad()
        h_seq_l3 = model.forward_unified_teacher_forced(goal_io, tgt_frames, tgt_mask, l3_bank=c_l3)
        l_exec_l3 = model.exec_state_head.compute_loss(
            h_seq_l3[:, 1, :], exec_t, is_l3_beat_flat=torch.tensor([True])
        )
        l_exec_l3.backward()
        trunk_norm_l3 = sum(
            float(p.grad.norm().item()) for p in model.deltanet.parameters() if p.grad is not None
        )
        self.assertGreater(trunk_norm_l1, 0.0)
        self.assertLessEqual(trunk_norm_l3 / trunk_norm_l1, 0.15)

    def test_unified_recurrent_teacher_forced_matches_step_rollout(self) -> None:
        """Verify batched unified forward matches step-by-step prefill + decode within 1e-5."""
        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        bank = UniversalSlotAnchorBank(spec=spec).to(device)
        model = UniversalRepairDeltaNetRightBrain(
            spec=spec, hidden_dim=128, exec_slice_dim=32, num_layers=2, use_l3_cross_attn=True
        ).to(device)
        model.eval()

        goal_seq = torch.randn(2, 4, 32)
        tgt_frames = bank.embed_slot_ids(torch.tensor([[[4, 3, 40, 41], [5, 3, 42, 40], [58, 1, 43, 0]]] * 2))
        tgt_mask = torch.ones(2, 3, dtype=torch.bool)
        has_rep = torch.tensor([False, True])
        draft_frames = bank.embed_slot_ids(
            torch.tensor(
                [
                    [[4, 3, 40, 41], [58, 1, 42, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
                    [[5, 3, 41, 40], [4, 3, 42, 40], [58, 1, 43, 0], [1, 0, 0, 0]],
                ]
            )
        )
        draft_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
        resid_f = model.residual_encoder(torch.randn(2, 4, 48))
        c_l3 = torch.nn.functional.normalize(torch.randn(10, 256), p=2, dim=-1)
        beh_e = torch.nn.functional.normalize(torch.randn(2, 256), p=2, dim=-1)

        with torch.no_grad():
            h_batch = model.forward_unified_teacher_forced(
                goal_seq, tgt_frames, tgt_mask, has_rep, draft_frames, draft_mask, resid_f, c_l3, beh_e
            )
            g0, s0 = model.encode_goal(goal_seq[0:1], l3_bank=c_l3, frozen_beh_emb=beh_e[0:1])
            h0_0, st0, rb0 = model.prefill_round_context(g0, s0)
            h0_1, st0 = model.step_decode_beat(tgt_frames[0:1, 0], g0, st0, rb0)
            h0_2, st0 = model.step_decode_beat(tgt_frames[0:1, 1], g0, st0, rb0)
            h0_step = torch.cat([h0_0.unsqueeze(1), h0_1.unsqueeze(1), h0_2.unsqueeze(1)], dim=1)

            g1, s1 = model.encode_goal(goal_seq[1:2], l3_bank=c_l3, frozen_beh_emb=beh_e[1:2])
            h1_0, st1, rb1 = model.prefill_round_context(g1, s1, draft_frames[1:2, :3], resid_f[1:2])
            h1_1, st1 = model.step_decode_beat(tgt_frames[1:2, 0], g1, st1, rb1)
            h1_2, st1 = model.step_decode_beat(tgt_frames[1:2, 1], g1, st1, rb1)
            h1_step = torch.cat([h1_0.unsqueeze(1), h1_1.unsqueeze(1), h1_2.unsqueeze(1)], dim=1)

        self.assertLess(float((h_batch[0:1] - h0_step).abs().max().item()), 1e-5)
        self.assertLess(float((h_batch[1:2] - h1_step).abs().max().item()), 1e-5)

    def test_mps_safety_and_zero_reverse_imports(self) -> None:
        ca_dir = os.path.join(WORKSPACE_ROOT, "code_anchor")
        for root, _, files in os.walk(ca_dir):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(root, fn)
                with open(path, "r", encoding="utf-8") as fh:
                    tree = ast.parse(fh.read())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Attribute):
                            self.assertNotEqual(
                                node.func.attr,
                                "index_copy_",
                                f"Forbidden MPS .index_copy_ in {path}:{node.lineno}",
                            )
                        for kw in node.keywords:
                            if kw.arg == "non_blocking" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                self.fail(
                                    f"Forbidden unconditional non_blocking=True in {path}:{node.lineno}"
                                )

        violations = []
        for top_dir in ("model", "training"):
            full_dir = os.path.join(WORKSPACE_ROOT, top_dir)
            if not os.path.isdir(full_dir):
                continue
            for root, _, files in os.walk(full_dir):
                for fn in files:
                    if not fn.endswith(".py"):
                        continue
                    fpath = os.path.join(root, fn)
                    try:
                        with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                            tree = ast.parse(fh.read())
                    except SyntaxError:
                        continue
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                if alias.name == "code_anchor" or alias.name.startswith("code_anchor."):
                                    violations.append((fpath, alias.name))
                        elif isinstance(node, ast.ImportFrom):
                            mod = node.module or ""
                            if mod == "code_anchor" or mod.startswith("code_anchor."):
                                violations.append((fpath, mod))
        self.assertEqual(violations, [], f"Reverse-import boundary violated: {violations}")


if __name__ == "__main__":
    unittest.main()
