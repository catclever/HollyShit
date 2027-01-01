"""Unit & invariant test suite for `code_anchor/` Step-1 Goal-Conditioned Synthesis (#141).

Covers:
1. Exhaustive `L0_OP_ARITY_MASK` soundness across EVERY op in `OP_VOCAB` (random masked
   slots -> 100% `ast.parse` validity, scope validity, and 0 adjacent-string-literal artifacts).
2. `snap_slot_competitive_arity_masked` structural invariants (`RETURN_VAL`, `RETURN_NONE`,
   `IF_*`, `AUG_*`, binary ops) + adjacent-string-literal detector & arity-guarded surface repair.
3. Balanced `Suite-G2` (`40` Train templates -> untouched `VA01..VA08`): `#076` 0 template
   overlap + `#080` `1.000` lexical token-bag overlap.
4. `Bench-1C-L1` and `Bench-1C-L3Comp` train/val disjointness, prompt-vs-grading input
   separation (`4` vs `8`), and constant-function anti-cheat check.
5. Zero inference sandbox calls guard during `K=4` blind multi-step rollout for BOTH
   `Bench-1C-L1` and `Bench-1C-L3Comp`.
6. MPS safety AST hygiene check across `code_anchor/` + `model/`/`training/` zero
   reverse-import boundary test.
"""

from __future__ import annotations

import ast
import os
import random
import unittest
from unittest import mock

import torch

from code_anchor.l0_ast.arity_mask import (
    L0_OP_ARITY_MASK,
    build_op_arity_slot_masks,
    build_op_valid_mask,
    has_adjacent_string_literals,
    render_slots_arity_safe,
    snap_slot_competitive_arity_masked,
    verify_or_repair_nonar_surface,
)
from code_anchor.l0_ast.python_ast_compiler import (
    OP_TO_ID,
    OP_VOCAB,
    verify_statement_code,
)
from code_anchor.probes.step1_goal_synthesis_probe import (
    GoalConditionedCodeBrain,
    _rollout_l1_k4_trajectories,
    _rollout_l3comp_k4_trajectories,
)
from code_anchor.probes.universal_brain_harness import (
    BRANCH_SYM_ID,
    L1_SYM_COUNT,
    NONE_SYM_ID,
    RET_SYM_ID,
    NonARSimplexCodeLeftBrain,
    UniversalSlotAnchorBank,
)
from code_anchor.protocol import UniversalAnchorSpec
from code_anchor.trace_sandbox import exec_tracer
from code_anchor.trace_sandbox.balanced_g2_and_goal_tasks import (
    BALANCED_TRAIN_G2_TEMPLATES,
    assemble_function_source,
    build_balanced_gate2_dataset,
    build_bench_1c_l1,
    build_bench_1c_l3comp,
    encode_goal_io_examples,
    grade_goal_synthesis_function,
    verify_complete_function,
)

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestCodeAnchorStep1(unittest.TestCase):
    """Comprehensive Step-1 invariant and soundness tests."""

    def test_exhaustive_l0_op_arity_mask_soundness(self) -> None:
        """Sample random arity-masked slots for EVERY op in `OP_VOCAB` -> 100% ast.parse & scope valid."""
        self.assertEqual(set(L0_OP_ARITY_MASK.keys()), set(OP_VOCAB))
        device = torch.device("cpu")
        rng = random.Random(42)
        active_3 = ["x", "y", "t0"]

        for n_act, active_names in ((3, active_3), (0, [])):
            op_valid = build_op_valid_mask(n_active=n_act, device=device)
            self.assertFalse(bool(op_valid[OP_TO_ID["UNK_OP"]]))
            for op_idx, op_name in enumerate(OP_VOCAB):
                if op_name == "UNK_OP":
                    continue
                if not bool(op_valid[op_idx]):
                    # e.g. AUG_* / ASSIGN_ATTR / ASSIGN_SUBSCRIPT properly masked when n_active==0
                    continue
                spec = L0_OP_ARITY_MASK[op_name]
                m1, m2, m3 = build_op_arity_slot_masks(op_idx, n_active=n_act, device=device)
                idx1 = torch.nonzero(m1, as_tuple=False).view(-1).tolist()
                idx2 = torch.nonzero(m2, as_tuple=False).view(-1).tolist()
                idx3 = torch.nonzero(m3, as_tuple=False).view(-1).tolist()
                self.assertGreater(len(idx1), 0, f"Empty slot1 mask for {op_name}")
                self.assertGreater(len(idx2), 0, f"Empty slot2 mask for {op_name}")
                self.assertGreater(len(idx3), 0, f"Empty slot3 mask for {op_name}")

                for _ in range(6):
                    s1 = rng.choice(idx1)
                    s2 = s1 if spec.tie_slot2_to_slot1 else rng.choice(idx2)
                    s3 = NONE_SYM_ID if (spec.collapse_opt_pair and s2 == NONE_SYM_ID) else rng.choice(idx3)
                    code = render_slots_arity_safe((op_idx, s1, s2, s3), active_names, fresh_name="v_new")
                    ver = verify_statement_code(code, active_names=active_names)
                    self.assertTrue(
                        ver.syntax_valid,
                        f"Syntax failed for op={op_name} (n_act={n_act}): {code!r}",
                    )
                    self.assertTrue(
                        ver.scope_valid,
                        f"Scope failed for op={op_name} (n_act={n_act}): {code!r} undef={ver.undefined_names}",
                    )
                    self.assertFalse(
                        has_adjacent_string_literals(code),
                        f"Adjacent string literal artifact for op={op_name}: {code!r}",
                    )

    def test_arity_masked_snapper_constraints_and_guard(self) -> None:
        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        bank = UniversalSlotAnchorBank(spec=spec).to(device)
        torch.manual_seed(7)

        # Force RETURN_VAL -> Slot 1 MUST be <RET>, Slot 2 != <NONE>, Slot 3 == <NONE>
        m_ret_val = torch.zeros(len(OP_VOCAB), dtype=torch.bool)
        m_ret_val[OP_TO_ID["RETURN_VAL"]] = True
        _, (s0, s1, s2, s3) = snap_slot_competitive_arity_masked(
            torch.randn(4, 256), bank, n_active=2, allowed_op_mask=m_ret_val
        )
        self.assertEqual(s0, OP_TO_ID["RETURN_VAL"])
        self.assertEqual(s1, RET_SYM_ID)
        self.assertNotEqual(s2, NONE_SYM_ID)
        self.assertEqual(s3, NONE_SYM_ID)

        # Force RETURN_NONE -> <RET>, <NONE>, <NONE>
        m_ret_none = torch.zeros(len(OP_VOCAB), dtype=torch.bool)
        m_ret_none[OP_TO_ID["RETURN_NONE"]] = True
        _, (_, s1n, s2n, s3n) = snap_slot_competitive_arity_masked(
            torch.randn(4, 256), bank, n_active=2, allowed_op_mask=m_ret_none
        )
        self.assertEqual((s1n, s2n, s3n), (RET_SYM_ID, NONE_SYM_ID, NONE_SYM_ID))

        # Force IF_LT -> <BRANCH>, non-<NONE>, non-<NONE>
        m_if = torch.zeros(len(OP_VOCAB), dtype=torch.bool)
        m_if[OP_TO_ID["IF_LT"]] = True
        _, (_, s1i, s2i, s3i) = snap_slot_competitive_arity_masked(
            torch.randn(4, 256), bank, n_active=2, allowed_op_mask=m_if
        )
        self.assertEqual(s1i, BRANCH_SYM_ID)
        self.assertNotEqual(s2i, NONE_SYM_ID)
        self.assertNotEqual(s3i, NONE_SYM_ID)

        # Force AUG_ADD -> s1 == s2 in A_active, s3 != <NONE>
        m_aug = torch.zeros(len(OP_VOCAB), dtype=torch.bool)
        m_aug[OP_TO_ID["AUG_ADD"]] = True
        _, (_, s1a, s2a, s3a) = snap_slot_competitive_arity_masked(
            torch.randn(4, 256), bank, n_active=3, allowed_op_mask=m_aug
        )
        self.assertEqual(s1a, s2a)
        self.assertGreaterEqual(s1a, L1_SYM_COUNT)
        self.assertLess(s1a, L1_SYM_COUNT + 3)
        self.assertNotEqual(s3a, NONE_SYM_ID)

        # Adjacent string literal detection & surface repair
        self.assertTrue(has_adjacent_string_literals("return '' ''"))
        self.assertFalse(has_adjacent_string_literals("return ''"))
        fixed, trig = verify_or_repair_nonar_surface(
            "return '' ''",
            (OP_TO_ID["RETURN_VAL"], RET_SYM_ID, L1_SYM_COUNT, NONE_SYM_ID),
            active_names=["x", "y"],
        )
        self.assertTrue(trig)
        self.assertEqual(fixed, "return x")

        # Broken `'return ='` or `'self = + +'` repaired cleanly
        fixed2, trig2 = verify_or_repair_nonar_surface(
            "self = + +",
            (OP_TO_ID["ASSIGN_ADD"], L1_SYM_COUNT, L1_SYM_COUNT, L1_SYM_COUNT + 1),
            active_names=["self", "y"],
        )
        self.assertTrue(trig2)
        self.assertEqual(fixed2, "self = self + y")

    def test_balanced_suite_g2_zero_overlap_and_exact_lexical_bag(self) -> None:
        self.assertGreaterEqual(len(BALANCED_TRAIN_G2_TEMPLATES), 36)
        ds = build_balanced_gate2_dataset(
            train_pairs_per_template=4,
            val_pairs_per_template=6,
            min_lexical_overlap=0.85,
            seed=42,
        )
        self.assertEqual(ds["template_overlap_count"], 0)
        self.assertEqual(len(ds["train_template_hashes"] & ds["val_template_hashes"]), 0)
        self.assertAlmostEqual(ds["val_min_lexical_overlap"], 1.0, places=6)
        self.assertEqual(ds["n_val_templates"], 8)
        self.assertEqual(len(ds["val_pairs"]), 48)

    def test_bench_1c_disjointness_and_prompt_vs_grading_separation(self) -> None:
        b_l1 = build_bench_1c_l1(seed=42, max_train=80, max_val=24)
        self.assertEqual(b_l1["ast_overlap_count"], 0)
        self.assertEqual(b_l1["io_overlap_count"], 0)
        self.assertEqual(b_l1["prompt_grade_input_overlap"], 0)
        self.assertEqual(len(b_l1["prompt_inputs"]), 4)
        self.assertEqual(len(b_l1["grade_inputs"]), 8)

        # Constant memorization must fail on 8 unseen grading inputs
        t0 = b_l1["val_tasks"][0]
        const_val = t0.prompt_io[0][2]
        const_src = f"def solve(x, y):\n    return {const_val}"
        g_const = grade_goal_synthesis_function(const_src, t0.gt_source, t0.grade_inputs)
        self.assertFalse(g_const["passed_all"])
        g_gt = grade_goal_synthesis_function(t0.gt_source, t0.gt_source, t0.grade_inputs)
        self.assertTrue(g_gt["passed_all"])
        self.assertEqual(g_gt["passed_cases"], 8)

        b_l3 = build_bench_1c_l3comp(
            seed=42,
            n_train_l3_l1=24,
            n_train_l3_l1_l1=8,
            n_train_l3_l3=8,
            n_val_l3_l1=12,
            n_val_l3_l1_l1=4,
            n_val_l3_l3=4,
        )
        self.assertEqual(b_l3["io_overlap_count"], 0)
        self.assertEqual(b_l3["repo_fn_overlap_count"], 0)
        self.assertEqual(b_l3["prompt_grade_input_overlap"], 0)
        self.assertEqual(len(b_l3["prompt_inputs"]), 4)
        self.assertEqual(len(b_l3["grade_inputs"]), 8)
        self.assertEqual(len(b_l3["heldout_repo"]), 24)

    def test_zero_inference_sandbox_calls_during_1c_rollout(self) -> None:
        """Monkey-patch sandbox execution to FAIL if called during blind K=4 inference rollout."""
        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        bank = UniversalSlotAnchorBank(spec=spec).to(device)
        lb = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=96, num_flow_steps=2).to(device)
        m_l1 = GoalConditionedCodeBrain(spec=spec, hidden_dim=128, num_layers=1, use_l3_cross_attn=False).to(device)
        m_l3 = GoalConditionedCodeBrain(spec=spec, hidden_dim=128, num_layers=1, use_l3_cross_attn=True).to(device)

        goal_io = encode_goal_io_examples([(6, 2, 10), (3, 7, 12), (5, 4, 11), (2, 8, 13)])
        l1_ops = {"ASSIGN_ADD", "ASSIGN_SUB", "ASSIGN_MUL", "RETURN_VAL"}
        l3_ops = {"ASSIGN_CALL_2", "ASSIGN_ADD", "RETURN_VAL"}
        c_l3_dummy = torch.nn.functional.normalize(torch.randn(48, 256), p=2, dim=-1)
        fn_ids = [f"fn_{i:02d}" for i in range(1, 25)]

        def _forbid(*args, **kwargs):
            raise AssertionError("Sandbox was illegally called during blind inference rollout!")

        with mock.patch.object(exec_tracer, "execute_pure_function", side_effect=_forbid), \
             mock.patch.object(exec_tracer, "trace_function_execution", side_effect=_forbid):
            progs_l1, top1_l1, _ = _rollout_l1_k4_trajectories(
                m_l1, lb, bank, goal_io, l1_ops, device, max_steps=4
            )
            progs_l3, top1_l3, _ = _rollout_l3comp_k4_trajectories(
                m_l3, lb, bank, c_l3_dummy, fn_ids, goal_io, l3_ops, device, max_steps=4
            )

        self.assertEqual(len(progs_l1), 4)
        self.assertIn(top1_l1, range(4))
        for p in progs_l1:
            syn_ok, scp_ok, _ = verify_complete_function(p, params=("x", "y"))
            self.assertTrue(syn_ok, f"Invalid L1 rollout syntax:\n{p}")
            self.assertTrue(scp_ok, f"Invalid L1 rollout scope:\n{p}")

        self.assertEqual(len(progs_l3), 4)
        self.assertIn(top1_l3, range(4))
        for p in progs_l3:
            syn_ok, scp_ok, _ = verify_complete_function(p, params=("x", "y"), allowed_globals=fn_ids)
            self.assertTrue(syn_ok, f"Invalid L3 rollout syntax:\n{p}")
            self.assertTrue(scp_ok, f"Invalid L3 rollout scope:\n{p}")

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
                            self.assertNotEqual(node.func.attr, "index_copy_", f"MPS .index_copy_ in {path}")
                        for kw in node.keywords:
                            if kw.arg == "non_blocking" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                self.fail(f"Unconditional non_blocking=True in {path}:{node.lineno}")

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
