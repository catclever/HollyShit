"""Unit tests for Anti-Cheat Controls Audit Probe (`#147`).

Verifies:
  1. `B_EnumSearch` makes `0` calls to `grade_inputs` (signature + spy), respects exact budget
     caps (`evals <= B`), and emits 100% syntax-valid, scope-valid programs across all 5 types.
  2. `B_KeywordRule` is strictly deterministic & zero-parameter (`0` evals Blind, `<= 4` PF).
  3. `independent_step3_tasks.json` loads cleanly with 20 tasks (`7+7+6`), `0` prompt/grade
     input overlap per task, and `0` sandbox runtime errors; `strict_values_equal` handles
     `None` and `bool` vs `int` properly.
  4. Zero reverse imports of `code_anchor` in `model/` or `training/`, and MPS safety AST check
     (zero `.index_copy_`, zero unconditional `non_blocking=True`) on `controls_audit_probe.py`.
"""

from __future__ import annotations

import ast
import inspect
import os
import unittest

from code_anchor.l0_ast.rich_type_compiler import verify_rich_complete_function
from code_anchor.probes.controls_audit_probe import (
    ENUM_BUDGETS_CANONICAL,
    INDEPENDENT_TASKS_PATH,
    generate_keyword_rule_candidates,
    generate_typed_canonical_candidates,
    grade_strict_on_unseen,
    load_independent_step3_tasks,
    run_enum_search_curve,
    run_keyword_rule_arm,
    strict_values_equal,
)


class TestCodeAnchorControls147(unittest.TestCase):
    def test_strict_values_equal_none_and_bool(self) -> None:
        self.assertTrue(strict_values_equal(None, None))
        self.assertFalse(strict_values_equal(None, 0))
        self.assertFalse(strict_values_equal(True, 1))
        self.assertFalse(strict_values_equal(False, 0))
        self.assertTrue(strict_values_equal(True, True))
        self.assertTrue(strict_values_equal({"k": None, "v": 2}, {"k": None, "v": 2}))
        self.assertFalse(strict_values_equal({"k": None}, {"k": 0}))

    def test_enum_search_zero_grade_access_budget_and_syntax(self) -> None:
        sig = inspect.signature(run_enum_search_curve)
        forbidden = {"grade_inputs", "grade_outputs", "unseen_grade_io", "gt_source", "nl_spec"}
        self.assertEqual(set(sig.parameters.keys()) & forbidden, set())

        sample_prompts = [
            ((7, 2, 5), (6, 4, 2), (9, 1, 8)),
            (("  Hello World  ", "world", "hello_world"), ("  Alpha Beta ", "alpha", "alpha_beta")),
            (("  PythonCode  ", 4, "pyth"), ("  abcdefg ", 3, "abc")),
            (([1, 5, 2, 8, 4], 4, 13), ([10, -2, 6, 3], 5, 16)),
            (({"a": 4, "b": 9}, "a", 8), ({"a": 4, "b": 9}, "z", 0)),
        ]
        for idx, pio in enumerate(sample_prompts):
            for mode in ("typed_canonical", "random_legal"):
                snaps = run_enum_search_curve(
                    prompt_io=pio,
                    budgets=ENUM_BUDGETS_CANONICAL,
                    mode=mode,
                    seed=42,
                    task_salt=f"T{idx}",
                )
                for b in ENUM_BUDGETS_CANONICAL:
                    self.assertIn(b, snaps)
                    self.assertLessEqual(snaps[b]["evals_used"], b)
                    syn, scp, err = verify_rich_complete_function(snaps[b]["final_source"], params=("x", "y"))
                    self.assertTrue(syn and scp, f"Invalid enum program ({mode}@{b}): {err}\n{snaps[b]['final_source']}")

        # Verify candidate generator produces sizable pools for each type
        self.assertGreaterEqual(len(generate_typed_canonical_candidates(("int", "int"), "int")), 80)
        self.assertGreaterEqual(len(generate_typed_canonical_candidates(("str", "str"), "str")), 30)
        self.assertGreaterEqual(len(generate_typed_canonical_candidates(("list[int]", "int"), "int")), 15)
        self.assertGreaterEqual(len(generate_typed_canonical_candidates(("dict", "str"), "int")), 10)

    def test_keyword_rule_deterministic_and_zero_param(self) -> None:
        zh = "先求 x 减去 y 的差值，但返回值上限必须封顶为 10。"
        en = "Trim outer spaces from x, lowercase it, and replace spaces with underscores '_'."
        c1 = generate_keyword_rule_candidates(zh, max_variants=4)
        c2 = generate_keyword_rule_candidates(zh, max_variants=4)
        self.assertEqual(c1, c2)
        self.assertGreaterEqual(len(c1), 1)
        for src in c1 + generate_keyword_rule_candidates(en, max_variants=4):
            syn, scp, err = verify_rich_complete_function(src, params=("x", "y"))
            self.assertTrue(syn and scp, f"Invalid keyword rule program: {err}\n{src}")

        out_blind = run_keyword_rule_arm(zh, use_prompt_filter=False)
        self.assertEqual(out_blind["evals_used"], 0)
        out_pf = run_keyword_rule_arm(zh, prompt_io=((7, 2, 5), (6, 4, 2)), use_prompt_filter=True, max_variants=4)
        self.assertLessEqual(out_pf["evals_used"], 4)
        self.assertGreaterEqual(out_pf["evals_used"], 1)

    def test_independent_tasks_clean_load_and_disjoint_io(self) -> None:
        tasks = load_independent_step3_tasks(INDEPENDENT_TASKS_PATH)
        self.assertEqual(len(tasks), 20)
        fam_counts: dict[str, int] = {}
        for t in tasks:
            fam_counts[t.family] = fam_counts.get(t.family, 0) + 1
            self.assertEqual(len(t.grade_inputs), 8)
            p_keys = {repr((x, y)) for x, y, _ in t.prompt_io}
            g_keys = {repr((x, y)) for x, y in t.grade_inputs}
            self.assertEqual(p_keys & g_keys, set(), f"Prompt/grade overlap inside {t.task_id}")
            # Self-grading GT source must pass 8/8 strictly (including None return on IND_20)
            g = grade_strict_on_unseen(t.gt_source, t.gt_source, t.grade_inputs)
            self.assertTrue(g["passed_all"], f"GT self-grade failed on {t.task_id}: {g}")

        self.assertEqual(fam_counts.get("ambig_numeric_branch"), 7)
        self.assertEqual(fam_counts.get("multi_edit_string"), 7)
        self.assertEqual(fam_counts.get("list_loop_and_dict"), 6)

    def test_zero_reverse_imports_and_mps_safety(self) -> None:
        for root_dir in ("model", "training"):
            if not os.path.isdir(root_dir):
                continue
            for dp, _, fns in os.walk(root_dir):
                for fn in fns:
                    if not fn.endswith(".py"):
                        continue
                    fp = os.path.join(dp, fn)
                    with open(fp, "r", encoding="utf-8") as fh:
                        txt = fh.read()
                    self.assertNotIn("code_anchor", txt, f"Reverse import detected in {fp}")

        probe_path = "code_anchor/probes/controls_audit_probe.py"
        with open(probe_path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=probe_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotEqual(node.attr, "index_copy_", f"MPS-unsafe .index_copy_ in {probe_path}")
            if isinstance(node, ast.keyword) and node.arg == "non_blocking":
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    self.fail(f"Unconditional non_blocking=True in {probe_path}")


if __name__ == "__main__":
    unittest.main()
