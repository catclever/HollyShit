"""Unit & invariant test suite for `code_anchor/` Step-2B Rich Types & `RepoCartridgeScanner` (#144).

Covers:
1. Rich-type AST compilation, `<= 20` non-AR surface token round-trip, and multi-level block
   indentation (`depth 0 / 1 / 2`) across `str`, `list`, `dict`, `else:`, and bounded `for` loops.
2. Exhaustive `L0_RICH_ARITY_MASK` syntax, scope, and zero-adjacent-string-literal validity
   across 100% of `RICH_OP_VOCAB` (`332` rich ops) + cross-polytope `256-D` anchor orthogonality.
3. `encode_rich_state_summary` (`Sigma_t -> R^256`) multi-type sensitivity & numerical stability.
4. `RepoCartridgeScanner` AST security filtering (`import`, `open`, `print`, `__dunder__`,
   infinite-loop step cap, constant stubs), automatic multi-type signature inference, `#080`
   anonymization audit (`anonymize=True` vs `False`), and `.pt` `weights_only=True` `< 1e-6` parity.
5. Strict signature & runtime anti-cheat isolation from `unseen_grade_io` during multi-type
   `synthesize_rich_with_prompt_repair` + deep-copy input mutation guard.
6. MPS safety AST check across all `code_anchor/` `.py` files + `model/` & `training/` zero
   reverse-import boundary guard.
"""

from __future__ import annotations

import ast
import inspect
import os
import tempfile
import unittest
from typing import Any, List, Tuple
from unittest import mock

import torch

from code_anchor.cartridges.repo_cartridge_scanner import (
    RepoCartridgeScanner,
    RichCallSiteBehaviorRightBrain,
)
from code_anchor.l0_ast.arity_mask import has_adjacent_string_literals
from code_anchor.l0_ast.rich_type_compiler import (
    L0_RICH_ARITY_MASK,
    RICH_OP_VOCAB,
    RICH_SYNTAX_TOKEN_VOCAB,
    RichUniversalSlotAnchorBank,
    assemble_rich_function_source,
    build_rich_op_arity_slot_masks,
    compile_rich_function_ast,
    detokenize_rich_statement_surface,
    encode_rich_state_summary,
    render_rich_slots_arity_safe,
    tokenize_rich_statement_surface,
    verify_rich_complete_function,
    verify_rich_statement_code,
)
from code_anchor.probes.exec_repair_loop import UniversalRepairDeltaNetRightBrain
from code_anchor.probes.step2b_rich_repo_probe import (
    evaluate_rich_candidate_on_prompt_io,
    synthesize_rich_with_prompt_repair,
)
from code_anchor.probes.universal_brain_harness import NonARSimplexCodeLeftBrain
from code_anchor.protocol import UniversalAnchorSpec
from code_anchor.trace_sandbox import exec_tracer
from code_anchor.trace_sandbox.exec_tracer import execute_pure_function

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestCodeAnchorStep2B(unittest.TestCase):
    """Comprehensive Step-2B rich-type compiler, auto-scanner, anti-cheat, and boundary tests."""

    def test_rich_type_ast_compilation_and_indentation_roundtrip(self) -> None:
        programs = [
            (
                "str_norm",
                (
                    "def str_norm(s, sep):\n"
                    "    t0 = s.strip()\n"
                    "    t1 = t0.lower()\n"
                    "    t2 = t1.replace(sep, '_')\n"
                    "    if t2.startswith('a'):\n"
                    "        return t2.upper()\n"
                    "    else:\n"
                    "        return t2[:4]"
                ),
                (("  Alpha-Beta ", "-"), ("  hello-world ", "-")),
            ),
            (
                "list_loop_filter",
                (
                    "def list_loop_filter(xs, bound):\n"
                    "    t0 = sorted(xs)\n"
                    "    acc = []\n"
                    "    for item in t0:\n"
                    "        if item >= bound:\n"
                    "            acc.append(item)\n"
                    "    return acc"
                ),
                (([5, 1, 8, 3, 6], 5), ([2, -1, 4], 10)),
            ),
            (
                "dict_safe_update",
                (
                    "def dict_safe_update(d, k):\n"
                    "    t0 = d.copy()\n"
                    "    t1 = t0.get(k, 0)\n"
                    "    t2 = t1 + 3\n"
                    "    t0[k] = t2\n"
                    "    return t0.get(k, -1)"
                ),
                (({"a": 4, "b": 1}, "a"), ({"a": 4}, "missing")),
            ),
        ]

        for fn_name, src, test_cases in programs:
            fn_node = ast.parse(src).body[0]
            self.assertIsInstance(fn_node, ast.FunctionDef)
            cf = compile_rich_function_ast(fn_node, source_file=fn_name)
            self.assertIsNotNone(cf, f"Failed compiling {fn_name}")
            assert cf is not None
            self.assertTrue(cf.is_full_body_lossless, f"Expected 100% 4-slot lossless on {fn_name}")

            # Verify <= 20 non-AR surface tokens & surface detokenizer round-trip per beat
            reconstructed_beats: List[Tuple[int, str]] = []
            for b in cf.beats:
                self.assertEqual(b.extra_meta, ())
                self.assertLessEqual(len(b.surface_tokens), 20)
                act = [s.name for s in b.active_scope_before]
                fresh = b.target_lhs if (b.target_lhs not in act and not b.target_lhs.startswith(("<", "LIT:"))) else "v_new"
                tids, _ = tokenize_rich_statement_surface(
                    b.canonical_code, act, indent_level=b.indent_level, max_beat_tokens=20, target_fresh_name=(fresh if fresh != "v_new" else None)
                )
                det_ind, det_code = detokenize_rich_statement_surface(tids, act, fresh_name=fresh)
                self.assertEqual(det_ind, b.indent_level)
                self.assertEqual(" ".join(det_code.split()), " ".join(b.canonical_code.split()))
                reconstructed_beats.append((det_ind, det_code))

            rebuilt_src = assemble_rich_function_source(
                reconstructed_beats, func_name=fn_name, params=cf.params
            )
            syn_ok, scp_ok, undef = verify_rich_complete_function(rebuilt_src, params=cf.params)
            self.assertTrue(syn_ok and scp_ok, f"Verification failed on {rebuilt_src}: {undef}")

            for args in test_cases:
                ok_orig, v_orig, _ = execute_pure_function(src, fn_name, args=args)
                ok_reb, v_reb, err_reb = execute_pure_function(rebuilt_src, fn_name, args=args)
                self.assertTrue(ok_orig and ok_reb, f"Exec failed on {fn_name}: {err_reb}")
                self.assertEqual(v_orig, v_reb)

    def test_exhaustive_l0_rich_arity_mask_syntax_and_cross_polytope_geometry(self) -> None:
        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        bank = RichUniversalSlotAnchorBank(spec=spec).to(device)
        op_b = bank.get_op_bank()
        self.assertEqual(tuple(op_b.shape), (len(RICH_OP_VOCAB), 256))

        # Verify cross-polytope unit-sphere geometry: max off-diagonal cosine <= 1e-5!
        gram = op_b @ op_b.T
        off_diag = gram.masked_fill(torch.eye(op_b.size(0), dtype=torch.bool), -1.0)
        self.assertLessEqual(float(off_diag.max().item()), 1e-5)

        active_names = ["x", "y", "acc", "d"]
        checked_combos = 0
        for op_id, op_name in enumerate(RICH_OP_VOCAB):
            if op_name == "UNK_OP":
                continue
            ar_spec = L0_RICH_ARITY_MASK[op_name]
            m1, m2, m3 = build_rich_op_arity_slot_masks(op_id, n_active=len(active_names), device=device)
            s1_list = torch.nonzero(m1, as_tuple=False).flatten().tolist()
            s2_list = torch.nonzero(m2, as_tuple=False).flatten().tolist()
            s3_list = torch.nonzero(m3, as_tuple=False).flatten().tolist()
            self.assertTrue(s1_list and s2_list and s3_list, f"Empty slot mask for {op_name}")

            for s1 in s1_list[:3]:
                for s2 in s2_list[:3]:
                    s2_eff = s1 if ar_spec.tie_slot2_to_slot1 else s2
                    for s3 in s3_list[:3]:
                        s3_eff = 0 if (ar_spec.collapse_opt_pair and s2_eff == 0) else s3
                        _, code = render_rich_slots_arity_safe(
                            (op_id, s1, s2_eff, s3_eff), active_names, fresh_name="t_fresh"
                        )
                        ver = verify_rich_statement_code(code, active_names=active_names)
                        self.assertTrue(ver.syntax_valid, f"Syntax invalid for {op_name}: {code!r}")
                        self.assertTrue(ver.scope_valid, f"Scope invalid for {op_name}: {code!r} ({ver.undefined_names})")
                        self.assertFalse(has_adjacent_string_literals(code), f"Adjacent str literal in {code!r}")
                        checked_combos += 1
        self.assertGreater(checked_combos, 2000)

    def test_encode_rich_state_summary_multitype_sensitivity(self) -> None:
        v_lower = encode_rich_state_summary(
            {"s": "hello_world", "xs": [1, 3, 5], "d": {"k": 4}, "k": "k"},
            var_order=("s", "xs", "d", "k"),
        )
        v_upper = encode_rich_state_summary(
            {"s": "  HELLO_WORLD ", "xs": [5, 1, 3], "d": {"k": 4, "m": 9}, "k": "z"},
            var_order=("s", "xs", "d", "k"),
            prev_state={"s": "hello_world", "xs": [1, 3, 5], "d": {"k": 4}, "k": "k"},
        )
        self.assertEqual(len(v_lower), 256)
        self.assertEqual(len(v_upper), 256)
        self.assertTrue(all(isinstance(x, float) for x in v_lower + v_upper))
        self.assertNotEqual(v_lower[0:36], v_upper[0:36])    # str case/whitespace/len changed
        self.assertNotEqual(v_lower[36:72], v_upper[36:72])  # list sortedness changed
        self.assertNotEqual(v_lower[72:108], v_upper[72:108])  # dict key-count/sum changed
        self.assertNotEqual(v_lower[216:], v_upper[216:])    # `k in d` membership changed

    def test_repo_cartridge_scanner_filtering_typing_and_pt_bit_exactness(self) -> None:
        mixed_repo_source = '''
import os

SCALE_CONST = 3

def impure_read_disk(path: str) -> str:
    with open(path, "r") as f:
        return f.read()

def impure_dunder_escape(x):
    return x.__class__.__name__

def impure_print_side_effect(s: str) -> str:
    print(s)
    return s.strip()

def infinite_loop_trap(n: int) -> int:
    while True:
        n = n + 1
    return n

def constant_stub(x: int) -> int:
    return 42

def clean_slug_join(title: str, prefix: str) -> str:
    """Normalize whitespace and prefix slug."""
    body = title.strip().lower().replace(" ", "_")
    return prefix.strip() + ":" + body

def sum_above_floor(items: list[int], floor_v: int) -> int:
    """Accumulate items strictly greater than floor_v."""
    acc = 0
    for v in items:
        if v > floor_v:
            acc += v
    return acc

def lookup_scaled_const(table: dict[str, int], key: str) -> int:
    """Lookup key in dict and multiply by module constant."""
    return table.get(key, 0) * SCALE_CONST
'''
        with tempfile.TemporaryDirectory(prefix="test_scanner_2b_") as tmp_dir:
            mod_path = os.path.join(tmp_dir, "mixed_module.py")
            with open(mod_path, "w", encoding="utf-8") as fh:
                fh.write(mixed_repo_source)

            scanner = RepoCartridgeScanner(device=torch.device("cpu"))
            cart_anon = scanner.mount_repository(
                mod_path, anonymize=True, shuffle_seed=None, finetune_steps=40
            )
            self.assertEqual(cart_anon.num_functions, 3)
            self.assertEqual(cart_anon.fn_ids, ("fn_01", "fn_02", "fn_03"))
            orig_names = {e.orig_name for e in cart_anon.entries}
            self.assertEqual(orig_names, {"clean_slug_join", "sum_above_floor", "lookup_scaled_const"})

            sig_by_orig = {e.orig_name: (e.param_types, e.return_type) for e in cart_anon.entries}
            self.assertEqual(sig_by_orig["clean_slug_join"], (("str", "str"), "str"))
            self.assertEqual(sig_by_orig["sum_above_floor"], (("list[int]", "int"), "int"))
            self.assertEqual(sig_by_orig["lookup_scaled_const"], (("dict[str,int]", "str"), "int"))

            for e in cart_anon.entries:
                self.assertTrue(e.anonymization_audit_passed)
                self.assertNotIn(e.orig_name, e.executable_source)
                self.assertNotIn("SCALE_CONST", e.executable_source)

            cart_named = scanner.mount_repository(
                mod_path, anonymize=False, shuffle_seed=None, finetune_steps=20
            )
            self.assertEqual(
                set(cart_named.fn_ids),
                {"clean_slug_join", "sum_above_floor", "lookup_scaled_const"},
            )

            pt_file = os.path.join(tmp_dir, "cartridge_v2b.pt")
            parity = RepoCartridgeScanner.verify_cartridge_reload_parity(cart_anon, pt_file)
            self.assertTrue(parity["passed"])
            self.assertLess(parity["max_abs_diff"], 1e-6)

    def test_strict_zero_unseen_grade_io_access_and_mutation_isolation(self) -> None:
        sig = inspect.signature(synthesize_rich_with_prompt_repair)
        forbidden = {"unseen_grade_io", "grade_inputs", "grade_outputs", "grade_io", "gt_source", "task"}
        self.assertEqual(set(sig.parameters.keys()) & forbidden, set())

        # Verify mutating candidates cannot corrupt caller's `prompt_io` lists/dicts
        prompt_list_io = (
            ([1, 5, 2], 3, [5]),
            ([8, 1, 4], 2, [8, 4]),
            ([2, 2], 5, []),
            ([9, 0, 6], 4, [9, 6]),
        )
        snap_before = [list(xs) for xs, _, _ in prompt_list_io]
        mutating_prog = "def solve(x, y):\n    x.append(999)\n    return x"
        obs_mut = evaluate_rich_candidate_on_prompt_io(mutating_prog, prompt_list_io)
        self.assertFalse(obs_mut.passed_all_prompt)
        self.assertEqual([list(xs) for xs, _, _ in prompt_list_io], snap_before)

        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        bank = RichUniversalSlotAnchorBank(spec=spec).to(device)
        lb = NonARSimplexCodeLeftBrain(
            spec=spec, vocab_size=len(RICH_SYNTAX_TOKEN_VOCAB), hidden_dim=96, num_flow_steps=2
        ).to(device)
        rb = UniversalRepairDeltaNetRightBrain(
            spec=spec, io_feat_dim=48, hidden_dim=128, exec_slice_dim=32, num_layers=1, exec_state_dim=256, use_l3_cross_attn=True
        ).to(device)
        rb_beh = RichCallSiteBehaviorRightBrain(hidden_dim=64, slot_dim=256, num_layers=1).to(device)

        allowed_ops = {"ASSIGN_LIST", "FOR_ITER", "D1@IF_GT", "D2@EXPR_LIST_APPEND", "RETURN_VAL"}
        forbidden_grade_lists = {tuple([10, 20, 30]), tuple([7, 7, 7])}
        allowed_prompt_lists = {tuple(xs) for xs, _, _ in prompt_list_io}

        # 1. Arm_0 Blind Top-1 must make ZERO sandbox calls!
        def _forbid_sandbox(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Sandbox called during Arm_0_Blind_Top1!")

        with mock.patch("code_anchor.probes.step2b_rich_repo_probe.trace_function_execution", side_effect=_forbid_sandbox), \
             mock.patch.object(exec_tracer, "trace_function_execution", side_effect=_forbid_sandbox):
            res0 = synthesize_rich_with_prompt_repair(
                model=rb,
                left_brain=lb,
                anchor_bank=bank,
                prompt_io=prompt_list_io,
                allowed_ops=allowed_ops,
                device=device,
                max_repair_rounds=0,
                use_prompt_filter=False,
            )
        self.assertEqual(res0.total_prompt_sandbox_evals, 0)

        # 2. Repair R=3 must ONLY touch `prompt_io` inputs and NEVER touch unseen grading inputs!
        orig_trace = exec_tracer.trace_function_execution
        seen_inputs: List[Tuple[int, ...]] = []

        def _spy_trace(source_code: str, func_name: str, args: Tuple[Any, ...] = (), **kwargs: Any) -> Any:
            xs_tup = tuple(args[0])
            if xs_tup in forbidden_grade_lists:
                raise AssertionError(f"ILLEGAL unseen grading input executed: {xs_tup}")
            seen_inputs.append(xs_tup)
            return orig_trace(source_code, func_name, args=args, **kwargs)

        with mock.patch("code_anchor.probes.step2b_rich_repo_probe.trace_function_execution", side_effect=_spy_trace):
            res_r3 = synthesize_rich_with_prompt_repair(
                model=rb,
                left_brain=lb,
                anchor_bank=bank,
                prompt_io=prompt_list_io,
                allowed_ops=allowed_ops,
                device=device,
                max_repair_rounds=3,
                use_prompt_filter=True,
                rb_beh_frozen=rb_beh,
            )
        self.assertGreater(len(seen_inputs), 0)
        self.assertTrue(set(seen_inputs).issubset(allowed_prompt_lists))
        self.assertEqual(set(seen_inputs) & forbidden_grade_lists, set())
        self.assertGreaterEqual(res_r3.total_prompt_sandbox_evals, 1)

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
                                self.fail(f"Forbidden unconditional non_blocking=True in {path}:{node.lineno}")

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
