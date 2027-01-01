"""Comprehensive fast unit tests for `code_anchor/` Step-0 Three-Gate Probe (#138).

Runs cleanly under both `python -m unittest` and `pytest`.

Covers:
1. L0 AST 4-slot frame compilation, `A_active` lexical scope tracking, surface token
   round-trip (`<= 20` tokens), and syntax/scope/`LineCopyTrap` verification.
2. File-disjoint real local Python `stdlib` + `HollyShit` corpus collection (`0` file overlap).
3. Strict AST anonymization (`fn_01..fn_32`, `v0, v1, ...`, 0 leaked identifiers/docstrings/annotations).
4. Restricted `sys.settrace` sandbox safety (blocks I/O, imports, dunders, infinite loops)
   and `Sigma_t -> Sigma_{t+1}` (`256-D`) state extraction + Execution Pass@1 grading.
5. `#076` zero-template-overlap & `#080` lexical token-bag overlap (`>= 0.85`) audit on `Suite-G2`.
6. Gate 3 anonymized `Suite-G3` audit & static Body-AST parameter-swap symmetry.
7. Universal `4 x 256-D` (`1024-D`) Dual-Brain harness forward/backward & MPS safety hygiene.
8. Non-negotiable architectural boundary: ZERO reverse imports of `code_anchor` in `model/` or `training/`.
"""

from __future__ import annotations

import ast
import os
import sys
import unittest

import torch

from code_anchor.cartridges.body_ast_cartridge import (
    BodyASTCartridgeEncoder,
    CallSiteBehaviorRightBrain,
    NameOnlyCartridgeEncoder,
    build_gate3_anonymized_repos,
    extract_callsite_io_sequence,
    extract_static_ast_body_features,
    finetune_l3_cartridge_rows_fewshot,
)
from code_anchor.l0_ast.python_ast_compiler import (
    anonymize_function_ast,
    audit_anonymization,
    collect_file_disjoint_corpus,
    compile_source_functions,
    detokenize_statement_surface,
    tokenize_statement_surface,
    verify_statement_code,
)
from code_anchor.probes.universal_brain_harness import (
    L1_SYM_COUNT,
    NonARSimplexCodeLeftBrain,
    UniversalDeltaNetRightBrain,
    UniversalSlotAnchorBank,
    bootstrap_delta_ci,
    bootstrap_mean_ci,
    snap_slot_competitive,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, SlotRole, UniversalAnchorSpec
from code_anchor.trace_sandbox.exec_tracer import (
    build_gate2_divergence_dataset,
    check_execution_pass_at_1,
    compute_lexical_bag_overlap,
    execute_pure_function,
    trace_function_execution,
)

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestCodeAnchorStep0(unittest.TestCase):
    """Unit & invariant test suite for `code_anchor/` Step-0 three-gate probe."""

    def test_l0_ast_compilation_scope_and_roundtrip(self) -> None:
        src = """
def sample_calc(alpha, beta):
    total = alpha + beta
    diff = alpha - beta
    if diff > 0:
        out = total * 2
    return out
"""
        funcs = compile_source_functions(src, source_file="mem.py", min_beats=4, max_beats=10)
        self.assertEqual(len(funcs), 1)
        cf = funcs[0]
        self.assertEqual(cf.params, ("alpha", "beta"))
        self.assertEqual(len(cf.beats), 5)
        self.assertEqual(
            cf.beats[0].slot_roles,
            (
                SlotRole.OP_OR_PRED,
                SlotRole.TARGET_OR_ARG0,
                SlotRole.PRIMARY_OR_ARG1,
                SlotRole.SECONDARY_OR_META,
            ),
        )
        self.assertEqual(cf.beats[0].op_kind, "ASSIGN_ADD")
        self.assertEqual([s.name for s in cf.beats[0].active_scope_before], ["alpha", "beta"])
        self.assertIn("total", [s.name for s in cf.beats[0].active_scope_after])

        for b in cf.beats:
            self.assertLessEqual(len(b.surface_tokens), UniversalAnchorSpec().max_beat_tokens)
            active = [s.name for s in b.active_scope_before]
            fresh = b.target_lhs if (b.target_lhs not in active and not b.target_lhs.startswith("<")) else None
            tids, _ = tokenize_statement_surface(b.canonical_code, active, target_fresh_name=fresh)
            rebuilt = detokenize_statement_surface(tids, active, fresh_name=fresh or "v_new")
            ver = verify_statement_code(rebuilt, active)
            self.assertTrue(ver.syntax_valid)
            self.assertTrue(ver.scope_valid)

    def test_statement_verifier_catches_syntax_ghost_and_copy(self) -> None:
        v_bad_syn = verify_statement_code("x = + * y", active_names=["x", "y"])
        self.assertFalse(v_bad_syn.syntax_valid)
        self.assertFalse(v_bad_syn.scope_valid)

        v_ghost = verify_statement_code("z = x + ghost_var", active_names=["x", "y"])
        self.assertTrue(v_ghost.syntax_valid)
        self.assertFalse(v_ghost.scope_valid)
        self.assertIn("ghost_var", v_ghost.undefined_names)

        v_copy = verify_statement_code(
            "z = x + y",
            active_names=["x", "y"],
            prev_statements=["a = 1", "z = x + y"],
        )
        self.assertTrue(v_copy.syntax_valid)
        self.assertTrue(v_copy.scope_valid)
        self.assertTrue(v_copy.is_line_copy_prev)
        self.assertTrue(v_copy.is_line_copy_any)

    def test_file_disjoint_real_corpus_collection(self) -> None:
        corpus = collect_file_disjoint_corpus(
            workspace_root=WORKSPACE_ROOT,
            train_ratio=0.80,
            seed=42,
            max_train_funcs=80,
            max_val_funcs=40,
        )
        self.assertEqual(corpus["file_overlap_count"], 0)
        self.assertEqual(len(set(corpus["train_files"]) & set(corpus["val_files"])), 0)
        self.assertGreater(len(corpus["train_funcs"]), 0)
        self.assertGreater(len(corpus["val_funcs"]), 0)
        self.assertGreater(corpus["n_stdlib_train_files"], 0)
        self.assertGreater(corpus["n_stdlib_val_files"], 0)

    def test_ast_anonymizer_zero_leak_and_semantic_equivalence(self) -> None:
        orig_src = '''
def compute_net_margin(gross_revenue: int, platform_fee: int) -> int:
    """Compute net margin after doubling platform_fee."""
    doubled_fee = 2 * platform_fee
    net_profit = gross_revenue - doubled_fee
    return net_profit
'''
        anon_src, _, orig_ids, docs = anonymize_function_ast(orig_src, anon_name="fn_17")
        aud = audit_anonymization(anon_src, orig_ids, docs)
        self.assertTrue(aud["passed"], f"Anonymizer leaked: {aud}")
        for forbidden in ("compute_net_margin", "gross_revenue", "platform_fee", "doubled_fee", "net_profit", "margin"):
            self.assertNotIn(forbidden, anon_src.lower())
        self.assertIn("def fn_17(v0, v1):", anon_src)

        ok_orig, val_orig, _ = execute_pure_function(orig_src, "compute_net_margin", (25, 4))
        ok_anon, val_anon, _ = execute_pure_function(anon_src, "fn_17", (25, 4))
        self.assertTrue(ok_orig and ok_anon)
        self.assertEqual(val_orig, 17)
        self.assertEqual(val_anon, 17)

    def test_sandbox_blocks_unsafe_ops_and_infinite_loops(self) -> None:
        prev_trace = sys.gettrace()

        ok_imp, _, err_imp = execute_pure_function("import os\ndef f():\n    return 1", "f")
        self.assertFalse(ok_imp)
        self.assertIn("SecurityError", err_imp or "")

        ok_io, _, err_io = execute_pure_function("def f():\n    return open('/etc/passwd')", "f")
        self.assertFalse(ok_io)
        self.assertIn("SecurityError", err_io or "")

        ok_dunder, _, err_dunder = execute_pure_function("def f(x):\n    return x.__class__", "f", (1,))
        self.assertFalse(ok_dunder)
        self.assertIn("SecurityError", err_dunder or "")

        ok_inf, _, err_inf = execute_pure_function(
            "def f():\n    x = 0\n    while True:\n        x += 1", "f", max_steps=40
        )
        self.assertFalse(ok_inf)
        self.assertIn("StepLimit", err_inf or "")

        # Verify sys.settrace hook was cleanly restored
        self.assertIs(sys.gettrace(), prev_trace)

    def test_trace_state_summary_and_pass_at_1(self) -> None:
        src = """
def prog():
    a = 8
    b = 3
    c = a - b
    return c
"""
        tr = trace_function_execution(src, "prog", tracked_var_order=["a", "b", "c"])
        self.assertTrue(tr.ok)
        self.assertEqual(tr.return_value, 5)
        self.assertGreaterEqual(len(tr.steps), 3)
        self.assertEqual(len(tr.steps[0].post_vec), ExecutionStateDeltaSpec().state_summary_dim)
        # After beat 0 (`a = 8`), var 0 (`a`) is defined & > 5 (index 0 and index 9)
        self.assertEqual(tr.steps[0].post_vec[0], 1.0)
        self.assertEqual(tr.steps[0].post_vec[9], 1.0)

        bad_src = "def prog():\n    a = 8\n    b = 3\n    c = b - a\n    return c\n"
        g_ok = check_execution_pass_at_1(src, src, "prog", test_inputs=((),))
        g_bad = check_execution_pass_at_1(bad_src, src, "prog", test_inputs=((),))
        self.assertTrue(g_ok["pass_at_1"])
        self.assertFalse(g_bad["pass_at_1"])

    def test_suite_g2_zero_template_overlap_and_high_lexical_overlap(self) -> None:
        ds = build_gate2_divergence_dataset(
            train_pairs_per_template=6,
            val_pairs_per_template=6,
            min_lexical_overlap=0.85,
            seed=42,
        )
        self.assertEqual(ds["template_overlap_count"], 0)
        self.assertEqual(len(ds["train_template_hashes"] & ds["val_template_hashes"]), 0)
        self.assertGreaterEqual(ds["val_min_lexical_overlap"], 0.85)
        self.assertGreater(len(ds["val_pairs"]), 0)
        for p_pos, p_neg in ds["val_pairs"]:
            self.assertEqual(p_pos.polarity, 1)
            self.assertEqual(p_neg.polarity, 0)
            self.assertNotEqual(p_pos.gt_return_value, p_neg.gt_return_value)
            vis_pos = list(p_pos.prefix_lines) + [p_pos.if_line, p_pos.true_branch_line, p_pos.false_branch_line]
            vis_neg = list(p_neg.prefix_lines) + [p_neg.if_line, p_neg.true_branch_line, p_neg.false_branch_line]
            self.assertGreaterEqual(compute_lexical_bag_overlap(vis_pos, vis_neg), 0.85)

    def test_suite_g3_anonymized_repos_and_static_swap_symmetry(self) -> None:
        repos = build_gate3_anonymized_repos(seed=42)
        self.assertGreaterEqual(repos["n_heldout"], 16)
        self.assertGreaterEqual(repos["n_heldout_stdlib"], 5)
        self.assertEqual(repos["io_overlap_count"], 0)
        self.assertTrue(repos["all_audits_passed"])
        self.assertEqual(repos["n_heldout_asymmetric"], repos["n_heldout"])

        asym_src = "def fn_01(v0, v1):\n    v2 = 4 * v1\n    return v0 - v2"
        f_fwd = extract_static_ast_body_features(asym_src, swap_params=False)
        f_rev = extract_static_ast_body_features(asym_src, swap_params=True)
        self.assertNotEqual(f_fwd["dataflow_vec"], f_rev["dataflow_vec"])

        seq, ok = extract_callsite_io_sequence(asym_src, "fn_01", swap_args=False)
        self.assertTrue(ok)
        self.assertEqual(len(seq), 6)

    def test_universal_brain_full_4x256_forward_backward_and_snapping(self) -> None:
        spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
        self.assertEqual(spec.flat_dim, 1024)
        device = torch.device("cpu")

        bank = UniversalSlotAnchorBank(spec=spec).to(device)
        rb = UniversalDeltaNetRightBrain(spec=spec, hidden_dim=128, num_layers=2, num_heads=4, num_modes=4).to(device)
        lb = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=96, num_flow_steps=2).to(device)

        slot_ids = torch.tensor([[[2, 10, 12, 0], [4, 11, 10, 12], [58, 1, 11, 0]]], dtype=torch.long)
        z_seq = bank.embed_slot_ids(slot_ids)
        self.assertEqual(tuple(z_seq.shape), (1, 3, 4, 256))
        norms = z_seq.norm(p=2, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

        h_seq = rb.forward_sequence(z_seq[:, :-1])
        loss, _ = rb.callosum.compute_wta_loss(
            h=h_seq.reshape(-1, h_seq.size(-1)),
            target_frames=z_seq[:, 1:].reshape(-1, 4, 256),
            target_slot_ids=slot_ids[:, 1:].reshape(-1, 4),
            anchor_bank=bank,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in rb.parameters()))

        # Slot-Competitive Snapper must NEVER emit out-of-range active pointer indices
        z_rand = torch.randn(4, 256)
        n_act = 3
        snapped, (_, s1, s2, s3) = snap_slot_competitive(z_rand, bank, n_active=n_act)
        self.assertEqual(tuple(snapped.shape), (4, 256))
        for sid in (s1, s2, s3):
            self.assertLess(sid, L1_SYM_COUNT + n_act, f"Out-of-scope pointer index emitted: {sid}")

        # Non-AR Left Brain produces (B, 20, V) logits in 1 forward pass
        logits = lb(snapped.unsqueeze(0))
        self.assertEqual(tuple(logits.shape[:2]), (1, 20))
        self.assertTrue(torch.isfinite(logits).all())

        # Gate 3 neural modules smoke test
        g3_rb = CallSiteBehaviorRightBrain(hidden_dim=64, slot_dim=256, num_layers=1).to(device)
        g3_body = BodyASTCartridgeEncoder(hidden_dim=64, slot_dim=256, num_layers=1).to(device)
        g3_name = NameOnlyCartridgeEncoder(slot_dim=256, hidden_dim=64).to(device)
        q_out = g3_rb(torch.randn(4, 6, 28))
        b_out = g3_body(torch.randn(4, 16, 24), torch.ones(4, 16, dtype=torch.bool), torch.randn(4, 96))
        n_out = g3_name.encode_names(["fn_01", "fn_02", "fn_03", "fn_04"], device)
        self.assertEqual(tuple(q_out.shape), (4, 256))
        self.assertEqual(tuple(b_out.shape), (4, 256))
        self.assertEqual(tuple(n_out.shape), (4, 256))
        tuned = finetune_l3_cartridge_rows_fewshot(b_out, q_out, torch.arange(4), steps=5)
        self.assertEqual(tuple(tuned.shape), (4, 256))
        self.assertTrue(torch.isfinite(tuned).all())

        ci = bootstrap_mean_ci([1.0, 1.0, 0.0, 1.0], n_boot=100, seed=42)
        dci = bootstrap_delta_ci([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], n_boot=100, seed=42)
        self.assertTrue(0.0 <= ci["ci_lo"] <= ci["mean"] <= ci["ci_hi"] <= 1.0)
        self.assertAlmostEqual(dci["mean"], 1.0, places=6)

    def test_mps_safety_hygiene_in_code_anchor(self) -> None:
        """AST-verify ZERO `.index_copy_` and ZERO unconditional `non_blocking=True` in `code_anchor/`."""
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
                                f"Forbidden MPS `.index_copy_` in {path}:{node.lineno}",
                            )
                        for kw in node.keywords:
                            if kw.arg == "non_blocking" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                self.fail(
                                    f"Forbidden unconditional `non_blocking=True` in {path}:{node.lineno}"
                                )

    def test_zero_reverse_imports_of_code_anchor_in_model_and_training(self) -> None:
        """Verify `model/` and `training/` maintain 0 reverse imports of `code_anchor`."""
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
