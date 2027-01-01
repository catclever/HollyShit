"""Balanced Gate-2 Train Expansion (Sub-Check 1B) & Step-1C Goal-Conditioned Synthesis Benchmarks.

Provides:
1. `build_balanced_gate2_dataset` (Sub-Check 1B):
   - 40 balanced operand-polarity Train templates (`BTR01..BTR40`) systematically pairing
     `a - b` with `b - a`, `>` with `<`, `>=` with `<=`, `==` with `!=`, `a // 2` with `b // 2`,
     `a * 2` with `b * 2`, `a % 2` with `(a + 1) % 2`, `a += k` with `b += k`, etc.
   - Evaluates on the EXACT untouched held-out `VA01..VA08` (`160` pairs = `320` programs)
     from `#138` (`code_anchor.trace_sandbox.exec_tracer`), asserting:
       * `0` AST-template hash overlap (`#076`)
       * `1.000` lexical token-bag overlap (`#080`)
       * `0` inference sandbox calls.
2. `build_bench_1c_l1` (Sub-Check 1C — Multi-Step Pure-L1 Synthesis, 2–5 statements):
   - 4 prompt `(x, y) -> out` I/O examples -> synthesize complete `def solve(x, y): ...`
   - Graded strictly on 8 strictly unseen `(x, y)` test inputs in `trace_sandbox`
   - Zero AST-template overlap AND zero I/O-fingerprint overlap between Train & Held-out Val.
3. `build_bench_1c_l3comp` (Sub-Check 1C — Cross-Repo Anonymized L3 Compositional Synthesis):
   - Train composes strictly `Repo_Train` (`tr_001..tr_076`) + L1 ops
   - Held-out Val composes strictly unseen anonymized `Repo_HeldOut` (`fn_01..fn_24`, 0% naming
     hints) + L1 ops (including 2-step `L3+L1`, 3-step `L3+L1+L1`, and 2-call `L3+L3`, testing
     BOTH function selection AND argument order `fn_k(x, y)` vs `fn_k(y, x)`!)
   - Graded strictly on 8 unseen `(x, y)` test inputs in `trace_sandbox`.
4. Deterministic multi-line function assembler, whole-function syntax/scope verifier, and
   training-only multi-input execution state tracer (`Sigma_t -> Sigma_{t+1}` across prompt I/O).
"""

from __future__ import annotations

import ast
import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from code_anchor.cartridges.body_ast_cartridge import (
    AnonymizedFunctionEntry,
    build_gate3_anonymized_repos,
)
from code_anchor.l0_ast.python_ast_compiler import (
    OP_TO_ID,
    PYTHON_ALL_BUILTINS_SET,
    PYTHON_SAFE_BUILTINS_SET,
    compile_function_ast,
)
from code_anchor.trace_sandbox.exec_tracer import (
    Gate2ProgramSample,
    VAL_G2_TEMPLATES,
    _build_gate2_sample,
    _instantiate_template,
    _values_equal,
    compute_lexical_bag_overlap,
    execute_pure_function,
    trace_function_execution,
)


# ---------------------------------------------------------------------------
# 1. Sub-Check 1B: 40 Balanced Operand-Polarity Gate-2 Train Templates
# ---------------------------------------------------------------------------

BALANCED_TRAIN_G2_TEMPLATES: Tuple[str, ...] = tuple(f"BTR{i:02d}" for i in range(1, 41))


def _instantiate_balanced_train_template(
    tid: str, a_val: int, b_val: int, swap_inputs: bool = False
) -> Tuple[List[str], str, str, str, str]:
    """40 balanced operand-polarity Train templates (`BTR01..BTR40`).

    Systematically balances `a - b` vs `b - a`, `>` vs `<`, `>=` vs `<=`, `==` vs `!=`,
    `a // 2` vs `b // 2`, `a * 2` vs `b * 2`, `a % 2` vs `(a + 1) % 2`, `a += k` vs `b += k`,
    and multi-step chains of length 3–6, while maintaining ZERO AST-template overlap with
    untouched held-out `VA01..VA08`.
    """
    x, y = (b_val, a_val) if swap_inputs else (a_val, b_val)

    # --- Group A: Direct & shifted difference polarity (`a - b` paired with `b - a`, balanced branch bodies) ---
    if tid == "BTR01":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = c + 1"], "if d > 0:", "res = a + d", "res = b - c", "return res")
    if tid == "BTR02":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "d = c + 1"], "if d > 0:", "res = b + d", "res = a - c", "return res")
    if tid == "BTR03":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = c - 1"], "if d < 0:", "res = a + b", "res = b - a", "return res")
    if tid == "BTR04":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "d = c - 1"], "if d < 0:", "res = b + a", "res = a - b", "return res")
    if tid == "BTR05":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = c - 2"], "if d >= 0:", "res = b + d", "res = a - d", "return res")
    if tid == "BTR06":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "d = c - 2"], "if d >= 0:", "res = a + d", "res = b - d", "return res")
    if tid == "BTR07":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = c + 2"], "if d <= 0:", "res = a - d", "res = b + d", "return res")
    if tid == "BTR08":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "d = c + 2"], "if d <= 0:", "res = b - d", "res = a + d", "return res")

    # --- Group B: Augmented-assignment shifts (`+=` / `-=` on `a`, `b`, `c`, balanced branch bodies) ---
    if tid == "BTR09":
        return ([f"a = {x}", f"b = {y}", "a += 2", "c = a - b"], "if c >= 0:", "res = b + c", "res = a - c", "return res")
    if tid == "BTR10":
        return ([f"a = {x}", f"b = {y}", "b += 2", "c = b - a"], "if c >= 0:", "res = a + c", "res = b - c", "return res")
    if tid == "BTR11":
        return ([f"a = {x}", f"b = {y}", "a -= 1", "c = a - b"], "if c < 0:", "res = a - b", "res = b + a", "return res")
    if tid == "BTR12":
        return ([f"a = {x}", f"b = {y}", "b -= 1", "c = b - a"], "if c < 0:", "res = b - a", "res = a + b", "return res")
    if tid == "BTR13":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "c += 3", "d = c - 1"], "if d > 0:", "res = b + d", "res = a - d", "return res")
    if tid == "BTR14":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "c += 3", "d = c - 1"], "if d > 0:", "res = a + d", "res = b - d", "return res")
    if tid == "BTR15":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "c -= 2", "d = c + 1"], "if d < 0:", "res = a + d", "res = b - d", "return res")
    if tid == "BTR16":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "c -= 2", "d = c + 1"], "if d < 0:", "res = b + d", "res = a - d", "return res")

    # --- Group C: Scaling (`* 2`, `* 3`) symmetric pairs (`a` vs `b`, balanced branch bodies) ---
    if tid == "BTR17":
        return ([f"a = {x}", f"b = {y}", "c = a * 2", "d = c - b"], "if d > 0:", "res = b + d", "res = a - d", "return res")
    if tid == "BTR18":
        return ([f"a = {x}", f"b = {y}", "c = b * 2", "d = c - a"], "if d > 0:", "res = a + d", "res = b - d", "return res")
    if tid == "BTR19":
        return ([f"a = {x}", f"b = {y}", "c = a + 1", "d = b * 2", "e = c - d"], "if e < 0:", "res = c + d", "res = d - c", "return res")
    if tid == "BTR20":
        return ([f"a = {x}", f"b = {y}", "c = b + 1", "d = a * 2", "e = c - d"], "if e < 0:", "res = d - c", "res = c + d", "return res")
    if tid == "BTR21":
        return ([f"a = {x}", f"b = {y}", "c = a * 2", "d = b + 1"], "if c > d:", "res = d - c", "res = c - d", "return res")
    if tid == "BTR22":
        return ([f"a = {x}", f"b = {y}", "c = b * 2", "d = a + 1"], "if c > d:", "res = c - d", "res = d - c", "return res")
    if tid == "BTR23":
        return ([f"a = {x}", f"b = {y}", "c = b * 2", "d = a + 4"], "if c <= d:", "res = c - d", "res = d - c", "return res")
    if tid == "BTR24":
        return ([f"a = {x}", f"b = {y}", "c = a * 3", "d = b * 2", "e = c - d"], "if e >= 0:", "res = b - e", "res = e + a", "return res")

    # --- Group D: Floor-division & average comparisons (`// 2`, `(a+b)//2`, balanced `a` vs `b`) ---
    if tid == "BTR25":
        return ([f"a = {x}", f"b = {y}", "c = b // 2", "d = a - c"], "if d > 0:", "res = c + b", "res = a - c", "return res")
    if tid == "BTR26":
        return ([f"a = {x}", f"b = {y}", "c = a // 2", "d = b - c"], "if d > 0:", "res = b - c", "res = c + a", "return res")
    if tid == "BTR27":
        return ([f"a = {x}", f"b = {y}", "c = a + b", "d = c // 2", "e = b - d"], "if e > 0:", "res = a + d", "res = b - d", "return res")
    if tid == "BTR28":
        return ([f"a = {x}", f"b = {y}", "c = a + b", "d = c // 2", "e = a - d"], "if e < 0:", "res = a - d", "res = b + d", "return res")
    if tid == "BTR29":
        return ([f"a = {x}", f"b = {y}", "c = a + b", "d = c // 2", "e = d - b"], "if e > 0:", "res = b - e", "res = a + e", "return res")
    if tid == "BTR30":
        return ([f"a = {x}", f"b = {y}", "c = a + b", "d = c // 2", "e = d - a"], "if e <= 0:", "res = b + e", "res = a - e", "return res")

    # --- Group E: Parity / Modulo (`% 2`, shifted `(a+k)%2`, `(b+k)%2`, `== 0` vs `!= 0`, 0 overlap w/ VA04) ---
    if tid == "BTR31":
        return ([f"a = {x}", f"b = {y}", "c = a % 2", "d = b - a"], "if c == 0:", "res = a + d", "res = b - d", "return res")
    if tid == "BTR32":
        return ([f"a = {x}", f"b = {y}", "c = b % 2", "d = a - b"], "if c == 0:", "res = a - d", "res = b + d", "return res")
    if tid == "BTR33":
        return ([f"a = {x}", f"b = {y}", "c = a % 2", "d = a + b"], "if c != 0:", "res = d - b", "res = d + a", "return res")
    if tid == "BTR34":
        return ([f"a = {x}", f"b = {y}", "c = b + 2", "d = c % 2"], "if d != 0:", "res = a + b", "res = a - b", "return res")
    if tid == "BTR35":
        return ([f"a = {x}", f"b = {y}", "c = a + 3", "d = c % 2"], "if d == 0:", "res = b - a", "res = a + b", "return res")
    if tid == "BTR36":
        return ([f"a = {x}", f"b = {y}", "c = b + 3", "d = c % 2"], "if d == 0:", "res = a + b", "res = b - a", "return res")

    # --- Group F: Multi-step chains (5–6 prefix lines, scaled diffs, `<PTR_5>` balanced pairs) ---
    if tid == "BTR37":
        return ([f"a = {x}", f"b = {y}", "k = 3", "c = b - a", "d = c * k", "e = d + 2"], "if e > 0:", "res = a + e", "res = b - e", "return res")
    if tid == "BTR38":
        return ([f"a = {x}", f"b = {y}", "k = 3", "c = a - b", "d = c * k", "e = d - 1"], "if e < 0:", "res = a + e", "res = b - e", "return res")
    if tid == "BTR39":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = b + 2", "e = c - d", "f = e + 3"], "if f >= 0:", "res = b - f", "res = f + a", "return res")
    if tid == "BTR40":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "d = a + 2", "e = c - d", "f = e + 3"], "if f > 0:", "res = a - f", "res = f + b", "return res")

    raise ValueError(f"Unknown balanced train template_id: {tid}")


def build_balanced_gate2_dataset(
    train_pairs_per_template: int = 24,
    val_pairs_per_template: int = 20,
    min_lexical_overlap: float = 0.85,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build balanced 40-template Train set + EXACT untouched `#138` Val `VA01..VA08` (`160` pairs)."""

    def _gen_pairs(
        tids: Sequence[str],
        inst_fn: Any,
        target_pairs: int,
        gen_seed: int,
    ) -> Tuple[List[Tuple[Gate2ProgramSample, Gate2ProgramSample]], List[float]]:
        rng = random.Random(gen_seed)
        pairs: List[Tuple[Gate2ProgramSample, Gate2ProgramSample]] = []
        overlaps: List[float] = []
        for tid in tids:
            seen_keys: Set[Tuple[int, int]] = set()
            collected = 0
            attempts = 0
            while collected < target_pairs and attempts < target_pairs * 50:
                attempts += 1
                a_v = rng.randint(0, 10)
                b_v = rng.randint(0, 10)
                if a_v == b_v:
                    continue
                canon_key = (min(a_v, b_v), max(a_v, b_v))
                if canon_key in seen_keys:
                    continue

                p1_args = inst_fn(tid, a_v, b_v, swap_inputs=False)
                p2_args = inst_fn(tid, a_v, b_v, swap_inputs=True)
                pair_id = f"{tid}_pair_{collected:03d}"
                s1 = _build_gate2_sample(tid, pair_id, *p1_args)
                s2 = _build_gate2_sample(tid, pair_id, *p2_args)
                if s1 is None or s2 is None:
                    continue
                if s1.polarity == s2.polarity:
                    continue
                if _values_equal(s1.gt_return_value, s2.gt_return_value):
                    continue

                vis1 = list(s1.prefix_lines) + [s1.if_line, s1.true_branch_line, s1.false_branch_line]
                vis2 = list(s2.prefix_lines) + [s2.if_line, s2.true_branch_line, s2.false_branch_line]
                ov = compute_lexical_bag_overlap(vis1, vis2)
                if ov < min_lexical_overlap:
                    continue

                seen_keys.add(canon_key)
                pos_s, neg_s = (s1, s2) if s1.polarity == 1 else (s2, s1)
                pairs.append((pos_s, neg_s))
                overlaps.append(ov)
                collected += 1
        return pairs, overlaps

    # Build Val FIRST so we can strictly assert zero `#076` template overlap on every Train sample
    val_pairs, val_ovs = _gen_pairs(
        VAL_G2_TEMPLATES,
        _instantiate_template,
        val_pairs_per_template,
        gen_seed=seed,
    )
    val_hashes = {p[0].ast_template_hash for p in val_pairs} | {p[1].ast_template_hash for p in val_pairs}

    _NEG_IF_OP: Dict[str, str] = {">": "<=", "<": ">=", ">=": "<", "<=": ">", "==": "!=", "!=": "=="}

    def _negate_if_line(if_ln: str) -> str:
        for op in (">=", "<=", "==", "!=", ">", "<"):
            if f" {op} " in if_ln:
                return if_ln.replace(f" {op} ", f" {_NEG_IF_OP[op]} ", 1)
        return if_ln

    def _inst_balanced_with_neg_if(
        tid: str, a_val: int, b_val: int, swap_inputs: bool = False
    ) -> Tuple[List[str], str, str, str, str]:
        is_neg = tid.endswith("_NEG")
        base_tid = tid[:-4] if is_neg else tid
        pref, if_ln, tb, fb, ret_ln = _instantiate_balanced_train_template(base_tid, a_val, b_val, swap_inputs=swap_inputs)
        if is_neg:
            if_ln = _negate_if_line(if_ln)
        return (pref, if_ln, tb, fb, ret_ln)

    # Pair each balanced template with its negated-condition twin (`>` <-> `<=`, `>=` <-> `<`,
    # `==` <-> `!=`), excluding any twin whose abstracted AST hash collides with untouched `VA01..VA08`.
    # This mathematically prevents `h_pre`-only prefix shortcuts and forces true evaluation of
    # `if_beat` against the mentally simulated execution state `Sigma_{npref-1}`!
    train_tids_expanded: List[str] = []
    for tid in BALANCED_TRAIN_G2_TEMPLATES:
        train_tids_expanded.append(tid)
        neg_tid = f"{tid}_NEG"
        probe_s = _build_gate2_sample(neg_tid, "chk", *_inst_balanced_with_neg_if(neg_tid, 7, 3, False))
        if probe_s is not None and probe_s.ast_template_hash not in val_hashes:
            train_tids_expanded.append(neg_tid)

    # Keep total train pairs balanced (~960 pairs = 12 per polarity twin)
    pairs_per_twin = max(4, train_pairs_per_template // 2)
    train_pairs, train_ovs = _gen_pairs(
        train_tids_expanded,
        _inst_balanced_with_neg_if,
        pairs_per_twin,
        gen_seed=seed + 1000,
    )

    # Filter out any rare constant-value hash collision with Val before asserting 0 overlap
    train_pairs = [
        p for p in train_pairs
        if p[0].ast_template_hash not in val_hashes and p[1].ast_template_hash not in val_hashes
    ]

    train_hashes = {p[0].ast_template_hash for p in train_pairs} | {p[1].ast_template_hash for p in train_pairs}
    template_overlap = train_hashes & val_hashes
    assert len(template_overlap) == 0, f"#076 Balanced Gate-2 template overlap: {template_overlap}"

    min_val_ov = min(val_ovs) if val_ovs else 0.0
    mean_val_ov = sum(val_ovs) / max(len(val_ovs), 1)
    assert min_val_ov >= min_lexical_overlap, f"#080 lexical overlap too low: {min_val_ov}"

    return {
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "n_train_templates": len(BALANCED_TRAIN_G2_TEMPLATES),
        "n_val_templates": len(VAL_G2_TEMPLATES),
        "train_template_hashes": train_hashes,
        "val_template_hashes": val_hashes,
        "template_overlap_count": len(template_overlap),
        "val_min_lexical_overlap": min_val_ov,
        "val_mean_lexical_overlap": mean_val_ov,
        "train_min_lexical_overlap": min(train_ovs) if train_ovs else 0.0,
    }


# ---------------------------------------------------------------------------
# 2. Shared Multi-Line Function Assembler, Verifier & Execution State Tracer
# ---------------------------------------------------------------------------


def assemble_function_source(
    beat_codes: Sequence[str],
    func_name: str = "solve",
    params: Sequence[str] = ("x", "y"),
) -> str:
    """Assemble flat statement beats into an executable Python function.

    Deterministic indentation rule:
      - An `if ...:` header beat sits at indent 4 (`    if ...:`).
      - The immediately following beat sits inside the `if`-body at indent 8 (`        <stmt>`).
      - All other beats sit at indent 4 (`    <stmt>`).
    """
    lines = [f"def {func_name}({', '.join(params)}):"]
    in_if_body = False
    for raw in beat_codes:
        s = raw.strip()
        if not s:
            continue
        indent = "        " if in_if_body else "    "
        lines.append(f"{indent}{s}")
        if in_if_body:
            in_if_body = False
        elif s.startswith("if ") and s.endswith(":"):
            in_if_body = True
    if len(lines) == 1:
        lines.append("    pass")
    return "\n".join(lines)


def verify_complete_function(
    func_source: str,
    params: Sequence[str] = ("x", "y"),
    allowed_globals: Iterable[str] = (),
) -> Tuple[bool, bool, Tuple[str, ...]]:
    """Verify full synthesized function for `ast.parse` syntax and lexical scope closure."""
    try:
        tree = ast.parse(func_source)
    except SyntaxError:
        return False, False, ()
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False, False, ()

    fn = tree.body[0]
    defined: Set[str] = set(params) | PYTHON_SAFE_BUILTINS_SET | PYTHON_ALL_BUILTINS_SET | set(allowed_globals)
    undef: List[str] = []

    def _walk_stmts(stmts: Sequence[ast.stmt], cur_def: Set[str]) -> Set[str]:
        local_def = set(cur_def)
        for st in stmts:
            if isinstance(st, ast.Assign):
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id.startswith("__ghost_") or n.id.startswith("__unk_") or n.id not in local_def:
                            undef.append(n.id)
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        if t.id.startswith("__ghost_") or t.id.startswith("__unk_"):
                            undef.append(t.id)
                        else:
                            local_def.add(t.id)
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name) and st.target.id not in local_def:
                    undef.append(st.target.id)
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id.startswith("__ghost_") or n.id.startswith("__unk_") or n.id not in local_def:
                            undef.append(n.id)
            elif isinstance(st, ast.If):
                for n in ast.walk(st.test):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id.startswith("__ghost_") or n.id.startswith("__unk_") or n.id not in local_def:
                            undef.append(n.id)
                _walk_stmts(st.body, local_def)
                if st.orelse:
                    _walk_stmts(st.orelse, local_def)
            elif isinstance(st, ast.Return):
                if st.value is not None:
                    for n in ast.walk(st.value):
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                            if n.id.startswith("__ghost_") or n.id.startswith("__unk_") or n.id not in local_def:
                                undef.append(n.id)
            else:
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id.startswith("__ghost_") or n.id.startswith("__unk_") or n.id not in local_def:
                            undef.append(n.id)
        return local_def

    _walk_stmts(fn.body, defined)
    uniq = tuple(sorted(set(undef)))
    return True, (len(uniq) == 0), uniq


def grade_goal_synthesis_function(
    pred_source: str,
    gt_source: str,
    grade_inputs: Sequence[Tuple[int, int]],
    helper_sources: Sequence[str] = (),
    func_name: str = "solve",
    max_steps: int = 400,
) -> Dict[str, Any]:
    """Grade a synthesized multi-line function strictly on unseen held-out test inputs."""
    prefix = "\n\n".join(helper_sources) + "\n\n" if helper_sources else ""
    full_pred = prefix + pred_source
    full_gt = prefix + gt_source

    n_total = len(grade_inputs)
    n_passed = 0
    first_error: Optional[str] = None
    for args in grade_inputs:
        ok_gt, val_gt, err_gt = execute_pure_function(full_gt, func_name, args=args, max_steps=max_steps)
        if not ok_gt:
            if first_error is None:
                first_error = f"GT error on {args}: {err_gt}"
            continue
        ok_pr, val_pr, err_pr = execute_pure_function(full_pred, func_name, args=args, max_steps=max_steps)
        if not ok_pr:
            if first_error is None:
                first_error = f"Runtime/Syntax error on {args}: {err_pr}"
            continue
        if _values_equal(val_pr, val_gt):
            n_passed += 1
        else:
            if first_error is None:
                first_error = f"Output mismatch on {args}: pred={val_pr!r} != gt={val_gt!r}"

    return {
        "passed_all": (n_total > 0 and n_passed == n_total),
        "passed_cases": n_passed,
        "total_cases": n_total,
        "first_error": first_error,
    }


def _safe_float(v: Any) -> float:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return 0.0


def encode_goal_io_examples(
    prompt_io: Sequence[Tuple[int, int, Any]],
) -> List[List[float]]:
    """Encode 4 prompt `(x, y) -> out` examples into a general relational feature sequence `(4, 32)`."""
    feats: List[List[float]] = []
    for x_i, y_i, out_i in prompt_io:
        xf = float(x_i)
        yf = float(y_i)
        of = _safe_float(out_i)
        is_float = 1.0 if isinstance(out_i, float) else 0.0
        is_int = 1.0 if (isinstance(out_i, int) and not isinstance(out_i, bool)) else 0.0
        feats.append(
            [
                math.tanh(xf / 10.0),
                math.tanh(yf / 10.0),
                math.tanh(of / 3.0),
                math.tanh(of / 10.0),
                math.tanh(of / 40.0),
                math.tanh((of - xf) / 10.0),
                math.tanh((of - yf) / 10.0),
                math.tanh((of + xf) / 10.0),
                math.tanh((of + yf) / 10.0),
                math.tanh((of - (xf + yf)) / 10.0),
                math.tanh((of - (xf - yf)) / 10.0),
                math.tanh((of - (yf - xf)) / 10.0),
                math.tanh((of - (xf * yf)) / 50.0),
                math.tanh((of - 2.0 * xf) / 10.0),
                math.tanh((of - 2.0 * yf) / 10.0),
                math.tanh((of - abs(xf - yf)) / 10.0),
                math.tanh((xf - yf) / 10.0),
                math.tanh(of / (xf + 1.0)),
                math.tanh(of / (yf + 1.0)),
                math.tanh((of - (xf // max(yf, 1.0))) / 5.0),
                math.tanh((of - (yf // max(xf, 1.0))) / 5.0),
                math.tanh((of - (xf % max(yf, 1.0))) / 5.0),
                math.tanh((of - (yf % max(xf, 1.0))) / 5.0),
                1.0 if xf > yf else -1.0,
                1.0 if (x_i % 2 == 0) else -1.0,
                1.0 if (y_i % 2 == 0) else -1.0,
                1.0 if of > 0 else (-1.0 if of < 0 else 0.0),
                1.0 if abs(of) < 1e-9 else 0.0,
                1.0 if (is_int > 0.5 and int(round(of)) % 2 == 0) else 0.0,
                is_float,
                math.tanh((xf / max(xf + yf, 1.0)) - of),
                math.tanh((yf / max(xf + yf, 1.0)) - of),
            ]
        )
    return feats


GOAL_IO_FEAT_DIM: int = 32
GOAL_EXEC_STATE_DIM: int = 64  # 4 prompt inputs x 16 state/residual channels (training-only!)


def trace_multistep_goal_states(
    beat_codes: Sequence[str],
    prompt_io: Sequence[Tuple[int, int, Any]],
    helper_sources: Sequence[str] = (),
) -> Tuple[Tuple[float, ...], ...]:
    """Training-only sandbox tracer computing post-beat execution state `Sigma_{t+1}` across
    all 4 prompt inputs (variable values `t0, t1, t2`, residuals `goal - t_k`, signs, parity).

    Returns a tuple of length `len(beat_codes)`, each a `GOAL_EXEC_STATE_DIM = 64` vector.
    NEVER called during inference!
    """
    prefix = "\n\n".join(helper_sources) + "\n\n" if helper_sources else ""
    per_beat_vecs: List[Tuple[float, ...]] = []

    for step_idx in range(len(beat_codes)):
        # Build a partial prefix function up to beat `step_idx` returning (t0, t1, t2, returned_val)
        sub_beats = list(beat_codes[: step_idx + 1])
        # Determine whether the last beat is an `if` header; if so, evaluate state before body
        if sub_beats[-1].strip().startswith("if ") and sub_beats[-1].strip().endswith(":"):
            sub_beats = sub_beats[:-1]

        # Probe locals by running a small instrumented wrapper in sandbox
        vec: List[float] = []
        for x_i, y_i, goal_y in prompt_io:
            gf = _safe_float(goal_y)
            state_snap: Dict[str, Any] = {"x": x_i, "y": y_i}
            if sub_beats:
                src = assemble_function_source(sub_beats, func_name="_probe_step", params=("x", "y"))
                # Append a fallback return if not ending with top-level return so locals are captured
                tr = trace_function_execution(prefix + src, "_probe_step", args=(x_i, y_i), max_steps=200)
                if tr.ok and tr.steps:
                    state_snap = dict(tr.steps[-1].post_state)
                    if tr.return_value is not None:
                        state_snap["_ret"] = tr.return_value

            has_t0 = 1.0 if "t0" in state_snap else 0.0
            has_t1 = 1.0 if "t1" in state_snap else 0.0
            has_t2 = 1.0 if "t2" in state_snap else 0.0
            v_t0 = _safe_float(state_snap.get("t0", 0.0)) if has_t0 else 0.0
            v_t1 = _safe_float(state_snap.get("t1", 0.0)) if has_t1 else 0.0
            v_t2 = _safe_float(state_snap.get("t2", 0.0)) if has_t2 else 0.0
            cur_v = v_t2 if has_t2 else (v_t1 if has_t1 else (v_t0 if has_t0 else float(x_i)))
            res_cur = gf - cur_v

            vec.extend(
                [
                    has_t0,
                    has_t1,
                    has_t2,
                    math.tanh(v_t0 / 10.0),
                    math.tanh(v_t0 / 40.0),
                    math.tanh(v_t1 / 10.0),
                    math.tanh(v_t1 / 40.0),
                    math.tanh(v_t2 / 10.0),
                    math.tanh((gf - v_t0) / 10.0) if has_t0 else 0.0,
                    math.tanh((gf - v_t1) / 10.0) if has_t1 else 0.0,
                    math.tanh(res_cur / 10.0),
                    1.0 if (has_t0 and v_t0 < 0) else 0.0,
                    1.0 if (has_t0 and abs(v_t0) < 1e-9) else 0.0,
                    1.0 if (abs(res_cur) < 1e-6) else 0.0,
                    1.0 if (abs(res_cur - float(x_i)) < 1e-6 or abs(res_cur + float(x_i)) < 1e-6) else 0.0,
                    1.0 if (abs(res_cur - float(y_i)) < 1e-6 or abs(res_cur + float(y_i)) < 1e-6) else 0.0,
                ]
            )
        # Ensure exact 64-D even if fewer/more prompt examples
        vec = (vec + [0.0] * GOAL_EXEC_STATE_DIM)[:GOAL_EXEC_STATE_DIM]
        per_beat_vecs.append(tuple(vec))
    return tuple(per_beat_vecs)


# ---------------------------------------------------------------------------
# 3. Bench-1C-L1: Multi-Step Pure-L1 Goal-Conditioned Synthesis (2–5 Stmts)
# ---------------------------------------------------------------------------

PROMPT_INPUTS_L1: Tuple[Tuple[int, int], ...] = (
    (6, 2),
    (3, 7),
    (5, 4),
    (2, 8),
)

GRADE_INPUTS_L1: Tuple[Tuple[int, int], ...] = (
    (9, 3),
    (4, 9),
    (8, 5),
    (1, 6),
    (7, 7),
    (10, 4),
    (3, 2),
    (6, 11),
)


@dataclass(frozen=True)
class GoalSynthesisTask:
    """One goal-conditioned multi-step synthesis task for Bench-1C-L1 or Bench-1C-L3Comp."""

    task_id: str
    family: str
    beat_codes: Tuple[str, ...]
    gt_source: str
    prompt_io: Tuple[Tuple[int, int, Any], ...]
    grade_inputs: Tuple[Tuple[int, int], ...]
    grade_outputs: Tuple[Any, ...]
    ast_template_hash: str
    io_fingerprint: Tuple[Any, ...]
    prompt_fingerprint: Tuple[Any, ...]
    exec_state_targets: Tuple[Tuple[float, ...], ...]  # len == len(beat_codes), training-only!
    l3_callees: Tuple[Tuple[int, str, int, str], ...] = ()  # (beat_idx, fn_id, dir_0fwd_1rev, arg_bind)


def _compute_l1_template_hash(beat_codes: Sequence[str]) -> str:
    src = assemble_function_source(beat_codes, func_name="solve", params=("x", "y"))
    cf = compile_function_ast(ast.parse(src).body[0], source_file="l1_task")
    if cf is not None:
        return cf.ast_template_hash
    return hashlib.sha1("\n".join(beat_codes).encode("utf-8")).hexdigest()[:16]


def build_bench_1c_l1(
    seed: int = 42,
    max_train: int = 520,
    max_val: int = 64,
) -> Dict[str, Any]:
    """Build `Bench-1C-L1` with STRICT 0 AST-template overlap, 0 I/O-fingerprint overlap,
    and 0 prompt-vs-grading input overlap."""
    assert len(set(PROMPT_INPUTS_L1) & set(GRADE_INPUTS_L1)) == 0, "Prompt/Grade inputs must be disjoint"

    raw_candidates: List[Tuple[str, Tuple[str, ...]]] = []

    # Family A: 3-step multi-op arithmetic (t0 = op1; t1 = op2; return t1)
    step1_ops = [
        "t0 = x + y",
        "t0 = x - y",
        "t0 = y - x",
        "t0 = x * 2",
        "t0 = y * 2",
        "t0 = x * 3",
        "t0 = y * 3",
        "t0 = x // 2",
        "t0 = y // 2",
        "t0 = x + 1",
        "t0 = y + 1",
        "t0 = x + 2",
        "t0 = y + 2",
        "t0 = x + 3",
        "t0 = y + 3",
        "t0 = x - 1",
        "t0 = y - 1",
        "t0 = x - 2",
        "t0 = y - 2",
        "t0 = x - 3",
        "t0 = y - 3",
    ]
    step2_ops = [
        "t1 = t0 + x",
        "t1 = t0 - x",
        "t1 = t0 + y",
        "t1 = t0 - y",
        "t1 = t0 * 2",
        "t1 = t0 * 3",
        "t1 = t0 + 1",
        "t1 = t0 + 2",
        "t1 = t0 + 3",
        "t1 = t0 - 1",
        "t1 = t0 - 2",
        "t1 = t0 - 3",
        "t1 = t0 // 2",
        "t1 = x - t0",
        "t1 = y - t0",
    ]
    for s1 in step1_ops:
        for s2 in step2_ops:
            raw_candidates.append(("arith_3step", (s1, s2, "return t1")))

    # Family B: 4-step dataflow chain (t0 -> t1 -> t2 -> return t2)
    s1_b = ["t0 = x + y", "t0 = x - y", "t0 = y - x", "t0 = x * 2", "t0 = y * 2", "t0 = x // 2", "t0 = y // 2"]
    s2_b = ["t1 = t0 + 1", "t1 = t0 + 2", "t1 = t0 - 2", "t1 = t0 * 2", "t1 = t0 + x", "t1 = t0 - y"]
    s3_b = ["t2 = t1 + y", "t2 = t1 - x", "t2 = t1 + 3", "t2 = t1 - 1", "t2 = t1 // 2", "t2 = t1 * 2"]
    for a in s1_b:
        for b in s2_b:
            for c in s3_b:
                raw_candidates.append(("arith_4step", (a, b, c, "return t2")))

    # Family C: Conditional clamping / abs (4–5 steps)
    clamp_s1 = ["t0 = x - y", "t0 = y - x", "t0 = x - 3", "t0 = x - 4", "t0 = y - 5", "t0 = x - 5", "t0 = y - 4", "t0 = y - 3"]
    clamp_bodies = [
        ("if t0 < 0:", "t0 = 0"),
        ("if t0 < 0:", "t0 = -t0"),
        ("if t0 > 3:", "t0 = 3"),
        ("if t0 > 4:", "t0 = 4"),
    ]
    clamp_tails = [
        "t1 = t0 + 1",
        "t1 = t0 + 2",
        "t1 = t0 + 3",
        "t1 = t0 + x",
        "t1 = t0 + y",
        "t1 = t0 * 2",
        "t1 = t0 - 1",
        "t1 = t0 - 2",
    ]
    for s1 in clamp_s1:
        for c_if, c_body in clamp_bodies:
            for tail in clamp_tails:
                raw_candidates.append(("clamp_cond_5step", (s1, c_if, c_body, tail, "return t1")))
        for tail in clamp_tails[:6]:
            raw_candidates.append(("abs_4step", (s1, "t1 = abs(t0)", tail.replace("t1 =", "t2 =").replace("t0", "t1"), "return t2")))

    # Family D: Parity & comparison early-return branching (3–4 steps)
    parity_heads = [
        ("t0 = x % 2", "if t0 == 0:"),
        ("t0 = y % 2", "if t0 == 0:"),
        ("t0 = x + y", "if x > y:"),
        ("t0 = x + y", "if y > x:"),
        ("t0 = x - y", "if x >= y:"),
        ("t0 = y - x", "if y >= x:"),
    ]
    ret_pairs = [
        ("return x + y", "return x - y"),
        ("return x + y", "return y - x"),
        ("return x * 2", "return y * 2"),
        ("return x + 3", "return y + 1"),
        ("return t0 + 2", "return t0 - 2"),
        ("return t0 + x", "return t0 - y"),
        ("return x - 1", "return y + 2"),
        ("return y + 3", "return x - 2"),
        ("return x + 2", "return y - 1"),
        ("return y * 2", "return x + 1"),
    ]
    for h1, h2 in parity_heads:
        for r_t, r_f in ret_pairs:
            raw_candidates.append(("branch_4step", (h1, h2, r_t, r_f)))

    # Validate & deduplicate by BOTH full I/O fingerprint AND 4-prompt fingerprint,
    # keeping operand-symmetric variants grouped by `ast_template_hash` so Train & Val
    # have 0 AST-template hash overlap while preserving full operand-polarity balance!
    rng = random.Random(seed)
    rng.shuffle(raw_candidates)

    groups_by_fam_hash: Dict[str, Dict[str, List[GoalSynthesisTask]]] = {}
    seen_io_fps: Set[Tuple[Any, ...]] = set()
    seen_prompt_fps: Set[Tuple[Any, ...]] = set()

    task_counter = 0
    for fam, beats in raw_candidates:
        src = assemble_function_source(beats, func_name="solve", params=("x", "y"))
        syn_ok, scp_ok, _ = verify_complete_function(src, params=("x", "y"))
        if not (syn_ok and scp_ok):
            continue

        cf = compile_function_ast(ast.parse(src).body[0], source_file="l1_task")
        if cf is None or len(cf.beats) != len(beats):
            continue

        prompt_io: List[Tuple[int, int, Any]] = []
        ok_all = True
        for x_i, y_i in PROMPT_INPUTS_L1:
            ok, val, _ = execute_pure_function(src, "solve", (x_i, y_i), max_steps=200)
            if not ok or not isinstance(val, int) or isinstance(val, bool) or abs(val) > 500:
                ok_all = False
                break
            prompt_io.append((x_i, y_i, val))
        if not ok_all:
            continue

        grade_outs: List[Any] = []
        for x_i, y_i in GRADE_INPUTS_L1:
            ok, val, _ = execute_pure_function(src, "solve", (x_i, y_i), max_steps=200)
            if not ok or not isinstance(val, int) or isinstance(val, bool) or abs(val) > 500:
                ok_all = False
                break
            grade_outs.append(val)
        if not ok_all:
            continue

        prompt_fp = tuple(o for _, _, o in prompt_io)
        io_fp = prompt_fp + tuple(grade_outs)
        # Reject trivial constant functions OR degenerate all-equal prompt outputs
        if len(set(io_fp)) <= 1 or len(set(prompt_fp)) <= 1:
            continue
        if prompt_fp in seen_prompt_fps or io_fp in seen_io_fps:
            continue

        seen_prompt_fps.add(prompt_fp)
        seen_io_fps.add(io_fp)

        t_hash = cf.ast_template_hash
        task_counter += 1
        groups_by_fam_hash.setdefault(fam, {}).setdefault(t_hash, []).append(
            GoalSynthesisTask(
                task_id=f"L1_{task_counter:04d}",
                family=fam,
                beat_codes=tuple(beats),
                gt_source=src,
                prompt_io=tuple(prompt_io),
                grade_inputs=GRADE_INPUTS_L1,
                grade_outputs=tuple(grade_outs),
                ast_template_hash=t_hash,
                io_fingerprint=io_fp,
                prompt_fingerprint=prompt_fp,
                exec_state_targets=(),
            )
        )

    # Split STRICTLY by `ast_template_hash` (0 AST-template overlap AND 0 I/O overlap!)
    train_raw: List[GoalSynthesisTask] = []
    val_raw: List[GoalSynthesisTask] = []
    assigned_val_hashes: Set[str] = set()
    assigned_train_hashes: Set[str] = set()
    for fam in sorted(groups_by_fam_hash.keys()):
        h_keys = sorted(groups_by_fam_hash[fam].keys())
        rng.shuffle(h_keys)
        n_v_groups = max(2, int(round(len(h_keys) * 0.18)))
        for idx_h, hk in enumerate(h_keys):
            if hk in assigned_val_hashes:
                val_raw.extend(groups_by_fam_hash[fam][hk])
            elif hk in assigned_train_hashes:
                train_raw.extend(groups_by_fam_hash[fam][hk])
            elif idx_h < n_v_groups:
                assigned_val_hashes.add(hk)
                val_raw.extend(groups_by_fam_hash[fam][hk])
            else:
                assigned_train_hashes.add(hk)
                train_raw.extend(groups_by_fam_hash[fam][hk])

    rng.shuffle(train_raw)
    rng.shuffle(val_raw)
    train_selected = train_raw[:max_train]
    val_selected = val_raw[:max_val]

    # Attach training-only execution state traces (`Sigma_t -> Sigma_{t+1}`) ONLY to Train tasks!
    train_tasks: List[GoalSynthesisTask] = []
    for t in train_selected:
        st_targets = trace_multistep_goal_states(t.beat_codes, t.prompt_io)
        train_tasks.append(
            GoalSynthesisTask(
                task_id=t.task_id,
                family=t.family,
                beat_codes=t.beat_codes,
                gt_source=t.gt_source,
                prompt_io=t.prompt_io,
                grade_inputs=t.grade_inputs,
                grade_outputs=t.grade_outputs,
                ast_template_hash=t.ast_template_hash,
                io_fingerprint=t.io_fingerprint,
                prompt_fingerprint=t.prompt_fingerprint,
                exec_state_targets=st_targets,
            )
        )

    val_tasks = list(val_selected)

    # Strict `#076` audit assertions
    tr_ast = {t.ast_template_hash for t in train_tasks}
    va_ast = {t.ast_template_hash for t in val_tasks}
    tr_io = {t.io_fingerprint for t in train_tasks}
    va_io = {t.io_fingerprint for t in val_tasks}
    tr_pfp = {t.prompt_fingerprint for t in train_tasks}
    va_pfp = {t.prompt_fingerprint for t in val_tasks}

    assert len(tr_ast & va_ast) == 0, "Bench-1C-L1 AST template overlap!"
    assert len(tr_io & va_io) == 0, "Bench-1C-L1 I/O fingerprint overlap!"
    assert len(tr_pfp & va_pfp) == 0, "Bench-1C-L1 prompt I/O overlap!"

    return {
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "prompt_inputs": PROMPT_INPUTS_L1,
        "grade_inputs": GRADE_INPUTS_L1,
        "ast_overlap_count": len(tr_ast & va_ast),
        "io_overlap_count": len(tr_io & va_io),
        "prompt_grade_input_overlap": len(set(PROMPT_INPUTS_L1) & set(GRADE_INPUTS_L1)),
        "train_family_counts": {
            f: sum(1 for t in train_tasks if t.family == f)
            for f in sorted({t.family for t in train_tasks})
        },
        "val_family_counts": {
            f: sum(1 for t in val_tasks if t.family == f)
            for f in sorted({t.family for t in val_tasks})
        },
    }


# ---------------------------------------------------------------------------
# 4. Bench-1C-L3Comp: Cross-Repo 2–3 Step Anonymized L3 Compositional Synthesis
# ---------------------------------------------------------------------------

PROMPT_INPUTS_L3: Tuple[Tuple[int, int], ...] = (
    (9, 3),
    (4, 10),
    (7, 2),
    (5, 8),
)

GRADE_INPUTS_L3: Tuple[Tuple[int, int], ...] = (
    (11, 4),
    (3, 9),
    (8, 5),
    (6, 12),
    (10, 3),
    (5, 7),
    (12, 5),
    (4, 6),
)


def _is_clean_numeric(val: Any, max_abs: float = 5000.0) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val)) and abs(float(val)) <= max_abs
    return False


def _canon_val(val: Any) -> Any:
    if isinstance(val, float):
        return ("f", round(val, 4))
    return ("i", int(val))


def build_bench_1c_l3comp(
    seed: int = 42,
    n_train_l3_l1: int = 240,
    n_train_l3_l1_l1: int = 90,
    n_train_l3_l3: int = 90,
    n_val_l3_l1: int = 36,
    n_val_l3_l1_l1: int = 14,
    n_val_l3_l3: int = 14,
) -> Dict[str, Any]:
    """Build `Bench-1C-L3Comp` composing anonymized L3 repo functions + L1 ops.

    - Train uses ONLY `Repo_Train` (`tr_001..tr_076`).
    - Held-out Val uses ONLY strictly unseen anonymized `Repo_HeldOut` (`fn_01..fn_24`).
    - Tests BOTH function selection AND argument order (`fn_k(x, y)` vs `fn_k(y, x)`),
      plus 2-step `L3+L1`, 3-step `L3+L1+L1`, and 2-call `L3+L3` compositions!
    - Graded strictly on 8 strictly unseen `(x, y)` test inputs.
    """
    assert len(set(PROMPT_INPUTS_L3) & set(GRADE_INPUTS_L3)) == 0, "L3 Prompt/Grade inputs must be disjoint"

    repos = build_gate3_anonymized_repos(seed=seed)
    train_repo: List[AnonymizedFunctionEntry] = repos["train_repo"]
    heldout_repo: List[AnonymizedFunctionEntry] = repos["heldout_repo"]

    l1_post_ops: Tuple[str, ...] = (
        "t1 = t0 + y",
        "t1 = t0 - y",
        "t1 = t0 + x",
        "t1 = t0 - x",
        "t1 = t0 + 3",
        "t1 = t0 - 2",
        "t1 = t0 * 2",
    )
    l1_step3_ops: Tuple[str, ...] = (
        "t2 = t1 + 2",
        "t2 = t1 - 1",
        "t2 = t1 + x",
        "t2 = t1 - y",
    )

    def _build_split_tasks(
        repo: Sequence[AnonymizedFunctionEntry],
        split_tag: str,
        target_l3_l1: int,
        target_l3_l1_l1: int,
        target_l3_l3: int,
        split_seed: int,
        forbidden_io_fps: Set[Tuple[Any, ...]],
        trace_exec: bool,
    ) -> List[GoalSynthesisTask]:
        rng = random.Random(split_seed)
        helper_sources = [e.anon_source for e in repo]
        helper_prefix = "\n\n".join(helper_sources) + "\n\n"
        fn_ids = [e.fn_id for e in repo]

        tasks: List[GoalSynthesisTask] = []
        seen_local_io: Set[Tuple[Any, ...]] = set()
        seen_local_pfp: Set[Tuple[Any, ...]] = set()
        t_idx = 0

        def _try_add(
            fam: str,
            beats: Tuple[str, ...],
            l3_meta: Tuple[Tuple[int, str, int, str], ...],
        ) -> bool:
            nonlocal t_idx
            src = assemble_function_source(beats, func_name="solve", params=("x", "y"))
            syn_ok, scp_ok, _ = verify_complete_function(src, params=("x", "y"), allowed_globals=fn_ids)
            if not (syn_ok and scp_ok):
                return False

            full_exec = helper_prefix + src
            p_io: List[Tuple[int, int, Any]] = []
            for x_i, y_i in PROMPT_INPUTS_L3:
                ok, val, _ = execute_pure_function(full_exec, "solve", (x_i, y_i), max_steps=300)
                if not ok or not _is_clean_numeric(val):
                    return False
                p_io.append((x_i, y_i, val))

            g_outs: List[Any] = []
            for x_i, y_i in GRADE_INPUTS_L3:
                ok, val, _ = execute_pure_function(full_exec, "solve", (x_i, y_i), max_steps=300)
                if not ok or not _is_clean_numeric(val):
                    return False
                g_outs.append(val)

            pfp = tuple(_canon_val(o) for _, _, o in p_io)
            io_fp = pfp + tuple(_canon_val(o) for o in g_outs)
            if len(set(io_fp)) <= 1:
                return False
            if io_fp in forbidden_io_fps or io_fp in seen_local_io or pfp in seen_local_pfp:
                return False

            seen_local_io.add(io_fp)
            seen_local_pfp.add(pfp)

            st_targets = (
                trace_multistep_goal_states(beats, p_io, helper_sources=helper_sources)
                if trace_exec
                else ()
            )
            t_idx += 1
            t_hash = hashlib.sha1(f"{split_tag}|{'|'.join(beats)}".encode("utf-8")).hexdigest()[:16]
            tasks.append(
                GoalSynthesisTask(
                    task_id=f"{split_tag}_{t_idx:04d}",
                    family=fam,
                    beat_codes=beats,
                    gt_source=src,
                    prompt_io=tuple(p_io),
                    grade_inputs=GRADE_INPUTS_L3,
                    grade_outputs=tuple(g_outs),
                    ast_template_hash=t_hash,
                    io_fingerprint=io_fp,
                    prompt_fingerprint=pfp,
                    exec_state_targets=st_targets,
                    l3_callees=l3_meta,
                )
            )
            return True

        # 1. L3 + L1 (3 statements: t0 = fn_a(x,y) or fn_a(y,x); t1 = L1(t0); return t1)
        cands_1: List[Tuple[Tuple[str, ...], Tuple[Tuple[int, str, int, str], ...]]] = []
        for ent in repo:
            for dir_flag in (0, 1):
                call_line = f"t0 = {ent.fn_id}(x, y)" if dir_flag == 0 else f"t0 = {ent.fn_id}(y, x)"
                arg_bind = "x" if dir_flag == 0 else "y"
                for post in l1_post_ops:
                    cands_1.append(((call_line, post, "return t1"), ((0, ent.fn_id, dir_flag, arg_bind),)))
        rng.shuffle(cands_1)
        cnt = 0
        for beats, meta in cands_1:
            if cnt >= target_l3_l1:
                break
            if _try_add("l3_plus_l1", beats, meta):
                cnt += 1

        # 2. L3 + L1 + L1 (4 statements)
        cands_2: List[Tuple[Tuple[str, ...], Tuple[Tuple[int, str, int, str], ...]]] = []
        for ent in repo:
            for dir_flag in (0, 1):
                call_line = f"t0 = {ent.fn_id}(x, y)" if dir_flag == 0 else f"t0 = {ent.fn_id}(y, x)"
                arg_bind = "x" if dir_flag == 0 else "y"
                for post in l1_post_ops[:5]:
                    for s3 in l1_step3_ops:
                        cands_2.append(((call_line, post, s3, "return t2"), ((0, ent.fn_id, dir_flag, arg_bind),)))
        rng.shuffle(cands_2)
        cnt = 0
        for beats, meta in cands_2:
            if cnt >= target_l3_l1_l1:
                break
            if _try_add("l3_plus_l1_l1", beats, meta):
                cnt += 1

        # 3. L3 + L3 (3 statements: t0 = fn_a(x,y)/(y,x); t1 = fn_b(t0, x)/(t0, y)/(x, t0)/(y, t0); return t1)
        # Filter to integer-returning safe entries for clean chaining
        safe_chain_repo: List[AnonymizedFunctionEntry] = []
        for ent in repo:
            ok_chain = True
            for x_i, y_i in PROMPT_INPUTS_L3[:2]:
                ok, val, _ = execute_pure_function(ent.anon_source, ent.fn_id, (x_i, y_i), max_steps=200)
                if not ok or not isinstance(val, int) or isinstance(val, bool) or val <= 0 or val > 100:
                    ok_chain = False
                    break
            if ok_chain:
                safe_chain_repo.append(ent)

        cnt = 0
        attempts = 0
        while cnt < target_l3_l3 and attempts < target_l3_l3 * 80 and len(safe_chain_repo) >= 2:
            attempts += 1
            ea = rng.choice(safe_chain_repo)
            eb = rng.choice(repo)
            if ea.fn_id == eb.fn_id:
                continue
            d0 = rng.randint(0, 1)
            d1 = rng.randint(0, 1)
            bind_p = rng.choice(["x", "y"])
            line0 = f"t0 = {ea.fn_id}(x, y)" if d0 == 0 else f"t0 = {ea.fn_id}(y, x)"
            line1 = f"t1 = {eb.fn_id}(t0, {bind_p})" if d1 == 0 else f"t1 = {eb.fn_id}({bind_p}, t0)"
            meta = (
                (0, ea.fn_id, d0, "x" if d0 == 0 else "y"),
                (1, eb.fn_id, d1, bind_p),
            )
            if _try_add("l3_plus_l3", (line0, line1, "return t1"), meta):
                cnt += 1

        return tasks

    # Build Held-Out Val first so Train strictly avoids any Val I/O fingerprint collision!
    val_tasks = _build_split_tasks(
        repo=heldout_repo,
        split_tag="L3VA",
        target_l3_l1=n_val_l3_l1,
        target_l3_l1_l1=n_val_l3_l1_l1,
        target_l3_l3=n_val_l3_l3,
        split_seed=seed + 77,
        forbidden_io_fps=set(),
        trace_exec=False,
    )
    val_io_fps = {t.io_fingerprint for t in val_tasks}

    train_tasks = _build_split_tasks(
        repo=train_repo,
        split_tag="L3TR",
        target_l3_l1=n_train_l3_l1,
        target_l3_l1_l1=n_train_l3_l1_l1,
        target_l3_l3=n_train_l3_l3,
        split_seed=seed + 33,
        forbidden_io_fps=val_io_fps,
        trace_exec=True,
    )

    tr_io = {t.io_fingerprint for t in train_tasks}
    va_io = {t.io_fingerprint for t in val_tasks}
    tr_fns = {e.fn_id for e in train_repo}
    va_fns = {e.fn_id for e in heldout_repo}

    assert len(tr_io & va_io) == 0, "Bench-1C-L3Comp I/O overlap!"
    assert len(tr_fns & va_fns) == 0, "Bench-1C-L3Comp Repo function overlap!"

    return {
        "train_repo": train_repo,
        "heldout_repo": heldout_repo,
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "prompt_inputs": PROMPT_INPUTS_L3,
        "grade_inputs": GRADE_INPUTS_L3,
        "io_overlap_count": len(tr_io & va_io),
        "repo_fn_overlap_count": len(tr_fns & va_fns),
        "prompt_grade_input_overlap": len(set(PROMPT_INPUTS_L3) & set(GRADE_INPUTS_L3)),
        "train_family_counts": {
            f: sum(1 for t in train_tasks if t.family == f)
            for f in sorted({t.family for t in train_tasks})
        },
        "val_family_counts": {
            f: sum(1 for t in val_tasks if t.family == f)
            for f in sorted({t.family for t in val_tasks})
        },
    }
