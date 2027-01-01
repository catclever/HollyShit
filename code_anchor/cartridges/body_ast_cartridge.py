"""L1 Core Code & L3 Repo Private-Function Body-AST Cartridge Composer (Gate 3).

Implements:
- `build_gate3_anonymized_repos`: Builds strictly disjoint `Repo_Train` (~76 pure 2-arg
  functions) and `Repo_HeldOut` (`M=24` strictly unseen pure 2-arg functions mixing 7 real
  local Python `stdlib` pure helpers + 17 unseen compositional functions), ALL AST-anonymized
  to `fn_01..fn_24`, parameters `v0, v1`, locals `v2, ...`, 0 docstrings/comments/annotations,
  with automated `#076` AST & I/O disjointness auditing.
- Purely static Body-AST feature extractor (`extract_static_ast_body_features`) supporting
  exact zero-parameter argument-order swapping (`swap_params=True` for `fn_k(b, a)`).
- Three controlled Gate-3 Cartridge Arms (strictly one-way importing `GatedDeltaNetStreamV6`,
  `MPSafeLayerNorm`, `_fp32_guard` from `model/phase5_v6_reasoning_deltanet.py`):
    * `Arm 3A` (`NameOnlyCartridgeEncoder`, `#123` baseline): encodes only anonymized name `fn_k`
    * `Arm 3B` (`BodyASTCartridgeEncoder`): 0-gradient-step hot-mount from static `[param sig +
      4-slot body AST frames + return dataflow]`
    * `Arm 3C` (`CartridgeRowFineTuner`): frozen Right Brain + 5-shot cartridge row fine-tuning
"""

from __future__ import annotations

import ast
import math
import os
import random
import sysconfig
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.l0_ast.python_ast_compiler import (
    OP_TO_ID,
    OP_VOCAB,
    anonymize_function_ast,
    audit_anonymization,
    compile_function_ast,
)
from code_anchor.protocol import CartridgeLayer, UniversalAnchorSpec
from code_anchor.trace_sandbox.exec_tracer import execute_pure_function
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    MPSafeLayerNorm,
    _fp32_guard,
)

# ---------------------------------------------------------------------------
# 1. Data Structures & Suite-G3 Anonymized Repository Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnonymizedFunctionEntry:
    """Single AST-anonymized pure 2-arg function in `Repo_Train` or `Repo_HeldOut`."""

    fn_id: str
    orig_name: str
    source_origin: str  # "stdlib:<mod>" or "compositional"
    anon_source: str
    ast_template_hash: str
    is_asymmetric: bool
    audit_passed: bool
    io_fingerprint: Tuple[Any, ...]
    cartridge_layer: CartridgeLayer = CartridgeLayer.L3_REPO_SYMBOL


_PROBE_GRID: Tuple[Tuple[int, int], ...] = (
    (11, 4),
    (4, 11),
    (9, 3),
    (3, 9),
    (7, 2),
    (2, 7),
    (10, 5),
    (5, 10),
    (8, 3),
    (3, 8),
)


def _load_stdlib_func_source(module_filename: str, func_name: str) -> Optional[ast.FunctionDef]:
    stdlib_dir = sysconfig.get_paths()["stdlib"]
    fpath = os.path.join(stdlib_dir, module_filename)
    if not os.path.isfile(fpath):
        return None
    try:
        with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
            tree = ast.parse(fh.read())
    except Exception:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    return None


def _compute_io_fingerprint(anon_src: str, fn_name: str) -> Optional[Tuple[Any, ...]]:
    outs: List[Any] = []
    for a, b in _PROBE_GRID:
        ok, val, _ = execute_pure_function(anon_src, fn_name, (a, b), max_steps=300)
        if not ok:
            return None
        if isinstance(val, bool):
            outs.append(("bool", val))
        elif isinstance(val, float):
            outs.append(("float", round(val, 4)))
        elif isinstance(val, int):
            outs.append(("int", val))
        else:
            outs.append(("other", repr(val)))
    return tuple(outs)


def _is_asymmetric_fingerprint(fp: Tuple[Any, ...]) -> bool:
    # _PROBE_GRID is arranged in swapped pairs: (0,1), (2,3), (4,5), (6,7), (8,9)
    for i in range(0, len(fp), 2):
        if fp[i] != fp[i + 1]:
            return True
    return False


# Real stdlib functions strictly split between Train and Held-Out (no functional duplicates!)
_STDLIB_TRAIN_SPECS: Tuple[Tuple[str, str], ...] = (
    ("operator.py", "add"),
    ("operator.py", "mul"),
    ("operator.py", "gt"),
    ("operator.py", "lt"),
    ("operator.py", "ge"),
    ("operator.py", "le"),
    ("operator.py", "truediv"),
    ("operator.py", "xor"),
    ("operator.py", "and_"),
    ("operator.py", "or_"),
    ("operator.py", "eq"),
    ("operator.py", "ne"),
)

_STDLIB_HELDOUT_SPECS: Tuple[Tuple[str, str], ...] = (
    ("_pydatetime.py", "_divide_and_round"),
    ("_pydecimal.py", "_rshift_nearest"),
    ("calendar.py", "leapdays"),
    ("difflib.py", "_calculate_ratio"),
    ("operator.py", "sub"),
    ("operator.py", "floordiv"),
    ("operator.py", "mod"),
)

# Diverse compositional pure 2-arg functions for Repo_Train (strictly disjoint from Held-Out)
_TRAIN_COMPOSITIONAL_SOURCES: Tuple[Tuple[str, str], ...] = (
    ("weighted_diff_2_1", "def weighted_diff_2_1(x, y):\n    t = 2 * x\n    return t - y"),
    ("weighted_diff_1_2", "def weighted_diff_1_2(x, y):\n    t = 2 * y\n    return x - t"),
    ("weighted_diff_3_1", "def weighted_diff_3_1(x, y):\n    t = 3 * x\n    return t - y"),
    ("weighted_diff_1_3", "def weighted_diff_1_3(x, y):\n    t = 3 * y\n    return x - t"),
    ("weighted_sum_2_1", "def weighted_sum_2_1(x, y):\n    t = 2 * x\n    return t + y"),
    ("weighted_sum_1_2", "def weighted_sum_1_2(x, y):\n    t = 2 * y\n    return x + t"),
    ("weighted_sum_3_1", "def weighted_sum_3_1(x, y):\n    t = 3 * x\n    return t + y"),
    ("weighted_sum_1_3", "def weighted_sum_1_3(x, y):\n    t = 3 * y\n    return x + t"),
    ("weighted_sum_3_2", "def weighted_sum_3_2(x, y):\n    a = 3 * x\n    b = 2 * y\n    return a + b"),
    ("weighted_diff_3_2", "def weighted_diff_3_2(x, y):\n    a = 3 * x\n    b = 2 * y\n    return a - b"),
    ("weighted_diff_2_3", "def weighted_diff_2_3(x, y):\n    a = 2 * x\n    b = 3 * y\n    return a - b"),
    ("sum_plus_3", "def sum_plus_3(x, y):\n    s = x + y\n    return s + 3"),
    ("diff_plus_4", "def diff_plus_4(x, y):\n    d = x - y\n    return d + 4"),
    ("diff_minus_4", "def diff_minus_4(x, y):\n    d = x - y\n    return d - 4"),
    ("rev_diff", "def rev_diff(x, y):\n    return y - x"),
    ("rev_diff_plus_2", "def rev_diff_plus_2(x, y):\n    d = y - x\n    return d + 2"),
    ("prod_plus_x", "def prod_plus_x(x, y):\n    p = x * y\n    return p + x"),
    ("prod_plus_y", "def prod_plus_y(x, y):\n    p = x * y\n    return p + y"),
    ("prod_minus_x", "def prod_minus_x(x, y):\n    p = x * y\n    return p - x"),
    ("prod_minus_y", "def prod_minus_y(x, y):\n    p = x * y\n    return p - y"),
    ("sq_x_minus_y", "def sq_x_minus_y(x, y):\n    s = x * x\n    return s - y"),
    ("sq_x_plus_y", "def sq_x_plus_y(x, y):\n    s = x * x\n    return s + y"),
    ("sq_y_minus_x", "def sq_y_minus_x(x, y):\n    s = y * y\n    return s - x"),
    ("sq_diff", "def sq_diff(x, y):\n    a = x * x\n    b = y * y\n    return a - b"),
    ("sq_of_diff", "def sq_of_diff(x, y):\n    d = x - y\n    return d * d"),
    ("abs_diff", "def abs_diff(x, y):\n    d = x - y\n    return abs(d)"),
    ("abs_weighted_diff", "def abs_weighted_diff(x, y):\n    t = 2 * x - y\n    return abs(t)"),
    ("max_xy", "def max_xy(x, y):\n    return max(x, y)"),
    ("min_xy", "def min_xy(x, y):\n    return min(x, y)"),
    ("max_shifted_x", "def max_shifted_x(x, y):\n    a = x + 3\n    return max(a, y)"),
    ("min_shifted_y", "def min_shifted_y(x, y):\n    b = y + 3\n    return min(x, b)"),
    ("clamp_diff_zero", "def clamp_diff_zero(x, y):\n    d = x - y\n    return max(d, 0)"),
    ("clamp_rev_zero", "def clamp_rev_zero(x, y):\n    d = y - x\n    return max(d, 0)"),
    ("floor_avg", "def floor_avg(x, y):\n    s = x + y\n    return s // 2"),
    ("floor_weighted_avg", "def floor_weighted_avg(x, y):\n    s = 2 * x + y\n    return s // 3"),
    ("half_x_plus_y", "def half_x_plus_y(x, y):\n    h = x // 2\n    return h + y"),
    ("half_y_plus_x", "def half_y_plus_x(x, y):\n    h = y // 2\n    return h + x"),
    ("half_x_minus_y", "def half_x_minus_y(x, y):\n    h = x // 2\n    return h - y"),
    ("x_div_y_plus_1", "def x_div_y_plus_1(x, y):\n    d = y + 1\n    return x // d"),
    ("y_div_x_plus_1", "def y_div_x_plus_1(x, y):\n    d = x + 1\n    return y // d"),
    ("x_mod_y_plus_1", "def x_mod_y_plus_1(x, y):\n    d = y + 1\n    return x % d"),
    ("y_mod_x_plus_1", "def y_mod_x_plus_1(x, y):\n    d = x + 1\n    return y % d"),
    ("sum_mod_y", "def sum_mod_y(x, y):\n    s = x + 2\n    return s % y"),
    ("double_x_div_y", "def double_x_div_y(x, y):\n    n = 2 * x\n    return n // y"),
    ("double_y_div_x", "def double_y_div_x(x, y):\n    n = 2 * y\n    return n // x"),
    ("true_ratio_x_sum", "def true_ratio_x_sum(x, y):\n    s = x + y\n    return x / s"),
    ("true_ratio_y_sum", "def true_ratio_y_sum(x, y):\n    s = x + y\n    return y / s"),
    ("true_ratio_diff_y", "def true_ratio_diff_y(x, y):\n    d = x - y\n    return d / y"),
    ("true_ratio_diff_x", "def true_ratio_diff_x(x, y):\n    d = y - x\n    return d / x"),
    ("div_round_up", "def div_round_up(x, y):\n    n = x + y - 1\n    return n // y"),
    ("branch_gt_sum_diff", "def branch_gt_sum_diff(x, y):\n    if x > y:\n        return x + y\n    return x - y"),
    ("branch_gt_2x_y", "def branch_gt_2x_y(x, y):\n    if x > y:\n        return 2 * x\n    return 2 * y"),
    ("branch_lt_prod_sum", "def branch_lt_prod_sum(x, y):\n    if x < y:\n        return x * y\n    return x + y"),
    ("branch_even_x", "def branch_even_x(x, y):\n    r = x % 2\n    if r == 0:\n        return x + y\n    return x - y"),
    ("branch_even_y", "def branch_even_y(x, y):\n    r = y % 2\n    if r == 0:\n        return x + y\n    return y - x"),
    ("branch_diff_pos", "def branch_diff_pos(x, y):\n    d = x - y\n    if d >= 0:\n        return d * 2\n    return -d"),
    ("branch_cap_x", "def branch_cap_x(x, y):\n    if x > 6:\n        return x - y\n    return x + y"),
    ("branch_cap_y", "def branch_cap_y(x, y):\n    if y > 6:\n        return y - x\n    return x + y"),
    ("shift_left_small", "def shift_left_small(x, y):\n    s = y % 3\n    return x << s"),
    ("shift_right_small", "def shift_right_small(x, y):\n    s = y % 3\n    return x >> s"),
    ("x_plus_sq_y", "def x_plus_sq_y(x, y):\n    s = y * y\n    return x + s"),
    ("x_mul_y_plus_2", "def x_mul_y_plus_2(x, y):\n    t = y + 2\n    return x * t"),
    ("y_mul_x_plus_2", "def y_mul_x_plus_2(x, y):\n    t = x + 2\n    return y * t"),
    ("x_minus_half_y", "def x_minus_half_y(x, y):\n    h = y // 2\n    return x - h"),
    ("y_minus_half_x", "def y_minus_half_x(x, y):\n    h = x // 2\n    return y - h"),
    ("double_diff_plus_1", "def double_diff_plus_1(x, y):\n    d = x - y\n    return 2 * d + 1"),
    ("triple_x_div_y", "def triple_x_div_y(x, y):\n    n = 3 * x\n    return n // y"),
    ("sum_mul_diff", "def sum_mul_diff(x, y):\n    s = x + y\n    d = x - y\n    return s * d"),
)

# Strictly unseen asymmetric compositional pure functions for Repo_HeldOut (17 + 7 stdlib = 24 total!)
_HELDOUT_COMPOSITIONAL_SOURCES: Tuple[Tuple[str, str], ...] = (
    ("asym_linear_4x_minus_y", "def asym_linear_4x_minus_y(price, fee):\n    \"\"\"Compute 4x price minus fee.\"\"\"\n    gross = 4 * price\n    return gross - fee"),
    ("asym_linear_x_minus_4y", "def asym_linear_x_minus_4y(budget, cost):\n    \"\"\"Subtract quadruple cost.\"\"\"\n    deduct = 4 * cost\n    return budget - deduct"),
    ("asym_weighted_4x_plus_y", "def asym_weighted_4x_plus_y(base, bonus):\n    \"\"\"Four times base plus bonus.\"\"\"\n    scaled = 4 * base\n    return scaled + bonus"),
    ("asym_sq_x_minus_2y", "def asym_sq_x_minus_2y(width, margin):\n    \"\"\"Square width minus double margin.\"\"\"\n    area = width * width\n    trim = 2 * margin\n    return area - trim"),
    ("asym_prod_plus_2x", "def asym_prod_plus_2x(units, rate):\n    \"\"\"Product plus double units.\"\"\"\n    total = units * rate\n    extra = 2 * units\n    return total + extra"),
    ("asym_prod_minus_2y", "def asym_prod_minus_2y(units, rate):\n    \"\"\"Product minus double rate.\"\"\"\n    total = units * rate\n    rebate = 2 * rate\n    return total - rebate"),
    ("asym_half_x_minus_2y", "def asym_half_x_minus_2y(stock, order):\n    \"\"\"Half stock minus double order.\"\"\"\n    half = stock // 2\n    need = 2 * order\n    return half - need"),
    ("asym_x_div_2y", "def asym_x_div_2y(total_len, bucket):\n    \"\"\"Divide total by double bucket.\"\"\"\n    denom = 2 * bucket\n    return total_len // denom"),
    ("asym_diff_mod_y", "def asym_diff_mod_y(head, stride):\n    \"\"\"Shifted remainder.\"\"\"\n    shifted = head + 3\n    return shifted % stride"),
    ("asym_ratio_2x_sum", "def asym_ratio_2x_sum(hits, misses):\n    \"\"\"Double hits over sum.\"\"\"\n    denom = hits + misses\n    num = 2 * hits\n    return num / denom"),
    ("asym_clamp_2x_minus_y", "def asym_clamp_2x_minus_y(score, penalty):\n    \"\"\"Non-negative 2x score minus penalty.\"\"\"\n    val = 2 * score - penalty\n    return max(val, 0)"),
    ("asym_branch_gt_diff_mul", "def asym_branch_gt_diff_mul(alpha, beta):\n    \"\"\"Branch on alpha > beta.\"\"\"\n    if alpha > beta:\n        d = alpha - beta\n        return d * 3\n    return alpha + 2 * beta"),
    ("asym_branch_x_ge_2y", "def asym_branch_x_ge_2y(limit, usage):\n    \"\"\"Check if limit >= 2 * usage.\"\"\"\n    double_u = 2 * usage\n    if limit >= double_u:\n        return limit - double_u\n    return -usage"),
    ("asym_branch_parity_diff", "def asym_branch_parity_diff(left, right):\n    \"\"\"Parity-switched asymmetric rule.\"\"\"\n    rem = left % 2\n    if rem == 0:\n        return 2 * left - right\n    return left + 2 * right"),
    ("asym_weighted_avg_3_1", "def asym_weighted_avg_3_1(primary, secondary):\n    \"\"\"3:1 integer weighted average.\"\"\"\n    num = 3 * primary + secondary\n    return num // 4"),
    ("asym_step_mul_minus_sq", "def asym_step_mul_minus_sq(first, second):\n    \"\"\"First times (second + 3) minus second.\"\"\"\n    inc = second + 3\n    prod = first * inc\n    return prod - second"),
    ("asym_rshift_x_by_y_mod4", "def asym_rshift_x_by_y_mod4(bits, shift):\n    \"\"\"Shift bits right by (shift % 4) + 1.\"\"\"\n    amt = shift % 4\n    amt = amt + 1\n    return bits >> amt"),
)


def build_gate3_anonymized_repos(seed: int = 42) -> Dict[str, Any]:
    """Build strictly disjoint AST-anonymized `Repo_Train` and `Repo_HeldOut` (`M=24`, `fn_01..fn_24`)."""
    train_entries: List[AnonymizedFunctionEntry] = []
    heldout_entries: List[AnonymizedFunctionEntry] = []

    seen_io_train: Set[Tuple[Any, ...]] = set()
    seen_io_held: Set[Tuple[Any, ...]] = set()

    # 1. Build Repo_HeldOut first (7 real stdlib + 17 compositional = 24 unseen functions)
    raw_heldout: List[Tuple[str, str, Any]] = []
    for mod, fname in _STDLIB_HELDOUT_SPECS:
        node = _load_stdlib_func_source(mod, fname)
        assert node is not None, f"Failed to load stdlib function {mod}:{fname}"
        raw_heldout.append((fname, f"stdlib:{mod}", node))
    for fname, src in _HELDOUT_COMPOSITIONAL_SOURCES:
        raw_heldout.append((fname, "compositional", src))

    rng = random.Random(seed)
    rng.shuffle(raw_heldout)

    for idx, (orig_name, origin, obj) in enumerate(raw_heldout, start=1):
        fn_id = f"fn_{idx:02d}"
        anon_src, _, orig_ids, docs = anonymize_function_ast(obj, anon_name=fn_id)
        aud = audit_anonymization(anon_src, orig_ids, docs)
        assert aud["passed"], f"Anonymization audit failed on {orig_name}: {aud}"
        fp = _compute_io_fingerprint(anon_src, fn_id)
        assert fp is not None, f"Sandbox execution failed on heldout {orig_name}"
        assert fp not in seen_io_held, f"Duplicate heldout I/O fingerprint: {orig_name}"
        seen_io_held.add(fp)
        cf = compile_function_ast(ast.parse(anon_src).body[0], source_file=origin)
        t_hash = cf.ast_template_hash if cf is not None else str(hash(anon_src))
        heldout_entries.append(
            AnonymizedFunctionEntry(
                fn_id=fn_id,
                orig_name=orig_name,
                source_origin=origin,
                anon_source=anon_src,
                ast_template_hash=t_hash,
                is_asymmetric=_is_asymmetric_fingerprint(fp),
                audit_passed=True,
                io_fingerprint=fp,
            )
        )

    # 2. Build Repo_Train (real stdlib train specs + compositional train sources)
    raw_train: List[Tuple[str, str, Any]] = []
    for mod, fname in _STDLIB_TRAIN_SPECS:
        node = _load_stdlib_func_source(mod, fname)
        if node is not None:
            raw_train.append((fname, f"stdlib:{mod}", node))
    for fname, src in _TRAIN_COMPOSITIONAL_SOURCES:
        raw_train.append((fname, "compositional", src))

    tr_idx = 0
    for orig_name, origin, obj in raw_train:
        tr_idx += 1
        fn_id = f"tr_{tr_idx:03d}"
        anon_src, _, orig_ids, docs = anonymize_function_ast(obj, anon_name=fn_id)
        aud = audit_anonymization(anon_src, orig_ids, docs)
        assert aud["passed"], f"Anonymization audit failed on train {orig_name}: {aud}"
        fp = _compute_io_fingerprint(anon_src, fn_id)
        if fp is None or fp in seen_io_held or fp in seen_io_train:
            continue
        seen_io_train.add(fp)
        cf = compile_function_ast(ast.parse(anon_src).body[0], source_file=origin)
        t_hash = cf.ast_template_hash if cf is not None else str(hash(anon_src))
        train_entries.append(
            AnonymizedFunctionEntry(
                fn_id=fn_id,
                orig_name=orig_name,
                source_origin=origin,
                anon_source=anon_src,
                ast_template_hash=t_hash,
                is_asymmetric=_is_asymmetric_fingerprint(fp),
                audit_passed=True,
                io_fingerprint=fp,
            )
        )

    io_overlap = seen_io_train & seen_io_held
    assert len(io_overlap) == 0, f"I/O overlap between Repo_Train and Repo_HeldOut: {len(io_overlap)}"

    n_held_stdlib = sum(1 for e in heldout_entries if e.source_origin.startswith("stdlib:"))
    n_held_asym = sum(1 for e in heldout_entries if e.is_asymmetric)
    return {
        "train_repo": train_entries,
        "heldout_repo": heldout_entries,
        "n_train": len(train_entries),
        "n_heldout": len(heldout_entries),
        "n_heldout_stdlib": n_held_stdlib,
        "n_heldout_asymmetric": n_held_asym,
        "io_overlap_count": len(io_overlap),
        "all_audits_passed": all(e.audit_passed for e in train_entries + heldout_entries),
    }


# ---------------------------------------------------------------------------
# 2. Purely Static Body-AST Feature Extractor (Zero Execution!)
# ---------------------------------------------------------------------------

STATIC_AST_NODE_KINDS: Tuple[str, ...] = (
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow",
    "LShift", "RShift", "BitXor", "BitAnd", "BitOr",
    "USub", "Not", "Invert",
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE",
    "If", "Assign", "AugAssign", "Return", "Call",
    "abs", "max", "min", "divmod", "round", "int", "len",
)
_AST_KIND_TO_IDX: Dict[str, int] = {k: i for i, k in enumerate(STATIC_AST_NODE_KINDS)}

STATIC_DATAFLOW_DIM: int = 96
MAX_BODY_AST_BEATS: int = 16
BEAT_FEAT_DIM: int = 24


def _expr_uses_var(node: ast.AST, target_var: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == target_var:
            return True
    return False


def _expr_const_vals(node: ast.AST) -> List[float]:
    vals: List[float] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
            vals.append(float(sub.value))
    return vals


def extract_static_ast_body_features(
    anon_source: str,
    swap_params: bool = False,
    max_beats: int = MAX_BODY_AST_BEATS,
) -> Dict[str, Any]:
    """Purely static extraction of `[param_sig + 4-slot body AST frames + return dataflow]`.

    NEVER executes the function and NEVER reads the function name string!
    When `swap_params=True`, deterministically swaps parameter roles `v0 <-> v1` so the exact
    same frozen encoder produces the reversed-argument cartridge slot for `fn_k(b, a)`.
    """
    mod = ast.parse(anon_source)
    fn_node = [n for n in mod.body if isinstance(n, ast.FunctionDef)][0]
    p0_name = fn_node.args.args[0].arg  # "v0"
    p1_name = fn_node.args.args[1].arg  # "v1"
    if swap_params:
        p0_name, p1_name = p1_name, p0_name

    # Track static taint propagation (which locals depend on p0, p1, or both)
    dep_p0: Set[str] = {p0_name}
    dep_p1: Set[str] = {p1_name}
    scale_p0: Dict[str, float] = {p0_name: 1.0}
    scale_p1: Dict[str, float] = {p1_name: 1.0}

    df = [0.0] * STATIC_DATAFLOW_DIM
    beat_vecs: List[List[float]] = []

    def _var_role_vec(node: Optional[ast.AST]) -> Tuple[float, float, float, float]:
        """Return `(uses_p0, uses_p1, has_const, const_tanh)` purely statically."""
        if node is None:
            return (0.0, 0.0, 0.0, 0.0)
        u0 = 0.0
        u1 = 0.0
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if sub.id in dep_p0:
                    u0 = 1.0
                if sub.id in dep_p1:
                    u1 = 1.0
        consts = _expr_const_vals(node)
        has_c = 1.0 if consts else 0.0
        c_val = math.tanh(consts[0] / 5.0) if consts else 0.0
        return (u0, u1, has_c, c_val)

    # Walk statements and sub-expressions statically
    def _record_expr_ops(expr: ast.AST, in_return: bool = False, in_cond: bool = False) -> None:
        for sub in ast.walk(expr):
            tname = type(sub).__name__
            if isinstance(sub, ast.BinOp):
                opn = type(sub.op).__name__
                if opn in _AST_KIND_TO_IDX:
                    df[_AST_KIND_TO_IDX[opn]] += 1.0
                l0, l1, lc, lcv = _var_role_vec(sub.left)
                r0, r1, rc, rcv = _var_role_vec(sub.right)
                # Static non-commutative & directional role channels [36..67]
                if isinstance(sub.op, ast.Sub):
                    df[36] += l0 - l1  # p0 on LHS vs p1 on LHS of Sub
                    df[37] += r0 - r1  # p0 on RHS vs p1 on RHS of Sub
                    df[38] += l0 * (1.0 - r0)
                    df[39] += l1 * (1.0 - r1)
                elif isinstance(sub.op, (ast.FloorDiv, ast.Div)):
                    df[40] += l0 - l1
                    df[41] += r0 - r1
                    df[42] += 1.0 if isinstance(sub.op, ast.Div) else -1.0
                elif isinstance(sub.op, ast.Mod):
                    df[43] += l0 - l1
                    df[44] += r0 - r1
                    if rc > 0:
                        df[45] += rcv * (l0 - l1)
                elif isinstance(sub.op, (ast.LShift, ast.RShift)):
                    df[46] += l0 - l1
                    df[47] += r0 - r1
                    df[48] += 1.0 if isinstance(sub.op, ast.RShift) else -1.0
                elif isinstance(sub.op, ast.Mult):
                    if lc > 0 and r0 > 0 and r1 == 0:
                        df[49] += lcv
                    if rc > 0 and l0 > 0 and l1 == 0:
                        df[49] += rcv
                    if lc > 0 and r1 > 0 and r0 == 0:
                        df[50] += lcv
                    if rc > 0 and l1 > 0 and l0 == 0:
                        df[50] += rcv
                    if l0 > 0 and r0 > 0 and l1 == 0 and r1 == 0:
                        df[51] += 1.0  # p0 squared
                    if l1 > 0 and r1 > 0 and l0 == 0 and r0 == 0:
                        df[52] += 1.0  # p1 squared
                    if (l0 > 0 and r1 > 0) or (l1 > 0 and r0 > 0):
                        df[53] += 1.0  # p0 * p1 cross term
                elif isinstance(sub.op, ast.Add):
                    if lc > 0 and r0 > 0:
                        df[54] += lcv
                    if rc > 0 and l0 > 0:
                        df[54] += rcv
                    if lc > 0 and r1 > 0:
                        df[55] += lcv
                    if rc > 0 and l1 > 0:
                        df[55] += rcv
            elif isinstance(sub, ast.UnaryOp):
                opn = type(sub.op).__name__
                if opn in _AST_KIND_TO_IDX:
                    df[_AST_KIND_TO_IDX[opn]] += 1.0
                o0, o1, _, _ = _var_role_vec(sub.operand)
                df[56] += o0 - o1
            elif isinstance(sub, ast.Compare) and sub.ops and sub.comparators:
                opn = type(sub.ops[0]).__name__
                if opn in _AST_KIND_TO_IDX:
                    df[_AST_KIND_TO_IDX[opn]] += 1.0
                l0, l1, _, _ = _var_role_vec(sub.left)
                r0, r1, _, _ = _var_role_vec(sub.comparators[0])
                df[57] += l0 - l1
                df[58] += r0 - r1
                if in_cond:
                    df[59] += l0 - l1
                    df[60] += r0 - r1
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                df[_AST_KIND_TO_IDX["Call"]] += 1.0
                if sub.func.id in _AST_KIND_TO_IDX:
                    df[_AST_KIND_TO_IDX[sub.func.id]] += 1.0
                if sub.args:
                    a00, a01, _, _ = _var_role_vec(sub.args[0])
                    df[61] += a00 - a01
                if len(sub.args) >= 2:
                    a10, a11, _, _ = _var_role_vec(sub.args[1])
                    df[62] += a10 - a11
            elif tname in _AST_KIND_TO_IDX:
                df[_AST_KIND_TO_IDX[tname]] += 1.0

        if in_return:
            r0, r1, rc, rcv = _var_role_vec(expr)
            df[63] += r0
            df[64] += r1
            df[65] += rcv

    def _visit_stmts(stmts: Sequence[ast.stmt], depth: int = 0) -> None:
        for s in stmts:
            tname = type(s).__name__
            if tname in _AST_KIND_TO_IDX:
                df[_AST_KIND_TO_IDX[tname]] += 1.0

            bvec = [0.0] * BEAT_FEAT_DIM
            bvec[0] = float(depth) / 3.0

            if isinstance(s, ast.Assign):
                bvec[1] = 1.0
                v0, v1, vc, vcv = _var_role_vec(s.value)
                bvec[5:9] = [v0, v1, vc, vcv]
                _record_expr_ops(s.value)
                for tgt in s.targets:
                    if isinstance(tgt, ast.Name):
                        if v0 > 0:
                            dep_p0.add(tgt.id)
                        if v1 > 0:
                            dep_p1.add(tgt.id)
                    elif isinstance(tgt, ast.Tuple):
                        for elt in tgt.elts:
                            if isinstance(elt, ast.Name):
                                if v0 > 0:
                                    dep_p0.add(elt.id)
                                if v1 > 0:
                                    dep_p1.add(elt.id)
            elif isinstance(s, ast.AugAssign):
                bvec[2] = 1.0
                v0, v1, vc, vcv = _var_role_vec(s.value)
                bvec[5:9] = [v0, v1, vc, vcv]
                opn = type(s.op).__name__
                if opn in _AST_KIND_TO_IDX:
                    df[_AST_KIND_TO_IDX[opn]] += 1.0
                _record_expr_ops(s.value)
                if isinstance(s.target, ast.Name):
                    if v0 > 0:
                        dep_p0.add(s.target.id)
                    if v1 > 0:
                        dep_p1.add(s.target.id)
            elif isinstance(s, ast.If):
                bvec[3] = 1.0
                t0, t1, tc, tcv = _var_role_vec(s.test)
                bvec[5:9] = [t0, t1, tc, tcv]
                _record_expr_ops(s.test, in_cond=True)
            elif isinstance(s, ast.Return):
                bvec[4] = 1.0
                if s.value is not None:
                    r0, r1, rc, rcv = _var_role_vec(s.value)
                    bvec[5:9] = [r0, r1, rc, rcv]
                    _record_expr_ops(s.value, in_return=True)

            # Encode dominant expression op flags in beat vector [9..23]
            expr_to_scan = getattr(s, "value", None) or getattr(s, "test", None)
            if expr_to_scan is not None:
                for sub in ast.walk(expr_to_scan):
                    if isinstance(sub, ast.BinOp):
                        op_map = {
                            ast.Add: 9, ast.Sub: 10, ast.Mult: 11, ast.Div: 12,
                            ast.FloorDiv: 13, ast.Mod: 14, ast.LShift: 15, ast.RShift: 16,
                            ast.BitXor: 17, ast.BitAnd: 18, ast.BitOr: 19,
                        }
                        idx = op_map.get(type(sub.op))
                        if idx is not None:
                            bvec[idx] = 1.0
                        l0, l1, _, _ = _var_role_vec(sub.left)
                        r0, r1, _, _ = _var_role_vec(sub.right)
                        bvec[20] += l0 - l1
                        bvec[21] += r0 - r1
                    elif isinstance(sub, ast.Compare) and sub.ops:
                        bvec[22] = 1.0
                        l0, l1, _, _ = _var_role_vec(sub.left)
                        bvec[23] += l0 - l1
                    elif isinstance(sub, ast.Call):
                        bvec[23] += 0.5

            if len(beat_vecs) < max_beats:
                beat_vecs.append(bvec)

            if isinstance(s, ast.If):
                _visit_stmts(s.body, depth=depth + 1)
                if s.orelse:
                    _visit_stmts(s.orelse, depth=depth + 1)
            elif isinstance(s, (ast.For, ast.While)):
                _visit_stmts(s.body, depth=depth + 1)

    _visit_stmts(fn_node.body, depth=0)

    # Constant distribution summary [66..79]
    all_consts = _expr_const_vals(fn_node)
    df[66] = float(len(all_consts)) / 5.0
    df[67] = float(len(beat_vecs)) / 8.0
    for c in all_consts:
        ci = int(round(c))
        if 0 <= ci <= 9:
            df[68 + ci] += 1.0
    # Bound dataflow features smoothly
    df_scaled = [math.tanh(v / 2.0) for v in df]

    n_valid = max(1, len(beat_vecs))
    while len(beat_vecs) < max_beats:
        beat_vecs.append([0.0] * BEAT_FEAT_DIM)

    return {
        "beat_feats": beat_vecs[:max_beats],
        "beat_len": n_valid,
        "dataflow_vec": df_scaled,
    }


# ---------------------------------------------------------------------------
# 3. Call-Site Behavioral Query Generator (Pure I/O Semantics, Zero AST Leakage)
# ---------------------------------------------------------------------------

CALLSITE_IO_FEAT_DIM: int = 28
NUM_CALLSITE_IO_BEATS: int = 6


def _safe_num(val: Any) -> Tuple[float, float, float]:
    """Return `(numeric_val, is_bool_flag, is_float_flag)`."""
    if isinstance(val, bool):
        return (1.0 if val else 0.0), 1.0, 0.0
    if isinstance(val, float):
        return (val if math.isfinite(val) else 0.0), 0.0, 1.0
    if isinstance(val, int):
        return float(val), 0.0, 0.0
    return 0.0, 0.0, 0.0


def extract_callsite_io_sequence(
    anon_source: str,
    fn_name: str,
    swap_args: bool = False,
    rng: Optional[random.Random] = None,
    num_io: int = NUM_CALLSITE_IO_BEATS,
) -> Tuple[List[List[float]], bool]:
    """Generate `num_io` caller `(a_i, b_i) -> y_i` behavioral beats (ZERO AST info!)."""
    r = rng if rng is not None else random.Random(0)
    beats: List[List[float]] = []
    attempts = 0
    while len(beats) < num_io and attempts < num_io * 8:
        attempts += 1
        a = r.randint(1, 14)
        b = r.randint(1, 14)
        if a == b:
            b = (b % 14) + 1
        call_args = (b, a) if swap_args else (a, b)
        ok, y, _ = execute_pure_function(anon_source, fn_name, call_args, max_steps=300)
        if not ok:
            continue
        yn, is_b, is_f = _safe_num(y)
        af = float(a)
        bf = float(b)
        feat = [
            math.tanh(af / 10.0),
            math.tanh(bf / 10.0),
            math.tanh(yn / 10.0),
            math.tanh(yn / 50.0),
            math.tanh((yn - af) / 10.0),
            math.tanh((yn - bf) / 10.0),
            math.tanh((yn - (af - bf)) / 10.0),
            math.tanh((yn - (bf - af)) / 10.0),
            math.tanh((yn - (af + bf)) / 10.0),
            math.tanh((yn - (af * bf)) / 50.0),
            math.tanh(yn / (af + 1.0)),
            math.tanh(yn / (bf + 1.0)),
            math.tanh((af - bf) / 10.0),
            1.0 if af > bf else -1.0,
            1.0 if yn > 0 else (-1.0 if yn < 0 else 0.0),
            1.0 if abs(yn) < 1e-9 else 0.0,
            1.0 if yn > af else 0.0,
            1.0 if yn > bf else 0.0,
            1.0 if yn < 0 else 0.0,
            is_b,
            is_f,
            1.0 if (not is_b and not is_f and int(round(yn)) % 2 == 0) else 0.0,
            math.tanh((yn - (af // max(bf, 1.0))) / 5.0),
            math.tanh((yn - (bf // max(af, 1.0))) / 5.0),
            math.tanh((yn - (af % max(bf, 1.0))) / 5.0),
            math.tanh((yn - (bf % max(af, 1.0))) / 5.0),
            math.tanh((af / (af + bf)) - yn),
            math.tanh((bf / (af + bf)) - yn),
        ]
        beats.append(feat)

    if len(beats) < num_io:
        return [], False
    return beats, True


# ---------------------------------------------------------------------------
# 4. Neural Modules (Reusing Universal `GatedDeltaNetStreamV6` from `model/`)
# ---------------------------------------------------------------------------


class CallSiteBehaviorRightBrain(nn.Module):
    """Universal Right Brain (`GatedDeltaNetStreamV6`) mapping call-site I/O traces to `S^{D-1}`."""

    def __init__(
        self,
        io_feat_dim: int = CALLSITE_IO_FEAT_DIM,
        hidden_dim: int = 128,
        slot_dim: int = UniversalAnchorSpec().slot_dim,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.io_feat_dim = int(io_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.slot_dim = int(slot_dim)

        self.in_proj = nn.Sequential(
            nn.Linear(self.io_feat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=4,
            d_k=max(16, self.hidden_dim // 4),
            d_v=max(16, self.hidden_dim // 4),
        )
        self.out_proj = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim * 2),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.slot_dim),
        )

    def forward(self, io_seq: torch.Tensor) -> torch.Tensor:
        """Encode `(B, K_io, io_feat_dim)` -> unit-sphere query `(B, slot_dim)`."""
        x = self.in_proj(io_seq.float())
        h_seq = self.deltanet(x)
        h_pool = torch.cat([h_seq.mean(dim=1), h_seq[:, -1, :]], dim=-1)
        out = self.out_proj(h_pool)
        with _fp32_guard(out.device):
            return F.normalize(out.float(), p=2, dim=-1, eps=1e-6)


class BodyASTCartridgeEncoder(nn.Module):
    """Arm 3B: Zero-Shot Body-AST Hot-Mount Cartridge Composer (`[sig + AST beats + dataflow]`)."""

    def __init__(
        self,
        beat_feat_dim: int = BEAT_FEAT_DIM,
        dataflow_dim: int = STATIC_DATAFLOW_DIM,
        hidden_dim: int = 128,
        slot_dim: int = UniversalAnchorSpec().slot_dim,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.hidden_dim = int(hidden_dim)

        self.beat_proj = nn.Sequential(
            nn.Linear(int(beat_feat_dim), self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=4,
            d_k=max(16, self.hidden_dim // 4),
            d_v=max(16, self.hidden_dim // 4),
        )
        self.df_proj = nn.Sequential(
            nn.Linear(int(dataflow_dim), self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.fuse_proj = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim * 2),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.slot_dim),
        )

    def forward(
        self,
        beat_feats: torch.Tensor,
        beat_mask: torch.Tensor,
        dataflow_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Encode static AST beats + dataflow summary -> L3 unit-sphere cartridge `(B, slot_dim)`."""
        x = self.beat_proj(beat_feats.float())
        h_seq = self.deltanet(x, mask=beat_mask)
        m = beat_mask.float().unsqueeze(-1)
        h_mean = (h_seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        h_df = self.df_proj(dataflow_vec.float())
        out = self.fuse_proj(torch.cat([h_mean, h_df], dim=-1))
        with _fp32_guard(out.device):
            return F.normalize(out.float(), p=2, dim=-1, eps=1e-6)


class NameOnlyCartridgeEncoder(nn.Module):
    """Arm 3A (`#123` Baseline): Encodes ONLY the anonymized function name string `fn_01..fn_24`."""

    def __init__(
        self,
        slot_dim: int = UniversalAnchorSpec().slot_dim,
        hidden_dim: int = 128,
        max_chars: int = 16,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.max_chars = int(max_chars)
        self.char_emb = nn.Embedding(128, 32)
        self.mlp = nn.Sequential(
            nn.Linear(32 * self.max_chars, hidden_dim),
            MPSafeLayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.slot_dim),
        )

    def encode_names(self, names: Sequence[str], device: torch.device) -> torch.Tensor:
        rows = []
        for nm in names:
            ids = [min(ord(c), 127) for c in nm[: self.max_chars]]
            ids += [0] * (self.max_chars - len(ids))
            rows.append(ids)
        t = torch.tensor(rows, dtype=torch.long, device=device)
        e = self.char_emb(t).reshape(len(names), -1)
        out = self.mlp(e)
        with _fp32_guard(device):
            return F.normalize(out.float(), p=2, dim=-1, eps=1e-6)


def finetune_l3_cartridge_rows_fewshot(
    init_rows: torch.Tensor,
    support_queries: torch.Tensor,
    support_labels: torch.Tensor,
    steps: int = 120,
    lr: float = 0.05,
    temp: float = 0.12,
) -> torch.Tensor:
    """Arm 3C: Freeze Right Brain completely and fine-tune ONLY the `2M x slot_dim` L3 cartridge rows."""
    device = support_queries.device
    rows_param = nn.Parameter(init_rows.detach().clone().to(device=device, dtype=torch.float32))
    opt = torch.optim.AdamW([rows_param], lr=lr, weight_decay=1e-3)
    q_det = support_queries.detach().float()
    y_det = support_labels.detach().long()

    for _ in range(steps):
        opt.zero_grad()
        with _fp32_guard(device):
            c_norm = F.normalize(rows_param, p=2, dim=-1, eps=1e-6)
            logits = (q_det @ c_norm.T) / temp
            loss = F.cross_entropy(logits, y_det)
        loss.backward()
        opt.step()

    with torch.no_grad(), _fp32_guard(device):
        return F.normalize(rows_param.detach(), p=2, dim=-1, eps=1e-6)
