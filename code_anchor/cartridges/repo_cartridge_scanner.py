"""Step-2B Automated Multi-Type Repository Scanner & L3 Cartridge Builder (`RepoCartridgeScanner`).

End-to-end automated L3 repository scanner that accepts **any local Python `.py` file or directory**
(including real Python `stdlib` modules such as `textwrap.py`, `string.py`, `bisect.py`,
`calendar.py`, `difflib.py`, `_pydatetime.py`, `posixpath.py`, or custom multi-type repositories)
and automatically:

  1. Parses AST to discover side-effect-free pure helper functions (`1–2` required args; optional
     defaulted positional/kwonly args with pure literal defaults are cleanly bound in-body),
     inlining referenced module-level pure literal constants and enforcing `validate_safe_pure_ast`
     (automatically rejecting OS/filesystem/import/dunder/stateful functions).
  2. Infers parameter & return type signatures (`int`, `str`, `list[int]`, `list[str]`,
     `dict[str,int]`, `dict[str,str]`) by combining type annotations, static AST operator cues
     (e.g. `.strip()` -> `str`, `sum(v)`/`.append()` -> `list`, `.get()` -> `dict`, `%`/`//` -> `int`),
     and safe multi-type probe execution in `trace_sandbox` (filtering out runtime-error, step-limit,
     or degenerate constant functions).
  3. Supports BOTH `anonymize=True` (`fn_01..fn_M`, `0%` lexical naming/docstring/annotation hints,
     enforcing `#080` `audit_anonymization`) and `anonymize=False` (preserving real symbol names),
     harvesting `5` deterministic probe I/O support shots + `6` strictly disjoint held-out query shots.
  4. Runs **frozen-trunk 5-shot `L3` cartridge row tuning** in seconds (reusing `GatedDeltaNetStreamV6`,
     `MPSafeLayerNorm`, and `_fp32_guard` strictly one-way from `model/`) and serializes/reloads
     self-contained `.pt` cartridge packages via `torch.save` / `torch.load(..., weights_only=True)`
     with `< 1e-6` bit-exact reload parity.
"""

from __future__ import annotations

import ast
import copy
import math
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.cartridges.body_ast_cartridge import (
    NameOnlyCartridgeEncoder,
    finetune_l3_cartridge_rows_fewshot,
)
from code_anchor.l0_ast.python_ast_compiler import (
    PYTHON_SAFE_BUILTINS_SET,
    anonymize_function_ast,
    audit_anonymization,
)
from code_anchor.l0_ast.rich_type_compiler import (
    _check_safe_containment,
    _check_safe_sorted,
    _is_non_bool_number,
    compile_rich_function_ast,
)
from code_anchor.probes.universal_brain_harness import to_device_safe
from code_anchor.protocol import CartridgeLayer, UniversalAnchorSpec
from code_anchor.trace_sandbox.exec_tracer import (
    execute_pure_function,
    validate_safe_pure_ast,
)
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    MPSafeLayerNorm,
    _fp32_guard,
)

# ---------------------------------------------------------------------------
# 1. Deterministic Multi-Type Probe Bank (5 Support Shots + 6 Disjoint Query Shots)
# ---------------------------------------------------------------------------

RICH_IO_FEAT_DIM: int = 48
NUM_SCANNER_SUPPORT_SHOTS: int = 5
NUM_SCANNER_QUERY_SHOTS: int = 6

SUPPORTED_SIG_TYPES: Tuple[str, ...] = (
    "int",
    "float",
    "bool",
    "str",
    "list[int]",
    "list[str]",
    "dict[str,int]",
    "dict[str,str]",
    "any",
)
_SIG_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(SUPPORTED_SIG_TYPES)}

# Each entry has 11 strictly distinct inputs: indices [0..4] = 5 support shots, [5..10] = 6 held-out query shots
PROBE_BANK_ARITY_1: Dict[str, Tuple[Tuple[Any], ...]] = {
    "str": (
        ("  hello world  ",),
        ("Alpha_Beta_2",),
        ("2026-12-31T10:20",),
        ("   python_ast   ",),
        ("7",),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ("  clean code  ",),
        ("Delta_Net_V6",),
        ("2025-07-04 08:15",),
        ("\tfoo_bar\n",),
        ("a",),
        ("UPPER lower",),
    ),
    "list[int]": (
        ([4, 1, 7, 2],),
        ([10, -3, 5, 0, 8],),
        ([2, 2, 6],),
        ([-5, -1, 3],),
        ([9],),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ([3, 8, 1, 6, 2],),
        ([12, -4, 0, 7],),
        ([5, 5, 5, 1],),
        ([-2, 4, 11],),
        ([15, 3],),
        ([1, 2, 3, 4],),
    ),
    "dict[str,int]": (
        ({"a": 3, "b": 7},),
        ({"x": 10, "y": -2, "z": 5},),
        ({"k": 0},),
        ({"p": 4, "q": 4, "r": 9},),
        ({"m": 12, "n": 1},),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ({"a": 8, "c": 2},),
        ({"u": 5, "v": 11, "w": -1},),
        ({"key": 6},),
        ({"alpha": 3, "beta": 9, "gamma": 4},),
        ({"left": 14, "right": 2},),
        ({"one": 1, "two": 2},),
    ),
    "int": (
        (4,),
        (11,),
        (2024,),
        (33188,),
        (7,),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        (6,),
        (15,),
        (2000,),
        (16877,),
        (9,),
        (21,),
    ),
    "list[str]": (
        (["alpha", "beta"],),
        (["  one ", "two", "three"],),
        (["x"],),
        (["cat", "car", "cab"],),
        (["hello", "world"],),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        (["foo", "bar", "baz"],),
        (["  red ", "blue"],),
        (["solo"],),
        (["pre_a", "pre_b"],),
        (["left", "right"],),
        (["up", "down", "mid"],),
    ),
}

PROBE_BANK_ARITY_2: Dict[Tuple[str, str], Tuple[Tuple[Any, Any], ...]] = {
    ("str", "str"): (
        ("  hello world  ", "world"),
        ("alpha_beta_gamma", "_"),
        ("report_2026", ">> "),
        ("  Python Code ", " "),
        ("header:body", ":"),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ("  delta stream  ", "delta"),
        ("one_two_three", "_"),
        ("anchor_frame", "-- "),
        ("  Clean Text ", " "),
        ("key:value", ":"),
        ("prefix_item", "prefix"),
    ),
    ("str", "int"): (
        ("abcdef", 3),
        ("  hello_world  ", 5),
        ("python", 2),
        ("data_stream", 4),
        ("xy", 1),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ("kernel_v6", 6),
        ("  anchor_slot  ", 4),
        ("tensor", 3),
        (" cartridge ", 2),
        ("abc", 1),
        ("rich_types", 5),
    ),
    ("list[int]", "int"): (
        ([1, 3, 5, 7, 9], 4),
        ([2, 6, 6, 10], 6),
        ([10, -2, 5, 8], 3),
        ([1, 2, 4, 8], 2),
        ([5, 12, 19], 1),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ([2, 4, 6, 8, 10], 5),
        ([1, 5, 5, 9], 5),
        ([12, -3, 7, 4], 2),
        ([3, 6, 9, 12], 1),
        ([4, 11, 18], 0),
        ([1, 3, 3, 7], 3),
    ),
    ("dict[str,int]", "str"): (
        ({"a": 4, "b": 9}, "a"),
        ({"a": 4, "b": 9}, "z"),
        ({"x": 12, "y": -3, "k": 7}, "y"),
        ({"score": 10, "bonus": 5}, "bonus"),
        ({"m": 0, "n": 8}, "q"),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ({"a": 6, "b": 2}, "b"),
        ({"a": 6, "b": 2}, "missing"),
        ({"p": 15, "q": -4, "r": 3}, "p"),
        ({"hits": 8, "misses": 1}, "misses"),
        ({"u": 11, "v": 0}, "none"),
        ({"k1": 5, "k2": 13}, "k1"),
    ),
    ("dict[str,str]", "str"): (
        ({"env": "  prod ", "mode": "fast"}, "env"),
        ({"env": "prod", "mode": "fast"}, "missing"),
        ({"host": "Local_Host", "port": "8080"}, "host"),
        ({"a": "hello", "b": "world"}, "b"),
        ({"tag": "  v2b  "}, "other"),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        ({"role": "  admin ", "tier": "gold"}, "role"),
        ({"role": "admin"}, "absent"),
        ({"name": "Delta_Net", "arch": "v6"}, "name"),
        ({"k": "alpha", "m": "beta"}, "m"),
        ({"s": "  clean "}, "none"),
        ({"p": "left", "q": "right"}, "p"),
    ),
    ("int", "int"): (
        (12, 4),
        (5, 11),
        (19, 6),
        (4, 9),
        (15, 3),
        # --- Disjoint Held-Out Query Shots [5..10] ---
        (14, 5),
        (3, 10),
        (22, 7),
        (6, 13),
        (18, 4),
        (9, 2),
    ),
}


# ---------------------------------------------------------------------------
# 2. Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScannedFunctionEntry:
    """Single pure helper function discovered, typed, probed, and audited by `RepoCartridgeScanner`."""

    fn_id: str
    orig_name: str
    source_file: str
    arity: int
    param_types: Tuple[str, ...]
    return_type: str
    is_asymmetric: bool
    same_type_args: bool
    executable_source: str
    ast_template_hash: str
    anonymized: bool
    anonymization_audit_passed: bool
    support_io: Tuple[Tuple[Tuple[Any, ...], Any], ...]
    query_io: Tuple[Tuple[Tuple[Any, ...], Any], ...]
    swapped_support_io: Tuple[Tuple[Tuple[Any, ...], Any], ...]
    swapped_query_io: Tuple[Tuple[Tuple[Any, ...], Any], ...]
    io_fingerprint: Tuple[str, ...]
    cartridge_layer: CartridgeLayer = CartridgeLayer.L3_REPO_SYMBOL


@dataclass(frozen=True)
class MountedRepoCartridge:
    """Self-contained L3 Cartridge package produced by `RepoCartridgeScanner`."""

    entries: Tuple[ScannedFunctionEntry, ...]
    anonymized: bool
    c_l3_5shot: torch.Tensor      # (2M, 256) unit-sphere 5-shot tuned L3 rows
    c_l3_0shot: torch.Tensor      # (2M, 256) unit-sphere 0-shot static rich Body-AST rows
    c_l3_name_only: torch.Tensor  # (2M, 256) unit-sphere Name-Only baseline rows

    @property
    def num_functions(self) -> int:
        return len(self.entries)

    @property
    def fn_ids(self) -> Tuple[str, ...]:
        return tuple(e.fn_id for e in self.entries)

    @property
    def helper_sources(self) -> Tuple[str, ...]:
        return tuple(e.executable_source for e in self.entries)


# ---------------------------------------------------------------------------
# 3. Static AST Normalizer, Constant Inliner & Parameter Type Cue Analyzer
# ---------------------------------------------------------------------------


def _extract_module_safe_constants(tree: ast.Module) -> Dict[str, Any]:
    """Collect top-level immutable literal constants (`int/float/str/bool/tuple`) safely."""
    consts: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm.startswith("__"):
                continue
            try:
                val = ast.literal_eval(node.value)
            except Exception:
                continue
            if isinstance(val, (int, float, str, bool, tuple)):
                consts[nm] = val
    return consts


def _normalize_function_to_fixed_arity(
    fn_node: ast.FunctionDef,
    target_arity: int,
    module_consts: Dict[str, Any],
) -> Optional[ast.FunctionDef]:
    """Specialize a pure `FunctionDef` to exact positional `target_arity in {1, 2}`.

    Binds any extra defaulted positional/kwonly parameters as top-of-body local literal
    assignments and replaces referenced `module_consts` directly with `ast.Constant` nodes
    so the resulting function is 100% standalone and leak-free under AST anonymization.
    """
    if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
        return None
    posonly = list(getattr(fn_node.args, "posonlyargs", []))
    pos_args = posonly + list(fn_node.args.args)
    n_pos = len(pos_args)
    n_defaults = len(fn_node.args.defaults)
    n_req = n_pos - n_defaults

    if not (n_req <= target_arity <= n_pos) or target_arity not in (1, 2):
        return None

    # All kwonlyargs (if any) must have pure literal defaults
    extra_bindings: List[ast.stmt] = []
    for extra_idx in range(target_arity, n_pos):
        def_idx = extra_idx - n_req
        def_node = fn_node.args.defaults[def_idx]
        try:
            lit_val = ast.literal_eval(def_node)
        except Exception:
            return None
        if not isinstance(lit_val, (int, float, str, bool, tuple, type(None))):
            return None
        extra_bindings.append(
            ast.Assign(
                targets=[ast.Name(id=pos_args[extra_idx].arg, ctx=ast.Store())],
                value=ast.Constant(value=lit_val),
            )
        )

    for kw_arg, kw_def in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
        if kw_def is None:
            return None
        try:
            lit_val = ast.literal_eval(kw_def)
        except Exception:
            return None
        if not isinstance(lit_val, (int, float, str, bool, tuple, type(None))):
            return None
        extra_bindings.append(
            ast.Assign(
                targets=[ast.Name(id=kw_arg.arg, ctx=ast.Store())],
                value=ast.Constant(value=lit_val),
            )
        )

    cloned = copy.deepcopy(fn_node)
    kept_args = [copy.deepcopy(a) for a in pos_args[:target_arity]]
    cloned.args = ast.arguments(
        posonlyargs=[],
        args=kept_args,
        vararg=None,
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )
    cloned.decorator_list = []

    # Preserve docstring (if present) as first statement so `anonymize_function_ast` strips & audits it,
    # and insert extra default bindings right after any docstring.
    if (
        cloned.body
        and isinstance(cloned.body[0], ast.Expr)
        and isinstance(cloned.body[0].value, ast.Constant)
        and isinstance(cloned.body[0].value.value, str)
    ):
        cloned.body = [cloned.body[0]] + extra_bindings + cloned.body[1:]
    else:
        cloned.body = extra_bindings + cloned.body

    # Inline referenced module-level literal constants (except shadowed local/param names)
    local_bound: Set[str] = {a.arg for a in kept_args}
    for sub in ast.walk(cloned):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            local_bound.add(sub.id)

    class _ConstInliner(ast.NodeTransformer):
        def visit_Name(self, n: ast.Name) -> ast.AST:
            if isinstance(n.ctx, ast.Load) and n.id not in local_bound and n.id in module_consts:
                return ast.copy_location(ast.Constant(value=module_consts[n.id]), n)
            return n

    cloned = _ConstInliner().visit(cloned)
    ast.fix_missing_locations(cloned)
    return cloned


def _annotation_to_sig_type(ann: Optional[ast.AST]) -> Optional[str]:
    if ann is None:
        return None
    try:
        txt = ast.unparse(ann).replace(" ", "").lower()
    except Exception:
        return None
    if txt in ("int",):
        return "int"
    if txt in ("str", "string"):
        return "str"
    if "dict" in txt or "mapping" in txt:
        if "str,str" in txt:
            return "dict[str,str]"
        return "dict[str,int]"
    if any(k in txt for k in ("list", "sequence", "tuple", "iterable")):
        if "str" in txt:
            return "list[str]"
        return "list[int]"
    return None


def _infer_static_param_type_scores(fn_node: ast.FunctionDef) -> List[Dict[str, float]]:
    """Score candidate types (`int`, `str`, `list[int]`, `list[str]`, `dict[str,int]`, `dict[str,str]`) per param."""
    params = [a.arg for a in fn_node.args.args]
    scores: List[Dict[str, float]] = [
        {"int": 0.0, "str": 0.0, "list[int]": 0.0, "list[str]": 0.0, "dict[str,int]": 0.0, "dict[str,str]": 0.0}
        for _ in params
    ]
    p_to_idx = {p: i for i, p in enumerate(params)}

    # 1. Explicit type annotations
    for i, a in enumerate(fn_node.args.args):
        ann_t = _annotation_to_sig_type(a.annotation)
        if ann_t is not None and ann_t in scores[i]:
            scores[i][ann_t] += 5.0

    # 2. AST operator & method cues
    str_methods = {"strip", "lstrip", "rstrip", "lower", "upper", "split", "splitlines", "startswith", "endswith", "replace", "find", "rfind", "join", "isalpha", "isdigit", "isalnum"}
    list_methods = {"append", "extend", "sort", "reverse"}
    dict_methods = {"get", "keys", "values", "items"}

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pid = p_to_idx.get(node.func.value.id)
                if pid is not None:
                    m = node.func.attr
                    if m in str_methods:
                        scores[pid]["str"] += 3.0
                    elif m in list_methods:
                        scores[pid]["list[int]"] += 2.5
                        scores[pid]["list[str]"] += 1.5
                    elif m in dict_methods:
                        scores[pid]["dict[str,int]"] += 3.0
                        scores[pid]["dict[str,str]"] += 2.5
            elif isinstance(node.func, ast.Name) and node.args and isinstance(node.args[0], ast.Name):
                pid = p_to_idx.get(node.args[0].id)
                if pid is not None:
                    fn = node.func.id
                    if fn in ("sum",):
                        scores[pid]["list[int]"] += 3.5
                    elif fn in ("sorted", "min", "max"):
                        scores[pid]["list[int]"] += 2.0
                    elif fn in ("len",):
                        scores[pid]["str"] += 1.2
                        scores[pid]["list[int]"] += 1.5
                        scores[pid]["dict[str,int]"] += 1.0
                    elif fn in ("abs", "divmod"):
                        scores[pid]["int"] += 3.0
                    elif fn in ("ord",):
                        scores[pid]["str"] += 3.0
        elif isinstance(node, ast.For) and isinstance(node.iter, ast.Name):
            pid = p_to_idx.get(node.iter.id)
            if pid is not None:
                scores[pid]["list[int]"] += 2.5
                scores[pid]["list[str]"] += 1.8
                scores[pid]["str"] += 1.0
        elif isinstance(node, ast.BinOp):
            for side in (node.left, node.right):
                if isinstance(side, ast.Name) and side.id in p_to_idx:
                    pid = p_to_idx[side.id]
                    if isinstance(node.op, (ast.Sub, ast.FloorDiv, ast.Div, ast.Mod, ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor, ast.Pow)):
                        scores[pid]["int"] += 2.5
                    elif isinstance(node.op, ast.Add):
                        other = node.right if side is node.left else node.left
                        if isinstance(other, ast.Constant) and isinstance(other.value, str):
                            scores[pid]["str"] += 3.0
                        elif isinstance(other, ast.Constant) and isinstance(other.value, (int, float)):
                            scores[pid]["int"] += 2.0
        elif isinstance(node, ast.Compare) and node.ops and node.comparators:
            if isinstance(node.ops[0], (ast.In, ast.NotIn)):
                if isinstance(node.comparators[0], ast.Name) and node.comparators[0].id in p_to_idx:
                    c_pid = p_to_idx[node.comparators[0].id]
                    scores[c_pid]["str"] += 1.8
                    scores[c_pid]["dict[str,int]"] += 2.0
                    scores[c_pid]["dict[str,str]"] += 1.8
                    scores[c_pid]["list[int]"] += 1.6
                if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                    if isinstance(node.comparators[0], ast.Name) and node.comparators[0].id in p_to_idx:
                        scores[p_to_idx[node.comparators[0].id]]["str"] += 2.0
            else:
                for side in (node.left, node.comparators[0]):
                    if isinstance(side, ast.Constant) and isinstance(side.value, str):
                        other = node.comparators[0] if side is node.left else node.left
                        if isinstance(other, ast.Name) and other.id in p_to_idx:
                            scores[p_to_idx[other.id]]["str"] += 2.5
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            pid = p_to_idx.get(node.value.id)
            if pid is not None:
                if isinstance(node.slice, ast.Slice):
                    scores[pid]["str"] += 2.0
                    scores[pid]["list[int]"] += 2.0
                elif isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    scores[pid]["dict[str,int]"] += 2.5
                    scores[pid]["dict[str,str]"] += 2.2
                else:
                    scores[pid]["list[int]"] += 1.5
                    scores[pid]["dict[str,int]"] += 1.5
                    scores[pid]["str"] += 1.2

    return scores


def _classify_runtime_value_type(val: Any) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, (list, tuple)):
        if val and all(isinstance(x, str) for x in val):
            return "list[str]"
        return "list[int]"
    if isinstance(val, dict):
        if val and all(isinstance(v, str) for v in val.values()):
            return "dict[str,str]"
        return "dict[str,int]"
    return "any"


def _is_acceptable_probe_output(val: Any) -> bool:
    if val is None or callable(val):
        return False
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        return math.isfinite(float(val)) and abs(float(val)) <= 1e12
    if isinstance(val, str):
        return len(val) <= 256
    if isinstance(val, (list, tuple)):
        return len(val) <= 64 and all(isinstance(x, (int, float, str, bool)) for x in val)
    if isinstance(val, dict):
        return len(val) <= 64 and all(
            isinstance(k, (str, int)) and isinstance(v, (int, float, str, bool))
            for k, v in val.items()
        )
    return False


def _canonical_value_repr(val: Any) -> str:
    if isinstance(val, bool):
        return f"bool:{val}"
    if isinstance(val, float):
        return f"float:{round(val, 4)}"
    if isinstance(val, int):
        return f"int:{val}"
    if isinstance(val, str):
        return f"str:{val!r}"
    if isinstance(val, (list, tuple)):
        return f"seq:[{','.join(_canonical_value_repr(x) for x in val)}]"
    if isinstance(val, dict):
        items = sorted((str(k), _canonical_value_repr(v)) for k, v in val.items())
        return f"dict:{{{','.join(f'{k}:{v}' for k, v in items)}}}"
    return f"other:{val!r}"


def infer_and_probe_function_signature(
    fn_node: ast.FunctionDef,
    exec_source: str,
    fn_name: str,
    arity: int,
    max_steps: int = 350,
) -> Optional[Dict[str, Any]]:
    """Combine static AST type cues with sandbox probe execution across 11 disjoint multi-type inputs."""
    type_scores = _infer_static_param_type_scores(fn_node)

    if arity == 1:
        candidates_1 = sorted(
            PROBE_BANK_ARITY_1.keys(),
            key=lambda t: (type_scores[0].get(t, 0.0), 1 if t != "int" else 0),
            reverse=True,
        )
        for sig_t in candidates_1:
            probes = PROBE_BANK_ARITY_1[sig_t]
            io_pairs: List[Tuple[Tuple[Any, ...], Any]] = []
            ok_all = True
            for raw_args in probes:
                args_copy = copy.deepcopy(raw_args)
                ok, out, _ = execute_pure_function(exec_source, fn_name, args=args_copy, max_steps=max_steps)
                if not ok or not _is_acceptable_probe_output(out):
                    ok_all = False
                    break
                io_pairs.append((copy.deepcopy(raw_args), out))
            if not ok_all:
                continue
            reprs = [_canonical_value_repr(y) for _, y in io_pairs]
            if len(set(reprs)) < 2:
                continue
            ret_t = _classify_runtime_value_type(io_pairs[0][1])
            sup = tuple(io_pairs[:NUM_SCANNER_SUPPORT_SHOTS])
            qry = tuple(io_pairs[NUM_SCANNER_SUPPORT_SHOTS : NUM_SCANNER_SUPPORT_SHOTS + NUM_SCANNER_QUERY_SHOTS])
            # For arity 1 in a 2-var caller scope `(x, y)`:
            # forward = `(x, <unused>) -> fn(x)`, swapped = `(<unused>, y) -> fn(y)`
            sw_sup = tuple(((None, a[0]), y) for a, y in sup)
            sw_qry = tuple(((None, a[0]), y) for a, y in qry)
            fp = tuple([f"sig:({sig_t})->{ret_t}"] + reprs)
            return {
                "param_types": (sig_t,),
                "return_type": ret_t,
                "same_type_args": False,
                "is_asymmetric": True,
                "support_io": sup,
                "query_io": qry,
                "swapped_support_io": sw_sup,
                "swapped_query_io": sw_qry,
                "io_fingerprint": fp,
            }
        return None

    # Arity == 2
    candidates_2 = sorted(
        PROBE_BANK_ARITY_2.keys(),
        key=lambda pair: (
            type_scores[0].get(pair[0], 0.0) + type_scores[1].get(pair[1], 0.0),
            1 if pair != ("int", "int") else 0,
        ),
        reverse=True,
    )
    for sig_pair in candidates_2:
        probes = PROBE_BANK_ARITY_2[sig_pair]
        io_pairs = []
        ok_all = True
        for raw_args in probes:
            ok, out, _ = execute_pure_function(
                exec_source, fn_name, args=copy.deepcopy(raw_args), max_steps=max_steps
            )
            if not ok or not _is_acceptable_probe_output(out):
                ok_all = False
                break
            io_pairs.append((copy.deepcopy(raw_args), out))
        if not ok_all:
            continue
        reprs = [_canonical_value_repr(y) for _, y in io_pairs]
        if len(set(reprs)) < 2:
            continue

        ret_t = _classify_runtime_value_type(io_pairs[0][1])
        same_t = sig_pair[0] == sig_pair[1]
        sup = tuple(io_pairs[:NUM_SCANNER_SUPPORT_SHOTS])
        qry = tuple(io_pairs[NUM_SCANNER_SUPPORT_SHOTS : NUM_SCANNER_SUPPORT_SHOTS + NUM_SCANNER_QUERY_SHOTS])

        # Swapped caller binding: caller passes `(x, y)` to `fn(y, x)`!
        # Regardless of whether `sig_pair` is `(int, int)` or `(list[int], int)`, when caller scope
        # has `caller_x = arg1, caller_y = arg0`, calling `fn(caller_y, caller_x)` produces `out`!
        sw_sup = tuple(((a[1], a[0]), y) for a, y in sup)
        sw_qry = tuple(((a[1], a[0]), y) for a, y in qry)

        if same_t:
            is_asym = False
            for (a0, a1), y_fwd in io_pairs:
                if a0 == a1:
                    continue
                ok_r, y_rev, _ = execute_pure_function(
                    exec_source, fn_name, args=copy.deepcopy((a1, a0)), max_steps=max_steps
                )
                if not ok_r or _canonical_value_repr(y_rev) != _canonical_value_repr(y_fwd):
                    is_asym = True
                    break
        else:
            # Heterogeneous types `(list[int], int)`, `(dict, str)`, `(str, int)` are strictly asymmetric!
            is_asym = True

        fp = tuple([f"sig:({sig_pair[0]},{sig_pair[1]})->{ret_t}"] + reprs)
        return {
            "param_types": sig_pair,
            "return_type": ret_t,
            "same_type_args": same_t,
            "is_asymmetric": is_asym,
            "support_io": sup,
            "query_io": qry,
            "swapped_support_io": sw_sup,
            "swapped_query_io": sw_qry,
            "io_fingerprint": fp,
        }
    return None


# ---------------------------------------------------------------------------
# 4. Rich Multi-Type Call-Site I/O Behavioral Feature Extractor (`48-D`)
# ---------------------------------------------------------------------------


def _type_one_hot_6(val: Any) -> Tuple[float, float, float, float, float, float]:
    """Return `[is_num, is_bool, is_str, is_seq, is_dict, is_none]`."""
    if val is None:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    if isinstance(val, bool):
        return (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    if isinstance(val, (int, float)):
        return (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if isinstance(val, str):
        return (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    if isinstance(val, (list, tuple)):
        return (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if isinstance(val, dict):
        return (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _scalar_proxy(val: Any) -> float:
    if val is None:
        return 0.0
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return max(-1e5, min(1e5, float(val))) if math.isfinite(float(val)) else 0.0
    if isinstance(val, (str, list, tuple, dict)):
        return float(len(val))
    return 0.0


def encode_rich_callsite_io_beat(caller_x: Any, caller_y: Any, out_val: Any) -> List[float]:
    """Encode a single multi-type `(caller_x, caller_y) -> out_val` behavioral observation into `48-D`."""
    f: List[float] = [0.0] * RICH_IO_FEAT_DIM
    f[0:6] = _type_one_hot_6(caller_x)
    f[6:12] = _type_one_hot_6(caller_y)
    f[12:18] = _type_one_hot_6(out_val)

    sx = _scalar_proxy(caller_x)
    sy = _scalar_proxy(caller_y)
    so = _scalar_proxy(out_val)

    # Numeric & scalar/length relations [18..29]
    f[18] = math.tanh(sx / 12.0)
    f[19] = math.tanh(sy / 12.0)
    f[20] = math.tanh(so / 12.0)
    f[21] = math.tanh(so / 60.0)
    f[22] = math.tanh((so - sx) / 8.0)
    f[23] = math.tanh((so - sy) / 8.0)
    f[24] = math.tanh((so - (sx - sy)) / 8.0)
    f[25] = math.tanh((so - (sy - sx)) / 8.0)
    f[26] = math.tanh((so - (sx + sy)) / 10.0)
    f[27] = math.tanh((so - max(-1e6, min(1e6, sx * sy))) / 40.0)
    f[28] = 1.0 if sx > sy else (-1.0 if sx < sy else 0.0)
    f[29] = 1.0 if so > 0 else (-1.0 if so < 0 else 0.0)

    # Rich string relations [30..38]
    if isinstance(out_val, str):
        f[30] = 1.0 if out_val.islower() else 0.0
        f[31] = 1.0 if out_val.isupper() else 0.0
        f[32] = 1.0 if (len(out_val) > 0 and out_val == out_val.strip()) else 0.0
        if isinstance(caller_x, str) and caller_x.strip():
            f[33] = 1.0 if caller_x.strip().lower() in out_val.lower() else 0.0
        if isinstance(caller_y, str) and caller_y.strip():
            f[34] = 1.0 if caller_y.strip().lower() in out_val.lower() else 0.0
        sw_x = isinstance(caller_x, str) and len(caller_x.strip()) > 0 and out_val.startswith(caller_x.strip()[:2])
        sw_y = isinstance(caller_y, str) and len(caller_y.strip()) > 0 and out_val.startswith(caller_y.strip()[:2])
        f[35] = 1.0 if sw_x and not sw_y else (-1.0 if sw_y and not sw_x else 0.0)
        f[37] = 1.0 if "_" in out_val else (-1.0 if "-" in out_val else (0.5 if ":" in out_val else 0.0))
        c0 = out_val[:1]
        mx = isinstance(caller_x, str) and caller_x.strip()[:1] == c0 and c0 != ""
        my = isinstance(caller_y, str) and caller_y.strip()[:1] == c0 and c0 != ""
        f[38] = 1.0 if (mx and not my) else (-1.0 if (my and not mx) else 0.0)

    in_yx = _check_safe_containment(caller_y, caller_x)
    in_xy = _check_safe_containment(caller_x, caller_y)
    f[36] = in_yx - in_xy

    # Rich list / sequence & division relations [39..44]
    seq_src = caller_x if isinstance(caller_x, (list, tuple)) else (caller_y if isinstance(caller_y, (list, tuple)) else None)
    num_arg = caller_y if _is_non_bool_number(caller_y) else (caller_x if _is_non_bool_number(caller_x) else None)
    if seq_src is not None:
        nums = [float(v) for v in seq_src if _is_non_bool_number(v)]
        if nums:
            out_sum = sum(float(v) for v in out_val if _is_non_bool_number(v)) if isinstance(out_val, (list, tuple)) else so
            f[39] = math.tanh((out_sum - sum(nums)) / 15.0)
            f[43] = math.tanh((so - max(nums)) / 8.0)
            if num_arg is not None:
                cnt_gt = sum(1 for v in nums if v > float(num_arg))
                cnt_eq = sum(1 for v in nums if abs(v - float(num_arg)) < 1e-9)
                f[42] = math.tanh((so - cnt_gt) / 3.0) - math.tanh((so - cnt_eq) / 3.0)
    if isinstance(out_val, (list, tuple)):
        f[40] = 1.0 if _check_safe_sorted(out_val) else 0.0
        sub_x = isinstance(caller_x, (list, tuple)) and all(e in caller_x for e in out_val)
        sub_y = isinstance(caller_y, (list, tuple)) and all(e in caller_y for e in out_val)
        f[41] = 1.0 if (sub_x and not sub_y) else (-1.0 if (sub_y and not sub_x) else 0.0)

    if _is_non_bool_number(caller_x) and _is_non_bool_number(caller_y):
        ax = max(abs(float(caller_x)), 1.0)
        ay = max(abs(float(caller_y)), 1.0)
        f[44] = math.tanh((so - math.floor(float(caller_x) / ay)) / 5.0) - math.tanh(
            (so - math.floor(float(caller_y) / ax)) / 5.0
        )

    # Rich dict relations [45..47]
    if isinstance(caller_x, dict) and isinstance(caller_y, (str, int)):
        hit = caller_y in caller_x
        f[45] = 1.0 if hit else 0.5
        if hit:
            dv = caller_x[caller_y]
            f[46] = 1.0 if _canonical_value_repr(dv) == _canonical_value_repr(out_val) else 0.0
            f[47] = math.tanh((so - _scalar_proxy(dv)) / 8.0)
    elif isinstance(caller_y, dict) and isinstance(caller_x, (str, int)):
        hit = caller_x in caller_y
        f[45] = -1.0 if hit else -0.5
        if hit:
            dv = caller_y[caller_x]
            f[46] = -1.0 if _canonical_value_repr(dv) == _canonical_value_repr(out_val) else 0.0
            f[47] = math.tanh((so - _scalar_proxy(dv)) / 8.0)

    return f


def encode_rich_callsite_io_sequence(
    io_pairs: Sequence[Tuple[Tuple[Any, ...], Any]],
) -> List[List[float]]:
    """Convert `K` `((arg0, [arg1]), out)` shots into `(K, 48)` behavioral feature sequences."""
    seq: List[List[float]] = []
    for args, out in io_pairs:
        if len(args) == 1:
            seq.append(encode_rich_callsite_io_beat(args[0], None, out))
        else:
            seq.append(encode_rich_callsite_io_beat(args[0], args[1], out))
    return seq


# ---------------------------------------------------------------------------
# 5. Purely Static Rich Multi-Type Body-AST Feature Extractor (`0` Execution!)
# ---------------------------------------------------------------------------

RICH_STATIC_DATAFLOW_DIM: int = 128
RICH_MAX_BODY_BEATS: int = 16
RICH_BEAT_FEAT_DIM: int = 28

_RICH_AST_METHODS: Tuple[str, ...] = (
    "strip", "lower", "upper", "split", "join", "startswith", "endswith",
    "find", "count", "replace", "append", "extend", "get", "copy", "keys", "values", "items",
)
_RICH_AST_BUILTINS: Tuple[str, ...] = (
    "len", "sum", "min", "max", "sorted", "abs", "int", "str", "bool", "list", "dict", "range",
)


def extract_rich_static_ast_features(
    source_code: str,
    param_types: Sequence[str],
    return_type: str = "any",
    swap_params: bool = False,
    max_beats: int = RICH_MAX_BODY_BEATS,
) -> Dict[str, Any]:
    """Purely static extraction of `[type_sig + rich AST ops + directional p0/p1 taint + beats]`.

    NEVER executes the function and NEVER reads the function name string!
    """
    mod = ast.parse(source_code)
    fn_node = [n for n in mod.body if isinstance(n, ast.FunctionDef)][0]
    args = [a.arg for a in fn_node.args.args]
    arity = len(args)

    df = [0.0] * RICH_STATIC_DATAFLOW_DIM
    # [0..1] Arity one-hot (1-arg vs 2-arg)
    df[0] = 1.0 if arity == 1 else 0.0
    df[1] = 1.0 if arity >= 2 else 0.0

    # Determine directional p0 / p1 slots
    if arity == 1:
        p0_name = None if swap_params else args[0]
        p1_name = args[0] if swap_params else None
        t0_str = "any" if swap_params else (param_types[0] if param_types else "any")
        t1_str = (param_types[0] if param_types else "any") if swap_params else "any"
    else:
        p0_name = args[1] if swap_params else args[0]
        p1_name = args[0] if swap_params else args[1]
        t0_str = param_types[1] if (swap_params and len(param_types) >= 2) else (param_types[0] if param_types else "any")
        t1_str = param_types[0] if (swap_params and len(param_types) >= 2) else (param_types[1] if len(param_types) >= 2 else "any")

    # [2..10] Param 0 type one-hot (9 dims), [11..19] Param 1 type one-hot (9 dims), [20..28] Return type (9 dims)
    df[2 + _SIG_TYPE_TO_IDX.get(t0_str, 8)] = 2.0
    df[11 + _SIG_TYPE_TO_IDX.get(t1_str, 8)] = 2.0
    df[20 + _SIG_TYPE_TO_IDX.get(return_type, 8)] = 2.0

    dep_p0: Set[str] = {p0_name} if p0_name else set()
    dep_p1: Set[str] = {p1_name} if p1_name else set()

    def _role(node: Optional[ast.AST]) -> Tuple[float, float, float]:
        if node is None:
            return (0.0, 0.0, 0.0)
        u0, u1, cval = 0.0, 0.0, 0.0
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if sub.id in dep_p0:
                    u0 = 1.0
                if sub.id in dep_p1:
                    u1 = 1.0
            elif isinstance(sub, ast.Constant):
                if isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                    cval = math.tanh(float(sub.value) / 5.0)
                elif isinstance(sub.value, str) and sub.value:
                    cval = ((ord(sub.value[0]) % 11) - 5.0) / 5.0
        return (u0, u1, cval)

    beat_vecs: List[List[float]] = []

    def _scan_expr(expr: ast.AST, in_ret: bool = False) -> None:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.BinOp):
                l0, l1, lc = _role(sub.left)
                r0, r1, rc = _role(sub.right)
                bin_idx = {
                    ast.Add: 29, ast.Sub: 30, ast.Mult: 31, ast.Div: 32,
                    ast.FloorDiv: 33, ast.Mod: 34, ast.LShift: 35, ast.RShift: 36,
                    ast.BitAnd: 37, ast.BitOr: 38, ast.BitXor: 39,
                }.get(type(sub.op))
                if bin_idx is not None:
                    df[bin_idx] += 1.0
                if isinstance(sub.op, (ast.Sub, ast.FloorDiv, ast.Div, ast.Mod, ast.LShift, ast.RShift)):
                    df[40] += l0 - l1
                    df[41] += r0 - r1
                elif isinstance(sub.op, ast.Add):
                    df[42] += (l0 - l1) + 0.5 * (lc - rc)
                elif isinstance(sub.op, ast.Mult):
                    df[43] += rc * l0 + lc * r0
                    df[44] += rc * l1 + lc * r1
            elif isinstance(sub, ast.Compare) and sub.ops and sub.comparators:
                l0, l1, _ = _role(sub.left)
                r0, r1, _ = _role(sub.comparators[0])
                cmp_idx = {
                    ast.Eq: 45, ast.NotEq: 46, ast.Lt: 47, ast.LtE: 48,
                    ast.Gt: 49, ast.GtE: 50, ast.In: 51, ast.NotIn: 52,
                }.get(type(sub.ops[0]))
                if cmp_idx is not None:
                    df[cmp_idx] += 1.0
                df[53] += l0 - l1
                df[54] += r0 - r1
            elif isinstance(sub, ast.Subscript):
                v0, v1, _ = _role(sub.value)
                df[55] += 1.0
                df[56] += v0 - v1
                if isinstance(sub.slice, ast.Slice):
                    df[57] += 1.0
                    if sub.slice.upper is not None:
                        df[58] += 1.0
                    if sub.slice.lower is not None:
                        df[59] += 1.0
            elif isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Attribute):
                    m = sub.func.attr
                    if m in _RICH_AST_METHODS:
                        df[60 + _RICH_AST_METHODS.index(m)] += 1.5
                    rv0, rv1, _ = _role(sub.func.value)
                    df[78] += rv0 - rv1
                    if sub.args:
                        a0, a1, _ = _role(sub.args[0])
                        df[79] += a0 - a1
                elif isinstance(sub.func, ast.Name):
                    fn = sub.func.id
                    if fn in _RICH_AST_BUILTINS:
                        df[80 + _RICH_AST_BUILTINS.index(fn)] += 1.5
                    if sub.args:
                        a0, a1, _ = _role(sub.args[0])
                        df[93] += a0 - a1
        if in_ret:
            u0, u1, cv = _role(expr)
            df[94] += u0
            df[95] += u1
            df[96] += cv

    def _visit_block(stmts: Sequence[ast.stmt], depth: int = 0) -> None:
        for st in stmts:
            bv = [0.0] * RICH_BEAT_FEAT_DIM
            bv[0] = float(depth) / 2.0
            if isinstance(st, ast.Assign):
                bv[1] = 1.0
                df[97] += 1.0
                u0, u1, cv = _role(st.value)
                bv[6:9] = [u0, u1, cv]
                _scan_expr(st.value)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        if u0 > 0:
                            dep_p0.add(tgt.id)
                        if u1 > 0:
                            dep_p1.add(tgt.id)
                    elif isinstance(tgt, ast.Subscript):
                        df[98] += 1.5  # dict/list setitem
                        bv[10] = 1.0
            elif isinstance(st, ast.AugAssign):
                bv[2] = 1.0
                df[99] += 1.0
                u0, u1, cv = _role(st.value)
                bv[6:9] = [u0, u1, cv]
                _scan_expr(st.value)
                if isinstance(st.target, ast.Name):
                    if u0 > 0:
                        dep_p0.add(st.target.id)
                    if u1 > 0:
                        dep_p1.add(st.target.id)
            elif isinstance(st, ast.If):
                bv[3] = 1.0
                df[100] += 1.0
                u0, u1, cv = _role(st.test)
                bv[6:9] = [u0, u1, cv]
                _scan_expr(st.test)
            elif isinstance(st, (ast.For, ast.While)):
                bv[4] = 1.0
                df[101] += 1.5
                it_expr = st.iter if isinstance(st, ast.For) else st.test
                u0, u1, cv = _role(it_expr)
                bv[6:9] = [u0, u1, cv]
                _scan_expr(it_expr)
                if isinstance(st, ast.For) and isinstance(st.target, ast.Name):
                    if u0 > 0:
                        dep_p0.add(st.target.id)
                    if u1 > 0:
                        dep_p1.add(st.target.id)
            elif isinstance(st, ast.Return):
                bv[5] = 1.0
                df[102] += 1.0
                if st.value is not None:
                    u0, u1, cv = _role(st.value)
                    bv[6:9] = [u0, u1, cv]
                    _scan_expr(st.value, in_ret=True)
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                bv[11] = 1.0
                _scan_expr(st.value)

            # Encode beat-local method/op flags [12..27]
            expr_chk = getattr(st, "value", None) or getattr(st, "test", None) or getattr(st, "iter", None)
            if expr_chk is not None:
                for sub in ast.walk(expr_chk):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        m = sub.func.attr
                        if m in ("strip", "lower", "upper", "replace"):
                            bv[12] = 1.0
                        elif m in ("split", "join", "startswith", "endswith", "find", "count"):
                            bv[13] = 1.0
                        elif m in ("append", "extend"):
                            bv[14] = 1.0
                        elif m in ("get", "copy", "keys", "values", "items"):
                            bv[15] = 1.0
                    elif isinstance(sub, ast.Subscript):
                        bv[16] = 1.0
                        if isinstance(sub.slice, ast.Slice):
                            bv[17] = 1.0
                    elif isinstance(sub, ast.BinOp):
                        bv[18] = 1.0
                    elif isinstance(sub, ast.Compare):
                        bv[19] = 1.0

            if len(beat_vecs) < max_beats:
                beat_vecs.append(bv)

            if isinstance(st, ast.If):
                _visit_block(st.body, depth=depth + 1)
                if st.orelse:
                    df[103] += 1.0
                    _visit_block(st.orelse, depth=depth + 1)
            elif isinstance(st, (ast.For, ast.While)):
                _visit_block(st.body, depth=depth + 1)

    _visit_block(fn_node.body, depth=0)

    # Record string & numeric constant cues [104..127]
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Constant):
            if isinstance(sub.value, str):
                df[104] += 1.0
                if sub.value == " ":
                    df[105] += 1.0
                elif sub.value == "_":
                    df[106] += 1.0
                elif sub.value == "-":
                    df[107] += 1.0
                elif sub.value == "":
                    df[108] += 1.0
                elif sub.value == ":":
                    df[109] += 1.0
            elif isinstance(sub.value, int) and not isinstance(sub.value, bool):
                ci = int(sub.value)
                if 0 <= ci <= 9:
                    df[110 + ci] += 1.0

    df_scaled = [math.tanh(v / 2.0) for v in df]
    n_valid = max(1, len(beat_vecs))
    while len(beat_vecs) < max_beats:
        beat_vecs.append([0.0] * RICH_BEAT_FEAT_DIM)

    return {
        "beat_feats": beat_vecs[:max_beats],
        "beat_len": n_valid,
        "dataflow_vec": df_scaled,
    }


# ---------------------------------------------------------------------------
# 6. Universal Rich Behavioral Right Brain & Static Rich Body-AST Encoder
# ---------------------------------------------------------------------------


class RichCallSiteBehaviorRightBrain(nn.Module):
    """Universal Right Brain (`GatedDeltaNetStreamV6`) over `48-D` multi-type call-site I/O shots."""

    def __init__(
        self,
        io_feat_dim: int = RICH_IO_FEAT_DIM,
        hidden_dim: int = 160,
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
        x = self.in_proj(io_seq.float())
        h_seq = self.deltanet(x)
        h_pool = torch.cat([h_seq.mean(dim=1), h_seq[:, -1, :]], dim=-1)
        out = self.out_proj(h_pool)
        with _fp32_guard(out.device):
            return F.normalize(out.float(), p=2, dim=-1, eps=1e-6)


class RichBodyASTCartridgeEncoder(nn.Module):
    """Zero-Shot Multi-Type Body-AST Hot-Mount Cartridge Composer (`GatedDeltaNetStreamV6`)."""

    def __init__(
        self,
        beat_feat_dim: int = RICH_BEAT_FEAT_DIM,
        dataflow_dim: int = RICH_STATIC_DATAFLOW_DIM,
        hidden_dim: int = 160,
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
        x = self.beat_proj(beat_feats.float())
        h_seq = self.deltanet(x, mask=beat_mask)
        m = beat_mask.float().unsqueeze(-1)
        h_mean = (h_seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        h_df = self.df_proj(dataflow_vec.float())
        out = self.fuse_proj(torch.cat([h_mean, h_df], dim=-1))
        with _fp32_guard(out.device):
            return F.normalize(out.float(), p=2, dim=-1, eps=1e-6)


# ---------------------------------------------------------------------------
# 7. `RepoCartridgeScanner`: Automated Local Repo Discovery, 5-Shot Tuning & `.pt` IO
# ---------------------------------------------------------------------------


def encode_entries_with_rich_body_ast(
    entries: Sequence[ScannedFunctionEntry],
    ast_encoder: RichBodyASTCartridgeEncoder,
    device: torch.device,
) -> torch.Tensor:
    """Encode `M` scanned functions into `(2M, 256)` directional unit-sphere L3 rows (`0-shot`)."""
    b_feats: List[List[List[float]]] = []
    b_masks: List[List[bool]] = []
    df_vecs: List[List[float]] = []

    for entry in entries:
        for swap_flag in (False, True):
            st = extract_rich_static_ast_features(
                entry.executable_source,
                param_types=entry.param_types,
                return_type=entry.return_type,
                swap_params=swap_flag,
            )
            b_feats.append(st["beat_feats"])
            ln = int(st["beat_len"])
            b_masks.append([i < ln for i in range(RICH_MAX_BODY_BEATS)])
            df_vecs.append(st["dataflow_vec"])

    bf_t = to_device_safe(torch.tensor(b_feats, dtype=torch.float32), device)
    bm_t = to_device_safe(torch.tensor(b_masks, dtype=torch.bool), device)
    df_t = to_device_safe(torch.tensor(df_vecs, dtype=torch.float32), device)
    with torch.no_grad():
        return ast_encoder(bf_t, bm_t, df_t)


def encode_entries_with_name_only(
    entries: Sequence[ScannedFunctionEntry],
    name_encoder: NameOnlyCartridgeEncoder,
    device: torch.device,
) -> torch.Tensor:
    """Encode `M` scanned function names (`fn_01:fwd`, `fn_01:rev`, ...) into `(2M, 256)` rows."""
    dir_names: List[str] = []
    for entry in entries:
        dir_names.append(f"{entry.fn_id}:0")
        dir_names.append(f"{entry.fn_id}:1")
    with torch.no_grad():
        return name_encoder.encode_names(dir_names, device=device)


class RepoCartridgeScanner:
    """End-to-end automated Python file/directory L3 cartridge scanner & serializer."""

    def __init__(
        self,
        rb_beh: Optional[RichCallSiteBehaviorRightBrain] = None,
        ast_encoder: Optional[RichBodyASTCartridgeEncoder] = None,
        name_encoder: Optional[NameOnlyCartridgeEncoder] = None,
        device: Optional[torch.device] = None,
        slot_dim: int = UniversalAnchorSpec().slot_dim,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.slot_dim = int(slot_dim)
        self.rb_beh = (
            rb_beh.to(self.device)
            if rb_beh is not None
            else RichCallSiteBehaviorRightBrain(slot_dim=self.slot_dim).to(self.device)
        )
        self.ast_encoder = (
            ast_encoder.to(self.device)
            if ast_encoder is not None
            else RichBodyASTCartridgeEncoder(slot_dim=self.slot_dim).to(self.device)
        )
        self.name_encoder = (
            name_encoder.to(self.device)
            if name_encoder is not None
            else NameOnlyCartridgeEncoder(slot_dim=self.slot_dim).to(self.device)
        )

    @staticmethod
    def _collect_py_files(paths: Union[str, Sequence[str]]) -> List[str]:
        raw_list = [paths] if isinstance(paths, str) else list(paths)
        py_files: List[str] = []
        for p in raw_list:
            ap = os.path.abspath(p)
            if os.path.isfile(ap) and ap.endswith(".py"):
                py_files.append(ap)
            elif os.path.isdir(ap):
                for root, _, files in os.walk(ap):
                    for fn in sorted(files):
                        if fn.endswith(".py") and not fn.startswith("__"):
                            py_files.append(os.path.join(root, fn))
        return sorted(dict.fromkeys(py_files))

    def discover_and_probe(
        self,
        paths: Union[str, Sequence[str]],
        anonymize: bool = True,
        id_prefix: str = "fn",
        max_functions: Optional[int] = None,
        allowed_func_names: Optional[Set[str]] = None,
        exclude_io_fingerprints: Optional[Set[Tuple[str, ...]]] = None,
        shuffle_seed: Optional[int] = None,
        max_steps: int = 350,
    ) -> List[ScannedFunctionEntry]:
        """Scan `.py` files, filter via `validate_safe_pure_ast`, infer types & harvest probe shots."""
        py_files = self._collect_py_files(paths)
        seen_fps: Set[Tuple[str, ...]] = set(exclude_io_fingerprints) if exclude_io_fingerprints else set()
        used_symbol_names: Set[str] = set()
        raw_discovered: List[Dict[str, Any]] = []

        for fpath in py_files:
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                    src = fh.read()
                tree = ast.parse(src)
            except Exception:
                continue

            mod_consts = _extract_module_safe_constants(tree)
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                if allowed_func_names is not None and node.name not in allowed_func_names:
                    continue
                if node.name.startswith("__"):
                    continue

                # Try specializing to preferred arity (2-arg first if required<=2<=total, else 1-arg)
                n_pos = len(getattr(node.args, "posonlyargs", [])) + len(node.args.args)
                n_req = n_pos - len(node.args.defaults)
                candidate_arities = [a for a in (2, 1) if max(1, n_req) <= a <= min(2, n_pos)]
                if not candidate_arities:
                    continue

                for arity in candidate_arities:
                    norm_node = _normalize_function_to_fixed_arity(node, arity, mod_consts)
                    if norm_node is None:
                        continue
                    cand_src = ast.unparse(norm_node)
                    try:
                        validate_safe_pure_ast(cand_src)
                    except Exception:
                        continue

                    probe_info = infer_and_probe_function_signature(
                        norm_node, cand_src, norm_node.name, arity=arity, max_steps=max_steps
                    )
                    if probe_info is None:
                        continue
                    fp = probe_info["io_fingerprint"]
                    if fp in seen_fps:
                        continue
                    seen_fps.add(fp)
                    raw_discovered.append(
                        {
                            "orig_name": node.name,
                            "source_file": fpath,
                            "arity": arity,
                            "norm_node": norm_node,
                            "probe_info": probe_info,
                        }
                    )
                    break

        if shuffle_seed is not None:
            rng = random.Random(shuffle_seed)
            rng.shuffle(raw_discovered)

        if max_functions is not None:
            raw_discovered = raw_discovered[: int(max_functions)]

        entries: List[ScannedFunctionEntry] = []
        width = 3 if len(raw_discovered) >= 100 else 2
        for idx, item in enumerate(raw_discovered, start=1):
            norm_node = item["norm_node"]
            orig_name = item["orig_name"]
            pinfo = item["probe_info"]

            if anonymize:
                fn_id = f"{id_prefix}_{idx:0{width}d}"
                exec_src, _, orig_ids, docs = anonymize_function_ast(norm_node, anon_name=fn_id)
                aud = audit_anonymization(exec_src, orig_ids, docs)
                if not aud["passed"]:
                    continue
                audit_ok = True
            else:
                base_nm = orig_name if orig_name not in PYTHON_SAFE_BUILTINS_SET else f"repo_{orig_name}"
                fn_id = base_nm if base_nm not in used_symbol_names else f"{base_nm}_{idx}"
                used_symbol_names.add(fn_id)
                renamed = copy.deepcopy(norm_node)
                renamed.name = fn_id
                exec_src = ast.unparse(renamed)
                audit_ok = True

            # Double-check final executable source still passes `validate_safe_pure_ast`
            validate_safe_pure_ast(exec_src)
            cf = compile_rich_function_ast(ast.parse(exec_src).body[0], source_file=item["source_file"])
            t_hash = cf.ast_template_hash if cf is not None else str(abs(hash(exec_src)))[:16]

            entries.append(
                ScannedFunctionEntry(
                    fn_id=fn_id,
                    orig_name=orig_name,
                    source_file=item["source_file"],
                    arity=item["arity"],
                    param_types=pinfo["param_types"],
                    return_type=pinfo["return_type"],
                    is_asymmetric=pinfo["is_asymmetric"],
                    same_type_args=pinfo["same_type_args"],
                    executable_source=exec_src,
                    ast_template_hash=t_hash,
                    anonymized=anonymize,
                    anonymization_audit_passed=audit_ok,
                    support_io=pinfo["support_io"],
                    query_io=pinfo["query_io"],
                    swapped_support_io=pinfo["swapped_support_io"],
                    swapped_query_io=pinfo["swapped_query_io"],
                    io_fingerprint=pinfo["io_fingerprint"],
                )
            )

        return entries

    def build_cartridge_from_entries(
        self,
        entries: Sequence[ScannedFunctionEntry],
        anonymize: bool = True,
        finetune_steps: int = 140,
        lr: float = 0.05,
        temp: float = 0.10,
    ) -> MountedRepoCartridge:
        """Mount `entries` via 0-shot Body-AST + Frozen-Trunk 5-shot `L3` cartridge row tuning."""
        assert len(entries) > 0, "Cannot build L3 cartridge from empty entries"
        self.rb_beh.eval()
        self.ast_encoder.eval()
        self.name_encoder.eval()

        c_0shot = encode_entries_with_rich_body_ast(entries, self.ast_encoder, device=self.device)
        c_name = encode_entries_with_name_only(entries, self.name_encoder, device=self.device)

        # Build frozen-trunk behavioral support queries strictly from the 5 probe `support_io` shots!
        # Give each of the 2M directional rows multiple 3-shot/4-shot/5-shot support subsets drawn
        # EXCLUSIVELY from its 5 `support_io` examples (`0` access to `query_io`!).
        sup_seqs: List[List[List[float]]] = []
        sup_labels: List[int] = []
        subset_windows = (
            (0, 1, 2, 3, 4),
            (0, 1, 2, 3),
            (1, 2, 3, 4),
            (0, 2, 3, 4),
            (0, 1, 3, 4),
        )
        for fn_idx, entry in enumerate(entries):
            for dir_flag, shots in ((0, entry.support_io), (1, entry.swapped_support_io)):
                row_label = fn_idx * 2 + dir_flag
                full_5 = encode_rich_callsite_io_sequence(shots)
                for win in subset_windows:
                    sub_seq = [full_5[k % len(full_5)] for k in win]
                    while len(sub_seq) < NUM_SCANNER_SUPPORT_SHOTS:
                        sub_seq.append(sub_seq[-1])
                    sup_seqs.append(sub_seq[:NUM_SCANNER_SUPPORT_SHOTS])
                    sup_labels.append(row_label)

        sup_t = to_device_safe(torch.tensor(sup_seqs, dtype=torch.float32), self.device)
        lbl_t = to_device_safe(torch.tensor(sup_labels, dtype=torch.long), self.device)
        with torch.no_grad():
            q_sup = self.rb_beh(sup_t)

        c_5shot = finetune_l3_cartridge_rows_fewshot(
            init_rows=c_0shot,
            support_queries=q_sup,
            support_labels=lbl_t,
            steps=finetune_steps,
            lr=lr,
            temp=temp,
        )

        return MountedRepoCartridge(
            entries=tuple(entries),
            anonymized=bool(anonymize),
            c_l3_5shot=c_5shot.detach(),
            c_l3_0shot=c_0shot.detach(),
            c_l3_name_only=c_name.detach(),
        )

    def mount_repository(
        self,
        paths: Union[str, Sequence[str]],
        anonymize: bool = True,
        id_prefix: str = "fn",
        max_functions: Optional[int] = None,
        allowed_func_names: Optional[Set[str]] = None,
        exclude_io_fingerprints: Optional[Set[Tuple[str, ...]]] = None,
        shuffle_seed: Optional[int] = 42,
        finetune_steps: int = 140,
        lr: float = 0.05,
    ) -> MountedRepoCartridge:
        """One-call automated discovery -> typing -> sandbox probing -> frozen-trunk 5-shot mounting."""
        entries = self.discover_and_probe(
            paths=paths,
            anonymize=anonymize,
            id_prefix=id_prefix,
            max_functions=max_functions,
            allowed_func_names=allowed_func_names,
            exclude_io_fingerprints=exclude_io_fingerprints,
            shuffle_seed=shuffle_seed,
        )
        return self.build_cartridge_from_entries(
            entries=entries,
            anonymize=anonymize,
            finetune_steps=finetune_steps,
            lr=lr,
        )

    @staticmethod
    def save_cartridge(cartridge: MountedRepoCartridge, path: str) -> None:
        """Serialize a self-contained `.pt` cartridge dict compatible with `weights_only=True`."""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload: Dict[str, Any] = {
            "format_version": "code_anchor_l3_cartridge_v2b",
            "cartridge_layer": str(CartridgeLayer.L3_REPO_SYMBOL.value),
            "anonymized": bool(cartridge.anonymized),
            "slot_dim": int(cartridge.c_l3_5shot.size(-1)),
            "num_functions": int(len(cartridge.entries)),
            "c_l3_5shot": cartridge.c_l3_5shot.detach().cpu().float(),
            "c_l3_0shot": cartridge.c_l3_0shot.detach().cpu().float(),
            "c_l3_name_only": cartridge.c_l3_name_only.detach().cpu().float(),
            "entries": [
                {
                    "fn_id": str(e.fn_id),
                    "orig_name": str(e.orig_name),
                    "source_file": str(e.source_file),
                    "arity": int(e.arity),
                    "param_types": tuple(str(t) for t in e.param_types),
                    "return_type": str(e.return_type),
                    "is_asymmetric": bool(e.is_asymmetric),
                    "same_type_args": bool(e.same_type_args),
                    "executable_source": str(e.executable_source),
                    "ast_template_hash": str(e.ast_template_hash),
                    "anonymized": bool(e.anonymized),
                    "anonymization_audit_passed": bool(e.anonymization_audit_passed),
                    "support_io": tuple((tuple(a), y) for a, y in e.support_io),
                    "query_io": tuple((tuple(a), y) for a, y in e.query_io),
                    "swapped_support_io": tuple((tuple(a), y) for a, y in e.swapped_support_io),
                    "swapped_query_io": tuple((tuple(a), y) for a, y in e.swapped_query_io),
                    "io_fingerprint": tuple(str(s) for s in e.io_fingerprint),
                }
                for e in cartridge.entries
            ],
        }
        torch.save(payload, path)

    @staticmethod
    def load_cartridge(
        path: str,
        device: Optional[torch.device] = None,
    ) -> MountedRepoCartridge:
        """Load a serialized `.pt` cartridge strictly with `torch.load(..., weights_only=True)`."""
        dev = device if device is not None else torch.device("cpu")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        assert isinstance(raw, dict) and raw.get("format_version") == "code_anchor_l3_cartridge_v2b"

        entries: List[ScannedFunctionEntry] = []
        for item in raw["entries"]:
            entries.append(
                ScannedFunctionEntry(
                    fn_id=str(item["fn_id"]),
                    orig_name=str(item["orig_name"]),
                    source_file=str(item["source_file"]),
                    arity=int(item["arity"]),
                    param_types=tuple(item["param_types"]),
                    return_type=str(item["return_type"]),
                    is_asymmetric=bool(item["is_asymmetric"]),
                    same_type_args=bool(item["same_type_args"]),
                    executable_source=str(item["executable_source"]),
                    ast_template_hash=str(item["ast_template_hash"]),
                    anonymized=bool(item["anonymized"]),
                    anonymization_audit_passed=bool(item["anonymization_audit_passed"]),
                    support_io=tuple(item["support_io"]),
                    query_io=tuple(item["query_io"]),
                    swapped_support_io=tuple(item["swapped_support_io"]),
                    swapped_query_io=tuple(item["swapped_query_io"]),
                    io_fingerprint=tuple(item["io_fingerprint"]),
                )
            )

        return MountedRepoCartridge(
            entries=tuple(entries),
            anonymized=bool(raw["anonymized"]),
            c_l3_5shot=to_device_safe(raw["c_l3_5shot"].float(), dev),
            c_l3_0shot=to_device_safe(raw["c_l3_0shot"].float(), dev),
            c_l3_name_only=to_device_safe(raw["c_l3_name_only"].float(), dev),
        )

    @staticmethod
    def verify_cartridge_reload_parity(
        cartridge: MountedRepoCartridge,
        path: str,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Save, reload via `weights_only=True`, and verify `< 1e-6` tensor & metadata parity."""
        dev = device if device is not None else cartridge.c_l3_5shot.device
        RepoCartridgeScanner.save_cartridge(cartridge, path)
        reloaded = RepoCartridgeScanner.load_cartridge(path, device=dev)

        diff_5shot = float((cartridge.c_l3_5shot.to(dev) - reloaded.c_l3_5shot).abs().max().item())
        diff_0shot = float((cartridge.c_l3_0shot.to(dev) - reloaded.c_l3_0shot).abs().max().item())
        diff_name = float((cartridge.c_l3_name_only.to(dev) - reloaded.c_l3_name_only).abs().max().item())
        meta_exact = (
            reloaded.fn_ids == cartridge.fn_ids
            and reloaded.helper_sources == cartridge.helper_sources
            and reloaded.anonymized == cartridge.anonymized
        )
        max_diff = max(diff_5shot, diff_0shot, diff_name)
        return {
            "passed": (max_diff < 1e-6 and meta_exact),
            "max_abs_diff": max_diff,
            "diff_5shot": diff_5shot,
            "diff_0shot": diff_0shot,
            "diff_name_only": diff_name,
            "metadata_exact": meta_exact,
            "file_size_bytes": os.path.getsize(path),
            "reloaded_cartridge": reloaded,
        }
