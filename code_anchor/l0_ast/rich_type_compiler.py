"""Step-2B Rich-Type 4-Slot L0 Compiler, Block-Indentation Tracker, Arity Mask & `Sigma_t` Encoder.

Extends `code_anchor/l0_ast/` beyond scalar integers (`#138/#141`) to real Python engineering types
while strictly preserving `UniversalAnchorSpec` (`K_e = 4` slots x `256-D` unit sphere, `<= 20`
within-beat non-AR surface tokens, one-way `code_anchor/ -> model/` boundary, MPS/CPU FP32 safety):

  1. **Strings (`str`)**: `len(s)`, `s.strip([ch])`, `s.lower()`, `s.upper()`, `s.split([sep])`,
     `sep.join(xs)`, `s + t`, `s[i]`, `s[:k]`, `s[k:]`, `sub in s`, `s.startswith(p)`,
     `s.endswith(p)`, `s.find(sub)`, `s.count(sub)`, `s.replace(old, new)` (4-slot lossless forms
     `s.replace(a, '')`, `s.replace(a, '_')`, `s.replace(a, ' ')`, and self-update `s = s.replace(a, b)`),
     plus canonical string literals (`''`, `' '`, `'_'`, `'-'`, `','`, `'.'`, `'/'`, `':'`, `'\\n'`, `'0'`, `'a'`).
  2. **Lists / Sequences (`list`/`tuple`)**: `len(xs)`, `sum(xs)`, `min(xs)`, `max(xs)`, `sorted(xs)`,
     `xs[i]`, `xs[:k]`, `xs[k:]`, `xs + ys`, `xs.count(v)`, `acc = []`, `acc.append(v)`, `acc.extend(ys)`.
  3. **Dicts (`dict`)**: `d = {}`, `d = {k: v}`, `d[k]`, `d.get(k)`, `d.get(k, 0)`, `d.get(k, '')`,
     `return d.get(k, default)`, `d[k] = v`, `k in d`, `len(d)`, `d.copy()`, `d.keys()`, `d.values()`, `d.items()`.
  4. **Bounded `for`-Loop & Nested Block Indentation (`depth 0 / 1 / 2`)**:
     `for item in xs:`, `for i in range(n):`, `for i in range(len(xs)):` + indented body beats
     encoded explicitly via structural op prefixes (`D1@<OP>`, `D2@<OP>`) and surface indentation
     tokens (`<IND_1>`, `<IND_2>`), enabling 100% 4-slot lossless multi-line indentation round-trip
     and grammar-safe block transition masking in `L0_RICH_ARITY_MASK`.
  5. **Rich Execution-State Summary (`encode_rich_state_summary: Sigma_t -> R^256`)**:
     Encodes rich type tags (`int/float/bool/str/list/dict/None`), string length/case/emptiness/
     whitespace/first-last char hash buckets, list length/sum/min/max/sortedness, dict key-count &
     value sum, numeric magnitude/sign/parity buckets, and cross-variable containment (`in`).
"""

from __future__ import annotations

import ast
import hashlib
import io
import math
import os
import random
import re
import sysconfig
import tokenize
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.l0_ast.arity_mask import OpAritySpec, has_adjacent_string_literals
from code_anchor.l0_ast.python_ast_compiler import (
    ActiveSymbol,
    PYTHON_ALL_BUILTINS_SET,
    PYTHON_SAFE_BUILTINS,
    PYTHON_SAFE_BUILTINS_SET,
    SPECIAL_SYMBOLS,
    StatementVerification,
    TYPE_TAGS,
)
from code_anchor.probes.universal_brain_harness import to_device_safe
from code_anchor.protocol import ActiveSymbolPoolSpec, ExecutionStateDeltaSpec, SlotRole, UniversalAnchorSpec
from model.phase5_v6_reasoning_deltanet import _fp32_guard

# ---------------------------------------------------------------------------
# 1. Closed Rich L0/L1 Vocabularies (Depth-Aware Ops, Literals, Surface Tokens)
# ---------------------------------------------------------------------------

MAX_INDENT_DEPTH: int = 2
MAX_RICH_PTR_SLOTS: int = ActiveSymbolPoolSpec().max_active_symbols  # 64

RICH_BASE_OPS: Tuple[str, ...] = (
    "UNK_OP",
    "PASS_NOOP",
    "ELSE_BRANCH",
    # Scalar & general assignments
    "ASSIGN_CONST",
    "ASSIGN_VAR",
    "ASSIGN_ADD",
    "ASSIGN_SUB",
    "ASSIGN_MUL",
    "ASSIGN_DIV",
    "ASSIGN_FLOORDIV",
    "ASSIGN_MOD",
    "ASSIGN_POW",
    "ASSIGN_BITAND",
    "ASSIGN_BITOR",
    "ASSIGN_BITXOR",
    "ASSIGN_UNARY_NEG",
    "ASSIGN_UNARY_NOT",
    "ASSIGN_UNARY_INV",
    "ASSIGN_COMPARE_EQ",
    "ASSIGN_COMPARE_NE",
    "ASSIGN_COMPARE_LT",
    "ASSIGN_COMPARE_LE",
    "ASSIGN_COMPARE_GT",
    "ASSIGN_COMPARE_GE",
    "ASSIGN_COMPARE_IN",
    "ASSIGN_COMPARE_NOTIN",
    "ASSIGN_COMPARE_IS",
    "ASSIGN_COMPARE_ISNOT",
    # Indexing & slicing (`str`, `list`, `tuple`, `dict`)
    "ASSIGN_SUBSCRIPT",
    "ASSIGN_SLICE_PREFIX",
    "ASSIGN_SLICE_SUFFIX",
    # String & container methods (`str`, `list`, `dict`)
    "ASSIGN_METH_STRIP",
    "ASSIGN_METH_LOWER",
    "ASSIGN_METH_UPPER",
    "ASSIGN_METH_SPLIT",
    "ASSIGN_METH_JOIN",
    "ASSIGN_METH_STARTSWITH",
    "ASSIGN_METH_ENDSWITH",
    "ASSIGN_METH_FIND",
    "ASSIGN_METH_COUNT",
    "ASSIGN_STR_REPLACE_EMPTY",
    "ASSIGN_STR_REPLACE_UNDER",
    "ASSIGN_STR_REPLACE_DASH",
    "ASSIGN_STR_REPLACE_SPACE",
    "SELF_STR_REPLACE",
    # List / Tuple construction & mutation
    "ASSIGN_LIST",
    "ASSIGN_TUPLE",
    "EXPR_LIST_APPEND",
    "EXPR_LIST_EXTEND",
    # Dict construction, lookup & mutation
    "ASSIGN_DICT_EMPTY",
    "ASSIGN_DICT_1",
    "DICT_SETITEM",
    "ASSIGN_DICT_GET_NONE",
    "ASSIGN_DICT_GET_ZERO",
    "ASSIGN_DICT_GET_EMPTY_STR",
    "ASSIGN_METH_COPY",
    "ASSIGN_METH_KEYS",
    "ASSIGN_METH_VALUES",
    "ASSIGN_METH_ITEMS",
    # Augmented assignments
    "AUG_ADD",
    "AUG_SUB",
    "AUG_MUL",
    "AUG_FLOORDIV",
    "AUG_MOD",
    "AUG_BITOR",
    "AUG_BITAND",
    # Calls & lossless 2-arg builtins
    "ASSIGN_CALL_0",
    "ASSIGN_CALL_1",
    "ASSIGN_CALL_2",
    "ASSIGN_MAX_2",
    "ASSIGN_MIN_2",
    "ASSIGN_ISINSTANCE",
    "EXPR_CALL_0",
    "EXPR_CALL_1",
    # Conditional & bounded loop headers
    "IF_TRUTHY",
    "IF_NOT",
    "IF_EQ",
    "IF_NE",
    "IF_LT",
    "IF_LE",
    "IF_GT",
    "IF_GE",
    "IF_IN",
    "IF_NOTIN",
    "IF_IS",
    "IF_ISNOT",
    "IF_STARTSWITH",
    "IF_ENDSWITH",
    "IF_ISINSTANCE",
    "FOR_ITER",
    "FOR_RANGE_1",
    "FOR_RANGE_LEN",
    # Returns
    "RETURN_NONE",
    "RETURN_VAL",
    "RETURN_ADD",
    "RETURN_SUB",
    "RETURN_MUL",
    "RETURN_FLOORDIV",
    "RETURN_MOD",
    "RETURN_COMPARE_EQ",
    "RETURN_COMPARE_NE",
    "RETURN_COMPARE_LT",
    "RETURN_COMPARE_LE",
    "RETURN_COMPARE_GT",
    "RETURN_COMPARE_GE",
    "RETURN_COMPARE_IN",
    "RETURN_UNARY_NEG",
    "RETURN_UNARY_NOT",
    "RETURN_SUBSCRIPT",
    "RETURN_SLICE_PREFIX",
    "RETURN_SLICE_SUFFIX",
    "RETURN_DICT_GET",
    "RETURN_METH_STRIP",
    "RETURN_METH_LOWER",
    "RETURN_METH_UPPER",
    "RETURN_CALL_0",
    "RETURN_CALL_1",
    "RETURN_MAX_2",
    "RETURN_MIN_2",
)

_HEADER_BASE_OPS: Set[str] = {
    op
    for op in RICH_BASE_OPS
    if op.startswith(("IF_", "FOR_")) or op == "ELSE_BRANCH"
}


def make_indented_op(base_op: str, indent_level: int) -> str:
    """Attach explicit block-indentation tag `D1@` / `D2@` for indented beats."""
    if base_op == "UNK_OP" or indent_level <= 0:
        return base_op
    return f"D{indent_level}@{base_op}"


def split_indented_op(op_kind: str) -> Tuple[int, str]:
    """Split `D{k}@<BASE_OP>` into `(indent_level, base_op)`."""
    if len(op_kind) > 3 and op_kind[0] == "D" and op_kind[2] == "@" and op_kind[1].isdigit():
        return int(op_kind[1]), op_kind[3:]
    return 0, op_kind


def is_header_op(op_kind: str) -> bool:
    """Return True if `op_kind` opens an indented Python block (`if ...:`, `for ...:`, `else:`)."""
    _, base = split_indented_op(op_kind)
    return base in _HEADER_BASE_OPS


def _build_rich_op_vocab() -> Tuple[str, ...]:
    ops: List[str] = list(RICH_BASE_OPS)
    # Depth 1 allows all non-UNK ops (including nested `if`, `else`, `for`)
    for op in RICH_BASE_OPS:
        if op != "UNK_OP":
            ops.append(make_indented_op(op, 1))
    # Depth 2 allows all non-header body ops (caps max block nesting cleanly at depth 2)
    for op in RICH_BASE_OPS:
        if op != "UNK_OP" and op not in _HEADER_BASE_OPS:
            ops.append(make_indented_op(op, 2))
    assert len(ops) <= 512, f"Cross-polytope 256-D orthonormal budget exceeded: {len(ops)}"
    return tuple(ops)


RICH_OP_VOCAB: Tuple[str, ...] = _build_rich_op_vocab()
RICH_OP_TO_ID: Dict[str, int] = {op: idx for idx, op in enumerate(RICH_OP_VOCAB)}
NUM_RICH_OP_ANCHORS: int = len(RICH_OP_VOCAB)

# Canonical rich string, numeric, boolean, and container literals
CANONICAL_STR_LITERAL_MAP: Tuple[Tuple[str, str], ...] = (
    ("LIT:''", "''"),
    ("LIT:' '", "' '"),
    ("LIT:'_'", "'_'"),
    ("LIT:'-'", "'-'"),
    ("LIT:','", "','"),
    ("LIT:'.'", "'.'"),
    ("LIT:'/'", "'/'"),
    ("LIT:':'", "':'"),
    ("LIT:'\\n'", "'\\n'"),
    ("LIT:'0'", "'0'"),
    ("LIT:'a'", "'a'"),
)
_STR_VAL_TO_LIT_SYM: Dict[str, str] = {
    ast.literal_eval(code_repr): sym for sym, code_repr in CANONICAL_STR_LITERAL_MAP
}
_LIT_SYM_TO_STR_CODE: Dict[str, str] = dict(CANONICAL_STR_LITERAL_MAP)

CANONICAL_INT_VALUES: Tuple[int, ...] = (
    -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 32, 64, 100,
)

L1_RICH_CANONICAL_LITERALS: Tuple[str, ...] = (
    tuple(f"LIT:{v}" for v in CANONICAL_INT_VALUES)
    + ("LIT:True", "LIT:False", "LIT:None")
    + tuple(sym for sym, _ in CANONICAL_STR_LITERAL_MAP)
    + ("LIT:[]", "LIT:{}", "LIT:<INT>", "LIT:<FLOAT>", "LIT:<STR>")
)

L1_RICH_STATIC_SYMBOLS: Tuple[str, ...] = (
    SPECIAL_SYMBOLS + PYTHON_SAFE_BUILTINS + L1_RICH_CANONICAL_LITERALS
)
L1_RICH_SYM_TO_ID: Dict[str, int] = {s: i for i, s in enumerate(L1_RICH_STATIC_SYMBOLS)}
L1_RICH_SYM_COUNT: int = len(L1_RICH_STATIC_SYMBOLS)
NUM_RICH_SYM_ANCHORS: int = L1_RICH_SYM_COUNT + MAX_RICH_PTR_SLOTS

RICH_NONE_SYM_ID: int = L1_RICH_SYM_TO_ID["<NONE>"]
RICH_RET_SYM_ID: int = L1_RICH_SYM_TO_ID["<RET>"]
RICH_BRANCH_SYM_ID: int = L1_RICH_SYM_TO_ID["<BRANCH>"]
RICH_FRESH_SYM_ID: int = L1_RICH_SYM_TO_ID["<FRESH_VAR>"]
RICH_UNK_SYM_ID: int = L1_RICH_SYM_TO_ID["<UNK_SYM>"]

RICH_METHOD_TOKENS: Tuple[str, ...] = (
    "strip",
    "lower",
    "upper",
    "split",
    "join",
    "startswith",
    "endswith",
    "find",
    "count",
    "replace",
    "append",
    "extend",
    "get",
    "copy",
    "keys",
    "values",
    "items",
)

_RICH_SYNTAX_BASE_TOKENS: Tuple[str, ...] = (
    (
        "<PAD>",
        "<EOS>",
        "<UNK>",
        "<IND_1>",
        "<IND_2>",
        "<FRESH_LHS>",
        "<GHOST_VAR>",
        "=",
        "+=",
        "-=",
        "*=",
        "//=",
        "%=",
        "|=",
        "&=",
        "+",
        "-",
        "*",
        "/",
        "//",
        "%",
        "**",
        "&",
        "|",
        "^",
        "~",
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        ",",
        ":",
        ".",
        "if",
        "else",
        "for",
        "in",
        "not",
        "is",
        "return",
        "pass",
        "and",
        "or",
        "None",
        "True",
        "False",
    )
    + tuple(str(v) for v in CANONICAL_INT_VALUES if v >= 0)
    + tuple(code_repr for _, code_repr in CANONICAL_STR_LITERAL_MAP)
    + ("<LIT_INT>", "<LIT_FLOAT>", "<LIT_STR>")
    + tuple(b for b in PYTHON_SAFE_BUILTINS if b not in ("True", "False", "None"))
    + RICH_METHOD_TOKENS
)

RICH_SYNTAX_TOKEN_VOCAB: Tuple[str, ...] = _RICH_SYNTAX_BASE_TOKENS + tuple(
    f"<PTR_{i}>" for i in range(MAX_RICH_PTR_SLOTS)
)
RICH_SYNTAX_TOK_TO_ID: Dict[str, int] = {tok: i for i, tok in enumerate(RICH_SYNTAX_TOKEN_VOCAB)}
RICH_SYNTAX_ID_TO_TOK: Tuple[str, ...] = RICH_SYNTAX_TOKEN_VOCAB

RICH_PAD_TOK_ID: int = RICH_SYNTAX_TOK_TO_ID["<PAD>"]
RICH_EOS_TOK_ID: int = RICH_SYNTAX_TOK_TO_ID["<EOS>"]
RICH_UNK_TOK_ID: int = RICH_SYNTAX_TOK_TO_ID["<UNK>"]
RICH_IND1_TOK_ID: int = RICH_SYNTAX_TOK_TO_ID["<IND_1>"]
RICH_IND2_TOK_ID: int = RICH_SYNTAX_TOK_TO_ID["<IND_2>"]

_RICH_BINOP_MAP: Dict[type, Tuple[str, str]] = {
    ast.Add: ("ADD", "+"),
    ast.Sub: ("SUB", "-"),
    ast.Mult: ("MUL", "*"),
    ast.Div: ("DIV", "/"),
    ast.FloorDiv: ("FLOORDIV", "//"),
    ast.Mod: ("MOD", "%"),
    ast.Pow: ("POW", "**"),
    ast.BitAnd: ("BITAND", "&"),
    ast.BitOr: ("BITOR", "|"),
    ast.BitXor: ("BITXOR", "^"),
}

_RICH_CMPOP_MAP: Dict[type, Tuple[str, str]] = {
    ast.Eq: ("EQ", "=="),
    ast.NotEq: ("NE", "!="),
    ast.Lt: ("LT", "<"),
    ast.LtE: ("LE", "<="),
    ast.Gt: ("GT", ">"),
    ast.GtE: ("GE", ">="),
    ast.In: ("IN", "in"),
    ast.NotIn: ("NOTIN", "not in"),
    ast.Is: ("IS", "is"),
    ast.IsNot: ("ISNOT", "is not"),
}

_RICH_UNARYOP_MAP: Dict[type, Tuple[str, str]] = {
    ast.USub: ("UNARY_NEG", "-"),
    ast.Not: ("UNARY_NOT", "not "),
    ast.Invert: ("UNARY_INV", "~"),
}


# ---------------------------------------------------------------------------
# 2. Rich Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RichStatementBeatFrame:
    """Single rich-type statement beat compiled into the Universal 4-Slot Anchor Frame."""

    beat_idx: int
    indent_level: int
    op_kind: str
    base_op: str
    target_lhs: str
    arg0_callee: str
    arg1_args_ctrl: str
    extra_meta: Tuple[str, ...]
    raw_code: str
    canonical_code: str
    indented_code: str
    surface_tokens: Tuple[str, ...]
    active_scope_before: Tuple[ActiveSymbol, ...]
    active_scope_after: Tuple[ActiveSymbol, ...]
    rich_category: str  # "str" | "list" | "dict" | "loop_or_block" | "scalar_or_call"
    slot_roles: Tuple[SlotRole, ...] = UniversalAnchorSpec().slot_order

    def as_slot_tuple(self) -> Tuple[str, str, str, str]:
        return (self.op_kind, self.target_lhs, self.arg0_callee, self.arg1_args_ctrl)


@dataclass(frozen=True)
class RichCompiledFunction:
    """A Python function compiled into depth-aware 4-slot rich statement beats."""

    source_file: str
    func_name: str
    params: Tuple[str, ...]
    beats: Tuple[RichStatementBeatFrame, ...]
    module_globals: Tuple[str, ...]
    ast_template_hash: str
    is_full_body_lossless: bool


# ---------------------------------------------------------------------------
# 3. Atomic Extraction, Rich Type Inference & Deterministic 4-Slot Rendering
# ---------------------------------------------------------------------------


def canonical_rich_literal_symbol(val: Any) -> str:
    if val is None:
        return "LIT:None"
    if isinstance(val, bool):
        return f"LIT:{val}"
    if isinstance(val, int):
        cand = f"LIT:{val}"
        return cand if cand in L1_RICH_SYM_TO_ID else "LIT:<INT>"
    if isinstance(val, float):
        return "LIT:<FLOAT>"
    if isinstance(val, str):
        if val in _STR_VAL_TO_LIT_SYM:
            return _STR_VAL_TO_LIT_SYM[val]
        return "LIT:<STR>"
    return "<UNK_SYM>"


def rich_literal_to_code(sym: str) -> str:
    if not sym.startswith("LIT:"):
        return sym
    if sym in _LIT_SYM_TO_STR_CODE:
        return _LIT_SYM_TO_STR_CODE[sym]
    body = sym[4:]
    if body == "<INT>":
        return "0"
    if body == "<FLOAT>":
        return "0.0"
    if body == "<STR>":
        return "'s'"
    return body


def _extract_rich_atomic(node: Optional[ast.AST]) -> Optional[Tuple[str, str]]:
    """Extract `(symbol_str, type_tag)` if `node` is an atomic operand."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id, "ANY"
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None:
            return "LIT:None", "NONE"
        if isinstance(v, bool):
            return f"LIT:{v}", "BOOL"
        if isinstance(v, int):
            return canonical_rich_literal_symbol(v), "INT"
        if isinstance(v, float):
            return canonical_rich_literal_symbol(v), "FLOAT"
        if isinstance(v, str) and len(v) <= 32:
            return canonical_rich_literal_symbol(v), "STR"
        return None
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        return canonical_rich_literal_symbol(-int(node.operand.value)), "INT"
    if isinstance(node, ast.List) and len(node.elts) == 0:
        return "LIT:[]", "LIST"
    if isinstance(node, ast.Dict) and len(node.keys) == 0:
        return "LIT:{}", "DICT"
    return None


def _infer_rich_expr_type(expr: Optional[ast.AST], scope_types: Dict[str, str]) -> str:
    if expr is None:
        return "NONE"
    if isinstance(expr, ast.Constant):
        v = expr.value
        if v is None:
            return "NONE"
        if isinstance(v, bool):
            return "BOOL"
        if isinstance(v, int):
            return "INT"
        if isinstance(v, float):
            return "FLOAT"
        if isinstance(v, str):
            return "STR"
    if isinstance(expr, ast.Name):
        return scope_types.get(expr.id, "ANY")
    if isinstance(expr, ast.Compare):
        return "BOOL"
    if isinstance(expr, ast.List):
        return "LIST"
    if isinstance(expr, ast.Tuple):
        return "TUPLE"
    if isinstance(expr, ast.Dict):
        return "DICT"
    if isinstance(expr, ast.Subscript):
        vt = _infer_rich_expr_type(expr.value, scope_types)
        if isinstance(expr.slice, ast.Slice):
            return vt if vt in ("STR", "LIST", "TUPLE") else "ANY"
        if vt == "STR":
            return "STR"
        return "ANY"
    if isinstance(expr, ast.BinOp):
        lt = _infer_rich_expr_type(expr.left, scope_types)
        rt = _infer_rich_expr_type(expr.right, scope_types)
        if isinstance(expr.op, ast.Div):
            return "FLOAT"
        if isinstance(expr.op, ast.Add):
            if "STR" in (lt, rt):
                return "STR"
            if "LIST" in (lt, rt):
                return "LIST"
        if lt == "INT" and rt == "INT":
            return "INT"
        if "FLOAT" in (lt, rt):
            return "FLOAT"
        return lt if lt != "ANY" else rt
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name):
            fn = expr.func.id
            if fn in ("len", "int", "ord", "sum"):
                return "INT"
            if fn == "float":
                return "FLOAT"
            if fn in ("bool", "any", "all", "isinstance"):
                return "BOOL"
            if fn in ("str", "chr"):
                return "STR"
            if fn in ("list", "sorted", "range"):
                return "LIST"
            if fn in ("tuple", "divmod"):
                return "TUPLE"
            if fn == "dict":
                return "DICT"
        elif isinstance(expr.func, ast.Attribute):
            attr = expr.func.attr
            if attr in ("strip", "lower", "upper", "join", "replace"):
                return "STR"
            if attr == "split":
                return "LIST"
            if attr in ("startswith", "endswith"):
                return "BOOL"
            if attr in ("find", "count"):
                return "INT"
            if attr == "copy":
                return _infer_rich_expr_type(expr.func.value, scope_types)
    return "ANY"


def classify_rich_op_category(op_kind: str) -> str:
    """Categorize a compiled beat op for transparent real-corpus & synthesis breakdowns."""
    indent, base = split_indented_op(op_kind)
    if base.startswith("FOR_") or base == "ELSE_BRANCH" or indent > 0:
        if any(
            tag in base
            for tag in ("METH_STRIP", "METH_LOWER", "METH_UPPER", "METH_SPLIT", "METH_JOIN", "STARTSWITH", "ENDSWITH", "FIND", "STR_REPLACE")
        ):
            return "str"
        if any(tag in base for tag in ("LIST", "TUPLE", "SLICE")):
            return "list"
        if "DICT" in base or base in ("ASSIGN_METH_KEYS", "ASSIGN_METH_VALUES", "ASSIGN_METH_ITEMS"):
            return "dict"
        return "loop_or_block"
    if any(
        tag in base
        for tag in ("METH_STRIP", "METH_LOWER", "METH_UPPER", "METH_SPLIT", "METH_JOIN", "STARTSWITH", "ENDSWITH", "FIND", "STR_REPLACE")
    ):
        return "str"
    if any(tag in base for tag in ("LIST", "TUPLE", "SLICE", "METH_COUNT")):
        return "list"
    if "DICT" in base or base in ("ASSIGN_METH_COPY", "ASSIGN_METH_KEYS", "ASSIGN_METH_VALUES", "ASSIGN_METH_ITEMS"):
        return "dict"
    return "scalar_or_call"


def render_rich_beat_from_slots(
    op_kind: str,
    target_lhs: str,
    arg0_callee: str,
    arg1_args_ctrl: str,
    extra_meta: Sequence[str] = (),
) -> str:
    """Deterministically render a 4-slot rich frame into unindented single-line Python code.

    Note: Block indentation (`indent_level * 4` spaces) is tracked explicitly via `op_kind`'s
    `D1@`/`D2@` structural prefix and applied by `render_indented_rich_beat` /
    `assemble_rich_function_source`.
    """
    _, base = split_indented_op(op_kind)
    lhs = target_lhs if target_lhs not in SPECIAL_SYMBOLS else "tmp_v"
    s1_val = rich_literal_to_code(target_lhs) if target_lhs not in SPECIAL_SYMBOLS else "0"
    a0 = rich_literal_to_code(arg0_callee) if arg0_callee not in SPECIAL_SYMBOLS else "0"
    a1 = rich_literal_to_code(arg1_args_ctrl) if arg1_args_ctrl not in SPECIAL_SYMBOLS else "0"

    if base in ("PASS_NOOP", "UNK_OP"):
        return "pass"
    if base == "ELSE_BRANCH":
        return "else:"

    if base in ("ASSIGN_CONST", "ASSIGN_VAR"):
        return f"{lhs} = {a0}"
    if base == "ASSIGN_DICT_EMPTY":
        return f"{lhs} = {{}}"
    if base == "ASSIGN_DICT_1":
        return f"{lhs} = {{{a0}: {a1}}}"
    if base == "DICT_SETITEM":
        return f"{lhs}[{a0}] = {a1}"
    if base == "ASSIGN_DICT_GET_NONE":
        return f"{lhs} = {a0}.get({a1})"
    if base == "ASSIGN_DICT_GET_ZERO":
        return f"{lhs} = {a0}.get({a1}, 0)"
    if base == "ASSIGN_DICT_GET_EMPTY_STR":
        return f"{lhs} = {a0}.get({a1}, '')"

    if base == "ASSIGN_LIST":
        if arg0_callee == "<NONE>":
            return f"{lhs} = []"
        if arg1_args_ctrl == "<NONE>":
            return f"{lhs} = [{a0}]"
        return f"{lhs} = [{a0}, {a1}]"
    if base == "ASSIGN_TUPLE":
        if arg0_callee == "<NONE>":
            return f"{lhs} = ()"
        if arg1_args_ctrl == "<NONE>":
            return f"{lhs} = ({a0},)"
        return f"{lhs} = ({a0}, {a1})"
    if base == "EXPR_LIST_APPEND":
        obj = arg0_callee if arg0_callee not in SPECIAL_SYMBOLS and not arg0_callee.startswith("LIT:") else "tmp_v"
        return f"{obj}.append({a1})"
    if base == "EXPR_LIST_EXTEND":
        obj = arg0_callee if arg0_callee not in SPECIAL_SYMBOLS and not arg0_callee.startswith("LIT:") else "tmp_v"
        return f"{obj}.extend({a1})"

    if base == "ASSIGN_SUBSCRIPT":
        return f"{lhs} = {a0}[{a1}]"
    if base == "ASSIGN_SLICE_PREFIX":
        return f"{lhs} = {a0}[:{a1}]"
    if base == "ASSIGN_SLICE_SUFFIX":
        return f"{lhs} = {a0}[{a1}:]"

    # String & container methods
    if base == "ASSIGN_METH_STRIP":
        return f"{lhs} = {a0}.strip()" if arg1_args_ctrl == "<NONE>" else f"{lhs} = {a0}.strip({a1})"
    if base == "ASSIGN_METH_LOWER":
        return f"{lhs} = {a0}.lower()"
    if base == "ASSIGN_METH_UPPER":
        return f"{lhs} = {a0}.upper()"
    if base == "ASSIGN_METH_SPLIT":
        return f"{lhs} = {a0}.split()" if arg1_args_ctrl == "<NONE>" else f"{lhs} = {a0}.split({a1})"
    if base == "ASSIGN_METH_JOIN":
        return f"{lhs} = {a0}.join({a1})"
    if base == "ASSIGN_METH_STARTSWITH":
        return f"{lhs} = {a0}.startswith({a1})"
    if base == "ASSIGN_METH_ENDSWITH":
        return f"{lhs} = {a0}.endswith({a1})"
    if base == "ASSIGN_METH_FIND":
        return f"{lhs} = {a0}.find({a1})"
    if base == "ASSIGN_METH_COUNT":
        return f"{lhs} = {a0}.count({a1})"
    if base == "ASSIGN_STR_REPLACE_EMPTY":
        return f"{lhs} = {a0}.replace({a1}, '')"
    if base == "ASSIGN_STR_REPLACE_UNDER":
        return f"{lhs} = {a0}.replace({a1}, '_')"
    if base == "ASSIGN_STR_REPLACE_DASH":
        return f"{lhs} = {a0}.replace({a1}, '-')"
    if base == "ASSIGN_STR_REPLACE_SPACE":
        return f"{lhs} = {a0}.replace({a1}, ' ')"
    if base == "SELF_STR_REPLACE":
        return f"{lhs} = {lhs}.replace({a0}, {a1})"

    if base == "ASSIGN_METH_COPY":
        return f"{lhs} = {a0}.copy()"
    if base == "ASSIGN_METH_KEYS":
        return f"{lhs} = {a0}.keys()"
    if base == "ASSIGN_METH_VALUES":
        return f"{lhs} = {a0}.values()"
    if base == "ASSIGN_METH_ITEMS":
        return f"{lhs} = {a0}.items()"

    # Binary Assign / AugAssign / Return ops
    for _, (name, sym) in _RICH_BINOP_MAP.items():
        if base == f"ASSIGN_{name}":
            return f"{lhs} = {a0} {sym} {a1}"
        if base == f"AUG_{name}":
            rhs = a1 if arg1_args_ctrl != "<NONE>" else a0
            return f"{lhs} {sym}= {rhs}"
        if base == f"RETURN_{name}":
            return f"return {a0} {sym} {a1}"

    # Unary Assign / Return ops
    for _, (name, sym) in _RICH_UNARYOP_MAP.items():
        if base == f"ASSIGN_{name}":
            if sym == "-" and a0.startswith("-"):
                return f"{lhs} = -({a0})"
            return f"{lhs} = {sym}{a0}"
        if base == f"RETURN_{name}":
            if sym == "-" and a0.startswith("-"):
                return f"return -({a0})"
            return f"return {sym}{a0}"

    # Compare Assign / If / Return ops
    for _, (name, sym) in _RICH_CMPOP_MAP.items():
        if base == f"ASSIGN_COMPARE_{name}":
            return f"{lhs} = {a0} {sym} {a1}"
        if base == f"IF_{name}":
            return f"if {a0} {sym} {a1}:"
        if base == f"RETURN_COMPARE_{name}":
            return f"return {a0} {sym} {a1}"

    # Headers & loops
    if base == "IF_TRUTHY":
        return f"if {a0}:"
    if base == "IF_NOT":
        return f"if not {a0}:"
    if base == "IF_STARTSWITH":
        return f"if {a0}.startswith({a1}):"
    if base == "IF_ENDSWITH":
        return f"if {a0}.endswith({a1}):"
    if base == "IF_ISINSTANCE":
        return f"if isinstance({a0}, {a1}):"
    if base == "FOR_ITER":
        return f"for {lhs} in {a0}:"
    if base == "FOR_RANGE_1":
        return f"for {lhs} in range({a0}):"
    if base == "FOR_RANGE_LEN":
        return f"for {lhs} in range(len({a0})):"

    # Calls & lossless 2-arg builtins
    if base == "ASSIGN_CALL_0":
        return f"{lhs} = {a0}()"
    if base == "ASSIGN_CALL_1":
        return f"{lhs} = {a0}({a1})"
    if base == "ASSIGN_CALL_2":
        a2 = rich_literal_to_code(extra_meta[0]) if extra_meta else a1
        return f"{lhs} = {a0}({a1}, {a2})"
    if base == "ASSIGN_MAX_2":
        return f"{lhs} = max({a0}, {a1})"
    if base == "ASSIGN_MIN_2":
        return f"{lhs} = min({a0}, {a1})"
    if base == "ASSIGN_ISINSTANCE":
        return f"{lhs} = isinstance({a0}, {a1})"
    if base == "EXPR_CALL_0":
        return f"{a0}()"
    if base == "EXPR_CALL_1":
        return f"{a0}({a1})"

    # Returns
    if base == "RETURN_NONE":
        return "return None"
    if base == "RETURN_VAL":
        return f"return {a0}"
    if base == "RETURN_SUBSCRIPT":
        return f"return {a0}[{a1}]"
    if base == "RETURN_SLICE_PREFIX":
        return f"return {a0}[:{a1}]"
    if base == "RETURN_SLICE_SUFFIX":
        return f"return {a0}[{a1}:]"
    if base == "RETURN_DICT_GET":
        return f"return {a0}.get({a1}, {s1_val})"
    if base == "RETURN_METH_STRIP":
        return f"return {a0}.strip()"
    if base == "RETURN_METH_LOWER":
        return f"return {a0}.lower()"
    if base == "RETURN_METH_UPPER":
        return f"return {a0}.upper()"
    if base == "RETURN_CALL_0":
        return f"return {a0}()"
    if base == "RETURN_CALL_1":
        return f"return {a0}({a1})"
    if base == "RETURN_MAX_2":
        return f"return max({a0}, {a1})"
    if base == "RETURN_MIN_2":
        return f"return min({a0}, {a1})"

    return "pass"


def render_indented_rich_beat(
    op_kind: str,
    target_lhs: str,
    arg0_callee: str,
    arg1_args_ctrl: str,
    extra_meta: Sequence[str] = (),
) -> str:
    """Render a 4-slot rich frame with its exact structural indentation prefix (`'    ' * depth`)."""
    indent, _ = split_indented_op(op_kind)
    stmt = render_rich_beat_from_slots(op_kind, target_lhs, arg0_callee, arg1_args_ctrl, extra_meta)
    return ("    " * indent) + stmt


# ---------------------------------------------------------------------------
# 4. Single-Statement Rich AST -> 4-Slot Compiler
# ---------------------------------------------------------------------------


def _compile_rich_call_rhs(
    call: ast.Call,
    lhs: Optional[str],
    is_return: bool,
    inferred_ty: str,
) -> Optional[Tuple[str, str, str, str, Tuple[str, ...], Optional[Tuple[str, str]]]]:
    """Compile function or method `ast.Call` into lossless 4-slot op tuples."""
    if call.keywords or len(call.args) > 2:
        return None
    args_ex = [_extract_rich_atomic(a) for a in call.args]
    if any(a is None for a in args_ex):
        return None
    arg_syms = [a[0] for a in args_ex if a is not None]

    # Case A: Direct function call `f(...)`
    if isinstance(call.func, ast.Name):
        fn = call.func.id
        bound = (lhs, inferred_ty) if (lhs is not None and not is_return) else None
        if len(arg_syms) == 2:
            if fn == "max":
                op = "RETURN_MAX_2" if is_return else ("ASSIGN_MAX_2" if lhs else None)
                if op:
                    return (op, "<RET>" if is_return else lhs, arg_syms[0], arg_syms[1], (), bound)  # type: ignore[arg-type]
            if fn == "min":
                op = "RETURN_MIN_2" if is_return else ("ASSIGN_MIN_2" if lhs else None)
                if op:
                    return (op, "<RET>" if is_return else lhs, arg_syms[0], arg_syms[1], (), bound)  # type: ignore[arg-type]
            if fn == "isinstance" and not is_return and lhs is not None:
                return ("ASSIGN_ISINSTANCE", lhs, arg_syms[0], arg_syms[1], (), (lhs, "BOOL"))
            if not is_return and lhs is not None:
                return ("ASSIGN_CALL_2", lhs, fn, arg_syms[0], (arg_syms[1],), bound)
            return None
        if len(arg_syms) == 0:
            if is_return:
                return ("RETURN_CALL_0", "<RET>", fn, "<NONE>", (), None)
            if lhs is not None:
                return ("ASSIGN_CALL_0", lhs, fn, "<NONE>", (), bound)
            return ("EXPR_CALL_0", "<NONE>", fn, "<NONE>", (), None)
        # len == 1
        if is_return:
            return ("RETURN_CALL_1", "<RET>", fn, arg_syms[0], (), None)
        if lhs is not None:
            return ("ASSIGN_CALL_1", lhs, fn, arg_syms[0], (), bound)
        return ("EXPR_CALL_1", "<NONE>", fn, arg_syms[0], (), None)

    # Case B: Method call `obj.method(...)`
    if isinstance(call.func, ast.Attribute):
        recv = _extract_rich_atomic(call.func.value)
        if recv is None:
            return None
        r_sym, _ = recv
        m = call.func.attr
        bound = (lhs, inferred_ty) if (lhs is not None and not is_return) else None

        if is_return:
            if len(arg_syms) == 0:
                if m == "strip":
                    return ("RETURN_METH_STRIP", "<RET>", r_sym, "<NONE>", (), None)
                if m == "lower":
                    return ("RETURN_METH_LOWER", "<RET>", r_sym, "<NONE>", (), None)
                if m == "upper":
                    return ("RETURN_METH_UPPER", "<RET>", r_sym, "<NONE>", (), None)
            if m == "get" and len(arg_syms) == 2:
                return ("RETURN_DICT_GET", arg_syms[1], r_sym, arg_syms[0], (), None)
            if m == "get" and len(arg_syms) == 1:
                return ("RETURN_DICT_GET", "LIT:None", r_sym, arg_syms[0], (), None)
            return None

        if lhs is None:
            # Expression statement method call: `acc.append(v)` / `acc.extend(ys)`
            if isinstance(call.func.value, ast.Name) and len(arg_syms) == 1:
                if m == "append":
                    return ("EXPR_LIST_APPEND", "<NONE>", r_sym, arg_syms[0], (), None)
                if m == "extend":
                    return ("EXPR_LIST_EXTEND", "<NONE>", r_sym, arg_syms[0], (), None)
            return None

        # Assignment method call: `lhs = obj.method(...)`
        if m == "strip" and len(arg_syms) <= 1:
            a1 = arg_syms[0] if arg_syms else "<NONE>"
            return ("ASSIGN_METH_STRIP", lhs, r_sym, a1, (), (lhs, "STR"))
        if m == "lower" and len(arg_syms) == 0:
            return ("ASSIGN_METH_LOWER", lhs, r_sym, "<NONE>", (), (lhs, "STR"))
        if m == "upper" and len(arg_syms) == 0:
            return ("ASSIGN_METH_UPPER", lhs, r_sym, "<NONE>", (), (lhs, "STR"))
        if m == "split" and len(arg_syms) <= 1:
            a1 = arg_syms[0] if arg_syms else "<NONE>"
            return ("ASSIGN_METH_SPLIT", lhs, r_sym, a1, (), (lhs, "LIST"))
        if m == "join" and len(arg_syms) == 1:
            return ("ASSIGN_METH_JOIN", lhs, r_sym, arg_syms[0], (), (lhs, "STR"))
        if m == "startswith" and len(arg_syms) == 1:
            return ("ASSIGN_METH_STARTSWITH", lhs, r_sym, arg_syms[0], (), (lhs, "BOOL"))
        if m == "endswith" and len(arg_syms) == 1:
            return ("ASSIGN_METH_ENDSWITH", lhs, r_sym, arg_syms[0], (), (lhs, "BOOL"))
        if m == "find" and len(arg_syms) == 1:
            return ("ASSIGN_METH_FIND", lhs, r_sym, arg_syms[0], (), (lhs, "INT"))
        if m == "count" and len(arg_syms) == 1:
            return ("ASSIGN_METH_COUNT", lhs, r_sym, arg_syms[0], (), (lhs, "INT"))
        # -------------------------------------------------------------------
        # BUG FIX DOCUMENTATION (4-Slot Canonical Hyphen Replacement):
        # (1) Problem Fixed: Fresh-target hyphen normalization `t2 = t1.replace(' ', '-')`
        #     returned `None` during 4-slot compilation because `'-'` replacement was only
        #     supported via in-place `SELF_STR_REPLACE` (`t1 = t1.replace(' ', '-')`).
        # (2) Resolution Logic: Added deterministic `ASSIGN_STR_REPLACE_DASH` to
        #     `RICH_BASE_OPS` and `L0_RICH_ARITY_MASK` (`STR_OBJ x VALUE`), preserving
        #     100% `extra_meta == ()` 4-slot losslessness within cross-polytope 256-D bounds.
        # (3) Subsequent Development Caveats: Keep any additional canonical 2nd-arg
        #     `.replace` specializations paired in `L0_RICH_ARITY_MASK` and `CANONICAL_STR_LITERAL_MAP`.
        # -------------------------------------------------------------------
        if m == "replace" and len(arg_syms) == 2:
            if arg_syms[1] == "LIT:''":
                return ("ASSIGN_STR_REPLACE_EMPTY", lhs, r_sym, arg_syms[0], (), (lhs, "STR"))
            if arg_syms[1] == "LIT:'_'":
                return ("ASSIGN_STR_REPLACE_UNDER", lhs, r_sym, arg_syms[0], (), (lhs, "STR"))
            if arg_syms[1] == "LIT:'-'":
                return ("ASSIGN_STR_REPLACE_DASH", lhs, r_sym, arg_syms[0], (), (lhs, "STR"))
            if arg_syms[1] == "LIT:' '":
                return ("ASSIGN_STR_REPLACE_SPACE", lhs, r_sym, arg_syms[0], (), (lhs, "STR"))
            if r_sym == lhs:
                return ("SELF_STR_REPLACE", lhs, arg_syms[0], arg_syms[1], (), (lhs, "STR"))
        if m == "get":
            if len(arg_syms) == 1:
                return ("ASSIGN_DICT_GET_NONE", lhs, r_sym, arg_syms[0], (), bound)
            if len(arg_syms) == 2:
                if arg_syms[1] == "LIT:0":
                    return ("ASSIGN_DICT_GET_ZERO", lhs, r_sym, arg_syms[0], (), (lhs, "INT"))
                if arg_syms[1] == "LIT:''":
                    return ("ASSIGN_DICT_GET_EMPTY_STR", lhs, r_sym, arg_syms[0], (), (lhs, "STR"))
                if arg_syms[1] == "LIT:None":
                    return ("ASSIGN_DICT_GET_NONE", lhs, r_sym, arg_syms[0], (), bound)
        if m == "copy" and len(arg_syms) == 0:
            return ("ASSIGN_METH_COPY", lhs, r_sym, "<NONE>", (), bound)
        if m == "keys" and len(arg_syms) == 0:
            return ("ASSIGN_METH_KEYS", lhs, r_sym, "<NONE>", (), bound)
        if m == "values" and len(arg_syms) == 0:
            return ("ASSIGN_METH_VALUES", lhs, r_sym, "<NONE>", (), bound)
        if m == "items" and len(arg_syms) == 0:
            return ("ASSIGN_METH_ITEMS", lhs, r_sym, "<NONE>", (), bound)

    return None


def _compile_rich_subscript(
    sub: ast.Subscript,
    lhs: Optional[str],
    is_return: bool,
    inferred_ty: str,
) -> Optional[Tuple[str, str, str, str, Tuple[str, ...], Optional[Tuple[str, str]]]]:
    va = _extract_rich_atomic(sub.value)
    if va is None:
        return None
    bound = (lhs, inferred_ty) if (lhs is not None and not is_return) else None
    tgt = "<RET>" if is_return else (lhs or "<NONE>")

    if isinstance(sub.slice, ast.Slice) and sub.slice.step is None:
        if sub.slice.lower is None and sub.slice.upper is not None:
            ua = _extract_rich_atomic(sub.slice.upper)
            if ua is not None:
                op = "RETURN_SLICE_PREFIX" if is_return else "ASSIGN_SLICE_PREFIX"
                return (op, tgt, va[0], ua[0], (), bound)
        if sub.slice.lower is not None and sub.slice.upper is None:
            la = _extract_rich_atomic(sub.slice.lower)
            if la is not None:
                op = "RETURN_SLICE_SUFFIX" if is_return else "ASSIGN_SLICE_SUFFIX"
                return (op, tgt, va[0], la[0], (), bound)
        return None

    sa = _extract_rich_atomic(sub.slice)
    if sa is not None:
        op = "RETURN_SUBSCRIPT" if is_return else "ASSIGN_SUBSCRIPT"
        return (op, tgt, va[0], sa[0], (), bound)
    return None


def _compile_single_rich_stmt(
    stmt: ast.stmt,
    scope_types: Dict[str, str],
) -> Optional[Tuple[str, str, str, str, Tuple[str, ...], Optional[Tuple[str, str]]]]:
    """Compile one AST statement at unindented base level into `(base_op, lhs, arg0, arg1, extra_meta, bound)`."""
    if isinstance(stmt, ast.Pass):
        return ("PASS_NOOP", "<NONE>", "<NONE>", "<NONE>", (), None)

    if isinstance(stmt, ast.Assign):
        if len(stmt.targets) != 1:
            return None
        tgt_node = stmt.targets[0]

        # Dict / sequence item assignment: `d[k] = v`
        if isinstance(tgt_node, ast.Subscript) and isinstance(tgt_node.value, ast.Name):
            ka = _extract_rich_atomic(tgt_node.slice)
            va = _extract_rich_atomic(stmt.value)
            if ka is not None and va is not None:
                return ("DICT_SETITEM", tgt_node.value.id, ka[0], va[0], (), None)
            return None

        if not isinstance(tgt_node, ast.Name):
            return None
        lhs = tgt_node.id
        val = stmt.value
        inferred = _infer_rich_expr_type(val, scope_types)

        atom = _extract_rich_atomic(val)
        if atom is not None:
            sym, ty = atom
            op = "ASSIGN_VAR" if isinstance(val, ast.Name) else "ASSIGN_CONST"
            return (op, lhs, sym, "<NONE>", (), (lhs, ty if ty != "ANY" else inferred))

        if isinstance(val, ast.BinOp) and type(val.op) in _RICH_BINOP_MAP:
            la = _extract_rich_atomic(val.left)
            ra = _extract_rich_atomic(val.right)
            if la is not None and ra is not None:
                return (f"ASSIGN_{_RICH_BINOP_MAP[type(val.op)][0]}", lhs, la[0], ra[0], (), (lhs, inferred))

        if isinstance(val, ast.UnaryOp) and type(val.op) in _RICH_UNARYOP_MAP:
            oa = _extract_rich_atomic(val.operand)
            if oa is not None:
                return (f"ASSIGN_{_RICH_UNARYOP_MAP[type(val.op)][0]}", lhs, oa[0], "<NONE>", (), (lhs, inferred))

        if (
            isinstance(val, ast.Compare)
            and len(val.ops) == 1
            and len(val.comparators) == 1
            and type(val.ops[0]) in _RICH_CMPOP_MAP
        ):
            la = _extract_rich_atomic(val.left)
            ra = _extract_rich_atomic(val.comparators[0])
            if la is not None and ra is not None:
                return (f"ASSIGN_COMPARE_{_RICH_CMPOP_MAP[type(val.ops[0])][0]}", lhs, la[0], ra[0], (), (lhs, "BOOL"))

        if isinstance(val, ast.Subscript):
            return _compile_rich_subscript(val, lhs=lhs, is_return=False, inferred_ty=inferred)

        if isinstance(val, ast.List) and len(val.elts) <= 2:
            ea = [_extract_rich_atomic(e) for e in val.elts]
            if all(e is not None for e in ea):
                a0 = ea[0][0] if len(ea) >= 1 and ea[0] is not None else "<NONE>"
                a1 = ea[1][0] if len(ea) >= 2 and ea[1] is not None else "<NONE>"
                return ("ASSIGN_LIST", lhs, a0, a1, (), (lhs, "LIST"))

        if isinstance(val, ast.Tuple) and len(val.elts) <= 2:
            ea = [_extract_rich_atomic(e) for e in val.elts]
            if all(e is not None for e in ea):
                a0 = ea[0][0] if len(ea) >= 1 and ea[0] is not None else "<NONE>"
                a1 = ea[1][0] if len(ea) >= 2 and ea[1] is not None else "<NONE>"
                return ("ASSIGN_TUPLE", lhs, a0, a1, (), (lhs, "TUPLE"))

        if isinstance(val, ast.Dict):
            if len(val.keys) == 0:
                return ("ASSIGN_DICT_EMPTY", lhs, "<NONE>", "<NONE>", (), (lhs, "DICT"))
            if len(val.keys) == 1 and val.keys[0] is not None:
                ka = _extract_rich_atomic(val.keys[0])
                va = _extract_rich_atomic(val.values[0])
                if ka is not None and va is not None:
                    return ("ASSIGN_DICT_1", lhs, ka[0], va[0], (), (lhs, "DICT"))

        if isinstance(val, ast.Call):
            return _compile_rich_call_rhs(val, lhs=lhs, is_return=False, inferred_ty=inferred)
        return None

    if isinstance(stmt, ast.AugAssign):
        if not isinstance(stmt.target, ast.Name) or type(stmt.op) not in _RICH_BINOP_MAP:
            return None
        op_tag = f"AUG_{_RICH_BINOP_MAP[type(stmt.op)][0]}"
        if op_tag not in RICH_OP_TO_ID:
            return None
        va = _extract_rich_atomic(stmt.value)
        if va is None:
            return None
        lhs = stmt.target.id
        return (op_tag, lhs, lhs, va[0], (), (lhs, scope_types.get(lhs, "ANY")))

    if isinstance(stmt, ast.Return):
        val = stmt.value
        if val is None:
            return ("RETURN_NONE", "<RET>", "<NONE>", "<NONE>", (), None)
        atom = _extract_rich_atomic(val)
        if atom is not None:
            return ("RETURN_VAL", "<RET>", atom[0], "<NONE>", (), None)
        if isinstance(val, ast.BinOp) and type(val.op) in _RICH_BINOP_MAP:
            op_tag = f"RETURN_{_RICH_BINOP_MAP[type(val.op)][0]}"
            if op_tag in RICH_OP_TO_ID:
                la = _extract_rich_atomic(val.left)
                ra = _extract_rich_atomic(val.right)
                if la is not None and ra is not None:
                    return (op_tag, "<RET>", la[0], ra[0], (), None)
        if isinstance(val, ast.UnaryOp) and type(val.op) in _RICH_UNARYOP_MAP:
            op_tag = f"RETURN_{_RICH_UNARYOP_MAP[type(val.op)][0]}"
            if op_tag in RICH_OP_TO_ID:
                oa = _extract_rich_atomic(val.operand)
                if oa is not None:
                    return (op_tag, "<RET>", oa[0], "<NONE>", (), None)
        if (
            isinstance(val, ast.Compare)
            and len(val.ops) == 1
            and len(val.comparators) == 1
            and type(val.ops[0]) in _RICH_CMPOP_MAP
        ):
            op_tag = f"RETURN_COMPARE_{_RICH_CMPOP_MAP[type(val.ops[0])][0]}"
            if op_tag in RICH_OP_TO_ID:
                la = _extract_rich_atomic(val.left)
                ra = _extract_rich_atomic(val.comparators[0])
                if la is not None and ra is not None:
                    return (op_tag, "<RET>", la[0], ra[0], (), None)
        if isinstance(val, ast.Subscript):
            return _compile_rich_subscript(val, lhs=None, is_return=True, inferred_ty="ANY")
        if isinstance(val, ast.Call):
            return _compile_rich_call_rhs(val, lhs=None, is_return=True, inferred_ty="ANY")
        return None

    if isinstance(stmt, ast.If):
        test = stmt.test
        atom = _extract_rich_atomic(test)
        if atom is not None:
            return ("IF_TRUTHY", "<BRANCH>", atom[0], "<NONE>", (), None)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            oa = _extract_rich_atomic(test.operand)
            if oa is not None:
                return ("IF_NOT", "<BRANCH>", oa[0], "<NONE>", (), None)
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and len(test.comparators) == 1
            and type(test.ops[0]) in _RICH_CMPOP_MAP
        ):
            la = _extract_rich_atomic(test.left)
            ra = _extract_rich_atomic(test.comparators[0])
            if la is not None and ra is not None:
                return (f"IF_{_RICH_CMPOP_MAP[type(test.ops[0])][0]}", "<BRANCH>", la[0], ra[0], (), None)
        if isinstance(test, ast.Call) and not test.keywords:
            if isinstance(test.func, ast.Attribute) and len(test.args) == 1:
                ra = _extract_rich_atomic(test.func.value)
                aa = _extract_rich_atomic(test.args[0])
                if ra is not None and aa is not None:
                    if test.func.attr == "startswith":
                        return ("IF_STARTSWITH", "<BRANCH>", ra[0], aa[0], (), None)
                    if test.func.attr == "endswith":
                        return ("IF_ENDSWITH", "<BRANCH>", ra[0], aa[0], (), None)
            if isinstance(test.func, ast.Name) and test.func.id == "isinstance" and len(test.args) == 2:
                a0 = _extract_rich_atomic(test.args[0])
                a1 = _extract_rich_atomic(test.args[1])
                if a0 is not None and a1 is not None:
                    return ("IF_ISINSTANCE", "<BRANCH>", a0[0], a1[0], (), None)
        return None

    if isinstance(stmt, ast.For):
        if isinstance(stmt.target, ast.Name):
            lhs = stmt.target.id
            ia = _extract_rich_atomic(stmt.iter)
            if ia is not None:
                return ("FOR_ITER", lhs, ia[0], "<NONE>", (), (lhs, "ANY"))
            if (
                isinstance(stmt.iter, ast.Call)
                and isinstance(stmt.iter.func, ast.Name)
                and stmt.iter.func.id == "range"
                and not stmt.iter.keywords
                and len(stmt.iter.args) == 1
            ):
                arg0 = stmt.iter.args[0]
                ra = _extract_rich_atomic(arg0)
                if ra is not None:
                    return ("FOR_RANGE_1", lhs, ra[0], "<NONE>", (), (lhs, "INT"))
                if (
                    isinstance(arg0, ast.Call)
                    and isinstance(arg0.func, ast.Name)
                    and arg0.func.id == "len"
                    and not arg0.keywords
                    and len(arg0.args) == 1
                ):
                    la = _extract_rich_atomic(arg0.args[0])
                    if la is not None:
                        return ("FOR_RANGE_LEN", lhs, la[0], "<NONE>", (), (lhs, "INT"))
        return None

    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return _compile_rich_call_rhs(stmt.value, lhs=None, is_return=False, inferred_ty="NONE")

    return None


# ---------------------------------------------------------------------------
# 5. Depth-Preserving Block Flattener, Rich Tokenizer/Detokenizer & Assembler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ElsePseudoStmt:
    """Explicit structural marker emitted for `else:` headers during depth-aware AST walking."""

    lineno: int = 0


def _flatten_rich_stmts_with_depth(
    body: Sequence[ast.stmt],
    depth: int = 0,
) -> Tuple[List[Tuple[int, Union[ast.stmt, _ElsePseudoStmt]]], bool]:
    """Flatten function body into `(indent_level, stmt_or_else)` pairs up to `MAX_INDENT_DEPTH`.

    Returns `(items, all_within_depth)`.
    """
    out: List[Tuple[int, Union[ast.stmt, _ElsePseudoStmt]]] = []
    all_clean = True
    for idx, s in enumerate(body):
        if (
            depth == 0
            and idx == 0
            and isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        ):
            continue
        if depth > MAX_INDENT_DEPTH:
            all_clean = False
            continue
        out.append((depth, s))
        if isinstance(s, ast.If):
            if depth + 1 > MAX_INDENT_DEPTH:
                all_clean = False
                continue
            sub_b, ok_b = _flatten_rich_stmts_with_depth(s.body, depth=depth + 1)
            out.extend(sub_b)
            all_clean = all_clean and ok_b
            if s.orelse:
                out.append((depth, _ElsePseudoStmt(lineno=getattr(s, "lineno", 0))))
                sub_e, ok_e = _flatten_rich_stmts_with_depth(s.orelse, depth=depth + 1)
                out.extend(sub_e)
                all_clean = all_clean and ok_e
        elif isinstance(s, ast.For):
            if depth + 1 > MAX_INDENT_DEPTH or s.orelse:
                all_clean = False
                continue
            sub_f, ok_f = _flatten_rich_stmts_with_depth(s.body, depth=depth + 1)
            out.extend(sub_f)
            all_clean = all_clean and ok_f
        elif isinstance(s, (ast.While, ast.Try, ast.With)):
            all_clean = False
    return out, all_clean


def tokenize_rich_statement_surface(
    code: str,
    active_names: Sequence[str],
    indent_level: int = 0,
    max_beat_tokens: int = 20,
    target_fresh_name: Optional[str] = None,
) -> Tuple[List[int], List[str]]:
    """Tokenize a rich statement beat (`<= 20` tokens) with optional `<IND_1>`/`<IND_2>` prefix."""
    stripped = code.strip()
    if indent_level == 0 and code.startswith("        ") and not code.startswith("            "):
        indent_level = 2
    elif indent_level == 0 and code.startswith("    ") and not code.startswith("        "):
        indent_level = 1

    active_map = {name: idx for idx, name in enumerate(active_names[:MAX_RICH_PTR_SLOTS])}
    tok_strs: List[str] = []
    tok_ids: List[int] = []

    if indent_level == 1:
        tok_strs.append("<IND_1>")
        tok_ids.append(RICH_IND1_TOK_ID)
    elif indent_level >= 2:
        tok_strs.append("<IND_2>")
        tok_ids.append(RICH_IND2_TOK_ID)

    try:
        gen = tokenize.generate_tokens(io.StringIO(stripped).readline)
        tokens = [
            t
            for t in gen
            if t.type
            not in (
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENDMARKER,
                tokenize.COMMENT,
                tokenize.ENCODING,
            )
        ]
    except Exception:
        return [RICH_EOS_TOK_ID] + [RICH_PAD_TOK_ID] * (max_beat_tokens - 1), ["<EOS>"]

    for idx, t in enumerate(tokens):
        s = t.string
        prev_str = tokens[idx - 1].string if idx > 0 else ""
        if t.type == tokenize.NAME:
            # Method attributes after `.` always map to method syntax tokens first
            if prev_str == "." and s in RICH_SYNTAX_TOK_TO_ID:
                tok = s
            elif s in active_map and s not in ("if", "else", "for", "in", "not", "is", "return", "pass", "and", "or", "True", "False", "None"):
                tok = f"<PTR_{active_map[s]}>"
            elif s in RICH_SYNTAX_TOK_TO_ID:
                tok = s
            elif target_fresh_name is not None and s == target_fresh_name and (idx == 0 or (idx == 1 and tokens[0].string == "for")):
                tok = "<FRESH_LHS>"
            else:
                tok = "<FRESH_LHS>" if idx == 0 else "<GHOST_VAR>"
        elif t.type == tokenize.NUMBER:
            if s in RICH_SYNTAX_TOK_TO_ID:
                tok = s
            elif "." in s or "e" in s.lower():
                tok = "<LIT_FLOAT>"
            else:
                tok = "<LIT_INT>"
        elif t.type == tokenize.STRING:
            try:
                sval = ast.literal_eval(s)
            except Exception:
                sval = None
            if isinstance(sval, str) and sval in _STR_VAL_TO_LIT_SYM:
                tok = _LIT_SYM_TO_STR_CODE[_STR_VAL_TO_LIT_SYM[sval]]
            else:
                tok = "<LIT_STR>"
        elif s in RICH_SYNTAX_TOK_TO_ID:
            tok = s
        else:
            tok = "<UNK>"

        tok_strs.append(tok)
        tok_ids.append(RICH_SYNTAX_TOK_TO_ID.get(tok, RICH_UNK_TOK_ID))
        if len(tok_ids) >= max_beat_tokens - 1:
            break

    tok_strs.append("<EOS>")
    tok_ids.append(RICH_EOS_TOK_ID)
    while len(tok_ids) < max_beat_tokens:
        tok_ids.append(RICH_PAD_TOK_ID)
    return tok_ids[:max_beat_tokens], tok_strs


def detokenize_rich_statement_surface(
    token_ids: Sequence[int],
    active_names: Sequence[str],
    fresh_name: str = "v_new",
) -> Tuple[int, str]:
    """Reconstruct `(indent_level, unindented_statement_code)` from Non-AR predicted token IDs."""
    indent_level = 0
    pieces: List[str] = []
    for pos, tid in enumerate(token_ids):
        if tid in (RICH_EOS_TOK_ID, RICH_PAD_TOK_ID):
            break
        if tid < 0 or tid >= len(RICH_SYNTAX_ID_TO_TOK):
            pieces.append("__unk_tok")
            continue
        tok = RICH_SYNTAX_ID_TO_TOK[tid]
        if tok == "<IND_1>" and pos == 0:
            indent_level = 1
            continue
        if tok == "<IND_2>" and pos == 0:
            indent_level = 2
            continue
        if tok in ("<IND_1>", "<IND_2>"):
            continue
        if tok == "<FRESH_LHS>":
            pieces.append(fresh_name)
        elif tok == "<GHOST_VAR>":
            pieces.append("__ghost_var")
        elif tok == "<LIT_INT>":
            pieces.append("0")
        elif tok == "<LIT_FLOAT>":
            pieces.append("0.0")
        elif tok == "<LIT_STR>":
            pieces.append("'s'")
        elif tok == "<UNK>":
            pieces.append("__unk_sym")
        elif tok.startswith("<PTR_") and tok.endswith(">"):
            ptr_idx = int(tok[5:-1])
            if 0 <= ptr_idx < len(active_names):
                pieces.append(active_names[ptr_idx])
            else:
                pieces.append(f"__ghost_ptr_{ptr_idx}")
        else:
            pieces.append(tok)

    if not pieces:
        return indent_level, ""

    no_space_before = {")", "]", "}", ",", ":", "."}
    no_space_after = {"(", "[", "{", "."}
    out = pieces[0]
    for i in range(1, len(pieces)):
        prev = pieces[i - 1]
        cur = pieces[i]
        if cur == "(" and (prev.isidentifier() or prev in (")", "]") or prev.startswith("'")):
            out += cur
        elif cur == "[" and (prev.isidentifier() or prev in (")", "]", "''") or prev.startswith("'")):
            out += cur
        elif cur in no_space_before:
            out += cur
        elif prev in no_space_after:
            out += cur
        elif prev == ":" and cur != "" and "[" in pieces[:i] and "]" not in pieces[:i]:
            # Slice `a[:k]` has no space after `:`
            out += cur
        elif prev == "-" and (i == 1 or pieces[i - 2] in ("=", "+=", "-=", "*=", "//=", "%=", "return", "(", ",", "[", ":", "==", "!=", "<", "<=", ">", ">=")):
            out += cur
        elif prev == "~":
            out += cur
        else:
            out += " " + cur
    return indent_level, out.strip()


def verify_rich_statement_code(
    code: str,
    active_names: Sequence[str],
    prev_statements: Sequence[str] = (),
    module_globals: Iterable[str] = (),
) -> StatementVerification:
    """Verify syntax + closed lexical scope + `LineCopyTrap` on rich statements (including `else:`)."""
    stripped = code.strip()
    norm_code = re.sub(r"\s+", " ", stripped)
    prev_norms = [re.sub(r"\s+", " ", p.strip()) for p in prev_statements if p.strip()]
    is_copy_prev = bool(prev_norms) and (norm_code == prev_norms[-1])
    is_copy_any = bool(norm_code) and (norm_code in prev_norms)

    if not stripped:
        return StatementVerification(False, False, (), is_copy_prev, is_copy_any, norm_code)

    if stripped == "else:":
        return StatementVerification(True, True, (), is_copy_prev, is_copy_any, norm_code)

    parse_src = stripped
    if stripped.endswith(":") and stripped.startswith(("if ", "for ", "while ")) and "\n" not in stripped:
        parse_src = stripped + "\n    pass"

    try:
        tree = ast.parse(parse_src)
    except SyntaxError:
        return StatementVerification(False, False, (), is_copy_prev, is_copy_any, norm_code)

    if len(tree.body) != 1:
        return StatementVerification(False, False, (), is_copy_prev, is_copy_any, norm_code)

    allowed = set(active_names) | PYTHON_SAFE_BUILTINS_SET | PYTHON_ALL_BUILTINS_SET | set(module_globals)
    # In `for item in xs:`, `item` is bound by the header target and should not flag undefined
    stmt0 = tree.body[0]
    newly_bound_in_hdr: Set[str] = set()
    if isinstance(stmt0, ast.For) and isinstance(stmt0.target, ast.Name):
        newly_bound_in_hdr.add(stmt0.target.id)

    undef: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if (
                node.id.startswith("__ghost_")
                or node.id.startswith("__unk_")
                or (node.id not in allowed and node.id not in newly_bound_in_hdr)
            ):
                undef.append(node.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id.startswith("__ghost_") or node.id.startswith("__unk_"):
                undef.append(node.id)

    undef_unique = tuple(sorted(set(undef)))
    return StatementVerification(
        syntax_valid=True,
        scope_valid=(len(undef_unique) == 0),
        undefined_names=undef_unique,
        is_line_copy_prev=is_copy_prev,
        is_line_copy_any=is_copy_any,
        normalized_code=norm_code,
    )


def assemble_rich_function_source(
    indented_beats: Sequence[Union[str, Tuple[int, str]]],
    func_name: str = "solve",
    params: Sequence[str] = ("x", "y"),
) -> str:
    """Assemble `(indent_level, code)` beats or pre-indented lines into a complete Python function.

    Automatically guards any trailing unclosed compound header (`if ...:`, `for ...:`, `else:`)
    only if no body statement followed, preserving verbatim predicted indentation on all beats.
    """
    header = f"def {func_name}({', '.join(params)}):"
    parsed_lines: List[Tuple[int, str]] = []
    for item in indented_beats:
        if isinstance(item, tuple):
            ind, txt = int(item[0]), item[1].strip()
        else:
            raw = str(item)
            n_sp = len(raw) - len(raw.lstrip(" "))
            ind = min(MAX_INDENT_DEPTH, n_sp // 4)
            txt = raw.strip()
        if txt:
            parsed_lines.append((max(0, min(MAX_INDENT_DEPTH, ind)), txt))

    if not parsed_lines:
        return f"{header}\n    return None"

    lines: List[str] = [header]
    for idx, (ind, txt) in enumerate(parsed_lines):
        lines.append(("    " * (1 + ind)) + txt)
        is_hdr = txt.endswith(":") and (
            txt.startswith(("if ", "for ", "while ")) or txt == "else:"
        )
        if is_hdr:
            next_ind = parsed_lines[idx + 1][0] if (idx + 1 < len(parsed_lines)) else -1
            if next_ind != ind + 1:
                lines.append(("    " * (2 + ind)) + "pass")
    return "\n".join(lines)


def verify_rich_complete_function(
    source_code: str,
    params: Sequence[str] = ("x", "y"),
    allowed_globals: Iterable[str] = (),
) -> Tuple[bool, bool, Tuple[str, ...]]:
    """Verify whole-function `ast.parse` (including multi-level indentation) + lexical scope."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return False, False, ()
    if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
        return False, False, ()

    fn = tree.body[0]
    defined: Set[str] = set(params) | PYTHON_SAFE_BUILTINS_SET | PYTHON_ALL_BUILTINS_SET | set(allowed_globals)
    for a in fn.args.args:
        defined.add(a.arg)

    undef: List[str] = []

    def _walk_block(stmts: Sequence[ast.stmt], live_defs: Set[str]) -> Set[str]:
        cur_defs = set(live_defs)
        for st in stmts:
            if isinstance(st, ast.Assign):
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in cur_defs or n.id.startswith(("__ghost_", "__unk_")):
                            undef.append(n.id)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        if tgt.id.startswith(("__ghost_", "__unk_")):
                            undef.append(tgt.id)
                        cur_defs.add(tgt.id)
                    elif isinstance(tgt, ast.Subscript):
                        for n in ast.walk(tgt):
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                                if n.id not in cur_defs or n.id.startswith(("__ghost_", "__unk_")):
                                    undef.append(n.id)
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name):
                    if st.target.id not in cur_defs or st.target.id.startswith(("__ghost_", "__unk_")):
                        undef.append(st.target.id)
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in cur_defs or n.id.startswith(("__ghost_", "__unk_")):
                            undef.append(n.id)
            elif isinstance(st, ast.For):
                for n in ast.walk(st.iter):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in cur_defs or n.id.startswith(("__ghost_", "__unk_")):
                            undef.append(n.id)
                if isinstance(st.target, ast.Name):
                    cur_defs.add(st.target.id)
                cur_defs |= _walk_block(st.body, cur_defs)
            elif isinstance(st, ast.If):
                for n in ast.walk(st.test):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in cur_defs or n.id.startswith(("__ghost_", "__unk_")):
                            undef.append(n.id)
                b_defs = _walk_block(st.body, cur_defs)
                e_defs = _walk_block(st.orelse, cur_defs) if st.orelse else cur_defs
                cur_defs |= (b_defs & e_defs)
            else:
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        if n.id not in cur_defs or n.id.startswith(("__ghost_", "__unk_")):
                            undef.append(n.id)
        return cur_defs

    _walk_block(fn.body, defined)
    u_tup = tuple(sorted(set(undef)))
    return True, (len(u_tup) == 0), u_tup


# ---------------------------------------------------------------------------
# 6. Function Compilation & File-Disjoint Real Corpus Comparison (`v1` vs `v2`)
# ---------------------------------------------------------------------------


def _rich_structural_template_hash(beats: Sequence[Tuple[str, str, str, str]]) -> str:
    parts: List[str] = []
    for op, lhs, a0, a1 in beats:
        s_lhs = lhs if (lhs in SPECIAL_SYMBOLS or lhs.startswith("LIT:")) else "VAR"
        s_a0 = a0 if (a0 in SPECIAL_SYMBOLS or a0.startswith("LIT:") or a0 in PYTHON_SAFE_BUILTINS_SET) else "VAR"
        s_a1 = a1 if (a1 in SPECIAL_SYMBOLS or a1.startswith("LIT:") or a1 in PYTHON_SAFE_BUILTINS_SET) else "VAR"
        parts.append(f"{op}|{s_lhs}|{s_a0}|{s_a1}")
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def compile_rich_function_ast(
    func_node: ast.FunctionDef,
    source_file: str = "",
    max_beat_tokens: int = 20,
    module_globals: Sequence[str] = (),
) -> Optional[RichCompiledFunction]:
    """Compile an `ast.FunctionDef` into depth-aware 4-slot rich beats."""
    params: List[str] = []
    for a in getattr(func_node.args, "posonlyargs", []):
        params.append(a.arg)
    for a in func_node.args.args:
        params.append(a.arg)
    for a in func_node.args.kwonlyargs:
        params.append(a.arg)
    if func_node.args.vararg is not None:
        params.append(func_node.args.vararg.arg)
    if func_node.args.kwarg is not None:
        params.append(func_node.args.kwarg.arg)

    active_order: List[str] = []
    active_meta: Dict[str, ActiveSymbol] = {}
    scope_types: Dict[str, str] = {}

    def _add_symbol(name: str, type_tag: str, beat_idx: int, is_param: bool = False, is_global: bool = False) -> None:
        if name in SPECIAL_SYMBOLS or name in PYTHON_SAFE_BUILTINS_SET or name.startswith("LIT:"):
            return
        if name in active_meta:
            old = active_meta[name]
            new_ty = type_tag if type_tag != "ANY" else old.type_tag
            active_meta[name] = ActiveSymbol(
                name=name,
                slot_idx=old.slot_idx,
                type_tag=new_ty,
                defined_at_beat=beat_idx if beat_idx >= 0 else old.defined_at_beat,
                is_param=old.is_param,
                is_global=old.is_global,
            )
            scope_types[name] = new_ty
            return
        if len(active_order) >= MAX_RICH_PTR_SLOTS:
            return
        slot_idx = len(active_order)
        active_order.append(name)
        active_meta[name] = ActiveSymbol(
            name=name,
            slot_idx=slot_idx,
            type_tag=type_tag,
            defined_at_beat=beat_idx,
            is_param=is_param,
            is_global=is_global,
        )
        scope_types[name] = type_tag

    for p in params:
        _add_symbol(p, "ANY", beat_idx=-1, is_param=True)

    mod_globals_set = set(module_globals)
    flat_items, all_depth_ok = _flatten_rich_stmts_with_depth(func_node.body, depth=0)

    for _, item in flat_items:
        if isinstance(item, ast.AST):
            for sub in ast.walk(item):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    if sub.id in mod_globals_set and sub.id not in active_meta:
                        _add_symbol(sub.id, "ANY", beat_idx=-1, is_global=True)

    beats: List[RichStatementBeatFrame] = []
    skipped_any = not all_depth_ok

    for indent_lvl, raw_item in flat_items:
        if isinstance(raw_item, _ElsePseudoStmt):
            base_op, lhs, arg0, arg1, extra_meta, newly_bound = (
                "ELSE_BRANCH", "<BRANCH>", "<NONE>", "<NONE>", (), None
            )
            raw_line = "else:"
        else:
            compiled = _compile_single_rich_stmt(raw_item, scope_types)
            if compiled is None:
                skipped_any = True
                continue
            base_op, lhs, arg0, arg1, extra_meta, newly_bound = compiled
            try:
                raw_line = ast.unparse(raw_item).splitlines()[0]
            except Exception:
                raw_line = ""

        op_kind = make_indented_op(base_op, indent_lvl)
        if op_kind not in RICH_OP_TO_ID:
            skipped_any = True
            continue
        if extra_meta:
            skipped_any = True

        canonical = render_rich_beat_from_slots(op_kind, lhs, arg0, arg1, extra_meta)
        indented = ("    " * indent_lvl) + canonical

        scope_before = tuple(active_meta[n] for n in active_order)
        active_names_before = [sym.name for sym in scope_before]

        ver = verify_rich_statement_code(
            canonical, active_names=active_names_before, module_globals=mod_globals_set
        )
        if not ver.syntax_valid or not ver.scope_valid:
            skipped_any = True
            continue

        fresh_target = (
            lhs
            if (lhs not in SPECIAL_SYMBOLS and not lhs.startswith("LIT:") and lhs not in active_meta)
            else None
        )
        tok_ids, surf_toks = tokenize_rich_statement_surface(
            canonical,
            active_names=active_names_before,
            indent_level=indent_lvl,
            max_beat_tokens=max_beat_tokens,
            target_fresh_name=fresh_target,
        )
        if len(surf_toks) > max_beat_tokens or tok_ids[-1] not in (RICH_PAD_TOK_ID, RICH_EOS_TOK_ID):
            skipped_any = True
            continue

        beat_idx = len(beats)
        if newly_bound is not None:
            _add_symbol(newly_bound[0], newly_bound[1], beat_idx=beat_idx)
        scope_after = tuple(active_meta[n] for n in active_order)

        beats.append(
            RichStatementBeatFrame(
                beat_idx=beat_idx,
                indent_level=indent_lvl,
                op_kind=op_kind,
                base_op=base_op,
                target_lhs=lhs,
                arg0_callee=arg0,
                arg1_args_ctrl=arg1,
                extra_meta=extra_meta,
                raw_code=raw_line or canonical,
                canonical_code=canonical,
                indented_code=indented,
                surface_tokens=tuple(surf_toks),
                active_scope_before=scope_before,
                active_scope_after=scope_after,
                rich_category=classify_rich_op_category(op_kind),
            )
        )

    if not beats:
        return None

    t_hash = _rich_structural_template_hash([b.as_slot_tuple() for b in beats])
    return RichCompiledFunction(
        source_file=source_file,
        func_name=func_node.name,
        params=tuple(params),
        beats=tuple(beats),
        module_globals=tuple(sorted(mod_globals_set)),
        ast_template_hash=t_hash,
        is_full_body_lossless=(not skipped_any),
    )


def compile_rich_source_functions(
    source_code: str,
    source_file: str = "",
    min_beats: int = 4,
    max_beats: int = 12,
    max_beat_tokens: int = 20,
    lossless_only: bool = True,
) -> List[RichCompiledFunction]:
    """Compile qualifying functions in `source_code` into 4-slot `RichCompiledFunction`s."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    mod_globals: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            mod_globals.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    mod_globals.add(t.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mod_globals.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    mod_globals.add(alias.asname or alias.name)

    results: List[RichCompiledFunction] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            cf = compile_rich_function_ast(
                node,
                source_file=source_file,
                max_beat_tokens=max_beat_tokens,
                module_globals=tuple(mod_globals),
            )
            if cf is None:
                continue
            beats = tuple(b for b in cf.beats if not b.extra_meta) if lossless_only else cf.beats
            if min_beats <= len(beats) <= max_beats:
                results.append(
                    RichCompiledFunction(
                        source_file=cf.source_file,
                        func_name=cf.func_name,
                        params=cf.params,
                        beats=beats,
                        module_globals=cf.module_globals,
                        ast_template_hash=cf.ast_template_hash,
                        is_full_body_lossless=cf.is_full_body_lossless and (len(beats) == len(cf.beats)),
                    )
                )
    return results


def collect_rich_file_disjoint_corpus(
    workspace_root: Optional[str] = None,
    train_ratio: float = 0.80,
    seed: int = 42,
    min_beats: int = 4,
    max_beats: int = 10,
    max_beat_tokens: int = 20,
    max_train_funcs: int = 720,
    max_val_funcs: int = 220,
) -> Dict[str, Any]:
    """Collect file-disjoint real `stdlib + HollyShit` corpus comparing `#138` v1 vs `#144` v2 rich coverage."""
    from code_anchor.l0_ast.python_ast_compiler import compile_source_functions as compile_v1_source

    stdlib_dir = sysconfig.get_paths()["stdlib"]
    candidate_files: List[str] = []
    if stdlib_dir and os.path.isdir(stdlib_dir):
        for fn in sorted(os.listdir(stdlib_dir)):
            if fn.endswith(".py"):
                candidate_files.append(os.path.join(stdlib_dir, fn))

    if workspace_root is None:
        workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for sub in ("model", "training"):
        sub_dir = os.path.join(workspace_root, sub)
        if os.path.isdir(sub_dir):
            for r, _, fs in os.walk(sub_dir):
                for f in sorted(fs):
                    if f.endswith(".py"):
                        candidate_files.append(os.path.join(r, f))

    v1_by_file: Dict[str, List[Any]] = {}
    v2_by_file: Dict[str, List[RichCompiledFunction]] = {}
    for fpath in candidate_files:
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                src = fh.read()
        except OSError:
            continue
        f_v1_raw = compile_v1_source(
            src, source_file=fpath, min_beats=min_beats, max_beats=max_beats, max_beat_tokens=max_beat_tokens
        )
        f_v1_lossless = []
        for fn_obj in f_v1_raw:
            cb = tuple(b for b in fn_obj.beats if not b.extra_meta)
            if len(cb) >= min_beats:
                f_v1_lossless.append(cb)
        if f_v1_lossless:
            v1_by_file[fpath] = f_v1_lossless

        f_v2 = compile_rich_source_functions(
            src,
            source_file=fpath,
            min_beats=min_beats,
            max_beats=max_beats,
            max_beat_tokens=max_beat_tokens,
            lossless_only=True,
        )
        if f_v2:
            v2_by_file[fpath] = f_v2

    all_qualifying_files = sorted(set(v1_by_file.keys()) | set(v2_by_file.keys()))
    rng = random.Random(seed)
    rng.shuffle(all_qualifying_files)
    split_idx = max(1, int(round(len(all_qualifying_files) * train_ratio)))
    train_files = sorted(all_qualifying_files[:split_idx])
    val_files = sorted(all_qualifying_files[split_idx:])
    assert len(set(train_files) & set(val_files)) == 0, "File-disjoint split violated!"

    v1_total_funcs = sum(len(v1_by_file.get(f, ())) for f in all_qualifying_files)
    v1_total_beats = sum(sum(len(b) for b in v1_by_file.get(f, ())) for f in all_qualifying_files)
    v2_total_funcs = sum(len(v2_by_file.get(f, ())) for f in all_qualifying_files)
    v2_total_beats = sum(sum(len(fn.beats) for fn in v2_by_file.get(f, ())) for f in all_qualifying_files)

    v2_cat_counts: Dict[str, int] = {}
    for f in all_qualifying_files:
        for fn in v2_by_file.get(f, ()):
            for b in fn.beats:
                v2_cat_counts[b.rich_category] = v2_cat_counts.get(b.rich_category, 0) + 1

    all_train_v2: List[RichCompiledFunction] = [fn for f in train_files for fn in v2_by_file.get(f, ())]
    all_val_v2: List[RichCompiledFunction] = [fn for f in val_files for fn in v2_by_file.get(f, ())]
    rng.shuffle(all_train_v2)
    rng.shuffle(all_val_v2)

    # Prioritize rich-type functions (containing str/list/dict/loop_or_block beats) in Val sample
    val_rich_first = sorted(
        all_val_v2,
        key=lambda fn: sum(1 for b in fn.beats if b.rich_category != "scalar_or_call") > 0,
        reverse=True,
    )
    train_funcs = all_train_v2[:max_train_funcs]
    val_funcs = val_rich_first[:max_val_funcs]

    return {
        "train_funcs": train_funcs,
        "val_funcs": val_funcs,
        "train_files": train_files,
        "val_files": val_files,
        "file_overlap_count": len(set(train_files) & set(val_files)),
        "coverage_comparison": {
            "total_files_scanned": len(candidate_files),
            "qualifying_files": len(all_qualifying_files),
            "v1_lossless_functions": v1_total_funcs,
            "v2_rich_lossless_functions": v2_total_funcs,
            "function_gain_ratio": round(v2_total_funcs / max(v1_total_funcs, 1), 4),
            "v1_lossless_beats": v1_total_beats,
            "v2_rich_lossless_beats": v2_total_beats,
            "beat_gain_delta": v2_total_beats - v1_total_beats,
            "beat_gain_ratio": round(v2_total_beats / max(v1_total_beats, 1), 4),
            "v2_category_beat_counts": dict(sorted(v2_cat_counts.items())),
        },
    }


# ---------------------------------------------------------------------------
# 7. Deterministic `L0_RICH_ARITY_MASK` & Cross-Polytope Rich Anchor Bank
# ---------------------------------------------------------------------------

_CONST_BUILTIN_SET: Set[str] = {"True", "False", "None"}

RICH_CONST_SYMBOL_IDS: Tuple[int, ...] = tuple(
    L1_RICH_SYM_TO_ID[s]
    for s in (tuple(L1_RICH_CANONICAL_LITERALS) + ("True", "False", "None"))
    if s in L1_RICH_SYM_TO_ID
)
RICH_CALLABLE_BUILTIN_IDS: Tuple[int, ...] = tuple(
    L1_RICH_SYM_TO_ID[b]
    for b in PYTHON_SAFE_BUILTINS
    if b not in _CONST_BUILTIN_SET and b in L1_RICH_SYM_TO_ID
)
RICH_STR_LITERAL_IDS: Tuple[int, ...] = tuple(
    L1_RICH_SYM_TO_ID[s]
    for s in (tuple(sym for sym, _ in CANONICAL_STR_LITERAL_MAP) + ("LIT:<STR>",))
    if s in L1_RICH_SYM_TO_ID
)
RICH_CONTAINER_LITERAL_IDS: Tuple[int, ...] = tuple(
    L1_RICH_SYM_TO_ID[s]
    for s in ("LIT:[]", "LIT:{}", "LIT:''")
    if s in L1_RICH_SYM_TO_ID
)


def _build_l0_rich_arity_table() -> Dict[str, OpAritySpec]:
    base_tbl: Dict[str, OpAritySpec] = {}
    base_tbl["UNK_OP"] = OpAritySpec("NONE", "NONE", "NONE")
    base_tbl["PASS_NOOP"] = OpAritySpec("NONE", "NONE", "NONE")
    base_tbl["ELSE_BRANCH"] = OpAritySpec("BRANCH", "NONE", "NONE")

    base_tbl["ASSIGN_CONST"] = OpAritySpec("LHS_ASSIGN", "CONST", "NONE")
    base_tbl["ASSIGN_VAR"] = OpAritySpec("LHS_ASSIGN", "VAR_OR_BUILTIN", "NONE")

    for nm in (
        "ASSIGN_ADD", "ASSIGN_SUB", "ASSIGN_MUL", "ASSIGN_DIV", "ASSIGN_FLOORDIV",
        "ASSIGN_MOD", "ASSIGN_POW", "ASSIGN_BITAND", "ASSIGN_BITOR", "ASSIGN_BITXOR",
        "ASSIGN_COMPARE_EQ", "ASSIGN_COMPARE_NE", "ASSIGN_COMPARE_LT", "ASSIGN_COMPARE_LE",
        "ASSIGN_COMPARE_GT", "ASSIGN_COMPARE_GE", "ASSIGN_COMPARE_IN", "ASSIGN_COMPARE_NOTIN",
        "ASSIGN_COMPARE_IS", "ASSIGN_COMPARE_ISNOT",
        "ASSIGN_DICT_1", "ASSIGN_MAX_2", "ASSIGN_MIN_2",
    ):
        base_tbl[nm] = OpAritySpec("LHS_ASSIGN", "VALUE", "VALUE")

    for nm in ("ASSIGN_UNARY_NEG", "ASSIGN_UNARY_NOT", "ASSIGN_UNARY_INV"):
        base_tbl[nm] = OpAritySpec("LHS_ASSIGN", "VALUE", "NONE")

    for nm in ("ASSIGN_SUBSCRIPT", "ASSIGN_SLICE_PREFIX", "ASSIGN_SLICE_SUFFIX"):
        base_tbl[nm] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "VALUE", requires_active=True)

    # String methods
    base_tbl["ASSIGN_METH_STRIP"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "OPT_VALUE")
    base_tbl["ASSIGN_METH_LOWER"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "NONE")
    base_tbl["ASSIGN_METH_UPPER"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "NONE")
    base_tbl["ASSIGN_METH_SPLIT"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "OPT_VALUE")
    base_tbl["ASSIGN_METH_JOIN"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "ITERABLE")
    base_tbl["ASSIGN_METH_STARTSWITH"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "VALUE")
    base_tbl["ASSIGN_METH_ENDSWITH"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "VALUE")
    base_tbl["ASSIGN_METH_FIND"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "VALUE")
    base_tbl["ASSIGN_METH_COUNT"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "VALUE", requires_active=True)
    base_tbl["ASSIGN_STR_REPLACE_EMPTY"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "VALUE")
    base_tbl["ASSIGN_STR_REPLACE_UNDER"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "VALUE")
    base_tbl["ASSIGN_STR_REPLACE_DASH"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "VALUE")
    base_tbl["ASSIGN_STR_REPLACE_SPACE"] = OpAritySpec("LHS_ASSIGN", "STR_OBJ", "VALUE")
    base_tbl["SELF_STR_REPLACE"] = OpAritySpec("LHS_EXISTING", "VALUE", "VALUE", requires_active=True)

    # List / Tuple
    base_tbl["ASSIGN_LIST"] = OpAritySpec("LHS_ASSIGN", "OPT_VALUE", "OPT_VALUE", collapse_opt_pair=True)
    base_tbl["ASSIGN_TUPLE"] = OpAritySpec("LHS_ASSIGN", "OPT_VALUE", "OPT_VALUE", collapse_opt_pair=True)
    base_tbl["EXPR_LIST_APPEND"] = OpAritySpec("NONE", "LHS_EXISTING", "VALUE", requires_active=True)
    base_tbl["EXPR_LIST_EXTEND"] = OpAritySpec("NONE", "LHS_EXISTING", "ITERABLE", requires_active=True)

    # Dict
    base_tbl["ASSIGN_DICT_EMPTY"] = OpAritySpec("LHS_ASSIGN", "NONE", "NONE")
    base_tbl["DICT_SETITEM"] = OpAritySpec("LHS_EXISTING", "VALUE", "VALUE", requires_active=True)
    base_tbl["ASSIGN_DICT_GET_NONE"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "VALUE", requires_active=True)
    base_tbl["ASSIGN_DICT_GET_ZERO"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "VALUE", requires_active=True)
    base_tbl["ASSIGN_DICT_GET_EMPTY_STR"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "VALUE", requires_active=True)
    base_tbl["ASSIGN_METH_COPY"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "NONE", requires_active=True)
    base_tbl["ASSIGN_METH_KEYS"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "NONE", requires_active=True)
    base_tbl["ASSIGN_METH_VALUES"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "NONE", requires_active=True)
    base_tbl["ASSIGN_METH_ITEMS"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "NONE", requires_active=True)

    # Augmented assignments
    for nm in ("AUG_ADD", "AUG_SUB", "AUG_MUL", "AUG_FLOORDIV", "AUG_MOD", "AUG_BITOR", "AUG_BITAND"):
        base_tbl[nm] = OpAritySpec(
            "LHS_EXISTING", "SAME_AS_LHS", "VALUE", requires_active=True, tie_slot2_to_slot1=True
        )

    # Calls
    base_tbl["ASSIGN_CALL_0"] = OpAritySpec("LHS_ASSIGN", "CALLABLE", "NONE")
    base_tbl["ASSIGN_CALL_1"] = OpAritySpec("LHS_ASSIGN", "CALLABLE", "VALUE")
    base_tbl["ASSIGN_CALL_2"] = OpAritySpec("LHS_ASSIGN", "CALLABLE", "VALUE")
    base_tbl["ASSIGN_ISINSTANCE"] = OpAritySpec("LHS_ASSIGN", "VALUE", "CALLABLE")
    base_tbl["EXPR_CALL_0"] = OpAritySpec("NONE", "CALLABLE", "NONE")
    base_tbl["EXPR_CALL_1"] = OpAritySpec("NONE", "CALLABLE", "VALUE")

    # Headers & loops
    base_tbl["IF_TRUTHY"] = OpAritySpec("BRANCH", "VALUE", "NONE")
    base_tbl["IF_NOT"] = OpAritySpec("BRANCH", "VALUE", "NONE")
    for nm in (
        "IF_EQ", "IF_NE", "IF_LT", "IF_LE", "IF_GT", "IF_GE",
        "IF_IN", "IF_NOTIN", "IF_IS", "IF_ISNOT",
    ):
        base_tbl[nm] = OpAritySpec("BRANCH", "VALUE", "VALUE")
    base_tbl["IF_STARTSWITH"] = OpAritySpec("BRANCH", "STR_OBJ", "VALUE")
    base_tbl["IF_ENDSWITH"] = OpAritySpec("BRANCH", "STR_OBJ", "VALUE")
    base_tbl["IF_ISINSTANCE"] = OpAritySpec("BRANCH", "VALUE", "CALLABLE")
    base_tbl["FOR_ITER"] = OpAritySpec("LHS_ASSIGN", "ITERABLE", "NONE")
    base_tbl["FOR_RANGE_1"] = OpAritySpec("LHS_ASSIGN", "VALUE", "NONE")
    base_tbl["FOR_RANGE_LEN"] = OpAritySpec("LHS_ASSIGN", "ITERABLE", "NONE")

    # Returns
    base_tbl["RETURN_NONE"] = OpAritySpec("RET", "NONE", "NONE")
    base_tbl["RETURN_VAL"] = OpAritySpec("RET", "VALUE", "NONE")
    for nm in (
        "RETURN_ADD", "RETURN_SUB", "RETURN_MUL", "RETURN_FLOORDIV", "RETURN_MOD",
        "RETURN_COMPARE_EQ", "RETURN_COMPARE_NE", "RETURN_COMPARE_LT",
        "RETURN_COMPARE_LE", "RETURN_COMPARE_GT", "RETURN_COMPARE_GE", "RETURN_COMPARE_IN",
        "RETURN_MAX_2", "RETURN_MIN_2",
    ):
        base_tbl[nm] = OpAritySpec("RET", "VALUE", "VALUE")
    for nm in ("RETURN_UNARY_NEG", "RETURN_UNARY_NOT"):
        base_tbl[nm] = OpAritySpec("RET", "VALUE", "NONE")
    for nm in ("RETURN_SUBSCRIPT", "RETURN_SLICE_PREFIX", "RETURN_SLICE_SUFFIX"):
        base_tbl[nm] = OpAritySpec("RET", "ATTR_OBJ", "VALUE", requires_active=True)
    base_tbl["RETURN_DICT_GET"] = OpAritySpec("VALUE", "ATTR_OBJ", "VALUE", requires_active=True)
    for nm in ("RETURN_METH_STRIP", "RETURN_METH_LOWER", "RETURN_METH_UPPER"):
        base_tbl[nm] = OpAritySpec("RET", "STR_OBJ", "NONE")
    base_tbl["RETURN_CALL_0"] = OpAritySpec("RET", "CALLABLE", "NONE")
    base_tbl["RETURN_CALL_1"] = OpAritySpec("RET", "CALLABLE", "VALUE")

    full_tbl: Dict[str, OpAritySpec] = {}
    for op in RICH_OP_VOCAB:
        _, base = split_indented_op(op)
        assert base in base_tbl, f"Missing OpAritySpec for base op {base}"
        full_tbl[op] = base_tbl[base]
    return full_tbl


L0_RICH_ARITY_MASK: Dict[str, OpAritySpec] = _build_l0_rich_arity_table()


def get_rich_op_arity_spec(op_id_or_name: Union[int, str]) -> OpAritySpec:
    if isinstance(op_id_or_name, int):
        if 0 <= op_id_or_name < len(RICH_OP_VOCAB):
            return L0_RICH_ARITY_MASK[RICH_OP_VOCAB[op_id_or_name]]
        return L0_RICH_ARITY_MASK["UNK_OP"]
    return L0_RICH_ARITY_MASK.get(op_id_or_name, L0_RICH_ARITY_MASK["UNK_OP"])


def build_rich_op_valid_mask(
    n_active: int,
    device: torch.device,
    allowed_ops: Optional[Iterable[str]] = None,
    forbid_extra_meta_ops: bool = True,
    prev_indent: Optional[int] = None,
    prev_was_header: bool = False,
    allow_else_depths: Optional[Set[int]] = None,
) -> torch.Tensor:
    """Build deterministic boolean mask `(NUM_RICH_OP_ANCHORS,)` enforcing arity & block indentation."""
    n_act = max(0, min(int(n_active), MAX_RICH_PTR_SLOTS))
    allowed_set = set(allowed_ops) if allowed_ops is not None else None
    extra_meta_bases = {"ASSIGN_CALL_2"}

    mask = torch.zeros(NUM_RICH_OP_ANCHORS, dtype=torch.bool, device=device)
    for idx, op_name in enumerate(RICH_OP_VOCAB):
        if op_name == "UNK_OP":
            continue
        indent, base = split_indented_op(op_name)
        if allowed_set is not None and op_name not in allowed_set and base not in allowed_set:
            continue
        if forbid_extra_meta_ops and base in extra_meta_bases:
            continue
        spec = L0_RICH_ARITY_MASK[op_name]
        if spec.requires_active and n_act == 0:
            continue

        # Block indentation grammar constraints (when rollout tracks prev_indent)
        if prev_indent is not None:
            if prev_was_header:
                if indent != min(MAX_INDENT_DEPTH, prev_indent + 1):
                    continue
                if base == "ELSE_BRANCH":
                    continue
            else:
                if indent > prev_indent:
                    continue
                if base == "ELSE_BRANCH":
                    if not allow_else_depths or indent not in allow_else_depths:
                        continue
        elif base == "ELSE_BRANCH":
            # Standalone single-beat mode allows `else:` only if explicitly requested
            if allowed_set is not None and "ELSE_BRANCH" not in allowed_set and op_name not in allowed_set:
                continue

        mask[idx] = True

    if not bool(mask.any()):
        fb_indent = min(MAX_INDENT_DEPTH, (prev_indent + 1) if (prev_indent is not None and prev_was_header) else 0)
        mask[RICH_OP_TO_ID[make_indented_op("PASS_NOOP", fb_indent)]] = True
    return mask


def _fill_rich_kind_mask(kind: str, n_act: int, device: torch.device) -> torch.Tensor:
    m = torch.zeros(NUM_RICH_SYM_ANCHORS, dtype=torch.bool, device=device)
    if kind == "NONE":
        m[RICH_NONE_SYM_ID] = True
        return m
    if kind == "RET":
        m[RICH_RET_SYM_ID] = True
        return m
    if kind == "BRANCH":
        m[RICH_BRANCH_SYM_ID] = True
        return m
    if kind == "LHS_ASSIGN":
        m[RICH_FRESH_SYM_ID] = True
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        return m
    if kind in ("LHS_EXISTING", "SAME_AS_LHS"):
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        else:
            m[RICH_FRESH_SYM_ID] = True
        return m
    if kind == "CONST":
        for sid in RICH_CONST_SYMBOL_IDS:
            m[sid] = True
        return m
    if kind == "VAR_OR_BUILTIN":
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        for sid in RICH_CALLABLE_BUILTIN_IDS:
            m[sid] = True
        return m
    if kind == "VALUE":
        for sid in RICH_CONST_SYMBOL_IDS:
            m[sid] = True
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        return m
    if kind == "OPT_VALUE":
        m[RICH_NONE_SYM_ID] = True
        for sid in RICH_CONST_SYMBOL_IDS:
            m[sid] = True
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        return m
    if kind == "CALLABLE":
        for sid in RICH_CALLABLE_BUILTIN_IDS:
            m[sid] = True
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        return m
    if kind == "STR_OBJ":
        for sid in RICH_STR_LITERAL_IDS:
            m[sid] = True
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        return m
    if kind == "ATTR_OBJ":
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        else:
            for sid in RICH_CONTAINER_LITERAL_IDS:
                m[sid] = True
        return m
    if kind == "ITERABLE":
        if n_act > 0:
            m[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True
        for sid in RICH_CONTAINER_LITERAL_IDS:
            m[sid] = True
        return m
    raise ValueError(f"Unknown rich slot arity kind: {kind!r}")


def build_rich_op_arity_slot_masks(
    op_id_or_name: Union[int, str],
    n_active: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact boolean masks `(m1, m2, m3)` over `NUM_RICH_SYM_ANCHORS` conditioned on Slot 0."""
    n_act = max(0, min(int(n_active), MAX_RICH_PTR_SLOTS))
    spec = get_rich_op_arity_spec(op_id_or_name)
    return (
        _fill_rich_kind_mask(spec.slot1_kind, n_act, device),
        _fill_rich_kind_mask(spec.slot2_kind, n_act, device),
        _fill_rich_kind_mask(spec.slot3_kind, n_act, device),
    )


def encode_rich_symbol_to_anchor_id(
    sym: str,
    active_names: Sequence[str],
    is_target_slot: bool = False,
) -> int:
    if sym in L1_RICH_SYM_TO_ID:
        return L1_RICH_SYM_TO_ID[sym]
    for idx, name in enumerate(active_names[:MAX_RICH_PTR_SLOTS]):
        if name == sym:
            return L1_RICH_SYM_COUNT + idx
    return RICH_FRESH_SYM_ID if is_target_slot else RICH_UNK_SYM_ID


def decode_rich_anchor_id_to_symbol(
    anchor_id: int,
    active_names: Sequence[str],
    fresh_name: str = "v_new",
) -> str:
    if 0 <= anchor_id < L1_RICH_SYM_COUNT:
        sym = L1_RICH_STATIC_SYMBOLS[anchor_id]
        return fresh_name if sym == "<FRESH_VAR>" else sym
    ptr = anchor_id - L1_RICH_SYM_COUNT
    if 0 <= ptr < len(active_names):
        return active_names[ptr]
    return f"__ghost_ptr_{ptr}"


def encode_rich_beat_slot_ids(beat: RichStatementBeatFrame) -> Tuple[int, int, int, int]:
    active_names = [s.name for s in beat.active_scope_before]
    spec = get_rich_op_arity_spec(beat.op_kind)
    is_tgt = spec.slot1_kind in ("LHS_ASSIGN", "LHS_EXISTING")
    s0 = RICH_OP_TO_ID.get(beat.op_kind, 0)
    s1 = encode_rich_symbol_to_anchor_id(beat.target_lhs, active_names, is_target_slot=is_tgt)
    s2 = encode_rich_symbol_to_anchor_id(beat.arg0_callee, active_names, is_target_slot=False)
    s3 = encode_rich_symbol_to_anchor_id(beat.arg1_args_ctrl, active_names, is_target_slot=False)
    return (s0, s1, s2, s3)


class RichUniversalSlotAnchorBank(nn.Module):
    """Cross-polytope orthonormal unit-sphere anchor bank (`cos <= 0.0` for all `N <= 512` in `256-D`)."""

    def __init__(self, spec: UniversalAnchorSpec = UniversalAnchorSpec()) -> None:
        super().__init__()
        self.spec = spec
        self.num_slots = spec.num_slots
        self.slot_dim = spec.slot_dim

        op_w = self._init_cross_polytope_orthonormal(NUM_RICH_OP_ANCHORS, self.slot_dim, seed=303)
        sym_w = self._init_cross_polytope_orthonormal(NUM_RICH_SYM_ANCHORS, self.slot_dim, seed=404)
        self.op_anchors = nn.Parameter(op_w, requires_grad=False)
        self.sym_anchors = nn.Parameter(sym_w, requires_grad=False)

    @staticmethod
    def _init_cross_polytope_orthonormal(n: int, dim: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float32))
        if n <= dim:
            return F.normalize(q[:n].contiguous(), p=2, dim=-1, eps=1e-6)
        if n <= 2 * dim:
            cross = torch.cat([q, -q], dim=0)[:n].contiguous()
            return F.normalize(cross, p=2, dim=-1, eps=1e-6)
        raw = torch.randn(n, dim, generator=g, dtype=torch.float32)
        return F.normalize(raw, p=2, dim=-1, eps=1e-6)

    def get_op_bank(self) -> torch.Tensor:
        with _fp32_guard(self.op_anchors.device):
            return F.normalize(self.op_anchors.float(), p=2, dim=-1, eps=1e-6)

    def get_sym_bank(self) -> torch.Tensor:
        with _fp32_guard(self.sym_anchors.device):
            return F.normalize(self.sym_anchors.float(), p=2, dim=-1, eps=1e-6)

    def embed_slot_ids(self, slot_ids: torch.Tensor) -> torch.Tensor:
        op_bank = self.get_op_bank()
        sym_bank = self.get_sym_bank()
        s0 = op_bank[slot_ids[..., 0].clamp(0, NUM_RICH_OP_ANCHORS - 1)]
        s1 = sym_bank[slot_ids[..., 1].clamp(0, NUM_RICH_SYM_ANCHORS - 1)]
        s2 = sym_bank[slot_ids[..., 2].clamp(0, NUM_RICH_SYM_ANCHORS - 1)]
        s3 = sym_bank[slot_ids[..., 3].clamp(0, NUM_RICH_SYM_ANCHORS - 1)]
        return torch.stack([s0, s1, s2, s3], dim=-2)


@torch.no_grad()
def snap_rich_slot_unconstrained(
    z_hat: torch.Tensor,
    anchor_bank: RichUniversalSlotAnchorBank,
    n_active: int,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """Baseline unconstrained independent 4-slot snapping (without `L0_RICH_ARITY_MASK`)."""
    device = z_hat.device
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    n_act = max(0, min(int(n_active), MAX_RICH_PTR_SLOTS))

    m_tgt = torch.zeros(NUM_RICH_SYM_ANCHORS, dtype=torch.bool, device=device)
    m_tgt[RICH_NONE_SYM_ID] = True
    m_tgt[RICH_RET_SYM_ID] = True
    m_tgt[RICH_BRANCH_SYM_ID] = True
    m_tgt[RICH_FRESH_SYM_ID] = True
    if n_act > 0:
        m_tgt[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True

    m_read = torch.zeros(NUM_RICH_SYM_ANCHORS, dtype=torch.bool, device=device)
    m_read[RICH_NONE_SYM_ID] = True
    m_read[len(SPECIAL_SYMBOLS) : L1_RICH_SYM_COUNT] = True
    if n_act > 0:
        m_read[L1_RICH_SYM_COUNT : L1_RICH_SYM_COUNT + n_act] = True

    with _fp32_guard(device):
        z_u = F.normalize(z_hat.float(), p=2, dim=-1, eps=1e-6)
        s0_id = int((z_u[0] @ op_bank.T).argmax().item())
        s1_id = int((z_u[1] @ sym_bank.T).masked_fill(~m_tgt, float("-inf")).argmax().item())
        s2_id = int((z_u[2] @ sym_bank.T).masked_fill(~m_read, float("-inf")).argmax().item())
        s3_id = int((z_u[3] @ sym_bank.T).masked_fill(~m_read, float("-inf")).argmax().item())
        snapped = torch.stack([op_bank[s0_id], sym_bank[s1_id], sym_bank[s2_id], sym_bank[s3_id]], dim=0)
        return snapped, (s0_id, s1_id, s2_id, s3_id)


@torch.no_grad()
def snap_rich_slot_arity_masked(
    z_hat: torch.Tensor,
    anchor_bank: RichUniversalSlotAnchorBank,
    n_active: int,
    allowed_op_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """`L0_RICH_ARITY_MASK` conditional slot-competitive snapping across `K_e = 4` slots."""
    device = z_hat.device
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    m_op = (
        allowed_op_mask.to(device=device, dtype=torch.bool)
        if allowed_op_mask is not None
        else build_rich_op_valid_mask(n_active=n_active, device=device, forbid_extra_meta_ops=True)
    )

    with _fp32_guard(device):
        z_u = F.normalize(z_hat.float(), p=2, dim=-1, eps=1e-6)
        s0_id = int((z_u[0] @ op_bank.T).masked_fill(~m_op, float("-inf")).argmax().item())
        op_spec = get_rich_op_arity_spec(s0_id)
        m1, m2, m3 = build_rich_op_arity_slot_masks(s0_id, n_active=n_active, device=device)

        s1_id = int((z_u[1] @ sym_bank.T).masked_fill(~m1, float("-inf")).argmax().item())
        if op_spec.tie_slot2_to_slot1:
            s2_id = s1_id
        else:
            s2_id = int((z_u[2] @ sym_bank.T).masked_fill(~m2, float("-inf")).argmax().item())

        if op_spec.collapse_opt_pair and s2_id == RICH_NONE_SYM_ID:
            s3_id = RICH_NONE_SYM_ID
        else:
            s3_id = int((z_u[3] @ sym_bank.T).masked_fill(~m3, float("-inf")).argmax().item())

        snapped = torch.stack([op_bank[s0_id], sym_bank[s1_id], sym_bank[s2_id], sym_bank[s3_id]], dim=0)
        return snapped, (s0_id, s1_id, s2_id, s3_id)


def check_rich_surface_op_consistency(code: str, pred_indent: int, op_kind: str) -> bool:
    """Verify Non-AR surface output matches snapped `Slot 0` indentation and statement family."""
    exp_indent, base = split_indented_op(op_kind)
    if pred_indent != exp_indent:
        return False
    s = code.strip()
    if not s:
        return False
    if base == "PASS_NOOP":
        return s == "pass"
    if base == "ELSE_BRANCH":
        return s == "else:"
    if base.startswith("RETURN_"):
        return s.startswith("return ") or s == "return"
    if base.startswith("IF_"):
        return s.startswith("if ") and s.endswith(":")
    if base.startswith("FOR_"):
        return s.startswith("for ") and " in " in s and s.endswith(":")
    if base.startswith("AUG_"):
        return any(op in s for op in ("+=", "-=", "*=", "//=", "%=", "|=", "&="))
    if base == "DICT_SETITEM":
        return "[" in s and "]" in s and "=" in s and not s.startswith(("if ", "for ", "return "))
    if base in ("ASSIGN_METH_LOWER", "RETURN_METH_LOWER"):
        return ".lower()" in s
    if base in ("ASSIGN_METH_UPPER", "RETURN_METH_UPPER"):
        return ".upper()" in s
    if base in ("ASSIGN_METH_STRIP", "RETURN_METH_STRIP"):
        return ".strip(" in s
    if base in ("EXPR_LIST_APPEND", "EXPR_LIST_EXTEND", "EXPR_CALL_0", "EXPR_CALL_1"):
        return "(" in s and s.endswith(")") and not s.startswith(("if ", "for ", "return "))
    if base.startswith(("ASSIGN_", "SELF_")):
        return "=" in s and not s.startswith(("if ", "for ", "return "))
    return True


def render_rich_slots_arity_safe(
    slot_ids: Tuple[int, int, int, int],
    active_names: Sequence[str],
    fresh_name: str = "v_new",
    extra_meta: Sequence[str] = (),
) -> Tuple[int, str]:
    """Render an arity-masked 4-slot ID tuple cleanly into `(indent_level, statement_code)`."""
    s0, s1, s2, s3 = slot_ids
    op_kind = RICH_OP_VOCAB[s0] if 0 <= s0 < len(RICH_OP_VOCAB) else "PASS_NOOP"
    indent, _ = split_indented_op(op_kind)
    lhs = decode_rich_anchor_id_to_symbol(s1, active_names, fresh_name=fresh_name)
    a0 = decode_rich_anchor_id_to_symbol(s2, active_names, fresh_name=fresh_name)
    a1 = decode_rich_anchor_id_to_symbol(s3, active_names, fresh_name=fresh_name)
    return indent, render_rich_beat_from_slots(op_kind, lhs, a0, a1, extra_meta=extra_meta)


def verify_or_repair_rich_nonar_surface(
    pred_indent: int,
    raw_code: str,
    slot_ids: Tuple[int, int, int, int],
    active_names: Sequence[str],
    fresh_name: str = "v_new",
    extra_meta: Sequence[str] = (),
    module_globals: Iterable[str] = (),
) -> Tuple[int, str, bool]:
    """Arity-guarded Non-AR Left-Brain verification returning `(indent, code, guard_triggered)`."""
    op_kind = RICH_OP_VOCAB[slot_ids[0]] if 0 <= slot_ids[0] < len(RICH_OP_VOCAB) else "PASS_NOOP"
    ver = verify_rich_statement_code(raw_code, active_names=active_names, module_globals=module_globals)
    if (
        ver.syntax_valid
        and ver.scope_valid
        and not has_adjacent_string_literals(raw_code)
        and check_rich_surface_op_consistency(raw_code, pred_indent, op_kind)
    ):
        return pred_indent, raw_code, False

    rep_indent, rep_code = render_rich_slots_arity_safe(
        slot_ids, active_names=active_names, fresh_name=fresh_name, extra_meta=extra_meta
    )
    return rep_indent, rep_code, True


# ---------------------------------------------------------------------------
# 8. Rich Execution-State Summary Encoder (`encode_rich_state_summary: Sigma_t -> R^256`)
# ---------------------------------------------------------------------------

RICH_STATE_SUMMARY_DIM: int = ExecutionStateDeltaSpec().state_summary_dim  # 256
MAX_RICH_TRACKED_VARS: int = 6  # 6 * 36 = 216 per-var dims + 40 relational dims = 256


def _is_non_bool_number(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    return isinstance(v, (int, float)) and math.isfinite(float(v))


def _check_safe_sorted(seq: Sequence[Any]) -> bool:
    if len(seq) <= 1:
        return True
    try:
        for i in range(len(seq) - 1):
            if seq[i] > seq[i + 1]:
                return False
        return True
    except TypeError:
        return False


def _check_safe_containment(needle: Any, container: Any) -> float:
    try:
        if isinstance(container, str) and isinstance(needle, str):
            return 1.0 if (len(needle) > 0 and needle in container) else 0.0
        if isinstance(container, (list, tuple)):
            return 1.0 if needle in container else 0.0
        if isinstance(container, dict) and isinstance(needle, (str, int, bool, tuple)):
            return 1.0 if needle in container else 0.0
    except Exception:
        return 0.0
    return 0.0


def encode_rich_state_summary(
    state_dict: Dict[str, Any],
    var_order: Sequence[str],
    prev_state: Optional[Dict[str, Any]] = None,
    dim: int = RICH_STATE_SUMMARY_DIM,
) -> List[float]:
    """Encode multi-type memory snapshot `Sigma_t` into a deterministic `256-D` float vector.

    Per-variable block (`6` vars x `36` dims = `[0..215]`):
      - `[0..7]`   Type tag: `[defined, is_int, is_float, is_bool, is_str, is_seq, is_dict, is_none]`
      - `[8..14]`  Numeric/length scale & buckets: `[v<-5, -5<=v<0, v==0, 0<v<=5, v>5, is_even_int, tanh(v/10)]`
      - `[15..16]` `[is_truthy, changed_from_prev]`
      - `[17..25]` String summary: `[is_empty, tanh(len/12), is_lower, is_upper, has_edge_ws,
                   digit_vs_alpha, first_char_hash, last_char_hash, has_separator]`
      - `[26..32]` List/Tuple summary: `[is_empty, tanh(len/8), all_numeric, tanh(sum/20),
                   tanh(min/10), tanh(max/10), is_sorted_asc]`
      - `[33..35]` Dict summary: `[is_empty, tanh(key_count/6), tanh(sum_numeric_vals/20)]`
    Cross-variable block (`10` pairs across top `5` vars x `4` dims = `[216..255]`):
      - `[vi > vj, vi == vj, tanh((vi - vj)/10), needle_in_container_either_way]`
    """
    vec = [0.0] * dim
    tracked = list(var_order[:MAX_RICH_TRACKED_VARS])
    scalar_proxies: List[Optional[float]] = [None] * MAX_RICH_TRACKED_VARS
    raw_vals: List[Any] = [None] * MAX_RICH_TRACKED_VARS
    present_flags: List[bool] = [False] * MAX_RICH_TRACKED_VARS

    for i, name in enumerate(tracked):
        if name not in state_dict:
            continue
        val = state_dict[name]
        raw_vals[i] = val
        present_flags[i] = True
        b = i * 36
        vec[b + 0] = 1.0  # defined

        nv: Optional[float] = None
        if isinstance(val, bool):
            vec[b + 3] = 1.0
            nv = 1.0 if val else 0.0
        elif isinstance(val, int):
            vec[b + 1] = 1.0
            nv = max(-1e6, min(1e6, float(val)))
            vec[b + 13] = 1.0 if (val % 2 == 0) else 0.0
        elif isinstance(val, float):
            vec[b + 2] = 1.0
            nv = max(-1e6, min(1e6, val)) if math.isfinite(val) else 0.0
        elif isinstance(val, str):
            vec[b + 4] = 1.0
            slen = len(val)
            nv = float(slen)
            vec[b + 17] = 1.0 if slen == 0 else 0.0
            vec[b + 18] = math.tanh(slen / 12.0)
            vec[b + 19] = 1.0 if val.islower() else 0.0
            vec[b + 20] = 1.0 if val.isupper() else 0.0
            vec[b + 21] = 1.0 if (val != val.strip()) else 0.0
            vec[b + 22] = 1.0 if val.isdigit() else (-1.0 if val.isalpha() else 0.0)
            if slen > 0:
                vec[b + 23] = ((ord(val[0]) * 131) % 17) / 8.0 - 1.0
                vec[b + 24] = ((ord(val[-1]) * 137) % 17) / 8.0 - 1.0
            vec[b + 25] = 1.0 if any(sep in val for sep in (" ", "_", "-", "/")) else 0.0
        elif isinstance(val, (list, tuple)):
            vec[b + 5] = 1.0
            seq = list(val[:32])
            llen = len(val)
            nv = float(llen)
            vec[b + 26] = 1.0 if llen == 0 else 0.0
            vec[b + 27] = math.tanh(llen / 8.0)
            nums = [float(x) for x in seq if _is_non_bool_number(x)]
            if seq and len(nums) == len(seq):
                vec[b + 28] = 1.0
            if nums:
                vec[b + 29] = math.tanh(sum(nums) / 20.0)
                vec[b + 30] = math.tanh(min(nums) / 10.0)
                vec[b + 31] = math.tanh(max(nums) / 10.0)
            vec[b + 32] = 1.0 if _check_safe_sorted(seq) else 0.0
        elif isinstance(val, dict):
            vec[b + 6] = 1.0
            dlen = len(val)
            nv = float(dlen)
            vec[b + 33] = 1.0 if dlen == 0 else 0.0
            vec[b + 34] = math.tanh(dlen / 6.0)
            dnums = [float(v) for v in list(val.values())[:32] if _is_non_bool_number(v)]
            if dnums:
                vec[b + 35] = math.tanh(sum(dnums) / 20.0)
        elif val is None:
            vec[b + 7] = 1.0

        scalar_proxies[i] = nv
        if nv is not None and math.isfinite(nv):
            if nv < -5.0:
                vec[b + 8] = 1.0
            elif nv < 0.0:
                vec[b + 9] = 1.0
            elif nv == 0.0:
                vec[b + 10] = 1.0
            elif nv <= 5.0:
                vec[b + 11] = 1.0
            else:
                vec[b + 12] = 1.0
            vec[b + 14] = math.tanh(nv / 10.0)

        try:
            vec[b + 15] = 1.0 if bool(val) else 0.0
        except Exception:
            vec[b + 15] = 0.0

        if prev_state is not None:
            changed = (name not in prev_state) or (prev_state[name] != val)
            vec[b + 16] = 1.0 if changed else 0.0

    # Cross-variable relational & membership summary across top 5 tracked vars (10 pairs x 4 = 40 dims)
    p_idx = 0
    for i in range(5):
        for j in range(i + 1, 5):
            off = 216 + p_idx * 4
            if off + 3 < dim and present_flags[i] and present_flags[j]:
                vi = scalar_proxies[i]
                vj = scalar_proxies[j]
                if vi is not None and vj is not None:
                    vec[off + 0] = 1.0 if vi > vj else 0.0
                    vec[off + 1] = 1.0 if abs(vi - vj) < 1e-9 else 0.0
                    vec[off + 2] = math.tanh((vi - vj) / 10.0)
                in_flag = max(
                    _check_safe_containment(raw_vals[i], raw_vals[j]),
                    _check_safe_containment(raw_vals[j], raw_vals[i]),
                )
                vec[off + 3] = in_flag
            p_idx += 1

    return vec
