"""Deterministic L0 Python AST Statement-Beat Compiler, Scope Tracker & Anonymizer.

Compiles Python functions into `UniversalAnchorSpec`-aligned 4-slot statement frames:
    [OP_AST_KIND, TARGET_LHS, ARG0_CALLEE, ARG1_ARGS_CTRL]
matching `SlotRole`:
    [OP_OR_PRED, TARGET_OR_ARG0, PRIMARY_OR_ARG1, SECONDARY_OR_META]

Provides:
- Deterministic `ast` statement-beat chunker enforcing `<= max_beat_tokens` (default 20, `#120`)
- Lexical scope tracker (`A_active`) with coarse type tags
- Deterministic surface tokenizer/detokenizer with `A_active` pointer slots
- Syntax (`ast.parse`), undefined-name (`scope_valid`), and `LineCopyTrap` verifier
- Real local Python `stdlib` + `HollyShit` file-disjoint corpus collector (0% file overlap)
- Strict AST anonymizer (`anonymize_function_ast`) stripping docstrings, annotations, and all
  local/parameter/function identifiers to `fn_01..fn_32` and `v0, v1, ...`
"""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import os
import random
import re
import sysconfig
import tokenize
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from code_anchor.protocol import ActiveSymbolPoolSpec, SlotRole, UniversalAnchorSpec

# ---------------------------------------------------------------------------
# 1. Closed L0/L1 Vocabularies (AST Ops, Safe Builtins, Surface Syntax Tokens)
# ---------------------------------------------------------------------------

OP_VOCAB: Tuple[str, ...] = (
    "UNK_OP",
    "PASS_NOOP",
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
    "ASSIGN_LSHIFT",
    "ASSIGN_RSHIFT",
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
    "ASSIGN_SUBSCRIPT",
    "ASSIGN_ATTR",
    "ASSIGN_CALL_0",
    "ASSIGN_CALL_1",
    "ASSIGN_CALL_2",
    "ASSIGN_LIST",
    "ASSIGN_TUPLE",
    "ASSIGN_DICT_EMPTY",
    "AUG_ADD",
    "AUG_SUB",
    "AUG_MUL",
    "AUG_FLOORDIV",
    "AUG_MOD",
    "AUG_BITOR",
    "AUG_BITAND",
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
    "FOR_ITER",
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
    "RETURN_UNARY_NEG",
    "RETURN_UNARY_NOT",
    "RETURN_CALL_0",
    "RETURN_CALL_1",
    "RETURN_CALL_2",
    "EXPR_CALL_0",
    "EXPR_CALL_1",
    "EXPR_CALL_2",
)
OP_TO_ID: Dict[str, int] = {op: idx for idx, op in enumerate(OP_VOCAB)}

SPECIAL_SYMBOLS: Tuple[str, ...] = (
    "<NONE>",
    "<RET>",
    "<BRANCH>",
    "<FRESH_VAR>",
    "<UNK_SYM>",
)

TYPE_TAGS: Tuple[str, ...] = (
    "ANY",
    "INT",
    "FLOAT",
    "BOOL",
    "STR",
    "LIST",
    "TUPLE",
    "DICT",
    "NONE",
    "CALLABLE",
)
TYPE_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(TYPE_TAGS)}

PYTHON_SAFE_BUILTINS: Tuple[str, ...] = (
    "abs",
    "all",
    "any",
    "bool",
    "chr",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "ord",
    "pow",
    "range",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "True",
    "False",
    "None",
)
PYTHON_SAFE_BUILTINS_SET: Set[str] = set(PYTHON_SAFE_BUILTINS)

# Additional common Python stdlib/runtime builtins recognized as defined during scope auditing
PYTHON_ALL_BUILTINS_SET: Set[str] = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))

L1_CANONICAL_LITERALS: Tuple[str, ...] = (
    "LIT:0",
    "LIT:1",
    "LIT:2",
    "LIT:3",
    "LIT:4",
    "LIT:5",
    "LIT:6",
    "LIT:7",
    "LIT:8",
    "LIT:9",
    "LIT:10",
    "LIT:-1",
    "LIT:True",
    "LIT:False",
    "LIT:None",
    "LIT:''",
    "LIT:[]",
    "LIT:{}",
    "LIT:<INT>",
    "LIT:<FLOAT>",
    "LIT:<STR>",
)

# Shared L1 static symbol table (specials + safe builtins + canonical literals)
L1_STATIC_SYMBOLS: Tuple[str, ...] = SPECIAL_SYMBOLS + PYTHON_SAFE_BUILTINS + L1_CANONICAL_LITERALS
L1_SYM_TO_ID: Dict[str, int] = {s: i for i, s in enumerate(L1_STATIC_SYMBOLS)}

MAX_PTR_SLOTS: int = ActiveSymbolPoolSpec().max_active_symbols  # 64

# Closed surface syntax token vocabulary for Non-AR Left-Brain realization (<= 20 tokens/beat)
_SYNTAX_BASE_TOKENS: Tuple[str, ...] = (
    "<PAD>",
    "<EOS>",
    "<UNK>",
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
    "<<",
    ">>",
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
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "-1",
    "''",
    "<LIT_INT>",
    "<LIT_FLOAT>",
    "<LIT_STR>",
) + tuple(b for b in PYTHON_SAFE_BUILTINS if b not in ("True", "False", "None"))

SYNTAX_TOKEN_VOCAB: Tuple[str, ...] = _SYNTAX_BASE_TOKENS + tuple(
    f"<PTR_{i}>" for i in range(MAX_PTR_SLOTS)
)
SYNTAX_TOK_TO_ID: Dict[str, int] = {tok: i for i, tok in enumerate(SYNTAX_TOKEN_VOCAB)}
SYNTAX_ID_TO_TOK: Tuple[str, ...] = SYNTAX_TOKEN_VOCAB

PAD_TOK_ID: int = SYNTAX_TOK_TO_ID["<PAD>"]
EOS_TOK_ID: int = SYNTAX_TOK_TO_ID["<EOS>"]
UNK_TOK_ID: int = SYNTAX_TOK_TO_ID["<UNK>"]
FRESH_LHS_TOK_ID: int = SYNTAX_TOK_TO_ID["<FRESH_LHS>"]
GHOST_VAR_TOK_ID: int = SYNTAX_TOK_TO_ID["<GHOST_VAR>"]

_BINOP_MAP: Dict[type, Tuple[str, str]] = {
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
    ast.LShift: ("LSHIFT", "<<"),
    ast.RShift: ("RSHIFT", ">>"),
}

_CMPOP_MAP: Dict[type, Tuple[str, str]] = {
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

_UNARYOP_MAP: Dict[type, Tuple[str, str]] = {
    ast.USub: ("UNARY_NEG", "-"),
    ast.Not: ("UNARY_NOT", "not "),
    ast.Invert: ("UNARY_INV", "~"),
}


# ---------------------------------------------------------------------------
# 2. Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActiveSymbol:
    """One live lexical symbol entry in `A_active`."""

    name: str
    slot_idx: int
    type_tag: str = "ANY"
    defined_at_beat: int = -1
    is_param: bool = False
    is_global: bool = False


@dataclass(frozen=True)
class StatementBeatFrame:
    """Single statement beat compiled to the Universal 4-Slot Anchor Frame."""

    beat_idx: int
    op_kind: str
    target_lhs: str
    arg0_callee: str
    arg1_args_ctrl: str
    extra_meta: Tuple[str, ...]
    raw_code: str
    canonical_code: str
    surface_tokens: Tuple[str, ...]
    active_scope_before: Tuple[ActiveSymbol, ...]
    active_scope_after: Tuple[ActiveSymbol, ...]
    slot_roles: Tuple[SlotRole, ...] = UniversalAnchorSpec().slot_order

    def as_slot_tuple(self) -> Tuple[str, str, str, str]:
        return (self.op_kind, self.target_lhs, self.arg0_callee, self.arg1_args_ctrl)


@dataclass(frozen=True)
class CompiledFunction:
    """A Python function compiled into deterministic 4-slot statement beats."""

    source_file: str
    func_name: str
    params: Tuple[str, ...]
    beats: Tuple[StatementBeatFrame, ...]
    module_globals: Tuple[str, ...]
    ast_template_hash: str


@dataclass(frozen=True)
class StatementVerification:
    """Hard deterministic verifier output for a generated Python statement."""

    syntax_valid: bool
    scope_valid: bool
    undefined_names: Tuple[str, ...]
    is_line_copy_prev: bool
    is_line_copy_any: bool
    normalized_code: str


# ---------------------------------------------------------------------------
# 3. Helper Utilities (Atomic Extraction, Type Inference, Rendering)
# ---------------------------------------------------------------------------


def _canonical_literal_symbol(val: Any) -> str:
    if val is None:
        return "LIT:None"
    if isinstance(val, bool):
        return f"LIT:{val}"
    if isinstance(val, int):
        cand = f"LIT:{val}"
        return cand if cand in L1_SYM_TO_ID else "LIT:<INT>"
    if isinstance(val, float):
        return "LIT:<FLOAT>"
    if isinstance(val, str):
        if val == "":
            return "LIT:''"
        return "LIT:<STR>"
    return "<UNK_SYM>"


def _literal_to_code(sym: str) -> str:
    if not sym.startswith("LIT:"):
        return sym
    body = sym[4:]
    if body == "<INT>":
        return "0"
    if body == "<FLOAT>":
        return "0.0"
    if body == "<STR>":
        return "''"
    return body


def _extract_atomic_symbol(node: ast.AST) -> Optional[Tuple[str, str]]:
    """Extract `(symbol_str, inferred_type_tag)` if `node` is an atomic operand."""
    if isinstance(node, ast.Name):
        return node.id, "ANY"
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None:
            return "LIT:None", "NONE"
        if isinstance(v, bool):
            return f"LIT:{v}", "BOOL"
        if isinstance(v, int):
            return _canonical_literal_symbol(v), "INT"
        if isinstance(v, float):
            return _canonical_literal_symbol(v), "FLOAT"
        if isinstance(v, str) and len(v) <= 24:
            return _canonical_literal_symbol(v), "STR"
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
            return _canonical_literal_symbol(-int(node.operand.value)), "INT"
    if isinstance(node, ast.List) and len(node.elts) == 0:
        return "LIT:[]", "LIST"
    if isinstance(node, ast.Dict) and len(node.keys) == 0:
        return "LIT:{}", "DICT"
    return None


def _count_python_tokens(src: str) -> int:
    try:
        toks = [
            t
            for t in tokenize.generate_tokens(io.StringIO(src).readline)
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
        return len(toks)
    except Exception:
        return 999


def _infer_rhs_type(expr: Optional[ast.AST], scope_types: Dict[str, str]) -> str:
    if expr is None:
        return "NONE"
    if isinstance(expr, ast.Constant):
        if expr.value is None:
            return "NONE"
        if isinstance(expr.value, bool):
            return "BOOL"
        if isinstance(expr.value, int):
            return "INT"
        if isinstance(expr.value, float):
            return "FLOAT"
        if isinstance(expr.value, str):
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
    if isinstance(expr, ast.BinOp):
        lt = _infer_rhs_type(expr.left, scope_types)
        rt = _infer_rhs_type(expr.right, scope_types)
        if isinstance(expr.op, ast.Div):
            return "FLOAT"
        if lt == "INT" and rt == "INT":
            return "INT"
        if "FLOAT" in (lt, rt):
            return "FLOAT"
        if lt == "STR" and rt == "STR":
            return "STR"
        return lt if lt != "ANY" else rt
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        fn = expr.func.id
        if fn in ("len", "int", "ord"):
            return "INT"
        if fn in ("float",):
            return "FLOAT"
        if fn in ("bool", "any", "all", "isinstance"):
            return "BOOL"
        if fn in ("str", "chr"):
            return "STR"
        if fn in ("list", "sorted", "range"):
            return "LIST"
        if fn in ("tuple", "divmod"):
            return "TUPLE"
        if fn in ("dict",):
            return "DICT"
    return "ANY"


def render_beat_from_slots(
    op_kind: str,
    target_lhs: str,
    arg0_callee: str,
    arg1_args_ctrl: str,
    extra_meta: Sequence[str] = (),
) -> str:
    """Deterministically render a 4-slot frame back into a syntactically valid Python statement."""
    lhs = target_lhs if target_lhs not in SPECIAL_SYMBOLS else "tmp_v"
    a0 = _literal_to_code(arg0_callee) if arg0_callee not in SPECIAL_SYMBOLS else "0"
    a1 = _literal_to_code(arg1_args_ctrl) if arg1_args_ctrl not in SPECIAL_SYMBOLS else "0"

    if op_kind == "PASS_NOOP":
        return "pass"
    if op_kind in ("ASSIGN_CONST", "ASSIGN_VAR"):
        return f"{lhs} = {a0}"
    if op_kind == "ASSIGN_DICT_EMPTY":
        return f"{lhs} = {{}}"
    if op_kind == "ASSIGN_LIST":
        if arg0_callee == "<NONE>":
            return f"{lhs} = []"
        if arg1_args_ctrl == "<NONE>":
            return f"{lhs} = [{a0}]"
        return f"{lhs} = [{a0}, {a1}]"
    if op_kind == "ASSIGN_TUPLE":
        if arg0_callee == "<NONE>":
            return f"{lhs} = ()"
        if arg1_args_ctrl == "<NONE>":
            return f"{lhs} = ({a0},)"
        return f"{lhs} = ({a0}, {a1})"
    if op_kind == "ASSIGN_SUBSCRIPT":
        return f"{lhs} = {a0}[{a1}]"
    if op_kind == "ASSIGN_ATTR":
        attr = extra_meta[0] if extra_meta else (arg1_args_ctrl if arg1_args_ctrl not in SPECIAL_SYMBOLS else "x")
        return f"{lhs} = {a0}.{attr}"

    # Binary Assign ops
    for _, (name, sym) in _BINOP_MAP.items():
        if op_kind == f"ASSIGN_{name}":
            return f"{lhs} = {a0} {sym} {a1}"
        if op_kind == f"AUG_{name}":
            return f"{lhs} {sym}= {a1 if arg1_args_ctrl != '<NONE>' else a0}"
        if op_kind == f"RETURN_{name}":
            return f"return {a0} {sym} {a1}"

    # Unary Assign/Return ops
    for _, (name, sym) in _UNARYOP_MAP.items():
        if op_kind == f"ASSIGN_{name}":
            return f"{lhs} = {sym}{a0}"
        if op_kind == f"RETURN_{name}":
            return f"return {sym}{a0}"

    # Compare Assign/If/Return ops
    for _, (name, sym) in _CMPOP_MAP.items():
        if op_kind == f"ASSIGN_COMPARE_{name}":
            return f"{lhs} = {a0} {sym} {a1}"
        if op_kind == f"IF_{name}":
            return f"if {a0} {sym} {a1}:"
        if op_kind == f"RETURN_COMPARE_{name}":
            return f"return {a0} {sym} {a1}"

    if op_kind == "IF_TRUTHY":
        return f"if {a0}:"
    if op_kind == "IF_NOT":
        return f"if not {a0}:"
    if op_kind == "FOR_ITER":
        return f"for {lhs} in {a0}:"

    if op_kind == "RETURN_NONE":
        return "return None"
    if op_kind == "RETURN_VAL":
        return f"return {a0}"

    # Call ops
    if op_kind == "ASSIGN_CALL_0":
        return f"{lhs} = {a0}()"
    if op_kind == "ASSIGN_CALL_1":
        return f"{lhs} = {a0}({a1})"
    if op_kind == "ASSIGN_CALL_2":
        a2 = _literal_to_code(extra_meta[0]) if extra_meta else a1
        return f"{lhs} = {a0}({a1}, {a2})"
    if op_kind == "RETURN_CALL_0":
        return f"return {a0}()"
    if op_kind == "RETURN_CALL_1":
        return f"return {a0}({a1})"
    if op_kind == "RETURN_CALL_2":
        a2 = _literal_to_code(extra_meta[0]) if extra_meta else a1
        return f"return {a0}({a1}, {a2})"
    if op_kind == "EXPR_CALL_0":
        return f"{a0}()"
    if op_kind == "EXPR_CALL_1":
        return f"{a0}({a1})"
    if op_kind == "EXPR_CALL_2":
        a2 = _literal_to_code(extra_meta[0]) if extra_meta else a1
        return f"{a0}({a1}, {a2})"

    return "pass"


def _compile_single_stmt(
    stmt: ast.stmt,
    scope_types: Dict[str, str],
) -> Optional[Tuple[str, str, str, str, Tuple[str, ...], Optional[Tuple[str, str]]]]:
    """Compile one AST statement into `(op, lhs, arg0, arg1, extra_meta, newly_bound)`.

    Returns `None` if the statement is outside the faithful 4-slot subset.
    """
    if isinstance(stmt, ast.Pass):
        return ("PASS_NOOP", "<NONE>", "<NONE>", "<NONE>", (), None)

    if isinstance(stmt, ast.Assign):
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            return None
        lhs = stmt.targets[0].id
        val = stmt.value
        inferred = _infer_rhs_type(val, scope_types)

        atom = _extract_atomic_symbol(val)
        if atom is not None:
            sym, ty = atom
            op = "ASSIGN_VAR" if isinstance(val, ast.Name) else "ASSIGN_CONST"
            return (op, lhs, sym, "<NONE>", (), (lhs, ty if ty != "ANY" else inferred))

        if isinstance(val, ast.BinOp) and type(val.op) in _BINOP_MAP:
            la = _extract_atomic_symbol(val.left)
            ra = _extract_atomic_symbol(val.right)
            if la is not None and ra is not None:
                op_name = f"ASSIGN_{_BINOP_MAP[type(val.op)][0]}"
                return (op_name, lhs, la[0], ra[0], (), (lhs, inferred))

        if isinstance(val, ast.UnaryOp) and type(val.op) in _UNARYOP_MAP:
            oa = _extract_atomic_symbol(val.operand)
            if oa is not None:
                op_name = f"ASSIGN_{_UNARYOP_MAP[type(val.op)][0]}"
                return (op_name, lhs, oa[0], "<NONE>", (), (lhs, inferred))

        if (
            isinstance(val, ast.Compare)
            and len(val.ops) == 1
            and len(val.comparators) == 1
            and type(val.ops[0]) in _CMPOP_MAP
        ):
            la = _extract_atomic_symbol(val.left)
            ra = _extract_atomic_symbol(val.comparators[0])
            if la is not None and ra is not None:
                op_name = f"ASSIGN_COMPARE_{_CMPOP_MAP[type(val.ops[0])][0]}"
                return (op_name, lhs, la[0], ra[0], (), (lhs, "BOOL"))

        if isinstance(val, ast.Subscript):
            va = _extract_atomic_symbol(val.value)
            sa = _extract_atomic_symbol(val.slice)
            if va is not None and sa is not None:
                return ("ASSIGN_SUBSCRIPT", lhs, va[0], sa[0], (), (lhs, "ANY"))

        if isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
            return ("ASSIGN_ATTR", lhs, val.value.id, "<NONE>", (val.attr,), (lhs, "ANY"))

        if isinstance(val, ast.List) and len(val.elts) <= 2:
            ea = [_extract_atomic_symbol(e) for e in val.elts]
            if all(e is not None for e in ea):
                a0 = ea[0][0] if len(ea) >= 1 else "<NONE>"
                a1 = ea[1][0] if len(ea) >= 2 else "<NONE>"
                return ("ASSIGN_LIST", lhs, a0, a1, (), (lhs, "LIST"))

        if isinstance(val, ast.Tuple) and len(val.elts) <= 2:
            ea = [_extract_atomic_symbol(e) for e in val.elts]
            if all(e is not None for e in ea):
                a0 = ea[0][0] if len(ea) >= 1 else "<NONE>"
                a1 = ea[1][0] if len(ea) >= 2 else "<NONE>"
                return ("ASSIGN_TUPLE", lhs, a0, a1, (), (lhs, "TUPLE"))

        if isinstance(val, ast.Dict) and len(val.keys) == 0:
            return ("ASSIGN_DICT_EMPTY", lhs, "<NONE>", "<NONE>", (), (lhs, "DICT"))

        if isinstance(val, ast.Call) and not val.keywords and len(val.args) <= 2:
            if isinstance(val.func, ast.Name):
                callee = val.func.id
                args_ex = [_extract_atomic_symbol(a) for a in val.args]
                if all(a is not None for a in args_ex):
                    if len(args_ex) == 0:
                        return ("ASSIGN_CALL_0", lhs, callee, "<NONE>", (), (lhs, inferred))
                    if len(args_ex) == 1:
                        return ("ASSIGN_CALL_1", lhs, callee, args_ex[0][0], (), (lhs, inferred))
                    return (
                        "ASSIGN_CALL_2",
                        lhs,
                        callee,
                        args_ex[0][0],
                        (args_ex[1][0],),
                        (lhs, inferred),
                    )
        return None

    if isinstance(stmt, ast.AugAssign):
        if not isinstance(stmt.target, ast.Name) or type(stmt.op) not in _BINOP_MAP:
            return None
        op_tag = f"AUG_{_BINOP_MAP[type(stmt.op)][0]}"
        if op_tag not in OP_TO_ID:
            return None
        va = _extract_atomic_symbol(stmt.value)
        if va is None:
            return None
        lhs = stmt.target.id
        return (op_tag, lhs, lhs, va[0], (), (lhs, scope_types.get(lhs, "ANY")))

    if isinstance(stmt, ast.Return):
        val = stmt.value
        if val is None:
            return ("RETURN_NONE", "<RET>", "<NONE>", "<NONE>", (), None)
        atom = _extract_atomic_symbol(val)
        if atom is not None:
            return ("RETURN_VAL", "<RET>", atom[0], "<NONE>", (), None)
        if isinstance(val, ast.BinOp) and type(val.op) in _BINOP_MAP:
            op_tag = f"RETURN_{_BINOP_MAP[type(val.op)][0]}"
            if op_tag in OP_TO_ID:
                la = _extract_atomic_symbol(val.left)
                ra = _extract_atomic_symbol(val.right)
                if la is not None and ra is not None:
                    return (op_tag, "<RET>", la[0], ra[0], (), None)
        if isinstance(val, ast.UnaryOp) and type(val.op) in _UNARYOP_MAP:
            op_tag = f"RETURN_{_UNARYOP_MAP[type(val.op)][0]}"
            if op_tag in OP_TO_ID:
                oa = _extract_atomic_symbol(val.operand)
                if oa is not None:
                    return (op_tag, "<RET>", oa[0], "<NONE>", (), None)
        if (
            isinstance(val, ast.Compare)
            and len(val.ops) == 1
            and len(val.comparators) == 1
            and type(val.ops[0]) in _CMPOP_MAP
        ):
            op_tag = f"RETURN_COMPARE_{_CMPOP_MAP[type(val.ops[0])][0]}"
            if op_tag in OP_TO_ID:
                la = _extract_atomic_symbol(val.left)
                ra = _extract_atomic_symbol(val.comparators[0])
                if la is not None and ra is not None:
                    return (op_tag, "<RET>", la[0], ra[0], (), None)
        if isinstance(val, ast.Call) and not val.keywords and len(val.args) <= 2 and isinstance(val.func, ast.Name):
            args_ex = [_extract_atomic_symbol(a) for a in val.args]
            if all(a is not None for a in args_ex):
                callee = val.func.id
                if len(args_ex) == 0:
                    return ("RETURN_CALL_0", "<RET>", callee, "<NONE>", (), None)
                if len(args_ex) == 1:
                    return ("RETURN_CALL_1", "<RET>", callee, args_ex[0][0], (), None)
                return ("RETURN_CALL_2", "<RET>", callee, args_ex[0][0], (args_ex[1][0],), None)
        return None

    if isinstance(stmt, ast.If):
        test = stmt.test
        atom = _extract_atomic_symbol(test)
        if atom is not None:
            return ("IF_TRUTHY", "<BRANCH>", atom[0], "<NONE>", (), None)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            oa = _extract_atomic_symbol(test.operand)
            if oa is not None:
                return ("IF_NOT", "<BRANCH>", oa[0], "<NONE>", (), None)
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and len(test.comparators) == 1
            and type(test.ops[0]) in _CMPOP_MAP
        ):
            la = _extract_atomic_symbol(test.left)
            ra = _extract_atomic_symbol(test.comparators[0])
            if la is not None and ra is not None:
                op_tag = f"IF_{_CMPOP_MAP[type(test.ops[0])][0]}"
                return (op_tag, "<BRANCH>", la[0], ra[0], (), None)
        return None

    if isinstance(stmt, ast.For):
        if isinstance(stmt.target, ast.Name):
            ia = _extract_atomic_symbol(stmt.iter)
            if ia is not None:
                return ("FOR_ITER", stmt.target.id, ia[0], "<NONE>", (), (stmt.target.id, "ANY"))
        return None

    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        val = stmt.value
        if not val.keywords and len(val.args) <= 2 and isinstance(val.func, ast.Name):
            args_ex = [_extract_atomic_symbol(a) for a in val.args]
            if all(a is not None for a in args_ex):
                callee = val.func.id
                if len(args_ex) == 0:
                    return ("EXPR_CALL_0", "<NONE>", callee, "<NONE>", (), None)
                if len(args_ex) == 1:
                    return ("EXPR_CALL_1", "<NONE>", callee, args_ex[0][0], (), None)
                return ("EXPR_CALL_2", "<NONE>", callee, args_ex[0][0], (args_ex[1][0],), None)

    return None


def _flatten_function_stmts(body: Sequence[ast.stmt]) -> List[ast.stmt]:
    out: List[ast.stmt] = []
    for s in body:
        # Skip docstring statements
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            continue
        out.append(s)
        if isinstance(s, ast.If):
            out.extend(_flatten_function_stmts(s.body))
            if s.orelse:
                out.extend(_flatten_function_stmts(s.orelse))
        elif isinstance(s, ast.For):
            out.extend(_flatten_function_stmts(s.body))
    return out


# ---------------------------------------------------------------------------
# 4. Surface Tokenizer & Detokenizer (`<= 20` tokens per beat, `#120`)
# ---------------------------------------------------------------------------


def tokenize_statement_surface(
    code: str,
    active_names: Sequence[str],
    max_beat_tokens: int = 20,
    target_fresh_name: Optional[str] = None,
) -> Tuple[List[int], List[str]]:
    """Tokenize a single Python statement into closed L0/L1 syntax + `<PTR_i>` pointer IDs."""
    active_map = {name: idx for idx, name in enumerate(active_names[:MAX_PTR_SLOTS])}
    tok_strs: List[str] = []
    tok_ids: List[int] = []
    try:
        gen = tokenize.generate_tokens(io.StringIO(code).readline)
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
        return [EOS_TOK_ID] + [PAD_TOK_ID] * (max_beat_tokens - 1), ["<EOS>"]

    for idx, t in enumerate(tokens):
        s = t.string
        if t.type == tokenize.NAME:
            if s in SYNTAX_TOK_TO_ID:
                tok = s
            elif s in active_map:
                tok = f"<PTR_{active_map[s]}>"
            elif target_fresh_name is not None and s == target_fresh_name and idx == 0:
                tok = "<FRESH_LHS>"
            elif target_fresh_name is not None and s == target_fresh_name and idx == 1 and tok_strs and tok_strs[0] == "for":
                tok = "<FRESH_LHS>"
            else:
                tok = "<FRESH_LHS>" if idx == 0 else "<GHOST_VAR>"
        elif t.type == tokenize.NUMBER:
            if s in SYNTAX_TOK_TO_ID:
                tok = s
            elif "." in s or "e" in s.lower():
                tok = "<LIT_FLOAT>"
            else:
                tok = "<LIT_INT>"
        elif t.type == tokenize.STRING:
            tok = "''" if s in ("''", '""') else "<LIT_STR>"
        elif s in SYNTAX_TOK_TO_ID:
            tok = s
        else:
            tok = "<UNK>"

        tok_strs.append(tok)
        tok_ids.append(SYNTAX_TOK_TO_ID.get(tok, UNK_TOK_ID))
        if len(tok_ids) >= max_beat_tokens - 1:
            break

    tok_strs.append("<EOS>")
    tok_ids.append(EOS_TOK_ID)
    while len(tok_ids) < max_beat_tokens:
        tok_ids.append(PAD_TOK_ID)
    return tok_ids[:max_beat_tokens], tok_strs


def detokenize_statement_surface(
    token_ids: Sequence[int],
    active_names: Sequence[str],
    fresh_name: str = "v_new",
) -> str:
    """Reconstruct executable Python statement code from Non-AR predicted token IDs.

    Crucially, out-of-range `<PTR_k>` pointers (when `k >= len(active_names)`) or
    `<GHOST_VAR>` are rendered as `__ghost_ptr_{k}` so the scope verifier honestly catches
    ghost variables rather than silently masking them away!
    """
    pieces: List[str] = []
    for tid in token_ids:
        if tid == EOS_TOK_ID or tid == PAD_TOK_ID:
            break
        if tid < 0 or tid >= len(SYNTAX_ID_TO_TOK):
            pieces.append("__unk_tok")
            continue
        tok = SYNTAX_ID_TO_TOK[tid]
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
        return ""

    # Clean Python token joining preserving operators, calls, subscripts, and headers
    no_space_before = {")", "]", "}", ",", ":", ".", "("}
    no_space_after = {"(", "[", "{", "."}
    out = pieces[0]
    for i in range(1, len(pieces)):
        prev = pieces[i - 1]
        cur = pieces[i]
        # Function call `f(` or subscript `a[` has no space
        if cur == "(" and (prev.isidentifier() or prev in (")", "]")):
            out += cur
        elif cur == "[" and (prev.isidentifier() or prev in (")", "]")):
            out += cur
        elif cur in no_space_before and cur != "(":
            out += cur
        elif prev in no_space_after:
            out += cur
        elif prev == "-" and (i == 1 or pieces[i - 2] in ("=", "return", "(", ",", "[", ":")):
            out += cur
        elif prev == "~":
            out += cur
        else:
            out += " " + cur
    return out.strip()


# ---------------------------------------------------------------------------
# 5. Function Compilation & Hard Statement Verifier
# ---------------------------------------------------------------------------


def _structural_template_hash(beats: Sequence[Tuple[str, str, str, str]]) -> str:
    """Compute AST template hash (ops + slot-type pattern, ignoring concrete identifier names)."""
    sig_parts = []
    for op, lhs, a0, a1 in beats:
        s_lhs = lhs if lhs in SPECIAL_SYMBOLS else "VAR"
        s_a0 = a0 if (a0 in SPECIAL_SYMBOLS or a0.startswith("LIT:") or a0 in PYTHON_SAFE_BUILTINS_SET) else "VAR"
        s_a1 = a1 if (a1 in SPECIAL_SYMBOLS or a1.startswith("LIT:") or a1 in PYTHON_SAFE_BUILTINS_SET) else "VAR"
        sig_parts.append(f"{op}|{s_lhs}|{s_a0}|{s_a1}")
    raw = "\n".join(sig_parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def compile_function_ast(
    func_node: ast.FunctionDef,
    source_file: str = "",
    max_beat_tokens: int = 20,
    module_globals: Sequence[str] = (),
) -> Optional[CompiledFunction]:
    """Compile an `ast.FunctionDef` into deterministic 4-slot beats with lexical scope tracking."""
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
        if len(active_order) >= MAX_PTR_SLOTS:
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
    flat_stmts = _flatten_function_stmts(func_node.body)

    # Pre-register referenced module globals that exist in `module_globals`
    for s in flat_stmts:
        for sub in ast.walk(s):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id in mod_globals_set and sub.id not in active_meta:
                    _add_symbol(sub.id, "ANY", beat_idx=-1, is_global=True)

    beats: List[StatementBeatFrame] = []
    for raw_stmt in flat_stmts:
        compiled = _compile_single_stmt(raw_stmt, scope_types)
        if compiled is None:
            continue
        op_kind, lhs, arg0, arg1, extra_meta, newly_bound = compiled
        canonical = render_beat_from_slots(op_kind, lhs, arg0, arg1, extra_meta)
        try:
            raw_line = ast.unparse(raw_stmt).splitlines()[0]
        except Exception:
            raw_line = canonical

        if _count_python_tokens(canonical) > max_beat_tokens:
            continue

        scope_before = tuple(active_meta[n] for n in active_order)
        active_names_before = [sym.name for sym in scope_before]

        # Reject beats that read undefined external names not in scope/builtins
        ver = verify_statement_code(
            canonical,
            active_names=active_names_before,
            prev_statements=(),
            module_globals=mod_globals_set,
        )
        if not ver.syntax_valid or not ver.scope_valid:
            continue

        fresh_target = lhs if (lhs not in SPECIAL_SYMBOLS and lhs not in active_meta) else None
        _, surf_toks = tokenize_statement_surface(
            canonical,
            active_names=active_names_before,
            max_beat_tokens=max_beat_tokens,
            target_fresh_name=fresh_target,
        )
        if len(surf_toks) > max_beat_tokens:
            continue

        beat_idx = len(beats)
        if newly_bound is not None:
            _add_symbol(newly_bound[0], newly_bound[1], beat_idx=beat_idx)
        scope_after = tuple(active_meta[n] for n in active_order)

        beats.append(
            StatementBeatFrame(
                beat_idx=beat_idx,
                op_kind=op_kind,
                target_lhs=lhs,
                arg0_callee=arg0,
                arg1_args_ctrl=arg1,
                extra_meta=extra_meta,
                raw_code=raw_line,
                canonical_code=canonical,
                surface_tokens=tuple(surf_toks),
                active_scope_before=scope_before,
                active_scope_after=scope_after,
            )
        )

    if not beats:
        return None

    t_hash = _structural_template_hash([b.as_slot_tuple() for b in beats])
    return CompiledFunction(
        source_file=source_file,
        func_name=func_node.name,
        params=tuple(params),
        beats=tuple(beats),
        module_globals=tuple(sorted(mod_globals_set)),
        ast_template_hash=t_hash,
    )


def compile_source_functions(
    source_code: str,
    source_file: str = "",
    min_beats: int = 4,
    max_beats: int = 12,
    max_beat_tokens: int = 20,
) -> List[CompiledFunction]:
    """Compile all qualifying functions in a Python source string."""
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

    results: List[CompiledFunction] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            cf = compile_function_ast(
                node,
                source_file=source_file,
                max_beat_tokens=max_beat_tokens,
                module_globals=tuple(mod_globals),
            )
            if cf is not None and min_beats <= len(cf.beats) <= max_beats:
                results.append(cf)
    return results


def _normalize_stmt_for_copy_check(code: str) -> str:
    return re.sub(r"\s+", " ", code.strip())


def verify_statement_code(
    code: str,
    active_names: Sequence[str],
    prev_statements: Sequence[str] = (),
    module_globals: Iterable[str] = (),
) -> StatementVerification:
    """Hard deterministic verifier: `ast.parse` + undefined-name scope check + `LineCopyTrap`."""
    stripped = code.strip()
    norm_code = _normalize_stmt_for_copy_check(stripped)
    prev_norms = [_normalize_stmt_for_copy_check(p) for p in prev_statements if p.strip()]
    is_copy_prev = bool(prev_norms) and (norm_code == prev_norms[-1])
    is_copy_any = bool(norm_code) and (norm_code in prev_norms)

    if not stripped:
        return StatementVerification(
            syntax_valid=False,
            scope_valid=False,
            undefined_names=(),
            is_line_copy_prev=is_copy_prev,
            is_line_copy_any=is_copy_any,
            normalized_code=norm_code,
        )

    # Compound headers (`if ...:`, `for ...:`, `while ...:`, `elif ...:`, `else:`) require a dummy body for ast.parse
    parse_src = stripped
    is_compound_hdr = (
        stripped.endswith(":")
        and stripped.startswith(("if ", "for ", "while "))
        and "\n" not in stripped
    )
    if is_compound_hdr:
        parse_src = stripped + "\n    pass"

    try:
        tree = ast.parse(parse_src)
    except SyntaxError:
        return StatementVerification(
            syntax_valid=False,
            scope_valid=False,
            undefined_names=(),
            is_line_copy_prev=is_copy_prev,
            is_line_copy_any=is_copy_any,
            normalized_code=norm_code,
        )

    if len(tree.body) != 1:
        return StatementVerification(
            syntax_valid=False,
            scope_valid=False,
            undefined_names=(),
            is_line_copy_prev=is_copy_prev,
            is_line_copy_any=is_copy_any,
            normalized_code=norm_code,
        )

    # Reject ghost sentinel tokens even if syntactically valid identifiers
    allowed = set(active_names) | PYTHON_SAFE_BUILTINS_SET | PYTHON_ALL_BUILTINS_SET | set(module_globals)
    undef: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id.startswith("__ghost_") or node.id.startswith("__unk_") or node.id not in allowed:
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


# ---------------------------------------------------------------------------
# 6. File-Disjoint Real Corpus Collector (`stdlib` + `HollyShit`)
# ---------------------------------------------------------------------------


def collect_file_disjoint_corpus(
    workspace_root: Optional[str] = None,
    train_ratio: float = 0.80,
    seed: int = 42,
    min_beats: int = 4,
    max_beats: int = 10,
    max_beat_tokens: int = 20,
    max_train_funcs: int = 800,
    max_val_funcs: int = 220,
) -> Dict[str, Any]:
    """Collect real local Python `stdlib` + `HollyShit` functions with STRICT 0% file overlap."""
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

    file_to_funcs: Dict[str, List[CompiledFunction]] = {}
    for fpath in candidate_files:
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                src = fh.read()
        except OSError:
            continue
        funcs = compile_source_functions(
            src,
            source_file=fpath,
            min_beats=min_beats,
            max_beats=max_beats,
            max_beat_tokens=max_beat_tokens,
        )
        if funcs:
            file_to_funcs[fpath] = funcs

    all_files = sorted(file_to_funcs.keys())
    rng = random.Random(seed)
    rng.shuffle(all_files)
    split_idx = max(1, int(round(len(all_files) * train_ratio)))
    train_files = sorted(all_files[:split_idx])
    val_files = sorted(all_files[split_idx:])

    overlap = set(train_files) & set(val_files)
    assert len(overlap) == 0, f"File-disjoint split violated: {overlap}"

    train_funcs: List[CompiledFunction] = []
    for f in train_files:
        train_funcs.extend(file_to_funcs[f])
    val_funcs: List[CompiledFunction] = []
    for f in val_files:
        val_funcs.extend(file_to_funcs[f])

    rng.shuffle(train_funcs)
    rng.shuffle(val_funcs)
    train_funcs = train_funcs[:max_train_funcs]
    val_funcs = val_funcs[:max_val_funcs]

    n_stdlib_train = sum(1 for f in train_files if stdlib_dir and f.startswith(stdlib_dir))
    n_stdlib_val = sum(1 for f in val_files if stdlib_dir and f.startswith(stdlib_dir))

    return {
        "train_funcs": train_funcs,
        "val_funcs": val_funcs,
        "train_files": train_files,
        "val_files": val_files,
        "file_overlap_count": len(overlap),
        "n_stdlib_train_files": n_stdlib_train,
        "n_stdlib_val_files": n_stdlib_val,
        "n_workspace_train_files": len(train_files) - n_stdlib_train,
        "n_workspace_val_files": len(val_files) - n_stdlib_val,
    }


# ---------------------------------------------------------------------------
# 7. Strict AST Anonymizer (Gate 3: 0% Lexical Naming / Docstring Hints)
# ---------------------------------------------------------------------------


def _strip_docstrings_inplace(stmts: List[ast.stmt], collected_docs: List[str]) -> List[ast.stmt]:
    cleaned: List[ast.stmt] = []
    for idx, s in enumerate(stmts):
        if (
            idx == 0
            and isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        ):
            collected_docs.append(s.value.value)
            continue
        for field in ("body", "orelse", "finalbody"):
            sub = getattr(s, field, None)
            if isinstance(sub, list) and sub:
                setattr(s, field, _strip_docstrings_inplace(sub, collected_docs))
        cleaned.append(s)
    return cleaned if cleaned else [ast.Pass()]


def anonymize_function_ast(
    func_or_source: Union[ast.FunctionDef, str],
    anon_name: str = "fn_01",
) -> Tuple[str, Dict[str, str], Set[str], Tuple[str, ...]]:
    """AST-anonymize a Python function: rename func -> `anon_name`, params/locals -> `v0, v1, ...`,
    strip all docstrings, comments, and type annotations.

    Returns:
        `(anon_source, rename_map, original_identifiers, stripped_docstrings)`
    """
    if isinstance(func_or_source, str):
        mod = ast.parse(func_or_source)
        fn_nodes = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
        if not fn_nodes:
            raise ValueError("Source contains no top-level FunctionDef")
        node = copy.deepcopy(fn_nodes[0])
    else:
        node = copy.deepcopy(func_or_source)

    orig_fn_name = node.name
    rename_map: Dict[str, str] = {}
    original_identifiers: Set[str] = set()
    if orig_fn_name not in PYTHON_SAFE_BUILTINS_SET:
        original_identifiers.add(orig_fn_name)

    next_var_idx = 0

    def _alloc_var(orig: str) -> str:
        nonlocal next_var_idx
        if orig not in rename_map:
            rename_map[orig] = f"v{next_var_idx}"
            next_var_idx += 1
            if orig not in PYTHON_SAFE_BUILTINS_SET:
                original_identifiers.add(orig)
        return rename_map[orig]

    # 1. Strip annotations & rename all parameters deterministically
    node.name = anon_name
    node.returns = None
    node.decorator_list = []
    all_args = (
        list(getattr(node.args, "posonlyargs", []))
        + list(node.args.args)
        + list(node.args.kwonlyargs)
    )
    if node.args.vararg is not None:
        all_args.append(node.args.vararg)
    if node.args.kwarg is not None:
        all_args.append(node.args.kwarg)
    for a in all_args:
        a.annotation = None
        a.arg = _alloc_var(a.arg)

    # 2. Strip docstrings recursively
    stripped_docs: List[str] = []
    node.body = _strip_docstrings_inplace(node.body, stripped_docs)

    # 3. Collect all locally bound names in deterministic traversal order
    for sub in ast.walk(node):
        if isinstance(sub, ast.AnnAssign):
            sub.annotation = ast.Name(id="object", ctx=ast.Load())
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            if sub.id not in PYTHON_SAFE_BUILTINS_SET and sub.id != orig_fn_name:
                _alloc_var(sub.id)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            sub.name = _alloc_var(sub.name)

    # 4. Rewrite every Name reference (locals, params, recursive self-calls)
    class _Renamer(ast.NodeTransformer):
        def visit_Name(self, n: ast.Name) -> ast.AST:
            if n.id == orig_fn_name:
                return ast.copy_location(ast.Name(id=anon_name, ctx=n.ctx), n)
            if n.id in rename_map:
                return ast.copy_location(ast.Name(id=rename_map[n.id], ctx=n.ctx), n)
            return n

        def visit_AnnAssign(self, n: ast.AnnAssign) -> ast.AST:
            # Convert annotated assign `x: int = 1` -> plain `x = 1` so type hint names never leak
            self.generic_visit(n)
            if n.value is not None:
                return ast.copy_location(ast.Assign(targets=[n.target], value=n.value), n)
            return ast.Pass()

    node = _Renamer().visit(node)
    ast.fix_missing_locations(node)
    anon_src = ast.unparse(node)
    return anon_src, rename_map, original_identifiers, tuple(stripped_docs)


def audit_anonymization(
    anon_source: str,
    original_identifiers: Set[str],
    stripped_docstrings: Sequence[str] = (),
) -> Dict[str, Any]:
    """Verify 0 leaked original identifiers (excluding `v{k}` / `fn_{k}` collisions) and 0 docstrings."""
    tree = ast.parse(anon_source)
    found_ids: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            found_ids.add(n.name)
            for a in n.args.args:
                found_ids.add(a.arg)
        elif isinstance(n, ast.Name):
            found_ids.add(n.id)

    # Ignore benign collisions where original code already used `v0`, `v1`, or safe builtins
    check_orig = {
        ident
        for ident in original_identifiers
        if not re.fullmatch(r"v\d+|fn_\d+", ident) and ident not in PYTHON_SAFE_BUILTINS_SET
    }
    leaked_ids = sorted(found_ids & check_orig)
    leaked_docs: List[str] = []
    for doc in stripped_docstrings:
        snippet = doc.strip()
        if len(snippet) >= 4 and snippet in anon_source:
            leaked_docs.append(snippet[:40])

    # Verify no docstring Expr remains at top of FunctionDef
    has_docstring_node = False
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.body:
            first = n.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                has_docstring_node = True

    return {
        "passed": (len(leaked_ids) == 0 and len(leaked_docs) == 0 and not has_docstring_node),
        "leaked_identifiers": leaked_ids,
        "leaked_docstrings": leaked_docs,
        "has_docstring_node": has_docstring_node,
    }
