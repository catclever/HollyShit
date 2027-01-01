"""Deterministic L0 Op-Arity Masking & Arity-Guarded Slot-Competitive Snapping (Step-1A).

Eliminates cross-slot arity violations observed in Step-0 Gate-1A (`#138`, where snapping
slots `0..3` independently left ~4% syntax errors like `'return ='`, `'self = + +'`,
`'v_new = len(:)'`, `'if indent <:'`, and adjacent string literals `"return '' ''"`).

Key Guarantees:
1. Covers 100% of `OP_VOCAB` deterministically (`L0_OP_ARITY_MASK`).
2. Given snapped `Slot 0 (OP_AST_KIND)`, returns exact boolean masks for
   `Slot 1 (TARGET_LHS)`, `Slot 2 (ARG0_CALLEE)`, and `Slot 3 (ARG1_ARGS_CTRL)` over
   `L1_STATIC_SYMBOLS ∪ A_active[t]`.
3. Enforces structural slot invariants (`AUG_*` requires existing `A_active` target and
   `Slot 2 == Slot 1`; `ASSIGN_LIST`/`ASSIGN_TUPLE` collapses `Slot 3 = <NONE>` whenever
   `Slot 2 = <NONE>`; `ASSIGN_ATTR` forbids numeric literal receivers).
4. Strictly MPS/CPU safe (ZERO `.index_copy_`, ZERO unconditional `non_blocking=True`,
   FP32 unit-sphere normalization via `_fp32_guard`).
"""

from __future__ import annotations

import io
import tokenize
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn.functional as F

from code_anchor.l0_ast.python_ast_compiler import (
    L1_CANONICAL_LITERALS,
    L1_STATIC_SYMBOLS,
    L1_SYM_TO_ID,
    MAX_PTR_SLOTS,
    OP_TO_ID,
    OP_VOCAB,
    PYTHON_SAFE_BUILTINS,
    SPECIAL_SYMBOLS,
    render_beat_from_slots,
    verify_statement_code,
)
from code_anchor.probes.universal_brain_harness import (
    BRANCH_SYM_ID,
    FRESH_SYM_ID,
    L1_SYM_COUNT,
    NONE_SYM_ID,
    NUM_OP_ANCHORS,
    NUM_SYM_ANCHORS,
    RET_SYM_ID,
    UniversalSlotAnchorBank,
    decode_anchor_id_to_symbol,
)
from model.phase5_v6_reasoning_deltanet import _fp32_guard


# ---------------------------------------------------------------------------
# 1. Precomputed L1 Symbol Category Index Sets (Deterministic, Zero-Learned)
# ---------------------------------------------------------------------------

_CONST_BUILTIN_NAMES: Set[str] = {"True", "False", "None"}
_CALLABLE_BUILTIN_NAMES: Tuple[str, ...] = tuple(
    b for b in PYTHON_SAFE_BUILTINS if b not in _CONST_BUILTIN_NAMES
)

CONST_SYMBOL_IDS: Tuple[int, ...] = tuple(
    L1_SYM_TO_ID[s] for s in (tuple(L1_CANONICAL_LITERALS) + ("True", "False", "None"))
    if s in L1_SYM_TO_ID
)
CALLABLE_BUILTIN_IDS: Tuple[int, ...] = tuple(
    L1_SYM_TO_ID[b] for b in _CALLABLE_BUILTIN_NAMES if b in L1_SYM_TO_ID
)
CONTAINER_LITERAL_IDS: Tuple[int, ...] = tuple(
    L1_SYM_TO_ID[s] for s in ("LIT:[]", "LIT:{}", "LIT:''") if s in L1_SYM_TO_ID
)
ATTR_SAFE_FALLBACK_IDS: Tuple[int, ...] = tuple(
    L1_SYM_TO_ID[s] for s in ("LIT:''", "LIT:[]", "LIT:{}", "None") if s in L1_SYM_TO_ID
)
ALL_NON_SPECIAL_L1_IDS: Tuple[int, ...] = tuple(range(len(SPECIAL_SYMBOLS), L1_SYM_COUNT))


# ---------------------------------------------------------------------------
# 2. Exhaustive L0 Op-Arity Specification Covering Every Op in `OP_VOCAB`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpAritySpec:
    """Declarative slot-arity contract for one op in `OP_VOCAB`."""

    slot1_kind: str  # "NONE" | "RET" | "BRANCH" | "LHS_ASSIGN" | "LHS_EXISTING"
    slot2_kind: str  # "NONE" | "CONST" | "VAR_OR_BUILTIN" | "VALUE" | "OPT_VALUE" | "CALLABLE" | "ATTR_OBJ" | "ITERABLE" | "SAME_AS_LHS"
    slot3_kind: str  # "NONE" | "VALUE" | "OPT_VALUE"
    requires_active: bool = False
    tie_slot2_to_slot1: bool = False
    collapse_opt_pair: bool = False


def _build_l0_op_arity_table() -> Dict[str, OpAritySpec]:
    tbl: Dict[str, OpAritySpec] = {}

    # 0. Fallback / No-op
    tbl["UNK_OP"] = OpAritySpec("NONE", "NONE", "NONE")
    tbl["PASS_NOOP"] = OpAritySpec("NONE", "NONE", "NONE")

    # 1. Simple assignments
    tbl["ASSIGN_CONST"] = OpAritySpec("LHS_ASSIGN", "CONST", "NONE")
    tbl["ASSIGN_VAR"] = OpAritySpec("LHS_ASSIGN", "VAR_OR_BUILTIN", "NONE")
    tbl["ASSIGN_DICT_EMPTY"] = OpAritySpec("LHS_ASSIGN", "NONE", "NONE")
    tbl["ASSIGN_LIST"] = OpAritySpec("LHS_ASSIGN", "OPT_VALUE", "OPT_VALUE", collapse_opt_pair=True)
    tbl["ASSIGN_TUPLE"] = OpAritySpec("LHS_ASSIGN", "OPT_VALUE", "OPT_VALUE", collapse_opt_pair=True)
    tbl["ASSIGN_SUBSCRIPT"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "VALUE", requires_active=True)
    tbl["ASSIGN_ATTR"] = OpAritySpec("LHS_ASSIGN", "ATTR_OBJ", "NONE", requires_active=True)

    # 2. Binary arithmetic / bitwise assignments
    for name in (
        "ASSIGN_ADD", "ASSIGN_SUB", "ASSIGN_MUL", "ASSIGN_DIV", "ASSIGN_FLOORDIV",
        "ASSIGN_MOD", "ASSIGN_POW", "ASSIGN_BITAND", "ASSIGN_BITOR", "ASSIGN_BITXOR",
        "ASSIGN_LSHIFT", "ASSIGN_RSHIFT",
    ):
        tbl[name] = OpAritySpec("LHS_ASSIGN", "VALUE", "VALUE")

    # 3. Unary assignments
    for name in ("ASSIGN_UNARY_NEG", "ASSIGN_UNARY_NOT", "ASSIGN_UNARY_INV"):
        tbl[name] = OpAritySpec("LHS_ASSIGN", "VALUE", "NONE")

    # 4. Comparison assignments
    for name in (
        "ASSIGN_COMPARE_EQ", "ASSIGN_COMPARE_NE", "ASSIGN_COMPARE_LT", "ASSIGN_COMPARE_LE",
        "ASSIGN_COMPARE_GT", "ASSIGN_COMPARE_GE", "ASSIGN_COMPARE_IN", "ASSIGN_COMPARE_NOTIN",
        "ASSIGN_COMPARE_IS", "ASSIGN_COMPARE_ISNOT",
    ):
        tbl[name] = OpAritySpec("LHS_ASSIGN", "VALUE", "VALUE")

    # 5. Call assignments
    tbl["ASSIGN_CALL_0"] = OpAritySpec("LHS_ASSIGN", "CALLABLE", "NONE")
    tbl["ASSIGN_CALL_1"] = OpAritySpec("LHS_ASSIGN", "CALLABLE", "VALUE")
    tbl["ASSIGN_CALL_2"] = OpAritySpec("LHS_ASSIGN", "CALLABLE", "VALUE")

    # 6. Augmented assignments (LHS must already exist in A_active, and Slot 2 == Slot 1)
    for name in ("AUG_ADD", "AUG_SUB", "AUG_MUL", "AUG_FLOORDIV", "AUG_MOD", "AUG_BITOR", "AUG_BITAND"):
        tbl[name] = OpAritySpec(
            "LHS_EXISTING", "SAME_AS_LHS", "VALUE",
            requires_active=True,
            tie_slot2_to_slot1=True,
        )

    # 7. Branch headers (`IF_*`) and loops (`FOR_ITER`)
    tbl["IF_TRUTHY"] = OpAritySpec("BRANCH", "VALUE", "NONE")
    tbl["IF_NOT"] = OpAritySpec("BRANCH", "VALUE", "NONE")
    for name in (
        "IF_EQ", "IF_NE", "IF_LT", "IF_LE", "IF_GT", "IF_GE",
        "IF_IN", "IF_NOTIN", "IF_IS", "IF_ISNOT",
    ):
        tbl[name] = OpAritySpec("BRANCH", "VALUE", "VALUE")
    tbl["FOR_ITER"] = OpAritySpec("LHS_ASSIGN", "ITERABLE", "NONE")

    # 8. Returns
    tbl["RETURN_NONE"] = OpAritySpec("RET", "NONE", "NONE")
    tbl["RETURN_VAL"] = OpAritySpec("RET", "VALUE", "NONE")
    for name in ("RETURN_ADD", "RETURN_SUB", "RETURN_MUL", "RETURN_FLOORDIV", "RETURN_MOD"):
        tbl[name] = OpAritySpec("RET", "VALUE", "VALUE")
    for name in (
        "RETURN_COMPARE_EQ", "RETURN_COMPARE_NE", "RETURN_COMPARE_LT",
        "RETURN_COMPARE_LE", "RETURN_COMPARE_GT", "RETURN_COMPARE_GE",
    ):
        tbl[name] = OpAritySpec("RET", "VALUE", "VALUE")
    for name in ("RETURN_UNARY_NEG", "RETURN_UNARY_NOT"):
        tbl[name] = OpAritySpec("RET", "VALUE", "NONE")
    tbl["RETURN_CALL_0"] = OpAritySpec("RET", "CALLABLE", "NONE")
    tbl["RETURN_CALL_1"] = OpAritySpec("RET", "CALLABLE", "VALUE")
    tbl["RETURN_CALL_2"] = OpAritySpec("RET", "CALLABLE", "VALUE")

    # 9. Expression calls
    tbl["EXPR_CALL_0"] = OpAritySpec("NONE", "CALLABLE", "NONE")
    tbl["EXPR_CALL_1"] = OpAritySpec("NONE", "CALLABLE", "VALUE")
    tbl["EXPR_CALL_2"] = OpAritySpec("NONE", "CALLABLE", "VALUE")

    missing = set(OP_VOCAB) - set(tbl.keys())
    extra = set(tbl.keys()) - set(OP_VOCAB)
    assert not missing and not extra, f"L0_OP_ARITY_MASK mismatch: missing={missing}, extra={extra}"
    return tbl


L0_OP_ARITY_MASK: Dict[str, OpAritySpec] = _build_l0_op_arity_table()


def get_op_arity_spec(op_id_or_name: Union[int, str]) -> OpAritySpec:
    """Resolve an op ID or op name to its deterministic `OpAritySpec`."""
    if isinstance(op_id_or_name, int):
        if 0 <= op_id_or_name < len(OP_VOCAB):
            return L0_OP_ARITY_MASK[OP_VOCAB[op_id_or_name]]
        return L0_OP_ARITY_MASK["UNK_OP"]
    return L0_OP_ARITY_MASK.get(op_id_or_name, L0_OP_ARITY_MASK["UNK_OP"])


# ---------------------------------------------------------------------------
# 3. Deterministic Boolean Mask Builders (Slot 0 & Conditional Slots 1..3)
# ---------------------------------------------------------------------------


def build_op_valid_mask(
    n_active: int,
    device: torch.device,
    allowed_ops: Optional[Iterable[str]] = None,
    forbid_extra_meta_ops: bool = False,
) -> torch.Tensor:
    """Return boolean valid mask of shape `(NUM_OP_ANCHORS,)` for Slot 0 (`OP_AST_KIND`)."""
    n_act = max(0, min(int(n_active), MAX_PTR_SLOTS))
    allowed_set = set(allowed_ops) if allowed_ops is not None else None
    extra_meta_ops = {"ASSIGN_ATTR", "ASSIGN_CALL_2", "RETURN_CALL_2", "EXPR_CALL_2"}

    mask = torch.zeros(NUM_OP_ANCHORS, dtype=torch.bool, device=device)
    for idx, op_name in enumerate(OP_VOCAB):
        if op_name == "UNK_OP":
            continue
        if allowed_set is not None and op_name not in allowed_set:
            continue
        if forbid_extra_meta_ops and op_name in extra_meta_ops:
            continue
        spec = L0_OP_ARITY_MASK[op_name]
        if spec.requires_active and n_act == 0:
            continue
        mask[idx] = True

    if not bool(mask.any()):
        mask[OP_TO_ID["PASS_NOOP"]] = True
    return mask


def _fill_kind_mask(
    kind: str,
    n_act: int,
    device: torch.device,
) -> torch.Tensor:
    m = torch.zeros(NUM_SYM_ANCHORS, dtype=torch.bool, device=device)

    if kind == "NONE":
        m[NONE_SYM_ID] = True
        return m
    if kind == "RET":
        m[RET_SYM_ID] = True
        return m
    if kind == "BRANCH":
        m[BRANCH_SYM_ID] = True
        return m
    if kind == "LHS_ASSIGN":
        m[FRESH_SYM_ID] = True
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        return m
    if kind == "LHS_EXISTING":
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        else:
            # Safe fallback if caller explicitly queries AUG_* with n_active=0
            m[FRESH_SYM_ID] = True
        return m
    if kind == "CONST":
        for sid in CONST_SYMBOL_IDS:
            m[sid] = True
        return m
    if kind == "VAR_OR_BUILTIN":
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        for sid in CALLABLE_BUILTIN_IDS:
            m[sid] = True
        if not bool(m.any()):
            for sid in CONST_SYMBOL_IDS:
                m[sid] = True
        return m
    if kind == "VALUE":
        for sid in CONST_SYMBOL_IDS:
            m[sid] = True
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        return m
    if kind == "OPT_VALUE":
        m[NONE_SYM_ID] = True
        for sid in CONST_SYMBOL_IDS:
            m[sid] = True
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        return m
    if kind == "CALLABLE":
        for sid in CALLABLE_BUILTIN_IDS:
            m[sid] = True
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        return m
    if kind == "ATTR_OBJ":
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        else:
            for sid in ATTR_SAFE_FALLBACK_IDS:
                m[sid] = True
        return m
    if kind == "ITERABLE":
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        for sid in CONTAINER_LITERAL_IDS:
            m[sid] = True
        return m
    if kind == "SAME_AS_LHS":
        if n_act > 0:
            m[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True
        else:
            m[FRESH_SYM_ID] = True
        return m

    raise ValueError(f"Unknown slot arity kind: {kind!r}")


def build_op_arity_slot_masks(
    op_id_or_name: Union[int, str],
    n_active: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Given snapped `Slot 0`, return exact boolean masks `(m_s1, m_s2, m_s3)` over `NUM_SYM_ANCHORS`."""
    n_act = max(0, min(int(n_active), MAX_PTR_SLOTS))
    spec = get_op_arity_spec(op_id_or_name)
    m1 = _fill_kind_mask(spec.slot1_kind, n_act, device)
    m2 = _fill_kind_mask(spec.slot2_kind, n_act, device)
    m3 = _fill_kind_mask(spec.slot3_kind, n_act, device)
    return m1, m2, m3


# ---------------------------------------------------------------------------
# 4. Arity-Masked Slot-Competitive Snapper (100% Compatible w/ AnchorBank)
# ---------------------------------------------------------------------------


@torch.no_grad()
def snap_slot_competitive_arity_masked(
    z_hat: torch.Tensor,
    anchor_bank: UniversalSlotAnchorBank,
    n_active: int,
    allowed_op_mask: Optional[torch.Tensor] = None,
    forbid_extra_meta_ops: bool = False,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """Arm 1C+ (`L0 Arity-Masked Slot-Competitive Snap`):
    1. Snap `Slot 0 (OP_AST_KIND)` onto legal `L0` ops (`UNK_OP` and invalid-scope ops masked).
    2. Retrieve exact `L0_OP_ARITY_MASK` masks `(m1, m2, m3)` conditioned on snapped `Slot 0`.
    3. Snap `Slots 1..3` onto `L1_STATIC_SYMBOLS ∪ A_active[t]` under `(m1, m2, m3)`, enforcing
       cross-slot structural invariants (`AUG_*` target tie and optional pair collapse).
    """
    device = z_hat.device
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()

    m_op = (
        allowed_op_mask.to(device=device, dtype=torch.bool)
        if allowed_op_mask is not None
        else build_op_valid_mask(
            n_active=n_active,
            device=device,
            forbid_extra_meta_ops=forbid_extra_meta_ops,
        )
    )

    with _fp32_guard(device):
        z_u = F.normalize(z_hat.float(), p=2, dim=-1, eps=1e-6)  # (4, D_slot)

        s0_scores = (z_u[0] @ op_bank.T).masked_fill(~m_op, float("-inf"))
        s0_id = int(s0_scores.argmax().item())
        op_spec = get_op_arity_spec(s0_id)

        m1, m2, m3 = build_op_arity_slot_masks(s0_id, n_active=n_active, device=device)

        s1_scores = (z_u[1] @ sym_bank.T).masked_fill(~m1, float("-inf"))
        s1_id = int(s1_scores.argmax().item())

        if op_spec.tie_slot2_to_slot1:
            s2_id = s1_id
        else:
            s2_scores = (z_u[2] @ sym_bank.T).masked_fill(~m2, float("-inf"))
            s2_id = int(s2_scores.argmax().item())

        if op_spec.collapse_opt_pair and s2_id == NONE_SYM_ID:
            s3_id = NONE_SYM_ID
        else:
            s3_scores = (z_u[3] @ sym_bank.T).masked_fill(~m3, float("-inf"))
            s3_id = int(s3_scores.argmax().item())

        snapped = torch.stack(
            [op_bank[s0_id], sym_bank[s1_id], sym_bank[s2_id], sym_bank[s3_id]], dim=0
        )
        return snapped, (s0_id, s1_id, s2_id, s3_id)


# ---------------------------------------------------------------------------
# 5. Adjacent-String-Literal Detector & Arity-Guarded Surface Verification
# ---------------------------------------------------------------------------


def has_adjacent_string_literals(code: str) -> bool:
    """Detect implicit adjacent string literal concatenation (e.g. `return '' ''`)."""
    stripped = code.strip()
    if not stripped:
        return False
    try:
        toks = [
            t
            for t in tokenize.generate_tokens(io.StringIO(stripped).readline)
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
        return False

    for i in range(1, len(toks)):
        if toks[i - 1].type == tokenize.STRING and toks[i].type == tokenize.STRING:
            return True
    return False


def check_surface_op_consistency(code: str, op_kind: str) -> bool:
    """Verify surface code structurally matches the snapped `Slot 0` statement family."""
    s = code.strip()
    if not s:
        return False
    if op_kind == "PASS_NOOP":
        return s == "pass"
    if op_kind.startswith("RETURN_"):
        return s.startswith("return ") or s == "return"
    if op_kind.startswith("IF_"):
        return s.startswith("if ") and s.endswith(":")
    if op_kind == "FOR_ITER":
        return s.startswith("for ") and " in " in s and s.endswith(":")
    if op_kind.startswith("AUG_"):
        return any(op in s for op in ("+=", "-=", "*=", "//=", "%=", "|=", "&="))
    if op_kind.startswith("ASSIGN_"):
        return "=" in s and not s.startswith(("if ", "for ", "return "))
    if op_kind.startswith("EXPR_CALL_"):
        return "(" in s and s.endswith(")") and not s.startswith(("if ", "for ", "return "))
    return True


def render_slots_arity_safe(
    slot_ids: Tuple[int, int, int, int],
    active_names: Sequence[str],
    fresh_name: str = "v_new",
    extra_meta: Sequence[str] = (),
) -> str:
    """Render an arity-masked 4-slot ID tuple cleanly into executable Python statement code."""
    s0, s1, s2, s3 = slot_ids
    op_kind = OP_VOCAB[s0] if 0 <= s0 < len(OP_VOCAB) else "PASS_NOOP"
    lhs = decode_anchor_id_to_symbol(s1, active_names, fresh_name=fresh_name)
    a0 = decode_anchor_id_to_symbol(s2, active_names, fresh_name=fresh_name)
    a1 = decode_anchor_id_to_symbol(s3, active_names, fresh_name=fresh_name)
    return render_beat_from_slots(op_kind, lhs, a0, a1, extra_meta=extra_meta)


def verify_or_repair_nonar_surface(
    raw_code: str,
    slot_ids: Tuple[int, int, int, int],
    active_names: Sequence[str],
    fresh_name: str = "v_new",
    extra_meta: Sequence[str] = (),
    module_globals: Iterable[str] = (),
) -> Tuple[str, bool]:
    """Arity-guarded Non-AR Left-Brain verification helper.

    Accepts the Non-AR Left Brain's surface realization verbatim whenever it passes:
      1. `ast.parse` syntax validity,
      2. closed `A_active` lexical scope validity,
      3. zero adjacent-string-literal artifacts (`"return '' ''"`), and
      4. `Slot 0` statement-family arity consistency.
    Otherwise falls back deterministically to `render_slots_arity_safe(...)` and returns
    `guard_triggered=True` so callers can transparently audit exact fallback rates.
    """
    op_kind = OP_VOCAB[slot_ids[0]] if 0 <= slot_ids[0] < len(OP_VOCAB) else "PASS_NOOP"
    ver = verify_statement_code(raw_code, active_names=active_names, module_globals=module_globals)
    if (
        ver.syntax_valid
        and ver.scope_valid
        and not has_adjacent_string_literals(raw_code)
        and check_surface_op_consistency(raw_code, op_kind)
    ):
        return raw_code, False

    repaired = render_slots_arity_safe(
        slot_ids,
        active_names=active_names,
        fresh_name=fresh_name,
        extra_meta=extra_meta,
    )
    return repaired, True
