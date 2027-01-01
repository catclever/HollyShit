"""Step-2A Prompt-I/O Execution-Feedback Iterative Repair & L3-Decoupled Right Brain (`#143`).

Closes the single-pass inverse-problem ceiling exposed in Step-1C (`#141`) while fixing
`#141` Pitfall #2 (auxiliary `exec_mse` interfering with 48-way directional L3 Cartridge
`Slot 2` alignment) and `#141` `L1_0077`-style spurious branch overfitting.

Strict Architectural & Anti-Cheat Invariants:
  1. Universal `model/` Boundary: One-way imports ONLY (`code_anchor/ -> model/`), reusing
     `GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, and `_fp32_guard`. Zero edits or reverse
     imports in `model/` or `training/`.
  2. MPS/CPU Safety (`#131`): ZERO `.index_copy_`, ZERO unconditional `non_blocking=True`
     (always `to_device_safe`), FP32 unit-sphere normalization inside `_fp32_guard`.
  3. STRICT `prompt_io` vs `unseen_grade_io` Isolation:
     - Test-time Execute-and-Repair runs candidates ONLY on the 4 `prompt_io` examples
       provided in the user's Goal specification.
     - `synthesize_with_prompt_repair(...)` structurally DOES NOT ACCEPT `unseen_grade_io`,
       `grade_inputs`, `grade_outputs`, `gt_source`, or `GoalSynthesisTask`.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.l0_ast.arity_mask import (
    build_op_valid_mask,
    snap_slot_competitive_arity_masked,
    verify_or_repair_nonar_surface,
)
from code_anchor.l0_ast.python_ast_compiler import (
    OP_TO_ID,
    OP_VOCAB,
    compile_function_ast,
    detokenize_statement_surface,
    verify_statement_code,
)
from code_anchor.probes.universal_brain_harness import (
    FRESH_SYM_ID,
    L1_SYM_COUNT,
    NONE_SYM_ID,
    NUM_OP_ANCHORS,
    NUM_SYM_ANCHORS,
    CallosumIndep4SlotHead,
    NonARSimplexCodeLeftBrain,
    UniversalSlotAnchorBank,
    decode_anchor_id_to_symbol,
    encode_beat_slot_ids,
    encode_symbol_to_anchor_id,
    to_device_safe,
)
from code_anchor.protocol import UniversalAnchorSpec
from code_anchor.trace_sandbox.balanced_g2_and_goal_tasks import (
    GOAL_EXEC_STATE_DIM,
    GOAL_IO_FEAT_DIM,
    assemble_function_source,
    encode_goal_io_examples,
    verify_complete_function,
)
from code_anchor.trace_sandbox.exec_tracer import (
    _values_equal,
    trace_function_execution,
)
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    MPSafeLayerNorm,
    _fp32_guard,
)

# ---------------------------------------------------------------------------
# 1. Constants & Safe Spherical / Numerical Primitives
# ---------------------------------------------------------------------------

RESID_PER_IO_DIM: int = 48
CALLSITE_BEH_FEAT_DIM: int = 28

PHASE_GOAL_SEED: int = 0
PHASE_DRAFT_BEAT: int = 1
PHASE_RESIDUAL_BEAT: int = 2
PHASE_TARGET_BEAT: int = 3
NUM_REPAIR_PHASES: int = 4


def _clamp_finite(val: Any, limit: float = 1e6) -> float:
    """Convert arbitrary Python value safely into a finite bounded float."""
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        try:
            fv = float(val)
        except OverflowError:
            return limit if val > 0 else -limit
        if not math.isfinite(fv):
            return 0.0
        return max(-limit, min(limit, fv))
    return 0.0


def _is_valid_numeric_output(val: Any) -> bool:
    """Check whether a sandbox return value is a finite non-boolean int/float."""
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        try:
            fv = float(val)
        except OverflowError:
            return False
        return math.isfinite(fv) and abs(fv) <= 1e9
    return False


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    if not (math.isfinite(num) and math.isfinite(den)) or abs(den) < 1e-6:
        return default
    out = num / den
    if not math.isfinite(out):
        return default
    return max(-1e6, min(1e6, out))


def _near_flag(a: float, b: float, sharpness: float = 3.0) -> float:
    """Smooth proximity indicator `exp(-sharpness * |a - b|)` in `[0.0, 1.0]`."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return 0.0
    diff = min(abs(a - b), 20.0)
    return math.exp(-sharpness * diff)


def safe_unit_sphere(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize last dimension onto the unit sphere `S^{D-1}` inside `_fp32_guard`.

    Guarantees finite unit-norm vectors (`||v||_2 == 1.0`) even if raw input contains
    zeros, `NaN`, or `Inf`.
    """
    with _fp32_guard(x.device):
        clean = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        norms = clean.norm(p=2, dim=-1, keepdim=True)
        fallback = torch.zeros_like(clean)
        fallback[..., 0] = 1.0
        safe_in = torch.where(norms < 1e-5, fallback, clean)
        return F.normalize(safe_in, p=2, dim=-1, eps=eps)


def safe_callsite_beh_seq(
    triples: Sequence[Tuple[float, float, Any]],
) -> List[List[float]]:
    """NaN/ZeroDiv-hardened 28-D call-site behavioral sequence matching `rb_beh` layout.

    Matches `_prompt_io_to_callsite_beh_seq` identically on positive domain inputs `(a, b > 0)`
    while staying 100% stable when intermediate `t0` is `0`, `-1`, `-x`, negative, or huge.
    """
    beats: List[List[float]] = []
    for a_raw, b_raw, y_raw in triples:
        is_b = 1.0 if isinstance(y_raw, bool) else 0.0
        is_f = 1.0 if isinstance(y_raw, float) else 0.0
        af = _clamp_finite(a_raw, limit=1e5)
        bf = _clamp_finite(b_raw, limit=1e5)
        yn = _clamp_finite(y_raw, limit=1e5)

        ap1 = af + 1.0 if abs(af + 1.0) >= 1e-4 else (1e-4 if af + 1.0 >= 0 else -1e-4)
        bp1 = bf + 1.0 if abs(bf + 1.0) >= 1e-4 else (1e-4 if bf + 1.0 >= 0 else -1e-4)
        ab_sum = af + bf if abs(af + bf) >= 1e-4 else (1e-4 if af + bf >= 0 else -1e-4)
        bf_pos = max(bf, 1.0)
        af_pos = max(af, 1.0)

        ai_even = 0.0
        if not is_b and not is_f and abs(yn) < 1e8:
            ai_even = 1.0 if (int(round(yn)) % 2 == 0) else 0.0

        beats.append(
            [
                math.tanh(af / 10.0),
                math.tanh(bf / 10.0),
                math.tanh(yn / 10.0),
                math.tanh(yn / 50.0),
                math.tanh((yn - af) / 10.0),
                math.tanh((yn - bf) / 10.0),
                math.tanh((yn - (af - bf)) / 10.0),
                math.tanh((yn - (bf - af)) / 10.0),
                math.tanh((yn - (af + bf)) / 10.0),
                math.tanh((yn - _clamp_finite(af * bf, 1e6)) / 50.0),
                math.tanh(_safe_div(yn, ap1) / 1.0),
                math.tanh(_safe_div(yn, bp1) / 1.0),
                math.tanh((af - bf) / 10.0),
                1.0 if af > bf else -1.0,
                1.0 if yn > 0 else (-1.0 if yn < 0 else 0.0),
                1.0 if abs(yn) < 1e-9 else 0.0,
                1.0 if yn > af else 0.0,
                1.0 if yn > bf else 0.0,
                1.0 if yn < 0 else 0.0,
                is_b,
                is_f,
                ai_even,
                math.tanh((yn - math.floor(af / bf_pos)) / 5.0),
                math.tanh((yn - math.floor(bf / af_pos)) / 5.0),
                math.tanh((yn - (af % bf_pos)) / 5.0),
                math.tanh((yn - (bf % af_pos)) / 5.0),
                math.tanh(_safe_div(af, ab_sum) - yn),
                math.tanh(_safe_div(bf, ab_sum) - yn),
            ]
        )
    return beats


# ---------------------------------------------------------------------------
# 2. Prompt-I/O Sandbox Execution, Intermediate Tracing & Parsimony Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptExampleResidual:
    """Single prompt example execution outcome and intermediate variable snapshot."""

    x: int
    y: int
    expected: Any
    actual: Any
    err: float
    abs_err: float
    sign_err: float
    ratio_hint: float
    runtime_err: bool
    passed: bool
    has_t0: bool
    v_t0: float
    has_t1: bool
    v_t1: float
    error_msg: Optional[str] = None


@dataclass(frozen=True)
class PromptResidualObservation:
    """Complete execution-residual & parsimony profile of a candidate on the 4 `prompt_io` pairs."""

    candidate_source: str
    syntax_valid: bool
    scope_valid: bool
    prompt_passed_count: int
    prompt_total: int
    passed_all_prompt: bool
    mean_abs_err: float
    num_beats: int
    has_if_branch: bool
    if_taken_count: int
    has_vacuous_branch: bool
    has_dead_assign: bool
    parsimony_penalty: float
    intermediate_align_bonus: float
    examples: Tuple[PromptExampleResidual, ...]
    per_io_features: Tuple[Tuple[float, ...], ...]
    hop2_tx_beh_seq: Tuple[Tuple[float, ...], ...]
    hop2_ty_beh_seq: Tuple[Tuple[float, ...], ...]
    has_valid_hop2_t0: bool
    summary_str: str


def _analyze_ast_structure_and_parsimony(
    candidate_source: str,
) -> Tuple[int, bool, Optional[int], bool]:
    """Static AST analysis returning `(num_beats, has_if_branch, if_body_lineno, has_dead_assign)`.

    Detects dead local assignments (e.g. assigning `t0` and never reading `t0` in any
    subsequent expression or `return`) and locates the line number of any `if` body so
    `evaluate_candidate_on_prompt_io` can detect vacuous (`0/4` or `4/4`) branches.
    """
    try:
        mod = ast.parse(candidate_source)
    except SyntaxError:
        return 1, False, None, False
    if not mod.body or not isinstance(mod.body[0], ast.FunctionDef):
        return 1, False, None, False

    fn = mod.body[0]
    num_beats = 0
    has_if = False
    if_body_lineno: Optional[int] = None
    assigned_locals: Dict[str, int] = {}
    read_names: Set[str] = set()

    def _scan_stmts(stmts: Sequence[ast.stmt], inside_if: bool = False) -> None:
        nonlocal num_beats, has_if, if_body_lineno
        for st in stmts:
            num_beats += 1
            if isinstance(st, ast.If):
                has_if = True
                for n in ast.walk(st.test):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)
                if st.body:
                    if if_body_lineno is None:
                        if_body_lineno = st.body[0].lineno
                    _scan_stmts(st.body, inside_if=True)
                if st.orelse:
                    _scan_stmts(st.orelse, inside_if=True)
            elif isinstance(st, ast.Assign):
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name) and not inside_if:
                        assigned_locals[tgt.id] = assigned_locals.get(tgt.id, 0) + 1
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name):
                    read_names.add(st.target.id)
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)
            else:
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)

    _scan_stmts(fn.body, inside_if=False)
    has_dead = any(var not in read_names for var in assigned_locals if var not in ("x", "y"))
    return max(1, num_beats), has_if, if_body_lineno, has_dead


# ---------------------------------------------------------------------------
# BUG FIX DOCUMENTATION (`#141` `L1_0077` Spurious Branch Overfitting):
# (1) Problem Fixed: In `#141` (`L1_0077`), 5-beat clamp programs such as
#     `t0 = x - y; if t0 > 4: t0 = 4; t1 = t0 - 2; return t1` can match `4/4`
#     prompt examples when all 4 prompt inputs satisfy `x - y <= 4` (leaving the
#     `if`-body completely unexercised on `0/4` prompt inputs), and then fail on
#     unseen test inputs like `(9, 3)` where `x - y = 6 > 4`.
# (2) Resolution Logic: `compute_parsimony_penalty` applies an Occam's-razor structural
#     complexity tie-breaker strictly among prompt-evaluated candidates, heavily
#     penalizing vacuous `if` branches whose body executes on `0/4` or `4/4` prompt
#     inputs (`+2.25`), dead local variable assignments (`+1.25`), and extra statement
#     beats (`+0.25 * num_beats + 0.35 * has_if`). Early-stopping in repair rounds
#     only triggers when a `4/4` prompt-passing program has ZERO vacuous branch.
# (3) Subsequent Development Caveats: Do NOT penalize exercised conditional branches
#     (`1 <= if_taken_count <= 3` out of `4`) harshly, since genuine clamp/branch
#     tasks require 4-5 beats; keep their penalty below a 1-prompt-case mismatch so
#     accuracy on `prompt_io` always strictly dominates parsimony tie-breaking.
# ---------------------------------------------------------------------------
def _fit_small_affine_residual(
    xs: Sequence[float],
    ys: Sequence[float],
    diffs: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Check if 4-point prompt residual `diffs[i]` fits `cx*x_i + cy*y_i + c0` (`cx,cy in -2..2`).

    Pure 4-point numerical finite-difference diagnostic over `prompt_io` ONLY.
    Returns `(fit_score_in_0_1, best_cx, best_cy, best_c0)`.
    """
    n = len(diffs)
    if n == 0 or not all(math.isfinite(d) for d in diffs):
        return 0.0, 0.0, 0.0, 0.0
    best_score = 0.0
    best_tuple = (0.0, 0.0, 0.0)
    for cx in (-2, -1, 0, 1, 2):
        for cy in (-2, -1, 0, 1, 2):
            rems = [diffs[i] - cx * xs[i] - cy * ys[i] for i in range(n)]
            c0 = round(sum(rems) / n)
            if abs(c0) > 6:
                continue
            max_dev = max(abs(r - c0) for r in rems)
            score = math.exp(-3.0 * min(max_dev, 10.0))
            if score > best_score:
                best_score = score
                best_tuple = (float(cx), float(cy), float(c0))
    return best_score, best_tuple[0], best_tuple[1], best_tuple[2]


def compute_parsimony_penalty(
    num_beats: int,
    has_if_branch: bool,
    has_vacuous_branch: bool,
    has_dead_assign: bool,
) -> float:
    """Occam's-razor parsimony penalty used as a tie-breaker among `4/4` prompt-passing programs."""
    pen = 0.25 * float(num_beats)
    if has_if_branch:
        pen += 0.35
    if has_vacuous_branch:
        pen += 2.25
    if has_dead_assign:
        pen += 1.25
    return pen


def evaluate_candidate_on_prompt_io(
    candidate_source: str,
    prompt_io: Sequence[Tuple[int, int, Any]],
    helper_map: Optional[Dict[str, str]] = None,
    allowed_globals: Iterable[str] = (),
    func_name: str = "solve",
    max_steps: int = 260,
) -> PromptResidualObservation:
    """Execute `candidate_source` strictly on the `prompt_io` pairs in `trace_sandbox`.

    Captures `(actual_i, err_i = expected_i - actual_i, abs_err, sign_err, ratio_hint,
    runtime_err_flag, intermediate_trace_state)` and formats `48-D` per-example residual
    vectors plus `28-D` 2nd-hop call-site behavioral sequences.
    """
    allowed_set = set(allowed_globals) | (set(helper_map.keys()) if helper_map else set())
    syn_ok, scp_ok, _ = verify_complete_function(
        candidate_source, params=("x", "y"), allowed_globals=allowed_set
    )
    num_beats, has_if, if_body_lineno, has_dead = _analyze_ast_structure_and_parsimony(candidate_source)

    # Link ONLY referenced helper functions so multi-round sandbox calls stay fast & pure
    helper_prefix = ""
    if helper_map:
        used_helpers = [src for fn_id, src in helper_map.items() if fn_id in candidate_source]
        if used_helpers:
            helper_prefix = "\n\n".join(used_helpers) + "\n\n"
    full_exec_src = helper_prefix + candidate_source
    lineno_offset = helper_prefix.count("\n")

    examples: List[PromptExampleResidual] = []
    per_io_feats: List[Tuple[float, ...]] = []
    t0_list: List[float] = []
    all_have_valid_t0 = True
    n_passed = 0
    if_taken_count = 0
    abs_errs: List[float] = []

    for x_i, y_i, exp_i in prompt_io:
        xf = _clamp_finite(x_i)
        yf = _clamp_finite(y_i)
        ef = _clamp_finite(exp_i)

        if not (syn_ok and scp_ok):
            tr_ok = False
            ret_val = None
            err_msg = "SyntaxOrScopeError"
            steps = ()
        else:
            tr = trace_function_execution(full_exec_src, func_name, args=(x_i, y_i), max_steps=max_steps)
            tr_ok = tr.ok and _is_valid_numeric_output(tr.return_value)
            ret_val = tr.return_value if tr_ok else None
            err_msg = tr.error if not tr.ok else (None if tr_ok else f"InvalidReturn:{tr.return_value!r}")
            steps = tr.steps

        # Extract intermediate local state (`t0`, `t1`) and `if`-branch coverage
        state_snap: Dict[str, Any] = {}
        if steps:
            state_snap = dict(steps[-1].post_state)
            if if_body_lineno is not None:
                target_ln = lineno_offset + if_body_lineno
                if any(st.lineno == target_ln for st in steps):
                    if_taken_count += 1

        raw_t0 = state_snap.get("t0", None)
        has_t0 = _is_valid_numeric_output(raw_t0)
        v_t0 = _clamp_finite(raw_t0) if has_t0 else 0.0
        if has_t0:
            t0_list.append(v_t0)
        else:
            all_have_valid_t0 = False

        raw_t1 = state_snap.get("t1", None)
        has_t1 = _is_valid_numeric_output(raw_t1)
        v_t1 = _clamp_finite(raw_t1) if has_t1 else 0.0

        if tr_ok:
            af = _clamp_finite(ret_val)
            err = _clamp_finite(ef - af)
            abs_err = abs(err)
            passed = _values_equal(ret_val, exp_i)
            if passed:
                n_passed += 1
            sign_err = 1.0 if err > 1e-5 else (-1.0 if err < -1e-5 else 0.0)
            ratio_hint = _safe_div(ef, af, default=0.0)
            runtime_flag = 0.0
        else:
            af = 0.0
            err = ef
            abs_err = abs(ef) + 25.0
            passed = False
            sign_err = 0.0
            ratio_hint = 0.0
            runtime_flag = 1.0

        abs_errs.append(abs_err)
        examples.append(
            PromptExampleResidual(
                x=int(x_i),
                y=int(y_i),
                expected=exp_i,
                actual=ret_val,
                err=err,
                abs_err=abs_err,
                sign_err=sign_err,
                ratio_hint=ratio_hint,
                runtime_err=(runtime_flag > 0.5),
                passed=passed,
                has_t0=has_t0,
                v_t0=v_t0,
                has_t1=has_t1,
                v_t1=v_t1,
                error_msg=err_msg,
            )
        )

        # Build 48-D bounded per-example residual feature vector
        h_t0_f = 1.0 if has_t0 else 0.0
        h_t1_f = 1.0 if has_t1 else 0.0
        dt0 = (ef - v_t0) if has_t0 else 0.0
        dt1 = (ef - v_t1) if has_t1 else 0.0
        ok_f = 1.0 - runtime_flag

        feat_48 = (
            1.0 if passed else 0.0,
            runtime_flag,
            math.tanh(xf / 10.0),
            math.tanh(yf / 10.0),
            math.tanh(ef / 15.0),
            ok_f * math.tanh(af / 15.0),
            ok_f * math.tanh(af / 60.0),
            ok_f * math.tanh(err / 3.0),
            ok_f * math.tanh(err / 10.0),
            ok_f * math.tanh(err / 40.0),
            math.tanh(abs_err / 10.0),
            sign_err,
            1.0 if (ok_f > 0.5 and ef * af < -1e-5) else 0.0,
            ok_f * _near_flag(ef + af, 0.0),
            ok_f * math.tanh(ratio_hint / 3.0),
            ok_f * _near_flag(ef, 2.0 * af),
            ok_f * _near_flag(2.0 * ef, af),
            ok_f * _near_flag(ef, 3.0 * af),
            ok_f * _near_flag(err, 1.0),
            ok_f * _near_flag(err, -1.0),
            ok_f * _near_flag(err, 2.0),
            ok_f * _near_flag(err, -2.0),
            ok_f * _near_flag(err, 3.0),
            ok_f * _near_flag(err, -3.0),
            ok_f * _near_flag(err, xf),
            ok_f * _near_flag(err, -xf),
            ok_f * _near_flag(err, yf),
            ok_f * _near_flag(err, -yf),
            ok_f * _near_flag(err, 2.0 * xf),
            ok_f * _near_flag(err, 2.0 * yf),
            ok_f * _near_flag(err, 2.0 * (xf - yf)),
            ok_f * _near_flag(err, 2.0 * (yf - xf)),
            1.0 if xf >= yf else -1.0,
            1.0 if (int(round(xf)) % 2 == 0) else -1.0,
            h_t0_f,
            h_t0_f * math.tanh(v_t0 / 15.0),
            h_t0_f * math.tanh(dt0 / 10.0),
            h_t0_f * _near_flag(dt0, 0.0),
            h_t0_f * _near_flag(dt0, xf),
            h_t0_f * _near_flag(dt0, -xf),
            h_t0_f * _near_flag(dt0, yf),
            h_t0_f * _near_flag(dt0, -yf),
            h_t0_f * _near_flag(dt0, 3.0),
            h_t0_f * _near_flag(dt0, -2.0),
            h_t0_f * _near_flag(ef, 2.0 * v_t0),
            h_t0_f * _near_flag(ef, abs(v_t0)),
            h_t1_f,
            h_t1_f * math.tanh(dt1 / 10.0),
        )
        assert len(feat_48) == RESID_PER_IO_DIM
        per_io_feats.append(feat_48)

    n_total = len(prompt_io)
    passed_all = (n_total > 0 and n_passed == n_total)
    has_vacuous = has_if and (if_taken_count == 0 or if_taken_count == n_total)
    parsimony_pen = compute_parsimony_penalty(num_beats, has_if, has_vacuous, has_dead)

    # Check 1-or-2-step algebraic alignment of traced `t0` with `expected` across all 4 prompt inputs
    inter_bonus = 0.0
    aff_dt0 = (0.0, 0.0, 0.0, 0.0)
    if all_have_valid_t0 and len(t0_list) == n_total and n_total > 0:
        p_xs = [float(x_i) for x_i, _, _ in prompt_io]
        p_ys = [float(y_i) for _, y_i, _ in prompt_io]
        dt0_vec = [_clamp_finite(exp_i) - v0 for (_, _, exp_i), v0 in zip(prompt_io, t0_list)]
        aff_dt0 = _fit_small_affine_residual(p_xs, p_ys, dt0_vec)
        mul_abs_checks = (
            aff_dt0[0],
            sum(_near_flag(_clamp_finite(exp_i), 2.0 * v0) for (_, _, exp_i), v0 in zip(prompt_io, t0_list)) / n_total,
            sum(_near_flag(_clamp_finite(exp_i), 3.0 * v0) for (_, _, exp_i), v0 in zip(prompt_io, t0_list)) / n_total,
            sum(_near_flag(_clamp_finite(exp_i), math.floor(v0 / 2.0)) for (_, _, exp_i), v0 in zip(prompt_io, t0_list)) / n_total,
            sum(_near_flag(_clamp_finite(exp_i), abs(v0)) for (_, _, exp_i), v0 in zip(prompt_io, t0_list)) / n_total,
        )
        inter_bonus = max(mul_abs_checks)

        # Inject 4-point finite-difference affine summary into last 2 channels of per_io_feats if high fit
        if aff_dt0[0] > 0.5:
            updated_feats: List[Tuple[float, ...]] = []
            for row_f in per_io_feats:
                rf_list = list(row_f)
                rf_list[46] = aff_dt0[1] / 2.0  # best_cx in [-1, 1]
                rf_list[47] = math.tanh(aff_dt0[3] / 4.0)  # best_c0 scaled
                updated_feats.append(tuple(rf_list))
            per_io_feats = updated_feats

        tx_seq = safe_callsite_beh_seq([(v0, float(x_i), exp_i) for (x_i, _, exp_i), v0 in zip(prompt_io, t0_list)])
        ty_seq = safe_callsite_beh_seq([(v0, float(y_i), exp_i) for (_, y_i, exp_i), v0 in zip(prompt_io, t0_list)])
    else:
        tx_seq = safe_callsite_beh_seq([(float(x_i), float(y_i), exp_i) for x_i, y_i, exp_i in prompt_io])
        ty_seq = safe_callsite_beh_seq([(float(y_i), float(x_i), exp_i) for x_i, y_i, exp_i in prompt_io])

    mean_abs = sum(abs_errs) / max(n_total, 1)
    parts: List[str] = []
    for ex in examples:
        if ex.runtime_err:
            parts.append(f"({ex.x},{ex.y}):ERR[{ex.error_msg}]")
        else:
            act_s = f"{ex.actual:.3f}" if isinstance(ex.actual, float) else f"{ex.actual}"
            exp_s = f"{ex.expected:.3f}" if isinstance(ex.expected, float) else f"{ex.expected}"
            err_s = f"{ex.err:+.3f}" if isinstance(ex.expected, float) or isinstance(ex.actual, float) else f"{int(round(ex.err)):+d}"
            t0_s = f",t0={ex.v_t0:g}" if ex.has_t0 else ""
            parts.append(f"({ex.x},{ex.y}):act={act_s}/exp={exp_s}(err={err_s}{t0_s})")
    vac_tag = " [VACUOUS_IF]" if has_vacuous else ""
    summary = f"prompt_pass={n_passed}/{n_total}{vac_tag} | " + "; ".join(parts)

    return PromptResidualObservation(
        candidate_source=candidate_source,
        syntax_valid=syn_ok,
        scope_valid=scp_ok,
        prompt_passed_count=n_passed,
        prompt_total=n_total,
        passed_all_prompt=passed_all,
        mean_abs_err=mean_abs,
        num_beats=num_beats,
        has_if_branch=has_if,
        if_taken_count=if_taken_count,
        has_vacuous_branch=has_vacuous,
        has_dead_assign=has_dead,
        parsimony_penalty=parsimony_pen,
        intermediate_align_bonus=inter_bonus,
        examples=tuple(examples),
        per_io_features=tuple(per_io_feats),
        hop2_tx_beh_seq=tuple(tuple(r) for r in tx_seq),
        hop2_ty_beh_seq=tuple(tuple(r) for r in ty_seq),
        has_valid_hop2_t0=(all_have_valid_t0 and len(t0_list) == n_total and n_total > 0),
        summary_str=summary,
    )


def compute_candidate_selection_key(
    obs: PromptResidualObservation,
    mode_score: float = 0.0,
    l3_hop2_resonance: float = 0.0,
) -> Tuple[float, ...]:
    """Rank candidates strictly from `prompt_io` residuals + Occam parsimony tie-breaking.

    Higher tuple is better:
      1. `passed_all_prompt` (`1.0` vs `0.0`)
      2. If `passed_all_prompt`: `-parsimony_penalty` (prefers clean straight-line over
         vacuous/spurious branches like `#141` `L1_0077`!)
      3. `prompt_passed_count` (`0..4`)
      4. Intermediate 1-step / 2nd-hop resonance (`max(intermediate_align_bonus, l3_hop2_resonance)`)
      5. `-log1p(mean_abs_err)` + `-0.15 * parsimony_penalty`
      6. `mode_score` (Right-Brain Callosum confidence tie-breaker)
    """
    valid_flag = 1.0 if (obs.syntax_valid and obs.scope_valid) else 0.0
    if obs.passed_all_prompt:
        return (
            valid_flag,
            1.0,
            -obs.parsimony_penalty,
            float(obs.prompt_passed_count),
            0.0,
            float(mode_score),
        )
    hop_align = max(float(obs.intermediate_align_bonus), float(l3_hop2_resonance))
    err_score = -math.log1p(min(obs.mean_abs_err, 1e6)) - 0.15 * obs.parsimony_penalty
    return (
        valid_flag,
        0.0,
        float(obs.prompt_passed_count),
        round(hop_align, 4),
        err_score,
        float(mode_score),
    )


# ---------------------------------------------------------------------------
# 3. `PromptResidualEncoder`: Projects Prompt Residuals into `(4, 256)` Frames
# ---------------------------------------------------------------------------


class PromptResidualEncoder(nn.Module):
    """Universal Residual Encoder mapping 4 prompt-I/O execution traces into `(4, 256)` frames.

    Strictly reuses `GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, and `_fp32_guard` from `model/`,
    projecting per-example prompt residuals + intermediate trace states (+ optional frozen
    universal `rb_beh` 2nd-hop behavioral queries over `C_L3`) onto `UniversalAnchorSpec`
    `(num_slots=4, slot_dim=256, unit_sphere_per_slot=True)` frames.
    """

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        per_io_dim: int = RESID_PER_IO_DIM,
        hidden_dim: int = 192,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.per_io_dim = int(per_io_dim)
        self.hidden_dim = int(hidden_dim)
        self.slot_dim = spec.slot_dim

        self.in_proj = nn.Sequential(
            nn.Linear(self.per_io_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=1,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )
        self.pool_proj = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim * 2 + self.per_io_dim * 4),
            nn.Linear(self.hidden_dim * 2 + self.per_io_dim * 4, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, spec.flat_dim),
        )
        # Universal 2nd-hop L3 resonance router (zero repo-specific parameters!)
        self.hop2_diag_proj = nn.Linear(3, self.slot_dim)
        self.hop2_slot_gate = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))

    def forward(
        self,
        res_feat_seq: torch.Tensor,
        hop2_tx_emb: Optional[torch.Tensor] = None,
        hop2_ty_emb: Optional[torch.Tensor] = None,
        hop2_valid: Optional[torch.Tensor] = None,
        l3_bank: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `(B, 4, 48)` prompt residuals -> unit-sphere `(B, 4, 256)` anchor frames."""
        bsz = res_feat_seq.size(0)
        clean_seq = torch.nan_to_num(res_feat_seq.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-10.0, 10.0)
        x = self.in_proj(clean_seq)
        h_io = self.deltanet(x)
        pooled = torch.cat([h_io.mean(dim=1), h_io[:, -1, :], clean_seq.reshape(bsz, -1)], dim=-1)
        raw_slots = self.pool_proj(pooled).view(bsz, self.spec.num_slots, self.slot_dim)

        if (
            l3_bank is not None
            and l3_bank.size(0) > 0
            and hop2_tx_emb is not None
            and hop2_ty_emb is not None
        ):
            with _fp32_guard(raw_slots.device):
                c_u = safe_unit_sphere(l3_bank)  # (2M, 256)
                q_tx = safe_unit_sphere(hop2_tx_emb)  # (B, 256)
                q_ty = safe_unit_sphere(hop2_ty_emb)  # (B, 256)

                sim_tx = q_tx @ c_u.T
                sim_ty = q_ty @ c_u.T
                max_tx = sim_tx.max(dim=-1, keepdim=True).values
                max_ty = sim_ty.max(dim=-1, keepdim=True).values

                ret_tx = F.softmax(sim_tx * 14.0, dim=-1) @ c_u
                ret_ty = F.softmax(sim_ty * 14.0, dim=-1) @ c_u

                v_mask = (
                    torch.ones((bsz, 1), device=raw_slots.device, dtype=torch.float32)
                    if hop2_valid is None
                    else hop2_valid.float().view(bsz, 1).clamp(0.0, 1.0)
                )
                diag_delta = v_mask * self.hop2_diag_proj(
                    torch.cat([max_tx, max_ty, max_tx - max_ty], dim=-1)
                )
                gate = torch.sigmoid(self.hop2_slot_gate)
                s0 = raw_slots[:, 0, :]
                s1 = raw_slots[:, 1, :] + diag_delta
                s2 = raw_slots[:, 2, :] + v_mask * (gate * ret_tx + (1.0 - gate) * q_tx) * 2.0
                s3 = raw_slots[:, 3, :] + v_mask * (gate * ret_ty + (1.0 - gate) * q_ty) * 2.0
                raw_slots = torch.stack([s0, s1, s2, s3], dim=1)

        return safe_unit_sphere(raw_slots)


# ---------------------------------------------------------------------------
# 4. L3-Decoupled Execution Grounding Head & Universal Repair Right Brain
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# BUG FIX DOCUMENTATION (`#141` Pitfall #2 — L3 `exec_mse` Gradient Interference):
# (1) Problem Fixed: In `#141`, applying a uniform `3.5 * exec_mse` auxiliary scalar
#     regression loss across the full `256-D` Right-Brain hidden state `h_t` on ALL
#     beats lifted pure-L1 Pass@4 (`+9.38pp`) but degraded `Bench-1C-L3Comp` (`3.12%`
#     Pass@1 vs `6.25%` ASTOnly) because scalar execution-magnitude gradients competed
#     directly with 48-way unit-sphere `Slot 2 (ARG0_CALLEE)` alignment on L3 calls.
# (2) Resolution Logic: `DecoupledExecStateHead` isolates `Sigma_t -> Sigma_{t+1}`
#     grounding strictly onto a dedicated trailing hidden subspace slice
#     `h_exec = h[..., sem_dim:]` (`48-D`), keeping `h_sem = h[..., :sem_dim]` (`208-D`)
#     100% dedicated to `CallosumIndep4SlotHead` and L3 Cartridge cross-attention.
#     Additionally, on L3-call beats (`is_l3_beat == True`), gradient flow into the
#     recurrent trunk is attenuated by `l3_trunk_grad_scale <= 0.05` (`<= 0.15x`),
#     paired with direct hard-negative L3 Slot-2 cosine margin alignment (`margin=0.25`).
# (3) Subsequent Development Caveats: Always slice `h_sem = h[..., :sem_dim]` before
#     passing hidden states to `CallosumIndep4SlotHead`; never attach auxiliary scalar
#     MSE heads directly to `h_sem` when fine-grained L3 cartridge snapping is active.
# ---------------------------------------------------------------------------
class DecoupledExecStateHead(nn.Module):
    """Dedicated subspace-sliced `Sigma_t -> Sigma_{t+1}` execution grounding head."""

    def __init__(
        self,
        sem_dim: int = 208,
        exec_slice_dim: int = 48,
        exec_state_dim: int = GOAL_EXEC_STATE_DIM,
        l1_exec_weight: float = 3.0,
        l3_trunk_grad_scale: float = 0.05,
    ) -> None:
        super().__init__()
        assert l3_trunk_grad_scale <= 0.15, "L3 trunk exec_mse scale must be <= 0.15x"
        self.sem_dim = int(sem_dim)
        self.exec_slice_dim = int(exec_slice_dim)
        self.exec_state_dim = int(exec_state_dim)
        self.l1_exec_weight = float(l1_exec_weight)
        self.l3_trunk_grad_scale = float(l3_trunk_grad_scale)

        self.net = nn.Sequential(
            MPSafeLayerNorm(self.exec_slice_dim),
            nn.Linear(self.exec_slice_dim, self.exec_state_dim),
        )

    def predict_from_full_h(self, h: torch.Tensor) -> torch.Tensor:
        """Predict `64-D` execution state strictly from trailing slice `h[..., sem_dim:]`."""
        h_exec = h[..., self.sem_dim : self.sem_dim + self.exec_slice_dim]
        return self.net(h_exec)

    def compute_loss(
        self,
        h_flat: torch.Tensor,
        target_exec_flat: torch.Tensor,
        is_l3_beat_flat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute L3-decoupled execution grounding MSE loss on `(N, H)` valid beats."""
        if h_flat.numel() == 0:
            return h_flat.sum() * 0.0
        h_exec = h_flat[:, self.sem_dim : self.sem_dim + self.exec_slice_dim]
        if is_l3_beat_flat is not None and bool(is_l3_beat_flat.any()):
            m_l3 = is_l3_beat_flat.bool().unsqueeze(-1)
            s = self.l3_trunk_grad_scale
            h_l3_scaled = s * h_exec + (1.0 - s) * h_exec.detach()
            h_in = torch.where(m_l3, h_l3_scaled, h_exec)
        else:
            h_in = h_exec
        pred = self.net(h_in)
        return self.l1_exec_weight * F.mse_loss(pred.float(), target_exec_flat.float())


class UniversalRepairDeltaNetRightBrain(nn.Module):
    """Unified Multi-Round Execute-and-Repair Right Brain (`GatedDeltaNetStreamV6`).

    Supports BOTH:
      - **Round 0 (Blind Synthesis)**:
        `[Goal_seed] -> draft_beats` (`0` sandbox calls)
      - **Repair Rounds `r = 1..3` (Residual-Conditioned Synthesis)**:
        `[Goal_seed, Draft_P^(r-1)_frames, Residual_Delta_err_frame] -> repaired_beats`
    in a single unified recurrent `GatedDeltaNetStreamV6` stream with exact mask/step equivalence!
    """

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        io_feat_dim: int = GOAL_IO_FEAT_DIM,
        hidden_dim: int = 256,
        exec_slice_dim: int = 48,
        num_layers: int = 2,
        num_heads: int = 4,
        num_modes: int = 4,
        exec_state_dim: int = GOAL_EXEC_STATE_DIM,
        use_l3_cross_attn: bool = False,
        num_l3_queries: int = 4,
        l1_exec_weight: float = 3.0,
        l3_trunk_grad_scale: float = 0.05,
    ) -> None:
        super().__init__()
        assert hidden_dim > exec_slice_dim and (hidden_dim - exec_slice_dim) >= 64
        self.spec = spec
        self.hidden_dim = int(hidden_dim)
        self.exec_slice_dim = int(exec_slice_dim)
        self.sem_dim = self.hidden_dim - self.exec_slice_dim
        self.slot_dim = spec.slot_dim
        self.use_l3_cross_attn = bool(use_l3_cross_attn)
        self.num_l3_queries = int(num_l3_queries)

        # 1. Universal Goal Encoder over the 4 prompt `(x, y) -> out` examples
        self.goal_io_proj = nn.Sequential(
            nn.Linear(io_feat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.goal_deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=1,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )
        self.goal_pool = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim * 2 + io_feat_dim * 4),
            nn.Linear(self.hidden_dim * 2 + io_feat_dim * 4, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )

        # 2. Prompt Residual Encoder (`(B, 4, 48)` -> `(B, 4, 256)` Universal Anchor Frames)
        self.residual_encoder = PromptResidualEncoder(
            spec=spec,
            per_io_dim=RESID_PER_IO_DIM,
            hidden_dim=192,
            num_heads=4,
        )

        # 3. Optional Universal L3 Cartridge Working-Memory Cross-Attention (Goal + Per-Step!)
        if self.use_l3_cross_attn:
            self.beh_proj = nn.Linear(self.slot_dim, self.hidden_dim)
            self.l3_q_proj = nn.Linear(self.hidden_dim, self.num_l3_queries * self.slot_dim)
            self.l3_fuse = nn.Sequential(
                MPSafeLayerNorm(self.hidden_dim + self.num_l3_queries * self.slot_dim),
                nn.Linear(self.hidden_dim + self.num_l3_queries * self.slot_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                MPSafeLayerNorm(self.hidden_dim),
            )
            # Per-step semantic-slice L3 cross-attention (`h_sem` + optional 2nd-hop residual hints)
            self.step_l3_q = nn.Linear(self.sem_dim, 2 * self.slot_dim)
            self.step_l3_fuse = nn.Sequential(
                MPSafeLayerNorm(self.sem_dim + 4 * self.slot_dim),
                nn.Linear(self.sem_dim + 4 * self.slot_dim, self.sem_dim),
                nn.SiLU(),
                nn.Linear(self.sem_dim, self.sem_dim),
                MPSafeLayerNorm(self.sem_dim),
            )

        # 4. Unified Recurrent Stream Projections
        self.goal_to_seed = nn.Linear(self.hidden_dim, spec.flat_dim)
        self.beat_in_proj = nn.Sequential(
            nn.Linear(spec.flat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.phase_emb = nn.Embedding(NUM_REPAIR_PHASES, self.hidden_dim)
        self.goal_step_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.resid_step_proj = nn.Sequential(
            nn.Linear(spec.flat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )

        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )

        # 5. Subspace-Decoupled Heads:
        #    - `callosum` reads ONLY `h_sem = h[..., :sem_dim]`
        #    - `exec_state_head` reads ONLY `h_exec = h[..., sem_dim:]`
        self.callosum = CallosumIndep4SlotHead(
            hidden_dim=self.sem_dim,
            spec=spec,
            num_modes=num_modes,
            ema_balance_strength=0.25,
            repel_cos_threshold=0.28,
        )
        # Dedicated repair-phase mode scorer so repair-round mode specialization never skews
        # Round-0 blind Top-1 (`Arm_0_Blind_Top1_Decoupled`) mode selection!
        self.repair_mode_scorer = nn.Sequential(
            MPSafeLayerNorm(self.sem_dim),
            nn.Linear(self.sem_dim, self.sem_dim // 2),
            nn.SiLU(),
            nn.Linear(self.sem_dim // 2, num_modes),
        )
        # Universal lossless spherical residual-to-Slot2 pointer gate for 2-hop L3 repair
        if self.use_l3_cross_attn:
            self.hop2_pointer_gate = nn.Sequential(
                MPSafeLayerNorm(self.sem_dim),
                nn.Linear(self.sem_dim, 3),
            )
        self.exec_state_head = DecoupledExecStateHead(
            sem_dim=self.sem_dim,
            exec_slice_dim=self.exec_slice_dim,
            exec_state_dim=exec_state_dim,
            l1_exec_weight=l1_exec_weight,
            l3_trunk_grad_scale=l3_trunk_grad_scale,
        )

    def predict_k_frames_for_phase(
        self,
        h_sem: torch.Tensor,
        is_repair: bool = False,
        resid_frame_flat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict `K=4` mode frames + phase-specific mode logits (Round-0 vs Repair)."""
        frames_k, r0_logits = self.callosum.predict_k_frames(h_sem)
        if not is_repair:
            return frames_k, r0_logits
        if self.use_l3_cross_attn and resid_frame_flat is not None:
            # Lossless 256-D spherical blend of Slot 2 with PromptResidualEncoder hop-2 vectors
            gw = F.softmax(self.hop2_pointer_gate(h_sem).float(), dim=-1)  # (N, 3)
            w_keep = gw[:, 0].view(-1, 1, 1)
            w_tx = gw[:, 1].view(-1, 1, 1)
            w_ty = gw[:, 2].view(-1, 1, 1)
            r_tx = resid_frame_flat[:, 2, :].unsqueeze(1)  # (N, 1, D)
            r_ty = resid_frame_flat[:, 3, :].unsqueeze(1)  # (N, 1, D)
            s2_blend = safe_unit_sphere(w_keep * frames_k[:, :, 2, :] + w_tx * r_tx + w_ty * r_ty)
            frames_k = torch.stack(
                [frames_k[:, :, 0, :], frames_k[:, :, 1, :], s2_blend, frames_k[:, :, 3, :]], dim=2
            )
        rep_logits = self.repair_mode_scorer(h_sem)
        return frames_k, rep_logits

    def extract_sem_state(
        self,
        h: torch.Tensor,
        l3_bank: Optional[torch.Tensor] = None,
        resid_frame: Optional[torch.Tensor] = None,
        has_repair_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract primary semantic subspace `h_sem` (`(..., sem_dim)`) with per-step L3 readout."""
        orig_shape = h.shape[:-1]
        h_sem = h[..., : self.sem_dim].reshape(-1, self.sem_dim)
        if not self.use_l3_cross_attn or l3_bank is None or l3_bank.size(0) == 0:
            return h_sem.view(*orig_shape, self.sem_dim)

        n_flat = h_sem.size(0)
        with _fp32_guard(h.device):
            c_u = safe_unit_sphere(l3_bank)  # (2M, D)
            q_step = safe_unit_sphere(self.step_l3_q(h_sem).view(n_flat, 2, self.slot_dim))
            w_step = F.softmax(torch.einsum("nqd,md->nqm", q_step, c_u) * 10.0, dim=-1)
            ctx_step = torch.einsum("nqm,md->nqd", w_step, c_u)  # (N, 2, D)

            if resid_frame is not None:
                rf = resid_frame
                if rf.dim() == 3 and len(orig_shape) == 2:
                    rf = rf.unsqueeze(1).expand(orig_shape[0], orig_shape[1], 4, self.slot_dim)
                rf_flat = rf.reshape(n_flat, 4, self.slot_dim)
                q_res = safe_unit_sphere(rf_flat[:, 2:4, :])  # (N, 2, D)
                w_res = F.softmax(torch.einsum("nqd,md->nqm", q_res, c_u) * 12.0, dim=-1)
                ctx_res = torch.einsum("nqm,md->nqd", w_res, c_u)
                if has_repair_mask is not None:
                    rm = has_repair_mask.float()
                    if rm.dim() == 1 and len(orig_shape) == 2:
                        rm = rm.unsqueeze(1).expand(orig_shape[0], orig_shape[1])
                    ctx_res = ctx_res * rm.reshape(n_flat, 1, 1)
            else:
                ctx_res = torch.zeros_like(ctx_step)

            l3_feat = torch.cat([ctx_step.reshape(n_flat, -1), ctx_res.reshape(n_flat, -1)], dim=-1)
        h_sem_out = h_sem + self.step_l3_fuse(torch.cat([h_sem, l3_feat], dim=-1))
        return h_sem_out.view(*orig_shape, self.sem_dim)

    def encode_goal(
        self,
        goal_io_seq: torch.Tensor,
        l3_bank: Optional[torch.Tensor] = None,
        frozen_beh_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, 4, 32)` prompt I/O (+ optional `C_L3` & frozen `rb_beh`) -> `(goal_h, seed_frame)`."""
        bsz = goal_io_seq.size(0)
        x = self.goal_io_proj(goal_io_seq.float())
        h_io = self.goal_deltanet(x)
        flat_io = goal_io_seq.float().reshape(bsz, -1)
        g = self.goal_pool(torch.cat([h_io.mean(dim=1), h_io[:, -1, :], flat_io], dim=-1))

        if self.use_l3_cross_attn and l3_bank is not None and l3_bank.size(0) > 0:
            if frozen_beh_emb is not None:
                g = g + self.beh_proj(frozen_beh_emb.float())
            with _fp32_guard(g.device):
                q_all = self.l3_q_proj(g).view(bsz, self.num_l3_queries, self.slot_dim)
                if frozen_beh_emb is not None:
                    # Anchor queries 0..2 on frozen universal behavioral trunk, leaving query 3 free for multi-hop
                    anchor_pad = torch.zeros_like(q_all)
                    n_anc = max(1, self.num_l3_queries - 1)
                    anchor_pad[:, :n_anc, :] = frozen_beh_emb.float().unsqueeze(1).expand(bsz, n_anc, self.slot_dim)
                    q_all = q_all + anchor_pad
                q_u = safe_unit_sphere(q_all)
                c_u = safe_unit_sphere(l3_bank)
                attn_w = F.softmax(torch.einsum("bqd,md->bqm", q_u, c_u) * 10.0, dim=-1)
                ctx = torch.einsum("bqm,md->bqd", attn_w, c_u).reshape(bsz, -1)
            g = g + self.l3_fuse(torch.cat([g, ctx], dim=-1))

        seed_frame = safe_unit_sphere(self.goal_to_seed(g).view(bsz, self.spec.num_slots, self.slot_dim))
        return g, seed_frame

    def _embed_step_input(
        self,
        frames: torch.Tensor,
        phase_ids: torch.Tensor,
        goal_h: torch.Tensor,
        resid_step_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project `(..., 4, 256)` frames + phase tags + persistent goal/repair conditioning."""
        flat = frames.float().reshape(*frames.shape[:-2], self.spec.flat_dim)
        x = self.beat_in_proj(flat) + self.phase_emb(phase_ids)
        g_bias = self.goal_step_proj(goal_h)
        if x.dim() == 3 and g_bias.dim() == 2:
            g_bias = g_bias.unsqueeze(1)
        x = x + g_bias
        if resid_step_bias is not None:
            rb = resid_step_bias
            if x.dim() == 3 and rb.dim() == 2:
                rb = rb.unsqueeze(1)
            x = x + rb
        return x

    def forward_unified_teacher_forced(
        self,
        goal_io_seq: torch.Tensor,
        target_frames: torch.Tensor,
        target_mask: torch.Tensor,
        has_repair_ctx: Optional[torch.Tensor] = None,
        draft_frames: Optional[torch.Tensor] = None,
        draft_mask: Optional[torch.Tensor] = None,
        resid_frame: Optional[torch.Tensor] = None,
        l3_bank: Optional[torch.Tensor] = None,
        frozen_beh_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unified recurrent forward for BOTH Round-0 and Repair Rounds `r >= 1`.

        Sequence layout entering `GatedDeltaNetStreamV6`:
          - `[Goal_seed (1), Draft_beats (L_d, masked when Round-0), Residual_beat (1, masked when Round-0), Target_beats[:, :-1] (T-1)]`
        Because `GatedDeltaNetStreamV6` freezes matrix state `S` completely whenever `mask == False`,
        Round-0 items (`has_repair_ctx == False`) receive the exact same hidden states as `[Goal_seed, Target[:, :-1]]`,
        and Repair items (`has_repair_ctx == True`) read `[Goal_seed, Draft[:len], Residual_beat, Target[:, :-1]]`!

        Returns hidden states `h_target: (B, T_out, H)` aligned 1-to-1 with `target_frames`!
        """
        bsz, t_out, _, _ = target_frames.shape
        device = target_frames.device
        goal_h, seed_frame = self.encode_goal(goal_io_seq, l3_bank=l3_bank, frozen_beh_emb=frozen_beh_emb)

        if has_repair_ctx is None or not bool(has_repair_ctx.any()) or draft_frames is None or resid_frame is None:
            # Pure Round-0 batch fast path
            if t_out > 1:
                seq_frames = torch.cat([seed_frame.unsqueeze(1), target_frames[:, :-1]], dim=1)
                phases = torch.full((bsz, t_out), PHASE_TARGET_BEAT, dtype=torch.long, device=device)
                phases[:, 0] = PHASE_GOAL_SEED
            else:
                seq_frames = seed_frame.unsqueeze(1)
                phases = torch.full((bsz, 1), PHASE_GOAL_SEED, dtype=torch.long, device=device)
            x = self._embed_step_input(seq_frames, phases, goal_h, resid_step_bias=None)
            return self.deltanet(x, mask=target_mask)

        # Mixed Round-0 + Repair Round batch
        rep_bool = has_repair_ctx.to(device=device, dtype=torch.bool)
        l_draft = draft_frames.size(1)
        d_mask = (draft_mask.to(device=device, dtype=torch.bool) & rep_bool.unsqueeze(1))

        # Build unified sequence: [Goal_seed(1), Draft(L_d), Resid(1), Target[:-1](T_out-1)]
        parts_f: List[torch.Tensor] = [
            seed_frame.unsqueeze(1),
            draft_frames,
            resid_frame.unsqueeze(1),
        ]
        parts_m: List[torch.Tensor] = [
            torch.ones((bsz, 1), dtype=torch.bool, device=device),
            d_mask,
            rep_bool.unsqueeze(1),
        ]
        parts_p: List[torch.Tensor] = [
            torch.full((bsz, 1), PHASE_GOAL_SEED, dtype=torch.long, device=device),
            torch.full((bsz, l_draft), PHASE_DRAFT_BEAT, dtype=torch.long, device=device),
            torch.full((bsz, 1), PHASE_RESIDUAL_BEAT, dtype=torch.long, device=device),
        ]
        if t_out > 1:
            parts_f.append(target_frames[:, :-1])
            parts_m.append(target_mask[:, 1:])
            parts_p.append(torch.full((bsz, t_out - 1), PHASE_TARGET_BEAT, dtype=torch.long, device=device))

        full_frames = torch.cat(parts_f, dim=1)
        full_mask = torch.cat(parts_m, dim=1)
        full_phases = torch.cat(parts_p, dim=1)

        # Persistent residual bias ONLY on target-decoding steps (after Residual_beat has been read!)
        x_base = self._embed_step_input(full_frames, full_phases, goal_h, resid_step_bias=None)
        r_bias = self.resid_step_proj(resid_frame.float().reshape(bsz, -1)) * rep_bool.float().unsqueeze(-1)
        # Apply r_bias starting at the Residual_beat position (`idx >= 1 + l_draft`)
        bias_seq = torch.zeros_like(x_base)
        bias_seq[:, 1 + l_draft :, :] = r_bias.unsqueeze(1)
        x_in = x_base + bias_seq

        h_full = self.deltanet(x_in, mask=full_mask)

        # Extract the exact hidden state predicting Target beat 0:
        # - For Round-0 items (`rep_bool == False`): position `0` (right after `Goal_seed`)
        # - For Repair items (`rep_bool == True`): position `1 + l_draft` (right after `Residual_beat`)
        h0_r0 = h_full[:, 0, :]
        h0_rep = h_full[:, 1 + l_draft, :]
        h_first = torch.where(rep_bool.unsqueeze(-1), h0_rep, h0_r0).unsqueeze(1)
        if t_out > 1:
            h_rest = h_full[:, 2 + l_draft :, :]
            return torch.cat([h_first, h_rest], dim=1)
        return h_first

    @torch.no_grad()
    def prefill_round_context(
        self,
        goal_h: torch.Tensor,
        seed_frame: torch.Tensor,
        draft_frames: Optional[torch.Tensor] = None,
        resid_frame: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        """Step-by-step recurrent context prefill for Round-0 or Repair Round `r >= 1`.

        Returns `(h_start, states, resid_step_bias)` bit-identical to `forward_unified_teacher_forced`!
        """
        bsz = goal_h.size(0)
        device = goal_h.device
        p_goal = torch.full((bsz,), PHASE_GOAL_SEED, dtype=torch.long, device=device)
        x0 = self._embed_step_input(seed_frame, p_goal, goal_h, resid_step_bias=None)
        h_cur, states = self.deltanet.step(x0, states=None)

        if draft_frames is None or resid_frame is None:
            return h_cur, states, None

        p_draft = torch.full((bsz,), PHASE_DRAFT_BEAT, dtype=torch.long, device=device)
        for t in range(draft_frames.size(1)):
            xd = self._embed_step_input(draft_frames[:, t], p_draft, goal_h, resid_step_bias=None)
            h_cur, states = self.deltanet.step(xd, states=states)

        r_bias = self.resid_step_proj(resid_frame.float().reshape(bsz, -1))
        p_res = torch.full((bsz,), PHASE_RESIDUAL_BEAT, dtype=torch.long, device=device)
        xr = self._embed_step_input(resid_frame, p_res, goal_h, resid_step_bias=r_bias)
        h_cur, states = self.deltanet.step(xr, states=states)
        return h_cur, states, r_bias

    @torch.no_grad()
    def step_decode_beat(
        self,
        prev_target_frame: torch.Tensor,
        goal_h: torch.Tensor,
        states: Sequence[Optional[torch.Tensor]],
        resid_step_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Single target-decoding recurrent step (`PHASE_TARGET_BEAT`)."""
        bsz = prev_target_frame.size(0)
        p_tgt = torch.full((bsz,), PHASE_TARGET_BEAT, dtype=torch.long, device=prev_target_frame.device)
        xt = self._embed_step_input(prev_target_frame, p_tgt, goal_h, resid_step_bias=resid_step_bias)
        return self.deltanet.step(xt, states=states)


# ---------------------------------------------------------------------------
# 5. L3-Aware WTA + Contrastive Hard-Negative Margin Loss
# ---------------------------------------------------------------------------


def compute_repair_wta_and_l3_margin_loss(
    model: UniversalRepairDeltaNetRightBrain,
    h_sem_flat: torch.Tensor,
    target_frames_flat: torch.Tensor,
    target_slot_ids_flat: torch.Tensor,
    anchor_bank: UniversalSlotAnchorBank,
    target_l3_rows_flat: Optional[torch.Tensor] = None,
    c_l3: Optional[torch.Tensor] = None,
    is_repair_phase: bool = False,
    resid_frame_flat: Optional[torch.Tensor] = None,
    temp_l1: float = 0.10,
    temp_l3: float = 0.07,
    l3_margin: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """EMA-balanced `K=4` WTA loss with strengthened L3 Slot-2 contrastive margin alignment."""
    callosum = model.callosum
    device = h_sem_flat.device
    n = h_sem_flat.size(0)
    k = callosum.num_modes
    frames_k, mode_logits = model.predict_k_frames_for_phase(
        h_sem_flat, is_repair=is_repair_phase, resid_frame_flat=resid_frame_flat
    )  # (N, K, 4, D)

    with _fp32_guard(device):
        tgt_u = safe_unit_sphere(target_frames_flat)
        slot_cos = (frames_k * tgt_u.unsqueeze(1)).sum(dim=-1)  # (N, K, 4)
        mean_cos = slot_cos.mean(dim=-1)  # (N, K)

        with torch.no_grad():
            ema_cur = callosum.branch_load_ema.to(device=device, dtype=torch.float32)
            b_ema = -callosum.ema_balance_strength * (ema_cur - (1.0 / float(k))).unsqueeze(0)
            k_star = (mean_cos.detach() + b_ema).argmax(dim=-1)
            if callosum.training and n > 0:
                hist = F.one_hot(k_star, num_classes=k).float().mean(dim=0)
                callosum.branch_load_ema.copy_(
                    callosum.ema_decay * callosum.branch_load_ema
                    + (1.0 - callosum.ema_decay) * hist.to(callosum.branch_load_ema.device)
                )

        rows = torch.arange(n, device=device)
        win_frame = frames_k[rows, k_star]  # (N, 4, D)

        is_l3_mode = c_l3 is not None and target_l3_rows_flat is not None
        slot_weights = (
            torch.tensor([1.0, 0.8, 1.8, 1.1], device=device, dtype=torch.float32)
            if is_l3_mode
            else torch.tensor([1.0, 1.0, 1.1, 1.1], device=device, dtype=torch.float32)
        )
        loss_cos = ((1.0 - (win_frame * tgt_u).sum(dim=-1)) * slot_weights).mean()

        op_bank = anchor_bank.get_op_bank()
        sym_bank = anchor_bank.get_sym_bank()
        loss_s0 = F.cross_entropy((win_frame[:, 0, :] @ op_bank.T) / temp_l1, target_slot_ids_flat[:, 0].long())
        loss_s1 = F.cross_entropy((win_frame[:, 1, :] @ sym_bank.T) / temp_l1, target_slot_ids_flat[:, 1].long())
        loss_s3 = F.cross_entropy((win_frame[:, 3, :] @ sym_bank.T) / temp_l1, target_slot_ids_flat[:, 3].long())

        loss_margin = win_frame.sum() * 0.0
        if is_l3_mode:
            assert c_l3 is not None and target_l3_rows_flat is not None
            c_u = safe_unit_sphere(c_l3)
            is_l3 = target_l3_rows_flat >= 0
            s2_parts: List[torch.Tensor] = []
            if bool(is_l3.any()):
                l3_targets = target_l3_rows_flat[is_l3].long()
                sims_l3 = win_frame[is_l3, 2, :] @ c_u.T  # (N_l3, 2M)
                s2_parts.append(F.cross_entropy(sims_l3 / temp_l3, l3_targets))

                # Direct hard-negative cosine margin alignment on L3 Slot 2!
                n_l3 = sims_l3.size(0)
                r_l3 = torch.arange(n_l3, device=device)
                pos_sim = sims_l3[r_l3, l3_targets]
                pos_mask = F.one_hot(l3_targets, num_classes=c_u.size(0)).bool()
                hardest_neg = sims_l3.masked_fill(pos_mask, -1e9).max(dim=-1).values
                loss_margin = F.relu(l3_margin - (pos_sim - hardest_neg)).mean()
            if bool((~is_l3).any()):
                s2_parts.append(
                    F.cross_entropy(
                        (win_frame[~is_l3, 2, :] @ sym_bank.T) / temp_l1,
                        target_slot_ids_flat[~is_l3, 2].long(),
                    )
                )
            loss_s2 = sum(s2_parts) / max(len(s2_parts), 1)
            loss_ce = 0.25 * (loss_s0 + loss_s1 + 2.0 * loss_s2 + loss_s3)
        else:
            loss_s2 = F.cross_entropy((win_frame[:, 2, :] @ sym_bank.T) / temp_l1, target_slot_ids_flat[:, 2].long())
            loss_ce = 0.25 * (loss_s0 + loss_s1 + loss_s2 + loss_s3)

        loss_mode = F.cross_entropy(mode_logits.float(), k_star)

        # Within-sample #076-safe angular repulsion across BOTH full 4-slot frame AND Slot-2 specifically
        flat_k = safe_unit_sphere(frames_k.reshape(n, k, -1))
        sim_kk = torch.bmm(flat_k, flat_k.transpose(1, 2))
        eye = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)
        loss_repel_full = F.relu(sim_kk.masked_fill(eye, -1.0) - callosum.repel_cos_threshold).pow(2).mean()

        s2_k = safe_unit_sphere(frames_k[:, :, 2, :])  # (N, K, D)
        sim_s2 = torch.bmm(s2_k, s2_k.transpose(1, 2))
        loss_repel_s2 = F.relu(sim_s2.masked_fill(eye, -1.0) - 0.45).pow(2).mean()

        total = (
            loss_cos
            + 0.60 * loss_ce
            + 0.85 * loss_margin
            + 0.25 * loss_mode
            + 0.05 * loss_repel_full
            + 0.05 * loss_repel_s2
        )
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_cos": float(loss_cos.detach().item()),
            "loss_ce": float(loss_ce.detach().item()),
            "loss_margin": float(loss_margin.detach().item()),
        }


# ---------------------------------------------------------------------------
# 6. Deterministic Draft -> 4-Slot Frame Encoder & Rollout Helpers
# ---------------------------------------------------------------------------


def _next_temp_name(active_names: Sequence[str]) -> str:
    idx = 0
    existing = set(active_names)
    while f"t{idx}" in existing:
        idx += 1
    return f"t{idx}"


def _canonical_norm(code: str) -> str:
    return " ".join(code.strip().split())


def _render_l3_call_beat(
    lhs_name: str,
    fn_id: str,
    dir_flag: int,
    arg_bind: str,
    has_t0: bool,
) -> str:
    if not has_t0:
        return f"{lhs_name} = {fn_id}(x, y)" if dir_flag == 0 else f"{lhs_name} = {fn_id}(y, x)"
    return f"{lhs_name} = {fn_id}(t0, {arg_bind})" if dir_flag == 0 else f"{lhs_name} = {fn_id}({arg_bind}, t0)"


@torch.no_grad()
def encode_program_to_4slot_frames(
    program_source: str,
    anchor_bank: UniversalSlotAnchorBank,
    device: torch.device,
    c_l3: Optional[torch.Tensor] = None,
    fn_to_idx: Optional[Dict[str, int]] = None,
    max_beats: int = 5,
) -> torch.Tensor:
    """ deterministically compile a candidate Python function into `(T_draft, 4, 256)` frames."""
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    noop_frame = torch.stack(
        [
            op_bank[OP_TO_ID["PASS_NOOP"]],
            sym_bank[NONE_SYM_ID],
            sym_bank[NONE_SYM_ID],
            sym_bank[NONE_SYM_ID],
        ],
        dim=0,
    ).unsqueeze(0)

    try:
        mod = ast.parse(program_source)
    except SyntaxError:
        return noop_frame

    if not mod.body or not isinstance(mod.body[0], ast.FunctionDef):
        return noop_frame
    fn_node = mod.body[0]

    if c_l3 is None or not fn_to_idx:
        cf = compile_function_ast(fn_node, source_file="draft_l1")
        if cf is None or len(cf.beats) == 0:
            return noop_frame
        s_ids = [encode_beat_slot_ids(b) for b in cf.beats[:max_beats]]
        s_t = to_device_safe(torch.tensor(s_ids, dtype=torch.long), device)
        return anchor_bank.embed_slot_ids(s_t)

    # L3Comp draft frame compilation
    c_u = safe_unit_sphere(c_l3)
    active_names = ["x", "y"]
    frames: List[torch.Tensor] = []

    def _compile_stmt_list(stmts: Sequence[ast.stmt]) -> None:
        for st in stmts:
            if len(frames) >= max_beats:
                return
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name)
                and st.value.func.id in fn_to_idx
                and len(st.value.args) == 2
                and all(isinstance(a, ast.Name) for a in st.value.args)
            ):
                lhs = st.targets[0].id
                callee = st.value.func.id
                a0 = st.value.args[0].id  # type: ignore[attr-defined]
                a1 = st.value.args[1].id  # type: ignore[attr-defined]
                if a0 == "x" and a1 == "y":
                    dir_f, bind_nm = 0, "x"
                elif a0 == "y" and a1 == "x":
                    dir_f, bind_nm = 1, "y"
                elif a0 == "t0":
                    dir_f, bind_nm = 0, a1
                elif a1 == "t0":
                    dir_f, bind_nm = 1, a0
                else:
                    dir_f, bind_nm = 0, (a1 if a1 in active_names else "x")
                row_id = fn_to_idx[callee] * 2 + dir_f
                s3_id = encode_symbol_to_anchor_id(bind_nm, active_names, is_target_slot=False)
                frames.append(
                    torch.stack(
                        [
                            op_bank[OP_TO_ID["ASSIGN_CALL_2"]],
                            sym_bank[FRESH_SYM_ID],
                            c_u[row_id],
                            sym_bank[s3_id],
                        ],
                        dim=0,
                    )
                )
                if lhs not in active_names:
                    active_names.append(lhs)
            elif isinstance(st, ast.If):
                hdr_code = f"if {ast.unparse(st.test)}:\n        pass"
                stub = f"def _s({', '.join(active_names)}):\n    {hdr_code}"
                cf = compile_function_ast(ast.parse(stub).body[0], source_file="draft_l3_if")
                if cf is not None and len(cf.beats) >= 1:
                    s_t = to_device_safe(torch.tensor([encode_beat_slot_ids(cf.beats[0])], dtype=torch.long), device)
                    frames.append(anchor_bank.embed_slot_ids(s_t)[0])
                _compile_stmt_list(st.body)
            else:
                stmt_code = ast.unparse(st)
                stub = f"def _s({', '.join(active_names)}):\n    {stmt_code}"
                cf = compile_function_ast(ast.parse(stub).body[0], source_file="draft_l3_stmt")
                if cf is not None and len(cf.beats) >= 1:
                    s_tuple = encode_beat_slot_ids(cf.beats[0])
                    s_t = to_device_safe(torch.tensor([s_tuple], dtype=torch.long), device)
                    frames.append(anchor_bank.embed_slot_ids(s_t)[0])
                    if s_tuple[1] == FRESH_SYM_ID:
                        if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name):
                            nm = st.targets[0].id
                        else:
                            nm = _next_temp_name(active_names)
                        if nm not in active_names:
                            active_names.append(nm)

    _compile_stmt_list(fn_node.body)
    if not frames:
        return noop_frame
    return torch.stack(frames, dim=0)


def _pick_kth_masked(scores: torch.Tensor, mask: torch.Tensor, rank: int = 0) -> Tuple[int, float]:
    """Return `(anchor_id, margin_top1_minus_top2)` selecting the `rank`-th highest valid anchor."""
    masked = scores.masked_fill(~mask, float("-inf"))
    n_valid = int(mask.sum().item())
    if n_valid <= 0:
        return 0, 1e9
    k_top = min(max(2, rank + 1), n_valid)
    vals, idxs = torch.topk(masked, k=k_top)
    chosen = int(idxs[min(rank, k_top - 1)].item())
    margin = float((vals[0] - vals[1]).item()) if k_top >= 2 else 1e9
    return chosen, margin


@torch.no_grad()
def _rollout_single_trajectory(
    model: UniversalRepairDeltaNetRightBrain,
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: UniversalSlotAnchorBank,
    goal_h: torch.Tensor,
    h_start: torch.Tensor,
    st_start: Sequence[Optional[torch.Tensor]],
    resid_step_bias: Optional[torch.Tensor],
    resid_frame_single: Optional[torch.Tensor],
    mode_k: int,
    allowed_ops: Set[str],
    device: torch.device,
    max_beats: int = 5,
    is_l3_mode: bool = False,
    c_l3_mounted: Optional[torch.Tensor] = None,
    repo_fn_ids: Sequence[str] = (),
    blocked_l3_beat0_rows: Optional[Set[int]] = None,
    pivot_step: int = -1,
    pivot_slot: int = -1,
    pivot_rank: int = 0,
) -> Tuple[str, torch.Tensor, Tuple[int, int], List[bool]]:
    """Roll out 1 multi-step function trajectory from `(h_start, st_start)` for mode `mode_k`.

    Also returns `(min_margin_step, min_margin_slot)` from the Right Brain's continuous
    unit-sphere predictions so duplicate-draft avoidance can pivot the model's own
    most-uncertain slot cleanly without touching anything outside `prompt_io`!
    """
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    c_u = safe_unit_sphere(c_l3_mounted) if (is_l3_mode and c_l3_mounted is not None) else None
    is_rep_bool = resid_frame_single is not None
    has_rep_mask = (
        torch.ones((1,), device=device, dtype=torch.bool)
        if is_rep_bool
        else torch.zeros((1,), device=device, dtype=torch.bool)
    )

    h_sem0 = model.extract_sem_state(
        h_start, l3_bank=c_u, resid_frame=resid_frame_single, has_repair_mask=has_rep_mask
    )
    frames_k0, _ = model.predict_k_frames_for_phase(
        h_sem0, is_repair=is_rep_bool, resid_frame_flat=resid_frame_single
    )

    active_names = ["x", "y"]
    beat_codes: List[str] = []
    snapped_frames: List[torch.Tensor] = []
    guard_flags: List[bool] = []
    st_cur = [s.clone() if s is not None else None for s in st_start]
    in_if_body = False

    best_uncertain: Tuple[float, int, int] = (1e9, 0, 2 if is_l3_mode else 0)
    cur_z: Optional[torch.Tensor] = None

    for step_idx in range(max_beats):
        if step_idx == 0:
            z_hat = frames_k0[0, mode_k]
        else:
            assert cur_z is not None
            h_cur, st_cur = model.step_decode_beat(cur_z.unsqueeze(0), goal_h, st_cur, resid_step_bias)
            h_sem_t = model.extract_sem_state(
                h_cur, l3_bank=c_u, resid_frame=resid_frame_single, has_repair_mask=has_rep_mask
            )
            fk_t, ml_t = model.predict_k_frames_for_phase(
                h_sem_t, is_repair=is_rep_bool, resid_frame_flat=resid_frame_single
            )
            z_hat = fk_t[0, int(ml_t[0].argmax().item())]

        z_u = safe_unit_sphere(z_hat)
        fresh_nm = _next_temp_name(active_names)

        if is_l3_mode:
            assert c_u is not None
            step_ops = set(allowed_ops)
            if step_idx == 0:
                step_ops = {"ASSIGN_CALL_2"}
            elif step_idx == max_beats - 1:
                step_ops = {"RETURN_VAL"}
            elif step_idx >= 2:
                step_ops = step_ops - {"ASSIGN_CALL_2"}

            op_mask = build_op_valid_mask(len(active_names), device=device, allowed_ops=step_ops)
            r_s0 = pivot_rank if (step_idx == pivot_step and pivot_slot == 0) else 0
            s0_id, m_s0 = _pick_kth_masked(z_u[0] @ op_bank.T, op_mask, rank=r_s0)
            if m_s0 < best_uncertain[0]:
                best_uncertain = (m_s0, step_idx, 0)
            op_name = OP_VOCAB[s0_id]

            if op_name == "ASSIGN_CALL_2":
                has_t0 = "t0" in active_names
                m_c = torch.ones((c_u.size(0),), dtype=torch.bool, device=device)
                if not has_t0 and blocked_l3_beat0_rows:
                    if len(blocked_l3_beat0_rows) < c_u.size(0):
                        for dead_r in blocked_l3_beat0_rows:
                            if 0 <= dead_r < c_u.size(0):
                                m_c[dead_r] = False
                r_s2 = pivot_rank if (step_idx == pivot_step and pivot_slot == 2) else 0
                row_id, m_s2 = _pick_kth_masked(z_u[2] @ c_u.T, m_c, rank=r_s2)
                if m_s2 < best_uncertain[0]:
                    best_uncertain = (m_s2, step_idx, 2)
                fn_idx = row_id // 2
                dir_flag = row_id % 2
                if not has_t0:
                    s3_id = L1_SYM_COUNT + dir_flag
                else:
                    m3_xy = torch.zeros(NUM_SYM_ANCHORS, dtype=torch.bool, device=device)
                    m3_xy[L1_SYM_COUNT + 0] = True
                    m3_xy[L1_SYM_COUNT + 1] = True
                    r_s3 = pivot_rank if (step_idx == pivot_step and pivot_slot == 3) else 0
                    s3_id, m_s3 = _pick_kth_masked(z_u[3] @ sym_bank.T, m3_xy, rank=r_s3)
                    if m_s3 < best_uncertain[0]:
                        best_uncertain = (m_s3, step_idx, 3)

                fn_id = repo_fn_ids[fn_idx]
                arg_bind = decode_anchor_id_to_symbol(s3_id, active_names)
                expected_call = _render_l3_call_beat(fresh_nm, fn_id, dir_flag, arg_bind, has_t0)

                lb_active = list(active_names) + ([fn_id] if dir_flag == 0 else ["__pad_fn__", fn_id])
                lb_s2 = L1_SYM_COUNT + len(active_names) + dir_flag
                z_lb = anchor_bank.embed_slot_ids(
                    to_device_safe(torch.tensor([s0_id, FRESH_SYM_ID, lb_s2, s3_id], dtype=torch.long), device)
                )
                raw_toks = left_brain(z_lb.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                raw_code = detokenize_statement_surface(raw_toks, lb_active, fresh_name=fresh_nm)
                ver = verify_statement_code(raw_code, active_names=active_names, module_globals=repo_fn_ids)
                if (
                    ver.syntax_valid
                    and ver.scope_valid
                    and _canonical_norm(raw_code) == _canonical_norm(expected_call)
                ):
                    code = raw_code
                    guard_flags.append(False)
                else:
                    code = expected_call
                    guard_flags.append(True)

                beat_codes.append(code)
                active_names.append(fresh_nm)
                cur_z = torch.stack([op_bank[s0_id], sym_bank[FRESH_SYM_ID], c_u[row_id], sym_bank[s3_id]], dim=0)
                snapped_frames.append(cur_z)
            else:
                if step_idx == pivot_step and pivot_rank > 0:
                    z_snap, slot_ids, unc = _snap_l1_with_pivot(
                        z_u, anchor_bank, len(active_names), op_mask, pivot_slot, pivot_rank
                    )
                else:
                    z_snap, slot_ids = snap_slot_competitive_arity_masked(
                        z_u, anchor_bank, n_active=len(active_names), allowed_op_mask=op_mask
                    )
                    unc = _measure_l1_slot_uncertainty(z_u, slot_ids[0], anchor_bank, len(active_names), op_mask)
                if unc[0] < best_uncertain[0]:
                    best_uncertain = (unc[0], step_idx, unc[1])

                raw_toks = left_brain(z_snap.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                raw_code = detokenize_statement_surface(raw_toks, active_names, fresh_name=fresh_nm)
                code, trig = verify_or_repair_nonar_surface(
                    raw_code, slot_ids, active_names, fresh_name=fresh_nm, module_globals=repo_fn_ids
                )
                guard_flags.append(trig)
                beat_codes.append(code)
                if slot_ids[1] == FRESH_SYM_ID and not op_name.startswith("RETURN_"):
                    active_names.append(fresh_nm)
                cur_z = z_snap
                snapped_frames.append(cur_z)
                if op_name.startswith("RETURN_"):
                    break
        else:
            # Pure L1 arity-masked decoding
            step_ops = set(allowed_ops)
            if in_if_body or step_idx == max_beats - 1:
                step_ops = {op for op in step_ops if not op.startswith("IF_")}
            if step_idx == max_beats - 1:
                ret_ops = {op for op in step_ops if op.startswith("RETURN_")}
                if ret_ops:
                    step_ops = ret_ops

            op_mask = build_op_valid_mask(len(active_names), device=device, allowed_ops=step_ops)
            if step_idx == pivot_step and pivot_rank > 0:
                z_snap, slot_ids, unc = _snap_l1_with_pivot(
                    z_u, anchor_bank, len(active_names), op_mask, pivot_slot, pivot_rank
                )
            else:
                z_snap, slot_ids = snap_slot_competitive_arity_masked(
                    z_u, anchor_bank, n_active=len(active_names), allowed_op_mask=op_mask
                )
                unc = _measure_l1_slot_uncertainty(z_u, slot_ids[0], anchor_bank, len(active_names), op_mask)
            if unc[0] < best_uncertain[0]:
                best_uncertain = (unc[0], step_idx, unc[1])

            raw_toks = left_brain(z_snap.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
            raw_code = detokenize_statement_surface(raw_toks, active_names, fresh_name=fresh_nm)
            code, trig = verify_or_repair_nonar_surface(raw_code, slot_ids, active_names, fresh_name=fresh_nm)
            guard_flags.append(trig)
            beat_codes.append(code)

            op_name = OP_VOCAB[slot_ids[0]]
            if slot_ids[1] == FRESH_SYM_ID and not op_name.startswith(("RETURN_", "IF_", "PASS")):
                active_names.append(fresh_nm)
            cur_z = z_snap
            snapped_frames.append(cur_z)
            if in_if_body:
                in_if_body = False
            elif op_name.startswith("IF_"):
                in_if_body = True
            elif op_name.startswith("RETURN_"):
                break

    prog_src = assemble_function_source(beat_codes, func_name="solve", params=("x", "y"))
    frames_t = torch.stack(snapped_frames, dim=0)
    return prog_src, frames_t, (best_uncertain[1], best_uncertain[2]), guard_flags


def _measure_l1_slot_uncertainty(
    z_u: torch.Tensor,
    s0_id: int,
    anchor_bank: UniversalSlotAnchorBank,
    n_active: int,
    op_mask: torch.Tensor,
) -> Tuple[float, int]:
    from code_anchor.l0_ast.arity_mask import build_op_arity_slot_masks, get_op_arity_spec

    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    _, m0 = _pick_kth_masked(z_u[0] @ op_bank.T, op_mask, rank=0)
    best = (m0, 0)
    spec = get_op_arity_spec(s0_id)
    m1, m2, m3 = build_op_arity_slot_masks(s0_id, n_active=n_active, device=z_u.device)
    _, ms1 = _pick_kth_masked(z_u[1] @ sym_bank.T, m1, rank=0)
    if ms1 < best[0]:
        best = (ms1, 1)
    if not spec.tie_slot2_to_slot1:
        _, ms2 = _pick_kth_masked(z_u[2] @ sym_bank.T, m2, rank=0)
        if ms2 < best[0]:
            best = (ms2, 2)
    _, ms3 = _pick_kth_masked(z_u[3] @ sym_bank.T, m3, rank=0)
    if ms3 < best[0]:
        best = (ms3, 3)
    return best


def _snap_l1_with_pivot(
    z_u: torch.Tensor,
    anchor_bank: UniversalSlotAnchorBank,
    n_active: int,
    op_mask: torch.Tensor,
    pivot_slot: int,
    pivot_rank: int,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int], Tuple[float, int]]:
    from code_anchor.l0_ast.arity_mask import build_op_arity_slot_masks, get_op_arity_spec

    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    s0_id, m0 = _pick_kth_masked(z_u[0] @ op_bank.T, op_mask, rank=(pivot_rank if pivot_slot == 0 else 0))
    spec = get_op_arity_spec(s0_id)
    m1, m2, m3 = build_op_arity_slot_masks(s0_id, n_active=n_active, device=z_u.device)

    s1_id, ms1 = _pick_kth_masked(z_u[1] @ sym_bank.T, m1, rank=(pivot_rank if pivot_slot == 1 else 0))
    if spec.tie_slot2_to_slot1:
        s2_id, ms2 = s1_id, 1e9
    else:
        s2_id, ms2 = _pick_kth_masked(z_u[2] @ sym_bank.T, m2, rank=(pivot_rank if pivot_slot == 2 else 0))
    if spec.collapse_opt_pair and s2_id == NONE_SYM_ID:
        s3_id, ms3 = NONE_SYM_ID, 1e9
    else:
        s3_id, ms3 = _pick_kth_masked(z_u[3] @ sym_bank.T, m3, rank=(pivot_rank if pivot_slot == 3 else 0))

    snapped = torch.stack([op_bank[s0_id], sym_bank[s1_id], sym_bank[s2_id], sym_bank[s3_id]], dim=0)
    unc = min([(m0, 0), (ms1, 1), (ms2, 2), (ms3, 3)], key=lambda x: x[0])
    return snapped, (s0_id, s1_id, s2_id, s3_id), unc


# ---------------------------------------------------------------------------
# 7. Test-Time Execute-and-Repair Loop (STRICTLY `prompt_io` ONLY!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepairRoundTrace:
    """Audit record for a single Round (`r = 0..R_max`) of Execute-and-Repair."""

    round_idx: int
    parent_draft: Optional[str]
    parent_residual_summary: Optional[str]
    candidates: Tuple[str, ...]
    candidate_prompt_passes: Tuple[int, ...]
    selected_candidate: str
    selected_prompt_passed: int
    selected_residual_summary: str


@dataclass(frozen=True)
class RepairSynthesisResult:
    """Final output and multi-round trajectory log of `synthesize_with_prompt_repair`."""

    final_source: str
    final_prompt_passed: int
    passed_all_prompt: bool
    has_vacuous_branch: bool
    rounds_used: int
    total_prompt_sandbox_evals: int
    lb_guard_triggers: int
    lb_total_beats: int
    stopped_early: bool
    round_traces: Tuple[RepairRoundTrace, ...]


@torch.no_grad()
def synthesize_with_prompt_repair(
    model: UniversalRepairDeltaNetRightBrain,
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: UniversalSlotAnchorBank,
    prompt_io: Sequence[Tuple[int, int, Any]],
    allowed_ops: Set[str],
    device: torch.device,
    max_repair_rounds: int = 3,
    use_prompt_filter: bool = True,
    num_candidates_per_round: int = 4,
    max_beats: int = 5,
    is_l3_mode: bool = False,
    c_l3_mounted: Optional[torch.Tensor] = None,
    repo_fn_ids: Sequence[str] = (),
    helper_sources: Sequence[str] = (),
    rb_beh_frozen: Optional[nn.Module] = None,
) -> RepairSynthesisResult:
    """Synthesize `def solve(x, y): ...` using strictly `prompt_io` feedback (`0` grading access!).

    Structural Anti-Cheat Enforcement:
      - Accepts ONLY `prompt_io` (`len == 4`). Does NOT accept `unseen_grade_io`, `grade_inputs`,
        `grade_outputs`, `gt_source`, or `GoalSynthesisTask`.
      - When `use_prompt_filter=False` and `max_repair_rounds=0` (`Arm_0_Blind_Top1_Decoupled`),
        executes **ZERO** sandbox calls even on `prompt_io`!
    """
    model.eval()
    left_brain.eval()
    if rb_beh_frozen is not None:
        rb_beh_frozen.eval()

    goal_io_feats = encode_goal_io_examples(prompt_io)
    g_tensor = to_device_safe(torch.tensor([goal_io_feats], dtype=torch.float32), device)
    c_u = safe_unit_sphere(c_l3_mounted) if (is_l3_mode and c_l3_mounted is not None) else None

    frozen_beh_emb: Optional[torch.Tensor] = None
    if is_l3_mode and rb_beh_frozen is not None:
        beh_seq = safe_callsite_beh_seq([(float(x), float(y), out) for x, y, out in prompt_io])
        beh_t = to_device_safe(torch.tensor([beh_seq], dtype=torch.float32), device)
        frozen_beh_emb = rb_beh_frozen(beh_t)  # (1, 256)

    goal_h, seed_frame = model.encode_goal(g_tensor, l3_bank=c_u, frozen_beh_emb=frozen_beh_emb)
    h0, st0, _ = model.prefill_round_context(goal_h, seed_frame, draft_frames=None, resid_frame=None)
    h_sem0 = model.extract_sem_state(h0, l3_bank=c_u)
    _, mode_logits0 = model.predict_k_frames_for_phase(h_sem0, is_repair=False)
    mode_scores0 = mode_logits0[0].float().cpu().tolist()
    ranked_modes0 = sorted(range(model.callosum.num_modes), key=lambda k: mode_scores0[k], reverse=True)

    # --- Arm 0: 100% Sandbox-Free Blind Top-1 ---
    if not use_prompt_filter and max_repair_rounds <= 0:
        top1_k = ranked_modes0[0]
        prog0, _, _, gflags0 = _rollout_single_trajectory(
            model=model,
            left_brain=left_brain,
            anchor_bank=anchor_bank,
            goal_h=goal_h,
            h_start=h0,
            st_start=st0,
            resid_step_bias=None,
            resid_frame_single=None,
            mode_k=top1_k,
            allowed_ops=allowed_ops,
            device=device,
            max_beats=max_beats,
            is_l3_mode=is_l3_mode,
            c_l3_mounted=c_u,
            repo_fn_ids=repo_fn_ids,
        )
        tr0 = RepairRoundTrace(
            round_idx=0,
            parent_draft=None,
            parent_residual_summary=None,
            candidates=(prog0,),
            candidate_prompt_passes=(-1,),
            selected_candidate=prog0,
            selected_prompt_passed=-1,
            selected_residual_summary="blind_top1 (0 prompt sandbox calls)",
        )
        return RepairSynthesisResult(
            final_source=prog0,
            final_prompt_passed=-1,
            passed_all_prompt=False,
            has_vacuous_branch=False,
            rounds_used=0,
            total_prompt_sandbox_evals=0,
            lb_guard_triggers=sum(1 for g in gflags0 if g),
            lb_total_beats=len(gflags0),
            stopped_early=False,
            round_traces=(tr0,),
        )

    # Prepare helper map for fast isolated `prompt_io` sandbox checks
    helper_map: Dict[str, str] = {}
    if is_l3_mode and helper_sources:
        for h_src in helper_sources:
            try:
                hm = ast.parse(h_src)
                if hm.body and isinstance(hm.body[0], ast.FunctionDef):
                    helper_map[hm.body[0].name] = h_src
            except SyntaxError:
                continue

    # Cache of evaluated candidates in this synthesis episode:
    # prog -> (obs, frames_t, resid_frame_1x4x256, l3_hop2_res, mode_score)
    eval_pool: Dict[str, Tuple[PromptResidualObservation, torch.Tensor, torch.Tensor, float, float]] = {}
    fn_id_to_idx = {fn_id: i for i, fn_id in enumerate(repo_fn_ids)}
    blocked_beat0_rows: Set[int] = set()
    expanded_parent_beat0_counts: Dict[int, int] = {}
    total_evals = 0
    guard_trigs = 0
    guard_total = 0
    round_traces: List[RepairRoundTrace] = []

    def _extract_beat0_l3_row(prog: str) -> Optional[int]:
        if not is_l3_mode or not fn_id_to_idx:
            return None
        for ln in prog.splitlines():
            s = ln.strip()
            if s.startswith("t0 = ") and "(" in s and s.endswith(")"):
                rhs = s[len("t0 = ") :]
                callee = rhs.split("(", 1)[0].strip()
                args_s = rhs.split("(", 1)[1][:-1].replace(" ", "")
                if callee in fn_id_to_idx and args_s in ("x,y", "y,x"):
                    return fn_id_to_idx[callee] * 2 + (0 if args_s == "x,y" else 1)
        return None

    def _eval_and_encode_resid(
        prog: str, frames_t: torch.Tensor, m_score: float
    ) -> Tuple[PromptResidualObservation, torch.Tensor, float]:
        nonlocal total_evals
        if prog in eval_pool:
            obs_c, _, rf_c, h2_c, _ = eval_pool[prog]
            return obs_c, rf_c, h2_c

        obs = evaluate_candidate_on_prompt_io(
            prog,
            prompt_io=prompt_io,
            helper_map=helper_map,
            allowed_globals=repo_fn_ids,
        )
        total_evals += 1
        res_t = to_device_safe(torch.tensor([obs.per_io_features], dtype=torch.float32), device)

        hop2_tx_e: Optional[torch.Tensor] = None
        hop2_ty_e: Optional[torch.Tensor] = None
        hop2_val_t: Optional[torch.Tensor] = None
        l3_hop2_res = 0.0
        if is_l3_mode and rb_beh_frozen is not None and c_u is not None:
            tx_t = to_device_safe(torch.tensor([obs.hop2_tx_beh_seq], dtype=torch.float32), device)
            ty_t = to_device_safe(torch.tensor([obs.hop2_ty_beh_seq], dtype=torch.float32), device)
            hop2_tx_e = rb_beh_frozen(tx_t)
            hop2_ty_e = rb_beh_frozen(ty_t)
            hop2_val_t = to_device_safe(
                torch.tensor([1.0 if obs.has_valid_hop2_t0 else 0.0], dtype=torch.float32), device
            )
            if obs.has_valid_hop2_t0:
                # Calibrated 48-way contrastive softmax confidence (uniform=1/48=0.021; true hop-2 match >> 0.25)
                prob_x = float(F.softmax((safe_unit_sphere(hop2_tx_e) @ c_u.T) / 0.08, dim=-1).max().item())
                prob_y = float(F.softmax((safe_unit_sphere(hop2_ty_e) @ c_u.T) / 0.08, dim=-1).max().item())
                l3_hop2_res = max(prob_x, prob_y)

        resid_f = model.residual_encoder(
            res_t,
            hop2_tx_emb=hop2_tx_e,
            hop2_ty_emb=hop2_ty_e,
            hop2_valid=hop2_val_t,
            l3_bank=c_u,
        )  # (1, 4, 256)
        eval_pool[prog] = (obs, frames_t, resid_f, l3_hop2_res, m_score)
        if is_l3_mode and not obs.passed_all_prompt:
            b0_row = _extract_beat0_l3_row(prog)
            if (
                b0_row is not None
                and obs.intermediate_align_bonus < 0.65
                and l3_hop2_res < 0.28
                and obs.prompt_passed_count < 3
            ):
                blocked_beat0_rows.add(b0_row)
        return obs, resid_f, l3_hop2_res

    def _best_in_pool() -> Tuple[str, PromptResidualObservation]:
        best_p = max(
            eval_pool.keys(),
            key=lambda p: compute_candidate_selection_key(
                eval_pool[p][0], mode_score=eval_pool[p][4], l3_hop2_resonance=eval_pool[p][3]
            ),
        )
        return best_p, eval_pool[best_p][0]

    # --- Round 0: K=4 Blind Callosum Rollout + Prompt-I/O Evaluation ---
    r0_cands: List[str] = []
    r0_passes: List[int] = []
    k_budget = max(1, min(int(num_candidates_per_round), model.callosum.num_modes))
    for rank_i, mode_k in enumerate(ranked_modes0[:k_budget]):
        prog, frames_t, unc_coord, gflags = _rollout_single_trajectory(
            model=model,
            left_brain=left_brain,
            anchor_bank=anchor_bank,
            goal_h=goal_h,
            h_start=h0,
            st_start=st0,
            resid_step_bias=None,
            resid_frame_single=None,
            mode_k=mode_k,
            allowed_ops=allowed_ops,
            device=device,
            max_beats=max_beats,
            is_l3_mode=is_l3_mode,
            c_l3_mounted=c_u,
            repo_fn_ids=repo_fn_ids,
        )
        if prog in eval_pool and rank_i > 0:
            # Minimum-margin uncertainty pivot if two Round-0 modes snapped to identical code
            prog, frames_t, _, gflags = _rollout_single_trajectory(
                model=model,
                left_brain=left_brain,
                anchor_bank=anchor_bank,
                goal_h=goal_h,
                h_start=h0,
                st_start=st0,
                resid_step_bias=None,
                resid_frame_single=None,
                mode_k=mode_k,
                allowed_ops=allowed_ops,
                device=device,
                max_beats=max_beats,
                is_l3_mode=is_l3_mode,
                c_l3_mounted=c_u,
                repo_fn_ids=repo_fn_ids,
                pivot_step=unc_coord[0],
                pivot_slot=unc_coord[1],
                pivot_rank=rank_i,
            )
        guard_trigs += sum(1 for g in gflags if g)
        guard_total += len(gflags)
        obs, _, _ = _eval_and_encode_resid(prog, frames_t, mode_scores0[mode_k])
        r0_cands.append(prog)
        r0_passes.append(obs.prompt_passed_count)

    best_prog, best_obs = _best_in_pool()
    round_traces.append(
        RepairRoundTrace(
            round_idx=0,
            parent_draft=None,
            parent_residual_summary=None,
            candidates=tuple(r0_cands),
            candidate_prompt_passes=tuple(r0_passes),
            selected_candidate=best_prog,
            selected_prompt_passed=best_obs.prompt_passed_count,
            selected_residual_summary=best_obs.summary_str,
        )
    )

    # Check clean parsimonious 4/4 early stop after Round 0
    if max_repair_rounds <= 0 or (best_obs.passed_all_prompt and not best_obs.has_vacuous_branch):
        return RepairSynthesisResult(
            final_source=best_prog,
            final_prompt_passed=best_obs.prompt_passed_count,
            passed_all_prompt=best_obs.passed_all_prompt,
            has_vacuous_branch=best_obs.has_vacuous_branch,
            rounds_used=0,
            total_prompt_sandbox_evals=total_evals,
            lb_guard_triggers=guard_trigs,
            lb_total_beats=guard_total,
            stopped_early=(best_obs.passed_all_prompt and not best_obs.has_vacuous_branch),
            round_traces=tuple(round_traces),
        )

    # --- Repair Rounds r = 1 .. max_repair_rounds ---
    rounds_executed = 0
    stopped_early = False

    for r_idx in range(1, max_repair_rounds + 1):
        rounds_executed = r_idx
        # Select up to 2 distinct parent drafts from the beam:
        #   Parent 0: highest overall prompt selection key
        #   Parent 1: highest intermediate / 2nd-hop resonance among remaining distinct drafts
        ranked_pool = sorted(
            eval_pool.keys(),
            key=lambda p: compute_candidate_selection_key(
                eval_pool[p][0], mode_score=eval_pool[p][4], l3_hop2_resonance=eval_pool[p][3]
            ),
            reverse=True,
        )
        parents: List[str] = [ranked_pool[0]]
        if len(ranked_pool) >= 2 and k_budget >= 2:
            rem_by_hop = sorted(
                ranked_pool[1:],
                key=lambda p: (
                    max(eval_pool[p][0].intermediate_align_bonus, eval_pool[p][3]),
                    compute_candidate_selection_key(eval_pool[p][0], eval_pool[p][4], eval_pool[p][3]),
                ),
                reverse=True,
            )
            parents.append(rem_by_hop[0])

        # Allocate strictly <= k_budget (4) candidate rollouts for this repair round
        per_parent_quota = [k_budget] if len(parents) == 1 else [k_budget - (k_budget // 2), k_budget // 2]

        r_cands: List[str] = []
        r_passes: List[int] = []
        primary_parent = parents[0]
        primary_parent_obs = eval_pool[primary_parent][0]

        for p_prog, quota in zip(parents, per_parent_quota):
            p_obs, p_frames, p_resid_f, p_h2_res, _ = eval_pool[p_prog]
            p_b0_row = _extract_beat0_l3_row(p_prog)
            p_b0_prev_expands = expanded_parent_beat0_counts.get(p_b0_row, 0) if p_b0_row is not None else 0

            h_rep, st_rep, r_bias = model.prefill_round_context(
                goal_h=goal_h,
                seed_frame=seed_frame,
                draft_frames=p_frames.unsqueeze(0),
                resid_frame=p_resid_f,
            )
            h_sem_rep = model.extract_sem_state(
                h_rep,
                l3_bank=c_u,
                resid_frame=p_resid_f,
                has_repair_mask=torch.ones((1,), device=device, dtype=torch.bool),
            )
            _, rep_mode_logits = model.predict_k_frames_for_phase(
                h_sem_rep, is_repair=True, resid_frame_flat=p_resid_f
            )
            rep_scores = rep_mode_logits[0].float().cpu().tolist()
            rep_modes = sorted(range(model.callosum.num_modes), key=lambda k: rep_scores[k], reverse=True)

            # Only hold Beat 0 fixed if t0 showed high 2nd-hop resonance AND hasn't already failed expansion!
            hop_good = (max(p_obs.intermediate_align_bonus, p_h2_res) >= 0.42) and (p_b0_prev_expands == 0)
            if p_b0_row is not None and p_b0_prev_expands >= 1:
                blocked_beat0_rows.add(p_b0_row)

            for q_i in range(quota):
                mk = rep_modes[q_i % len(rep_modes)]
                active_blocked = None if (hop_good and q_i == 0) else blocked_beat0_rows
                cand_prog, cand_frames, unc_coord, gflags = _rollout_single_trajectory(
                    model=model,
                    left_brain=left_brain,
                    anchor_bank=anchor_bank,
                    goal_h=goal_h,
                    h_start=h_rep,
                    st_start=st_rep,
                    resid_step_bias=r_bias,
                    resid_frame_single=p_resid_f,
                    mode_k=mk,
                    allowed_ops=allowed_ops,
                    device=device,
                    max_beats=max_beats,
                    is_l3_mode=is_l3_mode,
                    c_l3_mounted=c_u,
                    repo_fn_ids=repo_fn_ids,
                    blocked_l3_beat0_rows=active_blocked,
                )

                if cand_prog in eval_pool:
                    for piv_try in range(1, 9):
                        if is_l3_mode and (not hop_good or piv_try >= 4):
                            p_step, p_slot = 0, 2
                            use_blk = blocked_beat0_rows
                        elif is_l3_mode and hop_good:
                            p_step = 1
                            p_slot = 2 if (piv_try % 2 == 1) else (3 if piv_try == 2 else 0)
                            use_blk = None
                        else:
                            p_step = unc_coord[0] if piv_try <= 4 else (0 if unc_coord[0] > 0 else 1)
                            p_slot = unc_coord[1] if piv_try <= 4 else ((unc_coord[1] + piv_try) % 4)
                            use_blk = None
                        alt_prog, alt_frames, _, alt_gflags = _rollout_single_trajectory(
                            model=model,
                            left_brain=left_brain,
                            anchor_bank=anchor_bank,
                            goal_h=goal_h,
                            h_start=h_rep,
                            st_start=st_rep,
                            resid_step_bias=r_bias,
                            resid_frame_single=p_resid_f,
                            mode_k=mk,
                            allowed_ops=allowed_ops,
                            device=device,
                            max_beats=max_beats,
                            is_l3_mode=is_l3_mode,
                            c_l3_mounted=c_u,
                            repo_fn_ids=repo_fn_ids,
                            blocked_l3_beat0_rows=use_blk,
                            pivot_step=p_step,
                            pivot_slot=p_slot,
                            pivot_rank=piv_try + q_i,
                        )
                        if alt_prog not in eval_pool:
                            cand_prog, cand_frames, gflags = alt_prog, alt_frames, alt_gflags
                            break

                guard_trigs += sum(1 for g in gflags if g)
                guard_total += len(gflags)
                c_obs, _, _ = _eval_and_encode_resid(cand_prog, cand_frames, rep_scores[mk])
                r_cands.append(cand_prog)
                r_passes.append(c_obs.prompt_passed_count)

            if p_b0_row is not None:
                expanded_parent_beat0_counts[p_b0_row] = p_b0_prev_expands + 1

        best_prog, best_obs = _best_in_pool()
        round_traces.append(
            RepairRoundTrace(
                round_idx=r_idx,
                parent_draft=primary_parent,
                parent_residual_summary=primary_parent_obs.summary_str,
                candidates=tuple(r_cands),
                candidate_prompt_passes=tuple(r_passes),
                selected_candidate=best_prog,
                selected_prompt_passed=best_obs.prompt_passed_count,
                selected_residual_summary=best_obs.summary_str,
            )
        )

        if best_obs.passed_all_prompt and not best_obs.has_vacuous_branch:
            stopped_early = True
            break

    return RepairSynthesisResult(
        final_source=best_prog,
        final_prompt_passed=best_obs.prompt_passed_count,
        passed_all_prompt=best_obs.passed_all_prompt,
        has_vacuous_branch=best_obs.has_vacuous_branch,
        rounds_used=rounds_executed,
        total_prompt_sandbox_evals=total_evals,
        lb_guard_triggers=guard_trigs,
        lb_total_beats=guard_total,
        stopped_early=stopped_early,
        round_traces=tuple(round_traces),
    )
