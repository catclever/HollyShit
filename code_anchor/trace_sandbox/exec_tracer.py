"""Safe Restricted Pure-Computation Sandbox, `sys.settrace` State Extractor & Suite-G2 Generator.

Provides:
- Restricted pure-computation Python sandbox with hard `sys.settrace` step-limit cap,
  whitelisted side-effect-free builtins, AST security validator (zero I/O, zero imports,
  zero dunder escapes).
- Per-beat execution state summary extractor (`Sigma_t -> Sigma_{t+1}`), encoded into
  a fixed `ExecutionStateDeltaSpec.state_summary_dim = 256` vector (coarse type tags,
  sign/magnitude buckets, parity, truthiness, pairwise variable comparisons, delta-changed
  flags, and scaled continuous values).
- Execution Pass@1 I/O equivalence grader.
- Zero-template-overlap (`#076`) Minimal Execution-Divergence Pair generator (`Suite-G2`)
  with automated lexical token-bag overlap audit (`>= 0.85`, blocking `#080` BoW shortcuts).
"""

from __future__ import annotations

import ast
import io
import math
import random
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from code_anchor.l0_ast.python_ast_compiler import (
    CompiledFunction,
    compile_function_ast,
)
from code_anchor.protocol import ExecutionStateDeltaSpec

# ---------------------------------------------------------------------------
# 1. Restricted Pure-Computation Sandbox
# ---------------------------------------------------------------------------


class SandboxSecurityError(RuntimeError):
    """Raised when code attempts forbidden operations (I/O, imports, dunder access)."""


class SandboxStepLimitError(RuntimeError):
    """Raised when sandboxed execution exceeds the hard `sys.settrace` step cap."""


SAFE_BUILTINS_DICT: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "ord": ord,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "TypeError": TypeError,
}

_FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
)

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "print",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "memoryview",
        "__builtins__",
        "__loader__",
        "__spec__",
    }
)


def validate_safe_pure_ast(source_code: str) -> ast.Module:
    """Parse and validate that `source_code` contains only safe pure-computation AST nodes."""
    tree = ast.parse(source_code)
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST_NODES):
            raise SandboxSecurityError(f"Forbidden AST node: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxSecurityError(f"Forbidden dunder attribute access: {node.attr!r}")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SandboxSecurityError(f"Forbidden identifier: {node.id!r}")
    return tree


def _safe_copy_locals(frame_locals: Dict[str, Any]) -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    for k, v in frame_locals.items():
        if k.startswith("__"):
            continue
        if isinstance(v, (int, float, bool, str, type(None))):
            snap[k] = v
        elif isinstance(v, (list, tuple)):
            snap[k] = list(v[:16])
        elif isinstance(v, dict):
            snap[k] = dict(list(v.items())[:16])
        else:
            snap[k] = repr(v)[:32]
    return snap


# ---------------------------------------------------------------------------
# 2. Execution State Summary Encoder (`Sigma_t -> R^256`)
# ---------------------------------------------------------------------------

STATE_SUMMARY_DIM: int = ExecutionStateDeltaSpec().state_summary_dim  # 256
MAX_TRACKED_VARS: int = 8


def encode_state_summary(
    state_dict: Dict[str, Any],
    var_order: Sequence[str],
    prev_state: Optional[Dict[str, Any]] = None,
    dim: int = STATE_SUMMARY_DIM,
) -> List[float]:
    """Encode variable memory snapshot `Sigma_t` into a deterministic fixed-dim float vector.

    Layout (padded to `dim=256` matching `ExecutionStateDeltaSpec`):
      - [0..95]   Per-variable block for up to 8 tracked variables (12 dims each):
                  [defined, is_num, is_bool, is_seq, is_none,
                   v<-5, -5<=v<0, v==0, 0<v<=5, v>5,
                   is_even_int, is_truthy]
      - [96..103] Per-variable scaled numeric value `tanh(v / 10.0)` (8 dims)
      - [104..111] Per-variable changed-from-prev flag (8 dims)
      - [112..141] Pairwise comparisons for top 6 vars (15 pairs x 2: `v_i > v_j`, `v_i == v_j`)
      - [142..156] Pairwise scaled diffs `tanh((v_i - v_j) / 10.0)` for top 6 vars (15 dims)
      - [157..186] Pairwise `<` flags `v_i < v_j` (15 dims) + `v_i >= 0` & `v_i <= 0` for 8 vars (16 dims -> capped cleanly)
    """
    vec = [0.0] * dim
    tracked = list(var_order[:MAX_TRACKED_VARS])
    num_vals: List[Optional[float]] = [None] * MAX_TRACKED_VARS

    for i, name in enumerate(tracked):
        base = i * 12
        if name not in state_dict:
            continue
        val = state_dict[name]
        vec[base + 0] = 1.0  # defined
        if isinstance(val, bool):
            vec[base + 2] = 1.0
            nv = 1.0 if val else 0.0
            num_vals[i] = nv
        elif isinstance(val, (int, float)):
            vec[base + 1] = 1.0
            nv = float(val)
            num_vals[i] = nv
        elif isinstance(val, (list, tuple, str, dict, set)):
            vec[base + 3] = 1.0
            nv = float(len(val))
            num_vals[i] = nv
        elif val is None:
            vec[base + 4] = 1.0
            nv = None
        else:
            nv = None

        if nv is not None and math.isfinite(nv):
            if nv < -5.0:
                vec[base + 5] = 1.0
            elif nv < 0.0:
                vec[base + 6] = 1.0
            elif nv == 0.0:
                vec[base + 7] = 1.0
            elif nv <= 5.0:
                vec[base + 8] = 1.0
            else:
                vec[base + 9] = 1.0
            if isinstance(val, int) and not isinstance(val, bool):
                vec[base + 10] = 1.0 if (val % 2 == 0) else 0.0
            vec[96 + i] = math.tanh(nv / 10.0)

        try:
            vec[base + 11] = 1.0 if bool(val) else 0.0
        except Exception:
            vec[base + 11] = 0.0

        if prev_state is not None:
            changed = (name not in prev_state) or (prev_state[name] != val)
            vec[104 + i] = 1.0 if changed else 0.0

    # Pairwise comparisons across top 6 tracked vars (15 pairs)
    pair_idx = 0
    for i in range(6):
        for j in range(i + 1, 6):
            vi = num_vals[i]
            vj = num_vals[j]
            if vi is not None and vj is not None and math.isfinite(vi) and math.isfinite(vj):
                if vi > vj:
                    vec[112 + pair_idx * 2] = 1.0
                if abs(vi - vj) < 1e-9:
                    vec[112 + pair_idx * 2 + 1] = 1.0
                vec[142 + pair_idx] = math.tanh((vi - vj) / 10.0)
                if vi < vj:
                    vec[157 + pair_idx] = 1.0
            pair_idx += 1

    # Explicit sign boundary flags (>=0, <=0, >0, <0) for all 8 tracked vars (32 dims: 172..203)
    for i in range(MAX_TRACKED_VARS):
        vi = num_vals[i]
        if vi is not None and math.isfinite(vi):
            b = 172 + i * 4
            vec[b + 0] = 1.0 if vi >= 0.0 else 0.0
            vec[b + 1] = 1.0 if vi <= 0.0 else 0.0
            vec[b + 2] = 1.0 if vi > 0.0 else 0.0
            vec[b + 3] = 1.0 if vi < 0.0 else 0.0

    return vec


@dataclass(frozen=True)
class TraceStep:
    """Single executed statement beat with pre/post memory snapshots `Sigma_t -> Sigma_{t+1}`."""

    step_idx: int
    lineno: int
    pre_state: Dict[str, Any]
    post_state: Dict[str, Any]
    pre_vec: Tuple[float, ...]
    post_vec: Tuple[float, ...]


@dataclass(frozen=True)
class ExecutionTrace:
    """Full traced execution result from the restricted sandbox."""

    ok: bool
    return_value: Any
    steps: Tuple[TraceStep, ...]
    tracked_vars: Tuple[str, ...]
    error: Optional[str] = None


def execute_pure_function(
    source_code: str,
    func_name: str,
    args: Sequence[Any] = (),
    max_steps: int = 500,
) -> Tuple[bool, Any, Optional[str]]:
    """Safely execute a pure Python function in the restricted sandbox under a hard step cap."""
    try:
        tree = validate_safe_pure_ast(source_code)
    except Exception as exc:
        return False, None, f"SecurityError: {exc}"

    ns: Dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS_DICT)}
    try:
        code_obj = compile(tree, filename="<sandbox>", mode="exec")
        exec(code_obj, ns, ns)
    except Exception as exc:
        return False, None, f"CompileExecError: {exc}"

    fn = ns.get(func_name)
    if not callable(fn):
        return False, None, f"FunctionNotFound: {func_name}"

    step_count = 0

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        nonlocal step_count
        if event == "line":
            step_count += 1
            if step_count > max_steps:
                raise SandboxStepLimitError(f"Exceeded max_steps={max_steps}")
        return _tracer

    prev_trace = sys.gettrace()
    sys.settrace(_tracer)
    try:
        res = fn(*args)
        return True, res, None
    except SandboxStepLimitError as exc:
        return False, None, f"StepLimit: {exc}"
    except Exception as exc:
        return False, None, f"RuntimeError: {type(exc).__name__}: {exc}"
    finally:
        sys.settrace(prev_trace)


def trace_function_execution(
    source_code: str,
    func_name: str,
    args: Sequence[Any] = (),
    max_steps: int = 500,
    tracked_var_order: Optional[Sequence[str]] = None,
) -> ExecutionTrace:
    """Execute `func_name(*args)` with `sys.settrace`, returning per-line `Sigma_t -> Sigma_{t+1}`."""
    try:
        tree = validate_safe_pure_ast(source_code)
    except Exception as exc:
        return ExecutionTrace(ok=False, return_value=None, steps=(), tracked_vars=(), error=str(exc))

    ns: Dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS_DICT)}
    try:
        code_obj = compile(tree, filename="<sandbox>", mode="exec")
        exec(code_obj, ns, ns)
    except Exception as exc:
        return ExecutionTrace(ok=False, return_value=None, steps=(), tracked_vars=(), error=str(exc))

    fn = ns.get(func_name)
    if not callable(fn):
        return ExecutionTrace(
            ok=False, return_value=None, steps=(), tracked_vars=(), error=f"Missing {func_name}"
        )

    target_code = fn.__code__
    raw_events: List[Tuple[int, Dict[str, Any]]] = []
    final_locals: Dict[str, Any] = {}
    step_count = 0

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        nonlocal step_count, final_locals
        if frame.f_code is target_code:
            if event == "line":
                step_count += 1
                if step_count > max_steps:
                    raise SandboxStepLimitError(f"Exceeded max_steps={max_steps}")
                raw_events.append((frame.f_lineno, _safe_copy_locals(frame.f_locals)))
            elif event == "return":
                final_locals = _safe_copy_locals(frame.f_locals)
        else:
            if event == "line":
                step_count += 1
                if step_count > max_steps:
                    raise SandboxStepLimitError(f"Exceeded max_steps={max_steps}")
        return _tracer

    prev_trace = sys.gettrace()
    sys.settrace(_tracer)
    try:
        ret_val = fn(*args)
    except Exception as exc:
        return ExecutionTrace(
            ok=False,
            return_value=None,
            steps=(),
            tracked_vars=(),
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        sys.settrace(prev_trace)

    # Determine canonical variable order
    if tracked_var_order is not None:
        var_order = list(tracked_var_order)
    else:
        seen: List[str] = []
        for _, loc in raw_events:
            for k in loc:
                if k not in seen:
                    seen.append(k)
        for k in final_locals:
            if k not in seen:
                seen.append(k)
        var_order = seen

    trace_steps: List[TraceStep] = []
    for idx, (lineno, pre_snap) in enumerate(raw_events):
        post_snap = raw_events[idx + 1][1] if (idx + 1 < len(raw_events)) else final_locals
        pre_vec = tuple(encode_state_summary(pre_snap, var_order))
        post_vec = tuple(encode_state_summary(post_snap, var_order, prev_state=pre_snap))
        trace_steps.append(
            TraceStep(
                step_idx=idx,
                lineno=lineno,
                pre_state=pre_snap,
                post_state=post_snap,
                pre_vec=pre_vec,
                post_vec=post_vec,
            )
        )

    return ExecutionTrace(
        ok=True,
        return_value=ret_val,
        steps=tuple(trace_steps),
        tracked_vars=tuple(var_order),
        error=None,
    )


def _values_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return False
        return abs(float(a) - float(b)) <= float_tol
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y, float_tol) for x, y in zip(a, b))
    return a == b


def check_execution_pass_at_1(
    pred_source: str,
    gt_source: str,
    func_name: str,
    test_inputs: Sequence[Tuple[Any, ...]] = ((),),
    max_steps: int = 500,
) -> Dict[str, Any]:
    """Run predicted and ground-truth Python functions in the sandbox and grade Execution Pass@1."""
    n_total = len(test_inputs)
    n_passed = 0
    errors: List[str] = []
    for args in test_inputs:
        ok_gt, val_gt, err_gt = execute_pure_function(gt_source, func_name, args=args, max_steps=max_steps)
        if not ok_gt:
            errors.append(f"GT failed: {err_gt}")
            continue
        ok_pr, val_pr, err_pr = execute_pure_function(pred_source, func_name, args=args, max_steps=max_steps)
        if not ok_pr:
            errors.append(f"Pred failed: {err_pr}")
            continue
        if _values_equal(val_pr, val_gt):
            n_passed += 1
        else:
            errors.append(f"Mismatch on {args}: pred={val_pr!r} != gt={val_gt!r}")
    return {
        "pass_at_1": (n_total > 0 and n_passed == n_total),
        "passed_cases": n_passed,
        "total_cases": n_total,
        "errors": tuple(errors[:3]),
    }


# ---------------------------------------------------------------------------
# 3. Suite-G2: Zero-Template-Overlap Minimal Execution-Divergence Pairs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gate2ProgramSample:
    """Single program instance for Gate 2 with exact sandbox-traced `Sigma_t -> Sigma_{t+1}`."""

    template_id: str
    pair_id: str
    polarity: int  # 1 = True branch taken, 0 = False branch taken
    prefix_lines: Tuple[str, ...]
    if_line: str
    true_branch_line: str
    false_branch_line: str
    taken_branch_line: str
    return_line: str
    full_exec_source: str
    gt_return_value: Any
    tracked_vars: Tuple[str, ...]
    prefix_post_states: Tuple[Tuple[float, ...], ...]  # aligned with prefix_lines (len = len(prefix_lines))
    ast_template_hash: str
    lexical_tokens: Tuple[str, ...]


def _tokenize_bag(lines: Sequence[str]) -> Counter:
    src = "\n".join(lines)
    bag: Counter = Counter()
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type not in (
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
            tokenize.COMMENT,
            tokenize.ENCODING,
        ):
            bag[t.string] += 1
    return bag


def compute_lexical_bag_overlap(lines_a: Sequence[str], lines_b: Sequence[str]) -> float:
    """Multiset Jaccard overlap `sum(min(cA, cB)) / sum(max(cA, cB))` for `#080` audit."""
    ca = _tokenize_bag(lines_a)
    cb = _tokenize_bag(lines_b)
    keys = set(ca.keys()) | set(cb.keys())
    if not keys:
        return 1.0
    inter = sum(min(ca[k], cb[k]) for k in keys)
    union = sum(max(ca[k], cb[k]) for k in keys)
    return float(inter) / float(max(union, 1))


def _build_gate2_sample(
    template_id: str,
    pair_id: str,
    prefix_lines: Sequence[str],
    if_line: str,
    true_branch_line: str,
    false_branch_line: str,
    return_line: str,
) -> Optional[Gate2ProgramSample]:
    """Compile and trace a Gate 2 program in the sandbox to extract ground-truth branch & states."""
    # Build executable Python function with explicit branch
    body_lines = ["def run_prog():"]
    for ln in prefix_lines:
        body_lines.append(f"    {ln}")
    body_lines.append(f"    {if_line}")
    body_lines.append(f"        {true_branch_line}")
    body_lines.append("    else:")
    body_lines.append(f"        {false_branch_line}")
    body_lines.append(f"    {return_line}")
    full_src = "\n".join(body_lines)

    # Also build a straight-line prefix function to deterministically trace every prefix line's post-state
    pref_fn = ["def trace_prefix():"] + [f"    {ln}" for ln in prefix_lines] + ["    return 0"]
    pref_src = "\n".join(pref_fn)

    # Collect variable order from prefix + res
    var_order: List[str] = []
    for ln in list(prefix_lines) + [true_branch_line, false_branch_line]:
        m_ast = ast.parse(ln)
        for n in ast.walk(m_ast):
            if isinstance(n, ast.Name) and n.id not in var_order and n.id not in SAFE_BUILTINS_DICT:
                var_order.append(n.id)

    tr_pref = trace_function_execution(pref_src, "trace_prefix", args=(), tracked_var_order=var_order)
    if not tr_pref.ok or len(tr_pref.steps) < len(prefix_lines):
        return None
    prefix_post_states = tuple(tr_pref.steps[i].post_vec for i in range(len(prefix_lines)))

    # Execute full program to determine which branch actually executed & GT return value
    tr_full = trace_function_execution(full_src, "run_prog", args=(), tracked_var_order=var_order)
    if not tr_full.ok:
        return None

    true_lineno = 1 + len(prefix_lines) + 2  # def=1, prefix=len, if=+1, true_branch=+2
    executed_linenos = {st.lineno for st in tr_full.steps}
    took_true = true_lineno in executed_linenos
    taken_line = true_branch_line if took_true else false_branch_line
    polarity = 1 if took_true else 0

    # Structural template hash over prefix + if + branch shapes (ignoring concrete constants)
    cf = compile_function_ast(ast.parse(full_src).body[0], source_file=template_id)
    if cf is None:
        return None

    visible_input = list(prefix_lines) + [if_line, true_branch_line, false_branch_line]
    lex_toks = tuple(_tokenize_bag(visible_input).elements())

    return Gate2ProgramSample(
        template_id=template_id,
        pair_id=pair_id,
        polarity=polarity,
        prefix_lines=tuple(prefix_lines),
        if_line=if_line,
        true_branch_line=true_branch_line,
        false_branch_line=false_branch_line,
        taken_branch_line=taken_line,
        return_line=return_line,
        full_exec_source=full_src,
        gt_return_value=tr_full.return_value,
        tracked_vars=tuple(var_order),
        prefix_post_states=prefix_post_states,
        ast_template_hash=cf.ast_template_hash,
        lexical_tokens=lex_toks,
    )


def _instantiate_template(
    tid: str, a_val: int, b_val: int, swap_inputs: bool = False
) -> Tuple[List[str], str, str, str, str]:
    """Return `(prefix_lines, if_line, true_branch, false_branch, return_line)`.

    Train (`TR01..TR12`) and Val (`VA01..VA08`) templates have strictly disjoint AST topologies.
    When `swap_inputs=True`, `(a_val, b_val)` are swapped so the two programs in a pair have
    100% identical unordered lexical token bags!
    """
    x, y = (b_val, a_val) if swap_inputs else (a_val, b_val)

    # ---------------- TRAIN TEMPLATES (12 distinct AST topologies) ----------------
    if tid == "TR01":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = c + 1"], "if d > 0:", "res = a + c", "res = b - c", "return res")
    if tid == "TR02":
        return ([f"a = {x}", f"b = {y}", "c = a + b", "d = b - a", "e = d - 2"], "if e >= 0:", "res = c + d", "res = c - d", "return res")
    if tid == "TR03":
        return ([f"a = {x}", f"b = {y}", "c = a * 2", "d = c - b"], "if d > 0:", "res = d + a", "res = b - d", "return res")
    if tid == "TR04":
        return ([f"a = {x}", f"b = {y}", "c = a + 1", "d = b * 2", "e = c - d"], "if e < 0:", "res = d - c", "res = c + d", "return res")
    if tid == "TR05":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = c - 1"], "if d < 0:", "res = b + a", "res = a - b", "return res")
    if tid == "TR06":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "d = c + a", "e = a - 5"], "if e >= 0:", "res = d + e", "res = b - e", "return res")
    if tid == "TR07":
        return ([f"a = {x}", f"b = {y}", "c = b // 2", "d = a - c"], "if d > 0:", "res = a - c", "res = c + b", "return res")
    if tid == "TR08":
        return ([f"a = {x}", f"b = {y}", "c = a % 2", "d = b - a"], "if c == 0:", "res = a + d", "res = b - d", "return res")
    if tid == "TR09":
        return ([f"a = {x}", f"b = {y}", "c = a - b", "d = b - a"], "if c > d:", "res = a + 3", "res = b + 3", "return res")
    if tid == "TR10":
        return ([f"a = {x}", f"b = {y}", "c = a + 3", "d = b + 1"], "if c <= d:", "res = d - a", "res = c - b", "return res")
    if tid == "TR11":
        return ([f"a = {x}", f"b = {y}", "a += 2", "c = a - b"], "if c >= 0:", "res = a + c", "res = b - c", "return res")
    if tid == "TR12":
        return ([f"a = {x}", f"b = {y}", "b -= 1", "c = b - a"], "if c < 0:", "res = a - b", "res = b + a", "return res")

    # ---------------- VAL TEMPLATES (Suite-G2: 8 strictly unseen AST topologies) ----------------
    if tid == "VA01":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "c -= 1", "d = c + 2"], "if d > 0:", "res = a + d", "res = b - d", "return res")
    if tid == "VA02":
        return ([f"a = {x}", f"b = {y}", "z = 2", "c = a - b", "d = c * z", "e = d + 1"], "if e >= 0:", "res = a + e", "res = b - e", "return res")
    if tid == "VA03":
        return ([f"a = {x}", f"b = {y}", "c = a + 2", "d = b * 2", "e = d - c"], "if e > 0:", "res = d - a", "res = c - b", "return res")
    if tid == "VA04":
        return ([f"a = {x}", f"b = {y}", "c = a + 1", "d = c % 2"], "if d == 0:", "res = a + b", "res = b - a", "return res")
    if tid == "VA05":
        return ([f"a = {x}", f"b = {y}", "c = a + b", "d = c // 2", "e = a - d"], "if e >= 0:", "res = a - d", "res = b + d", "return res")
    if tid == "VA06":
        return ([f"a = {x}", f"b = {y}", "c = a * 2", "d = b + 3"], "if c < d:", "res = d - c", "res = c - d", "return res")
    if tid == "VA07":
        return ([f"a = {x}", f"b = {y}", "c = a", "c += 3", "d = b - c"], "if d <= 0:", "res = c - b", "res = b + c", "return res")
    if tid == "VA08":
        return ([f"a = {x}", f"b = {y}", "c = b - a", "d = a + 1", "e = c - d", "f = e + 4"], "if f > 0:", "res = f + b", "res = a - f", "return res")

    raise ValueError(f"Unknown template_id: {tid}")


TRAIN_G2_TEMPLATES: Tuple[str, ...] = tuple(f"TR{i:02d}" for i in range(1, 13))
VAL_G2_TEMPLATES: Tuple[str, ...] = tuple(f"VA{i:02d}" for i in range(1, 9))


def build_gate2_divergence_dataset(
    train_pairs_per_template: int = 36,
    val_pairs_per_template: int = 20,
    min_lexical_overlap: float = 0.85,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build Train and strictly template-disjoint Val (`Suite-G2`) Minimal Execution-Divergence Pairs.

    Audits BOTH:
      1. `#076`: Zero AST template hash overlap between Train and Val.
      2. `#080`: Every pair `(P+, P-)` has lexical token-bag overlap `>= min_lexical_overlap` (0.85).
    """
    rng = random.Random(seed)

    def _generate_for_templates(
        tids: Sequence[str], target_pairs: int
    ) -> Tuple[List[Tuple[Gate2ProgramSample, Gate2ProgramSample]], List[float]]:
        pairs: List[Tuple[Gate2ProgramSample, Gate2ProgramSample]] = []
        overlaps: List[float] = []
        for tid in tids:
            seen_keys: Set[Tuple[int, int]] = set()
            collected = 0
            attempts = 0
            while collected < target_pairs and attempts < target_pairs * 40:
                attempts += 1
                a_v = rng.randint(0, 10)
                b_v = rng.randint(0, 10)
                if a_v == b_v:
                    continue
                canon_key = (min(a_v, b_v), max(a_v, b_v))
                if canon_key in seen_keys:
                    continue

                # Construct minimal pair via exact operand swap (100% token-bag overlap!)
                p1_args = _instantiate_template(tid, a_v, b_v, swap_inputs=False)
                p2_args = _instantiate_template(tid, a_v, b_v, swap_inputs=True)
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
                # Order as (pos_sample, neg_sample)
                pos_s, neg_s = (s1, s2) if s1.polarity == 1 else (s2, s1)
                pairs.append((pos_s, neg_s))
                overlaps.append(ov)
                collected += 1
        return pairs, overlaps

    train_pairs, train_ovs = _generate_for_templates(TRAIN_G2_TEMPLATES, train_pairs_per_template)
    val_pairs, val_ovs = _generate_for_templates(VAL_G2_TEMPLATES, val_pairs_per_template)

    train_hashes = {p[0].ast_template_hash for p in train_pairs} | {p[1].ast_template_hash for p in train_pairs}
    val_hashes = {p[0].ast_template_hash for p in val_pairs} | {p[1].ast_template_hash for p in val_pairs}
    template_overlap = train_hashes & val_hashes
    assert len(template_overlap) == 0, f"#076 Gate-2 template overlap detected: {template_overlap}"

    min_val_ov = min(val_ovs) if val_ovs else 0.0
    mean_val_ov = sum(val_ovs) / max(len(val_ovs), 1)
    assert min_val_ov >= min_lexical_overlap, f"#080 lexical overlap too low: {min_val_ov}"

    return {
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "train_template_hashes": train_hashes,
        "val_template_hashes": val_hashes,
        "template_overlap_count": len(template_overlap),
        "val_min_lexical_overlap": min_val_ov,
        "val_mean_lexical_overlap": mean_val_ov,
        "train_min_lexical_overlap": min(train_ovs) if train_ovs else 0.0,
    }
