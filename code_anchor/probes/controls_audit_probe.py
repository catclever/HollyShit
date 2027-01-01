"""Anti-Cheat Controls Audit Probe (`#147`): Enumerative Search, Keyword Rules & Blind Independent 20.

Executes 3 brutally honest anti-cheat controls (`seed=42`, `0 CU`, `HF_HUB_OFFLINE=1`) against
the exact Step-3 Dual-Modality (`NL + IO + Repair`) neural pipeline (`#145`):

  1. **Control 1 (`B_EnumSearch`) — Budget-Matched Enumerative Program Search**:
     - Zero-learning enumerator over the public L1 rich-type DSL (plus mounted 5-shot `fn_01..fn_24`
       calls for `anon_l3_composition`), inferring `(arg_types, ret_type)` strictly from visible
       `prompt_io` values (ZERO access to `gt_source`, `nl_spec`, or `grade_inputs`).
     - Variant A: `B_EnumSearch_TypedCanonical` (Occam shortest-program-first order).
     - Variant B: `B_EnumSearch_RandomLegal` (uniform random sample without shortest-first bias).
     - Emits exact `Unseen 8/8 Exec Pass@1` at prompt-eval budgets `B in [4, 8, 12, 16, 32, 64, 128]`
       (and `[12, 16, 64, 128]` for RandomLegal) and finds crossover budget `B*` vs `Arm_D`.

  2. **Control 2 (`B_KeywordRule`) — Zero-Parameter Hand-Written Keyword-Rule Baseline**:
     - Transparent, deterministic bilingual (`ZH` & `EN`) keyword-to-DSL dictionary parser (`#080`).
     - Variant A: `B_KeywordRule_Blind` (`0` prompt evals, comparable to `Arm_C`).
     - Variant B: `B_KeywordRule_PromptFilter` (up to `4` rule-matched variants filtered on `prompt_io`,
       `<= 4` prompt evals).

  3. **Control 3 (`Independent-Blind-20`) — Strictly Zero-Shot Eval on `IND_01..IND_20`**:
     - Loads `code_anchor/probes/independent_step3_tasks.json` (`20` blind independent tasks across
       `ambig_numeric_branch` x 7, `multi_edit_string` x 7, `list_loop_and_dict` x 6).
     - Audits both L0 `ast_template_hash` overlap, generic Python AST-skeleton overlap, and I/O
       overlap against Step-3 Train.
     - Trains the EXACT Step-3 model (`BilingualIntentFrameEncoder` + `DualModalityUniversalRightBrain`
       + `NonARSimplexCodeLeftBrain`) with `seed=42` (NO retraining on `IND_*`!), verifies parity
       with `#145` on the 64 author tasks, and compares ALL arms side-by-side on:
         * `Bench-Step3-DualModality` (`64` author tasks)
         * `Bench-Step3-L1Only-48` (`48` author L1-only tasks matching `IND_*`'s 3 families)
         * `Independent-Blind-20` (`20` blind independent tasks)

Outputs:
  - `code_anchor/probes/results/controls_audit_147/controls_audit_report.json`
  - `code_anchor/probes/results/controls_audit_147/controls_audit_report.md`
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from code_anchor.cartridges.repo_cartridge_scanner import (
    RICH_IO_FEAT_DIM,
    ScannedFunctionEntry,
    _canonical_value_repr,
    encode_rich_callsite_io_beat,
)
from code_anchor.l0_ast.rich_type_compiler import (
    CANONICAL_INT_VALUES,
    RICH_SYNTAX_TOKEN_VOCAB,
    RichUniversalSlotAnchorBank,
    assemble_rich_function_source,
    compile_rich_function_ast,
    tokenize_rich_statement_surface,
    verify_rich_complete_function,
)
from code_anchor.probes.exec_repair_loop import RESID_PER_IO_DIM, safe_unit_sphere
from code_anchor.probes.nl_io_universal_bridge import (
    MAX_PROMPT_SHOTS,
    NUM_INTENT_BEATS,
    BilingualIntentFrameEncoder,
    DualModalityUniversalRightBrain,
    DualModalityUniversalSynthesizer,
    build_canonical_2beat_intent_targets,
    compute_dual_modality_wta_loss,
    encode_dual_program_to_4slot_frames,
    synthesize_dual_modality,
    train_bilingual_intent_encoder,
)
from code_anchor.probes.step0_code_anchor_probe import set_global_seed
from code_anchor.probes.step2b_rich_repo_probe import (
    _train_rich_nonar_left_brain,
    build_and_run_subcheck_2b2_repo_scanner,
    evaluate_rich_candidate_on_prompt_io,
)
from code_anchor.probes.step3_dual_modality_probe import (
    STEP3_FAMILIES,
    DualModalitySynthesisTask,
    _build_factorized_grammar_nl_records,
    _perturb_dual_train_drafts,
    _trace_dual_task_exec_states,
    build_bench_step3_dual_modality,
)
from code_anchor.probes.universal_brain_harness import (
    NonARSimplexCodeLeftBrain,
    bootstrap_delta_ci,
    bootstrap_mean_ci,
    select_device,
    to_device_safe,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, UniversalAnchorSpec
from code_anchor.trace_sandbox.exec_tracer import execute_pure_function

# ---------------------------------------------------------------------------
# 1. Constants & Strict Value Equality (Handles `None` + `bool` vs `int`)
# ---------------------------------------------------------------------------

ENUM_BUDGETS_CANONICAL: Tuple[int, ...] = (4, 8, 12, 16, 32, 64, 128)
ENUM_BUDGETS_RANDOM: Tuple[int, ...] = (12, 16, 64, 128)
L1_ONLY_FAMILIES: Tuple[str, ...] = (
    "ambig_numeric_branch",
    "multi_edit_string",
    "list_loop_and_dict",
)
INDEPENDENT_TASKS_PATH: str = "code_anchor/probes/independent_step3_tasks.json"
STEP3_REF_REPORT_PATH: str = "code_anchor/probes/results/step3_dual_modality_145/step3_report.json"


def strict_values_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    """Strict structural equality handling `None`, `bool` vs `int`, containers, and floats."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return (type(a) is type(b)) and (a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        af, bf = float(a), float(b)
        if not (math.isfinite(af) and math.isfinite(bf)):
            return False
        return abs(af - bf) <= float_tol
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(strict_values_equal(x, y, float_tol) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(strict_values_equal(x, y, float_tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_values_equal(a[k], b[k], float_tol) for k in a)
    return False


def grade_strict_on_unseen(
    pred_source: str,
    gt_source: str,
    grade_inputs: Sequence[Tuple[Any, Any]],
    helper_sources: Sequence[str] = (),
    max_steps: int = 420,
) -> Dict[str, Any]:
    """Grade `pred_source` against `gt_source` on unseen `grade_inputs` (handles `None` cleanly)."""
    prefix = ("\n\n".join(helper_sources) + "\n\n") if helper_sources else ""
    gt_full = prefix + gt_source
    pred_full = prefix + pred_source
    passed = 0
    first_err: Optional[str] = None
    for x_g, y_g in grade_inputs:
        ok_gt, val_gt, err_gt = execute_pure_function(
            gt_full, "solve", args=copy.deepcopy((x_g, y_g)), max_steps=max_steps
        )
        if not ok_gt:
            first_err = first_err or f"GT_ERR({x_g!r},{y_g!r}): {err_gt}"
            continue
        ok_pr, val_pr, err_pr = execute_pure_function(
            pred_full, "solve", args=copy.deepcopy((x_g, y_g)), max_steps=max_steps
        )
        if ok_pr and strict_values_equal(val_pr, val_gt):
            passed += 1
        elif first_err is None:
            if not ok_pr:
                first_err = f"in=({x_g!r}, {y_g!r}) -> RuntimeError: {err_pr}"
            else:
                first_err = f"in=({x_g!r}, {y_g!r}) -> pred={val_pr!r} != gt={val_gt!r}"
    total = len(grade_inputs)
    return {
        "passed_cases": passed,
        "total_cases": total,
        "passed_all": passed == total and total > 0,
        "first_error": first_err,
    }


def _eval_candidate_on_prompt_strict(
    source: str,
    prompt_io: Sequence[Tuple[Any, Any, Any]],
    helper_sources: Sequence[str] = (),
    max_steps: int = 360,
) -> Tuple[int, bool]:
    """Execute `source` strictly on `prompt_io` returning `(passed_count, all_passed)`."""
    prefix = ("\n\n".join(helper_sources) + "\n\n") if helper_sources else ""
    full_src = prefix + source
    passed = 0
    for x_i, y_i, expected in prompt_io:
        ok, val, _ = execute_pure_function(
            full_src, "solve", args=copy.deepcopy((x_i, y_i)), max_steps=max_steps
        )
        if ok and strict_values_equal(val, expected):
            passed += 1
    return passed, (passed == len(prompt_io) and len(prompt_io) > 0)


# ---------------------------------------------------------------------------
# 2. Unified Eval Task Dataclass + Independent-Blind-20 Loader & Overlap Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditTask:
    """Unified evaluation task used for both `Bench-Step3-DualModality` and `Independent-Blind-20`."""

    task_id: str
    family: str
    zh_spec: str
    en_spec: str
    prompt_io: Tuple[Tuple[Any, Any, Any], ...]
    grade_inputs: Tuple[Tuple[Any, Any], ...]
    gt_source: str
    param_types: Tuple[str, str]
    flat_4slot_expressible: bool
    l0_ast_template_hash: Optional[str]
    py_ast_skeleton_hash: str
    is_l3: bool = False


class _ASTSkeletonNormalizer(ast.NodeTransformer):
    """Strip local variable names & constant values to test structural Python AST overlap."""

    def __init__(self) -> None:
        super().__init__()
        self._local_map: Dict[str, str] = {}

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in ("x", "y", "len", "sum", "min", "max", "abs", "sorted", "range"):
            return node
        if node.id.startswith("fn_") or node.id.startswith("tr_"):
            return ast.copy_location(ast.Name(id="<L3FN>", ctx=node.ctx), node)
        if node.id not in self._local_map:
            self._local_map[node.id] = f"v{len(self._local_map)}"
        return ast.copy_location(ast.Name(id=self._local_map[node.id], ctx=node.ctx), node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool):
            tok = "<BOOL>"
        elif isinstance(node.value, int):
            tok = "<INT>"
        elif isinstance(node.value, float):
            tok = "<FLOAT>"
        elif isinstance(node.value, str):
            tok = "<STR>"
        elif node.value is None:
            tok = "<NONE>"
        else:
            tok = "<CONST>"
        return ast.copy_location(ast.Constant(value=tok), node)


def compute_python_ast_skeleton_hash(source: str) -> str:
    """Compute a generic normalized Python AST skeleton hash (works even when flat L0 fails)."""
    tree = ast.parse(source)
    norm = _ASTSkeletonNormalizer().visit(tree)
    ast.fix_missing_locations(norm)
    dumped = ast.dump(norm, include_attributes=False)
    return hashlib.sha1(dumped.encode("utf-8")).hexdigest()[:16]


def _infer_value_type(val: Any) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        return "list[int]" if (not val or all(isinstance(e, int) and not isinstance(e, bool) for e in val)) else "list"
    if isinstance(val, dict):
        return "dict"
    if val is None:
        return "none"
    return "any"


def infer_io_signature_from_prompt(
    prompt_io: Sequence[Tuple[Any, Any, Any]],
) -> Tuple[Tuple[str, str], str]:
    """Infer `(arg_types, ret_type)` strictly from visible `prompt_io` examples."""
    assert len(prompt_io) > 0
    x_types = {_infer_value_type(x) for x, _, _ in prompt_io}
    y_types = {_infer_value_type(y) for _, y, _ in prompt_io}
    o_types = {_infer_value_type(o) for _, _, o in prompt_io}

    tx = "dict" if "dict" in x_types else ("list[int]" if "list[int]" in x_types else ("str" if "str" in x_types else "int"))
    ty = "str" if "str" in y_types else ("int" if "int" in y_types else "any")
    if len(o_types) == 1:
        to = next(iter(o_types))
    elif "str" in o_types:
        to = "str"
    elif "int" in o_types:
        to = "int"
    else:
        to = "any"
    return (tx, ty), to


def load_independent_step3_tasks(json_path: str = INDEPENDENT_TASKS_PATH) -> List[AuditTask]:
    """Load strictly blind `IND_01..IND_20` tasks and verify every prompt/grade input runs cleanly."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw_list = json.load(f)
    tasks: List[AuditTask] = []
    for item in raw_list:
        beats = [(int(ind), str(code)) for ind, code in item["lines"]]
        src = assemble_rich_function_source(beats, func_name="solve", params=("x", "y"))
        syn_ok, scp_ok, err_s = verify_rich_complete_function(src, params=("x", "y"))
        if not (syn_ok and scp_ok):
            raise ValueError(f"Invalid independent task {item['task_id']}: {err_s}")

        prompt_io: List[Tuple[Any, Any, Any]] = []
        for x_i, y_i in item["prompt_inputs"]:
            ok, val, e_msg = execute_pure_function(src, "solve", args=copy.deepcopy((x_i, y_i)), max_steps=420)
            if not ok:
                raise ValueError(f"Prompt exec failed on {item['task_id']} ({x_i!r},{y_i!r}): {e_msg}")
            prompt_io.append((copy.deepcopy(x_i), copy.deepcopy(y_i), val))

        grade_inputs: List[Tuple[Any, Any]] = []
        for x_g, y_g in item["grade_inputs"]:
            ok_g, _, e_g = execute_pure_function(src, "solve", args=copy.deepcopy((x_g, y_g)), max_steps=420)
            if not ok_g:
                raise ValueError(f"Grade exec failed on {item['task_id']} ({x_g!r},{y_g!r}): {e_g}")
            grade_inputs.append((copy.deepcopy(x_g), copy.deepcopy(y_g)))

        cf = compile_rich_function_ast(ast.parse(src).body[0], source_file=item["task_id"])
        flat_ok = (
            cf is not None
            and len(cf.beats) == len(beats)
            and all(b.base_op == "ASSIGN_CALL_2" or not b.extra_meta for b in cf.beats)
        )
        l0_hash = cf.ast_template_hash if cf is not None else None
        py_hash = compute_python_ast_skeleton_hash(src)
        p_types = tuple(item["param_types"])
        assert len(p_types) == 2

        tasks.append(
            AuditTask(
                task_id=str(item["task_id"]),
                family=str(item["family"]),
                zh_spec=str(item["zh_spec"]).strip(),
                en_spec=str(item["en_spec"]).strip(),
                prompt_io=tuple(prompt_io),
                grade_inputs=tuple(grade_inputs),
                gt_source=src,
                param_types=(str(p_types[0]), str(p_types[1])),
                flat_4slot_expressible=flat_ok,
                l0_ast_template_hash=l0_hash,
                py_ast_skeleton_hash=py_hash,
                is_l3=False,
            )
        )
    return tasks


def convert_dual_task_to_audit_task(
    t: DualModalitySynthesisTask,
    held_fn_ids: Sequence[str] = (),
) -> AuditTask:
    p_types, _ = infer_io_signature_from_prompt(t.prompt_io)
    is_l3 = t.family == "anon_l3_composition"
    cf = compile_rich_function_ast(
        ast.parse(t.gt_source).body[0],
        source_file=t.task_id,
        module_globals=(tuple(held_fn_ids) if is_l3 else ()),
    )
    flat_ok = (
        cf is not None
        and len(cf.beats) == len(t.indented_beats)
        and all(b.base_op == "ASSIGN_CALL_2" or not b.extra_meta for b in cf.beats)
    )
    return AuditTask(
        task_id=t.task_id,
        family=t.family,
        zh_spec=t.zh_spec,
        en_spec=t.en_spec,
        prompt_io=t.prompt_io,
        grade_inputs=t.grade_inputs,
        gt_source=t.gt_source,
        param_types=p_types,
        flat_4slot_expressible=flat_ok,
        l0_ast_template_hash=(cf.ast_template_hash if cf is not None else t.ast_template_hash),
        py_ast_skeleton_hash=compute_python_ast_skeleton_hash(t.gt_source),
        is_l3=is_l3,
    )


def audit_overlap_against_train(
    eval_tasks: Sequence[AuditTask],
    train_tasks: Sequence[DualModalitySynthesisTask],
    train_fn_ids: Sequence[str],
) -> Dict[str, Any]:
    """Audit L0 `ast_template_hash`, Python AST skeleton, and prompt/grade I/O overlap vs Train."""
    tr_l0_hashes = {t.ast_template_hash for t in train_tasks}
    tr_py_hashes = {compute_python_ast_skeleton_hash(t.gt_source) for t in train_tasks}
    tr_prompt_fps: Set[str] = set()
    tr_prompt_inputs: Set[str] = set()
    tr_grade_inputs: Set[str] = set()
    for t in train_tasks:
        tr_prompt_fps.add(repr([(a, b, _canonical_value_repr(o)) for a, b, o in t.prompt_io]))
        for a, b, _ in t.prompt_io:
            tr_prompt_inputs.add(_canonical_value_repr((a, b)))
        for a, b in t.grade_inputs:
            tr_grade_inputs.add(_canonical_value_repr((a, b)))

    l0_hits: List[str] = []
    py_hits: List[str] = []
    pfp_hits: List[str] = []
    pin_hits: List[Tuple[str, str]] = []
    gin_hits: List[Tuple[str, str]] = []
    flat_ok_ids: List[str] = []
    non_flat_ids: List[str] = []

    for et in eval_tasks:
        if et.flat_4slot_expressible:
            flat_ok_ids.append(et.task_id)
        else:
            non_flat_ids.append(et.task_id)
        if et.l0_ast_template_hash is not None and et.l0_ast_template_hash in tr_l0_hashes:
            l0_hits.append(et.task_id)
        if et.py_ast_skeleton_hash in tr_py_hashes:
            py_hits.append(et.task_id)
        fp = repr([(a, b, _canonical_value_repr(o)) for a, b, o in et.prompt_io])
        if fp in tr_prompt_fps:
            pfp_hits.append(et.task_id)
        for a, b, _ in et.prompt_io:
            k = _canonical_value_repr((a, b))
            if k in tr_prompt_inputs:
                pin_hits.append((et.task_id, k))
        for a, b in et.grade_inputs:
            k = _canonical_value_repr((a, b))
            if k in tr_grade_inputs:
                gin_hits.append((et.task_id, k))

    return {
        "n_eval_tasks": len(eval_tasks),
        "n_train_tasks": len(train_tasks),
        "flat_4slot_expressible_count": len(flat_ok_ids),
        "flat_4slot_non_expressible_ids": non_flat_ids,
        "l0_ast_template_overlap_count": len(l0_hits),
        "l0_ast_template_overlap_ids": l0_hits,
        "python_ast_skeleton_overlap_count": len(py_hits),
        "python_ast_skeleton_overlap_ids": py_hits,
        "prompt_io_fingerprint_overlap_count": len(pfp_hits),
        "prompt_io_fingerprint_overlap_ids": pfp_hits,
        "prompt_input_pair_overlap_count": len(pin_hits),
        "prompt_input_pair_overlap_examples": pin_hits[:5],
        "grade_input_pair_overlap_count": len(gin_hits),
        "grade_input_pair_overlap_examples": gin_hits[:5],
    }


# ---------------------------------------------------------------------------
# 3. Control 1: Zero-Learning Budget-Matched Enumerative Search (`B_EnumSearch`)
# ---------------------------------------------------------------------------

_ENUM_INTS_SMALL: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 100)
_ENUM_INTS_FALLBACK: Tuple[int, ...] = (0, -1, -2, 1)
_ENUM_STR_DELIMS: Tuple[Tuple[str, str], ...] = (
    ("' '", "'_'"),
    ("' '", "'-'"),
    ("'-'", "' '"),
    ("'_' ", "'-'"),
    ("'-'", "''"),
    ("' '", "''"),
    ("'.'", "'_'"),
    ("','", "':'"),
    ("'/'", "'_'"),
    ("':'", "'-'"),
)


def _assemble_dedup(
    beats: Sequence[Tuple[int, str]],
    seen: Set[str],
    out: List[str],
    allowed_globals: Sequence[str] = (),
) -> None:
    src = assemble_rich_function_source(beats, func_name="solve", params=("x", "y"))
    if src in seen:
        return
    syn_ok, scp_ok, _ = verify_rich_complete_function(src, params=("x", "y"), allowed_globals=allowed_globals)
    if syn_ok and scp_ok:
        seen.add(src)
        out.append(src)


def generate_typed_canonical_candidates(
    arg_types: Tuple[str, str],
    ret_type: str,
    l3_entries: Sequence[ScannedFunctionEntry] = (),
) -> List[str]:
    """Generate arity-legal, type-consistent 2-4 stmt programs in shortest-first (Occam) order.

    Strictly generic over the public L1 rich-type DSL (plus mounted 5-shot `fn_01..fn_24` calls
    when `l3_entries` is non-empty). ZERO peeking at GT source, NL specs, or `grade_inputs`!
    """
    seen: Set[str] = set()
    tier2: List[str] = []  # 2 statements
    tier3: List[str] = []  # 3 statements
    tier4: List[str] = []  # 4+ statements

    tx, ty = arg_types
    allowed_globals = [e.fn_id for e in l3_entries]

    # --- Optional mounted L3 (`fn_01..fn_24`) 1-hop & 2-hop composition grammar ---
    if l3_entries:
        compatible_1hop: List[Tuple[ScannedFunctionEntry, int, str]] = []
        for ent in l3_entries:
            if ent.arity == 1:
                if ent.param_types[0] in (tx, "any"):
                    compatible_1hop.append((ent, 0, f"t0 = {ent.fn_id}(x)"))
                if ent.param_types[0] in (ty, "any"):
                    compatible_1hop.append((ent, 1, f"t0 = {ent.fn_id}(y)"))
            else:
                if ent.param_types[0] in (tx, "any") and ent.param_types[1] in (ty, "any"):
                    compatible_1hop.append((ent, 0, f"t0 = {ent.fn_id}(x, y)"))
                if ent.is_asymmetric and ent.param_types[0] in (ty, "any") and ent.param_types[1] in (tx, "any"):
                    compatible_1hop.append((ent, 1, f"t0 = {ent.fn_id}(y, x)"))

        for ent, _df, c0 in compatible_1hop:
            rt = ent.return_type
            # 2-stmt: 1-hop L3 + single L1 post-op
            if rt == "int":
                for post in ("return t0", "return t0 + 1", "return t0 - 1", "return t0 * 2", "return t0 + 2", "return t0 + y", "return max(t0, 0)"):
                    _assemble_dedup([(0, c0), (0, post)], seen, tier2, allowed_globals)
            elif rt == "str":
                for post in ("return t0", "return t0.lower()", "return t0.upper()", "return t0.strip()", "return len(t0)"):
                    _assemble_dedup([(0, c0), (0, post)], seen, tier2, allowed_globals)
                _assemble_dedup([(0, c0), (0, "t1 = t0.replace(' ', '_')"), (0, "return t1")], seen, tier3, allowed_globals)
                _assemble_dedup([(0, c0), (0, "t1 = t0.replace(' ', '-')"), (0, "return t1")], seen, tier3, allowed_globals)
            elif rt in ("list", "list[int]"):
                for post in ("return sum(t0)", "return len(t0)", "return t0"):
                    _assemble_dedup([(0, c0), (0, post)], seen, tier2, allowed_globals)
            else:
                _assemble_dedup([(0, c0), (0, "return t0")], seen, tier2, allowed_globals)

            # 3-stmt: 2-hop L3 composition (`fn_j(t0, y)` / `fn_j(t0)`)
            for ent2 in l3_entries:
                if ent2.fn_id == ent.fn_id:
                    continue
                if ent2.arity == 1 and ent2.param_types[0] in (rt, "any"):
                    c1 = f"t1 = {ent2.fn_id}(t0)"
                    if ent2.return_type == "str":
                        _assemble_dedup([(0, c0), (0, c1), (0, "return t1")], seen, tier3, allowed_globals)
                        _assemble_dedup([(0, c0), (0, c1), (0, "return t1.lower()")], seen, tier3, allowed_globals)
                        _assemble_dedup([(0, c0), (0, c1), (0, "return t1.upper()")], seen, tier3, allowed_globals)
                    elif ent2.return_type == "int":
                        _assemble_dedup([(0, c0), (0, c1), (0, "return t1")], seen, tier3, allowed_globals)
                elif ent2.arity == 2:
                    if ent2.param_types[0] in (rt, "any") and ent2.param_types[1] in (ty, "any"):
                        _assemble_dedup([(0, c0), (0, f"t1 = {ent2.fn_id}(t0, y)"), (0, "return t1")], seen, tier3, allowed_globals)
                        if ent2.return_type == "int":
                            _assemble_dedup([(0, c0), (0, f"t1 = {ent2.fn_id}(t0, y)"), (0, "return t1 + 1")], seen, tier3, allowed_globals)
                    if ent2.param_types[0] in (rt, "any") and ent2.param_types[1] in (tx, "any"):
                        _assemble_dedup([(0, c0), (0, f"t1 = {ent2.fn_id}(t0, x)"), (0, "return t1")], seen, tier3, allowed_globals)

        return tier2 + tier3 + tier4

    # --- L1-Only Generic Typed Grammar Enumeration (no peeking at task!) ---
    if tx == "int" and ty == "int":
        # Tier 2 (2 statements): simple binary op + clamp/op
        for op1 in ("+", "-", "*", "//", "%"):
            _assemble_dedup([(0, f"t0 = x {op1} y"), (0, "return t0")], seen, tier2)
        for op1 in ("+", "-", "*"):
            for op2 in ("+", "-", "*", "//", "%"):
                for rhs in ("x", "y", "1", "2", "3", "4", "10"):
                    _assemble_dedup([(0, f"t0 = x {op1} y"), (0, f"return t0 {op2} {rhs}")], seen, tier2)
        for op1 in ("-", "+", "*"):
            for c in (0, 1, 2, 4, 8, 10, 16, 32, 64):
                _assemble_dedup([(0, f"t0 = x {op1} y"), (0, f"return min(t0, {c})")], seen, tier2)
                _assemble_dedup([(0, f"t0 = x {op1} y"), (0, f"return max(t0, {c})")], seen, tier2)
        for rhs in ("x", "y"):
            _assemble_dedup([(0, f"t0 = x * {rhs}"), (0, "return t0 + y")], seen, tier2)
            _assemble_dedup([(0, f"t0 = x * {rhs}"), (0, "return t0 - x")], seen, tier2)
        _assemble_dedup([(0, "t0 = x * x"), (0, "return t0 + y")], seen, tier2)
        _assemble_dedup([(0, "t0 = x * x"), (0, "return t0 - y")], seen, tier2)

        # Tier 3 (3 statements): scaled arith + clamp, abs + clamp, guarded div/branch
        for k in (2, 3, 4):
            for op2 in ("-", "+"):
                for c in (0, 1, 4, 8, 10, 16):
                    _assemble_dedup([(0, f"t0 = x * {k}"), (0, f"t1 = t0 {op2} y"), (0, f"return max(t1, {c})")], seen, tier3)
                    _assemble_dedup([(0, f"t0 = x * {k}"), (0, f"t1 = t0 {op2} y"), (0, f"return min(t1, {c})")], seen, tier3)
                    _assemble_dedup([(0, f"t0 = y - x"), (0, f"t1 = t0 * {k}"), (0, f"return max(t1, {c})")], seen, tier3)
            for c in (0, 1, 2):
                _assemble_dedup([(0, f"t0 = x // {k}"), (0, f"t1 = t0 + y"), (0, f"return max(t1, {c})")], seen, tier3)
        for c in (4, 8, 10, 16, 32):
            _assemble_dedup([(0, "t0 = x - y"), (0, "t1 = abs(t0)"), (0, f"return min(t1, {c})")], seen, tier3)
        for k1 in (2, 3, 4):
            for k2 in (2, 3):
                _assemble_dedup([(0, f"t0 = x * {k1}"), (0, f"t1 = y * {k2}"), (0, "return t0 - t1")], seen, tier3)
                _assemble_dedup([(0, f"t0 = x * {k1}"), (0, f"t1 = y * {k2}"), (0, "return t0 + t1")], seen, tier3)
        for fb in (-1, 0, "x"):
            _assemble_dedup([(0, "if y > 0:"), (1, "return x // y"), (0, f"return {fb}")], seen, tier3)
        for thr in (0, 1, 6, 8, 10, 16):
            for cmp_s in (">=", ">", "<", "=="):
                _assemble_dedup([(0, f"if x {cmp_s} {thr}:"), (1, "return x - y"), (0, "return x + y")], seen, tier3)
                _assemble_dedup([(0, f"if x {cmp_s} {thr}:"), (1, "return x + y"), (0, "return x - y")], seen, tier3)
        for cmp_s in ("==", ">", "<", ">=", "<="):
            for k in (2, 3, 4):
                _assemble_dedup([(0, f"if x {cmp_s} y:"), (1, f"return x * {k}"), (0, "return x + y")], seen, tier3)
                _assemble_dedup([(0, f"if x {cmp_s} y:"), (1, "return y - x"), (0, "return x - y")], seen, tier3)

        # Tier 4 (4 statements): guarded bonus, ceiling branch, excess*k, parity, add+const+cap, double clamp
        for thr in (6, 8, 10, 16):
            _assemble_dedup([(0, "t0 = x + y"), (0, f"if t0 > {thr}:"), (1, f"return {thr}"), (0, "return t0")], seen, tier4)
            for op_s in ("+", "-"):
                for c_b in (2, 4, 5):
                    _assemble_dedup([(0, "t0 = x + y"), (0, f"if x >= {thr}:"), (1, f"return t0 {op_s} {c_b}"), (0, "return t0")], seen, tier4)
                    _assemble_dedup([(0, "t0 = x + y"), (0, f"if x > {thr}:"), (1, f"return t0 {op_s} {c_b}"), (0, "return t0")], seen, tier4)
        for k in (2, 3):
            _assemble_dedup([(0, "if x > y:"), (1, "t0 = x - y"), (1, f"return t0 * {k}"), (0, "return 0")], seen, tier4)
            _assemble_dedup([(0, "if x < y:"), (1, "return y - x"), (0, "t0 = x - y"), (0, f"return t0 * {k}")], seen, tier4)
        for c_add in (1, 2, 4):
            for cap in (16, 32, 64, 100):
                _assemble_dedup([(0, "t0 = x + y"), (0, f"t1 = t0 + {c_add}"), (0, f"return min(t1, {cap})")], seen, tier4)
        for k in (1, 2):
            for op_s in ("+", "-"):
                _assemble_dedup([(0, f"t0 = x * {k}"), (0, f"t1 = t0 {op_s} y"), (0, "t2 = max(t1, 0)"), (0, "return min(t2, 100)")], seen, tier4)
        for eq_s in ("==", "!="):
            _assemble_dedup([(0, "t0 = x % 2"), (0, f"if t0 {eq_s} 0:"), (1, "t1 = x // 2"), (1, "return t1 + y"), (0, "return x + y")], seen, tier4)
            _assemble_dedup([(0, "t0 = x // 2"), (0, f"if x % 2 {eq_s} 0:"), (1, "t0 = t0 + y"), (0, "return t0")], seen, tier4)

    elif tx == "str" and ty == "str":
        if ret_type == "int":
            for case_m in ("lower", "upper", None):
                for q_m in ("count", "find", "split"):
                    beats: List[Tuple[int, str]] = [(0, "t0 = x.strip()")]
                    cur = "t0"
                    if case_m:
                        beats.append((0, f"t1 = {cur}.{case_m}()"))
                        cur = "t1"
                    nxt = f"t{len(beats)}"
                    beats.append((0, f"{nxt} = {cur}.{q_m}(y)"))
                    beats.append((0, f"return len({nxt})" if q_m == "split" else f"return {nxt}"))
                    _assemble_dedup(beats, seen, tier3 if len(beats) <= 3 else tier4)
            _assemble_dedup([(0, "t0 = x.strip()"), (0, "return len(t0)")], seen, tier2)
        elif ret_type == "bool":
            for case_m in ("lower", "upper"):
                _assemble_dedup([(0, f"t0 = x.{case_m}()"), (0, "return y in t0")], seen, tier2)
                _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, "return y in t1")], seen, tier3)
                _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, f"return t1.startswith(y.{case_m}())")], seen, tier3)
                _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, f"return t1.endswith(y.{case_m}())")], seen, tier3)
        else:
            # Tier 2: strip + case
            for case_m in ("lower", "upper"):
                _assemble_dedup([(0, "t0 = x.strip()"), (0, f"return t0.{case_m}()")], seen, tier2)
            # Tier 3: strip + case + append/prepend/replace
            for case_m in ("lower", "upper"):
                _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, "return t1 + y")], seen, tier3)
                _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, "return y + t1")], seen, tier3)
                for rep_y in ("'_'", "''", "'-'", "' '"):
                    _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.replace(y, {rep_y})"), (0, f"return t1.{case_m}()")], seen, tier3)
                for old_s, new_s in _ENUM_STR_DELIMS[:6]:
                    _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.replace({old_s.strip()}, {new_s})"), (0, f"return t1.{case_m}()")], seen, tier3)
            # Tier 4: strip + case + replace (4 beats) & conditional edits
            for case_m in ("lower", "upper"):
                for old_s, new_s in _ENUM_STR_DELIMS[:6]:
                    _assemble_dedup(
                        [(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, f"t2 = t1.replace({old_s.strip()}, {new_s})"), (0, "return t2")],
                        seen,
                        tier4,
                    )
                for rep_y in ("'_'", "''", "'-'"):
                    _assemble_dedup(
                        [(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, f"t2 = t1.replace(y, {rep_y})"), (0, "return t2")],
                        seen,
                        tier4,
                    )
            _assemble_dedup([(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if t1.startswith(y):"), (1, "return t1.upper()"), (0, "return t1")], seen, tier4)
            _assemble_dedup([(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if y in t1:"), (1, "t2 = t1.replace(' ', '_')"), (1, "return t2"), (0, "return t1")], seen, tier4)
            _assemble_dedup([(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "if t1.startswith(y):"), (1, "return t1.lower()"), (0, "return t1")], seen, tier4)

    elif tx == "str" and ty == "int":
        if ret_type == "int":
            for op_s in ("+", "-"):
                _assemble_dedup([(0, "t0 = x.strip()"), (0, f"return len(t0) {op_s} y")], seen, tier2)
                _assemble_dedup([(0, "t0 = x.strip()"), (0, "t1 = t0.replace(' ', '')"), (0, "t2 = len(t1)"), (0, f"return t2 {op_s} y")], seen, tier4)
            _assemble_dedup([(0, "t0 = x.strip()"), (0, "return len(t0)")], seen, tier2)
        else:
            for case_m in ("lower", "upper"):
                for sl_s in ("[:y]", "[y:]"):
                    _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0{sl_s}"), (0, f"return t1.{case_m}()")], seen, tier3)
                    _assemble_dedup([(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, f"return t1{sl_s}")], seen, tier3)
            for case_m in ("lower", "upper"):
                for old_s, new_s in _ENUM_STR_DELIMS[:7]:
                    for sl_s in ("[:y]", "[y:]"):
                        _assemble_dedup(
                            [(0, "t0 = x.strip()"), (0, f"t1 = t0.replace({old_s.strip()}, {new_s})"), (0, f"t2 = t1.{case_m}()"), (0, f"return t2{sl_s}")],
                            seen,
                            tier4,
                        )
                        _assemble_dedup(
                            [(0, "t0 = x.strip()"), (0, f"t1 = t0{sl_s}"), (0, f"t2 = t1.replace({old_s.strip()}, {new_s})"), (0, f"return t2.{case_m}()")],
                            seen,
                            tier4,
                        )

    elif tx == "list[int]":
        if ret_type == "list[int]":
            for cmp_s in (">", ">=", "<", "<=", "!=", "=="):
                _assemble_dedup([(0, "t0 = []"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0.append(t1)"), (0, "return t0")], seen, tier4)
            _assemble_dedup([(0, "t0 = sorted(x)"), (0, "return t0[:y]")], seen, tier2)
            _assemble_dedup([(0, "t0 = sorted(x)"), (0, "return t0[y:]")], seen, tier2)
        else:
            _assemble_dedup([(0, "t0 = sum(x)"), (0, "return t0")], seen, tier2)
            _assemble_dedup([(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "return t0 - t1")], seen, tier3)
            _assemble_dedup([(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "return t0 + t1")], seen, tier3)
            for sl_s in ("[:y]", "[y:]"):
                _assemble_dedup([(0, "t0 = sorted(x)"), (0, f"t1 = t0{sl_s}"), (0, "return sum(t1)")], seen, tier3)
            for cmp_s in (">", ">=", "<", "<=", "!=", "=="):
                _assemble_dedup([(0, "t0 = 0"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0 += t1"), (0, "return t0")], seen, tier4)
                _assemble_dedup([(0, "t0 = 0"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0 += 1"), (0, "return t0")], seen, tier4)

    elif tx == "dict":
        if ret_type == "str":
            for case_m in ("upper", "lower"):
                _assemble_dedup([(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, f"return t1.{case_m}()")], seen, tier3)
            _assemble_dedup([(0, "t0 = x.get(y, '')"), (0, "return t0.strip()")], seen, tier2)
            _assemble_dedup([(0, "if y in x:"), (1, "t0 = x[y]"), (1, "return t0.strip()"), (0, "return y")], seen, tier4)
            _assemble_dedup([(0, "if y in x:"), (1, "t0 = x[y]"), (1, "return t0.upper()"), (0, "return y")], seen, tier4)
            _assemble_dedup([(0, "if y in x:"), (1, "t0 = x[y]"), (1, "return t0.lower()"), (0, "return y")], seen, tier4)
        else:
            for k in (1, 2, 3, 4):
                _assemble_dedup([(0, "t0 = x.get(y, 0)"), (0, f"return t0 * {k}")], seen, tier2)
            for op_s in ("+", "-"):
                _assemble_dedup([(0, "t0 = x.get(y, 0)"), (0, "t1 = len(x)"), (0, f"return t0 {op_s} t1")], seen, tier3)
            for fb in (0, -1, -2, 1):
                _assemble_dedup([(0, "if y in x:"), (1, "return x[y]"), (0, f"return {fb}")], seen, tier3)
            for c_val in (0, 1):
                _assemble_dedup([(0, "t0 = x.copy()"), (0, f"t0[y] = {c_val}"), (0, "return len(t0)")], seen, tier3)
            _assemble_dedup([(0, "if y in x:"), (1, "return x[y]"), (0, "return len(x)")], seen, tier3)
            for op_s in ("+", "-"):
                _assemble_dedup([(0, "t0 = x.get(y, 0)"), (0, "if y in x:"), (1, f"t0 = t0 {op_s} len(x)"), (0, "return t0")], seen, tier4)

    return tier2 + tier3 + tier4


def run_enum_search_curve(
    prompt_io: Sequence[Tuple[Any, Any, Any]],
    budgets: Sequence[int],
    mode: str = "typed_canonical",
    l3_entries: Sequence[ScannedFunctionEntry] = (),
    seed: int = 42,
    task_salt: str = "",
) -> Dict[int, Dict[str, Any]]:
    """Run zero-learning enumerative search strictly on `prompt_io` (ZERO `grade_inputs` access!).

    Returns mapping `B -> {"final_source": ..., "evals_used": ..., "prompt_passed": ..., "all_passed": ...}`.
    """
    assert mode in ("typed_canonical", "random_legal")
    arg_types, ret_type = infer_io_signature_from_prompt(prompt_io)
    cands = generate_typed_canonical_candidates(arg_types, ret_type, l3_entries=l3_entries)
    if not cands:
        fallback = "def solve(x, y):\n    return x"
        return {
            b: {"final_source": fallback, "evals_used": 0, "prompt_passed": 0, "all_passed": False}
            for b in budgets
        }

    if mode == "random_legal":
        salt_int = int(hashlib.sha1(task_salt.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed + salt_int)
        cands = list(cands)
        rng.shuffle(cands)

    helper_sources = [e.executable_source for e in l3_entries]
    sorted_b = sorted(set(int(b) for b in budgets))
    max_b = sorted_b[-1]

    best_src = cands[0]
    best_pass = -1
    best_all = False
    evals_done = 0
    snapshots: Dict[int, Dict[str, Any]] = {}
    b_ptr = 0

    for src in cands:
        if evals_done >= max_b:
            break
        evals_done += 1
        p_cnt, p_all = _eval_candidate_on_prompt_strict(src, prompt_io, helper_sources=helper_sources)
        if p_cnt > best_pass or (p_all and not best_all):
            best_src, best_pass, best_all = src, p_cnt, p_all

        while b_ptr < len(sorted_b) and evals_done == sorted_b[b_ptr]:
            snapshots[sorted_b[b_ptr]] = {
                "final_source": best_src,
                "evals_used": evals_done,
                "prompt_passed": best_pass,
                "all_passed": best_all,
            }
            b_ptr += 1

        if best_all:
            break

    # Fill remaining larger budgets with the early-stopped (or pool-exhausted) best result
    while b_ptr < len(sorted_b):
        snapshots[sorted_b[b_ptr]] = {
            "final_source": best_src,
            "evals_used": evals_done,
            "prompt_passed": best_pass,
            "all_passed": best_all,
        }
        b_ptr += 1

    return snapshots


# ---------------------------------------------------------------------------
# 4. Control 2: Zero-Parameter Hand-Written Keyword-Rule Baseline (`B_KeywordRule`)
# ---------------------------------------------------------------------------


def _has_any(text: str, cues: Sequence[str]) -> bool:
    low = text.lower()
    return any(c in low for c in cues)


def _extract_nl_ints(text: str) -> List[int]:
    vals: List[int] = []
    for m in re.findall(r"(?<![a-zA-Z0-9_])(-?\d+)(?![a-zA-Z0-9_])", text):
        try:
            vals.append(int(m))
        except ValueError:
            pass
    return vals


def _extract_nl_quoted_lits(text: str) -> List[str]:
    lits: List[str] = []
    for m in re.findall(r"'([^']{0,3})'", text):
        lits.append(f"'{m}'")
    return lits


def _detect_rule_cmp(text: str) -> str:
    low = text.lower()
    if _has_any(low, ("不等于", "不等", "except", "differ", "!=")):
        return "!="
    if _has_any(low, ("达到或超过", "不小于", "不低于", "至少", "at least", "meets or exceeds", ">=")):
        return ">="
    if _has_any(low, ("不超过", "小于或等于", "at most", "less than or equal", "<=")):
        return "<="
    if _has_any(low, ("严格小于", "小于", "低于", "smaller than", "strictly below", "below", "<")):
        return "<"
    if _has_any(low, ("严格大于", "超出", "超过", "大于", "above", "exceeds", "greater than", ">")):
        return ">"
    if _has_any(low, ("相等", "等于", "equal", "==")):
        return "=="
    return ">"


def _detect_rule_delim(text: str, fallback: str = "' '") -> str:
    low = text.lower()
    if _has_any(low, ("下划线", "underscore", "'_'")):
        return "'_'"
    if _has_any(low, ("连字符", "短横", "hyphen", "dash", "'-'")):
        return "'-'"
    if _has_any(low, ("逗号", "comma", "','")):
        return "','"
    if _has_any(low, ("句点", "period", "'.'")):
        return "'.'"
    if _has_any(low, ("斜杠", "slash", "'/'")):
        return "'/'"
    if _has_any(low, ("冒号", "colon", "':'")):
        return "':'"
    if _has_any(low, ("空串", "empty", "''")):
        return "''"
    if _has_any(low, ("空格", "space", "' '")):
        return "' '"
    return fallback


def generate_keyword_rule_candidates(nl_spec: str, max_variants: int = 4) -> List[str]:
    """Zero-parameter, deterministic bilingual keyword-to-DSL rule parser (`#080`).

    Uses ONLY `nl_spec` (NO learning, NO parameters, NO `prompt_io`, NO `grade_inputs`,
    NO task-ID peeking). Returns up to `max_variants` syntactically valid candidate functions.
    """
    txt = str(nl_spec).strip()
    low = txt.lower()
    ints = _extract_nl_ints(txt)
    cmp_s = _detect_rule_cmp(txt)
    cands: List[str] = []
    seen: Set[str] = set()

    def _add(beats: Sequence[Tuple[int, str]]) -> None:
        if len(cands) >= max_variants:
            return
        _assemble_dedup(beats, seen, cands)

    is_dict = _has_any(low, ("字典", "映射", "dict", "mapping"))
    is_list = _has_any(low, ("列表", "list"))
    is_str = _has_any(
        low,
        (
            "字符串", "小写", "大写", "空白", "空格", "下划线", "连字符", "短横", "前缀", "后缀",
            "切分", "子串", "strip", "trim", "lower", "upper", "space",
            "underscore", "hyphen", "dash", "substring", "prefix", "suffix", "split",
        ),
    )

    # --- Dict rules ---
    if is_dict:
        has_copy = _has_any(low, ("拷贝", "副本", "copy", "clone"))
        has_len = _has_any(low, ("键数", "总键数", "len(x)", "size", "key count"))
        has_strip = _has_any(low, ("空白", "strip", "trim"))
        has_upper = _has_any(low, ("大写", "upper"))
        has_lower = _has_any(low, ("小写", "lower"))
        fb = next((v for v in ints if v in (-2, -1, 0, 1)), 0)
        mul_k = next((v for v in ints if v in (2, 3, 4)), None)

        if has_upper or has_lower:
            cm = "upper" if has_upper else "lower"
            _add([(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, f"return t1.{cm}()")])
            alt_cm = "lower" if cm == "upper" else "upper"
            _add([(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, f"return t1.{alt_cm}()")])
        if has_copy:
            _add([(0, "t0 = x.copy()"), (0, "t0[y] = 0"), (0, "return len(t0)")])
        if has_strip and not (has_upper or has_lower):
            _add([(0, "if y in x:"), (1, "t0 = x[y]"), (1, "return t0.strip()"), (0, "return y")])
        if mul_k is not None:
            _add([(0, "t0 = x.get(y, 0)"), (0, f"return t0 * {mul_k}")])
        if has_len:
            _add([(0, "t0 = x.get(y, 0)"), (0, "t1 = len(x)"), (0, "return t0 + t1")])
        _add([(0, "if y in x:"), (1, "return x[y]"), (0, f"return {fb}")])
        _add([(0, "if y in x:"), (1, "return x[y]"), (0, "return -1")])
        _add([(0, "t0 = x.get(y, 0)"), (0, "return t0 * 2")])

    # --- List rules ---
    elif is_list and not is_str:
        has_sort = _has_any(low, ("排序", "升序", "sort"))
        has_count = _has_any(low, ("个数", "多少个", "频次", "tally", "count", "how many"))
        has_filter = _has_any(low, ("筛选", "收集", "新列表", "filter", "collect", "new list"))
        has_max = _has_any(low, ("最大", "max"))
        has_min = _has_any(low, ("最小", "min"))
        has_suf = _has_any(low, ("丢弃前", "后缀", "剩余", "drop the first", "suffix"))
        if has_max and has_min:
            _add([(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "return t0 - t1")])
            _add([(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "return t0 + t1")])
        elif has_sort:
            if has_suf:
                _add([(0, "t0 = sorted(x)"), (0, "t1 = t0[y:]"), (0, "return sum(t1)")])
                _add([(0, "t0 = sorted(x)"), (0, "t1 = t0[:y]"), (0, "return sum(t1)")])
            else:
                _add([(0, "t0 = sorted(x)"), (0, "t1 = t0[:y]"), (0, "return sum(t1)")])
                _add([(0, "t0 = sorted(x)"), (0, "t1 = t0[y:]"), (0, "return sum(t1)")])
        elif has_filter:
            _add([(0, "t0 = []"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0.append(t1)"), (0, "return t0")])
            _add([(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0.append(t1)"), (0, "return t0")])
        elif has_count:
            _add([(0, "t0 = 0"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0 += 1"), (0, "return t0")])
            _add([(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 >= y:"), (2, "t0 += 1"), (0, "return t0")])
        else:
            _add([(0, "t0 = 0"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0 += t1"), (0, "return t0")])
            _add([(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0 += t1"), (0, "return t0")])
            _add([(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 < y:"), (2, "t0 += t1"), (0, "return t0")])

    # --- String rules ---
    elif is_str:
        has_upper = _has_any(low, ("大写", "upper"))
        has_lower = _has_any(low, ("小写", "lower"))
        cm = "upper" if (has_upper and not has_lower) else "lower"
        has_split = _has_any(low, ("切分", "片段", "split", "segment"))
        has_count = _has_any(low, ("统计", "频次", "count"))
        has_find = _has_any(low, ("查找", "下标", "首次出现", "find", "locate", "first index"))
        has_len = _has_any(low, ("长度", "字符长度", "len"))
        has_starts = _has_any(low, ("开头", "starts with", "start with"))
        has_in = _has_any(low, ("包含", "子串", "contain"))
        has_replace = _has_any(low, ("替换", "换为", "换成", "改写", "删掉", "删除", "剔除", "replace", "swap", "turn", "convert", "substitut", "delet"))
        has_concat = _has_any(low, ("拼接", "接上", "补上", "append", "prepend"))
        has_pref_slice = _has_any(low, ("前 y 个", "leading y", "first y"))
        has_suf_slice = _has_any(low, ("从下标 y", "offset y", "from y"))

        if has_split:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0.split(y)"), (0, "return len(t1)")])
        if has_find:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.find(y)"), (0, "return t2")])
        if has_count:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.count(y)"), (0, "return t2")])
        if has_len and not has_split:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0.replace(' ', '')"), (0, "t2 = len(t1)"), (0, "return t2 + y")])
        if has_pref_slice:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0[:y]"), (0, f"return t1.{cm}()")])
        if has_suf_slice:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0[y:]"), (0, f"return t1.{cm}()")])
        if has_starts and has_upper and has_lower:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if t1.startswith(y):"), (1, "return t1.upper()"), (0, "return t1")])
        if has_in and has_replace:
            _add([(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if y in t1:"), (1, "t2 = t1.replace(' ', '_')"), (1, "return t2"), (0, "return t1")])
        if has_replace:
            quoted = _extract_nl_quoted_lits(txt)
            if len(quoted) >= 2:
                o_s, n_s = quoted[0], quoted[1]
            elif _has_any(low, ("连字符", "hyphen", "dash")) and _has_any(low, ("空格", "space")):
                idx_d = min((low.find(w) for w in ("连字符", "短横", "hyphen", "dash") if w in low), default=999)
                idx_s = min((low.find(w) for w in ("空格", "space") if w in low), default=999)
                o_s, n_s = ("'-'", "' '") if idx_d < idx_s else ("' '", "'-'")
            elif _has_any(low, ("下划线", "underscore")) and _has_any(low, ("短横", "连字符", "hyphen", "dash")):
                idx_u = min((low.find(w) for w in ("下划线", "underscore") if w in low), default=999)
                idx_d = min((low.find(w) for w in ("短横", "连字符", "hyphen", "dash") if w in low), default=999)
                o_s, n_s = ("'_'", "'-'") if idx_u < idx_d else ("'-'", "'_'")
            elif _has_any(low, ("下划线", "underscore")):
                o_s, n_s = ("y", "'_'") if _has_any(low, ("分隔符 y", "delimiter y")) else ("' '", "'_'")
            elif _has_any(low, ("空串", "empty")):
                o_s, n_s = "y", "''"
            else:
                o_s, n_s = "' '", _detect_rule_delim(txt, "'_'")
            _add([(0, "t0 = x.strip()"), (0, f"t1 = t0.{cm}()"), (0, f"t2 = t1.replace({o_s}, {n_s})"), (0, "return t2")])
            _add([(0, "t0 = x.strip()"), (0, f"t1 = t0.replace({o_s}, {n_s})"), (0, f"return t1.{cm}()")])
        if has_concat:
            if _has_any(low, ("前缀", "最前端", "prepend", "ahead")):
                _add([(0, "t0 = x.strip()"), (0, f"t1 = t0.{cm}()"), (0, "return y + t1")])
            else:
                _add([(0, "t0 = x.strip()"), (0, f"t1 = t0.{cm}()"), (0, "return t1 + y")])
        if has_in and not has_replace:
            _add([(0, "t0 = x.strip()"), (0, f"t1 = t0.{cm}()"), (0, "return y in t1")])
        _add([(0, "t0 = x.strip()"), (0, f"return t0.{cm}()")])
        _add([(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.replace(' ', '_')"), (0, "return t2")])

    # --- Numeric / branch rules ---
    else:
        has_cap = _has_any(low, ("封顶", "上限", "最多", "cap", "ceiling"))
        has_floor = _has_any(low, ("保底", "下限", "不低于", "floor", "minimum", "negative"))
        has_abs = _has_any(low, ("绝对", "abs"))
        has_div = _has_any(low, ("整除", "向下取整", "折半", "halve", "floor div", "floor-div"))
        has_mod = _has_any(low, ("取模", "余数", "mod", "remainder", "奇数", "偶数", "odd", "even"))
        has_sq = _has_any(low, ("平方", "自乘", "square"))
        has_dbl = _has_any(low, ("两倍", "翻倍", "double", "twice"))
        has_trp = _has_any(low, ("三倍", "3 倍", "triple", "three times"))
        has_quad = _has_any(low, ("四倍", "4 倍", "quadruple"))
        has_if = _has_any(low, ("若", "如果", "只要", "当", "一旦", "if", "when", "whenever", "provided", "should"))
        has_sub = _has_any(low, ("减", "差", "扣", "minus", "subtract", "deduct", "difference"))
        has_mul = _has_any(low, ("乘", "积", "times", "product", "multiply"))

        if has_abs and has_cap:
            c = next((v for v in ints if v > 0), 8)
            _add([(0, "t0 = x - y"), (0, "t1 = abs(t0)"), (0, f"return min(t1, {c})")])
        if has_mod and has_if:
            _add([(0, "t0 = x % 2"), (0, "if t0 == 0:"), (1, "t1 = x // 2"), (1, "return t1 + y"), (0, "return x + y")])
        if has_mod and not has_if:
            m = next((v for v in ints if v > 1), 10)
            _add([(0, "t0 = x + y"), (0, f"return t0 % {m}")])
        if has_div and has_if and _has_any(low, ("除数", "y")):
            fb = -1 if (-1 in ints) else 0
            _add([(0, "if y > 0:"), (1, "return x // y"), (0, f"return {fb}")])
        if has_sq:
            _add([(0, "t0 = x * x"), (0, "return t0 + y")])
        if has_cap:
            c = next((v for v in reversed(ints) if v > 0), 10)
            if has_sub:
                _add([(0, "t0 = x - y"), (0, f"return min(t0, {c})")])
            _add([(0, "t0 = x + y"), (0, f"return min(t0, {c})")])
            _add([(0, "t0 = x + y"), (0, f"if t0 > {c}:"), (1, f"return {c}"), (0, "return t0")])
        if has_floor:
            c = ints[-1] if ints else 0
            if has_dbl:
                _add([(0, "t0 = x * 2"), (0, "t1 = t0 - y"), (0, f"return max(t1, {c})")])
            if has_div:
                _add([(0, "t0 = x // 2"), (0, "t1 = t0 + y"), (0, f"return max(t1, {c})")])
            _add([(0, "t0 = x - y"), (0, f"return max(t0, {c})")])
        if has_if:
            thr = next((v for v in ints if v > 1), None)
            if thr is not None:
                bonus_c = ints[1] if (len(ints) >= 2 and ints[1] > 0) else 4
                _add([(0, f"if x {cmp_s} {thr}:"), (1, "return x - y"), (0, "return x + y")])
                _add([(0, "t0 = x + y"), (0, f"if x {cmp_s} {thr}:"), (1, f"return t0 + {bonus_c}"), (0, "return t0")])
            if has_quad:
                _add([(0, "if x == y:"), (1, "return x * 4"), (0, "return x + y")])
            if has_trp:
                _add([(0, "if x > y:"), (1, "t0 = x - y"), (1, "return t0 * 3"), (0, "return 0")])
            if has_dbl:
                _add([(0, "if x < y:"), (1, "return y - x"), (0, "t0 = x - y"), (0, "return t0 * 2")])
        if has_trp and has_dbl and has_sub:
            _add([(0, "t0 = x * 3"), (0, "t1 = y * 2"), (0, "return t0 - t1")])
        if has_mul and has_sub:
            _add([(0, "t0 = x * y"), (0, "return t0 - x")])
        _add([(0, "t0 = x - y"), (0, "return t0")])
        _add([(0, "t0 = x + y"), (0, "return t0")])

    if not cands:
        cands = ["def solve(x, y):\n    return x"]
    return cands[:max_variants]


def run_keyword_rule_arm(
    nl_spec: str,
    prompt_io: Optional[Sequence[Tuple[Any, Any, Any]]] = None,
    use_prompt_filter: bool = False,
    max_variants: int = 4,
) -> Dict[str, Any]:
    """Evaluate zero-parameter `B_KeywordRule` (`Blind`: 0 evals; `PromptFilter`: <=4 evals)."""
    cands = generate_keyword_rule_candidates(nl_spec, max_variants=max_variants)
    if not use_prompt_filter or prompt_io is None or len(prompt_io) == 0:
        return {"final_source": cands[0], "evals_used": 0, "prompt_passed": -1, "all_passed": False}

    best_src = cands[0]
    best_p = -1
    best_all = False
    evals = 0
    for src in cands:
        evals += 1
        p_cnt, p_all = _eval_candidate_on_prompt_strict(src, prompt_io)
        if p_cnt > best_p or (p_all and not best_all):
            best_src, best_p, best_all = src, p_cnt, p_all
        if best_all:
            break
    return {"final_source": best_src, "evals_used": evals, "prompt_passed": best_p, "all_passed": best_all}


# ---------------------------------------------------------------------------
# 5. Exact Step-3 Trainer (Reuses `#145` Functions Verbatim, Returns Synthesizer!)
# ---------------------------------------------------------------------------


def train_step3_synthesizer_exact(
    spec: UniversalAnchorSpec,
    device: torch.device,
    out_dir: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train the exact Step-3 model (`seed=42`, same hyperparams as `#145`) and return live objects."""
    t_start = time.time()
    res_repo, scanner, train_repo_entries, heldout_cart = build_and_run_subcheck_2b2_repo_scanner(
        device=device, out_dir=out_dir, seed=seed
    )
    train_cart = scanner.build_cartridge_from_entries(
        train_repo_entries, anonymize=True, finetune_steps=140, lr=0.05, temp=0.10
    )
    c_train_u = safe_unit_sphere(train_cart.c_l3_5shot)
    c_held_u = safe_unit_sphere(heldout_cart.c_l3_5shot)
    print(f"[Stage 1] RepoCartridgeScanner 5-shot mounted ({round(time.time() - t_start, 1)}s)", flush=True)

    bench = build_bench_step3_dual_modality(train_repo_entries, heldout_cart, seed=seed)
    train_tasks: List[DualModalitySynthesisTask] = bench["train_tasks"]
    val_tasks: List[DualModalitySynthesisTask] = bench["val_tasks"]
    print(
        f"[Stage 2] Bench-Step3-DualModality built: n_train={len(train_tasks)}, n_val={len(val_tasks)}",
        flush=True,
    )

    set_global_seed(seed)
    anchor_bank = RichUniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(
        spec=spec, vocab_size=len(RICH_SYNTAX_TOKEN_VOCAB), hidden_dim=192, num_flow_steps=2
    ).to(device)
    intent_encoder = BilingualIntentFrameEncoder(
        spec=spec, hidden_dim=160, num_layers=1, num_heads=4
    ).to(device)

    tr_fn_ids = [e.fn_id for e in train_repo_entries]
    tr_fn_to_idx = {fn_id: i for i, fn_id in enumerate(tr_fn_ids)}
    tr_helper_map = {e.fn_id: e.executable_source for e in train_repo_entries}
    tr_helpers = [e.executable_source for e in train_repo_entries]

    allowed_ops: Set[str] = {"ASSIGN_CALL_2"}
    lb_slots: List[Tuple[int, int, int, int]] = []
    lb_toks: List[List[int]] = []
    intent_train_recs: List[Dict[str, Any]] = []
    compiled_train: List[Dict[str, Any]] = []

    for task in train_tasks:
        cf = compile_rich_function_ast(
            ast.parse(task.gt_source).body[0], source_file=task.task_id, module_globals=tuple(tr_fn_ids)
        )
        assert cf is not None
        _, s_ids, l3_rows = encode_dual_program_to_4slot_frames(
            task.gt_source, anchor_bank, device=device, c_l3=c_train_u, fn_to_idx=tr_fn_to_idx, max_beats=6
        )
        for b_i, b in enumerate(cf.beats):
            if l3_rows[b_i] < 0:
                allowed_ops.add(b.op_kind)
                act_nm = [s.name for s in b.active_scope_before]
                fr_nm = b.target_lhs if (b.target_lhs not in act_nm and not b.target_lhs.startswith(("<", "LIT:"))) else None
                tids, _ = tokenize_rich_statement_surface(
                    b.canonical_code, act_nm, indent_level=b.indent_level, max_beat_tokens=spec.max_beat_tokens, target_fresh_name=fr_nm
                )
                lb_slots.append(s_ids[b_i])
                lb_toks.append(tids)

        tgt_2b, tgt_pr = build_canonical_2beat_intent_targets(
            s_ids, anchor_bank, device=device, l3_rows_seq=l3_rows, c_l3=c_train_u
        )
        r_b0 = l3_rows[0] if len(l3_rows) >= 1 else -1
        r_b1 = l3_rows[1] if len(l3_rows) >= 2 else -1
        intent_train_recs.append({
            "zh_variants": task.zh_train_variants,
            "en_variants": task.en_train_variants,
            "target_2beats": tgt_2b,
            "target_primary": tgt_pr,
            "l3_row_beat0": r_b0,
            "l3_row_beat1": r_b1,
        })
        compiled_train.append({
            "task": task,
            "slot_ids": s_ids,
            "l3_rows": l3_rows,
            "canon_beats": tgt_2b,
        })

    # Same closed grammar op registration as `#145` (strictly Val op names, 0 Val labels, 0 IND_* peeking!)
    for vt in val_tasks:
        cf_v = compile_rich_function_ast(
            ast.parse(vt.gt_source).body[0], source_file=vt.task_id, module_globals=tuple(heldout_cart.fn_ids)
        )
        assert cf_v is not None
        for bv in cf_v.beats:
            if bv.arg0_callee not in heldout_cart.fn_ids:
                allowed_ops.add(bv.op_kind)

    _train_rich_nonar_left_brain(left_brain, anchor_bank, lb_slots, lb_toks, device=device, epochs=22, seed=seed)

    t_ie0 = time.time()
    train_bilingual_intent_encoder(
        encoder=intent_encoder,
        anchor_bank=anchor_bank,
        train_specs_records=intent_train_recs,
        train_repo_entries=train_repo_entries,
        c_train_l3=c_train_u,
        device=device,
        stage_a_epochs=16,
        stage_b_epochs=24,
        seed=seed,
    )
    intent_train_sec = round(time.time() - t_ie0, 2)
    print(f"[Stage 3] BilingualIntentFrameEncoder trained in {intent_train_sec}s", flush=True)

    tr_card_embs = intent_encoder.encode_mounted_l3_cards(train_repo_entries, device=device)
    held_card_embs = intent_encoder.encode_mounted_l3_cards(heldout_cart.entries, device=device)

    rng = random.Random(seed)
    rb_records: List[Dict[str, Any]] = []
    with torch.no_grad():
        l1_indices = [idx for idx, it in enumerate(compiled_train) if it["task"].family != "anon_l3_composition"]
        l3_indices = [idx for idx, it in enumerate(compiled_train) if it["task"].family == "anon_l3_composition"]
        zh_beats_cache: Dict[int, torch.Tensor] = {}
        en_beats_cache: Dict[int, torch.Tensor] = {}

        if l1_indices:
            z_l1 = [compiled_train[i]["task"].zh_spec for i in l1_indices]
            e_l1 = [compiled_train[i]["task"].en_spec for i in l1_indices]
            zb_l1 = intent_encoder.encode_all(z_l1, device=device, langs=["zh"] * len(z_l1))["intent_beats"]
            eb_l1 = intent_encoder.encode_all(e_l1, device=device, langs=["en"] * len(e_l1))["intent_beats"]
            for k_i, orig_i in enumerate(l1_indices):
                zh_beats_cache[orig_i] = zb_l1[k_i]
                en_beats_cache[orig_i] = eb_l1[k_i]

        if l3_indices:
            z_l3 = [compiled_train[i]["task"].zh_spec for i in l3_indices]
            e_l3 = [compiled_train[i]["task"].en_spec for i in l3_indices]
            zb_l3 = intent_encoder.encode_all(
                z_l3, device=device, langs=["zh"] * len(z_l3), c_l3=c_train_u, l3_card_embs=tr_card_embs
            )["intent_beats"]
            eb_l3 = intent_encoder.encode_all(
                e_l3, device=device, langs=["en"] * len(e_l3), c_l3=c_train_u, l3_card_embs=tr_card_embs
            )["intent_beats"]
            for k_i, orig_i in enumerate(l3_indices):
                zh_beats_cache[orig_i] = zb_l3[k_i]
                en_beats_cache[orig_i] = eb_l3[k_i]

        for orig_i, item in enumerate(compiled_train):
            task: DualModalitySynthesisTask = item["task"]
            is_l3 = task.family == "anon_l3_composition"
            zh_beats = zh_beats_cache[orig_i]
            en_beats = en_beats_cache[orig_i]
            goal_seq = [encode_rich_callsite_io_beat(x, y, out) for x, y, out in task.prompt_io[:MAX_PROMPT_SHOTS]]
            k_p = len(goal_seq)
            beh_5 = [goal_seq[i % k_p] for i in range(5)]
            beh_e = scanner.rb_beh(to_device_safe(torch.tensor([beh_5], dtype=torch.float32), device))[0]
            exec_states = _trace_dual_task_exec_states(task, helper_sources=(tr_helpers if is_l3 else ()))
            base_rec = {
                "is_l3": is_l3,
                "nl_only_grammar": False,
                "zh_beats": zh_beats,
                "en_beats": en_beats,
                "canon_beats": item["canon_beats"],
                "goal_io": goal_seq,
                "k_shots": k_p,
                "slot_ids": item["slot_ids"],
                "l3_rows": item["l3_rows"],
                "exec_states": exec_states,
                "beh_emb": beh_e,
                "has_repair": False,
            }
            rb_records.append(base_rec)

            for draft_src in _perturb_dual_train_drafts(task, train_tasks, tr_fn_ids, rng):
                obs_d = evaluate_rich_candidate_on_prompt_io(
                    draft_src, task.prompt_io, helper_map=tr_helper_map, allowed_globals=tr_fn_ids
                )
                if obs_d.passed_all_prompt and not obs_d.has_vacuous_branch:
                    continue
                d_frames, _, _ = encode_dual_program_to_4slot_frames(
                    draft_src, anchor_bank, device=device, c_l3=c_train_u, fn_to_idx=tr_fn_to_idx, max_beats=6
                )
                kd = len(obs_d.hop2_beh_seq)
                h2_5 = [obs_d.hop2_beh_seq[i % kd] for i in range(5)]
                h2_e = scanner.rb_beh(to_device_safe(torch.tensor([h2_5], dtype=torch.float32), device))[0]
                rb_records.append({
                    **base_rec,
                    "has_repair": True,
                    "draft_frames": d_frames,
                    "res_feats": obs_d.per_io_features,
                    "hop2_emb": h2_e,
                    "hop2_valid": 1.0 if obs_d.has_valid_t0 else 0.0,
                })

        val_hash_set = {vt.ast_template_hash for vt in val_tasks}
        gram_recs = _build_factorized_grammar_nl_records(
            anchor_bank=anchor_bank,
            train_repo_entries=train_repo_entries,
            c_train_u=c_train_u,
            val_hashes=val_hash_set,
            device=device,
            seed=seed,
        )
        rb_records.extend(gram_recs)

    max_tb = 6
    max_db = 6
    n_rec = len(rb_records)
    zh_b_t = torch.zeros((n_rec, NUM_INTENT_BEATS, 4, 256), dtype=torch.float32, device=device)
    en_b_t = torch.zeros((n_rec, NUM_INTENT_BEATS, 4, 256), dtype=torch.float32, device=device)
    canon_b_t = torch.zeros((n_rec, NUM_INTENT_BEATS, 4, 256), dtype=torch.float32, device=device)
    nl_only_gram_t = torch.zeros((n_rec,), dtype=torch.bool, device=device)
    goal_t = torch.zeros((n_rec, MAX_PROMPT_SHOTS, RICH_IO_FEAT_DIM), dtype=torch.float32, device=device)
    io_m_t = torch.zeros((n_rec, MAX_PROMPT_SHOTS), dtype=torch.bool, device=device)
    slots_t = torch.zeros((n_rec, max_tb, 4), dtype=torch.long, device=device)
    l3_rows_t = torch.full((n_rec, max_tb), -1, dtype=torch.long, device=device)
    t_mask = torch.zeros((n_rec, max_tb), dtype=torch.bool, device=device)
    exec_t = torch.zeros((n_rec, max_tb, 256), dtype=torch.float32, device=device)
    exec_m = torch.zeros((n_rec, max_tb), dtype=torch.bool, device=device)
    has_rep_t = torch.zeros((n_rec,), dtype=torch.bool, device=device)
    is_l3_t = torch.zeros((n_rec,), dtype=torch.bool, device=device)
    d_frames_t = torch.zeros((n_rec, max_db, 4, 256), dtype=torch.float32, device=device)
    d_mask_t = torch.zeros((n_rec, max_db), dtype=torch.bool, device=device)
    res_t = torch.zeros((n_rec, MAX_PROMPT_SHOTS, RESID_PER_IO_DIM), dtype=torch.float32, device=device)
    hop2_t = torch.zeros((n_rec, 256), dtype=torch.float32, device=device)
    hop2_v = torch.zeros((n_rec,), dtype=torch.float32, device=device)
    beh_t = torch.zeros((n_rec, 256), dtype=torch.float32, device=device)

    for i, rec in enumerate(rb_records):
        zh_b_t[i] = rec["zh_beats"]
        en_b_t[i] = rec["en_beats"]
        canon_b_t[i] = rec["canon_beats"]
        nl_only_gram_t[i] = bool(rec.get("nl_only_grammar", False))
        kp = int(rec["k_shots"])
        goal_t[i, :kp] = to_device_safe(torch.tensor(rec["goal_io"][:kp], dtype=torch.float32), device)
        io_m_t[i, :kp] = True
        ln = min(len(rec["slot_ids"]), max_tb)
        slots_t[i, :ln] = to_device_safe(torch.tensor(rec["slot_ids"][:ln], dtype=torch.long), device)
        l3_rows_t[i, :ln] = to_device_safe(torch.tensor(rec["l3_rows"][:ln], dtype=torch.long), device)
        t_mask[i, :ln] = True
        beh_t[i] = rec["beh_emb"]
        is_l3_t[i] = bool(rec["is_l3"])
        if len(rec["exec_states"]) >= ln and ln > 1:
            exec_t[i, 1:ln] = to_device_safe(torch.tensor(rec["exec_states"][: ln - 1], dtype=torch.float32), device)
            exec_m[i, 1:ln] = True
        if rec["has_repair"]:
            has_rep_t[i] = True
            df = rec["draft_frames"]
            dln = min(df.size(0), max_db)
            d_frames_t[i, :dln] = df[:dln]
            d_mask_t[i, :dln] = True
            res_t[i, :kp] = to_device_safe(torch.tensor(rec["res_feats"][:kp], dtype=torch.float32), device)
            hop2_t[i] = rec["hop2_emb"]
            hop2_v[i] = float(rec["hop2_valid"])

    tgt_frames_all = anchor_bank.embed_slot_ids(slots_t).clone()
    l3_pos = l3_rows_t >= 0
    if bool(l3_pos.any()):
        tgt_frames_all[l3_pos, 2, :] = c_train_u[l3_rows_t[l3_pos]]

    right_brain = DualModalityUniversalRightBrain(
        spec=spec,
        io_feat_dim=RICH_IO_FEAT_DIM,
        hidden_dim=256,
        exec_slice_dim=48,
        num_layers=2,
        num_heads=4,
        num_modes=4,
        exec_state_dim=ExecutionStateDeltaSpec().state_summary_dim,
        l1_exec_weight=2.2,
        l3_trunk_grad_scale=0.05,
    ).to(device)

    t_rb0 = time.time()
    rb_epochs = 54
    opt = torch.optim.AdamW(right_brain.parameters(), lr=2.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rb_epochs)
    right_brain.train()

    sub_groups = (
        (torch.nonzero((~has_rep_t) & (~is_l3_t), as_tuple=False).flatten(), False, False),
        (torch.nonzero((~has_rep_t) & is_l3_t, as_tuple=False).flatten(), False, True),
        (torch.nonzero(has_rep_t & (~is_l3_t), as_tuple=False).flatten(), True, False),
        (torch.nonzero(has_rep_t & is_l3_t, as_tuple=False).flatten(), True, True),
    )

    for _ in range(rb_epochs):
        for sub_idx, is_rep_phase, use_l3_bank in sub_groups:
            if sub_idx.numel() == 0:
                continue
            active_c = c_train_u if use_l3_bank else None
            perm = sub_idx[torch.randperm(sub_idx.size(0), device=device)]
            for st_i in range(0, perm.size(0), 64):
                b_idx = perm[st_i : st_i + 64]
                bsz_b = b_idx.size(0)
                tm_b = t_mask[b_idx]
                tf_b = tgt_frames_all[b_idx]
                ts_b = slots_t[b_idx]
                tl3_b = l3_rows_t[b_idx]
                beh_b = beh_t[b_idx] if use_l3_bank else None

                r_lang = torch.rand((bsz_b, 1, 1, 1), device=device)
                noisy_can = safe_unit_sphere(canon_b_t[b_idx] + 0.05 * torch.randn_like(canon_b_t[b_idx]))
                nl_b = torch.where(
                    r_lang < 0.33,
                    zh_b_t[b_idx],
                    torch.where(r_lang < 0.66, en_b_t[b_idx], noisy_can),
                )
                u_draw = torch.rand((bsz_b,), device=device)
                is_gram_b = nl_only_gram_t[b_idx]
                if is_rep_phase:
                    has_io_b = torch.ones((bsz_b,), dtype=torch.bool, device=device)
                    has_nl_b = u_draw >= 0.42
                    rf_b = right_brain.residual_encoder(
                        res_t[b_idx],
                        shot_mask=io_m_t[b_idx],
                        hop2_tx_emb=(hop2_t[b_idx] if use_l3_bank else None),
                        hop2_ty_emb=(hop2_t[b_idx] if use_l3_bank else None),
                        hop2_valid=(hop2_v[b_idx] if use_l3_bank else None),
                        l3_bank=active_c,
                    )
                    h_seq = right_brain.forward_dual_modality_teacher_forced(
                        target_frames=tf_b,
                        target_mask=tm_b,
                        nl_intent_beats=nl_b,
                        has_nl=has_nl_b,
                        goal_io_seq=goal_t[b_idx],
                        io_shot_mask=io_m_t[b_idx],
                        has_io=has_io_b,
                        has_repair_ctx=has_rep_t[b_idx],
                        draft_frames=d_frames_t[b_idx],
                        draft_mask=d_mask_t[b_idx],
                        resid_frame=rf_b,
                        l3_bank=active_c,
                        frozen_beh_emb=beh_b,
                    )
                    h_sem = right_brain.extract_sem_state(
                        h_seq, l3_bank=active_c, resid_frame=rf_b, has_repair_mask=has_rep_t[b_idx]
                    )
                    rf_exp = rf_b.unsqueeze(1).expand_as(tf_b)[tm_b]
                else:
                    has_nl_b = is_gram_b | (u_draw >= 0.28)
                    has_io_b = (~is_gram_b) & ((u_draw < 0.28) | (u_draw >= 0.56))
                    h_seq = right_brain.forward_dual_modality_teacher_forced(
                        target_frames=tf_b,
                        target_mask=tm_b,
                        nl_intent_beats=nl_b,
                        has_nl=has_nl_b,
                        goal_io_seq=goal_t[b_idx],
                        io_shot_mask=io_m_t[b_idx],
                        has_io=has_io_b,
                        l3_bank=active_c,
                        frozen_beh_emb=beh_b,
                    )
                    h_sem = right_brain.extract_sem_state(h_seq, l3_bank=active_c)
                    rf_exp = None

                nl_exp = nl_b.unsqueeze(1).expand(-1, max_tb, -1, -1, -1)[tm_b]
                has_nl_exp = has_nl_b.unsqueeze(1).expand_as(tm_b)[tm_b]
                loss_wta, _ = compute_dual_modality_wta_loss(
                    model=right_brain,
                    h_sem_flat=h_sem[tm_b],
                    target_frames_flat=tf_b[tm_b],
                    target_slot_ids_flat=ts_b[tm_b],
                    anchor_bank=anchor_bank,
                    target_l3_rows_flat=(tl3_b[tm_b] if use_l3_bank else None),
                    c_l3=active_c,
                    is_repair_phase=is_rep_phase,
                    resid_frame_flat=rf_exp,
                    nl_beats_flat=nl_exp,
                    has_nl_flat=has_nl_exp,
                )
                em_b = exec_m[b_idx]
                if bool(em_b.any()):
                    is_l3_beat = (tl3_b[:, 0:1].expand_as(tl3_b) >= 0)[em_b]
                    loss_exec = right_brain.exec_state_head.compute_loss(
                        h_seq[em_b], exec_t[b_idx][em_b], is_l3_beat_flat=is_l3_beat
                    )
                else:
                    loss_exec = loss_wta * 0.0

                loss = loss_wta + loss_exec
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(right_brain.parameters(), 1.0)
                opt.step()
        sched.step()

    right_brain.eval()
    rb_train_sec = round(time.time() - t_rb0, 2)
    print(f"[Stage 4] DualModalityUniversalRightBrain trained on {n_rec} records in {rb_train_sec}s", flush=True)

    synthesizer = DualModalityUniversalSynthesizer(
        intent_encoder=intent_encoder,
        right_brain=right_brain,
        left_brain=left_brain,
        anchor_bank=anchor_bank,
    )
    return {
        "synthesizer": synthesizer,
        "allowed_ops": allowed_ops,
        "scanner": scanner,
        "train_repo_entries": train_repo_entries,
        "heldout_cart": heldout_cart,
        "c_held_u": c_held_u,
        "held_card_embs": held_card_embs,
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "intent_train_sec": intent_train_sec,
        "rb_train_sec": rb_train_sec,
        "heldout_repo_5shot_r1": res_repo["arms"]["Arm_AutoScanner_5Shot"]["func_r1"]["mean"],
    }


# ---------------------------------------------------------------------------
# 6. Unified Multi-Dataset Evaluator (Neural + EnumSearch + KeywordRule)
# ---------------------------------------------------------------------------


def _summarize_arm_records(
    arm_name: str,
    records: Sequence[Dict[str, Any]],
    seed: int,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    syn_v = [1.0 if r["syntax_valid"] else 0.0 for r in records]
    p_v = [1.0 if r["prompt_all_passed"] else 0.0 for r in records]
    u8_v = [1.0 if r["unseen_8of8"] else 0.0 for r in records]
    evl_v = [float(r["prompt_sandbox_evals"]) for r in records]
    fam_u: Dict[str, List[float]] = {}
    fam_p: Dict[str, List[float]] = {}
    for r in records:
        fam_u.setdefault(r["family"], []).append(1.0 if r["unseen_8of8"] else 0.0)
        fam_p.setdefault(r["family"], []).append(1.0 if r["prompt_all_passed"] else 0.0)
    return {
        "arm_name": arm_name,
        "n_tasks": len(records),
        "syntax_valid": bootstrap_mean_ci(syn_v, n_boot=n_boot, seed=seed),
        "prompt_pass_rate": bootstrap_mean_ci(p_v, n_boot=n_boot, seed=seed),
        "unseen_8of8_pass1": bootstrap_mean_ci(u8_v, n_boot=n_boot, seed=seed),
        "mean_prompt_sandbox_evals": round(sum(evl_v) / max(len(evl_v), 1), 3),
        "max_prompt_sandbox_evals": int(max(evl_v) if evl_v else 0),
        "per_family_unseen_8of8": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_u.items())},
        "per_family_prompt_pass": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_p.items())},
        "unseen_vec": u8_v,
        "records": list(records),
    }


def evaluate_all_controls_on_dataset(
    dataset_name: str,
    tasks: Sequence[AuditTask],
    synthesizer: DualModalityUniversalSynthesizer,
    allowed_ops: Set[str],
    device: torch.device,
    c_held_u: torch.Tensor,
    held_entries: Sequence[ScannedFunctionEntry],
    held_card_embs: torch.Tensor,
    rb_beh_frozen: Any,
    seed: int = 42,
) -> Dict[str, Any]:
    held_helpers = [e.executable_source for e in held_entries]
    held_fn_ids = [e.fn_id for e in held_entries]
    arms: Dict[str, Dict[str, Any]] = {}

    # --- A. Enumerative Search Controls (TypedCanonical & RandomLegal) ---
    canon_recs_by_b: Dict[int, List[Dict[str, Any]]] = {b: [] for b in ENUM_BUDGETS_CANONICAL}
    rand_recs_by_b: Dict[int, List[Dict[str, Any]]] = {b: [] for b in ENUM_BUDGETS_RANDOM}

    for task in tasks:
        l3_e = held_entries if task.is_l3 else ()
        h_src = held_helpers if task.is_l3 else ()
        a_glob = held_fn_ids if task.is_l3 else ()

        snaps_c = run_enum_search_curve(
            prompt_io=task.prompt_io,
            budgets=ENUM_BUDGETS_CANONICAL,
            mode="typed_canonical",
            l3_entries=l3_e,
            seed=seed,
            task_salt=task.task_id,
        )
        for b in ENUM_BUDGETS_CANONICAL:
            s = snaps_c[b]
            assert s["evals_used"] <= b
            syn_ok, scp_ok, _ = verify_rich_complete_function(s["final_source"], params=("x", "y"), allowed_globals=a_glob)
            g = grade_strict_on_unseen(s["final_source"], task.gt_source, task.grade_inputs, helper_sources=h_src)
            canon_recs_by_b[b].append({
                "task_id": task.task_id,
                "family": task.family,
                "syntax_valid": syn_ok and scp_ok,
                "final_source": s["final_source"],
                "prompt_sandbox_evals": s["evals_used"],
                "prompt_passed_cases": s["prompt_passed"],
                "prompt_total_cases": len(task.prompt_io),
                "prompt_all_passed": s["all_passed"],
                "unseen_passed_cases": g["passed_cases"],
                "unseen_total_cases": g["total_cases"],
                "unseen_8of8": g["passed_all"],
                "unseen_first_error": g["first_error"],
            })

        snaps_r = run_enum_search_curve(
            prompt_io=task.prompt_io,
            budgets=ENUM_BUDGETS_RANDOM,
            mode="random_legal",
            l3_entries=l3_e,
            seed=seed,
            task_salt=task.task_id,
        )
        for b in ENUM_BUDGETS_RANDOM:
            s = snaps_r[b]
            assert s["evals_used"] <= b
            syn_ok, scp_ok, _ = verify_rich_complete_function(s["final_source"], params=("x", "y"), allowed_globals=a_glob)
            g = grade_strict_on_unseen(s["final_source"], task.gt_source, task.grade_inputs, helper_sources=h_src)
            rand_recs_by_b[b].append({
                "task_id": task.task_id,
                "family": task.family,
                "syntax_valid": syn_ok and scp_ok,
                "final_source": s["final_source"],
                "prompt_sandbox_evals": s["evals_used"],
                "prompt_passed_cases": s["prompt_passed"],
                "prompt_total_cases": len(task.prompt_io),
                "prompt_all_passed": s["all_passed"],
                "unseen_passed_cases": g["passed_cases"],
                "unseen_total_cases": g["total_cases"],
                "unseen_8of8": g["passed_all"],
                "unseen_first_error": g["first_error"],
            })

    for b in ENUM_BUDGETS_CANONICAL:
        anm = f"B_EnumSearch_TypedCanonical@{b}"
        arms[anm] = _summarize_arm_records(anm, canon_recs_by_b[b], seed=seed)
    for b in ENUM_BUDGETS_RANDOM:
        anm = f"B_EnumSearch_RandomLegal@{b}"
        arms[anm] = _summarize_arm_records(anm, rand_recs_by_b[b], seed=seed)

    # --- B. Zero-Parameter Keyword-Rule Controls (ZH / EN x Blind / PromptFilter) ---
    kw_cfgs = (
        ("B_KeywordRule_Blind_ZH", "zh", False),
        ("B_KeywordRule_Blind_EN", "en", False),
        ("B_KeywordRule_PromptFilter_ZH", "zh", True),
        ("B_KeywordRule_PromptFilter_EN", "en", True),
    )
    for anm, lang, use_pf in kw_cfgs:
        recs: List[Dict[str, Any]] = []
        for task in tasks:
            h_src = held_helpers if task.is_l3 else ()
            a_glob = held_fn_ids if task.is_l3 else ()
            nl_txt = task.zh_spec if lang == "zh" else task.en_spec
            r_out = run_keyword_rule_arm(
                nl_spec=nl_txt,
                prompt_io=(task.prompt_io if use_pf else None),
                use_prompt_filter=use_pf,
                max_variants=4,
            )
            syn_ok, scp_ok, _ = verify_rich_complete_function(r_out["final_source"], params=("x", "y"), allowed_globals=a_glob)
            if use_pf:
                p_cnt, p_all = r_out["prompt_passed"], r_out["all_passed"]
            else:
                p_cnt, p_all = _eval_candidate_on_prompt_strict(r_out["final_source"], task.prompt_io, helper_sources=h_src)
            g = grade_strict_on_unseen(r_out["final_source"], task.gt_source, task.grade_inputs, helper_sources=h_src)
            recs.append({
                "task_id": task.task_id,
                "family": task.family,
                "syntax_valid": syn_ok and scp_ok,
                "final_source": r_out["final_source"],
                "prompt_sandbox_evals": r_out["evals_used"],
                "prompt_passed_cases": p_cnt,
                "prompt_total_cases": len(task.prompt_io),
                "prompt_all_passed": p_all,
                "unseen_passed_cases": g["passed_cases"],
                "unseen_total_cases": g["total_cases"],
                "unseen_8of8": g["passed_all"],
                "unseen_first_error": g["first_error"],
            })
        arms[anm] = _summarize_arm_records(anm, recs, seed=seed)

    # --- C. Exact Step-3 Neural Arms (zero-shot on IND_*, parity check on 64-task Bench) ---
    neural_cfgs: Tuple[Tuple[str, Optional[str], bool, int, bool], ...] = (
        ("Arm_B_IO_Only_RepairR3", None, True, 3, True),
        ("Arm_C_NL_Only_Blind_ZH", "zh", False, 0, False),
        ("Arm_C_NL_Only_Blind_EN", "en", False, 0, False),
        ("Arm_D_NL_Plus_IO_RepairR3_ZH", "zh", True, 3, True),
        ("Arm_D_NL_Plus_IO_RepairR3_EN", "en", True, 3, True),
    )
    for anm, nl_lang, pass_io, r_max, use_pf in neural_cfgs:
        recs = []
        for task in tasks:
            mount_l3 = task.is_l3
            h_src = held_helpers if mount_l3 else ()
            a_glob = held_fn_ids if mount_l3 else ()
            nl_arg = (task.zh_spec if nl_lang == "zh" else task.en_spec) if nl_lang is not None else None
            io_arg = task.prompt_io if pass_io else None
            # STRICT ANTI-CHEAT: `task.grade_inputs` NEVER enters `synthesize_dual_modality`!
            res = synthesize_dual_modality(
                synthesizer=synthesizer,
                allowed_ops=allowed_ops,
                device=device,
                nl_spec=nl_arg,
                prompt_io=io_arg,
                max_repair_rounds=r_max,
                use_prompt_filter=use_pf,
                num_candidates_per_round=4,
                max_beats=6,
                c_l3_mounted=(c_held_u if mount_l3 else None),
                l3_entries=(held_entries if mount_l3 else ()),
                l3_card_embs=(held_card_embs if mount_l3 else None),
                rb_beh_frozen=(rb_beh_frozen if mount_l3 else None),
            )
            syn_ok, scp_ok, _ = verify_rich_complete_function(res.final_source, params=("x", "y"), allowed_globals=a_glob)
            p_cnt, p_all = _eval_candidate_on_prompt_strict(res.final_source, task.prompt_io, helper_sources=h_src)
            g = grade_strict_on_unseen(res.final_source, task.gt_source, task.grade_inputs, helper_sources=h_src)
            recs.append({
                "task_id": task.task_id,
                "family": task.family,
                "syntax_valid": syn_ok and scp_ok,
                "final_source": res.final_source,
                "prompt_sandbox_evals": res.total_prompt_sandbox_evals,
                "rounds_used": res.rounds_used,
                "prompt_passed_cases": p_cnt,
                "prompt_total_cases": len(task.prompt_io),
                "prompt_all_passed": p_all,
                "unseen_passed_cases": g["passed_cases"],
                "unseen_total_cases": g["total_cases"],
                "unseen_8of8": g["passed_all"],
                "unseen_first_error": g["first_error"],
            })
        arms[anm] = _summarize_arm_records(anm, recs, seed=seed)

    # --- D. Paired Bootstrap 95% CIs & Crossover Budget B* ---
    deltas = _compute_paired_deltas(arms, seed=seed)
    crossover = _compute_crossover_budget(arms)

    # Clean temporary numpy/list helper vectors before returning JSON-serializable report
    arms_clean = {k: {fk: fv for fk, fv in v.items() if fk != "unseen_vec"} for k, v in arms.items()}

    return {
        "dataset_name": dataset_name,
        "n_tasks": len(tasks),
        "arms": arms_clean,
        "paired_deltas": deltas,
        "crossover_budget_b_star": crossover,
    }


def _compute_paired_deltas(arms: Dict[str, Dict[str, Any]], seed: int) -> Dict[str, Any]:
    def _u(name: str) -> List[float]:
        return arms[name]["unseen_vec"]

    pairs = (
        ("armD_zh_minus_enum_canon_12", "Arm_D_NL_Plus_IO_RepairR3_ZH", "B_EnumSearch_TypedCanonical@12"),
        ("armD_en_minus_enum_canon_12", "Arm_D_NL_Plus_IO_RepairR3_EN", "B_EnumSearch_TypedCanonical@12"),
        ("armD_zh_minus_enum_canon_16", "Arm_D_NL_Plus_IO_RepairR3_ZH", "B_EnumSearch_TypedCanonical@16"),
        ("armD_en_minus_enum_canon_16", "Arm_D_NL_Plus_IO_RepairR3_EN", "B_EnumSearch_TypedCanonical@16"),
        ("armD_zh_minus_enum_rand_16", "Arm_D_NL_Plus_IO_RepairR3_ZH", "B_EnumSearch_RandomLegal@16"),
        ("armD_en_minus_enum_rand_16", "Arm_D_NL_Plus_IO_RepairR3_EN", "B_EnumSearch_RandomLegal@16"),
        ("armD_zh_minus_kw_blind_zh", "Arm_D_NL_Plus_IO_RepairR3_ZH", "B_KeywordRule_Blind_ZH"),
        ("armD_en_minus_kw_blind_en", "Arm_D_NL_Plus_IO_RepairR3_EN", "B_KeywordRule_Blind_EN"),
        ("armD_zh_minus_kw_pf_zh", "Arm_D_NL_Plus_IO_RepairR3_ZH", "B_KeywordRule_PromptFilter_ZH"),
        ("armD_en_minus_kw_pf_en", "Arm_D_NL_Plus_IO_RepairR3_EN", "B_KeywordRule_PromptFilter_EN"),
        ("armC_zh_minus_kw_blind_zh", "Arm_C_NL_Only_Blind_ZH", "B_KeywordRule_Blind_ZH"),
        ("armC_en_minus_kw_blind_en", "Arm_C_NL_Only_Blind_EN", "B_KeywordRule_Blind_EN"),
        ("armD_zh_minus_armB", "Arm_D_NL_Plus_IO_RepairR3_ZH", "Arm_B_IO_Only_RepairR3"),
        ("armD_en_minus_armB", "Arm_D_NL_Plus_IO_RepairR3_EN", "Arm_B_IO_Only_RepairR3"),
    )
    return {
        label: bootstrap_delta_ci(_u(a), _u(b), n_boot=2000, seed=seed)
        for label, a, b in pairs
    }


def _compute_crossover_budget(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    dz = arms["Arm_D_NL_Plus_IO_RepairR3_ZH"]["unseen_8of8_pass1"]["mean"]
    de = arms["Arm_D_NL_Plus_IO_RepairR3_EN"]["unseen_8of8_pass1"]["mean"]
    b_star_zh: Optional[int] = None
    b_star_en: Optional[int] = None
    for b in ENUM_BUDGETS_CANONICAL:
        val = arms[f"B_EnumSearch_TypedCanonical@{b}"]["unseen_8of8_pass1"]["mean"]
        if b_star_zh is None and val >= dz:
            b_star_zh = b
        if b_star_en is None and val >= de:
            b_star_en = b
    return {
        "armD_zh_unseen_8of8": round(dz, 4),
        "armD_zh_mean_evals": arms["Arm_D_NL_Plus_IO_RepairR3_ZH"]["mean_prompt_sandbox_evals"],
        "typed_canon_b_star_vs_armD_zh": b_star_zh,
        "armD_en_unseen_8of8": round(de, 4),
        "armD_en_mean_evals": arms["Arm_D_NL_Plus_IO_RepairR3_EN"]["mean_prompt_sandbox_evals"],
        "typed_canon_b_star_vs_armD_en": b_star_en,
    }


def slice_dataset_report_by_families(
    full_eval: Dict[str, Any],
    allowed_families: Sequence[str],
    dataset_name: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Slice an evaluated report (e.g. `64`-task Step-3) down to `48` L1-only families."""
    fam_set = set(allowed_families)
    arms_sliced: Dict[str, Dict[str, Any]] = {}
    for anm, ad in full_eval["arms"].items():
        sub_recs = [r for r in ad["records"] if r["family"] in fam_set]
        arms_sliced[anm] = _summarize_arm_records(anm, sub_recs, seed=seed)
    deltas = _compute_paired_deltas(arms_sliced, seed=seed)
    crossover = _compute_crossover_budget(arms_sliced)
    arms_clean = {k: {fk: fv for fk, fv in v.items() if fk != "unseen_vec"} for k, v in arms_sliced.items()}
    return {
        "dataset_name": dataset_name,
        "n_tasks": len(next(iter(arms_clean.values()))["records"]),
        "arms": arms_clean,
        "paired_deltas": deltas,
        "crossover_budget_b_star": crossover,
    }


def _check_parity_against_145(eval_64: Dict[str, Any]) -> Dict[str, Any]:
    if not os.path.exists(STEP3_REF_REPORT_PATH):
        return {"ref_found": False}
    with open(STEP3_REF_REPORT_PATH, "r", encoding="utf-8") as f:
        ref = json.load(f)
    out: Dict[str, Any] = {"ref_found": True, "arms": {}}
    for anm in (
        "Arm_B_IO_Only_RepairR3",
        "Arm_C_NL_Only_Blind_ZH",
        "Arm_C_NL_Only_Blind_EN",
        "Arm_D_NL_Plus_IO_RepairR3_ZH",
        "Arm_D_NL_Plus_IO_RepairR3_EN",
    ):
        r_u = ref["arms"][anm]["unseen_8of8_pass1"]["mean"]
        c_u = eval_64["arms"][anm]["unseen_8of8_pass1"]["mean"]
        out["arms"][anm] = {
            "ref_145_unseen": round(r_u, 4),
            "repro_147_unseen": round(c_u, 4),
            "delta_pp": round(100.0 * (c_u - r_u), 2),
        }
    return out


# ---------------------------------------------------------------------------
# 7. Markdown Report Renderer
# ---------------------------------------------------------------------------


def _fmt_pct(ci: Dict[str, Any]) -> str:
    return f"{100.0 * ci['mean']:.2f}% [{100.0 * ci['ci_lo']:.2f}%, {100.0 * ci['ci_hi']:.2f}%]"


def _fmt_pp(ci: Dict[str, Any]) -> str:
    return f"{100.0 * ci['mean']:+.2f}pp [{100.0 * ci['ci_lo']:+.2f}pp, {100.0 * ci['ci_hi']:+.2f}pp]"


def _render_scorecard_table(rep_ds: Dict[str, Any]) -> List[str]:
    arms = rep_ds["arms"]
    order = (
        "B_EnumSearch_TypedCanonical@4",
        "B_EnumSearch_TypedCanonical@8",
        "B_EnumSearch_TypedCanonical@12",
        "B_EnumSearch_TypedCanonical@16",
        "B_EnumSearch_TypedCanonical@32",
        "B_EnumSearch_TypedCanonical@64",
        "B_EnumSearch_TypedCanonical@128",
        "B_EnumSearch_RandomLegal@12",
        "B_EnumSearch_RandomLegal@16",
        "B_EnumSearch_RandomLegal@64",
        "B_EnumSearch_RandomLegal@128",
        "B_KeywordRule_Blind_ZH",
        "B_KeywordRule_Blind_EN",
        "B_KeywordRule_PromptFilter_ZH",
        "B_KeywordRule_PromptFilter_EN",
        "Arm_B_IO_Only_RepairR3",
        "Arm_C_NL_Only_Blind_ZH",
        "Arm_C_NL_Only_Blind_EN",
        "Arm_D_NL_Plus_IO_RepairR3_ZH",
        "Arm_D_NL_Plus_IO_RepairR3_EN",
    )
    lines = [
        f"### `{rep_ds['dataset_name']}` (`N = {rep_ds['n_tasks']}`)",
        "",
        "| Arm | Syntax Valid | Prompt Pass | **Unseen `8/8` Pass@1** | Mean Evals |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for anm in order:
        ad = arms[anm]
        lines.append(
            f"| `{anm}` | {100.0 * ad['syntax_valid']['mean']:.1f}% | "
            f"{100.0 * ad['prompt_pass_rate']['mean']:.1f}% | "
            f"**{_fmt_pct(ad['unseen_8of8_pass1'])}** | "
            f"{ad['mean_prompt_sandbox_evals']:.2f} |"
        )

    xo = rep_ds["crossover_budget_b_star"]
    dlt = rep_ds["paired_deltas"]
    lines.extend([
        "",
        f"- **Crossover `B*` (`TypedCanonical` >= `Arm_D`)**: "
        f"`ZH ({100*xo['armD_zh_unseen_8of8']:.2f}% @ {xo['armD_zh_mean_evals']:.2f} evals) -> B*={xo['typed_canon_b_star_vs_armD_zh']}` | "
        f"`EN ({100*xo['armD_en_unseen_8of8']:.2f}% @ {xo['armD_en_mean_evals']:.2f} evals) -> B*={xo['typed_canon_b_star_vs_armD_en']}`",
        f"- **`Arm_D_ZH - Enum@12`**: `{_fmt_pp(dlt['armD_zh_minus_enum_canon_12'])}` | **`Arm_D_ZH - Enum@16`**: `{_fmt_pp(dlt['armD_zh_minus_enum_canon_16'])}` | **`Arm_D_ZH - Rand@16`**: `{_fmt_pp(dlt['armD_zh_minus_enum_rand_16'])}`",
        f"- **`Arm_D_EN - Enum@12`**: `{_fmt_pp(dlt['armD_en_minus_enum_canon_12'])}` | **`Arm_D_EN - Enum@16`**: `{_fmt_pp(dlt['armD_en_minus_enum_canon_16'])}` | **`Arm_D_EN - Rand@16`**: `{_fmt_pp(dlt['armD_en_minus_enum_rand_16'])}`",
        f"- **`Arm_D_ZH - KeywordRule_Blind_ZH`**: `{_fmt_pp(dlt['armD_zh_minus_kw_blind_zh'])}` | **`Arm_D_ZH - KeywordRule_PF_ZH`**: `{_fmt_pp(dlt['armD_zh_minus_kw_pf_zh'])}`",
        f"- **`Arm_D_EN - KeywordRule_Blind_EN`**: `{_fmt_pp(dlt['armD_en_minus_kw_blind_en'])}` | **`Arm_D_EN - KeywordRule_PF_EN`**: `{_fmt_pp(dlt['armD_en_minus_kw_pf_en'])}`",
        f"- **`Arm_C_ZH - KeywordRule_Blind_ZH`**: `{_fmt_pp(dlt['armC_zh_minus_kw_blind_zh'])}` | **`Arm_C_EN - KeywordRule_Blind_EN`**: `{_fmt_pp(dlt['armC_en_minus_kw_blind_en'])}`",
        f"- **`Arm_D_ZH - Arm_B`**: `{_fmt_pp(dlt['armD_zh_minus_armB'])}` | **`Arm_D_EN - Arm_B`**: `{_fmt_pp(dlt['armD_en_minus_armB'])}`",
        "",
    ])
    return lines


def render_controls_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Anti-Cheat Controls Audit Report (`#147`): Enumerative Search, Keyword Rules & Blind `IND_01..IND_20`",
        "",
        f"- **Device**: `{report['device']}` | **Seed**: `{report['seed']}` | **Wall Time**: `{report['total_elapsed_sec']}s` (`0 CU`, `HF_HUB_OFFLINE=1`)",
        f"- **Train Time**: `intent_encoder={report['intent_train_sec']}s`, `right_brain={report['rb_train_sec']}s` | `heldout_repo_5shot_r1={100*report['heldout_repo_5shot_r1']:.2f}%`",
        "- **Boundary Invariant**: `0` edits & `0` reverse imports in `model/` or `training/`; `0` calls to `grade_inputs` during search/synthesis.",
        "",
        "## 1. `#145` Reproduction Parity Check (`Bench-Step3-DualModality`, `N = 64`)",
        "",
    ]
    par = report["parity_vs_145"]
    if par.get("ref_found"):
        lines.append("| Arm | `#145` Ref | `#147` Repro | Delta |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for anm, pv in par["arms"].items():
            lines.append(f"| `{anm}` | {100*pv['ref_145_unseen']:.2f}% | {100*pv['repro_147_unseen']:.2f}% | {pv['delta_pp']:+.2f}pp |")
        lines.append("")

    ind_aud = report["independent_overlap_audit"]
    lines.extend([
        "## 2. `Independent-Blind-20` (`IND_01..IND_20`) Overlap & Expressibility Audit",
        "",
        f"- **Tasks**: `{ind_aud['n_eval_tasks']}` vs `{ind_aud['n_train_tasks']}` Train tasks",
        f"- **Flat 4-Slot L0 Expressible**: `{ind_aud['flat_4slot_expressible_count']}/{ind_aud['n_eval_tasks']}` (non-flat chained/nested: `{ind_aud['flat_4slot_non_expressible_ids']}`)",
        f"- **L0 `ast_template_hash` Overlap**: `{ind_aud['l0_ast_template_overlap_count']}` ({ind_aud['l0_ast_template_overlap_ids']})",
        f"- **Generic Python AST-Skeleton Overlap**: `{ind_aud['python_ast_skeleton_overlap_count']}` ({ind_aud['python_ast_skeleton_overlap_ids']})",
        f"- **Prompt I/O Fingerprint Overlap**: `{ind_aud['prompt_io_fingerprint_overlap_count']}` | Prompt Input Pair Overlap: `{ind_aud['prompt_input_pair_overlap_count']}` | Grade Input Pair Overlap: `{ind_aud['grade_input_pair_overlap_count']}`",
        "",
        "## 3. Side-by-Side Scorecards",
        "",
    ])
    lines.extend(_render_scorecard_table(report["datasets"]["bench_step3_64"]))
    lines.extend(_render_scorecard_table(report["datasets"]["bench_step3_l1_48"]))
    lines.extend(_render_scorecard_table(report["datasets"]["independent_blind_20"]))

    lines.extend([
        "## 4. Per-Family Breakdown (`Unseen 8/8 Exec Pass@1`)",
        "",
    ])
    for ds_key in ("bench_step3_64", "independent_blind_20"):
        ds = report["datasets"][ds_key]
        fams = sorted(ds["arms"]["Arm_D_NL_Plus_IO_RepairR3_ZH"]["per_family_unseen_8of8"].keys())
        lines.append(f"### `{ds['dataset_name']}`")
        lines.append("")
        lines.append("| Arm | " + " | ".join(f"`{f}`" for f in fams) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in fams) + " |")
        for anm in (
            "B_EnumSearch_TypedCanonical@12",
            "B_EnumSearch_TypedCanonical@16",
            "B_EnumSearch_TypedCanonical@64",
            "B_EnumSearch_TypedCanonical@128",
            "B_KeywordRule_Blind_ZH",
            "B_KeywordRule_Blind_EN",
            "B_KeywordRule_PromptFilter_ZH",
            "B_KeywordRule_PromptFilter_EN",
            "Arm_B_IO_Only_RepairR3",
            "Arm_C_NL_Only_Blind_ZH",
            "Arm_C_NL_Only_Blind_EN",
            "Arm_D_NL_Plus_IO_RepairR3_ZH",
            "Arm_D_NL_Plus_IO_RepairR3_EN",
        ):
            fp = ds["arms"][anm]["per_family_unseen_8of8"]
            lines.append(f"| `{anm}` | " + " | ".join(f"{100*fp.get(f, 0.0):.1f}%" for f in fams) + " |")
        lines.append("")

    lines.extend([
        "## 5. Verbatim `IND_01..IND_20` Results (Zero-Shot Blind Evaluation)",
        "",
    ])
    for item in report["independent_verbatim_20"]:
        lines.extend([
            f"### `{item['task_id']}` (`{item['family']}`, `param_types={item['param_types']}`, `flat_4slot={item['flat_4slot_expressible']}`)",
            f"- **ZH**: {item['zh_spec']}",
            f"- **EN**: {item['en_spec']}",
            f"- **Prompt I/O**: `{item['prompt_io_repr']}`",
            f"- **GT Source**: `{item['gt_source_oneline']}`",
            f"- **Scores (`unseen X/8`, `evals`)**: "
            f"`Arm_D_ZH={item['armD_zh']['score']} (e={item['armD_zh']['evals']})` | "
            f"`Arm_D_EN={item['armD_en']['score']} (e={item['armD_en']['evals']})` | "
            f"`Arm_B={item['armB']['score']} (e={item['armB']['evals']})` | "
            f"`KW_PF_ZH={item['kw_pf_zh']['score']} (e={item['kw_pf_zh']['evals']})` | "
            f"`KW_PF_EN={item['kw_pf_en']['score']} (e={item['kw_pf_en']['evals']})` | "
            f"`Enum@16={item['enum16']['score']} (e={item['enum16']['evals']})`",
            f"  - `Arm_D_ZH`: `{item['armD_zh']['oneline']}`",
            f"  - `Arm_D_EN`: `{item['armD_en']['oneline']}`",
            f"  - `KW_PF_ZH`: `{item['kw_pf_zh']['oneline']}`",
            f"  - `Enum@16`:  `{item['enum16']['oneline']}`",
            "",
        ])
    return "\n".join(lines)


def _oneline(src: str) -> str:
    return " ; ".join(ln.strip() for ln in src.splitlines()[1:] if ln.strip())


def run_controls_audit(
    device: torch.device,
    out_dir: str,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load blind independent tasks FIRST & verify cleanliness
    ind_tasks = load_independent_step3_tasks(INDEPENDENT_TASKS_PATH)
    print(f"[Init] Loaded {len(ind_tasks)} blind independent tasks from {INDEPENDENT_TASKS_PATH}", flush=True)

    # 2. Train exact Step-3 model (NO retraining on IND_*!)
    trained = train_step3_synthesizer_exact(spec=spec, device=device, out_dir=out_dir, seed=seed)
    held_cart = trained["heldout_cart"]
    held_entries = held_cart.entries
    held_fn_ids = list(held_cart.fn_ids)
    train_tasks = trained["train_tasks"]
    val_tasks = trained["val_tasks"]

    # 3. Audit overlap of IND_01..IND_20 against Step-3 Train
    tr_fn_ids = [e.fn_id for e in trained["train_repo_entries"]]
    ind_overlap = audit_overlap_against_train(ind_tasks, train_tasks, tr_fn_ids)
    print(
        f"[Audit] IND_20 vs Train: flat_4slot={ind_overlap['flat_4slot_expressible_count']}/20, "
        f"l0_ast_overlap={ind_overlap['l0_ast_template_overlap_count']}, "
        f"py_skel_overlap={ind_overlap['python_ast_skeleton_overlap_count']}, "
        f"prompt_fp_overlap={ind_overlap['prompt_io_fingerprint_overlap_count']}, "
        f"grade_in_overlap={ind_overlap['grade_input_pair_overlap_count']}",
        flush=True,
    )

    # 4. Evaluate ALL controls + neural arms on Bench-Step3-DualModality (64) and Independent-Blind-20 (20)
    bench_audit_tasks = [convert_dual_task_to_audit_task(vt, held_fn_ids=held_fn_ids) for vt in val_tasks]

    t_eval0 = time.time()
    eval_64 = evaluate_all_controls_on_dataset(
        dataset_name="Bench-Step3-DualModality-64",
        tasks=bench_audit_tasks,
        synthesizer=trained["synthesizer"],
        allowed_ops=trained["allowed_ops"],
        device=device,
        c_held_u=trained["c_held_u"],
        held_entries=held_entries,
        held_card_embs=trained["held_card_embs"],
        rb_beh_frozen=trained["scanner"].rb_beh,
        seed=seed,
    )
    eval_l1_48 = slice_dataset_report_by_families(
        eval_64, allowed_families=L1_ONLY_FAMILIES, dataset_name="Bench-Step3-L1Only-48", seed=seed
    )
    eval_ind_20 = evaluate_all_controls_on_dataset(
        dataset_name="Independent-Blind-20",
        tasks=ind_tasks,
        synthesizer=trained["synthesizer"],
        allowed_ops=trained["allowed_ops"],
        device=device,
        c_held_u=trained["c_held_u"],
        held_entries=held_entries,
        held_card_embs=trained["held_card_embs"],
        rb_beh_frozen=trained["scanner"].rb_beh,
        seed=seed,
    )
    print(f"[Eval] Completed 64-task + 20-task evaluations in {round(time.time() - t_eval0, 2)}s", flush=True)

    # 5. Build verbatim summary for all 20 IND_* tasks
    def _rmap(anm: str) -> Dict[str, Dict[str, Any]]:
        return {r["task_id"]: r for r in eval_ind_20["arms"][anm]["records"]}

    m_dz = _rmap("Arm_D_NL_Plus_IO_RepairR3_ZH")
    m_de = _rmap("Arm_D_NL_Plus_IO_RepairR3_EN")
    m_b = _rmap("Arm_B_IO_Only_RepairR3")
    m_kz = _rmap("B_KeywordRule_PromptFilter_ZH")
    m_ke = _rmap("B_KeywordRule_PromptFilter_EN")
    m_e16 = _rmap("B_EnumSearch_TypedCanonical@16")

    def _pack(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "score": f"{r['unseen_passed_cases']}/{r['unseen_total_cases']}",
            "unseen_8of8": r["unseen_8of8"],
            "evals": r["prompt_sandbox_evals"],
            "oneline": _oneline(r["final_source"]),
        }

    ind_verbatim: List[Dict[str, Any]] = []
    for t in ind_tasks:
        tid = t.task_id
        ind_verbatim.append({
            "task_id": tid,
            "family": t.family,
            "param_types": list(t.param_types),
            "flat_4slot_expressible": t.flat_4slot_expressible,
            "zh_spec": t.zh_spec,
            "en_spec": t.en_spec,
            "prompt_io_repr": "; ".join(f"({x!r}, {y!r}) -> {o!r}" for x, y, o in t.prompt_io),
            "gt_source_oneline": _oneline(t.gt_source),
            "armD_zh": _pack(m_dz[tid]),
            "armD_en": _pack(m_de[tid]),
            "armB": _pack(m_b[tid]),
            "kw_pf_zh": _pack(m_kz[tid]),
            "kw_pf_en": _pack(m_ke[tid]),
            "enum16": _pack(m_e16[tid]),
        })

    parity_145 = _check_parity_against_145(eval_64)
    report: Dict[str, Any] = {
        "task_id": "code_anchor_enum_search_and_independent_nl_controls_147",
        "device": str(device),
        "seed": seed,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "intent_train_sec": trained["intent_train_sec"],
        "rb_train_sec": trained["rb_train_sec"],
        "heldout_repo_5shot_r1": trained["heldout_repo_5shot_r1"],
        "parity_vs_145": parity_145,
        "independent_overlap_audit": ind_overlap,
        "datasets": {
            "bench_step3_64": eval_64,
            "bench_step3_l1_48": eval_l1_48,
            "independent_blind_20": eval_ind_20,
        },
        "independent_verbatim_20": ind_verbatim,
    }

    json_path = os.path.join(out_dir, "controls_audit_report.json")
    md_path = os.path.join(out_dir, "controls_audit_report.md")
    with open(json_path, "w", encoding="utf-8") as fj:
        json.dump(report, fj, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as fm:
        fm.write(render_controls_markdown_report(report))

    print(f"[Done] Saved {json_path} and {md_path} in {report['total_elapsed_sec']}s", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Anti-Cheat Controls Audit Probe (#147)")
    parser.add_argument("--device", type=str, default="cpu", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="code_anchor/probes/results/controls_audit_147",
    )
    args = parser.parse_args()
    device = select_device(args.device)
    print(f"[Controls Audit #147] device={device} seed={args.seed} out_dir={args.out_dir}", flush=True)
    run_controls_audit(device=device, out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
