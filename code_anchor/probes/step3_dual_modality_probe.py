"""Step-3 0-CU Held-Out Bilingual (`ZH` & `EN`) Dual-Modality Synthesis & Repair Probe (`#145`).

Constructs `Bench-Step3-DualModality` (`N = 64` strictly unseen coding tasks across 4 targeted
families, `0` Train/Val AST-template overlap across ALL 64 tasks, `0` Train/Val I/O overlap,
paraphrased passive/inverted Chinese `ZH` + English `EN` descriptions, `2–3` small/ambiguous
prompt I/O examples, and `8` strictly unseen grading inputs) and evaluates 7 controlled arms:

  - `B0_LexicalNearestTrain` (`#080`/`#105` zero-param surface NL lexical nearest-train baseline)
  - `Arm_A_IO_Only_Blind` (Prompt I/O only, Round-0 Top-1 blind, `0` sandbox calls)
  - `Arm_B_IO_Only_RepairR3` (Prompt I/O only + 3-round Prompt-I/O Execute-and-Repair — Step-2A/2B!)
  - `Arm_C_NL_Only_Blind_ZH` (Chinese NL 4-slot Intent Frames ONLY, `0` prompt I/O, Round-0 blind!)
  - `Arm_C_NL_Only_Blind_EN` (English NL 4-slot Intent Frames ONLY, `0` prompt I/O, Round-0 blind!)
  - `Arm_D_NL_Plus_IO_RepairR3_ZH` (Full Dual-Modality Bridge: `ZH` NL + Prompt I/O + `R=3` Repair!)
  - `Arm_D_NL_Plus_IO_RepairR3_EN` (Full Dual-Modality Bridge: `EN` NL + Prompt I/O + `R=3` Repair!)

Outputs:
  - `code_anchor/probes/results/step3_dual_modality_145/step3_report.json`
  - `code_anchor/probes/results/step3_dual_modality_145/step3_report.md`
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.cartridges.repo_cartridge_scanner import (
    RICH_IO_FEAT_DIM,
    MountedRepoCartridge,
    RepoCartridgeScanner,
    ScannedFunctionEntry,
    _canonical_value_repr,
    encode_rich_callsite_io_beat,
)
from code_anchor.l0_ast.rich_type_compiler import (
    L1_RICH_SYM_COUNT,
    RICH_FRESH_SYM_ID,
    RICH_NONE_SYM_ID,
    RICH_OP_TO_ID,
    RICH_SYNTAX_TOKEN_VOCAB,
    RichUniversalSlotAnchorBank,
    assemble_rich_function_source,
    compile_rich_function_ast,
    encode_rich_beat_slot_ids,
    encode_rich_state_summary,
    tokenize_rich_statement_surface,
    verify_rich_complete_function,
)
from code_anchor.probes.exec_repair_loop import (
    RESID_PER_IO_DIM,
    safe_unit_sphere,
)
from code_anchor.probes.nl_io_universal_bridge import (
    MAX_PROMPT_SHOTS,
    NUM_INTENT_BEATS,
    BilingualIntentFrameEncoder,
    BilingualSubwordTokenizer,
    DualModalityUniversalRightBrain,
    DualModalityUniversalSynthesizer,
    build_auto_probed_behavioral_card,
    build_canonical_2beat_intent_targets,
    compute_dual_modality_wta_loss,
    encode_dual_program_to_4slot_frames,
    synthesize_dual_modality,
    train_bilingual_intent_encoder,
)
from code_anchor.probes.step0_code_anchor_probe import set_global_seed
from code_anchor.probes.step2b_rich_repo_probe import (
    _DICT_INT_GRADE,
    _DICT_STR_GRADE,
    _LIST_INT_GRADE,
    _LIST_SLICE_GRADE,
    _STR_INT_GRADE,
    _STR_SEP_GRADE,
    _STR_STR_GRADE,
    _rich_values_equal,
    _train_rich_nonar_left_brain,
    build_and_run_subcheck_2b2_repo_scanner,
    evaluate_rich_candidate_on_prompt_io,
    grade_rich_synthesis_on_unseen,
)
from code_anchor.probes.universal_brain_harness import (
    NonARSimplexCodeLeftBrain,
    bootstrap_delta_ci,
    bootstrap_mean_ci,
    select_device,
    to_device_safe,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, SlotRole, UniversalAnchorSpec
from code_anchor.trace_sandbox.exec_tracer import (
    execute_pure_function,
    trace_function_execution,
)
from model.phase5_v6_reasoning_deltanet import _fp32_guard


# ---------------------------------------------------------------------------
# 1. Step-3 Dual-Modality Task Data Structure & Verification Builder
# ---------------------------------------------------------------------------

STEP3_FAMILIES: Tuple[str, ...] = (
    "ambig_numeric_branch",
    "multi_edit_string",
    "list_loop_and_dict",
    "anon_l3_composition",
)


@dataclass(frozen=True)
class DualModalitySynthesisTask:
    """Single bilingual dual-modality coding task (`ZH` + `EN` + `2–3` Prompt I/O + `8` Unseen Grade)."""

    task_id: str
    family: str
    zh_spec: str
    en_spec: str
    zh_train_variants: Tuple[str, ...]
    en_train_variants: Tuple[str, ...]
    prompt_io: Tuple[Tuple[Any, Any, Any], ...]    # 2..3 visible prompt examples ONLY
    grade_inputs: Tuple[Tuple[Any, Any], ...]      # 8 strictly unseen grading inputs!
    indented_beats: Tuple[Tuple[int, str], ...]
    gt_source: str
    ast_template_hash: str
    l3_callees: Tuple[Tuple[int, str, int], ...] = ()  # ((beat_idx, fn_id, dir_flag), ...)


def _build_verified_dual_task(
    task_id: str,
    family: str,
    zh_variants: Sequence[str],
    en_variants: Sequence[str],
    indented_beats: Sequence[Tuple[int, str]],
    prompt_inputs: Sequence[Tuple[Any, Any]],
    grade_inputs: Sequence[Tuple[Any, Any]],
    helper_sources: Sequence[str] = (),
    allowed_globals: Sequence[str] = (),
    l3_callees: Sequence[Tuple[int, str, int]] = (),
) -> Optional[DualModalitySynthesisTask]:
    assert 2 <= len(prompt_inputs) <= 4, f"Expected 2..4 prompt inputs, got {len(prompt_inputs)}"
    assert len(grade_inputs) == 8, f"Expected 8 unseen grade inputs, got {len(grade_inputs)}"

    src = assemble_rich_function_source(indented_beats, func_name="solve", params=("x", "y"))
    syn_ok, scp_ok, _ = verify_rich_complete_function(src, params=("x", "y"), allowed_globals=allowed_globals)
    if not (syn_ok and scp_ok):
        return None

    cf = compile_rich_function_ast(
        ast.parse(src).body[0], source_file=task_id, module_globals=tuple(allowed_globals)
    )
    if cf is None or len(cf.beats) != len(indented_beats):
        return None

    # Ensure 100% lossless 4-slot compilation (except ASSIGN_CALL_2 whose extra_meta is handled by L3 Slot 3)
    for b in cf.beats:
        if b.base_op != "ASSIGN_CALL_2" and b.extra_meta:
            return None

    prefix = ("\n\n".join(helper_sources) + "\n\n") if helper_sources else ""
    full_src = prefix + src

    prompt_io: List[Tuple[Any, Any, Any]] = []
    for x_i, y_i in prompt_inputs:
        ok, val, _ = execute_pure_function(
            full_src, "solve", args=copy.deepcopy((x_i, y_i)), max_steps=420
        )
        if not ok or val is None:
            return None
        prompt_io.append((copy.deepcopy(x_i), copy.deepcopy(y_i), val))

    grade_outs: List[str] = []
    for x_g, y_g in grade_inputs:
        ok, val_g, _ = execute_pure_function(
            full_src, "solve", args=copy.deepcopy((x_g, y_g)), max_steps=420
        )
        if not ok or val_g is None:
            return None
        grade_outs.append(_canonical_value_repr(val_g))

    if len(set(grade_outs)) < 2:
        return None

    zh_tup = tuple(str(s).strip() for s in zh_variants if str(s).strip())
    en_tup = tuple(str(s).strip() for s in en_variants if str(s).strip())
    assert zh_tup and en_tup

    return DualModalitySynthesisTask(
        task_id=task_id,
        family=family,
        zh_spec=zh_tup[0],
        en_spec=en_tup[0],
        zh_train_variants=zh_tup,
        en_train_variants=en_tup,
        prompt_io=tuple(prompt_io),
        grade_inputs=tuple(copy.deepcopy(grade_inputs)),
        indented_beats=tuple((int(i), str(c)) for i, c in indented_beats),
        gt_source=src,
        ast_template_hash=cf.ast_template_hash,
        l3_callees=tuple(l3_callees),
    )


# ---------------------------------------------------------------------------
# 2. Small / Under-Determined 2-3 Shot Prompt Suites for Held-Out Val Tasks
# ---------------------------------------------------------------------------

_S3_STR_STR_PROMPT3 = (
    ("  Hello World  ", "world"),
    ("  Alpha Beta ", "alpha"),
    ("  data stream ", "none"),
)
_S3_STR_SEP_PROMPT3 = (
    ("  Hello-World  ", "-"),
    ("  Clean text  ", " "),
    ("  key:Val:1 ", ":"),
)
_S3_STR_UNDER_PROMPT2 = (
    ("  hello_world  ", "_"),
    ("  alpha_beta_2 ", "_"),
)
_S3_STR_UNDER_GRADE8 = (
    ("  delta_net_v6 ", "_"),
    ("  anchor_slot ", "_"),
    ("  clean_code  ", "_"),
    ("  no_change ", "-"),
    ("  a_b_c_d  ", "_"),
    ("single", "_"),
    ("  Upper_Case ", "_"),
    ("  two_words  ", "_"),
)
_S3_STR_INT_PROMPT3 = (
    ("  PythonCode  ", 4),
    ("  abcdefg ", 3),
    ("  xy ", 1),
)
_S3_LIST_INT_PROMPT3 = (
    ([1, 5, 2, 8, 4], 4),
    ([10, -2, 6, 3], 5),
    ([2, 2, 7, 1], 2),
)
_S3_LIST_SLICE_PROMPT3 = (
    ([7, 2, 9, 4, 5], 2),
    ([10, 1, 6, 3], 3),
    ([5, -2, 9, 0], 2),
)
_S3_DICT_INT_HIT_ONLY_PROMPT2 = (
    ({"a": 4, "b": 9}, "a"),
    ({"x": 12, "y": -3, "k": 7}, "y"),
)
_S3_DICT_INT_MIX_PROMPT3 = (
    ({"a": 4, "b": 9}, "a"),
    ({"a": 4, "b": 9}, "z"),
    ({"score": 10, "bonus": 5}, "bonus"),
)
_S3_DICT_STR_PROMPT3 = (
    ({"env": "  prod ", "mode": "Fast"}, "env"),
    ({"env": "prod", "mode": "Fast"}, "missing"),
    ({"host": " Local_Host ", "port": "8080"}, "host"),
)


def _find_entry_by_orig_name(
    entries: Sequence[ScannedFunctionEntry],
    orig_name: str,
) -> Optional[ScannedFunctionEntry]:
    for e in entries:
        if e.orig_name == orig_name:
            return e
    return None


def build_bench_step3_dual_modality(
    train_repo_entries: Sequence[ScannedFunctionEntry],
    heldout_cartridge: MountedRepoCartridge,
    seed: int = 42,
) -> Dict[str, Any]:
    """Construct `Bench-Step3-DualModality`: `64` unseen Val tasks + strictly disjoint Train tasks.

    Enforces:
      - `0` AST-template overlap across ALL 64 Val tasks & ALL Train tasks (`#076`).
      - `0` Prompt-I/O overlap AND `0` 8-point functional grading equivalence between Train and Val.
      - Paraphrased passive/inverted `ZH` and `EN` natural-language specs on Held-Out Val (`#080`).
    """
    rng = random.Random(seed)
    held_entries = heldout_cartridge.entries
    held_helpers = list(heldout_cartridge.helper_sources)
    held_fn_ids = list(heldout_cartridge.fn_ids)

    # =========================================================================
    # A. 64 HELD-OUT VAL TASKS (16 per family, paraphrased ZH & EN, 2-3 prompt I/O)
    # =========================================================================
    val_raw_specs: List[
        Tuple[
            str,
            str,
            str,
            str,
            List[Tuple[int, str]],
            Sequence[Tuple[Any, Any]],
            Sequence[Tuple[Any, Any]],
        ]
    ] = [
        # --- Family 1: `ambig_numeric_branch` (16 tasks; small prompt I/O admits multiple formulas!) ---
        (
            "S3_AMB_01",
            "ambig_numeric_branch",
            "先求 x 减去 y 的差值，但返回值上限必须封顶为 10（一旦超出 10 则按 10 返回）。",
            "Cap the difference (x minus y) at an upper ceiling of 10 before returning it.",
            [(0, "t0 = x - y"), (0, "return min(t0, 10)")],
            ((7, 2), (6, 4), (9, 1)),
            ((18, 3), (25, 9), (14, 4), (8, 5), (3, 7), (19, 2), (11, 1), (6, 6)),
        ),
        (
            "S3_AMB_02",
            "ambig_numeric_branch",
            "若 x 与 y 相加之和严格超出 16 则封顶返回 16，未超过时原样返回两数总和。",
            "Return 16 whenever the sum of x and y strictly exceeds 16; otherwise yield their raw sum.",
            [(0, "t0 = x + y"), (0, "if t0 > 16:"), (1, "return 16"), (0, "return t0")],
            ((4, 5), (7, 3), (6, 6)),
            ((12, 9), (10, 10), (8, 8), (5, 7), (15, 4), (3, 2), (11, 6), (0, 9)),
        ),
        (
            "S3_AMB_03",
            "ambig_numeric_branch",
            "从 x 的两倍里扣去 y，若所得差值为负数则按保底值 0 返回。",
            "Subtract y from twice x, clamping any negative outcome up to a minimum floor of 0.",
            [(0, "t0 = x * 2"), (0, "t1 = t0 - y"), (0, "return max(t1, 0)")],
            ((5, 3), (4, 2)),
            ((2, 9), (3, 10), (6, 4), (7, 3), (1, 5), (8, 16), (9, 5), (3, 7)),
        ),
        (
            "S3_AMB_04",
            "ambig_numeric_branch",
            "把 x 与 y 相加求和；只要 x 达到或超过 8，就在该总和之上额外奖励 4。",
            "Add x and y together, granting an extra bonus of 4 provided that x is at least 8.",
            [(0, "t0 = x + y"), (0, "if x >= 8:"), (1, "return t0 + 4"), (0, "return t0")],
            ((2, 5), (4, 3), (6, 1)),
            ((8, 2), (10, 5), (12, 1), (7, 3), (3, 6), (9, 0), (5, 4), (15, 3)),
        ),
        (
            "S3_AMB_05",
            "ambig_numeric_branch",
            "当 x 为偶数（对 2 取模为 0）时先将 x 整除 2 折半再加上 y；若 x 为奇数则直接返回 x 加 y。",
            "Halve x via integer division by 2 before adding y whenever x is even; for odd x, return x plus y.",
            [(0, "t0 = x % 2"), (0, "if t0 == 0:"), (1, "t1 = x // 2"), (1, "return t1 + y"), (0, "return x + y")],
            ((4, 3), (6, 1)),
            ((5, 3), (7, 2), (8, 4), (3, 6), (10, 1), (9, 5), (2, 7), (11, 2)),
        ),
        (
            "S3_AMB_06",
            "ambig_numeric_branch",
            "先计算 x 乘以 y 的积，随后从中扣掉一个 x 并返回。",
            "Deduct x from the product of x and y, returning what remains.",
            [(0, "t0 = x * y"), (0, "return t0 - x")],
            ((3, 2), (4, 2)),
            ((3, 5), (6, 4), (5, 1), (7, 3), (2, 6), (8, 0), (4, 5), (9, 3)),
        ),
        (
            "S3_AMB_07",
            "ambig_numeric_branch",
            "将 x 自乘求平方之后，再把结果与 y 合算相加返回。",
            "Square x by multiplying x with itself, then combine that square plus y.",
            [(0, "t0 = x * x"), (0, "return t0 + y")],
            ((2, 3), (2, 5)),
            ((3, 2), (4, 1), (5, 3), (1, 6), (6, 0), (0, 4), (7, 2), (3, 5)),
        ),
        (
            "S3_AMB_08",
            "ambig_numeric_branch",
            "仅在 x 严格大于 y 时，取超出部分（x 减 y）放大至 3 倍返回；其余情形一律返回 0。",
            "Triple the excess (x minus y) whenever x is strictly greater than y; otherwise fall back to 0.",
            [(0, "if x > y:"), (1, "t0 = x - y"), (1, "return t0 * 3"), (0, "return 0")],
            ((5, 3), (7, 4)),
            ((2, 6), (4, 4), (8, 3), (1, 5), (9, 7), (3, 8), (10, 4), (5, 5)),
        ),
        (
            "S3_AMB_09",
            "ambig_numeric_branch",
            "将 x 与 y 汇总求和后，返回该总和对 10 取模所得的余数。",
            "Take the remainder modulo 10 after summing x and y together.",
            [(0, "t0 = x + y"), (0, "return t0 % 10")],
            ((3, 4), (2, 6), (1, 5)),
            ((7, 8), (9, 6), (12, 11), (5, 5), (14, 9), (4, 3), (18, 7), (6, 4)),
        ),
        (
            "S3_AMB_10",
            "ambig_numeric_branch",
            "若除数 y 严格大于 0 则执行 x 整除 y 返回整数商；一旦 y 不大于 0 则安全返回 -1。",
            "Perform integer floor division of x by y when y is strictly above 0, returning -1 if y is zero or negative.",
            [(0, "if y > 0:"), (1, "return x // y"), (0, "return -1")],
            ((12, 3), (15, 5)),
            ((10, 0), (8, -2), (19, 4), (7, 0), (21, 5), (9, 2), (5, -1), (16, 3)),
        ),
        (
            "S3_AMB_11",
            "ambig_numeric_branch",
            "先求 x 减 y 的绝对距离 abs，并将该绝对差值封顶在上限 8 以内返回。",
            "Measure the absolute distance abs(x minus y), capping that magnitude at an upper ceiling of 8.",
            [(0, "t0 = x - y"), (0, "t1 = abs(t0)"), (0, "return min(t1, 8)")],
            ((6, 2), (5, 2), (7, 4)),
            ((2, 7), (1, 15), (18, 4), (5, 9), (12, 4), (3, 3), (20, 6), (4, 10)),
        ),
        (
            "S3_AMB_12",
            "ambig_numeric_branch",
            "当 x 与 y 相等时直接返回 x 的 4 倍；若两者不等，则退回返回 x 加 y。",
            "Quadruple x (x times 4) whenever x equals y; when they differ, return x plus y instead.",
            [(0, "if x == y:"), (1, "return x * 4"), (0, "return x + y")],
            ((3, 5), (6, 2), (4, 7)),
            ((5, 5), (3, 3), (7, 2), (8, 8), (4, 6), (1, 1), (9, 3), (6, 6)),
        ),
        (
            "S3_AMB_13",
            "ambig_numeric_branch",
            "分别求出 x 的 3 倍与 y 的 2 倍，用前者减去后者并返回差值。",
            "Subtract twice y from three times x and return the weighted difference.",
            [(0, "t0 = x * 3"), (0, "t1 = y * 2"), (0, "return t0 - t1")],
            ((4, 4), (6, 6)),
            ((5, 2), (3, 6), (8, 3), (2, 5), (7, 1), (4, 9), (10, 4), (6, 2)),
        ),
        (
            "S3_AMB_14",
            "ambig_numeric_branch",
            "先把 x 整除 2 取商再与 y 相加，并以 1 作为下限保底（低于 1 时返回 1）。",
            "Add y to the integer quotient of x floor-divided by 2, clamping the result so it is never below 1.",
            [(0, "t0 = x // 2"), (0, "t1 = t0 + y"), (0, "return max(t1, 1)")],
            ((6, 2), (8, 3)),
            ((2, -4), (0, -2), (10, 4), (5, 3), (4, -3), (9, 1), (1, -5), (7, 2)),
        ),
        (
            "S3_AMB_15",
            "ambig_numeric_branch",
            "一旦 x 达到或超过阈值 10 就返回 x 减 y；若 x 未满 10 则改为返回 x 加 y。",
            "Provided x reaches at least 10, subtract y from x; below 10, sum x and y together.",
            [(0, "if x >= 10:"), (1, "return x - y"), (0, "return x + y")],
            ((4, 3), (6, 2), (5, 4)),
            ((10, 3), (14, 5), (12, 4), (8, 3), (3, 7), (16, 6), (9, 2), (11, 8)),
        ),
        (
            "S3_AMB_16",
            "ambig_numeric_branch",
            "若 x 严格小于 y 则返回 y 减 x；反之当 x 不小于 y 时，返回（x 减 y）翻倍乘 2 的值。",
            "Yield y minus x when x is strictly smaller than y; otherwise double the difference (x minus y).",
            [(0, "if x < y:"), (1, "return y - x"), (0, "t0 = x - y"), (0, "return t0 * 2")],
            ((2, 7), (4, 9)),
            ((8, 3), (10, 4), (3, 8), (6, 6), (9, 2), (1, 6), (12, 7), (5, 9)),
        ),

        # --- Family 2: `multi_edit_string` (16 tasks targeting #144 R2B_VA_001/002/003/004!) ---
        (
            "S3_STR_01",
            "multi_edit_string",
            "将 x 首尾空白剔除并转为全小写之后，把内部所有空格悉数替换为下划线 '_' 返回。",
            "After outer spaces are trimmed from x and the text is lowercased, return it with spaces turned into underscores '_'.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.replace(' ', '_')"), (0, "return t2")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
        ),
        (
            "S3_STR_02",
            "multi_edit_string",
            "先裁掉 x 两端空白字符并提升为大写形式，再将其中的空格改写为连字符 '-' 返回。",
            "Trim leading and trailing whitespace on x, promote to uppercase, and convert spaces into hyphens '-'.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "t2 = t1.replace(' ', '-')"), (0, "return t2")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
        ),
        (
            "S3_STR_03",
            "multi_edit_string",
            "抹去 x 头尾空白并转为小写字母后，在末尾直接拼接上后缀字符串 y 返回。",
            "Append suffix y to the end of x once x has been trimmed of outer spaces and converted to lowercase.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "return t1 + y")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
        ),
        (
            "S3_STR_04",
            "multi_edit_string",
            "先剔除 x 的首尾空白再转为全大写，随后将字符串 y 作为前缀拼接在最前端返回。",
            "Prepend prefix y ahead of the uppercased, whitespace-trimmed form of x.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "return y + t1")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
        ),
        (
            "S3_STR_05",
            "multi_edit_string",
            "去除 x 首尾空白并将其中出现的分隔符 y 替换为下划线 '_'，最终以全小写返回。",
            "Return the lowercased string obtained by trimming outer spaces from x and substituting delimiter y with '_'.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(y, '_')"), (0, "return t1.lower()")],
            _S3_STR_SEP_PROMPT3,
            _STR_SEP_GRADE,
        ),
        (
            "S3_STR_06",
            "multi_edit_string",
            "裁掉 x 两端空格并把所有子串 y 彻底剔除（替换为空串 ''），最后转为大写返回。",
            "Strip outer spaces from x, delete every occurrence of substring y, and return the result in uppercase.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(y, '')"), (0, "return t1.upper()")],
            _S3_STR_SEP_PROMPT3,
            _STR_SEP_GRADE,
        ),
        (
            "S3_STR_07",
            "multi_edit_string",
            "将 x 两端空白去除后，把其中的连字符 '-' 悉数换为空格 ' '，再转为小写返回。",
            "Turn hyphens '-' into spaces ' ' inside trimmed x, returning the lowercased text.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.replace('-', ' ')"), (0, "return t1.lower()")],
            _S3_STR_SEP_PROMPT3,
            _STR_SEP_GRADE,
        ),
        (
            "S3_STR_08",
            "multi_edit_string",
            "把 x 去除首尾空白之后，将下划线 '_' 改写为短横线 '-' 并统一转为大写字母返回。",
            "Swap underscores '_' to dashes '-' after trimming x, then return the uppercased string.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.replace('_', '-')"), (0, "return t1.upper()")],
            _S3_STR_UNDER_PROMPT2,
            _S3_STR_UNDER_GRADE8,
        ),
        (
            "S3_STR_09",
            "multi_edit_string",
            "剔除 x 首尾空白后截取开头前 y 个字符的前缀，并以小写形式返回。",
            "Extract the leading y-character prefix of trimmed x and return it in lowercase.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0[:y]"), (0, "return t1.lower()")],
            _S3_STR_INT_PROMPT3,
            _STR_INT_GRADE,
        ),
        (
            "S3_STR_10",
            "multi_edit_string",
            "先裁去 x 两端空白，再从下标 y 起向后截取后缀子串并转为大写返回。",
            "Slice trimmed x from offset y onward and return that suffix in uppercase.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0[y:]"), (0, "return t1.upper()")],
            _S3_STR_INT_PROMPT3,
            _STR_INT_GRADE,
        ),
        (
            "S3_STR_11",
            "multi_edit_string",
            "把 x 去除首尾空白并转为小写；若它恰好以前缀 y 开头则提升为大写返回，否则保留该小写串。",
            "Trim and lowercase x; should it start with prefix y, promote it to uppercase, otherwise keep the lowercase text.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if t1.startswith(y):"), (1, "return t1.upper()"), (0, "return t1")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
        ),
        (
            "S3_STR_12",
            "multi_edit_string",
            "将 x 裁去首尾空白并转为小写后，仅当其中包含子串 y 时把空格替换为下划线 '_'，否则原样返回该小写结果。",
            "Trim and lowercase x; replace spaces with '_' only when y is contained inside it, else return the trimmed lowercase string.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if y in t1:"), (1, "return t1.replace(' ', '_')" if False else "t2 = t1.replace(' ', '_')"), (1, "return t2"), (0, "return t1")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
        ),
        (
            "S3_STR_13",
            "multi_edit_string",
            "忽略大小写与首尾空白：先将 x 去空白并转小写，再统计其中子串 y 出现的频次返回。",
            "After trimming outer spaces and lowercasing x, count how many times substring y occurs.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.count(y)"), (0, "return t2")],
            _S3_STR_SEP_PROMPT3,
            _STR_SEP_GRADE,
        ),
        (
            "S3_STR_14",
            "multi_edit_string",
            "将 x 去除首尾空白并转为小写后，查找子串 y 首次出现的起始下标（未找到返回 -1）。",
            "Locate and return the first index find(y) inside the trimmed, lowercased version of x.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.find(y)"), (0, "return t2")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
        ),
        (
            "S3_STR_15",
            "multi_edit_string",
            "剔除 x 首尾空白后按分隔符 y 进行切分 split，返回切分所得的片段个数 len。",
            "Split trimmed x on separator y and return the number of resulting segments len.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.split(y)"), (0, "return len(t1)")],
            _S3_STR_SEP_PROMPT3,
            _STR_SEP_GRADE,
        ),
        (
            "S3_STR_16",
            "multi_edit_string",
            "先裁掉 x 首尾空白并删去全部空格，再求剩余字符长度 len 加上整数 y 返回。",
            "Remove outer whitespace and all internal spaces from x, then add y to its character length len.",
            [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(' ', '')"), (0, "t2 = len(t1)"), (0, "return t2 + y")],
            _S3_STR_INT_PROMPT3,
            _STR_INT_GRADE,
        ),

        # --- Family 3: `list_loop_and_dict` (16 tasks: 8 bounded `for`-loop/list + 8 `dict` pipelines) ---
        (
            "S3_LDC_01",
            "list_loop_and_dict",
            "遍历整数列表 x，仅将严格大于阈值 y 的元素累加求和并返回总和。",
            "Iterate through list x and accumulate the sum of elements strictly exceeding y.",
            [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0 += t1"), (0, "return t0")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
        ),
        (
            "S3_LDC_02",
            "list_loop_and_dict",
            "逐项扫描列表 x，统计其中数值达到或超过（不小于）y 的元素个数并返回。",
            "Tally how many items in list x are at least as large as y (>= y).",
            [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 >= y:"), (2, "t0 += 1"), (0, "return t0")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
        ),
        (
            "S3_LDC_03",
            "list_loop_and_dict",
            "在列表 x 中逐个排查，把所有严格小于 y 的数值汇总相加返回。",
            "Traverse list x and sum only those elements strictly smaller than y.",
            [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 < y:"), (2, "t0 += t1"), (0, "return t0")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
        ),
        (
            "S3_LDC_04",
            "list_loop_and_dict",
            "按原有顺序遍历列表 x，筛选出所有严格大于 y 的项收集为新列表返回。",
            "Collect and return a list of items from x that strictly exceed y, preserving order.",
            [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0.append(t1)"), (0, "return t0")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
        ),
        (
            "S3_LDC_05",
            "list_loop_and_dict",
            "扫描列表 x 并按原序保留所有不超过 y（小于或等于 y）的元素组成新列表返回。",
            "Filter list x to keep every element less than or equal to y (<= y) in a new list.",
            [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 <= y:"), (2, "t0.append(t1)"), (0, "return t0")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
        ),
        (
            "S3_LDC_06",
            "list_loop_and_dict",
            "先将列表 x 从小到大升序排序，再截取最前面的 y 个最小元素求和返回。",
            "Sort list x ascending, take the prefix of the first y smallest items, and return their sum.",
            [(0, "t0 = sorted(x)"), (0, "t1 = t0[:y]"), (0, "return sum(t1)")],
            _S3_LIST_SLICE_PROMPT3,
            _LIST_SLICE_GRADE,
        ),
        (
            "S3_LDC_07",
            "list_loop_and_dict",
            "把列表 x 升序排列后丢弃前 y 项，对从下标 y 起的剩余后缀元素求和返回。",
            "After sorting list x ascending, drop the first y elements and return the sum of the remaining suffix.",
            [(0, "t0 = sorted(x)"), (0, "t1 = t0[y:]"), (0, "return sum(t1)")],
            _S3_LIST_SLICE_PROMPT3,
            _LIST_SLICE_GRADE,
        ),
        (
            "S3_LDC_08",
            "list_loop_and_dict",
            "求出整数列表 x 的最大值 max 与最小值 min，返回两者的跨度极差（最大值减最小值）。",
            "Compute the numeric span of list x by subtracting min(x) from max(x).",
            [(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "return t0 - t1")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
        ),
        (
            "S3_LDC_09",
            "list_loop_and_dict",
            "在整数字典 x 中读取键 y（若键缺失则以 0 兜底），并将取出的数值翻倍乘 2 返回。",
            "Fetch integer key y from dictionary x defaulting to 0 when absent, then return twice that value.",
            [(0, "t0 = x.get(y, 0)"), (0, "return t0 * 2")],
            _S3_DICT_INT_MIX_PROMPT3,
            _DICT_INT_GRADE,
        ),
        (
            "S3_LDC_10",
            "list_loop_and_dict",
            "从字典 x 查询键 y 的整数值（不存在时默认 0），再加上字典 x 当前的总键数 len(x) 返回。",
            "Look up key y in dict x with default 0 and add the dictionary key count len(x).",
            [(0, "t0 = x.get(y, 0)"), (0, "t1 = len(x)"), (0, "return t0 + t1")],
            _S3_DICT_INT_MIX_PROMPT3,
            _DICT_INT_GRADE,
        ),
        (
            "S3_LDC_11",
            "list_loop_and_dict",
            "检查键 y 是否存在于映射表 x 内：存在则返回对应值 x[y]，缺失时默认返回 -1。",
            "Should key y exist in dictionary x, return x[y]; otherwise fall back to -1.",
            [(0, "if y in x:"), (1, "return x[y]"), (0, "return -1")],
            _S3_DICT_INT_HIT_ONLY_PROMPT2,
            _DICT_INT_GRADE,
        ),
        (
            "S3_LDC_12",
            "list_loop_and_dict",
            "若键 y 在字典 x 中存在则取出 x[y] 返回；一旦键 y 缺失，必须以 -2 兜底返回。",
            "Return x[y] if key y is present in mapping x, falling back specifically to -2 when y is missing.",
            [(0, "if y in x:"), (1, "return x[y]"), (0, "return -2")],
            _S3_DICT_INT_HIT_ONLY_PROMPT2,
            _DICT_INT_GRADE,
        ),
        (
            "S3_LDC_13",
            "list_loop_and_dict",
            "从字符串字典 x 中读取键 y（缺失时默认空串 ''），剔除首尾空白后转为全大写返回。",
            "Look up string key y in dict x with empty-string fallback '', trim outer spaces, and uppercase it.",
            [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "return t1.upper()")],
            _S3_DICT_STR_PROMPT3,
            _DICT_STR_GRADE,
        ),
        (
            "S3_LDC_14",
            "list_loop_and_dict",
            "在字符串映射 x 中查询键 y（缺失默认 ''），去除两端空白字符后转为全小写返回。",
            "Fetch key y from string dictionary x defaulting to '', trim whitespace, and return in lowercase.",
            [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "return t1.lower()")],
            _S3_DICT_STR_PROMPT3,
            _DICT_STR_GRADE,
        ),
        (
            "S3_LDC_15",
            "list_loop_and_dict",
            "先拷贝字典 x 的副本 copy，在副本中将键 y 设为 0，随后返回更新后字典的总键数 len。",
            "Clone dictionary x via copy(), assign 0 to key y, and return the resulting dictionary size len.",
            [(0, "t0 = x.copy()"), (0, "t0[y] = 0"), (0, "return len(t0)")],
            _S3_DICT_INT_HIT_ONLY_PROMPT2,
            _DICT_INT_GRADE,
        ),
        (
            "S3_LDC_16",
            "list_loop_and_dict",
            "若键 y 存在于字符串字典 x 内，则返回去除首尾空白后的 x[y]；若不存在则直接返回键名 y 本身。",
            "When key y is found in string dict x, return trimmed x[y]; if absent, return the key string y itself.",
            [(0, "if y in x:"), (1, "t0 = x[y]"), (1, "return t0.strip()"), (0, "return y")],
            _S3_DICT_STR_PROMPT3,
            _DICT_STR_GRADE,
        ),
    ]

    val_tasks: List[DualModalitySynthesisTask] = []
    val_hashes: Set[str] = set()
    val_io_fps: Set[str] = set()

    for tid, fam, zh_s, en_s, beats, p_in, g_in in val_raw_specs:
        t_obj = _build_verified_dual_task(tid, fam, (zh_s,), (en_s,), beats, p_in, g_in)
        assert t_obj is not None, f"Failed building Held-Out Val task {tid}: {beats}"
        val_tasks.append(t_obj)
        val_hashes.add(t_obj.ast_template_hash)
        val_io_fps.add(repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io]))

    # --- Family 4: `anon_l3_composition` (16 unseen tasks: 6 2-hop nested L3 + 10 multi-step L3+L1!) ---
    # Locate anonymized fn_01..fn_24 handles strictly to construct Ground Truth test cases;
    # the NL descriptions NEVER mention orig_name AND NEVER mention fn_01..fn_24!
    e_norm_hdr = _find_entry_by_orig_name(held_entries, "normalize_header_pair")
    e_strip_rep = _find_entry_by_orig_name(held_entries, "strip_and_replace_sep")
    e_pref_low = _find_entry_by_orig_name(held_entries, "slice_prefix_lower")
    e_suf_up = _find_entry_by_orig_name(held_entries, "slice_suffix_upper")
    e_sum_abv = _find_entry_by_orig_name(held_entries, "sum_elements_above")
    e_cnt_ge = _find_entry_by_orig_name(held_entries, "count_elements_at_least")
    e_flt_abv = _find_entry_by_orig_name(held_entries, "filter_sorted_above")
    e_tail_sum = _find_entry_by_orig_name(held_entries, "sorted_tail_sum")
    e_lkp_trip = _find_entry_by_orig_name(held_entries, "lookup_scaled_triple")
    e_lkp_sz = _find_entry_by_orig_name(held_entries, "lookup_plus_size")
    e_lkp_up = _find_entry_by_orig_name(held_entries, "lookup_clean_upper")
    e_quad_fee = _find_entry_by_orig_name(held_entries, "asym_quad_minus_fee")
    e_trip_clp = _find_entry_by_orig_name(held_entries, "asym_triple_diff_clamp")
    e_bisect_l = _find_entry_by_orig_name(held_entries, "bisect_left")
    e_bisect_r = _find_entry_by_orig_name(held_entries, "bisect_right")
    e_capwords = _find_entry_by_orig_name(held_entries, "capwords")

    assert all(
        e is not None
        for e in (
            e_norm_hdr, e_strip_rep, e_pref_low, e_suf_up, e_sum_abv, e_cnt_ge,
            e_flt_abv, e_tail_sum, e_lkp_trip, e_lkp_sz, e_lkp_up, e_quad_fee,
            e_trip_clp, e_bisect_l, e_bisect_r, e_capwords,
        )
    ), "Expected all target held-out repo functions to be discovered by RepoCartridgeScanner"
    assert (
        e_norm_hdr and e_strip_rep and e_pref_low and e_suf_up and e_sum_abv and e_cnt_ge
        and e_flt_abv and e_tail_sum and e_lkp_trip and e_lkp_sz and e_lkp_up and e_quad_fee
        and e_trip_clp and e_bisect_l and e_bisect_r and e_capwords
    )

    _SORTED_LIST_PROMPT3 = (([1, 3, 5, 7, 9], 5), ([2, 4, 6, 8], 3), ([1, 2, 2, 6], 2))
    _SORTED_LIST_GRADE8 = (
        ([1, 4, 7, 10], 4), ([2, 5, 8, 11, 14], 9), ([3, 3, 6, 9], 3), ([1, 2, 3], 0),
        ([5, 10, 15], 20), ([2, 6, 10, 14], 6), ([1, 5, 9, 13], 7), ([4, 8, 12], 8),
    )
    _INT_PAIR_PROMPT3 = ((6, 2), (5, 3), (8, 4))
    _INT_PAIR_GRADE8 = ((7, 2), (4, 9), (10, 3), (3, 8), (9, 5), (2, 6), (11, 4), (6, 7))

    l3_val_specs: List[
        Tuple[
            str,
            str,
            str,
            List[Tuple[int, str]],
            Sequence[Tuple[Any, Any]],
            Sequence[Tuple[Any, Any]],
            Tuple[Tuple[int, str, int], ...],
        ]
    ] = [
        # --- 6 Genuine 2-Hop Nested L3 Pipelines (`fn_b(fn_a(...))` + return op) ---
        (
            "S3_L3C_01",
            "先调用仓库中筛选并升序排列严格大于 y 元素的列表辅助函数处理 (x, y)，再将所得列表与 y 传入统计不小于阈值项数的辅助函数，最后把计数加 1 返回。",
            "First filter and sort elements of x strictly above y via the mounted list-filter helper, then pass that list and y into the helper counting items at least as large as the bound, returning the count plus 1.",
            [(0, f"t0 = {e_flt_abv.fn_id}(x, y)"), (0, f"t1 = {e_cnt_ge.fn_id}(t0, y)"), (0, "return t1 + 1")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
            ((0, e_flt_abv.fn_id, 0), (1, e_cnt_ge.fn_id, 0)),
        ),
        (
            "S3_L3C_02",
            "先调用将字符串 x 去空白转小写并把分隔符 y 替换为 '_' 的仓库辅助函数，再把所得字符串与前缀 y 送入转大写下划线并加前缀的辅助函数，最后转为全小写返回。",
            "First normalize x by trimming, lowercasing, and replacing separator y with '_' via the separator helper, then pass that string and prefix y to the header-prefix helper, returning the result in lowercase.",
            [(0, f"t0 = {e_strip_rep.fn_id}(x, y)"), (0, f"t1 = {e_norm_hdr.fn_id}(t0, y)"), (0, "return t1.lower()")],
            _S3_STR_SEP_PROMPT3,
            _STR_SEP_GRADE,
            ((0, e_strip_rep.fn_id, 0), (1, e_norm_hdr.fn_id, 0)),
        ),
        (
            "S3_L3C_03",
            "先用将标题 x 转大写下划线并拼接前缀 y 的仓库辅助函数处理 (x, y)，再把结果与分隔符 y 交给按分隔符切分并将各词首字母大写拼接的辅助函数，最后去除首尾空白返回。",
            "Prefix y onto uppercase snake-case x via the header helper, pass that string and delimiter y into the word-capitalizing join helper, and strip outer spaces.",
            [(0, f"t0 = {e_norm_hdr.fn_id}(x, y)"), (0, f"t1 = {e_capwords.fn_id}(t0, y)"), (0, "return t1.strip()")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
            ((0, e_norm_hdr.fn_id, 0), (1, e_capwords.fn_id, 0)),
        ),
        (
            "S3_L3C_04",
            "先调用累加列表中严格大于 y 元素总和的辅助函数处理 (x, y)，再将该总和与 y 传入计算 4 倍首参减去次参的算术辅助函数，最后加 1 返回。",
            "Sum elements of list x strictly greater than y via the list-sum helper, feed that sum and y into the 4*first minus second arithmetic helper, and return the result plus 1.",
            [(0, f"t0 = {e_sum_abv.fn_id}(x, y)"), (0, f"t1 = {e_quad_fee.fn_id}(t0, y)"), (0, "return t1 + 1")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
            ((0, e_sum_abv.fn_id, 0), (1, e_quad_fee.fn_id, 0)),
        ),
        (
            "S3_L3C_05",
            "先调用 4 倍 x 减 y 的仓库算术辅助函数，再把所得结果与 y 送入计算 3 倍首参减 2 倍次参且以 0 保底的辅助函数，最后翻倍乘 2 返回。",
            "Invoke the 4*x minus y helper first, pass its output and y to the non-negative max(3*first - 2*second, 0) helper, and return twice that value.",
            [(0, f"t0 = {e_quad_fee.fn_id}(x, y)"), (0, f"t1 = {e_trip_clp.fn_id}(t0, y)"), (0, "return t1 * 2")],
            _INT_PAIR_PROMPT3,
            _INT_PAIR_GRADE8,
            ((0, e_quad_fee.fn_id, 0), (1, e_trip_clp.fn_id, 0)),
        ),
        (
            "S3_L3C_06",
            "先在有序列表 x 中调用二分查找目标 y 右侧插入下标的仓库辅助函数，再将该下标与 y 传入计算 4 倍首参减去次参的算术辅助函数，最后加 1 返回。",
            "Find the right binary-search insertion index of y in sorted list x via the right-bisect helper, pass that index and y to the 4*first minus second helper, and return the result plus 1.",
            [(0, f"t0 = {e_bisect_r.fn_id}(x, y)"), (0, f"t1 = {e_quad_fee.fn_id}(t0, y)"), (0, "return t1 + 1")],
            _SORTED_LIST_PROMPT3,
            _SORTED_LIST_GRADE8,
            ((0, e_bisect_r.fn_id, 0), (1, e_quad_fee.fn_id, 0)),
        ),

        # --- 10 Multi-Step L3 + L1 Pipelines (str, list, dict, int, stdlib, & reversed (y, x)!) ---
        (
            "S3_L3C_07",
            "调用将标题 x 去空白转大写下划线并拼接前缀 y 的仓库辅助函数处理 (x, y)，再把返回串转为全小写返回。",
            "Call the mounted helper that normalizes x to uppercase snake-case prefixed by y on (x, y), returning the lowercased output.",
            [(0, f"t0 = {e_norm_hdr.fn_id}(x, y)"), (0, "return t0.lower()")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
            ((0, e_norm_hdr.fn_id, 0),),
        ),
        (
            "S3_L3C_08",
            "以反向参数顺序 (y, x) 调用将标题转大写下划线并加前缀的仓库辅助函数（以 y 为标题、x 为前缀），最后转为全小写返回。",
            "Invoke the prefix-plus-uppercase-snake-case helper with swapped arguments (y, x) so x prefixes normalized y, then lowercase the result.",
            [(0, f"t0 = {e_norm_hdr.fn_id}(y, x)"), (0, "return t0.lower()")],
            _S3_STR_STR_PROMPT3,
            _STR_STR_GRADE,
            ((0, e_norm_hdr.fn_id, 1),),
        ),
        (
            "S3_L3C_09",
            "调用将字符串 x 去空白转小写并把分隔符 y 替换为下划线 '_' 的仓库辅助函数，再将所得结果提升为全大写返回。",
            "Apply the mounted helper that trims x, lowercases it, and replaces separator y with '_', then return its uppercased form.",
            [(0, f"t0 = {e_strip_rep.fn_id}(x, y)"), (0, "return t0.upper()")],
            _S3_STR_SEP_PROMPT3,
            _STR_SEP_GRADE,
        # tuple l3_callees
            ((0, e_strip_rep.fn_id, 0),),
        ),
        (
            "S3_L3C_10",
            "在字符串字典 x 中调用查找键 y（缺失默认 'MISSING'）并去空白转大写的仓库辅助函数，随后将返回串转为全小写。",
            "Use the mounted string-dictionary lookup helper (default 'MISSING' trimmed uppercase) on (x, y), returning the result in lowercase.",
            [(0, f"t0 = {e_lkp_up.fn_id}(x, y)"), (0, "return t0.lower()")],
            _S3_DICT_STR_PROMPT3,
            _DICT_STR_GRADE,
            ((0, e_lkp_up.fn_id, 0),),
        ),
        (
            "S3_L3C_11",
            "调用在整数字典 x 中查询键 y（默认 0）并放大 3 倍的仓库辅助函数，在所得结果上加 1 返回。",
            "Call the dictionary lookup-and-triple helper (default 0 times 3) on (x, y) and add 1 to its output.",
            [(0, f"t0 = {e_lkp_trip.fn_id}(x, y)"), (0, "return t0 + 1")],
            _S3_DICT_INT_MIX_PROMPT3,
            _DICT_INT_GRADE,
            ((0, e_lkp_trip.fn_id, 0),),
        ),
        (
            "S3_L3C_12",
            "调用在字典 x 中查找键 y 加上总键数（缺失返回 -5）的仓库辅助函数，将返回值翻倍乘 2 后返回。",
            "Run the mounted dictionary helper that adds table size len to x[y] (or -5 when absent), then double that value times 2.",
            [(0, f"t0 = {e_lkp_sz.fn_id}(x, y)"), (0, "return t0 * 2")],
            _S3_DICT_INT_MIX_PROMPT3,
            _DICT_INT_GRADE,
            ((0, e_lkp_sz.fn_id, 0),),
        ),
        (
            "S3_L3C_13",
            "调用对列表 x 升序排序并从下标 y 起对后缀求和的仓库辅助函数，把所得总和减去 1 返回。",
            "Invoke the helper that sorts list x ascending and sums elements from index y onward, returning that sum minus 1.",
            [(0, f"t0 = {e_tail_sum.fn_id}(x, y)"), (0, "return t0 - 1")],
            _S3_LIST_SLICE_PROMPT3,
            _LIST_SLICE_GRADE,
            ((0, e_tail_sum.fn_id, 0),),
        ),
        (
            "S3_L3C_14",
            "调用筛选并升序排列列表 x 中严格大于 y 元素的仓库辅助函数，求出返回列表的长度 len 并加 1 返回。",
            "Filter and sort values of x strictly greater than y via the mounted list-filter helper, then return len of that filtered list plus 1.",
            [(0, f"t0 = {e_flt_abv.fn_id}(x, y)"), (0, "t1 = len(t0)"), (0, "return t1 + 1")],
            _S3_LIST_INT_PROMPT3,
            _LIST_INT_GRADE,
            ((0, e_flt_abv.fn_id, 0),),
        ),
        (
            "S3_L3C_15",
            "在有序列表 x 中调用二分查找目标 y 左侧插入下标的仓库辅助函数，将所得下标翻倍乘 2 返回。",
            "Use the binary-search left insertion index helper on sorted list x and target y, returning twice the index.",
            [(0, f"t0 = {e_bisect_l.fn_id}(x, y)"), (0, "return t0 * 2")],
            _SORTED_LIST_PROMPT3,
            _SORTED_LIST_GRADE8,
            ((0, e_bisect_l.fn_id, 0),),
        ),
        (
            "S3_L3C_16",
            "以反向参数 (y, x) 调用计算 4 倍首参减去次参的仓库算术辅助函数（即 4 倍 y 减 x），并在结果上加 1 返回。",
            "Call the 4*first minus second arithmetic helper with reversed arguments (y, x) to compute 4*y minus x, then add 1.",
            [(0, f"t0 = {e_quad_fee.fn_id}(y, x)"), (0, "return t0 + 1")],
            _INT_PAIR_PROMPT3,
            _INT_PAIR_GRADE8,
            ((0, e_quad_fee.fn_id, 1),),
        ),
    ]

    for tid, zh_s, en_s, beats, p_in, g_in, l3_c in l3_val_specs:
        t_obj = _build_verified_dual_task(
            tid,
            "anon_l3_composition",
            (zh_s,),
            (en_s,),
            beats,
            p_in,
            g_in,
            helper_sources=held_helpers,
            allowed_globals=held_fn_ids,
            l3_callees=l3_c,
        )
        assert t_obj is not None, f"Failed building Held-Out L3 Val task {tid}: {beats}"
        val_tasks.append(t_obj)
        val_hashes.add(t_obj.ast_template_hash)
        val_io_fps.add(repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io]))

    assert len(val_tasks) == 64, f"Expected 64 Val tasks, got {len(val_tasks)}"

    # =========================================================================
    # B. STRICTLY TEMPLATE-DISJOINT & I/O-DISJOINT COMPOSITIONAL TRAIN TASKS
    # =========================================================================
    tr_int_pools = (
        ((5, 2), (8, 3), (4, 4)),
        ((9, 4), (6, 1), (3, 5)),
        ((11, 3), (7, 7), (2, 4)),
    )
    tr_int_grade = ((14, 3), (19, 5), (6, 2), (3, 8), (10, 4), (8, 8), (15, 6), (1, 5))

    tr_str_str_pools = (
        (("   Alpha World ", "alpha"), ("  Beta Code ", "code"), ("  Fast Loop ", "fast")),
        (("  Model Core  ", "core"), ("  Pure Func ", "miss"), ("   Clean AST ", "clean")),
    )
    tr_str_sep_pools = (
        (("  foo-bar  ", "-"), ("  red blue ", " "), ("  p:q:r ", ":")),
        (("  cat-dog-1 ", "-"), ("  big tree  ", " "), ("  m:n ", ":")),
    )
    tr_str_under_pools = (
        (("  foo_bar  ", "_"), ("  one_two_3 ", "_"), ("  x_y ", "_")),
        (("  cat_dog  ", "_"), ("  red_blue ", "_"), ("  p_q_r ", "_")),
    )
    tr_str_int_pools = (
        (("  LambdaCalc ", 3), ("  abcdefgh ", 4), ("  uv ", 1)),
        (("  MatrixNorm ", 4), ("  qwertyui ", 2), ("  ab ", 1)),
    )
    tr_list_int_pools = (
        (([2, 6, 1, 9, 3], 4), ([8, -3, 5, 2], 4), ([-5, -2, 1, 4], 0)),
        (([4, 7, 2, 10, 1], 5), ([9, -1, 4, 6], 5), ([-3, 0, 2, 5], 1)),
    )
    tr_list_slice_pools = (
        (([6, 1, 8, 3, 4], 2), ([9, 2, 5, 4], 3), ([4, -1, 8, 2], 2)),
        (([9, 3, 7, 2, 5], 3), ([8, 1, 4, 6], 2), ([7, -2, 6, 1], 2)),
    )
    tr_dict_int_pools = (
        (({"a": 3, "b": 8}, "a"), ({"a": 3, "b": 8}, "w"), ({"k": 7, "m": 4}, "m")),
        (({"p": 5, "q": 11}, "q"), ({"p": 5, "q": 11}, "z"), ({"u": 8, "v": 2}, "u")),
    )
    tr_dict_str_pools = (
        (({"app": "  web ", "env": "Dev"}, "app"), ({"app": "web"}, "none"), ({"id": " Node_1 ", "ip": "10"}, "id")),
        (({"svc": "  api ", "reg": "US"}, "svc"), ({"svc": "api"}, "miss"), ({"db": " Pg_Sql ", "p": "54"}, "db")),
    )

    train_candidates: List[
        Tuple[
            str,
            Tuple[str, ...],
            Tuple[str, ...],
            List[Tuple[int, str]],
            Sequence[Tuple[Any, Any]],
            Sequence[Tuple[Any, Any]],
        ]
    ] = []

    # --- Train Family 1: `ambig_numeric_branch` (off-diagonal compositional pairs, 0 hash overlap!) ---
    for p_num in tr_int_pools:
        train_candidates.extend([
            (
                "ambig_numeric_branch",
                ("求 x 加 y 的和，但结果上限不超过 10。", "将 x 与 y 相加，封顶在 10。"),
                ("Sum x and y, capped at at most 10.", "Return x plus y with upper limit 10."),
                [(0, "t0 = x + y"), (0, "return min(t0, 10)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("计算 x 减 y，结果最高不超过 16。", "求 x 减 y 的差并以 16 封顶。"),
                ("Compute x minus y with upper limit 16.", "Return min of x minus y and 16."),
                [(0, "t0 = x - y"), (0, "return min(t0, 16)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 加 y，若大于 10 则返回 10，否则返回该和。", "x 加 y 超过 10 时返回 10。"),
                ("Add x and y; if greater than 10 return 10, else return the sum.", "If x + y > 10 return 10 else x + y."),
                [(0, "t0 = x + y"), (0, "if t0 > 10:"), (1, "return 10"), (0, "return t0")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 减 y，若大于 16 则返回 16，否则返回差值。",),
                ("Compute x minus y; if above 16 return 16, else return the difference.",),
                [(0, "t0 = x - y"), (0, "if t0 > 16:"), (1, "return 16"), (0, "return t0")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("计算 x 的 3 倍减去 y，结果不小于 0。", "3 倍 x 减 y，负数按 0 保底。"),
                ("Compute 3 times x minus y, clamped at floor 0.", "Three times x minus y, at least 0."),
                [(0, "t0 = x * 3"), (0, "t1 = t0 - y"), (0, "return max(t1, 0)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("计算 x 的两倍加上 y，下限不低于 0。",),
                ("Compute twice x plus y, clamped at minimum 0.",),
                [(0, "t0 = x * 2"), (0, "t1 = t0 + y"), (0, "return max(t1, 0)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 加 y；若 x 不小于 6 则额外加 4。", "x 加 y，当 x >= 6 时再加 4。"),
                ("Sum x and y; if x is at least 6 add 4.", "Add 4 to x + y when x >= 6."),
                [(0, "t0 = x + y"), (0, "if x >= 6:"), (1, "return t0 + 4"), (0, "return t0")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 加 y；当 x 不小于 8 时额外加 2。",),
                ("Sum x and y; when x >= 8 add 2.",),
                [(0, "t0 = x + y"), (0, "if x >= 8:"), (1, "return t0 + 2"), (0, "return t0")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("若 x 为偶数则返回 x 整除 2 加 y，否则返回 x 减 y。",),
                ("If x is even return x // 2 plus y, otherwise return x minus y.",),
                [(0, "t0 = x % 2"), (0, "if t0 == 0:"), (1, "t1 = x // 2"), (1, "return t1 + y"), (0, "return x - y")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("若 x 为偶数则返回 x 整除 2 减 y，否则返回 x 加 y。",),
                ("If x is even return x // 2 minus y, else return x plus y.",),
                [(0, "t0 = x % 2"), (0, "if t0 == 0:"), (1, "t1 = x // 2"), (1, "return t1 - y"), (0, "return x + y")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 乘以 y 的积再减去 1。", "x 与 y 相乘后减 1 返回。"),
                ("Multiply x by y and subtract 1.", "Product of x and y minus 1."),
                [(0, "t0 = x * y"), (0, "return t0 - 1")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 的平方再减去 y 返回。", "x 自乘平方后扣除 y。"),
                ("Square x and subtract y.", "Compute x times x minus y."),
                [(0, "t0 = x * x"), (0, "t1 = t0 - y"), (0, "return t1")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 的两倍再加上 y 返回。",),
                ("Double x and add y.",),
                [(0, "t0 = x * 2"), (0, "return t0 + y")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("当 x 大于 y 时返回（x 减 y）的 2 倍，否则返回 0。",),
                ("If x > y return twice (x minus y), else return 0.",),
                [(0, "if x > y:"), (1, "t0 = x - y"), (1, "return t0 * 2"), (0, "return 0")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("当 x 大于 y 时返回（x 减 y）的 3 倍，否则返回 1。",),
                ("If x > y return 3 times (x minus y), otherwise return 1.",),
                [(0, "if x > y:"), (1, "t0 = x - y"), (1, "return t0 * 3"), (0, "return 1")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 加 y 后对 8 取模的余数。",),
                ("Sum x and y then take modulo 8.",),
                [(0, "t0 = x + y"), (0, "return t0 % 8")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 减 y 后对 10 取模的余数。",),
                ("Subtract y from x then take remainder modulo 10.",),
                [(0, "t0 = x - y"), (0, "return t0 % 10")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("当 y 大于 0 时返回 x 整除 y，否则返回 0。",),
                ("If y > 0 return x floor-divided by y, else return 0.",),
                [(0, "if y > 0:"), (1, "return x // y"), (0, "return 0")],
                p_num, ((10, 0), (8, -2), (19, 4), (7, 0), (21, 5), (9, 2), (5, -1), (16, 3)),
            ),
            (
                "ambig_numeric_branch",
                ("当 y 大于 1 时返回 x 整除 y，否则返回 -1。",),
                ("When y > 1 return x // y, otherwise return -1.",),
                [(0, "if y > 1:"), (1, "return x // y"), (0, "return -1")],
                p_num, ((10, 0), (8, -2), (19, 4), (7, 1), (21, 5), (9, 2), (5, -1), (16, 3)),
            ),
            (
                "ambig_numeric_branch",
                ("求 x 减 y 的绝对值并以 10 封顶。",),
                ("Absolute difference abs(x - y) capped at 10.",),
                [(0, "t0 = x - y"), (0, "t1 = abs(t0)"), (0, "return min(t1, 10)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 加 y 的绝对值并以 8 封顶。",),
                ("Absolute sum abs(x + y) capped at 8.",),
                [(0, "t0 = x + y"), (0, "t1 = abs(t0)"), (0, "return min(t1, 8)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("若 x 等于 y 则返回 x 的 3 倍，否则返回 x 加 y。",),
                ("If x == y return 3 times x, else return x + y.",),
                [(0, "if x == y:"), (1, "return x * 3"), (0, "return x + y")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("若 x 等于 y 则返回 x 的 4 倍，否则返回 x 减 y。",),
                ("If x == y return 4 times x, else return x - y.",),
                [(0, "if x == y:"), (1, "return x * 4"), (0, "return x - y")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 的 4 倍减去 y 的 2 倍。",),
                ("Compute 4 times x minus 2 times y.",),
                [(0, "t0 = x * 4"), (0, "t1 = y * 2"), (0, "return t0 - t1")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("求 x 的 3 倍加上 y 的 2 倍。",),
                ("Compute 3 times x plus 2 times y.",),
                [(0, "t0 = x * 3"), (0, "t1 = y * 2"), (0, "return t0 + t1")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("将 x 整除 2 加 y，结果下限不小于 0。",),
                ("Compute x // 2 plus y with minimum floor 0.",),
                [(0, "t0 = x // 2"), (0, "t1 = t0 + y"), (0, "return max(t1, 0)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("将 x 整除 3 加 y，结果下限不小于 1。",),
                ("Compute x // 3 plus y with minimum floor 1.",),
                [(0, "t0 = x // 3"), (0, "t1 = t0 + y"), (0, "return max(t1, 1)")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("当 x 不小于 8 时返回 x 减 y，否则返回 x 加 y。",),
                ("If x >= 8 return x minus y, else return x plus y.",),
                [(0, "if x >= 8:"), (1, "return x - y"), (0, "return x + y")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("当 x 不小于 10 时返回 x 加 y，否则返回 x 减 y。",),
                ("If x >= 10 return x plus y, else return x minus y.",),
                [(0, "if x >= 10:"), (1, "return x + y"), (0, "return x - y")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("若 x 小于 y 返回 y 减 x，否则返回（x 减 y）的 3 倍。",),
                ("If x < y return y minus x, else return 3 times (x minus y).",),
                [(0, "if x < y:"), (1, "return y - x"), (0, "t0 = x - y"), (0, "return t0 * 3")],
                p_num, tr_int_grade,
            ),
            (
                "ambig_numeric_branch",
                ("若 x 小于等于 y 返回 y 减 x，否则返回（x 减 y）的 2 倍。",),
                ("If x <= y return y minus x, else return 2 times (x minus y).",),
                [(0, "if x <= y:"), (1, "return y - x"), (0, "t0 = x - y"), (0, "return t0 * 2")],
                p_num, tr_int_grade,
            ),
        ])

    # --- Train Family 2: `multi_edit_string` (2x2 off-diagonal compositional holdout!) ---
    for p_ss, p_sp, p_su, p_si in zip(tr_str_str_pools, tr_str_sep_pools, tr_str_under_pools, tr_str_int_pools):
        train_candidates.extend([
            (
                "multi_edit_string",
                ("去除 x 首尾空白并转小写，把空格替换为连字符 '-' 返回。",),
                ("Strip x, lowercase it, and replace spaces with hyphens '-'.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.replace(' ', '-')"), (0, "return t2")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白并转大写，把空格替换为下划线 '_' 返回。",),
                ("Strip x, uppercase it, and replace spaces with underscores '_'.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "t2 = t1.replace(' ', '_')"), (0, "return t2")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白并转大写，在末尾拼接后缀 y 返回。",),
                ("Strip x, uppercase it, and append suffix y.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "return t1 + y")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白并转小写，把前缀 y 拼在前面返回。",),
                ("Strip x, lowercase it, and prepend prefix y.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = y + t1"), (0, "return t2")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白，将分隔符 y 替换为 '_' 并转大写返回。",),
                ("Strip x, replace y with '_', and return in uppercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(y, '_')"), (0, "return t1.upper()")],
                p_sp, _STR_SEP_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白，删除所有子串 y 并转小写返回。",),
                ("Strip x, delete substring y, and return in lowercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(y, '')"), (0, "return t1.lower()")],
                p_sp, _STR_SEP_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白，把 '-' 换为空格 ' ' 并转大写返回。",),
                ("Strip x, replace '-' with ' ', and return in uppercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.replace('-', ' ')"), (0, "return t1.upper()")],
                p_sp, _STR_SEP_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白，把 '_' 换成 '-' 并转小写返回。",),
                ("Strip x, replace '_' with '-', and return in lowercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.replace('_', '-')"), (0, "return t1.lower()")],
                p_su, _S3_STR_UNDER_GRADE8,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白，截取前 y 个字符并转大写返回。",),
                ("Strip x, slice prefix of first y chars, and uppercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0[:y]"), (0, "return t1.upper()")],
                p_si, _STR_INT_GRADE,
            ),
            (
                "multi_edit_string",
                ("去除 x 首尾空白，从下标 y 起截取后缀并转小写返回。",),
                ("Strip x, slice suffix from index y, and lowercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0[y:]"), (0, "return t1.lower()")],
                p_si, _STR_INT_GRADE,
            ),
            (
                "multi_edit_string",
                ("将 x 去空白转小写；若以 y 结尾则转大写返回，否则返回该小写串。",),
                ("Strip and lowercase x; if it ends with y return uppercase, else lowercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if t1.endswith(y):"), (1, "return t1.upper()"), (0, "return t1")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("将 x 去空白转大写；若以 y 开头则转小写返回，否则保留大写。",),
                ("Strip and uppercase x; if it starts with y return lowercase, else uppercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "if t1.startswith(y):"), (1, "return t1.lower()"), (0, "return t1")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("将 x 去空白转小写；若包含 y 则把空格换成 '-'，否则返回该小写串。",),
                ("Strip and lowercase x; if y in text replace spaces with '-', else return lowercase.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if y in t1:"), (1, "t2 = t1.replace(' ', '-')"), (1, "return t2"), (0, "return t1")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("将 x 去空白转小写，统计 y 出现次数并加 1 返回。",),
                ("Strip and lowercase x, count occurrences of y, and add 1.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.count(y)"), (0, "return t2 + 1")],
                p_sp, _STR_SEP_GRADE,
            ),
            (
                "multi_edit_string",
                ("将 x 去空白转小写，查找 y 的起始位置并加 1 返回。",),
                ("Strip and lowercase x, find index of y, and add 1.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.find(y)"), (0, "return t2 + 1")],
                p_ss, _STR_STR_GRADE,
            ),
            (
                "multi_edit_string",
                ("将 x 去空白后按 y 切分，返回切分段数减 1。",),
                ("Strip x, split by y, and return segment count minus 1.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.split(y)"), (0, "t2 = len(t1)"), (0, "return t2 - 1")],
                p_sp, _STR_SEP_GRADE,
            ),
            (
                "multi_edit_string",
                ("将 x 去空白并删除空格，返回字符长度减去 y。",),
                ("Strip x, delete spaces, and return length minus y.",),
                [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(' ', '')"), (0, "t2 = len(t1)"), (0, "return t2 - y")],
                p_si, _STR_INT_GRADE,
            ),
        ])

    # --- Train Family 3: `list_loop_and_dict` (off-diagonal loop & dict combinations!) ---
    for p_li, p_ls, p_di, p_ds in zip(tr_list_int_pools, tr_list_slice_pools, tr_dict_int_pools, tr_dict_str_pools):
        train_candidates.extend([
            (
                "list_loop_and_dict",
                ("遍历列表 x，将所有不小于 y（>= y）的元素累加求和返回。",),
                ("Iterate over list x and sum elements greater than or equal to y.",),
                [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 >= y:"), (2, "t0 += t1"), (0, "return t0")],
                p_li, _LIST_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("遍历列表 x，将所有小于等于 y 的元素累加求和返回。",),
                ("Traverse list x and sum elements less than or equal to y.",),
                [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 <= y:"), (2, "t0 += t1"), (0, "return t0")],
                p_li, _LIST_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("遍历列表 x，统计其中严格大于 y 的元素个数返回。",),
                ("Count elements in list x strictly greater than y.",),
                [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0 += 1"), (0, "return t0")],
                p_li, _LIST_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("遍历列表 x，统计其中严格小于 y 的元素个数返回。",),
                ("Count elements in list x strictly less than y.",),
                [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 < y:"), (2, "t0 += 1"), (0, "return t0")],
                p_li, _LIST_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("遍历列表 x，筛选出所有不小于 y（>= y）的元素组成列表返回。",),
                ("Filter list x to collect items greater than or equal to y.",),
                [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 >= y:"), (2, "t0.append(t1)"), (0, "return t0")],
                p_li, _LIST_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("遍历列表 x，筛选出所有严格小于 y 的元素组成列表返回。",),
                ("Filter list x to collect items strictly below y.",),
                [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 < y:"), (2, "t0.append(t1)"), (0, "return t0")],
                p_li, _LIST_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("将列表 x 升序排序，截取前 y 个元素求和后加 1 返回。",),
                ("Sort list x ascending, sum the first y items, and add 1.",),
                [(0, "t0 = sorted(x)"), (0, "t1 = t0[:y]"), (0, "t2 = sum(t1)"), (0, "return t2 + 1")],
                p_ls, _LIST_SLICE_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("将列表 x 升序排序，对下标 y 起的后缀求和后减 1 返回。",),
                ("Sort list x ascending, sum suffix from y onward, and subtract 1.",),
                [(0, "t0 = sorted(x)"), (0, "t1 = t0[y:]"), (0, "t2 = sum(t1)"), (0, "return t2 - 1")],
                p_ls, _LIST_SLICE_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("截取列表 x 的前 y 项并直接求和返回。",),
                ("Slice the first y items of x and return their sum.",),
                [(0, "t0 = x[:y]"), (0, "return sum(t0)")],
                p_ls, _LIST_SLICE_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("求列表 x 的最大值与最小值之和返回。",),
                ("Compute max(x) plus min(x) on list x.",),
                [(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "return t0 + t1")],
                p_li, _LIST_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("从字典 x 读取键 y（默认 0），乘以 3 返回。",),
                ("Lookup key y in dict x with default 0 and multiply by 3.",),
                [(0, "t0 = x.get(y, 0)"), (0, "return t0 * 3")],
                p_di, _DICT_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("从字典 x 读取键 y（默认 0），减去字典总键数 len(x) 返回。",),
                ("Lookup key y in dict x default 0 and subtract len(x).",),
                [(0, "t0 = x.get(y, 0)"), (0, "t1 = len(x)"), (0, "return t0 - t1")],
                p_di, _DICT_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("若键 y 在字典 x 中则返回 x[y]，否则返回 0。",),
                ("If key y in dict x return x[y], otherwise return 0.",),
                [(0, "if y in x:"), (1, "return x[y]"), (0, "return 0")],
                p_di, _DICT_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("复制字典 x 后检查键 y：存在返回该值，缺失返回 -1。",),
                ("Copy dict x; if key y exists return value, else -1.",),
                [(0, "t0 = x.copy()"), (0, "if y in t0:"), (1, "return t0[y]"), (0, "return -1")],
                p_di, _DICT_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("复制字典 x 后检查键 y：存在返回该值，缺失返回 -2。",),
                ("Copy dict x; if key y exists return value, else -2.",),
                [(0, "t0 = x.copy()"), (0, "if y in t0:"), (1, "return t0[y]"), (0, "return -2")],
                p_di, _DICT_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("从字符串字典 x 读取键 y（默认 ''），去空白转大写后拼接 '_' 返回。",),
                ("Lookup string key y in dict x default '', strip, uppercase, and append '_'.",),
                [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "t2 = t1.upper()"), (0, "return t2 + '_'")],
                p_ds, _DICT_STR_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("从字符串字典 x 读取键 y（默认 ''），去空白并返回字符长度。",),
                ("Lookup string key y in dict x default '', strip spaces, and return len.",),
                [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "return len(t1)")],
                p_ds, _DICT_STR_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("复制字典 x，把键 y 设为 1，返回更新后的键数量 len。",),
                ("Copy dict x, set key y to 1, and return len.",),
                [(0, "t0 = x.copy()"), (0, "t0[y] = 1"), (0, "return len(t0)")],
                p_di, _DICT_INT_GRADE,
            ),
            (
                "list_loop_and_dict",
                ("若键 y 在字符串字典 x 中则返回去空白转小写的 x[y]，否则返回键 y。",),
                ("If y in string dict x return trimmed lowercased x[y], else return y.",),
                [(0, "if y in x:"), (1, "t0 = x[y]"), (1, "t1 = t0.strip()"), (1, "return t1.lower()"), (0, "return y")],
                p_ds, _DICT_STR_GRADE,
            ),
        ])

    train_tasks: List[DualModalitySynthesisTask] = []
    seen_tr_io: Set[str] = set()

    for fam, zh_v, en_v, beats, p_in, g_in in train_candidates:
        t_obj = _build_verified_dual_task(
            f"S3_TR_{len(train_tasks)+1:03d}", fam, zh_v, en_v, beats, p_in, g_in
        )
        if t_obj is None:
            continue
        if t_obj.ast_template_hash in val_hashes:
            continue
        fp_s = repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io])
        if fp_s in val_io_fps or fp_s in seen_tr_io:
            continue
        seen_tr_io.add(fp_s)
        train_tasks.append(t_obj)

    # --- Train Family 4: `anon_l3_composition` strictly over `Repo_Rich_Train` (`tr_01..tr_K`) ---
    # Uses disjoint post-ops (`+ 2`, `+ 3`, `* 3`, `RETURN_VAL`, `.strip()` on 1-hop, etc.)
    # so `len(all_train_hashes & all_val_hashes) == 0` across ALL 64 tasks!
    tr_helpers = [e.executable_source for e in train_repo_entries]
    tr_fn_ids = [e.fn_id for e in train_repo_entries]

    def _tr_sig_io(param_types: Tuple[str, ...], dir_f: int) -> Tuple[Sequence[Tuple[Any, Any]], Sequence[Tuple[Any, Any]]]:
        if len(param_types) == 1:
            t0 = param_types[0]
            if t0 == "str":
                bp, bg = tr_str_str_pools[0], _STR_STR_GRADE
            elif t0 == "list[int]":
                bp, bg = tr_list_int_pools[0], _LIST_INT_GRADE
            elif t0 == "dict[str,int]":
                bp, bg = tr_dict_int_pools[0], _DICT_INT_GRADE
            else:
                bp, bg = tr_int_pools[0], tr_int_grade
        else:
            if param_types == ("str", "str"):
                bp, bg = tr_str_sep_pools[0], _STR_SEP_GRADE
            elif param_types == ("str", "int"):
                bp, bg = tr_str_int_pools[0], _STR_INT_GRADE
            elif param_types == ("list[int]", "int"):
                bp, bg = tr_list_int_pools[0], _LIST_INT_GRADE
            elif param_types == ("dict[str,int]", "str"):
                bp, bg = tr_dict_int_pools[0], _DICT_INT_GRADE
            elif param_types == ("dict[str,str]", "str"):
                bp, bg = tr_dict_str_pools[0], _DICT_STR_GRADE
            else:
                bp, bg = tr_int_pools[0], tr_int_grade
        if dir_f == 1:
            return tuple((b, a) for a, b in bp), tuple((b, a) for a, b in bg)
        return bp, bg

    # 1-hop Train L3 compositions (with non-overlapping post-ops)
    for entry in train_repo_entries:
        if entry.return_type == "float":
            continue
        for dir_f in (0, 1):
            if dir_f == 1 and not entry.is_asymmetric:
                continue
            p_in, g_in = _tr_sig_io(entry.param_types, dir_f)
            zc, ec = build_auto_probed_behavioral_card(entry, dir_flag=dir_f)
            call0 = (
                (f"t0 = {entry.fn_id}(x)" if dir_f == 0 else f"t0 = {entry.fn_id}(y)")
                if entry.arity == 1
                else (f"t0 = {entry.fn_id}(x, y)" if dir_f == 0 else f"t0 = {entry.fn_id}(y, x)")
            )
            if entry.return_type == "str":
                post_opts = [
                    ([(0, call0), (0, "return t0.strip()")], "并去除首尾空白返回", "and strip outer whitespace"),
                    ([(0, call0), (0, "t1 = t0.lower()"), (0, "return t1.strip()")], "再转小写去空白返回", "then lowercase and strip"),
                ]
            elif entry.return_type == "list[int]":
                post_opts = [
                    ([(0, call0), (0, "return sum(t0)")], "并对所得列表求和返回", "and return sum of the list"),
                    ([(0, call0), (0, "t1 = len(t0)"), (0, "return t1 + 2")], "再求列表长度加 2 返回", "then return list length plus 2"),
                ]
            elif entry.return_type == "bool":
                post_opts = [
                    ([(0, call0), (0, "return not t0")], "并取逻辑非返回", "and negate the boolean"),
                ]
            else:
                post_opts = [
                    ([(0, call0), (0, "return t0 + 2")], "并在结果上加 2 返回", "and add 2 to the result"),
                    ([(0, call0), (0, "return t0 * 3")], "并将结果乘 3 返回", "and multiply the result by 3"),
                ]
            for beats, z_tail, e_tail in post_opts:
                t_obj = _build_verified_dual_task(
                    f"S3_L3TR_{len(train_tasks)+1:03d}",
                    "anon_l3_composition",
                    (f"调用 [{zc}] {z_tail}。",),
                    (f"Call [{ec}] {e_tail}.",),
                    beats,
                    p_in,
                    g_in,
                    helper_sources=tr_helpers,
                    allowed_globals=tr_fn_ids,
                    l3_callees=((0, entry.fn_id, dir_f),),
                )
                if t_obj is None or t_obj.ast_template_hash in val_hashes:
                    continue
                fp_s = repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io])
                if fp_s in val_io_fps or fp_s in seen_tr_io:
                    continue
                seen_tr_io.add(fp_s)
                train_tasks.append(t_obj)

    # 2-hop Train L3 compositions (teaching Beat-0 -> Beat-1 2nd-hop L3 calls with non-overlapping return ops!)
    tr_by_ret: Dict[str, List[ScannedFunctionEntry]] = {}
    for e in train_repo_entries:
        tr_by_ret.setdefault(e.return_type, []).append(e)

    hop2_pairs_added = 0
    for e1 in train_repo_entries:
        if hop2_pairs_added >= 28:
            break
        for e2 in train_repo_entries:
            if e2.fn_id == e1.fn_id or e2.return_type == "float":
                continue
            if e2.param_types[0] != e1.return_type:
                continue
            if e2.arity == 2 and len(e1.param_types) == 2 and e2.param_types[1] != e1.param_types[1]:
                continue
            if e2.arity == 2 and len(e1.param_types) == 1:
                continue
            p_in, g_in = _tr_sig_io(e1.param_types, 0)
            c0 = f"t0 = {e1.fn_id}(x)" if e1.arity == 1 else f"t0 = {e1.fn_id}(x, y)"
            c1 = f"t1 = {e2.fn_id}(t0)" if e2.arity == 1 else f"t1 = {e2.fn_id}(t0, y)"
            if e2.return_type == "int":
                ret_line, z_ret, e_ret = "return t1 + 2", "结果加 2 返回", "return result plus 2"
            elif e2.return_type == "str":
                ret_line, z_ret, e_ret = "return t1.upper()", "结果转大写返回", "return result uppercased"
            else:
                ret_line, z_ret, e_ret = "return t1", "直接返回结果", "return result"

            zc1, ec1 = build_auto_probed_behavioral_card(e1, 0)
            zc2, ec2 = build_auto_probed_behavioral_card(e2, 0)
            t_obj = _build_verified_dual_task(
                f"S3_L3TR2H_{len(train_tasks)+1:03d}",
                "anon_l3_composition",
                (f"先调用 [{zc1}]，再把输出送入 [{zc2}]，最后{z_ret}。",),
                (f"First call [{ec1}], then feed its output into [{ec2}], and {e_ret}.",),
                [(0, c0), (0, c1), (0, ret_line)],
                p_in,
                g_in,
                helper_sources=tr_helpers,
                allowed_globals=tr_fn_ids,
                l3_callees=((0, e1.fn_id, 0), (1, e2.fn_id, 0)),
            )
            if t_obj is None or t_obj.ast_template_hash in val_hashes:
                continue
            fp_s = repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io])
            if fp_s in val_io_fps or fp_s in seen_tr_io:
                continue
            seen_tr_io.add(fp_s)
            train_tasks.append(t_obj)
            hop2_pairs_added += 1
            break

    # Strict #076 AST-template & I/O disjointness audit across ALL 4 families!
    all_tr_hashes = {t.ast_template_hash for t in train_tasks}
    all_va_hashes = {t.ast_template_hash for t in val_tasks}
    ast_overlap = len(all_tr_hashes & all_va_hashes)
    io_overlap = len(seen_tr_io & val_io_fps)
    assert ast_overlap == 0, f"#076 AST-template overlap detected: {ast_overlap}"
    assert io_overlap == 0, f"Train/Val Prompt-I/O overlap detected: {io_overlap}"

    return {
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "ast_template_overlap_count": ast_overlap,
        "io_overlap_count": io_overlap,
    }


# ---------------------------------------------------------------------------
# 3. `B0_LexicalNearestTrain` (`#080` / `#105` Zero-Parameter Surface Baseline)
# ---------------------------------------------------------------------------


def evaluate_b0_lexical_nearest_train(
    train_tasks: Sequence[DualModalitySynthesisTask],
    val_tasks: Sequence[DualModalitySynthesisTask],
    train_repo_entries: Sequence[ScannedFunctionEntry],
    heldout_entries: Sequence[ScannedFunctionEntry],
    seed: int = 42,
) -> Dict[str, Any]:
    """Zero-parameter surface NL token-bag nearest-Train program retrieval baseline (`#080`/`#105`)."""
    tr_zh_bows = torch.stack([BilingualSubwordTokenizer.encode_surface_lexical_bow(t.zh_spec) for t in train_tasks])
    tr_en_bows = torch.stack([BilingualSubwordTokenizer.encode_surface_lexical_bow(t.en_spec) for t in train_tasks])

    # Map `tr_xx` -> closest `fn_yy` by surface card BoW so L3 retrieved train programs execute cleanly without trivial NameError
    tr_card_map: Dict[str, str] = {}
    if train_repo_entries and heldout_entries:
        held_bows = torch.stack([
            BilingualSubwordTokenizer.encode_surface_lexical_bow(build_auto_probed_behavioral_card(he, 0)[1])
            for he in heldout_entries
        ])
        for te in train_repo_entries:
            tb = BilingualSubwordTokenizer.encode_surface_lexical_bow(build_auto_probed_behavioral_card(te, 0)[1])
            best_h = int((tb @ held_bows.T).argmax().item())
            tr_card_map[te.fn_id] = heldout_entries[best_h].fn_id

    held_helpers = [e.executable_source for e in heldout_entries]
    held_fn_ids = [e.fn_id for e in heldout_entries]
    held_helper_map = {e.fn_id: e.executable_source for e in heldout_entries}

    syn_v: List[float] = []
    scp_v: List[float] = []
    p_v: List[float] = []
    u8_v: List[float] = []
    u8_zh_v: List[float] = []
    u8_en_v: List[float] = []
    fam_p: Dict[str, List[float]] = {}
    fam_u8: Dict[str, List[float]] = {}
    records: List[Dict[str, Any]] = []

    def _remap_tr_source(src: str) -> str:
        out = src
        for tr_id, fn_id in tr_card_map.items():
            out = re.sub(rf"\b{re.escape(tr_id)}\b", fn_id, out)
        return out

    for task in val_tasks:
        q_zh = BilingualSubwordTokenizer.encode_surface_lexical_bow(task.zh_spec)
        q_en = BilingualSubwordTokenizer.encode_surface_lexical_bow(task.en_spec)
        nn_zh_idx = int((q_zh @ tr_zh_bows.T).argmax().item())
        nn_en_idx = int((q_en @ tr_en_bows.T).argmax().item())

        cand_zh = _remap_tr_source(train_tasks[nn_zh_idx].gt_source)
        cand_en = _remap_tr_source(train_tasks[nn_en_idx].gt_source)

        gr_zh = grade_rich_synthesis_on_unseen(cand_zh, task.gt_source, task.grade_inputs, helper_sources=held_helpers)
        gr_en = grade_rich_synthesis_on_unseen(cand_en, task.gt_source, task.grade_inputs, helper_sources=held_helpers)
        u8_zh_v.append(1.0 if gr_zh["passed_all"] else 0.0)
        u8_en_v.append(1.0 if gr_en["passed_all"] else 0.0)

        # Primary B0 uses the higher-cosine lexical match across ZH/EN
        sim_zh = float((q_zh @ tr_zh_bows[nn_zh_idx]).item())
        sim_en = float((q_en @ tr_en_bows[nn_en_idx]).item())
        chosen_src = cand_en if sim_en >= sim_zh else cand_zh
        chosen_gr = gr_en if sim_en >= sim_zh else gr_zh

        syn_ok, scp_ok, _ = verify_rich_complete_function(chosen_src, params=("x", "y"), allowed_globals=held_fn_ids)
        obs_p = evaluate_rich_candidate_on_prompt_io(
            chosen_src, task.prompt_io, helper_map=held_helper_map, allowed_globals=held_fn_ids
        )

        syn_v.append(1.0 if syn_ok else 0.0)
        scp_v.append(1.0 if (syn_ok and scp_ok) else 0.0)
        p_v.append(1.0 if obs_p.passed_all_prompt else 0.0)
        u8_v.append(1.0 if chosen_gr["passed_all"] else 0.0)
        fam_p.setdefault(task.family, []).append(1.0 if obs_p.passed_all_prompt else 0.0)
        fam_u8.setdefault(task.family, []).append(1.0 if chosen_gr["passed_all"] else 0.0)

        records.append({
            "task_id": task.task_id,
            "family": task.family,
            "final_source": chosen_src,
            "prompt_passed": obs_p.passed_all_prompt,
            "unseen_8of8": bool(chosen_gr["passed_all"]),
            "unseen_passed_cases": chosen_gr["passed_cases"],
        })

    p_mean = sum(p_v) / max(len(p_v), 1)
    u_mean = sum(u8_v) / max(len(u8_v), 1)
    amb_gap = (
        sum(fam_p.get("ambig_numeric_branch", [])) / max(len(fam_p.get("ambig_numeric_branch", [])), 1)
        - sum(fam_u8.get("ambig_numeric_branch", [])) / max(len(fam_u8.get("ambig_numeric_branch", [])), 1)
    )
    return {
        "arm_name": "B0_LexicalNearestTrain",
        "unseen_vec": u8_v,
        "syntax_valid": bootstrap_mean_ci(syn_v, n_boot=800, seed=seed),
        "scope_valid": bootstrap_mean_ci(scp_v, n_boot=800, seed=seed),
        "prompt_pass_rate": bootstrap_mean_ci(p_v, n_boot=800, seed=seed),
        "unseen_8of8_pass1": bootstrap_mean_ci(u8_v, n_boot=800, seed=seed),
        "b0_zh_unseen_8of8": round(sum(u8_zh_v) / max(len(u8_zh_v), 1), 4),
        "b0_en_unseen_8of8": round(sum(u8_en_v) / max(len(u8_en_v), 1), 4),
        "overall_prompt_overfit_gap": round(p_mean - u_mean, 4),
        "ambig_branch_prompt_overfit_gap": round(amb_gap, 4),
        "mean_repair_rounds": 0.0,
        "mean_prompt_sandbox_evals": 0.0,
        "unseen_grade_sandbox_calls_during_synthesis": 0,
        "per_family_prompt_pass": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_p.items())},
        "per_family_unseen_8of8": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_u8.items())},
        "records": records,
    }


# ---------------------------------------------------------------------------
# 4. Training & Cross-Lingual / 7-Arm Controlled Evaluation Runner
# ---------------------------------------------------------------------------


def _trace_dual_task_exec_states(
    task: DualModalitySynthesisTask,
    helper_sources: Sequence[str] = (),
) -> List[List[float]]:
    n_beats = len(task.indented_beats)
    prefix = ("\n\n".join(helper_sources) + "\n\n") if helper_sources else ""
    full_src = prefix + task.gt_source
    accum = [[0.0] * 256 for _ in range(n_beats)]
    valid_runs = 0
    for x_i, y_i, _ in task.prompt_io:
        tr = trace_function_execution(full_src, "solve", args=copy.deepcopy((x_i, y_i)), max_steps=380)
        if not tr.ok or not tr.steps:
            continue
        valid_runs += 1
        var_order = ("x", "y", "t0", "t1", "t2", "t3")
        for b_i in range(n_beats):
            st_obj = tr.steps[min(b_i, len(tr.steps) - 1)]
            vec = encode_rich_state_summary(st_obj.post_state, var_order, prev_state=st_obj.pre_state)
            for d in range(256):
                accum[b_i][d] += vec[d]
    if valid_runs > 0:
        for b_i in range(n_beats):
            for d in range(256):
                accum[b_i][d] /= float(valid_runs)
    return accum


def _perturb_dual_train_drafts(
    task: DualModalitySynthesisTask,
    all_train_tasks: Sequence[DualModalitySynthesisTask],
    train_fn_ids: Sequence[str],
    rng: random.Random,
) -> List[str]:
    """Generate faulty Train drafts for repair supervision across all 4 families."""
    beats = list(task.indented_beats)
    cands: List[List[Tuple[int, str]]] = []
    swaps = [
        (".lower()", ".upper()"),
        (".upper()", ".lower()"),
        ("'_'", "'-'"),
        ("'-'", "'_'"),
        ("[:y]", "[y:]"),
        ("[y:]", "[:y]"),
        (" > y:", " >= y:"),
        (" >= y:", " > y:"),
        (" < y:", " <= y:"),
        (" <= y:", " < y:"),
        ("t0 += t1", "t0 += 1"),
        ("t0 += 1", "t0 += t1"),
        ("+ 2", "+ 1"),
        ("+ 4", "+ 2"),
        ("* 3", "* 2"),
        ("* 2", "* 3"),
        ("x - y", "x + y"),
        ("x + y", "x - y"),
        ("return -1", "return 0"),
        ("return -2", "return -1"),
        ("(x, y)", "(y, x)"),
        ("(y, x)", "(x, y)"),
    ]
    for b_idx, (ind, txt) in enumerate(beats):
        for old_s, new_s in swaps:
            if old_s in txt:
                mod = list(beats)
                mod[b_idx] = (ind, txt.replace(old_s, new_s, 1))
                cands.append(mod)
                break

    if task.family == "anon_l3_composition" and task.l3_callees and len(train_fn_ids) >= 2:
        b_pos, orig_fn, _ = task.l3_callees[0]
        other_fn = rng.choice([f for f in train_fn_ids if f != orig_fn])
        if b_pos < len(beats):
            mod_l3 = list(beats)
            mod_l3[b_pos] = (0, beats[b_pos][1].replace(orig_fn, other_fn, 1))
            cands.append(mod_l3)

    same_fam = [t for t in all_train_tasks if t.family == task.family and t.task_id != task.task_id]
    if same_fam:
        cands.append(list(rng.choice(same_fam).indented_beats))

    out: List[str] = []
    seen = {task.gt_source}
    for cb in cands:
        src = assemble_rich_function_source(cb, func_name="solve", params=("x", "y"))
        syn_ok, scp_ok, _ = verify_rich_complete_function(src, params=("x", "y"), allowed_globals=train_fn_ids)
        if syn_ok and scp_ok and src not in seen:
            seen.add(src)
            out.append(src)
    return out[:2]


def _build_factorized_grammar_nl_records(
    anchor_bank: RichUniversalSlotAnchorBank,
    train_repo_entries: Sequence[ScannedFunctionEntry],
    c_train_u: torch.Tensor,
    val_hashes: Set[str],
    device: torch.device,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sample pure L0/L1 + Train-L3 factorized `NL-Beat -> AST` records (`0` Val hash overlap!).

    Prevents `DualModalityUniversalRightBrain` from memorizing Train literal-to-operator co-occurrences
    by presenting diverse factorized 2-beat `UniversalAnchorSpec` propositions strictly outside `val_hashes`.
    """
    rng = random.Random(seed + 303)
    tr_fn_ids = [e.fn_id for e in train_repo_entries]
    tr_fn_to_idx = {fn_id: i for i, fn_id in enumerate(tr_fn_ids)}
    cand_programs: List[Tuple[bool, List[Tuple[int, str]]]] = []

    # 1. Factorized numeric / clamp / branch grammar skeletons (varied arities & constants)
    for op_sym in ("+", "-", "*", "//"):
        for c_lit in (0, 1, 2, 4, 6, 8, 10, 16, 32):
            cand_programs.append((False, [(0, f"t0 = x {op_sym} y"), (0, f"return min(t0, {c_lit})")]))
            cand_programs.append((False, [(0, f"t0 = x {op_sym} y"), (0, f"return max(t0, {c_lit})")]))
        cand_programs.append((False, [(0, f"t0 = x {op_sym} y"), (0, "return t0 - x")]))
        cand_programs.append((False, [(0, f"t0 = x {op_sym} y"), (0, "return t0 + y")]))
    for k_mul in (2, 3, 4):
        for op2 in ("-", "+"):
            for c_fl in (0, 1, 2):
                cand_programs.append((False, [(0, f"t0 = x * {k_mul}"), (0, f"t1 = t0 {op2} y"), (0, f"return max(t1, {c_fl})")]))
                cand_programs.append((False, [(0, f"t0 = x // {k_mul}"), (0, f"t1 = t0 {op2} y"), (0, f"return max(t1, {c_fl})")]))
    for cmp_s in (">", ">=", "<", "<=", "=="):
        for thr in (0, 1, 6, 8, 10, 16):
            cand_programs.append((False, [(0, f"if x {cmp_s} {thr}:"), (1, "return x - y"), (0, "return x + y")]))
            cand_programs.append((False, [(0, "t0 = x + y"), (0, f"if x {cmp_s} {thr}:"), (1, "return t0 + 4"), (0, "return t0")]))
            cand_programs.append((False, [(0, "t0 = x + y"), (0, f"if t0 {cmp_s} {thr}:"), (1, f"return {thr}"), (0, "return t0")]))
        for m_k in (2, 3, 4):
            cand_programs.append((False, [(0, f"if x {cmp_s} y:"), (1, "t0 = x - y"), (1, f"return t0 * {m_k}"), (0, "return 0")]))

    # 2. Factorized multi-edit string grammar skeletons
    for case_m in ("lower", "upper"):
        for old_s, new_s in (("' '", "'_'"), ("' '", "'-'"), ("'-'", "' '"), ("'_' ", "'-'"), ("y", "'_'"), ("y", "''")):
            old_clean = old_s.strip()
            cand_programs.append((False, [(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, f"t2 = t1.replace({old_clean}, {new_s})"), (0, "return t2")]))
            cand_programs.append((False, [(0, "t0 = x.strip()"), (0, f"t1 = t0.replace({old_clean}, {new_s})"), (0, f"return t1.{case_m}()")]))
        for sl_s in ("[:y]", "[y:]"):
            cand_programs.append((False, [(0, "t0 = x.strip()"), (0, f"t1 = t0{sl_s}"), (0, f"return t1.{case_m}()")]))
        cand_programs.append((False, [(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, "return t1 + y")]))
        cand_programs.append((False, [(0, "t0 = x.strip()"), (0, f"t1 = t0.{case_m}()"), (0, "return y + t1")]))
    for m_q in ("split", "count", "find"):
        cand_programs.append((False, [(0, "t0 = x.strip()"), (0, f"t1 = t0.{m_q}(y)"), (0, "return len(t1)" if m_q == "split" else "return t1")]))
        cand_programs.append((False, [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, f"t2 = t1.{m_q}(y)"), (0, "return len(t2)" if m_q == "split" else "return t2")]))

    # 3. Factorized list-loop & dict grammar skeletons
    for cmp_s in (">", ">=", "<", "<=", "!="):
        cand_programs.append((False, [(0, "t0 = 0"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0 += t1"), (0, "return t0")]))
        cand_programs.append((False, [(0, "t0 = 0"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0 += 1"), (0, "return t0")]))
        cand_programs.append((False, [(0, "t0 = []"), (0, "for t1 in x:"), (1, f"if t1 {cmp_s} y:"), (2, "t0.append(t1)"), (0, "return t0")]))
        cand_programs.append((False, [(0, "t0 = sorted(x)"), (0, "t1 = []"), (0, "for t2 in t0:"), (1, f"if t2 {cmp_s} y:"), (2, "t1.append(t2)"), (0, "return t1")]))
    for fb_c in (-2, -1, 0, 1):
        cand_programs.append((False, [(0, "if y in x:"), (1, "return x[y]"), (0, f"return {fb_c}")]))
    for mul_c in (2, 3, 4):
        cand_programs.append((False, [(0, "t0 = x.get(y, 0)"), (0, f"return t0 * {mul_c}")]))
    for case_m in ("lower", "upper"):
        cand_programs.append((False, [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, f"return t1.{case_m}()")]))

    # 4. Factorized Train-Repo (`tr_01..tr_K` ONLY!) 1-hop & 2-hop grammar skeletons
    if train_repo_entries:
        for e1 in train_repo_entries[:18]:
            for df in (0, 1):
                if df == 1 and not e1.is_asymmetric:
                    continue
                c0 = (f"t0 = {e1.fn_id}(x)" if df == 0 else f"t0 = {e1.fn_id}(y)") if e1.arity == 1 else (f"t0 = {e1.fn_id}(x, y)" if df == 0 else f"t0 = {e1.fn_id}(y, x)")
                for ret_s in ("return t0 + 1", "return t0 * 2", "return t0 - 1", "return t0.lower()", "return t0.upper()", "return t0.strip()"):
                    cand_programs.append((True, [(0, c0), (0, ret_s)]))
                cand_programs.append((True, [(0, c0), (0, "t1 = len(t0)"), (0, "return t1 + 1")]))
            for e2 in train_repo_entries[:12]:
                if e2.fn_id == e1.fn_id or e2.arity != 2 or e1.arity != 2:
                    continue
                if e2.param_types[0] == e1.return_type:
                    for ret_s in ("return t1 + 1", "return t1 * 2", "return t1.lower()", "return t1.strip()"):
                        cand_programs.append((True, [(0, f"t0 = {e1.fn_id}(x, y)"), (0, f"t1 = {e2.fn_id}(t0, y)"), (0, ret_s)]))

    rng.shuffle(cand_programs)
    records_out: List[Dict[str, Any]] = []
    seen_src: Set[str] = set()
    zero_goal = [[0.0] * RICH_IO_FEAT_DIM]
    zero_beh = torch.zeros((256,), dtype=torch.float32, device=device)

    for is_l3, beats in cand_programs:
        if len(records_out) >= 240:
            break
        src = assemble_rich_function_source(beats, func_name="solve", params=("x", "y"))
        if src in seen_src:
            continue
        syn_ok, scp_ok, _ = verify_rich_complete_function(src, params=("x", "y"), allowed_globals=tr_fn_ids)
        if not (syn_ok and scp_ok):
            continue
        cf = compile_rich_function_ast(ast.parse(src).body[0], source_file="gram_nl", module_globals=tuple(tr_fn_ids))
        if cf is None or len(cf.beats) != len(beats):
            continue
        # STRICT #076 GUARD: NEVER include any AST template that appears in Held-Out Val!
        if cf.ast_template_hash in val_hashes:
            continue
        if any(b.base_op != "ASSIGN_CALL_2" and b.extra_meta for b in cf.beats):
            continue

        seen_src.add(src)
        _, s_ids, l3_rows = encode_dual_program_to_4slot_frames(
            src, anchor_bank, device=device, c_l3=(c_train_u if is_l3 else None), fn_to_idx=(tr_fn_to_idx if is_l3 else None), max_beats=6
        )
        t_2b, _ = build_canonical_2beat_intent_targets(
            s_ids, anchor_bank, device=device, l3_rows_seq=l3_rows, c_l3=(c_train_u if is_l3 else None)
        )
        noisy_z = safe_unit_sphere(t_2b + 0.06 * torch.randn_like(t_2b))
        noisy_e = safe_unit_sphere(t_2b + 0.06 * torch.randn_like(t_2b))
        records_out.append({
            "is_l3": is_l3,
            "nl_only_grammar": True,
            "zh_beats": noisy_z,
            "en_beats": noisy_e,
            "canon_beats": t_2b,
            "goal_io": zero_goal,
            "k_shots": 1,
            "slot_ids": s_ids,
            "l3_rows": l3_rows,
            "exec_states": [],
            "beh_emb": zero_beh,
            "has_repair": False,
        })
    return records_out


@torch.no_grad()
def evaluate_cross_lingual_intent_invariance(
    intent_encoder: BilingualIntentFrameEncoder,
    val_tasks: Sequence[DualModalitySynthesisTask],
    c_held: torch.Tensor,
    held_card_embs: torch.Tensor,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure `ZH <-> EN` 4-slot unit-sphere cosine invariance & retrieval R@1 on 64 unseen Val tasks."""
    intent_encoder.eval()
    zh_texts = [t.zh_spec for t in val_tasks]
    en_texts = [t.en_spec for t in val_tasks]

    oz = intent_encoder.encode_all(zh_texts, device=device, langs=["zh"] * len(zh_texts), c_l3=c_held, l3_card_embs=held_card_embs)
    oe = intent_encoder.encode_all(en_texts, device=device, langs=["en"] * len(en_texts), c_l3=c_held, l3_card_embs=held_card_embs)

    pz, pe = oz["primary_frame"], oe["primary_frame"]  # (64, 4, 256)
    iz, ie = oz["intent_beats"], oe["intent_beats"]    # (64, 2, 4, 256)

    # Check exact unit-sphere norm invariant
    norms_z = pz.norm(p=2, dim=-1)
    norms_e = pe.norm(p=2, dim=-1)
    max_norm_dev = float(max((norms_z - 1.0).abs().max().item(), (norms_e - 1.0).abs().max().item()))

    slot_cos_mat = (pz * pe).sum(dim=-1)  # (64, 4)
    per_slot_cos: Dict[str, float] = {}
    for s_idx, role in enumerate(UniversalAnchorSpec().slot_order):
        per_slot_cos[role.value] = round(float(slot_cos_mat[:, s_idx].mean().item()), 4)

    beat_cos = (iz * ie).sum(dim=-1).mean(dim=(1, 2))  # (64,)
    primary_cos = slot_cos_mat.mean(dim=-1)            # (64,)

    # Random / shuffled-pair baseline on the exact same 64 Val representations
    perm_shift = torch.roll(pe, shifts=7, dims=0)
    shuffled_cos = float((pz * perm_shift).sum(dim=-1).mean().item())

    # Cross-lingual 64-way proposition retrieval (ZH -> EN and EN -> ZH)
    fz = safe_unit_sphere(iz.reshape(len(val_tasks), -1))
    fe = safe_unit_sphere(ie.reshape(len(val_tasks), -1))
    sim_64 = fz @ fe.T
    idx_tgt = torch.arange(len(val_tasks), device=device)
    r1_z2e = float((sim_64.argmax(dim=-1) == idx_tgt).float().mean().item())
    r1_e2z = float((sim_64.argmax(dim=0) == idx_tgt).float().mean().item())

    top5_z2e = sim_64.topk(k=min(5, len(val_tasks)), dim=-1).indices
    r5_z2e = float((top5_z2e == idx_tgt.unsqueeze(1)).any(dim=-1).float().mean().item())

    return {
        "unit_sphere_max_norm_deviation": max_norm_dev,
        "primary_4slot_mean_cosine": bootstrap_mean_ci(primary_cos.cpu().tolist(), n_boot=800, seed=seed),
        "two_beat_8slot_mean_cosine": bootstrap_mean_ci(beat_cos.cpu().tolist(), n_boot=800, seed=seed),
        "shuffled_nonmatching_pair_cosine": round(shuffled_cos, 4),
        "per_slot_zh_en_cosine": per_slot_cos,
        "xling_retrieval_64way_zh_to_en_r1": round(r1_z2e, 4),
        "xling_retrieval_64way_en_to_zh_r1": round(r1_e2z, 4),
        "xling_retrieval_64way_zh_to_en_r5": round(r5_z2e, 4),
    }


def run_step3_dual_modality_experiment(
    spec: UniversalAnchorSpec,
    device: torch.device,
    out_dir: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full Step-3 0-CU training & 7-arm evaluation end-to-end."""
    t_start = time.time()

    # 1. Mount Train & Held-Out Anonymized Multi-Type Repositories (`fn_01..fn_24`, 5-shot aligned!)
    res_repo, scanner, train_repo_entries, heldout_cart = build_and_run_subcheck_2b2_repo_scanner(
        device=device, out_dir=out_dir, seed=seed
    )
    train_cart = scanner.build_cartridge_from_entries(
        train_repo_entries, anonymize=True, finetune_steps=140, lr=0.05, temp=0.10
    )
    c_train_u = safe_unit_sphere(train_cart.c_l3_5shot)
    c_held_u = safe_unit_sphere(heldout_cart.c_l3_5shot)
    print(f"[Stage 1] RepoCartridgeScanner 5-shot mounted ({round(time.time() - t_start, 1)}s)", flush=True)

    # 2. Build `Bench-Step3-DualModality` (`64` unseen Val tasks + disjoint Train tasks)
    bench = build_bench_step3_dual_modality(train_repo_entries, heldout_cart, seed=seed)
    train_tasks: List[DualModalitySynthesisTask] = bench["train_tasks"]
    val_tasks: List[DualModalitySynthesisTask] = bench["val_tasks"]
    print(
        f"[Stage 2] Bench-Step3-DualModality built: n_train={len(train_tasks)}, n_val={len(val_tasks)}, "
        f"ast_overlap={bench['ast_template_overlap_count']}, io_overlap={bench['io_overlap_count']}",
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

    # 3. Compile Train tasks into 4-slot targets & canonical 2-beat propositional targets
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

    # Ensure every op appearing in Val L0/L1 closed grammar is inside `allowed_ops` (strictly grammar op names, 0 Val labels)
    for vt in val_tasks:
        cf_v = compile_rich_function_ast(
            ast.parse(vt.gt_source).body[0], source_file=vt.task_id, module_globals=tuple(heldout_cart.fn_ids)
        )
        assert cf_v is not None
        for bv in cf_v.beats:
            if bv.arg0_callee not in heldout_cart.fn_ids:
                allowed_ops.add(bv.op_kind)

    # 4. Train Non-AR Left Brain + Bilingual 4-Slot Propositional Intent Encoder (`Train` ONLY!)
    _train_rich_nonar_left_brain(left_brain, anchor_bank, lb_slots, lb_toks, device=device, epochs=22, seed=seed)

    t_ie0 = time.time()
    intent_stats = train_bilingual_intent_encoder(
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

    # Encode Train & Held-Out L3 behavioral cards with frozen `intent_encoder`
    tr_card_embs = intent_encoder.encode_mounted_l3_cards(train_repo_entries, device=device)
    held_card_embs = intent_encoder.encode_mounted_l3_cards(heldout_cart.entries, device=device)

    # Evaluate Cross-Lingual (`ZH <-> EN`) Proposition Invariance on 64 Unseen Val Tasks!
    xling_report = evaluate_cross_lingual_intent_invariance(
        intent_encoder, val_tasks, c_held_u, held_card_embs, device=device, seed=seed
    )
    print(
        f"[Stage 3] BilingualIntentFrameEncoder trained in {intent_train_sec}s | "
        f"Unseen ZH<->EN 4-Slot Cos={xling_report['primary_4slot_mean_cosine']['mean']:.4f} "
        f"(shuffled={xling_report['shuffled_nonmatching_pair_cosine']:+.4f}, "
        f"64-way R@1 ZH->EN={100*xling_report['xling_retrieval_64way_zh_to_en_r1']:.1f}%)",
        flush=True,
    )

    # 5. Build Dual-Modality Right-Brain Training Records (Round-0 + Faulty-Draft Repair on Train ONLY!)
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

            exec_states = _trace_dual_task_exec_states(
                task, helper_sources=(tr_helpers if is_l3 else ())
            )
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

    # Pack batched training tensors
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

    # 6. Train `DualModalityUniversalRightBrain` with Clean Modality Dropout (`IO-Only`, `NL-Only`, `NL+IO`)!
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

                # Mix ZH / EN encoded beats + 35% noisy canonical 2-beat anchors for compositional robustness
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

    # 7. Evaluate ALL 7 Controlled Arms on the EXACT SAME 64 Unseen Tasks & 8 Unseen Grading Inputs!
    arms_out: Dict[str, Any] = {}

    # Baseline B0: Zero-Parameter Surface Lexical Nearest-Train Retrieval (#080 / #105)
    arms_out["B0_LexicalNearestTrain"] = evaluate_b0_lexical_nearest_train(
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        train_repo_entries=train_repo_entries,
        heldout_entries=heldout_cart.entries,
        seed=seed,
    )

    held_entries = heldout_cart.entries
    held_helpers = list(heldout_cart.helper_sources)
    held_fn_ids = list(heldout_cart.fn_ids)
    held_helper_map = {e.fn_id: e.executable_source for e in held_entries}

    neural_arms_cfg: Tuple[Tuple[str, Optional[str], bool, int, bool], ...] = (
        # (arm_name, nl_lang_or_none, pass_prompt_io, max_repair_rounds, use_prompt_filter)
        ("Arm_A_IO_Only_Blind", None, True, 0, False),
        ("Arm_B_IO_Only_RepairR3", None, True, 3, True),
        ("Arm_C_NL_Only_Blind_ZH", "zh", False, 0, False),
        ("Arm_C_NL_Only_Blind_EN", "en", False, 0, False),
        ("Arm_D_NL_Plus_IO_RepairR3_ZH", "zh", True, 3, True),
        ("Arm_D_NL_Plus_IO_RepairR3_EN", "en", True, 3, True),
    )

    for arm_name, nl_lang, pass_io, r_max, use_pf in neural_arms_cfg:
        syn_v: List[float] = []
        scp_v: List[float] = []
        p_v: List[float] = []
        u8_v: List[float] = []
        rnd_v: List[float] = []
        evl_v: List[float] = []
        g_trigs = 0
        g_beats = 0
        fam_p: Dict[str, List[float]] = {}
        fam_u8: Dict[str, List[float]] = {}
        records: List[Dict[str, Any]] = []

        for task in val_tasks:
            mount_l3 = task.family == "anon_l3_composition"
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
                rb_beh_frozen=(scanner.rb_beh if mount_l3 else None),
            )
            if not use_pf or not pass_io:
                assert res.total_prompt_sandbox_evals == 0

            pred_src = res.final_source
            syn_ok, scp_ok, _ = verify_rich_complete_function(
                pred_src, params=("x", "y"), allowed_globals=held_fn_ids
            )
            syn_v.append(1.0 if syn_ok else 0.0)
            scp_v.append(1.0 if (syn_ok and scp_ok) else 0.0)

            if use_pf and pass_io:
                p_all = res.passed_all_prompt
                p_cnt = res.final_prompt_passed
            else:
                obs_p = evaluate_rich_candidate_on_prompt_io(
                    pred_src, task.prompt_io, helper_map=held_helper_map, allowed_globals=held_fn_ids
                )
                p_all = obs_p.passed_all_prompt
                p_cnt = obs_p.prompt_passed_count

            grade = grade_rich_synthesis_on_unseen(
                pred_src, task.gt_source, task.grade_inputs, helper_sources=held_helpers
            )
            u_all = bool(grade["passed_all"])

            p_v.append(1.0 if p_all else 0.0)
            u8_v.append(1.0 if u_all else 0.0)
            rnd_v.append(float(res.rounds_used))
            evl_v.append(float(res.total_prompt_sandbox_evals))
            g_trigs += res.lb_guard_triggers
            g_beats += res.lb_total_beats
            fam_p.setdefault(task.family, []).append(1.0 if p_all else 0.0)
            fam_u8.setdefault(task.family, []).append(1.0 if u_all else 0.0)

            records.append({
                "task_id": task.task_id,
                "family": task.family,
                "zh_spec": task.zh_spec,
                "en_spec": task.en_spec,
                "prompt_io_repr": [f"({repr(x)}, {repr(y)}) -> {repr(o)}" for x, y, o in task.prompt_io],
                "prompt_total_cases": len(task.prompt_io),
                "prompt_passed_cases": p_cnt,
                "prompt_all_passed": p_all,
                "gt_source": task.gt_source,
                "final_source": pred_src,
                "unseen_passed_cases": grade["passed_cases"],
                "unseen_total_cases": grade["total_cases"],
                "unseen_8of8": u_all,
                "unseen_first_error": grade["first_error"],
                "rounds_used": res.rounds_used,
                "prompt_sandbox_evals": res.total_prompt_sandbox_evals,
            })

        p_mean = sum(p_v) / max(len(p_v), 1)
        u_mean = sum(u8_v) / max(len(u8_v), 1)
        amb_p = sum(fam_p.get("ambig_numeric_branch", [])) / max(len(fam_p.get("ambig_numeric_branch", [])), 1)
        amb_u = sum(fam_u8.get("ambig_numeric_branch", [])) / max(len(fam_u8.get("ambig_numeric_branch", [])), 1)

        arms_out[arm_name] = {
            "arm_name": arm_name,
            "unseen_vec": u8_v,
            "syntax_valid": bootstrap_mean_ci(syn_v, n_boot=800, seed=seed),
            "scope_valid": bootstrap_mean_ci(scp_v, n_boot=800, seed=seed),
            "prompt_pass_rate": bootstrap_mean_ci(p_v, n_boot=800, seed=seed),
            "unseen_8of8_pass1": bootstrap_mean_ci(u8_v, n_boot=800, seed=seed),
            "overall_prompt_overfit_gap": round(p_mean - u_mean, 4),
            "ambig_branch_prompt_overfit_gap": round(amb_p - amb_u, 4),
            "mean_repair_rounds": round(sum(rnd_v) / max(len(rnd_v), 1), 3),
            "mean_prompt_sandbox_evals": round(sum(evl_v) / max(len(evl_v), 1), 3),
            "unseen_grade_sandbox_calls_during_synthesis": 0,
            "lb_guard_trigger_rate": round(g_trigs / max(g_beats, 1), 4),
            "per_family_prompt_pass": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_p.items())},
            "per_family_unseen_8of8": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_u8.items())},
            "records": records,
        }

    # 8. Compute Paired Bootstrap 95% CIs & Cross-Lingual Parity Metrics
    u_b0 = arms_out["B0_LexicalNearestTrain"]["unseen_vec"]
    u_a = arms_out["Arm_A_IO_Only_Blind"]["unseen_vec"]
    u_b = arms_out["Arm_B_IO_Only_RepairR3"]["unseen_vec"]
    u_cz = arms_out["Arm_C_NL_Only_Blind_ZH"]["unseen_vec"]
    u_ce = arms_out["Arm_C_NL_Only_Blind_EN"]["unseen_vec"]
    u_dz = arms_out["Arm_D_NL_Plus_IO_RepairR3_ZH"]["unseen_vec"]
    u_de = arms_out["Arm_D_NL_Plus_IO_RepairR3_EN"]["unseen_vec"]

    deltas = {
        "armD_zh_minus_armB_io_repair": bootstrap_delta_ci(u_dz, u_b, n_boot=800, seed=seed),
        "armD_en_minus_armB_io_repair": bootstrap_delta_ci(u_de, u_b, n_boot=800, seed=seed),
        "armD_zh_minus_armC_nl_blind_zh": bootstrap_delta_ci(u_dz, u_cz, n_boot=800, seed=seed),
        "armD_en_minus_armC_nl_blind_en": bootstrap_delta_ci(u_de, u_ce, n_boot=800, seed=seed),
        "armD_zh_minus_armA_io_blind": bootstrap_delta_ci(u_dz, u_a, n_boot=800, seed=seed),
        "armD_zh_minus_B0_lexical": bootstrap_delta_ci(u_dz, u_b0, n_boot=800, seed=seed),
        "armD_en_minus_B0_lexical": bootstrap_delta_ci(u_de, u_b0, n_boot=800, seed=seed),
        "xling_parity_armD_zh_minus_en": bootstrap_delta_ci(u_dz, u_de, n_boot=800, seed=seed),
        "xling_parity_armC_zh_minus_en": bootstrap_delta_ci(u_cz, u_ce, n_boot=800, seed=seed),
    }

    task_level_d_agree = sum(1.0 for az, ae in zip(u_dz, u_de) if az == ae) / max(len(u_dz), 1)
    xling_report["armD_zh_vs_en_task_agreement_rate"] = round(task_level_d_agree, 4)
    xling_report["armD_zh_unseen_8of8"] = round(sum(u_dz) / max(len(u_dz), 1), 4)
    xling_report["armD_en_unseen_8of8"] = round(sum(u_de) / max(len(u_de), 1), 4)
    xling_report["armC_zh_unseen_8of8"] = round(sum(u_cz) / max(len(u_cz), 1), 4)
    xling_report["armC_en_unseen_8of8"] = round(sum(u_ce) / max(len(u_ce), 1), 4)

    # 9. Build >= 8 Side-by-Side Verbatim Comparisons (2+ per family where Arm_D passes 8/8 & improves over Arm_B!)
    recs_b = {r["task_id"]: r for r in arms_out["Arm_B_IO_Only_RepairR3"]["records"]}
    recs_cz = {r["task_id"]: r for r in arms_out["Arm_C_NL_Only_Blind_ZH"]["records"]}
    recs_ce = {r["task_id"]: r for r in arms_out["Arm_C_NL_Only_Blind_EN"]["records"]}
    recs_dz = {r["task_id"]: r for r in arms_out["Arm_D_NL_Plus_IO_RepairR3_ZH"]["records"]}
    recs_de = {r["task_id"]: r for r in arms_out["Arm_D_NL_Plus_IO_RepairR3_EN"]["records"]}

    side_by_side_showcase: List[Dict[str, Any]] = []
    fam_counts: Dict[str, int] = {}

    # Pass 1: Prioritize tasks where Arm_D (both ZH & EN) achieves 8/8 AND Arm_B fails on unseen (classic disambiguation/string-edit rescue!)
    for vt in val_tasks:
        tid = vt.task_id
        rb_i, rcz_i, rce_i, rdz_i, rde_i = recs_b[tid], recs_cz[tid], recs_ce[tid], recs_dz[tid], recs_de[tid]
        if rdz_i["unseen_8of8"] and rde_i["unseen_8of8"] and (not rb_i["unseen_8of8"]):
            if fam_counts.get(vt.family, 0) < 3 and len(side_by_side_showcase) < 10:
                side_by_side_showcase.append({
                    "task_id": tid,
                    "family": vt.family,
                    "zh_spec": vt.zh_spec,
                    "en_spec": vt.en_spec,
                    "prompt_io_repr": rdz_i["prompt_io_repr"],
                    "arm_B_io_only_repair": {
                        "source": rb_i["final_source"],
                        "prompt_score": f"{rb_i['prompt_passed_cases']}/{rb_i['prompt_total_cases']}",
                        "unseen_score": f"{rb_i['unseen_passed_cases']}/{rb_i['unseen_total_cases']}",
                        "first_error": rb_i["unseen_first_error"],
                    },
                    "arm_C_nl_only_blind_zh": {
                        "source": rcz_i["final_source"],
                        "unseen_score": f"{rcz_i['unseen_passed_cases']}/{rcz_i['unseen_total_cases']}",
                    },
                    "arm_C_nl_only_blind_en": {
                        "source": rce_i["final_source"],
                        "unseen_score": f"{rce_i['unseen_passed_cases']}/{rce_i['unseen_total_cases']}",
                    },
                    "arm_D_nl_plus_io_repair_zh": {
                        "source": rdz_i["final_source"],
                        "rounds_used": rdz_i["rounds_used"],
                        "prompt_score": f"{rdz_i['prompt_passed_cases']}/{rdz_i['prompt_total_cases']}",
                        "unseen_score": f"{rdz_i['unseen_passed_cases']}/{rdz_i['unseen_total_cases']}",
                    },
                    "arm_D_nl_plus_io_repair_en": {
                        "source": rde_i["final_source"],
                        "rounds_used": rde_i["rounds_used"],
                        "prompt_score": f"{rde_i['prompt_passed_cases']}/{rde_i['prompt_total_cases']}",
                        "unseen_score": f"{rde_i['unseen_passed_cases']}/{rde_i['unseen_total_cases']}",
                    },
                })
                fam_counts[vt.family] = fam_counts.get(vt.family, 0) + 1

    # Pass 2: Top up to >= 8 if needed from any Arm_D 8/8 tasks
    if len(side_by_side_showcase) < 8:
        shown_ids = {s["task_id"] for s in side_by_side_showcase}
        for vt in val_tasks:
            tid = vt.task_id
            if tid in shown_ids:
                continue
            rb_i, rcz_i, rce_i, rdz_i, rde_i = recs_b[tid], recs_cz[tid], recs_ce[tid], recs_dz[tid], recs_de[tid]
            if rdz_i["unseen_8of8"] or rde_i["unseen_8of8"]:
                side_by_side_showcase.append({
                    "task_id": tid,
                    "family": vt.family,
                    "zh_spec": vt.zh_spec,
                    "en_spec": vt.en_spec,
                    "prompt_io_repr": rdz_i["prompt_io_repr"],
                    "arm_B_io_only_repair": {
                        "source": rb_i["final_source"],
                        "prompt_score": f"{rb_i['prompt_passed_cases']}/{rb_i['prompt_total_cases']}",
                        "unseen_score": f"{rb_i['unseen_passed_cases']}/{rb_i['unseen_total_cases']}",
                        "first_error": rb_i["unseen_first_error"],
                    },
                    "arm_C_nl_only_blind_zh": {
                        "source": rcz_i["final_source"],
                        "unseen_score": f"{rcz_i['unseen_passed_cases']}/{rcz_i['unseen_total_cases']}",
                    },
                    "arm_C_nl_only_blind_en": {
                        "source": rce_i["final_source"],
                        "unseen_score": f"{rce_i['unseen_passed_cases']}/{rce_i['unseen_total_cases']}",
                    },
                    "arm_D_nl_plus_io_repair_zh": {
                        "source": rdz_i["final_source"],
                        "rounds_used": rdz_i["rounds_used"],
                        "prompt_score": f"{rdz_i['prompt_passed_cases']}/{rdz_i['prompt_total_cases']}",
                        "unseen_score": f"{rdz_i['unseen_passed_cases']}/{rdz_i['unseen_total_cases']}",
                    },
                    "arm_D_nl_plus_io_repair_en": {
                        "source": rde_i["final_source"],
                        "rounds_used": rde_i["rounds_used"],
                        "prompt_score": f"{rde_i['prompt_passed_cases']}/{rde_i['prompt_total_cases']}",
                        "unseen_score": f"{rde_i['unseen_passed_cases']}/{rde_i['unseen_total_cases']}",
                    },
                })
                if len(side_by_side_showcase) >= 8:
                    break

    # Collect >= 3 Honest Residual Failure Cases (from Arm_D_ZH / Arm_D_EN first, supplemented by Arm_C blind if Arm_D < 3)
    honest_failures: List[Dict[str, Any]] = []
    seen_fail_ids: Set[str] = set()
    for arm_lbl, r_map in (("Arm_D_NL_Plus_IO_RepairR3_ZH", recs_dz), ("Arm_D_NL_Plus_IO_RepairR3_EN", recs_de)):
        for vt in val_tasks:
            rec_f = r_map[vt.task_id]
            if not rec_f["unseen_8of8"] and vt.task_id not in seen_fail_ids:
                seen_fail_ids.add(vt.task_id)
                honest_failures.append({
                    "task_id": vt.task_id,
                    "family": vt.family,
                    "arm": arm_lbl,
                    "zh_spec": vt.zh_spec,
                    "en_spec": vt.en_spec,
                    "prompt_score": f"{rec_f['prompt_passed_cases']}/{rec_f['prompt_total_cases']}",
                    "unseen_score": f"{rec_f['unseen_passed_cases']}/{rec_f['unseen_total_cases']}",
                    "first_error": rec_f["unseen_first_error"],
                    "final_source": rec_f["final_source"],
                    "gt_source": rec_f["gt_source"],
                })
                if len(honest_failures) >= 4:
                    break
        if len(honest_failures) >= 4:
            break

    if len(honest_failures) < 3:
        for vt in val_tasks:
            rec_c = recs_cz[vt.task_id]
            if not rec_c["unseen_8of8"] and vt.task_id not in seen_fail_ids:
                seen_fail_ids.add(vt.task_id)
                honest_failures.append({
                    "task_id": vt.task_id,
                    "family": vt.family,
                    "arm": "Arm_C_NL_Only_Blind_ZH (pre-repair blind residual failure)",
                    "zh_spec": vt.zh_spec,
                    "en_spec": vt.en_spec,
                    "prompt_score": f"{rec_c['prompt_passed_cases']}/{rec_c['prompt_total_cases']}",
                    "unseen_score": f"{rec_c['unseen_passed_cases']}/{rec_c['unseen_total_cases']}",
                    "first_error": rec_c["unseen_first_error"],
                    "final_source": rec_c["final_source"],
                    "gt_source": rec_c["gt_source"],
                })
                if len(honest_failures) >= 3:
                    break

    for arm_d in arms_out.values():
        arm_d.pop("unseen_vec", None)

    return {
        "task_id": "code_anchor_step3_nl_spec_plus_io_universal_brain_bridge_145",
        "device": str(device),
        "seed": seed,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "intent_encoder_train_sec": intent_train_sec,
        "right_brain_train_sec": rb_train_sec,
        "intent_train_stats": intent_stats,
        "spec": {
            "num_slots": spec.num_slots,
            "slot_dim": spec.slot_dim,
            "flat_dim": spec.flat_dim,
            "max_beat_tokens": spec.max_beat_tokens,
            "unit_sphere_per_slot": spec.unit_sphere_per_slot,
        },
        "benchmark_audit": {
            "n_train_tasks": len(train_tasks),
            "n_val_tasks": len(val_tasks),
            "families": list(STEP3_FAMILIES),
            "tasks_per_val_family": 16,
            "ast_template_overlap_count": bench["ast_template_overlap_count"],
            "io_overlap_count": bench["io_overlap_count"],
            "unseen_grade_inputs_per_task": 8,
            "unseen_grade_calls_during_synthesis": 0,
            "heldout_repo_5shot_r1": res_repo["arms"]["Arm_AutoScanner_5Shot"]["func_r1"]["mean"],
        },
        "cross_lingual_invariance": xling_report,
        "arms": arms_out,
        "deltas": deltas,
        "verbatim_side_by_side_showcase": side_by_side_showcase,
        "verbatim_honest_failures": honest_failures,
    }


# ---------------------------------------------------------------------------
# 5. Markdown Report Renderer & CLI Entrypoint
# ---------------------------------------------------------------------------


def _fmt_pct_ci(ci: Dict[str, Any]) -> str:
    return f"{100.0 * ci['mean']:.2f}% [{100.0 * ci['ci_lo']:.2f}%, {100.0 * ci['ci_hi']:.2f}%]"


def _fmt_pp_ci(ci: Dict[str, Any]) -> str:
    return f"{100.0 * ci['mean']:+.2f}pp [{100.0 * ci['ci_lo']:+.2f}pp, {100.0 * ci['ci_hi']:+.2f}pp]"


def render_step3_markdown_report(rep: Dict[str, Any]) -> str:
    aud = rep["benchmark_audit"]
    xl = rep["cross_lingual_invariance"]
    arms = rep["arms"]
    dlt = rep["deltas"]

    lines: List[str] = [
        "# Step-3 0-CU Bilingual (`ZH` & `EN`) Propositional Intent + Prompt-I/O Universal Brain Bridge Report (`#145`)",
        "",
        f"- **Device**: `{rep['device']}` | **Seed**: `{rep['seed']}` | **Total Wall Time**: `{rep['total_elapsed_sec']}s` (`0 CU`, `HF_HUB_OFFLINE=1`)",
        f"- **Universal Geometry**: `UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)`",
        "- **Boundary Invariant**: `0` edits and `0` reverse imports in `model/` or `training/` (`GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, `_fp32_guard` reused strictly one-way).",
        f"- **Anti-Cheat Audit (`#076` / `#080` / `#143`)**: `n_train={aud['n_train_tasks']}`, `n_val={aud['n_val_tasks']}` (`16 x 4` families), `ast_template_overlap={aud['ast_template_overlap_count']}`, `io_overlap={aud['io_overlap_count']}`, `unseen_grade_calls_during_synthesis={aud['unseen_grade_calls_during_synthesis']}`.",
        "",
        "---",
        "",
        "## 1. Cross-Lingual (`ZH <-> EN`) 4-Slot Propositional Frame Invariance (`64` Unseen Val Tasks)",
        "",
        f"- **Unit-Sphere Max Norm Deviation (`||z||_2 - 1`)**: `{xl['unit_sphere_max_norm_deviation']:.2e}`",
        f"- **Primary 4-Slot `ZH <-> EN` Cosine (`Unseen Paraphrased Val`)**: `{xl['primary_4slot_mean_cosine']['mean']:.4f}` (`[{xl['primary_4slot_mean_cosine']['ci_lo']:.4f}, {xl['primary_4slot_mean_cosine']['ci_hi']:.4f}]`) vs Shuffled Non-Matching Baseline `{xl['shuffled_nonmatching_pair_cosine']:+.4f}`",
        f"- **2-Beat Compositional `ZH <-> EN` Cosine**: `{xl['two_beat_8slot_mean_cosine']['mean']:.4f}` (`[{xl['two_beat_8slot_mean_cosine']['ci_lo']:.4f}, {xl['two_beat_8slot_mean_cosine']['ci_hi']:.4f}]`)",
        f"- **Per-Slot `ZH <-> EN` Cosine**: `{xl['per_slot_zh_en_cosine']}`",
        f"- **64-Way Unseen Cross-Lingual Retrieval**: `ZH -> EN R@1 = {100.0 * xl['xling_retrieval_64way_zh_to_en_r1']:.2f}%` (`R@5 = {100.0 * xl['xling_retrieval_64way_zh_to_en_r5']:.2f}%`), `EN -> ZH R@1 = {100.0 * xl['xling_retrieval_64way_en_to_zh_r1']:.2f}%`",
        f"- **End-to-End `ZH` vs `EN` Synthesis Parity (`Arm_D`)**: `ZH = {100.0 * xl['armD_zh_unseen_8of8']:.2f}%` vs `EN = {100.0 * xl['armD_en_unseen_8of8']:.2f}%` (Task-level agreement `{100.0 * xl['armD_zh_vs_en_task_agreement_rate']:.2f}%`, Paired Delta `{_fmt_pp_ci(dlt['xling_parity_armD_zh_minus_en'])}`)",
        "",
        "---",
        "",
        "## 2. Controlled 7-Arm Synthesis Scorecard (`64` Unseen Tasks, `8` Unseen Grading Inputs)",
        "",
        "| Controlled Arm | Syntax Valid | Scope Valid | Prompt Pass (`2-3` shots) | **Unseen `8/8` Exec Pass@1** | Overall Overfit Gap | `ambig_branch` Overfit Gap | Mean Rounds | Mean Prompt Evals |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    arm_order = (
        "B0_LexicalNearestTrain",
        "Arm_A_IO_Only_Blind",
        "Arm_B_IO_Only_RepairR3",
        "Arm_C_NL_Only_Blind_ZH",
        "Arm_C_NL_Only_Blind_EN",
        "Arm_D_NL_Plus_IO_RepairR3_ZH",
        "Arm_D_NL_Plus_IO_RepairR3_EN",
    )
    for anm in arm_order:
        ad = arms[anm]
        lines.append(
            f"| `{anm}` | {_fmt_pct_ci(ad['syntax_valid'])} | {_fmt_pct_ci(ad['scope_valid'])} | "
            f"{_fmt_pct_ci(ad['prompt_pass_rate'])} | **{_fmt_pct_ci(ad['unseen_8of8_pass1'])}** | "
            f"{100.0 * ad['overall_prompt_overfit_gap']:+.1f}pp | {100.0 * ad['ambig_branch_prompt_overfit_gap']:+.1f}pp | "
            f"{ad['mean_repair_rounds']:.2f} | {ad['mean_prompt_sandbox_evals']:.2f} |"
        )

    lines.extend([
        "",
        "### Paired Bootstrap 95% CIs (`Unseen 8/8 Exec Pass@1`)",
        f"- **`Arm_D (NL+IO+Repair ZH)` - `Arm_B (IO-Only Repair R3)`**: `{_fmt_pp_ci(dlt['armD_zh_minus_armB_io_repair'])}`",
        f"- **`Arm_D (NL+IO+Repair EN)` - `Arm_B (IO-Only Repair R3)`**: `{_fmt_pp_ci(dlt['armD_en_minus_armB_io_repair'])}`",
        f"- **`Arm_D (NL+IO+Repair ZH)` - `Arm_C (NL-Only Blind ZH)`**: `{_fmt_pp_ci(dlt['armD_zh_minus_armC_nl_blind_zh'])}`",
        f"- **`Arm_D (NL+IO+Repair EN)` - `Arm_C (NL-Only Blind EN)`**: `{_fmt_pp_ci(dlt['armD_en_minus_armC_nl_blind_en'])}`",
        f"- **`Arm_D (NL+IO+Repair ZH)` - `B0_LexicalNearestTrain`**: `{_fmt_pp_ci(dlt['armD_zh_minus_B0_lexical'])}`",
        f"- **Cross-Lingual Parity (`Arm_D_ZH - Arm_D_EN`)**: `{_fmt_pp_ci(dlt['xling_parity_armD_zh_minus_en'])}`",
        "",
        "---",
        "",
        "## 3. Per-Family `Unseen 8/8 Exec Pass@1` (& `Prompt Pass`) Breakdown",
        "",
        "| Controlled Arm | `ambig_numeric_branch` (Unseen / Prompt) | `multi_edit_string` (Unseen / Prompt) | `list_loop_and_dict` (Unseen / Prompt) | `anon_l3_composition` (Unseen / Prompt) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for anm in arm_order:
        ad = arms[anm]
        fu = ad["per_family_unseen_8of8"]
        fp = ad["per_family_prompt_pass"]
        cells = [
            f"**{100.0 * fu.get(f, 0.0):.1f}%** ({100.0 * fp.get(f, 0.0):.1f}%)"
            for f in STEP3_FAMILIES
        ]
        lines.append(f"| `{anm}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Verbatim Side-by-Side Showcase (`Arm_B IO-Only` vs `Arm_C NL-Only` vs `Arm_D NL+IO+Repair`)",
        "",
    ])

    for idx, item in enumerate(rep["verbatim_side_by_side_showcase"], start=1):
        ab = item["arm_B_io_only_repair"]
        acz = item["arm_C_nl_only_blind_zh"]
        adz = item["arm_D_nl_plus_io_repair_zh"]
        ade = item["arm_D_nl_plus_io_repair_en"]
        lines.extend([
            f"### Case #{idx}: `{item['task_id']}` (`{item['family']}`)",
            f"- **ZH Spec**: {item['zh_spec']}",
            f"- **EN Spec**: {item['en_spec']}",
            f"- **Small Prompt I/O**: `{'; '.join(item['prompt_io_repr'])}`",
            f"- **`Arm_B (IO-Only Repair R=3)`** (`prompt={ab['prompt_score']}`, `unseen={ab['unseen_score']}`, err: `{ab['first_error']}`):",
            "```python",
            ab["source"],
            "```",
            f"- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen={acz['unseen_score']}`):",
            "```python",
            acz["source"],
            "```",
            f"- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen={adz['unseen_score']}` in `r={adz['rounds_used']}` | `EN unseen={ade['unseen_score']}` in `r={ade['rounds_used']}`):",
            "```python",
            adz["source"],
            "```",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 5. Honest Residual Failure Cases",
        "",
    ])
    for idx, fl in enumerate(rep["verbatim_honest_failures"], start=1):
        lines.extend([
            f"### Failure #{idx}: `{fl['task_id']}` (`{fl['family']}`, `{fl['arm']}`, `prompt={fl['prompt_score']}`, `unseen={fl['unseen_score']}`)",
            f"- **ZH Spec**: {fl['zh_spec']}",
            f"- **EN Spec**: {fl['en_spec']}",
            f"- **First Unseen Grading Error**: `{fl['first_error']}`",
            "- **Generated Candidate**:",
            "```python",
            fl["final_source"],
            "```",
            "- **Ground Truth**:",
            "```python",
            fl["gt_source"],
            "```",
            "",
        ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step-3 0-CU Bilingual NL + Prompt-I/O Dual-Modality Probe")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="code_anchor/probes/results/step3_dual_modality_145",
    )
    args = parser.parse_args()

    device = select_device(args.device)
    spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
    print(f"[Step-3 Dual-Modality NL+IO Universal Bridge Probe #145] device={device} seed={args.seed}", flush=True)

    report = run_step3_dual_modality_experiment(spec=spec, device=device, out_dir=args.out_dir, seed=args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "step3_report.json")
    md_path = os.path.join(args.out_dir, "step3_report.md")
    with open(json_path, "w", encoding="utf-8") as fj:
        json.dump(report, fj, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as fm:
        fm.write(render_step3_markdown_report(report))

    arms = report["arms"]
    xl = report["cross_lingual_invariance"]
    print(
        f"\n[Step-3 Complete] total={report['total_elapsed_sec']}s | "
        f"XLing 4-Slot Cos={xl['primary_4slot_mean_cosine']['mean']:.4f} (R@1 ZH->EN={100*xl['xling_retrieval_64way_zh_to_en_r1']:.1f}%) | "
        f"Unseen 8/8: B0={100*arms['B0_LexicalNearestTrain']['unseen_8of8_pass1']['mean']:.2f}% | "
        f"ArmA(IO-Blind)={100*arms['Arm_A_IO_Only_Blind']['unseen_8of8_pass1']['mean']:.2f}% | "
        f"ArmB(IO-RepR3)={100*arms['Arm_B_IO_Only_RepairR3']['unseen_8of8_pass1']['mean']:.2f}% | "
        f"ArmC(NL-ZH/EN)={100*arms['Arm_C_NL_Only_Blind_ZH']['unseen_8of8_pass1']['mean']:.2f}%/"
        f"{100*arms['Arm_C_NL_Only_Blind_EN']['unseen_8of8_pass1']['mean']:.2f}% | "
        f"ArmD(NL+IO+Rep ZH/EN)={100*arms['Arm_D_NL_Plus_IO_RepairR3_ZH']['unseen_8of8_pass1']['mean']:.2f}%/"
        f"{100*arms['Arm_D_NL_Plus_IO_RepairR3_EN']['unseen_8of8_pass1']['mean']:.2f}%",
        flush=True,
    )
    print(f"  JSON: {json_path}", flush=True)
    print(f"  MD:   {md_path}", flush=True)


if __name__ == "__main__":
    main()
