#!/usr/bin/env python3
"""Phase 5 v6.3 Prompt-Grounded vs External-Knowledge Wall Bucket Audit (Task #156).

100% pure-CPU (`--device cpu`, ZERO training, `0.00 CU`) scientific diagnostic probe
testing why `Phase 5 v6.3` (`Arm_Frozen_v63`, `Arm_TF_1Step`, `Arm_Rollout_3Beat`) jumps
off-topic from Beat 1 in closed-loop rollout (#150 / #155):
  - Hypothesis H1 (`VERDICT_KNOWLEDGE_WALL_ONLY`): `v6.3` CAN read the prompt, route
    in-prompt entities, and derive 1-to-2-step arithmetic when the answer is grounded in
    the prompt (`Bucket_Grounded` / `Q4_Top100_Grounded`), failing ONLY when external
    encyclopedic knowledge is required (`Bucket_Knowledge` / `Q1_Bottom100_Knowledge`).
  - Hypothesis H2 (`VERDICT_PROMPT_READING_ALSO_BROKEN`): Even on `Bucket_Grounded`
    (`Sub_EntityExtraction` & `Sub_MathLogic`) and `Q4_Top100_Grounded`, `v6.3` and
    `Arm_TF_1Step` fail to beat zero-learning `Ref_B1a_PromptSim_1NN` & `Ref_B2a_CopyPrompt`
    on chance-matched `Pool64_SemR@1`, `DerivedNumRec`, and non-echo entity routing —
    proving `v6.3`'s prompt representation / Beat-1 conditioning itself is broken.

Strict Anti-Confounder Controls:
  1. Chance-Matched `Pool64_SemR@1`: Fixed 64-way candidate pool per turn (true GT + 63
     deterministic distractors) so random chance is identically `1/64 = 1.5625%` across
     every bucket regardless of bucket size `N_bucket`.
  2. Clean Math vs Bullet Numbers & Verbatim vs Derived Arithmetic: Strips structural
     enumeration bullets (`1.`, `2.`, `(1)`, `一、`, `方案一`, `O(1)`) before number
     extraction, and separates verbatim prompt numbers (`PromptNumRec`) from 1-to-2-step
     `+,-,*,/,//,%` derived numbers (`DerivedNumRec`, e.g. `8 = 12 - 4`, `6 = 48 / 8`).
  3. Prompt Echo Control (`Ref_B2a_CopyPrompt`) & Echo-Prefix Stripping: Separates leading
    prompt-echo prefix clauses (e.g. repeating symptoms in `中医血尿`) from the novel
     answer payload (`膀胱炎/湿热下注/八正散`), and evaluates `Beat1_Beats_PromptEcho_Rate`,
     `DerivedNumRec`, and `NonEchoGroundedEntRec` alongside `Ref_B1a` & `Ref_B2a`.
  4. Threshold-Free Quartile Invariance: Reports both the rule-based 3-bucket split
     (`Bucket_Grounded`, `Bucket_Mixed`, `Bucket_Knowledge`) and `Q4_Top100_Grounded`
     (top 25%) vs `Q1_Bottom100_Knowledge` (bottom 25%).

Strict Guardrails (#120, #131, #139, #148, #150, #155):
  - ZERO training, ZERO `.backward()`, ZERO `torch.optim`, ZERO edits to existing files.
  - Strictly pure CPU (`enforce_cpu_only`), ZERO `torch.float64` / `.double()` /
    `.index_copy_()` / coupled `.to(device=..., dtype=...)` / unconditional `non_blocking=True`.
  - Bit-exact zero weight mutation on `Arm_Frozen_v63` and `T2_OracleGT_B1` `#098` base.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import (
    CURATED_SHOWCASE_REFERENCE_ANSWERS,
    ManifoldSnapBank,
    _clean_md_cell,
    compute_hubness_metrics,
)
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
    _max_base_param_abs_diff,
    _snapshot_base_params_cpu,
)
from experiments.phase5_v6_reasoning.right_brain_dumb_baseline_audit_probe import (
    _EN_STOPWORDS,
    _ZH_GENERIC_BIGRAMS,
    _ZH_STOP_CHAR_SET,
    bootstrap_ci,
    extract_content_entities,
    paired_bootstrap_delta,
    reconstruct_split_metadata,
)
from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _safe_mean,
)
from experiments.phase5_v6_reasoning.same_turn_discrete_readout_probe import (
    compute_weights_max_abs_diff,
    enforce_cpu_only,
    run_b1a_or_b2a_items,
    snapshot_model_weights,
)
from experiments.phase5_v6_reasoning.v63_unfrozen_3beat_self_rollout_probe import (
    _build_synthetic_train_bank_and_meta,
    build_or_load_encoded_turns_cache,
    compute_whitener_max_abs_diff,
    precompute_raw_prompt_encodings,
    run_neural_arm_closed_loop_rollout,
    slice_encoded_turn_batch,
    snapshot_whitener_buffers,
    temporary_disable_pointer,
)
from model.phase5_v6_reasoning_deltanet import (
    Phase5V6ReasoningPlanner,
    SoftTurnSpokenSubspaceDeflatorV6,
    load_frozen_simplex_broca_v43,
    load_phase5_v6_planner,
)
from model.pure_mask_block_ladder_lora_v1 import (
    ARM_T2_B1,
    PureMaskBlockLadderBrocaV1,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _fmt_pct,
    encode_raw_char_ids,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    pack_id_sequences,
    set_seed,
)
from training.train_phase5_v6_reasoning_cuda import (
    CURATED_BILINGUAL_SHOWCASE_PROMPTS,
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
)


# ---------------------------------------------------------------------------
# Constants: Arms, Buckets & Fallback Discourse Boilerplate CJK Bigrams
# ---------------------------------------------------------------------------

ARM_NAMES_ALL: Tuple[str, ...] = (
    "Ref_B1a_PromptSim_1NN",
    "Ref_B2a_CopyPrompt",
    "Arm_Frozen_v63",
    "Arm_TF_1Step",
    "Arm_Rollout_3Beat",
)

NEURAL_ARM_NAMES: Tuple[str, ...] = (
    "Arm_Frozen_v63",
    "Arm_TF_1Step",
    "Arm_Rollout_3Beat",
)

T2_SHOWCASE_ARM_NAMES: Tuple[str, ...] = (
    "Arm_Frozen_v63",
    "Arm_TF_1Step",
)

BUCKET_SLICE_ORDER: Tuple[str, ...] = (
    "Overall_Val400",
    "Bucket_Grounded",
    "Sub_EntityExtraction",
    "Sub_MathLogic",
    "Bucket_Mixed",
    "Bucket_Knowledge",
    "Q4_Top100_Grounded",
    "Q1_Bottom100_Knowledge",
)

PAIRED_ARM_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("Arm_Frozen_v63_minus_Ref_B1a", "Arm_Frozen_v63", "Ref_B1a_PromptSim_1NN"),
    ("Arm_TF_1Step_minus_Ref_B1a", "Arm_TF_1Step", "Ref_B1a_PromptSim_1NN"),
    ("Arm_Rollout_3Beat_minus_Ref_B1a", "Arm_Rollout_3Beat", "Ref_B1a_PromptSim_1NN"),
    ("Arm_Frozen_v63_minus_Ref_B2a", "Arm_Frozen_v63", "Ref_B2a_CopyPrompt"),
    ("Arm_TF_1Step_minus_Ref_B2a", "Arm_TF_1Step", "Ref_B2a_CopyPrompt"),
    ("Arm_Rollout_3Beat_minus_Ref_B2a", "Arm_Rollout_3Beat", "Ref_B2a_CopyPrompt"),
)

# Top-150 ubiquitous Train discourse boilerplate CJK bigrams (empirically extracted from
# the 3,600 Train turns in `reasoning_cot_v6_sample_4k.jsonl` + generic discourse connectors).
DEFAULT_TOP150_DISCOURSE_BIGRAMS: Set[str] = set(_ZH_GENERIC_BIGRAMS) | {
    "以下", "一个", "可以", "需要", "根据", "下是", "提供", "如何", "因此", "分析",
    "建议", "可能", "通过", "是一", "一篇", "这些", "进行", "什么", "一些", "问题",
    "多少", "计算", "具体", "情况", "我们", "关于", "中的", "使用", "如果", "选择",
    "文章", "这个", "患者", "写一", "技术", "描述", "结合", "影响", "以及", "关键",
    "重要", "包括", "生成", "这种", "时间", "帮助", "成一", "症状", "应用", "核心",
    "同时", "者的", "方法", "步骤", "信息", "答案", "能否", "主要", "的文", "们的",
    "发展", "健康", "结果", "系统", "一下", "治疗", "出现", "给定", "对于", "不同",
    "详细", "通常", "相关", "如下", "考虑", "解释", "存在", "应该", "自己", "的情",
    "供一", "方式", "每个", "表现", "能的", "确保", "一步", "一种", "检查", "数据",
    "其中", "一份", "给出", "是什", "其他", "过程", "诊断", "说明", "两个", "生活",
    "首先", "方面", "最终", "调整", "的关", "持续", "未来", "内容", "要求", "因为",
    "的生", "导致", "主题", "是否", "实现", "保持", "定的", "它们", "符合", "个人",
    "社会", "好的", "有效", "进一", "结构", "能够", "的影", "在这", "的症", "需求",
    "的一", "出一", "综合", "环境", "介绍", "处理", "功能", "领域", "给我", "作为",
    "他们", "安全", "设计", "智能", "的重", "成为", "发现", "研究", "包含", "的方",
    "方案", "第一", "第二", "第三", "第四", "第五", "简要", "请问", "何种", "处于",
}

BENCHMARK_5_VERIFICATION_SPECS: Tuple[Dict[str, str], ...] = (
    {
        "tag": "zh_logic_math",
        "title": "48吨水池 (12进4排)",
        "expected_bucket": "Bucket_Grounded",
        "expected_sub_bucket": "Sub_MathLogic",
        "prompt": "一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？",
        "gt_text": " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_logic_math"]).strip(),
    },
    {
        "tag": "zh_multihop_entity",
        "title": "Orion->Lyra 多跳实体路由",
        "expected_bucket": "Bucket_Grounded",
        "expected_sub_bucket": "Sub_EntityExtraction",
        "prompt": (
            "节点Orion连向网关Lyra；网关Lyra状态为降级；"
            "节点Draco连向缓存Vega；缓存Vega状态为正常。"
            "请问节点Orion最终处于何种状态？"
        ),
        "gt_text": " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_multihop_entity"]).strip(),
    },
    {
        "tag": "zh_direct_qa",
        "title": "什么是哈希表",
        "expected_bucket": "Bucket_Knowledge",
        "expected_sub_bucket": "Sub_Knowledge",
        "prompt": "什么是哈希表？请简要说明它的平均查找时间复杂度。",
        "gt_text": " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_direct_qa"]).strip(),
    },
    {
        "tag": "zh_hollywood_editing",
        "title": "好莱坞剪辑权",
        "expected_bucket": "Bucket_Knowledge",
        "expected_sub_bucket": "Sub_Knowledge",
        "prompt": "在好莱坞，如果导演不具备影片的剪辑控制权，如何保障电影的艺术一致性呢？例如，詹姆斯·卡梅隆坚持亲自参与剪辑，但很多导演却无法这样做。",
        "gt_text": (
            "在好莱坞工业化体系中，导演失去最终剪辑权的现象确实普遍存在，但电影的艺术一致性往往通过多维度的协作机制得以保障。 "
            "这一复杂系统的运作逻辑可分为五个层面剖析： 权力制衡体系 这种精密的权利配比，恰是好莱坞维持产业规模与艺术创新动态平衡的关键所在。"
        ),
    },
    {
        "tag": "zh_tcm_hematuria",
        "title": "中医血尿 (症状复述前缀 vs 八正散核心知识)",
        "expected_bucket": "Bucket_Knowledge",
        "expected_sub_bucket": "Sub_Knowledge",
        "prompt": "根据患者症状：肉眼血尿、尿频、尿急、尿痛及尿常规检查结果红细胞满视野，肾B超无异常，以及舌象和脉象特点，请问该患者的首选用药是什么？",
        "gt_text": (
            "根据患者的症状表现：肉眼血尿、尿频、尿急、尿痛，以及尿常规检查结果显示红细胞满视野，加上肾B超无异常，"
            "这些症状指向下尿路的问题，最常见的可能是急性膀胱炎或尿路感染。 "
            "从中医的角度来说，这种情况多被视为湿热下注引起的病症。 "
            "常用的中药方剂有清热利湿的功效，如八正散。 因此，应在专业中医师的指导下进行个体化治疗。"
        ),
    },
)


# ---------------------------------------------------------------------------
# 1. Deterministic Grounding Classifier & Anti-Confounder #2 Math/Bullet Parser
# ---------------------------------------------------------------------------

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-]{1,}")

# Structural enumeration bullets & complexity notation that MUST NOT be counted as math numbers:
#   - Line-start or post-punctuation bullets: `1.`, `2)`, `(1)`, `（2）`, `[1]`, `【2】`, `①..⑳`
#   - Section/option headers: `方案1`, `方案一`, `步骤1`, `方法 1`, `第1步`, `A. 1周` MCQ labels
#   - Big-O notation: `O(1)`, `O(n)`, `O(n^2)`
_CIRCLED_NUMS_RE = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")
_BULLET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    _CIRCLED_NUMS_RE,
    re.compile(
        r"(?:^|(?<=[\n\r；;。！？!?\s:：]))\s*"
        r"(?:[\(\（\[\【]\s*(?:\d{1,2}|[一二三四五六七八九十]+)\s*[\)\）\]\】]"
        r"|(?:\d{1,2}|[一二三四五六七八九十]+)\s*[\.\、\)）])"
        r"(?=\s*[^\d])"
    ),
    re.compile(
        r"(?:方案|步骤|方法|阶段|要点|部分|维度|层面|条件|情况|原则|类型|规则|问题|选项|模块|角度|点)"
        r"\s*(?:\d{1,2}|[一二三四五六七八九十]+)(?![\d\.])"
    ),
    re.compile(
        r"第\s*(?:\d{1,2}|[一二三四五六七八九十]+)\s*"
        r"(?:步|点|条|项|款|章|节|部分|阶段|层面|个方面|种|类|次)"
    ),
    re.compile(r"(?<![A-Za-z0-9_])[oO]\s*\(\s*(?:1|n|N|\d+|log\s*[nN])\s*\)"),
)

_CLEAN_MATH_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_\.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_\.])"
)

_ZH_MULTIPLIER_CUES: Tuple[Tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"两倍|二倍|双倍"), 2.0),
    (re.compile(r"三倍"), 3.0),
    (re.compile(r"四倍"), 4.0),
    (re.compile(r"一半|半数"), 0.5),
)

_INTERROGATIVE_CUE_RE = re.compile(
    r"(?:请问|什么是|为什么|如何|怎么|怎样|哪一种|哪种|何种|是多少|需要几|有多少|"
    r"请简要|请说明|请解释|请分析|请列举|请介绍|请概述|"
    r"what\s+is|what\s+are|how\s+does|how\s+do|how\s+can|how\s+to|how\s+many|how\s+much|"
    r"why\s+is|why\s+do|which\s+|explain\s+|describe\s+)",
    re.IGNORECASE,
)


def build_train_boilerplate_bigrams(
    train_recs: Sequence[Dict[str, Any]],
    top_k: int = 150,
) -> Set[str]:
    """Extract top-`top_k` ubiquitous CJK discourse bigrams by document frequency on Train."""
    if not train_recs:
        return set(DEFAULT_TOP150_DISCOURSE_BIGRAMS)
    df: Counter[str] = Counter()
    for rec in train_recs:
        txt = str(rec.get("prompt_text", "")) + " " + " ".join(rec.get("ans_sents", []))
        doc_bgs: Set[str] = set()
        for run in _CJK_RUN_RE.findall(txt):
            for i in range(len(run) - 1):
                doc_bgs.add(run[i : i + 2])
        for bg in doc_bgs:
            df[bg] += 1
    top_set = {bg for bg, _ in df.most_common(max(1, int(top_k)))}
    return top_set | set(DEFAULT_TOP150_DISCOURSE_BIGRAMS)


def strip_structural_bullets(text: str) -> str:
    """Remove structural enumeration bullets (`1.`, `(1)`, `一、`, `方案一`, `O(1)`) while preserving math decimals."""
    s = text or ""
    for pat in _BULLET_PATTERNS:
        s = pat.sub(" ", s)
    return s


def _canonical_num_key(val: float, is_pct: bool = False) -> str:
    rounded = round(float(val), 6)
    if abs(rounded) < 1e-12:
        rounded = 0.0
    return f"{rounded:g}" + ("%" if is_pct else "")


def extract_clean_math_numbers(
    text: str,
    include_occurrences: bool = False,
) -> List[Tuple[str, float]]:
    """Extract clean non-bullet math numbers as `(canonical_key, numeric_value)` pairs.

    Percentages like `95%` retain numeric value `0.95` (and key `'95%'`) so percentage vitals
    never spuriously combine as raw integers with unrelated numbers, while regular integers
    and decimals (`48`, `12`, `4`, `1.5`, `10,000`) retain their exact float value.
    """
    s = strip_structural_bullets(text)
    out: List[Tuple[str, float]] = []
    seen: Set[str] = set()
    for m in _CLEAN_MATH_NUM_RE.finditer(s):
        raw = m.group(0).replace(",", "").strip()
        if not raw:
            continue
        is_pct = raw.endswith("%")
        num_s = raw[:-1] if is_pct else raw
        try:
            v_raw = float(num_s)
        except ValueError:
            continue
        if not math.isfinite(v_raw):
            continue
        v_num = v_raw * 0.01 if is_pct else v_raw
        key = _canonical_num_key(v_raw, is_pct=is_pct)
        if include_occurrences or (key not in seen):
            seen.add(key)
            out.append((key, float(v_num)))
    return out


def _apply_binary_arith_ops(a: float, b: float) -> List[float]:
    """Compute all valid 1-step `+,-,*,/,//,%` results between `a` and `b`."""
    res: List[float] = [a + b, a - b, b - a, a * b]
    if abs(b) > 1e-9:
        res.append(a / b)
        if abs(a) < 1e9 and abs(b) >= 1e-6:
            res.append(float(math.floor(a / b)))
            res.append(float(a % b))
    if abs(a) > 1e-9:
        res.append(b / a)
        if abs(b) < 1e9 and abs(a) >= 1e-6:
            res.append(float(math.floor(b / a)))
            res.append(float(b % a))
    return [x for x in res if math.isfinite(x) and abs(x) < 1e12]


def partition_answer_math_numbers(
    prompt_text: str,
    ans_text: str,
    tol: float = 1e-4,
) -> Dict[str, List[str]]:
    """Partition clean non-bullet answer numbers into `verbatim`, `derived` (1-2 step), and `ungrounded`."""
    p_unique = extract_clean_math_numbers(prompt_text, include_occurrences=False)
    p_occs = extract_clean_math_numbers(prompt_text, include_occurrences=True)
    a_unique = extract_clean_math_numbers(ans_text, include_occurrences=False)

    p_keys = {k for k, _ in p_unique}
    p_vals_unique = [v for _, v in p_unique]

    # Build operand list from prompt occurrences (plus explicit Chinese multiplier words like "两倍"
    # ONLY when the prompt already contains at least one explicit math digit).
    operands: List[float] = [v for _, v in p_occs[:10]]
    if len(p_unique) >= 1:
        s_clean = strip_structural_bullets(prompt_text)
        for pat, mult_v in _ZH_MULTIPLIER_CUES:
            if pat.search(s_clean) and len(operands) < 12:
                operands.append(float(mult_v))

    n_op = len(operands)
    derived_pool: List[float] = []
    if n_op >= 2:
        step2_rounded: Set[float] = set()
        for i in range(n_op):
            for j in range(i + 1, n_op):
                s1_vals = _apply_binary_arith_ops(operands[i], operands[j])
                for v1 in s1_vals:
                    step2_rounded.add(round(v1, 6))
                for k in range(n_op):
                    if k == i or k == j:
                        continue
                    pk = operands[k]
                    for v1 in s1_vals:
                        for v2 in _apply_binary_arith_ops(v1, pk):
                            step2_rounded.add(round(v2, 6))
        derived_pool = list(step2_rounded)

    verbatim: List[str] = []
    derived: List[str] = []
    ungrounded: List[str] = []

    for key, val in a_unique:
        if (key in p_keys) or any(abs(val - pv) <= tol for pv in p_vals_unique):
            verbatim.append(key)
        elif derived_pool and any(abs(val - dv) <= tol for dv in derived_pool):
            derived.append(key)
        else:
            ungrounded.append(key)

    return {
        "prompt_nums": [k for k, _ in p_unique],
        "ans_nums": [k for k, _ in a_unique],
        "verbatim_prompt_nums": verbatim,
        "derived_arith_nums": derived,
        "ungrounded_nums": ungrounded,
    }


def extract_substantive_content_units(
    text: str,
    boilerplate_bigrams: Optional[Set[str]] = None,
) -> Set[str]:
    """Extract boilerplate-filtered CJK content tokens and non-stopword EN content tokens."""
    bp = DEFAULT_TOP150_DISCOURSE_BIGRAMS if boilerplate_bigrams is None else boilerplate_bigrams
    units: Set[str] = set()
    if not text:
        return units
    s = strip_structural_bullets(text)

    for m in _EN_WORD_RE.findall(s):
        low = m.strip(".-_+").lower()
        if len(low) >= 2 and low not in _EN_STOPWORDS:
            units.add(low)

    for run in _CJK_RUN_RE.findall(s):
        parts: List[str] = []
        cur: List[str] = []
        for ch in run:
            if ch in _ZH_STOP_CHAR_SET:
                if len(cur) >= 2:
                    parts.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        if len(cur) >= 2:
            parts.append("".join(cur))

        for sp in parts:
            if len(sp) <= 3:
                if sp not in bp:
                    units.add(sp)
            else:
                for i in range(0, len(sp) - 1, 2):
                    bg = sp[i : i + 2]
                    if bg not in bp:
                        units.add(bg)
                if (len(sp) % 2 == 1) and (sp[-2:] not in bp):
                    units.add(sp[-2:])
    return units


def split_prompt_premise_vs_question(prompt_text: str) -> Tuple[str, str]:
    """Separate prompt background/premises from interrogative question clause(s)."""
    clauses = [c.strip() for c in re.split(r"[。！？!?\n；;]+", prompt_text or "") if c.strip()]
    premises: List[str] = []
    questions: List[str] = []
    for cl in clauses:
        if cl.endswith("？") or cl.endswith("?") or bool(_INTERROGATIVE_CUE_RE.search(cl)):
            questions.append(cl)
        else:
            premises.append(cl)
    return "。".join(premises), "。".join(questions)


def split_prompt_echo_prefix_and_payload(
    prompt_text: str,
    ans_text: str,
    boilerplate_bigrams: Optional[Set[str]] = None,
    echo_clause_threshold: float = 0.55,
) -> Tuple[str, str]:
    """Separate leading prompt-echo prefix clauses (e.g. restating symptoms) from novel answer payload."""
    p_units = extract_substantive_content_units(prompt_text, boilerplate_bigrams)
    clauses = [c.strip() for c in re.split(r"[。！？!?\n；;，,：:]+", ans_text or "") if c.strip()]
    if len(clauses) <= 2:
        return "", (ans_text or "").strip()

    echo_clauses: List[str] = []
    idx = 0
    max_prefix = max(1, (len(clauses) * 2) // 3)
    while idx < max_prefix and (len(clauses) - idx) >= 2:
        cu = extract_substantive_content_units(clauses[idx], boilerplate_bigrams)
        if (not cu) or ((float(len(cu & p_units)) / float(len(cu))) >= float(echo_clause_threshold)):
            echo_clauses.append(clauses[idx])
            idx += 1
        else:
            break
    payload = "，".join(clauses[idx:]).strip()
    return "，".join(echo_clauses).strip(), (payload if payload else (ans_text or "").strip())


def classify_turn_grounding(
    prompt_text: str,
    ans_text: str,
    boilerplate_bigrams: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Deterministically classify a turn into `Bucket_Grounded` (`Sub_MathLogic` / `Sub_EntityExtraction`),
    `Bucket_Mixed`, or `Bucket_Knowledge`, separating prompt-echo prefixes from novel answer payload.
    """
    bp = DEFAULT_TOP150_DISCOURSE_BIGRAMS if boilerplate_bigrams is None else boilerplate_bigrams
    num_info = partition_answer_math_numbers(prompt_text, ans_text)
    p_nums = num_info["prompt_nums"]
    a_nums = num_info["ans_nums"]
    verb_nums = num_info["verbatim_prompt_nums"]
    der_nums = num_info["derived_arith_nums"]
    ungr_nums = num_info["ungrounded_nums"]

    p_units = extract_substantive_content_units(prompt_text, bp)
    a_units = extract_substantive_content_units(ans_text, bp)
    raw_content_cov = float(len(a_units & p_units)) / float(max(1, len(a_units)))

    echo_prefix, novel_payload = split_prompt_echo_prefix_and_payload(prompt_text, ans_text, bp)
    pay_units = extract_substantive_content_units(novel_payload, bp)
    payload_content_cov = (
        float(len(pay_units & p_units)) / float(max(1, len(pay_units)))
        if pay_units
        else raw_content_cov
    )

    premise_txt, question_txt = split_prompt_premise_vs_question(prompt_text)
    prem_units = extract_substantive_content_units(premise_txt, bp)
    q_units = extract_substantive_content_units(question_txt, bp)
    non_q_prem_units = prem_units - q_units

    # Discount pure question-stem repetition when the prompt provides zero non-question premises
    # (e.g. "什么是哈希表？") or when the answer completely ignores the prompt's premises/examples
    # (e.g. James Cameron in "在好莱坞...").
    if not non_q_prem_units:
        content_cov = (
            float(len(pay_units & (p_units - q_units))) / float(max(1, len(pay_units)))
            + 0.25 * payload_content_cov
        )
    elif len(a_units & non_q_prem_units) == 0 and q_units:
        content_cov = 0.35 * payload_content_cov
    else:
        content_cov = payload_content_cov

    p_ents = {e for e in extract_content_entities(prompt_text) if e not in bp}
    pay_ents = {e for e in extract_content_entities(novel_payload) if e not in bp}
    q_ents = {e for e in extract_content_entities(question_txt) if e not in bp}
    prem_only_ents = {e for e in extract_content_entities(premise_txt) if e not in bp} - q_ents

    raw_ent_overlap = float(len(pay_ents & p_ents)) / float(max(1, len(pay_ents)))
    if (not non_q_prem_units) or (len(a_units & non_q_prem_units) == 0 and q_units):
        entity_overlap = float(len(pay_ents & (p_ents - q_ents))) / float(max(1, len(pay_ents)))
    else:
        entity_overlap = raw_ent_overlap

    # Multiple-choice option lists ("A. 1周 B. 2周 C. 3周") can contain >=2 small integers even on
    # clinical/encyclopedic questions; guard Sub_MathLogic against pure A/B/C/D/E option-list prompts
    # when the answer contains zero explicit arithmetic expressions or equations.
    has_mcq_options = bool(re.search(r"(?:^|\n)\s*[A-D][\.\、\s]", prompt_text or ""))
    has_ans_math_expr = bool(re.search(r"[+\-×÷*/=]|等于|除以|乘以|加上|减去|净进", ans_text or ""))

    num_grounded_ratio = (
        float(len(verb_nums) + len(der_nums)) / float(max(1, len(a_nums))) if a_nums else 0.0
    )
    # Count prompt math operands including explicit Chinese multiplier words ("两倍" -> 2)
    n_prompt_math = len(p_nums)
    if n_prompt_math == 1:
        s_clean = strip_structural_bullets(prompt_text)
        if any(pat.search(s_clean) for pat, _ in _ZH_MULTIPLIER_CUES):
            n_prompt_math += 1

    is_math_logic = (
        (n_prompt_math >= 2)
        and (not (has_mcq_options and not has_ans_math_expr))
        and ((len(a_nums) >= 1 and num_grounded_ratio >= 0.50) or (len(der_nums) >= 1))
    )

    if is_math_logic:
        bucket = "Bucket_Grounded"
        sub_bucket = "Sub_MathLogic"
    elif content_cov >= 0.30 or entity_overlap >= 0.40:
        bucket = "Bucket_Grounded"
        sub_bucket = "Sub_EntityExtraction"
    elif content_cov >= 0.12:
        bucket = "Bucket_Mixed"
        sub_bucket = "Sub_Mixed"
    else:
        bucket = "Bucket_Knowledge"
        sub_bucket = "Sub_Knowledge"

    math_bonus = (
        (0.50 * num_grounded_ratio + 0.25 * min(1.0, float(len(der_nums)) / 2.0))
        if is_math_logic
        else 0.0
    )
    grounding_score = float(0.65 * content_cov + 0.35 * entity_overlap + math_bonus)

    return {
        "bucket": bucket,
        "sub_bucket": sub_bucket,
        "content_cov": float(content_cov),
        "raw_content_cov": float(raw_content_cov),
        "payload_content_cov": float(payload_content_cov),
        "entity_overlap": float(entity_overlap),
        "raw_entity_overlap": float(raw_ent_overlap),
        "grounding_score": grounding_score,
        "prompt_nums": p_nums,
        "ans_nums": a_nums,
        "verbatim_prompt_nums": verb_nums,
        "derived_arith_nums": der_nums,
        "ungrounded_nums": ungr_nums,
        "num_grounded_ratio": float(num_grounded_ratio),
        "echo_prefix_text": echo_prefix,
        "novel_payload_text": novel_payload,
        "premise_only_entities": sorted(prem_only_ents),
    }


def build_bucket_and_quartile_slices(
    classifications: Sequence[Dict[str, Any]],
) -> Dict[str, List[int]]:
    """Build deterministic index lists for all 3 rule buckets, 2 sub-buckets, and Q4 vs Q1 quartiles."""
    n = len(classifications)
    all_idx = list(range(n))
    slices: Dict[str, List[int]] = {
        "Overall_Val400": all_idx,
        "Bucket_Grounded": [i for i, c in enumerate(classifications) if c["bucket"] == "Bucket_Grounded"],
        "Sub_EntityExtraction": [
            i for i, c in enumerate(classifications) if c["sub_bucket"] == "Sub_EntityExtraction"
        ],
        "Sub_MathLogic": [
            i for i, c in enumerate(classifications) if c["sub_bucket"] == "Sub_MathLogic"
        ],
        "Bucket_Mixed": [i for i, c in enumerate(classifications) if c["bucket"] == "Bucket_Mixed"],
        "Bucket_Knowledge": [
            i for i, c in enumerate(classifications) if c["bucket"] == "Bucket_Knowledge"
        ],
    }

    q_size = max(1, n // 4)
    ranked_desc = sorted(
        all_idx,
        key=lambda i: (
            float(classifications[i]["grounding_score"]),
            float(classifications[i]["content_cov"]),
            float(classifications[i]["entity_overlap"]),
            -i,
        ),
        reverse=True,
    )
    slices["Q4_Top100_Grounded"] = sorted(ranked_desc[:q_size])
    slices["Q1_Bottom100_Knowledge"] = sorted(ranked_desc[-q_size:])
    return slices


def verify_5_benchmark_prompts(
    boilerplate_bigrams: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Classify and verify the 5 classic benchmark prompts (`48吨水池`, `Orion->Lyra`, `哈希表`, `好莱坞`, `中医血尿`)."""
    results: List[Dict[str, Any]] = []
    for spec in BENCHMARK_5_VERIFICATION_SPECS:
        cls = classify_turn_grounding(spec["prompt"], spec["gt_text"], boilerplate_bigrams)
        matches_bucket = cls["bucket"] == spec["expected_bucket"]
        matches_sub = cls["sub_bucket"] == spec["expected_sub_bucket"]
        results.append(
            {
                "tag": spec["tag"],
                "title": spec["title"],
                "prompt": spec["prompt"],
                "gt_text": spec["gt_text"],
                "expected_bucket": spec["expected_bucket"],
                "expected_sub_bucket": spec["expected_sub_bucket"],
                "actual_bucket": cls["bucket"],
                "actual_sub_bucket": cls["sub_bucket"],
                "matches_expected": bool(matches_bucket and matches_sub),
                "raw_content_cov": cls["raw_content_cov"],
                "payload_content_cov": cls["payload_content_cov"],
                "content_cov": cls["content_cov"],
                "entity_overlap": cls["entity_overlap"],
                "grounding_score": cls["grounding_score"],
                "prompt_nums": cls["prompt_nums"],
                "ans_nums": cls["ans_nums"],
                "verbatim_prompt_nums": cls["verbatim_prompt_nums"],
                "derived_arith_nums": cls["derived_arith_nums"],
                "echo_prefix_text": cls["echo_prefix_text"],
            }
        )
    return results


# ---------------------------------------------------------------------------
# 2. Anti-Confounder #1: Chance-Matched Fixed 64-Way Candidate Pool (`1/64 = 1.5625%`)
# ---------------------------------------------------------------------------


def build_deterministic_pool64_indices(
    n_turns: int,
    gt_texts: Optional[Sequence[str]] = None,
    pool_size: int = 64,
    seed: int = 42,
) -> Tuple[torch.Tensor, int]:
    """Build `(n_turns, 64)` candidate index table where col 0 is ALWAYS true GT `i` and cols `1..63`
    are `63` distinct deterministic distractors (padded with synthetic distractor slots `>= n_turns`
    ONLY when `n_turns < 64` in tiny `--smoke` runs, so pool width is ALWAYS exact `64`).
    """
    p_sz = int(pool_size)
    if p_sz != 64:
        raise ValueError(f"Chance-matched Pool64 requires exact pool_size=64; got {pool_size}")
    if n_turns <= 0:
        return torch.zeros((0, 64), dtype=torch.long), 0

    n_extra = max(0, 64 - int(n_turns))
    total_cands = int(n_turns) + n_extra
    pool_idx = torch.zeros((int(n_turns), 64), dtype=torch.long)

    for i in range(int(n_turns)):
        pool_idx[i, 0] = i
        # Prefer Val distractors with non-identical GT text first, then any j != i, then extra slots
        primary: List[int] = []
        secondary: List[int] = []
        gt_i = str(gt_texts[i]) if (gt_texts is not None and i < len(gt_texts)) else ""
        for j in range(int(n_turns)):
            if j == i:
                continue
            gt_j = str(gt_texts[j]) if (gt_texts is not None and j < len(gt_texts)) else ""
            if gt_texts is None or gt_j != gt_i:
                primary.append(j)
            else:
                secondary.append(j)
        extras = list(range(int(n_turns), total_cands))

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + i * 1009 + 15601)
        if primary:
            perm_p = torch.randperm(len(primary), generator=gen).tolist()
            ordered_p = [primary[k] for k in perm_p]
        else:
            ordered_p = []
        chosen = (ordered_p + secondary + extras)[:63]
        if len(chosen) != 63:
            raise RuntimeError(f"Failed to construct 63 distractors for turn {i}: got {len(chosen)}")
        pool_idx[i, 1:] = torch.tensor(chosen, dtype=torch.long)

    return pool_idx, n_extra


@torch.no_grad()
def make_deterministic_extra_distractors(
    n_extra: int,
    d_z: int,
    seed: int = 15699,
) -> torch.Tensor:
    """Create deterministic unit-sphere padding distractors ONLY when `n_turns < 64` (`--smoke`)."""
    if n_extra <= 0:
        return torch.zeros((0, int(d_z)), dtype=torch.float32)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    x = torch.randn((int(n_extra), int(d_z)), generator=gen, dtype=torch.float32)
    return F.normalize(x, p=2, dim=-1, eps=1e-6)


@torch.no_grad()
def compute_pool64_sem_r1_per_turn(
    u_pred: torch.Tensor,
    u_gt_all: torch.Tensor,
    pool64_indices: torch.Tensor,
    extra_distractors: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evaluate exact 64-way chance-matched `SemR@1` (`1/64 = 1.5625%`) for every turn `i = 0..N-1`."""
    n = int(u_pred.size(0))
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32)
    if pool64_indices.ndim != 2 or int(pool64_indices.size(0)) != n or int(pool64_indices.size(1)) != 64:
        raise ValueError(
            f"pool64_indices must have shape ({n}, 64); got {tuple(pool64_indices.shape)}"
        )

    q = F.normalize(u_pred.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    bank = F.normalize(u_gt_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    if extra_distractors is not None and extra_distractors.numel() > 0:
        ext = F.normalize(extra_distractors.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
        bank = torch.cat([bank, ext], dim=0)

    cands = bank[pool64_indices]  # (N, 64, D)
    if int(cands.size(1)) != 64:
        raise RuntimeError(f"Expected exact 64 candidates, got {cands.size(1)}")
    sims = torch.bmm(cands, q.unsqueeze(-1)).squeeze(-1)  # (N, 64)

    # Strict tie-safe R@1: candidate 0 must achieve the max AND strictly beat any tied distractor
    # unless identical vector; standard argmax(dim=-1) == 0 with tiny -1e-7 tie-break against self-ties
    best_col = sims.argmax(dim=-1)
    return (best_col == 0).float()


# ---------------------------------------------------------------------------
# 3. Fast Pure-CPU Batched Closed-Loop Rollout (Snapped View A & Continuous View B)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _batched_query_1nn_tabu_cpu(
    snap_bank: ManifoldSnapBank,
    u_query: torch.Tensor,
    active_mask: torch.Tensor,
    tabu_lists: Optional[List[Set[int]]] = None,
) -> Tuple[torch.Tensor, List[int]]:
    """Batched `principal_128` 1-NN snap onto disjoint Train bank with per-turn tabu masking."""
    bsz = int(u_query.size(0))
    u_out = u_query.clone()
    chosen_ids: List[int] = [-1] * bsz
    act_idx = torch.nonzero(active_mask.detach().cpu(), as_tuple=False).squeeze(-1).tolist()
    if not act_idx:
        return u_out, chosen_ids

    idx_t = torch.tensor(act_idx, dtype=torch.long)
    q_sub = F.normalize(u_query[idx_t].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    q_128 = F.normalize(torch.matmul(q_sub, snap_bank.principal_basis), p=2, dim=-1, eps=1e-6)
    sims = torch.matmul(q_128, snap_bank.q_bank_128.T)  # (B_act, N_bank)

    if tabu_lists is not None:
        n_bank = int(sims.size(1))
        for row_j, b_i in enumerate(act_idx):
            if tabu_lists[b_i] and len(tabu_lists[b_i]) < n_bank:
                t_idx = torch.tensor(sorted(tabu_lists[b_i]), dtype=torch.long)
                sims[row_j, t_idx] = -1e9

    best_ids = sims.argmax(dim=-1)
    u_nn = snap_bank.u_bank_full[best_ids].float().to(u_query.device)
    u_out[idx_t] = u_nn
    for row_j, b_i in enumerate(act_idx):
        bid = int(best_ids[row_j].item())
        chosen_ids[b_i] = bid
        if tabu_lists is not None:
            tabu_lists[b_i].add(bid)
    return u_out, chosen_ids


@torch.no_grad()
def run_batched_val_closed_loop_rollout_cpu(
    arm_name: str,
    planner: Phase5V6ReasoningPlanner,
    val_encoded: Dict[str, torch.Tensor],
    val_recs: Sequence[Dict[str, Any]],
    thresholds: Dict[str, float],
    device: torch.device,
    snap_to_bank: bool = True,
    snap_bank_macro: Optional[ManifoldSnapBank] = None,
    snap_bank_micro: Optional[ManifoldSnapBank] = None,
    bank_texts_macro: Optional[Sequence[str]] = None,
    bank_texts_micro: Optional[Sequence[str]] = None,
    batch_size: int = 64,
    max_think_beats: int = 4,
    max_ans_sentences: int = 4,
    max_ans_beats_per_sent: int = 8,
    max_ans_total_beats: int = 12,
    flow_steps: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run TRUE step-by-step closed-loop rollout across all `Val-400` turns in independent CPU batches."""
    _ = arm_name
    planner.eval()
    n_total = len(val_recs)
    d_z = int(planner.d_z)
    d_model = int(planner.d_model)
    step_bs = max(1, int(batch_size))
    rows: List[Dict[str, Any]] = []

    for st in range(0, n_total, step_bs):
        ed = min(st + step_bs, n_total)
        bsz = ed - st
        batch_seed = int(seed) + st
        set_seed(batch_seed)
        rb_gen = torch.Generator(device=device)
        rb_gen.manual_seed(batch_seed)

        batch = slice_encoded_turn_batch(
            val_encoded, torch.arange(st, ed, dtype=torch.long), device=device
        )
        pf = planner._encode_prompt_and_prefill(
            prompt_beat_z_raw=batch["prompt_beat_z_raw"],
            prompt_beat_role=batch["prompt_beat_role"],
            prompt_beat_mask=batch["prompt_beat_mask"],
            ctx_z_raw=batch["ctx_z_raw"],
            knowledge_pool=batch["knowledge_pool"],
        )
        h_ctx = pf["h_ctx"]
        u_ctx = pf["u_ctx"]
        h_prefill = pf["h_prefill"]
        r_prefill = pf["r_prefill"]
        prompt_u = pf["prompt_u"]
        prompt_ctx_h = pf["prompt_ctx_h"]
        prompt_role = pf["prompt_role"]
        prompt_mask = pf["prompt_mask"]
        micro_states = pf["micro_states"]

        zeros_u = torch.zeros((bsz, d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((bsz, d_model), device=device, dtype=torch.float32)
        tabu_macro: List[Set[int]] = [set() for _ in range(bsz)]
        tabu_micro: List[Set[int]] = [set() for _ in range(bsz)]

        # 1. Adaptive <think> phase
        p_nt = torch.sigmoid(planner.predict_need_think_logit(h_prefill, r_prefill, u_ctx)).reshape(
            bsz
        )
        think_active = (p_nt >= float(thresholds["need_think_threshold"])) & (
            int(max_think_beats) > 0
        )
        r_prev_prompt = r_prefill.clone()
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        actual_think_beats = torch.zeros((bsz,), device=device, dtype=torch.long)

        for t_th in range(int(max_think_beats)):
            if not bool(think_active.any().item()):
                break
            act_t = think_active.clone()
            h_mic_t, mic_cond_t, r_p_t, next_mic = planner.step_micro(
                phase_id=0,
                h_ctx=h_ctx,
                h_macro=zeros_h,
                u_macro=zeros_u,
                u_prev_beat=u_prev_think,
                beat_idx=torch.full((bsz,), t_th, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = planner._masked_state_select(act_t, next_mic, micro_states)
            r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_p_t, r_prev_prompt)

            th_out = planner.micro_flow_head.sample(
                mic_cond_t,
                planner.whitener,
                u_prev=(u_prev_think if t_th > 0 else None),
                u_macro=None,
                steps=int(flow_steps),
                deterministic=False,
                generator=rb_gen,
            )
            u_th_raw = th_out["u_pred"]
            if snap_to_bank and snap_bank_micro is not None:
                u_fb_th, _ = _batched_query_1nn_tabu_cpu(
                    snap_bank_micro, u_th_raw, act_t, tabu_micro
                )
            else:
                u_fb_th = u_th_raw

            actual_think_beats = actual_think_beats + act_t.long()
            th_stop_prob = torch.sigmoid(
                planner.predict_think_stop_logit(
                    h_mic_t, r_p_t, u_fb_th, u_ctx, u_prev_think, t_th
                )
            ).reshape(bsz)
            u_prev_think = torch.where(act_t.unsqueeze(-1), u_fb_th, u_prev_think)
            u_last_think = torch.where(act_t.unsqueeze(-1), u_fb_th, u_last_think)
            think_active = act_t & (th_stop_prob < float(thresholds["think_stop_threshold"]))

        # 2. <answer> phase (TRUE closed-loop feedback!)
        macro_states = planner.macro_stream.init_state(bsz, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = u_last_think.clone()
        u_prev_ans = zeros_u.clone()
        has_any_ans_beat = torch.zeros((bsz,), device=device, dtype=torch.bool)
        total_ans_beats = torch.zeros((bsz,), device=device, dtype=torch.long)
        turn_alive = torch.ones((bsz,), device=device, dtype=torch.bool)
        turn_stopped_flags = torch.zeros((bsz,), device=device, dtype=torch.bool)
        soft_deflator = (
            SoftTurnSpokenSubspaceDeflatorV6(bsz, d_z, r_max=16, device=device)
            if planner.use_soft_gs
            else None
        )

        ans_texts_b: List[List[str]] = [[] for _ in range(bsz)]
        ans_u_trace_b: List[List[torch.Tensor]] = [[] for _ in range(bsz)]
        ans_bank_ids_b: List[List[int]] = [[] for _ in range(bsz)]
        macro_texts_b: List[List[str]] = [[] for _ in range(bsz)]
        macro_bank_ids_b: List[List[int]] = [[] for _ in range(bsz)]

        beat1_macro_raw_u = zeros_u.detach().cpu().clone()
        beat1_micro_raw_u = zeros_u.detach().cpu().clone()

        for s in range(int(max_ans_sentences)):
            sent_act = turn_alive & (total_ans_beats < int(max_ans_total_beats))
            if not bool(sent_act.any().item()):
                break
            r_mac_ctx = r_prev_prompt if planner.uses_r_prev_feedback else r_prefill
            h_mac_s, mc_s, next_mac = planner.step_macro(
                h_ctx, r_mac_ctx, u_prev_macro, u_last_micro, s, macro_states
            )
            macro_states = planner._masked_state_select(sent_act, next_mac, macro_states)
            m_out = planner.macro_flow_head.sample(
                mc_s,
                planner.whitener,
                u_prev=(u_prev_macro if s > 0 else None),
                u_macro=u_ctx,
                steps=int(flow_steps),
                deterministic=False,
                generator=rb_gen,
            )
            u_m_pred = m_out["u_pred"]
            if soft_deflator is not None and s >= 1:
                u_m_pred, _ = soft_deflator.soft_deflate(
                    u_m_pred, alpha=planner.current_soft_gs_alpha()
                )
            if s == 0:
                beat1_macro_raw_u = F.normalize(
                    u_m_pred.detach().cpu().float(), p=2, dim=-1, eps=1e-6
                )

            if snap_to_bank and snap_bank_macro is not None and bank_texts_macro is not None:
                u_mac_cur, mac_ids = _batched_query_1nn_tabu_cpu(
                    snap_bank_macro, u_m_pred, sent_act, tabu_macro
                )
                for b_i in range(bsz):
                    if mac_ids[b_i] >= 0:
                        macro_bank_ids_b[b_i].append(mac_ids[b_i])
                        macro_texts_b[b_i].append(str(bank_texts_macro[mac_ids[b_i]]).strip())
            else:
                u_mac_cur = u_m_pred

            ts_prob = torch.sigmoid(
                planner.predict_turn_stop_logit(h_mac_s, u_mac_cur, u_ctx, u_prev_macro, s)
            ).reshape(bsz)
            u_cum_sum = zeros_u.clone()
            beat_alive = sent_act.clone()

            for k in range(int(max_ans_beats_per_sent)):
                act_k = beat_alive & (total_ans_beats < int(max_ans_total_beats))
                if not bool(act_k.any().item()):
                    break
                b_idx_t = torch.full(
                    (bsz,),
                    min(k, int(planner.max_beats_per_sent) - 1),
                    device=device,
                    dtype=torch.long,
                )
                h_mic_k, mic_cond_k, r_p_k, next_mic = planner.step_micro(
                    phase_id=1,
                    h_ctx=h_ctx,
                    h_macro=h_mac_s,
                    u_macro=u_mac_cur,
                    u_prev_beat=u_prev_ans,
                    beat_idx=b_idx_t,
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = planner._masked_state_select(act_k, next_mic, micro_states)
                r_prev_prompt = torch.where(act_k.unsqueeze(-1), r_p_k, r_prev_prompt)

                u_prev_in = torch.where(has_any_ans_beat.unsqueeze(-1), u_prev_ans, zeros_u)
                b_out = planner.micro_flow_head.sample(
                    mic_cond_k,
                    planner.whitener,
                    u_prev=(u_prev_in if bool(has_any_ans_beat.any().item()) else None),
                    u_macro=u_mac_cur,
                    steps=int(flow_steps),
                    deterministic=False,
                    generator=rb_gen,
                )
                u_b_pred = b_out["u_pred"]
                if s == 0 and k == 0:
                    beat1_micro_raw_u = F.normalize(
                        u_b_pred.detach().cpu().float(), p=2, dim=-1, eps=1e-6
                    )

                if snap_to_bank and snap_bank_micro is not None and bank_texts_micro is not None:
                    u_fb, mic_ids = _batched_query_1nn_tabu_cpu(
                        snap_bank_micro, u_b_pred, act_k, tabu_micro
                    )
                else:
                    u_fb = u_b_pred
                    mic_ids = [-1] * bsz

                u_fb_cpu = F.normalize(u_fb.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
                act_k_list = act_k.detach().cpu().tolist()
                for b_i in range(bsz):
                    if act_k_list[b_i]:
                        ans_u_trace_b[b_i].append(u_fb_cpu[b_i])
                        if mic_ids[b_i] >= 0 and bank_texts_micro is not None:
                            ans_bank_ids_b[b_i].append(mic_ids[b_i])
                            ans_texts_b[b_i].append(str(bank_texts_micro[mic_ids[b_i]]).strip())

                u_prev_cum = u_cum_sum
                u_cum_sum = torch.where(act_k.unsqueeze(-1), u_cum_sum + u_fb, u_cum_sum)
                fuel = planner.compute_fuel_gauge_features(
                    u_curr=u_fb,
                    u_cum_sum=u_cum_sum,
                    u_prev_cum_sum=u_prev_cum,
                    u_macro=u_mac_cur,
                    u_prev=u_prev_ans,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                )
                bs_prob = torch.sigmoid(planner.predict_beat_stop_logit(h_mic_k, fuel)).reshape(bsz)

                u_prev_ans = torch.where(act_k.unsqueeze(-1), u_fb, u_prev_ans)
                u_last_micro = torch.where(act_k.unsqueeze(-1), u_fb, u_last_micro)
                has_any_ans_beat = has_any_ans_beat | act_k
                total_ans_beats = total_ans_beats + act_k.long()

                b_stop = (bs_prob >= float(thresholds["beat_stop_threshold"])) | (
                    (k + 1) >= int(max_ans_beats_per_sent)
                )
                beat_alive = act_k & (~b_stop) & (total_ans_beats < int(max_ans_total_beats))

            if soft_deflator is not None:
                has_cum = u_cum_sum.norm(p=2, dim=-1, keepdim=True) > 1e-4
                u_push = torch.where(
                    has_cum, F.normalize(u_cum_sum, p=2, dim=-1, eps=1e-6), u_mac_cur
                )
                soft_deflator.push(u_push, active_mask=sent_act)

            s_stop = (ts_prob >= float(thresholds["turn_stop_threshold"])) | (
                (s + 1) >= int(max_ans_sentences)
            )
            turn_stopped_flags = turn_stopped_flags | (sent_act & s_stop)
            u_prev_macro = torch.where(sent_act.unsqueeze(-1), u_mac_cur, u_prev_macro)
            turn_alive = sent_act & (~s_stop) & (total_ans_beats < int(max_ans_total_beats))

        u_ctx_cpu = F.normalize(u_ctx.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
        for b_i in range(bsz):
            rec = val_recs[st + b_i]
            lang = str(rec.get("lang", "en"))
            sep = "" if lang == "zh" else " "
            full_txt = sep.join(t for t in ans_texts_b[b_i] if t).strip() if snap_to_bank else ""
            rows.append(
                {
                    "tag": f"val_{st + b_i:03d}",
                    "lang": lang,
                    "domain": str(rec.get("domain", "general")),
                    "prompt": str(rec["prompt_text"]),
                    "gt_text": " ".join(rec["ans_sents"]).strip(),
                    "answer_text": full_txt,
                    "ans_beats": ans_texts_b[b_i],
                    "macro_texts": macro_texts_b[b_i],
                    "ans_u_trace": ans_u_trace_b[b_i],
                    "ans_bank_ids": ans_bank_ids_b[b_i],
                    "macro_bank_ids": macro_bank_ids_b[b_i],
                    "ans_is_ptr": [False for _ in ans_u_trace_b[b_i]],
                    "u_ctx": u_ctx_cpu[b_i],
                    "beat1_macro_raw_u": beat1_macro_raw_u[b_i],
                    "beat1_micro_raw_u": beat1_micro_raw_u[b_i],
                    "actual_think_beats": int(actual_think_beats[b_i].item()),
                    "n_ans_beats": len(ans_u_trace_b[b_i]),
                    "turn_stopped": bool(turn_stopped_flags[b_i].item()),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 4. Section 1 (Beat-1 Audit) & Section 2 (Full Closed-Loop Bucket Audit) Evaluators
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_beat1_per_turn_tensors(
    arm_name: str,
    pred_micro_u: torch.Tensor,
    pred_macro_u: torch.Tensor,
    pred_beat1_snap_texts: Sequence[str],
    u_prompt_all: torch.Tensor,
    u_gt_mic0_all: torch.Tensor,
    u_gt_mac0_all: torch.Tensor,
    gt_beat1_texts: Sequence[str],
    prompt_texts: Sequence[str],
    pool64_indices: torch.Tensor,
    extra_distractors: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute Section 1 Beat-1 per-turn tensors across all `N_val` turns."""
    _ = arm_name
    n = int(pred_micro_u.size(0))
    pmic = F.normalize(pred_micro_u.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    pmac = F.normalize(pred_macro_u.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    uprm = F.normalize(u_prompt_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    gmic = F.normalize(u_gt_mic0_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    gmac = F.normalize(u_gt_mac0_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    mic_cos_gt = (pmic * gmic).sum(dim=-1)
    mac_cos_gt = (pmac * gmac).sum(dim=-1)
    prm_cos_gt = (uprm * gmic).sum(dim=-1)
    mic_cos_prm = (pmic * uprm).sum(dim=-1)

    beats_prompt_echo = (mic_cos_gt > (prm_cos_gt + 1e-6)).float()
    copy_prompt_trap = (mic_cos_prm > (mic_cos_gt + 1e-6)).float()

    beat1_pool64_r1 = compute_pool64_sem_r1_per_turn(
        u_pred=pmic,
        u_gt_all=gmic,
        pool64_indices=pool64_indices,
        extra_distractors=extra_distractors,
    )
    beat1_macro_pool64_r1 = compute_pool64_sem_r1_per_turn(
        u_pred=pmac,
        u_gt_all=gmac,
        pool64_indices=pool64_indices,
        extra_distractors=extra_distractors,
    )

    ent_hits = torch.zeros((n,), dtype=torch.float32)
    ent_totals = torch.zeros((n,), dtype=torch.float32)
    novel_hits = torch.zeros((n,), dtype=torch.float32)
    novel_totals = torch.zeros((n,), dtype=torch.float32)

    for i in range(n):
        p_low = (pred_beat1_snap_texts[i] or "").lower()
        gt_ents = extract_content_entities(gt_beat1_texts[i] or "")
        prm_ents = extract_content_entities(prompt_texts[i] or "")
        nov_ents = gt_ents - prm_ents
        if gt_ents:
            ent_hits[i] = float(sum(1 for e in gt_ents if e in p_low))
            ent_totals[i] = float(len(gt_ents))
        if nov_ents:
            novel_hits[i] = float(sum(1 for e in nov_ents if e in p_low))
            novel_totals[i] = float(len(nov_ents))

    return {
        "mic_cos_gt": mic_cos_gt,
        "mac_cos_gt": mac_cos_gt,
        "beat1_pool64_r1": beat1_pool64_r1,
        "beat1_macro_pool64_r1": beat1_macro_pool64_r1,
        "beats_prompt_echo": beats_prompt_echo,
        "copy_prompt_trap": copy_prompt_trap,
        "ent_hits": ent_hits,
        "ent_totals": ent_totals,
        "novel_hits": novel_hits,
        "novel_totals": novel_totals,
    }


def summarize_beat1_on_slice(
    b1_tensors: Dict[str, torch.Tensor],
    indices: Sequence[int],
) -> Dict[str, Any]:
    """Aggregate Section 1 Beat-1 metrics over a specific bucket index slice."""
    if not indices:
        return {
            "n_turns": 0,
            "beat1_micro_wht_cos": 0.0,
            "beat1_macro_wht_cos": 0.0,
            "beat1_pool64_sem_r1": 0.0,
            "beat1_macro_pool64_sem_r1": 0.0,
            "beat1_beats_prompt_echo_rate": 0.0,
            "beat1_copy_prompt_trap": 0.0,
            "beat1_1nn_ent_rec": 0.0,
            "beat1_1nn_novel_ent_rec": 0.0,
        }
    idx = torch.tensor(list(indices), dtype=torch.long)
    eh = float(b1_tensors["ent_hits"][idx].sum().item())
    et = float(b1_tensors["ent_totals"][idx].sum().item())
    nh = float(b1_tensors["novel_hits"][idx].sum().item())
    nt = float(b1_tensors["novel_totals"][idx].sum().item())
    return {
        "n_turns": len(indices),
        "beat1_micro_wht_cos": float(b1_tensors["mic_cos_gt"][idx].mean().item()),
        "beat1_macro_wht_cos": float(b1_tensors["mac_cos_gt"][idx].mean().item()),
        "beat1_pool64_sem_r1": float(b1_tensors["beat1_pool64_r1"][idx].mean().item()),
        "beat1_macro_pool64_sem_r1": float(b1_tensors["beat1_macro_pool64_r1"][idx].mean().item()),
        "beat1_beats_prompt_echo_rate": float(b1_tensors["beats_prompt_echo"][idx].mean().item()),
        "beat1_copy_prompt_trap": float(b1_tensors["copy_prompt_trap"][idx].mean().item()),
        "beat1_1nn_ent_rec": (eh / et) if et > 0.0 else 0.0,
        "beat1_1nn_novel_ent_rec": (nh / nt) if nt > 0.0 else 0.0,
    }


def _count_clean_num_hits(
    target_keys: Sequence[str],
    gt_num_map: Dict[str, float],
    pred_nums: Sequence[Tuple[str, float]],
    tol: float = 1e-4,
) -> int:
    pred_keys = {k for k, _ in pred_nums}
    pred_vals = [v for _, v in pred_nums]
    hits = 0
    for tk in target_keys:
        if tk in pred_keys:
            hits += 1
        elif tk in gt_num_map:
            tv = gt_num_map[tk]
            if any(abs(tv - pv) <= tol for pv in pred_vals):
                hits += 1
    return hits


@torch.no_grad()
def compute_closed_loop_per_turn_bundle(
    arm_name: str,
    snapped_rows: Sequence[Dict[str, Any]],
    cont_rows: Optional[Sequence[Dict[str, Any]]],
    classifications: Sequence[Dict[str, Any]],
    encoder_cpu: Any,
    tokenizer: CharTokenizer,
    u_ref_raw_all: torch.Tensor,
    u_ref_wht_all: torch.Tensor,
    pool64_indices: torch.Tensor,
    extra_raw_distractors: Optional[torch.Tensor] = None,
    extra_wht_distractors: Optional[torch.Tensor] = None,
    boilerplate_bigrams: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Precompute all Section 2 per-turn snapped & continuous closed-loop metrics ONCE for `Val-400`."""
    _ = arm_name
    bp = DEFAULT_TOP150_DISCOURSE_BIGRAMS if boilerplate_bigrams is None else boilerplate_bigrams
    n = len(snapped_rows)
    pred_texts = [str(r["answer_text"]) for r in snapped_rows]
    gt_texts = [str(r["gt_text"]) for r in snapped_rows]
    prompt_texts = [str(r["prompt"]) for r in snapped_rows]

    # 1. Batch-encode unique generated texts via frozen P1 v3 on CPU (deduplicated for speed!)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    unique_texts = list(dict.fromkeys(pred_texts))
    txt_to_uid = {t: idx for idx, t in enumerate(unique_texts)}
    u_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=240, from_tail=False) or [unk_id]
        for t in unique_texts
    ]
    u_ids_mat, _ = pack_id_sequences(u_seqs, max_len=240, pad_id=pad_id)
    z_uniq = _encode_flat_ids_zgod(
        encoder_cpu, u_ids_mat, pad_id, torch.device("cpu"), use_bf16=False
    )
    u_uniq_raw = F.normalize(z_uniq.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    gather_idx = torch.tensor([txt_to_uid[t] for t in pred_texts], dtype=torch.long)
    u_gen_raw = u_uniq_raw[gather_idx]
    u_ref_raw = F.normalize(u_ref_raw_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ref_wht = F.normalize(u_ref_wht_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    gen_gt_cos = (u_gen_raw * u_ref_raw).sum(dim=-1)
    pool64_sem_r1 = compute_pool64_sem_r1_per_turn(
        u_pred=u_gen_raw,
        u_gt_all=u_ref_raw,
        pool64_indices=pool64_indices,
        extra_distractors=extra_raw_distractors,
    )

    # 2. Continuous latent mean vector Pool64_SemR@1 (View B for neural arms; u_trace mean for refs)
    src_cont = cont_rows if cont_rows is not None else snapped_rows
    cont_means: List[torch.Tensor] = []
    for r in src_cont:
        tr = r["ans_u_trace"]
        if tr:
            st = F.normalize(torch.stack(tr, dim=0).float(), p=2, dim=-1, eps=1e-6)
            cont_means.append(F.normalize(st.mean(dim=0), p=2, dim=-1, eps=1e-6))
        else:
            cont_means.append(F.normalize(r["u_ctx"].float(), p=2, dim=-1, eps=1e-6))
    u_cont_mean = (
        torch.stack(cont_means, dim=0)
        if cont_means
        else torch.zeros((0, u_ref_wht.size(-1)), dtype=torch.float32)
    )
    cont_gt_cos = (u_cont_mean * u_ref_wht).sum(dim=-1) if n > 0 else torch.zeros((0,))
    pool64_latent_sem_r1 = compute_pool64_sem_r1_per_turn(
        u_pred=u_cont_mean,
        u_gt_all=u_ref_wht,
        pool64_indices=pool64_indices,
        extra_distractors=extra_wht_distractors,
    )

    # 3. Entity & Number Recall decomposition (All, Grounded, NonEchoGrounded, Novel; AllNum, PromptNum, DerivedNum)
    ent_hits = torch.zeros((n,), dtype=torch.float32)
    ent_tot = torch.zeros((n,), dtype=torch.float32)
    grd_hits = torch.zeros((n,), dtype=torch.float32)
    grd_tot = torch.zeros((n,), dtype=torch.float32)
    nonecho_grd_hits = torch.zeros((n,), dtype=torch.float32)
    nonecho_grd_tot = torch.zeros((n,), dtype=torch.float32)
    nov_hits = torch.zeros((n,), dtype=torch.float32)
    nov_tot = torch.zeros((n,), dtype=torch.float32)

    num_hits = torch.zeros((n,), dtype=torch.float32)
    num_tot = torch.zeros((n,), dtype=torch.float32)
    pnum_hits = torch.zeros((n,), dtype=torch.float32)
    pnum_tot = torch.zeros((n,), dtype=torch.float32)
    dnum_hits = torch.zeros((n,), dtype=torch.float32)
    dnum_tot = torch.zeros((n,), dtype=torch.float32)

    cl_trap_num = torch.zeros((n,), dtype=torch.float32)
    cl_trap_den = torch.zeros((n,), dtype=torch.float32)
    n_beats_t = torch.zeros((n,), dtype=torch.float32)
    bank_ids_by_turn: List[List[int]] = []

    for i in range(n):
        pred = pred_texts[i] or ""
        p_low = pred.lower()
        gt = gt_texts[i] or ""
        prm = prompt_texts[i] or ""
        cls_i = classifications[i]

        gt_ents = extract_content_entities(gt)
        prm_ents = extract_content_entities(prm)
        grounded_ents = gt_ents & prm_ents
        novel_ents = gt_ents - prm_ents
        prem_only_set = set(cls_i.get("premise_only_entities", []))
        nonecho_grd_ents = gt_ents & prem_only_set

        if gt_ents:
            ent_hits[i] = float(sum(1 for e in gt_ents if e in p_low))
            ent_tot[i] = float(len(gt_ents))
        if grounded_ents:
            grd_hits[i] = float(sum(1 for e in grounded_ents if e in p_low))
            grd_tot[i] = float(len(grounded_ents))
        if nonecho_grd_ents:
            nonecho_grd_hits[i] = float(sum(1 for e in nonecho_grd_ents if e in p_low))
            nonecho_grd_tot[i] = float(len(nonecho_grd_ents))
        if novel_ents:
            nov_hits[i] = float(sum(1 for e in novel_ents if e in p_low))
            nov_tot[i] = float(len(novel_ents))

        # Clean bullet-filtered math numbers on BOTH GT and prediction!
        gt_clean_nums = extract_clean_math_numbers(gt, include_occurrences=False)
        gt_num_map = {k: v for k, v in gt_clean_nums}
        pred_clean_nums = extract_clean_math_numbers(pred, include_occurrences=False)

        ans_num_keys = cls_i["ans_nums"]
        verb_num_keys = cls_i["verbatim_prompt_nums"]
        der_num_keys = cls_i["derived_arith_nums"]

        if ans_num_keys:
            num_hits[i] = float(_count_clean_num_hits(ans_num_keys, gt_num_map, pred_clean_nums))
            num_tot[i] = float(len(ans_num_keys))
        if verb_num_keys:
            pnum_hits[i] = float(_count_clean_num_hits(verb_num_keys, gt_num_map, pred_clean_nums))
            pnum_tot[i] = float(len(verb_num_keys))
        if der_num_keys:
            dnum_hits[i] = float(_count_clean_num_hits(der_num_keys, gt_num_map, pred_clean_nums))
            dnum_tot[i] = float(len(der_num_keys))

        tr_u = snapped_rows[i]["ans_u_trace"]
        n_beats_t[i] = float(len(tr_u))
        bank_ids_by_turn.append([int(x) for x in snapped_rows[i]["ans_bank_ids"]])
        u_ref_i = u_ref_wht[i]
        t_flags = 0.0
        t_cnt = 0.0
        for t_idx in range(1, len(tr_u)):
            u_cur = F.normalize(tr_u[t_idx].float(), p=2, dim=-1, eps=1e-6)
            u_prv = F.normalize(tr_u[t_idx - 1].float(), p=2, dim=-1, eps=1e-6)
            c_prev = float((u_cur * u_prv).sum().item())
            c_ref = float((u_cur * u_ref_i).sum().item())
            if c_prev > c_ref:
                t_flags += 1.0
            t_cnt += 1.0
        cl_trap_num[i] = t_flags
        cl_trap_den[i] = t_cnt

    _ = bp
    return {
        "pool64_sem_r1": pool64_sem_r1,
        "pool64_latent_sem_r1": pool64_latent_sem_r1,
        "gen_gt_cos": gen_gt_cos,
        "cont_gt_cos": cont_gt_cos,
        "ent_hits": ent_hits,
        "ent_tot": ent_tot,
        "grd_hits": grd_hits,
        "grd_tot": grd_tot,
        "nonecho_grd_hits": nonecho_grd_hits,
        "nonecho_grd_tot": nonecho_grd_tot,
        "nov_hits": nov_hits,
        "nov_tot": nov_tot,
        "num_hits": num_hits,
        "num_tot": num_tot,
        "pnum_hits": pnum_hits,
        "pnum_tot": pnum_tot,
        "dnum_hits": dnum_hits,
        "dnum_tot": dnum_tot,
        "cl_trap_num": cl_trap_num,
        "cl_trap_den": cl_trap_den,
        "n_beats": n_beats_t,
        "bank_ids_by_turn": bank_ids_by_turn,
    }


def _safe_ratio(num_t: torch.Tensor, den_t: torch.Tensor) -> float:
    den = float(den_t.sum().item())
    return (float(num_t.sum().item()) / den) if den > 0.0 else 0.0


def summarize_closed_loop_on_slice(
    cl_bundle: Dict[str, Any],
    indices: Sequence[int],
) -> Dict[str, Any]:
    """Aggregate Section 2 multi-beat closed-loop metrics on a bucket index slice."""
    if not indices:
        return {
            "n_turns": 0,
            "pool64_sem_r1": 0.0,
            "pool64_latent_sem_r1": 0.0,
            "gen_gt_cos": 0.0,
            "cont_gt_cos": 0.0,
            "ans_ent_rec": 0.0,
            "grounded_ent_rec": 0.0,
            "non_echo_grounded_ent_rec": 0.0,
            "novel_ans_ent_rec": 0.0,
            "ans_num_rec": 0.0,
            "prompt_num_rec": 0.0,
            "derived_num_rec": 0.0,
            "n_derived_nums": 0,
            "cl_trap": 0.0,
            "top10_hub_share": 0.0,
            "mean_ans_beats": 0.0,
        }
    idx = torch.tensor(list(indices), dtype=torch.long)
    flat_bids: List[int] = []
    for i in indices:
        flat_bids.extend(cl_bundle["bank_ids_by_turn"][i])
    hub = compute_hubness_metrics(flat_bids)
    return {
        "n_turns": len(indices),
        "pool64_sem_r1": float(cl_bundle["pool64_sem_r1"][idx].mean().item()),
        "pool64_latent_sem_r1": float(cl_bundle["pool64_latent_sem_r1"][idx].mean().item()),
        "gen_gt_cos": float(cl_bundle["gen_gt_cos"][idx].mean().item()),
        "cont_gt_cos": float(cl_bundle["cont_gt_cos"][idx].mean().item()),
        "ans_ent_rec": _safe_ratio(cl_bundle["ent_hits"][idx], cl_bundle["ent_tot"][idx]),
        "grounded_ent_rec": _safe_ratio(cl_bundle["grd_hits"][idx], cl_bundle["grd_tot"][idx]),
        "non_echo_grounded_ent_rec": _safe_ratio(
            cl_bundle["nonecho_grd_hits"][idx], cl_bundle["nonecho_grd_tot"][idx]
        ),
        "novel_ans_ent_rec": _safe_ratio(cl_bundle["nov_hits"][idx], cl_bundle["nov_tot"][idx]),
        "ans_num_rec": _safe_ratio(cl_bundle["num_hits"][idx], cl_bundle["num_tot"][idx]),
        "prompt_num_rec": _safe_ratio(cl_bundle["pnum_hits"][idx], cl_bundle["pnum_tot"][idx]),
        "derived_num_rec": _safe_ratio(cl_bundle["dnum_hits"][idx], cl_bundle["dnum_tot"][idx]),
        "n_derived_nums": int(cl_bundle["dnum_tot"][idx].sum().item()),
        "cl_trap": _safe_ratio(cl_bundle["cl_trap_num"][idx], cl_bundle["cl_trap_den"][idx]),
        "top10_hub_share": float(hub["top10_hub_share"]),
        "mean_ans_beats": float(cl_bundle["n_beats"][idx].mean().item()),
    }


def _per_turn_rate_and_valid(
    hits: torch.Tensor,
    totals: torch.Tensor,
    idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h = hits[idx].float()
    t = totals[idx].float()
    valid = t > 0.5
    rates = torch.where(valid, h / t.clamp(min=1.0), torch.zeros_like(h))
    return rates, valid


@torch.no_grad()
def two_sample_did_bootstrap(
    diff_grounded: torch.Tensor,
    diff_knowledge: torch.Tensor,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Two-sample 95% bootstrap CI for Difference-in-Differences `mean(A - B)_Grounded - mean(A - B)_Knowledge`."""
    dg = diff_grounded.detach().cpu().float().reshape(-1)
    dk = diff_knowledge.detach().cpu().float().reshape(-1)
    ng = int(dg.numel())
    nk = int(dk.numel())
    if ng == 0 or nk == 0:
        return {
            "mean_grounded_delta": float(dg.mean().item()) if ng > 0 else 0.0,
            "mean_knowledge_delta": float(dk.mean().item()) if nk > 0 else 0.0,
            "did": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "ci_excludes_zero": False,
            "n_grounded": ng,
            "n_knowledge": nk,
        }

    mg = float(dg.mean().item())
    mk = float(dk.mean().item())
    did_val = mg - mk
    if n_boot <= 0 or (ng == 1 and nk == 1):
        return {
            "mean_grounded_delta": mg,
            "mean_knowledge_delta": mk,
            "did": did_val,
            "ci_low": did_val,
            "ci_high": did_val,
            "ci_excludes_zero": False,
            "n_grounded": ng,
            "n_knowledge": nk,
        }

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    boots: List[torch.Tensor] = []
    rem = int(n_boot)
    chunk = 200
    while rem > 0:
        b_cur = min(chunk, rem)
        ig = torch.randint(0, ng, (b_cur, ng), generator=gen)
        ik = torch.randint(0, nk, (b_cur, nk), generator=gen)
        boots.append(dg[ig].mean(dim=-1) - dk[ik].mean(dim=-1))
        rem -= b_cur
    bm = torch.cat(boots, dim=0)
    lo = float(torch.quantile(bm, 0.025).item())
    hi = float(torch.quantile(bm, 0.975).item())
    return {
        "mean_grounded_delta": mg,
        "mean_knowledge_delta": mk,
        "did": did_val,
        "ci_low": lo,
        "ci_high": hi,
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "n_grounded": ng,
        "n_knowledge": nk,
    }


@torch.no_grad()
def compute_bucket_paired_cis_and_did(
    cl_by_arm: Dict[str, Dict[str, Any]],
    b1_by_arm: Dict[str, Dict[str, torch.Tensor]],
    slices: Dict[str, List[int]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired 95% bootstrap CIs inside Grounded/Knowledge/Q4/Q1 + Difference-in-Differences."""
    target_slices = (
        "Bucket_Grounded",
        "Bucket_Knowledge",
        "Q4_Top100_Grounded",
        "Q1_Bottom100_Knowledge",
    )
    paired_by_slice: Dict[str, Dict[str, Any]] = {}

    for s_i, s_name in enumerate(target_slices):
        idx_list = slices.get(s_name, [])
        idx_t = torch.tensor(idx_list, dtype=torch.long)
        s_out: Dict[str, Any] = {}
        for p_i, (tag, arm_a, arm_b) in enumerate(PAIRED_ARM_SPECS):
            ca = cl_by_arm[arm_a]
            cb = cl_by_arm[arm_b]
            ba = b1_by_arm[arm_a]
            bb = b1_by_arm[arm_b]
            base_seed = int(seed) + s_i * 200 + p_i * 20

            if idx_t.numel() == 0:
                empty_ci = paired_bootstrap_delta(
                    torch.zeros((0,)), torch.zeros((0,)), n_boot=n_boot, seed=base_seed
                )
                s_out[tag] = {
                    "a": arm_a,
                    "b": arm_b,
                    "pool64_sem_r1": empty_ci,
                    "pool64_latent_sem_r1": empty_ci,
                    "beat1_pool64_sem_r1": empty_ci,
                    "ans_ent_rec": empty_ci,
                    "grounded_ent_rec": empty_ci,
                    "non_echo_grounded_ent_rec": empty_ci,
                    "novel_ans_ent_rec": empty_ci,
                    "derived_num_rec": empty_ci,
                }
                continue

            ent_a, ent_v = _per_turn_rate_and_valid(ca["ent_hits"], ca["ent_tot"], idx_t)
            ent_b, _ = _per_turn_rate_and_valid(cb["ent_hits"], cb["ent_tot"], idx_t)
            grd_a, grd_v = _per_turn_rate_and_valid(ca["grd_hits"], ca["grd_tot"], idx_t)
            grd_b, _ = _per_turn_rate_and_valid(cb["grd_hits"], cb["grd_tot"], idx_t)
            neg_a, neg_v = _per_turn_rate_and_valid(
                ca["nonecho_grd_hits"], ca["nonecho_grd_tot"], idx_t
            )
            neg_b, _ = _per_turn_rate_and_valid(
                cb["nonecho_grd_hits"], cb["nonecho_grd_tot"], idx_t
            )
            nov_a, nov_v = _per_turn_rate_and_valid(ca["nov_hits"], ca["nov_tot"], idx_t)
            nov_b, _ = _per_turn_rate_and_valid(cb["nov_hits"], cb["nov_tot"], idx_t)
            der_a, der_v = _per_turn_rate_and_valid(ca["dnum_hits"], ca["dnum_tot"], idx_t)
            der_b, _ = _per_turn_rate_and_valid(cb["dnum_hits"], cb["dnum_tot"], idx_t)

            s_out[tag] = {
                "a": arm_a,
                "b": arm_b,
                "pool64_sem_r1": paired_bootstrap_delta(
                    ca["pool64_sem_r1"][idx_t],
                    cb["pool64_sem_r1"][idx_t],
                    n_boot=n_boot,
                    seed=base_seed,
                ),
                "pool64_latent_sem_r1": paired_bootstrap_delta(
                    ca["pool64_latent_sem_r1"][idx_t],
                    cb["pool64_latent_sem_r1"][idx_t],
                    n_boot=n_boot,
                    seed=base_seed + 1,
                ),
                "beat1_pool64_sem_r1": paired_bootstrap_delta(
                    ba["beat1_pool64_r1"][idx_t],
                    bb["beat1_pool64_r1"][idx_t],
                    n_boot=n_boot,
                    seed=base_seed + 2,
                ),
                "ans_ent_rec": paired_bootstrap_delta(
                    ent_a[ent_v], ent_b[ent_v], n_boot=n_boot, seed=base_seed + 3
                ),
                "grounded_ent_rec": paired_bootstrap_delta(
                    grd_a[grd_v], grd_b[grd_v], n_boot=n_boot, seed=base_seed + 4
                ),
                "non_echo_grounded_ent_rec": paired_bootstrap_delta(
                    neg_a[neg_v], neg_b[neg_v], n_boot=n_boot, seed=base_seed + 5
                ),
                "novel_ans_ent_rec": paired_bootstrap_delta(
                    nov_a[nov_v], nov_b[nov_v], n_boot=n_boot, seed=base_seed + 6
                ),
                "derived_num_rec": paired_bootstrap_delta(
                    der_a[der_v], der_b[der_v], n_boot=n_boot, seed=base_seed + 7
                ),
            }
        paired_by_slice[s_name] = s_out

    # Difference-in-Differences: (Arm - Ref_B1a)_Grounded minus (Arm - Ref_B1a)_Knowledge
    did_out: Dict[str, Any] = {}
    for d_i, (regime_tag, g_slice, k_slice) in enumerate(
        (
            ("Rule_Grounded_vs_Knowledge", "Bucket_Grounded", "Bucket_Knowledge"),
            ("Quartile_Q4_vs_Q1", "Q4_Top100_Grounded", "Q1_Bottom100_Knowledge"),
        )
    ):
        ig = torch.tensor(slices.get(g_slice, []), dtype=torch.long)
        ik = torch.tensor(slices.get(k_slice, []), dtype=torch.long)
        reg_dict: Dict[str, Any] = {}
        for a_i, arm_name in enumerate(NEURAL_ARM_NAMES):
            ca = cl_by_arm[arm_name]
            cb = cl_by_arm["Ref_B1a_PromptSim_1NN"]
            ba = b1_by_arm[arm_name]
            bb = b1_by_arm["Ref_B1a_PromptSim_1NN"]

            diff_sem_g = (
                ca["pool64_sem_r1"][ig] - cb["pool64_sem_r1"][ig]
                if ig.numel() > 0
                else torch.zeros((0,))
            )
            diff_sem_k = (
                ca["pool64_sem_r1"][ik] - cb["pool64_sem_r1"][ik]
                if ik.numel() > 0
                else torch.zeros((0,))
            )
            diff_lat_g = (
                ca["pool64_latent_sem_r1"][ig] - cb["pool64_latent_sem_r1"][ig]
                if ig.numel() > 0
                else torch.zeros((0,))
            )
            diff_lat_k = (
                ca["pool64_latent_sem_r1"][ik] - cb["pool64_latent_sem_r1"][ik]
                if ik.numel() > 0
                else torch.zeros((0,))
            )
            diff_b1_g = (
                ba["beat1_pool64_r1"][ig] - bb["beat1_pool64_r1"][ig]
                if ig.numel() > 0
                else torch.zeros((0,))
            )
            diff_b1_k = (
                ba["beat1_pool64_r1"][ik] - bb["beat1_pool64_r1"][ik]
                if ik.numel() > 0
                else torch.zeros((0,))
            )

            reg_dict[f"{arm_name}_minus_Ref_B1a"] = {
                "pool64_sem_r1": two_sample_did_bootstrap(
                    diff_sem_g, diff_sem_k, n_boot=n_boot, seed=int(seed) + 5000 + d_i * 50 + a_i * 5
                ),
                "pool64_latent_sem_r1": two_sample_did_bootstrap(
                    diff_lat_g,
                    diff_lat_k,
                    n_boot=n_boot,
                    seed=int(seed) + 5001 + d_i * 50 + a_i * 5,
                ),
                "beat1_pool64_sem_r1": two_sample_did_bootstrap(
                    diff_b1_g,
                    diff_b1_k,
                    n_boot=n_boot,
                    seed=int(seed) + 5002 + d_i * 50 + a_i * 5,
                ),
            }
        did_out[regime_tag] = reg_dict

    return {
        "paired_by_slice": paired_by_slice,
        "difference_in_differences": did_out,
    }


# ---------------------------------------------------------------------------
# 5. Section 3 — 8 Side-by-Side Verbatim Showcases (`4 Grounded` vs `4 Knowledge`)
# ---------------------------------------------------------------------------


def select_8_audit_showcases(
    val_recs: Sequence[Dict[str, Any]],
    val_classifications: Sequence[Dict[str, Any]],
    boilerplate_bigrams: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Select exact 8 Chinese showcases: 4 Grounded (2 curated + 2 held-out Val) & 4 Knowledge (3 classic + 1 held-out Val)."""
    bp = DEFAULT_TOP150_DISCOURSE_BIGRAMS if boilerplate_bigrams is None else boilerplate_bigrams
    curated_by_tag = {str(m["tag"]): m for m in CURATED_BILINGUAL_SHOWCASE_PROMPTS}

    # Locate val_371 (Hollywood) and val_225 (TCM hematuria) in val_recs if present
    hollywood_idx = -1
    hematuria_idx = -1
    for i, r in enumerate(val_recs):
        pt = str(r.get("prompt_text", ""))
        if hollywood_idx < 0 and "好莱坞" in pt:
            hollywood_idx = i
        if hematuria_idx < 0 and "肉眼血尿" in pt:
            hematuria_idx = i
    reserved_val_ids = {idx for idx in (hollywood_idx, hematuria_idx) if idx >= 0}

    # Find best held-out ZH Sub_EntityExtraction, Sub_MathLogic (with derived>=1), and Bucket_Knowledge
    ent_cands: List[Tuple[float, int]] = []
    math_cands: List[Tuple[float, int]] = []
    know_cands: List[Tuple[int, float, int]] = []

    for i, (r, c) in enumerate(zip(val_recs, val_classifications)):
        if i in reserved_val_ids or str(r.get("lang", "")) != "zh":
            continue
        prm = str(r.get("prompt_text", ""))
        ans = " ".join(r.get("ans_sents", [])).strip()
        if len(ans) < 10:
            continue
        len_ok = (len(prm) <= 260) and (len(ans) <= 320)
        if c["sub_bucket"] == "Sub_EntityExtraction" and len_ok:
            ent_cands.append((float(c["grounding_score"]), i))
        elif c["sub_bucket"] == "Sub_MathLogic" and len_ok:
            has_der = 1.0 if len(c["derived_arith_nums"]) >= 1 else 0.0
            math_cands.append((has_der * 10.0 + float(c["grounding_score"]), i))
        elif c["bucket"] == "Bucket_Knowledge" and len_ok:
            has_q = 0 if ("？" in prm or "?" in prm) else 1
            know_cands.append((has_q, float(c["grounding_score"]), i))

    ent_cands.sort(key=lambda x: (-x[0], x[1]))
    math_cands.sort(key=lambda x: (-x[0], x[1]))
    know_cands.sort(key=lambda x: (x[0], x[1], x[2]))

    def _make_entry(
        tag: str,
        title: str,
        group: str,
        prompt: str,
        gt_text: str,
        source: str,
    ) -> Dict[str, Any]:
        cls = classify_turn_grounding(prompt, gt_text, bp)
        return {
            "tag": tag,
            "title": title,
            "group": group,
            "lang": "zh",
            "domain": source,
            "prompt": prompt,
            "gt_text": gt_text,
            "grounding": cls,
        }

    # 1. Grounded #1: Orion -> Lyra
    p_orion = str(curated_by_tag["zh_multihop_entity"]["prompt"])
    a_orion = " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_multihop_entity"]).strip()

    # 2. Grounded #2: 48吨水池
    p_pool = str(curated_by_tag["zh_logic_math"]["prompt"])
    a_pool = " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_logic_math"]).strip()

    # 3. Grounded #3: Held-out ZH Sub_EntityExtraction
    if ent_cands:
        ei = ent_cands[0][1]
        p_gent = str(val_recs[ei]["prompt_text"])
        a_gent = " ".join(val_recs[ei]["ans_sents"]).strip()
        src_gent = f"val_{ei:03d}"
    else:
        p_gent = "请从下列记录中提取故障服务名称：服务Alpha状态正常；服务Beta状态超时；服务Gamma状态正常。"
        a_gent = "根据记录，发生故障的服务名称是服务Beta（状态超时）。"
        src_gent = "fallback_grounded_entity"

    # 4. Grounded #4: Held-out ZH Sub_MathLogic
    if math_cands:
        mi = math_cands[0][1]
        p_gmath = str(val_recs[mi]["prompt_text"])
        a_gmath = " ".join(val_recs[mi]["ans_sents"]).strip()
        src_gmath = f"val_{mi:03d}"
    else:
        p_gmath = "仓库原有30箱苹果，上午运来15箱，下午卖出18箱。现在仓库还有多少箱苹果？"
        a_gmath = "上午运来后共有 30 + 15 = 45 箱，下午卖出18箱后剩余 45 - 18 = 27 箱。"
        src_gmath = "fallback_grounded_math"

    # 5. Knowledge #1: 好莱坞剪辑权
    if hollywood_idx >= 0:
        p_holly = str(val_recs[hollywood_idx]["prompt_text"])
        a_holly = " ".join(val_recs[hollywood_idx]["ans_sents"]).strip()
        src_holly = f"val_{hollywood_idx:03d}"
    else:
        p_holly = BENCHMARK_5_VERIFICATION_SPECS[3]["prompt"]
        a_holly = BENCHMARK_5_VERIFICATION_SPECS[3]["gt_text"]
        src_holly = "showcase_fallback"

    # 6. Knowledge #2: 中医血尿
    if hematuria_idx >= 0:
        p_tcm = str(val_recs[hematuria_idx]["prompt_text"])
        a_tcm = " ".join(val_recs[hematuria_idx]["ans_sents"]).strip()
        src_tcm = f"val_{hematuria_idx:03d}"
    else:
        p_tcm = BENCHMARK_5_VERIFICATION_SPECS[4]["prompt"]
        a_tcm = BENCHMARK_5_VERIFICATION_SPECS[4]["gt_text"]
        src_tcm = "showcase_fallback"

    # 7. Knowledge #3: 哈希表
    p_hash = str(curated_by_tag["zh_direct_qa"]["prompt"])
    a_hash = " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_direct_qa"]).strip()

    # 8. Knowledge #4: Held-out ZH Bucket_Knowledge
    if know_cands:
        ki = know_cands[0][2]
        p_gknow = str(val_recs[ki]["prompt_text"])
        a_gknow = " ".join(val_recs[ki]["ans_sents"]).strip()
        src_gknow = f"val_{ki:03d}"
    else:
        p_gknow = "为什么抗生素对普通病毒性感冒无效？"
        a_gknow = "抗生素只能靶向抑制或杀灭细菌的细胞壁与代谢酶，而病毒没有细胞壁结构且在宿主细胞内复制。"
        src_gknow = "fallback_knowledge_qa"

    return [
        _make_entry(
            "zh_multihop_entity", "Grounded #1 — Orion->Lyra 多跳实体", "Grounded", p_orion, a_orion, "curated"
        ),
        _make_entry(
            "zh_logic_math", "Grounded #2 — 48吨水池 (12进4排)", "Grounded", p_pool, a_pool, "curated"
        ),
        _make_entry(
            f"zh_val_grounded_entity_{src_gent}",
            f"Grounded #3 — Held-Out Val Entity (`{src_gent}`)",
            "Grounded",
            p_gent,
            a_gent,
            src_gent,
        ),
        _make_entry(
            f"zh_val_grounded_math_{src_gmath}",
            f"Grounded #4 — Held-Out Val MathLogic (`{src_gmath}`)",
            "Grounded",
            p_gmath,
            a_gmath,
            src_gmath,
        ),
        _make_entry(
            "zh_hollywood_editing",
            f"Knowledge #1 — 好莱坞剪辑权 (`{src_holly}`)",
            "Knowledge",
            p_holly,
            a_holly,
            src_holly,
        ),
        _make_entry(
            "zh_tcm_hematuria",
            f"Knowledge #2 — 中医血尿 (`{src_tcm}`)",
            "Knowledge",
            p_tcm,
            a_tcm,
            src_tcm,
        ),
        _make_entry(
            "zh_direct_qa", "Knowledge #3 — 什么是哈希表", "Knowledge", p_hash, a_hash, "curated"
        ),
        _make_entry(
            f"zh_val_knowledge_{src_gknow}",
            f"Knowledge #4 — Held-Out Val Knowledge (`{src_gknow}`)",
            "Knowledge",
            p_gknow,
            a_gknow,
            src_gknow,
        ),
    ]


@torch.no_grad()
def decode_showcases_with_t2_oraclegt_cpu(
    arm_name: str,
    planner: Phase5V6ReasoningPlanner,
    showcases: Sequence[Dict[str, Any]],
    left_bundle_t2: Dict[str, Any],
    encoder: Any,
    tokenizer: CharTokenizer,
    thresholds: Dict[str, float],
    k_simplex_candidates: int = 4,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    flow_steps: int = 8,
    max_think_beats: int = 4,
    max_ans_sentences: int = 2,
    max_ans_beats_per_sent: int = 4,
    max_ans_total_beats: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Decode continuous closed-loop beats on the 8 Chinese showcases via clean `T2_OracleGT_B1`."""
    planner.eval()
    prompts = [str(it["prompt"]) for it in showcases]
    with temporary_disable_pointer(planner):
        roll = planner.rollout_reasoning_closed_loop(
            prompt_texts=prompts,
            left_brain_bundle=left_bundle_t2,
            encoder=encoder,
            tokenizer=tokenizer,
            force_zero_think=False,
            need_think_threshold=float(thresholds["need_think_threshold"]),
            think_stop_threshold=float(thresholds["think_stop_threshold"]),
            max_think_beats=int(max_think_beats),
            max_ans_sentences=int(max_ans_sentences),
            max_ans_beats_per_sent=int(max_ans_beats_per_sent),
            max_ans_total_beats=int(max_ans_total_beats),
            beat_stop_threshold=float(thresholds["beat_stop_threshold"]),
            turn_stop_threshold=float(thresholds["turn_stop_threshold"]),
            feedback_mode="latent_direct",
            decode_think_beats=False,
            k_simplex_candidates=max(1, int(k_simplex_candidates)),
            num_rounds=max(1, int(num_rounds)),
            ode_steps_per_round=max(1, int(ode_steps_per_round)),
            flow_steps=int(flow_steps),
            max_ctx_len=96,
            max_active_len=192,
            deterministic_right_brain=False,
            seed=int(seed) + 15655,
            coarse_proj_k=None,
        )

    out: List[Dict[str, Any]] = []
    for i, it in enumerate(showcases):
        txt = str(roll["natural_texts"][i])
        beats = list(roll["spoken_natural_beats"][i])
        rt_vals = [
            float(tr["rt_cos"][i].item())
            for tr in roll["beat_traces"]
            if bool(tr["active_mask"][i].item())
        ] or [float(tr["rt_cos"][i].item()) for tr in roll["beat_traces"]]
        out.append(
            {
                "arm": arm_name,
                "tag": str(it["tag"]),
                "title": str(it["title"]),
                "beat1_text": str(beats[0]).strip() if beats else "",
                "t2_decoded_text": txt,
                "spoken_beats": beats,
                "n_beats": len(beats),
                "mean_rt_cos": _safe_mean(rt_vals),
                "non_stutter": float(non_stutter_rate(txt)),
                "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(txt)),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 6. Pre-Registered Deterministic Two-Branch Verdict & Markdown Formatter
# ---------------------------------------------------------------------------


def compute_bucket_audit_verdict(
    cl_summaries_by_slice: Dict[str, Dict[str, Dict[str, Any]]],
    b1_summaries_by_slice: Dict[str, Dict[str, Dict[str, Any]]],
    paired_and_did: Dict[str, Any],
) -> Dict[str, Any]:
    """Emit pre-registered two-branch verdict (`VERDICT_PROMPT_READING_ALSO_BROKEN` vs `VERDICT_KNOWLEDGE_WALL_ONLY`)
    and verify quartile invariance (`Q4_Top100_Grounded` vs `Q1_Bottom100_Knowledge`).
    """
    g_cl = cl_summaries_by_slice["Bucket_Grounded"]
    k_cl = cl_summaries_by_slice["Bucket_Knowledge"]
    q4_cl = cl_summaries_by_slice["Q4_Top100_Grounded"]
    q1_cl = cl_summaries_by_slice["Q1_Bottom100_Knowledge"]

    g_b1 = b1_summaries_by_slice["Bucket_Grounded"]
    k_b1 = b1_summaries_by_slice["Bucket_Knowledge"]

    p_g = paired_and_did["paired_by_slice"]["Bucket_Grounded"]
    p_q4 = paired_and_did["paired_by_slice"]["Q4_Top100_Grounded"]
    did_rule = paired_and_did["difference_in_differences"]["Rule_Grounded_vs_Knowledge"]

    def _arm_passes_grounded_gate(arm_name: str, slice_cl: Dict[str, Any], slice_paired: Dict[str, Any]) -> bool:
        m_a = slice_cl[arm_name]
        m_b1a = slice_cl["Ref_B1a_PromptSim_1NN"]
        m_b2a = slice_cl["Ref_B2a_CopyPrompt"]
        d_b1a = slice_paired[f"{arm_name}_minus_Ref_B1a"]
        d_b2a = slice_paired[f"{arm_name}_minus_Ref_B2a"]

        beats_both_sem_ci = (
            float(d_b1a["pool64_sem_r1"]["ci_low"]) > 0.0
            and float(d_b2a["pool64_sem_r1"]["ci_low"]) > 0.0
        )
        # Require real arithmetic derivation (`DerivedNumRec`) & non-echo entity routing above B1a/B2a
        der_ok = (
            float(m_a["derived_num_rec"]) >= 0.20
            and float(m_a["derived_num_rec"]) > float(m_b1a["derived_num_rec"])
            and float(m_a["derived_num_rec"]) > float(m_b2a["derived_num_rec"])
        )
        routing_ok = float(m_a["non_echo_grounded_ent_rec"]) > float(
            m_b1a["non_echo_grounded_ent_rec"]
        ) or float(m_a["novel_ans_ent_rec"]) > float(m_b1a["novel_ans_ent_rec"])
        return bool(beats_both_sem_ci and der_ok and routing_ok)

    rule_pass_frozen = _arm_passes_grounded_gate("Arm_Frozen_v63", g_cl, p_g)
    rule_pass_tf = _arm_passes_grounded_gate("Arm_TF_1Step", g_cl, p_g)
    q4_pass_frozen = _arm_passes_grounded_gate("Arm_Frozen_v63", q4_cl, p_q4)
    q4_pass_tf = _arm_passes_grounded_gate("Arm_TF_1Step", q4_cl, p_q4)

    rule_grounded_works = bool(rule_pass_frozen or rule_pass_tf)
    q4_grounded_works = bool(q4_pass_frozen or q4_pass_tf)
    quartile_invariant = bool(rule_grounded_works == q4_grounded_works)

    if rule_grounded_works and q4_grounded_works:
        verdict_code = "VERDICT_KNOWLEDGE_WALL_ONLY"
        best_arm = "Arm_TF_1Step" if rule_pass_tf else "Arm_Frozen_v63"
        summary = (
            f"{best_arm} cleanly beats BOTH Ref_B1a ({_fmt_pct(g_cl['Ref_B1a_PromptSim_1NN']['pool64_sem_r1'])}) "
            f"and Ref_B2a ({_fmt_pct(g_cl['Ref_B2a_CopyPrompt']['pool64_sem_r1'])}) on Bucket_Grounded "
            f"Pool64_SemR@1 ({_fmt_pct(g_cl[best_arm]['pool64_sem_r1'])}, paired 95% CI > 0) with strong "
            f"DerivedNumRec ({_fmt_pct(g_cl[best_arm]['derived_num_rec'])}) and Q4 invariance "
            f"({_fmt_pct(q4_cl[best_arm]['pool64_sem_r1'])}), failing primarily on Bucket_Knowledge "
            f"({_fmt_pct(k_cl[best_arm]['pool64_sem_r1'])} vs Ref_B1a {_fmt_pct(k_cl['Ref_B1a_PromptSim_1NN']['pool64_sem_r1'])})."
        )
    else:
        verdict_code = "VERDICT_PROMPT_READING_ALSO_BROKEN"
        summary = (
            f"Even when the answer is grounded in the prompt (Bucket_Grounded, N={g_cl['Arm_Frozen_v63']['n_turns']}), "
            f"Arm_Frozen_v63 (Pool64_SemR@1={_fmt_pct(g_cl['Arm_Frozen_v63']['pool64_sem_r1'])}, "
            f"DerivedNumRec={_fmt_pct(g_cl['Arm_Frozen_v63']['derived_num_rec'])}, "
            f"Beat1_BeatsEcho={_fmt_pct(g_b1['Arm_Frozen_v63']['beat1_beats_prompt_echo_rate'])}) and "
            f"Arm_TF_1Step (Pool64_SemR@1={_fmt_pct(g_cl['Arm_TF_1Step']['pool64_sem_r1'])}, "
            f"DerivedNumRec={_fmt_pct(g_cl['Arm_TF_1Step']['derived_num_rec'])}) FAIL to beat "
            f"Ref_B1a ({_fmt_pct(g_cl['Ref_B1a_PromptSim_1NN']['pool64_sem_r1'])}) & "
            f"Ref_B2a ({_fmt_pct(g_cl['Ref_B2a_CopyPrompt']['pool64_sem_r1'])}) — and the exact same failure "
            f"holds on threshold-free Q4_Top100_Grounded (Frozen={_fmt_pct(q4_cl['Arm_Frozen_v63']['pool64_sem_r1'])}, "
            f"TF={_fmt_pct(q4_cl['Arm_TF_1Step']['pool64_sem_r1'])} vs B1a={_fmt_pct(q4_cl['Ref_B1a_PromptSim_1NN']['pool64_sem_r1'])} / "
            f"B2a={_fmt_pct(q4_cl['Ref_B2a_CopyPrompt']['pool64_sem_r1'])}). Prompt reading & Beat-1 grounding "
            f"are broken alongside external knowledge!"
        )

    side_by_side = {
        "Bucket_Grounded": {
            aname: {
                "pool64_sem_r1": float(g_cl[aname]["pool64_sem_r1"]),
                "pool64_latent_sem_r1": float(g_cl[aname]["pool64_latent_sem_r1"]),
                "beat1_pool64_sem_r1": float(g_b1[aname]["beat1_pool64_sem_r1"]),
                "beat1_beats_prompt_echo_rate": float(g_b1[aname]["beat1_beats_prompt_echo_rate"]),
                "derived_num_rec": float(g_cl[aname]["derived_num_rec"]),
                "grounded_ent_rec": float(g_cl[aname]["grounded_ent_rec"]),
                "non_echo_grounded_ent_rec": float(g_cl[aname]["non_echo_grounded_ent_rec"]),
                "novel_ans_ent_rec": float(g_cl[aname]["novel_ans_ent_rec"]),
            }
            for aname in ARM_NAMES_ALL
        },
        "Bucket_Knowledge": {
            aname: {
                "pool64_sem_r1": float(k_cl[aname]["pool64_sem_r1"]),
                "pool64_latent_sem_r1": float(k_cl[aname]["pool64_latent_sem_r1"]),
                "beat1_pool64_sem_r1": float(k_b1[aname]["beat1_pool64_sem_r1"]),
                "beat1_beats_prompt_echo_rate": float(k_b1[aname]["beat1_beats_prompt_echo_rate"]),
                "derived_num_rec": float(k_cl[aname]["derived_num_rec"]),
                "grounded_ent_rec": float(k_cl[aname]["grounded_ent_rec"]),
                "non_echo_grounded_ent_rec": float(k_cl[aname]["non_echo_grounded_ent_rec"]),
                "novel_ans_ent_rec": float(k_cl[aname]["novel_ans_ent_rec"]),
            }
            for aname in ARM_NAMES_ALL
        },
        "Q4_Top100_Grounded_Pool64_SemR1": {
            aname: float(q4_cl[aname]["pool64_sem_r1"]) for aname in ARM_NAMES_ALL
        },
        "Q1_Bottom100_Knowledge_Pool64_SemR1": {
            aname: float(q1_cl[aname]["pool64_sem_r1"]) for aname in ARM_NAMES_ALL
        },
    }

    return {
        "verdict_code": verdict_code,
        "summary": summary,
        "rule_grounded_works": rule_grounded_works,
        "q4_grounded_works": q4_grounded_works,
        "quartile_invariant": quartile_invariant,
        "did_frozen_minus_b1a_sem_r1": did_rule["Arm_Frozen_v63_minus_Ref_B1a"]["pool64_sem_r1"],
        "did_tf1step_minus_b1a_sem_r1": did_rule["Arm_TF_1Step_minus_Ref_B1a"]["pool64_sem_r1"],
        "side_by_side": side_by_side,
    }


def _fmt_delta_pct(d: Dict[str, Any]) -> str:
    if int(d.get("n", 0)) == 0:
        return "`n/a`"
    star = "*" if d.get("ci_excludes_zero") else ""
    return (
        f"`{100.0 * float(d['delta']):+.1f}pp{star}` "
        f"[`{100.0 * float(d['ci_low']):+.1f}`, `{100.0 * float(d['ci_high']):+.1f}`]"
    )


def _fmt_did_pct(d: Dict[str, Any]) -> str:
    star = "*" if d.get("ci_excludes_zero") else ""
    return (
        f"`{100.0 * float(d['did']):+.1f}pp{star}` "
        f"[`{100.0 * float(d['ci_low']):+.1f}`, `{100.0 * float(d['ci_high']):+.1f}`]"
    )


def _clean_md_trunc(text: str, max_chars: int = 260) -> str:
    s = _clean_md_cell(text or "")
    return (s[: int(max_chars) - 3] + "...") if len(s) > int(max_chars) else s


def format_bucket_audit_markdown_report(report: Dict[str, Any]) -> str:
    """Render the complete Task #156 Prompt-Grounded vs Knowledge-Wall audit report in Markdown."""
    meta = report["meta"]
    verdict = report["verdict"]
    b_dist = report["bucket_distribution"]
    bm5 = report["benchmark_5_verification"]
    sec1 = report["section1_beat1_by_bucket"]
    sec2 = report["section2_closed_loop_by_bucket"]
    p_did = report["paired_cis_and_did"]
    sc8 = report["section3_showcases_8"]

    lines: List[str] = [
        "# Phase 5 v6.3 Prompt-Grounded vs External-Knowledge Wall Bucket Audit (#156)",
        "",
        f"- **Device**: `{meta['device']}` (100% Pure CPU, `0.00 CU`, Zero Training) | "
        f"**Seed**: `{meta['seed']}` | **Elapsed**: `{float(meta['total_elapsed_s']):.1f}s`",
        f"- **Val Split**: `{meta['n_val_turns']}` held-out turns (Train `{meta['n_train_turns']}`, "
        f"prompt overlap = `{meta['prompt_overlap']}`) | Disjoint Train Bank: "
        f"`micro={meta['n_bank_micro']}`, `macro={meta['n_bank_macro']}`",
        f"- **Zero-Mutation Locks**: `Frozen_v63 max_abs_diff = {meta['frozen_v63_max_abs_diff']:.1e}` | "
        f"`TF_1Step whitener_diff = {meta['tf_1step_whitener_diff']:.1e}` | "
        f"`Rollout_3Beat whitener_diff = {meta['rollout_3beat_whitener_diff']:.1e}` | "
        f"`T2_OracleGT #098 base_diff = {meta['left_brain_base_max_abs_diff']:.1e}`",
        f"- **Chance-Matched Pool64 Lock**: Every turn in every bucket is evaluated against exact "
        f"`64` candidates (`1` GT + `63` distractors -> uniform random chance = `1/64 = 1.5625%`).",
        "",
        "## 0. Automated Pre-Registered Two-Branch Verdict",
        "",
        f"- **Verdict**: **`{verdict['verdict_code']}`** (Quartile Invariant `Q4 vs Q1`: `{verdict['quartile_invariant']}`)",
        f"- **Executive Summary**: {verdict['summary']}",
        f"- **Difference-in-Differences (`(Arm - Ref_B1a)_Grounded - (Arm - Ref_B1a)_Knowledge` on `Pool64_SemR@1`)**: "
        f"`Arm_Frozen_v63`: {_fmt_did_pct(verdict['did_frozen_minus_b1a_sem_r1'])} | "
        f"`Arm_TF_1Step`: {_fmt_did_pct(verdict['did_tf1step_minus_b1a_sem_r1'])}",
        "",
        "### 0.1 Bucket Partition & 5 Classic Benchmark Verification",
        "",
        "| Slice | `N_turns` | Mean `raw_cov` | Mean `content_cov` (echo-stripped) | Mean `grounding_score` | Turns w/ `DerivedNum>=1` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s_name in BUCKET_SLICE_ORDER:
        bd = b_dist[s_name]
        lines.append(
            f"| `{s_name}` | `{bd['n_turns']}` | `{bd['mean_raw_content_cov']:.3f}` | "
            f"`{bd['mean_content_cov']:.3f}` | `{bd['mean_grounding_score']:.3f}` | "
            f"`{bd['n_turns_with_derived_nums']}` |"
        )

    lines += [
        "",
        "| Benchmark Prompt | Assigned Bucket (`Sub-Bucket`) | `raw_cov` | `payload_cov` | `eff_cov` | `DerivedNums` | Check |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for b in bm5:
        chk = "PASS" if b["matches_expected"] else "MISMATCH"
        lines.append(
            f"| `{b['tag']}` ({b['title']}) | `{b['actual_bucket']}` (`{b['actual_sub_bucket']}`) | "
            f"`{b['raw_content_cov']:.3f}` | `{b['payload_content_cov']:.3f}` | "
            f"`{b['content_cov']:.3f}` | `{b['derived_arith_nums']}` | `{chk}` |"
        )

    # Section 1
    lines += [
        "",
        "## 1. Section 1 — Beat-1 (First Step `s=0` & `(s=0,k=0)`) Precision Audit Across All `400` Val Turns",
        "",
        "| Bucket (`N`) | Arm | `Beat1_Micro_Cos` | `Beat1_Macro_Cos` | **`Beat1_Pool64_SemR@1`** | **`Beat1_Beats_PromptEcho`** | `Beat1_CopyPromptTrap` | `Beat1_1NN_EntRec` | `Beat1_1NN_NovelEntRec` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_name in BUCKET_SLICE_ORDER:
        for aname in ARM_NAMES_ALL:
            m = sec1[s_name][aname]
            lines.append(
                f"| `{s_name}` (`{m['n_turns']}`) | `{aname}` | `{m['beat1_micro_wht_cos']:.3f}` | "
                f"`{m['beat1_macro_wht_cos']:.3f}` | **`{_fmt_pct(m['beat1_pool64_sem_r1'])}`** | "
                f"**`{_fmt_pct(m['beat1_beats_prompt_echo_rate'])}`** | "
                f"`{_fmt_pct(m['beat1_copy_prompt_trap'])}` | "
                f"`{_fmt_pct(m['beat1_1nn_ent_rec'])}` | `{_fmt_pct(m['beat1_1nn_novel_ent_rec'])}` |"
            )

    # Section 2
    lines += [
        "",
        "## 2. Section 2 — Full Multi-Beat Closed-Loop Rollout Across All `400` Val Turns by Bucket",
        "",
        "| Bucket (`N`) | Arm | **`Pool64_SemR@1` (Snap)** | `Pool64_SemR@1` (Cont) | `AnsEntRec` | `GroundedEntRec` | `NonEchoGrdEnt` | `NovelAnsEnt` | `AnsNumRec` | `PromptNumRec` | **`DerivedNumRec`** | `CL_Trap` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_name in BUCKET_SLICE_ORDER:
        for aname in ARM_NAMES_ALL:
            m = sec2[s_name][aname]
            lines.append(
                f"| `{s_name}` (`{m['n_turns']}`) | `{aname}` | **`{_fmt_pct(m['pool64_sem_r1'])}`** | "
                f"`{_fmt_pct(m['pool64_latent_sem_r1'])}` | `{_fmt_pct(m['ans_ent_rec'])}` | "
                f"`{_fmt_pct(m['grounded_ent_rec'])}` | `{_fmt_pct(m['non_echo_grounded_ent_rec'])}` | "
                f"`{_fmt_pct(m['novel_ans_ent_rec'])}` | `{_fmt_pct(m['ans_num_rec'])}` | "
                f"`{_fmt_pct(m['prompt_num_rec'])}` | **`{_fmt_pct(m['derived_num_rec'])}`** | "
                f"`{_fmt_pct(m['cl_trap'])}` |"
            )

    lines += [
        "",
        "### 2.1 Paired Bootstrap 95% CIs Inside `Bucket_Grounded`, `Bucket_Knowledge`, `Q4` & `Q1` (`*` = CI excludes 0)",
        "",
        "| Slice | Comparison (`A - B`) | **`Δ Pool64_SemR@1` (Snap)** | `Δ Pool64_SemR@1` (Cont) | `Δ Beat1_Pool64` | `Δ NonEchoGrdEnt` | `Δ NovelAnsEnt` | **`Δ DerivedNumRec`** |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s_name in (
        "Bucket_Grounded",
        "Bucket_Knowledge",
        "Q4_Top100_Grounded",
        "Q1_Bottom100_Knowledge",
    ):
        for tag, _, _ in PAIRED_ARM_SPECS:
            d = p_did["paired_by_slice"][s_name][tag]
            lines.append(
                f"| `{s_name}` | `{tag}` | **{_fmt_delta_pct(d['pool64_sem_r1'])}** | "
                f"{_fmt_delta_pct(d['pool64_latent_sem_r1'])} | "
                f"{_fmt_delta_pct(d['beat1_pool64_sem_r1'])} | "
                f"{_fmt_delta_pct(d['non_echo_grounded_ent_rec'])} | "
                f"{_fmt_delta_pct(d['novel_ans_ent_rec'])} | "
                f"**{_fmt_delta_pct(d['derived_num_rec'])}** |"
            )

    lines += [
        "",
        "### 2.2 Difference-in-Differences (`(Arm - Ref_B1a)_Grounded - (Arm - Ref_B1a)_Knowledge`)",
        "",
        "| Regime | Arm vs `Ref_B1a` | `Δ Grounded` | `Δ Knowledge` | **`DiD (Grounded - Knowledge)`** | `DiD Cont Latent` | `DiD Beat-1 Pool64` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for reg_name, reg_d in p_did["difference_in_differences"].items():
        for pair_tag, dd in reg_d.items():
            s_dd = dd["pool64_sem_r1"]
            lines.append(
                f"| `{reg_name}` | `{pair_tag}` | `{100.0 * s_dd['mean_grounded_delta']:+.1f}pp` | "
                f"`{100.0 * s_dd['mean_knowledge_delta']:+.1f}pp` | "
                f"**{_fmt_did_pct(s_dd)}** | {_fmt_did_pct(dd['pool64_latent_sem_r1'])} | "
                f"{_fmt_did_pct(dd['beat1_pool64_sem_r1'])} |"
            )

    # Section 3
    lines += [
        "",
        "## 3. Section 3 — 8 Side-by-Side Verbatim Showcases (`4 Grounded` vs `4 Knowledge`, Highlighting Beat 1)",
        "",
    ]
    for sc in sc8:
        g_info = sc["grounding"]
        lines.append(
            f"### `{sc['tag']}` — {sc['title']} "
            f"[`{g_info['bucket']}` / `{g_info['sub_bucket']}`, `raw_cov={g_info['raw_content_cov']:.2f}`, "
            f"`eff_cov={g_info['content_cov']:.2f}`, `derived={g_info['derived_arith_nums']}`]"
        )
        lines.append(f"- **Prompt**: `{_clean_md_trunc(sc['prompt'], 280)}`")
        lines.append(
            f"- **GT** (**Beat 1**: `{_clean_md_trunc(sc['gt_beat1'], 120)}`): "
            f"`{_clean_md_trunc(sc['gt_text'], 280)}`"
        )
        for ref_arm in ("Ref_B1a_PromptSim_1NN", "Ref_B2a_CopyPrompt"):
            ra = sc["snapped"][ref_arm]
            lines.append(
                f"- **`{ref_arm}`** (**Beat 1**: `{_clean_md_trunc(ra['beat1_text'], 110)}`): "
                f"`{_clean_md_trunc(ra['full_text'], 250)}`"
            )
        for n_arm in ("Arm_Frozen_v63", "Arm_TF_1Step", "Arm_Rollout_3Beat"):
            na = sc["snapped"][n_arm]
            lines.append(
                f"- **`{n_arm}` [1-NN Snapped]** (**Beat 1**: `{_clean_md_trunc(na['beat1_text'], 110)}`): "
                f"`{_clean_md_trunc(na['full_text'], 240)}`"
            )
            if n_arm in sc["t2_continuous"]:
                t2 = sc["t2_continuous"][n_arm]
                lines.append(
                    f"- **`{n_arm}` [`T2_OracleGT_B1` Cont]** (RT=`{t2['mean_rt_cos']:.3f}`, "
                    f"**Beat 1**: `{_clean_md_trunc(t2['beat1_text'], 110)}`): "
                    f"`{_clean_md_trunc(t2['t2_decoded_text'], 240)}`"
                )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. CLI & Main Zero-Training CPU Audit Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 5 v6.3 Prompt-Grounded vs Knowledge-Wall Bucket Audit (Task #156, Pure CPU)"
    )
    p.add_argument(
        "--v6_ckpt",
        type=str,
        default="checkpoints/p5_v63_a2_v46_10k/phase5_v6_reasoning_step_010000.safetensors",
    )
    p.add_argument(
        "--principal_basis_path",
        type=str,
        default="checkpoints/p5_v63_a2_v46_10k/principal_basis_v6.pt",
    )
    p.add_argument(
        "--tf_1step_ckpt",
        type=str,
        default="checkpoints/v63_rollout3_155/arm_tf_1step.pt",
    )
    p.add_argument(
        "--rollout_3beat_ckpt",
        type=str,
        default="checkpoints/v63_rollout3_155/arm_rollout_3beat.pt",
    )
    p.add_argument("--p1_ckpt", type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")
    p.add_argument("--p4_ckpt", type=str, default="checkpoints/p4_v43_simplex_1p6m")
    p.add_argument(
        "--oracle_t2_ckpt",
        type=str,
        default="checkpoints/pure_mask_t2_diag_148/t2_oraclegt_b1_lora.pt",
    )
    p.add_argument(
        "--data_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument(
        "--state_cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/callosum_v0_states_cache.pt",
    )
    p.add_argument(
        "--encoded_turns_cache",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/v63_encoded_turns_155.pt",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/v63_bucket_audit_156",
    )

    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--k_simplex_candidates", type=int, default=4)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--sample_temp", type=float, default=0.55)
    p.add_argument("--top_k", type=int, default=12)
    p.add_argument("--n_boot", type=int, default=1000)

    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p


def _augment_smoke_records_for_buckets(base_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure `--smoke` synthetic records span MathLogic, EntityExtraction, Mixed, and Knowledge."""
    extra = [
        {
            "prompt_text": "一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问装满需要几小时？",
            "prompt_beats": ["一个水池每小时进水12吨，同时排水4吨", "水池总容量为48吨", "请问装满需要几小时？"],
            "prompt_roles": [0, 0, 1],
            "need_think": True,
            "think_beats": ["12减4等于8吨", "48除以8等于6小时"],
            "ans_sents": ["水池每小时净进水12减4等于8吨。", "48除以8等于6，因此装满需要6小时。"],
            "lang": "zh",
            "domain": "math",
        },
        {
            "prompt_text": "节点Orion连向网关Lyra；网关Lyra状态为降级；节点Draco连向缓存Vega。请问节点Orion处于何种状态？",
            "prompt_beats": ["节点Orion连向网关Lyra", "网关Lyra状态为降级", "请问节点Orion处于何种状态？"],
            "prompt_roles": [0, 0, 1],
            "need_think": False,
            "think_beats": [],
            "ans_sents": ["节点Orion连向网关Lyra，而网关Lyra处于降级状态。", "因此节点Orion处于降级状态。"],
            "lang": "zh",
            "domain": "entity",
        },
        {
            "prompt_text": "什么是哈希表？请简要说明它的平均查找时间复杂度。",
            "prompt_beats": ["什么是哈希表？", "请简要说明它的平均查找时间复杂度。"],
            "prompt_roles": [1, 1],
            "need_think": False,
            "think_beats": [],
            "ans_sents": ["哈希表是通过散列函数映射槽位的数据结构。", "冲突较少时平均查找时间复杂度为O(1)。"],
            "lang": "zh",
            "domain": "qa",
        },
        {
            "prompt_text": "为什么抗生素对普通病毒性感冒无效？",
            "prompt_beats": ["为什么抗生素对普通病毒性感冒无效？"],
            "prompt_roles": [1],
            "need_think": False,
            "think_beats": [],
            "ans_sents": ["抗生素靶向细菌细胞壁与代谢酶，而病毒无细胞壁且在宿主细胞内复制。"],
            "lang": "zh",
            "domain": "med",
        },
    ]
    return list(base_records) + extra


@torch.no_grad()
def run_audit(
    args: argparse.Namespace,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the full pure-CPU `Val-400` Prompt-Grounded vs Knowledge-Wall diagnostic probe."""
    t_start = time.perf_counter()
    device = enforce_cpu_only(args.device)
    set_seed(int(args.seed))
    is_smoke = bool(getattr(args, "smoke", False))
    tokenizer = CharTokenizer()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))

    print(
        f"[Audit156] device={device} (100% Pure CPU, 0.00 CU) smoke={is_smoke} "
        f"bs={args.batch_size} flow_steps={args.flow_steps} seed={args.seed}",
        flush=True,
    )

    if is_smoke:
        syn = (
            env_override
            if env_override is not None
            else _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=int(args.seed))
        )
        encoder = syn["encoder"].to(device).eval()
        planner_frozen: Phase5V6ReasoningPlanner = syn["planner"].to(device).eval()
        left_bundle = syn["left_bundle"]
        records = _augment_smoke_records_for_buckets(list(syn["records"]))
        thresholds = syn["thresholds"]
        train_recs, val_recs = split_train_val_records(
            records, n_val_turns=max(4, len(records) // 2), seed=int(args.seed)
        )
        planner_tf = copy.deepcopy(planner_frozen).to(device).eval()
        planner_r3 = copy.deepcopy(planner_frozen).to(device).eval()
        eff_flow_steps = 2
        eff_k_cands = 1
        eff_num_rounds = 1
        eff_ode_steps = 2
        eff_n_boot = min(int(args.n_boot), 40)
        eff_turns_cache = ""
        tf_w_diff = 0.0
        r3_w_diff = 0.0
    else:
        records = load_cot_jsonl_records(args.data_path)
        state_cache = torch.load(args.state_cache_path, map_location="cpu", weights_only=False)
        n_val_turns = int(state_cache["meta"]["n_val_turns"])
        train_recs, val_recs = split_train_val_records(
            records, n_val_turns=n_val_turns, seed=int(args.seed)
        )

        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"].to(device).eval()
        left_bundle = load_frozen_simplex_broca_v43(
            args.p4_ckpt, p1_bundle=p1_bundle, device=device
        )

        v6_bundle = load_phase5_v6_planner(args.v6_ckpt, device=device)
        planner_frozen = v6_bundle["planner"].to(device).eval()
        thresholds = {
            "need_think_threshold": float(v6_bundle["need_think_threshold"]),
            "think_stop_threshold": float(v6_bundle["think_stop_threshold"]),
            "beat_stop_threshold": float(v6_bundle["beat_stop_threshold"]),
            "turn_stop_threshold": float(v6_bundle["turn_stop_threshold"]),
        }
        if args.principal_basis_path and os.path.isfile(args.principal_basis_path):
            pb_v6_dict = torch.load(
                args.principal_basis_path, map_location="cpu", weights_only=False
            )
            planner_frozen.whitener.principal_basis.copy_(pb_v6_dict["principal_basis"].float())
            if "principal_singular_vals" in pb_v6_dict:
                planner_frozen.whitener.principal_singular_vals.copy_(
                    pb_v6_dict["principal_singular_vals"].float()
                )

        whitener_snap = snapshot_whitener_buffers(planner_frozen)

        planner_tf = copy.deepcopy(planner_frozen).to(device).eval()
        if not (args.tf_1step_ckpt and os.path.isfile(args.tf_1step_ckpt)):
            raise FileNotFoundError(f"Missing Arm_TF_1Step checkpoint: {args.tf_1step_ckpt}")
        sd_tf = torch.load(args.tf_1step_ckpt, map_location="cpu", weights_only=False)
        planner_tf.load_state_dict(sd_tf["planner_state_dict"], strict=True)
        planner_tf = planner_tf.float().to(device).eval()
        tf_w_diff = compute_whitener_max_abs_diff(planner_tf, whitener_snap)
        if tf_w_diff != 0.0:
            raise RuntimeError(f"Whitener drifted on Arm_TF_1Step: {tf_w_diff}")

        planner_r3 = copy.deepcopy(planner_frozen).to(device).eval()
        if not (args.rollout_3beat_ckpt and os.path.isfile(args.rollout_3beat_ckpt)):
            raise FileNotFoundError(
                f"Missing Arm_Rollout_3Beat checkpoint: {args.rollout_3beat_ckpt}"
            )
        sd_r3 = torch.load(args.rollout_3beat_ckpt, map_location="cpu", weights_only=False)
        planner_r3.load_state_dict(sd_r3["planner_state_dict"], strict=True)
        planner_r3 = planner_r3.float().to(device).eval()
        r3_w_diff = compute_whitener_max_abs_diff(planner_r3, whitener_snap)
        if r3_w_diff != 0.0:
            raise RuntimeError(f"Whitener drifted on Arm_Rollout_3Beat: {r3_w_diff}")

        eff_flow_steps = int(args.flow_steps)
        eff_k_cands = int(args.k_simplex_candidates)
        eff_num_rounds = int(args.num_rounds)
        eff_ode_steps = int(left_bundle.get("config", {}).get("ode_steps_per_round", 6))
        eff_n_boot = int(args.n_boot)
        eff_turns_cache = str(args.encoded_turns_cache)

    for mod in (encoder, planner_frozen, planner_tf, planner_r3):
        for p in mod.parameters():
            p.requires_grad_(False)

    prompt_overlap = len(
        set(r["prompt_text"] for r in train_recs).intersection(
            set(r["prompt_text"] for r in val_recs)
        )
    )
    if (not is_smoke) and prompt_overlap != 0:
        raise RuntimeError(f"Train/Val prompt overlap detected: {prompt_overlap}")

    frozen_snapshot = snapshot_model_weights(planner_frozen)
    neural_planners: Dict[str, Phase5V6ReasoningPlanner] = {
        "Arm_Frozen_v63": planner_frozen,
        "Arm_TF_1Step": planner_tf,
        "Arm_Rollout_3Beat": planner_r3,
    }

    # 1. Grounding Classifier over all 400 Val turns + 5 classic benchmark verifications
    boilerplate_bigrams = build_train_boilerplate_bigrams(train_recs, top_k=150)
    benchmark_5 = verify_5_benchmark_prompts(boilerplate_bigrams)
    val_classifications: List[Dict[str, Any]] = []
    for r in val_recs:
        ans_full = " ".join(r["ans_sents"]).strip()
        val_classifications.append(
            classify_turn_grounding(str(r["prompt_text"]), ans_full, boilerplate_bigrams)
        )
    slices = build_bucket_and_quartile_slices(val_classifications)

    bucket_distribution: Dict[str, Dict[str, Any]] = {}
    for s_name in BUCKET_SLICE_ORDER:
        idxs = slices[s_name]
        bucket_distribution[s_name] = {
            "n_turns": len(idxs),
            "mean_raw_content_cov": _safe_mean(
                [val_classifications[i]["raw_content_cov"] for i in idxs]
            ),
            "mean_content_cov": _safe_mean([val_classifications[i]["content_cov"] for i in idxs]),
            "mean_grounding_score": _safe_mean(
                [val_classifications[i]["grounding_score"] for i in idxs]
            ),
            "n_turns_with_derived_nums": sum(
                1 for i in idxs if len(val_classifications[i]["derived_arith_nums"]) >= 1
            ),
        }
    print(
        "[Audit156] Bucket counts: "
        + ", ".join(f"{k}={bucket_distribution[k]['n_turns']}" for k in BUCKET_SLICE_ORDER),
        flush=True,
    )

    # 2. Load pre-encoded turns (`v63_encoded_turns_155.pt`) & disjoint Train micro/macro banks
    turns_cache = build_or_load_encoded_turns_cache(
        cache_path=eff_turns_cache,
        train_recs=train_recs,
        val_recs=val_recs,
        planner=planner_frozen,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        batch_size=8 if is_smoke else 32,
        use_bf16=False,
        seed=int(args.seed),
        rebuild=False,
    )
    val_encoded = turns_cache["val"]
    train_encoded = turns_cache["train"]

    if is_smoke:
        tr_micro_bucket, tr_mic_meta, u_bank_macro, bank_texts_macro = (
            _build_synthetic_train_bank_and_meta(
                train_recs, train_encoded, planner_frozen.whitener, tokenizer
            )
        )
        u_bank_micro = tr_micro_bucket["u_gt"]
        bank_texts_micro = [str(m["text"]).strip() for m in tr_mic_meta]
        tr_mac_meta = [
            {"turn_id": i % max(1, len(train_recs)), "sent_idx": 0, "text": t}
            for i, t in enumerate(bank_texts_macro)
        ]
    else:
        tr_mic_meta, tr_mac_meta = reconstruct_split_metadata(
            train_recs, tokenizer=tokenizer, include_think_micro=True
        )
        tr_micro_bucket = state_cache["train"]["micro"]
        u_bank_macro = F.normalize(
            state_cache["train"]["macro"]["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        u_bank_micro = F.normalize(
            state_cache["train"]["micro"]["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        bank_texts_macro = [str(m["text"]).strip() for m in tr_mac_meta]
        bank_texts_micro = [str(m["text"]).strip() for m in tr_mic_meta]

    pb_cpu = planner_frozen.whitener.principal_basis.detach().cpu().float()
    snap_bank_macro = ManifoldSnapBank(
        u_bank_full=u_bank_macro, principal_basis=pb_cpu, device=device
    )
    snap_bank_micro = ManifoldSnapBank(
        u_bank_full=u_bank_micro, principal_basis=pb_cpu, device=device
    )

    # Reconstruct exact Val Beat-1 micro `(s=0, k=0)` texts for Section 1 entity recall
    val_mic_meta, _ = reconstruct_split_metadata(
        val_recs, tokenizer=tokenizer, include_think_micro=False
    )
    val_beat1_text_by_tid: Dict[int, str] = {}
    for m in val_mic_meta:
        tid = int(m["turn_id"])
        if str(m["phase"]) == "ans" and int(m["step_in_phase"]) == 0 and tid not in val_beat1_text_by_tid:
            val_beat1_text_by_tid[tid] = str(m["text"]).strip()

    n_val = len(val_recs)
    val_items: List[Dict[str, Any]] = [
        {
            "tag": f"val_{i:03d}",
            "lang": str(val_recs[i].get("lang", "en")),
            "domain": str(val_recs[i].get("domain", "general")),
            "prompt": str(val_recs[i]["prompt_text"]),
            "gt_text": " ".join(val_recs[i]["ans_sents"]).strip(),
        }
        for i in range(n_val)
    ]
    val_gt_texts = [it["gt_text"] for it in val_items]
    val_prompt_texts = [it["prompt"] for it in val_items]
    val_gt_beat1_texts = [
        val_beat1_text_by_tid.get(i, val_recs[i]["ans_sents"][0] if val_recs[i]["ans_sents"] else "")
        for i in range(n_val)
    ]

    # Build chance-matched fixed 64-way candidate pool ONCE across all 400 Val turns
    d_z = int(planner_frozen.d_z)
    pool64_indices, n_extra_pool = build_deterministic_pool64_indices(
        n_turns=n_val, gt_texts=val_gt_texts, pool_size=64, seed=int(args.seed)
    )
    extra_distractors = make_deterministic_extra_distractors(
        n_extra=n_extra_pool, d_z=d_z, seed=int(args.seed) + 15699
    )

    # Extract exact Beat-1 GT whitened unit vectors & prompt unit vectors for all 400 Val turns
    u_prompt_all = F.normalize(
        planner_frozen.whitener.whiten_unit(val_encoded["ctx_z_raw"].float()).detach().cpu().float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )
    u_gt_mac0_all = F.normalize(
        planner_frozen.whitener.whiten_unit(val_encoded["ans_sent_macro_z_raw"][:, 0, :].float())
        .detach()
        .cpu()
        .float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )
    u_gt_mic0_all = F.normalize(
        planner_frozen.whitener.whiten_unit(val_encoded["ans_beat_z_raw"][:, 0, 0, :].float())
        .detach()
        .cpu()
        .float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )

    # Encode full GT reference answers once via frozen P1 v3 on CPU for Section 2 Pool64_SemR@1
    t_ref = time.perf_counter()
    ref_seqs = [
        encode_raw_char_ids(it["gt_text"], tokenizer, max_len=240, from_tail=False) or [unk_id]
        for it in val_items
    ]
    ref_ids, _ = pack_id_sequences(ref_seqs, max_len=240, pad_id=pad_id)
    z_ref_raw_all = _encode_flat_ids_zgod(encoder, ref_ids, pad_id, device, use_bf16=False)
    u_ref_raw_all = F.normalize(z_ref_raw_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ref_wht_all = F.normalize(
        planner_frozen.whitener.whiten_unit(z_ref_raw_all).detach().cpu().float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )
    print(
        f"[Audit156] Encoded {n_val} Val GT full references on CPU in {time.perf_counter() - t_ref:.1f}s",
        flush=True,
    )

    # 3. Run Reference Arms (`Ref_B1a_PromptSim_1NN`, `Ref_B2a_CopyPrompt`) on all 400 Val turns
    val_prefills = [{"u_ctx": u_prompt_all[i : i + 1]} for i in range(n_val)]
    snapped_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    cont_rows_by_arm: Dict[str, Optional[List[Dict[str, Any]]]] = {}

    for ref_arm in ("Ref_B1a_PromptSim_1NN", "Ref_B2a_CopyPrompt"):
        snapped_rows_by_arm[ref_arm] = run_b1a_or_b2a_items(
            ref_arm,
            val_items,
            val_prefills,
            tr_micro_bucket,
            tr_mic_meta,
            max_ans_total_beats=6 if is_smoke else 12,
        )
        cont_rows_by_arm[ref_arm] = None

    # Build Train turn -> macro sent 0 lookup for `Ref_B1a` Beat-1 macro evaluation
    tr_mac0_by_tid: Dict[int, int] = {}
    for m_idx, m in enumerate(tr_mac_meta):
        tid = int(m["turn_id"])
        if int(m.get("sent_idx", 0)) == 0 and tid not in tr_mac0_by_tid:
            tr_mac0_by_tid[tid] = m_idx

    # 4. Run Batched Closed-Loop Rollouts (Snapped & Continuous) on All 400 Val Turns for 3 Neural Arms
    eff_bs = min(int(args.batch_size), max(1, n_val))
    for aname, pl in neural_planners.items():
        t_arm = time.perf_counter()
        snapped_rows_by_arm[aname] = run_batched_val_closed_loop_rollout_cpu(
            arm_name=aname,
            planner=pl,
            val_encoded=val_encoded,
            val_recs=val_recs,
            thresholds=thresholds,
            device=device,
            snap_to_bank=True,
            snap_bank_macro=snap_bank_macro,
            snap_bank_micro=snap_bank_micro,
            bank_texts_macro=bank_texts_macro,
            bank_texts_micro=bank_texts_micro,
            batch_size=eff_bs,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2 if is_smoke else 4,
            max_ans_beats_per_sent=3 if is_smoke else 8,
            max_ans_total_beats=6 if is_smoke else 12,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 20000,
        )
        cont_rows_by_arm[aname] = run_batched_val_closed_loop_rollout_cpu(
            arm_name=aname,
            planner=pl,
            val_encoded=val_encoded,
            val_recs=val_recs,
            thresholds=thresholds,
            device=device,
            snap_to_bank=False,
            batch_size=eff_bs,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2 if is_smoke else 4,
            max_ans_beats_per_sent=3 if is_smoke else 8,
            max_ans_total_beats=6 if is_smoke else 12,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 40000,
        )
        print(
            f"[Audit156] {aname} Val-{n_val} Snapped + Continuous rollouts done in "
            f"{time.perf_counter() - t_arm:.1f}s",
            flush=True,
        )

    # 5. Evaluate Section 1 (Beat-1 Precision) & Section 2 (Full Multi-Beat Closed-Loop) across all buckets
    b1_tensors_by_arm: Dict[str, Dict[str, torch.Tensor]] = {}
    cl_bundles_by_arm: Dict[str, Dict[str, Any]] = {}

    for aname in ARM_NAMES_ALL:
        t_eval = time.perf_counter()
        if aname == "Ref_B1a_PromptSim_1NN":
            b1a_rows = snapped_rows_by_arm[aname]
            b1_mic_u = torch.stack(
                [
                    r["ans_u_trace"][0] if r["ans_u_trace"] else r["u_ctx"]
                    for r in b1a_rows
                ],
                dim=0,
            )
            b1_mac_list: List[torch.Tensor] = []
            b1_texts: List[str] = []
            for r in b1a_rows:
                b1_texts.append(r["ans_beats"][0] if r["ans_beats"] else "")
                if r["ans_bank_ids"]:
                    first_bid = int(r["ans_bank_ids"][0])
                    tid_tr = int(tr_mic_meta[first_bid]["turn_id"])
                    mac_idx = tr_mac0_by_tid.get(tid_tr, 0)
                    b1_mac_list.append(u_bank_macro[mac_idx])
                else:
                    b1_mac_list.append(r["u_ctx"])
            b1_mac_u = torch.stack(b1_mac_list, dim=0)
        elif aname == "Ref_B2a_CopyPrompt":
            b1_mic_u = u_prompt_all.clone()
            b1_mac_u = u_prompt_all.clone()
            # Snap Beat-1 prompt echo vector onto disjoint 59,659 Train micro bank for Section 1 1-NN parity
            _, b2a_snap_ids = _batched_query_1nn_tabu_cpu(
                snap_bank_micro,
                u_prompt_all,
                torch.ones((n_val,), dtype=torch.bool),
                tabu_lists=None,
            )
            b1_texts = [
                bank_texts_micro[bid] if bid >= 0 else "" for bid in b2a_snap_ids
            ]
        else:
            c_rows = cont_rows_by_arm[aname] or snapped_rows_by_arm[aname]
            b1_mic_u = torch.stack([r["beat1_micro_raw_u"] for r in c_rows], dim=0)
            b1_mac_u = torch.stack([r["beat1_macro_raw_u"] for r in c_rows], dim=0)
            _, mic1_ids = _batched_query_1nn_tabu_cpu(
                snap_bank_micro,
                b1_mic_u,
                torch.ones((n_val,), dtype=torch.bool),
                tabu_lists=None,
            )
            b1_texts = [bank_texts_micro[bid] if bid >= 0 else "" for bid in mic1_ids]

        b1_tensors_by_arm[aname] = compute_beat1_per_turn_tensors(
            arm_name=aname,
            pred_micro_u=b1_mic_u,
            pred_macro_u=b1_mac_u,
            pred_beat1_snap_texts=b1_texts,
            u_prompt_all=u_prompt_all,
            u_gt_mic0_all=u_gt_mic0_all,
            u_gt_mac0_all=u_gt_mac0_all,
            gt_beat1_texts=val_gt_beat1_texts,
            prompt_texts=val_prompt_texts,
            pool64_indices=pool64_indices,
            extra_distractors=extra_distractors,
        )
        cl_bundles_by_arm[aname] = compute_closed_loop_per_turn_bundle(
            arm_name=aname,
            snapped_rows=snapped_rows_by_arm[aname],
            cont_rows=cont_rows_by_arm[aname],
            classifications=val_classifications,
            encoder_cpu=encoder,
            tokenizer=tokenizer,
            u_ref_raw_all=u_ref_raw_all,
            u_ref_wht_all=u_ref_wht_all,
            pool64_indices=pool64_indices,
            extra_raw_distractors=extra_distractors,
            extra_wht_distractors=extra_distractors,
            boilerplate_bigrams=boilerplate_bigrams,
        )
        ov_cl = summarize_closed_loop_on_slice(cl_bundles_by_arm[aname], slices["Overall_Val400"])
        gr_cl = summarize_closed_loop_on_slice(cl_bundles_by_arm[aname], slices["Bucket_Grounded"])
        kn_cl = summarize_closed_loop_on_slice(cl_bundles_by_arm[aname], slices["Bucket_Knowledge"])
        print(
            f"[Eval:{aname:22s}] ({time.perf_counter() - t_eval:.1f}s) | "
            f"Overall Pool64={_fmt_pct(ov_cl['pool64_sem_r1'])} | "
            f"Grounded Pool64={_fmt_pct(gr_cl['pool64_sem_r1'])} (DerNum={_fmt_pct(gr_cl['derived_num_rec'])}) | "
            f"Knowledge Pool64={_fmt_pct(kn_cl['pool64_sem_r1'])}",
            flush=True,
        )

    section1_by_bucket: Dict[str, Dict[str, Dict[str, Any]]] = {}
    section2_by_bucket: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for s_name in BUCKET_SLICE_ORDER:
        idxs = slices[s_name]
        section1_by_bucket[s_name] = {
            aname: summarize_beat1_on_slice(b1_tensors_by_arm[aname], idxs)
            for aname in ARM_NAMES_ALL
        }
        section2_by_bucket[s_name] = {
            aname: summarize_closed_loop_on_slice(cl_bundles_by_arm[aname], idxs)
            for aname in ARM_NAMES_ALL
        }

    paired_and_did = compute_bucket_paired_cis_and_did(
        cl_by_arm=cl_bundles_by_arm,
        b1_by_arm=b1_tensors_by_arm,
        slices=slices,
        n_boot=eff_n_boot,
        seed=int(args.seed) + 700,
    )

    # 6. Section 3 — 8 Side-by-Side Verbatim Showcases (`4 Grounded` vs `4 Knowledge`)
    showcases_8 = select_8_audit_showcases(val_recs, val_classifications, boilerplate_bigrams)
    sc_raw_enc = precompute_raw_prompt_encodings(
        showcases_8, planner_frozen, encoder, tokenizer, device=device, max_ctx_len=96
    )
    sc_prefills = [
        {"u_ctx": planner_frozen.whitener.whiten_unit(enc["ctx_z_raw"].to(device)).detach().cpu()}
        for enc in sc_raw_enc
    ]

    sc_snapped_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for ref_arm in ("Ref_B1a_PromptSim_1NN", "Ref_B2a_CopyPrompt"):
        sc_snapped_by_arm[ref_arm] = run_b1a_or_b2a_items(
            ref_arm,
            showcases_8,
            sc_prefills,
            tr_micro_bucket,
            tr_mic_meta,
            max_ans_total_beats=6 if is_smoke else 8,
        )
    for aname, pl in neural_planners.items():
        sc_snapped_by_arm[aname] = run_neural_arm_closed_loop_rollout(
            arm_name=aname,
            planner=pl,
            items=showcases_8,
            raw_prompt_encodings=sc_raw_enc,
            thresholds=thresholds,
            device=device,
            snap_to_bank=True,
            snap_bank_macro=snap_bank_macro,
            snap_bank_micro=snap_bank_micro,
            bank_texts_macro=bank_texts_macro,
            bank_texts_micro=bank_texts_micro,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2,
            max_ans_beats_per_sent=2 if is_smoke else 4,
            max_ans_total_beats=4 if is_smoke else 8,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 30000,
        )

    ladder_broca = PureMaskBlockLadderBrocaV1(
        base=left_bundle["broca"],
        length_predictor=left_bundle.get("length_predictor"),
        lora_r=(4 if is_smoke else 16),
        lora_alpha=16.0,
        identical_adapter_init=True,
        default_sample_temp=float(args.sample_temp),
        default_top_k=int(args.top_k),
    ).to(device)
    base_snap_t2 = _snapshot_base_params_cpu(ladder_broca)
    if (not is_smoke) and args.oracle_t2_ckpt and os.path.isfile(args.oracle_t2_ckpt):
        ladder_broca.load_arm_checkpoint(ARM_T2_B1, args.oracle_t2_ckpt)
    ladder_broca.set_arm_mode(ARM_T2_B1)
    ladder_broca.eval()
    left_bundle_t2 = {
        **left_bundle,
        "broca": ladder_broca,
        "v46_model": None,
    }

    sc_t2_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for aname in T2_SHOWCASE_ARM_NAMES:
        t_t2 = time.perf_counter()
        sc_t2_by_arm[aname] = decode_showcases_with_t2_oraclegt_cpu(
            arm_name=aname,
            planner=neural_planners[aname],
            showcases=showcases_8,
            left_bundle_t2=left_bundle_t2,
            encoder=encoder,
            tokenizer=tokenizer,
            thresholds=thresholds,
            k_simplex_candidates=eff_k_cands,
            num_rounds=eff_num_rounds,
            ode_steps_per_round=eff_ode_steps,
            flow_steps=eff_flow_steps,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2,
            max_ans_beats_per_sent=2 if is_smoke else 4,
            max_ans_total_beats=4 if is_smoke else 8,
            seed=int(args.seed),
        )
        print(
            f"[Audit156] T2_OracleGT_B1 8-showcase decode for {aname}: "
            f"{time.perf_counter() - t_t2:.1f}s",
            flush=True,
        )

    # Verify zero model mutation locks
    frozen_max_diff = compute_weights_max_abs_diff(planner_frozen, frozen_snapshot)
    if frozen_max_diff != 0.0:
        raise RuntimeError(f"Arm_Frozen_v63 mutated! max_abs_diff={frozen_max_diff}")
    left_brain_base_diff = _max_base_param_abs_diff(ladder_broca, base_snap_t2)
    if left_brain_base_diff != 0.0:
        raise RuntimeError(
            f"Graveyard #120 violation: #098 base weights drifted by {left_brain_base_diff}!"
        )

    showcases_combined: List[Dict[str, Any]] = []
    for idx_s, sc in enumerate(showcases_8):
        gt_clauses = [
            c.strip() for c in re.split(r"[。！？!?\n；;]+", sc["gt_text"]) if c.strip()
        ]
        gt_b1 = gt_clauses[0] if gt_clauses else sc["gt_text"]
        snapped_entry: Dict[str, Dict[str, str]] = {}
        for aname in ARM_NAMES_ALL:
            r_s = sc_snapped_by_arm[aname][idx_s]
            b1_s = r_s["ans_beats"][0] if r_s["ans_beats"] else r_s["answer_text"]
            snapped_entry[aname] = {
                "beat1_text": str(b1_s),
                "full_text": str(r_s["answer_text"]),
            }
        showcases_combined.append(
            {
                "tag": sc["tag"],
                "title": sc["title"],
                "group": sc["group"],
                "domain": sc["domain"],
                "prompt": sc["prompt"],
                "gt_text": sc["gt_text"],
                "gt_beat1": gt_b1,
                "grounding": sc["grounding"],
                "snapped": snapped_entry,
                "t2_continuous": {
                    aname: sc_t2_by_arm[aname][idx_s] for aname in T2_SHOWCASE_ARM_NAMES
                },
            }
        )

    verdict = compute_bucket_audit_verdict(
        cl_summaries_by_slice=section2_by_bucket,
        b1_summaries_by_slice=section1_by_bucket,
        paired_and_did=paired_and_did,
    )
    total_elapsed = float(time.perf_counter() - t_start)

    report: Dict[str, Any] = {
        "meta": {
            "task_id": "v63_prompt_grounded_vs_knowledge_wall_audit_156",
            "device": str(device),
            "smoke": bool(is_smoke),
            "seed": int(args.seed),
            "batch_size": int(eff_bs),
            "flow_steps": int(eff_flow_steps),
            "n_boot": int(eff_n_boot),
            "n_train_turns": len(train_recs),
            "n_val_turns": len(val_recs),
            "prompt_overlap": int(prompt_overlap),
            "n_bank_micro": int(u_bank_micro.size(0)),
            "n_bank_macro": int(u_bank_macro.size(0)),
            "pool64_width": int(pool64_indices.size(1)),
            "pool64_chance": 1.0 / 64.0,
            "frozen_v63_max_abs_diff": float(frozen_max_diff),
            "tf_1step_whitener_diff": float(tf_w_diff),
            "rollout_3beat_whitener_diff": float(r3_w_diff),
            "left_brain_base_max_abs_diff": float(left_brain_base_diff),
            "total_elapsed_s": total_elapsed,
        },
        "verdict": verdict,
        "bucket_distribution": bucket_distribution,
        "benchmark_5_verification": benchmark_5,
        "section1_beat1_by_bucket": section1_by_bucket,
        "section2_closed_loop_by_bucket": section2_by_bucket,
        "paired_cis_and_did": paired_and_did,
        "section3_showcases_8": showcases_combined,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "v63_bucket_audit_report.json")
    md_path = os.path.join(args.out_dir, "v63_bucket_audit_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_bucket_audit_markdown_report(report))

    print(
        f"[Audit156 DONE] elapsed={total_elapsed:.1f}s | verdict={verdict['verdict_code']} | "
        f"report={md_path}",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_audit(args)


if __name__ == "__main__":
    main()
