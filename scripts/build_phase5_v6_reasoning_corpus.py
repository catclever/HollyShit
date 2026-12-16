#!/usr/bin/env python3
"""
scripts/build_phase5_v6_reasoning_corpus.py
===========================================
Phase 5 v6 Bilingual (ZH/EN) Open-Source Reasoning CoT Corpus Pipeline.

Builds `data/reasoning_cot_v6.jsonl` (shared with `#111` production trainer)
matching the strict Phase 5 v6 Reasoning schema:
  {
    "prompt_text": "...",
    "prompt_beats": ["...", "..."],
    "prompt_roles": [0, 1],
    "need_think": true,
    "think_beats": ["...", "..."],
    "ans_sents": ["..."],
    "lang": "zh",
    "domain": "math",
    "source": "dataset_name"
  }

Key guarantees:
  1. Zero `evals.` imports — imports `split_into_micro_chunks_by_tokens` from
     `model.phase4_v43_utf8_utils` and `CharTokenizer` from
     `training.core.char_tokenizer`.
  2. Strict beat-token compliance: every beat in `think_beats` has `<= 12`
     tokens under `CharTokenizer` (`2 <= len(think_beats) <= 10`) with smart
     compression that preserves initial setup, key deductions, and the final
     conclusion step without truncation.
  3. Universal CoT extraction across `<think>...</think>` / `<|begin_of_thought|>`
     tags, explicit `(reasoning_content / cot / chain_of_thought, content / answer)`
     fields, and GSM8K `####` / NuminaMath `\boxed{...}` single-solution formats.
  4. Unauthenticated multi-source HuggingFace streaming with automatic skip/fallback
     on network/gated/missing-dataset errors, mirror support (`--hf_endpoint`),
     optional local JSONL/JSON/Parquet inputs (`--local_inputs`), Val-1000 overlap
     exclusion (`--exclude_val_jsonl`), normalized SHA-1 prompt dedup, per-source
     caps, and strict ZH/EN quota balancing (`--zh_ratio`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase4_v43_utf8_utils import split_into_micro_chunks_by_tokens
from training.core.char_tokenizer import CharTokenizer


# =========================================================================
# Source Catalog & Constants
# =========================================================================

VALID_DOMAINS: Tuple[str, ...] = ("math", "logic", "qa", "code")


@dataclass(frozen=True)
class SourceSpec:
    """Metadata describing a public unauthenticated HuggingFace CoT source."""

    name: str
    hf_id: str
    hf_config: Optional[str] = None
    split: str = "train"
    expected_lang: str = "zh"  # "zh", "en", or "bilingual"
    default_domain: str = "mixed"  # "math", "logic", "qa", "code", "mixed"
    filter_reasoning: bool = False


DEFAULT_HF_SOURCES: Tuple[SourceSpec, ...] = (
    # --- Chinese (zh) Reasoning / CoT Sources ---
    SourceSpec(
        name="Chinese-DeepSeek-R1-Distill-110k",
        hf_id="Congliu/Chinese-DeepSeek-R1-Distill-data-110k",
        hf_config=None,
        split="train",
        expected_lang="zh",
        default_domain="mixed",
    ),
    SourceSpec(
        name="GSM8K_zh",
        hf_id="meta-math/GSM8K_zh",
        hf_config=None,
        split="train",
        expected_lang="zh",
        default_domain="math",
    ),
    SourceSpec(
        name="Chinese-Reasoning-Distill-Data",
        hf_id="Mxode/Chinese-Reasoning-Distill-Data",
        hf_config=None,
        split="train",
        expected_lang="zh",
        default_domain="mixed",
    ),
    SourceSpec(
        name="medical-o1-reasoning-SFT-zh",
        hf_id="FreedomIntelligence/medical-o1-reasoning-SFT",
        hf_config="zh",
        split="train",
        expected_lang="zh",
        default_domain="qa",
    ),
    SourceSpec(
        name="ruozhiba_gpt4",
        hf_id="hfl/ruozhiba_gpt4",
        hf_config=None,
        split="train",
        expected_lang="zh",
        default_domain="logic",
        filter_reasoning=True,
    ),
    SourceSpec(
        name="Belle-0.5M-CN-reasoning",
        hf_id="BelleGroup/train_0.5M_CN",
        hf_config=None,
        split="train",
        expected_lang="zh",
        default_domain="mixed",
        filter_reasoning=True,
    ),
    SourceSpec(
        name="Infinity-Instruct-reasoning",
        hf_id="BAAI/Infinity-Instruct",
        hf_config="0625",
        split="train",
        expected_lang="bilingual",
        default_domain="mixed",
        filter_reasoning=True,
    ),
    # --- English (en) Reasoning / CoT Sources ---
    SourceSpec(
        name="NuminaMath-CoT",
        hf_id="AI-MO/NuminaMath-CoT",
        hf_config=None,
        split="train",
        expected_lang="en",
        default_domain="math",
    ),
    SourceSpec(
        name="gsm8k-main",
        hf_id="openai/gsm8k",
        hf_config="main",
        split="train",
        expected_lang="en",
        default_domain="math",
    ),
    SourceSpec(
        name="OpenThoughts-114k",
        hf_id="open-thoughts/OpenThoughts-114k",
        hf_config="default",
        split="train",
        expected_lang="en",
        default_domain="mixed",
    ),
    SourceSpec(
        name="Bespoke-Stratos-17k",
        hf_id="bespokelabs/Bespoke-Stratos-17k",
        hf_config=None,
        split="train",
        expected_lang="en",
        default_domain="mixed",
    ),
    SourceSpec(
        name="medical-o1-reasoning-SFT-en",
        hf_id="FreedomIntelligence/medical-o1-reasoning-SFT",
        hf_config="en",
        split="train",
        expected_lang="en",
        default_domain="qa",
    ),
)


# =========================================================================
# Regex & Normalization Helpers
# =========================================================================

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_NON_WS_RE = re.compile(r"\S")
_NORM_STRIP_RE = re.compile(r"[\s\u3000,，.。!！?？;；:：、\"'“”‘’()（）\[\]【】<>《》\-—_/\\|@#$%^&*+=~`]+")

_THINK_TAG_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"<think>\s*(.*?)\s*</think>(.*)",
        flags=re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<thought>\s*(.*?)\s*</thought>(.*)",
        flags=re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<reasoning>\s*(.*?)\s*</reasoning>(.*)",
        flags=re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<\|begin_of_thought\|>\s*(.*?)\s*<\|end_of_thought\|>(.*)",
        flags=re.DOTALL | re.IGNORECASE,
    ),
)
_SOLUTION_TAG_RE = re.compile(
    r"<\|begin_of_solution\|>\s*(.*?)\s*(?:<\|end_of_solution\|>|$)",
    flags=re.DOTALL | re.IGNORECASE,
)
_RESIDUAL_TAG_RE = re.compile(
    r"</?(?:think|thought|reasoning|answer|solution)>|<\|(?:begin|end)_of_(?:thought|solution)\|>",
    flags=re.IGNORECASE,
)
_GSM8K_CALC_RE = re.compile(r"<<[^<>]{1,80}>>")
_GSM8K_HASH_RE = re.compile(r"\n?\s*####\s*(.+?)\s*$", flags=re.DOTALL)

_ANSWER_PREFIX_RE = re.compile(
    r"^\s*(?:final\s+answer|the\s+final\s+answer\s+is|the\s+answer\s+is|answer|solution|"
    r"最终答案是?|最终结果是?|答案是?|答案为|答|结论是?|综上所述[，,]?\s*答案是?)\s*[:：]?\s*",
    flags=re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+[.)、])\s+")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?(.*?)```", flags=re.DOTALL)

_QUERY_START_RE = re.compile(
    r"^(?:请问|请计算|请算出|请证明|请判断|请分析|请推导|请解释|请写出|请说明|请回答|"
    r"求|计算|算出|证明|判断|问|试求|那么|则|因此请问|"
    r"what\b|which\b|who\b|where\b|when\b|why\b|how\b|find\b|calculate\b|compute\b|"
    r"determine\b|prove\b|show\b|solve\b|write\b|explain\b|evaluate\b|simplify\b|if\b.*\?)",
    flags=re.IGNORECASE,
)

_CONCLUSION_SPLIT_RE = re.compile(
    r"(?:^|[。！？.!?\n]\s*)("
    r"(?:因此|所以|故|综上|综上所述|由此可得|最终)[，,：:\s]*(?:答案|结果|解)?(?:是|为|等于|应该是?)[^。！？\n]{1,160}[。！？]?|"
    r"(?:答案|最终答案)(?:是|为|：|:)[^。！？\n]{1,160}[。！？]?|"
    r"(?:therefore|thus|hence|so|in conclusion)[,:\s]+(?:the\s+)?(?:final\s+)?answer\s+is\s+[^.!?\n]{1,160}[.!?]?|"
    r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*[^.!?\n]{1,160}[.!?]?"
    r")\s*$",
    flags=re.IGNORECASE,
)

_MOJIBAKE_RE = re.compile(
    r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]|"
    r"(?:Ã[\x80-\xbf]|â€[\x98-\x9f]|æ[\x80-\xbf]{2}|ç[\x80-\xbf]{2})"
)
_HEAVY_LATEX_GARBLE_RE = re.compile(
    r"\\begin\{(?:tikzpicture|asy|tabular|array|pmatrix|bmatrix|align\*?)\}|"
    r"\\includegraphics|\\definecolor|\\draw\b|\\node\b"
)

_REASONING_SIGNAL_RE = re.compile(
    r"(?:第一步|第二步|首先|其次|然后|接着|因为|所以|因此|由此可知|推导|步骤|思路|分析如下|解[:：]|"
    r"step\s*1|step\s*2|first[, ]|second[, ]|therefore|thus|hence|because|since|let\s+[a-z]\s*=|"
    r"\n\s*1[\.、)]\s*.+\n\s*2[\.、)])",
    flags=re.IGNORECASE | re.DOTALL,
)

_MATH_SIGNAL_RE = re.compile(
    r"(?:\d+\s*[+\-*/×÷=<>≤≥]\s*\d+|\\frac|\\sqrt|方程|概率|几何|周长|面积|体积|质数|余数|多项式|微积分|积分|导数|矩阵|数列|"
    r"equation|integral|derivative|triangle|circle|polygon|prime|integer|modulo|probability|polynomial|algebra|sqrt)",
    flags=re.IGNORECASE,
)
_CODE_SIGNAL_RE = re.compile(
    r"(?:\bdef\s+\w+\s*\(|\bclass\s+\w+|\breturn\b|\bimport\s+\w+|\bSELECT\s+.+\bFROM\b|"
    r"\bfor\s+\w+\s+in\b|\bwhile\s*\(|\bfunction\s+\w+|时间复杂度|空间复杂度|二叉树|动态规划|递归|排序算法|代码实现|python|javascript|sql|c\+\+|java\b|"
    r"time complexity|space complexity|binary tree|dynamic programming|algorithm|regex|leetcode)",
    flags=re.IGNORECASE,
)
_LOGIC_SIGNAL_RE = re.compile(
    r"(?:三段论|真话|假话|推理|逻辑|必然|充分条件|必要条件|矛盾|悖论|如果.*那么|所有.*都是|排列组合|脑筋急转弯|"
    r"syllogism|paradox|deduce|deduction|logical|contradiction|if and only if|necessary|sufficient|knight|knave|puzzle|riddle)",
    flags=re.IGNORECASE,
)

_META_CHATTER_RE = re.compile(
    r"^(?:嗯+|呃+|好的|好吧|让我(?:来)?(?:仔细)?(?:看|想|分析|思考)一下|首先让我|等等|不对|让我再检查一下|"
    r"okay|ok|hmm+|uh+|let(?:'s| me) (?:see|think|check|read|analyze|double[- ]check)|wait(?: a second)?)[，,。.!！\s]*$",
    flags=re.IGNORECASE,
)

_STEP_MATH_OP_RE = re.compile(r"(?:[=≈≠≤≥<>→⇒]|->|=>|\d+\s*[+\-*/×÷]\s*\d+|\b\d+(?:\.\d+)?%?)")
_STEP_LOGIC_KW_RE = re.compile(
    r"(?:因为|所以|因此|故|则|推出|可得|代入|设|解得|综上|证明|说明|表示|对应|等于|即|"
    r"\btherefore\b|\bthus\b|\bhence\b|\bso\b|\bsince\b|\bbecause\b|\bimplies\b|"
    r"\byields\b|\bgives\b|\bequals\b|\bsubstitut|\breturn\b|\bcomplexity\b)",
    flags=re.IGNORECASE,
)


def clean_text(text: Optional[str]) -> str:
    """Basic whitespace and residual tag cleanup."""
    if not text or not isinstance(text, str):
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = _RESIDUAL_TAG_RE.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_last_boxed(text: str) -> Optional[Tuple[str, int, int]]:
    """Extract the content of the last brace-balanced `\\boxed{...}` or `\\fbox{...}`."""
    if not text:
        return None
    best: Optional[Tuple[str, int, int]] = None
    for marker in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(marker)
        if idx < 0:
            continue
        if best is not None and idx < best[1]:
            continue
        start_brace = idx + len(marker) - 1
        depth = 0
        end_pos = -1
        for i in range(start_brace, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = i
                    break
        if end_pos > start_brace:
            inner = text[start_brace + 1 : end_pos].strip()
            best = (inner, idx, end_pos + 1)
    return best


def _unwrap_all_boxed(text: str) -> str:
    """Replace all brace-balanced `\\boxed{...}` / `\\fbox{...}` with their inner content."""
    s = text
    for _ in range(16):
        found = extract_last_boxed(s)
        if found is None:
            break
        inner, st, ed = found
        s = s[:st] + inner + s[ed:]
    return s


def _replace_simple_latex_frac(text: str) -> str:
    """Convert `\\frac{a}{b}` (and `\\dfrac`, `\\tfrac`) into readable `a/b`."""
    s = text
    pattern = re.compile(r"\\(?:d|t)?frac\{([^{}]{1,40})\}\{([^{}]{1,40})\}")
    for _ in range(6):
        new_s = pattern.sub(r"(\1)/(\2)", s)
        # Simplify trivial `(num)/(den)` when both are single numbers/vars
        new_s = re.sub(r"\(([A-Za-z0-9]+)\)/\(([A-Za-z0-9]+)\)", r"\1/\2", new_s)
        if new_s == s:
            break
        s = new_s
    return s


def clean_math_and_markdown(text: str) -> str:
    """Strip markdown bloat, GSM8K `<<...>>` annotations, and common LaTeX wrappers."""
    s = clean_text(text)
    if not s:
        return ""
    s = _GSM8K_CALC_RE.sub("", s)
    s = _unwrap_all_boxed(s)
    # Unwrap fenced code blocks while preserving inner code lines
    s = _CODE_FENCE_RE.sub(lambda m: m.group(1).strip(), s)
    # Strip markdown headings, bold/italic markers, inline code backticks
    s = _MD_HEADING_RE.sub("", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"__(.+?)__", r"\1", s)
    s = s.replace("`", "")
    # Common readable LaTeX normalizations
    s = _replace_simple_latex_frac(s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|operatorname)\{([^{}]{1,60})\}", r"\1", s)
    s = re.sub(r"\\sqrt\{([^{}]{1,40})\}", r"sqrt(\1)", s)
    s = s.replace("\\times", "×").replace("\\cdot", "*").replace("\\div", "/")
    s = s.replace("\\leq", "<=").replace("\\le", "<=").replace("\\geq", ">=").replace("\\ge", ">=")
    s = s.replace("\\neq", "!=").replace("\\ne", "!=").replace("\\approx", "≈")
    s = s.replace("\\pm", "±").replace("\\pi", "pi").replace("\\infty", "inf")
    s = s.replace("\\rightarrow", "->").replace("\\Rightarrow", "=>").replace("\\to", "->")
    s = re.sub(r"\\(?:left|right|quad|qquad|,|;|!)\b", " ", s)
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = s.replace("$$", "").replace("$", "")
    s = s.replace("\\%", "%")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def compute_cjk_ratio(text: str) -> float:
    """Compute Chinese (CJK Unified Ideographs) ratio over non-whitespace characters."""
    if not text:
        return 0.0
    non_ws = len(_NON_WS_RE.findall(text))
    if non_ws == 0:
        return 0.0
    cjk = len(_CJK_RE.findall(text))
    return float(cjk) / float(non_ws)


def detect_lang(text: str, zh_threshold: float = 0.15) -> str:
    """Return `'zh'` if Chinese char ratio >= `zh_threshold` (default 0.15), else `'en'`."""
    return "zh" if compute_cjk_ratio(text) >= zh_threshold else "en"


def normalize_for_hash(text: str) -> str:
    """Normalize prompt text (NFKC, lowercased, punctuation/whitespace stripped) for dedup/Val exclusion."""
    if not text or not isinstance(text, str):
        return ""
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = _NORM_STRIP_RE.sub("", norm)
    return norm


def prompt_fingerprint(prompt_text: str) -> str:
    """Normalized SHA-1 hex digest for prompt deduplication and Val-1000 exclusion."""
    norm = normalize_for_hash(prompt_text)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def is_raw_mojibake_or_heavy_garble(text: str) -> bool:
    """Fast raw-text check for mojibake, control chars, or unparseable LaTeX figure/table blocks."""
    if not text or not isinstance(text, str):
        return True
    if _MOJIBAKE_RE.search(text):
        return True
    if _HEAVY_LATEX_GARBLE_RE.search(text):
        return True
    if re.search(r"(.)\1{9,}", text):
        return True
    return False


def is_noisy_or_mojibake(text: str) -> bool:
    """Detect mojibake, control characters, heavy LaTeX garble, or degenerate symbol spam."""
    if is_raw_mojibake_or_heavy_garble(text):
        return True
    non_ws = _NON_WS_RE.findall(text)
    if not non_ws:
        return True
    # Check remaining raw LaTeX/brace noise density
    latex_chars = sum(1 for ch in non_ws if ch in "\\{}")
    if len(non_ws) >= 16 and (latex_chars / len(non_ws)) > 0.22:
        return True
    # Check excessive meaningless symbol spam (neither CJK, alphanumeric, nor normal punctuation)
    meaningful = sum(
        1
        for ch in non_ws
        if ch.isalnum() or "\u4e00" <= ch <= "\u9fff"
    )
    if len(non_ws) >= 20 and (meaningful / len(non_ws)) < 0.35:
        return True
    return False


def infer_domain(
    prompt_text: str,
    think_text: str,
    ans_text: str,
    default_domain: str = "mixed",
) -> str:
    """Resolve domain into one of `('math', 'logic', 'qa', 'code')`."""
    if default_domain in VALID_DOMAINS:
        return default_domain
    combined = f"{prompt_text}\n{think_text[:300]}\n{ans_text[:200]}"
    code_hits = len(_CODE_SIGNAL_RE.findall(combined))
    math_hits = len(_MATH_SIGNAL_RE.findall(combined))
    logic_hits = len(_LOGIC_SIGNAL_RE.findall(combined))
    if code_hits >= 2 and code_hits >= math_hits:
        return "code"
    if math_hits >= 2 and math_hits >= logic_hits:
        return "math"
    if logic_hits >= 1:
        return "logic"
    if math_hits >= 1:
        return "math"
    if code_hits >= 1:
        return "code"
    return "qa"


# =========================================================================
# Universal CoT Extractor (3+ Common HF Schemas)
# =========================================================================

def _first_nonempty_str(record: Dict[str, Any], keys: Sequence[str]) -> str:
    for k in keys:
        val = record.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_from_conversations(record: Dict[str, Any]) -> Tuple[str, str, str]:
    """Extract `(prompt, assistant_text, explicit_reasoning)` from `conversations`/`messages`."""
    conv = record.get("conversations") or record.get("messages")
    if not isinstance(conv, list) or len(conv) < 2:
        return "", "", ""
    prompt_parts: List[str] = []
    assistant_text = ""
    assistant_reasoning = ""
    for msg in conv:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        val = msg.get("content")
        if val is None:
            val = msg.get("value", "")
        text = str(val).strip() if val is not None else ""
        if role in ("user", "human"):
            if not assistant_text and text:
                prompt_parts.append(text)
        elif role in ("assistant", "gpt", "bot", "model"):
            if prompt_parts and text:
                assistant_text = text
                r_val = msg.get("reasoning_content") or msg.get("reasoning") or msg.get("thought")
                if isinstance(r_val, str) and r_val.strip():
                    assistant_reasoning = r_val.strip()
                break
    return "\n".join(prompt_parts).strip(), assistant_text, assistant_reasoning


def _extract_think_tag_pair(text: str) -> Optional[Tuple[str, str]]:
    """Split `<think>...</think>answer` or `<|begin_of_thought|>...<|end_of_thought|>answer`."""
    if not text:
        return None
    for pat in _THINK_TAG_PATTERNS:
        m = pat.search(text)
        if m:
            raw_think = m.group(1).strip()
            rest = m.group(2).strip()
            sol_m = _SOLUTION_TAG_RE.search(rest)
            if sol_m:
                raw_ans = sol_m.group(1).strip()
            else:
                raw_ans = rest
            if raw_think and raw_ans:
                return raw_think, raw_ans
    return None


def _extract_prompt_field(record: Dict[str, Any]) -> str:
    """Extract prompt text from standard single-turn HF keys."""
    instr = _first_nonempty_str(
        record,
        (
            "prompt_text",
            "prompt",
            "question_zh",
            "question_chinese",
            "question",
            "Question",
            "problem",
            "Problem",
            "instruction",
            "query",
        ),
    )
    inp = _first_nonempty_str(record, ("input", "context"))
    if instr and inp and inp not in instr:
        return f"{instr}\n{inp}"
    if instr:
        return instr
    if inp:
        return inp
    # Fallback for CoT-Collection style (`source`, `rationale`, `target`)
    if _first_nonempty_str(record, ("rationale", "chain_of_thought", "cot")):
        src_val = _first_nonempty_str(record, ("source",))
        if src_val:
            return src_val
    return ""


def _split_gsm8k_or_boxed_solution(solution_text: str) -> Optional[Tuple[str, str, str]]:
    """
    Extract `(raw_think, raw_answer, extractor_kind)` from a single-field solution:
      1. GSM8K `#### final_answer`
      2. Brace-balanced `\\boxed{...}` / `\\fbox{...}`
      3. Explicit conclusion sentence fallback (for Chinese/English step-by-step math/logic)
    """
    if not solution_text or not solution_text.strip():
        return None
    txt = solution_text.strip()

    # 3a. GSM8K `#### answer`
    m_hash = _GSM8K_HASH_RE.search(txt)
    if m_hash:
        raw_think = txt[: m_hash.start()].strip()
        raw_ans = m_hash.group(1).strip()
        if raw_think and raw_ans:
            return raw_think, raw_ans, "gsm8k_hash"

    # 3b. Brace-balanced `\boxed{...}` (NuminaMath / MATH)
    boxed = extract_last_boxed(txt)
    if boxed is not None:
        inner_ans, st_idx, _ = boxed
        raw_ans = clean_math_and_markdown(inner_ans)
        # Keep the reasoning derivation (including the concluding derivation with boxed unwrapped)
        raw_think = _unwrap_all_boxed(txt).strip()
        # Avoid degenerate case where the entire solution is just `\boxed{42}`
        before_box = txt[:st_idx].strip()
        if raw_ans and len(before_box) >= 12:
            return raw_think, raw_ans, "boxed_math"

    # 3c. Explicit conclusion marker fallback (e.g., GSM8K_zh without `####`, Belle math/logic)
    m_conc = _CONCLUSION_SPLIT_RE.search(txt)
    if m_conc:
        conc = m_conc.group(1).strip()
        before = txt[: m_conc.start()].strip()
        if len(before) >= 16 and len(conc) >= 2:
            # Keep conclusion step inside think too if `before` is concise, so deduction isn't cut off
            raw_think = f"{before}\n{conc}" if len(before) < 120 else before
            return raw_think, conc, "conclusion_split"

    return None


def extract_raw_cot_triplet(
    record: Dict[str, Any],
    require_reasoning_signal: bool = False,
) -> Optional[Tuple[str, str, str, str]]:
    """
    Universal CoT extractor handling:
      0. Already-structured Phase 5 v6 records (`prompt_text`/`prompt_beats`, `think_beats`, `ans_sents`).
      1. `<think>...</think>` or `<|begin_of_thought|>...<|end_of_thought|>` inside
         `response`/`output`/`content`/`answer`/`solution`/`conversations`/`messages`.
      2. Explicit separate reasoning & answer fields:
         `(reasoning_content / cot / chain_of_thought / Complex_CoT / rationale / thought,
           content / answer / response / Response / output / target)`.
      3. GSM8K `####` / NuminaMath `\\boxed{...}` / conclusion-split single-field solutions
         `(question/problem, answer/solution)`.

    Returns `(raw_prompt, raw_think, raw_answer, extractor_kind)` or `None`.
    """
    if not isinstance(record, dict):
        return None

    # 0. Prebuilt Phase 5 v6 schema
    if isinstance(record.get("think_beats"), list) and isinstance(record.get("ans_sents"), list):
        p_txt = record.get("prompt_text")
        if not p_txt and isinstance(record.get("prompt_beats"), list):
            p_txt = "".join(str(x) for x in record["prompt_beats"])
        t_list = [str(x).strip() for x in record["think_beats"] if str(x).strip()]
        a_list = [str(x).strip() for x in record["ans_sents"] if str(x).strip()]
        if isinstance(p_txt, str) and p_txt.strip() and t_list and a_list:
            return p_txt.strip(), "\n".join(t_list), "\n".join(a_list), "v6_prebuilt"

    # Check conversations / messages first
    conv_prompt, conv_asst, conv_reason = _extract_from_conversations(record)

    # 1. `<think>...</think>` inside conversations or response/output fields
    if conv_prompt and conv_asst:
        if conv_reason:
            return conv_prompt, conv_reason, conv_asst, "explicit_fields"
        tag_pair = _extract_think_tag_pair(conv_asst)
        if tag_pair is not None:
            return conv_prompt, tag_pair[0], tag_pair[1], "think_tag"

    prompt = conv_prompt or _extract_prompt_field(record)
    if not prompt:
        return None

    # 2. Explicit separate reasoning & answer fields
    explicit_think = _first_nonempty_str(
        record,
        (
            "reasoning_content",
            "cot",
            "chain_of_thought",
            "Complex_CoT",
            "reasoning",
            "thought",
            "thoughts",
            "rationale",
            "thinking",
            "deepseek_reasoning",
            "r1_reasoning",
        ),
    )
    explicit_ans = _first_nonempty_str(
        record,
        (
            "content",
            "final_answer",
            "Response",
            "response",
            "answer_zh",
            "answer_chinese",
            "answer",
            "output",
            "target",
            "deepseek_answer",
            "solution",
        ),
    )
    if explicit_think and explicit_ans:
        # Strip any residual `<think>...</think>` if answer accidentally contains it
        tag_in_ans = _extract_think_tag_pair(explicit_ans)
        if tag_in_ans is not None:
            explicit_ans = tag_in_ans[1]
        return prompt, explicit_think, explicit_ans, "explicit_fields"

    # 1b. `<think>...</think>` inside single-field response/output/answer/solution
    single_resp = conv_asst or _first_nonempty_str(
        record,
        (
            "response",
            "Response",
            "output",
            "content",
            "answer_zh",
            "answer_chinese",
            "answer",
            "solution",
            "completion",
        ),
    )
    if not single_resp:
        return None

    tag_pair = _extract_think_tag_pair(single_resp)
    if tag_pair is not None:
        return prompt, tag_pair[0], tag_pair[1], "think_tag"

    # 3. GSM8K `####` / NuminaMath `\boxed{...}` / step-by-step conclusion split
    if require_reasoning_signal and not _REASONING_SIGNAL_RE.search(single_resp):
        # Still allow explicit `####` or `\boxed{}` even on general datasets
        if "####" not in single_resp and "\\boxed{" not in single_resp:
            return None

    split_sol = _split_gsm8k_or_boxed_solution(single_resp)
    if split_sol is not None:
        raw_think, raw_ans, kind = split_sol
        return prompt, raw_think, raw_ans, kind

    # For `filter_reasoning=True` sources with clear multi-step structure (e.g. Belle / Infinity-Instruct)
    if require_reasoning_signal and _REASONING_SIGNAL_RE.search(single_resp):
        lines = [ln.strip() for ln in clean_math_and_markdown(single_resp).splitlines() if ln.strip()]
        if len(lines) >= 3:
            return prompt, "\n".join(lines[:-1]), lines[-1], "conclusion_split"

    return None


# =========================================================================
# Phase 5 v6 Structural Builders (`prompt_beats`, `think_beats`, `ans_sents`)
# =========================================================================

def _split_sentences_bilingual(text: str) -> List[str]:
    """Split bilingual text into clean sentences without breaking decimal numbers like `3.14`."""
    if not text:
        return []
    out: List[str] = []
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        # Split after CJK terminal punct or English terminal punct followed by whitespace/end.
        # Avoids splitting decimal digits like `3.14` or numbered list prefixes like `1. First`.
        parts = re.split(
            r"(?<=[。！？；!?])(?:\s+|$)|(?<=[。！？；])(?=[^\s”\"’')）】\]])|(?<!^\d)(?<!\s\d)(?<=\.)\s+(?=[A-Z\"'(“])",
            para,
        )
        for p in parts:
            p = p.strip()
            if p:
                out.append(p)
    return out


def _is_query_beat(beat: str) -> bool:
    b = beat.strip()
    if not b:
        return False
    if b.endswith("?") or b.endswith("？"):
        return True
    if _QUERY_START_RE.search(b):
        return True
    return False


def split_prompt_beats_and_roles(
    prompt_text: str,
    max_beats: int = 12,
) -> Tuple[List[str], List[int]]:
    """
    Split `prompt_text` into `1..max_beats` clean beats with aligned `prompt_roles`:
      - `0` (`[FACT]`) for context/premise clauses
      - `1` (`[QUERY]`) for the final question/instruction beat(s)
      - Single-sentence prompt -> `prompt_roles = [1]`
    """
    cleaned = clean_math_and_markdown(prompt_text)
    if not cleaned:
        return [], []

    beats = _split_sentences_bilingual(cleaned)
    if not beats:
        beats = [cleaned]

    # If single sentence with a clear premise-comma-query structure, split cleanly into [FACT, QUERY]
    if len(beats) == 1 and len(beats[0]) >= 16:
        single = beats[0]
        # Look for comma/semicolon boundary before an explicit query/question clause
        m_clause = re.search(
            r"^(.{8,}?[，,；;])\s*((?:请问|请计算|请算出|请证明|请判断|求|计算|那么|则|所以|问|"
            r"what\b|which\b|how\b|find\b|calculate\b|compute\b|determine\b|prove\b|why\b|when\b|where\b).+)$",
            single,
            flags=re.IGNORECASE,
        )
        if m_clause:
            premise = m_clause.group(1).strip()
            query = m_clause.group(2).strip()
            if len(premise) >= 6 and len(query) >= 4:
                beats = [premise, query]

    # Merge adjacent premise beats if len(beats) > max_beats, keeping final beat intact
    if len(beats) > max_beats:
        final_beat = beats[-1]
        premises = beats[:-1]
        target_p = max_beats - 1
        merged_premises: List[str] = []
        n_p = len(premises)
        for i in range(target_p):
            lo = (i * n_p) // target_p
            hi = ((i + 1) * n_p) // target_p
            grp = premises[lo:hi]
            if grp:
                sep = " " if (grp[0][-1:].isascii() and grp[-1][:1].isascii()) else ""
                merged_premises.append(sep.join(grp).strip())
        beats = [b for b in merged_premises if b] + [final_beat]

    if len(beats) == 1:
        return beats, [1]

    # Assign roles: all earlier beats 0 ([FACT]), final beat(s) 1 ([QUERY])
    roles = [0] * len(beats)
    roles[-1] = 1
    # Mark contiguous trailing query beats (excluding beat 0 so premise stays 0 when present)
    for idx in range(len(beats) - 2, 0, -1):
        if _is_query_beat(beats[idx]):
            roles[idx] = 1
        else:
            break

    return beats, roles


def _score_reasoning_unit(text: str) -> float:
    """Heuristic informativeness score for selecting key reasoning steps/beats."""
    s = text.strip()
    if not s:
        return -10.0
    if _META_CHATTER_RE.match(s):
        return -4.0
    score = 0.0
    if _STEP_MATH_OP_RE.search(s):
        score += 3.0
    if _STEP_LOGIC_KW_RE.search(s):
        score += 2.5
    if _CODE_SIGNAL_RE.search(s):
        score += 2.0
    if len(s) >= 4:
        score += 0.5
    return score


def _extract_reasoning_steps(raw_think: str) -> List[str]:
    """Clean raw CoT trace and split into atomic reasoning steps."""
    cleaned = clean_math_and_markdown(raw_think)
    if not cleaned:
        return []
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    raw_steps = _split_sentences_bilingual(cleaned)
    steps: List[str] = []
    for st in raw_steps:
        st = st.strip()
        if not st or len(_NORM_STRIP_RE.sub("", st)) < 1:
            continue
        steps.append(st)
    # Remove pure meta-chatter opening steps if enough substantive steps remain
    filtered = [s for s in steps if not _META_CHATTER_RE.match(s)]
    if len(filtered) >= 2:
        steps = filtered
    return steps


def _preselect_steps(steps: List[str], max_steps: int = 16) -> List[str]:
    """Bound raw step count before token chunking while preserving opening, key middle, and conclusion."""
    if len(steps) <= max_steps:
        return steps
    n_head = 2
    n_tail = 4
    head_idx = list(range(n_head))
    tail_idx = list(range(len(steps) - n_tail, len(steps)))
    mid_lo = n_head
    mid_hi = len(steps) - n_tail
    k_mid = max_steps - n_head - n_tail
    mid_idx: List[int] = []
    if mid_hi > mid_lo and k_mid > 0:
        span = mid_hi - mid_lo
        for b in range(k_mid):
            b_lo = mid_lo + (b * span) // k_mid
            b_hi = mid_lo + ((b + 1) * span) // k_mid
            if b_hi <= b_lo:
                b_hi = min(mid_hi, b_lo + 1)
            best_i = max(range(b_lo, b_hi), key=lambda i: _score_reasoning_unit(steps[i]))
            if best_i not in mid_idx:
                mid_idx.append(best_i)
    chosen = sorted(set(head_idx + mid_idx + tail_idx))
    return [steps[i] for i in chosen]


def _hard_trim_to_max_tokens(text: str, tokenizer: Any, max_tokens: int) -> str:
    """Safety guard ensuring a single beat strictly has `<= max_tokens` tokens."""
    if len(tokenizer.encode(text, add_special_tokens=False)) <= max_tokens:
        return text
    out_chars: List[str] = []
    tok_sum = 0
    for ch in text:
        cl = len(tokenizer.encode(ch, add_special_tokens=False))
        if tok_sum + cl > max_tokens:
            break
        out_chars.append(ch)
        tok_sum += cl
    return "".join(out_chars).strip()


def build_think_beats(
    raw_think: str,
    tokenizer: Any,
    min_beats: int = 2,
    max_beats: int = 10,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
) -> List[str]:
    """
    Extract concise reasoning steps and chunk each beat to `<= max_chunk_tokens`
    tokens via `split_into_micro_chunks_by_tokens`.

    When raw CoT exceeds `max_beats` (10), smartly compresses by preserving:
      - Opening setup beat(s)
      - Highest-signal bucketed intermediate deduction beats (chronological order)
      - Final conclusion / deduction beats (never truncated!)
    """
    steps = _extract_reasoning_steps(raw_think)
    if not steps:
        return []

    steps = _preselect_steps(steps, max_steps=16)

    tagged_chunks: List[Tuple[int, str]] = []
    for step_idx, step_txt in enumerate(steps):
        cks = split_into_micro_chunks_by_tokens(
            step_txt,
            tokenizer,
            target_chunk_tokens=target_chunk_tokens,
            max_chunk_tokens=max_chunk_tokens,
        )
        for ck in cks:
            ck_clean = ck.strip()
            if not ck_clean:
                continue
            if len(tokenizer.encode(ck_clean, add_special_tokens=False)) > max_chunk_tokens:
                ck_clean = _hard_trim_to_max_tokens(ck_clean, tokenizer, max_chunk_tokens)
            if ck_clean:
                tagged_chunks.append((step_idx, ck_clean))

    # Drop consecutive exact-duplicate beats
    deduped_chunks: List[Tuple[int, str]] = []
    for s_idx, ck in tagged_chunks:
        if deduped_chunks and deduped_chunks[-1][1] == ck:
            continue
        deduped_chunks.append((s_idx, ck))

    if len(deduped_chunks) < min_beats:
        return [ck for _, ck in deduped_chunks]

    if len(deduped_chunks) <= max_beats:
        return [ck for _, ck in deduped_chunks]

    # Smart compression to `max_beats` preserving head + key middle + conclusion tail
    n_total = len(deduped_chunks)
    last_step_id = deduped_chunks[-1][0]
    last_step_indices = [i for i, (sid, _) in enumerate(deduped_chunks) if sid == last_step_id]
    # Guarantee final deduction (last step's chunks up to 3, and at least last 2 chunks overall)
    if len(last_step_indices) >= 2:
        tail_indices = last_step_indices[-min(3, len(last_step_indices)) :]
    else:
        tail_indices = list(range(max(0, n_total - 2), n_total))

    # Guarantee opening setup (1-2 leading chunks before tail)
    max_head = min(2, max(1, max_beats - len(tail_indices) - 1))
    head_indices = [i for i in range(max_head) if i < tail_indices[0]]

    mid_lo = (head_indices[-1] + 1) if head_indices else 0
    mid_hi = tail_indices[0]
    rem_budget = max_beats - len(head_indices) - len(tail_indices)

    mid_indices: List[int] = []
    if rem_budget > 0 and mid_hi > mid_lo:
        span = mid_hi - mid_lo
        if span <= rem_budget:
            mid_indices = list(range(mid_lo, mid_hi))
        else:
            for b in range(rem_budget):
                b_lo = mid_lo + (b * span) // rem_budget
                b_hi = mid_lo + ((b + 1) * span) // rem_budget
                if b_hi <= b_lo:
                    b_hi = min(mid_hi, b_lo + 1)
                best_i = max(
                    range(b_lo, b_hi),
                    key=lambda idx: _score_reasoning_unit(deduped_chunks[idx][1]),
                )
                if best_i not in mid_indices:
                    mid_indices.append(best_i)

    final_indices = sorted(set(head_indices + mid_indices + tail_indices))
    if len(final_indices) > max_beats:
        # Always retain tail_indices, trim from middle if needed
        keep_tail = set(tail_indices)
        non_tail = [i for i in final_indices if i not in keep_tail]
        final_indices = sorted(non_tail[: max_beats - len(tail_indices)] + tail_indices)

    return [deduped_chunks[i][1] for i in final_indices]


def _trim_sentence_clean(sent: str, max_chars: int = 240) -> str:
    s = sent.strip()
    if len(s) <= max_chars:
        return s
    window = s[:max_chars].strip()
    for delim in ("。", "！", "？", "；", ".", "!", "?", ";", "，", ","):
        pos = window.rfind(delim)
        if pos >= max(20, int(max_chars * 0.45)):
            return window[: pos + 1].strip()
    return window


def build_ans_sents(
    raw_answer: str,
    min_sents: int = 1,
    max_sents: int = 4,
    max_sent_chars: int = 240,
) -> List[str]:
    """
    Build `1..max_sents` clean final answer sentences stripped of `<think>...</think>`,
    `####`, `\\boxed{...}`, markdown bloat, and redundant prefixes.
    """
    if not raw_answer or not isinstance(raw_answer, str):
        return []
    # Strip any residual `<think>...</think>` blocks if present
    s = re.sub(r"<think>.*?</think>", "", raw_answer, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<\|begin_of_thought\|>.*?<\|end_of_thought\|>", "", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"^\s*####\s*", "", s)
    s = clean_math_and_markdown(s)
    s = _MD_BULLET_RE.sub("", s)
    s = _ANSWER_PREFIX_RE.sub("", s).strip()
    if not s:
        return []

    raw_sents = _split_sentences_bilingual(s)
    sents: List[str] = []
    for rs in raw_sents:
        rs_clean = _ANSWER_PREFIX_RE.sub("", rs).strip() if not sents else rs.strip()
        if not rs_clean:
            continue
        rs_clean = _trim_sentence_clean(rs_clean, max_chars=max_sent_chars)
        if rs_clean and (not sents or sents[-1] != rs_clean):
            sents.append(rs_clean)

    if len(sents) < min_sents:
        return []

    if len(sents) > max_sents:
        # Keep opening answer sentences + final conclusion sentence so final answer is preserved
        if max_sents == 1:
            sents = [sents[-1]]
        else:
            head_k = max_sents - 1
            chosen = sents[:head_k]
            if sents[-1] not in chosen:
                chosen.append(sents[-1])
            else:
                chosen = sents[:max_sents]
            sents = chosen[:max_sents]

    return sents


# =========================================================================
# Record Conversion & Quality Filtering
# =========================================================================

def convert_record_to_v6(
    record: Dict[str, Any],
    tokenizer: Any,
    source_name: str,
    default_domain: str = "mixed",
    require_reasoning_signal: bool = False,
    max_prompt_chars: int = 600,
    min_prompt_chars: int = 4,
    min_think_beats: int = 2,
    max_think_beats: int = 10,
    max_chunk_tokens: int = 12,
    max_ans_sents: int = 4,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Convert a raw dataset dict into a strict Phase 5 v6 reasoning JSONL record.
    Returns `(v6_record, None)` on success, or `(None, skip_reason)` if filtered.
    """
    extracted = extract_raw_cot_triplet(
        record, require_reasoning_signal=require_reasoning_signal
    )
    if extracted is None:
        return None, "extract_failed"

    raw_prompt, raw_think, raw_ans, _ = extracted

    if is_raw_mojibake_or_heavy_garble(raw_prompt) or is_raw_mojibake_or_heavy_garble(raw_think):
        return None, "noisy_or_mojibake"

    prompt_text = clean_math_and_markdown(raw_prompt)
    if len(prompt_text) < min_prompt_chars:
        return None, "prompt_too_short"
    if len(prompt_text) > max_prompt_chars:
        return None, "prompt_too_long"

    cleaned_think_probe = clean_math_and_markdown(raw_think)
    if is_noisy_or_mojibake(prompt_text) or is_noisy_or_mojibake(cleaned_think_probe):
        return None, "noisy_or_mojibake"

    ans_sents = build_ans_sents(raw_ans, min_sents=1, max_sents=max_ans_sents)
    if not ans_sents:
        return None, "empty_answer"
    ans_joined = " ".join(ans_sents)
    if is_noisy_or_mojibake(ans_joined):
        return None, "noisy_or_mojibake"

    think_beats = build_think_beats(
        raw_think,
        tokenizer=tokenizer,
        min_beats=min_think_beats,
        max_beats=max_think_beats,
        target_chunk_tokens=10,
        max_chunk_tokens=max_chunk_tokens,
    )
    if len(think_beats) < min_think_beats or len(think_beats) > max_think_beats:
        return None, "degenerate_think"
    if len(set(think_beats)) < 2:
        return None, "degenerate_think"

    # Hard token-length invariant check for every think beat
    for tb in think_beats:
        if len(tokenizer.encode(tb, add_special_tokens=False)) > max_chunk_tokens:
            return None, "think_beat_token_overflow"

    prompt_beats, prompt_roles = split_prompt_beats_and_roles(prompt_text, max_beats=12)
    if not prompt_beats or len(prompt_beats) != len(prompt_roles) or 1 not in prompt_roles:
        return None, "invalid_prompt_beats"

    rec_dom = str(record.get("domain") or "").strip().lower()
    eff_default_domain = rec_dom if (default_domain not in VALID_DOMAINS and rec_dom in VALID_DOMAINS) else default_domain
    lang_probe = f"{prompt_text} {' '.join(think_beats)} {ans_joined}"
    lang = detect_lang(lang_probe, zh_threshold=0.15)
    domain = infer_domain(
        prompt_text,
        " ".join(think_beats),
        ans_joined,
        default_domain=eff_default_domain,
    )

    v6_record: Dict[str, Any] = {
        "prompt_text": prompt_text,
        "prompt_beats": prompt_beats,
        "prompt_roles": prompt_roles,
        "need_think": True,
        "think_beats": think_beats,
        "ans_sents": ans_sents,
        "lang": lang,
        "domain": domain,
        "source": source_name,
    }
    return v6_record, None


# =========================================================================
# Val-1000 Exclusion, Local Readers & Resilient HF Streamer
# =========================================================================

def _flatten_path_args(paths: Optional[Sequence[str]]) -> List[str]:
    if not paths:
        return []
    out: List[str] = []
    for item in paths:
        if not item:
            continue
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def load_excluded_prompt_hashes(paths: Optional[Sequence[str]]) -> Set[str]:
    """Load normalized SHA-1 prompt hashes from one or more Val / holdout JSONL files."""
    excluded: Set[str] = set()
    for path in _flatten_path_args(paths):
        if not os.path.isfile(path):
            print(f"⚠️ Warning: exclude_val_jsonl path not found, skipping: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                candidates: List[str] = []
                for k in (
                    "prompt_text",
                    "prompt",
                    "ctx_text",
                    "question",
                    "Question",
                    "question_zh",
                    "problem",
                    "instruction",
                    "query",
                    "input",
                ):
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        candidates.append(v.strip())
                if isinstance(obj.get("prompt_beats"), list) and obj["prompt_beats"]:
                    joined = "".join(str(x) for x in obj["prompt_beats"]).strip()
                    if joined:
                        candidates.append(joined)
                for c in candidates:
                    cleaned_c = clean_math_and_markdown(c)
                    if cleaned_c:
                        excluded.add(prompt_fingerprint(cleaned_c))
                    excluded.add(prompt_fingerprint(c))
    return excluded


def iter_local_records(path: str) -> Iterator[Dict[str, Any]]:
    """Stream records from a local `.jsonl`, `.json`, or `.parquet` file."""
    lower = path.lower()
    if lower.endswith(".parquet") or lower.endswith(".pq"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                if isinstance(row, dict):
                    yield row
    elif lower.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for row in data:
                if isinstance(row, dict):
                    yield row
        elif isinstance(data, dict):
            yield data
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield row


def iter_hf_source_records(
    spec: SourceSpec,
    hf_endpoint: Optional[str] = None,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream records from a HuggingFace dataset with mirror support."""
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    if load_dataset_fn is None:
        from datasets import load_dataset as _hf_load_dataset

        load_dataset_fn = _hf_load_dataset

    if spec.hf_config:
        ds = load_dataset_fn(spec.hf_id, spec.hf_config, split=spec.split, streaming=True)
    else:
        ds = load_dataset_fn(spec.hf_id, split=spec.split, streaming=True)
    for row in ds:
        if isinstance(row, dict):
            yield row


# =========================================================================
# Main Pipeline Orchestrator
# =========================================================================

def build_reasoning_corpus(
    out_path: str = "data/reasoning_cot_v6.jsonl",
    summary_json: Optional[str] = None,
    max_samples: int = 300000,
    zh_ratio: float = 0.60,
    per_source_cap: int = 80000,
    max_prompt_chars: int = 600,
    hf_endpoint: Optional[str] = None,
    local_inputs: Optional[Sequence[str]] = None,
    stream_hf: Optional[bool] = None,
    hf_sources: Optional[Sequence[SourceSpec]] = None,
    source_filter: Optional[Sequence[str]] = None,
    exclude_val_jsonl: Optional[Sequence[str]] = None,
    shuffle_seed: int = 42,
    dry_run: bool = False,
    tokenizer: Optional[Any] = None,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Assemble the Phase 5 v6 bilingual reasoning CoT corpus with strict schema
    compliance, dedup, Val-1000 exclusion, per-source caps, and ZH/EN balancing.
    """
    if max_samples <= 0:
        raise ValueError(f"max_samples must be > 0, got {max_samples}")
    if not (0.0 <= zh_ratio <= 1.0):
        raise ValueError(f"zh_ratio must be in [0.0, 1.0], got {zh_ratio}")
    if per_source_cap <= 0:
        raise ValueError(f"per_source_cap must be > 0, got {per_source_cap}")

    tok = tokenizer if tokenizer is not None else CharTokenizer()
    zh_quota = int(round(max_samples * zh_ratio))
    en_quota = max_samples - zh_quota

    excluded_hashes = load_excluded_prompt_hashes(exclude_val_jsonl)
    seen_hashes: Set[str] = set()

    local_paths = _flatten_path_args(local_inputs)
    use_hf = (not local_paths) if stream_hf is None else bool(stream_hf)

    selected_hf_sources: List[SourceSpec] = []
    if use_hf:
        catalog = list(hf_sources) if hf_sources is not None else list(DEFAULT_HF_SOURCES)
        if source_filter:
            f_low = [s.strip().lower() for s in _flatten_path_args(source_filter)]
            catalog = [
                sp
                for sp in catalog
                if any(fl in sp.name.lower() or fl in sp.hf_id.lower() for fl in f_low)
            ]
        selected_hf_sources = catalog

    skipped_reasons: Counter[str] = Counter()
    by_domain: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    failed_sources: List[Dict[str, str]] = []
    dedup_dropped = 0
    val_overlap_dropped = 0
    zh_count = 0
    en_count = 0
    accepted: List[Dict[str, Any]] = []

    def _quotas_filled() -> bool:
        return zh_count >= zh_quota and en_count >= en_quota

    def _consume_stream(
        source_label: str,
        records_iter: Iterable[Dict[str, Any]],
        default_domain: str,
        require_reasoning_signal: bool,
        expected_lang: str,
    ) -> None:
        nonlocal dedup_dropped, val_overlap_dropped, zh_count, en_count
        src_accepted = 0
        for raw_rec in records_iter:
            if _quotas_filled() or src_accepted >= per_source_cap:
                break
            if expected_lang == "zh" and zh_count >= zh_quota:
                break
            if expected_lang == "en" and en_count >= en_quota:
                break

            v6_rec, err = convert_record_to_v6(
                raw_rec,
                tokenizer=tok,
                source_name=source_label,
                default_domain=default_domain,
                require_reasoning_signal=require_reasoning_signal,
                max_prompt_chars=max_prompt_chars,
            )
            if v6_rec is None:
                skipped_reasons[err or "unknown"] += 1
                continue

            fp = prompt_fingerprint(v6_rec["prompt_text"])
            if fp in excluded_hashes:
                val_overlap_dropped += 1
                skipped_reasons["val_overlap"] += 1
                continue
            if fp in seen_hashes:
                dedup_dropped += 1
                skipped_reasons["dedup"] += 1
                continue

            lang = v6_rec["lang"]
            if lang == "zh":
                if zh_count >= zh_quota:
                    skipped_reasons["lang_quota_full_zh"] += 1
                    continue
                zh_count += 1
            else:
                if en_count >= en_quota:
                    skipped_reasons["lang_quota_full_en"] += 1
                    continue
                en_count += 1

            seen_hashes.add(fp)
            accepted.append(v6_rec)
            src_accepted += 1
            by_domain[v6_rec["domain"]] += 1
            by_source[source_label] += 1

    # 1. Local JSONL / JSON / Parquet inputs
    for lpath in local_paths:
        if _quotas_filled():
            break
        src_label = f"local:{os.path.basename(lpath)}"
        if verbose:
            print(f">>> [Local] Reading {lpath} (source={src_label})...")
        try:
            _consume_stream(
                source_label=src_label,
                records_iter=iter_local_records(lpath),
                default_domain="mixed",
                require_reasoning_signal=False,
                expected_lang="bilingual",
            )
        except Exception as exc:
            failed_sources.append({"source": src_label, "error": str(exc)})
            if verbose:
                print(f"⚠️ Warning: failed reading local source {lpath}: {exc}")

    # 2. Public Unauthenticated HuggingFace Streaming Catalog
    for spec in selected_hf_sources:
        if _quotas_filled():
            break
        if spec.expected_lang == "zh" and zh_count >= zh_quota:
            continue
        if spec.expected_lang == "en" and en_count >= en_quota:
            continue
        if verbose:
            cfg_str = f" ({spec.hf_config})" if spec.hf_config else ""
            print(f">>> [HF Stream] {spec.name}: {spec.hf_id}{cfg_str} [lang={spec.expected_lang}]...")
        try:
            _consume_stream(
                source_label=spec.name,
                records_iter=iter_hf_source_records(
                    spec, hf_endpoint=hf_endpoint, load_dataset_fn=load_dataset_fn
                ),
                default_domain=spec.default_domain,
                require_reasoning_signal=spec.filter_reasoning,
                expected_lang=spec.expected_lang,
            )
            if verbose:
                print(
                    f"  -> Collected {by_source[spec.name]} from {spec.name} "
                    f"(zh={zh_count}/{zh_quota}, en={en_count}/{en_quota})"
                )
        except Exception as exc:
            failed_sources.append({"source": spec.name, "error": str(exc)})
            if verbose:
                print(f"⚠️ Warning: skipping HF source {spec.name} ({spec.hf_id}): {exc}")

    # Deterministic shuffle before output
    rng = random.Random(int(shuffle_seed))
    rng.shuffle(accepted)

    if not dry_run:
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as out_f:
            for rec in accepted:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_written = len(accepted)
    summary: Dict[str, Any] = {
        "total_written": total_written,
        "zh_count": zh_count,
        "en_count": en_count,
        "zh_ratio_target": float(zh_ratio),
        "zh_ratio_actual": round(zh_count / max(1, total_written), 4),
        "by_domain": dict(sorted(by_domain.items())),
        "by_source": dict(sorted(by_source.items())),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "dedup_dropped": dedup_dropped,
        "val_overlap_dropped": val_overlap_dropped,
        "failed_sources": failed_sources,
        "dry_run": bool(dry_run),
        "out_path": out_path,
    }

    if summary_json:
        s_dir = os.path.dirname(os.path.abspath(summary_json))
        if s_dir:
            os.makedirs(s_dir, exist_ok=True)
        with open(summary_json, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, ensure_ascii=False, indent=2)

    if verbose:
        mode_tag = "DRY-RUN" if dry_run else "WRITTEN"
        print("==================================================================")
        print(f"Phase 5 v6 Reasoning CoT Corpus Build Complete [{mode_tag}] -> {out_path}")
        print(
            f"Total: {total_written} | ZH: {zh_count} ({summary['zh_ratio_actual']*100:.1f}%) "
            f"| EN: {en_count}"
        )
        print(f"By Domain: {summary['by_domain']}")
        print(f"Dedup Dropped: {dedup_dropped} | Val Overlap Dropped: {val_overlap_dropped}")
        if failed_sources:
            print(f"Skipped/Failed Sources: {[f['source'] for f in failed_sources]}")
        print("==================================================================")

    return summary


# =========================================================================
# CLI Entrypoint
# =========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Phase 5 v6 Bilingual (ZH/EN) Open-Source Reasoning CoT Corpus (reasoning_cot_v6.jsonl)"
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default="data/reasoning_cot_v6.jsonl",
        help="Output JSONL path (default: data/reasoning_cot_v6.jsonl)",
    )
    parser.add_argument(
        "--summary_json",
        type=str,
        default=None,
        help="Optional path to write build telemetry summary JSON",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=300000,
        help="Target maximum total samples across all streams (default: 300000)",
    )
    parser.add_argument(
        "--zh_ratio",
        type=float,
        default=0.60,
        help="Target Chinese sample ratio in [0.0, 1.0] (default: 0.60)",
    )
    parser.add_argument(
        "--per_source_cap",
        type=int,
        default=80000,
        help="Maximum accepted samples per individual source (default: 80000)",
    )
    parser.add_argument(
        "--max_prompt_chars",
        type=int,
        default=600,
        help="Maximum cleaned prompt character length (default: 600)",
    )
    parser.add_argument(
        "--hf_endpoint",
        type=str,
        default=None,
        help="Optional HuggingFace Hub mirror endpoint (e.g. https://hf-mirror.com)",
    )
    parser.add_argument(
        "--local_inputs",
        nargs="+",
        default=None,
        help="Optional local JSONL/JSON/Parquet input paths (offline mode unless --stream_hf is also set)",
    )
    parser.add_argument(
        "--stream_hf",
        action="store_true",
        help="Explicitly enable HF streaming even when --local_inputs is provided",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Optional filter selecting HF sources matching given names/substrings",
    )
    parser.add_argument(
        "--exclude_val_jsonl",
        nargs="+",
        default=None,
        help="Optional Val-1000 / holdout JSONL path(s) whose prompts are excluded",
    )
    parser.add_argument(
        "--shuffle_seed",
        type=int,
        default=42,
        help="Random seed for final output shuffling (default: 42)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run extraction, filtering, and telemetry without writing --out_path",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    stream_hf: Optional[bool] = True if args.stream_hf else None
    build_reasoning_corpus(
        out_path=args.out_path,
        summary_json=args.summary_json,
        max_samples=args.max_samples,
        zh_ratio=args.zh_ratio,
        per_source_cap=args.per_source_cap,
        max_prompt_chars=args.max_prompt_chars,
        hf_endpoint=args.hf_endpoint,
        local_inputs=args.local_inputs,
        stream_hf=stream_hf,
        source_filter=args.sources,
        exclude_val_jsonl=args.exclude_val_jsonl,
        shuffle_seed=args.shuffle_seed,
        dry_run=args.dry_run,
        verbose=True,
    )


if __name__ == "__main__":
    main()
