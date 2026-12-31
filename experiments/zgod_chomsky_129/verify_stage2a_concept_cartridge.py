#!/usr/bin/env python3
"""End-to-End Offline SONAR_200 Distillation & Dual-Gate Verification for Stage 2A (#134, Epic #129).

Executes Epic #129 Stage 2A Bilingual Constituent Concept Cartridge & Subword Composer:
  1. Strict `#076` Zero-Leakage Distillation Bank Builder:
     - Programmatically builds `#132` Hard Blacklist (`2,341` sentences, `326` ZH spans, `355` EN words).
     - Mines ~4,000-6,000 unique wild Chinese short constituents (`2..14` chars) and ~5,000-8,000
       unique wild English constituents (~4,500 multi-piece & inflected words + ~1,000 atomic words
       from `OmniWordPrior` + ~1,500 2-3 word English NPs/VPs from `corpus_planb_50k.jsonl` &
       `reasoning_cot_v6_sample_4k.jsonl` + `#133` training lexicon), asserting `0` overlap with `#132`.
  2. Fast Offline `SONAR_200` Caching (`sonar_stage2a_cache.pt`):
     - Encodes all `16,383` BPE pieces (`eng_Latn`), wild EN spans (`eng_Latn`), and wild ZH spans
       (`zho_Hans`) via `FrozenSonarOnlineTeacherCUDA` (`local_files_only=True`), fits per-language
       bare-span centered `SonarConceptBasis`, caches to disk (`basis_v2_per_lang_center`), and
       frees `SONAR_200` from GPU memory before `P1-UG`.
  3. Stage 2A Concept Head Distillation (`~600` steps) + Built-in Retrospective Check 1:
     - Closed-form FP64 Ridge initialization (`lam=50.0`) on `ZHConstituentAdapter`, followed by
       `1 - cos` + symmetric InfoNCE (`tau=0.07`) distillation of `ZHConstituentAdapter` &
       `ENBPEConstituentComposer` (with Zero-Residual Atomic Anchor on 1-piece words).
     - Audits 10% held-out wild ZH & multi-piece EN spans, zero-shot `#132` `T1` isolated entity/verb
       `paired_span_cos` BEFORE vs AFTER, and `#133` 32-verb `ZH -> EN_3sg / EN_vpp` Top-1 R@1.
  4. Autonomous `P1-UG` Syntax Training (`650` steps, `ug_seed=133`, `backbone_lr_scale=0.08`, `0`
     BPE/SONAR dependency) + Zero-Shot Pass-2 Cartridge Hot-Mount (`0` post-mount syntax steps) +
     Hard Gate A (`6/6` target) + Hard Gate B (`900` steps, separate EN Noun vs Verb Translation
     Acc) + Mandatory Self-Critical Retrospective in `stage2a_report.md`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.zgod_chomsky_129 import p1_ug_role_frame_model as ug_mod
from experiments.zgod_chomsky_129 import p1v3_crosslingual_proposition_probe as probe132
from experiments.zgod_chomsky_129 import verify_p1_ug_prototype as verify133

try:
    import experiments.zgod_chomsky_129.bilingual_concept_cartridge_task_134 as cart_mod
except ImportError:
    import experiments.zgod_chomsky_129.bilingual_concept_cartridge as cart_mod

from model.p15_en_bpe_cartridge import AlphaBPECartridge
from model.phase0_god_encoder_v4_cuda import FrozenSonarOnlineTeacherCUDA
from model.phase1_charencoder_v3_cuda import (
    HolographicCharEncoderV3CUDA,
    _fp32_autocast_ctx,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    DEFAULT_CORPUS_CANDIDATES,
    _cosine_lr,
    load_frozen_phase1_v3_encoder,
    pack_id_sequences,
    set_seed,
)

DEFAULT_CARTRIDGE_DIR: str = "checkpoints/p15_cartridge_omni16k"
DEFAULT_SONAR_MODEL: str = "cointegrated/SONAR_200_text_encoder"
DEFAULT_CACHE_DIR: str = (
    "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data"
)
DEFAULT_PLANB_CORPUS_PATH: str = (
    "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/"
    "scratch/corpus_planb_50k.jsonl"
)
DEFAULT_COT_CORPUS_PATH: str = (
    "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/"
    "scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl"
)
DEFAULT_REF_133_REPORT_JSON: str = (
    "experiments/zgod_chomsky_129/results/p1_ug_prototype_133/p1_ug_prototype_report.json"
)
CACHE_FILENAME: str = "sonar_stage2a_cache.pt"
CACHE_BASIS_VERSION_TAG: str = "|basis_v2_per_lang_center|"

# Verified empirical baselines from #132 & #133 Run-2 (0-CU MPS, seed=42)
REF_132_FROZEN_P1V3_METRICS: Dict[str, Any] = {
    "T1_xling_4quad": 0.041666666666666664,
    "T2_zh_passive": 0.0,
    "T2_xling_enpass": 0.0,
    "T3_zh_dneg": 0.0625,
    "T3_xling_pol": 0.125,
    "T4_zh_flip": 0.0,
    "T4_xling_bind": 0.25,
    "T5_svo_to_bei": 0.22135416666666666,
    "T5_en_act_to_pass": 0.0078125,
    "T5_zh_to_en": 0.515625,
    "h_sub_cos": 1.0,
    "gates_passed": 0,
}

REF_133_RUN2_METRICS: Dict[str, Any] = {
    "T1_xling_4quad": 0.625,
    "T2_zh_passive": 0.8125,
    "T2_xling_enpass": 0.6875,
    "T3_zh_dneg": 0.9375,
    "T3_xling_pol": 0.875,
    "T4_zh_flip": 1.0,
    "T4_xling_bind": 0.6875,
    "T5_svo_to_bei": 0.7994791666666666,
    "T5_en_act_to_pass": 0.9921875,
    "T5_zh_to_en": 0.99609375,
    "h_sub_cos": 0.9956515431404114,
    "gates_passed": 3,
    "gate_b_zh_exact": 1.0,
    "gate_b_en_active_exact": 0.10416666666666667,
    "gate_b_en_passive_exact": 0.125,
}

_PUNCT_CLAUSE_SPLIT_RE = re.compile(
    r"[，。；、！？：,.!?;:（）()【】\[\]《》“”\"‘’'\n\r\t—…/\\|]+"
)
_ZH_SUBPHRASE_SPLIT_RE = re.compile(
    r"(?:以及|因为|所以|如果|虽然|但是|而且|或者|通过|对于|关于|其中|从而|使得|"
    r"并不是|并非|不是|没有|的|了|着|过|而|且|并|或|但|却|在|从|向|对|把|被|让|给|与|和|及|是|为|有|将|会|能)"
)
_EN_PHRASE_BOUNDARY_RE = re.compile(
    r"\b(?:the|a|an|is|are|was|were|be|been|being|am|have|has|had|do|does|did|"
    r"will|would|shall|should|can|could|may|might|must|not|no|nor|"
    r"in|on|at|to|for|of|with|by|from|as|into|through|during|before|after|"
    r"above|below|between|under|over|about|against|within|without|"
    r"that|which|who|whom|whose|this|these|those|it|its|they|them|their|we|our|you|your|he|she|his|her|"
    r"and|or|but|if|then|than|so|because|while|when|where|how|why|what)\b",
    flags=re.IGNORECASE,
)
_EN_ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")
_EN_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_REPEAT_CHAR_JUNK_RE = re.compile(r"(.)\1{2,}")

EN_MINER_STOPWORDS: FrozenSet[str] = verify133.CLOSED_CLASS_EN_FUNC_WORDS | frozenset(
    {
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "so",
        "because",
        "while",
        "when",
        "where",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "how",
        "why",
        "with",
        "from",
        "into",
        "onto",
        "upon",
        "about",
        "over",
        "under",
        "after",
        "before",
        "between",
        "through",
        "during",
        "within",
        "without",
        "have",
        "has",
        "had",
        "having",
        "being",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "these",
        "those",
        "there",
        "here",
        "they",
        "them",
        "their",
        "theirs",
        "you",
        "your",
        "yours",
        "our",
        "ours",
        "his",
        "her",
        "hers",
        "its",
        "she",
        "him",
        "who",
        "all",
        "any",
        "some",
        "each",
        "every",
        "both",
        "such",
        "more",
        "most",
        "other",
        "only",
        "very",
        "also",
        "just",
    }
)

RICH_MORPH_SUFFIXES: Tuple[str, ...] = (
    "ing",
    "tion",
    "sion",
    "ment",
    "ness",
    "ity",
    "ist",
    "ism",
    "ive",
    "ous",
    "able",
    "ible",
    "ize",
    "ise",
    "ated",
    "ates",
    "ed",
    "es",
    "er",
    "or",
    "al",
    "ly",
    "s",
)

ZH_EDGE_STRIP_CHARS: str = "的了着过吗呢吧啊呀哦与和及或并而但却在从向对把被让给是"


# ---------------------------------------------------------------------------
# 1. Strict #076 Zero-Leakage Blacklist Filters & Wild Constituent Miners
# ---------------------------------------------------------------------------


def _candidate_english_stems(word: str) -> Set[str]:
    """Generate regular inflectional stems of `word` so wild plural/past forms of `#132` words
    (e.g. `'hunters'` -> `'hunter'`, `'foxes'` -> `'fox'`, `'chased'` -> `'chase'`) can also be caught.
    """
    lw = word.lower()
    stems: Set[str] = {lw}
    if len(lw) > 4 and lw.endswith("ies"):
        stems.add(lw[:-3] + "y")
        stems.add(lw[:-3] + "ie")
    if len(lw) > 4 and lw.endswith("ves"):
        stems.add(lw[:-3] + "f")
        stems.add(lw[:-3] + "fe")
    if len(lw) > 5 and lw.endswith("ing"):
        base = lw[:-3]
        stems.add(base)
        stems.add(base + "e")
        if len(base) >= 3 and base[-1] == base[-2]:
            stems.add(base[:-1])
    if len(lw) > 4 and lw.endswith("ed"):
        base = lw[:-2]
        stems.add(base)
        stems.add(lw[:-1])
        if base.endswith("i"):
            stems.add(base[:-1] + "y")
        if len(base) >= 3 and base[-1] == base[-2]:
            stems.add(base[:-1])
    if len(lw) > 4 and lw.endswith("es"):
        stems.add(lw[:-2])
        stems.add(lw[:-1])
    elif len(lw) > 3 and lw.endswith("s") and not lw.endswith("ss"):
        stems.add(lw[:-1])
    if lw.endswith("men") and len(lw) > 4:
        stems.add(lw[:-3] + "man")
    return stems


_BLACKLIST_STEM_CACHE: Dict[int, Set[str]] = {}


def _get_expanded_blacklist_en_stems(blacklist: Dict[str, Set[str]]) -> Set[str]:
    """Expand `#132` surface English words (e.g. `'chases'`, `'defeats'`) to base stems (`'chase'`).

    Bug Fix (Task 134 — Cross-Inflection Blacklist Stem Matching):
      1) Problem: `#132` `T1`/`T4` English verbs appear in 3sg present (`'chases'`) while wild
         `OmniWordPrior` or wild JSONLs may contain past/progressive forms (`'chased'`, `'chasing'`).
         Checking `_candidate_english_stems('chased') & blacklist['en_content_words']` missed
         `'chases'` because `'chase'` was only derived on the candidate side, not the blacklist side.
      2) Method: Cache the union of `_candidate_english_stems(w)` (`len >= 3`) over all words in
         `blacklist['en_content_words']` and intersect candidate stems against that expanded stem set
         whenever `check_inflection_stems=True`.
      3) Caveat: Only enable `check_inflection_stems=True` on wild corpus / `OmniWordPrior` mining;
         keep exact `#076` word matching (`check_inflection_stems=False`) when auditing `#133`'s
         fixed lexicon.
    """
    bl_en = blacklist["en_content_words"]
    cache_key = id(bl_en)
    cached = _BLACKLIST_STEM_CACHE.get(cache_key)
    if cached is not None:
        return cached
    expanded = {
        s
        for w in bl_en
        for s in _candidate_english_stems(w)
        if len(s) >= 3 and s not in verify133.CLOSED_CLASS_EN_FUNC_WORDS
    } | set(bl_en)
    _BLACKLIST_STEM_CACHE[cache_key] = expanded
    return expanded


def is_zh_span_blacklisted(
    span: str,
    blacklist: Dict[str, Set[str]],
    check_ascii_stems: bool = False,
) -> bool:
    """Return True iff Chinese/mixed `span` overlaps `#132` Hard Blacklist (`#076` strict rule)."""
    txt = (span or "").strip()
    if not txt:
        return True
    norm = verify133._normalize_sent(txt)
    if norm in blacklist["sentences_norm"]:
        return True
    if txt in blacklist["zh_all_content"]:
        return True

    bl_en = blacklist["en_content_words"]
    bl_stems = _get_expanded_blacklist_en_stems(blacklist) if check_ascii_stems else bl_en
    for w in _EN_ALNUM_TOKEN_RE.findall(txt.lower()):
        if w in bl_en:
            return True
        if check_ascii_stems and (_candidate_english_stems(w) & bl_stems):
            return True
    for w in _EN_ALPHA_TOKEN_RE.findall(txt):
        lw = w.lower()
        if lw in bl_en:
            return True
        if check_ascii_stems and (_candidate_english_stems(lw) & bl_stems):
            return True

    for bl_item in blacklist["zh_all_content"]:
        if len(bl_item) >= 2:
            if bl_item in txt or (len(txt) >= 2 and txt in bl_item):
                return True
        elif txt == bl_item:
            return True
    return False


def is_en_span_blacklisted(
    span: str,
    blacklist: Dict[str, Set[str]],
    check_inflection_stems: bool = False,
) -> bool:
    """Return True iff English `span` overlaps any `#132` sentence or `355` blacklisted EN words."""
    txt = (span or "").strip()
    if not txt:
        return True
    if cart_mod.is_cjk_constituent(txt):
        return True
    norm = verify133._normalize_sent(txt)
    if norm in blacklist["sentences_norm"]:
        return True

    bl_en = blacklist["en_content_words"]
    tokens = set(_EN_ALNUM_TOKEN_RE.findall(txt.lower())) | {
        w.lower() for w in _EN_ALPHA_TOKEN_RE.findall(txt)
    }
    if not tokens:
        return True
    if tokens & bl_en:
        return True

    if check_inflection_stems:
        bl_stems = _get_expanded_blacklist_en_stems(blacklist)
        for tok in tokens:
            if _candidate_english_stems(tok) & bl_stems:
                return True
    return False


def _extract_texts_from_jsonl_line(raw_line: str) -> List[str]:
    line = (raw_line or "").strip()
    if not line:
        return []
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return [line]
    if not isinstance(obj, dict):
        return [str(obj)] if isinstance(obj, str) else []

    out: List[str] = []
    for k in (
        "target_text",
        "ctx_text",
        "text",
        "prompt_text",
        "prompt",
        "ans_text",
        "answer",
        "cot_text",
    ):
        val = obj.get(k)
        if isinstance(val, str) and val.strip():
            out.append(val.strip())
    for list_k in ("ans_sents", "cot_sents", "sentences"):
        val_l = obj.get(list_k)
        if isinstance(val_l, list):
            for item in val_l:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
    return out


def _resolve_existing_corpus_paths(corpus_paths: Sequence[str]) -> List[str]:
    resolved: List[str] = []
    seen: Set[str] = set()
    candidates = list(corpus_paths)
    for c_def in DEFAULT_CORPUS_CANDIDATES:
        full_c = c_def if os.path.isabs(c_def) else os.path.join(_REPO_ROOT, c_def)
        if full_c not in candidates:
            candidates.append(full_c)

    for p in candidates:
        if not p:
            continue
        cands = [p] if os.path.isabs(p) else [p, os.path.join(_REPO_ROOT, p)]
        for cp in cands:
            apath = os.path.abspath(cp)
            if apath in seen:
                continue
            try:
                if os.path.isfile(apath) and os.path.getsize(apath) > 0:
                    seen.add(apath)
                    resolved.append(apath)
                    break
            except OSError:
                continue
    return resolved


def collect_133_bilingual_concept_pairs() -> List[Dict[str, Any]]:
    """Collect `#133`'s zero-leakage training bilingual constituent pairs with concept group IDs."""
    pairs: List[Dict[str, Any]] = []
    gid = 0
    for zh_np, en_np, _ in verify133.TRAIN_ENTITY_BANK:
        pairs.append({"zh": zh_np, "en": en_np, "group_id": gid, "kind": "entity"})
        gid += 1
    for vz, v3s, vpast, vpp in verify133.TRAIN_TRANSITIVE_VERBS:
        pairs.append({"zh": vz, "en": v3s, "group_id": gid, "kind": "verb_3sg"})
        pairs.append({"zh": f"{vz}了", "en": vpp, "group_id": gid, "kind": "verb_vpp"})
        if vpast != vpp and vpast != v3s:
            pairs.append({"zh": vz, "en": vpast, "group_id": gid, "kind": "verb_past"})
        gid += 1
    for vz, oz, v3s, vinf, oe in verify133.TRAIN_STATE_PREDICATES:
        pairs.append({"zh": vz, "en": v3s, "group_id": gid, "kind": "state_verb"})
        if vinf != v3s:
            pairs.append({"zh": vz, "en": vinf, "group_id": gid, "kind": "state_verb_inf"})
        gid += 1
        pairs.append({"zh": oz, "en": oe, "group_id": gid, "kind": "state_obj"})
        gid += 1
    for vz, oz, _pre, adj_e, _br, oe in verify133.TRAIN_COPULAR_STATES:
        pairs.append({"zh": vz, "en": adj_e, "group_id": gid, "kind": "copular_adj"})
        gid += 1
        pairs.append({"zh": oz, "en": oe, "group_id": gid, "kind": "copular_obj"})
        gid += 1
    return pairs


def _clean_candidate_zh_span(raw: str) -> str:
    s = (raw or "").strip()
    s = s.strip(ZH_EDGE_STRIP_CHARS + " \t\r\n-_:：·•")
    return s.strip()


def mine_wild_zh_constituents(
    corpus_paths: Sequence[str],
    blacklist: Dict[str, Set[str]],
    target_count: int = 5200,
    min_chars: int = 2,
    max_chars: int = 14,
    include_133_concepts: bool = True,
) -> Dict[str, Any]:
    """Mine `~4,000-6,000` unique short Chinese constituents (`2..14` chars) with `0` `#132` leakage."""
    seen: Set[str] = set()
    train133_spans: List[str] = []
    wild_spans: List[str] = []
    n_rejected_blacklist = 0

    if include_133_concepts:
        for rec in collect_133_bilingual_concept_pairs():
            z = rec["zh"].strip()
            if z and z not in seen:
                if is_zh_span_blacklisted(z, blacklist, check_ascii_stems=False):
                    n_rejected_blacklist += 1
                    continue
                seen.add(z)
                train133_spans.append(z)

    resolved_files = _resolve_existing_corpus_paths(corpus_paths)
    bl_sents = blacklist["sentences_norm"]

    def _try_accept_zh(cand_raw: str) -> None:
        nonlocal n_rejected_blacklist
        if len(seen) >= int(target_count):
            return
        cand = _clean_candidate_zh_span(cand_raw)
        if not (int(min_chars) <= len(cand) <= int(max_chars)):
            return
        if cand in seen or cand in verify133.CLOSED_CLASS_ZH_GRAMMAR_TOKENS:
            return
        if not cart_mod.is_cjk_constituent(cand):
            return
        n_cjk = sum(1 for ch in cand if "\u4e00" <= ch <= "\u9fff")
        has_ascii = bool(_EN_ALPHA_TOKEN_RE.search(cand))
        if n_cjk < 2 and not (n_cjk >= 1 and has_ascii):
            return
        if _REPEAT_CHAR_JUNK_RE.search(cand):
            return
        if is_zh_span_blacklisted(cand, blacklist, check_ascii_stems=True):
            n_rejected_blacklist += 1
            return
        seen.add(cand)
        wild_spans.append(cand)

    for fpath in resolved_files:
        if len(seen) >= int(target_count):
            break
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                for raw_line in f:
                    if len(seen) >= int(target_count):
                        break
                    for txt in _extract_texts_from_jsonl_line(raw_line):
                        if verify133._normalize_sent(txt) in bl_sents:
                            n_rejected_blacklist += 1
                            continue
                        for clause in _PUNCT_CLAUSE_SPLIT_RE.split(txt):
                            clause = clause.strip()
                            if not clause:
                                continue
                            if verify133._normalize_sent(clause) in bl_sents:
                                n_rejected_blacklist += 1
                                continue
                            if int(min_chars) <= len(clause) <= int(max_chars):
                                _try_accept_zh(clause)
                            for sub in _ZH_SUBPHRASE_SPLIT_RE.split(clause):
                                _try_accept_zh(sub)
        except OSError:
            continue

    all_spans = train133_spans + wild_spans
    return {
        "all_spans": all_spans,
        "train133_spans": train133_spans,
        "wild_spans": wild_spans,
        "rejected_blacklist_count": int(n_rejected_blacklist),
        "sources_used": resolved_files,
    }


def mine_wild_en_constituents(
    cartridge: AlphaBPECartridge,
    corpus_paths: Sequence[str],
    blacklist: Dict[str, Set[str]],
    target_multipiece_words: int = 4500,
    target_atomic_words: int = 1000,
    target_phrases: int = 1500,
    include_133_concepts: bool = True,
) -> Dict[str, Any]:
    """Mine `~5,000-8,000` unique English words & 2-3 word phrases with `0` `#132` leakage."""
    seen_lower: Set[str] = set()
    train133_spans: List[str] = []
    multipiece_words: List[str] = []
    atomic_words: List[str] = []
    multiword_phrases: List[str] = []
    n_rejected_blacklist = 0

    def _add_unique(span: str, bucket: List[str], check_stems: bool) -> bool:
        nonlocal n_rejected_blacklist
        s = " ".join((span or "").strip().split())
        if not s:
            return False
        low = s.lower()
        if low in seen_lower:
            return False
        if is_en_span_blacklisted(s, blacklist, check_inflection_stems=check_stems):
            n_rejected_blacklist += 1
            return False
        seen_lower.add(low)
        bucket.append(s)
        return True

    if include_133_concepts:
        for rec in collect_133_bilingual_concept_pairs():
            _add_unique(rec["en"], train133_spans, check_stems=False)

    # 1. Sample ~4,500 multi-piece & inflected words + ~1,000 atomic 1-piece words from OmniWordPrior
    prior = cartridge.prior
    if prior is not None:
        rich_multi_cands: List[str] = []
        other_multi_cands: List[str] = []
        atomic_cands: List[str] = []

        for w in prior.words:
            lw = (w or "").strip().lower()
            if not (3 <= len(lw) <= 22 and lw.isascii() and lw.isalpha()):
                continue
            if lw in EN_MINER_STOPWORDS or _REPEAT_CHAR_JUNK_RE.search(lw):
                continue
            if lw in seen_lower:
                continue
            if is_en_span_blacklisted(lw, blacklist, check_inflection_stems=True):
                n_rejected_blacklist += 1
                continue
            n_p = len(cartridge._encode_lower_word(lw))
            if n_p == 1:
                if len(atomic_cands) < int(target_atomic_words):
                    atomic_cands.append(lw)
            else:
                has_morph = any(
                    len(lw) > len(sfx) + 2 and lw.endswith(sfx) for sfx in RICH_MORPH_SUFFIXES
                )
                if has_morph:
                    rich_multi_cands.append(lw)
                else:
                    other_multi_cands.append(lw)
            if (
                len(rich_multi_cands) >= int(target_multipiece_words)
                and len(atomic_cands) >= int(target_atomic_words)
            ):
                break

        for w in (rich_multi_cands + other_multi_cands)[: int(target_multipiece_words)]:
            _add_unique(w, multipiece_words, check_stems=True)
        for w in atomic_cands[: int(target_atomic_words)]:
            _add_unique(w, atomic_words, check_stems=True)

    # 2. Mine ~1,500 short 2-3 word English NPs/VPs from wild corpora (+ top up from OmniWordPrior bigrams)
    resolved_files = _resolve_existing_corpus_paths(corpus_paths)
    bl_sents = blacklist["sentences_norm"]

    for fpath in resolved_files:
        if len(multiword_phrases) >= int(target_phrases):
            break
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                for raw_line in f:
                    if len(multiword_phrases) >= int(target_phrases):
                        break
                    for txt in _extract_texts_from_jsonl_line(raw_line):
                        if verify133._normalize_sent(txt) in bl_sents:
                            n_rejected_blacklist += 1
                            continue
                        if cart_mod.is_cjk_constituent(txt):
                            continue
                        for clause in _PUNCT_CLAUSE_SPLIT_RE.split(txt):
                            clause = clause.strip()
                            if not clause or cart_mod.is_cjk_constituent(clause):
                                continue
                            if verify133._normalize_sent(clause) in bl_sents:
                                n_rejected_blacklist += 1
                                continue
                            for chunk in _EN_PHRASE_BOUNDARY_RE.split(clause):
                                words = [
                                    tok
                                    for tok in _EN_ALPHA_TOKEN_RE.findall(chunk)
                                    if len(tok) >= 3
                                    and tok.lower() not in EN_MINER_STOPWORDS
                                    and not _REPEAT_CHAR_JUNK_RE.search(tok.lower())
                                ]
                                if 2 <= len(words) <= 3:
                                    _add_unique(
                                        " ".join(words),
                                        multiword_phrases,
                                        check_stems=True,
                                    )
                                elif len(words) > 3:
                                    _add_unique(
                                        " ".join(words[:2]),
                                        multiword_phrases,
                                        check_stems=True,
                                    )
                                if len(multiword_phrases) >= int(target_phrases):
                                    break
        except OSError:
            continue

    # Top up remaining 2-word content NPs/VPs from attested high-frequency OmniWordPrior bigrams
    if prior is not None and len(multiword_phrases) < int(target_phrases):
        for l_id, r_id in zip(prior.big_left, prior.big_right):
            if len(multiword_phrases) >= int(target_phrases):
                break
            if not (0 <= l_id < len(prior.words) and 0 <= r_id < len(prior.words)):
                continue
            w1 = prior.words[l_id].lower()
            w2 = prior.words[r_id].lower()
            if w1 == w2:
                continue
            if not (3 <= len(w1) <= 18 and 3 <= len(w2) <= 18 and w1.isalpha() and w2.isalpha()):
                continue
            if w1 in EN_MINER_STOPWORDS or w2 in EN_MINER_STOPWORDS:
                continue
            if _REPEAT_CHAR_JUNK_RE.search(w1) or _REPEAT_CHAR_JUNK_RE.search(w2):
                continue
            _add_unique(f"{w1} {w2}", multiword_phrases, check_stems=True)

    all_spans = train133_spans + multipiece_words + atomic_words + multiword_phrases
    return {
        "all_spans": all_spans,
        "train133_spans": train133_spans,
        "wild_multipiece_words": multipiece_words,
        "wild_atomic_words": atomic_words,
        "wild_phrases": multiword_phrases,
        "rejected_blacklist_count": int(n_rejected_blacklist),
        "sources_used": resolved_files,
    }


def audit_stage2a_distillation_bank(
    zh_spans: Sequence[str],
    en_spans: Sequence[str],
    blacklist: Dict[str, Set[str]],
) -> Dict[str, Any]:
    """Assert strict `0` overlap between ALL Stage 2A mined ZH/EN spans and `#132` Hard Blacklist."""
    zh_leaks: List[str] = []
    for sp in zh_spans:
        if is_zh_span_blacklisted(sp, blacklist, check_ascii_stems=False):
            zh_leaks.append(sp)

    en_leaks: List[str] = []
    for sp in en_spans:
        if is_en_span_blacklisted(sp, blacklist, check_inflection_stems=False):
            en_leaks.append(sp)

    passed = len(zh_leaks) == 0 and len(en_leaks) == 0
    if not passed:
        raise AssertionError(
            f"STAGE-2A ZERO-LEAKAGE VIOLATION (#076): zh_leaks={zh_leaks[:8]}, en_leaks={en_leaks[:8]}"
        )

    return {
        "passed": True,
        "num_zh_spans": len(zh_spans),
        "num_en_spans": len(en_spans),
        "blacklist_sentence_count": len(blacklist["sentences_norm"]),
        "blacklist_zh_content_count": len(blacklist["zh_all_content"]),
        "blacklist_en_word_count": len(blacklist["en_content_words"]),
        "zh_leaks": zh_leaks,
        "en_leaks": en_leaks,
    }


def build_stage2a_distillation_bank(
    cartridge: AlphaBPECartridge,
    blacklist: Dict[str, Set[str]],
    corpus_paths: Sequence[str] = (DEFAULT_PLANB_CORPUS_PATH, DEFAULT_COT_CORPUS_PATH),
    target_zh_spans: int = 5200,
    target_en_multipiece: int = 4500,
    target_en_atomic: int = 1000,
    target_en_phrases: int = 1500,
    include_133_concepts: bool = True,
) -> Dict[str, Any]:
    """Build and audit the complete Stage 2A bilingual constituent distillation bank."""
    zh_mined = mine_wild_zh_constituents(
        corpus_paths=corpus_paths,
        blacklist=blacklist,
        target_count=target_zh_spans,
        include_133_concepts=include_133_concepts,
    )
    en_mined = mine_wild_en_constituents(
        cartridge=cartridge,
        corpus_paths=corpus_paths,
        blacklist=blacklist,
        target_multipiece_words=target_en_multipiece,
        target_atomic_words=target_en_atomic,
        target_phrases=target_en_phrases,
        include_133_concepts=include_133_concepts,
    )
    pairs_133 = collect_133_bilingual_concept_pairs()
    bank_audit = audit_stage2a_distillation_bank(
        zh_spans=zh_mined["all_spans"],
        en_spans=en_mined["all_spans"],
        blacklist=blacklist,
    )
    return {
        "zh_mined": zh_mined,
        "en_mined": en_mined,
        "pairs_133": pairs_133,
        "audit": bank_audit,
    }


# ---------------------------------------------------------------------------
# 2. Fast Offline SONAR_200 Caching (`sonar_stage2a_cache.pt`)
# ---------------------------------------------------------------------------


def _compute_cache_fingerprint(
    pieces: Sequence[str],
    zh_spans: Sequence[str],
    en_spans: Sequence[str],
    sonar_model_desc: str,
) -> str:
    """Compute SHA-256 cache fingerprint including `SonarConceptBasis` centering schema version.

    Bug Fix 1b (Task 134 Rework — Cache Invalidation on Per-Language Centering Upgrade):
      1) Problem Solved: Reusing a stale `sonar_stage2a_cache.pt` built under v1 shared-midpoint
         centering would reload `zh_sonar_64` / `en_sonar_64` / `piece_sonar_256` contaminated by
         antipodal `+Delta / -Delta` language-ID offsets (`paired133_proj64_sonar_cos = 0.1058`).
      2) Resolution Logic: Include `CACHE_BASIS_VERSION_TAG = "|basis_v2_per_lang_center|"` in the
         fingerprint hash so v1 caches automatically miss and rebuild cleanly with `is_zh` routing.
      3) Subsequent Development Caveats: Bump `CACHE_BASIS_VERSION_TAG` whenever `SonarConceptBasis`
         projection math changes.
    """
    h = hashlib.sha256()
    h.update(sonar_model_desc.encode("utf-8"))
    h.update(CACHE_BASIS_VERSION_TAG.encode("utf-8"))
    h.update(f"|P={len(pieces)}|Z={len(zh_spans)}|E={len(en_spans)}|".encode("utf-8"))
    for lst in (pieces, zh_spans, en_spans):
        h.update("\n".join(lst).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


@torch.no_grad()
def _batch_encode_sonar_unit(
    teacher: Any,
    texts: Sequence[str],
    src_lang: str,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    if not texts:
        return torch.zeros((0, int(teacher.hidden_size)), dtype=torch.float32)
    teacher.src_lang = str(src_lang)
    chunks: List[torch.Tensor] = []
    for s in range(0, len(texts), int(batch_size)):
        e = min(s + int(batch_size), len(texts))
        e_sonar, _seq, _mask = teacher.encode_texts(texts[s:e], device=device)
        # Clone out of `@torch.inference_mode()` so cached tensors support downstream autograd safely
        unit_cpu = F.normalize(e_sonar.detach().float().cpu().clone(), p=2, dim=-1, eps=1e-8)
        chunks.append(unit_cpu)
    return torch.cat(chunks, dim=0)


def _free_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_or_load_sonar_stage2a_cache(
    cartridge: AlphaBPECartridge,
    bank: Dict[str, Any],
    device: torch.device,
    cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
    sonar_model: str = DEFAULT_SONAR_MODEL,
    sonar_teacher: Optional[Any] = None,
    batch_size: int = 256,
    rebuild_cache: bool = False,
    local_files_only: bool = True,
) -> Dict[str, Any]:
    """Encode BPE pieces + wild EN/ZH spans with `SONAR_200`, fit `SonarConceptBasis`, cache & free GPU."""
    t0 = time.time()
    zh_spans: List[str] = list(bank["zh_mined"]["all_spans"])
    en_spans: List[str] = list(bank["en_mined"]["all_spans"])
    pairs_133: List[Dict[str, Any]] = list(bank["pairs_133"])

    teacher_desc = (
        f"injected:{type(sonar_teacher).__name__}:{sonar_teacher.hidden_size}"
        if sonar_teacher is not None
        else f"hf:{sonar_model}"
    )
    fingerprint = _compute_cache_fingerprint(cartridge.pieces, zh_spans, en_spans, teacher_desc)

    cache_path: Optional[str] = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, CACHE_FILENAME)
        if not rebuild_cache and os.path.isfile(cache_path):
            try:
                loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
                if isinstance(loaded, dict) and loaded.get("fingerprint") == fingerprint:
                    loaded["cache_hit"] = True
                    loaded["cache_path"] = cache_path
                    loaded["elapsed_sec"] = float(time.time() - t0)
                    return loaded
            except Exception:
                pass

    owns_teacher = sonar_teacher is None
    if owns_teacher:
        sonar_dtype = (
            torch.bfloat16
            if device.type == "cuda"
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        teacher = FrozenSonarOnlineTeacherCUDA(
            model_name_or_path=sonar_model,
            src_lang="eng_Latn",
            dtype=sonar_dtype,
            local_files_only=local_files_only,
        ).to(device)
    else:
        teacher = sonar_teacher.to(device)
    teacher.eval()

    try:
        d_sonar = int(teacher.hidden_size)
        pieces_sonar = _batch_encode_sonar_unit(
            teacher, cartridge.pieces, src_lang="eng_Latn", device=device, batch_size=batch_size
        )
        en_sonar = _batch_encode_sonar_unit(
            teacher, en_spans, src_lang="eng_Latn", device=device, batch_size=batch_size
        )
        zh_sonar = _batch_encode_sonar_unit(
            teacher, zh_spans, src_lang="zho_Hans", device=device, batch_size=batch_size
        )
    finally:
        if owns_teacher:
            del teacher
            _free_device_cache(device)

    basis = cart_mod.SonarConceptBasis(
        d_sonar=d_sonar,
        basis_dim=cart_mod.SONAR_BASIS_DIM_256,
        concept_dim=cart_mod.CONCEPT_DIM_64,
    )
    basis_telemetry = basis.fit(zh_sonar=zh_sonar, en_sonar=en_sonar)

    piece_proj_256 = basis.project_256(pieces_sonar, is_zh=False).detach().cpu().clone()
    piece_table_256 = torch.zeros(
        (cartridge.n_pieces + 1, cart_mod.SONAR_BASIS_DIM_256), dtype=torch.float32
    )
    piece_table_256[1:] = piece_proj_256

    zh_sonar_64 = basis.project_64(zh_sonar, is_zh=True).detach().cpu().clone()
    en_sonar_64 = basis.project_64(en_sonar, is_zh=False).detach().cpu().clone()

    zh_str_to_idx = {s: i for i, s in enumerate(zh_spans)}
    en_str_to_idx = {s: i for i, s in enumerate(en_spans)}

    pair_zh_idx: List[int] = []
    pair_en_idx: List[int] = []
    pair_gids: List[int] = []
    for rec in pairs_133:
        zi = zh_str_to_idx.get(rec["zh"])
        ei = en_str_to_idx.get(rec["en"])
        if zi is not None and ei is not None:
            pair_zh_idx.append(zi)
            pair_en_idx.append(ei)
            pair_gids.append(int(rec["group_id"]))

    if pair_zh_idx:
        pz_idx_t = torch.tensor(pair_zh_idx, dtype=torch.long)
        pe_idx_t = torch.tensor(pair_en_idx, dtype=torch.long)
        raw_pair_cos = float((zh_sonar[pz_idx_t] * en_sonar[pe_idx_t]).sum(dim=-1).mean().item())
        proj64_pair_cos = float(
            (zh_sonar_64[pz_idx_t] * en_sonar_64[pe_idx_t]).sum(dim=-1).mean().item()
        )
    else:
        raw_pair_cos = 0.0
        proj64_pair_cos = 0.0

    payload: Dict[str, Any] = {
        "fingerprint": fingerprint,
        "basis_version": CACHE_BASIS_VERSION_TAG,
        "teacher_desc": teacher_desc,
        "d_sonar": d_sonar,
        "basis_state_dict": {k: v.cpu().clone() for k, v in basis.state_dict().items()},
        "basis_telemetry": {
            **basis_telemetry,
            "paired133_raw_sonar_cos": raw_pair_cos,
            "paired133_proj64_sonar_cos": proj64_pair_cos,
        },
        "piece_sonar_256": piece_table_256,
        "zh_spans": zh_spans,
        "zh_sonar_64": zh_sonar_64,
        "n_zh_train133": len(bank["zh_mined"]["train133_spans"]),
        "en_spans": en_spans,
        "en_sonar_64": en_sonar_64,
        "n_en_train133": len(bank["en_mined"]["train133_spans"]),
        "pair_zh_indices": pair_zh_idx,
        "pair_en_indices": pair_en_idx,
        "pair_group_ids": pair_gids,
        "cache_hit": False,
        "cache_path": cache_path or "in_memory",
        "elapsed_sec": float(time.time() - t0),
    }

    if cache_path:
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)

    return payload


# ---------------------------------------------------------------------------
# 3. Stage 2A Concept Head Distillation & Built-In Retrospective Check 1
# ---------------------------------------------------------------------------


def symmetric_infonce_loss(
    pred_64: torch.Tensor,
    target_64: torch.Tensor,
    tau: float = 0.07,
) -> torch.Tensor:
    """In-batch symmetric InfoNCE loss between unit-normalized `pred_64` and `target_64`."""
    n = pred_64.size(0)
    if n <= 1:
        return pred_64.new_tensor(0.0)
    logits = torch.matmul(pred_64.float(), target_64.float().t()) / float(tau)
    labels = torch.arange(n, device=pred_64.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def symmetric_multipos_paired_infonce(
    zh_64: torch.Tensor,
    en_64: torch.Tensor,
    group_ids: torch.Tensor,
    tau: float = 0.07,
) -> torch.Tensor:
    """Cross-lingual symmetric InfoNCE supporting multi-inflection concept groups (`ask/asked`)."""
    n = zh_64.size(0)
    if n <= 1:
        return zh_64.new_tensor(0.0)
    same_grp = group_ids.unsqueeze(1) == group_ids.unsqueeze(0)  # (N, N)
    neg_mask = ~same_grp
    valid_rows = same_grp.any(dim=-1) & neg_mask.any(dim=-1)
    if not bool(valid_rows.any()):
        return zh_64.new_tensor(0.0)

    def _dir_loss(sim_mat: torch.Tensor) -> torch.Tensor:
        logits = sim_mat / float(tau)
        neg_exp = torch.exp(logits.masked_fill(~neg_mask, -1e9)).sum(dim=-1, keepdim=True)
        log_denom = torch.log(torch.exp(logits) + neg_exp + 1e-12)
        nll = -(logits - log_denom)
        pos_f = same_grp.float()
        row_l = (nll * pos_f).sum(dim=-1) / pos_f.sum(dim=-1).clamp(min=1.0)
        return row_l[valid_rows].mean()

    sim_ze = torch.matmul(zh_64.float(), en_64.float().t())
    return 0.5 * (_dir_loss(sim_ze) + _dir_loss(sim_ze.t()))


@torch.no_grad()
def _precompute_p1_features_for_texts(
    texts: Sequence[str],
    backbone: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    device: torch.device,
    max_span_len: int = 32,
    batch_size: int = 256,
) -> Dict[str, torch.Tensor]:
    pad_id = int(backbone.pad_token_id)
    vocab_size = int(backbone.vocab_size)
    if not texts:
        return {
            "z_god": torch.zeros((0, backbone.z_dim), dtype=torch.float32),
            "feat_zh": torch.zeros((0, backbone.z_dim + 2 * backbone.d_model), dtype=torch.float32),
            "feat_en_summary": torch.zeros(
                (0, backbone.z_dim + backbone.d_model), dtype=torch.float32
            ),
        }

    seqs = [
        verify133.encode_ug_text_ids(
            t, tokenizer, vocab_size=vocab_size, pad_id=pad_id, max_len=max_span_len
        )
        for t in texts
    ]
    ids_cpu, _ = pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)
    nb = device.type == "cuda"

    zgod_list: List[torch.Tensor] = []
    fzh_list: List[torch.Tensor] = []
    fen_list: List[torch.Tensor] = []

    for s in range(0, len(texts), int(batch_size)):
        e = min(s + int(batch_size), len(texts))
        b_ids = ids_cpu[s:e].to(device=device, non_blocking=nb)
        b_mask = (b_ids != pad_id).float()
        feats = cart_mod.extract_frozen_p1v3_span_features(backbone, b_ids, b_mask)
        zgod_list.append(feats["z_god"].detach().cpu())
        fzh_list.append(feats["feat_zh"].detach().cpu())
        fen_list.append(feats["feat_en_summary"].detach().cpu())

    return {
        "z_god": torch.cat(zgod_list, dim=0),
        "feat_zh": torch.cat(fzh_list, dim=0),
        "feat_en_summary": torch.cat(fen_list, dim=0),
    }


def _extract_132_t1_isolated_pairs() -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Extract zero-shot `#132` `T1` isolated `(zh, en)` entity pairs (`48`) and verb pairs (`24`)."""
    entity_pairs: List[Tuple[str, str]] = []
    verb_pairs: List[Tuple[str, str]] = []

    for fam in probe132.T1_XLING_ROLE_FAMILIES:
        v_zh = fam["verb_zh"]
        v_en = fam["verb_en"]
        verb_pairs.append((v_zh, v_en))

        zh_parts = fam["Z_AB"].rstrip("。").split(v_zh)
        e_body = fam["E_AB"].rstrip(".")
        en_parts = e_body.split(f" {v_en} ")
        if len(zh_parts) == 2 and len(en_parts) == 2:
            for zp, ep in zip(zh_parts, en_parts):
                ep_clean = verify133._LEADING_EN_DET_RE.sub("", ep.strip()).strip()
                entity_pairs.append((zp.strip(), ep_clean))

    return entity_pairs, verb_pairs


def _retrieval_top1_and_cos(src_64: torch.Tensor, tgt_64: torch.Tensor) -> Tuple[float, float]:
    if src_64.size(0) == 0:
        return 0.0, 0.0
    su = F.normalize(src_64.detach().float().cpu(), p=2, dim=-1, eps=1e-8)
    tu = F.normalize(tgt_64.detach().float().cpu(), p=2, dim=-1, eps=1e-8)
    mean_cos = float((su * tu).sum(dim=-1).mean().item())
    sim = su @ tu.t()
    preds = sim.argmax(dim=-1)
    gold = torch.arange(su.size(0), dtype=torch.long)
    r1 = float((preds == gold).float().mean().item())
    return mean_cos, r1


@torch.no_grad()
def evaluate_before_vs_after_concept_alignment(
    backbone: HolographicCharEncoderV3CUDA,
    concept_head: cart_mod.MountableBilingualConceptHead,
    tokenizer: Any,
    device: torch.device,
    blacklist: Dict[str, Set[str]],
    wild_corpus_path: Optional[str] = DEFAULT_PLANB_CORPUS_PATH,
) -> Dict[str, Any]:
    """Compare `#133` frozen `P1 v3` PCA-64 BEFORE vs `#134` `MountableBilingualConceptHead` AFTER
    on zero-shot `#132` `T1` isolated entities/verbs and `#133` 32 transitive verbs.
    """
    ref_ug = ug_mod.P1UGRoleFrameEncoder(backbone=backbone, unfreeze_top_layers=0, d_rel=64).to(
        device
    )
    ref_cal = verify133.calibrate_ug_from_training_lexicon(
        ref_ug,
        tokenizer=tokenizer,
        device=device,
        blacklist=blacklist,
        wild_corpus_path=wild_corpus_path,
    )
    ref_ug.eval()
    concept_head.eval()

    def _embed_before_and_after(
        texts: Sequence[str], is_zh: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p1_f = _precompute_p1_features_for_texts(texts, backbone, tokenizer, device)
        is_zh_mask = torch.full((len(texts),), bool(is_zh), device=device, dtype=torch.bool)
        before_64 = (
            ref_ug.role_frame_pooler.project_isolated_span_zgod(
                p1_f["z_god"].to(device), is_zh_mask
            )
            .detach()
            .cpu()
        )
        p1_dev = {k: v.to(device) for k, v in p1_f.items()}
        after_64 = concept_head.forward_constituents(texts, p1_dev).detach().cpu()
        return before_64, after_64

    t1_ent_pairs, t1_verb_pairs = _extract_132_t1_isolated_pairs()
    uniq_ent_pairs = list(dict.fromkeys(t1_ent_pairs))
    uniq_verb_pairs = list(dict.fromkeys(t1_verb_pairs))

    ez_b, ez_a = _embed_before_and_after([z for z, _ in uniq_ent_pairs], is_zh=True)
    ee_b, ee_a = _embed_before_and_after([e for _, e in uniq_ent_pairs], is_zh=False)
    vz_b, vz_a = _embed_before_and_after([z for z, _ in uniq_verb_pairs], is_zh=True)
    ve_b, ve_a = _embed_before_and_after([e for _, e in uniq_verb_pairs], is_zh=False)

    ent_cos_b, ent_r1_b = _retrieval_top1_and_cos(ez_b, ee_b)
    ent_cos_a, ent_r1_a = _retrieval_top1_and_cos(ez_a, ee_a)
    v1_cos_b, v1_r1_b = _retrieval_top1_and_cos(vz_b, ve_b)
    v1_cos_a, v1_r1_a = _retrieval_top1_and_cos(vz_a, ve_a)

    all_z_b = torch.cat([ez_b, vz_b], dim=0)
    all_e_b = torch.cat([ee_b, ve_b], dim=0)
    all_z_a = torch.cat([ez_a, vz_a], dim=0)
    all_e_a = torch.cat([ee_a, ve_a], dim=0)
    all_cos_b, all_r1_b = _retrieval_top1_and_cos(all_z_b, all_e_b)
    all_cos_a, all_r1_a = _retrieval_top1_and_cos(all_z_a, all_e_a)

    v133_zh = [vz for vz, _, _, _ in verify133.TRAIN_TRANSITIVE_VERBS]
    v133_3sg = [v3 for _, v3, _, _ in verify133.TRAIN_TRANSITIVE_VERBS]
    v133_vpp = [vp for _, _, _, vp in verify133.TRAIN_TRANSITIVE_VERBS]

    z32_b, z32_a = _embed_before_and_after(v133_zh, is_zh=True)
    e3s_b, e3s_a = _embed_before_and_after(v133_3sg, is_zh=False)
    epp_b, epp_a = _embed_before_and_after(v133_vpp, is_zh=False)

    v32_3sg_cos_b, v32_3sg_r1_b = _retrieval_top1_and_cos(z32_b, e3s_b)
    v32_3sg_cos_a, v32_3sg_r1_a = _retrieval_top1_and_cos(z32_a, e3s_a)
    v32_vpp_cos_b, v32_vpp_r1_b = _retrieval_top1_and_cos(z32_b, epp_b)
    v32_vpp_cos_a, v32_vpp_r1_a = _retrieval_top1_and_cos(z32_a, epp_a)

    del ref_ug
    return {
        "ref_133_raw_centered_pair_cos": float(ref_cal["raw_centered_span_pair_cos"]),
        "ref_133_pca64_pair_cos": float(ref_cal["projected_64d_span_pair_cos"]),
        "zeroshot_132_t1_entities": {
            "num_pairs": len(uniq_ent_pairs),
            "before_cos": ent_cos_b,
            "after_cos": ent_cos_a,
            "before_top1_r1": ent_r1_b,
            "after_top1_r1": ent_r1_a,
        },
        "zeroshot_132_t1_verbs": {
            "num_pairs": len(uniq_verb_pairs),
            "before_cos": v1_cos_b,
            "after_cos": v1_cos_a,
            "before_top1_r1": v1_r1_b,
            "after_top1_r1": v1_r1_a,
        },
        "zeroshot_132_t1_all": {
            "num_pairs": len(uniq_ent_pairs) + len(uniq_verb_pairs),
            "before_cos": all_cos_b,
            "after_cos": all_cos_a,
            "before_top1_r1": all_r1_b,
            "after_top1_r1": all_r1_a,
        },
        "verbs_133_32way_zh_to_en3sg": {
            "before_cos": v32_3sg_cos_b,
            "after_cos": v32_3sg_cos_a,
            "before_top1_r1": v32_3sg_r1_b,
            "after_top1_r1": v32_3sg_r1_a,
        },
        "verbs_133_32way_zh_to_envpp": {
            "before_cos": v32_vpp_cos_b,
            "after_cos": v32_vpp_cos_a,
            "before_top1_r1": v32_vpp_r1_b,
            "after_top1_r1": v32_vpp_r1_a,
        },
    }


def distill_stage2a_concept_head(
    backbone: HolographicCharEncoderV3CUDA,
    cartridge: AlphaBPECartridge,
    sonar_cache: Dict[str, Any],
    tokenizer: Any,
    device: torch.device,
    distill_steps: int = 600,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    ridge_lambda: float = 50.0,
    infonce_tau: float = 0.07,
    d_comp: int = 256,
    zh_hidden_dim: int = 512,
    heldout_frac: float = 0.10,
    seed: int = 134,
    log_every: int = 150,
) -> Tuple[cart_mod.MountableBilingualConceptHead, Dict[str, Any]]:
    """Fit FP64 Ridge init + distill `MountableBilingualConceptHead` on cached `SONAR_200` targets."""
    t0 = time.time()
    backbone.eval()

    concept_head = cart_mod.MountableBilingualConceptHead(
        cartridge=cartridge,
        piece_sonar_256=sonar_cache["piece_sonar_256"],
        d_model=int(backbone.d_model),
        z_span_dim=int(backbone.z_dim),
        d_comp=int(d_comp),
        zh_hidden_dim=int(zh_hidden_dim),
    ).to(device)

    zh_spans: List[str] = sonar_cache["zh_spans"]
    en_spans: List[str] = sonar_cache["en_spans"]
    zh_targets_64: torch.Tensor = sonar_cache["zh_sonar_64"]  # (N_zh, 64) CPU
    en_targets_64: torch.Tensor = sonar_cache["en_sonar_64"]  # (N_en, 64) CPU
    n_zh_133 = int(sonar_cache.get("n_zh_train133", 0))
    n_en_133 = int(sonar_cache.get("n_en_train133", 0))

    zh_p1 = _precompute_p1_features_for_texts(zh_spans, backbone, tokenizer, device)
    en_p1 = _precompute_p1_features_for_texts(en_spans, backbone, tokenizer, device)
    zh_ascii_64, zh_has_ascii = concept_head.extract_embedded_ascii_bpe_64(
        zh_spans, device=torch.device("cpu")
    )
    en_bpe_all = concept_head.tokenize_en_spans_to_bpe(en_spans, device=torch.device("cpu"))

    rng = random.Random(seed + 1340)
    wild_zh_indices = list(range(n_zh_133, len(zh_spans)))
    rng.shuffle(wild_zh_indices)
    n_val_zh = (
        max(1, int(round(len(wild_zh_indices) * float(heldout_frac))))
        if len(wild_zh_indices) >= 5
        else 0
    )
    val_zh_idx = sorted(wild_zh_indices[:n_val_zh])
    train_zh_idx = list(range(0, n_zh_133)) + sorted(wild_zh_indices[n_val_zh:])
    if not train_zh_idx:
        train_zh_idx = list(range(len(zh_spans)))

    is_atomic_cpu = en_bpe_all["is_single_atomic_piece"]
    wild_en_multi_indices = [
        idx for idx in range(n_en_133, len(en_spans)) if not bool(is_atomic_cpu[idx].item())
    ]
    rng.shuffle(wild_en_multi_indices)
    n_val_en = (
        max(1, int(round(len(wild_en_multi_indices) * float(heldout_frac))))
        if len(wild_en_multi_indices) >= 5
        else 0
    )
    val_en_multi_idx = sorted(wild_en_multi_indices[:n_val_en])
    val_en_set = set(val_en_multi_idx)
    train_en_multi_idx = [
        idx
        for idx in range(len(en_spans))
        if (idx not in val_en_set) and (not bool(is_atomic_cpu[idx].item()))
    ]
    atomic_en_idx = [idx for idx in range(len(en_spans)) if bool(is_atomic_cpu[idx].item())]

    tr_zh_t = torch.tensor(train_zh_idx, dtype=torch.long)
    ridge_stats = concept_head.zh_adapter.fit_ridge_init(
        X_zh=zh_p1["feat_zh"][tr_zh_t],
        Y_sonar_64=zh_targets_64[tr_zh_t],
        lam=float(ridge_lambda),
    )

    def _eval_zh_subset(idxs: Sequence[int]) -> Tuple[float, float]:
        if not idxs:
            return 0.0, 0.0
        it = torch.tensor(idxs, dtype=torch.long)
        with torch.no_grad():
            pred = (
                concept_head.forward_zh_from_features(
                    zh_p1["feat_zh"][it].to(device),
                    zh_ascii_64[it].to(device),
                    zh_has_ascii[it].to(device),
                )
                .detach()
                .cpu()
            )
        return _retrieval_top1_and_cos(pred, zh_targets_64[it])

    def _slice_en_bpe(it: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {k: v.index_select(0, it).to(device) for k, v in en_bpe_all.items()}

    def _eval_en_subset(idxs: Sequence[int]) -> Tuple[float, float, float, float]:
        if not idxs:
            return 0.0, 0.0, 0.0, 0.0
        it = torch.tensor(idxs, dtype=torch.long)
        bpe_sub = _slice_en_bpe(it)
        base_cpu = bpe_sub["c_base_64"].detach().cpu()
        with torch.no_grad():
            pred, _ = concept_head.forward_en_from_features(
                bpe_sub, en_p1["feat_en_summary"][it].to(device)
            )
        tgt = en_targets_64[it]
        b_cos, b_r1 = _retrieval_top1_and_cos(base_cpu, tgt)
        a_cos, a_r1 = _retrieval_top1_and_cos(pred.detach().cpu(), tgt)
        return b_cos, b_r1, a_cos, a_r1

    concept_head.eval()
    val_zh_cos_step0, val_zh_r1_step0 = _eval_zh_subset(val_zh_idx)
    val_en_base_cos, val_en_base_r1, _, _ = _eval_en_subset(val_en_multi_idx)

    optimizer = torch.optim.AdamW(concept_head.parameters(), lr=float(lr), weight_decay=1e-2)
    pair_zh_idx_all = torch.tensor(sonar_cache.get("pair_zh_indices", []), dtype=torch.long)
    pair_en_idx_all = torch.tensor(sonar_cache.get("pair_en_indices", []), dtype=torch.long)
    pair_gids_all = torch.tensor(sonar_cache.get("pair_group_ids", []), dtype=torch.long)
    n_pairs_133 = int(pair_zh_idx_all.numel())

    tr_en_t = torch.tensor(train_en_multi_idx, dtype=torch.long)
    history: List[Dict[str, float]] = []
    concept_head.train()

    for step in range(int(distill_steps)):
        cur_lr = _cosine_lr(step, max(1, int(distill_steps)), float(lr))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        zh_loss_val = 0.0
        en_loss_val = 0.0
        pair_loss_val = 0.0

        if tr_zh_t.numel() > 0:
            bz = min(int(batch_size), int(tr_zh_t.numel()))
            perm_z = torch.randperm(int(tr_zh_t.numel()))[:bz]
            sel_z = tr_zh_t[perm_z]
            pred_z = concept_head.forward_zh_from_features(
                zh_p1["feat_zh"][sel_z].to(device),
                zh_ascii_64[sel_z].to(device),
                zh_has_ascii[sel_z].to(device),
            )
            tgt_z = zh_targets_64[sel_z].to(device)
            l_z_cos = (1.0 - (pred_z * tgt_z).sum(dim=-1)).mean()
            l_z_nce = symmetric_infonce_loss(pred_z, tgt_z, tau=float(infonce_tau))
            l_z = l_z_cos + 0.35 * l_z_nce
            total_loss = total_loss + l_z
            zh_loss_val = float(l_z.detach().cpu().item())

        if tr_en_t.numel() > 0:
            be = min(int(batch_size), int(tr_en_t.numel()))
            perm_e = torch.randperm(int(tr_en_t.numel()))[:be]
            sel_e = tr_en_t[perm_e]
            pred_e, _ = concept_head.forward_en_from_features(
                _slice_en_bpe(sel_e),
                en_p1["feat_en_summary"][sel_e].to(device),
            )
            tgt_e = en_targets_64[sel_e].to(device)
            l_e_cos = (1.0 - (pred_e * tgt_e).sum(dim=-1)).mean()
            l_e_nce = symmetric_infonce_loss(pred_e, tgt_e, tau=float(infonce_tau))
            l_e = l_e_cos + 0.35 * l_e_nce
            total_loss = total_loss + l_e
            en_loss_val = float(l_e.detach().cpu().item())

        if n_pairs_133 > 1:
            bp = min(176, n_pairs_133)
            perm_p = torch.randperm(n_pairs_133)[:bp]
            p_zi = pair_zh_idx_all[perm_p]
            p_ei = pair_en_idx_all[perm_p]
            p_gid = pair_gids_all[perm_p].to(device)

            p_zh = concept_head.forward_zh_from_features(
                zh_p1["feat_zh"][p_zi].to(device),
                zh_ascii_64[p_zi].to(device),
                zh_has_ascii[p_zi].to(device),
            )
            p_en, _ = concept_head.forward_en_from_features(
                _slice_en_bpe(p_ei),
                en_p1["feat_en_summary"][p_ei].to(device),
            )
            tz_p = zh_targets_64[p_zi].to(device)
            te_p = en_targets_64[p_ei].to(device)
            l_p_sonar = 0.5 * (
                (1.0 - (p_zh * tz_p).sum(dim=-1)).mean()
                + (1.0 - (p_en * te_p).sum(dim=-1)).mean()
            )
            l_p_xling = symmetric_multipos_paired_infonce(
                p_zh, p_en, p_gid, tau=float(infonce_tau)
            )
            # Gentle paired-InfoNCE weight (0.12) preserves ~100% #133 32-verb R@1 while avoiding
            # #133-lexicon tilt over wild/unseen #132 zero-shot SONAR_200 targets.
            l_pair = 0.35 * l_p_sonar + 0.12 * l_p_xling
            total_loss = total_loss + l_pair
            pair_loss_val = float(l_pair.detach().cpu().item())

        if total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(concept_head.parameters(), max_norm=1.0)
            optimizer.step()

        if (
            step == 0
            or (step + 1) == int(distill_steps)
            or (log_every > 0 and (step + 1) % int(log_every) == 0)
        ):
            rec = {
                "step": step + 1,
                "loss_total": float(total_loss.detach().cpu().item()),
                "loss_zh": zh_loss_val,
                "loss_en": en_loss_val,
                "loss_pair133": pair_loss_val,
            }
            history.append(rec)
            if log_every > 0 and int(distill_steps) >= 50:
                print(
                    f"[Stage2A Distill] step {step + 1:4d}/{distill_steps} | "
                    f"tot={rec['loss_total']:.3f} zh={zh_loss_val:.3f} "
                    f"en={en_loss_val:.3f} pair={pair_loss_val:.3f}",
                    flush=True,
                )

    concept_head.eval()
    tr_zh_cos_end, tr_zh_r1_end = _eval_zh_subset(train_zh_idx[:512])
    val_zh_cos_end, val_zh_r1_end = _eval_zh_subset(val_zh_idx)
    _, _, val_en_after_cos, val_en_after_r1 = _eval_en_subset(val_en_multi_idx)

    atomic_max_err = 0.0
    if atomic_en_idx:
        at_it = torch.tensor(atomic_en_idx[:256], dtype=torch.long)
        at_bpe = _slice_en_bpe(at_it)
        with torch.no_grad():
            at_pred, _ = concept_head.forward_en_from_features(
                at_bpe, en_p1["feat_en_summary"][at_it].to(device)
            )
            atomic_max_err = float((at_pred - at_bpe["c_base_64"]).abs().max().cpu().item())

    distill_telemetry: Dict[str, Any] = {
        "steps": int(distill_steps),
        "elapsed_sec": float(time.time() - t0),
        "num_train_zh": len(train_zh_idx),
        "num_heldout_wild_zh": len(val_zh_idx),
        "num_train_en_multipiece": len(train_en_multi_idx),
        "num_heldout_wild_en_multipiece": len(val_en_multi_idx),
        "num_atomic_en_words": len(atomic_en_idx),
        "atomic_zero_residual_max_err": atomic_max_err,
        "composer_gate_final": float(concept_head.en_composer.composer_gate.detach().cpu().item()),
        "zh_ascii_blend_alpha_final": float(
            concept_head.zh_adapter.ascii_blend_alpha.detach().cpu().item()
        ),
        "ridge_init": ridge_stats,
        "heldout_wild_zh": {
            "ridge_step0_cos": val_zh_cos_step0,
            "ridge_step0_top1_r1": val_zh_r1_step0,
            "final_cos": val_zh_cos_end,
            "final_top1_r1": val_zh_r1_end,
            "train_subset_final_cos": tr_zh_cos_end,
            "train_subset_final_top1_r1": tr_zh_r1_end,
        },
        "heldout_wild_en_multipiece": {
            "naive_bpe_base_cos": val_en_base_cos,
            "naive_bpe_base_top1_r1": val_en_base_r1,
            "composer_final_cos": val_en_after_cos,
            "composer_final_top1_r1": val_en_after_r1,
        },
        "history": history,
    }
    return concept_head, distill_telemetry


# ---------------------------------------------------------------------------
# 4. P1-UG Syntax Training (650 steps) + Hard Gate A + Hard Gate B + Retrospective
# ---------------------------------------------------------------------------


def _build_ste_bridge_sample_items(
    tokenizer: Any,
    vocab_size: int,
    pad_id: int,
) -> List[Dict[str, Any]]:
    """Build 32 balanced bilingual active voice items for Stiefel `tok_ste_proj` calibration."""
    sample_items: List[Dict[str, Any]] = []
    n_ent = len(verify133.TRAIN_ENTITY_BANK)
    n_v = len(verify133.TRAIN_TRANSITIVE_VERBS)
    for i in range(0, n_ent, 2):
        pt = (i + 1) % n_ent
        v = (i // 2) % n_v
        grp = verify133.build_voice_xling_group(
            i,
            pt,
            v,
            use_le=True,
            use_past_en=False,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            pad_id=pad_id,
        )
        sample_items.extend([grp[0], grp[3]])
    return sample_items


def train_p1_ug_with_attached_concept_head(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    concept_head: cart_mod.MountableBilingualConceptHead,
    tokenizer: Any,
    device: torch.device,
    steps: int = 650,
    lr: float = 1.2e-3,
    backbone_lr_scale: float = 0.08,
    weight_decay: float = 1e-2,
    seed: int = 134,
    log_every: int = 100,
) -> Dict[str, Any]:
    """Legacy coupled training helper (superseded in Stage 2A pipeline by autonomous Pass-1 syntax
    training `verify133.train_p1_ug_encoder` + zero-shot Pass-2 `attach_bilingual_concept_head`).
    """
    t0 = time.time()
    cart_mod.attach_bilingual_concept_head(
        ug_encoder,
        concept_head=concept_head,
        char_tokenizer=tokenizer,
        freeze_concept_head=True,
    )

    vocab_size = int(ug_encoder.vocab_size)
    pad_id = int(ug_encoder.pad_token_id)
    sample_items = _build_ste_bridge_sample_items(
        tokenizer=tokenizer, vocab_size=vocab_size, pad_id=pad_id
    )
    ste_stats = cart_mod.calibrate_ste_bridge_to_concept_head(
        ug_encoder, sample_items=sample_items, device=device
    )

    backbone_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = []
    for name, p in ug_encoder.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = [
        {"params": head_params, "lr": float(lr), "base_lr": float(lr)},
        {
            "params": backbone_params,
            "lr": float(lr) * float(backbone_lr_scale),
            "base_lr": float(lr) * float(backbone_lr_scale),
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))
    rng = random.Random(seed)
    history: List[Dict[str, float]] = []
    ug_encoder.train()

    for step in range(int(steps)):
        for pg in optimizer.param_groups:
            pg["lr"] = _cosine_lr(step, max(1, int(steps)), pg["base_lr"])

        batch_items = verify133.sample_structural_training_batch(
            rng,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            pad_id=pad_id,
        )
        optimizer.zero_grad(set_to_none=True)
        loss, step_m = verify133.compute_multitask_ug_losses(ug_encoder, batch_items, device=device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in ug_encoder.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()

        if step == 0 or (step + 1) == int(steps) or (log_every > 0 and (step + 1) % int(log_every) == 0):
            rec = {"step": step + 1, **step_m}
            history.append(rec)
            if log_every > 0 and int(steps) >= 50:
                print(
                    f"[P1-UG Stage2A] step {step + 1:4d}/{steps} | "
                    f"tot={step_m['loss_total']:.3f} role={step_m['loss_tok_role']:.3f} "
                    f"pol={step_m['loss_pol']:.3f} eq={step_m['loss_equiv']:.3f} "
                    f"hsub={step_m['loss_hsub_keep']:.4f}",
                    flush=True,
                )

    ug_encoder.eval()
    n_trainable = sum(p.numel() for p in ug_encoder.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in ug_encoder.parameters() if not p.requires_grad)

    return {
        "steps": int(steps),
        "backbone_lr_scale": float(backbone_lr_scale),
        "elapsed_sec": float(time.time() - t0),
        "trainable_params": int(n_trainable),
        "frozen_params": int(n_frozen),
        "ste_bridge": ste_stats,
        "span_cache_entries": len(ug_encoder._span_concept_cache),
        "history": history,
    }


@torch.no_grad()
def _batch_inspect_extracted_roles(
    texts: Sequence[str],
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Batch-extract Pass-1 predicted role spans and polarity for diagnostic retrospective audit.

    Bug Fix (Task 134 — Batched Diagnostic Role Inspection):
      1) Problem: Running `_inspect_extracted_roles_for_text` with `batch_size=1` up to 64 times
         added ~1.8s of Python loop overhead during CPU unit smoke tests.
      2) Method: Deduplicate all diagnostic texts across `T1..T4`, pack once, and execute a single
         batched `encode_ug(..., compute_hsub=False, compute_isolated_concepts=False)` pass.
      3) Caveat: `compute_isolated_concepts=False` is exact here because Pass-1 `tok_role_logits`,
         `frame_presence`, `frame_polarity`, and `selected_clause_ids` do not depend on Pass-2.
    """
    uniq = list(dict.fromkeys(t for t in texts if t))
    if not uniq:
        return {}
    pad_id = int(ug_encoder.pad_token_id)
    vocab_size = int(ug_encoder.vocab_size)
    seqs = [verify133.encode_ug_text_ids(t, tokenizer, vocab_size=vocab_size, pad_id=pad_id) for t in uniq]
    ids_cpu, _ = pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)
    ids = ids_cpu.to(device=device)
    out = ug_encoder.encode_ug(
        ids,
        attention_mask=(ids != pad_id).float(),
        compute_hsub=False,
        compute_isolated_concepts=False,
    )

    has_cartridge = getattr(ug_encoder, "concept_head", None) is not None
    if has_cartridge:
        pooled_logits_cpu, _ = cart_mod.pool_ascii_word_role_logits(
            ids_cpu,
            out["tok_role_logits"].detach().float().cpu(),
            clause_id=out["clause_id"].detach().cpu(),
            pad_id=pad_id,
        )
        pred_roles_all = pooled_logits_cpu.argmax(dim=-1).tolist()
        punct_ids = cart_mod.get_span_boundary_punct_token_ids(tokenizer)
    else:
        pred_roles_all = out["tok_role_logits"].argmax(dim=-1).cpu().tolist()
        punct_ids = frozenset()

    f_pres_all = out["frame_presence"].cpu().tolist()
    f_pol_all = out["frame_polarity"].cpu().tolist()
    sel_cl_all = out["selected_clause_ids"].cpu().tolist()
    clause_ids_all = out["clause_id"].cpu().tolist()
    max_span_len = int(getattr(ug_encoder, "max_span_len", 48))

    parsed_map: Dict[str, Dict[str, Any]] = {}
    for row_i, text in enumerate(uniq):
        seq = seqs[row_i]
        pred_roles = pred_roles_all[row_i]
        f_pres = f_pres_all[row_i]
        f_pol = f_pol_all[row_i]
        sel_cl = sel_cl_all[row_i]
        clause_ids = clause_ids_all[row_i]

        clauses_out: List[Dict[str, Any]] = []
        for k in range(ug_mod.NUM_EVENT_FRAMES):
            if f_pres[k] <= 0.15:
                continue
            cid = int(sel_cl[k])
            role_map: Dict[str, str] = {}
            for r_id, r_name in (
                (ug_mod.ROLE_PRED, "PRED"),
                (ug_mod.ROLE_ARG0, "ARG0"),
                (ug_mod.ROLE_ARG1, "ARG1"),
            ):
                if has_cartridge:
                    idxs = [
                        idx
                        for idx in range(len(seq))
                        if clause_ids[idx] == cid
                        and pred_roles[idx] == r_id
                        and int(seq[idx]) not in punct_ids
                    ]
                    trimmed = cart_mod.reconstruct_constituent_span_ids(
                        seq,
                        idxs,
                        punct_ids=punct_ids,
                        pad_id=pad_id,
                        max_span_len=max_span_len,
                    )
                    decoded = (
                        tokenizer.decode(trimmed, skip_special_tokens=True).strip(
                            cart_mod.SPAN_BOUNDARY_PUNCT_CHARS
                        )
                        if trimmed
                        else ""
                    )
                    role_map[r_name] = decoded if decoded else "<fallback>"
                else:
                    toks = [
                        seq[idx]
                        for idx in range(len(seq))
                        if clause_ids[idx] == cid and pred_roles[idx] == r_id
                    ]
                    trimmed = ug_mod._trim_ascii_spaces(toks)
                    role_map[r_name] = (
                        tokenizer.decode(trimmed, skip_special_tokens=True)
                        if trimmed
                        else "<fallback>"
                    )
            clauses_out.append(
                {
                    "clause_id": cid,
                    "presence": round(float(f_pres[k]), 3),
                    "polarity": round(float(f_pol[k]), 3),
                    "roles": role_map,
                }
            )
        parsed_map[text] = {"text": text, "frames": clauses_out}
    return parsed_map


@torch.no_grad()
def evaluate_hard_gate_a_stage2a(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    frozen_p1_zgod_map: Dict[str, torch.Tensor],
    tokenizer: Any,
    device: torch.device,
    t5_max_items_per_split: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate `#132` Hard Gate A with Stage 2A strict `h_sub >= 0.995` threshold + family audit."""
    ga = verify133.evaluate_hard_gate_a(
        ug_encoder=ug_encoder,
        frozen_p1_zgod_map=frozen_p1_zgod_map,
        tokenizer=tokenizer,
        device=device,
        t5_max_items_per_split=t5_max_items_per_split,
    )
    hsub_mean = float(ga["h_sub_preservation"]["mean_cos"])
    ga["checks"]["h_sub_32d_preservation"]["threshold"] = 0.995
    ga["checks"]["h_sub_32d_preservation"]["passed"] = bool(hsub_mean >= 0.995)
    ga["num_passed"] = sum(1 for c in ga["checks"].values() if c["passed"])

    all_texts = probe132.collect_all_t1_to_t4_texts()
    pad_id = int(ug_encoder.pad_token_id)
    vocab_size = int(ug_encoder.vocab_size)
    seqs = [verify133.encode_ug_text_ids(t, tokenizer, vocab_size=vocab_size, pad_id=pad_id) for t in all_texts]
    ids_cpu, _ = pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)

    f_list: List[torch.Tensor] = []
    p_list: List[torch.Tensor] = []
    for s in range(0, len(all_texts), 128):
        e = min(s + 128, len(all_texts))
        b_ids = ids_cpu[s:e].to(device=device)
        out = ug_encoder.encode_ug(
            b_ids, attention_mask=(b_ids != pad_id).float(), compute_hsub=False, compute_isolated_concepts=True
        )
        f_list.append(out["frames"].detach().float().cpu())
        p_list.append(out["frame_presence"].detach().float().cpu())

    f_cat = torch.cat(f_list, dim=0)
    p_cat = torch.cat(p_list, dim=0)
    fmap = {t: (f_cat[i], p_cat[i]) for i, t in enumerate(all_texts)}

    def _fsim(a: str, b: str) -> float:
        fa, pa = fmap[a]
        fb, pb = fmap[b]
        return float(ug_mod.frame_set_cosine(fa, pa, fb, pb).item())

    raw_misses: Dict[str, List[Dict[str, Any]]] = {"T1": [], "T2": [], "T3": [], "T4": []}
    diag_texts: List[str] = []

    for fam in probe132.T1_XLING_ROLE_FAMILIES:
        s_aa = _fsim(fam["Z_AB"], fam["E_AB"])
        s_bb = _fsim(fam["Z_BA"], fam["E_BA"])
        s_ab = _fsim(fam["Z_AB"], fam["E_BA"])
        s_ba = _fsim(fam["Z_BA"], fam["E_AB"])
        margin = 0.5 * (s_aa + s_bb) - 0.5 * (s_ab + s_ba)
        ok_4q = (
            (s_aa - s_ab > probe132.TIE_EPS)
            and (s_aa - s_ba > probe132.TIE_EPS)
            and (s_bb - s_ab > probe132.TIE_EPS)
            and (s_bb - s_ba > probe132.TIE_EPS)
        )
        if not ok_4q and len(raw_misses["T1"]) < 8:
            raw_misses["T1"].append(
                {"id": fam["id"], "margin": round(margin, 4), "_zh": fam["Z_AB"], "_en": fam["E_AB"]}
            )
            diag_texts.extend([fam["Z_AB"], fam["E_AB"]])

    for fam in probe132.T2_VOICE_FAMILIES:
        p_ok = (_fsim(fam["Z_act_AB"], fam["Z_bei_AB"]) - _fsim(fam["Z_act_AB"], fam["Z_act_BA"])) > probe132.TIE_EPS
        xp_aa = _fsim(fam["Z_act_AB"], fam["E_pass_AB"])
        xp_bb = _fsim(fam["Z_act_BA"], fam["E_pass_BA"])
        xp_ab = _fsim(fam["Z_act_AB"], fam["E_pass_BA"])
        xp_ba = _fsim(fam["Z_act_BA"], fam["E_pass_AB"])
        xp_ok = (
            (xp_aa - xp_ab > probe132.TIE_EPS)
            and (xp_aa - xp_ba > probe132.TIE_EPS)
            and (xp_bb - xp_ab > probe132.TIE_EPS)
            and (xp_bb - xp_ba > probe132.TIE_EPS)
        )
        if (not p_ok or not xp_ok) and len(raw_misses["T2"]) < 8:
            raw_misses["T2"].append(
                {
                    "id": fam["id"],
                    "zh_passive_ok": bool(p_ok),
                    "xling_enpass_ok": bool(xp_ok),
                    "xling_margin": round(0.5 * (xp_aa + xp_bb) - 0.5 * (xp_ab + xp_ba), 4),
                    "_zh": fam["Z_bei_AB"],
                    "_en": fam["E_pass_AB"],
                }
            )
            diag_texts.extend([fam["Z_bei_AB"], fam["E_pass_AB"]])

    for fam in probe132.T3_NEG_FAMILIES:
        dneg_ok = (_fsim(fam["Z_pos"], fam["Z_dneg"]) - _fsim(fam["Z_dneg"], fam["Z_neg"])) > probe132.TIE_EPS
        sp_pp = _fsim(fam["Z_pos"], fam["E_pos"])
        sp_nn = _fsim(fam["Z_neg"], fam["E_neg"])
        sp_pn = _fsim(fam["Z_pos"], fam["E_neg"])
        sp_np = _fsim(fam["Z_neg"], fam["E_pos"])
        xpol_ok = (
            (sp_pp - sp_pn > probe132.TIE_EPS)
            and (sp_pp - sp_np > probe132.TIE_EPS)
            and (sp_nn - sp_pn > probe132.TIE_EPS)
            and (sp_nn - sp_np > probe132.TIE_EPS)
        )
        if (not dneg_ok or not xpol_ok) and len(raw_misses["T3"]) < 8:
            raw_misses["T3"].append(
                {
                    "id": fam["id"],
                    "zh_dneg_ok": bool(dneg_ok),
                    "xling_pol_ok": bool(xpol_ok),
                    "_zh": fam["Z_dneg"],
                    "_en": fam["E_neg"],
                }
            )
            diag_texts.extend([fam["Z_dneg"], fam["E_neg"]])

    for fam in probe132.T4_BINDING_FAMILIES:
        b_oo = _fsim(fam["Z_orig"], fam["E_orig"])
        b_cc = _fsim(fam["Z_cross_bind"], fam["E_cross_bind"])
        b_oc = _fsim(fam["Z_orig"], fam["E_cross_bind"])
        b_co = _fsim(fam["Z_cross_bind"], fam["E_orig"])
        xbind_ok = (
            (b_oo - b_oc > probe132.TIE_EPS)
            and (b_oo - b_co > probe132.TIE_EPS)
            and (b_cc - b_oc > probe132.TIE_EPS)
            and (b_cc - b_co > probe132.TIE_EPS)
        )
        if not xbind_ok and len(raw_misses["T4"]) < 8:
            raw_misses["T4"].append(
                {
                    "id": fam["id"],
                    "xling_bind_margin": round(0.5 * (b_oo + b_cc) - 0.5 * (b_oc + b_co), 4),
                    "_zh": fam["Z_orig"],
                    "_en": fam["E_orig"],
                }
            )
            diag_texts.extend([fam["Z_orig"], fam["E_orig"]])

    parsed_diag = _batch_inspect_extracted_roles(diag_texts, ug_encoder, tokenizer, device)
    missed_families: Dict[str, List[Dict[str, Any]]] = {"T1": [], "T2": [], "T3": [], "T4": []}
    for suite_k, items in raw_misses.items():
        for it in items:
            z_txt = it.pop("_zh")
            e_txt = it.pop("_en")
            missed_families[suite_k].append(
                {
                    **it,
                    "zh_parse": parsed_diag.get(z_txt, {"text": z_txt, "frames": []}),
                    "en_parse": parsed_diag.get(e_txt, {"text": e_txt, "frames": []}),
                }
            )

    ga["missed_family_diagnostics"] = missed_families
    return ga


def train_and_evaluate_hard_gate_b_stage2a(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
    nat_steps: int = 900,
    nat_batch_size: int = 128,
    nat_lr: float = 2.0e-3,
    nat_d_dec: int = 256,
    rounds_per_entity: Optional[int] = None,
    l_max: int = 32,
    seed: int = 13402,
) -> Dict[str, Any]:
    """Run Hard Gate B (`FrameNATRealizerProbe`) reporting separate Noun Agent/Patient vs Verb Acc."""
    t0 = time.time()
    ug_encoder.eval()
    pvocab = verify133.ProbeWordVocab()
    rng = random.Random(seed)

    n_ent = len(verify133.TRAIN_ENTITY_BANK)
    n_v = len(verify133.TRAIN_TRANSITIVE_VERBS)
    pad_id = int(ug_encoder.pad_token_id)
    enc_vocab_size = int(ug_encoder.vocab_size)
    nb = device.type == "cuda"

    eff_rounds = (
        int(rounds_per_entity)
        if rounds_per_entity is not None
        else (18 if int(nat_steps) >= 100 else 1)
    )
    train_triples, heldout_triples = verify133.build_gate_b_triple_splits(
        n_ent=n_ent,
        n_v=n_v,
        rounds_per_entity=eff_rounds,
        max_heldout=48 if int(nat_steps) >= 100 else 24,
    )

    ag_counts = Counter(ag for ag, _, _ in train_triples)
    pt_counts = Counter(pt for _, _, pt in train_triples)
    min_ag_cov = min(ag_counts.get(i, 0) for i in range(n_ent))
    min_pt_cov = min(pt_counts.get(i, 0) for i in range(n_ent))

    n_2c_budget = 256 if int(nat_steps) >= 100 else 12
    train_2c_specs: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
    for i_2c in range(n_2c_budget):
        a = (2 * i_2c) % n_ent
        b = (a + 3 + (i_2c % 7)) % n_ent
        c = (a + 19 + (i_2c % 11)) % n_ent
        d = (c + 5 + (i_2c % 9)) % n_ent
        if len({a, b, c, d}) < 4:
            a, b, c, d = rng.sample(range(n_ent), 4)
        v1 = i_2c % n_v
        v2 = v1 if (i_2c % 2 == 0) else ((v1 + 7) % n_v)
        if not verify133.is_heldout_triple(a, v1, b) and not verify133.is_heldout_triple(c, v2, d):
            train_2c_specs.append(((a, v1, b), (c, v2, d)))

    heldout_2c_specs: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
    for idx_h in range(0, len(heldout_triples) - 1, 2):
        e1 = heldout_triples[idx_h]
        used_ents = {e1[0], e1[2]}
        for cand in heldout_triples[idx_h + 1 :]:
            if cand[0] not in used_ents and cand[2] not in used_ents:
                heldout_2c_specs.append((e1, cand))
                break
        if len(heldout_2c_specs) >= 24:
            break

    src_texts: List[str] = []
    single_meta: List[Tuple[int, int, int]] = []
    for t_i, (ag, v, pt) in enumerate(train_triples):
        az, bz = verify133.TRAIN_ENTITY_BANK[ag][0], verify133.TRAIN_ENTITY_BANK[pt][0]
        vz, v3s, _, _ = verify133.TRAIN_TRANSITIVE_VERBS[v]
        src_texts.append(f"{az}{vz}了{bz}。")
        single_meta.append((ag, v, pt))
        if int(nat_steps) >= 100 and (t_i % 3 == 0):
            if (t_i // 3) % 2 == 0:
                src_texts.append(f"{bz}被{az}{vz}了。")
            else:
                art_ac, np_ac = verify133._en_np(ag, capitalize=True)
                art_bl, np_bl = verify133._en_np(pt, capitalize=False)
                src_texts.append(f"{art_ac}{np_ac} {v3s} {art_bl}{np_bl}.")
            single_meta.append((ag, v, pt))

    two_c_offset = len(src_texts)
    two_c_edges_per_row: List[Tuple[Tuple[int, int, int], Tuple[int, int, int], bool]] = []
    for (a1, v1, b1), (a2, v2, b2) in train_2c_specs:
        az1, bz1 = verify133.TRAIN_ENTITY_BANK[a1][0], verify133.TRAIN_ENTITY_BANK[b1][0]
        az2, bz2 = verify133.TRAIN_ENTITY_BANK[a2][0], verify133.TRAIN_ENTITY_BANK[b2][0]
        vz1, vz2 = verify133.TRAIN_TRANSITIVE_VERBS[v1][0], verify133.TRAIN_TRANSITIVE_VERBS[v2][0]
        src_texts.append(f"{az1}{vz1}{bz1}；{az2}{vz2}{bz2}。")
        two_c_edges_per_row.append(((a1, v1, b1), (a2, v2, b2), False))
        src_texts.append(f"{az2}{vz2}{bz2}；{az1}{vz1}{bz1}。")
        two_c_edges_per_row.append(((a1, v1, b1), (a2, v2, b2), True))

    seqs = [
        verify133.encode_ug_text_ids(t, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)
        for t in src_texts
    ]
    ids_cpu, _ = pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)

    cached_frames: List[torch.Tensor] = []
    cached_pres: List[torch.Tensor] = []
    cached_sort_ord: List[torch.Tensor] = []
    cached_sel_cl: List[torch.Tensor] = []

    with torch.no_grad():
        for s in range(0, len(src_texts), 128):
            e = min(s + 128, len(src_texts))
            b_ids = ids_cpu[s:e].to(device=device, non_blocking=nb)
            out = ug_encoder.encode_ug(
                b_ids,
                attention_mask=(b_ids != pad_id).float(),
                compute_hsub=False,
                compute_isolated_concepts=True,
            )
            cached_frames.append(out["frames_sorted"].detach().float().cpu())
            cached_pres.append(out["frame_presence_sorted"].detach().float().cpu())
            cached_sort_ord.append(out["sort_order"].detach().cpu())
            cached_sel_cl.append(out["selected_clause_ids"].detach().cpu())

    all_f_cpu = torch.cat(cached_frames, dim=0)
    all_p_cpu = torch.cat(cached_pres, dim=0)
    all_ord_cpu = torch.cat(cached_sort_ord, dim=0)
    all_sel_cpu = torch.cat(cached_sel_cl, dim=0)

    nat_f_idx: List[int] = []
    nat_lang: List[int] = []
    nat_voice: List[int] = []
    nat_tgt_ids: List[List[int]] = []
    nat_tgt_len: List[int] = []

    single_modes = (
        (ug_mod.LANG_ZH, ug_mod.VOICE_ACTIVE),
        (ug_mod.LANG_ZH, ug_mod.VOICE_PASSIVE_BEI),
        (ug_mod.LANG_ZH, ug_mod.VOICE_ZH_BA),
        (ug_mod.LANG_EN, ug_mod.VOICE_ACTIVE),
        (ug_mod.LANG_EN, ug_mod.VOICE_PASSIVE_BEI),
    )
    for row_i, (ag, v, pt) in enumerate(single_meta):
        for lid, vid in single_modes:
            toks = verify133._target_tokens_single_clause(ag, v, pt, lid, vid)
            t_ids, t_len = pvocab.encode_tokens(toks, l_max=l_max)
            nat_f_idx.append(row_i)
            nat_lang.append(lid)
            nat_voice.append(vid)
            nat_tgt_ids.append(t_ids)
            nat_tgt_len.append(t_len)

    for loc_j, (e_first, e_second, is_flipped) in enumerate(two_c_edges_per_row):
        row_i = two_c_offset + loc_j
        raw_slot_0 = int(all_ord_cpu[row_i, 0].item())
        clause_0 = int(all_sel_cpu[row_i, raw_slot_0].item())
        in_clauses = (e_second, e_first) if is_flipped else (e_first, e_second)
        canon_first = in_clauses[0] if clause_0 == 0 else in_clauses[1]
        canon_second = in_clauses[1] if clause_0 == 0 else in_clauses[0]

        for lid in (ug_mod.LANG_ZH, ug_mod.LANG_EN):
            toks = verify133._target_tokens_two_clause(canon_first, canon_second, lid)
            t_ids, t_len = pvocab.encode_tokens(toks, l_max=l_max)
            nat_f_idx.append(row_i)
            nat_lang.append(lid)
            nat_voice.append(ug_mod.VOICE_TWO_CLAUSE)
            nat_tgt_ids.append(t_ids)
            nat_tgt_len.append(t_len)

    n_nat = len(nat_f_idx)
    f_idx_t = torch.tensor(nat_f_idx, dtype=torch.long)
    lang_t = torch.tensor(nat_lang, dtype=torch.long)
    voice_t = torch.tensor(nat_voice, dtype=torch.long)
    tgt_ids_t = torch.tensor(nat_tgt_ids, dtype=torch.long)
    tgt_len_t = torch.tensor(nat_tgt_len, dtype=torch.long)

    vocab_concept_64 = verify133.build_probe_vocab_prototypes(
        pvocab=pvocab,
        ug_encoder=ug_encoder,
        tokenizer=tokenizer,
        device=device,
    )
    probe_net = ug_mod.FrameNATRealizerProbe(
        vocab_size=pvocab.size,
        d_dec=int(nat_d_dec),
        n_heads=4,
        n_layers=3,
        l_max=l_max,
        vocab_concept_64=vocab_concept_64,
        init_proto_scale=12.0,
    ).to(device)
    opt_nat = torch.optim.AdamW(probe_net.parameters(), lr=float(nat_lr), weight_decay=1e-2)
    probe_net.train()

    nat_loss_start = 0.0
    nat_loss_end = 0.0
    for step in range(int(nat_steps)):
        cur_lr = _cosine_lr(step, max(1, int(nat_steps)), float(nat_lr))
        for pg in opt_nat.param_groups:
            pg["lr"] = cur_lr

        b_sel = torch.randint(0, n_nat, (min(int(nat_batch_size), n_nat),))
        bf_idx = f_idx_t[b_sel]
        bf = all_f_cpu[bf_idx].to(device=device, non_blocking=nb)
        bp = all_p_cpu[bf_idx].to(device=device, non_blocking=nb)
        bl = lang_t[b_sel].to(device=device, non_blocking=nb)
        bv = voice_t[b_sel].to(device=device, non_blocking=nb)
        bt_ids = tgt_ids_t[b_sel].to(device=device, non_blocking=nb)
        bt_len = tgt_len_t[b_sel].to(device=device, non_blocking=nb)

        opt_nat.zero_grad(set_to_none=True)
        with _fp32_autocast_ctx(device.type):
            nout = probe_net(bf, bp, bl, bv)
            tok_loss = F.cross_entropy(
                nout["token_logits"].reshape(-1, pvocab.size),
                bt_ids.reshape(-1),
            )
            len_loss = F.cross_entropy(nout["length_logits"], bt_len)
            loss_nat = tok_loss + 0.3 * len_loss
        loss_nat.backward()
        torch.nn.utils.clip_grad_norm_(probe_net.parameters(), 1.0)
        opt_nat.step()

        lv = float(loss_nat.detach().cpu().item())
        if step == 0:
            nat_loss_start = lv
        if step + 1 == int(nat_steps):
            nat_loss_end = lv

    probe_net.eval()

    ho_zh_svo_texts = [
        f"{verify133.TRAIN_ENTITY_BANK[ag][0]}{verify133.TRAIN_TRANSITIVE_VERBS[v][0]}了{verify133.TRAIN_ENTITY_BANK[pt][0]}。"
        for ag, v, pt in heldout_triples
    ]
    ho_seqs = [
        verify133.encode_ug_text_ids(t, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)
        for t in ho_zh_svo_texts
    ]
    ho_ids, _ = pack_id_sequences(ho_seqs, max_len=max(len(s) for s in ho_seqs), pad_id=pad_id)

    with torch.no_grad():
        ho_out = ug_encoder.encode_ug(
            ho_ids.to(device=device),
            attention_mask=(ho_ids.to(device=device) != pad_id).float(),
            compute_hsub=False,
            compute_isolated_concepts=True,
        )
        ho_frames = ho_out["frames_sorted"]
        ho_pres = ho_out["frame_presence_sorted"]

    all_en_v3s = {v3 for _, v3, _, _ in verify133.TRAIN_TRANSITIVE_VERBS}
    all_en_vpp = {vp for _, _, _, vp in verify133.TRAIN_TRANSITIVE_VERBS}
    all_zh_v = {vz for vz, _, _, _ in verify133.TRAIN_TRANSITIVE_VERBS}

    mode_specs = (
        ("ZH_ACTIVE", ug_mod.LANG_ZH, ug_mod.VOICE_ACTIVE),
        ("ZH_PASSIVE_BEI", ug_mod.LANG_ZH, ug_mod.VOICE_PASSIVE_BEI),
        ("ZH_BA", ug_mod.LANG_ZH, ug_mod.VOICE_ZH_BA),
        ("EN_ACTIVE", ug_mod.LANG_EN, ug_mod.VOICE_ACTIVE),
        ("EN_PASSIVE", ug_mod.LANG_EN, ug_mod.VOICE_PASSIVE_BEI),
    )

    per_mode_metrics: Dict[str, Dict[str, float]] = {}
    decoded_by_mode: Dict[str, List[str]] = {m[0]: [] for m in mode_specs}
    verb_confusions_by_mode: Dict[str, List[Dict[str, str]]] = {m[0]: [] for m in mode_specs}

    def _ordered(req: Sequence[str], seq: Sequence[str]) -> bool:
        pos = -1
        for r_tok in req:
            try:
                nxt = seq.index(r_tok, pos + 1)
            except ValueError:
                return False
            pos = nxt
        return True

    for mode_name, lid, vid in mode_specs:
        n_ho = len(heldout_triples)
        lid_t = torch.full((n_ho,), lid, device=device, dtype=torch.long)
        vid_t = torch.full((n_ho,), vid, device=device, dtype=torch.long)
        with torch.no_grad():
            p_out = probe_net(ho_frames, ho_pres, lid_t, vid_t)
            pred_ids = p_out["token_logits"].argmax(dim=-1).cpu().tolist()
            pred_lens = p_out["length_logits"].argmax(dim=-1).cpu().tolist()

        tok_accs: List[float] = []
        exact_wins: List[float] = []
        order_wins: List[float] = []
        ag_wins: List[float] = []
        pt_wins: List[float] = []
        noun_pair_wins: List[float] = []
        verb_wins: List[float] = []

        for i, (ag, v, pt) in enumerate(heldout_triples):
            gold_toks = verify133._target_tokens_single_clause(ag, v, pt, lid, vid)
            pred_toks = pvocab.decode_tokens(pred_ids[i], pred_len=pred_lens[i])
            surf = pvocab.format_surface(pred_toks, lid)
            decoded_by_mode[mode_name].append(surf)

            cmp_len = max(len(gold_toks), len(pred_toks), 1)
            matches = sum(
                1
                for idx_t in range(min(len(gold_toks), len(pred_toks)))
                if gold_toks[idx_t] == pred_toks[idx_t]
            )
            tok_accs.append(float(matches) / float(cmp_len))
            exact_wins.append(1.0 if pred_toks == gold_toks else 0.0)

            az, ae, _ = verify133.TRAIN_ENTITY_BANK[ag]
            bz, be, _ = verify133.TRAIN_ENTITY_BANK[pt]
            vz, v3s, _, vpp = verify133.TRAIN_TRANSITIVE_VERBS[v]

            if mode_name == "ZH_ACTIVE":
                ok_ord = _ordered((az, vz, bz), pred_toks)
                ok_ag = az in pred_toks[:2]
                ok_pt = bz in pred_toks[1:]
                ok_n_pair = _ordered((az, bz), pred_toks)
                gold_v = vz
                v_pool = all_zh_v
            elif mode_name == "ZH_PASSIVE_BEI":
                ok_ord = _ordered((bz, "被", az, vz), pred_toks)
                ok_pt = bz in pred_toks[:2]
                ok_ag = _ordered(("被", az), pred_toks)
                ok_n_pair = _ordered((bz, "被", az), pred_toks)
                gold_v = vz
                v_pool = all_zh_v
            elif mode_name == "ZH_BA":
                ok_ord = _ordered((az, "把", bz, vz), pred_toks)
                ok_ag = az in pred_toks[:2]
                ok_pt = _ordered(("把", bz), pred_toks)
                ok_n_pair = _ordered((az, "把", bz), pred_toks)
                gold_v = vz
                v_pool = all_zh_v
            elif mode_name == "EN_ACTIVE":
                ok_ord = _ordered((ae, v3s, be), pred_toks)
                ok_ag = ae in pred_toks[:3]
                ok_pt = be in pred_toks[2:]
                ok_n_pair = _ordered((ae, be), pred_toks)
                gold_v = v3s
                v_pool = all_en_v3s
            else:
                ok_ord = _ordered((be, "was", vpp, "by", ae), pred_toks)
                ok_pt = be in pred_toks[:3]
                ok_ag = _ordered(("by", ae), pred_toks)
                ok_n_pair = _ordered((be, "was", "by", ae), pred_toks)
                gold_v = vpp
                v_pool = all_en_vpp

            ok_v = gold_v in pred_toks
            order_wins.append(1.0 if ok_ord else 0.0)
            ag_wins.append(1.0 if ok_ag else 0.0)
            pt_wins.append(1.0 if ok_pt else 0.0)
            noun_pair_wins.append(1.0 if ok_n_pair else 0.0)
            verb_wins.append(1.0 if ok_v else 0.0)

            if not ok_v:
                pred_v = next((tok for tok in pred_toks if tok in v_pool), "<none>")
                verb_confusions_by_mode[mode_name].append(
                    {
                        "input_zh_svo": ho_zh_svo_texts[i],
                        "zh_verb": vz,
                        "gold_verb": gold_v,
                        "pred_verb": pred_v,
                        "decoded": surf,
                    }
                )

        denom = float(max(n_ho, 1))
        per_mode_metrics[mode_name] = {
            "num_heldout_triples": n_ho,
            "agent_noun_acc": sum(ag_wins) / denom,
            "patient_noun_acc": sum(pt_wins) / denom,
            "noun_pair_acc": sum(noun_pair_wins) / denom,
            "verb_translation_acc": sum(verb_wins) / denom,
            "role_order_acc": sum(order_wins) / denom,
            "token_acc": sum(tok_accs) / denom,
            "exact_match_acc": sum(exact_wins) / denom,
        }

    showcase_examples: List[Dict[str, str]] = []
    for i in range(min(8, len(heldout_triples))):
        showcase_examples.append(
            {
                "input_zh_svo": ho_zh_svo_texts[i],
                "decoded_zh_active": decoded_by_mode["ZH_ACTIVE"][i],
                "decoded_zh_passive_bei": decoded_by_mode["ZH_PASSIVE_BEI"][i],
                "decoded_zh_ba": decoded_by_mode["ZH_BA"][i],
                "decoded_en_active": decoded_by_mode["EN_ACTIVE"][i],
                "decoded_en_passive": decoded_by_mode["EN_PASSIVE"][i],
            }
        )

    c2_flip_inputs: List[str] = []
    c2_canon_specs: List[Tuple[Tuple[int, int, int], Tuple[int, int, int], str]] = []
    for e_a, e_b in heldout_2c_specs:
        s_ab = (
            f"{verify133.TRAIN_ENTITY_BANK[e_a[0]][0]}{verify133.TRAIN_TRANSITIVE_VERBS[e_a[1]][0]}{verify133.TRAIN_ENTITY_BANK[e_a[2]][0]}；"
            f"{verify133.TRAIN_ENTITY_BANK[e_b[0]][0]}{verify133.TRAIN_TRANSITIVE_VERBS[e_b[1]][0]}{verify133.TRAIN_ENTITY_BANK[e_b[2]][0]}。"
        )
        ids_ab = torch.tensor(
            [verify133.encode_ug_text_ids(s_ab, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)],
            device=device,
            dtype=torch.long,
        )
        with torch.no_grad():
            o_ab = ug_encoder.encode_ug(
                ids_ab,
                attention_mask=(ids_ab != pad_id).float(),
                compute_hsub=False,
                compute_isolated_concepts=True,
            )
            r_slot0 = int(o_ab["sort_order"][0, 0].item())
            cl0 = int(o_ab["selected_clause_ids"][0, r_slot0].item())
        c_first = e_a if cl0 == 0 else e_b
        c_second = e_b if cl0 == 0 else e_a
        flipped_zh = (
            f"{verify133.TRAIN_ENTITY_BANK[c_second[0]][0]}{verify133.TRAIN_TRANSITIVE_VERBS[c_second[1]][0]}{verify133.TRAIN_ENTITY_BANK[c_second[2]][0]}；"
            f"{verify133.TRAIN_ENTITY_BANK[c_first[0]][0]}{verify133.TRAIN_TRANSITIVE_VERBS[c_first[1]][0]}{verify133.TRAIN_ENTITY_BANK[c_first[2]][0]}。"
        )
        c2_flip_inputs.append(flipped_zh)
        c2_canon_specs.append((c_first, c_second, flipped_zh))

    c2_seqs = [
        verify133.encode_ug_text_ids(t, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)
        for t in c2_flip_inputs
    ]
    c2_ids, _ = pack_id_sequences(c2_seqs, max_len=max(len(s) for s in c2_seqs), pad_id=pad_id)
    with torch.no_grad():
        c2_ug = ug_encoder.encode_ug(
            c2_ids.to(device=device),
            attention_mask=(c2_ids.to(device=device) != pad_id).float(),
            compute_hsub=False,
            compute_isolated_concepts=True,
        )
        n_2c = len(c2_flip_inputs)
        zh_2c_out = probe_net(
            c2_ug["frames_sorted"],
            c2_ug["frame_presence_sorted"],
            torch.full((n_2c,), ug_mod.LANG_ZH, device=device, dtype=torch.long),
            torch.full((n_2c,), ug_mod.VOICE_TWO_CLAUSE, device=device, dtype=torch.long),
        )
        en_2c_out = probe_net(
            c2_ug["frames_sorted"],
            c2_ug["frame_presence_sorted"],
            torch.full((n_2c,), ug_mod.LANG_EN, device=device, dtype=torch.long),
            torch.full((n_2c,), ug_mod.VOICE_TWO_CLAUSE, device=device, dtype=torch.long),
        )

    zh_2c_ids = zh_2c_out["token_logits"].argmax(dim=-1).cpu().tolist()
    zh_2c_lens = zh_2c_out["length_logits"].argmax(dim=-1).cpu().tolist()
    en_2c_ids = en_2c_out["token_logits"].argmax(dim=-1).cpu().tolist()
    en_2c_lens = en_2c_out["length_logits"].argmax(dim=-1).cpu().tolist()

    zh_graph_ok = 0.0
    en_graph_ok = 0.0
    zh_cross_err = 0.0
    en_cross_err = 0.0
    two_clause_showcase: List[Dict[str, str]] = []

    for i, (c1, c2, flip_in) in enumerate(c2_canon_specs):
        p_zh = pvocab.decode_tokens(zh_2c_ids[i], pred_len=zh_2c_lens[i])
        p_en = pvocab.decode_tokens(en_2c_ids[i], pred_len=en_2c_lens[i])
        zh_str = pvocab.format_surface(p_zh, ug_mod.LANG_ZH)
        en_str = pvocab.format_surface(p_en, ug_mod.LANG_EN)

        a_zh, b_zh = verify133.TRAIN_ENTITY_BANK[c1[0]][0], verify133.TRAIN_ENTITY_BANK[c1[2]][0]
        c_zh, d_zh = verify133.TRAIN_ENTITY_BANK[c2[0]][0], verify133.TRAIN_ENTITY_BANK[c2[2]][0]
        a_en, b_en = verify133.TRAIN_ENTITY_BANK[c1[0]][1], verify133.TRAIN_ENTITY_BANK[c1[2]][1]
        c_en, d_en = verify133.TRAIN_ENTITY_BANK[c2[0]][1], verify133.TRAIN_ENTITY_BANK[c2[2]][1]

        zh_parts = zh_str.rstrip("。").split("；")
        if len(zh_parts) == 2 and (a_zh in zh_parts[0] and b_zh in zh_parts[0]) and (
            c_zh in zh_parts[1] and d_zh in zh_parts[1]
        ):
            zh_graph_ok += 1.0
        if any((a_zh in cl and d_zh in cl) or (c_zh in cl and b_zh in cl) for cl in zh_parts):
            zh_cross_err += 1.0

        en_parts = en_str.rstrip(".").split(";")
        if len(en_parts) == 2 and (a_en in en_parts[0] and b_en in en_parts[0]) and (
            c_en in en_parts[1] and d_en in en_parts[1]
        ):
            en_graph_ok += 1.0
        if any((a_en in cl and d_en in cl) or (c_en in cl and b_en in cl) for cl in en_parts):
            en_cross_err += 1.0

        if len(two_clause_showcase) < 4:
            two_clause_showcase.append(
                {
                    "input_flipped_zh": flip_in,
                    "decoded_canonical_zh": zh_str,
                    "decoded_canonical_en": en_str,
                }
            )

    d2c = float(max(len(c2_canon_specs), 1))
    two_clause_metrics = {
        "num_heldout_graphs": len(c2_canon_specs),
        "zh_graph_binding_acc": zh_graph_ok / d2c,
        "en_graph_binding_acc": en_graph_ok / d2c,
        "zh_cross_binding_error_rate": zh_cross_err / d2c,
        "en_cross_binding_error_rate": en_cross_err / d2c,
    }

    gate_b_passed = (
        per_mode_metrics["ZH_ACTIVE"]["exact_match_acc"] >= 0.95
        and per_mode_metrics["ZH_PASSIVE_BEI"]["exact_match_acc"] >= 0.95
        and per_mode_metrics["ZH_BA"]["exact_match_acc"] >= 0.95
        and per_mode_metrics["EN_ACTIVE"]["exact_match_acc"] >= 0.85
        and per_mode_metrics["EN_PASSIVE"]["exact_match_acc"] >= 0.85
        and two_clause_metrics["zh_cross_binding_error_rate"] <= 0.05
    )

    return {
        "elapsed_sec": float(time.time() - t0),
        "probe_vocab_size": pvocab.size,
        "proto_scale_final": float(probe_net.proto_scale.detach().cpu().item()),
        "nat_steps": int(nat_steps),
        "nat_loss_start": nat_loss_start,
        "nat_loss_end": nat_loss_end,
        "num_train_triples": len(train_triples),
        "min_entity_agent_train_count": int(min_ag_cov),
        "min_entity_patient_train_count": int(min_pt_cov),
        "num_heldout_triples": len(heldout_triples),
        "single_clause_modes": per_mode_metrics,
        "two_clause_graph": two_clause_metrics,
        "verb_confusions": {
            "EN_ACTIVE": verb_confusions_by_mode["EN_ACTIVE"],
            "EN_PASSIVE": verb_confusions_by_mode["EN_PASSIVE"],
            "ZH_ACTIVE": verb_confusions_by_mode["ZH_ACTIVE"],
        },
        "showcase_single_clause": showcase_examples,
        "showcase_two_clause": two_clause_showcase,
        "gate_b_passed": bool(gate_b_passed),
    }


def build_self_critical_retrospective(
    distill_telemetry: Dict[str, Any],
    retro_check1: Dict[str, Any],
    gate_a: Dict[str, Any],
    gate_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Synthesize automated critical error audit & Stage 2B open-domain risk assessment."""
    missed = gate_a.get("missed_family_diagnostics", {})
    missed_counts = {k: len(v) for k, v in missed.items()}
    en_act_conf = gate_b.get("verb_confusions", {}).get("EN_ACTIVE", [])
    en_pass_conf = gate_b.get("verb_confusions", {}).get("EN_PASSIVE", [])

    ho_zh = distill_telemetry["heldout_wild_zh"]
    ho_en = distill_telemetry["heldout_wild_en_multipiece"]
    t1_v = retro_check1["zeroshot_132_t1_verbs"]
    t1_e = retro_check1["zeroshot_132_t1_entities"]

    stage2b_risks: List[str] = [
        (
            f"1. **Subword Inflection vs Atomic Word Gap**: 1-piece atomic EN nouns achieve exact "
            f"`SONAR_200` anchoring (`max_err={distill_telemetry['atomic_zero_residual_max_err']:.2e}`, "
            f"zero-shot T1 entity cos `{t1_e['after_cos']:.3f}`), whereas unseen multi-piece inflected "
            f"words & modifiers rely on `ENBPEConstituentComposer` (held-out multi-piece cos "
            f"`{ho_en['naive_bpe_base_cos']:.3f} -> {ho_en['composer_final_cos']:.3f}`, T1 verb cos "
            f"`{t1_v['after_cos']:.3f}`). Rare irregular morphologies absent from `OmniWordPrior` "
            f"can still underperform whole-word `SONAR_200`."
        ),
        (
            f"2. **Frozen `P1 v3` Chinese Span Ceiling**: `ZHConstituentAdapter` lifts held-out wild ZH "
            f"`SONAR_200` alignment from Ridge `{ho_zh['ridge_step0_cos']:.3f}` to `{ho_zh['final_cos']:.3f}`, "
            f"bounded by `P1 v3` `3072-D` span features on rare technical/idiomatic CJK compounds."
        ),
        (
            "3. **Clause Segmentation Beyond `;` / `；` in Stage 2B Open-Domain Text**: Stage 2A's "
            "`build_clause_segmentation` isolates independent clauses on `;` / `；`. Wild open-domain "
            "paragraphs contain comma-spliced Chinese serial verbs, relative clauses (`'...的...'` / "
            "`'which/that'`), and parenthetical appositives requiring learned soft clause boundary "
            "detection (`0..4` events without relying solely on semicolons)."
        ),
        (
            "4. **Non-Canonical Argument Arity & OOV Proper Names (`#123` Guardrail)**: Open-domain "
            "beats include `0-arg` discourse transitions, `1-arg` intransitives, and `3-arg` "
            "ditransitives, plus unseen proper nouns/numbers/URLs that cannot live inside a fixed "
            "16k BPE semantic space and must continue routing through Left-Brain `ExactSpanPointerSimplex`."
        ),
    ]

    stage2b_ready = bool(
        gate_a["num_passed"] >= 5
        and gate_b["single_clause_modes"]["EN_ACTIVE"]["exact_match_acc"] >= 0.75
        and gate_b["single_clause_modes"]["EN_PASSIVE"]["exact_match_acc"] >= 0.75
    )

    return {
        "stage2b_readiness_verdict": (
            "READY_FOR_STAGE_2B_OPEN_DOMAIN_EXPANSION"
            if (gate_a["num_passed"] == 6 and gate_b["gate_b_passed"])
            else ("CONDITIONAL_READY_WITH_RESIDUAL_GAPS" if stage2b_ready else "NEEDS_ITERATION")
        ),
        "gate_a_missed_family_counts": missed_counts,
        "gate_a_missed_families": missed,
        "gate_b_en_active_verb_confusion_count": len(en_act_conf),
        "gate_b_en_passive_verb_confusion_count": len(en_pass_conf),
        "gate_b_en_active_verb_confusions": en_act_conf[:12],
        "gate_b_en_passive_verb_confusions": en_pass_conf[:12],
        "stage2b_open_domain_risks": stage2b_risks,
    }


# ---------------------------------------------------------------------------
# 5. Markdown Report Renderer & Full Stage 2A Pipeline Orchestrator
# ---------------------------------------------------------------------------


def _pct(v: float) -> str:
    return f"{100.0 * float(v):.1f}%"


def _load_ref_133_metrics(ref_json_path: str = DEFAULT_REF_133_REPORT_JSON) -> Dict[str, Any]:
    out = dict(REF_133_RUN2_METRICS)
    cand = ref_json_path if os.path.isabs(ref_json_path) else os.path.join(_REPO_ROOT, ref_json_path)
    if not os.path.isfile(cand):
        return out
    try:
        with open(cand, "r", encoding="utf-8") as f:
            d = json.load(f)
        chk = d["gate_a_zero_shot_132"]["checks"]
        gb_m = d["gate_b_nat_realizer"]["single_clause_modes"]
        out.update(
            {
                "T1_xling_4quad": float(chk["T1_xling_role_4quad"]["value"]),
                "T2_zh_passive": float(chk["T2_passive_voice_inv"]["zh_passive_acc"]),
                "T2_xling_enpass": float(chk["T2_passive_voice_inv"]["xling_act_to_enpass_acc"]),
                "T3_zh_dneg": float(chk["T3_double_neg_polarity"]["zh_dneg_acc"]),
                "T3_xling_pol": float(chk["T3_double_neg_polarity"]["xling_polarity_acc"]),
                "T4_zh_flip": float(chk["T4_two_clause_binding"]["zh_flip_vs_cross_acc"]),
                "T4_xling_bind": float(chk["T4_two_clause_binding"]["xling_binding_acc"]),
                "T5_svo_to_bei": float(chk["T5_tok_role_transfer"]["zh_svo_to_bei_acc"]),
                "T5_en_act_to_pass": float(chk["T5_tok_role_transfer"]["en_act_to_pass_acc"]),
                "T5_zh_to_en": float(chk["T5_tok_role_transfer"]["zh_all_to_en_all_acc"]),
                "h_sub_cos": float(chk["h_sub_32d_preservation"]["mean_cos"]),
                "gates_passed": int(d["gate_a_zero_shot_132"]["num_passed"]),
                "gate_b_zh_exact": float(gb_m["ZH_ACTIVE"]["exact_match_acc"]),
                "gate_b_en_active_exact": float(gb_m["EN_ACTIVE"]["exact_match_acc"]),
                "gate_b_en_passive_exact": float(gb_m["EN_PASSIVE"]["exact_match_acc"]),
            }
        )
    except Exception:
        pass
    return out


def render_stage2a_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = report["meta"]
    bank_a = report["distillation_bank_audit"]
    sc = report["pretrain_shortcut_audit"]
    b_tel = report["sonar_basis"]
    dist = report["concept_distillation"]
    rc1 = report["retrospective_check1"]
    tr = report["ug_syntax_training"]
    ste_b = tr.get("ste_bridge", {})
    ga = report["gate_a_zero_shot_132"]
    gb = report["gate_b_nat_realizer"]
    retro = report["self_critical_retrospective"]
    ref132 = report["comparisons"]["ref_132_frozen_p1v3"]
    ref133 = report["comparisons"]["ref_133_run2"]

    lines.append("# Stage 2A Bilingual Constituent Concept Cartridge Verification Report (#134)")
    lines.append("")
    lines.append(
        f"- **Backbone & Cartridge**: `{meta['ckpt_path']}` (step `{meta['global_step']}`) + "
        f"`{meta['cartridge_desc']}` (`{meta['cartridge_n_pieces']:,}` BPE pieces) on `{meta['device']}` "
        f"(total `{meta['total_elapsed_sec']:.2f}s`)"
    )
    lines.append(
        f"- **Zero-Leakage Guardrail (`#076`)**: **`{'PASS (0 overlap)' if bank_a['passed'] else 'FAIL'}`** "
        f"(`ZH={bank_a['num_zh_spans']:,}` spans, `EN={bank_a['num_en_spans']:,}` spans audited against "
        f"`{bank_a['blacklist_sentence_count']:,}` `#132` sentences, `{bank_a['blacklist_zh_content_count']}` ZH spans, "
        f"`{bank_a['blacklist_en_word_count']}` EN words; `#080` shortcut ceiling `{_pct(sc['max_shortcut_acc'])}`)"
    )
    zh_c_norm = b_tel.get("zh_center_norm", b_tel.get("shared_center_norm", 0.0))
    en_c_norm = b_tel.get("en_center_norm", b_tel.get("shared_center_norm", 0.0))
    lines.append(
        f"- **Per-Language Centered `SONAR_200` Basis (`SonarConceptBasis` v2)**: "
        f"`||mu_zh||={zh_c_norm:.3f}`, `||mu_en||={en_c_norm:.3f}` "
        f"(raw ZH/EN center cos `{b_tel['zh_en_raw_mean_cos']:.3f}`), top-64 var `{_pct(b_tel['explained_var_top64'])}`, "
        f"top-256 var `{_pct(b_tel['explained_var_top256'])}`, `#133` teacher pair cos `{b_tel['paired133_raw_sonar_cos']:.3f}` "
        f"-> **`64-D`: `{b_tel['paired133_proj64_sonar_cos']:.3f}`**"
    )
    lines.append(
        f"- **Zero-Residual Atomic BPE Anchor & Stiefel STE Bridge**: atomic max error "
        f"`{dist['atomic_zero_residual_max_err']:.2e}` across `{dist['num_atomic_en_words']:,}` words "
        f"(`composer_gate={dist['composer_gate_final']:.3f}`, `zh_ascii_blend_alpha={dist['zh_ascii_blend_alpha_final']:.3f}`, "
        f"Stiefel STE ridge/ortho cos `{ste_b.get('ste_ridge_cos', 0.0):.3f}` / `{ste_b.get('ste_ortho_cos', 0.0):.3f}`, "
        f"`||W W^T - I||={ste_b.get('orthonormal_max_err', 0.0):.2e}`)"
    )
    lines.append(
        f"- **Hard Gate A (`#132` Zero-Shot)**: **`{ga['num_passed']}/{ga['num_total']}` PASS** "
        f"(vs `#132` Frozen `P1 v3` `{ref132['gates_passed']}/6` and `#133` Run-2 `{ref133['gates_passed']}/6`; "
        f"`32-D h_sub` cos **`{ga['h_sub_preservation']['mean_cos']:.4f}`**)"
    )
    lines.append(
        f"- **Hard Gate B (`FrameNATRealizerProbe`, `N={gb['num_heldout_triples']}` Unseen Triples)**: "
        f"**`{'PASS' if gb['gate_b_passed'] else 'PARTIAL/FAIL'}`** "
        f"(ZH Active/Bei/Ba exact `{_pct(gb['single_clause_modes']['ZH_ACTIVE']['exact_match_acc'])}` / "
        f"`{_pct(gb['single_clause_modes']['ZH_PASSIVE_BEI']['exact_match_acc'])}` / "
        f"`{_pct(gb['single_clause_modes']['ZH_BA']['exact_match_acc'])}`; "
        f"EN Active/Passive exact **`{_pct(gb['single_clause_modes']['EN_ACTIVE']['exact_match_acc'])}`** / "
        f"**`{_pct(gb['single_clause_modes']['EN_PASSIVE']['exact_match_acc'])}`** vs `#133` `10.4% / 12.5%`)"
    )
    lines.append("")

    # Section 1: Retrospective Check 1
    lines.append("## 1. Built-In Retrospective Check 1: Concept Distillation Telemetry (BEFORE vs AFTER)")
    lines.append("")
    lines.append("| Diagnostic Slice | Count | BEFORE Stage 2A | AFTER Stage 2A (`#134`) | Delta |")
    lines.append("|---|---:|---:|---:|---:|")
    hz = dist["heldout_wild_zh"]
    he = dist["heldout_wild_en_multipiece"]
    t1e = rc1["zeroshot_132_t1_entities"]
    t1v = rc1["zeroshot_132_t1_verbs"]
    v3s = rc1["verbs_133_32way_zh_to_en3sg"]
    vpp = rc1["verbs_133_32way_zh_to_envpp"]
    lines.append(
        f"| Held-Out 10% Wild ZH -> `SONAR_200` `64-D` (Ridge -> MLP) | {dist['num_heldout_wild_zh']} | "
        f"cos `{hz['ridge_step0_cos']:.3f}` (R@1 `{_pct(hz['ridge_step0_top1_r1'])}`) | "
        f"**cos `{hz['final_cos']:.3f}`** (**R@1 `{_pct(hz['final_top1_r1'])}`**) | "
        f"`+{hz['final_cos'] - hz['ridge_step0_cos']:.3f}` |"
    )
    lines.append(
        f"| Held-Out 10% Wild Multi-Piece EN -> `SONAR_200` `64-D` (Base -> Composer) | {dist['num_heldout_wild_en_multipiece']} | "
        f"cos `{he['naive_bpe_base_cos']:.3f}` (R@1 `{_pct(he['naive_bpe_base_top1_r1'])}`) | "
        f"**cos `{he['composer_final_cos']:.3f}`** (**R@1 `{_pct(he['composer_final_top1_r1'])}`**) | "
        f"`+{he['composer_final_cos'] - he['naive_bpe_base_cos']:.3f}` |"
    )
    lines.append(
        f"| Zero-Shot `#132` `T1` Isolated Entities (`ZH <-> EN`) | {t1e['num_pairs']} | "
        f"cos `{t1e['before_cos']:.3f}` (R@1 `{_pct(t1e['before_top1_r1'])}`) | "
        f"**cos `{t1e['after_cos']:.3f}`** (**R@1 `{_pct(t1e['after_top1_r1'])}`**) | "
        f"`+{t1e['after_cos'] - t1e['before_cos']:.3f}` |"
    )
    lines.append(
        f"| Zero-Shot `#132` `T1` Isolated Verbs (`ZH <-> EN_3sg`) | {t1v['num_pairs']} | "
        f"cos `{t1v['before_cos']:.3f}` (R@1 `{_pct(t1v['before_top1_r1'])}`) | "
        f"**cos `{t1v['after_cos']:.3f}`** (**R@1 `{_pct(t1v['after_top1_r1'])}`**) | "
        f"`+{t1v['after_cos'] - t1v['before_cos']:.3f}` |"
    )
    lines.append(
        f"| `#133` 32 Bare Verbs `ZH -> EN_3sg` (32-Way Retrieval) | 32 | "
        f"cos `{v3s['before_cos']:.3f}` (R@1 `{_pct(v3s['before_top1_r1'])}`) | "
        f"**cos `{v3s['after_cos']:.3f}`** (**R@1 `{_pct(v3s['after_top1_r1'])}`**) | "
        f"`+{100.0 * (v3s['after_top1_r1'] - v3s['before_top1_r1']):.1f}pp` |"
    )
    lines.append(
        f"| `#133` 32 Bare Verbs `ZH -> EN_vpp` (32-Way Retrieval) | 32 | "
        f"cos `{vpp['before_cos']:.3f}` (R@1 `{_pct(vpp['before_top1_r1'])}`) | "
        f"**cos `{vpp['after_cos']:.3f}`** (**R@1 `{_pct(vpp['after_top1_r1'])}`**) | "
        f"`+{100.0 * (vpp['after_top1_r1'] - vpp['before_top1_r1']):.1f}pp` |"
    )
    lines.append("")

    # Section 2: Hard Gate A Side-by-Side (#132 vs #133 vs #134)
    lines.append("## 2. Hard Gate A (`#132` Zero-Shot): `#132` Frozen `P1 v3` vs `#133` Run-2 vs `#134` Stage 2A")
    lines.append("")
    lines.append(
        "| Gate Check / Metric | `#132` Frozen `P1 v3` | `#133` P1-UG Run-2 | `#134` Stage 2A | Target | Status |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    chk = ga["checks"]
    rows_ga = [
        (
            "`T1` Cross-Lingual 4-Quad Role",
            _pct(ref132["T1_xling_4quad"]),
            _pct(ref133["T1_xling_4quad"]),
            _pct(chk["T1_xling_role_4quad"]["value"]),
            ">= 75.0%",
            chk["T1_xling_role_4quad"]["passed"],
        ),
        (
            "`T2` ZH `被` Passive / `ZH_Act -> EN_Pass`",
            f"{_pct(ref132['T2_zh_passive'])} / {_pct(ref132['T2_xling_enpass'])}",
            f"{_pct(ref133['T2_zh_passive'])} / {_pct(ref133['T2_xling_enpass'])}",
            f"{_pct(chk['T2_passive_voice_inv']['zh_passive_acc'])} / {_pct(chk['T2_passive_voice_inv']['xling_act_to_enpass_acc'])}",
            ">= 75.0%",
            chk["T2_passive_voice_inv"]["passed"],
        ),
        (
            "`T3` ZH Double-Neg / XLing Polarity",
            f"{_pct(ref132['T3_zh_dneg'])} / {_pct(ref132['T3_xling_pol'])}",
            f"{_pct(ref133['T3_zh_dneg'])} / {_pct(ref133['T3_xling_pol'])}",
            f"{_pct(chk['T3_double_neg_polarity']['zh_dneg_acc'])} / {_pct(chk['T3_double_neg_polarity']['xling_polarity_acc'])}",
            ">= 75.0%",
            chk["T3_double_neg_polarity"]["passed"],
        ),
        (
            "`T4` 2-Clause Flip / XLing Graph Binding",
            f"{_pct(ref132['T4_zh_flip'])} / {_pct(ref132['T4_xling_bind'])}",
            f"{_pct(ref133['T4_zh_flip'])} / {_pct(ref133['T4_xling_bind'])}",
            f"{_pct(chk['T4_two_clause_binding']['zh_flip_vs_cross_acc'])} / {_pct(chk['T4_two_clause_binding']['xling_binding_acc'])}",
            ">= 75.0%",
            chk["T4_two_clause_binding"]["passed"],
        ),
        (
            "`T5` Token Role (`BEI` / `EN_PASS` / `ZH->EN`)",
            f"{_pct(ref132['T5_svo_to_bei'])} / {_pct(ref132['T5_en_act_to_pass'])} / {_pct(ref132['T5_zh_to_en'])}",
            f"{_pct(ref133['T5_svo_to_bei'])} / {_pct(ref133['T5_en_act_to_pass'])} / {_pct(ref133['T5_zh_to_en'])}",
            f"{_pct(chk['T5_tok_role_transfer']['zh_svo_to_bei_acc'])} / {_pct(chk['T5_tok_role_transfer']['en_act_to_pass_acc'])} / {_pct(chk['T5_tok_role_transfer']['zh_all_to_en_all_acc'])}",
            ">= 65.0%",
            chk["T5_tok_role_transfer"]["passed"],
        ),
        (
            "`32-D h_sub` Vocal-Cord Cosine",
            f"{ref132['h_sub_cos']:.4f}",
            f"{ref133['h_sub_cos']:.4f}",
            f"{chk['h_sub_32d_preservation']['mean_cos']:.4f}",
            ">= 0.9950",
            chk["h_sub_32d_preservation"]["passed"],
        ),
    ]
    for label, c132, c133, c134, tgt_s, ok in rows_ga:
        lines.append(f"| {label} | {c132} | {c133} | **{c134}** | {tgt_s} | **{'PASS' if ok else 'FAIL'}** |")
    lines.append(
        f"| **Total Hard Gate A Score** | **`{ref132['gates_passed']}/6`** | **`{ref133['gates_passed']}/6`** | "
        f"**`{ga['num_passed']}/{ga['num_total']}`** | **`6/6`** | "
        f"**{'PASS' if ga['num_passed'] == ga['num_total'] else 'PARTIAL'}** |"
    )
    lines.append("")

    # Section 3: Hard Gate B with Separate Noun vs Verb Accuracy
    lines.append("## 3. Hard Gate B: `FrameNATRealizerProbe` (Separate Noun Agent/Patient vs Verb Translation Acc)")
    lines.append("")
    lines.append(
        "| Mode | Triples | Agent Noun Acc | Patient Noun Acc | Noun Pair Acc | **Verb Translation Acc** | Role-Order Acc | Token Acc | **Exact Full-Seq Match** |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m_name, mm in gb["single_clause_modes"].items():
        lines.append(
            f"| `{m_name}` | {mm['num_heldout_triples']} | {_pct(mm['agent_noun_acc'])} | "
            f"{_pct(mm['patient_noun_acc'])} | {_pct(mm['noun_pair_acc'])} | "
            f"**{_pct(mm['verb_translation_acc'])}** | {_pct(mm['role_order_acc'])} | "
            f"{_pct(mm['token_acc'])} | **{_pct(mm['exact_match_acc'])}** |"
        )
    lines.append("")
    tc = gb["two_clause_graph"]
    lines.append(
        f"- **2-Clause Flipped Graph (`C2；C1` -> canonical `C1；C2`, `N={tc['num_heldout_graphs']}`)**: "
        f"ZH Binding **`{_pct(tc['zh_graph_binding_acc'])}`** (Cross-Bind Err **`{_pct(tc['zh_cross_binding_error_rate'])}`**), "
        f"EN Binding **`{_pct(tc['en_graph_binding_acc'])}`** (Cross-Bind Err **`{_pct(tc['en_cross_binding_error_rate'])}`**)"
    )
    lines.append("")
    lines.append("### Parallel NAT Realization Showcase from Single `ZH_SVO` `z_ug` (Held-Out Unseen Triples)")
    lines.append("")
    lines.append("| Input (`ZH_SVO` only) | `(ZH, PASSIVE_BEI)` | `(EN, ACTIVE)` | `(EN, PASSIVE)` |")
    lines.append("|---|---|---|---|")
    for ex in gb["showcase_single_clause"]:
        lines.append(
            f"| `{ex['input_zh_svo']}` | `{ex['decoded_zh_passive_bei']}` | "
            f"`{ex['decoded_en_active']}` | `{ex['decoded_en_passive']}` |"
        )
    lines.append("")

    # Section 4: Mandatory Self-Critical Retrospective Section
    lines.append("## 4. Self-Critical Retrospective & Stage 2B Open-Domain Readiness Audit")
    lines.append("")
    lines.append(
        f"- **Verdict**: **`{retro['stage2b_readiness_verdict']}`** "
        f"(mode `{tr.get('mounting_mode', 'coupled')}`, `ug_seed={tr.get('ug_seed', 'n/a')}`, "
        f"`backbone_lr_scale={tr.get('backbone_lr_scale', 0.08):.3f}`, "
        f"`P1-UG` frozen params `{tr['frozen_params']:,}`, syntax trainable params `{tr['trainable_params']:,}`, "
        f"syntax elapsed `{tr['elapsed_sec']:.1f}s`, pre-mount spans `{tr.get('pre_mount_span_cache_entries', 0):,}`, "
        f"Pass-2 cached unique spans `{tr['span_cache_entries']:,}`)"
    )
    mc = retro["gate_a_missed_family_counts"]
    lines.append(
        f"- **Remaining `#132` `T1..T4` Missed Families (`raw` `frame_set_cosine`)**: "
        f"`T1={mc.get('T1', 0)}/24`, `T2={mc.get('T2', 0)}/16`, `T3={mc.get('T3', 0)}/16`, `T4={mc.get('T4', 0)}/16`"
    )
    for suite_k in ("T1", "T2", "T3", "T4"):
        items = retro["gate_a_missed_families"].get(suite_k, [])
        if items:
            sample_ids = ", ".join(f"`{it['id']}`" for it in items[:6])
            lines.append(f"  - `{suite_k}` residual misses: {sample_ids}")
            first_it = items[0]
            lines.append(f"    - Diagnostic sample `{first_it['id']}`: `{json.dumps(first_it, ensure_ascii=False)}`")

    lines.append(
        f"- **Remaining Gate B English Verb Confusions (`N=48` Held-Out Triples)**: "
        f"`EN_ACTIVE={retro['gate_b_en_active_verb_confusion_count']}`, "
        f"`EN_PASSIVE={retro['gate_b_en_passive_verb_confusion_count']}`"
    )
    for mode_label, conf_list in (
        ("EN_ACTIVE", retro["gate_b_en_active_verb_confusions"]),
        ("EN_PASSIVE", retro["gate_b_en_passive_verb_confusions"]),
    ):
        for cf in conf_list[:5]:
            lines.append(
                f"  - `{mode_label}`: `{cf['input_zh_svo']}` (`{cf['zh_verb']}`) -> "
                f"expected `{cf['gold_verb']}`, decoded `{cf['pred_verb']}` (`{cf['decoded']}`)"
            )

    lines.append("")
    lines.append("### Honest Stage 2B Open-Domain Architectural Risks")
    lines.append("")
    for risk_line in retro["stage2b_open_domain_risks"]:
        lines.append(f"- {risk_line}")
    lines.append("")

    return "\n".join(lines)


def run_stage2a_pipeline(
    backbone: HolographicCharEncoderV3CUDA,
    cartridge: AlphaBPECartridge,
    tokenizer: Any,
    device: torch.device,
    out_dir: Optional[str] = None,
    cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
    corpus_paths: Sequence[str] = (DEFAULT_PLANB_CORPUS_PATH, DEFAULT_COT_CORPUS_PATH),
    sonar_model: str = DEFAULT_SONAR_MODEL,
    sonar_teacher: Optional[Any] = None,
    rebuild_cache: bool = False,
    local_files_only: bool = True,
    ckpt_path: str = "synthetic_in_memory",
    cartridge_desc: str = "in_memory_bpe_cartridge",
    global_step: int = 0,
    target_zh_spans: int = 5200,
    target_en_multipiece: int = 4500,
    target_en_atomic: int = 1000,
    target_en_phrases: int = 1500,
    distill_steps: int = 600,
    distill_batch_size: int = 256,
    distill_lr: float = 1.5e-3,
    ridge_lambda: float = 50.0,
    ug_steps: int = 650,
    ug_lr: float = 1.2e-3,
    backbone_lr_scale: float = 0.08,
    ug_seed: int = 133,
    nat_steps: int = 900,
    nat_lr: float = 2.0e-3,
    unfreeze_top_layers: int = 2,
    d_rel: int = 256,
    d_comp: int = 256,
    zh_hidden_dim: int = 512,
    seed: int = 134,
    log_every: int = 100,
    t5_max_items_per_split: Optional[int] = None,
    ref_133_report_json: str = DEFAULT_REF_133_REPORT_JSON,
) -> Dict[str, Any]:
    """Execute full Stage 2A zero-leakage bank -> SONAR cache -> distillation -> autonomous P1-UG ->
    zero-shot cartridge hot-mount -> Gate A/B.
    """
    t_start = time.time()
    set_seed(seed)
    backbone = backbone.float().to(device).eval()

    blacklist = verify133.build_132_hard_blacklist(tokenizer=tokenizer)
    audit_rng = random.Random(seed + 7)
    audit_samples = [
        it["text"]
        for _ in range(12)
        for it in verify133.sample_structural_training_batch(
            audit_rng,
            tokenizer=tokenizer,
            vocab_size=int(backbone.vocab_size),
            pad_id=int(backbone.pad_token_id),
        )
    ]
    train133_leak_audit = verify133.audit_zero_leakage(
        blacklist, sampled_train_sentences=audit_samples
    )

    bank = build_stage2a_distillation_bank(
        cartridge=cartridge,
        blacklist=blacklist,
        corpus_paths=corpus_paths,
        target_zh_spans=target_zh_spans,
        target_en_multipiece=target_en_multipiece,
        target_en_atomic=target_en_atomic,
        target_en_phrases=target_en_phrases,
        include_133_concepts=True,
    )
    shortcut_report = verify133.run_pretrain_shortcut_audit(
        tokenizer=tokenizer,
        vocab_size=int(backbone.vocab_size),
        pad_id=int(backbone.pad_token_id),
    )

    # -----------------------------------------------------------------------
    # Step A (Pristine Frozen `backbone`): Offline SONAR Cache, Cartridge
    # Distillation, Retrospective Check 1, and Frozen `#132` Baseline Features
    # -----------------------------------------------------------------------
    sonar_cache = build_or_load_sonar_stage2a_cache(
        cartridge=cartridge,
        bank=bank,
        device=device,
        cache_dir=cache_dir,
        sonar_model=sonar_model,
        sonar_teacher=sonar_teacher,
        batch_size=256,
        rebuild_cache=rebuild_cache,
        local_files_only=local_files_only,
    )

    concept_head, distill_telemetry = distill_stage2a_concept_head(
        backbone=backbone,
        cartridge=cartridge,
        sonar_cache=sonar_cache,
        tokenizer=tokenizer,
        device=device,
        distill_steps=distill_steps,
        batch_size=distill_batch_size,
        lr=distill_lr,
        ridge_lambda=ridge_lambda,
        d_comp=d_comp,
        zh_hidden_dim=zh_hidden_dim,
        seed=seed,
        log_every=max(0, int(log_every)),
    )

    wild_first = corpus_paths[0] if corpus_paths else ""
    retro_check1 = evaluate_before_vs_after_concept_alignment(
        backbone=backbone,
        concept_head=concept_head,
        tokenizer=tokenizer,
        device=device,
        blacklist=blacklist,
        wild_corpus_path=wild_first,
    )

    all_132_texts = probe132.collect_all_t1_to_t4_texts()
    frozen_feat = probe132.extract_p1v3_benchmark_features(
        all_132_texts,
        encoder=backbone,
        tokenizer=tokenizer,
        device=device,
    )
    frozen_zgod_map = frozen_feat["vectors_by_repr"]["p1_z_god"]

    # -----------------------------------------------------------------------
    # Bug Fix 3 (Task 134 Run-2 Analysis — Decoupling Autonomous Pass-1 UG
    # Syntax Training from Zero-Shot Pass-2 On-Demand Cartridge Hot-Mounting):
    #   1) Problem Solved:
    #      Coupling the nonlinear BPE/MLP `MountableBilingualConceptHead` into
    #      Pass-1 syntax training while cutting `backbone_lr_scale` (`0.08 ->
    #      0.06 -> 0.045`) starved `backbone.layers[4..5]` from escaping frozen
    #      `P1 v3`'s `0.8%` `EN_PASS` basin (`T5 EN_PASS` collapsed `99.2% ->
    #      19.5% -> 2.3%`, degrading `h_sub` to `0.9907` and `Gate B ZH` to
    #      `43.8%`), and violated Chomskyan Autonomy of Syntax & Requirement
    #      `#44` (true on-demand cartridge mounting without re-training syntax).
    #   2) Resolution Logic:
    #      - Step B: Reset RNG (`set_seed(ug_seed)`, default `133`), instantiate
    #        `P1UGRoleFrameEncoder` (snapshotting pristine `frozen_top_layers` /
    #        `frozen_final_ln`), and train Pass-1 UG syntax autonomously via
    #        `verify133.train_p1_ug_encoder` (`backbone_lr_scale=0.08`, `0`
    #        BPE/SONAR dependency).
    #      - Step C: Zero-shot hot-mount `concept_head` onto Pass-2 via
    #        `attach_bilingual_concept_head` (`0` post-mount syntax gradient
    #        steps; Pass-1 `tok_role_logits`, `clause_head_logits`,
    #        `frame_polarity`, and `h_sub` remain bit-identical while Pass-2
    #        `frames` & `embed_span_id_sequences` switch immediately to the
    #        `SONAR_200`-distilled bilingual concept cartridge).
    #   3) Subsequent Development Caveats:
    #      Always run Step A (`distill_stage2a_concept_head`, `retro_check1`,
    #      `extract_p1v3_benchmark_features`) BEFORE Step B modifies
    #      `backbone.layers[n_freeze:]` in place; after Step B, Pass-2 uses
    #      `ug_encoder.frozen_top_layers` / `frozen_final_ln`, preserving
    #      bit-exact frozen `P1 v3` constituent features.
    # -----------------------------------------------------------------------
    set_seed(int(ug_seed))
    ug_encoder = ug_mod.P1UGRoleFrameEncoder(
        backbone=backbone,
        unfreeze_top_layers=unfreeze_top_layers,
        d_rel=d_rel,
    ).to(device)

    auton_ug_report = verify133.train_p1_ug_encoder(
        ug_encoder=ug_encoder,
        tokenizer=tokenizer,
        device=device,
        blacklist=blacklist,
        wild_corpus_path=wild_first,
        steps=ug_steps,
        lr=ug_lr,
        backbone_lr_scale=backbone_lr_scale,
        seed=int(ug_seed),
        log_every=log_every,
    )
    pre_mount_span_cache_entries = len(ug_encoder._span_concept_cache)
    pre_mount_frozen_params = int(auton_ug_report["frozen_params"])

    # Step C: Zero-Shot On-Demand Cartridge Hot-Mount (`0` post-mount syntax steps!)
    cart_mod.attach_bilingual_concept_head(
        ug_encoder,
        concept_head=concept_head,
        char_tokenizer=tokenizer,
        freeze_concept_head=True,
    )
    ste_sample_items = _build_ste_bridge_sample_items(
        tokenizer=tokenizer,
        vocab_size=int(ug_encoder.vocab_size),
        pad_id=int(ug_encoder.pad_token_id),
    )
    ste_stats = cart_mod.calibrate_ste_bridge_to_concept_head(
        ug_encoder,
        sample_items=ste_sample_items,
        device=device,
    )
    ug_encoder.eval()

    post_mount_trainable = sum(p.numel() for p in ug_encoder.parameters() if p.requires_grad)
    post_mount_frozen = sum(p.numel() for p in ug_encoder.parameters() if not p.requires_grad)
    concept_head_buffers = sum(b.numel() for b in concept_head.buffers())

    ug_train_report: Dict[str, Any] = {
        "mounting_mode": "autonomous_syntax_then_zeroshot_hot_mount",
        "post_mount_syntax_steps": 0,
        "ug_seed": int(ug_seed),
        "steps": int(auton_ug_report["steps"]),
        "backbone_lr_scale": float(backbone_lr_scale),
        "elapsed_sec": float(auton_ug_report["elapsed_sec"]),
        "trainable_params": int(post_mount_trainable),
        "frozen_params": int(post_mount_frozen),
        "pre_mount_frozen_params": pre_mount_frozen_params,
        "concept_head_buffers_numel": int(concept_head_buffers),
        "pre_mount_span_cache_entries": int(pre_mount_span_cache_entries),
        "span_cache_entries": len(ug_encoder._span_concept_cache),
        "autonomous_pca_calibration": auton_ug_report.get("calibration", {}),
        "ste_bridge": ste_stats,
        "history": auton_ug_report["history"],
    }

    # Step D: Evaluate Hard Gate A & Hard Gate B on the zero-shot hot-mounted `ug_encoder`
    gate_a_report = evaluate_hard_gate_a_stage2a(
        ug_encoder=ug_encoder,
        frozen_p1_zgod_map=frozen_zgod_map,
        tokenizer=tokenizer,
        device=device,
        t5_max_items_per_split=t5_max_items_per_split,
    )

    gate_b_report = train_and_evaluate_hard_gate_b_stage2a(
        ug_encoder=ug_encoder,
        tokenizer=tokenizer,
        device=device,
        nat_steps=nat_steps,
        nat_lr=nat_lr,
        nat_d_dec=min(256, max(64, int(d_rel))),
        seed=seed + 2,
    )
    ug_train_report["span_cache_entries"] = len(ug_encoder._span_concept_cache)

    retrospective = build_self_critical_retrospective(
        distill_telemetry=distill_telemetry,
        retro_check1=retro_check1,
        gate_a=gate_a_report,
        gate_b=gate_b_report,
    )

    total_elapsed = float(time.time() - t_start)
    report: Dict[str, Any] = {
        "meta": {
            "task_id": "stage2a_bilingual_constituent_concept_cartridge_134",
            "ckpt_path": ckpt_path,
            "cartridge_desc": cartridge_desc,
            "cartridge_n_pieces": int(cartridge.n_pieces),
            "global_step": int(global_step),
            "device": str(device),
            "sonar_cache_path": sonar_cache.get("cache_path", ""),
            "sonar_cache_hit": bool(sonar_cache.get("cache_hit", False)),
            "sonar_cache_elapsed_sec": float(sonar_cache.get("elapsed_sec", 0.0)),
            "arch_config": ug_encoder.get_config(),
            "total_elapsed_sec": total_elapsed,
        },
        "train133_zero_leakage_audit": train133_leak_audit,
        "distillation_bank_audit": bank["audit"],
        "distillation_bank_counts": {
            "zh_total": len(bank["zh_mined"]["all_spans"]),
            "zh_train133": len(bank["zh_mined"]["train133_spans"]),
            "zh_wild": len(bank["zh_mined"]["wild_spans"]),
            "zh_rejected_blacklist": bank["zh_mined"]["rejected_blacklist_count"],
            "en_total": len(bank["en_mined"]["all_spans"]),
            "en_train133": len(bank["en_mined"]["train133_spans"]),
            "en_wild_multipiece": len(bank["en_mined"]["wild_multipiece_words"]),
            "en_wild_atomic": len(bank["en_mined"]["wild_atomic_words"]),
            "en_wild_phrases": len(bank["en_mined"]["wild_phrases"]),
            "en_rejected_blacklist": bank["en_mined"]["rejected_blacklist_count"],
            "corpus_sources_used": bank["zh_mined"]["sources_used"],
        },
        "pretrain_shortcut_audit": shortcut_report,
        "sonar_basis": sonar_cache["basis_telemetry"],
        "concept_distillation": distill_telemetry,
        "retrospective_check1": retro_check1,
        "ug_syntax_training": ug_train_report,
        "comparisons": {
            "ref_132_frozen_p1v3": dict(REF_132_FROZEN_P1V3_METRICS),
            "ref_133_run2": _load_ref_133_metrics(ref_133_report_json),
        },
        "gate_a_zero_shot_132": gate_a_report,
        "gate_b_nat_realizer": gate_b_report,
        "self_critical_retrospective": retrospective,
    }

    md_text = render_stage2a_markdown_report(report)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json_path = os.path.join(out_dir, "stage2a_report.json")
        md_path = os.path.join(out_dir, "stage2a_report.md")
        ckpt_head_path = os.path.join(out_dir, "stage2a_concept_head.pt")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        torch.save(
            {
                "basis_state_dict": sonar_cache["basis_state_dict"],
                "concept_head_state_dict": {
                    k: v.detach().cpu() for k, v in concept_head.state_dict().items()
                },
                "cartridge_n_pieces": int(cartridge.n_pieces),
            },
            ckpt_head_path,
        )
        report["meta"]["report_json_path"] = json_path
        report["meta"]["report_md_path"] = md_path
        report["meta"]["concept_head_ckpt_path"] = ckpt_head_path

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2A Bilingual Constituent Concept Cartridge Distillation & Verification (#134)."
    )
    parser.add_argument(
        "--p1_ckpt",
        type=str,
        default="checkpoints/p1_v3/charencoder_pt_v3_best",
        help="Path to frozen Phase 1 v3 checkpoint directory.",
    )
    parser.add_argument(
        "--cartridge_dir",
        type=str,
        default=DEFAULT_CARTRIDGE_DIR,
        help="Path to #125 AlphaBPECartridge directory (`checkpoints/p15_cartridge_omni16k`).",
    )
    parser.add_argument(
        "--sonar_model",
        type=str,
        default=DEFAULT_SONAR_MODEL,
        help="Local offline HuggingFace model ID/path for `SONAR_200`.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=DEFAULT_CACHE_DIR,
        help="Directory for `sonar_stage2a_cache.pt`.",
    )
    parser.add_argument(
        "--rebuild_cache",
        action="store_true",
        help="Force re-encoding `sonar_stage2a_cache.pt` even if a matching cache exists.",
    )
    parser.add_argument(
        "--planb_corpus_path",
        type=str,
        default=DEFAULT_PLANB_CORPUS_PATH,
        help="Path to `corpus_planb_50k.jsonl`.",
    )
    parser.add_argument(
        "--cot_corpus_path",
        type=str,
        default=DEFAULT_COT_CORPUS_PATH,
        help="Path to `reasoning_cot_v6_sample_4k.jsonl`.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="experiments/zgod_chomsky_129/results/stage2a_concept_cartridge_134",
        help="Output directory for `stage2a_report.{json,md}` and `stage2a_concept_head.pt`.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--target_zh_spans", type=int, default=5200)
    parser.add_argument("--target_en_multipiece", type=int, default=4500)
    parser.add_argument("--target_en_atomic", type=int, default=1000)
    parser.add_argument("--target_en_phrases", type=int, default=1500)
    parser.add_argument("--distill_steps", type=int, default=600)
    parser.add_argument("--distill_batch_size", type=int, default=256)
    parser.add_argument("--distill_lr", type=float, default=1.5e-3)
    parser.add_argument("--ridge_lambda", type=float, default=50.0)
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--nat_steps", type=int, default=900)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--backbone_lr_scale", type=float, default=0.08)
    parser.add_argument(
        "--ug_seed",
        type=int,
        default=133,
        help="RNG seed for autonomous Pass-1 P1-UG syntax training (matching #133).",
    )
    parser.add_argument("--nat_lr", type=float, default=2.0e-3)
    parser.add_argument("--unfreeze_top_layers", type=int, default=2)
    parser.add_argument("--d_rel", type=int, default=256)
    parser.add_argument("--d_comp", type=int, default=256)
    parser.add_argument("--zh_hidden_dim", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument(
        "--synthetic_tiny",
        action="store_true",
        help="Run with offline `StubSonarTeacher`, synthetic BPE cartridge, and tiny backbone.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    set_seed(args.seed)
    device = probe132.resolve_probe_device(args.device)
    tokenizer = CharTokenizer()

    if args.synthetic_tiny:
        backbone = HolographicCharEncoderV3CUDA(
            vocab_size=8000,
            d_model=64,
            n_heads=4,
            n_layers=6,
            z_dim=64,
            d_sub=32,
            num_slots=8,
            slot_code_dim=16,
        ).eval()
        cartridge = cart_mod.build_synthetic_bpe_cartridge(char_tok=tokenizer)
        groups = [[r["zh"], r["en"]] for r in collect_133_bilingual_concept_pairs()]
        stub_sonar: Optional[Any] = cart_mod.StubSonarTeacher(
            hidden_size=256, concept_groups=groups
        )
        ckpt_desc = "synthetic_tiny_v3"
        cart_desc = "synthetic_bpe_cartridge"
        step = 0
        corpus_paths: Sequence[str] = ()
        cache_dir = ""
    else:
        bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device=device)
        backbone = bundle["encoder"]
        ckpt_desc = str(bundle["ckpt_path"])
        step = int(bundle["global_step"])
        cartridge = AlphaBPECartridge.load(args.cartridge_dir, char_tok=tokenizer)
        cart_desc = str(args.cartridge_dir)
        stub_sonar = None
        corpus_paths = (args.planb_corpus_path, args.cot_corpus_path)
        cache_dir = args.cache_dir

    report = run_stage2a_pipeline(
        backbone=backbone,
        cartridge=cartridge,
        tokenizer=tokenizer,
        device=device,
        out_dir=args.out_dir,
        cache_dir=cache_dir,
        corpus_paths=corpus_paths,
        sonar_model=args.sonar_model,
        sonar_teacher=stub_sonar,
        rebuild_cache=args.rebuild_cache,
        local_files_only=True,
        ckpt_path=ckpt_desc,
        cartridge_desc=cart_desc,
        global_step=step,
        target_zh_spans=args.target_zh_spans,
        target_en_multipiece=args.target_en_multipiece,
        target_en_atomic=args.target_en_atomic,
        target_en_phrases=args.target_en_phrases,
        distill_steps=args.distill_steps,
        distill_batch_size=args.distill_batch_size,
        distill_lr=args.distill_lr,
        ridge_lambda=args.ridge_lambda,
        ug_steps=args.steps,
        ug_lr=args.lr,
        backbone_lr_scale=args.backbone_lr_scale,
        ug_seed=args.ug_seed,
        nat_steps=args.nat_steps,
        nat_lr=args.nat_lr,
        unfreeze_top_layers=args.unfreeze_top_layers,
        d_rel=args.d_rel,
        d_comp=args.d_comp,
        zh_hidden_dim=args.zh_hidden_dim,
        seed=args.seed,
        log_every=args.log_every,
    )
    ga = report["gate_a_zero_shot_132"]
    gb = report["gate_b_nat_realizer"]
    en_act = gb["single_clause_modes"]["EN_ACTIVE"]
    en_pas = gb["single_clause_modes"]["EN_PASSIVE"]
    print(
        f"[Stage 2A #134] Done in {report['meta']['total_elapsed_sec']:.2f}s on {device} | "
        f"GateA={ga['num_passed']}/{ga['num_total']} (h_sub={ga['h_sub_preservation']['mean_cos']:.4f}) | "
        f"GateB={'PASS' if gb['gate_b_passed'] else 'PARTIAL'} "
        f"(EN_ACT exact={100.0 * en_act['exact_match_acc']:.1f}% verb={100.0 * en_act['verb_translation_acc']:.1f}%, "
        f"EN_PASS exact={100.0 * en_pas['exact_match_acc']:.1f}% verb={100.0 * en_pas['verb_translation_acc']:.1f}%) | "
        f"Out={args.out_dir}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
