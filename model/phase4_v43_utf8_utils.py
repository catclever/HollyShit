"""Phase 4 v4.3/v4.5 UTF-8 Byte-Safety, Bilingual Token-Budget Chunking & Best-of-K Reranking.

Provides production utilities for `SimplexFlowBrocaV43`:
  - `split_into_micro_chunks_by_tokens`: Legacy lossless micro-chunking bounded by exact tokenizer
    token count (never splits multi-byte UTF-8 characters across beats).
  - `is_cjk_dominant` & `split_into_bilingual_micro_chunks`: Script-aware bilingual semantic-density
    micro-chunker (CJK <= 12 tokens with embedded Latin/digit word protection; English <= 36 tokens
    whole-word phrase chunking).
  - `load_en_lexicon`, `extract_allowlist_words`, `score_english_lexicon_validity`: Zero-parameter
    deterministic English lexicon validity scoring with prompt/context entity allowlisting.
  - `decode_simplex_utf8_viterbi`: Exact 8-state RFC 3629 UTF-8 Viterbi decoder over
    simplex probability trajectories `(B, L, V)` guaranteeing 100% strict UTF-8 validity.
  - `sample_simplex_best_of_k_p1`: Batched Best-of-K trajectory sampling with direct
    `encoder.encode_dual` `z_god` cosine-similarity reranking + optional whole-word atomic locking
    and English lexicon penalty reranking.
"""

from __future__ import annotations

import functools
import gzip
import os
import re
from typing import AbstractSet, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    "split_into_micro_chunks_by_tokens",
    "is_cjk_dominant",
    "split_into_bilingual_micro_chunks",
    "load_en_lexicon",
    "extract_allowlist_words",
    "score_english_lexicon_validity",
    "decode_simplex_utf8_viterbi",
    "sample_simplex_best_of_k_p1",
]

_PRIMARY_DELIMS = set("。！？!?；;\n")
_SECONDARY_DELIMS = set("，,：:、")
_ASCII_DELIMS = set(" \t()[]{}/=+-")
_CLOSING_CHARS = set("”\"’')）】]』》")

_ALLOWLIST_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EN_CANDIDATE_WORD_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]+(?:'[A-Za-z]+)?(?![A-Za-z0-9])")

_COMMON_CONTRACTIONS: FrozenSet[str] = frozenset({
    "ain't", "aren't", "can't", "couldn't", "didn't", "doesn't", "don't",
    "hadn't", "hasn't", "haven't", "he'd", "he'll", "he's", "i'd", "i'll",
    "i'm", "i've", "isn't", "it'd", "it'll", "it's", "let's", "ma'am",
    "mightn't", "mustn't", "needn't", "o'clock", "shan't", "she'd", "she'll",
    "she's", "shouldn't", "that'd", "that'll", "that's", "there'd", "there'll",
    "there's", "they'd", "they'll", "they're", "they've", "wasn't", "we'd",
    "we'll", "we're", "we've", "weren't", "what'll", "what're", "what's",
    "what've", "where's", "who'd", "who'll", "who're", "who's", "who've",
    "won't", "wouldn't", "y'all", "you'd", "you'll", "you're", "you've",
})

_CONTRACTION_AUX_STEMS: FrozenSet[str] = frozenset({
    "do", "does", "did", "is", "are", "was", "were", "has", "have", "had",
    "would", "could", "should", "must", "need", "might", "dare", "ca", "wo", "sha", "ai",
})


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x4E00 <= code <= 0x9FFF)
        or (0x3400 <= code <= 0x4DBF)
        or (0x3000 <= code <= 0x303F)
        or (0xFF00 <= code <= 0xFFEF)
    )


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _is_ascii_alpha(ch: str) -> bool:
    code = ord(ch)
    return (65 <= code <= 90) or (97 <= code <= 122)


def _splits_ascii_word(text: str, idx: int) -> bool:
    """Return True iff slicing `text` at `idx` cuts inside a contiguous ASCII alnum/contraction word."""
    n = len(text)
    if idx <= 0 or idx >= n:
        return False
    left, right = text[idx - 1], text[idx]
    if _is_ascii_alnum(left) and _is_ascii_alnum(right):
        return True
    if left == "'" and idx >= 2 and _is_ascii_alpha(text[idx - 2]) and _is_ascii_alpha(right):
        return True
    if right == "'" and (idx + 1) < n and _is_ascii_alpha(left) and _is_ascii_alpha(text[idx + 1]):
        return True
    return False


def _ascii_word_bounds_at(text: str, idx: int) -> Tuple[int, int]:
    """Given `idx` inside an ASCII word (`_splits_ascii_word(text, idx)` is True), return `[start, end)`."""
    n = len(text)
    w_start = idx
    while w_start > 0 and _splits_ascii_word(text, w_start):
        w_start -= 1
    w_end = idx
    while w_end < n and _splits_ascii_word(text, w_end):
        w_end += 1
    return w_start, w_end


def is_cjk_dominant(text: str, threshold: float = 0.25) -> bool:
    """Return True if the ratio of CJK characters among non-whitespace chars is >= `threshold`."""
    if not text:
        return False
    cjk_cnt = 0
    non_ws = 0
    for ch in text:
        if not ch.isspace():
            non_ws += 1
            if _is_cjk_char(ch):
                cjk_cnt += 1
    if non_ws == 0:
        return False
    return (float(cjk_cnt) / float(non_ws)) >= float(threshold)


def split_into_micro_chunks_by_tokens(
    text: str,
    tokenizer: Any,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
) -> List[str]:
    """Losslessly split text into micro-chunks bounded by exact tokenizer token length.

    Guarantees:
      - `"".join(chunks) == text` (100% lossless)
      - Never splits a multi-byte character across chunks (always slices on char boundaries)
      - Every chunk has token length <= `max_chunk_tokens` (for `max_chunk_tokens >= 4`)
    """
    if not text:
        return []
    if max_chunk_tokens < 1:
        raise ValueError(f"max_chunk_tokens must be >= 1, got {max_chunk_tokens}")

    _ = target_chunk_tokens  # retained for API compatibility
    n = len(text)
    char_lens = [len(tokenizer.encode(ch, add_special_tokens=False)) for ch in text]
    pref = [0] * (n + 1)
    for i, cl in enumerate(char_lens):
        pref[i + 1] = pref[i] + cl

    if pref[n] <= max_chunk_tokens:
        return [text]

    min_tok = max(1, min(4, max_chunk_tokens // 2))
    ascii_min_tok = max(1, max_chunk_tokens // 2)
    spans: List[Tuple[int, int]] = []
    pos = 0

    while pos < n:
        if pref[n] - pref[pos] <= max_chunk_tokens:
            spans.append((pos, n))
            break

        end_max = pos
        while end_max < n and (pref[end_max + 1] - pref[pos]) <= max_chunk_tokens:
            end_max += 1
        if end_max == pos:
            end_max = pos + 1

        split_end = 0

        # Priority 1: latest primary delimiter with token sum >= min_tok
        for i in range(end_max - 1, pos - 1, -1):
            if (pref[i + 1] - pref[pos]) < min_tok:
                break
            if text[i] in _PRIMARY_DELIMS:
                end = i + 1
                while end < end_max and text[end] in _CLOSING_CHARS:
                    end += 1
                split_end = end
                break

        # Priority 2: latest secondary delimiter with token sum >= min_tok
        if split_end == 0:
            for i in range(end_max - 1, pos - 1, -1):
                if (pref[i + 1] - pref[pos]) < min_tok:
                    break
                if text[i] in _SECONDARY_DELIMS:
                    end = i + 1
                    while end < end_max and text[end] in _CLOSING_CHARS:
                        end += 1
                    split_end = end
                    break

        # Priority 3: latest ASCII space/delimiter past half-budget
        if split_end == 0:
            for i in range(end_max - 1, pos - 1, -1):
                if (pref[i + 1] - pref[pos]) < ascii_min_tok:
                    break
                if text[i] in _ASCII_DELIMS:
                    split_end = i + 1
                    break

        # Priority 4: hard slice at end_max (always on char boundary)
        if split_end == 0:
            split_end = end_max

        spans.append((pos, split_end))
        pos = split_end

    # Rebalance tiny trailing chunk (<= 2 tokens) when >= 2 chunks exist
    if len(spans) >= 2:
        s1, e1 = spans[-2]
        s2, e2 = spans[-1]
        if (pref[e2] - pref[s2]) <= 2:
            comb_toks = pref[e2] - pref[s1]
            if comb_toks <= max_chunk_tokens:
                spans[-2] = (s1, e2)
                spans.pop()
            else:
                half = comb_toks * 0.5
                best_mid = e1
                best_diff = float("inf")
                for mid in range(s1 + 1, e2):
                    lt = pref[mid] - pref[s1]
                    rt = pref[e2] - pref[mid]
                    if lt <= max_chunk_tokens and rt <= max_chunk_tokens:
                        diff = abs(lt - half)
                        if diff < best_diff:
                            best_diff = diff
                            best_mid = mid
                spans[-2] = (s1, best_mid)
                spans[-1] = (best_mid, e2)

    return [text[s:e] for s, e in spans]


def split_into_bilingual_micro_chunks(
    text: str,
    tokenizer: Any,
    target_zh_tokens: int = 10,
    max_zh_tokens: int = 12,
    target_en_tokens: int = 28,
    max_en_tokens: int = 36,
    cjk_ratio_threshold: float = 0.25,
) -> List[str]:
    """Losslessly split bilingual text into semantic-density micro-chunks.

    - CJK-dominant spans use `max_zh_tokens` (default 12), preserving exact clause granularity
      with `#098`/`#118` while protecting embedded ASCII alphanumeric words (`Lamborghini`, `AAPL`,
      `2008`) from ever being sliced mid-word.
    - ASCII/English-dominant spans use `max_en_tokens` (default 36, ~4-6 complete English words),
      breaking cleanly on clause/sentence delimiters or whole-word boundaries.
    - 100% lossless (`"".join(chunks) == text`) and never splits multi-byte UTF-8 characters.
    """
    if not text:
        return []
    if max_zh_tokens < 1 or max_en_tokens < 1:
        raise ValueError(
            f"max_zh_tokens ({max_zh_tokens}) and max_en_tokens ({max_en_tokens}) must be >= 1"
        )

    _ = target_zh_tokens  # retained for API symmetry
    eff_max_zh = int(max_zh_tokens)
    eff_max_en = max(int(max_en_tokens), eff_max_zh)
    eff_target_en = min(max(1, int(target_en_tokens)), eff_max_en)

    n = len(text)
    char_lens = [len(tokenizer.encode(ch, add_special_tokens=False)) for ch in text]
    pref = [0] * (n + 1)
    for i, cl in enumerate(char_lens):
        pref[i + 1] = pref[i] + cl

    min_zh_tok = max(1, min(4, eff_max_zh // 2))
    ascii_zh_min_tok = max(1, eff_max_zh // 2)
    min_en_tok = max(1, min(8, eff_max_en // 4))
    en_word_min_tok = max(1, eff_target_en // 2)

    spans: List[Tuple[int, int]] = []
    pos = 0

    while pos < n:
        end_zh = pos
        while end_zh < n and (pref[end_zh + 1] - pref[pos]) <= eff_max_zh:
            end_zh += 1
        if end_zh == pos:
            end_zh = pos + 1

        end_en = pos
        while end_en < n and (pref[end_en + 1] - pref[pos]) <= eff_max_en:
            end_en += 1
        if end_en == pos:
            end_en = pos + 1

        win_end = min(end_en, max(end_zh, min(n, pos + 12)))
        local_cjk = is_cjk_dominant(text[pos:win_end], threshold=cjk_ratio_threshold)

        if local_cjk:
            if (pref[n] - pref[pos]) <= eff_max_zh:
                spans.append((pos, n))
                break

            split_end = 0
            # Priority 1: latest primary delimiter with token sum >= min_zh_tok
            for i in range(end_zh - 1, pos - 1, -1):
                if (pref[i + 1] - pref[pos]) < min_zh_tok:
                    break
                if text[i] in _PRIMARY_DELIMS:
                    end = i + 1
                    while end < end_zh and text[end] in _CLOSING_CHARS and not _splits_ascii_word(text, end + 1):
                        end += 1
                    if not _splits_ascii_word(text, end):
                        split_end = end
                        break

            # Priority 2: latest secondary delimiter with token sum >= min_zh_tok
            if split_end == 0:
                for i in range(end_zh - 1, pos - 1, -1):
                    if (pref[i + 1] - pref[pos]) < min_zh_tok:
                        break
                    if text[i] in _SECONDARY_DELIMS:
                        end = i + 1
                        while end < end_zh and text[end] in _CLOSING_CHARS and not _splits_ascii_word(text, end + 1):
                            end += 1
                        if not _splits_ascii_word(text, end):
                            split_end = end
                            break

            # Priority 3: latest ASCII delimiter past half-budget (not splitting an ASCII word)
            if split_end == 0:
                for i in range(end_zh - 1, pos - 1, -1):
                    if (pref[i + 1] - pref[pos]) < ascii_zh_min_tok:
                        break
                    if text[i] in _ASCII_DELIMS and not _splits_ascii_word(text, i + 1):
                        split_end = i + 1
                        break

            # Priority 4: end_zh with Embedded Latin/Digit Word Protection
            if split_end == 0:
                if not _splits_ascii_word(text, end_zh):
                    split_end = end_zh
                else:
                    w_start, w_end = _ascii_word_bounds_at(text, end_zh)
                    if w_start > pos and (pref[w_start] - pref[pos]) >= min_zh_tok:
                        split_end = w_start
                    elif (pref[w_end] - pref[pos]) <= eff_max_en:
                        split_end = w_end
                    elif w_start > pos:
                        split_end = w_start
                    else:
                        split_end = end_en
        else:
            if (pref[n] - pref[pos]) <= eff_max_en:
                spans.append((pos, n))
                break

            split_end = 0
            # Priority 1: latest primary delimiter past min_en_tok
            for i in range(end_en - 1, pos - 1, -1):
                if (pref[i + 1] - pref[pos]) < min_en_tok:
                    break
                if text[i] in _PRIMARY_DELIMS:
                    end = i + 1
                    while end < end_en and text[end] in _CLOSING_CHARS and not _splits_ascii_word(text, end + 1):
                        end += 1
                    if not _splits_ascii_word(text, end):
                        split_end = end
                        break

            # Priority 2: latest secondary delimiter past min_en_tok
            if split_end == 0:
                for i in range(end_en - 1, pos - 1, -1):
                    if (pref[i + 1] - pref[pos]) < min_en_tok:
                        break
                    if text[i] in _SECONDARY_DELIMS:
                        end = i + 1
                        while end < end_en and text[end] in _CLOSING_CHARS and not _splits_ascii_word(text, end + 1):
                            end += 1
                        if not _splits_ascii_word(text, end):
                            split_end = end
                            break

            # Priority 3a: latest ASCII whitespace boundary past en_word_min_tok (closest to target..max)
            if split_end == 0:
                for i in range(end_en - 1, pos - 1, -1):
                    if (pref[i + 1] - pref[pos]) < en_word_min_tok:
                        break
                    if text[i] in (" ", "\t") and not _splits_ascii_word(text, i + 1):
                        split_end = i + 1
                        break

            # Priority 3b: latest ASCII delimiter / non-alnum boundary past en_word_min_tok
            if split_end == 0:
                for i in range(end_en - 1, pos - 1, -1):
                    if (pref[i + 1] - pref[pos]) < en_word_min_tok:
                        break
                    if (text[i] in _ASCII_DELIMS or not _is_ascii_alnum(text[i])) and not _splits_ascii_word(text, i + 1):
                        split_end = i + 1
                        break

            # Priority 3c: avoid splitting a long ASCII word crossing end_en if a clean cut exists earlier
            if split_end == 0:
                if not _splits_ascii_word(text, end_en):
                    split_end = end_en
                else:
                    w_start, _ = _ascii_word_bounds_at(text, end_en)
                    if w_start > pos:
                        split_end = w_start
                    else:
                        # Priority 4: single unbroken token exceeds max_en_tokens -> hard slice
                        split_end = end_en

        if split_end <= pos:
            split_end = pos + 1
        spans.append((pos, split_end))
        pos = split_end

    # Tiny trailing rebalance (<= 2 tokens for CJK, <= 6 tokens for English), strictly on whole-word boundaries
    if len(spans) >= 2:
        s1, e1 = spans[-2]
        s2, e2 = spans[-1]
        last_toks = pref[e2] - pref[s2]
        last_is_cjk = is_cjk_dominant(text[s2:e2], threshold=cjk_ratio_threshold)
        tiny_thresh = 2 if last_is_cjk else 6
        if last_toks <= tiny_thresh:
            comb_toks = pref[e2] - pref[s1]
            comb_is_cjk = is_cjk_dominant(text[s1:e2], threshold=cjk_ratio_threshold)
            active_budget = eff_max_zh if comb_is_cjk else eff_max_en
            if comb_toks <= active_budget:
                spans[-2] = (s1, e2)
                spans.pop()
            else:
                half = comb_toks * 0.5
                best_mid = -1
                best_diff = float("inf")
                for mid in range(s1 + 1, e2):
                    if _splits_ascii_word(text, mid):
                        continue
                    # For English spans, prefer breaking right after whitespace or delimiters
                    if (not comb_is_cjk) and (
                        text[mid - 1] not in (" ", "\t")
                        and text[mid - 1] not in _ASCII_DELIMS
                        and text[mid - 1] not in _PRIMARY_DELIMS
                        and text[mid - 1] not in _SECONDARY_DELIMS
                    ):
                        continue
                    lt = pref[mid] - pref[s1]
                    rt = pref[e2] - pref[mid]
                    if lt <= active_budget and rt <= active_budget and lt >= 1 and rt >= 1:
                        diff = abs(lt - half)
                        if diff < best_diff:
                            best_diff = diff
                            best_mid = mid
                if best_mid != -1:
                    spans[-2] = (s1, best_mid)
                    spans[-1] = (best_mid, e2)

    return [text[s:e] for s, e in spans]


@functools.lru_cache(maxsize=1)
def load_en_lexicon() -> FrozenSet[str]:
    """Load the deterministic lowercase ASCII English lexicon (cached in memory)."""
    here = os.path.dirname(os.path.abspath(__file__))
    gz_path = os.path.join(here, "data", "en_lexicon_v45.txt.gz")
    if os.path.isfile(gz_path):
        with gzip.open(gz_path, "rb") as gz:
            return frozenset(gz.read().decode("ascii").splitlines())

    # Pure-Python OS dictionary fallback when bundled gzip file is absent
    for dict_path in ("/usr/share/dict/words", "/usr/share/dict/american-english"):
        if os.path.isfile(dict_path):
            words: set[str] = set()
            with open(dict_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    w = line.strip()
                    if w and w.isascii() and w.isalpha():
                        wl = w.lower()
                        if len(wl) >= 2 or wl in ("a", "i"):
                            words.add(wl)
            return frozenset(words)
    return frozenset()


def extract_allowlist_words(texts: Sequence[str]) -> FrozenSet[str]:
    """Extract lowercase `[a-z0-9]+` tokens from prompt/context texts to protect entities & identifiers."""
    out: set[str] = set()
    for t in texts:
        if not t:
            continue
        low = str(t).lower()
        for m in _ALLOWLIST_TOKEN_RE.findall(low):
            out.add(m)
    return frozenset(out)


def _has_valid_en_stem(w: str, lex: AbstractSet[str]) -> bool:
    """Return True if a simple English morphological inflection stem of `w` exists in `lex`."""
    n = len(w)
    if n < 3:
        return False
    cands: List[str] = []

    if n >= 4 and w.endswith("ies"):
        cands.append(w[:-3] + "y")
    if n >= 4 and w.endswith("ied"):
        cands.append(w[:-3] + "y")
    if n >= 5 and w.endswith("ves"):
        cands.append(w[:-3] + "f")
        cands.append(w[:-3] + "fe")
    if n >= 4 and w.endswith("es"):
        cands.append(w[:-2])
    if n >= 3 and w.endswith("s") and not w.endswith("ss"):
        cands.append(w[:-1])

    if n >= 4 and w.endswith("ed"):
        base = w[:-2]
        cands.append(base)
        cands.append(w[:-1])  # -d (e.g., locate -> located)
        if len(base) >= 3 and base[-1] == base[-2]:
            cands.append(base[:-1])  # doubled consonant (e.g., stopped -> stop)
    elif n >= 4 and w.endswith("d"):
        cands.append(w[:-1])

    if n >= 5 and w.endswith("ing"):
        base = w[:-3]
        cands.append(base)
        cands.append(base + "e")  # silent-e drop (e.g., making -> make)
        if len(base) >= 3 and base[-1] == base[-2]:
            cands.append(base[:-1])  # doubled consonant (e.g., running -> run)

    if n >= 5 and w.endswith("ier"):
        cands.append(w[:-3] + "y")
    if n >= 4 and w.endswith("er"):
        base = w[:-2]
        cands.append(base)
        cands.append(base + "e")
        if len(base) >= 3 and base[-1] == base[-2]:
            cands.append(base[:-1])

    if n >= 5 and w.endswith("iest"):
        cands.append(w[:-4] + "y")
    if n >= 5 and w.endswith("est"):
        base = w[:-3]
        cands.append(base)
        cands.append(base + "e")
        if len(base) >= 3 and base[-1] == base[-2]:
            cands.append(base[:-1])

    if n >= 5 and w.endswith("ily"):
        cands.append(w[:-3] + "y")
    if n >= 4 and w.endswith("ly"):
        base = w[:-2]
        cands.append(base)
        cands.append(base + "e")

    for suf in ("ness", "ment", "ful", "less"):
        if n >= len(suf) + 3 and w.endswith(suf):
            base = w[:-len(suf)]
            cands.append(base)
            if base.endswith("i") and len(base) >= 3:
                cands.append(base[:-1] + "y")

    if n >= 7 and w.endswith("ation"):
        base = w[:-5]
        cands.append(base)
        cands.append(base + "e")
    if n >= 6 and w.endswith("tion"):
        base = w[:-4]
        cands.append(base)
        cands.append(base + "e")
        cands.append(base + "t")
        cands.append(base + "te")

    for c in cands:
        if len(c) >= 3 and c in lex:
            return True
    return False


def _is_valid_en_word(
    w_lower: str,
    allowlist: AbstractSet[str],
    lex: AbstractSet[str],
) -> bool:
    if w_lower in allowlist or w_lower in lex:
        return True
    if "'" in w_lower:
        if w_lower in _COMMON_CONTRACTIONS:
            return True
        parts = w_lower.split("'", 1)
        if len(parts) == 2:
            base, suf = parts
            if suf in ("s", "re", "ve", "ll", "d", "m") and base:
                if base in allowlist or base in lex or _has_valid_en_stem(base, lex):
                    return True
            if suf == "t" and base.endswith("n") and len(base) >= 2:
                aux = base[:-1]
                if aux in _CONTRACTION_AUX_STEMS or aux in allowlist:
                    return True
        return False
    return _has_valid_en_stem(w_lower, lex)


def score_english_lexicon_validity(
    text: str,
    allowlist: Optional[AbstractSet[str]] = None,
    lexicon: Optional[AbstractSet[str]] = None,
) -> Tuple[float, int, int]:
    """Score English lexicon validity of `text`.

    Returns `(invalid_ratio, n_invalid_words, n_checked_words)`.
    Skips pure numbers, CJK, punctuation, single-char tokens, and short ALL-CAPS acronyms (len <= 5).
    """
    if not text:
        return 0.0, 0, 0
    lex = load_en_lexicon() if lexicon is None else lexicon
    allow = allowlist if allowlist is not None else frozenset()

    n_checked = 0
    n_invalid = 0
    for tok in _EN_CANDIDATE_WORD_RE.findall(text):
        if len(tok) <= 1:
            continue
        if len(tok) <= 5 and tok.isupper() and "'" not in tok:
            continue
        n_checked += 1
        if not _is_valid_en_word(tok.lower(), allow, lex):
            n_invalid += 1

    if n_checked == 0:
        return 0.0, 0, 0
    return float(n_invalid) / float(n_checked), n_invalid, n_checked


_UTF8_INCOMING: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    ((0, 0), (1, 8)),                          # S0: S0+normal, S1+cont_all
    ((0, 1), (2, 8), (3, 9), (4, 10)),         # S1: S0+lead2, S2+cont_all, S2_E0+a0_bf, S2_ED+80_9f
    ((0, 4), (5, 8), (6, 11), (7, 12)),        # S2: S0+lead3_norm, S3+cont_all, S3_F0+90_bf, S3_F4+80_8f
    ((0, 2),),                                 # S2_E0: S0+lead3_e0
    ((0, 3),),                                 # S2_ED: S0+lead3_ed
    ((0, 6),),                                 # S3: S0+lead4_norm
    ((0, 5),),                                 # S3_F0: S0+lead4_f0
    ((0, 7),),                                 # S3_F4: S0+lead4_f4
)


def _slice_max(
    log_p: torch.Tensor,
    lo: int,
    hi: int,
    neg_inf_buf: torch.Tensor,
    zero_id_buf: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    end = min(hi, log_p.size(-1))
    if lo >= end:
        return neg_inf_buf, zero_id_buf
    vals, idx = log_p[..., lo:end].max(dim=-1)
    return vals, idx + lo


def _merge_max(
    a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    take_b = b[0] > a[0]
    return torch.where(take_b, b[0], a[0]), torch.where(take_b, b[1], a[1])


@torch.no_grad()
def decode_simplex_utf8_viterbi(
    probs: torch.Tensor,
    valid_lens: torch.Tensor,
    pad_token_id: int = 256,
    special_ids: Sequence[int] = (256, 257, 258, 259),
    return_per_row: bool = False,
) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, torch.Tensor]]:
    """Exact 8-state RFC 3629 UTF-8 Viterbi decoder over simplex probabilities `(B, L, V)`.

    Guarantees that every contiguous run of raw byte IDs `0..255` within `0..valid_lens[b]-1`
    decodes cleanly with `bytes.decode("utf-8", errors="strict")`.
    """
    if probs.ndim != 3:
        raise ValueError(f"Expected probs shape (B, L, V), got {tuple(probs.shape)}")
    bsz, seq_len, vocab_size = probs.shape
    device = probs.device
    v_lens = valid_lens.to(device=device, dtype=torch.long).clamp(min=0, max=seq_len)

    if seq_len == 0 or bsz == 0:
        empty_out = torch.full((bsz, seq_len), int(pad_token_id), device=device, dtype=torch.long)
        if return_per_row:
            return empty_out, 0, torch.zeros((bsz,), device=device, dtype=torch.long)
        return empty_out, 0

    log_p_raw = torch.log(probs.float().clamp(min=1e-9))
    log_p = log_p_raw.clone()
    special_set = {int(s) for s in special_ids}
    if 0 <= int(pad_token_id) < vocab_size and vocab_size > 1:
        special_set.add(int(pad_token_id))
    for sid in special_set:
        if 0 <= sid < vocab_size:
            log_p[..., sid] = float("-inf")

    neg_inf_buf = torch.full((bsz, seq_len), float("-inf"), device=device, dtype=torch.float32)
    zero_id_buf = torch.zeros((bsz, seq_len), device=device, dtype=torch.long)

    normal = _merge_max(
        _slice_max(log_p, 0, 128, neg_inf_buf, zero_id_buf),
        _slice_max(log_p, 256, vocab_size, neg_inf_buf, zero_id_buf),
    )
    if bool(torch.isneginf(normal[0]).any()):
        fallback = _slice_max(log_p_raw, 0, min(128, vocab_size), neg_inf_buf, zero_id_buf)
        bad = torch.isneginf(normal[0])
        normal = (torch.where(bad, fallback[0], normal[0]), torch.where(bad, fallback[1], normal[1]))

    cls_pairs = (
        normal,                                                                  # 0: normal
        _slice_max(log_p, 0xC2, 0xE0, neg_inf_buf, zero_id_buf),                 # 1: lead2
        _slice_max(log_p, 0xE0, 0xE1, neg_inf_buf, zero_id_buf),                 # 2: lead3_e0
        _slice_max(log_p, 0xED, 0xEE, neg_inf_buf, zero_id_buf),                 # 3: lead3_ed
        _merge_max(                                                              # 4: lead3_norm
            _slice_max(log_p, 0xE1, 0xED, neg_inf_buf, zero_id_buf),
            _slice_max(log_p, 0xEE, 0xF0, neg_inf_buf, zero_id_buf),
        ),
        _slice_max(log_p, 0xF0, 0xF1, neg_inf_buf, zero_id_buf),                 # 5: lead4_f0
        _slice_max(log_p, 0xF1, 0xF4, neg_inf_buf, zero_id_buf),                 # 6: lead4_norm
        _slice_max(log_p, 0xF4, 0xF5, neg_inf_buf, zero_id_buf),                 # 7: lead4_f4
        _slice_max(log_p, 0x80, 0xC0, neg_inf_buf, zero_id_buf),                 # 8: cont_all
        _slice_max(log_p, 0xA0, 0xC0, neg_inf_buf, zero_id_buf),                 # 9: cont_a0_bf
        _slice_max(log_p, 0x80, 0xA0, neg_inf_buf, zero_id_buf),                 # 10: cont_80_9f
        _slice_max(log_p, 0x90, 0xC0, neg_inf_buf, zero_id_buf),                 # 11: cont_90_bf
        _slice_max(log_p, 0x80, 0x90, neg_inf_buf, zero_id_buf),                 # 12: cont_80_8f
    )

    cls_sc = torch.stack([p[0] for p in cls_pairs], dim=0).to(device="cpu")  # (13, B, L)
    cls_id = torch.stack([p[1] for p in cls_pairs], dim=0).to(device="cpu")  # (13, B, L)

    dp = torch.full((bsz, 8), float("-inf"), dtype=torch.float32)
    dp[:, 0] = 0.0
    bp_state = torch.zeros((seq_len, bsz, 8), dtype=torch.long)
    bp_tok = torch.zeros((seq_len, bsz, 8), dtype=torch.long)

    for j in range(seq_len):
        next_dp = torch.full((bsz, 8), float("-inf"), dtype=torch.float32)
        for dst, edges in enumerate(_UTF8_INCOMING):
            if len(edges) == 1:
                src, c_idx = edges[0]
                next_dp[:, dst] = dp[:, src] + cls_sc[c_idx, :, j]
                bp_state[j, :, dst] = src
                bp_tok[j, :, dst] = cls_id[c_idx, :, j]
            else:
                cand_sc = torch.stack([dp[:, src] + cls_sc[c_idx, :, j] for src, c_idx in edges], dim=0)
                best_sc, best_e = cand_sc.max(dim=0)
                src_tbl = torch.tensor([src for src, _ in edges], dtype=torch.long)
                tok_tbl = torch.stack([cls_id[c_idx, :, j] for _, c_idx in edges], dim=0)
                next_dp[:, dst] = best_sc
                bp_state[j, :, dst] = src_tbl[best_e]
                bp_tok[j, :, dst] = tok_tbl.gather(0, best_e.unsqueeze(0)).squeeze(0)
        dp = next_dp

    bp_state_l = bp_state.tolist()
    bp_tok_l = bp_tok.tolist()
    v_lens_l = v_lens.to(device="cpu").tolist()
    out_cpu = torch.full((bsz, seq_len), int(pad_token_id), dtype=torch.long)
    for b in range(bsz):
        nk = int(v_lens_l[b])
        if nk <= 0:
            continue
        st = 0
        for j in range(nk - 1, -1, -1):
            out_cpu[b, j] = bp_tok_l[j][b][st]
            st = bp_state_l[j][b][st]

    out_ids = out_cpu.to(device=device)
    raw_argmax = probs.argmax(dim=-1)
    valid_mask = torch.arange(seq_len, device=device).unsqueeze(0) < v_lens.unsqueeze(1)
    # Bug Fix (#098): Track per-row UTF-8 repairs so Best-of-K reranking counts only the B selected
    # winners rather than summing across all K*B candidate rollouts (4x inflation in K=4 telemetry).
    per_row_repairs = ((out_ids != raw_argmax) & valid_mask).long().sum(dim=-1)
    n_repaired = int(per_row_repairs.sum().item())
    if return_per_row:
        return out_ids, n_repaired, per_row_repairs
    return out_ids, n_repaired


def _repeat_opt(t: Optional[torch.Tensor], k: int) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t.repeat_interleave(k, dim=0)


def _decode_row_ids(tokenizer: Any, token_ids: List[int]) -> str:
    if tokenizer is None or not token_ids:
        return ""
    try:
        return str(tokenizer.decode(token_ids, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(token_ids))


def _build_row_allowlists(
    bsz: int,
    context_allowlist_texts: Optional[Sequence[str]],
    a_ids: Optional[torch.Tensor],
    a_mask: Optional[torch.Tensor],
    tokenizer: Any,
    pad_token_id: int,
) -> List[FrozenSet[str]]:
    if context_allowlist_texts is not None:
        if len(context_allowlist_texts) not in (1, bsz):
            raise ValueError(
                f"context_allowlist_texts length ({len(context_allowlist_texts)}) must be 1 or bsz ({bsz})"
            )
    a_ids_cpu = a_ids.detach().to(device="cpu", dtype=torch.long) if a_ids is not None else None
    a_mask_cpu = a_mask.detach().to(device="cpu") if a_mask is not None else None

    row_allowlists: List[FrozenSet[str]] = []
    for b in range(bsz):
        src_texts: List[str] = []
        if context_allowlist_texts is not None:
            ctx_t = context_allowlist_texts[0] if len(context_allowlist_texts) == 1 else context_allowlist_texts[b]
            if ctx_t:
                src_texts.append(str(ctx_t))
        if a_ids_cpu is not None and tokenizer is not None and a_ids_cpu.size(1) > 0:
            row_a = a_ids_cpu[b]
            if a_mask_cpu is not None:
                m_row = a_mask_cpu[b, : row_a.size(0)]
                keep = m_row.bool() if m_row.dtype == torch.bool else (m_row > 0.5)
                row_toks = row_a[keep].tolist()
            else:
                row_toks = [int(tid) for tid in row_a.tolist() if int(tid) != int(pad_token_id)]
            decoded_a = _decode_row_ids(tokenizer, row_toks)
            if decoded_a:
                src_texts.append(decoded_a)
        row_allowlists.append(extract_allowlist_words(src_texts) if src_texts else frozenset())
    return row_allowlists


@torch.no_grad()
def sample_simplex_best_of_k_p1(
    model: Any,
    length_predictor: Optional[Any],
    encoder: Any,
    tokenizer: Any,
    z_chunk_raw: torch.Tensor,
    z_chunk_wht: torch.Tensor,
    z_macro_wht: Optional[torch.Tensor] = None,
    has_macro: Optional[torch.Tensor] = None,
    beat_idx: Optional[torch.Tensor] = None,
    ctx_tokens: Optional[torch.Tensor] = None,
    ctx_mask: Optional[torch.Tensor] = None,
    a_tokens: Optional[torch.Tensor] = None,
    a_ids: Optional[torch.Tensor] = None,
    a_mask: Optional[torch.Tensor] = None,
    k_candidates: int = 4,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    warm_start_t: float = 0.35,
    revision_enabled: bool = True,
    use_utf8_viterbi: bool = True,
    use_true_len: bool = False,
    true_len: Optional[torch.Tensor] = None,
    canvas_margin: int = 4,
    max_canvas_len: int = 16,
    valid_threshold: float = 0.5,
    pad_token_id: int = 256,
    seed: int = 42,
    whole_word_lock: bool = False,
    en_lexicon_penalty_weight: float = 0.0,
    context_allowlist_texts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Batched Best-of-K Simplex ODE sampling with direct encoder `z_god` cosine reranking."""
    bsz = z_chunk_wht.size(0)
    device = z_chunk_wht.device
    z_raw = z_chunk_raw.to(device=device, dtype=torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    lex_weight = float(en_lexicon_penalty_weight)
    lex = load_en_lexicon()
    row_allowlists = _build_row_allowlists(
        bsz=bsz,
        context_allowlist_texts=context_allowlist_texts,
        a_ids=a_ids,
        a_mask=a_mask,
        tokenizer=tokenizer,
        pad_token_id=pad_token_id,
    )

    k = int(k_candidates)
    if k <= 1:
        out = model.sample_batch_revisable(
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            length_predictor=length_predictor,
            num_rounds=num_rounds,
            ode_steps_per_round=ode_steps_per_round,
            warm_start_t=warm_start_t,
            revision_enabled=revision_enabled,
            use_utf8_viterbi=use_utf8_viterbi,
            use_true_len=use_true_len,
            true_len=true_len,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            valid_threshold=valid_threshold,
            pad_token_id=pad_token_id,
            tokenizer=tokenizer,
            generator=gen,
            whole_word_lock=bool(whole_word_lock),
        )
        gen_ids = out["gen_ids"]
        gen_lens = out["gen_lens"]
        cand_mask = (
            torch.arange(gen_ids.size(1), device=gen_ids.device).unsqueeze(0) < gen_lens.unsqueeze(1)
        ).float()
        z_cand = encoder.encode_dual(gen_ids, attention_mask=cand_mask, return_hidden=False)["z_god"]
        rt_cos = F.cosine_similarity(z_cand.to(device=device, dtype=torch.float32), z_raw, dim=-1)
        out["mean_best_rt_cos"] = float(rt_cos.mean().item()) if rt_cos.numel() > 0 else 0.0
        out["k_candidates"] = 1
        gen_texts = out.get("gen_texts", [])
        if gen_texts:
            inv_vals = [
                score_english_lexicon_validity(gen_texts[b], allowlist=row_allowlists[b], lexicon=lex)[0]
                for b in range(min(bsz, len(gen_texts)))
            ]
            out["mean_en_invalid_ratio"] = float(sum(inv_vals) / max(1, len(inv_vals)))
        else:
            out["mean_en_invalid_ratio"] = 0.0
        return out

    cand_out = model.sample_batch_revisable(
        z_chunk_wht=_repeat_opt(z_chunk_wht, k),
        z_macro_wht=_repeat_opt(z_macro_wht, k),
        has_macro=_repeat_opt(has_macro, k),
        beat_idx=_repeat_opt(beat_idx, k),
        ctx_tokens=_repeat_opt(ctx_tokens, k),
        ctx_mask=_repeat_opt(ctx_mask, k),
        a_tokens=_repeat_opt(a_tokens, k),
        a_ids=_repeat_opt(a_ids, k),
        a_mask=_repeat_opt(a_mask, k),
        length_predictor=length_predictor,
        num_rounds=num_rounds,
        ode_steps_per_round=ode_steps_per_round,
        warm_start_t=warm_start_t,
        revision_enabled=revision_enabled,
        use_utf8_viterbi=use_utf8_viterbi,
        use_true_len=use_true_len,
        true_len=_repeat_opt(true_len, k),
        canvas_margin=canvas_margin,
        max_canvas_len=max_canvas_len,
        valid_threshold=valid_threshold,
        pad_token_id=pad_token_id,
        tokenizer=tokenizer,
        generator=gen,
        whole_word_lock=bool(whole_word_lock),
    )

    cand_ids = cand_out["gen_ids"]
    cand_lens = cand_out["gen_lens"]
    cand_confs = cand_out["gen_confs"]
    cand_texts = cand_out["gen_texts"]
    cand_mask = (
        torch.arange(cand_ids.size(1), device=cand_ids.device).unsqueeze(0) < cand_lens.unsqueeze(1)
    ).float()
    z_cand = encoder.encode_dual(cand_ids, attention_mask=cand_mask, return_hidden=False)["z_god"]
    z_chunk_raw_rep = z_raw.repeat_interleave(k, dim=0)
    rt_cos = F.cosine_similarity(
        z_cand.to(device=device, dtype=torch.float32), z_chunk_raw_rep.float(), dim=-1
    ).view(bsz, k)
    scores = rt_cos + 0.05 * cand_confs.to(device=device, dtype=torch.float32).view(bsz, k)

    inv_ratios_mat: Optional[torch.Tensor] = None
    if lex_weight > 0.0:
        inv_rows: List[List[float]] = []
        for b in range(bsz):
            allow_b = row_allowlists[b]
            row_r = [
                score_english_lexicon_validity(cand_texts[b * k + c], allowlist=allow_b, lexicon=lex)[0]
                for c in range(k)
            ]
            inv_rows.append(row_r)
        inv_ratios_mat = torch.tensor(inv_rows, device=device, dtype=torch.float32)
        scores = scores - lex_weight * inv_ratios_mat

    best_k = scores.argmax(dim=1)
    best_rt_cos = rt_cos.gather(1, best_k.unsqueeze(1)).squeeze(1)

    win_idx = torch.arange(bsz, device=device, dtype=torch.long) * k + best_k
    win_idx_list = win_idx.tolist()
    win_texts = [cand_texts[idx] for idx in win_idx_list]

    if inv_ratios_mat is not None:
        win_inv = inv_ratios_mat.gather(1, best_k.unsqueeze(1)).squeeze(1)
        mean_en_invalid_ratio = float(win_inv.mean().item()) if win_inv.numel() > 0 else 0.0
    else:
        win_inv_list = [
            score_english_lexicon_validity(win_texts[b], allowlist=row_allowlists[b], lexicon=lex)[0]
            for b in range(bsz)
        ]
        mean_en_invalid_ratio = float(sum(win_inv_list) / max(1, len(win_inv_list)))

    per_row_rep = cand_out.get("n_utf8_repairs_per_row")
    if isinstance(per_row_rep, torch.Tensor) and per_row_rep.ndim == 1 and per_row_rep.numel() == bsz * k:
        win_repairs_per_row: Optional[torch.Tensor] = per_row_rep.to(
            device=win_idx.device, dtype=torch.long
        )[win_idx]
        win_n_utf8_repairs = int(win_repairs_per_row.sum().item())
    else:
        win_repairs_per_row = None
        win_n_utf8_repairs = int(cand_out.get("n_utf8_repairs", 0))

    out = {
        "gen_ids": cand_ids[win_idx],
        "gen_lens": cand_lens[win_idx],
        "pred_len": cand_out["pred_len"][win_idx],
        "gen_texts": win_texts,
        "gen_confs": cand_confs[win_idx],
        "mean_p_copy": cand_out.get("mean_p_copy", 0.0),
        "mean_revisions_per_beat": cand_out.get("mean_revisions_per_beat", 0.0),
        "n_utf8_repairs": win_n_utf8_repairs,
        "mean_best_rt_cos": float(best_rt_cos.mean().item()) if best_rt_cos.numel() > 0 else 0.0,
        "mean_en_invalid_ratio": mean_en_invalid_ratio,
        "k_candidates": k,
    }
    if win_repairs_per_row is not None:
        out["n_utf8_repairs_per_row"] = win_repairs_per_row
    if "p1_final" in cand_out:
        out["p1_final"] = cand_out["p1_final"][win_idx]
    return out
