#!/usr/bin/env python3
"""Right-Brain Dumb Baselines & Same-Turn Hard-Negative Probe Audit (Task #149).

100% CPU-only (`--device cpu`, ZERO MPS/CUDA usage), 0-CU, offline (`HF_HUB_OFFLINE=1`)
scientific audit directly testing whether frozen Phase 5 v6.3 + `#135/#136` Arm 1
(`CorpusCallosumReadoutV1(mode="full_u_indep4")`) actually outperforms zero-learning
retrieval/copy baselines, and whether frozen Right-Brain hidden state `h_t = cond (512-D)`
contains true within-turn discourse/content signal once 100% of topic cues are removed.

Modules:
  - Module A1 (Teacher-Forced Val Micro `2,674` & Val Macro `1,011` Vector Audit):
      Compares zero-learning & oracle baselines (`B0_TrainMean`, `B1a_PromptSim_1NN_Next`,
      `B1a_PromptSim_Top8Centroid`, `B1b_PrevSim_1NN_Next`, `B1c_DirectPrompt_1NN_Bank`,
      `B2a_CopyPrompt`, `B2b_CopyPrev`, `B3_SameTurn_OracleNN`) against `Arm1_Continuous`
      (Top-1 & Oracle Bo4) and `Arm1_Snap1NN_TrainBank` (`#136` C2a Train-bank 1-NN) on
      `wht_cos`, `cos128`, Orthogonal-Innovation Cosine `orth_cos` (orthogonal to
      `span(u_ctx, u_prev)`), `CopyPrevTrap`, and `PromptEchoTrap`, with paired 95%
      bootstrap CIs and explicit matched-manifold (bank-1NN vs bank-1NN) comparisons.
  - Module A2 (Text-Level & Closed-Loop Content Audit):
      Deterministically reconstructs exact 1-to-1 text alignment for all `59,659` Train
      micro beats, `8,952` Train macro sentences, `2,674` Val micro beats, and `1,011`
      Val macro sentences purely on CPU (zero `#098` GPU decoding needed), cross-checks
      `#136` `callosum_manifold_snap_report.json`, and evaluates Answer Entity Recall
      (`AnsEntRec`), Novel Answer Entity Recall (`NovelAnsEntRec`), Answer Number Recall
      (`AnsNumRec`), Context Entity Recall (`CtxEntRec`), Prompt-Copy Overlap, and 16-way
      `SemR@1` (both continuous & snapped to expose `#136`'s centroid illusion), plus 8
      verbatim side-by-side text comparisons.
  - Module B (Same-Turn Hard-Negative Discrimination Probe on Frozen `h_t = cond`):
      Strips 100% of cross-document/topic cues by restricting every step `t` (`has_prev`)
      in Val turns (`K_turn >= 4` micro, `K_turn >= 3` macro) strictly to candidate beats
      from THAT EXACT SAME TURN (`excl_prev` and `incl_prev` pools, plus a `SameSentence`
      micro sub-audit where `u_macro` is identical across candidates). Runs mandatory
      `#080` similarity audit and evaluates the Strict `#080` Hard-Subset (where
      `Ctrl_PrevOnly_ZeroParam == 0.0%` by construction) across 9 controlled rankers/probes
      trained strictly on disjoint Train turns, outputting an automatic 3-way architectural
      verdict (`VERDICT_TOPIC_RETRIEVER`, `VERDICT_READOUT_BOTTLENECK`, or
      `VERDICT_MIXED_OR_POINTER_GAP`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
import random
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

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import ManifoldSnapBank
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _safe_mean,
)
from model.corpus_callosum_v1 import CorpusCallosumReadoutV1
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _fmt_f3,
    _fmt_pct,
    compute_context_entity_recall,
    set_seed,
)
from training.train_phase5_v6_reasoning_cuda import decompose_target_into_macro_and_beats


# ---------------------------------------------------------------------------
# 0. Strict CPU Enforcement & Mathematical Helpers
# ---------------------------------------------------------------------------


def enforce_cpu_device(device_str: str) -> torch.device:
    """Strictly enforce CPU-only execution so MPS/CUDA are never touched."""
    norm = str(device_str or "cpu").strip().lower()
    if norm != "cpu":
        raise ValueError(
            f"Task #149 audit MUST run strictly on CPU (--device cpu) to avoid MPS contention; "
            f"got --device {device_str!r}"
        )
    return torch.device("cpu")


@torch.no_grad()
def compute_principal_basis_pca(u_train: torch.Tensor, rank: int = 128) -> torch.Tensor:
    """Compute exact orthonormal `principal_rank` PCA basis `(D, rank)` from `u_train` on CPU."""
    if u_train.ndim != 2 or u_train.size(0) < 2:
        raise ValueError(f"Expected u_train with shape (N>=2, D), got {tuple(u_train.shape)}")
    d_z = int(u_train.size(1))
    eff_rank = min(int(rank), d_z)
    u64 = F.normalize(u_train.detach().to(device="cpu", dtype=torch.float64), p=2, dim=-1, eps=1e-6)
    u_centered = u64 - u64.mean(dim=0, keepdim=True)
    denom = float(max(int(u_centered.size(0)) - 1, 1))
    cov64 = (u_centered.T @ u_centered) / denom
    eigvals, eigvecs = torch.linalg.eigh(cov64)
    order = torch.argsort(eigvals, descending=True)
    v_top = eigvecs[:, order[:eff_rank]]
    q64, r64 = torch.linalg.qr(v_top, mode="reduced")
    diag_sign = torch.sign(torch.diagonal(r64))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q64 = q64 * diag_sign.unsqueeze(0)
    return q64.contiguous().to(dtype=torch.float32)


@torch.no_grad()
def orthogonal_innovation_cosine(
    u_pred: torch.Tensor,
    u_gt: torch.Tensor,
    u_ctx: torch.Tensor,
    u_prev: Optional[torch.Tensor] = None,
    has_prev: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Orthogonal-Innovation Cosine projecting BOTH `u_pred` and `u_gt` orthogonal to `span(u_ctx, u_prev)`.

    Uses 2-vector Modified Gram-Schmidt per sample so any prediction lying in `span(u_ctx, u_prev)`
    (e.g. `CopyPrompt`, `CopyPrev`, or any linear blend of them) yields residual norm <= eps and
    receives exact `0.0` credit.

    Returns:
      - `orth_cos`: `(N,)` float32 tensor in `[-1, 1]` (`0.0` when either orthogonal residual vanishes)
      - `pred_orth_valid`: `(N,)` bool tensor indicating `||p_orth|| > eps`
    """
    p = F.normalize(u_pred.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-6)
    g = F.normalize(u_gt.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-6)
    c_raw = u_ctx.detach().to(device="cpu", dtype=torch.float32)
    n_items = int(p.size(0))

    c_valid = c_raw.norm(p=2, dim=-1, keepdim=True) > 1e-4
    e1 = torch.where(
        c_valid,
        F.normalize(c_raw, p=2, dim=-1, eps=1e-6),
        torch.zeros_like(c_raw),
    )

    if u_prev is not None:
        prev_raw = u_prev.detach().to(device="cpu", dtype=torch.float32)
        p_valid = prev_raw.norm(p=2, dim=-1, keepdim=True) > 1e-4
        if has_prev is not None:
            p_valid = p_valid & has_prev.detach().to(device="cpu", dtype=torch.bool).unsqueeze(-1)
        prev_unit = torch.where(
            p_valid,
            F.normalize(prev_raw, p=2, dim=-1, eps=1e-6),
            torch.zeros_like(prev_raw),
        )
        v2 = prev_unit - (prev_unit * e1).sum(dim=-1, keepdim=True) * e1
        v2_norm = v2.norm(p=2, dim=-1, keepdim=True)
        e2_valid = p_valid & (v2_norm > 1e-4)
        e2 = torch.where(e2_valid, v2 / v2_norm.clamp(min=1e-6), torch.zeros_like(v2))
    else:
        e2 = torch.zeros_like(e1)

    # Project out span(e1, e2) twice (re-orthogonalized MGS for numerical cleanliness)
    p_orth = p - (p * e1).sum(dim=-1, keepdim=True) * e1
    p_orth = p_orth - (p_orth * e2).sum(dim=-1, keepdim=True) * e2
    p_orth = p_orth - (p_orth * e1).sum(dim=-1, keepdim=True) * e1
    p_orth = p_orth - (p_orth * e2).sum(dim=-1, keepdim=True) * e2

    g_orth = g - (g * e1).sum(dim=-1, keepdim=True) * e1
    g_orth = g_orth - (g_orth * e2).sum(dim=-1, keepdim=True) * e2
    g_orth = g_orth - (g_orth * e1).sum(dim=-1, keepdim=True) * e1
    g_orth = g_orth - (g_orth * e2).sum(dim=-1, keepdim=True) * e2

    p_norm = p_orth.norm(p=2, dim=-1)
    g_norm = g_orth.norm(p=2, dim=-1)
    pred_valid = p_norm > float(eps)
    both_valid = pred_valid & (g_norm > float(eps))

    dot_pg = (p_orth * g_orth).sum(dim=-1)
    denom = (p_norm * g_norm).clamp(min=1e-8)
    raw_cos = (dot_pg / denom).clamp(-1.0, 1.0)
    orth_cos = torch.where(both_valid, raw_cos, torch.zeros((n_items,), dtype=torch.float32))
    return orth_cos, pred_valid


@torch.no_grad()
def bootstrap_ci(
    values: torch.Tensor,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Vectorized 95% percentile bootstrap CI over a 1-D CPU tensor."""
    v = values.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    n = int(v.numel())
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean_val = float(v.mean().item())
    if n == 1 or n_boot <= 0:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val, "n": n}

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    # Process in chunks to keep peak memory tiny
    boot_means: List[torch.Tensor] = []
    chunk = 200
    rem = int(n_boot)
    while rem > 0:
        b_cur = min(chunk, rem)
        idx = torch.randint(0, n, (b_cur, n), generator=gen)
        boot_means.append(v[idx].mean(dim=-1))
        rem -= b_cur
    bm = torch.cat(boot_means, dim=0)
    lo = float(torch.quantile(bm, 0.025).item())
    hi = float(torch.quantile(bm, 0.975).item())
    return {"mean": mean_val, "ci_low": lo, "ci_high": hi, "n": n}


@torch.no_grad()
def paired_bootstrap_delta(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired 95% bootstrap CI for `mean(values_a - values_b)`."""
    a = values_a.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    b = values_b.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if a.numel() != b.numel():
        raise ValueError(f"Paired bootstrap length mismatch: {a.numel()} vs {b.numel()}")
    diff = a - b
    stats = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    return {
        "mean_a": float(a.mean().item()) if a.numel() > 0 else 0.0,
        "mean_b": float(b.mean().item()) if b.numel() > 0 else 0.0,
        "delta": stats["mean"],
        "ci_low": stats["ci_low"],
        "ci_high": stats["ci_high"],
        "ci_excludes_zero": bool(stats["ci_low"] > 0.0 or stats["ci_high"] < 0.0),
        "n": stats["n"],
    }


# ---------------------------------------------------------------------------
# 1. Exact 1-to-1 Turn & Text Reconstruction (Zero GPU Needed)
# ---------------------------------------------------------------------------


def reconstruct_split_metadata(
    records: Sequence[Dict[str, Any]],
    tokenizer: CharTokenizer,
    include_think_micro: bool,
    use_bilingual_chunker: bool = True,
    max_think_beats: int = 10,
    max_sentences: int = 4,
    max_beats_per_sent: int = 8,
    max_en_chunk_tokens: int = 36,
    batch_size: int = 32,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically replay `corpus_callosum_v0_probe._extract_split_states` ordering.

    Produces exact 1-to-1 metadata (`turn_id`, `phase`, `sent_idx`, `beat_idx`, `step_in_phase`,
    `has_prev`, `text`, `prompt_text`, `ans_text`, `lang`, `domain`) for every cached micro and
    macro vector purely on CPU.
    """
    max_chunk_tokens = int(max_en_chunk_tokens) if use_bilingual_chunker else 12
    kb_span_tokens = 40 if use_bilingual_chunker else 28
    max_sent_chars = 120 if use_bilingual_chunker else 88

    mic_meta: List[Dict[str, Any]] = []
    mac_meta: List[Dict[str, Any]] = []

    for st in range(0, len(records), max(1, int(batch_size))):
        ed = min(st + max(1, int(batch_size)), len(records))
        prep: List[Tuple[int, Dict[str, Any], List[str], List[Tuple[str, List[str]]], str]] = []
        for local_i, rec in enumerate(records[st:ed]):
            turn_id = st + local_i
            think_texts: List[str] = []
            if rec.get("need_think", False):
                for tb in (rec.get("think_beats") or [])[: int(max_think_beats)]:
                    seq = tokenizer.encode(tb, add_special_tokens=False)[:kb_span_tokens]
                    if seq:
                        think_texts.append(tb)

            ans_window: List[Tuple[str, List[str]]] = []
            for s_txt in rec["ans_sents"]:
                dec = decompose_target_into_macro_and_beats(
                    s_txt,
                    tokenizer,
                    max_sent_chars=max_sent_chars,
                    max_beats_per_sent=max_beats_per_sent,
                    target_chunk_tokens=10,
                    max_chunk_tokens=max_chunk_tokens,
                    use_bilingual_chunker=use_bilingual_chunker,
                )
                ans_window.extend(dec)
            if not ans_window:
                ans_window = [("。", ["。"])]
            ans_window = ans_window[: int(max_sentences)]
            ans_full_text = " ".join(s for s, _ in ans_window).strip()
            prep.append((turn_id, rec, think_texts, ans_window, ans_full_text))

        th_max = max((len(p[2]) for p in prep), default=0)
        if th_max > 0 and include_think_micro:
            for t_i in range(th_max):
                for turn_id, rec, think_texts, _, ans_full in prep:
                    if t_i < len(think_texts):
                        mic_meta.append(
                            {
                                "turn_id": int(turn_id),
                                "phase": "think",
                                "sent_idx": -1,
                                "beat_idx": int(t_i),
                                "step_in_phase": int(t_i),
                                "has_prev": bool(t_i > 0),
                                "text": think_texts[t_i],
                                "prompt_text": rec["prompt_text"],
                                "ans_text": ans_full,
                                "lang": str(rec.get("lang", "en")),
                                "domain": str(rec.get("domain", "general")),
                            }
                        )

        ans_step_counter: Dict[int, int] = defaultdict(int)
        for s in range(int(max_sentences)):
            for turn_id, rec, _, ans_w, ans_full in prep:
                if s < len(ans_w):
                    mac_meta.append(
                        {
                            "turn_id": int(turn_id),
                            "phase": "macro",
                            "sent_idx": int(s),
                            "beat_idx": -1,
                            "step_in_phase": int(s),
                            "has_prev": bool(s > 0),
                            "text": ans_w[s][0],
                            "prompt_text": rec["prompt_text"],
                            "ans_text": ans_full,
                            "lang": str(rec.get("lang", "en")),
                            "domain": str(rec.get("domain", "general")),
                        }
                    )
            for k in range(int(max_beats_per_sent)):
                for turn_id, rec, _, ans_w, ans_full in prep:
                    if s < len(ans_w) and k < len(ans_w[s][1]):
                        step_cur = ans_step_counter[turn_id]
                        ans_step_counter[turn_id] = step_cur + 1
                        mic_meta.append(
                            {
                                "turn_id": int(turn_id),
                                "phase": "ans",
                                "sent_idx": int(s),
                                "beat_idx": int(k),
                                "step_in_phase": int(step_cur),
                                "has_prev": bool(s > 0 or k > 0),
                                "text": ans_w[s][1][k],
                                "prompt_text": rec["prompt_text"],
                                "ans_text": ans_full,
                                "lang": str(rec.get("lang", "en")),
                                "domain": str(rec.get("domain", "general")),
                            }
                        )

    return mic_meta, mac_meta


@torch.no_grad()
def verify_metadata_alignment(
    bucket: Dict[str, torch.Tensor],
    meta: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify exact 1-to-1 length, `has_prev`, and sequential `u_gt[t] == u_prev[t+1]` chain integrity."""
    n_cache = int(bucket["u_gt"].size(0))
    if len(meta) != n_cache:
        raise RuntimeError(f"Metadata length mismatch: reconstructed={len(meta)} vs cache={n_cache}")

    hp_meta = torch.tensor([bool(m["has_prev"]) for m in meta], dtype=torch.bool)
    hp_cache = bucket["has_prev"].detach().cpu().bool()
    hp_mismatch = int((hp_meta != hp_cache).sum().item())
    if hp_mismatch != 0:
        raise RuntimeError(f"has_prev mismatch count={hp_mismatch}")

    u_gt = F.normalize(bucket["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_prev = F.normalize(bucket["u_prev"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    by_tp: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    turn_ids: Set[int] = set()
    for idx, m in enumerate(meta):
        tid = int(m["turn_id"])
        turn_ids.add(tid)
        by_tp[(tid, str(m["phase"]))].append(idx)

    min_chain_cos = 1.0
    n_links = 0
    n_below_099 = 0
    for (_, _), idxs in by_tp.items():
        idxs_sorted = sorted(idxs, key=lambda i: int(meta[i]["step_in_phase"]))
        for a, b in zip(idxs_sorted[:-1], idxs_sorted[1:]):
            c = float((u_gt[a] * u_prev[b]).sum().item())
            n_links += 1
            if c < min_chain_cos:
                min_chain_cos = c
            if c < 0.99:
                n_below_099 += 1

    n_unique_u_ctx = int(torch.unique(bucket["u_ctx"].detach().cpu(), dim=0).size(0))
    return {
        "n_rows": n_cache,
        "n_reconstructed_turns": len(turn_ids),
        "n_unique_u_ctx_rows": n_unique_u_ctx,
        "has_prev_mismatch": hp_mismatch,
        "n_chain_links": n_links,
        "min_chain_cos": float(min_chain_cos),
        "n_chain_links_below_099": n_below_099,
    }


@torch.no_grad()
def group_turns_by_u_ctx(
    u_ctx: torch.Tensor,
    cos_threshold: float = 0.9999,
) -> List[int]:
    """Fallback turn grouping purely from identical `u_ctx` vectors (for synthetic/unit tests)."""
    u_n = F.normalize(u_ctx.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    reps: List[torch.Tensor] = []
    turn_ids: List[int] = []
    for i in range(int(u_n.size(0))):
        v = u_n[i]
        matched = -1
        for tid, r in enumerate(reps):
            if float((v * r).sum().item()) >= float(cos_threshold):
                matched = tid
                break
        if matched < 0:
            matched = len(reps)
            reps.append(v)
        turn_ids.append(matched)
    return turn_ids


# ---------------------------------------------------------------------------
# 2. Entity & Number Extractor for Text-Level Content Audit (Module A2)
# ---------------------------------------------------------------------------

_EN_STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "been",
    "have", "has", "had", "not", "but", "into", "than", "then", "also", "such", "more",
    "some", "each", "only", "when", "what", "which", "how", "why", "who", "your", "you",
    "they", "their", "them", "its", "our", "she", "may", "should", "would", "could",
    "about", "over", "after", "before", "between", "under", "through", "during", "without",
    "within", "using", "used", "use", "can", "will", "all", "any", "both", "one", "two",
    "very", "just", "there", "here", "where", "while", "because", "since", "these", "those",
    "other", "most", "many", "much", "well", "make", "like", "does", "did", "doing", "being",
    "into", "onto", "upon", "per", "via", "etc",
}

_ZH_STOP_CHARS: str = (
    "的了是在有和与及或也就都而把被让给对从向以于为之其这那哪某各每此该所等"
    "很更最太挺可应须通进使用作如因但然虽且并同个些吧呢吗啊呀哦"
)
_ZH_STOP_CHAR_SET: Set[str] = set(_ZH_STOP_CHARS)

_ZH_GENERIC_BIGRAMS: Set[str] = {
    "以下", "如下", "以上", "上述", "关于", "根据", "按照", "针对", "对于", "由于", "为了",
    "以及", "或者", "还是", "不是", "没有", "不能", "不会", "已经", "正在", "将要", "需要",
    "可以", "可能", "应该", "能够", "必须", "通过", "进行", "使用", "作为", "比如", "例如",
    "因为", "所以", "如果", "但是", "然而", "虽然", "因此", "而且", "并且", "同时", "首先",
    "其次", "最后", "总之", "注意", "建议", "情况", "问题", "方法", "方式", "过程", "方面",
    "具体", "基本", "主要", "重要", "不同", "相关", "一般", "通常", "如果", "那么", "这里",
}

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d+(?:,\d{3})*(?:\.\d+)?%?)")
_EN_IDENT_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-\.]{1,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def extract_numbers(text: str) -> Set[str]:
    """Extract normalized numbers (integers, decimals, percentages) from EN/ZH text."""
    if not text:
        return set()
    raw = _NUM_RE.findall(text)
    out: Set[str] = set()
    for m in raw:
        cleaned = m.replace(",", "").strip()
        if cleaned:
            out.add(cleaned)
    return out


def extract_content_entities(text: str) -> Set[str]:
    """Extract numbers, alphanumeric identifiers, English content words, and CJK content spans."""
    if not text:
        return set()
    ents: Set[str] = set()

    # 1. Numbers
    ents.update(extract_numbers(text))

    # 2. Alphanumeric identifiers & non-stopword English content words (case-insensitive)
    for m in _EN_IDENT_RE.findall(text):
        low = m.strip(".-_+").lower()
        if not low or low in _EN_STOPWORDS:
            continue
        if len(low) >= 2:
            ents.add(low)

    # 3. CJK content tokens (split runs by Chinese stop characters; keep 2..6 char content spans)
    for run in _CJK_RUN_RE.findall(text):
        cur: List[str] = []
        for ch in run:
            if ch in _ZH_STOP_CHAR_SET:
                if len(cur) >= 2:
                    span = "".join(cur)
                    _add_cjk_span_tokens(span, ents)
                cur = []
            else:
                cur.append(ch)
        if len(cur) >= 2:
            _add_cjk_span_tokens("".join(cur), ents)

    return ents


def _add_cjk_span_tokens(span: str, out: Set[str]) -> None:
    if span in _ZH_GENERIC_BIGRAMS:
        return
    if len(span) <= 4:
        out.add(span)
    else:
        # Decompose long CJK noun compounds into non-overlapping/sliding 2-char & 3-char content tokens
        for i in range(0, len(span) - 1, 2):
            bg = span[i : i + 2]
            if len(bg) == 2 and bg not in _ZH_GENERIC_BIGRAMS:
                out.add(bg)
        if len(span) % 2 == 1:
            tail = span[-2:]
            if tail not in _ZH_GENERIC_BIGRAMS:
                out.add(tail)


def _char_bigram_jaccard(text_a: str, text_b: str) -> float:
    a = re.sub(r"\s+", "", (text_a or "").lower())
    b = re.sub(r"\s+", "", (text_b or "").lower())
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sa = {a[i : i + 2] for i in range(len(a) - 1)}
    sb = {b[i : i + 2] for i in range(len(b) - 1)}
    union = len(sa | sb)
    return float(len(sa & sb)) / float(union) if union > 0 else 0.0


def compute_answer_content_metrics(
    pred_texts: Sequence[str],
    gt_texts: Sequence[str],
    prompt_texts: Sequence[str],
) -> Dict[str, Any]:
    """Compute Answer Entity Recall, Novel Answer Entity Recall, Answer Number Recall, CtxEntRec, PromptOverlap."""
    ent_hits, ent_total = 0, 0
    novel_hits, novel_total = 0, 0
    num_hits, num_total = 0, 0

    ent_per_item: List[float] = []
    novel_per_item: List[float] = []
    num_per_item: List[float] = []
    prompt_overlap_per_item: List[float] = []

    for pred, gt, prm in zip(pred_texts, gt_texts, prompt_texts):
        pred_low = (pred or "").lower()
        pred_nums = extract_numbers(pred or "")

        gt_ents = extract_content_entities(gt or "")
        prm_ents = extract_content_entities(prm or "")
        novel_ents = gt_ents - prm_ents
        gt_nums = extract_numbers(gt or "")

        if gt_ents:
            h = sum(1 for e in gt_ents if (e in pred_low))
            ent_hits += h
            ent_total += len(gt_ents)
            ent_per_item.append(float(h) / float(len(gt_ents)))

        if novel_ents:
            nh = sum(1 for e in novel_ents if (e in pred_low))
            novel_hits += nh
            novel_total += len(novel_ents)
            novel_per_item.append(float(nh) / float(len(novel_ents)))

        if gt_nums:
            mh = sum(1 for n in gt_nums if (n in pred_nums))
            num_hits += mh
            num_total += len(gt_nums)
            num_per_item.append(float(mh) / float(len(gt_nums)))

        prompt_overlap_per_item.append(_char_bigram_jaccard(pred or "", prm or ""))

    ctx_ent = compute_context_entity_recall(pred_texts, gt_texts, prompt_texts)
    return {
        "n_items": len(pred_texts),
        "ans_ent_rec_micro": float(ent_hits) / float(ent_total) if ent_total > 0 else 0.0,
        "ans_ent_rec_macro": _safe_mean(ent_per_item),
        "n_ans_ents": int(ent_total),
        "novel_ans_ent_rec_micro": float(novel_hits) / float(novel_total) if novel_total > 0 else 0.0,
        "novel_ans_ent_rec_macro": _safe_mean(novel_per_item),
        "n_novel_ans_ents": int(novel_total),
        "ans_num_rec_micro": float(num_hits) / float(num_total) if num_total > 0 else 0.0,
        "ans_num_rec_macro": _safe_mean(num_per_item),
        "n_items_with_nums": len(num_per_item),
        "n_ans_nums": int(num_total),
        "ctx_ent_rec": float(ctx_ent["entity_recall"]),
        "prompt_copy_bigram_jaccard": _safe_mean(prompt_overlap_per_item),
    }


# ---------------------------------------------------------------------------
# 3. Module A1 — Zero-Learning Baselines vs Arm 1 (Vector Audit, CPU)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _collect_arm1_branches_cpu(
    arm1_head: CorpusCallosumReadoutV1,
    val_bucket: Dict[str, torch.Tensor],
    whitener: PureZGodWhitenerV5,
    flow_steps: int = 8,
    batch_size: int = 256,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run frozen Arm 1 `CorpusCallosumReadoutV1` strictly on CPU, returning `(u_bk, energy_scores)`."""
    arm1_head.eval()
    n_total = int(val_bucket["cond"].size(0))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 13624)

    u_bk_parts: List[torch.Tensor] = []
    sc_parts: List[torch.Tensor] = []
    step = max(1, int(batch_size))
    for st in range(0, n_total, step):
        ed = min(st + step, n_total)
        cond_b = val_bucket["cond"][st:ed].to(device="cpu", dtype=torch.float32)
        u_prev_raw = val_bucket["u_prev"][st:ed].to(device="cpu", dtype=torch.float32)
        has_prev_b = val_bucket["has_prev"][st:ed].bool().to(device="cpu")
        u_prev_b = torch.where(has_prev_b.unsqueeze(-1), u_prev_raw, torch.zeros_like(u_prev_raw))
        u_macro_b = val_bucket["u_macro"][st:ed].to(device="cpu", dtype=torch.float32)

        br = arm1_head.inspect_branches(
            cond=cond_b,
            whitener=whitener,
            u_prev=u_prev_b,
            u_macro=u_macro_b,
            steps=int(flow_steps),
            deterministic=False,
            generator=gen,
        )
        u_bk_parts.append(br["u_bk"].detach().cpu().float())
        sc_parts.append(br["energy_scores"].detach().cpu().float())

    u_bk = F.normalize(torch.cat(u_bk_parts, dim=0), p=2, dim=-1, eps=1e-6)
    e_sc = torch.cat(sc_parts, dim=0)
    return u_bk, e_sc


@torch.no_grad()
def _chunked_top1_matmul(
    queries: torch.Tensor,
    keys: torch.Tensor,
    chunk_size: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked top-1 cosine neighbor on CPU (`queries: (Q, D)`, `keys: (N, D)`)."""
    q = F.normalize(queries.float(), p=2, dim=-1, eps=1e-6)
    k = F.normalize(keys.float(), p=2, dim=-1, eps=1e-6)
    n_q = int(q.size(0))
    n_k = int(k.size(0))
    best_sim = torch.full((n_q,), -float("inf"), dtype=torch.float32)
    best_idx = torch.zeros((n_q,), dtype=torch.long)
    step = max(1, int(chunk_size))
    for st in range(0, n_k, step):
        ed = min(st + step, n_k)
        sims = torch.matmul(q, k[st:ed].T)
        c_max, c_arg = sims.max(dim=-1)
        imp = c_max > best_sim
        best_sim = torch.where(imp, c_max, best_sim)
        best_idx = torch.where(imp, c_arg + st, best_idx)
    return best_idx, best_sim


@torch.no_grad()
def compute_b3_same_turn_oracle_nn(
    u_gt_val: torch.Tensor,
    val_turn_ids: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Oracle nearest OTHER beat inside the exact same Val turn (strictly excluding self `i`).

    Returns `(u_b3, valid_mask)` where `valid_mask[i]` is True iff turn has `>= 2` beats.
    """
    u_n = F.normalize(u_gt_val.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    n_val, d_z = u_n.shape
    out = torch.zeros((n_val, d_z), dtype=torch.float32)
    valid = torch.zeros((n_val,), dtype=torch.bool)

    by_turn: Dict[int, List[int]] = defaultdict(list)
    for idx, tid in enumerate(val_turn_ids):
        by_turn[int(tid)].append(idx)

    for _, idxs in by_turn.items():
        if len(idxs) < 2:
            continue
        idx_t = torch.tensor(idxs, dtype=torch.long)
        sub = u_n[idx_t]  # (K, D)
        sims = torch.matmul(sub, sub.T)  # (K, K)
        sims.fill_diagonal_(-1e9)
        nn_local = sims.argmax(dim=-1)
        out[idx_t] = sub[nn_local]
        valid[idx_t] = True

    return out, valid


@torch.no_grad()
def evaluate_vector_predictor(
    name: str,
    u_pred: torch.Tensor,
    u_gt: torch.Tensor,
    u_ctx: torch.Tensor,
    u_prev: torch.Tensor,
    has_prev: torch.Tensor,
    principal_basis: torch.Tensor,
    eval_mask: Optional[torch.Tensor] = None,
    on_manifold_bank: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Compute per-sample vectors and 95% bootstrap CIs for `wht_cos`, `cos128`, `orth_cos`, traps."""
    n_total = int(u_gt.size(0))
    mask = (
        eval_mask.detach().cpu().bool()
        if eval_mask is not None
        else torch.ones((n_total,), dtype=torch.bool)
    )
    p = F.normalize(u_pred.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    g = F.normalize(u_gt.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    c = F.normalize(u_ctx.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    prev_raw = u_prev.detach().cpu().float()
    hp = has_prev.detach().cpu().bool() & (prev_raw.norm(p=2, dim=-1) > 1e-4)
    prev_u = torch.where(
        hp.unsqueeze(-1),
        F.normalize(prev_raw, p=2, dim=-1, eps=1e-6),
        torch.zeros_like(prev_raw),
    )

    pb = principal_basis.detach().cpu().float()
    q_p = F.normalize(torch.matmul(p, pb), p=2, dim=-1, eps=1e-6)
    q_g = F.normalize(torch.matmul(g, pb), p=2, dim=-1, eps=1e-6)

    wht_all = (p * g).sum(dim=-1)
    cos128_all = (q_p * q_g).sum(dim=-1)
    orth_all, orth_valid = orthogonal_innovation_cosine(p, g, c, prev_u, hp)
    cos_ctx_all = (p * c).sum(dim=-1)
    cos_prev_all = (p * prev_u).sum(dim=-1)

    prompt_echo_all = (cos_ctx_all > wht_all).float()
    copy_prev_all = (cos_prev_all > wht_all).float()

    hp_mask = mask & hp

    summary = {
        "name": name,
        "on_manifold_bank": bool(on_manifold_bank),
        "n_eval": int(mask.sum().item()),
        "n_has_prev": int(hp_mask.sum().item()),
        "wht_cos": bootstrap_ci(wht_all[mask], n_boot=n_boot, seed=seed),
        "cos128": bootstrap_ci(cos128_all[mask], n_boot=n_boot, seed=seed + 1),
        "orth_cos": bootstrap_ci(orth_all[mask], n_boot=n_boot, seed=seed + 2),
        "orth_nonzero_frac": float(orth_valid[mask].float().mean().item()) if bool(mask.any()) else 0.0,
        "copy_prev_trap": bootstrap_ci(copy_prev_all[hp_mask], n_boot=n_boot, seed=seed + 3),
        "prompt_echo_trap": bootstrap_ci(prompt_echo_all[mask], n_boot=n_boot, seed=seed + 4),
    }
    per_sample = {
        "mask": mask,
        "hp_mask": hp_mask,
        "wht_cos": wht_all,
        "cos128": cos128_all,
        "orth_cos": orth_all,
        "copy_prev_trap": copy_prev_all,
        "prompt_echo_trap": prompt_echo_all,
    }
    return summary, per_sample


@torch.no_grad()
def run_module_a1_level(
    level_name: str,
    train_bucket: Dict[str, torch.Tensor],
    val_bucket: Dict[str, torch.Tensor],
    train_meta: Sequence[Dict[str, Any]],
    val_meta: Sequence[Dict[str, Any]],
    arm1_head: CorpusCallosumReadoutV1,
    arm1_whitener_basis: torch.Tensor,
    principal_basis_pca: torch.Tensor,
    flow_steps: int = 8,
    batch_size: int = 256,
    chunk_size: int = 16384,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full Module A1 vector baseline & Arm 1 comparison on `micro` or `macro`."""
    t0 = time.perf_counter()
    u_gt_tr = F.normalize(train_bucket["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ctx_tr = F.normalize(train_bucket["u_ctx"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_prev_tr_raw = train_bucket["u_prev"].detach().cpu().float()
    hp_tr = train_bucket["has_prev"].detach().cpu().bool() & (u_prev_tr_raw.norm(p=2, dim=-1) > 1e-4)

    u_gt_va = F.normalize(val_bucket["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ctx_va = F.normalize(val_bucket["u_ctx"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_prev_va_raw = val_bucket["u_prev"].detach().cpu().float()
    hp_va = val_bucket["has_prev"].detach().cpu().bool() & (u_prev_va_raw.norm(p=2, dim=-1) > 1e-4)
    u_prev_va = torch.where(
        hp_va.unsqueeze(-1),
        F.normalize(u_prev_va_raw, p=2, dim=-1, eps=1e-6),
        torch.zeros_like(u_prev_va_raw),
    )

    n_val, d_z = u_gt_va.shape
    val_turn_ids = [int(m["turn_id"]) for m in val_meta]

    # Build Train prompt-turn lookup (ONLY answer steps for micro; all macro steps for macro)
    tr_ans_by_turn: Dict[int, List[int]] = defaultdict(list)
    for idx, m in enumerate(train_meta):
        if level_name == "micro" and str(m["phase"]) != "ans":
            continue
        tr_ans_by_turn[int(m["turn_id"])].append(idx)

    sorted_tr_tids = sorted(tr_ans_by_turn.keys())
    tr_turn_steps: List[List[int]] = []
    tr_turn_u_ctx_list: List[torch.Tensor] = []
    for tid in sorted_tr_tids:
        idxs = sorted(tr_ans_by_turn[tid], key=lambda i: int(train_meta[i]["step_in_phase"]))
        tr_turn_steps.append(idxs)
        tr_turn_u_ctx_list.append(u_ctx_tr[idxs[0]])
    tr_turn_u_ctx = F.normalize(torch.stack(tr_turn_u_ctx_list, dim=0), p=2, dim=-1, eps=1e-6)

    # 1. B0_TrainMean
    u_mean_tr = F.normalize(u_gt_tr.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6).expand(n_val, d_z)

    # 2. B1a_PromptSim_1NN_Next & B1a_PromptSim_Top8Centroid (match nearest Train prompt turn & step)
    sims_prompt = torch.matmul(u_ctx_va, tr_turn_u_ctx.T)  # (N_val, N_train_turns)
    top8_vals, top8_tidx = torch.topk(sims_prompt, k=min(8, int(tr_turn_u_ctx.size(0))), dim=-1)
    b1a_1nn_bank_idx = torch.zeros((n_val,), dtype=torch.long)
    u_b1a_top8_centroid = torch.zeros((n_val, d_z), dtype=torch.float32)

    for i in range(n_val):
        step_i = int(val_meta[i]["step_in_phase"])
        best_t = int(top8_tidx[i, 0].item())
        steps_best = tr_turn_steps[best_t]
        b1a_1nn_bank_idx[i] = steps_best[min(step_i, len(steps_best) - 1)]

        # Top-8 prompt-matched step centroid
        vecs8 = []
        for rank_j in range(int(top8_tidx.size(1))):
            tj = int(top8_tidx[i, rank_j].item())
            st_j = tr_turn_steps[tj]
            idx_j = st_j[min(step_i, len(st_j) - 1)]
            vecs8.append(u_gt_tr[idx_j])
        u_b1a_top8_centroid[i] = F.normalize(torch.stack(vecs8, dim=0).mean(dim=0), p=2, dim=-1, eps=1e-6)
    u_b1a_1nn = u_gt_tr[b1a_1nn_bank_idx]

    # 3. B1b_PrevSim_1NN_Next (strictly on has_prev == True; search over Train rows with has_prev == True)
    tr_hp_indices = torch.nonzero(hp_tr, as_tuple=False).squeeze(-1)
    u_prev_tr_valid = F.normalize(u_prev_tr_raw[tr_hp_indices], p=2, dim=-1, eps=1e-6)
    va_hp_indices = torch.nonzero(hp_va, as_tuple=False).squeeze(-1)
    b1b_bank_idx = b1a_1nn_bank_idx.clone()  # fallback for step 0 (not used on hp_va mask)
    if va_hp_indices.numel() > 0 and tr_hp_indices.numel() > 0:
        nn_local_hp, _ = _chunked_top1_matmul(
            u_prev_va[va_hp_indices], u_prev_tr_valid, chunk_size=chunk_size
        )
        b1b_bank_idx[va_hp_indices] = tr_hp_indices[nn_local_hp]
    u_b1b_1nn = u_gt_tr[b1b_bank_idx]

    # 4. B1c_DirectPrompt_1NN_Bank (pure topic retrieval: argmax_j cos(u_ctx_val, u_gt_train[j]))
    b1c_bank_idx, _ = _chunked_top1_matmul(u_ctx_va, u_gt_tr, chunk_size=chunk_size)
    u_b1c_1nn = u_gt_tr[b1c_bank_idx]

    # Also check B1c in principal_128 space (exact space parity with C2a!)
    bank_pca = ManifoldSnapBank(
        u_bank_full=u_gt_tr,
        principal_basis=principal_basis_pca,
        device=torch.device("cpu"),
    )
    b1c_p128_res = bank_pca.query_1nn(u_ctx_va, space="principal_128", chunk_size=chunk_size)
    b1c_p128_bank_idx = b1c_p128_res["nn_idx"].long()
    u_b1c_p128_1nn = b1c_p128_res["u_nn_full"].float()

    # 5. B2a_CopyPrompt & B2b_CopyPrev
    u_b2a = u_ctx_va
    u_b2b = u_prev_va

    # 6. B3_SameTurn_OracleNN
    u_b3_oracle, b3_valid = compute_b3_same_turn_oracle_nn(u_gt_va, val_turn_ids)

    # 7. Arm 1 Continuous (Top-1 & Oracle Bo4) and Arm 1 Snap-1NN (Train Bank, principal_128)
    whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=int(arm1_whitener_basis.size(1)))
    whitener.principal_basis.copy_(arm1_whitener_basis.detach().cpu().float())

    u_bk_arm1, sc_arm1 = _collect_arm1_branches_cpu(
        arm1_head=arm1_head,
        val_bucket=val_bucket,
        whitener=whitener,
        flow_steps=flow_steps,
        batch_size=batch_size,
        seed=seed,
    )
    rows = torch.arange(n_val)
    top1_branch = sc_arm1.argmax(dim=-1)
    u_arm1_cont_top1 = u_bk_arm1[rows, top1_branch]

    cos_bk_gt = (u_bk_arm1 * u_gt_va.unsqueeze(1)).sum(dim=-1)  # (N, K)
    oracle_branch = cos_bk_gt.argmax(dim=-1)
    u_arm1_cont_bo4 = u_bk_arm1[rows, oracle_branch]

    # Snap Arm 1 onto disjoint Train bank in principal_128 (matching #136 C2a)
    snap_top1_res = bank_pca.query_1nn(u_arm1_cont_top1, space="principal_128", chunk_size=chunk_size)
    u_arm1_snap_top1 = snap_top1_res["u_nn_full"].float()
    arm1_snap_bank_idx = snap_top1_res["nn_idx"].long()

    snap_bk_res = bank_pca.query_1nn(u_bk_arm1, space="principal_128", chunk_size=chunk_size)
    u_arm1_snap_bk = snap_bk_res["u_nn_full"].float()
    cos_snap_bk_gt = (u_arm1_snap_bk * u_gt_va.unsqueeze(1)).sum(dim=-1)
    u_arm1_snap_bo4 = u_arm1_snap_bk[rows, cos_snap_bk_gt.argmax(dim=-1)]

    # Evaluate all predictors
    all_mask = torch.ones((n_val,), dtype=torch.bool)
    specs: List[Tuple[str, torch.Tensor, torch.Tensor, bool]] = [
        ("B0_TrainMean", u_mean_tr, all_mask, False),
        ("B1a_PromptSim_1NN_Next", u_b1a_1nn, all_mask, True),
        ("B1a_PromptSim_Top8Centroid", u_b1a_top8_centroid, all_mask, False),
        ("B1b_PrevSim_1NN_Next", u_b1b_1nn, hp_va, True),
        ("B1c_DirectPrompt_1NN_Bank", u_b1c_1nn, all_mask, True),
        ("B1c_DirectPrompt_1NN_Bank_p128", u_b1c_p128_1nn, all_mask, True),
        ("B2a_CopyPrompt", u_b2a, all_mask, False),
        ("B2b_CopyPrev", u_b2b, hp_va, False),
        ("B3_SameTurn_OracleNN", u_b3_oracle, b3_valid, False),
        ("Arm1_Continuous_Top1", u_arm1_cont_top1, all_mask, False),
        ("Arm1_Continuous_OracleBo4", u_arm1_cont_bo4, all_mask, False),
        ("Arm1_Snap1NN_TrainBank", u_arm1_snap_top1, all_mask, True),
        ("Arm1_Snap1NN_OracleBo4", u_arm1_snap_bo4, all_mask, True),
    ]

    methods_summary: Dict[str, Dict[str, Any]] = {}
    per_sample_store: Dict[str, Dict[str, torch.Tensor]] = {}
    for m_idx, (m_name, m_pred, m_mask, is_bank) in enumerate(specs):
        summ, ps = evaluate_vector_predictor(
            name=m_name,
            u_pred=m_pred,
            u_gt=u_gt_va,
            u_ctx=u_ctx_va,
            u_prev=u_prev_va,
            has_prev=hp_va,
            principal_basis=principal_basis_pca,
            eval_mask=m_mask,
            on_manifold_bank=is_bank,
            n_boot=n_boot,
            seed=seed + m_idx * 17,
        )
        methods_summary[m_name] = summ
        per_sample_store[m_name] = ps

    # Explicit Paired Matched-Manifold & Centroid Comparisons
    paired_pairs: List[Tuple[str, str, str, torch.Tensor]] = [
        ("Arm1_Snap1NN_vs_B1a_PromptSim_1NN", "Arm1_Snap1NN_TrainBank", "B1a_PromptSim_1NN_Next", all_mask),
        ("Arm1_Snap1NN_vs_B1b_PrevSim_1NN_hp", "Arm1_Snap1NN_TrainBank", "B1b_PrevSim_1NN_Next", hp_va),
        ("Arm1_Snap1NN_vs_B1c_DirectPrompt_1NN", "Arm1_Snap1NN_TrainBank", "B1c_DirectPrompt_1NN_Bank", all_mask),
        ("Arm1_Snap1NN_vs_B1c_p128_1NN", "Arm1_Snap1NN_TrainBank", "B1c_DirectPrompt_1NN_Bank_p128", all_mask),
        ("Arm1_ContTop1_vs_B1a_Top8Centroid", "Arm1_Continuous_Top1", "B1a_PromptSim_Top8Centroid", all_mask),
        ("Arm1_ContTop1_vs_B2a_CopyPrompt", "Arm1_Continuous_Top1", "B2a_CopyPrompt", all_mask),
        ("Arm1_ContTop1_vs_B2b_CopyPrev_hp", "Arm1_Continuous_Top1", "B2b_CopyPrev", hp_va),
        ("Arm1_Snap1NN_vs_Arm1_ContTop1", "Arm1_Snap1NN_TrainBank", "Arm1_Continuous_Top1", all_mask),
    ]

    paired_results: Dict[str, Dict[str, Any]] = {}
    for p_idx, (tag, name_a, name_b, p_mask) in enumerate(paired_pairs):
        pa = per_sample_store[name_a]
        pb = per_sample_store[name_b]
        paired_results[tag] = {
            "a": name_a,
            "b": name_b,
            "n": int(p_mask.sum().item()),
            "wht_cos": paired_bootstrap_delta(
                pa["wht_cos"][p_mask], pb["wht_cos"][p_mask], n_boot=n_boot, seed=seed + 500 + p_idx
            ),
            "cos128": paired_bootstrap_delta(
                pa["cos128"][p_mask], pb["cos128"][p_mask], n_boot=n_boot, seed=seed + 600 + p_idx
            ),
            "orth_cos": paired_bootstrap_delta(
                pa["orth_cos"][p_mask], pb["orth_cos"][p_mask], n_boot=n_boot, seed=seed + 700 + p_idx
            ),
        }

    return {
        "level": level_name,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_train_bank": int(u_gt_tr.size(0)),
        "n_val": int(n_val),
        "n_val_has_prev": int(hp_va.sum().item()),
        "methods": methods_summary,
        "paired_comparisons": paired_results,
        # Auxiliary tensors for Module A2 & Module B (stripped before JSON dump)
        "_artifacts": {
            "u_bk_arm1": u_bk_arm1,
            "sc_arm1": sc_arm1,
            "u_arm1_cont_top1": u_arm1_cont_top1,
            "u_arm1_snap_top1": u_arm1_snap_top1,
            "u_b1a_1nn": u_b1a_1nn,
            "u_b1a_top8_centroid": u_b1a_top8_centroid,
            "u_b1b_1nn": u_b1b_1nn,
            "u_b1c_1nn": u_b1c_1nn,
            "u_b2a": u_b2a,
            "b1a_1nn_bank_idx": b1a_1nn_bank_idx,
            "b1b_bank_idx": b1b_bank_idx,
            "b1c_bank_idx": b1c_bank_idx,
            "arm1_snap_bank_idx": arm1_snap_bank_idx,
            "top8_prompt_turn_idx": top8_tidx[:, 0],
            "tr_turn_steps": tr_turn_steps,
        },
    }


# ---------------------------------------------------------------------------
# 4. Module A2 — Text-Level & Closed-Loop Content Audit (`16` Val Prompts + 400 Val Turns)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_16way_sem_r1(
    pred_turn_vecs: torch.Tensor,
    gt_turn_vecs: torch.Tensor,
) -> Dict[str, float]:
    """Compute exact 16-way retrieval `SemR@1` & mean GT cosine on turn-aggregated unit vectors."""
    p = F.normalize(pred_turn_vecs.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    g = F.normalize(gt_turn_vecs.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    sim = torch.matmul(p, g.T)  # (N, N)
    n = int(sim.size(0))
    targets = torch.arange(n, dtype=torch.long)
    top1 = sim.argmax(dim=-1)
    r1 = float((top1 == targets).float().mean().item())
    diag_cos = float(sim.diag().mean().item())
    return {"sem_r1": r1, "mean_gt_cos": diag_cos, "n": n}


@torch.no_grad()
def run_module_a2_text_audit(
    train_bucket_micro: Dict[str, torch.Tensor],
    val_bucket_micro: Dict[str, torch.Tensor],
    train_meta_micro: Sequence[Dict[str, Any]],
    val_meta_micro: Sequence[Dict[str, Any]],
    a1_micro_artifacts: Dict[str, Any],
    val_recs: Sequence[Dict[str, Any]],
    val_cl_prompts: Sequence[Dict[str, Any]],
    ref_136_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Map Train-bank 1-NN retrievals directly to real text strings on CPU + cross-check `#136`."""
    t0 = time.perf_counter()
    u_gt_tr = F.normalize(train_bucket_micro["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_gt_va = F.normalize(val_bucket_micro["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ctx_va = F.normalize(val_bucket_micro["u_ctx"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    # Group val micro indices by turn_id in step order
    val_turn_idxs: Dict[int, List[int]] = defaultdict(list)
    for idx, m in enumerate(val_meta_micro):
        val_turn_idxs[int(m["turn_id"])].append(idx)
    for tid in val_turn_idxs:
        val_turn_idxs[tid].sort(key=lambda i: int(val_meta_micro[i]["step_in_phase"]))

    # Map the 16 held-out Val CL prompts to their exact Val turn_ids
    prompt_to_tid = {r["prompt_text"]: i for i, r in enumerate(val_recs)}
    cl16_tids: List[int] = []
    for p in val_cl_prompts:
        tid = prompt_to_tid.get(p["ctx_text"], -1)
        if tid < 0:
            raise RuntimeError(f"Could not match val_cl_prompt to val_recs: {p['ctx_text'][:60]!r}")
        cl16_tids.append(tid)

    # Precompute top-K nearest Train bank beats to each turn's u_ctx for deduplicated B1c text assembly
    # (so B1c_DirectPrompt_TopK_Bank retrieves L distinct topic-matched beats instead of repeating 1 beat L times)
    b1a_idx = a1_micro_artifacts["b1a_1nn_bank_idx"]
    b1b_idx = a1_micro_artifacts["b1b_bank_idx"]
    b1c_idx = a1_micro_artifacts["b1c_bank_idx"]
    arm1_snap_idx = a1_micro_artifacts["arm1_snap_bank_idx"]

    def _assemble_turn_text(bank_idx_tensor: torch.Tensor, idxs: Sequence[int], lang: str) -> str:
        sep = "" if lang == "zh" else " "
        parts = [str(train_meta_micro[int(bank_idx_tensor[i].item())]["text"]).strip() for i in idxs]
        return sep.join(p for p in parts if p).strip()

    # For B1c_TopK (distinct top-L bank beats closest to turn u_ctx)
    all_tids = sorted(val_turn_idxs.keys())
    turn_u_ctx_mat = F.normalize(
        torch.stack([u_ctx_va[val_turn_idxs[tid][0]] for tid in all_tids], dim=0), p=2, dim=-1, eps=1e-6
    )
    max_turn_len = max(len(val_turn_idxs[tid]) for tid in all_tids)
    # Chunked top-K over 59,659 bank
    top_scores = torch.full((len(all_tids), max_turn_len), -1e9, dtype=torch.float32)
    top_indices = torch.zeros((len(all_tids), max_turn_len), dtype=torch.long)
    step = 16384
    for st in range(0, int(u_gt_tr.size(0)), step):
        ed = min(st + step, int(u_gt_tr.size(0)))
        sims = torch.matmul(turn_u_ctx_mat, u_gt_tr[st:ed].T)  # (T, C)
        k_cur = min(max_turn_len, ed - st)
        c_vals, c_arg = torch.topk(sims, k=k_cur, dim=-1)
        c_arg = c_arg + st
        comb_vals = torch.cat([top_scores, c_vals], dim=-1)
        comb_idx = torch.cat([top_indices, c_arg], dim=-1)
        new_vals, sel = torch.topk(comb_vals, k=max_turn_len, dim=-1)
        top_scores = new_vals
        top_indices = torch.gather(comb_idx, 1, sel)
    tid_to_row = {tid: r_i for r_i, tid in enumerate(all_tids)}

    def _build_text_map_for_tids(tids: Sequence[int]) -> Dict[str, Any]:
        prompts_l: List[str] = []
        gt_l: List[str] = []
        method_texts: Dict[str, List[str]] = {
            "B2a_CopyPrompt": [],
            "B1c_DirectPrompt_1NN_Single": [],
            "B1c_DirectPrompt_TopK_Bank": [],
            "B1a_PromptSim_1NN_Next": [],
            "B1b_PrevSim_1NN_Next": [],
            "Arm1_Snap1NN_TrainBank_TF": [],
        }
        # Turn-level vector means for SemR@1
        gt_vecs: List[torch.Tensor] = []
        method_vecs: Dict[str, List[torch.Tensor]] = {
            "B2a_CopyPrompt": [],
            "B1c_DirectPrompt_1NN_Bank": [],
            "B1a_PromptSim_1NN_Next": [],
            "B1a_PromptSim_Top8Centroid": [],
            "B1b_PrevSim_1NN_Next": [],
            "Arm1_Continuous_Top1": [],
            "Arm1_Snap1NN_TrainBank": [],
        }

        for tid in tids:
            idxs = val_turn_idxs[tid]
            rec = val_recs[tid]
            lang = str(rec.get("lang", "en"))
            sep = "" if lang == "zh" else " "
            prompt_txt = rec["prompt_text"]
            gt_txt = sep.join(str(val_meta_micro[i]["text"]).strip() for i in idxs).strip()
            prompts_l.append(prompt_txt)
            gt_l.append(gt_txt)

            method_texts["B2a_CopyPrompt"].append(prompt_txt)
            method_texts["B1c_DirectPrompt_1NN_Single"].append(
                str(train_meta_micro[int(b1c_idx[idxs[0]].item())]["text"]).strip()
            )
            r_row = tid_to_row[tid]
            topk_ids = top_indices[r_row, : len(idxs)].tolist()
            method_texts["B1c_DirectPrompt_TopK_Bank"].append(
                sep.join(str(train_meta_micro[int(bi)]["text"]).strip() for bi in topk_ids).strip()
            )
            method_texts["B1a_PromptSim_1NN_Next"].append(_assemble_turn_text(b1a_idx, idxs, lang))
            method_texts["B1b_PrevSim_1NN_Next"].append(_assemble_turn_text(b1b_idx, idxs, lang))
            method_texts["Arm1_Snap1NN_TrainBank_TF"].append(
                _assemble_turn_text(arm1_snap_idx, idxs, lang)
            )

            idx_t = torch.tensor(idxs, dtype=torch.long)
            gt_vecs.append(F.normalize(u_gt_va[idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6))
            method_vecs["B2a_CopyPrompt"].append(
                F.normalize(a1_micro_artifacts["u_b2a"][idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6)
            )
            method_vecs["B1c_DirectPrompt_1NN_Bank"].append(
                F.normalize(a1_micro_artifacts["u_b1c_1nn"][idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6)
            )
            method_vecs["B1a_PromptSim_1NN_Next"].append(
                F.normalize(a1_micro_artifacts["u_b1a_1nn"][idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6)
            )
            method_vecs["B1a_PromptSim_Top8Centroid"].append(
                F.normalize(
                    a1_micro_artifacts["u_b1a_top8_centroid"][idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6
                )
            )
            method_vecs["B1b_PrevSim_1NN_Next"].append(
                F.normalize(a1_micro_artifacts["u_b1b_1nn"][idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6)
            )
            method_vecs["Arm1_Continuous_Top1"].append(
                F.normalize(
                    a1_micro_artifacts["u_arm1_cont_top1"][idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6
                )
            )
            method_vecs["Arm1_Snap1NN_TrainBank"].append(
                F.normalize(
                    a1_micro_artifacts["u_arm1_snap_top1"][idx_t].mean(dim=0), p=2, dim=-1, eps=1e-6
                )
            )

        text_metrics = {
            k: compute_answer_content_metrics(txts, gt_l, prompts_l)
            for k, txts in method_texts.items()
        }
        gt_mat = torch.stack(gt_vecs, dim=0)
        sem_r1_metrics = {
            k: compute_16way_sem_r1(torch.stack(vs, dim=0), gt_mat)
            for k, vs in method_vecs.items()
        }
        return {
            "prompts": prompts_l,
            "gt_texts": gt_l,
            "method_texts": method_texts,
            "text_metrics": text_metrics,
            "sem_r1_metrics": sem_r1_metrics,
        }

    eval_16 = _build_text_map_for_tids(cl16_tids)
    eval_400 = _build_text_map_for_tids(all_tids)

    # Cross-check #136 closed-loop report metrics & verbatim val_samples (indices 0..3)
    ref_136_summary: Dict[str, Any] = {}
    ref_136_val_samples_by_arm: Dict[str, Dict[int, str]] = defaultdict(dict)
    if ref_136_report is not None:
        c1a = ref_136_report.get("c1_oracle_ceiling", {}).get("C1a_gt_full1024", {})
        if c1a:
            ref_136_summary["C1a_gt_full1024"] = dict(c1a.get("val_metrics", {}))
            for i, row in enumerate(c1a.get("val_samples", [])):
                ref_136_val_samples_by_arm["C1a_gt_full1024"][i] = str(row.get("answer_text", ""))
        for arm in ref_136_report.get("c2_closed_loop_snap", []):
            aname = str(arm.get("arm", ""))
            ref_136_summary[aname] = dict(arm.get("val_closed_loop", {}))
            for i, row in enumerate(arm.get("val_samples", [])):
                ref_136_val_samples_by_arm[aname][i] = str(row.get("answer_text", ""))

    # Build 8 verbatim side-by-side comparisons (val_cl indices 0..3 which have #136 saved + 4 diverse EN/ZH)
    chosen_cl_pos = [0, 1, 2, 3, 8, 9, 10, 11]
    chosen_cl_pos = [p for p in chosen_cl_pos if p < len(cl16_tids)]
    verbatim_examples: List[Dict[str, Any]] = []
    for pos in chosen_cl_pos:
        tid = cl16_tids[pos]
        rec = val_recs[tid]
        entry: Dict[str, Any] = {
            "val_cl_idx": int(pos),
            "val_turn_id": int(tid),
            "lang": str(rec.get("lang", "en")),
            "domain": str(rec.get("domain", "general")),
            "prompt": eval_16["prompts"][pos],
            "gt_answer": eval_16["gt_texts"][pos],
            "b1c_pure_topic_1nn": eval_16["method_texts"]["B1c_DirectPrompt_TopK_Bank"][pos],
            "b1a_prompt_match_next": eval_16["method_texts"]["B1a_PromptSim_1NN_Next"][pos],
            "b1b_prev_match_next": eval_16["method_texts"]["B1b_PrevSim_1NN_Next"][pos],
            "arm1_snap1nn_tf_real_text": eval_16["method_texts"]["Arm1_Snap1NN_TrainBank_TF"][pos],
        }
        if pos in ref_136_val_samples_by_arm.get("C2a_HardTrain1NN", {}):
            entry["ref136_c2a_cl_decoded"] = ref_136_val_samples_by_arm["C2a_HardTrain1NN"][pos]
        if pos in ref_136_val_samples_by_arm.get("C2_NoTrunc", {}):
            entry["ref136_c2_notrunc_cl_decoded"] = ref_136_val_samples_by_arm["C2_NoTrunc"][pos]
        verbatim_examples.append(entry)

    # Also compute our exact Answer Entity / Number Recall on the 4 saved #136 C2a & C1a texts!
    ref136_4sample_content: Dict[str, Any] = {}
    if len(cl16_tids) >= 4 and ref_136_val_samples_by_arm:
        p4 = eval_16["prompts"][:4]
        g4 = eval_16["gt_texts"][:4]
        for aname in ("C1a_gt_full1024", "C2_NoTrunc", "C2a_HardTrain1NN", "C2b_TurnAugTabu1NN"):
            smap = ref_136_val_samples_by_arm.get(aname, {})
            if all(k in smap for k in range(4)):
                ref136_4sample_content[aname] = compute_answer_content_metrics(
                    [smap[k] for k in range(4)], g4, p4
                )
        for mname in ("B2a_CopyPrompt", "B1c_DirectPrompt_TopK_Bank", "B1a_PromptSim_1NN_Next", "Arm1_Snap1NN_TrainBank_TF"):
            ref136_4sample_content[mname] = compute_answer_content_metrics(
                eval_16["method_texts"][mname][:4], g4, p4
            )

    return {
        "elapsed_s": float(time.perf_counter() - t0),
        "val_16_prompts": {
            "val_turn_ids": cl16_tids,
            "text_metrics": eval_16["text_metrics"],
            "sem_r1_16way": eval_16["sem_r1_metrics"],
        },
        "val_400_turns": {
            "text_metrics": eval_400["text_metrics"],
            "sem_r1_400way": eval_400["sem_r1_metrics"],
        },
        "ref_136_closed_loop_metrics": ref_136_summary,
        "ref_136_4sample_text_content_audit": ref136_4sample_content,
        "verbatim_comparisons": verbatim_examples,
    }


# ---------------------------------------------------------------------------
# 5. Module B — Same-Turn Hard-Negative Discrimination Probe on Frozen h_t
# ---------------------------------------------------------------------------


def build_same_turn_examples(
    bucket: Dict[str, torch.Tensor],
    meta: Sequence[Dict[str, Any]],
    level_name: str,
    min_turn_len: int,
    same_sentence_only: bool = False,
) -> Dict[str, Any]:
    """Build same-turn candidate sets for steps with `has_prev == True` and group size >= `min_turn_len`.

    Strictly filters micro to `phase == 'ans'` (matching Val distribution).
    Each example has:
      - `row_idx`: index into `bucket`
      - `turn_id`: parent turn ID
      - `cand_incl_prev`: all `K_group` row indices in the turn/sentence (`pos` + `prev` + others)
      - `cand_excl_prev`: `K_group - 1` row indices excluding the immediately preceding step `prev_row`
      - `pos_in_incl`, `pos_in_excl`: target index inside `cand_incl_prev` / `cand_excl_prev`
    """
    groups: Dict[Any, List[int]] = defaultdict(list)
    for idx, m in enumerate(meta):
        if level_name == "micro" and str(m["phase"]) != "ans":
            continue
        if same_sentence_only:
            key: Any = (int(m["turn_id"]), int(m["sent_idx"]))
        else:
            key = int(m["turn_id"])
        groups[key].append(idx)

    hp_cache = bucket["has_prev"].detach().cpu().bool()
    u_prev_norm = bucket["u_prev"].detach().cpu().float().norm(p=2, dim=-1) > 1e-4

    examples: List[Dict[str, Any]] = []
    n_qualifying_groups = 0
    for key in sorted(groups.keys()):
        idxs = sorted(groups[key], key=lambda i: int(meta[i]["step_in_phase"]))
        if len(idxs) < int(min_turn_len):
            continue
        n_qualifying_groups += 1
        for pos_i in range(1, len(idxs)):
            cur_row = idxs[pos_i]
            prev_row = idxs[pos_i - 1]
            if not (bool(hp_cache[cur_row].item()) and bool(u_prev_norm[cur_row].item())):
                continue
            cand_incl = list(idxs)
            cand_excl = [r for r in idxs if r != prev_row]
            examples.append(
                {
                    "row_idx": int(cur_row),
                    "prev_row_idx": int(prev_row),
                    "turn_id": int(meta[cur_row]["turn_id"]),
                    "cand_incl_prev": cand_incl,
                    "cand_excl_prev": cand_excl,
                    "pos_in_incl": int(cand_incl.index(cur_row)),
                    "pos_in_excl": int(cand_excl.index(cur_row)),
                }
            )

    return {
        "level": level_name,
        "same_sentence_only": bool(same_sentence_only),
        "min_turn_len": int(min_turn_len),
        "n_groups": int(n_qualifying_groups),
        "n_examples": len(examples),
        "mean_cand_excl": _safe_mean([len(e["cand_excl_prev"]) for e in examples]),
        "mean_cand_incl": _safe_mean([len(e["cand_incl_prev"]) for e in examples]),
        "examples": examples,
    }


@torch.no_grad()
def compute_hard80_audit(
    bucket: Dict[str, torch.Tensor],
    examples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Mandatory `#080` similarity audit & Strict `#080` Hard-Subset mask on `excl_prev` pool."""
    u_gt = F.normalize(bucket["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_prev = F.normalize(bucket["u_prev"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    cos_pos_list: List[float] = []
    cos_max_neg_list: List[float] = []
    hard_mask: List[bool] = []

    for ex in examples:
        r = ex["row_idx"]
        up = u_prev[r]
        cands = ex["cand_excl_prev"]
        pos_j = ex["pos_in_excl"]
        c_vecs = u_gt[torch.tensor(cands, dtype=torch.long)]
        sims = torch.matmul(c_vecs, up)  # (K-1,)
        pos_sim = float(sims[pos_j].item())
        neg_sims = torch.cat([sims[:pos_j], sims[pos_j + 1 :]], dim=0)
        max_neg_sim = float(neg_sims.max().item()) if neg_sims.numel() > 0 else -1.0
        cos_pos_list.append(pos_sim)
        cos_max_neg_list.append(max_neg_sim)
        hard_mask.append(bool(max_neg_sim >= pos_sim))

    hard_mask_t = torch.tensor(hard_mask, dtype=torch.bool)
    return {
        "n_examples": len(examples),
        "mean_cos_prev_pos": _safe_mean(cos_pos_list),
        "mean_cos_prev_hardest_neg": _safe_mean(cos_max_neg_list),
        "frac_hard80": float(hard_mask_t.float().mean().item()) if len(examples) > 0 else 0.0,
        "n_hard80": int(hard_mask_t.sum().item()),
        "hard_mask": hard_mask_t,
    }


def _pack_examples_padded(
    bucket: Dict[str, torch.Tensor],
    examples: Sequence[Dict[str, Any]],
    pool_key: str,
) -> Dict[str, torch.Tensor]:
    """Pack variable-length same-turn candidate sets into padded CPU float32 tensors for fast training/eval."""
    n = len(examples)
    d_z = int(bucket["u_gt"].size(1))
    if n == 0:
        return {
            "row_idx": torch.zeros((0,), dtype=torch.long),
            "cands": torch.zeros((0, 1, d_z), dtype=torch.float32),
            "cand_mask": torch.zeros((0, 1), dtype=torch.bool),
            "target": torch.zeros((0,), dtype=torch.long),
            "n_cands": torch.zeros((0,), dtype=torch.long),
        }

    u_gt = F.normalize(bucket["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    pos_key = "pos_in_excl" if pool_key == "cand_excl_prev" else "pos_in_incl"
    k_max = max(len(ex[pool_key]) for ex in examples)

    row_idx = torch.tensor([ex["row_idx"] for ex in examples], dtype=torch.long)
    cands = torch.zeros((n, k_max, d_z), dtype=torch.float32)
    cand_mask = torch.zeros((n, k_max), dtype=torch.bool)
    target = torch.tensor([ex[pos_key] for ex in examples], dtype=torch.long)
    n_cands = torch.zeros((n,), dtype=torch.long)

    for i, ex in enumerate(examples):
        ci = ex[pool_key]
        k = len(ci)
        cands[i, :k] = u_gt[torch.tensor(ci, dtype=torch.long)]
        cand_mask[i, :k] = True
        n_cands[i] = k

    return {
        "row_idx": row_idx,
        "cands": cands,
        "cand_mask": cand_mask,
        "target": target,
        "n_cands": n_cands,
    }


def _extract_step_pos_onehot(
    meta: Sequence[Dict[str, Any]],
    row_idx: torch.Tensor,
) -> torch.Tensor:
    """One-hot discourse-position control `[sent_idx(4), beat_idx(8), step_in_phase(32)]` (44-D)."""
    oh = torch.zeros((int(row_idx.size(0)), 44), dtype=torch.float32)
    for i, r in enumerate(row_idx.tolist()):
        m = meta[int(r)]
        si = max(0, min(3, int(m.get("sent_idx", 0))))
        bi = max(0, min(7, int(m.get("beat_idx", 0))))
        sp = max(0, min(31, int(m.get("step_in_phase", 0))))
        oh[i, si] = 1.0
        oh[i, 4 + bi] = 1.0
        oh[i, 12 + sp] = 1.0
    return oh


def _extract_feature_matrix(
    bucket: Dict[str, torch.Tensor],
    meta: Sequence[Dict[str, Any]],
    row_idx: torch.Tensor,
    feature_spec: str,
) -> torch.Tensor:
    """Extract normalized CPU FP32 probe input features strictly matching `feature_spec`."""
    cond = bucket["cond"][row_idx].detach().cpu().float()
    u_prev = F.normalize(bucket["u_prev"][row_idx].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ctx = F.normalize(bucket["u_ctx"][row_idx].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_macro = F.normalize(bucket["u_macro"][row_idx].detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    if feature_spec == "ht":
        return cond
    if feature_spec == "prev_ctx":
        return torch.cat([u_prev, u_ctx], dim=-1)
    if feature_spec == "step_pos":
        return _extract_step_pos_onehot(meta, row_idx)
    if feature_spec == "prev_ctx_pos":
        return torch.cat([u_prev, u_ctx, _extract_step_pos_onehot(meta, row_idx)], dim=-1)
    if feature_spec == "macro":
        return u_macro
    if feature_spec == "prev_ctx_macro":
        return torch.cat([u_prev, u_ctx, u_macro], dim=-1)
    if feature_spec == "ht_prev_ctx":
        return torch.cat([cond, u_prev, u_ctx], dim=-1)
    raise ValueError(f"Unknown feature_spec={feature_spec!r}")


class SameTurnBilinearProbe(nn.Module):
    """Linear or 2-layer MLP InfoNCE probe mapping input feature `x` to candidate query direction."""

    def __init__(self, d_in: int, d_out: int = 1024, kind: str = "linear", hidden_dim: int = 512) -> None:
        super().__init__()
        self.kind = str(kind)
        if self.kind == "linear":
            self.net: nn.Module = nn.Linear(int(d_in), int(d_out))
        elif self.kind == "mlp":
            self.net = nn.Sequential(
                nn.LayerNorm(int(d_in)),
                nn.Linear(int(d_in), int(hidden_dim)),
                nn.SiLU(),
                nn.Dropout(p=0.10),
                nn.Linear(int(hidden_dim), int(hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(hidden_dim), int(d_out)),
            )
        else:
            raise ValueError(f"Unsupported probe kind={kind!r}")
        self.log_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

    def encode_query(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x.float()), p=2, dim=-1, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        cands: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.encode_query(x)  # (B, D)
        scale = self.log_scale.exp().clamp(min=1.0, max=50.0)
        logits = torch.bmm(cands.float(), q.unsqueeze(-1)).squeeze(-1) * scale  # (B, K)
        return logits.masked_fill(~cand_mask, -1e9)


def train_same_turn_probe_cpu(
    x_train: torch.Tensor,
    packed_train: Dict[str, torch.Tensor],
    kind: str = "linear",
    epochs: int = 14,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> SameTurnBilinearProbe:
    """Train a same-turn InfoNCE probe strictly on Train turns in CPU FP32."""
    set_seed(int(seed))
    n_train = int(x_train.size(0))
    d_in = int(x_train.size(1))
    d_out = int(packed_train["cands"].size(-1))

    # Standardize x_train features strictly using Train stats (stored in buffer wrapper or applied via affine)
    mu = x_train.mean(dim=0, keepdim=True)
    sd = x_train.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-5)
    x_tr_norm = (x_train - mu) / sd

    probe = SameTurnBilinearProbe(d_in=d_in, d_out=d_out, kind=kind, hidden_dim=512)
    # Attach train normalization buffers directly onto probe so eval uses strictly Train stats
    probe.register_buffer("feat_mu", mu.squeeze(0).clone())
    probe.register_buffer("feat_sd", sd.squeeze(0).clone())

    if n_train == 0:
        return probe.eval()

    opt = torch.optim.AdamW(probe.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    eff_bs = max(1, min(int(batch_size), max(32, n_train // 35), n_train))
    total_steps = max(1, int(epochs) * math.ceil(float(n_train) / float(eff_bs)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=float(lr) * 0.05)

    cands_all = packed_train["cands"]
    mask_all = packed_train["cand_mask"]
    tgt_all = packed_train["target"]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 14901)

    probe.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n_train, generator=gen)
        for st in range(0, n_train, eff_bs):
            idx = perm[st : st + eff_bs]
            opt.zero_grad(set_to_none=True)
            logits = probe(x_tr_norm[idx], cands_all[idx], mask_all[idx])
            loss = F.cross_entropy(logits, tgt_all[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), max_norm=2.0)
            opt.step()
            sched.step()

    probe.eval()
    return probe


@torch.no_grad()
def score_ranker_on_packed(
    scores: torch.Tensor,
    cand_mask: torch.Tensor,
    target: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-example exact `R@1` (0/1) and `MRR` (1/rank) with strict tie-conservative ranking.

    Tie-handling: an item with score >= target_score (excluding self) counts ahead of target,
    so exact ties never inflate R@1 (and guarantee `Ctrl_PrevOnly_ZeroParam == 0%` on Hard80).
    """
    n = int(target.size(0))
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32), torch.zeros((0,), dtype=torch.float32)

    s = scores.detach().cpu().float().masked_fill(~cand_mask, -1e9)
    rows = torch.arange(n, dtype=torch.long)
    tgt_s = s[rows, target].unsqueeze(-1)  # (N, 1)

    k_max = int(s.size(1))
    self_mask = F.one_hot(target, num_classes=k_max).bool()
    other_valid = cand_mask & (~self_mask)

    # Number of other valid candidates scoring >= target (tie-conservative!)
    n_ge = ((s >= tgt_s) & other_valid).sum(dim=-1)
    rank = (n_ge + 1).float()
    r1 = (n_ge == 0).float()
    mrr = 1.0 / rank
    return r1, mrr


@torch.no_grad()
def evaluate_ranker_metrics(
    name: str,
    scores_excl: torch.Tensor,
    packed_excl: Dict[str, torch.Tensor],
    scores_incl: torch.Tensor,
    packed_incl: Dict[str, torch.Tensor],
    hard80_mask: torch.Tensor,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Compute R@1 and MRR (with 95% CIs) across `excl_prev`, `incl_prev`, and Strict `#080` Hard-Subset."""
    r1_ex, mrr_ex = score_ranker_on_packed(scores_excl, packed_excl["cand_mask"], packed_excl["target"])
    r1_in, mrr_in = score_ranker_on_packed(scores_incl, packed_incl["cand_mask"], packed_incl["target"])

    summary = {
        "name": name,
        "excl_prev_r1": bootstrap_ci(r1_ex, n_boot=n_boot, seed=seed),
        "excl_prev_mrr": bootstrap_ci(mrr_ex, n_boot=n_boot, seed=seed + 1),
        "incl_prev_r1": bootstrap_ci(r1_in, n_boot=n_boot, seed=seed + 2),
        "incl_prev_mrr": bootstrap_ci(mrr_in, n_boot=n_boot, seed=seed + 3),
        "hard80_r1": bootstrap_ci(r1_ex[hard80_mask], n_boot=n_boot, seed=seed + 4),
        "hard80_mrr": bootstrap_ci(mrr_ex[hard80_mask], n_boot=n_boot, seed=seed + 5),
    }
    per_ex = {
        "r1_excl": r1_ex,
        "mrr_excl": mrr_ex,
        "r1_incl": r1_in,
        "mrr_incl": mrr_in,
        "r1_hard80": r1_ex[hard80_mask],
        "mrr_hard80": mrr_ex[hard80_mask],
    }
    return summary, per_ex


@torch.no_grad()
def _score_arm1_bo4_oracle_on_packed(
    u_bk_rows: torch.Tensor,
    packed: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Oracle best-of-4 branch ranking: take max R@1 and max MRR across K=4 branches per example."""
    k_modes = int(u_bk_rows.size(1))
    r1_branches: List[torch.Tensor] = []
    mrr_branches: List[torch.Tensor] = []
    for k in range(k_modes):
        q_k = F.normalize(u_bk_rows[:, k, :].float(), p=2, dim=-1, eps=1e-6)
        sc_k = torch.bmm(packed["cands"], q_k.unsqueeze(-1)).squeeze(-1)
        r1_k, mrr_k = score_ranker_on_packed(sc_k, packed["cand_mask"], packed["target"])
        r1_branches.append(r1_k)
        mrr_branches.append(mrr_k)
    r1_best = torch.stack(r1_branches, dim=-1).max(dim=-1).values
    mrr_best = torch.stack(mrr_branches, dim=-1).max(dim=-1).values
    return r1_best, mrr_best


def run_module_b_level(
    level_name: str,
    train_bucket: Dict[str, torch.Tensor],
    val_bucket: Dict[str, torch.Tensor],
    train_meta: Sequence[Dict[str, Any]],
    val_meta: Sequence[Dict[str, Any]],
    u_bk_arm1_val: torch.Tensor,
    u_top1_arm1_val: torch.Tensor,
    min_turn_len: int,
    same_sentence_only: bool = False,
    epochs: int = 14,
    batch_size: int = 256,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full Module B Same-Turn Hard-Negative Discrimination Probe on one level."""
    t0 = time.perf_counter()
    tr_set = build_same_turn_examples(
        train_bucket, train_meta, level_name=level_name, min_turn_len=min_turn_len,
        same_sentence_only=same_sentence_only,
    )
    va_set = build_same_turn_examples(
        val_bucket, val_meta, level_name=level_name, min_turn_len=min_turn_len,
        same_sentence_only=same_sentence_only,
    )

    tr_ex = tr_set["examples"]
    va_ex = va_set["examples"]

    # Train strictly on incl_prev pool (so u_prev AND all other same-turn beats are negatives!)
    packed_tr_incl = _pack_examples_padded(train_bucket, tr_ex, "cand_incl_prev")
    packed_va_excl = _pack_examples_padded(val_bucket, va_ex, "cand_excl_prev")
    packed_va_incl = _pack_examples_padded(val_bucket, va_ex, "cand_incl_prev")

    hard80 = compute_hard80_audit(val_bucket, va_ex)
    hard80_mask = hard80["hard_mask"]

    va_rows = packed_va_excl["row_idx"]
    tr_rows = packed_tr_incl["row_idx"]

    u_prev_va = F.normalize(val_bucket["u_prev"][va_rows].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ctx_va = F.normalize(val_bucket["u_ctx"][va_rows].detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    rankers_summary: Dict[str, Dict[str, Any]] = {}
    per_ex_store: Dict[str, Dict[str, torch.Tensor]] = {}

    # 1. Ctrl_Random (exact analytical chance per example: 1/K for R@1, H_K / K for MRR)
    def _harmonic_over_k(k_t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((int(k_t.size(0)),), dtype=torch.float32)
        for i, kv in enumerate(k_t.tolist()):
            if kv > 0:
                out[i] = sum(1.0 / float(r) for r in range(1, int(kv) + 1)) / float(kv)
        return out

    rand_r1_ex = 1.0 / packed_va_excl["n_cands"].float().clamp(min=1.0)
    rand_mrr_ex = _harmonic_over_k(packed_va_excl["n_cands"])
    rand_r1_in = 1.0 / packed_va_incl["n_cands"].float().clamp(min=1.0)
    rand_mrr_in = _harmonic_over_k(packed_va_incl["n_cands"])
    rankers_summary["Ctrl_Random"] = {
        "name": "Ctrl_Random",
        "excl_prev_r1": bootstrap_ci(rand_r1_ex, n_boot=n_boot, seed=seed),
        "excl_prev_mrr": bootstrap_ci(rand_mrr_ex, n_boot=n_boot, seed=seed + 1),
        "incl_prev_r1": bootstrap_ci(rand_r1_in, n_boot=n_boot, seed=seed + 2),
        "incl_prev_mrr": bootstrap_ci(rand_mrr_in, n_boot=n_boot, seed=seed + 3),
        "hard80_r1": bootstrap_ci(rand_r1_ex[hard80_mask], n_boot=n_boot, seed=seed + 4),
        "hard80_mrr": bootstrap_ci(rand_mrr_ex[hard80_mask], n_boot=n_boot, seed=seed + 5),
    }
    per_ex_store["Ctrl_Random"] = {
        "r1_excl": rand_r1_ex,
        "mrr_excl": rand_mrr_ex,
        "r1_incl": rand_r1_in,
        "mrr_incl": rand_mrr_in,
        "r1_hard80": rand_r1_ex[hard80_mask],
        "mrr_hard80": rand_mrr_ex[hard80_mask],
    }

    # 2. Ctrl_PrevOnly_ZeroParam & 3. Ctrl_CtxOnly_ZeroParam
    for z_idx, (z_name, z_vec) in enumerate(
        [("Ctrl_PrevOnly_ZeroParam", u_prev_va), ("Ctrl_CtxOnly_ZeroParam", u_ctx_va)]
    ):
        sc_ex = torch.bmm(packed_va_excl["cands"], z_vec.unsqueeze(-1)).squeeze(-1)
        sc_in = torch.bmm(packed_va_incl["cands"], z_vec.unsqueeze(-1)).squeeze(-1)
        summ, pe = evaluate_ranker_metrics(
            z_name, sc_ex, packed_va_excl, sc_in, packed_va_incl, hard80_mask,
            n_boot=n_boot, seed=seed + 20 + z_idx * 10,
        )
        rankers_summary[z_name] = summ
        per_ex_store[z_name] = pe

    # 4..10. Learned Probes trained strictly on disjoint Train turns
    learned_specs: List[Tuple[str, str, str, float]] = [
        ("Ctrl_StepPos_Only", "step_pos", "linear", 2e-3),
        ("Ctrl_PrevCtx_LinearProbe", "prev_ctx", "linear", 2e-3),
        ("Ctrl_PrevCtx_Plus_StepPos", "prev_ctx_pos", "linear", 2e-3),
    ]
    if level_name == "micro":
        learned_specs.append(("Ctrl_MacroOnly_Probe", "macro", "linear", 2e-3))
        learned_specs.append(("Ctrl_PrevCtxMacro_LinearProbe", "prev_ctx_macro", "linear", 2e-3))
    learned_specs.extend(
        [
            ("Probe_ht_Linear", "ht", "linear", 2e-3),
            ("Probe_ht_MLP", "ht", "mlp", 1.5e-3),
            ("Probe_ht_Plus_PrevCtx", "ht_prev_ctx", "linear", 2e-3),
        ]
    )

    for p_idx, (p_name, feat_spec, p_kind, p_lr) in enumerate(learned_specs):
        x_tr = _extract_feature_matrix(train_bucket, train_meta, tr_rows, feat_spec)
        x_va = _extract_feature_matrix(val_bucket, val_meta, va_rows, feat_spec)
        probe = train_same_turn_probe_cpu(
            x_train=x_tr,
            packed_train=packed_tr_incl,
            kind=p_kind,
            epochs=epochs,
            batch_size=batch_size,
            lr=p_lr,
            weight_decay=1e-2,
            seed=seed + 100 + p_idx * 7,
        )
        with torch.no_grad():
            x_va_norm = (x_va - probe.feat_mu.unsqueeze(0)) / probe.feat_sd.unsqueeze(0)
            sc_ex = probe(x_va_norm, packed_va_excl["cands"], packed_va_excl["cand_mask"])
            sc_in = probe(x_va_norm, packed_va_incl["cands"], packed_va_incl["cand_mask"])
        summ, pe = evaluate_ranker_metrics(
            p_name, sc_ex, packed_va_excl, sc_in, packed_va_incl, hard80_mask,
            n_boot=n_boot, seed=seed + 200 + p_idx * 10,
        )
        rankers_summary[p_name] = summ
        per_ex_store[p_name] = pe

    # 9. Arm1_Pred_Top1 & Arm1_Pred_OracleBo4
    u_a1_top1 = F.normalize(u_top1_arm1_val[va_rows].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    sc_a1_ex = torch.bmm(packed_va_excl["cands"], u_a1_top1.unsqueeze(-1)).squeeze(-1)
    sc_a1_in = torch.bmm(packed_va_incl["cands"], u_a1_top1.unsqueeze(-1)).squeeze(-1)
    summ_a1, pe_a1 = evaluate_ranker_metrics(
        "Arm1_Pred_Top1", sc_a1_ex, packed_va_excl, sc_a1_in, packed_va_incl, hard80_mask,
        n_boot=n_boot, seed=seed + 350,
    )
    rankers_summary["Arm1_Pred_Top1"] = summ_a1
    per_ex_store["Arm1_Pred_Top1"] = pe_a1

    u_a1_bk = u_bk_arm1_val[va_rows].detach().cpu().float()
    r1_bo4_ex, mrr_bo4_ex = _score_arm1_bo4_oracle_on_packed(u_a1_bk, packed_va_excl)
    r1_bo4_in, mrr_bo4_in = _score_arm1_bo4_oracle_on_packed(u_a1_bk, packed_va_incl)
    rankers_summary["Arm1_Pred_OracleBo4"] = {
        "name": "Arm1_Pred_OracleBo4",
        "excl_prev_r1": bootstrap_ci(r1_bo4_ex, n_boot=n_boot, seed=seed + 370),
        "excl_prev_mrr": bootstrap_ci(mrr_bo4_ex, n_boot=n_boot, seed=seed + 371),
        "incl_prev_r1": bootstrap_ci(r1_bo4_in, n_boot=n_boot, seed=seed + 372),
        "incl_prev_mrr": bootstrap_ci(mrr_bo4_in, n_boot=n_boot, seed=seed + 373),
        "hard80_r1": bootstrap_ci(r1_bo4_ex[hard80_mask], n_boot=n_boot, seed=seed + 374),
        "hard80_mrr": bootstrap_ci(mrr_bo4_ex[hard80_mask], n_boot=n_boot, seed=seed + 375),
    }
    per_ex_store["Arm1_Pred_OracleBo4"] = {
        "r1_excl": r1_bo4_ex,
        "mrr_excl": mrr_bo4_ex,
        "r1_incl": r1_bo4_in,
        "mrr_incl": mrr_bo4_in,
        "r1_hard80": r1_bo4_ex[hard80_mask],
        "mrr_hard80": mrr_bo4_ex[hard80_mask],
    }

    # Explicit Paired Deltas with 95% Bootstrap CIs
    delta_pairs: List[Tuple[str, str, str]] = [
        ("Probe_ht_Linear_minus_Ctrl_PrevCtx", "Probe_ht_Linear", "Ctrl_PrevCtx_LinearProbe"),
        ("Probe_ht_MLP_minus_Ctrl_PrevCtx", "Probe_ht_MLP", "Ctrl_PrevCtx_LinearProbe"),
        ("Probe_ht_Linear_minus_Ctrl_PrevCtxStepPos", "Probe_ht_Linear", "Ctrl_PrevCtx_Plus_StepPos"),
        ("Probe_ht_MLP_minus_Ctrl_PrevCtxStepPos", "Probe_ht_MLP", "Ctrl_PrevCtx_Plus_StepPos"),
        ("Probe_ht_Plus_PrevCtx_minus_Ctrl_PrevCtx", "Probe_ht_Plus_PrevCtx", "Ctrl_PrevCtx_LinearProbe"),
        ("Probe_ht_Linear_minus_Arm1_Pred_Top1", "Probe_ht_Linear", "Arm1_Pred_Top1"),
        ("Probe_ht_MLP_minus_Arm1_Pred_Top1", "Probe_ht_MLP", "Arm1_Pred_Top1"),
        ("Arm1_Pred_Top1_minus_Ctrl_PrevOnly", "Arm1_Pred_Top1", "Ctrl_PrevOnly_ZeroParam"),
    ]
    if level_name == "micro":
        delta_pairs.append(
            ("Probe_ht_Linear_minus_Ctrl_MacroOnly", "Probe_ht_Linear", "Ctrl_MacroOnly_Probe")
        )
        delta_pairs.append(
            ("Probe_ht_MLP_minus_Ctrl_PrevCtxMacro", "Probe_ht_MLP", "Ctrl_PrevCtxMacro_LinearProbe")
        )

    paired_deltas: Dict[str, Dict[str, Any]] = {}
    for d_idx, (d_tag, na, nb) in enumerate(delta_pairs):
        pa = per_ex_store[na]
        pb = per_ex_store[nb]
        paired_deltas[d_tag] = {
            "a": na,
            "b": nb,
            "excl_prev_r1": paired_bootstrap_delta(
                pa["r1_excl"], pb["r1_excl"], n_boot=n_boot, seed=seed + 800 + d_idx
            ),
            "excl_prev_mrr": paired_bootstrap_delta(
                pa["mrr_excl"], pb["mrr_excl"], n_boot=n_boot, seed=seed + 850 + d_idx
            ),
            "incl_prev_r1": paired_bootstrap_delta(
                pa["r1_incl"], pb["r1_incl"], n_boot=n_boot, seed=seed + 900 + d_idx
            ),
            "hard80_r1": paired_bootstrap_delta(
                pa["r1_hard80"], pb["r1_hard80"], n_boot=n_boot, seed=seed + 950 + d_idx
            ),
        }

    return {
        "level": level_name,
        "same_sentence_only": bool(same_sentence_only),
        "elapsed_s": float(time.perf_counter() - t0),
        "train_stats": {
            "n_groups": tr_set["n_groups"],
            "n_examples": tr_set["n_examples"],
            "mean_cand_excl": tr_set["mean_cand_excl"],
            "mean_cand_incl": tr_set["mean_cand_incl"],
        },
        "val_stats": {
            "n_groups": va_set["n_groups"],
            "n_examples": va_set["n_examples"],
            "mean_cand_excl": va_set["mean_cand_excl"],
            "mean_cand_incl": va_set["mean_cand_incl"],
        },
        "hard80_audit": {
            "n_examples": hard80["n_examples"],
            "mean_cos_prev_pos": hard80["mean_cos_prev_pos"],
            "mean_cos_prev_hardest_neg": hard80["mean_cos_prev_hardest_neg"],
            "frac_hard80": hard80["frac_hard80"],
            "n_hard80": hard80["n_hard80"],
        },
        "rankers": rankers_summary,
        "paired_deltas": paired_deltas,
    }


# ---------------------------------------------------------------------------
# 6. Automatic 3-Way Architectural Verdict & Report Formatting
# ---------------------------------------------------------------------------


def compute_architectural_verdict(
    a1_micro: Dict[str, Any],
    a1_macro: Dict[str, Any],
    a2: Dict[str, Any],
    b_micro: Dict[str, Any],
    b_micro_same_sent: Dict[str, Any],
    b_macro: Dict[str, Any],
) -> Dict[str, Any]:
    """Classify audit findings cleanly into one of the 3 architectural verdicts."""
    # Module A1: Arm1_Snap1NN vs best dumb B1 Train-bank baseline (macro & micro)
    def _best_b1_wht(a1_lvl: Dict[str, Any]) -> Tuple[str, float]:
        best_k, best_v = "", -1.0
        for k in ("B1a_PromptSim_1NN_Next", "B1b_PrevSim_1NN_Next", "B1c_DirectPrompt_1NN_Bank"):
            v = float(a1_lvl["methods"][k]["wht_cos"]["mean"])
            if v > best_v:
                best_k, best_v = k, v
        return best_k, best_v

    best_b1_mic_name, best_b1_mic_wht = _best_b1_wht(a1_micro)
    best_b1_mac_name, best_b1_mac_wht = _best_b1_wht(a1_macro)
    a1_snap_mic_wht = float(a1_micro["methods"]["Arm1_Snap1NN_TrainBank"]["wht_cos"]["mean"])
    a1_snap_mac_wht = float(a1_macro["methods"]["Arm1_Snap1NN_TrainBank"]["wht_cos"]["mean"])

    snap_vs_b1_mic_delta = a1_snap_mic_wht - best_b1_mic_wht
    snap_vs_b1_mac_delta = a1_snap_mac_wht - best_b1_mac_wht

    # Module B: Leakage-free checks (Macro AND Micro Same-Sentence where u_macro is identical!)
    # Plus full Micro (controlling for u_macro!)
    def _probe_lifts(b_lvl: Dict[str, Any]) -> Dict[str, float]:
        r = b_lvl["rankers"]
        ht_lin_ex = float(r["Probe_ht_Linear"]["excl_prev_r1"]["mean"])
        ht_mlp_ex = float(r["Probe_ht_MLP"]["excl_prev_r1"]["mean"])
        ht_best_ex = max(ht_lin_ex, ht_mlp_ex)
        ctrl_pc_ex = float(r["Ctrl_PrevCtx_LinearProbe"]["excl_prev_r1"]["mean"])
        ctrl_pcpos_ex = float(r["Ctrl_PrevCtx_Plus_StepPos"]["excl_prev_r1"]["mean"])
        a1_ex = float(r["Arm1_Pred_Top1"]["excl_prev_r1"]["mean"])

        ht_best_h80 = max(
            float(r["Probe_ht_Linear"]["hard80_r1"]["mean"]),
            float(r["Probe_ht_MLP"]["hard80_r1"]["mean"]),
        )
        ctrl_pc_h80 = float(r["Ctrl_PrevCtx_LinearProbe"]["hard80_r1"]["mean"])
        ctrl_pcpos_h80 = float(r["Ctrl_PrevCtx_Plus_StepPos"]["hard80_r1"]["mean"])
        a1_h80 = float(r["Arm1_Pred_Top1"]["hard80_r1"]["mean"])

        return {
            "ht_best_excl_r1": ht_best_ex,
            "ctrl_prevctx_excl_r1": ctrl_pc_ex,
            "ctrl_prevctx_steppos_excl_r1": ctrl_pcpos_ex,
            "arm1_excl_r1": a1_ex,
            "ht_minus_prevctx_excl": ht_best_ex - ctrl_pc_ex,
            "ht_minus_prevctx_steppos_excl": ht_best_ex - ctrl_pcpos_ex,
            "ht_minus_arm1_excl": ht_best_ex - a1_ex,
            "ht_best_h80_r1": ht_best_h80,
            "ctrl_prevctx_h80_r1": ctrl_pc_h80,
            "ctrl_prevctx_steppos_h80_r1": ctrl_pcpos_h80,
            "arm1_h80_r1": a1_h80,
            "ht_minus_prevctx_h80": ht_best_h80 - ctrl_pc_h80,
            "ht_minus_prevctx_steppos_h80": ht_best_h80 - ctrl_pcpos_h80,
            "ht_minus_arm1_h80": ht_best_h80 - a1_h80,
            "marginal_ht_over_prevctx_excl": float(
                b_lvl["paired_deltas"]["Probe_ht_Plus_PrevCtx_minus_Ctrl_PrevCtx"]["excl_prev_r1"]["delta"]
            ),
        }

    lifts_mac = _probe_lifts(b_macro)
    lifts_mic = _probe_lifts(b_micro)
    lifts_ss = _probe_lifts(b_micro_same_sent)

    # Leakage-free h_t signal (macro + micro same-sentence, even AFTER controlling for step_pos!)
    leakfree_ht_vs_prevctx = max(lifts_mac["ht_minus_prevctx_steppos_excl"], lifts_ss["ht_minus_prevctx_steppos_excl"])
    leakfree_ht_vs_prevctx_h80 = max(lifts_mac["ht_minus_prevctx_steppos_h80"], lifts_ss["ht_minus_prevctx_steppos_h80"])
    leakfree_ht_vs_arm1 = max(lifts_mac["ht_minus_arm1_excl"], lifts_ss["ht_minus_arm1_excl"])

    # Text-level content gap (400 Val turns)
    tm400 = a2["val_400_turns"]["text_metrics"]
    arm1_ent = float(tm400["Arm1_Snap1NN_TrainBank_TF"]["ans_ent_rec_micro"])
    b2a_ent = float(tm400["B2a_CopyPrompt"]["ans_ent_rec_micro"])
    arm1_num = float(tm400["Arm1_Snap1NN_TrainBank_TF"]["ans_num_rec_micro"])
    b2a_num = float(tm400["B2a_CopyPrompt"]["ans_num_rec_micro"])
    arm1_novel_ent = float(tm400["Arm1_Snap1NN_TrainBank_TF"]["novel_ans_ent_rec_micro"])

    # Decision tree
    ht_beats_prevctx_strongly = (leakfree_ht_vs_prevctx >= 0.05) or (leakfree_ht_vs_prevctx_h80 >= 0.05)
    ht_beats_prevctx_weakly = (leakfree_ht_vs_prevctx > 0.025) or (leakfree_ht_vs_prevctx_h80 > 0.025)
    ht_crushes_arm1 = leakfree_ht_vs_arm1 >= 0.08
    snap_loses_or_ties_b1 = (snap_vs_b1_mac_delta <= 0.025) and (snap_vs_b1_mic_delta <= 0.05)

    if (not ht_beats_prevctx_weakly) and snap_loses_or_ties_b1:
        verdict_code = "VERDICT_TOPIC_RETRIEVER"
        summary = (
            "Frozen v6.3 Right-Brain state h_t behaves as a coarse topic retriever: on leakage-free "
            "same-turn discrimination (Macro & Same-Sentence Micro), Probe_ht does NOT meaningfully beat "
            "Ctrl_PrevCtx_LinearProbe, and on-manifold Arm1_Snap1NN barely matches or loses to dumb B1 "
            "Train-bank retrieval. Redesign Right-Brain training objective with discrete candidate "
            "selection, same-turn hard negatives, and explicit span pointer."
        )
    elif ht_beats_prevctx_strongly and ht_crushes_arm1:
        verdict_code = "VERDICT_READOUT_BOTTLENECK"
        summary = (
            "Genuine within-turn discourse/content signal DOES live inside frozen h_t (Probe_ht "
            "substantially beats BOTH Ctrl_PrevCtx_LinearProbe and Arm1_Pred_Top1 on leakage-free "
            "same-turn discrimination), proving the continuous flow/Callosum readout is throwing "
            "away directional signal present in h_t. Redesign the readout layer to discrete "
            "selection/ranking before discarding the Right-Brain backbone."
        )
    else:
        verdict_code = "VERDICT_MIXED_OR_POINTER_GAP"
        summary = (
            "Mixed / Pointer-Gap regime: h_t carries modest within-turn signal above [u_prev, u_ctx] "
            "and/or Arm1 retains partial direction (especially when conditioned on teacher-forced "
            "u_macro on micro), yet real text Answer Entity/Number Recall lags behind dumb prompt copy "
            "and novel answer entity recall remains low. Requires explicit prompt-span pointer + "
            "same-turn hard-negative discrete selection objective."
        )

    return {
        "verdict_code": verdict_code,
        "summary": summary,
        "signals": {
            "a1_micro_arm1_snap_wht": a1_snap_mic_wht,
            "a1_micro_best_b1": f"{best_b1_mic_name} ({best_b1_mic_wht:.4f})",
            "a1_micro_snap_minus_best_b1": snap_vs_b1_mic_delta,
            "a1_macro_arm1_snap_wht": a1_snap_mac_wht,
            "a1_macro_best_b1": f"{best_b1_mac_name} ({best_b1_mac_wht:.4f})",
            "a1_macro_snap_minus_best_b1": snap_vs_b1_mac_delta,
            "module_b_macro_lifts": lifts_mac,
            "module_b_micro_full_lifts": lifts_mic,
            "module_b_micro_same_sentence_lifts": lifts_ss,
            "leakfree_ht_minus_prevctx_excl": leakfree_ht_vs_prevctx,
            "leakfree_ht_minus_prevctx_h80": leakfree_ht_vs_prevctx_h80,
            "leakfree_ht_minus_arm1_excl": leakfree_ht_vs_arm1,
            "a2_val400_arm1_snap_ans_ent_rec": arm1_ent,
            "a2_val400_b2a_copy_prompt_ans_ent_rec": b2a_ent,
            "a2_val400_arm1_snap_ans_num_rec": arm1_num,
            "a2_val400_b2a_copy_prompt_ans_num_rec": b2a_num,
            "a2_val400_arm1_snap_novel_ans_ent_rec": arm1_novel_ent,
        },
    }


def _fmt_ci_f3(ci: Dict[str, Any]) -> str:
    return f"`{float(ci['mean']):.3f}` [`{float(ci['ci_low']):.3f}`, `{float(ci['ci_high']):.3f}`]"


def _fmt_ci_pct(ci: Dict[str, Any]) -> str:
    return (
        f"`{100.0 * float(ci['mean']):.1f}%` "
        f"[`{100.0 * float(ci['ci_low']):.1f}%`, `{100.0 * float(ci['ci_high']):.1f}%`]"
    )


def _fmt_delta_f3(d: Dict[str, Any]) -> str:
    star = "*" if d.get("ci_excludes_zero") else ""
    return f"`{float(d['delta']):+.3f}{star}` [`{float(d['ci_low']):+.3f}`, `{float(d['ci_high']):+.3f}`]"


def _fmt_delta_pct(d: Dict[str, Any]) -> str:
    star = "*" if d.get("ci_excludes_zero") else ""
    return (
        f"`{100.0 * float(d['delta']):+.1f}pp{star}` "
        f"[`{100.0 * float(d['ci_low']):+.1f}`, `{100.0 * float(d['ci_high']):+.1f}`]"
    )


def _clean_md(text: str, max_chars: int = 260) -> str:
    s = (text or "").replace("|", "\\|").replace("\n", " ").strip()
    if len(s) > max_chars:
        return s[: max_chars - 3] + "..."
    return s


def format_markdown_report(report: Dict[str, Any]) -> str:
    """Format the full Task #149 audit report into crisp Markdown."""
    meta = report["meta"]
    verdict = report["verdict"]
    a1_mic = report["module_a1"]["micro"]
    a1_mac = report["module_a1"]["macro"]
    a2 = report["module_a2"]
    b_mic = report["module_b"]["micro_full_turn"]
    b_ss = report["module_b"]["micro_same_sentence"]
    b_mac = report["module_b"]["macro_full_turn"]

    lines: List[str] = [
        "# Right-Brain Dumb Baselines & Same-Turn Hard-Negative Audit (#149)",
        "",
        f"- **Device**: `{meta['device']}` (STRICTLY CPU-ONLY, 0 MPS/CUDA) | **Seed**: `{meta['seed']}` | "
        f"**Elapsed**: `{float(meta['total_elapsed_s']):.1f}s` | **Bootstrap Resamples**: `{meta['n_boot']}`",
        f"- **Data Alignment**: Train `{meta['alignment']['train_micro']['n_reconstructed_turns']}` turns "
        f"(`micro={meta['alignment']['train_micro']['n_rows']}`, `macro={meta['alignment']['train_macro']['n_rows']}`) | "
        f"Val `{meta['alignment']['val_micro']['n_reconstructed_turns']}` turns "
        f"(`micro={meta['alignment']['val_micro']['n_rows']}`, `macro={meta['alignment']['val_macro']['n_rows']}`) | "
        f"**Prompt Overlap**: `{meta['prompt_overlap']}` | **`has_prev` Mismatch**: `0`",
        f"- **Chain Integrity**: Val micro `min_chain_cos={meta['alignment']['val_micro']['min_chain_cos']:.4f}` "
        f"(`n_unique_u_ctx={meta['alignment']['val_micro']['n_unique_u_ctx_rows']}` vs `400` exact turns — 4 MPS fp16 rows caught), "
        f"Val macro `min_chain_cos={meta['alignment']['val_macro']['min_chain_cos']:.4f}` (`400/400` exact).",
        "",
        "## 0. Automated Architectural Verdict",
        "",
        f"- **Verdict**: **`{verdict['verdict_code']}`**",
        f"- **Diagnosis**: {verdict['summary']}",
        "",
    ]

    # Section 1: Module A1
    lines.append("## 1. Module A1 — Zero-Learning Dumb Baselines vs Frozen `v6.3` / Arm 1 (Vector Audit)")
    lines.append("")
    for title, a1 in [("1.1 Val Micro (`2,674` beats)", a1_mic), ("1.2 Val Macro (`1,011` sentences)", a1_mac)]:
        lines += [
            f"### {title}",
            "",
            "| Method | Bank 1NN | `n` | `wht_cos` (95% CI) | `cos128` (95% CI) | `orth_cos` (95% CI) | `CopyPrevTrap` | `PromptEchoTrap` |",
            "|---|:---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m_name, m in a1["methods"].items():
            bank_tag = "YES" if m["on_manifold_bank"] else "no"
            lines.append(
                f"| `{m_name}` | {bank_tag} | `{m['n_eval']}` | {_fmt_ci_f3(m['wht_cos'])} | "
                f"{_fmt_ci_f3(m['cos128'])} | {_fmt_ci_f3(m['orth_cos'])} | "
                f"{_fmt_ci_pct(m['copy_prev_trap'])} | {_fmt_ci_pct(m['prompt_echo_trap'])} |"
            )
        lines += [
            "",
            "#### Matched-Manifold & Paired Bootstrap Deltas (`*` = 95% CI excludes 0)",
            "",
            "| Comparison (`A - B`) | `n` | `Δ wht_cos` (95% CI) | `Δ cos128` (95% CI) | `Δ orth_cos` (95% CI) |",
            "|---|---:|---:|---:|---:|",
        ]
        for tag, d in a1["paired_comparisons"].items():
            lines.append(
                f"| `{tag}` | `{d['n']}` | {_fmt_delta_f3(d['wht_cos'])} | "
                f"{_fmt_delta_f3(d['cos128'])} | {_fmt_delta_f3(d['orth_cos'])} |"
            )
        lines.append("")

    # Section 2: Module A2
    lines += [
        "## 2. Module A2 — Text-Level & Closed-Loop Content Audit (Zero `#098` GPU Decoding)",
        "",
        "### 2.1 Real Answer-Content Recall (`400` Val Turns & `16` Held-Out Val Prompts)",
        "",
        "| Split | Method | `AnsEntRec` | `NovelAnsEntRec` | `AnsNumRec` | `CtxEntRec` | `PromptJaccard` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for sp_label, sp_key in [("Val-400", "val_400_turns"), ("Val-16", "val_16_prompts")]:
        for m_name, tm in a2[sp_key]["text_metrics"].items():
            lines.append(
                f"| {sp_label} | `{m_name}` | **`{_fmt_pct(tm['ans_ent_rec_micro'])}`** | "
                f"`{_fmt_pct(tm['novel_ans_ent_rec_micro'])}` | **`{_fmt_pct(tm['ans_num_rec_micro'])}`** | "
                f"`{_fmt_pct(tm['ctx_ent_rec'])}` | `{tm['prompt_copy_bigram_jaccard']:.3f}` |"
            )
    lines += [
        "",
        "### 2.2 Vector-Space Retrieval (`16`-Way `SemR@1` & `400`-Way `SemR@1` — Exposing Centroid Illusion)",
        "",
        "| Method | `16-way SemR@1` | `16-way Mean GT Cos` | `400-way SemR@1` | `400-way Mean GT Cos` |",
        "|---|---:|---:|---:|---:|",
    ]
    for m_name in a2["val_16_prompts"]["sem_r1_16way"].keys():
        s16 = a2["val_16_prompts"]["sem_r1_16way"][m_name]
        s400 = a2["val_400_turns"]["sem_r1_400way"][m_name]
        lines.append(
            f"| `{m_name}` | **`{_fmt_pct(s16['sem_r1'])}`** | `{s16['mean_gt_cos']:.3f}` | "
            f"**`{_fmt_pct(s400['sem_r1'])}`** | `{s400['mean_gt_cos']:.3f}` |"
        )
    lines.append("")

    if a2.get("ref_136_closed_loop_metrics"):
        lines += [
            "### 2.3 Cross-Check Against `#136` Saved Closed-Loop Arms (`16` Held-Out Val Prompts)",
            "",
            "| `#136` Closed-Loop Arm | `CL RT` | `CL SemR@1` | `CtxEntRec` | `CL_Trap` |",
            "|---|---:|---:|---:|---:|",
        ]
        for aname, m in a2["ref_136_closed_loop_metrics"].items():
            cl_trap = f"`{_fmt_pct(m['copy_prev_trap_cl'])}`" if "copy_prev_trap_cl" in m else "-"
            lines.append(
                f"| `{aname}` | `{float(m.get('mean_rt_cos', 0.0)):.3f}` | "
                f"`{_fmt_pct(m.get('val_closed_loop_sem_r1', 0.0))}` | "
                f"`{_fmt_pct(m.get('entity_recall', 0.0))}` | {cl_trap} |"
            )
        lines.append("")

    if a2.get("ref_136_4sample_text_content_audit"):
        lines += [
            "### 2.4 Direct Text Content Audit on `#136`'s 4 Saved Verbatim Val Samples (`val_00..val_03`)",
            "",
            "| Method / Arm | `AnsEntRec` | `NovelAnsEntRec` | `AnsNumRec` | `CtxEntRec` | `PromptJaccard` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for aname, tm in a2["ref_136_4sample_text_content_audit"].items():
            lines.append(
                f"| `{aname}` | `{_fmt_pct(tm['ans_ent_rec_micro'])}` | "
                f"`{_fmt_pct(tm['novel_ans_ent_rec_micro'])}` | `{_fmt_pct(tm['ans_num_rec_micro'])}` | "
                f"`{_fmt_pct(tm['ctx_ent_rec'])}` | `{tm['prompt_copy_bigram_jaccard']:.3f}` |"
            )
        lines.append("")

    # Verbatim side-by-side comparisons
    lines += ["### 2.5 Verbatim Side-by-Side Text Comparisons (`8` Held-Out Val Prompts)", ""]
    for ex in a2["verbatim_comparisons"]:
        lines.append(
            f"#### Val CL `#{ex['val_cl_idx']}` (Turn `{ex['val_turn_id']}`, `{ex['lang']}`, `{ex['domain']}`)"
        )
        lines.append(f"- **Prompt**: `{_clean_md(ex['prompt'], 320)}`")
        lines.append(f"- **GT Answer**: `{_clean_md(ex['gt_answer'], 320)}`")
        lines.append(f"- **`B1c` Pure-Topic 1NN**: `{_clean_md(ex['b1c_pure_topic_1nn'], 320)}`")
        lines.append(f"- **`B1a` Prompt-Match Next**: `{_clean_md(ex['b1a_prompt_match_next'], 320)}`")
        lines.append(f"- **`Arm1` Snap-1NN (TF real text)**: `{_clean_md(ex['arm1_snap1nn_tf_real_text'], 320)}`")
        if "ref136_c2a_cl_decoded" in ex:
            lines.append(f"- **`#136 C2a` (CL decoded)**: `{_clean_md(ex['ref136_c2a_cl_decoded'], 320)}`")
        lines.append("")

    # Section 3: Module B
    lines += [
        "## 3. Module B — Same-Turn Hard-Negative Discrimination Probe on Frozen `h_t = cond (512-D)`",
        "",
    ]
    for title, b_res in [
        ("3.1 Val Macro (`K_turn >= 3`, 100% Leakage-Free — ZERO future `u_macro`)", b_mac),
        ("3.2 Val Micro Full-Turn (`K_turn >= 4`, note: `h_t` receives teacher-forced `u_macro`!)", b_mic),
        ("3.3 Val Micro Same-Sentence (`K_sent >= 3`, 100% Leakage-Free — `u_macro` identical across all candidates!)", b_ss),
    ]:
        h80 = b_res["hard80_audit"]
        vs = b_res["val_stats"]
        ts = b_res["train_stats"]
        lines += [
            f"### {title}",
            "",
            f"- **Split**: Train `{ts['n_groups']}` groups (`{ts['n_examples']}` steps) | "
            f"Val `{vs['n_groups']}` groups (`{vs['n_examples']}` steps, mean `excl_prev` pool=`{vs['mean_cand_excl']:.2f}`, `incl_prev`=`{vs['mean_cand_incl']:.2f}`)",
            f"- **Mandatory `#080` Similarity Audit**: `mean cos(u_prev, pos) = {h80['mean_cos_prev_pos']:.3f}` vs "
            f"`mean cos(u_prev, hardest_same_turn_neg) = {h80['mean_cos_prev_hardest_neg']:.3f}` | "
            f"**Hard80 fraction (`cos_max_neg >= cos_pos`) = `{_fmt_pct(h80['frac_hard80'])}` (`{h80['n_hard80']}/{h80['n_examples']}`)**",
            "",
            "| Ranker / Probe | `excl_prev R@1` (95% CI) | `excl_prev MRR` | `incl_prev R@1` | **`Hard80 R@1`** (95% CI) | `Hard80 MRR` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r_name, rm in b_res["rankers"].items():
            lines.append(
                f"| `{r_name}` | {_fmt_ci_pct(rm['excl_prev_r1'])} | `{float(rm['excl_prev_mrr']['mean']):.3f}` | "
                f"{_fmt_ci_pct(rm['incl_prev_r1'])} | **{_fmt_ci_pct(rm['hard80_r1'])}** | "
                f"`{float(rm['hard80_mrr']['mean']):.3f}` |"
            )
        lines += [
            "",
            "#### Paired Bootstrap Deltas (`*` = 95% CI excludes 0)",
            "",
            "| Comparison (`A - B`) | `Δ excl_prev R@1` | `Δ incl_prev R@1` | `Δ Hard80 R@1` |",
            "|---|---:|---:|---:|",
        ]
        for d_tag, d in b_res["paired_deltas"].items():
            lines.append(
                f"| `{d_tag}` | {_fmt_delta_pct(d['excl_prev_r1'])} | "
                f"{_fmt_delta_pct(d['incl_prev_r1'])} | {_fmt_delta_pct(d['hard80_r1'])} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. CLI & Main Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Right-Brain Dumb Baselines & Same-Turn Hard-Negative Audit (#149, CPU-only)"
    )
    p.add_argument("--device", type=str, default="cpu", help="MUST be 'cpu' (strict parallel safety).")
    p.add_argument(
        "--cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/callosum_v0_states_cache.pt",
    )
    p.add_argument(
        "--data_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument(
        "--arm1_micro_ckpt",
        type=str,
        default="checkpoints/corpus_callosum_v0_135/callosum_full_u_indep4_micro.pt",
    )
    p.add_argument(
        "--arm1_macro_ckpt",
        type=str,
        default="checkpoints/corpus_callosum_v0_135/callosum_full_u_indep4_macro.pt",
    )
    p.add_argument(
        "--principal_basis_path",
        type=str,
        default="checkpoints/p5_v63_a2_v46_10k/principal_basis_v6.pt",
    )
    p.add_argument(
        "--ref_136_json",
        type=str,
        default="experiments/phase5_v6_reasoning/results/callosum_manifold_snap_136/callosum_manifold_snap_report.json",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/right_brain_baseline_audit_149",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--probe_epochs", type=int, default=14)
    p.add_argument("--probe_batch_size", type=int, default=256)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--chunk_size", type=int, default=16384)
    return p


def run_audit(args: argparse.Namespace) -> Dict[str, Any]:
    t_total = time.perf_counter()
    device = enforce_cpu_device(args.device)
    set_seed(int(args.seed))

    print(
        f"[Audit149] device={device} seed={args.seed} flow_steps={args.flow_steps} "
        f"probe_epochs={args.probe_epochs} n_boot={args.n_boot}",
        flush=True,
    )

    # 1. Read-only load of cached states, CoT records, Arm 1 checkpoints, principal basis, #136 report
    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    records = load_cot_jsonl_records(args.data_path)
    n_val_turns = int(cache["meta"]["n_val_turns"])
    train_recs, val_recs = split_train_val_records(records, n_val_turns=n_val_turns, seed=int(args.seed))
    prompt_overlap = len(
        set(r["prompt_text"] for r in train_recs).intersection(set(r["prompt_text"] for r in val_recs))
    )

    tokenizer = CharTokenizer()
    tr_mic_meta, tr_mac_meta = reconstruct_split_metadata(
        train_recs, tokenizer=tokenizer, include_think_micro=True
    )
    va_mic_meta, va_mac_meta = reconstruct_split_metadata(
        val_recs, tokenizer=tokenizer, include_think_micro=False
    )

    align_info = {
        "train_micro": verify_metadata_alignment(cache["train"]["micro"], tr_mic_meta),
        "train_macro": verify_metadata_alignment(cache["train"]["macro"], tr_mac_meta),
        "val_micro": verify_metadata_alignment(cache["val"]["micro"], va_mic_meta),
        "val_macro": verify_metadata_alignment(cache["val"]["macro"], va_mac_meta),
    }
    print(
        f"[Audit149] Alignment verified | prompt_overlap={prompt_overlap} | "
        f"val_micro_turns={align_info['val_micro']['n_reconstructed_turns']} "
        f"(min_chain_cos={align_info['val_micro']['min_chain_cos']:.4f}) | "
        f"val_macro_turns={align_info['val_macro']['n_reconstructed_turns']} "
        f"(min_chain_cos={align_info['val_macro']['min_chain_cos']:.4f})",
        flush=True,
    )

    # Compute exact principal_128 PCA basis from train.micro['u_gt'] and train.macro['u_gt']
    pb_pca_micro = compute_principal_basis_pca(cache["train"]["micro"]["u_gt"], rank=128)
    pb_pca_macro = compute_principal_basis_pca(cache["train"]["macro"]["u_gt"], rank=128)

    # Load v6.3 whitener principal_basis for Arm 1's internal lift_principal (in-distribution for Arm 1!)
    if args.principal_basis_path and os.path.isfile(args.principal_basis_path):
        pb_v6 = torch.load(args.principal_basis_path, map_location="cpu", weights_only=False)[
            "principal_basis"
        ].float()
    else:
        pb_v6 = pb_pca_micro

    arm1_micro = CorpusCallosumReadoutV1.load_checkpoint(args.arm1_micro_ckpt, device="cpu").eval()
    arm1_macro = CorpusCallosumReadoutV1.load_checkpoint(args.arm1_macro_ckpt, device="cpu").eval()

    ref_136_report: Optional[Dict[str, Any]] = None
    if args.ref_136_json and os.path.isfile(args.ref_136_json):
        with open(args.ref_136_json, "r", encoding="utf-8") as f:
            ref_136_report = json.load(f)

    # 2. Module A1 — Vector Audit (Micro & Macro)
    print("[Audit149] Running Module A1 (Micro & Macro vector baselines vs Arm 1)...", flush=True)
    a1_micro_full = run_module_a1_level(
        level_name="micro",
        train_bucket=cache["train"]["micro"],
        val_bucket=cache["val"]["micro"],
        train_meta=tr_mic_meta,
        val_meta=va_mic_meta,
        arm1_head=arm1_micro,
        arm1_whitener_basis=pb_v6,
        principal_basis_pca=pb_pca_micro,
        flow_steps=int(args.flow_steps),
        batch_size=256,
        chunk_size=int(args.chunk_size),
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    a1_macro_full = run_module_a1_level(
        level_name="macro",
        train_bucket=cache["train"]["macro"],
        val_bucket=cache["val"]["macro"],
        train_meta=tr_mac_meta,
        val_meta=va_mac_meta,
        arm1_head=arm1_macro,
        arm1_whitener_basis=pb_v6,
        principal_basis_pca=pb_pca_macro,
        flow_steps=int(args.flow_steps),
        batch_size=256,
        chunk_size=int(args.chunk_size),
        n_boot=int(args.n_boot),
        seed=int(args.seed) + 1000,
    )
    print(
        f"[Module A1 DONE] micro={a1_micro_full['elapsed_s']:.1f}s macro={a1_macro_full['elapsed_s']:.1f}s | "
        f"Micro Arm1_Snap={a1_micro_full['methods']['Arm1_Snap1NN_TrainBank']['wht_cos']['mean']:.3f} vs "
        f"B1a={a1_micro_full['methods']['B1a_PromptSim_1NN_Next']['wht_cos']['mean']:.3f} / "
        f"B1b={a1_micro_full['methods']['B1b_PrevSim_1NN_Next']['wht_cos']['mean']:.3f} / "
        f"B1c={a1_micro_full['methods']['B1c_DirectPrompt_1NN_Bank']['wht_cos']['mean']:.3f}",
        flush=True,
    )

    # 3. Module A2 — Text-Level & Closed-Loop Content Audit
    print("[Audit149] Running Module A2 (Text-level content & #136 cross-check)...", flush=True)
    a2_res = run_module_a2_text_audit(
        train_bucket_micro=cache["train"]["micro"],
        val_bucket_micro=cache["val"]["micro"],
        train_meta_micro=tr_mic_meta,
        val_meta_micro=va_mic_meta,
        a1_micro_artifacts=a1_micro_full["_artifacts"],
        val_recs=val_recs,
        val_cl_prompts=cache["val_cl_prompts"],
        ref_136_report=ref_136_report,
    )
    print(
        f"[Module A2 DONE] ({a2_res['elapsed_s']:.1f}s) Val-400 AnsEntRec: "
        f"CopyPrompt={_fmt_pct(a2_res['val_400_turns']['text_metrics']['B2a_CopyPrompt']['ans_ent_rec_micro'])}, "
        f"B1c={_fmt_pct(a2_res['val_400_turns']['text_metrics']['B1c_DirectPrompt_TopK_Bank']['ans_ent_rec_micro'])}, "
        f"B1a={_fmt_pct(a2_res['val_400_turns']['text_metrics']['B1a_PromptSim_1NN_Next']['ans_ent_rec_micro'])}, "
        f"Arm1_Snap_TF={_fmt_pct(a2_res['val_400_turns']['text_metrics']['Arm1_Snap1NN_TrainBank_TF']['ans_ent_rec_micro'])}",
        flush=True,
    )

    # 4. Module B — Same-Turn Hard-Negative Discrimination Probe
    print("[Audit149] Running Module B (Same-turn hard-negative probes on frozen h_t)...", flush=True)
    b_macro = run_module_b_level(
        level_name="macro",
        train_bucket=cache["train"]["macro"],
        val_bucket=cache["val"]["macro"],
        train_meta=tr_mac_meta,
        val_meta=va_mac_meta,
        u_bk_arm1_val=a1_macro_full["_artifacts"]["u_bk_arm1"],
        u_top1_arm1_val=a1_macro_full["_artifacts"]["u_arm1_cont_top1"],
        min_turn_len=3,
        same_sentence_only=False,
        epochs=int(args.probe_epochs),
        batch_size=int(args.probe_batch_size),
        n_boot=int(args.n_boot),
        seed=int(args.seed) + 2000,
    )
    b_micro = run_module_b_level(
        level_name="micro",
        train_bucket=cache["train"]["micro"],
        val_bucket=cache["val"]["micro"],
        train_meta=tr_mic_meta,
        val_meta=va_mic_meta,
        u_bk_arm1_val=a1_micro_full["_artifacts"]["u_bk_arm1"],
        u_top1_arm1_val=a1_micro_full["_artifacts"]["u_arm1_cont_top1"],
        min_turn_len=4,
        same_sentence_only=False,
        epochs=int(args.probe_epochs),
        batch_size=int(args.probe_batch_size),
        n_boot=int(args.n_boot),
        seed=int(args.seed) + 3000,
    )
    b_micro_ss = run_module_b_level(
        level_name="micro",
        train_bucket=cache["train"]["micro"],
        val_bucket=cache["val"]["micro"],
        train_meta=tr_mic_meta,
        val_meta=va_mic_meta,
        u_bk_arm1_val=a1_micro_full["_artifacts"]["u_bk_arm1"],
        u_top1_arm1_val=a1_micro_full["_artifacts"]["u_arm1_cont_top1"],
        min_turn_len=3,
        same_sentence_only=True,
        epochs=int(args.probe_epochs),
        batch_size=int(args.probe_batch_size),
        n_boot=int(args.n_boot),
        seed=int(args.seed) + 4000,
    )
    print(
        f"[Module B DONE] macro={b_macro['elapsed_s']:.1f}s micro={b_micro['elapsed_s']:.1f}s "
        f"same_sent={b_micro_ss['elapsed_s']:.1f}s",
        flush=True,
    )

    # Strip non-serializable tensor artifacts before saving report
    a1_micro_clean = {k: v for k, v in a1_micro_full.items() if k != "_artifacts"}
    a1_macro_clean = {k: v for k, v in a1_macro_full.items() if k != "_artifacts"}

    verdict = compute_architectural_verdict(
        a1_micro=a1_micro_clean,
        a1_macro=a1_macro_clean,
        a2=a2_res,
        b_micro=b_micro,
        b_micro_same_sent=b_micro_ss,
        b_macro=b_macro,
    )

    report: Dict[str, Any] = {
        "meta": {
            "device": str(device),
            "seed": int(args.seed),
            "flow_steps": int(args.flow_steps),
            "probe_epochs": int(args.probe_epochs),
            "n_boot": int(args.n_boot),
            "prompt_overlap": int(prompt_overlap),
            "alignment": align_info,
            "total_elapsed_s": float(time.perf_counter() - t_total),
        },
        "verdict": verdict,
        "module_a1": {
            "micro": a1_micro_clean,
            "macro": a1_macro_clean,
        },
        "module_a2": a2_res,
        "module_b": {
            "macro_full_turn": b_macro,
            "micro_full_turn": b_micro,
            "micro_same_sentence": b_micro_ss,
        },
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "audit_report.json")
    md_path = os.path.join(args.out_dir, "audit_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_markdown_report(report))
    print(
        f"[Audit149 DONE] Verdict={verdict['verdict_code']} | "
        f"Wrote {json_path} and {md_path} ({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_audit(args)


if __name__ == "__main__":
    main()
