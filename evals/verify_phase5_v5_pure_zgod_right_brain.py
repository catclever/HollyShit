#!/usr/bin/env python3
"""Phase 5 v5 Pure-z_god Bicameral Right-Brain 4-Experiment Empirical Verification Suite.

Executes four controlled experiments on real 50k Omni data (`corpus_planb_50k.jsonl`) using
frozen Phase 1 v3 (`HolographicCharEncoderV3CUDA`) and frozen Phase 4 v4.3 (`SimplexFlowBrocaV43`):

  - Experiment 1: Pure-z_god Multi-Beat Predictability & Anti-Stagnation (5 Arms)
  - Experiment 2: Dual-Rate Mamba + Macro-Coverage Fuel Gauge & Left-Brain Sync (3 Arms + Broca Sync)
  - Experiment 3: Spherical & Principal-128 Generative Heads A/B (4 Arms, Identical Trunk & Budget)
  - Experiment 4: Full Bicameral 8-Beat Closed-Loop Rollout with Real `SimplexFlowBrocaV43`
                  (4 Conditions + `#040` Permutation Invariance Audit + 12 Readable Examples)

Outputs:
  - `<out_dir>/phase5_v5_exploration_report.json`
  - `<out_dir>/phase5_v5_exploration_report.md`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evals.verify_phase4_v3_cplus_50k import (
    _cosine_lr,
    encode_ctx_batch,
    encode_raw_char_ids,
    pack_id_sequences,
)
from evals.verify_phase4_v3_holographic_50k import (
    char_bigram_f1,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    resolve_device,
    set_seed,
)
from evals.verify_phase4_v4_anchor_50k import (
    compute_context_entity_recall,
    encode_real_active_ctx,
    extract_shared_context_entities,
    pack_real_active_ctx_ids,
    score_generated_texts_v4,
)
from model.phase4_v43_utf8_utils import (
    sample_simplex_best_of_k_p1,
    split_into_micro_chunks_by_tokens,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    AntiStagnationInfoNCELossV5,
    ClauseMambaStreamV5,
    DualRateMambaPlannerV5,
    FrozenKnowledgePool,
    MPSafeLayerNorm,
    ModeQuerySubspaceGeodesicHeadV5,
    NaiveLinearCFMHeadV5,
    Phase5V5RightBrain,
    PrincipalSubspaceResidualFlowHeadV5,
    PureZGodWhitenerV5,
    SphericalGeodesicFlowHeadV5,
    load_frozen_simplex_broca_v43,
    spherical_tangent_advance,
)
from training.core.char_tokenizer import CharTokenizer

_SENT_DELIMS = set("。！？!?\n；;")
_CLOSING_PUNCT = set("”\"’')）】]』》")


# ---------------------------------------------------------------------------
# 1. Stratified Multi-Sentence / Multi-Beat Pure-z_god Cache Builder
# ---------------------------------------------------------------------------


def split_into_macro_sentences(text: str, max_sentences: int = 3) -> List[str]:
    """Split text on primary sentence delimiters while keeping closing quotes attached."""
    s = (text or "").strip()
    if not s:
        return [" "]
    raw_sents: List[str] = []
    start = 0
    i = 0
    n = len(s)
    while i < n:
        if s[i] in _SENT_DELIMS:
            end = i + 1
            while end < n and s[end] in _CLOSING_PUNCT:
                end += 1
            seg = s[start:end].strip()
            if seg:
                raw_sents.append(seg)
            start = end
            i = end
        else:
            i += 1
    if start < n:
        tail = s[start:].strip()
        if tail:
            raw_sents.append(tail)
    if not raw_sents:
        return [s]

    # Merge tiny (<4 char) fragments into neighboring sentences
    merged: List[str] = []
    for seg in raw_sents:
        if merged and len(seg) < 4:
            merged[-1] = merged[-1] + seg
        else:
            merged.append(seg)

    while len(merged) > max_sentences:
        tail_seg = merged.pop()
        merged[-1] = merged[-1] + " " + tail_seg
    return merged


def _stratified_sample_records(
    records: List[dict],
    n_target: int,
    seed: int,
) -> List[dict]:
    rng = random.Random(seed)
    by_dom: Dict[str, List[dict]] = {"qa": [], "dialogue": [], "code": [], "other": []}
    for r in records:
        dom = str(r.get("domain", "other")).lower()
        if dom in by_dom:
            by_dom[dom].append(r)
        else:
            by_dom["other"].append(r)
    for k in by_dom:
        rng.shuffle(by_dom[k])

    # Target ~40% qa, ~40% dialogue, ~20% code
    quotas = {
        "qa": int(round(n_target * 0.40)),
        "dialogue": int(round(n_target * 0.40)),
        "code": n_target - 2 * int(round(n_target * 0.40)),
    }
    picked: List[dict] = []
    leftovers: List[dict] = []
    for dom in ("qa", "dialogue", "code"):
        q = quotas[dom]
        picked.extend(by_dom[dom][:q])
        leftovers.extend(by_dom[dom][q:])
    leftovers.extend(by_dom["other"])
    if len(picked) < n_target:
        picked.extend(leftovers[: n_target - len(picked)])
    rng.shuffle(picked)
    return picked[:n_target]


def _build_hierarchical_chain_specs(
    raw_records: List[dict],
    tokenizer: Any,
    n_chains: int,
    seed: int,
    max_sentences: int = 3,
    max_beats_per_sent: int = 6,
    max_total_beats: int = 8,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
    multi_turn_prob: float = 0.56,
) -> List[Dict[str, Any]]:
    """Construct multi-sentence (`S=1..3`) and multi-beat (`1..8` beats) discourse chains strictly intra-split."""
    rng = random.Random(seed)
    by_dom: Dict[str, List[dict]] = {"qa": [], "dialogue": [], "code": []}
    for r in raw_records:
        dom = str(r.get("domain", "qa")).lower()
        by_dom[dom if dom in by_dom else "qa"].append(r)
    for dom in by_dom:
        rng.shuffle(by_dom[dom])

    dom_Cycle = ["qa", "dialogue", "code", "qa", "dialogue"]
    dom_ptrs = {d: 0 for d in by_dom}
    chains: List[Dict[str, Any]] = []

    def _pop_dom(d: str) -> Optional[dict]:
        lst = by_dom[d]
        if not lst:
            return None
        idx = dom_ptrs[d] % len(lst)
        dom_ptrs[d] += 1
        return lst[idx]

    attempt = 0
    while len(chains) < n_chains and attempt < n_chains * 4:
        d = dom_Cycle[attempt % len(dom_Cycle)]
        attempt += 1
        r1 = _pop_dom(d)
        if r1 is None:
            continue

        sents1 = split_into_macro_sentences(str(r1.get("target_text", "")), max_sentences=max_sentences)
        ctx_parts = [str(r1.get("ctx_text", "")).strip()]
        sent_list = list(sents1)

        # Deterministically enrich ~56% of single-sentence items with a coherent same-domain follow-up sentence
        if len(sent_list) == 1 and rng.random() < multi_turn_prob:
            n_extra = 1 if rng.random() < 0.72 else 2
            for _ in range(n_extra):
                if len(sent_list) >= max_sentences:
                    break
                r_ext = _pop_dom(d)
                if r_ext is None or r_ext.get("doc_id") == r1.get("doc_id"):
                    continue
                ext_sents = split_into_macro_sentences(str(r_ext.get("target_text", "")), max_sentences=2)
                if not ext_sents:
                    continue
                cand_sent = ext_sents[0]
                cand_beats = split_into_micro_chunks_by_tokens(
                    cand_sent, tokenizer, target_chunk_tokens, max_chunk_tokens
                )
                cur_beats = sum(
                    len(
                        split_into_micro_chunks_by_tokens(
                            s_prev, tokenizer, target_chunk_tokens, max_chunk_tokens
                        )
                    )
                    for s_prev in sent_list
                )
                if 1 <= len(cand_beats) <= max_beats_per_sent and (cur_beats + len(cand_beats)) <= max_total_beats:
                    sent_list.append(cand_sent)
                    ext_ctx = str(r_ext.get("ctx_text", "")).strip()
                    if ext_ctx:
                        ctx_parts.append(ext_ctx)

        final_sents: List[str] = []
        final_beats: List[List[str]] = []
        running_beats = 0
        for s_txt in sent_list[:max_sentences]:
            b_cks = split_into_micro_chunks_by_tokens(
                s_txt, tokenizer, target_chunk_tokens, max_chunk_tokens
            )
            if not b_cks:
                continue
            b_cks = b_cks[:max_beats_per_sent]
            if running_beats + len(b_cks) > max_total_beats:
                rem = max_total_beats - running_beats
                if rem <= 0:
                    break
                b_cks = b_cks[:rem]
            final_sents.append("".join(b_cks))
            final_beats.append(b_cks)
            running_beats += len(b_cks)
            if running_beats >= max_total_beats:
                break

        if not final_sents or running_beats < 1:
            continue

        chains.append(
            {
                "chain_id": f"{d}_{len(chains)}_{r1.get('doc_id', 'x')}",
                "domain": d,
                "ctx_text": "\n".join([c for c in ctx_parts if c]) or " ",
                "target_text": " ".join(final_sents),
                "sentences": final_sents,
                "beats_per_sent": final_beats,
                "n_sents": len(final_sents),
                "n_beats": running_beats,
                "is_single_record": len(ctx_parts) == 1,
            }
        )

    return chains


@torch.no_grad()
def _batch_encode_zgod(
    texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    max_len: int,
    batch_size: int,
    device: torch.device,
    from_tail: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a list of texts once into `(ids: [N, L], lens: [N], z_god: [N, D])` on CPU."""
    pad_id = int(tokenizer.pad_token_id)
    seqs = [encode_raw_char_ids(t, tokenizer, max_len=max_len, from_tail=from_tail) for t in texts]
    ids, lens = pack_id_sequences(seqs, max_len=max_len, pad_id=pad_id)
    n = len(texts)
    z_out = torch.zeros((n, encoder.z_dim), dtype=torch.float32)
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        b_ids = ids[st:ed].to(device)
        b_mask = (b_ids != pad_id).float()
        out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=False)
        z_out[st:ed] = out["z_god"].float().cpu()
    return ids, lens, z_out


@torch.no_grad()
def _encode_chain_dataset(
    chains: List[Dict[str, Any]],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 128,
    max_sentences: int = 3,
    max_beats_per_sent: int = 6,
    max_chunk_tokens: int = 12,
    max_ctx_tokens: int = 96,
    max_kb_spans: int = 8,
    max_kb_span_tokens: int = 16,
) -> Dict[str, Any]:
    """Batch-encode `ctx`, `sentences`, `micro-beats`, and `KB spans` ONCE with frozen P1 v3."""
    n = len(chains)
    d_z = int(encoder.z_dim)
    pad_id = int(tokenizer.pad_token_id)

    ctx_texts = [c["ctx_text"] for c in chains]
    _, _, ctx_z_raw = _batch_encode_zgod(
        ctx_texts, encoder, tokenizer, max_len=max_ctx_tokens, batch_size=batch_size, device=device, from_tail=True
    )

    flat_sents: List[str] = []
    sent_coords: List[Tuple[int, int]] = []
    flat_beats: List[str] = []
    beat_coords: List[Tuple[int, int, int]] = []
    flat_kb_spans: List[str] = []
    kb_coords: List[Tuple[int, int]] = []

    for i, ch in enumerate(chains):
        for s_idx, s_txt in enumerate(ch["sentences"][:max_sentences]):
            flat_sents.append(s_txt)
            sent_coords.append((i, s_idx))
            for k_idx, b_txt in enumerate(ch["beats_per_sent"][s_idx][:max_beats_per_sent]):
                flat_beats.append(b_txt)
                beat_coords.append((i, s_idx, k_idx))

        kb_cks = split_into_micro_chunks_by_tokens(
            ch["ctx_text"],
            tokenizer,
            target_chunk_tokens=12,
            max_chunk_tokens=max_kb_span_tokens,
        )[:max_kb_spans]
        for sp_i, sp_txt in enumerate(kb_cks):
            flat_kb_spans.append(sp_txt)
            kb_coords.append((i, sp_i))

    _, _, flat_sent_z = _batch_encode_zgod(
        flat_sents, encoder, tokenizer, max_len=72, batch_size=batch_size, device=device
    )
    flat_beat_ids, flat_beat_lens, flat_beat_z = _batch_encode_zgod(
        flat_beats, encoder, tokenizer, max_len=max_chunk_tokens, batch_size=batch_size, device=device
    )
    if flat_kb_spans:
        flat_kb_ids, flat_kb_lens, flat_kb_z = _batch_encode_zgod(
            flat_kb_spans,
            encoder,
            tokenizer,
            max_len=max_kb_span_tokens,
            batch_size=batch_size,
            device=device,
        )
    else:
        flat_kb_ids = torch.full((0, max_kb_span_tokens), pad_id, dtype=torch.long)
        flat_kb_lens = torch.zeros(0, dtype=torch.long)
        flat_kb_z = torch.zeros((0, d_z), dtype=torch.float32)

    sent_macro_z_raw = torch.zeros((n, max_sentences, d_z), dtype=torch.float32)
    sent_valid = torch.zeros((n, max_sentences), dtype=torch.bool)
    for idx, (i, s_idx) in enumerate(sent_coords):
        sent_macro_z_raw[i, s_idx] = flat_sent_z[idx]
        sent_valid[i, s_idx] = True

    beat_z_raw = torch.zeros((n, max_sentences, max_beats_per_sent, d_z), dtype=torch.float32)
    beat_valid = torch.zeros((n, max_sentences, max_beats_per_sent), dtype=torch.bool)
    beat_ids = torch.full(
        (n, max_sentences, max_beats_per_sent, max_chunk_tokens), pad_id, dtype=torch.long
    )
    beat_tok_mask = torch.zeros(
        (n, max_sentences, max_beats_per_sent, max_chunk_tokens), dtype=torch.bool
    )
    for idx, (i, s_idx, k_idx) in enumerate(beat_coords):
        beat_z_raw[i, s_idx, k_idx] = flat_beat_z[idx]
        beat_valid[i, s_idx, k_idx] = True
        ln = int(flat_beat_lens[idx].item())
        beat_ids[i, s_idx, k_idx] = flat_beat_ids[idx]
        beat_tok_mask[i, s_idx, k_idx, :ln] = True

    kb_span_z_raw = torch.zeros((n, max_kb_spans, d_z), dtype=torch.float32)
    kb_span_valid = torch.zeros((n, max_kb_spans), dtype=torch.bool)
    kb_span_ids = torch.full((n, max_kb_spans, max_kb_span_tokens), pad_id, dtype=torch.long)
    kb_span_tok_mask = torch.zeros((n, max_kb_spans, max_kb_span_tokens), dtype=torch.bool)
    for idx, (i, sp_i) in enumerate(kb_coords):
        kb_span_z_raw[i, sp_i] = flat_kb_z[idx]
        kb_span_valid[i, sp_i] = True
        ln = int(flat_kb_lens[idx].item())
        kb_span_ids[i, sp_i] = flat_kb_ids[idx]
        kb_span_tok_mask[i, sp_i, :ln] = True

    return {
        "chains": chains,
        "ctx_z_raw": ctx_z_raw,
        "sent_macro_z_raw": sent_macro_z_raw,
        "sent_valid": sent_valid,
        "beat_z_raw": beat_z_raw,
        "beat_valid": beat_valid,
        "beat_ids": beat_ids,
        "beat_tok_mask": beat_tok_mask,
        "flat_beat_z_raw": flat_beat_z,
        "flat_sent_z_raw": flat_sent_z,
        "kb_span_z_raw": kb_span_z_raw,
        "kb_span_valid": kb_span_valid,
        "kb_span_ids": kb_span_ids,
        "kb_span_tok_mask": kb_span_tok_mask,
    }


def _select_32_val_closed_loop_prompts(
    val_raw_records: List[dict],
    tokenizer: Any,
    n_prompts: int = 32,
) -> List[Dict[str, Any]]:
    """Select 32 unseen Val prompts stratified across QA (12), Dialogue (12), Code (8), preferring rich multi-beat targets."""
    quotas = {
        "qa": max(1, int(round(n_prompts * 0.375))),
        "dialogue": max(1, int(round(n_prompts * 0.375))),
    }
    quotas["code"] = max(1, n_prompts - quotas["qa"] - quotas["dialogue"])

    scored_by_dom: Dict[str, List[Tuple[int, int, int, dict]]] = {"qa": [], "dialogue": [], "code": []}
    for idx, r in enumerate(val_raw_records):
        dom = str(r.get("domain", "qa")).lower()
        if dom not in scored_by_dom:
            continue
        ctx = str(r.get("ctx_text", "")).strip()
        tgt = str(r.get("target_text", "")).strip()
        if len(ctx) < 6 or len(tgt) < 8:
            continue
        cks = split_into_micro_chunks_by_tokens(tgt, tokenizer, 10, 12)
        ents = extract_shared_context_entities(ctx, tgt)
        # Prefer prompts with >=2 shared entities and >=2 target beats
        scored_by_dom[dom].append((min(len(ents), 4), min(len(cks), 5), -idx, r))

    selected: List[Dict[str, Any]] = []
    for dom in ("qa", "dialogue", "code"):
        cands = sorted(scored_by_dom[dom], key=lambda x: (x[0], x[1], x[2]), reverse=True)
        for _, n_b, _, rec in cands[: quotas[dom]]:
            selected.append(
                {
                    "doc_id": str(rec.get("doc_id", "")),
                    "domain": dom,
                    "ctx_text": str(rec.get("ctx_text", "")).strip(),
                    "target_text": str(rec.get("target_text", "")).strip(),
                    "ref_beats": int(n_b),
                }
            )
    return selected[:n_prompts]


def build_hierarchical_pure_zgod_cache(
    args: argparse.Namespace,
    p1_bundle: Dict[str, Any],
    p4_bundle: Dict[str, Any],
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Load stratified train/val splits, encode once with P1 v3, and fit `PureZGodWhitenerV5`."""
    t0 = time.perf_counter()
    splits, corpus_src = load_corpus_splits(
        corpus_path=args.corpus_path,
        max_train_samples=0,
        max_val_samples=0,
        seed=args.seed,
    )
    train_raw = _stratified_sample_records(splits["train"], max(args.train_docs * 2, 1000), args.seed)
    val_raw = _stratified_sample_records(splits["val"], len(splits["val"]), args.seed + 17)

    train_chains = _build_hierarchical_chain_specs(
        train_raw, tokenizer, n_chains=args.train_docs, seed=args.seed
    )
    val_chains = _build_hierarchical_chain_specs(
        val_raw, tokenizer, n_chains=args.val_docs, seed=args.seed + 101
    )

    encoder = p1_bundle["encoder"]
    train_enc = _encode_chain_dataset(train_chains, encoder, tokenizer, device=device)
    val_enc = _encode_chain_dataset(val_chains, encoder, tokenizer, device=device)

    whitener = PureZGodWhitenerV5(d_z=encoder.z_dim, principal_rank=128).to(device)
    all_train_z = torch.cat(
        [train_enc["ctx_z_raw"], train_enc["flat_sent_z_raw"], train_enc["flat_beat_z_raw"]], dim=0
    )
    p4_stats = p4_bundle["stats"]
    fit_stats = whitener.fit(
        all_train_z,
        g_mean_override=p4_stats["g_mean"],
        g_std_override=p4_stats["g_std"],
    )

    # Pre-build lightweight training FrozenKnowledgePool (stores span_z_wht + span_ids for fast alignment loss)
    for split_enc in (train_enc, val_enc):
        bsz, s_kb, _ = split_enc["kb_span_z_raw"].shape
        kb_z_wht = whitener.whiten(split_enc["kb_span_z_raw"].to(device)).cpu()
        dummy_toks = torch.zeros((bsz, s_kb, 1, 1), dtype=torch.float32)
        split_enc["kb_pool_lite"] = FrozenKnowledgePool.from_preencoded(
            span_z_wht=kb_z_wht,
            span_valid=split_enc["kb_span_valid"],
            span_tokens=dummy_toks,
            span_ids=split_enc["kb_span_ids"],
            span_tok_mask=split_enc["kb_span_tok_mask"],
        )

    val_prompts_32 = _select_32_val_closed_loop_prompts(
        splits["val"], tokenizer, n_prompts=args.exp4_prompts
    )
    multi_sent_frac_train = sum(1 for c in train_chains if c["n_sents"] >= 2) / float(
        max(len(train_chains), 1)
    )
    multi_beat_frac_train = sum(1 for c in train_chains if c["n_beats"] >= 3) / float(
        max(len(train_chains), 1)
    )
    mean_sents_train = sum(c["n_sents"] for c in train_chains) / float(max(len(train_chains), 1))
    mean_beats_train = sum(c["n_beats"] for c in train_chains) / float(max(len(train_chains), 1))

    elapsed = time.perf_counter() - t0
    print(
        f"[Cache] Built {len(train_chains)} train + {len(val_chains)} val chains in {elapsed:.1f}s | "
        f"S>=2: {multi_sent_frac_train*100:.1f}% (mean S={mean_sents_train:.2f}), "
        f"Beats>=3: {multi_beat_frac_train*100:.1f}% (mean B={mean_beats_train:.2f}) | "
        f"PR={fit_stats['participation_ratio']:.2f}, V128_EVR={fit_stats['explained_var_ratio']*100:.1f}%",
        flush=True,
    )
    return {
        "corpus_source": corpus_src,
        "train": train_enc,
        "val": val_enc,
        "val_raw_records": splits["val"],
        "val_prompts_32": val_prompts_32,
        "whitener": whitener,
        "manifold_stats": {
            **fit_stats,
            "train_chains": len(train_chains),
            "val_chains": len(val_chains),
            "train_total_beats": int(train_enc["flat_beat_z_raw"].size(0)),
            "val_total_beats": int(val_enc["flat_beat_z_raw"].size(0)),
            "multi_sent_frac_train": float(multi_sent_frac_train),
            "multi_beat_3plus_frac_train": float(multi_beat_frac_train),
            "mean_sents_train": float(mean_sents_train),
            "mean_beats_train": float(mean_beats_train),
            "cache_build_seconds": float(elapsed),
        },
    }


def _slice_lite_pool(pool: FrozenKnowledgePool, idx: torch.Tensor, device: torch.device) -> FrozenKnowledgePool:
    idx_list = idx.tolist()
    return FrozenKnowledgePool(
        span_z_wht=pool.span_z_wht[idx].to(device),
        span_valid=pool.span_valid[idx].to(device),
        span_tokens=pool.span_tokens[idx],
        span_ids=pool.span_ids[idx].to(device),
        span_tok_mask=pool.span_tok_mask[idx].to(device),
        span_content_hashes=tuple(pool.span_content_hashes[i] for i in idx_list),
        source_tag=pool.source_tag,
    )


# ---------------------------------------------------------------------------
# 2. Experiment 1: Multi-Beat Predictability & Anti-Stagnation (5 Arms)
# ---------------------------------------------------------------------------


def _extract_chain_beat_sequences(
    split_enc: Dict[str, Any],
    whitener: PureZGodWhitenerV5,
    max_total_beats: int = 8,
) -> Dict[str, Any]:
    """Flatten each chain into sequential turn beats `(u_ctx, u_beats[T], u_sent_of_beat[T], beat_in_sent[T])`."""
    n = len(split_enc["chains"])
    d_z = int(whitener.d_z)
    u_ctx = whitener.whiten_unit(split_enc["ctx_z_raw"].to(whitener.g_mean.device)).cpu()
    u_sent_all = whitener.whiten_unit(
        split_enc["sent_macro_z_raw"].reshape(-1, d_z).to(whitener.g_mean.device)
    ).cpu().view(n, -1, d_z)
    u_beat_all = whitener.whiten_unit(
        split_enc["beat_z_raw"].reshape(-1, d_z).to(whitener.g_mean.device)
    ).cpu().view(n, split_enc["beat_z_raw"].size(1), split_enc["beat_z_raw"].size(2), d_z)
    z_beat_raw_all = split_enc["beat_z_raw"]

    u_seq = torch.zeros((n, max_total_beats, d_z), dtype=torch.float32)
    z_raw_seq = torch.zeros((n, max_total_beats, d_z), dtype=torch.float32)
    u_macro_of_t = torch.zeros((n, max_total_beats, d_z), dtype=torch.float32)
    sent_idx_of_t = torch.zeros((n, max_total_beats), dtype=torch.long)
    beat_in_sent_of_t = torch.zeros((n, max_total_beats), dtype=torch.long)
    seq_lens = torch.zeros(n, dtype=torch.long)

    s_max, m_max = split_enc["beat_valid"].size(1), split_enc["beat_valid"].size(2)
    for i in range(n):
        t = 0
        for s in range(s_max):
            if not bool(split_enc["sent_valid"][i, s].item()):
                continue
            for k in range(m_max):
                if not bool(split_enc["beat_valid"][i, s, k].item()):
                    continue
                if t >= max_total_beats:
                    break
                u_seq[i, t] = u_beat_all[i, s, k]
                z_raw_seq[i, t] = z_beat_raw_all[i, s, k]
                u_macro_of_t[i, t] = u_sent_all[i, s]
                sent_idx_of_t[i, t] = s
                beat_in_sent_of_t[i, t] = k
                t += 1
            if t >= max_total_beats:
                break
        seq_lens[i] = t

    return {
        "u_ctx": u_ctx,
        "u_sent_all": u_sent_all,
        "sent_valid": split_enc["sent_valid"],
        "u_seq": u_seq,
        "z_raw_seq": z_raw_seq,
        "u_macro_of_t": u_macro_of_t,
        "sent_idx_of_t": sent_idx_of_t,
        "beat_in_sent_of_t": beat_in_sent_of_t,
        "seq_lens": seq_lens,
    }


class _Exp1PredictorArm(nn.Module):
    """Controlled deterministic next-beat predictor for Experiment 1 (`flat` vs `hier` vs `anti_stag` vs `tangent`)."""

    def __init__(
        self,
        d_z: int = 1024,
        d_mamba: int = 384,
        use_hierarchy: bool = True,
        use_tangent_delta: bool = False,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_mamba = int(d_mamba)
        self.use_hierarchy = bool(use_hierarchy)
        self.use_tangent_delta = bool(use_tangent_delta)

        self.ctx_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_z),
            nn.Linear(self.d_z, self.d_mamba),
            nn.SiLU(),
        )
        if self.use_hierarchy:
            self.macro_in = nn.Linear(self.d_z + self.d_mamba + 1, self.d_mamba)
            self.macro_mamba = ClauseMambaStreamV5(hidden_dim=self.d_mamba, num_layers=2)
            self.macro_head = nn.Sequential(
                MPSafeLayerNorm(self.d_mamba),
                nn.Linear(self.d_mamba, self.d_z),
            )
            self.beat_emb = nn.Embedding(16, 32)
            micro_in_dim = 2 * self.d_z + 2 * self.d_mamba + 32
        else:
            micro_in_dim = self.d_z + self.d_mamba

        self.micro_in = nn.Sequential(
            MPSafeLayerNorm(micro_in_dim),
            nn.Linear(micro_in_dim, self.d_mamba),
            nn.SiLU(),
        )
        self.micro_mamba = ClauseMambaStreamV5(hidden_dim=self.d_mamba, num_layers=2)
        self.dir_head = nn.Sequential(
            MPSafeLayerNorm(self.d_mamba + self.d_z),
            nn.Linear(self.d_mamba + self.d_z, self.d_mamba),
            nn.SiLU(),
            nn.Linear(self.d_mamba, self.d_z),
        )
        if self.use_tangent_delta:
            self.angle_head = nn.Sequential(
                MPSafeLayerNorm(self.d_mamba + self.d_z),
                nn.Linear(self.d_mamba + self.d_z, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )

    def predict_chain_transitions(
        self,
        u_ctx: torch.Tensor,
        u_sent_all: torch.Tensor,
        sent_valid: torch.Tensor,
        u_seq: torch.Tensor,
        sent_idx_of_t: torch.Tensor,
        beat_in_sent_of_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Causally predict `u_hat[:, t]` for `t = 1..T-1` from strictly preceding beats `0..t-1` (zero oracle leak!)."""
        bsz, t_max, _ = u_seq.shape
        device = u_seq.device
        h_ctx = self.ctx_proj(u_ctx)

        if self.use_hierarchy:
            s_max = u_sent_all.size(1)
            m_states = self.macro_mamba.init_state(bsz, device)
            u_prev_m = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
            h_macro_all: List[torch.Tensor] = []
            u_macro_pred_all: List[torch.Tensor] = []
            for s in range(s_max):
                is_first = torch.full(
                    (bsz, 1), 1.0 if s == 0 else 0.0, device=device, dtype=torch.float32
                )
                hm, m_states = self.macro_mamba.step(
                    F.silu(self.macro_in(torch.cat([u_prev_m, h_ctx, is_first], dim=-1))),
                    m_states,
                )
                um_hat = F.normalize(self.macro_head(hm).float(), p=2, dim=-1, eps=1e-6)
                h_macro_all.append(hm)
                u_macro_pred_all.append(um_hat)
                # Causal teacher-forced previous sentence macro at s-1 -> predicts sentence s without leaking sentence s!
                u_prev_m = torch.where(sent_valid[:, s].unsqueeze(-1), u_sent_all[:, s], u_prev_m)
            h_macro_stack = torch.stack(h_macro_all, dim=1)  # (B, S, d_m)
            u_macro_pred_stack = torch.stack(u_macro_pred_all, dim=1)  # (B, S, D)
        else:
            h_macro_stack = None
            u_macro_pred_stack = None

        mic_states = self.micro_mamba.init_state(bsz, device)
        preds: List[torch.Tensor] = [u_seq[:, 0]]
        angles_out: List[torch.Tensor] = [torch.zeros(bsz, device=device)]

        for t in range(1, t_max):
            u_prev = u_seq[:, t - 1]
            if self.use_hierarchy and h_macro_stack is not None and u_macro_pred_stack is not None:
                s_idx = sent_idx_of_t[:, t].clamp(0, h_macro_stack.size(1) - 1)
                hm_t = h_macro_stack.gather(
                    1, s_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_mamba)
                ).squeeze(1)
                um_t = u_macro_pred_stack.gather(
                    1, s_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_z)
                ).squeeze(1)
                b_emb = self.beat_emb(beat_in_sent_of_t[:, t].clamp(0, 15))
                x_in = self.micro_in(torch.cat([u_prev, um_t, hm_t, h_ctx, b_emb], dim=-1))
            else:
                x_in = self.micro_in(torch.cat([u_prev, h_ctx], dim=-1))

            h_mic, mic_states = self.micro_mamba.step(x_in, mic_states)
            read_in = torch.cat([h_mic, u_prev], dim=-1)
            raw_dir = self.dir_head(read_in)
            if self.use_tangent_delta:
                theta = 0.05 + (math.pi - 0.10) * torch.sigmoid(self.angle_head(read_in).squeeze(-1))
                u_hat = spherical_tangent_advance(u_prev, raw_dir, theta)
                angles_out.append(theta)
            else:
                u_hat = F.normalize(raw_dir.float(), p=2, dim=-1, eps=1e-6)
                angles_out.append(torch.zeros(bsz, device=device))
            preds.append(u_hat)

        return (
            torch.stack(preds, dim=1),
            torch.stack(angles_out, dim=1),
            u_macro_pred_stack,
        )


def _mann_whitney_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(total, 1.0)


@torch.no_grad()
def _evaluate_exp1_predictions(
    u_hat_seq: torch.Tensor,
    val_seq: Dict[str, Any],
    whitener: PureZGodWhitenerV5,
    device: torch.device,
) -> Dict[str, float]:
    """Compute all 7 Experiment 1 predictability & anti-stagnation metrics on Unseen Val."""
    u_seq = val_seq["u_seq"]
    z_raw_seq = val_seq["z_raw_seq"]
    lens = val_seq["seq_lens"]
    n_chains, t_max, d_z = u_seq.shape

    wht_cos_list: List[float] = []
    raw_cos_list: List[float] = []
    trap_flags: List[float] = []
    fwd_win_flags: List[float] = []
    intra_doc_hits: List[float] = []
    doc_aucs: List[float] = []

    # Collect 1 representative transition per multi-beat chain for clean cross-doc 64-way retrieval
    cross_hat_u: List[torch.Tensor] = []
    cross_gt_u: List[torch.Tensor] = []

    flat_hat_u: List[torch.Tensor] = []
    flat_gt_raw: List[torch.Tensor] = []

    for i in range(n_chains):
        L = int(lens[i].item())
        if L < 2:
            continue
        chain_u = u_seq[i, :L]  # (L, D)
        recorded_for_cross = False

        for t in range(1, L):
            u_hat = F.normalize(u_hat_seq[i, t].float(), p=2, dim=-1, eps=1e-6)
            u_gt = chain_u[t]
            u_prev = chain_u[t - 1]

            cos_gt = float((u_hat * u_gt).sum().item())
            cos_prev_hat = float((u_hat * u_prev).sum().item())
            cos_prev_gt = float((u_prev * u_gt).sum().item())

            wht_cos_list.append(cos_gt)
            trap_flags.append(1.0 if cos_prev_hat > cos_gt else 0.0)
            fwd_win_flags.append(1.0 if cos_gt > cos_prev_gt else 0.0)

            flat_hat_u.append(u_hat)
            flat_gt_raw.append(z_raw_seq[i, t])

            # Confounded intra-doc R@1 over {all beats 0..L-1 of chain i}
            sims_intra = torch.mv(chain_u, u_hat)
            best_tau = int(sims_intra.argmax().item())
            intra_doc_hits.append(1.0 if best_tau == t else 0.0)

            # Same-doc progression AUC: true next (d=+1 -> tau=t) vs {preceding tau<=t-1 U future tau>=t+2}
            neg_scores = [
                float(sims_intra[tau].item())
                for tau in range(L)
                if (tau <= t - 1) or (tau >= t + 2)
            ]
            if neg_scores:
                doc_aucs.append(_mann_whitney_auc([cos_gt], neg_scores))

            if not recorded_for_cross:
                cross_hat_u.append(u_hat)
                cross_gt_u.append(u_gt)
                recorded_for_cross = True

    if flat_hat_u:
        hat_u_mat = torch.stack(flat_hat_u, dim=0).to(device)
        hat_raw_mat, _ = whitener.to_left_brain_pair(whitener.unit_to_wht_shell(hat_u_mat))
        gt_raw_mat = torch.stack(flat_gt_raw, dim=0).to(device)
        raw_cos_vals = F.cosine_similarity(hat_raw_mat, gt_raw_mat, dim=-1, eps=1e-6)
        raw_cos_list = raw_cos_vals.cpu().tolist()

    # Cross-doc 64-way R@1 across disjoint 64-chain blocks
    cross_hits: List[float] = []
    if len(cross_hat_u) >= 8:
        ch_mat = torch.stack(cross_hat_u, dim=0)
        cg_mat = torch.stack(cross_gt_u, dim=0)
        m_tot = ch_mat.size(0)
        pool_sz = min(64, m_tot)
        for st in range(0, m_tot, pool_sz):
            ed = st + pool_sz
            if ed > m_tot:
                st = max(0, m_tot - pool_sz)
                ed = m_tot
            sim64 = torch.matmul(ch_mat[st:ed], cg_mat[st:ed].T)
            preds64 = sim64.argmax(dim=-1)
            tgts64 = torch.arange(ed - st)
            cross_hits.extend((preds64 == tgts64).float().tolist())

    return {
        "n_transitions": len(wht_cos_list),
        "val_raw_cos_gt": sum(raw_cos_list) / max(len(raw_cos_list), 1),
        "val_wht_cos_gt": sum(wht_cos_list) / max(len(wht_cos_list), 1),
        "cross_doc_64way_r1": sum(cross_hits) / max(len(cross_hits), 1),
        "confounded_intra_doc_r1": sum(intra_doc_hits) / max(len(intra_doc_hits), 1),
        "copy_prev_trap_rate": sum(trap_flags) / max(len(trap_flags), 1),
        "same_doc_progression_auc": sum(doc_aucs) / max(len(doc_aucs), 1),
        "fwd_gt_copyprev_win_rate": sum(fwd_win_flags) / max(len(fwd_win_flags), 1),
    }


def run_experiment_1(
    cache: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Experiment 1: 5-Arm Predictability & Anti-Stagnation Benchmark on Pure `z_god`."""
    print("\n=== [Experiment 1] Pure-z_god Multi-Beat Predictability & Anti-Stagnation ===", flush=True)
    t0 = time.perf_counter()
    whitener: PureZGodWhitenerV5 = cache["whitener"]
    tr_seq = _extract_chain_beat_sequences(cache["train"], whitener)
    va_seq = _extract_chain_beat_sequences(cache["val"], whitener)

    results: Dict[str, Any] = {}

    # Arm 0: Non-parametric Copy-Prev-Beat baseline
    u_copy_val = torch.zeros_like(va_seq["u_seq"])
    u_copy_val[:, 1:] = va_seq["u_seq"][:, :-1]
    results["copy_prev_beat"] = _evaluate_exp1_predictions(u_copy_val, va_seq, whitener, device)
    print(
        f"[Exp1 | copy_prev_beat] wht_cos={results['copy_prev_beat']['val_wht_cos_gt']:.3f} "
        f"intra_R@1={results['copy_prev_beat']['confounded_intra_doc_r1']*100:.1f}% "
        f"trap={results['copy_prev_beat']['copy_prev_trap_rate']*100:.1f}%",
        flush=True,
    )

    arm_configs = [
        ("flat_direct_cosine", False, False, False),
        ("hier_macro_cond_cosine", True, False, False),
        ("hier_anti_stag_endpoint", True, True, False),
        ("hier_anti_stag_tangent_delta", True, True, True),
    ]
    multi_idx = torch.nonzero(tr_seq["seq_lens"] >= 2, as_tuple=False).squeeze(-1)
    n_multi = int(multi_idx.numel())
    steps = int(args.exp1_steps)
    bsz = min(96, max(16, n_multi))

    for arm_name, use_hier, use_anti_stag, use_tan in arm_configs:
        set_seed(args.seed + 10)
        model = _Exp1PredictorArm(
            d_z=whitener.d_z,
            d_mamba=384,
            use_hierarchy=use_hier,
            use_tangent_delta=use_tan,
        ).to(device)
        nce_fn = AntiStagnationInfoNCELossV5(
            temperature=0.08, hard_neg_boost=0.18, progression_margin=0.05, progression_weight=1.25
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
        t_arm = time.perf_counter()

        for step in range(1, steps + 1):
            lr = _cosine_lr(step - 1, steps, 1.2e-3)
            for pg in opt.param_groups:
                pg["lr"] = lr

            sel = multi_idx[torch.randint(0, n_multi, (bsz,))]
            u_ctx_b = tr_seq["u_ctx"][sel].to(device)
            u_sent_b = tr_seq["u_sent_all"][sel].to(device)
            s_val_b = tr_seq["sent_valid"][sel].to(device)
            u_seq_b = tr_seq["u_seq"][sel].to(device)
            s_idx_b = tr_seq["sent_idx_of_t"][sel].to(device)
            b_idx_b = tr_seq["beat_in_sent_of_t"][sel].to(device)
            lens_b = tr_seq["seq_lens"][sel].to(device)

            u_hat_b, theta_b, u_macro_hat = model.predict_chain_transitions(
                u_ctx_b, u_sent_b, s_val_b, u_seq_b, s_idx_b, b_idx_b
            )

            step_losses: List[torch.Tensor] = []
            t_lim = int(lens_b.max().item())
            for t in range(1, t_lim):
                act = lens_b > t
                if int(act.sum().item()) < 2:
                    continue
                uh = u_hat_b[act, t]
                ug = u_seq_b[act, t]
                up = u_seq_b[act, t - 1]
                if not use_anti_stag:
                    step_losses.append((1.0 - (uh * ug).sum(dim=-1)).mean())
                else:
                    u_hist = u_seq_b[act, :t]
                    h_mask = torch.ones((uh.size(0), t), device=device, dtype=torch.bool)
                    l_nce = nce_fn(uh, ug, u_hist=u_hist, hist_mask=h_mask, u_prev=up)
                    cos_end = (uh * ug).sum(dim=-1).clamp(-0.99999, 0.99999)
                    l_geo = torch.acos(cos_end).mean() if use_tan else (1.0 - cos_end).mean()
                    if use_tan:
                        true_theta = torch.acos((up * ug).sum(dim=-1).clamp(-0.99999, 0.99999)).detach()
                        l_ang = F.smooth_l1_loss(theta_b[act, t], true_theta, beta=0.15)
                        step_losses.append(l_nce + 0.55 * l_geo + 0.35 * l_ang)
                    else:
                        step_losses.append(l_nce + 0.45 * l_geo)

            loss = torch.stack(step_losses).mean()
            if use_hier and u_macro_hat is not None:
                m_mask = s_val_b
                if bool(m_mask.any()):
                    l_mac = (1.0 - (u_macro_hat[m_mask] * u_sent_b[m_mask]).sum(dim=-1)).mean()
                    loss = loss + 0.40 * l_mac

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            u_hat_val, _, _ = model.predict_chain_transitions(
                va_seq["u_ctx"].to(device),
                va_seq["u_sent_all"].to(device),
                va_seq["sent_valid"].to(device),
                va_seq["u_seq"].to(device),
                va_seq["sent_idx_of_t"].to(device),
                va_seq["beat_in_sent_of_t"].to(device),
            )
        m_res = _evaluate_exp1_predictions(u_hat_val.cpu(), va_seq, whitener, device)
        m_res["train_seconds"] = float(time.perf_counter() - t_arm)
        results[arm_name] = m_res
        print(
            f"[Exp1 | {arm_name}] raw_cos={m_res['val_raw_cos_gt']:.3f} "
            f"wht_cos={m_res['val_wht_cos_gt']:.3f} R@1_64={m_res['cross_doc_64way_r1']*100:.1f}% "
            f"intra_R@1={m_res['confounded_intra_doc_r1']*100:.1f}% "
            f"trap={m_res['copy_prev_trap_rate']*100:.1f}% "
            f"prog_AUC={m_res['same_doc_progression_auc']:.3f} "
            f"win%={m_res['fwd_gt_copyprev_win_rate']*100:.1f}% ({m_res['train_seconds']:.1f}s)",
            flush=True,
        )

    return {"arms": results, "elapsed_seconds": float(time.perf_counter() - t0)}


# ---------------------------------------------------------------------------
# 3. Experiment 2: Dual-Rate Mamba + Macro-Coverage Fuel Gauge & Broca Sync
# ---------------------------------------------------------------------------


def _best_f1_threshold(probs: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
    best_thr = 0.50
    best_f1 = -1.0
    t_b = targets > 0.5
    for thr_i in range(20, 85, 3):
        thr = float(thr_i) / 100.0
        p_b = probs >= thr
        tp = float((p_b & t_b).sum().item())
        fp = float((p_b & (~t_b)).sum().item())
        fn = float(((~p_b) & t_b).sum().item())
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr, max(best_f1, 0.0)


def _compute_binary_f1(probs: torch.Tensor, targets: torch.Tensor, thr: float) -> float:
    t_b = targets > 0.5
    p_b = probs >= float(thr)
    tp = float((p_b & t_b).sum().item())
    fp = float((p_b & (~t_b)).sum().item())
    fn = float(((~p_b) & t_b).sum().item())
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


@torch.no_grad()
def _collect_planner_boundary_probs(
    planner: DualRateMambaPlannerV5,
    split_enc: Dict[str, Any],
    device: torch.device,
    max_items: int = 0,
) -> Dict[str, torch.Tensor]:
    planner.eval()
    n = len(split_enc["chains"]) if max_items <= 0 else min(max_items, len(split_enc["chains"]))
    ctx_z = split_enc["ctx_z_raw"][:n].to(device)
    sent_z = split_enc["sent_macro_z_raw"][:n].to(device)
    s_val = split_enc["sent_valid"][:n].to(device)
    beat_z = split_enc["beat_z_raw"][:n].to(device)
    b_val = split_enc["beat_valid"][:n].to(device) & s_val.unsqueeze(-1)
    pool = _slice_lite_pool(split_enc["kb_pool_lite"], torch.arange(n), device)

    s_max, m_max = b_val.size(1), b_val.size(2)
    sent_counts = s_val.long().sum(dim=1)
    beat_counts = b_val.long().sum(dim=2)

    h_ctx, u_ctx = planner._encode_ctx_summary(ctx_z, knowledge_pool=pool)
    u_sent_all = planner.whitener.whiten_unit(sent_z.reshape(-1, planner.d_z)).view(n, s_max, planner.d_z)
    u_beat_all = planner.whitener.whiten_unit(beat_z.reshape(-1, planner.d_z)).view(
        n, s_max, m_max, planner.d_z
    )

    macro_states = planner.macro_stream.init_state(n, device)
    micro_states = planner.micro_stream.init_state(n, device)
    u_prev_macro = torch.zeros((n, planner.d_z), device=device)
    u_last_micro = torch.zeros((n, planner.d_z), device=device)
    u_prev_beat = torch.zeros((n, planner.d_z), device=device)

    bs_probs_all, bs_tgts_all = [], []
    ts_probs_all, ts_tgts_all = [], []
    g_step = 0

    for s in range(s_max):
        act_s = s_val[:, s]
        if not bool(act_s.any()):
            continue
        hm_s, mc_s, next_ms = planner.step_macro(
            h_ctx, u_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = [
            torch.where(act_s.view(n, 1, 1), ns, os_t) for ns, os_t in zip(next_ms, macro_states)
        ]
        idx_s = torch.nonzero(act_s, as_tuple=False).squeeze(-1)
        if not planner.flat_single_rate:
            um_pred, _ = planner.macro_flow_head.predict_prior(
                mc_s, u_prev=(u_prev_macro if s > 0 else None), u_macro=u_ctx
            )
            ts_l = planner.predict_turn_stop_logit(
                hm_s[idx_s], um_pred[idx_s], u_ctx[idx_s], u_prev_macro[idx_s], s
            )
            ts_probs_all.append(torch.sigmoid(ts_l).cpu())
            ts_tgts_all.append((sent_counts[idx_s] == (s + 1)).float().cpu())
            u_macro_eff = u_sent_all[:, s]
        else:
            u_macro_eff = torch.zeros_like(u_sent_all[:, s])

        u_cum = torch.zeros((n, planner.d_z), device=device)
        for k in range(m_max):
            act_b = b_val[:, s, k]
            if not bool(act_b.any()):
                continue
            b_idx_t = torch.full((n,), g_step if planner.flat_single_rate else k, device=device, dtype=torch.long)
            h_mic, _, next_mics = planner.step_micro(
                h_ctx, hm_s, u_macro_eff, u_prev_beat, b_idx_t, micro_states
            )
            micro_states = [
                torch.where(act_b.view(n, 1, 1), ns, os_t) for ns, os_t in zip(next_mics, micro_states)
            ]
            idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1)
            u_cur = u_beat_all[:, s, k]
            u_prev_c = u_cum
            u_new_c = torch.where(act_b.unsqueeze(-1), u_cum + u_cur, u_cum)
            fuel = planner.compute_fuel_gauge_features(
                u_cur, u_new_c, u_prev_c, u_macro_eff, u_prev_beat,
                torch.full((n,), k, device=device, dtype=torch.long),
            )
            bs_l = planner.predict_beat_stop_logit(h_mic[idx_b], fuel[idx_b])
            is_last_b = beat_counts[idx_b, s] == (k + 1)
            bs_probs_all.append(torch.sigmoid(bs_l).cpu())
            bs_tgts_all.append(is_last_b.float().cpu())

            if planner.flat_single_rate and bool(is_last_b.any()):
                idx_e = idx_b[is_last_b]
                ts_fl = planner.predict_turn_stop_logit(
                    h_mic[idx_e], u_cur[idx_e], u_ctx[idx_e], u_prev_beat[idx_e], s
                )
                ts_probs_all.append(torch.sigmoid(ts_fl).cpu())
                ts_tgts_all.append((sent_counts[idx_e] == (s + 1)).float().cpu())

            u_cum = u_new_c
            u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur, u_prev_beat)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur, u_last_micro)
            g_step += 1

        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_macro_eff, u_prev_macro)

    return {
        "bs_probs": torch.cat(bs_probs_all, dim=0),
        "bs_tgts": torch.cat(bs_tgts_all, dim=0),
        "ts_probs": torch.cat(ts_probs_all, dim=0),
        "ts_tgts": torch.cat(ts_tgts_all, dim=0),
    }


@torch.no_grad()
def _evaluate_exp2_free_rollout_stopping(
    planner: DualRateMambaPlannerV5,
    val_enc: Dict[str, Any],
    bs_thr: float,
    ts_thr: float,
    device: torch.device,
    max_beats_cap: int = 12,
    max_sents_cap: int = 5,
) -> Dict[str, float]:
    """Run latent free-stepping on Unseen Val chains to measure exact beat count, MAE, runaway & macro coherence."""
    planner.eval()
    n = len(val_enc["chains"])
    ctx_z = val_enc["ctx_z_raw"].to(device)
    s_val = val_enc["sent_valid"].to(device)
    b_val = val_enc["beat_valid"].to(device) & s_val.unsqueeze(-1)
    sent_z = val_enc["sent_macro_z_raw"].to(device)
    pool = _slice_lite_pool(val_enc["kb_pool_lite"], torch.arange(n), device)

    true_sent_counts = s_val.long().sum(dim=1).cpu().tolist()
    true_beat_counts_per_s = b_val.long().sum(dim=2).cpu().tolist()

    h_ctx, u_ctx = planner._encode_ctx_summary(ctx_z, knowledge_pool=pool)
    u_sent_gt = planner.whitener.whiten_unit(sent_z.reshape(-1, planner.d_z)).view(
        n, s_val.size(1), planner.d_z
    )

    # 1. Per-sentence free micro-beat rollout (measures beat_count_mae, exact_beat_count_acc, sentence runaway, macro coherence)
    exact_hits: List[float] = []
    beat_maes: List[float] = []
    sent_runaways: List[float] = []
    coherence_list: List[float] = []

    macro_states = planner.macro_stream.init_state(n, device)
    u_prev_macro = torch.zeros((n, planner.d_z), device=device)
    u_last_micro = torch.zeros((n, planner.d_z), device=device)

    pred_turn_sents = [0 for _ in range(n)]
    turn_done = [False for _ in range(n)]

    for s in range(max_sents_cap):
        hm_s, mc_s, macro_states = planner.step_macro(
            h_ctx, u_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        if not planner.flat_single_rate:
            m_out = planner.macro_flow_head.sample(
                mc_s,
                planner.whitener,
                u_prev=(u_prev_macro if s > 0 else None),
                u_macro=u_ctx,
                steps=4,
                deterministic=True,
            )
            u_m_pred = m_out["u_pred"]
            ts_probs = torch.sigmoid(
                planner.predict_turn_stop_logit(hm_s, u_m_pred, u_ctx, u_prev_macro, s)
            )
        else:
            u_m_pred = torch.zeros((n, planner.d_z), device=device)
            ts_probs = torch.zeros(n, device=device)

        # For valid ground-truth sentence s, unroll micro stream freely until beat_stop >= bs_thr
        u_m_cond = (
            torch.zeros_like(u_sent_gt[:, 0])
            if planner.flat_single_rate
            else (u_sent_gt[:, s] if s < u_sent_gt.size(1) else u_m_pred)
        )
        mic_states = planner.micro_stream.init_state(n, device)
        u_prev_b = u_last_micro.clone()
        u_cum = torch.zeros((n, planner.d_z), device=device)
        stopped_k = [max_beats_cap for _ in range(n)]
        did_stop_b = [False for _ in range(n)]
        cum_at_stop = torch.zeros((n, planner.d_z), device=device)
        flat_ts_at_stop = torch.zeros(n, device=device)

        for k in range(max_beats_cap):
            b_t = torch.full((n,), k, device=device, dtype=torch.long)
            h_mic, mic_c, mic_states = planner.step_micro(
                h_ctx, hm_s, u_m_cond, u_prev_b, b_t, mic_states
            )
            b_out = planner.micro_flow_head.sample(
                mic_c,
                planner.whitener,
                u_prev=(u_prev_b if (s > 0 or k > 0) else None),
                u_macro=(None if planner.flat_single_rate else u_m_cond),
                steps=4,
                deterministic=True,
            )
            u_b = b_out["u_pred"]
            u_prev_c = u_cum.clone()
            u_cum = u_cum + u_b
            fuel = planner.compute_fuel_gauge_features(
                u_b, u_cum, u_prev_c, u_m_cond, u_prev_b, b_t
            )
            bs_p = torch.sigmoid(planner.predict_beat_stop_logit(h_mic, fuel))
            if planner.flat_single_rate:
                fl_ts_p = torch.sigmoid(
                    planner.predict_turn_stop_logit(h_mic, u_b, u_ctx, u_prev_b, s)
                )
            else:
                fl_ts_p = ts_probs

            for i in range(n):
                if not did_stop_b[i] and float(bs_p[i].item()) >= float(bs_thr):
                    did_stop_b[i] = True
                    stopped_k[i] = k + 1
                    cum_at_stop[i] = u_cum[i]
                    flat_ts_at_stop[i] = fl_ts_p[i]
            u_prev_b = u_b
            if all(did_stop_b):
                break

        for i in range(n):
            if not did_stop_b[i]:
                cum_at_stop[i] = u_cum[i]
                flat_ts_at_stop[i] = ts_probs[i]
            if not turn_done[i]:
                pred_turn_sents[i] = s + 1
                t_p = float(flat_ts_at_stop[i].item()) if planner.flat_single_rate else float(ts_probs[i].item())
                if t_p >= float(ts_thr) or (not did_stop_b[i]):
                    turn_done[i] = True

            if s < val_enc["sent_valid"].size(1) and bool(val_enc["sent_valid"][i, s].item()):
                true_l = int(true_beat_counts_per_s[i][s])
                pred_l = int(stopped_k[i])
                exact_hits.append(1.0 if (did_stop_b[i] and pred_l == true_l) else 0.0)
                beat_maes.append(float(abs(pred_l - true_l)))
                sent_runaways.append(0.0 if did_stop_b[i] else 1.0)
                u_cum_n = F.normalize(cum_at_stop[i], p=2, dim=-1, eps=1e-6)
                coherence_list.append(float((u_cum_n * u_sent_gt[i, s]).sum().item()))

        u_prev_macro = u_m_cond
        u_last_micro = F.normalize(cum_at_stop, p=2, dim=-1, eps=1e-6)

    turn_sent_maes = [
        float(abs(pred_turn_sents[i] - max(int(true_sent_counts[i]), 1))) for i in range(n)
    ]
    turn_runaways = [0.0 if turn_done[i] else 1.0 for i in range(n)]

    return {
        "exact_beat_count_acc": sum(exact_hits) / max(len(exact_hits), 1),
        "beat_count_mae": sum(beat_maes) / max(len(beat_maes), 1),
        "turn_sent_mae": sum(turn_sent_maes) / max(len(turn_sent_maes), 1),
        "runaway_rate": 0.5 * (sum(sent_runaways) / max(len(sent_runaways), 1))
        + 0.5 * (sum(turn_runaways) / max(len(turn_runaways), 1)),
        "sent_runaway_rate": sum(sent_runaways) / max(len(sent_runaways), 1),
        "turn_runaway_rate": sum(turn_runaways) / max(len(turn_runaways), 1),
        "macro_micro_coherence_cos": sum(coherence_list) / max(len(coherence_list), 1),
    }


@torch.no_grad()
def _evaluate_exp2_left_brain_sync(
    p4_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    tokenizer: Any,
    val_raw_records: List[dict],
    device: torch.device,
    n_eval: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Decode 64 multi-beat Unseen Val sentences through frozen `SimplexFlowBrocaV43`: dual-track synced vs flat `has_macro=0`."""
    broca = p4_bundle["broca"]
    len_pred = p4_bundle["length_predictor"]
    stats = p4_bundle["stats"]
    cfg = p4_bundle["config"]
    encoder = p1_bundle["encoder"]
    pad_id = int(tokenizer.pad_token_id)

    multi_recs = []
    for r in val_raw_records:
        t_txt = str(r.get("target_text", "")).strip()
        cks = split_into_micro_chunks_by_tokens(t_txt, tokenizer, 10, 12)
        if len(cks) >= 2:
            multi_recs.append((r, cks))
        if len(multi_recs) >= n_eval:
            break
    if not multi_recs:
        multi_recs = [
            (r, split_into_micro_chunks_by_tokens(str(r.get("target_text", " ")), tokenizer, 10, 12) or [" "])
            for r in val_raw_records[:n_eval]
        ]

    n = len(multi_recs)
    tgt_texts = [str(r.get("target_text", "")) for r, _ in multi_recs]
    ctx_texts = [str(r.get("ctx_text", "")) for r, _ in multi_recs]
    _, _, macro_z_raw = _batch_encode_zgod(tgt_texts, encoder, tokenizer, max_len=88, batch_size=64, device=device)

    flat_cks: List[str] = []
    ck_map: List[List[int]] = []
    for _, cks in multi_recs:
        ck_map.append(list(range(len(flat_cks), len(flat_cks) + len(cks))))
        flat_cks.extend(cks)
    _, _, flat_z_raw = _batch_encode_zgod(flat_cks, encoder, tokenizer, max_len=12, batch_size=128, device=device)

    act_ids, _ = pack_real_active_ctx_ids(ctx_texts, tokenizer, max_active_len=192)
    a_tokens, _, a_mask = encode_real_active_ctx(encoder, act_ids, pad_id, device)
    a_ids = act_ids[:, : a_mask.size(1)].to(device=device, dtype=torch.long)

    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    max_m = max(len(cks) for _, cks in multi_recs)

    out_modes: Dict[str, Any] = {}
    for mode_name, use_sync in (("synchronized_dual_track", True), ("flat_unsynced_no_macro", False)):
        spoken: List[List[str]] = [[] for _ in range(n)]
        for k in range(max_m):
            active = [i for i in range(n) if len(ck_map[i]) > k]
            if not active:
                continue
            b_idx_a = torch.tensor(active, device=device, dtype=torch.long)
            f_idx = torch.tensor([ck_map[i][k] for i in active], dtype=torch.long)
            z_ck_raw = flat_z_raw[f_idx].to(device)
            z_ck_wht = (z_ck_raw - g_mean) / g_std
            z_mc_wht = (macro_z_raw[active].to(device) - g_mean) / g_std if use_sync else None
            has_m = torch.full((len(active),), 1.0 if use_sync else 0.0, device=device)
            b_idx_t = torch.full((len(active),), min(k, 15) if use_sync else 0, device=device, dtype=torch.long)

            pfx_txts = [ctx_texts[i] + "".join(spoken[i]) for i in active]
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tokenizer, max_len=96, from_tail=True) for pt in pfx_txts],
                max_len=96,
                pad_id=pad_id,
            )
            ctx_toks, ctx_msk = encode_ctx_batch(encoder, pfx_ids, pad_id, device)

            dec = sample_simplex_best_of_k_p1(
                model=broca,
                length_predictor=len_pred,
                encoder=encoder,
                tokenizer=tokenizer,
                z_chunk_raw=z_ck_raw,
                z_chunk_wht=z_ck_wht,
                z_macro_wht=z_mc_wht,
                has_macro=has_m,
                beat_idx=b_idx_t,
                ctx_tokens=ctx_toks,
                ctx_mask=ctx_msk,
                a_tokens=a_tokens[b_idx_a],
                a_ids=a_ids[b_idx_a],
                a_mask=a_mask[b_idx_a],
                k_candidates=1,
                num_rounds=int(cfg.get("num_rounds", 4)),
                ode_steps_per_round=int(cfg.get("ode_steps_per_round", 6)),
                warm_start_t=float(cfg.get("warm_start_t", 0.35)),
                revision_enabled=True,
                use_utf8_viterbi=True,
                canvas_margin=int(cfg.get("canvas_margin", 4)),
                max_canvas_len=int(cfg.get("max_canvas_len", 16)),
                pad_token_id=pad_id,
                seed=int(seed) + k * 997,
            )
            for i_item, g_txt in zip(active, dec["gen_texts"]):
                spoken[i_item].append(g_txt)

        gen_full = ["".join(s) for s in spoken]
        sc = score_generated_texts_v4(
            gen_full, tgt_texts, ctx_texts, macro_z_raw, stats, encoder, tokenizer, 88, 64, device
        )
        out_modes[mode_name] = {
            "n_items": n,
            "char_acc": float(sc["char_acc"]),
            "bigram_f1": float(sc["bigram_f1"]),
            "order_retention": float(sc["order_retention"]),
            "rt_zgod_cos_raw": float(sc["rt_zgod_cos_raw"]),
            "rt_zgod_cos_wht": float(sc["rt_zgod_cos_wht"]),
            "entity_recall": float(sc["entity_recall"]),
            "non_stutter": float(sc["non_stutter"]),
        }
        print(
            f"[Exp2 Broca Sync | {mode_name}] BigramF1={sc['bigram_f1']:.3f} "
            f"RT_z_god={sc['rt_zgod_cos_raw']:.3f} NonStut={sc['non_stutter']*100:.1f}% "
            f"EntityRec={sc['entity_recall']*100:.1f}%",
            flush=True,
        )
    return out_modes


def run_experiment_2(
    cache: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    p4_bundle: Dict[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[Dict[str, Any], DualRateMambaPlannerV5]:
    """Experiment 2: Flat Single-Rate vs Dual-Rate (No Fuel) vs Dual-Rate + Macro Fuel Gauge."""
    print("\n=== [Experiment 2] Dual-Rate Mamba + Macro-Coverage Fuel Gauge & Broca Sync ===", flush=True)
    t0 = time.perf_counter()
    whitener: PureZGodWhitenerV5 = cache["whitener"]
    tr_enc = cache["train"]
    va_enc = cache["val"]
    n_train = len(tr_enc["chains"])
    steps = int(args.exp2_steps)
    bsz = min(64, n_train)

    arm_specs = [
        ("flat_single_rate", True, False),
        ("dual_rate_no_fuel", False, False),
        ("dual_rate_macro_fuel_gauge", False, True),
    ]
    arm_reports: Dict[str, Any] = {}
    best_dual_planner: Optional[DualRateMambaPlannerV5] = None

    for arm_name, is_flat, use_fuel in arm_specs:
        set_seed(args.seed + 20)
        planner = DualRateMambaPlannerV5(
            d_z=whitener.d_z,
            d_mamba=384,
            cond_dim=384,
            principal_rank=whitener.principal_rank,
            num_modes=4,
            num_macro_layers=2,
            num_micro_layers=2,
            num_flow_layers=2,
            train_ode_steps=3,
            use_fuel_gauge=use_fuel,
            flat_single_rate=is_flat,
        ).to(device)
        planner.whitener.load_state_dict(whitener.state_dict())

        opt = torch.optim.AdamW(planner.parameters(), lr=9e-4, weight_decay=1e-2)
        t_arm = time.perf_counter()
        for step in range(1, steps + 1):
            lr = _cosine_lr(step - 1, steps, 9e-4)
            for pg in opt.param_groups:
                pg["lr"] = lr
            idx = torch.randint(0, n_train, (bsz,))
            loss, _ = planner.compute_loss(
                ctx_z_raw=tr_enc["ctx_z_raw"][idx].to(device),
                sent_macro_z_raw=tr_enc["sent_macro_z_raw"][idx].to(device),
                sent_valid=tr_enc["sent_valid"][idx].to(device),
                beat_z_raw=tr_enc["beat_z_raw"][idx].to(device),
                beat_valid=tr_enc["beat_valid"][idx].to(device),
                knowledge_pool=None,
                scheduled_cavity_rollout_prob=0.15,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
            opt.step()

        train_sec = float(time.perf_counter() - t_arm)
        # Calibrate probability thresholds strictly on Train[:240] (zero Val leakage!)
        tr_cal = _collect_planner_boundary_probs(planner, tr_enc, device, max_items=240)
        bs_thr, _ = _best_f1_threshold(tr_cal["bs_probs"], tr_cal["bs_tgts"])
        ts_thr, _ = _best_f1_threshold(tr_cal["ts_probs"], tr_cal["ts_tgts"])

        va_bnd = _collect_planner_boundary_probs(planner, va_enc, device)
        beat_f1 = _compute_binary_f1(va_bnd["bs_probs"], va_bnd["bs_tgts"], bs_thr)
        turn_f1 = _compute_binary_f1(va_bnd["ts_probs"], va_bnd["ts_tgts"], ts_thr)

        free_m = _evaluate_exp2_free_rollout_stopping(
            planner, va_enc, bs_thr=bs_thr, ts_thr=ts_thr, device=device
        )
        entry = {
            "beat_stop_f1": float(beat_f1),
            "turn_stop_f1": float(turn_f1),
            "calibrated_beat_stop_thr": float(bs_thr),
            "calibrated_turn_stop_thr": float(ts_thr),
            **free_m,
            "train_seconds": train_sec,
        }
        arm_reports[arm_name] = entry
        if arm_name == "dual_rate_macro_fuel_gauge":
            best_dual_planner = planner

        print(
            f"[Exp2 | {arm_name}] beat_F1={beat_f1:.3f} exact_beats={free_m['exact_beat_count_acc']*100:.1f}% "
            f"beat_MAE={free_m['beat_count_mae']:.2f} turn_F1={turn_f1:.3f} "
            f"sent_MAE={free_m['turn_sent_mae']:.2f} runaway={free_m['runaway_rate']*100:.1f}% "
            f"mac_mic_cos={free_m['macro_micro_coherence_cos']:.3f} ({train_sec:.1f}s)",
            flush=True,
        )

    broca_sync = _evaluate_exp2_left_brain_sync(
        p4_bundle, p1_bundle, tokenizer, cache["val_raw_records"], device=device, seed=args.seed
    )
    assert best_dual_planner is not None
    return (
        {
            "arms": arm_reports,
            "left_brain_simplex_sync": broca_sync,
            "elapsed_seconds": float(time.perf_counter() - t0),
        },
        best_dual_planner,
    )


# ---------------------------------------------------------------------------
# 4. Experiment 3: Four Generative Heads A/B on Frozen Causal Mamba Features
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_frozen_mamba_conditioning(
    planner: DualRateMambaPlannerV5,
    split_enc: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Extract strictly causal Mamba conditioning `(cond, u_prev, u_macro, z1_wht, z1_raw)` across all beats."""
    planner.eval()
    n = len(split_enc["chains"])
    ctx_z = split_enc["ctx_z_raw"].to(device)
    sent_z = split_enc["sent_macro_z_raw"].to(device)
    s_val = split_enc["sent_valid"].to(device)
    beat_z = split_enc["beat_z_raw"].to(device)
    b_val = split_enc["beat_valid"].to(device) & s_val.unsqueeze(-1)
    pool = _slice_lite_pool(split_enc["kb_pool_lite"], torch.arange(n), device)

    s_max, m_max = b_val.size(1), b_val.size(2)
    h_ctx, u_ctx = planner._encode_ctx_summary(ctx_z, knowledge_pool=pool)
    u_sent_all = planner.whitener.whiten_unit(sent_z.reshape(-1, planner.d_z)).view(n, s_max, planner.d_z)
    u_beat_all = planner.whitener.whiten_unit(beat_z.reshape(-1, planner.d_z)).view(
        n, s_max, m_max, planner.d_z
    )
    z_beat_wht_all = planner.whitener.whiten(beat_z.reshape(-1, planner.d_z)).view(
        n, s_max, m_max, planner.d_z
    )

    macro_states = planner.macro_stream.init_state(n, device)
    micro_states = planner.micro_stream.init_state(n, device)
    u_prev_macro = torch.zeros((n, planner.d_z), device=device)
    u_last_micro = torch.zeros((n, planner.d_z), device=device)
    u_prev_beat = torch.zeros((n, planner.d_z), device=device)

    cond_list, prev_list, macro_list, z1_wht_list, z1_raw_list = [], [], [], [], []
    for s in range(s_max):
        act_s = s_val[:, s]
        if not bool(act_s.any()):
            continue
        hm_s, mc_s, next_ms = planner.step_macro(
            h_ctx, u_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = [
            torch.where(act_s.view(n, 1, 1), ns, os_t) for ns, os_t in zip(next_ms, macro_states)
        ]
        # Use causal predicted macro direction so Val evaluation has ZERO ground-truth sentence leak
        u_macro_pred, _ = planner.macro_flow_head.predict_prior(
            mc_s, u_prev=(u_prev_macro if s > 0 else None), u_macro=u_ctx
        )

        for k in range(m_max):
            act_b = b_val[:, s, k]
            if not bool(act_b.any()):
                continue
            b_t = torch.full((n,), k, device=device, dtype=torch.long)
            _, mic_c, next_mics = planner.step_micro(
                h_ctx, hm_s, u_macro_pred, u_prev_beat, b_t, micro_states
            )
            micro_states = [
                torch.where(act_b.view(n, 1, 1), ns, os_t) for ns, os_t in zip(next_mics, micro_states)
            ]
            idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1)
            cond_list.append(mic_c[idx_b].cpu())
            prev_list.append(u_prev_beat[idx_b].cpu())
            macro_list.append(u_macro_pred[idx_b].cpu())
            z1_wht_list.append(z_beat_wht_all[idx_b, s, k].cpu())
            z1_raw_list.append(beat_z[idx_b, s, k].cpu())

            u_cur = u_beat_all[:, s, k]
            u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur, u_prev_beat)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur, u_last_micro)

        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_sent_all[:, s], u_prev_macro)

    return {
        "cond": torch.cat(cond_list, dim=0),
        "u_prev": torch.cat(prev_list, dim=0),
        "u_macro": torch.cat(macro_list, dim=0),
        "z1_wht": torch.cat(z1_wht_list, dim=0),
        "z1_raw": torch.cat(z1_raw_list, dim=0),
    }


def run_experiment_3(
    cache: Dict[str, Any],
    frozen_dual_planner: DualRateMambaPlannerV5,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Experiment 3: Same-budget A/B across 4 Generative Heads on identical frozen Mamba conditioning."""
    print("\n=== [Experiment 3] Spherical & Principal-128 Generative Flow Heads A/B ===", flush=True)
    t0 = time.perf_counter()
    whitener: PureZGodWhitenerV5 = cache["whitener"]

    tr_ds = _extract_frozen_mamba_conditioning(frozen_dual_planner, cache["train"], device)
    va_ds = _extract_frozen_mamba_conditioning(frozen_dual_planner, cache["val"], device)

    # Real P1 v3 z_god manifold reference bank (unit physical vectors) for manifold_nn_raw_cos
    manifold_bank_u = F.normalize(
        torch.cat([cache["train"]["flat_beat_z_raw"], cache["val"]["flat_beat_z_raw"]], dim=0),
        p=2,
        dim=-1,
        eps=1e-6,
    ).to(device)

    cond_dim = int(tr_ds["cond"].size(1))
    d_z = int(whitener.d_z)
    heads = {
        "arm0_naive_linear_cfm": NaiveLinearCFMHeadV5(
            d_z=d_z, cond_dim=cond_dim, hidden_dim=384, num_layers=3
        ),
        "arm1_spherical_geodesic_cfm": SphericalGeodesicFlowHeadV5(
            d_z=d_z, cond_dim=cond_dim, hidden_dim=384, num_layers=3, train_ode_steps=4
        ),
        "arm2_principal128_residual_flow": PrincipalSubspaceResidualFlowHeadV5(
            d_z=d_z,
            cond_dim=cond_dim,
            hidden_dim=384,
            principal_rank=whitener.principal_rank,
            num_layers=3,
            train_ode_steps=4,
        ),
        "arm3_k4_mode_subspace_geodesic_energy": ModeQuerySubspaceGeodesicHeadV5(
            d_z=d_z,
            cond_dim=cond_dim,
            hidden_dim=384,
            principal_rank=whitener.principal_rank,
            num_modes=4,
            num_layers=3,
            train_ode_steps=4,
        ),
    }

    n_tr = int(tr_ds["cond"].size(0))
    n_va = int(va_ds["cond"].size(0))
    steps = int(args.exp3_steps)
    bsz = min(128, n_tr)
    arm_results: Dict[str, Any] = {}

    for arm_name, head in heads.items():
        set_seed(args.seed + 30)
        head = head.to(device).train()
        opt = torch.optim.AdamW(head.parameters(), lr=1.0e-3, weight_decay=1e-2)
        t_arm = time.perf_counter()

        for step in range(1, steps + 1):
            lr = _cosine_lr(step - 1, steps, 1.0e-3)
            for pg in opt.param_groups:
                pg["lr"] = lr
            idx = torch.randint(0, n_tr, (bsz,))
            loss, _ = head.compute_loss(
                z1_wht=tr_ds["z1_wht"][idx].to(device),
                cond=tr_ds["cond"][idx].to(device),
                whitener=whitener,
                u_prev=tr_ds["u_prev"][idx].to(device),
                u_macro=tr_ds["u_macro"][idx].to(device),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()

        train_sec = float(time.perf_counter() - t_arm)
        head.eval()

        wht_rms_l, phys_norm_l, nn_cos_l = [], [], []
        top1_raw_l, bo4_raw_l, top1_wht_l, bo4_wht_l = [], [], [], []
        pair_raw_l = []
        win_modes_all: List[int] = []

        gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
        if gen is not None:
            gen.manual_seed(args.seed + 303)

        with torch.no_grad():
            for st in range(0, n_va, 128):
                ed = min(st + 128, n_va)
                c_b = va_ds["cond"][st:ed].to(device)
                p_b = va_ds["u_prev"][st:ed].to(device)
                m_b = va_ds["u_macro"][st:ed].to(device)
                gt_raw = va_ds["z1_raw"][st:ed].to(device)
                gt_u_wht = F.normalize(va_ds["z1_wht"][st:ed].to(device), p=2, dim=-1, eps=1e-6)
                gt_u_raw = F.normalize(gt_raw, p=2, dim=-1, eps=1e-6)

                out = head.sample(
                    c_b,
                    whitener,
                    u_prev=p_b,
                    u_macro=m_b,
                    steps=8,
                    num_candidates=4,
                    deterministic=False,
                    generator=gen,
                )
                wht_rms_l.extend(out["pre_proj_wht_rms"].cpu().tolist())
                phys_norm_l.extend(out["pre_proj_phys_norm"].cpu().tolist())

                hat_u_raw = F.normalize(out["z_raw_sphere"], p=2, dim=-1, eps=1e-6)
                top1_raw = (hat_u_raw * gt_u_raw).sum(dim=-1)
                top1_raw_l.extend(top1_raw.cpu().tolist())

                hat_u_wht = F.normalize(out["z_wht_exact"], p=2, dim=-1, eps=1e-6)
                top1_wht = (hat_u_wht * gt_u_wht).sum(dim=-1)
                top1_wht_l.extend(top1_wht.cpu().tolist())

                cand_u_raw = F.normalize(out["candidates_z_raw"], p=2, dim=-1, eps=1e-6)  # (B, 4, D)
                cand_raw_cos = (cand_u_raw * gt_u_raw.unsqueeze(1)).sum(dim=-1)  # (B, 4)
                bo4_raw_l.extend(cand_raw_cos.max(dim=-1).values.cpu().tolist())
                win_modes_all.extend(cand_raw_cos.argmax(dim=-1).cpu().tolist())

                cand_u_wht = out["candidates_u_wht"]
                cand_wht_cos = (cand_u_wht * gt_u_wht.unsqueeze(1)).sum(dim=-1)
                bo4_wht_l.extend(cand_wht_cos.max(dim=-1).values.cpu().tolist())

                # Pairwise raw cosine among K=4 candidates
                sim_kk = torch.bmm(cand_u_raw, cand_u_raw.transpose(1, 2))
                eye4 = torch.eye(4, device=device, dtype=torch.bool).unsqueeze(0)
                pair_vals = sim_kk.masked_select(~eye4).view(-1, 12).mean(dim=-1)
                pair_raw_l.extend(pair_vals.cpu().tolist())

                # Nearest-neighbor cosine on real P1 v3 z_god manifold
                nn_sim = torch.matmul(hat_u_raw, manifold_bank_u.T).max(dim=-1).values
                nn_cos_l.extend(nn_sim.cpu().tolist())

        mode_hist = torch.bincount(torch.tensor(win_modes_all, dtype=torch.long), minlength=4).float()
        mode_probs = (mode_hist / mode_hist.sum().clamp(min=1.0)).clamp(min=1e-6)
        mode_ent = float(-(mode_probs * torch.log(mode_probs)).sum().item())

        res = {
            "n_val_beats": n_va,
            "n_params": sum(p.numel() for p in head.parameters()),
            "pre_proj_wht_rms": sum(wht_rms_l) / max(len(wht_rms_l), 1),
            "pre_proj_phys_norm": sum(phys_norm_l) / max(len(phys_norm_l), 1),
            "manifold_nn_raw_cos": sum(nn_cos_l) / max(len(nn_cos_l), 1),
            "top1_raw_cos": sum(top1_raw_l) / max(len(top1_raw_l), 1),
            "best_of_4_raw_cos": sum(bo4_raw_l) / max(len(bo4_raw_l), 1),
            "top1_wht_cos": sum(top1_wht_l) / max(len(top1_wht_l), 1),
            "best_of_4_wht_cos": sum(bo4_wht_l) / max(len(bo4_wht_l), 1),
            "funnel_hit_075": sum(1.0 for c in bo4_raw_l if c >= 0.75) / max(len(bo4_raw_l), 1),
            "funnel_hit_080": sum(1.0 for c in bo4_raw_l if c >= 0.80) / max(len(bo4_raw_l), 1),
            "k4_pairwise_raw_cos": sum(pair_raw_l) / max(len(pair_raw_l), 1),
            "mode_entropy": mode_ent,
            "train_seconds": train_sec,
        }
        arm_results[arm_name] = res
        print(
            f"[Exp3 | {arm_name}] wht_rms={res['pre_proj_wht_rms']:.4f} "
            f"phys_norm={res['pre_proj_phys_norm']:.2f} nn_cos={res['manifold_nn_raw_cos']:.3f} "
            f"top1_raw={res['top1_raw_cos']:.3f} bo4_raw={res['best_of_4_raw_cos']:.3f} "
            f"top1_wht={res['top1_wht_cos']:.3f} hit075={res['funnel_hit_075']*100:.1f}% "
            f"hit080={res['funnel_hit_080']*100:.1f}% pair_cos={res['k4_pairwise_raw_cos']:.3f} "
            f"H_mode={res['mode_entropy']:.3f} ({train_sec:.1f}s)",
            flush=True,
        )

    return {"arms": arm_results, "elapsed_seconds": float(time.perf_counter() - t0)}


# ---------------------------------------------------------------------------
# 5. Experiment 4: Full Bicameral 8-Beat Closed-Loop Rollout with SimplexFlowBrocaV43
# ---------------------------------------------------------------------------


@torch.no_grad()
def _audit_selector_permutation_invariance(
    planner: Phase5V5RightBrain,
    prompt_texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Graveyard `#040` empirical audit across real Val prompts: candidate span permutation invariance."""
    planner.eval()
    pad_id = int(tokenizer.pad_token_id)
    pool = FrozenKnowledgePool.build_from_turn_inputs(
        prompt_texts=prompt_texts,
        external_knowledge_texts=None,
        encoder=encoder,
        tokenizer=tokenizer,
        whitener=planner.whitener,
        device=device,
        pad_token_id=pad_id,
    )
    bsz, s_cnt, _ = pool.span_z_wht.shape
    _, _, z_q_raw = _batch_encode_zgod(prompt_texts, encoder, tokenizer, max_len=96, batch_size=32, device=device)
    z_q_wht = planner.whitener.whiten(z_q_raw.to(device))

    sc_0 = planner.knowledge_selector.score_spans(z_q_wht, z_q_wht, pool)
    tok_0, ids_0, mask_0, _ = planner.knowledge_selector.select_and_pack(
        z_q_wht, z_q_wht, pool, max_active_len=192, pad_token_id=pad_id
    )

    max_prob_diff = 0.0
    max_tok_diff = 0.0
    exact_id_matches = 0
    n_trials = 3
    for seed_p in (11, 29, 73):
        perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(seed_p))
        inv_perm = torch.argsort(perm)
        perm_dev = perm.to(device)
        inv_dev = inv_perm.to(device)
        pool_p = FrozenKnowledgePool.from_preencoded(
            span_z_wht=pool.span_z_wht[:, perm_dev],
            span_valid=pool.span_valid[:, perm_dev],
            span_tokens=pool.span_tokens[:, perm_dev],
            span_ids=pool.span_ids[:, perm_dev],
            span_tok_mask=pool.span_tok_mask[:, perm_dev],
        )
        sc_p = planner.knowledge_selector.score_spans(z_q_wht, z_q_wht, pool_p)
        p_diff = float((sc_0["span_probs"] - sc_p["span_probs"][:, inv_dev]).abs().max().item())
        s_diff = float((sc_0["sink_prob"] - sc_p["sink_prob"]).abs().max().item())
        max_prob_diff = max(max_prob_diff, p_diff, s_diff)

        tok_p, ids_p, mask_p, _ = planner.knowledge_selector.select_and_pack(
            z_q_wht, z_q_wht, pool_p, max_active_len=192, pad_token_id=pad_id
        )
        if torch.equal(ids_0, ids_p) and torch.equal(mask_0, mask_p):
            exact_id_matches += 1
        max_tok_diff = max(max_tok_diff, float((tok_0 - tok_p).abs().max().item()))

    return {
        "n_prompts": bsz,
        "n_candidate_spans_padded": int(s_cnt),
        "n_permutation_trials": n_trials,
        "max_abs_diff": float(max(max_prob_diff, max_tok_diff)),
        "max_abs_prob_diff": float(max_prob_diff),
        "max_abs_token_diff": float(max_tok_diff),
        "exact_packed_id_match_rate": float(exact_id_matches) / float(n_trials),
    }


def _check_strict_utf8_beat_ids(gen_ids: torch.Tensor, gen_lens: torch.Tensor, text: str) -> bool:
    if "\ufffd" in text:
        return False
    n_k = int(gen_lens.item())
    ids = gen_ids[:n_k].tolist()
    byte_run: List[int] = []
    for tid in ids:
        t = int(tid)
        if 0 <= t < 256:
            byte_run.append(t)
        else:
            if byte_run:
                try:
                    bytes(byte_run).decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    return False
                byte_run = []
    if byte_run:
        try:
            bytes(byte_run).decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return False
    return True


def _distinct_char_bigram_ratio(text: str) -> float:
    s = "".join(ch for ch in text if not ch.isspace())
    if len(s) < 2:
        return 1.0
    bigrams = [s[i : i + 2] for i in range(len(s) - 1)]
    return float(len(set(bigrams))) / float(len(bigrams))


def _summarize_closed_loop_condition(
    roll: Dict[str, Any],
    prompts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    bsz = len(prompts)
    traces = roll["beat_traces"]
    n_steps = len(traces)

    per_beat_metrics: List[Dict[str, float]] = []
    all_rt: List[float] = []
    all_adj_echo: List[float] = []
    utf8_ok_beats = 0
    total_beats = 0

    for step_idx, tr in enumerate(traces):
        rt_l = tr["rt_cos"].tolist()
        prev_l = tr["cos_vs_prev"].tolist()
        ctx_l = tr["cos_vs_ctx"].tolist()
        all_rt.extend(rt_l)

        adj_rep_flags: List[float] = []
        for b_i in range(bsz):
            total_beats += 1
            if _check_strict_utf8_beat_ids(tr["gen_ids"][b_i], tr["gen_lens"][b_i], tr["texts"][b_i]):
                utf8_ok_beats += 1
            if step_idx > 0:
                prev_txt = traces[step_idx - 1]["texts"][b_i]
                cur_txt = tr["texts"][b_i]
                bi_ov = char_bigram_f1(cur_txt, prev_txt) if (cur_txt and prev_txt) else 0.0
                is_echo = (float(prev_l[b_i]) > 0.92) or (bi_ov >= 0.50)
                adj_rep_flags.append(1.0 if is_echo else 0.0)
        all_adj_echo.extend(adj_rep_flags)

        per_beat_metrics.append(
            {
                "beat": step_idx + 1,
                "mean_rt_cos": sum(rt_l) / max(len(rt_l), 1),
                "mean_cos_vs_prev": sum(prev_l) / max(len(prev_l), 1) if step_idx > 0 else 0.0,
                "mean_cos_vs_ctx": sum(ctx_l) / max(len(ctx_l), 1),
                "adj_beat_echo_rate": (
                    sum(adj_rep_flags) / max(len(adj_rep_flags), 1) if step_idx > 0 else 0.0
                ),
                "mean_p_copy": float(tr["mean_p_copy"]),
            }
        )

    full_texts = roll["full_8beat_texts"]
    nat_texts = roll["natural_texts"]
    ctx_texts = [p["ctx_text"] for p in prompts]
    tgt_texts = [p["target_text"] for p in prompts]

    ent_full = compute_context_entity_recall(full_texts, tgt_texts, ctx_texts)
    ent_nat = compute_context_entity_recall(nat_texts, tgt_texts, ctx_texts)
    non_stut_full = sum(non_stutter_rate(t) for t in full_texts) / float(max(bsz, 1))
    non_stut_nat = sum(non_stutter_rate(t) for t in nat_texts) / float(max(bsz, 1))
    distinct_bi = sum(_distinct_char_bigram_ratio(t) for t in full_texts) / float(max(bsz, 1))
    stop_beats = [min(b, n_steps) for b in roll["first_stop_beat"]]

    return {
        "n_prompts": bsz,
        "mean_rt_cos": sum(all_rt) / max(len(all_rt), 1),
        "non_stutter": float(non_stut_full),
        "non_stutter_natural_turn": float(non_stut_nat),
        "inter_beat_distinct_bigram_ratio": float(distinct_bi),
        "adj_beat_echo_rate": sum(all_adj_echo) / max(len(all_adj_echo), 1),
        "utf8_valid_rate": float(utf8_ok_beats) / float(max(total_beats, 1)),
        "entity_recall": float(ent_full["entity_recall"]),
        "entity_recall_natural_turn": float(ent_nat["entity_recall"]),
        "runaway_at_8": float(roll["runaway_rate"]),
        "mean_stop_beat": sum(stop_beats) / float(max(len(stop_beats), 1)),
        "beat_by_beat": per_beat_metrics,
    }


def _format_annotated_8beats(roll: Dict[str, Any], b_idx: int) -> str:
    parts: List[str] = []
    first_stop = int(roll["first_stop_beat"][b_idx])
    for step_idx, tr in enumerate(roll["beat_traces"]):
        txt = tr["texts"][b_idx].replace("\n", "\\n")
        tag = ""
        if (step_idx + 1) == first_stop:
            tag = "<STOP>"
        elif tr["sent_boundary"][b_idx]:
            tag = "<S>"
        parts.append(f"b{step_idx+1}: {txt}{tag}")
    return " | ".join(parts)


def run_experiment_4(
    cache: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    p4_bundle: Dict[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Experiment 4: Unified Phase 5 v5 Bicameral 8-Beat Closed-Loop Rollout with Real `SimplexFlowBrocaV43`."""
    print("\n=== [Experiment 4] Bicameral 8-Beat Closed-Loop Rollout with Real SimplexFlowBrocaV43 ===", flush=True)
    t0 = time.perf_counter()
    whitener: PureZGodWhitenerV5 = cache["whitener"]
    tr_enc = cache["train"]
    n_train = len(tr_enc["chains"])
    steps = int(args.exp4_steps)
    bsz = min(64, n_train)

    trained_models: Dict[str, Tuple[Phase5V5RightBrain, float, float]] = {}
    for model_tag, cav_prob in (("teacher_forced", 0.0), ("scheduled_cavity_rollout", 0.35)):
        set_seed(args.seed + 40)
        planner = Phase5V5RightBrain(
            d_z=whitener.d_z,
            d_mamba=384,
            cond_dim=384,
            principal_rank=whitener.principal_rank,
            num_modes=4,
            num_macro_layers=2,
            num_micro_layers=2,
            num_flow_layers=3,
            train_ode_steps=3,
            use_fuel_gauge=True,
            flat_single_rate=False,
        ).to(device)
        planner.whitener.load_state_dict(whitener.state_dict())

        opt = torch.optim.AdamW(planner.parameters(), lr=9e-4, weight_decay=1e-2)
        t_tr = time.perf_counter()
        for step in range(1, steps + 1):
            lr = _cosine_lr(step - 1, steps, 9e-4)
            for pg in opt.param_groups:
                pg["lr"] = lr
            idx = torch.randint(0, n_train, (bsz,))
            sub_pool = _slice_lite_pool(tr_enc["kb_pool_lite"], idx, device)
            loss, _ = planner.compute_loss(
                ctx_z_raw=tr_enc["ctx_z_raw"][idx].to(device),
                sent_macro_z_raw=tr_enc["sent_macro_z_raw"][idx].to(device),
                sent_valid=tr_enc["sent_valid"][idx].to(device),
                beat_z_raw=tr_enc["beat_z_raw"][idx].to(device),
                beat_valid=tr_enc["beat_valid"][idx].to(device),
                knowledge_pool=sub_pool,
                beat_target_ids=tr_enc["beat_ids"][idx].to(device),
                beat_target_mask=tr_enc["beat_tok_mask"][idx].to(device),
                scheduled_cavity_rollout_prob=cav_prob,
                vocab_size=p1_bundle["encoder"].vocab_size,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
            opt.step()

        tr_cal = _collect_planner_boundary_probs(planner, tr_enc, device, max_items=240)
        bs_thr, _ = _best_f1_threshold(tr_cal["bs_probs"], tr_cal["bs_tgts"])
        ts_thr, _ = _best_f1_threshold(tr_cal["ts_probs"], tr_cal["ts_tgts"])
        print(
            f"[Exp4 Train | {model_tag}] steps={steps} cav_prob={cav_prob:.2f} "
            f"bs_thr={bs_thr:.2f} ts_thr={ts_thr:.2f} ({time.perf_counter()-t_tr:.1f}s)",
            flush=True,
        )
        trained_models[model_tag] = (planner.eval(), bs_thr, ts_thr)

    prompts_32: List[Dict[str, Any]] = cache["val_prompts_32"]
    prompt_strs = [p["ctx_text"] for p in prompts_32]
    encoder = p1_bundle["encoder"]

    # #040 Permutation invariance audit on real Val prompts
    perm_audit = _audit_selector_permutation_invariance(
        trained_models["scheduled_cavity_rollout"][0], prompt_strs, encoder, tokenizer, device
    )
    print(
        f"[Exp4 #040 Permutation Audit] max_abs_diff={perm_audit['max_abs_diff']:.2e} "
        f"exact_packed_id_match={perm_audit['exact_packed_id_match_rate']*100:.1f}%",
        flush=True,
    )

    conditions = [
        ("tf_latent_direct", "teacher_forced", "latent_direct", False),
        ("tf_p1_reencode", "teacher_forced", "p1_reencode", False),
        ("sched_cavity_p1_reencode_pure_kb", "scheduled_cavity_rollout", "p1_reencode", False),
        ("poisoned_self_append_control", "scheduled_cavity_rollout", "p1_reencode", True),
    ]

    cond_summaries: Dict[str, Any] = {}
    cond_rolls: Dict[str, Dict[str, Any]] = {}
    for cond_name, m_key, fb_mode, poison_self in conditions:
        t_c = time.perf_counter()
        planner_m, bs_thr, ts_thr = trained_models[m_key]
        roll = planner_m.rollout_bicameral_closed_loop(
            prompt_texts=prompt_strs,
            left_brain_bundle=p4_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            max_total_beats=8,
            max_sentences=4,
            max_beats_per_sent=5,
            beat_stop_threshold=bs_thr,
            turn_stop_threshold=ts_thr,
            feedback_mode=fb_mode,
            poison_active_pool_with_self=poison_self,
            force_full_beats=True,
            k_simplex_candidates=2,
            num_rounds=int(p4_bundle["config"].get("num_rounds", 4)),
            ode_steps_per_round=int(p4_bundle["config"].get("ode_steps_per_round", 6)),
            flow_steps=8,
            deterministic_right_brain=False,
            seed=args.seed + 404,
        )
        summ = _summarize_closed_loop_condition(roll, prompts_32)
        summ["rollout_seconds"] = float(time.perf_counter() - t_c)
        cond_summaries[cond_name] = summ
        cond_rolls[cond_name] = roll
        print(
            f"[Exp4 | {cond_name}] RT={summ['mean_rt_cos']:.3f} NonStut={summ['non_stutter']*100:.1f}% "
            f"DistBi={summ['inter_beat_distinct_bigram_ratio']*100:.1f}% "
            f"AdjEcho={summ['adj_beat_echo_rate']*100:.1f}% "
            f"UTF8={summ['utf8_valid_rate']*100:.1f}% EntRec={summ['entity_recall']*100:.1f}% "
            f"Runaway@8={summ['runaway_at_8']*100:.1f}% ({summ['rollout_seconds']:.1f}s)",
            flush=True,
        )

    # Assemble 12 readable 8-beat closed-loop examples (4 QA, 4 Dialogue, 4 Code)
    examples_12: List[Dict[str, Any]] = []
    picked_per_dom = {"qa": 0, "dialogue": 0, "code": 0}
    for idx_p, p_meta in enumerate(prompts_32):
        dom = p_meta["domain"]
        if picked_per_dom.get(dom, 4) >= 4:
            continue
        picked_per_dom[dom] = picked_per_dom.get(dom, 0) + 1
        ex_entry: Dict[str, Any] = {
            "example_idx": len(examples_12) + 1,
            "doc_id": p_meta["doc_id"],
            "domain": dom,
            "prompt": p_meta["ctx_text"],
            "reference_target": p_meta["target_text"],
            "conditions": {},
        }
        for cond_name in cond_rolls:
            r_c = cond_rolls[cond_name]
            ex_entry["conditions"][cond_name] = {
                "natural_turn_text": r_c["natural_texts"][idx_p],
                "full_8beat_text": r_c["full_8beat_texts"][idx_p],
                "first_stop_beat": int(r_c["first_stop_beat"][idx_p]),
                "annotated_8beats": _format_annotated_8beats(r_c, idx_p),
            }
        examples_12.append(ex_entry)
        if len(examples_12) >= 12:
            break

    return {
        "permutation_invariance_audit_040": perm_audit,
        "conditions": cond_summaries,
        "examples_12": examples_12,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 6. Markdown Report Formatter & CLI Entrypoint
# ---------------------------------------------------------------------------


def format_phase5_v5_markdown_report(report: Dict[str, Any]) -> str:
    ms = report["manifold_stats"]
    e1 = report["experiment_1"]["arms"]
    e2 = report["experiment_2"]["arms"]
    e2_sync = report["experiment_2"]["left_brain_simplex_sync"]
    e3 = report["experiment_3"]["arms"]
    e4 = report["experiment_4"]
    perm = e4["permutation_invariance_audit_040"]

    lines: List[str] = [
        "# Phase 5 v5 Pure-`z_god` Bicameral Right-Brain Empirical Exploration Report (`#099`)",
        "",
        f"- **Device**: `{report['device']}` | **Total Elapsed**: `{report['total_elapsed_seconds']:.1f}s`",
        f"- **Frozen Phase 1 v3**: `{report['p1_ckpt']}` | **Frozen Phase 4 v4.3 Left Brain**: `{report['p4_ckpt']}` (`format={report['p4_format']}`)",
        f"- **Corpus**: `{report['corpus_source']}` (`{ms['train_chains']}` train chains / `{ms['train_total_beats']}` beats; `{ms['val_chains']}` unseen val chains / `{ms['val_total_beats']}` beats)",
        f"- **Pure `z_god` Manifold**: `radius={ms['phys_norm_mean']:.2f}`, Participation Ratio `PR={ms['participation_ratio']:.2f}`, Principal-128 Explained Variance `EVR={ms['explained_var_ratio']*100:.1f}%` (`||V_128^T V_128 - I||_max={ms['ortho_max_err']:.2e}`)",
        f"- **Multi-Sentence / Multi-Beat Enrichment**: `S>=2` in `{ms['multi_sent_frac_train']*100:.1f}%` (`mean S={ms['mean_sents_train']:.2f}`), `Beats>=3` in `{ms['multi_beat_3plus_frac_train']*100:.1f}%` (`mean B={ms['mean_beats_train']:.2f}`)",
        "",
        "---",
        "",
        "## Experiment 1: Pure `z_god` Multi-Beat Predictability & Anti-Stagnation (Unseen Val)",
        "",
        "| Arm | Val `raw_cos(GT)` | Val `wht_cos(GT)` | Cross-Doc 64-way `R@1` | Confounded Intra-Doc `R@1` | Copy-Prev Trap Rate | Same-Doc Progression `AUC` | `Fwd > CopyPrev` Win% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in e1.items():
        lines.append(
            f"| `{name}` | `{r['val_raw_cos_gt']:.3f}` | `{r['val_wht_cos_gt']:.3f}` | "
            f"`{r['cross_doc_64way_r1']*100:.1f}%` | `{r['confounded_intra_doc_r1']*100:.1f}%` | "
            f"`{r['copy_prev_trap_rate']*100:.1f}%` | `{r['same_doc_progression_auc']:.3f}` | "
            f"`{r['fwd_gt_copyprev_win_rate']*100:.1f}%` |"
        )

    lines += [
        "",
        "---",
        "",
        "## Experiment 2: Dual-Rate Mamba + Macro-Coverage Semantic Fuel Gauge",
        "",
        "### 2A. Hierarchical Beat & Turn Boundary Stopping (Unseen Val)",
        "",
        "| Arm | `beat_stop_f1` | `exact_beat_count_acc` | `beat_count_mae` | `turn_stop_f1` | `turn_sent_mae` | `runaway_rate` | `macro_micro_coherence_cos` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in e2.items():
        lines.append(
            f"| `{name}` | `{r['beat_stop_f1']:.3f}` | `{r['exact_beat_count_acc']*100:.1f}%` | "
            f"`{r['beat_count_mae']:.2f}` | `{r['turn_stop_f1']:.3f}` | `{r['turn_sent_mae']:.2f}` | "
            f"`{r['runaway_rate']*100:.1f}%` | `{r['macro_micro_coherence_cos']:.3f}` |"
        )

    lines += [
        "",
        "### 2B. Real `SimplexFlowBrocaV43` Multi-Beat Dual-Track Synchronization Check (64 Unseen Val Multi-Beat Items)",
        "",
        "| Left-Brain Conditioning Mode | `CharAcc` | `BigramF1` | `OrderRet` | `RT z_god (raw/wht)` | `EntityRecall` | `NonStut` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in e2_sync.items():
        lines.append(
            f"| `{name}` | `{r['char_acc']*100:.1f}%` | `{r['bigram_f1']:.3f}` | "
            f"`{r['order_retention']:.3f}` | `{r['rt_zgod_cos_raw']:.3f}/{r['rt_zgod_cos_wht']:.3f}` | "
            f"`{r['entity_recall']*100:.1f}%` | `{r['non_stutter']*100:.1f}%` |"
        )

    lines += [
        "",
        "---",
        "",
        "## Experiment 3: Spherical & Principal-128 Generative Flow Heads A/B (Identical Mamba Trunk & Budget)",
        "",
        "| Generative Head Arm | `pre_proj_wht_rms` | `pre_proj_phys_norm` | `manifold_nn_raw_cos` | `top1_raw_cos` | `best_of_4_raw_cos` | `top1_wht_cos` | `funnel_hit_075` | `funnel_hit_080` | `k4_pairwise_raw_cos` | `mode_entropy` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in e3.items():
        lines.append(
            f"| `{name}` | `{r['pre_proj_wht_rms']:.4f}` | `{r['pre_proj_phys_norm']:.2f}` | "
            f"`{r['manifold_nn_raw_cos']:.3f}` | `{r['top1_raw_cos']:.3f}` | `{r['best_of_4_raw_cos']:.3f}` | "
            f"`{r['top1_wht_cos']:.3f}` | `{r['funnel_hit_075']*100:.1f}%` | `{r['funnel_hit_080']*100:.1f}%` | "
            f"`{r['k4_pairwise_raw_cos']:.3f}` | `{r['mode_entropy']:.3f}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## Experiment 4: Full Bicameral 8-Beat Closed-Loop Rollout with Real `SimplexFlowBrocaV43`",
        "",
        f"- **Graveyard `#040` Candidate Permutation Invariance Audit (`{perm['n_prompts']}` prompts x `{perm['n_permutation_trials']}` random shuffles)**: "
        f"`max_abs_diff = {perm['max_abs_diff']:.2e}`, `exact_packed_id_match_rate = {perm['exact_packed_id_match_rate']*100:.1f}%`",
        "",
        "### 4A. Overall 8-Beat Closed-Loop Metrics (32 Unseen Val QA / Dialogue / Code Prompts)",
        "",
        "| Closed-Loop Condition | `Mean RT z_god` | `NonStut` | `DistinctBigram%` | `AdjBeatEcho%` | `UTF-8 Valid%` | `EntityRecall` | `Runaway@8` | `MeanStopBeat` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in e4["conditions"].items():
        lines.append(
            f"| `{name}` | `{r['mean_rt_cos']:.3f}` | `{r['non_stutter']*100:.1f}%` | "
            f"`{r['inter_beat_distinct_bigram_ratio']*100:.1f}%` | `{r['adj_beat_echo_rate']*100:.1f}%` | "
            f"`{r['utf8_valid_rate']*100:.1f}%` | `{r['entity_recall']*100:.1f}%` | "
            f"`{r['runaway_at_8']*100:.1f}%` | `{r['mean_stop_beat']:.2f}` |"
        )

    lines += [
        "",
        "### 4B. Beat-by-Beat (`k = 1..8`) Closed-Loop Trajectory Telemetry (`sched_cavity_p1_reencode_pure_kb` vs Controls)",
        "",
        "| Beat `k` | `PureKB RT` | `TF-P1 RT` | `PureKB Echo%` | `TF-P1 Echo%` | `PoisonedSelf Echo%` | `PureKB TopicCos(ctx)` |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    b_pure = e4["conditions"]["sched_cavity_p1_reencode_pure_kb"]["beat_by_beat"]
    b_tf = e4["conditions"]["tf_p1_reencode"]["beat_by_beat"]
    b_pois = e4["conditions"]["poisoned_self_append_control"]["beat_by_beat"]
    for k_i in range(len(b_pure)):
        lines.append(
            f"| `{k_i+1}` | `{b_pure[k_i]['mean_rt_cos']:.3f}` | `{b_tf[k_i]['mean_rt_cos']:.3f}` | "
            f"`{b_pure[k_i]['adj_beat_echo_rate']*100:.1f}%` | `{b_tf[k_i]['adj_beat_echo_rate']*100:.1f}%` | "
            f"`{b_pois[k_i]['adj_beat_echo_rate']*100:.1f}%` | `{b_pure[k_i]['mean_cos_vs_ctx']:.3f}` |"
        )

    lines += [
        "",
        "### 4C. 12 Readable 8-Beat Closed-Loop Generated Examples (QA, Dialogue, Code)",
        "",
    ]
    for ex in e4["examples_12"]:
        p_clean = ex["prompt"].replace("\n", " / ")
        ref_clean = ex["reference_target"].replace("\n", " / ")
        c_pure = ex["conditions"]["sched_cavity_p1_reencode_pure_kb"]
        c_tf = ex["conditions"]["tf_p1_reencode"]
        c_pois = ex["conditions"]["poisoned_self_append_control"]
        lines.append(f"#### Example #{ex['example_idx']} (`{ex['domain']}` | `{ex['doc_id']}`)")
        lines.append(f"- **Prompt**: `{p_clean}`")
        lines.append(f"- **Reference Target**: `{ref_clean}`")
        lines.append(f"- **`sched_cavity_p1_reencode_pure_kb` (Natural Turn, stop@b{c_pure['first_stop_beat']})**: `{c_pure['natural_turn_text'].replace(chr(10), ' ')}`")
        lines.append(f"  - *8-Beat Trace*: `{c_pure['annotated_8beats']}`")
        lines.append(f"- **`tf_p1_reencode` (8-Beat Trace)**: `{c_tf['annotated_8beats']}`")
        lines.append(f"- **`poisoned_self_append_control` (8-Beat Trace)**: `{c_pois['annotated_8beats']}`")
        lines.append("")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 5 v5 Pure-z_god Bicameral Right-Brain 4-Experiment Exploration Suite (#099)"
    )
    p.add_argument("--p1_ckpt", type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")
    p.add_argument(
        "--p4_ckpt",
        type=str,
        default="checkpoints/p4_v43_50k/phase4_v43_v43_simplex_flow.pt",
    )
    p.add_argument("--corpus_path", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="evals/results_phase5_v5_exploration")
    p.add_argument("--train_docs", type=int, default=2400)
    p.add_argument("--val_docs", type=int, default=400)
    p.add_argument("--exp1_steps", type=int, default=550)
    p.add_argument("--exp2_steps", type=int, default=550)
    p.add_argument("--exp3_steps", type=int, default=700)
    p.add_argument("--exp4_steps", type=int, default=650)
    p.add_argument("--exp4_prompts", type=int, default=32)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    t_start = time.perf_counter()
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[Phase 5 v5 Verifier] device={device} seed={args.seed} out_dir={args.out_dir}", flush=True)
    tokenizer = CharTokenizer()
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    p4_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

    cache = build_hierarchical_pure_zgod_cache(args, p1_bundle, p4_bundle, tokenizer, device)

    exp1 = run_experiment_1(cache, args, device)
    exp2, best_dual_planner = run_experiment_2(cache, p1_bundle, p4_bundle, tokenizer, args, device)
    exp3 = run_experiment_3(cache, best_dual_planner, args, device)
    exp4 = run_experiment_4(cache, p1_bundle, p4_bundle, tokenizer, args, device)

    total_elapsed = float(time.perf_counter() - t_start)
    report: Dict[str, Any] = {
        "task": "explore_phase5_v5_pure_zgod_right_brain_099",
        "device": str(device),
        "p1_ckpt": args.p1_ckpt,
        "p4_ckpt": args.p4_ckpt,
        "p4_format": p4_bundle["format"],
        "corpus_source": cache["corpus_source"],
        "args": vars(args),
        "manifold_stats": cache["manifold_stats"],
        "experiment_1": exp1,
        "experiment_2": exp2,
        "experiment_3": exp3,
        "experiment_4": exp4,
        "total_elapsed_seconds": total_elapsed,
    }

    json_path = os.path.join(args.out_dir, "phase5_v5_exploration_report.json")
    md_path = os.path.join(args.out_dir, "phase5_v5_exploration_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(format_phase5_v5_markdown_report(report))

    print(
        f"\n[Phase 5 v5 Complete] Total elapsed {total_elapsed:.1f}s\n"
        f"  JSON: {json_path}\n"
        f"  MD:   {md_path}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
