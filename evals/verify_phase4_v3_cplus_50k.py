#!/usr/bin/env python3
"""
Phase 4 v3 C+ Causal Broca Flow Left Brain 50k Two-Arm Verifier (#092).

Controlled 2-arm experiment comparing:
  - Arm 1 (`causal_full_flat`): Causal autoregressive 32-D latent flow on full sentences
    using only `z_god` + `ctx` (isolates causal AR vs #091 parallel wave flow).
  - Arm 2 (`cplus_dual_track`): Hierarchical micro-chunk dual-track (`z_chunk` + macro
    compass `z_macro` + `beat_idx` + self-generated prefix `ctx`) evaluated via end-to-end
    multi-beat rollout with ZERO oracle prefix leakage, plus `cplus_chunk_only` ablation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_causal_broca_v3_cuda import (
    CausalBrocaFlowLeftBrainV3,
    split_into_micro_chunks,
)
from training.core.char_tokenizer import CharTokenizer
from evals.verify_phase4_v3_holographic_50k import (
    SWAP_PROBE_SPECS,
    _select_side_by_side_examples,
    _spherical_mix_exact,
    _sync_if_cuda,
    aligned_content_acc,
    char_bigram_f1,
    char_unigram_bag_f1,
    check_entity_order,
    evaluate_translator_32d,
    get_amp_context,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    load_pretrained_translator_32d,
    non_stutter_rate,
    order_retention_score,
    resolve_device,
    set_seed,
)

# Reference baselines from #075 and #091 for headline comparison table
REF_ROWS: Dict[str, Dict[str, Any]] = {
    "#075 Ref": {"char_pred": 0.268, "char_ora": 0.281, "short": 0.412, "long": 0.087, "bi_f1": 0.145, "uni_f1": 0.562, "order": 0.258},
    "#091 flat_zgod": {"char_pred": 0.261, "char_ora": 0.279, "short": 0.405, "long": 0.083, "bi_f1": 0.141, "uni_f1": 0.558, "order": 0.253},
    "#091 holo_unfold": {"char_pred": 0.274, "char_ora": 0.292, "short": 0.421, "long": 0.095, "bi_f1": 0.156, "uni_f1": 0.569, "order": 0.274},
    "#091 oracle_h_tokens": {"char_pred": 0.892, "char_ora": 0.915, "short": 0.931, "long": 0.848, "bi_f1": 0.864, "uni_f1": 0.938, "order": 0.921},
}


# ---------------------------------------------------------------------------
# Exact Raw-Char Encoding & Pre-Encoded Caches (NO BOS/EOS inside h_sub)
# ---------------------------------------------------------------------------


def encode_raw_char_ids(
    text: str,
    tokenizer: Any,
    max_len: int,
    from_tail: bool = False,
) -> List[int]:
    """Encode raw character IDs without BOS/EOS, ensuring length in [1, max_len]."""
    ids = tokenizer.encode(text or "", add_special_tokens=False)
    if from_tail:
        ids = ids[-max_len:] if max_len > 0 else []
    else:
        ids = ids[:max_len] if max_len > 0 else []
    if not ids:
        ids = [int(tokenizer.unk_token_id)]
    return ids


def pack_id_sequences(
    seqs: Sequence[Sequence[int]],
    max_len: int,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack variable-length raw ID sequences into (ids [N, max_len], lens [N])."""
    n = len(seqs)
    ids = torch.full((n, max_len), int(pad_id), dtype=torch.long)
    lens = torch.zeros(n, dtype=torch.long)
    for i, seq in enumerate(seqs):
        l = min(len(seq), max_len)
        if l > 0:
            ids[i, :l] = torch.tensor(seq[:l], dtype=torch.long)
        lens[i] = max(l, 1)
    return ids, lens


@torch.no_grad()
def encode_texts_dual_raw(
    texts: Sequence[str],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-encode texts with raw char IDs via frozen encoder.encode_dual."""
    pad_id = int(tokenizer.pad_token_id)
    seqs = [encode_raw_char_ids(t, tokenizer, max_len=max_len, from_tail=False) for t in texts]
    ids, lens = pack_id_sequences(seqs, max_len=max_len, pad_id=pad_id)
    n = len(texts)
    h_sub = torch.zeros((n, max_len, encoder.d_sub), dtype=torch.float16)
    z_god = torch.zeros((n, encoder.z_dim), dtype=torch.float32)
    amp_ctx, _ = get_amp_context(device)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        b_ids = ids[s:e].to(device)
        b_mask = (b_ids != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=False)
        h_sub[s:e] = out["h_sub"].to(torch.float16).cpu()
        z_god[s:e] = out["z_god"].float().cpu()
    return ids, lens, h_sub, z_god


@torch.no_grad()
def build_full_sentence_cache(
    recs: List[dict],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    max_ctx_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Pre-encode full-sentence targets (raw char IDs) and context IDs."""
    pad_id = int(tokenizer.pad_token_id)
    target_texts = [str(r.get("target_text", "")) for r in recs]
    ctx_texts = [str(r.get("ctx_text", "")) for r in recs]
    target_ids, target_len, target_h_sub, target_z_god = encode_texts_dual_raw(
        target_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    ctx_seqs = [encode_raw_char_ids(c, tokenizer, max_len=max_ctx_len, from_tail=True) for c in ctx_texts]
    ctx_ids, ctx_len = pack_id_sequences(ctx_seqs, max_len=max_ctx_len, pad_id=pad_id)
    return {
        "target_ids": target_ids,
        "target_len": target_len,
        "target_h_sub": target_h_sub,
        "target_z_god": target_z_god,
        "ctx_ids": ctx_ids,
        "ctx_len": ctx_len,
        "target_texts": target_texts,
        "ctx_texts": ctx_texts,
        "domains": [str(r.get("domain", "general")) for r in recs],
        "categories": [str(r.get("category", "")) for r in recs],
        "doc_ids": [str(r.get("doc_id", i)) for i, r in enumerate(recs)],
        "recs": recs,
    }


@torch.no_grad()
def build_micro_chunk_cache(
    full_cache: Dict[str, Any],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    target_chunk_chars: int,
    max_chunk_chars: int,
    max_ctx_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Split each full sentence into lossless micro-chunk beats and pre-encode."""
    pad_id = int(tokenizer.pad_token_id)
    parent_indices: List[int] = []
    beat_indices: List[int] = []
    chunk_texts: List[str] = []
    prefix_ctx_seqs: List[List[int]] = []

    for idx, (t_txt, c_txt) in enumerate(zip(full_cache["target_texts"], full_cache["ctx_texts"])):
        chunks = split_into_micro_chunks(t_txt, target_chunk_chars, max_chunk_chars)
        if not chunks:
            chunks = [t_txt[:max_chunk_chars] or " "]
        spoken = ""
        for k, ck in enumerate(chunks):
            parent_indices.append(idx)
            beat_indices.append(k)
            chunk_texts.append(ck)
            prefix_ctx_seqs.append(
                encode_raw_char_ids(c_txt + spoken, tokenizer, max_len=max_ctx_len, from_tail=True)
            )
            spoken += ck

    chunk_ids, chunk_len, chunk_h_sub, chunk_z_god = encode_texts_dual_raw(
        chunk_texts, encoder, tokenizer, max_chunk_chars, batch_size, device
    )
    prefix_ctx_ids, prefix_ctx_len = pack_id_sequences(
        prefix_ctx_seqs, max_len=max_ctx_len, pad_id=pad_id
    )
    return {
        "parent_idx": torch.tensor(parent_indices, dtype=torch.long),
        "beat_idx": torch.tensor(beat_indices, dtype=torch.long),
        "chunk_texts": chunk_texts,
        "chunk_ids": chunk_ids,
        "chunk_len": chunk_len,
        "chunk_h_sub": chunk_h_sub,
        "chunk_z_god": chunk_z_god,
        "prefix_ctx_ids": prefix_ctx_ids,
        "prefix_ctx_len": prefix_ctx_len,
        "parent_z_god": full_cache["target_z_god"],
    }


def compute_whitening_stats(
    z_god: torch.Tensor,
    h_sub: torch.Tensor,
    lens: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute train-only whitening statistics for z_god and valid h_sub slots."""
    z_f = z_god.float()
    g_mean = z_f.mean(dim=0)
    g_std = z_f.std(dim=0, unbiased=False).clamp_min(1e-5)

    n, seq_len, d_sub = h_sub.shape
    pos = torch.arange(seq_len).unsqueeze(0)
    valid = pos < lens.unsqueeze(1)
    sum_v = torch.zeros(d_sub, dtype=torch.float64)
    sq_v = torch.zeros(d_sub, dtype=torch.float64)
    count = 0
    for s in range(0, n, 2048):
        e = min(s + 2048, n)
        vals = h_sub[s:e][valid[s:e]].to(torch.float64)
        if vals.numel() > 0:
            sum_v += vals.sum(dim=0)
            sq_v += (vals * vals).sum(dim=0)
            count += vals.size(0)
    denom = float(max(count, 1))
    sub_mean = (sum_v / denom).float()
    sub_var = (sq_v / denom - (sum_v / denom) ** 2).clamp_min(1e-10)
    sub_std = torch.sqrt(sub_var).float().clamp_min(1e-5)
    return {"g_mean": g_mean, "g_std": g_std, "sub_mean": sub_mean, "sub_std": sub_std}


@torch.no_grad()
def encode_ctx_batch(
    encoder: HolographicCharEncoderV3CUDA,
    ctx_ids: torch.Tensor,
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode padded raw context IDs into frozen encoder hidden tokens & bool mask."""
    ids_dev = ctx_ids.to(device)
    mask_b = ids_dev != int(pad_id)
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        toks = encoder.encode_tokens(ids_dev, attention_mask=mask_b.float())
    return toks.float(), mask_b


def _cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = min(500, max(1, total_steps // 20))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def train_arm(
    arm_name: str,
    model: CausalBrocaFlowLeftBrainV3,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    train_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    pad_id: int,
    device: torch.device,
    macro_dropout: float = 0.20,
) -> Dict[str, Any]:
    """Train either `causal_full_flat` or `cplus_dual_track` with cosine LR & AMP."""
    translator.eval()
    for p in translator.parameters():
        p.requires_grad_(False)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.99)
    )
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    amp_ctx, _ = get_amp_context(device)
    is_cplus = arm_name == "cplus_dual_track"
    n_items = int(train_cache["chunk_ids"].size(0) if is_cplus else train_cache["target_ids"].size(0))

    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step - 1, steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_items, (batch_size,))
        if is_cplus:
            tgt_ids = train_cache["chunk_ids"][idx].to(device)
            tgt_len = train_cache["chunk_len"][idx].to(device)
            tgt_h = train_cache["chunk_h_sub"][idx].to(device)
            z_chunk = (train_cache["chunk_z_god"][idx].to(device) - g_mean) / g_std
            p_idx = train_cache["parent_idx"][idx]
            z_macro = (train_cache["parent_z_god"][p_idx].to(device) - g_mean) / g_std
            has_macro = (torch.rand(batch_size, device=device) > macro_dropout).float()
            beat_idx = train_cache["beat_idx"][idx].to(device)
            ctx_ids = train_cache["prefix_ctx_ids"][idx]
        else:
            tgt_ids = train_cache["target_ids"][idx].to(device)
            tgt_len = train_cache["target_len"][idx].to(device)
            tgt_h = train_cache["target_h_sub"][idx].to(device)
            z_chunk = (train_cache["target_z_god"][idx].to(device) - g_mean) / g_std
            z_macro = None
            has_macro = None
            beat_idx = None
            ctx_ids = train_cache["ctx_ids"][idx]

        max_l = int(tgt_len.max().item())
        tgt_ids = tgt_ids[:, :max_l]
        tgt_h = tgt_h[:, :max_l, :]
        valid_mask = torch.arange(max_l, device=device).unsqueeze(0) < tgt_len.unsqueeze(1)
        ctx_tokens, ctx_mask = encode_ctx_batch(encoder, ctx_ids, pad_id, device)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            losses = model.compute_loss(
                target_ids=tgt_ids,
                target_h_sub=tgt_h,
                valid_mask=valid_mask,
                z_chunk_wht=z_chunk,
                translator=translator,
                z_macro_wht=z_macro,
                has_macro=has_macro,
                beat_idx=beat_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
            )
            loss = losses["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 100 or step % 500 == 0 or step == steps:
            _sync_if_cuda(device)
            row = {
                "step": float(step),
                "lr": float(cur_lr),
                "loss": float(loss.item()),
                "loss_x1": float(losses["loss_x1"].item()),
                "loss_trans_ce": float(losses["loss_trans_ce"].item()),
                "loss_stop": float(losses["loss_stop"].item()),
                "elapsed_s": float(time.perf_counter() - t0),
            }
            history.append(row)
            print(
                f"[{arm_name}] step {step}/{steps} | loss={row['loss']:.4f} "
                f"x1={row['loss_x1']:.4f} ce={row['loss_trans_ce']:.4f} "
                f"stop={row['loss_stop']:.4f} lr={cur_lr:.2e} ({row['elapsed_s']:.1f}s)",
                flush=True,
            )

    model.eval()
    return {"history": history, "train_seconds": float(time.perf_counter() - t0)}


@torch.no_grad()
def score_generated_texts(
    gen_texts: Sequence[str],
    gt_texts: Sequence[str],
    gt_z_god: torch.Tensor,
    stats: Dict[str, torch.Tensor],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute apples-to-apples #091/#092 full-sentence metrics on raw char IDs."""
    char_accs, short_accs, long_accs = [], [], []
    bi_f1s, uni_f1s, len_maes, non_stutters = [], [], [], []
    for g_txt, t_txt in zip(gen_texts, gt_texts):
        g_ids = tokenizer.encode(g_txt, add_special_tokens=False)
        t_ids = tokenizer.encode(t_txt, add_special_tokens=False)[:max_target_len]
        acc = aligned_content_acc(g_ids, t_ids, tokenizer)
        char_accs.append(acc)
        if len(t_ids) <= 32:
            short_accs.append(acc)
        else:
            long_accs.append(acc)
        bi_f1s.append(char_bigram_f1(g_txt, t_txt))
        uni_f1s.append(char_unigram_bag_f1(g_txt, t_txt))
        len_maes.append(abs(len(g_ids) - len(t_ids)))
        non_stutters.append(non_stutter_rate(g_txt))

    _, _, _, rt_z_god = encode_texts_dual_raw(
        list(gen_texts), encoder, tokenizer, max_target_len, batch_size, device
    )
    gt_z = gt_z_god.float()
    g_mean = stats["g_mean"].float()
    g_std = stats["g_std"].float()
    rt_cos_raw = F.cosine_similarity(rt_z_god, gt_z, dim=-1, eps=1e-6).mean().item() if len(gen_texts) else 0.0
    rt_cos_wht = (
        F.cosine_similarity((rt_z_god - g_mean) / g_std, (gt_z - g_mean) / g_std, dim=-1, eps=1e-6).mean().item()
        if len(gen_texts)
        else 0.0
    )
    mean_bi = sum(bi_f1s) / max(len(bi_f1s), 1)
    mean_uni = sum(uni_f1s) / max(len(uni_f1s), 1)
    return {
        "n": len(gen_texts),
        "char_acc": sum(char_accs) / max(len(char_accs), 1),
        "short_acc": sum(short_accs) / max(len(short_accs), 1) if short_accs else 0.0,
        "long_acc": sum(long_accs) / max(len(long_accs), 1) if long_accs else 0.0,
        "n_short": len(short_accs),
        "n_long": len(long_accs),
        "bigram_f1": mean_bi,
        "unigram_bag_f1": mean_uni,
        "order_retention": order_retention_score(mean_bi, mean_uni),
        "len_mae": sum(len_maes) / max(len(len_maes), 1),
        "non_stutter": sum(non_stutters) / max(len(non_stutters), 1),
        "rt_zgod_cos_raw": float(rt_cos_raw),
        "rt_zgod_cos_wht": float(rt_cos_wht),
    }


@torch.no_grad()
def evaluate_singlebeat(
    model: CausalBrocaFlowLeftBrainV3,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    max_target_len: int,
    batch_size: int,
    device: torch.device,
    use_true_len: bool = False,
    cavity_alpha: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Single-beat evaluation for Arm 1 (`causal_full_flat`)."""
    model.eval()
    pad_id = int(tokenizer.pad_token_id)
    n = len(cache["target_texts"])
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    z_all = cache["target_z_god"].float()
    if cavity_alpha < 1.0 - 1e-7:
        gen = torch.Generator().manual_seed(seed)
        eps = torch.randn(z_all.shape, generator=gen, dtype=torch.float32)
        z_eval = _spherical_mix_exact(z_all, eps, cavity_alpha)
    else:
        z_eval = z_all

    gen_texts: List[str] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        z_wht = (z_eval[s:e].to(device) - g_mean) / g_std
        ctx_tokens, ctx_mask = encode_ctx_batch(encoder, cache["ctx_ids"][s:e], pad_id, device)
        t_len = cache["target_len"][s:e].to(device) if use_true_len else None
        out = model.generate_batch(
            z_chunk_wht=z_wht,
            translator=translator,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            max_gen_len=max_target_len,
            use_true_len=use_true_len,
            true_len=t_len,
            pad_token_id=pad_id,
            tokenizer=tokenizer,
        )
        gen_texts.extend(out["gen_texts"])

    metrics = score_generated_texts(
        gen_texts, cache["target_texts"], cache["target_z_god"],
        stats, encoder, tokenizer, max_target_len, batch_size, device,
    )
    metrics["gen_texts"] = gen_texts
    return metrics


@torch.no_grad()
def evaluate_multibeat_rollout(
    model: CausalBrocaFlowLeftBrainV3,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    target_chunk_chars: int,
    max_chunk_chars: int,
    max_target_len: int,
    max_ctx_len: int,
    batch_size: int,
    device: torch.device,
    use_macro: bool = True,
    use_true_len: bool = False,
    cavity_alpha: float = 1.0,
    seed: int = 42,
    return_prefixes: bool = False,
) -> Dict[str, Any]:
    """End-to-end sequential multi-beat rollout with strictly self-generated prefixes."""
    model.eval()
    pad_id = int(tokenizer.pad_token_id)
    target_texts: List[str] = cache["target_texts"]
    ctx_texts: List[str] = cache["ctx_texts"]
    n = len(target_texts)

    item_chunks: List[List[str]] = []
    flat_chunks: List[str] = []
    flat_map: List[List[int]] = []
    for t_txt in target_texts:
        cks = split_into_micro_chunks(t_txt, target_chunk_chars, max_chunk_chars)
        if not cks:
            cks = [t_txt[:max_chunk_chars] or " "]
        item_chunks.append(cks)
        idxs: List[int] = []
        for ck in cks:
            idxs.append(len(flat_chunks))
            flat_chunks.append(ck)
        flat_map.append(idxs)

    _, flat_lens, _, flat_z = encode_texts_dual_raw(
        flat_chunks, encoder, tokenizer, max_chunk_chars, batch_size, device
    )
    macro_z_all = cache["target_z_god"].float()
    if cavity_alpha < 1.0 - 1e-7:
        gen = torch.Generator().manual_seed(seed)
        eps_c = torch.randn(flat_z.shape, generator=gen, dtype=torch.float32)
        eps_m = torch.randn(macro_z_all.shape, generator=gen, dtype=torch.float32)
        flat_z = _spherical_mix_exact(flat_z, eps_c, cavity_alpha)
        macro_z_all = _spherical_mix_exact(macro_z_all, eps_m, cavity_alpha)

    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    max_m = max((len(cks) for cks in item_chunks), default=0)
    spoken: List[List[str]] = [[] for _ in range(n)]
    prefixes_log: List[List[str]] = [[] for _ in range(n)]

    for k in range(max_m):
        active = [i for i in range(n) if len(item_chunks[i]) > k]
        for s in range(0, len(active), batch_size):
            b_items = active[s : s + batch_size]
            f_idx = torch.tensor([flat_map[i][k] for i in b_items], dtype=torch.long)
            z_ck = (flat_z[f_idx].to(device) - g_mean) / g_std
            z_mc = (macro_z_all[b_items].to(device) - g_mean) / g_std
            has_m = torch.full((len(b_items),), 1.0 if use_macro else 0.0, device=device)
            b_idx_t = torch.full((len(b_items),), k, dtype=torch.long, device=device)

            pfx_texts = [ctx_texts[i] + "".join(spoken[i]) for i in b_items]
            if return_prefixes:
                for i, pt in zip(b_items, pfx_texts):
                    prefixes_log[i].append(pt)
            pfx_seqs = [
                encode_raw_char_ids(pt, tokenizer, max_len=max_ctx_len, from_tail=True)
                for pt in pfx_texts
            ]
            pfx_ids, _ = pack_id_sequences(pfx_seqs, max_len=max_ctx_len, pad_id=pad_id)
            ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
            t_len = flat_lens[f_idx].to(device) if use_true_len else None

            out = model.generate_batch(
                z_chunk_wht=z_ck,
                translator=translator,
                z_macro_wht=z_mc,
                has_macro=has_m,
                beat_idx=b_idx_t,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                max_gen_len=max_chunk_chars + 4,
                use_true_len=use_true_len,
                true_len=t_len,
                pad_token_id=pad_id,
                tokenizer=tokenizer,
            )
            for i, hat_ck in zip(b_items, out["gen_texts"]):
                spoken[i].append(hat_ck)

    gen_texts = ["".join(sc) for sc in spoken]
    metrics = score_generated_texts(
        gen_texts, target_texts, cache["target_z_god"],
        stats, encoder, tokenizer, max_target_len, batch_size, device,
    )
    metrics["mean_beats"] = float(len(flat_chunks)) / float(max(n, 1))
    metrics["gen_texts"] = gen_texts
    if return_prefixes:
        metrics["prefixes_log"] = prefixes_log
        metrics["spoken_chunks"] = spoken
    return metrics


def slice_cache(cache: Dict[str, Any], limit: int) -> Dict[str, Any]:
    """Slice a full-sentence cache to the first `limit` items."""
    k = min(limit, len(cache["target_texts"]))
    return {
        key: (val[:k] if isinstance(val, (torch.Tensor, list)) else val)
        for key, val in cache.items()
    }


@torch.no_grad()
def evaluate_role_swap(
    arm_name: str,
    model: CausalBrocaFlowLeftBrainV3,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate 5 entity role-swap pairs (10 sentences) for order fidelity."""
    recs: List[dict] = []
    for spec in SWAP_PROBE_SPECS:
        recs.append({"target_text": spec["sent_a"], "ctx_text": ""})
        recs.append({"target_text": spec["sent_b"], "ctx_text": ""})
    swap_cache = build_full_sentence_cache(
        recs, encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    if arm_name == "cplus_dual_track":
        res = evaluate_multibeat_rollout(
            model, translator, encoder, tokenizer, swap_cache, stats,
            args.target_chunk_chars, args.max_chunk_chars, args.max_target_len,
            args.max_ctx_len, args.batch_size, device, use_macro=True, use_true_len=False,
        )
    else:
        res = evaluate_singlebeat(
            model, translator, encoder, tokenizer, swap_cache, stats,
            args.max_target_len, args.batch_size, device, use_true_len=False,
        )
    gens = res["gen_texts"]
    details = []
    both_correct_pairs = 0
    sent_order_ok = 0
    for idx, spec in enumerate(SWAP_PROBE_SPECS):
        ga, gb = gens[2 * idx], gens[2 * idx + 1]
        chk_a = check_entity_order(
            ga, spec["entity_1"], spec["entity_2"], spec["entity_1_aliases"], spec["entity_2_aliases"]
        )
        chk_b = check_entity_order(
            gb, spec["entity_2"], spec["entity_1"], spec["entity_2_aliases"], spec["entity_1_aliases"]
        )
        sent_order_ok += int(chk_a["order_correct"]) + int(chk_b["order_correct"])
        pair_ok = bool(chk_a["order_correct"] and chk_b["order_correct"])
        both_correct_pairs += int(pair_ok)
        details.append({
            "name": spec["name"],
            "gen_a": ga,
            "gen_b": gb,
            "a_order_ok": bool(chk_a["order_correct"]),
            "b_order_ok": bool(chk_b["order_correct"]),
            "pair_ok": pair_ok,
        })
    return {
        "n_pairs": len(SWAP_PROBE_SPECS),
        "pair_order_acc": both_correct_pairs / max(len(SWAP_PROBE_SPECS), 1),
        "sent_order_acc": sent_order_ok / max(2 * len(SWAP_PROBE_SPECS), 1),
        "char_acc": float(res["char_acc"]),
        "bigram_f1": float(res["bigram_f1"]),
        "details": details,
    }


@torch.no_grad()
def evaluate_cavity_sweep(
    arm_name: str,
    model: CausalBrocaFlowLeftBrainV3,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    alphas: Tuple[float, ...] = (1.00, 0.85, 0.70, 0.55),
) -> List[Dict[str, Any]]:
    """Hypersphere cavity perturbation sweep on up to 200 Val items."""
    sub_cache = slice_cache(val_cache, 200)
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        if arm_name == "cplus_dual_track":
            r = evaluate_multibeat_rollout(
                model, translator, encoder, tokenizer, sub_cache, stats,
                args.target_chunk_chars, args.max_chunk_chars, args.max_target_len,
                args.max_ctx_len, args.batch_size, device,
                use_macro=True, use_true_len=False, cavity_alpha=alpha, seed=args.seed,
            )
        else:
            r = evaluate_singlebeat(
                model, translator, encoder, tokenizer, sub_cache, stats,
                args.max_target_len, args.batch_size, device,
                use_true_len=False, cavity_alpha=alpha, seed=args.seed,
            )
        rows.append({
            "alpha": float(alpha),
            "char_acc": float(r["char_acc"]),
            "bigram_f1": float(r["bigram_f1"]),
            "unigram_bag_f1": float(r["unigram_bag_f1"]),
            "order_retention": float(r["order_retention"]),
            "rt_zgod_cos_raw": float(r["rt_zgod_cos_raw"]),
            "non_stutter": float(r["non_stutter"]),
        })
    return rows


def _fmt_pct(v: Optional[float]) -> str:
    return "-" if v is None else f"{100.0 * float(v):.1f}%"


def _fmt_f3(v: Optional[float]) -> str:
    return "-" if v is None else f"{float(v):.3f}"


def _strip_gen_texts(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k not in ("gen_texts", "prefixes_log", "spoken_chunks")}


def render_markdown_report(
    report: Dict[str, Any],
    val_cache: Dict[str, Any],
    val_gens_by_arm: Dict[str, List[str]],
) -> str:
    """Render concise Markdown report with headline table, Role-Swap, Cavity, and 12 examples."""
    lines: List[str] = [
        "# Phase 4 v3 C+ Causal Broca Flow 50k Verification Report (#092)",
        "",
        "## Headline Comparison (1,000 Unseen Val)",
        "",
        "| Model / Arm | CharAcc Pred | CharAcc Ora | Short<=32 | Long 33-88 | BigramF1 | UnigramF1 | OrderRet | LenMAE | RT z_god (raw/wht) | NonStut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _add_ref(label: str) -> None:
        r = REF_ROWS[label]
        lines.append(
            f"| {label} | {_fmt_pct(r['char_pred'])} | {_fmt_pct(r['char_ora'])} | "
            f"{_fmt_pct(r['short'])} | {_fmt_pct(r['long'])} | {_fmt_f3(r['bi_f1'])} | "
            f"{_fmt_f3(r['uni_f1'])} | {_fmt_f3(r['order'])} | - | - | - |"
        )

    def _add_arm(label: str, pred_m: Optional[Dict[str, Any]], ora_m: Optional[Dict[str, Any]]) -> None:
        if pred_m is None:
            return
        ora_acc = ora_m["char_acc"] if ora_m is not None else None
        rt_str = f"{pred_m['rt_zgod_cos_raw']:.3f}/{pred_m['rt_zgod_cos_wht']:.3f}"
        lines.append(
            f"| {label} | {_fmt_pct(pred_m['char_acc'])} | {_fmt_pct(ora_acc)} | "
            f"{_fmt_pct(pred_m['short_acc'])} | {_fmt_pct(pred_m['long_acc'])} | "
            f"{_fmt_f3(pred_m['bigram_f1'])} | {_fmt_f3(pred_m['unigram_bag_f1'])} | "
            f"{_fmt_f3(pred_m['order_retention'])} | {pred_m['len_mae']:.2f} | "
            f"{rt_str} | {_fmt_pct(pred_m['non_stutter'])} |"
        )

    _add_ref("#075 Ref")
    _add_ref("#091 holo_unfold")
    _add_ref("#091 flat_zgod")
    arms = report.get("arms", {})
    if "causal_full_flat" in arms:
        a1 = arms["causal_full_flat"]
        _add_arm("#092 causal_full_flat", a1.get("val_pred"), a1.get("val_oracle"))
    if "cplus_dual_track" in arms:
        a2 = arms["cplus_dual_track"]
        _add_arm("#092 cplus_dual_track", a2.get("val_pred"), a2.get("val_oracle"))
        _add_arm("#092 cplus_chunk_only", a2.get("val_chunk_only"), None)
    _add_ref("#091 oracle_h_tokens")

    lines += ["", "## Role-Swap Reconstruction (5 Pairs / 10 Sentences)", ""]
    lines.append("| Arm | Pair Order Acc | Sent Order Acc | CharAcc | BigramF1 |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm_name, a_data in arms.items():
        rs = a_data.get("role_swap", {})
        lines.append(
            f"| {arm_name} | {_fmt_pct(rs.get('pair_order_acc'))} | "
            f"{_fmt_pct(rs.get('sent_order_acc'))} | {_fmt_pct(rs.get('char_acc'))} | "
            f"{_fmt_f3(rs.get('bigram_f1'))} |"
        )

    lines += ["", "## Cavity Perturbation Sweep (200 Unseen Val)", ""]
    lines.append("| Arm | alpha | CharAcc | BigramF1 | OrderRet | RT z_god raw | NonStut |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm_name, a_data in arms.items():
        for row in a_data.get("cavity_sweep", []):
            lines.append(
                f"| {arm_name} | {row['alpha']:.2f} | {_fmt_pct(row['char_acc'])} | "
                f"{_fmt_f3(row['bigram_f1'])} | {_fmt_f3(row['order_retention'])} | "
                f"{row['rt_zgod_cos_raw']:.3f} | {_fmt_pct(row['non_stutter'])} |"
            )

    lines += ["", "## Side-by-Side Unseen Val Examples (12)", ""]
    selected = _select_side_by_side_examples(
        val_cache["recs"], val_cache["target_len"].tolist(), k=12
    )
    for idx, bucket in selected:
        gt = val_cache["target_texts"][idx].replace("\n", " ")
        lines.append(f"- **[{bucket} #{idx}]** GT (`len={len(gt)}`): `{gt}`")
        for arm_name, gens in val_gens_by_arm.items():
            g_str = gens[idx].replace("\n", " ") if idx < len(gens) else ""
            lines.append(f"  - `{arm_name}`: `{g_str}`")
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v3 C+ Causal Broca Flow 50k Verifier (#092)")
    p.add_argument("--p1_ckpt", type=str, required=True)
    p.add_argument("--translator_ckpt", type=str, required=True)
    p.add_argument("--p0_ckpt", type=str, default="")
    p.add_argument("--corpus_path", type=str, default=None)
    p.add_argument(
        "--arm",
        type=str,
        default="all",
        choices=("all", "causal_full_flat", "cplus_dual_track"),
    )
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--target_chunk_chars", type=int, default=20)
    p.add_argument("--max_chunk_chars", type=int, default=24)
    p.add_argument("--refiner_steps", type=int, default=3)
    p.add_argument("--max_train_samples", type=int, default=50000)
    p.add_argument("--max_val_samples", type=int, default=1000)
    p.add_argument("--max_target_len", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=96)
    p.add_argument("--d_flow", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--out_dir", type=str, default="evals/results_phase4_v3_cplus_50k")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p


def _build_left_brain(
    encoder: HolographicCharEncoderV3CUDA,
    tok_emb_unit: torch.Tensor,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> CausalBrocaFlowLeftBrainV3:
    model = CausalBrocaFlowLeftBrainV3(
        d_sub=encoder.d_sub,
        d_z=encoder.z_dim,
        d_model=encoder.d_model,
        d_flow=args.d_flow,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        vocab_size=encoder.vocab_size,
        refiner_steps=args.refiner_steps,
        sub_mean=stats["sub_mean"],
        sub_std=stats["sub_std"],
        tok_emb_unit=tok_emb_unit,
    )
    return model.to(device)


def _save_arm_ckpt(
    out_dir: str,
    arm_name: str,
    model: CausalBrocaFlowLeftBrainV3,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> str:
    ckpt_path = os.path.join(out_dir, f"phase4_v3_cplus_{arm_name}.pt")
    torch.save(
        {
            "arm": arm_name,
            "steps": args.steps,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "stats": {k: v.cpu() for k, v in stats.items()},
            "config": {
                "d_sub": model.d_sub,
                "d_z": model.d_z,
                "d_model": model.d_model,
                "d_flow": model.d_flow,
                "n_layers": model.n_layers,
                "n_heads": model.n_heads,
                "vocab_size": model.vocab_size,
                "refiner_steps": model.refiner_steps,
                "target_chunk_chars": args.target_chunk_chars,
                "max_chunk_chars": args.max_chunk_chars,
            },
        },
        ckpt_path,
    )
    return ckpt_path


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = CharTokenizer()
    pad_id = int(tokenizer.pad_token_id)
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder: HolographicCharEncoderV3CUDA = p1_bundle["encoder"]
    translator = load_pretrained_translator_32d(
        args.translator_ckpt, encoder.d_sub, encoder.vocab_size, device
    )

    splits, corpus_src = load_corpus_splits(
        corpus_path=args.corpus_path,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        seed=args.seed,
    )
    train_full = build_full_sentence_cache(
        splits["train"], encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    val_full = build_full_sentence_cache(
        splits["val"], encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    train_200 = slice_cache(train_full, 200)

    arms_to_run = ["causal_full_flat", "cplus_dual_track"] if args.arm == "all" else [args.arm]
    report: Dict[str, Any] = {
        "task": "verify_phase4_v3_cplus_causal_50k_092",
        "device": str(device),
        "corpus_source": corpus_src,
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "args": vars(args),
        "arms": {},
    }
    val_gens_by_arm: Dict[str, List[str]] = {}

    for arm_name in arms_to_run:
        set_seed(args.seed)
        if arm_name == "causal_full_flat":
            stats = compute_whitening_stats(
                train_full["target_z_god"], train_full["target_h_sub"], train_full["target_len"]
            )
            model = _build_left_brain(encoder, p1_bundle["tok_emb_unit"], stats, args, device)
            tr_info = train_arm(
                arm_name, model, translator, encoder, train_full, stats,
                args.steps, args.batch_size, args.lr, pad_id, device,
            )
            val_pred = evaluate_singlebeat(
                model, translator, encoder, tokenizer, val_full, stats,
                args.max_target_len, args.batch_size, device, use_true_len=False,
            )
            val_ora = evaluate_singlebeat(
                model, translator, encoder, tokenizer, val_full, stats,
                args.max_target_len, args.batch_size, device, use_true_len=True,
            )
            tr_200_m = evaluate_singlebeat(
                model, translator, encoder, tokenizer, train_200, stats,
                args.max_target_len, args.batch_size, device, use_true_len=False,
            )
            arm_entry: Dict[str, Any] = {
                "train": tr_info,
                "val_pred": _strip_gen_texts(val_pred),
                "val_oracle": _strip_gen_texts(val_ora),
                "train_200": _strip_gen_texts(tr_200_m),
                "role_swap": evaluate_role_swap(arm_name, model, translator, encoder, tokenizer, stats, args, device),
                "cavity_sweep": evaluate_cavity_sweep(arm_name, model, translator, encoder, tokenizer, val_full, stats, args, device),
            }
            val_gens_by_arm[arm_name] = val_pred["gen_texts"]
        else:
            train_beats = build_micro_chunk_cache(
                train_full, encoder, tokenizer, args.target_chunk_chars,
                args.max_chunk_chars, args.max_ctx_len, args.batch_size, device,
            )
            shared_z = torch.cat([train_full["target_z_god"], train_beats["chunk_z_god"]], dim=0)
            stats = compute_whitening_stats(shared_z, train_beats["chunk_h_sub"], train_beats["chunk_len"])
            model = _build_left_brain(encoder, p1_bundle["tok_emb_unit"], stats, args, device)
            tr_info = train_arm(
                arm_name, model, translator, encoder, train_beats, stats,
                args.steps, args.batch_size, args.lr, pad_id, device,
            )
            val_pred = evaluate_multibeat_rollout(
                model, translator, encoder, tokenizer, val_full, stats,
                args.target_chunk_chars, args.max_chunk_chars, args.max_target_len,
                args.max_ctx_len, args.batch_size, device, use_macro=True, use_true_len=False,
            )
            val_ora = evaluate_multibeat_rollout(
                model, translator, encoder, tokenizer, val_full, stats,
                args.target_chunk_chars, args.max_chunk_chars, args.max_target_len,
                args.max_ctx_len, args.batch_size, device, use_macro=True, use_true_len=True,
            )
            val_ck_only = evaluate_multibeat_rollout(
                model, translator, encoder, tokenizer, val_full, stats,
                args.target_chunk_chars, args.max_chunk_chars, args.max_target_len,
                args.max_ctx_len, args.batch_size, device, use_macro=False, use_true_len=False,
            )
            tr_200_m = evaluate_multibeat_rollout(
                model, translator, encoder, tokenizer, train_200, stats,
                args.target_chunk_chars, args.max_chunk_chars, args.max_target_len,
                args.max_ctx_len, args.batch_size, device, use_macro=True, use_true_len=False,
            )
            arm_entry = {
                "n_train_beats": int(train_beats["chunk_ids"].size(0)),
                "train": tr_info,
                "val_pred": _strip_gen_texts(val_pred),
                "val_oracle": _strip_gen_texts(val_ora),
                "val_chunk_only": _strip_gen_texts(val_ck_only),
                "train_200": _strip_gen_texts(tr_200_m),
                "role_swap": evaluate_role_swap(arm_name, model, translator, encoder, tokenizer, stats, args, device),
                "cavity_sweep": evaluate_cavity_sweep(arm_name, model, translator, encoder, tokenizer, val_full, stats, args, device),
            }
            val_gens_by_arm[arm_name] = val_pred["gen_texts"]
            val_gens_by_arm["cplus_chunk_only"] = val_ck_only["gen_texts"]

        if args.save_ckpt:
            arm_entry["ckpt_path"] = _save_arm_ckpt(args.out_dir, arm_name, model, stats, args)
        report["arms"][arm_name] = arm_entry

    json_path = os.path.join(args.out_dir, "phase4_v3_cplus_report.json")
    md_path = os.path.join(args.out_dir, "phase4_v3_cplus_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    md_text = render_markdown_report(report, val_full, val_gens_by_arm)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"[Done] Wrote {json_path} and {md_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
