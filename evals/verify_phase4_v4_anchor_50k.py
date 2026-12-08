#!/usr/bin/env python3
"""
Phase 4 v4.1 Anchor-Locking MaskGIT-Flow 50k Two-Arm Verifier & 3-Axis Scorecard (#095).

Controlled 2-arm 50k benchmark comparing:
  - Arm 1 (`v4_k4_anchor_clean`): `cavity_aug_prob = 0.0` (4-round & 1-round ablation).
  - Arm 2 (`v4_k4_anchor_cavity`): `cavity_aug_prob = 0.30` (pre-whitening spherical
    cavity aug on raw `z_chunk` and independent orthogonal-complement aug on valid K=4 slots).
Includes v4.1 deterministic fixes (RMS-normalized length predictor, target-conditioned
anti-stutter penalty, rarity-weighted ExactSpanPointer32D supervision) and 3,000-step
atomic rolling resume.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA

try:
    from model.phase4_v4_anchor_flow_cuda_task_095 import (
        AnchorLockingBrocaFlowV4,
        AnchorV4ChunkLengthPredictor,
        extract_k_semantic_slots,
        orthonormalize_subspace_rows_f64,
        project_out_char_subspace_strict,
        split_into_micro_chunks,
    )
except ModuleNotFoundError:
    from model.phase4_v4_anchor_flow_cuda import (
        AnchorLockingBrocaFlowV4,
        AnchorV4ChunkLengthPredictor,
        extract_k_semantic_slots,
        orthonormalize_subspace_rows_f64,
        project_out_char_subspace_strict,
        split_into_micro_chunks,
    )

from training.core.char_tokenizer import CharTokenizer
from evals.verify_phase4_v3_cplus_50k import (
    _cosine_lr,
    _fmt_f3,
    _fmt_pct,
    _strip_gen_texts,
    build_full_sentence_cache,
    compute_whitening_stats,
    encode_ctx_batch,
    encode_raw_char_ids,
    encode_texts_dual_raw,
    pack_id_sequences,
    slice_cache,
)
from evals.verify_phase4_v3_holographic_50k import (
    SWAP_PROBE_SPECS,
    _select_side_by_side_examples,
    _spherical_mix_exact,
    _sync_if_cuda,
    aligned_content_acc,
    char_bigram_f1,
    char_unigram_bag_f1,
    check_entity_order,
    get_amp_context,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    load_pretrained_translator_32d,
    non_stutter_rate,
    order_retention_score,
    resolve_device,
    set_seed,
)

# Exact empirical historical reference rows (#075, #091, #092, #093, #094)
REF_ROWS: List[Tuple[str, Dict[str, Any]]] = [
    ("#075 Ref (P1 v2 flat)", {"char_pred": 0.268, "char_ora": 0.333, "short": 0.348, "long": 0.087, "long_bi": None, "bi_f1": 0.359, "uni_f1": None, "order": None, "rt": "-", "sem_r1": None, "ent_rec": None, "cav85": 0.286, "non_stut": None}),
    ("#091 flat_zgod (Bidir full)", {"char_pred": 0.323, "char_ora": 0.373, "short": 0.413, "long": 0.119, "long_bi": 0.260, "bi_f1": 0.401, "uni_f1": 0.659, "order": 0.609, "rt": "0.811/0.733", "sem_r1": None, "ent_rec": None, "cav85": 0.262, "non_stut": None}),
    ("#092 cplus_dual_track (Causal AR)", {"char_pred": 0.253, "char_ora": 0.300, "short": 0.323, "long": 0.092, "long_bi": None, "bi_f1": 0.296, "uni_f1": 0.477, "order": 0.620, "rt": "0.619/0.433", "sem_r1": None, "ent_rec": None, "cav85": 0.203, "non_stut": None}),
    ("#093 cplus_bidir_clean", {"char_pred": 0.338, "char_ora": 0.417, "short": None, "long": 0.177, "long_bi": None, "bi_f1": 0.401, "uni_f1": None, "order": None, "rt": "0.748/-", "sem_r1": None, "ent_rec": None, "cav85": None, "non_stut": None}),
    ("#093 cplus_bidir_cavity", {"char_pred": None, "char_ora": None, "short": None, "long": None, "long_bi": None, "bi_f1": None, "uni_f1": None, "order": None, "rt": "-", "sem_r1": None, "ent_rec": None, "cav85": 0.314, "non_stut": None}),
    ("#094 v4_k4_anchor_clean", {"char_pred": 0.572, "char_ora": None, "short": None, "long": None, "long_bi": None, "bi_f1": None, "uni_f1": None, "order": None, "rt": "-", "sem_r1": None, "ent_rec": None, "cav85": None, "non_stut": None}),
    ("#094 v4_k4_anchor_cavity", {"char_pred": 0.489, "char_ora": None, "short": None, "long": None, "long_bi": None, "bi_f1": None, "uni_f1": None, "order": None, "rt": "-", "sem_r1": None, "ent_rec": None, "cav85": None, "non_stut": None}),
]
ORACLE_REF_ROW: Tuple[str, Dict[str, Any]] = (
    "#091 oracle_h_tokens (Upper Bound)",
    {"char_pred": 0.574, "char_ora": 0.746, "short": 0.677, "long": 0.342, "long_bi": 0.732, "bi_f1": 0.844, "uni_f1": 0.926, "order": 0.911, "rt": "0.962/0.948", "sem_r1": None, "ent_rec": None, "cav85": 0.778, "non_stut": None},
)

_ASCII_ENTITY_RE = re.compile(r"[A-Za-z0-9_.\-+/℃%]{2,}")
_QUOTED_ENTITY_RE = re.compile(r"[«《「『“\"']([^«»《》「」『』“”\"'\n]{2,24})[»》」』”\"']")
# Bug Fix: Splitting CJK entity spans only on non-CJK punctuation glued leading/trailing
# syntactic particles (e.g. "违背了热力学第一定律" instead of "热力学第一定律"), penalizing
# valid paraphrases that alter the verb/particle while preserving the core entity.
# Fix: Split CJK runs on high-frequency clause/aspect glue particles (explicitly excluding
# characters common inside technical nouns like "不", "为", "之", "第") before greedy matching.
# Caveat: Entities legitimately containing "的"/"和" (e.g. "爱因斯坦的相对论") split into their
# core nominal parts ("爱因斯坦", "相对论"), which is still desirable for entity recall.
_CJK_ENTITY_SEG_RE = re.compile(r"[\u4e00-\u9fff]{3,}")
_CJK_PARTICLE_SPLIT_RE = re.compile(r"[的了着过是在与和及或把被将从并且但而也都就还很请吗呢吧啊嘛]+")


def _move_state_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_state_to_cpu(v) for v in obj]
    return obj


def pack_real_active_ctx_ids(
    ctx_texts: Sequence[str],
    tokenizer: Any,
    max_active_len: int = 192,
    head_keep: int = 112,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ONLY `orig_ctx_text` preserving head+tail entities up to `max_active_len`."""
    pad_id = int(tokenizer.pad_token_id)
    max_l = max(1, int(max_active_len))
    h_keep = min(int(head_keep), max_l)
    t_keep = max_l - h_keep
    n = len(ctx_texts)
    ids = torch.full((n, max_l), pad_id, dtype=torch.long)
    lens = torch.zeros(n, dtype=torch.long)
    for i, txt in enumerate(ctx_texts):
        raw = tokenizer.encode(txt or "", add_special_tokens=False)
        kept = raw if len(raw) <= max_l else (raw[:h_keep] + (raw[-t_keep:] if t_keep > 0 else []))
        l_k = len(kept)
        if l_k > 0:
            ids[i, :l_k] = torch.tensor(kept, dtype=torch.long)
        lens[i] = l_k
    return ids, lens


@torch.no_grad()
def encode_real_active_ctx(
    encoder: HolographicCharEncoderV3CUDA,
    active_ids_or_texts: Union[torch.Tensor, Sequence[str]],
    pad_id: int,
    device: torch.device,
    tokenizer: Optional[Any] = None,
    max_active_len: int = 192,
    head_keep: int = 112,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode strictly real `orig_ctx_text` pool via frozen Phase 1 v3 `encode_dual`."""
    if isinstance(active_ids_or_texts, torch.Tensor):
        ids_dev = active_ids_or_texts.to(device=device, dtype=torch.long)
    else:
        if tokenizer is None:
            raise ValueError("tokenizer is required when passing raw ctx_texts")
        packed, _ = pack_real_active_ctx_ids(
            active_ids_or_texts, tokenizer, max_active_len=max_active_len, head_keep=head_keep
        )
        ids_dev = packed.to(device=device, dtype=torch.long)

    bsz = ids_dev.size(0)
    mask_b = ids_dev != int(pad_id)
    if bsz == 0 or not bool(mask_b.any()):
        return (
            torch.zeros((bsz, 1, encoder.d_model), device=device, dtype=torch.float32),
            torch.zeros((bsz, 1, encoder.d_sub), device=device, dtype=torch.float32),
            torch.zeros((bsz, 1), device=device, dtype=torch.bool),
        )
    eff_len = int(torch.nonzero(mask_b.any(dim=0), as_tuple=False).max().item()) + 1
    ids_sl, mask_sl = ids_dev[:, :eff_len], mask_b[:, :eff_len]
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        out = encoder.encode_dual(
            ids_sl, attention_mask=mask_sl.float(), return_hidden=True, center_subspace=True
        )
    m_3d = mask_sl.unsqueeze(-1)
    a_tokens = torch.where(m_3d, out["h_tokens"].float(), torch.zeros_like(out["h_tokens"].float()))
    a_h_sub = torch.where(m_3d, out["h_sub"].float(), torch.zeros_like(out["h_sub"].float()))
    return a_tokens, a_h_sub, mask_sl


def prepare_semantic_slots_batch(
    sem_slots: torch.Tensor,
    sem_valid: torch.Tensor,
    w_sub_ortho: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Move FP16 cached K=4 slots to device FP32 and re-project to guarantee <1e-6 char-subspace leak."""
    v = sem_valid.to(device=device, dtype=torch.float32)
    s = project_out_char_subspace_strict(sem_slots.to(device=device, dtype=torch.float32), w_sub_ortho)
    return s * (v > 0.5).float().unsqueeze(-1), v


@torch.no_grad()
def build_v4_micro_chunk_cache(
    full_cache: Dict[str, Any],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    w_sub_ortho: torch.Tensor,
    target_chunk_chars: int = 20,
    max_chunk_chars: int = 24,
    max_ctx_len: int = 96,
    max_active_len: int = 192,
    num_sem_slots: int = 4,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Split train targets into micro-chunk beats and pre-encode zero-leak K=4 pure-semantic slots."""
    pad_id = int(tokenizer.pad_token_id)
    parent_idx, beat_idx, chunk_texts, prefix_seqs = [], [], [], []
    for idx, (t_txt, c_txt) in enumerate(zip(full_cache["target_texts"], full_cache["ctx_texts"])):
        chunks = split_into_micro_chunks(t_txt, target_chunk_chars, max_chunk_chars) or [t_txt[:max_chunk_chars] or " "]
        spoken = ""
        for k, ck in enumerate(chunks):
            parent_idx.append(idx)
            beat_idx.append(k)
            chunk_texts.append(ck)
            prefix_seqs.append(encode_raw_char_ids(c_txt + spoken, tokenizer, max_len=max_ctx_len, from_tail=True))
            spoken += ck

    n = len(chunk_texts)
    chunk_ids, chunk_len = pack_id_sequences(
        [encode_raw_char_ids(ck, tokenizer, max_len=max_chunk_chars, from_tail=False) for ck in chunk_texts],
        max_len=max_chunk_chars,
        pad_id=pad_id,
    )
    chunk_h_sub = torch.zeros((n, max_chunk_chars, encoder.d_sub), dtype=torch.float16)
    chunk_z_god = torch.zeros((n, encoder.z_dim), dtype=torch.float32)
    chunk_sem_slots = torch.zeros((n, int(num_sem_slots), encoder.d_model), dtype=torch.float16)
    chunk_sem_valid = torch.zeros((n, int(num_sem_slots)), dtype=torch.float32)
    w_ortho_dev = w_sub_ortho.to(device=device, dtype=torch.float32)
    amp_ctx, _ = get_amp_context(device)
    max_leak = 0.0

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        b_ids = chunk_ids[s:e].to(device)
        b_mask = (b_ids != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=True, center_subspace=True)
        slots, s_valid = extract_k_semantic_slots(
            out["h_tokens"].float(), b_mask, w_ortho_dev, num_slots=num_sem_slots
        )
        if slots.numel() > 0:
            leak = float(torch.matmul(slots, w_ortho_dev.transpose(0, 1)).abs().max().item())
            max_leak = max(max_leak, leak)
        chunk_h_sub[s:e] = out["h_sub"].to(torch.float16).cpu()
        chunk_z_god[s:e] = out["z_god"].float().cpu()
        chunk_sem_slots[s:e] = slots.to(torch.float16).cpu()
        chunk_sem_valid[s:e] = s_valid.float().cpu()

    prefix_ctx_ids, prefix_ctx_len = pack_id_sequences(prefix_seqs, max_len=max_ctx_len, pad_id=pad_id)
    parent_active_ids, parent_active_lens = pack_real_active_ctx_ids(
        full_cache["ctx_texts"], tokenizer, max_active_len=max_active_len
    )
    return {
        "parent_idx": torch.tensor(parent_idx, dtype=torch.long),
        "beat_idx": torch.tensor(beat_idx, dtype=torch.long),
        "chunk_texts": chunk_texts,
        "chunk_ids": chunk_ids,
        "chunk_len": chunk_len,
        "chunk_h_sub": chunk_h_sub,
        "chunk_z_god": chunk_z_god,
        "chunk_sem_slots": chunk_sem_slots,
        "chunk_sem_valid": chunk_sem_valid,
        "max_slot_subspace_leak": float(max_leak),
        "prefix_ctx_ids": prefix_ctx_ids,
        "prefix_ctx_len": prefix_ctx_len,
        "parent_z_god": full_cache["target_z_god"],
        "parent_active_ctx_ids": parent_active_ids,
        "parent_active_ctx_lens": parent_active_lens,
    }


def _spherical_mix_batched(
    vec: torch.Tensor,
    alpha: torch.Tensor,
    w_sub_ortho: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Radius-preserving spherical mix with optional orthogonal-complement noise projection."""
    v = vec.float()
    norm_v = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u_v = v / norm_v
    eps = torch.randn(v.shape, device=v.device, dtype=torch.float32, generator=generator)
    if w_sub_ortho is not None:
        eps = project_out_char_subspace_strict(eps, w_sub_ortho)
    eps_orth = eps - (eps * u_v).sum(dim=-1, keepdim=True) * u_v
    u_e = F.normalize(eps_orth, p=2, dim=-1, eps=1e-8)
    beta = torch.sqrt((1.0 - alpha * alpha).clamp(min=0.0))
    mixed = F.normalize(alpha * u_v + beta * u_e, p=2, dim=-1, eps=1e-8) * norm_v
    if w_sub_ortho is not None:
        mixed = project_out_char_subspace_strict(mixed, w_sub_ortho)
    return mixed


def apply_v4_cavity_augmentation(
    z_chunk_raw: torch.Tensor,
    sem_slots: torch.Tensor,
    sem_valid: torch.Tensor,
    w_sub_ortho: torch.Tensor,
    prob: float,
    alpha_min: float = 0.85,
    alpha_max: float = 1.00,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply spherical cavity aug to raw `z_chunk` and independently to valid K=4 semantic slots."""
    z_f, s_f = z_chunk_raw.float(), sem_slots.float()
    bsz, k_slots, _ = s_f.shape
    if prob <= 0.0 or bsz == 0:
        return z_f.clone(), s_f.clone(), torch.zeros(bsz, device=z_f.device, dtype=torch.bool)
    aug_mask = torch.rand(bsz, device=z_f.device, generator=generator) < float(prob)
    if not bool(aug_mask.any()):
        return z_f.clone(), s_f.clone(), aug_mask

    alpha_z = torch.empty((bsz, 1), device=z_f.device, dtype=torch.float32).uniform_(
        float(alpha_min), float(alpha_max), generator=generator
    )
    z_mixed = _spherical_mix_batched(z_f, alpha_z, w_sub_ortho=None, generator=generator)
    z_out = torch.where(aug_mask.unsqueeze(-1), z_mixed, z_f)

    alpha_s = torch.empty((bsz, k_slots, 1), device=s_f.device, dtype=torch.float32).uniform_(
        float(alpha_min), float(alpha_max), generator=generator
    )
    s_mixed = _spherical_mix_batched(s_f, alpha_s, w_sub_ortho=w_sub_ortho, generator=generator)
    v_bool = (sem_valid.to(device=s_f.device) > 0.5)
    s_out = torch.where((aug_mask.unsqueeze(1) & v_bool).unsqueeze(-1), s_mixed, s_f)
    s_out = project_out_char_subspace_strict(s_out, w_sub_ortho) * v_bool.float().unsqueeze(-1)
    return z_out, s_out, aug_mask


def compute_semantic_retrieval_metrics(
    hat_z: torch.Tensor,
    gt_z: torch.Tensor,
    stats: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Axis 1: RT z_god cosine (raw/wht) + Top-1/Top-5 Retrieval Recall & MRR over N items."""
    n = int(hat_z.size(0))
    if n == 0:
        return {"rt_zgod_cos_raw": 0.0, "rt_zgod_cos_wht": 0.0, "sem_r1": 0.0, "sem_r5": 0.0, "sem_mrr": 0.0}
    hat_f = hat_z.detach().float().cpu()
    gt_f = gt_z.detach().float().cpu()
    hat_u = F.normalize(hat_f, p=2, dim=-1, eps=1e-8)
    gt_u = F.normalize(gt_f, p=2, dim=-1, eps=1e-8)
    sim = torch.matmul(hat_u, gt_u.transpose(0, 1))
    rt_raw = float(sim.diag().mean().item())
    if stats is not None and "g_mean" in stats and "g_std" in stats:
        gm, gs = stats["g_mean"].float().cpu(), stats["g_std"].float().cpu()
        rt_wht = float(F.cosine_similarity((hat_f - gm) / gs, (gt_f - gm) / gs, dim=-1, eps=1e-6).mean().item())
    else:
        rt_wht = rt_raw
    order = torch.argsort(sim, dim=-1, descending=True)
    ranks = (order == torch.arange(n).unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
    return {
        "rt_zgod_cos_raw": rt_raw,
        "rt_zgod_cos_wht": rt_wht,
        "sem_r1": float((ranks < 1).float().mean().item()),
        "sem_r5": float((ranks < 5).float().mean().item()),
        "sem_mrr": float((1.0 / (ranks.float() + 1.0)).mean().item()),
    }


def extract_shared_context_entities(orig_ctx_text: str, target_text: str) -> List[str]:
    """Extract ASCII/numeric (>=2) and quoted/CJK (>=3) entity spans shared by orig_ctx & target."""
    if not orig_ctx_text or not target_text:
        return []
    found: List[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip()
        if t and t not in seen:
            seen.add(t)
            found.append(t)

    for m in _ASCII_ENTITY_RE.finditer(target_text):
        tok = m.group(0)
        if any(ch.isalnum() for ch in tok) and tok in orig_ctx_text:
            _add(tok)
    for m in _QUOTED_ENTITY_RE.finditer(target_text):
        tok = m.group(1).strip()
        if len(tok) >= 2 and tok in orig_ctx_text:
            _add(tok)
    for m in _CJK_ENTITY_SEG_RE.finditer(target_text):
        for seg in _CJK_PARTICLE_SPLIT_RE.split(m.group(0)):
            i, seg_len = 0, len(seg)
            while i <= seg_len - 3:
                if seg[i : i + 3] in orig_ctx_text:
                    j = i + 3
                    while j < seg_len and seg[i : j + 1] in orig_ctx_text:
                        j += 1
                    _add(seg[i:j])
                    i = j
                else:
                    i += 1
    return found


def compute_context_entity_recall(
    gen_texts: Sequence[str],
    target_texts: Sequence[str],
    ctx_texts: Sequence[str],
) -> Dict[str, Any]:
    """Axis 3: Exact recall of shared orig_ctx/target entity spans in generated text."""
    hits_total, ents_total = 0, 0
    item_recalls: List[float] = []
    for g, t, c in zip(gen_texts, target_texts, ctx_texts):
        ents = extract_shared_context_entities(c, t)
        if not ents:
            continue
        hits = sum(1 for e in ents if e in g)
        hits_total += hits
        ents_total += len(ents)
        item_recalls.append(float(hits) / float(len(ents)))
    micro = float(hits_total) / float(ents_total) if ents_total > 0 else 0.0
    macro = float(sum(item_recalls)) / float(len(item_recalls)) if item_recalls else 0.0
    return {
        "entity_recall": micro,
        "entity_recall_micro": micro,
        "entity_recall_macro": macro,
        "n_items_with_entities": len(item_recalls),
        "n_entities_total": int(ents_total),
        "n_entities_hit": int(hits_total),
    }


@torch.no_grad()
def score_generated_texts_v4(
    gen_texts: Sequence[str],
    gt_texts: Sequence[str],
    ctx_texts: Sequence[str],
    gt_z_god: torch.Tensor,
    stats: Dict[str, torch.Tensor],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute complete 3-Axis Paraphrase-Aware Scorecard metrics on generated full sentences."""
    char_accs, short_accs, long_accs, long_bis = [], [], [], []
    bi_f1s, uni_f1s, len_maes, non_stutters = [], [], [], []
    for g_txt, t_txt in zip(gen_texts, gt_texts):
        g_ids = tokenizer.encode(g_txt, add_special_tokens=False)
        t_ids = tokenizer.encode(t_txt, add_special_tokens=False)[:max_target_len]
        acc = aligned_content_acc(g_ids, t_ids, tokenizer)
        bi = char_bigram_f1(g_txt, t_txt)
        char_accs.append(acc)
        if len(t_ids) <= 32:
            short_accs.append(acc)
        else:
            long_accs.append(acc)
            long_bis.append(bi)
        bi_f1s.append(bi)
        uni_f1s.append(char_unigram_bag_f1(g_txt, t_txt))
        len_maes.append(abs(len(g_ids) - len(t_ids)))
        non_stutters.append(non_stutter_rate(g_txt))

    _, _, _, hat_z = encode_texts_dual_raw(list(gen_texts), encoder, tokenizer, max_target_len, batch_size, device)
    sem_m = compute_semantic_retrieval_metrics(hat_z, gt_z_god, stats=stats)
    ent_m = compute_context_entity_recall(gen_texts, gt_texts, ctx_texts)
    mean_bi = sum(bi_f1s) / max(len(bi_f1s), 1)
    mean_uni = sum(uni_f1s) / max(len(uni_f1s), 1)
    out: Dict[str, Any] = {
        "n": len(gen_texts),
        "char_acc": sum(char_accs) / max(len(char_accs), 1),
        "short_acc": sum(short_accs) / max(len(short_accs), 1) if short_accs else 0.0,
        "long_acc": sum(long_accs) / max(len(long_accs), 1) if long_accs else 0.0,
        "long_bigram_f1": sum(long_bis) / max(len(long_bis), 1) if long_bis else 0.0,
        "n_short": len(short_accs),
        "n_long": len(long_accs),
        "bigram_f1": mean_bi,
        "unigram_bag_f1": mean_uni,
        "order_retention": order_retention_score(mean_bi, mean_uni),
        "len_mae": sum(len_maes) / max(len(len_maes), 1),
        "non_stutter": sum(non_stutters) / max(len(non_stutters), 1),
    }
    out.update(sem_m)
    out.update(ent_m)
    return out


def evaluate_v4_scorecard(val_pred: Dict[str, Any], role_swap: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate 3-Axis Paraphrase-Aware Go/No-Go checklist on Unseen Val + Role-Swap."""
    rt_ok = bool(val_pred["rt_zgod_cos_raw"] >= 0.85)
    r1_ok = bool(val_pred["sem_r1"] >= 0.85)
    ns98_ok = bool(val_pred["non_stutter"] >= 0.98)
    ns99_ok = bool(val_pred["non_stutter"] >= 0.99)
    swap_ok = bool(role_swap.get("sem_disc_acc", 0.0) >= 0.80)
    ent_ok = bool(val_pred.get("entity_recall", 0.0) >= 0.50)
    return {
        "axis1_rt_zgod_ge_085": rt_ok,
        "axis1_sem_r1_ge_85": r1_ok,
        "axis1_role_swap_disc_ge_80": swap_ok,
        "axis2_non_stutter_ge_98": ns98_ok,
        "axis2_non_stutter_ge_99": ns99_ok,
        "axis3_entity_recall_ge_50": ent_ok,
        "all_passed": bool(rt_ok and r1_ok and ns98_ok),
    }


def train_v4_arm(
    arm_name: str,
    model: AnchorLockingBrocaFlowV4,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    train_beats: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    w_sub_ortho: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    pad_id: int,
    max_chunk_chars: int,
    cavity_aug_prob: float,
    device: torch.device,
    full_mask_prob: float = 0.30,
    sc_prob: float = 0.50,
    macro_dropout: float = 0.20,
    canvas_margin: int = 4,
    save_every: int = 3000,
    resume_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a Phase 4 v4.1 arm with K=4 pure-semantic slots, real A_active pool, and rolling resume."""
    translator.eval()
    for p in translator.parameters():
        p.requires_grad_(False)
    model.train()
    length_predictor.train()

    params = list(model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, betas=(0.9, 0.99))
    g_mean, g_std = stats["g_mean"].to(device), stats["g_std"].to(device)
    w_ortho_dev = w_sub_ortho.to(device=device, dtype=torch.float32)
    amp_ctx, _ = get_amp_context(device)
    n_items = int(train_beats["chunk_ids"].size(0))
    max_canvas_len = int(max_chunk_chars) + int(canvas_margin)

    resume_path = os.path.join(resume_dir, f"resume_{arm_name}.pt") if resume_dir else None
    start_step = 0
    history: List[Dict[str, float]] = []
    elapsed_prior_s = 0.0

    if resume_path is not None and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        length_predictor.load_state_dict(ckpt["length_predictor_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        history = list(ckpt.get("history", []))
        elapsed_prior_s = float(ckpt.get("elapsed_s", 0.0))
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict) and rng_state.get("device_type") == device.type:
            if "cpu_rng_state" in rng_state:
                torch.set_rng_state(rng_state["cpu_rng_state"].cpu().to(torch.uint8))
            if device.type == "cuda" and "cuda_rng_state" in rng_state and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng_state["cuda_rng_state"].cpu().to(torch.uint8), device)
        print(f"[RESUME] Loaded {arm_name} from step {start_step}/{steps}", flush=True)

    t0 = time.perf_counter()
    for step in range(start_step + 1, steps + 1):
        cur_lr = _cosine_lr(step - 1, steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_items, (batch_size,))
        p_idx = train_beats["parent_idx"][idx]
        tgt_ids = train_beats["chunk_ids"][idx].to(device)
        tgt_len = train_beats["chunk_len"][idx].to(device)
        tgt_h = train_beats["chunk_h_sub"][idx].to(device)
        z_chunk_raw = train_beats["chunk_z_god"][idx].to(device)
        sem_slots, sem_valid = prepare_semantic_slots_batch(
            train_beats["chunk_sem_slots"][idx], train_beats["chunk_sem_valid"][idx], w_ortho_dev, device
        )
        if cavity_aug_prob > 0.0:
            z_chunk_raw, sem_slots, _ = apply_v4_cavity_augmentation(
                z_chunk_raw, sem_slots, sem_valid, w_ortho_dev, cavity_aug_prob, 0.85, 1.00
            )
        z_chunk = (z_chunk_raw - g_mean) / g_std
        z_macro = (train_beats["parent_z_god"][p_idx].to(device) - g_mean) / g_std
        has_macro = (torch.rand(batch_size, device=device) > macro_dropout).float()
        beat_idx = train_beats["beat_idx"][idx].to(device)
        ctx_tokens, ctx_mask = encode_ctx_batch(encoder, train_beats["prefix_ctx_ids"][idx], pad_id, device)
        p_act_ids = train_beats["parent_active_ctx_ids"][p_idx]
        a_tokens, a_h_sub, a_mask = encode_real_active_ctx(encoder, p_act_ids, pad_id, device)
        if bool(a_mask.any()):
            a_ids = p_act_ids[:, : a_mask.size(1)].to(device=device, dtype=torch.long)
        else:
            a_ids = torch.full((batch_size, a_mask.size(1)), pad_id, device=device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            loss, metrics = model.compute_loss(
                target_ids=tgt_ids, target_h_sub=tgt_h, valid_len=tgt_len, z_chunk_wht=z_chunk,
                sem_slots=sem_slots, sem_slot_valid=sem_valid, translator=translator,
                z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
                ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
                a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
                length_predictor=length_predictor, full_mask_prob=full_mask_prob, sc_prob=sc_prob,
                canvas_margin=canvas_margin, max_canvas_len=max_canvas_len, pad_token_id=pad_id,
                a_ids=a_ids,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step == 100 or step % 500 == 0 or step == steps:
            _sync_if_cuda(device)
            elapsed_now = elapsed_prior_s + float(time.perf_counter() - t0)
            row = {"step": float(step), "lr": float(cur_lr), "elapsed_s": elapsed_now}
            row.update(metrics)
            history.append(row)
            print(
                f"[{arm_name}] step {step}/{steps} | loss={row['loss_total']:.4f} "
                f"x1={row['loss_x1']:.4f} adj={row['loss_adj']:.4f} cos={row['loss_cos']:.4f} "
                f"ce={row['loss_trans_ce']:.4f} gate={row['loss_gate']:.4f} len={row['loss_len']:.4f} "
                f"stut={row['loss_stutter']:.4f} ptr={row['loss_ptr']:.4f} "
                f"p_copy={row['mean_p_copy']:.3f} lock_frac={row['locked_frac']:.2f} "
                f"lr={cur_lr:.2e} ({row['elapsed_s']:.1f}s)",
                flush=True,
            )

        if resume_path is not None and int(save_every) > 0 and (step % int(save_every) == 0) and (step < steps):
            _sync_if_cuda(device)
            os.makedirs(os.path.dirname(resume_path), exist_ok=True)
            rng_state = {
                "device_type": device.type,
                "cpu_rng_state": torch.get_rng_state(),
            }
            if device.type == "cuda" and torch.cuda.is_available():
                rng_state["cuda_rng_state"] = torch.cuda.get_rng_state(device)
            tmp_path = f"{resume_path}.tmp"
            torch.save(
                {
                    "arm": arm_name,
                    "step": int(step),
                    "steps": int(steps),
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "length_predictor_state_dict": {k: v.detach().cpu() for k, v in length_predictor.state_dict().items()},
                    "optimizer_state_dict": _move_state_to_cpu(optimizer.state_dict()),
                    "history": history,
                    "elapsed_s": elapsed_prior_s + float(time.perf_counter() - t0),
                    "rng_state": rng_state,
                },
                tmp_path,
            )
            os.replace(tmp_path, resume_path)

    model.eval()
    length_predictor.eval()
    return {"history": history, "train_seconds": elapsed_prior_s + float(time.perf_counter() - t0)}


@torch.no_grad()
def evaluate_v4_multibeat(
    model: AnchorLockingBrocaFlowV4,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    w_sub_ortho: torch.Tensor,
    target_chunk_chars: int,
    max_chunk_chars: int,
    max_target_len: int,
    max_ctx_len: int,
    max_active_len: int,
    num_sem_slots: int,
    batch_size: int,
    num_rounds: int,
    ode_steps_per_round: int,
    device: torch.device,
    use_macro: bool = True,
    use_true_len: bool = False,
    cavity_alpha: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sequential multi-beat anchor-locking rollout with strictly real orig_ctx A_active pool."""
    model.eval()
    length_predictor.eval()
    pad_id = int(tokenizer.pad_token_id)
    target_texts, ctx_texts = cache["target_texts"], cache["ctx_texts"]
    n = len(target_texts)

    item_chunks, flat_chunks, flat_map = [], [], []
    for t_txt in target_texts:
        cks = split_into_micro_chunks(t_txt, target_chunk_chars, max_chunk_chars) or [t_txt[:max_chunk_chars] or " "]
        item_chunks.append(cks)
        flat_map.append(list(range(len(flat_chunks), len(flat_chunks) + len(cks))))
        flat_chunks.extend(cks)

    nf = len(flat_chunks)
    flat_ids, flat_lens = pack_id_sequences(
        [encode_raw_char_ids(ck, tokenizer, max_len=max_chunk_chars, from_tail=False) for ck in flat_chunks],
        max_len=max_chunk_chars, pad_id=pad_id,
    )
    flat_z = torch.zeros((nf, encoder.z_dim), dtype=torch.float32)
    flat_sem = torch.zeros((nf, int(num_sem_slots), encoder.d_model), dtype=torch.float32)
    flat_sem_v = torch.zeros((nf, int(num_sem_slots)), dtype=torch.float32)
    w_ortho_dev = w_sub_ortho.to(device=device, dtype=torch.float32)
    w_ortho_cpu = w_sub_ortho.detach().cpu().float()
    amp_ctx, _ = get_amp_context(device)
    for s in range(0, nf, batch_size):
        e = min(s + batch_size, nf)
        b_ids = flat_ids[s:e].to(device)
        b_mask = (b_ids != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=True, center_subspace=True)
        sl, sv = extract_k_semantic_slots(out["h_tokens"].float(), b_mask, w_ortho_dev, num_slots=num_sem_slots)
        flat_z[s:e], flat_sem[s:e], flat_sem_v[s:e] = out["z_god"].float().cpu(), sl.cpu(), sv.cpu()

    macro_z_all = cache["target_z_god"].float()
    if cavity_alpha < 1.0 - 1e-7:
        gen = torch.Generator().manual_seed(seed)
        flat_z = _spherical_mix_exact(flat_z, torch.randn(flat_z.shape, generator=gen), cavity_alpha)
        macro_z_all = _spherical_mix_exact(macro_z_all, torch.randn(macro_z_all.shape, generator=gen), cavity_alpha)
        eps_s = project_out_char_subspace_strict(torch.randn(flat_sem.shape, generator=gen), w_ortho_cpu)
        flat_sem = project_out_char_subspace_strict(
            _spherical_mix_exact(flat_sem, eps_s, cavity_alpha), w_ortho_cpu
        ) * (flat_sem_v > 0.5).float().unsqueeze(-1)

    active_ctx_ids, _ = pack_real_active_ctx_ids(ctx_texts, tokenizer, max_active_len=max_active_len)
    g_mean, g_std = stats["g_mean"].to(device), stats["g_std"].to(device)
    max_m = max((len(cks) for cks in item_chunks), default=0)
    spoken: List[List[str]] = [[] for _ in range(n)]
    p_copy_wsum, beat_cnt = 0.0, 0

    for k in range(max_m):
        active = [i for i in range(n) if len(item_chunks[i]) > k]
        for s in range(0, len(active), batch_size):
            b_items = active[s : s + batch_size]
            f_idx = torch.tensor([flat_map[i][k] for i in b_items], dtype=torch.long)
            z_ck = (flat_z[f_idx].to(device) - g_mean) / g_std
            z_mc = (macro_z_all[b_items].to(device) - g_mean) / g_std
            s_ck = flat_sem[f_idx].to(device)
            sv_ck = flat_sem_v[f_idx].to(device)
            has_m = torch.full((len(b_items),), 1.0 if use_macro else 0.0, device=device)
            b_idx_t = torch.full((len(b_items),), k, dtype=torch.long, device=device)

            pfx_texts = [ctx_texts[i] + "".join(spoken[i]) for i in b_items]
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tokenizer, max_len=max_ctx_len, from_tail=True) for pt in pfx_texts],
                max_len=max_ctx_len, pad_id=pad_id,
            )
            ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
            a_tokens, a_h_sub, a_mask = encode_real_active_ctx(encoder, active_ctx_ids[b_items], pad_id, device)
            t_len = flat_lens[f_idx].to(device) if use_true_len else None
            sample_gen = torch.Generator(device=device).manual_seed(seed + k * 10007 + s) if device.type in ("cpu", "cuda") else None
            with amp_ctx:
                out = model.sample_batch_anchor_lock(
                    z_chunk_wht=z_ck, sem_slots=s_ck, sem_slot_valid=sv_ck, translator=translator,
                    z_macro_wht=z_mc, has_macro=has_m, beat_idx=b_idx_t,
                    ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
                    a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
                    length_predictor=length_predictor, num_rounds=num_rounds,
                    ode_steps_per_round=ode_steps_per_round, use_true_len=use_true_len, true_len=t_len,
                    canvas_margin=4, max_canvas_len=max_chunk_chars + 4, pad_token_id=pad_id,
                    tokenizer=tokenizer, generator=sample_gen,
                )
            p_copy_wsum += float(out["mean_p_copy"]) * len(b_items)
            beat_cnt += len(b_items)
            for i, hat_ck in zip(b_items, out["gen_texts"]):
                spoken[i].append(hat_ck)

    gen_texts = ["".join(sc) for sc in spoken]
    metrics = score_generated_texts_v4(
        gen_texts, target_texts, ctx_texts, cache["target_z_god"],
        stats, encoder, tokenizer, max_target_len, batch_size, device,
    )
    metrics["mean_beats"] = float(nf) / float(max(n, 1))
    metrics["mean_p_copy"] = p_copy_wsum / float(max(beat_cnt, 1))
    metrics["gen_texts"] = gen_texts
    return metrics


@torch.no_grad()
def evaluate_role_swap_v4(
    model: AnchorLockingBrocaFlowV4,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    stats: Dict[str, torch.Tensor],
    w_sub_ortho: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate 5 Role-Swap pairs (10 sentences) with order + semantic discrimination metrics."""
    recs = [{"target_text": txt, "ctx_text": ""} for sp in SWAP_PROBE_SPECS for txt in (sp["sent_a"], sp["sent_b"])]
    swap_cache = build_full_sentence_cache(recs, encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device)
    res = evaluate_v4_multibeat(
        model, length_predictor, translator, encoder, tokenizer, swap_cache, stats, w_sub_ortho,
        args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
        args.max_active_len, args.num_sem_slots, args.batch_size, args.num_rounds,
        args.ode_steps_per_round, device, use_macro=True, use_true_len=False, seed=args.seed,
    )
    gens = res["gen_texts"]
    _, _, _, hat_z = encode_texts_dual_raw(gens, encoder, tokenizer, args.max_target_len, args.batch_size, device)
    hat_u = F.normalize(hat_z.float(), dim=-1, eps=1e-8)
    gt_u = F.normalize(swap_cache["target_z_god"].float(), dim=-1, eps=1e-8)

    details, both_ok, sent_ok, disc_ok, margins = [], 0, 0, 0, []
    for idx, spec in enumerate(SWAP_PROBE_SPECS):
        ia, ib = 2 * idx, 2 * idx + 1
        ga, gb = gens[ia], gens[ib]
        ca = check_entity_order(ga, spec["entity_1"], spec["entity_2"], spec["entity_1_aliases"], spec["entity_2_aliases"])
        cb = check_entity_order(gb, spec["entity_2"], spec["entity_1"], spec["entity_2_aliases"], spec["entity_1_aliases"])
        sent_ok += int(ca["order_correct"]) + int(cb["order_correct"])
        p_ok = bool(ca["order_correct"] and cb["order_correct"])
        both_ok += int(p_ok)
        margin_a = float((hat_u[ia] * gt_u[ia]).sum().item() - (hat_u[ia] * gt_u[ib]).sum().item())
        margin_b = float((hat_u[ib] * gt_u[ib]).sum().item() - (hat_u[ib] * gt_u[ia]).sum().item())
        da, db = bool(margin_a > 0.0), bool(margin_b > 0.0)
        disc_ok += int(da) + int(db)
        margins.extend([margin_a, margin_b])
        details.append({
            "name": spec["name"], "gen_a": ga, "gen_b": gb,
            "a_order_ok": bool(ca["order_correct"]), "b_order_ok": bool(cb["order_correct"]),
            "pair_ok": p_ok, "sem_disc_a": da, "sem_disc_b": db,
            "margin_a": margin_a, "margin_b": margin_b,
        })
    n_pairs = max(len(SWAP_PROBE_SPECS), 1)
    return {
        "n_pairs": len(SWAP_PROBE_SPECS),
        "pair_order_acc": both_ok / n_pairs,
        "sent_order_acc": sent_ok / (2 * n_pairs),
        "sem_disc_acc": disc_ok / (2 * n_pairs),
        "sem_disc_margin": sum(margins) / max(len(margins), 1),
        "char_acc": float(res["char_acc"]),
        "bigram_f1": float(res["bigram_f1"]),
        "details": details,
    }


@torch.no_grad()
def evaluate_cavity_sweep_v4(
    model: AnchorLockingBrocaFlowV4,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    w_sub_ortho: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    alphas: Tuple[float, ...] = (1.00, 0.85, 0.70, 0.55),
) -> List[Dict[str, Any]]:
    """Hypersphere cavity sweep (z_chunk + z_macro + valid sem_slots) on up to 200 Val items."""
    sub_cache = slice_cache(val_cache, 200)
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        r = evaluate_v4_multibeat(
            model, length_predictor, translator, encoder, tokenizer, sub_cache, stats, w_sub_ortho,
            args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
            args.max_active_len, args.num_sem_slots, args.batch_size, args.num_rounds,
            args.ode_steps_per_round, device, use_macro=True, use_true_len=False,
            cavity_alpha=alpha, seed=args.seed,
        )
        rows.append({
            "alpha": float(alpha), "char_acc": float(r["char_acc"]), "bigram_f1": float(r["bigram_f1"]),
            "unigram_bag_f1": float(r["unigram_bag_f1"]), "order_retention": float(r["order_retention"]),
            "rt_zgod_cos_raw": float(r["rt_zgod_cos_raw"]), "sem_r1": float(r["sem_r1"]),
            "entity_recall": float(r["entity_recall"]), "non_stutter": float(r["non_stutter"]),
        })
    return rows


def _cavity85_bigram(a_data: Dict[str, Any]) -> Optional[float]:
    for row in a_data.get("cavity_sweep", []):
        if abs(float(row.get("alpha", -1.0)) - 0.85) < 1e-3:
            return float(row["bigram_f1"])
    return None


def render_markdown_report(
    report: Dict[str, Any],
    val_cache: Dict[str, Any],
    val_gens_by_arm: Dict[str, List[str]],
) -> str:
    """Render Markdown report with exact #075-#094 rows, 3-Axis Scorecard, 1-round ablation & 12 examples."""
    lines: List[str] = [
        "# Phase 4 v4.1 Anchor-Locking MaskGIT-Flow 50k Report (#095)",
        "",
        "## Headline Comparison (1,000 Unseen Val)",
        "",
        "| Model / Arm | CharAcc Pred | CharAcc Ora | Short<=32 | Long 33-88 | Long BigramF1 | BigramF1 | OrderRet | RT z_god (raw/wht) | Val-1000 Sem R@1 | EntityRecall | Cavity85 | NonStut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _add_ref(label: str, r: Dict[str, Any]) -> None:
        lines.append(
            f"| {label} | {_fmt_pct(r['char_pred'])} | {_fmt_pct(r['char_ora'])} | "
            f"{_fmt_pct(r['short'])} | {_fmt_pct(r['long'])} | {_fmt_f3(r['long_bi'])} | "
            f"{_fmt_f3(r['bi_f1'])} | {_fmt_f3(r['order'])} | {r['rt']} | "
            f"{_fmt_pct(r['sem_r1'])} | {_fmt_pct(r['ent_rec'])} | {_fmt_f3(r['cav85'])} | {_fmt_pct(r['non_stut'])} |"
        )

    def _add_arm(label: str, pm: Optional[Dict[str, Any]], om: Optional[Dict[str, Any]], cav85: Optional[float]) -> None:
        if pm is None:
            return
        ora_acc = om["char_acc"] if om is not None else None
        rt_str = f"{pm['rt_zgod_cos_raw']:.3f}/{pm['rt_zgod_cos_wht']:.3f}"
        lines.append(
            f"| {label} | {_fmt_pct(pm['char_acc'])} | {_fmt_pct(ora_acc)} | "
            f"{_fmt_pct(pm['short_acc'])} | {_fmt_pct(pm['long_acc'])} | "
            f"{_fmt_f3(pm.get('long_bigram_f1'))} | {_fmt_f3(pm['bigram_f1'])} | "
            f"{_fmt_f3(pm['order_retention'])} | {rt_str} | "
            f"{_fmt_pct(pm.get('sem_r1'))} | {_fmt_pct(pm.get('entity_recall'))} | "
            f"{_fmt_f3(cav85)} | {_fmt_pct(pm['non_stutter'])} |"
        )

    for label, r in REF_ROWS:
        _add_ref(label, r)
    arms = report.get("arms", {})
    for arm_name in ("v4_k4_anchor_clean", "v4_k4_anchor_cavity"):
        if arm_name in arms:
            ad = arms[arm_name]
            _add_arm(f"#095 {arm_name} (4-round)", ad.get("val_pred"), ad.get("val_oracle"), _cavity85_bigram(ad))
            if ad.get("val_1round") is not None:
                _add_arm(f"#095 {arm_name} (1-round)", ad.get("val_1round"), None, None)
            _add_arm(f"#095 {arm_name} (chunk_only)", ad.get("val_chunk_only"), None, None)
    _add_ref(ORACLE_REF_ROW[0], ORACLE_REF_ROW[1])

    lines += ["", "## 3-Axis Paraphrase Scorecard Go/No-Go Checklist", ""]
    for arm_name, ad in arms.items():
        vp, rs, sc = ad["val_pred"], ad["role_swap"], ad["scorecard"]
        verdict = "GO" if sc["all_passed"] else "NO-GO"
        lines.append(f"### `{arm_name}` — **{verdict}**")
        lines.append(f"- [{'x' if sc['axis1_rt_zgod_ge_085'] else ' '}] Axis 1a: RT z_god >= 0.85 ({vp['rt_zgod_cos_raw']:.3f} raw / {vp['rt_zgod_cos_wht']:.3f} wht)")
        lines.append(f"- [{'x' if sc['axis1_sem_r1_ge_85'] else ' '}] Axis 1b: Val-1000 Sem R@1 >= 85% ({_fmt_pct(vp['sem_r1'])}, R@5={_fmt_pct(vp['sem_r5'])}, MRR={vp['sem_mrr']:.3f})")
        lines.append(f"- [{'x' if sc['axis1_role_swap_disc_ge_80'] else ' '}] Axis 1c: Role-Swap SemDiscAcc ({_fmt_pct(rs['sem_disc_acc'])}, margin={rs['sem_disc_margin']:+.4f})")
        lines.append(f"- [{'x' if sc['axis2_non_stutter_ge_98'] else ' '}] Axis 2: NonStut >= 98% (target >=99%: {'PASS' if sc['axis2_non_stutter_ge_99'] else 'MISS'}, actual={_fmt_pct(vp['non_stutter'])})")
        lines.append(f"- [{'x' if sc['axis3_entity_recall_ge_50'] else ' '}] Axis 3: EntityRecall ({_fmt_pct(vp['entity_recall'])} micro / {_fmt_pct(vp['entity_recall_macro'])} macro, {vp['n_entities_hit']}/{vp['n_entities_total']} across {vp['n_items_with_entities']} items)")
        tr = ad["train_200"]
        lines.append(f"- Diagnostics: Train[:200] CharAcc={_fmt_pct(tr['char_acc'])}, LenMAE={vp['len_mae']:.2f}, MeanBeats={vp.get('mean_beats', 0.0):.2f}, Mean p_copy={vp.get('mean_p_copy', 0.0):.3f}")
        if ad.get("val_1round") is not None:
            v1 = ad["val_1round"]
            lines.append(f"- 1-round ablation (`num_rounds=1, steps=12`): CharAcc={_fmt_pct(v1['char_acc'])}, BigramF1={_fmt_f3(v1['bigram_f1'])}, RT={v1['rt_zgod_cos_raw']:.3f}, Sem R@1={_fmt_pct(v1['sem_r1'])}, NonStut={_fmt_pct(v1['non_stutter'])}")

    lines += ["", "## Role-Swap Reconstruction (5 Pairs / 10 Sentences)", "", "| Arm | Pair Order Acc | Sent Order Acc | SemDiscAcc | SemDiscMargin | CharAcc | BigramF1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm_name, ad in arms.items():
        rs = ad.get("role_swap", {})
        lines.append(
            f"| {arm_name} | {_fmt_pct(rs.get('pair_order_acc'))} | {_fmt_pct(rs.get('sent_order_acc'))} | "
            f"{_fmt_pct(rs.get('sem_disc_acc'))} | {float(rs.get('sem_disc_margin', 0.0)):+.4f} | "
            f"{_fmt_pct(rs.get('char_acc'))} | {_fmt_f3(rs.get('bigram_f1'))} |"
        )

    lines += ["", "## Cavity Perturbation Sweep (200 Unseen Val)", "", "| Arm | alpha | CharAcc | BigramF1 | OrderRet | RT z_god raw | Sem R@1 | EntityRecall | NonStut |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm_name, ad in arms.items():
        for row in ad.get("cavity_sweep", []):
            lines.append(
                f"| {arm_name} | {row['alpha']:.2f} | {_fmt_pct(row['char_acc'])} | {_fmt_f3(row['bigram_f1'])} | "
                f"{_fmt_f3(row['order_retention'])} | {row['rt_zgod_cos_raw']:.3f} | "
                f"{_fmt_pct(row['sem_r1'])} | {_fmt_pct(row['entity_recall'])} | {_fmt_pct(row['non_stutter'])} |"
            )

    lines += ["", "## Side-by-Side Unseen Val Examples (12)", ""]
    for idx, bucket in _select_side_by_side_examples(val_cache["recs"], val_cache["target_len"].tolist(), k=12):
        gt = val_cache["target_texts"][idx].replace("\n", " ")
        lines.append(f"- **[{bucket} #{idx}]** GT (`len={len(gt)}`): `{gt}`")
        for arm_name, gens in val_gens_by_arm.items():
            g_str = gens[idx].replace("\n", " ") if idx < len(gens) else ""
            lines.append(f"  - `{arm_name}`: `{g_str}`")
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v4.1 Anchor-Locking MaskGIT-Flow 50k Verifier (#095)")
    p.add_argument("--p1_ckpt", type=str, required=True)
    p.add_argument("--translator_ckpt", type=str, required=True)
    p.add_argument("--corpus_path", type=str, default=None)
    p.add_argument("--arm", type=str, default="all", choices=("all", "v4_k4_anchor_clean", "v4_k4_anchor_cavity"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num_sem_slots", type=int, default=4)
    p.add_argument("--slot_bottleneck_dim", type=int, default=256)
    p.add_argument("--target_chunk_chars", type=int, default=20)
    p.add_argument("--max_chunk_chars", type=int, default=24)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--ode_steps_per_round", type=int, default=4)
    p.add_argument("--max_active_len", type=int, default=192)
    p.add_argument("--cavity_aug_prob", type=float, default=0.30)
    p.add_argument("--max_train_samples", type=int, default=50000)
    p.add_argument("--max_val_samples", type=int, default=1000)
    p.add_argument("--max_target_len", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=96)
    p.add_argument("--d_flow", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--out_dir", type=str, default="evals/results_phase4_v4_anchor_50k")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--save_every", type=int, default=3000)
    p.add_argument("--resume_dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p


def _save_arm_ckpt(
    out_dir: str,
    arm_name: str,
    model: AnchorLockingBrocaFlowV4,
    length_predictor: AnchorV4ChunkLengthPredictor,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> str:
    ckpt_path = os.path.join(out_dir, f"phase4_v4_{arm_name}.pt")
    torch.save(
        {
            "arm": arm_name,
            "steps": args.steps,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "length_predictor_state_dict": {k: v.cpu() for k, v in length_predictor.state_dict().items()},
            "stats": {k: v.cpu() for k, v in stats.items()},
            "config": {
                "d_sub": model.d_sub, "d_z": model.d_z, "d_model": model.d_model,
                "d_macro": model.d_macro, "d_ctx": model.d_ctx, "d_flow": model.d_flow,
                "num_sem_slots": model.num_sem_slots, "slot_bottleneck_dim": model.slot_bottleneck_dim,
                "n_layers": model.n_layers, "n_heads": model.n_heads,
                "vocab_size": model.vocab_size, "max_beats": model.max_beats,
                "target_chunk_chars": args.target_chunk_chars, "max_chunk_chars": args.max_chunk_chars,
                "num_rounds": args.num_rounds, "ode_steps_per_round": args.ode_steps_per_round,
                "max_active_len": args.max_active_len,
                "cavity_aug_prob": 0.0 if arm_name == "v4_k4_anchor_clean" else args.cavity_aug_prob,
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
    resume_dir = args.resume_dir or args.out_dir
    os.makedirs(resume_dir, exist_ok=True)

    tokenizer = CharTokenizer()
    pad_id = int(tokenizer.pad_token_id)
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder: HolographicCharEncoderV3CUDA = p1_bundle["encoder"]
    w_sub_ortho = orthonormalize_subspace_rows_f64(encoder.char_subspace_proj.weight)
    translator = load_pretrained_translator_32d(args.translator_ckpt, encoder.d_sub, encoder.vocab_size, device)

    splits, corpus_src = load_corpus_splits(
        corpus_path=args.corpus_path, max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples, seed=args.seed,
    )
    train_full = build_full_sentence_cache(
        splits["train"], encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    val_full = build_full_sentence_cache(
        splits["val"], encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    train_200 = slice_cache(train_full, 200)
    train_beats = build_v4_micro_chunk_cache(
        train_full, encoder, tokenizer, w_sub_ortho,
        target_chunk_chars=args.target_chunk_chars, max_chunk_chars=args.max_chunk_chars,
        max_ctx_len=args.max_ctx_len, max_active_len=args.max_active_len,
        num_sem_slots=args.num_sem_slots, batch_size=args.batch_size, device=device,
    )
    shared_z = torch.cat([train_full["target_z_god"], train_beats["chunk_z_god"]], dim=0)
    stats = compute_whitening_stats(shared_z, train_beats["chunk_h_sub"], train_beats["chunk_len"])

    arms_to_run = ["v4_k4_anchor_clean", "v4_k4_anchor_cavity"] if args.arm == "all" else [args.arm]
    report: Dict[str, Any] = {
        "task": "verify_phase4_v4_anchor_flow_50k_095",
        "device": str(device), "corpus_source": corpus_src,
        "n_train": len(splits["train"]), "n_val": len(splits["val"]),
        "n_train_beats": int(train_beats["chunk_ids"].size(0)),
        "max_slot_subspace_leak": float(train_beats["max_slot_subspace_leak"]),
        "args": vars(args), "arms": {},
    }
    val_gens_by_arm: Dict[str, List[str]] = {}

    for arm_name in arms_to_run:
        done_path = os.path.join(args.out_dir, f"arm_done_{arm_name}.json")
        resume_path = os.path.join(resume_dir, f"resume_{arm_name}.pt")
        if os.path.isfile(done_path):
            with open(done_path, "r", encoding="utf-8") as f:
                done_payload = json.load(f)
            report["arms"][arm_name] = done_payload["arm_entry"]
            val_gens_by_arm[arm_name] = list(done_payload.get("val_gens", []))
            print(f"[SKIP] Loaded completed arm {arm_name} from {done_path}", flush=True)
            continue

        set_seed(args.seed)
        aug_p = 0.0 if arm_name == "v4_k4_anchor_clean" else float(args.cavity_aug_prob)
        model = AnchorLockingBrocaFlowV4(
            d_sub=encoder.d_sub, d_z=encoder.z_dim, d_model=encoder.d_model,
            d_macro=encoder.z_dim, d_ctx=encoder.d_model, d_flow=args.d_flow,
            slot_bottleneck_dim=args.slot_bottleneck_dim, num_sem_slots=args.num_sem_slots,
            n_layers=args.n_layers, n_heads=args.n_heads, vocab_size=encoder.vocab_size,
            sub_mean=stats["sub_mean"], sub_std=stats["sub_std"],
            proto_unit=p1_bundle["proto_unit"], tok_emb_unit=p1_bundle["tok_emb_unit"],
        ).to(device)
        len_pred = AnchorV4ChunkLengthPredictor(
            d_z=encoder.z_dim, d_model=encoder.d_model, d_macro=encoder.z_dim,
            d_ctx=encoder.d_model, hidden_dim=args.d_flow,
        ).to(device)
        tr_info = train_v4_arm(
            arm_name, model, len_pred, translator, encoder, train_beats, stats, w_sub_ortho,
            args.steps, args.batch_size, args.lr, pad_id, args.max_chunk_chars, aug_p, device,
            save_every=args.save_every, resume_dir=resume_dir,
        )

        def _eval(cache_obj: Dict[str, Any], nr: int, osr: int, use_macro: bool = True, use_true_len: bool = False) -> Dict[str, Any]:
            return evaluate_v4_multibeat(
                model, len_pred, translator, encoder, tokenizer, cache_obj, stats, w_sub_ortho,
                args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
                args.max_active_len, args.num_sem_slots, args.batch_size, nr, osr, device,
                use_macro=use_macro, use_true_len=use_true_len, seed=args.seed,
            )

        val_pred = _eval(val_full, args.num_rounds, args.ode_steps_per_round)
        val_1round = _eval(val_full, 1, 12) if arm_name == "v4_k4_anchor_clean" else None
        val_ora = _eval(val_full, args.num_rounds, args.ode_steps_per_round, use_true_len=True)
        val_ck = _eval(val_full, args.num_rounds, args.ode_steps_per_round, use_macro=False)
        tr_200_m = _eval(train_200, args.num_rounds, args.ode_steps_per_round)
        role_swap = evaluate_role_swap_v4(model, len_pred, translator, encoder, tokenizer, stats, w_sub_ortho, args, device)
        cavity_sweep = evaluate_cavity_sweep_v4(model, len_pred, translator, encoder, tokenizer, val_full, stats, w_sub_ortho, args, device)
        arm_entry: Dict[str, Any] = {
            "cavity_aug_prob": aug_p, "train": tr_info,
            "val_pred": _strip_gen_texts(val_pred),
            "val_1round": _strip_gen_texts(val_1round) if val_1round is not None else None,
            "val_oracle": _strip_gen_texts(val_ora),
            "val_chunk_only": _strip_gen_texts(val_ck),
            "train_200": _strip_gen_texts(tr_200_m),
            "scorecard": evaluate_v4_scorecard(val_pred, role_swap),
            "role_swap": role_swap,
            "cavity_sweep": cavity_sweep,
        }
        val_gens_by_arm[arm_name] = val_pred["gen_texts"]
        if args.save_ckpt:
            arm_entry["ckpt_path"] = _save_arm_ckpt(args.out_dir, arm_name, model, len_pred, stats, args)
        report["arms"][arm_name] = arm_entry

        done_tmp = f"{done_path}.tmp"
        with open(done_tmp, "w", encoding="utf-8") as f:
            json.dump({"arm_name": arm_name, "arm_entry": arm_entry, "val_gens": val_pred["gen_texts"]}, f, ensure_ascii=False, indent=2)
        os.replace(done_tmp, done_path)
        if os.path.isfile(resume_path):
            os.remove(resume_path)

    json_path = os.path.join(args.out_dir, "phase4_v4_anchor_report.json")
    md_path = os.path.join(args.out_dir, "phase4_v4_anchor_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown_report(report, val_full, val_gens_by_arm))
    print(f"[Done] Wrote {json_path} and {md_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
