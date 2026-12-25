"""Phase 4 v4.3 Revisable 32-D Anchor Flow & Continuous Simplex Flow Broca Decoders (PyTorch/CUDA).

Implements two pure-z_god (num_sem_slots=0) parallel Broca decoder arms for #097:
  - Arm A (`Revisable32DFlowV43`, subclass of `AnchorLockingBrocaFlowV4`):
      Exact 32-D physical char prototype snapping (`compute_char_prototypes_32d`),
      12% locked-character revision corruption during training, locked-only self-conditioning,
      SDEdit-style warm-start rounds, and Mask-Predict global top-K_r revisable re-ranking.
  - Arm B (`SimplexFlowBrocaV43` + `ExactSpanPointerSimplex`):
      Continuous Flow Matching directly on the V-way probability simplex (Delta^{V-1}) via
      logit-simplex interpolation, pure cross-entropy supervision (zero MSE blurring, zero
      Translator32D rounding at output), position-invariant simplex pointer-generator fusion,
      and revisable Mask-Predict ODE sampling.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA
from model.phase4_dual_track_bidir_v35_cuda import BidirBrocaBlock, TimestepEmbedder
from model.phase4_v4_anchor_flow_cuda import (
    AnchorLockingBrocaFlowV4,
    AnchorV4ChunkLengthPredictor,
    ExactSpanPointer32D,
    split_into_micro_chunks,
)
from model.phase4_v43_utf8_utils import decode_simplex_utf8_viterbi

__all__ = [
    "compute_char_prototypes_32d",
    "ExactSpanPointerSimplex",
    "StabilizedBidirBrocaBlock",
    "Revisable32DFlowV43",
    "SimplexFlowBrocaV43",
]


def _sample_corrupt_ids(tgt_ids: torch.Tensor, vocab_size: int, pad_id: int) -> torch.Tensor:
    """Sample random token IDs strictly != tgt_ids and != pad_id (when vocab_size >= 3)."""
    device = tgt_ids.device
    v = int(vocab_size)
    rand_ids = torch.randint(0, v, tgt_ids.shape, device=device, dtype=torch.long)
    if v <= 1:
        return rand_ids
    pad_i = int(pad_id)
    for _ in range(4):
        bad = (rand_ids == tgt_ids) | (rand_ids == pad_i)
        if not bool(bad.any()):
            return rand_ids
        fresh = torch.randint(0, v, tgt_ids.shape, device=device, dtype=torch.long)
        rand_ids = torch.where(bad, fresh, rand_ids)
    for _ in range(2):
        bad = (rand_ids == tgt_ids) | (rand_ids == pad_i)
        if not bool(bad.any()):
            break
        rand_ids = torch.where(bad, (rand_ids + 1) % v, rand_ids)
    return rand_ids


def _is_ascii_word_id(tid: int) -> bool:
    """Return True if CharTokenizer token ID is an ASCII digit/letter (0-9, A-Z, a-z)."""
    return (48 <= tid <= 57) or (65 <= tid <= 90) or (97 <= tid <= 122)


def _is_ascii_letter_id(tid: int) -> bool:
    """Return True if CharTokenizer token ID is an ASCII letter (A-Z, a-z)."""
    return (65 <= tid <= 90) or (97 <= tid <= 122)


def _revisable_round_rerank(
    locked_bool: torch.Tensor,
    locked_ids: torch.Tensor,
    best_prob: torch.Tensor,
    best_id: torch.Tensor,
    agree_prob: torch.Tensor,
    l_ref: torch.Tensor,
    r_idx: int,
    n_rounds: int,
    pad_idx: int,
    revision_enabled: bool,
    whole_word_lock: bool = False,
) -> int:
    """Global Mask-Predict top-K_r revisable confidence re-ranking; returns revision count."""
    bsz = locked_bool.size(0)
    revisions = 0
    for i in range(bsz):
        est_len = int(l_ref[i].item())
        if est_len <= 0:
            continue
        target_locked = min(est_len, math.ceil(est_len * (r_idx + 1) / n_rounds))
        prev_locked = locked_bool[i, :est_len].clone()
        prev_ids = locked_ids[i, :est_len].clone()

        scores = best_prob[i, :est_len].clone()
        cand_ids = best_id[i, :est_len].clone()
        for j in range(est_len):
            if bool(prev_locked[j].item()):
                b_id = int(best_id[i, j].item())
                l_id = int(prev_ids[j].item())
                b_p = float(best_prob[i, j].item())
                a_p = float(agree_prob[i, j].item())
                if revision_enabled and (b_id != l_id) and (b_p > a_p + 0.05):
                    scores[j] = a_p
                    cand_ids[j] = b_id
                else:
                    scores[j] = max(a_p, b_p) if revision_enabled else (2.0 + max(a_p, b_p))
                    cand_ids[j] = l_id

        new_locked = torch.zeros(est_len, device=locked_bool.device, dtype=torch.bool)
        if target_locked > 0:
            if not whole_word_lock:
                top_idx = torch.topk(scores, k=target_locked, largest=True).indices
                new_locked[top_idx] = True
            else:
                # Partition 0..est_len-1 into atomic whole-word units for contiguous ASCII
                # alphanumeric runs (optionally allowing internal apostrophe 39 flanked by letters).
                # CJK tokens (>= 256), spaces, and punctuation remain single-slot units.
                cand_l = cand_ids.tolist()
                score_l = scores.tolist()
                units: List[Tuple[int, int, float]] = []
                j = 0
                while j < est_len:
                    if _is_ascii_word_id(int(cand_l[j])):
                        s = j
                        j += 1
                        while j < est_len:
                            tid = int(cand_l[j])
                            if _is_ascii_word_id(tid):
                                j += 1
                            elif (
                                tid == 39
                                and (j + 1) < est_len
                                and _is_ascii_letter_id(int(cand_l[j - 1]))
                                and _is_ascii_letter_id(int(cand_l[j + 1]))
                            ):
                                j += 1
                            else:
                                break
                        u_scores = score_l[s:j]
                        if (j - s) >= 2:
                            u_score = 0.5 * (sum(u_scores) / float(len(u_scores))) + 0.5 * min(u_scores)
                        else:
                            u_score = float(u_scores[0])
                        units.append((s, j, u_score))
                    else:
                        units.append((j, j + 1, float(score_l[j])))
                        j += 1

                units.sort(key=lambda u: u[2], reverse=True)
                locked_cnt = 0
                for s, e, _ in units:
                    if locked_cnt >= target_locked:
                        break
                    new_locked[s:e] = True
                    locked_cnt += e - s

        for j in range(est_len):
            if bool(prev_locked[j].item()):
                if (not bool(new_locked[j].item())) or (int(cand_ids[j].item()) != int(prev_ids[j].item())):
                    revisions += 1

        locked_bool[i, :est_len] = new_locked
        locked_ids[i, :est_len] = torch.where(
            new_locked,
            cand_ids,
            torch.full((est_len,), int(pad_idx), device=locked_ids.device, dtype=torch.long),
        )
    return revisions


def _compute_rarity_pointer_loss(
    ptr_w_cond: Optional[torch.Tensor],
    p_copy: torch.Tensor,
    tgt_ids: torch.Tensor,
    valid_slot: torch.Tensor,
    active_valid: torch.Tensor,
    t_w_active: torch.Tensor,
    a_ids: Optional[torch.Tensor],
    a_mask: Optional[torch.Tensor],
    vocab_size: int,
    boost_alnum_ptr: bool = False,
    boost_ptr_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rarity-weighted pointer alignment + copy-gate BCE supervision."""
    device = p_copy.device
    if (
        a_ids is None
        or a_mask is None
        or ptr_w_cond is None
        or ptr_w_cond.ndim != 3
        or a_ids.size(1) == 0
        or ptr_w_cond.size(2) != a_ids.size(1)
    ):
        return torch.zeros((), device=device, dtype=torch.float32)

    a_mask_dev = a_mask.to(device=device)
    a_mask_b = a_mask_dev if a_mask_dev.dtype == torch.bool else (a_mask_dev > 0.5)
    a_mask_b = a_mask_b[:, : a_ids.size(1)]
    has_act = a_mask_b.any(dim=1, keepdim=True)
    a_ids_dev = a_ids.to(device=device, dtype=torch.long)
    match_mat = (tgt_ids.unsqueeze(2) == a_ids_dev.unsqueeze(1)) & a_mask_b.unsqueeze(1)
    has_match = match_mat.any(dim=-1) & active_valid

    if bool(has_match.any()):
        p_match_cond = (ptr_w_cond.float() * match_mat.float()).sum(dim=-1).clamp(min=1e-6)
        loss_ptr_align = -torch.log(p_match_cond[has_match]).mean()
    else:
        loss_ptr_align = torch.zeros((), device=device, dtype=torch.float32)

    valid_toks = tgt_ids[valid_slot]
    if valid_toks.numel() > 0:
        tok_counts = torch.bincount(valid_toks.clamp(0, vocab_size - 1), minlength=vocab_size)
        batch_occ = tok_counts[tgt_ids.clamp(0, vocab_size - 1)]
        med_occ = float(tok_counts[valid_toks.clamp(0, vocab_size - 1)].float().median().item())
    else:
        batch_occ = torch.zeros_like(tgt_ids)
        med_occ = 0.0
    ctx_occ = match_mat.sum(dim=-1)
    is_rare_match = has_match & ((batch_occ.float() <= med_occ) | (batch_occ <= 2)) & (ctx_occ <= 3)
    if boost_ptr_mask is not None:
        is_boosted = boost_ptr_mask.to(device=device, dtype=torch.bool)
        is_rare_match = is_rare_match | (has_match & is_boosted & (ctx_occ <= 6))
    elif bool(boost_alnum_ptr):
        is_digit_or_upper = ((tgt_ids >= 48) & (tgt_ids <= 57)) | ((tgt_ids >= 65) & (tgt_ids <= 90))
        is_rare_match = is_rare_match | (has_match & is_digit_or_upper & (ctx_occ <= 6))
    other_match = has_match & (~is_rare_match)

    tgt_p = torch.full_like(p_copy.float(), 0.05)
    w_ptr = torch.full_like(p_copy.float(), 0.25)
    tgt_p = torch.where(other_match, torch.full_like(tgt_p, 0.35), tgt_p)
    w_ptr = torch.where(other_match, torch.full_like(w_ptr, 0.50), w_ptr)
    tgt_p = torch.where(is_rare_match, torch.full_like(tgt_p, 0.85), tgt_p)
    w_ptr = torch.where(is_rare_match, torch.full_like(w_ptr, 1.50), w_ptr)

    gate_mask = active_valid & has_act
    if bool(gate_mask.any()):
        p_clamped = p_copy.float().clamp(1e-5, 1.0 - 1e-5)
        bce = -(tgt_p * torch.log(p_clamped) + (1.0 - tgt_p) * torch.log1p(-p_clamped))
        loss_ptr_gate = (bce * t_w_active * w_ptr)[gate_mask].mean()
    else:
        loss_ptr_gate = torch.zeros((), device=device, dtype=torch.float32)

    return 0.12 * loss_ptr_align + 0.08 * loss_ptr_gate


@torch.no_grad()
def compute_char_prototypes_32d(
    chunk_ids: torch.Tensor,
    chunk_h_sub: torch.Tensor,
    chunk_len: torch.Tensor,
    vocab_size: int,
    encoder: Optional[Any] = None,
    pad_id: int = 256,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Compute exact physical 32-D mean coordinate `(vocab_size, d_sub)` (CPU float32)."""
    v_size = int(vocab_size)
    p_id = int(pad_id)
    if chunk_ids.ndim != 2 or chunk_h_sub.ndim != 3:
        raise ValueError(
            f"Expected chunk_ids (N, L) and chunk_h_sub (N, L, d_sub), "
            f"got {tuple(chunk_ids.shape)} and {tuple(chunk_h_sub.shape)}"
        )
    seq_len = int(chunk_ids.size(1))
    d_sub = int(chunk_h_sub.size(-1))

    lens_cpu = chunk_len.detach().to(device="cpu", dtype=torch.long).clamp(0, seq_len)
    valid_mask = torch.arange(seq_len, dtype=torch.long).unsqueeze(0) < lens_cpu.unsqueeze(1)
    flat_ids = chunk_ids.detach().to(device="cpu", dtype=torch.long)[valid_mask]
    flat_h = chunk_h_sub.detach().to(device="cpu", dtype=torch.float64)[valid_mask]

    in_range = (flat_ids >= 0) & (flat_ids < v_size)
    flat_ids = flat_ids[in_range]
    flat_h = flat_h[in_range]

    sum_buf = torch.zeros((v_size, d_sub), dtype=torch.float64)
    cnt_buf = torch.zeros((v_size,), dtype=torch.float64)
    if flat_ids.numel() > 0:
        sum_buf.index_add_(0, flat_ids, flat_h)
        cnt_buf.index_add_(0, flat_ids, torch.ones(flat_ids.size(0), dtype=torch.float64))

    proto_phys = torch.zeros((v_size, d_sub), dtype=torch.float32)
    seen = cnt_buf > 0.0
    if bool(seen.any()):
        proto_phys[seen] = (sum_buf[seen] / cnt_buf[seen].unsqueeze(-1)).to(dtype=torch.float32)

    unseen_ids = torch.nonzero(~seen, as_tuple=False).squeeze(-1)
    if unseen_ids.numel() > 0:
        if encoder is not None:
            if device is not None:
                enc_dev = torch.device(device)
            else:
                try:
                    enc_dev = next(encoder.parameters()).device
                except (StopIteration, AttributeError):
                    enc_dev = torch.device("cpu")
            for start in range(0, int(unseen_ids.numel()), 512):
                batch_u = unseen_ids[start : start + 512]
                ids_in = batch_u.to(device=enc_dev, dtype=torch.long).unsqueeze(1)
                ones = torch.ones_like(ids_in, dtype=torch.long)
                enc_out = encoder.encode_dual(
                    ids_in, attention_mask=ones, return_hidden=False, center_subspace=True
                )
                proto_phys[batch_u] = enc_out["h_sub"][:, 0, :].detach().to(device="cpu", dtype=torch.float32)
        elif bool(seen.any()):
            proto_phys[unseen_ids] = proto_phys[seen].mean(dim=0)

    if 0 <= p_id < v_size:
        proto_phys[p_id].zero_()
    return proto_phys


class ExactSpanPointerSimplex(nn.Module):
    """Position-invariant (Graveyard #040) content span pointer on the V-way probability simplex."""

    def __init__(
        self,
        d_flow: int = 512,
        d_ctx: int = 1024,
        d_ptr: int = 128,
        vocab_size: int = 8000,
        init_sink_logit: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_flow = int(d_flow)
        self.d_ctx = int(d_ctx)
        self.d_ptr = int(d_ptr)
        self.vocab_size = int(vocab_size)

        self.q_norm = nn.LayerNorm(self.d_flow)
        self.k_norm = nn.LayerNorm(self.d_ctx)
        self.q_proj = nn.Linear(self.d_flow, self.d_ptr)
        self.k_proj = nn.Linear(self.d_ctx, self.d_ptr)
        self.sink_logit = nn.Parameter(
            torch.full((1, 1, 1), float(init_sink_logit), dtype=torch.float32)
        )

    @staticmethod
    def fuse(p_gen: torch.Tensor, p_ptr: torch.Tensor, p_copy: torch.Tensor) -> torch.Tensor:
        """Exact pointer-generator fusion on Delta^{V-1}."""
        return (1.0 - p_copy.float()) * p_gen.float() + p_copy.float() * p_ptr.float()

    def forward(
        self,
        h_dec: torch.Tensor,
        a_tokens: torch.Tensor,
        a_ids: torch.Tensor,
        a_mask: torch.Tensor,
        return_details: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        bsz, seq_len, _ = h_dec.shape
        device = h_dec.device
        if a_tokens.size(1) == 0:
            zeros_ptr = torch.zeros((bsz, seq_len, self.vocab_size), device=device, dtype=torch.float32)
            zeros_p = torch.zeros((bsz, seq_len, 1), device=device, dtype=torch.float32)
            if return_details:
                empty_w = torch.zeros((bsz, seq_len, 0), device=device, dtype=torch.float32)
                return zeros_ptr, zeros_p, {"w_cond": empty_w, "logits_active": empty_w}
            return zeros_ptr, zeros_p

        q_in = h_dec.to(dtype=self.q_proj.weight.dtype)
        k_in = a_tokens.to(device=device, dtype=self.k_proj.weight.dtype)
        q_ptr = self.q_proj(self.q_norm(q_in)).float()
        k_ptr = self.k_proj(self.k_norm(k_in)).float()

        active_raw = a_mask.to(device=device)
        active_bool = active_raw.bool() if active_raw.dtype == torch.bool else (active_raw > 0.5)
        has_active = active_bool.any(dim=1).float().view(bsz, 1, 1)

        logits_active = torch.matmul(q_ptr, k_ptr.transpose(-2, -1)) * (self.d_ptr ** -0.5)
        logits_active = logits_active.masked_fill(~active_bool.unsqueeze(1), -1e9)
        sink_expanded = self.sink_logit.float().expand(bsz, seq_len, 1)

        weights = F.softmax(torch.cat([logits_active, sink_expanded], dim=-1), dim=-1)
        p_copy = (1.0 - weights[..., -1:]).clamp(0.0, 1.0) * has_active

        w_cond = F.softmax(logits_active, dim=-1) * active_bool.unsqueeze(1).float() * has_active
        p_ptr = torch.zeros((bsz, seq_len, self.vocab_size), device=device, dtype=torch.float32)
        idx = a_ids.to(device=device, dtype=torch.long).clamp(0, self.vocab_size - 1)
        idx_exp = idx.unsqueeze(1).expand(bsz, seq_len, a_tokens.size(1))
        p_ptr.scatter_add_(dim=-1, index=idx_exp, src=w_cond)

        if return_details:
            return p_ptr, p_copy, {"w_cond": w_cond, "logits_active": logits_active}
        return p_ptr, p_copy


class Revisable32DFlowV43(AnchorLockingBrocaFlowV4):
    """Arm A (v43_32d_revisable): Pure-z_god 32-D Anchor Flow with prototype snapping & revision."""

    def __init__(
        self,
        d_sub: int = 32,
        d_z: int = 1024,
        d_model: int = 1024,
        d_macro: int = 1024,
        d_ctx: int = 1024,
        d_flow: int = 512,
        slot_bottleneck_dim: int = 256,
        num_sem_slots: int = 0,
        d_ptr: int = 128,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_mult: int = 4,
        vocab_size: int = 8000,
        max_beats: int = 16,
        sub_mean: Optional[torch.Tensor] = None,
        sub_std: Optional[torch.Tensor] = None,
        proto_unit: Optional[torch.Tensor] = None,
        tok_emb_unit: Optional[torch.Tensor] = None,
        char_proto_phys: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(
            d_sub=d_sub, d_z=d_z, d_model=d_model, d_macro=d_macro, d_ctx=d_ctx, d_flow=d_flow,
            slot_bottleneck_dim=slot_bottleneck_dim, num_sem_slots=num_sem_slots, d_ptr=d_ptr,
            n_layers=n_layers, n_heads=n_heads, ffn_mult=ffn_mult, vocab_size=vocab_size,
            max_beats=max_beats, sub_mean=sub_mean, sub_std=sub_std, proto_unit=proto_unit,
            tok_emb_unit=tok_emb_unit,
        )
        self.register_buffer("char_proto_wht", torch.zeros((self.vocab_size, self.d_sub), dtype=torch.float32))
        if char_proto_phys is not None:
            self.set_char_proto_phys(char_proto_phys)

    @torch.no_grad()
    def set_char_proto_phys(self, proto_phys: torch.Tensor, pad_id: int = 256) -> None:
        p = proto_phys.detach().to(device=self.char_proto_wht.device, dtype=torch.float32)
        if p.shape != (self.vocab_size, self.d_sub):
            raise ValueError(f"Expected proto_phys {(self.vocab_size, self.d_sub)}, got {tuple(p.shape)}")
        p_wht = self.whiten_sub(p)
        if 0 <= int(pad_id) < self.vocab_size:
            zero_wht = self.whiten_sub(torch.zeros((1, self.d_sub), device=p.device, dtype=torch.float32)).squeeze(0)
            p_wht[int(pad_id)] = zero_wht
        self.char_proto_wht.copy_(p_wht)

    def compute_loss(
        self,
        target_ids: torch.Tensor,
        target_h_sub: torch.Tensor,
        valid_len: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
        translator: Optional[ContinuousToTextTranslator32DCUDA] = None,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_h_sub: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        full_mask_prob: float = 0.30,
        sc_prob: float = 0.0,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
        a_ids: Optional[torch.Tensor] = None,
        z_chunk_clean_wht: Optional[torch.Tensor] = None,
        sem_slots_clean: Optional[torch.Tensor] = None,
        stutter_weight: float = 0.50,
        locked_corrupt_prob: float = 0.12,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        _ = sc_prob  # Locked-only self-conditioning is always used in v4.3 Arm A
        if translator is None:
            raise ValueError("translator must be provided")
        if self.num_sem_slots == 0:
            sem_slots = None
            sem_slot_valid = None
            sem_slots_clean = None
        bsz = z_chunk_wht.size(0)
        device = z_chunk_wht.device
        v_len = valid_len.to(device=device, dtype=torch.long).clamp(min=1, max=max_canvas_len)
        l_item_canvas = torch.maximum((v_len + int(canvas_margin)).clamp(min=4, max=max_canvas_len), v_len)
        l_cap = int(l_item_canvas.max().item())

        tgt_h = target_h_sub.to(device=device, dtype=torch.float32)
        tgt_ids = target_ids.to(device=device, dtype=torch.long)
        tgt_h = F.pad(tgt_h, (0, 0, 0, l_cap - tgt_h.size(1)), value=0.0) if tgt_h.size(1) < l_cap else tgt_h[:, :l_cap]
        tgt_ids = F.pad(tgt_ids, (0, l_cap - tgt_ids.size(1)), value=int(pad_token_id)) if tgt_ids.size(1) < l_cap else tgt_ids[:, :l_cap]

        pos = torch.arange(l_cap, device=device).unsqueeze(0)
        valid_slot = pos < v_len.unsqueeze(1)
        canvas_bool = pos < l_item_canvas.unsqueeze(1)
        tail_slot = (~valid_slot) & canvas_bool
        canvas_mask = canvas_bool.float()

        h_tgt_phys = torch.where(valid_slot.unsqueeze(-1), tgt_h, torch.zeros_like(tgt_h))
        x_1 = self.whiten_sub(h_tgt_phys)

        # 30% full-mask + 70% cosine-ratio partial locking
        locked_bool = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        is_full_mask = torch.rand(bsz, device=device) < float(full_mask_prob)
        for b in range(bsz):
            l_b = int(v_len[b].item())
            if (not bool(is_full_mask[b].item())) and l_b >= 2:
                u = float(torch.rand((), device=device).item())
                r = max(0.15, min(0.95, math.cos(u * math.pi * 0.5)))
                n_lock = min(max(1, int(round((1.0 - r) * l_b))), l_b - 1)
                locked_bool[b, torch.randperm(l_b, device=device)[:n_lock]] = True

        # Locked-char revision corruption (locked_corrupt_prob=0.12)
        corrupt_bool = locked_bool & (torch.rand((bsz, l_cap), device=device) < float(locked_corrupt_prob))
        corrupt_ids = _sample_corrupt_ids(tgt_ids, self.vocab_size, int(pad_token_id))
        locked_ids = torch.where(
            locked_bool,
            torch.where(corrupt_bool, corrupt_ids, tgt_ids),
            torch.full_like(tgt_ids, int(pad_token_id)),
        )
        x_locked_proto = F.embedding(locked_ids.clamp(0, self.vocab_size - 1), self.char_proto_wht.float())

        x_0 = torch.randn_like(x_1)
        t_row = torch.rand(bsz, device=device, dtype=torch.float32)
        x_t_u = (1.0 - t_row.view(bsz, 1, 1)) * x_0 + t_row.view(bsz, 1, 1) * x_1
        x_t = torch.where(locked_bool.unsqueeze(-1), x_locked_proto + 0.02 * torch.randn_like(x_1), x_t_u)
        t_slot = torch.where(locked_bool, torch.ones((bsz, l_cap), device=device, dtype=torch.float32), t_row.unsqueeze(1).expand(bsz, l_cap))

        # Locked-only self-conditioning (ZERO averaged x1_pred on unlocked positions)
        x1_sc = torch.where(locked_bool.unsqueeze(-1), x_locked_proto, torch.zeros_like(x_1))
        sc_flag = locked_bool.float()

        x1_pred, valid_gate_logits, aux = self.forward(
            x_t, t_slot, canvas_mask, z_chunk_wht, sem_slots=sem_slots, sem_slot_valid=sem_slot_valid,
            z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
            x1_sc=x1_sc, sc_flag=sc_flag, locked_mask=locked_bool.float(), locked_ids=locked_ids, l_ref=v_len,
        )
        h_phys, p_copy = aux["h_phys"], aux["p_copy"].squeeze(-1)

        unlocked_valid = valid_slot & (~locked_bool)
        unlocked_tail = tail_slot & (~locked_bool)
        unlocked_canvas = canvas_bool & (~locked_bool)
        clean_locked = locked_bool & (~corrupt_bool)
        active_valid = unlocked_valid | corrupt_bool

        w_slot = active_valid.float() + 0.20 * unlocked_tail.float()
        loss_x1 = ((x1_pred.float() - x_1.float()).pow(2).mean(dim=-1) * w_slot).sum() / w_slot.sum().clamp(min=1.0)

        x1_eff = torch.where(clean_locked.unsqueeze(-1), x_1.float(), x1_pred.float())
        adj_mask = (valid_slot[:, :-1] & valid_slot[:, 1:] & ((~clean_locked[:, :-1]) | (~clean_locked[:, 1:]))) if l_cap > 1 else torch.zeros((bsz, 0), device=device, dtype=torch.bool)
        loss_adj = (((x1_eff[:, 1:] - x1_eff[:, :-1]) - (x_1.float()[:, 1:] - x_1.float()[:, :-1])).pow(2).mean(dim=-1) * adj_mask.float()).sum() / adj_mask.float().sum().clamp(min=1.0) if bool(adj_mask.any()) else torch.zeros((), device=device, dtype=torch.float32)

        cos_sim = F.cosine_similarity(h_phys.float(), h_tgt_phys.float(), dim=-1, eps=1e-6)
        loss_cos = (1.0 - cos_sim[active_valid]).mean() if bool(active_valid.any()) else torch.zeros((), device=device, dtype=torch.float32)

        h_for_trans = torch.where(valid_slot.unsqueeze(-1), h_phys.float(), torch.zeros_like(h_phys.float()))
        vocab_logits, _ = translator(h_for_trans, apply_neighbor_jitter=False)
        t_w = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap)
        t_w_active = torch.where(corrupt_bool, torch.ones_like(t_w), t_w)
        ce_active = (F.cross_entropy(vocab_logits.float()[active_valid], tgt_ids[active_valid], reduction="none") * t_w_active[active_valid]).mean() if bool(active_valid.any()) else torch.zeros((), device=device, dtype=torch.float32)
        ce_clean_lock = F.cross_entropy(vocab_logits.float()[clean_locked], tgt_ids[clean_locked]) if bool(clean_locked.any()) else torch.zeros((), device=device, dtype=torch.float32)
        loss_trans_ce = ce_active + 0.15 * ce_clean_lock

        if l_cap > 1:
            pair_valid = valid_slot[:, :-1] & valid_slot[:, 1:] & ((~clean_locked[:, :-1]) | (~clean_locked[:, 1:]))
            stut_mask = pair_valid & (tgt_ids[:, :-1] != tgt_ids[:, 1:])
            if bool(stut_mask.any()):
                vocab_probs = F.softmax(vocab_logits.float(), dim=-1)
                adj_coll = (vocab_probs[:, :-1, :] * vocab_probs[:, 1:, :]).sum(dim=-1)
                t_pair = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap - 1)
                loss_stutter = (adj_coll * t_pair)[stut_mask].mean()
            else:
                loss_stutter = torch.zeros((), device=device, dtype=torch.float32)
        else:
            loss_stutter = torch.zeros((), device=device, dtype=torch.float32)

        loss_ptr = _compute_rarity_pointer_loss(
            aux.get("ptr_w_cond"), p_copy, tgt_ids, valid_slot, active_valid, t_w_active,
            a_ids, a_mask, self.vocab_size,
        )
        loss_gate = F.binary_cross_entropy_with_logits(valid_gate_logits.float()[unlocked_canvas], valid_slot.float()[unlocked_canvas]) if bool(unlocked_canvas.any()) else torch.zeros((), device=device, dtype=torch.float32)

        if length_predictor is not None:
            z_len_in = z_chunk_clean_wht if z_chunk_clean_wht is not None else z_chunk_wht
            sem_len_in = sem_slots_clean if sem_slots_clean is not None else sem_slots
            pred_len = length_predictor(
                z_len_in, sem_slots=sem_len_in, sem_slot_valid=sem_slot_valid,
                z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
            )
            loss_len = F.smooth_l1_loss(pred_len.float(), v_len.float(), beta=1.5)
        else:
            loss_len = torch.zeros((), device=device, dtype=torch.float32)

        total_loss = (
            1.0 * loss_x1 + 0.5 * loss_adj + 0.5 * loss_cos + 0.75 * loss_trans_ce
            + 0.5 * loss_gate + 0.1 * loss_len + float(stutter_weight) * loss_stutter + loss_ptr
        )
        mean_p_copy = float(p_copy[active_valid].mean().detach().item()) if bool(active_valid.any()) else 0.0
        corrupt_frac = float((corrupt_bool.float().sum() / locked_bool.float().sum().clamp(min=1.0)).item()) if bool(locked_bool.any()) else 0.0
        metrics = {
            "loss_total": float(total_loss.detach().item()), "loss_x1": float(loss_x1.detach().item()),
            "loss_adj": float(loss_adj.detach().item()), "loss_cos": float(loss_cos.detach().item()),
            "loss_trans_ce": float(loss_trans_ce.detach().item()), "loss_gate": float(loss_gate.detach().item()),
            "loss_len": float(loss_len.detach().item()), "loss_stutter": float(loss_stutter.detach().item()),
            "loss_ptr": float(loss_ptr.detach().item()), "mean_p_copy": mean_p_copy,
            "locked_frac": float((locked_bool.float().sum() / valid_slot.float().sum().clamp(min=1.0)).item()),
            "corrupt_frac": corrupt_frac,
        }
        return total_loss, metrics

    @torch.no_grad()
    def sample_batch_revisable(
        self,
        z_chunk_wht: torch.Tensor,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
        translator: Optional[ContinuousToTextTranslator32DCUDA] = None,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_h_sub: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        num_rounds: int = 4,
        ode_steps_per_round: int = 6,
        warm_start_t: float = 0.50,
        revision_enabled: bool = True,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        valid_threshold: float = 0.5,
        pad_token_id: int = 256,
        tokenizer: Optional[Any] = None,
        generator: Optional[torch.Generator] = None,
        return_round_trace: bool = False,
    ) -> Dict[str, Any]:
        if translator is None:
            raise ValueError("translator must be provided")
        if self.num_sem_slots == 0:
            sem_slots, sem_slot_valid = None, None
        bsz, device = z_chunk_wht.size(0), z_chunk_wht.device
        max_ref = max(1, int(max_canvas_len) - int(canvas_margin))

        if length_predictor is not None:
            pred_len = length_predictor(
                z_chunk_wht, sem_slots=sem_slots, sem_slot_valid=sem_slot_valid,
                z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
            ).float()
        elif true_len is not None:
            pred_len = true_len.to(device=device, dtype=torch.float32)
        else:
            pred_len = torch.full((bsz,), float(max_ref), device=device, dtype=torch.float32)

        if use_true_len:
            if true_len is None:
                raise ValueError("true_len must be provided when use_true_len=True")
            l_ref = true_len.to(device=device, dtype=torch.long).clamp(min=1, max=max_canvas_len)
        else:
            l_ref = pred_len.round().long().clamp(min=1, max=max_ref)

        l_item_canvas = torch.maximum((l_ref + int(canvas_margin)).clamp(min=4, max=max_canvas_len), l_ref)
        l_canvas_max = int(l_item_canvas.max().item())
        canvas_bool = torch.arange(l_canvas_max, device=device).unsqueeze(0) < l_item_canvas.unsqueeze(1)
        canvas_mask = canvas_bool.float()
        pad_idx = int(pad_token_id) if 0 <= int(pad_token_id) < self.vocab_size else (self.vocab_size - 1)

        locked_bool = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.bool)
        locked_ids = torch.full((bsz, l_canvas_max), pad_idx, device=device, dtype=torch.long)
        x_locked_wht = F.embedding(locked_ids.clamp(0, self.vocab_size - 1), self.char_proto_wht.float())
        x_prev_end = torch.zeros((bsz, l_canvas_max, self.d_sub), device=device, dtype=torch.float32)
        last_gate_logits = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)
        last_x1_pred = torch.zeros((bsz, l_canvas_max, self.d_sub), device=device, dtype=torch.float32)

        n_rounds = max(1, int(num_rounds))
        steps = max(1, int(ode_steps_per_round))
        p_copy_sum, p_copy_cnt = 0.0, 0
        total_revisions = 0
        final_overridden = torch.zeros_like(locked_bool)
        round_trace: List[Dict[str, torch.Tensor]] = []
        x_cur = torch.zeros((bsz, l_canvas_max, self.d_sub), device=device, dtype=torch.float32)

        for r_idx in range(n_rounds):
            t_start = 0.0 if r_idx == 0 else max(0.0, min(0.95, float(warm_start_t)))
            dt = (1.0 - t_start) / float(steps)
            noise = torch.randn((bsz, l_canvas_max, self.d_sub), device=device, dtype=torch.float32, generator=generator)
            x_cur_u = noise if r_idx == 0 else (t_start * x_prev_end + (1.0 - t_start) * noise)
            x_cur = torch.where(locked_bool.unsqueeze(-1), x_locked_wht, x_cur_u)

            # Locked-only self-conditioning (exact snapped prototypes on locked positions, zero on unlocked)
            x1_sc = torch.where(locked_bool.unsqueeze(-1), x_locked_wht, torch.zeros_like(x_cur))
            sc_flag = locked_bool.float()

            for m in range(steps):
                t_m = t_start + (1.0 - t_start) * float(m) / float(steps)
                t_slot = torch.where(
                    locked_bool,
                    torch.ones((bsz, l_canvas_max), device=device, dtype=torch.float32),
                    torch.full((bsz, l_canvas_max), t_m, device=device, dtype=torch.float32),
                )
                x1_pred, gate_logits, aux = self.forward(
                    x_cur, t_slot, canvas_mask, z_chunk_wht, sem_slots=sem_slots, sem_slot_valid=sem_slot_valid,
                    z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens,
                    ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
                    x1_sc=x1_sc, sc_flag=sc_flag, locked_mask=locked_bool.float(), locked_ids=locked_ids, l_ref=l_ref,
                )
                p_copy_sum += float(aux["p_copy"].squeeze(-1)[canvas_bool].mean().item())
                p_copy_cnt += 1
                x_next = x_cur + ((x1_pred.float() - x_cur) / max(1.0 - t_m, 1e-4)) * dt
                x_cur = torch.where(locked_bool.unsqueeze(-1), x_locked_wht, x_next)
                last_x1_pred = x1_pred.float()
                last_gate_logits = gate_logits.float()

            h_phys_all = self.unwhiten_sub(last_x1_pred) * canvas_mask.unsqueeze(-1)
            fresh_logits, _ = translator(h_phys_all, apply_neighbor_jitter=False)
            fresh_probs = F.softmax(fresh_logits.float(), dim=-1)
            best_prob, best_id = fresh_probs.max(dim=-1)
            agree_prob = fresh_probs.gather(-1, locked_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)).squeeze(-1)

            x_post_ode = x_cur.clone() if return_round_trace else None
            if r_idx < n_rounds - 1:
                total_revisions += _revisable_round_rerank(
                    locked_bool, locked_ids, best_prob, best_id, agree_prob,
                    l_ref, r_idx, n_rounds, pad_idx, bool(revision_enabled),
                )
                x_locked_wht = F.embedding(locked_ids.clamp(0, self.vocab_size - 1), self.char_proto_wht.float())
                x_prev_end = torch.where(locked_bool.unsqueeze(-1), x_locked_wht, x_cur)
                if return_round_trace and x_post_ode is not None:
                    round_trace.append({
                        "x_cur": x_post_ode, "locked_mask": locked_bool.clone(),
                        "locked_ids": locked_ids.clone(), "x_locked_wht": x_locked_wht.clone(),
                    })
            else:
                if bool(revision_enabled):
                    rev_final = locked_bool & (best_id != locked_ids) & (best_prob > agree_prob + 0.15)
                    if bool(rev_final.any()):
                        total_revisions += int(rev_final.sum().item())
                        locked_ids = torch.where(rev_final, best_id, locked_ids)
                        x_locked_wht = F.embedding(locked_ids.clamp(0, self.vocab_size - 1), self.char_proto_wht.float())
                if return_round_trace and x_post_ode is not None:
                    round_trace.append({
                        "x_cur": x_post_ode, "locked_mask": locked_bool.clone(),
                        "locked_ids": locked_ids.clone(), "x_locked_wht": x_locked_wht.clone(),
                    })

        h_phys_final = self.unwhiten_sub(torch.where(locked_bool.unsqueeze(-1), x_locked_wht, x_cur)) * canvas_mask.unsqueeze(-1)
        final_logits, trans_valid_logits = translator(h_phys_final, apply_neighbor_jitter=False)
        final_probs = F.softmax(final_logits.float(), dim=-1)
        raw_confs, raw_ids = final_probs.max(dim=-1)
        # Preserve locked_ids on locked slots (including any final-round revisions applied above)
        locked_confs = final_probs.gather(-1, locked_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)).squeeze(-1)
        raw_ids = torch.where(locked_bool, locked_ids, raw_ids)
        raw_confs = torch.where(locked_bool, locked_confs, raw_confs)

        trans_valid_prob = (
            F.softmax(trans_valid_logits.float(), dim=-1)[..., 1]
            if (trans_valid_logits.ndim == 3 and trans_valid_logits.size(-1) == 2)
            else torch.sigmoid(trans_valid_logits.float().squeeze(-1))
        )
        comb_valid = 0.5 * (trans_valid_prob + torch.sigmoid(last_gate_logits))

        gen_ids = torch.full((bsz, l_canvas_max), int(pad_token_id), device=device, dtype=torch.long)
        gen_lens = torch.ones(bsz, device=device, dtype=torch.long)
        gen_confs = torch.zeros(bsz, device=device, dtype=torch.float32)
        gen_texts: List[str] = []
        for i in range(bsz):
            if use_true_len:
                n_keep = int(l_ref[i].item())
            else:
                cap_i, n_keep = int(l_item_canvas[i].item()), 0
                for j in range(cap_i):
                    if j >= 1 and (float(comb_valid[i, j].item()) < valid_threshold or int(raw_ids[i, j].item()) == pad_idx):
                        break
                    n_keep = j + 1
                n_keep = max(1, n_keep)
            gen_lens[i] = n_keep
            gen_ids[i, :n_keep] = raw_ids[i, :n_keep]
            gen_confs[i] = raw_confs[i, :n_keep].mean()
            gen_texts.append(self._decode_ids(tokenizer, gen_ids[i, :n_keep].tolist()))

        out: Dict[str, Any] = {
            "gen_ids": gen_ids, "gen_lens": gen_lens, "pred_len": pred_len, "h_phys_gen": h_phys_final,
            "gen_texts": gen_texts, "gen_confs": gen_confs,
            "mean_p_copy": p_copy_sum / max(1, p_copy_cnt),
            "mean_revisions_per_beat": float(total_revisions) / float(max(1, bsz)),
        }
        if return_round_trace:
            out["round_trace"] = round_trace
        return out


class StabilizedBidirBrocaBlock(nn.Module):
    """BF16-hardened BidirBrocaBlock (#098) with FP32 per-head QK-Norm & bounded gated AdaLN.

    Eliminates the 6th-order attention-logit blowup (`sa_scores ~ ||W_q||*||W_k||*||W_adaln||^2*||W_cond||^4`)
    observed past 20k steps at sustained high LR in 8-layer BF16 training while preserving immediate
    step-0 gradient flow (`gate = sigmoid(0) = 0.5`, `|1 + scale| <= 1.5`).
    """

    def __init__(self, d_flow: int = 512, n_heads: int = 8, ffn_mult: int = 4) -> None:
        super().__init__()
        if d_flow % n_heads != 0:
            raise ValueError(f"d_flow ({d_flow}) must be divisible by n_heads ({n_heads})")
        self.d_flow = int(d_flow)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_flow // self.n_heads

        self.norm_sa = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.sa_qkv = nn.Linear(self.d_flow, 3 * self.d_flow)
        self.sa_q_norm = nn.LayerNorm(self.head_dim)
        self.sa_k_norm = nn.LayerNorm(self.head_dim)
        self.sa_out = nn.Linear(self.d_flow, self.d_flow)

        self.norm_ca = nn.LayerNorm(self.d_flow)
        self.ca_q = nn.Linear(self.d_flow, self.d_flow)
        self.ca_kv = nn.Linear(self.d_flow, 2 * self.d_flow)
        self.ca_q_norm = nn.LayerNorm(self.head_dim)
        self.ca_k_norm = nn.LayerNorm(self.head_dim)
        self.ca_out = nn.Linear(self.d_flow, self.d_flow)

        self.norm_ffn = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_flow, self.d_flow * ffn_mult),
            nn.GELU(),
            nn.Linear(self.d_flow * ffn_mult, self.d_flow),
        )

        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(self.d_flow, 6 * self.d_flow))
        nn.init.normal_(self.adaln[-1].weight, std=1e-3)
        nn.init.zeros_(self.adaln[-1].bias)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        return x.view(b, l, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        b, _, l, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, l, self.d_flow)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        canvas_mask: torch.Tensor,
        kv_bank: torch.Tensor,
        kv_valid: torch.Tensor,
    ) -> torch.Tensor:
        shift_sa, raw_scale_sa, raw_gate_sa, shift_ffn, raw_scale_ffn, raw_gate_ffn = (
            self.adaln(cond_vec).unsqueeze(1).chunk(6, dim=-1)
        )
        scale_sa = 0.5 * torch.tanh(raw_scale_sa)
        gate_sa = torch.sigmoid(raw_gate_sa)
        scale_ffn = 0.5 * torch.tanh(raw_scale_ffn)
        gate_ffn = torch.sigmoid(raw_gate_ffn)

        scale = self.head_dim ** -0.5
        valid_canvas = canvas_mask > 0.5
        mask_3d = valid_canvas.unsqueeze(-1).to(dtype=x.dtype)

        # 1. FP32 QK-normalized masked bidirectional self-attention
        h_sa = self.norm_sa(x) * (1.0 + scale_sa) + shift_sa
        q, k, v = self.sa_qkv(h_sa).chunk(3, dim=-1)
        q, k, v = self._split(q), self._split(k), self._split(v)
        q_f = F.layer_norm(
            q.float(), (self.head_dim,),
            self.sa_q_norm.weight.float(), self.sa_q_norm.bias.float(), self.sa_q_norm.eps,
        )
        k_f = F.layer_norm(
            k.float(), (self.head_dim,),
            self.sa_k_norm.weight.float(), self.sa_k_norm.bias.float(), self.sa_k_norm.eps,
        )
        sa_scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
        sa_scores = sa_scores.masked_fill((~valid_canvas).unsqueeze(1).unsqueeze(2), -1e9)
        sa_attn = torch.matmul(F.softmax(sa_scores, dim=-1).to(v.dtype), v)
        x = (x + gate_sa.to(dtype=x.dtype) * self.sa_out(self._merge(sa_attn))) * mask_3d

        # 2. FP32 QK-normalized cross-attention to conditioning kv_bank
        cq = self._split(self.ca_q(self.norm_ca(x)))
        ck, cv = self.ca_kv(kv_bank).chunk(2, dim=-1)
        cq_f = F.layer_norm(
            cq.float(), (self.head_dim,),
            self.ca_q_norm.weight.float(), self.ca_q_norm.bias.float(), self.ca_q_norm.eps,
        )
        ck_f = F.layer_norm(
            self._split(ck).float(), (self.head_dim,),
            self.ca_k_norm.weight.float(), self.ca_k_norm.bias.float(), self.ca_k_norm.eps,
        )
        ca_scores = torch.matmul(cq_f, ck_f.transpose(-2, -1)) * scale
        ca_scores = ca_scores.masked_fill((~kv_valid.bool()).unsqueeze(1).unsqueeze(2), -1e9)
        ca_attn = torch.matmul(F.softmax(ca_scores, dim=-1).to(cv.dtype), self._split(cv))
        x = (x + self.ca_out(self._merge(ca_attn))) * mask_3d

        # 3. Pre-norm bounded-AdaLN gated residual GELU FFN
        h_ffn = self.norm_ffn(x) * (1.0 + scale_ffn) + shift_ffn
        return (x + gate_ffn.to(dtype=x.dtype) * self.ffn(h_ffn)) * mask_3d


class SimplexFlowBrocaV43(nn.Module):
    """Arm B (v43_simplex_flow): Continuous Flow Matching directly on the V-way simplex Delta^{V-1}."""

    def __init__(
        self,
        d_z: int = 1024,
        d_model: int = 1024,
        d_macro: int = 1024,
        d_ctx: int = 1024,
        d_flow: int = 512,
        d_ptr: int = 128,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_mult: int = 4,
        vocab_size: int = 8000,
        max_beats: int = 16,
        simplex_gamma: float = 4.0,
        simplex_tau: float = 0.20,
        tok_emb_unit: Optional[torch.Tensor] = None,
        stabilize_bf16: bool = False,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_model = int(d_model)
        self.d_macro = int(d_macro)
        self.d_ctx = int(d_ctx)
        self.d_flow = int(d_flow)
        self.d_ptr = int(d_ptr)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.vocab_size = int(vocab_size)
        self.max_beats = int(max_beats)
        self.num_sem_slots = 0
        self.simplex_gamma = float(simplex_gamma)
        self.simplex_tau = float(simplex_tau)
        self.stabilize_bf16 = bool(stabilize_bf16)

        tok_buf = (
            F.normalize(torch.randn(self.vocab_size, self.d_model, dtype=torch.float32), dim=-1)
            if tok_emb_unit is None
            else F.normalize(tok_emb_unit.detach().float(), dim=-1)
        )
        pos_freqs = math.pi * (2.0 ** torch.arange(8, dtype=torch.float32))
        self.register_buffer("tok_emb_unit", tok_buf)
        self.register_buffer("pos_freqs", pos_freqs, persistent=False)

        if tok_emb_unit is not None:
            v_init = self._init_vocab_emb_from_tok(tok_buf)
        else:
            raw = torch.randn(self.vocab_size, self.d_flow, dtype=torch.float32)
            v_init = raw / raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        self.vocab_emb = nn.Parameter(v_init)

        # Pure z_god decoder-internal 4-phrase expansion
        self.z_internal_phrase_proj = nn.Sequential(
            nn.Linear(self.d_z, self.d_flow),
            nn.LayerNorm(self.d_flow),
            nn.SiLU(),
            nn.Linear(self.d_flow, 4 * self.d_flow),
        )
        self.z_internal_phrase_order = nn.Parameter(torch.randn(1, 4, self.d_flow) * 0.02)
        self.z_internal_phrase_summary = nn.Linear(self.d_flow, self.d_flow)

        # Simplex canvas input + locked-only token conditioning + per-slot time conditioning
        self.slot_in_proj = nn.Linear(self.d_flow + 2, self.d_flow)
        self.rel_pos_proj = nn.Linear(16, self.d_flow)
        self.abs_pos_proj = nn.Linear(16, self.d_flow)
        self.locked_tok_proj = nn.Linear(self.d_model, self.d_flow)
        self.time_embed = TimestepEmbedder(self.d_flow)
        self.slot_time_proj = nn.Linear(self.d_flow, self.d_flow)

        # Dual-track + context KV conditioning
        self.chunk_intent_proj = nn.Linear(self.d_z, 4 * self.d_flow)
        self.chunk_feat_proj = nn.Sequential(
            nn.Linear(self.d_z, self.d_flow), nn.SiLU(), nn.Linear(self.d_flow, self.d_flow)
        )
        self.macro_feat_proj = nn.Linear(self.d_macro, self.d_flow)
        self.beat_emb = nn.Embedding(self.max_beats, self.d_flow)
        self.macro_kv_proj = nn.Linear(self.d_flow, 2 * self.d_flow)
        self.ctx_proj = nn.Linear(self.d_ctx, self.d_flow)

        block_cls = StabilizedBidirBrocaBlock if self.stabilize_bf16 else BidirBrocaBlock
        self.blocks = nn.ModuleList(
            [block_cls(self.d_flow, self.n_heads, ffn_mult) for _ in range(self.n_layers)]
        )
        if self.stabilize_bf16:
            self.cond_norm: Optional[nn.LayerNorm] = nn.LayerNorm(self.d_flow)
            self.kv_norm: Optional[nn.LayerNorm] = nn.LayerNorm(self.d_flow)
        else:
            self.cond_norm = None
            self.kv_norm = None
        self.final_norm = nn.LayerNorm(self.d_flow)

        # Simplex vocab readout + valid gate + ExactSpanPointerSimplex
        self.vocab_head = nn.Linear(self.d_flow, self.vocab_size)
        self.valid_gate_head = nn.Linear(self.d_flow, 1)
        self.span_pointer = ExactSpanPointerSimplex(
            d_flow=self.d_flow, d_ctx=self.d_ctx, d_ptr=self.d_ptr, vocab_size=self.vocab_size
        )

    def _init_vocab_emb_from_tok(self, tok_unit: torch.Tensor) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(43097)
        t_cpu = tok_unit.detach().to(device="cpu", dtype=torch.float32)
        if self.d_model == self.d_flow:
            proj = t_cpu
        else:
            mat = torch.randn((self.d_model, self.d_flow), generator=g, dtype=torch.float32)
            if self.d_model >= self.d_flow:
                q, _ = torch.linalg.qr(mat, mode="reduced")
            else:
                q_t, _ = torch.linalg.qr(mat.T, mode="reduced")
                q = q_t.T
            proj = t_cpu @ q
        rms = proj.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        return (proj / rms).to(dtype=torch.float32)

    @torch.no_grad()
    def set_tok_embeddings(self, tok_emb: torch.Tensor, reinit_vocab_emb: bool = False) -> None:
        unit = F.normalize(tok_emb.detach().to(device=self.tok_emb_unit.device, dtype=torch.float32), dim=-1)
        self.tok_emb_unit.copy_(unit)
        if reinit_vocab_emb:
            v_init = self._init_vocab_emb_from_tok(unit).to(device=self.vocab_emb.device, dtype=self.vocab_emb.dtype)
            self.vocab_emb.data.copy_(v_init)

    def build_conditioning(
        self,
        t_global: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = z_chunk_wht.size(0)
        device, dtype = z_chunk_wht.device, z_chunk_wht.dtype

        chunk_tokens = self.chunk_intent_proj(z_chunk_wht).view(bsz, 4, self.d_flow)
        chunk_feat = self.chunk_feat_proj(z_chunk_wht)

        internal_toks = (
            self.z_internal_phrase_proj(z_chunk_wht).view(bsz, 4, self.d_flow)
            + self.z_internal_phrase_order.to(dtype=dtype)
        )
        s_valid = torch.ones((bsz, 4), device=device, dtype=torch.bool)
        sem_summary = self.z_internal_phrase_summary(internal_toks.mean(dim=1))

        if has_macro is None:
            gate = torch.ones(bsz, device=device, dtype=dtype) if z_macro_wht is not None else torch.zeros(bsz, device=device, dtype=dtype)
        else:
            gate = has_macro.to(device=device, dtype=dtype).reshape(bsz)

        macro_in = torch.zeros((bsz, self.d_macro), device=device, dtype=dtype) if z_macro_wht is None else z_macro_wht.to(device=device, dtype=dtype)
        b_idx = torch.zeros(bsz, device=device, dtype=torch.long) if beat_idx is None else beat_idx.to(device=device, dtype=torch.long).clamp(0, self.max_beats - 1)
        macro_sum = self.macro_feat_proj(macro_in) + self.beat_emb(b_idx).to(dtype=dtype)
        macro_tokens = self.macro_kv_proj(macro_sum).view(bsz, 2, self.d_flow) * gate.view(bsz, 1, 1)

        cond_vec = chunk_feat + sem_summary + gate.view(bsz, 1) * macro_sum + self.time_embed(t_global).to(dtype=dtype)
        kv_list = [chunk_tokens, internal_toks, macro_tokens]
        valid_list = [
            torch.ones((bsz, 4), device=device, dtype=torch.bool),
            s_valid,
            (gate > 0.5).view(bsz, 1).expand(bsz, 2),
        ]
        if ctx_tokens is not None and ctx_tokens.size(1) > 0:
            kv_list.append(self.ctx_proj(ctx_tokens.to(device=device, dtype=dtype)))
            valid_list.append(
                torch.ones((bsz, ctx_tokens.size(1)), device=device, dtype=torch.bool)
                if ctx_mask is None
                else (ctx_mask.to(device=device) > 0.5)
            )
        kv_bank = torch.cat(kv_list, dim=1)
        kv_valid = torch.cat(valid_list, dim=1)
        if self.stabilize_bf16 and self.cond_norm is not None and self.kv_norm is not None:
            cond_vec = self.cond_norm(cond_vec)
            kv_bank = self.kv_norm(kv_bank)
        return cond_vec, kv_bank, kv_valid

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        canvas_mask: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        locked_mask: Optional[torch.Tensor] = None,
        locked_ids: Optional[torch.Tensor] = None,
        l_ref: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seq_len, _ = z_t.shape
        device, dtype = z_t.device, z_chunk_wht.dtype
        c_mask = canvas_mask.to(device=device, dtype=torch.float32)
        c_bool = c_mask > 0.5

        lock_bool = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool) if locked_mask is None else (locked_mask.to(device=device) > 0.5)
        lock_f = lock_bool.to(dtype=dtype)

        t_slot = t.to(device=device, dtype=torch.float32).unsqueeze(1).expand(bsz, seq_len) if t.ndim == 1 else t.to(device=device, dtype=torch.float32)
        t_slot = torch.where(lock_bool, torch.ones_like(t_slot), t_slot)
        u_f = (c_bool & (~lock_bool)).float()
        u_cnt = u_f.sum(dim=1)
        t_global = torch.where(
            u_cnt > 0.5,
            (t_slot * u_f).sum(dim=1) / u_cnt.clamp(min=1.0),
            (t_slot * c_bool.float()).sum(dim=1) / c_bool.float().sum(dim=1).clamp(min=1.0),
        )

        ref = c_mask.sum(dim=1).clamp(min=1.0) if l_ref is None else l_ref.to(device=device, dtype=torch.float32).clamp(min=1.0)
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, seq_len)
        rel_pos = pos / (ref - 1.0).clamp(min=1.0).unsqueeze(1)
        freqs = self.pos_freqs.to(device=device, dtype=torch.float32).view(1, 1, -1)
        rel_emb = torch.cat([torch.sin(rel_pos.unsqueeze(-1) * freqs), torch.cos(rel_pos.unsqueeze(-1) * freqs)], dim=-1)
        abs_emb = torch.cat([torch.sin((pos / 32.0).unsqueeze(-1) * freqs), torch.cos((pos / 32.0).unsqueeze(-1) * freqs)], dim=-1)

        p_t = F.softmax(z_t.float() / max(self.simplex_tau, 1e-4), dim=-1)
        h_in_simplex = torch.matmul(p_t.to(dtype=dtype), self.vocab_emb.to(device=device, dtype=dtype))
        slot_feat = torch.cat([h_in_simplex, lock_f.unsqueeze(-1), rel_pos.unsqueeze(-1).to(dtype=dtype)], dim=-1)
        h = self.slot_in_proj(slot_feat) + self.rel_pos_proj(rel_emb.to(dtype=dtype)) + self.abs_pos_proj(abs_emb.to(dtype=dtype))

        if locked_ids is not None:
            tok_vec = F.embedding(
                locked_ids.to(device=device, dtype=torch.long).clamp(0, self.vocab_size - 1),
                self.tok_emb_unit.to(device=device, dtype=dtype),
            )
            h = h + self.locked_tok_proj(tok_vec) * lock_f.unsqueeze(-1)

        t_slot_emb = self.time_embed(t_slot.reshape(-1)).view(bsz, seq_len, self.d_flow).to(dtype=dtype)
        h = (h + self.slot_time_proj(t_slot_emb)) * c_bool.unsqueeze(-1).to(dtype=dtype)

        cond_vec, kv_bank, kv_valid = self.build_conditioning(
            t_global, z_chunk_wht, z_macro_wht=z_macro_wht, has_macro=has_macro,
            beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
        )
        for blk in self.blocks:
            h = blk(h, cond_vec, c_mask, kv_bank, kv_valid)

        h_f32 = self.final_norm(h).float()
        vocab_logits = F.linear(h_f32, self.vocab_head.weight.float(), self.vocab_head.bias.float())
        # Bug Fix (#098): Compute pointer-generator mixture log-probabilities directly in FP32
        # log-space (`log_softmax` + `logaddexp`) instead of `log(p1_hat.clamp(min=1e-7))`,
        # eliminating the -16.12 nats zero-gradient cliff on low-probability target tokens.
        log_p_gen = F.log_softmax(vocab_logits, dim=-1)
        p_gen = torch.exp(log_p_gen)

        if a_tokens is not None and a_ids is not None and a_mask is not None:
            p_ptr, p_copy, ptr_details = self.span_pointer(h_f32, a_tokens, a_ids, a_mask, return_details=True)
            p1_hat = self.span_pointer.fuse(p_gen, p_ptr, p_copy)
            ptr_w_cond = ptr_details["w_cond"]
            if p_ptr.numel() > 0:
                p_c = p_copy.float().clamp(0.0, 1.0 - 1e-6)
                log_gen_term = torch.log1p(-p_c) + log_p_gen
                has_ptr_mass = (p_c > 1e-12) & (p_ptr.float() > 1e-12)
                log_ptr_term = torch.log(p_c.clamp(min=1e-12)) + torch.log(p_ptr.float().clamp(min=1e-12))
                log_p1 = torch.where(has_ptr_mass, torch.logaddexp(log_gen_term, log_ptr_term), log_gen_term)
            else:
                log_p1 = log_p_gen
        else:
            p1_hat = p_gen
            log_p1 = log_p_gen
            p_copy = torch.zeros((bsz, seq_len, 1), device=device, dtype=torch.float32)
            ptr_w_cond = torch.zeros((bsz, seq_len, 0), device=device, dtype=torch.float32)

        valid_gate_logits = F.linear(h_f32, self.valid_gate_head.weight.float(), self.valid_gate_head.bias.float()).squeeze(-1)
        return p1_hat, valid_gate_logits, {
            "vocab_logits": vocab_logits,
            "p_gen": p_gen,
            "log_p1": log_p1,
            "p_copy": p_copy,
            "ptr_w_cond": ptr_w_cond,
        }

    def compute_loss(
        self,
        target_ids: torch.Tensor,
        valid_len: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        full_mask_prob: float = 0.30,
        locked_corrupt_prob: float = 0.12,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
        z_chunk_clean_wht: Optional[torch.Tensor] = None,
        stutter_weight: float = 0.50,
        l_ref_jitter_prob: float = 0.0,
        boost_alnum_ptr: bool = False,
        boost_ptr_mask: Optional[torch.Tensor] = None,
        ptr_loss_scale: float = 1.0,
        len_loss_weights: Optional[torch.Tensor] = None,
        translator: Optional[Any] = None,
        target_h_sub: Optional[torch.Tensor] = None,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
        sem_slots_clean: Optional[torch.Tensor] = None,
        a_h_sub: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        _ = (translator, target_h_sub, sem_slots, sem_slot_valid, sem_slots_clean, a_h_sub)
        bsz = z_chunk_wht.size(0)
        device = z_chunk_wht.device
        pad_idx = int(pad_token_id) if 0 <= int(pad_token_id) < self.vocab_size else (self.vocab_size - 1)
        v_len = valid_len.to(device=device, dtype=torch.long).clamp(min=1, max=max_canvas_len)
        l_item_canvas = torch.maximum((v_len + int(canvas_margin)).clamp(min=4, max=max_canvas_len), v_len)
        l_cap = int(l_item_canvas.max().item())

        tgt_raw = target_ids.to(device=device, dtype=torch.long)
        tgt_raw = F.pad(tgt_raw, (0, l_cap - tgt_raw.size(1)), value=pad_idx) if tgt_raw.size(1) < l_cap else tgt_raw[:, :l_cap]
        pos = torch.arange(l_cap, device=device).unsqueeze(0)
        valid_slot = pos < v_len.unsqueeze(1)
        canvas_bool = pos < l_item_canvas.unsqueeze(1)
        tail_slot = (~valid_slot) & canvas_bool
        canvas_mask = canvas_bool.float()
        tgt_ids = torch.where(valid_slot, tgt_raw.clamp(0, self.vocab_size - 1), torch.full_like(tgt_raw, pad_idx))

        # 30% full-mask + 70% cosine-ratio locking + 12% locked-char revision corruption
        locked_bool = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        is_full_mask = torch.rand(bsz, device=device) < float(full_mask_prob)
        for b in range(bsz):
            l_b = int(v_len[b].item())
            if (not bool(is_full_mask[b].item())) and l_b >= 2:
                u = float(torch.rand((), device=device).item())
                r = max(0.15, min(0.95, math.cos(u * math.pi * 0.5)))
                n_lock = min(max(1, int(round((1.0 - r) * l_b))), l_b - 1)
                locked_bool[b, torch.randperm(l_b, device=device)[:n_lock]] = True

        corrupt_bool = locked_bool & (torch.rand((bsz, l_cap), device=device) < float(locked_corrupt_prob))
        corrupt_ids = _sample_corrupt_ids(tgt_ids, self.vocab_size, pad_idx)
        locked_ids = torch.where(
            locked_bool,
            torch.where(corrupt_bool, corrupt_ids, tgt_ids),
            torch.full_like(tgt_ids, pad_idx),
        )

        # Continuous time t_row: 75% U[0.0, 0.65] + 25% U[0.65, 1.0]
        u_lo = torch.rand(bsz, device=device, dtype=torch.float32) * 0.65
        u_hi = 0.65 + torch.rand(bsz, device=device, dtype=torch.float32) * 0.35
        t_row = torch.where(torch.rand(bsz, device=device) < 0.75, u_lo, u_hi)

        # Memory-efficient simplex-logit interpolant (single (B, L, V) allocation via scatter_add_)
        z_t = torch.randn((bsz, l_cap, self.vocab_size), device=device, dtype=torch.float32)
        z_t.mul_((1.0 - t_row.view(bsz, 1, 1)) * (~locked_bool).float().unsqueeze(-1))
        src_val = torch.where(
            locked_bool,
            torch.full((bsz, l_cap), float(self.simplex_gamma), device=device, dtype=torch.float32),
            (t_row * float(self.simplex_gamma)).unsqueeze(1).expand(bsz, l_cap),
        ).unsqueeze(-1)
        src_idx = torch.where(locked_bool, locked_ids, tgt_ids).unsqueeze(-1)
        z_t.scatter_add_(dim=-1, index=src_idx, src=src_val)
        t_slot = torch.where(locked_bool, torch.ones((bsz, l_cap), device=device, dtype=torch.float32), t_row.unsqueeze(1).expand(bsz, l_cap))

        if float(l_ref_jitter_prob) > 0.0:
            jitter_mask = torch.rand(bsz, device=device) < float(l_ref_jitter_prob)
            delta = torch.randint(0, 2, (bsz,), device=device, dtype=torch.long) * 2 - 1
            l_ref_in = torch.where(
                jitter_mask,
                (v_len + delta).clamp(min=1, max=max_canvas_len),
                v_len,
            )
        else:
            l_ref_in = v_len

        p1_hat, valid_gate_logits, aux = self.forward(
            z_t, t_slot, canvas_mask, z_chunk_wht, z_macro_wht=z_macro_wht, has_macro=has_macro,
            beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens,
            a_ids=a_ids, a_mask=a_mask, locked_mask=locked_bool.float(), locked_ids=locked_ids, l_ref=l_ref_in,
        )
        p_copy = aux["p_copy"].squeeze(-1)

        unlocked_valid = valid_slot & (~locked_bool)
        unlocked_tail = tail_slot & (~locked_bool)
        unlocked_canvas = canvas_bool & (~locked_bool)
        clean_locked = locked_bool & (~corrupt_bool)
        active_valid = unlocked_valid | corrupt_bool

        log_p1 = aux["log_p1"].float()
        loss_ce_valid = F.nll_loss(log_p1[active_valid], tgt_ids[active_valid]) if bool(active_valid.any()) else torch.zeros((), device=device, dtype=torch.float32)
        loss_ce_tail = F.nll_loss(log_p1[unlocked_tail], tgt_ids[unlocked_tail]) if bool(unlocked_tail.any()) else torch.zeros((), device=device, dtype=torch.float32)
        loss_ce_clean_lock = F.nll_loss(log_p1[clean_locked], tgt_ids[clean_locked]) if bool(clean_locked.any()) else torch.zeros((), device=device, dtype=torch.float32)

        if l_cap > 1:
            pair_valid = valid_slot[:, :-1] & valid_slot[:, 1:] & ((~clean_locked[:, :-1]) | (~clean_locked[:, 1:]))
            stut_mask = pair_valid & (tgt_ids[:, :-1] != tgt_ids[:, 1:])
            if bool(stut_mask.any()):
                p1_f = p1_hat.float()
                adj_coll = (p1_f[:, :-1, :] * p1_f[:, 1:, :]).sum(dim=-1)
                t_pair = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap - 1)
                loss_stutter = (adj_coll * t_pair)[stut_mask].mean()
            else:
                loss_stutter = torch.zeros((), device=device, dtype=torch.float32)
        else:
            loss_stutter = torch.zeros((), device=device, dtype=torch.float32)

        t_w = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap)
        t_w_active = torch.where(corrupt_bool, torch.ones_like(t_w), t_w)
        if boost_ptr_mask is not None:
            bm = boost_ptr_mask.to(device=device, dtype=torch.bool)
            bm_cap = F.pad(bm, (0, l_cap - bm.size(1)), value=False) if bm.size(1) < l_cap else bm[:, :l_cap]
            bm_cap = bm_cap & valid_slot
        else:
            bm_cap = None
        loss_ptr = float(ptr_loss_scale) * _compute_rarity_pointer_loss(
            aux.get("ptr_w_cond"), p_copy, tgt_ids, valid_slot, active_valid, t_w_active,
            a_ids, a_mask, self.vocab_size, boost_alnum_ptr=bool(boost_alnum_ptr),
            boost_ptr_mask=bm_cap,
        )
        loss_gate = F.binary_cross_entropy_with_logits(valid_gate_logits.float()[unlocked_canvas], valid_slot.float()[unlocked_canvas]) if bool(unlocked_canvas.any()) else torch.zeros((), device=device, dtype=torch.float32)

        if length_predictor is not None:
            z_len_in = z_chunk_clean_wht if z_chunk_clean_wht is not None else z_chunk_wht
            pred_len = length_predictor(
                z_len_in, sem_slots=None, sem_slot_valid=None, z_macro_wht=z_macro_wht,
                has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
            )
            if len_loss_weights is not None:
                w_len = len_loss_weights.to(device=device, dtype=torch.float32).reshape(bsz).clamp(min=0.0)
                per_row_len = F.smooth_l1_loss(
                    pred_len.float(), v_len.float(), beta=1.5, reduction="none"
                ).reshape(bsz)
                loss_len = (per_row_len * w_len).sum() / w_len.sum().clamp(min=1e-6)
            else:
                loss_len = F.smooth_l1_loss(pred_len.float(), v_len.float(), beta=1.5)
        else:
            loss_len = torch.zeros((), device=device, dtype=torch.float32)

        total_loss = (
            1.0 * loss_ce_valid + 0.20 * loss_ce_tail + 0.15 * loss_ce_clean_lock
            + 0.50 * loss_gate + 0.10 * loss_len + float(stutter_weight) * loss_stutter + loss_ptr
        )
        mean_p_copy = float(p_copy[active_valid].mean().detach().item()) if bool(active_valid.any()) else 0.0
        corrupt_frac = float((corrupt_bool.float().sum() / locked_bool.float().sum().clamp(min=1.0)).item()) if bool(locked_bool.any()) else 0.0
        metrics = {
            "loss_total": float(total_loss.detach().item()), "loss_ce_valid": float(loss_ce_valid.detach().item()),
            "loss_ce_tail": float(loss_ce_tail.detach().item()), "loss_ce_clean_lock": float(loss_ce_clean_lock.detach().item()),
            "loss_gate": float(loss_gate.detach().item()), "loss_len": float(loss_len.detach().item()),
            "loss_stutter": float(loss_stutter.detach().item()), "loss_ptr": float(loss_ptr.detach().item()),
            "mean_p_copy": mean_p_copy,
            "locked_frac": float((locked_bool.float().sum() / valid_slot.float().sum().clamp(min=1.0)).item()),
            "corrupt_frac": corrupt_frac,
        }
        return total_loss, metrics

    @staticmethod
    def _decode_ids(tokenizer: Any, token_ids: List[int]) -> str:
        if tokenizer is None:
            return ""
        try:
            return str(tokenizer.decode(token_ids, skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(token_ids))

    def _pin_locked_vertices(
        self, z_cur: torch.Tensor, locked_bool: torch.Tensor, locked_ids: torch.Tensor
    ) -> torch.Tensor:
        if not bool(locked_bool.any()):
            return z_cur
        z_out = z_cur.masked_fill(locked_bool.unsqueeze(-1), 0.0)
        gamma_src = torch.where(
            locked_bool,
            torch.full_like(locked_ids, float(self.simplex_gamma), dtype=torch.float32),
            torch.zeros_like(locked_ids, dtype=torch.float32),
        ).unsqueeze(-1)
        z_out.scatter_add_(dim=-1, index=locked_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1), src=gamma_src)
        return z_out

    @torch.no_grad()
    def sample_batch_revisable(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        num_rounds: int = 4,
        ode_steps_per_round: int = 6,
        warm_start_t: float = 0.35,
        revision_enabled: bool = True,
        use_utf8_viterbi: bool = False,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        valid_threshold: float = 0.5,
        pad_token_id: int = 256,
        tokenizer: Optional[Any] = None,
        generator: Optional[torch.Generator] = None,
        return_round_trace: bool = False,
        whole_word_lock: bool = False,
        translator: Optional[Any] = None,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
        a_h_sub: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        _ = (translator, sem_slots, sem_slot_valid, a_h_sub)
        bsz, device = z_chunk_wht.size(0), z_chunk_wht.device
        max_ref = max(1, int(max_canvas_len) - int(canvas_margin))
        pad_idx = int(pad_token_id) if 0 <= int(pad_token_id) < self.vocab_size else (self.vocab_size - 1)

        if length_predictor is not None:
            pred_len = length_predictor(
                z_chunk_wht, sem_slots=None, sem_slot_valid=None, z_macro_wht=z_macro_wht,
                has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
            ).float()
        elif true_len is not None:
            pred_len = true_len.to(device=device, dtype=torch.float32)
        else:
            pred_len = torch.full((bsz,), float(max_ref), device=device, dtype=torch.float32)

        if use_true_len:
            if true_len is None:
                raise ValueError("true_len must be provided when use_true_len=True")
            l_ref = true_len.to(device=device, dtype=torch.long).clamp(min=1, max=max_canvas_len)
        else:
            l_ref = pred_len.round().long().clamp(min=1, max=max_ref)

        l_item_canvas = torch.maximum((l_ref + int(canvas_margin)).clamp(min=4, max=max_canvas_len), l_ref)
        l_canvas_max = int(l_item_canvas.max().item())
        canvas_bool = torch.arange(l_canvas_max, device=device).unsqueeze(0) < l_item_canvas.unsqueeze(1)
        canvas_mask = canvas_bool.float()

        locked_bool = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.bool)
        locked_ids = torch.full((bsz, l_canvas_max), pad_idx, device=device, dtype=torch.long)
        p1_prev = torch.zeros((bsz, l_canvas_max, self.vocab_size), device=device, dtype=torch.float32)
        last_p1 = torch.zeros((bsz, l_canvas_max, self.vocab_size), device=device, dtype=torch.float32)
        last_gate_logits = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)

        n_rounds = max(1, int(num_rounds))
        steps = max(1, int(ode_steps_per_round))
        p_copy_sum, p_copy_cnt = 0.0, 0
        total_revisions = 0
        final_overridden = torch.zeros_like(locked_bool)
        round_trace: List[Dict[str, torch.Tensor]] = []

        for r_idx in range(n_rounds):
            t_start = 0.0 if r_idx == 0 else max(0.0, min(0.95, float(warm_start_t)))
            dt = (1.0 - t_start) / float(steps)
            noise = torch.randn((bsz, l_canvas_max, self.vocab_size), device=device, dtype=torch.float32, generator=generator)
            z_cur = noise if r_idx == 0 else ((1.0 - t_start) * noise + t_start * (float(self.simplex_gamma) * p1_prev))
            z_cur = self._pin_locked_vertices(z_cur, locked_bool, locked_ids)

            for m in range(steps):
                t_m = t_start + (1.0 - t_start) * float(m) / float(steps)
                t_slot = torch.where(
                    locked_bool,
                    torch.ones((bsz, l_canvas_max), device=device, dtype=torch.float32),
                    torch.full((bsz, l_canvas_max), t_m, device=device, dtype=torch.float32),
                )
                p1_hat, gate_logits, aux = self.forward(
                    z_cur, t_slot, canvas_mask, z_chunk_wht, z_macro_wht=z_macro_wht, has_macro=has_macro,
                    beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens,
                    a_ids=a_ids, a_mask=a_mask, locked_mask=locked_bool.float(), locked_ids=locked_ids, l_ref=l_ref,
                )
                p_copy_sum += float(aux["p_copy"].squeeze(-1)[canvas_bool].mean().item())
                p_copy_cnt += 1
                z_cur = z_cur + dt * ((float(self.simplex_gamma) * p1_hat.float() - z_cur) / max(1.0 - t_m, 1e-4))
                z_cur = self._pin_locked_vertices(z_cur, locked_bool, locked_ids)
                last_p1 = p1_hat.float()
                last_gate_logits = gate_logits.float()

            best_prob, best_id = last_p1.max(dim=-1)
            agree_prob = last_p1.gather(-1, locked_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)).squeeze(-1)
            if r_idx < n_rounds - 1:
                total_revisions += _revisable_round_rerank(
                    locked_bool, locked_ids, best_prob, best_id, agree_prob,
                    l_ref, r_idx, n_rounds, pad_idx, bool(revision_enabled),
                    whole_word_lock=bool(whole_word_lock),
                )
                p1_prev = last_p1
            elif bool(revision_enabled):
                rev_final = locked_bool & (best_id != locked_ids) & (best_prob > agree_prob + 0.15)
                final_overridden = rev_final
                if bool(rev_final.any()):
                    total_revisions += int(rev_final.sum().item())
                    locked_ids = torch.where(rev_final, best_id, locked_ids)

            if return_round_trace:
                round_trace.append({
                    "locked_mask": locked_bool.clone(), "locked_ids": locked_ids.clone(),
                    "best_prob": best_prob.clone(), "best_id": best_id.clone(),
                })

        best_prob_f, best_id_f = last_p1.max(dim=-1)
        locked_confs = last_p1.gather(-1, locked_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)).squeeze(-1)
        raw_ids = torch.where(locked_bool, locked_ids, best_id_f)
        raw_confs = torch.where(locked_bool, locked_confs, best_prob_f)
        gate_prob = torch.sigmoid(last_gate_logits)

        gen_ids = torch.full((bsz, l_canvas_max), int(pad_token_id), device=device, dtype=torch.long)
        gen_lens = torch.ones(bsz, device=device, dtype=torch.long)
        gen_confs = torch.zeros(bsz, device=device, dtype=torch.float32)
        for i in range(bsz):
            if use_true_len:
                n_keep = int(l_ref[i].item())
            else:
                cap_i, n_keep = int(l_item_canvas[i].item()), 0
                for j in range(cap_i):
                    if j >= 1 and (float(gate_prob[i, j].item()) < valid_threshold or int(raw_ids[i, j].item()) == pad_idx):
                        break
                    n_keep = j + 1
                n_keep = max(1, n_keep)
            gen_lens[i] = n_keep

        n_utf8_repairs = 0
        if use_utf8_viterbi:
            keep_locked = locked_bool & (~final_overridden)
            if bool(keep_locked.any()):
                lock_oh = F.one_hot(
                    locked_ids.clamp(0, self.vocab_size - 1), num_classes=self.vocab_size
                ).to(dtype=torch.float32)
                p1_eff = torch.where(keep_locked.unsqueeze(-1), 0.95 * lock_oh + 0.05 * last_p1, last_p1)
            else:
                p1_eff = last_p1
            sel_ids, n_utf8_repairs, per_row_repairs = decode_simplex_utf8_viterbi(
                p1_eff, gen_lens, pad_token_id=int(pad_token_id), return_per_row=True
            )
            sel_confs = last_p1.gather(-1, sel_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)).squeeze(-1)
        else:
            sel_ids = raw_ids
            sel_confs = raw_confs
            per_row_repairs = torch.zeros((bsz,), device=device, dtype=torch.long)

        gen_texts: List[str] = []
        for i in range(bsz):
            n_keep = int(gen_lens[i].item())
            gen_ids[i, :n_keep] = sel_ids[i, :n_keep]
            gen_confs[i] = sel_confs[i, :n_keep].mean()
            gen_texts.append(self._decode_ids(tokenizer, gen_ids[i, :n_keep].tolist()))

        out: Dict[str, Any] = {
            "gen_ids": gen_ids, "gen_lens": gen_lens, "pred_len": pred_len, "p1_final": last_p1,
            "gen_texts": gen_texts, "gen_confs": gen_confs,
            "mean_p_copy": p_copy_sum / max(1, p_copy_cnt),
            "mean_revisions_per_beat": float(total_revisions) / float(max(1, bsz)),
            "n_utf8_repairs": int(n_utf8_repairs),
            "n_utf8_repairs_per_row": per_row_repairs,
        }
        if return_round_trace:
            out["round_trace"] = round_trace
        return out
