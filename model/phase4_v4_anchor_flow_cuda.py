"""Phase 4 v4.1 Anchor-Locking MaskGIT-Flow Broca Decoder (Pure 32-D Subspace, PyTorch/CUDA).

Core components:
  - Strict zero-leak K=4 pure-semantic phrase slot extractor (`orthonormalize_subspace_rows_f64`,
    `project_out_char_subspace_strict`, `extract_k_semantic_slots`) removing 32-D char coordinates.
  - `ExactSpanPointer32D`: Graveyard-#040 position-invariant content pointer outputting strictly
    physical 32-D vocal-cord coordinates with a learnable no-copy sink logit (`init_sink_logit=1.0`).
  - `AnchorV4ChunkLengthPredictor`: predicts exact raw-character chunk length L_k >= 1 with
    RMS-normalized semantic conditioning for spherical cavity invariance.
  - `AnchorLockingBrocaFlowV4`: 6-layer bidirectional flow backbone with K=4 compact 4x256
    semantic slot bottleneck, per-slot time conditioning, target-conditioned anti-stutter
    soft-collision penalty (`loss_stutter`), rarity-weighted pointer supervision (`loss_ptr`),
    and 4-round confidence-guided anchor-locking ODE sampling.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA
from model.phase4_dual_track_bidir_v35_cuda import (
    BidirBrocaBlock,
    TimestepEmbedder,
    split_into_micro_chunks,
)

__all__ = [
    "split_into_micro_chunks",
    "orthonormalize_subspace_rows_f64",
    "project_out_char_subspace_strict",
    "extract_k_semantic_slots",
    "ExactSpanPointer32D",
    "AnchorV4ChunkLengthPredictor",
    "AnchorLockingBrocaFlowV4",
]


def orthonormalize_subspace_rows_f64(w_sub: torch.Tensor) -> torch.Tensor:
    """Orthonormalize rows of `w_sub: (d_sub, d_model)` via CPU float64 reduced QR."""
    if w_sub.ndim != 2:
        raise ValueError(f"Expected 2-D w_sub (d_sub, d_model), got {tuple(w_sub.shape)}")
    d_sub, d_model = w_sub.shape
    if d_sub > d_model:
        raise ValueError(f"d_sub ({d_sub}) cannot exceed d_model ({d_model})")
    q_cols, _ = torch.linalg.qr(
        w_sub.detach().to(device="cpu", dtype=torch.float64).transpose(0, 1),
        mode="reduced",
    )
    return q_cols.transpose(0, 1).contiguous().to(device=w_sub.device, dtype=torch.float32)


def project_out_char_subspace_strict(
    h_tokens: torch.Tensor,
    w_sub_ortho: torch.Tensor,
) -> torch.Tensor:
    """Two-pass orthogonal projection removing 32-D char subspace (float64 on CPU/CUDA, fp32 on MPS)."""
    if h_tokens.device.type == "mps":
        h_f = h_tokens.float()
        q_f = w_sub_ortho.to(device=h_tokens.device, dtype=torch.float32)
        h_p = h_f - torch.matmul(torch.matmul(h_f, q_f.transpose(0, 1)), q_f)
        h_p = h_p - torch.matmul(torch.matmul(h_p, q_f.transpose(0, 1)), q_f)
        return h_p

    h_d = h_tokens.to(dtype=torch.float64)
    q_d = w_sub_ortho.to(device=h_tokens.device, dtype=torch.float64)
    h_p = h_d - torch.matmul(torch.matmul(h_d, q_d.transpose(0, 1)), q_d)
    h_p = h_p - torch.matmul(torch.matmul(h_p, q_d.transpose(0, 1)), q_d)
    return h_p.to(dtype=torch.float32)


def extract_k_semantic_slots(
    h_tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    w_sub_ortho: torch.Tensor,
    num_slots: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract K contiguous pure-semantic phrase slots with strictly zero 32-D char leakage."""
    if h_tokens.ndim != 3:
        raise ValueError(f"Expected h_tokens (B, L, d_model), got {tuple(h_tokens.shape)}")
    k_slots = int(num_slots)
    if k_slots < 1:
        raise ValueError(f"num_slots must be >= 1, got {k_slots}")

    bsz, seq_len, d_model = h_tokens.shape
    device = h_tokens.device
    h_perp = project_out_char_subspace_strict(h_tokens, w_sub_ortho)
    v_bool = valid_mask.to(device=device)
    v_bool = v_bool.bool() if v_bool.dtype == torch.bool else (v_bool > 0.5)

    slots = torch.zeros((bsz, k_slots, d_model), device=device, dtype=torch.float32)
    slot_valid = torch.zeros((bsz, k_slots), device=device, dtype=torch.float32)

    for b in range(bsz):
        l_valid = min(int(v_bool[b].sum().item()), seq_len)
        for k in range(k_slots):
            s_k = (k * l_valid) // k_slots
            e_k = ((k + 1) * l_valid) // k_slots
            if e_k > s_k:
                slots[b, k] = h_perp[b, s_k:e_k].mean(dim=0)
                slot_valid[b, k] = 1.0

    # Re-project slot means to eliminate any floating-point mean-reduction drift
    slots = project_out_char_subspace_strict(slots, w_sub_ortho) * slot_valid.unsqueeze(-1)
    return slots, slot_valid


class ExactSpanPointer32D(nn.Module):
    """Position-invariant (Graveyard #040) content span pointer outputting physical 32-D coordinates."""

    def __init__(
        self,
        d_flow: int = 512,
        d_ctx: int = 1024,
        d_ptr: int = 128,
        d_sub: int = 32,
        init_sink_logit: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_flow = int(d_flow)
        self.d_ctx = int(d_ctx)
        self.d_ptr = int(d_ptr)
        self.d_sub = int(d_sub)

        self.q_norm = nn.LayerNorm(self.d_flow)
        self.k_norm = nn.LayerNorm(self.d_ctx)
        self.q_proj = nn.Linear(self.d_flow, self.d_ptr)
        self.k_proj = nn.Linear(self.d_ctx, self.d_ptr)
        self.sink_logit = nn.Parameter(
            torch.full((1, 1, 1), float(init_sink_logit), dtype=torch.float32)
        )

    def forward(
        self,
        h_dec: torch.Tensor,
        a_tokens: torch.Tensor,
        a_h_sub: torch.Tensor,
        a_mask: torch.Tensor,
        return_details: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        bsz, seq_len, _ = h_dec.shape
        device = h_dec.device
        if a_tokens.size(1) == 0:
            zeros_sub = torch.zeros((bsz, seq_len, self.d_sub), device=device, dtype=torch.float32)
            zeros_p = torch.zeros((bsz, seq_len, 1), device=device, dtype=torch.float32)
            if return_details:
                empty_w = torch.zeros((bsz, seq_len, 0), device=device, dtype=torch.float32)
                return zeros_sub, zeros_p, {"w_cond": empty_w, "logits_active": empty_w}
            return zeros_sub, zeros_p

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

        # Conditional active distribution (= w_active / p_copy) preserves physical 32-D scale
        w_cond = F.softmax(logits_active, dim=-1) * active_bool.unsqueeze(1).float() * has_active
        a_sub_f = a_h_sub.to(device=device, dtype=torch.float32)
        a_sub_clean = torch.where(active_bool.unsqueeze(-1), a_sub_f, torch.zeros_like(a_sub_f))
        h_copied_32 = torch.matmul(w_cond, a_sub_clean)
        if return_details:
            return h_copied_32, p_copy, {"w_cond": w_cond, "logits_active": logits_active}
        return h_copied_32, p_copy


class AnchorV4ChunkLengthPredictor(nn.Module):
    """Predicts exact raw-character chunk length L_k >= 1 from dual-track + K=4 semantic slots."""

    def __init__(
        self,
        d_z: int = 1024,
        d_model: int = 1024,
        d_macro: int = 1024,
        d_ctx: int = 1024,
        d_beat: int = 64,
        hidden_dim: int = 512,
        max_beats: int = 16,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_model = int(d_model)
        self.d_macro = int(d_macro)
        self.d_ctx = int(d_ctx)
        self.d_beat = int(d_beat)
        self.max_beats = int(max_beats)

        self.beat_emb = nn.Embedding(self.max_beats, self.d_beat)
        in_dim = self.d_z + self.d_model + self.d_macro + self.d_beat + self.d_ctx
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z_chunk_wht: torch.Tensor,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = z_chunk_wht.size(0)
        device, dtype = z_chunk_wht.device, z_chunk_wht.dtype

        if sem_slots is not None and sem_slots.size(1) > 0:
            s_t = sem_slots.to(device=device, dtype=torch.float32)
            if sem_slot_valid is None:
                s_mask = torch.ones((bsz, s_t.size(1)), device=device, dtype=torch.float32)
            else:
                s_mask = (sem_slot_valid.to(device=device) > 0.5).to(dtype=torch.float32)
            sem_mean = (s_t * s_mask.unsqueeze(-1)).sum(dim=1) / s_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            s_mask = torch.zeros((bsz, 0), device=device, dtype=torch.float32)
            sem_mean = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)

        if has_macro is None:
            gate = torch.ones((bsz, 1), device=device, dtype=torch.float32) if z_macro_wht is not None else torch.zeros((bsz, 1), device=device, dtype=torch.float32)
        else:
            gate = has_macro.to(device=device, dtype=torch.float32).reshape(bsz, 1)

        macro_vec = (torch.zeros((bsz, self.d_macro), device=device, dtype=torch.float32) if z_macro_wht is None else z_macro_wht.to(device=device, dtype=torch.float32)) * gate
        b_idx = torch.zeros(bsz, device=device, dtype=torch.long) if beat_idx is None else beat_idx.to(device=device, dtype=torch.long).clamp(0, self.max_beats - 1)
        beat_vec = self.beat_emb(b_idx).float() * gate

        if ctx_tokens is not None and ctx_tokens.size(1) > 0:
            ctx_t = ctx_tokens.to(device=device, dtype=torch.float32)
            c_mask = torch.ones((bsz, ctx_t.size(1)), device=device, dtype=torch.float32) if ctx_mask is None else (ctx_mask.to(device=device) > 0.5).to(dtype=torch.float32)
            ctx_mean = (ctx_t * c_mask.unsqueeze(-1)).sum(dim=1) / c_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            c_mask = torch.zeros((bsz, 0), device=device, dtype=torch.float32)
            ctx_mean = torch.zeros((bsz, self.d_ctx), device=device, dtype=torch.float32)

        # Bug Fix (#095): Radial cavity shrinkage/scaling of semantic vectors caused AnchorV4ChunkLengthPredictor
        # to drift under spherical perturbation (66.4% oracle vs 48.9% pred in #094).
        # Method: L2-normalize each semantic conditioning vector with RMS scaling sqrt(d) while preserving exact
        # zeros for masked slots/dropouts, making length prediction invariant to positive radial scaling.
        # Caveat: Inputs are normalized in FP32 and cast back to `dtype` before self.mlp; near-zero unmasked
        # vectors remain clamped safely via eps=1e-6.
        z_n = F.normalize(z_chunk_wht.float(), dim=-1, eps=1e-6) * math.sqrt(self.d_z)
        sem_n = torch.where(
            s_mask.sum(dim=1, keepdim=True) > 0.5,
            F.normalize(sem_mean.float(), dim=-1, eps=1e-6) * math.sqrt(self.d_model),
            torch.zeros_like(sem_mean.float()),
        )
        macro_n = torch.where(
            gate > 0.5,
            F.normalize(macro_vec.float(), dim=-1, eps=1e-6) * math.sqrt(self.d_macro),
            torch.zeros_like(macro_vec.float()),
        )
        ctx_n = torch.where(
            c_mask.sum(dim=1, keepdim=True) > 0.5,
            F.normalize(ctx_mean.float(), dim=-1, eps=1e-6) * math.sqrt(self.d_ctx),
            torch.zeros_like(ctx_mean.float()),
        )

        feat = torch.cat([z_n, sem_n, macro_n, beat_vec, ctx_n], dim=-1).to(dtype=dtype)
        return F.softplus(self.mlp(feat).float()).squeeze(-1) + 1.0


class AnchorLockingBrocaFlowV4(nn.Module):
    """MaskGIT-Flow 32-D Broca decoder with K=4 semantic slot bottleneck and ExactSpanPointer32D."""

    def __init__(
        self,
        d_sub: int = 32,
        d_z: int = 1024,
        d_model: int = 1024,
        d_macro: int = 1024,
        d_ctx: int = 1024,
        d_flow: int = 512,
        slot_bottleneck_dim: int = 256,
        num_sem_slots: int = 4,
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
    ) -> None:
        super().__init__()
        self.d_sub = int(d_sub)
        self.d_z = int(d_z)
        self.d_model = int(d_model)
        self.d_macro = int(d_macro)
        self.d_ctx = int(d_ctx)
        self.d_flow = int(d_flow)
        self.slot_bottleneck_dim = int(slot_bottleneck_dim)
        self.num_sem_slots = int(num_sem_slots)
        if self.num_sem_slots < 0:
            raise ValueError(f"num_sem_slots must be >= 0, got {self.num_sem_slots}")
        self.d_ptr = int(d_ptr)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.vocab_size = int(vocab_size)
        self.max_beats = int(max_beats)

        mean_buf = torch.zeros(self.d_sub, dtype=torch.float32) if sub_mean is None else sub_mean.detach().float().clone()
        std_buf = torch.ones(self.d_sub, dtype=torch.float32) if sub_std is None else sub_std.detach().float().clamp(min=1e-6).clone()
        proto_buf = (
            F.normalize(torch.randn(self.vocab_size, self.d_sub, dtype=torch.float32), dim=-1)
            if proto_unit is None
            else F.normalize(proto_unit.detach().float(), dim=-1)
        )
        tok_buf = (
            F.normalize(torch.randn(self.vocab_size, self.d_model, dtype=torch.float32), dim=-1)
            if tok_emb_unit is None
            else F.normalize(tok_emb_unit.detach().float(), dim=-1)
        )
        pos_freqs = math.pi * (2.0 ** torch.arange(8, dtype=torch.float32))

        self.register_buffer("sub_mean", mean_buf)
        self.register_buffer("sub_std", std_buf)
        self.register_buffer("proto_unit", proto_buf)
        self.register_buffer("tok_emb_unit", tok_buf)
        self.register_buffer("pos_freqs", pos_freqs, persistent=False)

        # Compact K>0 semantic slot bottleneck OR pure z_god decoder-internal 4-phrase expansion
        if self.num_sem_slots > 0:
            self.sem_slot_bottleneck = nn.Sequential(
                nn.Linear(self.d_model, self.slot_bottleneck_dim),
                nn.LayerNorm(self.slot_bottleneck_dim),
                nn.SiLU(),
                nn.Linear(self.slot_bottleneck_dim, self.d_flow),
            )
            self.sem_slot_order_emb = nn.Parameter(torch.randn(1, self.num_sem_slots, self.d_flow) * 0.02)
            self.sem_slot_summary_proj = nn.Linear(self.d_flow, self.d_flow)
            self.z_internal_phrase_proj = None
            self.z_internal_phrase_order = None
            self.z_internal_phrase_summary = None
        else:
            self.sem_slot_bottleneck = None
            self.sem_slot_order_emb = None
            self.sem_slot_summary_proj = None
            self.z_internal_phrase_proj = nn.Sequential(
                nn.Linear(self.d_z, self.d_flow),
                nn.LayerNorm(self.d_flow),
                nn.SiLU(),
                nn.Linear(self.d_flow, 4 * self.d_flow),
            )
            self.z_internal_phrase_order = nn.Parameter(torch.randn(1, 4, self.d_flow) * 0.02)
            self.z_internal_phrase_summary = nn.Linear(self.d_flow, self.d_flow)

        # Canvas slot inputs + anchor conditioning + per-slot time conditioning
        self.slot_in_proj = nn.Linear(2 * self.d_sub + 3, self.d_flow)
        self.rel_pos_proj = nn.Linear(16, self.d_flow)
        self.abs_pos_proj = nn.Linear(16, self.d_flow)
        self.locked_tok_proj = nn.Linear(self.d_model, self.d_flow)
        self.locked_sub_proj = nn.Linear(self.d_sub, self.d_flow)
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

        self.blocks = nn.ModuleList(
            [BidirBrocaBlock(self.d_flow, self.n_heads, ffn_mult) for _ in range(self.n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_flow)

        # FP32 physical 32-D readout + #047 prototype attractor + ExactSpanPointer32D
        self.out_32 = nn.Linear(self.d_flow, self.d_sub)
        self.valid_gate_head = nn.Linear(self.d_flow, 1)
        self.proto_temp = nn.Parameter(torch.tensor(10.0))
        self.proto_gate = nn.Parameter(torch.tensor(-2.0))
        self.span_pointer = ExactSpanPointer32D(
            d_flow=self.d_flow, d_ctx=self.d_ctx, d_ptr=self.d_ptr, d_sub=self.d_sub
        )

    @torch.no_grad()
    def set_subspace_stats(self, sub_mean: torch.Tensor, sub_std: torch.Tensor) -> None:
        self.sub_mean.copy_(sub_mean.detach().to(device=self.sub_mean.device, dtype=torch.float32))
        self.sub_std.copy_(sub_std.detach().to(device=self.sub_std.device, dtype=torch.float32).clamp(min=1e-6))

    @torch.no_grad()
    def set_prototypes(self, proto: torch.Tensor) -> None:
        self.proto_unit.copy_(F.normalize(proto.detach().to(device=self.proto_unit.device, dtype=torch.float32), dim=-1))

    @torch.no_grad()
    def set_tok_embeddings(self, tok_emb: torch.Tensor) -> None:
        self.tok_emb_unit.copy_(F.normalize(tok_emb.detach().to(device=self.tok_emb_unit.device, dtype=torch.float32), dim=-1))

    def whiten_sub(self, h_phys: torch.Tensor) -> torch.Tensor:
        return (h_phys.float() - self.sub_mean.float()) / self.sub_std.float().clamp(min=1e-6)

    def unwhiten_sub(self, x_wht: torch.Tensor) -> torch.Tensor:
        return x_wht.float() * self.sub_std.float() + self.sub_mean.float()

    def build_conditioning(
        self,
        t_global: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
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

        if self.num_sem_slots == 0:
            internal_toks = (
                self.z_internal_phrase_proj(z_chunk_wht).view(bsz, 4, self.d_flow)
                + self.z_internal_phrase_order.to(dtype=dtype)
            )
            sem_toks = internal_toks
            s_valid = torch.ones((bsz, 4), device=device, dtype=torch.bool)
            sem_summary = self.z_internal_phrase_summary(internal_toks.mean(dim=1))
        elif sem_slots is not None and sem_slots.size(1) > 0:
            k_in = sem_slots.size(1)
            s_valid = (
                torch.ones((bsz, k_in), device=device, dtype=torch.bool)
                if sem_slot_valid is None
                else (sem_slot_valid.to(device=device) > 0.5)
            )
            s_f = s_valid.to(dtype=dtype)
            sem_toks = self.sem_slot_bottleneck(sem_slots.to(device=device, dtype=dtype))
            sem_toks = (sem_toks + self.sem_slot_order_emb[:, :k_in, :].to(dtype=dtype)) * s_f.unsqueeze(-1)
            sem_summary = self.sem_slot_summary_proj(sem_toks.sum(dim=1) / s_f.sum(dim=1, keepdim=True).clamp(min=1.0))
        else:
            sem_toks = torch.zeros((bsz, self.num_sem_slots, self.d_flow), device=device, dtype=dtype)
            s_valid = torch.zeros((bsz, self.num_sem_slots), device=device, dtype=torch.bool)
            sem_summary = torch.zeros((bsz, self.d_flow), device=device, dtype=dtype)

        if has_macro is None:
            gate = torch.ones(bsz, device=device, dtype=dtype) if z_macro_wht is not None else torch.zeros(bsz, device=device, dtype=dtype)
        else:
            gate = has_macro.to(device=device, dtype=dtype).reshape(bsz)

        macro_in = torch.zeros((bsz, self.d_macro), device=device, dtype=dtype) if z_macro_wht is None else z_macro_wht.to(device=device, dtype=dtype)
        b_idx = torch.zeros(bsz, device=device, dtype=torch.long) if beat_idx is None else beat_idx.to(device=device, dtype=torch.long).clamp(0, self.max_beats - 1)
        macro_sum = self.macro_feat_proj(macro_in) + self.beat_emb(b_idx).to(dtype=dtype)
        macro_tokens = self.macro_kv_proj(macro_sum).view(bsz, 2, self.d_flow) * gate.view(bsz, 1, 1)

        cond_vec = chunk_feat + sem_summary + gate.view(bsz, 1) * macro_sum + self.time_embed(t_global).to(dtype=dtype)
        kv_list = [chunk_tokens, sem_toks, macro_tokens]
        valid_list = [torch.ones((bsz, 4), device=device, dtype=torch.bool), s_valid, (gate > 0.5).view(bsz, 1).expand(bsz, 2)]
        if ctx_tokens is not None and ctx_tokens.size(1) > 0:
            kv_list.append(self.ctx_proj(ctx_tokens.to(device=device, dtype=dtype)))
            valid_list.append(
                torch.ones((bsz, ctx_tokens.size(1)), device=device, dtype=torch.bool)
                if ctx_mask is None
                else (ctx_mask.to(device=device) > 0.5)
            )
        return cond_vec, torch.cat(kv_list, dim=1), torch.cat(valid_list, dim=1)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        canvas_mask: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_h_sub: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        x1_sc: Optional[torch.Tensor] = None,
        sc_flag: Optional[torch.Tensor] = None,
        locked_mask: Optional[torch.Tensor] = None,
        locked_ids: Optional[torch.Tensor] = None,
        l_ref: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seq_len, _ = x_t.shape
        device, dtype = x_t.device, z_chunk_wht.dtype
        c_mask = canvas_mask.to(device=device, dtype=torch.float32)
        c_bool = c_mask > 0.5

        x_in = x_t.to(dtype=dtype)
        sc_in = torch.zeros_like(x_in) if x1_sc is None else x1_sc.to(device=device, dtype=dtype)
        if sc_flag is None:
            sc_f = torch.zeros((bsz, seq_len, 1), device=device, dtype=dtype)
        elif sc_flag.ndim == 1:
            sc_f = sc_flag.to(device=device, dtype=dtype).view(bsz, 1, 1).expand(bsz, seq_len, 1)
        elif sc_flag.ndim == 2:
            sc_f = sc_flag.to(device=device, dtype=dtype).unsqueeze(-1)
        else:
            sc_f = sc_flag.to(device=device, dtype=dtype)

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

        slot_feat = torch.cat([x_in, sc_in, sc_f, lock_f.unsqueeze(-1), rel_pos.unsqueeze(-1).to(dtype=dtype)], dim=-1)
        h = self.slot_in_proj(slot_feat) + self.rel_pos_proj(rel_emb.to(dtype=dtype)) + self.abs_pos_proj(abs_emb.to(dtype=dtype))

        tok_vec = (
            F.embedding(locked_ids.to(device=device, dtype=torch.long).clamp(0, self.vocab_size - 1), self.tok_emb_unit.to(device=device, dtype=dtype))
            if locked_ids is not None
            else torch.zeros((bsz, seq_len, self.d_model), device=device, dtype=dtype)
        )
        h = h + (self.locked_tok_proj(tok_vec) + self.locked_sub_proj(x_in)) * lock_f.unsqueeze(-1)
        t_slot_emb = self.time_embed(t_slot.reshape(-1)).view(bsz, seq_len, self.d_flow).to(dtype=dtype)
        h = (h + self.slot_time_proj(t_slot_emb)) * c_bool.unsqueeze(-1).to(dtype=dtype)

        cond_vec, kv_bank, kv_valid = self.build_conditioning(
            t_global, z_chunk_wht, sem_slots=sem_slots, sem_slot_valid=sem_slot_valid,
            z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
        )
        for blk in self.blocks:
            h = blk(h, cond_vec, c_mask, kv_bank, kv_valid)

        h_f32 = self.final_norm(h).float()
        h_raw = self.unwhiten_sub(F.linear(h_f32, self.out_32.weight.float(), self.out_32.bias.float()))
        proto = self.proto_unit.float()
        probs = F.softmax(self.proto_temp.float().clamp(1.0, 40.0) * (F.normalize(h_raw, dim=-1, eps=1e-6) @ proto.transpose(0, 1)), dim=-1)
        proto_attr = probs @ proto
        h_gen = h_raw + (t_slot.unsqueeze(-1) ** 2) * torch.sigmoid(self.proto_gate.float()) * proto_attr

        if a_tokens is not None and a_h_sub is not None and a_mask is not None:
            h_copied, p_copy, ptr_details = self.span_pointer(
                h_f32, a_tokens, a_h_sub, a_mask, return_details=True
            )
            h_phys = (1.0 - p_copy) * h_gen + p_copy * h_copied
            ptr_w_cond = ptr_details["w_cond"]
        else:
            h_phys = h_gen
            p_copy = torch.zeros((bsz, seq_len, 1), device=device, dtype=torch.float32)
            ptr_w_cond = torch.zeros((bsz, seq_len, 0), device=device, dtype=torch.float32)

        x1_pred = self.whiten_sub(h_phys)
        valid_gate_logits = F.linear(h_f32, self.valid_gate_head.weight.float(), self.valid_gate_head.bias.float()).squeeze(-1)
        return x1_pred, valid_gate_logits, {
            "h_phys": h_phys,
            "h_raw": h_raw,
            "h_gen": h_gen,
            "p_copy": p_copy,
            "proto_attr": proto_attr,
            "ptr_w_cond": ptr_w_cond,
        }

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
        sc_prob: float = 0.50,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
        a_ids: Optional[torch.Tensor] = None,
        z_chunk_clean_wht: Optional[torch.Tensor] = None,
        sem_slots_clean: Optional[torch.Tensor] = None,
        stutter_weight: float = 0.50,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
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

        # 30% full-mask (r=1.0) + 70% cosine-ratio anchor infill (r in [0.15, 0.95])
        locked_bool = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        is_full_mask = torch.rand(bsz, device=device) < float(full_mask_prob)
        for b in range(bsz):
            l_b = int(v_len[b].item())
            if (not bool(is_full_mask[b].item())) and l_b >= 2:
                u = float(torch.rand((), device=device).item())
                r = max(0.15, min(0.95, math.cos(u * math.pi * 0.5)))
                n_lock = min(max(1, int(round((1.0 - r) * l_b))), l_b - 1)
                locked_bool[b, torch.randperm(l_b, device=device)[:n_lock]] = True

        locked_mask = locked_bool.float()
        locked_ids = torch.where(locked_bool, tgt_ids, torch.full_like(tgt_ids, int(pad_token_id)))

        x_0 = torch.randn_like(x_1)
        t_row = torch.rand(bsz, device=device, dtype=torch.float32)
        x_t_u = (1.0 - t_row.view(bsz, 1, 1)) * x_0 + t_row.view(bsz, 1, 1) * x_1
        x_t = torch.where(locked_bool.unsqueeze(-1), x_1 + 0.03 * torch.randn_like(x_1), x_t_u)
        t_slot = torch.where(locked_bool, torch.ones((bsz, l_cap), device=device, dtype=torch.float32), t_row.unsqueeze(1).expand(bsz, l_cap))

        x1_sc = torch.where(locked_bool.unsqueeze(-1), x_1, torch.zeros_like(x_1))
        sc_flag = torch.zeros((bsz, l_cap), device=device, dtype=torch.float32)
        if sc_prob > 0.0:
            use_sc = torch.rand(bsz, device=device) < float(sc_prob)
            if bool(use_sc.any()):
                with torch.no_grad():
                    sc_pred, _, _ = self.forward(
                        x_t, t_slot, canvas_mask, z_chunk_wht, sem_slots=sem_slots, sem_slot_valid=sem_slot_valid,
                        z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens,
                        ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
                        x1_sc=x1_sc, sc_flag=sc_flag, locked_mask=locked_mask, locked_ids=locked_ids, l_ref=v_len,
                    )
                sc_f = use_sc.float()
                x1_sc = torch.where(locked_bool.unsqueeze(-1), x_1, sc_pred.detach() * sc_f.view(bsz, 1, 1))
                sc_flag = sc_f.unsqueeze(1).expand(bsz, l_cap)

        x1_pred, valid_gate_logits, aux = self.forward(
            x_t, t_slot, canvas_mask, z_chunk_wht, sem_slots=sem_slots, sem_slot_valid=sem_slot_valid,
            z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
            x1_sc=x1_sc, sc_flag=sc_flag, locked_mask=locked_mask, locked_ids=locked_ids, l_ref=v_len,
        )
        h_phys, p_copy = aux["h_phys"], aux["p_copy"].squeeze(-1)

        unlocked_valid = valid_slot & (~locked_bool)
        unlocked_tail = tail_slot & (~locked_bool)
        unlocked_canvas = canvas_bool & (~locked_bool)

        w_slot = unlocked_valid.float() + 0.20 * unlocked_tail.float()
        loss_x1 = ((x1_pred.float() - x_1.float()).pow(2).mean(dim=-1) * w_slot).sum() / w_slot.sum().clamp(min=1.0)

        x1_eff = torch.where(locked_bool.unsqueeze(-1), x_1.float(), x1_pred.float())
        adj_mask = (valid_slot[:, :-1] & valid_slot[:, 1:] & ((~locked_bool[:, :-1]) | (~locked_bool[:, 1:]))) if l_cap > 1 else torch.zeros((bsz, 0), device=device, dtype=torch.bool)
        loss_adj = (((x1_eff[:, 1:] - x1_eff[:, :-1]) - (x_1.float()[:, 1:] - x_1.float()[:, :-1])).pow(2).mean(dim=-1) * adj_mask.float()).sum() / adj_mask.float().sum().clamp(min=1.0) if bool(adj_mask.any()) else torch.zeros((), device=device, dtype=torch.float32)

        cos_sim = F.cosine_similarity(h_phys.float(), h_tgt_phys.float(), dim=-1, eps=1e-6)
        loss_cos = (1.0 - cos_sim[unlocked_valid]).mean() if bool(unlocked_valid.any()) else torch.zeros((), device=device, dtype=torch.float32)

        h_for_trans = torch.where(locked_bool.unsqueeze(-1), tgt_h, torch.where(valid_slot.unsqueeze(-1), h_phys.float(), torch.zeros_like(h_phys.float())))
        vocab_logits, _ = translator(h_for_trans, apply_neighbor_jitter=False)
        t_w = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap)
        loss_trans_ce = (F.cross_entropy(vocab_logits.float()[unlocked_valid], tgt_ids[unlocked_valid], reduction="none") * t_w[unlocked_valid]).mean() if bool(unlocked_valid.any()) else torch.zeros((), device=device, dtype=torch.float32)

        # Bug Fix (#095 Fix 2): Adjacent decoder slots on bidirectional canvases can collapse to identical
        # token distributions (character stutter).
        # Method: Target-conditioned soft-collision penalty over adjacent unlocked pairs where GT differs
        # (`tgt_ids[:, :-1] != tgt_ids[:, 1:]`), weighting by `(0.2 + 0.8 * t_row)`.
        # Caveat: Strictly excludes identical adjacent GT pairs (`ll`, `oo`, `11`) so valid doubles are unpenalized.
        if l_cap > 1:
            pair_valid = valid_slot[:, :-1] & valid_slot[:, 1:] & ((~locked_bool[:, :-1]) | (~locked_bool[:, 1:]))
            non_repeat_gt = tgt_ids[:, :-1] != tgt_ids[:, 1:]
            stut_mask = pair_valid & non_repeat_gt
            if bool(stut_mask.any()):
                vocab_probs = F.softmax(vocab_logits.float(), dim=-1)
                adj_coll = (vocab_probs[:, :-1, :] * vocab_probs[:, 1:, :]).sum(dim=-1)
                t_pair = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap - 1)
                loss_stutter = (adj_coll * t_pair)[stut_mask].mean()
            else:
                loss_stutter = torch.zeros((), device=device, dtype=torch.float32)
        else:
            loss_stutter = torch.zeros((), device=device, dtype=torch.float32)

        # Bug Fix (#095 Fix 3): Without direct pointer supervision, ExactSpanPointer32D collapsed to its
        # no-copy sink (`p_copy ~ 0.08`) instead of copying rare entities from active context.
        # Method: Supervise conditional attention `ptr_w_cond` against exact token matches in `a_ids` and
        # apply rarity-weighted BCE supervision to `p_copy` favoring rare/entity-like context matches.
        # Caveat: Only active when `a_ids` and `a_mask` are provided with sequence length matching `ptr_w_cond`.
        ptr_w_cond = aux.get("ptr_w_cond")
        if (
            a_ids is not None
            and a_mask is not None
            and ptr_w_cond is not None
            and ptr_w_cond.ndim == 3
            and a_ids.size(1) > 0
            and ptr_w_cond.size(2) == a_ids.size(1)
        ):
            a_mask_dev = a_mask.to(device=device)
            a_mask_b = a_mask_dev if a_mask_dev.dtype == torch.bool else (a_mask_dev > 0.5)
            a_mask_b = a_mask_b[:, : a_ids.size(1)]
            has_act = a_mask_b.any(dim=1, keepdim=True)
            a_ids_dev = a_ids.to(device=device, dtype=torch.long)
            match_mat = (tgt_ids.unsqueeze(2) == a_ids_dev.unsqueeze(1)) & a_mask_b.unsqueeze(1)
            has_match = match_mat.any(dim=-1) & unlocked_valid

            if bool(has_match.any()):
                p_match_cond = (ptr_w_cond.float() * match_mat.float()).sum(dim=-1).clamp(min=1e-6)
                loss_ptr_align = -torch.log(p_match_cond[has_match]).mean()
            else:
                loss_ptr_align = torch.zeros((), device=device, dtype=torch.float32)

            valid_toks = tgt_ids[valid_slot]
            if valid_toks.numel() > 0:
                tok_counts = torch.bincount(valid_toks.clamp(0, self.vocab_size - 1), minlength=self.vocab_size)
                batch_occ = tok_counts[tgt_ids.clamp(0, self.vocab_size - 1)]
                med_occ = float(tok_counts[valid_toks.clamp(0, self.vocab_size - 1)].float().median().item())
            else:
                batch_occ = torch.zeros_like(tgt_ids)
                med_occ = 0.0
            ctx_occ = match_mat.sum(dim=-1)
            is_rare_match = has_match & ((batch_occ.float() <= med_occ) | (batch_occ <= 2)) & (ctx_occ <= 3)
            other_match = has_match & (~is_rare_match)

            tgt_p = torch.full_like(p_copy.float(), 0.05)
            w_ptr = torch.full_like(p_copy.float(), 0.25)
            tgt_p = torch.where(other_match, torch.full_like(tgt_p, 0.35), tgt_p)
            w_ptr = torch.where(other_match, torch.full_like(w_ptr, 0.50), w_ptr)
            tgt_p = torch.where(is_rare_match, torch.full_like(tgt_p, 0.85), tgt_p)
            w_ptr = torch.where(is_rare_match, torch.full_like(w_ptr, 1.50), w_ptr)

            gate_mask = unlocked_valid & has_act
            if bool(gate_mask.any()):
                p_clamped = p_copy.float().clamp(1e-5, 1.0 - 1e-5)
                bce = -(tgt_p * torch.log(p_clamped) + (1.0 - tgt_p) * torch.log1p(-p_clamped))
                loss_ptr_gate = (bce * t_w * w_ptr)[gate_mask].mean()
            else:
                loss_ptr_gate = torch.zeros((), device=device, dtype=torch.float32)

            loss_ptr = 0.12 * loss_ptr_align + 0.08 * loss_ptr_gate
        else:
            loss_ptr = torch.zeros((), device=device, dtype=torch.float32)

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
            1.0 * loss_x1
            + 0.5 * loss_adj
            + 0.5 * loss_cos
            + 0.75 * loss_trans_ce
            + 0.5 * loss_gate
            + 0.1 * loss_len
            + float(stutter_weight) * loss_stutter
            + loss_ptr
        )
        mean_p_copy = float(p_copy[unlocked_valid].mean().detach().item()) if bool(unlocked_valid.any()) else 0.0
        metrics = {
            "loss_total": float(total_loss.detach().item()), "loss_x1": float(loss_x1.detach().item()),
            "loss_adj": float(loss_adj.detach().item()), "loss_cos": float(loss_cos.detach().item()),
            "loss_trans_ce": float(loss_trans_ce.detach().item()), "loss_gate": float(loss_gate.detach().item()),
            "loss_len": float(loss_len.detach().item()),
            "loss_stutter": float(loss_stutter.detach().item()),
            "loss_ptr": float(loss_ptr.detach().item()),
            "mean_p_copy": mean_p_copy,
            "locked_frac": float((locked_bool.float().sum() / valid_slot.float().sum().clamp(min=1.0)).item()),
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

    @torch.no_grad()
    def sample_batch_anchor_lock(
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
        ode_steps_per_round: int = 4,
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
            sem_slots = None
            sem_slot_valid = None
        bsz = z_chunk_wht.size(0)
        device = z_chunk_wht.device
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

        locked_bool = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.bool)
        locked_ids = torch.full((bsz, l_canvas_max), int(pad_token_id), device=device, dtype=torch.long)
        x_locked_wht = torch.zeros((bsz, l_canvas_max, self.d_sub), device=device, dtype=torch.float32)
        last_gate_logits = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)

        n_rounds = max(1, int(num_rounds))
        steps = max(1, int(ode_steps_per_round))
        dt = 1.0 / float(steps)
        p_copy_sum, p_copy_cnt = 0.0, 0
        round_trace: List[Dict[str, torch.Tensor]] = []

        for r_idx in range(n_rounds):
            x_0 = torch.randn((bsz, l_canvas_max, self.d_sub), device=device, dtype=torch.float32, generator=generator)
            x_cur = torch.where(locked_bool.unsqueeze(-1), x_locked_wht, x_0)
            x1_sc = torch.where(locked_bool.unsqueeze(-1), x_locked_wht, torch.zeros_like(x_cur))
            sc_flag = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)

            for m in range(steps):
                t_m = float(m) / float(steps)
                t_slot = torch.where(locked_bool, torch.ones((bsz, l_canvas_max), device=device, dtype=torch.float32), torch.full((bsz, l_canvas_max), t_m, device=device, dtype=torch.float32))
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
                x1_sc = torch.where(locked_bool.unsqueeze(-1), x_locked_wht, x1_pred.float())
                sc_flag = torch.ones((bsz, l_canvas_max), device=device, dtype=torch.float32)
                last_gate_logits = gate_logits.float()

            h_phys_gen = self.unwhiten_sub(x_cur) * canvas_mask.unsqueeze(-1)
            vocab_logits, trans_valid_logits = translator(h_phys_gen, apply_neighbor_jitter=False)
            raw_confs, raw_ids = F.softmax(vocab_logits.float(), dim=-1).max(dim=-1)
            trans_valid_prob = F.softmax(trans_valid_logits.float(), dim=-1)[..., 1] if (trans_valid_logits.ndim == 3 and trans_valid_logits.size(-1) == 2) else torch.sigmoid(trans_valid_logits.float().squeeze(-1))
            comb_valid = 0.5 * (trans_valid_prob + torch.sigmoid(last_gate_logits))

            x_post_ode = x_cur.clone() if return_round_trace else None
            if r_idx < n_rounds - 1:
                for i in range(bsz):
                    est_len = int(l_ref[i].item())
                    target_locked = min(est_len, math.ceil(est_len * (r_idx + 1) / n_rounds))
                    n_new = target_locked - int(locked_bool[i, :est_len].sum().item())
                    if n_new > 0:
                        u_idx = torch.nonzero(~locked_bool[i, :est_len], as_tuple=False).squeeze(-1)
                        if u_idx.numel() > 0:
                            pick = u_idx[torch.topk(raw_confs[i, u_idx], k=min(n_new, int(u_idx.numel())), largest=True).indices]
                            locked_bool[i, pick] = True
                            locked_ids[i, pick] = raw_ids[i, pick]
                            x_locked_wht[i, pick] = x_cur[i, pick]
            if return_round_trace and x_post_ode is not None:
                round_trace.append({
                    "x_cur": x_post_ode, "locked_mask": locked_bool.clone(),
                    "locked_ids": locked_ids.clone(), "x_locked_wht": x_locked_wht.clone(),
                })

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
                    if j >= 1 and (float(comb_valid[i, j].item()) < valid_threshold or int(raw_ids[i, j].item()) == int(pad_token_id)):
                        break
                    n_keep = j + 1
                n_keep = max(1, n_keep)
            gen_lens[i] = n_keep
            gen_ids[i, :n_keep] = raw_ids[i, :n_keep]
            gen_confs[i] = raw_confs[i, :n_keep].mean()
            gen_texts.append(self._decode_ids(tokenizer, gen_ids[i, :n_keep].tolist()))

        out: Dict[str, Any] = {
            "gen_ids": gen_ids, "gen_lens": gen_lens, "pred_len": pred_len, "h_phys_gen": h_phys_gen,
            "gen_texts": gen_texts, "gen_confs": gen_confs, "mean_p_copy": p_copy_sum / max(1, p_copy_cnt),
        }
        if return_round_trace:
            out["round_trace"] = round_trace
        return out
