"""Phase 4 v3.5 Dual-Track Bidirectional Broca Flow (Pure 32-D Subspace, PyTorch/CUDA).

Parallel rectified-flow decoder with:
  - Sinusoidal `TimestepEmbedder` and bidirectional AdaLN + cross-attention `BidirBrocaBlock`
  - `DualTrackChunkLengthPredictor` (chunk + gated macro/beat + masked ctx mean -> L_k)
  - `DualTrackBidirBrocaFlowV3`: pure 32-D subspace readout with #047 prototype soft
    attractor, decoupled valid gate (Graveyard #1/#2), 50% self-conditioning, frozen
    Phase-2 translator CE supervision, and 12-step parallel Euler ODE sampling.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA
from model.phase4_causal_broca_v3_cuda import split_into_micro_chunks

__all__ = [
    "split_into_micro_chunks",
    "TimestepEmbedder",
    "BidirBrocaBlock",
    "DualTrackChunkLengthPredictor",
    "DualTrackBidirBrocaFlowV3",
]


class TimestepEmbedder(nn.Module):
    """Standard sinusoidal flow-time embedder for scalar t in [0, 1]."""

    def __init__(self, dim: int, freq_dim: int = 256, max_period: float = 10000.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.freq_dim = int(freq_dim)
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / max(1, half)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_f = t.float().reshape(-1, 1) * 1000.0
        args = t_f * self.freqs.to(device=t.device, dtype=torch.float32).unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class BidirBrocaBlock(nn.Module):
    """AdaLN-modulated bidirectional self-attention + cross-attention + GELU FFN."""

    def __init__(self, d_flow: int = 512, n_heads: int = 8, ffn_mult: int = 4) -> None:
        super().__init__()
        if d_flow % n_heads != 0:
            raise ValueError(f"d_flow ({d_flow}) must be divisible by n_heads ({n_heads})")
        self.d_flow = int(d_flow)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_flow // self.n_heads

        self.norm_sa = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.sa_qkv = nn.Linear(self.d_flow, 3 * self.d_flow)
        self.sa_out = nn.Linear(self.d_flow, self.d_flow)

        self.norm_ca = nn.LayerNorm(self.d_flow)
        self.ca_q = nn.Linear(self.d_flow, self.d_flow)
        self.ca_kv = nn.Linear(self.d_flow, 2 * self.d_flow)
        self.ca_out = nn.Linear(self.d_flow, self.d_flow)

        self.norm_ffn = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_flow, self.d_flow * ffn_mult),
            nn.GELU(),
            nn.Linear(self.d_flow * ffn_mult, self.d_flow),
        )

        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(self.d_flow, 4 * self.d_flow))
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
        shift_sa, scale_sa, shift_ffn, scale_ffn = self.adaln(cond_vec).unsqueeze(1).chunk(4, dim=-1)
        scale = self.head_dim ** -0.5
        valid_canvas = canvas_mask > 0.5
        mask_3d = valid_canvas.unsqueeze(-1).to(dtype=x.dtype)

        # 1. FP32-safe masked bidirectional self-attention across active canvas slots
        h_sa = self.norm_sa(x) * (1.0 + scale_sa) + shift_sa
        q, k, v = self.sa_qkv(h_sa).chunk(3, dim=-1)
        q, k, v = self._split(q), self._split(k), self._split(v)
        sa_scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        sa_scores = sa_scores.masked_fill((~valid_canvas).unsqueeze(1).unsqueeze(2), -1e9)
        sa_attn = torch.matmul(F.softmax(sa_scores, dim=-1).to(v.dtype), v)
        x = (x + self.sa_out(self._merge(sa_attn))) * mask_3d

        # 2. Cross-attention to conditioning kv_bank (FP32 masked softmax)
        cq = self._split(self.ca_q(self.norm_ca(x)))
        ck, cv = self.ca_kv(kv_bank).chunk(2, dim=-1)
        ca_scores = torch.matmul(cq.float(), self._split(ck).float().transpose(-2, -1)) * scale
        ca_scores = ca_scores.masked_fill((~kv_valid.bool()).unsqueeze(1).unsqueeze(2), -1e9)
        ca_attn = torch.matmul(F.softmax(ca_scores, dim=-1).to(cv.dtype), self._split(cv))
        x = (x + self.ca_out(self._merge(ca_attn))) * mask_3d

        # 3. Pre-norm AdaLN-modulated residual GELU FFN
        h_ffn = self.norm_ffn(x) * (1.0 + scale_ffn) + shift_ffn
        return (x + self.ffn(h_ffn)) * mask_3d


class DualTrackChunkLengthPredictor(nn.Module):
    """Predicts exact raw character length L_k (no BOS/EOS) from dual-track intents + ctx."""

    def __init__(
        self,
        d_z: int = 1024,
        d_macro: int = 1024,
        d_ctx: int = 1024,
        d_beat: int = 64,
        hidden_dim: int = 512,
        max_beats: int = 16,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_macro = int(d_macro)
        self.d_ctx = int(d_ctx)
        self.d_beat = int(d_beat)
        self.max_beats = int(max_beats)

        self.beat_emb = nn.Embedding(self.max_beats, self.d_beat)
        in_dim = self.d_z + self.d_macro + self.d_beat + self.d_ctx
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = z_chunk_wht.size(0)
        device, dtype = z_chunk_wht.device, z_chunk_wht.dtype

        if has_macro is None:
            gate = torch.ones(bsz, 1, device=device, dtype=dtype) if z_macro_wht is not None else torch.zeros(bsz, 1, device=device, dtype=dtype)
        else:
            gate = has_macro.to(device=device, dtype=dtype).reshape(bsz, 1)

        macro_vec = torch.zeros(bsz, self.d_macro, device=device, dtype=dtype) if z_macro_wht is None else z_macro_wht.to(device=device, dtype=dtype)
        macro_vec = macro_vec * gate

        b_idx = torch.zeros(bsz, device=device, dtype=torch.long) if beat_idx is None else beat_idx.to(device=device, dtype=torch.long).clamp(0, self.max_beats - 1)
        beat_vec = self.beat_emb(b_idx).to(dtype=dtype) * gate

        if ctx_tokens is not None and ctx_tokens.size(1) > 0:
            ctx_t = ctx_tokens.to(device=device, dtype=dtype)
            if ctx_mask is None:
                c_mask = torch.ones(bsz, ctx_t.size(1), device=device, dtype=dtype)
            else:
                c_mask = (ctx_mask.to(device=device) > 0).to(dtype=dtype)
            denom = c_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            ctx_mean = (ctx_t * c_mask.unsqueeze(-1)).sum(dim=1) / denom
        else:
            ctx_mean = torch.zeros(bsz, self.d_ctx, device=device, dtype=dtype)

        feat = torch.cat([z_chunk_wht, macro_vec, beat_vec, ctx_mean], dim=-1)
        return F.softplus(self.mlp(feat).float()).squeeze(-1) + 1.0


class DualTrackBidirBrocaFlowV3(nn.Module):
    """Pure 32-D bidirectional parallel rectified-flow decoder with dual-track conditioning."""

    def __init__(
        self,
        d_sub: int = 32,
        d_z: int = 1024,
        d_macro: int = 1024,
        d_ctx: int = 1024,
        d_flow: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_mult: int = 4,
        vocab_size: int = 8000,
        max_beats: int = 16,
        sub_mean: Optional[torch.Tensor] = None,
        sub_std: Optional[torch.Tensor] = None,
        proto_unit: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.d_sub = int(d_sub)
        self.d_z = int(d_z)
        self.d_macro = int(d_macro)
        self.d_ctx = int(d_ctx)
        self.d_flow = int(d_flow)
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
        pos_freqs = math.pi * (2.0 ** torch.arange(8, dtype=torch.float32))

        self.register_buffer("sub_mean", mean_buf)
        self.register_buffer("sub_std", std_buf)
        self.register_buffer("proto_unit", proto_buf)
        self.register_buffer("pos_freqs", pos_freqs, persistent=False)

        # Canvas input + sinusoidal relative & absolute slot projections
        self.slot_in_proj = nn.Linear(2 * self.d_sub + 2, self.d_flow)
        self.rel_pos_proj = nn.Linear(16, self.d_flow)
        self.abs_pos_proj = nn.Linear(16, self.d_flow)

        # Dual-track conditioning (4 chunk KV + 2 gated macro KV + optional ctx KV)
        self.time_embed = TimestepEmbedder(self.d_flow)
        self.chunk_intent_proj = nn.Linear(self.d_z, 4 * self.d_flow)
        self.chunk_feat_proj = nn.Sequential(nn.Linear(self.d_z, self.d_flow), nn.SiLU(), nn.Linear(self.d_flow, self.d_flow))
        self.macro_feat_proj = nn.Linear(self.d_macro, self.d_flow)
        self.beat_emb = nn.Embedding(self.max_beats, self.d_flow)
        self.macro_kv_proj = nn.Linear(self.d_flow, 2 * self.d_flow)
        self.ctx_proj = nn.Linear(self.d_ctx, self.d_flow)

        self.blocks = nn.ModuleList([BidirBrocaBlock(self.d_flow, self.n_heads, ffn_mult) for _ in range(self.n_layers)])
        self.final_norm = nn.LayerNorm(self.d_flow)

        # FP32 physical 32-D readout + #047 soft prototype attractor + decoupled valid gate
        self.out_32 = nn.Linear(self.d_flow, self.d_sub)
        self.valid_gate_head = nn.Linear(self.d_flow, 1)
        self.proto_temp = nn.Parameter(torch.tensor(10.0))
        self.proto_gate = nn.Parameter(torch.tensor(-2.0))

    @torch.no_grad()
    def set_subspace_stats(self, sub_mean: torch.Tensor, sub_std: torch.Tensor) -> None:
        self.sub_mean.copy_(sub_mean.detach().to(device=self.sub_mean.device, dtype=torch.float32))
        self.sub_std.copy_(sub_std.detach().to(device=self.sub_std.device, dtype=torch.float32).clamp(min=1e-6))

    @torch.no_grad()
    def set_prototypes(self, proto: torch.Tensor) -> None:
        unit = F.normalize(proto.detach().to(device=self.proto_unit.device, dtype=torch.float32), dim=-1)
        self.proto_unit.copy_(unit)

    def whiten_sub(self, h_phys: torch.Tensor) -> torch.Tensor:
        return (h_phys.float() - self.sub_mean.float()) / self.sub_std.float().clamp(min=1e-6)

    def unwhiten_sub(self, x_wht: torch.Tensor) -> torch.Tensor:
        return x_wht.float() * self.sub_std.float() + self.sub_mean.float()

    def build_conditioning(
        self,
        t: torch.Tensor,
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

        if has_macro is None:
            gate = torch.ones(bsz, device=device, dtype=dtype) if z_macro_wht is not None else torch.zeros(bsz, device=device, dtype=dtype)
        else:
            gate = has_macro.to(device=device, dtype=dtype).reshape(bsz)

        macro_in = torch.zeros(bsz, self.d_macro, device=device, dtype=dtype) if z_macro_wht is None else z_macro_wht.to(device=device, dtype=dtype)
        b_idx = torch.zeros(bsz, device=device, dtype=torch.long) if beat_idx is None else beat_idx.to(device=device, dtype=torch.long).clamp(0, self.max_beats - 1)
        macro_feat = self.macro_feat_proj(macro_in)
        beat_feat = self.beat_emb(b_idx).to(dtype=dtype)
        macro_sum = macro_feat + beat_feat
        macro_tokens = self.macro_kv_proj(macro_sum).view(bsz, 2, self.d_flow) * gate.view(bsz, 1, 1)

        cond_vec = chunk_feat + gate.view(bsz, 1) * macro_sum + self.time_embed(t).to(dtype=dtype)

        kv_list = [chunk_tokens, macro_tokens]
        valid_list = [
            torch.ones(bsz, 4, device=device, dtype=torch.bool),
            (gate > 0.5).view(bsz, 1).expand(bsz, 2),
        ]
        if ctx_tokens is not None and ctx_tokens.size(1) > 0:
            kv_list.append(self.ctx_proj(ctx_tokens.to(device=device, dtype=dtype)))
            if ctx_mask is None:
                valid_list.append(torch.ones(bsz, ctx_tokens.size(1), device=device, dtype=torch.bool))
            else:
                valid_list.append(ctx_mask.to(device=device) > 0)

        return cond_vec, torch.cat(kv_list, dim=1), torch.cat(valid_list, dim=1)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        canvas_mask: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        x1_sc: Optional[torch.Tensor] = None,
        sc_flag: Optional[torch.Tensor] = None,
        l_ref: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seq_len, _ = x_t.shape
        device, dtype = x_t.device, z_chunk_wht.dtype
        c_mask = canvas_mask.to(device=device, dtype=torch.float32)

        x_in = x_t.to(dtype=dtype)
        sc_in = torch.zeros_like(x_in) if x1_sc is None else x1_sc.to(device=device, dtype=dtype)
        if sc_flag is None:
            sc_f = torch.zeros(bsz, seq_len, 1, device=device, dtype=dtype)
        elif sc_flag.ndim == 1:
            sc_f = sc_flag.to(device=device, dtype=dtype).view(bsz, 1, 1).expand(bsz, seq_len, 1)
        elif sc_flag.ndim == 2:
            sc_f = sc_flag.to(device=device, dtype=dtype).unsqueeze(-1).expand(bsz, seq_len, 1)
        else:
            sc_f = sc_flag.to(device=device, dtype=dtype)

        ref = c_mask.sum(dim=1).clamp(min=1.0) if l_ref is None else l_ref.to(device=device, dtype=torch.float32).clamp(min=1.0)
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, seq_len)
        rel_pos = pos / (ref - 1.0).clamp(min=1.0).unsqueeze(1)
        abs_pos = pos / 32.0

        freqs = self.pos_freqs.to(device=device, dtype=torch.float32).view(1, 1, -1)
        rel_emb = torch.cat([torch.sin(rel_pos.unsqueeze(-1) * freqs), torch.cos(rel_pos.unsqueeze(-1) * freqs)], dim=-1)
        abs_emb = torch.cat([torch.sin(abs_pos.unsqueeze(-1) * freqs), torch.cos(abs_pos.unsqueeze(-1) * freqs)], dim=-1)

        slot_feat = torch.cat([x_in, sc_in, sc_f, rel_pos.unsqueeze(-1).to(dtype=dtype)], dim=-1)
        h = self.slot_in_proj(slot_feat) + self.rel_pos_proj(rel_emb.to(dtype=dtype)) + self.abs_pos_proj(abs_emb.to(dtype=dtype))
        h = h * (c_mask > 0.5).unsqueeze(-1).to(dtype=dtype)

        cond_vec, kv_bank, kv_valid = self.build_conditioning(
            t, z_chunk_wht, z_macro_wht=z_macro_wht, has_macro=has_macro,
            beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
        )
        for blk in self.blocks:
            h = blk(h, cond_vec, c_mask, kv_bank, kv_valid)

        # FP32 physical 32-D readout + #047 prototype soft attractor + decoupled valid gate
        h_f32 = self.final_norm(h).float()
        x1_raw_wht = F.linear(h_f32, self.out_32.weight.float(), self.out_32.bias.float())
        h_raw = self.unwhiten_sub(x1_raw_wht)
        proto = self.proto_unit.float()
        sims = F.normalize(h_raw, dim=-1, eps=1e-6) @ proto.transpose(0, 1)
        probs = F.softmax(self.proto_temp.float().clamp(1.0, 40.0) * sims, dim=-1)
        proto_attr = probs @ proto
        h_phys = h_raw + (t.float().reshape(bsz, 1, 1) ** 2) * torch.sigmoid(self.proto_gate.float()) * proto_attr
        x1_pred = self.whiten_sub(h_phys)
        valid_gate_logits = F.linear(h_f32, self.valid_gate_head.weight.float(), self.valid_gate_head.bias.float()).squeeze(-1)
        return x1_pred, valid_gate_logits, {"h_phys": h_phys, "h_raw": h_raw, "proto_attr": proto_attr}

    def compute_loss(
        self,
        target_ids: torch.Tensor,
        target_h_sub: torch.Tensor,
        valid_len: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        translator: ContinuousToTextTranslator32DCUDA,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        length_predictor: Optional[DualTrackChunkLengthPredictor] = None,
        sc_prob: float = 0.50,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        bsz = z_chunk_wht.size(0)
        device = z_chunk_wht.device
        v_len = valid_len.to(device=device, dtype=torch.long).clamp(min=1, max=max_canvas_len)
        l_item_canvas = (v_len + int(canvas_margin)).clamp(min=4, max=max_canvas_len)
        l_item_canvas = torch.maximum(l_item_canvas, v_len)
        l_cap = int(l_item_canvas.max().item())

        tgt_h = target_h_sub.to(device=device, dtype=torch.float32)
        tgt_ids = target_ids.to(device=device, dtype=torch.long)
        if tgt_h.size(1) < l_cap:
            tgt_h = F.pad(tgt_h, (0, 0, 0, l_cap - tgt_h.size(1)), value=0.0)
        else:
            tgt_h = tgt_h[:, :l_cap]
        if tgt_ids.size(1) < l_cap:
            tgt_ids = F.pad(tgt_ids, (0, l_cap - tgt_ids.size(1)), value=int(pad_token_id))
        else:
            tgt_ids = tgt_ids[:, :l_cap]

        pos = torch.arange(l_cap, device=device).unsqueeze(0)
        valid_slot = pos < v_len.unsqueeze(1)
        canvas_bool = pos < l_item_canvas.unsqueeze(1)
        tail_slot = (~valid_slot) & canvas_bool
        canvas_mask = canvas_bool.float()

        h_tgt_phys = torch.where(valid_slot.unsqueeze(-1), tgt_h, torch.zeros_like(tgt_h))
        x_1 = self.whiten_sub(h_tgt_phys)
        x_0 = torch.randn_like(x_1)
        t = torch.rand(bsz, device=device, dtype=torch.float32)
        x_t = (1.0 - t.view(bsz, 1, 1)) * x_0 + t.view(bsz, 1, 1) * x_1

        # 50% Self-Conditioning (detached pass with x1_sc=0, sc_flag=0)
        x1_sc = torch.zeros_like(x_1)
        sc_flag = torch.zeros(bsz, device=device, dtype=torch.float32)
        if sc_prob > 0.0:
            use_sc = torch.rand(bsz, device=device) < float(sc_prob)
            if bool(use_sc.any()):
                with torch.no_grad():
                    sc_pred, _, _ = self.forward(
                        x_t, t, canvas_mask, z_chunk_wht,
                        z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx,
                        ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, x1_sc=None, sc_flag=None, l_ref=v_len,
                    )
                sc_f = use_sc.float()
                x1_sc = sc_pred.detach() * sc_f.view(bsz, 1, 1)
                sc_flag = sc_f

        x1_pred, valid_gate_logits, aux = self.forward(
            x_t, t, canvas_mask, z_chunk_wht,
            z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx,
            ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, x1_sc=x1_sc, sc_flag=sc_flag, l_ref=v_len,
        )
        h_phys = aux["h_phys"]

        # 1. Weighted x1 MSE (1.0 on valid_slot, 0.20 on tail_slot)
        w_slot = valid_slot.float() + 0.20 * tail_slot.float()
        loss_x1 = ((x1_pred.float() - x_1.float()).pow(2).mean(dim=-1) * w_slot).sum() / w_slot.sum().clamp(min=1.0)

        # 2. Adjacent 1st-order transition MSE on consecutive valid slots
        adj_mask = valid_slot[:, :-1] & valid_slot[:, 1:] if l_cap > 1 else torch.zeros((bsz, 0), device=device, dtype=torch.bool)
        if bool(adj_mask.any()):
            diff_p = x1_pred.float()[:, 1:] - x1_pred.float()[:, :-1]
            diff_t = x_1.float()[:, 1:] - x_1.float()[:, :-1]
            loss_adj = ((diff_p - diff_t).pow(2).mean(dim=-1) * adj_mask.float()).sum() / adj_mask.float().sum().clamp(min=1.0)
        else:
            loss_adj = torch.zeros((), device=device, dtype=torch.float32)

        # 3. Physical 32-D cosine loss on valid slots
        cos_sim = F.cosine_similarity(h_phys.float(), h_tgt_phys.float(), dim=-1, eps=1e-6)
        loss_cos = (1.0 - cos_sim[valid_slot]).mean() if bool(valid_slot.any()) else torch.zeros((), device=device, dtype=torch.float32)

        # 4. Time-weighted CE through frozen Phase-2 translator (grads flow into h_phys)
        h_phys_masked = torch.where(valid_slot.unsqueeze(-1), h_phys.float(), torch.zeros_like(h_phys.float()))
        vocab_logits, _ = translator(h_phys_masked, apply_neighbor_jitter=False)
        t_slot = (0.2 + 0.8 * t).unsqueeze(1).expand(bsz, l_cap)
        if bool(valid_slot.any()):
            ce_valid = F.cross_entropy(vocab_logits.float()[valid_slot], tgt_ids[valid_slot], reduction="none")
            loss_trans_ce = (ce_valid * t_slot[valid_slot]).mean()
        else:
            loss_trans_ce = torch.zeros((), device=device, dtype=torch.float32)

        # 5. Decoupled valid gate BCE across active canvas
        loss_gate = F.binary_cross_entropy_with_logits(valid_gate_logits.float()[canvas_bool], valid_slot.float()[canvas_bool])

        # 6. Optional length predictor Smooth-L1 loss
        if length_predictor is not None:
            pred_len = length_predictor(
                z_chunk_wht, z_macro_wht=z_macro_wht, has_macro=has_macro,
                beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
            )
            loss_len = F.smooth_l1_loss(pred_len.float(), v_len.float(), beta=1.5)
        else:
            loss_len = torch.zeros((), device=device, dtype=torch.float32)

        total_loss = (
            1.0 * loss_x1 + 0.5 * loss_adj + 0.5 * loss_cos
            + 0.75 * loss_trans_ce + 0.5 * loss_gate + 0.1 * loss_len
        )
        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_x1": float(loss_x1.detach().item()),
            "loss_adj": float(loss_adj.detach().item()),
            "loss_cos": float(loss_cos.detach().item()),
            "loss_trans_ce": float(loss_trans_ce.detach().item()),
            "loss_gate": float(loss_gate.detach().item()),
            "loss_len": float(loss_len.detach().item()),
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
    def sample_batch(
        self,
        z_chunk_wht: torch.Tensor,
        translator: ContinuousToTextTranslator32DCUDA,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        length_predictor: Optional[DualTrackChunkLengthPredictor] = None,
        ode_steps: int = 12,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        valid_threshold: float = 0.5,
        pad_token_id: int = 256,
        tokenizer: Optional[Any] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        bsz = z_chunk_wht.size(0)
        device = z_chunk_wht.device
        max_ref = max(1, int(max_canvas_len) - int(canvas_margin))

        if length_predictor is not None:
            pred_len = length_predictor(
                z_chunk_wht, z_macro_wht=z_macro_wht, has_macro=has_macro,
                beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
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
        pos = torch.arange(l_canvas_max, device=device).unsqueeze(0)
        canvas_mask = (pos < l_item_canvas.unsqueeze(1)).float()

        x_cur = torch.randn((bsz, l_canvas_max, self.d_sub), device=device, dtype=torch.float32, generator=generator)
        x1_sc: Optional[torch.Tensor] = None
        sc_flag: Optional[torch.Tensor] = None
        last_gate_logits = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)

        steps = max(1, int(ode_steps))
        dt = 1.0 / float(steps)
        for m in range(steps):
            t_m = float(m) / float(steps)
            t_vec = torch.full((bsz,), t_m, device=device, dtype=torch.float32)
            x1_pred, gate_logits, _ = self.forward(
                x_cur, t_vec, canvas_mask, z_chunk_wht,
                z_macro_wht=z_macro_wht, has_macro=has_macro, beat_idx=beat_idx,
                ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, x1_sc=x1_sc, sc_flag=sc_flag, l_ref=l_ref,
            )
            v_pred = (x1_pred.float() - x_cur) / max(1.0 - t_m, 1e-4)
            x_cur = x_cur + v_pred * dt
            x1_sc = x1_pred.float()
            sc_flag = torch.ones(bsz, device=device, dtype=torch.float32)
            last_gate_logits = gate_logits.float()

        h_phys_gen = self.unwhiten_sub(x_cur) * canvas_mask.unsqueeze(-1)
        vocab_logits, trans_valid_logits = translator(h_phys_gen, apply_neighbor_jitter=False)
        vocab_probs = F.softmax(vocab_logits.float(), dim=-1)
        raw_confs, raw_ids = vocab_probs.max(dim=-1)

        if trans_valid_logits.ndim == 3 and trans_valid_logits.size(-1) == 2:
            trans_valid_prob = F.softmax(trans_valid_logits.float(), dim=-1)[..., 1]
        else:
            trans_valid_prob = torch.sigmoid(trans_valid_logits.float().squeeze(-1))
        comb_valid = 0.5 * (trans_valid_prob + torch.sigmoid(last_gate_logits))

        gen_ids = torch.full((bsz, l_canvas_max), int(pad_token_id), device=device, dtype=torch.long)
        gen_lens = torch.ones(bsz, device=device, dtype=torch.long)
        gen_confs = torch.zeros(bsz, device=device, dtype=torch.float32)
        gen_texts: List[str] = []

        for i in range(bsz):
            if use_true_len:
                n_keep = int(l_ref[i].item())
            else:
                cap_i = int(l_item_canvas[i].item())
                n_keep = 0
                for j in range(cap_i):
                    if j >= 1 and (float(comb_valid[i, j].item()) < valid_threshold or int(raw_ids[i, j].item()) == int(pad_token_id)):
                        break
                    n_keep = j + 1
                n_keep = max(1, n_keep)
            gen_lens[i] = n_keep
            gen_ids[i, :n_keep] = raw_ids[i, :n_keep]
            gen_confs[i] = raw_confs[i, :n_keep].mean()
            gen_texts.append(self._decode_ids(tokenizer, gen_ids[i, :n_keep].tolist()))

        return {
            "gen_ids": gen_ids,
            "gen_lens": gen_lens,
            "pred_len": pred_len,
            "h_phys_gen": h_phys_gen,
            "gen_texts": gen_texts,
            "gen_confs": gen_confs,
        }
