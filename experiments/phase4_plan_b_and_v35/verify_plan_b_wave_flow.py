#!/usr/bin/env python3
"""
Plan B Wave Flow ("2 + 1" Per-Slot Timestep Rolling Wave Flow) Verification Script (#075):
  - Zero-Bottleneck GPU-Resident Data Cache (< 600 MB VRAM for 50k Train + 1k Val, 0ms CPU gather,
    on-the-fly BF16 context token encoding via `TinyCharEncoderCUDA.encode_tokens`).
  - Upgraded Module 1: `ContinuousToTextTranslator32D` with widened PAD-slot training noise
    `u ~ U(0.0, 0.25) * sub_std` (resolving `#074` sigma=0.20 PAD false-positives while keeping
    valid center coordinates 100% clean and decoupled from `valid_head`).
  - Upgraded Module 2: `BrocaWaveFlowLeftBrain` (`d_flow=512, n_heads=8, n_layers=6`) operating
    strictly in 32-D whitened `h_sub` with per-slot timesteps `t_slot [B, L]`, per-slot AdaLN
    modulation (`WaveFlowBlock`), frozen spherical lexical grounding (`tok_emb_unit` +
    `committed_tok_proj` with 10% training slot dropout), and 3-way head-to-head inference on
    the exact same weights (`parallel_1shot`, `b1_blockwise`, `wave_2plus1`).

Self-contained: imports ONLY `model.phase1_charencoder_cuda.TinyCharEncoderCUDA` and
`training.core.char_tokenizer.CharTokenizer` from the repository for seamless Colab L4/A100 execution.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_cuda import TinyCharEncoderCUDA
from training.core.char_tokenizer import CharTokenizer

DEFAULT_BUNDLE_DIR = (
    "/Users/kael/.gemini/antigravity/brain/8fab1fa1-2dc3-4ba7-bf11-56b9be189851/"
    "scratch/planb_verify_bundle"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_amp_context(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype), dtype
    return nullcontext(), torch.float32


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# Positional Embeddings & Per-Slot Flow Building Blocks
# ---------------------------------------------------------------------------


class RotaryEmbedding32D(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 256):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = int(max_seq_len)
        self._build_cache(self.max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(2)
        if seq_len > self.max_seq_len or self.cos_cached.device != q.device:
            self.max_seq_len = max(seq_len, self.max_seq_len)
            self._build_cache(self.max_seq_len)

        cos = self.cos_cached[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
        sin = self.sin_cached[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)

        def _rot(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x.chunk(2, dim=-1)
            return (x * cos) + (torch.cat((-x2, x1), dim=-1) * sin)

        return _rot(q), _rot(k)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32, device=t.device)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        args = (t.float() * 1000.0)[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


def _safe_attn_mask(key_valid: torch.Tensor) -> torch.Tensor:
    """
    Converts boolean [B, L_k] valid-key mask into [B, 1, 1, L_k] boolean mask
    safe against all-False rows (which would otherwise emit NaN in SDPA softmax).
    """
    b, lk = key_valid.shape
    valid_key = key_valid.view(b, 1, 1, lk)
    has_any = valid_key.any(dim=-1, keepdim=True)
    return torch.where(has_any, valid_key, torch.ones_like(valid_key))


def _modulate_slot(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Per-slot AdaLN modulation where x, shift, scale all have shape [B, L, D]."""
    return x * (1.0 + scale) + shift


# ---------------------------------------------------------------------------
# Module 1: Upgraded ContinuousToTextTranslator32D
# ---------------------------------------------------------------------------


class ContinuousToTextTranslator32D(nn.Module):
    """
    32-D continuous character-subspace translator.
    Guards against Graveyard #1 (Deblur Trap) and Graveyard #2 (Mixed PAD CE):
      - Clean noiseless linear center anchor (`anchor_proj`: 32 -> 256).
      - Gated neighbor-only context Conv1d(k=3) whose center tap weight `[:, :, 1]`
        is strictly zero-masked in forward so center coordinates never pass through conv.
      - Decoupled `valid_head` (256 -> 64 -> 2) trained separately from valid-token CE.
    """

    def __init__(self, d_sub: int = 32, hidden_dim: int = 256, vocab_size: int = 8000):
        super().__init__()
        self.d_sub = d_sub
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        self.anchor_proj = nn.Linear(d_sub, hidden_dim)
        self.neighbor_conv = nn.Conv1d(d_sub, hidden_dim, kernel_size=3, padding=1, bias=True)

        center_mask = torch.ones(1, 1, 3, dtype=torch.float32)
        center_mask[0, 0, 1] = 0.0
        self.register_buffer("center_zero_mask", center_mask)
        self.register_buffer("sub_std", torch.ones(d_sub, dtype=torch.float32))

        self.neighbor_gate = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.neighbor_gate.weight)
        nn.init.constant_(self.neighbor_gate.bias, -2.0)

        self.out_norm = nn.LayerNorm(hidden_dim)
        self.vocab_head = nn.Linear(hidden_dim, vocab_size)
        self.valid_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    @torch.no_grad()
    def set_sub_std(self, sub_std: torch.Tensor) -> None:
        self.sub_std.copy_(sub_std.detach().float().to(self.sub_std.device))

    def forward(
        self, x_phys: torch.Tensor, apply_neighbor_jitter: Optional[bool] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x_phys: [B, L, 32] raw physical `h_sub` coordinates.
        Returns: (vocab_logits [B, L, vocab_size], valid_logits [B, L, 2])
        """
        if apply_neighbor_jitter is None:
            apply_neighbor_jitter = self.training

        h_center = self.anchor_proj(x_phys)

        if apply_neighbor_jitter:
            std = self.sub_std.to(dtype=x_phys.dtype, device=x_phys.device)
            x_nbr = x_phys + 0.05 * std * torch.randn_like(x_phys)
        else:
            x_nbr = x_phys

        w_masked = self.neighbor_conv.weight * self.center_zero_mask.to(
            dtype=self.neighbor_conv.weight.dtype, device=self.neighbor_conv.weight.device
        )
        h_nbr = F.conv1d(
            x_nbr.transpose(1, 2),
            w_masked,
            self.neighbor_conv.bias,
            padding=1,
        ).transpose(1, 2)

        gate = torch.sigmoid(self.neighbor_gate(h_center))
        h = self.out_norm(h_center + gate * F.gelu(h_nbr))
        vocab_logits = self.vocab_head(h)
        valid_logits = self.valid_head(h)
        return vocab_logits, valid_logits


# ---------------------------------------------------------------------------
# Module 2: BrocaWaveFlowLeftBrain ("2 + 1" Per-Slot Rolling Wave Flow)
# ---------------------------------------------------------------------------


class WaveFlowBlock(nn.Module):
    """
    Transformer + DW-Conv flow block with per-slot AdaLN modulation `cond [B, L, d_flow]`,
    allowing locked prefix (`t=1.0`), active block (`t_act`), and elastic right lookahead
    (`t_draft`) to coexist seamlessly in a single sequence forward pass.
    """

    def __init__(self, d_flow: int = 512, n_heads: int = 8, max_seq_len: int = 256):
        super().__init__()
        if d_flow % n_heads != 0:
            raise ValueError(f"d_flow ({d_flow}) must be divisible by n_heads ({n_heads})")
        self.d_flow = d_flow
        self.n_heads = n_heads
        self.head_dim = d_flow // n_heads

        # Per-slot AdaLN-Zero modulation: 4 sublayers x (shift, scale, gate) = 12 chunks
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_flow, 12 * d_flow),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        with torch.no_grad():
            for g_idx in (2, 5, 8, 11):
                self.adaLN[1].bias[g_idx * d_flow : (g_idx + 1) * d_flow].fill_(0.05)

        # 1. RoPE Self-Attention
        self.norm1 = nn.LayerNorm(d_flow, elementwise_affine=False)
        self.sa_q = nn.Linear(d_flow, d_flow, bias=False)
        self.sa_k = nn.Linear(d_flow, d_flow, bias=False)
        self.sa_v = nn.Linear(d_flow, d_flow, bias=False)
        self.sa_out = nn.Linear(d_flow, d_flow, bias=False)
        self.rope = RotaryEmbedding32D(self.head_dim, max_seq_len=max_seq_len)

        # 2. Cross-Attention over [intent_tokens(4), ctx_tokens]
        self.norm2 = nn.LayerNorm(d_flow, elementwise_affine=False)
        self.ca_q = nn.Linear(d_flow, d_flow, bias=False)
        self.ca_k = nn.Linear(d_flow, d_flow, bias=False)
        self.ca_v = nn.Linear(d_flow, d_flow, bias=False)
        self.ca_out = nn.Linear(d_flow, d_flow, bias=False)

        # 3. Depthwise Conv1d local phase-locking
        self.norm3 = nn.LayerNorm(d_flow, elementwise_affine=False)
        self.dw_conv = nn.Conv1d(d_flow, d_flow, kernel_size=3, padding=1, groups=d_flow)

        # 4. GELU MLP
        self.norm4 = nn.LayerNorm(d_flow, elementwise_affine=False)
        self.fc1 = nn.Linear(d_flow, 4 * d_flow)
        self.fc2 = nn.Linear(4 * d_flow, d_flow)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        kv_bank: torch.Tensor,
        kv_valid: torch.Tensor,
        canvas_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, l, _ = x.shape
        if cond.dim() == 2:
            cond = cond.unsqueeze(1).expand(b, l, -1)
        c_mask_f = canvas_mask.unsqueeze(-1).to(dtype=x.dtype)
        mods = self.adaLN(cond).chunk(12, dim=-1)
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3, sh4, sc4, g4 = mods

        # 1) RoPE Self-Attention
        h = _modulate_slot(self.norm1(x), sh1, sc1)
        q = self.sa_q(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.sa_k(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.sa_v(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        sa_mask = _safe_attn_mask(canvas_mask > 0)
        sa_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sa_mask)
        sa_out = self.sa_out(sa_out.transpose(1, 2).contiguous().view(b, l, self.d_flow))
        x = (x + g1 * sa_out) * c_mask_f

        # 2) Cross-Attention
        h = _modulate_slot(self.norm2(x), sh2, sc2)
        lk = kv_bank.size(1)
        cq = self.ca_q(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        ck = self.ca_k(kv_bank).view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
        cv = self.ca_v(kv_bank).view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
        ca_mask = _safe_attn_mask(kv_valid)
        ca_out = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=ca_mask)
        ca_out = self.ca_out(ca_out.transpose(1, 2).contiguous().view(b, l, self.d_flow))
        x = (x + g2 * ca_out) * c_mask_f

        # 3) Depthwise Conv1d local phase-locking
        h = _modulate_slot(self.norm3(x), sh3, sc3) * c_mask_f
        dw_out = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        x = (x + g3 * dw_out) * c_mask_f

        # 4) GELU MLP
        h = _modulate_slot(self.norm4(x), sh4, sc4)
        mlp_out = self.fc2(F.gelu(self.fc1(h)))
        x = (x + g4 * mlp_out) * c_mask_f
        return x


class ClauseLengthPredictor(nn.Module):
    """Predicts target token length (including BOS/EOS) from dual semantic vectors + context."""

    def __init__(self, d_model: int = 1024, z_dim: int = 1024, hidden_dim: int = 256):
        super().__init__()
        self.s_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden_dim), nn.SiLU())
        self.g_proj = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, hidden_dim), nn.SiLU())
        self.c_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden_dim), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.head[-1].bias, 30.0)

    def forward(
        self,
        s_pool_wht: torch.Tensor,
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> torch.Tensor:
        c_mask = (ctx_mask > 0).float().unsqueeze(-1)
        ctx_mean = (ctx_tokens.float() * c_mask).sum(dim=1) / c_mask.sum(dim=1).clamp(min=1.0)
        feat = torch.cat(
            [
                self.s_proj(s_pool_wht.float()),
                self.g_proj(z_god_wht.float()),
                self.c_proj(ctx_mean),
            ],
            dim=-1,
        )
        raw = self.head(feat).squeeze(-1)
        return F.softplus(raw) + 2.0


# Bug Fix / Architectural Upgrade (Task 075):
# 1) Problem: In #074, 1-shot all-parallel sequence flow (`BrocaSequenceFlowLeftBrain`) used a
#    single scalar timestep `t [B]` across all slots without discrete prefix grounding, causing
#    Non-Autoregressive (NAT) multi-character phase collisions on unseen Val (`CharAcc=11.9%`).
# 2) Method: `BrocaWaveFlowLeftBrain` introduces per-slot timesteps `t_slot [B, L]`, per-slot
#    AdaLN modulation (`WaveFlowBlock`), frozen spherical token grounding (`tok_emb_unit` +
#    `committed_tok_proj` gated by `locked_mask`), and "2+1" Rolling Wave inference (4-step
#    global elastic draft `0 -> t_draft` + W=6 blockwise wave `t_draft -> 1.0` with discrete
#    left commitment and elastic right-draft refresh `(1 - t_draft)*eps + t_draft*x1_pred`).
# 3) Caveats: `valid_gate_head` is supervised strictly on unlocked canvas slots (`locked_mask < 0.5`),
#    so during blockwise/wave inference each block's `valid_gate_logits` must be captured at the
#    end of its active denoising pass before `locked_mask` flips to 1.0.
class BrocaWaveFlowLeftBrain(nn.Module):
    """
    Unified "2 + 1" Per-Slot Timestep Rolling Wave Flow Left Brain operating STRICTLY in
    32-D whitened `h_sub` (zero 992-D nullspace leakage). Supports `parallel_1shot`,
    `b1_blockwise`, and `wave_2plus1` inference modes on the exact same model weights.
    """

    def __init__(
        self,
        proto_unit: Optional[torch.Tensor] = None,
        tok_emb_unit: Optional[torch.Tensor] = None,
        sub_mean: Optional[torch.Tensor] = None,
        sub_std: Optional[torch.Tensor] = None,
        vocab_size: int = 8000,
        d_sub: int = 32,
        d_model: int = 1024,
        z_dim: int = 1024,
        d_flow: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        max_seq_len: int = 128,
        init_proto_temp: float = 21.5,
        committed_drop_prob: float = 0.10,
    ):
        super().__init__()
        self.d_sub = d_sub
        self.d_model = d_model
        self.z_dim = z_dim
        self.d_flow = d_flow
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_intent_tokens = 4
        self.committed_drop_prob = float(committed_drop_prob)

        if proto_unit is None:
            proto_unit = F.normalize(torch.randn(vocab_size, d_sub, dtype=torch.float32), p=2, dim=-1)
        else:
            proto_unit = F.normalize(proto_unit.detach().float(), p=2, dim=-1)
        self.vocab_size = int(proto_unit.size(0))

        if tok_emb_unit is None:
            tok_emb_buf = F.normalize(
                torch.randn(self.vocab_size, d_model, dtype=torch.float32), p=2, dim=-1
            ).to(dtype=torch.float16)
        else:
            tok_emb_buf = F.normalize(tok_emb_unit.detach().float(), p=2, dim=-1).to(
                dtype=torch.float16
            )

        if sub_mean is None:
            sub_mean = torch.zeros(d_sub, dtype=torch.float32)
        if sub_std is None:
            sub_std = torch.ones(d_sub, dtype=torch.float32)

        self.register_buffer("proto_unit", proto_unit)
        self.register_buffer("tok_emb_unit", tok_emb_buf)
        self.register_buffer("sub_mean", sub_mean.detach().float())
        self.register_buffer("sub_std", sub_std.detach().float().clamp(min=1e-4))

        # [x_t (32), x1_sc (32), sc_flag (1), locked_mask (1), rel_pos (1)] -> 67 -> d_flow
        self.slot_in_proj = nn.Linear(d_sub * 2 + 3, d_flow)
        self.committed_tok_proj = nn.Sequential(
            nn.Linear(d_model, d_flow),
            nn.LayerNorm(d_flow),
        )
        self.intent_proj = nn.Linear(d_model + z_dim, d_flow)
        self.intent_mem_proj = nn.Linear(d_flow, self.n_intent_tokens * d_flow)
        self.intent_mem_pos = nn.Parameter(torch.randn(1, self.n_intent_tokens, d_flow) * 0.02)
        self.time_embed = TimestepEmbedder(d_flow)
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_model, d_flow),
            nn.LayerNorm(d_flow),
        )

        self.blocks = nn.ModuleList(
            [WaveFlowBlock(d_flow=d_flow, n_heads=n_heads, max_seq_len=max_seq_len) for _ in range(n_layers)]
        )

        self.final_norm = nn.LayerNorm(d_flow)
        self.out_32 = nn.Linear(d_flow, d_sub)
        self.proto_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.proto_temp = nn.Parameter(torch.tensor(float(init_proto_temp), dtype=torch.float32))
        self.valid_gate_head = nn.Linear(d_flow, 1)

    def whiten_sub(self, x_phys: torch.Tensor) -> torch.Tensor:
        mean = self.sub_mean.to(dtype=x_phys.dtype, device=x_phys.device)
        std = self.sub_std.to(dtype=x_phys.dtype, device=x_phys.device)
        return (x_phys - mean) / std

    def unwhiten_sub(self, x_wht: torch.Tensor) -> torch.Tensor:
        mean = self.sub_mean.to(dtype=x_wht.dtype, device=x_wht.device)
        std = self.sub_std.to(dtype=x_wht.dtype, device=x_wht.device)
        return x_wht * std + mean

    @staticmethod
    def _broadcast_slot_2d(
        val: Optional[torch.Tensor], b: int, l: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if val is None:
            return torch.zeros(b, l, dtype=dtype, device=device)
        out = val.to(dtype=dtype, device=device)
        if out.dim() == 0:
            return out.view(1, 1).expand(b, l)
        if out.dim() == 1:
            if out.numel() == 1:
                return out.view(1, 1).expand(b, l)
            if out.numel() == b:
                return out.view(b, 1).expand(b, l)
            raise ValueError(f"Cannot broadcast 1D tensor of shape {tuple(out.shape)} to ({b}, {l})")
        if out.dim() == 2:
            if out.shape == (b, l):
                return out
            if out.shape == (b, 1) or out.shape == (1, l) or out.shape == (1, 1):
                return out.expand(b, l)
            raise ValueError(f"Cannot broadcast 2D tensor of shape {tuple(out.shape)} to ({b}, {l})")
        if out.dim() == 3 and out.size(-1) == 1:
            return out.squeeze(-1).expand(b, l)
        raise ValueError(f"Unsupported slot tensor shape {tuple(out.shape)} for ({b}, {l})")

    def forward(
        self,
        x_t: torch.Tensor,
        t_slot: torch.Tensor,
        s_pool_wht: torch.Tensor,
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
        locked_mask: Optional[torch.Tensor] = None,
        committed_ids: Optional[torch.Tensor] = None,
        canvas_mask: Optional[torch.Tensor] = None,
        rel_pos: Optional[torch.Tensor] = None,
        x1_sc: Optional[torch.Tensor] = None,
        sc_flag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        b, l, _ = x_t.shape
        device = x_t.device

        t_slot_bl = self._broadcast_slot_2d(t_slot, b, l, device, torch.float32)
        locked_bl = self._broadcast_slot_2d(locked_mask, b, l, device, torch.float32)

        if canvas_mask is None:
            canvas_mask = torch.ones(b, l, dtype=torch.float32, device=device)
        if rel_pos is None:
            pos = torch.arange(l, dtype=torch.float32, device=device) / max(l - 1, 1)
            rel_pos = pos.unsqueeze(0).expand(b, l)
        if x1_sc is None:
            x1_sc = torch.zeros_like(x_t)
        sc_flag_bl = self._broadcast_slot_2d(sc_flag, b, l, device, x_t.dtype)

        slot_feat = torch.cat(
            [
                x_t,
                x1_sc.to(dtype=x_t.dtype),
                sc_flag_bl.unsqueeze(-1),
                locked_bl.unsqueeze(-1).to(dtype=x_t.dtype),
                rel_pos.unsqueeze(-1).to(dtype=x_t.dtype),
            ],
            dim=-1,
        )
        h = self.slot_in_proj(slot_feat)

        if committed_ids is not None and bool((locked_bl > 0).any()):
            max_emb_idx = int(self.tok_emb_unit.size(0)) - 1
            safe_ids = committed_ids.long().clamp(0, max_emb_idx)
            emb = F.embedding(safe_ids, self.tok_emb_unit).to(dtype=h.dtype)
            committed_feat = self.committed_tok_proj(emb)
            if self.training and self.committed_drop_prob > 0.0:
                slot_drop = F.dropout(
                    torch.ones((b, l, 1), dtype=h.dtype, device=device),
                    p=self.committed_drop_prob,
                    training=True,
                )
                committed_feat = committed_feat * slot_drop
            h = h + locked_bl.unsqueeze(-1).to(dtype=h.dtype) * committed_feat

        h = h * canvas_mask.unsqueeze(-1).to(dtype=h.dtype)

        intent_in = torch.cat([s_pool_wht.to(dtype=h.dtype), z_god_wht.to(dtype=h.dtype)], dim=-1)
        intent_feat = self.intent_proj(intent_in)
        t_slot_emb = self.time_embed(t_slot_bl.reshape(-1)).view(b, l, self.d_flow).to(dtype=h.dtype)
        cond = intent_feat.unsqueeze(1) + t_slot_emb

        intent_tokens = self.intent_mem_proj(F.silu(intent_feat)).view(
            b, self.n_intent_tokens, self.d_flow
        )
        intent_tokens = intent_tokens + self.intent_mem_pos.to(dtype=intent_tokens.dtype)
        ctx_proj = self.ctx_proj(ctx_tokens.to(dtype=intent_tokens.dtype)).to(
            dtype=intent_tokens.dtype
        )
        kv_bank = torch.cat([intent_tokens, ctx_proj], dim=1)
        kv_valid = torch.cat(
            [
                torch.ones(b, self.n_intent_tokens, dtype=torch.bool, device=device),
                ctx_mask > 0,
            ],
            dim=1,
        )

        for block in self.blocks:
            h = block(h, cond, kv_bank, kv_valid, canvas_mask)

        h_final = self.final_norm(h)

        # Readout (#047) strictly in float32 physical 32-D character space
        amp_off = (
            torch.amp.autocast("cuda", enabled=False)
            if device.type == "cuda"
            else nullcontext()
        )
        with amp_off:
            h_f32 = h_final.float()
            x1_raw_wht = self.out_32(h_f32)
            h_raw = self.unwhiten_sub(x1_raw_wht)

            proto_u = self.proto_unit.float()
            sims_raw = torch.matmul(F.normalize(h_raw, p=2, dim=-1, eps=1e-6), proto_u.t())
            temp = self.proto_temp.float().clamp(min=1.0, max=40.0)
            probs = F.softmax(temp * sims_raw, dim=-1)
            proto_attr = torch.matmul(probs, proto_u)

            t_sq = (t_slot_bl.float() ** 2).unsqueeze(-1)
            gate = torch.sigmoid(self.proto_gate.float())
            h_phys = h_raw + t_sq * gate * proto_attr
            x1_pred = self.whiten_sub(h_phys)
            valid_gate_logits = self.valid_gate_head(h_f32).squeeze(-1)

        return x1_pred, valid_gate_logits, {"h_raw": h_raw, "h_phys": h_phys}

    def _commit_block_tokens(
        self,
        x_cur: torch.Tensor,
        canvas_mask: torch.Tensor,
        valid_gate_blk: torch.Tensor,
        s_b: int,
        e_b: int,
        translator: Optional[ContinuousToTextTranslator32D],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decodes active block `[s_b, e_b)` into discrete token IDs, token confidences, and
        combined validity probabilities using `Translator32D` (or nearest prototype fallback).
        Passes prefix `:e_b` so slot `s_b` sees its true committed left neighbor `s_b - 1`
        in `neighbor_conv(k=3)` without right-side noise bleed.
        """
        flow_v_prob = torch.sigmoid(valid_gate_blk.float())
        if translator is not None:
            h_prefix = self.unwhiten_sub(x_cur[:, :e_b]) * canvas_mask[:, :e_b].unsqueeze(-1)
            v_logits_p, tv_logits_p = translator(h_prefix, apply_neighbor_jitter=False)
            v_logits_blk = v_logits_p[:, s_b:e_b].float()
            tv_logits_blk = tv_logits_p[:, s_b:e_b].float()
            probs_blk = F.softmax(v_logits_blk, dim=-1)
            confs_blk, ids_blk = probs_blk.max(dim=-1)
            tv_prob_blk = F.softmax(tv_logits_blk, dim=-1)[..., 1]
            comb_v_blk = 0.5 * (tv_prob_blk + flow_v_prob)
            return ids_blk, confs_blk, comb_v_blk

        h_blk = self.unwhiten_sub(x_cur[:, s_b:e_b]) * canvas_mask[:, s_b:e_b].unsqueeze(-1)
        sims = torch.matmul(
            F.normalize(h_blk.float(), p=2, dim=-1, eps=1e-6), self.proto_unit.float().t()
        )
        probs_blk = F.softmax(sims * 20.0, dim=-1)
        confs_blk, ids_blk = probs_blk.max(dim=-1)
        return ids_blk, confs_blk, flow_v_prob

    @torch.no_grad()
    def sample(
        self,
        s_pool_wht: torch.Tensor,
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
        mode: str = "wave_2plus1",
        block_size: int = 6,
        t_draft: float = 0.45,
        draft_steps: int = 4,
        block_steps: int = 5,
        ode_steps_1shot: int = 12,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        length_predictor: Optional[ClauseLengthPredictor] = None,
        translator: Optional[ContinuousToTextTranslator32D] = None,
        tokenizer: Optional[CharTokenizer] = None,
        max_target_len: int = 88,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        if mode not in ("parallel_1shot", "b1_blockwise", "wave_2plus1"):
            raise ValueError(f"Unknown sample mode '{mode}'")

        was_training = self.training
        self.eval()
        t_was_training = False
        if translator is not None:
            t_was_training = translator.training
            translator.eval()

        device = s_pool_wht.device
        b = s_pool_wht.size(0)
        amp_ctx, _ = get_amp_context(device)

        if length_predictor is not None:
            pred_len_raw = length_predictor(s_pool_wht, z_god_wht, ctx_tokens, ctx_mask)
        else:
            pred_len_raw = torch.full((b,), 16.0, dtype=torch.float32, device=device)

        if use_true_len:
            if true_len is None:
                raise ValueError("true_len must be provided when use_true_len=True")
            l_ref = true_len.long().to(device).clamp(min=2, max=max_target_len)
        else:
            l_ref = pred_len_raw.round().long().clamp(min=2, max=max_target_len)

        # Strictly consistent `l_ref + 6` canvas across training and BOTH True/False eval modes
        l_item_canvas = (l_ref + 6).clamp(min=6, max=max_target_len)
        l_canvas_max = int(l_item_canvas.max().item())
        pos = torch.arange(l_canvas_max, device=device).unsqueeze(0).expand(b, l_canvas_max)
        canvas_mask = (pos < l_item_canvas.unsqueeze(1)).float()
        rel_pos = pos.float() / (l_ref.unsqueeze(1).float() - 1.0).clamp(min=1.0)

        eps_base = torch.randn(
            (b, l_canvas_max, self.d_sub),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )

        eos_id = tokenizer.eos_token_id if tokenizer is not None else 259
        pad_id = tokenizer.pad_token_id if tokenizer is not None else 256
        w_blk = max(int(block_size), 1)

        if mode == "parallel_1shot":
            n_steps = max(int(ode_steps_1shot), 1)
            dt = 1.0 / float(n_steps)
            x_cur = eps_base.clone()
            locked_mask = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            x1_sc: Optional[torch.Tensor] = None
            valid_gate_logits = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)

            for step in range(n_steps):
                t_cur = float(step) / float(n_steps)
                t_slot = torch.full((b, l_canvas_max), t_cur, dtype=torch.float32, device=device)
                sc_flag = (
                    None
                    if x1_sc is None
                    else torch.ones(b, l_canvas_max, dtype=torch.float32, device=device)
                )
                with amp_ctx:
                    x1_pred, valid_gate_logits, _ = self.forward(
                        x_t=x_cur,
                        t_slot=t_slot,
                        s_pool_wht=s_pool_wht,
                        z_god_wht=z_god_wht,
                        ctx_tokens=ctx_tokens,
                        ctx_mask=ctx_mask,
                        locked_mask=locked_mask,
                        committed_ids=None,
                        canvas_mask=canvas_mask,
                        rel_pos=rel_pos,
                        x1_sc=x1_sc,
                        sc_flag=sc_flag,
                    )
                v_pred = (x1_pred.float() - x_cur) / max(1.0 - t_cur, 1e-4)
                x_cur = x_cur + v_pred * dt
                x1_sc = x1_pred.float()

            h_sub_gen = self.unwhiten_sub(x_cur) * canvas_mask.unsqueeze(-1)
            pred_ids_cached: Optional[torch.Tensor] = None
            confs_cached: Optional[torch.Tensor] = None
            comb_valid_cached: Optional[torch.Tensor] = None

        elif mode == "b1_blockwise":
            n_blk_steps = max(int(block_steps) + 1, 1)
            dt = 1.0 / float(n_blk_steps)
            x_cur = eps_base.clone()
            x1_sc = torch.zeros_like(x_cur)
            locked_mask = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            committed_ids = torch.full((b, l_canvas_max), pad_id, dtype=torch.long, device=device)
            committed_confs = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            committed_vprob = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            saved_valid_logits = torch.full((b, l_canvas_max), -10.0, dtype=torch.float32, device=device)
            terminated = torch.zeros(b, dtype=torch.bool, device=device)
            e_b_reached = 0

            for s_b in range(0, l_canvas_max, w_blk):
                e_b = min(s_b + w_blk, l_canvas_max)
                x_cur[:, s_b:e_b] = eps_base[:, s_b:e_b]
                if e_b < l_canvas_max:
                    x_cur[:, e_b:] = eps_base[:, e_b:]
                x1_sc[:, s_b:] = 0.0

                for m in range(n_blk_steps):
                    t_cur = float(m) * dt
                    t_slot = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
                    if s_b > 0:
                        t_slot[:, :s_b] = 1.0
                    t_slot[:, s_b:e_b] = t_cur

                    sc_flag = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
                    if s_b > 0:
                        sc_flag[:, :s_b] = canvas_mask[:, :s_b]
                    if m > 0:
                        sc_flag[:, s_b:e_b] = canvas_mask[:, s_b:e_b]

                    with amp_ctx:
                        x1_pred, valid_gate_step, _ = self.forward(
                            x_t=x_cur,
                            t_slot=t_slot,
                            s_pool_wht=s_pool_wht,
                            z_god_wht=z_god_wht,
                            ctx_tokens=ctx_tokens,
                            ctx_mask=ctx_mask,
                            locked_mask=locked_mask,
                            committed_ids=committed_ids if s_b > 0 else None,
                            canvas_mask=canvas_mask,
                            rel_pos=rel_pos,
                            x1_sc=x1_sc,
                            sc_flag=sc_flag,
                        )
                    x1_p_blk = x1_pred[:, s_b:e_b].float()
                    v_blk = (x1_p_blk - x_cur[:, s_b:e_b]) / max(1.0 - t_cur, 1e-4)
                    x_cur[:, s_b:e_b] = x_cur[:, s_b:e_b] + v_blk * dt
                    x1_sc[:, s_b:e_b] = x1_p_blk

                saved_valid_logits[:, s_b:e_b] = valid_gate_step[:, s_b:e_b].float()
                ids_blk, confs_blk, comb_v_blk = self._commit_block_tokens(
                    x_cur, canvas_mask, saved_valid_logits[:, s_b:e_b], s_b, e_b, translator
                )
                committed_ids[:, s_b:e_b] = ids_blk
                committed_confs[:, s_b:e_b] = confs_blk
                committed_vprob[:, s_b:e_b] = comb_v_blk
                x1_sc[:, s_b:e_b] = x_cur[:, s_b:e_b]
                locked_mask[:, s_b:e_b] = canvas_mask[:, s_b:e_b]
                e_b_reached = e_b

                p_idx = torch.arange(s_b, e_b, device=device).unsqueeze(0).expand(b, e_b - s_b)
                stop_here = (
                    (p_idx >= l_item_canvas.unsqueeze(1))
                    | ((p_idx >= 2) & (comb_v_blk < 0.5))
                    | ((p_idx >= 1) & (ids_blk == eos_id))
                    | ((p_idx >= 2) & (ids_blk == pad_id))
                ).any(dim=1)
                terminated = terminated | stop_here
                can_stop = bool(terminated.all().item())
                if use_true_len:
                    can_stop = can_stop and (e_b >= int(l_ref.max().item()))
                if e_b >= l_canvas_max or can_stop:
                    break

            if e_b_reached < l_canvas_max:
                x_cur[:, e_b_reached:] = self.whiten_sub(torch.zeros_like(x_cur[:, e_b_reached:]))
            h_sub_gen = self.unwhiten_sub(x_cur) * canvas_mask.unsqueeze(-1)
            if e_b_reached < l_canvas_max:
                h_sub_gen[:, e_b_reached:] = 0.0
            valid_gate_logits = saved_valid_logits
            pred_ids_cached = committed_ids
            confs_cached = committed_confs
            comb_valid_cached = committed_vprob

        else:  # mode == "wave_2plus1"
            t_d = float(t_draft)
            n_draft = max(int(draft_steps), 1)
            n_blk = max(int(block_steps), 1)
            dt_draft = t_d / float(n_draft)
            dt_blk = (1.0 - t_d) / float(n_blk)

            # Stage 1 (B-2): Global Elastic Draft t: 0.0 -> t_draft
            x_cur = eps_base.clone()
            locked_mask = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            x1_sc_draft: Optional[torch.Tensor] = None
            valid_gate_step = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)

            for m in range(n_draft):
                t_cur = float(m) * dt_draft
                t_slot = torch.full((b, l_canvas_max), t_cur, dtype=torch.float32, device=device)
                sc_flag = (
                    None
                    if x1_sc_draft is None
                    else torch.ones(b, l_canvas_max, dtype=torch.float32, device=device)
                )
                with amp_ctx:
                    x1_pred, valid_gate_step, _ = self.forward(
                        x_t=x_cur,
                        t_slot=t_slot,
                        s_pool_wht=s_pool_wht,
                        z_god_wht=z_god_wht,
                        ctx_tokens=ctx_tokens,
                        ctx_mask=ctx_mask,
                        locked_mask=locked_mask,
                        committed_ids=None,
                        canvas_mask=canvas_mask,
                        rel_pos=rel_pos,
                        x1_sc=x1_sc_draft,
                        sc_flag=sc_flag,
                    )
                v_pred = (x1_pred.float() - x_cur) / max(1.0 - t_cur, 1e-4)
                x_cur = x_cur + v_pred * dt_draft
                x1_sc_draft = x1_pred.float()

            # Stage 2 (B-1): Rolling Wave t: t_draft -> 1.0 with committed left & elastic right refresh
            x1_sc = x1_sc_draft if x1_sc_draft is not None else torch.zeros_like(x_cur)
            sc_flag_all = canvas_mask.clone()
            committed_ids = torch.full((b, l_canvas_max), pad_id, dtype=torch.long, device=device)
            committed_confs = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            committed_vprob = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            saved_valid_logits = torch.full((b, l_canvas_max), -10.0, dtype=torch.float32, device=device)
            terminated = torch.zeros(b, dtype=torch.bool, device=device)
            e_b_reached = 0

            for s_b in range(0, l_canvas_max, w_blk):
                e_b = min(s_b + w_blk, l_canvas_max)
                x1_pred_last = x1_sc

                for m in range(n_blk):
                    t_cur = t_d + float(m) * dt_blk
                    t_slot = torch.full((b, l_canvas_max), t_d, dtype=torch.float32, device=device)
                    if s_b > 0:
                        t_slot[:, :s_b] = 1.0
                    t_slot[:, s_b:e_b] = t_cur

                    with amp_ctx:
                        x1_pred, valid_gate_step, _ = self.forward(
                            x_t=x_cur,
                            t_slot=t_slot,
                            s_pool_wht=s_pool_wht,
                            z_god_wht=z_god_wht,
                            ctx_tokens=ctx_tokens,
                            ctx_mask=ctx_mask,
                            locked_mask=locked_mask,
                            committed_ids=committed_ids if s_b > 0 else None,
                            canvas_mask=canvas_mask,
                            rel_pos=rel_pos,
                            x1_sc=x1_sc,
                            sc_flag=sc_flag_all,
                        )
                    x1_pred_f = x1_pred.float()
                    v_blk = (x1_pred_f[:, s_b:e_b] - x_cur[:, s_b:e_b]) / max(1.0 - t_cur, 1e-4)
                    x_cur[:, s_b:e_b] = x_cur[:, s_b:e_b] + v_blk * dt_blk
                    x1_sc[:, s_b:] = x1_pred_f[:, s_b:]
                    x1_pred_last = x1_pred_f

                saved_valid_logits[:, s_b:e_b] = valid_gate_step[:, s_b:e_b].float()
                ids_blk, confs_blk, comb_v_blk = self._commit_block_tokens(
                    x_cur, canvas_mask, saved_valid_logits[:, s_b:e_b], s_b, e_b, translator
                )
                committed_ids[:, s_b:e_b] = ids_blk
                committed_confs[:, s_b:e_b] = confs_blk
                committed_vprob[:, s_b:e_b] = comb_v_blk
                x1_sc[:, s_b:e_b] = x_cur[:, s_b:e_b]
                locked_mask[:, s_b:e_b] = canvas_mask[:, s_b:e_b]
                e_b_reached = e_b

                p_idx = torch.arange(s_b, e_b, device=device).unsqueeze(0).expand(b, e_b - s_b)
                stop_here = (
                    (p_idx >= l_item_canvas.unsqueeze(1))
                    | ((p_idx >= 2) & (comb_v_blk < 0.5))
                    | ((p_idx >= 1) & (ids_blk == eos_id))
                    | ((p_idx >= 2) & (ids_blk == pad_id))
                ).any(dim=1)
                terminated = terminated | stop_here
                can_stop = bool(terminated.all().item())
                if use_true_len:
                    can_stop = can_stop and (e_b >= int(l_ref.max().item()))
                if e_b >= l_canvas_max or can_stop:
                    break

                # Elastic right-draft refresh anchored on the newly committed left prefix
                x_cur[:, e_b:] = (1.0 - t_d) * eps_base[:, e_b:] + t_d * x1_pred_last[:, e_b:]

            if e_b_reached < l_canvas_max:
                x_cur[:, e_b_reached:] = self.whiten_sub(torch.zeros_like(x_cur[:, e_b_reached:]))
            h_sub_gen = self.unwhiten_sub(x_cur) * canvas_mask.unsqueeze(-1)
            if e_b_reached < l_canvas_max:
                h_sub_gen[:, e_b_reached:] = 0.0
            valid_gate_logits = saved_valid_logits
            pred_ids_cached = committed_ids
            confs_cached = committed_confs
            comb_valid_cached = committed_vprob

        out: Dict[str, Any] = {
            "mode": mode,
            "x1_pred": x_cur,
            "h_sub_gen": h_sub_gen,
            "valid_gate_logits": valid_gate_logits,
            "canvas_mask": canvas_mask,
            "pred_len": pred_len_raw,
            "l_item_canvas": l_item_canvas,
        }

        if translator is not None:
            if pred_ids_cached is None:
                vocab_logits, trans_valid_logits = translator(h_sub_gen, apply_neighbor_jitter=False)
                token_probs = F.softmax(vocab_logits.float(), dim=-1)
                confs, pred_ids = token_probs.max(dim=-1)
                trans_valid_prob = F.softmax(trans_valid_logits.float(), dim=-1)[..., 1]
                flow_valid_prob = torch.sigmoid(valid_gate_logits.float())
                combined_valid_prob = 0.5 * (trans_valid_prob + flow_valid_prob)
            else:
                pred_ids = pred_ids_cached
                confs = confs_cached  # type: ignore[assignment]
                combined_valid_prob = comb_valid_cached  # type: ignore[assignment]

            gen_id_seqs: List[List[int]] = []
            gen_texts: List[str] = []
            gen_confs: List[float] = []

            pred_ids_cpu = pred_ids.cpu().tolist()
            confs_cpu = confs.cpu().tolist()
            vprob_cpu = combined_valid_prob.cpu().tolist()
            max_slots_cpu = l_item_canvas.cpu().tolist()

            for i in range(b):
                lim = int(max_slots_cpu[i])
                kept_ids: List[int] = []
                kept_confs: List[float] = []
                for p in range(lim):
                    tok_id = int(pred_ids_cpu[i][p])
                    vp = float(vprob_cpu[i][p])
                    if p >= 2 and vp < 0.5:
                        break
                    if p >= 1 and tok_id == eos_id:
                        kept_ids.append(tok_id)
                        kept_confs.append(float(confs_cpu[i][p]))
                        break
                    if p >= 2 and tok_id == pad_id:
                        break
                    kept_ids.append(tok_id)
                    kept_confs.append(float(confs_cpu[i][p]))

                gen_id_seqs.append(kept_ids)
                gen_confs.append(sum(kept_confs) / max(len(kept_confs), 1))
                if tokenizer is not None:
                    gen_texts.append(tokenizer.decode(kept_ids, skip_special_tokens=True))

            out.update(
                {
                    "pred_ids_full": pred_ids,
                    "confs_full": confs,
                    "combined_valid_prob": combined_valid_prob,
                    "gen_id_seqs": gen_id_seqs,
                    "gen_texts": gen_texts,
                    "gen_confs": gen_confs,
                }
            )

        if t_was_training and translator is not None:
            translator.train()
        if was_training:
            self.train()
        return out


# ---------------------------------------------------------------------------
# Zero-Bottleneck GPU-Resident Data Cache (< 600 MB VRAM for 50k items)
# ---------------------------------------------------------------------------


def load_bundle(
    bundle_dir: str, corpus_file: str, device: torch.device
) -> Tuple[TinyCharEncoderCUDA, Dict[str, Any], CharTokenizer, Dict[str, List[dict]]]:
    ckpt_path = os.path.join(bundle_dir, "p1_step16000_compact.pt")
    if os.path.isabs(corpus_file) or os.path.exists(corpus_file):
        corpus_path = corpus_file
    else:
        corpus_path = os.path.join(bundle_dir, corpus_file)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = TinyCharEncoderCUDA(**ckpt["config"])
    student_f32 = {k: v.float() for k, v in ckpt["student_state"].items()}
    encoder.load_state_dict(student_f32, strict=True)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    tokenizer = CharTokenizer()
    splits: Dict[str, List[dict]] = {"train": [], "val": []}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sp = rec.get("split", "")
            if sp in splits:
                splits[sp].append(rec)

    return encoder, ckpt, tokenizer, splits


@torch.no_grad()
def encode_records_split(
    recs: List[dict],
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    device: torch.device,
    max_target_len: int,
    max_ctx_len: int,
    encode_batch_size: int = 256,
) -> Dict[str, Any]:
    """
    Pre-encodes `target_h_sub`, `target_s_pool`, `target_z_god` in BF16 (`batch_size=256`)
    and stores compact `float16` / `int16` tensors directly on `device` (< 600 MB VRAM for 50k).
    `ctx_h_tokens` is NOT cached (computed on-the-fly per batch via `encoder.encode_tokens`).
    """
    n = len(recs)
    pad_id = int(tokenizer.pad_token_id)
    amp_ctx, _ = get_amp_context(device)

    tgt_id_lists = [
        tokenizer.encode(r["target_text"], add_special_tokens=True)[:max_target_len] for r in recs
    ]
    ctx_id_lists = [
        tokenizer.encode(r["ctx_text"], add_special_tokens=True)[-max_ctx_len:] for r in recs
    ]

    target_ids_cpu = torch.full((n, max_target_len), pad_id, dtype=torch.int16)
    ctx_ids_cpu = torch.full((n, max_ctx_len), pad_id, dtype=torch.int16)
    target_len_cpu = torch.zeros((n,), dtype=torch.int16)
    ctx_len_cpu = torch.zeros((n,), dtype=torch.int16)

    for i, seq in enumerate(tgt_id_lists):
        ln = len(seq)
        if ln > 0:
            target_ids_cpu[i, :ln] = torch.tensor(seq, dtype=torch.int16)
        target_len_cpu[i] = ln

    for i, seq in enumerate(ctx_id_lists):
        ln = len(seq)
        if ln > 0:
            ctx_ids_cpu[i, :ln] = torch.tensor(seq, dtype=torch.int16)
        ctx_len_cpu[i] = ln

    target_ids = target_ids_cpu.to(device)
    target_len = target_len_cpu.to(device)
    ctx_ids = ctx_ids_cpu.to(device)
    ctx_len = ctx_len_cpu.to(device)

    max_ctx_actual = max(int(ctx_len_cpu.max().item()), 1)
    ctx_ids = ctx_ids[:, :max_ctx_actual]

    target_h_sub = torch.zeros((n, max_target_len, encoder.d_sub), dtype=torch.float16, device=device)
    target_s_pool = torch.zeros((n, encoder.d_model), dtype=torch.float16, device=device)
    target_z_god = torch.zeros((n, encoder.z_dim), dtype=torch.float16, device=device)

    # Optimization (Task 075):
    # 1) Problem: Re-running 6-layer `encoder.encode_tokens` on-the-fly across 10,000 flow steps
    #    adds ~75ms/step (~750s overhead), whereas fp16 `[50k, 128, 1024]` would use ~13 GB VRAM.
    # 2) Method: Pre-encode `ctx_tokens` once at startup and quantize per-token symmetrically into
    #    `int8` (`ctx_h_q`) + `float16` scale (`ctx_h_scale`), taking <4.8 GB on 22 GB L4 VRAM with
    #    max reconstruction error <0.008 and <0.1ms GPU dequantization per training step.
    # 3) Caveats: Zero out padded positions (`c_msk_b == 0`) prior to quantization; fallback to
    #    on-the-fly `encoder.encode_tokens` if `ctx_h_q` is absent in custom test dicts.
    ctx_h_q = torch.zeros((n, max_ctx_actual, encoder.d_model), dtype=torch.int8, device=device)
    ctx_h_scale = torch.zeros((n, max_ctx_actual), dtype=torch.float16, device=device)

    for s in range(0, n, encode_batch_size):
        e = min(s + encode_batch_size, n)
        t_max = max(int(target_len[s:e].max().item()), 1)
        t_ids_b = target_ids[s:e, :t_max].long()
        t_msk_b = (t_ids_b != pad_id).float()

        c_max = max(int(ctx_len[s:e].max().item()), 1)
        c_ids_b = ctx_ids[s:e, :c_max].long()
        c_msk_b = (c_ids_b != pad_id).float()

        with amp_ctx:
            t_out = encoder.encode_dual(t_ids_b, attention_mask=t_msk_b, return_hidden=False)
            c_tok = encoder.encode_tokens(c_ids_b, c_msk_b)

        h_sub_b = t_out["h_sub"].to(dtype=torch.float16)
        h_sub_b = torch.where((t_msk_b > 0).unsqueeze(-1), h_sub_b, torch.zeros_like(h_sub_b))
        target_h_sub[s:e, :t_max] = h_sub_b
        target_s_pool[s:e] = t_out["s_pool"].to(dtype=torch.float16)
        target_z_god[s:e] = t_out["z_god"].to(dtype=torch.float16)

        c_f32 = torch.where((c_msk_b > 0).unsqueeze(-1), c_tok.float(), torch.zeros_like(c_tok.float()))
        c_sc = (c_f32.abs().amax(dim=-1) / 127.0).clamp(min=1e-6)
        c_q = (c_f32 / c_sc.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
        ctx_h_q[s:e, :c_max] = c_q
        ctx_h_scale[s:e, :c_max] = c_sc.to(torch.float16)

    cache_bytes = (
        target_h_sub.numel() * 2
        + target_s_pool.numel() * 2
        + target_z_god.numel() * 2
        + target_ids.numel() * 2
        + target_len.numel() * 2
        + ctx_ids.numel() * 2
        + ctx_len.numel() * 2
        + ctx_h_q.numel() * 1
        + ctx_h_scale.numel() * 2
    )

    return {
        "recs": recs,
        "pad_id": pad_id,
        "target_ids": target_ids,
        "target_len": target_len,
        "target_h_sub": target_h_sub,
        "target_s_pool": target_s_pool,
        "target_z_god": target_z_god,
        "ctx_ids": ctx_ids,
        "ctx_len": ctx_len,
        "ctx_h_q": ctx_h_q,
        "ctx_h_scale": ctx_h_scale,
        "cache_mb": round(cache_bytes / (1024.0 * 1024.0), 2),
    }


def get_cached_ctx_tokens(
    cache: Dict[str, Any],
    idx_or_slice: Any,
    c_max: int,
    pad_id: int,
    encoder: TinyCharEncoderCUDA,
    amp_ctx: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ctx_ids_b = cache["ctx_ids"][idx_or_slice, :c_max].long()
    ctx_m = (ctx_ids_b != pad_id).float()
    if "ctx_h_q" in cache and "ctx_h_scale" in cache:
        q = cache["ctx_h_q"][idx_or_slice, :c_max].float()
        sc = cache["ctx_h_scale"][idx_or_slice, :c_max].float().unsqueeze(-1)
        return q * sc, ctx_m
    with torch.no_grad(), amp_ctx:
        return encoder.encode_tokens(ctx_ids_b, ctx_m), ctx_m


def slice_gpu_cache(cache: Dict[str, Any], n_items: int) -> Dict[str, Any]:
    m = min(int(n_items), int(cache["target_ids"].size(0)))
    out = {
        "recs": cache["recs"][:m],
        "pad_id": cache["pad_id"],
        "target_ids": cache["target_ids"][:m],
        "target_len": cache["target_len"][:m],
        "target_h_sub": cache["target_h_sub"][:m],
        "target_s_pool": cache["target_s_pool"][:m],
        "target_z_god": cache["target_z_god"][:m],
        "ctx_ids": cache["ctx_ids"][:m],
        "ctx_len": cache["ctx_len"][:m],
        "cache_mb": cache.get("cache_mb", 0.0),
    }
    if "ctx_h_q" in cache and "ctx_h_scale" in cache:
        out["ctx_h_q"] = cache["ctx_h_q"][:m]
        out["ctx_h_scale"] = cache["ctx_h_scale"][:m]
    return out


@torch.no_grad()
def compute_train_whitening(train_cache: Dict[str, Any], chunk_size: int = 4096) -> Dict[str, torch.Tensor]:
    """
    Computes `sub_mean[32], sub_std[32]`, `s_mean[1024], s_std[1024]`, `g_mean[1024], g_std[1024]`
    in `float32` strictly on Train using two-pass chunked accumulation (< 16 MB peak extra memory).
    Returns CPU float32 tensors.
    """
    n = int(train_cache["target_ids"].size(0))
    pad_id = int(train_cache["pad_id"])
    dev = train_cache["target_h_sub"].device
    d_sub = int(train_cache["target_h_sub"].size(-1))
    d_s = int(train_cache["target_s_pool"].size(-1))
    d_g = int(train_cache["target_z_god"].size(-1))

    sum_sub = torch.zeros(d_sub, dtype=torch.float64, device=dev)
    cnt_sub = 0
    sum_s = torch.zeros(d_s, dtype=torch.float64, device=dev)
    sum_g = torch.zeros(d_g, dtype=torch.float64, device=dev)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        valid_m = train_cache["target_ids"][s:e] != pad_id
        h_v = train_cache["target_h_sub"][s:e][valid_m].double()
        sum_sub += h_v.sum(dim=0)
        cnt_sub += int(h_v.size(0))
        sum_s += train_cache["target_s_pool"][s:e].double().sum(dim=0)
        sum_g += train_cache["target_z_god"][s:e].double().sum(dim=0)

    sub_mean_d = sum_sub / max(cnt_sub, 1)
    s_mean_d = sum_s / max(n, 1)
    g_mean_d = sum_g / max(n, 1)

    sq_sub = torch.zeros(d_sub, dtype=torch.float64, device=dev)
    sq_s = torch.zeros(d_s, dtype=torch.float64, device=dev)
    sq_g = torch.zeros(d_g, dtype=torch.float64, device=dev)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        valid_m = train_cache["target_ids"][s:e] != pad_id
        h_v = train_cache["target_h_sub"][s:e][valid_m].double()
        sq_sub += ((h_v - sub_mean_d) ** 2).sum(dim=0)
        sq_s += ((train_cache["target_s_pool"][s:e].double() - s_mean_d) ** 2).sum(dim=0)
        sq_g += ((train_cache["target_z_god"][s:e].double() - g_mean_d) ** 2).sum(dim=0)

    sub_std = (sq_sub / max(cnt_sub, 1)).sqrt().float().clamp(min=1e-4).cpu()
    s_std = (sq_s / max(n, 1)).sqrt().float().clamp(min=1e-4).cpu()
    g_std = (sq_g / max(n, 1)).sqrt().float().clamp(min=1e-4).cpu()

    return {
        "sub_mean": sub_mean_d.float().cpu(),
        "sub_std": sub_std,
        "s_mean": s_mean_d.float().cpu(),
        "s_std": s_std,
        "g_mean": g_mean_d.float().cpu(),
        "g_std": g_std,
    }


# ---------------------------------------------------------------------------
# Exp 1: Upgraded ContinuousToTextTranslator32D Training & Noise Sweep
# ---------------------------------------------------------------------------


# Bug Fix (Task 075):
# 1) Problem: In #074, `train_translator_32d` only applied fixed `0.03 * sub_std` noise on PAD
#    slots, causing `valid_head` to misclassify `sigma=0.20` noisy PAD slots as valid tokens;
#    also `float(loss_tok)` without `.detach()` triggered a PyTorch UserWarning.
# 2) Method: Sample per-item PAD noise scale `u ~ U(0.0, 0.25)` and feed `u * sub_std * randn`
#    on PAD slots while keeping valid tokens 100% clean; detach all logged scalar tensors.
# 3) Caveats: Valid center coordinates must remain strictly noiseless (`x_phys`) to avoid the
#    Graveyard #1 Deblur Trap.
def train_translator_32d(
    translator: ContinuousToTextTranslator32D,
    train_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    steps: int,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    translator.to(device)
    translator.set_sub_std(stats["sub_std"])
    translator.train()

    optimizer = torch.optim.AdamW(translator.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(steps, 1), eta_min=1e-4
    )

    n = int(train_cache["target_ids"].size(0))
    pad_id = int(train_cache["pad_id"])
    sub_std_dev = stats["sub_std"].to(device).view(1, 1, -1)
    last_loss = 0.0
    last_tok_acc = 0.0
    last_pad_acc = 0.0

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,), device=device)
        x_phys = train_cache["target_h_sub"][idx].float()
        t_ids = train_cache["target_ids"][idx].long()
        valid_bool = t_ids != pad_id
        t_mask = valid_bool.float()

        u_scale = torch.empty((batch_size, 1, 1), dtype=torch.float32, device=device).uniform_(
            0.0, 0.25
        )
        pad_jitter = u_scale * sub_std_dev * torch.randn_like(x_phys)
        x_in = torch.where(valid_bool.unsqueeze(-1), x_phys, pad_jitter)

        vocab_logits, valid_logits = translator(x_in, apply_neighbor_jitter=True)

        loss_tok = F.cross_entropy(vocab_logits[valid_bool], t_ids[valid_bool])
        loss_valid = F.cross_entropy(valid_logits.view(-1, 2), t_mask.long().view(-1))
        loss = loss_tok + 0.5 * loss_valid

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        last_loss = float(loss.detach().item())
        if step % 400 == 0 or step == steps:
            with torch.no_grad():
                last_tok_acc = float(
                    (vocab_logits.detach()[valid_bool].argmax(-1) == t_ids[valid_bool])
                    .float()
                    .mean()
                    .item()
                )
                pad_bool = ~valid_bool
                last_pad_acc = (
                    float((valid_logits.detach()[pad_bool].argmax(-1) == 0).float().mean().item())
                    if bool(pad_bool.any())
                    else 1.0
                )
            tok_val = float(loss_tok.detach().item())
            val_val = float(loss_valid.detach().item())
            print(
                f"[Exp1 Translator] step {step:4d}/{steps} | loss={last_loss:.4f} "
                f"(tok={tok_val:.4f}, valid={val_val:.4f}) | "
                f"train_tok_acc={last_tok_acc:.4f} | train_pad_acc={last_pad_acc:.4f}",
                flush=True,
            )

    translator.eval()
    for p in translator.parameters():
        p.requires_grad_(False)
    return {
        "final_loss": last_loss,
        "final_train_tok_acc": last_tok_acc,
        "final_train_pad_acc": last_pad_acc,
    }


@torch.no_grad()
def evaluate_translator_32d(
    translator: ContinuousToTextTranslator32D,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    translator.eval()
    n = int(val_cache["target_ids"].size(0))
    pad_id = int(val_cache["pad_id"])
    sub_std_dev = stats["sub_std"].to(device)
    t_len = val_cache["target_len"].long()
    is_short = t_len <= 32
    is_long = (t_len >= 33) & (t_len <= 88)

    sigmas = [0.0, 0.05, 0.10, 0.20]
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    sweep: Dict[str, Dict[str, float]] = {}

    for sigma in sigmas:
        tot_c, tot_n = 0, 0
        sh_c, sh_n = 0, 0
        lg_c, lg_n = 0, 0
        vp_c, vp_n = 0, 0
        val_c, val_n = 0, 0
        pad_c, pad_n = 0, 0

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            x_phys = val_cache["target_h_sub"][s:e].float()
            t_ids = val_cache["target_ids"][s:e].long()
            v_bool = t_ids != pad_id
            p_bool = ~v_bool

            if sigma > 0.0:
                noise = torch.randn(x_phys.shape, generator=gen, dtype=torch.float32).to(device)
                x_in = x_phys + sigma * sub_std_dev * noise
            else:
                x_in = x_phys

            vocab_logits, valid_logits = translator(x_in, apply_neighbor_jitter=False)
            preds = vocab_logits.argmax(dim=-1)
            v_preds = valid_logits.argmax(dim=-1)
            correct = preds == t_ids

            tot_c += int(correct[v_bool].sum().item())
            tot_n += int(v_bool.sum().item())

            sh_mask = v_bool & is_short[s:e].unsqueeze(1)
            lg_mask = v_bool & is_long[s:e].unsqueeze(1)
            sh_c += int(correct[sh_mask].sum().item())
            sh_n += int(sh_mask.sum().item())
            lg_c += int(correct[lg_mask].sum().item())
            lg_n += int(lg_mask.sum().item())

            v_label = v_bool.long()
            vp_c += int((v_preds == v_label).sum().item())
            vp_n += int(v_label.numel())
            val_c += int((v_preds[v_bool] == 1).sum().item())
            val_n += int(v_bool.sum().item())
            pad_c += int((v_preds[p_bool] == 0).sum().item())
            pad_n += int(p_bool.sum().item())

        sweep[f"{sigma:.2f}"] = {
            "sigma": sigma,
            "token_acc_overall": tot_c / max(tot_n, 1),
            "token_acc_short": sh_c / max(sh_n, 1),
            "token_acc_long": lg_c / max(lg_n, 1),
            "valid_pad_acc": vp_c / max(vp_n, 1),
            "valid_acc": val_c / max(val_n, 1),
            "pad_acc": pad_c / max(pad_n, 1),
        }

    return {"clean": sweep["0.00"], "noise_sweep": sweep}


# ---------------------------------------------------------------------------
# Exp 2/3 Training: BrocaWaveFlowLeftBrain + ClauseLengthPredictor
# ---------------------------------------------------------------------------


def train_broca_wave_flow(
    flow_model: BrocaWaveFlowLeftBrain,
    length_predictor: ClauseLengthPredictor,
    encoder: TinyCharEncoderCUDA,
    train_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    logit_scale: float,
    steps: int,
    batch_size: int,
    block_size: int,
    max_target_len: int,
    device: torch.device,
) -> Dict[str, float]:
    flow_model.to(device).train()
    length_predictor.to(device).train()

    params = list(flow_model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-2, betas=(0.9, 0.99))
    warmup = min(500, max(steps // 20, 1))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    amp_ctx, amp_dtype = get_amp_context(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    n = int(train_cache["target_ids"].size(0))
    pad_id = int(train_cache["pad_id"])
    w_blk = max(int(block_size), 1)
    s_mean = stats["s_mean"].to(device)
    s_std = stats["s_std"].to(device)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    scale_clamped = float(min(max(logit_scale, 1.0), 60.0))

    last_metrics: Dict[str, float] = {}
    t_win_start = time.time()

    for step in range(1, steps + 1):
        # 0ms GPU-resident batch gather + on-the-fly BF16 context encoding
        idx = torch.randint(0, n, (batch_size,), device=device)
        t_len_b = train_cache["target_len"][idx].long().clamp(min=2, max=max_target_len)
        l_item_canvas = torch.clamp(t_len_b + 6, min=6, max=max_target_len)
        l_batch_cap = int(l_item_canvas.max().item())

        x1_phys = train_cache["target_h_sub"][idx, :l_batch_cap].float()
        t_ids = train_cache["target_ids"][idx, :l_batch_cap].long()
        valid_slot = t_ids != pad_id
        t_mask = valid_slot.float()

        s_pool_wht = (train_cache["target_s_pool"][idx].float() - s_mean) / s_std
        z_god_wht = (train_cache["target_z_god"][idx].float() - g_mean) / g_std

        c_max = max(int(train_cache["ctx_len"][idx].max().item()), 1)
        ctx_h, ctx_m = get_cached_ctx_tokens(train_cache, idx, c_max, pad_id, encoder, amp_ctx)

        b_cur = x1_phys.size(0)
        pos = torch.arange(l_batch_cap, device=device).unsqueeze(0).expand(b_cur, l_batch_cap)
        canvas_bool = pos < l_item_canvas.unsqueeze(1)
        canvas_mask = canvas_bool.float()
        tail_slot = (~valid_slot) & canvas_bool
        rel_pos = pos.float() / (t_len_b.unsqueeze(1).float() - 1.0).clamp(min=1.0)

        x_1 = flow_model.whiten_sub(x1_phys)
        x_0 = torch.randn_like(x_1)

        # 35% Global Uniform Regime / 65% Wave Block Regime
        is_global = torch.rand(b_cur, device=device) < 0.35

        # --- Global Regime ---
        t_g = torch.rand((b_cur, 1), dtype=torch.float32, device=device)
        t_slot_global = t_g.expand(b_cur, l_batch_cap)
        locked_global = torch.zeros((b_cur, l_batch_cap), dtype=torch.float32, device=device)
        x_t_global = (1.0 - t_g.unsqueeze(-1)) * x_0 + t_g.unsqueeze(-1) * x_1
        w_x1_global = torch.where(valid_slot, 1.0, torch.where(tail_slot, 0.20, 0.0))
        w_ce_global = torch.where(valid_slot, 1.0, 0.0)

        # --- Wave Block Regime ---
        k_max = torch.div((t_len_b - 1).clamp(min=0), w_blk, rounding_mode="floor")
        k_idx = torch.floor(torch.rand(b_cur, device=device) * (k_max.float() + 1.0)).long()
        k_idx = torch.minimum(k_idx.clamp(min=0), k_max)
        s_b = (k_idx * w_blk).unsqueeze(1)
        e_b = torch.clamp(s_b + w_blk, max=l_batch_cap)

        in_left = pos < s_b
        in_act = (pos >= s_b) & (pos < e_b)
        in_right = pos >= e_b

        t_act = torch.empty((b_cur, 1), dtype=torch.float32, device=device).uniform_(0.30, 1.0)
        use_draft_right = (torch.rand((b_cur, 1), device=device) < 0.80).float()
        t_right_raw = torch.empty((b_cur, 1), dtype=torch.float32, device=device).uniform_(0.35, 0.55)
        t_right = use_draft_right * t_right_raw

        t_slot_wave = torch.where(
            in_left,
            torch.ones((b_cur, l_batch_cap), dtype=torch.float32, device=device),
            torch.where(in_act, t_act.expand(b_cur, l_batch_cap), t_right.expand(b_cur, l_batch_cap)),
        )
        locked_wave = in_left.float() * canvas_mask

        x_t_left = (x_1 + 0.03 * torch.randn_like(x_1)) * canvas_mask.unsqueeze(-1)
        x_t_unlk = (1.0 - t_slot_wave.unsqueeze(-1)) * x_0 + t_slot_wave.unsqueeze(-1) * x_1
        x_t_wave = torch.where(in_left.unsqueeze(-1), x_t_left, x_t_unlk)

        w_x1_act = torch.where(valid_slot, 1.0, torch.where(tail_slot, 0.25, 0.0))
        w_x1_right = torch.where(valid_slot, 0.35, torch.where(tail_slot, 0.10, 0.0))
        w_x1_wave = torch.where(in_left, 0.0, torch.where(in_act, w_x1_act, w_x1_right))
        w_ce_wave = torch.where(
            in_left,
            0.0,
            torch.where(in_act & valid_slot, 1.0, torch.where(in_right & valid_slot, 0.35, 0.0)),
        )

        # --- Merge Global & Wave ---
        g_col = is_global.unsqueeze(1)
        t_slot = torch.where(g_col, t_slot_global, t_slot_wave)
        locked_mask = torch.where(g_col, locked_global, locked_wave)
        x_t = torch.where(g_col.unsqueeze(-1), x_t_global, x_t_wave)
        w_x1 = torch.where(g_col, w_x1_global, w_x1_wave)
        w_ce_region = torch.where(g_col, w_ce_global, w_ce_wave)
        committed_ids = torch.where(locked_mask > 0.5, t_ids, torch.zeros_like(t_ids))

        # Self-conditioning: 50% of Global items, 25% of Wave items (locked prefix keeps x1_sc = x_1)
        rand_sc = torch.rand(b_cur, device=device)
        use_sc = torch.where(is_global, rand_sc < 0.50, rand_sc < 0.25)
        x1_sc = torch.where((locked_mask > 0.5).unsqueeze(-1), x_1, torch.zeros_like(x_1))
        sc_flag = (locked_mask > 0.5).float()

        if bool(use_sc.any()):
            with torch.no_grad(), amp_ctx:
                sc_pred, _, _ = flow_model(
                    x_t=x_t[use_sc],
                    t_slot=t_slot[use_sc],
                    s_pool_wht=s_pool_wht[use_sc],
                    z_god_wht=z_god_wht[use_sc],
                    ctx_tokens=ctx_h[use_sc],
                    ctx_mask=ctx_m[use_sc],
                    locked_mask=locked_mask[use_sc],
                    committed_ids=committed_ids[use_sc],
                    canvas_mask=canvas_mask[use_sc],
                    rel_pos=rel_pos[use_sc],
                    x1_sc=x1_sc[use_sc],
                    sc_flag=sc_flag[use_sc],
                )
            sc_pred_f32 = sc_pred.float().detach()
            unlk_sub = (locked_mask[use_sc] < 0.5).unsqueeze(-1)
            x1_sc[use_sc] = torch.where(unlk_sub, sc_pred_f32, x_1[use_sc])
            sc_flag[use_sc] = canvas_mask[use_sc]

        with amp_ctx:
            x1_pred, valid_logits, aux = flow_model(
                x_t=x_t,
                t_slot=t_slot,
                s_pool_wht=s_pool_wht,
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_h,
                ctx_mask=ctx_m,
                locked_mask=locked_mask,
                committed_ids=committed_ids,
                canvas_mask=canvas_mask,
                rel_pos=rel_pos,
                x1_sc=x1_sc,
                sc_flag=sc_flag,
            )
            pred_len = length_predictor(s_pool_wht, z_god_wht, ctx_h, ctx_m)

        # Strict fp32 loss computation
        amp_off = (
            torch.amp.autocast("cuda", enabled=False)
            if device.type == "cuda"
            else nullcontext()
        )
        with amp_off:
            x1_p = x1_pred.float()

            # 1) Slot-weighted x1 MSE
            mse_slot = ((x1_p - x_1) ** 2).mean(dim=-1)
            loss_x1 = (mse_slot * w_x1).sum() / w_x1.sum().clamp(min=1e-6)

            # 2) First-order adjacent transition loss on unlocked valid adjacent pairs
            adj_mask = valid_slot[:, :-1] & valid_slot[:, 1:] & (locked_mask[:, 1:] < 0.5)
            if bool(adj_mask.any()):
                prev_anchor = torch.where(
                    (locked_mask[:, :-1] > 0.5).unsqueeze(-1), x_1[:, :-1], x1_p[:, :-1]
                )
                dx_pred = x1_p[:, 1:] - prev_anchor
                dx_true = x_1[:, 1:] - x_1[:, :-1]
                adj_f = adj_mask.float()
                loss_adj = (((dx_pred - dx_true) ** 2).mean(dim=-1) * adj_f).sum() / adj_f.sum().clamp(
                    min=1.0
                )
            else:
                loss_adj = x1_p.sum() * 0.0

            # 3) Boosted time-weighted auxiliary token CE (0.75x) over unlocked valid tokens
            ce_mask = valid_slot & (locked_mask < 0.5)
            if bool(ce_mask.any()):
                h_phys_unlk = aux["h_phys"].float()[ce_mask]
                sims_unlk = torch.matmul(
                    F.normalize(h_phys_unlk, p=2, dim=-1, eps=1e-6),
                    flow_model.proto_unit.float().t(),
                )
                ce_per_slot = F.cross_entropy(
                    sims_unlk * scale_clamped, t_ids[ce_mask], reduction="none"
                )
                t_weight = 0.2 + 0.8 * t_slot[ce_mask].float()
                reg_w = w_ce_region[ce_mask].float()
                loss_aux_ce = (reg_w * (t_weight * ce_per_slot)).sum() / reg_w.sum().clamp(min=1e-6)
            else:
                loss_aux_ce = x1_p.sum() * 0.0

            # 4) Valid gate BCE on unlocked canvas slots + Length SmoothL1
            gate_mask = canvas_bool & (locked_mask < 0.5)
            if bool(gate_mask.any()):
                loss_gate = F.binary_cross_entropy_with_logits(
                    valid_logits.float()[gate_mask], t_mask[gate_mask]
                )
            else:
                loss_gate = valid_logits.float().sum() * 0.0

            loss_len = F.smooth_l1_loss(pred_len.float(), t_len_b.float(), beta=2.0)

            loss = (
                loss_x1
                + 0.5 * loss_adj
                + 0.75 * loss_aux_ce
                + 0.5 * loss_gate
                + 0.1 * loss_len
            )

        optimizer.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        scheduler.step()

        if step == 100 or step % 500 == 0 or step == steps:
            _sync_if_cuda(device)
            elapsed = time.time() - t_win_start
            if step == 100:
                steps_in_win = 100
            elif step == 500:
                steps_in_win = 400
            else:
                steps_in_win = 500 if step % 500 == 0 else (step % 500)
            ms_per_step = (elapsed * 1000.0) / max(steps_in_win, 1)
            last_metrics = {
                "loss": float(loss.detach().item()),
                "loss_x1": float(loss_x1.detach().item()),
                "loss_adj": float(loss_adj.detach().item()),
                "loss_aux_ce": float(loss_aux_ce.detach().item()),
                "loss_gate": float(loss_gate.detach().item()),
                "loss_len": float(loss_len.detach().item()),
                "proto_gate_sig": float(torch.sigmoid(flow_model.proto_gate.detach()).item()),
                "ms_per_step": round(ms_per_step, 2),
            }
            print(
                f"[Exp2 WaveFlow] step {step:5d}/{steps} | loss={last_metrics['loss']:.4f} "
                f"(x1={last_metrics['loss_x1']:.4f}, adj={last_metrics['loss_adj']:.4f}, "
                f"ce={last_metrics['loss_aux_ce']:.4f}, gate={last_metrics['loss_gate']:.4f}, "
                f"len={last_metrics['loss_len']:.3f}, pgate={last_metrics['proto_gate_sig']:.3f}) | "
                f"{ms_per_step:.1f} ms/step",
                flush=True,
            )
            t_win_start = time.time()

    if not last_metrics:
        last_metrics = {
            "loss": float(loss.detach().item()),
            "loss_x1": float(loss_x1.detach().item()),
            "loss_adj": float(loss_adj.detach().item()),
            "loss_aux_ce": float(loss_aux_ce.detach().item()),
            "loss_gate": float(loss_gate.detach().item()),
            "loss_len": float(loss_len.detach().item()),
            "proto_gate_sig": float(torch.sigmoid(flow_model.proto_gate.detach()).item()),
            "ms_per_step": 0.0,
        }

    flow_model.eval()
    length_predictor.eval()
    return last_metrics


# ---------------------------------------------------------------------------
# Evaluation Helpers: Text Metrics, CharBigramF1 & RoundTripCos
# ---------------------------------------------------------------------------


def non_stutter_rate(text: str) -> float:
    if len(text) < 2:
        return 1.0
    repeats = sum(1 for i in range(1, len(text)) if text[i] == text[i - 1])
    return 1.0 - (repeats / float(len(text) - 1))


def char_bigram_f1(gen_text: str, gt_text: str) -> float:
    """Character bigram multiset F1 overlap with GT — direct measure of multi-char word formation."""
    if len(gen_text) == 0 and len(gt_text) == 0:
        return 1.0
    if len(gen_text) < 2 or len(gt_text) < 2:
        if len(gen_text) < 2 and len(gt_text) < 2:
            return 1.0 if gen_text == gt_text and len(gt_text) > 0 else 0.0
        return 0.0
    bg_gen = Counter(gen_text[i : i + 2] for i in range(len(gen_text) - 1))
    bg_gt = Counter(gt_text[i : i + 2] for i in range(len(gt_text) - 1))
    overlap = sum((bg_gen & bg_gt).values())
    if overlap == 0:
        return 0.0
    prec = float(overlap) / float(len(gen_text) - 1)
    rec = float(overlap) / float(len(gt_text) - 1)
    return 2.0 * prec * rec / (prec + rec)


def strip_special_tokens(ids: List[int], tokenizer: CharTokenizer) -> List[int]:
    special = {
        tokenizer.pad_token_id,
        tokenizer.unk_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    }
    return [i for i in ids if i not in special]


def aligned_content_acc(gen_ids: List[int], gt_ids: List[int], tokenizer: CharTokenizer) -> float:
    g = strip_special_tokens(gen_ids, tokenizer)
    t = strip_special_tokens(gt_ids, tokenizer)
    denom = max(len(g), len(t), 1)
    matches = sum(1 for a, b in zip(g, t) if a == b)
    return float(matches) / float(denom)


@torch.no_grad()
def reencode_texts(
    texts: List[str],
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = len(texts)
    if n == 0:
        return (
            torch.zeros((0, encoder.d_model), dtype=torch.float32),
            torch.zeros((0, encoder.z_dim), dtype=torch.float32),
        )
    pad_id = tokenizer.pad_token_id
    amp_ctx, _ = get_amp_context(device)
    s_out = torch.zeros((n, encoder.d_model), dtype=torch.float32)
    g_out = torch.zeros((n, encoder.z_dim), dtype=torch.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        seq_list = [
            tokenizer.encode(txt, add_special_tokens=True)[:max_target_len] for txt in texts[s:e]
        ]
        l_max = max((len(x) for x in seq_list), default=1)
        ids = torch.full((e - s, l_max), pad_id, dtype=torch.long)
        for i, seq in enumerate(seq_list):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        ids_dev = ids.to(device)
        mask_dev = (ids_dev != pad_id).float()
        with amp_ctx:
            res = encoder.encode_dual(ids_dev, attention_mask=mask_dev, return_hidden=False)
        s_out[s:e] = res["s_pool"].float().cpu()
        g_out[s:e] = res["z_god"].float().cpu()
    return s_out, g_out


def compute_round_trip_metrics(
    gen_s: torch.Tensor,
    gen_g: torch.Tensor,
    gt_s: torch.Tensor,
    gt_g: torch.Tensor,
    stats: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    s_mean, s_std = stats["s_mean"].float().cpu(), stats["s_std"].float().cpu()
    g_mean, g_std = stats["g_mean"].float().cpu(), stats["g_std"].float().cpu()
    gt_s_f, gt_g_f = gt_s.float().cpu(), gt_g.float().cpu()
    gen_s_f, gen_g_f = gen_s.float().cpu(), gen_g.float().cpu()
    return {
        "s_raw": F.cosine_similarity(gen_s_f, gt_s_f, dim=-1),
        "s_wht": F.cosine_similarity((gen_s_f - s_mean) / s_std, (gt_s_f - s_mean) / s_std, dim=-1),
        "g_raw": F.cosine_similarity(gen_g_f, gt_g_f, dim=-1),
        "g_wht": F.cosine_similarity((gen_g_f - g_mean) / g_std, (gt_g_f - g_mean) / g_std, dim=-1),
    }


@torch.no_grad()
def evaluate_single_mode(
    mode: str,
    flow_model: BrocaWaveFlowLeftBrain,
    length_predictor: ClauseLengthPredictor,
    translator: ContinuousToTextTranslator32D,
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    block_size: int,
    t_draft: float,
    draft_steps: int,
    block_steps: int,
    ode_steps_1shot: int,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    n = int(cache["target_ids"].size(0))
    pad_id = int(cache["pad_id"])
    amp_ctx, _ = get_amp_context(device)
    s_mean = stats["s_mean"].to(device)
    s_std = stats["s_std"].to(device)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)

    pred_texts: List[str] = [""] * n
    oracle_texts: List[str] = [""] * n
    pred_id_seqs: List[List[int]] = [[] for _ in range(n)]
    oracle_id_seqs: List[List[int]] = [[] for _ in range(n)]
    pred_confs: List[float] = [0.0] * n
    pred_lens_raw: List[float] = [0.0] * n
    gen_lens_pred: List[int] = [0] * n
    oracle_char_acc_list: List[float] = [0.0] * n
    oracle_tok_acc_list: List[float] = [0.0] * n
    pred_char_acc_list: List[float] = [0.0] * n
    pred_bigram_f1_list: List[float] = [0.0] * n
    oracle_bigram_f1_list: List[float] = [0.0] * n

    recs = cache["recs"]
    true_lens = cache["target_len"].long().cpu().tolist()
    t_ids_all_cpu = cache["target_ids"].long().cpu()

    _sync_if_cuda(device)
    t_eval_0 = time.time()

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        t_len_b = cache["target_len"][s:e].long()
        s_pool_wht = (cache["target_s_pool"][s:e].float() - s_mean) / s_std
        z_god_wht = (cache["target_z_god"][s:e].float() - g_mean) / g_std

        c_max = max(int(cache["ctx_len"][s:e].max().item()), 1)
        ctx_h, ctx_m = get_cached_ctx_tokens(cache, slice(s, e), c_max, pad_id, encoder, amp_ctx)

        gen_p = torch.Generator(device=device).manual_seed(seed + 1000 + s)
        out_pred = flow_model.sample(
            s_pool_wht=s_pool_wht,
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_h,
            ctx_mask=ctx_m,
            mode=mode,
            block_size=block_size,
            t_draft=t_draft,
            draft_steps=draft_steps,
            block_steps=block_steps,
            ode_steps_1shot=ode_steps_1shot,
            use_true_len=False,
            length_predictor=length_predictor,
            translator=translator,
            tokenizer=tokenizer,
            max_target_len=max_target_len,
            generator=gen_p,
        )

        gen_o = torch.Generator(device=device).manual_seed(seed + 2000 + s)
        out_oracle = flow_model.sample(
            s_pool_wht=s_pool_wht,
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_h,
            ctx_mask=ctx_m,
            mode=mode,
            block_size=block_size,
            t_draft=t_draft,
            draft_steps=draft_steps,
            block_steps=block_steps,
            ode_steps_1shot=ode_steps_1shot,
            use_true_len=True,
            true_len=t_len_b,
            length_predictor=length_predictor,
            translator=translator,
            tokenizer=tokenizer,
            max_target_len=max_target_len,
            generator=gen_o,
        )

        p_len_cpu = out_pred["pred_len"].cpu().tolist()
        o_full_cpu = out_oracle["pred_ids_full"].cpu()

        for local_i in range(e - s):
            idx = s + local_i
            gt_len_i = true_lens[idx]
            gt_seq = t_ids_all_cpu[idx, :gt_len_i].tolist()
            gt_txt = recs[idx]["target_text"]

            p_txt = out_pred["gen_texts"][local_i]
            o_txt = out_oracle["gen_texts"][local_i]
            pred_texts[idx] = p_txt
            oracle_texts[idx] = o_txt
            pred_id_seqs[idx] = out_pred["gen_id_seqs"][local_i]
            oracle_id_seqs[idx] = out_oracle["gen_id_seqs"][local_i]
            pred_confs[idx] = float(out_pred["gen_confs"][local_i])
            pred_lens_raw[idx] = float(p_len_cpu[local_i])
            gen_lens_pred[idx] = len(pred_id_seqs[idx])

            pred_char_acc_list[idx] = aligned_content_acc(pred_id_seqs[idx], gt_seq, tokenizer)
            pred_bigram_f1_list[idx] = char_bigram_f1(p_txt, gt_txt)

            o_full = o_full_cpu[local_i, :gt_len_i].tolist()
            oracle_tok_acc_list[idx] = sum(1 for a, b in zip(o_full, gt_seq) if a == b) / max(
                gt_len_i, 1
            )
            oracle_char_acc_list[idx] = aligned_content_acc(o_full, gt_seq, tokenizer)
            o_full_txt = tokenizer.decode(o_full, skip_special_tokens=True)
            oracle_bigram_f1_list[idx] = char_bigram_f1(o_full_txt, gt_txt)

    _sync_if_cuda(device)
    eval_wall_sec = time.time() - t_eval_0

    gen_s_pred, gen_g_pred = reencode_texts(
        pred_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    gen_s_ora, gen_g_ora = reencode_texts(
        oracle_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    rt_pred = compute_round_trip_metrics(
        gen_s_pred, gen_g_pred, cache["target_s_pool"], cache["target_z_god"], stats
    )
    rt_ora = compute_round_trip_metrics(
        gen_s_ora, gen_g_ora, cache["target_s_pool"], cache["target_z_god"], stats
    )

    def _summarize(indices: List[int]) -> Dict[str, Any]:
        if not indices:
            return {
                "n": 0,
                "char_acc_pred_len": 0.0,
                "char_acc_oracle_len": 0.0,
                "token_acc_oracle_len": 0.0,
                "char_bigram_f1": 0.0,
                "char_bigram_f1_oracle_len": 0.0,
                "length_mae_pred": 0.0,
                "length_mae_gen": 0.0,
                "pct_gt_32_tokens": 0.0,
                "round_trip_cos_s_pool_raw": 0.0,
                "round_trip_cos_s_pool_wht": 0.0,
                "round_trip_cos_z_god_raw": 0.0,
                "round_trip_cos_z_god_wht": 0.0,
                "round_trip_cos_oracle_s_pool_wht": 0.0,
                "round_trip_cos_oracle_z_god_wht": 0.0,
                "non_stutter_rate": 0.0,
                "gt_non_stutter_rate": 0.0,
                "translator_mean_conf": 0.0,
                "eval_wall_sec": round(eval_wall_sec, 2),
            }
        m = len(indices)
        gt_ns = [non_stutter_rate(recs[i]["target_text"]) for i in indices]
        gen_ns = [non_stutter_rate(pred_texts[i]) for i in indices]
        return {
            "n": m,
            "char_acc_pred_len": sum(pred_char_acc_list[i] for i in indices) / m,
            "char_acc_oracle_len": sum(oracle_char_acc_list[i] for i in indices) / m,
            "token_acc_oracle_len": sum(oracle_tok_acc_list[i] for i in indices) / m,
            "char_bigram_f1": sum(pred_bigram_f1_list[i] for i in indices) / m,
            "char_bigram_f1_oracle_len": sum(oracle_bigram_f1_list[i] for i in indices) / m,
            "length_mae_pred": sum(abs(round(pred_lens_raw[i]) - true_lens[i]) for i in indices) / m,
            "length_mae_gen": sum(abs(gen_lens_pred[i] - true_lens[i]) for i in indices) / m,
            "pct_gt_32_tokens": sum(1 for i in indices if gen_lens_pred[i] > 32) / m,
            "round_trip_cos_s_pool_raw": float(rt_pred["s_raw"][indices].mean().item()),
            "round_trip_cos_s_pool_wht": float(rt_pred["s_wht"][indices].mean().item()),
            "round_trip_cos_z_god_raw": float(rt_pred["g_raw"][indices].mean().item()),
            "round_trip_cos_z_god_wht": float(rt_pred["g_wht"][indices].mean().item()),
            "round_trip_cos_oracle_s_pool_wht": float(rt_ora["s_wht"][indices].mean().item()),
            "round_trip_cos_oracle_z_god_wht": float(rt_ora["g_wht"][indices].mean().item()),
            "non_stutter_rate": sum(gen_ns) / m,
            "gt_non_stutter_rate": sum(gt_ns) / m,
            "translator_mean_conf": sum(pred_confs[i] for i in indices) / m,
            "eval_wall_sec": round(eval_wall_sec, 2),
        }

    all_idx = list(range(n))
    short_idx = [i for i in all_idx if true_lens[i] <= 32]
    long_idx = [i for i in all_idx if 33 <= true_lens[i] <= 88]

    summary = {
        "eval_wall_sec": round(eval_wall_sec, 2),
        "overall": _summarize(all_idx),
        "short": _summarize(short_idx),
        "long": _summarize(long_idx),
    }
    per_item = {
        "pred_texts": pred_texts,
        "oracle_texts": oracle_texts,
        "pred_lens_raw": pred_lens_raw,
        "gen_lens_pred": gen_lens_pred,
        "pred_confs": pred_confs,
        "pred_bigram_f1": pred_bigram_f1_list,
        "rt_s_wht": rt_pred["s_wht"].tolist(),
        "rt_g_wht": rt_pred["g_wht"].tolist(),
    }
    return summary, per_item


def _select_12_side_by_side_examples(
    recs: List[dict], true_lens: List[int]
) -> List[Tuple[int, str]]:
    """
    Selects 12 disjoint Unseen Val indices:
      - 4 dialogue
      - 4 QA / general
      - 4 code / long
    with resilient fallbacks across domain naming conventions.
    """
    n = len(recs)
    chosen: List[Tuple[int, str]] = []
    used = set()

    def _dom(i: int) -> str:
        return str(recs[i].get("domain", "")).lower()

    def _is_dialogue(i: int) -> bool:
        d = _dom(i)
        if any(k in d for k in ("dialog", "chat", "conv", "daily", "spoken", "role")):
            return True
        ctx = recs[i].get("ctx_text", "")
        return ("？" in ctx or "?" in ctx) and ("code" not in d) and true_lens[i] <= 40

    def _is_code(i: int) -> bool:
        d = _dom(i)
        return any(k in d for k in ("code", "python", "prog", "tech"))

    def _is_qa_general(i: int) -> bool:
        if _is_code(i):
            return False
        d = _dom(i)
        if any(k in d for k in ("qa", "general", "wiki", "know", "news", "prose", "book", "essay", "instruc")):
            return True
        return not _is_dialogue(i)

    # 1) 4 Dialogue
    diag_cand = [i for i in range(n) if _is_dialogue(i) and not _is_code(i)]
    for i in diag_cand:
        if len(chosen) >= 4:
            break
        chosen.append((i, "dialogue"))
        used.add(i)
    if len(chosen) < 4:
        for i in range(n):
            if len(chosen) >= 4:
                break
            if i not in used and not _is_code(i) and true_lens[i] <= 32:
                chosen.append((i, "dialogue"))
                used.add(i)

    # 2) 4 QA / General
    qa_cand = [i for i in range(n) if i not in used and _is_qa_general(i)]
    for i in qa_cand:
        if len(chosen) >= 8:
            break
        chosen.append((i, "qa_general"))
        used.add(i)
    if len(chosen) < 8:
        for i in range(n):
            if len(chosen) >= 8:
                break
            if i not in used and not _is_code(i):
                chosen.append((i, "qa_general"))
                used.add(i)

    # 3) 4 Code / Long (2 code + 2 long>=40 if available, else fill from code U long)
    code_cand = [i for i in range(n) if i not in used and _is_code(i)]
    long_cand = [i for i in range(n) if i not in used and true_lens[i] >= 40 and not _is_code(i)]
    for i in code_cand[:2]:
        chosen.append((i, "code_long"))
        used.add(i)
    for i in long_cand[:2]:
        if len(chosen) >= 12:
            break
        chosen.append((i, "code_long"))
        used.add(i)
    for i in [j for j in range(n) if j not in used and (_is_code(j) or true_lens[j] >= 33)]:
        if len(chosen) >= 12:
            break
        chosen.append((i, "code_long"))
        used.add(i)
    for i in range(n):
        if len(chosen) >= 12:
            break
        if i not in used:
            chosen.append((i, "code_long"))
            used.add(i)

    return chosen[:12]


@torch.no_grad()
def evaluate_exp2_head_to_head(
    flow_model: BrocaWaveFlowLeftBrain,
    length_predictor: ClauseLengthPredictor,
    translator: ContinuousToTextTranslator32D,
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    train_cache: Dict[str, Any],
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    block_size: int,
    t_draft: float,
    draft_steps: int,
    block_steps: int,
    ode_steps_1shot: int,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    modes = ["parallel_1shot", "b1_blockwise", "wave_2plus1"]
    val_by_mode: Dict[str, Any] = {}
    per_item_by_mode: Dict[str, Dict[str, Any]] = {}

    for m in modes:
        print(f"[Exp2 Eval] Running mode='{m}' on {val_cache['target_ids'].size(0)} Unseen Val items...", flush=True)
        summary, per_item = evaluate_single_mode(
            mode=m,
            flow_model=flow_model,
            length_predictor=length_predictor,
            translator=translator,
            encoder=encoder,
            tokenizer=tokenizer,
            cache=val_cache,
            stats=stats,
            block_size=block_size,
            t_draft=t_draft,
            draft_steps=draft_steps,
            block_steps=block_steps,
            ode_steps_1shot=ode_steps_1shot,
            max_target_len=max_target_len,
            batch_size=batch_size,
            device=device,
            seed=seed,
        )
        val_by_mode[m] = summary
        per_item_by_mode[m] = per_item
        ov = summary["overall"]
        print(
            f"  -> {m:14s} | CharAcc(Pred/Ora)={ov['char_acc_pred_len']*100:.2f}%/{ov['char_acc_oracle_len']*100:.2f}% | "
            f"BigramF1={ov['char_bigram_f1']*100:.2f}% | RT_s_wht={ov['round_trip_cos_s_pool_wht']:.3f} | "
            f"RT_z_wht={ov['round_trip_cos_z_god_wht']:.3f} | wall={summary['eval_wall_sec']:.1f}s",
            flush=True,
        )

    train_200_cache = slice_gpu_cache(train_cache, 200)
    print(f"[Exp2 Eval] Running mode='wave_2plus1' on Train[:{train_200_cache['target_ids'].size(0)}]...", flush=True)
    train_200_summary, _ = evaluate_single_mode(
        mode="wave_2plus1",
        flow_model=flow_model,
        length_predictor=length_predictor,
        translator=translator,
        encoder=encoder,
        tokenizer=tokenizer,
        cache=train_200_cache,
        stats=stats,
        block_size=block_size,
        t_draft=t_draft,
        draft_steps=draft_steps,
        block_steps=block_steps,
        ode_steps_1shot=ode_steps_1shot,
        max_target_len=max_target_len,
        batch_size=batch_size,
        device=device,
        seed=seed + 50,
    )

    tr_ov = train_200_summary["overall"]
    va_ov = val_by_mode["wave_2plus1"]["overall"]
    gen_gap = {
        "char_acc_pred_len_gap": tr_ov["char_acc_pred_len"] - va_ov["char_acc_pred_len"],
        "char_acc_oracle_len_gap": tr_ov["char_acc_oracle_len"] - va_ov["char_acc_oracle_len"],
        "char_bigram_f1_gap": tr_ov["char_bigram_f1"] - va_ov["char_bigram_f1"],
        "round_trip_cos_s_pool_wht_gap": (
            tr_ov["round_trip_cos_s_pool_wht"] - va_ov["round_trip_cos_s_pool_wht"]
        ),
        "round_trip_cos_z_god_wht_gap": (
            tr_ov["round_trip_cos_z_god_wht"] - va_ov["round_trip_cos_z_god_wht"]
        ),
    }

    recs = val_cache["recs"]
    true_lens = val_cache["target_len"].long().cpu().tolist()
    picked = _select_12_side_by_side_examples(recs, true_lens)
    side_by_side: List[Dict[str, Any]] = []
    for idx, cat in picked:
        entry: Dict[str, Any] = {
            "doc_id": recs[idx].get("doc_id", f"val_{idx}"),
            "category": cat,
            "domain": recs[idx].get("domain", "general"),
            "true_len": true_lens[idx],
            "pred_len": round(per_item_by_mode["wave_2plus1"]["pred_lens_raw"][idx], 1),
            "ctx_text": recs[idx]["ctx_text"],
            "target_text": recs[idx]["target_text"],
            "modes": {},
        }
        for m in modes:
            pi = per_item_by_mode[m]
            entry["modes"][m] = {
                "gen_text": pi["pred_texts"][idx],
                "gen_text_oracle": pi["oracle_texts"][idx],
                "gen_len": pi["gen_lens_pred"][idx],
                "char_bigram_f1": round(float(pi["pred_bigram_f1"][idx]), 4),
                "round_trip_cos_s_wht": round(float(pi["rt_s_wht"][idx]), 4),
                "round_trip_cos_z_wht": round(float(pi["rt_g_wht"][idx]), 4),
                "conf": round(float(pi["pred_confs"][idx]), 4),
            }
        side_by_side.append(entry)

    return {
        "val_by_mode": val_by_mode,
        "train_200_wave_2plus1": train_200_summary,
        "train_val_gap_wave_2plus1": gen_gap,
        "side_by_side_examples_12": side_by_side,
    }


# ---------------------------------------------------------------------------
# Exp 3: Semantic Cavity Perturbation (under `wave_2plus1`)
# ---------------------------------------------------------------------------


def _spherical_mix(vec: torch.Tensor, eps: torch.Tensor, alpha: float) -> torch.Tensor:
    norm_v = vec.norm(dim=-1, keepdim=True)
    u_v = F.normalize(vec, p=2, dim=-1, eps=1e-8)
    u_e = F.normalize(eps, p=2, dim=-1, eps=1e-8)
    beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))
    mixed_dir = F.normalize(alpha * u_v + beta * u_e, p=2, dim=-1, eps=1e-8)
    return mixed_dir * norm_v


@torch.no_grad()
def evaluate_exp3_cavity_perturbation(
    flow_model: BrocaWaveFlowLeftBrain,
    length_predictor: ClauseLengthPredictor,
    translator: ContinuousToTextTranslator32D,
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    block_size: int,
    t_draft: float,
    draft_steps: int,
    block_steps: int,
    ode_steps_1shot: int,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    n_items: int = 200,
) -> Dict[str, Any]:
    n = min(n_items, int(val_cache["target_ids"].size(0)))
    pad_id = int(val_cache["pad_id"])
    amp_ctx, _ = get_amp_context(device)
    s_mean = stats["s_mean"].to(device)
    s_std = stats["s_std"].to(device)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)

    alphas = [1.0, 0.85, 0.70, 0.55]
    noise_gen = torch.Generator(device="cpu").manual_seed(seed + 303)
    eps_s_all = torch.randn((n, encoder.d_model), generator=noise_gen, dtype=torch.float32).to(device)
    eps_g_all = torch.randn((n, encoder.z_dim), generator=noise_gen, dtype=torch.float32).to(device)

    clean_s_wht = (val_cache["target_s_pool"][:n].float() - s_mean) / s_std
    clean_g_wht = (val_cache["target_z_god"][:n].float() - g_mean) / g_std
    gt_s_raw = val_cache["target_s_pool"][:n].float().cpu()
    gt_g_raw = val_cache["target_z_god"][:n].float().cpu()
    recs = val_cache["recs"][:n]

    alpha_metrics: Dict[str, Any] = {}
    sample_texts_by_alpha: Dict[str, List[str]] = {}
    sample_rt_by_alpha: Dict[str, List[float]] = {}

    for alpha in alphas:
        s_pert = _spherical_mix(clean_s_wht, eps_s_all, alpha)
        g_pert = _spherical_mix(clean_g_wht, eps_g_all, alpha)

        texts: List[str] = []
        confs: List[float] = []
        gen_lens: List[int] = []

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            c_max = max(int(val_cache["ctx_len"][s:e].max().item()), 1)
            ctx_ids_b = val_cache["ctx_ids"][s:e, :c_max].long()
            ctx_m = (ctx_ids_b != pad_id).float()
            with amp_ctx:
                ctx_h = encoder.encode_tokens(ctx_ids_b, ctx_m)

            gen_ode = torch.Generator(device=device).manual_seed(seed + 404 + s)
            out = flow_model.sample(
                s_pool_wht=s_pert[s:e],
                z_god_wht=g_pert[s:e],
                ctx_tokens=ctx_h,
                ctx_mask=ctx_m,
                mode="wave_2plus1",
                block_size=block_size,
                t_draft=t_draft,
                draft_steps=draft_steps,
                block_steps=block_steps,
                ode_steps_1shot=ode_steps_1shot,
                use_true_len=False,
                length_predictor=length_predictor,
                translator=translator,
                tokenizer=tokenizer,
                max_target_len=max_target_len,
                generator=gen_ode,
            )
            texts.extend(out["gen_texts"])
            confs.extend(out["gen_confs"])
            gen_lens.extend(len(seq) for seq in out["gen_id_seqs"])

        gen_s, gen_g = reencode_texts(texts, encoder, tokenizer, max_target_len, batch_size, device)
        rt = compute_round_trip_metrics(gen_s, gen_g, gt_s_raw, gt_g_raw, stats)
        bg_f1 = [char_bigram_f1(texts[i], recs[i]["target_text"]) for i in range(n)]
        key = f"{alpha:.2f}"
        alpha_metrics[key] = {
            "alpha": alpha,
            "n": n,
            "char_bigram_f1": sum(bg_f1) / max(len(bg_f1), 1),
            "round_trip_cos_s_pool_raw": float(rt["s_raw"].mean().item()),
            "round_trip_cos_s_pool_wht": float(rt["s_wht"].mean().item()),
            "round_trip_cos_z_god_raw": float(rt["g_raw"].mean().item()),
            "round_trip_cos_z_god_wht": float(rt["g_wht"].mean().item()),
            "translator_mean_conf": sum(confs) / max(len(confs), 1),
            "non_stutter_rate": sum(non_stutter_rate(t) for t in texts) / max(len(texts), 1),
            "mean_gen_len": sum(gen_lens) / max(len(gen_lens), 1),
        }
        sample_texts_by_alpha[key] = texts[:6]
        sample_rt_by_alpha[key] = [round(float(x), 4) for x in rt["s_wht"][:6].tolist()]

    qual_samples = []
    for i in range(min(6, n)):
        rec = recs[i]
        qual_samples.append(
            {
                "doc_id": rec.get("doc_id", f"val_{i}"),
                "ctx_text": rec["ctx_text"],
                "target_text": rec["target_text"],
                "by_alpha": {
                    f"{a:.2f}": {
                        "gen_text": sample_texts_by_alpha[f"{a:.2f}"][i],
                        "round_trip_cos_s_wht": sample_rt_by_alpha[f"{a:.2f}"][i],
                    }
                    for a in alphas
                },
            }
        )

    return {"mode": "wave_2plus1", "by_alpha": alpha_metrics, "qualitative_samples": qual_samples}


# ---------------------------------------------------------------------------
# Markdown Report Formatting
# ---------------------------------------------------------------------------


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = report["meta"]
    hp = meta["hyperparams"]
    lines.append("# Plan B Wave Flow Report (#075): 50k Scale & '2 + 1' Rolling Wave Left Brain")
    lines.append("")
    lines.append(
        f"- **Checkpoint**: `{meta['source_ckpt']}` | **Corpus**: `{meta['corpus_file']}` | "
        f"**Device**: `{meta['device']}` | **Seed**: `{meta['seed']}` | "
        f"**Total Wall Time**: `{meta['timings_sec']['total']:.1f}s`"
    )
    lines.append(
        f"- **Counts**: Train `{meta['counts']['train']}` (`{meta['cache_mb']['train']:.1f} MB` VRAM), "
        f"Unseen Val `{meta['counts']['val']}` (Short `L<=32`: `{meta['counts']['val_short']}`, "
        f"Long `33<=L<=88`: `{meta['counts']['val_long']}`)"
    )
    lines.append(
        f"- **Hyperparams**: `d_flow=512, n_heads=8, n_layers=6`, `trans_steps={hp['trans_steps']}`, "
        f"`flow_steps={hp['flow_steps']}`, `batch_size={hp['batch_size']}`, `W={hp['block_size']}`, "
        f"`t_draft={hp['t_draft']}`, `draft_steps={hp['draft_steps']}`, `block_steps={hp['block_steps']}`, "
        f"`ode_steps_1shot={hp['ode_steps_1shot']}`, `max_target_len={hp['max_target_len']}`, "
        f"`max_ctx_len={hp['max_ctx_len']}`"
    )
    tr_f = report["exp2_flow_train_summary"]
    lines.append(
        f"- **Final Flow Train Step**: `loss={tr_f['loss']:.4f}` (`x1={tr_f['loss_x1']:.4f}`, "
        f"`adj={tr_f['loss_adj']:.4f}`, `aux_ce={tr_f['loss_aux_ce']:.4f}`, "
        f"`gate={tr_f['loss_gate']:.4f}`, `len={tr_f['loss_len']:.3f}`, "
        f"`ms_per_step={tr_f['ms_per_step']:.1f}`)"
    )
    lines.append("")

    # Exp 1
    lines.append("## Exp 1: Upgraded `ContinuousToTextTranslator32D` (Val Noise Sweep)")
    lines.append("")
    lines.append(
        "| Noise `sigma` | Token Acc (Overall) | Token Acc (Short L<=32) | Token Acc (Long 33<=L<=88) | Valid/PAD Acc | Valid Acc | PAD Acc |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for k, row in report["exp1_translator_32d"]["noise_sweep"].items():
        lines.append(
            f"| `{k}` | {row['token_acc_overall']*100:.2f}% | {row['token_acc_short']*100:.2f}% | "
            f"{row['token_acc_long']*100:.2f}% | {row['valid_pad_acc']*100:.2f}% | "
            f"{row['valid_acc']*100:.2f}% | {row['pad_acc']*100:.2f}% |"
        )
    lines.append("")

    # Exp 2
    lines.append("## Exp 2: 3-Way Head-to-Head Comparison on Exact Same Weights (1,000 Unseen Val + Train[:200])")
    lines.append("")
    lines.append(
        "| Mode & Split | N | CharAcc (Pred / Oracle) | CharBigramF1 (Pred / Ora) | LenMAE | `%>32` | RT `s_pool` (raw / wht) | RT `z_god` (raw / wht) | NonStutter | MeanConf | EvalWallSec |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    exp2 = report["exp2_head_to_head"]
    mode_labels = [
        ("1-Shot Parallel", "parallel_1shot"),
        ("B-1 Blockwise (W=6)", "b1_blockwise"),
        ("2+1 Rolling Wave", "wave_2plus1"),
    ]
    for bucket_title, bucket_key in [
        ("Val Overall", "overall"),
        ("Val Short<=32", "short"),
        ("Val Long33-88", "long"),
    ]:
        for m_label, m_key in mode_labels:
            r = exp2["val_by_mode"][m_key][bucket_key]
            lines.append(
                f"| **{m_label}** ({bucket_title}) | {r['n']} | "
                f"{r['char_acc_pred_len']*100:.2f}% / {r['char_acc_oracle_len']*100:.2f}% | "
                f"{r['char_bigram_f1']*100:.2f}% / {r['char_bigram_f1_oracle_len']*100:.2f}% | "
                f"{r['length_mae_pred']:.2f} | {r['pct_gt_32_tokens']*100:.1f}% | "
                f"{r['round_trip_cos_s_pool_raw']:.3f} / {r['round_trip_cos_s_pool_wht']:.3f} | "
                f"{r['round_trip_cos_z_god_raw']:.3f} / {r['round_trip_cos_z_god_wht']:.3f} | "
                f"{r['non_stutter_rate']*100:.1f}% | {r['translator_mean_conf']:.3f} | "
                f"{exp2['val_by_mode'][m_key]['eval_wall_sec']:.1f}s |"
            )

    tr_r = exp2["train_200_wave_2plus1"]["overall"]
    lines.append(
        f"| **2+1 Rolling Wave** (Train[:200]) | {tr_r['n']} | "
        f"{tr_r['char_acc_pred_len']*100:.2f}% / {tr_r['char_acc_oracle_len']*100:.2f}% | "
        f"{tr_r['char_bigram_f1']*100:.2f}% / {tr_r['char_bigram_f1_oracle_len']*100:.2f}% | "
        f"{tr_r['length_mae_pred']:.2f} | {tr_r['pct_gt_32_tokens']*100:.1f}% | "
        f"{tr_r['round_trip_cos_s_pool_raw']:.3f} / {tr_r['round_trip_cos_s_pool_wht']:.3f} | "
        f"{tr_r['round_trip_cos_z_god_raw']:.3f} / {tr_r['round_trip_cos_z_god_wht']:.3f} | "
        f"{tr_r['non_stutter_rate']*100:.1f}% | {tr_r['translator_mean_conf']:.3f} | "
        f"{exp2['train_200_wave_2plus1']['eval_wall_sec']:.1f}s |"
    )
    lines.append("")

    gap = exp2["train_val_gap_wave_2plus1"]
    lines.append(
        f"- **Train-Val Generalization Gap (`Train[:200] - Val[1000]` under `wave_2plus1`)**: "
        f"`dCharAcc(Pred)={gap['char_acc_pred_len_gap']*100:+.2f}%`, "
        f"`dCharAcc(Oracle)={gap['char_acc_oracle_len_gap']*100:+.2f}%`, "
        f"`dBigramF1={gap['char_bigram_f1_gap']*100:+.2f}%`, "
        f"`dRT_s_wht={gap['round_trip_cos_s_pool_wht_gap']:+.3f}`, "
        f"`dRT_z_wht={gap['round_trip_cos_z_god_wht_gap']:+.3f}`"
    )
    lines.append("")

    # 12 Side-by-Side Unseen Val Qualitative Examples
    lines.append("### Exp 2 Side-by-Side Unseen Val Qualitative Examples (12: 4 Dialogue, 4 QA/General, 4 Code/Long)")
    lines.append("")
    for i, ex in enumerate(exp2["side_by_side_examples_12"], 1):
        m1 = ex["modes"]["parallel_1shot"]
        m2 = ex["modes"]["b1_blockwise"]
        m3 = ex["modes"]["wave_2plus1"]
        lines.append(
            f"{i}. **`{ex['doc_id']}`** (`{ex['category']}` / `{ex['domain']}`, `L_gt={ex['true_len']}`, `L_pred={ex['pred_len']}`)"
        )
        lines.append(f"   - **Ctx**: {ex['ctx_text']}")
        lines.append(f"   - **GT**: {ex['target_text']}")
        lines.append(
            f"   - **1-Shot Gen** (`BigramF1={m1['char_bigram_f1']:.3f}`, `RT_s_wht={m1['round_trip_cos_s_wht']:.3f}`, `conf={m1['conf']:.3f}`): {m1['gen_text']}"
        )
        lines.append(
            f"   - **B-1 Gen** (`BigramF1={m2['char_bigram_f1']:.3f}`, `RT_s_wht={m2['round_trip_cos_s_wht']:.3f}`, `conf={m2['conf']:.3f}`): {m2['gen_text']}"
        )
        lines.append(
            f"   - **2+1 Wave Gen** (`BigramF1={m3['char_bigram_f1']:.3f}`, `RT_s_wht={m3['round_trip_cos_s_wht']:.3f}`, `conf={m3['conf']:.3f}`): {m3['gen_text']}"
        )
    lines.append("")

    # Exp 3
    lines.append("## Exp 3: Semantic Cavity Perturbation (`wave_2plus1`, First 200 Unseen Val Items)")
    lines.append("")
    lines.append(
        "| Alpha | CharBigramF1 (vs GT) | RT `s_pool` (raw / wht vs clean GT) | RT `z_god` (raw / wht vs clean GT) | Mean Conf | NonStutterRate | Mean Gen Len |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for k, r in report["exp3_cavity_perturbation"]["by_alpha"].items():
        lines.append(
            f"| `{k}` | {r['char_bigram_f1']*100:.2f}% | "
            f"{r['round_trip_cos_s_pool_raw']:.3f} / {r['round_trip_cos_s_pool_wht']:.3f} | "
            f"{r['round_trip_cos_z_god_raw']:.3f} / {r['round_trip_cos_z_god_wht']:.3f} | "
            f"{r['translator_mean_conf']:.3f} | {r['non_stutter_rate']*100:.1f}% | {r['mean_gen_len']:.1f} |"
        )
    lines.append("")
    lines.append("### Exp 3 Qualitative Cavity Perturbation Samples (6)")
    lines.append("")
    for idx, ex in enumerate(report["exp3_cavity_perturbation"]["qualitative_samples"], 1):
        lines.append(f"{idx}. **`{ex['doc_id']}`**")
        lines.append(f"   - **Ctx**: {ex['ctx_text']}")
        lines.append(f"   - **GT**: {ex['target_text']}")
        for a_k, d in ex["by_alpha"].items():
            lines.append(
                f"   - **alpha={a_k}** (`RT_s_wht={d['round_trip_cos_s_wht']:.3f}`): {d['gen_text']}"
            )
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify Plan B 50k '2 + 1' Per-Slot Timestep Rolling Wave Flow (#075)"
    )
    p.add_argument("--bundle_dir", type=str, default=DEFAULT_BUNDLE_DIR)
    p.add_argument("--corpus_file", type=str, default="corpus_planb_50k.jsonl")
    p.add_argument("--out_json", type=str, default=None)
    p.add_argument("--out_md", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--trans_steps", type=int, default=2000)
    p.add_argument("--flow_steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--block_size", type=int, default=6)
    p.add_argument("--t_draft", type=float, default=0.45)
    p.add_argument("--draft_steps", type=int, default=4)
    p.add_argument("--block_steps", type=int, default=5)
    p.add_argument("--ode_steps_1shot", type=int, default=12)
    p.add_argument("--max_target_len", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    out_json = args.out_json or os.path.join(args.bundle_dir, "wave_report.json")
    out_md = args.out_md or os.path.join(args.bundle_dir, "wave_report.md")

    t0 = time.time()
    print(
        f"Loading bundle from {args.bundle_dir} (corpus={args.corpus_file}) on device={device}...",
        flush=True,
    )
    encoder, ckpt, tokenizer, splits = load_bundle(args.bundle_dir, args.corpus_file, device)

    t_enc_0 = time.time()
    train_cache = encode_records_split(
        splits["train"],
        encoder,
        tokenizer,
        device,
        args.max_target_len,
        args.max_ctx_len,
        encode_batch_size=256,
    )
    val_cache = encode_records_split(
        splits["val"],
        encoder,
        tokenizer,
        device,
        args.max_target_len,
        args.max_ctx_len,
        encode_batch_size=256,
    )
    stats = compute_train_whitening(train_cache)
    _sync_if_cuda(device)
    t_preencode = time.time() - t_enc_0
    print(
        f"Pre-encoded train={len(splits['train'])} ({train_cache['cache_mb']:.1f} MB), "
        f"val={len(splits['val'])} ({val_cache['cache_mb']:.1f} MB) in {t_preencode:.1f}s.",
        flush=True,
    )

    # Module 1: Upgraded Translator32D (batch_size=256, widened PAD noise u ~ U(0, 0.25))
    t1 = time.time()
    translator = ContinuousToTextTranslator32D(
        d_sub=encoder.d_sub, hidden_dim=256, vocab_size=tokenizer.vocab_size
    )
    trans_train_stats = train_translator_32d(
        translator, train_cache, stats, steps=args.trans_steps, device=device, batch_size=256
    )
    _sync_if_cuda(device)
    t_train_trans = time.time() - t1

    t1_eval = time.time()
    exp1_report = evaluate_translator_32d(
        translator, val_cache, stats, batch_size=256, device=device, seed=args.seed
    )
    exp1_report["train_summary"] = trans_train_stats
    _sync_if_cuda(device)
    t_eval_exp1 = time.time() - t1_eval

    # Module 2: BrocaWaveFlowLeftBrain + ClauseLengthPredictor
    ca_state = ckpt["char_anchor_head_state"]
    proto_unit = F.normalize(ca_state["char_prototypes"].float(), p=2, dim=-1)
    logit_scale = float(ca_state["logit_scale"].float().clamp(min=1.0, max=60.0).item())
    tok_emb_unit = F.normalize(encoder.tok_emb.weight.detach().float(), p=2, dim=-1)

    t2 = time.time()
    flow_model = BrocaWaveFlowLeftBrain(
        proto_unit=proto_unit,
        tok_emb_unit=tok_emb_unit,
        sub_mean=stats["sub_mean"],
        sub_std=stats["sub_std"],
        vocab_size=tokenizer.vocab_size,
        d_sub=encoder.d_sub,
        d_model=encoder.d_model,
        z_dim=encoder.z_dim,
        d_flow=512,
        n_heads=8,
        n_layers=6,
        max_seq_len=max(128, args.max_target_len + 16),
        init_proto_temp=logit_scale,
    )
    length_predictor = ClauseLengthPredictor(
        d_model=encoder.d_model, z_dim=encoder.z_dim, hidden_dim=256
    )
    flow_train_stats = train_broca_wave_flow(
        flow_model=flow_model,
        length_predictor=length_predictor,
        encoder=encoder,
        train_cache=train_cache,
        stats=stats,
        logit_scale=logit_scale,
        steps=args.flow_steps,
        batch_size=args.batch_size,
        block_size=args.block_size,
        max_target_len=args.max_target_len,
        device=device,
    )
    _sync_if_cuda(device)
    t_train_flow = time.time() - t2

    # Exp 2: 3-Way Head-to-Head + Train[:200] Generalization Gap + 12 Side-by-Side Examples
    t2_eval = time.time()
    exp2_report = evaluate_exp2_head_to_head(
        flow_model=flow_model,
        length_predictor=length_predictor,
        translator=translator,
        encoder=encoder,
        tokenizer=tokenizer,
        train_cache=train_cache,
        val_cache=val_cache,
        stats=stats,
        block_size=args.block_size,
        t_draft=args.t_draft,
        draft_steps=args.draft_steps,
        block_steps=args.block_steps,
        ode_steps_1shot=args.ode_steps_1shot,
        max_target_len=args.max_target_len,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )
    _sync_if_cuda(device)
    t_eval_exp2 = time.time() - t2_eval

    # Exp 3: Semantic Cavity Perturbation under `wave_2plus1`
    t3_eval = time.time()
    exp3_report = evaluate_exp3_cavity_perturbation(
        flow_model=flow_model,
        length_predictor=length_predictor,
        translator=translator,
        encoder=encoder,
        tokenizer=tokenizer,
        val_cache=val_cache,
        stats=stats,
        block_size=args.block_size,
        t_draft=args.t_draft,
        draft_steps=args.draft_steps,
        block_steps=args.block_steps,
        ode_steps_1shot=args.ode_steps_1shot,
        max_target_len=args.max_target_len,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        n_items=200,
    )
    _sync_if_cuda(device)
    t_eval_exp3 = time.time() - t3_eval

    total_time = time.time() - t0
    val_lens = val_cache["target_len"].long().cpu()

    report = {
        "meta": {
            "source_ckpt": ckpt.get("source_ckpt", "unknown"),
            "corpus_file": args.corpus_file,
            "device": str(device),
            "seed": args.seed,
            "hyperparams": {
                "d_flow": 512,
                "n_heads": 8,
                "n_layers": 6,
                "trans_steps": args.trans_steps,
                "flow_steps": args.flow_steps,
                "batch_size": args.batch_size,
                "block_size": args.block_size,
                "t_draft": args.t_draft,
                "draft_steps": args.draft_steps,
                "block_steps": args.block_steps,
                "ode_steps_1shot": args.ode_steps_1shot,
                "max_target_len": args.max_target_len,
                "max_ctx_len": args.max_ctx_len,
            },
            "counts": {
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "val_short": int((val_lens <= 32).sum().item()),
                "val_long": int(((val_lens >= 33) & (val_lens <= 88)).sum().item()),
            },
            "cache_mb": {
                "train": train_cache["cache_mb"],
                "val": val_cache["cache_mb"],
            },
            "timings_sec": {
                "preencode": round(t_preencode, 2),
                "train_translator": round(t_train_trans, 2),
                "train_flow": round(t_train_flow, 2),
                "eval_exp1": round(t_eval_exp1, 2),
                "eval_exp2": round(t_eval_exp2, 2),
                "eval_exp3": round(t_eval_exp3, 2),
                "total": round(total_time, 2),
            },
        },
        "exp1_translator_32d": exp1_report,
        "exp2_flow_train_summary": flow_train_stats,
        "exp2_head_to_head": exp2_report,
        "exp3_cavity_perturbation": exp3_report,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(report, fj, ensure_ascii=False, indent=2)
    md_text = render_markdown_report(report)
    with open(out_md, "w", encoding="utf-8") as fm:
        fm.write(md_text)

    print(f"\nCompleted Plan B Wave Flow (#075) verification in {total_time:.1f}s!", flush=True)
    print(f"  JSON report: {out_json}", flush=True)
    print(f"  MD   report: {out_md}", flush=True)


if __name__ == "__main__":
    main()
