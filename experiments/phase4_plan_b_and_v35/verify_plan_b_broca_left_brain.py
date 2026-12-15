#!/usr/bin/env python3
"""
Plan B Verification Script:
  - Module 1: ContinuousToTextTranslator32D (clean linear center anchor + center-masked neighbor conv + decoupled valid_head)
  - Module 2: BrocaSequenceFlowLeftBrain (strictly 32-D whitened h_sub Rectified Flow + RoPE + CrossAttn + DW-Conv + #047 Prototype Attraction)
  - Module 3: ClauseLengthPredictor + L1 Scene Semantic Head Probe (992-D orthogonal complement)

Self-contained: imports ONLY `model.phase1_charencoder_cuda.TinyCharEncoderCUDA` and
`training.core.char_tokenizer.CharTokenizer` from the repository so it can be
uploaded and executed directly on a remote Colab L4/A100 VM.
"""

from __future__ import annotations

import argparse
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


# ---------------------------------------------------------------------------
# Positional Embeddings & Flow Building Blocks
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


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


# ---------------------------------------------------------------------------
# Module 1: ContinuousToTextTranslator32D
# ---------------------------------------------------------------------------

class ContinuousToTextTranslator32D(nn.Module):
    """
    32-D continuous character-subspace translator.
    Guards against Graveyard #1 (Deblur Trap) and Graveyard #2 (Mixed PAD CE):
      - Clean noiseless linear center anchor (`anchor_proj`: 32 -> 256).
      - Gated neighbor-only context Conv1d(k=3) whose center tap weight `[:, :, 1]`
        is strictly zero-masked in forward so center coordinates never pass through conv.
      - Decoupled `valid_head` (256 -> 2) trained separately from valid-token CE.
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
# Module 2: BrocaSequenceFlowLeftBrain + ClauseLengthPredictor
# ---------------------------------------------------------------------------

class FlowBlock(nn.Module):
    def __init__(self, d_flow: int = 384, n_heads: int = 6, max_seq_len: int = 256):
        super().__init__()
        if d_flow % n_heads != 0:
            raise ValueError(f"d_flow ({d_flow}) must be divisible by n_heads ({n_heads})")
        self.d_flow = d_flow
        self.n_heads = n_heads
        self.head_dim = d_flow // n_heads

        # AdaLN-Zero modulation: 4 sublayers x (shift, scale, gate) = 12 chunks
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
        c_mask_f = canvas_mask.unsqueeze(-1).to(dtype=x.dtype)
        mods = self.adaLN(cond).chunk(12, dim=-1)
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3, sh4, sc4, g4 = mods

        # 1) RoPE Self-Attention
        h = _modulate(self.norm1(x), sh1, sc1)
        q = self.sa_q(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.sa_k(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.sa_v(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        sa_mask = _safe_attn_mask(canvas_mask > 0)
        sa_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sa_mask)
        sa_out = self.sa_out(sa_out.transpose(1, 2).contiguous().view(b, l, self.d_flow))
        x = (x + g1[:, None, :] * sa_out) * c_mask_f

        # 2) Cross-Attention
        h = _modulate(self.norm2(x), sh2, sc2)
        lk = kv_bank.size(1)
        cq = self.ca_q(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        ck = self.ca_k(kv_bank).view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
        cv = self.ca_v(kv_bank).view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
        ca_mask = _safe_attn_mask(kv_valid)
        ca_out = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=ca_mask)
        ca_out = self.ca_out(ca_out.transpose(1, 2).contiguous().view(b, l, self.d_flow))
        x = (x + g2[:, None, :] * ca_out) * c_mask_f

        # 3) Depthwise Conv1d local phase-locking
        h = _modulate(self.norm3(x), sh3, sc3) * c_mask_f
        dw_out = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        x = (x + g3[:, None, :] * dw_out) * c_mask_f

        # 4) GELU MLP
        h = _modulate(self.norm4(x), sh4, sc4)
        mlp_out = self.fc2(F.gelu(self.fc1(h)))
        x = (x + g4[:, None, :] * mlp_out) * c_mask_f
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


class BrocaSequenceFlowLeftBrain(nn.Module):
    """
    Plan B Left-Brain Sequence Generator operating STRICTLY in 32-D whitened `h_sub`.
    Zero 992-D nullspace leakage: reads 1024-D context only via Cross-Attention K/V
    and predicts strictly 32 channels with in-flow #047 character prototype attraction.
    """

    def __init__(
        self,
        proto_unit: Optional[torch.Tensor] = None,
        sub_mean: Optional[torch.Tensor] = None,
        sub_std: Optional[torch.Tensor] = None,
        vocab_size: int = 8000,
        d_sub: int = 32,
        d_model: int = 1024,
        z_dim: int = 1024,
        d_flow: int = 384,
        n_heads: int = 6,
        n_layers: int = 6,
        max_seq_len: int = 128,
        init_proto_temp: float = 21.5,
    ):
        super().__init__()
        self.d_sub = d_sub
        self.d_model = d_model
        self.z_dim = z_dim
        self.d_flow = d_flow
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_intent_tokens = 4

        if proto_unit is None:
            proto_unit = F.normalize(torch.randn(vocab_size, d_sub, dtype=torch.float32), p=2, dim=-1)
        else:
            proto_unit = F.normalize(proto_unit.detach().float(), p=2, dim=-1)
        self.vocab_size = proto_unit.size(0)

        if sub_mean is None:
            sub_mean = torch.zeros(d_sub, dtype=torch.float32)
        if sub_std is None:
            sub_std = torch.ones(d_sub, dtype=torch.float32)

        self.register_buffer("proto_unit", proto_unit)
        self.register_buffer("sub_mean", sub_mean.detach().float())
        self.register_buffer("sub_std", sub_std.detach().float().clamp(min=1e-4))

        self.slot_in_proj = nn.Linear(d_sub * 2 + 2, d_flow)
        self.intent_proj = nn.Linear(d_model + z_dim, d_flow)
        self.intent_mem_proj = nn.Linear(d_flow, self.n_intent_tokens * d_flow)
        self.intent_mem_pos = nn.Parameter(torch.randn(1, self.n_intent_tokens, d_flow) * 0.02)
        self.time_embed = TimestepEmbedder(d_flow)
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_model, d_flow),
            nn.LayerNorm(d_flow),
        )

        self.blocks = nn.ModuleList(
            [FlowBlock(d_flow=d_flow, n_heads=n_heads, max_seq_len=max_seq_len) for _ in range(n_layers)]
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

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s_pool_wht: torch.Tensor,
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
        canvas_mask: Optional[torch.Tensor] = None,
        rel_pos: Optional[torch.Tensor] = None,
        x1_sc: Optional[torch.Tensor] = None,
        sc_flag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        b, l, _ = x_t.shape
        device = x_t.device

        t_vec = t.reshape(-1)
        if t_vec.numel() == 1 and b > 1:
            t_vec = t_vec.expand(b)

        if canvas_mask is None:
            canvas_mask = torch.ones(b, l, dtype=torch.float32, device=device)
        if rel_pos is None:
            pos = torch.arange(l, dtype=torch.float32, device=device) / max(l - 1, 1)
            rel_pos = pos.unsqueeze(0).expand(b, l)
        if x1_sc is None:
            x1_sc = torch.zeros_like(x_t)
        if sc_flag is None:
            sc_flag_t = torch.zeros(b, l, 1, dtype=x_t.dtype, device=device)
        else:
            sc_flag_t = sc_flag.to(dtype=x_t.dtype, device=device)
            if sc_flag_t.dim() == 0:
                sc_flag_t = sc_flag_t.view(1, 1, 1).expand(b, l, 1)
            elif sc_flag_t.dim() == 1:
                sc_flag_t = sc_flag_t.view(b, 1, 1).expand(b, l, 1)
            elif sc_flag_t.dim() == 2:
                sc_flag_t = sc_flag_t.unsqueeze(-1).expand(b, l, 1)
            elif sc_flag_t.size(1) == 1 and l > 1:
                sc_flag_t = sc_flag_t.expand(b, l, 1)

        slot_feat = torch.cat(
            [
                x_t,
                x1_sc.to(dtype=x_t.dtype),
                sc_flag_t,
                rel_pos.unsqueeze(-1).to(dtype=x_t.dtype),
            ],
            dim=-1,
        )
        h = self.slot_in_proj(slot_feat)
        h = h * canvas_mask.unsqueeze(-1).to(dtype=h.dtype)

        intent_in = torch.cat([s_pool_wht.to(dtype=h.dtype), z_god_wht.to(dtype=h.dtype)], dim=-1)
        intent_feat = self.intent_proj(intent_in)
        t_emb = self.time_embed(t_vec).to(dtype=h.dtype)
        cond = intent_feat + t_emb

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

            t_sq = (t_vec.float() ** 2).view(b, 1, 1)
            gate = torch.sigmoid(self.proto_gate.float())
            h_phys = h_raw + t_sq * gate * proto_attr
            x1_pred = self.whiten_sub(h_phys)
            valid_gate_logits = self.valid_gate_head(h_f32).squeeze(-1)

        return x1_pred, valid_gate_logits, {"h_raw": h_raw, "h_phys": h_phys}

    @torch.no_grad()
    def sample(
        self,
        s_pool_wht: torch.Tensor,
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
        ode_steps: int = 12,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        length_predictor: Optional[ClauseLengthPredictor] = None,
        translator: Optional[ContinuousToTextTranslator32D] = None,
        tokenizer: Optional[CharTokenizer] = None,
        max_target_len: int = 96,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        was_training = self.training
        self.eval()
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
            l_item_canvas = (l_ref + 2).clamp(min=6, max=max_target_len)
        else:
            l_ref = pred_len_raw.round().long().clamp(min=2, max=max_target_len)
            l_item_canvas = (l_ref + 6).clamp(min=6, max=max_target_len)

        l_canvas_max = int(l_item_canvas.max().item())
        pos = torch.arange(l_canvas_max, device=device).unsqueeze(0).expand(b, l_canvas_max)
        canvas_mask = (pos < l_item_canvas.unsqueeze(1)).float()
        rel_pos = pos.float() / (l_ref.unsqueeze(1).float() - 1.0).clamp(min=1.0)

        x_t = torch.randn(
            (b, l_canvas_max, self.d_sub),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )

        x1_sc: Optional[torch.Tensor] = None
        valid_gate_logits = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
        dt = 1.0 / float(max(ode_steps, 1))

        for step in range(max(ode_steps, 1)):
            t_cur = float(step) / float(max(ode_steps, 1))
            t_tensor = torch.full((b,), t_cur, dtype=torch.float32, device=device)
            sc_flag = None if x1_sc is None else torch.ones(b, 1, 1, dtype=torch.float32, device=device)

            with amp_ctx:
                x1_pred, valid_gate_logits, _ = self.forward(
                    x_t=x_t,
                    t=t_tensor,
                    s_pool_wht=s_pool_wht,
                    z_god_wht=z_god_wht,
                    ctx_tokens=ctx_tokens,
                    ctx_mask=ctx_mask,
                    canvas_mask=canvas_mask,
                    rel_pos=rel_pos,
                    x1_sc=x1_sc,
                    sc_flag=sc_flag,
                )

            v_pred = (x1_pred.float() - x_t) / max(1.0 - t_cur, 1e-4)
            x_t = x_t + v_pred * dt
            x1_sc = x1_pred.float()

        h_sub_gen = self.unwhiten_sub(x_t) * canvas_mask.unsqueeze(-1)
        out: Dict[str, Any] = {
            "x1_pred": x_t,
            "h_sub_gen": h_sub_gen,
            "valid_gate_logits": valid_gate_logits,
            "canvas_mask": canvas_mask,
            "pred_len": pred_len_raw,
            "l_item_canvas": l_item_canvas,
        }

        if translator is not None:
            t_was_training = translator.training
            translator.eval()
            vocab_logits, trans_valid_logits = translator(h_sub_gen, apply_neighbor_jitter=False)
            if t_was_training:
                translator.train()

            token_probs = F.softmax(vocab_logits.float(), dim=-1)
            confs, pred_ids = token_probs.max(dim=-1)
            trans_valid_prob = F.softmax(trans_valid_logits.float(), dim=-1)[..., 1]
            flow_valid_prob = torch.sigmoid(valid_gate_logits.float())
            combined_valid_prob = 0.5 * (trans_valid_prob + flow_valid_prob)

            eos_id = tokenizer.eos_token_id if tokenizer is not None else 259
            pad_id = tokenizer.pad_token_id if tokenizer is not None else 256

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

        if was_training:
            self.train()
        return out


# ---------------------------------------------------------------------------
# Data Loading, Pre-encoding & Whitening
# ---------------------------------------------------------------------------

def load_bundle(bundle_dir: str, device: torch.device) -> Tuple[TinyCharEncoderCUDA, Dict[str, Any], CharTokenizer, Dict[str, List[dict]]]:
    ckpt_path = os.path.join(bundle_dir, "p1_step16000_compact.pt")
    corpus_path = os.path.join(bundle_dir, "corpus_planb.jsonl")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = TinyCharEncoderCUDA(**ckpt["config"])
    student_f32 = {k: v.float() for k, v in ckpt["student_state"].items()}
    encoder.load_state_dict(student_f32, strict=True)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    tokenizer = CharTokenizer()
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "scene_probe": []}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sp = rec["split"]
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
    batch_size: int = 128,
) -> Dict[str, Any]:
    n = len(recs)
    pad_id = tokenizer.pad_token_id
    amp_ctx, _ = get_amp_context(device)

    tgt_id_lists = [tokenizer.encode(r["target_text"], add_special_tokens=True)[:max_target_len] for r in recs]
    ctx_id_lists = [tokenizer.encode(r["ctx_text"], add_special_tokens=True)[-max_ctx_len:] for r in recs]

    ctx_buf_len = min(max_ctx_len, max((len(x) for x in ctx_id_lists), default=1))

    target_ids = torch.full((n, max_target_len), pad_id, dtype=torch.long)
    ctx_ids = torch.full((n, ctx_buf_len), pad_id, dtype=torch.long)
    for i, seq in enumerate(tgt_id_lists):
        target_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    for i, seq in enumerate(ctx_id_lists):
        ctx_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    target_mask = (target_ids != pad_id).float()
    ctx_mask = (ctx_ids != pad_id).float()
    target_len = target_mask.sum(dim=-1).long()
    ctx_len = ctx_mask.sum(dim=-1).long()

    target_h_sub = torch.zeros((n, max_target_len, encoder.d_sub), dtype=torch.float32)
    target_s_pool = torch.zeros((n, encoder.d_model), dtype=torch.float32)
    target_z_god = torch.zeros((n, encoder.z_dim), dtype=torch.float32)
    ctx_h_tokens = torch.zeros((n, ctx_buf_len, encoder.d_model), dtype=torch.float16)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        t_ids_b = target_ids[s:e].to(device)
        t_msk_b = target_mask[s:e].to(device)
        c_max = int(ctx_len[s:e].max().item())
        c_ids_b = ctx_ids[s:e, :c_max].to(device)
        c_msk_b = ctx_mask[s:e, :c_max].to(device)

        with amp_ctx:
            t_out = encoder.encode_dual(t_ids_b, attention_mask=t_msk_b, return_hidden=False)
            c_out = encoder.encode_dual(c_ids_b, attention_mask=c_msk_b, return_hidden=True)

        h_sub_b = t_out["h_sub"].float().cpu()
        h_sub_b[target_mask[s:e] == 0] = 0.0
        target_h_sub[s:e] = h_sub_b
        target_s_pool[s:e] = t_out["s_pool"].float().cpu()
        target_z_god[s:e] = t_out["z_god"].float().cpu()

        c_tok_b = c_out["h_tokens"].to(dtype=torch.float16).cpu()
        c_tok_b[ctx_mask[s:e, :c_max] == 0] = 0.0
        ctx_h_tokens[s:e, :c_max] = c_tok_b

    return {
        "recs": recs,
        "target_ids": target_ids,
        "target_mask": target_mask,
        "target_len": target_len,
        "target_h_sub": target_h_sub,
        "target_s_pool": target_s_pool,
        "target_z_god": target_z_god,
        "ctx_ids": ctx_ids,
        "ctx_mask": ctx_mask,
        "ctx_len": ctx_len,
        "ctx_h_tokens": ctx_h_tokens,
    }


def compute_train_whitening(train_cache: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    valid_h = train_cache["target_h_sub"][train_cache["target_mask"] > 0]
    sub_mean = valid_h.mean(dim=0)
    sub_std = valid_h.std(dim=0, unbiased=False).clamp(min=1e-4)

    s_pool = train_cache["target_s_pool"]
    s_mean = s_pool.mean(dim=0)
    s_std = s_pool.std(dim=0, unbiased=False).clamp(min=1e-4)

    z_god = train_cache["target_z_god"]
    g_mean = z_god.mean(dim=0)
    g_std = z_god.std(dim=0, unbiased=False).clamp(min=1e-4)

    return {
        "sub_mean": sub_mean,
        "sub_std": sub_std,
        "s_mean": s_mean,
        "s_std": s_std,
        "g_mean": g_mean,
        "g_std": g_std,
    }


# ---------------------------------------------------------------------------
# Training & Evaluation: Exp 1 (ContinuousToTextTranslator32D)
# ---------------------------------------------------------------------------

def train_translator_32d(
    translator: ContinuousToTextTranslator32D,
    train_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    translator.to(device)
    translator.set_sub_std(stats["sub_std"])
    translator.train()

    optimizer = torch.optim.AdamW(translator.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=1e-4)

    n = train_cache["target_ids"].size(0)
    sub_std_dev = stats["sub_std"].to(device)
    last_loss = 0.0
    last_tok_acc = 0.0

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,))
        x_phys = train_cache["target_h_sub"][idx].to(device)
        t_ids = train_cache["target_ids"][idx].to(device)
        t_mask = train_cache["target_mask"][idx].to(device)

        # Clean noiseless center on valid tokens; tiny 0.03*sub_std jitter only on PAD slots
        pad_jitter = 0.03 * sub_std_dev * torch.randn_like(x_phys)
        x_in = torch.where(t_mask.unsqueeze(-1) > 0, x_phys, pad_jitter)

        vocab_logits, valid_logits = translator(x_in, apply_neighbor_jitter=True)

        valid_bool = t_mask > 0
        loss_tok = F.cross_entropy(vocab_logits[valid_bool], t_ids[valid_bool])
        loss_valid = F.cross_entropy(valid_logits.view(-1, 2), t_mask.long().view(-1))
        loss = loss_tok + 0.5 * loss_valid

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        last_loss = float(loss.item())
        if step % 300 == 0 or step == steps:
            with torch.no_grad():
                last_tok_acc = float((vocab_logits[valid_bool].argmax(-1) == t_ids[valid_bool]).float().mean().item())
            print(
                f"[Exp1 Translator] step {step:4d}/{steps} | loss={last_loss:.4f} "
                f"(tok={float(loss_tok):.4f}, valid={float(loss_valid):.4f}) | train_acc={last_tok_acc:.4f}",
                flush=True,
            )

    translator.eval()
    for p in translator.parameters():
        p.requires_grad_(False)
    return {"final_loss": last_loss, "final_train_tok_acc": last_tok_acc}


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
    n = val_cache["target_ids"].size(0)
    sub_std_dev = stats["sub_std"].to(device)
    t_len = val_cache["target_len"]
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
            x_phys = val_cache["target_h_sub"][s:e].to(device)
            t_ids = val_cache["target_ids"][s:e].to(device)
            t_mask = val_cache["target_mask"][s:e].to(device)

            if sigma > 0.0:
                noise = torch.randn(x_phys.shape, generator=gen, dtype=torch.float32).to(device)
                x_in = x_phys + sigma * sub_std_dev * noise
            else:
                x_in = x_phys

            vocab_logits, valid_logits = translator(x_in, apply_neighbor_jitter=False)
            preds = vocab_logits.argmax(dim=-1)
            v_preds = valid_logits.argmax(dim=-1)

            v_bool = t_mask > 0
            p_bool = ~v_bool
            correct = preds == t_ids

            tot_c += int(correct[v_bool].sum().item())
            tot_n += int(v_bool.sum().item())

            sh_mask = v_bool & is_short[s:e].to(device).unsqueeze(1)
            lg_mask = v_bool & is_long[s:e].to(device).unsqueeze(1)
            sh_c += int(correct[sh_mask].sum().item())
            sh_n += int(sh_mask.sum().item())
            lg_c += int(correct[lg_mask].sum().item())
            lg_n += int(lg_mask.sum().item())

            v_label = t_mask.long()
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
# Training: Exp 2/3 (BrocaSequenceFlowLeftBrain + ClauseLengthPredictor)
# ---------------------------------------------------------------------------

def train_broca_flow(
    flow_model: BrocaSequenceFlowLeftBrain,
    length_predictor: ClauseLengthPredictor,
    train_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    logit_scale: float,
    steps: int,
    batch_size: int,
    max_target_len: int,
    device: torch.device,
) -> Dict[str, float]:
    flow_model.to(device).train()
    length_predictor.to(device).train()

    params = list(flow_model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-2, betas=(0.9, 0.99))
    warmup = min(200, max(steps // 10, 1))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    amp_ctx, amp_dtype = get_amp_context(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    n = train_cache["target_ids"].size(0)
    s_mean = stats["s_mean"].to(device)
    s_std = stats["s_std"].to(device)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    scale_clamped = float(min(max(logit_scale, 1.0), 60.0))

    last_metrics = {}
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,))
        t_len_b = train_cache["target_len"][idx].to(device)
        l_batch_cap = min(max_target_len, int((t_len_b + 6).max().item()))

        x1_phys = train_cache["target_h_sub"][idx, :l_batch_cap].to(device)
        t_mask = train_cache["target_mask"][idx, :l_batch_cap].to(device)
        t_ids = train_cache["target_ids"][idx, :l_batch_cap].to(device)

        s_pool_wht = (train_cache["target_s_pool"][idx].to(device) - s_mean) / s_std
        z_god_wht = (train_cache["target_z_god"][idx].to(device) - g_mean) / g_std

        c_max = max(int(train_cache["ctx_len"][idx].max().item()), 1)
        ctx_h = train_cache["ctx_h_tokens"][idx, :c_max].to(device)
        ctx_m = train_cache["ctx_mask"][idx, :c_max].to(device)

        b_cur = x1_phys.size(0)
        pos = torch.arange(l_batch_cap, device=device).unsqueeze(0).expand(b_cur, l_batch_cap)
        canvas_bool = pos < torch.clamp(t_len_b.unsqueeze(1) + 6, max=l_batch_cap)
        canvas_mask = canvas_bool.float()
        rel_pos = pos.float() / (t_len_b.unsqueeze(1).float() - 1.0).clamp(min=1.0)

        x_1 = flow_model.whiten_sub(x1_phys)
        x_0 = torch.randn_like(x_1)
        t = torch.rand(b_cur, dtype=torch.float32, device=device)
        x_t = (1.0 - t[:, None, None]) * x_0 + t[:, None, None] * x_1

        # Self-conditioning on exactly ~50% of batch samples
        use_sc = torch.rand(b_cur, device=device) < 0.5
        x1_sc = torch.zeros_like(x_1)
        sc_flag = use_sc.float().view(b_cur, 1, 1)
        if bool(use_sc.any()):
            with torch.no_grad(), amp_ctx:
                sc_pred, _, _ = flow_model(
                    x_t=x_t[use_sc],
                    t=t[use_sc],
                    s_pool_wht=s_pool_wht[use_sc],
                    z_god_wht=z_god_wht[use_sc],
                    ctx_tokens=ctx_h[use_sc],
                    ctx_mask=ctx_m[use_sc],
                    canvas_mask=canvas_mask[use_sc],
                    rel_pos=rel_pos[use_sc],
                    x1_sc=None,
                    sc_flag=None,
                )
            x1_sc[use_sc] = sc_pred.float().detach()

        with amp_ctx:
            x1_pred, valid_logits, aux = flow_model(
                x_t=x_t,
                t=t,
                s_pool_wht=s_pool_wht,
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_h,
                ctx_mask=ctx_m,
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
            mse_slot = ((x1_p - x_1) ** 2).mean(dim=-1)
            w_slot = torch.where(t_mask > 0, torch.ones_like(t_mask), 0.15 * canvas_mask)
            loss_x1 = (mse_slot * w_slot).sum() / w_slot.sum().clamp(min=1.0)

            adj_mask = (t_mask[:, :-1] > 0) & (t_mask[:, 1:] > 0)
            if bool(adj_mask.any()):
                dx_pred = x1_p[:, 1:] - x1_p[:, :-1]
                dx_true = x_1[:, 1:] - x_1[:, :-1]
                loss_adj = (
                    ((dx_pred - dx_true) ** 2).mean(dim=-1) * adj_mask.float()
                ).sum() / adj_mask.float().sum().clamp(min=1.0)
            else:
                loss_adj = x1_p.sum() * 0.0

            valid_bool = t_mask > 0
            h_phys_valid = aux["h_phys"].float()[valid_bool]
            sims_final = torch.matmul(
                F.normalize(h_phys_valid, p=2, dim=-1, eps=1e-6),
                flow_model.proto_unit.float().t(),
            )
            loss_aux_ce = F.cross_entropy(sims_final * scale_clamped, t_ids[valid_bool])

            c_bool = canvas_mask > 0
            loss_gate = F.binary_cross_entropy_with_logits(
                valid_logits.float()[c_bool], t_mask[c_bool]
            )
            loss_len = F.smooth_l1_loss(pred_len.float(), t_len_b.float(), beta=2.0)

            loss = loss_x1 + 0.5 * loss_adj + 0.25 * loss_aux_ce + 0.5 * loss_gate + 0.1 * loss_len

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

        last_metrics = {
            "loss": float(loss.item()),
            "loss_x1": float(loss_x1.item()),
            "loss_adj": float(loss_adj.item()),
            "loss_aux_ce": float(loss_aux_ce.item()),
            "loss_gate": float(loss_gate.item()),
            "loss_len": float(loss_len.item()),
            "proto_gate_sig": float(torch.sigmoid(flow_model.proto_gate).item()),
        }
        if step % 500 == 0 or step == steps:
            print(
                f"[Exp2 Flow] step {step:4d}/{steps} | loss={last_metrics['loss']:.4f} "
                f"(x1={last_metrics['loss_x1']:.4f}, adj={last_metrics['loss_adj']:.4f}, "
                f"ce={last_metrics['loss_aux_ce']:.4f}, gate={last_metrics['loss_gate']:.4f}, "
                f"len={last_metrics['loss_len']:.3f}, pgate={last_metrics['proto_gate_sig']:.3f})",
                flush=True,
            )

    flow_model.eval()
    length_predictor.eval()
    return last_metrics


# ---------------------------------------------------------------------------
# Evaluation Helpers: Text Metrics & RoundTripCos
# ---------------------------------------------------------------------------

def non_stutter_rate(text: str) -> float:
    if len(text) < 2:
        return 1.0
    repeats = sum(1 for i in range(1, len(text)) if text[i] == text[i - 1])
    return 1.0 - (repeats / float(len(text) - 1))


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
    pad_id = tokenizer.pad_token_id
    amp_ctx, _ = get_amp_context(device)
    s_out = torch.zeros((n, encoder.d_model), dtype=torch.float32)
    g_out = torch.zeros((n, encoder.z_dim), dtype=torch.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        seq_list = [tokenizer.encode(txt, add_special_tokens=True)[:max_target_len] for txt in texts[s:e]]
        l_max = max(len(x) for x in seq_list)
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
    s_mean, s_std = stats["s_mean"], stats["s_std"]
    g_mean, g_std = stats["g_mean"], stats["g_std"]
    return {
        "s_raw": F.cosine_similarity(gen_s, gt_s, dim=-1),
        "s_wht": F.cosine_similarity((gen_s - s_mean) / s_std, (gt_s - s_mean) / s_std, dim=-1),
        "g_raw": F.cosine_similarity(gen_g, gt_g, dim=-1),
        "g_wht": F.cosine_similarity((gen_g - g_mean) / g_std, (gt_g - g_mean) / g_std, dim=-1),
    }


@torch.no_grad()
def evaluate_exp2_unseen_val(
    flow_model: BrocaSequenceFlowLeftBrain,
    length_predictor: ClauseLengthPredictor,
    translator: ContinuousToTextTranslator32D,
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    ode_steps: int,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    n = val_cache["target_ids"].size(0)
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

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        t_len_b = val_cache["target_len"][s:e].to(device)
        t_ids_b = val_cache["target_ids"][s:e]
        s_pool_wht = (val_cache["target_s_pool"][s:e].to(device) - s_mean) / s_std
        z_god_wht = (val_cache["target_z_god"][s:e].to(device) - g_mean) / g_std

        c_max = max(int(val_cache["ctx_len"][s:e].max().item()), 1)
        ctx_h = val_cache["ctx_h_tokens"][s:e, :c_max].to(device)
        ctx_m = val_cache["ctx_mask"][s:e, :c_max].to(device)

        gen_p = torch.Generator(device=device).manual_seed(seed + 1000 + s)
        out_pred = flow_model.sample(
            s_pool_wht=s_pool_wht,
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_h,
            ctx_mask=ctx_m,
            ode_steps=ode_steps,
            use_true_len=False,
            length_predictor=length_predictor,
            translator=translator,
            tokenizer=tokenizer,
            max_target_len=max_target_len,
            generator=gen_p,
        )

        gen_o = torch.Generator(device=device).manual_seed(seed + 1000 + s)
        out_oracle = flow_model.sample(
            s_pool_wht=s_pool_wht,
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_h,
            ctx_mask=ctx_m,
            ode_steps=ode_steps,
            use_true_len=True,
            true_len=t_len_b,
            length_predictor=length_predictor,
            translator=translator,
            tokenizer=tokenizer,
            max_target_len=max_target_len,
            generator=gen_o,
        )

        p_len_cpu = out_pred["pred_len"].cpu().tolist()
        for local_i in range(e - s):
            idx = s + local_i
            gt_len_i = int(val_cache["target_len"][idx].item())
            gt_seq = t_ids_b[local_i, :gt_len_i].tolist()

            pred_texts[idx] = out_pred["gen_texts"][local_i]
            oracle_texts[idx] = out_oracle["gen_texts"][local_i]
            pred_id_seqs[idx] = out_pred["gen_id_seqs"][local_i]
            oracle_id_seqs[idx] = out_oracle["gen_id_seqs"][local_i]
            pred_confs[idx] = float(out_pred["gen_confs"][local_i])
            pred_lens_raw[idx] = float(p_len_cpu[local_i])
            gen_lens_pred[idx] = len(pred_id_seqs[idx])

            pred_char_acc_list[idx] = aligned_content_acc(pred_id_seqs[idx], gt_seq, tokenizer)
            # Oracle-len: direct slot-wise comparison over GT positions
            o_full = out_oracle["pred_ids_full"][local_i, :gt_len_i].cpu().tolist()
            oracle_tok_acc_list[idx] = sum(1 for a, b in zip(o_full, gt_seq) if a == b) / max(gt_len_i, 1)
            oracle_char_acc_list[idx] = aligned_content_acc(o_full, gt_seq, tokenizer)

    gen_s_pred, gen_g_pred = reencode_texts(
        pred_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    gen_s_ora, gen_g_ora = reencode_texts(
        oracle_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    rt_pred = compute_round_trip_metrics(
        gen_s_pred, gen_g_pred, val_cache["target_s_pool"], val_cache["target_z_god"], stats
    )
    rt_ora = compute_round_trip_metrics(
        gen_s_ora, gen_g_ora, val_cache["target_s_pool"], val_cache["target_z_god"], stats
    )

    true_lens = val_cache["target_len"].tolist()
    recs = val_cache["recs"]

    def _summarize(indices: List[int]) -> Dict[str, Any]:
        m = max(len(indices), 1)
        gt_ns = [non_stutter_rate(recs[i]["target_text"]) for i in indices]
        gen_ns = [non_stutter_rate(pred_texts[i]) for i in indices]
        return {
            "n": len(indices),
            "char_acc_oracle_len": sum(oracle_char_acc_list[i] for i in indices) / m,
            "token_acc_oracle_len": sum(oracle_tok_acc_list[i] for i in indices) / m,
            "char_acc_pred_len": sum(pred_char_acc_list[i] for i in indices) / m,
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
        }

    all_idx = list(range(n))
    short_idx = [i for i in all_idx if true_lens[i] <= 32]
    long_idx = [i for i in all_idx if 33 <= true_lens[i] <= 88]

    def _pick_examples(indices: List[int], k: int = 8) -> List[Dict[str, Any]]:
        code_idx = [i for i in indices if recs[i].get("domain") == "code"]
        gen_idx = [i for i in indices if recs[i].get("domain") != "code"]
        chosen: List[int] = []
        if code_idx:
            chosen.extend(code_idx[: min(3, len(code_idx))])
        for i in gen_idx:
            if len(chosen) >= k:
                break
            chosen.append(i)
        for i in indices:
            if len(chosen) >= k:
                break
            if i not in chosen:
                chosen.append(i)
        out_ex = []
        for i in chosen[:k]:
            out_ex.append(
                {
                    "doc_id": recs[i]["doc_id"],
                    "domain": recs[i]["domain"],
                    "true_len": true_lens[i],
                    "pred_len": round(pred_lens_raw[i], 1),
                    "gen_len": gen_lens_pred[i],
                    "ctx_text": recs[i]["ctx_text"],
                    "target_text": recs[i]["target_text"],
                    "gen_text_pred_len": pred_texts[i],
                    "gen_text_oracle_len": oracle_texts[i],
                    "round_trip_cos_s_wht": round(float(rt_pred["s_wht"][i].item()), 4),
                    "round_trip_cos_z_wht": round(float(rt_pred["g_wht"][i].item()), 4),
                    "translator_conf": round(pred_confs[i], 4),
                }
            )
        return out_ex

    return {
        "overall": _summarize(all_idx),
        "exp2a_short": _summarize(short_idx),
        "exp2b_long": _summarize(long_idx),
        "examples_short": _pick_examples(short_idx, 8),
        "examples_long": _pick_examples(long_idx, 8),
    }


# ---------------------------------------------------------------------------
# Exp 3: Semantic Cavity Perturbation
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
    flow_model: BrocaSequenceFlowLeftBrain,
    length_predictor: ClauseLengthPredictor,
    translator: ContinuousToTextTranslator32D,
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    ode_steps: int,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    n_items: int = 200,
) -> Dict[str, Any]:
    n = min(n_items, val_cache["target_ids"].size(0))
    s_mean = stats["s_mean"].to(device)
    s_std = stats["s_std"].to(device)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)

    alphas = [1.0, 0.85, 0.70, 0.55]
    noise_gen = torch.Generator(device="cpu").manual_seed(seed + 303)
    eps_s_all = torch.randn((n, encoder.d_model), generator=noise_gen, dtype=torch.float32).to(device)
    eps_g_all = torch.randn((n, encoder.z_dim), generator=noise_gen, dtype=torch.float32).to(device)

    clean_s_wht = (val_cache["target_s_pool"][:n].to(device) - s_mean) / s_std
    clean_g_wht = (val_cache["target_z_god"][:n].to(device) - g_mean) / g_std
    gt_s_raw = val_cache["target_s_pool"][:n]
    gt_g_raw = val_cache["target_z_god"][:n]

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
            ctx_h = val_cache["ctx_h_tokens"][s:e, :c_max].to(device)
            ctx_m = val_cache["ctx_mask"][s:e, :c_max].to(device)

            gen_ode = torch.Generator(device=device).manual_seed(seed + 404 + s)
            out = flow_model.sample(
                s_pool_wht=s_pert[s:e],
                z_god_wht=g_pert[s:e],
                ctx_tokens=ctx_h,
                ctx_mask=ctx_m,
                ode_steps=ode_steps,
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
        key = f"{alpha:.2f}"
        alpha_metrics[key] = {
            "alpha": alpha,
            "n": n,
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
        rec = val_cache["recs"][i]
        qual_samples.append(
            {
                "doc_id": rec["doc_id"],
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

    return {"by_alpha": alpha_metrics, "qualitative_samples": qual_samples}


# ---------------------------------------------------------------------------
# Exp 4: L1 Multi-Scene Semantic Head Probe (992-D Complement)
# ---------------------------------------------------------------------------

class L1SceneHead(nn.Module):
    def __init__(self, in_dim: int = 1024, proj_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim, proj_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x.float(), p=2, dim=-1, eps=1e-8)
        out = self.proj(self.drop(x_norm))
        return F.normalize(out, p=2, dim=-1, eps=1e-8)


@torch.no_grad()
def _encode_text_list(
    texts: List[str],
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    device: torch.device,
    max_len: int = 192,
    batch_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = len(texts)
    pad_id = tokenizer.pad_token_id
    amp_ctx, _ = get_amp_context(device)
    s_all = torch.zeros((n, encoder.d_model), dtype=torch.float32)
    g_all = torch.zeros((n, encoder.z_dim), dtype=torch.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        seqs = [tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in texts[s:e]]
        l_max = max(len(x) for x in seqs)
        ids = torch.full((e - s, l_max), pad_id, dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        ids_d = ids.to(device)
        mask_d = (ids_d != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(ids_d, attention_mask=mask_d, return_hidden=False)
        s_all[s:e] = out["s_pool"].float().cpu()
        g_all[s:e] = out["z_god"].float().cpu()
    return s_all, g_all


def _retrieval_metrics(q_emb: torch.Tensor, p_emb: torch.Tensor) -> Dict[str, float]:
    qn = F.normalize(q_emb.float(), p=2, dim=-1, eps=1e-8)
    pn = F.normalize(p_emb.float(), p=2, dim=-1, eps=1e-8)
    sim = torch.matmul(qn, pn.t())
    diag = sim.diagonal().unsqueeze(1)
    ranks = (sim > diag).sum(dim=1) + 1
    top1 = float((ranks == 1).float().mean().item())
    mrr = float((1.0 / ranks.float()).mean().item())
    return {"top1": top1, "mrr": mrr}


def _train_l1_head_and_eval(
    q_tr: torch.Tensor,
    p_tr: torch.Tensor,
    q_va: torch.Tensor,
    p_va: torch.Tensor,
    device: torch.device,
    seed: int,
    steps: int = 250,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    head = L1SceneHead(in_dim=q_tr.size(-1), proj_dim=256, dropout=0.2).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.05)

    q_tr_d, p_tr_d = q_tr.to(device), p_tr.to(device)
    q_va_d, p_va_d = q_va.to(device), p_va.to(device)
    labels = torch.arange(q_tr_d.size(0), device=device)
    temp = 0.07

    head.train()
    for _ in range(steps):
        qh = head(q_tr_d)
        ph = head(p_tr_d)
        logits = torch.matmul(qh, ph.t()) / temp
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        qv = head(q_va_d)
        pv = head(p_va_d)
        metrics = _retrieval_metrics(qv.cpu(), pv.cpu())
        logits_va = torch.matmul(qv, pv.t()) / temp
        va_labels = torch.arange(qv.size(0), device=device)
        metrics["val_infonce"] = float(
            (0.5 * (F.cross_entropy(logits_va, va_labels) + F.cross_entropy(logits_va.t(), va_labels))).item()
        )
    return metrics


def evaluate_exp4_scene_probe(
    scene_recs: List[dict],
    encoder: TinyCharEncoderCUDA,
    tokenizer: CharTokenizer,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    w_sub = encoder.char_subspace_proj.weight.detach().float().cpu()  # [32, 1024]

    def _complement(s_vec: torch.Tensor) -> torch.Tensor:
        return s_vec - torch.matmul(torch.matmul(s_vec, w_sub.t()), w_sub)

    scenes = sorted({r["scene"] for r in scene_recs})
    results: Dict[str, Any] = {"scenes": {}}

    for s_idx, scene in enumerate(scenes):
        tr = [r for r in scene_recs if r["scene"] == scene and r["probe_split"] == "train"]
        va = [r for r in scene_recs if r["scene"] == scene and r["probe_split"] == "val"]

        q_s_tr, q_g_tr = _encode_text_list([r["query_text"] for r in tr], encoder, tokenizer, device)
        p_s_tr, p_g_tr = _encode_text_list([r["pos_text"] for r in tr], encoder, tokenizer, device)
        q_s_va, q_g_va = _encode_text_list([r["query_text"] for r in va], encoder, tokenizer, device)
        p_s_va, p_g_va = _encode_text_list([r["pos_text"] for r in va], encoder, tokenizer, device)

        q_perp_tr, p_perp_tr = _complement(q_s_tr), _complement(p_s_tr)
        q_perp_va, p_perp_va = _complement(q_s_va), _complement(p_s_va)

        # Sanity check: verify 32-D character projection energy removed cleanly
        rem_proj_norm = float(torch.matmul(q_perp_va, w_sub.t()).norm(dim=-1).mean().item())

        raw_z_god = _retrieval_metrics(q_g_va, p_g_va)
        raw_s_pool = _retrieval_metrics(q_s_va, p_s_va)
        l1_s_pool = _train_l1_head_and_eval(q_s_tr, p_s_tr, q_s_va, p_s_va, device, seed + 500 + s_idx * 10)
        l1_s_perp = _train_l1_head_and_eval(
            q_perp_tr, p_perp_tr, q_perp_va, p_perp_va, device, seed + 501 + s_idx * 10
        )

        results["scenes"][scene] = {
            "n_train": len(tr),
            "n_val": len(va),
            "s_perp_residual_32d_norm": rem_proj_norm,
            "raw_z_god": raw_z_god,
            "raw_s_pool": raw_s_pool,
            "l1_head_s_pool": l1_s_pool,
            "l1_head_s_perp_992d": l1_s_perp,
        }

    methods = ["raw_z_god", "raw_s_pool", "l1_head_s_pool", "l1_head_s_perp_992d"]
    macro: Dict[str, Dict[str, float]] = {}
    for m in methods:
        macro[m] = {
            "top1": sum(results["scenes"][sc][m]["top1"] for sc in scenes) / max(len(scenes), 1),
            "mrr": sum(results["scenes"][sc][m]["mrr"] for sc in scenes) / max(len(scenes), 1),
        }
    results["macro_avg"] = macro
    return results


# ---------------------------------------------------------------------------
# Markdown Report Formatting
# ---------------------------------------------------------------------------

def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = report["meta"]
    lines.append("# Plan B Verification Report: 32-D Translator & BrocaSequenceFlowLeftBrain")
    lines.append("")
    lines.append(
        f"- **Checkpoint**: `{meta['source_ckpt']}` | **Device**: `{meta['device']}` | "
        f"**Seed**: `{meta['seed']}` | **Total Time**: `{meta['timings_sec']['total']:.1f}s`"
    )
    lines.append(
        f"- **Counts**: Train `{meta['counts']['train']}`, Val `{meta['counts']['val']}` "
        f"(Short `{meta['counts']['val_short']}`, Long `{meta['counts']['val_long']}`), "
        f"Scene Probe `{meta['counts']['scene_probe']}`"
    )
    lines.append(
        f"- **Hyperparams**: `trans_steps={meta['trans_steps']}`, `flow_steps={meta['flow_steps']}`, "
        f"`batch_size={meta['batch_size']}`, `ode_steps={meta['ode_steps']}`, "
        f"`max_target_len={meta['max_target_len']}`, `max_ctx_len={meta['max_ctx_len']}`"
    )
    lines.append("")

    # Exp 1
    lines.append("## Exp 1: ContinuousToTextTranslator32D (Val Noise Robustness Sweep)")
    lines.append("")
    lines.append("| Additive Whitened Noise `sigma` | Token Acc (Overall) | Token Acc (Short L<=32) | Token Acc (Long 33<=L<=88) | Valid/PAD Acc |")
    lines.append("|---:|---:|---:|---:|---:|")
    for k, row in report["exp1_translator_32d"]["noise_sweep"].items():
        lines.append(
            f"| `{k}` | {row['token_acc_overall']*100:.2f}% | {row['token_acc_short']*100:.2f}% | "
            f"{row['token_acc_long']*100:.2f}% | {row['valid_pad_acc']*100:.2f}% |"
        )
    lines.append("")

    # Exp 2
    lines.append("## Exp 2: BrocaSequenceFlowLeftBrain Unseen Val Generation (2a Short vs 2b Long)")
    lines.append("")
    lines.append("| Bucket | N | CharAcc (Oracle Len) | CharAcc (Pred Len) | Len MAE (Pred) | `pct_gt_32_tokens` | RoundTripCos `s_pool` (raw/wht) | RoundTripCos `z_god` (raw/wht) | NonStutterRate (Gen/GT) | Mean Conf |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, key in [("Exp 2a Short (L<=32)", "exp2a_short"), ("Exp 2b Long (33<=L<=88)", "exp2b_long"), ("Overall Val", "overall")]:
        r = report["exp2_flow_val"][key]
        lines.append(
            f"| {label} | {r['n']} | {r['char_acc_oracle_len']*100:.2f}% | {r['char_acc_pred_len']*100:.2f}% | "
            f"{r['length_mae_pred']:.2f} | {r['pct_gt_32_tokens']*100:.1f}% | "
            f"{r['round_trip_cos_s_pool_raw']:.3f} / {r['round_trip_cos_s_pool_wht']:.3f} | "
            f"{r['round_trip_cos_z_god_raw']:.3f} / {r['round_trip_cos_z_god_wht']:.3f} | "
            f"{r['non_stutter_rate']*100:.1f}% / {r['gt_non_stutter_rate']*100:.1f}% | {r['translator_mean_conf']:.3f} |"
        )
    lines.append("")

    for title, ex_key in [("### Exp 2a Short Qualitative Samples (8)", "examples_short"), ("### Exp 2b Long Qualitative Samples (8)", "examples_long")]:
        lines.append(title)
        lines.append("")
        for idx, ex in enumerate(report["exp2_flow_val"][ex_key], 1):
            lines.append(
                f"{idx}. **`{ex['doc_id']}` ({ex['domain']}, L_gt={ex['true_len']}, L_pred={ex['pred_len']}, L_gen={ex['gen_len']}, RT_s_wht={ex['round_trip_cos_s_wht']:.3f}, conf={ex['translator_conf']:.3f})**"
            )
            lines.append(f"   - **Ctx**: {ex['ctx_text']}")
            lines.append(f"   - **GT**: {ex['target_text']}")
            lines.append(f"   - **PredLen Gen**: {ex['gen_text_pred_len']}")
            lines.append(f"   - **OracleLen Gen**: {ex['gen_text_oracle_len']}")
        lines.append("")

    # Exp 3
    lines.append("## Exp 3: Semantic Cavity Perturbation (First 200 Val Items)")
    lines.append("")
    lines.append("| Alpha | RoundTripCos `s_pool` (raw/wht vs clean GT) | RoundTripCos `z_god` (raw/wht vs clean GT) | Mean Conf | NonStutterRate | Mean Gen Len |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for k, r in report["exp3_cavity_perturbation"]["by_alpha"].items():
        lines.append(
            f"| `{k}` | {r['round_trip_cos_s_pool_raw']:.3f} / {r['round_trip_cos_s_pool_wht']:.3f} | "
            f"{r['round_trip_cos_z_god_raw']:.3f} / {r['round_trip_cos_z_god_wht']:.3f} | "
            f"{r['translator_mean_conf']:.3f} | {r['non_stutter_rate']*100:.1f}% | {r['mean_gen_len']:.1f} |"
        )
    lines.append("")
    lines.append("### Exp 3 Qualitative Before/After Samples (6)")
    lines.append("")
    for idx, ex in enumerate(report["exp3_cavity_perturbation"]["qualitative_samples"], 1):
        lines.append(f"{idx}. **`{ex['doc_id']}`**")
        lines.append(f"   - **Ctx**: {ex['ctx_text']}")
        lines.append(f"   - **GT**: {ex['target_text']}")
        for a_k, d in ex["by_alpha"].items():
            lines.append(f"   - **alpha={a_k}** (RT_s_wht={d['round_trip_cos_s_wht']:.3f}): {d['gen_text']}")
    lines.append("")

    # Exp 4
    lines.append("## Exp 4: L1 Multi-Scene Semantic Head Probe (80-Way Retrieval)")
    lines.append("")
    lines.append("| Scene | `raw z_god` (Top-1 / MRR) | `raw s_pool` (Top-1 / MRR) | `L1 head (s_pool)` (Top-1 / MRR) | `L1 head (992-D comp)` (Top-1 / MRR) |")
    lines.append("|---|---:|---:|---:|---:|")
    for sc, row in report["exp4_l1_scene_probe"]["scenes"].items():
        lines.append(
            f"| `{sc}` | {row['raw_z_god']['top1']*100:.1f}% / {row['raw_z_god']['mrr']:.3f} | "
            f"{row['raw_s_pool']['top1']*100:.1f}% / {row['raw_s_pool']['mrr']:.3f} | "
            f"{row['l1_head_s_pool']['top1']*100:.1f}% / {row['l1_head_s_pool']['mrr']:.3f} | "
            f"{row['l1_head_s_perp_992d']['top1']*100:.1f}% / {row['l1_head_s_perp_992d']['mrr']:.3f} |"
        )
    m = report["exp4_l1_scene_probe"]["macro_avg"]
    lines.append(
        f"| **Macro Avg** | {m['raw_z_god']['top1']*100:.1f}% / {m['raw_z_god']['mrr']:.3f} | "
        f"{m['raw_s_pool']['top1']*100:.1f}% / {m['raw_s_pool']['mrr']:.3f} | "
        f"{m['l1_head_s_pool']['top1']*100:.1f}% / {m['l1_head_s_pool']['mrr']:.3f} | "
        f"{m['l1_head_s_perp_992d']['top1']*100:.1f}% / {m['l1_head_s_perp_992d']['mrr']:.3f} |"
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify Plan B 32-D Translator & BrocaSequenceFlowLeftBrain")
    p.add_argument("--bundle_dir", type=str, default=DEFAULT_BUNDLE_DIR)
    p.add_argument("--out_json", type=str, default=None)
    p.add_argument("--out_md", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--trans_steps", type=int, default=1500)
    p.add_argument("--flow_steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--ode_steps", type=int, default=12)
    p.add_argument("--max_target_len", type=int, default=96)
    p.add_argument("--max_ctx_len", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    out_json = args.out_json or os.path.join(args.bundle_dir, "planb_report.json")
    out_md = args.out_md or os.path.join(args.bundle_dir, "planb_report.md")

    t0 = time.time()
    print(f"Loading bundle from {args.bundle_dir} on device={device}...", flush=True)
    encoder, ckpt, tokenizer, splits = load_bundle(args.bundle_dir, device)

    t_enc_0 = time.time()
    train_cache = encode_records_split(
        splits["train"], encoder, tokenizer, device, args.max_target_len, args.max_ctx_len, args.batch_size
    )
    val_cache = encode_records_split(
        splits["val"], encoder, tokenizer, device, args.max_target_len, args.max_ctx_len, args.batch_size
    )
    stats = compute_train_whitening(train_cache)
    t_preencode = time.time() - t_enc_0
    print(
        f"Pre-encoded train={len(splits['train'])}, val={len(splits['val'])} in {t_preencode:.1f}s.",
        flush=True,
    )

    # Module 1: Translator32D
    t1 = time.time()
    translator = ContinuousToTextTranslator32D(
        d_sub=encoder.d_sub, hidden_dim=256, vocab_size=tokenizer.vocab_size
    )
    trans_train_stats = train_translator_32d(
        translator, train_cache, stats, args.trans_steps, args.batch_size, device
    )
    t_train_trans = time.time() - t1

    t1_eval = time.time()
    exp1_report = evaluate_translator_32d(
        translator, val_cache, stats, args.batch_size, device, args.seed
    )
    exp1_report["train_summary"] = trans_train_stats
    t_eval_exp1 = time.time() - t1_eval

    # Module 2: BrocaSequenceFlowLeftBrain + ClauseLengthPredictor
    ca_state = ckpt["char_anchor_head_state"]
    proto_unit = F.normalize(ca_state["char_prototypes"].float(), p=2, dim=-1)
    logit_scale = float(ca_state["logit_scale"].float().clamp(min=1.0, max=60.0).item())

    t2 = time.time()
    flow_model = BrocaSequenceFlowLeftBrain(
        proto_unit=proto_unit,
        sub_mean=stats["sub_mean"],
        sub_std=stats["sub_std"],
        vocab_size=tokenizer.vocab_size,
        d_sub=encoder.d_sub,
        d_model=encoder.d_model,
        z_dim=encoder.z_dim,
        d_flow=384,
        n_heads=6,
        n_layers=6,
        max_seq_len=max(128, args.max_target_len + 16),
        init_proto_temp=logit_scale,
    )
    length_predictor = ClauseLengthPredictor(
        d_model=encoder.d_model, z_dim=encoder.z_dim, hidden_dim=256
    )
    flow_train_stats = train_broca_flow(
        flow_model,
        length_predictor,
        train_cache,
        stats,
        logit_scale,
        args.flow_steps,
        args.batch_size,
        args.max_target_len,
        device,
    )
    t_train_flow = time.time() - t2

    t2_eval = time.time()
    exp2_report = evaluate_exp2_unseen_val(
        flow_model,
        length_predictor,
        translator,
        encoder,
        tokenizer,
        val_cache,
        stats,
        args.ode_steps,
        args.max_target_len,
        args.batch_size,
        device,
        args.seed,
    )
    t_eval_exp2 = time.time() - t2_eval

    t3_eval = time.time()
    exp3_report = evaluate_exp3_cavity_perturbation(
        flow_model,
        length_predictor,
        translator,
        encoder,
        tokenizer,
        val_cache,
        stats,
        args.ode_steps,
        args.max_target_len,
        args.batch_size,
        device,
        args.seed,
        n_items=200,
    )
    t_eval_exp3 = time.time() - t3_eval

    t4_eval = time.time()
    exp4_report = evaluate_exp4_scene_probe(
        splits["scene_probe"], encoder, tokenizer, device, args.seed
    )
    t_eval_exp4 = time.time() - t4_eval

    total_time = time.time() - t0
    val_lens = val_cache["target_len"]

    report = {
        "meta": {
            "source_ckpt": ckpt.get("source_ckpt", "unknown"),
            "device": str(device),
            "seed": args.seed,
            "trans_steps": args.trans_steps,
            "flow_steps": args.flow_steps,
            "batch_size": args.batch_size,
            "ode_steps": args.ode_steps,
            "max_target_len": args.max_target_len,
            "max_ctx_len": args.max_ctx_len,
            "counts": {
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "val_short": int((val_lens <= 32).sum().item()),
                "val_long": int(((val_lens >= 33) & (val_lens <= 88)).sum().item()),
                "scene_probe": len(splits["scene_probe"]),
            },
            "timings_sec": {
                "preencode": round(t_preencode, 2),
                "train_translator": round(t_train_trans, 2),
                "train_flow": round(t_train_flow, 2),
                "eval_exp1": round(t_eval_exp1, 2),
                "eval_exp2": round(t_eval_exp2, 2),
                "eval_exp3": round(t_eval_exp3, 2),
                "eval_exp4": round(t_eval_exp4, 2),
                "total": round(total_time, 2),
            },
        },
        "exp1_translator_32d": exp1_report,
        "exp2_flow_train_summary": flow_train_stats,
        "exp2_flow_val": exp2_report,
        "exp3_cavity_perturbation": exp3_report,
        "exp4_l1_scene_probe": exp4_report,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(report, fj, ensure_ascii=False, indent=2)
    md_text = render_markdown_report(report)
    with open(out_md, "w", encoding="utf-8") as fm:
        fm.write(md_text)

    print(f"\nCompleted Plan B verification in {total_time:.1f}s!", flush=True)
    print(f"  JSON report: {out_json}", flush=True)
    print(f"  MD   report: {out_md}", flush=True)


if __name__ == "__main__":
    main()
