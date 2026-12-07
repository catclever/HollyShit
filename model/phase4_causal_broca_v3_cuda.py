"""Phase 4 v3 C+ Causal Broca Flow Left Brain (32D Pure Subspace, CUDA/PyTorch).

Self-contained causal autoregressive latent flow decoder with:
- Lossless micro-chunking (`split_into_micro_chunks`)
- AdaLN + causal self-attention (with incremental KV-cache) + cross-attention (`CausalBrocaBlock`)
- Graveyard #036 compliant FP32 On-Policy Residual Refiner (`OnPolicyResidualRefiner32D`)
- Shifted prefix causal Broca left brain (`CausalBrocaFlowLeftBrainV3`)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_PRIMARY_DELIMS = set("。！？!?；;\n")
_SECONDARY_DELIMS = set("，,：:、")
_ASCII_DELIMS = set(" \t()[]{}/=+-")
_CLOSING_CHARS = set("”\"’')）】]』》")


def split_into_micro_chunks(
    text: str,
    target_chunk_chars: int = 20,
    max_chunk_chars: int = 24,
) -> List[str]:
    """Losslessly split text into bounded micro-chunks with punctuation priority.

    Guarantees:
      - "".join(chunks) == text
      - all(1 <= len(c) <= max_chunk_chars for c in chunks)
    """
    if not text:
        return []
    if max_chunk_chars < 1:
        raise ValueError(f"max_chunk_chars must be >= 1, got {max_chunk_chars}")
    if len(text) <= max_chunk_chars:
        return [text]

    _ = target_chunk_chars  # retained for API compatibility
    min_pos = min(8, max_chunk_chars // 2)
    chunks: List[str] = []
    pos = 0
    n = len(text)

    while pos < n:
        rem_len = n - pos
        if rem_len <= max_chunk_chars:
            chunks.append(text[pos:])
            break

        window = text[pos : pos + max_chunk_chars]
        split_len = 0

        # Priority 1: latest primary delimiter >= min_pos - 1
        for i in range(max_chunk_chars - 1, max(-1, min_pos - 2), -1):
            if window[i] in _PRIMARY_DELIMS:
                end = i + 1
                while end < max_chunk_chars and window[end] in _CLOSING_CHARS:
                    end += 1
                split_len = end
                break

        # Priority 2: latest secondary delimiter >= min_pos - 1
        if split_len == 0:
            for i in range(max_chunk_chars - 1, max(-1, min_pos - 2), -1):
                if window[i] in _SECONDARY_DELIMS:
                    end = i + 1
                    while end < max_chunk_chars and window[end] in _CLOSING_CHARS:
                        end += 1
                    split_len = end
                    break

        # Priority 3: latest ASCII space/delimiter >= max_chunk_chars // 2
        if split_len == 0:
            ascii_min = max_chunk_chars // 2
            for i in range(max_chunk_chars - 1, ascii_min - 1, -1):
                if window[i] in _ASCII_DELIMS:
                    split_len = i + 1
                    break

        # Priority 4: hard slice at max_chunk_chars
        if split_len == 0:
            split_len = max_chunk_chars

        chunks.append(text[pos : pos + split_len])
        pos += split_len

    # Rebalance tiny trailing chunk (len <= 2) when >= 2 chunks exist
    if len(chunks) >= 2 and len(chunks[-1]) <= 2:
        merged = chunks[-2] + chunks[-1]
        if len(merged) <= max_chunk_chars:
            chunks[-2] = merged
            chunks.pop()
        else:
            mid = max(1, len(merged) // 2)
            if len(merged) - mid > max_chunk_chars:
                mid = len(merged) - max_chunk_chars
            chunks[-2] = merged[:mid]
            chunks[-1] = merged[mid:]

    return chunks


class CausalBrocaBlock(nn.Module):
    """AdaLN-modulated causal self-attention (with KV-cache) + cross-attention + GELU FFN."""

    def __init__(
        self,
        d_flow: int = 512,
        n_heads: int = 8,
        ffn_mult: int = 4,
    ) -> None:
        super().__init__()
        if d_flow % n_heads != 0:
            raise ValueError(f"d_flow ({d_flow}) must be divisible by n_heads ({n_heads})")
        self.d_flow = d_flow
        self.n_heads = n_heads
        self.head_dim = d_flow // n_heads

        self.norm_sa = nn.LayerNorm(d_flow, elementwise_affine=False)
        self.sa_qkv = nn.Linear(d_flow, 3 * d_flow)
        self.sa_out = nn.Linear(d_flow, d_flow)

        self.norm_ca = nn.LayerNorm(d_flow)
        self.ca_q = nn.Linear(d_flow, d_flow)
        self.ca_kv = nn.Linear(d_flow, 2 * d_flow)
        self.ca_out = nn.Linear(d_flow, d_flow)

        self.norm_ffn = nn.LayerNorm(d_flow, elementwise_affine=False)
        ffn_hidden = d_flow * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_flow, ffn_hidden),
            nn.GELU(),
            nn.Linear(ffn_hidden, d_flow),
        )

        # AdaLN modulation: shift_sa, scale_sa, gate_sa, shift_ffn, scale_ffn, gate_ffn
        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_flow, 6 * d_flow),
        )
        # Small init keeps near-identity gating at step 0 while preserving gradient flow to cond_vec
        nn.init.normal_(self.adaln[-1].weight, std=1e-3)
        nn.init.zeros_(self.adaln[-1].bias)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_flow)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        kv_bank: torch.Tensor,
        kv_valid: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        mod = self.adaln(cond_vec).unsqueeze(1)  # (B, 1, 6*D)
        shift_sa, scale_sa, gate_sa, shift_ffn, scale_ffn, gate_ffn = mod.chunk(6, dim=-1)

        # 1. Strict causal self-attention with optional incremental KV-cache
        h_sa = self.norm_sa(x) * (1.0 + scale_sa) + shift_sa
        qkv = self.sa_qkv(h_sa)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        t_cur = q.size(2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        t_total = k.size(2)
        t_past = t_total - t_cur

        if past_kv is None and t_cur > 1:
            sa_attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif past_kv is not None and t_cur == 1:
            sa_attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif past_kv is not None and t_cur > 1:
            q_idx = torch.arange(t_cur, device=q.device).unsqueeze(1)
            k_idx = torch.arange(t_total, device=q.device).unsqueeze(0)
            causal_mask = k_idx <= (t_past + q_idx)
            sa_attn = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)
        else:
            sa_attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        x = x + (1.0 + gate_sa) * self.sa_out(self._merge_heads(sa_attn))

        # 2. Cross-attention to kv_bank with FP32 masked softmax
        h_ca = self.norm_ca(x)
        cq = self._split_heads(self.ca_q(h_ca))
        ck, cv = self.ca_kv(kv_bank).chunk(2, dim=-1)
        ck = self._split_heads(ck)
        cv = self._split_heads(cv)

        scores = torch.matmul(cq.float(), ck.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        invalid_mask = (~kv_valid.bool()).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, M_kv)
        scores = scores.masked_fill(invalid_mask, -1e9)
        ca_weights = F.softmax(scores, dim=-1).to(cv.dtype)
        ca_out = torch.matmul(ca_weights, cv)
        x = x + self.ca_out(self._merge_heads(ca_out))

        # 3. Pre-norm AdaLN-modulated residual GELU FFN
        h_ffn = self.norm_ffn(x) * (1.0 + scale_ffn) + shift_ffn
        x = x + (1.0 + gate_ffn) * self.ffn(h_ffn)

        new_kv = (k, v) if use_cache else None
        return x, new_kv


class OnPolicyResidualRefiner32D(nn.Module):
    """Graveyard #036 compliant FP32 On-Policy Euler Residual Refiner (32D)."""

    def __init__(
        self,
        d_sub: int = 32,
        d_flow: int = 512,
        hidden_dim: int = 256,
        c_proj_dim: int = 128,
        time_dim: int = 32,
        refiner_steps: int = 3,
    ) -> None:
        super().__init__()
        self.d_sub = d_sub
        self.time_dim = time_dim
        self.refiner_steps = refiner_steps

        self.c_proj = nn.Linear(d_flow, c_proj_dim)
        in_dim = d_sub + time_dim + c_proj_dim
        self.fc_in = nn.Linear(in_dim, hidden_dim)
        self.fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_sub)

        half_t = time_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_t, dtype=torch.float32) / max(1, half_t)
        )
        self.register_buffer("time_freqs", freqs, persistent=False)

    def _time_embed(self, tau: float, ref: torch.Tensor) -> torch.Tensor:
        angles = tau * self.time_freqs.to(device=ref.device, dtype=torch.float32) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (time_dim,)
        return emb.view(*([1] * (ref.ndim - 1)), -1).expand(*ref.shape[:-1], -1)

    def _velocity(self, x_s: torch.Tensor, tau: float, c_feat: torch.Tensor) -> torch.Tensor:
        t_emb = self._time_embed(tau, x_s)
        inp = torch.cat([x_s, t_emb, c_feat], dim=-1)
        h = F.silu(self.fc_in(inp))
        h = h + F.silu(self.fc_mid(h))
        return self.fc_out(h)

    def forward(
        self,
        mu_wht: torch.Tensor,
        c_states: torch.Tensor,
        sigma_prior: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[float, torch.Tensor, torch.Tensor]]]:
        mu_f32 = mu_wht.float()
        c_feat = self.c_proj(c_states.float())

        if sigma_prior > 0.0:
            if generator is not None:
                eps = torch.randn(
                    mu_f32.shape, dtype=torch.float32, device=mu_f32.device, generator=generator
                )
            else:
                eps = torch.randn_like(mu_f32)
            x = mu_f32 + float(sigma_prior) * eps
        else:
            x = mu_f32

        vel_traces: List[Tuple[float, torch.Tensor, torch.Tensor]] = []
        steps = self.refiner_steps
        dt = 1.0 / float(steps)
        for s in range(steps):
            tau = float(s) / float(steps)
            v = self._velocity(x, tau, c_feat)
            vel_traces.append((tau, x.detach(), v))
            x = x + dt * v

        return x, vel_traces


class CausalBrocaFlowLeftBrainV3(nn.Module):
    """Phase 4 v3 C+ Causal Autoregressive 32D Latent Flow Left Brain."""

    def __init__(
        self,
        d_sub: int = 32,
        d_z: int = 128,
        d_model: int = 256,
        d_flow: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_mult: int = 4,
        vocab_size: int = 8000,
        refiner_steps: int = 3,
        refiner_hidden: int = 256,
        d_macro: Optional[int] = None,
        d_ctx: Optional[int] = None,
        n_intent_tokens: int = 4,
        n_macro_tokens: int = 2,
        max_beats: int = 16,
        sub_mean: Optional[torch.Tensor] = None,
        sub_std: Optional[torch.Tensor] = None,
        tok_emb_unit: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.d_sub = int(d_sub)
        self.d_z = int(d_z)
        self.d_model = int(d_model)
        self.d_flow = int(d_flow)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.vocab_size = int(vocab_size)
        self.refiner_steps = int(refiner_steps)
        self.d_macro = int(d_macro if d_macro is not None else d_z)
        self.d_ctx = int(d_ctx if d_ctx is not None else d_model)
        self.n_intent_tokens = int(n_intent_tokens)
        self.n_macro_tokens = int(n_macro_tokens)
        self.max_beats = int(max_beats)

        # Subspace & normalized token embedding buffers
        mean_buf = (
            sub_mean.detach().float().clone()
            if sub_mean is not None
            else torch.zeros(self.d_sub, dtype=torch.float32)
        )
        std_buf = (
            sub_std.detach().float().clone()
            if sub_std is not None
            else torch.ones(self.d_sub, dtype=torch.float32)
        )
        if tok_emb_unit is not None:
            tok_buf = F.normalize(tok_emb_unit.detach().float(), dim=-1)
        else:
            tok_buf = F.normalize(torch.randn(self.vocab_size, self.d_model, dtype=torch.float32), dim=-1)

        half_d = self.d_flow // 2
        pos_freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_d, dtype=torch.float32) / max(1, half_d)
        )

        self.register_buffer("sub_mean", mean_buf)
        self.register_buffer("sub_std", std_buf)
        self.register_buffer("tok_emb_unit", tok_buf)
        self.register_buffer("pos_freqs", pos_freqs, persistent=False)

        # Shifted prefix input projections
        self.start_emb = nn.Parameter(torch.randn(self.d_flow) * 0.02)
        self.prev_tok_proj = nn.Linear(self.d_model, self.d_flow)
        self.prev_sub_proj = nn.Linear(self.d_sub, self.d_flow)

        # Conditioning projections (intent, macro + beat, ctx)
        self.intent_cond_proj = nn.Sequential(
            nn.Linear(self.d_z, self.d_flow),
            nn.SiLU(),
            nn.Linear(self.d_flow, self.d_flow),
        )
        self.intent_kv_proj = nn.Linear(self.d_z, self.n_intent_tokens * self.d_flow)

        self.macro_in_proj = nn.Linear(self.d_macro, self.d_flow)
        self.beat_emb = nn.Embedding(self.max_beats, self.d_flow)
        self.macro_cond_proj = nn.Linear(self.d_flow, self.d_flow)
        self.macro_kv_proj = nn.Linear(self.d_flow, self.n_macro_tokens * self.d_flow)

        self.ctx_proj = nn.Linear(self.d_ctx, self.d_flow)

        # Causal transformer backbone
        self.blocks = nn.ModuleList(
            [CausalBrocaBlock(d_flow=self.d_flow, n_heads=self.n_heads, ffn_mult=ffn_mult) for _ in range(self.n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_flow)

        # Output heads: prior mean, on-policy residual refiner, stop logit
        self.mu_head = nn.Linear(self.d_flow, self.d_sub)
        self.refiner = OnPolicyResidualRefiner32D(
            d_sub=self.d_sub,
            d_flow=self.d_flow,
            hidden_dim=refiner_hidden,
            refiner_steps=self.refiner_steps,
        )
        self.stop_head = nn.Linear(self.d_flow, 1)

    def set_subspace_stats(self, sub_mean: torch.Tensor, sub_std: torch.Tensor) -> None:
        self.sub_mean.copy_(sub_mean.detach().to(device=self.sub_mean.device, dtype=torch.float32))
        self.sub_std.copy_(sub_std.detach().to(device=self.sub_std.device, dtype=torch.float32))

    def set_tok_emb_unit(self, tok_emb: torch.Tensor) -> None:
        unit = F.normalize(tok_emb.detach().to(device=self.tok_emb_unit.device, dtype=torch.float32), dim=-1)
        self.tok_emb_unit.copy_(unit)

    def build_conditioning(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = z_chunk_wht.size(0)
        device = z_chunk_wht.device
        dtype = z_chunk_wht.dtype

        cond_vec = self.intent_cond_proj(z_chunk_wht)
        intent_kv = self.intent_kv_proj(z_chunk_wht).view(bsz, self.n_intent_tokens, self.d_flow)
        intent_valid = torch.ones((bsz, self.n_intent_tokens), dtype=torch.bool, device=device)

        kv_list = [intent_kv]
        valid_list = [intent_valid]

        if z_macro_wht is not None:
            if has_macro is None:
                has_macro_f = torch.ones((bsz, 1), device=device, dtype=dtype)
            else:
                has_macro_f = has_macro.to(device=device, dtype=dtype).view(bsz, 1)
            has_macro_b = has_macro_f.squeeze(-1) > 0.5

            if beat_idx is None:
                b_idx = torch.zeros(bsz, dtype=torch.long, device=device)
            else:
                b_idx = beat_idx.to(device=device, dtype=torch.long).clamp(0, self.max_beats - 1)

            macro_feat = self.macro_in_proj(z_macro_wht) + self.beat_emb(b_idx)
            cond_vec = cond_vec + has_macro_f * self.macro_cond_proj(macro_feat)
            macro_kv = self.macro_kv_proj(macro_feat).view(bsz, self.n_macro_tokens, self.d_flow)
            macro_kv = macro_kv * has_macro_f.unsqueeze(-1)
            macro_valid = has_macro_b.unsqueeze(1).expand(bsz, self.n_macro_tokens)
            kv_list.append(macro_kv)
            valid_list.append(macro_valid)

        if ctx_tokens is not None and ctx_tokens.size(1) > 0:
            ctx_kv = self.ctx_proj(ctx_tokens)
            if ctx_mask is None:
                c_valid = torch.ones((bsz, ctx_tokens.size(1)), dtype=torch.bool, device=device)
            else:
                c_valid = ctx_mask.to(device=device, dtype=torch.bool)
            kv_list.append(ctx_kv)
            valid_list.append(c_valid)

        kv_bank = torch.cat(kv_list, dim=1)
        kv_valid = torch.cat(valid_list, dim=1)
        return cond_vec, kv_bank, kv_valid

    def forward_causal_states(
        self,
        prev_ids: torch.Tensor,
        prev_x_wht: torch.Tensor,
        is_start_mask: torch.Tensor,
        pos_offset: int,
        cond_vec: torch.Tensor,
        kv_bank: torch.Tensor,
        kv_valid: torch.Tensor,
        past_kvs: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
        apply_reg: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        bsz, seq_len = prev_ids.shape
        dtype = prev_x_wht.dtype
        device = prev_x_wht.device

        tok_vec = F.embedding(
            prev_ids.clamp(0, self.vocab_size - 1),
            self.tok_emb_unit.to(device=device, dtype=dtype),
        )
        tok_h = self.prev_tok_proj(tok_vec)

        x_in = prev_x_wht
        if apply_reg:
            x_in = x_in + 0.05 * torch.randn_like(x_in)
            tok_h = F.dropout(tok_h, p=0.15, training=True)

        sub_h = self.prev_sub_proj(x_in)
        prefix_h = tok_h + sub_h
        start_h = self.start_emb.to(dtype=dtype).view(1, 1, self.d_flow).expand(bsz, seq_len, self.d_flow)
        h = torch.where(is_start_mask.bool().unsqueeze(-1), start_h, prefix_h)

        # Sinusoidal positional embedding on (pos_idx / 64.0)
        pos_idx = torch.arange(pos_offset, pos_offset + seq_len, device=device, dtype=torch.float32) / 64.0
        angles = pos_idx.unsqueeze(-1) * self.pos_freqs.to(device=device, dtype=torch.float32).unsqueeze(0)
        pos_emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).to(dtype=dtype).unsqueeze(0)
        h = h + pos_emb

        new_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None
        for idx, blk in enumerate(self.blocks):
            p_kv = past_kvs[idx] if past_kvs is not None else None
            h, n_kv = blk(h, cond_vec, kv_bank, kv_valid, past_kv=p_kv, use_cache=use_cache)
            if use_cache and new_kvs is not None and n_kv is not None:
                new_kvs.append(n_kv)

        c_states = self.final_norm(h)
        return c_states, new_kvs

    def crystallize(
        self,
        c_states: torch.Tensor,
        sigma_prior: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        c_f32 = c_states.float()
        mu_wht = self.mu_head(c_f32)
        x1_wht, vel_traces = self.refiner(mu_wht, c_f32, sigma_prior=sigma_prior, generator=generator)
        sub_std = self.sub_std.to(device=x1_wht.device, dtype=torch.float32).view(1, 1, -1)
        sub_mean = self.sub_mean.to(device=x1_wht.device, dtype=torch.float32).view(1, 1, -1)
        h_phys = x1_wht * sub_std + sub_mean
        stop_logit = self.stop_head(c_f32).squeeze(-1)
        return {
            "mu_wht": mu_wht,
            "x1_wht": x1_wht,
            "h_phys": h_phys,
            "stop_logit": stop_logit,
            "vel_traces": vel_traces,
        }

    def compute_loss(
        self,
        target_ids: torch.Tensor,
        target_h_sub: torch.Tensor,
        valid_mask: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        translator: nn.Module,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        sigma_prior: float = 0.20,
        stop_pos_weight: float = 3.0,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len = target_ids.shape
        device = target_ids.device

        valid_b = valid_mask.bool()
        valid_f = valid_b.float()
        denom = valid_f.sum().clamp_min(1.0)

        sub_mean = self.sub_mean.to(device=device, dtype=torch.float32).view(1, 1, -1)
        sub_std = self.sub_std.to(device=device, dtype=torch.float32).view(1, 1, -1).clamp_min(1e-6)
        target_h_f32 = target_h_sub.float()
        x1_gt_wht = (target_h_f32 - sub_mean) / sub_std

        prev_ids = torch.zeros_like(target_ids)
        prev_x_wht = torch.zeros_like(x1_gt_wht)
        if seq_len > 1:
            prev_ids[:, 1:] = target_ids[:, :-1]
            prev_x_wht[:, 1:] = x1_gt_wht[:, :-1]

        is_start_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        is_start_mask[:, 0] = True

        cond_vec, kv_bank, kv_valid = self.build_conditioning(
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
        )
        c_states, _ = self.forward_causal_states(
            prev_ids=prev_ids,
            prev_x_wht=prev_x_wht,
            is_start_mask=is_start_mask,
            pos_offset=0,
            cond_vec=cond_vec,
            kv_bank=kv_bank,
            kv_valid=kv_valid,
            past_kvs=None,
            use_cache=False,
            apply_reg=self.training,
        )
        crys = self.crystallize(c_states, sigma_prior=sigma_prior)
        mu_wht = crys["mu_wht"]
        x1_wht = crys["x1_wht"]
        h_phys = crys["h_phys"]
        stop_logit = crys["stop_logit"]
        vel_traces = crys["vel_traces"]

        loss_mu = (((mu_wht - x1_gt_wht) ** 2).mean(dim=-1) * valid_f).sum() / denom
        loss_x1 = (((x1_wht - x1_gt_wht) ** 2).mean(dim=-1) * valid_f).sum() / denom

        # Graveyard #036 on-policy velocity matching loss
        vel_accum = torch.zeros((), device=device, dtype=torch.float32)
        for tau, x_det, v_pred in vel_traces:
            resid = (1.0 - tau) * v_pred - (x1_gt_wht - x_det)
            vel_accum = vel_accum + ((resid ** 2).mean(dim=-1) * valid_f).sum() / denom
        loss_vel = vel_accum / max(1, len(vel_traces))

        cos_sim = F.cosine_similarity(h_phys, target_h_f32, dim=-1, eps=1e-6)
        loss_cos = ((1.0 - cos_sim) * valid_f).sum() / denom

        if seq_len > 1:
            dx_valid = (valid_b[:, 1:] & valid_b[:, :-1]).float()
            dx_pred = x1_wht[:, 1:] - x1_gt_wht[:, :-1]
            dx_gt = x1_gt_wht[:, 1:] - x1_gt_wht[:, :-1]
            loss_dx = (((dx_pred - dx_gt) ** 2).mean(dim=-1) * dx_valid).sum() / dx_valid.sum().clamp_min(1.0)
        else:
            loss_dx = torch.zeros((), device=device, dtype=torch.float32)

        h_phys_masked = h_phys * valid_f.unsqueeze(-1)
        vocab_logits, _ = translator(h_phys_masked, apply_neighbor_jitter=False)
        ce_per_tok = F.cross_entropy(
            vocab_logits.float().reshape(-1, vocab_logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).view(bsz, seq_len)
        loss_trans_ce = (ce_per_tok * valid_f).sum() / denom

        valid_lens = valid_b.long().sum(dim=1)
        pos_grid = torch.arange(seq_len, device=device).unsqueeze(0)
        stop_target = (pos_grid == (valid_lens.unsqueeze(1) - 1)).float() * valid_f
        pos_w = torch.tensor(float(stop_pos_weight), device=device, dtype=torch.float32)
        bce_per_tok = F.binary_cross_entropy_with_logits(
            stop_logit.float(), stop_target, pos_weight=pos_w, reduction="none"
        )
        loss_stop = (bce_per_tok * valid_f).sum() / denom

        loss = (
            0.35 * loss_mu
            + 1.0 * loss_x1
            + 0.35 * loss_vel
            + 0.5 * loss_cos
            + 0.25 * loss_dx
            + 0.75 * loss_trans_ce
            + 0.5 * loss_stop
        )
        return {
            "loss": loss,
            "loss_mu": loss_mu,
            "loss_x1": loss_x1,
            "loss_vel": loss_vel,
            "loss_cos": loss_cos,
            "loss_dx": loss_dx,
            "loss_trans_ce": loss_trans_ce,
            "loss_stop": loss_stop,
        }

    @torch.no_grad()
    def generate_batch(
        self,
        z_chunk_wht: torch.Tensor,
        translator: nn.Module,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        max_gen_len: int = 28,
        min_gen_len: int = 1,
        stop_threshold: float = 0.5,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        sigma_infer: float = 0.0,
        pad_token_id: int = 256,
        tokenizer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        bsz = z_chunk_wht.size(0)
        device = z_chunk_wht.device

        if use_true_len:
            if true_len is None:
                raise ValueError("true_len must be provided when use_true_len=True")
            target_lens = true_len.to(device=device, dtype=torch.long).clamp(1, max_gen_len)
        else:
            target_lens = None

        cond_vec, kv_bank, kv_valid = self.build_conditioning(
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
        )

        h_phys_buf = torch.zeros((bsz, max_gen_len, self.d_sub), device=device, dtype=torch.float32)
        stop_probs = torch.zeros((bsz, max_gen_len), device=device, dtype=torch.float32)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        gen_lens = torch.full((bsz,), max_gen_len, dtype=torch.long, device=device)

        prev_ids = torch.zeros((bsz, 1), dtype=torch.long, device=device)
        prev_x_wht = torch.zeros((bsz, 1, self.d_sub), dtype=torch.float32, device=device)
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None

        for t in range(max_gen_len):
            is_start = torch.full((bsz, 1), t == 0, dtype=torch.bool, device=device)
            c_step, past_kvs = self.forward_causal_states(
                prev_ids=prev_ids,
                prev_x_wht=prev_x_wht,
                is_start_mask=is_start,
                pos_offset=t,
                cond_vec=cond_vec,
                kv_bank=kv_bank,
                kv_valid=kv_valid,
                past_kvs=past_kvs,
                use_cache=True,
                apply_reg=False,
            )
            crys = self.crystallize(c_step, sigma_prior=sigma_infer)
            x1_t = crys["x1_wht"][:, 0, :]
            h_t = crys["h_phys"][:, 0, :]
            s_prob = torch.sigmoid(crys["stop_logit"][:, 0])

            h_phys_buf[:, t, :] = h_t
            stop_probs[:, t] = s_prob

            vocab_logits_t, _ = translator(h_phys_buf[:, : t + 1, :], apply_neighbor_jitter=False)
            pred_id_t = vocab_logits_t[:, t, :].argmax(dim=-1)

            prev_ids = pred_id_t.unsqueeze(1)
            prev_x_wht = x1_t.unsqueeze(1)

            if use_true_len and target_lens is not None:
                just_stopped = (~finished) & (t >= (target_lens - 1))
            else:
                just_stopped = (~finished) & ((t + 1) >= min_gen_len) & (s_prob >= stop_threshold)

            gen_lens = torch.where(just_stopped, torch.full_like(gen_lens, t + 1), gen_lens)
            finished = finished | just_stopped
            if bool(finished.all().item()):
                break

        pos_grid = torch.arange(max_gen_len, device=device).unsqueeze(0)
        gen_valid = pos_grid < gen_lens.unsqueeze(1)
        h_phys_gen = h_phys_buf * gen_valid.unsqueeze(-1).float()

        final_vocab_logits, _ = translator(h_phys_gen, apply_neighbor_jitter=False)
        raw_ids = final_vocab_logits.argmax(dim=-1)
        gen_ids = torch.where(gen_valid, raw_ids, torch.full_like(raw_ids, pad_token_id))

        gen_texts: List[str] = []
        if tokenizer is not None:
            for b in range(bsz):
                ids_b = gen_ids[b, : int(gen_lens[b].item())].tolist()
                try:
                    gen_texts.append(tokenizer.decode(ids_b, skip_special_tokens=True))
                except TypeError:
                    gen_texts.append(tokenizer.decode(ids_b))

        return {
            "gen_ids": gen_ids,
            "gen_lens": gen_lens,
            "h_phys_gen": h_phys_gen,
            "stop_probs": stop_probs,
            "gen_texts": gen_texts,
        }
