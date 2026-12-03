from contextlib import nullcontext
import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from model.phase0_god_encoder_cuda import project_to_sphere
from model.phase0_god_encoder_v4_cuda import (
    _deterministic_orthonormal_rows,
    _mps_safe_layernorm,
)
from model.phase1_charencoder_cuda import (
    RoPETransformerLayerCUDA,
    RotaryPositionalEmbeddingsCUDA,
    load_mlx_safetensors_into_torch,
)


def _fp32_autocast_ctx(device_type: str):
    if device_type in ("cuda", "cpu", "mps", "xpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


class HolographicSlotPoolerV3CUDA(nn.Module):
    """
    Phase 1 v3 Non-Commutative <PAD>-Invariant Multi-Slot Holographic Pooler.

    Combines:
      1. Global masked mean pathway (`glob_norm + glob_lin + 0.5 * glob_mlp`)
      2. Content-routed multi-slot holographic folding pathway with strictly <PAD>-invariant
         intra-clause relative positions `((cumsum(mask) - 0.5) / valid_len) * mask`,
         multi-frequency sinusoidal position embeddings, soft slot presence gating, masked
         cross-slot refinement mixer (FP32-guarded against FP16 `-1e9` overflow & all-PAD NaN),
         and a row-orthonormal tight-frame holographic dictionary `holo_dict`.
      3. Non-sliced output fusion (`out_lin + out_mlp(out_norm)`) onto the radius-`sqrt(z_dim)`
         hypersphere matching Phase 0 v4 `HierarchicalGodEncoderV4CUDA`.
    """

    def __init__(
        self,
        d_model: int = 1024,
        z_dim: int = 1024,
        num_slots: int = 32,
        slot_code_dim: int = 64,
        num_pos_freqs: int = 8,
        attn_heads: int = 4,
        sphere_scale: bool = True,
        init_route_scale: float = 6.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.z_dim = int(z_dim)
        self.num_slots = int(num_slots)
        self.slot_code_dim = int(slot_code_dim)
        self.num_pos_freqs = int(num_pos_freqs)
        self.attn_heads = int(attn_heads)
        self.sphere_scale = bool(sphere_scale)
        self.init_route_scale = float(init_route_scale)

        if self.slot_code_dim % self.attn_heads != 0:
            raise ValueError(
                f"slot_code_dim ({self.slot_code_dim}) must be divisible by attn_heads ({self.attn_heads})"
            )

        # 1. Global masked backbone pathway
        self.glob_norm = nn.LayerNorm(self.d_model)
        self.glob_lin = nn.Linear(self.d_model, self.z_dim)
        self.glob_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.z_dim),
            nn.SiLU(),
            nn.Linear(self.z_dim, self.z_dim),
        )

        # 2. Multi-frequency sinusoidal positional encodings + content-based soft routing
        pos_in_dim = 2 * self.num_pos_freqs
        freqs = math.pi * (2.0 ** torch.arange(self.num_pos_freqs, dtype=torch.float32))
        self.register_buffer("pos_freqs", freqs, persistent=False)

        self.pos_mlp = nn.Sequential(
            nn.Linear(pos_in_dim, self.slot_code_dim),
            nn.SiLU(),
            nn.Linear(self.slot_code_dim, self.slot_code_dim),
        )
        self.tok_pos_proj = nn.Linear(pos_in_dim, self.slot_code_dim)

        self.route_norm = nn.LayerNorm(self.d_model)
        self.route_key_proj = nn.Linear(self.d_model, self.slot_code_dim, bias=False)
        self.slot_value_proj = nn.Linear(self.d_model, self.slot_code_dim)

        self.slot_queries = nn.Parameter(
            _deterministic_orthonormal_rows(self.num_slots, self.slot_code_dim, seed=2026)
        )
        self.route_scale = nn.Parameter(torch.tensor(self.init_route_scale, dtype=torch.float32))
        self.mass_half_point = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.mass_proj = nn.Linear(1, self.slot_code_dim)

        self.slot_in_norm = nn.LayerNorm(self.slot_code_dim)

        # 3. Masked cross-slot refinement mixer (mirrors HierarchicalGodEncoderV4CUDA.encode_buckets)
        self.slot_q = nn.Linear(self.slot_code_dim, self.slot_code_dim, bias=False)
        self.slot_k = nn.Linear(self.slot_code_dim, self.slot_code_dim, bias=False)
        self.slot_v = nn.Linear(self.slot_code_dim, self.slot_code_dim, bias=False)
        self.slot_attn_out = nn.Linear(self.slot_code_dim, self.slot_code_dim)
        self.slot_attn_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        self.slot_ffn_norm = nn.LayerNorm(self.slot_code_dim)
        self.slot_ffn = nn.Sequential(
            nn.Linear(self.slot_code_dim, self.slot_code_dim * 2),
            nn.SiLU(),
            nn.Linear(self.slot_code_dim * 2, self.slot_code_dim),
        )
        self.slot_out_norm = nn.LayerNorm(self.slot_code_dim)

        # 4. Tight-frame holographic dictionary: (num_slots, slot_code_dim, z_dim)
        self.holo_dict = nn.Parameter(
            torch.empty(self.num_slots, self.slot_code_dim, self.z_dim)
        )
        self.slot_fuse_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # 5. Non-sliced output fusion block
        self.out_norm = nn.LayerNorm(self.z_dim)
        self.out_lin = nn.Linear(self.z_dim, self.z_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(self.z_dim, self.z_dim),
            nn.SiLU(),
            nn.Linear(self.z_dim, self.z_dim),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            if self.d_model == self.z_dim:
                eye = torch.eye(self.z_dim)
                orth = torch.empty(self.z_dim, self.z_dim)
                nn.init.orthogonal_(orth)
                self.glob_lin.weight.copy_(0.7 * eye + 0.3 * orth)
                self.glob_lin.bias.zero_()
            else:
                nn.init.orthogonal_(self.glob_lin.weight)
                self.glob_lin.bias.zero_()

            nn.init.normal_(self.glob_mlp[2].weight, std=0.02 / math.sqrt(max(self.z_dim, 1)))
            self.glob_mlp[2].bias.zero_()

            flat_cols = self.num_slots * self.slot_code_dim
            ortho_rows = _deterministic_orthonormal_rows(self.z_dim, flat_cols, seed=2027)
            self.holo_dict.copy_(
                ortho_rows.T.contiguous().view(self.num_slots, self.slot_code_dim, self.z_dim)
            )

            self.out_lin.weight.copy_(torch.eye(self.z_dim))
            self.out_lin.bias.zero_()
            nn.init.normal_(self.out_mlp[2].weight, std=0.1 / math.sqrt(max(self.z_dim, 1)))
            self.out_mlp[2].bias.zero_()

    def _encode_pos_sinusoid(self, pos: torch.Tensor) -> torch.Tensor:
        angles = pos.unsqueeze(-1).float() * self.pos_freqs.to(device=pos.device, dtype=torch.float32)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(
        self,
        h_tokens: torch.Tensor,
        mask: torch.Tensor,
        normalize_sphere: Optional[bool] = None,
        return_slot_info: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        bsz = h_tokens.shape[0]
        k = self.num_slots
        dev_type = h_tokens.device.type

        mask_f = (mask > 0).to(device=h_tokens.device, dtype=torch.float32)
        valid_len = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

        with _fp32_autocast_ctx(dev_type):
            s_pool_f = (h_tokens.float() * mask_f.unsqueeze(-1)).sum(dim=1) / valid_len
        s_pool = s_pool_f.to(dtype=h_tokens.dtype)

        # Global masked backbone pathway (runs inside caller's AMP context for fast GEMM)
        g_in = _mps_safe_layernorm(self.glob_norm, s_pool)
        h_glob = self.glob_lin(g_in) + 0.5 * self.glob_mlp(g_in)

        # Token key/value projections inside caller's AMP context
        h_norm = _mps_safe_layernorm(self.route_norm, h_tokens)
        tok_k = self.route_key_proj(h_norm)
        v_tok = self.slot_value_proj(h_norm)

        # Strict FP32 routing, slot mass/presence, positional encoding, cross-slot mixer & folding
        # (guards against FP16 `-1e9` overflow, `eps` underflow, and all-PAD NaN gradients).
        with _fp32_autocast_ctx(dev_type):
            cumsum = torch.cumsum(mask_f, dim=-1)
            token_pos = ((cumsum - 0.5) / valid_len) * mask_f

            scale = self.route_scale.float().clamp(min=1.0, max=20.0)
            tok_k_unit = F.normalize(tok_k.float(), p=2, dim=-1, eps=1e-8)
            slot_q_unit = F.normalize(self.slot_queries.float(), p=2, dim=-1, eps=1e-8)
            route_logits = scale * torch.einsum("blc,kc->blk", tok_k_unit, slot_q_unit)

            assign = F.softmax(route_logits, dim=-1) * mask_f.unsqueeze(-1)  # (B, L, K)
            slot_mass = assign.sum(dim=1)  # (B, K)
            half_point = F.softplus(self.mass_half_point.float()).clamp(min=0.1)
            slot_presence = slot_mass / (slot_mass + half_point)  # (B, K), exact 0.0 when mass == 0

            denom = slot_mass.clamp(min=1e-6)
            slot_content = torch.einsum("blk,blc->bkc", assign, v_tok.float()) / denom.unsqueeze(-1)
            slot_pos = (torch.einsum("blk,bl->bk", assign, token_pos) / denom).clamp(0.0, 1.0)

            tok_pos_sin = self._encode_pos_sinusoid(token_pos)
            tok_pos_feat = self.tok_pos_proj(
                tok_pos_sin.to(dtype=self.tok_pos_proj.weight.dtype)
            ).float()
            slot_pos_spread = (
                torch.einsum("blk,blc->bkc", assign, tok_pos_feat) / denom.unsqueeze(-1)
            )

            slot_pos_sin = self._encode_pos_sinusoid(slot_pos)
            slot_pos_feat = self.pos_mlp(
                slot_pos_sin.to(dtype=self.pos_mlp[0].weight.dtype)
            ).float()

            slot_mass_feat = self.mass_proj(
                torch.log1p(slot_mass).unsqueeze(-1).to(dtype=self.mass_proj.weight.dtype)
            ).float()

            slot_pres_3d = slot_presence.unsqueeze(-1)
            slot_raw = slot_content + slot_pos_feat + 0.5 * slot_pos_spread + slot_mass_feat
            slot_in = _mps_safe_layernorm(self.slot_in_norm, slot_raw).float() * slot_pres_3d

            # Masked cross-slot refinement mixer
            head_dim = self.slot_code_dim // self.attn_heads
            slot_in_qkv = slot_in.to(dtype=self.slot_q.weight.dtype)
            q = self.slot_q(slot_in_qkv).view(bsz, k, self.attn_heads, head_dim).transpose(1, 2)
            k_t = self.slot_k(slot_in_qkv).view(bsz, k, self.attn_heads, head_dim).transpose(1, 2)
            v = self.slot_v(slot_in_qkv).view(bsz, k, self.attn_heads, head_dim).transpose(1, 2)

            logits = torch.matmul(q.float(), k_t.float().transpose(-2, -1)) / math.sqrt(
                float(head_dim)
            )
            key_valid = (slot_presence > 1e-4).view(bsz, 1, 1, k)
            # Large finite negative bias in FP32 so all-masked rows stay finite before `* slot_pres_3d`
            logits = logits.masked_fill(~key_valid, -1e9)
            probs = F.softmax(logits, dim=-1)
            attn = torch.matmul(probs, v.float())

            attn = attn.transpose(1, 2).contiguous().view(bsz, k, self.slot_code_dim)
            attn = self.slot_attn_out(attn.to(dtype=self.slot_attn_out.weight.dtype)).float()
            attn = attn * slot_pres_3d

            slot_h = (slot_in + self.slot_attn_scale.float() * attn) * slot_pres_3d
            ffn_in = _mps_safe_layernorm(self.slot_ffn_norm, slot_h)
            ffn_out = self.slot_ffn(ffn_in.to(dtype=self.slot_ffn[0].weight.dtype)).float()
            slot_h = (slot_h + 0.5 * ffn_out) * slot_pres_3d

            slot_normed = _mps_safe_layernorm(self.slot_out_norm, slot_h).float() * slot_pres_3d

            active_count = slot_presence.sum(dim=-1, keepdim=True).clamp(min=1.0)
            slot_scaled = slot_normed / torch.sqrt(active_count).unsqueeze(-1)

            h_slots_f = torch.einsum("bkc,kcd->bd", slot_scaled, self.holo_dict.float()) * math.sqrt(
                float(self.num_slots)
            )

        # Non-sliced output fusion back in caller's AMP context
        h_slots = h_slots_f.to(dtype=h_glob.dtype)
        h_fused = h_glob + self.slot_fuse_scale.to(dtype=h_glob.dtype) * h_slots
        out_h = _mps_safe_layernorm(self.out_norm, h_fused)
        z_raw = self.out_lin(h_fused) + self.out_mlp(out_h)

        use_sphere = self.sphere_scale if normalize_sphere is None else bool(normalize_sphere)
        z_god = project_to_sphere(z_raw, scale_sqrt_d=True) if use_sphere else z_raw

        if return_slot_info:
            return (
                z_god,
                s_pool,
                {
                    "slot_mass": slot_mass,
                    "slot_pos": slot_pos,
                    "slot_presence": slot_presence,
                },
            )
        return z_god, s_pool


class HolographicCharEncoderV3CUDA(nn.Module):
    """
    Phase 1 v3 Holographic Dual-Head Masked Character Encoder (PyTorch/CUDA).

    Preserves the Phase 1 v2 6-layer RoPE Transformer backbone, mandatory `<PAD>` masking,
    and native 32-D orthogonal vocal-cord character subspace (`char_subspace_proj` + EMA
    `char_token_mean`), while replacing pure arithmetic mean pooling with
    `HolographicSlotPoolerV3CUDA` aligned to the Phase 0 v4 hyperspherical holographic
    God manifold (`HierarchicalGodEncoderV4CUDA` / `HierarchicalGodUnfolderV4CUDA`).
    """

    def __init__(
        self,
        vocab_size: int = 8000,
        d_model: int = 1024,
        n_heads: int = 8,
        n_layers: int = 6,
        max_seq_len: int = 512,
        z_dim: int = 1024,
        d_sub: int = 32,
        pad_token_id: int = 256,
        num_slots: int = 32,
        slot_code_dim: int = 64,
        num_pos_freqs: int = 8,
        slot_attn_heads: int = 4,
        sphere_scale: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.max_seq_len = int(max_seq_len)
        self.z_dim = int(z_dim)
        self.d_sub = int(d_sub)
        self.pad_token_id = int(pad_token_id)
        self.num_slots = int(num_slots)
        self.slot_code_dim = int(slot_code_dim)
        self.num_pos_freqs = int(num_pos_freqs)
        self.slot_attn_heads = int(slot_attn_heads)
        self.sphere_scale = bool(sphere_scale)
        self.gradient_checkpointing: bool = False

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.layers = nn.ModuleList(
            [RoPETransformerLayerCUDA(self.d_model, self.n_heads) for _ in range(self.n_layers)]
        )
        self.final_ln = nn.LayerNorm(self.d_model)

        self.holo_pooler = HolographicSlotPoolerV3CUDA(
            d_model=self.d_model,
            z_dim=self.z_dim,
            num_slots=self.num_slots,
            slot_code_dim=self.slot_code_dim,
            num_pos_freqs=self.num_pos_freqs,
            attn_heads=self.slot_attn_heads,
            sphere_scale=self.sphere_scale,
        )

        # Native Orthogonal 32-D Character Subspace Head + persistent token-mean buffer
        self.char_subspace_proj = nn.Linear(self.d_model, self.d_sub, bias=False)
        nn.init.orthogonal_(self.char_subspace_proj.weight)
        self.register_buffer("char_token_mean", torch.zeros(self.d_model, dtype=torch.float32))

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=self.d_model**-0.5)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def get_config(self) -> Dict[str, Any]:
        return {
            "version": 3,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "max_seq_len": self.max_seq_len,
            "z_dim": self.z_dim,
            "d_sub": self.d_sub,
            "pad_token_id": self.pad_token_id,
            "num_slots": self.num_slots,
            "slot_code_dim": self.slot_code_dim,
            "num_pos_freqs": self.num_pos_freqs,
            "slot_attn_heads": self.slot_attn_heads,
            "sphere_scale": self.sphere_scale,
        }

    def _resolve_attention_mask(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if attention_mask is None:
            return (x != self.pad_token_id).to(dtype=torch.float32)
        return (attention_mask > 0).to(dtype=torch.float32, device=x.device)

    def get_normalized_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        dev_type = self.tok_emb.weight.device.type
        with _fp32_autocast_ctx(dev_type):
            normalized_weight = F.normalize(self.tok_emb.weight.float(), p=2, dim=-1, eps=1e-8).to(
                dtype=self.tok_emb.weight.dtype
            )
        return F.embedding(x, normalized_weight)

    def encode_tokens(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        mask = self._resolve_attention_mask(x, attention_mask)
        h = self.get_normalized_embeddings(x)

        if getattr(self, "gradient_checkpointing", False) and self.training and torch.is_grad_enabled():
            if not h.requires_grad:
                h = h.detach().requires_grad_(True)
            for layer in self.layers:
                h = grad_checkpoint(layer, h, mask, use_reentrant=False)
        else:
            for layer in self.layers:
                h = layer(h, mask)

        h = _mps_safe_layernorm(self.final_ln, h)
        valid_mask = (mask > 0).unsqueeze(-1)
        h = torch.where(valid_mask, h, torch.zeros_like(h))
        return h

    def _project_char_subspace_from_tokens(
        self, h: torch.Tensor, mask: torch.Tensor, center: bool = True
    ) -> torch.Tensor:
        valid_mask = (mask > 0).unsqueeze(-1)
        if center:
            mean_vec = self.char_token_mean.detach().to(dtype=h.dtype, device=h.device)
            h_in = h - mean_vec
        else:
            h_in = h
        h_sub = self.char_subspace_proj(h_in)
        h_sub = torch.where(valid_mask, h_sub, torch.zeros_like(h_sub))
        return h_sub

    def encode_char_subspace(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        center: bool = True,
    ) -> torch.Tensor:
        mask = self._resolve_attention_mask(x, attention_mask)
        h = self.encode_tokens(x, mask)
        return self._project_char_subspace_from_tokens(h, mask, center=center)

    def encode_dual(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        center_subspace: bool = True,
        return_slot_info: bool = False,
    ) -> Dict[str, torch.Tensor]:
        mask = self._resolve_attention_mask(x, attention_mask)
        h = self.encode_tokens(x, mask)

        if return_slot_info:
            z_god, s_pool, slot_info = self.holo_pooler(h, mask, return_slot_info=True)
        else:
            z_god, s_pool = self.holo_pooler(h, mask, return_slot_info=False)
            slot_info = None

        h_sub = self._project_char_subspace_from_tokens(h, mask, center=center_subspace)

        out: Dict[str, torch.Tensor] = {
            "z_god": z_god,
            "s_pool": s_pool,
            "h_sub": h_sub,
            "attention_mask": mask,
        }
        if return_hidden:
            out["h_tokens"] = h
        if slot_info is not None:
            out["slot_mass"] = slot_info["slot_mass"]
            out["slot_pos"] = slot_info["slot_pos"]
            out["slot_presence"] = slot_info["slot_presence"]
        return out

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        mask = self._resolve_attention_mask(x, attention_mask)
        h = self.encode_tokens(x, mask)
        z_god, _ = self.holo_pooler(h, mask, return_slot_info=False)
        return z_god

    def orthogonal_subspace_loss(self) -> torch.Tensor:
        dev_type = self.char_subspace_proj.weight.device.type
        with _fp32_autocast_ctx(dev_type):
            w = self.char_subspace_proj.weight.float()
            gram = torch.matmul(w, w.t())
            eye = torch.eye(self.d_sub, device=w.device, dtype=w.dtype)
            return ((gram - eye) ** 2).sum()

    @torch.no_grad()
    def update_char_token_mean(
        self,
        h_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        momentum: float = 0.05,
    ) -> torch.Tensor:
        valid_mask = attention_mask > 0
        if not valid_mask.any():
            return self.char_token_mean
        batch_mean = h_tokens.detach().float()[valid_mask].mean(dim=0)
        if self.char_token_mean.abs().max() < 1e-12:
            self.char_token_mean.copy_(batch_mean.to(dtype=self.char_token_mean.dtype))
        else:
            self.char_token_mean.lerp_(
                batch_mean.to(dtype=self.char_token_mean.dtype), float(momentum)
            )
        return self.char_token_mean


TinyCharEncoderV3CUDA = HolographicCharEncoderV3CUDA

__all__ = [
    "HolographicSlotPoolerV3CUDA",
    "HolographicCharEncoderV3CUDA",
    "TinyCharEncoderV3CUDA",
    "RotaryPositionalEmbeddingsCUDA",
    "RoPETransformerLayerCUDA",
    "load_mlx_safetensors_into_torch",
]
