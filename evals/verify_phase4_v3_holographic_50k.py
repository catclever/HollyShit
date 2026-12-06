#!/usr/bin/env python3
"""
Phase 4 v3 Holographic-Conditioned Left Brain 50k Verification & Conditioning-Ablation Suite (#089).

Gate 3 (Downstream Functional Verification):
Tests whether conditioning the 32-D sequence-flow Left Brain (`HolographicBrocaWaveFlowLeftBrain`)
on ordered holographic slots unfolded from frozen Phase 1 v3 `z_god_pred` via frozen Phase 0 v4
`HierarchicalGodUnfolderV4CUDA` breaks the `#075` bag-of-chars word-order bottleneck
(`Unseen CharAcc 26.8%`, `Long 8.7%`).

Key architectural & scientific guarantees:
  1. Strict `#049` Zero-Skip `HolographicSlotConditioner`: consumes ONLY the dict output of frozen
     `HierarchicalGodUnfolderV4CUDA(z_god)` — never accesses `h_tokens` directly in `holo_unfold`.
     Fuses L1/L2 unit vectors, soft gate probabilities, sinusoidal `pos_hat_l2`, and learnable
     bucket identity embeddings; sorts active leaf slots strictly left-to-right (`0.0 -> 1.0`)
     and guarantees `>= min_active_slots` valid keys so SDPA never encounters all-False rows.
  2. Strict 32-D Isolation (`HolographicBrocaWaveFlowLeftBrain`): operates strictly in 32-D
     whitened `h_sub` with sinusoidal canvas `rel_pos` alignment matching `pos_hat_l2`'s exact
     frequency basis, unified `+6` canvas padding across `use_true_len=True/False` (fixing `#074`),
     and 3 controlled conditioning ablation modes:
       - `holo_unfold` (Default / Gate 3 Primary): `[intent(4 from z_god), holo_tokens(32), ctx]`
       - `flat_zgod` (`#075` Control): `[intent(4 from z_god), ctx]`
       - `oracle_h_tokens` (`#075` Sec. 5 Upper Bound): `[intent(4), proj(h_tokens_perp_992d), ctx]`
         with exact orthonormalized 32-D subspace projection (`h - (h @ Q.T) @ Q`).
  3. Order-Sensitive Metrics (`#075/#077` Iron Laws): `CharAcc (Pred/Oracle)` overall + Short/Long,
     `BigramF1`, `UnigramBagF1` (bag-of-chars control), `OrderRetention = BigramF1 / UnigramBagF1`,
     `Train[:200] - Val` gap, `RT z_god cos`, `RT Unfold L2 PosMAE` (never using `RT s_pool` as a
     headline metric), end-to-end Role-Swap Reconstruction (`eval_role_swap_reconstruction`), and
     hypersphere Cavity Perturbation Sweep (`eval_cavity_sweep`, perturbing `z_god` BEFORE frozen
     `HierarchicalGodUnfolderV4CUDA`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import glob
import inspect
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase0_god_encoder_v4_cuda import HierarchicalGodUnfolderV4CUDA
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from training.core.char_tokenizer import CharTokenizer
from training.train_phase0_v4_cuda import _torch_load_compat
from training.train_phase1_v3_charencoder_cuda import (
    _is_valid_phase1_v3_ckpt_dir,
    load_frozen_phase0_v4_teacher,
    load_phase1_v3_checkpoint,
)

try:
    from training.infra.colab_drive_guard import (
        assert_colab_drive_mounted,
        resolve_or_fetch_parquet_path,
    )
except ImportError:
    def assert_colab_drive_mounted(target_path: str, mount_root: str = "/content/drive", **_: Any) -> None:
        if target_path and os.path.abspath(target_path).startswith(mount_root + "/"):
            if not os.path.ismount(mount_root):
                raise RuntimeError(
                    f"[Colab Mount Guard] Refusing to write under unmounted {mount_root}: {target_path}"
                )

    def resolve_or_fetch_parquet_path(parquet_path: str, args: Any, ds_config: Optional[dict]) -> str:
        return parquet_path

# Shared contract with #088 (`model/phase2_translator_v3_cuda.py`) with standalone fallback
try:
    from model.phase2_translator_v3_cuda import (
        ContinuousToTextTranslator32DCUDA as ContinuousToTextTranslator32D,
        load_translator_v3_checkpoint as _load_translator_v3_checkpoint,
    )
except ImportError:
    _load_translator_v3_checkpoint = None  # type: ignore[assignment]
    try:
        from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32D
    except ImportError:
        from evals.verify_plan_b_wave_flow import ContinuousToTextTranslator32D


DEFAULT_CORPUS_CANDIDATES: Tuple[str, ...] = (
    "corpus_planb_50k.jsonl",
    "data/corpus_planb_50k.jsonl",
    "evals/corpus_planb_50k.jsonl",
    "/content/drive/MyDrive/hollyshit/data/corpus_planb_50k.jsonl",
    "/content/drive/MyDrive/hollyshit/corpus_planb_50k.jsonl",
    "/Users/kael/.gemini/antigravity/brain/8fab1fa1-2dc3-4ba7-bf11-56b9be189851/"
    "scratch/planb_verify_bundle/corpus_planb_50k.jsonl",
)

SWAP_PROBE_SPECS: List[Dict[str, Any]] = [
    {
        "name": "cat_mouse",
        "sent_a": "小猫一直在院子里追逐那只灰老鼠",
        "sent_b": "灰老鼠一直在院子里追逐那只小猫",
        "entity_1": "小猫",
        "entity_2": "灰老鼠",
        "entity_1_aliases": ["小猫", "猫"],
        "entity_2_aliases": ["灰老鼠", "老鼠", "鼠"],
    },
    {
        "name": "doctor_patient",
        "sent_a": "年轻的医生连夜救活了重伤的病人",
        "sent_b": "重伤的病人连夜救活了年轻的医生",
        "entity_1": "医生",
        "entity_2": "病人",
        "entity_1_aliases": ["医生", "医"],
        "entity_2_aliases": ["病人", "病"],
    },
    {
        "name": "brother_sister_book",
        "sent_a": "哥哥主动把那本旧书借给了妹妹",
        "sent_b": "妹妹主动把那本旧书借给了哥哥",
        "entity_1": "哥哥",
        "entity_2": "妹妹",
        "entity_1_aliases": ["哥哥", "哥"],
        "entity_2_aliases": ["妹妹", "妹"],
    },
    {
        "name": "fox_crow_cheese",
        "sent_a": "狡猾的狐狸骗走了树上乌鸦的奶酪",
        "sent_b": "树上的乌鸦骗走了狡猾狐狸的奶酪",
        "entity_1": "狐狸",
        "entity_2": "乌鸦",
        "entity_1_aliases": ["狐狸", "狐"],
        "entity_2_aliases": ["乌鸦", "鸦"],
    },
    {
        "name": "company_engineer",
        "sent_a": "公司解雇了一位经验丰富的老工程师",
        "sent_b": "一位经验丰富的老工程师解雇了公司",
        "entity_1": "公司",
        "entity_2": "工程师",
        "entity_1_aliases": ["公司"],
        "entity_2_aliases": ["工程师", "工程"],
    },
]

SWAP_PROBE_PAIRS: List[Tuple[str, str]] = [
    (spec["sent_a"], spec["sent_b"]) for spec in SWAP_PROBE_SPECS
]

VALID_COND_MODES: Tuple[str, ...] = ("holo_unfold", "flat_zgod", "oracle_h_tokens")


# ---------------------------------------------------------------------------
# Runtime & Math Helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def get_amp_context(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype), dtype
    return nullcontext(), torch.float32


def _fp32_autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu", "mps", "xpu"):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_pos_freqs(num_pos_freqs: int = 8) -> torch.Tensor:
    """
    Exact sinusoidal frequency basis shared with `HierarchicalGodEncoderV4CUDA` and
    `HolographicSlotPoolerV3CUDA`: `pi * 2^k` for `k = 0..num_pos_freqs-1`.
    """
    return math.pi * (2.0 ** torch.arange(int(num_pos_freqs), dtype=torch.float32))


def encode_sinusoidal_pos(pos: torch.Tensor, pos_freqs: torch.Tensor) -> torch.Tensor:
    """Encodes normalized intra-clause positions `[...]` into `[..., 2 * num_pos_freqs]`."""
    angles = pos.unsqueeze(-1).float() * pos_freqs.to(device=pos.device, dtype=torch.float32)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def orthonormalize_subspace_rows(w_sub: torch.Tensor) -> torch.Tensor:
    """
    Orthonormalizes the rows of `w_sub` of shape `(d_sub, d_model)` in float64 via reduced QR
    so `Q @ Q.T == I_{d_sub}` and `rowspace(Q) == rowspace(w_sub)` to `< 1e-6` in float32.
    """
    if w_sub.ndim != 2:
        raise ValueError(f"Expected 2D w_sub (d_sub, d_model), got shape {tuple(w_sub.shape)}")
    d_sub, d_model = w_sub.shape
    if d_sub > d_model:
        raise ValueError(f"Expected d_sub ({d_sub}) <= d_model ({d_model})")
    w_f64 = w_sub.detach().cpu().to(torch.float64)
    q, r = torch.linalg.qr(w_f64.T, mode="reduced")
    diag_sign = torch.sign(torch.diagonal(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(0)
    return q.T.contiguous().to(torch.float32)


def project_out_char_subspace(
    h_tokens: torch.Tensor, w_sub_ortho: torch.Tensor
) -> torch.Tensor:
    """
    Explicitly projects out the 32-D character subspace spanned by row-orthonormal
    `w_sub_ortho (d_sub, d_model)`:
        h_perp = h - (h @ Q.T) @ Q
    Executes two-pass re-orthogonalization in float64 on CPU/CUDA (and two-pass float32 on
    MPS where float64 is unsupported) before casting back to `h_tokens.dtype`, keeping
    `||h_perp @ Q.T||_max` and normalized-row `||h_perp @ W_sub_unit.T||_max` well below `1e-5`.
    """
    dev = h_tokens.device
    with _fp32_autocast_off(dev):
        if dev.type == "mps":
            q = w_sub_ortho.to(device=dev, dtype=torch.float32)
            h_f = h_tokens.float()
            h_perp = h_f - torch.matmul(torch.matmul(h_f, q.t()), q)
            h_perp = h_perp - torch.matmul(torch.matmul(h_perp, q.t()), q)
        else:
            q64 = w_sub_ortho.to(device=dev, dtype=torch.float64)
            h64 = h_tokens.double()
            h_perp = h64 - torch.matmul(torch.matmul(h64, q64.t()), q64)
            h_perp = h_perp - torch.matmul(torch.matmul(h_perp, q64.t()), q64)
    return h_perp.to(dtype=h_tokens.dtype)


# ---------------------------------------------------------------------------
# Building Blocks: RoPE, TimestepEmbedder, Safe SDPA Mask, WaveFlowBlock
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
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, hidden_dim),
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
    Converts boolean `[B, L_k]` valid-key mask into `[B, 1, 1, L_k]` boolean mask
    safe against all-False rows (preventing NaN in SDPA softmax).
    """
    b, lk = key_valid.shape
    valid_key = key_valid.to(dtype=torch.bool).view(b, 1, 1, lk)
    has_any = valid_key.any(dim=-1, keepdim=True)
    return torch.where(has_any, valid_key, torch.ones_like(valid_key))


def _modulate_slot(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Per-slot AdaLN modulation where x, shift, scale have shape `[B, L, D]`."""
    return x * (1.0 + scale) + shift


class WaveFlowBlock(nn.Module):
    """
    Transformer + DW-Conv flow block with per-slot AdaLN-Zero modulation `cond [B, L, d_flow]`,
    allowing locked prefix (`t=1.0`), active block (`t_act`), and elastic right lookahead
    (`t_draft`) to coexist in a single forward pass.
    """

    def __init__(self, d_flow: int = 512, n_heads: int = 8, max_seq_len: int = 256):
        super().__init__()
        if d_flow % n_heads != 0:
            raise ValueError(f"d_flow ({d_flow}) must be divisible by n_heads ({n_heads})")
        self.d_flow = int(d_flow)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_flow // self.n_heads

        # Per-slot AdaLN-Zero modulation: 4 sublayers x (shift, scale, gate) = 12 chunks
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.d_flow, 12 * self.d_flow),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        with torch.no_grad():
            for g_idx in (2, 5, 8, 11):
                self.adaLN[1].bias[g_idx * self.d_flow : (g_idx + 1) * self.d_flow].fill_(0.05)

        # 1. RoPE Self-Attention
        self.norm1 = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.sa_q = nn.Linear(self.d_flow, self.d_flow, bias=False)
        self.sa_k = nn.Linear(self.d_flow, self.d_flow, bias=False)
        self.sa_v = nn.Linear(self.d_flow, self.d_flow, bias=False)
        self.sa_out = nn.Linear(self.d_flow, self.d_flow, bias=False)
        self.rope = RotaryEmbedding32D(self.head_dim, max_seq_len=max_seq_len)

        # 2. Cross-Attention over condition kv_bank
        self.norm2 = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.ca_q = nn.Linear(self.d_flow, self.d_flow, bias=False)
        self.ca_k = nn.Linear(self.d_flow, self.d_flow, bias=False)
        self.ca_v = nn.Linear(self.d_flow, self.d_flow, bias=False)
        self.ca_out = nn.Linear(self.d_flow, self.d_flow, bias=False)

        # 3. Depthwise Conv1d local phase-locking
        self.norm3 = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.dw_conv = nn.Conv1d(
            self.d_flow, self.d_flow, kernel_size=3, padding=1, groups=self.d_flow
        )

        # 4. GELU MLP
        self.norm4 = nn.LayerNorm(self.d_flow, elementwise_affine=False)
        self.fc1 = nn.Linear(self.d_flow, 4 * self.d_flow)
        self.fc2 = nn.Linear(4 * self.d_flow, self.d_flow)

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


# ---------------------------------------------------------------------------
# Core Module 1: HolographicSlotConditioner (Strict #049 Zero-Skip)
# ---------------------------------------------------------------------------


class HolographicSlotConditioner(nn.Module):
    """
    Strict `#049` Zero-Skip Holographic Slot Conditioner.

    Consumes ONLY the dictionary output of frozen `HierarchicalGodUnfolderV4CUDA(z_god)` —
    never touches encoder token hidden states (`h_tokens`).
    Flattens the `B1 x M2 = 32` Level-2 leaf slots, fuses parent L1 unit vectors, leaf L2 unit
    vectors, soft gate probabilities (`p_l1, p_l2, p_joint`), predicted intra-clause position
    `pos_hat_l2` + multi-frequency sinusoidal basis, and learnable bucket identity embeddings,
    sorts active slots strictly left-to-right (`0.0 -> 1.0`) while pushing inactive slots to the
    back, and guarantees `>= min_active_slots` True entries in `holo_valid` per sample.
    """

    def __init__(
        self,
        num_l1_buckets: int = 16,
        num_l2_subbuckets: int = 2,
        sketch_dim: int = 64,
        d_flow: int = 512,
        num_pos_freqs: int = 8,
        slot_id_dim: int = 32,
        slot_gate_threshold: float = 0.5,
        min_active_slots: int = 2,
    ):
        super().__init__()
        self.num_l1_buckets = int(num_l1_buckets)
        self.num_l2_subbuckets = int(num_l2_subbuckets)
        self.num_slots = self.num_l1_buckets * self.num_l2_subbuckets
        self.sketch_dim = int(sketch_dim)
        self.d_flow = int(d_flow)
        self.num_pos_freqs = int(num_pos_freqs)
        self.slot_id_dim = int(slot_id_dim)
        self.slot_gate_threshold = float(slot_gate_threshold)
        self.min_active_slots = max(1, min(int(min_active_slots), self.num_slots))

        self.register_buffer("pos_freqs", build_pos_freqs(self.num_pos_freqs), persistent=False)
        self.slot_id_emb = nn.Embedding(self.num_slots, self.slot_id_dim)
        nn.init.normal_(self.slot_id_emb.weight, mean=0.0, std=0.02)

        # Fused per-leaf feature dim:
        #   c_l1_u (sketch_dim) + u_l2_u (sketch_dim) + [p_l1, p_l2, p_joint] (3)
        #   + pos_hat_l2 (1) + sin_cos(pos_hat_l2) (2 * num_pos_freqs) + slot_id_emb (slot_id_dim)
        self.pos_sin_dim = 2 * self.num_pos_freqs
        self.in_dim = (
            self.sketch_dim * 2 + 3 + 1 + self.pos_sin_dim + self.slot_id_dim
        )

        self.slot_proj = nn.Sequential(
            nn.Linear(self.in_dim, self.d_flow),
            nn.LayerNorm(self.d_flow),
            nn.SiLU(),
            nn.Linear(self.d_flow, self.d_flow),
            nn.LayerNorm(self.d_flow),
        )
        # Dedicated sinusoidal positional alignment residual matching canvas `rel_pos` basis
        self.pos_align_proj = nn.Sequential(
            nn.Linear(self.pos_sin_dim, self.d_flow),
            nn.SiLU(),
            nn.Linear(self.d_flow, self.d_flow),
        )

    def forward(
        self,
        unfold_out: Dict[str, torch.Tensor],
        slot_gate_threshold: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        required_keys = (
            "gate_logits_l1",
            "c_hat_l1",
            "gate_logits_l2",
            "u_hat_l2",
            "pos_hat_l2",
        )
        for key in required_keys:
            if key not in unfold_out:
                raise KeyError(
                    f"HolographicSlotConditioner requires '{key}' in unfold_out dict, "
                    f"got keys={sorted(unfold_out.keys())}"
                )

        def _clean(t: torch.Tensor) -> torch.Tensor:
            out = t.clone() if t.is_inference() else t
            return out.float()

        gate_logits_l1 = _clean(unfold_out["gate_logits_l1"])  # (B, B1)
        c_hat_l1 = _clean(unfold_out["c_hat_l1"])              # (B, B1, D_s)
        gate_logits_l2 = _clean(unfold_out["gate_logits_l2"])  # (B, B1, M2)
        u_hat_l2 = _clean(unfold_out["u_hat_l2"])              # (B, B1, M2, D_s)
        pos_hat_l2 = _clean(unfold_out["pos_hat_l2"])          # (B, B1, M2)

        bsz, b1, m2 = gate_logits_l2.shape
        k = b1 * m2
        if k != self.num_slots:
            raise ValueError(
                f"Unfolded leaf count {b1}x{m2}={k} does not match conditioner num_slots={self.num_slots}"
            )
        device = gate_logits_l2.device
        thresh = self.slot_gate_threshold if slot_gate_threshold is None else float(slot_gate_threshold)

        with _fp32_autocast_off(device):
            c_l1_exp = (
                c_hat_l1.unsqueeze(2)
                .expand(bsz, b1, m2, self.sketch_dim)
                .reshape(bsz, k, self.sketch_dim)
            )
            c_l1_u = F.normalize(c_l1_exp, p=2, dim=-1, eps=1e-6)
            u_l2_u = F.normalize(u_hat_l2.reshape(bsz, k, self.sketch_dim), p=2, dim=-1, eps=1e-6)

            p_l1 = torch.sigmoid(
                gate_logits_l1.unsqueeze(2).expand(bsz, b1, m2).reshape(bsz, k)
            )
            p_l2 = torch.sigmoid(gate_logits_l2.reshape(bsz, k))
            p_joint = p_l1 * p_l2

            pos_l2 = pos_hat_l2.reshape(bsz, k).clamp(0.0, 1.0)
            pos_sin = encode_sinusoidal_pos(pos_l2, self.pos_freqs)  # (B, K, 2*F)

            leaf_ids = torch.arange(k, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, k)
            slot_id_feat = self.slot_id_emb(leaf_ids).float()

            # Guarantee >= min_active_slots valid slots per sample (SDPA all-False safety)
            raw_active = p_l2 >= thresh
            k_min = min(self.min_active_slots, k)
            topk_idx = torch.topk(p_l2, k=k_min, dim=-1).indices
            topk_mask = torch.zeros_like(raw_active)
            topk_mask.scatter_(1, topk_idx, True)
            eff_active = raw_active | topk_mask

            # Ascending spatial ordering: active slots strictly left-to-right (0.0 -> 1.0),
            # inactive slots shifted by +2.0 to the back
            sort_key = torch.where(eff_active, pos_l2, pos_l2 + 2.0)
            sort_idx = torch.argsort(sort_key, dim=-1, stable=True)

            idx_vec = sort_idx.unsqueeze(-1).expand(bsz, k, self.sketch_dim)
            idx_sin = sort_idx.unsqueeze(-1).expand(bsz, k, self.pos_sin_dim)
            idx_sid = sort_idx.unsqueeze(-1).expand(bsz, k, self.slot_id_dim)

            c_l1_sorted = torch.gather(c_l1_u, 1, idx_vec)
            u_l2_sorted = torch.gather(u_l2_u, 1, idx_vec)
            p_l1_sorted = torch.gather(p_l1, 1, sort_idx)
            p_l2_sorted = torch.gather(p_l2, 1, sort_idx)
            p_joint_sorted = torch.gather(p_joint, 1, sort_idx)
            pos_l2_sorted = torch.gather(pos_l2, 1, sort_idx)
            pos_sin_sorted = torch.gather(pos_sin, 1, idx_sin)
            slot_id_sorted = torch.gather(slot_id_feat, 1, idx_sid)
            holo_valid = torch.gather(eff_active, 1, sort_idx)  # (B, K) bool

            fused = torch.cat(
                [
                    c_l1_sorted,
                    u_l2_sorted,
                    p_l1_sorted.unsqueeze(-1),
                    p_l2_sorted.unsqueeze(-1),
                    p_joint_sorted.unsqueeze(-1),
                    pos_l2_sorted.unsqueeze(-1),
                    pos_sin_sorted,
                    slot_id_sorted,
                ],
                dim=-1,
            )

            proj_dtype = self.slot_proj[0].weight.dtype
            h_slots = self.slot_proj(fused.to(dtype=proj_dtype)).float()
            h_pos = self.pos_align_proj(pos_sin_sorted.to(dtype=proj_dtype)).float()
            holo_tokens = (h_slots + 0.5 * h_pos) * p_l2_sorted.unsqueeze(-1)

            # Gate-weighted summary over active slots + soft active count for length prediction
            w = p_l2_sorted * holo_valid.float()
            w_denom = w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            holo_summary = (holo_tokens * w.unsqueeze(-1)).sum(dim=1) / w_denom  # (B, d_flow)
            active_count = p_l2.sum(dim=1, keepdim=True)  # (B, 1)
            hard_active_count = raw_active.float().sum(dim=1, keepdim=True)

        return {
            "holo_tokens": holo_tokens,
            "holo_valid": holo_valid,
            "holo_summary": holo_summary,
            "active_count": active_count,
            "hard_active_count": hard_active_count,
            "sorted_pos_l2": pos_l2_sorted,
            "sorted_p_l2": p_l2_sorted,
            "sorted_leaf_idx": sort_idx,
        }


# ---------------------------------------------------------------------------
# Core Module 2: HolographicClauseLengthPredictor
# ---------------------------------------------------------------------------


class HolographicClauseLengthPredictor(nn.Module):
    """
    Predicts target token length (including BOS/EOS) from `z_god_wht`, `ctx_tokens`,
    and (when `use_holo=True` in `holo_unfold` mode) `holo_summary` + `active_count`.
    """

    def __init__(
        self,
        d_model: int = 1024,
        z_dim: int = 1024,
        d_flow: int = 512,
        hidden_dim: int = 256,
        use_holo: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.z_dim = int(z_dim)
        self.d_flow = int(d_flow)
        self.hidden_dim = int(hidden_dim)
        self.use_holo = bool(use_holo)

        self.g_proj = nn.Sequential(
            nn.LayerNorm(self.z_dim),
            nn.Linear(self.z_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.c_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.hidden_dim),
            nn.SiLU(),
        )
        if self.use_holo:
            self.holo_norm = nn.LayerNorm(self.d_flow)
            self.h_proj = nn.Sequential(
                nn.Linear(self.d_flow + 1, self.hidden_dim),
                nn.SiLU(),
            )
            in_cat = self.hidden_dim * 3
        else:
            self.holo_norm = None
            self.h_proj = None
            in_cat = self.hidden_dim * 2

        self.head = nn.Sequential(
            nn.Linear(in_cat, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        nn.init.constant_(self.head[-1].bias, 24.0)

    def forward(
        self,
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
        holo_summary: Optional[torch.Tensor] = None,
        active_count: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c_mask = (ctx_mask > 0).float().unsqueeze(-1)
        ctx_mean = (ctx_tokens.float() * c_mask).sum(dim=1) / c_mask.sum(dim=1).clamp(min=1.0)

        feats = [
            self.g_proj(z_god_wht.float()),
            self.c_proj(ctx_mean),
        ]
        if self.use_holo:
            assert self.holo_norm is not None and self.h_proj is not None
            b = z_god_wht.size(0)
            dev = z_god_wht.device
            if holo_summary is None:
                h_sum = torch.zeros(b, self.d_flow, dtype=torch.float32, device=dev)
            else:
                h_sum = self.holo_norm(holo_summary.float())
            if active_count is None:
                ac = torch.zeros(b, 1, dtype=torch.float32, device=dev)
            else:
                ac = active_count.float()
                if ac.dim() == 1:
                    ac = ac.unsqueeze(-1)
                ac = ac / 16.0
            feats.append(self.h_proj(torch.cat([h_sum, ac], dim=-1)))

        raw = self.head(torch.cat(feats, dim=-1)).squeeze(-1)
        return F.softplus(raw) + 2.0


# ---------------------------------------------------------------------------
# Core Module 3: HolographicBrocaWaveFlowLeftBrain (Strict 32-D Isolation)
# ---------------------------------------------------------------------------


class HolographicBrocaWaveFlowLeftBrain(nn.Module):
    """
    Phase 4 v3 Holographic-Conditioned Left Brain operating STRICTLY in 32-D whitened `h_sub`
    (zero 992-D output leakage) with sinusoidal canvas `rel_pos` alignment and 3 controlled
    conditioning ablation modes:
      - `holo_unfold` (Default / Gate 3 Primary):
            kv_bank = [global_intent_tokens(4 from z_god_wht), holo_tokens(32), ctx_tokens]
      - `flat_zgod` (`#075` Control):
            kv_bank = [global_intent_tokens(4 from z_god_wht), ctx_tokens]
      - `oracle_h_tokens` (`#075` Sec. 5 Upper-Bound Diagnostic):
            kv_bank = [global_intent_tokens(4 from z_god_wht), proj(h_tokens_perp_992d), ctx_tokens]
            where `h_tokens_perp_992d = h - (h @ Q.T) @ Q` strictly projects out the 32-D
            character subspace spanned by orthonormalized `W_sub`.
    """

    def __init__(
        self,
        cond_mode: str = "holo_unfold",
        proto_unit: Optional[torch.Tensor] = None,
        tok_emb_unit: Optional[torch.Tensor] = None,
        sub_mean: Optional[torch.Tensor] = None,
        sub_std: Optional[torch.Tensor] = None,
        w_sub: Optional[torch.Tensor] = None,
        vocab_size: int = 8000,
        d_sub: int = 32,
        d_model: int = 1024,
        z_dim: int = 1024,
        d_flow: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        max_seq_len: int = 128,
        num_pos_freqs: int = 8,
        init_proto_temp: float = 21.5,
        committed_drop_prob: float = 0.10,
    ):
        super().__init__()
        if cond_mode not in VALID_COND_MODES:
            raise ValueError(
                f"Unknown cond_mode={cond_mode!r}; expected one of {VALID_COND_MODES}"
            )
        self.cond_mode = str(cond_mode)
        self.d_sub = int(d_sub)
        self.d_model = int(d_model)
        self.z_dim = int(z_dim)
        self.d_flow = int(d_flow)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.n_intent_tokens = 4
        self.num_pos_freqs = int(num_pos_freqs)
        self.committed_drop_prob = float(committed_drop_prob)

        if proto_unit is None:
            proto_unit = F.normalize(
                torch.randn(vocab_size, self.d_sub, dtype=torch.float32), p=2, dim=-1
            )
        else:
            proto_unit = F.normalize(proto_unit.detach().float(), p=2, dim=-1)
        self.vocab_size = int(proto_unit.size(0))

        if tok_emb_unit is None:
            tok_emb_buf = F.normalize(
                torch.randn(self.vocab_size, self.d_model, dtype=torch.float32), p=2, dim=-1
            ).to(dtype=torch.float16)
        else:
            tok_emb_buf = F.normalize(tok_emb_unit.detach().float(), p=2, dim=-1).to(
                dtype=torch.float16
            )

        if sub_mean is None:
            sub_mean = torch.zeros(self.d_sub, dtype=torch.float32)
        if sub_std is None:
            sub_std = torch.ones(self.d_sub, dtype=torch.float32)

        if w_sub is None:
            gen = torch.Generator(device="cpu").manual_seed(2089)
            w_sub_ortho = orthonormalize_subspace_rows(
                torch.randn(self.d_sub, self.d_model, dtype=torch.float32, generator=gen)
            )
        else:
            w_sub_ortho = orthonormalize_subspace_rows(w_sub)

        self.register_buffer("proto_unit", proto_unit)
        self.register_buffer("tok_emb_unit", tok_emb_buf)
        self.register_buffer("sub_mean", sub_mean.detach().float())
        self.register_buffer("sub_std", sub_std.detach().float().clamp(min=1e-4))
        self.register_buffer("w_sub_ortho", w_sub_ortho)
        self.register_buffer("pos_freqs", build_pos_freqs(self.num_pos_freqs), persistent=False)

        # Canvas slot inputs: [x_t (32), x1_sc (32), sc_flag (1), locked_mask (1), rel_pos (1)]
        self.slot_in_proj = nn.Linear(self.d_sub * 2 + 3, self.d_flow)
        # Sinusoidal canvas rel_pos projection matching HolographicSlotConditioner frequency basis
        self.canvas_pos_proj = nn.Sequential(
            nn.Linear(2 * self.num_pos_freqs, self.d_flow),
            nn.SiLU(),
            nn.Linear(self.d_flow, self.d_flow),
        )
        self.committed_tok_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_flow),
            nn.LayerNorm(self.d_flow),
        )

        # Global intent strictly from single z_god_wht (zero s_pool shortcut!)
        self.intent_proj = nn.Linear(self.z_dim, self.d_flow)
        self.intent_mem_proj = nn.Linear(self.d_flow, self.n_intent_tokens * self.d_flow)
        self.intent_mem_pos = nn.Parameter(
            torch.randn(1, self.n_intent_tokens, self.d_flow) * 0.02
        )
        self.time_embed = TimestepEmbedder(self.d_flow)
        self.ctx_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_flow),
            nn.LayerNorm(self.d_flow),
        )

        # Mode-specific oracle projection (strictly operates on 992-D complement h_perp)
        if self.cond_mode == "oracle_h_tokens":
            self.oracle_proj = nn.Sequential(
                nn.Linear(self.d_model, self.d_flow),
                nn.LayerNorm(self.d_flow),
            )
        else:
            self.oracle_proj = None

        self.blocks = nn.ModuleList(
            [
                WaveFlowBlock(d_flow=self.d_flow, n_heads=self.n_heads, max_seq_len=max_seq_len)
                for _ in range(self.n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(self.d_flow)
        self.out_32 = nn.Linear(self.d_flow, self.d_sub)
        self.proto_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.proto_temp = nn.Parameter(torch.tensor(float(init_proto_temp), dtype=torch.float32))
        self.valid_gate_head = nn.Linear(self.d_flow, 1)

    def whiten_sub(self, x_phys: torch.Tensor) -> torch.Tensor:
        mean = self.sub_mean.to(dtype=x_phys.dtype, device=x_phys.device)
        std = self.sub_std.to(dtype=x_phys.dtype, device=x_phys.device)
        return (x_phys - mean) / std

    def unwhiten_sub(self, x_wht: torch.Tensor) -> torch.Tensor:
        mean = self.sub_mean.to(dtype=x_wht.dtype, device=x_wht.device)
        std = self.sub_std.to(dtype=x_wht.dtype, device=x_wht.device)
        return x_wht * std + mean

    def project_oracle_perp(self, h_tokens: torch.Tensor) -> torch.Tensor:
        """Projects `h_tokens` into the 992-D orthogonal complement of `W_sub`."""
        return project_out_char_subspace(h_tokens, self.w_sub_ortho)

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
            raise ValueError(
                f"Cannot broadcast 1D tensor of shape {tuple(out.shape)} to ({b}, {l})"
            )
        if out.dim() == 2:
            if out.shape == (b, l):
                return out
            if out.shape in ((b, 1), (1, l), (1, 1)):
                return out.expand(b, l)
            raise ValueError(
                f"Cannot broadcast 2D tensor of shape {tuple(out.shape)} to ({b}, {l})"
            )
        if out.dim() == 3 and out.size(-1) == 1:
            return out.squeeze(-1).expand(b, l)
        raise ValueError(f"Unsupported slot tensor shape {tuple(out.shape)} for ({b}, {l})")

    def forward(
        self,
        x_t: torch.Tensor,
        t_slot: torch.Tensor,
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
        holo_tokens: Optional[torch.Tensor] = None,
        holo_valid: Optional[torch.Tensor] = None,
        oracle_h_tokens: Optional[torch.Tensor] = None,
        oracle_mask: Optional[torch.Tensor] = None,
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

        # Sinusoidal canvas position alignment matching HolographicSlotConditioner's pos_hat_l2 basis
        rel_pos_sin = encode_sinusoidal_pos(rel_pos.clamp(0.0, 1.5), self.pos_freqs)
        h = h + self.canvas_pos_proj(rel_pos_sin.to(dtype=h.dtype))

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

        # Global intent strictly from single z_god_wht
        intent_feat = self.intent_proj(z_god_wht.to(dtype=h.dtype))
        t_slot_emb = self.time_embed(t_slot_bl.reshape(-1)).view(b, l, self.d_flow).to(dtype=h.dtype)
        cond = intent_feat.unsqueeze(1) + t_slot_emb

        intent_tokens = self.intent_mem_proj(F.silu(intent_feat)).view(
            b, self.n_intent_tokens, self.d_flow
        )
        intent_tokens = intent_tokens + self.intent_mem_pos.to(dtype=intent_tokens.dtype)
        intent_valid = torch.ones(b, self.n_intent_tokens, dtype=torch.bool, device=device)

        ctx_proj = self.ctx_proj(ctx_tokens.to(dtype=intent_tokens.dtype)).to(
            dtype=intent_tokens.dtype
        )
        ctx_valid = ctx_mask.to(device=device) > 0

        aux: Dict[str, torch.Tensor] = {}
        if self.cond_mode == "holo_unfold":
            if holo_tokens is None or holo_valid is None:
                raise ValueError(
                    "cond_mode='holo_unfold' requires holo_tokens and holo_valid from HolographicSlotConditioner"
                )
            ht = holo_tokens.to(device=device, dtype=intent_tokens.dtype)
            hv = holo_valid.to(device=device, dtype=torch.bool)
            kv_bank = torch.cat([intent_tokens, ht, ctx_proj], dim=1)
            kv_valid = torch.cat([intent_valid, hv, ctx_valid], dim=1)
        elif self.cond_mode == "flat_zgod":
            kv_bank = torch.cat([intent_tokens, ctx_proj], dim=1)
            kv_valid = torch.cat([intent_valid, ctx_valid], dim=1)
        else:  # oracle_h_tokens
            assert self.oracle_proj is not None
            if oracle_h_tokens is None:
                raise ValueError("cond_mode='oracle_h_tokens' requires oracle_h_tokens")
            if oracle_mask is None:
                oracle_mask = torch.ones(
                    b, oracle_h_tokens.size(1), dtype=torch.float32, device=device
                )
            h_perp = self.project_oracle_perp(oracle_h_tokens.to(device=device))
            o_mask_bool = oracle_mask.to(device=device) > 0
            h_perp = h_perp * o_mask_bool.unsqueeze(-1).to(dtype=h_perp.dtype)
            oracle_kv = self.oracle_proj(h_perp.to(dtype=intent_tokens.dtype)).to(
                dtype=intent_tokens.dtype
            )
            kv_bank = torch.cat([intent_tokens, oracle_kv, ctx_proj], dim=1)
            kv_valid = torch.cat([intent_valid, o_mask_bool, ctx_valid], dim=1)
            aux["oracle_h_perp"] = h_perp

        for block in self.blocks:
            h = block(h, cond, kv_bank, kv_valid, canvas_mask)

        h_final = self.final_norm(h)

        # Readout (#047) strictly in float32 physical 32-D character space
        with _fp32_autocast_off(device):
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

        aux["h_raw"] = h_raw
        aux["h_phys"] = h_phys
        return x1_pred, valid_gate_logits, aux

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
        Decodes active block `[s_b, e_b)` into discrete token IDs, confidences, and combined
        validity probabilities using `Translator32D` (or nearest prototype fallback).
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
        z_god_wht: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_mask: torch.Tensor,
        holo_cond: Optional[Dict[str, torch.Tensor]] = None,
        unfold_out: Optional[Dict[str, torch.Tensor]] = None,
        slot_conditioner: Optional[HolographicSlotConditioner] = None,
        oracle_h_tokens: Optional[torch.Tensor] = None,
        oracle_mask: Optional[torch.Tensor] = None,
        mode: str = "wave_2plus1",
        block_size: int = 6,
        t_draft: float = 0.45,
        draft_steps: int = 4,
        block_steps: int = 5,
        ode_steps_1shot: int = 12,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        length_predictor: Optional[HolographicClauseLengthPredictor] = None,
        translator: Optional[ContinuousToTextTranslator32D] = None,
        tokenizer: Optional[CharTokenizer] = None,
        max_target_len: int = 88,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        if mode not in ("parallel_1shot", "b1_blockwise", "wave_2plus1"):
            raise ValueError(f"Unknown sample mode '{mode}'")

        was_training = self.training
        self.eval()
        sc_was_training = False
        if slot_conditioner is not None:
            sc_was_training = slot_conditioner.training
            slot_conditioner.eval()
        t_was_training = False
        if translator is not None:
            t_was_training = translator.training
            translator.eval()

        device = z_god_wht.device
        b = z_god_wht.size(0)
        amp_ctx, _ = get_amp_context(device)

        if self.cond_mode == "holo_unfold" and holo_cond is None:
            if unfold_out is None or slot_conditioner is None:
                raise ValueError(
                    "sample() in cond_mode='holo_unfold' requires either `holo_cond` or "
                    "(`unfold_out` + `slot_conditioner`)."
                )
            holo_cond = slot_conditioner(unfold_out)

        holo_tokens = holo_cond["holo_tokens"] if holo_cond is not None else None
        holo_valid = holo_cond["holo_valid"] if holo_cond is not None else None
        holo_summary = holo_cond["holo_summary"] if holo_cond is not None else None
        active_count = holo_cond["active_count"] if holo_cond is not None else None

        if length_predictor is not None:
            pred_len_raw = length_predictor(
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                holo_summary=holo_summary,
                active_count=active_count,
            )
        else:
            pred_len_raw = torch.full((b,), 16.0, dtype=torch.float32, device=device)

        if use_true_len:
            if true_len is None:
                raise ValueError("true_len must be provided when use_true_len=True")
            l_ref = true_len.long().to(device).clamp(min=2, max=max_target_len)
        else:
            l_ref = pred_len_raw.round().long().clamp(min=2, max=max_target_len)

        # Bug Fix (#074/#075): Unified exact +6 canvas padding across BOTH use_true_len=True & False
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
                        z_god_wht=z_god_wht,
                        ctx_tokens=ctx_tokens,
                        ctx_mask=ctx_mask,
                        holo_tokens=holo_tokens,
                        holo_valid=holo_valid,
                        oracle_h_tokens=oracle_h_tokens,
                        oracle_mask=oracle_mask,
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
            saved_valid_logits = torch.full(
                (b, l_canvas_max), -10.0, dtype=torch.float32, device=device
            )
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
                            z_god_wht=z_god_wht,
                            ctx_tokens=ctx_tokens,
                            ctx_mask=ctx_mask,
                            holo_tokens=holo_tokens,
                            holo_valid=holo_valid,
                            oracle_h_tokens=oracle_h_tokens,
                            oracle_mask=oracle_mask,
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

            # Stage 1: Global Elastic Draft t: 0.0 -> t_draft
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
                        z_god_wht=z_god_wht,
                        ctx_tokens=ctx_tokens,
                        ctx_mask=ctx_mask,
                        holo_tokens=holo_tokens,
                        holo_valid=holo_valid,
                        oracle_h_tokens=oracle_h_tokens,
                        oracle_mask=oracle_mask,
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

            # Stage 2: Rolling Wave t: t_draft -> 1.0 with committed left & elastic right refresh
            x1_sc = x1_sc_draft if x1_sc_draft is not None else torch.zeros_like(x_cur)
            sc_flag_all = canvas_mask.clone()
            committed_ids = torch.full((b, l_canvas_max), pad_id, dtype=torch.long, device=device)
            committed_confs = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            committed_vprob = torch.zeros(b, l_canvas_max, dtype=torch.float32, device=device)
            saved_valid_logits = torch.full(
                (b, l_canvas_max), -10.0, dtype=torch.float32, device=device
            )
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
                            z_god_wht=z_god_wht,
                            ctx_tokens=ctx_tokens,
                            ctx_mask=ctx_mask,
                            holo_tokens=holo_tokens,
                            holo_valid=holo_valid,
                            oracle_h_tokens=oracle_h_tokens,
                            oracle_mask=oracle_mask,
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

                # Elastic right-draft refresh anchored on newly committed left prefix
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
            "cond_mode": self.cond_mode,
            "x1_pred": x_cur,
            "h_sub_gen": h_sub_gen,
            "valid_gate_logits": valid_gate_logits,
            "canvas_mask": canvas_mask,
            "pred_len": pred_len_raw,
            "l_item_canvas": l_item_canvas,
        }

        if translator is not None:
            if pred_ids_cached is None:
                vocab_logits, trans_valid_logits = translator(
                    h_sub_gen, apply_neighbor_jitter=False
                )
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
        if sc_was_training and slot_conditioner is not None:
            slot_conditioner.train()
        if was_training:
            self.train()
        return out


# ---------------------------------------------------------------------------
# Checkpoint Loading (Phase 1 v3, Phase 0 v4 Unfolder, Optional Translator32D)
# ---------------------------------------------------------------------------


def _resolve_phase1_v3_ckpt_dir(p1_ckpt: str) -> str:
    if not p1_ckpt:
        raise FileNotFoundError("Phase 1 v3 checkpoint path (--p1_ckpt) is empty.")
    if os.path.isfile(p1_ckpt):
        return p1_ckpt
    ok, _ = _is_valid_phase1_v3_ckpt_dir(p1_ckpt)
    if ok:
        return p1_ckpt
    if not os.path.isdir(p1_ckpt):
        raise FileNotFoundError(f"Phase 1 v3 checkpoint not found at: {p1_ckpt}")

    cands: List[Tuple[int, int, str]] = []
    for entry in sorted(os.listdir(p1_ckpt)):
        child = os.path.join(p1_ckpt, entry)
        ok_c, step_c = _is_valid_phase1_v3_ckpt_dir(child)
        if not ok_c:
            continue
        is_emerg = 0 if ("emergency" in entry) else 1
        cands.append((int(step_c or 0), is_emerg, child))
    if cands:
        cands.sort(key=lambda item: (item[0], item[1], item[2]))
        chosen = cands[-1][2]
        print(f"[P1 v3] Auto-resolved checkpoint: {chosen} (step={cands[-1][0]})", flush=True)
        return chosen

    raise FileNotFoundError(f"No valid Phase 1 v3 checkpoint found under: {p1_ckpt}")


def _infer_p1_v3_arch_from_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    vocab_size, d_model = int(sd["tok_emb.weight"].shape[0]), int(sd["tok_emb.weight"].shape[1])
    d_sub = int(sd["char_subspace_proj.weight"].shape[0])
    z_dim = int(sd["holo_pooler.glob_lin.weight"].shape[0])
    num_slots = int(sd["holo_pooler.holo_dict"].shape[0])
    slot_code_dim = int(sd["holo_pooler.holo_dict"].shape[1])
    num_pos_freqs = int(sd["holo_pooler.pos_mlp.0.weight"].shape[1]) // 2
    layer_indices = {
        int(m.group(1))
        for k in sd.keys()
        for m in [re.match(r"^layers\.(\d+)\.", k)]
        if m is not None
    }
    n_layers = (max(layer_indices) + 1) if layer_indices else 6
    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_heads": 8 if d_model % 8 == 0 else max(1, d_model // 64),
        "n_layers": n_layers,
        "z_dim": z_dim,
        "d_sub": d_sub,
        "num_slots": num_slots,
        "slot_code_dim": slot_code_dim,
        "num_pos_freqs": num_pos_freqs,
    }


def load_frozen_phase1_v3_encoder(
    p1_ckpt: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Loads frozen Phase 1 v3 `HolographicCharEncoderV3CUDA` plus `proto_unit`, `logit_scale`,
    `tok_emb_unit`, and `w_sub` from either a standard Phase 1 v3 checkpoint directory or a
    compact `.pt` bundle.
    """
    resolved = _resolve_phase1_v3_ckpt_dir(p1_ckpt)
    arch_cfg: Dict[str, Any] = {}
    ca_state: Optional[Dict[str, torch.Tensor]] = None
    teacher_ckpt_hint: Optional[str] = None
    global_step = 0

    if os.path.isfile(resolved):
        ckpt = _torch_load_compat(resolved, map_location="cpu")
        if "config" in ckpt and isinstance(ckpt["config"], dict):
            arch_cfg = dict(ckpt["config"])
        sd = ckpt.get("student_state") or ckpt.get("state_dict") or ckpt
        if not arch_cfg:
            arch_cfg = _infer_p1_v3_arch_from_state_dict(sd)
        arch_cfg.pop("version", None)
        encoder = HolographicCharEncoderV3CUDA(**arch_cfg)
        encoder.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        ca_state = ckpt.get("char_anchor_head_state")
        global_step = int(ckpt.get("global_step", 0))
        teacher_ckpt_hint = ckpt.get("teacher_ckpt")
    else:
        stats_path = os.path.join(resolved, "char_subspace_stats.pt")
        if os.path.isfile(stats_path):
            st_meta = _torch_load_compat(stats_path, map_location="cpu")
            if isinstance(st_meta, dict):
                if isinstance(st_meta.get("arch_config"), dict):
                    arch_cfg = dict(st_meta["arch_config"])
                teacher_ckpt_hint = st_meta.get("teacher_ckpt")
                if st_meta.get("global_step") is not None:
                    global_step = int(st_meta["global_step"])

        if not arch_cfg:
            stu_pt = os.path.join(resolved, "student.pt")
            if os.path.isfile(stu_pt):
                arch_cfg = _infer_p1_v3_arch_from_state_dict(
                    _torch_load_compat(stu_pt, map_location="cpu")
                )
            else:
                from safetensors.torch import load_file as load_safetensors_file

                for fn in (
                    "phase1_v3_charencoder.safetensors",
                    "phase1_charencoder.safetensors",
                    "student.safetensors",
                ):
                    fp = os.path.join(resolved, fn)
                    if os.path.isfile(fp):
                        arch_cfg = _infer_p1_v3_arch_from_state_dict(load_safetensors_file(fp))
                        break

        arch_cfg.pop("version", None)
        encoder = HolographicCharEncoderV3CUDA(**arch_cfg)
        meta = load_phase1_v3_checkpoint(resolved, encoder, device=torch.device("cpu"))
        if global_step == 0:
            global_step = int(meta.get("global_step", 0))

        ca_path = os.path.join(resolved, "char_anchor_head.pt")
        if os.path.isfile(ca_path) and os.path.getsize(ca_path) > 0:
            ca_state = _torch_load_compat(ca_path, map_location="cpu")

    encoder = encoder.float().to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    if ca_state is not None and "char_prototypes" in ca_state:
        proto_unit = F.normalize(ca_state["char_prototypes"].float(), p=2, dim=-1)
        logit_scale = float(
            ca_state.get("logit_scale", torch.tensor(20.0)).float().clamp(1.0, 60.0).item()
        )
    else:
        with torch.no_grad():
            all_ids = torch.arange(encoder.vocab_size, device=device, dtype=torch.long)
            emb_u = encoder.get_normalized_embeddings(all_ids)
            h_mean = encoder.char_token_mean.detach().to(device=device, dtype=emb_u.dtype)
            proto_raw = encoder.char_subspace_proj(emb_u - h_mean).float().cpu()
            proto_unit = F.normalize(proto_raw, p=2, dim=-1, eps=1e-6)
        logit_scale = 20.0

    tok_emb_unit = F.normalize(encoder.tok_emb.weight.detach().float().cpu(), p=2, dim=-1)
    w_sub = encoder.char_subspace_proj.weight.detach().float().cpu()

    return {
        "ckpt_path": resolved,
        "global_step": global_step,
        "teacher_ckpt_hint": teacher_ckpt_hint,
        "encoder": encoder,
        "proto_unit": proto_unit,
        "logit_scale": logit_scale,
        "tok_emb_unit": tok_emb_unit,
        "w_sub": w_sub,
    }


def load_frozen_phase0_v4_unfolder(
    p0_ckpt: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Loads frozen `HierarchicalGodUnfolderV4CUDA` via `load_frozen_phase0_v4_teacher` (preferred)
    with resilient direct fallback if only `god_unfolder_v4.pt` is provided.
    """
    try:
        teacher = load_frozen_phase0_v4_teacher(p0_ckpt, device=device)
        unfolder = teacher["god_unfolder_v4"].float().to(device).eval()
        for p in unfolder.parameters():
            p.requires_grad_(False)
        return {
            "ckpt_path": teacher["ckpt_dir"],
            "global_step": int(teacher["global_step"]),
            "arch": dict(teacher["arch"]),
            "god_unfolder": unfolder,
        }
    except FileNotFoundError:
        pass

    unf_file = p0_ckpt if os.path.isfile(p0_ckpt) else os.path.join(p0_ckpt, "god_unfolder_v4.pt")
    if not os.path.isfile(unf_file):
        raise FileNotFoundError(
            f"Could not locate Phase 0 v4 unfolder checkpoint (`god_unfolder_v4.pt`) at: {p0_ckpt}"
        )

    unf_sd = _torch_load_compat(unf_file, map_location="cpu")
    b1, z_dim, h_dim = (
        int(unf_sd["W_q1"].shape[0]),
        int(unf_sd["W_q1"].shape[1]),
        int(unf_sd["W_q1"].shape[2]),
    )
    m2 = int(unf_sd["W_q2"].shape[1])
    sketch_dim = int(unf_sd["l1_vec_head.lin.weight"].shape[0])

    unfolder = HierarchicalGodUnfolderV4CUDA(
        z_dim=z_dim,
        num_l1_buckets=b1,
        num_l2_subbuckets=m2,
        sketch_dim=sketch_dim,
        hidden_dim=h_dim,
        unmix_steps=2,
    )
    unfolder.load_state_dict({k: v.float() for k, v in unf_sd.items()}, strict=True)
    unfolder = unfolder.float().to(device).eval()
    for p in unfolder.parameters():
        p.requires_grad_(False)

    return {
        "ckpt_path": unf_file,
        "global_step": 0,
        "arch": {
            "z_dim": z_dim,
            "num_l1_buckets": b1,
            "num_l2_subbuckets": m2,
            "sketch_dim": sketch_dim,
            "unfolder_hidden_dim": h_dim,
        },
        "god_unfolder": unfolder,
    }


def load_pretrained_translator_32d(
    translator_ckpt: str,
    d_sub: int,
    vocab_size: int,
    device: torch.device,
    fallback_hidden_dim: int = 256,
) -> ContinuousToTextTranslator32D:
    """
    Loads a pre-trained Phase 2 v3 `ContinuousToTextTranslator32D` checkpoint (file,
    canonical `#088` directory containing `translator_32d.safetensors` / `translator_32d.pt`,
    or parent directory containing `translator_32d_best` / `*_step_*`), moves it to `device`,
    sets `.eval()`, and freezes all parameters.
    """
    file_names = (
        "translator_32d.safetensors",
        "translator_32d.pt",
        "phase2_translator_v3.safetensors",
        "phase2_translator_v3.pt",
        "translator_v3.safetensors",
        "translator_v3.pt",
        "translator.safetensors",
        "translator.pt",
    )

    resolved_path: Optional[str] = None
    if os.path.isfile(translator_ckpt):
        resolved_path = translator_ckpt
    elif os.path.isdir(translator_ckpt):
        for fn in file_names:
            cand = os.path.join(translator_ckpt, fn)
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                resolved_path = translator_ckpt if fn.startswith("translator_32d.") else cand
                break
        if resolved_path is None:
            # Scan subdirectories (prefer *_best, else highest step_*)
            sub_cands: List[Tuple[int, int, str]] = []
            for entry in sorted(os.listdir(translator_ckpt)):
                sub = os.path.join(translator_ckpt, entry)
                if not os.path.isdir(sub):
                    continue
                for fn in file_names:
                    fp = os.path.join(sub, fn)
                    if os.path.isfile(fp) and os.path.getsize(fp) > 0:
                        is_best = 1 if (entry == "best" or entry.endswith("_best")) else 0
                        m = re.search(r"step_(\d+)$", entry)
                        step_v = int(m.group(1)) if m else 0
                        target_entry = sub if fn.startswith("translator_32d.") else fp
                        sub_cands.append((is_best, step_v, target_entry))
                        break
            if sub_cands:
                sub_cands.sort(key=lambda item: (item[0], item[1], item[2]))
                resolved_path = sub_cands[-1][2]

    if resolved_path is None:
        raise FileNotFoundError(f"Pre-trained Translator32D checkpoint not found: {translator_ckpt}")

    # Prefer canonical #088 loader when available
    if _load_translator_v3_checkpoint is not None:
        try:
            translator, meta = _load_translator_v3_checkpoint(resolved_path, device=device)
            translator = translator.float().to(device).eval()
            for p in translator.parameters():
                p.requires_grad_(False)
            print(
                f"[Translator32D] Loaded canonical Phase 2 v3 checkpoint from "
                f"{meta.get('ckpt_path', resolved_path)} (step={meta.get('global_step', 0)})",
                flush=True,
            )
            return translator
        except (FileNotFoundError, ValueError, KeyError):
            pass

    target_file = resolved_path
    if os.path.isdir(target_file):
        for fn in file_names:
            cand = os.path.join(target_file, fn)
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                target_file = cand
                break

    if target_file.endswith(".safetensors"):
        from safetensors.torch import load_file as load_safetensors_file

        raw = load_safetensors_file(target_file)
    else:
        raw = _torch_load_compat(target_file, map_location="cpu")

    if isinstance(raw, dict) and any(
        k in raw for k in ("model_state_dict", "model_state", "translator_state", "state_dict")
    ):
        sd = (
            raw.get("model_state_dict")
            or raw.get("model_state")
            or raw.get("translator_state")
            or raw.get("state_dict")
        )
    else:
        sd = raw

    hidden_dim = fallback_hidden_dim
    eff_d_sub = d_sub
    eff_vocab = vocab_size
    if "anchor_proj.weight" in sd:
        hidden_dim = int(sd["anchor_proj.weight"].shape[0])
        eff_d_sub = int(sd["anchor_proj.weight"].shape[1])
    if "vocab_head.weight" in sd:
        eff_vocab = int(sd["vocab_head.weight"].shape[0])

    translator = ContinuousToTextTranslator32D(
        d_sub=eff_d_sub, hidden_dim=hidden_dim, vocab_size=eff_vocab
    )
    translator.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    translator = translator.float().to(device).eval()
    for p in translator.parameters():
        p.requires_grad_(False)
    print(
        f"[Translator32D] Loaded pre-trained checkpoint from {target_file} "
        f"(d_sub={eff_d_sub}, hidden={hidden_dim}, vocab={eff_vocab})",
        flush=True,
    )
    return translator


# ---------------------------------------------------------------------------
# Corpus Loader (Auto-Discover `corpus_planb_50k.jsonl` or Parquet Fallback)
# ---------------------------------------------------------------------------


def _auto_discover_corpus_jsonl(corpus_path: Optional[str]) -> Optional[str]:
    if corpus_path:
        if os.path.isfile(corpus_path) and os.path.getsize(corpus_path) > 0:
            return corpus_path
        ws_cand = os.path.join(_REPO_ROOT, corpus_path)
        if os.path.isfile(ws_cand) and os.path.getsize(ws_cand) > 0:
            return ws_cand
        raise FileNotFoundError(f"Explicit --corpus_path not found: {corpus_path}")

    for cand in DEFAULT_CORPUS_CANDIDATES:
        full = cand if os.path.isabs(cand) else os.path.join(_REPO_ROOT, cand)
        if os.path.isfile(full) and os.path.getsize(full) > 0:
            return full
    return None


def _build_splits_from_parquet(
    parquet_path: str,
    n_train: int = 50000,
    n_val: int = 1000,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(
            f"Neither `corpus_planb_50k.jsonl` nor fallback Parquet `{parquet_path}` exists."
        )

    texts: List[str] = []
    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(parquet_path)
        col_name = "chunks" if "chunks" in tbl.column_names else tbl.column_names[0]
        texts = [str(x).strip() for x in tbl[col_name].to_pylist()]
    except ImportError:
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        col_name = "chunks" if "chunks" in df.columns else df.columns[0]
        texts = [str(x).strip() for x in df[col_name].tolist()]

    # Build contiguous (ctx, target) pairs from disjoint prefix (train) and tail (val)
    val_start = max(len(texts) - max(n_val * 4, 4000), len(texts) // 2)
    rng = random.Random(seed)

    def _collect(lo: int, hi: int, split_name: str, limit: int) -> List[dict]:
        short_recs: List[dict] = []
        long_recs: List[dict] = []
        for idx in range(max(lo, 1), min(hi, len(texts))):
            tgt = texts[idx]
            ctx = texts[idx - 1]
            if len(tgt) < 6 or len(tgt) > 84 or len(ctx) < 2:
                continue
            rec = {
                "doc_id": f"{split_name}_{idx}",
                "split": split_name,
                "domain": "general",
                "ctx_text": ctx,
                "target_text": tgt,
            }
            if len(tgt) <= 30:
                short_recs.append(rec)
            else:
                long_recs.append(rec)
            if len(short_recs) >= limit and len(long_recs) >= limit:
                break
        rng.shuffle(short_recs)
        rng.shuffle(long_recs)
        target_long = min(len(long_recs), int(round(limit * 0.30)))
        target_short = min(len(short_recs), limit - target_long)
        picked = short_recs[:target_short] + long_recs[:target_long]
        if len(picked) < limit:
            rem = short_recs[target_short:] + long_recs[target_long:]
            picked.extend(rem[: limit - len(picked)])
        rng.shuffle(picked)
        return picked[:limit]

    return {
        "train": _collect(1, val_start, "train", n_train),
        "val": _collect(val_start + 1, len(texts), "val", n_val),
    }


def load_corpus_splits(
    corpus_path: Optional[str] = None,
    parquet_path: Optional[str] = None,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    seed: int = 42,
) -> Tuple[Dict[str, List[dict]], str]:
    found_jsonl = _auto_discover_corpus_jsonl(corpus_path)
    if found_jsonl is not None:
        splits: Dict[str, List[dict]] = {"train": [], "val": []}
        with open(found_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sp = rec.get("split", "")
                if sp in splits:
                    splits[sp].append(rec)
        source_desc = found_jsonl
    else:
        pq_path = parquet_path or "data/Basic_ZH/chunked_mixed_omni.parquet"
        pq_resolved = resolve_or_fetch_parquet_path(pq_path, None, {})
        splits = _build_splits_from_parquet(
            pq_resolved,
            n_train=max_train_samples if max_train_samples > 0 else 50000,
            n_val=max_val_samples if max_val_samples > 0 else 1000,
            seed=seed,
        )
        source_desc = pq_resolved

    if max_train_samples > 0:
        splits["train"] = splits["train"][:max_train_samples]
    if max_val_samples > 0:
        splits["val"] = splits["val"][:max_val_samples]
    return splits, source_desc


# ---------------------------------------------------------------------------
# GPU-Resident 50k Cache (with Pre-Unfolded Holographic Slots)
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_records_split(
    recs: List[dict],
    encoder: HolographicCharEncoderV3CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    tokenizer: Any,
    device: torch.device,
    max_target_len: int,
    max_ctx_len: int,
    encode_batch_size: int = 256,
) -> Dict[str, Any]:
    """
    Pre-encodes `target_h_sub`, `target_z_god`, `unfold_*` (from frozen `HierarchicalGodUnfolderV4CUDA`),
    and symmetrically int8-quantized `ctx_h_q` on `device` for zero-bottleneck 50k training.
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

    max_ctx_actual = max(int(ctx_len_cpu.max().item()) if n > 0 else 1, 1)
    ctx_ids = ctx_ids[:, :max_ctx_actual]

    b1 = int(god_unfolder.num_l1_buckets)
    m2 = int(god_unfolder.num_l2_subbuckets)
    d_s = int(god_unfolder.sketch_dim)

    target_h_sub = torch.zeros((n, max_target_len, encoder.d_sub), dtype=torch.float16, device=device)
    target_z_god = torch.zeros((n, encoder.z_dim), dtype=torch.float16, device=device)

    unfold_gate_logits_l1 = torch.zeros((n, b1), dtype=torch.float16, device=device)
    unfold_c_hat_l1 = torch.zeros((n, b1, d_s), dtype=torch.float16, device=device)
    unfold_pos_hat_l1 = torch.zeros((n, b1), dtype=torch.float16, device=device)
    unfold_gate_logits_l2 = torch.zeros((n, b1, m2), dtype=torch.float16, device=device)
    unfold_u_hat_l2 = torch.zeros((n, b1, m2, d_s), dtype=torch.float16, device=device)
    unfold_pos_hat_l2 = torch.zeros((n, b1, m2), dtype=torch.float16, device=device)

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

        z_god_f32 = t_out["z_god"].float()
        target_z_god[s:e] = z_god_f32.to(dtype=torch.float16)

        with _fp32_autocast_off(device):
            unf_b = god_unfolder(z_god_f32)
        unfold_gate_logits_l1[s:e] = unf_b["gate_logits_l1"].to(dtype=torch.float16)
        unfold_c_hat_l1[s:e] = unf_b["c_hat_l1"].to(dtype=torch.float16)
        unfold_pos_hat_l1[s:e] = unf_b["pos_hat_l1"].to(dtype=torch.float16)
        unfold_gate_logits_l2[s:e] = unf_b["gate_logits_l2"].to(dtype=torch.float16)
        unfold_u_hat_l2[s:e] = unf_b["u_hat_l2"].to(dtype=torch.float16)
        unfold_pos_hat_l2[s:e] = unf_b["pos_hat_l2"].to(dtype=torch.float16)

        c_f32 = torch.where(
            (c_msk_b > 0).unsqueeze(-1), c_tok.float(), torch.zeros_like(c_tok.float())
        )
        c_sc = (c_f32.abs().amax(dim=-1) / 127.0).clamp(min=1e-6)
        c_q = (c_f32 / c_sc.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
        ctx_h_q[s:e, :c_max] = c_q
        ctx_h_scale[s:e, :c_max] = c_sc.to(torch.float16)

    tensors_for_mem = [
        target_h_sub,
        target_z_god,
        target_ids,
        target_len,
        ctx_ids,
        ctx_len,
        ctx_h_q,
        ctx_h_scale,
        unfold_gate_logits_l1,
        unfold_c_hat_l1,
        unfold_pos_hat_l1,
        unfold_gate_logits_l2,
        unfold_u_hat_l2,
        unfold_pos_hat_l2,
    ]
    cache_bytes = sum(t.numel() * t.element_size() for t in tensors_for_mem)

    return {
        "recs": recs,
        "pad_id": pad_id,
        "target_ids": target_ids,
        "target_len": target_len,
        "target_h_sub": target_h_sub,
        "target_z_god": target_z_god,
        "ctx_ids": ctx_ids,
        "ctx_len": ctx_len,
        "ctx_h_q": ctx_h_q,
        "ctx_h_scale": ctx_h_scale,
        "unfold_gate_logits_l1": unfold_gate_logits_l1,
        "unfold_c_hat_l1": unfold_c_hat_l1,
        "unfold_pos_hat_l1": unfold_pos_hat_l1,
        "unfold_gate_logits_l2": unfold_gate_logits_l2,
        "unfold_u_hat_l2": unfold_u_hat_l2,
        "unfold_pos_hat_l2": unfold_pos_hat_l2,
        "cache_mb": round(cache_bytes / (1024.0 * 1024.0), 2),
    }


def get_cached_ctx_tokens(
    cache: Dict[str, Any],
    idx_or_slice: Any,
    c_max: int,
    pad_id: int,
    encoder: HolographicCharEncoderV3CUDA,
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


def get_cached_unfold_out(
    cache: Dict[str, Any],
    idx_or_slice: Any,
    god_unfolder: Optional[HierarchicalGodUnfolderV4CUDA] = None,
) -> Dict[str, torch.Tensor]:
    if "unfold_gate_logits_l2" in cache:
        return {
            "gate_logits_l1": cache["unfold_gate_logits_l1"][idx_or_slice].float(),
            "c_hat_l1": cache["unfold_c_hat_l1"][idx_or_slice].float(),
            "pos_hat_l1": cache["unfold_pos_hat_l1"][idx_or_slice].float(),
            "gate_logits_l2": cache["unfold_gate_logits_l2"][idx_or_slice].float(),
            "u_hat_l2": cache["unfold_u_hat_l2"][idx_or_slice].float(),
            "pos_hat_l2": cache["unfold_pos_hat_l2"][idx_or_slice].float(),
        }
    if god_unfolder is None:
        raise ValueError("unfold_* not cached and god_unfolder not provided")
    z_b = cache["target_z_god"][idx_or_slice].float()
    with torch.no_grad(), _fp32_autocast_off(z_b.device):
        return god_unfolder(z_b)


def slice_gpu_cache(cache: Dict[str, Any], n_items: int) -> Dict[str, Any]:
    m = min(int(n_items), int(cache["target_ids"].size(0)))
    out: Dict[str, Any] = {
        "recs": cache["recs"][:m],
        "pad_id": cache["pad_id"],
        "cache_mb": cache.get("cache_mb", 0.0),
    }
    tensor_keys = (
        "target_ids",
        "target_len",
        "target_h_sub",
        "target_z_god",
        "ctx_ids",
        "ctx_len",
        "ctx_h_q",
        "ctx_h_scale",
        "unfold_gate_logits_l1",
        "unfold_c_hat_l1",
        "unfold_pos_hat_l1",
        "unfold_gate_logits_l2",
        "unfold_u_hat_l2",
        "unfold_pos_hat_l2",
    )
    for k in tensor_keys:
        if k in cache:
            out[k] = cache[k][:m]
    return out


@torch.no_grad()
def compute_train_whitening(
    train_cache: Dict[str, Any], chunk_size: int = 4096
) -> Dict[str, torch.Tensor]:
    """Computes `sub_mean[32], sub_std[32], g_mean[z_dim], g_std[z_dim]` strictly on Train."""
    n = int(train_cache["target_ids"].size(0))
    pad_id = int(train_cache["pad_id"])
    dev = train_cache["target_h_sub"].device
    d_sub = int(train_cache["target_h_sub"].size(-1))
    d_g = int(train_cache["target_z_god"].size(-1))

    sum_sub = torch.zeros(d_sub, dtype=torch.float64, device=dev)
    cnt_sub = 0
    sum_g = torch.zeros(d_g, dtype=torch.float64, device=dev)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        valid_m = train_cache["target_ids"][s:e] != pad_id
        h_v = train_cache["target_h_sub"][s:e][valid_m].double()
        sum_sub += h_v.sum(dim=0)
        cnt_sub += int(h_v.size(0))
        sum_g += train_cache["target_z_god"][s:e].double().sum(dim=0)

    sub_mean_d = sum_sub / max(cnt_sub, 1)
    g_mean_d = sum_g / max(n, 1)

    sq_sub = torch.zeros(d_sub, dtype=torch.float64, device=dev)
    sq_g = torch.zeros(d_g, dtype=torch.float64, device=dev)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        valid_m = train_cache["target_ids"][s:e] != pad_id
        h_v = train_cache["target_h_sub"][s:e][valid_m].double()
        sq_sub += ((h_v - sub_mean_d) ** 2).sum(dim=0)
        sq_g += ((train_cache["target_z_god"][s:e].double() - g_mean_d) ** 2).sum(dim=0)

    sub_std = (sq_sub / max(cnt_sub, 1)).sqrt().float().clamp(min=1e-4).cpu()
    g_std = (sq_g / max(n, 1)).sqrt().float().clamp(min=1e-4).cpu()

    return {
        "sub_mean": sub_mean_d.float().cpu(),
        "sub_std": sub_std,
        "g_mean": g_mean_d.float().cpu(),
        "g_std": g_std,
    }


# ---------------------------------------------------------------------------
# Translator32D Training (Fast On-the-Fly Fallback when --translator_ckpt Omitted)
# ---------------------------------------------------------------------------


def train_translator_32d(
    translator: ContinuousToTextTranslator32D,
    train_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    steps: int,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    """
    Fast on-the-fly Translator32D training (`#075` Exp 1 / `#088` contract):
    Uses `translator.compute_loss(x_phys, target_ids, valid_mask, pad_noise_max=0.25, ...)`
    when present (`#088` `ContinuousToTextTranslator32DCUDA`), falling back cleanly to the
    exact `#075` decoupled loss with widened `U(0, 0.25)` PAD noise on legacy classes.
    """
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
    last_loss, last_tok_acc, last_pad_acc = 0.0, 0.0, 0.0

    use_native_compute_loss = False
    if hasattr(translator, "compute_loss") and callable(translator.compute_loss):
        try:
            sig = inspect.signature(translator.compute_loss)
            pnames = list(sig.parameters.keys())
            use_native_compute_loss = len(pnames) >= 3 and pnames[0] == "x_phys"
        except (TypeError, ValueError):
            use_native_compute_loss = False

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,), device=device)
        x_phys = train_cache["target_h_sub"][idx].float()
        t_ids = train_cache["target_ids"][idx].long()
        valid_bool = t_ids != pad_id

        if use_native_compute_loss:
            loss, m_dict = translator.compute_loss(
                x_phys=x_phys,
                target_ids=t_ids,
                valid_mask=valid_bool.float(),
                pad_noise_max=0.25,
                valid_loss_weight=0.5,
                apply_neighbor_jitter=True,
            )
            tok_v = float(m_dict["loss_vocab"].detach().item())
            val_v = float(m_dict["loss_valid"].detach().item())
            step_tok_acc = float(m_dict["token_acc"].detach().item())
            step_pad_acc = float(m_dict["pad_acc"].detach().item())
        else:
            u_scale = torch.empty((batch_size, 1, 1), dtype=torch.float32, device=device).uniform_(
                0.0, 0.25
            )
            pad_jitter = u_scale * sub_std_dev * torch.randn_like(x_phys)
            x_in = torch.where(valid_bool.unsqueeze(-1), x_phys, pad_jitter)

            vocab_logits, valid_logits = translator(x_in, apply_neighbor_jitter=True)
            loss_tok = F.cross_entropy(vocab_logits[valid_bool], t_ids[valid_bool])
            loss_valid = F.cross_entropy(valid_logits.view(-1, 2), valid_bool.long().view(-1))
            loss = loss_tok + 0.5 * loss_valid
            tok_v = float(loss_tok.detach().item())
            val_v = float(loss_valid.detach().item())
            step_tok_acc = 0.0
            step_pad_acc = 0.0

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        last_loss = float(loss.detach().item())
        if step % 400 == 0 or step == steps:
            if use_native_compute_loss:
                last_tok_acc = step_tok_acc
                last_pad_acc = step_pad_acc
            else:
                with torch.no_grad():
                    last_tok_acc = float(
                        (vocab_logits.detach()[valid_bool].argmax(-1) == t_ids[valid_bool])
                        .float()
                        .mean()
                        .item()
                    )
                    pad_bool = ~valid_bool
                    last_pad_acc = (
                        float(
                            (valid_logits.detach()[pad_bool].argmax(-1) == 0).float().mean().item()
                        )
                        if bool(pad_bool.any())
                        else 1.0
                    )
            print(
                f"[Translator32D] step {step:4d}/{steps} | loss={last_loss:.4f} "
                f"(tok={tok_v:.4f}, valid={val_v:.4f}) | "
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
# Training: HolographicBrocaWaveFlowLeftBrain + SlotConditioner + LengthPredictor
# ---------------------------------------------------------------------------


def train_holographic_wave_flow(
    flow_model: HolographicBrocaWaveFlowLeftBrain,
    length_predictor: HolographicClauseLengthPredictor,
    slot_conditioner: Optional[HolographicSlotConditioner],
    encoder: HolographicCharEncoderV3CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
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
    if flow_model.cond_mode == "holo_unfold":
        if slot_conditioner is None:
            raise ValueError("slot_conditioner is required for cond_mode='holo_unfold'")
        slot_conditioner.to(device).train()
        params.extend(list(slot_conditioner.parameters()))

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
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    scale_clamped = float(min(max(logit_scale, 1.0), 60.0))

    last_metrics: Dict[str, float] = {}
    t_win_start = time.time()

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,), device=device)
        t_len_b = train_cache["target_len"][idx].long().clamp(min=2, max=max_target_len)
        l_item_canvas = torch.clamp(t_len_b + 6, min=6, max=max_target_len)
        l_batch_cap = int(l_item_canvas.max().item())

        x1_phys = train_cache["target_h_sub"][idx, :l_batch_cap].float()
        t_ids = train_cache["target_ids"][idx, :l_batch_cap].long()
        valid_slot = t_ids != pad_id
        t_mask = valid_slot.float()

        z_god_wht = (train_cache["target_z_god"][idx].float() - g_mean) / g_std

        c_max = max(int(train_cache["ctx_len"][idx].max().item()), 1)
        ctx_h, ctx_m = get_cached_ctx_tokens(train_cache, idx, c_max, pad_id, encoder, amp_ctx)

        holo_tokens: Optional[torch.Tensor] = None
        holo_valid: Optional[torch.Tensor] = None
        holo_summary: Optional[torch.Tensor] = None
        active_count: Optional[torch.Tensor] = None
        oracle_h_tokens: Optional[torch.Tensor] = None
        oracle_mask: Optional[torch.Tensor] = None

        if flow_model.cond_mode == "holo_unfold":
            assert slot_conditioner is not None
            unfold_b = get_cached_unfold_out(train_cache, idx, god_unfolder=god_unfolder)
            holo_cond = slot_conditioner(unfold_b)
            holo_tokens = holo_cond["holo_tokens"]
            holo_valid = holo_cond["holo_valid"]
            holo_summary = holo_cond["holo_summary"]
            active_count = holo_cond["active_count"]
        elif flow_model.cond_mode == "oracle_h_tokens":
            t_max_true = max(int(t_len_b.max().item()), 1)
            t_ids_ora = train_cache["target_ids"][idx, :t_max_true].long()
            oracle_mask = (t_ids_ora != pad_id).float()
            with torch.no_grad(), amp_ctx:
                oracle_h_tokens = encoder.encode_tokens(t_ids_ora, oracle_mask)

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

        t_g = torch.rand((b_cur, 1), dtype=torch.float32, device=device)
        t_slot_global = t_g.expand(b_cur, l_batch_cap)
        locked_global = torch.zeros((b_cur, l_batch_cap), dtype=torch.float32, device=device)
        x_t_global = (1.0 - t_g.unsqueeze(-1)) * x_0 + t_g.unsqueeze(-1) * x_1
        w_x1_global = torch.where(valid_slot, 1.0, torch.where(tail_slot, 0.20, 0.0))
        w_ce_global = torch.where(valid_slot, 1.0, 0.0)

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
        t_right_raw = torch.empty((b_cur, 1), dtype=torch.float32, device=device).uniform_(
            0.35, 0.55
        )
        t_right = use_draft_right * t_right_raw

        t_slot_wave = torch.where(
            in_left,
            torch.ones((b_cur, l_batch_cap), dtype=torch.float32, device=device),
            torch.where(
                in_act, t_act.expand(b_cur, l_batch_cap), t_right.expand(b_cur, l_batch_cap)
            ),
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

        g_col = is_global.unsqueeze(1)
        t_slot = torch.where(g_col, t_slot_global, t_slot_wave)
        locked_mask = torch.where(g_col, locked_global, locked_wave)
        x_t = torch.where(g_col.unsqueeze(-1), x_t_global, x_t_wave)
        w_x1 = torch.where(g_col, w_x1_global, w_x1_wave)
        w_ce_region = torch.where(g_col, w_ce_global, w_ce_wave)
        committed_ids = torch.where(locked_mask > 0.5, t_ids, torch.zeros_like(t_ids))

        # Self-conditioning: 50% Global, 25% Wave (detached from slot_conditioner in SC pass)
        rand_sc = torch.rand(b_cur, device=device)
        use_sc = torch.where(is_global, rand_sc < 0.50, rand_sc < 0.25)
        x1_sc = torch.where((locked_mask > 0.5).unsqueeze(-1), x_1, torch.zeros_like(x_1))
        sc_flag = (locked_mask > 0.5).float()

        if bool(use_sc.any()):
            with torch.no_grad(), amp_ctx:
                sc_pred, _, _ = flow_model(
                    x_t=x_t[use_sc],
                    t_slot=t_slot[use_sc],
                    z_god_wht=z_god_wht[use_sc],
                    ctx_tokens=ctx_h[use_sc],
                    ctx_mask=ctx_m[use_sc],
                    holo_tokens=holo_tokens[use_sc].detach() if holo_tokens is not None else None,
                    holo_valid=holo_valid[use_sc] if holo_valid is not None else None,
                    oracle_h_tokens=(
                        oracle_h_tokens[use_sc] if oracle_h_tokens is not None else None
                    ),
                    oracle_mask=oracle_mask[use_sc] if oracle_mask is not None else None,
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
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_h,
                ctx_mask=ctx_m,
                holo_tokens=holo_tokens,
                holo_valid=holo_valid,
                oracle_h_tokens=oracle_h_tokens,
                oracle_mask=oracle_mask,
                locked_mask=locked_mask,
                committed_ids=committed_ids,
                canvas_mask=canvas_mask,
                rel_pos=rel_pos,
                x1_sc=x1_sc,
                sc_flag=sc_flag,
            )
            pred_len = length_predictor(
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_h,
                ctx_mask=ctx_m,
                holo_summary=holo_summary,
                active_count=active_count,
            )

        with _fp32_autocast_off(device):
            x1_p = x1_pred.float()

            mse_slot = ((x1_p - x_1) ** 2).mean(dim=-1)
            loss_x1 = (mse_slot * w_x1).sum() / w_x1.sum().clamp(min=1e-6)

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
                "cond_mode": flow_model.cond_mode,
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
                f"[Phase4v3:{flow_model.cond_mode}] step {step:5d}/{steps} | "
                f"loss={last_metrics['loss']:.4f} "
                f"(x1={last_metrics['loss_x1']:.4f}, adj={last_metrics['loss_adj']:.4f}, "
                f"ce={last_metrics['loss_aux_ce']:.4f}, gate={last_metrics['loss_gate']:.4f}, "
                f"len={last_metrics['loss_len']:.3f}, pgate={last_metrics['proto_gate_sig']:.3f}) | "
                f"{ms_per_step:.1f} ms/step",
                flush=True,
            )
            t_win_start = time.time()

    if not last_metrics:
        last_metrics = {
            "cond_mode": flow_model.cond_mode,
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
    if slot_conditioner is not None:
        slot_conditioner.eval()
    return last_metrics


# ---------------------------------------------------------------------------
# Order-Sensitive Evaluation Metrics (#075/#077 Iron Laws)
# ---------------------------------------------------------------------------


def non_stutter_rate(text: str) -> float:
    if len(text) < 2:
        return 1.0
    repeats = sum(1 for i in range(1, len(text)) if text[i] == text[i - 1])
    return 1.0 - (repeats / float(len(text) - 1))


def char_unigram_bag_f1(gen_text: str, gt_text: str) -> float:
    """Order-blind character unigram multiset F1 overlap (bag-of-chars control)."""
    if len(gen_text) == 0 and len(gt_text) == 0:
        return 1.0
    if len(gen_text) == 0 or len(gt_text) == 0:
        return 0.0
    ug_gen = Counter(gen_text)
    ug_gt = Counter(gt_text)
    overlap = sum((ug_gen & ug_gt).values())
    if overlap == 0:
        return 0.0
    prec = float(overlap) / float(len(gen_text))
    rec = float(overlap) / float(len(gt_text))
    return 2.0 * prec * rec / (prec + rec)


def char_bigram_f1(gen_text: str, gt_text: str) -> float:
    """Order-sensitive character bigram multiset F1 overlap with GT."""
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


def order_retention_score(bigram_f1: float, unigram_bag_f1: float) -> float:
    """`OrderRetention = BigramF1 / max(UnigramBagF1, 1e-6)` (separates order from char-bag)."""
    if unigram_bag_f1 <= 1e-6:
        return 0.0
    return float(bigram_f1) / max(float(unigram_bag_f1), 1e-6)


def strip_special_tokens(ids: List[int], tokenizer: Any) -> List[int]:
    special = {
        tokenizer.pad_token_id,
        tokenizer.unk_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    }
    return [i for i in ids if i not in special]


def aligned_content_acc(gen_ids: List[int], gt_ids: List[int], tokenizer: Any) -> float:
    g = strip_special_tokens(gen_ids, tokenizer)
    t = strip_special_tokens(gt_ids, tokenizer)
    denom = max(len(g), len(t), 1)
    matches = sum(1 for a, b in zip(g, t) if a == b)
    return float(matches) / float(denom)


@torch.no_grad()
def reencode_texts_z_god(
    texts: List[str],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Re-encodes generated texts through frozen Phase 1 v3 to obtain `z_god_pred [N, z_dim]`."""
    n = len(texts)
    if n == 0:
        return torch.zeros((0, encoder.z_dim), dtype=torch.float32)
    pad_id = int(tokenizer.pad_token_id)
    amp_ctx, _ = get_amp_context(device)
    g_out = torch.zeros((n, encoder.z_dim), dtype=torch.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        seq_list = [
            tokenizer.encode(txt, add_special_tokens=True)[:max_target_len] for txt in texts[s:e]
        ]
        l_max = max((len(x) for x in seq_list), default=1)
        l_max = max(l_max, 1)
        ids = torch.full((e - s, l_max), pad_id, dtype=torch.long)
        for i, seq in enumerate(seq_list):
            if len(seq) > 0:
                ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        ids_dev = ids.to(device)
        mask_dev = (ids_dev != pad_id).float()
        with amp_ctx:
            res = encoder.encode_dual(ids_dev, attention_mask=mask_dev, return_hidden=False)
        g_out[s:e] = res["z_god"].float().cpu()
    return g_out


@torch.no_grad()
def compute_round_trip_z_and_unfold(
    gen_z_god: torch.Tensor,
    gt_z_god: torch.Tensor,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    stats: Dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 256,
    slot_gate_threshold: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    Computes Round-Trip `z_god` cosine (raw & whitened) AND Round-Trip Unfold L2 PosMAE &
    L2 Gate Agreement via frozen `HierarchicalGodUnfolderV4CUDA` (NEVER uses `s_pool`).
    """
    g_mean = stats["g_mean"].float().cpu()
    g_std = stats["g_std"].float().cpu()
    gen_g_f = gen_z_god.float().cpu()
    gt_g_f = gt_z_god.float().cpu()
    n = gen_g_f.size(0)

    g_raw = F.cosine_similarity(gen_g_f, gt_g_f, dim=-1)
    g_wht = F.cosine_similarity((gen_g_f - g_mean) / g_std, (gt_g_f - g_mean) / g_std, dim=-1)

    l2_pos_mae = torch.zeros(n, dtype=torch.float32)
    l2_gate_acc = torch.zeros(n, dtype=torch.float32)

    with _fp32_autocast_off(device):
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            unf_gen = god_unfolder(gen_g_f[s:e].to(device))
            unf_gt = god_unfolder(gt_g_f[s:e].to(device))

            b_cur = e - s
            gt_p_l2 = torch.sigmoid(unf_gt["gate_logits_l2"].float()).view(b_cur, -1)
            gen_p_l2 = torch.sigmoid(unf_gen["gate_logits_l2"].float()).view(b_cur, -1)
            gt_pos_l2 = unf_gt["pos_hat_l2"].float().view(b_cur, -1)
            gen_pos_l2 = unf_gen["pos_hat_l2"].float().view(b_cur, -1)

            gt_act = gt_p_l2 >= slot_gate_threshold
            gen_act = gen_p_l2 >= slot_gate_threshold
            l2_gate_acc[s:e] = (gt_act == gen_act).float().mean(dim=-1).cpu()

            k_fb = min(2, gt_p_l2.size(1))
            top_idx = torch.topk(gt_p_l2, k=k_fb, dim=-1).indices
            fb_mask = torch.zeros_like(gt_act).scatter_(1, top_idx, True)
            act_eff = torch.where(gt_act.any(dim=-1, keepdim=True), gt_act, fb_mask)
            abs_err = (gen_pos_l2 - gt_pos_l2).abs() * act_eff.float()
            mae_b = abs_err.sum(dim=-1) / act_eff.float().sum(dim=-1).clamp(min=1.0)
            l2_pos_mae[s:e] = mae_b.cpu()

    return {
        "g_raw": g_raw,
        "g_wht": g_wht,
        "unfold_l2_pos_mae": l2_pos_mae,
        "unfold_l2_gate_acc": l2_gate_acc,
    }


@torch.no_grad()
def evaluate_single_decoding_mode(
    decoding_mode: str,
    flow_model: HolographicBrocaWaveFlowLeftBrain,
    length_predictor: HolographicClauseLengthPredictor,
    slot_conditioner: Optional[HolographicSlotConditioner],
    translator: ContinuousToTextTranslator32D,
    encoder: HolographicCharEncoderV3CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    tokenizer: Any,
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
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)

    pred_texts: List[str] = [""] * n
    oracle_texts: List[str] = [""] * n
    pred_id_seqs: List[List[int]] = [[] for _ in range(n)]
    oracle_id_seqs: List[List[int]] = [[] for _ in range(n)]
    pred_confs: List[float] = [0.0] * n
    pred_lens_raw: List[float] = [0.0] * n
    gen_lens_pred: List[int] = [0] * n

    pred_char_acc_list: List[float] = [0.0] * n
    oracle_char_acc_list: List[float] = [0.0] * n
    oracle_tok_acc_list: List[float] = [0.0] * n
    pred_bigram_f1_list: List[float] = [0.0] * n
    oracle_bigram_f1_list: List[float] = [0.0] * n
    pred_unigram_f1_list: List[float] = [0.0] * n
    oracle_unigram_f1_list: List[float] = [0.0] * n

    recs = cache["recs"]
    true_lens = cache["target_len"].long().cpu().tolist()
    t_ids_all_cpu = cache["target_ids"].long().cpu()

    _sync_if_cuda(device)
    t_eval_0 = time.time()

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        t_len_b = cache["target_len"][s:e].long()
        z_god_wht = (cache["target_z_god"][s:e].float() - g_mean) / g_std

        c_max = max(int(cache["ctx_len"][s:e].max().item()), 1)
        ctx_h, ctx_m = get_cached_ctx_tokens(cache, slice(s, e), c_max, pad_id, encoder, amp_ctx)

        holo_cond = None
        oracle_h_tokens = None
        oracle_mask = None
        if flow_model.cond_mode == "holo_unfold":
            assert slot_conditioner is not None
            unfold_b = get_cached_unfold_out(cache, slice(s, e), god_unfolder=god_unfolder)
            holo_cond = slot_conditioner(unfold_b)
        elif flow_model.cond_mode == "oracle_h_tokens":
            t_max_true = max(int(t_len_b.max().item()), 1)
            t_ids_ora = cache["target_ids"][s:e, :t_max_true].long()
            oracle_mask = (t_ids_ora != pad_id).float()
            with amp_ctx:
                oracle_h_tokens = encoder.encode_tokens(t_ids_ora, oracle_mask)

        gen_p = torch.Generator(device=device).manual_seed(seed + 1000 + s)
        out_pred = flow_model.sample(
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_h,
            ctx_mask=ctx_m,
            holo_cond=holo_cond,
            oracle_h_tokens=oracle_h_tokens,
            oracle_mask=oracle_mask,
            mode=decoding_mode,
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
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_h,
            ctx_mask=ctx_m,
            holo_cond=holo_cond,
            oracle_h_tokens=oracle_h_tokens,
            oracle_mask=oracle_mask,
            mode=decoding_mode,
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
            pred_unigram_f1_list[idx] = char_unigram_bag_f1(p_txt, gt_txt)

            o_full = o_full_cpu[local_i, :gt_len_i].tolist()
            oracle_tok_acc_list[idx] = sum(1 for a, b in zip(o_full, gt_seq) if a == b) / max(
                gt_len_i, 1
            )
            oracle_char_acc_list[idx] = aligned_content_acc(o_full, gt_seq, tokenizer)
            o_full_txt = tokenizer.decode(o_full, skip_special_tokens=True)
            oracle_bigram_f1_list[idx] = char_bigram_f1(o_full_txt, gt_txt)
            oracle_unigram_f1_list[idx] = char_unigram_bag_f1(o_full_txt, gt_txt)

    _sync_if_cuda(device)
    eval_wall_sec = time.time() - t_eval_0

    gen_z_pred = reencode_texts_z_god(
        pred_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    gen_z_ora = reencode_texts_z_god(
        oracle_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    rt_pred = compute_round_trip_z_and_unfold(
        gen_z_pred, cache["target_z_god"], god_unfolder, stats, device=device, batch_size=batch_size
    )
    rt_ora = compute_round_trip_z_and_unfold(
        gen_z_ora, cache["target_z_god"], god_unfolder, stats, device=device, batch_size=batch_size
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
                "char_unigram_bag_f1": 0.0,
                "char_unigram_bag_f1_oracle_len": 0.0,
                "order_retention": 0.0,
                "order_retention_oracle_len": 0.0,
                "length_mae_pred": 0.0,
                "length_mae_gen": 0.0,
                "pct_gt_32_tokens": 0.0,
                "round_trip_cos_z_god_raw": 0.0,
                "round_trip_cos_z_god_wht": 0.0,
                "round_trip_cos_oracle_z_god_raw": 0.0,
                "round_trip_cos_oracle_z_god_wht": 0.0,
                "rt_unfold_l2_pos_mae": 0.0,
                "rt_unfold_l2_gate_acc": 0.0,
                "rt_oracle_unfold_l2_pos_mae": 0.0,
                "non_stutter_rate": 0.0,
                "gt_non_stutter_rate": 0.0,
                "translator_mean_conf": 0.0,
                "eval_wall_sec": round(eval_wall_sec, 2),
            }
        m = len(indices)
        gt_ns = [non_stutter_rate(recs[i]["target_text"]) for i in indices]
        gen_ns = [non_stutter_rate(pred_texts[i]) for i in indices]
        bg_pred = sum(pred_bigram_f1_list[i] for i in indices) / m
        ug_pred = sum(pred_unigram_f1_list[i] for i in indices) / m
        bg_ora = sum(oracle_bigram_f1_list[i] for i in indices) / m
        ug_ora = sum(oracle_unigram_f1_list[i] for i in indices) / m
        return {
            "n": m,
            "char_acc_pred_len": sum(pred_char_acc_list[i] for i in indices) / m,
            "char_acc_oracle_len": sum(oracle_char_acc_list[i] for i in indices) / m,
            "token_acc_oracle_len": sum(oracle_tok_acc_list[i] for i in indices) / m,
            "char_bigram_f1": bg_pred,
            "char_bigram_f1_oracle_len": bg_ora,
            "char_unigram_bag_f1": ug_pred,
            "char_unigram_bag_f1_oracle_len": ug_ora,
            "order_retention": order_retention_score(bg_pred, ug_pred),
            "order_retention_oracle_len": order_retention_score(bg_ora, ug_ora),
            "length_mae_pred": sum(abs(round(pred_lens_raw[i]) - true_lens[i]) for i in indices) / m,
            "length_mae_gen": sum(abs(gen_lens_pred[i] - true_lens[i]) for i in indices) / m,
            "pct_gt_32_tokens": sum(1 for i in indices if gen_lens_pred[i] > 32) / m,
            "round_trip_cos_z_god_raw": float(rt_pred["g_raw"][indices].mean().item()),
            "round_trip_cos_z_god_wht": float(rt_pred["g_wht"][indices].mean().item()),
            "round_trip_cos_oracle_z_god_raw": float(rt_ora["g_raw"][indices].mean().item()),
            "round_trip_cos_oracle_z_god_wht": float(rt_ora["g_wht"][indices].mean().item()),
            "rt_unfold_l2_pos_mae": float(rt_pred["unfold_l2_pos_mae"][indices].mean().item()),
            "rt_unfold_l2_gate_acc": float(rt_pred["unfold_l2_gate_acc"][indices].mean().item()),
            "rt_oracle_unfold_l2_pos_mae": float(
                rt_ora["unfold_l2_pos_mae"][indices].mean().item()
            ),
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
        "pred_char_acc": pred_char_acc_list,
        "pred_bigram_f1": pred_bigram_f1_list,
        "pred_unigram_f1": pred_unigram_f1_list,
        "rt_z_raw": rt_pred["g_raw"].tolist(),
        "rt_z_wht": rt_pred["g_wht"].tolist(),
        "rt_unfold_l2_pos_mae": rt_pred["unfold_l2_pos_mae"].tolist(),
    }
    return summary, per_item


def _select_side_by_side_examples(
    recs: List[dict], true_lens: List[int], k: int = 12
) -> List[Tuple[int, str]]:
    n = len(recs)
    chosen: List[Tuple[int, str]] = []
    used = set()

    def _dom(i: int) -> str:
        return str(recs[i].get("domain", "")).lower()

    def _is_code(i: int) -> bool:
        d = _dom(i)
        return any(tok in d for tok in ("code", "python", "prog", "tech"))

    def _is_dialogue(i: int) -> bool:
        d = _dom(i)
        if any(tok in d for tok in ("dialog", "chat", "conv", "daily", "spoken", "role")):
            return True
        ctx = recs[i].get("ctx_text", "")
        return ("？" in ctx or "?" in ctx) and (not _is_code(i)) and true_lens[i] <= 40

    q_each = max(1, k // 3)
    for i in range(n):
        if len(chosen) >= q_each:
            break
        if _is_dialogue(i) and not _is_code(i):
            chosen.append((i, "dialogue"))
            used.add(i)
    for i in range(n):
        if len(chosen) >= q_each * 2:
            break
        if i not in used and not _is_code(i) and not _is_dialogue(i):
            chosen.append((i, "qa_general"))
            used.add(i)
    for i in range(n):
        if len(chosen) >= k:
            break
        if i not in used and (_is_code(i) or true_lens[i] >= 33):
            chosen.append((i, "code_long"))
            used.add(i)
    for i in range(n):
        if len(chosen) >= k:
            break
        if i not in used:
            chosen.append((i, "other"))
            used.add(i)
    return chosen[:k]


@torch.no_grad()
def evaluate_head_to_head(
    flow_model: HolographicBrocaWaveFlowLeftBrain,
    length_predictor: HolographicClauseLengthPredictor,
    slot_conditioner: Optional[HolographicSlotConditioner],
    translator: ContinuousToTextTranslator32D,
    encoder: HolographicCharEncoderV3CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    tokenizer: Any,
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
    decoding_modes: Sequence[str] = ("parallel_1shot", "b1_blockwise", "wave_2plus1"),
) -> Dict[str, Any]:
    val_by_mode: Dict[str, Any] = {}
    per_item_by_mode: Dict[str, Dict[str, Any]] = {}

    for m in decoding_modes:
        print(
            f"[Eval:{flow_model.cond_mode}] Decoding mode='{m}' on "
            f"{val_cache['target_ids'].size(0)} Unseen Val items...",
            flush=True,
        )
        summary, per_item = evaluate_single_decoding_mode(
            decoding_mode=m,
            flow_model=flow_model,
            length_predictor=length_predictor,
            slot_conditioner=slot_conditioner,
            translator=translator,
            encoder=encoder,
            god_unfolder=god_unfolder,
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
        sh = summary["short"]
        lg = summary["long"]
        print(
            f"  -> {m:14s} | CharAcc(Pred/Ora)={ov['char_acc_pred_len']*100:.2f}%/"
            f"{ov['char_acc_oracle_len']*100:.2f}% (Short={sh['char_acc_pred_len']*100:.1f}%, "
            f"Long={lg['char_acc_pred_len']*100:.1f}%) | BigramF1={ov['char_bigram_f1']*100:.2f}% | "
            f"UnigramF1={ov['char_unigram_bag_f1']*100:.2f}% | "
            f"OrderRet={ov['order_retention']:.3f} | RT_z={ov['round_trip_cos_z_god_raw']:.3f} | "
            f"RT_PosMAE={ov['rt_unfold_l2_pos_mae']:.4f}",
            flush=True,
        )

    primary_mode = "wave_2plus1" if "wave_2plus1" in val_by_mode else decoding_modes[-1]
    train_200_cache = slice_gpu_cache(train_cache, 200)
    print(
        f"[Eval:{flow_model.cond_mode}] Evaluating '{primary_mode}' on "
        f"Train[:{train_200_cache['target_ids'].size(0)}]...",
        flush=True,
    )
    train_200_summary, _ = evaluate_single_decoding_mode(
        decoding_mode=primary_mode,
        flow_model=flow_model,
        length_predictor=length_predictor,
        slot_conditioner=slot_conditioner,
        translator=translator,
        encoder=encoder,
        god_unfolder=god_unfolder,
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
    va_ov = val_by_mode[primary_mode]["overall"]
    gen_gap = {
        "char_acc_pred_len_gap": tr_ov["char_acc_pred_len"] - va_ov["char_acc_pred_len"],
        "char_acc_oracle_len_gap": tr_ov["char_acc_oracle_len"] - va_ov["char_acc_oracle_len"],
        "char_bigram_f1_gap": tr_ov["char_bigram_f1"] - va_ov["char_bigram_f1"],
        "char_unigram_bag_f1_gap": tr_ov["char_unigram_bag_f1"] - va_ov["char_unigram_bag_f1"],
        "order_retention_gap": tr_ov["order_retention"] - va_ov["order_retention"],
        "round_trip_cos_z_god_raw_gap": (
            tr_ov["round_trip_cos_z_god_raw"] - va_ov["round_trip_cos_z_god_raw"]
        ),
        "rt_unfold_l2_pos_mae_gap": (
            tr_ov["rt_unfold_l2_pos_mae"] - va_ov["rt_unfold_l2_pos_mae"]
        ),
    }

    recs = val_cache["recs"]
    true_lens = val_cache["target_len"].long().cpu().tolist()
    picked = _select_side_by_side_examples(recs, true_lens, k=min(12, len(recs)))
    side_by_side: List[Dict[str, Any]] = []
    for idx, cat in picked:
        entry: Dict[str, Any] = {
            "doc_id": recs[idx].get("doc_id", f"val_{idx}"),
            "category": cat,
            "domain": recs[idx].get("domain", "general"),
            "true_len": true_lens[idx],
            "pred_len": round(per_item_by_mode[primary_mode]["pred_lens_raw"][idx], 1),
            "ctx_text": recs[idx]["ctx_text"],
            "target_text": recs[idx]["target_text"],
            "modes": {},
        }
        for m in decoding_modes:
            pi = per_item_by_mode[m]
            bg = float(pi["pred_bigram_f1"][idx])
            ug = float(pi["pred_unigram_f1"][idx])
            entry["modes"][m] = {
                "gen_text": pi["pred_texts"][idx],
                "gen_text_oracle": pi["oracle_texts"][idx],
                "gen_len": pi["gen_lens_pred"][idx],
                "char_acc": round(float(pi["pred_char_acc"][idx]), 4),
                "char_bigram_f1": round(bg, 4),
                "char_unigram_bag_f1": round(ug, 4),
                "order_retention": round(order_retention_score(bg, ug), 4),
                "round_trip_cos_z_raw": round(float(pi["rt_z_raw"][idx]), 4),
                "rt_unfold_l2_pos_mae": round(float(pi["rt_unfold_l2_pos_mae"][idx]), 4),
                "conf": round(float(pi["pred_confs"][idx]), 4),
            }
        side_by_side.append(entry)

    return {
        "cond_mode": flow_model.cond_mode,
        "primary_decoding_mode": primary_mode,
        "val_by_mode": val_by_mode,
        "train_200_primary": train_200_summary,
        "train_val_gap_primary": gen_gap,
        "side_by_side_examples": side_by_side,
    }


# ---------------------------------------------------------------------------
# Role-Swap End-to-End Reconstruction Audit (`eval_role_swap_reconstruction`)
# ---------------------------------------------------------------------------


def _find_entity_position(
    text: str, primary: str, aliases: Optional[Sequence[str]] = None
) -> int:
    if primary:
        pos = text.find(primary)
        if pos >= 0:
            return pos
    if aliases:
        for al in aliases:
            if al and al != primary:
                pos = text.find(al)
                if pos >= 0:
                    return pos
    return -1


def check_entity_order(
    text: str,
    first_entity: str,
    second_entity: str,
    first_aliases: Optional[Sequence[str]] = None,
    second_aliases: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    p1 = _find_entity_position(text, first_entity, first_aliases)
    p2 = _find_entity_position(text, second_entity, second_aliases)
    strict_p1 = text.find(first_entity) if first_entity else -1
    strict_p2 = text.find(second_entity) if second_entity else -1
    return {
        "pos_first": p1,
        "pos_second": p2,
        "both_present": (p1 >= 0) and (p2 >= 0),
        "order_correct": (p1 >= 0) and (p2 >= 0) and (p1 < p2),
        "exact_order_correct": (strict_p1 >= 0) and (strict_p2 >= 0) and (strict_p1 < strict_p2),
    }


@torch.no_grad()
def eval_role_swap_reconstruction(
    flow_model: HolographicBrocaWaveFlowLeftBrain,
    length_predictor: HolographicClauseLengthPredictor,
    slot_conditioner: Optional[HolographicSlotConditioner],
    translator: ContinuousToTextTranslator32D,
    encoder: HolographicCharEncoderV3CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    tokenizer: Any,
    stats: Dict[str, torch.Tensor],
    device: torch.device,
    probe_specs: Optional[Sequence[Dict[str, Any]]] = None,
    decoding_mode: str = "wave_2plus1",
    block_size: int = 6,
    t_draft: float = 0.45,
    draft_steps: int = 4,
    block_steps: int = 5,
    ode_steps_1shot: int = 12,
    max_target_len: int = 88,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    End-to-end Role-Swap Reconstruction Audit:
      Frozen P1 v3 (`sent_a`, `sent_b`) -> `z_god_pred` -> Frozen `HierarchicalGodUnfolderV4CUDA`
      -> Left Brain -> `Translator32D` -> Decoded Text!
    Reports exact decoded text pairs, `entity_order_correct_rate`, and `unfold_max_delta_pos`.
    """
    specs = list(probe_specs) if probe_specs is not None else list(SWAP_PROBE_SPECS)
    pad_id = int(tokenizer.pad_token_id)
    amp_ctx, _ = get_amp_context(device)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)

    pair_results: List[Dict[str, Any]] = []
    order_flags: List[bool] = []
    exact_order_flags: List[bool] = []
    both_pair_flags: List[bool] = []
    delta_pos_list: List[float] = []
    cos_ab_list: List[float] = []

    for pair_idx, spec in enumerate(specs):
        sent_a = str(spec["sent_a"])
        sent_b = str(spec["sent_b"])
        ent_1 = str(spec.get("entity_1", ""))
        ent_2 = str(spec.get("entity_2", ""))
        ent_1_aliases = spec.get("entity_1_aliases")
        ent_2_aliases = spec.get("entity_2_aliases")

        seq_a = tokenizer.encode(sent_a, add_special_tokens=True)[:max_target_len]
        seq_b = tokenizer.encode(sent_b, add_special_tokens=True)[:max_target_len]
        l_max = max(len(seq_a), len(seq_b), 1)
        ids_pair = torch.full((2, l_max), pad_id, dtype=torch.long, device=device)
        if seq_a:
            ids_pair[0, : len(seq_a)] = torch.tensor(seq_a, dtype=torch.long, device=device)
        if seq_b:
            ids_pair[1, : len(seq_b)] = torch.tensor(seq_b, dtype=torch.long, device=device)
        mask_pair = (ids_pair != pad_id).float()
        true_len_pair = torch.tensor([len(seq_a), len(seq_b)], dtype=torch.long, device=device).clamp(
            min=2, max=max_target_len
        )

        need_hidden = flow_model.cond_mode == "oracle_h_tokens"
        with amp_ctx:
            enc_out = encoder.encode_dual(
                ids_pair, attention_mask=mask_pair, return_hidden=need_hidden
            )
        z_pair_raw = enc_out["z_god"].float()
        z_pair_wht = (z_pair_raw - g_mean) / g_std
        cos_z_ab = float(F.cosine_similarity(z_pair_raw[0:1], z_pair_raw[1:2], dim=-1).item())
        cos_ab_list.append(cos_z_ab)

        with _fp32_autocast_off(device):
            unf_pair = god_unfolder(z_pair_raw)

        p_l2 = torch.sigmoid(unf_pair["gate_logits_l2"].float()).view(2, -1)
        pos_l2 = unf_pair["pos_hat_l2"].float().view(2, -1)
        shared = (p_l2[0] >= 0.5) & (p_l2[1] >= 0.5)
        if bool(shared.any()):
            unfold_max_delta_pos = float((pos_l2[1][shared] - pos_l2[0][shared]).abs().max().item())
            shared_active_l2 = int(shared.sum().item())
        else:
            unfold_max_delta_pos = float((pos_l2[1] - pos_l2[0]).abs().max().item())
            shared_active_l2 = 0
        delta_pos_list.append(unfold_max_delta_pos)

        holo_cond = (
            slot_conditioner(unf_pair)
            if (flow_model.cond_mode == "holo_unfold" and slot_conditioner is not None)
            else None
        )
        oracle_h = enc_out.get("h_tokens") if need_hidden else None
        oracle_m = mask_pair if need_hidden else None

        # Standalone probe: empty/all-PAD context so Left Brain relies strictly on z_god
        ctx_empty = torch.zeros((2, 1, encoder.d_model), dtype=torch.float32, device=device)
        ctx_mask_empty = torch.zeros((2, 1), dtype=torch.float32, device=device)

        gen_p = torch.Generator(device=device).manual_seed(seed + 5000 + pair_idx)
        out_pred = flow_model.sample(
            z_god_wht=z_pair_wht,
            ctx_tokens=ctx_empty,
            ctx_mask=ctx_mask_empty,
            holo_cond=holo_cond,
            oracle_h_tokens=oracle_h,
            oracle_mask=oracle_m,
            mode=decoding_mode,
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

        gen_o = torch.Generator(device=device).manual_seed(seed + 6000 + pair_idx)
        out_ora = flow_model.sample(
            z_god_wht=z_pair_wht,
            ctx_tokens=ctx_empty,
            ctx_mask=ctx_mask_empty,
            holo_cond=holo_cond,
            oracle_h_tokens=oracle_h,
            oracle_mask=oracle_m,
            mode=decoding_mode,
            block_size=block_size,
            t_draft=t_draft,
            draft_steps=draft_steps,
            block_steps=block_steps,
            ode_steps_1shot=ode_steps_1shot,
            use_true_len=True,
            true_len=true_len_pair,
            length_predictor=length_predictor,
            translator=translator,
            tokenizer=tokenizer,
            max_target_len=max_target_len,
            generator=gen_o,
        )

        gen_a = out_pred["gen_texts"][0]
        gen_b = out_pred["gen_texts"][1]
        gen_a_ora = out_ora["gen_texts"][0]
        gen_b_ora = out_ora["gen_texts"][1]

        ord_a = check_entity_order(gen_a, ent_1, ent_2, ent_1_aliases, ent_2_aliases)
        ord_b = check_entity_order(gen_b, ent_2, ent_1, ent_2_aliases, ent_1_aliases)
        ord_a_ora = check_entity_order(gen_a_ora, ent_1, ent_2, ent_1_aliases, ent_2_aliases)
        ord_b_ora = check_entity_order(gen_b_ora, ent_2, ent_1, ent_2_aliases, ent_1_aliases)

        order_flags.extend([ord_a["order_correct"], ord_b["order_correct"]])
        exact_order_flags.extend([ord_a["exact_order_correct"], ord_b["exact_order_correct"]])
        both_pair_flags.append(bool(ord_a["order_correct"] and ord_b["order_correct"]))

        pair_results.append(
            {
                "name": spec.get("name", f"pair_{pair_idx}"),
                "sent_a": sent_a,
                "sent_b": sent_b,
                "entity_1": ent_1,
                "entity_2": ent_2,
                "cos_z_a_b": round(cos_z_ab, 4),
                "shared_active_l2": shared_active_l2,
                "unfold_max_delta_pos": round(unfold_max_delta_pos, 4),
                "gen_a": gen_a,
                "gen_b": gen_b,
                "gen_a_oracle_len": gen_a_ora,
                "gen_b_oracle_len": gen_b_ora,
                "char_bigram_f1_a": round(char_bigram_f1(gen_a, sent_a), 4),
                "char_bigram_f1_b": round(char_bigram_f1(gen_b, sent_b), 4),
                "order_a": ord_a,
                "order_b": ord_b,
                "order_a_oracle_len": ord_a_ora,
                "order_b_oracle_len": ord_b_ora,
                "decoded_differs": gen_a != gen_b,
            }
        )

    n_dirs = max(len(order_flags), 1)
    n_pairs = max(len(pair_results), 1)
    return {
        "cond_mode": flow_model.cond_mode,
        "decoding_mode": decoding_mode,
        "num_pairs": len(pair_results),
        "entity_order_correct_rate": sum(1 for x in order_flags if x) / n_dirs,
        "entity_order_exact_rate": sum(1 for x in exact_order_flags if x) / n_dirs,
        "pair_both_order_correct_rate": sum(1 for x in both_pair_flags if x) / n_pairs,
        "mean_unfold_max_delta_pos": sum(delta_pos_list) / n_pairs,
        "mean_cos_z_a_b": sum(cos_ab_list) / n_pairs,
        "decoded_differ_rate": sum(1 for p in pair_results if p["decoded_differs"]) / n_pairs,
        "pairs": pair_results,
    }


# ---------------------------------------------------------------------------
# End-to-End Cavity Perturbation Sweep (`eval_cavity_sweep`)
# ---------------------------------------------------------------------------


def _spherical_mix_exact(vec: torch.Tensor, eps: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Perturbs `vec` on the hypersphere preserving exact radius `||vec||_2` and exact cosine
    `cos(mixed, vec) == alpha` (by orthogonalizing `eps` against `vec`).
    """
    norm_v = vec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u_v = vec / norm_v
    if alpha >= 1.0 - 1e-7:
        return vec.clone()
    eps_orth = eps - (eps * u_v).sum(dim=-1, keepdim=True) * u_v
    u_e = F.normalize(eps_orth, p=2, dim=-1, eps=1e-8)
    beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))
    mixed_dir = F.normalize(alpha * u_v + beta * u_e, p=2, dim=-1, eps=1e-8)
    return mixed_dir * norm_v


@torch.no_grad()
def eval_cavity_sweep(
    flow_model: HolographicBrocaWaveFlowLeftBrain,
    length_predictor: HolographicClauseLengthPredictor,
    slot_conditioner: Optional[HolographicSlotConditioner],
    translator: ContinuousToTextTranslator32D,
    encoder: HolographicCharEncoderV3CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    tokenizer: Any,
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
    alphas: Sequence[float] = (1.0, 0.85, 0.70, 0.55),
) -> Dict[str, Any]:
    """
    End-to-End Hypersphere Cavity Perturbation Sweep:
    Perturbs `z_god_pred` on the hypersphere at `alpha in [1.0, 0.85, 0.70, 0.55]` BEFORE
    calling frozen `HierarchicalGodUnfolderV4CUDA(z_noisy)`, verifying end-to-end resilience
    to Right-Brain planning drift.
    """
    n = min(int(n_items), int(val_cache["target_ids"].size(0)))
    pad_id = int(val_cache["pad_id"])
    amp_ctx, _ = get_amp_context(device)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)

    noise_gen = torch.Generator(device="cpu").manual_seed(seed + 303)
    eps_g_all = torch.randn((n, encoder.z_dim), generator=noise_gen, dtype=torch.float32).to(device)

    clean_z_raw = val_cache["target_z_god"][:n].float()
    gt_z_cpu = clean_z_raw.cpu()
    t_ids_cpu = val_cache["target_ids"][:n].long().cpu()
    true_lens = val_cache["target_len"][:n].long().cpu().tolist()
    recs = val_cache["recs"][:n]

    alpha_metrics: Dict[str, Any] = {}
    sample_texts_by_alpha: Dict[str, List[str]] = {}
    sample_rt_z_by_alpha: Dict[str, List[float]] = {}

    for alpha in alphas:
        z_noisy_raw = _spherical_mix_exact(clean_z_raw, eps_g_all, float(alpha))
        z_noisy_wht = (z_noisy_raw - g_mean) / g_std
        input_z_cos = float(F.cosine_similarity(z_noisy_raw, clean_z_raw, dim=-1).mean().item())

        texts: List[str] = []
        id_seqs: List[List[int]] = []
        confs: List[float] = []
        gen_lens: List[int] = []
        noisy_unf_pos_maes: List[float] = []

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            c_max = max(int(val_cache["ctx_len"][s:e].max().item()), 1)
            ctx_h, ctx_m = get_cached_ctx_tokens(
                val_cache, slice(s, e), c_max, pad_id, encoder, amp_ctx
            )

            # Perturb z_god BEFORE calling frozen HierarchicalGodUnfolderV4CUDA(z_noisy)
            with _fp32_autocast_off(device):
                unf_noisy = god_unfolder(z_noisy_raw[s:e])
                unf_clean = get_cached_unfold_out(val_cache, slice(s, e), god_unfolder=god_unfolder)
                b_cur = e - s
                p_clean = torch.sigmoid(unf_clean["gate_logits_l2"].float()).view(b_cur, -1)
                pos_c = unf_clean["pos_hat_l2"].float().view(b_cur, -1)
                pos_n = unf_noisy["pos_hat_l2"].float().view(b_cur, -1)
                act = p_clean >= 0.5
                k_fb = min(2, p_clean.size(1))
                top_idx = torch.topk(p_clean, k=k_fb, dim=-1).indices
                fb = torch.zeros_like(act).scatter_(1, top_idx, True)
                act_eff = torch.where(act.any(dim=-1, keepdim=True), act, fb)
                mae_b = ((pos_n - pos_c).abs() * act_eff.float()).sum(dim=-1) / act_eff.float().sum(
                    dim=-1
                ).clamp(min=1.0)
                noisy_unf_pos_maes.extend(mae_b.cpu().tolist())

            holo_cond = (
                slot_conditioner(unf_noisy)
                if (flow_model.cond_mode == "holo_unfold" and slot_conditioner is not None)
                else None
            )
            oracle_h_tokens = None
            oracle_mask = None
            if flow_model.cond_mode == "oracle_h_tokens":
                t_len_b = val_cache["target_len"][s:e].long()
                t_max_true = max(int(t_len_b.max().item()), 1)
                t_ids_ora = val_cache["target_ids"][s:e, :t_max_true].long()
                oracle_mask = (t_ids_ora != pad_id).float()
                with amp_ctx:
                    oracle_h_tokens = encoder.encode_tokens(t_ids_ora, oracle_mask)

            gen_ode = torch.Generator(device=device).manual_seed(seed + 404 + s)
            out = flow_model.sample(
                z_god_wht=z_noisy_wht[s:e],
                ctx_tokens=ctx_h,
                ctx_mask=ctx_m,
                holo_cond=holo_cond,
                oracle_h_tokens=oracle_h_tokens,
                oracle_mask=oracle_mask,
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
            id_seqs.extend(out["gen_id_seqs"])
            confs.extend(out["gen_confs"])
            gen_lens.extend(len(seq) for seq in out["gen_id_seqs"])

        gen_z = reencode_texts_z_god(texts, encoder, tokenizer, max_target_len, batch_size, device)
        rt = compute_round_trip_z_and_unfold(
            gen_z, gt_z_cpu, god_unfolder, stats, device=device, batch_size=batch_size
        )

        char_accs = [
            aligned_content_acc(id_seqs[i], t_ids_cpu[i, : true_lens[i]].tolist(), tokenizer)
            for i in range(n)
        ]
        bg_f1 = [char_bigram_f1(texts[i], recs[i]["target_text"]) for i in range(n)]
        ug_f1 = [char_unigram_bag_f1(texts[i], recs[i]["target_text"]) for i in range(n)]
        mean_bg = sum(bg_f1) / max(len(bg_f1), 1)
        mean_ug = sum(ug_f1) / max(len(ug_f1), 1)

        key = f"{float(alpha):.2f}"
        alpha_metrics[key] = {
            "alpha": float(alpha),
            "n": n,
            "input_z_god_cos": round(input_z_cos, 6),
            "noisy_unfold_l2_pos_mae": sum(noisy_unf_pos_maes) / max(len(noisy_unf_pos_maes), 1),
            "char_acc_pred_len": sum(char_accs) / max(len(char_accs), 1),
            "char_bigram_f1": mean_bg,
            "char_unigram_bag_f1": mean_ug,
            "order_retention": order_retention_score(mean_bg, mean_ug),
            "round_trip_cos_z_god_raw": float(rt["g_raw"].mean().item()),
            "round_trip_cos_z_god_wht": float(rt["g_wht"].mean().item()),
            "rt_unfold_l2_pos_mae": float(rt["unfold_l2_pos_mae"].mean().item()),
            "translator_mean_conf": sum(confs) / max(len(confs), 1),
            "non_stutter_rate": sum(non_stutter_rate(t) for t in texts) / max(len(texts), 1),
            "mean_gen_len": sum(gen_lens) / max(len(gen_lens), 1),
        }
        sample_texts_by_alpha[key] = texts[:6]
        sample_rt_z_by_alpha[key] = [round(float(x), 4) for x in rt["g_raw"][:6].tolist()]

    qual_samples = []
    for i in range(min(6, n)):
        rec = recs[i]
        qual_samples.append(
            {
                "doc_id": rec.get("doc_id", f"val_{i}"),
                "ctx_text": rec["ctx_text"],
                "target_text": rec["target_text"],
                "by_alpha": {
                    f"{float(a):.2f}": {
                        "gen_text": sample_texts_by_alpha[f"{float(a):.2f}"][i],
                        "round_trip_cos_z_raw": sample_rt_z_by_alpha[f"{float(a):.2f}"][i],
                    }
                    for a in alphas
                },
            }
        )

    return {
        "cond_mode": flow_model.cond_mode,
        "decoding_mode": "wave_2plus1",
        "by_alpha": alpha_metrics,
        "qualitative_samples": qual_samples,
    }


# ---------------------------------------------------------------------------
# End-to-End Conditioning Ablation Runner & Markdown Report Renderer
# ---------------------------------------------------------------------------


def run_single_cond_mode_experiment(
    cond_mode: str,
    encoder: HolographicCharEncoderV3CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    translator: ContinuousToTextTranslator32D,
    tokenizer: Any,
    train_cache: Dict[str, Any],
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    proto_unit: torch.Tensor,
    tok_emb_unit: torch.Tensor,
    w_sub: torch.Tensor,
    logit_scale: float,
    steps: int,
    batch_size: int,
    d_flow: int,
    n_heads: int,
    n_layers: int,
    block_size: int,
    t_draft: float,
    draft_steps: int,
    block_steps: int,
    ode_steps_1shot: int,
    max_target_len: int,
    slot_gate_threshold: float,
    min_active_slots: int,
    cavity_items: int,
    device: torch.device,
    seed: int,
    decoding_modes: Sequence[str] = ("parallel_1shot", "b1_blockwise", "wave_2plus1"),
    save_ckpt_dir: Optional[str] = None,
) -> Dict[str, Any]:
    set_seed(seed)
    t_start = time.time()

    slot_conditioner: Optional[HolographicSlotConditioner] = None
    if cond_mode == "holo_unfold":
        slot_conditioner = HolographicSlotConditioner(
            num_l1_buckets=int(god_unfolder.num_l1_buckets),
            num_l2_subbuckets=int(god_unfolder.num_l2_subbuckets),
            sketch_dim=int(god_unfolder.sketch_dim),
            d_flow=d_flow,
            num_pos_freqs=int(getattr(encoder, "num_pos_freqs", 8)),
            slot_id_dim=32,
            slot_gate_threshold=slot_gate_threshold,
            min_active_slots=min_active_slots,
        ).to(device)

    flow_model = HolographicBrocaWaveFlowLeftBrain(
        cond_mode=cond_mode,
        proto_unit=proto_unit,
        tok_emb_unit=tok_emb_unit,
        sub_mean=stats["sub_mean"],
        sub_std=stats["sub_std"],
        w_sub=w_sub,
        vocab_size=int(proto_unit.size(0)),
        d_sub=int(encoder.d_sub),
        d_model=int(encoder.d_model),
        z_dim=int(encoder.z_dim),
        d_flow=d_flow,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=max(128, max_target_len + 16),
        num_pos_freqs=int(getattr(encoder, "num_pos_freqs", 8)),
        init_proto_temp=logit_scale,
    ).to(device)

    length_predictor = HolographicClauseLengthPredictor(
        d_model=int(encoder.d_model),
        z_dim=int(encoder.z_dim),
        d_flow=d_flow,
        hidden_dim=min(256, max(64, d_flow // 2)),
        use_holo=(cond_mode == "holo_unfold"),
    ).to(device)

    t_tr0 = time.time()
    train_summary = train_holographic_wave_flow(
        flow_model=flow_model,
        length_predictor=length_predictor,
        slot_conditioner=slot_conditioner,
        encoder=encoder,
        god_unfolder=god_unfolder,
        train_cache=train_cache,
        stats=stats,
        logit_scale=logit_scale,
        steps=steps,
        batch_size=batch_size,
        block_size=block_size,
        max_target_len=max_target_len,
        device=device,
    )
    _sync_if_cuda(device)
    t_train_sec = time.time() - t_tr0

    t_ev0 = time.time()
    head_to_head = evaluate_head_to_head(
        flow_model=flow_model,
        length_predictor=length_predictor,
        slot_conditioner=slot_conditioner,
        translator=translator,
        encoder=encoder,
        god_unfolder=god_unfolder,
        tokenizer=tokenizer,
        train_cache=train_cache,
        val_cache=val_cache,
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
        decoding_modes=decoding_modes,
    )
    _sync_if_cuda(device)
    t_eval_sec = time.time() - t_ev0

    t_sw0 = time.time()
    role_swap = eval_role_swap_reconstruction(
        flow_model=flow_model,
        length_predictor=length_predictor,
        slot_conditioner=slot_conditioner,
        translator=translator,
        encoder=encoder,
        god_unfolder=god_unfolder,
        tokenizer=tokenizer,
        stats=stats,
        device=device,
        decoding_mode="wave_2plus1",
        block_size=block_size,
        t_draft=t_draft,
        draft_steps=draft_steps,
        block_steps=block_steps,
        ode_steps_1shot=ode_steps_1shot,
        max_target_len=max_target_len,
        seed=seed,
    )
    _sync_if_cuda(device)
    t_swap_sec = time.time() - t_sw0

    t_cv0 = time.time()
    cavity = eval_cavity_sweep(
        flow_model=flow_model,
        length_predictor=length_predictor,
        slot_conditioner=slot_conditioner,
        translator=translator,
        encoder=encoder,
        god_unfolder=god_unfolder,
        tokenizer=tokenizer,
        val_cache=val_cache,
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
        n_items=cavity_items,
    )
    _sync_if_cuda(device)
    t_cavity_sec = time.time() - t_cv0

    saved_ckpt_path: Optional[str] = None
    if save_ckpt_dir:
        assert_colab_drive_mounted(save_ckpt_dir)
        os.makedirs(save_ckpt_dir, exist_ok=True)
        saved_ckpt_path = os.path.join(save_ckpt_dir, f"phase4_v3_{cond_mode}.pt")
        payload = {
            "cond_mode": cond_mode,
            "flow_state": {k: v.detach().cpu() for k, v in flow_model.state_dict().items()},
            "length_predictor_state": {
                k: v.detach().cpu() for k, v in length_predictor.state_dict().items()
            },
            "slot_conditioner_state": (
                {k: v.detach().cpu() for k, v in slot_conditioner.state_dict().items()}
                if slot_conditioner is not None
                else None
            ),
            "stats": {k: v.detach().cpu() for k, v in stats.items()},
            "train_summary": train_summary,
        }
        torch.save(payload, saved_ckpt_path)

    return {
        "cond_mode": cond_mode,
        "train_summary": train_summary,
        "head_to_head": head_to_head,
        "role_swap": role_swap,
        "cavity_sweep": cavity,
        "saved_ckpt": saved_ckpt_path,
        "timings_sec": {
            "train": round(t_train_sec, 2),
            "eval_head_to_head": round(t_eval_sec, 2),
            "eval_role_swap": round(t_swap_sec, 2),
            "eval_cavity": round(t_cavity_sec, 2),
            "total": round(time.time() - t_start, 2),
        },
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = report["meta"]
    hp = meta["hyperparams"]
    lines.append(
        "# Phase 4 v3 Holographic-Conditioned Left Brain 50k Verification Report (#089 / Gate 3)"
    )
    lines.append("")
    lines.append(
        f"- **P1 v3 Checkpoint**: `{meta['p1_ckpt']}` | **P0 v4 Unfolder**: `{meta['p0_ckpt']}` | "
        f"**Translator32D**: `{meta['translator_source']}`"
    )
    lines.append(
        f"- **Corpus**: `{meta['corpus_source']}` | **Device**: `{meta['device']}` | "
        f"**Seed**: `{meta['seed']}` | **Total Wall Time**: `{meta['timings_sec']['total']:.1f}s`"
    )
    lines.append(
        f"- **Counts**: Train `{meta['counts']['train']}` (`{meta['cache_mb']['train']:.1f} MB` cache), "
        f"Unseen Val `{meta['counts']['val']}` (Short `L<=32`: `{meta['counts']['val_short']}`, "
        f"Long `33<=L<=88`: `{meta['counts']['val_long']}`)"
    )
    lines.append(
        f"- **Hyperparams**: `d_flow={hp['d_flow']}, n_heads={hp['n_heads']}, n_layers={hp['n_layers']}`, "
        f"`steps={hp['steps']}`, `batch_size={hp['batch_size']}`, `W={hp['block_size']}`, "
        f"`t_draft={hp['t_draft']}`, `max_target_len={hp['max_target_len']}`, "
        f"`slot_gate_threshold={hp['slot_gate_threshold']}`"
    )
    lines.append("")

    # Translator32D Audit
    lines.append("## 1. `ContinuousToTextTranslator32D` Audit (Val Noise Sweep)")
    lines.append("")
    lines.append(
        "| Noise `sigma` | Token Acc (Overall) | Token Acc (Short L<=32) | Token Acc (Long 33<=L<=88) | Valid/PAD Acc | Valid Acc | PAD Acc |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for k, row in report["translator_32d"]["noise_sweep"].items():
        lines.append(
            f"| `{k}` | {row['token_acc_overall']*100:.2f}% | {row['token_acc_short']*100:.2f}% | "
            f"{row['token_acc_long']*100:.2f}% | {row['valid_pad_acc']*100:.2f}% | "
            f"{row['valid_acc']*100:.2f}% | {row['pad_acc']*100:.2f}% |"
        )
    lines.append("")

    # Conditioning Ablation Summary Table
    lines.append("## 2. Conditioning Ablation Headline Comparison (`wave_2plus1`, Order-Sensitive Metrics)")
    lines.append("")
    lines.append(
        "| Cond Mode | Val CharAcc (Pred / Ora) | Short<=32 | Long 33-88 | BigramF1 | UnigramBagF1 | OrderRetention | Train[:200]-Val dCharAcc | RT `z_god` cos | RT Unfold L2 PosMAE | RoleSwap EntityOrder | Cavity `a=0.85` BigramF1 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        "| *#075 Ref (P1 v2 flat)* | 26.78% / 33.31% | 34.75% | 8.72% | 35.89% | N/A | N/A | +3.85% | N/A | N/A | N/A | 28.60% |"
    )

    cond_results: Dict[str, Any] = report["cond_modes"]
    for cm, res in cond_results.items():
        h2h = res["head_to_head"]
        pm = h2h["primary_decoding_mode"]
        ov = h2h["val_by_mode"][pm]["overall"]
        sh = h2h["val_by_mode"][pm]["short"]
        lg = h2h["val_by_mode"][pm]["long"]
        gap = h2h["train_val_gap_primary"]
        rs = res["role_swap"]
        cv_85 = res["cavity_sweep"]["by_alpha"].get("0.85", {})
        cv_bg = cv_85.get("char_bigram_f1", 0.0)
        lines.append(
            f"| **`{cm}`** | {ov['char_acc_pred_len']*100:.2f}% / {ov['char_acc_oracle_len']*100:.2f}% | "
            f"{sh['char_acc_pred_len']*100:.2f}% | {lg['char_acc_pred_len']*100:.2f}% | "
            f"{ov['char_bigram_f1']*100:.2f}% | {ov['char_unigram_bag_f1']*100:.2f}% | "
            f"{ov['order_retention']:.3f} | {gap['char_acc_pred_len_gap']*100:+.2f}% | "
            f"{ov['round_trip_cos_z_god_raw']:.3f} | {ov['rt_unfold_l2_pos_mae']:.4f} | "
            f"{rs['entity_order_correct_rate']*100:.1f}% | {cv_bg*100:.2f}% |"
        )
    lines.append("")

    # Per-conditioning-mode detailed sections
    for cm, res in cond_results.items():
        lines.append(f"## 3. Detailed Breakdown: `cond_mode={cm}`")
        lines.append("")
        tr_s = res["train_summary"]
        lines.append(
            f"- **Final Flow Train Step**: `loss={tr_s['loss']:.4f}` (`x1={tr_s['loss_x1']:.4f}`, "
            f"`adj={tr_s['loss_adj']:.4f}`, `aux_ce={tr_s['loss_aux_ce']:.4f}`, "
            f"`gate={tr_s['loss_gate']:.4f}`, `len={tr_s['loss_len']:.3f}`, "
            f"`ms_per_step={tr_s['ms_per_step']:.1f}`)"
        )
        lines.append("")
        lines.append(
            "| Decoding Mode & Split | N | CharAcc (Pred / Ora) | BigramF1 | UnigramBagF1 | OrderRet | LenMAE | `%>32` | RT `z_god` (raw/wht) | RT Unfold PosMAE | NonStutter |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        h2h = res["head_to_head"]
        for bucket_title, bucket_key in [
            ("Val Overall", "overall"),
            ("Val Short<=32", "short"),
            ("Val Long33-88", "long"),
        ]:
            for dm, dsum in h2h["val_by_mode"].items():
                r = dsum[bucket_key]
                lines.append(
                    f"| `{dm}` ({bucket_title}) | {r['n']} | "
                    f"{r['char_acc_pred_len']*100:.2f}% / {r['char_acc_oracle_len']*100:.2f}% | "
                    f"{r['char_bigram_f1']*100:.2f}% | {r['char_unigram_bag_f1']*100:.2f}% | "
                    f"{r['order_retention']:.3f} | {r['length_mae_pred']:.2f} | "
                    f"{r['pct_gt_32_tokens']*100:.1f}% | "
                    f"{r['round_trip_cos_z_god_raw']:.3f}/{r['round_trip_cos_z_god_wht']:.3f} | "
                    f"{r['rt_unfold_l2_pos_mae']:.4f} | {r['non_stutter_rate']*100:.1f}% |"
                )
        tr_r = h2h["train_200_primary"]["overall"]
        lines.append(
            f"| `{h2h['primary_decoding_mode']}` (Train[:200]) | {tr_r['n']} | "
            f"{tr_r['char_acc_pred_len']*100:.2f}% / {tr_r['char_acc_oracle_len']*100:.2f}% | "
            f"{tr_r['char_bigram_f1']*100:.2f}% | {tr_r['char_unigram_bag_f1']*100:.2f}% | "
            f"{tr_r['order_retention']:.3f} | {tr_r['length_mae_pred']:.2f} | "
            f"{tr_r['pct_gt_32_tokens']*100:.1f}% | "
            f"{tr_r['round_trip_cos_z_god_raw']:.3f}/{tr_r['round_trip_cos_z_god_wht']:.3f} | "
            f"{tr_r['rt_unfold_l2_pos_mae']:.4f} | {tr_r['non_stutter_rate']*100:.1f}% |"
        )
        lines.append("")

        # Role-Swap Reconstruction Audit
        rs = res["role_swap"]
        lines.append(
            f"### Role-Swap End-to-End Reconstruction (`cond_mode={cm}`): "
            f"`EntityOrderCorrect={rs['entity_order_correct_rate']*100:.1f}%`, "
            f"`ExactEntityOrder={rs['entity_order_exact_rate']*100:.1f}%`, "
            f"`MeanUnfoldMaxDeltaPos={rs['mean_unfold_max_delta_pos']:.3f}`"
        )
        lines.append("")
        for i, pr in enumerate(rs["pairs"], 1):
            lines.append(
                f"{i}. **`{pr['name']}`** (`cos(z_A,z_B)={pr['cos_z_a_b']:.4f}`, "
                f"`unfold_max_delta_pos={pr['unfold_max_delta_pos']:.3f}`, "
                f"`shared_L2={pr['shared_active_l2']}`)"
            )
            lines.append(f"   - **A GT**: {pr['sent_a']}")
            lines.append(
                f"   - **A Gen** (`order_ok={pr['order_a']['order_correct']}`, "
                f"`BigramF1={pr['char_bigram_f1_a']:.3f}`): {pr['gen_a']}"
            )
            lines.append(f"   - **B GT**: {pr['sent_b']}")
            lines.append(
                f"   - **B Gen** (`order_ok={pr['order_b']['order_correct']}`, "
                f"`BigramF1={pr['char_bigram_f1_b']:.3f}`): {pr['gen_b']}"
            )
        lines.append("")

        # Cavity Perturbation Sweep
        lines.append(f"### Cavity Perturbation Sweep (`cond_mode={cm}`, Pre-Unfolder Hypersphere Noise)")
        lines.append("")
        lines.append(
            "| Alpha | Input `z_god` Cos | Noisy Unfold PosMAE | CharAcc | BigramF1 | UnigramBagF1 | OrderRet | RT `z_god` Raw | RT Unfold PosMAE | NonStutter |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a_k, r in res["cavity_sweep"]["by_alpha"].items():
            lines.append(
                f"| `{a_k}` | {r['input_z_god_cos']:.4f} | {r['noisy_unfold_l2_pos_mae']:.4f} | "
                f"{r['char_acc_pred_len']*100:.2f}% | {r['char_bigram_f1']*100:.2f}% | "
                f"{r['char_unigram_bag_f1']*100:.2f}% | {r['order_retention']:.3f} | "
                f"{r['round_trip_cos_z_god_raw']:.3f} | {r['rt_unfold_l2_pos_mae']:.4f} | "
                f"{r['non_stutter_rate']*100:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & Main Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Gate 3: Phase 4 v3 Holographic-Conditioned Left Brain 50k Verification "
            "& Conditioning-Ablation Suite (#089)"
        )
    )
    p.add_argument(
        "--p1_ckpt",
        type=str,
        required=True,
        help="Path to frozen Phase 1 v3 checkpoint dir (or compact .pt bundle)",
    )
    p.add_argument(
        "--p0_ckpt",
        type=str,
        default=None,
        help=(
            "Path to frozen Phase 0 v4 checkpoint dir containing `god_unfolder_v4.pt` "
            "(defaults to `teacher_ckpt` hint inside Phase 1 v3 `char_subspace_stats.pt`)"
        ),
    )
    p.add_argument(
        "--translator_ckpt",
        type=str,
        default=None,
        help="Optional pre-trained Phase 2 v3 Translator32D checkpoint; trains on-the-fly if omitted",
    )
    p.add_argument(
        "--corpus_path",
        type=str,
        default=None,
        help="Path to `corpus_planb_50k.jsonl` (auto-discovered if omitted, else falls back to --parquet_path)",
    )
    p.add_argument(
        "--parquet_path",
        type=str,
        default="data/Basic_ZH/chunked_mixed_omni.parquet",
        help="Fallback Parquet corpus path when `corpus_planb_50k.jsonl` is not found",
    )
    p.add_argument(
        "--cond_mode",
        type=str,
        default="holo_unfold",
        choices=["holo_unfold", "flat_zgod", "oracle_h_tokens", "all"],
        help="Conditioning ablation mode (`holo_unfold`, `flat_zgod`, `oracle_h_tokens`, or `all`)",
    )
    p.add_argument(
        "--steps",
        "--flow_steps",
        dest="steps",
        type=int,
        default=10000,
        help="Training steps for Left Brain per conditioning mode (default: 10000)",
    )
    p.add_argument(
        "--trans_steps",
        type=int,
        default=2000,
        help="On-the-fly Translator32D training steps when --translator_ckpt is omitted",
    )
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--d_flow", type=int, default=512)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--block_size", type=int, default=6)
    p.add_argument("--t_draft", type=float, default=0.45)
    p.add_argument("--draft_steps", type=int, default=4)
    p.add_argument("--block_steps", type=int, default=5)
    p.add_argument("--ode_steps_1shot", type=int, default=12)
    p.add_argument("--max_target_len", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=128)
    p.add_argument("--slot_gate_threshold", type=float, default=0.5)
    p.add_argument("--min_active_slots", type=int, default=2)
    p.add_argument("--cavity_items", type=int, default=200)
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_val_samples", type=int, default=0)
    p.add_argument("--out_dir", type=str, default="evals/phase4_v3_holographic_50k_out")
    p.add_argument("--save_ckpt", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    assert_colab_drive_mounted(args.out_dir)

    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    print(f"[Gate 3 #089] Starting Phase 4 v3 Holographic Left Brain Verification on {device}", flush=True)
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device=device)
    encoder: HolographicCharEncoderV3CUDA = p1_bundle["encoder"]

    p0_ckpt = args.p0_ckpt or p1_bundle.get("teacher_ckpt_hint")
    if not p0_ckpt:
        raise ValueError(
            "Missing --p0_ckpt and no `teacher_ckpt` hint found inside Phase 1 v3 checkpoint."
        )
    p0_bundle = load_frozen_phase0_v4_unfolder(p0_ckpt, device=device)
    god_unfolder: HierarchicalGodUnfolderV4CUDA = p0_bundle["god_unfolder"]

    tokenizer = CharTokenizer()
    splits, corpus_source = load_corpus_splits(
        corpus_path=args.corpus_path,
        parquet_path=args.parquet_path,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        seed=args.seed,
    )
    print(
        f"[Data] Loaded train={len(splits['train'])}, val={len(splits['val'])} from {corpus_source}",
        flush=True,
    )

    t_enc0 = time.time()
    train_cache = encode_records_split(
        splits["train"],
        encoder=encoder,
        god_unfolder=god_unfolder,
        tokenizer=tokenizer,
        device=device,
        max_target_len=args.max_target_len,
        max_ctx_len=args.max_ctx_len,
        encode_batch_size=256,
    )
    val_cache = encode_records_split(
        splits["val"],
        encoder=encoder,
        god_unfolder=god_unfolder,
        tokenizer=tokenizer,
        device=device,
        max_target_len=args.max_target_len,
        max_ctx_len=args.max_ctx_len,
        encode_batch_size=256,
    )
    stats = compute_train_whitening(train_cache)
    _sync_if_cuda(device)
    t_preencode = time.time() - t_enc0
    print(
        f"[Cache] Pre-encoded train ({train_cache['cache_mb']:.1f} MB) + "
        f"val ({val_cache['cache_mb']:.1f} MB) in {t_preencode:.1f}s.",
        flush=True,
    )

    # Translator32D: load pre-trained Phase 2 v3 checkpoint OR train on-the-fly
    t_tr0 = time.time()
    if args.translator_ckpt:
        translator = load_pretrained_translator_32d(
            args.translator_ckpt,
            d_sub=int(encoder.d_sub),
            vocab_size=int(tokenizer.vocab_size),
            device=device,
        )
        trans_train_stats: Dict[str, Any] = {"pretrained": True, "ckpt": args.translator_ckpt}
        translator_source = args.translator_ckpt
    else:
        translator = ContinuousToTextTranslator32D(
            d_sub=int(encoder.d_sub), hidden_dim=256, vocab_size=int(tokenizer.vocab_size)
        )
        trans_train_stats = train_translator_32d(
            translator, train_cache, stats, steps=args.trans_steps, device=device, batch_size=256
        )
        translator_source = f"on_the_fly_{args.trans_steps}steps"
    _sync_if_cuda(device)
    t_trans_sec = time.time() - t_tr0

    translator_eval = evaluate_translator_32d(
        translator, val_cache, stats, batch_size=256, device=device, seed=args.seed
    )
    translator_eval["train_summary"] = trans_train_stats

    modes_to_run = (
        list(VALID_COND_MODES) if args.cond_mode == "all" else [args.cond_mode]
    )
    cond_results: Dict[str, Any] = {}
    for cm in modes_to_run:
        print(f"\n==================== Running cond_mode='{cm}' ====================", flush=True)
        cond_results[cm] = run_single_cond_mode_experiment(
            cond_mode=cm,
            encoder=encoder,
            god_unfolder=god_unfolder,
            translator=translator,
            tokenizer=tokenizer,
            train_cache=train_cache,
            val_cache=val_cache,
            stats=stats,
            proto_unit=p1_bundle["proto_unit"],
            tok_emb_unit=p1_bundle["tok_emb_unit"],
            w_sub=p1_bundle["w_sub"],
            logit_scale=p1_bundle["logit_scale"],
            steps=args.steps,
            batch_size=args.batch_size,
            d_flow=args.d_flow,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            block_size=args.block_size,
            t_draft=args.t_draft,
            draft_steps=args.draft_steps,
            block_steps=args.block_steps,
            ode_steps_1shot=args.ode_steps_1shot,
            max_target_len=args.max_target_len,
            slot_gate_threshold=args.slot_gate_threshold,
            min_active_slots=args.min_active_slots,
            cavity_items=args.cavity_items,
            device=device,
            seed=args.seed,
            save_ckpt_dir=args.out_dir if args.save_ckpt else None,
        )

    total_time = time.time() - t0
    val_lens = val_cache["target_len"].long().cpu()
    report = {
        "meta": {
            "p1_ckpt": p1_bundle["ckpt_path"],
            "p1_step": p1_bundle["global_step"],
            "p0_ckpt": p0_bundle["ckpt_path"],
            "p0_step": p0_bundle["global_step"],
            "translator_source": translator_source,
            "corpus_source": corpus_source,
            "cond_modes_run": modes_to_run,
            "device": str(device),
            "seed": args.seed,
            "hyperparams": {
                "d_flow": args.d_flow,
                "n_heads": args.n_heads,
                "n_layers": args.n_layers,
                "steps": args.steps,
                "trans_steps": args.trans_steps,
                "batch_size": args.batch_size,
                "block_size": args.block_size,
                "t_draft": args.t_draft,
                "draft_steps": args.draft_steps,
                "block_steps": args.block_steps,
                "ode_steps_1shot": args.ode_steps_1shot,
                "max_target_len": args.max_target_len,
                "max_ctx_len": args.max_ctx_len,
                "slot_gate_threshold": args.slot_gate_threshold,
                "min_active_slots": args.min_active_slots,
                "cavity_items": args.cavity_items,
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
                "translator": round(t_trans_sec, 2),
                "total": round(total_time, 2),
            },
        },
        "translator_32d": translator_eval,
        "cond_modes": cond_results,
    }

    assert_colab_drive_mounted(args.out_dir)
    out_json = os.path.join(args.out_dir, "phase4_v3_holographic_report.json")
    out_md = os.path.join(args.out_dir, "phase4_v3_holographic_report.md")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(report, fj, ensure_ascii=False, indent=2)
    md_text = render_markdown_report(report)
    with open(out_md, "w", encoding="utf-8") as fm:
        fm.write(md_text)

    print(f"\n[Gate 3 #089] Completed in {total_time:.1f}s!", flush=True)
    print(f"  JSON report: {out_json}", flush=True)
    print(f"  MD   report: {out_md}", flush=True)
    return report


if __name__ == "__main__":
    main()
