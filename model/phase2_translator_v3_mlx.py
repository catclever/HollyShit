"""
Phase 2 v3 Continuous-to-Text 32-D Character-Subspace Translator (Apple Silicon MLX).

Native MLX physical renderer twin of `ContinuousToTextTranslator32DCUDA`:
  - Identical Graveyard #1 guard: noiseless linear center anchor (`anchor_proj`) +
    neighbor-only Conv1d(k=3, NLC) with center tap `weight[:, 1, :]` strictly
    zero-masked on every forward pass.
  - Identical Graveyard #2 guard: decoupled 2-layer GELU `valid_head` and greedy
    decoding with first-invalid tail truncation (`decode_greedy`), producing bit-for-bit
    greedy parity with CUDA.
  - Seamless PyTorch `.safetensors` loading (`load_cuda_safetensors_into_mlx` /
    `load_from_safetensors`), automatically transposing Conv1d weights from
    `(out_c, in_c, k=3)` to MLX `(out_c, k=3, in_c)` and remapping `valid_head.0/2`
    into `valid_head.layers.0/2`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _resolve_safetensors_path(safetensors_path: str) -> str:
    if os.path.isdir(safetensors_path):
        cand = os.path.join(safetensors_path, "translator_32d.safetensors")
        if os.path.isfile(cand):
            return cand
        raise FileNotFoundError(f"translator_32d.safetensors not found in directory: {safetensors_path}")
    if not os.path.isfile(safetensors_path):
        raise FileNotFoundError(f"Safetensors file not found: {safetensors_path}")
    return safetensors_path


def _load_raw_safetensors(resolved_path: str) -> Tuple[Dict[str, Any], bool]:
    """
    Loads `.safetensors` preferring `safetensors.numpy` (zero-torch, direct numpy
    arrays for explicit `np.transpose`), falling back to native `mx.load` (e.g. for
    bf16 weights or environments without `safetensors`).
    """
    try:
        from safetensors.numpy import load_file as load_np_safetensors

        return dict(load_np_safetensors(resolved_path)), True
    except Exception:
        loaded = mx.load(resolved_path)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected dict of tensors from {resolved_path}, got {type(loaded)}")
        return loaded, False


class ContinuousToTextTranslator32DMLX(nn.Module):
    """
    Apple Silicon MLX native twin of `ContinuousToTextTranslator32DCUDA`.
    """

    def __init__(
        self,
        d_sub: int = 32,
        hidden_dim: int = 256,
        vocab_size: int = 8000,
        neighbor_jitter_std: float = 0.05,
    ):
        super().__init__()
        self.d_sub = int(d_sub)
        self.hidden_dim = int(hidden_dim)
        self.vocab_size = int(vocab_size)
        self.neighbor_jitter_std = float(neighbor_jitter_std)

        # Clean noiseless linear center anchor
        self.anchor_proj = nn.Linear(self.d_sub, self.hidden_dim)

        # Neighbor-only Conv1d in NLC format: weight shape (hidden_dim, kernel_size=3, d_sub)
        self.neighbor_conv = nn.Conv1d(
            in_channels=self.d_sub,
            out_channels=self.hidden_dim,
            kernel_size=3,
            padding=1,
            bias=True,
        )

        # Persistent non-trainable buffers matching CUDA
        self.center_zero_mask = mx.array([[[1.0], [0.0], [1.0]]], dtype=mx.float32)  # (1, 3, 1)
        self.sub_std = mx.ones((self.d_sub,), dtype=mx.float32)

        # Gated neighbor residual (zero weight, -2.0 bias matching CUDA init)
        self.neighbor_gate = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.neighbor_gate.weight = mx.zeros((self.hidden_dim, self.hidden_dim), dtype=mx.float32)
        self.neighbor_gate.bias = mx.full((self.hidden_dim,), -2.0, dtype=mx.float32)

        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.vocab_head = nn.Linear(self.hidden_dim, self.vocab_size)

        # Decoupled 2-layer GELU termination head (0 = PAD/invalid, 1 = valid token)
        self.valid_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

        self.freeze(recurse=False, keys=["center_zero_mask", "sub_std"])

    def get_config(self) -> Dict[str, Any]:
        return {
            "version": 3,
            "d_sub": self.d_sub,
            "hidden_dim": self.hidden_dim,
            "vocab_size": self.vocab_size,
            "neighbor_jitter_std": self.neighbor_jitter_std,
        }

    def set_sub_std(self, sub_std: mx.array) -> None:
        arr = mx.array(sub_std, dtype=mx.float32).reshape((-1,))
        if arr.shape[0] != self.d_sub:
            raise ValueError(
                f"Expected sub_std with {self.d_sub} elements, got shape {arr.shape}"
            )
        self.sub_std = mx.maximum(arr, mx.array(1e-6, dtype=mx.float32))

    def __call__(
        self,
        x_phys: mx.array,
        apply_neighbor_jitter: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        """
        Args:
            x_phys: `(B, L, d_sub)` raw physical `h_sub` coordinates in NLC layout.
            apply_neighbor_jitter: Defaults to False for deterministic physical rendering.
                When True, perturbs ONLY `x_nbr` (never `h_center`).

        Returns:
            `(vocab_logits [B, L, vocab_size], valid_logits [B, L, 2])`
        """
        if x_phys.ndim != 3 or x_phys.shape[-1] != self.d_sub:
            raise ValueError(
                f"Expected x_phys of shape (B, L, {self.d_sub}), got {x_phys.shape}"
            )

        # 1. Clean noiseless linear center anchor (Graveyard #1 guard)
        h_center = self.anchor_proj(x_phys)

        # 2. Neighbor-only Conv1d with strictly zero-masked center tap w[:, 1, :]
        if apply_neighbor_jitter and self.neighbor_jitter_std > 0.0:
            std = self.sub_std.astype(x_phys.dtype).reshape((1, 1, self.d_sub))
            x_nbr = x_phys + (self.neighbor_jitter_std * std) * mx.random.normal(
                shape=x_phys.shape, dtype=x_phys.dtype
            )
        else:
            x_nbr = x_phys

        w_masked = self.neighbor_conv.weight * self.center_zero_mask.astype(
            self.neighbor_conv.weight.dtype
        )
        h_nbr = mx.conv1d(
            x_nbr,
            w_masked,
            self.neighbor_conv.stride,
            self.neighbor_conv.padding,
            self.neighbor_conv.dilation,
            self.neighbor_conv.groups,
        )
        if "bias" in self.neighbor_conv:
            h_nbr = h_nbr + self.neighbor_conv.bias

        # 3. Gated neighbor residual + LayerNorm
        gate = mx.sigmoid(self.neighbor_gate(h_center))
        h = self.out_norm(h_center + gate * nn.gelu(h_nbr))

        vocab_logits = self.vocab_head(h)
        valid_logits = self.valid_head(h)
        return vocab_logits, valid_logits

    def forward(
        self,
        x_phys: mx.array,
        apply_neighbor_jitter: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        return self.__call__(x_phys, apply_neighbor_jitter=apply_neighbor_jitter)

    def decode_greedy(
        self,
        x_phys: mx.array,
        valid_threshold: float = 0.5,
        pad_token_id: int = 256,
        eos_token_id: Optional[int] = None,
        truncate_at_first_invalid: bool = True,
    ) -> Tuple[mx.array, mx.array]:
        """
        Deterministic greedy physical-to-discrete decoding matching
        `ContinuousToTextTranslator32DCUDA.decode_greedy` bit-for-bit.

        Returns:
            `(token_ids [B, L] int32, active_mask [B, L] bool)`
        """
        vocab_logits, valid_logits = self.__call__(x_phys, apply_neighbor_jitter=False)
        raw_ids = mx.argmax(vocab_logits, axis=-1).astype(mx.int32)
        valid_prob = mx.softmax(valid_logits.astype(mx.float32), axis=-1)[..., 1]
        raw_valid = valid_prob >= float(valid_threshold)

        bsz = int(x_phys.shape[0])
        seq_len = int(x_phys.shape[1])
        if seq_len == 0:
            return raw_ids, raw_valid

        if truncate_at_first_invalid:
            if seq_len > 1:
                invalid = mx.logical_not(raw_valid)
                zeros_col0 = mx.zeros((bsz, 1), dtype=mx.bool_)
                invalid_after_0 = mx.concatenate([zeros_col0, invalid[:, 1:]], axis=1)
                truncated_tail = mx.cumsum(invalid_after_0.astype(mx.int32), axis=-1) > 0
                active_mask = mx.logical_and(raw_valid, mx.logical_not(truncated_tail))
            else:
                active_mask = raw_valid

            if eos_token_id is not None and seq_len > 1:
                is_eos = mx.logical_and(raw_ids == int(eos_token_id), active_mask)
                zeros_col0 = mx.zeros((bsz, 1), dtype=mx.bool_)
                is_eos_after_0 = mx.concatenate([zeros_col0, is_eos[:, 1:]], axis=1)
                seen_eos = mx.cumsum(is_eos_after_0.astype(mx.int32), axis=-1)
                post_eos = mx.concatenate([zeros_col0, seen_eos[:, :-1] > 0], axis=1)
                active_mask = mx.logical_and(active_mask, mx.logical_not(post_eos))
        else:
            active_mask = raw_valid

        pad_fill = mx.full(raw_ids.shape, int(pad_token_id), dtype=mx.int32)
        token_ids = mx.where(active_mask, raw_ids, pad_fill)
        return token_ids, active_mask

    def load_from_safetensors(
        self,
        safetensors_path: str,
        strict: bool = True,
    ) -> "ContinuousToTextTranslator32DMLX":
        return load_cuda_safetensors_into_mlx(self, safetensors_path, strict=strict)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path_or_dir: str,
        strict: bool = True,
    ) -> "ContinuousToTextTranslator32DMLX":
        """
        Instantiates `ContinuousToTextTranslator32DMLX` from a saved CUDA checkpoint
        directory or `.safetensors` file (auto-discovering `d_sub`, `hidden_dim`,
        `vocab_size`, and `neighbor_jitter_std` from `translator_32d_meta.json` or
        tensor shapes).
        """
        resolved_path = _resolve_safetensors_path(ckpt_path_or_dir)
        ckpt_dir = os.path.dirname(os.path.abspath(resolved_path))
        meta_path = os.path.join(ckpt_dir, "translator_32d_meta.json")

        cfg: Dict[str, Any] = {}
        if os.path.isfile(meta_path) and os.path.getsize(meta_path) > 0:
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta_obj = json.load(f)
                if isinstance(meta_obj, dict) and isinstance(meta_obj.get("config"), dict):
                    cfg = meta_obj["config"]
            except (OSError, ValueError):
                cfg = {}

        if not all(k in cfg for k in ("d_sub", "hidden_dim", "vocab_size")):
            raw_weights, _ = _load_raw_safetensors(resolved_path)
            inferred_hidden = int(raw_weights["anchor_proj.weight"].shape[0])
            inferred_d_sub = int(raw_weights["anchor_proj.weight"].shape[1])
            inferred_vocab = int(raw_weights["vocab_head.weight"].shape[0])
        else:
            inferred_hidden = int(cfg["hidden_dim"])
            inferred_d_sub = int(cfg["d_sub"])
            inferred_vocab = int(cfg["vocab_size"])

        model = cls(
            d_sub=int(cfg.get("d_sub", inferred_d_sub)),
            hidden_dim=int(cfg.get("hidden_dim", inferred_hidden)),
            vocab_size=int(cfg.get("vocab_size", inferred_vocab)),
            neighbor_jitter_std=float(cfg.get("neighbor_jitter_std", 0.05)),
        )
        load_cuda_safetensors_into_mlx(model, resolved_path, strict=strict)
        model.eval()
        return model


def load_cuda_safetensors_into_mlx(
    model: ContinuousToTextTranslator32DMLX,
    safetensors_path: str,
    strict: bool = True,
) -> ContinuousToTextTranslator32DMLX:
    """
    Loads a PyTorch/CUDA `translator_32d.safetensors` file (or checkpoint directory)
    into `ContinuousToTextTranslator32DMLX`:
      - Transposes `neighbor_conv.weight` from PyTorch `(out_c, in_c, k=3)` to MLX
        `(out_c, k=3, in_c)` via `np.transpose(..., (0, 2, 1))`.
      - Transposes `center_zero_mask` from `(1, 1, 3)` to `(1, 3, 1)`.
      - Maps PyTorch `valid_head.0.*` / `valid_head.2.*` to MLX
        `valid_head.layers.0.*` / `valid_head.layers.2.*`.
      - Restores calibrated `sub_std` buffer verbatim.
    """
    resolved_path = _resolve_safetensors_path(safetensors_path)
    raw_weights, loaded_as_np = _load_raw_safetensors(resolved_path)

    mapped: Dict[str, mx.array] = {}
    for key, val in raw_weights.items():
        if key.startswith("valid_head.0."):
            new_key = "valid_head.layers.0." + key[len("valid_head.0.") :]
        elif key.startswith("valid_head.2."):
            new_key = "valid_head.layers.2." + key[len("valid_head.2.") :]
        else:
            new_key = key

        if loaded_as_np:
            arr = np.asarray(val)
            if new_key == "neighbor_conv.weight":
                if arr.ndim == 3 and arr.shape == (model.hidden_dim, model.d_sub, 3):
                    arr = np.transpose(arr, (0, 2, 1))
                elif arr.ndim == 3 and arr.shape == (model.hidden_dim, 3, model.d_sub):
                    pass
                else:
                    raise ValueError(
                        f"Unexpected neighbor_conv.weight shape {arr.shape}; expected "
                        f"({model.hidden_dim}, {model.d_sub}, 3) or ({model.hidden_dim}, 3, {model.d_sub})"
                    )
            elif new_key == "center_zero_mask":
                if arr.shape == (1, 1, 3):
                    arr = np.transpose(arr, (0, 2, 1))
            mx_val = mx.array(np.ascontiguousarray(arr))
        else:
            mx_arr = val
            if new_key == "neighbor_conv.weight":
                if mx_arr.ndim == 3 and mx_arr.shape == (model.hidden_dim, model.d_sub, 3):
                    mx_arr = mx.transpose(mx_arr, (0, 2, 1))
                elif mx_arr.ndim == 3 and mx_arr.shape == (model.hidden_dim, 3, model.d_sub):
                    pass
                else:
                    raise ValueError(
                        f"Unexpected neighbor_conv.weight shape {mx_arr.shape}; expected "
                        f"({model.hidden_dim}, {model.d_sub}, 3) or ({model.hidden_dim}, 3, {model.d_sub})"
                    )
            elif new_key == "center_zero_mask":
                if mx_arr.shape == (1, 1, 3):
                    mx_arr = mx.transpose(mx_arr, (0, 2, 1))
            mx_val = mx_arr

        mapped[new_key] = mx_val

    # Always enforce strict center-tap zero mask (Graveyard #1)
    if "center_zero_mask" not in mapped:
        mapped["center_zero_mask"] = mx.array([[[1.0], [0.0], [1.0]]], dtype=mx.float32)

    weights_list: List[Tuple[str, mx.array]] = list(mapped.items())
    model.load_weights(weights_list, strict=strict)

    if "sub_std" in mapped:
        model.sub_std = mapped["sub_std"].astype(mx.float32)
    model.center_zero_mask = mx.array([[[1.0], [0.0], [1.0]]], dtype=mx.float32)
    model.freeze(recurse=False, keys=["center_zero_mask", "sub_std"])
    mx.eval(model.parameters())
    return model


ContinuousToTextTranslator32D = ContinuousToTextTranslator32DMLX

__all__ = [
    "ContinuousToTextTranslator32DMLX",
    "ContinuousToTextTranslator32D",
    "load_cuda_safetensors_into_mlx",
]
