"""
Phase 2 v3 Continuous-to-Text 32-D Character-Subspace Translator (PyTorch / CUDA).

Promotes the #074/#075-proven 99.97%-accurate `ContinuousToTextTranslator32D` into a
standalone production module with strict architectural guards against:
  - Graveyard #1 (Deblur Trap): clean noiseless linear center anchor (`anchor_proj`),
    gated neighbor-only Conv1d(k=3) with strictly zero-masked center tap `[:, :, 1]`
    in forward, and neighbor-only jitter (never perturbing valid center coordinates).
  - Graveyard #2 (Mixed PAD CE / Post-EOS Tail): decoupled termination head
    (`valid_head`: hidden_dim -> 64 -> 2) trained separately from valid-token vocab CE,
    with widened per-item PAD noise `u ~ U(0.0, pad_noise_max) * sub_std` (#075) and
    first-invalid truncation in `decode_greedy`.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
import threading
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file

from model.phase0_god_encoder_v4_cuda import _mps_safe_layernorm
from training.infra.colab_drive_guard import assert_colab_drive_mounted


def _fp32_autocast_ctx(device_type: str):
    if device_type in ("cuda", "cpu", "mps", "xpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


def _torch_load_compat(path: str, map_location: Union[str, torch.device] = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        return torch.load(path, map_location=map_location, weights_only=False)


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.detach().cpu().item())
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return str(obj)


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    tmp_path = f"{path}.{os.getpid()}_{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(_to_json_safe(payload), f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class ContinuousToTextTranslator32DCUDA(nn.Module):
    """
    Phase 2 v3 32-D continuous character-subspace translator (PyTorch / CUDA).

    Architecture contract (shared with `ContinuousToTextTranslator32DMLX` and downstream
    Left-Brain / Plan-B decoders):
      - `anchor_proj`: `Linear(d_sub, hidden_dim)` — noiseless point-wise center anchor.
      - `neighbor_conv`: `Conv1d(d_sub, hidden_dim, kernel_size=3, padding=1, bias=True)`
        whose center tap `weight[:, :, 1]` is strictly zero-masked by `center_zero_mask`
        on every forward call so center coordinates never pass through convolution.
      - `neighbor_gate`: `Linear(hidden_dim, hidden_dim)` zero-weight / `-2.0`-bias init,
        gating `F.gelu(h_nbr)` via sigmoid residual onto `h_center`.
      - `out_norm`: `LayerNorm(hidden_dim)` (MPS-safe).
      - `vocab_head`: `Linear(hidden_dim, vocab_size)` — pure character identity logits.
      - `valid_head`: `Sequential(Linear(hidden_dim, 64), GELU(), Linear(64, 2))` —
        decoupled Valid (1) vs PAD (0) termination classifier.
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

        # Neighbor-only Conv1d (center tap strictly masked in forward)
        self.neighbor_conv = nn.Conv1d(
            self.d_sub,
            self.hidden_dim,
            kernel_size=3,
            padding=1,
            bias=True,
        )

        center_mask = torch.ones(1, 1, 3, dtype=torch.float32)
        center_mask[0, 0, 1] = 0.0
        self.register_buffer("center_zero_mask", center_mask)
        self.register_buffer("sub_std", torch.ones(self.d_sub, dtype=torch.float32))

        # Gated neighbor residual (starts conservative at sigmoid(-2.0) ~= 0.119)
        self.neighbor_gate = nn.Linear(self.hidden_dim, self.hidden_dim)
        nn.init.zeros_(self.neighbor_gate.weight)
        nn.init.constant_(self.neighbor_gate.bias, -2.0)

        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.vocab_head = nn.Linear(self.hidden_dim, self.vocab_size)

        # Decoupled termination head (0 = PAD/invalid, 1 = valid token)
        self.valid_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "version": 3,
            "d_sub": self.d_sub,
            "hidden_dim": self.hidden_dim,
            "vocab_size": self.vocab_size,
            "neighbor_jitter_std": self.neighbor_jitter_std,
        }

    @torch.no_grad()
    def set_sub_std(self, sub_std: torch.Tensor) -> None:
        vec = sub_std.detach().float().reshape(-1)
        if vec.numel() != self.d_sub:
            raise ValueError(
                f"Expected sub_std with {self.d_sub} elements, got shape {tuple(sub_std.shape)}"
            )
        self.sub_std.copy_(vec.clamp(min=1e-6).to(device=self.sub_std.device, dtype=self.sub_std.dtype))

    def forward(
        self,
        x_phys: torch.Tensor,
        apply_neighbor_jitter: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_phys: `(B, L, d_sub)` raw physical `h_sub` coordinates.
            apply_neighbor_jitter: When True (defaults to `self.training`), adds Gaussian
                jitter `neighbor_jitter_std * sub_std` ONLY to the neighbor conv input `x_nbr`,
                leaving the center anchor `h_center = anchor_proj(x_phys)` 100% noiseless.

        Returns:
            `(vocab_logits [B, L, vocab_size], valid_logits [B, L, 2])`
        """
        if x_phys.ndim != 3 or x_phys.size(-1) != self.d_sub:
            raise ValueError(
                f"Expected x_phys of shape (B, L, {self.d_sub}), got {tuple(x_phys.shape)}"
            )

        if apply_neighbor_jitter is None:
            apply_neighbor_jitter = self.training

        if (
            not torch.is_autocast_enabled(x_phys.device.type)
            and x_phys.dtype != self.anchor_proj.weight.dtype
        ):
            x_phys = x_phys.to(dtype=self.anchor_proj.weight.dtype)

        # 1. Clean noiseless center anchor (Graveyard #1 guard)
        h_center = self.anchor_proj(x_phys)

        # 2. Neighbor-only context branch with strict center-tap zero mask
        if apply_neighbor_jitter and self.neighbor_jitter_std > 0.0:
            std = self.sub_std.to(dtype=x_phys.dtype, device=x_phys.device).view(1, 1, -1)
            x_nbr = x_phys + (self.neighbor_jitter_std * std) * torch.randn_like(x_phys)
        else:
            x_nbr = x_phys

        w_masked = self.neighbor_conv.weight * self.center_zero_mask.to(
            dtype=self.neighbor_conv.weight.dtype,
            device=self.neighbor_conv.weight.device,
        )
        h_nbr = F.conv1d(
            x_nbr.transpose(1, 2),
            w_masked,
            self.neighbor_conv.bias,
            padding=1,
        ).transpose(1, 2)

        # 3. Gated residual fusion + MPS-safe LayerNorm
        gate = torch.sigmoid(self.neighbor_gate(h_center))
        h = _mps_safe_layernorm(self.out_norm, h_center + gate * F.gelu(h_nbr))

        vocab_logits = self.vocab_head(h)
        valid_logits = self.valid_head(h)
        return vocab_logits, valid_logits

    def compute_loss(
        self,
        x_phys: torch.Tensor,
        target_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        pad_noise_max: float = 0.25,
        valid_loss_weight: float = 1.0,
        apply_neighbor_jitter: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Graveyard #1/#2 + #075 Widened PAD Noise training loss:
          1. Valid positions (`valid_mask > 0`) stay 100% CLEAN (`x_phys`, zero center noise).
          2. PAD positions (`valid_mask <= 0`) receive per-item Gaussian noise
             `u * sub_std * N(0, I)` with `u ~ U(0.0, pad_noise_max)` (#075: guarantees
             100% Valid/PAD discrimination even at sigma=0.20).
          3. `vocab_ce` is computed strictly on `valid_mask > 0` positions (never mixing
             `<PAD>` into vocabulary CE).
          4. `valid_ce` is computed across all positions (valid=1, PAD=0) in FP32.
        """
        if x_phys.ndim != 3 or x_phys.size(-1) != self.d_sub:
            raise ValueError(
                f"Expected x_phys of shape (B, L, {self.d_sub}), got {tuple(x_phys.shape)}"
            )
        if target_ids.shape != x_phys.shape[:2] or valid_mask.shape != x_phys.shape[:2]:
            raise ValueError(
                f"Shape mismatch: x_phys={tuple(x_phys.shape)}, "
                f"target_ids={tuple(target_ids.shape)}, valid_mask={tuple(valid_mask.shape)}"
            )

        bsz = x_phys.size(0)
        device = x_phys.device
        valid_bool = valid_mask.to(device=device) > 0
        target_long = target_ids.to(device=device, dtype=torch.long)

        if pad_noise_max > 0.0:
            with _fp32_autocast_ctx(device.type):
                u_scale = torch.empty((bsz, 1, 1), dtype=torch.float32, device=device).uniform_(
                    0.0, float(pad_noise_max)
                )
                std = self.sub_std.to(device=device, dtype=torch.float32).view(1, 1, -1)
                pad_jitter = (
                    u_scale * std * torch.randn(x_phys.shape, dtype=torch.float32, device=device)
                ).to(dtype=x_phys.dtype)
        else:
            pad_jitter = torch.zeros_like(x_phys)

        # Valid positions remain strictly identical to clean `x_phys`
        x_in = torch.where(valid_bool.unsqueeze(-1), x_phys, pad_jitter)

        vocab_logits, valid_logits = self.forward(
            x_in,
            apply_neighbor_jitter=apply_neighbor_jitter,
        )

        with _fp32_autocast_ctx(device.type):
            vocab_f = vocab_logits.float()
            valid_f = valid_logits.float()
            valid_target_long = valid_bool.long()

            has_valid = bool(valid_bool.any().item())
            if has_valid:
                loss_vocab = F.cross_entropy(vocab_f[valid_bool], target_long[valid_bool])
            else:
                loss_vocab = vocab_f.sum() * 0.0

            loss_valid = F.cross_entropy(valid_f.reshape(-1, 2), valid_target_long.reshape(-1))
            loss = loss_vocab + float(valid_loss_weight) * loss_valid

            with torch.no_grad():
                if has_valid:
                    token_acc = (vocab_f.detach()[valid_bool].argmax(dim=-1) == target_long[valid_bool]).float().mean()
                else:
                    token_acc = torch.tensor(1.0, dtype=torch.float32, device=device)

                v_pred = valid_f.detach().argmax(dim=-1)
                valid_acc = (v_pred == valid_target_long).float().mean()
                pad_bool = ~valid_bool
                if bool(pad_bool.any().item()):
                    pad_acc = (v_pred[pad_bool] == 0).float().mean()
                else:
                    pad_acc = torch.tensor(1.0, dtype=torch.float32, device=device)

        metrics = {
            "loss_total": loss.detach().float(),
            "loss_vocab": loss_vocab.detach().float(),
            "loss_valid": loss_valid.detach().float(),
            "token_acc": token_acc.detach().float(),
            "valid_acc": valid_acc.detach().float(),
            "pad_acc": pad_acc.detach().float(),
        }
        return loss, metrics

    @torch.no_grad()
    def decode_greedy(
        self,
        x_phys: torch.Tensor,
        valid_threshold: float = 0.5,
        pad_token_id: int = 256,
        eos_token_id: Optional[int] = None,
        truncate_at_first_invalid: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Deterministic greedy physical-to-discrete decoding with decoupled tail killing.

        Args:
            x_phys: `(B, L, d_sub)` physical character-subspace sequence.
            valid_threshold: Probability threshold on `softmax(valid_logits)[..., 1]`.
            pad_token_id: Fill token ID for inactive/truncated slots (default `256`).
            eos_token_id: Optional `<EOS>` token ID; when provided and
                `truncate_at_first_invalid=True`, slots strictly after the first `<EOS>`
                (at index >= 1) are also marked invalid and filled with `pad_token_id`.
            truncate_at_first_invalid: When True, marks slots from the first
                `valid_prob < valid_threshold` (after position 0) onward as invalid and
                fills them with `pad_token_id`, killing any post-EOS tail (Graveyard #2).

        Returns:
            `(token_ids [B, L] long, active_mask [B, L] bool)`
        """
        vocab_logits, valid_logits = self.forward(x_phys, apply_neighbor_jitter=False)
        raw_ids = vocab_logits.argmax(dim=-1).to(dtype=torch.long)

        with _fp32_autocast_ctx(x_phys.device.type):
            valid_prob = F.softmax(valid_logits.float(), dim=-1)[..., 1]
        raw_valid = valid_prob >= float(valid_threshold)

        seq_len = int(x_phys.size(1))
        if seq_len == 0:
            return raw_ids, raw_valid

        if truncate_at_first_invalid:
            if seq_len > 1:
                invalid_after_0 = (~raw_valid).clone()
                invalid_after_0[:, 0] = False
                truncated_tail = torch.cumsum(invalid_after_0.to(dtype=torch.int64), dim=-1) > 0
                active_mask = raw_valid & (~truncated_tail)
            else:
                active_mask = raw_valid

            if eos_token_id is not None and seq_len > 1:
                is_eos_after_0 = (raw_ids == int(eos_token_id)) & active_mask
                is_eos_after_0[:, 0] = False
                seen_eos = torch.cumsum(is_eos_after_0.to(dtype=torch.int64), dim=-1)
                post_eos = torch.zeros_like(active_mask)
                post_eos[:, 1:] = seen_eos[:, :-1] > 0
                active_mask = active_mask & (~post_eos)
        else:
            active_mask = raw_valid

        pad_fill = torch.full_like(raw_ids, int(pad_token_id))
        token_ids = torch.where(active_mask, raw_ids, pad_fill)
        return token_ids, active_mask


ContinuousToTextTranslator32D = ContinuousToTextTranslator32DCUDA


def save_translator_v3_checkpoint(
    out_dir: str,
    model: ContinuousToTextTranslator32DCUDA,
    optimizer: Optional[torch.optim.Optimizer] = None,
    global_step: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    training_args: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Saves a canonical Phase 2 v3 Translator32D checkpoint bundle to `out_dir`:
      - `translator_32d.safetensors` (canonical FP32 weights compatible with MLX twin)
      - `translator_32d.pt` (PyTorch state dict + config + metadata)
      - `translator_32d_meta.json` (JSON config, global_step, metrics, training_args)
      - `optimizer.pt` (optional, saved separately so HF Hub mirroring can skip it)
    """
    assert_colab_drive_mounted(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    cpu_state_fp32 = {
        k: v.detach().cpu().float().contiguous() for k, v in model.state_dict().items()
    }

    st_path = os.path.join(out_dir, "translator_32d.safetensors")
    st_tmp = f"{st_path}.{os.getpid()}_{threading.get_ident()}.tmp"
    try:
        save_safetensors_file(cpu_state_fp32, st_tmp)
        os.replace(st_tmp, st_path)
    finally:
        if os.path.exists(st_tmp):
            try:
                os.remove(st_tmp)
            except OSError:
                pass

    meta_payload: Dict[str, Any] = {
        "version": 3,
        "model_class": "ContinuousToTextTranslator32DCUDA",
        "config": model.get_config(),
        "global_step": int(global_step),
        "metrics": _to_json_safe(metrics or {}),
        "training_args": _to_json_safe(training_args or {}),
    }

    pt_payload: Dict[str, Any] = {
        "model_state_dict": cpu_state_fp32,
        "config": model.get_config(),
        "global_step": int(global_step),
        "metrics": _to_json_safe(metrics or {}),
        "training_args": _to_json_safe(training_args or {}),
    }
    pt_path = os.path.join(out_dir, "translator_32d.pt")
    pt_tmp = f"{pt_path}.{os.getpid()}_{threading.get_ident()}.tmp"
    try:
        torch.save(pt_payload, pt_tmp)
        os.replace(pt_tmp, pt_path)
    finally:
        if os.path.exists(pt_tmp):
            try:
                os.remove(pt_tmp)
            except OSError:
                pass

    if optimizer is not None:
        opt_path = os.path.join(out_dir, "optimizer.pt")
        opt_tmp = f"{opt_path}.{os.getpid()}_{threading.get_ident()}.tmp"
        try:
            torch.save(optimizer.state_dict(), opt_tmp)
            os.replace(opt_tmp, opt_path)
        finally:
            if os.path.exists(opt_tmp):
                try:
                    os.remove(opt_tmp)
                except OSError:
                    pass

    meta_path = os.path.join(out_dir, "translator_32d_meta.json")
    _atomic_write_json(meta_path, meta_payload)
    return out_dir


def load_translator_v3_checkpoint(
    ckpt_path_or_dir: str,
    device: Optional[Union[torch.device, str]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[ContinuousToTextTranslator32DCUDA, Dict[str, Any]]:
    """
    Loads a Phase 2 v3 Translator32D checkpoint from either:
      - a checkpoint directory containing `translator_32d.safetensors` / `translator_32d.pt`
        and `translator_32d_meta.json`, or
      - a direct `.safetensors` or `.pt` file path.

    Returns:
        `(model, metadata_dict)`
    """
    if not ckpt_path_or_dir or not os.path.exists(ckpt_path_or_dir):
        raise FileNotFoundError(f"Translator v3 checkpoint not found: {ckpt_path_or_dir}")

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cpu")
    )

    if os.path.isdir(ckpt_path_or_dir):
        ckpt_dir = ckpt_path_or_dir
        st_cand = os.path.join(ckpt_dir, "translator_32d.safetensors")
        pt_cand = os.path.join(ckpt_dir, "translator_32d.pt")
        meta_cand = os.path.join(ckpt_dir, "translator_32d_meta.json")
        if os.path.isfile(st_cand) and os.path.getsize(st_cand) > 0:
            weight_path = st_cand
        elif os.path.isfile(pt_cand) and os.path.getsize(pt_cand) > 0:
            weight_path = pt_cand
        else:
            raise FileNotFoundError(
                f"No translator_32d.safetensors or translator_32d.pt found in {ckpt_dir}"
            )
    else:
        weight_path = ckpt_path_or_dir
        ckpt_dir = os.path.dirname(os.path.abspath(weight_path))
        meta_cand = os.path.join(ckpt_dir, "translator_32d_meta.json")

    meta: Dict[str, Any] = {}
    if os.path.isfile(meta_cand) and os.path.getsize(meta_cand) > 0:
        try:
            with open(meta_cand, "r", encoding="utf-8") as f:
                loaded_meta = json.load(f)
            if isinstance(loaded_meta, dict):
                meta = loaded_meta
        except (OSError, ValueError):
            meta = {}

    pt_payload: Dict[str, Any] = {}
    if weight_path.endswith(".safetensors"):
        state_dict = load_safetensors_file(weight_path)
    else:
        raw_obj = _torch_load_compat(weight_path, map_location="cpu")
        if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj:
            pt_payload = raw_obj
            state_dict = raw_obj["model_state_dict"]
        elif isinstance(raw_obj, dict):
            state_dict = raw_obj
        else:
            raise ValueError(f"Unsupported checkpoint payload type in {weight_path}: {type(raw_obj)}")

    cfg_meta = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    cfg_pt = pt_payload.get("config") if isinstance(pt_payload.get("config"), dict) else {}

    inferred_hidden = int(state_dict["anchor_proj.weight"].shape[0])
    inferred_d_sub = int(state_dict["anchor_proj.weight"].shape[1])
    inferred_vocab = int(state_dict["vocab_head.weight"].shape[0])

    d_sub = int(cfg_meta.get("d_sub", cfg_pt.get("d_sub", inferred_d_sub)))
    hidden_dim = int(cfg_meta.get("hidden_dim", cfg_pt.get("hidden_dim", inferred_hidden)))
    vocab_size = int(cfg_meta.get("vocab_size", cfg_pt.get("vocab_size", inferred_vocab)))
    neighbor_jitter_std = float(
        cfg_meta.get("neighbor_jitter_std", cfg_pt.get("neighbor_jitter_std", 0.05))
    )

    model = ContinuousToTextTranslator32DCUDA(
        d_sub=d_sub,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size,
        neighbor_jitter_std=neighbor_jitter_std,
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(target_device)

    if optimizer is not None:
        opt_path = os.path.join(ckpt_dir, "optimizer.pt")
        if os.path.isfile(opt_path) and os.path.getsize(opt_path) > 0:
            optimizer.load_state_dict(_torch_load_compat(opt_path, map_location=target_device))
        elif "optimizer_state_dict" in pt_payload and pt_payload["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(pt_payload["optimizer_state_dict"])

    out_meta: Dict[str, Any] = {
        "version": int(meta.get("version", 3)),
        "model_class": meta.get("model_class", "ContinuousToTextTranslator32DCUDA"),
        "config": model.get_config(),
        "global_step": int(meta.get("global_step", pt_payload.get("global_step", 0))),
        "metrics": dict(meta.get("metrics", pt_payload.get("metrics", {}))),
        "training_args": dict(meta.get("training_args", pt_payload.get("training_args", {}))),
        "ckpt_path": weight_path,
        "ckpt_dir": ckpt_dir,
    }
    return model, out_meta


__all__ = [
    "ContinuousToTextTranslator32DCUDA",
    "ContinuousToTextTranslator32D",
    "save_translator_v3_checkpoint",
    "load_translator_v3_checkpoint",
]
