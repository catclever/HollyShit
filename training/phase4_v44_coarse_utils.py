"""Phase 4 v4.4 Coarse-Conditioning Utilities & GTA Shard Infrastructure (#117).

Production building blocks for Route A Stage A1 (Phase 4 v4.4 Coarse-Conditioned Simplex Flow):
  1. `PrincipalSubspaceBasis`: Pure linear FP64 CPU SVD basis (`mu_sub`, `V_all`, `evr_cumsum`)
     with QR orthonormal completion (`N < D`) and exact sphere snap via `PureZGodWhitenerV5`.
  2. `apply_calibrated_coarse_degradation`: Structured `#116` degradation geometry (angular pull
     toward turn prompt-mean + doubly-orthogonal tangential noise strictly within `cos_range`).
  3. `warm_start_from_p4_safetensors`: Strict `#098` `.safetensors` warm-start loader.
  4. `GTAShardWriter` & `GTAShardDataset`: Resumable atomic FP16 shard writer/manifest and
     RAM-backed sampler with exact `#098` `head_keep=112 + tail_keep=80` active-context packing.
"""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5, _fp32_guard
from training.infra.bicameral_runtime_utils import encode_raw_char_ids, pack_id_sequences

__all__ = [
    "DEFAULT_NESTED_K_PROBS", "PrincipalSubspaceBasis", "apply_calibrated_coarse_degradation",
    "warm_start_from_p4_safetensors", "GTAShardWriter", "GTAShardDataset",
]

DEFAULT_NESTED_K_PROBS: Dict[int, float] = {64: 0.20, 128: 0.45, 256: 0.15, 1024: 0.20}
_SHARD_TEXT_FIELDS: Tuple[str, ...] = ("prompt_texts", "spoken_prefixes", "target_beat_texts")
_SHARD_TENSOR_SPECS: Tuple[Tuple[str, torch.dtype], ...] = (
    ("gt_z_wht", torch.float16), ("v6_pred_z_wht", torch.float16), ("z_macro_wht", torch.float16),
    ("beat_idx", torch.int16), ("ptr_pi", torch.float16), ("cos128", torch.float16),
)


def _atomic_write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _atomic_torch_save(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _safe_rand(
    shape: Sequence[int], device: torch.device, generator: Optional[torch.Generator], normal: bool = False
) -> torch.Tensor:
    """Device-safe RNG draw avoiding CPU/MPS/CUDA generator mismatch errors."""
    fn = torch.randn if normal else torch.rand
    if generator is None:
        return fn(tuple(shape), device=device, dtype=torch.float32)
    gen_dev = getattr(generator, "device", torch.device("cpu"))
    if device.type == "mps" or gen_dev != device:
        return fn(tuple(shape), device=gen_dev, dtype=torch.float32, generator=generator).to(device)
    return fn(tuple(shape), device=device, dtype=torch.float32, generator=generator)


class PrincipalSubspaceBasis(nn.Module):
    """Pure linear FP64 CPU SVD principal subspace basis (zero nonlinear ridge tail)."""

    def __init__(self, d_z: int = 1024) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.register_buffer("mu_sub", torch.zeros(self.d_z, dtype=torch.float32))
        self.register_buffer("V_all", torch.eye(self.d_z, dtype=torch.float32))
        self.register_buffer("evr_cumsum", torch.ones(self.d_z, dtype=torch.float32))
        self.fitted: bool = False

    @torch.no_grad()
    def fit(self, z_wht_train: torch.Tensor) -> Dict[int, float]:
        """Fit full orthonormal PCA basis in FP64 on CPU with QR completion if `N < D`."""
        if z_wht_train.ndim != 2 or z_wht_train.size(1) != self.d_z or z_wht_train.size(0) == 0:
            raise ValueError(f"Expected z_wht_train (N>0, {self.d_z}), got {tuple(z_wht_train.shape)}")
        target_dev = self.mu_sub.device
        z64 = z_wht_train.detach().to(device="cpu", dtype=torch.float64)
        mu64 = z64.mean(dim=0)
        _, svals, vh = torch.linalg.svd(z64 - mu64.unsqueeze(0), full_matrices=False)
        v_raw = vh.t()
        r = int(v_raw.shape[1])
        if r < self.d_z:
            q_pad, _ = torch.linalg.qr(torch.cat([v_raw, torch.eye(self.d_z, dtype=torch.float64)], dim=1), mode="reduced")
            v_all64 = q_pad[:, : self.d_z].clone()
            v_all64[:, :r] = v_raw
        else:
            v_all64 = v_raw[:, : self.d_z]

        eigvals = torch.zeros(self.d_z, dtype=torch.float64)
        eigvals[: svals.numel()] = svals.pow(2)
        evr_cum64 = (torch.cumsum(eigvals, dim=0) / eigvals.sum().clamp(min=1e-12)).clamp(0.0, 1.0)
        self.mu_sub.copy_(mu64.to(device=target_dev, dtype=torch.float32))
        self.V_all.copy_(v_all64.contiguous().to(device=target_dev, dtype=torch.float32))
        self.evr_cumsum.copy_(evr_cum64.to(device=target_dev, dtype=torch.float32))
        self.fitted = True
        evr_ks = [k for k in (16, 32, 64, 96, 128, 192, 256, 512, 1024) if k <= self.d_z]
        if self.d_z not in evr_ks:
            evr_ks.append(self.d_z)
        return {k: round(float(evr_cum64[k - 1].item()), 6) for k in evr_ks}

    def project(self, z_wht: torch.Tensor, k: int) -> torch.Tensor:
        k_int, dev = int(k), z_wht.device
        if not (1 <= k_int <= self.d_z):
            raise ValueError(f"Invalid rank k={k_int} for d_z={self.d_z}")
        with _fp32_guard(dev):
            return torch.matmul(z_wht.float() - self.mu_sub.to(dev, torch.float32), self.V_all[:, :k_int].to(dev, torch.float32))

    def lift(self, c_k: torch.Tensor, k: int) -> torch.Tensor:
        k_int, dev = int(k), c_k.device
        if not (1 <= k_int <= self.d_z) or c_k.size(-1) != k_int:
            raise ValueError(f"Invalid rank k={k_int} for d_z={self.d_z}, c_k last dim={c_k.size(-1)}")
        with _fp32_guard(dev):
            v_k = self.V_all[:, :k_int].to(dev, torch.float32)
            return self.mu_sub.to(dev, torch.float32) + torch.matmul(c_k.float(), v_k.transpose(0, 1))

    def truncate_and_lift(
        self, z_wht: torch.Tensor, k: int, whitener: PureZGodWhitenerV5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with _fp32_guard(z_wht.device):
            z_raw_k, z_wht_k = whitener.to_left_brain_pair(self.lift(self.project(z_wht, k), k))
            return z_raw_k, z_wht_k, F.normalize(z_wht_k, p=2, dim=-1, eps=1e-6)

    def to_safetensors_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "pca.mu_sub": self.mu_sub.detach().cpu().float().clone().contiguous(),
            "pca.V_all": self.V_all.detach().cpu().float().clone().contiguous(),
            "pca.evr_cumsum": self.evr_cumsum.detach().cpu().float().clone().contiguous(),
        }

    @classmethod
    def from_safetensors_dict(
        cls, tensors: Dict[str, torch.Tensor], device: Optional[torch.device] = None
    ) -> "PrincipalSubspaceBasis":
        mu = tensors["pca.mu_sub"].detach().cpu().float()
        obj = cls(d_z=int(mu.shape[0]))
        obj.mu_sub.copy_(mu); obj.V_all.copy_(tensors["pca.V_all"].detach().cpu().float())
        obj.evr_cumsum.copy_(tensors["pca.evr_cumsum"].detach().cpu().float()); obj.fitted = True
        return obj.to(device) if device is not None else obj

    def save(self, path: str) -> None:
        _atomic_torch_save(path, {
            "d_z": int(self.d_z), "mu_sub": self.mu_sub.detach().cpu().float().clone(),
            "V_all": self.V_all.detach().cpu().float().clone(), "evr_cumsum": self.evr_cumsum.detach().cpu().float().clone(),
            "fitted": bool(self.fitted),
        })

    @classmethod
    def load(cls, path: str, device: Optional[torch.device] = None) -> "PrincipalSubspaceBasis":
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if "pca.mu_sub" in raw:
            return cls.from_safetensors_dict(raw, device=device)
        mu = raw["mu_sub"].detach().cpu().float()
        obj = cls(d_z=int(raw.get("d_z", mu.shape[0])))
        obj.mu_sub.copy_(mu); obj.V_all.copy_(raw["V_all"].detach().cpu().float())
        obj.evr_cumsum.copy_(raw["evr_cumsum"].detach().cpu().float()); obj.fitted = bool(raw.get("fitted", True))
        return obj.to(device) if device is not None else obj


@torch.no_grad()
def apply_calibrated_coarse_degradation(
    z_wht_gt: torch.Tensor, z_prompt_mean_wht: Optional[torch.Tensor],
    basis: PrincipalSubspaceBasis, whitener: PureZGodWhitenerV5, k: int,
    pm_pull_range: Tuple[float, float] = (0.05, 0.35), cos_range: Tuple[float, float] = (0.45, 0.88),
    norm_scale_range: Tuple[float, float] = (0.98, 1.12), generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply `#116` structured degradation in `R^k` (prompt-mean pull + orthogonal tangential noise)."""
    k_int, dev = int(k), z_wht_gt.device
    with _fp32_guard(dev):
        z_gt = z_wht_gt.float()
        bsz = int(z_gt.shape[0])
        z_pm = z_gt.mean(0, keepdim=True).expand_as(z_gt) if z_prompt_mean_wht is None else z_prompt_mean_wht.to(dev, torch.float32)
        c_gt, c_pm = basis.project(z_gt, k_int), basis.project(z_pm, k_int)
        r_gt = c_gt.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        u_gt, u_pm = F.normalize(c_gt, p=2, dim=-1, eps=1e-6), F.normalize(c_pm, p=2, dim=-1, eps=1e-6)

        pm_lo, pm_hi = float(pm_pull_range[0]), float(pm_pull_range[1])
        c_lo, c_hi = max(-0.9999, float(cos_range[0])), min(0.9999, float(cos_range[1]))
        ns_lo, ns_hi = float(norm_scale_range[0]), float(norm_scale_range[1])
        w_pm = pm_lo + (pm_hi - pm_lo) * _safe_rand((bsz, 1), dev, generator)
        c_tgt = c_lo + (c_hi - c_lo) * _safe_rand((bsz, 1), dev, generator)
        norm_scale = ns_lo + (ns_hi - ns_lo) * _safe_rand((bsz, 1), dev, generator)

        if k_int == 1:
            u_deg = u_gt
        else:
            u_pulled = F.normalize((1.0 - w_pm) * u_gt + w_pm * u_pm, p=2, dim=-1, eps=1e-6)
            p_perp = u_pm - (u_pm * u_gt).sum(dim=-1, keepdim=True) * u_gt
            p_norm = p_perp.norm(p=2, dim=-1, keepdim=True)
            has_pm = (p_norm > 1e-5) & (w_pm > 0.0)
            hat_p = torch.where(has_pm, p_perp / p_norm.clamp(min=1e-6), torch.zeros_like(u_gt))
            s_pull = (u_pulled - (u_pulled * u_gt).sum(dim=-1, keepdim=True) * u_gt).norm(p=2, dim=-1, keepdim=True)
            s_max = torch.sqrt((1.0 - c_tgt * c_tgt).clamp(min=0.0))

            # Sample tangential noise orthogonal to BOTH u_gt and hat_p (2-pass MGS preserves prompt pull)
            eps = _safe_rand(c_gt.shape, dev, generator, normal=True)
            for _ in range(2):
                eps = eps - (eps * u_gt).sum(dim=-1, keepdim=True) * u_gt
                eps = eps - (eps * hat_p).sum(dim=-1, keepdim=True) * hat_p
            fb = torch.roll(u_gt, shifts=1, dims=-1)
            fb = fb - (fb * u_gt).sum(dim=-1, keepdim=True) * u_gt - (fb * hat_p).sum(dim=-1, keepdim=True) * hat_p
            eps_hat = F.normalize(torch.where(eps.norm(p=2, dim=-1, keepdim=True) < 1e-5, fb, eps), p=2, dim=-1, eps=1e-6)

            if k_int == 2:
                s_pm, s_noise = torch.where(has_pm, s_max, torch.zeros_like(s_max)), torch.where(has_pm, torch.zeros_like(s_max), s_max)
            else:
                s_pm = torch.where(has_pm, torch.minimum(s_pull, s_max), torch.zeros_like(s_max))
                s_noise = torch.sqrt((s_max * s_max - s_pm * s_pm).clamp(min=0.0))
            u_deg = F.normalize(c_tgt * u_gt + s_pm * hat_p + s_noise * eps_hat, p=2, dim=-1, eps=1e-6)

        actual_cos_k = (u_deg * u_gt).sum(dim=-1).clamp(-1.0, 1.0)
        z_raw_deg, z_wht_deg = whitener.to_left_brain_pair(basis.lift(r_gt * norm_scale * u_deg, k_int))
        return z_raw_deg, z_wht_deg, actual_cos_k


def warm_start_from_p4_safetensors(
    model: nn.Module, length_predictor: Optional[nn.Module], safetensors_path: str, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Load `#098` `model.*`, `len_pred.*`, `stats.g_mean/g_std` with `strict=True` (trainable)."""
    from safetensors.torch import load_file as load_safetensors_file

    if not os.path.isfile(safetensors_path):
        raise FileNotFoundError(f"Phase 4 safetensors checkpoint not found: {safetensors_path}")
    tensors = load_safetensors_file(safetensors_path)
    if "stats.g_mean" not in tensors or "stats.g_std" not in tensors:
        raise KeyError(f"Missing stats.g_mean / stats.g_std in {safetensors_path}")
    model.load_state_dict({k[6:]: v.float() for k, v in tensors.items() if k.startswith("model.")}, strict=True)
    model.to(device)
    if length_predictor is not None:
        length_predictor.load_state_dict({k[9:]: v.float() for k, v in tensors.items() if k.startswith("len_pred.")}, strict=True)
        length_predictor.to(device)
    return {
        "g_mean": tensors["stats.g_mean"].detach().cpu().float().clone(),
        "g_std": tensors["stats.g_std"].detach().cpu().float().clamp(min=1e-5).clone(),
    }


class GTAShardWriter:
    """Resumable atomic FP16 shard writer + `gta_manifest.json` tracker for Phase 4 v4.4 GTA."""

    def __init__(self, out_dir: str, shard_size: int = 25000, meta: Optional[Dict[str, Any]] = None) -> None:
        self.out_dir, self.shard_size = str(out_dir), max(1, int(shard_size))
        os.makedirs(self.out_dir, exist_ok=True)
        self.manifest_path = os.path.join(self.out_dir, "gta_manifest.json")
        self.shards: List[Dict[str, Any]] = []
        self.next_shard_idx = self.next_turn_idx = 0
        self.total_beats_kept = self.total_beats_seen = self.total_beats_filtered = 0
        self.completed, self.meta = False, dict(meta or {})
        self._reset_buffers()
        if os.path.isfile(self.manifest_path):
            self._load_manifest(meta)

    def _reset_buffers(self) -> None:
        self._texts: Dict[str, List[str]] = {k: [] for k in _SHARD_TEXT_FIELDS}
        self._tensors: Dict[str, List[torch.Tensor]] = {k: [] for k, _ in _SHARD_TENSOR_SPECS}
        self._buf_count = self._pending_seen = self._pending_filtered = 0
        self._pending_turn_idx: Optional[int] = None

    def _load_manifest(self, meta_update: Optional[Dict[str, Any]]) -> None:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        self.shards = list(m.get("shards", []))
        for s in self.shards:
            sp = os.path.join(self.out_dir, str(s["filename"]))
            if not os.path.isfile(sp):
                raise FileNotFoundError(f"Manifest references missing shard: {sp}")
        self.next_shard_idx = int(m.get("next_shard_idx", len(self.shards)))
        self.next_turn_idx = int(m.get("next_turn_idx", 0))
        self.total_beats_kept = int(m.get("total_beats_kept", sum(int(s["num_beats"]) for s in self.shards)))
        self.total_beats_seen = int(m.get("total_beats_seen", self.total_beats_kept))
        self.total_beats_filtered = int(m.get("total_beats_filtered", 0))
        self.completed = bool(m.get("completed", False))
        self.meta = {**dict(m.get("meta", {})), **dict(meta_update or {})}

    def _write_manifest(self) -> None:
        _atomic_write_json(self.manifest_path, {
            "shards": self.shards, "next_shard_idx": int(self.next_shard_idx), "next_turn_idx": int(self.next_turn_idx),
            "total_beats_kept": int(self.total_beats_kept), "total_beats_seen": int(self.total_beats_seen),
            "total_beats_filtered": int(self.total_beats_filtered), "shard_size": int(self.shard_size),
            "completed": bool(self.completed), "meta": self.meta,
        })

    def add_batch(
        self, prompt_texts: Sequence[str], spoken_prefixes: Sequence[str], target_beat_texts: Sequence[str],
        gt_z_wht: torch.Tensor, v6_pred_z_wht: torch.Tensor, z_macro_wht: torch.Tensor,
        beat_idx: torch.Tensor, ptr_pi: torch.Tensor, cos128: torch.Tensor,
        end_turn_idx: Optional[int] = None, n_seen: Optional[int] = None, n_filtered: Optional[int] = None,
    ) -> Optional[str]:
        m = len(target_beat_texts)
        self._pending_seen += m if n_seen is None else int(n_seen)
        self._pending_filtered += 0 if n_filtered is None else int(n_filtered)
        if end_turn_idx is not None:
            self._pending_turn_idx = int(end_turn_idx)
        if m > 0:
            for k, seq in zip(_SHARD_TEXT_FIELDS, (prompt_texts, spoken_prefixes, target_beat_texts)):
                self._texts[k].extend(str(x) for x in seq)
            for (k, dt), t in zip(_SHARD_TENSOR_SPECS, (gt_z_wht, v6_pred_z_wht, z_macro_wht, beat_idx, ptr_pi, cos128)):
                self._tensors[k].append(t.detach().to(device="cpu", dtype=dt))
            self._buf_count += m
        return self.flush(end_turn_idx=self._pending_turn_idx) if self._buf_count >= self.shard_size else None

    def flush(self, end_turn_idx: Optional[int] = None, completed: Optional[bool] = None) -> Optional[str]:
        written_name: Optional[str] = None
        if self._buf_count > 0:
            payload: Dict[str, Any] = {k: list(self._texts[k]) for k in _SHARD_TEXT_FIELDS}
            for k, _ in _SHARD_TENSOR_SPECS:
                payload[k] = torch.cat(self._tensors[k], dim=0).contiguous()
            written_name = f"gta_shard_{self.next_shard_idx:04d}.pt"
            _atomic_torch_save(os.path.join(self.out_dir, written_name), payload)
            self.shards.append({
                "filename": written_name, "num_beats": int(self._buf_count),
                "cos128_mean": round(float(payload["cos128"].float().mean().item()), 4),
                "ptr_pi_mean": round(float(payload["ptr_pi"].float().mean().item()), 4),
            })
            self.next_shard_idx += 1
            self.total_beats_kept += int(self._buf_count)
        self.total_beats_seen += int(self._pending_seen)
        self.total_beats_filtered += int(self._pending_filtered)
        eff_turn = self._pending_turn_idx if end_turn_idx is None else int(end_turn_idx)
        if eff_turn is not None:
            self.next_turn_idx = max(self.next_turn_idx, eff_turn)
        if completed is not None:
            self.completed = bool(completed)
        self._reset_buffers()
        self._write_manifest()
        return written_name

    def finalize(self, end_turn_idx: Optional[int] = None) -> Dict[str, Any]:
        self.flush(end_turn_idx=end_turn_idx, completed=True)
        return {
            "num_shards": len(self.shards), "next_turn_idx": int(self.next_turn_idx),
            "total_beats_kept": int(self.total_beats_kept), "total_beats_seen": int(self.total_beats_seen),
            "total_beats_filtered": int(self.total_beats_filtered), "completed": bool(self.completed),
        }


class GTAShardDataset:
    """Lightweight FP16 RAM-backed GTA shard dataset with nested-`k` projection & `#098` ctx packing."""

    def __init__(self, cache_dir: str) -> None:
        if os.path.isfile(cache_dir):
            self.manifest_path, self.cache_dir = cache_dir, os.path.dirname(cache_dir) or "."
        else:
            self.cache_dir, self.manifest_path = str(cache_dir), os.path.join(str(cache_dir), "gta_manifest.json")
        if not os.path.isfile(self.manifest_path):
            raise FileNotFoundError(f"GTA manifest not found: {self.manifest_path}")
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        texts: Dict[str, List[str]] = {k: [] for k in _SHARD_TEXT_FIELDS}
        tensors: Dict[str, List[torch.Tensor]] = {k: [] for k, _ in _SHARD_TENSOR_SPECS}
        for s_info in self.manifest.get("shards", []):
            sh = torch.load(os.path.join(self.cache_dir, str(s_info["filename"])), map_location="cpu", weights_only=False)
            for k in _SHARD_TEXT_FIELDS:
                texts[k].extend(sh[k])
            for k, dt in _SHARD_TENSOR_SPECS:
                tensors[k].append(sh[k].to(dt))
        if not tensors["gt_z_wht"]:
            raise ValueError(f"GTAShardDataset loaded zero beats from {self.manifest_path}")
        self.prompt_texts, self.spoken_prefixes, self.target_beat_texts = (
            texts["prompt_texts"], texts["spoken_prefixes"], texts["target_beat_texts"]
        )
        for k, _ in _SHARD_TENSOR_SPECS:
            setattr(self, k, torch.cat(tensors[k], dim=0))

    def __len__(self) -> int:
        return int(self.gt_z_wht.shape[0])

    @staticmethod
    def _resolve_k_dist(k_probs: Optional[Dict[int, float]], d_z: int) -> Tuple[List[int], List[float]]:
        raw = DEFAULT_NESTED_K_PROBS if k_probs is None else k_probs
        pairs = [(int(k), float(p)) for k, p in raw.items() if 1 <= int(k) <= d_z and float(p) > 0.0] or [(d_z, 1.0)]
        tot = sum(p for _, p in pairs)
        return [k for k, _ in pairs], [p / tot for _, p in pairs]

    @torch.no_grad()
    def sample_batch(
        self, batch_size: int, tokenizer: Any, whitener: PureZGodWhitenerV5, basis: PrincipalSubspaceBasis,
        rng: Optional[random.Random] = None, k_probs: Optional[Dict[int, float]] = None,
        max_chunk_tokens: int = 12, max_ctx_len: int = 96, max_active_len: int = 192,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, Any]:
        """Sample a GTA batch with CPU IDs (`#098` 112+80 active ctx) and nested-`k` coarse vectors."""
        gen = rng if rng is not None else random.Random(42)
        bsz, pad_id = int(batch_size), int(tokenizer.pad_token_id)
        target_dev = torch.device("cpu") if device is None else torch.device(device)
        idxs = [gen.randrange(len(self)) for _ in range(bsz)]
        idx_t = torch.tensor(idxs, dtype=torch.long)

        tgt_seqs, prefix_seqs = [], []
        active_ids = torch.full((bsz, int(max_active_len)), pad_id, dtype=torch.long)
        head_keep = min(112, (int(max_active_len) * 7) // 12)
        tail_keep = int(max_active_len) - head_keep
        for b, row_i in enumerate(idxs):
            p_txt = self.prompt_texts[row_i]
            tgt_seqs.append(encode_raw_char_ids(self.target_beat_texts[row_i], tokenizer, max_len=max_chunk_tokens, from_tail=False))
            prefix_seqs.append(encode_raw_char_ids(p_txt + self.spoken_prefixes[row_i], tokenizer, max_len=max_ctx_len, from_tail=True))
            raw_act = tokenizer.encode(p_txt or "", add_special_tokens=False)
            if raw_act:
                kept = raw_act if len(raw_act) <= max_active_len else (raw_act[:head_keep] + (raw_act[-tail_keep:] if tail_keep > 0 else []))
                active_ids[b, : len(kept)] = torch.tensor(kept, dtype=torch.long)

        tgt_ids, tgt_len = pack_id_sequences(tgt_seqs, max_len=max_chunk_tokens, pad_id=pad_id)
        prefix_ids, _ = pack_id_sequences(prefix_seqs, max_len=max_ctx_len, pad_id=pad_id)
        ks_list, probs_list = self._resolve_k_dist(k_probs, basis.d_z)
        chosen_ks = gen.choices(ks_list, weights=probs_list, k=bsz)
        chosen_k_t = torch.tensor(chosen_ks, dtype=torch.long)

        pred_wht = self.v6_pred_z_wht[idx_t].to(device=target_dev, dtype=torch.float32)
        z_raw_aug, z_wht_aug = torch.empty_like(pred_wht), torch.empty_like(pred_wht)
        with _fp32_guard(target_dev):
            for k_val in sorted(set(chosen_ks)):
                m_dev = (chosen_k_t == k_val).to(target_dev)
                zr, zw = whitener.to_left_brain_pair(pred_wht[m_dev]) if k_val >= basis.d_z else basis.truncate_and_lift(pred_wht[m_dev], k_val, whitener)[:2]
                z_raw_aug[m_dev], z_wht_aug[m_dev] = zr, zw

        return {
            "tgt_ids": tgt_ids, "tgt_len": tgt_len, "prefix_ids": prefix_ids, "active_ids": active_ids,
            "beat_idx": self.beat_idx[idx_t].to(torch.long).clamp(0, 15),
            "z_chunk_aug_wht": z_wht_aug, "z_chunk_raw_aug": z_raw_aug,
            "z_macro_wht": self.z_macro_wht[idx_t].to(device=target_dev, dtype=torch.float32),
            "gt_z_wht": self.gt_z_wht[idx_t].to(device=target_dev, dtype=torch.float32),
            "ptr_pi": self.ptr_pi[idx_t].to(device=target_dev, dtype=torch.float32),
            "cos128": self.cos128[idx_t].to(device=target_dev, dtype=torch.float32),
            "chosen_k": chosen_k_t.to(target_dev),
        }
