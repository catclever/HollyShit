import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase0_god_encoder_cuda import (
    AsymmetricNextClauseHeadCUDA,
    MultiViewReconstructionHeadsCUDA,
    project_to_sphere,
)


def _mps_safe_layernorm(ln: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """
    Workaround for PyTorch 2.10 Apple MPS `native_layer_norm_backward` uninitialized grad bug:
    when `x.requires_grad == False` during a grad-enabled pass, MPS leaves `LayerNorm` param grads
    corrupted unless `x` is a grad-enabled tensor. Also aligns dtype when autocast is disabled.
    """
    if (
        ln.weight is not None
        and not torch.is_autocast_enabled(x.device.type)
        and x.dtype != ln.weight.dtype
    ):
        x = x.to(dtype=ln.weight.dtype)
    if (
        x.device.type == "mps"
        and torch.is_grad_enabled()
        and not x.requires_grad
        and ln.weight is not None
        and ln.weight.requires_grad
    ):
        x = x.detach().requires_grad_(True)
    return ln(x)


def _safe_l2_normalize(
    vec: torch.Tensor,
    active_mask: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """L2-normalizes `vec` along the last dim while keeping inactive or zero-norm vectors exactly 0.0."""
    norms = vec.norm(p=2, dim=-1, keepdim=True)
    is_valid = (active_mask.unsqueeze(-1) > 0.5) & (norms > eps)
    return torch.where(is_valid, vec / norms.clamp(min=eps), torch.zeros_like(vec))


@dataclass
class MuveraBucketTargets:
    """
    Hierarchical two-level MUVERA Fixed-Hyperplane SimHash bucket targets:
      - Level 1 (coarse): alpha_l1 (B, B1), c_l1 (B, B1, D_s), pos_l1 (B, B1)
      - Level 2 (leaf):   beta_l2 (B, B1, M2), u_l2 (B, B1, M2, D_s), pos_l2 (B, B1, M2)
    """

    alpha_l1: torch.Tensor
    c_l1: torch.Tensor
    pos_l1: torch.Tensor
    beta_l2: torch.Tensor
    u_l2: torch.Tensor
    pos_l2: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.alpha_l1.shape[0])

    def to(
        self,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
        non_blocking: bool = False,
    ) -> "MuveraBucketTargets":
        kwargs: Dict[str, Any] = {"non_blocking": non_blocking}
        if device is not None:
            kwargs["device"] = device
        if dtype is not None:
            kwargs["dtype"] = dtype
        return MuveraBucketTargets(
            alpha_l1=self.alpha_l1.to(**kwargs),
            c_l1=self.c_l1.to(**kwargs),
            pos_l1=self.pos_l1.to(**kwargs),
            beta_l2=self.beta_l2.to(**kwargs),
            u_l2=self.u_l2.to(**kwargs),
            pos_l2=self.pos_l2.to(**kwargs),
        )

    def detach(self) -> "MuveraBucketTargets":
        return MuveraBucketTargets(
            alpha_l1=self.alpha_l1.detach(),
            c_l1=self.c_l1.detach(),
            pos_l1=self.pos_l1.detach(),
            beta_l2=self.beta_l2.detach(),
            u_l2=self.u_l2.detach(),
            pos_l2=self.pos_l2.detach(),
        )

    def clone(self) -> "MuveraBucketTargets":
        return MuveraBucketTargets(
            alpha_l1=self.alpha_l1.clone(),
            c_l1=self.c_l1.clone(),
            pos_l1=self.pos_l1.clone(),
            beta_l2=self.beta_l2.clone(),
            u_l2=self.u_l2.clone(),
            pos_l2=self.pos_l2.clone(),
        )

    def index_select(self, indices: Union[torch.Tensor, Sequence[int], slice]) -> "MuveraBucketTargets":
        def _sel(t: torch.Tensor) -> torch.Tensor:
            if isinstance(indices, torch.Tensor):
                idx = indices.to(device=t.device)
                if idx.dtype == torch.long:
                    return torch.index_select(t, 0, idx)
                return t[idx]
            return t[indices]

        return MuveraBucketTargets(
            alpha_l1=_sel(self.alpha_l1),
            c_l1=_sel(self.c_l1),
            pos_l1=_sel(self.pos_l1),
            beta_l2=_sel(self.beta_l2),
            u_l2=_sel(self.u_l2),
            pos_l2=_sel(self.pos_l2),
        )


def _deterministic_orthonormal_rows(
    num_rows: int,
    num_cols: int,
    seed: int,
) -> torch.Tensor:
    """
    Constructs a deterministic CPU float64 row-orthonormal matrix of shape `(num_rows, num_cols)`
    such that `Q @ Q.T == I_{num_rows}` when `num_rows <= num_cols`.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    if num_rows <= num_cols:
        raw = torch.randn((num_cols, num_rows), dtype=torch.float64, generator=gen)
        q, r = torch.linalg.qr(raw, mode="reduced")
        diag_sign = torch.sign(torch.diagonal(r))
        diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
        q = q * diag_sign.unsqueeze(0)
        return q.T.contiguous().to(torch.float32)

    raw = torch.randn((num_rows, num_cols), dtype=torch.float64, generator=gen)
    q, r = torch.linalg.qr(raw, mode="reduced")
    diag_sign = torch.sign(torch.diagonal(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(0)
    return q.contiguous().to(torch.float32)


class FixedMuveraSimHashPartitionerCUDA(nn.Module):
    """
    Deterministic Fixed-Hyperplane SimHash Partitioner (MUVERA) for hierarchical 2-level
    multi-vector aggregation (`2^num_l1_bits = 16` coarse buckets, `2^num_l2_bits = 2` leaves each).
    Uses `F.one_hot` + `torch.einsum` (MPS-safe; avoids `scatter_add_`) and supports packing
    into a 2D `(B, 2112)` float matrix so `.npz` shards satisfy `validate_npz_archive`.
    """

    def __init__(
        self,
        seq_dim: int = 1024,
        num_l1_bits: int = 4,
        num_l2_bits: int = 1,
        sketch_dim: int = 64,
        seed: int = 42,
    ):
        super().__init__()
        self.seq_dim = int(seq_dim)
        self.num_l1_bits = int(num_l1_bits)
        self.num_l2_bits = int(num_l2_bits)
        self.sketch_dim = int(sketch_dim)
        self.seed = int(seed)

        self.num_l1_buckets = 1 << self.num_l1_bits
        self.num_l2_subbuckets = 1 << self.num_l2_bits
        self.num_leaves = self.num_l1_buckets * self.num_l2_subbuckets
        self.total_bits = self.num_l1_bits + self.num_l2_bits

        hyperplanes = _deterministic_orthonormal_rows(
            self.total_bits, self.seq_dim, seed=self.seed
        )
        proj_ortho = _deterministic_orthonormal_rows(
            self.sketch_dim, self.seq_dim, seed=self.seed + 1009
        )
        sketch_scale = math.sqrt(float(self.seq_dim) / float(max(self.sketch_dim, 1)))
        sketch_proj = (proj_ortho * sketch_scale).contiguous()

        self.register_buffer("hyperplanes", hyperplanes)
        self.register_buffer("sketch_proj", sketch_proj)
        self.register_buffer(
            "powers_l1",
            (1 << torch.arange(self.num_l1_bits, dtype=torch.long)),
            persistent=False,
        )
        self.register_buffer(
            "powers_l2",
            (1 << torch.arange(self.num_l2_bits, dtype=torch.long)),
            persistent=False,
        )

    @property
    def packed_2d_dim(self) -> int:
        return self.num_leaves * (2 + self.sketch_dim)

    @torch.no_grad()
    def _compute_leaf_stats(
        self,
        seq_embs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if seq_embs.ndim != 3:
            raise ValueError(f"Expected 3D seq_embs (B, L, D), got shape {tuple(seq_embs.shape)}")
        bsz, seq_len, dim = seq_embs.shape
        if dim != self.seq_dim:
            raise ValueError(f"Expected seq_dim={self.seq_dim}, got {dim}")

        device = seq_embs.device
        with torch.autocast(device_type=device.type, enabled=False):
            seq_f = seq_embs.float()
            if attention_mask is None:
                mask = torch.ones((bsz, seq_len), device=device, dtype=torch.float32)
            else:
                mask = (attention_mask.to(device=device) > 0).to(torch.float32)

            if seq_len == 0:
                zeros_l = torch.zeros((bsz, self.num_leaves), device=device, dtype=torch.float32)
                zeros_v = torch.zeros(
                    (bsz, self.num_leaves * self.sketch_dim), device=device, dtype=torch.float32
                )
                return zeros_l, zeros_l.clone(), zeros_v

            # Filter exact all-zero token embeddings cleanly so zero rows never inject ghost counts
            token_nonzero = (seq_f.abs().amax(dim=-1) > 0.0).to(torch.float32)
            eff_mask = mask * token_nonzero

            cumsum = torch.cumsum(mask, dim=-1)
            valid_len = mask.sum(dim=-1, keepdim=True)
            token_pos = ((cumsum - 0.5) / valid_len.clamp(min=1.0)) * eff_mask

            dots = torch.matmul(seq_f, self.hyperplanes.float().T)
            bits = (dots >= 0.0).to(torch.long)

            l1_bits = bits[..., : self.num_l1_bits]
            l2_bits = bits[..., self.num_l1_bits :]

            p1 = self.powers_l1.to(device=device).view(1, 1, self.num_l1_bits)
            p2 = self.powers_l2.to(device=device).view(1, 1, self.num_l2_bits)
            l1_idx = (l1_bits * p1).sum(dim=-1)
            l2_idx = (l2_bits * p2).sum(dim=-1)
            leaf_idx = l1_idx * self.num_l2_subbuckets + l2_idx  # (B, L)

            one_hot = F.one_hot(leaf_idx, num_classes=self.num_leaves).to(
                torch.float32
            ) * eff_mask.unsqueeze(-1)

            leaf_counts = one_hot.sum(dim=1)  # (B, K)
            leaf_pos_sum = torch.einsum("blk,bl->bk", one_hot, token_pos)  # (B, K)
            pos_l2_flat = torch.where(
                leaf_counts > 0.0,
                leaf_pos_sum / leaf_counts.clamp(min=1.0),
                torch.zeros_like(leaf_counts),
            )

            proj_tokens = torch.matmul(seq_f, self.sketch_proj.float().T)  # (B, L, D_s)
            leaf_sum_vec = torch.einsum("blk,bld->bkd", one_hot, proj_tokens)  # (B, K, D_s)
            leaf_sum_vec_flat = leaf_sum_vec.reshape(bsz, self.num_leaves * self.sketch_dim)

        return leaf_counts, pos_l2_flat, leaf_sum_vec_flat

    @torch.no_grad()
    def _targets_from_leaf_stats(
        self,
        leaf_counts: torch.Tensor,
        pos_l2_flat: torch.Tensor,
        leaf_sum_vec_flat: torch.Tensor,
    ) -> MuveraBucketTargets:
        bsz = leaf_counts.shape[0]
        b1 = self.num_l1_buckets
        m2 = self.num_l2_subbuckets
        d_s = self.sketch_dim

        counts_l2 = leaf_counts.float().view(bsz, b1, m2)
        pos_l2_raw = pos_l2_flat.float().view(bsz, b1, m2)
        sum_vec_l2 = leaf_sum_vec_flat.float().view(bsz, b1, m2, d_s)

        beta_l2 = (counts_l2 > 0.5).to(torch.float32)
        pos_l2 = torch.where(beta_l2 > 0.5, pos_l2_raw, torch.zeros_like(pos_l2_raw))
        u_l2 = _safe_l2_normalize(sum_vec_l2, beta_l2)

        counts_l1 = counts_l2.sum(dim=2)
        alpha_l1 = (counts_l1 > 0.5).to(torch.float32)
        pos_l1 = torch.where(
            alpha_l1 > 0.5,
            (counts_l2 * pos_l2).sum(dim=2) / counts_l1.clamp(min=1.0),
            torch.zeros_like(counts_l1),
        )
        sum_vec_l1 = sum_vec_l2.sum(dim=2)
        c_l1 = _safe_l2_normalize(sum_vec_l1, alpha_l1)

        return MuveraBucketTargets(
            alpha_l1=alpha_l1,
            c_l1=c_l1,
            pos_l1=pos_l1,
            beta_l2=beta_l2,
            u_l2=u_l2,
            pos_l2=pos_l2,
        )

    @torch.no_grad()
    def forward(
        self,
        seq_embs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> MuveraBucketTargets:
        leaf_counts, pos_l2_flat, leaf_sum_vec_flat = self._compute_leaf_stats(
            seq_embs=seq_embs, attention_mask=attention_mask
        )
        return self._targets_from_leaf_stats(leaf_counts, pos_l2_flat, leaf_sum_vec_flat)

    @torch.no_grad()
    def pack_to_2d(
        self,
        seq_embs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        leaf_counts, pos_l2_flat, leaf_sum_vec_flat = self._compute_leaf_stats(
            seq_embs=seq_embs, attention_mask=attention_mask
        )
        return torch.cat([leaf_counts, pos_l2_flat, leaf_sum_vec_flat], dim=-1)

    @torch.no_grad()
    def unpack_from_2d(self, packed: torch.Tensor) -> MuveraBucketTargets:
        if packed.ndim != 2 or packed.shape[-1] != self.packed_2d_dim:
            raise ValueError(
                f"Expected packed 2D tensor of shape (B, {self.packed_2d_dim}), got {tuple(packed.shape)}"
            )
        with torch.autocast(device_type=packed.device.type, enabled=False):
            packed_f = packed.float()
            k = self.num_leaves
            leaf_counts = packed_f[:, :k]
            pos_l2_flat = packed_f[:, k : 2 * k]
            leaf_sum_vec_flat = packed_f[:, 2 * k :]
            return self._targets_from_leaf_stats(leaf_counts, pos_l2_flat, leaf_sum_vec_flat)


class FrozenSonarOnlineTeacherCUDA(nn.Module):
    """
    Frozen 6th Teacher wrapper for `cointegrated/SONAR_200_text_encoder` (M2M100Encoder).
    Supports offline injection of `(encoder, tokenizer)` for network-free unit tests.
    """

    def __init__(
        self,
        model_name_or_path: str = "cointegrated/SONAR_200_text_encoder",
        src_lang: str = "zho_Hans",
        max_seq_len: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = False,
        encoder: Optional[nn.Module] = None,
        tokenizer: Any = None,
    ):
        super().__init__()
        self.model_name_or_path = str(model_name_or_path)
        self.src_lang = str(src_lang)
        self.max_seq_len = int(max_seq_len)
        self.dtype = dtype
        self.local_files_only = bool(local_files_only)

        if encoder is not None and tokenizer is not None:
            self.encoder = encoder
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            try:
                from transformers import M2M100Encoder
            except ImportError:
                from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder

            if tokenizer is None:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name_or_path, local_files_only=self.local_files_only
                )
            else:
                self.tokenizer = tokenizer

            if encoder is None:
                try:
                    self.encoder = M2M100Encoder.from_pretrained(
                        self.model_name_or_path,
                        dtype=self.dtype,
                        local_files_only=self.local_files_only,
                    )
                except TypeError:
                    self.encoder = M2M100Encoder.from_pretrained(
                        self.model_name_or_path,
                        torch_dtype=self.dtype,
                        local_files_only=self.local_files_only,
                    )
            else:
                self.encoder = encoder

        if (
            getattr(self.tokenizer, "pad_token", None) is None
            and getattr(self.tokenizer, "eos_token", None) is not None
        ):
            self.tokenizer.pad_token = self.tokenizer.eos_token

        for param in self.encoder.parameters():
            param.requires_grad_(False)
        self.encoder.eval()
        super().eval()

    @property
    def hidden_size(self) -> int:
        cfg = getattr(self.encoder, "config", None)
        if cfg is not None:
            for attr in ("d_model", "hidden_size"):
                if hasattr(cfg, attr):
                    return int(getattr(cfg, attr))
        return 1024

    def train(self, mode: bool = True):
        # Frozen teacher remains permanently in eval mode even if parent modules call .train()
        super().train(False)
        if hasattr(self, "encoder") and self.encoder is not None:
            self.encoder.eval()
        return self

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        device: Optional[Union[torch.device, str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(texts) == 0:
            target_dev = torch.device(device) if device is not None else torch.device("cpu")
            h = self.hidden_size
            return (
                torch.zeros((0, h), device=target_dev, dtype=torch.float32),
                torch.zeros((0, 0, h), device=target_dev, dtype=torch.float32),
                torch.zeros((0, 0), device=target_dev, dtype=torch.float32),
            )

        if hasattr(self.tokenizer, "src_lang"):
            self.tokenizer.src_lang = self.src_lang

        enc_params = list(self.encoder.parameters())
        enc_device = enc_params[0].device if enc_params else torch.device("cpu")
        out_device = torch.device(device) if device is not None else enc_device

        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(enc_device)
        if "attention_mask" in encoded:
            attention_mask = encoded["attention_mask"].to(enc_device)
        else:
            pad_id = getattr(self.tokenizer, "pad_token_id", 1)
            attention_mask = (input_ids != (pad_id if pad_id is not None else -1)).long()

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, "last_hidden_state"):
            seq_hidden = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)):
            seq_hidden = outputs[0]
        else:
            seq_hidden = outputs

        seq_embs = seq_hidden.float()
        mask = (attention_mask > 0).float()
        masked_sum = (seq_embs * mask.unsqueeze(-1)).sum(dim=1)
        e_sonar = masked_sum / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        return (
            e_sonar.to(device=out_device, dtype=torch.float32),
            seq_embs.to(device=out_device, dtype=torch.float32),
            mask.to(device=out_device, dtype=torch.float32),
        )


class _DualLinearSiLUHead(nn.Module):
    """Linear direct skip + SiLU residual head (matches MultiViewReconstructionHeadsCUDA geometry)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.lin = nn.Linear(in_dim, out_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _mps_safe_layernorm(self.norm, x)
        return self.lin(h) + self.fc2(self.act(self.fc1(h)))


class HierarchicalGodEncoderV4CUDA(nn.Module):
    """
    Phase 0 v4 Bidirectional Holographic Foldable GodEncoder:
      - Global teacher pathway: `glob_norm + glob_lin + glob_mlp`
      - Hierarchical bucket pathway (`encode_buckets`): fuses leaf `u_l2`, parent `c_l1`,
        multi-frequency sinusoidal+MLP `pos_l2`, masked cross-slot refinement mixer (safe for
        few/zero active slots), and full-dimension incoherent tight-frame `holo_dict`.
      - Non-sliced fusion (`forward_from_fused`): `h_glob + h_buckets` -> identity-initialized
        `out_lin + out_mlp(out_norm)` -> radius-`sqrt(z_dim)` hypersphere projection.
    """

    def __init__(
        self,
        d_model: int = 1024,
        z_dim: int = 1024,
        num_l1_buckets: int = 16,
        num_l2_subbuckets: int = 2,
        sketch_dim: int = 64,
        slot_code_dim: int = 64,
        sphere_scale: bool = True,
        num_pos_freqs: int = 8,
        attn_heads: int = 4,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.z_dim = int(z_dim)
        self.num_l1_buckets = int(num_l1_buckets)
        self.num_l2_subbuckets = int(num_l2_subbuckets)
        self.num_slots = self.num_l1_buckets * self.num_l2_subbuckets
        self.sketch_dim = int(sketch_dim)
        self.slot_code_dim = int(slot_code_dim)
        self.sphere_scale = bool(sphere_scale)
        self.num_pos_freqs = int(num_pos_freqs)
        self.attn_heads = int(attn_heads)

        if self.slot_code_dim % self.attn_heads != 0:
            raise ValueError(
                f"slot_code_dim ({self.slot_code_dim}) must be divisible by attn_heads ({self.attn_heads})"
            )

        # Global pathway
        self.glob_norm = nn.LayerNorm(self.d_model)
        self.glob_lin = nn.Linear(self.d_model, self.z_dim)
        self.glob_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.z_dim),
            nn.SiLU(),
            nn.Linear(self.z_dim, self.z_dim),
        )

        # Bucket positional & content encoders
        pos_in_dim = 2 * self.num_pos_freqs
        freqs = math.pi * (2.0 ** torch.arange(self.num_pos_freqs, dtype=torch.float32))
        self.register_buffer("pos_freqs", freqs, persistent=False)

        self.pos_mlp = nn.Sequential(
            nn.Linear(pos_in_dim, self.slot_code_dim),
            nn.SiLU(),
            nn.Linear(self.slot_code_dim, self.slot_code_dim),
        )
        self.slot_content_proj = nn.Linear(2 * self.sketch_dim, self.slot_code_dim)
        self.slot_in_norm = nn.LayerNorm(self.slot_code_dim)

        # Masked cross-slot refinement mixer
        self.slot_q = nn.Linear(self.slot_code_dim, self.slot_code_dim, bias=False)
        self.slot_k = nn.Linear(self.slot_code_dim, self.slot_code_dim, bias=False)
        self.slot_v = nn.Linear(self.slot_code_dim, self.slot_code_dim, bias=False)
        self.slot_attn_out = nn.Linear(self.slot_code_dim, self.slot_code_dim)
        self.slot_attn_scale = nn.Parameter(torch.tensor(0.5))

        self.slot_ffn_norm = nn.LayerNorm(self.slot_code_dim)
        self.slot_ffn = nn.Sequential(
            nn.Linear(self.slot_code_dim, self.slot_code_dim * 2),
            nn.SiLU(),
            nn.Linear(self.slot_code_dim * 2, self.slot_code_dim),
        )
        self.slot_out_norm = nn.LayerNorm(self.slot_code_dim)

        # Full-dimension incoherent tight-frame holographic dictionary: (32, slot_code_dim, z_dim)
        self.holo_dict = nn.Parameter(
            torch.empty(self.num_slots, self.slot_code_dim, self.z_dim)
        )
        self.bucket_fuse_scale = nn.Parameter(torch.tensor(1.0))

        # Output fusion block
        self.out_norm = nn.LayerNorm(self.z_dim)
        self.out_lin = nn.Linear(self.z_dim, self.z_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(self.z_dim, self.z_dim),
            nn.SiLU(),
            nn.Linear(self.z_dim, self.z_dim),
        )

        self._reset_parameters()

    def _reset_parameters(self):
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

            # Row-orthogonal initialization for tight-frame dictionary (z_dim, num_slots * slot_code_dim)
            flat_cols = self.num_slots * self.slot_code_dim
            ortho_rows = _deterministic_orthonormal_rows(self.z_dim, flat_cols, seed=1337)
            self.holo_dict.copy_(ortho_rows.T.contiguous().view(self.num_slots, self.slot_code_dim, self.z_dim))

            # Identity-initialized out_lin + gentle residual out_mlp
            self.out_lin.weight.copy_(torch.eye(self.z_dim))
            self.out_lin.bias.zero_()
            nn.init.normal_(self.out_mlp[2].weight, std=0.1 / math.sqrt(max(self.z_dim, 1)))
            self.out_mlp[2].bias.zero_()

    def _encode_pos_sinusoid(self, pos: torch.Tensor) -> torch.Tensor:
        angles = pos.unsqueeze(-1).float() * self.pos_freqs.to(device=pos.device, dtype=torch.float32)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def encode_buckets(
        self, bucket_targets: Optional[MuveraBucketTargets]
    ) -> Optional[torch.Tensor]:
        if bucket_targets is None:
            return None

        target_dtype = self.holo_dict.dtype
        target_device = self.holo_dict.device

        u_l2 = bucket_targets.u_l2.to(device=target_device)
        c_l1 = bucket_targets.c_l1.to(device=target_device)
        pos_l2 = bucket_targets.pos_l2.to(device=target_device)
        beta_l2 = bucket_targets.beta_l2.to(device=target_device)

        if u_l2.is_inference():
            u_l2 = u_l2.clone()
        if c_l1.is_inference():
            c_l1 = c_l1.clone()
        if pos_l2.is_inference():
            pos_l2 = pos_l2.clone()
        if beta_l2.is_inference():
            beta_l2 = beta_l2.clone()

        if not torch.is_autocast_enabled(target_device.type):
            u_l2 = u_l2.to(dtype=target_dtype)
            c_l1 = c_l1.to(dtype=target_dtype)
            pos_l2 = pos_l2.to(dtype=target_dtype)
            beta_l2 = beta_l2.to(dtype=target_dtype)

        bsz = u_l2.shape[0]
        k = self.num_slots
        slot_mask = (beta_l2.reshape(bsz, k) > 0.5).to(dtype=u_l2.dtype)
        slot_mask_3d = slot_mask.unsqueeze(-1)

        u_flat = u_l2.reshape(bsz, k, self.sketch_dim)
        c_flat = (
            c_l1.unsqueeze(2)
            .expand(bsz, self.num_l1_buckets, self.num_l2_subbuckets, self.sketch_dim)
            .reshape(bsz, k, self.sketch_dim)
        )
        p_flat = pos_l2.reshape(bsz, k)

        content_feat = self.slot_content_proj(torch.cat([u_flat, c_flat], dim=-1))
        pos_sin = self._encode_pos_sinusoid(p_flat)
        if not torch.is_autocast_enabled(target_device.type):
            pos_sin = pos_sin.to(dtype=self.pos_mlp[0].weight.dtype)
        pos_feat = self.pos_mlp(pos_sin)

        # Balance content and positional encodings before masked cross-slot attention
        slot_in = _mps_safe_layernorm(self.slot_in_norm, content_feat + pos_feat) * slot_mask_3d

        # Safe masked multi-head cross-slot attention (no NaN on few/zero active slots)
        head_dim = self.slot_code_dim // self.attn_heads
        q = self.slot_q(slot_in).view(bsz, k, self.attn_heads, head_dim).transpose(1, 2)
        k_t = self.slot_k(slot_in).view(bsz, k, self.attn_heads, head_dim).transpose(1, 2)
        v = self.slot_v(slot_in).view(bsz, k, self.attn_heads, head_dim).transpose(1, 2)

        with torch.autocast(device_type=target_device.type, enabled=False):
            logits = torch.matmul(q.float(), k_t.float().transpose(-2, -1)) / math.sqrt(float(head_dim))
            key_valid = (slot_mask > 0.5).view(bsz, 1, 1, k)
            # Use large finite negative bias in float32 so all-masked rows yield finite uniform softmax
            # before being zeroed out by `slot_mask_3d` (never NaN in forward or backward).
            logits = logits.masked_fill(~key_valid, -1e9)
            probs = F.softmax(logits, dim=-1)
            attn = torch.matmul(probs, v.float())

        attn = attn.to(dtype=slot_in.dtype).transpose(1, 2).contiguous().view(bsz, k, self.slot_code_dim)
        attn = self.slot_attn_out(attn) * slot_mask_3d

        slot_h = (slot_in + self.slot_attn_scale * attn) * slot_mask_3d
        ffn_in = _mps_safe_layernorm(self.slot_ffn_norm, slot_h)
        slot_h = (slot_h + 0.5 * self.slot_ffn(ffn_in)) * slot_mask_3d

        slot_normed = _mps_safe_layernorm(self.slot_out_norm, slot_h) * slot_mask_3d

        # Normalize total active slot energy across variable clause lengths, then project onto Z_dim
        active_count = slot_mask.sum(dim=-1, keepdim=True)  # (B, 1)
        energy_norm = torch.sqrt(active_count.clamp(min=1.0)).to(dtype=slot_normed.dtype)
        slot_scaled = slot_normed / energy_norm.unsqueeze(-1)

        dict_w = (
            self.holo_dict
            if torch.is_autocast_enabled(target_device.type)
            else self.holo_dict.to(dtype=slot_scaled.dtype)
        )
        h_raw = torch.einsum("bkc,kcd->bd", slot_scaled, dict_w)
        return h_raw * math.sqrt(float(self.num_slots))

    def forward_from_fused(
        self,
        f_global: torch.Tensor,
        h_buckets: Optional[torch.Tensor] = None,
        normalize_sphere: Optional[bool] = None,
    ) -> torch.Tensor:
        if (
            not torch.is_autocast_enabled(f_global.device.type)
            and f_global.dtype != self.glob_lin.weight.dtype
        ):
            f_global = f_global.to(dtype=self.glob_lin.weight.dtype)

        g_in = _mps_safe_layernorm(self.glob_norm, f_global)
        h_glob = self.glob_lin(g_in) + 0.5 * self.glob_mlp(g_in)

        if h_buckets is not None:
            hb = h_buckets if h_buckets.dtype == h_glob.dtype else h_buckets.to(dtype=h_glob.dtype)
            h_fused = h_glob + self.bucket_fuse_scale * hb
        else:
            h_fused = h_glob

        out_h = _mps_safe_layernorm(self.out_norm, h_fused)
        z = self.out_lin(h_fused) + self.out_mlp(out_h)

        use_sphere = self.sphere_scale if normalize_sphere is None else bool(normalize_sphere)
        if use_sphere:
            z = project_to_sphere(z, scale_sqrt_d=True)
        return z

    def forward(
        self,
        f_global: torch.Tensor,
        bucket_targets: Optional[MuveraBucketTargets] = None,
        normalize_sphere: Optional[bool] = None,
    ) -> torch.Tensor:
        h_buckets = self.encode_buckets(bucket_targets) if bucket_targets is not None else None
        return self.forward_from_fused(
            f_global=f_global,
            h_buckets=h_buckets,
            normalize_sphere=normalize_sphere,
        )


class HierarchicalGodUnfolderV4CUDA(nn.Module):
    """
    Phase 0 v4 Zero-Skip Bidirectional Holographic Unfolder (`#049` strict rule):
    All forward/unfold methods accept ONLY `z_god` (plus optional internal `s_l1` derived
    solely from `z_god` in `unfold_level2`). Reconstructs coarse Level 1 (16 buckets) via
    ISTA-style residual unmixing and refines into Level 2 (16 x 2 leaves).
    """

    def __init__(
        self,
        z_dim: int = 1024,
        num_l1_buckets: int = 16,
        num_l2_subbuckets: int = 2,
        sketch_dim: int = 64,
        hidden_dim: int = 192,
        unmix_steps: int = 2,
        attn_heads: int = 4,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.num_l1_buckets = int(num_l1_buckets)
        self.num_l2_subbuckets = int(num_l2_subbuckets)
        self.sketch_dim = int(sketch_dim)
        self.hidden_dim = int(hidden_dim)
        self.unmix_steps = int(unmix_steps)
        self.attn_heads = int(attn_heads)

        if self.hidden_dim % self.attn_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by attn_heads ({self.attn_heads})"
            )

        b1 = self.num_l1_buckets
        m2 = self.num_l2_subbuckets
        h = self.hidden_dim

        self.in_norm = nn.LayerNorm(self.z_dim)

        # Level 1 per-bucket readout + ISTA unmixing
        self.W_q1 = nn.Parameter(torch.empty(b1, self.z_dim, h))
        self.b_q1 = nn.Parameter(torch.zeros(b1, h))
        self.gate_probe = nn.Linear(h, 1)
        self.W_reproj = nn.Parameter(torch.empty(b1, h, self.z_dim))
        self.step_proj = nn.Linear(self.z_dim, b1 * h)

        # Cross-bucket interference mixer inside ISTA iterations
        self.cross_norm = nn.LayerNorm(h)
        self.cross_q = nn.Linear(h, h, bias=False)
        self.cross_k = nn.Linear(h, h, bias=False)
        self.cross_v = nn.Linear(h, h, bias=False)
        self.cross_out = nn.Linear(h, h)
        self.cross_ffn = nn.Sequential(
            nn.Linear(h, h * 2),
            nn.SiLU(),
            nn.Linear(h * 2, h),
        )
        self.unmix_norm = nn.LayerNorm(h)

        # Level 1 dual linear+SiLU heads
        self.l1_gate_head = _DualLinearSiLUHead(h, 1, h)
        self.l1_vec_head = _DualLinearSiLUHead(h, self.sketch_dim, h)
        self.l1_pos_head = _DualLinearSiLUHead(h, 1, max(h // 2, 16))

        # Level 2 direct leaf readout + parent conditioning
        self.W_q2 = nn.Parameter(torch.empty(b1, m2, self.z_dim, h))
        self.b_q2 = nn.Parameter(torch.zeros(b1, m2, h))
        self.l1_to_l2_proj = nn.Linear(h, m2 * h)
        self.l2_norm = nn.LayerNorm(h)
        self.l2_refine = nn.Sequential(
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, h),
        )

        # Level 2 dual linear+SiLU heads
        self.l2_gate_head = _DualLinearSiLUHead(h, 1, h)
        self.l2_vec_head = _DualLinearSiLUHead(h, self.sketch_dim, h)
        self.l2_pos_head = _DualLinearSiLUHead(h, 1, max(h // 2, 16))

        self._reset_parameters()

    def _reset_parameters(self):
        with torch.no_grad():
            nn.init.normal_(self.W_q1, std=1.0 / math.sqrt(float(self.z_dim)))
            self.b_q1.zero_()
            nn.init.normal_(
                self.W_reproj,
                std=1.0 / math.sqrt(float(self.num_l1_buckets * self.hidden_dim)),
            )
            nn.init.normal_(
                self.W_q2,
                std=1.0 / math.sqrt(float(self.z_dim)),
            )
            self.b_q2.zero_()

    def _cross_bucket_block(self, s: torch.Tensor) -> torch.Tensor:
        bsz, b1, h = s.shape
        n_h = self.attn_heads
        d_h = h // n_h
        sn = _mps_safe_layernorm(self.cross_norm, s)
        q = self.cross_q(sn).view(bsz, b1, n_h, d_h).transpose(1, 2)
        k = self.cross_k(sn).view(bsz, b1, n_h, d_h).transpose(1, 2)
        v = self.cross_v(sn).view(bsz, b1, n_h, d_h).transpose(1, 2)
        with torch.autocast(device_type=s.device.type, enabled=False):
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(float(d_h))
            probs = F.softmax(logits, dim=-1)
            attn = torch.matmul(probs, v.float())
        attn = attn.to(dtype=s.dtype).transpose(1, 2).contiguous().view(bsz, b1, h)
        out = self.cross_out(attn)
        return out + 0.5 * self.cross_ffn(sn + out)

    def _unfold_level1_with_state(
        self, z_god: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_god.ndim != 2 or z_god.shape[-1] != self.z_dim:
            raise ValueError(f"Expected z_god shape (B, {self.z_dim}), got {tuple(z_god.shape)}")

        if (
            not torch.is_autocast_enabled(z_god.device.type)
            and z_god.dtype != self.W_q1.dtype
        ):
            z_god = z_god.to(dtype=self.W_q1.dtype)

        bsz = z_god.shape[0]
        b1 = self.num_l1_buckets
        h = self.hidden_dim

        z_norm = _mps_safe_layernorm(self.in_norm, z_god)
        s = torch.einsum("bd,kdh->bkh", z_norm, self.W_q1) + self.b_q1

        for _ in range(self.unmix_steps):
            gates = torch.sigmoid(self.gate_probe(s))
            z_hat = torch.einsum("bkh,khd->bd", gates * s, self.W_reproj)
            r_z = z_norm - z_hat
            delta_r = self.step_proj(r_z).view(bsz, b1, h)
            delta_c = self._cross_bucket_block(s)
            s = s + 0.5 * F.silu(_mps_safe_layernorm(self.unmix_norm, delta_r + delta_c))

        gate_logits_l1 = self.l1_gate_head(s).squeeze(-1)
        c_hat_l1 = self.l1_vec_head(s)
        pos_hat_l1 = torch.sigmoid(self.l1_pos_head(s).squeeze(-1))
        return gate_logits_l1, c_hat_l1, pos_hat_l1, s, z_norm

    def unfold_level1(
        self, z_god: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_logits_l1, c_hat_l1, pos_hat_l1, _s_l1, _z_norm = self._unfold_level1_with_state(z_god)
        return gate_logits_l1, c_hat_l1, pos_hat_l1

    def unfold_level2(
        self,
        z_god: torch.Tensor,
        s_l1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            not torch.is_autocast_enabled(z_god.device.type)
            and z_god.dtype != self.W_q2.dtype
        ):
            z_god = z_god.to(dtype=self.W_q2.dtype)

        if s_l1 is None:
            _, _, _, s_l1, z_norm = self._unfold_level1_with_state(z_god)
        else:
            z_norm = _mps_safe_layernorm(self.in_norm, z_god)

        bsz = z_norm.shape[0]
        b1 = self.num_l1_buckets
        m2 = self.num_l2_subbuckets
        h = self.hidden_dim

        direct_l2 = torch.einsum("bd,kmdh->bkmh", z_norm, self.W_q2) + self.b_q2
        parent_l2 = self.l1_to_l2_proj(s_l1).view(bsz, b1, m2, h)
        s_l2 = direct_l2 + parent_l2
        s_l2 = s_l2 + 0.5 * self.l2_refine(_mps_safe_layernorm(self.l2_norm, s_l2))

        gate_logits_l2 = self.l2_gate_head(s_l2).squeeze(-1)
        u_hat_l2 = self.l2_vec_head(s_l2)
        pos_hat_l2 = torch.sigmoid(self.l2_pos_head(s_l2).squeeze(-1))
        return gate_logits_l2, u_hat_l2, pos_hat_l2

    def forward(self, z_god: torch.Tensor) -> Dict[str, torch.Tensor]:
        gate_logits_l1, c_hat_l1, pos_hat_l1, s_l1, _ = self._unfold_level1_with_state(z_god)
        gate_logits_l2, u_hat_l2, pos_hat_l2 = self.unfold_level2(z_god, s_l1=s_l1)
        return {
            "gate_logits_l1": gate_logits_l1,
            "c_hat_l1": c_hat_l1,
            "pos_hat_l1": pos_hat_l1,
            "gate_logits_l2": gate_logits_l2,
            "u_hat_l2": u_hat_l2,
            "pos_hat_l2": pos_hat_l2,
        }

    @torch.no_grad()
    def unfold_active(
        self,
        z_god: torch.Tensor,
        threshold: float = 0.5,
    ) -> List[Dict[str, List[Dict[str, Any]]]]:
        squeeze_single = z_god.ndim == 1
        z_in = z_god.unsqueeze(0) if squeeze_single else z_god
        out = self.forward(z_in)

        probs_l1 = torch.sigmoid(out["gate_logits_l1"].float())
        c_hat = F.normalize(out["c_hat_l1"].float(), p=2, dim=-1, eps=1e-12)
        pos_l1 = out["pos_hat_l1"].float()

        probs_l2 = torch.sigmoid(out["gate_logits_l2"].float())
        u_hat = F.normalize(out["u_hat_l2"].float(), p=2, dim=-1, eps=1e-12)
        pos_l2 = out["pos_hat_l2"].float()

        results: List[Dict[str, List[Dict[str, Any]]]] = []
        bsz = z_in.shape[0]
        for b in range(bsz):
            l1_items: List[Dict[str, Any]] = []
            for k in range(self.num_l1_buckets):
                p = float(probs_l1[b, k].item())
                if p >= threshold:
                    l1_items.append(
                        {
                            "bucket_idx": k,
                            "prob": p,
                            "pos": float(pos_l1[b, k].item()),
                            "vec": c_hat[b, k].detach(),
                        }
                    )
            l1_items.sort(key=lambda item: item["pos"])

            l2_items: List[Dict[str, Any]] = []
            for b1_idx in range(self.num_l1_buckets):
                for m2_idx in range(self.num_l2_subbuckets):
                    p = float(probs_l2[b, b1_idx, m2_idx].item())
                    if p >= threshold:
                        l2_items.append(
                            {
                                "l1_idx": b1_idx,
                                "l2_idx": m2_idx,
                                "leaf_idx": b1_idx * self.num_l2_subbuckets + m2_idx,
                                "prob": p,
                                "pos": float(pos_l2[b, b1_idx, m2_idx].item()),
                                "vec": u_hat[b, b1_idx, m2_idx].detach(),
                            }
                        )
            l2_items.sort(key=lambda item: item["pos"])
            results.append({"l1": l1_items, "l2": l2_items})

        return results
