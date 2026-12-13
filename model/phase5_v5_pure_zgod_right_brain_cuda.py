"""Phase 5 v5 Pure-z_god Bicameral Right Brain Architecture (PyTorch/CUDA/MPS).

Implements the pure-z_god (`d_z=1024`, `radius=32.0`, `num_sem_slots=0`, zero `Z_clause` HiPPO,
zero `h_perp`) hierarchical Right-Brain planner coupled to `SimplexFlowBrocaV43`:

  1. `MPSafeLayerNorm`, `_fp32_guard`, `ClauseMambaBlockV5`, `ClauseMambaStreamV5`:
     Hardened against PyTorch 2.10 Apple MPS `native_layer_norm_backward` frozen-input
     memory corruption and CUDA FP16 AMP overflow (`float("-inf")` masks + float32 sphere ops).
  2. `PureZGodWhitenerV5`:
     Per-dimension whitening + CPU float64 principal-128 subspace basis (`V_128^T V_128 = I_128`),
     with `#036` Item 4 pre-unwhitening unit-RMS restoration and `#039`-compliant physical
     hypersphere projection `to_left_brain_pair(z_wht_pred) -> (z_raw_sphere, z_wht_exact)`.
  3. Riemannian $S^{1023}$ Geodesic Primitives & `AntiStagnationInfoNCELossV5`:
     `project_tangent`, `spherical_exp_map`, `spherical_log_map`, `spherical_tangent_advance`,
     and hard-negative preceding-beat InfoNCE + `#076`-safe relative progression margin.
  4. Four Controlled Generative Flow Heads (Shared Conditioning Interface):
     - `NaiveLinearCFMHeadV5` (Arm 0 Control: isotropic 1024-D linear bridge CFM)
     - `SphericalGeodesicFlowHeadV5` (Arm 1: on-policy Riemannian geodesic flow on $S^{1023}$)
     - `PrincipalSubspaceResidualFlowHeadV5` (Arm 2: Principal-128 prior + `#036/#038` polar flow)
     - `ModeQuerySubspaceGeodesicHeadV5` + `ProgressionEnergyScorerV5` (Arm 3 Unified Winner:
       $S^{1023}$ geodesic flow + Principal-128 cone + $K=4$ orthogonal mode queries + EMA WTA)
  5. `FrozenKnowledgePool` & `KnowledgeSelectorV5`:
     Immutable turn-start knowledge pool (`#039` zero self-history contamination) and `#040`
     strictly position-invariant content selector with `#041` size-compensated empty sink.
  6. `DualRateMambaPlannerV5` (`Phase5V5RightBrain`) & `load_frozen_simplex_broca_v43`:
     Slow-clock sentence macro planner + fast-clock micro-beat planner with Macro-Coverage
     Semantic Fuel Gauge, scheduled cavity rollout training, dual-format (`.pt` & `.safetensors`)
     frozen Left-Brain loader, and multi-beat closed-loop bicameral rollout.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase4_dual_track_bidir_v35_cuda import TimestepEmbedder
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import (
    sample_simplex_best_of_k_p1,
    split_into_micro_chunks_by_tokens,
)

__all__ = [
    "MPSafeLayerNorm",
    "ClauseMambaBlockV5",
    "ClauseMambaStreamV5",
    "PureZGodWhitenerV5",
    "project_tangent",
    "spherical_exp_map",
    "spherical_log_map",
    "spherical_tangent_advance",
    "AntiStagnationInfoNCELossV5",
    "AdaLNFlowResBlockV5",
    "NaiveLinearCFMHeadV5",
    "SphericalGeodesicFlowHeadV5",
    "PrincipalSubspaceResidualFlowHeadV5",
    "ProgressionEnergyScorerV5",
    "ModeQuerySubspaceGeodesicHeadV5",
    "FrozenKnowledgePool",
    "KnowledgeSelectorV5",
    "DualRateMambaPlannerV5",
    "Phase5V5RightBrain",
    "load_frozen_simplex_broca_v43",
    "export_phase5_v5_safetensors",
    "load_phase5_v5_right_brain",
]


# ---------------------------------------------------------------------------
# 1. MPS & AMP Numerical Safety + Selective SSM (Mamba) Streams
# ---------------------------------------------------------------------------


def _fp32_guard(device: torch.device):
    """Disable autocast for high-dimensional sphere, geodesic, SVD, and InfoNCE ops."""
    if device.type in ("cuda", "cpu", "mps", "xpu"):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _cast_for_mod(x: torch.Tensor, ref_weight: torch.Tensor) -> torch.Tensor:
    """Keep active AMP dtype when autocast is enabled; otherwise match module weight dtype."""
    if x.device.type in ("cuda", "cpu", "mps", "xpu") and torch.is_autocast_enabled(x.device.type):
        return x
    return x.to(dtype=ref_weight.dtype)


class MPSafeLayerNorm(nn.LayerNorm):
    """LayerNorm protected against PyTorch 2.10 MPS frozen-input backward corruption.

    When `x.device.type == "mps"`, `torch.is_grad_enabled()`, `not x.requires_grad`,
    and `self.weight.requires_grad`, attaches a local leaf view `x.detach().requires_grad_(True)`
    so `aten::native_layer_norm_backward` executes its full 3-output kernel rather than
    reading uninitialized Metal heap memory. Zero overhead on CUDA/CPU.
    """

    def __init__(
        self,
        normalized_shape: Union[int, List[int], torch.Size],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        force_leaf_guard: bool = False,
    ) -> None:
        super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)
        self.force_leaf_guard = bool(force_leaf_guard)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            (x.device.type == "mps" or self.force_leaf_guard)
            and torch.is_grad_enabled()
            and not x.requires_grad
            and self.weight is not None
            and self.weight.requires_grad
        ):
            x = x.detach().requires_grad_(True)
        return super().forward(x)


class ClauseMambaBlockV5(nn.Module):
    """Selective State-Space Model (Mamba) block using `MPSafeLayerNorm`."""

    def __init__(
        self,
        hidden_dim: int = 512,
        d_state: int = 16,
        expand: int = 2,
        dt_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.d_state = int(d_state)
        self.expand = int(expand)
        self.d_inner = self.hidden_dim * self.expand
        self.dt_rank = max(16, self.hidden_dim // 16) if dt_rank is None else int(dt_rank)

        self.norm = MPSafeLayerNorm(self.hidden_dim)
        self.in_proj = nn.Linear(self.hidden_dim, 2 * self.d_inner)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.01)) + math.log(0.01)
            )
            inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
            self.dt_proj.bias.copy_(inv_dt)
            nn.init.normal_(self.dt_proj.weight, mean=0.0, std=0.02)

        a_mat = (
            torch.arange(1, self.d_state + 1, dtype=torch.float32)
            .unsqueeze(0)
            .expand(self.d_inner, self.d_state)
            .contiguous()
        )
        self.A_log = nn.Parameter(torch.log(a_mat))
        self.D_skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.hidden_dim)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_inner, self.d_state), device=device, dtype=dtype)

    def step(
        self,
        s_t: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, _ = s_t.shape
        curr_state = (
            self.init_state(bsz, s_t.device, dtype=torch.float32)
            if state is None
            else state.float()
        )

        x_norm = self.norm(s_t)
        u_t, z_t = self.in_proj(x_norm).chunk(2, dim=-1)
        u_act = F.silu(u_t)

        ssm_params = self.x_proj(u_act)
        dt_raw, b_t, c_t = torch.split(
            ssm_params, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        # Bug Fix / 100k BF16 Stability Hardening (#101):
        # (1) Problem: Unbounded softplus `dt` and `exp(A_log)` can overflow or underflow the
        #     recurrent SSM state across 100,000 BF16 steps.
        # (2) Resolution: Execute `dt` clamping (`max=5.0`), `A_log` clamping (`[-6.0, 4.0]`),
        #     and the entire state update strictly in FP32 inside `_fp32_guard`.
        # (3) Caveat: Keep `step` and `forward` clamping identical so autoregressive inference
        #     matches parallel sequence training bit-for-bit.
        with _fp32_guard(s_t.device):
            dt = (
                F.softplus(self.dt_proj(dt_raw.to(dtype=self.dt_proj.weight.dtype)))
                .float()
                .clamp(max=5.0)
            )
            a_neg = -torch.exp(self.A_log.float().clamp(min=-6.0, max=4.0))
            d_a = torch.exp(dt.unsqueeze(-1) * a_neg.unsqueeze(0))
            d_b_u = (dt * u_act.float()).unsqueeze(-1) * b_t.float().unsqueeze(1)

            new_state = d_a * curr_state + d_b_u
            y_t = (new_state * c_t.float().unsqueeze(1)).sum(dim=-1) + (
                self.D_skip.float().unsqueeze(0) * u_act.float()
            )
        y_gated = y_t.to(dtype=s_t.dtype) * F.silu(z_t)
        h_t = s_t + self.out_proj(y_gated)
        return h_t, new_state

    def forward(
        self,
        s_seq: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = s_seq.shape
        curr_state = (
            self.init_state(bsz, s_seq.device, dtype=torch.float32)
            if state is None
            else state.float()
        )

        x_norm = self.norm(s_seq)
        u_seq, z_seq = self.in_proj(x_norm).chunk(2, dim=-1)
        u_act = F.silu(u_seq)

        ssm_params = self.x_proj(u_act)
        dt_raw, b_seq, c_seq = torch.split(
            ssm_params, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        with _fp32_guard(s_seq.device):
            dt_seq = (
                F.softplus(self.dt_proj(dt_raw.to(dtype=self.dt_proj.weight.dtype)))
                .float()
                .clamp(max=5.0)
            )
            a_neg = -torch.exp(self.A_log.float().clamp(min=-6.0, max=4.0))
            d_skip_f = self.D_skip.float().unsqueeze(0)

            ys: List[torch.Tensor] = []
            for t in range(seq_len):
                dt_t = dt_seq[:, t, :]
                u_t = u_act[:, t, :].float()
                b_t = b_seq[:, t, :].float()
                c_t = c_seq[:, t, :].float()

                d_a = torch.exp(dt_t.unsqueeze(-1) * a_neg.unsqueeze(0))
                d_b_u = (dt_t * u_t).unsqueeze(-1) * b_t.unsqueeze(1)
                curr_state = d_a * curr_state + d_b_u
                y_t = (curr_state * c_t.unsqueeze(1)).sum(dim=-1) + d_skip_f * u_t
                ys.append(y_t.to(dtype=s_seq.dtype))

        y_seq = torch.stack(ys, dim=1)
        y_gated = y_seq * F.silu(z_seq)
        h_seq = s_seq + self.out_proj(y_gated)
        if return_state:
            return h_seq, curr_state
        return h_seq


class ClauseMambaStreamV5(nn.Module):
    """Multi-layer Selective SSM stream hardened with `MPSafeLayerNorm`."""

    def __init__(
        self,
        hidden_dim: int = 512,
        d_state: int = 16,
        num_layers: int = 2,
        expand: int = 2,
        input_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.input_dim = self.hidden_dim if input_dim is None else int(input_dim)
        self.num_layers = int(num_layers)

        if self.input_dim != self.hidden_dim:
            self.in_bridge: Optional[nn.Module] = nn.Linear(self.input_dim, self.hidden_dim)
            self.out_bridge: Optional[nn.Module] = nn.Linear(self.hidden_dim, self.input_dim)
        else:
            self.in_bridge = None
            self.out_bridge = None

        self.layers = nn.ModuleList(
            [
                ClauseMambaBlockV5(hidden_dim=self.hidden_dim, d_state=d_state, expand=expand)
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = MPSafeLayerNorm(self.input_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> List[torch.Tensor]:
        return [layer.init_state(batch_size, device, dtype=dtype) for layer in self.layers]

    def step(
        self,
        s_t: torch.Tensor,
        states: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        state_list: Sequence[Optional[torch.Tensor]] = (
            [None] * len(self.layers) if states is None else states
        )
        new_states: List[torch.Tensor] = []
        h = self.in_bridge(s_t) if self.in_bridge is not None else s_t
        for layer, st in zip(self.layers, state_list):
            h, next_st = layer.step(h, st)
            new_states.append(next_st)
        if self.out_bridge is not None:
            h = s_t + self.out_bridge(h)
        return self.final_norm(h), new_states

    def forward(
        self,
        s_seq: torch.Tensor,
        states: Optional[Sequence[Optional[torch.Tensor]]] = None,
        return_state: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        state_list: Sequence[Optional[torch.Tensor]] = (
            [None] * len(self.layers) if states is None else states
        )
        new_states: List[torch.Tensor] = []
        h = self.in_bridge(s_seq) if self.in_bridge is not None else s_seq
        for layer, st in zip(self.layers, state_list):
            h, next_st = layer(h, state=st, return_state=True)
            new_states.append(next_st)
        if self.out_bridge is not None:
            h = s_seq + self.out_bridge(h)
        h = self.final_norm(h)
        if return_state:
            return h, new_states
        return h


# ---------------------------------------------------------------------------
# 2. Pure-z_god Manifold Whitener & Principal-128 Subspace
# ---------------------------------------------------------------------------


class PureZGodWhitenerV5(nn.Module):
    """Per-dimension whitening, Principal-128 subspace basis, and exact physical sphere bridge.

    Enforces:
      - Pure `z_god` lives on $S^{d_z - 1}(\\sqrt{d_z})$ (`radius = 32.0` for `d_z = 1024`).
      - `to_left_brain_pair(z_wht_pred)` restores whitened unit RMS FIRST (`#036` Item 4)
        before multiplying by `g_std` and adding `g_mean`, then projects onto the exact
        physical sphere $S^{d_z - 1}(\\sqrt{d_z})$ without ever dividing by `std()` (`#039`),
        and re-whitens to return manifold-consistent `(z_raw_sphere, z_wht_exact)`.
    """

    def __init__(self, d_z: int = 1024, principal_rank: int = 128) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.phys_radius = math.sqrt(float(self.d_z))

        self.register_buffer("g_mean", torch.zeros(self.d_z, dtype=torch.float32))
        self.register_buffer("g_std", torch.ones(self.d_z, dtype=torch.float32))
        init_basis = torch.eye(self.d_z, self.principal_rank, dtype=torch.float32)
        self.register_buffer("principal_basis", init_basis)
        self.register_buffer(
            "principal_singular_vals", torch.ones(self.principal_rank, dtype=torch.float32)
        )
        self.register_buffer("explained_var_ratio", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer(
            "participation_ratio", torch.tensor(float(self.principal_rank), dtype=torch.float32)
        )

    @torch.no_grad()
    def fit(
        self,
        z_raw_train: torch.Tensor,
        g_mean_override: Optional[torch.Tensor] = None,
        g_std_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Fit whitening buffers and orthonormal Principal-`r` basis via CPU float64 eigendecomposition/SVD."""
        if z_raw_train.ndim != 2 or z_raw_train.size(1) != self.d_z:
            raise ValueError(
                f"Expected z_raw_train (N, {self.d_z}), got {tuple(z_raw_train.shape)}"
            )
        target_dev = self.g_mean.device
        z64 = z_raw_train.detach().to(device="cpu", dtype=torch.float64)

        if g_mean_override is not None and g_std_override is not None:
            mean64 = g_mean_override.detach().to(device="cpu", dtype=torch.float64).reshape(self.d_z)
            std64 = (
                g_std_override.detach()
                .to(device="cpu", dtype=torch.float64)
                .reshape(self.d_z)
                .clamp(min=1e-5)
            )
        else:
            mean64 = z64.mean(dim=0)
            std64 = z64.std(dim=0, unbiased=False).clamp(min=1e-5)

        z_wht64 = (z64 - mean64.unsqueeze(0)) / std64.unsqueeze(0)
        z_centered = z_wht64 - z_wht64.mean(dim=0, keepdim=True)
        n_samples = max(int(z_centered.size(0)), 1)

        try:
            cov64 = (z_centered.T @ z_centered) / float(max(n_samples - 1, 1))
            eigvals, eigvecs = torch.linalg.eigh(cov64)
            order = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[order].clamp(min=0.0)
            v_top = eigvecs[:, order[: self.principal_rank]]
        except RuntimeError:
            _, s_vals, v_h = torch.linalg.svd(z_centered, full_matrices=False)
            eigvals = (s_vals.pow(2) / float(max(n_samples - 1, 1))).clamp(min=0.0)
            v_top = v_h[: self.principal_rank, :].T
            if v_top.size(1) < self.principal_rank:
                pad_cols = torch.eye(self.d_z, dtype=torch.float64)[
                    :, : self.principal_rank - v_top.size(1)
                ]
                v_top = torch.cat([v_top, pad_cols], dim=1)

        q64, r64 = torch.linalg.qr(v_top, mode="reduced")
        diag_sign = torch.sign(torch.diagonal(r64))
        diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
        q64 = q64 * diag_sign.unsqueeze(0)

        total_var = float(eigvals.sum().clamp(min=1e-12).item())
        top_var = float(eigvals[: self.principal_rank].sum().item())
        evr = top_var / total_var
        pr = float((eigvals.sum().pow(2) / eigvals.pow(2).sum().clamp(min=1e-12)).item())
        top_svals = torch.zeros(self.principal_rank, dtype=torch.float64)
        n_ev = min(self.principal_rank, int(eigvals.numel()))
        top_svals[:n_ev] = eigvals[:n_ev].sqrt()

        self.g_mean.copy_(mean64.to(device=target_dev, dtype=torch.float32))
        self.g_std.copy_(std64.to(device=target_dev, dtype=torch.float32))
        self.principal_basis.copy_(q64.contiguous().to(device=target_dev, dtype=torch.float32))
        self.principal_singular_vals.copy_(
            top_svals.clamp(min=1e-4).to(device=target_dev, dtype=torch.float32)
        )
        self.explained_var_ratio.fill_(float(evr))
        self.participation_ratio.fill_(float(pr))

        ortho_err = float(
            (q64.T @ q64 - torch.eye(self.principal_rank, dtype=torch.float64)).abs().max().item()
        )
        return {
            "explained_var_ratio": float(evr),
            "participation_ratio": float(pr),
            "ortho_max_err": ortho_err,
            "phys_norm_mean": float(z64.norm(dim=-1).mean().item()),
        }

    def whiten(self, z_raw: torch.Tensor) -> torch.Tensor:
        with _fp32_guard(z_raw.device):
            gm = self.g_mean.to(device=z_raw.device, dtype=torch.float32)
            gs = self.g_std.to(device=z_raw.device, dtype=torch.float32).clamp(min=1e-5)
            return (z_raw.float() - gm) / gs

    def whiten_unit(self, z_raw: torch.Tensor) -> torch.Tensor:
        with _fp32_guard(z_raw.device):
            return F.normalize(self.whiten(z_raw), p=2, dim=-1, eps=1e-6)

    def unit_to_wht_shell(self, u_wht: torch.Tensor) -> torch.Tensor:
        with _fp32_guard(u_wht.device):
            return self.phys_radius * F.normalize(u_wht.float(), p=2, dim=-1, eps=1e-6)

    def project_principal(self, v: torch.Tensor) -> torch.Tensor:
        with _fp32_guard(v.device):
            basis = self.principal_basis.to(device=v.device, dtype=torch.float32)
            return torch.matmul(v.float(), basis)

    def lift_principal(self, coords: torch.Tensor) -> torch.Tensor:
        with _fp32_guard(coords.device):
            basis = self.principal_basis.to(device=coords.device, dtype=torch.float32)
            return torch.matmul(coords.float(), basis.transpose(0, 1))

    def to_left_brain_pair(
        self,
        z_wht_pred: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        """Project predicted whitened vector onto exact physical sphere and re-whiten consistently."""
        with _fp32_guard(z_wht_pred.device):
            z_in = z_wht_pred.float()
            pre_proj_wht_rms = z_in.pow(2).mean(dim=-1).sqrt()

            # Step 1 (#036 Item 4): Restore whitened unit RMS FIRST so shrunk cavity vectors
            # never let dimensions with g_std < 1.0 be drowned out by g_mean during unwhitening.
            z_wht_on_shell = self.phys_radius * F.normalize(z_in, p=2, dim=-1, eps=1e-6)

            # Step 2 (#039): Unwhiten and project onto exact physical sphere S^{D-1}(sqrt(D))
            # (NEVER divide physical vector by z_out.std()).
            gm = self.g_mean.to(device=z_in.device, dtype=torch.float32)
            gs = self.g_std.to(device=z_in.device, dtype=torch.float32).clamp(min=1e-5)
            z_phys_pre = z_wht_on_shell * gs + gm
            pre_proj_phys_norm = z_phys_pre.norm(p=2, dim=-1)

            z_raw_sphere = self.phys_radius * F.normalize(z_phys_pre, p=2, dim=-1, eps=1e-6)
            z_wht_exact = (z_raw_sphere - gm) / gs

        if return_diagnostics:
            return (
                z_raw_sphere,
                z_wht_exact,
                {
                    "pre_proj_wht_rms": pre_proj_wht_rms,
                    "pre_proj_phys_norm": pre_proj_phys_norm,
                },
            )
        return z_raw_sphere, z_wht_exact


# ---------------------------------------------------------------------------
# 3. Spherical Geodesic Primitives & Anti-Stagnation InfoNCE Loss
# ---------------------------------------------------------------------------


def project_tangent(u_base: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection of `v` onto tangent space $T_{u} S^{D-1}$ (`<u, v_perp> == 0`)."""
    with _fp32_guard(v.device):
        u = F.normalize(u_base.float(), p=2, dim=-1, eps=1e-6)
        vf = v.float()
        v_perp = vf - (vf * u).sum(dim=-1, keepdim=True) * u
        v_perp = v_perp - (v_perp * u).sum(dim=-1, keepdim=True) * u
        return v_perp


def spherical_exp_map(u_base: torch.Tensor, v_tan: torch.Tensor) -> torch.Tensor:
    """Exact Riemannian exponential map $\\exp_u(v_\\perp)$ on $S^{D-1}$ with Taylor-safe small-norm guard."""
    with _fp32_guard(u_base.device):
        u = F.normalize(u_base.float(), p=2, dim=-1, eps=1e-6)
        v_perp = project_tangent(u, v_tan)
        theta = v_perp.norm(p=2, dim=-1, keepdim=True)
        sinc = torch.where(
            theta < 1e-4,
            1.0 - (theta * theta) / 6.0,
            torch.sin(theta) / theta.clamp(min=1e-4),
        )
        out = torch.cos(theta) * u + sinc * v_perp
        return F.normalize(out, p=2, dim=-1, eps=1e-6)


def spherical_log_map(u_base: torch.Tensor, u_target: torch.Tensor) -> torch.Tensor:
    """Exact Riemannian logarithmic map $\\text{Log}_u(w) \\in T_u S^{D-1}$."""
    with _fp32_guard(u_base.device):
        u = F.normalize(u_base.float(), p=2, dim=-1, eps=1e-6)
        w = F.normalize(u_target.float(), p=2, dim=-1, eps=1e-6)
        cos_t = (u * w).sum(dim=-1, keepdim=True).clamp(-0.99999, 0.99999)
        theta = torch.acos(cos_t)
        v_dir = project_tangent(u, w - cos_t * u)
        sin_t = torch.sin(theta)
        inv_sinc = torch.where(
            theta < 1e-4,
            1.0 + (theta * theta) / 6.0,
            theta / sin_t.clamp(min=1e-5),
        )
        return inv_sinc * v_dir


def spherical_tangent_advance(
    u_prev: torch.Tensor,
    raw_dir: torch.Tensor,
    step_angle: torch.Tensor,
    return_tangent: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Advance from `u_prev` on $S^{D-1}$ along orthogonal tangent direction by `step_angle` in `(0.02, pi - 0.02)`."""
    # Bug Fix / GPU-CPU Sync Elimination (#103):
    # (1) Problem: `if bool((v_norm < 1e-5).any()):` forced a per-step GPU->CPU stream sync
    #     inside every `predict_prior` call when `u_prev` was present.
    # (2) Resolution: Compute the deterministic orthogonal roll fallback purely on device and
    #     select via `torch.where(v_norm < 1e-5, fallback_perp, v_perp)` with zero host sync.
    # (3) Caveat: Keep the entire tangent projection and `spherical_exp_map` inside `_fp32_guard`.
    with _fp32_guard(u_prev.device):
        u = F.normalize(u_prev.float(), p=2, dim=-1, eps=1e-6)
        v_perp = project_tangent(u, raw_dir.float())
        v_norm = v_perp.norm(p=2, dim=-1, keepdim=True)
        fallback = torch.cat([-u[..., -1:], u[..., :-1]], dim=-1)
        fallback_perp = project_tangent(u, fallback)
        v_perp = torch.where(v_norm < 1e-5, fallback_perp, v_perp)

        v_hat = F.normalize(v_perp, p=2, dim=-1, eps=1e-6)
        v_hat = F.normalize(project_tangent(u, v_hat), p=2, dim=-1, eps=1e-6)

        theta = step_angle.float()
        if theta.ndim == u.ndim - 1:
            theta = theta.unsqueeze(-1)
        theta = theta.clamp(0.02, math.pi - 0.02)
        v_tan = theta * v_hat
        u_next = spherical_exp_map(u, v_tan)
        if return_tangent:
            return u_next, v_tan
        return u_next


class AntiStagnationInfoNCELossV5(nn.Module):
    """Cross-doc InfoNCE + explicit preceding same-doc beat hard negatives + `#076`-safe progression margin."""

    def __init__(
        self,
        temperature: float = 0.07,
        hard_neg_boost: float = 0.15,
        progression_margin: float = 0.04,
        progression_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.hard_neg_boost = float(hard_neg_boost)
        self.progression_margin = float(progression_margin)
        self.progression_weight = float(progression_weight)

    def forward(
        self,
        u_pred: torch.Tensor,
        u_true: torch.Tensor,
        u_hist: Optional[torch.Tensor] = None,
        hist_mask: Optional[torch.Tensor] = None,
        u_prev: Optional[torch.Tensor] = None,
        return_details: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        with _fp32_guard(u_pred.device):
            bsz = u_pred.size(0)
            device = u_pred.device
            if bsz == 0:
                zero = torch.zeros((), device=device, dtype=torch.float32)
                return (zero, {"loss_nce": 0.0, "loss_prog": 0.0}) if return_details else zero

            tau = max(self.temperature, 1e-3)
            u_hat = F.normalize(u_pred.float(), p=2, dim=-1, eps=1e-6)
            u_gt = F.normalize(u_true.float(), p=2, dim=-1, eps=1e-6)

            logits_batch = torch.matmul(u_hat, u_gt.transpose(0, 1)) / tau
            # Mask accidental duplicate targets across distinct batch rows using float("-inf")
            gt_sim = torch.matmul(u_gt, u_gt.transpose(0, 1))
            eye_b = torch.eye(bsz, device=device, dtype=torch.bool)
            dup_mask = (gt_sim > 0.9995) & (~eye_b)
            logits_batch = logits_batch.masked_fill(dup_mask, float("-inf"))

            if u_hist is not None and u_hist.size(1) > 0:
                u_h = F.normalize(u_hist.float(), p=2, dim=-1, eps=1e-6)
                if hist_mask is None:
                    h_mask = u_hist.float().abs().sum(dim=-1) > 1e-6
                else:
                    h_mask = (
                        hist_mask.to(device=device)
                        if hist_mask.dtype == torch.bool
                        else (hist_mask.to(device=device) > 0.5)
                    )
                # Exclude degenerate history entries that are literally identical to u_gt
                hist_gt_cos = torch.bmm(u_h, u_gt.unsqueeze(-1)).squeeze(-1)
                h_mask = h_mask & (hist_gt_cos < 0.9995)

                sim_hist = torch.bmm(u_h, u_hat.unsqueeze(-1)).squeeze(-1)
                logits_hist = (sim_hist + self.hard_neg_boost) / tau
                logits_hist = logits_hist.masked_fill(~h_mask, float("-inf"))
                all_logits = torch.cat([logits_batch, logits_hist], dim=-1)
            else:
                all_logits = logits_batch

            targets = torch.arange(bsz, device=device, dtype=torch.long)
            loss_nce = F.cross_entropy(all_logits, targets)

            # Soft relative progression margin (#076-safe: never forces negative cosine)
            u_prev_cand: Optional[torch.Tensor] = None
            prev_valid: Optional[torch.Tensor] = None
            if u_prev is not None:
                prev_valid = u_prev.float().norm(p=2, dim=-1) > 1e-4
                u_prev_cand = F.normalize(u_prev.float(), p=2, dim=-1, eps=1e-6)
            elif u_hist is not None and u_hist.size(1) > 0:
                if hist_mask is None:
                    hm = u_hist.float().abs().sum(dim=-1) > 1e-6
                else:
                    hm = (
                        hist_mask.to(device=device)
                        if hist_mask.dtype == torch.bool
                        else (hist_mask.to(device=device) > 0.5)
                    )
                prev_valid = hm.any(dim=-1)
                # Pick last valid history slot per row
                idx_grid = torch.arange(u_hist.size(1), device=device).unsqueeze(0).expand(bsz, -1)
                last_idx = torch.where(hm, idx_grid, torch.zeros_like(idx_grid)).max(dim=-1).values
                gathered = u_hist.gather(
                    1, last_idx.view(bsz, 1, 1).expand(bsz, 1, u_hist.size(-1))
                ).squeeze(1)
                u_prev_cand = F.normalize(gathered.float(), p=2, dim=-1, eps=1e-6)

            # Bug Fix / Sync-Free Progression Margin (#103):
            # (1) Problem: `bool(prev_valid.any())` and `bool(eff_mask.any())` caused 2 GPU->CPU
            #     synchronizations on every macro sentence and micro beat step.
            # (2) Resolution: Compute masked hinge sum divided by `eff_mask.float().sum().clamp(min=1.0)`
            #     entirely on device (exact 0.0 when `eff_mask` is all-False, exact mean otherwise).
            # (3) Caveat: Keep `torch.where(eff_mask, hinge, 0.0)` so masked rows receive zero grad.
            if u_prev_cand is not None and prev_valid is not None:
                cos_hat_prev = (u_hat * u_prev_cand).sum(dim=-1)
                cos_gt_prev = (u_gt * u_prev_cand).sum(dim=-1).detach()
                not_ident = cos_gt_prev < 0.999
                eff_mask = prev_valid & not_ident
                hinge = torch.where(
                    eff_mask,
                    F.relu(cos_hat_prev - cos_gt_prev + self.progression_margin),
                    torch.zeros_like(cos_hat_prev),
                )
                eff_f = eff_mask.float()
                loss_prog = hinge.sum() / eff_f.sum().clamp(min=1.0)
            else:
                loss_prog = torch.zeros((), device=device, dtype=torch.float32)

            total = loss_nce + self.progression_weight * loss_prog
            if return_details:
                return total, {
                    "loss_nce": float(loss_nce.detach().item()),
                    "loss_prog": float(loss_prog.detach().item()),
                }
            return total


# ---------------------------------------------------------------------------
# 4. Shared Flow Backbone & Four Controlled Generative Heads (Experiment 3)
# ---------------------------------------------------------------------------


class AdaLNFlowResBlockV5(nn.Module):
    """AdaLN-modulated residual MLP block for 1024-D latent velocity fields."""

    def __init__(self, hidden_dim: int = 512, mlp_ratio: int = 2) -> None:
        super().__init__()
        inner = int(hidden_dim) * int(mlp_ratio)
        self.norm = MPSafeLayerNorm(hidden_dim, elementwise_affine=False)
        self.ada_mod = nn.Linear(hidden_dim, 3 * hidden_dim)
        nn.init.zeros_(self.ada_mod.weight)
        nn.init.zeros_(self.ada_mod.bias)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, inner),
            nn.SiLU(),
            nn.Linear(inner, hidden_dim),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)

    # Bug Fix / 100k BF16 AdaLN Stability Hardening (#101, applying #098 Lesson 1):
    # (1) Problem: Unbounded linear AdaLN `scale` and `0.25 + tanh(gate)` (which can flip
    #     negative down to `-0.75`), combined with unnormalized `c_ada`, can destabilize
    #     stacked 4-layer velocity fields past ~20k steps in 100k BF16 runs.
    # (2) Resolution: Bound `scale = 0.5 * tanh(raw_scale)` (`0.0` at zero-init, effective
    #     multiplier `1.0 + scale` in `[0.5, 1.5]`), bound `gate = 0.25 + 0.75 * sigmoid(raw_gate)`
    #     (`0.625` at zero-init, strictly positive in `(0.25, 1.0)`), and normalize `c_ada`
    #     via `self.c_out_norm = MPSafeLayerNorm(self.hidden_dim)` in `_SharedVelocityFieldV5`.
    # (3) Caveat: Keep zero-init on `ada_mod` so residual blocks start well-conditioned.
    def compute_modulation(
        self, c_ada: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_shift, raw_scale, raw_gate = self.ada_mod(c_ada).chunk(3, dim=-1)
        scale = 0.5 * torch.tanh(raw_scale)
        gate = 0.25 + 0.75 * torch.sigmoid(raw_gate)
        return raw_shift, scale, gate

    def forward(self, h: torch.Tensor, c_ada: torch.Tensor) -> torch.Tensor:
        raw_shift, scale, gate = self.compute_modulation(c_ada)
        h_mod = self.norm(h) * (1.0 + scale) + raw_shift
        return h + gate * self.mlp(h_mod)


class _SharedVelocityFieldV5(nn.Module):
    """Parameter-matched velocity network `v_theta(x, tau, cond, u_prev, u_macro)` across all 4 arms."""

    def __init__(
        self,
        d_z: int = 1024,
        cond_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)

        self.x_in = nn.Linear(self.d_z, self.hidden_dim)
        self.t_embed = TimestepEmbedder(self.hidden_dim)
        self.cond_in = nn.Linear(self.cond_dim, self.hidden_dim)
        self.prev_in = nn.Linear(self.d_z, self.hidden_dim, bias=False)
        self.macro_in = nn.Linear(self.d_z, self.hidden_dim, bias=False)
        self.c_fuse = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.c_out_norm = MPSafeLayerNorm(self.hidden_dim)
        self.blocks = nn.ModuleList(
            [AdaLNFlowResBlockV5(self.hidden_dim, mlp_ratio=2) for _ in range(num_layers)]
        )
        self.final_norm = MPSafeLayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.d_z)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        cond: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        extra_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Bug Fix / BF16 Tensor-Core Precision Boundary (#103):
        # (1) Problem: Outer `_fp32_guard` and unconditional `.float()` casts forced the 4-layer
        #     AdaLN MLP velocity field into 30-TFLOPS FP32 instead of 121-TFLOPS BF16 Tensor Cores.
        # (2) Resolution: Allow all Linear/AdaLN projections inside `_SharedVelocityFieldV5` to
        #     execute under the caller's active `autocast` context via `_cast_for_mod`, promoting
        #     only the final output velocity `.float()` before Riemannian tangent projection.
        # (3) Caveat: `AdaLNFlowResBlockV5` uses bounded `0.5*tanh` scale and `0.25+0.75*sigmoid`
        #     gate + `c_out_norm` (`#098/#101`), making BF16 GEMMs numerically rock-solid.
        ref_w = self.x_in.weight
        n = x_tau.size(0)
        t_vec = tau.reshape(n) if tau.numel() == n else tau.reshape(1).expand(n)
        c = self.cond_in(_cast_for_mod(cond, ref_w)) + self.t_embed(t_vec)
        if u_prev is not None:
            c = c + self.prev_in(_cast_for_mod(u_prev, ref_w))
        if u_macro is not None:
            c = c + self.macro_in(_cast_for_mod(u_macro, ref_w))
        if extra_cond is not None:
            c = c + extra_cond.to(dtype=c.dtype)
        c_ada = self.c_out_norm(self.c_fuse(c))

        h = self.x_in(_cast_for_mod(x_tau, ref_w)) + c_ada
        for blk in self.blocks:
            h = blk(h, c_ada)
        return self.out_proj(self.final_norm(h)).float()


class NaiveLinearCFMHeadV5(nn.Module):
    """Arm 0 Control: Isotropic 1024-D Gaussian linear-bridge Conditional Flow Matching."""

    def __init__(
        self,
        d_z: int = 1024,
        cond_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.cond_dim = int(cond_dim)
        self.vel_net = _SharedVelocityFieldV5(d_z, cond_dim, hidden_dim, num_layers)

    def compute_loss(
        self,
        z1_wht: torch.Tensor,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        _ = whitener
        with _fp32_guard(z1_wht.device):
            z1 = z1_wht.float()
            bsz = z1.size(0)
            z0 = torch.randn_like(z1)
            tau = torch.rand(bsz, device=z1.device, dtype=torch.float32)
            z_tau = (1.0 - tau.unsqueeze(-1)) * z0 + tau.unsqueeze(-1) * z1
            v_target = z1 - z0
            v_pred = self.vel_net(z_tau, tau, cond, u_prev=u_prev, u_macro=u_macro)
            loss = F.mse_loss(v_pred, v_target)
            return loss, {"loss_total": float(loss.detach().item()), "loss_cfm": float(loss.detach().item())}

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        steps: int = 8,
        num_candidates: int = 4,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        with _fp32_guard(cond.device):
            bsz = cond.size(0)
            k = max(1, int(num_candidates))
            device = cond.device
            if deterministic:
                x = torch.zeros((k * bsz, self.d_z), device=device, dtype=torch.float32)
            else:
                x = torch.randn((k * bsz, self.d_z), device=device, dtype=torch.float32, generator=generator)

            cond_k = cond.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            prev_k = (
                u_prev.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
                if u_prev is not None
                else None
            )
            macro_k = (
                u_macro.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
                if u_macro is not None
                else None
            )

            n_steps = max(1, int(steps))
            dt = 1.0 / float(n_steps)
            for m in range(n_steps):
                tau = torch.full((k * bsz,), float(m) * dt, device=device, dtype=torch.float32)
                v = self.vel_net(x, tau, cond_k, u_prev=prev_k, u_macro=macro_k)
                x = x + dt * v

            x_k = x.view(k, bsz, self.d_z).transpose(0, 1).contiguous()  # (B, K, D)
            z_wht_top1 = x_k[:, 0, :]
            z_raw_top1, z_wht_exact, diag = whitener.to_left_brain_pair(
                z_wht_top1, return_diagnostics=True
            )
            cand_raw, cand_wht = whitener.to_left_brain_pair(x_k.reshape(bsz * k, self.d_z))
            return {
                "z_wht_pred": z_wht_top1,
                "u_pred": F.normalize(z_wht_top1, p=2, dim=-1, eps=1e-6),
                "z_raw_sphere": z_raw_top1,
                "z_wht_exact": z_wht_exact,
                "pre_proj_wht_rms": diag["pre_proj_wht_rms"],
                "pre_proj_phys_norm": diag["pre_proj_phys_norm"],
                "candidates_z_raw": cand_raw.view(bsz, k, self.d_z),
                "candidates_u_wht": F.normalize(cand_wht.view(bsz, k, self.d_z), p=2, dim=-1, eps=1e-6),
            }


class SphericalGeodesicFlowHeadV5(nn.Module):
    """Arm 1: On-policy Riemannian geodesic flow directly on $S^{1023}$ (`pre_proj_wht_rms == 1.0`)."""

    def __init__(
        self,
        d_z: int = 1024,
        cond_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 3,
        train_ode_steps: int = 4,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.cond_dim = int(cond_dim)
        self.train_ode_steps = max(1, int(train_ode_steps))

        self.prior_in = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim),
            nn.Linear(self.cond_dim, hidden_dim),
            nn.SiLU(),
        )
        self.prev_gate_proj = nn.Linear(self.d_z, hidden_dim, bias=False)
        self.macro_gate_proj = nn.Linear(self.d_z, hidden_dim, bias=False)
        self.mu_head = nn.Linear(hidden_dim, self.d_z)
        self.sigma_head = nn.Linear(hidden_dim, 1)
        self.vel_net = _SharedVelocityFieldV5(d_z, cond_dim, hidden_dim, num_layers)

    def predict_prior(
        self,
        cond: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with _fp32_guard(cond.device):
            h = self.prior_in(cond.float())
            if u_prev is not None:
                h = h + F.silu(self.prev_gate_proj(u_prev.float()))
            if u_macro is not None:
                h = h + F.silu(self.macro_gate_proj(u_macro.float()))
            mu_u = F.normalize(self.mu_head(h).float(), p=2, dim=-1, eps=1e-6)
            sigma_tan = 0.08 + (0.45 - 0.08) * torch.sigmoid(self.sigma_head(h).float())
            return mu_u, sigma_tan

    def _sample_u0(
        self,
        mu_u: torch.Tensor,
        sigma_tan: torch.Tensor,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if deterministic:
            return mu_u
        eps = torch.randn(
            mu_u.shape, device=mu_u.device, dtype=torch.float32, generator=generator
        ) / math.sqrt(float(self.d_z))
        eps_perp = project_tangent(mu_u, eps)
        return spherical_exp_map(mu_u, sigma_tan * eps_perp)

    def velocity_tangent(
        self,
        u_cur: torch.Tensor,
        tau: torch.Tensor,
        cond: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raw_v = self.vel_net(u_cur, tau, cond, u_prev=u_prev, u_macro=u_macro)
        return project_tangent(u_cur, raw_v)

    def compute_loss(
        self,
        z1_wht: torch.Tensor,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        _ = whitener
        with _fp32_guard(z1_wht.device):
            u1 = F.normalize(z1_wht.float(), p=2, dim=-1, eps=1e-6)
            mu_u, sigma_tan = self.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)

            d_tan = spherical_log_map(mu_u.detach(), u1).norm(p=2, dim=-1, keepdim=True)
            loss_prior_dir = (1.0 - (mu_u * u1).sum(dim=-1)).mean()
            loss_prior_cone = (0.5 * (d_tan / sigma_tan).pow(2) + torch.log(sigma_tan)).mean()
            loss_prior = loss_prior_dir + 0.20 * loss_prior_cone

            # On-policy geodesic unroll (#036 compliant: ZERO tau * u1 linear bridge!)
            u_cur = self._sample_u0(mu_u.detach(), sigma_tan.detach(), deterministic=False)
            m_steps = self.train_ode_steps
            dt = 1.0 / float(m_steps)
            vel_losses: List[torch.Tensor] = []
            for m in range(m_steps):
                tau_m = float(m) * dt
                tau_t = torch.full((u1.size(0),), tau_m, device=u1.device, dtype=torch.float32)
                v_pred = self.velocity_tangent(u_cur, tau_t, cond, u_prev=u_prev, u_macro=u_macro)
                v_target = spherical_log_map(u_cur.detach(), u1) / max(1.0 - tau_m, 0.10)
                vel_losses.append((v_pred - v_target).pow(2).sum(dim=-1).mean())
                u_cur = spherical_exp_map(u_cur, dt * v_pred)

            loss_vel = torch.stack(vel_losses).mean()
            cos_end = (u_cur * u1).sum(dim=-1).clamp(-0.99999, 0.99999)
            loss_geo_end = torch.acos(cos_end).mean() + (1.0 - cos_end).mean()
            total = loss_prior + 0.35 * loss_vel + 0.85 * loss_geo_end
            return total, {
                "loss_total": float(total.detach().item()),
                "loss_prior": float(loss_prior.detach().item()),
                "loss_vel": float(loss_vel.detach().item()),
                "loss_geo_end": float(loss_geo_end.detach().item()),
            }

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        steps: int = 8,
        num_candidates: int = 4,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        with _fp32_guard(cond.device):
            bsz = cond.size(0)
            k = max(1, int(num_candidates))
            device = cond.device
            mu_u, sigma_tan = self.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)

            mu_k = mu_u.unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            sig_k = sigma_tan.unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            u_cur = self._sample_u0(mu_k, sig_k, deterministic=deterministic, generator=generator)

            cond_k = cond.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            prev_k = (
                u_prev.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
                if u_prev is not None
                else None
            )
            macro_k = (
                u_macro.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
                if u_macro is not None
                else None
            )

            n_steps = max(1, int(steps))
            dt = 1.0 / float(n_steps)
            for m in range(n_steps):
                tau = torch.full((k * bsz,), float(m) * dt, device=device, dtype=torch.float32)
                v = self.velocity_tangent(u_cur, tau, cond_k, u_prev=prev_k, u_macro=macro_k)
                u_cur = spherical_exp_map(u_cur, dt * v)

            u_k = F.normalize(u_cur.view(k, bsz, self.d_z).transpose(0, 1), p=2, dim=-1, eps=1e-6)
            u_top1 = u_k[:, 0, :]
            # Unit vector u_top1 scaled by sqrt(D) lives on whitened RMS === 1.0000 shell
            z_wht_shell = whitener.unit_to_wht_shell(u_top1)
            z_raw_top1, z_wht_exact, diag = whitener.to_left_brain_pair(
                z_wht_shell, return_diagnostics=True
            )
            cand_raw, cand_wht = whitener.to_left_brain_pair(
                whitener.unit_to_wht_shell(u_k.reshape(bsz * k, self.d_z))
            )
            return {
                "z_wht_pred": z_wht_shell,
                "u_pred": u_top1,
                "z_raw_sphere": z_raw_top1,
                "z_wht_exact": z_wht_exact,
                "pre_proj_wht_rms": diag["pre_proj_wht_rms"],
                "pre_proj_phys_norm": diag["pre_proj_phys_norm"],
                "candidates_z_raw": cand_raw.view(bsz, k, self.d_z),
                "candidates_u_wht": F.normalize(cand_wht.view(bsz, k, self.d_z), p=2, dim=-1, eps=1e-6),
            }


class PrincipalSubspaceResidualFlowHeadV5(nn.Module):
    """Arm 2: Principal-128 Subspace Prior + On-Policy Residual Velocity + `#038` Polar Decoupling."""

    def __init__(
        self,
        d_z: int = 1024,
        cond_dim: int = 512,
        hidden_dim: int = 512,
        principal_rank: int = 128,
        num_layers: int = 3,
        train_ode_steps: int = 4,
        prior_noise_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.cond_dim = int(cond_dim)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.train_ode_steps = max(1, int(train_ode_steps))
        self.prior_noise_scale = float(prior_noise_scale)

        self.prior_in = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim),
            nn.Linear(self.cond_dim, hidden_dim),
            nn.SiLU(),
        )
        self.prev_gate_proj = nn.Linear(self.d_z, hidden_dim, bias=False)
        self.macro_gate_proj = nn.Linear(self.d_z, hidden_dim, bias=False)
        self.mu_dir_head = nn.Linear(hidden_dim, self.d_z)
        self.mu_rms_head = nn.Linear(hidden_dim, 1)
        self.sigma_128_head = nn.Linear(hidden_dim, self.principal_rank)
        self.vel_net = _SharedVelocityFieldV5(d_z, cond_dim, hidden_dim, num_layers)

    def predict_prior(
        self,
        cond: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with _fp32_guard(cond.device):
            h = self.prior_in(cond.float())
            if u_prev is not None:
                h = h + F.silu(self.prev_gate_proj(u_prev.float()))
            if u_macro is not None:
                h = h + F.silu(self.macro_gate_proj(u_macro.float()))
            u_dir = F.normalize(self.mu_dir_head(h).float(), p=2, dim=-1, eps=1e-6)
            rms = 0.70 + 0.50 * torch.sigmoid(self.mu_rms_head(h).float())
            mu = math.sqrt(float(self.d_z)) * rms * u_dir
            sigma_128 = 0.10 + 1.25 * torch.sigmoid(self.sigma_128_head(h).float())
            return mu, sigma_128

    def sample_prior(
        self,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample `z_0 = mu + s_prior * ((sigma_128 * eps_128) @ V_128^T)` with ZERO 896-D tail noise."""
        with _fp32_guard(cond.device):
            mu, sigma_128 = self.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)
            if deterministic:
                noise_1024 = torch.zeros_like(mu)
            else:
                eps_128 = torch.randn(
                    sigma_128.shape,
                    device=cond.device,
                    dtype=torch.float32,
                    generator=generator,
                )
                sub_coords = self.prior_noise_scale * (sigma_128 * eps_128)
                noise_1024 = whitener.lift_principal(sub_coords)
            return mu + noise_1024, mu, sigma_128

    def compute_loss(
        self,
        z1_wht: torch.Tensor,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with _fp32_guard(z1_wht.device):
            z1 = z1_wht.float()
            mu, sigma_128 = self.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)

            # Polar prior supervision + 128-D subspace heteroscedastic NLL
            mu_rms = mu.pow(2).mean(dim=-1).sqrt()
            z1_rms = z1.pow(2).mean(dim=-1).sqrt().detach()
            loss_prior_polar = (
                1.0 - F.cosine_similarity(mu, z1, dim=-1, eps=1e-6).mean()
                + 0.5 * F.mse_loss(mu_rms, z1_rms)
            )
            diff_128 = whitener.project_principal(z1 - mu.detach())
            loss_prior_nll = (
                0.5 * (diff_128 / sigma_128).pow(2) + torch.log(sigma_128)
            ).mean()
            loss_prior = loss_prior_polar + 0.15 * loss_prior_nll

            # On-policy Euler unroll (#036: zero linear bridge!)
            eps_128 = torch.randn_like(sigma_128)
            x_cur = mu.detach() + whitener.lift_principal(
                self.prior_noise_scale * sigma_128.detach() * eps_128
            )
            m_steps = self.train_ode_steps
            dt = 1.0 / float(m_steps)
            vel_losses: List[torch.Tensor] = []
            for m in range(m_steps):
                tau_m = float(m) * dt
                tau_t = torch.full((z1.size(0),), tau_m, device=z1.device, dtype=torch.float32)
                v_pred = self.vel_net(x_cur, tau_t, cond, u_prev=u_prev, u_macro=u_macro)
                v_target = (z1 - x_cur.detach()) / max(1.0 - tau_m, 0.10)
                vel_losses.append(F.mse_loss(v_pred, v_target))
                x_cur = x_cur + dt * v_pred

            loss_vel = torch.stack(vel_losses).mean()
            # #038 Polar Radial-Angular Decoupling at endpoint x^{(M)}
            end_rms = x_cur.pow(2).mean(dim=-1).sqrt()
            norm_loss = F.mse_loss(end_rms, z1_rms)
            dir_loss = (1.0 - F.cosine_similarity(x_cur, z1, dim=-1, eps=1e-6)).mean()

            total = loss_prior + 0.45 * loss_vel + 1.0 * dir_loss + 0.50 * norm_loss
            return total, {
                "loss_total": float(total.detach().item()),
                "loss_prior": float(loss_prior.detach().item()),
                "loss_vel": float(loss_vel.detach().item()),
                "loss_dir": float(dir_loss.detach().item()),
                "loss_norm": float(norm_loss.detach().item()),
            }

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        steps: int = 8,
        num_candidates: int = 4,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        with _fp32_guard(cond.device):
            bsz = cond.size(0)
            k = max(1, int(num_candidates))
            device = cond.device
            mu, sigma_128 = self.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)

            mu_k = mu.unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            sig_k = sigma_128.unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            if deterministic:
                x = mu_k.clone()
            else:
                eps_k = torch.randn(
                    sig_k.shape, device=device, dtype=torch.float32, generator=generator
                )
                x = mu_k + whitener.lift_principal(self.prior_noise_scale * sig_k * eps_k)

            cond_k = cond.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            prev_k = (
                u_prev.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
                if u_prev is not None
                else None
            )
            macro_k = (
                u_macro.float().unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
                if u_macro is not None
                else None
            )

            n_steps = max(1, int(steps))
            dt = 1.0 / float(n_steps)
            for m in range(n_steps):
                tau = torch.full((k * bsz,), float(m) * dt, device=device, dtype=torch.float32)
                v = self.vel_net(x, tau, cond_k, u_prev=prev_k, u_macro=macro_k)
                x = x + dt * v

            x_k = x.view(k, bsz, self.d_z).transpose(0, 1).contiguous()
            z_wht_top1 = x_k[:, 0, :]
            z_raw_top1, z_wht_exact, diag = whitener.to_left_brain_pair(
                z_wht_top1, return_diagnostics=True
            )
            cand_raw, cand_wht = whitener.to_left_brain_pair(x_k.reshape(bsz * k, self.d_z))
            return {
                "z_wht_pred": z_wht_top1,
                "u_pred": F.normalize(z_wht_top1, p=2, dim=-1, eps=1e-6),
                "z_raw_sphere": z_raw_top1,
                "z_wht_exact": z_wht_exact,
                "pre_proj_wht_rms": diag["pre_proj_wht_rms"],
                "pre_proj_phys_norm": diag["pre_proj_phys_norm"],
                "candidates_z_raw": cand_raw.view(bsz, k, self.d_z),
                "candidates_u_wht": F.normalize(cand_wht.view(bsz, k, self.d_z), p=2, dim=-1, eps=1e-6),
            }


class ProgressionEnergyScorerV5(nn.Module):
    """Contrastive bilinear + geometric progression scorer ranking `K=4` candidates on $S^{1023}$."""

    def __init__(self, d_z: int = 1024, cond_dim: int = 512, d_energy: int = 256) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.cond_dim = int(cond_dim)
        self.d_energy = int(d_energy)

        self.ctx_proj = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim),
            nn.Linear(self.cond_dim, self.d_energy),
            nn.SiLU(),
            nn.Linear(self.d_energy, self.d_energy),
        )
        self.macro_proj = nn.Linear(self.d_z, self.d_energy, bias=False)
        self.prev_proj = nn.Linear(self.d_z, self.d_energy, bias=False)
        self.cand_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_z),
            nn.Linear(self.d_z, self.d_energy),
            nn.SiLU(),
            nn.Linear(self.d_energy, self.d_energy),
        )
        # 5 explicit geometric features: [bilinear, cos_mu, cos_macro, cos_prev, principal_ratio]
        self.geom_head = nn.Sequential(
            nn.Linear(5, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        u_cands: torch.Tensor,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        mu_u: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        u_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score candidate unit vectors `u_cands: (B, K, D)` (or `(B, D)`), returning `(B, K)` (or `(B,)`)."""
        squeeze_k = u_cands.ndim == 2
        if squeeze_k:
            u_cands = u_cands.unsqueeze(1)
        bsz, k, _ = u_cands.shape

        with _fp32_guard(u_cands.device):
            u_c = F.normalize(u_cands.float(), p=2, dim=-1, eps=1e-6)

        ctx_ref_w = self.ctx_proj[1].weight
        h_ctx = self.ctx_proj(_cast_for_mod(cond, ctx_ref_w))
        if u_macro is not None:
            h_ctx = h_ctx + self.macro_proj(_cast_for_mod(u_macro, self.macro_proj.weight))
        if u_prev is not None:
            h_ctx = h_ctx + self.prev_proj(_cast_for_mod(u_prev, self.prev_proj.weight))

        cand_ref_w = self.cand_proj[1].weight
        h_cand_raw = self.cand_proj(
            _cast_for_mod(u_c.reshape(bsz * k, self.d_z), cand_ref_w)
        ).view(bsz, k, self.d_energy)

        with _fp32_guard(u_cands.device):
            h_ctx_u = F.normalize(h_ctx.float(), p=2, dim=-1, eps=1e-6).unsqueeze(1)  # (B, 1, d_e)
            h_cand = F.normalize(h_cand_raw.float(), p=2, dim=-1, eps=1e-6)
            bilin = (h_cand * h_ctx_u).sum(dim=-1, keepdim=True) * 4.0

            if mu_u is not None:
                mu_n = F.normalize(mu_u.float(), p=2, dim=-1, eps=1e-6).unsqueeze(1)
                cos_mu = (u_c * mu_n).sum(dim=-1, keepdim=True)
            else:
                cos_mu = torch.zeros((bsz, k, 1), device=u_c.device, dtype=torch.float32)

            if u_macro is not None:
                mac_n = F.normalize(u_macro.float(), p=2, dim=-1, eps=1e-6).unsqueeze(1)
                cos_macro = (u_c * mac_n).sum(dim=-1, keepdim=True)
            else:
                cos_macro = torch.zeros((bsz, k, 1), device=u_c.device, dtype=torch.float32)

            if u_prev is not None:
                prv_n = F.normalize(u_prev.float(), p=2, dim=-1, eps=1e-6).unsqueeze(1)
                cos_prev = (u_c * prv_n).sum(dim=-1, keepdim=True)
            else:
                cos_prev = torch.zeros((bsz, k, 1), device=u_c.device, dtype=torch.float32)

            sub_c = whitener.project_principal(u_c.reshape(bsz * k, self.d_z)).view(bsz, k, -1)
            principal_ratio = sub_c.pow(2).sum(dim=-1, keepdim=True)

            feats = torch.cat([bilin, cos_mu, cos_macro, cos_prev, principal_ratio], dim=-1)
            scores = bilin.squeeze(-1) + self.geom_head(feats).squeeze(-1)
            return scores.squeeze(1) if squeeze_k else scores


class ModeQuerySubspaceGeodesicHeadV5(nn.Module):
    """Arm 3 Unified Winner: $S^{1023}$ Geodesic Flow + Principal-128 Cone + $K=4$ Mode Queries + Energy Scorer."""

    def __init__(
        self,
        d_z: int = 1024,
        cond_dim: int = 512,
        hidden_dim: int = 512,
        principal_rank: int = 128,
        num_modes: int = 4,
        num_layers: int = 3,
        train_ode_steps: int = 4,
        prior_noise_scale: float = 0.85,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.num_modes = max(1, int(num_modes))
        self.train_ode_steps = max(1, int(train_ode_steps))
        self.prior_noise_scale = float(prior_noise_scale)

        # Tangent-progression & direct anchor predictor
        self.prior_in = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim),
            nn.Linear(self.cond_dim, hidden_dim),
            nn.SiLU(),
        )
        self.prev_gate_proj = nn.Linear(self.d_z, hidden_dim, bias=False)
        self.macro_gate_proj = nn.Linear(self.d_z, hidden_dim, bias=False)
        self.direct_mu_head = nn.Linear(hidden_dim, self.d_z)
        self.tangent_dir_head = nn.Linear(hidden_dim, self.d_z)
        self.step_angle_head = nn.Linear(hidden_dim, 1)
        self.sigma_128_head = nn.Linear(hidden_dim, self.principal_rank)

        # K=4 orthogonal mode queries in Principal-128 subspace
        q_dim = max(self.principal_rank, self.num_modes)
        q_mat, _ = torch.linalg.qr(torch.randn(q_dim, q_dim, dtype=torch.float32))
        q_init = q_mat[: self.num_modes, : self.principal_rank].contiguous() * 0.22
        self.mode_queries = nn.Parameter(q_init)
        self.mode_to_vel_cond = nn.Linear(self.principal_rank, hidden_dim)
        nn.init.normal_(self.mode_to_vel_cond.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.mode_to_vel_cond.bias)

        self.vel_net = _SharedVelocityFieldV5(d_z, cond_dim, hidden_dim, num_layers)
        self.energy_scorer = ProgressionEnergyScorerV5(d_z=d_z, cond_dim=cond_dim)
        self.register_buffer(
            "branch_load_ema",
            torch.full((self.num_modes,), 1.0 / float(self.num_modes), dtype=torch.float32),
            persistent=True,
        )

    def predict_prior(
        self,
        cond: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Bug Fix / BF16 Tensor-Core Precision Split in Prior Head (#103):
        # (1) Problem: Wrapping all `prior_in`, `prev_gate_proj`, `macro_gate_proj`, and 1024-D
        #     `direct_mu_head`/`tangent_dir_head` Linear projections inside `_fp32_guard` disabled
        #     BF16 Tensor Cores even when called inside an active `autocast` block.
        # (2) Resolution: Execute Linear/MLP projections in the caller's active `autocast` context,
        #     then immediately switch into `_fp32_guard` for `F.normalize`, `spherical_tangent_advance`,
        #     and `sigma_128` cone scaling.
        # (3) Caveat: Always return `(mu_u, sigma_128)` as FP32 unit-sphere / subspace-std tensors.
        ref_w = self.direct_mu_head.weight
        h = self.prior_in(_cast_for_mod(cond, ref_w))
        if u_prev is not None:
            h = h + F.silu(self.prev_gate_proj(_cast_for_mod(u_prev, self.prev_gate_proj.weight)))
        if u_macro is not None:
            h = h + F.silu(self.macro_gate_proj(_cast_for_mod(u_macro, self.macro_gate_proj.weight)))

        raw_direct_mu = self.direct_mu_head(h)
        raw_sigma_128 = self.sigma_128_head(h)
        if u_prev is not None:
            raw_step_angle = self.step_angle_head(h)
            raw_tan_dir = self.tangent_dir_head(h)
        else:
            raw_step_angle = None
            raw_tan_dir = None

        with _fp32_guard(cond.device):
            mu_direct = F.normalize(raw_direct_mu.float(), p=2, dim=-1, eps=1e-6)
            if u_prev is not None and raw_step_angle is not None and raw_tan_dir is not None:
                u_prev_f = u_prev.float()
                prev_valid = u_prev_f.norm(p=2, dim=-1, keepdim=True) > 1e-4
                step_angle = 0.08 + (math.pi * 0.72) * torch.sigmoid(raw_step_angle.float())
                mu_tan = spherical_tangent_advance(u_prev_f, raw_tan_dir.float(), step_angle)
                mu_u = torch.where(
                    prev_valid,
                    F.normalize(0.65 * mu_tan + 0.35 * mu_direct, dim=-1, eps=1e-6),
                    mu_direct,
                )
            else:
                mu_u = mu_direct

            # Per-axis std in Principal-128 scaled by 1/sqrt(r) so total cone angle is ~0.10..0.38 rad
            inv_sqrt_r = 1.0 / math.sqrt(float(max(self.principal_rank, 1)))
            sigma_128 = (0.08 + 0.30 * torch.sigmoid(raw_sigma_128.float())) * inv_sqrt_r
            return mu_u, sigma_128

    def _build_k_initial_points(
        self,
        mu_u: torch.Tensor,
        sigma_128: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Construct `u_0: (K, B, D)` on $S^{1023}$ strictly via Principal-128 subspace + mode queries."""
        with _fp32_guard(mu_u.device):
            mu_f = mu_u.float()
            sig_f = sigma_128.float()
            bsz = mu_f.size(0)
            k = self.num_modes
            q_k = self.mode_queries.float().unsqueeze(1).expand(k, bsz, self.principal_rank)
            if deterministic or self.prior_noise_scale == 0.0:
                sub_k = q_k
            else:
                eps_k = torch.randn(
                    (k, bsz, self.principal_rank),
                    device=mu_f.device,
                    dtype=torch.float32,
                    generator=generator,
                )
                sub_k = q_k + self.prior_noise_scale * sig_f.unsqueeze(0) * eps_k

            lifted = whitener.lift_principal(sub_k.reshape(k * bsz, self.principal_rank))
            mu_rep = mu_f.unsqueeze(0).expand(k, bsz, self.d_z).reshape(k * bsz, self.d_z)
            tan_k = project_tangent(mu_rep, lifted)
            return spherical_exp_map(mu_rep, tan_k).view(k, bsz, self.d_z)

    def _unroll_k_geodesic(
        self,
        u0_k: torch.Tensor,
        cond: torch.Tensor,
        steps: int,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Evolve all `K` branches in parallel across `steps` geodesic steps on $S^{1023}$."""
        k, bsz, _ = u0_k.shape
        device = u0_k.device
        ref_w = self.mode_to_vel_cond.weight
        u_flat = u0_k.float().reshape(k * bsz, self.d_z)
        cond_flat = _cast_for_mod(cond, ref_w).unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
        prev_flat = (
            _cast_for_mod(u_prev, ref_w).unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            if u_prev is not None
            else None
        )
        macro_flat = (
            _cast_for_mod(u_macro, ref_w).unsqueeze(0).expand(k, bsz, -1).reshape(k * bsz, -1)
            if u_macro is not None
            else None
        )
        mode_c = (
            self.mode_to_vel_cond(_cast_for_mod(self.mode_queries, ref_w))
            .unsqueeze(1)
            .expand(k, bsz, self.hidden_dim)
            .reshape(k * bsz, self.hidden_dim)
        )

        n_steps = max(1, int(steps))
        dt = 1.0 / float(n_steps)
        traj_u: List[torch.Tensor] = []
        traj_v: List[torch.Tensor] = []
        for m in range(n_steps):
            tau = torch.full((k * bsz,), float(m) * dt, device=device, dtype=torch.float32)
            raw_v = self.vel_net(
                u_flat, tau, cond_flat, u_prev=prev_flat, u_macro=macro_flat, extra_cond=mode_c
            )
            with _fp32_guard(device):
                v_tan = project_tangent(u_flat, raw_v)
                traj_u.append(u_flat.view(k, bsz, self.d_z))
                traj_v.append(v_tan.view(k, bsz, self.d_z))
                u_flat = spherical_exp_map(u_flat, dt * v_tan)

        return u_flat.view(k, bsz, self.d_z), traj_u, traj_v

    def compute_loss(
        self,
        z1_wht: torch.Tensor,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = z1_wht.device
        mu_u, sigma_128 = self.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)

        with _fp32_guard(device):
            u1 = F.normalize(z1_wht.float(), p=2, dim=-1, eps=1e-6)
            bsz = u1.size(0)
            k = self.num_modes

            loss_prior_dir = (1.0 - (mu_u * u1).sum(dim=-1)).mean()
            tan_gt_128 = whitener.project_principal(spherical_log_map(mu_u.detach(), u1))
            loss_prior_cone = (
                0.5 * (tan_gt_128 / sigma_128).pow(2) + torch.log(sigma_128)
            ).mean()
            loss_prior = loss_prior_dir + 0.15 * loss_prior_cone

            u0_k = self._build_k_initial_points(
                mu_u.detach(), sigma_128.detach(), whitener, deterministic=False
            )

        u_end_k, traj_u, traj_v = self._unroll_k_geodesic(
            u0_k, cond, steps=self.train_ode_steps, u_prev=u_prev, u_macro=u_macro
        )  # (K, B, D)

        with _fp32_guard(device):
            # EMA-balanced Winner-Take-All (#051)
            with torch.no_grad():
                cos_k = (u_end_k.detach() * u1.unsqueeze(0)).sum(dim=-1)  # (K, B)
                b_ema = -0.35 * (
                    self.branch_load_ema.to(device=device) - (1.0 / float(k))
                ).unsqueeze(1)
                k_star = (cos_k + b_ema).argmax(dim=0)  # (B,)
                if self.training and bsz > 0:
                    hist_f = F.one_hot(k_star, num_classes=k).float().sum(dim=0)
                    self.branch_load_ema.copy_(
                        0.95 * self.branch_load_ema
                        + 0.05 * (hist_f.to(self.branch_load_ema.device) / float(bsz))
                    )

            rows = torch.arange(bsz, device=device)
            u_win = u_end_k[k_star, rows]
            dt = 1.0 / float(self.train_ode_steps)
            vel_losses: List[torch.Tensor] = []
            for m, (u_m_k, v_m_k) in enumerate(zip(traj_u, traj_v)):
                tau_m = float(m) * dt
                u_m_win = u_m_k[k_star, rows]
                v_m_win = v_m_k[k_star, rows]
                v_star = spherical_log_map(u_m_win.detach(), u1) / max(1.0 - tau_m, 0.10)
                vel_losses.append((v_m_win - v_star).pow(2).sum(dim=-1).mean())
            loss_vel = torch.stack(vel_losses).mean()

            cos_win = (u_win * u1).sum(dim=-1).clamp(-0.99999, 0.99999)
            loss_geo_win = torch.acos(cos_win).mean() + (1.0 - cos_win).mean()

            # Non-winning branches: soft repulsive diversity (#076-safe!) + in-batch neighbor attraction
            if k > 1:
                u_bk = u_end_k.transpose(0, 1)  # (B, K, D)
                sim_kk = torch.bmm(u_bk, u_bk.transpose(1, 2))
                eye_k = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)
                loss_repel = F.relu(sim_kk.masked_select(~eye_k) - 0.82).mean()

                delta_bk = F.normalize(
                    spherical_log_map(
                        mu_u.detach().unsqueeze(1).expand(bsz, k, -1), u_bk
                    ),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )
                sim_delta = torch.bmm(delta_bk, delta_bk.transpose(1, 2))
                loss_repel = loss_repel + 0.35 * F.relu(sim_delta.masked_select(~eye_k) - 0.35).mean()

                if bsz >= 2:
                    with torch.no_grad():
                        sim_bb = torch.matmul(u1, u1.transpose(0, 1))
                        eye_b = torch.eye(bsz, device=device, dtype=torch.bool)
                        sim_bb = sim_bb.masked_fill(eye_b | (sim_bb > 0.99), float("-inf"))
                        nbr_val, nbr_idx = sim_bb.topk(k=min(k, bsz - 1), dim=-1)
                        nbr_list: List[torch.Tensor] = []
                        for ki in range(k):
                            c_idx = min(ki, nbr_idx.size(1) - 1)
                            valid_nbr = (nbr_val[:, c_idx] > 0.12).unsqueeze(-1)
                            u_alt = torch.where(valid_nbr, u1[nbr_idx[:, c_idx]], u1)
                            nbr_list.append(u_alt)
                        u_nbr_k = torch.stack(nbr_list, dim=0)  # (K, B, D)
                    win_oh = F.one_hot(k_star, num_classes=k).transpose(0, 1).bool()
                    other_f = (~win_oh).float()
                    nbr_cos = (u_end_k * u_nbr_k).sum(dim=-1)
                    loss_nbr = ((1.0 - nbr_cos) * other_f).sum() / other_f.sum().clamp(min=1.0)
                else:
                    loss_nbr = torch.zeros((), device=device, dtype=torch.float32)
            else:
                loss_repel = torch.zeros((), device=device, dtype=torch.float32)
                loss_nbr = torch.zeros((), device=device, dtype=torch.float32)

            # Contrastive ProgressionEnergyScorerV5 training
            u_cavity = F.normalize(u1.mean(dim=0, keepdim=True).expand(bsz, -1), p=2, dim=-1, eps=1e-6)
            u_off_topic = torch.roll(u1, shifts=1, dims=0) if bsz >= 2 else F.normalize(-u1, dim=-1)
            if u_prev is not None:
                prev_v = u_prev.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
                u_copy_neg = torch.where(
                    prev_v, F.normalize(u_prev.float(), p=2, dim=-1, eps=1e-6), u_cavity
                )
            else:
                u_copy_neg = u_cavity

            contrast_cands = torch.stack([u1, u_cavity, u_copy_neg, u_off_topic], dim=1)  # (B, 4, D)
            all_cands = torch.cat([contrast_cands, u_end_k.detach().transpose(0, 1)], dim=1)

        e_all = self.energy_scorer(
            all_cands, cond, whitener, mu_u=mu_u.detach(), u_macro=u_macro, u_prev=u_prev
        )
        with _fp32_guard(device):
            e_contrast = e_all[:, :4].float()
            e_branches = e_all[:, 4:].float()
            e_pos = e_contrast[:, 0:1]
            e_negs = e_contrast[:, 1:]
            loss_energy_rank = F.softplus((e_negs - e_pos + 0.35) / 0.25).mean()

            # Branch quality alignment so argmax_k E(u^{(M,k)}) picks the highest-cosine branch
            true_branch_cos = (u_end_k.detach().transpose(0, 1) * u1.unsqueeze(1)).sum(dim=-1)
            branch_targets = true_branch_cos.argmax(dim=-1)
            loss_energy_branch = F.cross_entropy(e_branches * 4.0, branch_targets)
            loss_energy = 0.5 * loss_energy_rank + 0.5 * loss_energy_branch

            total = (
                loss_prior
                + 0.35 * loss_vel
                + 0.85 * loss_geo_win
                + 0.25 * loss_repel
                + 0.15 * loss_nbr
                + 0.35 * loss_energy
            )

            probs_ema = self.branch_load_ema.clamp(min=1e-6)
            mode_ent = float(-(probs_ema * torch.log(probs_ema)).sum().item())
            return total, {
                "loss_total": float(total.detach().item()),
                "loss_prior": float(loss_prior.detach().item()),
                "loss_vel": float(loss_vel.detach().item()),
                "loss_geo_win": float(loss_geo_win.detach().item()),
                "loss_repel": float(loss_repel.detach().item()),
                "loss_energy": float(loss_energy.detach().item()),
                "mode_entropy": mode_ent,
            }

    def compute_loss_batched(
        self,
        z1_wht_steps: torch.Tensor,
        cond_steps: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        active_mask: torch.Tensor,
        u_prev_steps: Optional[torch.Tensor] = None,
        u_macro_steps: Optional[torch.Tensor] = None,
        mu_u_steps: Optional[torch.Tensor] = None,
        sigma_128_steps: Optional[torch.Tensor] = None,
        step_idx: Optional[torch.Tensor] = None,
        batch_idx: Optional[torch.Tensor] = None,
        step_counts: Optional[Sequence[int]] = None,
        return_metrics: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Evaluate exact mean-of-steps flow loss across `(T_steps, B, ...)` in ONE batched geodesic unroll.

        Throughput & Mathematical Equivalence Invariants (#103):
        (1) Problem: Calling `compute_loss` per `(s, k)` beat launched `4 * 35 = 140` tiny `vel_net`
            forward passes and redundantly recomputed `predict_prior`.
        (2) Resolution: Flatten all `N_active` valid `(t, b)` items once, reuse precomputed
            `(mu_u, sigma_128)`, unroll `K * N_active` branches through `vel_net` in 4 big BF16 GEMMs,
            update `branch_load_ema` sequentially across `t = 0..T_steps-1`, keep `sim_tbb` neighbor
            attraction and `u_cavity`/`u_off_topic` strictly intra-step `t`, and weight per-item losses
            by `1 / (T_valid_steps * step_count[t])`.
        (3) Caveat: NEVER allow cross-step `(t != t')` matches in `sim_tbb`, which would match adjacent
            beats of the same chain `b` instead of distinct batch chains at the same `(s, k)` beat.
        """
        device = z1_wht_steps.device
        act_mask = active_mask.to(device=device).bool()
        t_steps, bsz_full = act_mask.shape
        k = self.num_modes

        if step_counts is None:
            step_counts_list = [int(x) for x in act_mask.detach().cpu().long().sum(dim=1).tolist()]
        else:
            step_counts_list = [int(x) for x in step_counts]

        n_active = sum(step_counts_list)
        t_valid_steps = sum(1 for c in step_counts_list if c > 0)
        if n_active == 0 or t_valid_steps == 0:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            empty_m: Dict[str, float] = (
                {
                    "loss_total": 0.0,
                    "loss_prior": 0.0,
                    "loss_vel": 0.0,
                    "loss_geo_win": 0.0,
                    "loss_repel": 0.0,
                    "loss_energy": 0.0,
                    "mode_entropy": 0.0,
                }
                if return_metrics
                else {}
            )
            return zero, empty_m

        if step_idx is None or batch_idx is None:
            step_idx, batch_idx = torch.nonzero(act_mask, as_tuple=True)

        z1_flat = z1_wht_steps[step_idx, batch_idx]
        cond_flat = cond_steps[step_idx, batch_idx]
        u_prev_flat = u_prev_steps[step_idx, batch_idx] if u_prev_steps is not None else None
        u_macro_flat = u_macro_steps[step_idx, batch_idx] if u_macro_steps is not None else None

        if mu_u_steps is not None and sigma_128_steps is not None:
            mu_u = mu_u_steps[step_idx, batch_idx].float()
            sigma_128 = sigma_128_steps[step_idx, batch_idx].float()
        else:
            mu_u, sigma_128 = self.predict_prior(
                cond_flat, u_prev=u_prev_flat, u_macro=u_macro_flat
            )

        with _fp32_guard(device):
            u1_flat = F.normalize(z1_flat.float(), p=2, dim=-1, eps=1e-6)
            per_item_prior_dir = 1.0 - (mu_u * u1_flat).sum(dim=-1)
            tan_gt_128 = whitener.project_principal(spherical_log_map(mu_u.detach(), u1_flat))
            per_item_prior_cone = (
                0.5 * (tan_gt_128 / sigma_128).pow(2) + torch.log(sigma_128)
            ).mean(dim=-1)
            per_item_prior = per_item_prior_dir + 0.15 * per_item_prior_cone

            u0_k = self._build_k_initial_points(
                mu_u.detach(), sigma_128.detach(), whitener, deterministic=False
            )

        u_end_k, traj_u, traj_v = self._unroll_k_geodesic(
            u0_k,
            cond_flat,
            steps=self.train_ode_steps,
            u_prev=u_prev_flat,
            u_macro=u_macro_flat,
        )  # (K, N_active, D)

        with _fp32_guard(device):
            with torch.no_grad():
                cos_k_all = (u_end_k.detach() * u1_flat.unsqueeze(0)).sum(dim=-1)  # (K, N_active)
                ema_cur = self.branch_load_ema.to(device=device, dtype=torch.float32).clone()
                k_star_parts: List[torch.Tensor] = []
                st = 0
                for b_t in step_counts_list:
                    if b_t <= 0:
                        continue
                    ed = st + b_t
                    b_ema = -0.35 * (ema_cur - (1.0 / float(k))).unsqueeze(1)
                    k_star_t = (cos_k_all[:, st:ed] + b_ema).argmax(dim=0)
                    k_star_parts.append(k_star_t)
                    if self.training:
                        hist_t = F.one_hot(k_star_t, num_classes=k).float().sum(dim=0)
                        ema_cur = 0.95 * ema_cur + 0.05 * (hist_t / float(b_t))
                    st = ed
                if self.training:
                    self.branch_load_ema.copy_(ema_cur.to(device=self.branch_load_ema.device))
                k_star = torch.cat(k_star_parts, dim=0)  # (N_active,)

            rows = torch.arange(n_active, device=device)
            u_win = u_end_k[k_star, rows]
            dt = 1.0 / float(self.train_ode_steps)
            vel_errs: List[torch.Tensor] = []
            for m, (u_m_k, v_m_k) in enumerate(zip(traj_u, traj_v)):
                tau_m = float(m) * dt
                u_m_win = u_m_k[k_star, rows]
                v_m_win = v_m_k[k_star, rows]
                v_star = spherical_log_map(u_m_win.detach(), u1_flat) / max(1.0 - tau_m, 0.10)
                vel_errs.append((v_m_win - v_star).pow(2).sum(dim=-1))
            per_item_vel = torch.stack(vel_errs, dim=0).mean(dim=0)

            cos_win = (u_win * u1_flat).sum(dim=-1).clamp(-0.99999, 0.99999)
            per_item_geo_win = torch.acos(cos_win) + (1.0 - cos_win)

            u1_grid = torch.zeros((t_steps, bsz_full, self.d_z), device=device, dtype=torch.float32)
            u1_grid[step_idx, batch_idx] = u1_flat
            step_counts_dev = torch.tensor(step_counts_list, device=device, dtype=torch.long)
            b_t_vec = step_counts_dev[step_idx]  # (N_active,)

            if k > 1:
                u_bk = u_end_k.transpose(0, 1)  # (N_active, K, D)
                sim_kk = torch.bmm(u_bk, u_bk.transpose(1, 2))
                eye_k = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)
                off_denom = float(k * (k - 1))
                repel_1 = F.relu(sim_kk - 0.82).masked_fill(eye_k, 0.0).sum(dim=(1, 2)) / off_denom

                delta_bk = F.normalize(
                    spherical_log_map(mu_u.detach().unsqueeze(1).expand(n_active, k, -1), u_bk),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )
                sim_delta = torch.bmm(delta_bk, delta_bk.transpose(1, 2))
                repel_2 = (
                    F.relu(sim_delta - 0.35).masked_fill(eye_k, 0.0).sum(dim=(1, 2)) / off_denom
                )
                per_item_repel = repel_1 + 0.35 * repel_2

                if bsz_full >= 2:
                    with torch.no_grad():
                        sim_tbb = torch.bmm(u1_grid, u1_grid.transpose(1, 2))  # (T_steps, B, B)
                        valid_pair = act_mask.unsqueeze(2) & act_mask.unsqueeze(1)
                        eye_b = torch.eye(bsz_full, device=device, dtype=torch.bool).unsqueeze(0)
                        sim_tbb = sim_tbb.masked_fill(
                            (~valid_pair) | eye_b | (sim_tbb > 0.99), float("-inf")
                        )
                        k_top = min(k, bsz_full - 1)
                        nbr_val_all, nbr_idx_all = sim_tbb.topk(k=k_top, dim=-1)
                        nbr_val = nbr_val_all[step_idx, batch_idx]  # (N_active, k_top)
                        nbr_idx = nbr_idx_all[step_idx, batch_idx]  # (N_active, k_top)
                        max_rank = (b_t_vec - 2).clamp(min=0, max=k_top - 1)
                        nbr_list: List[torch.Tensor] = []
                        for ki in range(k):
                            c_idx_vec = torch.minimum(torch.full_like(max_rank, ki), max_rank)
                            val_ki = nbr_val.gather(1, c_idx_vec.unsqueeze(1))
                            idx_ki = nbr_idx.gather(1, c_idx_vec.unsqueeze(1)).squeeze(1)
                            valid_nbr = (b_t_vec.unsqueeze(1) >= 2) & (val_ki > 0.12)
                            u_alt = torch.where(valid_nbr, u1_grid[step_idx, idx_ki], u1_flat)
                            nbr_list.append(u_alt)
                        u_nbr_k = torch.stack(nbr_list, dim=0)  # (K, N_active, D)
                    win_oh = F.one_hot(k_star, num_classes=k).transpose(0, 1).bool()  # (K, N_active)
                    other_f = (~win_oh).float()
                    nbr_cos = (u_end_k * u_nbr_k).sum(dim=-1)
                    per_item_nbr = (
                        ((1.0 - nbr_cos) * other_f).sum(dim=0) / float(max(k - 1, 1))
                    ) * (b_t_vec >= 2).float()
                else:
                    per_item_nbr = torch.zeros((n_active,), device=device, dtype=torch.float32)
            else:
                per_item_repel = torch.zeros((n_active,), device=device, dtype=torch.float32)
                per_item_nbr = torch.zeros((n_active,), device=device, dtype=torch.float32)

            step_u1_mean = u1_grid.sum(dim=1) / step_counts_dev.float().unsqueeze(1).clamp(min=1.0)
            step_u_cavity = F.normalize(step_u1_mean, p=2, dim=-1, eps=1e-6)
            u_cavity = step_u_cavity[step_idx]

            step_ends = step_counts_dev.cumsum(dim=0)
            step_starts = step_ends - step_counts_dev
            s_start_vec = step_starts[step_idx]
            prev_in_step = torch.where(rows == s_start_vec, s_start_vec + b_t_vec - 1, rows - 1)
            u_off_topic = torch.where(
                (b_t_vec >= 2).unsqueeze(-1),
                u1_flat[prev_in_step],
                F.normalize(-u1_flat, p=2, dim=-1, eps=1e-6),
            )
            if u_prev_flat is not None:
                prev_v = u_prev_flat.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
                u_copy_neg = torch.where(
                    prev_v, F.normalize(u_prev_flat.float(), p=2, dim=-1, eps=1e-6), u_cavity
                )
            else:
                u_copy_neg = u_cavity

            contrast_cands = torch.stack(
                [u1_flat, u_cavity, u_copy_neg, u_off_topic], dim=1
            )  # (N_active, 4, D)
            all_cands = torch.cat([contrast_cands, u_end_k.detach().transpose(0, 1)], dim=1)

        e_all = self.energy_scorer(
            all_cands,
            cond_flat,
            whitener,
            mu_u=mu_u.detach(),
            u_macro=u_macro_flat,
            u_prev=u_prev_flat,
        )
        with _fp32_guard(device):
            e_contrast = e_all[:, :4].float()
            e_branches = e_all[:, 4:].float()
            e_pos = e_contrast[:, 0:1]
            e_negs = e_contrast[:, 1:]
            per_item_energy_rank = F.softplus((e_negs - e_pos + 0.35) / 0.25).mean(dim=-1)

            true_branch_cos = (u_end_k.detach().transpose(0, 1) * u1_flat.unsqueeze(1)).sum(dim=-1)
            branch_targets = true_branch_cos.argmax(dim=-1)
            per_item_energy_branch = F.cross_entropy(
                e_branches * 4.0, branch_targets, reduction="none"
            )
            per_item_energy = 0.5 * per_item_energy_rank + 0.5 * per_item_energy_branch

            item_weights = 1.0 / (float(t_valid_steps) * b_t_vec.float().clamp(min=1.0))
            loss_prior = (per_item_prior * item_weights).sum()
            loss_vel = (per_item_vel * item_weights).sum()
            loss_geo_win = (per_item_geo_win * item_weights).sum()
            loss_repel = (per_item_repel * item_weights).sum()
            loss_nbr = (per_item_nbr * item_weights).sum()
            loss_energy = (per_item_energy * item_weights).sum()

            total = (
                loss_prior
                + 0.35 * loss_vel
                + 0.85 * loss_geo_win
                + 0.25 * loss_repel
                + 0.15 * loss_nbr
                + 0.35 * loss_energy
            )
            if not return_metrics:
                return total, {}

            probs_ema = self.branch_load_ema.clamp(min=1e-6)
            mode_ent = float(-(probs_ema * torch.log(probs_ema)).sum().item())
            return total, {
                "loss_total": float(total.detach().item()),
                "loss_prior": float(loss_prior.detach().item()),
                "loss_vel": float(loss_vel.detach().item()),
                "loss_geo_win": float(loss_geo_win.detach().item()),
                "loss_repel": float(loss_repel.detach().item()),
                "loss_energy": float(loss_energy.detach().item()),
                "mode_entropy": mode_ent,
            }

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        steps: int = 8,
        num_candidates: int = 4,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        _ = num_candidates  # ModeQuerySubspaceGeodesicHeadV5 natively generates K=num_modes candidates
        with _fp32_guard(cond.device):
            bsz = cond.size(0)
            k = self.num_modes
            mu_u, sigma_128 = self.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)
            u0_k = self._build_k_initial_points(
                mu_u, sigma_128, whitener, deterministic=deterministic, generator=generator
            )
            u_end_k, _, _ = self._unroll_k_geodesic(
                u0_k, cond, steps=steps, u_prev=u_prev, u_macro=u_macro
            )
            u_bk = F.normalize(u_end_k.transpose(0, 1).contiguous(), p=2, dim=-1, eps=1e-6)  # (B, K, D)

            energy_scores = self.energy_scorer(
                u_bk, cond, whitener, mu_u=mu_u, u_macro=u_macro, u_prev=u_prev
            )  # (B, K)
            order = torch.argsort(energy_scores, dim=-1, descending=True)
            best_idx = order[:, 0]
            u_top1 = u_bk.gather(
                1, best_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_z)
            ).squeeze(1)

            # Rank candidates by descending energy score
            u_ranked = u_bk.gather(1, order.unsqueeze(-1).expand(bsz, k, self.d_z))
            scores_ranked = energy_scores.gather(1, order)

            z_wht_shell = whitener.unit_to_wht_shell(u_top1)
            z_raw_top1, z_wht_exact, diag = whitener.to_left_brain_pair(
                z_wht_shell, return_diagnostics=True
            )
            cand_raw, cand_wht = whitener.to_left_brain_pair(
                whitener.unit_to_wht_shell(u_ranked.reshape(bsz * k, self.d_z))
            )
            return {
                "z_wht_pred": z_wht_shell,
                "u_pred": u_top1,
                "mu_u": mu_u,
                "z_raw_sphere": z_raw_top1,
                "z_wht_exact": z_wht_exact,
                "pre_proj_wht_rms": diag["pre_proj_wht_rms"],
                "pre_proj_phys_norm": diag["pre_proj_phys_norm"],
                "candidates_z_raw": cand_raw.view(bsz, k, self.d_z),
                "candidates_u_wht": F.normalize(cand_wht.view(bsz, k, self.d_z), p=2, dim=-1, eps=1e-6),
                "energy_scores": scores_ranked,
                "selected_mode_idx": best_idx,
            }


# ---------------------------------------------------------------------------
# 5. FrozenKnowledgePool & Position-Invariant KnowledgeSelectorV5 (#039, #040, #041)
# ---------------------------------------------------------------------------


def _hash_token_span(ids: Sequence[int]) -> int:
    """Deterministic polynomial content hash over valid token IDs (zero slot-index dependence)."""
    mod = (1 << 61) - 1
    h = 1469598103934665603 % mod
    for tok in ids:
        h = ((h * 1099511628211) + int(tok) + 1) % mod
    return int(h)


def _compute_batch_span_hashes(
    span_ids: torch.Tensor, span_tok_mask: torch.Tensor
) -> Tuple[Tuple[int, ...], ...]:
    ids_cpu = span_ids.detach().to(device="cpu", dtype=torch.long).tolist()
    mask_cpu = (
        span_tok_mask.detach().to(device="cpu").bool()
        if span_tok_mask.dtype == torch.bool
        else (span_tok_mask.detach().to(device="cpu") > 0.5)
    ).tolist()
    out: List[Tuple[int, ...]] = []
    for b_ids, b_masks in zip(ids_cpu, mask_cpu):
        row_h: List[int] = []
        for s_ids, s_masks in zip(b_ids, b_masks):
            valid_toks = [int(tid) for tid, m in zip(s_ids, s_masks) if m]
            row_h.append(_hash_token_span(valid_toks))
        out.append(tuple(row_h))
    return tuple(out)


@dataclass(frozen=True)
class FrozenKnowledgePool:
    """Immutable turn-start knowledge pool enforcing Graveyard `#039` zero self-generated history.

    Created ONCE at turn start strictly from `prompt_texts` and `external_knowledge_texts`.
    Provides NO append/mutate methods and explicitly rejects `source_tag == "self_generated"`.
    """

    span_z_wht: torch.Tensor
    span_valid: torch.Tensor
    span_tokens: torch.Tensor
    span_ids: torch.Tensor
    span_tok_mask: torch.Tensor
    span_content_hashes: Tuple[Tuple[int, ...], ...]
    source_tag: str = "turn_start_frozen"

    def __post_init__(self) -> None:
        tag_norm = str(self.source_tag).strip().lower()
        if tag_norm == "self_generated" or ("self" in tag_norm and "gen" in tag_norm):
            raise ValueError(
                f"Graveyard #039 violation: self-generated model history ({self.source_tag!r}) "
                "must NEVER enter FrozenKnowledgePool!"
            )

    @classmethod
    def from_preencoded(
        cls,
        span_z_wht: torch.Tensor,
        span_valid: torch.Tensor,
        span_tokens: torch.Tensor,
        span_ids: torch.Tensor,
        span_tok_mask: torch.Tensor,
        source_tag: str = "turn_start_frozen",
    ) -> "FrozenKnowledgePool":
        v_bool = span_valid.bool() if span_valid.dtype == torch.bool else (span_valid > 0.5)
        t_bool = (
            span_tok_mask.bool() if span_tok_mask.dtype == torch.bool else (span_tok_mask > 0.5)
        )
        hashes = _compute_batch_span_hashes(span_ids, t_bool)
        return cls(
            span_z_wht=span_z_wht.detach(),
            span_valid=v_bool.detach(),
            span_tokens=span_tokens.detach(),
            span_ids=span_ids.detach().long(),
            span_tok_mask=t_bool.detach(),
            span_content_hashes=hashes,
            source_tag=source_tag,
        )

    @classmethod
    @torch.no_grad()
    def build_from_turn_inputs(
        cls,
        prompt_texts: Sequence[str],
        external_knowledge_texts: Optional[Sequence[Sequence[str]]],
        encoder: Any,
        tokenizer: Any,
        whitener: PureZGodWhitenerV5,
        device: torch.device,
        max_span_tokens: int = 16,
        max_spans: int = 24,
        pad_token_id: Optional[int] = None,
        source_tag: str = "turn_start_frozen",
    ) -> "FrozenKnowledgePool":
        tag_norm = str(source_tag).strip().lower()
        if tag_norm == "self_generated" or ("self" in tag_norm and "gen" in tag_norm):
            raise ValueError(
                f"Graveyard #039 violation: self-generated model history ({source_tag!r}) "
                "must NEVER enter FrozenKnowledgePool!"
            )

        bsz = len(prompt_texts)
        pad_id = (
            int(getattr(tokenizer, "pad_token_id", 256))
            if pad_token_id is None
            else int(pad_token_id)
        )
        unk_id = int(getattr(tokenizer, "unk_token_id", 0))
        d_z = int(whitener.d_z)
        d_model = int(getattr(encoder, "d_model", d_z))
        max_l = max(1, int(max_span_tokens))

        per_item_spans: List[List[List[int]]] = []
        max_s_found = 1
        for b in range(bsz):
            sources: List[str] = []
            if prompt_texts[b]:
                sources.append(str(prompt_texts[b]))
            if external_knowledge_texts is not None and b < len(external_knowledge_texts):
                for kb_txt in external_knowledge_texts[b]:
                    if kb_txt:
                        sources.append(str(kb_txt))

            tok_spans: List[List[int]] = []
            for src in sources:
                chunks = split_into_micro_chunks_by_tokens(
                    src,
                    tokenizer,
                    target_chunk_tokens=min(12, max_l),
                    max_chunk_tokens=max_l,
                )
                for ck in chunks:
                    ids = tokenizer.encode(ck, add_special_tokens=False)[:max_l]
                    if ids:
                        tok_spans.append([int(t) for t in ids])
                    if len(tok_spans) >= int(max_spans):
                        break
                if len(tok_spans) >= int(max_spans):
                    break
            per_item_spans.append(tok_spans)
            max_s_found = max(max_s_found, len(tok_spans))

        span_ids = torch.full((bsz, max_s_found, max_l), pad_id, device=device, dtype=torch.long)
        span_tok_mask = torch.zeros((bsz, max_s_found, max_l), device=device, dtype=torch.bool)
        span_valid = torch.zeros((bsz, max_s_found), device=device, dtype=torch.bool)
        span_z_wht = torch.zeros((bsz, max_s_found, d_z), device=device, dtype=torch.float32)
        span_tokens = torch.zeros(
            (bsz, max_s_found, max_l, d_model), device=device, dtype=torch.float32
        )

        flat_coords: List[Tuple[int, int]] = []
        flat_ids_list: List[List[int]] = []
        for b, spans_b in enumerate(per_item_spans):
            for s, ids in enumerate(spans_b):
                ln = min(len(ids), max_l)
                if ln <= 0:
                    continue
                span_ids[b, s, :ln] = torch.tensor(ids[:ln], device=device, dtype=torch.long)
                span_tok_mask[b, s, :ln] = True
                span_valid[b, s] = True
                flat_coords.append((b, s))
                flat_ids_list.append(ids[:ln])

        if flat_coords:
            n_flat = len(flat_coords)
            flat_ids = torch.full((n_flat, max_l), pad_id, device=device, dtype=torch.long)
            flat_mask = torch.zeros((n_flat, max_l), device=device, dtype=torch.float32)
            for idx, seq in enumerate(flat_ids_list):
                ln = len(seq)
                flat_ids[idx, :ln] = torch.tensor(
                    seq if seq else [unk_id], device=device, dtype=torch.long
                )
                flat_mask[idx, :ln] = 1.0

            for st in range(0, n_flat, 128):
                ed = min(st + 128, n_flat)
                out = encoder.encode_dual(
                    flat_ids[st:ed],
                    attention_mask=flat_mask[st:ed],
                    return_hidden=True,
                )
                z_w = whitener.whiten(out["z_god"].float())
                h_t = out["h_tokens"].float() * flat_mask[st:ed].unsqueeze(-1)
                for local_i, (b, s) in enumerate(flat_coords[st:ed]):
                    span_z_wht[b, s] = z_w[local_i]
                    span_tokens[b, s] = h_t[local_i]

        return cls.from_preencoded(
            span_z_wht=span_z_wht,
            span_valid=span_valid,
            span_tokens=span_tokens,
            span_ids=span_ids,
            span_tok_mask=span_tok_mask,
            source_tag=source_tag,
        )


class KnowledgeSelectorV5(nn.Module):
    """Graveyard `#040` strictly position-invariant content selector with `#041` size-compensated sink."""

    def __init__(
        self,
        d_z: int = 1024,
        d_sel: int = 128,
        init_sink_logit: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_sel = int(d_sel)

        # ZERO pos_emb, ZERO span-index embeddings anywhere (#040 exact permutation invariance!)
        self.q_norm = MPSafeLayerNorm(2 * self.d_z)
        self.k_norm = MPSafeLayerNorm(self.d_z)
        self.q_proj = nn.Linear(2 * self.d_z, self.d_sel)
        self.k_proj = nn.Linear(self.d_z, self.d_sel)
        self.sink_logit = nn.Parameter(torch.tensor(float(init_sink_logit), dtype=torch.float32))

    def score_spans(
        self,
        z_macro_wht: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        pool: FrozenKnowledgePool,
    ) -> Dict[str, torch.Tensor]:
        with _fp32_guard(z_chunk_wht.device):
            bsz = z_chunk_wht.size(0)
            device = z_chunk_wht.device
            s_cnt = pool.span_z_wht.size(1)

            q_cat = torch.cat([z_macro_wht.float(), z_chunk_wht.float()], dim=-1)
            q = self.q_proj(self.q_norm(q_cat)).float()  # (B, d_sel)
            k_in = pool.span_z_wht.to(device=device, dtype=torch.float32)
            k = self.k_proj(self.k_norm(k_in)).float()  # (B, S, d_sel)

            valid_b = pool.span_valid.to(device=device).bool()
            raw_logits = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) * (self.d_sel ** -0.5)
            masked_logits = raw_logits.masked_fill(~valid_b, float("-inf"))

            n_valid = valid_b.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            sink = self.sink_logit.float().view(1, 1).expand(bsz, 1) + 0.5 * torch.log(n_valid)

            all_logits = torch.cat([masked_logits, sink], dim=-1)  # (B, S + 1)
            probs = F.softmax(all_logits, dim=-1)
            span_probs = probs[:, :s_cnt] * valid_b.float()
            sink_prob = probs[:, s_cnt]
            return {
                "raw_logits": raw_logits,
                "masked_logits": masked_logits,
                "all_logits": all_logits,
                "span_probs": span_probs,
                "sink_prob": sink_prob,
            }

    @torch.no_grad()
    def select_and_pack(
        self,
        z_macro_wht: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        pool: FrozenKnowledgePool,
        max_active_len: int = 192,
        top_m_spans: int = 6,
        min_span_prob: float = 0.04,
        pad_token_id: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Pack top-scoring spans deterministically (tie-breaking by content hash, never slot index!)."""
        scores = self.score_spans(z_macro_wht, z_chunk_wht, pool)
        device = z_chunk_wht.device
        bsz = z_chunk_wht.size(0)
        d_model = int(pool.span_tokens.size(-1))
        max_act = max(1, int(max_active_len))

        raw_logits_cpu = scores["raw_logits"].detach().cpu().tolist()
        span_probs_cpu = scores["span_probs"].detach().cpu().tolist()
        sink_probs_cpu = scores["sink_prob"].detach().cpu().tolist()
        valid_cpu = pool.span_valid.detach().cpu().tolist()
        tok_mask_cpu = pool.span_tok_mask.detach().cpu()
        ids_dev = pool.span_ids.to(device=device, dtype=torch.long)
        toks_dev = pool.span_tokens.to(device=device, dtype=torch.float32)

        packed_toks_rows: List[torch.Tensor] = []
        packed_ids_rows: List[torch.Tensor] = []
        packed_lens: List[int] = []

        for b in range(bsz):
            if float(sink_probs_cpu[b]) > 0.94:
                packed_toks_rows.append(torch.zeros((0, d_model), device=device, dtype=torch.float32))
                packed_ids_rows.append(torch.zeros((0,), device=device, dtype=torch.long))
                packed_lens.append(0)
                continue

            cands: List[Tuple[float, int, Tuple[int, ...], int]] = []
            for s_idx, is_v in enumerate(valid_cpu[b]):
                if not is_v:
                    continue
                c_hash = int(pool.span_content_hashes[b][s_idx])
                s_len = int(tok_mask_cpu[b, s_idx].sum().item())
                id_tuple = tuple(int(x) for x in pool.span_ids[b, s_idx, :s_len].detach().cpu().tolist())
                # Sort by exact independent inner-product logit descending, breaking ties strictly by content
                cands.append((-float(raw_logits_cpu[b][s_idx]), c_hash, id_tuple, s_idx))

            cands.sort(key=lambda item: (item[0], item[1], item[2]))
            chosen_toks: List[torch.Tensor] = []
            chosen_ids: List[torch.Tensor] = []
            running_len = 0
            kept_spans = 0
            for rank_i, (_, _, _, s_idx) in enumerate(cands):
                if kept_spans >= int(top_m_spans) or running_len >= max_act:
                    break
                prob_s = float(span_probs_cpu[b][s_idx])
                if rank_i > 0 and prob_s < float(min_span_prob):
                    continue
                t_mask = pool.span_tok_mask[b, s_idx].to(device=device)
                n_tok = int(t_mask.sum().item())
                if n_tok <= 0:
                    continue
                take = min(n_tok, max_act - running_len)
                chosen_toks.append(toks_dev[b, s_idx][t_mask][:take])
                chosen_ids.append(ids_dev[b, s_idx][t_mask][:take])
                running_len += take
                kept_spans += 1

            if chosen_toks:
                packed_toks_rows.append(torch.cat(chosen_toks, dim=0))
                packed_ids_rows.append(torch.cat(chosen_ids, dim=0))
                packed_lens.append(running_len)
            else:
                packed_toks_rows.append(torch.zeros((0, d_model), device=device, dtype=torch.float32))
                packed_ids_rows.append(torch.zeros((0,), device=device, dtype=torch.long))
                packed_lens.append(0)

        eff_len = max(max(packed_lens, default=0), 1)
        a_tokens = torch.zeros((bsz, eff_len, d_model), device=device, dtype=torch.float32)
        a_ids = torch.full((bsz, eff_len), int(pad_token_id), device=device, dtype=torch.long)
        a_mask = torch.zeros((bsz, eff_len), device=device, dtype=torch.bool)

        for b, ln in enumerate(packed_lens):
            if ln > 0:
                a_tokens[b, :ln] = packed_toks_rows[b]
                a_ids[b, :ln] = packed_ids_rows[b]
                a_mask[b, :ln] = True

        return a_tokens, a_ids, a_mask, {
            "span_probs": scores["span_probs"],
            "sink_prob": scores["sink_prob"],
            "active_token_lens": packed_lens,
        }

    def compute_alignment_loss(
        self,
        z_macro_wht: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        pool: FrozenKnowledgePool,
        target_ids: torch.Tensor,
        target_valid_mask: torch.Tensor,
        vocab_size: int = 8000,
    ) -> torch.Tensor:
        """Supervise span selector against rare/informative token overlap (or empty sink when zero overlap)."""
        # Bug Fix / Zero-Sync Vectorized Selector Alignment Loss (#103):
        # (1) Problem: Per-row Python loop `for b in range(bsz):` executed `torch.unique(row_toks)`,
        #     `bool(p_valid[b].any())`, and `float(overlap_score.sum().item())`, causing ~10,000
        #     GPU->CPU stream stalls per optimizer step.
        # (2) Resolution: Deduplicate valid target tokens per row on device via lower-triangular
        #     self-equality `(t_ids[:, :, None] == t_ids[:, None, :]).tril(-1)`, compute token
        #     frequencies via fixed-shape `scatter_add_`, and construct `target_dist` via `torch.where`
        #     with zero Python loops and zero `.item()` syncs.
        # (3) Caveat: Preserve `#040` zero-`pos_emb` strict permutation invariance and `#041` sink target.
        with _fp32_guard(z_chunk_wht.device):
            bsz = z_chunk_wht.size(0)
            device = z_chunk_wht.device
            if bsz == 0:
                return torch.zeros((), device=device, dtype=torch.float32)

            scores = self.score_spans(z_macro_wht, z_chunk_wht, pool)
            all_logits = scores["all_logits"]  # (B, S + 1)

            v_size = int(vocab_size)
            t_ids = target_ids.to(device=device, dtype=torch.long).clamp(0, v_size - 1)
            t_valid = (
                target_valid_mask.to(device=device)
                if target_valid_mask.dtype == torch.bool
                else (target_valid_mask.to(device=device) > 0.5)
            )

            counts = torch.zeros((v_size,), device=device, dtype=torch.float32)
            counts.scatter_add_(0, t_ids.reshape(-1), t_valid.reshape(-1).float())
            inv_freq = 1.0 / (counts + 1.0).sqrt()
            has_any_tok = (counts.sum() > 0.0).float()

            same_tok = (
                (t_ids.unsqueeze(2) == t_ids.unsqueeze(1))
                & t_valid.unsqueeze(2)
                & t_valid.unsqueeze(1)
            )
            dup_prev = same_tok.tril(diagonal=-1).any(dim=2)
            uniq_mask = t_valid & (~dup_prev)  # (B, L_t)

            p_ids = pool.span_ids.to(device=device, dtype=torch.long).clamp(0, v_size - 1)
            p_mask = pool.span_tok_mask.to(device=device).bool()
            p_valid = pool.span_valid.to(device=device).bool()

            matches = (
                (p_ids.unsqueeze(-1) == t_ids.unsqueeze(1).unsqueeze(2))
                & p_mask.unsqueeze(-1)
                & uniq_mask.unsqueeze(1).unsqueeze(2)
            )  # (B, S, L_span, L_t)
            span_hit_u = matches.any(dim=2).float() * p_valid.float().unsqueeze(-1)  # (B, S, L_t)
            tok_w = inv_freq[t_ids] * uniq_mask.float()  # (B, L_t)
            overlap_score = (span_hit_u * tok_w.unsqueeze(1)).sum(dim=-1)  # (B, S)
            tot = overlap_score.sum(dim=-1, keepdim=True)  # (B, 1)

            has_hit = (
                (tot > 0.35)
                & t_valid.any(dim=-1, keepdim=True)
                & p_valid.any(dim=-1, keepdim=True)
            )
            span_target = torch.where(
                has_hit,
                (overlap_score / tot.clamp(min=1e-8)) * 0.90,
                torch.zeros_like(overlap_score),
            )
            sink_target = torch.where(
                has_hit,
                torch.full((bsz, 1), 0.10, device=device, dtype=torch.float32),
                torch.ones((bsz, 1), device=device, dtype=torch.float32),
            )
            target_dist = torch.cat([span_target, sink_target], dim=-1)  # (B, S + 1)

            log_probs = F.log_softmax(all_logits, dim=-1)
            safe_log_probs = torch.where(target_dist > 0.0, log_probs, torch.zeros_like(log_probs))
            loss = -(target_dist * safe_log_probs).sum(dim=-1).mean()
            return loss * has_any_tok

    def compute_alignment_loss_batched(
        self,
        z_macro_wht_steps: torch.Tensor,
        z_chunk_wht_steps: torch.Tensor,
        pool: FrozenKnowledgePool,
        target_ids_steps: torch.Tensor,
        target_valid_mask_steps: torch.Tensor,
        active_mask: torch.Tensor,
        vocab_size: int = 8000,
        step_idx: Optional[torch.Tensor] = None,
        batch_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate exact mean-of-steps selector alignment loss across `(T_steps, B, ...)` in ONE pass.

        Precomputes `k_all = k_proj(k_norm(pool.span_z_wht))` ONCE per micro-batch, computes exact
        per-step `inv_freq` via 2D `(T_steps, vocab_size)` `scatter_add_`, and never accesses
        `pool.span_content_hashes` during training loss computation.
        """
        with _fp32_guard(z_chunk_wht_steps.device):
            device = z_chunk_wht_steps.device
            act_mask = active_mask.to(device=device).bool()
            t_steps = act_mask.size(0)
            if t_steps == 0:
                return torch.zeros((), device=device, dtype=torch.float32)

            if step_idx is None or batch_idx is None:
                step_idx, batch_idx = torch.nonzero(act_mask, as_tuple=True)
            n_active = int(step_idx.numel())
            if n_active == 0:
                return torch.zeros((), device=device, dtype=torch.float32)

            # 1. Precompute pool keys & size-compensated sink logits ONCE for full batch B
            k_in = pool.span_z_wht.to(device=device, dtype=torch.float32)
            k_all = self.k_proj(self.k_norm(k_in)).float()  # (B, S, d_sel)
            valid_b_all = pool.span_valid.to(device=device).bool()  # (B, S)
            n_valid_all = valid_b_all.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            sink_all = self.sink_logit.float().view(1, 1) + 0.5 * torch.log(n_valid_all)  # (B, 1)

            # 2. Score all N_active queries against their corresponding batch pool keys
            z_m_flat = z_macro_wht_steps[step_idx, batch_idx].float()
            z_c_flat = z_chunk_wht_steps[step_idx, batch_idx].float()
            q = self.q_proj(self.q_norm(torch.cat([z_m_flat, z_c_flat], dim=-1))).float()
            k_sub = k_all[batch_idx]  # (N_active, S, d_sel)
            p_valid = valid_b_all[batch_idx]  # (N_active, S)

            raw_logits = torch.bmm(k_sub, q.unsqueeze(-1)).squeeze(-1) * (self.d_sel ** -0.5)
            masked_logits = raw_logits.masked_fill(~p_valid, float("-inf"))
            all_logits = torch.cat([masked_logits, sink_all[batch_idx]], dim=-1)  # (N_active, S + 1)

            # 3. Exact per-step token rarity `inv_freq` via vectorized 2D scatter_add_
            v_size = int(vocab_size)
            t_ids = (
                target_ids_steps[step_idx, batch_idx]
                .to(device=device, dtype=torch.long)
                .clamp(0, v_size - 1)
            )
            t_mask_raw = target_valid_mask_steps[step_idx, batch_idx].to(device=device)
            t_valid = t_mask_raw if t_mask_raw.dtype == torch.bool else (t_mask_raw > 0.5)
            l_t = t_ids.size(1)

            flat_lin_idx = (step_idx.long().unsqueeze(1) * v_size + t_ids).reshape(-1)
            counts_flat = torch.zeros((t_steps * v_size,), device=device, dtype=torch.float32)
            counts_flat.scatter_add_(0, flat_lin_idx, t_valid.reshape(-1).float())
            counts_2d = counts_flat.view(t_steps, v_size)
            inv_freq_2d = 1.0 / (counts_2d + 1.0).sqrt()
            tok_inv_freq = inv_freq_2d[step_idx.unsqueeze(1).expand(-1, l_t), t_ids]

            # 4. Vectorized unique-token overlap & target distribution
            same_tok = (
                (t_ids.unsqueeze(2) == t_ids.unsqueeze(1))
                & t_valid.unsqueeze(2)
                & t_valid.unsqueeze(1)
            )
            dup_prev = same_tok.tril(diagonal=-1).any(dim=2)
            uniq_mask = t_valid & (~dup_prev)  # (N_active, L_t)

            p_ids_all = pool.span_ids.to(device=device, dtype=torch.long).clamp(0, v_size - 1)
            p_mask_all = pool.span_tok_mask.to(device=device).bool()
            p_ids = p_ids_all[batch_idx]
            p_mask = p_mask_all[batch_idx]

            matches = (
                (p_ids.unsqueeze(-1) == t_ids.unsqueeze(1).unsqueeze(2))
                & p_mask.unsqueeze(-1)
                & uniq_mask.unsqueeze(1).unsqueeze(2)
            )
            span_hit_u = matches.any(dim=2).float() * p_valid.float().unsqueeze(-1)
            tok_w = tok_inv_freq * uniq_mask.float()
            overlap_score = (span_hit_u * tok_w.unsqueeze(1)).sum(dim=-1)  # (N_active, S)
            tot = overlap_score.sum(dim=-1, keepdim=True)

            has_hit = (
                (tot > 0.35)
                & t_valid.any(dim=-1, keepdim=True)
                & p_valid.any(dim=-1, keepdim=True)
            )
            span_target = torch.where(
                has_hit,
                (overlap_score / tot.clamp(min=1e-8)) * 0.90,
                torch.zeros_like(overlap_score),
            )
            sink_target = torch.where(
                has_hit,
                torch.full((n_active, 1), 0.10, device=device, dtype=torch.float32),
                torch.ones((n_active, 1), device=device, dtype=torch.float32),
            )
            target_dist = torch.cat([span_target, sink_target], dim=-1)

            log_probs = F.log_softmax(all_logits, dim=-1)
            safe_log_probs = torch.where(target_dist > 0.0, log_probs, torch.zeros_like(log_probs))
            per_item_loss = -(target_dist * safe_log_probs).sum(dim=-1)  # (N_active,)

            # 5. Exact mean-of-active-step-means reduction
            step_loss_sums = torch.zeros((t_steps,), device=device, dtype=torch.float32)
            step_loss_sums.scatter_add_(0, step_idx, per_item_loss)
            step_item_counts = act_mask.float().sum(dim=1)  # (T_steps,)
            active_step_f = (step_item_counts > 0.0).float()
            step_has_tok = (counts_2d.sum(dim=1) > 0.0).float()
            step_losses = (
                step_loss_sums / step_item_counts.clamp(min=1.0)
            ) * step_has_tok * active_step_f
            return step_losses.sum() / active_step_f.sum().clamp(min=1.0)


# ---------------------------------------------------------------------------
# 6. Dual-Rate Mamba Right-Brain Planner & Seamless Left-Brain Loader
# ---------------------------------------------------------------------------


def _spherical_cavity_jitter_unit(
    u: torch.Tensor,
    alpha_min: float = 0.82,
    alpha_max: float = 0.96,
) -> torch.Tensor:
    """Perturb unit whitened vectors on $S^{D-1}$ mimicking P1(Left(z_hat)) round-trip jitter."""
    with _fp32_guard(u.device):
        u_n = F.normalize(u.float(), p=2, dim=-1, eps=1e-6)
        alpha = torch.empty((u_n.size(0), 1), device=u_n.device, dtype=torch.float32).uniform_(
            float(alpha_min), float(alpha_max)
        )
        eps_perp = F.normalize(project_tangent(u_n, torch.randn_like(u_n)), p=2, dim=-1, eps=1e-6)
        beta = torch.sqrt((1.0 - alpha * alpha).clamp(min=0.0))
        return F.normalize(alpha * u_n + beta * eps_perp, p=2, dim=-1, eps=1e-6)


def _balanced_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.numel() == 0:
        return torch.zeros((), device=logits.device, dtype=torch.float32)
    with _fp32_guard(logits.device):
        t_f = targets.float()
        pos = t_f.detach().sum()
        neg = float(t_f.numel()) - pos
        pos_weight = (neg / pos.clamp(min=1.0)).clamp(min=1.0, max=6.0)
        return F.binary_cross_entropy_with_logits(logits.float(), t_f, pos_weight=pos_weight)


class DualRateMambaPlannerV5(nn.Module):
    """Phase 5 v5 Hierarchical Dual-Rate Mamba Right-Brain Planner on Pure `z_god`."""

    FUEL_DIM = 8

    def __init__(
        self,
        d_z: int = 1024,
        d_mamba: int = 512,
        cond_dim: int = 512,
        principal_rank: int = 128,
        num_modes: int = 4,
        num_macro_layers: int = 2,
        num_micro_layers: int = 2,
        num_flow_layers: int = 3,
        train_ode_steps: int = 4,
        max_beats_per_sent: int = 16,
        use_fuel_gauge: bool = True,
        flat_single_rate: bool = False,
        d_sel: int = 128,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_mamba = int(d_mamba)
        self.cond_dim = int(cond_dim)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.num_modes = int(num_modes)
        self.num_macro_layers = int(num_macro_layers)
        self.num_micro_layers = int(num_micro_layers)
        self.num_flow_layers = int(num_flow_layers)
        self.train_ode_steps = int(train_ode_steps)
        self.max_beats_per_sent = int(max_beats_per_sent)
        self.use_fuel_gauge = bool(use_fuel_gauge)
        self.flat_single_rate = bool(flat_single_rate)
        self.d_sel = int(d_sel)

        self.whitener = PureZGodWhitenerV5(d_z=self.d_z, principal_rank=self.principal_rank)

        # Context projection
        self.ctx_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_z),
            nn.Linear(self.d_z, self.d_mamba),
            nn.SiLU(),
        )
        self.kb_summary_proj = nn.Linear(self.d_z, self.d_mamba, bias=False)

        # Slow Clock (sentence-boundary macro stream)
        self.macro_in_proj = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_z + self.d_mamba + 1),
            nn.Linear(2 * self.d_z + self.d_mamba + 1, self.d_mamba),
            nn.SiLU(),
        )
        self.macro_stream = ClauseMambaStreamV5(
            hidden_dim=self.d_mamba, num_layers=num_macro_layers
        )
        self.macro_cond_proj = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_mamba),
            nn.Linear(2 * self.d_mamba, self.cond_dim),
            nn.SiLU(),
        )
        self.macro_flow_head = ModeQuerySubspaceGeodesicHeadV5(
            d_z=self.d_z,
            cond_dim=self.cond_dim,
            hidden_dim=self.cond_dim,
            principal_rank=self.principal_rank,
            num_modes=self.num_modes,
            num_layers=num_flow_layers,
            train_ode_steps=train_ode_steps,
        )
        self.turn_stop_u_proj = nn.Linear(self.d_z, self.d_mamba // 2)
        self.turn_stop_head = nn.Sequential(
            MPSafeLayerNorm(self.d_mamba + (self.d_mamba // 2) + 3),
            nn.Linear(self.d_mamba + (self.d_mamba // 2) + 3, self.d_mamba // 2),
            nn.SiLU(),
            nn.Linear(self.d_mamba // 2, 1),
        )

        # Fast Clock (micro-beat stream)
        self.beat_emb = nn.Embedding(self.max_beats_per_sent, 64)
        self.micro_in_proj = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_z + 2 * self.d_mamba + 64),
            nn.Linear(2 * self.d_z + 2 * self.d_mamba + 64, self.d_mamba),
            nn.SiLU(),
        )
        self.micro_stream = ClauseMambaStreamV5(
            hidden_dim=self.d_mamba, num_layers=num_micro_layers
        )
        self.micro_cond_proj = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_mamba + self.d_z),
            nn.Linear(2 * self.d_mamba + self.d_z, self.cond_dim),
            nn.SiLU(),
        )
        self.micro_flow_head = ModeQuerySubspaceGeodesicHeadV5(
            d_z=self.d_z,
            cond_dim=self.cond_dim,
            hidden_dim=self.cond_dim,
            principal_rank=self.principal_rank,
            num_modes=self.num_modes,
            num_layers=num_flow_layers,
            train_ode_steps=train_ode_steps,
        )
        self.beat_stop_head = nn.Sequential(
            MPSafeLayerNorm(self.d_mamba + self.FUEL_DIM),
            nn.Linear(self.d_mamba + self.FUEL_DIM, self.d_mamba // 2),
            nn.SiLU(),
            nn.Linear(self.d_mamba // 2, 1),
        )

        self.anti_stag_nce = AntiStagnationInfoNCELossV5()
        self.knowledge_selector = KnowledgeSelectorV5(d_z=self.d_z, d_sel=d_sel)

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_kind": "phase5_v5_pure_zgod_right_brain",
            "uses_h_perp_slots": False,
            "num_sem_slots": 0,
            "d_z": int(self.d_z),
            "d_mamba": int(self.d_mamba),
            "cond_dim": int(self.cond_dim),
            "principal_rank": int(self.principal_rank),
            "num_modes": int(self.num_modes),
            "num_macro_layers": int(self.num_macro_layers),
            "num_micro_layers": int(self.num_micro_layers),
            "num_flow_layers": int(self.num_flow_layers),
            "train_ode_steps": int(self.train_ode_steps),
            "max_beats_per_sent": int(self.max_beats_per_sent),
            "use_fuel_gauge": bool(self.use_fuel_gauge),
            "flat_single_rate": bool(self.flat_single_rate),
            "d_sel": int(self.d_sel),
        }

    def _encode_ctx_summary(
        self,
        ctx_z_raw: torch.Tensor,
        knowledge_pool: Optional[FrozenKnowledgePool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u_ctx = self.whitener.whiten_unit(ctx_z_raw)
        z_ctx_wht = self.whitener.whiten(ctx_z_raw)
        h_ctx = self.ctx_proj(z_ctx_wht)
        if knowledge_pool is not None:
            v_f = knowledge_pool.span_valid.to(device=ctx_z_raw.device, dtype=torch.float32)
            kb_mean = (
                knowledge_pool.span_z_wht.to(device=ctx_z_raw.device, dtype=torch.float32)
                * v_f.unsqueeze(-1)
            ).sum(dim=1) / v_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_ctx = h_ctx + self.kb_summary_proj(kb_mean) * (v_f.sum(dim=1, keepdim=True) > 0.5).float()
        return h_ctx, u_ctx

    def compute_fuel_gauge_features(
        self,
        u_curr: torch.Tensor,
        u_cum_sum: torch.Tensor,
        u_prev_cum_sum: torch.Tensor,
        u_macro: torch.Tensor,
        u_prev: torch.Tensor,
        beat_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 8-D geometric coverage features of running spoken beats against `u_macro`."""
        bsz = u_curr.size(0)
        device = u_curr.device
        if (not self.use_fuel_gauge) or self.flat_single_rate:
            return torch.zeros((bsz, self.FUEL_DIM), device=device, dtype=torch.float32)

        with _fp32_guard(device):
            u_c = F.normalize(u_curr.float(), p=2, dim=-1, eps=1e-6)
            u_m = F.normalize(u_macro.float(), p=2, dim=-1, eps=1e-6)
            u_cum = F.normalize(u_cum_sum.float(), p=2, dim=-1, eps=1e-6)

            cos_curr_macro = (u_c * u_m).sum(dim=-1, keepdim=True)
            cos_cum_macro = (u_cum * u_m).sum(dim=-1, keepdim=True)

            has_prev_cum = u_prev_cum_sum.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
            u_prev_cum = F.normalize(u_prev_cum_sum.float(), p=2, dim=-1, eps=1e-6)
            cos_prev_cum = torch.where(
                has_prev_cum,
                (u_prev_cum * u_m).sum(dim=-1, keepdim=True),
                torch.zeros_like(cos_cum_macro),
            )
            delta_cov = cos_cum_macro - cos_prev_cum

            proj_cum = cos_cum_macro * u_cum
            uncovered_norm = (u_m - proj_cum).norm(p=2, dim=-1, keepdim=True)

            has_prev = u_prev.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
            u_p = F.normalize(u_prev.float(), p=2, dim=-1, eps=1e-6)
            cos_curr_prev = torch.where(
                has_prev,
                (u_c * u_p).sum(dim=-1, keepdim=True),
                torch.zeros_like(cos_curr_macro),
            )

            k_f = beat_idx.to(device=device, dtype=torch.float32).view(bsz, 1)
            cum_energy_ratio = u_cum_sum.float().norm(p=2, dim=-1, keepdim=True) / (k_f + 1.0)
            beat_ratio = k_f / float(max(self.max_beats_per_sent - 1, 1))
            beat_log = torch.log1p(k_f) / math.log(float(self.max_beats_per_sent + 1))

            return torch.cat(
                [
                    cos_curr_macro,
                    cos_cum_macro,
                    uncovered_norm,
                    delta_cov,
                    cos_curr_prev,
                    cum_energy_ratio,
                    beat_ratio,
                    beat_log,
                ],
                dim=-1,
            )

    def step_macro(
        self,
        h_ctx: torch.Tensor,
        u_ctx: torch.Tensor,
        u_prev_macro: torch.Tensor,
        u_last_micro: torch.Tensor,
        sent_idx: int,
        macro_states: Optional[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        bsz = h_ctx.size(0)
        device = h_ctx.device
        if self.flat_single_rate:
            zeros_h = torch.zeros((bsz, self.d_mamba), device=device, dtype=torch.float32)
            zeros_c = torch.zeros((bsz, self.cond_dim), device=device, dtype=torch.float32)
            return zeros_h, zeros_c, ([] if macro_states is None else macro_states)

        is_first = torch.full(
            (bsz, 1), 1.0 if sent_idx == 0 else 0.0, device=device, dtype=torch.float32
        )
        m_in = self.macro_in_proj(
            torch.cat([u_prev_macro.float(), u_last_micro.float(), h_ctx.float(), is_first], dim=-1)
        )
        h_macro, next_macro_states = self.macro_stream.step(m_in, macro_states)
        macro_cond = self.macro_cond_proj(torch.cat([h_macro, h_ctx], dim=-1))
        _ = u_ctx
        return h_macro, macro_cond, next_macro_states

    def predict_turn_stop_logit(
        self,
        h_macro: torch.Tensor,
        u_macro_curr: torch.Tensor,
        u_ctx: torch.Tensor,
        u_prev_macro: torch.Tensor,
        sent_idx: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        bsz = h_macro.size(0)
        device = h_macro.device
        with _fp32_guard(device):
            u_m = F.normalize(u_macro_curr.float(), p=2, dim=-1, eps=1e-6)
            u_c = F.normalize(u_ctx.float(), p=2, dim=-1, eps=1e-6)
            cos_ctx = (u_m * u_c).sum(dim=-1, keepdim=True)
            has_prev = u_prev_macro.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
            u_pm = F.normalize(u_prev_macro.float(), p=2, dim=-1, eps=1e-6)
            cos_prev = torch.where(
                has_prev, (u_m * u_pm).sum(dim=-1, keepdim=True), torch.zeros_like(cos_ctx)
            )
            if isinstance(sent_idx, torch.Tensor):
                s_ratio = (
                    sent_idx.to(device=device, dtype=torch.float32).reshape(bsz, 1) / 4.0
                ).clamp(min=0.0, max=1.0)
            else:
                s_ratio = torch.full(
                    (bsz, 1), min(float(sent_idx) / 4.0, 1.0), device=device, dtype=torch.float32
                )
        u_proj = F.silu(self.turn_stop_u_proj(_cast_for_mod(u_m, self.turn_stop_u_proj.weight)))
        feat = torch.cat([h_macro.float(), u_proj.float(), cos_ctx, cos_prev, s_ratio], dim=-1)
        return self.turn_stop_head(feat).float().squeeze(-1)

    def step_micro(
        self,
        h_ctx: torch.Tensor,
        h_macro: torch.Tensor,
        u_macro: torch.Tensor,
        u_prev_beat: torch.Tensor,
        beat_idx: torch.Tensor,
        micro_states: Optional[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        device = h_ctx.device
        b_clamped = beat_idx.to(device=device, dtype=torch.long).clamp(0, self.max_beats_per_sent - 1)
        b_emb = self.beat_emb(b_clamped).float()

        if self.flat_single_rate:
            h_m_eff = torch.zeros_like(h_macro.float())
            u_m_eff = torch.zeros_like(u_macro.float())
        else:
            h_m_eff = h_macro.float()
            u_m_eff = u_macro.float()

        x_in = self.micro_in_proj(
            torch.cat([u_prev_beat.float(), u_m_eff, h_m_eff, h_ctx.float(), b_emb], dim=-1)
        )
        h_micro, next_micro_states = self.micro_stream.step(x_in, micro_states)
        micro_cond = self.micro_cond_proj(torch.cat([h_micro, h_m_eff, u_m_eff], dim=-1))
        return h_micro, micro_cond, next_micro_states

    def predict_beat_stop_logit(
        self,
        h_micro: torch.Tensor,
        fuel_feats: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.beat_stop_head(torch.cat([h_micro.float(), fuel_feats.float()], dim=-1))
            .float()
            .squeeze(-1)
        )

    def compute_loss(
        self,
        ctx_z_raw: torch.Tensor,
        sent_macro_z_raw: torch.Tensor,
        sent_valid: torch.Tensor,
        beat_z_raw: torch.Tensor,
        beat_valid: torch.Tensor,
        knowledge_pool: Optional[FrozenKnowledgePool] = None,
        beat_target_ids: Optional[torch.Tensor] = None,
        beat_target_mask: Optional[torch.Tensor] = None,
        scheduled_cavity_rollout_prob: float = 0.0,
        vocab_size: int = 8000,
        turn_ends_at_last_sent: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Jointly train macro/micro Mamba streams, geodesic heads, anti-stagnation NCE, stop heads & KB selector."""
        # Bug Fix / Zero-Sync Batched Dual-Rate Training Throughput Optimization (#103):
        # (1) Problem: Per-beat `bool(active.any())`, `torch.nonzero()`, triple `predict_prior` calls,
        #     35x sequential 4-step `vel_net` unrolls, per-beat `FrozenKnowledgePool` hash slicing,
        #     and 48x tiny stop-MLP calls caused ~10,000 GPU->CPU syncs/step and starved BF16 Tensor Cores.
        # (2) Resolution: Snapshot the 1.5 KB `(s_val, b_val)` validity masks to CPU once up front to
        #     precompute all active step coordinates; run lightweight Mamba recurrence + ONE deduplicated
        #     `predict_prior` call per active step; then execute `macro_flow_head.compute_loss_batched`,
        #     `micro_flow_head.compute_loss_batched`, `predict_turn_stop_logit`, `predict_beat_stop_logit`,
        #     and `knowledge_selector.compute_alignment_loss_batched` in ONE batched pass each.
        # (3) Caveat: `state_dict()` keys, shapes, dtypes, `branch_load_ema` sequential updates, and
        #     same-step neighbor search `sim_tbb` remain 100% mathematically identical to `#101`.
        device = ctx_z_raw.device
        bsz, s_max, m_max, _ = beat_z_raw.shape
        s_val = sent_valid.to(device=device).bool()
        b_val = beat_valid.to(device=device).bool() & s_val.unsqueeze(-1)

        s_val_cpu = s_val.detach().cpu()
        b_val_cpu = b_val.detach().cpu()
        s_step_counts_cpu: List[int] = [int(x) for x in s_val_cpu.long().sum(dim=0).tolist()]
        b_step_counts_cpu: List[List[int]] = [
            [int(x) for x in row] for row in b_val_cpu.long().sum(dim=0).tolist()
        ]
        beat_counts_cpu = b_val_cpu.long().sum(dim=2)  # (B, S)

        s_active_steps: List[int] = [s for s in range(s_max) if s_step_counts_cpu[s] > 0]
        t_macro = len(s_active_steps)
        if t_macro > 0:
            macro_mask_cpu = torch.stack([s_val_cpu[:, s] for s in s_active_steps], dim=0)
            macro_t_cpu, macro_b_cpu = torch.nonzero(macro_mask_cpu, as_tuple=True)
            macro_active_counts: List[int] = [s_step_counts_cpu[s] for s in s_active_steps]
            macro_mask_dev = macro_mask_cpu.to(device=device, non_blocking=True)
            macro_t_dev = macro_t_cpu.to(device=device, non_blocking=True)
            macro_b_dev = macro_b_cpu.to(device=device, non_blocking=True)
        else:
            macro_active_counts = []
            macro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            macro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            macro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)

        b_active_coords: List[Tuple[int, int]] = [
            (s, k)
            for s in s_active_steps
            for k in range(m_max)
            if b_step_counts_cpu[s][k] > 0
        ]
        t_micro = len(b_active_coords)
        if t_micro > 0:
            micro_mask_cpu = torch.stack(
                [b_val_cpu[:, s, k] for (s, k) in b_active_coords], dim=0
            )
            micro_t_cpu, micro_b_cpu = torch.nonzero(micro_mask_cpu, as_tuple=True)
            micro_active_counts: List[int] = [
                b_step_counts_cpu[s][k] for (s, k) in b_active_coords
            ]
            micro_mask_dev = micro_mask_cpu.to(device=device, non_blocking=True)
            micro_t_dev = micro_t_cpu.to(device=device, non_blocking=True)
            micro_b_dev = micro_b_cpu.to(device=device, non_blocking=True)
        else:
            micro_active_counts = []
            micro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            micro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            micro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)

        # Bug Fix / Turn-Completion Supervision Mask (#101):
        # (1) Problem: When training on a truncated prefix window (`s_start .. s_start + S_max < N_s`)
        #     of a >4-sentence answer, supervising `sent_counts == s + 1` as positive teaches
        #     `turn_stop_head` a spurious "always stop at sentence index 3" shortcut.
        # (2) Resolution: Gate positive `turn_stop` targets by `turn_ends_at_last_sent[b]` (defaulting
        #     to all-True when `None` for 100% backward compatibility) so non-terminal windows receive
        #     `0.0` `turn_stop` targets across all 4 sentences in the window.
        # (3) Caveat: Samplers slicing sliding windows from multi-sentence responses MUST pass
        #     `turn_ends_at_last_sent=(s_end == len(all_sents))`.
        if turn_ends_at_last_sent is None:
            turn_ends_b = torch.ones((bsz,), device=device, dtype=torch.bool)
        elif turn_ends_at_last_sent.dtype == torch.bool:
            turn_ends_b = turn_ends_at_last_sent.to(device=device).reshape(bsz)
        else:
            turn_ends_b = (
                turn_ends_at_last_sent.to(device=device, dtype=torch.float32).reshape(bsz) > 0.5
            )

        sent_counts = s_val.long().sum(dim=1)  # (B,)
        beat_counts = b_val.long().sum(dim=2)  # (B, S)

        h_ctx, u_ctx = self._encode_ctx_summary(ctx_z_raw, knowledge_pool=knowledge_pool)
        u_macro_gt_all = self.whitener.whiten_unit(sent_macro_z_raw.reshape(-1, self.d_z)).view(
            bsz, s_max, self.d_z
        )
        z_macro_wht_all = self.whitener.whiten(sent_macro_z_raw.reshape(-1, self.d_z)).view(
            bsz, s_max, self.d_z
        )
        u_beat_gt_all = self.whitener.whiten_unit(beat_z_raw.reshape(-1, self.d_z)).view(
            bsz, s_max, m_max, self.d_z
        )
        z_beat_wht_all = self.whitener.whiten(beat_z_raw.reshape(-1, self.d_z)).view(
            bsz, s_max, m_max, self.d_z
        )

        if t_macro > 0 and not self.flat_single_rate:
            u_macro_gt_steps = torch.stack(
                [u_macro_gt_all[:, s, :] for s in s_active_steps], dim=1
            )  # (B, T_macro, D)
            v_macro_gt_steps = macro_mask_dev.transpose(0, 1)  # (B, T_macro)
        else:
            u_macro_gt_steps = None
            v_macro_gt_steps = None

        if t_micro > 0:
            u_micro_gt_steps = torch.stack(
                [u_beat_gt_all[:, s, k, :] for (s, k) in b_active_coords], dim=1
            )  # (B, T_micro, D)
            v_micro_gt_steps = micro_mask_dev.transpose(0, 1)  # (B, T_micro)
        else:
            u_micro_gt_steps = None
            v_micro_gt_steps = None

        macro_states = self.macro_stream.init_state(bsz, device)
        micro_states = self.micro_stream.init_state(bsz, device)
        u_prev_macro = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        u_last_micro = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        u_prev_beat_global = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        zeros_u_batch = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)

        macro_nce_losses: List[torch.Tensor] = []
        micro_nce_losses: List[torch.Tensor] = []

        macro_z1_steps: List[torch.Tensor] = []
        macro_cond_steps: List[torch.Tensor] = []
        macro_uprev_steps: List[torch.Tensor] = []
        macro_umacro_steps: List[torch.Tensor] = []
        macro_mu_steps: List[torch.Tensor] = []
        macro_sig_steps: List[torch.Tensor] = []

        ts_h_steps: List[torch.Tensor] = []
        ts_um_steps: List[torch.Tensor] = []
        ts_uprev_steps: List[torch.Tensor] = []
        ts_target_steps: List[torch.Tensor] = []

        flat_ts_h_list: List[torch.Tensor] = []
        flat_ts_u_list: List[torch.Tensor] = []
        flat_ts_ctx_list: List[torch.Tensor] = []
        flat_ts_uprev_list: List[torch.Tensor] = []
        flat_ts_sidx_list: List[torch.Tensor] = []
        flat_ts_tgt_list: List[torch.Tensor] = []

        micro_z1_steps: List[torch.Tensor] = []
        micro_cond_steps: List[torch.Tensor] = []
        micro_uprev_steps: List[torch.Tensor] = []
        micro_umacro_steps: List[torch.Tensor] = []
        micro_mu_steps: List[torch.Tensor] = []
        micro_sig_steps: List[torch.Tensor] = []

        bs_hmicro_steps: List[torch.Tensor] = []
        bs_fuel_steps: List[torch.Tensor] = []
        bs_target_steps: List[torch.Tensor] = []

        use_selector = (
            knowledge_pool is not None
            and beat_target_ids is not None
            and beat_target_mask is not None
        )
        sel_zm_steps: List[torch.Tensor] = []
        sel_zc_steps: List[torch.Tensor] = []
        sel_tids_steps: List[torch.Tensor] = []
        sel_tmask_steps: List[torch.Tensor] = []

        cav_prob = float(scheduled_cavity_rollout_prob)
        macro_flat_cursor = 0
        micro_flat_cursor = 0
        t_mic = 0

        for t_mac, s in enumerate(s_active_steps):
            n_s = macro_active_counts[t_mac]
            active_s = s_val[:, s]
            idx_s = macro_b_dev[macro_flat_cursor : macro_flat_cursor + n_s]
            macro_flat_cursor += n_s

            h_macro_s, macro_cond_s, next_macro_states = self.step_macro(
                h_ctx, u_ctx, u_prev_macro, u_last_micro, s, macro_states
            )
            macro_states = [
                torch.where(active_s.view(bsz, 1, 1), ns, os_t)
                for ns, os_t in zip(next_macro_states, macro_states)
            ]

            u_macro_gt_s = u_macro_gt_all[:, s, :]
            z_macro_wht_s = z_macro_wht_all[:, s, :]

            if not self.flat_single_rate:
                # Single deduplicated macro prior call reused across NCE, cavity rollout & flow loss
                mu_macro_all, sig_macro_all = self.macro_flow_head.predict_prior(
                    macro_cond_s,
                    u_prev=(u_prev_macro if s > 0 else None),
                    u_macro=u_ctx,
                )
                macro_z1_steps.append(z_macro_wht_s)
                macro_cond_steps.append(macro_cond_s)
                macro_uprev_steps.append(u_prev_macro if s > 0 else zeros_u_batch)
                macro_umacro_steps.append(u_ctx)
                macro_mu_steps.append(mu_macro_all)
                macro_sig_steps.append(sig_macro_all)

                if n_s >= 2:
                    prev_m_sub = u_prev_macro[idx_s] if s > 0 else None
                    if t_mac > 0 and u_macro_gt_steps is not None and v_macro_gt_steps is not None:
                        mh_u = u_macro_gt_steps[idx_s, :t_mac, :]
                        mh_v = v_macro_gt_steps[idx_s, :t_mac]
                        macro_nce_losses.append(
                            self.anti_stag_nce(
                                mu_macro_all[idx_s],
                                u_macro_gt_s[idx_s],
                                u_hist=mh_u,
                                hist_mask=mh_v,
                                u_prev=prev_m_sub,
                            )
                        )
                    else:
                        macro_nce_losses.append(
                            self.anti_stag_nce(mu_macro_all[idx_s], u_macro_gt_s[idx_s])
                        )

                # Optional scheduled cavity perturbation on macro compass seen by micro stream
                if cav_prob > 0.0:
                    use_pred_m = (
                        torch.rand((bsz, 1), device=device) < cav_prob
                    ) & active_s.unsqueeze(-1)
                    u_macro_for_micro = torch.where(
                        use_pred_m,
                        _spherical_cavity_jitter_unit(mu_macro_all.detach()),
                        u_macro_gt_s,
                    )
                else:
                    u_macro_for_micro = u_macro_gt_s

                ts_h_steps.append(h_macro_s)
                ts_um_steps.append(u_macro_for_micro)
                ts_uprev_steps.append(u_prev_macro)
                ts_target_steps.append(((sent_counts == (s + 1)) & turn_ends_b).float())
            else:
                u_macro_for_micro = torch.zeros_like(u_macro_gt_s)

            u_cum_sum = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)

            for k in range(m_max):
                n_b = b_step_counts_cpu[s][k]
                if n_b == 0:
                    continue

                active_b = b_val[:, s, k]
                idx_b = micro_b_dev[micro_flat_cursor : micro_flat_cursor + n_b]
                micro_flat_cursor += n_b

                b_idx_tensor = torch.full(
                    (bsz,),
                    t_mic if self.flat_single_rate else k,
                    device=device,
                    dtype=torch.long,
                )
                h_micro_sk, micro_cond_sk, next_micro_states = self.step_micro(
                    h_ctx,
                    h_macro_s,
                    u_macro_for_micro,
                    u_prev_beat_global,
                    b_idx_tensor,
                    micro_states,
                )
                micro_states = [
                    torch.where(active_b.view(bsz, 1, 1), ns, os_t)
                    for ns, os_t in zip(next_micro_states, micro_states)
                ]

                u_gt_sk = u_beat_gt_all[:, s, k, :]
                z_wht_sk = z_beat_wht_all[:, s, k, :]
                has_prev_beat = (s > 0) or (k > 0)

                # Single deduplicated micro prior call reused across NCE, cavity rollout & flow loss
                mu_micro_all, sig_micro_all = self.micro_flow_head.predict_prior(
                    micro_cond_sk,
                    u_prev=(u_prev_beat_global if has_prev_beat else None),
                    u_macro=(None if self.flat_single_rate else u_macro_for_micro),
                )
                micro_z1_steps.append(z_wht_sk)
                micro_cond_steps.append(micro_cond_sk)
                micro_uprev_steps.append(
                    u_prev_beat_global if has_prev_beat else zeros_u_batch
                )
                if not self.flat_single_rate:
                    micro_umacro_steps.append(u_macro_for_micro)
                micro_mu_steps.append(mu_micro_all)
                micro_sig_steps.append(sig_micro_all)

                if n_b >= 2:
                    prev_b_sub = u_prev_beat_global[idx_b] if has_prev_beat else None
                    if t_mic > 0 and u_micro_gt_steps is not None and v_micro_gt_steps is not None:
                        bh_u = u_micro_gt_steps[idx_b, :t_mic, :]
                        bh_v = v_micro_gt_steps[idx_b, :t_mic]
                        micro_nce_losses.append(
                            self.anti_stag_nce(
                                mu_micro_all[idx_b],
                                u_gt_sk[idx_b],
                                u_hist=bh_u,
                                hist_mask=bh_v,
                                u_prev=prev_b_sub,
                            )
                        )
                    else:
                        micro_nce_losses.append(
                            self.anti_stag_nce(mu_micro_all[idx_b], u_gt_sk[idx_b])
                        )

                # Decide feedback vector (teacher-forced vs scheduled cavity on-policy)
                if cav_prob > 0.0:
                    use_cav = (
                        torch.rand((bsz, 1), device=device) < cav_prob
                    ) & active_b.unsqueeze(-1)
                    u_feedback = torch.where(
                        use_cav,
                        _spherical_cavity_jitter_unit(mu_micro_all.detach()),
                        u_gt_sk,
                    )
                else:
                    u_feedback = u_gt_sk

                u_prev_cum = u_cum_sum
                u_new_cum = torch.where(active_b.unsqueeze(-1), u_cum_sum + u_feedback, u_cum_sum)
                fuel = self.compute_fuel_gauge_features(
                    u_curr=u_feedback,
                    u_cum_sum=u_new_cum,
                    u_prev_cum_sum=u_prev_cum,
                    u_macro=u_macro_for_micro,
                    u_prev=u_prev_beat_global,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                )
                bs_hmicro_steps.append(h_micro_sk)
                bs_fuel_steps.append(fuel)
                bs_target_steps.append((beat_counts[:, s] == (k + 1)).float())

                if self.flat_single_rate:
                    end_mask_cpu = b_val_cpu[:, s, k] & (beat_counts_cpu[:, s] == (k + 1))
                    if bool(end_mask_cpu.any()):
                        idx_e = torch.nonzero(end_mask_cpu, as_tuple=False).squeeze(-1).to(
                            device=device, non_blocking=True
                        )
                        flat_ts_h_list.append(h_micro_sk[idx_e])
                        flat_ts_u_list.append(u_feedback[idx_e])
                        flat_ts_ctx_list.append(u_ctx[idx_e])
                        flat_ts_uprev_list.append(u_prev_beat_global[idx_e])
                        flat_ts_sidx_list.append(
                            torch.full((idx_e.numel(),), s, device=device, dtype=torch.long)
                        )
                        flat_ts_tgt_list.append(
                            ((sent_counts[idx_e] == (s + 1)) & turn_ends_b[idx_e]).float()
                        )

                if use_selector and beat_target_ids is not None and beat_target_mask is not None:
                    z_m_sel_full = (
                        z_wht_sk
                        if self.flat_single_rate
                        else self.whitener.unit_to_wht_shell(u_macro_for_micro)
                    )
                    sel_zm_steps.append(z_m_sel_full)
                    sel_zc_steps.append(z_wht_sk)
                    sel_tids_steps.append(beat_target_ids[:, s, k])
                    sel_tmask_steps.append(beat_target_mask[:, s, k])

                u_cum_sum = u_new_cum
                u_prev_beat_global = torch.where(
                    active_b.unsqueeze(-1), u_feedback, u_prev_beat_global
                )
                u_last_micro = torch.where(active_b.unsqueeze(-1), u_feedback, u_last_micro)
                t_mic += 1

            u_prev_macro = torch.where(active_s.unsqueeze(-1), u_macro_for_micro, u_prev_macro)

        zero = torch.zeros((), device=device, dtype=torch.float32)

        if (not self.flat_single_rate) and t_macro > 0:
            loss_macro_flow, _ = self.macro_flow_head.compute_loss_batched(
                z1_wht_steps=torch.stack(macro_z1_steps, dim=0),
                cond_steps=torch.stack(macro_cond_steps, dim=0),
                whitener=self.whitener,
                active_mask=macro_mask_dev,
                u_prev_steps=torch.stack(macro_uprev_steps, dim=0),
                u_macro_steps=torch.stack(macro_umacro_steps, dim=0),
                mu_u_steps=torch.stack(macro_mu_steps, dim=0),
                sigma_128_steps=torch.stack(macro_sig_steps, dim=0),
                step_idx=macro_t_dev,
                batch_idx=macro_b_dev,
                step_counts=macro_active_counts,
                return_metrics=False,
            )
        else:
            loss_macro_flow = zero

        loss_macro_nce = torch.stack(macro_nce_losses).mean() if macro_nce_losses else zero

        if t_micro > 0:
            loss_micro_flow, _ = self.micro_flow_head.compute_loss_batched(
                z1_wht_steps=torch.stack(micro_z1_steps, dim=0),
                cond_steps=torch.stack(micro_cond_steps, dim=0),
                whitener=self.whitener,
                active_mask=micro_mask_dev,
                u_prev_steps=torch.stack(micro_uprev_steps, dim=0),
                u_macro_steps=(
                    None if self.flat_single_rate else torch.stack(micro_umacro_steps, dim=0)
                ),
                mu_u_steps=torch.stack(micro_mu_steps, dim=0),
                sigma_128_steps=torch.stack(micro_sig_steps, dim=0),
                step_idx=micro_t_dev,
                batch_idx=micro_b_dev,
                step_counts=micro_active_counts,
                return_metrics=False,
            )
        else:
            loss_micro_flow = zero

        loss_micro_nce = torch.stack(micro_nce_losses).mean() if micro_nce_losses else zero

        if t_micro > 0:
            bs_h_all = torch.stack(bs_hmicro_steps, dim=0)[micro_t_dev, micro_b_dev]
            bs_fuel_all = torch.stack(bs_fuel_steps, dim=0)[micro_t_dev, micro_b_dev]
            bs_tgts_all = torch.stack(bs_target_steps, dim=0)[micro_t_dev, micro_b_dev]
            bs_logits_all = self.predict_beat_stop_logit(bs_h_all, bs_fuel_all)
            loss_beat_stop = _balanced_bce_with_logits(bs_logits_all, bs_tgts_all)
        else:
            loss_beat_stop = zero

        if (not self.flat_single_rate) and t_macro > 0:
            s_active_dev = torch.tensor(s_active_steps, device=device, dtype=torch.long)
            ts_h_all = torch.stack(ts_h_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_um_all = torch.stack(ts_um_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_uprev_all = torch.stack(ts_uprev_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_ctx_all = u_ctx[macro_b_dev]
            ts_sidx_all = s_active_dev[macro_t_dev]
            ts_all_targets = torch.stack(ts_target_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_all_logits = self.predict_turn_stop_logit(
                ts_h_all, ts_um_all, ts_ctx_all, ts_uprev_all, ts_sidx_all
            )
            loss_turn_stop = _balanced_bce_with_logits(ts_all_logits, ts_all_targets)
            ts_pos_targets = float(ts_all_targets.detach().sum().item())
        elif self.flat_single_rate and flat_ts_h_list:
            ts_all_logits = self.predict_turn_stop_logit(
                torch.cat(flat_ts_h_list, dim=0),
                torch.cat(flat_ts_u_list, dim=0),
                torch.cat(flat_ts_ctx_list, dim=0),
                torch.cat(flat_ts_uprev_list, dim=0),
                torch.cat(flat_ts_sidx_list, dim=0),
            )
            ts_all_targets = torch.cat(flat_ts_tgt_list, dim=0)
            loss_turn_stop = _balanced_bce_with_logits(ts_all_logits, ts_all_targets)
            ts_pos_targets = float(ts_all_targets.detach().sum().item())
        else:
            loss_turn_stop = zero
            ts_pos_targets = 0.0

        if use_selector and knowledge_pool is not None and t_micro > 0:
            loss_selector = self.knowledge_selector.compute_alignment_loss_batched(
                z_macro_wht_steps=torch.stack(sel_zm_steps, dim=0),
                z_chunk_wht_steps=torch.stack(sel_zc_steps, dim=0),
                pool=knowledge_pool,
                target_ids_steps=torch.stack(sel_tids_steps, dim=0),
                target_valid_mask_steps=torch.stack(sel_tmask_steps, dim=0),
                active_mask=micro_mask_dev,
                vocab_size=vocab_size,
                step_idx=micro_t_dev,
                batch_idx=micro_b_dev,
            )
        else:
            loss_selector = zero

        total = (
            1.0 * loss_micro_flow
            + 0.35 * loss_micro_nce
            + 0.75 * loss_macro_flow
            + 0.25 * loss_macro_nce
            + 0.60 * loss_beat_stop
            + 0.50 * loss_turn_stop
            + 0.30 * loss_selector
        )
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_micro_flow": float(loss_micro_flow.detach().item()),
            "loss_micro_nce": float(loss_micro_nce.detach().item()),
            "loss_macro_flow": float(loss_macro_flow.detach().item()),
            "loss_macro_nce": float(loss_macro_nce.detach().item()),
            "loss_beat_stop": float(loss_beat_stop.detach().item()),
            "loss_turn_stop": float(loss_turn_stop.detach().item()),
            "loss_selector": float(loss_selector.detach().item()),
            "turn_stop_pos_targets": ts_pos_targets,
        }

    @torch.no_grad()
    def rollout_bicameral_closed_loop(
        self,
        prompt_texts: Sequence[str],
        left_brain_bundle: Dict[str, Any],
        encoder: Any,
        tokenizer: Any,
        external_knowledge_texts: Optional[Sequence[Sequence[str]]] = None,
        max_total_beats: int = 8,
        max_sentences: int = 4,
        max_beats_per_sent: int = 6,
        beat_stop_threshold: float = 0.50,
        turn_stop_threshold: float = 0.50,
        feedback_mode: str = "p1_reencode",
        poison_active_pool_with_self: bool = False,
        force_full_beats: bool = False,
        k_simplex_candidates: int = 2,
        num_rounds: int = 4,
        ode_steps_per_round: int = 6,
        flow_steps: int = 8,
        max_ctx_len: int = 96,
        max_active_len: int = 192,
        deterministic_right_brain: bool = False,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Execute multi-sentence, multi-beat closed-loop generation driving `SimplexFlowBrocaV43`."""
        if feedback_mode not in ("p1_reencode", "latent_direct"):
            raise ValueError(f"Unsupported feedback_mode={feedback_mode!r}")

        was_training = self.training
        self.eval()

        broca: SimplexFlowBrocaV43 = left_brain_bundle["broca"]
        len_pred: Optional[AnchorV4ChunkLengthPredictor] = left_brain_bundle.get("length_predictor")
        lb_cfg: Dict[str, Any] = left_brain_bundle.get("config", {})
        warm_start_t = float(lb_cfg.get("warm_start_t", 0.35))
        max_canvas_len = int(lb_cfg.get("max_canvas_len", 16))
        canvas_margin = int(lb_cfg.get("canvas_margin", 4))

        device = next(self.parameters()).device
        bsz = len(prompt_texts)
        pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        unk_id = int(getattr(tokenizer, "unk_token_id", 0))

        # Encode prompt_texts once for Right-Brain turn context
        ctx_id_seqs: List[List[int]] = []
        for txt in prompt_texts:
            ids = tokenizer.encode(txt or "", add_special_tokens=False)[-max_ctx_len:]
            ctx_id_seqs.append(ids if ids else [unk_id])
        c_max = max(max((len(s) for s in ctx_id_seqs), default=1), 1)
        ctx_ids_init = torch.full((bsz, c_max), pad_id, device=device, dtype=torch.long)
        for i, seq in enumerate(ctx_id_seqs):
            ctx_ids_init[i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
        ctx_mask_init = (ctx_ids_init != pad_id).float()
        ctx_z_raw = encoder.encode_dual(
            ctx_ids_init, attention_mask=ctx_mask_init, return_hidden=False
        )["z_god"].float()

        # Build immutable FrozenKnowledgePool ONCE at turn start (#039 compliant)
        frozen_pool = FrozenKnowledgePool.build_from_turn_inputs(
            prompt_texts=prompt_texts,
            external_knowledge_texts=external_knowledge_texts,
            encoder=encoder,
            tokenizer=tokenizer,
            whitener=self.whitener,
            device=device,
            pad_token_id=pad_id,
            source_tag="turn_start_frozen",
        )
        h_ctx, u_ctx = self._encode_ctx_summary(ctx_z_raw, knowledge_pool=frozen_pool)

        macro_states = self.macro_stream.init_state(bsz, device)
        micro_states = self.micro_stream.init_state(bsz, device)
        u_prev_macro = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        u_last_micro = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        u_prev_beat = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        u_cum_sum = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)

        sent_idx = [0 for _ in range(bsz)]
        beat_in_sent = [0 for _ in range(bsz)]
        needs_new_macro = [True for _ in range(bsz)]
        turn_stopped = [False for _ in range(bsz)]
        first_stop_beat = [int(max_total_beats) + 1 for _ in range(bsz)]

        h_macro_cur = torch.zeros((bsz, self.d_mamba), device=device, dtype=torch.float32)
        u_macro_cur = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        z_macro_wht_cur = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        turn_stop_prob_cur = torch.zeros(bsz, device=device, dtype=torch.float32)

        rb_gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
        if rb_gen is not None:
            rb_gen.manual_seed(int(seed))

        spoken_all_beats: List[List[str]] = [[] for _ in range(bsz)]
        spoken_natural_beats: List[List[str]] = [[] for _ in range(bsz)]
        beat_traces: List[Dict[str, Any]] = []

        for t_beat in range(int(max_total_beats)):
            # Step Slow Clock for items entering a new sentence
            need_mask = torch.tensor(needs_new_macro, device=device, dtype=torch.bool)
            if bool(need_mask.any()) and not self.flat_single_rate:
                idx_m = torch.nonzero(need_mask, as_tuple=False).squeeze(-1)
                # Use representative sentence index per item via individual/grouped step
                for b_i in idx_m.tolist():
                    sb = slice(b_i, b_i + 1)
                    st_sub = [st[sb] for st in macro_states]
                    hm, mc, next_st = self.step_macro(
                        h_ctx[sb],
                        u_ctx[sb],
                        u_prev_macro[sb],
                        u_last_micro[sb],
                        sent_idx[b_i],
                        st_sub,
                    )
                    for l_idx in range(len(macro_states)):
                        macro_states[l_idx][sb] = next_st[l_idx]
                    m_out = self.macro_flow_head.sample(
                        mc,
                        self.whitener,
                        u_prev=(u_prev_macro[sb] if sent_idx[b_i] > 0 else None),
                        u_macro=u_ctx[sb],
                        steps=flow_steps,
                        deterministic=deterministic_right_brain,
                        generator=rb_gen,
                    )
                    u_m_new = m_out["u_pred"]
                    ts_logit = self.predict_turn_stop_logit(
                        hm, u_m_new, u_ctx[sb], u_prev_macro[sb], sent_idx[b_i]
                    )
                    h_macro_cur[sb] = hm
                    u_macro_cur[sb] = u_m_new
                    z_macro_wht_cur[sb] = m_out["z_wht_exact"]
                    turn_stop_prob_cur[sb] = torch.sigmoid(ts_logit)
                    u_cum_sum[sb] = 0.0
                    needs_new_macro[b_i] = False

            # Step Fast Clock across batch
            b_idx_t = torch.tensor(
                [t_beat if self.flat_single_rate else min(k_s, self.max_beats_per_sent - 1) for k_s in beat_in_sent],
                device=device,
                dtype=torch.long,
            )
            h_micro, micro_cond, micro_states = self.step_micro(
                h_ctx, h_macro_cur, u_macro_cur, u_prev_beat, b_idx_t, micro_states
            )
            prev_for_flow = u_prev_beat if t_beat > 0 else None
            macro_for_flow = None if self.flat_single_rate else u_macro_cur
            micro_out = self.micro_flow_head.sample(
                micro_cond,
                self.whitener,
                u_prev=prev_for_flow,
                u_macro=macro_for_flow,
                steps=flow_steps,
                deterministic=deterministic_right_brain,
                generator=rb_gen,
            )
            z_chunk_raw = micro_out["z_raw_sphere"]
            z_chunk_wht = micro_out["z_wht_exact"]
            u_pred_curr = micro_out["u_pred"]

            # Active span selection: pure FrozenKnowledgePool vs explicit #039 poisoned self-append control
            z_macro_sel = z_chunk_wht if self.flat_single_rate else z_macro_wht_cur
            if not poison_active_pool_with_self:
                a_tokens, a_ids, a_mask, sel_info = self.knowledge_selector.select_and_pack(
                    z_macro_sel,
                    z_chunk_wht,
                    frozen_pool,
                    max_active_len=max_active_len,
                    pad_token_id=pad_id,
                )
            else:
                # Negative-control ablation ONLY (#039): contaminate active pointer pool with self-generated text
                poisoned_ids_list: List[List[int]] = []
                for b_i in range(bsz):
                    comb = (prompt_texts[b_i] or "") + "".join(spoken_all_beats[b_i])
                    raw_p = tokenizer.encode(comb, add_special_tokens=False)[-max_active_len:]
                    poisoned_ids_list.append(raw_p)
                p_max = max(max((len(x) for x in poisoned_ids_list), default=0), 1)
                a_ids = torch.full((bsz, p_max), pad_id, device=device, dtype=torch.long)
                a_mask = torch.zeros((bsz, p_max), device=device, dtype=torch.bool)
                for b_i, seq in enumerate(poisoned_ids_list):
                    if seq:
                        a_ids[b_i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
                        a_mask[b_i, : len(seq)] = True
                if bool(a_mask.any()):
                    enc_p = encoder.encode_dual(
                        a_ids, attention_mask=a_mask.float(), return_hidden=True
                    )
                    a_tokens = enc_p["h_tokens"].float() * a_mask.unsqueeze(-1).float()
                else:
                    a_tokens = torch.zeros(
                        (bsz, p_max, int(getattr(encoder, "d_model", self.d_z))),
                        device=device,
                        dtype=torch.float32,
                    )
                sel_info = {"sink_prob": torch.zeros(bsz, device=device)}

            # Encode causal running prefix context for SimplexFlowBrocaV43
            pfx_seqs: List[List[int]] = []
            for b_i in range(bsz):
                pfx_txt = (prompt_texts[b_i] or "") + "".join(spoken_all_beats[b_i])
                p_ids = tokenizer.encode(pfx_txt, add_special_tokens=False)[-max_ctx_len:]
                pfx_seqs.append(p_ids if p_ids else [unk_id])
            p_len_max = max(max((len(s) for s in pfx_seqs), default=1), 1)
            pfx_ids = torch.full((bsz, p_len_max), pad_id, device=device, dtype=torch.long)
            for b_i, seq in enumerate(pfx_seqs):
                pfx_ids[b_i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            pfx_mask = pfx_ids != pad_id
            ctx_tokens = encoder.encode_tokens(pfx_ids, attention_mask=pfx_mask.float()).float()

            has_macro_t = torch.full(
                (bsz,), 0.0 if self.flat_single_rate else 1.0, device=device, dtype=torch.float32
            )
            broca_b_idx = torch.tensor(
                [min(k_s, int(broca.max_beats) - 1) for k_s in beat_in_sent],
                device=device,
                dtype=torch.long,
            )
            dec_out = sample_simplex_best_of_k_p1(
                model=broca,
                length_predictor=len_pred,
                encoder=encoder,
                tokenizer=tokenizer,
                z_chunk_raw=z_chunk_raw,
                z_chunk_wht=z_chunk_wht,
                z_macro_wht=(None if self.flat_single_rate else z_macro_wht_cur),
                has_macro=has_macro_t,
                beat_idx=broca_b_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=pfx_mask,
                a_tokens=a_tokens,
                a_ids=a_ids,
                a_mask=a_mask,
                k_candidates=max(1, int(k_simplex_candidates)),
                num_rounds=num_rounds,
                ode_steps_per_round=ode_steps_per_round,
                warm_start_t=warm_start_t,
                revision_enabled=True,
                use_utf8_viterbi=True,
                canvas_margin=canvas_margin,
                max_canvas_len=max_canvas_len,
                pad_token_id=pad_id,
                seed=int(seed) + t_beat * 10007,
            )

            gen_ids = dec_out["gen_ids"]
            gen_lens = dec_out["gen_lens"]
            gen_texts: List[str] = list(dec_out["gen_texts"])
            gen_mask = (
                torch.arange(gen_ids.size(1), device=device).unsqueeze(0) < gen_lens.unsqueeze(1)
            ).float()
            z_rt_raw = encoder.encode_dual(
                gen_ids, attention_mask=gen_mask, return_hidden=False
            )["z_god"].float()
            u_rt = self.whitener.whiten_unit(z_rt_raw)
            rt_cos = F.cosine_similarity(z_rt_raw, z_chunk_raw, dim=-1, eps=1e-6)

            u_feedback = u_rt if feedback_mode == "p1_reencode" else u_pred_curr
            cos_vs_prev = (
                (u_feedback * u_prev_beat).sum(dim=-1)
                if t_beat > 0
                else torch.zeros(bsz, device=device, dtype=torch.float32)
            )
            cos_vs_ctx = (u_feedback * u_ctx).sum(dim=-1)

            u_prev_cum = u_cum_sum.clone()
            u_cum_sum = u_cum_sum + u_feedback
            fuel = self.compute_fuel_gauge_features(
                u_curr=u_feedback,
                u_cum_sum=u_cum_sum,
                u_prev_cum_sum=u_prev_cum,
                u_macro=u_macro_cur,
                u_prev=u_prev_beat,
                beat_idx=torch.tensor(beat_in_sent, device=device, dtype=torch.long),
            )
            bs_prob = torch.sigmoid(self.predict_beat_stop_logit(h_micro, fuel))
            if self.flat_single_rate:
                flat_ts_logit = self.predict_turn_stop_logit(
                    h_micro, u_feedback, u_ctx, u_prev_beat, 0
                )
                turn_stop_prob_cur = torch.sigmoid(flat_ts_logit)

            beat_boundary_flags: List[bool] = []
            turn_boundary_flags: List[bool] = []
            for b_i in range(bsz):
                txt_b = gen_texts[b_i]
                spoken_all_beats[b_i].append(txt_b)
                if not turn_stopped[b_i]:
                    spoken_natural_beats[b_i].append(txt_b)

                b_stop = (float(bs_prob[b_i].item()) >= float(beat_stop_threshold)) or (
                    beat_in_sent[b_i] + 1 >= int(max_beats_per_sent)
                )
                t_stop = False
                if b_stop and (
                    float(turn_stop_prob_cur[b_i].item()) >= float(turn_stop_threshold)
                    or (sent_idx[b_i] + 1 >= int(max_sentences))
                ):
                    t_stop = True

                beat_boundary_flags.append(bool(b_stop))
                turn_boundary_flags.append(bool(t_stop))

                if t_stop and not turn_stopped[b_i]:
                    turn_stopped[b_i] = True
                    first_stop_beat[b_i] = t_beat + 1

                if b_stop:
                    if not self.flat_single_rate:
                        u_prev_macro[b_i] = u_macro_cur[b_i]
                        u_last_micro[b_i] = u_feedback[b_i]
                        needs_new_macro[b_i] = True
                    sent_idx[b_i] += 1
                    beat_in_sent[b_i] = 0
                else:
                    beat_in_sent[b_i] += 1

            u_prev_beat = u_feedback

            beat_traces.append(
                {
                    "beat_step": t_beat + 1,
                    "texts": gen_texts,
                    "gen_ids": gen_ids.detach().cpu(),
                    "gen_lens": gen_lens.detach().cpu(),
                    "rt_cos": rt_cos.detach().cpu(),
                    "cos_vs_prev": cos_vs_prev.detach().cpu(),
                    "cos_vs_ctx": cos_vs_ctx.detach().cpu(),
                    "beat_stop_prob": bs_prob.detach().cpu(),
                    "turn_stop_prob": turn_stop_prob_cur.detach().cpu().clone(),
                    "mean_p_copy": float(dec_out.get("mean_p_copy", 0.0)),
                    "n_utf8_repairs": int(dec_out.get("n_utf8_repairs", 0)),
                    "sink_prob": sel_info["sink_prob"].detach().cpu(),
                    "sent_boundary": beat_boundary_flags,
                    "turn_boundary": turn_boundary_flags,
                }
            )

            if (not force_full_beats) and all(turn_stopped):
                break

        if was_training:
            self.train()

        return {
            "natural_texts": ["".join(bs) for bs in spoken_natural_beats],
            "full_8beat_texts": ["".join(bs) for bs in spoken_all_beats],
            "spoken_all_beats": spoken_all_beats,
            "spoken_natural_beats": spoken_natural_beats,
            "turn_stopped": turn_stopped,
            "first_stop_beat": first_stop_beat,
            "runaway_rate": float(sum(1 for s in turn_stopped if not s)) / float(max(bsz, 1)),
            "beat_traces": beat_traces,
        }


Phase5V5RightBrain = DualRateMambaPlannerV5


def load_frozen_simplex_broca_v43(
    p4_ckpt: str,
    p1_bundle: Optional[Dict[str, Any]] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load frozen `SimplexFlowBrocaV43` + `AnchorV4ChunkLengthPredictor` from `.pt` (#097) or `.safetensors` (#098)."""
    dev = torch.device(device)
    if not p4_ckpt or not os.path.exists(p4_ckpt):
        raise FileNotFoundError(f"Phase 4 v4.3 checkpoint not found: {p4_ckpt}")

    sf_path: Optional[str] = None
    cfg_path: Optional[str] = None
    pt_path: Optional[str] = None

    if os.path.isdir(p4_ckpt):
        for fn in sorted(os.listdir(p4_ckpt)):
            full = os.path.join(p4_ckpt, fn)
            if fn.endswith(".safetensors") and os.path.isfile(full):
                sf_path = full
            elif fn.endswith("_config.json") or fn == "config.json":
                cfg_path = full
            elif fn.endswith(".pt") and "simplex" in fn and os.path.isfile(full):
                pt_path = full
    elif p4_ckpt.endswith(".safetensors"):
        sf_path = p4_ckpt
        stem = p4_ckpt[: -len(".safetensors")]
        for cand in (f"{stem}_config.json", os.path.join(os.path.dirname(p4_ckpt), "config.json")):
            if os.path.isfile(cand):
                cfg_path = cand
                break
    else:
        pt_path = p4_ckpt

    tok_emb_unit = None if p1_bundle is None else p1_bundle.get("tok_emb_unit")

    if sf_path is not None:
        from safetensors.torch import load_file as load_safetensors_file

        tensors = load_safetensors_file(sf_path)
        cfg: Dict[str, Any] = {}
        if cfg_path is not None and os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = dict(json.load(f))

        model_sd = {
            k[len("model.") :]: v.float() for k, v in tensors.items() if k.startswith("model.")
        }
        len_sd = {
            k[len("len_pred.") :]: v.float()
            for k, v in tensors.items()
            if k.startswith("len_pred.")
        }
        stats: Dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            if k.startswith("stats."):
                stats[k[len("stats.") :]] = v.float()

        # Infer architectural fallback dimensions directly from state_dict if config JSON is absent
        vocab_size = int(cfg.get("vocab_size", model_sd["vocab_emb"].shape[0]))
        d_flow = int(cfg.get("d_flow", model_sd["vocab_emb"].shape[1]))
        d_model = int(cfg.get("d_model", model_sd["tok_emb_unit"].shape[1]))
        d_z = int(cfg.get("d_z", model_sd["chunk_intent_proj.weight"].shape[1]))
        d_macro = int(cfg.get("d_macro", model_sd["macro_feat_proj.weight"].shape[1]))
        d_ctx = int(cfg.get("d_ctx", model_sd["ctx_proj.weight"].shape[1]))
        d_ptr = int(cfg.get("d_ptr", model_sd["span_pointer.q_proj.weight"].shape[0]))
        max_beats = int(cfg.get("max_beats", model_sd["beat_emb.weight"].shape[0]))
        block_idxs = {
            int(k.split(".")[1]) for k in model_sd.keys() if k.startswith("blocks.")
        }
        n_layers = int(cfg.get("n_layers", (max(block_idxs) + 1) if block_idxs else 6))
        if "n_heads" in cfg:
            n_heads = int(cfg["n_heads"])
        elif "blocks.0.sa_q_norm.weight" in model_sd:
            head_dim = int(model_sd["blocks.0.sa_q_norm.weight"].shape[0])
            n_heads = max(1, d_flow // max(head_dim, 1))
        else:
            n_heads = 8 if d_flow % 8 == 0 else max(1, d_flow // 32)
        simplex_gamma = float(cfg.get("simplex_gamma", 4.0))
        simplex_tau = float(cfg.get("simplex_tau", 0.20))
        inferred_stabilize_bf16 = (
            ("cond_norm.weight" in model_sd)
            or ("kv_norm.weight" in model_sd)
            or any(".sa_q_norm." in k for k in model_sd.keys())
        )
        stabilize_bf16 = bool(cfg.get("stabilize_bf16", inferred_stabilize_bf16))
        ckpt_format = "safetensors"
    elif pt_path is not None:
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        cfg = dict(raw.get("config", {}))
        model_sd = {k: v.float() for k, v in raw["model_state_dict"].items()}
        len_sd = {k: v.float() for k, v in raw.get("length_predictor_state_dict", {}).items()}
        stats = {k: v.float() for k, v in raw.get("stats", {}).items()}

        vocab_size = int(cfg.get("vocab_size", model_sd["vocab_emb"].shape[0]))
        d_flow = int(cfg.get("d_flow", model_sd["vocab_emb"].shape[1]))
        d_model = int(cfg.get("d_model", model_sd["tok_emb_unit"].shape[1]))
        d_z = int(cfg.get("d_z", model_sd["chunk_intent_proj.weight"].shape[1]))
        d_macro = int(cfg.get("d_macro", model_sd["macro_feat_proj.weight"].shape[1]))
        d_ctx = int(cfg.get("d_ctx", model_sd["ctx_proj.weight"].shape[1]))
        d_ptr = int(cfg.get("d_ptr", model_sd["span_pointer.q_proj.weight"].shape[0]))
        max_beats = int(cfg.get("max_beats", model_sd["beat_emb.weight"].shape[0]))
        n_layers = int(cfg.get("n_layers", 6))
        n_heads = int(cfg.get("n_heads", 8 if d_flow % 8 == 0 else max(1, d_flow // 32)))
        simplex_gamma = float(cfg.get("simplex_gamma", 4.0))
        simplex_tau = float(cfg.get("simplex_tau", 0.20))
        inferred_stabilize_bf16 = (
            ("cond_norm.weight" in model_sd)
            or ("kv_norm.weight" in model_sd)
            or any(".sa_q_norm." in k for k in model_sd.keys())
        )
        stabilize_bf16 = bool(cfg.get("stabilize_bf16", inferred_stabilize_bf16))
        ckpt_format = "pt"
    else:
        raise FileNotFoundError(f"No valid .pt or .safetensors checkpoint found in: {p4_ckpt}")

    cfg.setdefault("stabilize_bf16", stabilize_bf16)

    broca = SimplexFlowBrocaV43(
        d_z=d_z,
        d_model=d_model,
        d_macro=d_macro,
        d_ctx=d_ctx,
        d_flow=d_flow,
        d_ptr=d_ptr,
        n_layers=n_layers,
        n_heads=n_heads,
        vocab_size=vocab_size,
        max_beats=max_beats,
        simplex_gamma=simplex_gamma,
        simplex_tau=simplex_tau,
        tok_emb_unit=tok_emb_unit,
        stabilize_bf16=stabilize_bf16,
    )
    broca.load_state_dict(model_sd, strict=True)
    broca = broca.float().to(dev).eval()
    for p in broca.parameters():
        p.requires_grad_(False)

    len_pred: Optional[AnchorV4ChunkLengthPredictor] = None
    if len_sd:
        lp_hidden = int(len_sd["mlp.0.weight"].shape[0])
        d_beat = int(len_sd["beat_emb.weight"].shape[1])
        len_pred = AnchorV4ChunkLengthPredictor(
            d_z=d_z,
            d_model=d_model,
            d_macro=d_macro,
            d_ctx=d_ctx,
            d_beat=d_beat,
            hidden_dim=lp_hidden,
            max_beats=max_beats,
        )
        len_pred.load_state_dict(len_sd, strict=True)
        len_pred = len_pred.float().to(dev).eval()
        for p in len_pred.parameters():
            p.requires_grad_(False)

    if "g_mean" not in stats:
        stats["g_mean"] = torch.zeros(d_z, dtype=torch.float32)
    if "g_std" not in stats:
        stats["g_std"] = torch.ones(d_z, dtype=torch.float32)

    return {
        "broca": broca,
        "length_predictor": len_pred,
        "stats": stats,
        "config": cfg,
        "format": ckpt_format,
    }


def export_phase5_v5_safetensors(
    out_dir: str,
    planner: DualRateMambaPlannerV5,
    config_extra: Optional[Dict[str, Any]] = None,
    filename_stem: str = "phase5_v5_right_brain_1p6m",
) -> Tuple[str, str]:
    """Atomically export `DualRateMambaPlannerV5` (`planner.*` parameters & buffers) to `.safetensors` + `_config.json`."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    sf_path = os.path.join(out_dir, f"{filename_stem}.safetensors")
    cfg_path = os.path.join(out_dir, f"{filename_stem}_config.json")

    tensors: Dict[str, torch.Tensor] = {}
    for k, v in planner.state_dict().items():
        tensors[f"planner.{k}"] = v.detach().cpu().clone().contiguous()

    # Explicitly guarantee critical whitener & mode-balancing buffers are present
    required_buffers = {
        "planner.whitener.g_mean": planner.whitener.g_mean,
        "planner.whitener.g_std": planner.whitener.g_std,
        "planner.whitener.principal_basis": planner.whitener.principal_basis,
        "planner.macro_flow_head.branch_load_ema": planner.macro_flow_head.branch_load_ema,
        "planner.micro_flow_head.branch_load_ema": planner.micro_flow_head.branch_load_ema,
    }
    for req_k, req_buf in required_buffers.items():
        if req_k not in tensors:
            tensors[req_k] = req_buf.detach().cpu().clone().contiguous()

    tmp_sf = f"{sf_path}.tmp"
    save_file(tensors, tmp_sf)
    os.replace(tmp_sf, sf_path)

    cfg: Dict[str, Any] = planner.get_config()
    cfg.setdefault("beat_stop_threshold", 0.50)
    cfg.setdefault("turn_stop_threshold", 0.50)
    if config_extra is not None:
        cfg.update(dict(config_extra))

    tmp_cfg = f"{cfg_path}.tmp"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp_cfg, cfg_path)

    return sf_path, cfg_path


def load_phase5_v5_right_brain(
    ckpt_path: str,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load `Phase5V5RightBrain` (`DualRateMambaPlannerV5`) from `.safetensors` (+ `_config.json`) or `.pt` resume checkpoint."""
    dev = torch.device(device)
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Phase 5 v5 checkpoint not found: {ckpt_path}")

    sf_path: Optional[str] = None
    cfg_path: Optional[str] = None
    pt_path: Optional[str] = None

    if os.path.isdir(ckpt_path):
        for fn in sorted(os.listdir(ckpt_path)):
            full = os.path.join(ckpt_path, fn)
            if fn.endswith(".safetensors") and os.path.isfile(full):
                sf_path = full
            elif (fn.endswith("_config.json") or fn == "config.json") and os.path.isfile(full):
                cfg_path = full
            elif fn.endswith(".pt") and ("resume" in fn or "phase5" in fn) and os.path.isfile(full):
                pt_path = full
        if sf_path is not None:
            stem = sf_path[: -len(".safetensors")]
            exact_cfg = f"{stem}_config.json"
            if os.path.isfile(exact_cfg):
                cfg_path = exact_cfg
    elif ckpt_path.endswith(".safetensors"):
        sf_path = ckpt_path
        stem = ckpt_path[: -len(".safetensors")]
        for cand in (f"{stem}_config.json", os.path.join(os.path.dirname(ckpt_path), "config.json")):
            if os.path.isfile(cand):
                cfg_path = cand
                break
    else:
        pt_path = ckpt_path

    cfg: Dict[str, Any] = {}
    beat_stop_thr: float = 0.50
    turn_stop_thr: float = 0.50

    if sf_path is not None:
        from safetensors.torch import load_file as load_safetensors_file

        tensors = load_safetensors_file(sf_path)
        if cfg_path is not None and os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = dict(json.load(f))
        if any(k.startswith("planner.") for k in tensors.keys()):
            planner_sd = {
                k[len("planner.") :]: v.float()
                for k, v in tensors.items()
                if k.startswith("planner.")
            }
        else:
            planner_sd = {k: v.float() for k, v in tensors.items()}
        beat_stop_thr = float(cfg.get("beat_stop_threshold", 0.50))
        turn_stop_thr = float(cfg.get("turn_stop_threshold", 0.50))
        ckpt_format = "safetensors"
    elif pt_path is not None:
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            if isinstance(raw.get("config"), dict):
                cfg = dict(raw["config"])
            raw_sd = (
                raw.get("planner_state_dict")
                or raw.get("model_state_dict")
                or raw.get("state_dict")
                or raw
            )
            beat_stop_thr = float(
                raw.get("beat_stop_threshold", cfg.get("beat_stop_threshold", 0.50))
            )
            turn_stop_thr = float(
                raw.get("turn_stop_threshold", cfg.get("turn_stop_threshold", 0.50))
            )
        else:
            raise ValueError(f"Unsupported checkpoint payload in {pt_path}: {type(raw)!r}")
        planner_sd = {
            (k[len("planner.") :] if k.startswith("planner.") else k): v.float()
            for k, v in raw_sd.items()
        }
        ckpt_format = "pt"
    else:
        raise FileNotFoundError(f"No valid .safetensors or .pt checkpoint found in: {ckpt_path}")

    # Infer architectural parameters cleanly if sidecar config JSON is omitted
    d_z = int(cfg.get("d_z", planner_sd["whitener.g_mean"].shape[0]))
    principal_rank = int(cfg.get("principal_rank", planner_sd["whitener.principal_basis"].shape[1]))
    d_mamba = int(cfg.get("d_mamba", planner_sd["ctx_proj.1.weight"].shape[0]))
    cond_dim = int(cfg.get("cond_dim", planner_sd["micro_cond_proj.1.weight"].shape[0]))
    num_modes = int(cfg.get("num_modes", planner_sd["micro_flow_head.mode_queries"].shape[0]))
    macro_layer_idxs = {
        int(k.split(".")[2]) for k in planner_sd.keys() if k.startswith("macro_stream.layers.")
    }
    micro_layer_idxs = {
        int(k.split(".")[2]) for k in planner_sd.keys() if k.startswith("micro_stream.layers.")
    }
    flow_layer_idxs = {
        int(k.split(".")[3])
        for k in planner_sd.keys()
        if k.startswith("micro_flow_head.vel_net.blocks.")
    }
    num_macro_layers = int(
        cfg.get("num_macro_layers", (max(macro_layer_idxs) + 1) if macro_layer_idxs else 4)
    )
    num_micro_layers = int(
        cfg.get("num_micro_layers", (max(micro_layer_idxs) + 1) if micro_layer_idxs else 4)
    )
    num_flow_layers = int(
        cfg.get("num_flow_layers", (max(flow_layer_idxs) + 1) if flow_layer_idxs else 4)
    )
    train_ode_steps = int(cfg.get("train_ode_steps", 4))
    max_beats_per_sent = int(
        cfg.get("max_beats_per_sent", planner_sd["beat_emb.weight"].shape[0])
    )
    use_fuel_gauge = bool(cfg.get("use_fuel_gauge", True))
    flat_single_rate = bool(cfg.get("flat_single_rate", False))
    d_sel = int(cfg.get("d_sel", planner_sd["knowledge_selector.q_proj.weight"].shape[0]))

    planner = DualRateMambaPlannerV5(
        d_z=d_z,
        d_mamba=d_mamba,
        cond_dim=cond_dim,
        principal_rank=principal_rank,
        num_modes=num_modes,
        num_macro_layers=num_macro_layers,
        num_micro_layers=num_micro_layers,
        num_flow_layers=num_flow_layers,
        train_ode_steps=train_ode_steps,
        max_beats_per_sent=max_beats_per_sent,
        use_fuel_gauge=use_fuel_gauge,
        flat_single_rate=flat_single_rate,
        d_sel=d_sel,
    )
    planner.load_state_dict(planner_sd, strict=True)
    planner = planner.float().to(dev).eval()

    cfg.setdefault("d_z", d_z)
    cfg.setdefault("d_mamba", d_mamba)
    cfg.setdefault("cond_dim", cond_dim)
    cfg.setdefault("principal_rank", principal_rank)
    cfg.setdefault("num_modes", num_modes)
    cfg.setdefault("num_macro_layers", num_macro_layers)
    cfg.setdefault("num_micro_layers", num_micro_layers)
    cfg.setdefault("num_flow_layers", num_flow_layers)
    cfg.setdefault("train_ode_steps", train_ode_steps)
    cfg.setdefault("max_beats_per_sent", max_beats_per_sent)
    cfg.setdefault("use_fuel_gauge", use_fuel_gauge)
    cfg.setdefault("flat_single_rate", flat_single_rate)
    cfg.setdefault("d_sel", d_sel)
    cfg.setdefault("beat_stop_threshold", beat_stop_thr)
    cfg.setdefault("turn_stop_threshold", turn_stop_thr)

    return {
        "planner": planner,
        "config": cfg,
        "beat_stop_threshold": float(beat_stop_thr),
        "turn_stop_threshold": float(turn_stop_thr),
        "format": ckpt_format,
    }
