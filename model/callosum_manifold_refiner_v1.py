"""Parametric Corpus Callosum Manifold Refiners (`Task #137`, Route 1 Step 1A).

Replaces `#136`'s non-generative 59,659-sentence 1-NN lookup table (`ManifoldSnapBank`)
with two standalone, parametric, generative, differentiable unit-sphere manifold refiners
operating strictly on $S^{D-1}$ with ZERO sentence lookup table at inference:

  1. `GeodesicCFMRefinerV1` (Arm R1 — Geodesic Conditional Flow Matching Refiner):
     - `#036` Pure White-Noise Velocity Law: integrates from independent full-`D` isotropic
       unit-sphere white noise $x_0 \\sim \\text{Unif}(S^{D-1})$ (ZERO linear bridge from
       `u_rough` or `z_prev`) along exact Riemannian SLERP geodesics $x_\\tau = \\text{SLERP}(x_0, u_1, \\tau)$.
     - Trained STRICTLY on instantaneous tangent velocity matching
       $v^* = \\text{Log}_{x_\\tau}(u_1) / \\max(1 - \\tau, 0.06)$ with ZERO endpoint cosine
       regression loss so ODE trajectories bifurcate onto sharp manifold modes rather than
       collapsing back onto the conditional Euclidean centroid.
     - Classifier-Free Guidance (`cfg_drop_prob=0.15`) over `(c_128, u_noisy)` conditioning,
       plus differentiable unroll `refine_differentiable(...)` for Step 1B joint unfreezing.

  2. `ProductSubspaceProjectorV1` (Arm R2 — Orthogonal Product-Subspace Sharpener):
     - Deterministically completes `V_128` (`(D, R)`) into an exact `(D, D)` orthonormal
       basis `Q_full` (`build_completed_orthogonal_basis`) so blocks `0..1` span exact
       `Principal-128` and blocks `2..15` span the orthogonal `896-D` lexical tail.
     - Single parallel forward pass (`#114`-safe: ZERO discrete autoregressive code LM!)
       across `G=16` subspaces $\\times$ `C=256` learned unit sub-prototypes ($256^{16}$
       combinatorial novel compositions).
     - `#040` Pre-Normalized Straight-Through Rule: L2-normalizes each subspace's soft
       prototype mixture `z_soft_unit = Normalize(probs @ C_g)` BEFORE the Straight-Through
       Top-1 swap `z_st = z_hard.detach() + (z_soft_unit - z_soft_unit.detach())`, preventing
       $1/\\sqrt{T}$ norm shrinkage and Euler-homogeneity Jacobian zeroing.
     - Batch marginal prototype usage balance regularization `KL(Uniform || mean_batch_probs)`
       keeping all `C=256` sub-prototypes active without `#114` hub collapse.

  3. `ParametricRefinerCallosumWrapper`:
     - Non-invasive drop-in wrapper around `CorpusCallosumReadoutV1` (`Arm 1`) converting
       refined `u_ref` via `whitener.to_left_brain_pair(whitener.unit_to_wht_shell(u_ref))`
       with ZERO sentence lookup bank.

Strict PyTorch MPS Safety (`#131` & `#137`):
  - ZERO `.index_copy_` calls.
  - ZERO unconditional `non_blocking=True` calls.
  - ZERO single-call `.to(device=..., dtype=torch.float64)` or non-CPU `.double()` casts:
    all FP64 QR / Gram-Schmidt ops transfer `.detach().cpu()` FIRST, cast to `float64` on CPU,
    and cast back to `float32` on CPU BEFORE `.to(device=orig_device)`.
  - All LayerNorms use `MPSafeLayerNorm`; all spherical, QR, and loss ops run inside `_fp32_guard`.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase4_dual_track_bidir_v35_cuda import TimestepEmbedder
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    AdaLNFlowResBlockV5,
    MPSafeLayerNorm,
    PureZGodWhitenerV5,
    _cast_for_mod,
    _fp32_guard,
    project_tangent,
    spherical_exp_map,
    spherical_log_map,
)

__all__ = [
    "slerp_unit_sphere",
    "corrupt_off_manifold_mixture",
    "build_completed_orthogonal_basis",
    "GeodesicCFMRefinerV1",
    "ProductSubspaceProjectorV1",
    "ParametricRefinerCallosumWrapper",
]


# ---------------------------------------------------------------------------
# 1. Device-Safe Random Sampling, SLERP, Off-Manifold Corruption & QR Basis
# ---------------------------------------------------------------------------


def _rand_with_gen(
    shape: Tuple[int, ...],
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if generator is not None and generator.device != device:
        return torch.rand(
            shape, device=generator.device, dtype=torch.float32, generator=generator
        ).to(device=device)
    return torch.rand(shape, device=device, dtype=torch.float32, generator=generator)


def _randn_with_gen(
    shape: Tuple[int, ...],
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if generator is not None and generator.device != device:
        return torch.randn(
            shape, device=generator.device, dtype=torch.float32, generator=generator
        ).to(device=device)
    return torch.randn(shape, device=device, dtype=torch.float32, generator=generator)


def slerp_unit_sphere(
    u_src: torch.Tensor,
    u_dst: torch.Tensor,
    tau: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Exact spherical linear interpolation on $S^{D-1}$ returning L2-normalized float32 vectors."""
    with _fp32_guard(u_src.device):
        u_s = F.normalize(u_src.float(), p=2, dim=-1, eps=1e-6)
        u_d = F.normalize(u_dst.float(), p=2, dim=-1, eps=1e-6)

        if isinstance(tau, (int, float)):
            tau_f = float(tau)
            if tau_f == 0.0:
                return u_s
            if tau_f == 1.0:
                return u_d
            tau_t = torch.tensor(tau_f, device=u_s.device, dtype=torch.float32)
        else:
            tau_t = tau.float().to(device=u_s.device)
        while tau_t.ndim < u_s.ndim:
            tau_t = tau_t.unsqueeze(-1)

        dot = (u_s * u_d).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        near_parallel = dot > 0.9999
        near_antipodal = dot < -0.9999

        theta = torch.acos(dot.clamp(-0.9999, 0.9999))
        sin_theta = torch.sin(theta).clamp(min=1e-6)
        w0 = torch.sin((1.0 - tau_t) * theta) / sin_theta
        w1 = torch.sin(tau_t * theta) / sin_theta
        out_general = F.normalize(w0 * u_s + w1 * u_d, p=2, dim=-1, eps=1e-6)

        out_lerp = F.normalize((1.0 - tau_t) * u_s + tau_t * u_d, p=2, dim=-1, eps=1e-6)

        rolled = torch.cat([-u_s[..., -1:], u_s[..., :-1]], dim=-1)
        orth = rolled - (rolled * u_s).sum(dim=-1, keepdim=True) * u_s
        orth_norm = orth.norm(p=2, dim=-1, keepdim=True)
        basis_e0 = torch.zeros_like(u_s)
        basis_e0[..., 0] = 1.0
        alt_orth = basis_e0 - (basis_e0 * u_s).sum(dim=-1, keepdim=True) * u_s
        alt_norm = alt_orth.norm(p=2, dim=-1, keepdim=True)
        basis_e1 = torch.zeros_like(u_s)
        if u_s.size(-1) > 1:
            basis_e1[..., 1] = 1.0
        alt2_orth = basis_e1 - (basis_e1 * u_s).sum(dim=-1, keepdim=True) * u_s
        orth = torch.where(orth_norm > 1e-4, orth, torch.where(alt_norm > 1e-4, alt_orth, alt2_orth))
        orth_hat = F.normalize(orth, p=2, dim=-1, eps=1e-6)
        ang = tau_t * math.pi
        out_anti = F.normalize(
            torch.cos(ang) * u_s + torch.sin(ang) * orth_hat, p=2, dim=-1, eps=1e-6
        )

        out = torch.where(
            near_parallel, out_lerp, torch.where(near_antipodal, out_anti, out_general)
        )
        return F.normalize(out, p=2, dim=-1, eps=1e-6)


def corrupt_off_manifold_mixture(
    u_clean: torch.Tensor,
    u_partner: torch.Tensor,
    mix_max: float = 0.45,
    noise_min: float = 0.12,
    noise_max: float = 0.45,
    principal_basis: Optional[torch.Tensor] = None,
    tail_damp_prob: float = 0.50,
    mix_prob: float = 0.75,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Simulate the `#135/#136` off-manifold centroid pathology on $S^{D-1}$.

    Applies:
      1. Convex 2-sentence blend `Normalize((1 - w) * u_clean + w * u_partner)` with
         `w ~ Uniform[0, mix_max]` (applied with probability `mix_prob=0.75`).
      2. Optional orthogonal lexical tail washout (with probability `tail_damp_prob`, scales
         the `(D - R)` orthogonal complement of `principal_basis` by `gamma ~ Uniform[0.15, 0.70]`
         and renormalizes).
      3. Spherical tangent perturbation of geodesic angle `sigma ~ Uniform[noise_min, noise_max]`
         onto $S^{D-1}$.
    """
    if u_clean.shape != u_partner.shape or u_clean.ndim < 2:
        raise ValueError(
            f"Expected matching shapes with ndim>=2 for u_clean {tuple(u_clean.shape)} "
            f"and u_partner {tuple(u_partner.shape)}"
        )

    device = u_clean.device
    lead_shape = tuple(u_clean.shape[:-1])

    with _fp32_guard(device):
        u_c = F.normalize(u_clean.float(), p=2, dim=-1, eps=1e-6)
        u_p = F.normalize(u_partner.float(), p=2, dim=-1, eps=1e-6)

        # 1. Convex 2-sentence Voronoi mixture
        m_max = max(0.0, min(0.95, float(mix_max)))
        m_prob = max(0.0, min(1.0, float(mix_prob)))
        if m_max > 0.0 and m_prob > 0.0:
            do_mix = _rand_with_gen(lead_shape + (1,), device, generator) < m_prob
            w_raw = _rand_with_gen(lead_shape + (1,), device, generator) * m_max
            w = torch.where(do_mix, w_raw, torch.zeros_like(w_raw))
            mix_raw = (1.0 - w) * u_c + w * u_p
            u_mix = torch.where(
                mix_raw.norm(p=2, dim=-1, keepdim=True) > 1e-5,
                F.normalize(mix_raw, p=2, dim=-1, eps=1e-6),
                u_c,
            )
        else:
            u_mix = u_c

        # 2. Optional 896-D orthogonal lexical tail washout
        td_prob = max(0.0, min(1.0, float(tail_damp_prob)))
        if principal_basis is not None and td_prob > 0.0:
            v_b = principal_basis.detach().float().to(device=device)
            u_prin = torch.matmul(torch.matmul(u_mix, v_b), v_b.transpose(0, 1))
            u_tail = u_mix - u_prin
            do_damp = _rand_with_gen(lead_shape + (1,), device, generator) < td_prob
            gamma = 0.15 + (0.70 - 0.15) * _rand_with_gen(lead_shape + (1,), device, generator)
            gamma_eff = torch.where(do_damp, gamma, torch.ones_like(gamma))
            damped_raw = u_prin + gamma_eff * u_tail
            u_damped = torch.where(
                damped_raw.norm(p=2, dim=-1, keepdim=True) > 1e-5,
                F.normalize(damped_raw, p=2, dim=-1, eps=1e-6),
                u_mix,
            )
        else:
            u_damped = u_mix

        # 3. Spherical tangent Gaussian perturbation on S^{D-1}
        n_lo = max(0.0, float(noise_min))
        n_hi = max(n_lo, float(noise_max))
        if n_hi > 0.0:
            sigma = n_lo + (n_hi - n_lo) * _rand_with_gen(lead_shape + (1,), device, generator)
            eps = _randn_with_gen(tuple(u_damped.shape), device, generator)
            tan = project_tangent(u_damped, eps)
            tan_norm = tan.norm(p=2, dim=-1, keepdim=True)
            fallback = project_tangent(
                u_damped,
                torch.cat([-u_damped[..., -1:], u_damped[..., :-1]], dim=-1),
            )
            tan = torch.where(tan_norm < 1e-5, fallback, tan)
            tan_hat = F.normalize(tan, p=2, dim=-1, eps=1e-6)
            u_noisy = spherical_exp_map(u_damped, sigma * tan_hat)
        else:
            u_noisy = u_damped

        return F.normalize(u_noisy, p=2, dim=-1, eps=1e-6)


# Bug Fix / PyTorch MPS float64 Single-Call `.to(device="cpu", dtype=torch.float64)` Trap (#137):
# (1) Problem: Calling `principal_basis.detach().to(device="cpu", dtype=torch.float64)` in a
#     single `.to(...)` call on an Apple Silicon MPS tensor dispatches the `dtype=torch.float64`
#     cast on the MPS backend BEFORE copying to CPU, crashing with
#     `TypeError: Cannot convert a float64 Tensor to MPS as the MPS framework doesn't support float64`.
#     Conversely, calling `cpu_f64.to(device=mps_dev, dtype=torch.float32)` in one call risks
#     attempting an FP64 device transfer onto MPS before casting to FP32.
# (2) Resolution: Decouple device transfer and FP64 casting strictly onto CPU in separate steps:
#     first copy to CPU via `.detach().cpu()`, second cast on CPU via `.to(dtype=torch.float64)`,
#     perform all two-pass Modified Gram-Schmidt + QR operations in CPU FP64, cast back to FP32
#     on CPU via `.to(dtype=torch.float32)`, and finally copy the pure FP32 tensor back via
#     `.to(device=orig_device)`.
# (3) Caveat: NEVER combine `device=...` and `dtype=torch.float64` in a single `.to(...)` call
#     (or call `.double()` on a non-CPU tensor) anywhere in MPS-compatible code.
def build_completed_orthogonal_basis(
    principal_basis: torch.Tensor,
    seed: int = 13701,
) -> torch.Tensor:
    """Deterministically complete `V_R` (`(D, R)`) into an exact `(D, D)` orthonormal matrix `Q_full`.

    Executes two-pass Modified Gram-Schmidt + QR with positive diagonal sign stabilization in
    CPU `float64` (MPS-safe and bit-reproducible across platforms) so:
      - `||Q_full^T Q_full - I_D||_max < 1e-5`
      - `Q_full[:, :R]` preserves `V_R` (`||Q_full[:, :R] - V_R||_max < 1e-5`).
    """
    if principal_basis.ndim != 2:
        raise ValueError(
            f"Expected 2D principal_basis of shape (D, R), got {tuple(principal_basis.shape)}"
        )
    d_z, rank = int(principal_basis.size(0)), int(principal_basis.size(1))
    if rank < 0 or rank > d_z:
        raise ValueError(f"Invalid principal_basis shape ({d_z}, {rank}); expected 0 <= R <= D")

    orig_device = principal_basis.device
    v_cpu = principal_basis.detach().cpu()
    v64 = v_cpu.to(dtype=torch.float64)

    if rank > 0:
        q_lead, r_lead = torch.linalg.qr(v64, mode="reduced")
        d_lead = torch.diagonal(r_lead)
        s_lead = torch.where(d_lead < 0.0, -torch.ones_like(d_lead), torch.ones_like(d_lead))
        q_lead = q_lead * s_lead.unsqueeze(0)
    else:
        q_lead = torch.empty((d_z, 0), dtype=torch.float64)

    if rank == d_z:
        q_lead_f32 = q_lead.to(dtype=torch.float32).contiguous()
        return q_lead_f32.to(device=orig_device)

    m_tail = d_z - rank
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g_comp = torch.randn((d_z, m_tail), dtype=torch.float64, generator=gen)

    if rank > 0:
        g_comp = g_comp - q_lead @ (q_lead.T @ g_comp)
        g_comp = g_comp - q_lead @ (q_lead.T @ g_comp)

    q_tail, r_tail = torch.linalg.qr(g_comp, mode="reduced")
    diag_tail = torch.diagonal(r_tail)
    if bool((diag_tail.abs() < 1e-8).any().item()):
        aug = torch.cat([g_comp, torch.eye(d_z, dtype=torch.float64)], dim=1)
        if rank > 0:
            aug = aug - q_lead @ (q_lead.T @ aug)
            aug = aug - q_lead @ (q_lead.T @ aug)
        col_order = torch.argsort(aug.norm(p=2, dim=0), descending=True)[:m_tail]
        q_tail, r_tail = torch.linalg.qr(aug[:, col_order], mode="reduced")
        diag_tail = torch.diagonal(r_tail)

    s_tail = torch.where(diag_tail < 0.0, -torch.ones_like(diag_tail), torch.ones_like(diag_tail))
    q_tail = q_tail * s_tail.unsqueeze(0)

    # Second orthogonalization pass against q_lead for machine-precision cross-orthogonality
    if rank > 0:
        q_tail = q_tail - q_lead @ (q_lead.T @ q_tail)
        q_tail, r_tail2 = torch.linalg.qr(q_tail, mode="reduced")
        d_tail2 = torch.diagonal(r_tail2)
        s_tail2 = torch.where(d_tail2 < 0.0, -torch.ones_like(d_tail2), torch.ones_like(d_tail2))
        q_tail = q_tail * s_tail2.unsqueeze(0)

    q_full_f32 = torch.cat([q_lead, q_tail], dim=1).to(dtype=torch.float32).contiguous()
    return q_full_f32.to(device=orig_device)


# ---------------------------------------------------------------------------
# 2. Arm R1 — GeodesicCFMRefinerV1 (#036 Pure Velocity Geodesic CFM)
# ---------------------------------------------------------------------------


class GeodesicCFMRefinerV1(nn.Module):
    """Parametric Geodesic Conditional Flow Matching Manifold Refiner on $S^{D-1}$ (`Arm R1`).

    Strictly obeys `#036`:
      - `x_0 ~ Unif(S^{D-1})` is full-`D` isotropic unit-sphere white noise independent of
        `u_clean` and `u_noisy` (ZERO linear bridge from another structured latent vector).
      - Pure Riemannian velocity matching `v_star = Log_{x_tau}(u_clean) / max(1 - tau, 0.06)`
        with ZERO endpoint cosine regression loss.
    """

    def __init__(
        self,
        d_z: int = 1024,
        principal_rank: int = 128,
        hidden_dim: int = 512,
        num_layers: int = 4,
        cfg_drop_prob: float = 0.15,
        tau_max: float = 0.98,
        min_one_minus_tau: float = 0.06,
        default_steps: int = 16,
        default_cfg_scale: float = 1.5,
        principal_basis: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = max(1, int(num_layers))
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.tau_max = float(tau_max)
        self.min_one_minus_tau = float(min_one_minus_tau)
        self.default_steps = max(1, int(default_steps))
        self.default_cfg_scale = float(default_cfg_scale)

        if principal_basis is not None:
            if tuple(principal_basis.shape) != (self.d_z, self.principal_rank):
                raise ValueError(
                    f"Expected principal_basis ({self.d_z}, {self.principal_rank}), "
                    f"got {tuple(principal_basis.shape)}"
                )
            init_pb = principal_basis.detach().float().clone()
        else:
            init_pb = torch.eye(self.d_z, self.principal_rank, dtype=torch.float32)
        self.register_buffer("principal_basis", init_pb)

        # Condition encoder over (c_128 = u_noisy @ V_128, u_noisy)
        self.c128_proj = nn.Sequential(
            MPSafeLayerNorm(self.principal_rank),
            nn.Linear(self.principal_rank, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.unoisy_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_z),
            nn.Linear(self.d_z, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.cond_norm = MPSafeLayerNorm(self.hidden_dim)
        self.null_cond_emb = nn.Parameter(torch.zeros(self.hidden_dim))
        nn.init.normal_(self.null_cond_emb, mean=0.0, std=0.02)

        # 4-block AdaLN geodesic tangent velocity network v_theta(x_tau, tau, cond_h)
        self.x_in = nn.Linear(self.d_z, self.hidden_dim)
        self.t_embed = TimestepEmbedder(self.hidden_dim)
        self.c_fuse = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.c_out_norm = MPSafeLayerNorm(self.hidden_dim)
        self.blocks = nn.ModuleList(
            [AdaLNFlowResBlockV5(self.hidden_dim, mlp_ratio=2) for _ in range(self.num_layers)]
        )
        self.final_norm = MPSafeLayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.d_z)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.out_proj.bias)

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_kind": "geodesic_cfm_refiner_v1",
            "d_z": self.d_z,
            "principal_rank": self.principal_rank,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "cfg_drop_prob": self.cfg_drop_prob,
            "tau_max": self.tau_max,
            "min_one_minus_tau": self.min_one_minus_tau,
            "default_steps": self.default_steps,
            "default_cfg_scale": self.default_cfg_scale,
        }

    def save_checkpoint(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        clean_sd = {
            k: (v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu())
            for k, v in self.state_dict().items()
        }
        payload = {
            "config": self.get_config(),
            "state_dict": clean_sd,
            "meta": extra_meta or {},
        }
        tmp = f"{path}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    @classmethod
    def load_checkpoint(
        cls, path: str, device: Union[str, torch.device] = "cpu"
    ) -> "GeodesicCFMRefinerV1":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(payload["config"])
        cfg.pop("model_kind", None)
        mod = cls(**cfg)
        clean_sd = {
            k: (
                v.to(dtype=torch.float32)
                if isinstance(v, torch.Tensor) and v.dtype == torch.float64
                else v
            )
            for k, v in payload["state_dict"].items()
        }
        mod.load_state_dict(clean_sd, strict=True)
        return mod.to(torch.device(device))

    def _resolve_principal_basis(
        self, whitener: Optional[PureZGodWhitenerV5], device: torch.device
    ) -> torch.Tensor:
        if whitener is not None and hasattr(whitener, "principal_basis"):
            pb = whitener.principal_basis
            if tuple(pb.shape) == (self.d_z, self.principal_rank):
                return pb.detach().float().to(device=device)
        return self.principal_basis.float().to(device=device)

    def encode_condition(
        self,
        u_noisy: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
    ) -> torch.Tensor:
        with _fp32_guard(u_noisy.device):
            u_n = F.normalize(u_noisy.float(), p=2, dim=-1, eps=1e-6)
            v_b = self._resolve_principal_basis(whitener, u_noisy.device)
            c_128 = torch.matmul(u_n, v_b)

        ref_c = self.c128_proj[1].weight
        ref_u = self.unoisy_proj[1].weight
        h_c = self.c128_proj(_cast_for_mod(c_128, ref_c))
        h_u = self.unoisy_proj(_cast_for_mod(u_n, ref_u))
        return self.cond_norm(h_c + h_u)

    def get_null_condition(self, batch_size: int, device: torch.device) -> torch.Tensor:
        raw_null = self.null_cond_emb.to(device=device).unsqueeze(0).expand(batch_size, -1)
        return self.cond_norm(raw_null)

    def forward_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        cond_h: torch.Tensor,
    ) -> torch.Tensor:
        """Predict tangent velocity $v_\\theta(x_\\tau, \\tau, \\text{cond}_h) \\in T_{x_\\tau} S^{D-1}$."""
        ref_w = self.x_in.weight
        n = x_tau.size(0)
        t_vec = tau.reshape(n) if tau.numel() == n else tau.reshape(1).expand(n)
        c_ada = self.c_out_norm(
            self.c_fuse(_cast_for_mod(cond_h, ref_w) + self.t_embed(t_vec))
        )
        h = self.x_in(_cast_for_mod(x_tau, ref_w)) + c_ada
        for blk in self.blocks:
            h = blk(h, c_ada)
        v_raw = self.out_proj(self.final_norm(h)).float()
        with _fp32_guard(x_tau.device):
            return project_tangent(x_tau, v_raw)

    def compute_loss(
        self,
        u_clean: torch.Tensor,
        u_noisy: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Pure Riemannian geodesic velocity matching loss (ZERO endpoint cosine regression!)."""
        device = u_clean.device
        bsz = int(u_clean.size(0))
        if bsz == 0:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            return zero, {"loss_total": 0.0, "loss_vel": 0.0}

        with _fp32_guard(device):
            u_1 = F.normalize(u_clean.float(), p=2, dim=-1, eps=1e-6)
            x_0 = F.normalize(
                _randn_with_gen((bsz, self.d_z), device, generator),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            tau = _rand_with_gen((bsz,), device, generator) * self.tau_max
            x_tau = slerp_unit_sphere(x_0, u_1, tau)
            denom = (1.0 - tau).clamp(min=self.min_one_minus_tau).unsqueeze(-1)
            v_star = spherical_log_map(x_tau, u_1) / denom

        cond_h = self.encode_condition(u_noisy, whitener=whitener)
        null_h = self.get_null_condition(bsz, device=device)
        if self.training and self.cfg_drop_prob > 0.0:
            drop_mask = _rand_with_gen((bsz, 1), device, generator) < self.cfg_drop_prob
            cond_eff = torch.where(drop_mask, null_h, cond_h)
            drop_rate = float(drop_mask.float().mean().item())
        else:
            cond_eff = cond_h
            drop_rate = 0.0

        v_pred = self.forward_velocity(x_tau, tau, cond_eff)

        with _fp32_guard(device):
            loss_vel = (v_pred - v_star).pow(2).sum(dim=-1).mean()
            v_pred_norm = float(v_pred.detach().norm(p=2, dim=-1).mean().item())
            v_star_norm = float(v_star.detach().norm(p=2, dim=-1).mean().item())

        return loss_vel, {
            "loss_total": float(loss_vel.detach().item()),
            "loss_vel": float(loss_vel.detach().item()),
            "v_pred_norm": v_pred_norm,
            "v_star_norm": v_star_norm,
            "cfg_drop_rate": drop_rate,
        }

    def _integrate_ode(
        self,
        u_rough: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        anchor_blend: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        device = u_rough.device
        bsz = int(u_rough.size(0))
        n_steps = max(1, int(self.default_steps if steps is None else steps))
        eff_cfg = float(self.default_cfg_scale if cfg_scale is None else cfg_scale)
        dt = 1.0 / float(n_steps)

        with _fp32_guard(device):
            u_r = F.normalize(u_rough.float(), p=2, dim=-1, eps=1e-6)
            x_cur = F.normalize(
                _randn_with_gen((bsz, self.d_z), device, generator),
                p=2,
                dim=-1,
                eps=1e-6,
            )

        cond_h = self.encode_condition(u_r, whitener=whitener)
        use_cfg = abs(eff_cfg - 1.0) > 1e-6
        null_h = self.get_null_condition(bsz, device=device) if use_cfg else None

        for m in range(n_steps):
            tau_val = float(m) * dt
            if use_cfg and null_h is not None:
                x_cat = torch.cat([x_cur, x_cur], dim=0)
                tau_cat = torch.full((2 * bsz,), tau_val, device=device, dtype=torch.float32)
                cond_cat = torch.cat([cond_h, null_h], dim=0)
                v_both = self.forward_velocity(x_cat, tau_cat, cond_cat)
                v_cond, v_uncond = v_both.chunk(2, dim=0)
                with _fp32_guard(device):
                    v_guided = project_tangent(x_cur, v_uncond + eff_cfg * (v_cond - v_uncond))
            else:
                tau_t = torch.full((bsz,), tau_val, device=device, dtype=torch.float32)
                v_guided = self.forward_velocity(x_cur, tau_t, cond_h)

            with _fp32_guard(device):
                x_cur = spherical_exp_map(x_cur, dt * v_guided)

        with _fp32_guard(device):
            blend = max(0.0, min(1.0, float(anchor_blend)))
            if blend > 0.0:
                x_cur = slerp_unit_sphere(x_cur, u_r, blend)
            return F.normalize(x_cur, p=2, dim=-1, eps=1e-6)

    @torch.no_grad()
    def refine(
        self,
        u_rough: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        anchor_blend: float = 0.0,
        generator: Optional[torch.Generator] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Integrate geodesic Euler ODE from $x_0 \\sim \\text{Unif}(S^{D-1})$ onto the clean manifold."""
        _ = kwargs
        return self._integrate_ode(
            u_rough=u_rough,
            whitener=whitener,
            steps=steps,
            cfg_scale=cfg_scale,
            anchor_blend=anchor_blend,
            generator=generator,
        )

    def refine_differentiable(
        self,
        u_rough: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
        steps: int = 6,
        cfg_scale: float = 1.2,
        anchor_blend: float = 0.0,
        generator: Optional[torch.Generator] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Differentiable geodesic ODE unroll preserving `du_refined / du_rough` for Step 1B."""
        _ = kwargs
        return self._integrate_ode(
            u_rough=u_rough,
            whitener=whitener,
            steps=steps,
            cfg_scale=cfg_scale,
            anchor_blend=anchor_blend,
            generator=generator,
        )


# ---------------------------------------------------------------------------
# 3. Arm R2 — ProductSubspaceProjectorV1 (#040 Pre-Normalized ST + #114 Safe)
# ---------------------------------------------------------------------------


class ProductSubspaceProjectorV1(nn.Module):
    """Single-Pass Orthogonal Product-Subspace Sharpener (`Arm R2`).

    Decomposes $S^{D-1}$ along `q_basis` (`(D, D)`, blocks `0..1` = exact `Principal-128`,
    blocks `2..15` = orthogonal `896-D` lexical tail) into `G=16` subspaces of `d_g=64` dims
    each with `C=256` learned unit sub-prototypes ($256^{16}$ combinatorial novel combinations).

    Strictly obeys:
      - `#040` Straight-Through Rule: L2-normalizes `z_soft_unit = Normalize(probs @ C_unit)`
        BEFORE `z_st = z_hard.detach() + (z_soft_unit - z_soft_unit.detach())`.
      - `#114` Anti-Collapse Rule: single parallel pass (ZERO 64-step discrete AR code LM)
        + marginal prototype usage `KL(Uniform || mean_batch_probs)` regularization.
    """

    def __init__(
        self,
        d_z: int = 1024,
        principal_rank: int = 128,
        num_groups: int = 16,
        num_codes: int = 256,
        hidden_dim: int = 512,
        temp: float = 0.07,
        balance_weight: float = 0.15,
        principal_basis: Optional[torch.Tensor] = None,
        q_basis: Optional[torch.Tensor] = None,
        basis_seed: int = 13701,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.num_groups = int(num_groups)
        if self.num_groups <= 0 or (self.d_z % self.num_groups != 0):
            raise ValueError(
                f"d_z={self.d_z} must be divisible by num_groups={self.num_groups}"
            )
        self.d_g = self.d_z // self.num_groups
        self.num_codes = max(2, int(num_codes))
        self.hidden_dim = int(hidden_dim)
        self.temp = float(temp)
        self.balance_weight = float(balance_weight)
        self.basis_seed = int(basis_seed)

        if q_basis is not None:
            if tuple(q_basis.shape) != (self.d_z, self.d_z):
                raise ValueError(
                    f"Expected q_basis ({self.d_z}, {self.d_z}), got {tuple(q_basis.shape)}"
                )
            q_init = q_basis.detach().float().clone()
        else:
            pb = (
                principal_basis
                if principal_basis is not None
                else torch.eye(self.d_z, self.principal_rank, dtype=torch.float32)
            )
            q_init = build_completed_orthogonal_basis(pb, seed=self.basis_seed)
        self.register_buffer("q_basis", q_init)

        # Learned unit-sphere sub-prototypes per subspace: (G, C, d_g) on S^{d_g - 1}
        init_codes = F.normalize(
            torch.randn(self.num_groups, self.num_codes, self.d_g, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        self.codebooks = nn.Parameter(init_codes)
        self.log_cos_scale = nn.Parameter(torch.zeros(self.num_groups, dtype=torch.float32))

        # Empirical group energy profile initialized from q_basis (refinable via init_group_energy_from_samples)
        col_energy = q_init.detach().cpu().float().pow(2).mean(dim=0).view(self.num_groups, self.d_g).sum(dim=-1)
        col_energy = col_energy / col_energy.sum().clamp(min=1e-6)
        self.group_energy_logits = nn.Parameter(torch.log(col_energy.clamp(min=1e-4)))

        # Cross-subspace context-aware router taking u_rot (B, D) + c_128 (B, R) -> delta_logits (B, G, C)
        self.router_u_in = nn.Linear(self.d_z, self.hidden_dim)
        self.router_c_in = nn.Linear(self.principal_rank, self.hidden_dim)
        self.router_mlp = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_groups * self.num_codes),
        )
        nn.init.normal_(self.router_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router_mlp[-1].bias)

        energy_h = max(64, self.hidden_dim // 4)
        self.energy_head = nn.Sequential(
            MPSafeLayerNorm(self.d_z),
            nn.Linear(self.d_z, energy_h),
            nn.SiLU(),
            nn.Linear(energy_h, self.num_groups),
        )
        nn.init.normal_(self.energy_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.energy_head[-1].bias)

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_kind": "product_subspace_projector_v1",
            "d_z": self.d_z,
            "principal_rank": self.principal_rank,
            "num_groups": self.num_groups,
            "num_codes": self.num_codes,
            "hidden_dim": self.hidden_dim,
            "temp": self.temp,
            "balance_weight": self.balance_weight,
            "basis_seed": self.basis_seed,
        }

    def save_checkpoint(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        clean_sd = {
            k: (v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu())
            for k, v in self.state_dict().items()
        }
        payload = {
            "config": self.get_config(),
            "state_dict": clean_sd,
            "meta": extra_meta or {},
        }
        tmp = f"{path}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    @classmethod
    def load_checkpoint(
        cls, path: str, device: Union[str, torch.device] = "cpu"
    ) -> "ProductSubspaceProjectorV1":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(payload["config"])
        cfg.pop("model_kind", None)
        mod = cls(**cfg)
        clean_sd = {
            k: (
                v.to(dtype=torch.float32)
                if isinstance(v, torch.Tensor) and v.dtype == torch.float64
                else v
            )
            for k, v in payload["state_dict"].items()
        }
        mod.load_state_dict(clean_sd, strict=True)
        return mod.to(torch.device(device))

    @torch.no_grad()
    def init_group_energy_from_samples(self, u_samples: torch.Tensor) -> None:
        """Initialize `group_energy_logits` from empirical group energy of training unit vectors."""
        if u_samples.ndim != 2 or u_samples.size(0) == 0 or u_samples.size(1) != self.d_z:
            return
        with _fp32_guard(self.q_basis.device):
            u_s = F.normalize(
                u_samples.detach().float().to(device=self.q_basis.device),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            u_rot = torch.matmul(u_s, self.q_basis.float())
            emp_e = (
                u_rot.view(-1, self.num_groups, self.d_g)
                .pow(2)
                .sum(dim=-1)
                .mean(dim=0)
                .clamp(min=1e-4)
            )
            emp_e = emp_e / emp_e.sum().clamp(min=1e-6)
            self.group_energy_logits.copy_(torch.log(emp_e))

    @torch.no_grad()
    def retract_codebooks_(self) -> None:
        """Retract all sub-prototypes back onto $S^{d_g - 1}$."""
        with _fp32_guard(self.codebooks.device):
            self.codebooks.copy_(
                F.normalize(self.codebooks.float(), p=2, dim=-1, eps=1e-6)
            )

    def forward_details(
        self,
        u_noisy: torch.Tensor,
        hard: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Single parallel pass returning `#040`-compliant sharpened `u_out` and subspace diagnostics."""
        device = u_noisy.device
        bsz = int(u_noisy.size(0))

        with _fp32_guard(device):
            u_n = F.normalize(u_noisy.float(), p=2, dim=-1, eps=1e-6)
            q_b = self.q_basis.float().to(device=device)
            u_rot = torch.matmul(u_n, q_b)
            c_128 = u_rot[:, : self.principal_rank]
            u_rot_g = u_rot.view(bsz, self.num_groups, self.d_g)
            u_rot_g_unit = F.normalize(u_rot_g, p=2, dim=-1, eps=1e-6)

        ref_w = self.router_u_in.weight
        h_router = self.router_u_in(_cast_for_mod(u_rot, ref_w)) + self.router_c_in(
            _cast_for_mod(c_128, self.router_c_in.weight)
        )
        delta_logits = self.router_mlp(h_router).float().view(
            bsz, self.num_groups, self.num_codes
        )
        e_delta = self.energy_head(_cast_for_mod(u_rot, self.energy_head[1].weight)).float()

        with _fp32_guard(device):
            c_unit = F.normalize(self.codebooks.float(), p=2, dim=-1, eps=1e-6)
            # Dimension-calibrated base scale (1.0 at d_g=64) so cosine/temp variance stays stable
            dim_scale = math.sqrt(float(self.d_g) / 64.0)
            scale = (
                dim_scale * self.log_cos_scale.float().exp().clamp(0.25, 4.0)
            ).view(1, self.num_groups, 1)

            # Direct batched GEMMs (MPS-native bmm) instead of multi-dim einsum
            cos_sim = torch.bmm(
                u_rot_g_unit.transpose(0, 1), c_unit.transpose(1, 2)
            ).transpose(0, 1)  # (B, G, C)
            logits = scale * cos_sim + delta_logits
            probs = F.softmax(logits / max(self.temp, 1e-3), dim=-1)

            # #040 Rule: L2-normalize soft prototype combination BEFORE Straight-Through Top-1 swap!
            z_soft_raw = torch.bmm(probs.transpose(0, 1), c_unit).transpose(0, 1)  # (B, G, d_g)
            z_soft_unit = F.normalize(z_soft_raw, p=2, dim=-1, eps=1e-6)

            hard_idx = logits.argmax(dim=-1)  # (B, G)
            idx_gb = hard_idx.transpose(0, 1).unsqueeze(-1).expand(
                self.num_groups, bsz, self.d_g
            )
            z_hard = c_unit.detach().gather(1, idx_gb).transpose(0, 1).contiguous()  # (B, G, d_g)
            z_st = z_hard + (z_soft_unit - z_soft_unit.detach())
            z_used = z_st if hard else z_soft_unit

            e_logits = self.group_energy_logits.float().unsqueeze(0) + e_delta
            energy_probs = F.softmax(e_logits, dim=-1)
            w_g = energy_probs.clamp(min=1e-7).sqrt()  # sum_g w_g^2 == 1

            u_rot_out = (w_g.unsqueeze(-1) * z_used).reshape(bsz, self.d_z)
            u_out = F.normalize(
                torch.matmul(u_rot_out, q_b.transpose(0, 1)), p=2, dim=-1, eps=1e-6
            )

        return {
            "u_out": u_out,
            "z_soft_unit": z_soft_unit,
            "z_hard": z_hard,
            "z_st": z_st,
            "probs": probs,
            "logits": logits,
            "hard_idx": hard_idx,
            "w_g": w_g,
            "energy_probs": energy_probs,
        }

    def forward(self, u_noisy: torch.Tensor, hard: bool = True) -> torch.Tensor:
        return self.forward_details(u_noisy, hard=hard)["u_out"]

    def compute_loss(
        self,
        u_clean: torch.Tensor,
        u_noisy: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute group-wise direction + full-D ST cosine + energy profile + marginal KL balance loss."""
        _ = whitener
        device = u_clean.device
        bsz = int(u_clean.size(0))
        if bsz == 0:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            return zero, {"loss_total": 0.0}

        det = self.forward_details(u_noisy, hard=True)
        u_out = det["u_out"]
        z_soft_unit = det["z_soft_unit"]
        probs = det["probs"]
        w_g = det["w_g"]

        with _fp32_guard(device):
            u_c = F.normalize(u_clean.float(), p=2, dim=-1, eps=1e-6)
            q_b = self.q_basis.float().to(device=device)
            u_clean_rot = torch.matmul(u_c, q_b)
            u_clean_g = u_clean_rot.view(bsz, self.num_groups, self.d_g)

            target_energy_g = u_clean_g.pow(2).sum(dim=-1)  # (B, G)
            valid_g = (target_energy_g > 1e-7).float()
            u_clean_g_unit = F.normalize(u_clean_g, p=2, dim=-1, eps=1e-6)

            group_cos = (z_soft_unit * u_clean_g_unit).sum(dim=-1)
            loss_group_dir = ((1.0 - group_cos) * valid_g).sum() / valid_g.sum().clamp(min=1.0)
            loss_full_cos = (1.0 - (u_out * u_c).sum(dim=-1)).mean()

            target_w_g = target_energy_g.clamp(min=1e-8).sqrt()
            loss_energy = F.mse_loss(w_g, target_w_g)

            # #114 Marginal usage balance loss: KL(Uniform || mean_batch_probs) with additive smoothing
            # so even near-zero codes receive non-zero revival gradients!
            mean_probs = probs.mean(dim=0)  # (G, C)
            eps_smooth = 1e-5
            p_bar = (mean_probs + eps_smooth) / (1.0 + float(self.num_codes) * eps_smooth)
            loss_balance = (
                -math.log(float(self.num_codes)) - torch.log(p_bar).mean(dim=-1)
            ).clamp(min=0.0).mean()

            total = (
                loss_full_cos
                + loss_group_dir
                + 0.50 * loss_energy
                + self.balance_weight * loss_balance
            )

            with torch.no_grad():
                ent_g = -(p_bar * torch.log(p_bar)).sum(dim=-1)
                mean_ent = float(ent_g.mean().item())
                norm_ent = mean_ent / math.log(float(self.num_codes))
                mean_ppl = float(torch.exp(ent_g).mean().item())

        return total, {
            "loss_total": float(total.detach().item()),
            "loss_full_cos": float(loss_full_cos.detach().item()),
            "loss_group_dir": float(loss_group_dir.detach().item()),
            "loss_energy": float(loss_energy.detach().item()),
            "loss_balance": float(loss_balance.detach().item()),
            "batch_norm_code_entropy": norm_ent,
            "batch_code_perplexity": mean_ppl,
        }

    @torch.no_grad()
    def refine(
        self,
        u_rough: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
        hard: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        _ = (whitener, kwargs)
        return self.forward_details(u_rough, hard=hard)["u_out"]

    def refine_differentiable(
        self,
        u_rough: torch.Tensor,
        whitener: Optional[PureZGodWhitenerV5] = None,
        hard: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        _ = (whitener, kwargs)
        return self.forward_details(u_rough, hard=hard)["u_out"]


# ---------------------------------------------------------------------------
# 4. ParametricRefinerCallosumWrapper (Drop-In Wrapper, ZERO Sentence Bank)
# ---------------------------------------------------------------------------


class ParametricRefinerCallosumWrapper(nn.Module):
    """Non-invasive drop-in wrapper around `CorpusCallosumReadoutV1` (`ZERO` sentence bank!).

    Calls `base_head.sample(...)` -> passes `u_pred` through `refiner` (or pass-through for
    `R0_NoRefiner`) -> converts refined `u_ref` via
    `whitener.to_left_brain_pair(whitener.unit_to_wht_shell(u_ref))`.
    """

    def __init__(
        self,
        base_head: Any,
        refiner: Optional[Union[GeodesicCFMRefinerV1, ProductSubspaceProjectorV1]] = None,
        refiner_kwargs: Optional[Dict[str, Any]] = None,
        record_traces: bool = True,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        self.refiner = refiner
        self.refiner_kwargs = dict(refiner_kwargs or {})
        self.record_traces = bool(record_traces)

        self.d_z = int(base_head.d_z)
        self.num_modes = int(base_head.num_modes)
        self.mode = str(base_head.mode)

        self._ans_u_steps: List[torch.Tensor] = []
        self._think_u_steps: List[torch.Tensor] = []

    def reset_telemetry(self) -> None:
        self._ans_u_steps = []
        self._think_u_steps = []

    def pop_recorded_answer_steps(self) -> List[torch.Tensor]:
        steps = list(self._ans_u_steps)
        self._ans_u_steps = []
        return steps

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
        out = self.base_head.sample(
            cond=cond,
            whitener=whitener,
            u_prev=u_prev,
            u_macro=u_macro,
            steps=steps,
            num_candidates=num_candidates,
            deterministic=deterministic,
            generator=generator,
        )
        u_rough = out["u_pred"]

        if self.refiner is None:
            u_ref = F.normalize(u_rough.float(), p=2, dim=-1, eps=1e-6)
            if self.record_traces:
                if u_macro is None:
                    self._think_u_steps.append(u_ref.detach().cpu())
                else:
                    self._ans_u_steps.append(u_ref.detach().cpu())
            return out

        u_ref = self.refiner.refine(
            u_rough=u_rough,
            whitener=whitener,
            generator=generator,
            **self.refiner_kwargs,
        )
        z_wht_shell = whitener.unit_to_wht_shell(u_ref)
        z_raw_sphere, z_wht_exact, diag = whitener.to_left_brain_pair(
            z_wht_shell, return_diagnostics=True
        )

        if self.record_traces:
            if u_macro is None:
                self._think_u_steps.append(u_ref.detach().cpu())
            else:
                self._ans_u_steps.append(u_ref.detach().cpu())

        out_eff = dict(out)
        out_eff["u_pred_rough"] = u_rough
        out_eff["u_pred"] = u_ref
        out_eff["z_wht_pred"] = z_wht_shell
        out_eff["z_raw_sphere"] = z_raw_sphere
        out_eff["z_wht_exact"] = z_wht_exact
        out_eff["pre_proj_wht_rms"] = diag["pre_proj_wht_rms"]
        out_eff["pre_proj_phys_norm"] = diag["pre_proj_phys_norm"]
        return out_eff
