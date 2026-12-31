"""Corpus Callosum Readout Layer (`CorpusCallosumReadoutV1`, Task #135).

Relocates next-beat / next-sentence generative readout from the Right-Brain recurrent
backbone into a standalone Corpus Callosum readout interface positioned between the
Right-Brain state (`cond`, `u_macro`) and the Left-Brain physical sphere bridge
(`PureZGodWhitenerV5.to_left_brain_pair`).

Implements two parameter-matched controlled modes grounded in `#131` S0 diagnostic rules
and `#036/#038/#051/#076/#091/#092/#114` graveyard lessons:

  1. `mode="full_u_indep4"` (Arm 1 — Relocated `u_prev`-Free Full-Target Flow):
     - `b_t = 0`: predicts full next-beat unit vector `u_gt` directly on $S^{d_z - 1}$.
     - `K=4` independent mode-specific anchors `(mu_k, sigma_128_k)` with ZERO shared
       regressed `mu_u` (S0 Rule #3), supervised strictly on EMA-balanced WTA winner `k*`.
     - Physically `u_prev`-free `_CallosumVelocityField` & `CallosumCandidateScorer`
       (S0 Rule #2: eliminates the 3.5x `CopyPrevTrap` velocity-field shortcut).

  2. `mode="delta_innovation"` (Arm 2 — Innovation Flow + Bounded Soft Carry-Over):
     - Bounded Soft Carry-Over Background (`#114`-safe, ZERO 100% hard Gram-Schmidt):
       `alpha_t = alpha_max * sigmoid(alpha_head(h_bg))` (`alpha_max = 0.65`),
       `beta_t  = beta_max  * sigmoid(beta_head(h_bg))`  (`beta_max  = 0.65`),
       `c_ctx   = Normalize(ctx_readout(h_bg))`,
       `b_t     = alpha_t * prev_valid * u_prev_unit + beta_t * c_ctx`.
     - `#038` Polar Radial-Angular Innovation Decomposition:
       `delta_raw = u_gt - b_t.detach()`,
       `hat_delta_gt = Normalize(delta_raw)`, `rho_gt = ||delta_raw||.clamp(0.05, 2.0)`.
     - `K=4` independent mode anchors `(mu_k, sigma_128_k, rho_k)` + `u_prev`-free on-policy
       geodesic velocity matching (`#036`, zero linear bridge) + within-sample `#076`-safe
       angular repulsion (`F.relu(sim_kk - 0.35)`).
     - Direct Skip Synthesis (`#091` DPI-safe):
       `u_hat_k = Normalize(b_t + rho_k * delta_hat_k)`.
     - Contrastive `CallosumCandidateScorer` (NO `cos_prev` reward!) trained with in-batch
       InfoNCE + hard `u_prev` negative (when `cos(u_gt, u_prev) < 0.75`) + branch ranking.
     - Optional scheduled on-policy spherical write-back jitter (`#092`).

Strict PyTorch MPS Safety (`#131`):
  - ZERO `.index_copy_` calls.
  - ZERO unconditional `non_blocking=True` calls.
  - All LayerNorms use `MPSafeLayerNorm`; all spherical/geodesic/InfoNCE ops run in FP32
    inside `_fp32_guard`.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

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
    "VALID_CALLOSUM_MODES",
    "apply_spherical_prev_jitter",
    "_CallosumVelocityField",
    "CallosumCandidateScorer",
    "CorpusCallosumReadoutV1",
    "attach_callosum_to_planner_ctx",
    "CallosumPlannerAdapter",
]

VALID_CALLOSUM_MODES: Tuple[str, ...] = ("full_u_indep4", "delta_innovation")


def apply_spherical_prev_jitter(
    u_prev: Optional[torch.Tensor],
    jitter_cos: float = 0.80,
    jitter_prob: float = 0.40,
    generator: Optional[torch.Generator] = None,
) -> Optional[torch.Tensor]:
    """Rotate valid `u_prev` unit vectors on $S^{D-1}$ to exact cosine `jitter_cos` with prob `jitter_prob` (#092)."""
    if u_prev is None or float(jitter_prob) <= 0.0:
        return u_prev
    cos_tgt = max(-0.9999, min(0.9999, float(jitter_cos)))
    if cos_tgt >= 0.9999:
        return u_prev

    with _fp32_guard(u_prev.device):
        u_f = u_prev.detach().float()
        bsz, d_z = u_f.shape
        device = u_f.device
        valid = u_f.norm(p=2, dim=-1, keepdim=True) > 1e-4
        u_unit = torch.where(
            valid,
            F.normalize(u_f, p=2, dim=-1, eps=1e-6),
            torch.zeros_like(u_f),
        )

        rand_u = torch.rand((bsz, 1), device=device, dtype=torch.float32, generator=generator)
        do_jit = valid & (rand_u < float(jitter_prob))

        eps = torch.randn((bsz, d_z), device=device, dtype=torch.float32, generator=generator)
        tan = project_tangent(u_unit, eps)
        tan_norm = tan.norm(p=2, dim=-1, keepdim=True)
        fallback = project_tangent(u_unit, torch.cat([-u_unit[:, -1:], u_unit[:, :-1]], dim=-1))
        tan = torch.where(tan_norm < 1e-5, fallback, tan)
        tan_hat = F.normalize(tan, p=2, dim=-1, eps=1e-6)

        sin_tgt = math.sqrt(max(1.0 - cos_tgt * cos_tgt, 0.0))
        u_rot = F.normalize(cos_tgt * u_unit + sin_tgt * tan_hat, p=2, dim=-1, eps=1e-6)
        return torch.where(do_jit, u_rot, u_f)


class _CallosumVelocityField(nn.Module):
    """Strictly `u_prev`-free AdaLN residual velocity field `v_theta(x_cur, tau, cond, mode_emb, u_macro)`.

    S0 Rule #2: Physically omits `u_prev` from both constructor projections and `forward()`
    arguments so the ODE flow unroll can NEVER form a `u_prev` copy shortcut.
    """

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
        self.num_layers = int(num_layers)

        self.x_in = nn.Linear(self.d_z, self.hidden_dim)
        self.t_embed = TimestepEmbedder(self.hidden_dim)
        self.cond_in = nn.Linear(self.cond_dim, self.hidden_dim)
        self.mode_in = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.macro_in = nn.Linear(self.d_z, self.hidden_dim, bias=False)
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
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_cur: torch.Tensor,
        tau: torch.Tensor,
        cond: torch.Tensor,
        mode_emb: torch.Tensor,
        u_macro: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ref_w = self.x_in.weight
        n = x_cur.size(0)
        t_vec = tau.reshape(n) if tau.numel() == n else tau.reshape(1).expand(n)
        c = (
            self.cond_in(_cast_for_mod(cond, ref_w))
            + self.t_embed(t_vec)
            + self.mode_in(_cast_for_mod(mode_emb, ref_w))
        )
        if u_macro is not None:
            c = c + self.macro_in(_cast_for_mod(u_macro, ref_w))
        c_ada = self.c_out_norm(self.c_fuse(c))

        h = self.x_in(_cast_for_mod(x_cur, ref_w)) + c_ada
        for blk in self.blocks:
            h = blk(h, c_ada)
        return self.out_proj(self.final_norm(h)).float()


class CallosumCandidateScorer(nn.Module):
    """Lightweight `u_prev`-free contrastive scorer ranking `K=4` candidates on $S^{D-1}$.

    Conditioned strictly on `(cond, u_macro)` with ZERO `u_prev` input and ZERO `cos_prev`
    reward feature. Trained with in-batch InfoNCE + hard `u_prev` negative rejection +
    branch-quality ranking so `argmax_k score(u_hat_k)` selects progressing candidates.
    """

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
        self.cand_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_z),
            nn.Linear(self.d_z, self.d_energy),
            nn.SiLU(),
            nn.Linear(self.d_energy, self.d_energy),
        )
        # 3 geometric features: [bilinear, cos_macro, principal_ratio] (ZERO cos_prev, ZERO cos_mu!)
        self.geom_head = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        u_cands: torch.Tensor,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_macro: Optional[torch.Tensor] = None,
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

        cand_ref_w = self.cand_proj[1].weight
        h_cand_raw = self.cand_proj(
            _cast_for_mod(u_c.reshape(bsz * k, self.d_z), cand_ref_w)
        ).view(bsz, k, self.d_energy)

        with _fp32_guard(u_cands.device):
            h_ctx_u = F.normalize(h_ctx.float(), p=2, dim=-1, eps=1e-6).unsqueeze(1)
            h_cand = F.normalize(h_cand_raw.float(), p=2, dim=-1, eps=1e-6)
            bilin = (h_cand * h_ctx_u).sum(dim=-1, keepdim=True) * 4.0

            if u_macro is not None:
                mac_f = u_macro.float()
                mac_valid = (mac_f.norm(p=2, dim=-1, keepdim=True) > 1e-4).unsqueeze(1)
                mac_n = F.normalize(mac_f, p=2, dim=-1, eps=1e-6).unsqueeze(1)
                cos_macro = torch.where(
                    mac_valid,
                    (u_c * mac_n).sum(dim=-1, keepdim=True),
                    torch.zeros((bsz, k, 1), device=u_c.device, dtype=torch.float32),
                )
            else:
                cos_macro = torch.zeros((bsz, k, 1), device=u_c.device, dtype=torch.float32)

            sub_c = whitener.project_principal(u_c.reshape(bsz * k, self.d_z)).view(bsz, k, -1)
            principal_ratio = sub_c.pow(2).sum(dim=-1, keepdim=True)

            feats = torch.cat([bilin, cos_macro, principal_ratio], dim=-1)
            scores = bilin.squeeze(-1) + self.geom_head(feats).squeeze(-1)
            return scores.squeeze(1) if squeeze_k else scores


class CorpusCallosumReadoutV1(nn.Module):
    """Standalone Corpus Callosum Readout Layer supporting Arm 1 (`full_u_indep4`) & Arm 2 (`delta_innovation`)."""

    def __init__(
        self,
        mode: str = "delta_innovation",
        d_z: int = 1024,
        cond_dim: int = 512,
        hidden_dim: int = 512,
        principal_rank: int = 128,
        num_modes: int = 4,
        num_layers: int = 3,
        train_ode_steps: int = 4,
        prior_noise_scale: float = 0.85,
        alpha_max: float = 0.65,
        beta_max: float = 0.65,
        repel_cos_threshold: float = 0.35,
        ema_decay: float = 0.95,
        ema_balance_strength: float = 0.40,
    ) -> None:
        super().__init__()
        mode_s = str(mode).strip().lower()
        if mode_s not in VALID_CALLOSUM_MODES:
            raise ValueError(
                f"Unsupported CorpusCallosumReadoutV1 mode={mode!r}; expected one of {VALID_CALLOSUM_MODES}"
            )
        self.mode = mode_s
        self.is_delta_mode = self.mode == "delta_innovation"
        self.d_z = int(d_z)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.num_modes = max(1, int(num_modes))
        self.num_layers = int(num_layers)
        self.train_ode_steps = max(1, int(train_ode_steps))
        self.prior_noise_scale = float(prior_noise_scale)
        self.alpha_max = float(alpha_max)
        self.beta_max = float(beta_max)
        self.repel_cos_threshold = float(repel_cos_threshold)
        self.ema_decay = float(ema_decay)
        self.ema_balance_strength = float(ema_balance_strength)

        # 1. Bounded Soft Carry-Over Background Head (Arm 2 only; Arm 1 has b_t == 0)
        if self.is_delta_mode:
            bg_hidden = max(64, self.hidden_dim // 4)
            self.bg_hidden = bg_hidden
            self.bg_in = nn.Sequential(
                MPSafeLayerNorm(self.cond_dim),
                nn.Linear(self.cond_dim, bg_hidden),
                nn.SiLU(),
            )
            self.bg_macro_proj = nn.Linear(self.d_z, bg_hidden, bias=False)
            self.alpha_head = nn.Linear(bg_hidden, 1)
            self.beta_head = nn.Linear(bg_hidden, 1)
            self.ctx_readout = nn.Linear(bg_hidden, self.d_z)
            with torch.no_grad():
                # Initialize alpha_t ~ 0.175 and beta_t ~ 0.175 so ||b_t|| starts compact (~0.25)
                nn.init.normal_(self.alpha_head.weight, mean=0.0, std=0.02)
                nn.init.constant_(self.alpha_head.bias, -1.0)
                nn.init.normal_(self.beta_head.weight, mean=0.0, std=0.02)
                nn.init.constant_(self.beta_head.bias, -1.0)
                nn.init.normal_(self.ctx_readout.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.ctx_readout.bias)
        else:
            self.bg_hidden = 0
            self.bg_in = None
            self.bg_macro_proj = None
            self.alpha_head = None
            self.beta_head = None
            self.ctx_readout = None

        # 2. K=4 Independent Mode-Specific Anchors (STRICTLY ZERO shared regressed mu_u!)
        self.prior_in = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim),
            nn.Linear(self.cond_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.prior_macro_proj = nn.Linear(self.d_z, self.hidden_dim, bias=False)

        # Orthogonal mode embeddings for both prior specialization & velocity conditioning
        q_dim = max(self.hidden_dim, self.num_modes)
        q_prior, _ = torch.linalg.qr(torch.randn(q_dim, q_dim, dtype=torch.float32))
        self.mode_prior_emb = nn.Parameter(
            q_prior[: self.num_modes, : self.hidden_dim].contiguous() * 0.50
        )
        q_vel, _ = torch.linalg.qr(torch.randn(q_dim, q_dim, dtype=torch.float32))
        self.mode_vel_emb = nn.Parameter(
            q_vel[: self.num_modes, : self.hidden_dim].contiguous() * 0.50
        )

        # K independent linear heads for mu_k (K, d_z, hidden_dim) and sigma_128_k (K, r, hidden_dim)
        self.mu_k_weight = nn.Parameter(torch.empty(self.num_modes, self.d_z, self.hidden_dim))
        self.mu_k_bias = nn.Parameter(torch.zeros(self.num_modes, self.d_z))
        self.sigma_k_weight = nn.Parameter(
            torch.empty(self.num_modes, self.principal_rank, self.hidden_dim)
        )
        self.sigma_k_bias = nn.Parameter(torch.zeros(self.num_modes, self.principal_rank))

        # Initialize each mode k independently with orthogonalized bias directions so K modes start separated
        with torch.no_grad():
            bound_mu = 1.0 / math.sqrt(float(self.hidden_dim))
            bound_sig = 1.0 / math.sqrt(float(self.hidden_dim))
            for ki in range(self.num_modes):
                nn.init.uniform_(self.mu_k_weight[ki], -bound_mu, bound_mu)
                nn.init.uniform_(self.sigma_k_weight[ki], -bound_sig, bound_sig)
            q_dir, _ = torch.linalg.qr(
                torch.randn(max(self.d_z, self.num_modes), max(self.d_z, self.num_modes))
            )
            self.mu_k_bias.copy_(q_dir[: self.num_modes, : self.d_z].contiguous() * 0.25)

        if self.is_delta_mode:
            self.rho_k_weight = nn.Parameter(torch.empty(self.num_modes, 1, self.hidden_dim))
            self.rho_k_bias = nn.Parameter(torch.zeros(self.num_modes, 1))
            with torch.no_grad():
                for ki in range(self.num_modes):
                    nn.init.normal_(self.rho_k_weight[ki], mean=0.0, std=0.02)
                # 0.05 + 1.95 * sigmoid(0.0) = 1.025 (healthy initial innovation magnitude)
                self.rho_k_bias.zero_()
        else:
            self.rho_k_weight = None
            self.rho_k_bias = None

        # 3. u_prev-free Geodesic Velocity Field & Contrastive Candidate Scorer
        self.vel_net = _CallosumVelocityField(
            d_z=self.d_z,
            cond_dim=self.cond_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
        )
        self.scorer = CallosumCandidateScorer(
            d_z=self.d_z,
            cond_dim=self.cond_dim,
            d_energy=max(64, self.hidden_dim // 2),
        )
        self.register_buffer(
            "branch_load_ema",
            torch.full((self.num_modes,), 1.0 / float(self.num_modes), dtype=torch.float32),
            persistent=True,
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_kind": "corpus_callosum_readout_v1",
            "mode": self.mode,
            "d_z": self.d_z,
            "cond_dim": self.cond_dim,
            "hidden_dim": self.hidden_dim,
            "principal_rank": self.principal_rank,
            "num_modes": self.num_modes,
            "num_layers": self.num_layers,
            "train_ode_steps": self.train_ode_steps,
            "prior_noise_scale": self.prior_noise_scale,
            "alpha_max": self.alpha_max,
            "beta_max": self.beta_max,
            "repel_cos_threshold": self.repel_cos_threshold,
            "ema_decay": self.ema_decay,
            "ema_balance_strength": self.ema_balance_strength,
        }

    def save_checkpoint(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "config": self.get_config(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "meta": extra_meta or {},
        }
        tmp = f"{path}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    @classmethod
    def load_checkpoint(
        cls, path: str, device: Union[str, torch.device] = "cpu"
    ) -> "CorpusCallosumReadoutV1":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(payload["config"])
        cfg.pop("model_kind", None)
        mod = cls(**cfg)
        mod.load_state_dict(payload["state_dict"], strict=True)
        return mod.to(torch.device(device))

    # ------------------------------------------------------------------
    # Soft Carry-Over Background & Innovation Polar Decomposition
    # ------------------------------------------------------------------

    def compute_soft_carryover(
        self,
        cond: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute `#114`-safe bounded soft carry-over background `b_t` (zeros in `full_u_indep4`)."""
        bsz = cond.size(0)
        device = cond.device
        zeros_1 = torch.zeros((bsz, 1), device=device, dtype=torch.float32)
        zeros_d = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)

        if not self.is_delta_mode:
            prev_valid = (
                (u_prev.detach().float().norm(p=2, dim=-1, keepdim=True) > 1e-4)
                if u_prev is not None
                else torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            )
            return {
                "b_t": zeros_d,
                "alpha_t": zeros_1,
                "alpha_eff": zeros_1,
                "beta_t": zeros_1,
                "c_ctx": zeros_d,
                "prev_valid": prev_valid,
                "u_prev_unit": zeros_d,
            }

        assert self.bg_in is not None
        assert self.bg_macro_proj is not None
        assert self.alpha_head is not None
        assert self.beta_head is not None
        assert self.ctx_readout is not None

        ref_w = self.alpha_head.weight
        h_bg = self.bg_in(_cast_for_mod(cond, ref_w))
        if u_macro is not None:
            h_bg = h_bg + F.silu(self.bg_macro_proj(_cast_for_mod(u_macro, ref_w)))

        raw_alpha = self.alpha_head(h_bg)
        raw_beta = self.beta_head(h_bg)
        raw_ctx = self.ctx_readout(h_bg)

        with _fp32_guard(device):
            alpha_t = self.alpha_max * torch.sigmoid(raw_alpha.float())
            beta_t = self.beta_max * torch.sigmoid(raw_beta.float())
            c_ctx = F.normalize(raw_ctx.float(), p=2, dim=-1, eps=1e-6)

            if u_prev is not None:
                # Detach u_prev so gradients update alpha_t/beta_t/c_ctx cleanly without leaking
                u_prev_f = u_prev.detach().float()
                prev_valid = u_prev_f.norm(p=2, dim=-1, keepdim=True) > 1e-4
                u_prev_unit = torch.where(
                    prev_valid,
                    F.normalize(u_prev_f, p=2, dim=-1, eps=1e-6),
                    zeros_d,
                )
                alpha_eff = torch.where(prev_valid, alpha_t, zeros_1)
                b_t = alpha_eff * u_prev_unit + beta_t * c_ctx
            else:
                prev_valid = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
                u_prev_unit = zeros_d
                alpha_eff = zeros_1
                b_t = beta_t * c_ctx

            return {
                "b_t": b_t,
                "alpha_t": alpha_t,
                "alpha_eff": alpha_eff,
                "beta_t": beta_t,
                "c_ctx": c_ctx,
                "prev_valid": prev_valid,
                "u_prev_unit": u_prev_unit,
            }

    @staticmethod
    def decompose_innovation_target(
        u_gt: torch.Tensor,
        b_t: torch.Tensor,
        rho_min: float = 0.05,
        rho_max: float = 2.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decompose `delta_raw = u_gt - b_t` into unit direction `hat_delta_gt` and bounded `rho_gt`."""
        with _fp32_guard(u_gt.device):
            u_unit = F.normalize(u_gt.float(), p=2, dim=-1, eps=1e-6)
            delta_raw = u_unit - b_t.float()
            rho_raw = delta_raw.norm(p=2, dim=-1, keepdim=True)
            # Safe fallback direction if delta_raw ever approaches 0
            hat_delta_gt = torch.where(
                rho_raw > 1e-6,
                F.normalize(delta_raw, p=2, dim=-1, eps=1e-6),
                u_unit,
            )
            rho_gt = rho_raw.clamp(min=float(rho_min), max=float(rho_max))
            return hat_delta_gt, rho_gt, delta_raw

    @staticmethod
    def synthesize_from_innovation(
        b_t: torch.Tensor,
        delta_hat_k: torch.Tensor,
        rho_k: torch.Tensor,
    ) -> torch.Tensor:
        """Direct skip synthesis (`#091` DPI-safe): `Normalize(b_t + rho_k * delta_hat_k)`."""
        with _fp32_guard(delta_hat_k.device):
            b_exp = b_t.float().unsqueeze(1) if delta_hat_k.ndim == 3 and b_t.ndim == 2 else b_t.float()
            raw = b_exp + rho_k.float() * F.normalize(delta_hat_k.float(), p=2, dim=-1, eps=1e-6)
            return F.normalize(raw, p=2, dim=-1, eps=1e-6)

    # ------------------------------------------------------------------
    # K=4 Independent Mode Anchors & u_prev-Free Geodesic Unroll
    # ------------------------------------------------------------------

    def predict_mode_priors(
        self,
        cond: torch.Tensor,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Predict `K=4` independent mode anchors `(mu_k, sigma_128_k, rho_k)` with ZERO `u_prev`."""
        device = cond.device
        ref_w = self.mu_k_weight
        h = self.prior_in(_cast_for_mod(cond, ref_w))
        if u_macro is not None:
            h = h + F.silu(self.prior_macro_proj(_cast_for_mod(u_macro, ref_w)))

        # (B, K, H) -> (K, B, H) for single batched per-mode linear projection
        h_k = F.silu(h.unsqueeze(1) + _cast_for_mod(self.mode_prior_emb, ref_w).unsqueeze(0))
        h_kb = h_k.transpose(0, 1).contiguous()  # (K, B, H)

        raw_mu_kb = (
            torch.bmm(h_kb, self.mu_k_weight.transpose(1, 2)) + self.mu_k_bias.unsqueeze(1)
        )  # (K, B, d_z)
        raw_sig_kb = (
            torch.bmm(h_kb, self.sigma_k_weight.transpose(1, 2)) + self.sigma_k_bias.unsqueeze(1)
        )  # (K, B, principal_rank)

        raw_rho_kb: Optional[torch.Tensor] = None
        if self.is_delta_mode and self.rho_k_weight is not None and self.rho_k_bias is not None:
            raw_rho_kb = (
                torch.bmm(h_kb, self.rho_k_weight.transpose(1, 2)) + self.rho_k_bias.unsqueeze(1)
            )  # (K, B, 1)

        with _fp32_guard(device):
            mu_k = F.normalize(raw_mu_kb.transpose(0, 1).float(), p=2, dim=-1, eps=1e-6)  # (B, K, D)
            inv_sqrt_r = 1.0 / math.sqrt(float(max(self.principal_rank, 1)))
            sigma_128_k = (
                0.08 + 0.30 * torch.sigmoid(raw_sig_kb.transpose(0, 1).float())
            ) * inv_sqrt_r  # (B, K, r)
            if raw_rho_kb is not None:
                rho_k = 0.05 + 1.95 * torch.sigmoid(raw_rho_kb.transpose(0, 1).float())  # (B, K, 1)
            else:
                rho_k = torch.ones((cond.size(0), self.num_modes, 1), device=device, dtype=torch.float32)

        return {"mu_k": mu_k, "sigma_128_k": sigma_128_k, "rho_k": rho_k}

    def _build_k_initial_points(
        self,
        mu_k: torch.Tensor,
        sigma_128_k: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample initial points `u0_bk: (B, K, D)` on $S^{D-1}$ inside each branch's own Principal-128 cone."""
        with _fp32_guard(mu_k.device):
            mu_f = mu_k.float()
            sig_f = sigma_128_k.float()
            bsz, k, _ = mu_f.shape
            if deterministic or self.prior_noise_scale == 0.0:
                return mu_f
            eps_k = torch.randn(
                (bsz, k, self.principal_rank),
                device=mu_f.device,
                dtype=torch.float32,
                generator=generator,
            )
            sub_k = self.prior_noise_scale * sig_f * eps_k
            lifted = whitener.lift_principal(sub_k.reshape(bsz * k, self.principal_rank))
            mu_flat = mu_f.reshape(bsz * k, self.d_z)
            tan_k = project_tangent(mu_flat, lifted)
            return spherical_exp_map(mu_flat, tan_k).view(bsz, k, self.d_z)

    def _unroll_k_geodesic(
        self,
        u0_bk: torch.Tensor,
        cond: torch.Tensor,
        steps: int,
        u_macro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Evolve all `K` branches in parallel for `steps` geodesic steps on $S^{D-1}$ (ZERO `u_prev`!)."""
        bsz, k, _ = u0_bk.shape
        device = u0_bk.device
        ref_w = self.vel_net.x_in.weight

        u_flat = u0_bk.float().reshape(bsz * k, self.d_z)
        cond_flat = (
            _cast_for_mod(cond, ref_w).unsqueeze(1).expand(bsz, k, self.cond_dim).reshape(bsz * k, self.cond_dim)
        )
        macro_flat = (
            _cast_for_mod(u_macro, ref_w).unsqueeze(1).expand(bsz, k, self.d_z).reshape(bsz * k, self.d_z)
            if u_macro is not None
            else None
        )
        mode_flat = (
            _cast_for_mod(self.mode_vel_emb, ref_w)
            .unsqueeze(0)
            .expand(bsz, k, self.hidden_dim)
            .reshape(bsz * k, self.hidden_dim)
        )

        n_steps = max(1, int(steps))
        dt = 1.0 / float(n_steps)
        traj_u: List[torch.Tensor] = []
        traj_v: List[torch.Tensor] = []
        for m in range(n_steps):
            tau = torch.full((bsz * k,), float(m) * dt, device=device, dtype=torch.float32)
            raw_v = self.vel_net(
                x_cur=u_flat,
                tau=tau,
                cond=cond_flat,
                mode_emb=mode_flat,
                u_macro=macro_flat,
            )
            with _fp32_guard(device):
                v_tan = project_tangent(u_flat, raw_v)
                traj_u.append(u_flat.view(bsz, k, self.d_z))
                traj_v.append(v_tan.view(bsz, k, self.d_z))
                u_flat = spherical_exp_map(u_flat, dt * v_tan)

        return u_flat.view(bsz, k, self.d_z), traj_u, traj_v

    # ------------------------------------------------------------------
    # Training Loss (EMA-Balanced WTA, u_prev-Free Flow, Contrastive Scorer)
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        z1_wht: torch.Tensor,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        u_ctx: Optional[torch.Tensor] = None,
        prev_jitter_cos: Optional[float] = None,
        prev_jitter_prob: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = z1_wht.device
        bsz = z1_wht.size(0)
        k = self.num_modes

        if bsz == 0:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            return zero, {"loss_total": 0.0}

        # Scheduled on-policy spherical write-back jitter (#092)
        u_prev_eff = (
            apply_spherical_prev_jitter(
                u_prev,
                jitter_cos=float(prev_jitter_cos),
                jitter_prob=float(prev_jitter_prob),
            )
            if (prev_jitter_cos is not None and float(prev_jitter_prob) > 0.0 and u_prev is not None)
            else u_prev
        )

        # 1. Soft Carry-Over Background (Arm 2) or Zero (Arm 1)
        bg = self.compute_soft_carryover(cond, u_prev=u_prev_eff, u_macro=u_macro)
        b_t = bg["b_t"]

        with _fp32_guard(device):
            u_gt = F.normalize(z1_wht.float(), p=2, dim=-1, eps=1e-6)
            if self.is_delta_mode:
                hat_delta_gt, rho_gt, _ = self.decompose_innovation_target(u_gt, b_t.detach())
                target_dir = hat_delta_gt
            else:
                rho_gt = torch.ones((bsz, 1), device=device, dtype=torch.float32)
                target_dir = u_gt

        # 2. K=4 Independent Mode Priors (STRICTLY ZERO u_prev!)
        priors = self.predict_mode_priors(cond, u_macro=u_macro)
        mu_k = priors["mu_k"]  # (B, K, D)
        sigma_128_k = priors["sigma_128_k"]  # (B, K, r)
        rho_k = priors["rho_k"]  # (B, K, 1)

        with _fp32_guard(device):
            u0_bk = self._build_k_initial_points(
                mu_k.detach(), sigma_128_k.detach(), whitener, deterministic=False
            )

        # 3. u_prev-Free On-Policy Geodesic Unroll across K branches
        u_end_bk, traj_u, traj_v = self._unroll_k_geodesic(
            u0_bk, cond, steps=self.train_ode_steps, u_macro=u_macro
        )

        with _fp32_guard(device):
            if self.is_delta_mode:
                u_hat_bk_det = self.synthesize_from_innovation(
                    b_t.detach(), u_end_bk.detach(), rho_k.detach()
                )
            else:
                u_hat_bk_det = u_end_bk.detach()

            # 4. EMA-Balanced Winner-Take-All (#051) — ZERO shared mu_u!
            with torch.no_grad():
                cos_dir_bk = (u_end_bk.detach() * target_dir.unsqueeze(1)).sum(dim=-1)  # (B, K)
                if self.is_delta_mode:
                    cos_full_bk = (u_hat_bk_det * u_gt.unsqueeze(1)).sum(dim=-1)
                    wta_score = 0.5 * cos_dir_bk + 0.5 * cos_full_bk
                else:
                    wta_score = cos_dir_bk
                ema_cur = self.branch_load_ema.to(device=device, dtype=torch.float32)
                b_ema = -self.ema_balance_strength * (ema_cur - (1.0 / float(k))).unsqueeze(0)
                k_star = (wta_score + b_ema).argmax(dim=-1)  # (B,)
                if self.training and bsz > 0:
                    hist_f = F.one_hot(k_star, num_classes=k).float().sum(dim=0) / float(bsz)
                    self.branch_load_ema.copy_(
                        self.ema_decay * self.branch_load_ema
                        + (1.0 - self.ema_decay) * hist_f.to(self.branch_load_ema.device)
                    )

            rows = torch.arange(bsz, device=device)

            # 5. Winner-Only Prior Anchor, Cone NLL, Magnitude MSE, Velocity & Geodesic Endpoint
            mu_win = mu_k[rows, k_star]  # (B, D)
            sig_win = sigma_128_k[rows, k_star]  # (B, r)
            rho_win = rho_k[rows, k_star]  # (B, 1)
            u_win = u_end_bk[rows, k_star]  # (B, D)

            loss_prior_dir = (1.0 - (mu_win * target_dir).sum(dim=-1)).mean()
            tan_gt_128 = whitener.project_principal(spherical_log_map(mu_win.detach(), target_dir))
            loss_prior_cone = (0.5 * (tan_gt_128 / sig_win).pow(2) + torch.log(sig_win)).mean()
            loss_prior = loss_prior_dir + 0.15 * loss_prior_cone

            if self.is_delta_mode:
                loss_rho = F.mse_loss(rho_win, rho_gt.detach())
            else:
                loss_rho = torch.zeros((), device=device, dtype=torch.float32)

            dt = 1.0 / float(self.train_ode_steps)
            vel_losses: List[torch.Tensor] = []
            for m, (u_m_bk, v_m_bk) in enumerate(zip(traj_u, traj_v)):
                tau_m = float(m) * dt
                u_m_win = u_m_bk[rows, k_star]
                v_m_win = v_m_bk[rows, k_star]
                v_star = spherical_log_map(u_m_win.detach(), target_dir) / max(1.0 - tau_m, 0.10)
                vel_losses.append((v_m_win - v_star).pow(2).sum(dim=-1).mean())
            loss_vel = torch.stack(vel_losses).mean()

            cos_win = (u_win * target_dir).sum(dim=-1).clamp(-0.99999, 0.99999)
            loss_geo_win = torch.acos(cos_win).mean() + (1.0 - cos_win).mean()

            # 6. Gentle Bounded Carry-Over & Direct Skip Synthesis Loss (Arm 2 only)
            if self.is_delta_mode:
                u_hat_win = self.synthesize_from_innovation(b_t, u_win.detach(), rho_win)
                loss_synth = (1.0 - (u_hat_win * u_gt).sum(dim=-1)).mean()

                prev_valid = bg["prev_valid"]
                u_prev_unit = bg["u_prev_unit"]
                alpha_eff = bg["alpha_eff"]
                beta_t = bg["beta_t"]

                # Calibrate b_t gently against bounded projection of u_gt onto span(u_prev, anchor_ctx)
                alpha_star = torch.where(
                    prev_valid,
                    (u_gt * u_prev_unit).sum(dim=-1, keepdim=True).clamp(0.0, self.alpha_max),
                    torch.zeros_like(alpha_eff),
                )
                ctx_ref = u_ctx if u_ctx is not None else u_macro
                if ctx_ref is not None:
                    ctx_f = ctx_ref.detach().float()
                    ctx_valid = ctx_f.norm(p=2, dim=-1, keepdim=True) > 1e-4
                    u_ctx_unit = torch.where(
                        ctx_valid,
                        F.normalize(ctx_f, p=2, dim=-1, eps=1e-6),
                        torch.zeros_like(ctx_f),
                    )
                    # Orthogonalize u_ctx_unit against u_prev_unit (2-vector MGS)
                    r_ctx = u_ctx_unit - (u_ctx_unit * u_prev_unit).sum(dim=-1, keepdim=True) * u_prev_unit
                    r_ctx_n = r_ctx.norm(p=2, dim=-1, keepdim=True)
                    e_ctx = torch.where(
                        (r_ctx_n > 1e-4) & ctx_valid,
                        r_ctx / r_ctx_n.clamp(min=1e-4),
                        torch.zeros_like(r_ctx),
                    )
                    beta_star = ((u_gt - alpha_star * u_prev_unit) * e_ctx).sum(
                        dim=-1, keepdim=True
                    ).clamp(0.0, self.beta_max)
                    b_star = alpha_star * u_prev_unit + beta_star * e_ctx
                    # Cap total ||b_star|| <= 0.65 so delta_raw always retains rich residual innovation
                    b_star_n = b_star.norm(p=2, dim=-1, keepdim=True)
                    b_star = torch.where(
                        b_star_n > self.alpha_max,
                        b_star * (self.alpha_max / b_star_n.clamp(min=1e-5)),
                        b_star,
                    )
                    loss_bg_proj = F.mse_loss(b_t, b_star.detach())
                else:
                    loss_bg_proj = (
                        F.mse_loss(alpha_eff, alpha_star.detach())
                        + 0.25 * (beta_t - 0.20).pow(2).mean()
                    )

                # Soft guard against alpha_t drifting toward the copy ceiling
                loss_alpha_reg = F.relu(alpha_eff - 0.45).pow(2).mean()
                loss_bg = 0.15 * loss_synth + 0.20 * loss_bg_proj + 0.05 * loss_alpha_reg
            else:
                loss_synth = torch.zeros((), device=device, dtype=torch.float32)
                loss_bg = torch.zeros((), device=device, dtype=torch.float32)

            # 7. Within-Sample Inter-Branch Angular Repulsion (#076-safe: ONLY across K modes per sample!)
            if k > 1:
                eye_k = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)
                sim_end_kk = torch.bmm(u_end_bk, u_end_bk.transpose(1, 2))
                sim_mu_kk = torch.bmm(mu_k, mu_k.transpose(1, 2))
                thr = self.repel_cos_threshold
                loss_repel_end = F.relu(sim_end_kk.masked_select(~eye_k) - thr).mean()
                loss_repel_mu = F.relu(sim_mu_kk.masked_select(~eye_k) - thr).mean()
                loss_repel = loss_repel_end + 0.50 * loss_repel_mu
            else:
                loss_repel = torch.zeros((), device=device, dtype=torch.float32)

            # 8. Contrastive Candidate Scorer Training (In-Batch InfoNCE + Hard u_prev Negative + Branch Ranking)
            n_neg_batch = min(max(bsz - 1, 0), 15)
            neg_list: List[torch.Tensor] = []
            # Cavity batch mean negative
            u_cavity = F.normalize(
                u_gt.mean(dim=0, keepdim=True).expand(bsz, -1), p=2, dim=-1, eps=1e-6
            )
            neg_list.append(u_cavity)
            if n_neg_batch > 0:
                step_stride = max(1, (bsz - 1) // n_neg_batch)
                for ni in range(1, n_neg_batch + 1):
                    shift = ((ni * step_stride - 1) % (bsz - 1)) + 1
                    neg_list.append(torch.roll(u_gt, shifts=shift, dims=0))
            else:
                neg_list.append(F.normalize(-u_gt, p=2, dim=-1, eps=1e-6))

            # Hard u_prev negative when u_prev is valid and genuinely distinct (cos < 0.75)
            if u_prev is not None:
                u_prev_clean = u_prev.detach().float()
                p_val = u_prev_clean.norm(p=2, dim=-1) > 1e-4
                u_prev_n = torch.where(
                    p_val.unsqueeze(-1),
                    F.normalize(u_prev_clean, p=2, dim=-1, eps=1e-6),
                    u_cavity,
                )
                cos_gt_prev = (u_gt * u_prev_n).sum(dim=-1)
                hard_prev_active = p_val & (cos_gt_prev < 0.75)
            else:
                u_prev_n = u_cavity
                hard_prev_active = torch.zeros((bsz,), device=device, dtype=torch.bool)

            # Candidate pack: [0]=u_gt (pos), [1]=u_prev_hard_neg, [2..]=cavity + in-batch negs, [last K]=u_hat_bk
            contrast_cands = torch.stack([u_gt, u_prev_n] + neg_list, dim=1)  # (B, 2 + N_neg, D)
            n_contrast = contrast_cands.size(1)
            all_cands = torch.cat([contrast_cands, u_hat_bk_det], dim=1)

        s_all = self.scorer(all_cands, cond, whitener, u_macro=u_macro)

        with _fp32_guard(device):
            s_contrast = s_all[:, :n_contrast].float()
            s_branches = s_all[:, n_contrast:].float()  # (B, K)

            # Mask invalid hard-prev negs and accidental near-duplicate in-batch negatives
            neg_cands = contrast_cands[:, 1:, :]  # (B, n_contrast - 1, D)
            cos_neg_pos = (neg_cands * u_gt.unsqueeze(1)).sum(dim=-1)
            neg_invalid = cos_neg_pos > 0.95
            neg_invalid[:, 0] = ~hard_prev_active

            # Mild hard-negative boost on u_prev_hard_neg logit to push scorer decisively away from copying
            logits_nce = s_contrast / 0.25
            prev_boost = torch.where(
                hard_prev_active,
                torch.full((bsz,), 0.25 / 0.25, device=device, dtype=torch.float32),
                torch.zeros((bsz,), device=device, dtype=torch.float32),
            )
            logits_nce = torch.cat(
                [
                    logits_nce[:, 0:1],
                    (logits_nce[:, 1:2] + prev_boost.unsqueeze(1)).masked_fill(
                        neg_invalid[:, 0:1], float("-inf")
                    ),
                    logits_nce[:, 2:].masked_fill(neg_invalid[:, 1:], float("-inf")),
                ],
                dim=1,
            )
            nce_targets = torch.zeros((bsz,), device=device, dtype=torch.long)
            loss_scorer_nce = F.cross_entropy(logits_nce, nce_targets)

            # Branch-quality alignment so argmax_k scorer(u_hat_k) beats random and tracks oracle best-of-K
            true_branch_cos = (u_hat_bk_det * u_gt.unsqueeze(1)).sum(dim=-1)  # (B, K)
            branch_targets = true_branch_cos.argmax(dim=-1)
            loss_scorer_branch = F.cross_entropy(s_branches * 4.0, branch_targets)
            soft_targets = F.softmax(true_branch_cos / 0.06, dim=-1)
            loss_scorer_kl = F.kl_div(
                F.log_softmax(s_branches * 4.0, dim=-1), soft_targets, reduction="batchmean"
            )
            loss_scorer = 0.45 * loss_scorer_nce + 0.35 * loss_scorer_branch + 0.20 * loss_scorer_kl

            total = (
                loss_prior
                + 0.35 * loss_vel
                + 0.85 * loss_geo_win
                + 0.40 * loss_rho
                + loss_bg
                + 0.30 * loss_repel
                + 0.40 * loss_scorer
            )

            probs_ema = self.branch_load_ema.detach().float().clamp(min=1e-6)
            probs_ema = probs_ema / probs_ema.sum().clamp(min=1e-6)
            mode_ent = float(-(probs_ema * torch.log(probs_ema)).sum().item())
            return total, {
                "loss_total": float(total.detach().item()),
                "loss_prior": float(loss_prior.detach().item()),
                "loss_vel": float(loss_vel.detach().item()),
                "loss_geo_win": float(loss_geo_win.detach().item()),
                "loss_rho": float(loss_rho.detach().item()),
                "loss_bg": float(loss_bg.detach().item()),
                "loss_synth": float(loss_synth.detach().item()),
                "loss_repel": float(loss_repel.detach().item()),
                "loss_scorer": float(loss_scorer.detach().item()),
                "mode_entropy": mode_ent,
                "mean_alpha": float(bg["alpha_eff"].detach().mean().item()),
                "mean_beta": float(bg["beta_t"].detach().mean().item()),
                "mean_rho": float(rho_k.detach().mean().item()),
            }

    # ------------------------------------------------------------------
    # Inference / Branch Inspection (Drop-In Compatible with ModeQuerySubspaceGeodesicHeadV5)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def inspect_branches(
        self,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_prev: Optional[torch.Tensor] = None,
        u_macro: Optional[torch.Tensor] = None,
        steps: int = 8,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Generate all `K=4` unranked branches `(B, K, D)` + scorer logits + soft carry-over diagnostics."""
        with _fp32_guard(cond.device):
            bg = self.compute_soft_carryover(cond, u_prev=u_prev, u_macro=u_macro)
            b_t = bg["b_t"]
            priors = self.predict_mode_priors(cond, u_macro=u_macro)
            mu_k = priors["mu_k"]
            sigma_128_k = priors["sigma_128_k"]
            rho_k = priors["rho_k"]

            u0_bk = self._build_k_initial_points(
                mu_k, sigma_128_k, whitener, deterministic=deterministic, generator=generator
            )
            delta_end_bk, _, _ = self._unroll_k_geodesic(
                u0_bk, cond, steps=int(steps), u_macro=u_macro
            )
            if self.is_delta_mode:
                u_bk = self.synthesize_from_innovation(b_t, delta_end_bk, rho_k)
            else:
                u_bk = F.normalize(delta_end_bk, p=2, dim=-1, eps=1e-6)

            energy_scores = self.scorer(u_bk, cond, whitener, u_macro=u_macro)  # (B, K)
            return {
                "mu_k": mu_k,
                "sigma_128_k": sigma_128_k,
                "rho_k": rho_k,
                "delta_bk": delta_end_bk,
                "u_bk": u_bk,
                "energy_scores": energy_scores,
                "b_t": b_t,
                "alpha_t": bg["alpha_t"],
                "alpha_eff": bg["alpha_eff"],
                "beta_t": bg["beta_t"],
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
        """Drop-in compatible `sample()` returning unit-sphere + Left-Brain physical sphere pair."""
        _ = num_candidates  # Natively generates K=self.num_modes candidates
        with _fp32_guard(cond.device):
            bsz = cond.size(0)
            k = self.num_modes
            br = self.inspect_branches(
                cond=cond,
                whitener=whitener,
                u_prev=u_prev,
                u_macro=u_macro,
                steps=int(steps),
                deterministic=deterministic,
                generator=generator,
            )
            u_bk = br["u_bk"]  # (B, K, D)
            mu_k = br["mu_k"]  # (B, K, D)
            energy_scores = br["energy_scores"]  # (B, K)

            order = torch.argsort(energy_scores, dim=-1, descending=True)
            best_idx = order[:, 0]
            u_top1 = u_bk.gather(
                1, best_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_z)
            ).squeeze(1)
            mu_top1 = mu_k.gather(
                1, best_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_z)
            ).squeeze(1)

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
                "mu_u": mu_top1,
                "mu_k": mu_k,
                "u_bk": u_bk,
                "z_raw_sphere": z_raw_top1,
                "z_wht_exact": z_wht_exact,
                "pre_proj_wht_rms": diag["pre_proj_wht_rms"],
                "pre_proj_phys_norm": diag["pre_proj_phys_norm"],
                "candidates_z_raw": cand_raw.view(bsz, k, self.d_z),
                "candidates_u_wht": F.normalize(
                    cand_wht.view(bsz, k, self.d_z), p=2, dim=-1, eps=1e-6
                ),
                "energy_scores": scores_ranked,
                "selected_mode_idx": best_idx,
                "alpha_t": br["alpha_t"],
                "alpha_eff": br["alpha_eff"],
                "beta_t": br["beta_t"],
                "rho_k": br["rho_k"],
                "b_t": br["b_t"],
            }


# ---------------------------------------------------------------------------
# Non-Invasive Runtime Planner Wrappers (ZERO Edits to Phase5V6ReasoningPlanner)
# ---------------------------------------------------------------------------


@contextmanager
def attach_callosum_to_planner_ctx(
    planner: Any,
    micro_callosum: Optional[CorpusCallosumReadoutV1] = None,
    macro_callosum: Optional[CorpusCallosumReadoutV1] = None,
    disable_pointer: bool = True,
) -> Iterator[Any]:
    """Temporarily swap `planner.micro_flow_head` / `planner.macro_flow_head` and optionally disable pointer.

    Guarantees strict restoration of original heads, `copy_snap_threshold`, and forward hook removal
    in `finally:` even if an exception occurs inside the block.
    """
    orig_micro = planner.micro_flow_head
    orig_macro = planner.macro_flow_head
    orig_snap_thr = float(getattr(planner, "copy_snap_threshold", 0.55))
    hook_handle = None
    try:
        if micro_callosum is not None:
            planner.micro_flow_head = micro_callosum
        if macro_callosum is not None:
            planner.macro_flow_head = macro_callosum
        if disable_pointer:
            planner.copy_snap_threshold = max(orig_snap_thr, 1.01)
            if (
                getattr(planner, "uses_latent_pointer", False)
                and getattr(planner, "prompt_pointer_head", None) is not None
            ):
                def _zero_ptr_hook(
                    _mod: Any, _args: Any, _kwargs: Dict[str, Any], output: Dict[str, torch.Tensor]
                ) -> Dict[str, torch.Tensor]:
                    out_eff = dict(output)
                    out_eff["pi"] = torch.zeros_like(output["pi"])
                    out_eff["has_any_eff"] = torch.zeros_like(output["has_any_eff"])
                    return out_eff

                hook_handle = planner.prompt_pointer_head.register_forward_hook(
                    _zero_ptr_hook, with_kwargs=True
                )
        yield planner
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        planner.micro_flow_head = orig_micro
        planner.macro_flow_head = orig_macro
        if hasattr(planner, "copy_snap_threshold"):
            planner.copy_snap_threshold = orig_snap_thr


class CallosumPlannerAdapter:
    """Thin non-invasive runtime adapter coupling a frozen Right-Brain planner to Callosum heads."""

    def __init__(
        self,
        planner: Any,
        micro_callosum: Optional[CorpusCallosumReadoutV1] = None,
        macro_callosum: Optional[CorpusCallosumReadoutV1] = None,
        disable_pointer: bool = True,
    ) -> None:
        self.planner = planner
        self.micro_callosum = micro_callosum
        self.macro_callosum = macro_callosum
        self.disable_pointer = bool(disable_pointer)

    def context(self) -> Any:
        return attach_callosum_to_planner_ctx(
            self.planner,
            micro_callosum=self.micro_callosum,
            macro_callosum=self.macro_callosum,
            disable_pointer=self.disable_pointer,
        )

    @torch.no_grad()
    def rollout_reasoning_closed_loop(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        with self.context():
            return self.planner.rollout_reasoning_closed_loop(*args, **kwargs)
