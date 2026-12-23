"""Core modules for Route A Phase A0 Probe (#115):
1. PrincipalSubspaceProjector: FP64 CPU SVD principal subspace + nonlinear ridge-tail lifter.
2. SoftTurnSpokenSubspaceDeflator: Differentiable soft Gram-Schmidt deflation preserving shared topic.
3. CoarseIntentRightBrainA0: Lightweight multi-sentence coarse-coordinate Right-Brain planner.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.v62_prog_collapse.modules import TurnSpokenSubspaceDeflator
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    AntiStagnationInfoNCELossV5,
    MPSafeLayerNorm,
    PureZGodWhitenerV5,
    _fp32_guard,
)
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    LatentPromptPointerHeadV6,
    PromptCrossReadoutV6,
)


class PrincipalSubspaceProjector(nn.Module):
    """FP64 CPU SVD principal-subspace projector with optional nonlinear ridge-tail lift.

    On exact training PCA coordinates c_k = (z - mu) @ V[:, :k], linear cross-covariance
    c_k^T c_tail is identically zero by SVD orthogonality. To capture real manifold curvature
    between top-k coordinates and the orthogonal tail without out-of-distribution blowup,
    W_tail_k maps bounded smooth features phi(c_k) = [s_k, silu(s_k), 1] (s_k = c_k / std_k)
    to c_tail via sample-normalized closed-form FP64 ridge regression.
    """

    def __init__(self, d_z: int = 1024) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.register_buffer("mu_sub", torch.zeros(self.d_z, dtype=torch.float32))
        self.register_buffer("V_all", torch.eye(self.d_z, dtype=torch.float32))
        self.register_buffer("evr_cumsum", torch.ones(self.d_z, dtype=torch.float32))
        self.register_buffer("pc_std", torch.ones(self.d_z, dtype=torch.float32))
        self._ridge_ks: List[int] = []
        self.fitted = False

    def _ridge_buf_name(self, k: int) -> str:
        return f"W_tail_{int(k)}"

    def has_ridge_tail(self, k: int) -> bool:
        return hasattr(self, self._ridge_buf_name(k))

    def _set_ridge_tail(self, k: int, mat: torch.Tensor) -> None:
        name = self._ridge_buf_name(k)
        if hasattr(self, name):
            buf = getattr(self, name)
            if buf.shape == mat.shape:
                buf.copy_(mat.to(device=buf.device, dtype=buf.dtype))
                return
            delattr(self, name)
        self.register_buffer(name, mat.to(device=self.mu_sub.device, dtype=torch.float32))
        if int(k) not in self._ridge_ks:
            self._ridge_ks.append(int(k))

    @staticmethod
    def _ridge_features(c_k: torch.Tensor, std_k: torch.Tensor) -> torch.Tensor:
        s_k = c_k / std_k.clamp(min=1e-4)
        ones = torch.ones(*c_k.shape[:-1], 1, device=c_k.device, dtype=c_k.dtype)
        return torch.cat([s_k, F.silu(s_k), ones], dim=-1)

    @torch.no_grad()
    def fit(
        self,
        z_wht_train: torch.Tensor,
        ridge_ks: Sequence[int] = (64, 128),
        ridge_lambda: float = 1e-2,
    ) -> Dict[int, float]:
        """Fit full orthonormal PCA basis in FP64 on CPU and cache optional ridge tails."""
        target_dev = self.mu_sub.device
        z_cpu64 = z_wht_train.detach().to(device="cpu", dtype=torch.float64)
        n, d = z_cpu64.shape
        assert d == self.d_z, f"Expected dim {self.d_z}, got {d}"

        mu64 = z_cpu64.mean(dim=0)
        zc64 = z_cpu64 - mu64.unsqueeze(0)
        _, svals, vh = torch.linalg.svd(zc64, full_matrices=False)
        v_raw = vh.t()
        r = v_raw.shape[1]
        if r < self.d_z:
            q_pad, _ = torch.linalg.qr(torch.cat([v_raw, torch.eye(self.d_z, dtype=torch.float64)], dim=1))
            v_all64 = q_pad[:, : self.d_z].clone()
            v_all64[:, :r] = v_raw
        else:
            v_all64 = v_raw[:, : self.d_z]

        eigvals = torch.zeros(self.d_z, dtype=torch.float64)
        eigvals[: svals.numel()] = svals ** 2
        evr_cum64 = (torch.cumsum(eigvals, dim=0) / eigvals.sum().clamp(min=1e-12)).clamp(0.0, 1.0)
        c_all64 = zc64 @ v_all64
        pc_std64 = c_all64.std(dim=0, unbiased=False).clamp(min=1e-4)

        self.mu_sub.copy_(mu64.float().to(target_dev))
        self.V_all.copy_(v_all64.float().to(target_dev))
        self.evr_cumsum.copy_(evr_cum64.float().to(target_dev))
        self.pc_std.copy_(pc_std64.float().to(target_dev))

        for k in ridge_ks:
            k_int = int(k)
            if not (0 < k_int < self.d_z):
                continue
            phi64 = self._ridge_features(c_all64[:, :k_int], pc_std64[:k_int])
            f_dim = phi64.shape[-1]
            eff_lam = float(ridge_lambda) + 0.25 * float(f_dim) / max(1.0, float(n))
            xtx = (phi64.t() @ phi64) / max(1.0, float(n)) + eff_lam * torch.eye(f_dim, dtype=torch.float64)
            xty = (phi64.t() @ c_all64[:, k_int:]) / max(1.0, float(n))
            self._set_ridge_tail(k_int, torch.linalg.solve(xtx, xty).float())

        self.fitted = True
        evr_ks = [k for k in (16, 32, 64, 96, 128, 192, 256, 512, 1024) if k <= self.d_z]
        if self.d_z not in evr_ks:
            evr_ks.append(self.d_z)
        return {k: round(float(evr_cum64[k - 1].item()), 6) for k in evr_ks}

    def project(self, z_wht: torch.Tensor, k: int) -> torch.Tensor:
        k_int = int(k)
        assert 1 <= k_int <= self.d_z, f"Invalid rank k={k_int} for d_z={self.d_z}"
        z_dev = z_wht.to(device=self.mu_sub.device, dtype=torch.float32)
        with _fp32_guard(z_dev.device):
            return (z_dev - self.mu_sub) @ self.V_all[:, :k_int]

    def lift(self, c_k: torch.Tensor, k: int, use_ridge_tail: bool = False) -> torch.Tensor:
        k_int = int(k)
        assert 1 <= k_int <= self.d_z, f"Invalid rank k={k_int} for d_z={self.d_z}"
        c_dev = c_k.to(device=self.mu_sub.device, dtype=torch.float32)
        with _fp32_guard(c_dev.device):
            z_wht_k = self.mu_sub + c_dev @ self.V_all[:, :k_int].t()
            if use_ridge_tail and k_int < self.d_z and self.has_ridge_tail(k_int):
                w_tail = getattr(self, self._ridge_buf_name(k_int))
                phi = self._ridge_features(c_dev, self.pc_std[:k_int])
                z_wht_k = z_wht_k + (phi @ w_tail) @ self.V_all[:, k_int:].t()
            return z_wht_k

    def truncate_and_lift(
        self,
        z_wht: torch.Tensor,
        k: int,
        whitener: PureZGodWhitenerV5,
        use_ridge_tail: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with _fp32_guard(self.mu_sub.device):
            z_wht_rec = self.lift(self.project(z_wht, k), k, use_ridge_tail=use_ridge_tail)
            z_raw_k, z_wht_k = whitener.to_left_brain_pair(z_wht_rec)
            return z_raw_k, z_wht_k, F.normalize(z_wht_k, p=2, dim=-1, eps=1e-6)


class SoftTurnSpokenSubspaceDeflator(TurnSpokenSubspaceDeflator):
    """Turn-wide MGS spoken basis tracker with differentiable soft deflation.

    Avoids Graveyard #114 hard 100% u_macro deflation by softly attenuating spoken
    projection: u_soft = normalize(u - alpha * (u - r_orth)), preserving shared topic.
    """

    def soft_deflate(
        self,
        u_target: torch.Tensor,
        alpha: Union[float, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with _fp32_guard(self.device):
            u = F.normalize(u_target.to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            r_orth = self._two_pass_mgs_residual(u)
            rho_abs = r_orth.norm(p=2, dim=-1).clamp(min=0.0, max=1.0)
            proj_q = u - r_orth
            if isinstance(alpha, torch.Tensor):
                a = alpha.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)
                while a.ndim < u.ndim:
                    a = a.unsqueeze(-1)
            else:
                a = max(0.0, min(1.0, float(alpha)))
            u_soft_raw = u - a * proj_q
            safe_unit = F.normalize(u_soft_raw, p=2, dim=-1, eps=1e-6)
            zero_mask = (u_soft_raw.norm(p=2, dim=-1) < 1e-5).unsqueeze(-1)
            return torch.where(zero_mask, torch.zeros_like(safe_unit), safe_unit), rho_abs


class CoarseIntentRightBrainA0(nn.Module):
    """Lightweight multi-sentence planner predicting Principal-k coarse coordinates directly."""

    def __init__(
        self,
        d_z: int = 1024,
        d_model: int = 256,
        num_layers: int = 2,
        coarse_k: int = 128,
        use_soft_gs: bool = True,
        r_max: int = 16,
        alpha_max: float = 0.35,
        alpha_init_logit: float = 0.288,
    ) -> None:
        super().__init__()
        self.d_z, self.d_model = int(d_z), int(d_model)
        self.coarse_k, self.use_soft_gs = int(coarse_k), bool(use_soft_gs)
        self.r_max, self.alpha_max = int(r_max), float(alpha_max)
        # Bounded learnable soft deflation factor: 0.35 * sigmoid(0.288) ~= 0.20
        self.alpha_macro_logit = nn.Parameter(torch.tensor(float(alpha_init_logit), dtype=torch.float32))

        self.ctx_in_proj = nn.Linear(d_z, d_model)
        self.macro_in_proj = nn.Linear(d_z * 2 + 2, d_model)
        self.micro_in_proj = nn.Linear(d_z * 3 + 3, d_model)
        self.macro_stream = GatedDeltaNetStreamV6(hidden_dim=d_model, num_layers=num_layers)
        self.micro_stream = GatedDeltaNetStreamV6(hidden_dim=d_model, num_layers=num_layers)
        self.prompt_readout = PromptCrossReadoutV6(d_model=d_model, d_z=d_z, num_heads=4)
        self.prompt_pointer = LatentPromptPointerHeadV6(
            d_model=d_model, d_z=d_z, d_ptr=128, num_heads=4, pure_scalar_gate=True
        )
        self.macro_head = nn.Sequential(
            MPSafeLayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Linear(d_model, d_z)
        )
        self.cond_dim = d_model * 2 + 3
        self.beat_stop_head = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim), nn.Linear(self.cond_dim, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        self.turn_stop_head = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim), nn.Linear(self.cond_dim, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        self.coarse_micro_head = nn.Sequential(
            MPSafeLayerNorm(self.cond_dim + 3 * d_z),
            nn.Linear(self.cond_dim + 3 * d_z, 384),
            nn.SiLU(),
            MPSafeLayerNorm(384),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Linear(384, self.coarse_k),
        )
        self.nce_loss = AntiStagnationInfoNCELossV5(
            temperature=0.07, hard_neg_boost=0.10, progression_margin=0.05, progression_weight=0.5
        )

    def current_alpha_macro(self) -> torch.Tensor:
        if not self.use_soft_gs:
            return torch.zeros((), device=self.alpha_macro_logit.device, dtype=torch.float32)
        return self.alpha_max * torch.sigmoid(self.alpha_macro_logit)

    def _encode_prompt(
        self, prompt_u: torch.Tensor, prompt_mask: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        _, states = self.macro_stream(self.ctx_in_proj(prompt_u.float()), mask=prompt_mask, return_state=True)
        w = prompt_mask.float().unsqueeze(-1)
        u_ctx = F.normalize((prompt_u.float() * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0), p=2, dim=-1, eps=1e-6)
        return states, u_ctx

    def _step_macro(
        self,
        s: int,
        max_s: int,
        u_ctx: torch.Tensor,
        u_prev_global: torch.Tensor,
        macro_states: List[torch.Tensor],
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        deflator: SoftTurnSpokenSubspaceDeflator,
        alpha_macro: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        bsz, dev = u_ctx.shape[0], u_ctx.device
        u_ctx_rem, rho_turn = deflator.deflate(u_ctx) if self.use_soft_gs else (u_ctx, torch.ones(bsz, device=dev))
        s_frac = torch.full((bsz, 1), float(s) / max(1, max_s), device=dev)
        m_in = self.macro_in_proj(torch.cat([u_ctx_rem, u_prev_global, rho_turn.unsqueeze(-1), s_frac], dim=-1))
        h_macro, macro_states = self.macro_stream.step(m_in, macro_states)
        r_p_m, _ = self.prompt_readout(h_macro, prompt_u, prompt_role, prompt_mask)
        u_macro = F.normalize(self.macro_head(torch.cat([h_macro, r_p_m], dim=-1)), p=2, dim=-1, eps=1e-6)
        ptr_m = self.prompt_pointer(h_macro, r_p_m, u_macro, prompt_u, prompt_role, prompt_mask, level_id=0)
        pi_m = ptr_m["pi"].unsqueeze(-1)
        u_macro = F.normalize((1.0 - pi_m) * u_macro + pi_m * ptr_m["u_copy_unit"], p=2, dim=-1, eps=1e-6)
        if self.use_soft_gs and s >= 1:
            u_macro, _ = deflator.soft_deflate(u_macro, alpha_macro)
        tstop_feat = torch.cat([h_macro, r_p_m, rho_turn.unsqueeze(-1), s_frac.expand(bsz, 2)], dim=-1)
        return u_macro, self.turn_stop_head(tstop_feat).squeeze(-1), macro_states

    def _step_micro(
        self,
        k: int,
        u_macro_cur: torch.Tensor,
        u_ctx: torch.Tensor,
        u_prev_global: torch.Tensor,
        rho0: torch.Tensor,
        micro_states: List[torch.Tensor],
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        deflator: SoftTurnSpokenSubspaceDeflator,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        bsz, dev = u_ctx.shape[0], u_ctx.device
        if self.use_soft_gs:
            u_rem_sk, rho_abs = deflator.deflate(u_macro_cur)
            if k == 0:
                rho0 = rho_abs.clamp(min=1e-4)
            rho_rel = (rho_abs / rho0).clamp(0.0, 1.0)
            _, rho_turn_k = deflator.deflate(u_ctx)
        else:
            u_rem_sk = u_macro_cur
            rho_abs = rho_rel = rho_turn_k = torch.ones(bsz, device=dev)
        scalars = torch.stack([rho_abs, rho_rel, rho_turn_k], dim=-1)
        x_mic = self.micro_in_proj(torch.cat([u_macro_cur, u_rem_sk, u_prev_global, scalars], dim=-1))
        h_mic, micro_states = self.micro_stream.step(x_mic, micro_states)
        r_p_k, _ = self.prompt_readout(h_mic, prompt_u, prompt_role, prompt_mask)
        cond_k = torch.cat([h_mic, r_p_k, scalars], dim=-1)
        bstop_logit = self.beat_stop_head(cond_k).squeeze(-1)
        c_pred = self.coarse_micro_head(torch.cat([cond_k, u_macro_cur, u_rem_sk, u_prev_global], dim=-1))
        return c_pred, bstop_logit, rho_abs, rho0, micro_states

    def forward_turn_loss(
        self,
        batch: Dict[str, torch.Tensor],
        projector: PrincipalSubspaceProjector,
        on_policy_prob: float = 0.30,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        prompt_u, prompt_role, prompt_mask = batch["prompt_u"], batch["prompt_role"], batch["prompt_mask"]
        sent_macro_u, sent_valid = batch["sent_macro_u"], batch["sent_valid"]
        beat_u, beat_z_wht, beat_valid = batch["beat_u"], batch["beat_z_wht"], batch["beat_valid"]
        beat_stop_gt, turn_stop_gt = batch["beat_stop_gt"], batch["turn_stop_gt"]

        bsz, max_s, max_k, _ = beat_u.shape
        dev = prompt_u.device
        macro_states, u_ctx = self._encode_prompt(prompt_u, prompt_mask)
        deflator = SoftTurnSpokenSubspaceDeflator(bsz, self.d_z, self.r_max, device=dev, persist_across_sentences=True)
        alpha_macro = self.current_alpha_macro()

        hist_uc_list: List[torch.Tensor] = []
        hist_m_list: List[torch.Tensor] = []
        loss_m_acc = loss_k_acc = loss_n_acc = loss_bs_acc = loss_ts_acc = torch.zeros((), device=dev)
        n_m = n_k = 0
        u_prev_global = u_ctx
        u_prev_c = torch.zeros(bsz, self.coarse_k, device=dev, dtype=torch.float32)

        for s in range(max_s):
            s_mask = sent_valid[:, s]
            if not s_mask.any():
                continue
            u_macro_work, tstop_logit, macro_states = self._step_macro(
                s, max_s, u_ctx, u_prev_global, macro_states, prompt_u, prompt_role, prompt_mask, deflator, alpha_macro
            )
            s_denom = s_mask.float().sum().clamp(min=1.0)
            loss_m_acc = loss_m_acc + ((1.0 - (u_macro_work * sent_macro_u[:, s]).sum(-1)) * s_mask.float()).sum() / s_denom
            ts_l = F.binary_cross_entropy_with_logits(tstop_logit, turn_stop_gt[:, s].float(), reduction="none")
            loss_ts_acc = loss_ts_acc + (ts_l * s_mask.float()).sum() / s_denom
            n_m += 1

            use_onpol_m = self.training and (torch.rand((), device=dev).item() < on_policy_prob)
            u_macro_cur = u_macro_work.detach() if use_onpol_m else sent_macro_u[:, s]
            micro_states = self.micro_stream.init_state(bsz, dev, torch.float32)
            rho0 = torch.ones(bsz, device=dev)

            for k in range(max_k):
                b_mask = beat_valid[:, s, k]
                if not b_mask.any():
                    continue
                c_pred, bstop_logit, _, rho0, micro_states = self._step_micro(
                    k, u_macro_cur, u_ctx, u_prev_global, rho0, micro_states,
                    prompt_u, prompt_role, prompt_mask, deflator,
                )
                b_denom = b_mask.float().sum().clamp(min=1.0)
                bs_l = F.binary_cross_entropy_with_logits(bstop_logit, beat_stop_gt[:, s, k].float(), reduction="none")
                loss_bs_acc = loss_bs_acc + (bs_l * b_mask.float()).sum() / b_denom

                c_gt = projector.project(beat_z_wht[:, s, k], self.coarse_k).to(dev)
                u_c_pred = F.normalize(c_pred, p=2, dim=-1, eps=1e-6)
                u_c_gt = F.normalize(c_gt, p=2, dim=-1, eps=1e-6)
                loss_cos = 1.0 - (u_c_pred * u_c_gt).sum(dim=-1)
                loss_nmse = (c_pred - c_gt).pow(2).sum(dim=-1) / c_gt.pow(2).sum(dim=-1).clamp(min=1e-4)
                loss_k_acc = loss_k_acc + ((loss_cos + 0.5 * loss_nmse) * b_mask.float()).sum() / b_denom

                if int(b_mask.sum().item()) >= 2:
                    u_h = torch.cat(hist_uc_list, dim=1)[b_mask] if hist_uc_list else None
                    m_h = torch.cat(hist_m_list, dim=1)[b_mask] if hist_m_list else None
                    u_p = u_prev_c[b_mask] if hist_uc_list else None
                    loss_n_acc = loss_n_acc + self.nce_loss(u_c_pred[b_mask], u_c_gt[b_mask], u_hist=u_h, hist_mask=m_h, u_prev=u_p)

                n_k += 1
                use_onpol = self.training and (torch.rand((), device=dev).item() < on_policy_prob)
                if use_onpol:
                    z_lift = projector.lift(c_pred.detach(), self.coarse_k, use_ridge_tail=False).to(dev)
                    u_spoken = F.normalize(z_lift, p=2, dim=-1, eps=1e-6)
                    u_c_spoken = u_c_pred.detach()
                else:
                    u_spoken, u_c_spoken = beat_u[:, s, k], u_c_gt
                if self.use_soft_gs:
                    deflator.push_spoken(u_spoken, active_mask=b_mask, min_norm=0.15)
                u_prev_global = torch.where(b_mask.unsqueeze(-1), u_spoken, u_prev_global)
                u_prev_c = torch.where(b_mask.unsqueeze(-1), u_c_spoken, u_prev_c)
                hist_uc_list.append(u_c_spoken.unsqueeze(1))
                hist_m_list.append(b_mask.unsqueeze(1))

        inv_m, inv_k = 1.0 / max(1, n_m), 1.0 / max(1, n_k)
        lm, lk, ln, lbs, lts = loss_m_acc * inv_m, loss_k_acc * inv_k, loss_n_acc * inv_k, loss_bs_acc * inv_k, loss_ts_acc * inv_m
        total = lk + 0.5 * lm + 0.15 * ln + 0.30 * lbs + 0.30 * lts
        return total, {
            "total": float(total.detach().item()),
            "micro": float(lk.detach().item()),
            "macro": float(lm.detach().item()),
            "nce": float(ln.detach().item()),
            "bstop": float(lbs.detach().item()),
            "tstop": float(lts.detach().item()),
            "alpha_macro": float(alpha_macro.detach().item()),
        }

    @torch.no_grad()
    def rollout_turn(
        self,
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        projector: PrincipalSubspaceProjector,
        whitener: PureZGodWhitenerV5,
        max_sentences: int = 3,
        max_beats_per_sent: int = 4,
        max_total_beats: int = 10,
        use_ridge_tail: bool = False,
        left_brain_decode_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        bsz, dev = prompt_u.shape[0], prompt_u.device
        macro_states, u_ctx = self._encode_prompt(prompt_u, prompt_mask)
        deflator = SoftTurnSpokenSubspaceDeflator(bsz, self.d_z, self.r_max, device=dev, persist_across_sentences=True)
        alpha_macro = self.current_alpha_macro()

        u_prev_global = u_ctx
        turn_alive = torch.ones(bsz, device=dev, dtype=torch.bool)
        total_beats_used = torch.zeros(bsz, device=dev, dtype=torch.long)
        per_sample_sents: List[List[Dict[str, Any]]] = [[] for _ in range(bsz)]
        per_sample_macros: List[List[torch.Tensor]] = [[] for _ in range(bsz)]

        for s in range(max_sentences):
            if not turn_alive.any():
                break
            u_macro, tstop_logit, macro_states = self._step_macro(
                s, max_sentences, u_ctx, u_prev_global, macro_states,
                prompt_u, prompt_role, prompt_mask, deflator, alpha_macro,
            )
            tstop_prob = torch.sigmoid(tstop_logit)
            for i in range(bsz):
                if turn_alive[i]:
                    per_sample_macros[i].append(u_macro[i].detach().cpu())
                    per_sample_sents[i].append(
                        {"c_beats": [], "u_beats": [], "z_wht_beats": [], "z_raw_beats": [], "texts": []}
                    )

            micro_states = self.micro_stream.init_state(bsz, dev, torch.float32)
            sent_alive = turn_alive.clone()
            rho0 = torch.ones(bsz, device=dev)
            for k in range(max_beats_per_sent):
                can_emit = sent_alive & (total_beats_used < max_total_beats)
                if not can_emit.any():
                    break
                c_pred, bstop_logit, rho_abs, rho0, micro_states = self._step_micro(
                    k, u_macro, u_ctx, u_prev_global, rho0, micro_states,
                    prompt_u, prompt_role, prompt_mask, deflator,
                )
                z_wht_lift = projector.lift(c_pred, self.coarse_k, use_ridge_tail=use_ridge_tail).to(dev)
                z_raw, z_wht = whitener.to_left_brain_pair(z_wht_lift)
                u_out = F.normalize(z_wht, p=2, dim=-1, eps=1e-6)

                u_feedback = u_out
                decoded_texts = [""] * bsz
                if left_brain_decode_fn is not None:
                    decoded_texts, u_reenc = left_brain_decode_fn(z_raw, z_wht, can_emit)
                    u_feedback = torch.where(can_emit.unsqueeze(-1), u_reenc.to(device=dev, dtype=u_out.dtype), u_out)

                for i in range(bsz):
                    if can_emit[i]:
                        sd = per_sample_sents[i][-1]
                        sd["c_beats"].append(c_pred[i].detach().cpu())
                        sd["u_beats"].append(u_out[i].detach().cpu())
                        sd["z_wht_beats"].append(z_wht[i].detach().cpu())
                        sd["z_raw_beats"].append(z_raw[i].detach().cpu())
                        sd["texts"].append(decoded_texts[i])
                        total_beats_used[i] += 1

                if self.use_soft_gs:
                    deflator.push_spoken(u_feedback, active_mask=can_emit, min_norm=0.15)
                u_prev_global = torch.where(can_emit.unsqueeze(-1), u_feedback, u_prev_global)
                sent_alive = sent_alive & (~((torch.sigmoid(bstop_logit) > 0.5) | (self.use_soft_gs & (rho_abs < 0.22))))

            turn_alive = turn_alive & (tstop_prob <= 0.5) & (total_beats_used < max_total_beats)

        return {
            "sentences": per_sample_sents,
            "macros": per_sample_macros,
            "total_beats_used": total_beats_used.detach().cpu().tolist(),
            "alpha_macro": float(alpha_macro.detach().item()),
        }
