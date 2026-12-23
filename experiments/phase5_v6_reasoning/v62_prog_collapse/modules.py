"""Core modular components for Phase 5 v6.2 Turn-Wide Gram-Schmidt Progression
and Coupled Subspace RVQ Mode Collapse (#114).

Contains:
1. TurnSpokenSubspaceDeflator: FP32 two-pass Modified Gram-Schmidt basis tracker.
2. SubspaceRVQTokenizer: Principal-subspace SVD + ridge tail + grouped multi-stage RVQ.
3. CoupledSubspaceCollapseHead: Zero-Transformer GRUCell autoregressive subspace RVQ head.
4. GeodesicFreeFlowHeadV62: Anchor-free continuous flow head (no 0.65*mu_tan, no loss_nbr).
5. CompactProgressionPlannerV62: Unified planner supporting static baseline, intra-sent GS,
   turn-wide GS, cont_flow, wiring_a_bridge, and wiring_b_direct_rvq.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase5_v5_pure_zgod_right_brain_cuda import (
    AntiStagnationInfoNCELossV5,
    KnowledgeSelectorV5,
    MPSafeLayerNorm,
    ModeQuerySubspaceGeodesicHeadV5,
    PureZGodWhitenerV5,
    _fp32_guard,
)
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    LatentPromptPointerHeadV6,
    PromptCrossReadoutV6,
)

VALID_MODES = ("v6_static_baseline", "v62_intra_sent_gs", "v62_turn_wide_gs")
VALID_HEAD_TYPES = ("cont_flow", "wiring_a_bridge", "wiring_b_direct_rvq")


class TurnSpokenSubspaceDeflator:
    """Batched FP32 two-pass Modified Gram-Schmidt orthonormal basis tracker.

    Maintains Q: (B, R_max, D) and q_valid: (B, R_max).
    In Arm 1 (v62_intra_sent_gs), reset() is called at sentence boundaries.
    In Arm 2 (v62_turn_wide_gs), persist_across_sentences=True keeps Q across sentences.
    """

    def __init__(
        self,
        batch_size: int,
        d_z: int = 1024,
        r_max: int = 16,
        device: Optional[torch.device] = None,
        persist_across_sentences: bool = True,
    ) -> None:
        self.batch_size = int(batch_size)
        self.d_z = int(d_z)
        self.r_max = int(r_max)
        self.device = device if device is not None else torch.device("cpu")
        self.persist_across_sentences = bool(persist_across_sentences)
        self.Q = torch.zeros(self.batch_size, self.r_max, self.d_z, device=self.device, dtype=torch.float32)
        self.q_valid = torch.zeros(self.batch_size, self.r_max, device=self.device, dtype=torch.bool)

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        # [BugFix #114] Avoid in-place mutation of self.Q / self.q_valid buffers
        # because earlier deflate() calls may have saved Q slices in the autograd graph
        # when differentiating through u_macro_pred -> deflate(u_macro_pred).
        # Method: re-allocate/clone tensors instead of zero_() or indexed in-place writes.
        # Caveat: keep Q detached from gradients so spoken basis acts as an orthonormal frame.
        if mask is None:
            self.Q = torch.zeros_like(self.Q)
            self.q_valid = torch.zeros_like(self.q_valid)
        else:
            m = mask.to(device=self.device, dtype=torch.bool)
            if m.any():
                new_q = self.Q.clone()
                new_v = self.q_valid.clone()
                new_q[m] = 0.0
                new_v[m] = False
                self.Q = new_q
                self.q_valid = new_v

    def _two_pass_mgs_residual(self, v: torch.Tensor) -> torch.Tensor:
        with _fp32_guard(self.device):
            r = v.to(device=self.device, dtype=torch.float32)
            # Two-pass Modified Gram-Schmidt for numerical orthogonality (<1e-5)
            q_snap = self.Q.detach()
            v_snap = self.q_valid.detach()
            for _ in range(2):
                for slot in range(self.r_max):
                    valid = v_snap[:, slot]
                    if not valid.any():
                        continue
                    q_s = q_snap[:, slot, :]
                    coeff = (r * q_s).sum(dim=-1, keepdim=True) * valid.float().unsqueeze(-1)
                    r = r - coeff * q_s
            return r

    def deflate(self, u_target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project out spoken subspace Q from unit vector u_target.

        Returns:
            u_rem_unit: (B, D) unit-normalized orthogonal complement (safe fallback if exhausted).
            rho_abs: (B,) remaining orthogonal norm in [0, 1].
        """
        with _fp32_guard(self.device):
            u = F.normalize(u_target.to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            rem = self._two_pass_mgs_residual(u)
            rho_abs = rem.norm(p=2, dim=-1).clamp(min=0.0, max=1.0)
            safe_unit = F.normalize(rem, p=2, dim=-1, eps=1e-6)
            zero_mask = (rho_abs < 1e-5).unsqueeze(-1)
            u_rem_unit = torch.where(zero_mask, torch.zeros_like(safe_unit), safe_unit)
            return u_rem_unit, rho_abs

    def push_spoken(
        self,
        u_spoken: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        min_norm: float = 0.15,
    ) -> torch.Tensor:
        """Orthogonalize u_spoken (2 passes) and insert into first free slot if norm > min_norm."""
        with _fp32_guard(self.device):
            u = F.normalize(u_spoken.detach().to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            rem = self._two_pass_mgs_residual(u)
            norm = rem.norm(p=2, dim=-1)
            q_new = F.normalize(rem, p=2, dim=-1, eps=1e-6)

            if active_mask is None:
                act = torch.ones(self.batch_size, device=self.device, dtype=torch.bool)
            else:
                act = active_mask.to(device=self.device, dtype=torch.bool)

            free_exists = (~self.q_valid).any(dim=-1)
            can_insert = act & (norm > float(min_norm)) & free_exists
            if can_insert.any():
                first_free = (~self.q_valid).float().argmax(dim=-1)
                idx = torch.nonzero(can_insert, as_tuple=False).squeeze(-1)
                slots = first_free[idx]
                new_q = self.Q.clone()
                new_v = self.q_valid.clone()
                new_q[idx, slots, :] = q_new[idx]
                new_v[idx, slots] = True
                self.Q = new_q
                self.q_valid = new_v
            return can_insert


class SubspaceRVQTokenizer(nn.Module):
    """Principal-subspace SVD + ridge tail + grouped multi-stage Residual VQ tokenizer."""

    def __init__(
        self,
        d_z: int = 1024,
        d_sub: int = 256,
        n_groups: int = 16,
        n_stages: int = 2,
        vocab_size: int = 1024,
        use_ridge_tail: bool = True,
        ridge_lambda: float = 1e-2,
    ) -> None:
        super().__init__()
        assert d_sub % n_groups == 0, f"d_sub={d_sub} must be divisible by n_groups={n_groups}"
        self.d_z = int(d_z)
        self.d_sub = int(d_sub)
        self.n_groups = int(n_groups)
        self.group_dim = int(d_sub // n_groups)
        self.n_stages = int(n_stages)
        self.vocab_size = int(vocab_size)
        self.use_ridge_tail = bool(use_ridge_tail and d_sub < d_z)
        self.ridge_lambda = float(ridge_lambda)

        self.register_buffer("mu_sub", torch.zeros(self.d_z, dtype=torch.float32))
        self.register_buffer("V_sub", torch.eye(self.d_z, self.d_sub, dtype=torch.float32))
        tail_dim = max(1, self.d_z - self.d_sub)
        self.register_buffer("V_tail", torch.zeros(self.d_z, tail_dim, dtype=torch.float32))
        self.register_buffer("W_tail", torch.zeros(self.d_sub, tail_dim, dtype=torch.float32))
        self.register_buffer(
            "codebooks",
            torch.zeros(self.n_groups, self.n_stages, self.vocab_size, self.group_dim, dtype=torch.float32),
        )
        self.register_buffer("evr_sub", torch.tensor(0.0, dtype=torch.float32))
        self.fitted = False

    @staticmethod
    def _kmeans_pp_fit(
        x: torch.Tensor,
        k: int,
        n_iters: int = 20,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized K-means++ with dead-code revival on CPU float32."""
        n, d = x.shape
        dev = x.device
        if n <= k:
            centers = torch.zeros(k, d, device=dev, dtype=torch.float32)
            centers[:n] = x
            if n < k:
                pad_idx = torch.randint(0, n, (k - n,), generator=generator, device=dev)
                centers[n:] = x[pad_idx] + 1e-4 * torch.randn(k - n, d, generator=generator, device=dev)
        else:
            # Fast K-means++ init (subsampled if huge)
            sub_n = min(n, max(k * 6, 4096))
            perm = torch.randperm(n, generator=generator, device=dev)[:sub_n]
            xs = x[perm]
            centers = torch.empty(k, d, device=dev, dtype=torch.float32)
            first = int(torch.randint(0, sub_n, (1,), generator=generator, device=dev).item())
            centers[0] = xs[first]
            min_d2 = ((xs - centers[0:1]) ** 2).sum(dim=-1)
            for c_idx in range(1, k):
                probs = min_d2.clamp(min=1e-12)
                probs = probs / probs.sum()
                pick = int(torch.multinomial(probs, 1, generator=generator).item())
                centers[c_idx] = xs[pick]
                d2 = ((xs - centers[c_idx : c_idx + 1]) ** 2).sum(dim=-1)
                min_d2 = torch.minimum(min_d2, d2)

        x_norm2 = (x * x).sum(dim=-1, keepdim=True)
        assign = torch.zeros(n, device=dev, dtype=torch.long)
        for _ in range(n_iters):
            c_norm2 = (centers * centers).sum(dim=-1).unsqueeze(0)
            dists = (x_norm2 + c_norm2 - 2.0 * (x @ centers.t())).clamp(min=0.0)
            assign = dists.argmin(dim=-1)
            counts = torch.bincount(assign, minlength=k).float()
            new_centers = torch.zeros_like(centers)
            new_centers.index_add_(0, assign, x)
            alive = counts > 0
            new_centers[alive] = new_centers[alive] / counts[alive].unsqueeze(-1)
            dead = ~alive
            if dead.any():
                # Revive dead codes from highest-error points
                min_err = dists.gather(1, assign.unsqueeze(1)).squeeze(1)
                n_dead = int(dead.sum().item())
                top_idx = torch.topk(min_err, k=min(n_dead, n), largest=True).indices
                if top_idx.numel() < n_dead:
                    extra = torch.randint(0, n, (n_dead - top_idx.numel(),), generator=generator, device=dev)
                    top_idx = torch.cat([top_idx, extra], dim=0)
                new_centers[dead] = x[top_idx[:n_dead]] + 1e-4 * torch.randn(
                    n_dead, d, generator=generator, device=dev
                )
            centers = new_centers
        return centers, assign

    @torch.no_grad()
    def fit(
        self,
        z_wht_train: torch.Tensor,
        n_iters: int = 20,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Fit SVD subspace, grouped RVQ codebooks, and optional ridge tail on CPU float64/32."""
        target_dev = self.mu_sub.device
        z_cpu64 = z_wht_train.detach().to(device="cpu", dtype=torch.float64)
        n, d = z_cpu64.shape
        assert d == self.d_z
        mu64 = z_cpu64.mean(dim=0)
        zc64 = z_cpu64 - mu64.unsqueeze(0)

        if self.d_sub < self.d_z:
            # MPS-safe CPU float64 covariance/SVD
            _, svals, vh = torch.linalg.svd(zc64, full_matrices=False)
            v_all = vh.t()  # (D, min(N, D))
            if v_all.shape[1] < self.d_z:
                # Pad orthonormal basis if N < D (e.g., tiny smoke/unit test)
                q_pad, _ = torch.linalg.qr(torch.cat([v_all, torch.eye(self.d_z, dtype=torch.float64)], dim=1))
                v_all = q_pad[:, : self.d_z]
            v_sub64 = v_all[:, : self.d_sub]
            v_tail64 = v_all[:, self.d_sub : self.d_z]
            total_var = (svals ** 2).sum().clamp(min=1e-12)
            sub_var = (svals[: min(self.d_sub, svals.numel())] ** 2).sum()
            evr = float((sub_var / total_var).item())
        else:
            v_sub64 = torch.eye(self.d_z, dtype=torch.float64)
            v_tail64 = torch.zeros(self.d_z, 1, dtype=torch.float64)
            evr = 1.0

        c_sub32 = (zc64 @ v_sub64).float()  # (N, d_sub)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        cb = torch.zeros(self.n_groups, self.n_stages, self.vocab_size, self.group_dim, dtype=torch.float32)
        c_sub_hat = torch.zeros_like(c_sub32)
        for g in range(self.n_groups):
            s0 = g * self.group_dim
            s1 = s0 + self.group_dim
            residual = c_sub32[:, s0:s1].clone()
            recon = torch.zeros_like(residual)
            for st in range(self.n_stages):
                centers, assign = self._kmeans_pp_fit(residual, self.vocab_size, n_iters=n_iters, generator=gen)
                cb[g, st] = centers
                q_vec = centers[assign]
                recon = recon + q_vec
                residual = residual - q_vec
            c_sub_hat[:, s0:s1] = recon

        w_tail64 = torch.zeros(self.d_sub, max(1, self.d_z - self.d_sub), dtype=torch.float64)
        if self.use_ridge_tail:
            c_tail64 = zc64 @ v_tail64
            x64 = c_sub_hat.double()
            xtx = x64.t() @ x64 + self.ridge_lambda * torch.eye(self.d_sub, dtype=torch.float64)
            xty = x64.t() @ c_tail64
            w_tail64 = torch.linalg.solve(xtx, xty)

        self.mu_sub.copy_(mu64.float().to(target_dev))
        self.V_sub.copy_(v_sub64.float().to(target_dev))
        self.V_tail.copy_(v_tail64.float().to(target_dev))
        self.W_tail.copy_(w_tail64.float().to(target_dev))
        self.codebooks.copy_(cb.to(target_dev))
        self.evr_sub.fill_(evr)
        self.fitted = True
        return {"evr_sub": evr, "n_train": float(n)}

    @torch.no_grad()
    def encode_codes(self, z_wht: torch.Tensor) -> torch.Tensor:
        """Encode whitened latent vectors (..., D) -> discrete RVQ codes (..., G, S)."""
        orig_shape = z_wht.shape[:-1]
        z_flat = z_wht.reshape(-1, self.d_z).to(device=self.mu_sub.device, dtype=torch.float32)
        with _fp32_guard(z_flat.device):
            c_sub = (z_flat - self.mu_sub.unsqueeze(0)) @ self.V_sub  # (N, d_sub)
            codes = torch.empty(z_flat.shape[0], self.n_groups, self.n_stages, device=z_flat.device, dtype=torch.long)
            for g in range(self.n_groups):
                s0 = g * self.group_dim
                residual = c_sub[:, s0 : s0 + self.group_dim]
                for st in range(self.n_stages):
                    cb_gs = self.codebooks[g, st]  # (V, group_dim)
                    r2 = (residual * residual).sum(dim=-1, keepdim=True)
                    c2 = (cb_gs * cb_gs).sum(dim=-1).unsqueeze(0)
                    idx = (r2 + c2 - 2.0 * (residual @ cb_gs.t())).argmin(dim=-1)
                    codes[:, g, st] = idx
                    residual = residual - cb_gs[idx]
        return codes.reshape(*orig_shape, self.n_groups, self.n_stages)

    def decode_subspace_vec(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode discrete codes (..., G, S) -> quantized subspace coords (..., d_sub)."""
        orig_shape = codes.shape[:-2]
        cb_dev = self.codebooks.device
        c_flat = codes.reshape(-1, self.n_groups, self.n_stages).to(device=cb_dev, dtype=torch.long)
        parts = []
        for g in range(self.n_groups):
            vec_g = torch.zeros(c_flat.shape[0], self.group_dim, device=cb_dev, dtype=torch.float32)
            for st in range(self.n_stages):
                vec_g = vec_g + self.codebooks[g, st][c_flat[:, g, st]]
            parts.append(vec_g)
        return torch.cat(parts, dim=-1).reshape(*orig_shape, self.d_sub)

    def decode_codes(
        self,
        codes: torch.Tensor,
        whitener: PureZGodWhitenerV5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode codes (..., G, S) -> (z_raw_sphere, z_wht_exact, u_unit)."""
        cb_dev = self.mu_sub.device
        with _fp32_guard(cb_dev):
            c_sub_hat = self.decode_subspace_vec(codes)
            z_wht_rec = self.mu_sub + c_sub_hat @ self.V_sub.t()
            if self.use_ridge_tail:
                z_wht_rec = z_wht_rec + (c_sub_hat @ self.W_tail) @ self.V_tail.t()
            z_raw, z_wht_exact = whitener.to_left_brain_pair(z_wht_rec)
            u_unit = F.normalize(z_wht_exact, p=2, dim=-1, eps=1e-6)
            return z_raw, z_wht_exact, u_unit

    def project_coarse(self, z_wht: torch.Tensor, rank: int = 64) -> torch.Tensor:
        """Project z_wht onto top-rank principal components (for Wiring A coarse bridge)."""
        r = min(int(rank), self.d_sub)
        z_dev = z_wht.to(device=self.mu_sub.device, dtype=torch.float32)
        return (z_dev - self.mu_sub) @ self.V_sub[:, :r]


class CoupledSubspaceCollapseHead(nn.Module):
    """Zero-Transformer G-step GRUCell autoregressive subspace RVQ collapse head."""

    def __init__(
        self,
        cond_dim: int,
        n_groups: int = 16,
        n_stages: int = 2,
        vocab_size: int = 1024,
        d_hid: int = 256,
        code_emb_dim: int = 64,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.n_groups = int(n_groups)
        self.n_stages = int(n_stages)
        self.vocab_size = int(vocab_size)
        self.d_hid = int(d_hid)
        self.code_emb_dim = int(code_emb_dim)

        self.cond_norm = MPSafeLayerNorm(self.cond_dim)
        self.h0_proj = nn.Linear(self.cond_dim, self.d_hid)
        self.cond_step_proj = nn.Linear(self.cond_dim, self.d_hid)
        self.group_emb = nn.Embedding(self.n_groups, self.code_emb_dim)
        self.stage_code_embs = nn.ModuleList(
            [nn.Embedding(self.vocab_size, self.code_emb_dim) for _ in range(self.n_stages)]
        )
        self.gru_cell = nn.GRUCell(self.code_emb_dim * 2 + self.d_hid, self.d_hid)
        self.stage_heads = nn.ModuleList(
            [
                nn.Sequential(
                    MPSafeLayerNorm(self.d_hid + st * self.code_emb_dim),
                    nn.Linear(self.d_hid + st * self.code_emb_dim, self.d_hid),
                    nn.SiLU(),
                    nn.Linear(self.d_hid, self.vocab_size),
                )
                for st in range(self.n_stages)
            ]
        )

    def _corrupt_codes(self, codes: torch.Tensor, prob: float) -> torch.Tensor:
        if prob <= 0.0 or not self.training:
            return codes
        mask = torch.rand_like(codes.float()) < float(prob)
        rand_codes = torch.randint(0, self.vocab_size, codes.shape, device=codes.device, dtype=codes.dtype)
        return torch.where(mask, rand_codes, codes)

    def forward_logits(
        self,
        cond_vec: torch.Tensor,
        teacher_codes: torch.Tensor,
        code_corrupt_prob: float = 0.15,
    ) -> torch.Tensor:
        """Teacher-forced causal forward returning logits (B, G, S, V)."""
        bsz = cond_vec.shape[0]
        dev = cond_vec.device
        c_norm = self.cond_norm(cond_vec.float())
        h = torch.tanh(self.h0_proj(c_norm))
        c_step = self.cond_step_proj(c_norm)
        in_codes = self._corrupt_codes(teacher_codes.to(device=dev, dtype=torch.long), code_corrupt_prob)
        prev_group_vec = torch.zeros(bsz, self.code_emb_dim, device=dev, dtype=torch.float32)

        all_logits = []
        for g in range(self.n_groups):
            g_id = torch.full((bsz,), g, device=dev, dtype=torch.long)
            g_e = self.group_emb(g_id)
            h = self.gru_cell(torch.cat([prev_group_vec, g_e, c_step], dim=-1), h)
            stage_logits = []
            prev_stage_embs: List[torch.Tensor] = []
            group_sum = torch.zeros(bsz, self.code_emb_dim, device=dev, dtype=torch.float32)
            for st in range(self.n_stages):
                feat = torch.cat([h] + prev_stage_embs, dim=-1) if prev_stage_embs else h
                logits = self.stage_heads[st](feat)
                stage_logits.append(logits)
                e_st = self.stage_code_embs[st](in_codes[:, g, st])
                prev_stage_embs.append(e_st)
                group_sum = group_sum + e_st
            prev_group_vec = group_sum
            all_logits.append(torch.stack(stage_logits, dim=1))
        return torch.stack(all_logits, dim=1)  # (B, G, S, V)

    def compute_loss(
        self,
        cond_vec: torch.Tensor,
        target_codes: torch.Tensor,
        code_corrupt_prob: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        target_codes = target_codes.to(device=cond_vec.device, dtype=torch.long)
        logits = self.forward_logits(cond_vec, target_codes, code_corrupt_prob=code_corrupt_prob)
        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), target_codes.reshape(-1))
        acc0 = (logits[:, :, 0, :].argmax(dim=-1) == target_codes[:, :, 0]).float().mean().item()
        return loss, {"loss_ce": float(loss.detach().item()), "stage0_acc": float(acc0)}

    @staticmethod
    def _sample_top_p(logits: torch.Tensor, temperature: float, top_p: float, deterministic: bool) -> torch.Tensor:
        if deterministic or temperature <= 1e-4:
            return logits.argmax(dim=-1)
        probs = F.softmax(logits.float() / float(temperature), dim=-1).clamp(min=0.0)
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            remove = (cum_p - sorted_p) > float(top_p)
            remove[..., 0] = False
            sorted_p = sorted_p.masked_fill(remove, 0.0).clamp(min=0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            choice = torch.multinomial(sorted_p, 1).squeeze(-1)
            return sorted_idx.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return torch.multinomial(probs, 1).squeeze(-1)

    @torch.no_grad()
    def sample(
        self,
        cond_vec: torch.Tensor,
        tokenizer: SubspaceRVQTokenizer,
        whitener: PureZGodWhitenerV5,
        temperature: float = 0.75,
        top_p: float = 0.85,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressively sample coupled codes (B, G, S) and decode via tokenizer."""
        bsz = cond_vec.shape[0]
        dev = cond_vec.device
        c_norm = self.cond_norm(cond_vec.float())
        h = torch.tanh(self.h0_proj(c_norm))
        c_step = self.cond_step_proj(c_norm)
        prev_group_vec = torch.zeros(bsz, self.code_emb_dim, device=dev, dtype=torch.float32)
        codes = torch.empty(bsz, self.n_groups, self.n_stages, device=dev, dtype=torch.long)

        for g in range(self.n_groups):
            g_id = torch.full((bsz,), g, device=dev, dtype=torch.long)
            h = self.gru_cell(torch.cat([prev_group_vec, self.group_emb(g_id), c_step], dim=-1), h)
            prev_stage_embs: List[torch.Tensor] = []
            group_sum = torch.zeros(bsz, self.code_emb_dim, device=dev, dtype=torch.float32)
            for st in range(self.n_stages):
                feat = torch.cat([h] + prev_stage_embs, dim=-1) if prev_stage_embs else h
                logits = self.stage_heads[st](feat)
                # Commit to one crisp mode at g=0; tighter temperature for fine stages
                temp_eff = temperature if g == 0 else max(0.35, temperature * 0.75)
                pick = self._sample_top_p(logits, temp_eff, top_p, deterministic)
                codes[:, g, st] = pick
                e_st = self.stage_code_embs[st](pick)
                prev_stage_embs.append(e_st)
                group_sum = group_sum + e_st
            prev_group_vec = group_sum

        z_raw, z_wht, u_unit = tokenizer.decode_codes(codes, whitener)
        return codes.to(dev), z_raw.to(dev), z_wht.to(dev), u_unit.to(dev)


class GeodesicFreeFlowHeadV62(nn.Module):
    """#036-safe anchor-free direct spherical predictor (no 0.65*mu_tan, no loss_nbr,
    no isotropic 1024-D linear noise bridge). Receives BOTH u_macro (shared topic axis)
    and u_rem (Gram-Schmidt uncovered orthogonal remainder) plus u_prev.
    """

    # [BugFix #114] Previously GeodesicFreeFlowHeadV62 trained a linear isotropic bridge
    # `vel_net` (noise -> u_t) violating Graveyard #036, then added 0.25 * vel_net onto u_hat
    # at inference, corrupting u_hat off-manifold and dropping micro_wht_cos from 0.22 -> 0.09.
    # Method: direct spherical unit predictor conditioned on (cond, u_macro, u_rem, u_prev),
    # trained with cosine + spherical geodesic arc-length loss (1 - cos + 0.5 * acos), and
    # sampled deterministically directly on S^{D-1}(sqrt(D)) via whitener.to_left_brain_pair.
    # Caveat: keep inputs dual (u_macro + u_rem) so orthogonal deflation does not erase topic.

    def __init__(self, d_z: int = 1024, cond_dim: int = 512, hidden_dim: int = 384) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.cond_norm = MPSafeLayerNorm(cond_dim)
        self.net = nn.Sequential(
            nn.Linear(cond_dim + 3 * d_z, hidden_dim),
            nn.SiLU(),
            MPSafeLayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_z),
        )

    def predict_unit(
        self,
        cond: torch.Tensor,
        u_macro: torch.Tensor,
        u_rem: torch.Tensor,
        u_prev: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cond_norm(cond.float())
        raw = self.net(torch.cat([c, u_macro.float(), u_rem.float(), u_prev.float()], dim=-1))
        return F.normalize(raw, p=2, dim=-1, eps=1e-6)

    def compute_loss(
        self,
        u_true: torch.Tensor,
        cond: torch.Tensor,
        u_macro: torch.Tensor,
        u_rem: torch.Tensor,
        u_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u_t = F.normalize(u_true.float(), p=2, dim=-1, eps=1e-6)
        u_hat = self.predict_unit(cond, u_macro, u_rem, u_prev)
        cos_sim = (u_hat * u_t).sum(dim=-1).clamp(-0.9999, 0.9999)
        loss_geo = (1.0 - cos_sim).mean() + 0.5 * torch.acos(cos_sim).mean()
        return loss_geo, u_hat

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        u_macro: torch.Tensor,
        u_rem: torch.Tensor,
        u_prev: torch.Tensor,
        steps: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del steps  # Direct #036-safe spherical prediction (zero isotropic noise drift)
        u = self.predict_unit(cond, u_macro, u_rem, u_prev)
        z_raw, z_wht = whitener.to_left_brain_pair(u * whitener.phys_radius)
        return z_raw, z_wht, F.normalize(z_wht, p=2, dim=-1, eps=1e-6)


class CompactProgressionPlannerV62(nn.Module):
    """Lightweight Phase 5 v6.2 planner comparing static baseline vs intra-sent GS vs turn-wide GS
    and cont_flow vs wiring_a_bridge vs wiring_b_direct_rvq.
    """

    def __init__(
        self,
        d_z: int = 1024,
        d_model: int = 256,
        num_layers: int = 2,
        mode: str = "v62_turn_wide_gs",
        head_type: str = "cont_flow",
        rvq_groups: int = 16,
        rvq_stages: int = 2,
        rvq_vocab: int = 1024,
        coarse_rank: int = 64,
        principal_rank: int = 128,
        r_max: int = 16,
    ) -> None:
        super().__init__()
        assert mode in VALID_MODES, f"Unknown mode: {mode}"
        assert head_type in VALID_HEAD_TYPES, f"Unknown head_type: {head_type}"
        self.d_z = int(d_z)
        self.d_model = int(d_model)
        self.mode = mode
        self.head_type = head_type
        self.coarse_rank = int(coarse_rank)
        self.r_max = int(r_max)

        self.ctx_in_proj = nn.Linear(d_z, d_model)
        self.macro_in_proj = nn.Linear(d_z * 2 + 2, d_model)
        # Dual topic (u_macro) + uncovered remainder (u_rem) + u_prev + 3 progression scalars
        self.micro_in_proj = nn.Linear(d_z * 3 + 3, d_model)

        self.macro_stream = GatedDeltaNetStreamV6(hidden_dim=d_model, num_layers=num_layers)
        self.micro_stream = GatedDeltaNetStreamV6(hidden_dim=d_model, num_layers=num_layers)
        self.prompt_readout = PromptCrossReadoutV6(d_model=d_model, d_z=d_z, num_heads=4)
        self.prompt_pointer = LatentPromptPointerHeadV6(
            d_model=d_model, d_z=d_z, d_ptr=128, num_heads=4, pure_scalar_gate=True
        )
        self.knowledge_selector = KnowledgeSelectorV5(d_z=d_z, d_sel=128)

        self.macro_head = nn.Sequential(
            MPSafeLayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_z),
        )
        self.beat_stop_head = nn.Sequential(
            MPSafeLayerNorm(d_model * 2 + 3),
            nn.Linear(d_model * 2 + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.turn_stop_head = nn.Sequential(
            MPSafeLayerNorm(d_model * 2 + 3),
            nn.Linear(d_model * 2 + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.nce_loss = AntiStagnationInfoNCELossV5(
            temperature=0.07, hard_neg_boost=0.15, progression_margin=0.08, progression_weight=1.0
        )

        # Micro output heads by configuration
        self.cond_dim = d_model * 2 + 3
        self.static_flow_head: Optional[ModeQuerySubspaceGeodesicHeadV5] = None
        self.free_flow_head: Optional[GeodesicFreeFlowHeadV62] = None
        self.coarse_proj_head: Optional[nn.Sequential] = None
        self.direct_rvq_head: Optional[CoupledSubspaceCollapseHead] = None

        if self.head_type == "cont_flow":
            if self.mode == "v6_static_baseline":
                self.static_flow_head = ModeQuerySubspaceGeodesicHeadV5(
                    d_z=d_z,
                    cond_dim=self.cond_dim,
                    hidden_dim=256,
                    principal_rank=principal_rank,
                    num_modes=4,
                    num_layers=2,
                    train_ode_steps=2,
                )
            else:
                self.free_flow_head = GeodesicFreeFlowHeadV62(d_z=d_z, cond_dim=self.cond_dim, hidden_dim=384)
        elif self.head_type == "wiring_a_bridge":
            self.coarse_proj_head = nn.Sequential(
                MPSafeLayerNorm(self.cond_dim + d_z * 2),
                nn.Linear(self.cond_dim + d_z * 2, 256),
                nn.SiLU(),
                nn.Linear(256, self.coarse_rank),
            )
        elif self.head_type == "wiring_b_direct_rvq":
            self.direct_rvq_head = CoupledSubspaceCollapseHead(
                cond_dim=self.cond_dim + d_z * 3,
                n_groups=rvq_groups,
                n_stages=rvq_stages,
                vocab_size=rvq_vocab,
                d_hid=256,
            )

    def _encode_prompt(
        self, prompt_u: torch.Tensor, prompt_mask: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        x_p = self.ctx_in_proj(prompt_u.float())
        _, states = self.macro_stream(x_p, mask=prompt_mask, return_state=True)
        # Masked mean context vector
        w = prompt_mask.float().unsqueeze(-1)
        u_ctx = F.normalize((prompt_u.float() * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0), p=2, dim=-1, eps=1e-6)
        return states, u_ctx

    def _build_wiring_a_cond(
        self, u_coarse: torch.Tensor, u_rem: torch.Tensor, u_prev: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat([u_coarse.float(), u_rem.float(), u_prev.float()], dim=-1)

    def forward_turn_loss(
        self,
        batch: Dict[str, torch.Tensor],
        whitener: PureZGodWhitenerV5,
        tokenizer: Optional[SubspaceRVQTokenizer] = None,
        standalone_collapse_head: Optional[CoupledSubspaceCollapseHead] = None,
        on_policy_prob: float = 0.30,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Multi-sentence turn forward loss with TurnSpokenSubspaceDeflator & 30% on-policy updates."""
        prompt_u = batch["prompt_u"]  # (B, Tp, D)
        prompt_role = batch["prompt_role"]  # (B, Tp)
        prompt_mask = batch["prompt_mask"]  # (B, Tp)
        sent_macro_u = batch["sent_macro_u"]  # (B, S, D)
        sent_valid = batch["sent_valid"]  # (B, S)
        beat_u = batch["beat_u"]  # (B, S, K, D)
        beat_z_wht = batch["beat_z_wht"]  # (B, S, K, D)
        beat_valid = batch["beat_valid"]  # (B, S, K)
        beat_stop_gt = batch["beat_stop_gt"]  # (B, S, K)
        turn_stop_gt = batch["turn_stop_gt"]  # (B, S)

        bsz, max_s, max_k, _ = beat_u.shape
        dev = prompt_u.device
        use_gs = self.mode in ("v62_intra_sent_gs", "v62_turn_wide_gs")
        persist_gs = self.mode == "v62_turn_wide_gs"

        macro_states, u_ctx = self._encode_prompt(prompt_u, prompt_mask)
        deflator = TurnSpokenSubspaceDeflator(
            batch_size=bsz, d_z=self.d_z, r_max=self.r_max, device=dev, persist_across_sentences=persist_gs
        )

        # History buffer for post-output AntiStagnationInfoNCELossV5 (prompt + all preceding turn beats)
        hist_u_list: List[torch.Tensor] = [prompt_u]
        hist_m_list: List[torch.Tensor] = [prompt_mask]

        total_macro_loss = torch.zeros((), device=dev)
        total_micro_loss = torch.zeros((), device=dev)
        total_nce_loss = torch.zeros((), device=dev)
        total_bstop_loss = torch.zeros((), device=dev)
        total_tstop_loss = torch.zeros((), device=dev)
        n_macro_steps = 0
        n_micro_steps = 0

        u_prev_global = u_ctx
        for s in range(max_s):
            s_mask = sent_valid[:, s]
            if not s_mask.any():
                continue
            if use_gs and not persist_gs:
                deflator.reset()

            # Deflate context at macro step s in turn_wide_gs
            if persist_gs:
                u_ctx_rem, rho_turn = deflator.deflate(u_ctx)
            else:
                u_ctx_rem = u_ctx
                rho_turn = torch.ones(bsz, device=dev)

            m_in = self.macro_in_proj(
                torch.cat(
                    [
                        u_ctx_rem,
                        u_prev_global,
                        rho_turn.unsqueeze(-1),
                        torch.full((bsz, 1), float(s) / max(1, max_s), device=dev),
                    ],
                    dim=-1,
                )
            )
            h_macro, macro_states = self.macro_stream.step(m_in, macro_states)
            r_p_m, _ = self.prompt_readout(h_macro, prompt_u, prompt_role, prompt_mask)
            u_macro_pred = F.normalize(self.macro_head(torch.cat([h_macro, r_p_m], dim=-1)), p=2, dim=-1, eps=1e-6)
            ptr_m = self.prompt_pointer(
                h_macro, r_p_m, u_macro_pred, prompt_u, prompt_role, prompt_mask, level_id=0
            )
            pi_m = ptr_m["pi"].unsqueeze(-1)
            u_macro_pred = F.normalize(
                (1.0 - pi_m) * u_macro_pred + pi_m * ptr_m["u_copy_unit"], p=2, dim=-1, eps=1e-6
            )

            # In turn_wide_gs, deflate u_macro_s against Q_turn for s >= 1
            if persist_gs and s >= 1:
                u_macro_work, _ = deflator.deflate(u_macro_pred)
                u_macro_gt_eff, _ = deflator.deflate(sent_macro_u[:, s])
            else:
                u_macro_work = u_macro_pred
                u_macro_gt_eff = sent_macro_u[:, s]

            m_cos = 1.0 - (u_macro_work * u_macro_gt_eff).sum(dim=-1)
            total_macro_loss = total_macro_loss + (m_cos * s_mask.float()).sum() / s_mask.float().sum().clamp(min=1.0)
            n_macro_steps += 1

            # Turn stop supervision
            tstop_feat = torch.cat(
                [h_macro, r_p_m, rho_turn.unsqueeze(-1), torch.ones(bsz, 2, device=dev) * float(s) / max(1, max_s)],
                dim=-1,
            )
            tstop_logit = self.turn_stop_head(tstop_feat).squeeze(-1)
            tstop_l = F.binary_cross_entropy_with_logits(tstop_logit, turn_stop_gt[:, s].float(), reduction="none")
            total_tstop_loss = total_tstop_loss + (tstop_l * s_mask.float()).sum() / s_mask.float().sum().clamp(min=1.0)

            # Teacher-forced or on-policy macro vector for micro stream
            use_onpol_m = self.training and (torch.rand((), device=dev).item() < on_policy_prob)
            u_macro_cur = u_macro_work.detach() if use_onpol_m else sent_macro_u[:, s]

            micro_states = self.micro_stream.init_state(bsz, dev, torch.float32)
            rho0 = torch.ones(bsz, device=dev)
            for k in range(max_k):
                b_mask = beat_valid[:, s, k]
                if not b_mask.any():
                    continue
                if use_gs:
                    u_rem_sk, rho_abs = deflator.deflate(u_macro_cur)
                    if k == 0:
                        rho0 = rho_abs.clamp(min=1e-4)
                    rho_rel = (rho_abs / rho0).clamp(0.0, 1.0)
                    _, rho_turn_k = deflator.deflate(u_ctx) if persist_gs else (u_ctx, rho_abs)
                else:
                    u_rem_sk = u_macro_cur
                    rho_abs = torch.ones(bsz, device=dev)
                    rho_rel = torch.ones(bsz, device=dev)
                    rho_turn_k = torch.ones(bsz, device=dev)

                scalars = torch.stack([rho_abs, rho_rel, rho_turn_k], dim=-1)
                x_mic = self.micro_in_proj(torch.cat([u_macro_cur, u_rem_sk, u_prev_global, scalars], dim=-1))
                h_mic, micro_states = self.micro_stream.step(x_mic, micro_states)
                r_p_k, _ = self.prompt_readout(h_mic, prompt_u, prompt_role, prompt_mask)
                cond_k = torch.cat([h_mic, r_p_k, scalars], dim=-1)

                # Beat stop supervision
                bstop_logit = self.beat_stop_head(cond_k).squeeze(-1)
                bstop_l = F.binary_cross_entropy_with_logits(
                    bstop_logit, beat_stop_gt[:, s, k].float(), reduction="none"
                )
                total_bstop_loss = (
                    total_bstop_loss + (bstop_l * b_mask.float()).sum() / b_mask.float().sum().clamp(min=1.0)
                )

                # Micro target prediction by head type
                u_gt = beat_u[:, s, k]
                z_wht_gt = beat_z_wht[:, s, k]
                u_hist_all = torch.cat(hist_u_list, dim=1)
                m_hist_all = torch.cat(hist_m_list, dim=1)

                if self.head_type == "cont_flow":
                    if self.mode == "v6_static_baseline":
                        assert self.static_flow_head is not None
                        fl, _ = self.static_flow_head.compute_loss(
                            z_wht_gt, cond_k, whitener, u_prev=u_prev_global, u_macro=u_macro_cur
                        )
                        mu_u, _ = self.static_flow_head.predict_prior(cond_k, u_prev=u_prev_global, u_macro=u_macro_cur)
                        u_hat = mu_u
                        total_micro_loss = total_micro_loss + fl
                        # Baseline applies NCE only on mu (per spec)
                        nce_l = self.nce_loss(mu_u, u_gt, u_hist=u_hist_all, hist_mask=m_hist_all, u_prev=u_prev_global)
                        total_nce_loss = total_nce_loss + nce_l
                    else:
                        assert self.free_flow_head is not None
                        fl, u_hat = self.free_flow_head.compute_loss(
                            u_gt, cond_k, u_macro_cur, u_rem_sk, u_prev_global
                        )
                        total_micro_loss = total_micro_loss + fl
                        # Post-output NCE against ALL preceding turn beats + prompt beats
                        nce_l = self.nce_loss(u_hat, u_gt, u_hist=u_hist_all, hist_mask=m_hist_all, u_prev=u_prev_global)
                        total_nce_loss = total_nce_loss + nce_l
                elif self.head_type == "wiring_a_bridge":
                    assert self.coarse_proj_head is not None and tokenizer is not None
                    u_coarse_pred = self.coarse_proj_head(torch.cat([cond_k, u_macro_cur, u_rem_sk], dim=-1))
                    u_coarse_gt = tokenizer.project_coarse(z_wht_gt, rank=self.coarse_rank).to(dev)
                    loss_c = F.mse_loss(u_coarse_pred, u_coarse_gt)
                    # Reconstruct unit vector in principal-64 subspace for post-output NCE & on-policy push
                    v_r = tokenizer.V_sub[:, : self.coarse_rank].to(dev)
                    u_hat = F.normalize(tokenizer.mu_sub.to(dev) + u_coarse_pred @ v_r.t(), p=2, dim=-1, eps=1e-6)
                    total_micro_loss = total_micro_loss + loss_c
                    nce_l = self.nce_loss(u_hat, u_gt, u_hist=u_hist_all, hist_mask=m_hist_all, u_prev=u_prev_global)
                    total_nce_loss = total_nce_loss + 0.5 * nce_l
                elif self.head_type == "wiring_b_direct_rvq":
                    assert self.direct_rvq_head is not None and tokenizer is not None
                    gt_codes = tokenizer.encode_codes(z_wht_gt)
                    rvq_cond = torch.cat([cond_k, u_macro_cur, u_rem_sk, u_prev_global], dim=-1)
                    ce_l, _ = self.direct_rvq_head.compute_loss(rvq_cond, gt_codes, code_corrupt_prob=0.15)
                    total_micro_loss = total_micro_loss + ce_l
                    u_hat = u_gt  # Pure CE training (no continuous regression target)

                n_micro_steps += 1
                # 30% on-policy spoken basis updates (#092)
                use_onpol = self.training and (torch.rand((), device=dev).item() < on_policy_prob)
                u_spoken = u_hat.detach() if use_onpol else u_gt
                if use_gs:
                    deflator.push_spoken(u_spoken, active_mask=b_mask, min_norm=0.15)
                u_prev_global = torch.where(b_mask.unsqueeze(-1), u_spoken, u_prev_global)
                hist_u_list.append(u_spoken.unsqueeze(1))
                hist_m_list.append(b_mask.unsqueeze(1))

        inv_m = 1.0 / max(1, n_macro_steps)
        inv_k = 1.0 / max(1, n_micro_steps)
        loss_m = total_macro_loss * inv_m
        loss_k = total_micro_loss * inv_k
        loss_n = total_nce_loss * inv_k
        loss_bs = total_bstop_loss * inv_k
        loss_ts = total_tstop_loss * inv_m

        total = loss_k + 0.5 * loss_m + 0.25 * loss_n + 0.30 * loss_bs + 0.30 * loss_ts
        return total, {
            "total": float(total.detach().item()),
            "micro": float(loss_k.detach().item()),
            "macro": float(loss_m.detach().item()),
            "nce": float(loss_n.detach().item()),
            "bstop": float(loss_bs.detach().item()),
            "tstop": float(loss_ts.detach().item()),
        }

    @torch.no_grad()
    def rollout_turn(
        self,
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        tokenizer: Optional[SubspaceRVQTokenizer] = None,
        standalone_collapse_head: Optional[CoupledSubspaceCollapseHead] = None,
        max_sentences: int = 3,
        max_beats_per_sent: int = 4,
        max_total_beats: int = 8,
        deterministic: bool = False,
        temperature: float = 0.75,
        top_p: float = 0.85,
        left_brain_decode_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Autoregressive multi-sentence rollout (optional real closed-loop Left-Brain re-encoding)."""
        bsz = prompt_u.shape[0]
        dev = prompt_u.device
        use_gs = self.mode in ("v62_intra_sent_gs", "v62_turn_wide_gs")
        persist_gs = self.mode == "v62_turn_wide_gs"

        macro_states, u_ctx = self._encode_prompt(prompt_u, prompt_mask)
        deflator = TurnSpokenSubspaceDeflator(
            batch_size=bsz, d_z=self.d_z, r_max=self.r_max, device=dev, persist_across_sentences=persist_gs
        )

        u_prev_global = u_ctx
        turn_alive = torch.ones(bsz, device=dev, dtype=torch.bool)
        total_beats_used = torch.zeros(bsz, device=dev, dtype=torch.long)

        per_sample_sents: List[List[Dict[str, Any]]] = [[] for _ in range(bsz)]
        per_sample_macros: List[List[torch.Tensor]] = [[] for _ in range(bsz)]

        for s in range(max_sentences):
            if not turn_alive.any():
                break
            if use_gs and not persist_gs:
                deflator.reset()

            u_ctx_rem, rho_turn = deflator.deflate(u_ctx) if persist_gs else (u_ctx, torch.ones(bsz, device=dev))
            m_in = self.macro_in_proj(
                torch.cat(
                    [
                        u_ctx_rem,
                        u_prev_global,
                        rho_turn.unsqueeze(-1),
                        torch.full((bsz, 1), float(s) / max(1, max_sentences), device=dev),
                    ],
                    dim=-1,
                )
            )
            h_macro, macro_states = self.macro_stream.step(m_in, macro_states)
            r_p_m, _ = self.prompt_readout(h_macro, prompt_u, prompt_role, prompt_mask)
            u_macro = F.normalize(self.macro_head(torch.cat([h_macro, r_p_m], dim=-1)), p=2, dim=-1, eps=1e-6)
            ptr_m = self.prompt_pointer(h_macro, r_p_m, u_macro, prompt_u, prompt_role, prompt_mask, level_id=0)
            pi_m = ptr_m["pi"].unsqueeze(-1)
            u_macro = F.normalize((1.0 - pi_m) * u_macro + pi_m * ptr_m["u_copy_unit"], p=2, dim=-1, eps=1e-6)
            if persist_gs and s >= 1:
                u_macro, _ = deflator.deflate(u_macro)

            tstop_feat = torch.cat(
                [h_macro, r_p_m, rho_turn.unsqueeze(-1), torch.ones(bsz, 2, device=dev) * float(s) / max(1, max_sentences)],
                dim=-1,
            )
            tstop_prob = torch.sigmoid(self.turn_stop_head(tstop_feat).squeeze(-1))

            for i in range(bsz):
                if turn_alive[i]:
                    per_sample_macros[i].append(u_macro[i].detach().cpu())
                    per_sample_sents[i].append({"u_beats": [], "z_wht_beats": [], "texts": []})

            micro_states = self.micro_stream.init_state(bsz, dev, torch.float32)
            sent_alive = turn_alive.clone()
            rho0 = torch.ones(bsz, device=dev)
            for k in range(max_beats_per_sent):
                can_emit = sent_alive & (total_beats_used < max_total_beats)
                if not can_emit.any():
                    break
                if use_gs:
                    u_rem_sk, rho_abs = deflator.deflate(u_macro)
                    if k == 0:
                        rho0 = rho_abs.clamp(min=1e-4)
                    rho_rel = (rho_abs / rho0).clamp(0.0, 1.0)
                    _, rho_turn_k = deflator.deflate(u_ctx) if persist_gs else (u_ctx, rho_abs)
                else:
                    u_rem_sk = u_macro
                    rho_abs = torch.ones(bsz, device=dev)
                    rho_rel = torch.ones(bsz, device=dev)
                    rho_turn_k = torch.ones(bsz, device=dev)

                scalars = torch.stack([rho_abs, rho_rel, rho_turn_k], dim=-1)
                x_mic = self.micro_in_proj(torch.cat([u_macro, u_rem_sk, u_prev_global, scalars], dim=-1))
                h_mic, micro_states = self.micro_stream.step(x_mic, micro_states)
                r_p_k, _ = self.prompt_readout(h_mic, prompt_u, prompt_role, prompt_mask)
                cond_k = torch.cat([h_mic, r_p_k, scalars], dim=-1)
                bstop_prob = torch.sigmoid(self.beat_stop_head(cond_k).squeeze(-1))

                if self.head_type == "cont_flow":
                    if self.mode == "v6_static_baseline":
                        assert self.static_flow_head is not None
                        smp = self.static_flow_head.sample(
                            cond_k, whitener, u_prev=u_prev_global, u_macro=u_macro,
                            steps=2, num_candidates=2, deterministic=deterministic,
                        )
                        z_raw, z_wht, u_out = smp["z_raw_sphere"], smp["z_wht_exact"], smp["u_pred"]
                    else:
                        assert self.free_flow_head is not None
                        z_raw, z_wht, u_out = self.free_flow_head.sample(
                            cond_k, whitener, u_macro=u_macro, u_rem=u_rem_sk, u_prev=u_prev_global
                        )
                elif self.head_type == "wiring_a_bridge":
                    assert self.coarse_proj_head is not None and standalone_collapse_head is not None and tokenizer is not None
                    u_coarse = self.coarse_proj_head(torch.cat([cond_k, u_macro, u_rem_sk], dim=-1))
                    w_cond = self._build_wiring_a_cond(u_coarse, u_rem_sk, u_prev_global)
                    _, z_raw, z_wht, u_out = standalone_collapse_head.sample(
                        w_cond, tokenizer, whitener, temperature=temperature, top_p=top_p, deterministic=deterministic
                    )
                else:
                    assert self.direct_rvq_head is not None and tokenizer is not None
                    rvq_cond = torch.cat([cond_k, u_macro, u_rem_sk, u_prev_global], dim=-1)
                    _, z_raw, z_wht, u_out = self.direct_rvq_head.sample(
                        rvq_cond, tokenizer, whitener, temperature=temperature, top_p=top_p, deterministic=deterministic
                    )

                u_feedback = u_out
                decoded_texts: List[str] = [""] * bsz
                if left_brain_decode_fn is not None:
                    decoded_texts, u_reenc = left_brain_decode_fn(z_raw, z_wht, can_emit)
                    u_reenc = u_reenc.to(device=dev, dtype=u_out.dtype)
                    u_feedback = torch.where(can_emit.unsqueeze(-1), u_reenc, u_out)

                for i in range(bsz):
                    if can_emit[i]:
                        per_sample_sents[i][-1]["u_beats"].append(u_out[i].detach().cpu())
                        per_sample_sents[i][-1]["z_wht_beats"].append(z_wht[i].detach().cpu())
                        per_sample_sents[i][-1]["texts"].append(decoded_texts[i])
                        total_beats_used[i] += 1

                if use_gs:
                    deflator.push_spoken(u_feedback, active_mask=can_emit, min_norm=0.15)
                u_prev_global = torch.where(can_emit.unsqueeze(-1), u_feedback, u_prev_global)

                # Stop sentence if beat_stop > 0.5 or remaining orthogonal norm exhausted
                sent_done = (bstop_prob > 0.5) | (use_gs & (rho_abs < 0.22))
                sent_alive = sent_alive & (~sent_done)

            turn_alive = turn_alive & (tstop_prob <= 0.5) & (total_beats_used < max_total_beats)

        return {
            "sentences": per_sample_sents,
            "macros": per_sample_macros,
            "total_beats_used": total_beats_used.detach().cpu().tolist(),
        }
