import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import (
    AsymmetricNextClauseHeadCUDA,
    MultiViewReconstructionHeadsCUDA,
    project_to_sphere,
)
from model.phase0_god_encoder_v4_cuda import (
    HierarchicalGodEncoderV4CUDA,
    HierarchicalGodUnfolderV4CUDA,
    MuveraBucketTargets,
)
from training.losses.phase0_god_manifold_loss import (
    ManifoldFIFOQueue,
    _compute_participation_ratio,
    _mps_safe_teacher_embs,
    _roc_auc_torch,
    _sample_beta_weights,
    _spearman_corr_torch,
    compute_centered_cosine_matrix,
    compute_momentum_and_next_clause_loss,
    compute_relational_distill_loss,
    compute_single_view_recon_loss,
    compute_teacher_consensus_matrix,
    compute_vicreg_and_uniformity_loss,
)


@dataclass
class GodManifoldV4LossWeights:
    """Hyperparameter weights for Phase 0 v4 MUVERA + SONAR Hierarchical God Manifold training."""

    w_recon: float = 2.5
    w_rel: float = 2.0
    sonar_rel_boost: float = 1.5
    w_cloud: float = 1.0
    w_iso: float = 1.0
    w_unif: float = 0.5
    w_unfold_l1: float = 2.0
    w_unfold_l2: float = 1.5
    w_fde_ip: float = 0.5
    w_momentum: float = 0.3
    w_next: float = 0.5
    rel_tau: float = 0.07
    cloud_tau: float = 0.10
    next_tau: float = 0.10
    dirichlet_alpha: float = 1.0
    modality_drop_prob: float = 0.15
    min_active_views: int = 2
    mixup_beta: float = 2.0
    bucket_keep_prob_view_b: float = 0.90


def _apply_bucket_dropout(
    targets: MuveraBucketTargets,
    keep_prob: float = 0.90,
) -> MuveraBucketTargets:
    """
    Applies mild stochastic dropout on Level-2 leaf buckets while rescuing at least one active
    bucket for every sample that originally had >= 1 active bucket, keeping Level-1 consistent.
    """
    if keep_prob >= 1.0:
        return targets
    if not (0.0 < keep_prob < 1.0):
        raise ValueError(f"bucket_keep_prob_view_b must be in (0, 1], got {keep_prob}")

    beta = targets.beta_l2
    bsz, b1, m2 = beta.shape
    device = beta.device
    active_l2 = beta > 0.5
    keep_draw = torch.rand((bsz, b1, m2), device=device) < float(keep_prob)
    kept_l2 = active_l2 & keep_draw

    # Rescue one random originally-active leaf if all active leaves of a sample were dropped
    orig_flat = active_l2.view(bsz, b1 * m2)
    kept_flat = kept_l2.view(bsz, b1 * m2)
    needs_rescue = (orig_flat.sum(dim=-1) > 0) & (kept_flat.sum(dim=-1) == 0)
    if torch.any(needs_rescue):
        scores = torch.rand((bsz, b1 * m2), device=device)
        scores = scores.masked_fill(~orig_flat, -1e9)
        rescue_idx = scores.argmax(dim=-1, keepdim=True)
        rescue_mask = torch.zeros_like(kept_flat).scatter_(-1, rescue_idx, True)
        kept_flat = torch.where(needs_rescue.unsqueeze(-1), kept_flat | rescue_mask, kept_flat)
        kept_l2 = kept_flat.view(bsz, b1, m2)

    beta_drop = kept_l2.to(dtype=beta.dtype)
    u_drop = targets.u_l2 * beta_drop.unsqueeze(-1)
    pos_l2_drop = targets.pos_l2 * beta_drop

    alpha_drop = (beta_drop.sum(dim=-1) > 0.5).to(dtype=targets.alpha_l1.dtype)
    c_drop = targets.c_l1 * alpha_drop.unsqueeze(-1)
    pos_l1_drop = targets.pos_l1 * alpha_drop

    return MuveraBucketTargets(
        alpha_l1=alpha_drop,
        c_l1=c_drop,
        pos_l1=pos_l1_drop,
        beta_l2=beta_drop,
        u_l2=u_drop,
        pos_l2=pos_l2_drop,
    )


def compute_hierarchical_unfold_loss(
    unfold_out: Dict[str, torch.Tensor],
    targets: MuveraBucketTargets,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Computes strictly continuous float32 Level-1 and Level-2 hierarchical unfolding losses:
      - Dynamic `pos_weight` BCE on active bucket masks `alpha_l1` and `beta_l2`
      - Strictly masked active-bucket cosine + unit MSE on `c_l1` and `u_l2`
      - Active-bucket SmoothL1 position loss (`beta=0.05`) on `pos_l1` and `pos_l2`
    Returns `(loss_l1, loss_l2, metrics_dict)`.
    """
    dev_type = unfold_out["gate_logits_l1"].device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        g_l1 = unfold_out["gate_logits_l1"].float()
        c_hat = unfold_out["c_hat_l1"].float()
        p_hat_l1 = unfold_out["pos_hat_l1"].float()

        g_l2 = unfold_out["gate_logits_l2"].float()
        u_hat = unfold_out["u_hat_l2"].float()
        p_hat_l2 = unfold_out["pos_hat_l2"].float()

        alpha = (targets.alpha_l1.float() > 0.5).float()
        c_targ = targets.c_l1.float()
        p_targ_l1 = targets.pos_l1.float()

        beta = (targets.beta_l2.float() > 0.5).float()
        u_targ = targets.u_l2.float()
        p_targ_l2 = targets.pos_l2.float()

        # 1. Dynamic pos_weight BCE for sparse active bucket classification
        n_pos_l1 = alpha.sum()
        n_neg_l1 = float(alpha.numel()) - n_pos_l1
        pw_l1 = (n_neg_l1 / n_pos_l1.clamp(min=1.0)).clamp(min=0.25, max=20.0)
        loss_bce_l1 = F.binary_cross_entropy_with_logits(g_l1, alpha, pos_weight=pw_l1)

        n_pos_l2 = beta.sum()
        n_neg_l2 = float(beta.numel()) - n_pos_l2
        pw_l2 = (n_neg_l2 / n_pos_l2.clamp(min=1.0)).clamp(min=0.25, max=20.0)
        loss_bce_l2 = F.binary_cross_entropy_with_logits(g_l2, beta, pos_weight=pw_l2)

        # 2. Strictly masked active-bucket cosine + unit MSE
        vec_mask_l1 = alpha * (c_targ.norm(p=2, dim=-1) > 1e-6).float()
        c_pred_u = F.normalize(c_hat, p=2, dim=-1, eps=eps)
        c_targ_u = F.normalize(c_targ, p=2, dim=-1, eps=eps)
        cos_l1 = (c_pred_u * c_targ_u).sum(dim=-1)
        unit_mse_l1 = (c_pred_u - c_targ_u).pow(2).sum(dim=-1)
        l1_vec_denom = vec_mask_l1.sum().clamp(min=1.0)
        loss_vec_l1 = (((1.0 - cos_l1) + 0.25 * unit_mse_l1) * vec_mask_l1).sum() / l1_vec_denom

        vec_mask_l2 = beta * (u_targ.norm(p=2, dim=-1) > 1e-6).float()
        u_pred_u = F.normalize(u_hat, p=2, dim=-1, eps=eps)
        u_targ_u = F.normalize(u_targ, p=2, dim=-1, eps=eps)
        cos_l2 = (u_pred_u * u_targ_u).sum(dim=-1)
        unit_mse_l2 = (u_pred_u - u_targ_u).pow(2).sum(dim=-1)
        l2_vec_denom = vec_mask_l2.sum().clamp(min=1.0)
        loss_vec_l2 = (((1.0 - cos_l2) + 0.25 * unit_mse_l2) * vec_mask_l2).sum() / l2_vec_denom

        # 3. Strictly masked SmoothL1 position loss (beta=0.05)
        pos_err_l1 = F.smooth_l1_loss(p_hat_l1, p_targ_l1, reduction="none", beta=0.05)
        loss_pos_l1 = (pos_err_l1 * alpha).sum() / alpha.sum().clamp(min=1.0)

        pos_err_l2 = F.smooth_l1_loss(p_hat_l2, p_targ_l2, reduction="none", beta=0.05)
        loss_pos_l2 = (pos_err_l2 * beta).sum() / beta.sum().clamp(min=1.0)

        loss_l1 = loss_bce_l1 + 1.5 * loss_vec_l1 + 0.5 * loss_pos_l1
        loss_l2 = loss_bce_l2 + 1.5 * loss_vec_l2 + 0.5 * loss_pos_l2

        # Metrics
        pred_alpha = (torch.sigmoid(g_l1) >= 0.5).float()
        pred_beta = (torch.sigmoid(g_l2) >= 0.5).float()
        l1_gate_acc = float((pred_alpha == alpha).float().mean().item())
        l2_gate_acc = float((pred_beta == beta).float().mean().item())

        l1_active_cos = (
            float(((cos_l1 * vec_mask_l1).sum() / l1_vec_denom).item())
            if float(vec_mask_l1.sum().item()) > 0.0
            else 1.0
        )
        l2_active_cos = (
            float(((cos_l2 * vec_mask_l2).sum() / l2_vec_denom).item())
            if float(vec_mask_l2.sum().item()) > 0.0
            else 1.0
        )
        l1_pos_mae = (
            float((((p_hat_l1 - p_targ_l1).abs() * alpha).sum() / alpha.sum().clamp(min=1.0)).item())
            if float(alpha.sum().item()) > 0.0
            else 0.0
        )
        l2_pos_mae = (
            float((((p_hat_l2 - p_targ_l2).abs() * beta).sum() / beta.sum().clamp(min=1.0)).item())
            if float(beta.sum().item()) > 0.0
            else 0.0
        )

    metrics = {
        "loss_bce_l1": float(loss_bce_l1.detach().item()),
        "loss_vec_l1": float(loss_vec_l1.detach().item()),
        "loss_pos_l1": float(loss_pos_l1.detach().item()),
        "loss_bce_l2": float(loss_bce_l2.detach().item()),
        "loss_vec_l2": float(loss_vec_l2.detach().item()),
        "loss_pos_l2": float(loss_pos_l2.detach().item()),
        "l1_gate_acc": l1_gate_acc,
        "l2_gate_acc": l2_gate_acc,
        "l1_active_cos": l1_active_cos,
        "l2_active_cos": l2_active_cos,
        "l1_pos_mae": l1_pos_mae,
        "l2_pos_mae": l2_pos_mae,
    }
    return loss_l1, loss_l2, metrics


def compute_muvera_folded_ip_loss(
    z_god: torch.Tensor,
    targets: MuveraBucketTargets,
    tau: float = 0.10,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Aligns off-diagonal centered/normalized `z_god` similarity matrix with the active-bucket
    MUVERA Fixed-Dimensional Encoding `[alpha_l1 * c_l1; beta_l2 * u_l2]` cosine similarity matrix.
    """
    bsz = z_god.shape[0]
    if bsz <= 1:
        return torch.zeros((), device=z_god.device, dtype=torch.float32)

    with torch.autocast(device_type=z_god.device.type, enabled=False):
        s_god = compute_centered_cosine_matrix(z_god, eps=eps)
        fde_l1 = (targets.alpha_l1.float().unsqueeze(-1) * targets.c_l1.float()).reshape(bsz, -1)
        fde_l2 = (targets.beta_l2.float().unsqueeze(-1) * targets.u_l2.float()).reshape(bsz, -1)
        fde = torch.cat([fde_l1, fde_l2], dim=-1)
        fde_norm = F.normalize(fde, p=2, dim=-1, eps=eps)
        s_fde = fde_norm @ fde_norm.T

        if bsz == 2:
            off_mask = ~torch.eye(bsz, dtype=torch.bool, device=z_god.device)
            return F.mse_loss(s_god[off_mask], s_fde[off_mask])

        off_mask = ~torch.eye(bsz, dtype=torch.bool, device=z_god.device)
        s_god_off = s_god[off_mask].view(bsz, bsz - 1)
        s_fde_off = s_fde[off_mask].view(bsz, bsz - 1)

        log_q = F.log_softmax(s_god_off / tau, dim=-1)
        p = F.softmax(s_fde_off / tau, dim=-1)
        loss_kl = F.kl_div(log_q, p, reduction="batchmean") * (tau * 10.0)

        s_god_rel = s_god_off - s_god_off.mean(dim=-1, keepdim=True)
        s_fde_rel = s_fde_off - s_fde_off.mean(dim=-1, keepdim=True)
        loss_rel_mse = (s_god_rel - s_fde_rel).pow(2).sum(dim=-1).mean()

        return loss_kl + 0.5 * loss_rel_mse


def compute_v4_cloud_and_mixup_loss(
    f_mean: torch.Tensor,
    h_buckets: Optional[torch.Tensor],
    z_mean: torch.Tensor,
    z_view_a: torch.Tensor,
    z_view_b: torch.Tensor,
    teacher_embs: Sequence[torch.Tensor],
    s_consensus: torch.Tensor,
    god_encoder: HierarchicalGodEncoderV4CUDA,
    recon_heads: MultiViewReconstructionHeadsCUDA,
    cloud_tau: float = 0.10,
    mixup_beta: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Computes Phase 0 v4 cloud consistency across Dirichlet + bucket-dropout views plus
    Neighbor Manifold Mixup simultaneously on `(f_mean, h_buckets)`.
    """
    bsz = z_mean.shape[0]
    with torch.autocast(device_type=z_mean.device.type, enabled=False):
        z_a_norm = F.normalize(z_view_a.float(), p=2, dim=-1, eps=eps)
        z_b_norm = F.normalize(z_view_b.float(), p=2, dim=-1, eps=eps)
        z_m_norm = F.normalize(z_mean.float(), p=2, dim=-1, eps=eps)

        loss_align = (
            (1.0 - (z_a_norm * z_b_norm).sum(dim=-1)).mean()
            + 0.5 * (1.0 - (z_a_norm * z_m_norm).sum(dim=-1)).mean()
            + 0.5 * (1.0 - (z_b_norm * z_m_norm).sum(dim=-1)).mean()
        )

        if bsz > 1:
            logits_ab = (z_a_norm @ z_b_norm.T) / cloud_tau
            labels = torch.arange(bsz, device=z_mean.device)
            loss_nce = 0.5 * (
                F.cross_entropy(logits_ab, labels) + F.cross_entropy(logits_ab.T, labels)
            )
        else:
            loss_nce = torch.zeros((), device=z_mean.device, dtype=torch.float32)

    if bsz <= 1:
        return loss_align + 0.2 * loss_nce

    s_masked = s_consensus.detach().float().clone()
    s_masked.fill_diagonal_(float("-inf"))
    nn_idx = s_masked.argmax(dim=-1)

    lam_f32 = _sample_beta_weights(bsz, mixup_beta, device=z_mean.device, dtype=torch.float32)
    lam_f = lam_f32.to(dtype=f_mean.dtype)
    f_mix = lam_f * f_mean + (1.0 - lam_f) * f_mean[nn_idx]
    h_mix = (
        lam_f32.to(dtype=h_buckets.dtype) * h_buckets
        + (1.0 - lam_f32.to(dtype=h_buckets.dtype)) * h_buckets[nn_idx]
        if h_buckets is not None
        else None
    )
    z_mix = god_encoder.forward_from_fused(f_mix, h_buckets=h_mix)

    with torch.autocast(device_type=z_mean.device.type, enabled=False):
        z_interp_dir = F.normalize(
            lam_f32 * z_m_norm + (1.0 - lam_f32) * z_m_norm[nn_idx], p=2, dim=-1, eps=eps
        )
        z_interp = z_interp_dir * math.sqrt(float(z_mean.shape[-1]))
        loss_geodesic = (
            1.0 - (F.normalize(z_mix.float(), p=2, dim=-1, eps=eps) * z_interp_dir).sum(dim=-1)
        ).mean()
        mixed_teacher_embs = [
            lam_f32 * emb.float() + (1.0 - lam_f32) * emb[nn_idx].float() for emb in teacher_embs
        ]

    loss_mix_recon_enc, _ = compute_single_view_recon_loss(
        z_mix, mixed_teacher_embs, recon_heads, eps=eps
    )
    loss_mix_recon_lat, _ = compute_single_view_recon_loss(
        z_interp, mixed_teacher_embs, recon_heads, eps=eps
    )
    loss_mix_recon = 0.5 * (loss_mix_recon_enc + loss_mix_recon_lat)

    return 0.6 * loss_align + 0.2 * loss_nce + 0.3 * loss_geodesic + 0.6 * loss_mix_recon


def _resolve_v4_teacher_weights(
    n_teachers: int,
    teacher_weights: Optional[Sequence[float]],
    sonar_rel_boost: float,
) -> Sequence[float]:
    if teacher_weights is not None:
        return teacher_weights
    if n_teachers <= 1:
        return [1.0] * n_teachers
    return [1.0] * (n_teachers - 1) + [float(sonar_rel_boost)]


def compute_god_v4_manifold_loss(
    fuser: SensoryFuserCUDA,
    god_encoder: HierarchicalGodEncoderV4CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    recon_heads: MultiViewReconstructionHeadsCUDA,
    teacher_embs: Sequence[torch.Tensor],
    bucket_targets: MuveraBucketTargets,
    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None,
    triplet_teacher_embs: Optional[
        Tuple[Sequence[torch.Tensor], Sequence[torch.Tensor], Sequence[torch.Tensor]]
    ] = None,
    triplet_bucket_targets: Optional[
        Tuple[MuveraBucketTargets, MuveraBucketTargets, MuveraBucketTargets]
    ] = None,
    weights: Optional[GodManifoldV4LossWeights] = None,
    manifold_queue: Optional[ManifoldFIFOQueue] = None,
    z_history_queue: Optional[torch.Tensor] = None,
    enqueue_to_queue: bool = True,
    teacher_weights: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
    """
    Full Phase 0 v4 MUVERA + SONAR Bidirectional Holographic Foldable/Unfoldable God Manifold Loss.
    """
    cfg = weights if weights is not None else GodManifoldV4LossWeights()
    bsz = teacher_embs[0].shape[0]
    n_teachers = len(teacher_embs)
    eff_teacher_weights = _resolve_v4_teacher_weights(
        n_teachers=n_teachers,
        teacher_weights=teacher_weights,
        sonar_rel_boost=cfg.sonar_rel_boost,
    )

    # Bug Fix (Task 082):
    # 1) Problem: Callers feeding tensors from `@torch.inference_mode()` (`encode_texts`) directly
    #    into `compute_god_v4_manifold_loss` fail in autograd backward (`Inference tensors cannot
    #    be saved for backward`).
    # 2) Method: Clone any `is_inference()` teacher or bucket tensors into normal leaf tensors.
    # 3) Caveats: Zero-copy / no-op when inputs are already normal tensors.
    teacher_embs = [e.clone() if e.is_inference() else e for e in teacher_embs]

    # 1. Encode all teacher views once, form centroid + 2 stochastic Dirichlet cloud views,
    #    plus mild bucket dropout (keep_prob=0.90) on view B.
    f_stack = fuser.encode_views(_mps_safe_teacher_embs(teacher_embs, fuser))
    f_mean = fuser.fuse_encoded_views(f_stack, weights=None)

    w_a = fuser.sample_dirichlet_weights(
        batch_size=bsz,
        alpha=cfg.dirichlet_alpha,
        drop_prob=cfg.modality_drop_prob,
        min_active=cfg.min_active_views,
        device=f_stack.device,
        dtype=torch.float32,
    ).to(dtype=f_stack.dtype)
    w_b = fuser.sample_dirichlet_weights(
        batch_size=bsz,
        alpha=cfg.dirichlet_alpha,
        drop_prob=cfg.modality_drop_prob,
        min_active=cfg.min_active_views,
        device=f_stack.device,
        dtype=torch.float32,
    ).to(dtype=f_stack.dtype)
    f_view_a = fuser.fuse_encoded_views(f_stack, weights=w_a)
    f_view_b = fuser.fuse_encoded_views(f_stack, weights=w_b)

    bt = bucket_targets.to(device=f_stack.device, dtype=f_stack.dtype)
    bt = MuveraBucketTargets(
        alpha_l1=bt.alpha_l1.clone() if bt.alpha_l1.is_inference() else bt.alpha_l1,
        c_l1=bt.c_l1.clone() if bt.c_l1.is_inference() else bt.c_l1,
        pos_l1=bt.pos_l1.clone() if bt.pos_l1.is_inference() else bt.pos_l1,
        beta_l2=bt.beta_l2.clone() if bt.beta_l2.is_inference() else bt.beta_l2,
        u_l2=bt.u_l2.clone() if bt.u_l2.is_inference() else bt.u_l2,
        pos_l2=bt.pos_l2.clone() if bt.pos_l2.is_inference() else bt.pos_l2,
    )
    h_buckets = god_encoder.encode_buckets(bt)
    bt_drop = _apply_bucket_dropout(bt, keep_prob=cfg.bucket_keep_prob_view_b)
    h_buckets_b = god_encoder.encode_buckets(bt_drop)

    z_mean = god_encoder.forward_from_fused(f_mean, h_buckets=h_buckets)
    z_view_a = god_encoder.forward_from_fused(f_view_a, h_buckets=h_buckets)
    z_view_b = god_encoder.forward_from_fused(f_view_b, h_buckets=h_buckets_b)

    # 2. Multi-View 6-Teacher Reconstruction Loss
    loss_recon_mean, per_teacher_cos = compute_single_view_recon_loss(
        z_mean, teacher_embs, recon_heads
    )
    loss_recon_a, _ = compute_single_view_recon_loss(z_view_a, teacher_embs, recon_heads)
    loss_recon_b, _ = compute_single_view_recon_loss(z_view_b, teacher_embs, recon_heads)
    loss_recon = (loss_recon_mean + loss_recon_a + loss_recon_b) / 3.0

    # 3. 6-Teacher Consensus Relational Similarity Matrix Distillation
    s_consensus, _ = compute_teacher_consensus_matrix(
        teacher_embs, teacher_weights=eff_teacher_weights
    )
    loss_rel_mean, s_god = compute_relational_distill_loss(z_mean, s_consensus, tau=cfg.rel_tau)
    loss_rel_a, _ = compute_relational_distill_loss(z_view_a, s_consensus, tau=cfg.rel_tau)
    loss_rel_b, _ = compute_relational_distill_loss(z_view_b, s_consensus, tau=cfg.rel_tau)
    loss_rel = 0.5 * loss_rel_mean + 0.25 * loss_rel_a + 0.25 * loss_rel_b

    # 4. Cloud Consistency + Mixup on (f_mean, h_buckets)
    loss_cloud = compute_v4_cloud_and_mixup_loss(
        f_mean=f_mean,
        h_buckets=h_buckets,
        z_mean=z_mean,
        z_view_a=z_view_a,
        z_view_b=z_view_b,
        teacher_embs=teacher_embs,
        s_consensus=s_consensus,
        god_encoder=god_encoder,
        recon_heads=recon_heads,
        cloud_tau=cfg.cloud_tau,
        mixup_beta=cfg.mixup_beta,
    )

    # 5. Zero-skip hierarchical unfolding of z_mean and z_view_a
    unfold_mean = god_unfolder(z_mean)
    unfold_a = god_unfolder(z_view_a)
    loss_unfold_l1_m, loss_unfold_l2_m, unfold_metrics_m = compute_hierarchical_unfold_loss(
        unfold_mean, bt
    )
    loss_unfold_l1_a, loss_unfold_l2_a, _ = compute_hierarchical_unfold_loss(unfold_a, bt)
    loss_unfold_l1 = 0.65 * loss_unfold_l1_m + 0.35 * loss_unfold_l1_a
    loss_unfold_l2 = 0.65 * loss_unfold_l2_m + 0.35 * loss_unfold_l2_a

    # 6. VICReg Covariance Whitening + Hyperspherical Uniformity + FDE Inner-Product Alignment
    q_tensor = manifold_queue.get() if manifold_queue is not None else z_history_queue
    loss_iso_m, loss_unif_m = compute_vicreg_and_uniformity_loss(z_mean, z_queue=q_tensor)
    loss_iso_a, _ = compute_vicreg_and_uniformity_loss(z_view_a, z_queue=None)
    loss_iso_b, _ = compute_vicreg_and_uniformity_loss(z_view_b, z_queue=None)
    loss_iso = 0.6 * loss_iso_m + 0.2 * loss_iso_a + 0.2 * loss_iso_b
    loss_unif = loss_unif_m

    if manifold_queue is not None and enqueue_to_queue:
        manifold_queue.enqueue(z_mean.detach())

    loss_fde_ip = compute_muvera_folded_ip_loss(z_mean, bt)

    # 7. Contiguous-Clause Trajectory Momentum & Asymmetric Next-Clause InfoNCE
    if triplet_teacher_embs is not None:
        embs_prev, embs_curr, embs_next = triplet_teacher_embs
        embs_prev = [e.clone() if e.is_inference() else e for e in embs_prev]
        embs_curr = [e.clone() if e.is_inference() else e for e in embs_curr]
        embs_next = [e.clone() if e.is_inference() else e for e in embs_next]
        triplet_teacher_embs = (embs_prev, embs_curr, embs_next)
        if triplet_bucket_targets is not None:
            bt_prev, bt_curr, bt_next = triplet_bucket_targets
            bt_prev = bt_prev.to(device=f_stack.device, dtype=f_stack.dtype)
            bt_curr = bt_curr.to(device=f_stack.device, dtype=f_stack.dtype)
            bt_next = bt_next.to(device=f_stack.device, dtype=f_stack.dtype)
        else:
            bt_prev = bt_curr = bt_next = None

        z_prev = god_encoder(
            fuser(_mps_safe_teacher_embs(embs_prev, fuser)), bucket_targets=bt_prev
        )
        z_curr = god_encoder(
            fuser(_mps_safe_teacher_embs(embs_curr, fuser)), bucket_targets=bt_curr
        )
        z_next = god_encoder(
            fuser(_mps_safe_teacher_embs(embs_next, fuser)), bucket_targets=bt_next
        )
        triplet_z = (z_prev, z_curr, z_next)
        loss_momentum, loss_next = compute_momentum_and_next_clause_loss(
            triplet_z=triplet_z,
            triplet_teacher_embs=triplet_teacher_embs,
            next_clause_head=next_clause_head,
            batch_z_negatives=z_mean,
            next_tau=cfg.next_tau,
        )
    elif bsz >= 3:
        embs_prev = [e[:-2] for e in teacher_embs]
        embs_curr = [e[1:-1] for e in teacher_embs]
        embs_next = [e[2:] for e in teacher_embs]
        triplet_z = (z_mean[:-2], z_mean[1:-1], z_mean[2:])
        loss_momentum, loss_next = compute_momentum_and_next_clause_loss(
            triplet_z=triplet_z,
            triplet_teacher_embs=(embs_prev, embs_curr, embs_next),
            next_clause_head=next_clause_head,
            batch_z_negatives=z_mean,
            next_tau=cfg.next_tau,
        )
    else:
        loss_momentum = torch.zeros((), device=z_mean.device, dtype=torch.float32)
        loss_next = torch.zeros((), device=z_mean.device, dtype=torch.float32)

    total_loss = (
        cfg.w_recon * loss_recon
        + cfg.w_rel * loss_rel
        + cfg.w_cloud * loss_cloud
        + cfg.w_iso * loss_iso
        + cfg.w_unif * loss_unif
        + cfg.w_unfold_l1 * loss_unfold_l1
        + cfg.w_unfold_l2 * loss_unfold_l2
        + cfg.w_fde_ip * loss_fde_ip
        + cfg.w_momentum * loss_momentum
        + cfg.w_next * loss_next
    )

    metrics: Dict[str, float] = {
        "total_loss": float(total_loss.detach().item()),
        "loss_recon": float(loss_recon.detach().item()),
        "loss_rel": float(loss_rel.detach().item()),
        "loss_cloud": float(loss_cloud.detach().item()),
        "loss_iso": float(loss_iso.detach().item()),
        "loss_unif": float(loss_unif.detach().item()),
        "loss_unfold_l1": float(loss_unfold_l1.detach().item()),
        "loss_unfold_l2": float(loss_unfold_l2.detach().item()),
        "loss_fde_ip": float(loss_fde_ip.detach().item()),
        "loss_momentum": float(loss_momentum.detach().item()),
        "loss_next": float(loss_next.detach().item()),
        "mean_teacher_recon_cos": float(sum(per_teacher_cos) / max(len(per_teacher_cos), 1)),
        "sonar_recon_cos": float(per_teacher_cos[-1]) if per_teacher_cos else 0.0,
    }
    metrics.update(unfold_metrics_m)

    aux_tensors = {
        "z_mean": z_mean.detach(),
        "z_view_a": z_view_a.detach(),
        "z_view_b": z_view_b.detach(),
        "s_consensus": s_consensus.detach(),
        "s_god": s_god.detach(),
    }
    return total_loss, metrics, aux_tensors


@torch.no_grad()
def evaluate_god_v4_health(
    fuser: SensoryFuserCUDA,
    god_encoder: HierarchicalGodEncoderV4CUDA,
    god_unfolder: HierarchicalGodUnfolderV4CUDA,
    recon_heads: MultiViewReconstructionHeadsCUDA,
    teacher_embs: Sequence[torch.Tensor],
    bucket_targets: MuveraBucketTargets,
    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None,
    triplet_teacher_embs: Optional[
        Tuple[Sequence[torch.Tensor], Sequence[torch.Tensor], Sequence[torch.Tensor]]
    ] = None,
    triplet_bucket_targets: Optional[
        Tuple[MuveraBucketTargets, MuveraBucketTargets, MuveraBucketTargets]
    ] = None,
    z_eval_pool: Optional[torch.Tensor] = None,
    dirichlet_alpha: float = 1.0,
    modality_drop_prob: float = 0.15,
    sonar_rel_boost: float = 1.5,
    bucket_keep_prob_view_b: float = 0.90,
) -> Dict[str, float]:
    """
    Quantitative Manifold + Hierarchical Unfolding Health Probe for Phase 0 v4.
    """
    bsz = teacher_embs[0].shape[0]
    f_stack = fuser.encode_views(teacher_embs)
    f_mean = fuser.fuse_encoded_views(f_stack, weights=None)

    bt = bucket_targets.to(device=f_stack.device, dtype=f_stack.dtype)
    h_buckets = god_encoder.encode_buckets(bt)
    z_mean = god_encoder.forward_from_fused(f_mean, h_buckets=h_buckets)

    w_a = fuser.sample_dirichlet_weights(
        batch_size=bsz,
        alpha=dirichlet_alpha,
        drop_prob=modality_drop_prob,
        min_active=2,
        device=f_stack.device,
        dtype=torch.float32,
    ).to(dtype=f_stack.dtype)
    w_b = fuser.sample_dirichlet_weights(
        batch_size=bsz,
        alpha=dirichlet_alpha,
        drop_prob=modality_drop_prob,
        min_active=2,
        device=f_stack.device,
        dtype=torch.float32,
    ).to(dtype=f_stack.dtype)
    z_view_a = god_encoder.forward_from_fused(
        fuser.fuse_encoded_views(f_stack, weights=w_a), h_buckets=h_buckets
    )
    bt_drop = _apply_bucket_dropout(bt, keep_prob=bucket_keep_prob_view_b)
    z_view_b = god_encoder.forward_from_fused(
        fuser.fuse_encoded_views(f_stack, weights=w_b),
        h_buckets=god_encoder.encode_buckets(bt_drop),
    )

    # 1. 6-teacher reconstruction cosine
    _, per_teacher_cos = compute_single_view_recon_loss(z_mean, teacher_embs, recon_heads)
    mean_teacher_recon_cos = float(sum(per_teacher_cos) / max(len(per_teacher_cos), 1))
    sonar_recon_cos = float(per_teacher_cos[-1]) if per_teacher_cos else 0.0

    # 2. Relational Spearman correlation
    eff_weights = _resolve_v4_teacher_weights(
        n_teachers=len(teacher_embs),
        teacher_weights=None,
        sonar_rel_boost=sonar_rel_boost,
    )
    s_consensus, _ = compute_teacher_consensus_matrix(teacher_embs, teacher_weights=eff_weights)
    s_god = compute_centered_cosine_matrix(z_mean)
    if bsz > 2:
        off_mask = ~torch.eye(bsz, dtype=torch.bool, device=z_mean.device)
        relational_spearman = _spearman_corr_torch(s_god[off_mask], s_consensus[off_mask])
    else:
        relational_spearman = 1.0

    # 3. Cloud view top-1 retrieval accuracy
    with torch.autocast(device_type=z_mean.device.type, enabled=False):
        z_a_norm = F.normalize(z_view_a.float(), p=2, dim=-1, eps=1e-8)
        z_b_norm = F.normalize(z_view_b.float(), p=2, dim=-1, eps=1e-8)
        sim_ab = z_a_norm @ z_b_norm.T
        labels = torch.arange(bsz, device=z_mean.device)
        acc_a2b = (sim_ab.argmax(dim=-1) == labels).float().mean().item()
        acc_b2a = (sim_ab.T.argmax(dim=-1) == labels).float().mean().item()
    cloud_view_top1_acc = float(0.5 * (acc_a2b + acc_b2a))

    # 4. Midpoint cavity reconstruction cosine
    if bsz > 1:
        s_masked = s_consensus.float().clone()
        s_masked.fill_diagonal_(float("-inf"))
        nn_idx = s_masked.argmax(dim=-1)

        f_mid = 0.5 * f_mean + 0.5 * f_mean[nn_idx]
        h_mid = 0.5 * h_buckets + 0.5 * h_buckets[nn_idx] if h_buckets is not None else None
        z_mid_enc = god_encoder.forward_from_fused(f_mid, h_buckets=h_mid)
        z_mid_lat = project_to_sphere(
            0.5 * (z_mean.float() + z_mean[nn_idx].float()), scale_sqrt_d=True
        )
        mid_teacher_embs = [0.5 * (emb.float() + emb[nn_idx].float()) for emb in teacher_embs]

        _, mid_cos_enc = compute_single_view_recon_loss(z_mid_enc, mid_teacher_embs, recon_heads)
        _, mid_cos_lat = compute_single_view_recon_loss(z_mid_lat, mid_teacher_embs, recon_heads)
        midpoint_cavity_recon_cos = float(
            0.5
            * (
                sum(mid_cos_enc) / max(len(mid_cos_enc), 1)
                + sum(mid_cos_lat) / max(len(mid_cos_lat), 1)
            )
        )
    else:
        midpoint_cavity_recon_cos = mean_teacher_recon_cos

    # 5. Hierarchical zero-skip unfolding metrics
    unfold_out = god_unfolder(z_mean)
    unfold_l1_loss, unfold_l2_loss, unfold_metrics = compute_hierarchical_unfold_loss(
        unfold_out, bt
    )

    # 6. Participation Ratio
    if triplet_teacher_embs is not None:
        embs_prev, embs_curr, embs_next = triplet_teacher_embs
        embs_prev = [e.clone() if e.is_inference() else e for e in embs_prev]
        embs_curr = [e.clone() if e.is_inference() else e for e in embs_curr]
        embs_next = [e.clone() if e.is_inference() else e for e in embs_next]
        triplet_teacher_embs = (embs_prev, embs_curr, embs_next)
        if triplet_bucket_targets is not None:
            _bt_prev, bt_curr, bt_next = triplet_bucket_targets
            bt_curr = bt_curr.to(device=f_stack.device, dtype=f_stack.dtype)
            bt_next = bt_next.to(device=f_stack.device, dtype=f_stack.dtype)
        else:
            bt_curr = bt_next = None
        z_curr = god_encoder(fuser(embs_curr), bucket_targets=bt_curr)
        z_next = god_encoder(fuser(embs_next), bucket_targets=bt_next)
    elif bsz >= 2:
        z_curr = z_mean[:-1]
        z_next = z_mean[1:]
    else:
        z_curr = z_mean
        z_next = z_mean

    target_pr_pool = z_eval_pool if z_eval_pool is not None else z_mean
    raw_pr, whitened_pr = _compute_participation_ratio(target_pr_pool)
    single_raw_pr, single_whitened_pr = _compute_participation_ratio(z_mean)
    participation_ratio = max(raw_pr, whitened_pr)

    # 7. Contiguous next-clause retrieval accuracy
    n_pairs = z_curr.shape[0]
    if n_pairs > 1:
        raw_q_curr = next_clause_head(z_curr) if next_clause_head is not None else z_curr
        with torch.autocast(device_type=z_mean.device.type, enabled=False):
            q_curr = F.normalize(raw_q_curr.float(), p=2, dim=-1, eps=1e-8)
            k_next = F.normalize(z_next.float(), p=2, dim=-1, eps=1e-8)

            sim_next = q_curr @ k_next.T
            pair_labels = torch.arange(n_pairs, device=z_mean.device)
            next_clause_top1_acc = float(
                (sim_next.argmax(dim=-1) == pair_labels).float().mean().item()
            )

            pos_scores = torch.diagonal(sim_next)
            idx_grid = torch.arange(n_pairs, device=z_mean.device)
            neg_mask = (idx_grid[:, None] - idx_grid[None, :]).abs() > 1
            if torch.any(neg_mask):
                neg_scores = sim_next[neg_mask]
            else:
                off_mask_pairs = ~torch.eye(n_pairs, dtype=torch.bool, device=z_mean.device)
                neg_scores = sim_next[off_mask_pairs]
            adjacent_auc = _roc_auc_torch(pos_scores, neg_scores)
    else:
        next_clause_top1_acc = 1.0
        adjacent_auc = 1.0

    health = {
        "participation_ratio": float(participation_ratio),
        "raw_participation_ratio": float(raw_pr),
        "whitened_participation_ratio": float(whitened_pr),
        "single_view_participation_ratio": float(max(single_raw_pr, single_whitened_pr)),
        "mean_teacher_recon_cos": float(mean_teacher_recon_cos),
        "sonar_recon_cos": float(sonar_recon_cos),
        "relational_spearman": float(relational_spearman),
        "cloud_view_top1_acc": float(cloud_view_top1_acc),
        "next_clause_top1_acc": float(next_clause_top1_acc),
        "adjacent_auc": float(adjacent_auc),
        "midpoint_cavity_recon_cos": float(midpoint_cavity_recon_cos),
        "unfold_loss_l1": float(unfold_l1_loss.item()),
        "unfold_loss_l2": float(unfold_l2_loss.item()),
    }
    health.update(unfold_metrics)
    return health
