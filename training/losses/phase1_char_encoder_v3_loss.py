from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase0_god_encoder_v4_cuda import MuveraBucketTargets
from training.losses.phase0_god_manifold_loss import compute_teacher_consensus_matrix
from training.losses.phase0_god_manifold_v4_loss import (
    _resolve_v4_teacher_weights,
    compute_hierarchical_unfold_loss,
)
from training.losses.phase1_char_encoder_v2_loss import (
    CharSubspaceAnchorHeadCUDA,
    _fp32_autocast_off,
    _spearman_rank_corr,
    compute_centered_cosine_matrix,
    compute_token_subspace_vicreg_loss,
)


DEFAULT_ROLE_SWAP_PAIRS: List[Tuple[str, str]] = [
    ("猫追老鼠", "老鼠追猫"),
    ("消防员救出老人", "老人救出消防员"),
    ("哥哥借给弟弟一本书", "弟弟借给哥哥一本书"),
    ("狐狸骗走了乌鸦的奶酪", "乌鸦骗走了狐狸的奶酪"),
]


@dataclass
class Phase1V3LossWeights:
    """
    Hyperparameter weights for Phase 1 v3 Holographic Dual-Head Character Encoder Distillation.
    Strictly preserves #076/#080 manifold geometry: zero rule-based word-order corruption
    negative pairs and zero WeakDecoder character-CE.
    """

    w_distill: float = 2.5
    w_rel: float = 2.0
    w_unfold_l1: float = 1.5
    w_unfold_l2: float = 2.0
    w_unfold_pos: float = 4.0
    w_next: float = 0.5
    w_char_iso: float = 2.0
    w_char_id: float = 1.0
    sonar_rel_boost: float = 1.5
    rel_tau: float = 0.07
    next_tau: float = 0.10
    next_direction_margin: float = 0.15
    ema_momentum: float = 0.05


def _clone_bucket_targets_if_inference(
    bt: MuveraBucketTargets,
    device: torch.device,
) -> MuveraBucketTargets:
    bt_d = bt.to(device=device, dtype=torch.float32)
    return MuveraBucketTargets(
        alpha_l1=bt_d.alpha_l1.clone() if bt_d.alpha_l1.is_inference() else bt_d.alpha_l1,
        c_l1=bt_d.c_l1.clone() if bt_d.c_l1.is_inference() else bt_d.c_l1,
        pos_l1=bt_d.pos_l1.clone() if bt_d.pos_l1.is_inference() else bt_d.pos_l1,
        beta_l2=bt_d.beta_l2.clone() if bt_d.beta_l2.is_inference() else bt_d.beta_l2,
        u_l2=bt_d.u_l2.clone() if bt_d.u_l2.is_inference() else bt_d.u_l2,
        pos_l2=bt_d.pos_l2.clone() if bt_d.pos_l2.is_inference() else bt_d.pos_l2,
    )


def _build_v3_target_similarity(
    z_teacher: torch.Tensor,
    teacher_embs: Optional[Sequence[torch.Tensor]] = None,
    sonar_rel_boost: float = 1.5,
) -> torch.Tensor:
    s_zt = compute_centered_cosine_matrix(z_teacher.detach())
    if teacher_embs and len(teacher_embs) > 0:
        t_weights = _resolve_v4_teacher_weights(
            n_teachers=len(teacher_embs),
            teacher_weights=None,
            sonar_rel_boost=sonar_rel_boost,
        )
        detached_embs = [e.detach() for e in teacher_embs]
        s_consensus, _ = compute_teacher_consensus_matrix(
            detached_embs, teacher_weights=t_weights
        )
        return 0.5 * s_zt + 0.5 * s_consensus.detach().float()
    return s_zt


def compute_v3_relational_distill_loss(
    z_pred: torch.Tensor,
    z_teacher: torch.Tensor,
    teacher_embs: Optional[Sequence[torch.Tensor]] = None,
    sonar_rel_boost: float = 1.5,
    tau: float = 0.07,
) -> torch.Tensor:
    """
    Matches the student batch-centered similarity matrix S_z against the blended
    Phase 0 v4 target similarity matrix `S_t = 0.5 * S(z_teacher) + 0.5 * S_consensus_6`
    (or `S(z_teacher)` when `teacher_embs` is omitted) via Frobenius MSE + off-diagonal
    row-wise KL divergence (`tau**2` scaled), strictly in FP32.
    """
    bsz = z_pred.size(0)
    with _fp32_autocast_off(z_pred.device.type):
        if bsz < 2:
            return z_pred.float().sum() * 0.0

        s_z = compute_centered_cosine_matrix(z_pred)
        s_t = _build_v3_target_similarity(
            z_teacher=z_teacher,
            teacher_embs=teacher_embs,
            sonar_rel_boost=sonar_rel_boost,
        ).detach().float()

        loss_frob = F.mse_loss(s_z, s_t)

        off_diag = ~torch.eye(bsz, dtype=torch.bool, device=z_pred.device)
        s_t_off = s_t[off_diag].view(bsz, bsz - 1)
        s_z_off = s_z[off_diag].view(bsz, bsz - 1)

        p_t = F.softmax(s_t_off / float(tau), dim=-1)
        loss_kl = F.kl_div(
            F.log_softmax(s_z_off / float(tau), dim=-1),
            p_t,
            reduction="batchmean",
        ) * (float(tau) ** 2)
        return loss_frob + loss_kl


def compute_frozen_next_clause_continuity_loss(
    z_pred: torch.Tensor,
    z_teacher: torch.Tensor,
    frozen_next_clause_head: Optional[nn.Module],
    contiguous_pairs: Optional[torch.Tensor],
    tau: float = 0.10,
    direction_margin: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Discourse continuity supervision through the frozen Phase 0 v4 `AsymmetricNextClauseHeadCUDA`
    (`forward(z_t) -> Tensor[B, z_dim]`):
      1. Direction alignment: `1 - cos(W_fwd(z_pred[t]), W_fwd(z_teacher[t]).detach())`
      2. In-batch next-clause InfoNCE (self-masked with `-1e4` in FP32)
      3. Asymmetric forward-vs-reverse margin `relu(margin - (sim_fwd - sim_rev))`
    Gradients flow strictly into `z_pred` while `frozen_next_clause_head` weights remain frozen.
    """
    device = z_pred.device
    bsz = z_pred.size(0)
    with _fp32_autocast_off(device.type):
        if (
            frozen_next_clause_head is None
            or contiguous_pairs is None
            or contiguous_pairs.numel() == 0
            or bsz < 2
        ):
            zero = z_pred.float().sum() * 0.0
            return zero, {
                "next_top1_acc": torch.tensor(0.0, device=device, dtype=torch.float32),
                "next_fwd_vs_rev_acc": torch.tensor(0.0, device=device, dtype=torch.float32),
            }

        idx_t = contiguous_pairs[:, 0].long().to(device)
        idx_next = contiguous_pairs[:, 1].long().to(device)

        z_p = z_pred.float()
        z_t = z_teacher.detach().to(device=device, dtype=torch.float32)

        q_t = F.normalize(frozen_next_clause_head(z_p[idx_t]).float(), p=2, dim=-1, eps=1e-8)
        with torch.no_grad():
            q_teacher = F.normalize(
                frozen_next_clause_head(z_t[idx_t]).float(), p=2, dim=-1, eps=1e-8
            )

        loss_dir_align = (1.0 - (q_t * q_teacher).sum(dim=-1)).mean()

        k_all = F.normalize(z_p, p=2, dim=-1, eps=1e-8)
        logits = torch.matmul(q_t, k_all.t()) / float(tau)
        self_mask = torch.zeros_like(logits, dtype=torch.bool)
        self_mask.scatter_(1, idx_t.unsqueeze(1), True)
        logits = logits.masked_fill(self_mask, -1e4)
        loss_nce = F.cross_entropy(logits, idx_next)

        q_next = F.normalize(frozen_next_clause_head(z_p[idx_next]).float(), p=2, dim=-1, eps=1e-8)
        sim_fwd = (q_t * k_all[idx_next]).sum(dim=-1)
        sim_rev = (q_next * k_all[idx_t]).sum(dim=-1)
        loss_asym = F.relu(float(direction_margin) - (sim_fwd - sim_rev)).mean()

        with torch.no_grad():
            next_top1_acc = (logits.argmax(dim=-1) == idx_next).float().mean()
            next_fwd_vs_rev_acc = (sim_fwd > sim_rev).float().mean()

        total_next = loss_dir_align + 0.5 * loss_nce + 0.5 * loss_asym
        return total_next, {
            "next_top1_acc": next_top1_acc,
            "next_fwd_vs_rev_acc": next_fwd_vs_rev_acc,
        }


def compute_phase1_v3_distill_loss(
    student: nn.Module,
    token_inputs: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    z_god_teacher: torch.Tensor,
    bucket_targets: MuveraBucketTargets,
    frozen_god_unfolder: nn.Module,
    teacher_embs: Optional[Sequence[torch.Tensor]] = None,
    char_anchor_head: Optional[CharSubspaceAnchorHeadCUDA] = None,
    frozen_next_clause_head: Optional[nn.Module] = None,
    contiguous_pairs: Optional[torch.Tensor] = None,
    weights: Optional[Phase1V3LossWeights] = None,
    update_ema: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Four-track Phase 1 v3 Holographic Distillation Loss (single student forward pass):
      - Track A: Hyperspherical `z_god` alignment (`loss_cos + 0.5*loss_unit_mse + 0.5*loss_mse_scaled`)
                 + 6-teacher SONAR-boosted relational topology (`loss_rel`).
      - Track B: Strict `#049` zero-skip round-trip hierarchical unfolding through frozen
                 `HierarchicalGodUnfolderV4CUDA(z_god_pred)` -> `loss_unfold_l1`, `loss_unfold_l2`.
      - Track C: Frozen Phase 0 v4 `AsymmetricNextClauseHeadCUDA` discourse continuity (`loss_next`).
      - Track D: Native 32-D orthogonal vocal-cord character subspace (`loss_char_iso` + `loss_char_id`).
    """
    cfg = weights if weights is not None else Phase1V3LossWeights()

    # Single student forward pass inside caller's AMP context for TensorCore speed
    mask = student._resolve_attention_mask(token_inputs, attention_mask)
    h_tokens = student.encode_tokens(token_inputs, mask)

    if update_ema and hasattr(student, "update_char_token_mean"):
        student.update_char_token_mean(h_tokens, mask, momentum=cfg.ema_momentum)

    z_god_pred, _s_pool = student.holo_pooler(h_tokens, mask, return_slot_info=False)
    h_sub = student._project_char_subspace_from_tokens(h_tokens, mask, center=True)

    device = z_god_pred.device

    # Exit AMP so all manifold, unfolding, continuity, covariance/eigvalsh & probe math stay FP32
    with _fp32_autocast_off(device.type):
        if z_god_teacher.is_inference():
            z_god_teacher = z_god_teacher.clone()
        if teacher_embs is not None:
            teacher_embs = [e.clone() if e.is_inference() else e for e in teacher_embs]
        bt = _clone_bucket_targets_if_inference(bucket_targets, device=device)

        # Track A: Teacher z_god distillation + relational topology
        z_p = z_god_pred.float()
        z_t = z_god_teacher.detach().to(device=device, dtype=torch.float32)

        z_p_unit = F.normalize(z_p, p=2, dim=-1, eps=1e-8)
        z_t_unit = F.normalize(z_t, p=2, dim=-1, eps=1e-8)
        cos_z_god = (z_p_unit * z_t_unit).sum(dim=-1)
        loss_cos = (1.0 - cos_z_god).mean()
        loss_unit_mse = (z_p_unit - z_t_unit).pow(2).sum(dim=-1).mean()
        target_energy = z_t.pow(2).sum(dim=-1).mean().clamp(min=1.0)
        loss_mse_scaled = F.mse_loss(z_p, z_t, reduction="none").sum(dim=-1).mean() / target_energy
        loss_distill = loss_cos + 0.5 * loss_unit_mse + 0.5 * loss_mse_scaled

        loss_rel = compute_v3_relational_distill_loss(
            z_pred=z_p,
            z_teacher=z_t,
            teacher_embs=teacher_embs,
            sonar_rel_boost=cfg.sonar_rel_boost,
            tau=cfg.rel_tau,
        )

        # Track B: Strict #049 zero-skip frozen holographic unfolder round-trip supervision
        # (NO torch.no_grad(): gradients flow strictly through z_p back into student while
        # frozen_god_unfolder parameters remain frozen with grad is None).
        unfold_out = frozen_god_unfolder(z_p)
        loss_unfold_l1, loss_unfold_l2, unfold_metrics = compute_hierarchical_unfold_loss(
            unfold_out, bt
        )
        # Bug Fix / Optimization (#086 live run step 1400 post-mortem):
        # 1) Problem: Inside `compute_hierarchical_unfold_loss`, `0.5 * SmoothL1(pos, beta=0.05)`
        #    contributed <2.4% of total loss (~0.17 / 12.4), starving intra-clause position
        #    gradients while order-blind `h_glob` dominated early steps (`SwapΔPos` ~0.004).
        # 2) Method: Add an explicit differentiable SmoothL1 position boost (`loss_pos_l1 +
        #    1.5 * loss_pos_l2`, weighted by `cfg.w_unfold_pos`, strictly from frozen
        #    `god_unfolder_v4` with zero #076/#080 rules) so `HolographicSlotPoolerV3CUDA`
        #    receives balanced position gradients from Step 1.
        # 3) Caveats: SmoothL1 decays quadratically near zero error (`<0.04` at DoD `MAE<=0.025`),
        #    leaving global semantics undisturbed once positions converge.
        alpha_m = (bt.alpha_l1.float() > 0.5).float()
        beta_m = (bt.beta_l2.float() > 0.5).float()
        pos_l1_t = (
            F.smooth_l1_loss(
                unfold_out["pos_hat_l1"].float(), bt.pos_l1.float(), reduction="none", beta=0.05
            )
            * alpha_m
        ).sum() / alpha_m.sum().clamp(min=1.0)
        pos_l2_t = (
            F.smooth_l1_loss(
                unfold_out["pos_hat_l2"].float(), bt.pos_l2.float(), reduction="none", beta=0.05
            )
            * beta_m
        ).sum() / beta_m.sum().clamp(min=1.0)
        loss_unfold_pos = pos_l1_t + 1.5 * pos_l2_t

        # Track C: Frozen next-clause continuity
        if frozen_next_clause_head is not None and cfg.w_next > 0.0:
            loss_next, next_metrics = compute_frozen_next_clause_continuity_loss(
                z_pred=z_p,
                z_teacher=z_t,
                frozen_next_clause_head=frozen_next_clause_head,
                contiguous_pairs=contiguous_pairs,
                tau=cfg.next_tau,
                direction_margin=cfg.next_direction_margin,
            )
        else:
            loss_next = z_p.sum() * 0.0
            next_metrics = {
                "next_top1_acc": torch.tensor(0.0, device=device, dtype=torch.float32),
                "next_fwd_vs_rev_acc": torch.tensor(0.0, device=device, dtype=torch.float32),
            }

        # Track D: 32-D orthogonal vocal-cord character subspace
        ortho_loss = student.orthogonal_subspace_loss()
        loss_char_iso, iso_metrics = compute_token_subspace_vicreg_loss(
            h_sub, mask, ortho_loss=ortho_loss
        )
        if char_anchor_head is not None:
            loss_char_id, char_top1_acc = char_anchor_head.compute_loss_and_acc(
                h_sub, token_inputs, mask
            )
        else:
            loss_char_id = h_sub.float().sum() * 0.0
            char_top1_acc = torch.tensor(0.0, device=device, dtype=torch.float32)

        total_loss = (
            cfg.w_distill * loss_distill
            + cfg.w_rel * loss_rel
            + cfg.w_unfold_l1 * loss_unfold_l1
            + cfg.w_unfold_l2 * loss_unfold_l2
            + cfg.w_unfold_pos * loss_unfold_pos
            + cfg.w_next * loss_next
            + cfg.w_char_iso * loss_char_iso
            + cfg.w_char_id * loss_char_id
        ).float()

    metrics: Dict[str, torch.Tensor] = {
        "loss_total": total_loss.detach(),
        "loss_distill": loss_distill.detach(),
        "loss_rel": loss_rel.detach(),
        "loss_unfold_l1": loss_unfold_l1.detach(),
        "loss_unfold_l2": loss_unfold_l2.detach(),
        "loss_unfold_pos": loss_unfold_pos.detach(),
        "loss_next": loss_next.detach(),
        "loss_char_iso": loss_char_iso.detach(),
        "loss_char_id": loss_char_id.detach(),
        "loss_ortho": ortho_loss.detach(),
        "z_god_cos": cos_z_god.detach().mean(),
        "l1_gate_acc": torch.tensor(unfold_metrics["l1_gate_acc"], device=device, dtype=torch.float32),
        "l1_active_cos": torch.tensor(
            unfold_metrics["l1_active_cos"], device=device, dtype=torch.float32
        ),
        "l1_pos_mae": torch.tensor(unfold_metrics["l1_pos_mae"], device=device, dtype=torch.float32),
        "l2_gate_acc": torch.tensor(unfold_metrics["l2_gate_acc"], device=device, dtype=torch.float32),
        "l2_active_cos": torch.tensor(
            unfold_metrics["l2_active_cos"], device=device, dtype=torch.float32
        ),
        "l2_pos_mae": torch.tensor(unfold_metrics["l2_pos_mae"], device=device, dtype=torch.float32),
        "subspace_pc1_var_ratio": iso_metrics["subspace_pc1_var_ratio"].detach(),
        "subspace_participation_ratio": iso_metrics["subspace_participation_ratio"].detach(),
        "subspace_char_top1_acc": char_top1_acc.detach(),
        "next_top1_acc": next_metrics["next_top1_acc"].detach(),
        "next_fwd_vs_rev_acc": next_metrics["next_fwd_vs_rev_acc"].detach(),
    }
    return total_loss, metrics


def _encode_probe_text(tokenizer: Any, text: str, max_seq_len: int, device: torch.device) -> torch.Tensor:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=True)[:max_seq_len]
        except TypeError:
            ids = tokenizer.encode(text)[:max_seq_len]
        if not ids:
            ids = [int(getattr(tokenizer, "pad_token_id", 0))]
        return torch.tensor([ids], dtype=torch.long, device=device)

    encoded = tokenizer(
        [text],
        padding=False,
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    )
    return encoded["input_ids"].to(device=device, dtype=torch.long)


@torch.no_grad()
def compute_role_swap_unfold_metrics(
    student: nn.Module,
    frozen_god_unfolder: nn.Module,
    tokenizer: Any = None,
    role_swap_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    role_swap_token_pairs: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    device: Optional[torch.device] = None,
    max_seq_len: int = 64,
    gate_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Role-swap unfolding probe verifying non-commutative subject/object position inversion:
    for each pair `(A, B)`, runs `student` -> `frozen_god_unfolder` strictly in FP32 and
    measures `cos(z_A, z_B)` and `max |pos_hat_l2_A - pos_hat_l2_B|` over jointly active L2
    leaves (`(prob_A >= gate_threshold) & (prob_B >= gate_threshold)`, with union / top-4
    fallback when the intersection is empty).
    """
    dev = device if device is not None else next(student.parameters()).device
    was_student_training = student.training
    was_unfolder_training = frozen_god_unfolder.training
    student.eval()
    frozen_god_unfolder.eval()

    try:
        token_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        if role_swap_token_pairs is not None:
            for ta, tb in role_swap_token_pairs:
                ta_t = ta.to(device=dev, dtype=torch.long)
                tb_t = tb.to(device=dev, dtype=torch.long)
                if ta_t.ndim == 1:
                    ta_t = ta_t.unsqueeze(0)
                if tb_t.ndim == 1:
                    tb_t = tb_t.unsqueeze(0)
                token_pairs.append((ta_t, tb_t))
        elif tokenizer is not None:
            pairs = role_swap_pairs if role_swap_pairs is not None else DEFAULT_ROLE_SWAP_PAIRS
            for text_a, text_b in pairs:
                ta_t = _encode_probe_text(tokenizer, text_a, max_seq_len=max_seq_len, device=dev)
                tb_t = _encode_probe_text(tokenizer, text_b, max_seq_len=max_seq_len, device=dev)
                token_pairs.append((ta_t, tb_t))

        if not token_pairs:
            return {
                "role_swap_max_delta_pos": 0.0,
                "role_swap_peak_delta_pos": 0.0,
                "role_swap_z_cos": 0.0,
            }

        pair_max_deltas: List[float] = []
        pair_cos_list: List[float] = []

        with _fp32_autocast_off(dev.type):
            for tok_a, tok_b in token_pairs:
                z_a = student(tok_a).float()
                z_b = student(tok_b).float()
                cos_ab = float(F.cosine_similarity(z_a, z_b, dim=-1).mean().item())
                pair_cos_list.append(cos_ab)

                unf_a = frozen_god_unfolder(z_a)
                unf_b = frozen_god_unfolder(z_b)

                prob_a = torch.sigmoid(unf_a["gate_logits_l2"].float()).reshape(-1)
                prob_b = torch.sigmoid(unf_b["gate_logits_l2"].float()).reshape(-1)
                pos_a = unf_a["pos_hat_l2"].float().reshape(-1)
                pos_b = unf_b["pos_hat_l2"].float().reshape(-1)

                delta_pos = (pos_a - pos_b).abs()
                joint_mask = (prob_a >= gate_threshold) & (prob_b >= gate_threshold)
                if joint_mask.any():
                    sel_mask = joint_mask
                else:
                    union_mask = (prob_a >= gate_threshold) | (prob_b >= gate_threshold)
                    if union_mask.any():
                        sel_mask = union_mask
                    else:
                        k_top = min(4, int(prob_a.numel()))
                        top_idx = torch.topk(prob_a + prob_b, k=k_top).indices
                        sel_mask = torch.zeros_like(prob_a, dtype=torch.bool)
                        sel_mask[top_idx] = True

                pair_max_deltas.append(float(delta_pos[sel_mask].max().item()))

        return {
            "role_swap_max_delta_pos": float(sum(pair_max_deltas) / float(len(pair_max_deltas))),
            "role_swap_peak_delta_pos": float(max(pair_max_deltas)),
            "role_swap_z_cos": float(sum(pair_cos_list) / float(len(pair_cos_list))),
        }
    finally:
        if was_student_training:
            student.train()
        if was_unfolder_training:
            frozen_god_unfolder.train()


@torch.no_grad()
def evaluate_phase1_v3_health(
    student: nn.Module,
    token_inputs: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    z_god_teacher: torch.Tensor,
    bucket_targets: MuveraBucketTargets,
    frozen_god_unfolder: nn.Module,
    teacher_embs: Optional[Sequence[torch.Tensor]] = None,
    char_anchor_head: Optional[CharSubspaceAnchorHeadCUDA] = None,
    frozen_next_clause_head: Optional[nn.Module] = None,
    contiguous_pairs: Optional[torch.Tensor] = None,
    sonar_rel_boost: float = 1.5,
    tokenizer: Any = None,
    role_swap_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    role_swap_token_pairs: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Dict[str, float]:
    """
    Quantitative diagnostic probe for Phase 1 v3 Holographic Dual-Head Character Encoder.
    """
    was_student_training = student.training
    was_unfolder_training = frozen_god_unfolder.training
    student.eval()
    frozen_god_unfolder.eval()

    try:
        device = token_inputs.device
        explicit_mask = student._resolve_attention_mask(token_inputs, attention_mask)

        with _fp32_autocast_off(device.type):
            h_diff_max = float(
                (
                    student.encode_tokens(token_inputs, None)
                    - student.encode_tokens(token_inputs, explicit_mask)
                )
                .abs()
                .max()
                .item()
            )
            dual_auto = student.encode_dual(token_inputs, None)
            dual_explicit = student.encode_dual(token_inputs, explicit_mask)

            masked_vs_auto_mask_max_diff = float(
                max(
                    h_diff_max,
                    (dual_auto["z_god"] - dual_explicit["z_god"]).abs().max().item(),
                    (dual_auto["h_sub"] - dual_explicit["h_sub"]).abs().max().item(),
                )
            )
            del dual_auto

            z_pred = dual_explicit["z_god"].float()
            h_sub = dual_explicit["h_sub"].float()
            del dual_explicit

            z_t = z_god_teacher.detach().to(device=device, dtype=torch.float32)
            bt = _clone_bucket_targets_if_inference(bucket_targets, device=device)

            # 1. Teacher alignment cosine
            z_god_cos = float(F.cosine_similarity(z_pred, z_t, dim=-1).mean().item())

            # 2. Relational Spearman correlation against blended teacher matrix
            bsz = z_pred.size(0)
            if bsz >= 3:
                s_stu = compute_centered_cosine_matrix(z_pred)
                s_tea = _build_v3_target_similarity(
                    z_teacher=z_t,
                    teacher_embs=teacher_embs,
                    sonar_rel_boost=sonar_rel_boost,
                )
                off_diag = ~torch.eye(bsz, dtype=torch.bool, device=device)
                relational_spearman = _spearman_rank_corr(s_stu[off_diag], s_tea[off_diag])
            else:
                relational_spearman = 1.0

            # 3. Frozen zero-skip hierarchical unfolding metrics
            unfold_out = frozen_god_unfolder(z_pred)
            _, _, unfold_metrics = compute_hierarchical_unfold_loss(unfold_out, bt)

            # 4. 32-D character subspace isotropy & participation ratio
            valid_mask = explicit_mask > 0
            h_valid = h_sub[valid_mask].float()
            n_valid, d_sub = h_valid.shape
            if n_valid > 2:
                h_centered = h_valid - h_valid.mean(dim=0, keepdim=True)
                cov = torch.matmul(h_centered.t(), h_centered) / float(max(n_valid - 1, 1))
                eigvals = torch.linalg.eigvalsh(cov.to(dtype=torch.float32)).clamp(min=0.0)
                eig_sum = eigvals.sum().clamp(min=1e-12)
                subspace_pc1_var_ratio = float((eigvals[-1] / eig_sum).item())
                subspace_participation_ratio = float(
                    ((eig_sum**2) / eigvals.pow(2).sum().clamp(min=1e-12)).item()
                )
            else:
                subspace_pc1_var_ratio = 1.0 / float(max(d_sub, 1))
                subspace_participation_ratio = float(d_sub)

            # 5. Character identity top-1 accuracy from 32-D h_sub
            if char_anchor_head is not None and n_valid > 0:
                _, acc_char = char_anchor_head.compute_loss_and_acc(
                    h_sub, token_inputs, explicit_mask
                )
                subspace_char_top1_acc = float(acc_char.item())
            elif n_valid > 0:
                tokens_valid = token_inputs[valid_mask].long()
                unique_ids, inv_idx = torch.unique(tokens_valid, return_inverse=True)
                h_norm = F.normalize(h_valid, p=2, dim=-1)
                centroids = torch.zeros(
                    unique_ids.numel(), d_sub, device=h_valid.device, dtype=torch.float32
                )
                centroids.index_add_(0, inv_idx, h_norm)
                centroids = F.normalize(centroids, p=2, dim=-1)
                sims = torch.matmul(h_norm, centroids.t())
                preds = unique_ids[sims.argmax(dim=-1)]
                subspace_char_top1_acc = float((preds == tokens_valid).float().mean().item())
            else:
                subspace_char_top1_acc = 0.0

            # 6. Frozen next-clause continuity metrics
            _, next_metrics = compute_frozen_next_clause_continuity_loss(
                z_pred=z_pred,
                z_teacher=z_t,
                frozen_next_clause_head=frozen_next_clause_head,
                contiguous_pairs=contiguous_pairs,
            )

        health: Dict[str, float] = {
            "z_god_cos": z_god_cos,
            "relational_spearman": relational_spearman,
            "l1_gate_acc": float(unfold_metrics["l1_gate_acc"]),
            "l1_active_cos": float(unfold_metrics["l1_active_cos"]),
            "l1_pos_mae": float(unfold_metrics["l1_pos_mae"]),
            "l2_gate_acc": float(unfold_metrics["l2_gate_acc"]),
            "l2_active_cos": float(unfold_metrics["l2_active_cos"]),
            "l2_pos_mae": float(unfold_metrics["l2_pos_mae"]),
            "subspace_pc1_var_ratio": subspace_pc1_var_ratio,
            "subspace_participation_ratio": subspace_participation_ratio,
            "subspace_char_top1_acc": subspace_char_top1_acc,
            "masked_vs_auto_mask_max_diff": masked_vs_auto_mask_max_diff,
            "next_top1_acc": float(next_metrics["next_top1_acc"].item()),
            "next_fwd_vs_rev_acc": float(next_metrics["next_fwd_vs_rev_acc"].item()),
            "slot_fuse_scale": float(
                student.holo_pooler.slot_fuse_scale.detach().float().item()
            )
            if hasattr(student, "holo_pooler") and hasattr(student.holo_pooler, "slot_fuse_scale")
            else 0.0,
        }

        if tokenizer is not None or role_swap_token_pairs is not None:
            swap_metrics = compute_role_swap_unfold_metrics(
                student=student,
                frozen_god_unfolder=frozen_god_unfolder,
                tokenizer=tokenizer,
                role_swap_pairs=role_swap_pairs,
                role_swap_token_pairs=role_swap_token_pairs,
                device=device,
            )
            health.update(swap_metrics)

        return health
    finally:
        if was_student_training:
            student.train()
        if was_unfolder_training:
            frozen_god_unfolder.train()


__all__ = [
    "DEFAULT_ROLE_SWAP_PAIRS",
    "Phase1V3LossWeights",
    "CharSubspaceAnchorHeadCUDA",
    "compute_v3_relational_distill_loss",
    "compute_frozen_next_clause_continuity_loss",
    "compute_phase1_v3_distill_loss",
    "compute_role_swap_unfold_metrics",
    "evaluate_phase1_v3_health",
]
