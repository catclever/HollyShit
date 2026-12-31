#!/usr/bin/env python3
"""Corpus Callosum Manifold-Snap & Oracle Ceiling Diagnostic Probe (Task #136).

0-training, 0-CU local MPS/CUDA/CPU diagnostic probe reusing `#135` cached Right-Brain states
(`callosum_v0_states_cache.pt`) and trained Arm 1 Callosum checkpoints
(`callosum_full_u_indep4_{micro,macro}.pt`) over frozen `P1 v3` + frozen `v6.3 10k` +
frozen `#098 / v4.6` Left Brain.

Disentangles the `#135` keyword-soup root cause via 3 orthogonal diagnostic modules:
  - `C1` (Oracle GT Closed-Loop Ceiling):
      Feeds ground-truth `P1 v3` next-beat `z_god` into the exact closed-loop harness
      (`disable_pointer=True`, `pfx_ans` prefix write-back) in two variants:
        * `C1a_gt_full1024` (`coarse_proj_k=None`, `is_coarse_beat=False`)
        * `C1b_gt_coarse128` (`coarse_proj_k=128`, `is_coarse_beat=True`, exposing the
          `#135` `k=128` PCA truncation confounder)
  - `C3` (Off-Manifold Distance & Hubness Collapse Audit):
      Measures nearest-neighbor distance from held-out Val states (`Val GT`, `Arm 0`,
      `Arm 1`) strictly to the disjoint Train real-sentence bank (`train["micro"]["u_gt"]`
      and `train["macro"]["u_gt"]` — ZERO Val vectors in the bank) in both `principal_128`
      and `full_1024` spaces, alongside `#114`-style hubness collapse metrics.
  - `C2` (Closed-Loop Manifold-Snap Rollout, `coarse_proj_k=None`):
      Non-invasively wraps Arm 1 `CorpusCallosumReadoutV1` (`ManifoldSnapCallosumWrapper`)
      inside `attach_callosum_to_planner_ctx(..., disable_pointer=True)`:
        * `C2_NoTrunc`: Arm 1 without snapping, `coarse_proj_k=None`
        * `C2a_HardTrain1NN`: hard 1-NN snap (`tau=1.0`, `principal_128`) onto Train bank
        * `C2b_TurnAugTabu1NN`: hard 1-NN snap onto Train bank + current prompt micro-beats
          with per-turn tabu exclusion of already-spoken bank IDs (`chunk_bs=1`)
        * `C2c_SoftPull070`: unit-sphere SLERP (`tau=0.70`) toward Train bank 1-NN

Strict PyTorch MPS Safety (`#131`):
  - ZERO `.index_copy_` calls.
  - ZERO unconditional `non_blocking=True` calls.
  - All bank similarity matrix ops run in clean `float32`, chunked by `chunk_size=16384`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    build_or_load_callosum_state_cache,
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _inspect_flow_head_branches,
    _make_generator,
    _quantile,
    _safe_mean,
    resolve_s0_device,
)
from model.corpus_callosum_v1 import (
    CorpusCallosumReadoutV1,
    attach_callosum_to_planner_ctx,
)
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
    build_clause_intact_knowledge_pool,
    load_frozen_simplex_broca_v43,
    load_phase5_v6_planner,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _fmt_f3,
    _fmt_pct,
    compute_context_entity_recall,
    encode_raw_char_ids,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    pack_id_sequences,
    set_seed,
)
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
from training.train_phase5_v6_reasoning_cuda import (
    CURATED_BILINGUAL_SHOWCASE_PROMPTS,
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    attach_p4_pca_basis_if_present,
    attach_v46_cartridge_if_configured,
    decompose_target_into_macro_and_beats,
)


# ---------------------------------------------------------------------------
# Curated Ground-Truth Reference Answers for Bilingual Showcase Prompts (C1)
# ---------------------------------------------------------------------------

CURATED_SHOWCASE_REFERENCE_ANSWERS: Dict[str, List[str]] = {
    "zh_direct_qa": [
        "哈希表是一种通过散列函数将键映射到数组槽位的数据结构。",
        "在冲突较少的情况下，它的平均查找时间复杂度为O(1)。",
    ],
    "en_direct_qa": [
        "At standard atmospheric pressure, water boils at 100 degrees Celsius.",
        "This equals 212 degrees Fahrenheit.",
    ],
    "zh_logic_math": [
        "水池每小时净进水12减4等于8吨。",
        "48除以8等于6，因此装满需要6小时。",
    ],
    "zh_multihop_entity": [
        "节点Orion连向网关Lyra，而网关Lyra当前处于降级状态。",
        "因此节点Orion最终处于降级状态。",
    ],
    "en_multihop_entity": [
        "Service Atlas calls Broker Nova, which routes to Cache Helix.",
        "Because Cache Helix is throttled, the final status of Service Atlas is throttled.",
    ],
    "en_code_debug": [
        "The even numbers in nums are 2 and 4, and doubling them gives res = [4, 8].",
        "Therefore sum(res) is 12 because 4 + 8 = 12.",
    ],
}


# ---------------------------------------------------------------------------
# Module 1: Unit-Sphere SLERP & Disjoint Real-Sentence ManifoldSnapBank
# ---------------------------------------------------------------------------


def slerp_unit_sphere(
    u_src: torch.Tensor,
    u_dst: torch.Tensor,
    tau: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Exact spherical linear interpolation on $S^{D-1}$ returning L2-normalized float32 vectors.

    Handles near-parallel (`cos > 0.9999` -> normalized lerp) and antipodal (`cos < -0.9999` ->
    deterministic orthogonal great-circle rotation) edge cases without NaN/Inf.
    """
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
        tau_t = tau.to(device=u_s.device, dtype=torch.float32)
    while tau_t.ndim < u_s.ndim:
        tau_t = tau_t.unsqueeze(-1)

    dot = (u_s * u_d).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    near_parallel = dot > 0.9999
    near_antipodal = dot < -0.9999

    # General spherical interpolation
    theta = torch.acos(dot.clamp(-0.9999, 0.9999))
    sin_theta = torch.sin(theta).clamp(min=1e-6)
    w0 = torch.sin((1.0 - tau_t) * theta) / sin_theta
    w1 = torch.sin(tau_t * theta) / sin_theta
    out_general = F.normalize(w0 * u_s + w1 * u_d, p=2, dim=-1, eps=1e-6)

    # Near-parallel fallback: normalized lerp
    out_lerp = F.normalize((1.0 - tau_t) * u_s + tau_t * u_d, p=2, dim=-1, eps=1e-6)

    # Antipodal fallback: rotate along a deterministic orthogonal tangent axis by tau * pi
    rolled = torch.cat([-u_s[..., -1:], u_s[..., :-1]], dim=-1)
    orth = rolled - (rolled * u_s).sum(dim=-1, keepdim=True) * u_s
    orth_norm = orth.norm(p=2, dim=-1, keepdim=True)
    # Secondary axis in case rolled is parallel to u_s (e.g. uniform sign-alternating vector)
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
    out_anti = F.normalize(torch.cos(ang) * u_s + torch.sin(ang) * orth_hat, p=2, dim=-1, eps=1e-6)

    out = torch.where(near_parallel, out_lerp, torch.where(near_antipodal, out_anti, out_general))
    return F.normalize(out, p=2, dim=-1, eps=1e-6)


class ManifoldSnapBank:
    """Disjoint real-sentence unit-sphere bank supporting chunked 1-NN in Principal-128 or Full-1024."""

    def __init__(
        self,
        u_bank_full: torch.Tensor,
        principal_basis: torch.Tensor,
        device: Optional[torch.device] = None,
    ) -> None:
        if u_bank_full.ndim != 2 or u_bank_full.size(0) == 0:
            raise ValueError(
                f"Expected u_bank_full with shape (N>0, D), got {tuple(u_bank_full.shape)}"
            )
        if principal_basis.ndim != 2 or principal_basis.size(0) != u_bank_full.size(1):
            raise ValueError(
                f"principal_basis shape {tuple(principal_basis.shape)} incompatible with "
                f"u_bank_full dim {u_bank_full.size(1)}"
            )

        self.device = torch.device(device) if device is not None else u_bank_full.device
        self.u_bank_full = F.normalize(
            u_bank_full.detach().to(device=self.device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-6,
        ).contiguous()
        self.principal_basis = principal_basis.detach().to(
            device=self.device, dtype=torch.float32
        ).contiguous()
        self.q_bank_128 = F.normalize(
            torch.matmul(self.u_bank_full, self.principal_basis),
            p=2,
            dim=-1,
            eps=1e-6,
        ).contiguous()
        self.n_bank = int(self.u_bank_full.size(0))
        self.d_z = int(self.u_bank_full.size(1))
        self.principal_rank = int(self.principal_basis.size(1))

    def _build_tabu_mask(
        self,
        tabu_ids: Optional[Union[Iterable[int], torch.Tensor]],
        total_n: int,
    ) -> Optional[torch.Tensor]:
        if tabu_ids is None:
            return None
        if isinstance(tabu_ids, torch.Tensor):
            ids_list = [int(x) for x in tabu_ids.detach().cpu().reshape(-1).tolist()]
        else:
            ids_list = [int(x) for x in tabu_ids]
        valid_ids = [i for i in ids_list if 0 <= i < total_n]
        if not valid_ids:
            return None
        mask = torch.zeros((total_n,), device=self.device, dtype=torch.bool)
        idx_t = torch.tensor(sorted(set(valid_ids)), device=self.device, dtype=torch.long)
        mask[idx_t] = True
        return mask

    @torch.no_grad()
    def query_1nn(
        self,
        u_query: torch.Tensor,
        space: str = "principal_128",
        extra_u_full: Optional[torch.Tensor] = None,
        tabu_ids: Optional[Union[Iterable[int], torch.Tensor]] = None,
        chunk_size: int = 16384,
    ) -> Dict[str, torch.Tensor]:
        """Find exact 1-NN in `space` (`'principal_128'` or `'full_1024'`) with optional prompt bank & tabu."""
        space_s = str(space).strip().lower()
        if space_s not in ("principal_128", "full_1024"):
            raise ValueError(f"Unsupported space={space!r}; expected 'principal_128' or 'full_1024'")
        if u_query.ndim not in (2, 3) or u_query.size(-1) != self.d_z:
            raise ValueError(
                f"Expected u_query of shape (B, {self.d_z}) or (B, K, {self.d_z}), "
                f"got {tuple(u_query.shape)}"
            )

        orig_device = u_query.device
        orig_lead_shape = u_query.shape[:-1]
        u_q_full = F.normalize(
            u_query.detach().to(device=self.device, dtype=torch.float32).reshape(-1, self.d_z),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        q_q_128 = F.normalize(
            torch.matmul(u_q_full, self.principal_basis),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        n_q = int(u_q_full.size(0))

        # Optional per-turn prompt micro-beats appended at indices [N, N + M_extra)
        extra_u_norm: Optional[torch.Tensor] = None
        extra_q_128: Optional[torch.Tensor] = None
        extra_valid_mask: Optional[torch.Tensor] = None
        m_extra = 0
        if extra_u_full is not None and extra_u_full.numel() > 0:
            ex_raw = extra_u_full.detach().to(device=self.device, dtype=torch.float32).reshape(
                -1, self.d_z
            )
            m_extra = int(ex_raw.size(0))
            extra_valid_mask = ex_raw.norm(p=2, dim=-1) > 1e-4
            extra_u_norm = torch.where(
                extra_valid_mask.unsqueeze(-1),
                F.normalize(ex_raw, p=2, dim=-1, eps=1e-6),
                torch.zeros_like(ex_raw),
            )
            extra_q_128 = torch.where(
                extra_valid_mask.unsqueeze(-1),
                F.normalize(torch.matmul(extra_u_norm, self.principal_basis), p=2, dim=-1, eps=1e-6),
                torch.zeros((m_extra, self.principal_rank), device=self.device, dtype=torch.float32),
            )

        total_n = self.n_bank + m_extra
        valid_total_mask = torch.ones((total_n,), device=self.device, dtype=torch.bool)
        if extra_valid_mask is not None:
            valid_total_mask[self.n_bank :] = extra_valid_mask

        tabu_mask = self._build_tabu_mask(tabu_ids, total_n=total_n)
        # Graceful fallback if tabu masks every single valid candidate
        if tabu_mask is not None and not bool((valid_total_mask & (~tabu_mask)).any().item()):
            tabu_mask = None

        use_128 = space_s == "principal_128"
        q_mat = q_q_128 if use_128 else u_q_full
        base_mat = self.q_bank_128 if use_128 else self.u_bank_full
        step = max(1, int(chunk_size))

        best_sim = torch.full((n_q,), -float("inf"), device=self.device, dtype=torch.float32)
        best_idx = torch.zeros((n_q,), device=self.device, dtype=torch.long)

        for st in range(0, self.n_bank, step):
            ed = min(st + step, self.n_bank)
            sims = torch.matmul(q_mat, base_mat[st:ed].T)
            if tabu_mask is not None:
                c_tabu = tabu_mask[st:ed]
                if bool(c_tabu.any().item()):
                    sims = sims.masked_fill(c_tabu.unsqueeze(0), -1e9)
            c_max, c_arg = sims.max(dim=-1)
            improve = c_max > best_sim
            best_sim = torch.where(improve, c_max, best_sim)
            best_idx = torch.where(improve, c_arg + st, best_idx)

        if extra_u_norm is not None and extra_q_128 is not None and m_extra > 0:
            ex_mat = extra_q_128 if use_128 else extra_u_norm
            sims_ex = torch.matmul(q_mat, ex_mat.T)
            ex_invalid = ~extra_valid_mask if extra_valid_mask is not None else torch.zeros(
                (m_extra,), device=self.device, dtype=torch.bool
            )
            if tabu_mask is not None:
                ex_invalid = ex_invalid | tabu_mask[self.n_bank :]
            if bool(ex_invalid.any().item()):
                sims_ex = sims_ex.masked_fill(ex_invalid.unsqueeze(0), -1e9)
            e_max, e_arg = sims_ex.max(dim=-1)
            improve_ex = e_max > best_sim
            best_sim = torch.where(improve_ex, e_max, best_sim)
            best_idx = torch.where(improve_ex, e_arg + self.n_bank, best_idx)

        if extra_u_norm is not None and extra_q_128 is not None and m_extra > 0:
            is_extra = best_idx >= self.n_bank
            base_idx_c = best_idx.clamp(0, self.n_bank - 1)
            ex_idx_c = (best_idx - self.n_bank).clamp(0, m_extra - 1)
            u_nn_full = torch.where(
                is_extra.unsqueeze(-1),
                extra_u_norm[ex_idx_c],
                self.u_bank_full[base_idx_c],
            )
            q_nn_128 = torch.where(
                is_extra.unsqueeze(-1),
                extra_q_128[ex_idx_c],
                self.q_bank_128[base_idx_c],
            )
        else:
            is_extra = torch.zeros((n_q,), device=self.device, dtype=torch.bool)
            u_nn_full = self.u_bank_full[best_idx]
            q_nn_128 = self.q_bank_128[best_idx]

        nn_cos_1024 = (u_q_full * u_nn_full).sum(dim=-1)
        nn_cos_128 = (q_q_128 * q_nn_128).sum(dim=-1)
        nn_cos_query = nn_cos_128 if use_128 else nn_cos_1024

        return {
            "u_nn_full": u_nn_full.view(*orig_lead_shape, self.d_z).to(orig_device),
            "nn_idx": best_idx.view(*orig_lead_shape).to(orig_device),
            "nn_cos_query": nn_cos_query.view(*orig_lead_shape).to(orig_device),
            "nn_cos_1024": nn_cos_1024.view(*orig_lead_shape).to(orig_device),
            "nn_cos_128": nn_cos_128.view(*orig_lead_shape).to(orig_device),
            "is_extra": is_extra.view(*orig_lead_shape).to(orig_device),
        }


# ---------------------------------------------------------------------------
# Module 2: C3 Off-Manifold Distance & Hubness Collapse Audit
# ---------------------------------------------------------------------------


def compute_hubness_metrics(nn_indices: Union[torch.Tensor, Sequence[int]]) -> Dict[str, Any]:
    """Compute `#114` hubness / collapse metrics from 1-NN bank indices."""
    if isinstance(nn_indices, torch.Tensor):
        ids = [int(x) for x in nn_indices.detach().cpu().reshape(-1).tolist()]
    else:
        ids = [int(x) for x in nn_indices]
    n_val = len(ids)
    if n_val == 0:
        return {
            "n_queries": 0,
            "unique_bank_ids": 0,
            "unique_ratio": 0.0,
            "top1_hub_share": 0.0,
            "top10_hub_share": 0.0,
            "retrieval_entropy": 0.0,
            "normalized_entropy": 0.0,
            "top5_hub_counts": [],
        }

    counts = Counter(ids)
    ranked = counts.most_common()
    unique_ids = len(ranked)
    top1_share = float(ranked[0][1]) / float(n_val)
    top10_share = float(sum(c for _, c in ranked[:10])) / float(n_val)

    entropy = 0.0
    for _, c in ranked:
        p = float(c) / float(n_val)
        if p > 0.0:
            entropy -= p * math.log(p)
    norm_ent = entropy / math.log(float(max(unique_ids, 2))) if unique_ids > 1 else 0.0

    return {
        "n_queries": int(n_val),
        "unique_bank_ids": int(unique_ids),
        "unique_ratio": float(unique_ids) / float(n_val),
        "top1_hub_share": top1_share,
        "top10_hub_share": top10_share,
        "retrieval_entropy": float(entropy),
        "normalized_entropy": float(norm_ent),
        "top5_hub_counts": [[int(idx), int(cnt)] for idx, cnt in ranked[:5]],
    }


def _summarize_dist(vals_t: torch.Tensor) -> Dict[str, float]:
    vals = [float(x) for x in vals_t.detach().cpu().reshape(-1).tolist()]
    return {
        "mean": _safe_mean(vals),
        "p10": _quantile(vals, 0.10),
        "p50": _quantile(vals, 0.50),
        "p90": _quantile(vals, 0.90),
    }


@torch.no_grad()
def _collect_head_val_branches(
    head: nn.Module,
    val_bucket: Dict[str, torch.Tensor],
    whitener: Any,
    device: torch.device,
    flow_steps: int = 8,
    batch_size: int = 256,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run legacy or Callosum head on cached Val states, returning `(u_bk, energy_scores)` on CPU."""
    head.eval()
    n_total = int(val_bucket["cond"].size(0))
    gen = _make_generator(device, int(seed) + 13611)
    is_callosum = isinstance(head, CorpusCallosumReadoutV1)

    u_bk_parts: List[torch.Tensor] = []
    sc_parts: List[torch.Tensor] = []
    step = max(1, int(batch_size))

    for st in range(0, n_total, step):
        ed = min(st + step, n_total)
        cond_b = val_bucket["cond"][st:ed].to(device=device, dtype=torch.float32)
        u_prev_raw = val_bucket["u_prev"][st:ed].to(device=device, dtype=torch.float32)
        has_prev_b = val_bucket["has_prev"][st:ed].bool().to(device=device)
        u_prev_b = torch.where(has_prev_b.unsqueeze(-1), u_prev_raw, torch.zeros_like(u_prev_raw))
        u_macro_b = val_bucket["u_macro"][st:ed].to(device=device, dtype=torch.float32)

        if is_callosum:
            br = head.inspect_branches(
                cond=cond_b,
                whitener=whitener,
                u_prev=u_prev_b,
                u_macro=u_macro_b,
                steps=int(flow_steps),
                deterministic=False,
                generator=gen,
            )
        else:
            br = _inspect_flow_head_branches(
                head=head,
                cond=cond_b,
                whitener=whitener,
                u_prev=u_prev_b,
                u_macro=u_macro_b,
                steps=int(flow_steps),
                generator=gen,
            )
        u_bk_parts.append(br["u_bk"].detach().cpu().float())
        sc_parts.append(br["energy_scores"].detach().cpu().float())

    u_bk = F.normalize(torch.cat(u_bk_parts, dim=0), p=2, dim=-1, eps=1e-6)
    e_sc = torch.cat(sc_parts, dim=0)
    return u_bk, e_sc


@torch.no_grad()
def audit_source_against_bank(
    u_bk: torch.Tensor,
    energy_scores: Optional[torch.Tensor],
    u_gt: torch.Tensor,
    u_prev: Optional[torch.Tensor],
    has_prev: Optional[torch.Tensor],
    bank: ManifoldSnapBank,
    query_spaces: Sequence[str] = ("principal_128", "full_1024"),
    is_gt_source: bool = False,
    batch_size: int = 256,
    chunk_size: int = 16384,
) -> Dict[str, Dict[str, Any]]:
    """Audit one query source `(N, K, D)` (or `(N, D)`) against a disjoint `ManifoldSnapBank`."""
    if u_bk.ndim == 2:
        u_bk = u_bk.unsqueeze(1)
    u_bk_cpu = F.normalize(u_bk.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_gt_cpu = F.normalize(u_gt.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    n_items, k_modes, d_z = u_bk_cpu.shape

    if energy_scores is not None:
        top1_idx = energy_scores.detach().cpu().float().argmax(dim=-1)
    else:
        top1_idx = torch.zeros((n_items,), dtype=torch.long)
    rows = torch.arange(n_items)
    u_top1_cpu = u_bk_cpu[rows, top1_idx]  # (N, D)

    pb_cpu = bank.principal_basis.detach().cpu().float()
    q_gt_128 = F.normalize(torch.matmul(u_gt_cpu, pb_cpu), p=2, dim=-1, eps=1e-6)
    q_top1_128 = F.normalize(torch.matmul(u_top1_cpu, pb_cpu), p=2, dim=-1, eps=1e-6)

    has_prev_valid = torch.zeros((n_items,), dtype=torch.bool)
    u_prev_unit = torch.zeros_like(u_gt_cpu)
    if u_prev is not None and has_prev is not None:
        u_prev_f = u_prev.detach().cpu().float()
        has_prev_valid = has_prev.detach().cpu().bool() & (u_prev_f.norm(p=2, dim=-1) > 1e-4)
        u_prev_unit = torch.where(
            has_prev_valid.unsqueeze(-1),
            F.normalize(u_prev_f, p=2, dim=-1, eps=1e-6),
            torch.zeros_like(u_prev_f),
        )

    out_by_space: Dict[str, Dict[str, Any]] = {}
    step = max(1, int(batch_size))

    for sp in query_spaces:
        nn_u_parts: List[torch.Tensor] = []
        nn_idx_parts: List[torch.Tensor] = []
        cos128_parts: List[torch.Tensor] = []
        cos1024_parts: List[torch.Tensor] = []

        for st in range(0, n_items, step):
            ed = min(st + step, n_items)
            q_chunk = u_bk_cpu[st:ed].to(device=bank.device, dtype=torch.float32)
            res = bank.query_1nn(q_chunk, space=sp, chunk_size=chunk_size)
            nn_u_parts.append(res["u_nn_full"].detach().cpu().float())
            nn_idx_parts.append(res["nn_idx"].detach().cpu().long())
            cos128_parts.append(res["nn_cos_128"].detach().cpu().float())
            cos1024_parts.append(res["nn_cos_1024"].detach().cpu().float())

        u_snap_bk = F.normalize(torch.cat(nn_u_parts, dim=0), p=2, dim=-1, eps=1e-6)  # (N, K, D)
        nn_idx_bk = torch.cat(nn_idx_parts, dim=0)  # (N, K)
        nn_cos128_bk = torch.cat(cos128_parts, dim=0)  # (N, K)
        nn_cos1024_bk = torch.cat(cos1024_parts, dim=0)  # (N, K)

        u_snap_top1 = u_snap_bk[rows, top1_idx]  # (N, D)
        nn_idx_top1 = nn_idx_bk[rows, top1_idx]  # (N,)
        nn_cos128_top1 = nn_cos128_bk[rows, top1_idx]  # (N,)
        nn_cos1024_top1 = nn_cos1024_bk[rows, top1_idx]  # (N,)

        hub_metrics = compute_hubness_metrics(nn_idx_top1)
        entry: Dict[str, Any] = {
            "query_space": sp,
            "n_val": int(n_items),
            "n_bank": int(bank.n_bank),
            "nn_cos_128": _summarize_dist(nn_cos128_top1),
            "nn_cos_1024": _summarize_dist(nn_cos1024_top1),
            **hub_metrics,
        }

        if not is_gt_source:
            q_snap_top1_128 = F.normalize(torch.matmul(u_snap_top1, pb_cpu), p=2, dim=-1, eps=1e-6)
            top1_wht_raw = float((u_top1_cpu * u_gt_cpu).sum(dim=-1).mean().item())
            top1_wht_snapped = float((u_snap_top1 * u_gt_cpu).sum(dim=-1).mean().item())
            top1_cos128_raw = float((q_top1_128 * q_gt_128).sum(dim=-1).mean().item())
            top1_cos128_snapped = float((q_snap_top1_128 * q_gt_128).sum(dim=-1).mean().item())

            cos_bk_raw_gt = (u_bk_cpu * u_gt_cpu.unsqueeze(1)).sum(dim=-1)
            cos_bk_snap_gt = (u_snap_bk * u_gt_cpu.unsqueeze(1)).sum(dim=-1)
            oracle_bo4_wht_raw = float(cos_bk_raw_gt.max(dim=-1).values.mean().item())
            oracle_bo4_wht_snapped = float(cos_bk_snap_gt.max(dim=-1).values.mean().item())

            raw_pair_cos = 1.0
            snap_pair_cos = 1.0
            if k_modes >= 2:
                tri = torch.triu(torch.ones((k_modes, k_modes), dtype=torch.bool), diagonal=1)
                sim_raw = torch.bmm(u_bk_cpu, u_bk_cpu.transpose(1, 2))
                sim_snap = torch.bmm(u_snap_bk, u_snap_bk.transpose(1, 2))
                raw_pair_cos = float(sim_raw[:, tri].mean().item())
                snap_pair_cos = float(sim_snap[:, tri].mean().item())

            if bool(has_prev_valid.any().item()):
                c_raw_prev = (u_top1_cpu[has_prev_valid] * u_prev_unit[has_prev_valid]).sum(dim=-1)
                c_raw_gt = (u_top1_cpu[has_prev_valid] * u_gt_cpu[has_prev_valid]).sum(dim=-1)
                raw_copy_prev_trap = float((c_raw_prev > c_raw_gt).float().mean().item())

                c_snap_prev = (u_snap_top1[has_prev_valid] * u_prev_unit[has_prev_valid]).sum(dim=-1)
                c_snap_gt = (u_snap_top1[has_prev_valid] * u_gt_cpu[has_prev_valid]).sum(dim=-1)
                snap_copy_prev_trap = float((c_snap_prev > c_snap_gt).float().mean().item())
            else:
                raw_copy_prev_trap = 0.0
                snap_copy_prev_trap = 0.0

            entry.update(
                {
                    "top1_wht_raw": top1_wht_raw,
                    "top1_wht_snapped": top1_wht_snapped,
                    "top1_cos128_raw": top1_cos128_raw,
                    "top1_cos128_snapped": top1_cos128_snapped,
                    "oracle_bo4_wht_raw": oracle_bo4_wht_raw,
                    "oracle_bo4_wht_snapped": oracle_bo4_wht_snapped,
                    "raw_pair_cos": raw_pair_cos,
                    "snap_pair_cos": snap_pair_cos,
                    "raw_copy_prev_trap": raw_copy_prev_trap,
                    "snap_copy_prev_trap": snap_copy_prev_trap,
                }
            )
        out_by_space[sp] = entry

    return out_by_space


@torch.no_grad()
def audit_off_manifold_and_hubness(
    train_bucket: Dict[str, torch.Tensor],
    val_bucket: Dict[str, torch.Tensor],
    whitener: Any,
    arm0_head: nn.Module,
    arm1_head: CorpusCallosumReadoutV1,
    device: torch.device,
    flow_steps: int = 8,
    batch_size: int = 256,
    chunk_size: int = 16384,
    seed: int = 42,
) -> Tuple[Dict[str, Any], ManifoldSnapBank]:
    """Run C3 off-manifold distance & `#114` hubness collapse audit on one level (`micro` or `macro`).

    Returns `(audit_dict, train_bank)` so the disjoint Train `ManifoldSnapBank` can be reused by C2.
    """
    bank = ManifoldSnapBank(
        u_bank_full=train_bucket["u_gt"],
        principal_basis=whitener.principal_basis,
        device=device,
    )
    u_gt_val = val_bucket["u_gt"]
    u_prev_val = val_bucket.get("u_prev")
    has_prev_val = val_bucket.get("has_prev")

    # 1. Val GT (in-manifold real-sentence ceiling)
    gt_audit = audit_source_against_bank(
        u_bk=u_gt_val,
        energy_scores=None,
        u_gt=u_gt_val,
        u_prev=u_prev_val,
        has_prev=has_prev_val,
        bank=bank,
        is_gt_source=True,
        batch_size=batch_size,
        chunk_size=chunk_size,
    )

    # 2. Arm 0 (frozen legacy v6.3 flow head)
    u_bk_a0, sc_a0 = _collect_head_val_branches(
        head=arm0_head,
        val_bucket=val_bucket,
        whitener=whitener,
        device=device,
        flow_steps=flow_steps,
        batch_size=batch_size,
        seed=seed,
    )
    arm0_audit = audit_source_against_bank(
        u_bk=u_bk_a0,
        energy_scores=sc_a0,
        u_gt=u_gt_val,
        u_prev=u_prev_val,
        has_prev=has_prev_val,
        bank=bank,
        is_gt_source=False,
        batch_size=batch_size,
        chunk_size=chunk_size,
    )

    # 3. Arm 1 (trained Callosum full_u_indep4 head)
    u_bk_a1, sc_a1 = _collect_head_val_branches(
        head=arm1_head,
        val_bucket=val_bucket,
        whitener=whitener,
        device=device,
        flow_steps=flow_steps,
        batch_size=batch_size,
        seed=seed + 13,
    )
    arm1_audit = audit_source_against_bank(
        u_bk=u_bk_a1,
        energy_scores=sc_a1,
        u_gt=u_gt_val,
        u_prev=u_prev_val,
        has_prev=has_prev_val,
        bank=bank,
        is_gt_source=False,
        batch_size=batch_size,
        chunk_size=chunk_size,
    )

    result = {
        "n_train_bank": int(bank.n_bank),
        "n_val_queries": int(u_gt_val.size(0)),
        "sources": {
            "val_gt": gt_audit,
            "arm0_legacy_v63": arm0_audit,
            "arm1_callosum_full_u": arm1_audit,
        },
    }
    return result, bank


# ---------------------------------------------------------------------------
# Module 3: C1 Oracle GT Closed-Loop Ceiling (C1a Full-1024 & C1b Coarse-128)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _encode_single_text_zgod(
    text: str,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    max_len: int,
    pad_id: int,
    unk_id: int,
) -> torch.Tensor:
    ids = tokenizer.encode(text or "", add_special_tokens=False)[:max_len] or [unk_id]
    ids_t = torch.tensor([ids], device=device, dtype=torch.long)
    mask_t = (ids_t != pad_id).float()
    return encoder.encode_dual(ids_t, attention_mask=mask_t, return_hidden=False)["z_god"].float()


@torch.no_grad()
def _decode_oracle_gt_items(
    items: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    eval_args: argparse.Namespace,
    device: torch.device,
    coarse_proj_k: Optional[int],
    seed_offset: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Decode ground-truth `P1 v3` beats sequentially with `pfx_ans` write-back (`disable_pointer=True`)."""
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    use_bil = bool(planner.use_bilingual_chunker)
    max_chunk_tokens = int(planner.max_en_chunk_tokens) if use_bil else 12
    max_sent_tokens = max(max_chunk_tokens * 2, 96)
    max_ctx_len = int(eval_args.max_ctx_len)
    max_active_len = int(eval_args.max_active_len)
    max_sentences = int(eval_args.max_sentences)
    max_beats_per_sent = int(eval_args.max_beats_per_sent)
    max_sent_chars = int(eval_args.max_sent_chars)
    k_simplex_candidates = max(1, int(eval_args.k_simplex_rerank))

    v46_model: Optional[Any] = left_bundle.get("v46_model")
    broca: SimplexFlowBrocaV43 = (
        left_bundle["broca"]
        if ("broca" in left_bundle and left_bundle["broca"] is not None)
        else v46_model.base
    )
    len_pred: Optional[AnchorV4ChunkLengthPredictor] = left_bundle.get("length_predictor")
    lb_cfg: Dict[str, Any] = left_bundle.get("config", {})
    warm_start_t = float(lb_cfg.get("warm_start_t", 0.35))
    num_rounds = int(lb_cfg.get("num_rounds", 4))
    ode_steps_per_round = int(lb_cfg.get("ode_steps_per_round", 6))
    eff_max_canvas_len = int(lb_cfg.get("max_canvas_len", 16))
    eff_max_canvas_len_en = int(lb_cfg.get("max_canvas_len_en", 20))
    eff_canvas_margin = int(lb_cfg.get("canvas_margin", 4))
    eff_whole_word_lock = bool(lb_cfg.get("whole_word_lock", False))
    eff_en_lex_weight = float(lb_cfg.get("en_lexicon_penalty_weight", 0.0))
    eff_pca_basis = left_bundle.get("pca")
    eff_v46_zh_k128_mode = str(left_bundle.get("v46_zh_k128_mode", "exact")).lower()
    eff_v46_prior_weight = float(
        left_bundle.get("v46_prior_weight", lb_cfg.get("v46_prior_weight", 0.1))
    )
    eff_v46_gate_threshold = float(
        left_bundle.get("v46_gate_threshold", lb_cfg.get("v46_gate_threshold", 0.5))
    )

    sel_top_m = 8 if planner.is_r2 else 6
    sel_min_prob = 0.02 if planner.is_r2 else 0.04

    decoded_rows: List[Dict[str, Any]] = []
    nat_texts: List[str] = []
    ref_texts: List[str] = []
    prompt_texts_all: List[str] = []
    all_rt_cos: List[float] = []
    all_rt_cos_vs_full: List[float] = []
    utf8_ok = 0

    for item_idx, item in enumerate(items):
        prompt_txt = str(item["prompt"])
        ans_sents = [str(s).strip() for s in item["ans_sents"] if str(s).strip()]
        ref_full_txt = " ".join(ans_sents).strip()
        prompt_texts_all.append(prompt_txt)
        ref_texts.append(ref_full_txt)

        # Build immutable FrozenKnowledgePool from prompt (mirrors rollout_reasoning_closed_loop)
        if planner.uses_clause_intact_pool:
            eff_span_tokens = 40 if use_bil else 28
            frozen_pool = build_clause_intact_knowledge_pool(
                prompt_texts=[prompt_txt],
                external_knowledge_texts=None,
                encoder=encoder,
                tokenizer=tokenizer,
                whitener=planner.whitener,
                device=device,
                max_span_tokens=eff_span_tokens,
                pad_token_id=pad_id,
                source_tag="turn_start_frozen",
                use_bilingual_chunker=use_bil,
            )
        else:
            frozen_pool = FrozenKnowledgePool.build_from_turn_inputs(
                prompt_texts=[prompt_txt],
                external_knowledge_texts=None,
                encoder=encoder,
                tokenizer=tokenizer,
                whitener=planner.whitener,
                device=device,
                max_span_tokens=16,
                pad_token_id=pad_id,
                source_tag="turn_start_frozen",
            )

        # Decompose GT reference sentences into (macro_text, [beat_texts])
        ans_window: List[Tuple[str, List[str]]] = []
        for s_txt in ans_sents:
            dec = decompose_target_into_macro_and_beats(
                s_txt,
                tokenizer,
                max_sent_chars=max_sent_chars,
                max_beats_per_sent=max_beats_per_sent,
                target_chunk_tokens=10,
                max_chunk_tokens=max_chunk_tokens,
                use_bilingual_chunker=use_bil,
            )
            ans_window.extend(dec)
        if not ans_window:
            ans_window = [(ref_full_txt or "。", [ref_full_txt or "。"])]
        ans_window = ans_window[:max_sentences]

        spoken_beats: List[str] = []
        item_rt_vals: List[float] = []
        item_rt_full_vals: List[float] = []
        beat_step_global = 0

        for s_idx, (m_txt, beats) in enumerate(ans_window):
            z_mac_raw = _encode_single_text_zgod(
                m_txt, encoder, tokenizer, device, max_sent_tokens, pad_id, unk_id
            )
            z_mac_wht = planner.whitener.whiten(z_mac_raw)

            for b_k, b_txt in enumerate(beats[:max_beats_per_sent]):
                z_beat_raw_full = _encode_single_text_zgod(
                    b_txt, encoder, tokenizer, device, max_chunk_tokens, pad_id, unk_id
                )
                z_beat_wht_full = planner.whitener.whiten(z_beat_raw_full)

                is_coarse = False
                if (
                    coarse_proj_k is not None
                    and int(coarse_proj_k) > 0
                    and eff_pca_basis is not None
                    and hasattr(eff_pca_basis, "truncate_and_lift")
                ):
                    k_proj = min(int(coarse_proj_k), int(planner.d_z))
                    z_chunk_raw, z_chunk_wht, _ = eff_pca_basis.truncate_and_lift(
                        z_beat_wht_full, k_proj, planner.whitener
                    )
                    is_coarse = True
                else:
                    z_chunk_raw = z_beat_raw_full
                    z_chunk_wht = z_beat_wht_full

                # Select active knowledge pool spans (disable_pointer=True -> ptr_u_copy=None)
                z_macro_sel_eff, z_chunk_sel_eff = planner._apply_selector_query_adapter(
                    z_mac_wht, z_chunk_wht, h_micro=None, r_prompt=None
                )
                a_tokens, a_ids, a_mask, _ = planner.knowledge_selector.select_and_pack(
                    z_macro_sel_eff,
                    z_chunk_sel_eff,
                    frozen_pool,
                    max_active_len=max_active_len,
                    top_m_spans=sel_top_m,
                    min_span_prob=sel_min_prob,
                    pad_token_id=pad_id,
                )

                # Closed-loop prefix write-back using previously decoded beats
                pfx_str = (prompt_txt or "") + "".join(spoken_beats)
                p_ids = tokenizer.encode(pfx_str, add_special_tokens=False)[-max_ctx_len:]
                if not p_ids:
                    p_ids = [unk_id]
                pfx_ids = torch.tensor([p_ids], device=device, dtype=torch.long)
                pfx_mask = pfx_ids != pad_id
                ctx_tokens = encoder.encode_tokens(pfx_ids, attention_mask=pfx_mask.float()).float()

                has_macro_t = torch.ones((1,), device=device, dtype=torch.float32)
                broca_b_idx = torch.tensor(
                    [min(b_k, int(broca.max_beats) - 1)], device=device, dtype=torch.long
                )
                step_seed = int(eval_args.seed) + int(seed_offset) + item_idx * 1009 + beat_step_global * 97

                if v46_model is not None:
                    coarse_b = torch.tensor([is_coarse], device=device, dtype=torch.bool)
                    zh_k128_force_exact = (
                        eff_v46_zh_k128_mode == "exact"
                        and (coarse_proj_k is None or int(coarse_proj_k) >= 128)
                    )
                    if zh_k128_force_exact and is_coarse:
                        if getattr(v46_model, "en_available", False):
                            routed_en = v46_model.gate.route(
                                z_chunk_wht, z_mac_wht, threshold=eff_v46_gate_threshold
                            ).to(device=device, dtype=torch.bool)
                        else:
                            routed_en = torch.zeros((1,), device=device, dtype=torch.bool)
                        k_mode_t = (coarse_b & routed_en).long()
                    else:
                        k_mode_t = coarse_b.long()

                    dec_out = v46_model.sample_beats(
                        z_chunk_raw=z_chunk_raw,
                        z_chunk_wht=z_chunk_wht,
                        encoder=encoder,
                        k_mode=k_mode_t,
                        is_en=None,
                        z_macro_wht=z_mac_wht,
                        has_macro=has_macro_t,
                        beat_idx=broca_b_idx,
                        ctx_tokens=ctx_tokens,
                        ctx_mask=pfx_mask,
                        a_tokens=a_tokens,
                        a_ids=a_ids,
                        a_mask=a_mask,
                        k_candidates=k_simplex_candidates,
                        num_rounds=num_rounds,
                        ode_steps_per_round=ode_steps_per_round,
                        warm_start_t=warm_start_t,
                        revision_enabled=True,
                        use_utf8_viterbi=True,
                        canvas_margin=eff_canvas_margin,
                        max_canvas_len_zh=eff_max_canvas_len,
                        max_canvas_len_en=eff_max_canvas_len_en,
                        seed=step_seed,
                        prior_weight=eff_v46_prior_weight,
                        gate_threshold=eff_v46_gate_threshold,
                    )
                    dec_txt = str(dec_out["gen_text"][0])
                else:
                    dec_out = sample_simplex_best_of_k_p1(
                        model=broca,
                        length_predictor=len_pred,
                        encoder=encoder,
                        tokenizer=tokenizer,
                        z_chunk_raw=z_chunk_raw,
                        z_chunk_wht=z_chunk_wht,
                        z_macro_wht=z_mac_wht,
                        has_macro=has_macro_t,
                        beat_idx=broca_b_idx,
                        ctx_tokens=ctx_tokens,
                        ctx_mask=pfx_mask,
                        a_tokens=a_tokens,
                        a_ids=a_ids,
                        a_mask=a_mask,
                        k_candidates=k_simplex_candidates,
                        num_rounds=num_rounds,
                        ode_steps_per_round=ode_steps_per_round,
                        warm_start_t=warm_start_t,
                        revision_enabled=True,
                        use_utf8_viterbi=True,
                        canvas_margin=eff_canvas_margin,
                        max_canvas_len=eff_max_canvas_len,
                        pad_token_id=pad_id,
                        seed=step_seed,
                        whole_word_lock=eff_whole_word_lock,
                        en_lexicon_penalty_weight=eff_en_lex_weight,
                        context_allowlist_texts=[prompt_txt],
                    )
                    dec_txt = str(dec_out["gen_texts"][0])

                gen_ids = dec_out["gen_ids"]
                gen_lens = dec_out["gen_lens"]
                gen_mask = (
                    torch.arange(gen_ids.size(1), device=device).unsqueeze(0)
                    < gen_lens.unsqueeze(1)
                ).float()
                z_rt_raw = encoder.encode_dual(
                    gen_ids, attention_mask=gen_mask, return_hidden=False
                )["z_god"].float()
                rt_cos_in = float(
                    F.cosine_similarity(z_rt_raw, z_chunk_raw, dim=-1, eps=1e-6)[0].item()
                )
                rt_cos_full = float(
                    F.cosine_similarity(z_rt_raw, z_beat_raw_full, dim=-1, eps=1e-6)[0].item()
                )
                item_rt_vals.append(rt_cos_in)
                item_rt_full_vals.append(rt_cos_full)
                all_rt_cos.append(rt_cos_in)
                all_rt_cos_vs_full.append(rt_cos_full)

                spoken_beats.append(dec_txt)
                beat_step_global += 1

        full_decoded = "".join(spoken_beats)
        nat_texts.append(full_decoded)
        is_utf8_ok = "\ufffd" not in full_decoded
        if is_utf8_ok:
            utf8_ok += 1

        decoded_rows.append(
            {
                "tag": item.get("tag", f"val_{item_idx}"),
                "lang": str(item.get("lang", "en")),
                "prompt": prompt_txt,
                "reference_text": ref_full_txt,
                "answer_text": full_decoded,
                "n_gt_beats": int(beat_step_global),
                "mean_rt_cos": _safe_mean(item_rt_vals),
                "mean_rt_cos_vs_gt_full": _safe_mean(item_rt_full_vals),
                "utf8_valid": bool(is_utf8_ok),
                "non_stutter": float(non_stutter_rate(full_decoded)),
                "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(full_decoded)),
            }
        )

    # Turn-level semantic R@1 & Entity Recall
    n_p = len(items)
    max_turn_eval_len = min(256, max(88, int(eval_args.max_sent_chars) * 2))
    gen_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=max_turn_eval_len, from_tail=False) or [unk_id]
        for t in nat_texts
    ]
    ref_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=max_turn_eval_len, from_tail=False) or [unk_id]
        for t in ref_texts
    ]
    gen_ids_mat, _ = pack_id_sequences(gen_seqs, max_len=max_turn_eval_len, pad_id=pad_id)
    ref_ids_mat, _ = pack_id_sequences(ref_seqs, max_len=max_turn_eval_len, pad_id=pad_id)
    z_gen_raw = _encode_flat_ids_zgod(
        encoder, gen_ids_mat, pad_id, device, use_bf16=bool(eval_args.bf16)
    )
    z_ref_raw = _encode_flat_ids_zgod(
        encoder, ref_ids_mat, pad_id, device, use_bf16=bool(eval_args.bf16)
    )
    u_gen = F.normalize(z_gen_raw.float(), p=2, dim=-1, eps=1e-6)
    u_ref = F.normalize(z_ref_raw.float(), p=2, dim=-1, eps=1e-6)

    gen_vs_gt_cos = float((u_gen * u_ref).sum(dim=-1).mean().item()) if n_p > 0 else 0.0
    sim_mat = torch.matmul(u_gen, u_ref.T).cpu()
    r1_hits = 0
    for i in range(n_p):
        ranked = torch.argsort(sim_mat[i], descending=True).tolist()
        if ranked and (ranked[0] == i or ref_texts[ranked[0]] == ref_texts[i]):
            r1_hits += 1

    ent_res = compute_context_entity_recall(nat_texts, ref_texts, prompt_texts_all)
    metrics = {
        "n_prompts": int(n_p),
        "coarse_proj_k": (None if coarse_proj_k is None else int(coarse_proj_k)),
        "mean_rt_cos": _safe_mean(all_rt_cos),
        "mean_rt_cos_vs_gt_full": _safe_mean(all_rt_cos_vs_full),
        "gen_vs_gt_zgod_cos": gen_vs_gt_cos,
        "val_closed_loop_sem_r1": float(r1_hits) / float(max(n_p, 1)),
        "entity_recall": float(ent_res["entity_recall"]),
        "distinct_bigram_ratio": _safe_mean([_distinct_char_bigram_ratio(t) for t in nat_texts]),
        "non_stutter": _safe_mean([float(non_stutter_rate(t)) for t in nat_texts]),
        "utf8_valid_rate": float(utf8_ok) / float(max(n_p, 1)),
    }
    return decoded_rows, metrics


@torch.no_grad()
def evaluate_oracle_gt_closed_loop(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_gt_items: Sequence[Dict[str, Any]],
    showcase_gt_items: Sequence[Dict[str, Any]],
    eval_args: argparse.Namespace,
    device: torch.device,
    c1b_coarse_k: int = 128,
) -> Dict[str, Any]:
    """Evaluate BOTH `C1a_gt_full1024` (`coarse_proj_k=None`) and `C1b_gt_coarse128` (`coarse_proj_k=128`)."""
    out: Dict[str, Any] = {}
    arm_cfgs = (
        ("C1a_gt_full1024", None, 71000),
        ("C1b_gt_coarse128", int(c1b_coarse_k), 72000),
    )
    for arm_name, k_proj, seed_off in arm_cfgs:
        t0 = time.perf_counter()
        sc_rows, sc_metrics = _decode_oracle_gt_items(
            items=showcase_gt_items,
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            eval_args=eval_args,
            device=device,
            coarse_proj_k=k_proj,
            seed_offset=seed_off,
        )
        val_rows, val_metrics = _decode_oracle_gt_items(
            items=val_gt_items,
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            eval_args=eval_args,
            device=device,
            coarse_proj_k=k_proj,
            seed_offset=seed_off + 500,
        )
        out[arm_name] = {
            "arm": arm_name,
            "coarse_proj_k": k_proj,
            "elapsed_s": float(time.perf_counter() - t0),
            "val_metrics": val_metrics,
            "showcase_metrics": sc_metrics,
            "showcase": sc_rows,
            "val_samples": val_rows[:4],
        }
        print(
            f"[C1:{arm_name}] Val RT={val_metrics['mean_rt_cos']:.3f} "
            f"(vs_full={val_metrics['mean_rt_cos_vs_gt_full']:.3f}) "
            f"SemR@1={_fmt_pct(val_metrics['val_closed_loop_sem_r1'])} "
            f"EntRec={_fmt_pct(val_metrics['entity_recall'])} "
            f"NonStut={_fmt_pct(val_metrics['non_stutter'])} "
            f"({out[arm_name]['elapsed_s']:.1f}s)",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Module 4: C2 Closed-Loop Manifold-Snap Wrapper & Rollout Evaluator
# ---------------------------------------------------------------------------


class ManifoldSnapCallosumWrapper(nn.Module):
    """Non-invasive drop-in wrapper around `CorpusCallosumReadoutV1` applying optional manifold snapping."""

    def __init__(
        self,
        base_head: CorpusCallosumReadoutV1,
        bank: Optional[ManifoldSnapBank] = None,
        snap_enabled: bool = False,
        tau: float = 1.0,
        query_space: str = "principal_128",
        use_tabu: bool = False,
        chunk_size: int = 16384,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        self.bank = bank
        self.snap_enabled = bool(snap_enabled)
        self.tau = float(tau)
        self.query_space = str(query_space)
        self.use_tabu = bool(use_tabu)
        self.chunk_size = int(chunk_size)

        # Mirror metadata attributes expected by downstream callers
        self.d_z = int(base_head.d_z)
        self.num_modes = int(base_head.num_modes)
        self.mode = str(base_head.mode)

        self._cur_extra_u: Optional[torch.Tensor] = None
        self._cur_tabu: Set[int] = set()
        self.telemetry: List[Dict[str, Any]] = []

    def set_turn_context(
        self,
        extra_u_full: Optional[torch.Tensor] = None,
        reset_tabu: bool = True,
    ) -> None:
        self._cur_extra_u = extra_u_full
        if reset_tabu:
            self._cur_tabu = set()

    def reset_telemetry(self) -> None:
        self.telemetry = []

    def summarize_telemetry(self) -> Dict[str, Any]:
        n_snaps = len(self.telemetry)
        if n_snaps == 0:
            return {
                "n_snaps": 0,
                "mean_nn_cos_128": None,
                "mean_nn_cos_1024": None,
                "unique_snap_ids": 0,
                "unique_snap_ratio": None,
                "prompt_bank_hit_rate": None,
                "top5_hub_counts": [],
            }
        nn_ids = [int(t["nn_idx"]) for t in self.telemetry]
        hub = compute_hubness_metrics(nn_ids)
        return {
            "n_snaps": int(n_snaps),
            "mean_nn_cos_128": _safe_mean([float(t["nn_cos_128"]) for t in self.telemetry]),
            "mean_nn_cos_1024": _safe_mean([float(t["nn_cos_1024"]) for t in self.telemetry]),
            "unique_snap_ids": int(hub["unique_bank_ids"]),
            "unique_snap_ratio": float(hub["unique_ratio"]),
            "prompt_bank_hit_rate": _safe_mean(
                [1.0 if bool(t["is_extra"]) else 0.0 for t in self.telemetry]
            ),
            "top5_hub_counts": hub["top5_hub_counts"],
        }

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        whitener: Any,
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
        if (not self.snap_enabled) or (self.bank is None):
            return out

        u_pred = out["u_pred"]
        res = self.bank.query_1nn(
            u_query=u_pred,
            space=self.query_space,
            extra_u_full=self._cur_extra_u,
            tabu_ids=(self._cur_tabu if self.use_tabu else None),
            chunk_size=self.chunk_size,
        )
        u_nn_full = res["u_nn_full"].to(device=u_pred.device, dtype=torch.float32)
        u_eff = slerp_unit_sphere(u_pred.float(), u_nn_full, self.tau)

        z_wht_shell = whitener.unit_to_wht_shell(u_eff)
        z_raw_sphere, z_wht_exact, diag = whitener.to_left_brain_pair(
            z_wht_shell, return_diagnostics=True
        )

        bsz = int(u_pred.size(0))
        for b_i in range(bsz):
            nn_i = int(res["nn_idx"][b_i].item())
            self.telemetry.append(
                {
                    "nn_idx": nn_i,
                    "nn_cos_128": float(res["nn_cos_128"][b_i].item()),
                    "nn_cos_1024": float(res["nn_cos_1024"][b_i].item()),
                    "is_extra": bool(res["is_extra"][b_i].item()),
                }
            )
            if self.use_tabu:
                self._cur_tabu.add(nn_i)

        out_eff = dict(out)
        out_eff["u_pred_unsnapped"] = u_pred
        out_eff["u_pred"] = u_eff
        out_eff["z_wht_pred"] = z_wht_shell
        out_eff["z_raw_sphere"] = z_raw_sphere
        out_eff["z_wht_exact"] = z_wht_exact
        out_eff["pre_proj_wht_rms"] = diag["pre_proj_wht_rms"]
        out_eff["pre_proj_phys_norm"] = diag["pre_proj_phys_norm"]
        out_eff["snap_nn_idx"] = res["nn_idx"]
        out_eff["snap_nn_cos_128"] = res["nn_cos_128"]
        out_eff["snap_nn_cos_1024"] = res["nn_cos_1024"]
        out_eff["snap_is_extra"] = res["is_extra"]
        return out_eff


@torch.no_grad()
def _extract_prompt_extra_u(
    prompt_txt: str,
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    max_ctx_len: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract whitened unit vectors for current prompt's micro-beats and clause-beats (for C2b)."""
    (
        p_z_raw,
        _p_role,
        p_mask,
        _ctx_z_raw,
        p_mic_z_raw,
        _p_mic_role,
        p_mic_mask,
    ) = planner._encode_prompt_beats_for_rollout(
        prompt_texts=[prompt_txt],
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_ctx_len=max_ctx_len,
        return_micro=True,
    )
    mic_valid = p_mic_mask[0].bool()
    mac_valid = p_mask[0].bool()
    extra_mic = (
        planner.whitener.whiten_unit(p_mic_z_raw[0][mic_valid])
        if bool(mic_valid.any().item())
        else None
    )
    extra_mac = (
        planner.whitener.whiten_unit(p_z_raw[0][mac_valid])
        if bool(mac_valid.any().item())
        else None
    )
    return extra_mic, extra_mac


@torch.no_grad()
def evaluate_manifold_snap_closed_loop(
    arm_name: str,
    planner: Phase5V6ReasoningPlanner,
    micro_wrapper: ManifoldSnapCallosumWrapper,
    macro_wrapper: ManifoldSnapCallosumWrapper,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_prompts: Sequence[Dict[str, str]],
    thresholds: Dict[str, float],
    eval_args: argparse.Namespace,
    device: torch.device,
    per_turn_prompt_aug: bool = False,
) -> Dict[str, Any]:
    """Run one C2 closed-loop arm (`coarse_proj_k=None`, `disable_pointer=True`) on Showcase + Val."""
    t0 = time.perf_counter()
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    num_rounds = int(lb_cfg.get("num_rounds", 4))
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = int(getattr(eval_args, "flow_steps", 8))

    showcase_rows: List[Dict[str, Any]] = []
    n_p = len(val_prompts)
    prompt_strs = [p["ctx_text"] for p in val_prompts]
    tgt_strs = [p["target_text"] for p in val_prompts]
    chunk_bs = 1 if per_turn_prompt_aug else max(1, min(8, int(getattr(eval_args, "cl_batch_size", 8))))
    max_total_beats = min(12, max(4, int(eval_args.max_sentences) * 3))

    nat_texts: List[str] = []
    turn_stopped_all: List[bool] = []
    stop_beats_all: List[int] = []
    all_rt_cos: List[float] = []
    ans_u_traces_all: List[List[torch.Tensor]] = []
    val_samples: List[Dict[str, Any]] = []
    utf8_ok = 0

    with attach_callosum_to_planner_ctx(
        planner,
        micro_callosum=micro_wrapper,
        macro_callosum=macro_wrapper,
        disable_pointer=True,
    ):
        # 1. Curated Bilingual Showcase (6 prompts)
        micro_wrapper.reset_telemetry()
        macro_wrapper.reset_telemetry()
        if per_turn_prompt_aug:
            for idx, meta in enumerate(CURATED_BILINGUAL_SHOWCASE_PROMPTS):
                ex_mic, ex_mac = _extract_prompt_extra_u(
                    meta["prompt"], planner, encoder, tokenizer, device, int(eval_args.max_ctx_len)
                )
                micro_wrapper.set_turn_context(extra_u_full=ex_mic, reset_tabu=True)
                macro_wrapper.set_turn_context(extra_u_full=ex_mac, reset_tabu=True)
                sc_roll = planner.rollout_reasoning_closed_loop(
                    prompt_texts=[meta["prompt"]],
                    left_brain_bundle=left_bundle,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    force_zero_think=False,
                    need_think_threshold=float(thresholds["need_think_threshold"]),
                    think_stop_threshold=float(thresholds["think_stop_threshold"]),
                    max_think_beats=min(6, int(eval_args.max_think_beats)),
                    max_ans_sentences=min(2, int(eval_args.max_sentences)),
                    max_ans_beats_per_sent=min(4, int(eval_args.max_beats_per_sent)),
                    max_ans_total_beats=min(8, int(eval_args.max_sentences) * 2),
                    beat_stop_threshold=float(thresholds["beat_stop_threshold"]),
                    turn_stop_threshold=float(thresholds["turn_stop_threshold"]),
                    feedback_mode="p1_reencode",
                    decode_think_beats=True,
                    k_simplex_candidates=max(1, int(eval_args.k_simplex_rerank)),
                    num_rounds=num_rounds,
                    ode_steps_per_round=ode_steps,
                    flow_steps=flow_steps,
                    max_ctx_len=int(eval_args.max_ctx_len),
                    max_active_len=int(eval_args.max_active_len),
                    deterministic_right_brain=False,
                    seed=int(eval_args.seed) + 1111 + idx,
                    coarse_proj_k=None,
                )
                nat_txt = sc_roll["natural_texts"][0]
                th_txt = sc_roll["decoded_think_texts"][0]
                rt_vals = [float(tr["rt_cos"][0].item()) for tr in sc_roll["beat_traces"]]
                showcase_rows.append(
                    {
                        "tag": meta["tag"],
                        "lang": meta["lang"],
                        "prompt": meta["prompt"],
                        "actual_think_beats": int(sc_roll["actual_think_beats"][0]),
                        "decoded_think": th_txt,
                        "answer_text": nat_txt,
                        "mean_rt_cos": _safe_mean(rt_vals),
                        "utf8_valid": ("\ufffd" not in nat_txt) and ("\ufffd" not in th_txt),
                        "non_stutter": float(non_stutter_rate(nat_txt)),
                    }
                )
        else:
            micro_wrapper.set_turn_context(extra_u_full=None, reset_tabu=True)
            macro_wrapper.set_turn_context(extra_u_full=None, reset_tabu=True)
            sc_prompts = [item["prompt"] for item in CURATED_BILINGUAL_SHOWCASE_PROMPTS]
            sc_roll = planner.rollout_reasoning_closed_loop(
                prompt_texts=sc_prompts,
                left_brain_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                force_zero_think=False,
                need_think_threshold=float(thresholds["need_think_threshold"]),
                think_stop_threshold=float(thresholds["think_stop_threshold"]),
                max_think_beats=min(6, int(eval_args.max_think_beats)),
                max_ans_sentences=min(2, int(eval_args.max_sentences)),
                max_ans_beats_per_sent=min(4, int(eval_args.max_beats_per_sent)),
                max_ans_total_beats=min(8, int(eval_args.max_sentences) * 2),
                beat_stop_threshold=float(thresholds["beat_stop_threshold"]),
                turn_stop_threshold=float(thresholds["turn_stop_threshold"]),
                feedback_mode="p1_reencode",
                decode_think_beats=True,
                k_simplex_candidates=max(1, int(eval_args.k_simplex_rerank)),
                num_rounds=num_rounds,
                ode_steps_per_round=ode_steps,
                flow_steps=flow_steps,
                max_ctx_len=int(eval_args.max_ctx_len),
                max_active_len=int(eval_args.max_active_len),
                deterministic_right_brain=False,
                seed=int(eval_args.seed) + 1111,
                coarse_proj_k=None,
            )
            for idx, meta in enumerate(CURATED_BILINGUAL_SHOWCASE_PROMPTS):
                nat_txt = sc_roll["natural_texts"][idx]
                th_txt = sc_roll["decoded_think_texts"][idx]
                rt_vals = [float(tr["rt_cos"][idx].item()) for tr in sc_roll["beat_traces"]]
                showcase_rows.append(
                    {
                        "tag": meta["tag"],
                        "lang": meta["lang"],
                        "prompt": meta["prompt"],
                        "actual_think_beats": int(sc_roll["actual_think_beats"][idx]),
                        "decoded_think": th_txt,
                        "answer_text": nat_txt,
                        "mean_rt_cos": _safe_mean(rt_vals),
                        "utf8_valid": ("\ufffd" not in nat_txt) and ("\ufffd" not in th_txt),
                        "non_stutter": float(non_stutter_rate(nat_txt)),
                    }
                )
        sc_micro_tel = micro_wrapper.summarize_telemetry()

        # 2. Held-Out Val Closed-Loop Scorecard (16 prompts)
        micro_wrapper.reset_telemetry()
        macro_wrapper.reset_telemetry()
        for st in range(0, n_p, chunk_bs):
            ed = min(st + chunk_bs, n_p)
            if per_turn_prompt_aug:
                ex_mic, ex_mac = _extract_prompt_extra_u(
                    prompt_strs[st], planner, encoder, tokenizer, device, int(eval_args.max_ctx_len)
                )
                micro_wrapper.set_turn_context(extra_u_full=ex_mic, reset_tabu=True)
                macro_wrapper.set_turn_context(extra_u_full=ex_mac, reset_tabu=True)
            else:
                micro_wrapper.set_turn_context(extra_u_full=None, reset_tabu=True)
                macro_wrapper.set_turn_context(extra_u_full=None, reset_tabu=True)

            roll = planner.rollout_reasoning_closed_loop(
                prompt_texts=prompt_strs[st:ed],
                left_brain_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                force_zero_think=False,
                need_think_threshold=float(thresholds["need_think_threshold"]),
                think_stop_threshold=float(thresholds["think_stop_threshold"]),
                max_think_beats=min(4, int(eval_args.max_think_beats)),
                max_ans_sentences=int(eval_args.max_sentences),
                max_ans_beats_per_sent=int(eval_args.max_beats_per_sent),
                max_ans_total_beats=max_total_beats,
                beat_stop_threshold=float(thresholds["beat_stop_threshold"]),
                turn_stop_threshold=float(thresholds["turn_stop_threshold"]),
                feedback_mode="p1_reencode",
                decode_think_beats=False,
                k_simplex_candidates=max(1, int(eval_args.k_simplex_rerank)),
                num_rounds=num_rounds,
                ode_steps_per_round=ode_steps,
                flow_steps=flow_steps,
                max_ctx_len=int(eval_args.max_ctx_len),
                max_active_len=int(eval_args.max_active_len),
                deterministic_right_brain=False,
                seed=int(eval_args.seed) + 2222 + st,
                coarse_proj_k=None,
            )
            traces = roll["beat_traces"]
            for b_loc in range(ed - st):
                g_idx = st + b_loc
                txt_b = roll["natural_texts"][b_loc]
                nat_texts.append(txt_b)
                if "\ufffd" not in txt_b:
                    utf8_ok += 1
                turn_stopped_all.append(bool(roll["turn_stopped"][b_loc]))
                stop_beats_all.append(
                    min(int(roll["first_stop_beat"][b_loc]), max(len(traces), 1))
                )
                ans_u_traces_all.append(roll["ans_u_trace"][b_loc])
                b_rt_vals = [float(tr["rt_cos"][b_loc].item()) for tr in traces]
                all_rt_cos.extend(b_rt_vals)
                if len(val_samples) < 4:
                    val_samples.append(
                        {
                            "idx": int(g_idx),
                            "lang": str(val_prompts[g_idx].get("lang", "en")),
                            "domain": str(val_prompts[g_idx].get("domain", "general")),
                            "prompt": prompt_strs[g_idx],
                            "reference_text": tgt_strs[g_idx],
                            "answer_text": txt_b,
                            "mean_rt_cos": _safe_mean(b_rt_vals),
                            "non_stutter": float(non_stutter_rate(txt_b)),
                        }
                    )

        val_micro_tel = micro_wrapper.summarize_telemetry()
        val_macro_tel = macro_wrapper.summarize_telemetry()
        # Reset turn context cleanly before leaving
        micro_wrapper.set_turn_context(extra_u_full=None, reset_tabu=True)
        macro_wrapper.set_turn_context(extra_u_full=None, reset_tabu=True)

    # Semantic R@1 + Entity Recall + CopyPrevTrap_CL (strictly matching #135)
    max_turn_eval_len = min(256, max(88, int(eval_args.max_sent_chars) * 2))
    gen_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=max_turn_eval_len, from_tail=False) or [unk_id]
        for t in nat_texts
    ]
    ref_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=max_turn_eval_len, from_tail=False) or [unk_id]
        for t in tgt_strs
    ]
    gen_ids_mat, _ = pack_id_sequences(gen_seqs, max_len=max_turn_eval_len, pad_id=pad_id)
    ref_ids_mat, _ = pack_id_sequences(ref_seqs, max_len=max_turn_eval_len, pad_id=pad_id)
    z_gen_raw = _encode_flat_ids_zgod(
        encoder, gen_ids_mat, pad_id, device, use_bf16=bool(eval_args.bf16)
    )
    z_ref_raw = _encode_flat_ids_zgod(
        encoder, ref_ids_mat, pad_id, device, use_bf16=bool(eval_args.bf16)
    )
    u_gen = F.normalize(z_gen_raw.float(), p=2, dim=-1, eps=1e-6)
    u_ref = F.normalize(z_ref_raw.float(), p=2, dim=-1, eps=1e-6)
    u_ref_wht = planner.whitener.whiten_unit(z_ref_raw).detach().cpu()

    gen_vs_gt_cos = float((u_gen * u_ref).sum(dim=-1).mean().item()) if n_p > 0 else 0.0
    sim_mat = torch.matmul(u_gen, u_ref.T).cpu()
    r1_hits = 0
    for i in range(n_p):
        ranked = torch.argsort(sim_mat[i], descending=True).tolist()
        if ranked and (ranked[0] == i or tgt_strs[ranked[0]] == tgt_strs[i]):
            r1_hits += 1

    trap_cl_flags: List[float] = []
    adj_cos_cl: List[float] = []
    for b_idx, trace_u in enumerate(ans_u_traces_all):
        if len(trace_u) < 2:
            continue
        u_ref_b = u_ref_wht[b_idx]
        for t in range(1, len(trace_u)):
            u_cur = F.normalize(trace_u[t].float(), p=2, dim=-1, eps=1e-6)
            u_prv = F.normalize(trace_u[t - 1].float(), p=2, dim=-1, eps=1e-6)
            c_prev = float((u_cur * u_prv).sum().item())
            c_ref = float((u_cur * u_ref_b).sum().item())
            adj_cos_cl.append(c_prev)
            trap_cl_flags.append(1.0 if c_prev > c_ref else 0.0)

    ent_res = compute_context_entity_recall(nat_texts, tgt_strs, prompt_strs)
    cl_metrics = {
        "n_prompts": int(n_p),
        "mean_rt_cos": _safe_mean(all_rt_cos),
        "gen_vs_gt_zgod_cos": gen_vs_gt_cos,
        "val_closed_loop_sem_r1": float(r1_hits) / float(max(n_p, 1)),
        "entity_recall": float(ent_res["entity_recall"]),
        "distinct_bigram_ratio": _safe_mean([_distinct_char_bigram_ratio(t) for t in nat_texts]),
        "non_stutter": _safe_mean([float(non_stutter_rate(t)) for t in nat_texts]),
        "utf8_valid_rate": float(utf8_ok) / float(max(n_p, 1)),
        "runaway_rate": float(sum(1 for s in turn_stopped_all if not s)) / float(max(n_p, 1)),
        "mean_stop_beat": _safe_mean([float(x) for x in stop_beats_all]),
        "copy_prev_trap_cl": _safe_mean(trap_cl_flags),
        "mean_adj_beat_cos_cl": _safe_mean(adj_cos_cl),
        "n_cl_transitions": len(trap_cl_flags),
        "mean_nn_cos_128": val_micro_tel["mean_nn_cos_128"],
        "mean_nn_cos_1024": val_micro_tel["mean_nn_cos_1024"],
        "unique_snap_ids": val_micro_tel["unique_snap_ids"],
        "unique_snap_ratio": val_micro_tel["unique_snap_ratio"],
        "prompt_bank_hit_rate": val_micro_tel["prompt_bank_hit_rate"],
        "n_micro_snaps": val_micro_tel["n_snaps"],
        "macro_telemetry": val_macro_tel,
        "showcase_micro_telemetry": sc_micro_tel,
    }

    elapsed_s = float(time.perf_counter() - t0)
    print(
        f"[C2:{arm_name}] CL RT={cl_metrics['mean_rt_cos']:.3f} "
        f"SemR@1={_fmt_pct(cl_metrics['val_closed_loop_sem_r1'])} "
        f"EntRec={_fmt_pct(cl_metrics['entity_recall'])} "
        f"NonStut={_fmt_pct(cl_metrics['non_stutter'])} "
        f"CL_Trap={_fmt_pct(cl_metrics['copy_prev_trap_cl'])} "
        f"({elapsed_s:.1f}s)",
        flush=True,
    )
    return {
        "arm": arm_name,
        "snap_enabled": bool(micro_wrapper.snap_enabled),
        "tau": float(micro_wrapper.tau) if micro_wrapper.snap_enabled else 0.0,
        "per_turn_prompt_aug": bool(per_turn_prompt_aug),
        "elapsed_s": elapsed_s,
        "val_closed_loop": cl_metrics,
        "showcase": showcase_rows,
        "val_samples": val_samples,
    }


# ---------------------------------------------------------------------------
# Module 5: Automatic 4-Way Decision Summary & Markdown Report Formatter
# ---------------------------------------------------------------------------


def compute_diagnostic_verdict(
    c1_results: Dict[str, Any],
    c3_results: Dict[str, Any],
    c2_results: Sequence[Dict[str, Any]],
    ref_arm1: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Map empirical C1/C2/C3 metrics onto the 4-way decision matrix (Cases 1/2/3/4)."""
    c1a_m = c1_results["C1a_gt_full1024"]["val_metrics"]
    c1b_m = c1_results["C1b_gt_coarse128"]["val_metrics"]
    c2_map = {r["arm"]: r["val_closed_loop"] for r in c2_results}
    c2_notrunc = c2_map["C2_NoTrunc"]
    snap_arms = [r for r in c2_results if r["arm"] != "C2_NoTrunc"]

    best_snap_arm = max(
        snap_arms,
        key=lambda r: (
            float(r["val_closed_loop"]["val_closed_loop_sem_r1"])
            + 0.5 * float(r["val_closed_loop"]["mean_rt_cos"])
            + 0.5 * float(r["val_closed_loop"]["non_stutter"])
        ),
    )
    best_snap_cl = best_snap_arm["val_closed_loop"]

    # Signals
    c1a_clean = (
        float(c1a_m["mean_rt_cos"]) >= 0.85
        and float(c1a_m["val_closed_loop_sem_r1"]) >= 0.70
        and float(c1a_m["non_stutter"]) >= 0.85
    )
    c1_trunc_drop_rt = float(c1a_m["mean_rt_cos_vs_gt_full"]) - float(c1b_m["mean_rt_cos_vs_gt_full"])
    c1_trunc_drop_r1 = float(c1a_m["val_closed_loop_sem_r1"]) - float(c1b_m["val_closed_loop_sem_r1"])

    notrunc_vs_ref_rt = (
        float(c2_notrunc["mean_rt_cos"]) - float(ref_arm1["mean_rt_cos"])
        if ref_arm1 is not None
        else 0.0
    )
    notrunc_vs_ref_r1 = (
        float(c2_notrunc["val_closed_loop_sem_r1"]) - float(ref_arm1["val_closed_loop_sem_r1"])
        if ref_arm1 is not None
        else 0.0
    )
    trunc_confounder_strong = (c1_trunc_drop_rt >= 0.05 or c1_trunc_drop_r1 >= 0.15) and (
        notrunc_vs_ref_rt >= 0.03 or notrunc_vs_ref_r1 >= 0.10
    )

    snap_rt_lift = float(best_snap_cl["mean_rt_cos"]) - float(c2_notrunc["mean_rt_cos"])
    snap_r1_lift = float(best_snap_cl["val_closed_loop_sem_r1"]) - float(
        c2_notrunc["val_closed_loop_sem_r1"]
    )
    snap_ent_lift = float(best_snap_cl["entity_recall"]) - float(c2_notrunc["entity_recall"])
    snap_nonstut_lift = float(best_snap_cl["non_stutter"]) - float(c2_notrunc["non_stutter"])
    snap_fluent_and_ontopic = (
        float(best_snap_cl["mean_rt_cos"]) >= 0.85
        and float(best_snap_cl["non_stutter"]) >= 0.90
        and (snap_r1_lift >= 0.05 or float(best_snap_cl["val_closed_loop_sem_r1"]) >= 0.65)
        and (snap_rt_lift >= 0.03 or snap_nonstut_lift >= 0.03 or snap_ent_lift >= 0.03)
    )

    c3_a1_mic = c3_results["micro"]["sources"]["arm1_callosum_full_u"]["principal_128"]
    hub_collapse_detected = (
        float(c3_a1_mic["top10_hub_share"]) >= 0.25 or float(c3_a1_mic["unique_ratio"]) <= 0.15
    )

    if not c1a_clean:
        primary_case = "Case 4: Representation / Left-Brain Bottleneck"
        recommendation = (
            "Even oracle GT full-1024 z_god fails clean closed-loop decoding. "
            "Proceed directly to #129 Stage 2B upgraded structured z_god."
        )
    elif trunc_confounder_strong and not snap_fluent_and_ontopic:
        primary_case = "Case 3: k=128 PCA Truncation Confounder"
        recommendation = (
            "Removing forced k=128 PCA truncation accounts for the primary fidelity gap. "
            "Disable forced k=128 truncation on pointer-free beats before further readout redesign."
        )
    elif snap_fluent_and_ontopic:
        primary_case = "Case 1: Off-Manifold Prediction Problem (Manifold Snap Confirmed)"
        recommendation = (
            f"Oracle C1a is clean and manifold snapping ({best_snap_arm['arm']}) improves closed-loop "
            "coherence & alignment over C2_NoTrunc. P1 v3 works as a decoding codebook; invest in "
            "on-manifold readout / flow-to-manifold training rather than immediate P1 replacement."
        )
    else:
        primary_case = "Case 2: Right-Brain Conditioning State / Hubness Bottleneck"
        recommendation = (
            "Oracle C1a is clean, but snapping Arm 1 predictions remains off-topic or hub-collapsed "
            f"(Arm1 top10_hub_share={_fmt_pct(c3_a1_mic['top10_hub_share'])}, "
            f"best snap SemR@1={_fmt_pct(best_snap_cl['val_closed_loop_sem_r1'])}). "
            "The frozen v6.3 Right-Brain state / readout points to the wrong manifold neighborhood."
        )

    return {
        "primary_case": primary_case,
        "recommendation": recommendation,
        "best_snap_arm": best_snap_arm["arm"],
        "signals": {
            "c1a_clean": bool(c1a_clean),
            "c1a_val_rt": float(c1a_m["mean_rt_cos"]),
            "c1a_val_sem_r1": float(c1a_m["val_closed_loop_sem_r1"]),
            "c1_trunc_drop_rt_vs_full": float(c1_trunc_drop_rt),
            "c1_trunc_drop_sem_r1": float(c1_trunc_drop_r1),
            "notrunc_vs_ref135_rt_delta": float(notrunc_vs_ref_rt),
            "notrunc_vs_ref135_sem_r1_delta": float(notrunc_vs_ref_r1),
            "trunc_confounder_strong": bool(trunc_confounder_strong),
            "best_snap_rt_lift_vs_notrunc": float(snap_rt_lift),
            "best_snap_sem_r1_lift_vs_notrunc": float(snap_r1_lift),
            "best_snap_ent_lift_vs_notrunc": float(snap_ent_lift),
            "snap_fluent_and_ontopic": bool(snap_fluent_and_ontopic),
            "c3_arm1_micro_top10_hub_share": float(c3_a1_mic["top10_hub_share"]),
            "c3_arm1_micro_unique_ratio": float(c3_a1_mic["unique_ratio"]),
            "hub_collapse_detected": bool(hub_collapse_detected),
        },
    }


def _fmt_opt_f3(val: Optional[float]) -> str:
    return "-" if val is None else _fmt_f3(float(val))


def _fmt_opt_pct(val: Optional[float]) -> str:
    return "-" if val is None else _fmt_pct(float(val))


def _clean_md_cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def format_manifold_snap_markdown_report(report: Dict[str, Any]) -> str:
    """Format full C1 / C3 / C2 diagnostic probe report into crisp Markdown."""
    meta = report.get("meta", {})
    c1 = report.get("c1_oracle_ceiling", {})
    c3 = report.get("c3_off_manifold_audit", {})
    c2_arms = report.get("c2_closed_loop_snap", [])
    ref_arm1 = report.get("ref_arm1_135")
    verdict = report.get("verdict", {})

    lines: List[str] = [
        "# Corpus Callosum Manifold-Snap & Oracle Ceiling Diagnostic Probe (#136)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**Flow Steps**: `{meta.get('flow_steps', 8)}` | **Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **Disjoint Train Bank**: `micro={meta.get('n_train_micro', 0)}` / `macro={meta.get('n_train_macro', 0)}` "
        f"(ZERO Val vectors) | **Val Queries**: `micro={meta.get('n_val_micro', 0)}` / `macro={meta.get('n_val_macro', 0)}`",
        "",
        "## 0. Automated 4-Way Diagnostic Verdict",
        "",
        f"- **Primary Diagnosis**: **{verdict.get('primary_case', 'N/A')}**",
        f"- **Best C2 Snap Arm**: `{verdict.get('best_snap_arm', 'N/A')}`",
        f"- **Recommendation**: {verdict.get('recommendation', '')}",
        "",
    ]

    # Section 1: C1 Oracle Ceiling
    lines += [
        "## 1. C1 — Oracle GT Closed-Loop Ceiling (`disable_pointer=True`, `pfx_ans` Write-Back)",
        "",
        "| Arm | `coarse_k` | Split | `RT (input)` | `RT (vs GT full)` | `Gen-GT Cos` | `SemR@1` | `EntRec` | `DistBigram` | `NonStut` | `UTF8` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k_arm in ("C1a_gt_full1024", "C1b_gt_coarse128"):
        if k_arm not in c1:
            continue
        rec = c1[k_arm]
        for sp_label, m_key in (("Val (16)", "val_metrics"), ("Showcase (6)", "showcase_metrics")):
            m = rec[m_key]
            ck = "None (1024)" if rec["coarse_proj_k"] is None else str(rec["coarse_proj_k"])
            lines.append(
                f"| `{k_arm}` | `{ck}` | {sp_label} | `{_fmt_f3(m['mean_rt_cos'])}` | "
                f"**`{_fmt_f3(m['mean_rt_cos_vs_gt_full'])}`** | `{_fmt_f3(m['gen_vs_gt_zgod_cos'])}` | "
                f"**`{_fmt_pct(m['val_closed_loop_sem_r1'])}`** | `{_fmt_pct(m['entity_recall'])}` | "
                f"`{_fmt_f3(m['distinct_bigram_ratio'])}` | `{_fmt_pct(m['non_stutter'])}` | "
                f"`{_fmt_pct(m['utf8_valid_rate'])}` |"
            )
    lines.append("")

    # Section 2: C3 Off-Manifold Distance & Hubness Audit
    lines += [
        "## 2. C3 — Off-Manifold Distance & Hubness Collapse Audit (Val -> Disjoint Train Bank)",
        "",
    ]
    for lvl_name in ("micro", "macro"):
        lvl = c3.get(lvl_name)
        if not lvl:
            continue
        lines += [
            f"### 2.{1 if lvl_name == 'micro' else 2} `{lvl_name.upper()}` (`n_val={lvl['n_val_queries']}` -> `n_train_bank={lvl['n_train_bank']}`)",
            "",
            "| Source | Query Space | `nn_cos_128` (p50) | `nn_cos_1024` (p50) | `wht raw->snap` | `cos128 raw->snap` | `bo4 raw->snap` | `snap_pair_cos` | `snap_trap` | `UniqueRatio` | `Top1Hub` | `Top10Hub` | `NormEnt` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for src_name in ("val_gt", "arm0_legacy_v63", "arm1_callosum_full_u"):
            src_dict = lvl["sources"].get(src_name, {})
            for sp in ("principal_128", "full_1024"):
                e = src_dict.get(sp)
                if not e:
                    continue
                c128_str = f"`{_fmt_f3(e['nn_cos_128']['mean'])}` (`{_fmt_f3(e['nn_cos_128']['p50'])}`)"
                c1024_str = f"`{_fmt_f3(e['nn_cos_1024']['mean'])}` (`{_fmt_f3(e['nn_cos_1024']['p50'])}`)"
                if src_name == "val_gt":
                    wht_s = "-"
                    c128_gt_s = "-"
                    bo4_s = "-"
                    pair_s = "-"
                    trap_s = "-"
                else:
                    wht_s = f"`{_fmt_f3(e['top1_wht_raw'])}`->`{_fmt_f3(e['top1_wht_snapped'])}`"
                    c128_gt_s = f"`{_fmt_f3(e['top1_cos128_raw'])}`->`{_fmt_f3(e['top1_cos128_snapped'])}`"
                    bo4_s = f"`{_fmt_f3(e['oracle_bo4_wht_raw'])}`->`{_fmt_f3(e['oracle_bo4_wht_snapped'])}`"
                    pair_s = f"`{_fmt_f3(e['snap_pair_cos'])}`"
                    trap_s = f"`{_fmt_pct(e['snap_copy_prev_trap'])}`"
                lines.append(
                    f"| `{src_name}` | `{sp}` | {c128_str} | {c1024_str} | {wht_s} | {c128_gt_s} | {bo4_s} | "
                    f"{pair_s} | {trap_s} | `{_fmt_pct(e['unique_ratio'])}` (`{e['unique_bank_ids']}`) | "
                    f"`{_fmt_pct(e['top1_hub_share'])}` | **`{_fmt_pct(e['top10_hub_share'])}`** | "
                    f"`{_fmt_f3(e['normalized_entropy'])}` |"
                )
        lines.append("")

    # Section 3: C2 Closed-Loop Manifold-Snap Scorecard
    lines += [
        "## 3. C2 — Closed-Loop Manifold-Snap Scorecard (`coarse_proj_k=None`, `disable_pointer=True`)",
        "",
        "| Arm | `CL RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` | `CL_Trap` | `AdjCos` | `StopBeat` | `DistBigram` | `SnapCos128` | `SnapCos1024` | `UniqSnap` | `PromptHit` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if ref_arm1 is not None:
        lines.append(
            f"| `Arm1_#135_Trunc128 (ref)` | `{_fmt_f3(ref_arm1['mean_rt_cos'])}` | "
            f"`{_fmt_pct(ref_arm1['val_closed_loop_sem_r1'])}` | `{_fmt_pct(ref_arm1['entity_recall'])}` | "
            f"`{_fmt_pct(ref_arm1['non_stutter'])}` | `{_fmt_pct(ref_arm1['utf8_valid_rate'])}` | "
            f"`{_fmt_pct(ref_arm1['copy_prev_trap_cl'])}` | `{_fmt_f3(ref_arm1['mean_adj_beat_cos_cl'])}` | "
            f"`{float(ref_arm1['mean_stop_beat']):.2f}` | `{_fmt_f3(ref_arm1['distinct_bigram_ratio'])}` | "
            f"- | - | - | - |"
        )
    for a in c2_arms:
        cl = a["val_closed_loop"]
        lines.append(
            f"| `{a['arm']}` | **`{_fmt_f3(cl['mean_rt_cos'])}`** | "
            f"**`{_fmt_pct(cl['val_closed_loop_sem_r1'])}`** | `{_fmt_pct(cl['entity_recall'])}` | "
            f"`{_fmt_pct(cl['non_stutter'])}` | `{_fmt_pct(cl['utf8_valid_rate'])}` | "
            f"`{_fmt_pct(cl['copy_prev_trap_cl'])}` | `{_fmt_f3(cl['mean_adj_beat_cos_cl'])}` | "
            f"`{float(cl['mean_stop_beat']):.2f}` | `{_fmt_f3(cl['distinct_bigram_ratio'])}` | "
            f"`{_fmt_opt_f3(cl['mean_nn_cos_128'])}` | `{_fmt_opt_f3(cl['mean_nn_cos_1024'])}` | "
            f"`{_fmt_opt_pct(cl['unique_snap_ratio'])}` | `{_fmt_opt_pct(cl['prompt_bank_hit_rate'])}` |"
        )
    lines.append("")

    # Section 4: Verbatim Side-by-Side Bilingual Showcase Outputs
    if "C1a_gt_full1024" in c1 and c1["C1a_gt_full1024"].get("showcase"):
        lines += [
            "## 4. Verbatim Side-by-Side Bilingual Showcase Outputs (`GT_Ref` vs `C1` vs `C2`)",
            "",
        ]
        n_sc = len(c1["C1a_gt_full1024"]["showcase"])
        for idx in range(n_sc):
            base_row = c1["C1a_gt_full1024"]["showcase"][idx]
            lines.append(f"### `{base_row['tag']}` (`{base_row['lang']}`)")
            lines.append(f"- **Prompt**: `{_clean_md_cell(base_row['prompt'])}`")
            lines.append(f"- **GT_Ref**: `{_clean_md_cell(base_row['reference_text'])}`")
            lines.append("")
            lines.append("| Arm | `RT` | `NonStut` | Decoded Output |")
            lines.append("|---|---:|---:|---|")
            for c1_k in ("C1a_gt_full1024", "C1b_gt_coarse128"):
                r = c1[c1_k]["showcase"][idx]
                lines.append(
                    f"| `{c1_k}` | `{r['mean_rt_cos']:.3f}` | `{_fmt_pct(r['non_stutter'])}` | "
                    f"`{_clean_md_cell(r['answer_text'])}` |"
                )
            for a in c2_arms:
                r = a["showcase"][idx]
                lines.append(
                    f"| `{a['arm']}` | `{r['mean_rt_cos']:.3f}` | `{_fmt_pct(r['non_stutter'])}` | "
                    f"`{_clean_md_cell(r['answer_text'])}` |"
                )
            lines.append("")

    # Section 5: Verbatim Val Samples (first 4)
    if "C1a_gt_full1024" in c1 and c1["C1a_gt_full1024"].get("val_samples"):
        lines += [
            "## 5. Verbatim Held-Out Val Samples (First 4 Val Prompts)",
            "",
        ]
        n_vs = len(c1["C1a_gt_full1024"]["val_samples"])
        for idx in range(n_vs):
            base_row = c1["C1a_gt_full1024"]["val_samples"][idx]
            lines.append(f"### Val Sample #{idx} (`{base_row['lang']}`)")
            lines.append(f"- **Prompt**: `{_clean_md_cell(base_row['prompt'])}`")
            lines.append(f"- **GT_Ref**: `{_clean_md_cell(base_row['reference_text'])}`")
            lines.append("")
            lines.append("| Arm | `RT` | `NonStut` | Decoded Output |")
            lines.append("|---|---:|---:|---|")
            for c1_k in ("C1a_gt_full1024", "C1b_gt_coarse128"):
                if idx < len(c1[c1_k].get("val_samples", [])):
                    r = c1[c1_k]["val_samples"][idx]
                    lines.append(
                        f"| `{c1_k}` | `{r['mean_rt_cos']:.3f}` | `{_fmt_pct(r['non_stutter'])}` | "
                        f"`{_clean_md_cell(r['answer_text'])}` |"
                    )
            for a in c2_arms:
                if idx < len(a.get("val_samples", [])):
                    r = a["val_samples"][idx]
                    lines.append(
                        f"| `{a['arm']}` | `{r['mean_rt_cos']:.3f}` | `{_fmt_pct(r['non_stutter'])}` | "
                        f"`{_clean_md_cell(r['answer_text'])}` |"
                    )
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & Main Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Corpus Callosum Manifold-Snap & Oracle Ceiling Diagnostic Probe (#136)"
    )
    p.add_argument(
        "--v6_ckpt",
        type=str,
        default="checkpoints/p5_v63_a2_v46_10k/phase5_v6_reasoning_step_010000.safetensors",
    )
    p.add_argument(
        "--principal_basis_path",
        type=str,
        default="checkpoints/p5_v63_a2_v46_10k/principal_basis_v6.pt",
    )
    p.add_argument("--p1_ckpt", type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")
    p.add_argument("--p4_ckpt", type=str, default="checkpoints/p4_v43_simplex_1p6m")
    p.add_argument(
        "--v46_adapter",
        "--v46_adapters_path",
        dest="v46_adapter",
        type=str,
        default="checkpoints/p4_v46_cartridge_left_brain/phase4_v46_cartridge_adapters_bf16.safetensors",
    )
    p.add_argument(
        "--cartridge_dir",
        "--v46_cartridge_dir",
        dest="cartridge_dir",
        type=str,
        default="checkpoints/p15_cartridge_omni16k",
    )
    p.add_argument(
        "--pca_basis",
        "--pca_basis_path",
        dest="pca_basis",
        type=str,
        default="checkpoints/p4_v44_gta_cache/pca_basis_v44.pt",
    )
    p.add_argument(
        "--arm1_micro_ckpt",
        type=str,
        default="checkpoints/corpus_callosum_v0_135/callosum_full_u_indep4_micro.pt",
    )
    p.add_argument(
        "--arm1_macro_ckpt",
        type=str,
        default="checkpoints/corpus_callosum_v0_135/callosum_full_u_indep4_macro.pt",
    )
    p.add_argument(
        "--data_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument(
        "--cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/callosum_v0_states_cache.pt",
    )
    p.add_argument(
        "--ref_report_json",
        type=str,
        default="experiments/phase5_v6_reasoning/results/corpus_callosum_v0_135/callosum_v0_report.json",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/callosum_manifold_snap_136",
    )
    p.add_argument("--v46_zh_k128_mode", type=str, default="exact", choices=["exact", "coarse"])
    p.add_argument("--v46_lora_r", type=int, default=16)
    p.add_argument("--v46_lora_alpha", type=float, default=16.0)
    p.add_argument("--v46_prior_weight", type=float, default=0.1)
    p.add_argument("--n_val_turns", type=int, default=400)
    p.add_argument("--n_cl_prompts", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--chunk_size", type=int, default=16384)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--k_simplex_rerank", type=int, default=4)
    p.add_argument("--soft_tau", type=float, default=0.70)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic_tiny", action="store_true")
    return p


def _load_ref_arm1_metrics(ref_report_json: Optional[str]) -> Optional[Dict[str, Any]]:
    if not ref_report_json or not os.path.isfile(ref_report_json):
        return None
    try:
        with open(ref_report_json, "r", encoding="utf-8") as f:
            rep = json.load(f)
        for arm in rep.get("arms", []):
            if arm.get("arm") == "callosum_full_u_indep4":
                return dict(arm.get("val_closed_loop", {}))
    except Exception:
        return None
    return None


def run_callosum_manifold_snap_probe(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the full C1 + C3 + C2 diagnostic probe and write JSON + Markdown reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    device = torch.device("cpu") if args.synthetic_tiny else resolve_s0_device(args.device)
    use_bf16 = bool(device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()

    print(
        f"[ManifoldSnap136] device={device} synthetic_tiny={args.synthetic_tiny} "
        f"flow_steps={args.flow_steps} soft_tau={args.soft_tau} seed={args.seed}",
        flush=True,
    )

    if args.synthetic_tiny:
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=int(args.seed))
        encoder = syn["encoder"]
        planner: Phase5V6ReasoningPlanner = syn["planner"]
        left_bundle = syn["left_bundle"]
        records = syn["records"]
        thresholds = syn["thresholds"]
        eff_n_val = min(int(args.n_val_turns), 4)
        eff_n_cl = min(int(args.n_cl_prompts), 4)
        eff_flow_steps = min(int(args.flow_steps), 2)
        eff_k_rerank = 1
        eff_c1b_k = min(32, int(planner.d_z) // 2)
        cache = build_or_load_callosum_state_cache(
            cache_path="",
            records=records,
            planner=planner,
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            n_val_turns=eff_n_val,
            n_cl_prompts=eff_n_cl,
            extract_batch_size=4,
            use_bf16=False,
            seed=int(args.seed),
            rebuild=True,
        )
        arm1_micro = CorpusCallosumReadoutV1(
            mode="full_u_indep4",
            d_z=int(planner.d_z),
            cond_dim=int(planner.cond_dim),
            hidden_dim=int(planner.cond_dim),
            principal_rank=int(planner.principal_rank),
            num_modes=int(planner.num_modes),
            num_layers=1,
            train_ode_steps=2,
        ).to(device).eval()
        arm1_macro = CorpusCallosumReadoutV1(
            mode="full_u_indep4",
            d_z=int(planner.d_z),
            cond_dim=int(planner.cond_dim),
            hidden_dim=int(planner.cond_dim),
            principal_rank=int(planner.principal_rank),
            num_modes=int(planner.num_modes),
            num_layers=1,
            train_ode_steps=2,
        ).to(device).eval()
        ref_arm1 = None
    else:
        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"]
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

        pca_basis = attach_p4_pca_basis_if_present(left_bundle, args.p4_ckpt, device)
        if pca_basis is None and args.pca_basis and os.path.isfile(args.pca_basis):
            pca_basis = PrincipalSubspaceBasis.load(args.pca_basis, device=device)
            left_bundle["pca"] = pca_basis
            print(f"[ManifoldSnap136] Loaded PCA basis from {args.pca_basis}", flush=True)

        v46_ns = argparse.Namespace(
            v46_adapters_path=args.v46_adapter,
            v46_cartridge_dir=args.cartridge_dir,
            v46_zh_k128_mode=args.v46_zh_k128_mode,
            v46_lora_r=args.v46_lora_r,
            v46_lora_alpha=args.v46_lora_alpha,
            v46_prior_weight=args.v46_prior_weight,
        )
        if args.v46_adapter or args.cartridge_dir:
            attach_v46_cartridge_if_configured(left_bundle, v46_ns, device)

        v6_bundle = load_phase5_v6_planner(args.v6_ckpt, device=device)
        planner = v6_bundle["planner"]
        thresholds = {
            "need_think_threshold": float(v6_bundle["need_think_threshold"]),
            "think_stop_threshold": float(v6_bundle["think_stop_threshold"]),
            "beat_stop_threshold": float(v6_bundle["beat_stop_threshold"]),
            "turn_stop_threshold": float(v6_bundle["turn_stop_threshold"]),
        }

        # Lock whitener to frozen #098 Left Brain + Principal-128 basis
        d_z_w = int(planner.whitener.d_z)
        planner.whitener.g_mean.copy_(
            left_bundle["stats"]["g_mean"].detach().to(device=device, dtype=torch.float32).reshape(d_z_w)
        )
        planner.whitener.g_std.copy_(
            left_bundle["stats"]["g_std"].detach().to(device=device, dtype=torch.float32).reshape(d_z_w)
        )
        if args.principal_basis_path and os.path.isfile(args.principal_basis_path):
            cached_pb = torch.load(args.principal_basis_path, map_location="cpu", weights_only=False)
            c_basis = cached_pb.get("principal_basis")
            if isinstance(c_basis, torch.Tensor) and tuple(c_basis.shape) == (
                d_z_w,
                int(planner.whitener.principal_rank),
            ):
                planner.whitener.principal_basis.copy_(c_basis.to(device=device, dtype=torch.float32))
                if "principal_singular_vals" in cached_pb:
                    planner.whitener.principal_singular_vals.copy_(
                        cached_pb["principal_singular_vals"].to(device=device, dtype=torch.float32)
                    )
                print(
                    f"[ManifoldSnap136] Loaded principal_basis from {args.principal_basis_path}",
                    flush=True,
                )

        records = load_cot_jsonl_records(args.data_path)
        eff_n_val = int(args.n_val_turns)
        eff_n_cl = int(args.n_cl_prompts)
        eff_flow_steps = int(args.flow_steps)
        eff_k_rerank = int(args.k_simplex_rerank)
        eff_c1b_k = 128

        if not os.path.isfile(args.cache_path):
            raise FileNotFoundError(
                f"Cached #135 Right-Brain states not found at {args.cache_path}"
            )
        cache = build_or_load_callosum_state_cache(
            cache_path=args.cache_path,
            records=records,
            planner=planner,
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            n_val_turns=eff_n_val,
            n_cl_prompts=eff_n_cl,
            extract_batch_size=32,
            use_bf16=use_bf16,
            seed=int(args.seed),
            rebuild=False,
        )
        arm1_micro = CorpusCallosumReadoutV1.load_checkpoint(
            args.arm1_micro_ckpt, device=device
        ).eval()
        arm1_macro = CorpusCallosumReadoutV1.load_checkpoint(
            args.arm1_macro_ckpt, device=device
        ).eval()
        ref_arm1 = _load_ref_arm1_metrics(args.ref_report_json)

    # Freeze everything strictly
    planner.eval()
    for p in planner.parameters():
        p.requires_grad_(False)
    for p in arm1_micro.parameters():
        p.requires_grad_(False)
    for p in arm1_macro.parameters():
        p.requires_grad_(False)

    use_bil = bool(planner.use_bilingual_chunker)
    eval_args = argparse.Namespace(
        seed=int(args.seed),
        bf16=use_bf16,
        cl_batch_size=4 if args.synthetic_tiny else 8,
        flow_steps=eff_flow_steps,
        k_simplex_rerank=eff_k_rerank,
        max_think_beats=min(2, int(planner.max_think_beats))
        if args.synthetic_tiny
        else max(8, int(planner.max_think_beats)),
        max_sentences=2 if args.synthetic_tiny else 4,
        max_beats_per_sent=3 if args.synthetic_tiny else 8,
        max_sent_chars=64 if args.synthetic_tiny else (120 if use_bil else 88),
        max_ctx_len=48 if args.synthetic_tiny else 96,
        max_active_len=96 if args.synthetic_tiny else 192,
    )

    val_cl_prompts = cache["val_cl_prompts"]
    _, val_recs = split_train_val_records(records, n_val_turns=eff_n_val, seed=int(args.seed))
    val_sents_lookup = {r["prompt_text"]: list(r["ans_sents"]) for r in val_recs}

    val_gt_items: List[Dict[str, Any]] = []
    for idx, p_rec in enumerate(val_cl_prompts):
        ctx_txt = p_rec["ctx_text"]
        sents = val_sents_lookup.get(ctx_txt) or [p_rec["target_text"]]
        val_gt_items.append(
            {
                "tag": f"val_{idx:02d}",
                "lang": str(p_rec.get("lang", "en")),
                "prompt": ctx_txt,
                "ans_sents": sents,
            }
        )

    showcase_gt_items: List[Dict[str, Any]] = []
    for meta in CURATED_BILINGUAL_SHOWCASE_PROMPTS:
        showcase_gt_items.append(
            {
                "tag": meta["tag"],
                "lang": meta["lang"],
                "prompt": meta["prompt"],
                "ans_sents": list(CURATED_SHOWCASE_REFERENCE_ANSWERS[meta["tag"]]),
            }
        )

    # ------------------------------------------------------------------
    # Step 1: C3 Off-Manifold Distance & Hubness Audit (Builds Disjoint Train Banks)
    # ------------------------------------------------------------------
    print("[ManifoldSnap136] Running C3 off-manifold distance & hubness audit...", flush=True)
    t_c3 = time.perf_counter()
    c3_micro, micro_train_bank = audit_off_manifold_and_hubness(
        train_bucket=cache["train"]["micro"],
        val_bucket=cache["val"]["micro"],
        whitener=planner.whitener,
        arm0_head=planner.micro_flow_head,
        arm1_head=arm1_micro,
        device=device,
        flow_steps=eff_flow_steps,
        batch_size=int(args.batch_size),
        chunk_size=int(args.chunk_size),
        seed=int(args.seed),
    )
    c3_macro, macro_train_bank = audit_off_manifold_and_hubness(
        train_bucket=cache["train"]["macro"],
        val_bucket=cache["val"]["macro"],
        whitener=planner.whitener,
        arm0_head=planner.macro_flow_head,
        arm1_head=arm1_macro,
        device=device,
        flow_steps=eff_flow_steps,
        batch_size=int(args.batch_size),
        chunk_size=int(args.chunk_size),
        seed=int(args.seed) + 29,
    )
    c3_results = {
        "elapsed_s": float(time.perf_counter() - t_c3),
        "micro": c3_micro,
        "macro": c3_macro,
    }
    print(
        f"[C3 DONE] ({c3_results['elapsed_s']:.1f}s) "
        f"Micro Arm1 p128 nn_cos128={c3_micro['sources']['arm1_callosum_full_u']['principal_128']['nn_cos_128']['mean']:.3f} "
        f"top10_hub={_fmt_pct(c3_micro['sources']['arm1_callosum_full_u']['principal_128']['top10_hub_share'])}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 2: C1 Oracle GT Closed-Loop Ceiling (C1a Full-1024 vs C1b Coarse-128)
    # ------------------------------------------------------------------
    print("[ManifoldSnap136] Running C1 oracle GT closed-loop ceiling...", flush=True)
    c1_results = evaluate_oracle_gt_closed_loop(
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        val_gt_items=val_gt_items,
        showcase_gt_items=showcase_gt_items,
        eval_args=eval_args,
        device=device,
        c1b_coarse_k=eff_c1b_k,
    )

    # ------------------------------------------------------------------
    # Step 3: C2 Closed-Loop Manifold-Snap Arms (coarse_proj_k=None)
    # ------------------------------------------------------------------
    print("[ManifoldSnap136] Running C2 closed-loop manifold-snap arms...", flush=True)
    c2_specs = (
        {
            "arm": "C2_NoTrunc",
            "snap_enabled": False,
            "tau": 0.0,
            "use_tabu": False,
            "per_turn_prompt_aug": False,
        },
        {
            "arm": "C2a_HardTrain1NN",
            "snap_enabled": True,
            "tau": 1.0,
            "use_tabu": False,
            "per_turn_prompt_aug": False,
        },
        {
            "arm": "C2b_TurnAugTabu1NN",
            "snap_enabled": True,
            "tau": 1.0,
            "use_tabu": True,
            "per_turn_prompt_aug": True,
        },
        {
            "arm": "C2c_SoftPull070",
            "snap_enabled": True,
            "tau": float(args.soft_tau),
            "use_tabu": False,
            "per_turn_prompt_aug": False,
        },
    )
    c2_results: List[Dict[str, Any]] = []
    for spec in c2_specs:
        mic_wrap = ManifoldSnapCallosumWrapper(
            base_head=arm1_micro,
            bank=micro_train_bank,
            snap_enabled=bool(spec["snap_enabled"]),
            tau=float(spec["tau"]),
            query_space="principal_128",
            use_tabu=bool(spec["use_tabu"]),
            chunk_size=int(args.chunk_size),
        )
        mac_wrap = ManifoldSnapCallosumWrapper(
            base_head=arm1_macro,
            bank=macro_train_bank,
            snap_enabled=bool(spec["snap_enabled"]),
            tau=float(spec["tau"]),
            query_space="principal_128",
            use_tabu=bool(spec["use_tabu"]),
            chunk_size=int(args.chunk_size),
        )
        res = evaluate_manifold_snap_closed_loop(
            arm_name=spec["arm"],
            planner=planner,
            micro_wrapper=mic_wrap,
            macro_wrapper=mac_wrap,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            val_prompts=val_cl_prompts,
            thresholds=thresholds,
            eval_args=eval_args,
            device=device,
            per_turn_prompt_aug=bool(spec["per_turn_prompt_aug"]),
        )
        c2_results.append(res)

    verdict = compute_diagnostic_verdict(
        c1_results=c1_results,
        c3_results=c3_results,
        c2_results=c2_results,
        ref_arm1=ref_arm1,
    )

    report: Dict[str, Any] = {
        "meta": {
            "device": str(device),
            "seed": int(args.seed),
            "flow_steps": int(eff_flow_steps),
            "soft_tau": float(args.soft_tau),
            "synthetic_tiny": bool(args.synthetic_tiny),
            "cache_path": str(args.cache_path),
            "total_elapsed_s": float(time.perf_counter() - t_total),
            **cache["meta"],
        },
        "c1_oracle_ceiling": c1_results,
        "c3_off_manifold_audit": c3_results,
        "c2_closed_loop_snap": c2_results,
        "ref_arm1_135": ref_arm1,
        "verdict": verdict,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "callosum_manifold_snap_report.json")
    md_path = os.path.join(args.out_dir, "callosum_manifold_snap_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_manifold_snap_markdown_report(report))
    print(
        f"[ManifoldSnap136 DONE] Verdict: {verdict['primary_case']} | "
        f"Wrote {json_path} and {md_path} ({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_callosum_manifold_snap_probe(args)


if __name__ == "__main__":
    main()
