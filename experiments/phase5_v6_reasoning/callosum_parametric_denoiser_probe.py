#!/usr/bin/env python3
"""Corpus Callosum Parametric Manifold Denoiser Probe (`Task #137`, Route 1 Step 1A).

0-CU local Apple Silicon MPS / CUDA / CPU gate before Step 1B Colab joint Right-Brain
unfreezing. Replaces `#136`'s non-generative 59,659-sentence 1-NN lookup bank with two
parametric, generative, differentiable unit-sphere manifold refiners (`ZERO` sentence lookup
table at inference!) evaluated on **pure Chinese full `1024-D` (`coarse_proj_k=None`,
`disable_pointer=True`)** closed-loop decoding:

  - `R0_NoRefiner_ZH1024`:
      Frozen `#135` Arm 1 (`CorpusCallosumReadoutV1(mode="full_u_indep4")`) with
      `coarse_proj_k=None`, `disable_pointer=True`, and zero manifold refiner.
  - `R1_GeodesicCFM` (`GeodesicCFMRefinerV1`):
      `#036` pure full-`1024-D` isotropic white-noise start $x_0 \\sim \\text{Unif}(S^{1023})$
      trained strictly on geodesic tangent velocity matching
      $v^* = \\text{Log}_{x_\\tau}(u_1) / \\max(1 - \\tau, 0.06)$ with ZERO endpoint cosine
      regression loss + Classifier-Free Guidance (`cfg_drop_prob=0.15`, `cfg_scale=1.5`).
  - `R2_ProductSubspace` (`ProductSubspaceProjectorV1`):
      Single-pass `#114`-safe orthogonal product-subspace sharpener (`G=16` blocks of `64-D`
      aligned to completed `Q_full` where blocks `0..1` = exact `Principal-128` and blocks
      `2..15` = `896-D` lexical tail, `C=256` learned unit sub-prototypes, $256^{16}$ novel
      combinations) using `#040` pre-normalized Straight-Through Top-1 sharpening and
      `KL(Uniform || mean_batch_probs)` prototype balance regularization.

Evaluates 3 explicit Step 1A -> Step 1B Colab readiness gates:
  - `Gate 1 (Fluency / Manifold Landing)`:
      `ZH_CL_RT >= 0.860` AND `>= R0_ZH_CL_RT + 0.050` AND `NonStut >= 0.95` AND `UTF8 == 1.0`.
  - `Gate 2 (True Generativity / Anti-Memorization)`:
      `verbatim_copy_rate (nn_cos_1024 > 0.98) < 0.05` (5%) on both Val micro & CL spoken beats.
  - `Gate 3 (Differentiable Joint-Train Readiness)`:
      `grad_flow_ok == True` (finite non-zero `||dL / du_rough|| > 0` through `refine_differentiable`).

Strict PyTorch MPS Safety (`#131` & `#137`):
  - ZERO `.index_copy_` calls.
  - ZERO unconditional `non_blocking=True` calls.
  - ZERO single-call `.to(device=..., dtype=torch.float64)` or `.double()` calls: all CPU->MPS
    transfers cast to `float32` on CPU BEFORE `.to(device=...)`.
  - All LayerNorms use `MPSafeLayerNorm`; all spherical, QR, and bank audit ops run in FP32.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from model.callosum_manifold_refiner_v1_task_137 import (
        GeodesicCFMRefinerV1,
        ParametricRefinerCallosumWrapper,
        ProductSubspaceProjectorV1,
        build_completed_orthogonal_basis,
        corrupt_off_manifold_mixture,
    )
except ModuleNotFoundError:
    from model.callosum_manifold_refiner_v1 import (
        GeodesicCFMRefinerV1,
        ParametricRefinerCallosumWrapper,
        ProductSubspaceProjectorV1,
        build_completed_orthogonal_basis,
        corrupt_off_manifold_mixture,
    )

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import (
    CURATED_SHOWCASE_REFERENCE_ANSWERS,
    ManifoldSnapBank,
    _clean_md_cell,
    _fmt_opt_f3,
    _fmt_opt_pct,
    _summarize_dist,
    compute_hubness_metrics,
)
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    build_or_load_callosum_state_cache,
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _make_generator,
    _safe_mean,
    resolve_s0_device,
)
from model.corpus_callosum_v1 import (
    CorpusCallosumReadoutV1,
    attach_callosum_to_planner_ctx,
)
from model.phase5_v6_reasoning_deltanet import (
    Phase5V6ReasoningPlanner,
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
)


ZH_SHOWCASE_TAGS: Tuple[str, ...] = (
    "zh_direct_qa",
    "zh_logic_math",
    "zh_multihop_entity",
)

CURATED_ZH_SHOWCASE_PROMPTS: List[Dict[str, Any]] = [
    item for item in CURATED_BILINGUAL_SHOWCASE_PROMPTS if item["tag"] in ZH_SHOWCASE_TAGS
]


# ---------------------------------------------------------------------------
# 1. Pure Chinese Held-Out Val Prompt Selection & #136 Reference Loader
# ---------------------------------------------------------------------------


def select_pure_zh_cl_prompts(
    val_recs: Sequence[Dict[str, Any]],
    n_prompts: int = 16,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Select `n_prompts` pure Chinese (`lang == 'zh'`) closed-loop prompts strictly from `val_recs`."""
    zh = [r for r in val_recs if str(r.get("lang", "")).lower().startswith("zh")]
    rng = random.Random(int(seed) + 777)
    rng.shuffle(zh)

    chosen: List[Dict[str, Any]] = list(zh[: int(n_prompts)])
    if not chosen:
        chosen = list(val_recs[: int(n_prompts)])

    out: List[Dict[str, str]] = []
    for r in chosen:
        out.append(
            {
                "ctx_text": str(r["prompt_text"]),
                "target_text": " ".join(r["ans_sents"]).strip(),
                "lang": str(r.get("lang", "zh")),
                "domain": str(r.get("domain", "general")),
            }
        )
    return out


def load_ref_136_metrics(ref_136_json_path: Optional[str]) -> Optional[Dict[str, Any]]:
    """Load `#136` `C1a_gt_full1024`, `C2_NoTrunc`, and `C2a_HardTrain1NN` reference numbers if present."""
    if not ref_136_json_path or not os.path.isfile(ref_136_json_path):
        return None
    try:
        with open(ref_136_json_path, "r", encoding="utf-8") as f:
            rep = json.load(f)

        out: Dict[str, Any] = {}
        c1a = rep.get("c1_oracle_ceiling", {}).get("C1a_gt_full1024")
        if isinstance(c1a, dict):
            zh_sc = [
                r
                for r in c1a.get("showcase", [])
                if r.get("tag") in ZH_SHOWCASE_TAGS or r.get("lang") == "zh"
            ]
            out["C1a_gt_full1024"] = {
                "val_bilingual_metrics": c1a.get("val_metrics"),
                "zh_showcase_mean_rt_cos": _safe_mean(
                    [float(r["mean_rt_cos"]) for r in zh_sc if "mean_rt_cos" in r]
                ),
                "zh_showcase_non_stutter": _safe_mean(
                    [float(r["non_stutter"]) for r in zh_sc if "non_stutter" in r]
                ),
                "zh_showcase_by_tag": {str(r["tag"]): r for r in zh_sc if "tag" in r},
            }

        for arm_entry in rep.get("c2_closed_loop_snap", []):
            a_name = arm_entry.get("arm")
            if a_name in ("C2_NoTrunc", "C2a_HardTrain1NN", "C2b_TurnAugTabu1NN"):
                zh_sc = [
                    r
                    for r in arm_entry.get("showcase", [])
                    if r.get("tag") in ZH_SHOWCASE_TAGS or r.get("lang") == "zh"
                ]
                out[str(a_name)] = {
                    "val_bilingual_closed_loop": arm_entry.get("val_closed_loop"),
                    "zh_showcase_mean_rt_cos": _safe_mean(
                        [float(r["mean_rt_cos"]) for r in zh_sc if "mean_rt_cos" in r]
                    ),
                    "zh_showcase_non_stutter": _safe_mean(
                        [float(r["non_stutter"]) for r in zh_sc if "non_stutter" in r]
                    ),
                    "zh_showcase_by_tag": {str(r["tag"]): r for r in zh_sc if "tag" in r},
                }
        return out or None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. Self-Supervised Off-Manifold Denoiser Training (Arm R1 & Arm R2)
# ---------------------------------------------------------------------------


def _build_optimizer(
    refiner: nn.Module,
    lr: float,
    weight_decay: float = 1e-2,
) -> torch.optim.Optimizer:
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, param in refiner.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "codebooks" in name
            or "norm" in name
            or "emb" in name
            or "logits" in name
            or "scale" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=float(lr))


@torch.no_grad()
def _sample_inbatch_partner(
    u_clean_b: torch.Tensor,
    v_basis: torch.Tensor,
    nn_prob: float = 0.60,
) -> torch.Tensor:
    """Pick 60% in-batch Principal-128 nearest distinct neighbor + 40% random roll partner."""
    bsz = int(u_clean_b.size(0))
    if bsz <= 1:
        return u_clean_b
    c_128 = F.normalize(torch.matmul(u_clean_b, v_basis), p=2, dim=-1, eps=1e-6)
    sim_128 = torch.matmul(c_128, c_128.T)
    sim_full = torch.matmul(u_clean_b, u_clean_b.T)
    eye_b = torch.eye(bsz, device=u_clean_b.device, dtype=torch.bool)
    sim_128 = sim_128.masked_fill(eye_b | (sim_full > 0.995), -2.0)
    nn_idx = sim_128.argmax(dim=-1)
    u_partner_nn = u_clean_b[nn_idx]
    u_partner_rand = torch.roll(u_clean_b, shifts=1, dims=0)
    use_nn = torch.rand((bsz, 1), device=u_clean_b.device, dtype=torch.float32) < float(nn_prob)
    return torch.where(use_nn, u_partner_nn, u_partner_rand)


def train_parametric_refiner(
    refiner_kind: str,
    level_name: str,
    u_train_cpu: torch.Tensor,
    whitener: Any,
    d_z: int,
    principal_rank: int,
    hidden_dim: int,
    r1_num_layers: int,
    r1_eval_steps: int,
    r1_cfg_scale: float,
    r2_num_groups: int,
    r2_num_codes: int,
    r2_temp: float,
    r2_balance_weight: float,
    steps: int,
    batch_size: int,
    lr: float,
    corrupt_mix_max: float,
    corrupt_noise_min: float,
    corrupt_noise_max: float,
    corrupt_tail_damp_prob: float,
    device: torch.device,
    seed: int = 42,
) -> Tuple[Union[GeodesicCFMRefinerV1, ProductSubspaceProjectorV1], Dict[str, Any]]:
    """Train `GeodesicCFMRefinerV1` (`r1`) or `ProductSubspaceProjectorV1` (`r2`) on `u_gt`."""
    set_seed(int(seed))
    whitener_dev = whitener.to(device)
    pb_dev = whitener_dev.principal_basis.detach().float().to(device=device)

    kind_s = str(refiner_kind).strip().lower()
    if kind_s == "r1":
        refiner: Union[GeodesicCFMRefinerV1, ProductSubspaceProjectorV1] = GeodesicCFMRefinerV1(
            d_z=d_z,
            principal_rank=principal_rank,
            hidden_dim=hidden_dim,
            num_layers=r1_num_layers,
            cfg_drop_prob=0.15,
            tau_max=0.98,
            min_one_minus_tau=0.06,
            default_steps=r1_eval_steps,
            default_cfg_scale=r1_cfg_scale,
            principal_basis=pb_dev,
        ).to(device)
    elif kind_s == "r2":
        q_full = build_completed_orthogonal_basis(pb_dev, seed=13701)
        refiner = ProductSubspaceProjectorV1(
            d_z=d_z,
            principal_rank=principal_rank,
            num_groups=r2_num_groups,
            num_codes=r2_num_codes,
            hidden_dim=hidden_dim,
            temp=r2_temp,
            balance_weight=r2_balance_weight,
            principal_basis=pb_dev,
            q_basis=q_full,
        ).to(device)
        n_init = min(4096, int(u_train_cpu.size(0)))
        refiner.init_group_energy_from_samples(u_train_cpu[:n_init].detach().cpu().float())
    else:
        raise ValueError(f"Unsupported refiner_kind={refiner_kind!r}; expected 'r1' or 'r2'")

    refiner.train()
    n_samples = int(u_train_cpu.size(0))
    eff_bs = max(2, min(int(batch_size), n_samples))
    non_block = device.type == "cuda"

    optimizer = _build_optimizer(refiner, lr=float(lr), weight_decay=1e-2)
    warmup_steps = max(1, min(120, int(steps) // 10))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(int(steps) - warmup_steps, 1))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    rng_gen = torch.Generator(device="cpu")
    rng_gen.manual_seed(int(seed) + 13711)
    t0 = time.perf_counter()
    log_every = max(1, int(steps) // 5)
    loss_hist: List[float] = []
    last_metrics: Dict[str, float] = {}

    for step_i in range(1, int(steps) + 1):
        idx = torch.randint(0, n_samples, (eff_bs,), generator=rng_gen)
        u_clean_b = F.normalize(
            u_train_cpu[idx].float().to(device=device, non_blocking=non_block),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        u_partner_b = _sample_inbatch_partner(u_clean_b, pb_dev, nn_prob=0.60)
        u_noisy_b = corrupt_off_manifold_mixture(
            u_clean=u_clean_b,
            u_partner=u_partner_b,
            mix_max=corrupt_mix_max,
            noise_min=corrupt_noise_min,
            noise_max=corrupt_noise_max,
            principal_basis=pb_dev,
            tail_damp_prob=corrupt_tail_damp_prob,
        )

        optimizer.zero_grad(set_to_none=True)
        loss, metrics = refiner.compute_loss(
            u_clean=u_clean_b,
            u_noisy=u_noisy_b,
            whitener=whitener_dev,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), max_norm=1.0)
        optimizer.step()
        if isinstance(refiner, ProductSubspaceProjectorV1):
            refiner.retract_codebooks_()
        scheduler.step()

        last_metrics = metrics
        loss_hist.append(float(metrics.get("loss_total", 0.0)))
        if step_i == 1 or step_i == int(steps) or (step_i % log_every == 0):
            print(
                f"[Train:{kind_s.upper()}:{level_name}] step={step_i}/{steps} "
                f"loss={metrics.get('loss_total', 0.0):.4f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    refiner.eval()
    n_tail = max(1, min(50, len(loss_hist)))
    train_info = {
        "refiner_kind": kind_s,
        "level": level_name,
        "steps": int(steps),
        "batch_size": int(eff_bs),
        "lr": float(lr),
        "elapsed_s": float(time.perf_counter() - t0),
        "initial_loss": float(loss_hist[0]) if loss_hist else 0.0,
        "final_loss_mean": _safe_mean(loss_hist[-n_tail:]),
        "last_metrics": last_metrics,
        "n_params": int(sum(p.numel() for p in refiner.parameters())),
    }
    return refiner, train_info


# ---------------------------------------------------------------------------
# 3. Val Latent Audit, R2 Subspace Entropy & Gate 3 Differentiability Audit
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_arm1_top1_val_predictions(
    arm1_head: CorpusCallosumReadoutV1,
    val_bucket: Dict[str, torch.Tensor],
    whitener: Any,
    device: torch.device,
    flow_steps: int = 8,
    batch_size: int = 256,
    seed: int = 42,
) -> torch.Tensor:
    """Extract top-1 `u_pred` (`(N_val, D)`) from frozen `#135` Arm 1 head on cached Val states."""
    arm1_head.eval()
    n_total = int(val_bucket["cond"].size(0))
    gen = _make_generator(device, int(seed) + 13721)
    step = max(1, int(batch_size))
    u_parts: List[torch.Tensor] = []

    for st in range(0, n_total, step):
        ed = min(st + step, n_total)
        cond_b = val_bucket["cond"][st:ed].float().to(device=device)
        u_prev_raw = val_bucket["u_prev"][st:ed].float().to(device=device)
        has_prev_b = val_bucket["has_prev"][st:ed].bool().to(device=device)
        u_prev_b = torch.where(has_prev_b.unsqueeze(-1), u_prev_raw, torch.zeros_like(u_prev_raw))
        u_macro_b = val_bucket["u_macro"][st:ed].float().to(device=device)

        out = arm1_head.sample(
            cond=cond_b,
            whitener=whitener,
            u_prev=u_prev_b,
            u_macro=u_macro_b,
            steps=int(flow_steps),
            deterministic=False,
            generator=gen,
        )
        u_parts.append(out["u_pred"].detach().cpu().float())

    return F.normalize(torch.cat(u_parts, dim=0), p=2, dim=-1, eps=1e-6)


def compute_subspace_code_usage_metrics(
    hard_idx: torch.Tensor,
    num_codes: int,
    num_principal_groups: int = 2,
) -> Dict[str, Any]:
    """Compute active code perplexity & normalized Shannon entropy across `G` subspaces."""
    if hard_idx.ndim != 2 or hard_idx.numel() == 0:
        return {
            "num_groups": 0,
            "num_codes": int(num_codes),
            "active_code_perplexity": 0.0,
            "normalized_code_entropy": 0.0,
            "min_subspace_perplexity": 0.0,
            "mean_active_codes_per_subspace": 0.0,
            "principal_subspaces_perplexity": 0.0,
            "tail_subspaces_perplexity": 0.0,
        }

    idx_cpu = hard_idx.detach().cpu().long()
    n_q, n_g = int(idx_cpu.size(0)), int(idx_cpu.size(1))
    log_c = math.log(float(max(int(num_codes), 2)))

    ppls: List[float] = []
    norm_ents: List[float] = []
    active_counts: List[float] = []

    for g in range(n_g):
        counts = torch.bincount(idx_cpu[:, g].clamp(0, int(num_codes) - 1), minlength=int(num_codes)).float()
        active_c = float((counts > 0).sum().item())
        probs = counts / float(max(n_q, 1))
        nz = probs[probs > 0.0]
        ent = float(-(nz * torch.log(nz)).sum().item()) if nz.numel() > 0 else 0.0
        ppls.append(math.exp(ent))
        norm_ents.append(ent / log_c)
        active_counts.append(active_c)

    n_prin = max(0, min(int(num_principal_groups), n_g))
    prin_ppl = _safe_mean(ppls[:n_prin]) if n_prin > 0 else _safe_mean(ppls)
    tail_ppl = _safe_mean(ppls[n_prin:]) if n_prin < n_g else _safe_mean(ppls)
    return {
        "num_groups": int(n_g),
        "num_codes": int(num_codes),
        "active_code_perplexity": _safe_mean(ppls),
        "normalized_code_entropy": _safe_mean(norm_ents),
        "min_subspace_perplexity": float(min(ppls)) if ppls else 0.0,
        "mean_active_codes_per_subspace": _safe_mean(active_counts),
        "principal_subspaces_perplexity": prin_ppl,
        "tail_subspaces_perplexity": tail_ppl,
    }


@torch.no_grad()
def evaluate_arm_on_val_latent(
    u_rough_cpu: torch.Tensor,
    u_gt_cpu: torch.Tensor,
    refiner: Optional[Union[GeodesicCFMRefinerV1, ProductSubspaceProjectorV1]],
    whitener: Any,
    train_bank: ManifoldSnapBank,
    device: torch.device,
    refiner_kwargs: Optional[Dict[str, Any]] = None,
    batch_size: int = 256,
    chunk_size: int = 16384,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate refined latent predictions on Val against GT & disjoint Train bank (post-hoc audit)."""
    n_val, d_z = int(u_rough_cpu.size(0)), int(u_rough_cpu.size(1))
    u_gt_n = F.normalize(u_gt_cpu.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    r_kwargs = dict(refiner_kwargs or {})
    step = max(1, int(batch_size))
    gen = _make_generator(device, int(seed) + 13731)

    if refiner is None:
        u_eval_cpu = F.normalize(u_rough_cpu.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
        r2_hard_idx: Optional[torch.Tensor] = None
    else:
        refiner.eval()
        u_parts: List[torch.Tensor] = []
        idx_parts: List[torch.Tensor] = []
        for st in range(0, n_val, step):
            ed = min(st + step, n_val)
            u_b = u_rough_cpu[st:ed].float().to(device=device)
            if isinstance(refiner, ProductSubspaceProjectorV1):
                det = refiner.forward_details(u_b, hard=bool(r_kwargs.get("hard", True)))
                u_parts.append(det["u_out"].detach().cpu().float())
                idx_parts.append(det["hard_idx"].detach().cpu().long())
            else:
                u_ref = refiner.refine(
                    u_rough=u_b,
                    whitener=whitener,
                    generator=gen,
                    **r_kwargs,
                )
                u_parts.append(u_ref.detach().cpu().float())
        u_eval_cpu = F.normalize(torch.cat(u_parts, dim=0), p=2, dim=-1, eps=1e-6)
        r2_hard_idx = torch.cat(idx_parts, dim=0) if idx_parts else None

    pb_cpu = train_bank.principal_basis.detach().cpu().float()
    q_eval_128 = F.normalize(torch.matmul(u_eval_cpu, pb_cpu), p=2, dim=-1, eps=1e-6)
    q_gt_128 = F.normalize(torch.matmul(u_gt_n, pb_cpu), p=2, dim=-1, eps=1e-6)

    wht_cos_to_gt = float((u_eval_cpu * u_gt_n).sum(dim=-1).mean().item())
    cos128_to_gt = float((q_eval_128 * q_gt_128).sum(dim=-1).mean().item())

    # Post-hoc 1-NN audit strictly against disjoint Train bank in full_1024 and principal_128
    nn_idx_1024_parts: List[torch.Tensor] = []
    nn_cos_1024_parts: List[torch.Tensor] = []
    nn_cos_128_parts: List[torch.Tensor] = []

    for st in range(0, n_val, step):
        ed = min(st + step, n_val)
        q_chunk = u_eval_cpu[st:ed].float().to(device=train_bank.device)
        res_full = train_bank.query_1nn(q_chunk, space="full_1024", chunk_size=chunk_size)
        res_p128 = train_bank.query_1nn(q_chunk, space="principal_128", chunk_size=chunk_size)
        nn_idx_1024_parts.append(res_full["nn_idx"].detach().cpu().long())
        nn_cos_1024_parts.append(res_full["nn_cos_1024"].detach().cpu().float())
        nn_cos_128_parts.append(res_p128["nn_cos_128"].detach().cpu().float())

    nn_idx_1024 = torch.cat(nn_idx_1024_parts, dim=0)
    nn_cos_1024 = torch.cat(nn_cos_1024_parts, dim=0)
    nn_cos_128 = torch.cat(nn_cos_128_parts, dim=0)

    verbatim_copy_rate = float((nn_cos_1024 > 0.98).float().mean().item())
    hub = compute_hubness_metrics(nn_idx_1024)

    subspace_metrics: Optional[Dict[str, Any]] = None
    active_code_ppl: Optional[float] = None
    norm_code_ent: Optional[float] = None
    if isinstance(refiner, ProductSubspaceProjectorV1) and r2_hard_idx is not None:
        n_prin_g = max(1, refiner.principal_rank // max(refiner.d_g, 1))
        subspace_metrics = compute_subspace_code_usage_metrics(
            hard_idx=r2_hard_idx,
            num_codes=refiner.num_codes,
            num_principal_groups=n_prin_g,
        )
        active_code_ppl = float(subspace_metrics["active_code_perplexity"])
        norm_code_ent = float(subspace_metrics["normalized_code_entropy"])

    return {
        "n_val": int(n_val),
        "n_train_bank": int(train_bank.n_bank),
        "d_z": int(d_z),
        "wht_cos_to_gt": wht_cos_to_gt,
        "cos128_to_gt": cos128_to_gt,
        "nn_cos_1024_to_train_bank": _summarize_dist(nn_cos_1024),
        "nn_cos_128_to_train_bank": _summarize_dist(nn_cos_128),
        "verbatim_copy_rate": verbatim_copy_rate,
        "unique_nearest_ids": int(hub["unique_bank_ids"]),
        "unique_nearest_ratio": float(hub["unique_ratio"]),
        "top1_hub_share": float(hub["top1_hub_share"]),
        "top10_hub_share": float(hub["top10_hub_share"]),
        "normalized_nearest_entropy": float(hub["normalized_entropy"]),
        "active_code_perplexity": active_code_ppl,
        "normalized_code_entropy": norm_code_ent,
        "subspace_usage": subspace_metrics,
    }


def verify_refiner_grad_flow(
    refiner: Optional[Union[GeodesicCFMRefinerV1, ProductSubspaceProjectorV1]],
    u_rough_sample: torch.Tensor,
    u_gt_sample: torch.Tensor,
    whitener: Any,
    device: torch.device,
    diff_steps: int = 6,
    diff_cfg_scale: float = 1.2,
) -> Dict[str, Any]:
    """Verify Gate 3 differentiable gradient flow `||dL / du_rough|| > 0` for Step 1B readiness."""
    b_g = min(16, int(u_rough_sample.size(0)))
    u_leaf = (
        F.normalize(
            u_rough_sample[:b_g].detach().float().to(device=device),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        .detach()
        .requires_grad_(True)
    )
    u_tgt = F.normalize(
        u_gt_sample[:b_g].detach().float().to(device=device),
        p=2,
        dim=-1,
        eps=1e-6,
    )

    if refiner is None:
        u_diff = F.normalize(u_leaf, p=2, dim=-1, eps=1e-6)
    else:
        refiner.eval()
        if isinstance(refiner, GeodesicCFMRefinerV1):
            u_diff = refiner.refine_differentiable(
                u_rough=u_leaf,
                whitener=whitener,
                steps=int(diff_steps),
                cfg_scale=float(diff_cfg_scale),
            )
        else:
            u_diff = refiner.refine_differentiable(
                u_rough=u_leaf,
                whitener=whitener,
                hard=True,
            )

    probe_loss = (1.0 - (u_diff * u_tgt).sum(dim=-1)).mean()
    probe_loss.backward()

    grad = u_leaf.grad
    if refiner is not None:
        refiner.zero_grad(set_to_none=True)

    if grad is None:
        return {
            "grad_flow_ok": False,
            "all_finite": False,
            "mean_grad_norm": 0.0,
            "min_grad_norm": 0.0,
            "nonzero_row_frac": 0.0,
        }

    all_finite = bool(torch.isfinite(grad).all().item())
    row_norms = grad.detach().float().norm(p=2, dim=-1)
    mean_norm = float(row_norms.mean().item()) if all_finite else 0.0
    min_norm = float(row_norms.min().item()) if all_finite else 0.0
    nz_frac = float((row_norms > 1e-9).float().mean().item()) if all_finite else 0.0
    ok = bool(all_finite and mean_norm > 1e-8 and nz_frac == 1.0)
    return {
        "grad_flow_ok": ok,
        "all_finite": all_finite,
        "mean_grad_norm": mean_norm,
        "min_grad_norm": min_norm,
        "nonzero_row_frac": nz_frac,
    }


# ---------------------------------------------------------------------------
# 4. Pure Chinese Full-1024 Closed-Loop Evaluator (ZERO Sentence Bank!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _audit_spoken_u_against_train_bank(
    spoken_u_list: Sequence[torch.Tensor],
    train_bank: ManifoldSnapBank,
    chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Post-hoc audit of closed-loop spoken `u_refined` vectors against the 59,659 Train bank."""
    valid_tensors = [u for u in spoken_u_list if u.numel() > 0]
    if not valid_tensors:
        return {
            "n_spoken_beats_audited": 0,
            "verbatim_train_copy_rate": 0.0,
            "spoken_nn_cos_1024_mean": 0.0,
            "spoken_nn_cos_1024_p50": 0.0,
            "spoken_nn_cos_1024_p90": 0.0,
            "spoken_unique_nearest_ratio": 0.0,
            "spoken_top10_hub_share": 0.0,
        }
    u_all = F.normalize(torch.cat(valid_tensors, dim=0).float(), p=2, dim=-1, eps=1e-6)
    res = train_bank.query_1nn(
        u_all.float().to(device=train_bank.device),
        space="full_1024",
        chunk_size=chunk_size,
    )
    nn_cos = res["nn_cos_1024"].detach().cpu().float()
    nn_idx = res["nn_idx"].detach().cpu().long()
    dist = _summarize_dist(nn_cos)
    hub = compute_hubness_metrics(nn_idx)
    vcr = float((nn_cos > 0.98).float().mean().item())
    return {
        "n_spoken_beats_audited": int(u_all.size(0)),
        "verbatim_train_copy_rate": vcr,
        "spoken_nn_cos_1024_mean": float(dist["mean"]),
        "spoken_nn_cos_1024_p50": float(dist["p50"]),
        "spoken_nn_cos_1024_p90": float(dist["p90"]),
        "spoken_unique_nearest_ratio": float(hub["unique_ratio"]),
        "spoken_top10_hub_share": float(hub["top10_hub_share"]),
    }


def _extract_active_spoken_u(
    recorded_steps: Sequence[torch.Tensor],
    beat_traces: Sequence[Dict[str, Any]],
) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    for u_step, tr in zip(recorded_steps, beat_traces):
        act = tr.get("active_mask")
        if isinstance(act, torch.Tensor) and act.numel() == u_step.size(0):
            m = act.bool().cpu()
            if bool(m.any().item()):
                out.append(u_step[m].detach().cpu().float())
        else:
            out.append(u_step.detach().cpu().float())
    return out


@torch.no_grad()
def evaluate_parametric_arm_zh_closed_loop(
    arm_name: str,
    planner: Phase5V6ReasoningPlanner,
    micro_wrapper: ParametricRefinerCallosumWrapper,
    macro_wrapper: ParametricRefinerCallosumWrapper,
    micro_train_bank_for_posthoc_audit: ManifoldSnapBank,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_zh_prompts: Sequence[Dict[str, str]],
    thresholds: Dict[str, float],
    eval_args: argparse.Namespace,
    device: torch.device,
    chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Run one parametric arm (`coarse_proj_k=None`, `disable_pointer=True`) on ZH Showcase + ZH Val."""
    t0 = time.perf_counter()
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    num_rounds = int(lb_cfg.get("num_rounds", 4))
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = int(getattr(eval_args, "flow_steps", 8))

    showcase_rows: List[Dict[str, Any]] = []
    sc_spoken_u: List[torch.Tensor] = []

    n_p = len(val_zh_prompts)
    prompt_strs = [p["ctx_text"] for p in val_zh_prompts]
    tgt_strs = [p["target_text"] for p in val_zh_prompts]
    chunk_bs = max(1, min(8, int(getattr(eval_args, "cl_batch_size", 8))))
    max_total_beats = min(12, max(4, int(eval_args.max_sentences) * 3))

    nat_texts: List[str] = []
    turn_stopped_all: List[bool] = []
    stop_beats_all: List[int] = []
    all_rt_cos: List[float] = []
    ans_u_traces_all: List[List[torch.Tensor]] = []
    val_spoken_u: List[torch.Tensor] = []
    val_samples: List[Dict[str, Any]] = []
    utf8_ok = 0

    with attach_callosum_to_planner_ctx(
        planner,
        micro_callosum=micro_wrapper,
        macro_callosum=macro_wrapper,
        disable_pointer=True,
    ):
        # 1. Pure Chinese Curated Showcase (3 prompts: zh_direct_qa, zh_logic_math, zh_multihop_entity)
        micro_wrapper.reset_telemetry()
        macro_wrapper.reset_telemetry()
        sc_prompts = [item["prompt"] for item in CURATED_ZH_SHOWCASE_PROMPTS]
        sc_refs = [
            " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS[item["tag"]]).strip()
            for item in CURATED_ZH_SHOWCASE_PROMPTS
        ]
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
        sc_spoken_u.extend(
            _extract_active_spoken_u(
                micro_wrapper.pop_recorded_answer_steps(), sc_roll["beat_traces"]
            )
        )
        for idx, meta in enumerate(CURATED_ZH_SHOWCASE_PROMPTS):
            nat_txt = sc_roll["natural_texts"][idx]
            th_txt = sc_roll["decoded_think_texts"][idx]
            rt_vals = [
                float(tr["rt_cos"][idx].item())
                for tr in sc_roll["beat_traces"]
                if bool(tr["active_mask"][idx].item())
            ] or [float(tr["rt_cos"][idx].item()) for tr in sc_roll["beat_traces"]]
            showcase_rows.append(
                {
                    "tag": meta["tag"],
                    "lang": meta["lang"],
                    "prompt": meta["prompt"],
                    "reference_text": sc_refs[idx],
                    "actual_think_beats": int(sc_roll["actual_think_beats"][idx]),
                    "decoded_think": th_txt,
                    "answer_text": nat_txt,
                    "mean_rt_cos": _safe_mean(rt_vals),
                    "utf8_valid": ("\ufffd" not in nat_txt) and ("\ufffd" not in th_txt),
                    "non_stutter": float(non_stutter_rate(nat_txt)),
                    "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(nat_txt)),
                }
            )

        # 2. Pure Chinese Held-Out Val Closed-Loop Scorecard (16 ZH prompts)
        micro_wrapper.reset_telemetry()
        macro_wrapper.reset_telemetry()
        for st in range(0, n_p, chunk_bs):
            ed = min(st + chunk_bs, n_p)
            micro_wrapper.reset_telemetry()
            macro_wrapper.reset_telemetry()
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
            val_spoken_u.extend(
                _extract_active_spoken_u(micro_wrapper.pop_recorded_answer_steps(), traces)
            )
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
                b_rt_vals = [
                    float(tr["rt_cos"][b_loc].item())
                    for tr in traces
                    if bool(tr["active_mask"][b_loc].item())
                ] or [float(tr["rt_cos"][b_loc].item()) for tr in traces]
                all_rt_cos.extend(b_rt_vals)
                if len(val_samples) < 4:
                    val_samples.append(
                        {
                            "idx": int(g_idx),
                            "lang": str(val_zh_prompts[g_idx].get("lang", "zh")),
                            "domain": str(val_zh_prompts[g_idx].get("domain", "general")),
                            "prompt": prompt_strs[g_idx],
                            "reference_text": tgt_strs[g_idx],
                            "answer_text": txt_b,
                            "mean_rt_cos": _safe_mean(b_rt_vals),
                            "non_stutter": float(non_stutter_rate(txt_b)),
                            "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(txt_b)),
                        }
                    )

        micro_wrapper.reset_telemetry()
        macro_wrapper.reset_telemetry()

    # Turn-level Semantic R@1 + Entity Recall + CopyPrevTrap_CL on Pure ZH Held-Out Val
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
    val_bank_audit = _audit_spoken_u_against_train_bank(
        val_spoken_u, micro_train_bank_for_posthoc_audit, chunk_size=chunk_size
    )
    sc_bank_audit = _audit_spoken_u_against_train_bank(
        sc_spoken_u, micro_train_bank_for_posthoc_audit, chunk_size=chunk_size
    )

    sc_nat_texts = [r["answer_text"] for r in showcase_rows]
    sc_ent = compute_context_entity_recall(sc_nat_texts, sc_refs, sc_prompts)
    sc_metrics = {
        "n_prompts": len(showcase_rows),
        "mean_rt_cos": _safe_mean([float(r["mean_rt_cos"]) for r in showcase_rows]),
        "entity_recall": float(sc_ent["entity_recall"]),
        "non_stutter": _safe_mean([float(r["non_stutter"]) for r in showcase_rows]),
        "utf8_valid_rate": _safe_mean([1.0 if bool(r["utf8_valid"]) else 0.0 for r in showcase_rows]),
        "distinct_bigram_ratio": _safe_mean(
            [float(r["distinct_bigram_ratio"]) for r in showcase_rows]
        ),
        **sc_bank_audit,
    }

    cl_metrics = {
        "n_prompts": int(n_p),
        "lang_split": "pure_zh",
        "coarse_proj_k": None,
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
        **val_bank_audit,
    }

    elapsed_s = float(time.perf_counter() - t0)
    print(
        f"[ZH-CL:{arm_name}] RT={cl_metrics['mean_rt_cos']:.3f} "
        f"SemR@1={_fmt_pct(cl_metrics['val_closed_loop_sem_r1'])} "
        f"EntRec={_fmt_pct(cl_metrics['entity_recall'])} "
        f"NonStut={_fmt_pct(cl_metrics['non_stutter'])} "
        f"VCR={_fmt_pct(cl_metrics['verbatim_train_copy_rate'])} "
        f"({elapsed_s:.1f}s)",
        flush=True,
    )
    return {
        "elapsed_s": elapsed_s,
        "val_zh_closed_loop": cl_metrics,
        "zh_showcase_metrics": sc_metrics,
        "zh_showcase": showcase_rows,
        "zh_val_samples": val_samples,
    }


# ---------------------------------------------------------------------------
# 5. Step 1A -> Step 1B Explicit 3-Gate Evaluator & Markdown Formatter
# ---------------------------------------------------------------------------


def evaluate_step1a_gates(
    r0_arm: Dict[str, Any],
    cand_arm: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate all 3 explicit Step 1A -> Step 1B Colab readiness gates."""
    r0_rt = float(r0_arm["val_zh_closed_loop"]["mean_rt_cos"])
    cl = cand_arm["val_zh_closed_loop"]
    vm = cand_arm["val_micro"]
    gf = cand_arm["grad_flow"]

    zh_cl_rt = float(cl["mean_rt_cos"])
    rt_lift = zh_cl_rt - r0_rt
    non_stut = float(cl["non_stutter"])
    utf8_rate = float(cl["utf8_valid_rate"])

    gate1_pass = (
        (zh_cl_rt >= 0.860)
        and (zh_cl_rt >= r0_rt + 0.050)
        and (non_stut >= 0.95)
        and (abs(utf8_rate - 1.0) < 1e-6)
    )

    val_vcr = float(vm["verbatim_copy_rate"])
    cl_vcr = float(cl["verbatim_train_copy_rate"])
    gate2_pass = (val_vcr < 0.05) and (cl_vcr < 0.05)

    grad_flow_ok = bool(gf["grad_flow_ok"])
    gate3_pass = grad_flow_ok

    return {
        "arm": cand_arm["arm"],
        "step1b_colab_ready": bool(gate1_pass and gate2_pass and gate3_pass),
        "gate1_fluency_manifold": {
            "pass": bool(gate1_pass),
            "zh_cl_rt": zh_cl_rt,
            "r0_zh_cl_rt": r0_rt,
            "rt_lift_vs_r0": rt_lift,
            "non_stutter": non_stut,
            "utf8_valid_rate": utf8_rate,
            "criterion": "ZH_CL_RT >= 0.860 AND >= R0_ZH_CL_RT + 0.050 AND NonStut >= 0.95 AND UTF8 == 1.0",
        },
        "gate2_generativity_anti_memorization": {
            "pass": bool(gate2_pass),
            "val_micro_verbatim_copy_rate": val_vcr,
            "cl_spoken_verbatim_train_copy_rate": cl_vcr,
            "max_verbatim_copy_rate": max(val_vcr, cl_vcr),
            "criterion": "verbatim_copy_rate (nn_cos_1024 > 0.98) < 0.05 (5%)",
        },
        "gate3_differentiable_joint_ready": {
            "pass": bool(gate3_pass),
            "grad_flow_ok": grad_flow_ok,
            "micro_mean_grad_norm": float(gf["micro"]["mean_grad_norm"]),
            "macro_mean_grad_norm": float(gf["macro"]["mean_grad_norm"]),
            "criterion": "grad_flow_ok == True (finite non-zero ||dL / du_rough|| > 0)",
        },
    }


def format_parametric_denoiser_markdown_report(report: Dict[str, Any]) -> str:
    """Format full Route 1 Step 1A Parametric Manifold Denoiser report into Markdown."""
    meta = report.get("meta", {})
    arms = report.get("arms", [])
    gates = report.get("gates", {})
    ref136 = report.get("ref_136")

    lines: List[str] = [
        "# Corpus Callosum Parametric Manifold Denoiser Probe (#137 — Route 1 Step 1A)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**Train Steps**: `{meta.get('steps', 0)}` (`bs={meta.get('batch_size', 0)}`, `lr={meta.get('lr', 0.0)}`) | "
        f"**Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **Sentence Bank at Inference**: **`ZERO` (100% Parametric Generative Inference)** | "
        f"**Post-Hoc Audit Bank**: `micro={meta.get('n_train_micro', 0)}` / `macro={meta.get('n_train_macro', 0)}`",
        f"- **Primary Closed-Loop Split**: Pure Chinese Full `1024-D` (`coarse_proj_k=None`, `disable_pointer=True`, "
        f"`{meta.get('n_zh_val_cl_prompts', 0)}` Held-Out ZH Val + `{meta.get('n_zh_showcase_prompts', 3)}` ZH Showcase)",
        "",
        "## 0. Step 1A -> Step 1B Colab Readiness Gate Scorecard",
        "",
        "| Arm | `Gate 1 (Fluency)` | `ZH CL RT (Lift)` | `Gate 2 (Anti-Mem <5%)` | `Val / CL VCR (>0.98)` | `Gate 3 (Grad Flow)` | `Micro / Macro ||grad||` | **Step 1B Ready** |",
        "|---|:---:|---:|:---:|---:|:---:|---:|:---:|",
    ]
    for a_name in ("R1_GeodesicCFM", "R2_ProductSubspace"):
        g = gates.get(a_name)
        if not g:
            continue
        g1 = g["gate1_fluency_manifold"]
        g2 = g["gate2_generativity_anti_memorization"]
        g3 = g["gate3_differentiable_joint_ready"]
        lines.append(
            f"| `{a_name}` | **{'PASS' if g1['pass'] else 'FAIL'}** | "
            f"`{_fmt_f3(g1['zh_cl_rt'])}` (`{g1['rt_lift_vs_r0']:+.3f}`) | "
            f"**{'PASS' if g2['pass'] else 'FAIL'}** | "
            f"`{_fmt_pct(g2['val_micro_verbatim_copy_rate'])}` / `{_fmt_pct(g2['cl_spoken_verbatim_train_copy_rate'])}` | "
            f"**{'PASS' if g3['pass'] else 'FAIL'}** | "
            f"`{g3['micro_mean_grad_norm']:.4f}` / `{g3['macro_mean_grad_norm']:.4f}` | "
            f"**{'YES' if g['step1b_colab_ready'] else 'NO'}** |"
        )
    lines.append("")

    # Section 1: Val Micro & Macro Latent Manifold Audit
    lines += [
        "## 1. Val Latent Manifold & Anti-Memorization Audit (`n_val_micro` -> Disjoint Train Bank)",
        "",
        "| Arm | Level | `wht_cos_gt` | `cos128_gt` | `nn_cos_1024` (p50) | `VCR (>0.98)` | `UniqueNearest` | `Top10Hub` | `CodePPL (16x256)` | `NormCodeEnt` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lvl_key, lvl_label in (("val_micro", "micro"), ("val_macro", "macro")):
        for a in arms:
            vm = a.get(lvl_key)
            if not vm:
                continue
            c1024 = vm["nn_cos_1024_to_train_bank"]
            lines.append(
                f"| `{a['arm']}` | `{lvl_label}` | `{_fmt_f3(vm['wht_cos_to_gt'])}` | "
                f"`{_fmt_f3(vm['cos128_to_gt'])}` | "
                f"`{_fmt_f3(c1024['mean'])}` (`{_fmt_f3(c1024['p50'])}`) | "
                f"**`{_fmt_pct(vm['verbatim_copy_rate'])}`** | "
                f"`{_fmt_pct(vm['unique_nearest_ratio'])}` (`{vm['unique_nearest_ids']}`) | "
                f"`{_fmt_pct(vm['top10_hub_share'])}` | "
                f"`{_fmt_opt_f3(vm.get('active_code_perplexity'))}` | "
                f"`{_fmt_opt_f3(vm.get('normalized_code_entropy'))}` |"
            )
    lines.append("")

    # Section 2: Pure Chinese Closed-Loop Scorecard
    lines += [
        "## 2. Pure Chinese Full-1024 Closed-Loop Scorecard (`coarse_proj_k=None`, `disable_pointer=True`)",
        "",
        "| Arm | Split | `CL RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` | `CL_Trap` | `DistBigram` | `Spoken nn_cos_1024` (p50) | `Spoken VCR (>0.98)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if isinstance(ref136, dict):
        c1a_ref = ref136.get("C1a_gt_full1024")
        if isinstance(c1a_ref, dict) and c1a_ref.get("val_bilingual_metrics"):
            m = c1a_ref["val_bilingual_metrics"]
            lines.append(
                f"| `C1a_gt_full1024 (#136 ref)` | ZH Showcase (3) / Bil-Val (16) | "
                f"`{_fmt_f3(c1a_ref['zh_showcase_mean_rt_cos'])}` / `{_fmt_f3(m['mean_rt_cos'])}` | "
                f"`{_fmt_pct(m['val_closed_loop_sem_r1'])}` | `{_fmt_pct(m['entity_recall'])}` | "
                f"`{_fmt_pct(c1a_ref['zh_showcase_non_stutter'])}` | `{_fmt_pct(m['utf8_valid_rate'])}` | "
                f"- | `{_fmt_f3(m['distinct_bigram_ratio'])}` | - | - |"
            )
        c2a_ref = ref136.get("C2a_HardTrain1NN")
        if isinstance(c2a_ref, dict) and c2a_ref.get("val_bilingual_closed_loop"):
            m = c2a_ref["val_bilingual_closed_loop"]
            lines.append(
                f"| `C2a_HardTrain1NN (#136 59k-table ref)` | ZH Showcase (3) / Bil-Val (16) | "
                f"`{_fmt_f3(c2a_ref['zh_showcase_mean_rt_cos'])}` / `{_fmt_f3(m['mean_rt_cos'])}` | "
                f"`{_fmt_pct(m['val_closed_loop_sem_r1'])}` | `{_fmt_pct(m['entity_recall'])}` | "
                f"`{_fmt_pct(c2a_ref['zh_showcase_non_stutter'])}` | `{_fmt_pct(m['utf8_valid_rate'])}` | "
                f"`{_fmt_pct(m['copy_prev_trap_cl'])}` | `{_fmt_f3(m['distinct_bigram_ratio'])}` | "
                f"`1.000` (`1.000`) | **`100.0%`** |"
            )

    for a in arms:
        cl = a["val_zh_closed_loop"]
        sc_m = a["zh_showcase_metrics"]
        lines.append(
            f"| `{a['arm']}` | **ZH Val ({cl['n_prompts']})** | **`{_fmt_f3(cl['mean_rt_cos'])}`** | "
            f"**`{_fmt_pct(cl['val_closed_loop_sem_r1'])}`** | `{_fmt_pct(cl['entity_recall'])}` | "
            f"`{_fmt_pct(cl['non_stutter'])}` | `{_fmt_pct(cl['utf8_valid_rate'])}` | "
            f"`{_fmt_pct(cl['copy_prev_trap_cl'])}` | `{_fmt_f3(cl['distinct_bigram_ratio'])}` | "
            f"`{_fmt_f3(cl['spoken_nn_cos_1024_mean'])}` (`{_fmt_f3(cl['spoken_nn_cos_1024_p50'])}`) | "
            f"**`{_fmt_pct(cl['verbatim_train_copy_rate'])}`** |"
        )
        lines.append(
            f"| `{a['arm']}` | ZH Showcase ({sc_m['n_prompts']}) | `{_fmt_f3(sc_m['mean_rt_cos'])}` | "
            f"- | `{_fmt_pct(sc_m['entity_recall'])}` | `{_fmt_pct(sc_m['non_stutter'])}` | "
            f"`{_fmt_pct(sc_m['utf8_valid_rate'])}` | - | `{_fmt_f3(sc_m['distinct_bigram_ratio'])}` | "
            f"`{_fmt_f3(sc_m['spoken_nn_cos_1024_mean'])}` (`{_fmt_f3(sc_m['spoken_nn_cos_1024_p50'])}`) | "
            f"`{_fmt_pct(sc_m['verbatim_train_copy_rate'])}` |"
        )
    lines.append("")

    # Section 3: Verbatim Side-by-Side Decoded Chinese Showcase Outputs (All 3 ZH Showcase Prompts)
    if arms and arms[0].get("zh_showcase"):
        lines += [
            "## 3. Verbatim Side-by-Side Chinese Showcase Outputs (`R0` vs `R1` vs `R2`)",
            "",
        ]
        n_sc = len(arms[0]["zh_showcase"])
        for idx in range(n_sc):
            base_row = arms[0]["zh_showcase"][idx]
            tag = str(base_row["tag"])
            lines.append(f"### `{tag}` (`{base_row['lang']}`)")
            lines.append(f"- **Prompt**: `{_clean_md_cell(base_row['prompt'])}`")
            lines.append(f"- **GT_Ref**: `{_clean_md_cell(base_row['reference_text'])}`")
            lines.append("")
            lines.append("| Arm | `RT` | `NonStut` | Decoded Chinese Output |")
            lines.append("|---|---:|---:|---|")
            if isinstance(ref136, dict):
                for ref_k in ("C1a_gt_full1024", "C2a_HardTrain1NN"):
                    r_tag = ref136.get(ref_k, {}).get("zh_showcase_by_tag", {}).get(tag)
                    if isinstance(r_tag, dict):
                        lines.append(
                            f"| `{ref_k} (#136)` | `{float(r_tag['mean_rt_cos']):.3f}` | "
                            f"`{_fmt_pct(float(r_tag['non_stutter']))}` | "
                            f"`{_clean_md_cell(str(r_tag.get('answer_text', '')))}` |"
                        )
            for a in arms:
                r = a["zh_showcase"][idx]
                lines.append(
                    f"| `{a['arm']}` | `{r['mean_rt_cos']:.3f}` | `{_fmt_pct(r['non_stutter'])}` | "
                    f"`{_clean_md_cell(r['answer_text'])}` |"
                )
            lines.append("")

    # Section 4: Verbatim Side-by-Side Held-Out Chinese Val Outputs (First 4 ZH Val Prompts)
    if arms and arms[0].get("zh_val_samples"):
        lines += [
            "## 4. Verbatim Side-by-Side Held-Out Chinese Val Outputs (First 4 ZH Val Prompts)",
            "",
        ]
        n_vs = len(arms[0]["zh_val_samples"])
        for idx in range(n_vs):
            base_row = arms[0]["zh_val_samples"][idx]
            lines.append(
                f"### ZH Val Sample #{idx} (`{base_row['lang']}`, domain=`{base_row['domain']}`)"
            )
            lines.append(f"- **Prompt**: `{_clean_md_cell(base_row['prompt'])}`")
            lines.append(f"- **GT_Ref**: `{_clean_md_cell(base_row['reference_text'])}`")
            lines.append("")
            lines.append("| Arm | `RT` | `NonStut` | Decoded Chinese Output |")
            lines.append("|---|---:|---:|---|")
            for a in arms:
                if idx < len(a.get("zh_val_samples", [])):
                    r = a["zh_val_samples"][idx]
                    lines.append(
                        f"| `{a['arm']}` | `{r['mean_rt_cos']:.3f}` | "
                        f"`{_fmt_pct(r['non_stutter'])}` | "
                        f"`{_clean_md_cell(r['answer_text'])}` |"
                    )
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI & End-to-End Probe Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Corpus Callosum Parametric Manifold Denoiser Probe (#137 — Route 1 Step 1A)"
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
        "--ref_136_report_json",
        type=str,
        default="experiments/phase5_v6_reasoning/results/callosum_manifold_snap_136/callosum_manifold_snap_report.json",
    )
    p.add_argument(
        "--ckpt_out_dir",
        type=str,
        default="checkpoints/callosum_denoiser_137",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/callosum_parametric_denoiser_137",
    )
    p.add_argument("--v46_zh_k128_mode", type=str, default="exact", choices=["exact", "coarse"])
    p.add_argument("--v46_lora_r", type=int, default=16)
    p.add_argument("--v46_lora_alpha", type=float, default=16.0)
    p.add_argument("--v46_prior_weight", type=float, default=0.1)

    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--r1_num_layers", type=int, default=4)
    p.add_argument("--r1_eval_steps", type=int, default=16)
    p.add_argument("--r1_diff_steps", type=int, default=6)
    p.add_argument("--r1_cfg_scale", type=float, default=1.5)
    p.add_argument("--r2_num_groups", type=int, default=16)
    p.add_argument("--r2_num_codes", type=int, default=256)
    p.add_argument("--r2_temp", type=float, default=0.07)
    p.add_argument("--r2_balance_weight", type=float, default=0.15)
    p.add_argument("--corrupt_mix_max", type=float, default=0.45)
    p.add_argument("--corrupt_noise_min", type=float, default=0.12)
    p.add_argument("--corrupt_noise_max", type=float, default=0.45)
    p.add_argument("--corrupt_tail_damp_prob", type=float, default=0.50)

    p.add_argument("--n_val_turns", type=int, default=400)
    p.add_argument("--n_cl_prompts", type=int, default=16)
    p.add_argument("--chunk_size", type=int, default=16384)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--k_simplex_rerank", type=int, default=4)
    p.add_argument("--reuse_refiner_ckpts", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic_tiny", action="store_true")
    return p


def run_callosum_parametric_denoiser_probe(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the full Route 1 Step 1A Parametric Manifold Denoiser Probe and write reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    device = torch.device("cpu") if args.synthetic_tiny else resolve_s0_device(args.device)
    use_bf16 = bool(device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()

    print(
        f"[ParamDenoise137] device={device} synthetic_tiny={args.synthetic_tiny} "
        f"steps={args.steps} bs={args.batch_size} lr={args.lr} seed={args.seed}",
        flush=True,
    )

    if args.synthetic_tiny:
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=int(args.seed))
        encoder = syn["encoder"]
        planner: Phase5V6ReasoningPlanner = syn["planner"]
        left_bundle = syn["left_bundle"]
        records = syn["records"]
        thresholds = syn["thresholds"]

        eff_n_val = min(int(args.n_val_turns), 6)
        eff_n_cl = min(int(args.n_cl_prompts), 4)
        eff_flow_steps = min(int(args.flow_steps), 2)
        eff_k_rerank = 1
        eff_steps = min(int(args.steps), 10)
        eff_bs = min(int(args.batch_size), 16)
        eff_hidden = 64
        eff_r1_layers = 1
        eff_r1_eval_steps = 4
        eff_r1_diff_steps = 3
        eff_r2_groups = 16
        eff_r2_codes = 32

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
        _, val_recs = split_train_val_records(records, n_val_turns=eff_n_val, seed=int(args.seed))
        val_zh_prompts = select_pure_zh_cl_prompts(
            val_recs, n_prompts=eff_n_cl, seed=int(args.seed)
        )
        ref_136 = None
    else:
        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"]
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

        pca_basis = attach_p4_pca_basis_if_present(left_bundle, args.p4_ckpt, device)
        if pca_basis is None and args.pca_basis and os.path.isfile(args.pca_basis):
            pca_basis = PrincipalSubspaceBasis.load(args.pca_basis, device=device)
            left_bundle["pca"] = pca_basis
            print(f"[ParamDenoise137] Loaded PCA basis from {args.pca_basis}", flush=True)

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

        # Lock whitener strictly to frozen #098 Left Brain + Principal-128 basis (cast FP32 on CPU first)
        d_z_w = int(planner.whitener.d_z)
        planner.whitener.g_mean.copy_(
            left_bundle["stats"]["g_mean"]
            .detach()
            .cpu()
            .float()
            .reshape(d_z_w)
            .to(device=device)
        )
        planner.whitener.g_std.copy_(
            left_bundle["stats"]["g_std"]
            .detach()
            .cpu()
            .float()
            .reshape(d_z_w)
            .to(device=device)
        )
        if args.principal_basis_path and os.path.isfile(args.principal_basis_path):
            cached_pb = torch.load(args.principal_basis_path, map_location="cpu", weights_only=False)
            c_basis = cached_pb.get("principal_basis")
            if isinstance(c_basis, torch.Tensor) and tuple(c_basis.shape) == (
                d_z_w,
                int(planner.whitener.principal_rank),
            ):
                planner.whitener.principal_basis.copy_(
                    c_basis.detach().cpu().float().to(device=device)
                )
                if "principal_singular_vals" in cached_pb:
                    planner.whitener.principal_singular_vals.copy_(
                        cached_pb["principal_singular_vals"].detach().cpu().float().to(device=device)
                    )
                print(
                    f"[ParamDenoise137] Loaded principal_basis from {args.principal_basis_path}",
                    flush=True,
                )

        eff_n_val = int(args.n_val_turns)
        eff_n_cl = int(args.n_cl_prompts)
        eff_flow_steps = int(args.flow_steps)
        eff_k_rerank = int(args.k_simplex_rerank)
        eff_steps = int(args.steps)
        eff_bs = int(args.batch_size)
        eff_hidden = int(args.hidden_dim)
        eff_r1_layers = int(args.r1_num_layers)
        eff_r1_eval_steps = int(args.r1_eval_steps)
        eff_r1_diff_steps = int(args.r1_diff_steps)
        eff_r2_groups = int(args.r2_num_groups)
        eff_r2_codes = int(args.r2_num_codes)

        if not os.path.isfile(args.cache_path):
            raise FileNotFoundError(
                f"Cached #135 Right-Brain states not found at {args.cache_path}"
            )
        if os.path.isfile(args.data_path):
            records = load_cot_jsonl_records(args.data_path)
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
            _, val_recs = split_train_val_records(records, n_val_turns=eff_n_val, seed=int(args.seed))
            val_zh_prompts = select_pure_zh_cl_prompts(
                val_recs, n_prompts=eff_n_cl, seed=int(args.seed)
            )
        else:
            cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
            val_zh_prompts = [
                p for p in cache.get("val_cl_prompts", []) if str(p.get("lang", "")).startswith("zh")
            ][:eff_n_cl]

        arm1_micro = CorpusCallosumReadoutV1.load_checkpoint(
            args.arm1_micro_ckpt, device=device
        ).eval()
        arm1_macro = CorpusCallosumReadoutV1.load_checkpoint(
            args.arm1_macro_ckpt, device=device
        ).eval()
        ref_136 = load_ref_136_metrics(args.ref_136_report_json)

    # Strictly freeze Right Brain & Arm 1 Callosum heads
    planner.eval()
    for p in planner.parameters():
        p.requires_grad_(False)
    for p in arm1_micro.parameters():
        p.requires_grad_(False)
    for p in arm1_macro.parameters():
        p.requires_grad_(False)

    d_z = int(planner.d_z)
    principal_rank = int(planner.principal_rank)

    # ------------------------------------------------------------------
    # Step 1: Train (or Load) Parametric Refiners R1 & R2 on Train u_gt
    # ------------------------------------------------------------------
    os.makedirs(args.ckpt_out_dir, exist_ok=True)
    r1_mic_ckpt = os.path.join(args.ckpt_out_dir, "r1_geodesic_cfm_micro.pt")
    r1_mac_ckpt = os.path.join(args.ckpt_out_dir, "r1_geodesic_cfm_macro.pt")
    r2_mic_ckpt = os.path.join(args.ckpt_out_dir, "r2_product_subspace_micro.pt")
    r2_mac_ckpt = os.path.join(args.ckpt_out_dir, "r2_product_subspace_macro.pt")

    if (
        args.reuse_refiner_ckpts
        and os.path.isfile(r1_mic_ckpt)
        and os.path.isfile(r1_mac_ckpt)
    ):
        r1_micro = GeodesicCFMRefinerV1.load_checkpoint(r1_mic_ckpt, device=device).eval()
        r1_macro = GeodesicCFMRefinerV1.load_checkpoint(r1_mac_ckpt, device=device).eval()
        r1_train_info: Dict[str, Any] = {
            "reused_ckpts": True,
            "ckpts": {"micro": r1_mic_ckpt, "macro": r1_mac_ckpt},
        }
        print(
            f"[ParamDenoise137] Reused existing R1 checkpoints from {r1_mic_ckpt} and {r1_mac_ckpt}",
            flush=True,
        )
    else:
        r1_mic_mod, r1_mic_info = train_parametric_refiner(
            refiner_kind="r1",
            level_name="micro",
            u_train_cpu=cache["train"]["micro"]["u_gt"],
            whitener=planner.whitener,
            d_z=d_z,
            principal_rank=principal_rank,
            hidden_dim=eff_hidden,
            r1_num_layers=eff_r1_layers,
            r1_eval_steps=eff_r1_eval_steps,
            r1_cfg_scale=float(args.r1_cfg_scale),
            r2_num_groups=eff_r2_groups,
            r2_num_codes=eff_r2_codes,
            r2_temp=float(args.r2_temp),
            r2_balance_weight=float(args.r2_balance_weight),
            steps=eff_steps,
            batch_size=eff_bs,
            lr=float(args.lr),
            corrupt_mix_max=float(args.corrupt_mix_max),
            corrupt_noise_min=float(args.corrupt_noise_min),
            corrupt_noise_max=float(args.corrupt_noise_max),
            corrupt_tail_damp_prob=float(args.corrupt_tail_damp_prob),
            device=device,
            seed=int(args.seed) + 101,
        )
        r1_mac_mod, r1_mac_info = train_parametric_refiner(
            refiner_kind="r1",
            level_name="macro",
            u_train_cpu=cache["train"]["macro"]["u_gt"],
            whitener=planner.whitener,
            d_z=d_z,
            principal_rank=principal_rank,
            hidden_dim=eff_hidden,
            r1_num_layers=eff_r1_layers,
            r1_eval_steps=eff_r1_eval_steps,
            r1_cfg_scale=float(args.r1_cfg_scale),
            r2_num_groups=eff_r2_groups,
            r2_num_codes=eff_r2_codes,
            r2_temp=float(args.r2_temp),
            r2_balance_weight=float(args.r2_balance_weight),
            steps=eff_steps,
            batch_size=eff_bs,
            lr=float(args.lr),
            corrupt_mix_max=float(args.corrupt_mix_max),
            corrupt_noise_min=float(args.corrupt_noise_min),
            corrupt_noise_max=float(args.corrupt_noise_max),
            corrupt_tail_damp_prob=float(args.corrupt_tail_damp_prob),
            device=device,
            seed=int(args.seed) + 151,
        )
        assert isinstance(r1_mic_mod, GeodesicCFMRefinerV1)
        assert isinstance(r1_mac_mod, GeodesicCFMRefinerV1)
        r1_micro = r1_mic_mod
        r1_macro = r1_mac_mod
        r1_micro.save_checkpoint(r1_mic_ckpt, extra_meta={"arm": "R1_GeodesicCFM", "level": "micro"})
        r1_macro.save_checkpoint(r1_mac_ckpt, extra_meta={"arm": "R1_GeodesicCFM", "level": "macro"})
        r1_train_info = {"micro": r1_mic_info, "macro": r1_mac_info}

    if (
        args.reuse_refiner_ckpts
        and os.path.isfile(r2_mic_ckpt)
        and os.path.isfile(r2_mac_ckpt)
    ):
        r2_micro = ProductSubspaceProjectorV1.load_checkpoint(r2_mic_ckpt, device=device).eval()
        r2_macro = ProductSubspaceProjectorV1.load_checkpoint(r2_mac_ckpt, device=device).eval()
        r2_train_info: Dict[str, Any] = {
            "reused_ckpts": True,
            "ckpts": {"micro": r2_mic_ckpt, "macro": r2_mac_ckpt},
        }
        print(
            f"[ParamDenoise137] Reused existing R2 checkpoints from {r2_mic_ckpt} and {r2_mac_ckpt}",
            flush=True,
        )
    else:
        r2_mic_mod, r2_mic_info = train_parametric_refiner(
            refiner_kind="r2",
            level_name="micro",
            u_train_cpu=cache["train"]["micro"]["u_gt"],
            whitener=planner.whitener,
            d_z=d_z,
            principal_rank=principal_rank,
            hidden_dim=eff_hidden,
            r1_num_layers=eff_r1_layers,
            r1_eval_steps=eff_r1_eval_steps,
            r1_cfg_scale=float(args.r1_cfg_scale),
            r2_num_groups=eff_r2_groups,
            r2_num_codes=eff_r2_codes,
            r2_temp=float(args.r2_temp),
            r2_balance_weight=float(args.r2_balance_weight),
            steps=eff_steps,
            batch_size=eff_bs,
            lr=float(args.lr),
            corrupt_mix_max=float(args.corrupt_mix_max),
            corrupt_noise_min=float(args.corrupt_noise_min),
            corrupt_noise_max=float(args.corrupt_noise_max),
            corrupt_tail_damp_prob=float(args.corrupt_tail_damp_prob),
            device=device,
            seed=int(args.seed) + 201,
        )
        r2_mac_mod, r2_mac_info = train_parametric_refiner(
            refiner_kind="r2",
            level_name="macro",
            u_train_cpu=cache["train"]["macro"]["u_gt"],
            whitener=planner.whitener,
            d_z=d_z,
            principal_rank=principal_rank,
            hidden_dim=eff_hidden,
            r1_num_layers=eff_r1_layers,
            r1_eval_steps=eff_r1_eval_steps,
            r1_cfg_scale=float(args.r1_cfg_scale),
            r2_num_groups=eff_r2_groups,
            r2_num_codes=eff_r2_codes,
            r2_temp=float(args.r2_temp),
            r2_balance_weight=float(args.r2_balance_weight),
            steps=eff_steps,
            batch_size=eff_bs,
            lr=float(args.lr),
            corrupt_mix_max=float(args.corrupt_mix_max),
            corrupt_noise_min=float(args.corrupt_noise_min),
            corrupt_noise_max=float(args.corrupt_noise_max),
            corrupt_tail_damp_prob=float(args.corrupt_tail_damp_prob),
            device=device,
            seed=int(args.seed) + 251,
        )
        assert isinstance(r2_mic_mod, ProductSubspaceProjectorV1)
        assert isinstance(r2_mac_mod, ProductSubspaceProjectorV1)
        r2_micro = r2_mic_mod
        r2_macro = r2_mac_mod
        r2_micro.save_checkpoint(
            r2_mic_ckpt, extra_meta={"arm": "R2_ProductSubspace", "level": "micro"}
        )
        r2_macro.save_checkpoint(
            r2_mac_ckpt, extra_meta={"arm": "R2_ProductSubspace", "level": "macro"}
        )
        r2_train_info = {"micro": r2_mic_info, "macro": r2_mac_info}

    # ------------------------------------------------------------------
    # Step 2: Shared Val Rough Predictions & Post-Hoc Audit Banks
    # ------------------------------------------------------------------
    print("[ParamDenoise137] Collecting frozen Arm 1 Val rough predictions...", flush=True)
    u_rough_val_mic = collect_arm1_top1_val_predictions(
        arm1_head=arm1_micro,
        val_bucket=cache["val"]["micro"],
        whitener=planner.whitener,
        device=device,
        flow_steps=eff_flow_steps,
        batch_size=eff_bs,
        seed=int(args.seed),
    )
    u_rough_val_mac = collect_arm1_top1_val_predictions(
        arm1_head=arm1_macro,
        val_bucket=cache["val"]["macro"],
        whitener=planner.whitener,
        device=device,
        flow_steps=eff_flow_steps,
        batch_size=eff_bs,
        seed=int(args.seed) + 19,
    )

    # Disjoint Train banks used EXCLUSIVELY for post-hoc anti-memorization & hubness metrics!
    micro_audit_bank = ManifoldSnapBank(
        u_bank_full=cache["train"]["micro"]["u_gt"],
        principal_basis=planner.whitener.principal_basis,
        device=device,
    )
    macro_audit_bank = ManifoldSnapBank(
        u_bank_full=cache["train"]["macro"]["u_gt"],
        principal_basis=planner.whitener.principal_basis,
        device=device,
    )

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

    arm_specs: List[Dict[str, Any]] = [
        {
            "arm": "R0_NoRefiner_ZH1024",
            "micro_refiner": None,
            "macro_refiner": None,
            "refiner_kwargs": {},
            "train_info": None,
            "ckpts": None,
        },
        {
            "arm": "R1_GeodesicCFM",
            "micro_refiner": r1_micro,
            "macro_refiner": r1_macro,
            "refiner_kwargs": {
                "steps": eff_r1_eval_steps,
                "cfg_scale": float(args.r1_cfg_scale),
                "anchor_blend": 0.0,
            },
            "train_info": r1_train_info,
            "ckpts": {"micro": r1_mic_ckpt, "macro": r1_mac_ckpt},
        },
        {
            "arm": "R2_ProductSubspace",
            "micro_refiner": r2_micro,
            "macro_refiner": r2_macro,
            "refiner_kwargs": {"hard": True},
            "train_info": r2_train_info,
            "ckpts": {"micro": r2_mic_ckpt, "macro": r2_mac_ckpt},
        },
    ]

    # ------------------------------------------------------------------
    # Step 3: Evaluate R0, R1, R2 (Val Latent + Gate 3 Grad + Pure ZH CL)
    # ------------------------------------------------------------------
    arms_results: List[Dict[str, Any]] = []
    for a_idx, spec in enumerate(arm_specs):
        a_name = spec["arm"]
        mic_ref = spec["micro_refiner"]
        mac_ref = spec["macro_refiner"]
        r_kwargs = spec["refiner_kwargs"]
        t_arm = time.perf_counter()
        print(f"[ParamDenoise137] Evaluating {a_name}...", flush=True)

        val_mic_metrics = evaluate_arm_on_val_latent(
            u_rough_cpu=u_rough_val_mic,
            u_gt_cpu=cache["val"]["micro"]["u_gt"],
            refiner=mic_ref,
            whitener=planner.whitener,
            train_bank=micro_audit_bank,
            device=device,
            refiner_kwargs=r_kwargs,
            batch_size=eff_bs,
            chunk_size=int(args.chunk_size),
            seed=int(args.seed) + a_idx * 37,
        )
        val_mac_metrics = evaluate_arm_on_val_latent(
            u_rough_cpu=u_rough_val_mac,
            u_gt_cpu=cache["val"]["macro"]["u_gt"],
            refiner=mac_ref,
            whitener=planner.whitener,
            train_bank=macro_audit_bank,
            device=device,
            refiner_kwargs=r_kwargs,
            batch_size=eff_bs,
            chunk_size=int(args.chunk_size),
            seed=int(args.seed) + a_idx * 37 + 11,
        )

        mic_gf = verify_refiner_grad_flow(
            refiner=mic_ref,
            u_rough_sample=u_rough_val_mic,
            u_gt_sample=cache["val"]["micro"]["u_gt"],
            whitener=planner.whitener,
            device=device,
            diff_steps=eff_r1_diff_steps,
            diff_cfg_scale=1.2,
        )
        mac_gf = verify_refiner_grad_flow(
            refiner=mac_ref,
            u_rough_sample=u_rough_val_mac,
            u_gt_sample=cache["val"]["macro"]["u_gt"],
            whitener=planner.whitener,
            device=device,
            diff_steps=eff_r1_diff_steps,
            diff_cfg_scale=1.2,
        )
        grad_flow = {
            "grad_flow_ok": bool(mic_gf["grad_flow_ok"] and mac_gf["grad_flow_ok"]),
            "micro": mic_gf,
            "macro": mac_gf,
        }

        mic_wrap = ParametricRefinerCallosumWrapper(
            base_head=arm1_micro,
            refiner=mic_ref,
            refiner_kwargs=r_kwargs,
            record_traces=True,
        )
        mac_wrap = ParametricRefinerCallosumWrapper(
            base_head=arm1_macro,
            refiner=mac_ref,
            refiner_kwargs=r_kwargs,
            record_traces=True,
        )
        cl_out = evaluate_parametric_arm_zh_closed_loop(
            arm_name=a_name,
            planner=planner,
            micro_wrapper=mic_wrap,
            macro_wrapper=mac_wrap,
            micro_train_bank_for_posthoc_audit=micro_audit_bank,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            val_zh_prompts=val_zh_prompts,
            thresholds=thresholds,
            eval_args=eval_args,
            device=device,
            chunk_size=int(args.chunk_size),
        )

        arms_results.append(
            {
                "arm": a_name,
                "parametric_zero_bank": True,
                "elapsed_s": float(time.perf_counter() - t_arm),
                "ckpts": spec["ckpts"],
                "train_info": spec["train_info"],
                "val_micro": val_mic_metrics,
                "val_macro": val_mac_metrics,
                "grad_flow": grad_flow,
                **cl_out,
            }
        )

    r0_entry = arms_results[0]
    gates: Dict[str, Any] = {}
    for cand in arms_results[1:]:
        gates[cand["arm"]] = evaluate_step1a_gates(r0_entry, cand)

    report: Dict[str, Any] = {
        "meta": {
            "task_id": 137,
            "device": str(device),
            "seed": int(args.seed),
            "steps": int(eff_steps),
            "batch_size": int(eff_bs),
            "lr": float(args.lr),
            "flow_steps": int(eff_flow_steps),
            "r1_eval_steps": int(eff_r1_eval_steps),
            "r1_cfg_scale": float(args.r1_cfg_scale),
            "r2_num_groups": int(eff_r2_groups),
            "r2_num_codes": int(eff_r2_codes),
            "r2_temp": float(args.r2_temp),
            "synthetic_tiny": bool(args.synthetic_tiny),
            "n_zh_val_cl_prompts": len(val_zh_prompts),
            "n_zh_showcase_prompts": len(CURATED_ZH_SHOWCASE_PROMPTS),
            "total_elapsed_s": float(time.perf_counter() - t_total),
            **cache.get("meta", {}),
        },
        "ref_136": ref_136,
        "arms": arms_results,
        "gates": gates,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "parametric_denoiser_report.json")
    md_path = os.path.join(args.out_dir, "parametric_denoiser_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_parametric_denoiser_markdown_report(report))
    print(
        f"[ParamDenoise137 DONE] Wrote {json_path} and {md_path} "
        f"({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_callosum_parametric_denoiser_probe(args)


if __name__ == "__main__":
    main()
