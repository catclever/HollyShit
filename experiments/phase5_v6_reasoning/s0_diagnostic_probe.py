#!/usr/bin/env python3
"""Phase 5 v6.3 S0 Diagnostic Probe Suite (#131).

Runs four targeted, zero-retraining diagnostic probes on a trained `Phase5V6ReasoningPlanner`
(e.g. `#121` `step_010000` A2 × `#128` `v4.6` bilingual cartridge) to isolate the exact root
causes behind prompt keyword soup (`pi=0.19..0.29`), literal prompt copying (`pi=0.53..0.77`),
and high `CopyPrevTrap` (`39.9%`):

  - S0-1 (`run_probe_s0_1_pointer_ablation`):
      4-arm pointer inference ablation (`baseline_v63`, `snap_080`, `blend_only`, `no_ptr`)
      with zero checkpoint mutation, reporting both Val latent metrics (including pointer-fused
      metrics & `snap_rate`) and closed-loop showcase + stratified Val closed-loop scorecards.
  - S0-2 (`run_probe_s0_2_mean_decode`):
      Real next-beat conditional-mean decode falsification test averaging `M in {1, 2, 4, 8}`
      genuinely valid, distinct continuations (both curated bilingual set and optional
      corpus-mined same-context-neighborhood set) and decoding at `k=128` & `k=1024`.
  - S0-3 (`run_probe_s0_3_branch_diversity`):
      `K=4` `ModeQuerySubspaceGeodesicHeadV5` branch collapse, anchor tether, trap-escape,
      energy-scorer vs oracle gap, `branch_load_ema` audit, and full 4-branch + `mu_u` decoding
      on the first answer beat of all 6 curated showcase prompts.
  - S0-4 (`run_probe_s0_4_orth_decomposition`):
      Exact 2-vector Gram-Schmidt parallel-vs-orthogonal decomposition onto
      `S_known = span(u_ctx, u_prev)` comparing `mu_u`, `u_energy_top1`, `u_oracle_best4`,
      and `u_fused` across active Val micro-beats and macro-sentences.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
    SoftTurnSpokenSubspaceDeflatorV6,
    build_clause_intact_knowledge_pool,
    load_frozen_simplex_broca_v43,
    load_phase5_v6_planner,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _fmt_f3,
    _fmt_pct,
    encode_raw_char_ids,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    pack_id_sequences,
    set_seed,
)
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
from training.train_phase5_v6_reasoning_cuda import (
    CURATED_BILINGUAL_SHOWCASE_PROMPTS,
    DualSourceReasoningSamplerV6,
    _build_val_eval_batch_v6,
    _chunk_beats_for_training,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    _is_zh_text,
    _select_stratified_val_closed_loop_prompts,
    attach_p4_pca_basis_if_present,
    attach_v46_cartridge_if_configured,
    decompose_target_into_macro_and_beats,
    encode_reasoning_batch,
    evaluate_bilingual_showcase_and_val_closed_loop,
    evaluate_val_latent_v6,
)

ALL_PROBE_NAMES: Tuple[str, ...] = ("s0_1", "s0_2", "s0_3", "s0_4")

POINTER_ABLATION_ARMS: Tuple[Dict[str, Any], ...] = (
    {"name": "baseline_v63", "copy_snap_threshold": 0.55, "disable_pointer": False},
    {"name": "snap_080", "copy_snap_threshold": 0.80, "disable_pointer": False},
    {"name": "blend_only", "copy_snap_threshold": 1.01, "disable_pointer": False},
    {"name": "no_ptr", "copy_snap_threshold": 1.01, "disable_pointer": True},
)

CURATED_S0_2_MULTI_CONTINUATION_GROUPS: List[Dict[str, Any]] = [
    {
        "tag": "zh_direct_qa",
        "lang": "zh",
        "prompt": "什么是哈希表？请简要说明它的平均查找时间复杂度。",
        "continuations": [
            "哈希表用散列存键值对。",
            "它通过哈希函数快速定位。",
            "平均查找复杂度为O(1)。",
            "键值对经散列映射到数组。",
            "基于数组实现的键值结构。",
            "常数级平均查找的数据结构",
            "哈希表支持高效插入与查询",
            "散列表按哈希值直接寻址。",
        ],
    },
    {
        "tag": "en_direct_qa",
        "lang": "en",
        "prompt": "What is the boiling point of water at standard atmospheric pressure?",
        "continuations": [
            "Water boils at 100 degrees Celsius.",
            "At standard pressure, water boils at 100 C.",
            "The boiling point of water is 212 F.",
            "Pure water reaches boiling at 373.15 K.",
            "Liquid water turns to steam at 100 C.",
            "At sea level, water boils at 100 degrees.",
            "Under 1 atm, water boils at 100 Celsius.",
            "Its standard boiling point is 100 degrees C.",
        ],
    },
    {
        "tag": "zh_logic_math",
        "lang": "zh",
        "prompt": "一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？",
        "continuations": [
            "每小时净进水为8吨。",
            "每小时净增水量为8吨。",
            "装满水池总共需要6小时。",
            "48吨除以8吨等于6小时。",
            "水池每小时蓄水8吨。",
            "因此需要6小时才能装满。",
            "净流量每小时8吨，需6时。",
            "计算可得装满耗时6小时。",
        ],
    },
    {
        "tag": "en_multihop_entity",
        "lang": "en",
        "prompt": (
            "Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix; "
            "Cache Helix status is throttled; Service Titan calls Cache Mira; "
            "Cache Mira status is healthy. What is the final status of Service Atlas?"
        ),
        "continuations": [
            "Service Atlas is finally throttled.",
            "The final status is throttled.",
            "Atlas inherits Cache Helix throttled.",
            "Broker Nova leads to throttled Helix.",
            "Following the chain, Atlas is throttled.",
            "Service Atlas ends up throttled.",
            "Cache Helix makes Atlas throttled.",
            "Thus, Service Atlas status is throttled.",
        ],
    },
]

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


# ---------------------------------------------------------------------------
# 0. Device, CLI, I/O, and Math Primitives
# ---------------------------------------------------------------------------


def resolve_s0_device(spec: str = "auto") -> torch.device:
    """Resolve `auto` preferring Apple Silicon MPS -> CUDA -> CPU."""
    s = str(spec or "auto").strip().lower()
    if s == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(s)


def _make_generator(device: torch.device, seed: int) -> Optional[torch.Generator]:
    if device.type in ("cpu", "cuda"):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        return gen
    return None


def _atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: str, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _quantile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(x) for x in vals)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, float(q))) * float(len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _safe_mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / float(len(vals))) if vals else 0.0


def compute_prompt_lex_overlap(decoded_text: str, prompt_text: str, lang: str = "zh") -> float:
    """Fraction of decoded content tokens/chars that appear in `prompt_text`."""
    dec = (decoded_text or "").strip()
    prm = (prompt_text or "").strip()
    if not dec or not prm:
        return 0.0
    if str(lang).lower().startswith("en"):
        dec_words = [w.lower() for w in _WORD_RE.findall(dec)]
        prm_set = {w.lower() for w in _WORD_RE.findall(prm)}
        if not dec_words:
            return 0.0
        hits = sum(1 for w in dec_words if w in prm_set)
        return float(hits) / float(len(dec_words))
    # ZH / mixed: non-whitespace, non-ASCII-punctuation char overlap
    dec_chars = [ch for ch in dec if (not ch.isspace()) and ch not in "，。！？；：、,.!?;:\"'()（）[]【】"]
    prm_chars = set(prm)
    if not dec_chars:
        return 0.0
    hits = sum(1 for ch in dec_chars if ch in prm_chars)
    return float(hits) / float(len(dec_chars))


@torch.no_grad()
def encode_texts_to_zgod(
    texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    max_len: int = 96,
    use_bf16: bool = False,
) -> torch.Tensor:
    """Encode raw strings via frozen Phase 1 v3 encoder -> `(N, d_z)` FP32 `z_god`."""
    if not texts:
        return torch.zeros((0, int(encoder.z_dim)), device=device, dtype=torch.float32)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    seqs = [
        encode_raw_char_ids(t or "", tokenizer, max_len=int(max_len), from_tail=False) or [unk_id]
        for t in texts
    ]
    mat, _ = pack_id_sequences(seqs, max_len=int(max_len), pad_id=pad_id)
    z_out = _encode_flat_ids_zgod(encoder, mat, pad_id, device, use_bf16=use_bf16)
    # Sanity guard (#131): fail loudly if backend async scatter drops rows or produces NaN/Inf.
    z_cpu = z_out.detach().float().cpu()
    if not bool(torch.isfinite(z_cpu).all().item()):
        raise RuntimeError(
            f"encode_texts_to_zgod produced non-finite values on device={device} (n={len(texts)})"
        )
    norms = z_cpu.norm(p=2, dim=-1)
    bad = norms <= 1e-3
    if bool(bad.any().item()):
        raise RuntimeError(
            f"encode_texts_to_zgod dropped/zeroed {int(bad.sum().item())}/{len(texts)} rows "
            f"on device={device} (min_norm={float(norms.min().item()):.3e})"
        )
    return z_out


def assert_encoded_batch_healthy(val_enc: Dict[str, Any], min_norm: float = 1e-3) -> None:
    """Verify valid rows of `encode_reasoning_batch` outputs are finite with norm > `min_norm` (#131)."""
    checks: Tuple[Tuple[str, Optional[str]], ...] = (
        ("ctx_z_raw", None),
        ("ans_beat_z_raw", "ans_beat_valid"),
        ("ans_sent_macro_z_raw", "ans_sent_valid"),
        ("prompt_micro_z_raw", "prompt_micro_mask"),
    )
    for tensor_key, mask_key in checks:
        if tensor_key not in val_enc:
            continue
        t = val_enc[tensor_key].detach().float().cpu()
        if mask_key is not None and mask_key in val_enc:
            m = val_enc[mask_key].detach().bool().cpu()
            if not bool(m.any().item()):
                continue
            rows = t[m]
        else:
            if t.numel() == 0:
                continue
            rows = t.reshape(-1, t.size(-1))
        if not bool(torch.isfinite(rows).all().item()):
            raise RuntimeError(f"Encoded batch {tensor_key!r} contains non-finite values")
        norms = rows.norm(p=2, dim=-1)
        bad = norms <= float(min_norm)
        if bool(bad.any().item()):
            raise RuntimeError(
                f"Encoded batch {tensor_key!r} has {int(bad.sum().item())}/{int(rows.size(0))} "
                f"valid rows with norm <= {min_norm} (min_norm={float(norms.min().item()):.3e})"
            )


# ---------------------------------------------------------------------------
# 1. Pure Math Helpers (Unit-Tested Directly)
# ---------------------------------------------------------------------------


def compute_conditional_mean_stats(
    u_continuations: torch.Tensor,
    u_prompt: torch.Tensor,
    m_values: Sequence[int] = (1, 2, 4, 8),
) -> Dict[int, Dict[str, Any]]:
    """Compute whitened unit-sphere conditional-mean geometry for `M in m_values`.

    Args:
      u_continuations: `(N_c, D)` unit vectors for valid distinct continuations of one prompt.
      u_prompt: `(D,)` unit vector of the prompt.
    Returns:
      Mapping `M -> {u_mean, pre_norm_length, cos_mean_prompt, cos_single_gt_prompt,
      mean_to_gt_cos, mean_copy_prev_trap, cos_mean_gt_list}`.
    """
    u_c = F.normalize(u_continuations.detach().float(), p=2, dim=-1, eps=1e-6)
    u_p = F.normalize(u_prompt.detach().float().reshape(-1), p=2, dim=-1, eps=1e-6)
    n_avail = int(u_c.size(0))
    results: Dict[int, Dict[str, Any]] = {}
    for m in m_values:
        m_int = int(m)
        if m_int <= 0 or m_int > n_avail:
            continue
        sub = u_c[:m_int]  # (M, D)
        raw_mean = sub.mean(dim=0)
        pre_norm = float(raw_mean.norm(p=2).item())
        u_bar = F.normalize(raw_mean, p=2, dim=-1, eps=1e-6)
        cos_mean_prompt = float((u_bar * u_p).sum().item())
        cos_single_prompt = (sub * u_p.unsqueeze(0)).sum(dim=-1)
        cos_mean_gt = (sub * u_bar.unsqueeze(0)).sum(dim=-1)
        trap_rate = float((cos_mean_prompt > cos_mean_gt).float().mean().item())
        results[m_int] = {
            "m": m_int,
            "u_mean": u_bar,
            "pre_norm_length": pre_norm,
            "cos_mean_prompt": cos_mean_prompt,
            "cos_single_gt_prompt": float(cos_single_prompt.mean().item()),
            "mean_to_gt_cos": float(cos_mean_gt.mean().item()),
            "mean_copy_prev_trap": trap_rate,
            "cos_mean_gt_list": [float(x) for x in cos_mean_gt.cpu().tolist()],
        }
    return results


def build_known_subspace_basis(
    u_ctx: torch.Tensor,
    u_prev: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact 2-vector Modified Gram-Schmidt orthonormal basis `Q: (N, 2, D)` for `span(u_ctx, u_prev)`.

    Handles zero `u_prev` (step 0) and collinear `(u_ctx, u_prev)` cleanly by emitting a zero
    second basis vector so projections remain exact and NaN-free.
    Returns `(Q, basis_valid)` where `Q` is `(N, 2, D)` FP32 and `basis_valid` is `(N, 2)` bool.
    """
    c = u_ctx.detach().float()
    p = u_prev.detach().float()
    if c.ndim == 1:
        c = c.unsqueeze(0)
        p = p.unsqueeze(0)

    c_norm = c.norm(p=2, dim=-1, keepdim=True)
    v1_valid = c_norm.squeeze(-1) > eps
    e1 = torch.where(
        v1_valid.unsqueeze(-1),
        c / c_norm.clamp(min=eps),
        torch.zeros_like(c),
    )

    # Two-pass Modified Gram-Schmidt for FP32 precision
    r2 = p - (p * e1).sum(dim=-1, keepdim=True) * e1
    r2 = r2 - (r2 * e1).sum(dim=-1, keepdim=True) * e1
    r2_norm = r2.norm(p=2, dim=-1, keepdim=True)
    v2_valid = r2_norm.squeeze(-1) > eps
    e2 = torch.where(
        v2_valid.unsqueeze(-1),
        r2 / r2_norm.clamp(min=eps),
        torch.zeros_like(r2),
    )

    q_basis = torch.stack([e1, e2], dim=1)  # (N, 2, D)
    valid = torch.stack([v1_valid, v2_valid], dim=1)  # (N, 2)
    return q_basis, valid


def decompose_parallel_orthogonal(
    u_pred: torch.Tensor,
    u_gt: torch.Tensor,
    u_ctx: torch.Tensor,
    u_prev: torch.Tensor,
    eps: float = 1e-5,
) -> Dict[str, Any]:
    """Decompose unit vectors `(u_pred, u_gt)` onto `S_known = span(u_ctx, u_prev)` and its complement.

    Guarantees per-sample identities:
      - `||u_par||^2 + ||u_orth||^2 == 1`
      - `<u_par, u_orth> == 0`
      - `parallel_contribution + orthogonal_contribution == total_wht_cos`
      - `orthogonal_dir_cos == 0.0` whenever `u_pred in S_known` (e.g. `u_pred == u_prev` or `u_ctx`).
    """
    up = F.normalize(u_pred.detach().float(), p=2, dim=-1, eps=1e-6)
    ug = F.normalize(u_gt.detach().float(), p=2, dim=-1, eps=1e-6)
    if up.ndim == 1:
        up = up.unsqueeze(0)
        ug = ug.unsqueeze(0)

    q_basis, _ = build_known_subspace_basis(u_ctx, u_prev, eps=eps)  # (N, 2, D)
    # Parallel projections: Q Q^T u
    coeff_p = torch.einsum("nkd,nd->nk", q_basis, up)
    coeff_g = torch.einsum("nkd,nd->nk", q_basis, ug)
    up_par = torch.einsum("nk,nkd->nd", coeff_p, q_basis)
    ug_par = torch.einsum("nk,nkd->nd", coeff_g, q_basis)

    up_orth = up - up_par
    ug_orth = ug - ug_par

    up_par_e = up_par.pow(2).sum(dim=-1)
    up_orth_e = up_orth.pow(2).sum(dim=-1)
    ug_par_e = ug_par.pow(2).sum(dim=-1)
    ug_orth_e = ug_orth.pow(2).sum(dim=-1)

    total_cos = (up * ug).sum(dim=-1)
    par_contrib = (up_par * ug_par).sum(dim=-1)
    orth_contrib = (up_orth * ug_orth).sum(dim=-1)

    up_orth_n = up_orth.norm(p=2, dim=-1)
    ug_orth_n = ug_orth.norm(p=2, dim=-1)
    valid_orth = (up_orth_n > eps) & (ug_orth_n > eps)
    orth_dir_cos = torch.where(
        valid_orth,
        orth_contrib / (up_orth_n * ug_orth_n).clamp(min=eps * eps),
        torch.zeros_like(orth_contrib),
    )

    total_mean = float(total_cos.mean().item())
    par_mean = float(par_contrib.mean().item())
    orth_mean = float(orth_contrib.mean().item())
    gt_par_mean = float(ug_par_e.mean().item())
    pred_par_mean = float(up_par_e.mean().item())
    max_orth_dot = float(
        torch.maximum(
            (up_par * up_orth).sum(dim=-1).abs(),
            (ug_par * ug_orth).sum(dim=-1).abs(),
        )
        .max()
        .item()
    )
    max_pyth_err = float(
        torch.maximum(
            (up_par_e + up_orth_e - 1.0).abs(),
            (ug_par_e + ug_orth_e - 1.0).abs(),
        )
        .max()
        .item()
    )
    max_cos_decomp_err = float((par_contrib + orth_contrib - total_cos).abs().max().item())

    return {
        "n_samples": int(up.size(0)),
        "gt_parallel_energy_frac": gt_par_mean,
        "pred_parallel_energy_frac": pred_par_mean,
        "parallel_energy_excess": pred_par_mean - gt_par_mean,
        "gt_orth_energy_frac": float(ug_orth_e.mean().item()),
        "pred_orth_energy_frac": float(up_orth_e.mean().item()),
        "total_wht_cos": total_mean,
        "parallel_contribution": par_mean,
        "orthogonal_contribution": orth_mean,
        "orthogonal_dir_cos": float(orth_dir_cos.mean().item()),
        "parallel_share_of_total_cos": (
            par_mean / total_mean if abs(total_mean) > 1e-8 else 0.0
        ),
        "max_orth_dot_err": max_orth_dot,
        "max_pythagorean_err": max_pyth_err,
        "max_cos_decomp_err": max_cos_decomp_err,
    }


# ---------------------------------------------------------------------------
# 2. Runtime Pointer Inference Context Manager (Zero Mutation, Exception-Safe)
# ---------------------------------------------------------------------------


@contextmanager
def pointer_inference_mode(
    planner: Phase5V6ReasoningPlanner,
    copy_snap_threshold: Optional[float] = None,
    disable_pointer: bool = False,
    record_stats: Optional[Dict[str, List[float]]] = None,
) -> Iterator[None]:
    """Temporarily override pointer inference behavior on `planner` and restore strictly on exit.

    When `disable_pointer=True`, installs a forward hook on `planner.prompt_pointer_head` that
    zeros `pi` and sets `has_any_eff = False` so ALL downstream consumers (pointer fusion,
    `<think>` hop anchor copying, `ans_micro_visited`, Route A `free_gen_mask`, and
    `_select_and_pack_with_pointer` `A_active` narrowing) operate as a 100% clean pure-flow control.
    """
    orig_snap_thr = float(planner.copy_snap_threshold)
    hook_handle = None
    try:
        if copy_snap_threshold is not None:
            planner.copy_snap_threshold = float(copy_snap_threshold)
        if disable_pointer:
            planner.copy_snap_threshold = max(float(planner.copy_snap_threshold), 1.01)

        if planner.uses_latent_pointer and planner.prompt_pointer_head is not None and (
            disable_pointer or record_stats is not None
        ):
            def _ptr_hook(_mod: Any, _args: Any, kwargs: Dict[str, Any], output: Dict[str, torch.Tensor]):
                lvl = int(kwargs.get("level_id", -1))
                out_eff = output
                if disable_pointer:
                    out_eff = dict(output)
                    out_eff["pi"] = torch.zeros_like(output["pi"])
                    out_eff["has_any_eff"] = torch.zeros_like(output["has_any_eff"])
                if record_stats is not None:
                    pi_t = out_eff["pi"].detach().float()
                    eff_t = out_eff["has_any_eff"].detach().bool()
                    snap_t = (pi_t >= float(planner.copy_snap_threshold)) & eff_t
                    key_prefix = {0: "think", 1: "micro", 2: "macro"}.get(lvl, "other")
                    record_stats.setdefault(f"{key_prefix}_pi", []).extend(pi_t.cpu().tolist())
                    record_stats.setdefault(f"{key_prefix}_snap", []).extend(
                        snap_t.float().cpu().tolist()
                    )
                return out_eff

            hook_handle = planner.prompt_pointer_head.register_forward_hook(
                _ptr_hook, with_kwargs=True
            )
        yield
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        planner.copy_snap_threshold = orig_snap_thr


# ---------------------------------------------------------------------------
# 3. Unified Left-Brain Decoder Helper (Supports v4.6 Cartridge & Pure #098)
# ---------------------------------------------------------------------------


@torch.no_grad()
def decode_z_batch_with_left_brain(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    prompt_texts: Sequence[str],
    z_chunk_raw: torch.Tensor,
    z_chunk_wht: torch.Tensor,
    langs: Sequence[str],
    coarse_proj_k: Optional[int] = None,
    z_macro_wht: Optional[torch.Tensor] = None,
    has_macro: float = 0.0,
    k_simplex_candidates: int = 4,
    max_ctx_len: int = 96,
    max_active_len: int = 192,
    seed: int = 42,
) -> Dict[str, Any]:
    """Decode `(B, d_z)` target vectors via frozen `#098` + optional `v4.6` cartridge Left Brain."""
    device = z_chunk_wht.device
    bsz = len(prompt_texts)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))

    v46_model = left_bundle.get("v46_model")
    broca = (
        left_bundle["broca"]
        if ("broca" in left_bundle and left_bundle["broca"] is not None)
        else v46_model.base
    )
    len_pred = left_bundle.get("length_predictor")
    lb_cfg = left_bundle.get("config", {})
    num_rounds = int(lb_cfg.get("num_rounds", 4))
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    warm_start_t = float(lb_cfg.get("warm_start_t", 0.35))
    max_canvas_zh = int(lb_cfg.get("max_canvas_len", 16))
    max_canvas_en = int(lb_cfg.get("max_canvas_len_en", 20))
    canvas_margin = int(lb_cfg.get("canvas_margin", 4))
    eff_v46_zh_k128_mode = str(left_bundle.get("v46_zh_k128_mode", "exact")).lower()
    eff_v46_prior_weight = float(
        left_bundle.get("v46_prior_weight", lb_cfg.get("v46_prior_weight", 0.1))
    )
    eff_v46_gate_threshold = float(
        left_bundle.get("v46_gate_threshold", lb_cfg.get("v46_gate_threshold", 0.5))
    )
    eff_pca_basis = left_bundle.get("pca")

    z_raw_eff = z_chunk_raw.to(device=device, dtype=torch.float32)
    z_wht_eff = z_chunk_wht.to(device=device, dtype=torch.float32)
    is_coarse = False
    if (
        coarse_proj_k is not None
        and int(coarse_proj_k) > 0
        and int(coarse_proj_k) < int(planner.d_z)
        and eff_pca_basis is not None
        and hasattr(eff_pca_basis, "truncate_and_lift")
    ):
        k_proj = min(int(coarse_proj_k), int(planner.d_z))
        z_raw_eff, z_wht_eff, _ = eff_pca_basis.truncate_and_lift(z_wht_eff, k_proj, planner.whitener)
        is_coarse = True

    default_span_toks = 40 if planner.use_bilingual_chunker else 28
    frozen_pool = build_clause_intact_knowledge_pool(
        prompt_texts=prompt_texts,
        external_knowledge_texts=None,
        encoder=encoder,
        tokenizer=tokenizer,
        whitener=planner.whitener,
        device=device,
        max_span_tokens=default_span_toks,
        pad_token_id=pad_id,
        source_tag="turn_start_frozen",
        use_bilingual_chunker=planner.use_bilingual_chunker,
    )
    z_macro_sel = z_macro_wht if z_macro_wht is not None else z_wht_eff
    if planner.uses_latent_pointer:
        a_tokens, a_ids, a_mask, _ = planner._select_and_pack_with_pointer(
            z_macro_sel_eff=z_macro_sel,
            z_chunk_sel_eff=z_wht_eff,
            frozen_pool=frozen_pool,
            ptr_u_copy=F.normalize(z_wht_eff, p=2, dim=-1, eps=1e-6),
            ptr_pi=torch.zeros((bsz,), device=device, dtype=torch.float32),
            max_active_len=max_active_len,
            pad_token_id=pad_id,
            narrow_top_m=2,
            fallback_top_m=6,
            fallback_min_prob=0.02,
            min_floor_spans=planner.a_ids_min_floor_spans,
        )
    else:
        a_tokens, a_ids, a_mask, _ = planner.knowledge_selector.select_and_pack(
            z_macro_sel,
            z_wht_eff,
            frozen_pool,
            max_active_len=max_active_len,
            top_m_spans=6,
            min_span_prob=0.02,
            pad_token_id=pad_id,
        )

    pfx_seqs: List[List[int]] = []
    for txt in prompt_texts:
        p_ids = tokenizer.encode(txt or "", add_special_tokens=False)[-max_ctx_len:]
        pfx_seqs.append(p_ids if p_ids else [unk_id])
    p_len_max = max(max((len(s) for s in pfx_seqs), default=1), 1)
    pfx_ids = torch.full((bsz, p_len_max), pad_id, device=device, dtype=torch.long)
    for b_i, seq in enumerate(pfx_seqs):
        pfx_ids[b_i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
    pfx_mask = pfx_ids != pad_id
    ctx_tokens = encoder.encode_tokens(pfx_ids, attention_mask=pfx_mask.float()).float()
    has_macro_t = torch.full((bsz,), float(has_macro), device=device, dtype=torch.float32)
    b_idx_t = torch.zeros((bsz,), device=device, dtype=torch.long)

    if v46_model is not None:
        en_avail = bool(getattr(v46_model, "en_available", False))
        is_en_t = torch.tensor(
            [bool(en_avail and str(lg).lower().startswith("en")) for lg in langs],
            device=device,
            dtype=torch.bool,
        )
        coarse_b = torch.full((bsz,), bool(is_coarse), device=device, dtype=torch.bool)
        zh_k128_force_exact = (
            eff_v46_zh_k128_mode == "exact"
            and (coarse_proj_k is None or int(coarse_proj_k) >= 128)
        )
        if zh_k128_force_exact and is_coarse:
            k_mode_t = (coarse_b & is_en_t).long()
        else:
            k_mode_t = coarse_b.long()

        dec_out = v46_model.sample_beats(
            z_chunk_raw=z_raw_eff,
            z_chunk_wht=z_wht_eff,
            encoder=encoder,
            k_mode=k_mode_t,
            is_en=is_en_t,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro_t,
            beat_idx=b_idx_t,
            ctx_tokens=ctx_tokens,
            ctx_mask=pfx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            k_candidates=max(1, int(k_simplex_candidates)),
            num_rounds=num_rounds,
            ode_steps_per_round=ode_steps,
            warm_start_t=warm_start_t,
            revision_enabled=True,
            use_utf8_viterbi=True,
            canvas_margin=canvas_margin,
            max_canvas_len_zh=max_canvas_zh,
            max_canvas_len_en=max_canvas_en,
            seed=int(seed),
            prior_weight=eff_v46_prior_weight,
            gate_threshold=eff_v46_gate_threshold,
        )
        texts = list(dec_out["gen_text"])
        modes = list(dec_out.get("mode", ["v46"] * bsz))
    else:
        dec_out = sample_simplex_best_of_k_p1(
            model=broca,
            length_predictor=len_pred,
            encoder=encoder,
            tokenizer=tokenizer,
            z_chunk_raw=z_raw_eff,
            z_chunk_wht=z_wht_eff,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro_t,
            beat_idx=b_idx_t,
            ctx_tokens=ctx_tokens,
            ctx_mask=pfx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            k_candidates=max(1, int(k_simplex_candidates)),
            num_rounds=num_rounds,
            ode_steps_per_round=ode_steps,
            warm_start_t=warm_start_t,
            revision_enabled=True,
            use_utf8_viterbi=True,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_zh,
            pad_token_id=pad_id,
            seed=int(seed),
            context_allowlist_texts=prompt_texts,
        )
        texts = list(dec_out["gen_texts"])
        modes = ["broca_098"] * bsz

    gen_ids = dec_out["gen_ids"]
    gen_lens = dec_out["gen_lens"]
    gen_mask = (
        torch.arange(gen_ids.size(1), device=device).unsqueeze(0) < gen_lens.unsqueeze(1)
    ).float()
    z_rt_raw = encoder.encode_dual(gen_ids, attention_mask=gen_mask, return_hidden=False)[
        "z_god"
    ].float()
    u_rt = planner.whitener.whiten_unit(z_rt_raw)
    u_tgt = F.normalize(z_chunk_wht.float(), p=2, dim=-1, eps=1e-6)
    rt_cos_raw = F.cosine_similarity(z_rt_raw, z_chunk_raw.float(), dim=-1, eps=1e-6)
    rt_cos_wht = (u_rt * u_tgt).sum(dim=-1)
    return {
        "texts": texts,
        "modes": modes,
        "rt_cos_raw": [float(x) for x in rt_cos_raw.detach().cpu().tolist()],
        "rt_cos_wht": [float(x) for x in rt_cos_wht.detach().cpu().tolist()],
    }


# ---------------------------------------------------------------------------
# 4. Probe S0-1: Pointer-Copy Hijack Ablation
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_probe_s0_1_pointer_ablation(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_enc: Dict[str, Any],
    cl_prompts: List[Dict[str, Any]],
    thresholds: Dict[str, float],
    eval_args: argparse.Namespace,
    device: torch.device,
    arms: Sequence[Dict[str, Any]] = POINTER_ABLATION_ARMS,
    flow_steps: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run 4-arm zero-retraining pointer ablation on Val latent + Bilingual Showcase + Val CL.

    Note: `evaluate_val_latent_v6` ALREADY applies `prompt_pointer_head` and
    `_apply_pointer_fusion_inference` on both macro and micro steps, so its `micro_top1_wht_cos`,
    `micro_top1_raw_cos`, `copy_prev_trap_rate`, and `val_ptr_pi_micro_mean` directly measure the
    pointer-fused predictions per arm, while our runtime forward hook records exact micro/macro
    `snap_rate` and forces `pi=0` everywhere (including `A_active` narrowing) in the `no_ptr` arm.
    """
    planner.eval()
    arm_results: List[Dict[str, Any]] = []

    for arm in arms:
        arm_name = str(arm["name"])
        snap_thr = float(arm["copy_snap_threshold"])
        disable_ptr = bool(arm.get("disable_pointer", False))
        t_arm = time.perf_counter()

        val_ptr_stats: Dict[str, List[float]] = {}
        with pointer_inference_mode(
            planner,
            copy_snap_threshold=snap_thr,
            disable_pointer=disable_ptr,
            record_stats=val_ptr_stats,
        ):
            val_latent = evaluate_val_latent_v6(
                planner=planner,
                val_enc=val_enc,
                bs_thr=float(thresholds.get("beat_stop_threshold", 0.50)),
                ts_thr=float(thresholds.get("turn_stop_threshold", 0.50)),
                device=device,
                flow_steps=int(flow_steps),
                seed=int(seed),
            )

        cl_ptr_stats: Dict[str, List[float]] = {}
        with pointer_inference_mode(
            planner,
            copy_snap_threshold=snap_thr,
            disable_pointer=disable_ptr,
            record_stats=cl_ptr_stats,
        ):
            showcase_rows, val_cl = evaluate_bilingual_showcase_and_val_closed_loop(
                planner=planner,
                left_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                val_prompts=cl_prompts,
                need_think_thr=float(thresholds.get("need_think_threshold", 0.50)),
                think_stop_thr=float(thresholds.get("think_stop_threshold", 0.50)),
                beat_stop_thr=float(thresholds.get("beat_stop_threshold", 0.50)),
                turn_stop_thr=float(thresholds.get("turn_stop_threshold", 0.50)),
                args=eval_args,
                device=device,
            )

        mic_pi = val_ptr_stats.get("micro_pi", [])
        mic_snap = val_ptr_stats.get("micro_snap", [])
        mac_snap = val_ptr_stats.get("macro_snap", [])
        cl_mic_snap = cl_ptr_stats.get("micro_snap", [])

        arm_payload: Dict[str, Any] = {
            "arm": arm_name,
            "copy_snap_threshold": snap_thr,
            "disable_pointer": disable_ptr,
            "elapsed_s": float(time.perf_counter() - t_arm),
            "fused_micro_wht": float(val_latent["micro_top1_wht_cos"]),
            "fused_micro_raw": float(val_latent["micro_top1_raw_cos"]),
            "pure_flow_bo4_raw": float(val_latent["micro_best4_raw_cos"]),
            "fused_macro_raw": float(val_latent["macro_top1_raw_cos"]),
            "fused_copy_prev_trap": float(val_latent["copy_prev_trap_rate"]),
            "prog_auc": float(val_latent["same_doc_progression_auc"]),
            "mean_pi": float(val_latent["val_ptr_pi_micro_mean"]),
            "pi_p50": _quantile(mic_pi, 0.50),
            "pi_p90": _quantile(mic_pi, 0.90),
            "snap_rate": _safe_mean(mic_snap),
            "macro_snap_rate": _safe_mean(mac_snap),
            "cl_snap_rate": _safe_mean(cl_mic_snap),
            "val_latent": val_latent,
            "val_closed_loop": val_cl,
            "showcase": showcase_rows,
        }
        arm_results.append(arm_payload)
        print(
            f"[S0-1:{arm_name}] wht={arm_payload['fused_micro_wht']:.3f} "
            f"trap={_fmt_pct(arm_payload['fused_copy_prev_trap'])} "
            f"pi={arm_payload['mean_pi']:.3f} snap={_fmt_pct(arm_payload['snap_rate'])} | "
            f"CL RT={val_cl['mean_rt_cos']:.3f} SemR@1={_fmt_pct(val_cl['val_closed_loop_sem_r1'])} "
            f"EntRec={_fmt_pct(val_cl['entity_recall'])} NonStut={_fmt_pct(val_cl['non_stutter'])} "
            f"({arm_payload['elapsed_s']:.1f}s)",
            flush=True,
        )

    return {
        "evaluate_val_latent_uses_pointer_fusion": True,
        "arms": arm_results,
    }


# ---------------------------------------------------------------------------
# 5. Probe S0-2: Real Next-Beat Conditional-Mean Decode Falsification Test
# ---------------------------------------------------------------------------


def _load_corpus_prompt_first_beat_pairs(
    tokenizer: Any,
    cot_sample_path: Optional[str],
    val_recs: Optional[Sequence[dict]],
    use_bilingual_chunker: bool,
    max_chunk_tokens: int,
    max_records: int = 2000,
) -> List[Dict[str, str]]:
    """Collect `(prompt, first_answer_beat, lang)` pairs from CoT sample JSONL and/or `val_recs`."""
    pairs: List[Dict[str, str]] = []
    seen_prompts: set[str] = set()

    def _add_pair(prompt_txt: str, ans_txt: str, lang_hint: str = "") -> None:
        p = (prompt_txt or "").strip()
        a = (ans_txt or "").strip()
        if len(p) < 4 or len(a) < 3:
            return
        if p in seen_prompts:
            return
        sents = decompose_target_into_macro_and_beats(
            a,
            tokenizer,
            max_sent_chars=120 if use_bilingual_chunker else 88,
            max_beats_per_sent=8,
            target_chunk_tokens=10,
            max_chunk_tokens=int(max_chunk_tokens),
            use_bilingual_chunker=bool(use_bilingual_chunker),
        )
        if not sents or not sents[0][1]:
            return
        first_beat = sents[0][1][0].strip()
        if len(first_beat) < 2:
            return
        lg = (lang_hint or "").strip().lower()
        if not lg:
            lg = "zh" if (_is_zh_text(p) or _is_zh_text(first_beat)) else "en"
        seen_prompts.add(p)
        pairs.append({"prompt": p, "first_beat": first_beat, "lang": "zh" if lg.startswith("zh") else "en"})

    if cot_sample_path and os.path.isfile(cot_sample_path):
        with open(cot_sample_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                if len(pairs) >= int(max_records):
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p_txt = str(rec.get("prompt_text", rec.get("prompt", "")) or "")
                ans_raw = rec.get("ans_sents")
                if isinstance(ans_raw, list) and ans_raw:
                    a_txt = str(ans_raw[0])
                elif isinstance(ans_raw, str):
                    a_txt = ans_raw
                else:
                    a_txt = str(rec.get("ans_text", rec.get("answer", rec.get("target_text", ""))) or "")
                _add_pair(p_txt, a_txt, lang_hint=str(rec.get("lang", "") or ""))

    if val_recs:
        for rec in val_recs:
            if len(pairs) >= int(max_records):
                break
            _add_pair(
                str(rec.get("ctx_text", "") or ""),
                str(rec.get("target_text", "") or ""),
                lang_hint="",
            )
    return pairs


@torch.no_grad()
def _mine_corpus_neighbor_groups(
    pairs: Sequence[Dict[str, str]],
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    k_groups: int = 16,
    max_m: int = 8,
    use_bf16: bool = False,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Mine up to `k_groups` bilingual anchors (half ZH, half EN) and top-`max_m` neighbor GT beats."""
    if len(pairs) < 2:
        return []
    prompts = [p["prompt"] for p in pairs]
    z_prompts = encode_texts_to_zgod(
        prompts, encoder, tokenizer, device, max_len=96, use_bf16=use_bf16
    )
    u_prompts = planner.whitener.whiten_unit(z_prompts)  # (N, D)
    sim_mat = torch.matmul(u_prompts, u_prompts.T).cpu()  # (N, N)

    zh_idxs = [i for i, p in enumerate(pairs) if p["lang"] == "zh"]
    en_idxs = [i for i, p in enumerate(pairs) if p["lang"] == "en"]
    rng = random.Random(int(seed) + 2026)
    rng.shuffle(zh_idxs)
    rng.shuffle(en_idxs)

    half = max(1, int(k_groups) // 2)
    chosen_anchors: List[int] = []
    chosen_anchors.extend(zh_idxs[:half])
    chosen_anchors.extend(en_idxs[: int(k_groups) - len(chosen_anchors)])
    if len(chosen_anchors) < int(k_groups):
        rem = [i for i in range(len(pairs)) if i not in set(chosen_anchors)]
        rng.shuffle(rem)
        chosen_anchors.extend(rem[: int(k_groups) - len(chosen_anchors)])

    groups: List[Dict[str, Any]] = []
    for g_i, anc_idx in enumerate(chosen_anchors):
        anc = pairs[anc_idx]
        order = torch.argsort(sim_mat[anc_idx], descending=True).tolist()
        conts: List[str] = [anc["first_beat"]]
        nbr_sims: List[float] = [1.0]
        seen_tgts = {anc["first_beat"].strip().lower()}
        for cand_idx in order:
            if cand_idx == anc_idx:
                continue
            cand_beat = pairs[cand_idx]["first_beat"]
            norm_b = cand_beat.strip().lower()
            if norm_b in seen_tgts:
                continue
            seen_tgts.add(norm_b)
            conts.append(cand_beat)
            nbr_sims.append(float(sim_mat[anc_idx, cand_idx].item()))
            if len(conts) >= int(max_m):
                break
        if len(conts) >= 2:
            groups.append(
                {
                    "tag": f"corpus_{anc['lang']}_{g_i:02d}",
                    "lang": anc["lang"],
                    "prompt": anc["prompt"],
                    "continuations": conts,
                    "neighbor_prompt_cos": nbr_sims,
                }
            )
    return groups


@torch.no_grad()
def _evaluate_mean_decode_group_set(
    groups: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    m_values: Sequence[int] = (1, 2, 4, 8),
    coarse_k: int = 128,
    k_simplex_candidates: int = 4,
    use_bf16: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run mean-decode math + `k=1024` & `k=128` Left-Brain decoding over a list of groups."""
    has_pca = left_bundle.get("pca") is not None
    decode_ks: List[Tuple[str, Optional[int]]] = [("k1024", None)]
    if has_pca:
        decode_ks.append((f"k{int(coarse_k)}", int(coarse_k)))

    per_group_out: List[Dict[str, Any]] = []
    agg_by_m: Dict[int, Dict[str, List[float]]] = {int(m): {} for m in m_values}

    for g_idx, grp in enumerate(groups):
        prompt = str(grp["prompt"])
        lang = str(grp["lang"])
        conts = list(grp["continuations"])

        z_prompt = encode_texts_to_zgod(
            [prompt], encoder, tokenizer, device, max_len=96, use_bf16=use_bf16
        )
        u_prompt = planner.whitener.whiten_unit(z_prompt)[0]
        z_conts = encode_texts_to_zgod(
            conts, encoder, tokenizer, device, max_len=64, use_bf16=use_bf16
        )
        u_conts = planner.whitener.whiten_unit(z_conts)

        m_stats = compute_conditional_mean_stats(u_conts, u_prompt, m_values=m_values)
        m_entries: Dict[str, Any] = {}

        for m_val, st in m_stats.items():
            u_bar = st["u_mean"].unsqueeze(0).to(device)  # (1, D)
            z_raw_bar, z_wht_bar = planner.whitener.to_left_brain_pair(
                planner.whitener.unit_to_wht_shell(u_bar)
            )
            dec_by_k: Dict[str, Any] = {}
            for k_label, k_arg in decode_ks:
                dec = decode_z_batch_with_left_brain(
                    planner=planner,
                    left_bundle=left_bundle,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    prompt_texts=[prompt],
                    z_chunk_raw=z_raw_bar,
                    z_chunk_wht=z_wht_bar,
                    langs=[lang],
                    coarse_proj_k=k_arg,
                    z_macro_wht=None,
                    has_macro=0.0,
                    k_simplex_candidates=k_simplex_candidates,
                    seed=int(seed) + 3100 + g_idx * 97 + m_val * 13 + (0 if k_arg is None else k_arg),
                )
                txt = dec["texts"][0]
                rt_raw = dec["rt_cos_raw"][0]
                rt_wht = dec["rt_cos_wht"][0]
                ovl = compute_prompt_lex_overlap(txt, prompt, lang=lang)
                nst = float(non_stutter_rate(txt))
                dec_by_k[k_label] = {
                    "text": txt,
                    "mode": dec["modes"][0],
                    "rt_cos_raw": rt_raw,
                    "rt_cos_wht": rt_wht,
                    "prompt_lex_overlap": ovl,
                    "non_stutter": nst,
                }
                bucket = agg_by_m[m_val]
                bucket.setdefault(f"{k_label}_rt_cos_raw", []).append(rt_raw)
                bucket.setdefault(f"{k_label}_rt_cos_wht", []).append(rt_wht)
                bucket.setdefault(f"{k_label}_prompt_lex_overlap", []).append(ovl)
                bucket.setdefault(f"{k_label}_non_stutter", []).append(nst)

            bucket = agg_by_m[m_val]
            bucket.setdefault("pre_norm_length", []).append(float(st["pre_norm_length"]))
            bucket.setdefault("cos_mean_prompt", []).append(float(st["cos_mean_prompt"]))
            bucket.setdefault("cos_single_gt_prompt", []).append(float(st["cos_single_gt_prompt"]))
            bucket.setdefault("mean_to_gt_cos", []).append(float(st["mean_to_gt_cos"]))
            bucket.setdefault("mean_copy_prev_trap", []).append(float(st["mean_copy_prev_trap"]))

            m_entries[str(m_val)] = {
                "m": m_val,
                "pre_norm_length": float(st["pre_norm_length"]),
                "cos_mean_prompt": float(st["cos_mean_prompt"]),
                "cos_single_gt_prompt": float(st["cos_single_gt_prompt"]),
                "mean_to_gt_cos": float(st["mean_to_gt_cos"]),
                "mean_copy_prev_trap": float(st["mean_copy_prev_trap"]),
                "decoded": dec_by_k,
            }

        per_group_out.append(
            {
                "tag": grp["tag"],
                "lang": lang,
                "prompt": prompt,
                "continuations": conts,
                "by_m": m_entries,
            }
        )

    summary_by_m: Dict[str, Dict[str, float]] = {}
    for m_val in m_values:
        b = agg_by_m[int(m_val)]
        if not b:
            continue
        summary_by_m[str(int(m_val))] = {k: _safe_mean(v) for k, v in b.items()}
        summary_by_m[str(int(m_val))]["n_groups"] = float(len(b.get("pre_norm_length", [])))

    return {
        "n_groups": len(per_group_out),
        "decode_ks": [kl for kl, _ in decode_ks],
        "summary_by_m": summary_by_m,
        "groups": per_group_out,
    }


@torch.no_grad()
def run_probe_s0_2_mean_decode(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    cot_sample_path: Optional[str] = None,
    val_recs: Optional[Sequence[dict]] = None,
    k_corpus_groups: int = 16,
    coarse_k: int = 128,
    k_simplex_candidates: int = 4,
    use_bf16: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Probe S0-2: Real Next-Beat Conditional-Mean Decode Falsification Test."""
    planner.eval()
    t0 = time.perf_counter()
    curated_res = _evaluate_mean_decode_group_set(
        groups=CURATED_S0_2_MULTI_CONTINUATION_GROUPS,
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        m_values=(1, 2, 4, 8),
        coarse_k=int(coarse_k),
        k_simplex_candidates=int(k_simplex_candidates),
        use_bf16=use_bf16,
        seed=int(seed),
    )

    max_chunk_toks = planner.max_en_chunk_tokens if planner.use_bilingual_chunker else 12
    pairs = _load_corpus_prompt_first_beat_pairs(
        tokenizer=tokenizer,
        cot_sample_path=cot_sample_path,
        val_recs=val_recs,
        use_bilingual_chunker=planner.use_bilingual_chunker,
        max_chunk_tokens=max_chunk_toks,
    )
    corpus_groups = _mine_corpus_neighbor_groups(
        pairs=pairs,
        planner=planner,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        k_groups=int(k_corpus_groups),
        max_m=8,
        use_bf16=use_bf16,
        seed=int(seed),
    )
    corpus_res: Optional[Dict[str, Any]] = None
    if corpus_groups:
        corpus_res = _evaluate_mean_decode_group_set(
            groups=corpus_groups,
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            m_values=(1, 2, 4, 8),
            coarse_k=int(coarse_k),
            k_simplex_candidates=int(k_simplex_candidates),
            use_bf16=use_bf16,
            seed=int(seed) + 500,
        )

    elapsed = float(time.perf_counter() - t0)
    print(
        f"[S0-2] Done ({elapsed:.1f}s) | curated={curated_res['n_groups']} groups | "
        f"corpus_mined={0 if corpus_res is None else corpus_res['n_groups']} groups",
        flush=True,
    )
    return {
        "elapsed_s": elapsed,
        "curated": curated_res,
        "corpus_mined": corpus_res,
    }


# ---------------------------------------------------------------------------
# 6. Shared Val Flow-Branch Collector for S0-3 & S0-4
# ---------------------------------------------------------------------------


@torch.no_grad()
def _inspect_flow_head_branches(
    head: Any,
    cond: torch.Tensor,
    whitener: Any,
    u_prev: Optional[torch.Tensor],
    u_macro: Optional[torch.Tensor],
    steps: int,
    generator: Optional[torch.Generator],
) -> Dict[str, torch.Tensor]:
    """Run `ModeQuerySubspaceGeodesicHeadV5` without ranking away branch order `0..K-1`."""
    mu_u, sigma_128 = head.predict_prior(cond, u_prev=u_prev, u_macro=u_macro)
    u0_k = head._build_k_initial_points(
        mu_u, sigma_128, whitener, deterministic=False, generator=generator
    )
    u_end_k, _, _ = head._unroll_k_geodesic(
        u0_k, cond, steps=int(steps), u_prev=u_prev, u_macro=u_macro
    )
    u_bk = F.normalize(u_end_k.transpose(0, 1).contiguous(), p=2, dim=-1, eps=1e-6)  # (B, K, D)
    energy_scores = head.energy_scorer(
        u_bk, cond, whitener, mu_u=mu_u, u_macro=u_macro, u_prev=u_prev
    )  # (B, K)
    return {
        "mu_u": mu_u,
        "sigma_128": sigma_128,
        "u_bk": u_bk,
        "energy_scores": energy_scores,
    }


@torch.no_grad()
def collect_val_flow_branch_records(
    planner: Phase5V6ReasoningPlanner,
    val_enc: Dict[str, Any],
    device: torch.device,
    flow_steps: int = 8,
    seed: int = 42,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Collect per-step `(mu_u, u_bk, energy_scores, u_fused, u_gt, u_ctx, u_prev, has_prev)` on Val.

    Runs teacher-forced steps over `val_enc` for BOTH `macro_flow_head` and `micro_flow_head`
    so Probes S0-3 and S0-4 share exact, consistent Val tensors without redundant compute.
    """
    planner.eval()
    p_z = val_enc["prompt_beat_z_raw"].to(device)
    p_r = val_enc["prompt_beat_role"].to(device)
    p_m = val_enc["prompt_beat_mask"].to(device)
    p_mic_z = val_enc["prompt_micro_z_raw"].to(device)
    p_mic_r = val_enc["prompt_micro_role"].to(device)
    p_mic_m = val_enc["prompt_micro_mask"].to(device)
    ctx_z = val_enc["ctx_z_raw"].to(device)
    sent_z = val_enc["ans_sent_macro_z_raw"].to(device)
    s_val = val_enc["ans_sent_valid"].to(device).bool()
    beat_z = val_enc["ans_beat_z_raw"].to(device)
    b_val = val_enc["ans_beat_valid"].to(device).bool() & s_val.unsqueeze(-1)
    pool: FrozenKnowledgePool = val_enc["knowledge_pool"]

    n, s_max, m_max, d_z = beat_z.shape
    prefill = planner._encode_prompt_and_prefill(
        prompt_beat_z_raw=p_z,
        prompt_beat_role=p_r,
        prompt_beat_mask=p_m,
        ctx_z_raw=ctx_z,
        knowledge_pool=pool,
    )
    h_ctx = prefill["h_ctx"]
    u_ctx = prefill["u_ctx"]
    r_prefill = prefill["r_prefill"]
    prompt_u = prefill["prompt_u"]
    prompt_ctx_h = prefill["prompt_ctx_h"]
    prompt_role = prefill["prompt_role"]
    prompt_mask = prefill["prompt_mask"]
    micro_states = prefill["micro_states"]

    u_query = planner._compute_prompt_query_anchor(prompt_u, prompt_role, prompt_mask, u_ctx)
    query_excl_mask = planner._build_query_exclusion_mask(prompt_role, prompt_mask)
    p_mic_z_eff, p_mic_u, p_mic_role, p_mic_mask = planner._prepare_prompt_micro_pool(
        prompt_micro_z_raw=p_mic_z,
        prompt_micro_role=p_mic_r,
        prompt_micro_mask=p_mic_m,
        prompt_beat_z_raw=p_z,
        prompt_u=prompt_u,
        prompt_role=prompt_role,
        prompt_mask=prompt_mask,
    )
    mic_query_excl = planner._build_query_exclusion_mask(p_mic_role, p_mic_mask)

    u_sent_gt = planner.whitener.whiten_unit(sent_z.reshape(-1, d_z)).view(n, s_max, d_z)
    u_beat_gt = planner.whitener.whiten_unit(beat_z.reshape(-1, d_z)).view(n, s_max, m_max, d_z)

    macro_states = planner.macro_stream.init_state(n, device)
    zeros_u = torch.zeros((n, d_z), device=device, dtype=torch.float32)
    u_prev_macro = zeros_u.clone()
    u_last_micro = zeros_u.clone()
    u_prev_beat = zeros_u.clone()
    r_prev_prompt = r_prefill.clone()
    soft_deflator = (
        SoftTurnSpokenSubspaceDeflatorV6(n, d_z, r_max=16, device=device)
        if planner.use_soft_gs
        else None
    )
    gen = _make_generator(device, int(seed) + 13103)

    def _empty_bucket() -> Dict[str, List[torch.Tensor]]:
        return {
            "mu_u": [],
            "sigma_128": [],
            "u_bk": [],
            "energy_scores": [],
            "u_fused": [],
            "u_gt": [],
            "u_ctx": [],
            "u_prev": [],
            "has_prev": [],
            "ptr_pi": [],
        }

    mac_b = _empty_bucket()
    mic_b = _empty_bucket()

    for s in range(s_max):
        act_s = s_val[:, s]
        if not bool(act_s.any()):
            continue
        r_macro_ctx = r_prev_prompt if planner.uses_r_prev_feedback else r_prefill
        hm_s, mc_s, next_mac = planner.step_macro(
            h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = planner._masked_state_select(act_s, next_mac, macro_states)
        idx_s = torch.nonzero(act_s, as_tuple=False).squeeze(-1)

        m_br = _inspect_flow_head_branches(
            planner.macro_flow_head,
            mc_s[idx_s],
            planner.whitener,
            u_prev=(u_prev_macro[idx_s] if s > 0 else None),
            u_macro=u_ctx[idx_s],
            steps=int(flow_steps),
            generator=gen,
        )
        top1_m_idx = m_br["energy_scores"].argmax(dim=-1)
        u_gen_mac_s = m_br["u_bk"].gather(
            1, top1_m_idx.view(-1, 1, 1).expand(-1, 1, d_z)
        ).squeeze(1)
        if soft_deflator is not None and s >= 1:
            u_gen_mac_s, _ = soft_deflator.soft_deflate(
                u_gen_mac_s, alpha=planner.current_soft_gs_alpha(), row_indices=idx_s
            )
        if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
            u_anc_m = u_query[idx_s] if s == 0 else u_prev_macro[idx_s]
            ptr_m = planner.prompt_pointer_head(
                q_state=hm_s[idx_s],
                r_prompt=r_macro_ctx[idx_s],
                u_gen_prior=u_gen_mac_s,
                prompt_u=prompt_u[idx_s],
                prompt_role=prompt_role[idx_s],
                prompt_mask=prompt_mask[idx_s],
                visited_mask=query_excl_mask[idx_s],
                level_id=2,
                u_anchor=u_anc_m,
            )
            u_m_fused, _, _, _ = planner._apply_pointer_fusion_inference(
                ptr_m, u_gen_mac_s, prompt_beat_z_raw=p_z[idx_s]
            )
            pi_m = ptr_m["pi"]
        else:
            u_m_fused = u_gen_mac_s
            pi_m = torch.zeros((idx_s.numel(),), device=device, dtype=torch.float32)

        mac_b["mu_u"].append(m_br["mu_u"].detach().cpu())
        mac_b["sigma_128"].append(m_br["sigma_128"].detach().cpu())
        mac_b["u_bk"].append(m_br["u_bk"].detach().cpu())
        mac_b["energy_scores"].append(m_br["energy_scores"].detach().cpu())
        mac_b["u_fused"].append(u_m_fused.detach().cpu())
        mac_b["u_gt"].append(u_sent_gt[idx_s, s].detach().cpu())
        mac_b["u_ctx"].append(u_ctx[idx_s].detach().cpu())
        mac_b["u_prev"].append(u_prev_macro[idx_s].detach().cpu())
        mac_b["has_prev"].append(torch.full((idx_s.numel(),), bool(s > 0), dtype=torch.bool))
        mac_b["ptr_pi"].append(pi_m.detach().cpu())

        u_macro_pred_full = zeros_u.clone()
        u_macro_pred_full[idx_s] = u_m_fused
        ans_micro_visited = mic_query_excl.clone()

        for k in range(m_max):
            act_b = b_val[:, s, k]
            if not bool(act_b.any()):
                continue
            h_mic, mic_c, r_p_k, next_mics = planner.step_micro(
                phase_id=1,
                h_ctx=h_ctx,
                h_macro=hm_s,
                u_macro=u_macro_pred_full,
                u_prev_beat=u_prev_beat,
                beat_idx=torch.full((n,), k, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = planner._masked_state_select(act_b, next_mics, micro_states)
            r_prev_prompt = torch.where(act_b.unsqueeze(-1), r_p_k, r_prev_prompt)
            idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1)

            b_br = _inspect_flow_head_branches(
                planner.micro_flow_head,
                mic_c[idx_b],
                planner.whitener,
                u_prev=(u_prev_beat[idx_b] if (s > 0 or k > 0) else None),
                u_macro=u_macro_pred_full[idx_b],
                steps=int(flow_steps),
                generator=gen,
            )
            top1_b_idx = b_br["energy_scores"].argmax(dim=-1)
            u_gen_b = b_br["u_bk"].gather(
                1, top1_b_idx.view(-1, 1, 1).expand(-1, 1, d_z)
            ).squeeze(1)
            if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
                ptr_b = planner.prompt_pointer_head(
                    q_state=h_mic[idx_b],
                    r_prompt=r_p_k[idx_b],
                    u_gen_prior=u_gen_b,
                    prompt_u=p_mic_u[idx_b],
                    prompt_role=p_mic_role[idx_b],
                    prompt_mask=p_mic_mask[idx_b],
                    visited_mask=ans_micro_visited[idx_b],
                    level_id=1,
                    u_anchor=u_macro_pred_full[idx_b],
                )
                u_b_fused, _, _, _ = planner._apply_pointer_fusion_inference(
                    ptr_b, u_gen_b, prompt_beat_z_raw=p_mic_z_eff[idx_b]
                )
                pi_b = ptr_b["pi"]
            else:
                u_b_fused = u_gen_b
                pi_b = torch.zeros((idx_b.numel(),), device=device, dtype=torch.float32)

            mic_b["mu_u"].append(b_br["mu_u"].detach().cpu())
            mic_b["sigma_128"].append(b_br["sigma_128"].detach().cpu())
            mic_b["u_bk"].append(b_br["u_bk"].detach().cpu())
            mic_b["energy_scores"].append(b_br["energy_scores"].detach().cpu())
            mic_b["u_fused"].append(u_b_fused.detach().cpu())
            mic_b["u_gt"].append(u_beat_gt[idx_b, s, k].detach().cpu())
            mic_b["u_ctx"].append(u_ctx[idx_b].detach().cpu())
            mic_b["u_prev"].append(u_prev_beat[idx_b].detach().cpu())
            mic_b["has_prev"].append(
                torch.full((idx_b.numel(),), bool(s > 0 or k > 0), dtype=torch.bool)
            )
            mic_b["ptr_pi"].append(pi_b.detach().cpu())

            u_cur_gt = u_beat_gt[:, s, k]
            u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_prev_beat)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_last_micro)

        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_sent_gt[:, s], u_prev_macro)
        if soft_deflator is not None:
            soft_deflator.push(u_sent_gt[:, s], active_mask=act_s)

    def _finalize(bucket: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return {k: torch.cat(v, dim=0) for k, v in bucket.items() if v}

    return {"macro": _finalize(mac_b), "micro": _finalize(mic_b)}


# ---------------------------------------------------------------------------
# 7. Probe S0-3: K=4 Mode-Query Branch Collapse & Diversity Audit
# ---------------------------------------------------------------------------


def _summarize_branch_diversity_records(
    rec: Dict[str, torch.Tensor],
    branch_load_ema: torch.Tensor,
) -> Dict[str, Any]:
    """Compute pairwise diversity, tether, trap-escape, and energy-vs-oracle metrics."""
    mu_u = F.normalize(rec["mu_u"].float(), p=2, dim=-1, eps=1e-6)
    sigma_128 = rec["sigma_128"].float()
    u_bk = F.normalize(rec["u_bk"].float(), p=2, dim=-1, eps=1e-6)  # (N, K, D)
    e_sc = rec["energy_scores"].float()  # (N, K)
    u_gt = F.normalize(rec["u_gt"].float(), p=2, dim=-1, eps=1e-6)
    u_prev = rec["u_prev"].float()
    has_prev = rec["has_prev"].bool() & (u_prev.norm(p=2, dim=-1) > 1e-4)

    n_items, k_modes, _ = u_bk.shape

    # 1. Pairwise inter-branch cosine (a < b)
    pair_vals: List[float] = []
    if k_modes >= 2:
        sim_kk = torch.bmm(u_bk, u_bk.transpose(1, 2))  # (N, K, K)
        tri = torch.triu(torch.ones((k_modes, k_modes), dtype=torch.bool), diagonal=1)
        pair_vals = [float(x) for x in sim_kk[:, tri].reshape(-1).tolist()]

    # 2. Branch-to-anchor tether cosine cos(u_k, mu_u)
    tether_nk = (u_bk * mu_u.unsqueeze(1)).sum(dim=-1)  # (N, K)
    tether_flat = tether_nk.reshape(-1)
    cone_norm = sigma_128.pow(2).sum(dim=-1).sqrt()

    # 3. GT cosine & Energy top-1 vs Oracle best-of-K
    cos_mu_gt = (mu_u * u_gt).sum(dim=-1)  # (N,)
    cos_bk_gt = (u_bk * u_gt.unsqueeze(1)).sum(dim=-1)  # (N, K)
    e_top1_idx = e_sc.argmax(dim=-1)  # (N,)
    oracle_idx = cos_bk_gt.argmax(dim=-1)  # (N,)
    rows = torch.arange(n_items)
    cos_e_top1_gt = cos_bk_gt[rows, e_top1_idx]
    cos_oracle_gt = cos_bk_gt[rows, oracle_idx]
    oracle_match = (e_top1_idx == oracle_idx).float().mean().item()
    sel_hist = [
        float((e_top1_idx == ki).float().mean().item()) for ki in range(k_modes)
    ]

    # 4. CopyPrevTrap: anchor vs per-branch vs energy top-1 vs any-of-K escapes
    if bool(has_prev.any()):
        u_p_n = F.normalize(u_prev[has_prev], p=2, dim=-1, eps=1e-6)
        c_mu_prev = (mu_u[has_prev] * u_p_n).sum(dim=-1)
        c_mu_gt_p = cos_mu_gt[has_prev]
        anchor_trapped = c_mu_prev > c_mu_gt_p  # (N_p,)

        c_bk_prev = (u_bk[has_prev] * u_p_n.unsqueeze(1)).sum(dim=-1)  # (N_p, K)
        c_bk_gt_p = cos_bk_gt[has_prev]
        branch_trapped = c_bk_prev > c_bk_gt_p  # (N_p, K)
        branch_escaped = ~branch_trapped
        any_branch_escapes = branch_escaped.any(dim=-1)

        e_idx_p = e_top1_idx[has_prev]
        e_rows_p = torch.arange(int(has_prev.sum().item()))
        e_top1_trapped = branch_trapped[e_rows_p, e_idx_p]

        anchor_trap_rate = float(anchor_trapped.float().mean().item())
        per_branch_trap_rates = [
            float(branch_trapped[:, ki].float().mean().item()) for ki in range(k_modes)
        ]
        e_top1_trap_rate = float(e_top1_trapped.float().mean().item())
        any_escape_overall = float(any_branch_escapes.float().mean().item())
        if bool(anchor_trapped.any()):
            any_escape_given_anchor_trapped = float(
                any_branch_escapes[anchor_trapped].float().mean().item()
            )
        else:
            any_escape_given_anchor_trapped = 1.0
        n_with_prev = int(has_prev.sum().item())
    else:
        anchor_trap_rate = 0.0
        per_branch_trap_rates = [0.0 for _ in range(k_modes)]
        e_top1_trap_rate = 0.0
        any_escape_overall = 0.0
        any_escape_given_anchor_trapped = 0.0
        n_with_prev = 0

    ema_f = branch_load_ema.detach().cpu().float()
    ema_p = ema_f.clamp(min=1e-6)
    ema_p = ema_p / ema_p.sum().clamp(min=1e-6)
    ema_ent = float(-(ema_p * torch.log(ema_p)).sum().item())

    return {
        "n_items": int(n_items),
        "n_with_prev": int(n_with_prev),
        "num_modes": int(k_modes),
        "pairwise_cos_mean": _safe_mean(pair_vals),
        "pairwise_cos_p10": _quantile(pair_vals, 0.10),
        "pairwise_cos_p50": _quantile(pair_vals, 0.50),
        "pairwise_cos_p90": _quantile(pair_vals, 0.90),
        "tether_cos_mean": float(tether_flat.mean().item()),
        "tether_cos_min": float(tether_flat.min().item()),
        "tether_cos_max": float(tether_flat.max().item()),
        "tether_per_branch_mean": [float(tether_nk[:, ki].mean().item()) for ki in range(k_modes)],
        "sigma_128_mean": float(sigma_128.mean().item()),
        "sigma_cone_norm_mean": float(cone_norm.mean().item()),
        "anchor_copy_prev_trap_rate": anchor_trap_rate,
        "per_branch_copy_prev_trap_rate": per_branch_trap_rates,
        "mean_branch_copy_prev_trap_rate": _safe_mean(per_branch_trap_rates),
        "energy_top1_copy_prev_trap_rate": e_top1_trap_rate,
        "any_of_k_escapes_trap_overall": any_escape_overall,
        "any_of_k_escapes_trap_when_anchor_trapped": any_escape_given_anchor_trapped,
        "mu_u_wht_cos": float(cos_mu_gt.mean().item()),
        "energy_top1_wht_cos": float(cos_e_top1_gt.mean().item()),
        "oracle_best_k_wht_cos": float(cos_oracle_gt.mean().item()),
        "energy_vs_oracle_gap": float((cos_oracle_gt - cos_e_top1_gt).mean().item()),
        "energy_oracle_match_acc": float(oracle_match),
        "selected_branch_hist": sel_hist,
        "branch_load_ema": [float(x) for x in ema_f.tolist()],
        "branch_load_entropy": ema_ent,
    }


@torch.no_grad()
def run_probe_s0_3_branch_diversity(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_enc: Dict[str, Any],
    device: torch.device,
    val_records: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    coarse_proj_k: Optional[int] = 128,
    k_simplex_candidates: int = 4,
    flow_steps: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Probe S0-3: K=4 Mode-Query Branch Collapse & Diversity Audit + Showcase 4-Branch Decode."""
    planner.eval()
    t0 = time.perf_counter()
    if val_records is None:
        val_records = collect_val_flow_branch_records(
            planner=planner, val_enc=val_enc, device=device, flow_steps=flow_steps, seed=seed
        )

    micro_summary = _summarize_branch_diversity_records(
        val_records["micro"], planner.micro_flow_head.branch_load_ema
    )
    macro_summary = _summarize_branch_diversity_records(
        val_records["macro"], planner.macro_flow_head.branch_load_ema
    )

    # First answer beat of all 6 curated showcase prompts (pure flow, zero pointer snap!)
    sc_prompts = [item["prompt"] for item in CURATED_BILINGUAL_SHOWCASE_PROMPTS]
    sc_langs = [item["lang"] for item in CURATED_BILINGUAL_SHOWCASE_PROMPTS]
    bsz = len(sc_prompts)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    gen = _make_generator(device, int(seed) + 13133)

    p_z_raw, p_role, p_mask, ctx_z_raw = planner._encode_prompt_beats_for_rollout(
        prompt_texts=sc_prompts,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_ctx_len=96,
        return_micro=False,
    )
    default_span_toks = 40 if planner.use_bilingual_chunker else 28
    frozen_pool = build_clause_intact_knowledge_pool(
        prompt_texts=sc_prompts,
        external_knowledge_texts=None,
        encoder=encoder,
        tokenizer=tokenizer,
        whitener=planner.whitener,
        device=device,
        max_span_tokens=default_span_toks,
        pad_token_id=pad_id,
        source_tag="turn_start_frozen",
        use_bilingual_chunker=planner.use_bilingual_chunker,
    )
    prefill = planner._encode_prompt_and_prefill(
        prompt_beat_z_raw=p_z_raw,
        prompt_beat_role=p_role,
        prompt_beat_mask=p_mask,
        ctx_z_raw=ctx_z_raw,
        knowledge_pool=frozen_pool,
    )
    h_ctx = prefill["h_ctx"]
    u_ctx = prefill["u_ctx"]
    r_prefill = prefill["r_prefill"]
    prompt_u = prefill["prompt_u"]
    prompt_ctx_h = prefill["prompt_ctx_h"]
    prompt_role = prefill["prompt_role"]
    prompt_mask = prefill["prompt_mask"]
    micro_states = prefill["micro_states"]

    zeros_u = torch.zeros((bsz, planner.d_z), device=device, dtype=torch.float32)
    macro_states = planner.macro_stream.init_state(bsz, device)
    hm_0, mc_0, _ = planner.step_macro(h_ctx, r_prefill, zeros_u, zeros_u, 0, macro_states)
    m0_out = planner.macro_flow_head.sample(
        mc_0, planner.whitener, u_prev=None, u_macro=u_ctx, steps=flow_steps, deterministic=False, generator=gen
    )
    u_macro_0 = m0_out["u_pred"]
    z_macro_wht_0 = m0_out["z_wht_exact"]

    _, mic_c_0, _, _ = planner.step_micro(
        phase_id=1,
        h_ctx=h_ctx,
        h_macro=hm_0,
        u_macro=u_macro_0,
        u_prev_beat=zeros_u,
        beat_idx=torch.zeros((bsz,), device=device, dtype=torch.long),
        micro_states=micro_states,
        prompt_u=prompt_u,
        prompt_role=prompt_role,
        prompt_mask=prompt_mask,
        prompt_ctx_h=prompt_ctx_h,
        r_prev_prompt=r_prefill,
    )
    sc_br = _inspect_flow_head_branches(
        planner.micro_flow_head,
        mic_c_0,
        planner.whitener,
        u_prev=None,
        u_macro=u_macro_0,
        steps=flow_steps,
        generator=gen,
    )
    mu_sc = sc_br["mu_u"]  # (B, D)
    u_bk_sc = sc_br["u_bk"]  # (B, K, D)
    e_sc = sc_br["energy_scores"]  # (B, K)
    k_modes = int(u_bk_sc.size(1))

    # Decode mu_u and each of the K branches (pure flow, zero pointer snap)
    z_mu_raw, z_mu_wht = planner.whitener.to_left_brain_pair(
        planner.whitener.unit_to_wht_shell(mu_sc)
    )
    dec_mu = decode_z_batch_with_left_brain(
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        prompt_texts=sc_prompts,
        z_chunk_raw=z_mu_raw,
        z_chunk_wht=z_mu_wht,
        langs=sc_langs,
        coarse_proj_k=coarse_proj_k,
        z_macro_wht=z_macro_wht_0,
        has_macro=1.0,
        k_simplex_candidates=k_simplex_candidates,
        seed=int(seed) + 4100,
    )
    dec_branches: List[Dict[str, Any]] = []
    for ki in range(k_modes):
        z_k_raw, z_k_wht = planner.whitener.to_left_brain_pair(
            planner.whitener.unit_to_wht_shell(u_bk_sc[:, ki])
        )
        dec_k = decode_z_batch_with_left_brain(
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            prompt_texts=sc_prompts,
            z_chunk_raw=z_k_raw,
            z_chunk_wht=z_k_wht,
            langs=sc_langs,
            coarse_proj_k=coarse_proj_k,
            z_macro_wht=z_macro_wht_0,
            has_macro=1.0,
            k_simplex_candidates=k_simplex_candidates,
            seed=int(seed) + 4200 + ki * 101,
        )
        dec_branches.append(dec_k)

    showcase_branch_rows: List[Dict[str, Any]] = []
    for b_i, meta in enumerate(CURATED_BILINGUAL_SHOWCASE_PROMPTS):
        u_b = u_bk_sc[b_i]  # (K, D)
        pair_b: List[float] = []
        if k_modes >= 2:
            sim_b = torch.matmul(u_b, u_b.T)
            tri = torch.triu(torch.ones((k_modes, k_modes), dtype=torch.bool), diagonal=1)
            pair_b = [float(x) for x in sim_b[tri].cpu().tolist()]
        best_k = int(e_sc[b_i].argmax().item())
        branches_info: List[Dict[str, Any]] = []
        for ki in range(k_modes):
            branches_info.append(
                {
                    "k": ki,
                    "is_energy_top1": bool(ki == best_k),
                    "energy": float(e_sc[b_i, ki].item()),
                    "cos_to_mu": float((u_b[ki] * mu_sc[b_i]).sum().item()),
                    "cos_to_ctx": float((u_b[ki] * u_ctx[b_i]).sum().item()),
                    "decoded_text": dec_branches[ki]["texts"][b_i],
                    "rt_cos_raw": dec_branches[ki]["rt_cos_raw"][b_i],
                }
            )
        showcase_branch_rows.append(
            {
                "tag": meta["tag"],
                "lang": meta["lang"],
                "prompt": meta["prompt"],
                "pairwise_cos_mean": _safe_mean(pair_b),
                "mu_u": {
                    "cos_to_ctx": float((mu_sc[b_i] * u_ctx[b_i]).sum().item()),
                    "decoded_text": dec_mu["texts"][b_i],
                    "rt_cos_raw": dec_mu["rt_cos_raw"][b_i],
                },
                "branches": branches_info,
            }
        )

    elapsed = float(time.perf_counter() - t0)
    print(
        f"[S0-3] Done ({elapsed:.1f}s) | micro pair_cos={micro_summary['pairwise_cos_mean']:.3f} "
        f"tether={micro_summary['tether_cos_mean']:.3f} "
        f"e_top1={micro_summary['energy_top1_wht_cos']:.3f} vs boK={micro_summary['oracle_best_k_wht_cos']:.3f} "
        f"(oracle_acc={_fmt_pct(micro_summary['energy_oracle_match_acc'])}) | "
        f"any_escape|anc_trap={_fmt_pct(micro_summary['any_of_k_escapes_trap_when_anchor_trapped'])}",
        flush=True,
    )
    return {
        "elapsed_s": elapsed,
        "micro_flow_head": micro_summary,
        "macro_flow_head": macro_summary,
        "showcase_first_answer_beat": showcase_branch_rows,
    }


# ---------------------------------------------------------------------------
# 8. Probe S0-4: Parallel-vs-Orthogonal New-Information Progression Decomposition
# ---------------------------------------------------------------------------


def _run_orth_decomposition_on_bucket(rec: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Compare `mu_u`, `u_energy_top1`, `u_oracle_best4`, and `u_fused` via Gram-Schmidt decomposition."""
    mu_u = F.normalize(rec["mu_u"].float(), p=2, dim=-1, eps=1e-6)
    u_bk = F.normalize(rec["u_bk"].float(), p=2, dim=-1, eps=1e-6)  # (N, K, D)
    e_sc = rec["energy_scores"].float()
    u_fused = F.normalize(rec["u_fused"].float(), p=2, dim=-1, eps=1e-6)
    u_gt = F.normalize(rec["u_gt"].float(), p=2, dim=-1, eps=1e-6)
    u_ctx = F.normalize(rec["u_ctx"].float(), p=2, dim=-1, eps=1e-6)
    u_prev = rec["u_prev"].float()

    n_items, _, d_z = u_bk.shape
    rows = torch.arange(n_items)
    e_top1_idx = e_sc.argmax(dim=-1)
    oracle_idx = (u_bk * u_gt.unsqueeze(1)).sum(dim=-1).argmax(dim=-1)
    u_e_top1 = u_bk[rows, e_top1_idx]
    u_oracle = u_bk[rows, oracle_idx]

    predictors = {
        "mu_u": mu_u,
        "u_energy_top1": u_e_top1,
        "u_oracle_best4": u_oracle,
        "u_fused": u_fused,
    }
    return {
        name: decompose_parallel_orthogonal(pred, u_gt, u_ctx, u_prev)
        for name, pred in predictors.items()
    }


@torch.no_grad()
def run_probe_s0_4_orth_decomposition(
    planner: Phase5V6ReasoningPlanner,
    val_enc: Dict[str, Any],
    device: torch.device,
    val_records: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    flow_steps: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Probe S0-4: Parallel-vs-Orthogonal New-Information Progression Decomposition."""
    planner.eval()
    t0 = time.perf_counter()
    if val_records is None:
        val_records = collect_val_flow_branch_records(
            planner=planner, val_enc=val_enc, device=device, flow_steps=flow_steps, seed=seed
        )

    micro_all = _run_orth_decomposition_on_bucket(val_records["micro"])
    macro_all = _run_orth_decomposition_on_bucket(val_records["macro"])

    has_prev_mic = val_records["micro"]["has_prev"].bool() & (
        val_records["micro"]["u_prev"].float().norm(p=2, dim=-1) > 1e-4
    )
    micro_with_prev: Optional[Dict[str, Any]] = None
    if bool(has_prev_mic.any()):
        sub_mic = {k: v[has_prev_mic] for k, v in val_records["micro"].items()}
        micro_with_prev = _run_orth_decomposition_on_bucket(sub_mic)

    elapsed = float(time.perf_counter() - t0)
    m_top1 = micro_all["u_energy_top1"]
    print(
        f"[S0-4] Done ({elapsed:.1f}s) | micro(u_energy_top1): "
        f"gt_parE={m_top1['gt_parallel_energy_frac']:.3f} vs pred_parE={m_top1['pred_parallel_energy_frac']:.3f} | "
        f"total_cos={m_top1['total_wht_cos']:.3f} = par({m_top1['parallel_contribution']:.3f}) + "
        f"orth({m_top1['orthogonal_contribution']:.3f}) | orth_dir_cos={m_top1['orthogonal_dir_cos']:.3f}",
        flush=True,
    )
    return {
        "elapsed_s": elapsed,
        "micro_all": micro_all,
        "micro_with_prev": micro_with_prev,
        "macro_all": macro_all,
    }


# ---------------------------------------------------------------------------
# 9. Human-Readable Markdown Report Generator
# ---------------------------------------------------------------------------


def format_s0_markdown_report(report: Dict[str, Any]) -> str:
    """Format the full S0 diagnostic probe results into a crisp Markdown report."""
    meta = report.get("meta", {})
    lines: List[str] = [
        "# Phase 5 v6.3 S0 Diagnostic Probe Report (#131)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**Probes**: `{','.join(meta.get('probes', []))}` | **Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **v6 Checkpoint**: `{meta.get('v6_ckpt', 'synthetic')}`",
        f"- **Left Brain**: `p4={meta.get('p4_ckpt', 'synthetic')}`, "
        f"`v46_mounted={meta.get('v46_mounted', False)}`, `zh_k128_mode={meta.get('v46_zh_k128_mode', 'exact')}`, "
        f"`eval_coarse_proj_k={meta.get('eval_coarse_proj_k', None)}`",
        "",
    ]

    # --- S0-1 ---
    s01 = report.get("s0_1")
    if s01 is not None:
        lines += [
            "## 1. Probe S0-1: Pointer-Copy Hijack Ablation",
            "",
            "> Note: `evaluate_val_latent_v6` evaluates pointer-fused macro/micro predictions (`prompt_pointer_head` + `_apply_pointer_fusion_inference`). The `no_ptr` arm zeros `pi` globally (including `A_active` narrowing and Route A `free_gen_mask`).",
            "",
            "| Arm | `snap_thr` | `fused_wht` | `fused_raw` | `bo4_raw` | `CopyPrevTrap` | `mean_pi` | `snap_rate` | `CL RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in s01.get("arms", []):
            vc = a["val_closed_loop"]
            lines.append(
                f"| `{a['arm']}` | `{a['copy_snap_threshold']:.2f}` | `{_fmt_f3(a['fused_micro_wht'])}` | "
                f"`{_fmt_f3(a['fused_micro_raw'])}` | `{_fmt_f3(a['pure_flow_bo4_raw'])}` | "
                f"`{_fmt_pct(a['fused_copy_prev_trap'])}` | `{_fmt_f3(a['mean_pi'])}` | "
                f"`{_fmt_pct(a['snap_rate'])}` | `{_fmt_f3(vc['mean_rt_cos'])}` | "
                f"`{_fmt_pct(vc['val_closed_loop_sem_r1'])}` | `{_fmt_pct(vc['entity_recall'])}` | "
                f"`{_fmt_pct(vc['non_stutter'])}` | `{_fmt_pct(vc['utf8_valid_rate'])}` |"
            )

        lines += ["", "### S0-1 Side-by-Side Bilingual Showcase (`<think>` + `<answer>` + `pi`)", ""]
        arms_list = s01.get("arms", [])
        if arms_list and arms_list[0].get("showcase"):
            n_sc = len(arms_list[0]["showcase"])
            for idx in range(n_sc):
                base_row = arms_list[0]["showcase"][idx]
                lines.append(f"#### `{base_row['tag']}` (`{base_row['lang']}`)")
                lines.append(f"- **Prompt**: `{base_row['prompt']}`")
                lines.append("")
                lines.append("| Arm | `pi` | `RT` | `<think>` | `<answer>` |")
                lines.append("|---|---:|---:|---|---|")
                for a in arms_list:
                    r = a["showcase"][idx]
                    th = (r["decoded_think"] or "(0-think)").replace("|", "\\|").replace("\n", " ")
                    ans = (r["answer_text"] or "").replace("|", "\\|").replace("\n", " ")
                    lines.append(
                        f"| `{a['arm']}` | `{r['mean_ptr_pi']:.2f}` | `{r['mean_rt_cos']:.3f}` | `{th}` | `{ans}` |"
                    )
                lines.append("")

    # --- S0-2 ---
    s02 = report.get("s0_2")
    if s02 is not None:
        lines += ["## 2. Probe S0-2: Real Next-Beat Conditional-Mean Decode Falsification Test", ""]
        for split_label, split_key in (("Curated Bilingual Set", "curated"), ("Corpus-Mined Neighborhood Set", "corpus_mined")):
            sub = s02.get(split_key)
            if not sub:
                continue
            dks = sub.get("decode_ks", ["k1024"])
            hdr = "| `M` | `pre_norm` | `cos(mean,prm)` | `cos(1gt,prm)` | `mean->gt` | `MeanTrap` |"
            sep = "|---:|---:|---:|---:|---:|---:|"
            for kl in dks:
                hdr += f" `{kl} RT` | `{kl} PrmOvl` | `{kl} NonStut` |"
                sep += "---:|---:|---:|"
            lines += [f"### {split_label} (`n={sub['n_groups']}` groups)", "", hdr, sep]
            for m_str, stats in sub.get("summary_by_m", {}).items():
                row = (
                    f"| `{m_str}` | `{_fmt_f3(stats.get('pre_norm_length', 0.0))}` | "
                    f"`{_fmt_f3(stats.get('cos_mean_prompt', 0.0))}` | "
                    f"`{_fmt_f3(stats.get('cos_single_gt_prompt', 0.0))}` | "
                    f"`{_fmt_f3(stats.get('mean_to_gt_cos', 0.0))}` | "
                    f"`{_fmt_pct(stats.get('mean_copy_prev_trap', 0.0))}` |"
                )
                for kl in dks:
                    row += (
                        f" `{_fmt_f3(stats.get(f'{kl}_rt_cos_raw', 0.0))}` | "
                        f"`{_fmt_pct(stats.get(f'{kl}_prompt_lex_overlap', 0.0))}` | "
                        f"`{_fmt_pct(stats.get(f'{kl}_non_stutter', 0.0))}` |"
                    )
                lines.append(row)
            lines.append("")

            # Print actual decoded strings (all groups for curated; top 4 for corpus_mined)
            show_groups = sub.get("groups", []) if split_key == "curated" else sub.get("groups", [])[:4]
            for g in show_groups:
                lines.append(f"#### `{g['tag']}` (`{g['lang']}`) — `{g['prompt']}`")
                lines.append("")
                ghdr = "| `M` | `pre_norm` | `cos(mean,prm)` |"
                gsep = "|---:|---:|---:|"
                for kl in dks:
                    ghdr += f" `{kl}` decoded (RT / PrmOvl) |"
                    gsep += "---|"
                lines += [ghdr, gsep]
                for m_str, entry in g.get("by_m", {}).items():
                    row = f"| `{m_str}` | `{entry['pre_norm_length']:.3f}` | `{entry['cos_mean_prompt']:.3f}` |"
                    for kl in dks:
                        d_k = entry["decoded"].get(kl, {})
                        txt = str(d_k.get("text", "")).replace("|", "\\|").replace("\n", " ")
                        row += f" `{txt}` (`{d_k.get('rt_cos_raw', 0.0):.2f}` / `{_fmt_pct(d_k.get('prompt_lex_overlap', 0.0))}`) |"
                    lines.append(row)
                lines.append("")

    # --- S0-3 ---
    s03 = report.get("s0_3")
    if s03 is not None:
        lines += [
            "## 3. Probe S0-3: `K=4` Mode-Query Branch Collapse & Diversity Audit",
            "",
            "| Head | `pair_cos` (p10/p50/p90) | `tether(mu)` (min/max) | `AncTrap` | `E_top1 Trap` | `AnyEsc|AncTrap` | `mu_wht` | `E_top1_wht` | `Oracle_boK` | `OracleAcc` | `branch_load_ema` |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for h_name, h_key in (("micro_flow_head", "micro_flow_head"), ("macro_flow_head", "macro_flow_head")):
            h = s03.get(h_key, {})
            ema_str = ",".join(f"{x:.2f}" for x in h.get("branch_load_ema", []))
            lines.append(
                f"| `{h_name}` | `{h.get('pairwise_cos_mean', 0.0):.3f}` (`{h.get('pairwise_cos_p10', 0.0):.2f}`/`{h.get('pairwise_cos_p50', 0.0):.2f}`/`{h.get('pairwise_cos_p90', 0.0):.2f}`) | "
                f"`{h.get('tether_cos_mean', 0.0):.3f}` (`{h.get('tether_cos_min', 0.0):.2f}`/`{h.get('tether_cos_max', 0.0):.2f}`) | "
                f"`{_fmt_pct(h.get('anchor_copy_prev_trap_rate', 0.0))}` | "
                f"`{_fmt_pct(h.get('energy_top1_copy_prev_trap_rate', 0.0))}` | "
                f"`{_fmt_pct(h.get('any_of_k_escapes_trap_when_anchor_trapped', 0.0))}` | "
                f"`{_fmt_f3(h.get('mu_u_wht_cos', 0.0))}` | `{_fmt_f3(h.get('energy_top1_wht_cos', 0.0))}` | "
                f"`{_fmt_f3(h.get('oracle_best_k_wht_cos', 0.0))}` | "
                f"`{_fmt_pct(h.get('energy_oracle_match_acc', 0.0))}` | `[{ema_str}]` |"
            )
        lines += ["", "### S0-3 Showcase First Answer Beat: All `K` Branches + `mu_u` (Pure Flow, No Pointer Snap)", ""]
        for row in s03.get("showcase_first_answer_beat", []):
            lines.append(f"#### `{row['tag']}` (`{row['lang']}` | `pair_cos={row['pairwise_cos_mean']:.3f}`)")
            lines.append(f"- **Prompt**: `{row['prompt']}`")
            mu_d = row["mu_u"]
            mu_txt = str(mu_d["decoded_text"]).replace("|", "\\|").replace("\n", " ")
            lines.append("")
            lines.append("| Branch | `Energy` | `cos(u, mu)` | `cos(u, ctx)` | `RT` | Decoded Text |")
            lines.append("|---|---:|---:|---:|---:|---|")
            lines.append(
                f"| `mu_u` | `-` | `1.000` | `{mu_d['cos_to_ctx']:.3f}` | `{mu_d['rt_cos_raw']:.3f}` | `{mu_txt}` |"
            )
            for br in row["branches"]:
                star = " *" if br["is_energy_top1"] else ""
                b_txt = str(br["decoded_text"]).replace("|", "\\|").replace("\n", " ")
                lines.append(
                    f"| `k={br['k']}{star}` | `{br['energy']:.3f}` | `{br['cos_to_mu']:.3f}` | "
                    f"`{br['cos_to_ctx']:.3f}` | `{br['rt_cos_raw']:.3f}` | `{b_txt}` |"
                )
            lines.append("")

    # --- S0-4 ---
    s04 = report.get("s0_4")
    if s04 is not None:
        lines += [
            "## 4. Probe S0-4: Parallel-vs-Orthogonal New-Information Progression Decomposition",
            "",
            "> Subspace: $S_{\\text{known}} = \\text{span}(u_{\\text{ctx}}, u_{\\text{prev}})$ via exact 2-vector Modified Gram-Schmidt.",
            "",
        ]
        for label, key in (
            ("Answer Micro-Beats (All Steps)", "micro_all"),
            ("Answer Micro-Beats (Steps with `u_prev`)", "micro_with_prev"),
            ("Answer Macro-Sentences (All Steps)", "macro_all"),
        ):
            sub = s04.get(key)
            if not sub:
                continue
            lines += [
                f"### {label}",
                "",
                "| Predictor | `gt_par_E` | `pred_par_E` | `excess` | `total_wht_cos` | `par_contrib` | `orth_contrib` | **`orth_dir_cos`** | `par_share` |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for pred_name in ("mu_u", "u_energy_top1", "u_oracle_best4", "u_fused"):
                st = sub.get(pred_name)
                if not st:
                    continue
                lines.append(
                    f"| `{pred_name}` | `{_fmt_f3(st['gt_parallel_energy_frac'])}` | "
                    f"`{_fmt_f3(st['pred_parallel_energy_frac'])}` | `{st['parallel_energy_excess']:+.3f}` | "
                    f"`{_fmt_f3(st['total_wht_cos'])}` | `{_fmt_f3(st['parallel_contribution'])}` | "
                    f"`{_fmt_f3(st['orthogonal_contribution'])}` | **`{_fmt_f3(st['orthogonal_dir_cos'])}`** | "
                    f"`{_fmt_pct(st['parallel_share_of_total_cos'])}` |"
                )
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 10. Orchestrator & CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 5 v6.3 S0 Diagnostic Probe Suite (#131)")
    p.add_argument(
        "--probes",
        type=str,
        default="all",
        help="Comma-separated probes from {s0_1,s0_2,s0_3,s0_4} or 'all'.",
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
    p.add_argument(
        "--p4_ckpt",
        type=str,
        default="checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors",
    )
    p.add_argument(
        "--v46_adapters_path",
        type=str,
        default="checkpoints/p4_v46_cartridge_left_brain/phase4_v46_cartridge_adapters_bf16.safetensors",
    )
    p.add_argument("--v46_cartridge_dir", type=str, default="checkpoints/p15_cartridge_omni16k")
    p.add_argument("--v46_zh_k128_mode", type=str, default="exact", choices=["exact", "coarse"])
    p.add_argument("--v46_lora_r", type=int, default=16)
    p.add_argument("--v46_lora_alpha", type=float, default=16.0)
    p.add_argument("--v46_prior_weight", type=float, default=0.1)
    p.add_argument("--pca_basis_path", type=str, default="checkpoints/p4_v44_gta_cache/pca_basis_v44.pt")
    p.add_argument(
        "--val_corpus",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/corpus_planb_50k.jsonl",
    )
    p.add_argument(
        "--cot_sample_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument("--n_val_chains", type=int, default=128)
    p.add_argument("--n_cl_prompts", type=int, default=16)
    p.add_argument("--k_corpus_groups", type=int, default=16)
    p.add_argument("--eval_coarse_proj_k", type=int, default=128)
    p.add_argument("--k_simplex_rerank", type=int, default=4)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/s0_diagnostic_probe_131",
    )
    return p


def parse_probe_list(spec: str) -> List[str]:
    raw = str(spec or "all").strip().lower()
    if raw == "all":
        return list(ALL_PROBE_NAMES)
    selected: List[str] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if p not in ALL_PROBE_NAMES:
            raise ValueError(f"Unknown probe {p!r}; expected one of {ALL_PROBE_NAMES} or 'all'")
        if p not in selected:
            selected.append(p)
    if not selected:
        raise ValueError("No probes selected.")
    return selected


def run_s0_probe_suite(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_enc: Dict[str, Any],
    cl_prompts: List[Dict[str, Any]],
    val_recs: Sequence[dict],
    thresholds: Dict[str, float],
    eval_args: argparse.Namespace,
    probes: Sequence[str],
    device: torch.device,
    out_dir: str,
    meta: Optional[Dict[str, Any]] = None,
    cot_sample_path: Optional[str] = None,
    k_corpus_groups: int = 16,
    flow_steps: int = 8,
    seed: int = 42,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Execute requested S0 probes and write `s0_report.json` + `s0_report.md` into `out_dir`."""
    t_start = time.perf_counter()
    probe_list = list(probes)
    report: Dict[str, Any] = {
        "meta": {
            "device": str(device),
            "seed": int(seed),
            "probes": probe_list,
            "v46_mounted": bool(left_bundle.get("v46_model") is not None),
            "v46_zh_k128_mode": str(left_bundle.get("v46_zh_k128_mode", "exact")),
            "eval_coarse_proj_k": getattr(eval_args, "eval_coarse_proj_k", None),
            **(meta or {}),
        }
    }

    if "s0_1" in probe_list:
        report["s0_1"] = run_probe_s0_1_pointer_ablation(
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            val_enc=val_enc,
            cl_prompts=cl_prompts,
            thresholds=thresholds,
            eval_args=eval_args,
            device=device,
            flow_steps=flow_steps,
            seed=seed,
        )

    if "s0_2" in probe_list:
        coarse_k = getattr(eval_args, "eval_coarse_proj_k", 128) or 128
        report["s0_2"] = run_probe_s0_2_mean_decode(
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            cot_sample_path=cot_sample_path,
            val_recs=val_recs,
            k_corpus_groups=k_corpus_groups,
            coarse_k=int(coarse_k),
            k_simplex_candidates=int(getattr(eval_args, "k_simplex_rerank", 4)),
            use_bf16=use_bf16,
            seed=seed,
        )

    cached_val_records: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
    if ("s0_3" in probe_list) or ("s0_4" in probe_list):
        cached_val_records = collect_val_flow_branch_records(
            planner=planner,
            val_enc=val_enc,
            device=device,
            flow_steps=flow_steps,
            seed=seed,
        )

    if "s0_3" in probe_list:
        report["s0_3"] = run_probe_s0_3_branch_diversity(
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            val_enc=val_enc,
            device=device,
            val_records=cached_val_records,
            coarse_proj_k=getattr(eval_args, "eval_coarse_proj_k", 128),
            k_simplex_candidates=int(getattr(eval_args, "k_simplex_rerank", 4)),
            flow_steps=flow_steps,
            seed=seed,
        )

    if "s0_4" in probe_list:
        report["s0_4"] = run_probe_s0_4_orth_decomposition(
            planner=planner,
            val_enc=val_enc,
            device=device,
            val_records=cached_val_records,
            flow_steps=flow_steps,
            seed=seed,
        )

    report["meta"]["total_elapsed_s"] = float(time.perf_counter() - t_start)

    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "s0_report.json")
    md_path = os.path.join(out_dir, "s0_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_s0_markdown_report(report))
    print(f"[S0 DONE] Wrote {json_path} and {md_path} ({report['meta']['total_elapsed_s']:.1f}s)", flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    probes = parse_probe_list(args.probes)
    set_seed(int(args.seed))
    device = resolve_s0_device(args.device)
    use_bf16 = bool(device.type == "cuda" and _has_native_bf16(device))
    print(f"[S0] device={device} use_bf16={use_bf16} probes={probes}", flush=True)

    tokenizer = CharTokenizer()
    pad_id = int(tokenizer.pad_token_id)

    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder = p1_bundle["encoder"]
    left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

    pca_basis = attach_p4_pca_basis_if_present(left_bundle, args.p4_ckpt, device)
    if pca_basis is None and args.pca_basis_path and os.path.isfile(args.pca_basis_path):
        pca_basis = PrincipalSubspaceBasis.load(args.pca_basis_path, device=device)
        left_bundle["pca"] = pca_basis
        print(f"[S0] Loaded PCA basis from {args.pca_basis_path}", flush=True)

    if args.v46_adapters_path or args.v46_cartridge_dir:
        attach_v46_cartridge_if_configured(left_bundle, args, device)

    v6_bundle = load_phase5_v6_planner(args.v6_ckpt, device=device)
    planner: Phase5V6ReasoningPlanner = v6_bundle["planner"]
    thresholds = {
        "need_think_threshold": float(v6_bundle["need_think_threshold"]),
        "think_stop_threshold": float(v6_bundle["think_stop_threshold"]),
        "beat_stop_threshold": float(v6_bundle["beat_stop_threshold"]),
        "turn_stop_threshold": float(v6_bundle["turn_stop_threshold"]),
    }

    # Strictly lock planner whitener g_mean / g_std to frozen #098 Left Brain
    d_z = int(planner.whitener.d_z)
    planner.whitener.g_mean.copy_(
        left_bundle["stats"]["g_mean"].detach().to(device=device, dtype=torch.float32).reshape(d_z)
    )
    planner.whitener.g_std.copy_(
        left_bundle["stats"]["g_std"].detach().to(device=device, dtype=torch.float32).reshape(d_z)
    )
    if args.principal_basis_path and os.path.isfile(args.principal_basis_path):
        cached = torch.load(args.principal_basis_path, map_location="cpu", weights_only=False)
        c_basis = cached.get("principal_basis")
        if isinstance(c_basis, torch.Tensor) and tuple(c_basis.shape) == (
            d_z,
            int(planner.whitener.principal_rank),
        ):
            planner.whitener.principal_basis.copy_(c_basis.to(device=device, dtype=torch.float32))
            if "principal_singular_vals" in cached:
                planner.whitener.principal_singular_vals.copy_(
                    cached["principal_singular_vals"].to(device=device, dtype=torch.float32)
                )
            print(f"[S0] Loaded principal_basis from {args.principal_basis_path}", flush=True)

    use_bil = bool(planner.use_bilingual_chunker)
    max_chunk_tokens = int(planner.max_en_chunk_tokens) if use_bil else 12
    kb_span_tokens = 40 if use_bil else 28
    max_sent_chars = 120 if use_bil else 88

    val_corpus_arg = args.val_corpus if (args.val_corpus and os.path.isfile(args.val_corpus)) else None
    sampler = DualSourceReasoningSamplerV6(
        tokenizer=tokenizer,
        omni_jsonl_path=None,
        val_corpus_path=val_corpus_arg,
        cot_jsonl_path=None,
        cot_mix_ratio=0.0,
        max_prompt_beats=16,
        max_prompt_micro_beats=32,
        max_think_beats=max(8, int(planner.max_think_beats)),
        max_sentences=4,
        max_beats_per_sent=8,
        max_kb_spans=16,
        kb_span_tokens=kb_span_tokens,
        target_chunk_tokens=10,
        max_chunk_tokens=max_chunk_tokens,
        max_sent_chars=max_sent_chars,
        max_ctx_len=96,
        max_active_len=192,
        seed=int(args.seed),
        use_bilingual_chunker=use_bil,
    )

    eval_args = argparse.Namespace(
        seed=int(args.seed),
        bf16=use_bf16,
        batch_size=8,
        eval_val_chains=int(args.n_val_chains),
        eval_closed_loop_prompts=int(args.n_cl_prompts),
        k_simplex_rerank=int(args.k_simplex_rerank),
        eval_coarse_proj_k=int(args.eval_coarse_proj_k) if args.eval_coarse_proj_k else None,
        max_think_beats=max(8, int(planner.max_think_beats)),
        max_sentences=4,
        max_beats_per_sent=8,
        target_chunk_tokens=10,
        max_chunk_tokens=max_chunk_tokens,
        max_sent_chars=max_sent_chars,
        max_ctx_len=96,
        max_active_len=192,
    )

    val_raw_batch = _build_val_eval_batch_v6(sampler.val_recs, sampler, eval_args)
    val_enc = encode_reasoning_batch(
        encoder, planner.whitener, val_raw_batch, pad_id, device, use_bf16=use_bf16
    )
    assert_encoded_batch_healthy(val_enc, min_norm=1e-3)
    cl_prompts = _select_stratified_val_closed_loop_prompts(
        sampler.val_recs,
        tokenizer,
        n_prompts=int(args.n_cl_prompts),
        use_bilingual_chunker=use_bil,
        max_chunk_tokens=max_chunk_tokens,
    )

    return run_s0_probe_suite(
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        val_enc=val_enc,
        cl_prompts=cl_prompts,
        val_recs=sampler.val_recs,
        thresholds=thresholds,
        eval_args=eval_args,
        probes=probes,
        device=device,
        out_dir=args.out_dir,
        meta={
            "v6_ckpt": args.v6_ckpt,
            "p1_ckpt": args.p1_ckpt,
            "p4_ckpt": args.p4_ckpt,
            "n_val_chains": int(args.n_val_chains),
            "n_cl_prompts": int(args.n_cl_prompts),
            "thresholds": thresholds,
        },
        cot_sample_path=args.cot_sample_path,
        k_corpus_groups=int(args.k_corpus_groups),
        flow_steps=int(args.flow_steps),
        seed=int(args.seed),
        use_bf16=use_bf16,
    )


if __name__ == "__main__":
    main()
