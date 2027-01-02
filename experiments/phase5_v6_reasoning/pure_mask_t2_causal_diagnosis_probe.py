#!/usr/bin/env python3
"""Causal Diagnosis Probe for Pure t=0 Masked Simplex T2 (b=1) (Task #148).

0-CU local Apple Silicon MPS / CUDA / CPU causal diagnostic suite resolving the 3 core
diagnostic pitfalls uncovered after Task #146 (`T2_PureMask_B1` `Val_CE_t0 = 4.295`,
`ZH_BgHit = 80.9%`, `NonStut = 99.9%`):

  - **Module 1 (Pitfall 1 — Right-Brain Noise vs Left-Brain Capacity Decomposition)**:
      Computes & caches exact GT `z_chunk_gt_raw` / `z_chunk_gt_wht` (frozen `P1 v3` + exact
      `v6.3` whitener) for all `17,642` Train + `1,934` Val Chinese micro-beats, trains
      `T2_OracleGT_B1` under bit-exact `#146` hyperparameters (`LoRA r=16, alpha=16.0, b=1,
      steps=1600, bs=64, lr=3e-4, prefix_dropout_prob=0.25, seed=42`, keeping `z_macro_wht`,
      `ctx_ids`, `a_ids`, `beat_idx` identical to `T2_Arm1_B1`), and evaluates the full
      `3 x 2` cross-matrix (`S0_Frozen098`, `T2_Arm1_B1`, `T2_OracleGT_B1`) x (`Eval_GT`,
      `Eval_Arm1`) with explicit variance/attribution breakdown.
  - **Module 2 (Pitfall 2 — Unbiased External Bigram + Phrase-Loop + Fair Temp Sweep)**:
      Scores both `#146`'s saved closed-loop/showcase outputs AND held-out Val decodes on
      strictly disjoint external Chinese bigram tables (`Ext_BgHit_ge2`, `Ext_BgHit_ge5` vs
      `Train_BgHit`), adds multi-gram phrase-loop metrics (`rep_2gram_rate`, `rep_3gram_rate`,
      `rep_4gram_rate`, `unique_char_ratio`, `max_span_loop_len`), and sweeps fair decoding
      settings (`K=1 T=0.0` pure greedy, `K=4 T=0.55 top_k=12`, `K=4 T=0.85 top_k=40`,
      `K=4 T=1.00 top_k=vocab_size` untruncated full softmax) vs `S0_Frozen098` (`K=1, K=4`).
  - **Module 3 (Pitfall 3 — Anti-#092 Positional `z`-Dependency, Long-Beat `L=24..40` & Latency)**:
      Measures zero-leak per-position `Delta_CE(pos) = CE(z_swap) - CE(z_true)` and token-level
      swap win rate on both short Val beats (`L <= 20`) and `128` real external long Chinese
      beats (`L = 24..40`), runs long-beat end-to-end decode + `64`-pair half-split `CondSwap`
      (first-half vs second-half `z_j` vs `z_i` margin), logs unconstrained `length_predictor`
      behavior on `L=24..40`, and measures exact synchronized wall-clock latency & forward-pass
      crossover curves `L in {8, 12, 16, 20, 24, 28, 32, 40}` (`L_wall*`, `L_fwd*`).

Strict Guardrails (#092, #120, #139, #142, #146):
  - Zero edits to `model/pure_mask_block_ladder_lora_v1.py` or any existing tracked file.
  - Base `#098` (`SimplexFlowBrocaV43`) and `length_predictor` remain 100% frozen
    (`base_weights_max_abs_diff == 0.0`).
  - Pure `t=0` masked canvas (`z_t = 0.0`, `t_slot = 0.0` on all unlocked slots — zero `#142` leak).
  - ZERO `.index_copy_`, ZERO `.double()` / `float64`, ZERO coupled `.to(device=..., dtype=...)`,
    ZERO unconditional `non_blocking=True`.
  - NEVER pass `top_k=0` for full softmax (clamps to `1` in `_apply_topk_gumbel_perturbation`);
    always pass `top_k=int(ladder_broca.vocab_size)` for untruncated full softmax.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
import random
import sys
import time
from typing import AbstractSet, Any, Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import _clean_md_cell
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
    _build_lora_optimizer,
    _max_base_param_abs_diff,
    _snapshot_base_params_cpu,
    build_zh_train_bigram_table,
    compute_zh_bigram_hit_rate,
    extract_cjk_bigrams,
)
from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _safe_mean,
    resolve_s0_device,
)
from experiments.phase5_v6_reasoning.semi_parallel_lora_probe import (
    _char_bigram_f1,
    _decode_tok_ids,
    _is_token_seq_strict_utf8,
    _safe_encode_tokens,
    build_cond_swap_pairs,
)
from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1
from model.phase5_v6_reasoning_deltanet import load_frozen_simplex_broca_v43
from model.pure_mask_block_ladder_lora_v1 import (
    ARM_S0_FROZEN,
    ARM_T2_B1,
    PureMaskBlockLadderBrocaV1,
    group_utf8_char_units,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _fmt_f3,
    _fmt_pct,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    set_seed,
)
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
from training.train_phase5_v6_reasoning_cuda import attach_p4_pca_basis_if_present


DEFAULT_LATENCY_LENGTHS: Tuple[int, ...] = (8, 12, 16, 20, 24, 28, 32, 40)
SHORT_POS_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("1..4", 1, 4),
    ("5..8", 5, 8),
    ("9..12", 9, 12),
    ("13..16", 13, 16),
    ("17..20", 17, 20),
)
LONG_POS_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("1..8", 1, 8),
    ("9..16", 9, 16),
    ("17..24", 17, 24),
    ("25..32", 25, 32),
    ("33..40", 33, 40),
)

MODEL_NAMES_3X2: Tuple[str, ...] = (
    "S0_Frozen098",
    "T2_Arm1_B1",
    "T2_OracleGT_B1",
)
EVAL_CONDS_3X2: Tuple[str, ...] = (
    "Eval_GT",
    "Eval_Arm1",
)


# ---------------------------------------------------------------------------
# Device, Whitening, and Decoding-Settings Helpers (MPS-Safe, Zero float64)
# ---------------------------------------------------------------------------


def _sync_device(device: torch.device) -> None:
    """Synchronize MPS or CUDA streams before/after wall-clock latency measurements."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def whiten_z_god(
    z_raw: torch.Tensor,
    g_mean: torch.Tensor,
    g_std: torch.Tensor,
) -> torch.Tensor:
    """Exact `PureZGodWhitenerV5.whiten` formula in FP32 without coupled device+dtype casts."""
    z_f = z_raw.float()
    dev = z_f.device
    gm = g_mean.detach().float().reshape(-1).to(device=dev)
    gs = g_std.detach().float().reshape(-1).clamp(min=1e-5).to(device=dev)
    return (z_f - gm) / gs


@contextmanager
def temporary_ladder_sampling_config(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    sample_temp: float,
    top_k: int,
) -> Iterator[None]:
    """Temporarily set `(default_sample_temp, default_top_k)` on `ladder_broca` and always restore."""
    orig_temp = float(ladder_broca.default_sample_temp)
    orig_topk = int(ladder_broca.default_top_k)
    eff_topk = min(max(1, int(top_k)), int(ladder_broca.vocab_size))
    ladder_broca.default_sample_temp = float(sample_temp)
    ladder_broca.default_top_k = eff_topk
    try:
        yield
    finally:
        ladder_broca.default_sample_temp = orig_temp
        ladder_broca.default_top_k = orig_topk


def activate_model_variant(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    model_name: str,
    ckpt_map: Dict[str, str],
) -> Optional[str]:
    """Load and activate one of `S0_Frozen098`, `T2_Arm1_B1`, or `T2_OracleGT_B1` without base edits."""
    if model_name == "S0_Frozen098":
        ladder_broca.set_arm_mode(None)
        return None
    if model_name not in ckpt_map:
        raise KeyError(f"Missing LoRA checkpoint path for {model_name!r}; keys={list(ckpt_map.keys())}")
    ckpt_path = ckpt_map[model_name]
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"LoRA checkpoint for {model_name!r} not found: {ckpt_path}")
    ladder_broca.load_arm_checkpoint(ARM_T2_B1, ckpt_path)
    ladder_broca.set_arm_mode(ARM_T2_B1)
    return ARM_T2_B1


# ---------------------------------------------------------------------------
# Pure-Python Phrase-Loop, External Bigram, and UTF-8 Split Helpers
# ---------------------------------------------------------------------------


def _longest_repeated_nonoverlap_span(text: str, min_len: int = 3) -> int:
    """Return length of the longest contiguous substring of length >= `min_len` appearing >= 2x non-overlapping."""
    n = len(text)
    if n < 2 * min_len:
        return 0
    max_possible = n // 2
    # Binary search on span length L in [min_len, max_possible]
    lo = int(min_len)
    hi = int(max_possible)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        found = False
        first_pos: Dict[str, int] = {}
        for i in range(0, n - mid + 1):
            sub = text[i : i + mid]
            prev = first_pos.get(sub)
            if prev is None:
                first_pos[sub] = i
            elif (i - prev) >= mid:
                found = True
                break
        if found:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return int(best)


def compute_phrase_repetition_metrics(
    texts: Union[str, Sequence[str]],
) -> Dict[str, float]:
    """Compute character stutter + multi-gram phrase-loop metrics across outputs.

    Metrics:
      - `char_non_stut`: adjacent 1-char non-stutter rate (identical to `#146`).
      - `rep_2gram_rate`: mean per-output `1 - unique_2grams / total_2grams` on non-space chars.
      - `rep_3gram_rate`: mean per-output `1 - unique_3grams / total_3grams` on non-space chars.
      - `rep_4gram_rate`: mean per-output `1 - unique_4grams / total_4grams` on non-space chars.
      - `unique_char_ratio`: mean per-output `unique_chars / total_chars` on non-space chars.
      - `max_span_loop_len`: mean per-output longest repeated non-overlapping substring (>= 3 chars).
    """
    seq = [texts] if isinstance(texts, str) else list(texts)
    if not seq:
        return {
            "char_non_stut": 1.0,
            "rep_2gram_rate": 0.0,
            "rep_3gram_rate": 0.0,
            "rep_4gram_rate": 0.0,
            "unique_char_ratio": 1.0,
            "max_span_loop_len": 0.0,
        }

    non_stut_list: List[float] = []
    rep2_list: List[float] = []
    rep3_list: List[float] = []
    rep4_list: List[float] = []
    uniq_char_list: List[float] = []
    max_span_list: List[float] = []

    for raw_t in seq:
        t_str = str(raw_t or "")
        non_stut_list.append(float(non_stutter_rate(t_str)))
        s = "".join(ch for ch in t_str if not ch.isspace())
        n = len(s)
        uniq_char_list.append(float(len(set(s))) / float(n) if n > 0 else 1.0)

        for n_g, acc in ((2, rep2_list), (3, rep3_list), (4, rep4_list)):
            if n < n_g:
                acc.append(0.0)
            else:
                grams = [s[i : i + n_g] for i in range(n - n_g + 1)]
                acc.append(1.0 - float(len(set(grams))) / float(len(grams)))

        max_span_list.append(float(_longest_repeated_nonoverlap_span(s, min_len=3)))

    return {
        "char_non_stut": _safe_mean(non_stut_list),
        "rep_2gram_rate": _safe_mean(rep2_list),
        "rep_3gram_rate": _safe_mean(rep3_list),
        "rep_4gram_rate": _safe_mean(rep4_list),
        "unique_char_ratio": _safe_mean(uniq_char_list),
        "max_span_loop_len": _safe_mean(max_span_list),
    }


def compute_multi_table_bigram_hits(
    texts: Union[str, Sequence[str]],
    ext_ge2_table: AbstractSet[str],
    ext_ge5_table: AbstractSet[str],
    train_table: AbstractSet[str],
) -> Dict[str, float]:
    """Score `texts` side-by-side on external (`ge2`, `ge5`) and in-domain (`train`) CJK bigrams."""
    ext_ge2 = compute_zh_bigram_hit_rate(texts, ext_ge2_table)
    ext_ge5 = compute_zh_bigram_hit_rate(texts, ext_ge5_table)
    train_hit = compute_zh_bigram_hit_rate(texts, train_table)
    return {
        "ext_bghit_ge2": float(ext_ge2),
        "ext_bghit_ge5": float(ext_ge5),
        "train_bghit": float(train_hit),
        "train_minus_ext_ge5": float(train_hit - ext_ge5),
    }


def load_external_zh_audit(
    audit_path: str,
) -> Dict[str, Any]:
    """Load strictly disjoint external Chinese bigram tables (`ge2`, `ge5`) & `128` long beats."""
    with open(audit_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        "meta": dict(raw.get("meta") or {}),
        "bigrams_ge2": frozenset(str(x) for x in raw.get("bigrams_ge2", [])),
        "bigrams_ge5": frozenset(str(x) for x in raw.get("bigrams_ge5", [])),
        "long_beats": list(raw.get("long_beats", [])),
    }


def build_deranged_swap_indices(
    z_raw: torch.Tensor,
    max_cos: float = 0.55,
    seed: int = 42,
) -> Tuple[List[int], float]:
    """Build deterministic derangement `j != i` with `cos(z_i, z_j) < max_cos` (fallback: argmin cos)."""
    n = int(z_raw.size(0))
    if n <= 1:
        return [0] * n, 1.0
    u = F.normalize(z_raw.detach().float().cpu(), p=2, dim=-1, eps=1e-6)
    sim = torch.matmul(u, u.T)
    rng = random.Random(int(seed) + 14801)
    swap_idx: List[int] = []
    pair_cos_vals: List[float] = []

    for i in range(n):
        row = sim[i]
        cands = [j for j in range(n) if j != i and float(row[j].item()) < float(max_cos)]
        if cands:
            j = rng.choice(cands)
        else:
            row_masked = row.clone()
            row_masked[i] = 2.0
            j = int(torch.argmin(row_masked).item())
        swap_idx.append(j)
        pair_cos_vals.append(float(row[j].item()))
    return swap_idx, _safe_mean(pair_cos_vals)


def split_utf8_safe_halves(
    token_ids: Sequence[int],
    valid_len: int,
) -> Tuple[List[int], List[int]]:
    """Split `token_ids[:valid_len]` into two non-empty UTF-8-safe contiguous halves."""
    lim = max(1, min(int(valid_len), len(token_ids)))
    seq = [int(x) for x in token_ids[:lim]]
    units = group_utf8_char_units(seq, lim)
    if len(units) <= 1:
        return list(seq), list(seq)
    mid_u = len(units) // 2
    cut_pos = int(units[mid_u][0])
    h1 = seq[:cut_pos] if cut_pos > 0 else seq[: int(units[0][1])]
    h2 = seq[cut_pos:] if cut_pos < lim else seq[int(units[-1][0]) :]
    return h1, h2


# ---------------------------------------------------------------------------
# Module 1: Exact GT `z_god` Cache, `T2_OracleGT_B1` Training & 3x2 Matrix
# ---------------------------------------------------------------------------


@torch.no_grad()
def _compute_split_gt_zgod(
    split_dict: Dict[str, Any],
    encoder: Any,
    g_mean: torch.Tensor,
    g_std: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Encode exact GT `z_chunk_gt_raw` (P1 v3) and `z_chunk_gt_wht` (whitener) for a split."""
    n_rows = int(split_dict["n_rows"])
    tgt_ids_cpu = split_dict["tgt_ids"].long()
    valid_len_cpu = split_dict["valid_len"].long()
    arm1_raw_cpu = split_dict["z_chunk_arm1_raw"].float()

    d_z = int(arm1_raw_cpu.size(-1))
    z_gt_raw_all = torch.zeros((n_rows, d_z), dtype=torch.float32)
    z_gt_wht_all = torch.zeros((n_rows, d_z), dtype=torch.float32)
    bs = max(1, int(batch_size))

    gm_dev = g_mean.detach().float().reshape(-1).to(device=device)
    gs_dev = g_std.detach().float().reshape(-1).clamp(min=1e-5).to(device=device)

    encoder.eval()
    for st in range(0, n_rows, bs):
        ed = min(st + bs, n_rows)
        vl_b = valid_len_cpu[st:ed]
        max_t = max(1, int(vl_b.max().item()))
        ids_b = tgt_ids_cpu[st:ed, :max_t].to(device=device)
        vl_dev = vl_b.to(device=device)
        mask_b = (
            torch.arange(max_t, device=device).unsqueeze(0) < vl_dev.unsqueeze(1)
        ).float()
        z_raw_b = encoder.encode_dual(
            ids_b, attention_mask=mask_b, return_hidden=False
        )["z_god"].float()
        z_wht_b = (z_raw_b - gm_dev) / gs_dev
        z_gt_raw_all[st:ed] = z_raw_b.detach().cpu()
        z_gt_wht_all[st:ed] = z_wht_b.detach().cpu()

    cos_arm1_gt = F.cosine_similarity(arm1_raw_cpu, z_gt_raw_all, dim=-1, eps=1e-6)
    return {
        "z_chunk_gt_raw": z_gt_raw_all,
        "z_chunk_gt_wht": z_gt_wht_all,
        "cos_arm1_vs_gt_mean": float(cos_arm1_gt.mean().item()) if n_rows > 0 else 0.0,
        "cos_arm1_vs_gt_std": float(cos_arm1_gt.std().item()) if n_rows > 1 else 0.0,
        "gt_raw_norm_mean": float(z_gt_raw_all.norm(dim=-1).mean().item()) if n_rows > 0 else 0.0,
        "gt_wht_norm_mean": float(z_gt_wht_all.norm(dim=-1).mean().item()) if n_rows > 0 else 0.0,
        "n_rows": int(n_rows),
    }


@torch.no_grad()
def build_or_load_gt_zgod_cache(
    pair_dataset: Dict[str, Any],
    encoder: Any,
    g_mean: torch.Tensor,
    g_std: torch.Tensor,
    cache_path: str,
    device: torch.device,
    batch_size: int = 256,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Compute or reload cached GT `z_chunk_gt_raw` / `z_chunk_gt_wht` for Train & Val splits."""
    n_train = int(pair_dataset["train"]["n_rows"])
    n_val = int(pair_dataset["val"]["n_rows"])
    d_z = int(pair_dataset["train"]["z_chunk_arm1_raw"].size(-1))

    if cache_path and (not rebuild) and os.path.isfile(cache_path):
        t0 = time.perf_counter()
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        c_meta = cached.get("meta", {})
        if (
            int(c_meta.get("n_train", -1)) == n_train
            and int(c_meta.get("n_val", -1)) == n_val
            and int(c_meta.get("d_z", -1)) == d_z
            and "train" in cached
            and "val" in cached
        ):
            print(
                f"[Diag148:GTCache] Loaded cached GT z_god from {cache_path} "
                f"(train_cos={cached['train']['cos_arm1_vs_gt_mean']:.4f}, "
                f"val_cos={cached['val']['cos_arm1_vs_gt_mean']:.4f}, "
                f"{time.perf_counter() - t0:.2f}s)",
                flush=True,
            )
            return cached

    t0 = time.perf_counter()
    tr_gt = _compute_split_gt_zgod(
        pair_dataset["train"], encoder, g_mean, g_std, device=device, batch_size=batch_size
    )
    va_gt = _compute_split_gt_zgod(
        pair_dataset["val"], encoder, g_mean, g_std, device=device, batch_size=batch_size
    )
    elapsed_s = float(time.perf_counter() - t0)
    payload: Dict[str, Any] = {
        "meta": {
            "format": "zh_gt_zgod_cache_v1_148",
            "n_train": n_train,
            "n_val": n_val,
            "d_z": d_z,
            "train_cos_arm1_vs_gt_mean": float(tr_gt["cos_arm1_vs_gt_mean"]),
            "val_cos_arm1_vs_gt_mean": float(va_gt["cos_arm1_vs_gt_mean"]),
            "elapsed_s": elapsed_s,
        },
        "train": tr_gt,
        "val": va_gt,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)
    print(
        f"[Diag148:GTCache] Built GT z_god cache: Train={n_train} "
        f"(cos_arm1_gt={tr_gt['cos_arm1_vs_gt_mean']:.4f}, norm={tr_gt['gt_raw_norm_mean']:.2f}) | "
        f"Val={n_val} (cos_arm1_gt={va_gt['cos_arm1_vs_gt_mean']:.4f}) ({elapsed_s:.1f}s)",
        flush=True,
    )
    return payload


def train_t2_oraclegt_b1(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    train_split: Dict[str, Any],
    z_chunk_gt_wht_train: torch.Tensor,
    encoder: Any,
    device: torch.device,
    steps: int = 1600,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    prefix_dropout_prob: float = 0.25,
    stutter_weight: float = 2.0,
    canvas_margin: int = 4,
    max_train_canvas_len: int = 24,
    pad_id: int = 256,
    oracle_ckpt_path: str = "checkpoints/pure_mask_t2_diag_148/t2_oraclegt_b1_lora.pt",
    retrain: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train `T2_OracleGT_B1` with bit-exact `#146` hyperparameters, varying ONLY `z_chunk_wht`."""
    if (not bool(retrain)) and oracle_ckpt_path and os.path.isfile(oracle_ckpt_path):
        loaded_meta = ladder_broca.load_arm_checkpoint(ARM_T2_B1, oracle_ckpt_path)
        print(
            f"[Diag148:Train] Reused existing T2_OracleGT_B1 checkpoint: {oracle_ckpt_path}",
            flush=True,
        )
        return {
            "model_name": "T2_OracleGT_B1",
            "arm_mode": ARM_T2_B1,
            "block_size": 1,
            "reused_checkpoint": True,
            "ckpt_path": oracle_ckpt_path,
            **loaded_meta,
        }

    n_train = int(train_split["n_rows"])
    if n_train <= 0:
        raise ValueError("train_split has 0 rows")
    n_steps = max(1, int(steps))
    eff_bs = max(1, min(int(batch_size), n_train))

    # Bit-exact same batch index schedule as #146 (`seed + 14600`)
    sched_gen = torch.Generator(device="cpu")
    sched_gen.manual_seed(int(seed) + 14600)
    step_batch_indices = torch.randint(
        0, n_train, (n_steps, eff_bs), generator=sched_gen, dtype=torch.long
    )

    z_chunk_cpu = z_chunk_gt_wht_train.detach().float().cpu()
    # Keep z_macro_wht, beat_idx, ctx_ids, a_ids 100% identical to #146 T2_Arm1_B1
    z_macro_cpu = train_split["z_macro_wht"].float()
    beat_idx_cpu = train_split["beat_idx"].long()
    tgt_ids_cpu = train_split["tgt_ids"].long()
    valid_len_cpu = train_split["valid_len"].long()
    ctx_ids_cpu = train_split["ctx_ids"].long()
    ctx_mask_cpu = train_split["ctx_mask"].bool()
    a_ids_cpu = train_split["a_ids"].long()
    a_mask_cpu = train_split["a_mask"].bool()

    encoder.eval()
    t_arm = time.perf_counter()
    params = ladder_broca.trainable_parameters_for_arm(ARM_T2_B1)
    n_trainable = sum(p.numel() for p in params)
    if any(p.requires_grad for _, p in ladder_broca.base_only_parameters()):
        raise RuntimeError("Graveyard #120 violation: frozen base parameter became trainable!")

    ladder_broca.base.eval()
    optimizer = _build_lora_optimizer(params, lr=float(lr), weight_decay=float(weight_decay))
    # Bit-exact same per-step RNG seed as #146 (`seed + 14699`)
    set_seed(int(seed) + 14699)

    warmup_steps = min(100, max(1, n_steps // 10))
    log_every = max(1, n_steps // 8)
    loss_hist: List[float] = []
    ce_t0_hist: List[float] = []
    stut_hist: List[float] = []
    grad_hist: List[float] = []

    for step_i in range(n_steps):
        if step_i < warmup_steps:
            lr_mult = float(step_i + 1) / float(max(1, warmup_steps))
        else:
            prog = float(step_i - warmup_steps) / float(max(1, n_steps - warmup_steps))
            lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        cur_lr = float(lr) * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx_b = step_batch_indices[step_i]
        v_len_b_cpu = valid_len_cpu[idx_b]
        max_t_b = max(1, int(v_len_b_cpu.max().item()))
        c_mask_b_cpu = ctx_mask_cpu[idx_b]
        max_c_b = max(1, int(c_mask_b_cpu.long().sum(dim=1).max().item()))
        a_mask_b_cpu = a_mask_cpu[idx_b]
        max_a_b = max(1, int(a_mask_b_cpu.long().sum(dim=1).max().item()))

        z_chunk_b = z_chunk_cpu[idx_b].to(device=device)
        z_macro_b = z_macro_cpu[idx_b].to(device=device)
        beat_idx_b = beat_idx_cpu[idx_b].to(device=device)
        tgt_ids_b = tgt_ids_cpu[idx_b, :max_t_b].to(device=device)
        valid_len_b = v_len_b_cpu.to(device=device)
        ctx_ids_b = ctx_ids_cpu[idx_b, :max_c_b].to(device=device)
        ctx_mask_b = c_mask_b_cpu[:, :max_c_b].to(device=device)
        a_ids_b = a_ids_cpu[idx_b, :max_a_b].to(device=device)
        a_mask_b = a_mask_b_cpu[:, :max_a_b].to(device=device)
        has_macro_b = torch.ones((eff_bs,), device=device, dtype=torch.float32)

        with torch.no_grad():
            ctx_tokens_b = _safe_encode_tokens(encoder, ctx_ids_b, ctx_mask_b)
            a_tokens_b = _safe_encode_tokens(encoder, a_ids_b, a_mask_b)

        optimizer.zero_grad(set_to_none=True)
        loss, m_step = ladder_broca.compute_loss_pure_mask_block(
            target_ids=tgt_ids_b,
            valid_len=valid_len_b,
            z_chunk_wht=z_chunk_b,
            z_macro_wht=z_macro_b,
            has_macro=has_macro_b,
            beat_idx=beat_idx_b,
            ctx_tokens=ctx_tokens_b,
            ctx_mask=ctx_mask_b,
            a_tokens=a_tokens_b,
            a_ids=a_ids_b,
            a_mask=a_mask_b,
            block_size=1,
            prefix_dropout_prob=float(prefix_dropout_prob),
            canvas_margin=int(canvas_margin),
            max_canvas_len=int(max_train_canvas_len),
            pad_token_id=int(pad_id),
            stutter_weight=float(stutter_weight),
        )
        if not bool(torch.isfinite(loss).all()):
            raise RuntimeError(f"Non-finite loss in T2_OracleGT_B1 at step {step_i}: {loss.item()}")
        loss.backward()
        g_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm=1.0).item())
        optimizer.step()

        loss_hist.append(float(m_step["loss_total"]))
        ce_t0_hist.append(float(m_step["ce_active_t0"]))
        stut_hist.append(float(m_step["loss_stutter"]))
        grad_hist.append(g_norm)

        if (step_i + 1) % log_every == 0 or (step_i + 1) == n_steps:
            tail_w = min(50, len(loss_hist))
            print(
                f"[Diag148:Train:T2_OracleGT_B1] step {step_i + 1}/{n_steps} "
                f"loss={_safe_mean(loss_hist[-tail_w:]):.3f} "
                f"ce_t0={_safe_mean(ce_t0_hist[-tail_w:]):.3f} "
                f"stut={_safe_mean(stut_hist[-tail_w:]):.4f} "
                f"gnorm={_safe_mean(grad_hist[-tail_w:]):.3f} "
                f"({time.perf_counter() - t_arm:.1f}s)",
                flush=True,
            )

    elapsed_arm = float(time.perf_counter() - t_arm)
    head_w = min(25, len(loss_hist))
    tail_w = min(50, len(loss_hist))
    summary: Dict[str, Any] = {
        "model_name": "T2_OracleGT_B1",
        "arm_mode": ARM_T2_B1,
        "block_size": 1,
        "reused_checkpoint": False,
        "ckpt_path": oracle_ckpt_path,
        "n_trainable_params": int(n_trainable),
        "steps": int(n_steps),
        "batch_size": int(eff_bs),
        "lr": float(lr),
        "prefix_dropout_prob": float(prefix_dropout_prob),
        "loss_init": _safe_mean(loss_hist[:head_w]),
        "loss_final": _safe_mean(loss_hist[-tail_w:]),
        "ce_active_t0_init": _safe_mean(ce_t0_hist[:head_w]),
        "ce_active_t0_final": _safe_mean(ce_t0_hist[-tail_w:]),
        "stutter_final": _safe_mean(stut_hist[-tail_w:]),
        "grad_norm_mean": _safe_mean(grad_hist),
        "elapsed_s": elapsed_arm,
    }
    if oracle_ckpt_path:
        ladder_broca.save_arm_checkpoint(ARM_T2_B1, oracle_ckpt_path, extra_meta=summary)
    ladder_broca.eval()
    ladder_broca.set_arm_mode(None)
    return summary


@torch.no_grad()
def evaluate_val_ce_at_t0_for_z(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    val_split: Dict[str, Any],
    z_chunk_wht_val: torch.Tensor,
    encoder: Any,
    device: torch.device,
    block_size: int = 1,
    canvas_margin: int = 4,
    max_canvas_len: int = 24,
    pad_id: int = 256,
    eval_batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute exact zero-leak `t=0` Val CE (`b=block_size` & full-mask) for an explicit `z_chunk_wht_val`."""
    ladder_broca.eval()
    n_val = int(val_split["n_rows"])
    bs = max(1, int(eval_batch_size))

    z_wht_all = z_chunk_wht_val.detach().float().cpu()
    z_mac_all = val_split["z_macro_wht"].float()
    beat_idx_all = val_split["beat_idx"].long()
    tgt_ids_all = val_split["tgt_ids"].long()
    valid_len_all = val_split["valid_len"].long()
    ctx_ids_all = val_split["ctx_ids"].long()
    ctx_mask_all = val_split["ctx_mask"].bool()
    a_ids_all = val_split["a_ids"].long()
    a_mask_all = val_split["a_mask"].bool()

    ce_active_weighted = 0.0
    ce_full_weighted = 0.0
    total_rows = 0

    set_seed(int(seed) + 14651)
    for st in range(0, n_val, bs):
        ed = min(st + bs, n_val)
        loc_n = ed - st

        max_t = max(1, int(valid_len_all[st:ed].max().item()))
        max_c = max(1, int(ctx_mask_all[st:ed].long().sum(dim=1).max().item()))
        max_a = max(1, int(a_mask_all[st:ed].long().sum(dim=1).max().item()))

        zc_b = z_wht_all[st:ed].to(device=device)
        zm_b = z_mac_all[st:ed].to(device=device)
        bi_b = beat_idx_all[st:ed].to(device=device)
        tgt_b = tgt_ids_all[st:ed, :max_t].to(device=device)
        vl_b = valid_len_all[st:ed].to(device=device)
        ci_b = ctx_ids_all[st:ed, :max_c].to(device=device)
        cm_b = ctx_mask_all[st:ed, :max_c].to(device=device)
        ai_b = a_ids_all[st:ed, :max_a].to(device=device)
        am_b = a_mask_all[st:ed, :max_a].to(device=device)
        hm_b = torch.ones((loc_n,), device=device, dtype=torch.float32)

        ct_b = _safe_encode_tokens(encoder, ci_b, cm_b)
        at_b = _safe_encode_tokens(encoder, ai_b, am_b)

        _, m_act = ladder_broca.compute_loss_pure_mask_block(
            target_ids=tgt_b,
            valid_len=vl_b,
            z_chunk_wht=zc_b,
            z_macro_wht=zm_b,
            has_macro=hm_b,
            beat_idx=bi_b,
            ctx_tokens=ct_b,
            ctx_mask=cm_b,
            a_tokens=at_b,
            a_ids=ai_b,
            a_mask=am_b,
            block_size=int(block_size),
            prefix_dropout_prob=0.0,
            canvas_margin=int(canvas_margin),
            max_canvas_len=int(max_canvas_len),
            pad_token_id=int(pad_id),
            stutter_weight=0.0,
            force_full_mask=False,
        )
        _, m_full = ladder_broca.compute_loss_pure_mask_block(
            target_ids=tgt_b,
            valid_len=vl_b,
            z_chunk_wht=zc_b,
            z_macro_wht=zm_b,
            has_macro=hm_b,
            beat_idx=bi_b,
            ctx_tokens=ct_b,
            ctx_mask=cm_b,
            a_tokens=at_b,
            a_ids=ai_b,
            a_mask=am_b,
            block_size=int(block_size),
            prefix_dropout_prob=0.0,
            canvas_margin=int(canvas_margin),
            max_canvas_len=int(max_canvas_len),
            pad_token_id=int(pad_id),
            stutter_weight=0.0,
            force_full_mask=True,
        )
        ce_active_weighted += float(m_act["ce_active_t0"]) * float(loc_n)
        ce_full_weighted += float(m_full["ce_active_t0"]) * float(loc_n)
        total_rows += loc_n

    denom = float(max(1, total_rows))
    val_ce = ce_active_weighted / denom
    val_full = ce_full_weighted / denom
    return {
        "n_val_ce_beats": int(total_rows),
        "val_ce_t0": float(val_ce),
        "ppl_t0": float(math.exp(min(val_ce, 50.0))),
        "val_ce_fullmask_t0": float(val_full),
        "ppl_fullmask_t0": float(math.exp(min(val_full, 50.0))),
    }


@torch.no_grad()
def evaluate_single_beat_decode_for_z(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    length_predictor: Optional[Any],
    val_split: Dict[str, Any],
    z_input_wht_val: torch.Tensor,
    z_input_raw_val: torch.Tensor,
    z_gt_raw_val: torch.Tensor,
    eval_indices: Sequence[int],
    ext_ge2_table: AbstractSet[str],
    ext_ge5_table: AbstractSet[str],
    train_bigram_table: AbstractSet[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    k_candidates: int = 4,
    sample_temp: float = 0.55,
    top_k: int = 12,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    canvas_margin: int = 4,
    max_canvas_len: int = 16,
    eval_batch_size: int = 32,
    n_verbatim_examples: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Decode `eval_indices` beats under explicit `z_input` & `(K, T, top_k)` with full unbiased metrics."""
    t0 = time.perf_counter()
    ladder_broca.eval()
    ladder_broca.reset_forward_pass_stats()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

    z_wht_all = z_input_wht_val.detach().float().cpu()
    z_raw_all = z_input_raw_val.detach().float().cpu()
    z_gt_all = z_gt_raw_val.detach().float().cpu()
    z_mac_all = val_split["z_macro_wht"].float()
    beat_idx_all = val_split["beat_idx"].long()
    tgt_ids_all = val_split["tgt_ids"].long()
    valid_len_all = val_split["valid_len"].long()
    ctx_ids_all = val_split["ctx_ids"].long()
    ctx_mask_all = val_split["ctx_mask"].bool()
    a_ids_all = val_split["a_ids"].long()
    a_mask_all = val_split["a_mask"].bool()

    idx_t = torch.tensor(list(eval_indices), dtype=torch.long)
    n_eval = int(idx_t.numel())
    bs_e = max(1, int(eval_batch_size))

    rt_input_vals: List[float] = []
    cos_gt_vals: List[float] = []
    bg_f1_vals: List[float] = []
    utf8_flags: List[float] = []
    decoded_texts: List[str] = []
    ref_texts: List[str] = []

    with temporary_ladder_sampling_config(
        ladder_broca, sample_temp=float(sample_temp), top_k=int(top_k)
    ):
        for st in range(0, n_eval, bs_e):
            ed = min(st + bs_e, n_eval)
            sel = idx_t[st:ed]
            loc_n = int(sel.numel())

            max_c = max(1, int(ctx_mask_all[sel].long().sum(dim=1).max().item()))
            max_a = max(1, int(a_mask_all[sel].long().sum(dim=1).max().item()))
            max_t = max(1, int(valid_len_all[sel].max().item()))

            zc_raw_b = z_raw_all[sel].to(device=device)
            zc_wht_b = z_wht_all[sel].to(device=device)
            zgt_raw_b = z_gt_all[sel].to(device=device)
            zm_wht_b = z_mac_all[sel].to(device=device)
            b_idx_b = beat_idx_all[sel].to(device=device)
            c_ids_b = ctx_ids_all[sel, :max_c].to(device=device)
            c_msk_b = ctx_mask_all[sel, :max_c].to(device=device)
            a_ids_b = a_ids_all[sel, :max_a].to(device=device)
            a_msk_b = a_mask_all[sel, :max_a].to(device=device)
            has_mac_b = torch.ones((loc_n,), device=device, dtype=torch.float32)

            c_tok_b = _safe_encode_tokens(encoder, c_ids_b, c_msk_b)
            a_tok_b = _safe_encode_tokens(encoder, a_ids_b, a_msk_b)

            dec_out = sample_simplex_best_of_k_p1(
                model=ladder_broca,
                length_predictor=length_predictor,
                encoder=encoder,
                tokenizer=tokenizer,
                z_chunk_raw=zc_raw_b,
                z_chunk_wht=zc_wht_b,
                z_macro_wht=zm_wht_b,
                has_macro=has_mac_b,
                beat_idx=b_idx_b,
                ctx_tokens=c_tok_b,
                ctx_mask=c_msk_b,
                a_tokens=a_tok_b,
                a_ids=a_ids_b,
                a_mask=a_msk_b,
                k_candidates=max(1, int(k_candidates)),
                num_rounds=max(1, int(num_rounds)),
                ode_steps_per_round=max(1, int(ode_steps_per_round)),
                use_utf8_viterbi=True,
                canvas_margin=int(canvas_margin),
                max_canvas_len=int(max_canvas_len),
                pad_token_id=pad_id,
                seed=int(seed) + 3100 + st,
            )
            gen_ids = dec_out["gen_ids"]
            gen_lens = dec_out["gen_lens"]
            gen_texts = dec_out["gen_texts"]
            gen_mask = (
                torch.arange(gen_ids.size(1), device=device).unsqueeze(0) < gen_lens.unsqueeze(1)
            ).float()
            z_gen_raw = encoder.encode_dual(
                gen_ids, attention_mask=gen_mask, return_hidden=False
            )["z_god"].float()

            cos_in = F.cosine_similarity(z_gen_raw, zc_raw_b, dim=-1, eps=1e-6).detach().cpu().tolist()
            cos_gt = F.cosine_similarity(z_gen_raw, zgt_raw_b, dim=-1, eps=1e-6).detach().cpu().tolist()
            rt_input_vals.extend(float(x) for x in cos_in)
            cos_gt_vals.extend(float(x) for x in cos_gt)

            gen_ids_cpu = gen_ids.detach().cpu().tolist()
            gen_lens_cpu = gen_lens.detach().cpu().tolist()
            tgt_b_cpu = tgt_ids_all[sel, :max_t].tolist()
            vlen_b_cpu = valid_len_all[sel].tolist()

            for r_i in range(loc_n):
                g_txt = str(gen_texts[r_i])
                r_txt = _decode_tok_ids(tokenizer, tgt_b_cpu[r_i][: int(vlen_b_cpu[r_i])])
                decoded_texts.append(g_txt)
                ref_texts.append(r_txt)
                bg_f1_vals.append(_char_bigram_f1(g_txt, r_txt))
                g_seq = gen_ids_cpu[r_i][: int(gen_lens_cpu[r_i])]
                is_utf8 = ("\ufffd" not in g_txt) and _is_token_seq_strict_utf8(g_seq, pad_id=pad_id)
                utf8_flags.append(1.0 if is_utf8 else 0.0)

    bg_hits = compute_multi_table_bigram_hits(
        decoded_texts, ext_ge2_table, ext_ge5_table, train_bigram_table
    )
    phrase_m = compute_phrase_repetition_metrics(decoded_texts)
    fwd_per_beat = ladder_broca.mean_forward_passes_per_beat()

    verbatim_cap = min(max(0, int(n_verbatim_examples)), len(decoded_texts))
    verbatim_examples = [
        {
            "val_idx": int(eval_indices[i]),
            "gt_text": ref_texts[i],
            "gen_text": decoded_texts[i],
            "rt_to_input_z": float(rt_input_vals[i]),
            "cos_to_gt": float(cos_gt_vals[i]),
        }
        for i in range(verbatim_cap)
    ]

    return {
        "n_eval_beats": int(n_eval),
        "k_candidates": int(k_candidates),
        "sample_temp": float(sample_temp),
        "top_k": int(top_k),
        "beat_rt_to_input_z": _safe_mean(rt_input_vals),
        "beat_cos_to_gt": _safe_mean(cos_gt_vals),
        "bigram_f1_vs_gt": _safe_mean(bg_f1_vals),
        **bg_hits,
        **phrase_m,
        "utf8_valid_rate": _safe_mean(utf8_flags),
        "fwd_passes_per_beat": float(fwd_per_beat),
        "elapsed_s": float(time.perf_counter() - t0),
        "verbatim_examples": verbatim_examples,
    }


def compute_noise_vs_capacity_attribution(
    matrix_3x2: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Compute exact CE attribution decomposing Right-Brain noise vs Left-Brain capacity."""
    ce_arm1_on_arm1 = float(matrix_3x2["T2_Arm1_B1"]["Eval_Arm1"]["val_ce_t0"])
    ce_arm1_on_gt = float(matrix_3x2["T2_Arm1_B1"]["Eval_GT"]["val_ce_t0"])
    ce_oraclegt_on_gt = float(matrix_3x2["T2_OracleGT_B1"]["Eval_GT"]["val_ce_t0"])
    ce_oraclegt_on_arm1 = float(matrix_3x2["T2_OracleGT_B1"]["Eval_Arm1"]["val_ce_t0"])
    ce_s0_on_gt = float(matrix_3x2["S0_Frozen098"]["Eval_GT"]["val_ce_t0"])
    ce_s0_on_arm1 = float(matrix_3x2["S0_Frozen098"]["Eval_Arm1"]["val_ce_t0"])

    right_brain_noise_drop = ce_arm1_on_arm1 - ce_oraclegt_on_gt
    excess_above_2 = max(1e-6, ce_arm1_on_arm1 - 2.0)
    right_brain_noise_pct_excess = right_brain_noise_drop / excess_above_2
    dist_mismatch_penalty = ce_arm1_on_gt - ce_oraclegt_on_gt
    oracle_robustness_gap_on_arm1 = ce_oraclegt_on_arm1 - ce_arm1_on_arm1

    # Explicit deterministic verdict rule
    if ce_oraclegt_on_gt <= 2.60 and right_brain_noise_drop >= 1.00:
        verdict = "BOTTLENECK_PRIMARILY_RIGHT_BRAIN"
        rationale = (
            f"Oracle GT collapses Val_CE_t0 from {ce_arm1_on_arm1:.3f} to {ce_oraclegt_on_gt:.3f} "
            f"(drop={right_brain_noise_drop:.3f} nats, {right_brain_noise_pct_excess:.1%} of excess > 2.0): "
            f"2.2M LoRA / 17k beats already unlocks sharp decoding when given clean z_god."
        )
    elif right_brain_noise_drop < 0.50 and ce_oraclegt_on_gt >= 3.20:
        verdict = "BOTTLENECK_PRIMARILY_LEFT_BRAIN"
        rationale = (
            f"Even under exact Oracle GT z_god, Val_CE_t0 stalls at {ce_oraclegt_on_gt:.3f} "
            f"(drop={right_brain_noise_drop:.3f} nats vs Arm 1 {ce_arm1_on_arm1:.3f}): "
            f"the 2.2M LoRA / 17k-beat Left-Brain capacity ceiling dominates."
        )
    else:
        verdict = "BOTTLENECK_JOINT_BOTH"
        rationale = (
            f"Oracle GT lowers Val_CE_t0 from {ce_arm1_on_arm1:.3f} to {ce_oraclegt_on_gt:.3f} "
            f"(drop={right_brain_noise_drop:.3f} nats, {right_brain_noise_pct_excess:.1%} of excess > 2.0), "
            f"leaving substantial residual CE above 2.0: BOTH Right-Brain noise AND Left-Brain capacity matter."
        )

    return {
        "ce_s0_on_arm1": ce_s0_on_arm1,
        "ce_s0_on_gt": ce_s0_on_gt,
        "ce_arm1_on_arm1": ce_arm1_on_arm1,
        "ce_arm1_on_gt": ce_arm1_on_gt,
        "ce_oraclegt_on_gt": ce_oraclegt_on_gt,
        "ce_oraclegt_on_arm1": ce_oraclegt_on_arm1,
        "ppl_arm1_on_arm1": float(math.exp(min(ce_arm1_on_arm1, 50.0))),
        "ppl_oraclegt_on_gt": float(math.exp(min(ce_oraclegt_on_gt, 50.0))),
        "right_brain_noise_drop_nats": float(right_brain_noise_drop),
        "right_brain_noise_pct_of_excess_above_2": float(right_brain_noise_pct_excess),
        "distribution_mismatch_penalty_nats": float(dist_mismatch_penalty),
        "oracle_robustness_gap_on_arm1_nats": float(oracle_robustness_gap_on_arm1),
        "verdict": verdict,
        "rationale": rationale,
        "verdict_thresholds": {
            "primarily_right_brain": "ce_oraclegt_on_gt <= 2.60 AND right_brain_noise_drop >= 1.00",
            "primarily_left_brain": "right_brain_noise_drop < 0.50 AND ce_oraclegt_on_gt >= 3.20",
            "otherwise": "BOTTLENECK_JOINT_BOTH",
        },
    }


def run_module1_3x2_matrix(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    length_predictor: Optional[Any],
    ckpt_map: Dict[str, str],
    val_split: Dict[str, Any],
    val_gt_cache: Dict[str, Any],
    eval_indices: Sequence[int],
    ext_ge2_table: AbstractSet[str],
    ext_ge5_table: AbstractSet[str],
    train_bigram_table: AbstractSet[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    k_candidates: int = 4,
    sample_temp: float = 0.55,
    top_k: int = 12,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    canvas_margin: int = 4,
    max_canvas_len: int = 16,
    max_val_ce_canvas_len: int = 24,
    eval_batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate the complete `3 x 2` cross-matrix (`S0`, `T2_Arm1_B1`, `T2_OracleGT_B1`) x (`Eval_GT`, `Eval_Arm1`)."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    cond_z: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "Eval_GT": (val_gt_cache["z_chunk_gt_wht"], val_gt_cache["z_chunk_gt_raw"]),
        "Eval_Arm1": (val_split["z_chunk_arm1_wht"], val_split["z_chunk_arm1_raw"]),
    }

    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {}
    try:
        for model_name in MODEL_NAMES_3X2:
            activate_model_variant(ladder_broca, model_name, ckpt_map)
            matrix[model_name] = {}
            for cond_name in EVAL_CONDS_3X2:
                z_wht_in, z_raw_in = cond_z[cond_name]
                t_cell = time.perf_counter()
                ce_m = evaluate_val_ce_at_t0_for_z(
                    ladder_broca=ladder_broca,
                    val_split=val_split,
                    z_chunk_wht_val=z_wht_in,
                    encoder=encoder,
                    device=device,
                    block_size=1,
                    canvas_margin=int(canvas_margin),
                    max_canvas_len=int(max_val_ce_canvas_len),
                    pad_id=pad_id,
                    eval_batch_size=max(1, int(eval_batch_size) * 2),
                    seed=int(seed),
                )
                dec_m = evaluate_single_beat_decode_for_z(
                    ladder_broca=ladder_broca,
                    length_predictor=length_predictor,
                    val_split=val_split,
                    z_input_wht_val=z_wht_in,
                    z_input_raw_val=z_raw_in,
                    z_gt_raw_val=val_gt_cache["z_chunk_gt_raw"],
                    eval_indices=eval_indices,
                    ext_ge2_table=ext_ge2_table,
                    ext_ge5_table=ext_ge5_table,
                    train_bigram_table=train_bigram_table,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    device=device,
                    k_candidates=int(k_candidates),
                    sample_temp=float(sample_temp),
                    top_k=int(top_k),
                    num_rounds=int(num_rounds),
                    ode_steps_per_round=int(ode_steps_per_round),
                    canvas_margin=int(canvas_margin),
                    max_canvas_len=int(max_canvas_len),
                    eval_batch_size=int(eval_batch_size),
                    n_verbatim_examples=12,
                    seed=int(seed),
                )
                cell = {
                    "model": model_name,
                    "eval_cond": cond_name,
                    **ce_m,
                    **dec_m,
                    "cell_elapsed_s": float(time.perf_counter() - t_cell),
                }
                matrix[model_name][cond_name] = cell
                print(
                    f"[Diag148:M1:{model_name}@{cond_name}] CE_t0={cell['val_ce_t0']:.3f} "
                    f"(PPL={cell['ppl_t0']:.1f}, Full={cell['val_ce_fullmask_t0']:.3f}) "
                    f"RT_in={cell['beat_rt_to_input_z']:.3f} CosGT={cell['beat_cos_to_gt']:.3f} "
                    f"BgF1={cell['bigram_f1_vs_gt']:.3f} Ext5={_fmt_pct(cell['ext_bghit_ge5'])} "
                    f"TrBg={_fmt_pct(cell['train_bghit'])} Rep3={_fmt_pct(cell['rep_3gram_rate'])} "
                    f"({cell['cell_elapsed_s']:.1f}s)",
                    flush=True,
                )
    finally:
        ladder_broca.set_arm_mode(None)

    attribution = compute_noise_vs_capacity_attribution(matrix)
    print(
        f"[Diag148:M1:Verdict] {attribution['verdict']} | "
        f"NoiseDrop={attribution['right_brain_noise_drop_nats']:.3f} nats "
        f"({attribution['right_brain_noise_pct_of_excess_above_2']:.1%} of excess>2) | "
        f"DistMismatch={attribution['distribution_mismatch_penalty_nats']:+.3f} nats",
        flush=True,
    )
    return {
        "matrix_3x2": matrix,
        "attribution": attribution,
    }


# ---------------------------------------------------------------------------
# Module 2: Unbiased #146 Re-Audit + Fair Temperature & Best-of-K Sweep
# ---------------------------------------------------------------------------


def run_module2_reaudit_146_report(
    ref_146_report_json: str,
    ext_ge2_table: AbstractSet[str],
    ext_ge5_table: AbstractSet[str],
    train_bigram_table: AbstractSet[str],
) -> Dict[str, Any]:
    """Retrospectively re-audit `#146` saved showcase + val closed-loop verbatim outputs."""
    if not ref_146_report_json or not os.path.isfile(ref_146_report_json):
        return {"available": False, "source_path": str(ref_146_report_json), "rows": []}

    with open(ref_146_report_json, "r", encoding="utf-8") as f:
        rep146 = json.load(f)

    arms = rep146.get("arms", [])
    if not arms:
        return {"available": False, "source_path": str(ref_146_report_json), "rows": []}

    def _score_bucket(label: str, sc_texts: Sequence[str], vs_texts: Sequence[str]) -> Dict[str, Any]:
        combined = list(sc_texts) + list(vs_texts)
        return {
            "arm": label,
            "n_showcase": len(sc_texts),
            "n_val_samples": len(vs_texts),
            "combined": {
                **compute_multi_table_bigram_hits(combined, ext_ge2_table, ext_ge5_table, train_bigram_table),
                **compute_phrase_repetition_metrics(combined),
            },
            "showcase": {
                **compute_multi_table_bigram_hits(sc_texts, ext_ge2_table, ext_ge5_table, train_bigram_table),
                **compute_phrase_repetition_metrics(sc_texts),
            },
            "val_samples": {
                **compute_multi_table_bigram_hits(vs_texts, ext_ge2_table, ext_ge5_table, train_bigram_table),
                **compute_phrase_repetition_metrics(vs_texts),
            },
        }

    gt_sc = [str(r.get("reference_text", "")) for r in arms[0].get("zh_showcase", [])]
    gt_vs = [str(r.get("reference_text", "")) for r in arms[0].get("zh_val_samples", [])]
    rows: List[Dict[str, Any]] = [_score_bucket("GT_Natural_ZH", gt_sc, gt_vs)]

    for arm_entry in arms:
        a_name = str(arm_entry.get("arm", "unknown"))
        a_sc = [str(r.get("answer_text", "")) for r in arm_entry.get("zh_showcase", [])]
        a_vs = [str(r.get("answer_text", "")) for r in arm_entry.get("zh_val_samples", [])]
        rows.append(_score_bucket(a_name, a_sc, a_vs))

    return {
        "available": True,
        "source_path": str(ref_146_report_json),
        "rows": rows,
    }


def build_temperature_sweep_specs(vocab_size: int) -> List[Dict[str, Any]]:
    """Return the exact 4 T2 decoding-temperature & Best-of-K specs (NEVER top_k=0 for full softmax!)."""
    v_full = max(1, int(vocab_size))
    return [
        {"label": "K1_T0.00_greedy", "k_candidates": 1, "sample_temp": 0.0, "top_k": 1},
        {"label": "K4_T0.55_top12", "k_candidates": 4, "sample_temp": 0.55, "top_k": 12},
        {"label": "K4_T0.85_top40", "k_candidates": 4, "sample_temp": 0.85, "top_k": 40},
        {"label": f"K4_T1.00_fullV{v_full}", "k_candidates": 4, "sample_temp": 1.00, "top_k": v_full},
    ]


def run_module2_temperature_sweep(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    length_predictor: Optional[Any],
    ckpt_map: Dict[str, str],
    val_split: Dict[str, Any],
    val_gt_cache: Dict[str, Any],
    eval_indices: Sequence[int],
    ext_ge2_table: AbstractSet[str],
    ext_ge5_table: AbstractSet[str],
    train_bigram_table: AbstractSet[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    module1_matrix: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    canvas_margin: int = 4,
    max_canvas_len: int = 16,
    eval_batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run fair decoding-temperature & Best-of-K sweep on `Eval_Arm1` and `Eval_GT`, reusing M1 matches."""
    cond_z: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "Eval_Arm1": (val_split["z_chunk_arm1_wht"], val_split["z_chunk_arm1_raw"]),
        "Eval_GT": (val_gt_cache["z_chunk_gt_wht"], val_gt_cache["z_chunk_gt_raw"]),
    }
    t2_specs = build_temperature_sweep_specs(int(ladder_broca.vocab_size))
    s0_specs = [
        {"label": "S0_ODE_K1", "k_candidates": 1, "sample_temp": 0.0, "top_k": 1},
        {"label": "S0_ODE_K4", "k_candidates": 4, "sample_temp": 0.0, "top_k": 1},
    ]

    rows: List[Dict[str, Any]] = []
    try:
        for model_name in MODEL_NAMES_3X2:
            activate_model_variant(ladder_broca, model_name, ckpt_map)
            specs = s0_specs if model_name == "S0_Frozen098" else t2_specs
            for cond_name in ("Eval_Arm1", "Eval_GT"):
                z_wht_in, z_raw_in = cond_z[cond_name]
                for sp in specs:
                    reused = False
                    res_m: Optional[Dict[str, Any]] = None
                    if module1_matrix is not None and model_name in module1_matrix:
                        m1_cell = module1_matrix[model_name].get(cond_name)
                        if m1_cell is not None:
                            is_s0_k4_match = (
                                model_name == "S0_Frozen098"
                                and int(sp["k_candidates"]) == int(m1_cell["k_candidates"])
                            )
                            is_t2_exact_match = (
                                model_name != "S0_Frozen098"
                                and int(sp["k_candidates"]) == int(m1_cell["k_candidates"])
                                and abs(float(sp["sample_temp"]) - float(m1_cell["sample_temp"])) < 1e-6
                                and int(sp["top_k"]) == int(m1_cell["top_k"])
                            )
                            if is_s0_k4_match or is_t2_exact_match:
                                res_m = {
                                    k: v
                                    for k, v in m1_cell.items()
                                    if k != "verbatim_examples"
                                }
                                reused = True

                    if res_m is None:
                        dec_out = evaluate_single_beat_decode_for_z(
                            ladder_broca=ladder_broca,
                            length_predictor=length_predictor,
                            val_split=val_split,
                            z_input_wht_val=z_wht_in,
                            z_input_raw_val=z_raw_in,
                            z_gt_raw_val=val_gt_cache["z_chunk_gt_raw"],
                            eval_indices=eval_indices,
                            ext_ge2_table=ext_ge2_table,
                            ext_ge5_table=ext_ge5_table,
                            train_bigram_table=train_bigram_table,
                            encoder=encoder,
                            tokenizer=tokenizer,
                            device=device,
                            k_candidates=int(sp["k_candidates"]),
                            sample_temp=float(sp["sample_temp"]),
                            top_k=int(sp["top_k"]),
                            num_rounds=int(num_rounds),
                            ode_steps_per_round=int(ode_steps_per_round),
                            canvas_margin=int(canvas_margin),
                            max_canvas_len=int(max_canvas_len),
                            eval_batch_size=int(eval_batch_size),
                            n_verbatim_examples=0,
                            seed=int(seed),
                        )
                        res_m = {k: v for k, v in dec_out.items() if k != "verbatim_examples"}

                    row = {
                        "model": model_name,
                        "eval_cond": cond_name,
                        "setting": str(sp["label"]),
                        "reused_from_m1": bool(reused),
                        **res_m,
                    }
                    rows.append(row)
                    print(
                        f"[Diag148:M2:Sweep] {model_name}@{cond_name} [{sp['label']}] "
                        f"Ext5={_fmt_pct(row['ext_bghit_ge5'])} TrBg={_fmt_pct(row['train_bghit'])} "
                        f"RT_in={row['beat_rt_to_input_z']:.3f} CosGT={row['beat_cos_to_gt']:.3f} "
                        f"Rep3={_fmt_pct(row['rep_3gram_rate'])} UniqCh={_fmt_pct(row['unique_char_ratio'])} "
                        f"{'(reused)' if reused else ''}",
                        flush=True,
                    )
    finally:
        ladder_broca.set_arm_mode(None)

    return {"rows": rows}


# ---------------------------------------------------------------------------
# Module 3A: Per-Position `z`-Dependency (`Delta_CE(pos)` & Token Swap Win Rate)
# ---------------------------------------------------------------------------


def _aggregate_positional_buckets(
    per_pos_delta_ce: Dict[int, List[float]],
    per_pos_ce_true: Dict[int, List[float]],
    per_pos_ce_swap: Dict[int, List[float]],
    per_pos_win: Dict[int, List[float]],
    buckets: Sequence[Tuple[str, int, int]],
) -> Dict[str, Any]:
    """Aggregate per-character-position `Delta_CE(pos)` into buckets + slope & late/early ratio."""
    bucket_rows: List[Dict[str, Any]] = []
    for b_label, p_lo, p_hi in buckets:
        d_vals: List[float] = []
        t_vals: List[float] = []
        s_vals: List[float] = []
        w_vals: List[float] = []
        for p in range(int(p_lo), int(p_hi) + 1):
            d_vals.extend(per_pos_delta_ce.get(p, []))
            t_vals.extend(per_pos_ce_true.get(p, []))
            s_vals.extend(per_pos_ce_swap.get(p, []))
            w_vals.extend(per_pos_win.get(p, []))
        bucket_rows.append(
            {
                "bucket": b_label,
                "pos_start": int(p_lo),
                "pos_end": int(p_hi),
                "n_tokens": len(d_vals),
                "ce_true_mean": _safe_mean(t_vals),
                "ce_swap_mean": _safe_mean(s_vals),
                "delta_ce_mean": _safe_mean(d_vals),
                "tok_swap_win_rate": _safe_mean(w_vals),
            }
        )

    # Per-position summary & OLS decay slope across all populated positions
    pos_points: List[Tuple[float, float]] = []
    per_pos_summary: Dict[str, Dict[str, float]] = {}
    for p in sorted(per_pos_delta_ce.keys()):
        dv = per_pos_delta_ce[p]
        if not dv:
            continue
        m_d = _safe_mean(dv)
        pos_points.append((float(p), m_d))
        per_pos_summary[str(p)] = {
            "n_tokens": float(len(dv)),
            "ce_true_mean": _safe_mean(per_pos_ce_true[p]),
            "delta_ce_mean": m_d,
            "tok_swap_win_rate": _safe_mean(per_pos_win[p]),
        }

    slope = 0.0
    if len(pos_points) >= 2:
        xs = [pt[0] for pt in pos_points]
        ys = [pt[1] for pt in pos_points]
        mx = _safe_mean(xs)
        my = _safe_mean(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) * (x - mx) for x in xs)
        slope = float(num / den) if den > 1e-12 else 0.0

    non_empty = [r for r in bucket_rows if int(r["n_tokens"]) > 0]
    early_delta = float(non_empty[0]["delta_ce_mean"]) if non_empty else 0.0
    late_delta = float(non_empty[-1]["delta_ce_mean"]) if non_empty else 0.0
    late_vs_early_ratio = (
        float(late_delta / early_delta) if abs(early_delta) > 1e-6 else 0.0
    )

    all_d = [v for vals in per_pos_delta_ce.values() for v in vals]
    all_t = [v for vals in per_pos_ce_true.values() for v in vals]
    all_w = [v for vals in per_pos_win.values() for v in vals]
    return {
        "n_total_char_steps": len(all_d),
        "overall_ce_true": _safe_mean(all_t),
        "overall_delta_ce": _safe_mean(all_d),
        "overall_tok_swap_win_rate": _safe_mean(all_w),
        "delta_ce_early": early_delta,
        "delta_ce_late": late_delta,
        "delta_ce_late_vs_early_ratio": late_vs_early_ratio,
        "delta_ce_slope_per_pos": slope,
        "buckets": bucket_rows,
        "per_position": per_pos_summary,
    }


@torch.no_grad()
def evaluate_positional_z_dependency(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    tgt_ids_cpu: torch.Tensor,
    valid_len_cpu: torch.Tensor,
    z_chunk_true_wht_cpu: torch.Tensor,
    z_chunk_true_raw_cpu: torch.Tensor,
    device: torch.device,
    buckets: Sequence[Tuple[str, int, int]],
    z_macro_true_wht_cpu: Optional[torch.Tensor] = None,
    beat_idx_cpu: Optional[torch.Tensor] = None,
    ctx_ids_cpu: Optional[torch.Tensor] = None,
    ctx_mask_cpu: Optional[torch.Tensor] = None,
    a_ids_cpu: Optional[torch.Tensor] = None,
    a_mask_cpu: Optional[torch.Tensor] = None,
    encoder: Optional[Any] = None,
    canvas_margin: int = 4,
    max_canvas_len: int = 48,
    pad_id: int = 256,
    batch_size: int = 32,
    max_swap_cos: float = 0.55,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact zero-leak per-position `Delta_CE(pos) = CE(z_swap) - CE(z_true)` under `b=1` clean prefix."""
    t0 = time.perf_counter()
    ladder_broca.eval()
    n_rows = int(tgt_ids_cpu.size(0))
    if n_rows <= 0:
        return _aggregate_positional_buckets({}, {}, {}, {}, buckets)

    swap_idx_list, mean_swap_cos = build_deranged_swap_indices(
        z_chunk_true_raw_cpu, max_cos=float(max_swap_cos), seed=int(seed)
    )
    swap_idx_t = torch.tensor(swap_idx_list, dtype=torch.long)

    per_pos_delta: Dict[int, List[float]] = {}
    per_pos_true: Dict[int, List[float]] = {}
    per_pos_swap: Dict[int, List[float]] = {}
    per_pos_win: Dict[int, List[float]] = {}

    pad_idx = int(pad_id) if 0 <= int(pad_id) < ladder_broca.vocab_size else (ladder_broca.vocab_size - 1)
    bs = max(1, int(batch_size))

    for st in range(0, n_rows, bs):
        ed = min(st + bs, n_rows)
        loc_n = ed - st
        sw_rows = swap_idx_t[st:ed]

        vl_b_cpu = valid_len_cpu[st:ed].long().clamp(min=1, max=int(max_canvas_len))
        l_item_canvas_cpu = torch.maximum(
            (vl_b_cpu + int(canvas_margin)).clamp(min=4, max=int(max_canvas_len)),
            vl_b_cpu,
        )
        l_cap = int(l_item_canvas_cpu.max().item())

        tgt_raw = tgt_ids_cpu[st:ed].long()
        if tgt_raw.size(1) < l_cap:
            tgt_raw = F.pad(tgt_raw, (0, l_cap - tgt_raw.size(1)), value=pad_idx)
        else:
            tgt_raw = tgt_raw[:, :l_cap]

        tgt_list = tgt_raw.tolist()
        vl_list = vl_b_cpu.tolist()
        units_per_row: List[List[Tuple[int, int]]] = [
            group_utf8_char_units(tgt_list[r], int(vl_list[r])) for r in range(loc_n)
        ]
        max_chars = max((len(u) for u in units_per_row), default=0)
        if max_chars <= 0:
            continue

        zc_true_b = z_chunk_true_wht_cpu[st:ed].float().to(device=device)
        zc_swap_b = z_chunk_true_wht_cpu[sw_rows].float().to(device=device)
        if z_macro_true_wht_cpu is not None:
            zm_true_b: Optional[torch.Tensor] = z_macro_true_wht_cpu[st:ed].float().to(device=device)
            zm_swap_b: Optional[torch.Tensor] = z_macro_true_wht_cpu[sw_rows].float().to(device=device)
            hm_b = torch.ones((loc_n,), device=device, dtype=torch.float32)
        else:
            zm_true_b = None
            zm_swap_b = None
            hm_b = torch.zeros((loc_n,), device=device, dtype=torch.float32)

        bi_b = (
            beat_idx_cpu[st:ed].long().to(device=device)
            if beat_idx_cpu is not None
            else torch.zeros((loc_n,), device=device, dtype=torch.long)
        )
        vl_dev = vl_b_cpu.to(device=device)
        canvas_mask_b = (
            torch.arange(l_cap, device=device).unsqueeze(0)
            < l_item_canvas_cpu.to(device=device).unsqueeze(1)
        ).float()

        ct_b: Optional[torch.Tensor] = None
        cm_b: Optional[torch.Tensor] = None
        if ctx_ids_cpu is not None and ctx_mask_cpu is not None and encoder is not None:
            max_c = max(1, int(ctx_mask_cpu[st:ed].long().sum(dim=1).max().item()))
            ci_b = ctx_ids_cpu[st:ed, :max_c].long().to(device=device)
            cm_b = ctx_mask_cpu[st:ed, :max_c].bool().to(device=device)
            ct_b = _safe_encode_tokens(encoder, ci_b, cm_b)

        at_b: Optional[torch.Tensor] = None
        ai_b: Optional[torch.Tensor] = None
        am_b: Optional[torch.Tensor] = None
        if a_ids_cpu is not None and a_mask_cpu is not None and encoder is not None:
            max_a = max(1, int(a_mask_cpu[st:ed].long().sum(dim=1).max().item()))
            ai_b = a_ids_cpu[st:ed, :max_a].long().to(device=device)
            am_b = a_mask_cpu[st:ed, :max_a].bool().to(device=device)
            at_b = _safe_encode_tokens(encoder, ai_b, am_b)

        tgt_dev = tgt_raw.clamp(0, ladder_broca.vocab_size - 1).to(device=device)

        for c_idx in range(max_chars):
            act_rows = [r for r in range(loc_n) if c_idx < len(units_per_row[r])]
            if not act_rows:
                break
            n_act = len(act_rows)
            act_idx = torch.tensor(act_rows, device=device, dtype=torch.long)

            lb_act = torch.zeros((n_act, l_cap), device=device, dtype=torch.bool)
            li_act = torch.full((n_act, l_cap), pad_idx, device=device, dtype=torch.long)
            for loc_i, r in enumerate(act_rows):
                u_s, _u_e = units_per_row[r][c_idx]
                if u_s > 0:
                    lb_act[loc_i, :u_s] = True
                    li_act[loc_i, :u_s] = tgt_dev[r, :u_s]

            # Pure t=0 masked canvas: STRICTLY ZERO tgt_ids on all unlocked slots [u_s..]
            z_t_act, t_slot_act = ladder_broca._build_pure_t0_masked_canvas(lb_act, li_act)

            cm_act = canvas_mask_b.index_select(0, act_idx)
            vl_act = vl_dev.index_select(0, act_idx)
            hm_act = hm_b.index_select(0, act_idx)
            bi_act = bi_b.index_select(0, act_idx)
            ct_act = ct_b.index_select(0, act_idx) if ct_b is not None else None
            cmk_act = cm_b.index_select(0, act_idx) if cm_b is not None else None
            at_act = at_b.index_select(0, act_idx) if at_b is not None else None
            ai_act = ai_b.index_select(0, act_idx) if ai_b is not None else None
            am_act = am_b.index_select(0, act_idx) if am_b is not None else None

            # Pass A: True z_chunk / z_macro
            _, _, aux_a = ladder_broca.base(
                z_t_act,
                t_slot_act,
                cm_act,
                zc_true_b.index_select(0, act_idx),
                z_macro_wht=zm_true_b.index_select(0, act_idx) if zm_true_b is not None else None,
                has_macro=hm_act,
                beat_idx=bi_act,
                ctx_tokens=ct_act,
                ctx_mask=cmk_act,
                a_tokens=at_act,
                a_ids=ai_act,
                a_mask=am_act,
                locked_mask=lb_act.float(),
                locked_ids=li_act,
                l_ref=vl_act,
            )
            # Pass B: Swapped z_chunk / z_macro
            _, _, aux_b = ladder_broca.base(
                z_t_act,
                t_slot_act,
                cm_act,
                zc_swap_b.index_select(0, act_idx),
                z_macro_wht=zm_swap_b.index_select(0, act_idx) if zm_swap_b is not None else None,
                has_macro=hm_act,
                beat_idx=bi_act,
                ctx_tokens=ct_act,
                ctx_mask=cmk_act,
                a_tokens=at_act,
                a_ids=ai_act,
                a_mask=am_act,
                locked_mask=lb_act.float(),
                locked_ids=li_act,
                l_ref=vl_act,
            )
            log_p_a = aux_a["log_p1"].float()
            log_p_b = aux_b["log_p1"].float()

            pos1 = c_idx + 1
            d_list = per_pos_delta.setdefault(pos1, [])
            t_list = per_pos_true.setdefault(pos1, [])
            s_list = per_pos_swap.setdefault(pos1, [])
            w_list = per_pos_win.setdefault(pos1, [])

            for loc_i, r in enumerate(act_rows):
                u_s, u_e = units_per_row[r][c_idx]
                span_ids = tgt_dev[r, u_s:u_e]
                ce_t = float(
                    (-log_p_a[loc_i, u_s:u_e].gather(-1, span_ids.unsqueeze(-1)).squeeze(-1))
                    .mean()
                    .item()
                )
                ce_s = float(
                    (-log_p_b[loc_i, u_s:u_e].gather(-1, span_ids.unsqueeze(-1)).squeeze(-1))
                    .mean()
                    .item()
                )
                d_list.append(ce_s - ce_t)
                t_list.append(ce_t)
                s_list.append(ce_s)
                w_list.append(1.0 if ce_t < ce_s else 0.0)

    agg = _aggregate_positional_buckets(
        per_pos_delta, per_pos_true, per_pos_swap, per_pos_win, buckets
    )
    agg["n_beats"] = int(n_rows)
    agg["swap_pair_cos_mean"] = float(mean_swap_cos)
    agg["elapsed_s"] = float(time.perf_counter() - t0)
    return agg


# ---------------------------------------------------------------------------
# Module 3B: External Long-Beat (`L=24..40`) Encode, Decode & Half-Split CondSwap
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_external_long_beats(
    long_beats: Sequence[Dict[str, Any]],
    encoder: Any,
    tokenizer: Any,
    g_mean: torch.Tensor,
    g_std: torch.Tensor,
    device: torch.device,
    max_len: int = 40,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Tokenize and encode external long Chinese beats (`L=24..40`) with frozen `P1 v3` + whitener."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    n = len(long_beats)
    cap = max(1, int(max_len))

    ids_cpu = torch.full((n, cap), pad_id, dtype=torch.long)
    vlen_cpu = torch.ones((n,), dtype=torch.long)
    texts: List[str] = []
    sources: List[str] = []

    for i, item in enumerate(long_beats):
        txt = str(item.get("text", ""))
        texts.append(txt)
        sources.append(str(item.get("source", "external")))
        toks = [int(t) for t in tokenizer.encode(txt, add_special_tokens=False)]
        if not toks:
            toks = [unk_id]
        # Trim UTF-8 safely to cap
        if len(toks) > cap:
            kept: List[int] = []
            for s, e in group_utf8_char_units(toks, len(toks)):
                if e <= cap:
                    kept.extend(toks[s:e])
                else:
                    break
            toks = kept if kept else toks[:cap]
        vlen_cpu[i] = len(toks)
        ids_cpu[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)

    d_z = int(g_mean.numel())
    z_raw_cpu = torch.zeros((n, d_z), dtype=torch.float32)
    z_wht_cpu = torch.zeros((n, d_z), dtype=torch.float32)
    gm_dev = g_mean.detach().float().reshape(-1).to(device=device)
    gs_dev = g_std.detach().float().reshape(-1).clamp(min=1e-5).to(device=device)

    encoder.eval()
    bs = max(1, int(batch_size))
    for st in range(0, n, bs):
        ed = min(st + bs, n)
        max_t = max(1, int(vlen_cpu[st:ed].max().item()))
        id_b = ids_cpu[st:ed, :max_t].to(device=device)
        vl_b = vlen_cpu[st:ed].to(device=device)
        m_b = (torch.arange(max_t, device=device).unsqueeze(0) < vl_b.unsqueeze(1)).float()
        zr_b = encoder.encode_dual(id_b, attention_mask=m_b, return_hidden=False)["z_god"].float()
        zw_b = (zr_b - gm_dev) / gs_dev
        z_raw_cpu[st:ed] = zr_b.detach().cpu()
        z_wht_cpu[st:ed] = zw_b.detach().cpu()

    return {
        "n_rows": n,
        "texts": texts,
        "sources": sources,
        "tgt_ids": ids_cpu,
        "valid_len": vlen_cpu,
        "z_gt_raw": z_raw_cpu,
        "z_gt_wht": z_wht_cpu,
        "len_min": int(vlen_cpu.min().item()) if n > 0 else 0,
        "len_max": int(vlen_cpu.max().item()) if n > 0 else 0,
        "len_mean": float(vlen_cpu.float().mean().item()) if n > 0 else 0.0,
    }


@torch.no_grad()
def evaluate_unconstrained_length_predictor_on_long_beats(
    length_predictor: Optional[Any],
    long_bundle: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Audit what unconstrained `length_predictor` predicts when handed `L=24..40` long beats."""
    n = int(long_bundle["n_rows"])
    if length_predictor is None or n <= 0:
        return {"available": False}
    z_wht = long_bundle["z_gt_wht"].float().to(device=device)
    has_mac = torch.zeros((n,), device=device, dtype=torch.float32)
    b_idx = torch.zeros((n,), device=device, dtype=torch.long)
    pred = length_predictor(
        z_wht,
        sem_slots=None,
        sem_slot_valid=None,
        z_macro_wht=None,
        has_macro=has_mac,
        beat_idx=b_idx,
        ctx_tokens=None,
        ctx_mask=None,
    ).float().detach().cpu()
    true_l = long_bundle["valid_len"].float()
    sorted_p = torch.sort(pred).values
    p50 = float(sorted_p[n // 2].item())
    p90 = float(sorted_p[min(n - 1, int(0.90 * n))].item())
    return {
        "available": True,
        "n_beats": n,
        "true_len_mean": float(true_l.mean().item()),
        "true_len_min": int(true_l.min().item()),
        "true_len_max": int(true_l.max().item()),
        "pred_len_mean": float(pred.mean().item()),
        "pred_len_min": float(pred.min().item()),
        "pred_len_max": float(pred.max().item()),
        "pred_len_p50": p50,
        "pred_len_p90": p90,
        "mean_truncation_gap": float((true_l - pred).mean().item()),
        "frac_pred_le_20": float((pred <= 20.0).float().mean().item()),
    }


@torch.no_grad()
def evaluate_long_beat_decode_and_half_split_condswap(
    model_name: str,
    ladder_broca: PureMaskBlockLadderBrocaV1,
    length_predictor: Optional[Any],
    long_bundle: Dict[str, Any],
    swap_pairs: Sequence[Tuple[int, int]],
    ext_ge2_table: AbstractSet[str],
    ext_ge5_table: AbstractSet[str],
    train_bigram_table: AbstractSet[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    k_candidates: int = 4,
    sample_temp: float = 0.55,
    top_k: int = 12,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    canvas_margin: int = 4,
    max_canvas_len: int = 48,
    eval_batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run `L=24..40` end-to-end decode (`use_true_len=True`) + `64`-pair half-split `CondSwap`."""
    t0 = time.perf_counter()
    ladder_broca.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

    n_long = int(long_bundle["n_rows"])
    z_wht_all = long_bundle["z_gt_wht"].float()
    z_raw_all = long_bundle["z_gt_raw"].float()
    tgt_ids_all = long_bundle["tgt_ids"].long()
    vlen_all = long_bundle["valid_len"].long()
    texts_all = long_bundle["texts"]
    bs = max(1, int(eval_batch_size))

    # 1. End-to-End Decode on all external long beats (`use_true_len=True`, `max_canvas_len=48`)
    ladder_broca.reset_forward_pass_stats()
    rt_vals: List[float] = []
    bg_f1_vals: List[float] = []
    utf8_flags: List[float] = []
    decoded_texts: List[str] = []

    with temporary_ladder_sampling_config(
        ladder_broca, sample_temp=float(sample_temp), top_k=int(top_k)
    ):
        for st in range(0, n_long, bs):
            ed = min(st + bs, n_long)
            loc_n = ed - st
            zc_wht_b = z_wht_all[st:ed].to(device=device)
            zc_raw_b = z_raw_all[st:ed].to(device=device)
            vl_b = vlen_all[st:ed].to(device=device)
            hm_b = torch.zeros((loc_n,), device=device, dtype=torch.float32)
            bi_b = torch.zeros((loc_n,), device=device, dtype=torch.long)

            dec_out = sample_simplex_best_of_k_p1(
                model=ladder_broca,
                length_predictor=length_predictor,
                encoder=encoder,
                tokenizer=tokenizer,
                z_chunk_raw=zc_raw_b,
                z_chunk_wht=zc_wht_b,
                z_macro_wht=None,
                has_macro=hm_b,
                beat_idx=bi_b,
                ctx_tokens=None,
                ctx_mask=None,
                a_tokens=None,
                a_ids=None,
                a_mask=None,
                k_candidates=max(1, int(k_candidates)),
                num_rounds=max(1, int(num_rounds)),
                ode_steps_per_round=max(1, int(ode_steps_per_round)),
                use_utf8_viterbi=True,
                use_true_len=True,
                true_len=vl_b,
                canvas_margin=int(canvas_margin),
                max_canvas_len=int(max_canvas_len),
                pad_token_id=pad_id,
                seed=int(seed) + 7100 + st,
            )
            gen_ids = dec_out["gen_ids"]
            gen_lens = dec_out["gen_lens"]
            gen_texts = dec_out["gen_texts"]
            gen_mask = (
                torch.arange(gen_ids.size(1), device=device).unsqueeze(0) < gen_lens.unsqueeze(1)
            ).float()
            z_gen = encoder.encode_dual(
                gen_ids, attention_mask=gen_mask, return_hidden=False
            )["z_god"].float()
            cos_gt = F.cosine_similarity(z_gen, zc_raw_b, dim=-1, eps=1e-6).detach().cpu().tolist()
            rt_vals.extend(float(x) for x in cos_gt)

            gen_ids_cpu = gen_ids.detach().cpu().tolist()
            gen_lens_cpu = gen_lens.detach().cpu().tolist()
            for r_i in range(loc_n):
                g_txt = str(gen_texts[r_i])
                decoded_texts.append(g_txt)
                bg_f1_vals.append(_char_bigram_f1(g_txt, texts_all[st + r_i]))
                g_seq = gen_ids_cpu[r_i][: int(gen_lens_cpu[r_i])]
                is_utf8 = ("\ufffd" not in g_txt) and _is_token_seq_strict_utf8(g_seq, pad_id=pad_id)
                utf8_flags.append(1.0 if is_utf8 else 0.0)

        decode_fwd_per_beat = ladder_broca.mean_forward_passes_per_beat()

        # 2. Half-Split `CondSwap` (`64` pairs): distractor ctx_i + target z_j (`true_len = len_j`)
        full_wins: List[float] = []
        full_margins: List[float] = []
        full_cos_zj: List[float] = []
        h1_wins: List[float] = []
        h1_margins: List[float] = []
        h1_cos_zj: List[float] = []
        h2_wins: List[float] = []
        h2_margins: List[float] = []
        h2_cos_zj: List[float] = []

        n_sw = len(swap_pairs)
        for st in range(0, n_sw, bs):
            ed = min(st + bs, n_sw)
            batch_pairs = swap_pairs[st:ed]
            idx_i = torch.tensor([p[0] for p in batch_pairs], dtype=torch.long)
            idx_j = torch.tensor([p[1] for p in batch_pairs], dtype=torch.long)
            loc_n = int(idx_i.numel())

            max_ci = max(1, int(vlen_all[idx_i].max().item()))
            ctx_ids_i = tgt_ids_all[idx_i, :max_ci].to(device=device)
            ctx_vl_i = vlen_all[idx_i].to(device=device)
            ctx_msk_i = torch.arange(max_ci, device=device).unsqueeze(0) < ctx_vl_i.unsqueeze(1)
            ctx_tok_i = _safe_encode_tokens(encoder, ctx_ids_i, ctx_msk_i)

            zc_raw_j = z_raw_all[idx_j].to(device=device)
            zc_wht_j = z_wht_all[idx_j].to(device=device)
            zc_raw_i = z_raw_all[idx_i].to(device=device)
            vl_j = vlen_all[idx_j].to(device=device)
            hm_b = torch.zeros((loc_n,), device=device, dtype=torch.float32)
            bi_b = torch.zeros((loc_n,), device=device, dtype=torch.long)

            sw_out = sample_simplex_best_of_k_p1(
                model=ladder_broca,
                length_predictor=length_predictor,
                encoder=encoder,
                tokenizer=tokenizer,
                z_chunk_raw=zc_raw_j,
                z_chunk_wht=zc_wht_j,
                z_macro_wht=None,
                has_macro=hm_b,
                beat_idx=bi_b,
                ctx_tokens=ctx_tok_i,
                ctx_mask=ctx_msk_i,
                a_tokens=None,
                a_ids=None,
                a_mask=None,
                k_candidates=max(1, int(k_candidates)),
                num_rounds=max(1, int(num_rounds)),
                ode_steps_per_round=max(1, int(ode_steps_per_round)),
                use_utf8_viterbi=True,
                use_true_len=True,
                true_len=vl_j,
                canvas_margin=int(canvas_margin),
                max_canvas_len=int(max_canvas_len),
                pad_token_id=pad_id,
                seed=int(seed) + 8200 + st,
            )
            sw_ids = sw_out["gen_ids"]
            sw_lens = sw_out["gen_lens"]
            sw_mask = (
                torch.arange(sw_ids.size(1), device=device).unsqueeze(0) < sw_lens.unsqueeze(1)
            ).float()
            z_full = encoder.encode_dual(
                sw_ids, attention_mask=sw_mask, return_hidden=False
            )["z_god"].float()

            # Build UTF-8-safe first-half & second-half tensors and encode separately with P1 v3
            sw_ids_cpu = sw_ids.detach().cpu().tolist()
            sw_lens_cpu = sw_lens.detach().cpu().tolist()
            h1_seqs: List[List[int]] = []
            h2_seqs: List[List[int]] = []
            for r_i in range(loc_n):
                s1, s2 = split_utf8_safe_halves(sw_ids_cpu[r_i], int(sw_lens_cpu[r_i]))
                h1_seqs.append(s1)
                h2_seqs.append(s2)

            max_h1 = max((len(s) for s in h1_seqs), default=1)
            max_h2 = max((len(s) for s in h2_seqs), default=1)
            h1_mat = torch.full((loc_n, max_h1), pad_id, dtype=torch.long)
            h1_len = torch.ones((loc_n,), dtype=torch.long)
            h2_mat = torch.full((loc_n, max_h2), pad_id, dtype=torch.long)
            h2_len = torch.ones((loc_n,), dtype=torch.long)
            for r_i in range(loc_n):
                h1_len[r_i] = len(h1_seqs[r_i])
                h1_mat[r_i, : len(h1_seqs[r_i])] = torch.tensor(h1_seqs[r_i], dtype=torch.long)
                h2_len[r_i] = len(h2_seqs[r_i])
                h2_mat[r_i, : len(h2_seqs[r_i])] = torch.tensor(h2_seqs[r_i], dtype=torch.long)

            h1_dev = h1_mat.to(device=device)
            h1_m = (
                torch.arange(max_h1, device=device).unsqueeze(0)
                < h1_len.to(device=device).unsqueeze(1)
            ).float()
            h2_dev = h2_mat.to(device=device)
            h2_m = (
                torch.arange(max_h2, device=device).unsqueeze(0)
                < h2_len.to(device=device).unsqueeze(1)
            ).float()

            z_h1 = encoder.encode_dual(h1_dev, attention_mask=h1_m, return_hidden=False)["z_god"].float()
            z_h2 = encoder.encode_dual(h2_dev, attention_mask=h2_m, return_hidden=False)["z_god"].float()

            for z_part, w_acc, m_acc, cj_acc in (
                (z_full, full_wins, full_margins, full_cos_zj),
                (z_h1, h1_wins, h1_margins, h1_cos_zj),
                (z_h2, h2_wins, h2_margins, h2_cos_zj),
            ):
                cj = F.cosine_similarity(z_part, zc_raw_j, dim=-1, eps=1e-6).detach().cpu().tolist()
                ci = F.cosine_similarity(z_part, zc_raw_i, dim=-1, eps=1e-6).detach().cpu().tolist()
                for vj, vi in zip(cj, ci):
                    fvj, fvi = float(vj), float(vi)
                    cj_acc.append(fvj)
                    m_acc.append(fvj - fvi)
                    w_acc.append(1.0 if fvj > fvi else 0.0)

    bg_hits = compute_multi_table_bigram_hits(
        decoded_texts, ext_ge2_table, ext_ge5_table, train_bigram_table
    )
    phrase_m = compute_phrase_repetition_metrics(decoded_texts)

    # Pick 4 verbatim examples with L in [30..40] (fallback to longest available)
    long_30_40_idxs = [i for i in range(n_long) if 30 <= int(vlen_all[i].item()) <= 40]
    if len(long_30_40_idxs) < 4:
        long_30_40_idxs = sorted(range(n_long), key=lambda i: int(vlen_all[i].item()), reverse=True)
    chosen_4 = long_30_40_idxs[:4]
    verbatim_examples = [
        {
            "idx": int(i),
            "len": int(vlen_all[i].item()),
            "source": str(long_bundle["sources"][i]),
            "gt_text": str(texts_all[i]),
            "gen_text": str(decoded_texts[i]),
            "rt_to_gt": float(rt_vals[i]),
        }
        for i in chosen_4
    ]

    h1_m_mean = _safe_mean(h1_margins)
    h2_m_mean = _safe_mean(h2_margins)
    res = {
        "model": model_name,
        "n_long_beats": int(n_long),
        "n_cond_swap_pairs": int(len(swap_pairs)),
        "beat_rt_to_gt": _safe_mean(rt_vals),
        "bigram_f1_vs_gt": _safe_mean(bg_f1_vals),
        **bg_hits,
        **phrase_m,
        "utf8_valid_rate": _safe_mean(utf8_flags),
        "fwd_passes_per_beat": float(decode_fwd_per_beat),
        "cond_swap_full_win_rate": _safe_mean(full_wins),
        "cond_swap_full_margin": _safe_mean(full_margins),
        "cond_swap_full_cos_zj": _safe_mean(full_cos_zj),
        "cond_swap_first_half_win_rate": _safe_mean(h1_wins),
        "cond_swap_first_half_margin": h1_m_mean,
        "cond_swap_first_half_cos_zj": _safe_mean(h1_cos_zj),
        "cond_swap_second_half_win_rate": _safe_mean(h2_wins),
        "cond_swap_second_half_margin": h2_m_mean,
        "cond_swap_second_half_cos_zj": _safe_mean(h2_cos_zj),
        "half_margin_retention": float(h2_m_mean / h1_m_mean) if abs(h1_m_mean) > 1e-6 else 0.0,
        "verbatim_examples": verbatim_examples,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    print(
        f"[Diag148:M3:Long:{model_name}] RT={res['beat_rt_to_gt']:.3f} "
        f"Ext5={_fmt_pct(res['ext_bghit_ge5'])} Rep3={_fmt_pct(res['rep_3gram_rate'])} "
        f"SwapFull={_fmt_pct(res['cond_swap_full_win_rate'])} (m={res['cond_swap_full_margin']:+.3f}) | "
        f"H1={_fmt_pct(res['cond_swap_first_half_win_rate'])} (m={h1_m_mean:+.3f}) -> "
        f"H2={_fmt_pct(res['cond_swap_second_half_win_rate'])} (m={h2_m_mean:+.3f}) "
        f"({res['elapsed_s']:.1f}s)",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Module 3C: Synchronized Wall-Clock Latency & Forward-Pass Crossover Curve
# ---------------------------------------------------------------------------


def compute_crossover_length(
    curve_rows: Sequence[Dict[str, Any]],
    s0_key: str,
    t2_key: str,
) -> Dict[str, Any]:
    """Piecewise-linear interpolation for crossover `L*` where `T2_val(L*) == S0_val(L*)`."""
    pts = sorted(
        [(float(r["L"]), float(r[s0_key]), float(r[t2_key])) for r in curve_rows],
        key=lambda x: x[0],
    )
    if not pts:
        return {"crossover_L": None, "status": "empty", "extrapolated_L": None}

    diffs = [(l_v, t2_v - s0_v) for l_v, s0_v, t2_v in pts]
    if diffs[0][1] >= 0.0:
        return {
            "crossover_L": float(diffs[0][0]),
            "status": f"t2_ge_s0_from_L{int(diffs[0][0])}",
            "extrapolated_L": float(diffs[0][0]),
        }

    for idx in range(len(diffs) - 1):
        l_a, d_a = diffs[idx]
        l_b, d_b = diffs[idx + 1]
        if d_a <= 0.0 and d_b >= 0.0:
            if abs(d_b - d_a) < 1e-12:
                l_star = l_a
            else:
                l_star = l_a + (-d_a / (d_b - d_a)) * (l_b - l_a)
            return {
                "crossover_L": float(l_star),
                "status": "interpolated_in_range",
                "extrapolated_L": float(l_star),
            }

    # T2 remained faster/smaller through L_max; linearly extrapolate from last two points if converging
    extrap: Optional[float] = None
    if len(diffs) >= 2:
        l_a, d_a = diffs[-2]
        l_b, d_b = diffs[-1]
        slope = (d_b - d_a) / max(1e-9, l_b - l_a)
        if slope > 1e-9:
            extrap = float(l_b + (-d_b) / slope)
    return {
        "crossover_L": None,
        "status": f"t2_faster_through_L{int(diffs[-1][0])}",
        "extrapolated_L": extrap,
    }


@torch.no_grad()
def benchmark_latency_and_fwd_crossover(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    length_predictor: Optional[Any],
    ckpt_map: Dict[str, str],
    z_pool_wht_cpu: torch.Tensor,
    z_pool_raw_cpu: torch.Tensor,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    lengths: Sequence[int] = DEFAULT_LATENCY_LENGTHS,
    batch_size: int = 16,
    n_warmup: int = 1,
    n_reps: int = 3,
    k_modes: Sequence[int] = (1, 4),
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    canvas_margin: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark exact synchronized wall-clock ms/beat and fwd/beat across fixed lengths `L`."""
    ladder_broca.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    n_pool = int(z_pool_wht_cpu.size(0))
    bs = max(1, min(int(batch_size), n_pool))
    zc_wht_b = z_pool_wht_cpu[:bs].float().to(device=device)
    zc_raw_b = z_pool_raw_cpu[:bs].float().to(device=device)
    hm_b = torch.zeros((bs,), device=device, dtype=torch.float32)
    bi_b = torch.zeros((bs,), device=device, dtype=torch.long)

    by_k: Dict[str, Any] = {}
    try:
        for k_val in k_modes:
            k_int = max(1, int(k_val))
            curve_rows: List[Dict[str, Any]] = []
            for l_fixed in lengths:
                l_int = max(1, int(l_fixed))
                max_c = max(48, l_int + int(canvas_margin))
                true_len_b = torch.full((bs,), l_int, device=device, dtype=torch.long)

                meas: Dict[str, Dict[str, float]] = {}
                for m_tag, m_name in (("s0", "S0_Frozen098"), ("t2", "T2_Arm1_B1")):
                    activate_model_variant(ladder_broca, m_name, ckpt_map)
                    sample_t = 0.0 if k_int == 1 else 0.55
                    top_k_v = 1 if k_int == 1 else 12

                    with temporary_ladder_sampling_config(
                        ladder_broca, sample_temp=sample_t, top_k=top_k_v
                    ):
                        # Warmup
                        for w_i in range(max(0, int(n_warmup))):
                            if k_int == 1:
                                _ = ladder_broca.sample_batch_revisable(
                                    z_chunk_wht=zc_wht_b,
                                    z_macro_wht=None,
                                    has_macro=hm_b,
                                    beat_idx=bi_b,
                                    length_predictor=length_predictor,
                                    num_rounds=int(num_rounds),
                                    ode_steps_per_round=int(ode_steps_per_round),
                                    use_utf8_viterbi=True,
                                    use_true_len=True,
                                    true_len=true_len_b,
                                    canvas_margin=int(canvas_margin),
                                    max_canvas_len=max_c,
                                    pad_token_id=pad_id,
                                    tokenizer=tokenizer,
                                    generator=torch.Generator(device=device).manual_seed(int(seed) + w_i),
                                )
                            else:
                                _ = sample_simplex_best_of_k_p1(
                                    model=ladder_broca,
                                    length_predictor=length_predictor,
                                    encoder=encoder,
                                    tokenizer=tokenizer,
                                    z_chunk_raw=zc_raw_b,
                                    z_chunk_wht=zc_wht_b,
                                    z_macro_wht=None,
                                    has_macro=hm_b,
                                    beat_idx=bi_b,
                                    k_candidates=k_int,
                                    num_rounds=int(num_rounds),
                                    ode_steps_per_round=int(ode_steps_per_round),
                                    use_utf8_viterbi=True,
                                    use_true_len=True,
                                    true_len=true_len_b,
                                    canvas_margin=int(canvas_margin),
                                    max_canvas_len=max_c,
                                    pad_token_id=pad_id,
                                    seed=int(seed) + w_i,
                                )
                        _sync_device(device)

                        ladder_broca.reset_forward_pass_stats()
                        reps = max(1, int(n_reps))
                        t_start = time.perf_counter()
                        for r_i in range(reps):
                            if k_int == 1:
                                _ = ladder_broca.sample_batch_revisable(
                                    z_chunk_wht=zc_wht_b,
                                    z_macro_wht=None,
                                    has_macro=hm_b,
                                    beat_idx=bi_b,
                                    length_predictor=length_predictor,
                                    num_rounds=int(num_rounds),
                                    ode_steps_per_round=int(ode_steps_per_round),
                                    use_utf8_viterbi=True,
                                    use_true_len=True,
                                    true_len=true_len_b,
                                    canvas_margin=int(canvas_margin),
                                    max_canvas_len=max_c,
                                    pad_token_id=pad_id,
                                    tokenizer=tokenizer,
                                    generator=torch.Generator(device=device).manual_seed(int(seed) + 100 + r_i),
                                )
                            else:
                                _ = sample_simplex_best_of_k_p1(
                                    model=ladder_broca,
                                    length_predictor=length_predictor,
                                    encoder=encoder,
                                    tokenizer=tokenizer,
                                    z_chunk_raw=zc_raw_b,
                                    z_chunk_wht=zc_wht_b,
                                    z_macro_wht=None,
                                    has_macro=hm_b,
                                    beat_idx=bi_b,
                                    k_candidates=k_int,
                                    num_rounds=int(num_rounds),
                                    ode_steps_per_round=int(ode_steps_per_round),
                                    use_utf8_viterbi=True,
                                    use_true_len=True,
                                    true_len=true_len_b,
                                    canvas_margin=int(canvas_margin),
                                    max_canvas_len=max_c,
                                    pad_token_id=pad_id,
                                    seed=int(seed) + 100 + r_i,
                                )
                        _sync_device(device)
                        elapsed_ms = 1000.0 * float(time.perf_counter() - t_start)
                        ms_per_beat = elapsed_ms / float(reps * bs)
                        fwd_per_beat = ladder_broca.mean_forward_passes_per_beat()
                        meas[m_tag] = {
                            "ms_per_beat": float(ms_per_beat),
                            "fwd_passes_per_beat": float(fwd_per_beat),
                        }

                s0_ms = meas["s0"]["ms_per_beat"]
                t2_ms = meas["t2"]["ms_per_beat"]
                speedup = float(s0_ms / max(t2_ms, 1e-6))
                row = {
                    "L": l_int,
                    "batch_size": bs,
                    "k_candidates": k_int,
                    "s0_ms_per_beat": s0_ms,
                    "t2_ms_per_beat": t2_ms,
                    "speedup_ratio": speedup,
                    "s0_fwd_per_beat": meas["s0"]["fwd_passes_per_beat"],
                    "t2_fwd_per_beat": meas["t2"]["fwd_passes_per_beat"],
                }
                curve_rows.append(row)
                print(
                    f"[Diag148:M3:Latency:K={k_int}] L={l_int:2d} | "
                    f"S0={s0_ms:.2f}ms ({row['s0_fwd_per_beat']:.1f} fwd) vs "
                    f"T2={t2_ms:.2f}ms ({row['t2_fwd_per_beat']:.1f} fwd) | "
                    f"Speedup={speedup:.2f}x",
                    flush=True,
                )

            wall_x = compute_crossover_length(curve_rows, "s0_ms_per_beat", "t2_ms_per_beat")
            fwd_x = compute_crossover_length(curve_rows, "s0_fwd_per_beat", "t2_fwd_per_beat")
            by_k[f"K={k_int}"] = {
                "k_candidates": k_int,
                "batch_size": bs,
                "n_reps": int(n_reps),
                "curve": curve_rows,
                "wall_clock_crossover": wall_x,
                "fwd_pass_crossover": fwd_x,
            }
    finally:
        ladder_broca.set_arm_mode(None)

    return by_k


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------


def _fmt_cross_val(x: Optional[float]) -> str:
    return "-" if x is None else f"{float(x):.2f}"


def format_t2_causal_diagnosis_markdown_report(report: Dict[str, Any]) -> str:
    """Render the complete `#148` causal diagnosis JSON report into clean Markdown."""
    meta = report.get("meta", {})
    gt_meta = report.get("gt_cache_meta", {})
    tr_oracle = report.get("train_t2_oraclegt", {})
    m1 = report.get("module1_noise_vs_capacity", {})
    m2 = report.get("module2_unbiased_eval_and_temp_sweep", {})
    m3 = report.get("module3_positional_long_and_latency", {})

    attr = m1.get("attribution", {})
    mat = m1.get("matrix_3x2", {})

    lines: List[str] = [
        "# Pure `t = 0` Masked Simplex `T2 (b=1)` Causal Diagnosis Probe (#148)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **Frozen `#098` Integrity (`#120`)**: `base_frozen_params={meta.get('param_counts', {}).get('base_frozen_params', 0):,}` | "
        f"`base_weights_max_abs_diff={float(meta.get('base_weights_max_abs_diff', 0.0)):.2e}` (**`0.0` = 100% Frozen**)",
        f"- **GT `z_god` Sanity Check**: `cos(z_chunk_arm1_raw, z_chunk_gt_raw)` — "
        f"Train=`{_fmt_f3(float(gt_meta.get('train_cos_arm1_vs_gt_mean', 0.0)))}`, "
        f"Val=`{_fmt_f3(float(gt_meta.get('val_cos_arm1_vs_gt_mean', 0.0)))}` | "
        f"`z_macro_wht` held identical (Arm 1 macro) across `T2_Arm1_B1` and `T2_OracleGT_B1` so ONLY `z_chunk_wht` varies.",
        f"- **External Disjoint Chinese Audit**: "
        f"`Ext_ge2={int(meta.get('ext_bigrams_ge2_count', 0)):,}` | "
        f"`Ext_ge5={int(meta.get('ext_bigrams_ge5_count', 0)):,}` | "
        f"`Train_Bg={int(meta.get('train_bigrams_count', 0)):,}` | "
        f"`External Long Beats={int(meta.get('n_external_long_beats', 0))}` (`L=24..40`)",
        "",
        "---",
        "",
        "## 1. Module 1 (Pitfall 1) — Oracle GT `z_god` Control & `3 × 2` Noise-vs-Capacity Decomposition",
        "",
        f"### Quantitative Verdict: **`{attr.get('verdict', 'UNKNOWN')}`**",
        f"- **Summary**: {attr.get('rationale', '')}",
        f"- **`CE(T2_Arm1 on Arm1)`**: `{_fmt_f3(float(attr.get('ce_arm1_on_arm1', 0.0)))}` "
        f"(`PPL={float(attr.get('ppl_arm1_on_arm1', 0.0)):.1f}`)",
        f"- **`CE(T2_OracleGT on GT)`** *(pure 2.2M LoRA / 17k Left-Brain ceiling)*: "
        f"**`{_fmt_f3(float(attr.get('ce_oraclegt_on_gt', 0.0)))}`** "
        f"(`PPL={float(attr.get('ppl_oraclegt_on_gt', 0.0)):.1f}`)",
        f"- **`RightBrain_Noise_Drop`** `= CE(Arm1@Arm1) - CE(OracleGT@GT)`: "
        f"**`{float(attr.get('right_brain_noise_drop_nats', 0.0)):+.3f} nats`** "
        f"(`{_fmt_pct(float(attr.get('right_brain_noise_pct_of_excess_above_2', 0.0)))}` of excess CE above `2.0`)",
        f"- **`Distribution_Mismatch_Penalty`** `= CE(Arm1@GT) - CE(OracleGT@GT)`: "
        f"**`{float(attr.get('distribution_mismatch_penalty_nats', 0.0)):+.3f} nats`** "
        f"*(how much Arm 1 noise training warps Left Brain when later paired with clean Right Brain)*",
        f"- **`Oracle_Robustness_Gap_on_Arm1`** `= CE(OracleGT@Arm1) - CE(Arm1@Arm1)`: "
        f"`{float(attr.get('oracle_robustness_gap_on_arm1_nats', 0.0)):+.3f} nats`",
        f"- **`T2_OracleGT_B1` Training Telemetry**: `steps={tr_oracle.get('steps', 0)}`, "
        f"`reused={tr_oracle.get('reused_checkpoint', False)}`, "
        f"`ce_t0={_fmt_f3(float(tr_oracle.get('ce_active_t0_init', 0.0)))} -> {_fmt_f3(float(tr_oracle.get('ce_active_t0_final', 0.0)))}`, "
        f"`elapsed={float(tr_oracle.get('elapsed_s', 0.0)):.1f}s`",
        "",
        "### Full `3 × 2` Cross-Matrix (`Val_CE_t0` uses unified `b=1` clean prefix across all 3 models)",
        "",
        "| Model | Eval Input | `Val_CE_t0` | `PPL_t0` | `FullMask_CE` | `RT_to_InZ` | `Cos_to_GT` | `BgF1_GT` | `Ext_Bg2` | `Ext_Bg5` | `Train_Bg` | `NonStut` | `Rep2` | `Rep3` | `Rep4` | `UniqCh` | `UTF8` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for m_name in MODEL_NAMES_3X2:
        for c_name in EVAL_CONDS_3X2:
            cell = mat.get(m_name, {}).get(c_name)
            if not cell:
                continue
            lines.append(
                f"| `{m_name}` | `{c_name}` | **`{_fmt_f3(cell['val_ce_t0'])}`** | "
                f"`{float(cell['ppl_t0']):.1f}` | `{_fmt_f3(cell['val_ce_fullmask_t0'])}` | "
                f"`{_fmt_f3(cell['beat_rt_to_input_z'])}` | **`{_fmt_f3(cell['beat_cos_to_gt'])}`** | "
                f"`{_fmt_f3(cell['bigram_f1_vs_gt'])}` | `{_fmt_pct(cell['ext_bghit_ge2'])}` | "
                f"**`{_fmt_pct(cell['ext_bghit_ge5'])}`** | `{_fmt_pct(cell['train_bghit'])}` | "
                f"`{_fmt_pct(cell['char_non_stut'])}` | `{_fmt_pct(cell['rep_2gram_rate'])}` | "
                f"`{_fmt_pct(cell['rep_3gram_rate'])}` | `{_fmt_pct(cell['rep_4gram_rate'])}` | "
                f"`{_fmt_pct(cell['unique_char_ratio'])}` | `{_fmt_pct(cell['utf8_valid_rate'])}` |"
            )
    lines.append("")

    # Verbatim first 12 held-out Val beats side-by-side across all 6 cells + GT
    ref_cell = mat.get("T2_OracleGT_B1", {}).get("Eval_GT", {})
    n_verb = len(ref_cell.get("verbatim_examples", []))
    if n_verb > 0:
        lines += [
            "### Verbatim First 12 Held-Out Val Beats Across All 6 Cells (`3 × 2` + GT)",
            "",
            "| `#` | `GT` | `S0@GT` | `T2_Arm1@Arm1` | `T2_Arm1@GT` | `T2_OracleGT@GT` | `T2_OracleGT@Arm1` | `S0@Arm1` |",
            "|---:|---|---|---|---|---|---|---|",
        ]
        for i in range(n_verb):
            gt_s = _clean_md_cell(ref_cell["verbatim_examples"][i]["gt_text"])
            def _get_v(mn: str, cn: str) -> str:
                ex_l = mat.get(mn, {}).get(cn, {}).get("verbatim_examples", [])
                return _clean_md_cell(ex_l[i]["gen_text"]) if i < len(ex_l) else "-"

            lines.append(
                f"| `{i}` | `{gt_s}` | `{_get_v('S0_Frozen098', 'Eval_GT')}` | "
                f"`{_get_v('T2_Arm1_B1', 'Eval_Arm1')}` | `{_get_v('T2_Arm1_B1', 'Eval_GT')}` | "
                f"`{_get_v('T2_OracleGT_B1', 'Eval_GT')}` | `{_get_v('T2_OracleGT_B1', 'Eval_Arm1')}` | "
                f"`{_get_v('S0_Frozen098', 'Eval_Arm1')}` |"
            )
        lines.append("")

    # Module 2 Section
    lines += [
        "---",
        "",
        "## 2. Module 2 (Pitfall 2) — Unbiased External Bigram Re-Audit + Phrase-Loop + Fair Temperature Sweep",
        "",
    ]
    reaudit = m2.get("reaudit_146", {})
    if reaudit.get("available") and reaudit.get("rows"):
        lines += [
            "### 2A. Retrospective Unbiased Re-Audit of `#146` Saved Closed-Loop & Showcase Outputs",
            "",
            "| Arm (`#146` Combined Showcase + Val Samples) | `Ext_Bg2` | **`Ext_Bg5`** | `Train_Bg` | `Train-Ext5 Inflation` | `NonStut` | `Rep2` | **`Rep3`** | **`Rep4`** | `UniqCh` | `MaxSpanLoop` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in reaudit["rows"]:
            c = r["combined"]
            lines.append(
                f"| `{r['arm']}` | `{_fmt_pct(c['ext_bghit_ge2'])}` | **`{_fmt_pct(c['ext_bghit_ge5'])}`** | "
                f"`{_fmt_pct(c['train_bghit'])}` | `{c['train_minus_ext_ge5']:+.1%}` | "
                f"`{_fmt_pct(c['char_non_stut'])}` | `{_fmt_pct(c['rep_2gram_rate'])}` | "
                f"**`{_fmt_pct(c['rep_3gram_rate'])}`** | **`{_fmt_pct(c['rep_4gram_rate'])}`** | "
                f"`{_fmt_pct(c['unique_char_ratio'])}` | `{float(c['max_span_loop_len']):.2f}` |"
            )
        lines.append("")

    sweep_rows = m2.get("temperature_sweep", {}).get("rows", [])
    if sweep_rows:
        lines += [
            "### 2B. Fair Decoding-Temperature & Best-of-K Sweep (`256` Held-Out Val Beats)",
            "",
            "| Model | Eval Input | Decoding Setting | `Ext_Bg2` | **`Ext_Bg5`** | `Train_Bg` | `RT_to_InZ` | `Cos_to_GT` | `Rep3` | `Rep4` | `UniqCh` | `NonStut` |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in sweep_rows:
            lines.append(
                f"| `{r['model']}` | `{r['eval_cond']}` | `{r['setting']}` | "
                f"`{_fmt_pct(r['ext_bghit_ge2'])}` | **`{_fmt_pct(r['ext_bghit_ge5'])}`** | "
                f"`{_fmt_pct(r['train_bghit'])}` | `{_fmt_f3(r['beat_rt_to_input_z'])}` | "
                f"`{_fmt_f3(r['beat_cos_to_gt'])}` | `{_fmt_pct(r['rep_3gram_rate'])}` | "
                f"`{_fmt_pct(r['rep_4gram_rate'])}` | `{_fmt_pct(r['unique_char_ratio'])}` | "
                f"`{_fmt_pct(r['char_non_stut'])}` |"
            )
        lines.append("")

    # Module 3 Section
    lines += [
        "---",
        "",
        "## 3. Module 3 (Pitfall 3) — Anti-`#092` Positional `z`-Dependency, Long-Beat (`L=24..40`) Stress & Latency Crossover",
        "",
        "### 3A. Zero-Leak Per-Position `ΔCE(pos) = CE(z_swap) - CE(z_true)` & Token Swap Win Rate",
        "",
    ]

    pos_short = m3.get("positional_z_dep_short", {})
    if pos_short:
        lines += [
            "#### Short Held-Out Val Beats (`L <= 20`)",
            "",
            "| Run | `1..4 ΔCE (Win)` | `5..8 ΔCE (Win)` | `9..12 ΔCE (Win)` | `13..16 ΔCE (Win)` | `17..20 ΔCE (Win)` | `Late/Early` | `Slope/pos` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for run_label, p_res in pos_short.items():
            b_map = {b["bucket"]: b for b in p_res.get("buckets", [])}
            def _bcell(bk: str) -> str:
                b = b_map.get(bk)
                if not b or int(b["n_tokens"]) == 0:
                    return "-"
                return f"`{b['delta_ce_mean']:+.2f}` (`{_fmt_pct(b['tok_swap_win_rate'])}`)"

            lines.append(
                f"| `{run_label}` | {_bcell('1..4')} | {_bcell('5..8')} | {_bcell('9..12')} | "
                f"{_bcell('13..16')} | {_bcell('17..20')} | "
                f"**`{float(p_res.get('delta_ce_late_vs_early_ratio', 0.0)):.2f}x`** | "
                f"`{float(p_res.get('delta_ce_slope_per_pos', 0.0)):+.4f}` |"
            )
        lines.append("")

    pos_long = m3.get("positional_z_dep_long", {})
    if pos_long:
        lines += [
            "#### External Real Long Chinese Beats (`L = 24..40`, `128` Beats)",
            "",
            "| Run | `1..8 ΔCE (Win)` | `9..16 ΔCE (Win)` | `17..24 ΔCE (Win)` | `25..32 ΔCE (Win)` | `33..40 ΔCE (Win)` | `Late/Early` | `Slope/pos` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for run_label, p_res in pos_long.items():
            b_map = {b["bucket"]: b for b in p_res.get("buckets", [])}
            def _lbcell(bk: str) -> str:
                b = b_map.get(bk)
                if not b or int(b["n_tokens"]) == 0:
                    return "-"
                return f"`{b['delta_ce_mean']:+.2f}` (`{_fmt_pct(b['tok_swap_win_rate'])}`)"

            lines.append(
                f"| `{run_label}` | {_lbcell('1..8')} | {_lbcell('9..16')} | {_lbcell('17..24')} | "
                f"{_lbcell('25..32')} | {_lbcell('33..40')} | "
                f"**`{float(p_res.get('delta_ce_late_vs_early_ratio', 0.0)):.2f}x`** | "
                f"`{float(p_res.get('delta_ce_slope_per_pos', 0.0)):+.4f}` |"
            )
        lines.append("")

    # Module 3B: Long-Beat End-to-End Decode & Half-Split CondSwap
    lp_audit = m3.get("length_predictor_on_long_beats", {})
    long_dec = m3.get("long_beat_decode_and_half_swap", {})
    lines += [
        "### 3B. External Long-Beat (`L = 24..40`) End-to-End Decode & Half-Split `CondSwap`",
        "",
    ]
    if lp_audit.get("available"):
        lines.append(
            f"- **Unconstrained `length_predictor` Diagnostic on `L=24..40`**: "
            f"True Len mean=`{lp_audit['true_len_mean']:.1f}` (`[{lp_audit['true_len_min']}..{lp_audit['true_len_max']}]`) "
            f"vs Predicted Len mean=`{lp_audit['pred_len_mean']:.1f}` "
            f"(`p50={lp_audit['pred_len_p50']:.1f}`, `p90={lp_audit['pred_len_p90']:.1f}`, "
            f"`frac<=20={_fmt_pct(lp_audit['frac_pred_le_20'])}`) — confirms `use_true_len=True` is essential for length-controlled audit."
        )
        lines.append("")

    if long_dec:
        lines += [
            "| Model | `RT_to_GT` | `Ext_Bg5` | `Rep3` | `Rep4` | `SwapFull Win (Margin)` | **`Half1 Win (Margin)`** | **`Half2 Win (Margin)`** | `H2/H1 Margin` | `Fwd/Beat` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m_name in MODEL_NAMES_3X2:
            r = long_dec.get(m_name)
            if not r:
                continue
            lines.append(
                f"| `{m_name}` | `{_fmt_f3(r['beat_rt_to_gt'])}` | `{_fmt_pct(r['ext_bghit_ge5'])}` | "
                f"`{_fmt_pct(r['rep_3gram_rate'])}` | `{_fmt_pct(r['rep_4gram_rate'])}` | "
                f"`{_fmt_pct(r['cond_swap_full_win_rate'])}` (`{r['cond_swap_full_margin']:+.3f}`) | "
                f"**`{_fmt_pct(r['cond_swap_first_half_win_rate'])}`** (`{r['cond_swap_first_half_margin']:+.3f}`) | "
                f"**`{_fmt_pct(r['cond_swap_second_half_win_rate'])}`** (`{r['cond_swap_second_half_margin']:+.3f}`) | "
                f"`{float(r['half_margin_retention']):.2f}x` | `{float(r['fwd_passes_per_beat']):.2f}` |"
            )
        lines.append("")

        # 4 verbatim L=30..40 examples side-by-side
        ref_ld = long_dec.get("T2_OracleGT_B1") or long_dec.get("T2_Arm1_B1") or {}
        v_ex = ref_ld.get("verbatim_examples", [])
        if v_ex:
            lines += [
                "#### 4 Verbatim External Long-Beat (`L = 30..40`) Decoded Examples",
                "",
            ]
            for i, ex in enumerate(v_ex):
                lines.append(f"- **Long Beat #{i}** (`len={ex['len']}`, `source={ex['source']}`)")
                lines.append(f"  - **GT**: `{_clean_md_cell(ex['gt_text'])}`")
                for m_name in MODEL_NAMES_3X2:
                    m_ex = long_dec.get(m_name, {}).get("verbatim_examples", [])
                    if i < len(m_ex):
                        lines.append(
                            f"  - **`{m_name}`** (`RT={m_ex[i]['rt_to_gt']:.3f}`): "
                            f"`{_clean_md_cell(m_ex[i]['gen_text'])}`"
                        )
            lines.append("")

    # Module 3C: Wall-Clock Latency & Forward-Pass Crossover Curve
    lat = m3.get("latency_crossover", {})
    if lat:
        lines += [
            "### 3C. Synchronized Wall-Clock Latency & Forward-Pass Crossover (`S0_Frozen098` vs `T2_PureMask_B1`)",
            "",
        ]
        for k_label, k_data in lat.items():
            wx = k_data.get("wall_clock_crossover", {})
            fx = k_data.get("fwd_pass_crossover", {})
            lines.append(
                f"#### `{k_label}` (`bs={k_data.get('batch_size', 16)}`, `reps={k_data.get('n_reps', 3)}`) — "
                f"**$L_{{\\text{{wall}}}}^* = {_fmt_cross_val(wx.get('crossover_L'))}$** (`{wx.get('status')}`) | "
                f"**$L_{{\\text{{fwd}}}}^* = {_fmt_cross_val(fx.get('crossover_L'))}$** (`{fx.get('status')}`)"
            )
            lines.append("")
            lines.append(
                "| `L` | `S0 ms/beat` | `T2 ms/beat` | `Speedup (S0/T2)` | `S0 Fwd/beat` | `T2 Fwd/beat` |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|")
            for row in k_data.get("curve", []):
                lines.append(
                    f"| `{int(row['L'])}` | `{float(row['s0_ms_per_beat']):.2f}` | "
                    f"`{float(row['t2_ms_per_beat']):.2f}` | **`{float(row['speedup_ratio']):.2f}x`** | "
                    f"`{float(row['s0_fwd_per_beat']):.1f}` | `{float(row['t2_fwd_per_beat']):.1f}` |"
                )
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Synthetic Smoke Helper & End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _build_synthetic_external_audit(n_long: int = 12) -> Dict[str, Any]:
    """Build deterministic tiny synthetic external Chinese audit payload for `--smoke` / unit tests."""
    base_sentences = [
        "人工智能技术近年来在自然语言处理与计算机视觉领域取得了显著突破和广泛应用",
        "深度学习模型通过多层神经网络自动学习复杂特征表示并持续提升预测准确程度",
        "科学家们在实验室中仔细记录每一步实验数据以便后续进行严格统计检验与复核",
        "春季气候温和湿润非常适合农作物生长同时也带动了周边地区生态旅游稳步发展",
        "现代城市交通系统正在借助实时传感网络和智能调度算法有效缓解高峰期拥堵压力",
        "历史学者通过对比不同时期的文献档案还原了古代丝绸之路商贸往来的完整图景",
    ]
    long_beats: List[Dict[str, Any]] = []
    for i in range(max(4, int(n_long))):
        s = base_sentences[i % len(base_sentences)]
        target_l = 24 + (i * 3) % 17  # 24..40
        txt = s[: min(len(s), target_l)]
        long_beats.append({"text": txt, "len": len(txt), "source": "wiki" if i % 2 == 0 else "dialogue"})

    bg_set: set[str] = set()
    for s in base_sentences:
        bg_set.update(extract_cjk_bigrams(s))
    return {
        "meta": {
            "wiki_rows": len(base_sentences),
            "dialogue_rows": 0,
            "bigrams_ge2_count": len(bg_set),
            "bigrams_ge5_count": len(bg_set),
            "n_long_beats": len(long_beats),
        },
        "bigrams_ge2": frozenset(bg_set),
        "bigrams_ge5": frozenset(bg_set),
        "long_beats": long_beats,
    }


def _build_synthetic_pair_dataset(
    encoder: Any,
    tokenizer: Any,
    g_mean: torch.Tensor,
    g_std: torch.Tensor,
    n_train: int = 16,
    n_val: int = 10,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Build deterministic tiny synthetic Chinese pair dataset for `--smoke` / CPU unit tests."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    samples = [
        "人工智能可以提升数据处理效率",
        "深度学习依赖多层神经网络结构",
        "自然语言理解需要上下文语义信息",
        "系统架构应当保持模块化与清晰度",
        "实验验证必须具备严格对照组设置",
        "模型推理延迟与解码步数密切相关",
        "中文词语边界影响整体生成流畅性",
        "向量空间归一化有助于稳定余弦距离",
    ]
    d_z = int(g_mean.numel())
    rng = torch.Generator(device="cpu").manual_seed(int(seed) + 14899)

    def _make_split(n_rows: int) -> Dict[str, Any]:
        tgt_ids = torch.full((n_rows, 20), pad_id, dtype=torch.long)
        vlen = torch.ones((n_rows,), dtype=torch.long)
        ctx_ids = torch.full((n_rows, 24), pad_id, dtype=torch.long)
        ctx_mask = torch.zeros((n_rows, 24), dtype=torch.bool)
        a_ids = torch.full((n_rows, 24), pad_id, dtype=torch.long)
        a_mask = torch.zeros((n_rows, 24), dtype=torch.bool)
        for i in range(n_rows):
            txt = samples[i % len(samples)]
            toks = [int(t) for t in tokenizer.encode(txt, add_special_tokens=False)][:20]
            vlen[i] = len(toks)
            tgt_ids[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
            ctx_toks = [int(t) for t in tokenizer.encode(samples[(i + 1) % len(samples)], add_special_tokens=False)][:24]
            ctx_ids[i, : len(ctx_toks)] = torch.tensor(ctx_toks, dtype=torch.long)
            ctx_mask[i, : len(ctx_toks)] = True
            a_ids[i, : len(ctx_toks)] = torch.tensor(ctx_toks, dtype=torch.long)
            a_mask[i, : len(ctx_toks)] = True

        mask = (torch.arange(20).unsqueeze(0) < vlen.unsqueeze(1)).float()
        with torch.no_grad():
            z_gt = encoder.encode_dual(tgt_ids, attention_mask=mask, return_hidden=False)["z_god"].float()
        noise = torch.randn((n_rows, d_z), generator=rng, dtype=torch.float32) * 0.6
        z_arm1_raw = math.sqrt(float(d_z)) * F.normalize(z_gt + noise, p=2, dim=-1, eps=1e-6)
        z_arm1_wht = whiten_z_god(z_arm1_raw, g_mean, g_std)
        z_macro_wht = whiten_z_god(z_arm1_raw, g_mean, g_std)
        return {
            "z_chunk_arm1_wht": z_arm1_wht,
            "z_chunk_arm1_raw": z_arm1_raw,
            "z_macro_wht": z_macro_wht,
            "beat_idx": torch.arange(n_rows, dtype=torch.long) % 4,
            "tgt_ids": tgt_ids,
            "valid_len": vlen,
            "ctx_ids": ctx_ids,
            "ctx_mask": ctx_mask,
            "a_ids": a_ids,
            "a_mask": a_mask,
            "n_rows": n_rows,
        }

    train_recs = [{"prompt_text": s, "ans_sents": [s], "lang": "zh"} for s in samples]
    return {
        "meta": {"format": "synthetic_smoke_148", "d_z": d_z},
        "train": _make_split(n_train),
        "val": _make_split(n_val),
    }, train_recs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pure t=0 Masked Simplex T2 (b=1) Causal Diagnosis Probe (#148)"
    )
    p.add_argument("--p1_ckpt", type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")
    p.add_argument("--p4_ckpt", type=str, default="checkpoints/p4_v43_simplex_1p6m")
    p.add_argument("--pca_basis", type=str, default="checkpoints/p4_v44_gta_cache/pca_basis_v44.pt")
    p.add_argument(
        "--t2_arm1_ckpt",
        type=str,
        default="checkpoints/pure_mask_ladder_146/t2_puremask_b1_lora.pt",
    )
    p.add_argument(
        "--oracle_ckpt_path",
        type=str,
        default="checkpoints/pure_mask_t2_diag_148/t2_oraclegt_b1_lora.pt",
    )
    p.add_argument(
        "--pair_cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/zh_arm1_lora_pair_cache.pt",
    )
    p.add_argument(
        "--gt_cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/zh_gt_zgod_cache_148.pt",
    )
    p.add_argument(
        "--external_audit_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/external_zh_audit_147.json",
    )
    p.add_argument(
        "--data_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument(
        "--ref_146_report_json",
        type=str,
        default="experiments/phase5_v6_reasoning/results/pure_mask_ladder_146/pure_mask_ladder_report.json",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/pure_mask_t2_diag_148",
    )

    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--prefix_dropout_prob", type=float, default=0.25)
    p.add_argument("--stutter_weight", type=float, default=2.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--rebuild_gt_cache", action="store_true")

    p.add_argument("--n_val_turns", type=int, default=400)
    p.add_argument("--n_val_beat_eval", type=int, default=256)
    p.add_argument("--n_long_cond_swap_pairs", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--long_eval_batch_size", type=int, default=16)
    p.add_argument("--k_simplex_candidates", type=int, default=4)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--sample_temp", type=float, default=0.55)
    p.add_argument("--top_k", type=int, default=12)

    p.add_argument("--latency_batch_size", type=int, default=16)
    p.add_argument("--latency_warmup", type=int, default=1)
    p.add_argument("--latency_reps", type=int, default=3)
    p.add_argument("--latency_lengths", type=str, default="8,12,16,20,24,28,32,40")
    p.add_argument("--skip_latency", action="store_true")

    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p


def run_t2_causal_diagnosis_probe(
    args: argparse.Namespace,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the full `#148` 3-module causal diagnosis probe and emit JSON + Markdown reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    is_smoke = bool(getattr(args, "smoke", False))
    device = torch.device("cpu") if is_smoke else resolve_s0_device(args.device)
    tokenizer = CharTokenizer()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

    print(
        f"[Diag148] device={device} smoke={is_smoke} steps={args.steps} bs={args.batch_size} "
        f"lr={args.lr} retrain={args.retrain} seed={args.seed}",
        flush=True,
    )

    if is_smoke:
        syn = (
            env_override
            if env_override is not None
            else _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=int(args.seed))
        )
        encoder = syn["encoder"].eval()
        left_bundle = syn["left_bundle"]
        g_mean = left_bundle["stats"]["g_mean"].detach().float().cpu().reshape(-1)
        g_std = left_bundle["stats"]["g_std"].detach().float().cpu().reshape(-1)
        pair_dataset, train_recs = _build_synthetic_pair_dataset(
            encoder=encoder, tokenizer=tokenizer, g_mean=g_mean, g_std=g_std, seed=int(args.seed)
        )
        ext_audit = _build_synthetic_external_audit(n_long=8)
        eff_steps = min(int(args.steps), 2)
        eff_bs = min(int(args.batch_size), 4)
        eff_lora_r = min(int(args.lora_r), 4)
        eff_k_cands = 2
        eff_num_rounds = 1
        eff_ode_steps = 2
        eff_eval_bs = 4
        eff_long_bs = 4
        eff_n_val_eval = min(int(args.n_val_beat_eval), 6)
        eff_n_long_swap = min(int(args.n_long_cond_swap_pairs), 4)
        eff_lat_lengths: Tuple[int, ...] = (4, 8, 12)
        eff_lat_bs = 2
        eff_lat_reps = 1
        eff_lat_warmup = 0
        eff_lat_k_modes: Tuple[int, ...] = (1,)
        eff_gt_cache_path = ""
        eff_ref_146_path = ""
    else:
        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"].eval()
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)
        pca_basis = attach_p4_pca_basis_if_present(left_bundle, args.p4_ckpt, device)
        if pca_basis is None and args.pca_basis and os.path.isfile(args.pca_basis):
            pca_basis = PrincipalSubspaceBasis.load(args.pca_basis, device=device)
            left_bundle["pca"] = pca_basis

        g_mean = left_bundle["stats"]["g_mean"].detach().float().cpu().reshape(-1)
        g_std = left_bundle["stats"]["g_std"].detach().float().cpu().reshape(-1)

        if not os.path.isfile(args.pair_cache_path):
            raise FileNotFoundError(f"Pair cache not found: {args.pair_cache_path}")
        pair_dataset = torch.load(args.pair_cache_path, map_location="cpu", weights_only=False)
        if not os.path.isfile(args.external_audit_path):
            raise FileNotFoundError(f"External audit JSON not found: {args.external_audit_path}")
        ext_audit = load_external_zh_audit(args.external_audit_path)

        records = load_cot_jsonl_records(args.data_path)
        train_recs, _ = split_train_val_records(
            records, n_val_turns=int(args.n_val_turns), seed=int(args.seed)
        )
        eff_steps = int(args.steps)
        eff_bs = int(args.batch_size)
        eff_lora_r = int(args.lora_r)
        eff_k_cands = int(args.k_simplex_candidates)
        eff_num_rounds = int(args.num_rounds)
        eff_ode_steps = int(left_bundle.get("config", {}).get("ode_steps_per_round", 6))
        eff_eval_bs = int(args.eval_batch_size)
        eff_long_bs = int(args.long_eval_batch_size)
        eff_n_val_eval = int(args.n_val_beat_eval)
        eff_n_long_swap = int(args.n_long_cond_swap_pairs)
        eff_lat_lengths = tuple(
            int(tok.strip()) for tok in str(args.latency_lengths).split(",") if tok.strip()
        )
        eff_lat_bs = int(args.latency_batch_size)
        eff_lat_reps = int(args.latency_reps)
        eff_lat_warmup = int(args.latency_warmup)
        eff_lat_k_modes = (1, 4)
        eff_gt_cache_path = str(args.gt_cache_path)
        eff_ref_146_path = str(args.ref_146_report_json)

    for p in encoder.parameters():
        p.requires_grad_(False)

    train_bigram_table = build_zh_train_bigram_table(train_recs)
    ext_ge2_table: FrozenSet[str] = ext_audit["bigrams_ge2"]
    ext_ge5_table: FrozenSet[str] = ext_audit["bigrams_ge5"]

    # Wrap frozen #098 in PureMaskBlockLadderBrocaV1 with bit-exact #146 init
    set_seed(int(args.seed))
    ladder_broca = PureMaskBlockLadderBrocaV1(
        base=left_bundle["broca"],
        length_predictor=left_bundle.get("length_predictor"),
        lora_r=eff_lora_r,
        lora_alpha=float(args.lora_alpha),
        identical_adapter_init=True,
        default_sample_temp=float(args.sample_temp),
        default_top_k=int(args.top_k),
    )
    param_counts = ladder_broca.param_count_report()
    base_snap_before = _snapshot_base_params_cpu(ladder_broca)

    lb_cfg = left_bundle.get("config", {})
    eff_margin = int(lb_cfg.get("canvas_margin", 4))
    eff_eval_max_canvas = int(lb_cfg.get("max_canvas_len", 16))
    eff_train_max_canvas = max(eff_eval_max_canvas, 24)

    # ------------------------------------------------------------------
    # Module 1: GT z_god Cache + T2_OracleGT_B1 Training + 3x2 Matrix
    # ------------------------------------------------------------------
    gt_cache = build_or_load_gt_zgod_cache(
        pair_dataset=pair_dataset,
        encoder=encoder,
        g_mean=g_mean,
        g_std=g_std,
        cache_path=eff_gt_cache_path,
        device=device,
        batch_size=32 if is_smoke else 256,
        rebuild=bool(args.rebuild_gt_cache),
    )

    # In --smoke mode, save a dummy T2_Arm1_B1 checkpoint inside out_dir if missing
    os.makedirs(args.out_dir, exist_ok=True)
    eff_t2_arm1_ckpt = str(args.t2_arm1_ckpt)
    eff_oracle_ckpt = str(args.oracle_ckpt_path)
    if is_smoke:
        eff_t2_arm1_ckpt = os.path.join(args.out_dir, "smoke_t2_arm1_b1_lora.pt")
        ladder_broca.save_arm_checkpoint(ARM_T2_B1, eff_t2_arm1_ckpt, extra_meta={"smoke": True})
        if eff_oracle_ckpt == "checkpoints/pure_mask_t2_diag_148/t2_oraclegt_b1_lora.pt":
            eff_oracle_ckpt = os.path.join(args.out_dir, "smoke_t2_oraclegt_b1_lora.pt")

    train_oracle_summary = train_t2_oraclegt_b1(
        ladder_broca=ladder_broca,
        train_split=pair_dataset["train"],
        z_chunk_gt_wht_train=gt_cache["train"]["z_chunk_gt_wht"],
        encoder=encoder,
        device=device,
        steps=eff_steps,
        batch_size=eff_bs,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        prefix_dropout_prob=float(args.prefix_dropout_prob),
        stutter_weight=float(args.stutter_weight),
        canvas_margin=eff_margin,
        max_train_canvas_len=eff_train_max_canvas,
        pad_id=pad_id,
        oracle_ckpt_path=eff_oracle_ckpt,
        retrain=bool(args.retrain) or is_smoke,
        seed=int(args.seed),
    )

    base_max_diff = _max_base_param_abs_diff(ladder_broca, base_snap_before)
    if base_max_diff > 0.0:
        raise RuntimeError(
            f"Graveyard #120 violation: frozen #098 base weights drifted by {base_max_diff}!"
        )

    ckpt_map = {
        "T2_Arm1_B1": eff_t2_arm1_ckpt,
        "T2_OracleGT_B1": eff_oracle_ckpt,
    }

    # Exact same Val decode index subset as #146 (`seed + 555`)
    n_val_zh = int(pair_dataset["val"]["n_rows"])
    n_beat_eval = min(max(1, eff_n_val_eval), n_val_zh)
    eval_rng = random.Random(int(args.seed) + 555)
    all_val_idxs = list(range(n_val_zh))
    eval_rng.shuffle(all_val_idxs)
    eval_indices = sorted(all_val_idxs[:n_beat_eval])

    module1_res = run_module1_3x2_matrix(
        ladder_broca=ladder_broca,
        length_predictor=left_bundle.get("length_predictor"),
        ckpt_map=ckpt_map,
        val_split=pair_dataset["val"],
        val_gt_cache=gt_cache["val"],
        eval_indices=eval_indices,
        ext_ge2_table=ext_ge2_table,
        ext_ge5_table=ext_ge5_table,
        train_bigram_table=train_bigram_table,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        k_candidates=eff_k_cands,
        sample_temp=float(args.sample_temp),
        top_k=int(args.top_k),
        num_rounds=eff_num_rounds,
        ode_steps_per_round=eff_ode_steps,
        canvas_margin=eff_margin,
        max_canvas_len=eff_eval_max_canvas,
        max_val_ce_canvas_len=eff_train_max_canvas,
        eval_batch_size=eff_eval_bs,
        seed=int(args.seed),
    )

    # ------------------------------------------------------------------
    # Module 2: Retrospective #146 Re-Audit + Fair Temperature Sweep
    # ------------------------------------------------------------------
    reaudit_146 = run_module2_reaudit_146_report(
        ref_146_report_json=eff_ref_146_path,
        ext_ge2_table=ext_ge2_table,
        ext_ge5_table=ext_ge5_table,
        train_bigram_table=train_bigram_table,
    )
    temp_sweep = run_module2_temperature_sweep(
        ladder_broca=ladder_broca,
        length_predictor=left_bundle.get("length_predictor"),
        ckpt_map=ckpt_map,
        val_split=pair_dataset["val"],
        val_gt_cache=gt_cache["val"],
        eval_indices=eval_indices,
        ext_ge2_table=ext_ge2_table,
        ext_ge5_table=ext_ge5_table,
        train_bigram_table=train_bigram_table,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        module1_matrix=module1_res["matrix_3x2"],
        num_rounds=eff_num_rounds,
        ode_steps_per_round=eff_ode_steps,
        canvas_margin=eff_margin,
        max_canvas_len=eff_eval_max_canvas,
        eval_batch_size=eff_eval_bs,
        seed=int(args.seed),
    )

    # ------------------------------------------------------------------
    # Module 3: Positional z-Dependency + Long-Beat Stress + Latency Crossover
    # ------------------------------------------------------------------
    eval_idx_t = torch.tensor(eval_indices, dtype=torch.long)
    val_sp = pair_dataset["val"]

    pos_short_results: Dict[str, Any] = {}
    short_runs: Tuple[Tuple[str, str, str], ...] = (
        ("T2_Arm1_B1@Eval_Arm1", "T2_Arm1_B1", "Eval_Arm1"),
        ("T2_Arm1_B1@Eval_GT", "T2_Arm1_B1", "Eval_GT"),
        ("T2_OracleGT_B1@Eval_GT", "T2_OracleGT_B1", "Eval_GT"),
    )
    try:
        for run_lbl, m_name, c_name in short_runs:
            activate_model_variant(ladder_broca, m_name, ckpt_map)
            if c_name == "Eval_GT":
                zc_w = gt_cache["val"]["z_chunk_gt_wht"][eval_idx_t]
                zc_r = gt_cache["val"]["z_chunk_gt_raw"][eval_idx_t]
            else:
                zc_w = val_sp["z_chunk_arm1_wht"][eval_idx_t]
                zc_r = val_sp["z_chunk_arm1_raw"][eval_idx_t]
            pos_short_results[run_lbl] = evaluate_positional_z_dependency(
                ladder_broca=ladder_broca,
                tgt_ids_cpu=val_sp["tgt_ids"][eval_idx_t],
                valid_len_cpu=val_sp["valid_len"][eval_idx_t],
                z_chunk_true_wht_cpu=zc_w,
                z_chunk_true_raw_cpu=zc_r,
                device=device,
                buckets=SHORT_POS_BUCKETS,
                z_macro_true_wht_cpu=val_sp["z_macro_wht"][eval_idx_t],
                beat_idx_cpu=val_sp["beat_idx"][eval_idx_t],
                ctx_ids_cpu=val_sp["ctx_ids"][eval_idx_t],
                ctx_mask_cpu=val_sp["ctx_mask"][eval_idx_t],
                a_ids_cpu=val_sp["a_ids"][eval_idx_t],
                a_mask_cpu=val_sp["a_mask"][eval_idx_t],
                encoder=encoder,
                canvas_margin=eff_margin,
                max_canvas_len=eff_train_max_canvas,
                pad_id=pad_id,
                batch_size=max(1, eff_eval_bs * 2),
                max_swap_cos=0.55,
                seed=int(args.seed),
            )
            print(
                f"[Diag148:M3:PosShort:{run_lbl}] ΔCE={pos_short_results[run_lbl]['overall_delta_ce']:+.3f} "
                f"Late/Early={pos_short_results[run_lbl]['delta_ce_late_vs_early_ratio']:.2f}x "
                f"Slope={pos_short_results[run_lbl]['delta_ce_slope_per_pos']:+.4f}",
                flush=True,
            )

        # External real long Chinese beats (`L=24..40`, 128 beats)
        long_bundle = encode_external_long_beats(
            long_beats=ext_audit["long_beats"],
            encoder=encoder,
            tokenizer=tokenizer,
            g_mean=g_mean,
            g_std=g_std,
            device=device,
            max_len=40,
            batch_size=32 if is_smoke else 64,
        )
        lp_long_audit = evaluate_unconstrained_length_predictor_on_long_beats(
            length_predictor=left_bundle.get("length_predictor"),
            long_bundle=long_bundle,
            device=device,
        )

        pos_long_results: Dict[str, Any] = {}
        for m_name in ("T2_Arm1_B1", "T2_OracleGT_B1"):
            activate_model_variant(ladder_broca, m_name, ckpt_map)
            pos_long_results[f"{m_name}@ExtLong_GT"] = evaluate_positional_z_dependency(
                ladder_broca=ladder_broca,
                tgt_ids_cpu=long_bundle["tgt_ids"],
                valid_len_cpu=long_bundle["valid_len"],
                z_chunk_true_wht_cpu=long_bundle["z_gt_wht"],
                z_chunk_true_raw_cpu=long_bundle["z_gt_raw"],
                device=device,
                buckets=LONG_POS_BUCKETS,
                z_macro_true_wht_cpu=None,
                beat_idx_cpu=None,
                ctx_ids_cpu=None,
                ctx_mask_cpu=None,
                a_ids_cpu=None,
                a_mask_cpu=None,
                encoder=None,
                canvas_margin=eff_margin,
                max_canvas_len=48,
                pad_id=pad_id,
                batch_size=eff_long_bs * 2,
                max_swap_cos=0.55,
                seed=int(args.seed) + 148,
            )
            r_pl = pos_long_results[f"{m_name}@ExtLong_GT"]
            print(
                f"[Diag148:M3:PosLong:{m_name}] ΔCE={r_pl['overall_delta_ce']:+.3f} "
                f"Late/Early={r_pl['delta_ce_late_vs_early_ratio']:.2f}x "
                f"Slope={r_pl['delta_ce_slope_per_pos']:+.4f}",
                flush=True,
            )

        long_swap_pairs, long_swap_cos = build_cond_swap_pairs(
            z_raw_val=long_bundle["z_gt_raw"],
            max_pairs=min(eff_n_long_swap, max(1, long_bundle["n_rows"])),
            max_pair_cos=0.65,
            seed=int(args.seed) + 14802,
        )
        long_dec_results: Dict[str, Any] = {}
        for m_name in MODEL_NAMES_3X2:
            activate_model_variant(ladder_broca, m_name, ckpt_map)
            long_dec_results[m_name] = evaluate_long_beat_decode_and_half_split_condswap(
                model_name=m_name,
                ladder_broca=ladder_broca,
                length_predictor=left_bundle.get("length_predictor"),
                long_bundle=long_bundle,
                swap_pairs=long_swap_pairs,
                ext_ge2_table=ext_ge2_table,
                ext_ge5_table=ext_ge5_table,
                train_bigram_table=train_bigram_table,
                encoder=encoder,
                tokenizer=tokenizer,
                device=device,
                k_candidates=eff_k_cands,
                sample_temp=float(args.sample_temp),
                top_k=int(args.top_k),
                num_rounds=eff_num_rounds,
                ode_steps_per_round=eff_ode_steps,
                canvas_margin=eff_margin,
                max_canvas_len=48,
                eval_batch_size=eff_long_bs,
                seed=int(args.seed),
            )
    finally:
        ladder_broca.set_arm_mode(None)

    latency_results: Dict[str, Any] = {}
    if not bool(args.skip_latency):
        latency_results = benchmark_latency_and_fwd_crossover(
            ladder_broca=ladder_broca,
            length_predictor=left_bundle.get("length_predictor"),
            ckpt_map=ckpt_map,
            z_pool_wht_cpu=gt_cache["val"]["z_chunk_gt_wht"],
            z_pool_raw_cpu=gt_cache["val"]["z_chunk_gt_raw"],
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            lengths=eff_lat_lengths,
            batch_size=eff_lat_bs,
            n_warmup=eff_lat_warmup,
            n_reps=eff_lat_reps,
            k_modes=eff_lat_k_modes,
            num_rounds=eff_num_rounds,
            ode_steps_per_round=eff_ode_steps,
            canvas_margin=eff_margin,
            seed=int(args.seed),
        )

    final_base_diff = _max_base_param_abs_diff(ladder_broca, base_snap_before)
    if final_base_diff > 0.0:
        raise RuntimeError(
            f"Graveyard #120 violation post-eval: frozen #098 drifted by {final_base_diff}!"
        )

    report: Dict[str, Any] = {
        "meta": {
            "task_id": 148,
            "device": str(device),
            "seed": int(args.seed),
            "smoke": bool(is_smoke),
            "steps": int(eff_steps),
            "batch_size": int(eff_bs),
            "lr": float(args.lr),
            "lora_r": int(eff_lora_r),
            "lora_alpha": float(args.lora_alpha),
            "prefix_dropout_prob": float(args.prefix_dropout_prob),
            "param_counts": param_counts,
            "base_weights_max_abs_diff": float(final_base_diff),
            "ext_bigrams_ge2_count": int(len(ext_ge2_table)),
            "ext_bigrams_ge5_count": int(len(ext_ge5_table)),
            "train_bigrams_count": int(len(train_bigram_table)),
            "n_external_long_beats": int(long_bundle["n_rows"]),
            "long_swap_pair_cos_mean": float(long_swap_cos),
            "z_macro_wht_source": "arm1_macro_identical_across_T2_Arm1_and_T2_OracleGT",
            "total_elapsed_s": float(time.perf_counter() - t_total),
        },
        "gt_cache_meta": gt_cache["meta"],
        "train_t2_oraclegt": train_oracle_summary,
        "module1_noise_vs_capacity": module1_res,
        "module2_unbiased_eval_and_temp_sweep": {
            "reaudit_146": reaudit_146,
            "temperature_sweep": temp_sweep,
        },
        "module3_positional_long_and_latency": {
            "positional_z_dep_short": pos_short_results,
            "positional_z_dep_long": pos_long_results,
            "length_predictor_on_long_beats": lp_long_audit,
            "long_beat_decode_and_half_swap": long_dec_results,
            "latency_crossover": latency_results,
        },
    }

    json_path = os.path.join(args.out_dir, "t2_causal_diagnosis_report.json")
    md_path = os.path.join(args.out_dir, "t2_causal_diagnosis_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_t2_causal_diagnosis_markdown_report(report))
    print(
        f"[Diag148 DONE] Verdict={module1_res['attribution']['verdict']} | "
        f"Wrote {json_path} and {md_path} ({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_t2_causal_diagnosis_probe(args)


if __name__ == "__main__":
    main()
