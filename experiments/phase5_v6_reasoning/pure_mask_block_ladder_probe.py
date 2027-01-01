#!/usr/bin/env python3
"""Pure t=0 Masked Simplex Block-Size Ladder LoRA Probe (Task #146).

0-CU local Apple Silicon MPS / CUDA / CPU controlled 3-arm block-size ladder
comparing **`block_size = 4` (`T0`) vs `block_size = 2` (`T1`) vs `block_size = 1` (`T2`)**
in the **Pure `t = 0` Masked Simplex** regime (ZERO `t_row * gamma` ground-truth answer leak
during training, ZERO 6-step ODE overhead at inference -> 1 single forward pass per wave!)
over **100% frozen `#098` `SimplexFlowBrocaV43`** + frozen `AnchorV4ChunkLengthPredictor`,
trained on the already-cached `17,642` real Arm 1 Chinese micro-beat pairs
(`zh_arm1_lora_pair_cache.pt`).

Compares 4 controlled arms under identical data, steps, optimizer, LR, and Best-of-K reranking:
  - `S0_Frozen098`:
      Untouched `#098` (`set_arm_mode(None)` — bit-exact frozen baseline, 24 fwd passes/beat).
  - `T0_PureMask_B4`:
      `LoRA (r=16, alpha=16.0)` with `block_size = 4` (~3-4 fwd passes/beat, 1 fwd/wave).
  - `T1_PureMask_B2`:
      `LoRA (r=16, alpha=16.0)` with `block_size = 2` (~5-6 fwd passes/beat, 1 fwd/wave).
  - `T2_PureMask_B1`:
      `LoRA (r=16, alpha=16.0)` with `block_size = 1` (~10-12 fwd passes/beat, 1 fwd/wave).

Strict Guardrails (#092, #120, #131, #139, #142):
  - Zero edits to any existing tracked file in `model/`, `training/`, or `experiments/`.
  - Base `#098` weights (`64.5M`) and `length_predictor` remain 100% frozen (`max_abs_diff == 0.0`).
  - Strictly ZERO `t_row * gamma` leak on unlocked slots (`z_t == 0.0`, `t_slot == 0.0`).
  - Preserves `#142`'s `prefix_dropout_prob = 0.25` anti-`#092` obedience guard across all arms.
  - ZERO `.index_copy_`, ZERO `.double()` / `float64`, ZERO coupled `.to(device=..., dtype=...)`,
    ZERO unconditional `non_blocking=True`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import AbstractSet, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from model.pure_mask_block_ladder_lora_v1_task_146 import (
        ARM_BLOCK_SIZES,
        ARM_S0_FROZEN,
        ARM_T0_B4,
        ARM_T1_B2,
        ARM_T2_B1,
        LORA_ADAPTER_ARMS,
        PureMaskBlockLadderBrocaV1,
    )
except ModuleNotFoundError:
    from model.pure_mask_block_ladder_lora_v1 import (
        ARM_BLOCK_SIZES,
        ARM_S0_FROZEN,
        ARM_T0_B4,
        ARM_T1_B2,
        ARM_T2_B1,
        LORA_ADAPTER_ARMS,
        PureMaskBlockLadderBrocaV1,
    )

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import (
    CURATED_SHOWCASE_REFERENCE_ANSWERS,
    ManifoldSnapBank,
    _clean_md_cell,
)
from experiments.phase5_v6_reasoning.callosum_parametric_denoiser_probe import (
    CURATED_ZH_SHOWCASE_PROMPTS,
    load_ref_136_metrics,
    select_pure_zh_cl_prompts,
)
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    build_or_load_callosum_state_cache,
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.nat_commitment_scaffold_probe import (
    audit_spoken_rt_against_train_bank,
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
    build_or_load_zh_arm1_lora_dataset,
)
from model.corpus_callosum_v1 import (
    CorpusCallosumReadoutV1,
    attach_callosum_to_planner_ctx,
)
from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1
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
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    attach_p4_pca_basis_if_present,
)


EVAL_ARM_SPECS: Tuple[Tuple[str, Optional[str]], ...] = (
    ("S0_Frozen098", None),
    ("T0_PureMask_B4", ARM_T0_B4),
    ("T1_PureMask_B2", ARM_T1_B2),
    ("T2_PureMask_B1", ARM_T2_B1),
)


# ---------------------------------------------------------------------------
# Chinese Natural Bigram Reference Table & Compound-Tearing Metric
# ---------------------------------------------------------------------------


def _is_cjk_ideograph(ch: str) -> bool:
    """Return True iff `ch` is a CJK Unified Ideograph (excluding punctuation)."""
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF)


def extract_cjk_bigrams(text: str) -> List[str]:
    """Extract all adjacent CJK-ideograph character bigrams from `text`."""
    s = str(text or "")
    n = len(s)
    if n < 2:
        return []
    out: List[str] = []
    for i in range(n - 1):
        c0, c1 = s[i], s[i + 1]
        if _is_cjk_ideograph(c0) and _is_cjk_ideograph(c1):
            out.append(c0 + c1)
    return out


def build_zh_train_bigram_table(
    train_records: Sequence[Dict[str, Any]],
) -> FrozenSet[str]:
    """Build natural Chinese adjacent CJK bigram reference table strictly from `train_records`."""
    bg_set: set[str] = set()
    for rec in train_records:
        if not isinstance(rec, dict):
            continue
        texts: List[str] = []
        for str_key in ("prompt_text", "ctx_text", "target_text", "answer_text", "think_text"):
            val = rec.get(str_key)
            if isinstance(val, str) and val:
                texts.append(val)
        for list_key in ("prompt_beats", "think_beats", "ans_sents"):
            seq = rec.get(list_key)
            if isinstance(seq, (list, tuple)):
                for item in seq:
                    if isinstance(item, str) and item:
                        texts.append(item)
        for t in texts:
            bg_set.update(extract_cjk_bigrams(t))
    return frozenset(bg_set)


def compute_zh_bigram_hit_rate(
    texts: Union[str, Sequence[str]],
    bigram_table: AbstractSet[str],
) -> float:
    """Compute fraction of adjacent CJK ideograph bigrams in `texts` present in `bigram_table`."""
    seq = [texts] if isinstance(texts, str) else list(texts)
    total = 0
    hits = 0
    for t in seq:
        bgs = extract_cjk_bigrams(t)
        total += len(bgs)
        for bg in bgs:
            if bg in bigram_table:
                hits += 1
    if total <= 0:
        return 0.0
    return float(hits) / float(total)


# ---------------------------------------------------------------------------
# Base Weight Integrity & Optimizer Helpers
# ---------------------------------------------------------------------------


def _snapshot_base_params_cpu(
    ladder_broca: PureMaskBlockLadderBrocaV1,
) -> Dict[str, torch.Tensor]:
    return {
        name: param.detach().float().cpu().clone()
        for name, param in ladder_broca.base_only_parameters()
    }


def _max_base_param_abs_diff(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    ref_snap: Dict[str, torch.Tensor],
) -> float:
    max_diff = 0.0
    for name, param in ladder_broca.base_only_parameters():
        cur = param.detach().float().cpu()
        diff = float((cur - ref_snap[name]).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _build_lora_optimizer(
    params: Sequence[nn.Parameter],
    lr: float,
    weight_decay: float = 1e-2,
) -> torch.optim.Optimizer:
    decay_p: List[nn.Parameter] = []
    no_decay_p: List[nn.Parameter] = []
    for p in params:
        if p.ndim >= 2:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    groups: List[Dict[str, Any]] = []
    if decay_p:
        groups.append({"params": decay_p, "weight_decay": float(weight_decay)})
    if no_decay_p:
        groups.append({"params": no_decay_p, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.98))


# ---------------------------------------------------------------------------
# Step 2: Controlled 3-Arm Pure-t=0 Block-Size Ladder LoRA Training
# ---------------------------------------------------------------------------


def train_three_pure_mask_ladder_arms(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    train_split: Dict[str, Any],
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
    lora_ckpt_dir: str = "checkpoints/pure_mask_ladder_146",
    reuse_lora_ckpts: bool = False,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Train `T0 (b=4)`, `T1 (b=2)`, `T2 (b=1)` independently from identical init & batch sequence."""
    n_train = int(train_split["n_rows"])
    if n_train <= 0:
        raise ValueError("train_split has 0 rows")
    n_steps = max(1, int(steps))
    eff_bs = max(1, min(int(batch_size), n_train))

    # Identical batch index schedule across T0, T1, T2
    sched_gen = torch.Generator(device="cpu")
    sched_gen.manual_seed(int(seed) + 14600)
    step_batch_indices = torch.randint(
        0, n_train, (n_steps, eff_bs), generator=sched_gen, dtype=torch.long
    )

    z_chunk_cpu = train_split["z_chunk_arm1_wht"].float()
    z_macro_cpu = train_split["z_macro_wht"].float()
    beat_idx_cpu = train_split["beat_idx"].long()
    tgt_ids_cpu = train_split["tgt_ids"].long()
    valid_len_cpu = train_split["valid_len"].long()
    ctx_ids_cpu = train_split["ctx_ids"].long()
    ctx_mask_cpu = train_split["ctx_mask"].bool()
    a_ids_cpu = train_split["a_ids"].long()
    a_mask_cpu = train_split["a_mask"].bool()

    encoder.eval()
    os.makedirs(lora_ckpt_dir, exist_ok=True)
    train_summaries: Dict[str, Dict[str, Any]] = {}
    warmup_steps = min(100, max(1, n_steps // 10))
    log_every = max(1, n_steps // 8)

    for arm_mode in LORA_ADAPTER_ARMS:
        block_size = int(ARM_BLOCK_SIZES[arm_mode])
        ckpt_path = os.path.join(lora_ckpt_dir, f"{arm_mode}_lora.pt")
        if bool(reuse_lora_ckpts) and os.path.isfile(ckpt_path):
            loaded_meta = ladder_broca.load_arm_checkpoint(arm_mode, ckpt_path)
            print(
                f"[Probe146:Train] Reused existing {arm_mode} (b={block_size}) checkpoint: {ckpt_path}",
                flush=True,
            )
            train_summaries[arm_mode] = {
                "arm_mode": arm_mode,
                "block_size": block_size,
                "reused_checkpoint": True,
                "ckpt_path": ckpt_path,
                **loaded_meta,
            }
            continue

        t_arm = time.perf_counter()
        params = ladder_broca.trainable_parameters_for_arm(arm_mode)
        n_trainable = sum(p.numel() for p in params)
        if any(p.requires_grad for _, p in ladder_broca.base_only_parameters()):
            raise RuntimeError(f"Graveyard #120 violation: base parameter unfrozen in {arm_mode}!")

        ladder_broca.base.eval()
        optimizer = _build_lora_optimizer(params, lr=float(lr), weight_decay=float(weight_decay))
        set_seed(int(seed) + 14699)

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
                block_size=block_size,
                prefix_dropout_prob=float(prefix_dropout_prob),
                canvas_margin=int(canvas_margin),
                max_canvas_len=int(max_train_canvas_len),
                pad_token_id=int(pad_id),
                stutter_weight=float(stutter_weight),
            )
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"Non-finite loss in {arm_mode} at step {step_i}: {loss.item()}")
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
                    f"[Probe146:Train:{arm_mode}(b={block_size})] step {step_i + 1}/{n_steps} "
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
        summary = {
            "arm_mode": arm_mode,
            "block_size": block_size,
            "reused_checkpoint": False,
            "ckpt_path": ckpt_path,
            "n_trainable_params": int(n_trainable),
            "steps": int(n_steps),
            "batch_size": int(eff_bs),
            "lr": float(lr),
            "loss_init": _safe_mean(loss_hist[:head_w]),
            "loss_final": _safe_mean(loss_hist[-tail_w:]),
            "ce_active_t0_init": _safe_mean(ce_t0_hist[:head_w]),
            "ce_active_t0_final": _safe_mean(ce_t0_hist[-tail_w:]),
            "stutter_final": _safe_mean(stut_hist[-tail_w:]),
            "grad_norm_mean": _safe_mean(grad_hist),
            "elapsed_s": elapsed_arm,
        }
        ladder_broca.save_arm_checkpoint(arm_mode, ckpt_path, extra_meta=summary)
        train_summaries[arm_mode] = summary

    ladder_broca.eval()
    ladder_broca.set_arm_mode(None)
    return train_summaries


# ---------------------------------------------------------------------------
# Step 3A: Full-Val `Val_CE_at_t0` + Held-Out Single-Beat Decode + `CondSwap_WinRate`
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_val_ce_at_t0(
    ladder_broca: PureMaskBlockLadderBrocaV1,
    arm_mode: Optional[str],
    val_split: Dict[str, Any],
    encoder: Any,
    device: torch.device,
    canvas_margin: int = 4,
    max_canvas_len: int = 24,
    pad_id: int = 256,
    eval_batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute true zero-leak `t=0` Val CE across ALL held-out Val beats (`1,934` beats).

    Reports both:
      - `val_ce_t0`: Active-block zero-leak CE at `t=0.0` (clean prefix locked, active block
        unlocked at `z_t = 0.0`, `t_slot = 0.0`) using each arm's `block_size` (`4` for `S0`).
      - `val_ce_fullmask_t0`: Wave-0 full-mask zero-leak CE at `t=0.0` (all valid slots
        unlocked at `z_t = 0.0`, `t_slot = 0.0`) — 100% identical mask across all 4 arms.
    """
    ladder_broca.eval()
    ladder_broca.set_arm_mode(arm_mode)
    eff_bs = int(ARM_BLOCK_SIZES.get(str(arm_mode), 4))

    n_val = int(val_split["n_rows"])
    bs = max(1, int(eval_batch_size))

    z_wht_all = val_split["z_chunk_arm1_wht"].float()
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
            block_size=eff_bs,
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
            block_size=eff_bs,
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
    return {
        "n_val_ce_beats": int(total_rows),
        "val_ce_t0": ce_active_weighted / denom,
        "val_ce_fullmask_t0": ce_full_weighted / denom,
    }


@torch.no_grad()
def evaluate_arm_suite_a(
    arm_label: str,
    arm_mode: Optional[str],
    ladder_broca: PureMaskBlockLadderBrocaV1,
    length_predictor: Optional[Any],
    val_split: Dict[str, Any],
    eval_indices: Sequence[int],
    swap_pairs: Sequence[Tuple[int, int]],
    swap_pair_mean_cos: float,
    zh_bigram_table: AbstractSet[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    k_candidates: int = 4,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    canvas_margin: int = 4,
    max_canvas_len: int = 16,
    max_val_ce_canvas_len: int = 24,
    eval_batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Suite A: Full-Val `Val_CE_t0` + 256-beat coarse decode + 128-pair `CondSwap_WinRate`."""
    t0 = time.perf_counter()
    ladder_broca.eval()
    ladder_broca.set_arm_mode(arm_mode)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

    # 1. True zero-leak Val_CE_at_t0 across ALL held-out Val beats
    ce_res = evaluate_val_ce_at_t0(
        ladder_broca=ladder_broca,
        arm_mode=arm_mode,
        val_split=val_split,
        encoder=encoder,
        device=device,
        canvas_margin=int(canvas_margin),
        max_canvas_len=int(max_val_ce_canvas_len),
        pad_id=pad_id,
        eval_batch_size=max(1, int(eval_batch_size) * 2),
        seed=int(seed),
    )

    z_wht_all = val_split["z_chunk_arm1_wht"].float()
    z_raw_all = val_split["z_chunk_arm1_raw"].float()
    z_mac_all = val_split["z_macro_wht"].float()
    beat_idx_all = val_split["beat_idx"].long()
    tgt_ids_all = val_split["tgt_ids"].long()
    valid_len_all = val_split["valid_len"].long()
    ctx_ids_all = val_split["ctx_ids"].long()
    ctx_mask_all = val_split["ctx_mask"].bool()
    a_ids_all = val_split["a_ids"].long()
    a_mask_all = val_split["a_mask"].bool()

    # 2. Held-Out Val Single-Beat Coarse Decode (`256` beats)
    ladder_broca.reset_forward_pass_stats()
    idx_t = torch.tensor(list(eval_indices), dtype=torch.long)
    n_eval = int(idx_t.numel())
    bs_e = max(1, int(eval_batch_size))

    rt_arm1_vals: List[float] = []
    cos_gt_vals: List[float] = []
    bg_f1_vals: List[float] = []
    non_stut_vals: List[float] = []
    utf8_flags: List[float] = []
    decoded_texts: List[str] = []

    for st in range(0, n_eval, bs_e):
        ed = min(st + bs_e, n_eval)
        sel = idx_t[st:ed]
        loc_n = int(sel.numel())

        max_c = max(1, int(ctx_mask_all[sel].long().sum(dim=1).max().item()))
        max_a = max(1, int(a_mask_all[sel].long().sum(dim=1).max().item()))
        max_t = max(1, int(valid_len_all[sel].max().item()))

        zc_raw_b = z_raw_all[sel].to(device=device)
        zc_wht_b = z_wht_all[sel].to(device=device)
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

        tgt_b = tgt_ids_all[sel, :max_t].to(device=device)
        vlen_b = valid_len_all[sel].to(device=device)
        tgt_mask = (
            torch.arange(tgt_b.size(1), device=device).unsqueeze(0) < vlen_b.unsqueeze(1)
        ).float()
        z_gt_raw = encoder.encode_dual(
            tgt_b, attention_mask=tgt_mask, return_hidden=False
        )["z_god"].float()

        cos_arm1 = F.cosine_similarity(z_gen_raw, zc_raw_b, dim=-1, eps=1e-6).detach().cpu().tolist()
        cos_gt = F.cosine_similarity(z_gen_raw, z_gt_raw, dim=-1, eps=1e-6).detach().cpu().tolist()
        rt_arm1_vals.extend(float(x) for x in cos_arm1)
        cos_gt_vals.extend(float(x) for x in cos_gt)

        gen_ids_cpu = gen_ids.detach().cpu().tolist()
        gen_lens_cpu = gen_lens.detach().cpu().tolist()
        tgt_b_cpu = tgt_b.detach().cpu().tolist()
        vlen_b_cpu = vlen_b.detach().cpu().tolist()

        for r_i in range(loc_n):
            g_txt = str(gen_texts[r_i])
            decoded_texts.append(g_txt)
            ref_txt = _decode_tok_ids(tokenizer, tgt_b_cpu[r_i][: int(vlen_b_cpu[r_i])])
            bg_f1_vals.append(_char_bigram_f1(g_txt, ref_txt))
            non_stut_vals.append(float(non_stutter_rate(g_txt)))
            g_seq = gen_ids_cpu[r_i][: int(gen_lens_cpu[r_i])]
            is_utf8 = ("\ufffd" not in g_txt) and _is_token_seq_strict_utf8(g_seq, pad_id=pad_id)
            utf8_flags.append(1.0 if is_utf8 else 0.0)

    suite_a_fwd_passes = ladder_broca.mean_forward_passes_per_beat()
    zh_bg_hit = compute_zh_bigram_hit_rate(decoded_texts, zh_bigram_table)

    # 3. Anti-#092 `CondSwap_WinRate` (`128` pairs)
    swap_wins: List[float] = []
    swap_cos_zj: List[float] = []
    swap_cos_zi: List[float] = []
    swap_margins: List[float] = []

    n_swaps = len(swap_pairs)
    for st in range(0, n_swaps, bs_e):
        ed = min(st + bs_e, n_swaps)
        batch_pairs = swap_pairs[st:ed]
        idx_i = torch.tensor([p[0] for p in batch_pairs], dtype=torch.long)
        idx_j = torch.tensor([p[1] for p in batch_pairs], dtype=torch.long)
        loc_n = int(idx_i.numel())

        max_c = max(1, int(ctx_mask_all[idx_i].long().sum(dim=1).max().item()))
        max_a = max(1, int(a_mask_all[idx_i].long().sum(dim=1).max().item()))

        c_ids_i = ctx_ids_all[idx_i, :max_c].to(device=device)
        c_msk_i = ctx_mask_all[idx_i, :max_c].to(device=device)
        a_ids_i = a_ids_all[idx_i, :max_a].to(device=device)
        a_msk_i = a_mask_all[idx_i, :max_a].to(device=device)
        b_idx_i = beat_idx_all[idx_i].to(device=device)

        zc_raw_j = z_raw_all[idx_j].to(device=device)
        zc_wht_j = z_wht_all[idx_j].to(device=device)
        zm_wht_j = z_mac_all[idx_j].to(device=device)
        zc_raw_i = z_raw_all[idx_i].to(device=device)
        has_mac_b = torch.ones((loc_n,), device=device, dtype=torch.float32)

        c_tok_i = _safe_encode_tokens(encoder, c_ids_i, c_msk_i)
        a_tok_i = _safe_encode_tokens(encoder, a_ids_i, a_msk_i)

        sw_out = sample_simplex_best_of_k_p1(
            model=ladder_broca,
            length_predictor=length_predictor,
            encoder=encoder,
            tokenizer=tokenizer,
            z_chunk_raw=zc_raw_j,
            z_chunk_wht=zc_wht_j,
            z_macro_wht=zm_wht_j,
            has_macro=has_mac_b,
            beat_idx=b_idx_i,
            ctx_tokens=c_tok_i,
            ctx_mask=c_msk_i,
            a_tokens=a_tok_i,
            a_ids=a_ids_i,
            a_mask=a_msk_i,
            k_candidates=max(1, int(k_candidates)),
            num_rounds=max(1, int(num_rounds)),
            ode_steps_per_round=max(1, int(ode_steps_per_round)),
            use_utf8_viterbi=True,
            canvas_margin=int(canvas_margin),
            max_canvas_len=int(max_canvas_len),
            pad_token_id=pad_id,
            seed=int(seed) + 6200 + st,
        )
        sw_ids = sw_out["gen_ids"]
        sw_lens = sw_out["gen_lens"]
        sw_mask = (
            torch.arange(sw_ids.size(1), device=device).unsqueeze(0) < sw_lens.unsqueeze(1)
        ).float()
        z_sw_gen = encoder.encode_dual(
            sw_ids, attention_mask=sw_mask, return_hidden=False
        )["z_god"].float()

        c_zj = F.cosine_similarity(z_sw_gen, zc_raw_j, dim=-1, eps=1e-6).detach().cpu().tolist()
        c_zi = F.cosine_similarity(z_sw_gen, zc_raw_i, dim=-1, eps=1e-6).detach().cpu().tolist()
        for val_zj, val_zi in zip(c_zj, c_zi):
            fzj, fzi = float(val_zj), float(val_zi)
            swap_cos_zj.append(fzj)
            swap_cos_zi.append(fzi)
            swap_margins.append(fzj - fzi)
            swap_wins.append(1.0 if fzj > fzi else 0.0)

    elapsed_s = float(time.perf_counter() - t0)
    res = {
        "arm": arm_label,
        "n_eval_beats": int(n_eval),
        "n_val_ce_beats": int(ce_res["n_val_ce_beats"]),
        "val_ce_t0": float(ce_res["val_ce_t0"]),
        "val_ce_fullmask_t0": float(ce_res["val_ce_fullmask_t0"]),
        "beat_rt_to_arm1": _safe_mean(rt_arm1_vals),
        "beat_cos_to_gt": _safe_mean(cos_gt_vals),
        "bigram_f1_vs_gt": _safe_mean(bg_f1_vals),
        "zh_bigram_hit_rate": float(zh_bg_hit),
        "non_stutter": _safe_mean(non_stut_vals),
        "utf8_valid_rate": _safe_mean(utf8_flags),
        "n_cond_swap_pairs": int(n_swaps),
        "cond_swap_pair_cos_mean": float(swap_pair_mean_cos),
        "cond_swap_win_rate": _safe_mean(swap_wins),
        "cond_swap_cos_zj_mean": _safe_mean(swap_cos_zj),
        "cond_swap_cos_zi_mean": _safe_mean(swap_cos_zi),
        "cond_swap_margin_mean": _safe_mean(swap_margins),
        "fwd_passes_per_beat": float(suite_a_fwd_passes),
        "elapsed_s": elapsed_s,
    }
    print(
        f"[Probe146:SuiteA:{arm_label}] ValCE_t0={res['val_ce_t0']:.3f} "
        f"(Full={res['val_ce_fullmask_t0']:.3f}) BeatRT={res['beat_rt_to_arm1']:.3f} "
        f"CosGT={res['beat_cos_to_gt']:.3f} BgF1={res['bigram_f1_vs_gt']:.3f} "
        f"ZH_BgHit={_fmt_pct(res['zh_bigram_hit_rate'])} "
        f"CondSwap={_fmt_pct(res['cond_swap_win_rate'])} "
        f"Fwd/Beat={res['fwd_passes_per_beat']:.2f} ({elapsed_s:.1f}s)",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Step 3B: Pure Chinese Full-1024 Multi-Beat Closed-Loop Rollout
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_arm_suite_b_zh_closed_loop(
    arm_label: str,
    arm_mode: Optional[str],
    ladder_broca: PureMaskBlockLadderBrocaV1,
    planner: Phase5V6ReasoningPlanner,
    arm1_micro: CorpusCallosumReadoutV1,
    arm1_macro: CorpusCallosumReadoutV1,
    micro_train_bank: ManifoldSnapBank,
    zh_bigram_table: AbstractSet[str],
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_zh_prompts: Sequence[Dict[str, str]],
    thresholds: Dict[str, float],
    eval_args: argparse.Namespace,
    device: torch.device,
    num_rounds: int = 4,
    k_simplex_candidates: int = 4,
    chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Run Suite B: Pure Chinese Full-1024 Closed-Loop Rollout (`v46_model=None`, `disable_pointer=True`)."""
    t0 = time.perf_counter()
    planner.eval()
    ladder_broca.eval()
    ladder_broca.set_arm_mode(arm_mode)
    ladder_broca.reset_forward_pass_stats()

    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = int(getattr(eval_args, "flow_steps", 8))

    left_bundle_zh: Dict[str, Any] = {
        **left_bundle,
        "broca": ladder_broca,
        "v46_model": None,
    }

    showcase_rows: List[Dict[str, Any]] = []
    sc_spoken_u_rt: List[torch.Tensor] = []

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
    val_spoken_u_rt: List[torch.Tensor] = []
    val_samples: List[Dict[str, Any]] = []
    utf8_ok = 0

    with attach_callosum_to_planner_ctx(
        planner,
        micro_callosum=arm1_micro,
        macro_callosum=arm1_macro,
        disable_pointer=True,
    ):
        # 1. Pure Chinese Curated Showcase (3 prompts)
        sc_prompts = [item["prompt"] for item in CURATED_ZH_SHOWCASE_PROMPTS]
        sc_refs = [
            " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS[item["tag"]]).strip()
            for item in CURATED_ZH_SHOWCASE_PROMPTS
        ]
        sc_roll = planner.rollout_reasoning_closed_loop(
            prompt_texts=sc_prompts,
            left_brain_bundle=left_bundle_zh,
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
            k_simplex_candidates=max(1, int(k_simplex_candidates)),
            num_rounds=max(1, int(num_rounds)),
            ode_steps_per_round=ode_steps,
            flow_steps=flow_steps,
            max_ctx_len=int(eval_args.max_ctx_len),
            max_active_len=int(eval_args.max_active_len),
            deterministic_right_brain=False,
            seed=int(eval_args.seed) + 1111,
            coarse_proj_k=None,
        )
        for trace_u in sc_roll["ans_u_trace"]:
            if trace_u:
                sc_spoken_u_rt.append(torch.stack(trace_u, dim=0))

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
                    "spoken_beats": list(sc_roll["spoken_natural_beats"][idx]),
                    "mean_rt_cos": _safe_mean(rt_vals),
                    "zh_bigram_hit_rate": compute_zh_bigram_hit_rate(nat_txt, zh_bigram_table),
                    "utf8_valid": ("\ufffd" not in nat_txt) and ("\ufffd" not in th_txt),
                    "non_stutter": float(non_stutter_rate(nat_txt)),
                    "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(nat_txt)),
                }
            )

        # 2. Pure Chinese Held-Out Val Closed-Loop Scorecard (`16` ZH prompts)
        for st in range(0, n_p, chunk_bs):
            ed = min(st + chunk_bs, n_p)
            batch_prompts = prompt_strs[st:ed]
            roll = planner.rollout_reasoning_closed_loop(
                prompt_texts=batch_prompts,
                left_brain_bundle=left_bundle_zh,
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
                k_simplex_candidates=max(1, int(k_simplex_candidates)),
                num_rounds=max(1, int(num_rounds)),
                ode_steps_per_round=ode_steps,
                flow_steps=flow_steps,
                max_ctx_len=int(eval_args.max_ctx_len),
                max_active_len=int(eval_args.max_active_len),
                deterministic_right_brain=False,
                seed=int(eval_args.seed) + 2222 + st,
                coarse_proj_k=None,
            )
            traces = roll["beat_traces"]
            for trace_u in roll["ans_u_trace"]:
                if trace_u:
                    val_spoken_u_rt.append(torch.stack(trace_u, dim=0))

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
                            "spoken_beats": list(roll["spoken_natural_beats"][b_loc]),
                            "mean_rt_cos": _safe_mean(b_rt_vals),
                            "zh_bigram_hit_rate": compute_zh_bigram_hit_rate(
                                txt_b, zh_bigram_table
                            ),
                            "non_stutter": float(non_stutter_rate(txt_b)),
                            "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(txt_b)),
                        }
                    )

    cl_fwd_passes = ladder_broca.mean_forward_passes_per_beat()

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
    val_bank_audit = audit_spoken_rt_against_train_bank(
        val_spoken_u_rt, micro_train_bank, chunk_size=int(chunk_size)
    )
    sc_bank_audit = audit_spoken_rt_against_train_bank(
        sc_spoken_u_rt, micro_train_bank, chunk_size=int(chunk_size)
    )

    sc_nat_texts = [r["answer_text"] for r in showcase_rows]
    sc_ent = compute_context_entity_recall(sc_nat_texts, sc_refs, sc_prompts)
    sc_zh_bg_hit = compute_zh_bigram_hit_rate(sc_nat_texts, zh_bigram_table)
    val_zh_bg_hit = compute_zh_bigram_hit_rate(nat_texts, zh_bigram_table)

    sc_metrics: Dict[str, Any] = {
        "n_prompts": len(showcase_rows),
        "mean_rt_cos": _safe_mean([float(r["mean_rt_cos"]) for r in showcase_rows]),
        "zh_bigram_hit_rate": float(sc_zh_bg_hit),
        "entity_recall": float(sc_ent["entity_recall"]),
        "non_stutter": _safe_mean([float(r["non_stutter"]) for r in showcase_rows]),
        "utf8_valid_rate": _safe_mean(
            [1.0 if bool(r["utf8_valid"]) else 0.0 for r in showcase_rows]
        ),
        "distinct_bigram_ratio": _safe_mean(
            [float(r["distinct_bigram_ratio"]) for r in showcase_rows]
        ),
        **sc_bank_audit,
    }

    elapsed_s = float(time.perf_counter() - t0)
    cl_metrics: Dict[str, Any] = {
        "n_prompts": int(n_p),
        "lang_split": "pure_zh",
        "coarse_proj_k": None,
        "num_rounds": int(num_rounds),
        "k_simplex_candidates": int(k_simplex_candidates),
        "mean_rt_cos": _safe_mean(all_rt_cos),
        "gen_vs_gt_zgod_cos": gen_vs_gt_cos,
        "val_closed_loop_sem_r1": float(r1_hits) / float(max(n_p, 1)),
        "entity_recall": float(ent_res["entity_recall"]),
        "zh_bigram_hit_rate": float(val_zh_bg_hit),
        "distinct_bigram_ratio": _safe_mean([_distinct_char_bigram_ratio(t) for t in nat_texts]),
        "non_stutter": _safe_mean([float(non_stutter_rate(t)) for t in nat_texts]),
        "utf8_valid_rate": float(utf8_ok) / float(max(n_p, 1)),
        "runaway_rate": float(sum(1 for s in turn_stopped_all if not s)) / float(max(n_p, 1)),
        "mean_stop_beat": _safe_mean([float(x) for x in stop_beats_all]),
        "copy_prev_trap_cl": _safe_mean(trap_cl_flags),
        "mean_adj_beat_cos_cl": _safe_mean(adj_cos_cl),
        "n_cl_transitions": len(trap_cl_flags),
        "fwd_passes_per_beat": float(cl_fwd_passes),
        "elapsed_s": elapsed_s,
        **val_bank_audit,
    }

    print(
        f"[Probe146:SuiteB:{arm_label}] ValRT={cl_metrics['mean_rt_cos']:.3f} "
        f"ScRT={sc_metrics['mean_rt_cos']:.3f} "
        f"ZH_BgHit={_fmt_pct(cl_metrics['zh_bigram_hit_rate'])} "
        f"SemR@1={_fmt_pct(cl_metrics['val_closed_loop_sem_r1'])} "
        f"EntRec={_fmt_pct(cl_metrics['entity_recall'])} "
        f"NonStut={_fmt_pct(cl_metrics['non_stutter'])} "
        f"TrainVCR={_fmt_pct(cl_metrics['train_bank_vcr'])} "
        f"Fwd/Beat={cl_metrics['fwd_passes_per_beat']:.2f} ({elapsed_s:.1f}s)",
        flush=True,
    )
    return {
        "val_zh_closed_loop": cl_metrics,
        "zh_showcase_metrics": sc_metrics,
        "zh_showcase": showcase_rows,
        "zh_val_samples": val_samples,
        "elapsed_s": elapsed_s,
    }


# ---------------------------------------------------------------------------
# Decision Gates & Markdown Report Generation
# ---------------------------------------------------------------------------


def evaluate_pure_mask_ladder_gates(arms_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate the 3 Hard Gates for `T0_PureMask_B4`, `T1_PureMask_B2`, `T2_PureMask_B1` vs `S0_Frozen098`."""
    by_name = {str(a["arm"]): a for a in arms_results}
    s0_cl = by_name["S0_Frozen098"]["val_zh_closed_loop"]
    s0_sa = by_name["S0_Frozen098"]["suite_a_single_beat"]
    s0_rt = float(s0_cl["mean_rt_cos"])
    s0_bg_cl = float(s0_cl["zh_bigram_hit_rate"])
    s0_bg_sa = float(s0_sa["zh_bigram_hit_rate"])

    per_arm: Dict[str, Any] = {}
    winning_arms: List[str] = []

    for arm_entry in arms_results:
        a_name = str(arm_entry["arm"])
        if a_name == "S0_Frozen098":
            continue
        sa = arm_entry["suite_a_single_beat"]
        cl = arm_entry["val_zh_closed_loop"]

        zh_cl_rt = float(cl["mean_rt_cos"])
        zh_bg_cl = float(cl["zh_bigram_hit_rate"])
        zh_bg_sa = float(sa["zh_bigram_hit_rate"])
        bg_lift_cl = zh_bg_cl - s0_bg_cl
        bg_lift_sa = zh_bg_sa - s0_bg_sa
        non_stut = float(cl["non_stutter"])
        utf8_cl = float(cl["utf8_valid_rate"])
        cond_swap = float(sa["cond_swap_win_rate"])
        train_vcr = float(cl["train_bank_vcr"])

        gate1_pass = bool(
            (bg_lift_cl >= 0.10)
            and (zh_cl_rt >= 0.78)
            and (non_stut >= 0.95)
            and (abs(utf8_cl - 1.0) < 1e-6)
        )
        gate2_pass = bool(cond_swap >= 0.90)
        gate3_pass = bool(train_vcr < 0.05)
        all_pass = bool(gate1_pass and gate2_pass and gate3_pass)

        if all_pass:
            winning_arms.append(a_name)

        per_arm[a_name] = {
            "arm": a_name,
            "gate1_compound_tearing_and_fluency": {
                "pass": gate1_pass,
                "zh_bigram_hit_rate_cl": zh_bg_cl,
                "s0_zh_bigram_hit_rate_cl": s0_bg_cl,
                "zh_bigram_hit_lift_cl": bg_lift_cl,
                "zh_bigram_hit_rate_suite_a": zh_bg_sa,
                "zh_bigram_hit_lift_suite_a": bg_lift_sa,
                "zh_val_cl_rt": zh_cl_rt,
                "s0_rt": s0_rt,
                "lift_vs_s0_rt": zh_cl_rt - s0_rt,
                "non_stutter": non_stut,
                "utf8_valid_rate": utf8_cl,
                "criterion": (
                    "ZH_Bigram_HitRate >= S0 + 0.10 AND ZH_Val_CL_RT >= 0.78 "
                    "AND NonStut >= 0.95 AND UTF8 == 1.0"
                ),
            },
            "gate2_anti_092_obedience": {
                "pass": gate2_pass,
                "cond_swap_win_rate": cond_swap,
                "criterion": "CondSwap_WinRate >= 0.90 (90%)",
            },
            "gate3_true_generativity": {
                "pass": gate3_pass,
                "train_bank_vcr": train_vcr,
                "criterion": "TrainBank_VCR < 0.05 (5%)",
            },
            "all_gates_pass": all_pass,
        }

    if winning_arms:
        decision = "GO_PURE_MASK_LADDER_VALIDATED"
        rationale = (
            f"Pure t=0 Masked Simplex ladder passed all 3 Hard Gates: {winning_arms} "
            f"(S0 baseline: ZH_BgHit={_fmt_pct(s0_bg_cl)}, ZH_Val_CL_RT={s0_rt:.3f})."
        )
    else:
        decision = "NO_GO_PURE_MASK_LADDER_INSUFFICIENT"
        rationale = (
            f"None of T0/T1/T2 cleared all 3 Hard Gates over S0_Frozen098 "
            f"(S0: ZH_BgHit={_fmt_pct(s0_bg_cl)}, ZH_Val_CL_RT={s0_rt:.3f})."
        )

    return {
        "decision": decision,
        "winning_arms": winning_arms,
        "s0_zh_val_cl_rt": s0_rt,
        "s0_zh_bigram_hit_rate_cl": s0_bg_cl,
        "s0_zh_bigram_hit_rate_suite_a": s0_bg_sa,
        "rationale": rationale,
        "per_arm": per_arm,
    }


def format_pure_mask_ladder_markdown_report(report: Dict[str, Any]) -> str:
    """Format full `#146` Pure t=0 Masked Simplex Block-Size Ladder JSON report into Markdown."""
    meta = report.get("meta", {})
    ds_meta = report.get("dataset_meta", {})
    train_info = report.get("train_summaries", {})
    arms = report.get("arms", [])
    gates = report.get("gates", {})
    ref136 = report.get("ref_136")

    gt_sa_bg = float(meta.get("gt_val_beat_zh_bigram_hit_rate", 0.0))
    gt_cl_bg = float(meta.get("gt_val_cl_zh_bigram_hit_rate", 0.0))
    gt_sc_bg = float(meta.get("gt_showcase_zh_bigram_hit_rate", 0.0))
    c1a_sc_bg = meta.get("c1a_136_showcase_zh_bigram_hit_rate")

    lines: List[str] = [
        "# Pure `t = 0` Masked Simplex Block-Size Ladder LoRA Probe (#146)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**LoRA**: `r={meta.get('lora_r', 16)}, alpha={meta.get('lora_alpha', 16.0)}` | "
        f"**Steps/Arm**: `{meta.get('steps', 1600)}` (`bs={meta.get('batch_size', 64)}`, `lr={meta.get('lr', 3e-4)}`) | "
        f"**Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **Frozen `#098` Integrity (`#120`)**: `base_frozen_params={meta.get('param_counts', {}).get('base_frozen_params', 0):,}` | "
        f"`base_weights_max_abs_diff={float(meta.get('base_weights_max_abs_diff', 0.0)):.2e}` (**`0.0` = 100% Frozen**)",
        f"- **Zero-Leak Pure `t=0` Regime**: `z_t = 0.0`, `t_slot = 0.0` on ALL unlocked slots (ZERO `t_row * gamma` leak, ZERO 6-step ODE -> **1 forward pass/wave**) | `prefix_dropout_prob = 0.25`",
        f"- **Disjoint Real Arm 1 Chinese Dataset**: "
        f"`Train={ds_meta.get('n_train_zh_beats', 0):,}` beats (`{ds_meta.get('n_train_turns', 0):,}` turns) | "
        f"`Val={ds_meta.get('n_val_zh_beats', 0):,}` beats (`{ds_meta.get('n_val_turns', 0):,}` turns) | "
        f"**Train CJK Bigram Table**: `{int(meta.get('zh_train_bigram_vocab_size', 0)):,}` bigrams | "
        f"**GT Natural Chinese Ceiling**: ValBeat=`{_fmt_pct(gt_sa_bg)}`, ValCL=`{_fmt_pct(gt_cl_bg)}`, Showcase=`{_fmt_pct(gt_sc_bg)}`",
        "",
        "## 0. Hard Acceptance Gates (`T0_b4` / `T1_b2` / `T2_b1` vs `S0_Frozen098`)",
        "",
        f"- **Decision**: **`{gates.get('decision', 'UNKNOWN')}`**",
        f"- **Rationale**: {gates.get('rationale', '')}",
        "",
        "| Arm | `Gate 1: Tearing & Fluency` | `ZH_BgHit CL (vs S0)` | `ZH Val CL RT` | `NonStut / UTF8` | `Gate 2: Anti-#092 (>=90%)` | `CondSwap_WinRate` | `Gate 3: Generativity (<5%)` | `TrainBank_VCR` | **All Pass** |",
        "|---|:---:|---:|---:|---:|:---:|---:|:---:|---:|:---:|",
    ]

    per_arm_g = gates.get("per_arm", {})
    for a_name in ("T0_PureMask_B4", "T1_PureMask_B2", "T2_PureMask_B1"):
        g = per_arm_g.get(a_name)
        if not g:
            continue
        g1 = g["gate1_compound_tearing_and_fluency"]
        g2 = g["gate2_anti_092_obedience"]
        g3 = g["gate3_true_generativity"]
        lines.append(
            f"| `{a_name}` | **{'PASS' if g1['pass'] else 'FAIL'}** | "
            f"`{_fmt_pct(g1['zh_bigram_hit_rate_cl'])}` (`{g1['zh_bigram_hit_lift_cl']:+.1%}`) | "
            f"`{_fmt_f3(g1['zh_val_cl_rt'])}` | "
            f"`{_fmt_pct(g1['non_stutter'])}` / `{_fmt_pct(g1['utf8_valid_rate'])}` | "
            f"**{'PASS' if g2['pass'] else 'FAIL'}** | `{_fmt_pct(g2['cond_swap_win_rate'])}` | "
            f"**{'PASS' if g3['pass'] else 'FAIL'}** | `{_fmt_pct(g3['train_bank_vcr'])}` | "
            f"**{'YES' if g['all_gates_pass'] else 'NO'}** |"
        )
    lines.append("")

    # Section 1: Metric Suite A
    lines += [
        "## 1. Metric Suite A — Full-Val `Val_CE_t0` + Held-Out Single-Beat Decode + Anti-`#092` `CondSwap_WinRate`",
        "",
        "| Arm | `Val_CE_t0` | `FullMask_CE_t0` | `Beat_RT_to_Arm1` | `Beat_Cos_to_GT` | `BigramF1_vs_GT` | **`ZH_Bigram_HitRate`** | `CondSwap_WinRate` | `FwdPasses/Beat` | `Elapsed_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `GT_Natural_ZH (ceiling)` | - | - | - | `1.000` | `1.000` | **`{_fmt_pct(gt_sa_bg)}`** | - | - | - |",
    ]
    for a in arms:
        sa = a["suite_a_single_beat"]
        lines.append(
            f"| `{a['arm']}` | **`{_fmt_f3(sa['val_ce_t0'])}`** | `{_fmt_f3(sa['val_ce_fullmask_t0'])}` | "
            f"**`{_fmt_f3(sa['beat_rt_to_arm1'])}`** | `{_fmt_f3(sa['beat_cos_to_gt'])}` | "
            f"`{_fmt_f3(sa['bigram_f1_vs_gt'])}` | **`{_fmt_pct(sa['zh_bigram_hit_rate'])}`** | "
            f"**`{_fmt_pct(sa['cond_swap_win_rate'])}`** | `{float(sa['fwd_passes_per_beat']):.2f}` | "
            f"`{float(sa['elapsed_s']):.1f}s` |"
        )
    lines.append("")

    # Section 2: Metric Suite B
    lines += [
        "## 2. Metric Suite B — Pure Chinese Full-1024 Multi-Beat Closed-Loop Rollout (`16` ZH Val + `3` ZH Showcase)",
        "",
        "| Arm | `ZH Val CL RT` | `ZH Showcase RT` | `CL SemR@1` | `EntRec` | **`ZH_Bigram_HitRate`** | `NonStut` | `UTF8` | `CL_Trap` | `DistBigram` | `TrainBank_VCR` | `FwdPasses/Beat` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `GT_Natural_ZH (ceiling)` | - | - | - | - | **`{_fmt_pct(gt_cl_bg)}`** | - | `100.0%` | - | - | - | - |",
    ]
    if isinstance(ref136, dict):
        c1a_ref = ref136.get("C1a_gt_full1024")
        if isinstance(c1a_ref, dict) and c1a_ref.get("val_bilingual_metrics"):
            m = c1a_ref["val_bilingual_metrics"]
            c1a_bg_str = (
                f"**`{_fmt_pct(float(c1a_sc_bg))}`** (Sc)"
                if c1a_sc_bg is not None
                else "-"
            )
            lines.append(
                f"| `C1a_gt_full1024 (#136 ref)` | `{_fmt_f3(m['mean_rt_cos'])}` (Bil) | "
                f"`{_fmt_f3(c1a_ref['zh_showcase_mean_rt_cos'])}` | `{_fmt_pct(m['val_closed_loop_sem_r1'])}` | "
                f"`{_fmt_pct(m['entity_recall'])}` | {c1a_bg_str} | "
                f"`{_fmt_pct(c1a_ref['zh_showcase_non_stutter'])}` | `{_fmt_pct(m['utf8_valid_rate'])}` | "
                f"- | `{_fmt_f3(m['distinct_bigram_ratio'])}` | - | `24.00` |"
            )

    for a in arms:
        cl = a["val_zh_closed_loop"]
        sc_m = a["zh_showcase_metrics"]
        lines.append(
            f"| `{a['arm']}` | **`{_fmt_f3(cl['mean_rt_cos'])}`** | `{_fmt_f3(sc_m['mean_rt_cos'])}` | "
            f"**`{_fmt_pct(cl['val_closed_loop_sem_r1'])}`** | `{_fmt_pct(cl['entity_recall'])}` | "
            f"**`{_fmt_pct(cl['zh_bigram_hit_rate'])}`** | `{_fmt_pct(cl['non_stutter'])}` | "
            f"`{_fmt_pct(cl['utf8_valid_rate'])}` | `{_fmt_pct(cl['copy_prev_trap_cl'])}` | "
            f"`{_fmt_f3(cl['distinct_bigram_ratio'])}` | **`{_fmt_pct(cl['train_bank_vcr'])}`** | "
            f"`{float(cl['fwd_passes_per_beat']):.2f}` |"
        )
    lines.append("")

    # Section 3: LoRA Training Telemetry
    if train_info:
        lines += [
            "## 3. Controlled 3-Arm Pure `t=0` Block-Size Ladder LoRA Training Telemetry",
            "",
            "| Adapter Mode | `block_size` | `Params` | `Steps` | `Loss_Init -> Final` | `CE_Active_t0_Init -> Final` | `Stutter_Final` | `Reused` | `Elapsed_s` |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|---:|",
        ]
        for arm_m in LORA_ADAPTER_ARMS:
            ts = train_info.get(arm_m)
            if not ts:
                continue
            lines.append(
                f"| `{arm_m}` | `{int(ts.get('block_size', ARM_BLOCK_SIZES[arm_m]))}` | "
                f"`{int(ts.get('n_trainable_params', 0)):,}` | `{int(ts.get('steps', 0))}` | "
                f"`{_fmt_f3(float(ts.get('loss_init', 0.0)))}` -> `{_fmt_f3(float(ts.get('loss_final', 0.0)))}` | "
                f"`{_fmt_f3(float(ts.get('ce_active_t0_init', 0.0)))}` -> `{_fmt_f3(float(ts.get('ce_active_t0_final', 0.0)))}` | "
                f"`{_fmt_f3(float(ts.get('stutter_final', 0.0)))}` | "
                f"`{'Y' if ts.get('reused_checkpoint') else 'N'}` | "
                f"`{float(ts.get('elapsed_s', 0.0)):.1f}s` |"
            )
        lines.append("")

    # Section 4: Verbatim Side-by-Side Chinese Showcase Outputs
    if arms and arms[0].get("zh_showcase"):
        lines += [
            "## 4. Verbatim Side-by-Side Chinese Showcase Outputs (`S0` vs `T0_b4` vs `T1_b2` vs `T2_b1`)",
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
            lines.append("| Arm | `RT` | `ZH_BgHit` | `NonStut` | Decoded Chinese Output |")
            lines.append("|---|---:|---:|---:|---|")
            if isinstance(ref136, dict):
                r_tag = ref136.get("C1a_gt_full1024", {}).get("zh_showcase_by_tag", {}).get(tag)
                if isinstance(r_tag, dict):
                    c1a_ans = str(r_tag.get("answer_text", ""))
                    c1a_row_bg = r_tag.get("zh_bigram_hit_rate")
                    c1a_bg_cell = (
                        f"`{_fmt_pct(float(c1a_row_bg))}`"
                        if c1a_row_bg is not None
                        else "-"
                    )
                    lines.append(
                        f"| `C1a_gt_full1024 (#136)` | `{float(r_tag['mean_rt_cos']):.3f}` | "
                        f"{c1a_bg_cell} | `{_fmt_pct(float(r_tag['non_stutter']))}` | "
                        f"`{_clean_md_cell(c1a_ans)}` |"
                    )
            for a in arms:
                r = a["zh_showcase"][idx]
                lines.append(
                    f"| `{a['arm']}` | `{r['mean_rt_cos']:.3f}` | "
                    f"`{_fmt_pct(float(r.get('zh_bigram_hit_rate', 0.0)))}` | "
                    f"`{_fmt_pct(r['non_stutter'])}` | "
                    f"`{_clean_md_cell(r['answer_text'])}` |"
                )
            lines.append("")

    # Section 5: Verbatim Side-by-Side First 4 Held-Out Chinese Val Outputs
    if arms and arms[0].get("zh_val_samples"):
        lines += [
            "## 5. Verbatim Side-by-Side Held-Out Chinese Val Outputs (First 4 ZH Val Prompts)",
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
            lines.append("| Arm | `RT` | `ZH_BgHit` | `NonStut` | Decoded Chinese Output |")
            lines.append("|---|---:|---:|---:|---|")
            for a in arms:
                if idx < len(a.get("zh_val_samples", [])):
                    r = a["zh_val_samples"][idx]
                    lines.append(
                        f"| `{a['arm']}` | `{r['mean_rt_cos']:.3f}` | "
                        f"`{_fmt_pct(float(r.get('zh_bigram_hit_rate', 0.0)))}` | "
                        f"`{_fmt_pct(r['non_stutter'])}` | "
                        f"`{_clean_md_cell(r['answer_text'])}` |"
                    )
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & Main End-to-End Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pure t=0 Masked Simplex Block-Size Ladder LoRA Probe (#146)"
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
        "--pca_basis",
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
        "--pair_cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/zh_arm1_lora_pair_cache.pt",
    )
    p.add_argument(
        "--lora_ckpt_dir",
        type=str,
        default="checkpoints/pure_mask_ladder_146",
    )
    p.add_argument(
        "--ref_136_report_json",
        type=str,
        default="experiments/phase5_v6_reasoning/results/callosum_manifold_snap_136/callosum_manifold_snap_report.json",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/pure_mask_ladder_146",
    )

    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--prefix_dropout_prob", type=float, default=0.25)
    p.add_argument("--stutter_weight", type=float, default=2.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--sample_temp", type=float, default=0.55)
    p.add_argument("--top_k", type=int, default=12)
    p.add_argument("--reuse_lora_ckpts", action="store_true")
    p.add_argument("--rebuild_pair_cache", action="store_true")

    p.add_argument("--n_val_turns", type=int, default=400)
    p.add_argument("--n_cl_prompts", type=int, default=16)
    p.add_argument("--n_val_beat_eval", type=int, default=256)
    p.add_argument("--n_cond_swap_pairs", type=int, default=128)
    p.add_argument("--extract_batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--cl_batch_size", type=int, default=8)
    p.add_argument("--chunk_size", type=int, default=16384)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--k_simplex_candidates", type=int, default=4)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic_tiny", action="store_true")
    return p


def run_pure_mask_block_ladder_probe(
    args: argparse.Namespace,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the full `#146` 3-arm Pure t=0 Block-Size Ladder probe and write reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    device = torch.device("cpu") if args.synthetic_tiny else resolve_s0_device(args.device)
    use_bf16 = bool(device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

    print(
        f"[Probe146] device={device} synthetic_tiny={args.synthetic_tiny} "
        f"steps={args.steps} bs={args.batch_size} lr={args.lr} "
        f"lora_r={args.lora_r} lora_alpha={args.lora_alpha} "
        f"sample_temp={args.sample_temp} top_k={args.top_k} seed={args.seed}",
        flush=True,
    )

    if args.synthetic_tiny:
        syn = (
            env_override
            if env_override is not None
            else _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=int(args.seed))
        )
        encoder = syn["encoder"]
        planner: Phase5V6ReasoningPlanner = syn["planner"]
        left_bundle = syn["left_bundle"]
        records = syn["records"]
        thresholds = syn["thresholds"]

        eff_n_val = min(int(args.n_val_turns), 6)
        eff_n_cl = min(int(args.n_cl_prompts), 4)
        eff_extract_bs = 4
        eff_flow_steps = min(int(args.flow_steps), 2)
        eff_cl_bs = 4
        eff_k_cands = 1
        eff_num_rounds = 1
        eff_lora_r = min(int(args.lora_r), 4)
        eff_pair_cache_path = ""

        state_cache = build_or_load_callosum_state_cache(
            cache_path="",
            records=records,
            planner=planner,
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            n_val_turns=eff_n_val,
            n_cl_prompts=eff_n_cl,
            extract_batch_size=eff_extract_bs,
            use_bf16=False,
            seed=int(args.seed),
            rebuild=True,
        )
        train_recs, val_recs = split_train_val_records(
            records, n_val_turns=eff_n_val, seed=int(args.seed)
        )
        val_zh_prompts = select_pure_zh_cl_prompts(
            val_recs, n_prompts=eff_n_cl, seed=int(args.seed)
        )
        arm1_micro = (
            CorpusCallosumReadoutV1(
                mode="full_u_indep4",
                d_z=int(planner.d_z),
                cond_dim=int(planner.cond_dim),
                hidden_dim=int(planner.cond_dim),
                principal_rank=int(planner.principal_rank),
                num_modes=int(planner.num_modes),
                num_layers=1,
                train_ode_steps=2,
            )
            .to(device=device)
            .eval()
        )
        arm1_macro = (
            CorpusCallosumReadoutV1(
                mode="full_u_indep4",
                d_z=int(planner.d_z),
                cond_dim=int(planner.cond_dim),
                hidden_dim=int(planner.cond_dim),
                principal_rank=int(planner.principal_rank),
                num_modes=int(planner.num_modes),
                num_layers=1,
                train_ode_steps=2,
            )
            .to(device=device)
            .eval()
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

        v6_bundle = load_phase5_v6_planner(args.v6_ckpt, device=device)
        planner = v6_bundle["planner"]
        thresholds = {
            "need_think_threshold": float(v6_bundle["need_think_threshold"]),
            "think_stop_threshold": float(v6_bundle["think_stop_threshold"]),
            "beat_stop_threshold": float(v6_bundle["beat_stop_threshold"]),
            "turn_stop_threshold": float(v6_bundle["turn_stop_threshold"]),
        }

        d_z_w = int(planner.whitener.d_z)
        planner.whitener.g_mean.copy_(
            left_bundle["stats"]["g_mean"].detach().cpu().float().reshape(d_z_w).to(device=device)
        )
        planner.whitener.g_std.copy_(
            left_bundle["stats"]["g_std"].detach().cpu().float().reshape(d_z_w).to(device=device)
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

        if not os.path.isfile(args.data_path):
            raise FileNotFoundError(f"CoT dataset JSONL not found: {args.data_path}")
        if not os.path.isfile(args.cache_path):
            raise FileNotFoundError(f"Cached #135 Right-Brain states not found: {args.cache_path}")

        eff_n_val = int(args.n_val_turns)
        eff_n_cl = int(args.n_cl_prompts)
        eff_extract_bs = int(args.extract_batch_size)
        eff_flow_steps = int(args.flow_steps)
        eff_cl_bs = int(args.cl_batch_size)
        eff_k_cands = int(args.k_simplex_candidates)
        eff_num_rounds = int(args.num_rounds)
        eff_lora_r = int(args.lora_r)
        eff_pair_cache_path = str(args.pair_cache_path)

        records = load_cot_jsonl_records(args.data_path)
        state_cache = build_or_load_callosum_state_cache(
            cache_path=args.cache_path,
            records=records,
            planner=planner,
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            n_val_turns=eff_n_val,
            n_cl_prompts=eff_n_cl,
            extract_batch_size=eff_extract_bs,
            use_bf16=use_bf16,
            seed=int(args.seed),
            rebuild=False,
        )
        train_recs, val_recs = split_train_val_records(
            records, n_val_turns=eff_n_val, seed=int(args.seed)
        )
        val_zh_prompts = select_pure_zh_cl_prompts(
            val_recs, n_prompts=eff_n_cl, seed=int(args.seed)
        )
        arm1_micro = CorpusCallosumReadoutV1.load_checkpoint(
            args.arm1_micro_ckpt, device=device
        ).eval()
        arm1_macro = CorpusCallosumReadoutV1.load_checkpoint(
            args.arm1_macro_ckpt, device=device
        ).eval()
        ref_136 = load_ref_136_metrics(args.ref_136_report_json)

    # Freeze Right Brain, Callosum heads, and P1 encoder permanently
    encoder.eval()
    planner.eval()
    for mod_frz in (encoder, planner, arm1_micro, arm1_macro):
        for p in mod_frz.parameters():
            p.requires_grad_(False)

    # Build Chinese natural bigram reference table strictly from Train split (`3,600` Train turns)
    zh_bigram_table = build_zh_train_bigram_table(train_recs)
    print(
        f"[Probe146:BigramTable] Built natural Chinese CJK bigram table from {len(train_recs)} "
        f"Train turns: {len(zh_bigram_table):,} unique CJK bigrams",
        flush=True,
    )

    # Annotate #136 C1a showcase answers with ZH_Bigram_HitRate if available
    c1a_136_sc_bg: Optional[float] = None
    if isinstance(ref_136, dict):
        c1a_by_tag = ref_136.get("C1a_gt_full1024", {}).get("zh_showcase_by_tag", {})
        if isinstance(c1a_by_tag, dict) and c1a_by_tag:
            c1a_texts: List[str] = []
            for _tag, row_d in c1a_by_tag.items():
                if isinstance(row_d, dict) and row_d.get("answer_text"):
                    ans_s = str(row_d["answer_text"])
                    row_d["zh_bigram_hit_rate"] = compute_zh_bigram_hit_rate(ans_s, zh_bigram_table)
                    c1a_texts.append(ans_s)
            if c1a_texts:
                c1a_136_sc_bg = compute_zh_bigram_hit_rate(c1a_texts, zh_bigram_table)

    # ------------------------------------------------------------------
    # Step 1: Load Cached REAL Arm 1 Chinese Paired Dataset (`17,642` train / `1,934` val)
    # ------------------------------------------------------------------
    pair_dataset = build_or_load_zh_arm1_lora_dataset(
        pair_cache_path=eff_pair_cache_path,
        train_records=train_recs,
        val_records=val_recs,
        state_cache=state_cache,
        planner=planner,
        arm1_micro=arm1_micro,
        arm1_macro=arm1_macro,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        extract_batch_size=eff_extract_bs,
        arm1_batch_size=32 if args.synthetic_tiny else 256,
        flow_steps=eff_flow_steps,
        max_tgt_len=20,
        max_ctx_len=48,
        max_active_len=64,
        cjk_threshold=0.25,
        seed=int(args.seed),
        rebuild=bool(args.rebuild_pair_cache),
    )

    # Wrap frozen `#098` in `PureMaskBlockLadderBrocaV1` & snapshot base weights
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
    eff_train_max_canvas = max(eff_eval_max_canvas, 12 if args.synthetic_tiny else 24)
    eff_ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))

    # ------------------------------------------------------------------
    # Step 2: Controlled 3-Arm Pure-t=0 Block-Size Ladder Training (`T0`, `T1`, `T2`)
    # ------------------------------------------------------------------
    train_summaries = train_three_pure_mask_ladder_arms(
        ladder_broca=ladder_broca,
        train_split=pair_dataset["train"],
        encoder=encoder,
        device=device,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        prefix_dropout_prob=float(args.prefix_dropout_prob),
        stutter_weight=float(args.stutter_weight),
        canvas_margin=eff_margin,
        max_train_canvas_len=eff_train_max_canvas,
        pad_id=pad_id,
        lora_ckpt_dir=str(args.lora_ckpt_dir),
        reuse_lora_ckpts=bool(args.reuse_lora_ckpts),
        seed=int(args.seed),
    )

    base_max_diff = _max_base_param_abs_diff(ladder_broca, base_snap_before)
    if base_max_diff > 0.0:
        raise RuntimeError(
            f"Graveyard #120 violation: frozen #098 base weights drifted by {base_max_diff}!"
        )

    # ------------------------------------------------------------------
    # Step 3: Comprehensive 4-Way Evaluation (`S0`, `T0`, `T1`, `T2`)
    # ------------------------------------------------------------------
    u_train_micro_cpu = state_cache["train"]["micro"]["u_gt"].detach().cpu().float()
    micro_train_bank = ManifoldSnapBank(
        u_bank_full=u_train_micro_cpu,
        principal_basis=planner.whitener.principal_basis.detach().cpu().float(),
        device=device,
    )

    n_val_zh = int(pair_dataset["val"]["n_rows"])
    n_beat_eval = min(max(1, int(args.n_val_beat_eval)), n_val_zh)
    eval_rng = random.Random(int(args.seed) + 555)
    all_val_idxs = list(range(n_val_zh))
    eval_rng.shuffle(all_val_idxs)
    eval_indices = sorted(all_val_idxs[:n_beat_eval])

    # Measure GT natural-Chinese ceilings for ZH_Bigram_HitRate
    val_tgt_ids_cpu = pair_dataset["val"]["tgt_ids"].long().cpu().tolist()
    val_vlen_cpu = pair_dataset["val"]["valid_len"].long().cpu().tolist()
    gt_eval_beat_texts = [
        _decode_tok_ids(tokenizer, val_tgt_ids_cpu[idx][: int(val_vlen_cpu[idx])])
        for idx in eval_indices
    ]
    gt_val_beat_bg_hit = compute_zh_bigram_hit_rate(gt_eval_beat_texts, zh_bigram_table)
    gt_val_cl_bg_hit = compute_zh_bigram_hit_rate(
        [p["target_text"] for p in val_zh_prompts], zh_bigram_table
    )
    gt_sc_bg_hit = compute_zh_bigram_hit_rate(
        [
            " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS[item["tag"]]).strip()
            for item in CURATED_ZH_SHOWCASE_PROMPTS
        ],
        zh_bigram_table,
    )

    swap_pairs, swap_pair_mean_cos = build_cond_swap_pairs(
        z_raw_val=pair_dataset["val"]["z_chunk_arm1_raw"],
        max_pairs=min(int(args.n_cond_swap_pairs), max(1, n_val_zh * 2)),
        max_pair_cos=0.70,
        seed=int(args.seed),
    )

    use_bil = bool(planner.use_bilingual_chunker)
    eval_args = argparse.Namespace(
        seed=int(args.seed),
        bf16=use_bf16,
        cl_batch_size=eff_cl_bs,
        flow_steps=eff_flow_steps,
        max_think_beats=min(2, int(planner.max_think_beats))
        if args.synthetic_tiny
        else max(8, int(planner.max_think_beats)),
        max_sentences=2 if args.synthetic_tiny else 4,
        max_beats_per_sent=3 if args.synthetic_tiny else 8,
        max_sent_chars=64 if args.synthetic_tiny else (120 if use_bil else 88),
        max_ctx_len=48 if args.synthetic_tiny else 96,
        max_active_len=96 if args.synthetic_tiny else 192,
    )

    arms_results: List[Dict[str, Any]] = []
    try:
        for arm_label, arm_mode in EVAL_ARM_SPECS:
            t_a = time.perf_counter()
            suite_a = evaluate_arm_suite_a(
                arm_label=arm_label,
                arm_mode=arm_mode,
                ladder_broca=ladder_broca,
                length_predictor=left_bundle.get("length_predictor"),
                val_split=pair_dataset["val"],
                eval_indices=eval_indices,
                swap_pairs=swap_pairs,
                swap_pair_mean_cos=swap_pair_mean_cos,
                zh_bigram_table=zh_bigram_table,
                encoder=encoder,
                tokenizer=tokenizer,
                device=device,
                k_candidates=eff_k_cands,
                num_rounds=eff_num_rounds,
                ode_steps_per_round=eff_ode_steps,
                canvas_margin=eff_margin,
                max_canvas_len=eff_eval_max_canvas,
                max_val_ce_canvas_len=eff_train_max_canvas,
                eval_batch_size=8 if args.synthetic_tiny else int(args.eval_batch_size),
                seed=int(args.seed),
            )
            suite_b = evaluate_arm_suite_b_zh_closed_loop(
                arm_label=arm_label,
                arm_mode=arm_mode,
                ladder_broca=ladder_broca,
                planner=planner,
                arm1_micro=arm1_micro,
                arm1_macro=arm1_macro,
                micro_train_bank=micro_train_bank,
                zh_bigram_table=zh_bigram_table,
                left_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                val_zh_prompts=val_zh_prompts,
                thresholds=thresholds,
                eval_args=eval_args,
                device=device,
                num_rounds=eff_num_rounds,
                k_simplex_candidates=eff_k_cands,
                chunk_size=int(args.chunk_size),
            )
            arms_results.append(
                {
                    "arm": arm_label,
                    "arm_mode": ARM_S0_FROZEN if arm_mode is None else arm_mode,
                    "block_size": (
                        None if arm_mode is None else int(ARM_BLOCK_SIZES[arm_mode])
                    ),
                    "suite_a_single_beat": suite_a,
                    "val_zh_closed_loop": suite_b["val_zh_closed_loop"],
                    "zh_showcase_metrics": suite_b["zh_showcase_metrics"],
                    "zh_showcase": suite_b["zh_showcase"],
                    "zh_val_samples": suite_b["zh_val_samples"],
                    "total_eval_elapsed_s": float(time.perf_counter() - t_a),
                }
            )
    finally:
        ladder_broca.set_arm_mode(None)

    gates = evaluate_pure_mask_ladder_gates(arms_results)
    report: Dict[str, Any] = {
        "meta": {
            "task_id": 146,
            "device": str(device),
            "seed": int(args.seed),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "prefix_dropout_prob": float(args.prefix_dropout_prob),
            "lora_r": int(eff_lora_r),
            "lora_alpha": float(args.lora_alpha),
            "sample_temp": float(args.sample_temp),
            "top_k": int(args.top_k),
            "k_simplex_candidates": int(eff_k_cands),
            "num_rounds": int(eff_num_rounds),
            "ode_steps_per_round": int(eff_ode_steps),
            "flow_steps": int(eff_flow_steps),
            "synthetic_tiny": bool(args.synthetic_tiny),
            "reuse_lora_ckpts": bool(args.reuse_lora_ckpts),
            "param_counts": param_counts,
            "base_weights_max_abs_diff": float(base_max_diff),
            "zh_train_bigram_vocab_size": int(len(zh_bigram_table)),
            "gt_val_beat_zh_bigram_hit_rate": float(gt_val_beat_bg_hit),
            "gt_val_cl_zh_bigram_hit_rate": float(gt_val_cl_bg_hit),
            "gt_showcase_zh_bigram_hit_rate": float(gt_sc_bg_hit),
            "c1a_136_showcase_zh_bigram_hit_rate": c1a_136_sc_bg,
            "n_zh_val_cl_prompts": len(val_zh_prompts),
            "n_zh_showcase_prompts": len(CURATED_ZH_SHOWCASE_PROMPTS),
            "total_elapsed_s": float(time.perf_counter() - t_total),
        },
        "dataset_meta": pair_dataset["meta"],
        "train_summaries": train_summaries,
        "ref_136": ref_136,
        "arms": arms_results,
        "gates": gates,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "pure_mask_ladder_report.json")
    md_path = os.path.join(args.out_dir, "pure_mask_ladder_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_pure_mask_ladder_markdown_report(report))
    print(
        f"[Probe146 DONE] Decision={gates['decision']} | Wrote {json_path} and {md_path} "
        f"({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_pure_mask_block_ladder_probe(args)


if __name__ == "__main__":
    main()
