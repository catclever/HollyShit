#!/usr/bin/env python3
"""Unfrozen Phase 5 v6.3 3-Beat On-Policy Self-Rollout Probe (Task #155).

Controlled single-variable experiment testing whether unfreezing `Phase 5 v6.3`
(`GatedDeltaNet` + native flow heads, ZERO architectural edits) and fine-tuning
with **3-beat contiguous on-policy self-rollout BPTT** (`Arm_Rollout_3Beat`) cures
the closed-loop wrong-topic drift exposed in Task #150 (`SemR@1 = 31.2%` vs dumb
`Ref_B1a_PromptSim_1NN = 45.3%`), compared head-to-head against:
  - `Ref_B1a_PromptSim_1NN` (zero-learning prompt-similarity 1-NN benchmark)
  - `Arm_Frozen_v63` (untouched `step_010000` checkpoint)
  - `Arm_TF_1Step` (unfrozen 1-step teacher-forcing fine-tune control, identical
    seed, data, batch schedule, LR, and optimizer)
  - `Arm_Rollout_3Beat` (unfrozen 3-beat contiguous on-policy self-rollout treatment)

Strict Guardrails (#120, #131, #139, #148, #150):
  - ZERO edits to `model/phase5_v6_reasoning_deltanet.py` or any existing tracked file.
  - ZERO new heads, prompt cross-attention layers, K=4 WTA modules, or external critics.
  - `whitener` buffers remain 100% frozen (`whitener_max_abs_diff == 0.0`).
  - `Frozen_v63` baseline clone remains 100% untouched (`frozen_max_abs_diff == 0.0`).
  - `#098` base weights inside `T2_OracleGT_B1` Left Brain remain 100% frozen
    (`left_brain_base_max_abs_diff == 0.0`).
  - MPS / Graveyard #139 safety: ZERO `.double()`, ZERO `torch.float64`, ZERO `.index_copy_`,
    ZERO coupled `.to(device=..., dtype=...)`, ZERO unconditional `non_blocking=True`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import (
    CURATED_SHOWCASE_REFERENCE_ANSWERS,
    ManifoldSnapBank,
    _clean_md_cell,
)
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    _collate_cot_records_batch,
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
    _max_base_param_abs_diff,
    _snapshot_base_params_cpu,
)
from experiments.phase5_v6_reasoning.right_brain_dumb_baseline_audit_probe import (
    bootstrap_ci,
    paired_bootstrap_delta,
    reconstruct_split_metadata,
)
from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _safe_mean,
    assert_encoded_batch_healthy,
    resolve_s0_device,
)
from experiments.phase5_v6_reasoning.same_turn_discrete_readout_probe import (
    compute_weights_max_abs_diff,
    evaluate_closed_loop_rows,
    precompute_prompt_prefills_cpu,
    run_b1a_or_b2a_items,
    select_val64_prompts,
    snapshot_model_weights,
)
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
    SoftTurnSpokenSubspaceDeflatorV6,
    _balanced_bce_with_logits,
    _fp32_guard,
    build_clause_intact_knowledge_pool,
    load_frozen_simplex_broca_v43,
    load_phase5_v6_planner,
)
from model.pure_mask_block_ladder_lora_v1 import (
    ARM_T2_B1,
    PureMaskBlockLadderBrocaV1,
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
from training.train_phase5_v6_reasoning_cuda import (
    CURATED_BILINGUAL_SHOWCASE_PROMPTS,
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    encode_reasoning_batch,
)


# ---------------------------------------------------------------------------
# Constants: Fixed Arms & 4 Fixed Chinese Showcase Prompts
# ---------------------------------------------------------------------------

ARM_NAMES_ALL: Tuple[str, ...] = (
    "Ref_B1a_PromptSim_1NN",
    "Arm_Frozen_v63",
    "Arm_TF_1Step",
    "Arm_Rollout_3Beat",
)

NEURAL_ARM_NAMES: Tuple[str, ...] = (
    "Arm_Frozen_v63",
    "Arm_TF_1Step",
    "Arm_Rollout_3Beat",
)

PAIRED_COMPARISON_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("Arm_Rollout_3Beat_minus_Ref_B1a", "Arm_Rollout_3Beat", "Ref_B1a_PromptSim_1NN"),
    ("Arm_Rollout_3Beat_minus_Arm_Frozen_v63", "Arm_Rollout_3Beat", "Arm_Frozen_v63"),
    ("Arm_Rollout_3Beat_minus_Arm_TF_1Step", "Arm_Rollout_3Beat", "Arm_TF_1Step"),
    ("Arm_TF_1Step_minus_Arm_Frozen_v63", "Arm_TF_1Step", "Arm_Frozen_v63"),
    ("Arm_TF_1Step_minus_Ref_B1a", "Arm_TF_1Step", "Ref_B1a_PromptSim_1NN"),
    ("Arm_Frozen_v63_minus_Ref_B1a", "Arm_Frozen_v63", "Ref_B1a_PromptSim_1NN"),
)

FIXED_ZH_SHOWCASE_FALLBACKS: Tuple[Dict[str, str], ...] = (
    {
        "tag": "zh_hollywood_editing",
        "title": "好莱坞剪辑权",
        "match_substr": "好莱坞",
        "prompt": "在好莱坞，如果导演不具备影片的剪辑控制权，如何保障电影的艺术一致性呢？例如，詹姆斯·卡梅隆坚持亲自参与剪辑，但很多导演却无法这样做。",
        "gt_text": "在好莱坞工业化体系中，导演失去最终剪辑权的现象确实普遍存在，但电影的艺术一致性往往通过多维度的协作机制得以保障。",
    },
    {
        "tag": "zh_tcm_hematuria",
        "title": "中医血尿",
        "match_substr": "肉眼血尿",
        "prompt": "根据患者症状：肉眼血尿、尿频、尿急、尿痛及尿常规检查结果红细胞满视野，肾B超无异常，以及舌象和脉象特点，请问该患者的首选用药是什么？",
        "gt_text": "根据患者的症状表现：肉眼血尿、尿频、尿急、尿痛，尿常规红细胞满视野，肾B超无异常，多属下尿路湿热下注，常用清热利湿方剂如八正散。",
    },
    {
        "tag": "zh_direct_qa",
        "title": "哈希表",
        "match_substr": "哈希表",
        "prompt": "什么是哈希表？请简要说明它的平均查找时间复杂度。",
        "gt_text": " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_direct_qa"]).strip(),
    },
    {
        "tag": "zh_logic_math",
        "title": "48吨水池",
        "match_substr": "48吨",
        "prompt": "一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？",
        "gt_text": " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_logic_math"]).strip(),
    },
)


def select_fixed_4_zh_showcases(
    val64_items: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build the 4 fixed Chinese showcase prompts (好莱坞剪辑权, 中医血尿, 哈希表, 48吨水池)."""
    curated_by_tag = {str(m["tag"]): m for m in CURATED_BILINGUAL_SHOWCASE_PROMPTS}
    out: List[Dict[str, Any]] = []
    for spec in FIXED_ZH_SHOWCASE_FALLBACKS:
        tag = spec["tag"]
        matched: Optional[Dict[str, Any]] = None
        if tag in curated_by_tag:
            cm = curated_by_tag[tag]
            matched = {
                "tag": tag,
                "title": spec["title"],
                "lang": "zh",
                "domain": "showcase",
                "prompt": str(cm["prompt"]),
                "gt_text": " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS[tag]).strip(),
            }
        else:
            for item in val64_items:
                if spec["match_substr"] in str(item.get("prompt", "")):
                    matched = {
                        "tag": tag,
                        "title": spec["title"],
                        "lang": "zh",
                        "domain": str(item.get("domain", "val")),
                        "prompt": str(item["prompt"]),
                        "gt_text": str(item["gt_text"]),
                    }
                    break
        if matched is None:
            matched = {
                "tag": tag,
                "title": spec["title"],
                "lang": "zh",
                "domain": "showcase",
                "prompt": spec["prompt"],
                "gt_text": spec["gt_text"],
            }
        out.append(matched)
    return out


# ---------------------------------------------------------------------------
# 1. Pre-Encoded Turn Dataset Cache (3,600 Train / 400 Val, Seed 42)
# ---------------------------------------------------------------------------


def _pack_1slot_kb_pool(
    kb_mean_wht: torch.Tensor,
    kb_has_valid: torch.Tensor,
    device: torch.device,
) -> FrozenKnowledgePool:
    """Build a mathematically bit-exact 1-slot `FrozenKnowledgePool` carrying `kb_mean`."""
    bsz, d_z = kb_mean_wht.shape
    span_z_wht = kb_mean_wht.float().to(device).unsqueeze(1)  # (B, 1, d_z)
    span_valid = kb_has_valid.bool().to(device).unsqueeze(1)  # (B, 1)
    span_tokens = torch.zeros((bsz, 1, 1, 1), device=device, dtype=torch.float32)
    span_ids = torch.zeros((bsz, 1, 1), device=device, dtype=torch.long)
    span_tok_mask = torch.zeros((bsz, 1, 1), device=device, dtype=torch.bool)
    return FrozenKnowledgePool.from_preencoded(
        span_z_wht=span_z_wht,
        span_valid=span_valid,
        span_tokens=span_tokens,
        span_ids=span_ids,
        span_tok_mask=span_tok_mask,
        source_tag="turn_start_frozen",
    )


@torch.no_grad()
def _encode_turns_split(
    records: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 32,
    use_bf16: bool = False,
    split_name: str = "train",
) -> Dict[str, torch.Tensor]:
    """Pre-encode every turn in `records` once via frozen `P1 v3` into CPU fp16/bool/long tensors."""
    t0 = time.perf_counter()
    n_total = len(records)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    d_z = int(planner.d_z)
    use_bil = bool(planner.use_bilingual_chunker)
    max_chunk_tokens = int(planner.max_en_chunk_tokens) if use_bil else 12
    kb_span_tokens = 40 if use_bil else 28
    max_sent_chars = 120 if use_bil else 88
    max_think_beats = min(10, max(1, int(planner.max_think_beats)))
    max_prompt_beats = 16
    max_prompt_micro_beats = 32
    max_sentences = 4
    max_beats_per_sent = 8

    # Fixed padded slots across batches so concatenation is trivial and O(1)-indexable
    ctx_z_all = torch.zeros((n_total, d_z), dtype=torch.float16)
    pb_z_all = torch.zeros((n_total, max_prompt_beats, d_z), dtype=torch.float16)
    pb_role_all = torch.zeros((n_total, max_prompt_beats), dtype=torch.long)
    pb_mask_all = torch.zeros((n_total, max_prompt_beats), dtype=torch.bool)

    pm_z_all = torch.zeros((n_total, max_prompt_micro_beats, d_z), dtype=torch.float16)
    pm_role_all = torch.zeros((n_total, max_prompt_micro_beats), dtype=torch.long)
    pm_mask_all = torch.zeros((n_total, max_prompt_micro_beats), dtype=torch.bool)

    need_think_all = torch.zeros((n_total,), dtype=torch.float32)
    th_z_all = torch.zeros((n_total, max_think_beats, d_z), dtype=torch.float16)
    th_val_all = torch.zeros((n_total, max_think_beats), dtype=torch.bool)

    s_z_all = torch.zeros((n_total, max_sentences, d_z), dtype=torch.float16)
    s_val_all = torch.zeros((n_total, max_sentences), dtype=torch.bool)
    b_z_all = torch.zeros((n_total, max_sentences, max_beats_per_sent, d_z), dtype=torch.float16)
    b_val_all = torch.zeros((n_total, max_sentences, max_beats_per_sent), dtype=torch.bool)

    kb_mean_all = torch.zeros((n_total, d_z), dtype=torch.float16)
    kb_has_all = torch.zeros((n_total,), dtype=torch.bool)

    step_bs = max(1, int(batch_size))
    encoder.eval()
    for st in range(0, n_total, step_bs):
        ed = min(st + step_bs, n_total)
        raw_batch = _collate_cot_records_batch(
            recs=records[st:ed],
            tokenizer=tokenizer,
            use_bilingual_chunker=use_bil,
            max_prompt_beats=max_prompt_beats,
            max_prompt_micro_beats=max_prompt_micro_beats,
            max_think_beats=max_think_beats,
            max_sentences=max_sentences,
            max_beats_per_sent=max_beats_per_sent,
            kb_span_tokens=kb_span_tokens,
            max_chunk_tokens=max_chunk_tokens,
            max_sent_chars=max_sent_chars,
        )
        enc = encode_reasoning_batch(
            encoder=encoder,
            whitener=planner.whitener,
            batch=raw_batch,
            pad_id=pad_id,
            device=device,
            use_bf16=use_bf16,
        )
        assert_encoded_batch_healthy(enc)

        # Copy onto CPU first, then cast dtype separately (Graveyard #139 MPS safety!)
        ctx_z_all[st:ed] = enc["ctx_z_raw"].detach().cpu().half()

        p_len = int(enc["prompt_beat_z_raw"].size(1))
        pb_z_all[st:ed, :p_len] = enc["prompt_beat_z_raw"].detach().cpu().half()
        pb_role_all[st:ed, :p_len] = enc["prompt_beat_role"].detach().cpu().long()
        pb_mask_all[st:ed, :p_len] = enc["prompt_beat_mask"].detach().cpu().bool()

        pm_len = int(enc["prompt_micro_z_raw"].size(1))
        pm_z_all[st:ed, :pm_len] = enc["prompt_micro_z_raw"].detach().cpu().half()
        pm_role_all[st:ed, :pm_len] = enc["prompt_micro_role"].detach().cpu().long()
        pm_mask_all[st:ed, :pm_len] = enc["prompt_micro_mask"].detach().cpu().bool()

        need_think_all[st:ed] = enc["need_think"].detach().cpu().float()
        th_len = int(enc["think_beat_z_raw"].size(1))
        if th_len > 0:
            th_z_all[st:ed, :th_len] = enc["think_beat_z_raw"].detach().cpu().half()
            th_val_all[st:ed, :th_len] = enc["think_beat_valid"].detach().cpu().bool()

        s_len = int(enc["ans_sent_macro_z_raw"].size(1))
        s_z_all[st:ed, :s_len] = enc["ans_sent_macro_z_raw"].detach().cpu().half()
        s_val_all[st:ed, :s_len] = enc["ans_sent_valid"].detach().cpu().bool()

        b_s = int(enc["ans_beat_z_raw"].size(1))
        b_k = int(enc["ans_beat_z_raw"].size(2))
        b_z_all[st:ed, :b_s, :b_k] = enc["ans_beat_z_raw"].detach().cpu().half()
        b_val_all[st:ed, :b_s, :b_k] = enc["ans_beat_valid"].detach().cpu().bool()

        pool: FrozenKnowledgePool = enc["knowledge_pool"]
        v_f = pool.span_valid.detach().cpu().float()
        sz_w = pool.span_z_wht.detach().cpu().float()
        v_sum = v_f.sum(dim=1, keepdim=True)
        kb_mean = (sz_w * v_f.unsqueeze(-1)).sum(dim=1) / v_sum.clamp(min=1.0)
        kb_mean_all[st:ed] = kb_mean.half()
        kb_has_all[st:ed] = (v_sum.squeeze(-1) > 0.5)

        if ed == n_total or (ed % max(step_bs * 10, 1) == 0):
            print(
                f"[EncodedTurns:{split_name}] {ed}/{n_total} turns encoded "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    return {
        "ctx_z_raw": ctx_z_all,
        "prompt_beat_z_raw": pb_z_all,
        "prompt_beat_role": pb_role_all,
        "prompt_beat_mask": pb_mask_all,
        "prompt_micro_z_raw": pm_z_all,
        "prompt_micro_role": pm_role_all,
        "prompt_micro_mask": pm_mask_all,
        "need_think": need_think_all,
        "think_beat_z_raw": th_z_all,
        "think_beat_valid": th_val_all,
        "ans_sent_macro_z_raw": s_z_all,
        "ans_sent_valid": s_val_all,
        "ans_beat_z_raw": b_z_all,
        "ans_beat_valid": b_val_all,
        "kb_mean_z_wht": kb_mean_all,
        "kb_has_valid": kb_has_all,
    }


def build_or_load_encoded_turns_cache(
    cache_path: str,
    train_recs: Sequence[Dict[str, Any]],
    val_recs: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 32,
    use_bf16: bool = False,
    seed: int = 42,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Load or build cached pre-encoded Train/Val turns (`v63_encoded_turns_155.pt`)."""
    expected_meta = {
        "format": "v63_encoded_turns_155_v1",
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "d_z": int(planner.d_z),
        "use_bilingual_chunker": bool(planner.use_bilingual_chunker),
        "seed": int(seed),
    }
    if (not rebuild) and cache_path and os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        meta = cached.get("meta", {})
        if all(meta.get(k) == v for k, v in expected_meta.items()):
            print(
                f"[EncodedTurns] Loaded valid cache from {cache_path} "
                f"(train={meta['n_train']}, val={meta['n_val']})",
                flush=True,
            )
            return cached
        print(f"[EncodedTurns] Metadata mismatch at {cache_path}; rebuilding...", flush=True)

    train_enc = _encode_turns_split(
        records=train_recs,
        planner=planner,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        batch_size=batch_size,
        use_bf16=use_bf16,
        split_name="train",
    )
    val_enc = _encode_turns_split(
        records=val_recs,
        planner=planner,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        batch_size=batch_size,
        use_bf16=use_bf16,
        split_name="val",
    )
    payload: Dict[str, Any] = {
        "meta": expected_meta,
        "train": train_enc,
        "val": val_enc,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        tmp = f"{cache_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, cache_path)
        print(f"[EncodedTurns] Saved cache to {cache_path}", flush=True)
    return payload


def slice_encoded_turn_batch(
    split_tensors: Dict[str, torch.Tensor],
    indices: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Slice a trimmed, MPS-safe FP32 minibatch from CPU pre-encoded turns."""
    idx_cpu = indices.detach().cpu().long()
    pb_m = split_tensors["prompt_beat_mask"][idx_cpu].bool()
    pm_m = split_tensors["prompt_micro_mask"][idx_cpu].bool()
    th_v = split_tensors["think_beat_valid"][idx_cpu].bool()
    s_v = split_tensors["ans_sent_valid"][idx_cpu].bool()
    b_v = split_tensors["ans_beat_valid"][idx_cpu].bool() & s_v.unsqueeze(-1)

    p_len = max(1, int(pb_m.long().sum(dim=1).max().item()))
    pm_len = max(1, int(pm_m.long().sum(dim=1).max().item()))
    th_len = int(th_v.long().sum(dim=1).max().item()) if th_v.numel() > 0 else 0
    s_len = max(1, int(s_v.long().sum(dim=1).max().item()))
    b_k_len = max(1, int(b_v[:, :s_len, :].any(dim=(0, 1)).long().sum().item()))
    # Keep actual rightmost valid beat index across active sentences
    if bool(b_v[:, :s_len, :].any().item()):
        col_any = b_v[:, :s_len, :].any(dim=(0, 1))
        b_k_len = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1

    # Cast fp16 -> fp32 purely on CPU BEFORE moving to device (Graveyard #139 MPS safety!)
    ctx_z = split_tensors["ctx_z_raw"][idx_cpu].float().to(device)
    pb_z = split_tensors["prompt_beat_z_raw"][idx_cpu, :p_len].float().to(device)
    pb_r = split_tensors["prompt_beat_role"][idx_cpu, :p_len].long().to(device)
    pb_m_dev = pb_m[:, :p_len].to(device)

    pm_z = split_tensors["prompt_micro_z_raw"][idx_cpu, :pm_len].float().to(device)
    pm_r = split_tensors["prompt_micro_role"][idx_cpu, :pm_len].long().to(device)
    pm_m_dev = pm_m[:, :pm_len].to(device)

    nt = split_tensors["need_think"][idx_cpu].float().to(device)
    if th_len > 0:
        th_z = split_tensors["think_beat_z_raw"][idx_cpu, :th_len].float().to(device)
        th_v_dev = th_v[:, :th_len].to(device)
    else:
        d_z = int(split_tensors["ctx_z_raw"].size(-1))
        th_z = torch.zeros((idx_cpu.numel(), 0, d_z), device=device, dtype=torch.float32)
        th_v_dev = torch.zeros((idx_cpu.numel(), 0), device=device, dtype=torch.bool)

    s_z = split_tensors["ans_sent_macro_z_raw"][idx_cpu, :s_len].float().to(device)
    s_v_dev = s_v[:, :s_len].to(device)
    b_z = split_tensors["ans_beat_z_raw"][idx_cpu, :s_len, :b_k_len].float().to(device)
    b_v_dev = b_v[:, :s_len, :b_k_len].to(device)

    kb_pool = _pack_1slot_kb_pool(
        split_tensors["kb_mean_z_wht"][idx_cpu],
        split_tensors["kb_has_valid"][idx_cpu],
        device=device,
    )

    return {
        "ctx_z_raw": ctx_z,
        "prompt_beat_z_raw": pb_z,
        "prompt_beat_role": pb_r,
        "prompt_beat_mask": pb_m_dev,
        "prompt_micro_z_raw": pm_z,
        "prompt_micro_role": pm_r,
        "prompt_micro_mask": pm_m_dev,
        "need_think": nt,
        "think_beat_z_raw": th_z,
        "think_beat_valid": th_v_dev,
        "ans_sent_macro_z_raw": s_z,
        "ans_sent_valid": s_v_dev,
        "ans_beat_z_raw": b_z,
        "ans_beat_valid": b_v_dev,
        "knowledge_pool": kb_pool,
    }


# ---------------------------------------------------------------------------
# 2. Single-Variable 3-Beat On-Policy Self-Rollout Loss (ZERO Model Edits!)
# ---------------------------------------------------------------------------


def _detach_states_on_mask(
    reset_mask: torch.Tensor,
    states: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Selectively detach recurrent state rows where `reset_mask` is True (bounded BPTT)."""
    bsz = int(reset_mask.size(0))
    out: List[torch.Tensor] = []
    for st in states:
        view_shape = (bsz,) + (1,) * (st.ndim - 1)
        out.append(torch.where(reset_mask.view(*view_shape), st.detach(), st))
    return out


def compute_v63_self_rollout_loss(
    planner: Phase5V6ReasoningPlanner,
    batch: Dict[str, Any],
    mode: str = "rollout_3beat",
    rollout_horizon: int = 3,
    return_rollout_trace: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute exact `v6.3` loss under `mode='tf_1step'` OR contiguous `rollout_horizon`-beat BPTT.

    Single-Variable Discipline:
      - `mode == "tf_1step"` delegates directly to `planner.compute_loss(..., scheduled_cavity_rollout_prob=0.0)`.
      - `mode == "rollout_3beat"` executes the EXACT same `v6.3` modules, loss terms, and weights,
        differing ONLY in feeding the model's OWN live normalized predicted priors
        `u_pred = F.normalize(mu_pred, dim=-1)` across contiguous `rollout_horizon`-beat /
        `rollout_horizon`-sentence chains during `<answer>`, with live BPTT gradients!
      - When `rollout_horizon <= 1`, reduces bit-exact to 1-step teacher forcing.
    """
    norm_mode = str(mode).strip().lower()
    if norm_mode not in ("tf_1step", "rollout_3beat"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'tf_1step' or 'rollout_3beat'")

    if norm_mode == "tf_1step":
        loss, metrics = planner.compute_loss(
            prompt_beat_z_raw=batch["prompt_beat_z_raw"],
            prompt_beat_role=batch["prompt_beat_role"],
            prompt_beat_mask=batch["prompt_beat_mask"],
            need_think=batch["need_think"],
            think_beat_z_raw=batch["think_beat_z_raw"],
            think_beat_valid=batch["think_beat_valid"],
            ans_sent_macro_z_raw=batch["ans_sent_macro_z_raw"],
            ans_sent_valid=batch["ans_sent_valid"],
            ans_beat_z_raw=batch["ans_beat_z_raw"],
            ans_beat_valid=batch["ans_beat_valid"],
            ctx_z_raw=batch.get("ctx_z_raw"),
            knowledge_pool=batch.get("knowledge_pool"),
            scheduled_cavity_rollout_prob=0.0,
            prompt_micro_z_raw=batch.get("prompt_micro_z_raw"),
            prompt_micro_role=batch.get("prompt_micro_role"),
            prompt_micro_mask=batch.get("prompt_micro_mask"),
        )
        return loss, dict(metrics)

    # ------------------------------------------------------------------
    # mode == "rollout_3beat": Contiguous H-Beat / H-Sentence On-Policy BPTT
    # ------------------------------------------------------------------
    horizon = max(1, int(rollout_horizon))
    use_rollout = horizon > 1

    prompt_beat_z_raw: torch.Tensor = batch["prompt_beat_z_raw"]
    prompt_beat_role: torch.Tensor = batch["prompt_beat_role"]
    prompt_beat_mask: torch.Tensor = batch["prompt_beat_mask"]
    need_think: torch.Tensor = batch["need_think"]
    think_beat_z_raw: torch.Tensor = batch["think_beat_z_raw"]
    think_beat_valid: torch.Tensor = batch["think_beat_valid"]
    ans_sent_macro_z_raw: torch.Tensor = batch["ans_sent_macro_z_raw"]
    ans_sent_valid: torch.Tensor = batch["ans_sent_valid"]
    ans_beat_z_raw: torch.Tensor = batch["ans_beat_z_raw"]
    ans_beat_valid: torch.Tensor = batch["ans_beat_valid"]
    ctx_z_raw: Optional[torch.Tensor] = batch.get("ctx_z_raw")
    knowledge_pool: Optional[FrozenKnowledgePool] = batch.get("knowledge_pool")
    prompt_micro_z_raw: Optional[torch.Tensor] = batch.get("prompt_micro_z_raw")
    prompt_micro_role: Optional[torch.Tensor] = batch.get("prompt_micro_role")
    prompt_micro_mask: Optional[torch.Tensor] = batch.get("prompt_micro_mask")

    device = prompt_beat_z_raw.device
    bsz, s_max, m_max, _ = ans_beat_z_raw.shape
    t_th_max = int(think_beat_z_raw.size(1))

    th_val = (
        think_beat_valid.to(device)
        if think_beat_valid.dtype == torch.bool
        else (think_beat_valid.to(device) > 0.5)
    )
    s_val = (
        ans_sent_valid.to(device)
        if ans_sent_valid.dtype == torch.bool
        else (ans_sent_valid.to(device) > 0.5)
    )
    b_val = (
        (
            ans_beat_valid.to(device)
            if ans_beat_valid.dtype == torch.bool
            else (ans_beat_valid.to(device) > 0.5)
        )
        & s_val.unsqueeze(-1)
    )
    nt_target = need_think.detach().float().to(device).reshape(bsz)

    th_val_cpu = th_val.detach().cpu()
    s_val_cpu = s_val.detach().cpu()
    b_val_cpu = b_val.detach().cpu()
    th_step_counts_cpu: List[int] = [int(x) for x in th_val_cpu.long().sum(dim=0).tolist()]
    s_step_counts_cpu: List[int] = [int(x) for x in s_val_cpu.long().sum(dim=0).tolist()]
    b_step_counts_cpu: List[List[int]] = [
        [int(x) for x in row] for row in b_val_cpu.long().sum(dim=0).tolist()
    ]

    th_active_steps: List[int] = [t for t in range(t_th_max) if th_step_counts_cpu[t] > 0]
    t_think = len(th_active_steps)
    s_active_steps: List[int] = [s for s in range(s_max) if s_step_counts_cpu[s] > 0]
    t_macro = len(s_active_steps)
    b_active_coords: List[Tuple[int, int]] = [
        (s, k)
        for s in s_active_steps
        for k in range(m_max)
        if b_step_counts_cpu[s][k] > 0
    ]
    t_micro = len(b_active_coords)

    turn_ends_b = torch.ones((bsz,), device=device, dtype=torch.bool)

    # 1. Prompt prefill & `need_think` loss (identical to planner.compute_loss)
    prefill = planner._encode_prompt_and_prefill(
        prompt_beat_z_raw=prompt_beat_z_raw,
        prompt_beat_role=prompt_beat_role,
        prompt_beat_mask=prompt_beat_mask,
        ctx_z_raw=ctx_z_raw,
        knowledge_pool=knowledge_pool,
    )
    h_ctx: torch.Tensor = prefill["h_ctx"]
    u_ctx: torch.Tensor = prefill["u_ctx"]
    h_prefill: torch.Tensor = prefill["h_prefill"]
    r_prefill: torch.Tensor = prefill["r_prefill"]
    prompt_u: torch.Tensor = prefill["prompt_u"]
    prompt_ctx_h: Optional[torch.Tensor] = prefill["prompt_ctx_h"]
    prompt_role: torch.Tensor = prefill["prompt_role"]
    prompt_mask: torch.Tensor = prefill["prompt_mask"]
    micro_states: List[torch.Tensor] = prefill["micro_states"]

    nt_logits = planner.predict_need_think_logit(h_prefill, r_prefill, u_ctx)
    loss_need_think = _balanced_bce_with_logits(nt_logits, nt_target)

    d_z = int(planner.d_z)
    if t_th_max > 0:
        u_think_gt_all = planner.whitener.whiten_unit(
            think_beat_z_raw.reshape(-1, d_z)
        ).view(bsz, t_th_max, d_z)
        z_think_wht_all = planner.whitener.whiten(
            think_beat_z_raw.reshape(-1, d_z)
        ).view(bsz, t_th_max, d_z)
    else:
        u_think_gt_all = torch.zeros((bsz, 0, d_z), device=device, dtype=torch.float32)
        z_think_wht_all = torch.zeros((bsz, 0, d_z), device=device, dtype=torch.float32)

    u_macro_gt_all = planner.whitener.whiten_unit(
        ans_sent_macro_z_raw.reshape(-1, d_z)
    ).view(bsz, s_max, d_z)
    z_macro_wht_all = planner.whitener.whiten(
        ans_sent_macro_z_raw.reshape(-1, d_z)
    ).view(bsz, s_max, d_z)
    u_beat_gt_all = planner.whitener.whiten_unit(
        ans_beat_z_raw.reshape(-1, d_z)
    ).view(bsz, s_max, m_max, d_z)
    z_beat_wht_all = planner.whitener.whiten(
        ans_beat_z_raw.reshape(-1, d_z)
    ).view(bsz, s_max, m_max, d_z)

    zeros_u = torch.zeros((bsz, d_z), device=device, dtype=torch.float32)
    zeros_h = torch.zeros((bsz, int(planner.d_model)), device=device, dtype=torch.float32)

    hist_u_list: List[torch.Tensor] = [prompt_u]
    hist_role_list: List[torch.Tensor] = [prompt_role]
    hist_mask_list: List[torch.Tensor] = [prompt_mask]

    # 2. <think> Phase (identical to planner.compute_loss for strict single-variable control)
    u_query = planner._compute_prompt_query_anchor(prompt_u, prompt_role, prompt_mask, u_ctx)
    query_excl_mask = planner._build_query_exclusion_mask(prompt_role, prompt_mask)
    _, p_mic_u, p_mic_role, p_mic_mask = planner._prepare_prompt_micro_pool(
        prompt_micro_z_raw=prompt_micro_z_raw,
        prompt_micro_role=prompt_micro_role,
        prompt_micro_mask=prompt_micro_mask,
        prompt_beat_z_raw=prompt_beat_z_raw,
        prompt_u=prompt_u,
        prompt_role=prompt_role,
        prompt_mask=prompt_mask,
    )
    mic_query_excl_mask = planner._build_query_exclusion_mask(p_mic_role, p_mic_mask)

    think_counts = th_val.long().sum(dim=1)
    u_prev_think = zeros_u.clone()
    u_last_think = zeros_u.clone()
    u_prev_think_anchor = zeros_u.clone()
    u_last_copied_think = zeros_u.clone()
    has_copied_think = torch.zeros((bsz,), device=device, dtype=torch.bool)
    r_prev_prompt = r_prefill.clone()
    think_visited = query_excl_mask.clone()

    ptr_ce_losses: List[torch.Tensor] = []
    ptr_gate_losses: List[torch.Tensor] = []
    ptr_blend_losses: List[torch.Tensor] = []
    ptr_pi_means: List[torch.Tensor] = []
    ptr_pi_macro_means: List[torch.Tensor] = []
    ptr_pi_micro_means: List[torch.Tensor] = []

    th_z1_steps: List[torch.Tensor] = []
    th_cond_steps: List[torch.Tensor] = []
    th_uprev_steps: List[torch.Tensor] = []
    th_mu_steps: List[torch.Tensor] = []
    th_sig_steps: List[torch.Tensor] = []
    th_nce_losses: List[torch.Tensor] = []

    th_stop_h_list: List[torch.Tensor] = []
    th_stop_r_list: List[torch.Tensor] = []
    th_stop_u_list: List[torch.Tensor] = []
    th_stop_uprev_list: List[torch.Tensor] = []
    th_stop_tidx_list: List[torch.Tensor] = []
    th_stop_tgt_list: List[torch.Tensor] = []

    if t_think > 0:
        th_mask_cpu = torch.stack([th_val_cpu[:, t] for t in th_active_steps], dim=0)
        th_t_cpu, th_b_cpu = torch.nonzero(th_mask_cpu, as_tuple=True)
        th_active_counts = [th_step_counts_cpu[t] for t in th_active_steps]
        th_mask_dev = th_mask_cpu.to(device)
        th_t_dev = th_t_cpu.to(device)
        th_b_dev = th_b_cpu.to(device)
    else:
        th_active_counts = []
        th_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
        th_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
        th_b_dev = torch.zeros((0,), device=device, dtype=torch.long)

    th_cursor = 0
    for t_idx_step, t in enumerate(th_active_steps):
        n_t = th_active_counts[t_idx_step]
        act_t = th_val[:, t]
        idx_t = th_b_dev[th_cursor : th_cursor + n_t]
        th_cursor += n_t

        hist_u_cat = torch.cat(hist_u_list, dim=1) if planner.uses_hybrid_retrieval else None
        hist_r_cat = torch.cat(hist_role_list, dim=1) if planner.uses_hybrid_retrieval else None
        hist_m_cat = torch.cat(hist_mask_list, dim=1) if planner.uses_hybrid_retrieval else None

        h_micro_t, micro_cond_t, r_prompt_t, next_micro_states = planner.step_micro(
            phase_id=0,
            h_ctx=h_ctx,
            h_macro=zeros_h,
            u_macro=zeros_u,
            u_prev_beat=u_prev_think,
            beat_idx=torch.full((bsz,), t, device=device, dtype=torch.long),
            micro_states=micro_states,
            prompt_u=prompt_u,
            prompt_role=prompt_role,
            prompt_mask=prompt_mask,
            hist_u=hist_u_cat,
            hist_role=hist_r_cat,
            hist_mask=hist_m_cat,
            prompt_ctx_h=prompt_ctx_h,
            r_prev_prompt=r_prev_prompt,
        )
        micro_states = planner._masked_state_select(act_t, next_micro_states, micro_states)
        r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_prompt_t, r_prev_prompt)

        u_gt_t = u_think_gt_all[:, t, :]
        z_wht_t = z_think_wht_all[:, t, :]
        has_prev_t = t > 0
        mu_t, sig_t = planner.micro_flow_head.predict_prior(
            micro_cond_t,
            u_prev=(u_prev_think if has_prev_t else None),
            u_macro=None,
        )
        th_z1_steps.append(z_wht_t)
        th_cond_steps.append(micro_cond_t)
        th_uprev_steps.append(u_prev_think if has_prev_t else zeros_u)
        th_mu_steps.append(mu_t)
        th_sig_steps.append(sig_t)

        u_ptr_th_fb: Optional[torch.Tensor] = None
        if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
            u_anc_th = u_query if t == 0 else u_prev_think_anchor
            ptr_th = planner.prompt_pointer_head(
                q_state=h_micro_t,
                r_prompt=r_prompt_t,
                u_gen_prior=mu_t,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                visited_mask=think_visited,
                level_id=0,
                u_anchor=u_anc_th,
            )
            l_ce, l_gate, l_blend, m_pi, best_idx, is_copy = planner._compute_pointer_step_losses(
                ptr_out=ptr_th,
                u_tgt=u_gt_t,
                mu_gen=mu_t,
                prompt_u=prompt_u,
                prompt_mask=prompt_mask,
                active_mask=act_t,
                visited_mask=think_visited,
                copy_hi_thresh=0.55,
                copy_lo_thresh=0.45,
                margin_thresh=0.10,
            )
            ptr_ce_losses.append(l_ce)
            ptr_gate_losses.append(l_gate)
            ptr_blend_losses.append(l_blend)
            ptr_pi_means.append(m_pi)
            if prompt_u.size(1) > 0:
                upd_vis = act_t & is_copy
                new_vis = torch.zeros_like(think_visited)
                new_vis.scatter_(
                    1,
                    best_idx.unsqueeze(1).clamp(0, prompt_u.size(1) - 1),
                    upd_vis.unsqueeze(1),
                )
                think_visited = think_visited | new_vis
                u_matched_fact = (
                    prompt_u.gather(
                        1,
                        best_idx.view(bsz, 1, 1)
                        .clamp(0, prompt_u.size(1) - 1)
                        .expand(bsz, 1, d_z),
                    )
                    .squeeze(1)
                    .detach()
                )
                u_last_copied_think = torch.where(
                    upd_vis.unsqueeze(-1), u_matched_fact, u_last_copied_think
                )
                has_copied_think = has_copied_think | upd_vis
                u_hop_anc = torch.where(
                    is_copy.unsqueeze(-1),
                    u_matched_fact,
                    torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_gt_t),
                )
                u_ptr_th_fb = torch.where(is_copy.unsqueeze(-1), u_matched_fact, u_gt_t)
            else:
                u_hop_anc = u_gt_t
            u_prev_think_anchor = torch.where(act_t.unsqueeze(-1), u_hop_anc, u_prev_think_anchor)

        if n_t >= 2:
            nce_hist_u = torch.cat(hist_u_list, dim=1)[idx_t]
            nce_hist_m = torch.cat(hist_mask_list, dim=1)[idx_t]
            th_nce_losses.append(
                planner.anti_stag_nce(
                    mu_t[idx_t],
                    u_gt_t[idx_t],
                    u_hist=nce_hist_u,
                    hist_mask=nce_hist_m,
                    u_prev=(u_prev_think[idx_t] if has_prev_t else None),
                )
            )

        u_fb_t = u_ptr_th_fb if u_ptr_th_fb is not None else u_gt_t
        th_stop_h_list.append(h_micro_t)
        th_stop_r_list.append(r_prompt_t)
        th_stop_u_list.append(u_fb_t)
        th_stop_uprev_list.append(u_prev_think)
        th_stop_tidx_list.append(torch.full((bsz,), t, device=device, dtype=torch.long))
        th_stop_tgt_list.append((think_counts == (t + 1)).float())

        hist_u_list.append(u_fb_t.unsqueeze(1))
        hist_role_list.append(torch.full((bsz, 1), 2, device=device, dtype=torch.long))
        hist_mask_list.append(act_t.unsqueeze(1))

        u_prev_think = torch.where(act_t.unsqueeze(-1), u_fb_t, u_prev_think)
        u_last_think = torch.where(act_t.unsqueeze(-1), u_fb_t, u_last_think)

    # 3. <answer> Phase (Contiguous `rollout_horizon`-Beat / -Sentence On-Policy BPTT!)
    if t_macro > 0:
        macro_mask_cpu = torch.stack([s_val_cpu[:, s] for s in s_active_steps], dim=0)
        macro_t_cpu, macro_b_cpu = torch.nonzero(macro_mask_cpu, as_tuple=True)
        macro_active_counts = [s_step_counts_cpu[s] for s in s_active_steps]
        macro_mask_dev = macro_mask_cpu.to(device)
        macro_t_dev = macro_t_cpu.to(device)
        macro_b_dev = macro_b_cpu.to(device)
        v_macro_gt_steps = macro_mask_dev.transpose(0, 1)
    else:
        macro_active_counts = []
        macro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
        macro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
        macro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)
        v_macro_gt_steps = None

    if t_micro > 0:
        micro_mask_cpu = torch.stack(
            [b_val_cpu[:, s, k] for (s, k) in b_active_coords], dim=0
        )
        micro_t_cpu, micro_b_cpu = torch.nonzero(micro_mask_cpu, as_tuple=True)
        micro_active_counts = [b_step_counts_cpu[s][k] for (s, k) in b_active_coords]
        micro_mask_dev = micro_mask_cpu.to(device)
        micro_t_dev = micro_t_cpu.to(device)
        micro_b_dev = micro_b_cpu.to(device)
        v_micro_gt_steps = micro_mask_dev.transpose(0, 1)
    else:
        micro_active_counts = []
        micro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
        micro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
        micro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)
        v_micro_gt_steps = None

    sent_counts = s_val.long().sum(dim=1)
    beat_counts = b_val.long().sum(dim=2)

    macro_states = planner.macro_stream.init_state(bsz, device)
    u_prev_macro = zeros_u.clone()
    u_last_micro = (
        torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_last_think)
        if planner.uses_latent_pointer
        else u_last_think.clone()
    )
    u_prev_ans_beat = zeros_u.clone()

    macro_nce_losses: List[torch.Tensor] = []
    micro_nce_losses: List[torch.Tensor] = []

    macro_z1_steps: List[torch.Tensor] = []
    macro_cond_steps: List[torch.Tensor] = []
    macro_uprev_steps: List[torch.Tensor] = []
    macro_umacro_steps: List[torch.Tensor] = []
    macro_mu_steps: List[torch.Tensor] = []
    macro_sig_steps: List[torch.Tensor] = []
    macro_fb_hist_list: List[torch.Tensor] = []

    ts_h_steps: List[torch.Tensor] = []
    ts_um_steps: List[torch.Tensor] = []
    ts_uprev_steps: List[torch.Tensor] = []
    ts_target_steps: List[torch.Tensor] = []

    micro_z1_steps: List[torch.Tensor] = []
    micro_cond_steps: List[torch.Tensor] = []
    micro_uprev_steps: List[torch.Tensor] = []
    micro_umacro_steps: List[torch.Tensor] = []
    micro_mu_steps: List[torch.Tensor] = []
    micro_sig_steps: List[torch.Tensor] = []
    micro_fb_hist_list: List[torch.Tensor] = []

    bs_hmicro_steps: List[torch.Tensor] = []
    bs_fuel_steps: List[torch.Tensor] = []
    bs_target_steps: List[torch.Tensor] = []

    macro_cursor = 0
    micro_cursor = 0
    t_mic = 0

    row_sent_pos = torch.zeros((bsz,), device=device, dtype=torch.long)
    row_beat_pos = torch.zeros((bsz,), device=device, dtype=torch.long)
    n_onpolicy_micro_fb = 0
    n_total_micro_fb = 0
    n_onpolicy_macro_fb = 0
    n_total_macro_fb = 0

    soft_deflator: Optional[SoftTurnSpokenSubspaceDeflatorV6] = (
        SoftTurnSpokenSubspaceDeflatorV6(bsz, d_z, r_max=16, device=device)
        if planner.use_soft_gs
        else None
    )
    soft_gs_losses: List[torch.Tensor] = []

    # Optional diagnostic trace for unit-test BPTT & feedback verification
    trace_macro_mu_eff: List[torch.Tensor] = []
    trace_macro_umacro_for_micro: List[torch.Tensor] = []

    for t_mac, s in enumerate(s_active_steps):
        n_s = macro_active_counts[t_mac]
        active_s = s_val[:, s]
        idx_s = macro_b_dev[macro_cursor : macro_cursor + n_s]
        macro_cursor += n_s

        r_macro_ctx = r_prev_prompt if planner.uses_r_prev_feedback else r_prefill
        h_macro_s, macro_cond_s, next_macro_states = planner.step_macro(
            h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = planner._masked_state_select(active_s, next_macro_states, macro_states)

        u_macro_gt_s = u_macro_gt_all[:, s, :]
        z_macro_wht_s = z_macro_wht_all[:, s, :]
        mu_macro_all, sig_macro_all = planner.macro_flow_head.predict_prior(
            macro_cond_s,
            u_prev=(u_prev_macro if s > 0 else None),
            u_macro=u_ctx,
        )
        if soft_deflator is not None and s >= 1:
            mu_macro_eff, _ = soft_deflator.soft_deflate(
                mu_macro_all, alpha=planner.current_soft_gs_alpha()
            )
            with _fp32_guard(device):
                u_m_gt_n = F.normalize(u_macro_gt_s.float(), p=2, dim=-1, eps=1e-6)
                soft_gs_losses.append(
                    (1.0 - (mu_macro_eff.float() * u_m_gt_n).sum(dim=-1))[active_s].mean()
                )
        else:
            mu_macro_eff = mu_macro_all

        u_macro_pred = F.normalize(mu_macro_eff.float(), p=2, dim=-1, eps=1e-6)

        macro_z1_steps.append(z_macro_wht_s)
        macro_cond_steps.append(macro_cond_s)
        macro_uprev_steps.append(u_prev_macro if s > 0 else zeros_u)
        macro_umacro_steps.append(u_ctx)
        macro_mu_steps.append(mu_macro_all)
        macro_sig_steps.append(sig_macro_all)
        if return_rollout_trace:
            trace_macro_mu_eff.append(mu_macro_eff)

        if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
            u_anc_mac = (
                torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_query)
                if s == 0
                else u_prev_macro
            )
            ptr_mac = planner.prompt_pointer_head(
                q_state=h_macro_s,
                r_prompt=r_macro_ctx,
                u_gen_prior=mu_macro_all,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                visited_mask=query_excl_mask,
                level_id=2,
                u_anchor=u_anc_mac,
            )
            l_ce, l_gate, l_blend, m_pi, _, _ = planner._compute_pointer_step_losses(
                ptr_out=ptr_mac,
                u_tgt=u_macro_gt_s,
                mu_gen=mu_macro_all,
                prompt_u=prompt_u,
                prompt_mask=prompt_mask,
                active_mask=active_s,
                visited_mask=query_excl_mask,
                copy_hi_thresh=planner.ans_copy_hi_thresh,
                copy_lo_thresh=planner.ans_copy_lo_thresh,
                margin_thresh=planner.ans_copy_margin_thresh,
            )
            ptr_ce_losses.append(l_ce)
            ptr_gate_losses.append(l_gate)
            ptr_blend_losses.append(l_blend)
            ptr_pi_means.append(m_pi)
            ptr_pi_macro_means.append(m_pi)

        if n_s >= 2:
            prev_m_sub = u_prev_macro[idx_s].detach() if s > 0 else None
            if t_mac > 0 and v_macro_gt_steps is not None:
                mh_u = torch.stack(macro_fb_hist_list, dim=1)[idx_s]
                mh_v = v_macro_gt_steps[idx_s, :t_mac]
                macro_nce_losses.append(
                    planner.anti_stag_nce(
                        mu_macro_eff[idx_s],
                        u_macro_gt_s[idx_s],
                        u_hist=mh_u,
                        hist_mask=mh_v,
                        u_prev=prev_m_sub,
                    )
                )
            else:
                macro_nce_losses.append(
                    planner.anti_stag_nce(mu_macro_eff[idx_s], u_macro_gt_s[idx_s])
                )

        # On-policy macro compass fed into THIS sentence's micro beats & turn_stop_head
        if use_rollout:
            u_macro_for_micro = u_macro_pred
            n_onpolicy_macro_fb += n_s
        else:
            u_macro_for_micro = u_macro_gt_s
        n_total_macro_fb += n_s
        if return_rollout_trace:
            trace_macro_umacro_for_micro.append(u_macro_for_micro)

        ts_h_steps.append(h_macro_s)
        ts_um_steps.append(u_macro_for_micro)
        ts_uprev_steps.append(u_prev_macro)
        ts_target_steps.append(((sent_counts == (s + 1)) & turn_ends_b).float())

        u_cum_sum = zeros_u.clone()
        ans_micro_visited = mic_query_excl_mask.clone()

        for k in range(m_max):
            n_b = b_step_counts_cpu[s][k]
            if n_b == 0:
                continue
            active_b = b_val[:, s, k]
            idx_b = micro_b_dev[micro_cursor : micro_cursor + n_b]
            micro_cursor += n_b

            hist_u_cat = torch.cat(hist_u_list, dim=1) if planner.uses_hybrid_retrieval else None
            hist_r_cat = torch.cat(hist_role_list, dim=1) if planner.uses_hybrid_retrieval else None
            hist_m_cat = torch.cat(hist_mask_list, dim=1) if planner.uses_hybrid_retrieval else None

            h_micro_sk, micro_cond_sk, r_prompt_sk, next_micro_states = planner.step_micro(
                phase_id=1,
                h_ctx=h_ctx,
                h_macro=h_macro_s,
                u_macro=u_macro_for_micro,
                u_prev_beat=u_prev_ans_beat,
                beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                hist_u=hist_u_cat,
                hist_role=hist_r_cat,
                hist_mask=hist_m_cat,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = planner._masked_state_select(active_b, next_micro_states, micro_states)
            r_prev_prompt = torch.where(active_b.unsqueeze(-1), r_prompt_sk, r_prev_prompt)

            u_gt_sk = u_beat_gt_all[:, s, k, :]
            z_wht_sk = z_beat_wht_all[:, s, k, :]
            has_prev_beat = (s > 0) or (k > 0)

            mu_micro_all, sig_micro_all = planner.micro_flow_head.predict_prior(
                micro_cond_sk,
                u_prev=(u_prev_ans_beat if has_prev_beat else None),
                u_macro=u_macro_for_micro,
            )
            u_micro_pred = F.normalize(mu_micro_all.float(), p=2, dim=-1, eps=1e-6)

            micro_z1_steps.append(z_wht_sk)
            micro_cond_steps.append(micro_cond_sk)
            micro_uprev_steps.append(u_prev_ans_beat if has_prev_beat else zeros_u)
            micro_umacro_steps.append(u_macro_for_micro)
            micro_mu_steps.append(mu_micro_all)
            micro_sig_steps.append(sig_micro_all)

            if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
                ptr_mic = planner.prompt_pointer_head(
                    q_state=h_micro_sk,
                    r_prompt=r_prompt_sk,
                    u_gen_prior=mu_micro_all,
                    prompt_u=p_mic_u,
                    prompt_role=p_mic_role,
                    prompt_mask=p_mic_mask,
                    visited_mask=ans_micro_visited,
                    level_id=1,
                    u_anchor=u_macro_for_micro,
                )
                l_ce, l_gate, l_blend, m_pi, best_mic_idx, is_mic_copy = (
                    planner._compute_pointer_step_losses(
                        ptr_out=ptr_mic,
                        u_tgt=u_gt_sk,
                        mu_gen=mu_micro_all,
                        prompt_u=p_mic_u,
                        prompt_mask=p_mic_mask,
                        active_mask=active_b,
                        visited_mask=ans_micro_visited,
                        copy_hi_thresh=planner.ans_copy_hi_thresh,
                        copy_lo_thresh=planner.ans_copy_lo_thresh,
                        margin_thresh=planner.ans_copy_margin_thresh,
                    )
                )
                ptr_ce_losses.append(l_ce)
                ptr_gate_losses.append(l_gate)
                ptr_blend_losses.append(l_blend)
                ptr_pi_means.append(m_pi)
                ptr_pi_micro_means.append(m_pi)
                if p_mic_u.size(1) > 0:
                    upd_m_vis = active_b & is_mic_copy
                    new_m_vis = torch.zeros_like(ans_micro_visited)
                    new_m_vis.scatter_(
                        1,
                        best_mic_idx.unsqueeze(1).clamp(0, p_mic_u.size(1) - 1),
                        upd_m_vis.unsqueeze(1),
                    )
                    ans_micro_visited = ans_micro_visited | new_m_vis

            if n_b >= 2:
                prev_b_sub = u_prev_ans_beat[idx_b].detach() if has_prev_beat else None
                if t_mic > 0 and v_micro_gt_steps is not None:
                    bh_u = torch.stack(micro_fb_hist_list, dim=1)[idx_b]
                    bh_v = v_micro_gt_steps[idx_b, :t_mic]
                    micro_nce_losses.append(
                        planner.anti_stag_nce(
                            mu_micro_all[idx_b],
                            u_gt_sk[idx_b],
                            u_hist=bh_u,
                            hist_mask=bh_v,
                            u_prev=prev_b_sub,
                        )
                    )
                else:
                    micro_nce_losses.append(
                        planner.anti_stag_nce(mu_micro_all[idx_b], u_gt_sk[idx_b])
                    )

            # Determine per-row contiguous H-beat self-rollout feedback vs window-boundary GT anchor
            u_fb_curr = u_micro_pred if use_rollout else u_gt_sk

            u_prev_cum = u_cum_sum
            u_new_cum = torch.where(active_b.unsqueeze(-1), u_cum_sum + u_fb_curr, u_cum_sum)
            fuel = planner.compute_fuel_gauge_features(
                u_curr=u_fb_curr,
                u_cum_sum=u_new_cum,
                u_prev_cum_sum=u_prev_cum,
                u_macro=u_macro_for_micro,
                u_prev=u_prev_ans_beat,
                beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
            )
            bs_hmicro_steps.append(h_micro_sk)
            bs_fuel_steps.append(fuel)
            bs_target_steps.append((beat_counts[:, s] == (k + 1)).float())

            hist_u_list.append(u_fb_curr.unsqueeze(1))
            hist_role_list.append(torch.full((bsz, 1), 3, device=device, dtype=torch.long))
            hist_mask_list.append(active_b.unsqueeze(1))
            micro_fb_hist_list.append(u_fb_curr.detach())

            if use_rollout:
                win_pos_b = row_beat_pos % horizon
                keep_rollout_b = active_b & (win_pos_b < (horizon - 1))
                reset_win_b = active_b & (win_pos_b >= (horizon - 1))
                u_fb_next = torch.where(keep_rollout_b.unsqueeze(-1), u_micro_pred, u_gt_sk)
                n_onpolicy_micro_fb += int(keep_rollout_b.long().sum().item())
                n_total_micro_fb += n_b

                u_cum_sum = torch.where(reset_win_b.unsqueeze(-1), u_new_cum.detach(), u_new_cum)
                u_prev_ans_beat = torch.where(active_b.unsqueeze(-1), u_fb_next, u_prev_ans_beat)
                # Keep live predicted micro beat for macro handoff within the macro rollout window
                mac_keep_b = (row_sent_pos % horizon) < (horizon - 1)
                u_last_micro_val = torch.where(mac_keep_b.unsqueeze(-1), u_micro_pred, u_gt_sk)
                u_last_micro = torch.where(active_b.unsqueeze(-1), u_last_micro_val, u_last_micro)

                if bool(reset_win_b.any()):
                    micro_states = _detach_states_on_mask(reset_win_b, micro_states)
                    r_prev_prompt = torch.where(
                        reset_win_b.unsqueeze(-1), r_prev_prompt.detach(), r_prev_prompt
                    )
            else:
                n_total_micro_fb += n_b
                u_cum_sum = u_new_cum
                u_prev_ans_beat = torch.where(active_b.unsqueeze(-1), u_gt_sk, u_prev_ans_beat)
                u_last_micro = torch.where(active_b.unsqueeze(-1), u_gt_sk, u_last_micro)

            row_beat_pos = row_beat_pos + active_b.long()
            t_mic += 1

        # End of sentence `s`: propagate live on-policy macro state across H-sentence rollout windows
        if use_rollout:
            mac_win_pos = row_sent_pos % horizon
            keep_mac_b = active_s & (mac_win_pos < (horizon - 1))
            reset_mac_b = active_s & (mac_win_pos >= (horizon - 1))
            u_mac_next = torch.where(keep_mac_b.unsqueeze(-1), u_macro_pred, u_macro_gt_s)
            u_prev_macro = torch.where(active_s.unsqueeze(-1), u_mac_next, u_prev_macro)
            macro_fb_hist_list.append(u_macro_pred.detach())
            if soft_deflator is not None:
                u_deflate_push = torch.where(keep_mac_b.unsqueeze(-1), u_macro_pred, u_macro_gt_s)
                soft_deflator.push(u_deflate_push, active_mask=active_s)
            if bool(reset_mac_b.any()):
                macro_states = _detach_states_on_mask(reset_mac_b, macro_states)
        else:
            u_prev_macro = torch.where(active_s.unsqueeze(-1), u_macro_gt_s, u_prev_macro)
            macro_fb_hist_list.append(u_macro_gt_s.detach())
            if soft_deflator is not None:
                soft_deflator.push(u_macro_gt_s, active_mask=active_s)

        row_sent_pos = row_sent_pos + active_s.long()

    # 4. Aggregate exact `v6.3` loss terms with bit-exact weights from `planner.compute_loss`
    zero = torch.zeros((), device=device, dtype=torch.float32)

    all_micro_z1: List[torch.Tensor] = list(th_z1_steps) + list(micro_z1_steps)
    all_micro_cond: List[torch.Tensor] = list(th_cond_steps) + list(micro_cond_steps)
    all_micro_uprev: List[torch.Tensor] = list(th_uprev_steps) + list(micro_uprev_steps)
    all_micro_umacro: List[torch.Tensor] = (
        [zeros_u for _ in th_z1_steps] + list(micro_umacro_steps)
    )
    all_micro_mu: List[torch.Tensor] = list(th_mu_steps) + list(micro_mu_steps)
    all_micro_sig: List[torch.Tensor] = list(th_sig_steps) + list(micro_sig_steps)

    if (t_think + t_micro) > 0:
        comb_counts = list(th_active_counts) + list(micro_active_counts)
        comb_mask_dev = torch.cat([th_mask_dev, micro_mask_dev], dim=0)
        comb_t_dev = torch.cat([th_t_dev, micro_t_dev + t_think], dim=0)
        comb_b_dev = torch.cat([th_b_dev, micro_b_dev], dim=0)
        loss_micro_flow, _ = planner.micro_flow_head.compute_loss_batched(
            z1_wht_steps=torch.stack(all_micro_z1, dim=0),
            cond_steps=torch.stack(all_micro_cond, dim=0),
            whitener=planner.whitener,
            active_mask=comb_mask_dev,
            u_prev_steps=torch.stack(all_micro_uprev, dim=0),
            u_macro_steps=torch.stack(all_micro_umacro, dim=0),
            mu_u_steps=torch.stack(all_micro_mu, dim=0),
            sigma_128_steps=torch.stack(all_micro_sig, dim=0),
            step_idx=comb_t_dev,
            batch_idx=comb_b_dev,
            step_counts=comb_counts,
            return_metrics=False,
        )
    else:
        loss_micro_flow = zero

    loss_think_nce = torch.stack(th_nce_losses).mean() if th_nce_losses else zero
    loss_micro_nce = torch.stack(micro_nce_losses).mean() if micro_nce_losses else zero

    if t_think > 0:
        ts_h_th = torch.stack(th_stop_h_list, dim=0)[th_t_dev, th_b_dev]
        ts_r_th = torch.stack(th_stop_r_list, dim=0)[th_t_dev, th_b_dev]
        ts_u_th = torch.stack(th_stop_u_list, dim=0)[th_t_dev, th_b_dev]
        ts_up_th = torch.stack(th_stop_uprev_list, dim=0)[th_t_dev, th_b_dev]
        ts_idx_th = torch.stack(th_stop_tidx_list, dim=0)[th_t_dev, th_b_dev]
        ts_tgt_th = torch.stack(th_stop_tgt_list, dim=0)[th_t_dev, th_b_dev]
        ts_ctx_th = u_ctx[th_b_dev]
        th_stop_logits = planner.predict_think_stop_logit(
            ts_h_th, ts_r_th, ts_u_th, ts_ctx_th, ts_up_th, ts_idx_th
        )
        loss_think_stop = _balanced_bce_with_logits(th_stop_logits, ts_tgt_th)
    else:
        loss_think_stop = zero

    if t_macro > 0:
        loss_macro_flow, _ = planner.macro_flow_head.compute_loss_batched(
            z1_wht_steps=torch.stack(macro_z1_steps, dim=0),
            cond_steps=torch.stack(macro_cond_steps, dim=0),
            whitener=planner.whitener,
            active_mask=macro_mask_dev,
            u_prev_steps=torch.stack(macro_uprev_steps, dim=0),
            u_macro_steps=torch.stack(macro_umacro_steps, dim=0),
            mu_u_steps=torch.stack(macro_mu_steps, dim=0),
            sigma_128_steps=torch.stack(macro_sig_steps, dim=0),
            step_idx=macro_t_dev,
            batch_idx=macro_b_dev,
            step_counts=macro_active_counts,
            return_metrics=False,
        )
        s_active_dev = torch.tensor(s_active_steps, device=device, dtype=torch.long)
        ts_h_all = torch.stack(ts_h_steps, dim=0)[macro_t_dev, macro_b_dev]
        ts_um_all = torch.stack(ts_um_steps, dim=0)[macro_t_dev, macro_b_dev]
        ts_uprev_all = torch.stack(ts_uprev_steps, dim=0)[macro_t_dev, macro_b_dev]
        ts_ctx_all = u_ctx[macro_b_dev]
        ts_sidx_all = s_active_dev[macro_t_dev]
        ts_all_targets = torch.stack(ts_target_steps, dim=0)[macro_t_dev, macro_b_dev]
        ts_all_logits = planner.predict_turn_stop_logit(
            ts_h_all, ts_um_all, ts_ctx_all, ts_uprev_all, ts_sidx_all
        )
        loss_turn_stop = _balanced_bce_with_logits(ts_all_logits, ts_all_targets)
    else:
        loss_macro_flow = zero
        loss_turn_stop = zero

    loss_macro_nce = torch.stack(macro_nce_losses).mean() if macro_nce_losses else zero

    if t_micro > 0:
        bs_h_all = torch.stack(bs_hmicro_steps, dim=0)[micro_t_dev, micro_b_dev]
        bs_fuel_all = torch.stack(bs_fuel_steps, dim=0)[micro_t_dev, micro_b_dev]
        bs_tgts_all = torch.stack(bs_target_steps, dim=0)[micro_t_dev, micro_b_dev]
        bs_logits_all = planner.predict_beat_stop_logit(bs_h_all, bs_fuel_all)
        loss_beat_stop = _balanced_bce_with_logits(bs_logits_all, bs_tgts_all)
    else:
        loss_beat_stop = zero

    loss_ptr = torch.stack(ptr_ce_losses).mean() if ptr_ce_losses else zero
    loss_ptr_gate = torch.stack(ptr_gate_losses).mean() if ptr_gate_losses else zero
    loss_ptr_blend = torch.stack(ptr_blend_losses).mean() if ptr_blend_losses else zero
    loss_soft_gs = torch.stack(soft_gs_losses).mean() if soft_gs_losses else zero

    total = (
        1.0 * loss_micro_flow
        + 0.35 * loss_micro_nce
        + 0.35 * loss_think_nce
        + 0.75 * loss_macro_flow
        + 0.25 * loss_macro_nce
        + 0.55 * loss_need_think
        + 0.55 * loss_think_stop
        + 0.60 * loss_beat_stop
        + 0.50 * loss_turn_stop
        + 0.60 * loss_ptr
        + 0.50 * loss_ptr_gate
        + 0.40 * loss_ptr_blend
        + (planner.soft_gs_loss_weight * loss_soft_gs if planner.use_soft_gs else zero)
    )

    metrics_out: Dict[str, Any] = {
        "loss_total": float(total.detach().item()),
        "loss_micro_flow": float(loss_micro_flow.detach().item()),
        "loss_micro_nce": float(loss_micro_nce.detach().item()),
        "loss_think_nce": float(loss_think_nce.detach().item()),
        "loss_macro_flow": float(loss_macro_flow.detach().item()),
        "loss_macro_nce": float(loss_macro_nce.detach().item()),
        "loss_need_think": float(loss_need_think.detach().item()),
        "loss_think_stop": float(loss_think_stop.detach().item()),
        "loss_beat_stop": float(loss_beat_stop.detach().item()),
        "loss_turn_stop": float(loss_turn_stop.detach().item()),
        "loss_ptr": float(loss_ptr.detach().item()),
        "loss_ptr_gate": float(loss_ptr_gate.detach().item()),
        "loss_ptr_blend": float(loss_ptr_blend.detach().item()),
        "loss_soft_gs": float(loss_soft_gs.detach().item()),
        "rollout_horizon": int(horizon),
        "onpolicy_micro_fb_frac": float(n_onpolicy_micro_fb) / float(max(n_total_micro_fb, 1)),
        "onpolicy_macro_fb_frac": float(n_onpolicy_macro_fb) / float(max(n_total_macro_fb, 1)),
    }
    if return_rollout_trace:
        metrics_out["_rollout_trace"] = {
            "micro_mu_steps": micro_mu_steps,
            "micro_uprev_steps": micro_uprev_steps,
            "micro_umacro_steps": micro_umacro_steps,
            "macro_mu_steps": macro_mu_steps,
            "macro_mu_eff_steps": trace_macro_mu_eff,
            "macro_uprev_steps": macro_uprev_steps,
            "macro_umacro_for_micro_steps": trace_macro_umacro_for_micro,
        }
    return total, metrics_out


# ---------------------------------------------------------------------------
# 3. Controlled Unfrozen Training (`Arm_TF_1Step` vs `Arm_Rollout_3Beat`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def snapshot_whitener_buffers(planner: Phase5V6ReasoningPlanner) -> Dict[str, torch.Tensor]:
    """Snapshot all `planner.whitener` buffers on CPU to guarantee zero whitener drift."""
    return {
        name: buf.detach().cpu().clone()
        for name, buf in planner.whitener.named_buffers()
    }


@torch.no_grad()
def compute_whitener_max_abs_diff(
    planner: Phase5V6ReasoningPlanner,
    whitener_snap: Dict[str, torch.Tensor],
) -> float:
    """Compute exact max absolute drift across `planner.whitener` buffers."""
    max_diff = 0.0
    for name, buf in planner.whitener.named_buffers():
        if name in whitener_snap:
            d = float((buf.detach().cpu() - whitener_snap[name]).abs().max().item())
            if d > max_diff:
                max_diff = d
    return max_diff


def train_unfrozen_v63_arm(
    arm_name: str,
    mode: str,
    base_state_dict: Dict[str, torch.Tensor],
    planner_template: Phase5V6ReasoningPlanner,
    train_encoded: Dict[str, torch.Tensor],
    step_batch_indices: torch.Tensor,
    device: torch.device,
    lr: float = 3e-5,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    rollout_horizon: int = 3,
    ckpt_path: str = "",
    retrain: bool = False,
    seed: int = 42,
) -> Tuple[Phase5V6ReasoningPlanner, Dict[str, Any]]:
    """Train one unfrozen `v6.3` arm from an exact fresh copy of `base_state_dict`."""
    t0 = time.perf_counter()
    planner = copy.deepcopy(planner_template).to(device)
    planner.load_state_dict(base_state_dict, strict=True)
    whitener_snap = snapshot_whitener_buffers(planner)

    if (not bool(retrain)) and ckpt_path and os.path.isfile(ckpt_path):
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        planner.load_state_dict(saved["planner_state_dict"], strict=True)
        planner = planner.float().to(device).eval()
        for p in planner.parameters():
            p.requires_grad_(False)
        w_diff = compute_whitener_max_abs_diff(planner, whitener_snap)
        if w_diff != 0.0:
            raise RuntimeError(f"Whitener drifted on loaded {arm_name}: {w_diff}")
        info = dict(saved.get("train_info", {}))
        info["reused_checkpoint"] = True
        info["ckpt_path"] = ckpt_path
        print(f"[Train:{arm_name}] Reused existing checkpoint: {ckpt_path}", flush=True)
        return planner, info

    # Unfreeze all planner parameters while keeping whitener strictly frozen
    for p in planner.parameters():
        p.requires_grad_(True)
    for p in planner.whitener.parameters():
        p.requires_grad_(False)

    trainable_params = [p for p in planner.parameters() if p.requires_grad]
    n_trainable = sum(int(p.numel()) for p in trainable_params)

    n_steps = int(step_batch_indices.size(0))
    eff_bs = int(step_batch_indices.size(1))
    warmup_steps = max(1, int(round(0.10 * float(n_steps))))

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(1, warmup_steps))
        prog = float(step_idx - warmup_steps) / float(max(1, n_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    set_seed(int(seed) + 15500)
    planner.train()

    loss_hist: List[float] = []
    micro_flow_hist: List[float] = []
    macro_flow_hist: List[float] = []
    grad_hist: List[float] = []
    log_every = max(1, n_steps // 6)

    for step_i in range(n_steps):
        batch = slice_encoded_turn_batch(train_encoded, step_batch_indices[step_i], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss, m_step = compute_v63_self_rollout_loss(
            planner=planner,
            batch=batch,
            mode=mode,
            rollout_horizon=int(rollout_horizon),
            return_rollout_trace=False,
        )
        if not bool(torch.isfinite(loss).all().item()):
            raise RuntimeError(f"Non-finite loss in {arm_name} at step {step_i}: {loss.item()}")
        loss.backward()
        g_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(grad_clip)).item()
        )
        if not math.isfinite(g_norm):
            raise RuntimeError(f"Non-finite grad norm in {arm_name} at step {step_i}: {g_norm}")
        optimizer.step()
        scheduler.step()

        loss_hist.append(float(m_step["loss_total"]))
        micro_flow_hist.append(float(m_step["loss_micro_flow"]))
        macro_flow_hist.append(float(m_step["loss_macro_flow"]))
        grad_hist.append(g_norm)

        if step_i == 0 or (step_i + 1) == n_steps or ((step_i + 1) % log_every == 0):
            tw = min(25, len(loss_hist))
            print(
                f"[Train:{arm_name}] step {step_i + 1}/{n_steps} "
                f"loss={_safe_mean(loss_hist[-tw:]):.3f} "
                f"mic_flow={_safe_mean(micro_flow_hist[-tw:]):.3f} "
                f"mac_flow={_safe_mean(macro_flow_hist[-tw:]):.3f} "
                f"gnorm={_safe_mean(grad_hist[-tw:]):.3f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    planner.eval()
    for p in planner.parameters():
        p.requires_grad_(False)

    # Verify whitener stayed frozen and weights actually updated
    whitener_diff = compute_whitener_max_abs_diff(planner, whitener_snap)
    if whitener_diff != 0.0:
        raise RuntimeError(f"Whitener buffer drifted during {arm_name}: {whitener_diff}")

    weights_diff = compute_weights_max_abs_diff(
        planner, {f"p:{k}": v for k, v in base_state_dict.items()}
    )
    elapsed_s = float(time.perf_counter() - t0)
    hw = min(20, len(loss_hist))
    tw = min(50, len(loss_hist))
    train_info: Dict[str, Any] = {
        "arm": arm_name,
        "mode": mode,
        "rollout_horizon": int(rollout_horizon if mode == "rollout_3beat" else 1),
        "reused_checkpoint": False,
        "ckpt_path": ckpt_path,
        "n_trainable_params": int(n_trainable),
        "steps": int(n_steps),
        "batch_size": int(eff_bs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "loss_init": _safe_mean(loss_hist[:hw]),
        "loss_final": _safe_mean(loss_hist[-tw:]),
        "micro_flow_final": _safe_mean(micro_flow_hist[-tw:]),
        "macro_flow_final": _safe_mean(macro_flow_hist[-tw:]),
        "grad_norm_mean": _safe_mean(grad_hist),
        "weights_max_abs_diff": float(weights_diff),
        "whitener_max_abs_diff": float(whitener_diff),
        "elapsed_s": elapsed_s,
    }

    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        sd_cpu = {k: v.detach().cpu().clone() for k, v in planner.state_dict().items()}
        tmp = f"{ckpt_path}.tmp.{os.getpid()}"
        torch.save({"planner_state_dict": sd_cpu, "train_info": train_info}, tmp)
        os.replace(tmp, ckpt_path)
        print(f"[Train:{arm_name}] Saved checkpoint to {ckpt_path}", flush=True)

    return planner, train_info


# ---------------------------------------------------------------------------
# 4. Evaluation Helpers: View A (Snapped #150 Parity) & View B (Continuous + T2)
# ---------------------------------------------------------------------------


@contextmanager
def temporary_disable_pointer(planner: Phase5V6ReasoningPlanner) -> Iterator[None]:
    """Non-invasively disable `uses_latent_pointer` during pure generative rollout and restore."""
    orig = bool(planner.uses_latent_pointer)
    planner.uses_latent_pointer = False
    try:
        yield
    finally:
        planner.uses_latent_pointer = orig


@torch.no_grad()
def evaluate_single_step_tf_val(
    planner: Phase5V6ReasoningPlanner,
    val_encoded: Dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    """Measure single-step Teacher-Forced `Val_Micro_Cos`, `Val_Macro_Cos`, and `Val_TF_Loss`."""
    planner.eval()
    n_val = int(val_encoded["ctx_z_raw"].size(0))
    bs = max(1, int(batch_size))
    d_z = int(planner.d_z)

    micro_cos_sum = 0.0
    micro_count = 0
    macro_cos_sum = 0.0
    macro_count = 0
    loss_weighted_sum = 0.0
    total_turns = 0

    for st in range(0, n_val, bs):
        ed = min(st + bs, n_val)
        loc_n = ed - st
        idx = torch.arange(st, ed, dtype=torch.long)
        batch = slice_encoded_turn_batch(val_encoded, idx, device=device)

        # 1. Exact TF loss
        loss_val, _ = compute_v63_self_rollout_loss(
            planner=planner, batch=batch, mode="tf_1step", rollout_horizon=1
        )
        loss_weighted_sum += float(loss_val.detach().item()) * float(loc_n)
        total_turns += loc_n

        # 2. Exact 1-step TF macro & micro cosine to GT
        prefill = planner._encode_prompt_and_prefill(
            prompt_beat_z_raw=batch["prompt_beat_z_raw"],
            prompt_beat_role=batch["prompt_beat_role"],
            prompt_beat_mask=batch["prompt_beat_mask"],
            ctx_z_raw=batch["ctx_z_raw"],
            knowledge_pool=batch["knowledge_pool"],
        )
        h_ctx = prefill["h_ctx"]
        u_ctx = prefill["u_ctx"]
        r_prefill = prefill["r_prefill"]
        prompt_u = prefill["prompt_u"]
        prompt_ctx_h = prefill["prompt_ctx_h"]
        prompt_role = prefill["prompt_role"]
        prompt_mask = prefill["prompt_mask"]
        micro_states = prefill["micro_states"]

        zeros_u = torch.zeros((loc_n, d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((loc_n, int(planner.d_model)), device=device, dtype=torch.float32)
        r_prev_prompt = r_prefill.clone()
        u_last_micro = zeros_u.clone()

        th_z = batch["think_beat_z_raw"]
        th_v = batch["think_beat_valid"]
        if th_z.size(1) > 0 and bool(th_v.any().item()):
            u_th_gt = planner.whitener.whiten_unit(th_z.reshape(-1, d_z)).view(loc_n, th_z.size(1), d_z)
            u_prev_th = zeros_u.clone()
            for t_i in range(th_z.size(1)):
                act_t = th_v[:, t_i]
                if not bool(act_t.any().item()):
                    continue
                _, _, r_p_t, next_mics = planner.step_micro(
                    phase_id=0,
                    h_ctx=h_ctx,
                    h_macro=zeros_h,
                    u_macro=zeros_u,
                    u_prev_beat=u_prev_th,
                    beat_idx=torch.full((loc_n,), t_i, device=device, dtype=torch.long),
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = planner._masked_state_select(act_t, next_mics, micro_states)
                r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_p_t, r_prev_prompt)
                u_prev_th = torch.where(act_t.unsqueeze(-1), u_th_gt[:, t_i], u_prev_th)
                u_last_micro = torch.where(act_t.unsqueeze(-1), u_th_gt[:, t_i], u_last_micro)

        s_z = batch["ans_sent_macro_z_raw"]
        s_v = batch["ans_sent_valid"]
        b_z = batch["ans_beat_z_raw"]
        b_v = batch["ans_beat_valid"]
        s_max = int(s_z.size(1))
        m_max = int(b_z.size(2))

        u_mac_gt = planner.whitener.whiten_unit(s_z.reshape(-1, d_z)).view(loc_n, s_max, d_z)
        u_mic_gt = planner.whitener.whiten_unit(b_z.reshape(-1, d_z)).view(loc_n, s_max, m_max, d_z)

        macro_states = planner.macro_stream.init_state(loc_n, device)
        u_prev_macro = zeros_u.clone()
        u_prev_beat = zeros_u.clone()
        soft_deflator = (
            SoftTurnSpokenSubspaceDeflatorV6(loc_n, d_z, r_max=16, device=device)
            if planner.use_soft_gs
            else None
        )

        for s in range(s_max):
            act_s = s_v[:, s]
            if not bool(act_s.any().item()):
                continue
            r_mac_ctx = r_prev_prompt if planner.uses_r_prev_feedback else r_prefill
            hm_s, mc_s, next_mac = planner.step_macro(
                h_ctx, r_mac_ctx, u_prev_macro, u_last_micro, s, macro_states
            )
            macro_states = planner._masked_state_select(act_s, next_mac, macro_states)
            mu_m, _ = planner.macro_flow_head.predict_prior(
                mc_s, u_prev=(u_prev_macro if s > 0 else None), u_macro=u_ctx
            )
            if soft_deflator is not None and s >= 1:
                mu_m, _ = soft_deflator.soft_deflate(mu_m, alpha=planner.current_soft_gs_alpha())
            u_m_pred = F.normalize(mu_m.float(), p=2, dim=-1, eps=1e-6)
            u_m_gt_s = F.normalize(u_mac_gt[:, s].float(), p=2, dim=-1, eps=1e-6)
            cos_m = (u_m_pred * u_m_gt_s).sum(dim=-1)[act_s]
            macro_cos_sum += float(cos_m.sum().item())
            macro_count += int(act_s.long().sum().item())

            u_mac_s = u_mac_gt[:, s]
            for k in range(m_max):
                act_b = b_v[:, s, k]
                if not bool(act_b.any().item()):
                    continue
                _, mic_c_k, r_p_k, next_mics = planner.step_micro(
                    phase_id=1,
                    h_ctx=h_ctx,
                    h_macro=hm_s,
                    u_macro=u_mac_s,
                    u_prev_beat=u_prev_beat,
                    beat_idx=torch.full((loc_n,), k, device=device, dtype=torch.long),
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = planner._masked_state_select(act_b, next_mics, micro_states)
                r_prev_prompt = torch.where(act_b.unsqueeze(-1), r_p_k, r_prev_prompt)
                mu_b, _ = planner.micro_flow_head.predict_prior(
                    mic_c_k, u_prev=(u_prev_beat if (s > 0 or k > 0) else None), u_macro=u_mac_s
                )
                u_b_pred = F.normalize(mu_b.float(), p=2, dim=-1, eps=1e-6)
                u_b_gt_k = F.normalize(u_mic_gt[:, s, k].float(), p=2, dim=-1, eps=1e-6)
                cos_b = (u_b_pred * u_b_gt_k).sum(dim=-1)[act_b]
                micro_cos_sum += float(cos_b.sum().item())
                micro_count += int(act_b.long().sum().item())

                u_prev_beat = torch.where(act_b.unsqueeze(-1), u_mic_gt[:, s, k], u_prev_beat)
                u_last_micro = torch.where(act_b.unsqueeze(-1), u_mic_gt[:, s, k], u_last_micro)

            u_prev_macro = torch.where(act_s.unsqueeze(-1), u_mac_s, u_prev_macro)
            if soft_deflator is not None:
                soft_deflator.push(u_mac_s, active_mask=act_s)

    return {
        "val_tf_loss": loss_weighted_sum / float(max(1, total_turns)),
        "val_macro_cos": macro_cos_sum / float(max(1, macro_count)),
        "val_micro_cos": micro_cos_sum / float(max(1, micro_count)),
        "n_val_turns": int(total_turns),
        "n_val_macro": int(macro_count),
        "n_val_micro": int(micro_count),
    }


@torch.no_grad()
def precompute_raw_prompt_encodings(
    items: Sequence[Dict[str, Any]],
    planner_ref: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: CharTokenizer,
    device: torch.device,
    max_ctx_len: int = 96,
) -> List[Dict[str, Any]]:
    """Encode prompt beats & 1-slot KB pool ONCE via frozen `P1 v3` (shared across all neural arms!)."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    encoded_list: List[Dict[str, Any]] = []
    for item in items:
        ptxt = str(item["prompt"])
        p_z_raw, p_role, p_mask, ctx_z_raw = planner_ref._encode_prompt_beats_for_rollout(
            prompt_texts=[ptxt],
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            max_ctx_len=max_ctx_len,
            return_micro=False,
        )
        frozen_pool = build_clause_intact_knowledge_pool(
            prompt_texts=[ptxt],
            external_knowledge_texts=None,
            encoder=encoder,
            tokenizer=tokenizer,
            whitener=planner_ref.whitener,
            device=device,
            max_span_tokens=(40 if planner_ref.use_bilingual_chunker else 28),
            pad_token_id=pad_id,
            source_tag="turn_start_frozen",
            use_bilingual_chunker=bool(planner_ref.use_bilingual_chunker),
        )
        encoded_list.append(
            {
                "p_z_raw": p_z_raw.detach().cpu(),
                "p_role": p_role.detach().cpu(),
                "p_mask": p_mask.detach().cpu(),
                "ctx_z_raw": ctx_z_raw.detach().cpu(),
                "kb_span_z_wht": frozen_pool.span_z_wht.detach().cpu(),
                "kb_span_valid": frozen_pool.span_valid.detach().cpu(),
            }
        )
    return encoded_list


@torch.no_grad()
def run_neural_arm_closed_loop_rollout(
    arm_name: str,
    planner: Phase5V6ReasoningPlanner,
    items: Sequence[Dict[str, Any]],
    raw_prompt_encodings: Sequence[Dict[str, Any]],
    thresholds: Dict[str, float],
    device: torch.device,
    snap_to_bank: bool = True,
    snap_bank_macro: Optional[ManifoldSnapBank] = None,
    snap_bank_micro: Optional[ManifoldSnapBank] = None,
    bank_texts_macro: Optional[Sequence[str]] = None,
    bank_texts_micro: Optional[Sequence[str]] = None,
    max_think_beats: int = 4,
    max_ans_sentences: int = 4,
    max_ans_beats_per_sent: int = 8,
    max_ans_total_beats: int = 12,
    flow_steps: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run TRUE step-by-step closed-loop rollout for a `v6.3` planner (View A snapped OR View B continuous)."""
    planner.eval()
    d_z = int(planner.d_z)
    d_model = int(planner.d_model)
    zeros_u = torch.zeros((1, d_z), device=device, dtype=torch.float32)
    zeros_h = torch.zeros((1, d_model), device=device, dtype=torch.float32)

    rows: List[Dict[str, Any]] = []
    for idx, (item, enc) in enumerate(zip(items, raw_prompt_encodings)):
        item_seed = int(seed) + idx
        set_seed(item_seed)
        rb_gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
        if rb_gen is not None:
            rb_gen.manual_seed(item_seed)

        p_z_raw = enc["p_z_raw"].to(device)
        p_role = enc["p_role"].to(device)
        p_mask = enc["p_mask"].to(device)
        ctx_z_raw = enc["ctx_z_raw"].to(device)
        kb_pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=enc["kb_span_z_wht"].to(device),
            span_valid=enc["kb_span_valid"].to(device),
            span_tokens=torch.zeros((1, enc["kb_span_valid"].size(1), 1, 1), device=device, dtype=torch.float32),
            span_ids=torch.zeros((1, enc["kb_span_valid"].size(1), 1), device=device, dtype=torch.long),
            span_tok_mask=torch.zeros((1, enc["kb_span_valid"].size(1), 1), device=device, dtype=torch.bool),
            source_tag="turn_start_frozen",
        )

        # Compute THIS planner's own unfrozen prefill!
        pf = planner._encode_prompt_and_prefill(
            prompt_beat_z_raw=p_z_raw,
            prompt_beat_role=p_role,
            prompt_beat_mask=p_mask,
            ctx_z_raw=ctx_z_raw,
            knowledge_pool=kb_pool,
        )
        h_ctx = pf["h_ctx"]
        u_ctx = pf["u_ctx"]
        h_prefill = pf["h_prefill"]
        r_prefill = pf["r_prefill"]
        prompt_u = pf["prompt_u"]
        prompt_ctx_h = pf["prompt_ctx_h"]
        prompt_role = pf["prompt_role"]
        prompt_mask = pf["prompt_mask"]
        micro_states = pf["micro_states"]

        tabu_macro_ids: Set[int] = set()
        tabu_micro_ids: Set[int] = set()

        # 1. Adaptive <think> phase
        p_need_think = float(
            torch.sigmoid(planner.predict_need_think_logit(h_prefill, r_prefill, u_ctx))[0].item()
        )
        do_think = p_need_think >= float(thresholds["need_think_threshold"])
        r_prev_prompt = r_prefill.clone()
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        actual_think_beats = 0

        if do_think and int(max_think_beats) > 0:
            for t_th in range(int(max_think_beats)):
                h_micro_t, micro_cond_t, r_prompt_t, micro_states = planner.step_micro(
                    phase_id=0,
                    h_ctx=h_ctx,
                    h_macro=zeros_h,
                    u_macro=zeros_u,
                    u_prev_beat=u_prev_think,
                    beat_idx=torch.tensor([t_th], device=device, dtype=torch.long),
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                r_prev_prompt = r_prompt_t
                th_out = planner.micro_flow_head.sample(
                    micro_cond_t,
                    planner.whitener,
                    u_prev=(u_prev_think if t_th > 0 else None),
                    u_macro=None,
                    steps=int(flow_steps),
                    deterministic=False,
                    generator=rb_gen,
                )
                u_th_raw = th_out["u_pred"]
                if snap_to_bank and snap_bank_micro is not None:
                    res_th = snap_bank_micro.query_1nn(
                        u_th_raw.detach().cpu(),
                        space="principal_128",
                        tabu_ids=tabu_micro_ids,
                        chunk_size=16384,
                    )
                    tabu_micro_ids.add(int(res_th["nn_idx"][0].item()))
                    u_fb_th = res_th["u_nn_full"].float().to(device)
                else:
                    u_fb_th = u_th_raw

                actual_think_beats += 1
                th_stop_prob = float(
                    torch.sigmoid(
                        planner.predict_think_stop_logit(
                            h_micro_t, r_prompt_t, u_fb_th, u_ctx, u_prev_think, t_th
                        )
                    )[0].item()
                )
                u_prev_think = u_fb_th
                u_last_think = u_fb_th
                if th_stop_prob >= float(thresholds["think_stop_threshold"]):
                    break

        # 2. <answer> phase (TRUE closed-loop feedback!)
        macro_states = planner.macro_stream.init_state(1, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = u_last_think.clone()
        u_prev_ans = zeros_u.clone()
        u_cum_sum = zeros_u.clone()

        soft_deflator = (
            SoftTurnSpokenSubspaceDeflatorV6(1, d_z, r_max=16, device=device)
            if planner.use_soft_gs
            else None
        )

        sent_idx = 0
        beat_in_sent = 0
        needs_new_macro = True
        turn_stopped = False
        h_macro_cur = zeros_h.clone()
        u_macro_cur = zeros_u.clone()
        turn_stop_prob_cur = 0.0

        ans_texts: List[str] = []
        ans_u_trace: List[torch.Tensor] = []
        ans_bank_ids: List[int] = []
        macro_texts: List[str] = []
        macro_bank_ids: List[int] = []

        for t_beat in range(int(max_ans_total_beats)):
            if turn_stopped:
                break
            if needs_new_macro:
                r_macro_ctx = r_prev_prompt if planner.uses_r_prev_feedback else r_prefill
                h_macro_cur, mc, macro_states = planner.step_macro(
                    h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, sent_idx, macro_states
                )
                m_out = planner.macro_flow_head.sample(
                    mc,
                    planner.whitener,
                    u_prev=(u_prev_macro if sent_idx > 0 else None),
                    u_macro=u_ctx,
                    steps=int(flow_steps),
                    deterministic=False,
                    generator=rb_gen,
                )
                u_m_pred = m_out["u_pred"]
                if soft_deflator is not None and sent_idx >= 1:
                    u_m_pred, _ = soft_deflator.soft_deflate(
                        u_m_pred, alpha=planner.current_soft_gs_alpha()
                    )

                if snap_to_bank and snap_bank_macro is not None and bank_texts_macro is not None:
                    res_m = snap_bank_macro.query_1nn(
                        u_m_pred.detach().cpu(),
                        space="principal_128",
                        tabu_ids=tabu_macro_ids,
                        chunk_size=16384,
                    )
                    bid_m = int(res_m["nn_idx"][0].item())
                    tabu_macro_ids.add(bid_m)
                    macro_bank_ids.append(bid_m)
                    macro_texts.append(str(bank_texts_macro[bid_m]).strip())
                    u_macro_cur = res_m["u_nn_full"].float().to(device)
                else:
                    u_macro_cur = u_m_pred

                turn_stop_prob_cur = float(
                    torch.sigmoid(
                        planner.predict_turn_stop_logit(
                            h_macro_cur, u_macro_cur, u_ctx, u_prev_macro, sent_idx
                        )
                    )[0].item()
                )
                u_cum_sum = zeros_u.clone()
                needs_new_macro = False

            b_idx_t = torch.tensor(
                [min(beat_in_sent, int(planner.max_beats_per_sent) - 1)],
                device=device,
                dtype=torch.long,
            )
            h_micro, micro_cond, r_prompt, micro_states = planner.step_micro(
                phase_id=1,
                h_ctx=h_ctx,
                h_macro=h_macro_cur,
                u_macro=u_macro_cur,
                u_prev_beat=u_prev_ans,
                beat_idx=b_idx_t,
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            r_prev_prompt = r_prompt

            b_out = planner.micro_flow_head.sample(
                micro_cond,
                planner.whitener,
                u_prev=(u_prev_ans if t_beat > 0 else None),
                u_macro=u_macro_cur,
                steps=int(flow_steps),
                deterministic=False,
                generator=rb_gen,
            )
            u_b_pred = b_out["u_pred"]
            if snap_to_bank and snap_bank_micro is not None and bank_texts_micro is not None:
                res_b = snap_bank_micro.query_1nn(
                    u_b_pred.detach().cpu(),
                    space="principal_128",
                    tabu_ids=tabu_micro_ids,
                    chunk_size=16384,
                )
                bid_b = int(res_b["nn_idx"][0].item())
                tabu_micro_ids.add(bid_b)
                ans_bank_ids.append(bid_b)
                ans_texts.append(str(bank_texts_micro[bid_b]).strip())
                u_fb = res_b["u_nn_full"].float().to(device)
            else:
                u_fb = u_b_pred

            ans_u_trace.append(u_fb[0].detach().cpu().float())

            u_prev_cum = u_cum_sum.clone()
            u_cum_sum = u_cum_sum + u_fb
            fuel = planner.compute_fuel_gauge_features(
                u_curr=u_fb,
                u_cum_sum=u_cum_sum,
                u_prev_cum_sum=u_prev_cum,
                u_macro=u_macro_cur,
                u_prev=u_prev_ans,
                beat_idx=torch.tensor([beat_in_sent], device=device, dtype=torch.long),
            )
            bs_prob = float(torch.sigmoid(planner.predict_beat_stop_logit(h_micro, fuel))[0].item())

            u_prev_ans = u_fb
            u_last_micro = u_fb

            b_stop = (bs_prob >= float(thresholds["beat_stop_threshold"])) or (
                beat_in_sent + 1 >= int(max_ans_beats_per_sent)
            )
            if b_stop:
                if soft_deflator is not None:
                    u_push = (
                        F.normalize(u_cum_sum, p=2, dim=-1, eps=1e-6)
                        if float(u_cum_sum.norm(p=2, dim=-1).item()) > 1e-4
                        else u_macro_cur
                    )
                    soft_deflator.push(u_push)
                if (turn_stop_prob_cur >= float(thresholds["turn_stop_threshold"])) or (
                    sent_idx + 1 >= int(max_ans_sentences)
                ):
                    turn_stopped = True
                else:
                    u_prev_macro = u_macro_cur.clone()
                    sent_idx += 1
                    beat_in_sent = 0
                    needs_new_macro = True
            else:
                beat_in_sent += 1

        lang = str(item.get("lang", "en"))
        sep = "" if lang == "zh" else " "
        full_text = sep.join(t for t in ans_texts if t).strip() if snap_to_bank else ""
        rows.append(
            {
                "tag": str(item["tag"]),
                "lang": lang,
                "domain": str(item.get("domain", "general")),
                "prompt": str(item["prompt"]),
                "gt_text": str(item["gt_text"]),
                "answer_text": full_text,
                "ans_beats": ans_texts,
                "macro_texts": macro_texts,
                "ans_u_trace": ans_u_trace,
                "ans_bank_ids": ans_bank_ids,
                "macro_bank_ids": macro_bank_ids,
                "ans_is_ptr": [False for _ in ans_u_trace],
                "u_ctx": u_ctx[0].detach().cpu().float(),
                "actual_think_beats": int(actual_think_beats),
                "n_ans_beats": len(ans_u_trace),
                "turn_stopped": bool(turn_stopped),
            }
        )
    return rows


@torch.no_grad()
def evaluate_continuous_latent_rows(
    arm_name: str,
    rows: Sequence[Dict[str, Any]],
    u_ref_wht_all: torch.Tensor,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute View B pure continuous closed-loop latent metrics on `Val-64`."""
    n = len(rows)
    u_ref_w = F.normalize(u_ref_wht_all.detach().cpu().float(), p=2, dim=-1, eps=1e-6)

    mean_vecs: List[torch.Tensor] = []
    per_turn_cos = torch.zeros((n,), dtype=torch.float32)
    trap_adj_gt085: List[float] = []
    trap_prev_gt_ref: List[float] = []
    adj_cos_vals: List[float] = []

    for i, r in enumerate(rows):
        tr = r["ans_u_trace"]
        u_ref_i = u_ref_w[i]
        if tr:
            stacked = F.normalize(torch.stack(tr, dim=0).float(), p=2, dim=-1, eps=1e-6)
            u_mean = F.normalize(stacked.mean(dim=0), p=2, dim=-1, eps=1e-6)
        else:
            u_mean = F.normalize(r["u_ctx"].float(), p=2, dim=-1, eps=1e-6)
        mean_vecs.append(u_mean)
        per_turn_cos[i] = float((u_mean * u_ref_i).sum().item())

        for t in range(1, len(tr)):
            u_cur = F.normalize(tr[t].float(), p=2, dim=-1, eps=1e-6)
            u_prv = F.normalize(tr[t - 1].float(), p=2, dim=-1, eps=1e-6)
            c_prev = float((u_cur * u_prv).sum().item())
            c_ref = float((u_cur * u_ref_i).sum().item())
            adj_cos_vals.append(c_prev)
            trap_adj_gt085.append(1.0 if c_prev > 0.85 else 0.0)
            trap_prev_gt_ref.append(1.0 if c_prev > c_ref else 0.0)

    u_mean_mat = torch.stack(mean_vecs, dim=0) if mean_vecs else torch.zeros((0, u_ref_w.size(-1)))
    sim_w = torch.matmul(u_mean_mat, u_ref_w.T) if n > 0 else torch.zeros((0, 0))
    gt_texts = [str(r["gt_text"]) for r in rows]
    r1_flags = torch.zeros((n,), dtype=torch.float32)
    for i in range(n):
        ranked = torch.argsort(sim_w[i], descending=True).tolist()
        if ranked and (ranked[0] == i or gt_texts[ranked[0]] == gt_texts[i]):
            r1_flags[i] = 1.0

    return {
        "arm": arm_name,
        "n_turns": int(n),
        "cl_cos_to_gt_ci": bootstrap_ci(per_turn_cos, n_boot=n_boot, seed=seed),
        "cl_cos_to_gt": float(per_turn_cos.mean().item()) if n > 0 else 0.0,
        "latent_sem_r1": float(r1_flags.mean().item()) if n > 0 else 0.0,
        "cl_trap_adj_gt085": _safe_mean(trap_adj_gt085),
        "cl_trap_prev_gt_ref": _safe_mean(trap_prev_gt_ref),
        "mean_adj_cos": _safe_mean(adj_cos_vals),
        "mean_stop_beat": _safe_mean([float(r["n_ans_beats"]) for r in rows]),
        "runaway_rate": _safe_mean([0.0 if r["turn_stopped"] else 1.0 for r in rows]),
    }


@torch.no_grad()
def decode_4_showcases_with_t2_oraclegt(
    arm_name: str,
    planner: Phase5V6ReasoningPlanner,
    showcase_4: Sequence[Dict[str, Any]],
    left_bundle_t2: Dict[str, Any],
    encoder: Any,
    tokenizer: CharTokenizer,
    thresholds: Dict[str, float],
    k_simplex_candidates: int = 4,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    flow_steps: int = 8,
    max_think_beats: int = 4,
    max_ans_sentences: int = 2,
    max_ans_beats_per_sent: int = 4,
    max_ans_total_beats: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Decode continuous closed-loop beats on the 4 fixed Chinese showcases via `T2_OracleGT_B1`."""
    planner.eval()
    prompts = [str(it["prompt"]) for it in showcase_4]
    with temporary_disable_pointer(planner):
        roll = planner.rollout_reasoning_closed_loop(
            prompt_texts=prompts,
            left_brain_bundle=left_bundle_t2,
            encoder=encoder,
            tokenizer=tokenizer,
            force_zero_think=False,
            need_think_threshold=float(thresholds["need_think_threshold"]),
            think_stop_threshold=float(thresholds["think_stop_threshold"]),
            max_think_beats=int(max_think_beats),
            max_ans_sentences=int(max_ans_sentences),
            max_ans_beats_per_sent=int(max_ans_beats_per_sent),
            max_ans_total_beats=int(max_ans_total_beats),
            beat_stop_threshold=float(thresholds["beat_stop_threshold"]),
            turn_stop_threshold=float(thresholds["turn_stop_threshold"]),
            # Bug Fix / #155 Continuous Rollout Feedback Mode:
            # (1) Problem: `rollout_reasoning_closed_loop` only accepts `"p1_reencode"` or `"latent_direct"`.
            # (2) Resolution: Pass `"latent_direct"` so continuous predicted `u_pred_curr` beats feed back
            #     directly while decoding every beat verbatim through `T2_OracleGT_B1`.
            # (3) Caveat: Keep `coarse_proj_k=None` and `v46_model=None` so Left Brain stays pure `T2_OracleGT_B1`.
            feedback_mode="latent_direct",
            decode_think_beats=False,
            k_simplex_candidates=max(1, int(k_simplex_candidates)),
            num_rounds=max(1, int(num_rounds)),
            ode_steps_per_round=max(1, int(ode_steps_per_round)),
            flow_steps=int(flow_steps),
            max_ctx_len=96,
            max_active_len=192,
            deterministic_right_brain=False,
            seed=int(seed) + 15555,
            coarse_proj_k=None,
        )

    out: List[Dict[str, Any]] = []
    for i, it in enumerate(showcase_4):
        txt = str(roll["natural_texts"][i])
        rt_vals = [
            float(tr["rt_cos"][i].item())
            for tr in roll["beat_traces"]
            if bool(tr["active_mask"][i].item())
        ] or [float(tr["rt_cos"][i].item()) for tr in roll["beat_traces"]]
        out.append(
            {
                "arm": arm_name,
                "tag": str(it["tag"]),
                "title": str(it["title"]),
                "prompt": str(it["prompt"]),
                "gt_text": str(it["gt_text"]),
                "t2_decoded_text": txt,
                "spoken_beats": list(roll["spoken_natural_beats"][i]),
                "n_beats": len(roll["spoken_natural_beats"][i]),
                "mean_rt_cos": _safe_mean(rt_vals),
                "non_stutter": float(non_stutter_rate(txt)),
                "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(txt)),
                "utf8_valid": ("\ufffd" not in txt),
            }
        )
    return out


def compute_v63_paired_arm_deltas(
    per_turn_by_arm: Dict[str, Dict[str, torch.Tensor]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired 95% bootstrap CIs across all Task #155 arm pairs (exact `#150` formula)."""
    out: Dict[str, Any] = {}
    for idx, (tag, na, nb) in enumerate(PAIRED_COMPARISON_SPECS):
        if na not in per_turn_by_arm or nb not in per_turn_by_arm:
            continue
        pa = per_turn_by_arm[na]
        pb = per_turn_by_arm[nb]
        ev = pa["ent_valid"] & pb["ent_valid"]
        nv = pa["novel_valid"] & pb["novel_valid"]
        mv = pa["num_valid"] & pb["num_valid"]
        out[tag] = {
            "a": na,
            "b": nb,
            "ans_ent_rec": paired_bootstrap_delta(
                pa["ent"][ev], pb["ent"][ev], n_boot=n_boot, seed=seed + idx * 10
            ),
            "novel_ans_ent_rec": paired_bootstrap_delta(
                pa["novel"][nv], pb["novel"][nv], n_boot=n_boot, seed=seed + idx * 10 + 1
            ),
            "ans_num_rec": paired_bootstrap_delta(
                pa["num"][mv], pb["num"][mv], n_boot=n_boot, seed=seed + idx * 10 + 2
            ),
            "gen_gt_cos": paired_bootstrap_delta(
                pa["cos"], pb["cos"], n_boot=n_boot, seed=seed + idx * 10 + 3
            ),
            "sem_r1": paired_bootstrap_delta(
                pa["r1"], pb["r1"], n_boot=n_boot, seed=seed + idx * 10 + 4
            ),
        }
    return out


# ---------------------------------------------------------------------------
# 5. Automated Verdict & Markdown Report Formatter
# ---------------------------------------------------------------------------


def compute_v63_rollout3_verdict(
    view_a_metrics: Dict[str, Dict[str, Any]],
    view_a_paired: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Emit clear binary/ternary verdict strictly from paired 95% CIs vs `Ref_B1a` & `Arm_TF_1Step`."""
    r3_m = view_a_metrics["Arm_Rollout_3Beat"]
    tf_m = view_a_metrics["Arm_TF_1Step"]
    frz_m = view_a_metrics["Arm_Frozen_v63"]
    b1a_m = view_a_metrics["Ref_B1a_PromptSim_1NN"]

    d_r3_b1a = view_a_paired["Arm_Rollout_3Beat_minus_Ref_B1a"]
    d_r3_tf = view_a_paired["Arm_Rollout_3Beat_minus_Arm_TF_1Step"]
    d_r3_frz = view_a_paired["Arm_Rollout_3Beat_minus_Arm_Frozen_v63"]

    r3_sem = float(r3_m["sem_r1"])
    b1a_sem = float(b1a_m["sem_r1"])
    tf_sem = float(tf_m["sem_r1"])
    frz_sem = float(frz_m["sem_r1"])
    anti_hub_ok = float(r3_m["top10_hub_share"]) < 0.25

    beats_b1a_sem_sig = bool(
        (r3_sem > b1a_sem)
        and (float(d_r3_b1a["sem_r1"]["ci_low"]) > 0.0)
        and (float(d_r3_tf["sem_r1"]["delta"]) >= 0.0)
        and anti_hub_ok
    )
    improves_over_tf_sig = bool(
        (float(d_r3_tf["sem_r1"]["ci_low"]) > 0.0)
        or (float(d_r3_tf["novel_ans_ent_rec"]["ci_low"]) > 0.0)
        or (float(d_r3_tf["ans_ent_rec"]["ci_low"]) > 0.0)
        or (float(d_r3_tf["gen_gt_cos"]["ci_low"]) > 0.0)
    )

    if beats_b1a_sem_sig:
        code = "PASS_ROLLOUT3_BEATS_B1A"
        summary = (
            f"Unfrozen 3-beat on-policy self-rollout achieves Val-64 SemR@1={_fmt_pct(r3_sem)} "
            f"and SIGNIFICANTLY beats Ref_B1a ({_fmt_pct(b1a_sem)}, paired 95% CI > 0) while "
            f"matching/beating Arm_TF_1Step ({_fmt_pct(tf_sem)}) with healthy anti-hubness "
            f"(Top10Hub={_fmt_pct(float(r3_m['top10_hub_share']))})."
        )
    elif improves_over_tf_sig:
        code = "PARTIAL_IMPROVES_OVER_TF_STILL_BELOW_B1A"
        summary = (
            f"Unfrozen 3-beat self-rollout SIGNIFICANTLY improves over Arm_TF_1Step "
            f"(SemR@1 {_fmt_pct(tf_sem)} -> {_fmt_pct(r3_sem)}, "
            f"Δ={100.0 * float(d_r3_tf['sem_r1']['delta']):+.1f}pp), yet still fails to clear "
            f"Ref_B1a ({_fmt_pct(b1a_sem)}) with 95% CI > 0 — proving self-rollout BPTT reduces "
            f"exposure bias, while further horizon/scale/architecture work is needed to surpass B1a."
        )
    else:
        code = "FAIL_ROLLOUT3_INSUFFICIENT"
        summary = (
            f"Unfrozen 3-beat self-rollout (SemR@1={_fmt_pct(r3_sem)}) neither significantly beats "
            f"Ref_B1a ({_fmt_pct(b1a_sem)}) nor significantly improves over Arm_TF_1Step "
            f"({_fmt_pct(tf_sem)}) or Arm_Frozen_v63 ({_fmt_pct(frz_sem)}) on paired 95% CI — "
            f"proving 3-beat self-rollout on 3.6k turns is insufficient to cure v6.3 closed-loop drift."
        )

    return {
        "verdict_code": code,
        "summary": summary,
        "beats_b1a_sem_sig": beats_b1a_sem_sig,
        "improves_over_tf_sig": improves_over_tf_sig,
        "anti_hub_ok": anti_hub_ok,
        "val64_sem_r1": {
            "Ref_B1a_PromptSim_1NN": b1a_sem,
            "Arm_Frozen_v63": frz_sem,
            "Arm_TF_1Step": tf_sem,
            "Arm_Rollout_3Beat": r3_sem,
        },
        "delta_r3_minus_b1a_sem_r1": float(d_r3_b1a["sem_r1"]["delta"]),
        "delta_r3_minus_tf_sem_r1": float(d_r3_tf["sem_r1"]["delta"]),
        "delta_r3_minus_frz_sem_r1": float(d_r3_frz["sem_r1"]["delta"]),
    }


def _fmt_delta_pct(d: Dict[str, Any]) -> str:
    star = "*" if d.get("ci_excludes_zero") else ""
    return (
        f"`{100.0 * float(d['delta']):+.1f}pp{star}` "
        f"[`{100.0 * float(d['ci_low']):+.1f}`, `{100.0 * float(d['ci_high']):+.1f}`]"
    )


def _fmt_delta_f3(d: Dict[str, Any]) -> str:
    star = "*" if d.get("ci_excludes_zero") else ""
    return f"`{float(d['delta']):+.3f}{star}` [`{float(d['ci_low']):+.3f}`, `{float(d['ci_high']):+.3f}`]"


def _clean_md_trunc(text: str, max_chars: int = 280) -> str:
    # Bug Fix / #155 Markdown Cell Truncation Helper:
    # (1) Problem: `_clean_md_cell(text)` in `callosum_manifold_snap_probe` accepts only 1 argument.
    # (2) Resolution: Wrap `_clean_md_cell` and apply explicit `max_chars` truncation locally.
    # (3) Caveat: Keeps showcase tables readable without breaking Markdown pipe delimiters.
    s = _clean_md_cell(text)
    return (s[: max_chars - 3] + "...") if len(s) > int(max_chars) else s


def format_v63_rollout3_markdown_report(report: Dict[str, Any]) -> str:
    """Format Task #155 report into concise, side-by-side Markdown."""
    meta = report["meta"]
    verdict = report["verdict"]
    tr_tf = report["training"]["Arm_TF_1Step"]
    tr_r3 = report["training"]["Arm_Rollout_3Beat"]
    va = report["view_a_snapped_val64"]
    vb = report["view_b_continuous_val64"]
    tf_val = report["single_step_tf_val"]
    sc = report["showcases_4_zh"]

    lines: List[str] = [
        "# Phase 5 v6.3 Unfrozen 3-Beat On-Policy Self-Rollout Probe (#155)",
        "",
        f"- **Device**: `{meta['device']}` | **Seed**: `{meta['seed']}` | "
        f"**Steps**: `{meta['steps']}` | **BatchSize**: `{meta['batch_size']}` | "
        f"**LR**: `{meta['lr']:.1e}` | **Rollout Horizon**: `{meta['rollout_horizon']}` | "
        f"**Elapsed**: `{float(meta['total_elapsed_s']):.1f}s`",
        f"- **Split Integrity**: Train `{meta['n_train_turns']}` turns / Val `{meta['n_val_turns']}` turns "
        f"(prompt overlap = `{meta['prompt_overlap']}`) | Train Bank: `micro={meta['n_bank_micro']}`, `macro={meta['n_bank_macro']}`",
        f"- **Integrity Locks**: `Frozen_v63 max_abs_diff = {meta['frozen_v63_max_abs_diff']:.1e}` | "
        f"`TF_1Step weights_diff = {tr_tf['weights_max_abs_diff']:.3e}` (`whitener={tr_tf['whitener_max_abs_diff']:.1e}`) | "
        f"`Rollout_3Beat weights_diff = {tr_r3['weights_max_abs_diff']:.3e}` (`whitener={tr_r3['whitener_max_abs_diff']:.1e}`) | "
        f"`T2_OracleGT #098 base_diff = {meta['left_brain_base_max_abs_diff']:.1e}`",
        "",
        "## 0. Automated Verdict",
        "",
        f"- **Verdict**: **`{verdict['verdict_code']}`**",
        f"- **Summary**: {verdict['summary']}",
        "",
        "## 1. Controlled Unfrozen Training Summary (Identical Seed, Data & Batch Schedule)",
        "",
        "| Arm | Mode | Horizon | Steps | `loss_init` | `loss_final` | `mic_flow_final` | `mac_flow_final` | `weights_max_diff` | `elapsed_s` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `Arm_TF_1Step` | `{tr_tf['mode']}` | `1` | `{tr_tf['steps']}` | `{tr_tf['loss_init']:.3f}` | "
        f"`{tr_tf['loss_final']:.3f}` | `{tr_tf['micro_flow_final']:.3f}` | `{tr_tf['macro_flow_final']:.3f}` | "
        f"`{tr_tf['weights_max_abs_diff']:.3e}` | `{tr_tf['elapsed_s']:.1f}s` |",
        f"| `Arm_Rollout_3Beat` | `{tr_r3['mode']}` | `{tr_r3['rollout_horizon']}` | `{tr_r3['steps']}` | `{tr_r3['loss_init']:.3f}` | "
        f"`{tr_r3['loss_final']:.3f}` | `{tr_r3['micro_flow_final']:.3f}` | `{tr_r3['macro_flow_final']:.3f}` | "
        f"`{tr_r3['weights_max_abs_diff']:.3e}` | `{tr_r3['elapsed_s']:.1f}s` |",
        "",
        "## 2. View A — Exact `#150` Snapped Closed-Loop Scorecard (`Val-64`, Direct Apples-to-Apples vs `Ref_B1a`)",
        "",
        "| Arm | **`64-way SemR@1`** | `AnsEntRec` | **`NovelAnsEntRec`** | `AnsNumRec` | `Gen-GT Cos` | `CL_Trap` | `Top10Hub` | `UniqSnap` | `Beats` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aname in ARM_NAMES_ALL:
        m = va["metrics"][aname]
        lines.append(
            f"| `{aname}` | **`{_fmt_pct(m['sem_r1'])}`** | `{_fmt_pct(m['ans_ent_rec_micro'])}` | "
            f"**`{_fmt_pct(m['novel_ans_ent_rec_micro'])}`** | `{_fmt_pct(m['ans_num_rec_micro'])}` | "
            f"`{m['gen_gt_cos_ci']['mean']:.3f}` | `{_fmt_pct(m['cl_trap'])}` | "
            f"`{_fmt_pct(m['top10_hub_share'])}` | `{_fmt_pct(m['unique_snap_ratio'])}` | `{m['mean_ans_beats']:.1f}` |"
        )

    lines += [
        "",
        "### View A Paired Bootstrap 95% CIs (`*` = 95% CI excludes 0)",
        "",
        "| Comparison (`A - B`) | **`Δ SemR@1`** | `Δ AnsEntRec` | **`Δ NovelAnsEntRec`** | `Δ AnsNumRec` | `Δ Gen-GT Cos` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag, d in va["paired_deltas"].items():
        lines.append(
            f"| `{tag}` | **{_fmt_delta_pct(d['sem_r1'])}** | {_fmt_delta_pct(d['ans_ent_rec'])} | "
            f"**{_fmt_delta_pct(d['novel_ans_ent_rec'])}** | {_fmt_delta_pct(d['ans_num_rec'])} | "
            f"{_fmt_delta_f3(d['gen_gt_cos'])} |"
        )

    lines += [
        "",
        "## 3. View B — Pure Continuous Closed-Loop Latent Metrics (`Val-64`) & Single-Step TF Val Sanity",
        "",
        "| Arm | `CL_Cos_to_GT` | `64-way Latent SemR@1` | `CL_Trap (adj>0.85)` | `CL_Trap (prev>ref)` | `MeanStopBeat` | `RunawayRate` | `TF Val_Micro_Cos` | `TF Val_Macro_Cos` | `TF Val_Loss` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aname in NEURAL_ARM_NAMES:
        mb = vb["metrics"][aname]
        mt = tf_val[aname]
        lines.append(
            f"| `{aname}` | `{mb['cl_cos_to_gt']:.3f}` | `{_fmt_pct(mb['latent_sem_r1'])}` | "
            f"`{_fmt_pct(mb['cl_trap_adj_gt085'])}` | `{_fmt_pct(mb['cl_trap_prev_gt_ref'])}` | "
            f"`{mb['mean_stop_beat']:.1f}` | `{_fmt_pct(mb['runaway_rate'])}` | "
            f"`{mt['val_micro_cos']:.3f}` | `{mt['val_macro_cos']:.3f}` | `{mt['val_tf_loss']:.3f}` |"
        )

    lines += [
        "",
        "## 4. 4 Fixed Chinese Showcase Prompts — Side-by-Side (1-NN Snapped & `T2_OracleGT_B1` Continuous Decode)",
        "",
    ]
    for ex in sc:
        lines.append(f"### `{ex['tag']}` — {ex['title']}")
        lines.append(f"- **Prompt**: `{_clean_md_trunc(ex['prompt'], 280)}`")
        lines.append(f"- **GT / Ref**: `{_clean_md_trunc(ex['gt_text'], 280)}`")
        lines.append(
            f"- **`Ref_B1a_PromptSim_1NN` (Bank 1-NN)**: `{_clean_md_trunc(ex['snapped']['Ref_B1a_PromptSim_1NN'], 280)}`"
        )
        for aname in NEURAL_ARM_NAMES:
            snap_txt = _clean_md_trunc(ex["snapped"][aname], 260)
            t2_entry = ex["t2_continuous"][aname]
            t2_txt = _clean_md_trunc(t2_entry["t2_decoded_text"], 260)
            lines.append(f"- **`{aname}` [View A Snapped]**: `{snap_txt}`")
            lines.append(
                f"- **`{aname}` [View B `T2_OracleGT_B1`]** (RT=`{t2_entry['mean_rt_cos']:.3f}`, "
                f"beats=`{t2_entry['n_beats']}`): `{t2_txt}`"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI & Main Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unfrozen Phase 5 v6.3 3-Beat On-Policy Self-Rollout Probe (Task #155)"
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
        "--oracle_t2_ckpt",
        type=str,
        default="checkpoints/pure_mask_t2_diag_148/t2_oraclegt_b1_lora.pt",
    )
    p.add_argument(
        "--data_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument(
        "--state_cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/callosum_v0_states_cache.pt",
    )
    p.add_argument(
        "--encoded_turns_cache",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/v63_encoded_turns_155.pt",
    )
    p.add_argument(
        "--ckpt_dir",
        type=str,
        default="checkpoints/v63_rollout3_155",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/v63_rollout3_155",
    )

    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--rollout_horizon", type=int, default=3)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--rebuild_turns_cache", action="store_true")

    p.add_argument("--n_val_turns", type=int, default=400)
    p.add_argument("--n_cl_val", type=int, default=64)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--k_simplex_candidates", type=int, default=4)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--sample_temp", type=float, default=0.55)
    p.add_argument("--top_k", type=int, default=12)
    p.add_argument("--n_boot", type=int, default=1000)

    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p


def _build_synthetic_train_bank_and_meta(
    train_recs: Sequence[Dict[str, Any]],
    train_encoded: Dict[str, torch.Tensor],
    whitener: Any,
    tokenizer: CharTokenizer,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, Any]], torch.Tensor, List[str]]:
    """Build synthetic Train micro/macro banks & metadata strictly for `--smoke` mode."""
    _ = tokenizer
    s_z = train_encoded["ans_sent_macro_z_raw"].float()
    s_v = train_encoded["ans_sent_valid"].bool()
    b_z = train_encoded["ans_beat_z_raw"].float()
    b_v = train_encoded["ans_beat_valid"].bool() & s_v.unsqueeze(-1)
    ctx_z = train_encoded["ctx_z_raw"].float()

    u_ctx_all = whitener.whiten_unit(ctx_z).detach().cpu().float()
    u_mac_list: List[torch.Tensor] = []
    u_mic_list: List[torch.Tensor] = []
    u_mic_ctx_list: List[torch.Tensor] = []
    mic_meta_aligned: List[Dict[str, Any]] = []
    mac_texts_aligned: List[str] = []

    for tid in range(len(train_recs)):
        ans_sents = list(train_recs[tid]["ans_sents"])
        step_in_phase = 0
        for s in range(int(s_v.size(1))):
            if not bool(s_v[tid, s].item()):
                continue
            sent_txt = str(ans_sents[min(s, len(ans_sents) - 1)]).strip()
            u_m = whitener.whiten_unit(s_z[tid, s : s + 1]).detach().cpu().float()[0]
            u_mac_list.append(u_m)
            mac_texts_aligned.append(sent_txt)
            for k in range(int(b_v.size(2))):
                if not bool(b_v[tid, s, k].item()):
                    continue
                u_b = whitener.whiten_unit(b_z[tid, s, k : k + 1]).detach().cpu().float()[0]
                u_mic_list.append(u_b)
                u_mic_ctx_list.append(u_ctx_all[tid])
                mic_meta_aligned.append(
                    {
                        "turn_id": tid,
                        "phase": "ans",
                        "sent_idx": s,
                        "step_in_phase": step_in_phase,
                        "text": sent_txt,
                    }
                )
                step_in_phase += 1

    u_mic_t = F.normalize(torch.stack(u_mic_list, dim=0), p=2, dim=-1, eps=1e-6)
    u_mic_ctx_t = F.normalize(torch.stack(u_mic_ctx_list, dim=0), p=2, dim=-1, eps=1e-6)
    u_mac_t = F.normalize(torch.stack(u_mac_list, dim=0), p=2, dim=-1, eps=1e-6)
    tr_micro_bucket = {"u_gt": u_mic_t, "u_ctx": u_mic_ctx_t}
    return tr_micro_bucket, mic_meta_aligned, u_mac_t, mac_texts_aligned


def run_probe(
    args: argparse.Namespace,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the complete Task #155 unfrozen 3-beat self-rollout probe and emit JSON + MD reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    is_smoke = bool(getattr(args, "smoke", False))
    device = torch.device("cpu") if is_smoke else resolve_s0_device(args.device)
    use_bf16 = bool((not is_smoke) and device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))

    print(
        f"[Probe155] device={device} smoke={is_smoke} steps={args.steps} bs={args.batch_size} "
        f"lr={args.lr} horizon={args.rollout_horizon} seed={args.seed}",
        flush=True,
    )

    if is_smoke:
        syn = (
            env_override
            if env_override is not None
            else _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=int(args.seed))
        )
        encoder = syn["encoder"].eval()
        planner_frozen: Phase5V6ReasoningPlanner = syn["planner"].eval()
        left_bundle = syn["left_bundle"]
        records = syn["records"]
        thresholds = syn["thresholds"]
        n_val_turns = min(int(args.n_val_turns), max(2, len(records) // 3))
        train_recs, val_recs = split_train_val_records(
            records, n_val_turns=n_val_turns, seed=int(args.seed)
        )
        eff_steps = min(int(args.steps), 3)
        eff_bs = min(int(args.batch_size), max(2, len(train_recs)))
        eff_n_cl = min(int(args.n_cl_val), len(val_recs))
        eff_flow_steps = 2
        eff_k_cands = 1
        eff_num_rounds = 1
        eff_ode_steps = 2
        eff_n_boot = min(int(args.n_boot), 50)
        eff_turns_cache = ""
        eff_ckpt_dir = ""
        val_cl_16_seed = [
            {
                "ctx_text": r["prompt_text"],
                "target_text": " ".join(r["ans_sents"]).strip(),
                "lang": str(r.get("lang", "zh")),
                "domain": str(r.get("domain", "general")),
            }
            for r in val_recs[: min(2, len(val_recs))]
        ]
    else:
        records = load_cot_jsonl_records(args.data_path)
        state_cache = torch.load(args.state_cache_path, map_location="cpu", weights_only=False)
        n_val_turns = int(state_cache["meta"]["n_val_turns"])
        train_recs, val_recs = split_train_val_records(
            records, n_val_turns=n_val_turns, seed=int(args.seed)
        )
        val_cl_16_seed = state_cache["val_cl_prompts"]

        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"].eval()
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

        v6_bundle = load_phase5_v6_planner(args.v6_ckpt, device=device)
        planner_frozen = v6_bundle["planner"].eval()
        thresholds = {
            "need_think_threshold": float(v6_bundle["need_think_threshold"]),
            "think_stop_threshold": float(v6_bundle["think_stop_threshold"]),
            "beat_stop_threshold": float(v6_bundle["beat_stop_threshold"]),
            "turn_stop_threshold": float(v6_bundle["turn_stop_threshold"]),
        }

        if args.principal_basis_path and os.path.isfile(args.principal_basis_path):
            pb_v6_dict = torch.load(args.principal_basis_path, map_location="cpu", weights_only=False)
            pb_v6 = pb_v6_dict["principal_basis"].float()
            planner_frozen.whitener.principal_basis.copy_(pb_v6.to(device))
            if "principal_singular_vals" in pb_v6_dict:
                planner_frozen.whitener.principal_singular_vals.copy_(
                    pb_v6_dict["principal_singular_vals"].float().to(device)
                )

        eff_steps = int(args.steps)
        eff_bs = int(args.batch_size)
        eff_n_cl = int(args.n_cl_val)
        eff_flow_steps = int(args.flow_steps)
        eff_k_cands = int(args.k_simplex_candidates)
        eff_num_rounds = int(args.num_rounds)
        eff_ode_steps = int(left_bundle.get("config", {}).get("ode_steps_per_round", 6))
        eff_n_boot = int(args.n_boot)
        eff_turns_cache = str(args.encoded_turns_cache)
        eff_ckpt_dir = str(args.ckpt_dir)

    for p in encoder.parameters():
        p.requires_grad_(False)
    for p in planner_frozen.parameters():
        p.requires_grad_(False)

    prompt_overlap = len(
        set(r["prompt_text"] for r in train_recs).intersection(set(r["prompt_text"] for r in val_recs))
    )
    if (not is_smoke) and prompt_overlap != 0:
        raise RuntimeError(f"Train/Val prompt overlap detected: {prompt_overlap}")

    # Snapshot frozen v6.3 base state for bit-exact cloning and isolation lock
    base_state_dict = {k: v.detach().cpu().clone() for k, v in planner_frozen.state_dict().items()}
    frozen_snapshot = snapshot_model_weights(planner_frozen)

    # 1. Pre-encode & cache all 3,600 Train / 400 Val turns once
    turns_cache = build_or_load_encoded_turns_cache(
        cache_path=eff_turns_cache,
        train_recs=train_recs,
        val_recs=val_recs,
        planner=planner_frozen,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        batch_size=8 if is_smoke else 32,
        use_bf16=use_bf16,
        seed=int(args.seed),
        rebuild=bool(args.rebuild_turns_cache),
    )
    train_encoded = turns_cache["train"]
    val_encoded = turns_cache["val"]

    # 2. Deterministic shared batch schedule across Arm_TF_1Step & Arm_Rollout_3Beat
    n_train = int(train_encoded["ctx_z_raw"].size(0))
    sched_gen = torch.Generator(device="cpu")
    sched_gen.manual_seed(int(args.seed) + 15501)
    step_batch_indices = torch.randint(
        0, n_train, (eff_steps, eff_bs), generator=sched_gen, dtype=torch.long
    )

    ckpt_tf = os.path.join(eff_ckpt_dir, "arm_tf_1step.pt") if eff_ckpt_dir else ""
    ckpt_r3 = os.path.join(eff_ckpt_dir, "arm_rollout_3beat.pt") if eff_ckpt_dir else ""

    planner_tf, train_info_tf = train_unfrozen_v63_arm(
        arm_name="Arm_TF_1Step",
        mode="tf_1step",
        base_state_dict=base_state_dict,
        planner_template=planner_frozen,
        train_encoded=train_encoded,
        step_batch_indices=step_batch_indices,
        device=device,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        rollout_horizon=1,
        ckpt_path=ckpt_tf,
        retrain=bool(args.retrain) or is_smoke,
        seed=int(args.seed),
    )
    planner_r3, train_info_r3 = train_unfrozen_v63_arm(
        arm_name="Arm_Rollout_3Beat",
        mode="rollout_3beat",
        base_state_dict=base_state_dict,
        planner_template=planner_frozen,
        train_encoded=train_encoded,
        step_batch_indices=step_batch_indices,
        device=device,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        rollout_horizon=int(args.rollout_horizon),
        ckpt_path=ckpt_r3,
        retrain=bool(args.retrain) or is_smoke,
        seed=int(args.seed),
    )

    # Confirm Frozen_v63 remained 100% untouched
    frozen_max_diff = compute_weights_max_abs_diff(planner_frozen, frozen_snapshot)
    if frozen_max_diff != 0.0:
        raise RuntimeError(f"Arm_Frozen_v63 mutated! max_abs_diff={frozen_max_diff}")

    neural_planners: Dict[str, Phase5V6ReasoningPlanner] = {
        "Arm_Frozen_v63": planner_frozen,
        "Arm_TF_1Step": planner_tf,
        "Arm_Rollout_3Beat": planner_r3,
    }

    # 3. Single-Step TF Val Sanity (`Val_Micro_Cos`, `Val_Macro_Cos`, `Val_TF_Loss`)
    single_step_tf_val: Dict[str, Dict[str, float]] = {}
    for aname, pl in neural_planners.items():
        single_step_tf_val[aname] = evaluate_single_step_tf_val(
            planner=pl,
            val_encoded=val_encoded,
            device=device,
            batch_size=8 if is_smoke else 32,
        )
        mt = single_step_tf_val[aname]
        print(
            f"[TF Val:{aname}] Val_Micro_Cos={mt['val_micro_cos']:.3f} "
            f"Val_Macro_Cos={mt['val_macro_cos']:.3f} Val_Loss={mt['val_tf_loss']:.3f}",
            flush=True,
        )

    # 4. Prepare Exact `#150` Train Bank + `Val-64` + 4 Fixed Chinese Showcases
    if is_smoke:
        tr_micro_bucket, tr_mic_meta, u_bank_macro, bank_texts_macro = (
            _build_synthetic_train_bank_and_meta(
                train_recs, train_encoded, planner_frozen.whitener, tokenizer
            )
        )
        u_bank_micro = tr_micro_bucket["u_gt"]
        bank_texts_micro = [str(m["text"]).strip() for m in tr_mic_meta]
    else:
        tr_mic_meta, tr_mac_meta = reconstruct_split_metadata(
            train_recs, tokenizer=tokenizer, include_think_micro=True
        )
        tr_micro_bucket = state_cache["train"]["micro"]
        u_bank_macro = F.normalize(
            state_cache["train"]["macro"]["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        u_bank_micro = F.normalize(
            state_cache["train"]["micro"]["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        bank_texts_macro = [str(m["text"]).strip() for m in tr_mac_meta]
        bank_texts_micro = [str(m["text"]).strip() for m in tr_mic_meta]

    pb_cpu = planner_frozen.whitener.principal_basis.detach().cpu().float()
    snap_bank_macro = ManifoldSnapBank(
        u_bank_full=u_bank_macro, principal_basis=pb_cpu, device=torch.device("cpu")
    )
    snap_bank_micro = ManifoldSnapBank(
        u_bank_full=u_bank_micro, principal_basis=pb_cpu, device=torch.device("cpu")
    )

    val64_items = select_val64_prompts(
        val_recs=val_recs,
        val_cl_prompts_16=val_cl_16_seed,
        n_total=eff_n_cl,
        seed=int(args.seed),
    )
    showcase_4 = select_fixed_4_zh_showcases(val64_items)

    # Pre-encode prompts once on active device (for neural arms) and CPU prefills (for Ref_B1a)
    val64_raw_enc = precompute_raw_prompt_encodings(
        val64_items, planner_frozen, encoder, tokenizer, device=device, max_ctx_len=96
    )
    showcase_raw_enc = precompute_raw_prompt_encodings(
        showcase_4, planner_frozen, encoder, tokenizer, device=device, max_ctx_len=96
    )

    # Pre-encode GT full reference texts for Val-64 (exact `#150` formula!)
    ref_seqs_64 = [
        encode_raw_char_ids(it["gt_text"], tokenizer, max_len=240, from_tail=False) or [unk_id]
        for it in val64_items
    ]
    ref_ids_64, _ = pack_id_sequences(ref_seqs_64, max_len=240, pad_id=pad_id)
    z_ref_raw_64 = _encode_flat_ids_zgod(encoder, ref_ids_64, pad_id, device, use_bf16=False)
    u_ref_raw_64 = F.normalize(z_ref_raw_64.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ref_wht_64 = planner_frozen.whitener.whiten_unit(z_ref_raw_64).detach().cpu().float()

    # 5. View A (Snapped Closed-Loop on Val-64 + 4 Showcases) & View B (Continuous Closed-Loop)
    val64_snapped_rows: Dict[str, List[Dict[str, Any]]] = {}
    showcase_snapped_rows: Dict[str, List[Dict[str, Any]]] = {}
    val64_cont_rows: Dict[str, List[Dict[str, Any]]] = {}

    # Build CPU prefills ONLY for Ref_B1a_PromptSim_1NN (u_ctx lookup)
    val64_b1a_prefills = [
        {"u_ctx": planner_frozen.whitener.whiten_unit(enc["ctx_z_raw"].to(device)).detach().cpu()}
        for enc in val64_raw_enc
    ]
    showcase_b1a_prefills = [
        {"u_ctx": planner_frozen.whitener.whiten_unit(enc["ctx_z_raw"].to(device)).detach().cpu()}
        for enc in showcase_raw_enc
    ]
    val64_snapped_rows["Ref_B1a_PromptSim_1NN"] = run_b1a_or_b2a_items(
        "Ref_B1a_PromptSim_1NN",
        val64_items,
        val64_b1a_prefills,
        tr_micro_bucket,
        tr_mic_meta,
        max_ans_total_beats=12,
    )
    showcase_snapped_rows["Ref_B1a_PromptSim_1NN"] = run_b1a_or_b2a_items(
        "Ref_B1a_PromptSim_1NN",
        showcase_4,
        showcase_b1a_prefills,
        tr_micro_bucket,
        tr_mic_meta,
        max_ans_total_beats=8,
    )

    for aname, pl in neural_planners.items():
        t_a = time.perf_counter()
        val64_snapped_rows[aname] = run_neural_arm_closed_loop_rollout(
            arm_name=aname,
            planner=pl,
            items=val64_items,
            raw_prompt_encodings=val64_raw_enc,
            thresholds=thresholds,
            device=device,
            snap_to_bank=True,
            snap_bank_macro=snap_bank_macro,
            snap_bank_micro=snap_bank_micro,
            bank_texts_macro=bank_texts_macro,
            bank_texts_micro=bank_texts_micro,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2 if is_smoke else 4,
            max_ans_beats_per_sent=3 if is_smoke else 8,
            max_ans_total_beats=6 if is_smoke else 12,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 20000,
        )
        showcase_snapped_rows[aname] = run_neural_arm_closed_loop_rollout(
            arm_name=aname,
            planner=pl,
            items=showcase_4,
            raw_prompt_encodings=showcase_raw_enc,
            thresholds=thresholds,
            device=device,
            snap_to_bank=True,
            snap_bank_macro=snap_bank_macro,
            snap_bank_micro=snap_bank_micro,
            bank_texts_macro=bank_texts_macro,
            bank_texts_micro=bank_texts_micro,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2,
            max_ans_beats_per_sent=3 if is_smoke else 4,
            max_ans_total_beats=6 if is_smoke else 8,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 30000,
        )
        val64_cont_rows[aname] = run_neural_arm_closed_loop_rollout(
            arm_name=aname,
            planner=pl,
            items=val64_items,
            raw_prompt_encodings=val64_raw_enc,
            thresholds=thresholds,
            device=device,
            snap_to_bank=False,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2 if is_smoke else 4,
            max_ans_beats_per_sent=3 if is_smoke else 8,
            max_ans_total_beats=6 if is_smoke else 12,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 40000,
        )
        print(f"[CL Rollout] {aname} finished View A + View B ({time.perf_counter() - t_a:.1f}s)", flush=True)

    # 6. Score View A with `#150`'s EXACT `evaluate_closed_loop_rows` (runs on CPU!)
    encoder_cpu = copy.deepcopy(encoder).to(torch.device("cpu")).eval()
    whitener_cpu = copy.deepcopy(planner_frozen.whitener).to(torch.device("cpu"))

    view_a_metrics: Dict[str, Dict[str, Any]] = {}
    view_a_per_turn: Dict[str, Dict[str, torch.Tensor]] = {}
    for a_i, aname in enumerate(ARM_NAMES_ALL):
        m64, pt64 = evaluate_closed_loop_rows(
            arm_name=aname,
            rows=val64_snapped_rows[aname],
            encoder=encoder_cpu,
            whitener=whitener_cpu,
            tokenizer=tokenizer,
            u_ref_raw_all=u_ref_raw_64,
            u_ref_wht_all=u_ref_wht_64,
            n_boot=eff_n_boot,
            seed=int(args.seed) + 400 + a_i * 7,
        )
        view_a_metrics[aname] = m64
        view_a_per_turn[aname] = pt64
        print(
            f"[ViewA Val-64] {aname:24s} | SemR@1={_fmt_pct(m64['sem_r1'])} "
            f"AnsEnt={_fmt_pct(m64['ans_ent_rec_micro'])} "
            f"NovelEnt={_fmt_pct(m64['novel_ans_ent_rec_micro'])} "
            f"AnsNum={_fmt_pct(m64['ans_num_rec_micro'])} "
            f"CL_Trap={_fmt_pct(m64['cl_trap'])} Top10Hub={_fmt_pct(m64['top10_hub_share'])}",
            flush=True,
        )

    view_a_paired = compute_v63_paired_arm_deltas(
        view_a_per_turn, n_boot=eff_n_boot, seed=int(args.seed) + 700
    )

    # 7. Score View B Continuous Latent Metrics on Val-64
    view_b_metrics: Dict[str, Dict[str, Any]] = {}
    for a_i, aname in enumerate(NEURAL_ARM_NAMES):
        view_b_metrics[aname] = evaluate_continuous_latent_rows(
            arm_name=aname,
            rows=val64_cont_rows[aname],
            u_ref_wht_all=u_ref_wht_64,
            n_boot=eff_n_boot,
            seed=int(args.seed) + 900 + a_i * 7,
        )
        mb = view_b_metrics[aname]
        print(
            f"[ViewB Val-64] {aname:24s} | CL_Cos={mb['cl_cos_to_gt']:.3f} "
            f"LatSemR@1={_fmt_pct(mb['latent_sem_r1'])} "
            f"Trap085={_fmt_pct(mb['cl_trap_adj_gt085'])} "
            f"MeanBeat={mb['mean_stop_beat']:.1f} Runaway={_fmt_pct(mb['runaway_rate'])}",
            flush=True,
        )

    # 8. Decode the 4 Fixed Chinese Showcase Prompts via Clean `T2_OracleGT_B1` Left Brain
    ladder_broca = PureMaskBlockLadderBrocaV1(
        base=left_bundle["broca"],
        length_predictor=left_bundle.get("length_predictor"),
        lora_r=(4 if is_smoke else 16),
        lora_alpha=16.0,
        identical_adapter_init=True,
        default_sample_temp=float(args.sample_temp),
        default_top_k=int(args.top_k),
    )
    base_snap_t2 = _snapshot_base_params_cpu(ladder_broca)
    if (not is_smoke) and args.oracle_t2_ckpt and os.path.isfile(args.oracle_t2_ckpt):
        ladder_broca.load_arm_checkpoint(ARM_T2_B1, args.oracle_t2_ckpt)
    ladder_broca.set_arm_mode(ARM_T2_B1)
    ladder_broca.eval()

    left_bundle_t2 = {
        **left_bundle,
        "broca": ladder_broca,
        "v46_model": None,
    }

    showcase_t2_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for aname, pl in neural_planners.items():
        showcase_t2_by_arm[aname] = decode_4_showcases_with_t2_oraclegt(
            arm_name=aname,
            planner=pl,
            showcase_4=showcase_4,
            left_bundle_t2=left_bundle_t2,
            encoder=encoder,
            tokenizer=tokenizer,
            thresholds=thresholds,
            k_simplex_candidates=eff_k_cands,
            num_rounds=eff_num_rounds,
            ode_steps_per_round=eff_ode_steps,
            flow_steps=eff_flow_steps,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2,
            max_ans_beats_per_sent=2 if is_smoke else 4,
            max_ans_total_beats=4 if is_smoke else 8,
            seed=int(args.seed),
        )

    left_brain_base_diff = _max_base_param_abs_diff(ladder_broca, base_snap_t2)
    if left_brain_base_diff != 0.0:
        raise RuntimeError(
            f"Graveyard #120 violation: #098 base weights drifted by {left_brain_base_diff}!"
        )

    showcases_combined: List[Dict[str, Any]] = []
    for idx, it in enumerate(showcase_4):
        showcases_combined.append(
            {
                "tag": str(it["tag"]),
                "title": str(it["title"]),
                "prompt": str(it["prompt"]),
                "gt_text": str(it["gt_text"]),
                "snapped": {
                    aname: str(showcase_snapped_rows[aname][idx]["answer_text"])
                    for aname in ARM_NAMES_ALL
                },
                "t2_continuous": {
                    aname: showcase_t2_by_arm[aname][idx] for aname in NEURAL_ARM_NAMES
                },
            }
        )

    verdict = compute_v63_rollout3_verdict(view_a_metrics, view_a_paired)
    total_elapsed = float(time.perf_counter() - t_total)

    report: Dict[str, Any] = {
        "meta": {
            "task_id": "v63_unfrozen_3beat_self_rollout_probe_155",
            "device": str(device),
            "smoke": bool(is_smoke),
            "seed": int(args.seed),
            "steps": int(eff_steps),
            "batch_size": int(eff_bs),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "rollout_horizon": int(args.rollout_horizon),
            "n_train_turns": len(train_recs),
            "n_val_turns": len(val_recs),
            "prompt_overlap": int(prompt_overlap),
            "n_bank_micro": int(u_bank_micro.size(0)),
            "n_bank_macro": int(u_bank_macro.size(0)),
            "frozen_v63_max_abs_diff": float(frozen_max_diff),
            "left_brain_base_max_abs_diff": float(left_brain_base_diff),
            "total_elapsed_s": total_elapsed,
        },
        "verdict": verdict,
        "training": {
            "Arm_TF_1Step": train_info_tf,
            "Arm_Rollout_3Beat": train_info_r3,
        },
        "single_step_tf_val": single_step_tf_val,
        "view_a_snapped_val64": {
            "metrics": view_a_metrics,
            "paired_deltas": view_a_paired,
        },
        "view_b_continuous_val64": {
            "metrics": view_b_metrics,
        },
        "showcases_4_zh": showcases_combined,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "v63_rollout3_report.json")
    md_path = os.path.join(args.out_dir, "v63_rollout3_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_v63_rollout3_markdown_report(report))

    print(
        f"[Probe155 DONE] elapsed={total_elapsed:.1f}s | verdict={verdict['verdict_code']} | "
        f"report={md_path}",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_probe(args)


if __name__ == "__main__":
    main()
