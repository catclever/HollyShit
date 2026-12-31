#!/usr/bin/env python3
"""Semi-Parallel Wave vs Content-Anchor LoRA Poison-Test Probe (Task #142).

0-CU local Apple Silicon MPS / CUDA / CPU controlled 3-arm symmetry-breaking LoRA experiment
on top of **100% frozen `#098` `SimplexFlowBrocaV43`** + frozen `AnchorV4ChunkLengthPredictor`,
trained strictly on **REAL `#135` Arm 1 (`callosum_full_u_indep4`) Right-Brain predicted
Chinese vectors paired with ground-truth Chinese `<answer>` micro-beat tokens** (ZERO synthetic
noise, ZERO ground-truth `z_chunk` leakage, ZERO Train/Val overlap).

Compares 4 controlled arms under identical data, steps, optimizer, LR, and decoding budget:
  - `S0_Frozen098`:
      Untouched `#098` (`set_arm_mode(None)` — bit-exact frozen baseline).
  - `W0_Scattered`:
      LoRA (`r=16, alpha=16.0`) trained with `#098`'s standard scattered random-ratio objective
      (`full_mask_prob=0.30, locked_corrupt_prob=0.12, stutter_weight=2.0`) and 4-round scattered
      revisable sampling (isolates pure LoRA domain adaptation from topology).
  - `W1_BlockWave3x4`:
      LoRA (`r=16, alpha=16.0`) trained & sampled as 3-wave contiguous block flow
      (`[0:4), [4:8), [8:L)`) with `25%` anti-`#092` prefix dropout/corruption during training
      and fresh Gaussian noise reset (`warm_start_t = 0.0`) on unlocked slots every wave.
  - `W2_AnchorGlue2W`:
      LoRA (`r=16, alpha=16.0`) + `w2_anchor_salience_head` trained & sampled as 2-wave
      Content-Anchor (`Wave 0`: spaced digits/entities/rare CJK) -> Parallel Glue Fill-In
      (`Wave 1`: fresh noise reset on all unlocked glue slots).

Strict Guardrails (#092, #120, #131, #139):
  - Zero edits to any existing tracked file in `model/`, `training/`, or `experiments/`.
  - Base `#098` weights (`64.5M`) and `length_predictor` remain 100% frozen (`max_abs_diff == 0.0`).
  - ZERO `.index_copy_`, ZERO `.double()` / `float64`, ZERO coupled `.to(device=..., dtype=...)`,
    ZERO unconditional `non_blocking=True`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from model.semi_parallel_broca_lora_v1_task_142 import (
        ARM_S0_FROZEN,
        ARM_W0_SCATTERED,
        ARM_W1_BLOCKWAVE,
        ARM_W2_ANCHORGLUE,
        LORA_ADAPTER_ARMS,
        SemiParallelLoRABrocaV1,
        group_utf8_char_units,
    )
except ModuleNotFoundError:
    from model.semi_parallel_broca_lora_v1 import (
        ARM_S0_FROZEN,
        ARM_W0_SCATTERED,
        ARM_W1_BLOCKWAVE,
        ARM_W2_ANCHORGLUE,
        LORA_ADAPTER_ARMS,
        SemiParallelLoRABrocaV1,
        group_utf8_char_units,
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
    _collate_cot_records_batch,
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
from model.corpus_callosum_v1 import (
    CorpusCallosumReadoutV1,
    attach_callosum_to_planner_ctx,
)
from model.phase4_v43_utf8_utils import (
    is_cjk_dominant,
    sample_simplex_best_of_k_p1,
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
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    attach_p4_pca_basis_if_present,
)


EVAL_ARM_SPECS: Tuple[Tuple[str, Optional[str]], ...] = (
    ("S0_Frozen098", None),
    ("W0_Scattered", ARM_W0_SCATTERED),
    ("W1_BlockWave3x4", ARM_W1_BLOCKWAVE),
    ("W2_AnchorGlue2W", ARM_W2_ANCHORGLUE),
)


# ---------------------------------------------------------------------------
# Helpers: UTF-8 Strict Audit, Safe Token Encoding, and Char Bigram F1
# ---------------------------------------------------------------------------


def _decode_tok_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if not token_ids:
        return ""
    ids_l = [int(t) for t in token_ids]
    try:
        return str(tokenizer.decode(ids_l, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(ids_l))


def _trim_ids_utf8_safe(seq: Sequence[int], max_len: int) -> List[int]:
    """Trim token ID sequence to `<= max_len` without slicing inside a multi-byte UTF-8 unit."""
    cap = max(1, int(max_len))
    if len(seq) <= cap:
        return [int(x) for x in seq]
    kept: List[int] = []
    for s, e in group_utf8_char_units(seq, len(seq)):
        if e <= cap:
            kept.extend(int(x) for x in seq[s:e])
        else:
            break
    if not kept:
        kept = [int(x) for x in seq[:cap]]
    return kept


def _is_token_seq_strict_utf8(token_ids: Sequence[int], pad_id: int = 256) -> bool:
    """Verify every contiguous raw-byte run (`0..255`) decodes under `utf-8` (`errors='strict'`)."""
    buf = bytearray()
    for raw_t in token_ids:
        tid = int(raw_t)
        if tid == int(pad_id):
            continue
        if 0 <= tid <= 255:
            buf.append(tid)
        else:
            if buf:
                try:
                    buf.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    return False
                buf.clear()
    if buf:
        try:
            buf.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return False
    return True


@torch.no_grad()
def _safe_encode_tokens(
    encoder: Any,
    ids: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Encode token embeddings under `torch.no_grad()` while protecting empty-mask rows from NaN."""
    mask_b = mask.bool() if mask.dtype == torch.bool else (mask > 0.5)
    safe_mask = mask_b.clone()
    empty_rows = ~mask_b.any(dim=1)
    if bool(empty_rows.any()):
        safe_mask[empty_rows, 0] = True
    toks = encoder.encode_tokens(ids, attention_mask=safe_mask.float()).float()
    return toks * mask_b.unsqueeze(-1).float()


def _char_bigram_f1(pred: str, ref: str) -> float:
    """Compute multiset character-bigram F1 between `pred` and `ref` (unigram fallback if len < 2)."""
    p = "".join(ch for ch in str(pred or "").strip() if not ch.isspace())
    r = "".join(ch for ch in str(ref or "").strip() if not ch.isspace())
    if not p or not r:
        return 0.0
    if len(p) < 2 or len(r) < 2:
        cp, cr = Counter(p), Counter(r)
        ov = sum((cp & cr).values())
        return float(2 * ov) / float(len(p) + len(r))
    bgp = Counter(p[i : i + 2] for i in range(len(p) - 1))
    bgr = Counter(r[i : i + 2] for i in range(len(r) - 1))
    tot = sum(bgp.values()) + sum(bgr.values())
    if tot <= 0:
        return 0.0
    ov = sum((bgp & bgr).values())
    return float(2 * ov) / float(tot)


# ---------------------------------------------------------------------------
# Step 1: Real Arm 1 Chinese Micro-Beat Paired Dataset Extraction & Disk Cache
# ---------------------------------------------------------------------------


def _extract_prompt_active_ids_for_turn(
    prompt_beat_ids_row: torch.Tensor,
    prompt_beat_role_row: torch.Tensor,
    prompt_beat_mask_row: torch.Tensor,
    kb_span_ids_row: torch.Tensor,
    kb_span_tok_mask_row: torch.Tensor,
    kb_span_valid_row: torch.Tensor,
    pad_id: int,
    unk_id: int,
    max_active_len: int = 64,
) -> List[int]:
    """Pack up to `max_active_len` prompt active tokens prioritizing `[QUERY]` spans + KB clauses."""
    cap = max(1, int(max_active_len))
    out: List[int] = []

    p_mask = prompt_beat_mask_row.bool().tolist()
    p_roles = prompt_beat_role_row.long().tolist()
    # 1. Prioritize query-role prompt spans (role == 1) so question entities/digits are always kept
    for pass_role in (1, 0):
        for p_i, is_v in enumerate(p_mask):
            if not is_v or int(p_roles[p_i]) != pass_role:
                continue
            for tid_raw in prompt_beat_ids_row[p_i].tolist():
                tid = int(tid_raw)
                if tid != int(pad_id):
                    out.append(tid)
                    if len(out) >= cap:
                        return _trim_ids_utf8_safe(out, cap)

    # 2. Supplement from kb_span_ids if room remains
    kb_val = kb_span_valid_row.bool().tolist()
    for k_i, is_kv in enumerate(kb_val):
        if not is_kv:
            continue
        t_m = kb_span_tok_mask_row[k_i].bool()
        for tid_raw in kb_span_ids_row[k_i][t_m].tolist():
            tid = int(tid_raw)
            if tid != int(pad_id):
                out.append(tid)
                if len(out) >= cap:
                    return _trim_ids_utf8_safe(out, cap)

    if not out:
        return [int(unk_id)]
    return _trim_ids_utf8_safe(out, cap)


@torch.no_grad()
def _extract_zh_arm1_split(
    split_name: str,
    split_records: Sequence[Dict[str, Any]],
    split_state_cache: Dict[str, Dict[str, torch.Tensor]],
    planner: Phase5V6ReasoningPlanner,
    arm1_micro: CorpusCallosumReadoutV1,
    arm1_macro: CorpusCallosumReadoutV1,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    extract_batch_size: int = 32,
    arm1_batch_size: int = 256,
    flow_steps: int = 8,
    max_tgt_len: int = 20,
    max_ctx_len: int = 48,
    max_active_len: int = 64,
    cjk_threshold: float = 0.25,
    include_think_micro: bool = True,
    verify_alignment: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Align `split_records` 1-to-1 with `split_state_cache` & sample REAL Arm 1 Chinese vectors."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    use_bil = bool(planner.use_bilingual_chunker)
    max_chunk_tokens = int(planner.max_en_chunk_tokens) if use_bil else 12
    kb_span_tokens = 40 if use_bil else 28
    max_sent_chars = 120 if use_bil else 88
    max_think_beats = min(10, max(1, int(planner.max_think_beats)))
    max_beats_cap = 16

    mic_bucket = split_state_cache["micro"]
    mac_bucket = split_state_cache["macro"]
    n_mic_expected = int(mic_bucket["cond"].size(0))
    n_mac_expected = int(mac_bucket["cond"].size(0))

    step_bs = max(1, int(extract_batch_size))
    mic_cursor = 0
    mac_cursor = 0

    sel_mic_rows: List[int] = []
    sel_mac_rows: List[int] = []
    sel_beat_idxs: List[int] = []
    sel_tgt_seqs: List[List[int]] = []
    sel_full_seqs_for_align: List[List[int]] = []
    sel_ctx_seqs: List[List[int]] = []
    sel_a_seqs: List[List[int]] = []

    for st in range(0, len(split_records), step_bs):
        ed = min(st + step_bs, len(split_records))
        batch_recs = split_records[st:ed]
        raw_batch = _collate_cot_records_batch(
            recs=batch_recs,
            tokenizer=tokenizer,
            use_bilingual_chunker=use_bil,
            max_think_beats=max_think_beats,
            max_sentences=4,
            max_beats_per_sent=8,
            kb_span_tokens=kb_span_tokens,
            max_chunk_tokens=max_chunk_tokens,
            max_sent_chars=max_sent_chars,
        )

        # 1. Advance mic_cursor across <think> micro-beats in exact `_extract_split_states` order
        th_ids = raw_batch["think_beat_ids"]
        th_val = raw_batch["think_beat_valid"].bool()
        if bool(include_think_micro) and th_ids.size(1) > 0 and bool(th_val.any()):
            for t_i in range(int(th_ids.size(1))):
                act_t = th_val[:, t_i]
                if bool(act_t.any()):
                    mic_cursor += int(act_t.long().sum().item())

        # Per-turn Chinese flag, prompt token prefix, and prompt active span tokens
        loc_bsz = ed - st
        is_zh_turn: List[bool] = [
            str(batch_recs[b_i].get("lang", "")).strip().lower() == "zh"
            for b_i in range(loc_bsz)
        ]
        prompt_toks_by_b: List[List[int]] = [
            [int(t) for t in tokenizer.encode(batch_recs[b_i]["prompt_text"], add_special_tokens=False)]
            for b_i in range(loc_bsz)
        ]
        a_toks_by_b: List[List[int]] = [
            _extract_prompt_active_ids_for_turn(
                prompt_beat_ids_row=raw_batch["prompt_beat_ids"][b_i],
                prompt_beat_role_row=raw_batch["prompt_beat_role"][b_i],
                prompt_beat_mask_row=raw_batch["prompt_beat_mask"][b_i],
                kb_span_ids_row=raw_batch["kb_span_ids"][b_i],
                kb_span_tok_mask_row=raw_batch["kb_span_tok_mask"][b_i],
                kb_span_valid_row=raw_batch["kb_span_valid"][b_i],
                pad_id=pad_id,
                unk_id=unk_id,
                max_active_len=max_active_len,
            )
            for b_i in range(loc_bsz)
        ]
        running_ans_toks: List[List[int]] = [[] for _ in range(loc_bsz)]

        # 2. Advance mac_cursor & mic_cursor across <answer> sentences & micro-beats
        s_val = raw_batch["ans_sent_valid"].bool()
        b_val = raw_batch["ans_beat_valid"].bool() & s_val.unsqueeze(-1)
        ans_beat_ids = raw_batch["ans_beat_ids"]
        ans_beat_tok_mask = raw_batch["ans_beat_tok_mask"].bool()
        s_max = int(ans_beat_ids.size(1))
        m_max = int(ans_beat_ids.size(2))

        for s in range(s_max):
            act_s = s_val[:, s]
            if not bool(act_s.any()):
                continue
            idx_s_list = torch.nonzero(act_s, as_tuple=False).squeeze(-1).tolist()
            mac_row_for_b: Dict[int, int] = {}
            for pos_s, b_i_s in enumerate(idx_s_list):
                mac_row_for_b[int(b_i_s)] = mac_cursor + pos_s
            mac_cursor += len(idx_s_list)

            for k in range(m_max):
                act_b = b_val[:, s, k]
                if not bool(act_b.any()):
                    continue
                idx_b_list = torch.nonzero(act_b, as_tuple=False).squeeze(-1).tolist()
                for b_i_raw in idx_b_list:
                    b_i = int(b_i_raw)
                    cur_mic_row = mic_cursor
                    mic_cursor += 1

                    row_ids = ans_beat_ids[b_i, s, k]
                    row_m = ans_beat_tok_mask[b_i, s, k]
                    seq_full = [int(t) for t in row_ids[row_m].tolist() if int(t) != pad_id]
                    beat_txt = _decode_tok_ids(tokenizer, seq_full)

                    pfx_all = prompt_toks_by_b[b_i] + running_ans_toks[b_i]
                    ctx_seq = pfx_all[-int(max_ctx_len) :] if pfx_all else [unk_id]
                    running_ans_toks[b_i].extend(seq_full)

                    if (
                        is_zh_turn[b_i]
                        and len(seq_full) > 0
                        and is_cjk_dominant(beat_txt, threshold=float(cjk_threshold))
                    ):
                        seq_trim = _trim_ids_utf8_safe(seq_full, int(max_tgt_len))
                        if not seq_trim:
                            continue
                        sel_mic_rows.append(cur_mic_row)
                        sel_mac_rows.append(mac_row_for_b[b_i])
                        sel_beat_idxs.append(min(int(k), max_beats_cap - 1))
                        sel_tgt_seqs.append(seq_trim)
                        sel_full_seqs_for_align.append(seq_full)
                        sel_ctx_seqs.append(ctx_seq)
                        sel_a_seqs.append(a_toks_by_b[b_i])

    if mic_cursor != n_mic_expected or mac_cursor != n_mac_expected:
        raise RuntimeError(
            f"[{split_name}] State cache row count mismatch: "
            f"reconstructed mic={mic_cursor} (expected {n_mic_expected}), "
            f"mac={mac_cursor} (expected {n_mac_expected})!"
        )
    if not sel_mic_rows:
        raise RuntimeError(f"[{split_name}] Zero Chinese <answer> micro-beats extracted!")

    # Alignment spot-check against `u_gt` before discarding `u_gt` permanently
    n_sel = len(sel_mic_rows)
    align_cos_mean = 1.0
    if verify_alignment and "u_gt" in mic_bucket and n_sel > 0:
        n_chk = min(8, n_sel)
        chk_pos = sorted(
            {
                int(round(float(i) * float(n_sel - 1) / float(max(1, n_chk - 1))))
                for i in range(n_chk)
            }
        )
        chk_seqs = [sel_full_seqs_for_align[p] for p in chk_pos]
        chk_mic_idxs = torch.tensor([sel_mic_rows[p] for p in chk_pos], dtype=torch.long)
        max_l = max(max((len(s) for s in chk_seqs), default=1), 1)
        ids_mat, _ = pack_id_sequences(chk_seqs, max_len=max_l, pad_id=pad_id)
        z_chk = _encode_flat_ids_zgod(encoder, ids_mat, pad_id, device, use_bf16=False)
        u_reenc = F.normalize(
            planner.whitener.whiten_unit(z_chk).detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        u_ref = F.normalize(
            mic_bucket["u_gt"][chk_mic_idxs].detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        cos_v = (u_reenc * u_ref).sum(dim=-1)
        align_cos_mean = float(cos_v.mean().item())
        if align_cos_mean < 0.990:
            raise RuntimeError(
                f"[{split_name}] Chinese micro-beat cache alignment check failed: "
                f"mean_cos={align_cos_mean:.5f} < 0.990"
            )

    # Sample REAL Arm 1 macro predictions on unique macro sentence states (ZERO GT macro leakage!)
    rb_gen = torch.Generator(device=device) if device.type in ("cpu", "cuda", "mps") else None
    if rb_gen is not None:
        rb_gen.manual_seed(int(seed) + (101 if split_name == "train" else 202))

    uniq_mac = sorted(set(sel_mac_rows))
    mac_to_pos = {m_r: idx for idx, m_r in enumerate(uniq_mac)}
    uniq_mac_t = torch.tensor(uniq_mac, dtype=torch.long)

    d_z = int(planner.d_z)
    u_macro_uniq = torch.zeros((len(uniq_mac), d_z), dtype=torch.float32)
    z_macro_wht_uniq = torch.zeros((len(uniq_mac), d_z), dtype=torch.float32)

    s_bs = max(1, int(arm1_batch_size))
    for st in range(0, len(uniq_mac), s_bs):
        ed = min(st + s_bs, len(uniq_mac))
        rows_m = uniq_mac_t[st:ed]
        m_cond = mac_bucket["cond"][rows_m].float().to(device=device)
        m_uprev = mac_bucket["u_prev"][rows_m].float().to(device=device)
        m_uctx = mac_bucket["u_macro"][rows_m].float().to(device=device)
        m_out = arm1_macro.sample(
            cond=m_cond,
            whitener=planner.whitener,
            u_prev=m_uprev,
            u_macro=m_uctx,
            steps=int(flow_steps),
            deterministic=False,
            generator=rb_gen,
        )
        u_macro_uniq[st:ed] = m_out["u_pred"].detach().float().cpu()
        z_macro_wht_uniq[st:ed] = m_out["z_wht_exact"].detach().float().cpu()

    mapped_pos = torch.tensor([mac_to_pos[m_r] for m_r in sel_mac_rows], dtype=torch.long)
    u_macro_for_sel = u_macro_uniq[mapped_pos]
    z_macro_wht_sel = z_macro_wht_uniq[mapped_pos]

    # Sample REAL Arm 1 micro predictions on selected Chinese <answer> states (ZERO GT z_chunk leakage!)
    sel_mic_t = torch.tensor(sel_mic_rows, dtype=torch.long)
    z_chunk_wht_sel = torch.zeros((n_sel, d_z), dtype=torch.float32)
    z_chunk_raw_sel = torch.zeros((n_sel, d_z), dtype=torch.float32)

    for st in range(0, n_sel, s_bs):
        ed = min(st + s_bs, n_sel)
        rows_b = sel_mic_t[st:ed]
        b_cond = mic_bucket["cond"][rows_b].float().to(device=device)
        b_uprev = mic_bucket["u_prev"][rows_b].float().to(device=device)
        b_umac = u_macro_for_sel[st:ed].to(device=device)
        b_out = arm1_micro.sample(
            cond=b_cond,
            whitener=planner.whitener,
            u_prev=b_uprev,
            u_macro=b_umac,
            steps=int(flow_steps),
            deterministic=False,
            generator=rb_gen,
        )
        z_chunk_wht_sel[st:ed] = b_out["z_wht_exact"].detach().float().cpu()
        z_chunk_raw_sel[st:ed] = b_out["z_raw_sphere"].detach().float().cpu()

    # Pack discrete token tensors on CPU
    tgt_cap = int(max_tgt_len)
    ctx_cap = int(max_ctx_len)
    act_cap = int(max_active_len)

    tgt_ids_t = torch.full((n_sel, tgt_cap), pad_id, dtype=torch.long)
    valid_len_t = torch.ones((n_sel,), dtype=torch.long)
    ctx_ids_t = torch.full((n_sel, ctx_cap), pad_id, dtype=torch.long)
    ctx_mask_t = torch.zeros((n_sel, ctx_cap), dtype=torch.bool)
    a_ids_t = torch.full((n_sel, act_cap), pad_id, dtype=torch.long)
    a_mask_t = torch.zeros((n_sel, act_cap), dtype=torch.bool)

    for i in range(n_sel):
        t_seq = sel_tgt_seqs[i][:tgt_cap]
        valid_len_t[i] = len(t_seq)
        tgt_ids_t[i, : len(t_seq)] = torch.tensor(t_seq, dtype=torch.long)

        c_seq = sel_ctx_seqs[i][:ctx_cap]
        if c_seq:
            ctx_ids_t[i, : len(c_seq)] = torch.tensor(c_seq, dtype=torch.long)
            ctx_mask_t[i, : len(c_seq)] = True

        a_seq = sel_a_seqs[i][:act_cap]
        if a_seq:
            a_ids_t[i, : len(a_seq)] = torch.tensor(a_seq, dtype=torch.long)
            a_mask_t[i, : len(a_seq)] = True

    return {
        "z_chunk_arm1_wht": z_chunk_wht_sel.to(dtype=torch.float16),
        "z_chunk_arm1_raw": z_chunk_raw_sel.to(dtype=torch.float16),
        "z_macro_wht": z_macro_wht_sel.to(dtype=torch.float16),
        "beat_idx": torch.tensor(sel_beat_idxs, dtype=torch.long),
        "tgt_ids": tgt_ids_t,
        "valid_len": valid_len_t,
        "ctx_ids": ctx_ids_t,
        "ctx_mask": ctx_mask_t,
        "a_ids": a_ids_t,
        "a_mask": a_mask_t,
        "n_rows": int(n_sel),
        "alignment_mean_cos": float(align_cos_mean),
    }


@torch.no_grad()
def build_or_load_zh_arm1_lora_dataset(
    pair_cache_path: str,
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    state_cache: Dict[str, Any],
    planner: Phase5V6ReasoningPlanner,
    arm1_micro: CorpusCallosumReadoutV1,
    arm1_macro: CorpusCallosumReadoutV1,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    extract_batch_size: int = 32,
    arm1_batch_size: int = 256,
    flow_steps: int = 8,
    max_tgt_len: int = 20,
    max_ctx_len: int = 48,
    max_active_len: int = 64,
    cjk_threshold: float = 0.25,
    seed: int = 42,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Build or load cached REAL Arm 1 Chinese `<answer>` micro-beat paired Train/Val dataset."""
    expected_d_z = int(planner.d_z)
    if pair_cache_path and (not rebuild) and os.path.isfile(pair_cache_path):
        t_ld = time.perf_counter()
        cached = torch.load(pair_cache_path, map_location="cpu", weights_only=False)
        c_meta = cached.get("meta", {})
        if (
            int(c_meta.get("d_z", -1)) == expected_d_z
            and int(c_meta.get("n_train_turns", -1)) == len(train_records)
            and int(c_meta.get("n_val_turns", -1)) == len(val_records)
            and int(c_meta.get("seed", -1)) == int(seed)
            and "train" in cached
            and "val" in cached
        ):
            print(
                f"[Probe142:Cache] Loaded ZH Arm1 paired dataset from {pair_cache_path} "
                f"(train={cached['train']['n_rows']}, val={cached['val']['n_rows']}, "
                f"{time.perf_counter() - t_ld:.2f}s)",
                flush=True,
            )
            return cached

    t0 = time.perf_counter()
    train_split = _extract_zh_arm1_split(
        split_name="train",
        split_records=train_records,
        split_state_cache=state_cache["train"],
        planner=planner,
        arm1_micro=arm1_micro,
        arm1_macro=arm1_macro,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        extract_batch_size=extract_batch_size,
        arm1_batch_size=arm1_batch_size,
        flow_steps=flow_steps,
        max_tgt_len=max_tgt_len,
        max_ctx_len=max_ctx_len,
        max_active_len=max_active_len,
        cjk_threshold=cjk_threshold,
        include_think_micro=True,
        seed=seed,
    )
    # Bug Fix (#142):
    # (1) Problem: `build_or_load_callosum_state_cache` (#135) extracts `cache["train"]["micro"]`
    #     with `include_think_micro=True`, whereas `cache["val"]["micro"]` is extracted with
    #     `include_think_micro=False` (answer micro-beats only). Advancing `mic_cursor` over
    #     `<think>` beats on `val` causes a row-count & row-index mismatch against `val.micro`.
    # (2) Method: Pass `include_think_micro=False` for `val` while keeping `include_think_micro=True`
    #     for `train`, verified by both `mic_cursor == n_mic_expected` and P1 `u_gt` cosine >= 0.990.
    # (3) Caveat: Any future Val micro-beat indexing against `callosum_v0_states_cache.pt` must set
    #     `include_think_micro=False`.
    val_split = _extract_zh_arm1_split(
        split_name="val",
        split_records=val_records,
        split_state_cache=state_cache["val"],
        planner=planner,
        arm1_micro=arm1_micro,
        arm1_macro=arm1_macro,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        extract_batch_size=extract_batch_size,
        arm1_batch_size=arm1_batch_size,
        flow_steps=flow_steps,
        max_tgt_len=max_tgt_len,
        max_ctx_len=max_ctx_len,
        max_active_len=max_active_len,
        cjk_threshold=cjk_threshold,
        include_think_micro=False,
        seed=seed,
    )

    payload: Dict[str, Any] = {
        "meta": {
            "format": "zh_arm1_lora_pair_cache_v1_142",
            "d_z": expected_d_z,
            "n_train_turns": len(train_records),
            "n_val_turns": len(val_records),
            "n_train_zh_beats": int(train_split["n_rows"]),
            "n_val_zh_beats": int(val_split["n_rows"]),
            "max_tgt_len": int(max_tgt_len),
            "max_ctx_len": int(max_ctx_len),
            "max_active_len": int(max_active_len),
            "flow_steps": int(flow_steps),
            "cjk_threshold": float(cjk_threshold),
            "seed": int(seed),
            "train_alignment_cos": float(train_split["alignment_mean_cos"]),
            "val_alignment_cos": float(val_split["alignment_mean_cos"]),
            "extract_elapsed_s": float(time.perf_counter() - t0),
        },
        "train": train_split,
        "val": val_split,
    }

    if pair_cache_path:
        os.makedirs(os.path.dirname(pair_cache_path) or ".", exist_ok=True)
        tmp_p = f"{pair_cache_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_p)
        os.replace(tmp_p, pair_cache_path)
        print(
            f"[Probe142:Cache] Saved ZH Arm1 paired dataset to {pair_cache_path} "
            f"(train={train_split['n_rows']}, val={val_split['n_rows']}, "
            f"{payload['meta']['extract_elapsed_s']:.1f}s)",
            flush=True,
        )
    return payload


# ---------------------------------------------------------------------------
# Step 2: Controlled 3-Arm LoRA Training (`W0`, `W1`, `W2`)
# ---------------------------------------------------------------------------


def _snapshot_base_params_cpu(semi_broca: SemiParallelLoRABrocaV1) -> Dict[str, torch.Tensor]:
    return {
        name: param.detach().float().cpu().clone()
        for name, param in semi_broca.base_only_parameters()
    }


def _max_base_param_abs_diff(
    semi_broca: SemiParallelLoRABrocaV1,
    ref_snap: Dict[str, torch.Tensor],
) -> float:
    max_diff = 0.0
    for name, param in semi_broca.base_only_parameters():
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


def train_three_semi_parallel_lora_arms(
    semi_broca: SemiParallelLoRABrocaV1,
    train_split: Dict[str, Any],
    encoder: Any,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    stutter_weight: float = 2.0,
    canvas_margin: int = 4,
    max_train_canvas_len: int = 24,
    pad_id: int = 256,
    lora_ckpt_dir: str = "checkpoints/semi_parallel_lora_142",
    reuse_lora_ckpts: bool = False,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Train `W0`, `W1`, `W2` independently from identical Kaiming-A/zero-B init on identical batches."""
    n_train = int(train_split["n_rows"])
    if n_train <= 0:
        raise ValueError("train_split has 0 rows")
    n_steps = max(1, int(steps))
    eff_bs = max(1, min(int(batch_size), n_train))

    # Pre-generate identical batch index schedule across all 3 arms
    sched_gen = torch.Generator(device="cpu")
    sched_gen.manual_seed(int(seed) + 14200)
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
    log_every = max(1, n_steps // 6)

    for arm_mode in LORA_ADAPTER_ARMS:
        ckpt_path = os.path.join(lora_ckpt_dir, f"{arm_mode}_lora.pt")
        if bool(reuse_lora_ckpts) and os.path.isfile(ckpt_path):
            loaded_meta = semi_broca.load_arm_checkpoint(arm_mode, ckpt_path)
            print(f"[Probe142:Train] Reused existing {arm_mode} checkpoint: {ckpt_path}", flush=True)
            train_summaries[arm_mode] = {
                "arm_mode": arm_mode,
                "reused_checkpoint": True,
                "ckpt_path": ckpt_path,
                **loaded_meta,
            }
            continue

        t_arm = time.perf_counter()
        params = semi_broca.trainable_parameters_for_arm(arm_mode)
        n_trainable = sum(p.numel() for p in params)
        if any(p.requires_grad for _, p in semi_broca.base_only_parameters()):
            raise RuntimeError(f"Graveyard #120 violation: base parameter unfrozen in {arm_mode}!")

        semi_broca.base.eval()
        if arm_mode == ARM_W2_ANCHORGLUE:
            semi_broca.w2_anchor_salience_head.train()

        optimizer = _build_lora_optimizer(params, lr=float(lr), weight_decay=float(weight_decay))
        set_seed(int(seed) + 14299)

        loss_hist: List[float] = []
        ce_hist: List[float] = []
        stut_hist: List[float] = []
        sal_hist: List[float] = []
        grad_hist: List[float] = []

        for step_i in range(n_steps):
            # Identical warmup + cosine LR schedule across W0, W1, W2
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
            loss, m_step = semi_broca.compute_loss(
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
            ce_hist.append(float(m_step.get("loss_ce_valid", 0.0)))
            stut_hist.append(float(m_step.get("loss_stutter", 0.0)))
            if "loss_salience" in m_step:
                sal_hist.append(float(m_step["loss_salience"]))
            grad_hist.append(g_norm)

            if (step_i + 1) % log_every == 0 or (step_i + 1) == n_steps:
                tail_w = min(50, len(loss_hist))
                print(
                    f"[Probe142:Train:{arm_mode}] step {step_i + 1}/{n_steps} "
                    f"loss={_safe_mean(loss_hist[-tail_w:]):.3f} "
                    f"ce={_safe_mean(ce_hist[-tail_w:]):.3f} "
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
            "reused_checkpoint": False,
            "ckpt_path": ckpt_path,
            "n_trainable_params": int(n_trainable),
            "steps": int(n_steps),
            "batch_size": int(eff_bs),
            "lr": float(lr),
            "loss_init": _safe_mean(loss_hist[:head_w]),
            "loss_final": _safe_mean(loss_hist[-tail_w:]),
            "ce_valid_init": _safe_mean(ce_hist[:head_w]),
            "ce_valid_final": _safe_mean(ce_hist[-tail_w:]),
            "stutter_final": _safe_mean(stut_hist[-tail_w:]),
            "salience_final": _safe_mean(sal_hist[-tail_w:]) if sal_hist else None,
            "grad_norm_mean": _safe_mean(grad_hist),
            "elapsed_s": elapsed_arm,
        }
        semi_broca.save_arm_checkpoint(arm_mode, ckpt_path, extra_meta=summary)
        train_summaries[arm_mode] = summary

    semi_broca.eval()
    semi_broca.set_arm_mode(None)
    return train_summaries


# ---------------------------------------------------------------------------
# Step 3A: Held-Out Val Single-Beat Coarse Decode + Anti-#092 `CondSwap_WinRate`
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_cond_swap_pairs(
    z_raw_val: torch.Tensor,
    max_pairs: int = 128,
    max_pair_cos: float = 0.70,
    seed: int = 42,
) -> Tuple[List[Tuple[int, int]], float]:
    """Select up to `max_pairs` pairs `(i, j)` with `cos(z_i, z_j) < max_pair_cos` from held-out Val."""
    n = int(z_raw_val.size(0))
    if n < 2:
        return [], 0.0
    u = F.normalize(z_raw_val.detach().float().cpu(), p=2, dim=-1, eps=1e-6)
    sim_mat = torch.matmul(u, u.T)

    rng = random.Random(int(seed) + 14277)
    cand_i = list(range(n))
    rng.shuffle(cand_i)

    pairs: List[Tuple[int, int]] = []
    pair_cos_vals: List[float] = []
    target_n = max(1, int(max_pairs))

    # Multi-pass over shuffled `i` so up to 128 pairs can be formed even if n_val < 128
    max_passes = max(1, (target_n + n - 1) // n + 1)
    used_pairs: set[Tuple[int, int]] = set()

    for _ in range(max_passes):
        if len(pairs) >= target_n:
            break
        for i in cand_i:
            if len(pairs) >= target_n:
                break
            cand_j = [
                j
                for j in range(n)
                if j != i
                and (i, j) not in used_pairs
                and float(sim_mat[i, j].item()) < float(max_pair_cos)
            ]
            if not cand_j:
                continue
            j_pick = cand_j[rng.randrange(len(cand_j))]
            used_pairs.add((i, j_pick))
            pairs.append((i, j_pick))
            pair_cos_vals.append(float(sim_mat[i, j_pick].item()))

    # Fallback for tiny untrained synthetic projections if all cosines happened to exceed threshold
    if not pairs:
        for i in cand_i[: min(n, target_n)]:
            row = sim_mat[i].clone()
            row[i] = 2.0
            j_min = int(row.argmin().item())
            pairs.append((i, j_min))
            pair_cos_vals.append(float(sim_mat[i, j_min].item()))

    return pairs, _safe_mean(pair_cos_vals)


@torch.no_grad()
def evaluate_arm_suite_a_single_beat_and_cond_swap(
    arm_label: str,
    arm_mode: Optional[str],
    semi_broca: SemiParallelLoRABrocaV1,
    length_predictor: Optional[Any],
    val_split: Dict[str, Any],
    eval_indices: Sequence[int],
    swap_pairs: Sequence[Tuple[int, int]],
    swap_pair_mean_cos: float,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    k_candidates: int = 4,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    canvas_margin: int = 4,
    max_canvas_len: int = 16,
    eval_batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Metric Suite A: Held-out Val single-beat coarse decode + Anti-#092 `CondSwap_WinRate`."""
    t0 = time.perf_counter()
    semi_broca.eval()
    semi_broca.set_arm_mode(arm_mode)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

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

    # 1. Held-Out Val Single-Beat Coarse Decode
    idx_t = torch.tensor(list(eval_indices), dtype=torch.long)
    n_eval = int(idx_t.numel())
    bs_e = max(1, int(eval_batch_size))

    rt_arm1_vals: List[float] = []
    cos_gt_vals: List[float] = []
    bg_f1_vals: List[float] = []
    non_stut_vals: List[float] = []
    utf8_flags: List[float] = []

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
            model=semi_broca,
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
            ref_txt = _decode_tok_ids(tokenizer, tgt_b_cpu[r_i][: int(vlen_b_cpu[r_i])])
            bg_f1_vals.append(_char_bigram_f1(g_txt, ref_txt))
            non_stut_vals.append(float(non_stutter_rate(g_txt)))
            g_seq = gen_ids_cpu[r_i][: int(gen_lens_cpu[r_i])]
            is_utf8 = ("\ufffd" not in g_txt) and _is_token_seq_strict_utf8(g_seq, pad_id=pad_id)
            utf8_flags.append(1.0 if is_utf8 else 0.0)

    # 2. Anti-#092 `CondSwap_WinRate`: decode `(ctx_i, a_i, z_j)` & verify `cos(P1(gen), z_j) > cos(P1(gen), z_i)`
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

        # Context & active prompt tokens from `i`, continuous Right-Brain intent swapped from `j`!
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
            model=semi_broca,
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
        "beat_rt_to_arm1": _safe_mean(rt_arm1_vals),
        "beat_cos_to_gt": _safe_mean(cos_gt_vals),
        "bigram_f1_vs_gt": _safe_mean(bg_f1_vals),
        "non_stutter": _safe_mean(non_stut_vals),
        "utf8_valid_rate": _safe_mean(utf8_flags),
        "n_cond_swap_pairs": int(n_swaps),
        "cond_swap_pair_cos_mean": float(swap_pair_mean_cos),
        "cond_swap_win_rate": _safe_mean(swap_wins),
        "cond_swap_cos_zj_mean": _safe_mean(swap_cos_zj),
        "cond_swap_cos_zi_mean": _safe_mean(swap_cos_zi),
        "cond_swap_margin_mean": _safe_mean(swap_margins),
        "elapsed_s": elapsed_s,
    }
    print(
        f"[Probe142:SuiteA:{arm_label}] BeatRT={res['beat_rt_to_arm1']:.3f} "
        f"CosGT={res['beat_cos_to_gt']:.3f} BgF1={res['bigram_f1_vs_gt']:.3f} "
        f"NonStut={_fmt_pct(res['non_stutter'])} UTF8={_fmt_pct(res['utf8_valid_rate'])} "
        f"CondSwapWin={_fmt_pct(res['cond_swap_win_rate'])} "
        f"(margin={res['cond_swap_margin_mean']:+.3f}, {elapsed_s:.1f}s)",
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
    semi_broca: SemiParallelLoRABrocaV1,
    planner: Phase5V6ReasoningPlanner,
    arm1_micro: CorpusCallosumReadoutV1,
    arm1_macro: CorpusCallosumReadoutV1,
    micro_train_bank: ManifoldSnapBank,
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
    """Run Metric Suite B: Pure Chinese Full-1024 Closed-Loop Rollout (`v46_model=None`)."""
    t0 = time.perf_counter()
    planner.eval()
    semi_broca.eval()
    semi_broca.set_arm_mode(arm_mode)

    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = int(getattr(eval_args, "flow_steps", 8))

    # Route directly through `sample_simplex_best_of_k_p1(model=semi_broca, ...)`
    left_bundle_zh: Dict[str, Any] = {
        **left_bundle,
        "broca": semi_broca,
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
                    "utf8_valid": ("\ufffd" not in nat_txt) and ("\ufffd" not in th_txt),
                    "non_stutter": float(non_stutter_rate(nat_txt)),
                    "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(nat_txt)),
                }
            )

        # 2. Pure Chinese Held-Out Val Closed-Loop Scorecard (16 ZH prompts)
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
                            "non_stutter": float(non_stutter_rate(txt_b)),
                            "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(txt_b)),
                        }
                    )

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
    sc_metrics: Dict[str, Any] = {
        "n_prompts": len(showcase_rows),
        "mean_rt_cos": _safe_mean([float(r["mean_rt_cos"]) for r in showcase_rows]),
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
        "distinct_bigram_ratio": _safe_mean([_distinct_char_bigram_ratio(t) for t in nat_texts]),
        "non_stutter": _safe_mean([float(non_stutter_rate(t)) for t in nat_texts]),
        "utf8_valid_rate": float(utf8_ok) / float(max(n_p, 1)),
        "runaway_rate": float(sum(1 for s in turn_stopped_all if not s)) / float(max(n_p, 1)),
        "mean_stop_beat": _safe_mean([float(x) for x in stop_beats_all]),
        "copy_prev_trap_cl": _safe_mean(trap_cl_flags),
        "mean_adj_beat_cos_cl": _safe_mean(adj_cos_cl),
        "n_cl_transitions": len(trap_cl_flags),
        "elapsed_s": elapsed_s,
        **val_bank_audit,
    }

    print(
        f"[Probe142:SuiteB:{arm_label}] ValRT={cl_metrics['mean_rt_cos']:.3f} "
        f"ScRT={sc_metrics['mean_rt_cos']:.3f} "
        f"SemR@1={_fmt_pct(cl_metrics['val_closed_loop_sem_r1'])} "
        f"EntRec={_fmt_pct(cl_metrics['entity_recall'])} "
        f"NonStut={_fmt_pct(cl_metrics['non_stutter'])} "
        f"TrainVCR={_fmt_pct(cl_metrics['train_bank_vcr'])} ({elapsed_s:.1f}s)",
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


def evaluate_semi_parallel_gates(arms_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate the 3 Hard Gates for `W1_BlockWave3x4` & `W2_AnchorGlue2W` vs `max(S0, W0)`."""
    by_name = {str(a["arm"]): a for a in arms_results}
    s0_rt = float(by_name["S0_Frozen098"]["val_zh_closed_loop"]["mean_rt_cos"])
    w0_rt = float(by_name["W0_Scattered"]["val_zh_closed_loop"]["mean_rt_cos"])
    ceil_s0_w0 = max(s0_rt, w0_rt)

    per_arm: Dict[str, Any] = {}
    winning_topology_arms: List[str] = []

    for arm_entry in arms_results:
        a_name = str(arm_entry["arm"])
        if a_name == "S0_Frozen098":
            continue
        sa = arm_entry["suite_a_single_beat"]
        cl = arm_entry["val_zh_closed_loop"]

        zh_cl_rt = float(cl["mean_rt_cos"])
        non_stut = float(cl["non_stutter"])
        utf8_cl = float(cl["utf8_valid_rate"])
        cond_swap = float(sa["cond_swap_win_rate"])
        train_vcr = float(cl["train_bank_vcr"])

        ref_floor = s0_rt if a_name == "W0_Scattered" else ceil_s0_w0
        lift_vs_ref = zh_cl_rt - ref_floor
        lift_vs_s0 = zh_cl_rt - s0_rt
        lift_vs_max_s0_w0 = zh_cl_rt - ceil_s0_w0

        if a_name == "W0_Scattered":
            gate1_pass = bool(
                (zh_cl_rt >= 0.840)
                and (zh_cl_rt >= s0_rt + 0.040)
                and (non_stut >= 0.95)
                and (abs(utf8_cl - 1.0) < 1e-6)
            )
            gate1_crit = "ZH_Val_CL_RT >= 0.840 AND >= S0 + 0.040 AND NonStut >= 0.95 AND UTF8 == 1.0"
        else:
            gate1_pass = bool(
                (zh_cl_rt >= 0.840)
                and (zh_cl_rt >= ceil_s0_w0 + 0.040)
                and (non_stut >= 0.95)
                and (abs(utf8_cl - 1.0) < 1e-6)
            )
            gate1_crit = (
                "ZH_Val_CL_RT >= 0.840 AND >= max(S0, W0) + 0.040 AND NonStut >= 0.95 AND UTF8 == 1.0"
            )

        gate2_pass = bool(cond_swap >= 0.90)
        gate3_pass = bool(train_vcr < 0.05)
        all_pass = bool(gate1_pass and gate2_pass and gate3_pass)

        if a_name in ("W1_BlockWave3x4", "W2_AnchorGlue2W") and all_pass:
            winning_topology_arms.append(a_name)

        per_arm[a_name] = {
            "arm": a_name,
            "gate1_fluency_soup_elimination": {
                "pass": gate1_pass,
                "zh_val_cl_rt": zh_cl_rt,
                "s0_rt": s0_rt,
                "w0_rt": w0_rt,
                "max_s0_w0_rt": ceil_s0_w0,
                "lift_vs_s0": lift_vs_s0,
                "lift_vs_max_s0_w0": lift_vs_max_s0_w0,
                "lift_vs_ref": lift_vs_ref,
                "non_stutter": non_stut,
                "utf8_valid_rate": utf8_cl,
                "criterion": gate1_crit,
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

    if winning_topology_arms:
        decision = "GO_SEMI_PARALLEL_TOPOLOGY_VALIDATED"
        rationale = (
            f"Semi-parallel symmetry-breaking topology passed all 3 Hard Gates: {winning_topology_arms} "
            f"(ceiling max(S0, W0)={ceil_s0_w0:.3f})."
        )
    else:
        decision = "NO_GO_SEMI_PARALLEL_LORA_INSUFFICIENT"
        rationale = (
            f"Neither W1_BlockWave3x4 nor W2_AnchorGlue2W cleared all 3 Hard Gates over "
            f"max(S0={s0_rt:.3f}, W0={w0_rt:.3f})={ceil_s0_w0:.3f}."
        )

    return {
        "decision": decision,
        "winning_arms": winning_topology_arms,
        "s0_zh_val_cl_rt": s0_rt,
        "w0_zh_val_cl_rt": w0_rt,
        "max_s0_w0_zh_val_cl_rt": ceil_s0_w0,
        "rationale": rationale,
        "per_arm": per_arm,
    }


def format_semi_parallel_lora_markdown_report(report: Dict[str, Any]) -> str:
    """Format full `#142` Semi-Parallel LoRA Poison-Test JSON report into Markdown."""
    meta = report.get("meta", {})
    ds_meta = report.get("dataset_meta", {})
    train_info = report.get("train_summaries", {})
    arms = report.get("arms", [])
    gates = report.get("gates", {})
    ref136 = report.get("ref_136")

    lines: List[str] = [
        "# Semi-Parallel Wave vs Content-Anchor LoRA Poison-Test Probe (#142)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**LoRA**: `r={meta.get('lora_r', 16)}, alpha={meta.get('lora_alpha', 16.0)}` | "
        f"**Steps/Arm**: `{meta.get('steps', 1200)}` (`bs={meta.get('batch_size', 64)}`, `lr={meta.get('lr', 3e-4)}`) | "
        f"**Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **Frozen `#098` Integrity (`#120`)**: `base_frozen_params={meta.get('param_counts', {}).get('base_frozen_params', 0):,}` | "
        f"`base_weights_max_abs_diff={float(meta.get('base_weights_max_abs_diff', 0.0)):.2e}` (**`0.0` = 100% Frozen**)",
        f"- **Disjoint Real Arm 1 Chinese Micro-Beat Dataset**: "
        f"`Train={ds_meta.get('n_train_zh_beats', 0):,}` beats (`{ds_meta.get('n_train_turns', 0):,}` turns) | "
        f"`Val={ds_meta.get('n_val_zh_beats', 0):,}` beats (`{ds_meta.get('n_val_turns', 0):,}` turns) | "
        f"`align_cos={_fmt_f3(float(ds_meta.get('train_alignment_cos', 0.0)))}`",
        "",
        "## 0. Hard Acceptance Gates (`W1` / `W2` vs `max(S0, W0)`)",
        "",
        f"- **Decision**: **`{gates.get('decision', 'UNKNOWN')}`**",
        f"- **Rationale**: {gates.get('rationale', '')}",
        "",
        "| Arm | `Gate 1: Fluency & Soup` | `ZH Val CL RT (vs max(S0,W0))` | `NonStut / UTF8` | `Gate 2: Anti-#092 (>=90%)` | `CondSwap_WinRate` | `Gate 3: Generativity (<5%)` | `TrainBank_VCR` | **All Pass** |",
        "|---|:---:|---:|---:|:---:|---:|:---:|---:|:---:|",
    ]

    per_arm_g = gates.get("per_arm", {})
    for a_name in ("W0_Scattered", "W1_BlockWave3x4", "W2_AnchorGlue2W"):
        g = per_arm_g.get(a_name)
        if not g:
            continue
        g1 = g["gate1_fluency_soup_elimination"]
        g2 = g["gate2_anti_092_obedience"]
        g3 = g["gate3_true_generativity"]
        lines.append(
            f"| `{a_name}` | **{'PASS' if g1['pass'] else 'FAIL'}** | "
            f"`{_fmt_f3(g1['zh_val_cl_rt'])}` (`{g1['lift_vs_max_s0_w0']:+.3f}`) | "
            f"`{_fmt_pct(g1['non_stutter'])}` / `{_fmt_pct(g1['utf8_valid_rate'])}` | "
            f"**{'PASS' if g2['pass'] else 'FAIL'}** | `{_fmt_pct(g2['cond_swap_win_rate'])}` | "
            f"**{'PASS' if g3['pass'] else 'FAIL'}** | `{_fmt_pct(g3['train_bank_vcr'])}` | "
            f"**{'YES' if g['all_gates_pass'] else 'NO'}** |"
        )
    lines.append("")

    # Section 1: Metric Suite A
    lines += [
        "## 1. Metric Suite A — Held-Out Val Single-Beat Coarse Decode + Anti-`#092` `CondSwap_WinRate`",
        "",
        "| Arm | `n_beats` | `Beat_RT_to_Arm1` | `Beat_Cos_to_GT` | `BigramF1_vs_GT` | `NonStut` | `UTF8` | `CondSwap_WinRate` | `SwapCos(z_j vs z_i)` | `Elapsed_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        sa = a["suite_a_single_beat"]
        lines.append(
            f"| `{a['arm']}` | `{sa['n_eval_beats']}` | "
            f"**`{_fmt_f3(sa['beat_rt_to_arm1'])}`** | `{_fmt_f3(sa['beat_cos_to_gt'])}` | "
            f"`{_fmt_f3(sa['bigram_f1_vs_gt'])}` | `{_fmt_pct(sa['non_stutter'])}` | "
            f"`{_fmt_pct(sa['utf8_valid_rate'])}` | **`{_fmt_pct(sa['cond_swap_win_rate'])}`** | "
            f"`{_fmt_f3(sa['cond_swap_cos_zj_mean'])}` vs `{_fmt_f3(sa['cond_swap_cos_zi_mean'])}` | "
            f"`{float(sa['elapsed_s']):.1f}s` |"
        )
    lines.append("")

    # Section 2: Metric Suite B
    lines += [
        "## 2. Metric Suite B — Pure Chinese Full-1024 Multi-Beat Closed-Loop Rollout (`16` ZH Val + `3` ZH Showcase)",
        "",
        "| Arm | `ZH Val CL RT` | `ZH Showcase RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` | `CL_Trap` | `DistBigram` | `StopBeat` | `TrainBank_VCR` | `Elapsed_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if isinstance(ref136, dict):
        c1a_ref = ref136.get("C1a_gt_full1024")
        if isinstance(c1a_ref, dict) and c1a_ref.get("val_bilingual_metrics"):
            m = c1a_ref["val_bilingual_metrics"]
            lines.append(
                f"| `C1a_gt_full1024 (#136 ref)` | `{_fmt_f3(m['mean_rt_cos'])}` (Bil) | "
                f"`{_fmt_f3(c1a_ref['zh_showcase_mean_rt_cos'])}` | `{_fmt_pct(m['val_closed_loop_sem_r1'])}` | "
                f"`{_fmt_pct(m['entity_recall'])}` | `{_fmt_pct(c1a_ref['zh_showcase_non_stutter'])}` | "
                f"`{_fmt_pct(m['utf8_valid_rate'])}` | - | `{_fmt_f3(m['distinct_bigram_ratio'])}` | - | - | - |"
            )

    for a in arms:
        cl = a["val_zh_closed_loop"]
        sc_m = a["zh_showcase_metrics"]
        lines.append(
            f"| `{a['arm']}` | **`{_fmt_f3(cl['mean_rt_cos'])}`** | `{_fmt_f3(sc_m['mean_rt_cos'])}` | "
            f"**`{_fmt_pct(cl['val_closed_loop_sem_r1'])}`** | `{_fmt_pct(cl['entity_recall'])}` | "
            f"`{_fmt_pct(cl['non_stutter'])}` | `{_fmt_pct(cl['utf8_valid_rate'])}` | "
            f"`{_fmt_pct(cl['copy_prev_trap_cl'])}` | `{_fmt_f3(cl['distinct_bigram_ratio'])}` | "
            f"`{_fmt_f3(cl['mean_stop_beat'])}` | **`{_fmt_pct(cl['train_bank_vcr'])}`** | "
            f"`{float(cl['elapsed_s']):.1f}s` |"
        )
    lines.append("")

    # Section 3: LoRA Training Telemetry
    if train_info:
        lines += [
            "## 3. Controlled 3-Arm LoRA Training Telemetry",
            "",
            "| Adapter Mode | `Params` | `Steps` | `Loss_Init -> Final` | `CE_Valid_Init -> Final` | `Stutter_Final` | `Salience_Final` | `Reused` | `Elapsed_s` |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|---:|",
        ]
        for arm_m in LORA_ADAPTER_ARMS:
            ts = train_info.get(arm_m)
            if not ts:
                continue
            sal_s = (
                f"`{_fmt_f3(float(ts['salience_final']))}`"
                if ts.get("salience_final") is not None
                else "-"
            )
            lines.append(
                f"| `{arm_m}` | `{int(ts.get('n_trainable_params', 0)):,}` | "
                f"`{int(ts.get('steps', 0))}` | "
                f"`{_fmt_f3(float(ts.get('loss_init', 0.0)))}` -> `{_fmt_f3(float(ts.get('loss_final', 0.0)))}` | "
                f"`{_fmt_f3(float(ts.get('ce_valid_init', 0.0)))}` -> `{_fmt_f3(float(ts.get('ce_valid_final', 0.0)))}` | "
                f"`{_fmt_f3(float(ts.get('stutter_final', 0.0)))}` | {sal_s} | "
                f"`{'Y' if ts.get('reused_checkpoint') else 'N'}` | "
                f"`{float(ts.get('elapsed_s', 0.0)):.1f}s` |"
            )
        lines.append("")

    # Section 4: Verbatim Side-by-Side Chinese Showcase Outputs
    if arms and arms[0].get("zh_showcase"):
        lines += [
            "## 4. Verbatim Side-by-Side Chinese Showcase Outputs (`S0` vs `W0` vs `W1` vs `W2`)",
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
                r_tag = ref136.get("C1a_gt_full1024", {}).get("zh_showcase_by_tag", {}).get(tag)
                if isinstance(r_tag, dict):
                    lines.append(
                        f"| `C1a_gt_full1024 (#136)` | `{float(r_tag['mean_rt_cos']):.3f}` | "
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
# CLI & Main End-to-End Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Semi-Parallel Wave vs Content-Anchor LoRA Poison-Test Probe (#142)"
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
        default="checkpoints/semi_parallel_lora_142",
    )
    p.add_argument(
        "--ref_136_report_json",
        type=str,
        default="experiments/phase5_v6_reasoning/results/callosum_manifold_snap_136/callosum_manifold_snap_report.json",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/semi_parallel_lora_142",
    )

    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--stutter_weight", type=float, default=2.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=16.0)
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


def run_semi_parallel_lora_probe(
    args: argparse.Namespace,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the full `#142` 3-arm LoRA training + 4-way evaluation probe and write reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    device = torch.device("cpu") if args.synthetic_tiny else resolve_s0_device(args.device)
    use_bf16 = bool(device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

    print(
        f"[Probe142] device={device} synthetic_tiny={args.synthetic_tiny} "
        f"steps={args.steps} bs={args.batch_size} lr={args.lr} "
        f"lora_r={args.lora_r} lora_alpha={args.lora_alpha} seed={args.seed}",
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

    # ------------------------------------------------------------------
    # Step 1: Build or Load REAL Arm 1 Chinese Paired Dataset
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

    # Wrap frozen `#098` in `SemiParallelLoRABrocaV1` & snapshot base weights
    semi_broca = SemiParallelLoRABrocaV1(
        base=left_bundle["broca"],
        length_predictor=left_bundle.get("length_predictor"),
        lora_r=eff_lora_r,
        lora_alpha=float(args.lora_alpha),
        identical_adapter_init=True,
    )
    param_counts = semi_broca.param_count_report()
    base_snap_before = _snapshot_base_params_cpu(semi_broca)

    lb_cfg = left_bundle.get("config", {})
    eff_margin = int(lb_cfg.get("canvas_margin", 4))
    eff_eval_max_canvas = int(lb_cfg.get("max_canvas_len", 16))
    eff_train_max_canvas = max(eff_eval_max_canvas, 12 if args.synthetic_tiny else 24)
    eff_ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))

    # ------------------------------------------------------------------
    # Step 2: Controlled 3-Arm LoRA Training (`W0`, `W1`, `W2`)
    # ------------------------------------------------------------------
    train_summaries = train_three_semi_parallel_lora_arms(
        semi_broca=semi_broca,
        train_split=pair_dataset["train"],
        encoder=encoder,
        device=device,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        stutter_weight=float(args.stutter_weight),
        canvas_margin=eff_margin,
        max_train_canvas_len=eff_train_max_canvas,
        pad_id=pad_id,
        lora_ckpt_dir=str(args.lora_ckpt_dir),
        reuse_lora_ckpts=bool(args.reuse_lora_ckpts),
        seed=int(args.seed),
    )

    base_max_diff = _max_base_param_abs_diff(semi_broca, base_snap_before)
    if base_max_diff > 0.0:
        raise RuntimeError(
            f"Graveyard #120 violation: frozen #098 base weights drifted by {base_max_diff}!"
        )

    # ------------------------------------------------------------------
    # Step 3: Comprehensive 4-Way Evaluation (`S0`, `W0`, `W1`, `W2`)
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
            suite_a = evaluate_arm_suite_a_single_beat_and_cond_swap(
                arm_label=arm_label,
                arm_mode=arm_mode,
                semi_broca=semi_broca,
                length_predictor=left_bundle.get("length_predictor"),
                val_split=pair_dataset["val"],
                eval_indices=eval_indices,
                swap_pairs=swap_pairs,
                swap_pair_mean_cos=swap_pair_mean_cos,
                encoder=encoder,
                tokenizer=tokenizer,
                device=device,
                k_candidates=eff_k_cands,
                num_rounds=eff_num_rounds,
                ode_steps_per_round=eff_ode_steps,
                canvas_margin=eff_margin,
                max_canvas_len=eff_eval_max_canvas,
                eval_batch_size=8 if args.synthetic_tiny else int(args.eval_batch_size),
                seed=int(args.seed),
            )
            suite_b = evaluate_arm_suite_b_zh_closed_loop(
                arm_label=arm_label,
                arm_mode=arm_mode,
                semi_broca=semi_broca,
                planner=planner,
                arm1_micro=arm1_micro,
                arm1_macro=arm1_macro,
                micro_train_bank=micro_train_bank,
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
                    "suite_a_single_beat": suite_a,
                    "val_zh_closed_loop": suite_b["val_zh_closed_loop"],
                    "zh_showcase_metrics": suite_b["zh_showcase_metrics"],
                    "zh_showcase": suite_b["zh_showcase"],
                    "zh_val_samples": suite_b["zh_val_samples"],
                    "total_eval_elapsed_s": float(time.perf_counter() - t_a),
                }
            )
    finally:
        semi_broca.set_arm_mode(None)

    gates = evaluate_semi_parallel_gates(arms_results)
    report: Dict[str, Any] = {
        "meta": {
            "task_id": 142,
            "device": str(device),
            "seed": int(args.seed),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "lora_r": int(eff_lora_r),
            "lora_alpha": float(args.lora_alpha),
            "k_simplex_candidates": int(eff_k_cands),
            "num_rounds": int(eff_num_rounds),
            "ode_steps_per_round": int(eff_ode_steps),
            "flow_steps": int(eff_flow_steps),
            "synthetic_tiny": bool(args.synthetic_tiny),
            "reuse_lora_ckpts": bool(args.reuse_lora_ckpts),
            "param_counts": param_counts,
            "base_weights_max_abs_diff": float(base_max_diff),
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
    json_path = os.path.join(args.out_dir, "semi_parallel_lora_report.json")
    md_path = os.path.join(args.out_dir, "semi_parallel_lora_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_semi_parallel_lora_markdown_report(report))
    print(
        f"[Probe142 DONE] Decision={gates['decision']} | Wrote {json_path} and {md_path} "
        f"({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_semi_parallel_lora_probe(args)


if __name__ == "__main__":
    main()
