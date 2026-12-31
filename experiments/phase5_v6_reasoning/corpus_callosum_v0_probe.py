#!/usr/bin/env python3
"""Corpus Callosum v0 3-Arm Controlled Innovation-Flow Probe (Task #135).

0-CU Local Apple Silicon MPS / CUDA / CPU 3-arm controlled experiment comparing:
  - Arm 0 (`legacy_v63_no_ptr`):
      Frozen Phase 5 v6.3 `step_010000` original `micro_flow_head` & `macro_flow_head`
      evaluated with `disable_pointer=True` (clean pure-flow baseline from `#131`).
  - Arm 1 (`callosum_full_u_indep4`):
      Standalone `CorpusCallosumReadoutV1(mode="full_u_indep4")` relocated outside the
      Right-Brain backbone (`b_t = 0`, `K=4` independent EMA-WTA mode anchors, strictly
      `u_prev`-free velocity field and contrastive candidate scorer).
  - Arm 2 (`callosum_delta_v0`):
      Standalone `CorpusCallosumReadoutV1(mode="delta_innovation")` with `#114`-safe
      bounded soft carry-over background (`alpha_max=beta_max=0.65`), `#038` polar
      innovation flow (`hat_delta_gt, rho_gt`), `K=4` independent mode anchors, `u_prev`-free
      geodesic velocity field, `#091` DPI-safe direct skip synthesis, hard-`u_prev`
      contrastive scorer, and `#092` scheduled on-policy write-back jitter.

Pipeline:
  1. `build_or_load_callosum_state_cache`:
     Deterministic 3,600 Train / 400 Val split (zero overlap) over the 4k reasoning CoT
     dataset; extracts frozen `P1 v3` + frozen `v6.3 10k` `GatedDeltaNet` micro & macro
     conditioning states `(cond, u_ctx, u_prev, u_macro, u_gt, has_prev)` and caches to
     `callosum_v0_states_cache.pt`.
  2. Trains Arm 1 and Arm 2 `micro` + `macro` Callosum heads on cached train states.
  3. Evaluates Arm 0 / Arm 1 / Arm 2 on identical cached Val states (S0-3/S0-4 metrics:
     `top1_wht_cos`, `oracle_best4_wht_cos`, `CopyPrevTrap`, `pair_cos (K=4)`, `pred_par_E`
     vs `gt_par_E`, `orth_dir_cos`, `oracle_acc`, `branch_load_entropy`, `alpha/beta/rho`).
  4. Runs closed-loop multi-beat write-back rollout (`rollout_reasoning_closed_loop` via
     non-invasive `attach_callosum_to_planner_ctx(..., disable_pointer=True)`) on all 6
     curated bilingual showcase prompts + stratified Val closed-loop prompts.
  5. Writes `callosum_v0_report.json` and `callosum_v0_report.md` with explicit PASS/FAIL
     evaluation across all 4 acceptance gates.
"""

from __future__ import annotations

import argparse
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
    from model.corpus_callosum_v1_task_135 import (
        CorpusCallosumReadoutV1,
        attach_callosum_to_planner_ctx,
    )
except ModuleNotFoundError:
    from model.corpus_callosum_v1 import (
        CorpusCallosumReadoutV1,
        attach_callosum_to_planner_ctx,
    )

from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _inspect_flow_head_branches,
    _make_generator,
    _quantile,
    _safe_mean,
    assert_encoded_batch_healthy,
    decompose_parallel_orthogonal,
    resolve_s0_device,
)
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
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
    _build_pure_prompt_beats_and_micros,
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    _is_zh_text,
    attach_p4_pca_basis_if_present,
    attach_v46_cartridge_if_configured,
    decompose_target_into_macro_and_beats,
    encode_reasoning_batch,
)


# ---------------------------------------------------------------------------
# 1. Dataset Loading, Deterministic Split, and Raw Batch Collation
# ---------------------------------------------------------------------------


def load_cot_jsonl_records(data_path: str) -> List[Dict[str, Any]]:
    """Load reasoning CoT JSONL records with canonical normalized fields."""
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Reasoning CoT JSONL not found: {data_path}")
    records: List[Dict[str, Any]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt_text = str(rec.get("prompt_text", rec.get("prompt", "")) or "").strip()
            ans_sents_raw = rec.get("ans_sents")
            if isinstance(ans_sents_raw, list):
                ans_sents = [str(s).strip() for s in ans_sents_raw if str(s).strip()]
            elif isinstance(ans_sents_raw, str) and ans_sents_raw.strip():
                ans_sents = [ans_sents_raw.strip()]
            else:
                ans_fb = str(rec.get("ans_text", rec.get("target_text", "")) or "").strip()
                ans_sents = [ans_fb] if ans_fb else []
            if not prompt_text or not ans_sents:
                continue
            lang_raw = str(rec.get("lang", "") or "").strip().lower()
            if not lang_raw:
                lang_raw = "zh" if _is_zh_text(prompt_text) else "en"
            records.append(
                {
                    "prompt_text": prompt_text,
                    "prompt_beats": list(rec.get("prompt_beats") or []),
                    "prompt_roles": [int(x) for x in (rec.get("prompt_roles") or [])],
                    "need_think": bool(rec.get("need_think", False)),
                    "think_beats": [str(x).strip() for x in (rec.get("think_beats") or []) if str(x).strip()],
                    "ans_sents": ans_sents,
                    "lang": "zh" if lang_raw.startswith("zh") else "en",
                    "domain": str(rec.get("domain", "general") or "general"),
                }
            )
    return records


def split_train_val_records(
    records: Sequence[Dict[str, Any]],
    n_val_turns: int = 400,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically partition `records` into disjoint `(train_records, val_records)`."""
    n_total = len(records)
    if n_total < 2:
        raise ValueError(f"Need at least 2 records to split train/val, got {n_total}")
    n_val = max(1, min(int(n_val_turns), n_total - 1))
    idxs = list(range(n_total))
    rng = random.Random(int(seed))
    rng.shuffle(idxs)
    val_idx_set = set(idxs[:n_val])
    val_recs = [records[i] for i in idxs[:n_val]]
    train_recs = [records[i] for i in idxs[n_val:]]
    assert len(val_idx_set.intersection(set(idxs[n_val:]))) == 0
    return train_recs, val_recs


def select_stratified_bilingual_cl_prompts(
    val_recs: Sequence[Dict[str, Any]],
    n_prompts: int = 16,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Select balanced ZH/EN closed-loop prompts strictly from the held-out Val split."""
    zh = [r for r in val_recs if r.get("lang") == "zh"]
    en = [r for r in val_recs if r.get("lang") != "zh"]
    rng = random.Random(int(seed) + 777)
    rng.shuffle(zh)
    rng.shuffle(en)

    half = max(1, int(n_prompts) // 2)
    chosen: List[Dict[str, Any]] = []
    chosen.extend(zh[:half])
    chosen.extend(en[: max(0, int(n_prompts) - len(chosen))])
    if len(chosen) < int(n_prompts):
        rem = [r for r in val_recs if r not in chosen]
        chosen.extend(rem[: int(n_prompts) - len(chosen)])

    out: List[Dict[str, str]] = []
    for r in chosen[: int(n_prompts)]:
        out.append(
            {
                "ctx_text": r["prompt_text"],
                "target_text": " ".join(r["ans_sents"]).strip(),
                "lang": str(r.get("lang", "en")),
                "domain": str(r.get("domain", "general")),
            }
        )
    return out


def _collate_cot_records_batch(
    recs: Sequence[Dict[str, Any]],
    tokenizer: Any,
    use_bilingual_chunker: bool,
    max_prompt_beats: int = 16,
    max_prompt_micro_beats: int = 32,
    max_think_beats: int = 10,
    max_sentences: int = 4,
    max_beats_per_sent: int = 8,
    max_kb_spans: int = 16,
    kb_span_tokens: int = 40,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 36,
    max_sent_chars: int = 120,
    max_ctx_len: int = 96,
) -> Dict[str, Any]:
    """Pack CoT records into the exact raw tensor batch consumed by `encode_reasoning_batch`."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    bsz = len(recs)
    max_sent_tokens = max(max_chunk_tokens * 2, 96)

    prepared: List[Dict[str, Any]] = []
    for rec in recs:
        prompt = rec["prompt_text"]
        pb_ids, pb_roles, pm_ids, pm_roles, kb_ids = _build_pure_prompt_beats_and_micros(
            prompt_text=prompt,
            tokenizer=tokenizer,
            explicit_beats=rec.get("prompt_beats") or None,
            explicit_roles=rec.get("prompt_roles") or None,
            max_prompt_beats=max_prompt_beats,
            max_prompt_micro_beats=max_prompt_micro_beats,
            kb_span_tokens=kb_span_tokens,
            target_chunk_tokens=target_chunk_tokens,
            max_chunk_tokens=max_chunk_tokens,
            unk_id=unk_id,
            use_bilingual_chunker=use_bilingual_chunker,
        )
        think_ids: List[List[int]] = []
        if rec.get("need_think", False):
            for tb in (rec.get("think_beats") or [])[:max_think_beats]:
                seq = [
                    int(t)
                    for t in tokenizer.encode(tb, add_special_tokens=False)[:kb_span_tokens]
                ]
                if seq:
                    think_ids.append(seq)

        ans_window: List[Tuple[str, List[str]]] = []
        for s_txt in rec["ans_sents"]:
            dec = decompose_target_into_macro_and_beats(
                s_txt,
                tokenizer,
                max_sent_chars=max_sent_chars,
                max_beats_per_sent=max_beats_per_sent,
                target_chunk_tokens=target_chunk_tokens,
                max_chunk_tokens=max_chunk_tokens,
                use_bilingual_chunker=use_bilingual_chunker,
            )
            ans_window.extend(dec)
        if not ans_window:
            ans_window = [("。", ["。"])]

        prepared.append(
            {
                "ctx_text": prompt,
                "prompt_beat_ids": pb_ids,
                "prompt_beat_roles": pb_roles,
                "prompt_micro_ids": pm_ids,
                "prompt_micro_roles": pm_roles,
                "kb_span_ids": kb_ids[:max_kb_spans],
                "need_think": bool(rec.get("need_think", False) and len(think_ids) > 0),
                "think_beat_ids": think_ids,
                "ans_window": ans_window[:max_sentences],
            }
        )

    p_max = max(max((len(it["prompt_beat_ids"]) for it in prepared), default=1), 1)
    pm_max = max(max((len(it["prompt_micro_ids"]) for it in prepared), default=1), 1)
    th_max = max((len(it["think_beat_ids"]) for it in prepared), default=0)

    ctx_ids = torch.full((bsz, max_ctx_len), pad_id, dtype=torch.long)
    prompt_beat_ids = torch.full((bsz, p_max, kb_span_tokens), pad_id, dtype=torch.long)
    prompt_beat_role = torch.zeros((bsz, p_max), dtype=torch.long)
    prompt_beat_mask = torch.zeros((bsz, p_max), dtype=torch.bool)

    prompt_micro_ids = torch.full((bsz, pm_max, max_chunk_tokens), pad_id, dtype=torch.long)
    prompt_micro_role = torch.zeros((bsz, pm_max), dtype=torch.long)
    prompt_micro_mask = torch.zeros((bsz, pm_max), dtype=torch.bool)

    need_think_t = torch.zeros((bsz,), dtype=torch.float32)
    think_beat_ids = torch.full((bsz, th_max, kb_span_tokens), pad_id, dtype=torch.long)
    think_beat_valid = torch.zeros((bsz, th_max), dtype=torch.bool)

    ans_sent_ids = torch.full((bsz, max_sentences, max_sent_tokens), pad_id, dtype=torch.long)
    ans_sent_valid = torch.zeros((bsz, max_sentences), dtype=torch.bool)
    ans_beat_ids = torch.full(
        (bsz, max_sentences, max_beats_per_sent, max_chunk_tokens), pad_id, dtype=torch.long
    )
    ans_beat_tok_mask = torch.zeros(
        (bsz, max_sentences, max_beats_per_sent, max_chunk_tokens), dtype=torch.bool
    )
    ans_beat_valid = torch.zeros((bsz, max_sentences, max_beats_per_sent), dtype=torch.bool)
    turn_ends_t = torch.ones((bsz,), dtype=torch.bool)

    kb_span_ids = torch.full((bsz, max_kb_spans, kb_span_tokens), pad_id, dtype=torch.long)
    kb_span_tok_mask = torch.zeros((bsz, max_kb_spans, kb_span_tokens), dtype=torch.bool)
    kb_span_valid = torch.zeros((bsz, max_kb_spans), dtype=torch.bool)

    for b, it in enumerate(prepared):
        c_seq = encode_raw_char_ids(it["ctx_text"], tokenizer, max_len=max_ctx_len, from_tail=True)
        if not c_seq:
            c_seq = [unk_id]
        ctx_ids[b, : len(c_seq)] = torch.tensor(c_seq, dtype=torch.long)

        for pi, (seq, rl) in enumerate(zip(it["prompt_beat_ids"][:p_max], it["prompt_beat_roles"][:p_max])):
            ln = min(len(seq), kb_span_tokens)
            if ln > 0:
                prompt_beat_ids[b, pi, :ln] = torch.tensor(seq[:ln], dtype=torch.long)
                prompt_beat_role[b, pi] = int(rl)
                prompt_beat_mask[b, pi] = True

        for mi, (seq, rl) in enumerate(zip(it["prompt_micro_ids"][:pm_max], it["prompt_micro_roles"][:pm_max])):
            ln = min(len(seq), max_chunk_tokens)
            if ln > 0:
                prompt_micro_ids[b, mi, :ln] = torch.tensor(seq[:ln], dtype=torch.long)
                prompt_micro_role[b, mi] = int(rl)
                prompt_micro_mask[b, mi] = True

        need_think_t[b] = 1.0 if it["need_think"] else 0.0
        for ti, seq in enumerate(it["think_beat_ids"][:th_max]):
            ln = min(len(seq), kb_span_tokens)
            if ln > 0:
                think_beat_ids[b, ti, :ln] = torch.tensor(seq[:ln], dtype=torch.long)
                think_beat_valid[b, ti] = True

        for ki, seq in enumerate(it["kb_span_ids"][:max_kb_spans]):
            ln = min(len(seq), kb_span_tokens)
            if ln > 0:
                kb_span_ids[b, ki, :ln] = torch.tensor(seq[:ln], dtype=torch.long)
                kb_span_tok_mask[b, ki, :ln] = True
                kb_span_valid[b, ki] = True

        for si, (m_txt, beats) in enumerate(it["ans_window"][:max_sentences]):
            s_seq = tokenizer.encode(m_txt, add_special_tokens=False)[:max_sent_tokens] or [unk_id]
            ans_sent_ids[b, si, : len(s_seq)] = torch.tensor(s_seq, dtype=torch.long)
            ans_sent_valid[b, si] = True
            for bi, b_txt in enumerate(beats[:max_beats_per_sent]):
                b_seq = tokenizer.encode(b_txt, add_special_tokens=False)[:max_chunk_tokens] or [unk_id]
                ans_beat_ids[b, si, bi, : len(b_seq)] = torch.tensor(b_seq, dtype=torch.long)
                ans_beat_tok_mask[b, si, bi, : len(b_seq)] = True
                ans_beat_valid[b, si, bi] = True

    return {
        "ctx_ids": ctx_ids,
        "prompt_beat_ids": prompt_beat_ids,
        "prompt_beat_role": prompt_beat_role,
        "prompt_beat_mask": prompt_beat_mask,
        "prompt_micro_ids": prompt_micro_ids,
        "prompt_micro_role": prompt_micro_role,
        "prompt_micro_mask": prompt_micro_mask,
        "need_think": need_think_t,
        "think_beat_ids": think_beat_ids,
        "think_beat_valid": think_beat_valid,
        "ans_sent_ids": ans_sent_ids,
        "ans_sent_valid": ans_sent_valid,
        "ans_beat_ids": ans_beat_ids,
        "ans_beat_tok_mask": ans_beat_tok_mask,
        "ans_beat_valid": ans_beat_valid,
        "turn_ends_at_last_sent": turn_ends_t,
        "kb_span_ids": kb_span_ids,
        "kb_span_tok_mask": kb_span_tok_mask,
        "kb_span_valid": kb_span_valid,
    }


# ---------------------------------------------------------------------------
# 2. Frozen Right-Brain State Cache Extraction (100% In-Distribution)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_split_states(
    records: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 32,
    include_think_micro: bool = True,
    use_bf16: bool = False,
    split_name: str = "train",
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Run frozen `P1 v3` + frozen `v6.3` `GatedDeltaNet` to extract micro & macro conditioning states."""
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    d_z = int(planner.d_z)
    use_bil = bool(planner.use_bilingual_chunker)
    max_chunk_tokens = int(planner.max_en_chunk_tokens) if use_bil else 12
    kb_span_tokens = 40 if use_bil else 28
    max_sent_chars = 120 if use_bil else 88
    max_think_beats = min(10, max(1, int(planner.max_think_beats)))

    def _new_bucket() -> Dict[str, List[torch.Tensor]]:
        return {
            "cond": [],
            "u_ctx": [],
            "u_prev": [],
            "u_macro": [],
            "u_gt": [],
            "has_prev": [],
        }

    mic_b = _new_bucket()
    mac_b = _new_bucket()
    t0 = time.perf_counter()

    for st in range(0, len(records), max(1, int(batch_size))):
        ed = min(st + max(1, int(batch_size)), len(records))
        raw_batch = _collate_cot_records_batch(
            recs=records[st:ed],
            tokenizer=tokenizer,
            use_bilingual_chunker=use_bil,
            max_think_beats=max_think_beats,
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

        p_z = enc["prompt_beat_z_raw"].to(device)
        p_r = enc["prompt_beat_role"].to(device)
        p_m = enc["prompt_beat_mask"].to(device)
        ctx_z = enc["ctx_z_raw"].to(device)
        sent_z = enc["ans_sent_macro_z_raw"].to(device)
        s_val = enc["ans_sent_valid"].to(device).bool()
        beat_z = enc["ans_beat_z_raw"].to(device)
        b_val = enc["ans_beat_valid"].to(device).bool() & s_val.unsqueeze(-1)
        th_z = enc["think_beat_z_raw"].to(device)
        th_val = enc["think_beat_valid"].to(device).bool()
        pool: FrozenKnowledgePool = enc["knowledge_pool"]

        n, s_max, m_max, _ = beat_z.shape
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

        zeros_u = torch.zeros((n, d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((n, int(planner.d_model)), device=device, dtype=torch.float32)
        r_prev_prompt = r_prefill.clone()
        u_last_micro = zeros_u.clone()

        # Optional teacher-forced <think> progression so micro_states & r_prev_prompt stay 100% in-dist
        if th_z.size(1) > 0 and bool(th_val.any()):
            u_th_gt = planner.whitener.whiten_unit(th_z.reshape(-1, d_z)).view(n, th_z.size(1), d_z)
            u_prev_th = zeros_u.clone()
            for t_i in range(th_z.size(1)):
                act_t = th_val[:, t_i]
                if not bool(act_t.any()):
                    continue
                _, mic_c_t, r_p_t, next_mics = planner.step_micro(
                    phase_id=0,
                    h_ctx=h_ctx,
                    h_macro=zeros_h,
                    u_macro=zeros_u,
                    u_prev_beat=u_prev_th,
                    beat_idx=torch.full((n,), t_i, device=device, dtype=torch.long),
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = planner._masked_state_select(act_t, next_mics, micro_states)
                r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_p_t, r_prev_prompt)
                idx_t = torch.nonzero(act_t, as_tuple=False).squeeze(-1)

                if include_think_micro:
                    mic_b["cond"].append(mic_c_t[idx_t].detach().to(device="cpu", dtype=torch.float16))
                    mic_b["u_ctx"].append(u_ctx[idx_t].detach().to(device="cpu", dtype=torch.float16))
                    mic_b["u_prev"].append(u_prev_th[idx_t].detach().to(device="cpu", dtype=torch.float16))
                    mic_b["u_macro"].append(zeros_u[idx_t].detach().to(device="cpu", dtype=torch.float16))
                    mic_b["u_gt"].append(u_th_gt[idx_t, t_i].detach().to(device="cpu", dtype=torch.float16))
                    mic_b["has_prev"].append(torch.full((idx_t.numel(),), bool(t_i > 0), dtype=torch.bool))

                u_prev_th = torch.where(act_t.unsqueeze(-1), u_th_gt[:, t_i], u_prev_th)
                u_last_micro = torch.where(act_t.unsqueeze(-1), u_th_gt[:, t_i], u_last_micro)

        # Answer macro sentences + micro beats (exact teacher-forced in-distribution states)
        u_sent_gt = planner.whitener.whiten_unit(sent_z.reshape(-1, d_z)).view(n, s_max, d_z)
        u_beat_gt = planner.whitener.whiten_unit(beat_z.reshape(-1, d_z)).view(n, s_max, m_max, d_z)
        macro_states = planner.macro_stream.init_state(n, device)
        u_prev_macro = zeros_u.clone()
        u_prev_beat = zeros_u.clone()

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

            mac_b["cond"].append(mc_s[idx_s].detach().to(device="cpu", dtype=torch.float16))
            mac_b["u_ctx"].append(u_ctx[idx_s].detach().to(device="cpu", dtype=torch.float16))
            mac_b["u_prev"].append(u_prev_macro[idx_s].detach().to(device="cpu", dtype=torch.float16))
            mac_b["u_macro"].append(u_ctx[idx_s].detach().to(device="cpu", dtype=torch.float16))
            mac_b["u_gt"].append(u_sent_gt[idx_s, s].detach().to(device="cpu", dtype=torch.float16))
            mac_b["has_prev"].append(torch.full((idx_s.numel(),), bool(s > 0), dtype=torch.bool))

            u_macro_s = u_sent_gt[:, s]
            for k in range(m_max):
                act_b = b_val[:, s, k]
                if not bool(act_b.any()):
                    continue
                _, mic_c_k, r_p_k, next_mics = planner.step_micro(
                    phase_id=1,
                    h_ctx=h_ctx,
                    h_macro=hm_s,
                    u_macro=u_macro_s,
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

                mic_b["cond"].append(mic_c_k[idx_b].detach().to(device="cpu", dtype=torch.float16))
                mic_b["u_ctx"].append(u_ctx[idx_b].detach().to(device="cpu", dtype=torch.float16))
                mic_b["u_prev"].append(u_prev_beat[idx_b].detach().to(device="cpu", dtype=torch.float16))
                mic_b["u_macro"].append(u_macro_s[idx_b].detach().to(device="cpu", dtype=torch.float16))
                mic_b["u_gt"].append(u_beat_gt[idx_b, s, k].detach().to(device="cpu", dtype=torch.float16))
                mic_b["has_prev"].append(
                    torch.full((idx_b.numel(),), bool(s > 0 or k > 0), dtype=torch.bool)
                )

                u_cur_gt = u_beat_gt[:, s, k]
                u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_prev_beat)
                u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_last_micro)

            u_prev_macro = torch.where(act_s.unsqueeze(-1), u_sent_gt[:, s], u_prev_macro)

        if ed == len(records) or (ed % max(batch_size * 10, 1) == 0):
            print(
                f"[Cache:{split_name}] {ed}/{len(records)} turns extracted "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    def _pack(bucket: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return {k: torch.cat(v, dim=0) for k, v in bucket.items() if v}

    return {"micro": _pack(mic_b), "macro": _pack(mac_b)}


def build_or_load_callosum_state_cache(
    cache_path: str,
    records: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    n_val_turns: int = 400,
    n_cl_prompts: int = 16,
    extract_batch_size: int = 32,
    use_bf16: bool = False,
    seed: int = 42,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Load or build cached Train/Val Right-Brain conditioning states for Corpus Callosum training."""
    expected_meta = {
        "n_total_records": len(records),
        "n_val_turns": int(min(n_val_turns, max(1, len(records) - 1))),
        "d_z": int(planner.d_z),
        "cond_dim": int(planner.cond_dim),
        "seed": int(seed),
    }

    if (not rebuild) and cache_path and os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        meta = cached.get("meta", {})
        if all(meta.get(k) == v for k, v in expected_meta.items()):
            print(
                f"[Cache] Loaded valid state cache from {cache_path} | "
                f"train_micro={cached['train']['micro']['cond'].size(0)} "
                f"val_micro={cached['val']['micro']['cond'].size(0)} "
                f"train_macro={cached['train']['macro']['cond'].size(0)} "
                f"val_macro={cached['val']['macro']['cond'].size(0)}",
                flush=True,
            )
            return cached
        print(f"[Cache] Existing cache metadata mismatch at {cache_path}; rebuilding...", flush=True)

    train_recs, val_recs = split_train_val_records(records, n_val_turns=n_val_turns, seed=seed)
    val_cl_prompts = select_stratified_bilingual_cl_prompts(
        val_recs, n_prompts=n_cl_prompts, seed=seed
    )

    print(
        f"[Cache] Extracting states: train={len(train_recs)} turns, val={len(val_recs)} turns "
        f"(device={device}, bs={extract_batch_size})",
        flush=True,
    )
    train_states = _extract_split_states(
        records=train_recs,
        planner=planner,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        batch_size=extract_batch_size,
        include_think_micro=True,
        use_bf16=use_bf16,
        split_name="train",
    )
    # Val micro excludes <think> beats so Val S0-3/S0-4 metrics align strictly with #131 answer beats
    val_states = _extract_split_states(
        records=val_recs,
        planner=planner,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        batch_size=extract_batch_size,
        include_think_micro=False,
        use_bf16=use_bf16,
        split_name="val",
    )

    payload: Dict[str, Any] = {
        "meta": {
            **expected_meta,
            "n_train_turns": len(train_recs),
            "n_train_micro": int(train_states["micro"]["cond"].size(0)),
            "n_val_micro": int(val_states["micro"]["cond"].size(0)),
            "n_train_macro": int(train_states["macro"]["cond"].size(0)),
            "n_val_macro": int(val_states["macro"]["cond"].size(0)),
        },
        "train": train_states,
        "val": val_states,
        "val_cl_prompts": val_cl_prompts,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        tmp = f"{cache_path}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, cache_path)
        print(
            f"[Cache] Saved {cache_path} | train_micro={payload['meta']['n_train_micro']} "
            f"val_micro={payload['meta']['n_val_micro']} "
            f"train_macro={payload['meta']['n_train_macro']} "
            f"val_macro={payload['meta']['n_val_macro']}",
            flush=True,
        )
    return payload


# ---------------------------------------------------------------------------
# 3. Head Training Loop (Arm 1 & Arm 2)
# ---------------------------------------------------------------------------


def train_callosum_head(
    mode: str,
    level_name: str,
    train_bucket: Dict[str, torch.Tensor],
    whitener: Any,
    d_z: int,
    cond_dim: int,
    hidden_dim: int,
    principal_rank: int,
    num_modes: int,
    num_layers: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
    use_prev_jitter: bool = False,
    prev_jitter_cos: float = 0.80,
    prev_jitter_prob: float = 0.40,
) -> Tuple[CorpusCallosumReadoutV1, Dict[str, Any]]:
    """Train one `CorpusCallosumReadoutV1` head (`micro` or `macro`) on cached Right-Brain states."""
    set_seed(int(seed))
    head = CorpusCallosumReadoutV1(
        mode=mode,
        d_z=d_z,
        cond_dim=cond_dim,
        hidden_dim=hidden_dim,
        principal_rank=principal_rank,
        num_modes=num_modes,
        num_layers=num_layers,
        train_ode_steps=4,
    ).to(device)
    head.train()

    n_samples = int(train_bucket["cond"].size(0))
    eff_bs = max(1, min(int(batch_size), n_samples))
    non_block = device.type == "cuda"

    # Keep whitener on target device (frozen)
    whitener_dev = whitener.to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=1e-2)
    warmup_steps = max(1, min(100, int(steps) // 10))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(int(steps) - warmup_steps, 1))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    cond_cpu = train_bucket["cond"]
    u_ctx_cpu = train_bucket["u_ctx"]
    u_prev_cpu = train_bucket["u_prev"]
    u_macro_cpu = train_bucket["u_macro"]
    u_gt_cpu = train_bucket["u_gt"]
    has_prev_cpu = train_bucket["has_prev"].bool()

    t0 = time.perf_counter()
    log_every = max(1, int(steps) // 5)
    last_metrics: Dict[str, float] = {}
    loss_hist: List[float] = []
    rng_gen = torch.Generator(device="cpu")
    rng_gen.manual_seed(int(seed) + 13501)

    for step_i in range(1, int(steps) + 1):
        idx = torch.randint(0, n_samples, (eff_bs,), generator=rng_gen)
        cond_b = cond_cpu[idx].to(device=device, dtype=torch.float32, non_blocking=non_block)
        u_ctx_b = u_ctx_cpu[idx].to(device=device, dtype=torch.float32, non_blocking=non_block)
        u_prev_raw = u_prev_cpu[idx].to(device=device, dtype=torch.float32, non_blocking=non_block)
        has_prev_b = has_prev_cpu[idx].to(device=device, non_blocking=non_block)
        u_prev_b = torch.where(has_prev_b.unsqueeze(-1), u_prev_raw, torch.zeros_like(u_prev_raw))
        u_macro_b = u_macro_cpu[idx].to(device=device, dtype=torch.float32, non_blocking=non_block)
        u_gt_b = u_gt_cpu[idx].to(device=device, dtype=torch.float32, non_blocking=non_block)

        # Scheduled on-policy write-back jitter in second half of training (#092)
        jit_active = bool(use_prev_jitter and (step_i > int(steps) // 2))

        optimizer.zero_grad(set_to_none=True)
        loss, metrics = head.compute_loss(
            z1_wht=u_gt_b,
            cond=cond_b,
            whitener=whitener_dev,
            u_prev=u_prev_b,
            u_macro=u_macro_b,
            u_ctx=u_ctx_b,
            prev_jitter_cos=(prev_jitter_cos if jit_active else None),
            prev_jitter_prob=(prev_jitter_prob if jit_active else 0.0),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        last_metrics = metrics
        loss_hist.append(float(metrics.get("loss_total", 0.0)))
        if step_i == 1 or step_i == int(steps) or (step_i % log_every == 0):
            print(
                f"[Train:{mode}:{level_name}] step={step_i}/{steps} "
                f"loss={metrics['loss_total']:.3f} geo={metrics['loss_geo_win']:.3f} "
                f"vel={metrics['loss_vel']:.3f} scr={metrics['loss_scorer']:.3f} "
                f"rep={metrics['loss_repel']:.3f} ent={metrics['mode_entropy']:.2f} "
                f"a={metrics['mean_alpha']:.2f} b={metrics['mean_beta']:.2f} rho={metrics['mean_rho']:.2f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    head.eval()
    return head, {
        "mode": mode,
        "level": level_name,
        "steps": int(steps),
        "batch_size": int(eff_bs),
        "lr": float(lr),
        "param_count": int(sum(p.numel() for p in head.parameters())),
        "elapsed_s": float(time.perf_counter() - t0),
        "final_loss": float(loss_hist[-1]) if loss_hist else 0.0,
        "last_metrics": last_metrics,
    }


# ---------------------------------------------------------------------------
# 4. Unified Val State Evaluation (Arm 0 / Arm 1 / Arm 2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_head_on_val_states(
    head: nn.Module,
    val_bucket: Dict[str, torch.Tensor],
    whitener: Any,
    device: torch.device,
    flow_steps: int = 8,
    batch_size: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate legacy `ModeQuerySubspaceGeodesicHeadV5` OR `CorpusCallosumReadoutV1` on cached Val states."""
    head.eval()
    n_total = int(val_bucket["cond"].size(0))
    non_block = device.type == "cuda"
    gen = _make_generator(device, int(seed) + 13599)

    u_bk_parts: List[torch.Tensor] = []
    scores_parts: List[torch.Tensor] = []
    alpha_parts: List[torch.Tensor] = []
    beta_parts: List[torch.Tensor] = []
    rho_parts: List[torch.Tensor] = []
    rms_parts: List[torch.Tensor] = []

    is_callosum = isinstance(head, CorpusCallosumReadoutV1)

    for st in range(0, n_total, max(1, int(batch_size))):
        ed = min(st + max(1, int(batch_size)), n_total)
        cond_b = val_bucket["cond"][st:ed].to(device=device, dtype=torch.float32, non_blocking=non_block)
        u_prev_raw = val_bucket["u_prev"][st:ed].to(device=device, dtype=torch.float32, non_blocking=non_block)
        has_prev_b = val_bucket["has_prev"][st:ed].bool().to(device=device, non_blocking=non_block)
        u_prev_b = torch.where(has_prev_b.unsqueeze(-1), u_prev_raw, torch.zeros_like(u_prev_raw))
        u_macro_b = val_bucket["u_macro"][st:ed].to(device=device, dtype=torch.float32, non_blocking=non_block)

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
            u_bk_b = br["u_bk"]
            e_sc_b = br["energy_scores"]
            alpha_parts.append(br["alpha_eff"].detach().cpu())
            beta_parts.append(br["beta_t"].detach().cpu())
            rho_parts.append(br["rho_k"].detach().cpu())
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
            u_bk_b = br["u_bk"]
            e_sc_b = br["energy_scores"]
            alpha_parts.append(torch.zeros((ed - st, 1), dtype=torch.float32))
            beta_parts.append(torch.zeros((ed - st, 1), dtype=torch.float32))
            rho_parts.append(torch.ones((ed - st, u_bk_b.size(1), 1), dtype=torch.float32))

        top1_idx = e_sc_b.argmax(dim=-1)
        rows_b = torch.arange(ed - st, device=device)
        u_top1_b = u_bk_b[rows_b, top1_idx]
        _, _, diag = whitener.to_left_brain_pair(
            whitener.unit_to_wht_shell(u_top1_b), return_diagnostics=True
        )
        rms_parts.append(diag["pre_proj_wht_rms"].detach().cpu())
        u_bk_parts.append(u_bk_b.detach().cpu())
        scores_parts.append(e_sc_b.detach().cpu())

    u_bk = F.normalize(torch.cat(u_bk_parts, dim=0).float(), p=2, dim=-1, eps=1e-6)  # (N, K, D)
    e_sc = torch.cat(scores_parts, dim=0).float()  # (N, K)
    u_gt = F.normalize(val_bucket["u_gt"].float(), p=2, dim=-1, eps=1e-6)
    u_ctx = F.normalize(val_bucket["u_ctx"].float(), p=2, dim=-1, eps=1e-6)
    u_prev = val_bucket["u_prev"].float()
    has_prev = val_bucket["has_prev"].bool() & (u_prev.norm(p=2, dim=-1) > 1e-4)

    n_items, k_modes, _ = u_bk.shape
    rows = torch.arange(n_items)

    cos_bk_gt = (u_bk * u_gt.unsqueeze(1)).sum(dim=-1)  # (N, K)
    top1_idx = e_sc.argmax(dim=-1)
    oracle_idx = cos_bk_gt.argmax(dim=-1)
    u_top1 = u_bk[rows, top1_idx]
    u_oracle = u_bk[rows, oracle_idx]

    top1_wht_cos = float((u_top1 * u_gt).sum(dim=-1).mean().item())
    oracle_wht_cos = float((u_oracle * u_gt).sum(dim=-1).mean().item())
    oracle_acc = float((top1_idx == oracle_idx).float().mean().item())

    # Pairwise inter-branch diversity across K modes
    pair_vals: List[float] = []
    if k_modes >= 2:
        sim_kk = torch.bmm(u_bk, u_bk.transpose(1, 2))
        tri = torch.triu(torch.ones((k_modes, k_modes), dtype=torch.bool), diagonal=1)
        pair_vals = [float(x) for x in sim_kk[:, tri].reshape(-1).tolist()]

    # CopyPrevTrap (strictly matching #131 S0 definition)
    if bool(has_prev.any()):
        u_p_n = F.normalize(u_prev[has_prev], p=2, dim=-1, eps=1e-6)
        cos_top1_prev = (u_top1[has_prev] * u_p_n).sum(dim=-1)
        cos_top1_gt_p = (u_top1[has_prev] * u_gt[has_prev]).sum(dim=-1)
        copy_prev_trap = float((cos_top1_prev > cos_top1_gt_p).float().mean().item())

        cos_bk_prev = (u_bk[has_prev] * u_p_n.unsqueeze(1)).sum(dim=-1)
        branch_trapped = cos_bk_prev > cos_bk_gt[has_prev]
        mean_branch_trap = float(branch_trapped.float().mean().item())
        any_escape_rate = float((~branch_trapped).any(dim=-1).float().mean().item())
        n_with_prev = int(has_prev.sum().item())
    else:
        copy_prev_trap = 0.0
        mean_branch_trap = 0.0
        any_escape_rate = 1.0
        n_with_prev = 0

    # Exact 2-vector Gram-Schmidt parallel vs orthogonal decomposition onto span(u_ctx, u_prev)
    u_prev_masked = torch.where(has_prev.unsqueeze(-1), u_prev, torch.zeros_like(u_prev))
    orth_top1 = decompose_parallel_orthogonal(u_top1, u_gt, u_ctx, u_prev_masked)
    orth_oracle = decompose_parallel_orthogonal(u_oracle, u_gt, u_ctx, u_prev_masked)

    ema_f = head.branch_load_ema.detach().cpu().float()
    ema_p = ema_f.clamp(min=1e-6)
    ema_p = ema_p / ema_p.sum().clamp(min=1e-6)
    ema_ent = float(-(ema_p * torch.log(ema_p)).sum().item())

    alpha_all = torch.cat(alpha_parts, dim=0).float()
    beta_all = torch.cat(beta_parts, dim=0).float()
    rho_all = torch.cat(rho_parts, dim=0).float()
    mean_alpha = (
        float(alpha_all[has_prev].mean().item())
        if bool(has_prev.any())
        else float(alpha_all.mean().item())
    )

    gt_par_e = float(orth_top1["gt_parallel_energy_frac"])
    pred_par_e = float(orth_top1["pred_parallel_energy_frac"])

    return {
        "n_items": int(n_items),
        "n_with_prev": int(n_with_prev),
        "param_count": int(sum(p.numel() for p in head.parameters())),
        "top1_wht_cos": top1_wht_cos,
        "oracle_best4_wht_cos": oracle_wht_cos,
        "oracle_gap": oracle_wht_cos - top1_wht_cos,
        "copy_prev_trap": copy_prev_trap,
        "mean_branch_trap": mean_branch_trap,
        "any_of_k_escape_rate": any_escape_rate,
        "pair_cos_mean": _safe_mean(pair_vals),
        "pair_cos_p10": _quantile(pair_vals, 0.10),
        "pair_cos_p50": _quantile(pair_vals, 0.50),
        "pair_cos_p90": _quantile(pair_vals, 0.90),
        "gt_par_E": gt_par_e,
        "pred_par_E": pred_par_e,
        "par_E_ratio": pred_par_e / max(gt_par_e, 1e-6),
        "orth_dir_cos_top1": float(orth_top1["orthogonal_dir_cos"]),
        "orth_dir_cos_oracle": float(orth_oracle["orthogonal_dir_cos"]),
        "parallel_contrib_top1": float(orth_top1["parallel_contribution"]),
        "orthogonal_contrib_top1": float(orth_top1["orthogonal_contribution"]),
        "oracle_acc": oracle_acc,
        "branch_load_ema": [float(x) for x in ema_f.tolist()],
        "branch_load_entropy": ema_ent,
        "selected_branch_hist": [
            float((top1_idx == ki).float().mean().item()) for ki in range(k_modes)
        ],
        "mean_alpha": mean_alpha,
        "mean_beta": float(beta_all.mean().item()),
        "mean_rho": float(rho_all.mean().item()),
        "pre_proj_wht_rms": float(torch.cat(rms_parts, dim=0).float().mean().item()),
    }


# ---------------------------------------------------------------------------
# 5. Closed-Loop Multi-Beat Rollout Scorecard & Curated Showcase
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_arm_closed_loop(
    planner: Phase5V6ReasoningPlanner,
    micro_callosum: Optional[CorpusCallosumReadoutV1],
    macro_callosum: Optional[CorpusCallosumReadoutV1],
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_prompts: Sequence[Dict[str, str]],
    thresholds: Dict[str, float],
    eval_args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run bilingual showcase + Val closed-loop rollout with `disable_pointer=True` and measure `CopyPrevTrap_CL`."""
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    num_rounds = int(lb_cfg.get("num_rounds", 4))
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = int(getattr(eval_args, "flow_steps", 8))

    with attach_callosum_to_planner_ctx(
        planner,
        micro_callosum=micro_callosum,
        macro_callosum=macro_callosum,
        disable_pointer=True,
    ):
        # 1. Curated Bilingual Showcase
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
            coarse_proj_k=getattr(eval_args, "eval_coarse_proj_k", None),
        )
        showcase_rows: List[Dict[str, Any]] = []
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

        # 2. Stratified Held-Out Val Closed-Loop Scorecard + CopyPrevTrap_CL
        n_p = len(val_prompts)
        prompt_strs = [p["ctx_text"] for p in val_prompts]
        tgt_strs = [p["target_text"] for p in val_prompts]
        chunk_bs = max(1, min(8, int(getattr(eval_args, "cl_batch_size", 8))))
        max_total_beats = min(12, max(4, int(eval_args.max_sentences) * 3))

        nat_texts: List[str] = []
        turn_stopped_all: List[bool] = []
        stop_beats_all: List[int] = []
        all_rt_cos: List[float] = []
        ans_u_traces_all: List[List[torch.Tensor]] = []
        utf8_ok = 0

        for st in range(0, n_p, chunk_bs):
            ed = min(st + chunk_bs, n_p)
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
                coarse_proj_k=getattr(eval_args, "eval_coarse_proj_k", None),
            )
            traces = roll["beat_traces"]
            for b_loc in range(ed - st):
                txt_b = roll["natural_texts"][b_loc]
                nat_texts.append(txt_b)
                if "\ufffd" not in txt_b:
                    utf8_ok += 1
                turn_stopped_all.append(bool(roll["turn_stopped"][b_loc]))
                stop_beats_all.append(min(int(roll["first_stop_beat"][b_loc]), max(len(traces), 1)))
                ans_u_traces_all.append(roll["ans_u_trace"][b_loc])
                for tr in traces:
                    all_rt_cos.append(float(tr["rt_cos"][b_loc].item()))

    # Semantic R@1 + Entity Recall + CopyPrevTrap_CL (on multi-beat traces)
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

    gen_vs_gt_cos = float((u_gen * u_ref).sum(dim=-1).mean().item())
    sim_mat = torch.matmul(u_gen, u_ref.T).cpu()
    r1_hits = 0
    for i in range(n_p):
        ranked = torch.argsort(sim_mat[i], descending=True).tolist()
        if ranked and (ranked[0] == i or tgt_strs[ranked[0]] == tgt_strs[i]):
            r1_hits += 1

    # Closed-loop CopyPrevTrap_CL: across consecutive spoken answer beats t >= 1,
    # fraction where cos_wht(u_t, u_{t-1}) > cos_wht(u_t, u_ref_wht)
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
    }
    return showcase_rows, cl_metrics


# ---------------------------------------------------------------------------
# 6. Four Acceptance Gates Evaluation & Markdown Report
# ---------------------------------------------------------------------------


def evaluate_acceptance_gates(
    arm0: Dict[str, Any],
    cand: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate a candidate arm (Arm 1 or Arm 2) against Arm 0 across our 4 acceptance gates."""
    m0 = arm0["val_micro"]
    mc = cand["val_micro"]
    cl0 = arm0["val_closed_loop"]
    clc = cand["val_closed_loop"]

    g1_pass = (mc["copy_prev_trap"] < 0.15) and (mc["copy_prev_trap"] <= m0["copy_prev_trap"] - 0.10)
    g2_pass = (mc["orth_dir_cos_top1"] >= m0["orth_dir_cos_top1"] + 0.03) and (
        mc["par_E_ratio"] < 1.80
    )
    g3_pass = (
        (mc["pair_cos_mean"] < 0.65)
        and (mc["branch_load_entropy"] > 1.10)
        and (mc["oracle_acc"] > 0.35)
    )
    g4_pass = (
        (mc["top1_wht_cos"] >= m0["top1_wht_cos"] - 0.01)
        and (clc["copy_prev_trap_cl"] <= cl0["copy_prev_trap_cl"])
        and (clc["mean_rt_cos"] >= 0.80)
        and (clc["non_stutter"] >= 0.90)
    )

    gates = {
        "gate1_trap_collapse": {
            "pass": bool(g1_pass),
            "rule": "micro CopyPrevTrap < 15.0% AND <= Arm0 - 10.0pp",
            "observed": f"{_fmt_pct(mc['copy_prev_trap'])} (Arm0={_fmt_pct(m0['copy_prev_trap'])})",
        },
        "gate2_orth_progression": {
            "pass": bool(g2_pass),
            "rule": "micro orth_dir_cos >= Arm0 + 0.030 AND pred_par_E/gt_par_E < 1.80x",
            "observed": (
                f"orth={_fmt_f3(mc['orth_dir_cos_top1'])} (Arm0={_fmt_f3(m0['orth_dir_cos_top1'])}), "
                f"par_ratio={mc['par_E_ratio']:.2f}x (Arm0={m0['par_E_ratio']:.2f}x)"
            ),
        },
        "gate3_multimodal_diversity": {
            "pass": bool(g3_pass),
            "rule": "micro pair_cos < 0.65 AND branch_ent > 1.10 AND oracle_acc > 35.0%",
            "observed": (
                f"pair_cos={_fmt_f3(mc['pair_cos_mean'])}, "
                f"ent={mc['branch_load_entropy']:.2f}, "
                f"oracle_acc={_fmt_pct(mc['oracle_acc'])}"
            ),
        },
        "gate4_fidelity_and_closed_loop": {
            "pass": bool(g4_pass),
            "rule": "micro top1_wht >= Arm0 - 0.010 AND CL_Trap <= Arm0 AND CL_RT >= 0.80 AND NonStut >= 90%",
            "observed": (
                f"wht={_fmt_f3(mc['top1_wht_cos'])} (Arm0={_fmt_f3(m0['top1_wht_cos'])}), "
                f"CL_Trap={_fmt_pct(clc['copy_prev_trap_cl'])} (Arm0={_fmt_pct(cl0['copy_prev_trap_cl'])}), "
                f"CL_RT={_fmt_f3(clc['mean_rt_cos'])}, NonStut={_fmt_pct(clc['non_stutter'])}"
            ),
        },
    }
    gates["all_passed"] = all(v["pass"] for v in gates.values())
    gates["passed_count"] = sum(1 for k, v in gates.items() if k.startswith("gate") and v["pass"])
    return gates


def format_callosum_markdown_report(report: Dict[str, Any]) -> str:
    """Format full 3-arm Corpus Callosum v0 probe report into crisp Markdown."""
    meta = report.get("meta", {})
    arms = report.get("arms", [])
    lines: List[str] = [
        "# Corpus Callosum v0 — 3-Arm Innovation-Flow Controlled Probe Report (#135)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**Steps**: `{meta.get('steps', 0)}` | **Batch Size**: `{meta.get('batch_size', 0)}` | "
        f"**LR**: `{meta.get('lr', 0)}` | **Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **Cache Split**: `train_turns={meta.get('n_train_turns', 0)}` "
        f"(`micro={meta.get('n_train_micro', 0)}`, `macro={meta.get('n_train_macro', 0)}`) | "
        f"`val_turns={meta.get('n_val_turns', 0)}` "
        f"(`micro={meta.get('n_val_micro', 0)}`, `macro={meta.get('n_val_macro', 0)}`)",
        "",
    ]

    # 1. Val Latent Side-by-Side (Micro & Macro)
    for lvl_title, lvl_key in (("1. Val Micro-Beat Latent Scorecard", "val_micro"), ("2. Val Macro-Sentence Latent Scorecard", "val_macro")):
        lines += [
            f"## {lvl_title}",
            "",
            "| Arm | Params | `top1_wht` | `oracle_bo4` | `CopyPrevTrap` | `pair_cos(K=4)` | `pred_par_E` (`gt`) | `orth_top1` | `orth_ora` | `OracleAcc` | `BranchEnt` | `alpha` | `beta` | `rho` |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in arms:
            m = a[lvl_key]
            lines.append(
                f"| `{a['arm']}` | `{m['param_count'] / 1e6:.2f}M` | `{_fmt_f3(m['top1_wht_cos'])}` | "
                f"`{_fmt_f3(m['oracle_best4_wht_cos'])}` | **`{_fmt_pct(m['copy_prev_trap'])}`** | "
                f"`{_fmt_f3(m['pair_cos_mean'])}` | `{_fmt_f3(m['pred_par_E'])}` (`{_fmt_f3(m['gt_par_E'])}`, `{m['par_E_ratio']:.2f}x`) | "
                f"**`{_fmt_f3(m['orth_dir_cos_top1'])}`** | `{_fmt_f3(m['orth_dir_cos_oracle'])}` | "
                f"`{_fmt_pct(m['oracle_acc'])}` | `{m['branch_load_entropy']:.2f}` | "
                f"`{m['mean_alpha']:.2f}` | `{m['mean_beta']:.2f}` | `{m['mean_rho']:.2f}` |"
            )
        lines.append("")

    # 3. Closed-Loop Multi-Beat Write-Back Scorecard
    lines += [
        "## 3. Closed-Loop Multi-Beat Write-Back Rollout Scorecard (`disable_pointer=True`)",
        "",
        "| Arm | `CL RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` | `CopyPrevTrap_CL` | `AdjBeatCos_CL` | `StopBeat` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        cl = a["val_closed_loop"]
        lines.append(
            f"| `{a['arm']}` | `{_fmt_f3(cl['mean_rt_cos'])}` | `{_fmt_pct(cl['val_closed_loop_sem_r1'])}` | "
            f"`{_fmt_pct(cl['entity_recall'])}` | `{_fmt_pct(cl['non_stutter'])}` | "
            f"`{_fmt_pct(cl['utf8_valid_rate'])}` | **`{_fmt_pct(cl['copy_prev_trap_cl'])}`** | "
            f"`{_fmt_f3(cl['mean_adj_beat_cos_cl'])}` | `{cl['mean_stop_beat']:.2f}` |"
        )
    lines.append("")

    # 4. Acceptance Gates PASS/FAIL Matrix
    gates_map = report.get("acceptance_gates", {})
    if gates_map:
        lines += [
            "## 4. Acceptance Gates Evaluation (vs Arm 0 `legacy_v63_no_ptr`)",
            "",
            "| Arm | Gate | Status | Criterion | Observed |",
            "|---|---|---|---|---|",
        ]
        for arm_name, g_dict in gates_map.items():
            for gk in (
                "gate1_trap_collapse",
                "gate2_orth_progression",
                "gate3_multimodal_diversity",
                "gate4_fidelity_and_closed_loop",
            ):
                g = g_dict[gk]
                badge = "**PASS**" if g["pass"] else "FAIL"
                lines.append(f"| `{arm_name}` | `{gk}` | {badge} | `{g['rule']}` | `{g['observed']}` |")
            summary_badge = "**ALL 4 PASS**" if g_dict["all_passed"] else f"{g_dict['passed_count']}/4 PASS"
            lines.append(f"| `{arm_name}` | **OVERALL** | {summary_badge} | - | - |")
        lines.append("")

    # 5. Verbatim Decoded Bilingual Showcase Outputs Side-by-Side
    if arms and arms[0].get("showcase"):
        lines += ["## 5. Verbatim Bilingual Showcase Outputs (Side-by-Side Across Arm 0 / Arm 1 / Arm 2)", ""]
        n_sc = len(arms[0]["showcase"])
        for idx in range(n_sc):
            base_row = arms[0]["showcase"][idx]
            lines.append(f"### `{base_row['tag']}` (`{base_row['lang']}`)")
            lines.append(f"- **Prompt**: `{base_row['prompt']}`")
            lines.append("")
            lines.append("| Arm | `RT` | `NonStut` | `<think>` | `<answer>` |")
            lines.append("|---|---:|---:|---|---|")
            for a in arms:
                r = a["showcase"][idx]
                th = (r["decoded_think"] or "(0-think)").replace("|", "\\|").replace("\n", " ")
                ans = (r["answer_text"] or "").replace("|", "\\|").replace("\n", " ")
                lines.append(
                    f"| `{a['arm']}` | `{r['mean_rt_cos']:.3f}` | `{_fmt_pct(r['non_stutter'])}` | `{th}` | `{ans}` |"
                )
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. Synthetic Tiny Fixtures (Fast CPU Smoke Testing)
# ---------------------------------------------------------------------------


class _SyntheticTinyP1Encoder(nn.Module):
    """Minimal P1-compatible encoder for `--synthetic_tiny` CPU smoke tests."""

    def __init__(self, vocab_size: int = 8000, d_model: int = 32, z_dim: int = 128) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_z = int(z_dim)
        self.z_dim = int(z_dim)
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_z)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.emb(ids) * attention_mask.float().unsqueeze(-1)

    def encode_dual(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden: bool = False,
        center_subspace: bool = True,
    ) -> Dict[str, torch.Tensor]:
        _ = center_subspace
        m = attention_mask.float().unsqueeze(-1)
        h_tok = self.emb(ids) * m
        pooled = h_tok.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        z_raw = math.sqrt(float(self.d_z)) * F.normalize(
            self.proj(pooled), p=2, dim=-1, eps=1e-6
        )
        out: Dict[str, torch.Tensor] = {"z_god": z_raw}
        if return_hidden:
            out["h_tokens"] = h_tok
        return out


def _build_synthetic_tiny_env(
    tokenizer: CharTokenizer,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build tiny CPU-fast synthetic encoder, planner, Left Brain, and bilingual CoT records."""
    set_seed(int(seed))
    d_z = 128
    d_model = 48
    encoder = _SyntheticTinyP1Encoder(
        vocab_size=tokenizer.vocab_size, d_model=32, z_dim=d_z
    ).to(device).eval()

    planner = Phase5V6ReasoningPlanner(
        backbone_mode="gated_deltanet_ptrgen",
        d_z=d_z,
        d_model=d_model,
        cond_dim=d_model,
        principal_rank=32,
        num_modes=4,
        num_macro_layers=1,
        num_micro_layers=1,
        num_flow_layers=1,
        train_ode_steps=2,
        max_beats_per_sent=4,
        max_think_beats=2,
        deltanet_heads=4,
        deltanet_d_k=12,
        deltanet_d_v=12,
        d_sel=24,
        d_ptr=24,
        pure_scalar_gate=True,
        use_soft_gs=True,
        a_ids_min_floor_spans=2,
        use_bilingual_chunker=True,
        max_en_chunk_tokens=24,
        copy_snap_threshold=0.55,
    ).to(device).eval()

    broca = SimplexFlowBrocaV43(
        d_z=d_z,
        d_model=32,
        d_macro=d_z,
        d_ctx=32,
        d_flow=32,
        d_ptr=16,
        n_layers=1,
        n_heads=4,
        vocab_size=tokenizer.vocab_size,
        max_beats=8,
        stabilize_bf16=True,
    ).to(device).eval()
    len_pred = AnchorV4ChunkLengthPredictor(
        d_z=d_z, d_model=32, d_macro=d_z, d_ctx=32, hidden_dim=32, max_beats=8
    ).to(device).eval()
    pca = PrincipalSubspaceBasis(d_z=d_z)
    pca.fit(torch.randn(64, d_z))

    left_bundle: Dict[str, Any] = {
        "broca": broca,
        "length_predictor": len_pred,
        "stats": {
            "g_mean": torch.zeros(d_z, dtype=torch.float32),
            "g_std": torch.ones(d_z, dtype=torch.float32),
        },
        "config": {
            "num_rounds": 1,
            "ode_steps_per_round": 2,
            "warm_start_t": 0.35,
            "max_canvas_len": 8,
            "max_canvas_len_en": 10,
            "canvas_margin": 2,
        },
        "pca": pca,
        "v46_model": None,
        "v46_zh_k128_mode": "exact",
    }

    base_records = [
        {
            "prompt_text": "什么是哈希表？请说明平均查找复杂度。",
            "prompt_beats": ["什么是哈希表？", "请说明平均查找复杂度。"],
            "prompt_roles": [1, 1],
            "need_think": True,
            "think_beats": ["哈希表使用散列函数映射键。", "平均查找时间是常数级。"],
            "ans_sents": ["哈希表通过散列函数快速定位键值。", "其平均查找时间复杂度为O(1)。"],
            "lang": "zh",
            "domain": "qa",
        },
        {
            "prompt_text": "一个水池每小时进水12吨，排水4吨，容量48吨，几小时装满？",
            "prompt_beats": ["一个水池每小时进水12吨，排水4吨，容量48吨，", "几小时装满？"],
            "prompt_roles": [0, 1],
            "need_think": True,
            "think_beats": ["每小时净进水12减4等于8吨。", "48除以8等于6小时。"],
            "ans_sents": ["水池每小时净进水8吨。", "因此从空池装满需要6小时。"],
            "lang": "zh",
            "domain": "math",
        },
        {
            "prompt_text": "What is the boiling point of water at standard atmospheric pressure?",
            "prompt_beats": ["What is the boiling point of water at standard atmospheric pressure?"],
            "prompt_roles": [1],
            "need_think": False,
            "think_beats": [],
            "ans_sents": [
                "At standard pressure, water boils at 100 degrees Celsius.",
                "This corresponds to 212 degrees Fahrenheit.",
            ],
            "lang": "en",
            "domain": "qa",
        },
        {
            "prompt_text": "Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix which is throttled. What is Atlas status?",
            "prompt_beats": [
                "Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix which is throttled.",
                "What is Atlas status?",
            ],
            "prompt_roles": [0, 1],
            "need_think": True,
            "think_beats": ["Atlas calls Nova.", "Nova routes to throttled Helix."],
            "ans_sents": [
                "Following the service chain, Atlas reaches Cache Helix.",
                "Therefore the final status of Service Atlas is throttled.",
            ],
            "lang": "en",
            "domain": "logic",
        },
    ]
    records: List[Dict[str, Any]] = []
    for rep in range(5):
        for r in base_records:
            records.append(
                {
                    **r,
                    "prompt_text": f"[{rep}] {r['prompt_text']}",
                }
            )

    thresholds = {
        "need_think_threshold": 0.50,
        "think_stop_threshold": 0.50,
        "beat_stop_threshold": 0.50,
        "turn_stop_threshold": 0.50,
    }
    return {
        "encoder": encoder,
        "planner": planner,
        "left_bundle": left_bundle,
        "records": records,
        "thresholds": thresholds,
    }


# ---------------------------------------------------------------------------
# 8. Main 3-Arm Pipeline Orchestrator & CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Corpus Callosum v0 — 0-CU 3-Arm Controlled Innovation-Flow Probe (#135)"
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
    p.add_argument("--v46_zh_k128_mode", type=str, default="exact", choices=["exact", "coarse"])
    p.add_argument("--v46_lora_r", type=int, default=16)
    p.add_argument("--v46_lora_alpha", type=float, default=16.0)
    p.add_argument("--v46_prior_weight", type=float, default=0.1)
    p.add_argument(
        "--data_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument(
        "--cache_dir",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/corpus_callosum_v0_135",
    )
    p.add_argument(
        "--ckpt_out_dir",
        type=str,
        default="checkpoints/corpus_callosum_v0_135",
    )
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--n_val_turns", type=int, default=400)
    p.add_argument("--n_cl_prompts", type=int, default=16)
    p.add_argument("--extract_batch_size", type=int, default=32)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--k_simplex_rerank", type=int, default=4)
    p.add_argument("--eval_coarse_proj_k", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--prev_jitter_cos", type=float, default=0.80)
    p.add_argument("--prev_jitter_prob", type=float, default=0.40)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rebuild_cache", action="store_true")
    p.add_argument("--synthetic_tiny", action="store_true")
    return p


def run_corpus_callosum_v0_probe(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the full 3-arm Corpus Callosum v0 controlled experiment and write reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    device = torch.device("cpu") if args.synthetic_tiny else resolve_s0_device(args.device)
    use_bf16 = bool(device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()

    print(
        f"[CallosumV0] device={device} synthetic_tiny={args.synthetic_tiny} "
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
        eff_n_val = min(int(args.n_val_turns), 4)
        eff_n_cl = min(int(args.n_cl_prompts), 4)
        eff_flow_steps = min(int(args.flow_steps), 2)
        eff_k_rerank = 1
        eff_num_layers = 1
        eff_extract_bs = 4
    else:
        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"]
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

        pca_basis = attach_p4_pca_basis_if_present(left_bundle, args.p4_ckpt, device)
        if pca_basis is None and args.pca_basis and os.path.isfile(args.pca_basis):
            pca_basis = PrincipalSubspaceBasis.load(args.pca_basis, device=device)
            left_bundle["pca"] = pca_basis
            print(f"[CallosumV0] Loaded PCA basis from {args.pca_basis}", flush=True)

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

        # Strictly lock whitener to frozen #098 Left Brain + Principal-128 basis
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
                print(f"[CallosumV0] Loaded principal_basis from {args.principal_basis_path}", flush=True)

        records = load_cot_jsonl_records(args.data_path)
        eff_n_val = int(args.n_val_turns)
        eff_n_cl = int(args.n_cl_prompts)
        eff_flow_steps = int(args.flow_steps)
        eff_k_rerank = int(args.k_simplex_rerank)
        eff_num_layers = int(args.num_layers)
        eff_extract_bs = int(args.extract_batch_size)

    # Freeze all Right-Brain parameters permanently
    planner.eval()
    for p in planner.parameters():
        p.requires_grad_(False)

    cache_path = os.path.join(args.cache_dir, "callosum_v0_states_cache.pt")
    cache = build_or_load_callosum_state_cache(
        cache_path=cache_path,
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
        rebuild=bool(args.rebuild_cache),
    )

    use_bil = bool(planner.use_bilingual_chunker)
    eval_args = argparse.Namespace(
        seed=int(args.seed),
        bf16=use_bf16,
        cl_batch_size=4 if args.synthetic_tiny else 8,
        flow_steps=eff_flow_steps,
        k_simplex_rerank=eff_k_rerank,
        eval_coarse_proj_k=(
            None if args.synthetic_tiny else (int(args.eval_coarse_proj_k) if args.eval_coarse_proj_k else None)
        ),
        max_think_beats=min(2, int(planner.max_think_beats)) if args.synthetic_tiny else max(8, int(planner.max_think_beats)),
        max_sentences=2 if args.synthetic_tiny else 4,
        max_beats_per_sent=3 if args.synthetic_tiny else 8,
        max_sent_chars=64 if args.synthetic_tiny else (120 if use_bil else 88),
        max_ctx_len=48 if args.synthetic_tiny else 96,
        max_active_len=96 if args.synthetic_tiny else 192,
    )

    d_z = int(planner.d_z)
    cond_dim = int(planner.cond_dim)
    principal_rank = int(planner.principal_rank)
    num_modes = int(planner.num_modes)
    val_cl_prompts = cache["val_cl_prompts"]

    arms_results: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Arm 0: Legacy v6.3 10k (`disable_pointer=True`)
    # ------------------------------------------------------------------
    t_arm0 = time.perf_counter()
    print("[CallosumV0] Evaluating Arm 0 (legacy_v63_no_ptr)...", flush=True)
    arm0_micro = evaluate_head_on_val_states(
        head=planner.micro_flow_head,
        val_bucket=cache["val"]["micro"],
        whitener=planner.whitener,
        device=device,
        flow_steps=eff_flow_steps,
        batch_size=int(args.batch_size),
        seed=int(args.seed),
    )
    arm0_macro = evaluate_head_on_val_states(
        head=planner.macro_flow_head,
        val_bucket=cache["val"]["macro"],
        whitener=planner.whitener,
        device=device,
        flow_steps=eff_flow_steps,
        batch_size=int(args.batch_size),
        seed=int(args.seed) + 17,
    )
    arm0_sc, arm0_cl = evaluate_arm_closed_loop(
        planner=planner,
        micro_callosum=None,
        macro_callosum=None,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        val_prompts=val_cl_prompts,
        thresholds=thresholds,
        eval_args=eval_args,
        device=device,
    )
    arm0_payload = {
        "arm": "legacy_v63_no_ptr",
        "mode": "legacy_v63",
        "elapsed_s": float(time.perf_counter() - t_arm0),
        "train_info": None,
        "val_micro": arm0_micro,
        "val_macro": arm0_macro,
        "val_closed_loop": arm0_cl,
        "showcase": arm0_sc,
    }
    arms_results.append(arm0_payload)
    print(
        f"[Arm0:legacy_v63_no_ptr] micro wht={arm0_micro['top1_wht_cos']:.3f} "
        f"trap={_fmt_pct(arm0_micro['copy_prev_trap'])} pair={arm0_micro['pair_cos_mean']:.3f} "
        f"orth={arm0_micro['orth_dir_cos_top1']:.3f} | CL RT={arm0_cl['mean_rt_cos']:.3f} "
        f"CL_Trap={_fmt_pct(arm0_cl['copy_prev_trap_cl'])} ({arm0_payload['elapsed_s']:.1f}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 1 (`callosum_full_u_indep4`) & Arm 2 (`callosum_delta_v0`)
    # ------------------------------------------------------------------
    arm_specs = (
        {
            "arm": "callosum_full_u_indep4",
            "mode": "full_u_indep4",
            "use_prev_jitter": False,
        },
        {
            "arm": "callosum_delta_v0",
            "mode": "delta_innovation",
            "use_prev_jitter": True,
        },
    )

    os.makedirs(args.ckpt_out_dir, exist_ok=True)
    for spec_i, spec in enumerate(arm_specs, start=1):
        arm_name = spec["arm"]
        mode = spec["mode"]
        t_arm = time.perf_counter()
        print(f"[CallosumV0] Training Arm {spec_i} ({arm_name}, mode={mode})...", flush=True)

        micro_head, micro_train_info = train_callosum_head(
            mode=mode,
            level_name="micro",
            train_bucket=cache["train"]["micro"],
            whitener=planner.whitener,
            d_z=d_z,
            cond_dim=cond_dim,
            hidden_dim=cond_dim,
            principal_rank=principal_rank,
            num_modes=num_modes,
            num_layers=eff_num_layers,
            steps=int(args.steps),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            device=device,
            seed=int(args.seed) + spec_i * 100,
            use_prev_jitter=bool(spec["use_prev_jitter"]),
            prev_jitter_cos=float(args.prev_jitter_cos),
            prev_jitter_prob=float(args.prev_jitter_prob),
        )
        macro_head, macro_train_info = train_callosum_head(
            mode=mode,
            level_name="macro",
            train_bucket=cache["train"]["macro"],
            whitener=planner.whitener,
            d_z=d_z,
            cond_dim=cond_dim,
            hidden_dim=cond_dim,
            principal_rank=principal_rank,
            num_modes=num_modes,
            num_layers=eff_num_layers,
            steps=int(args.steps),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            device=device,
            seed=int(args.seed) + spec_i * 100 + 50,
            use_prev_jitter=bool(spec["use_prev_jitter"]),
            prev_jitter_cos=float(args.prev_jitter_cos),
            prev_jitter_prob=float(args.prev_jitter_prob),
        )

        micro_ckpt_path = os.path.join(args.ckpt_out_dir, f"{arm_name}_micro.pt")
        macro_ckpt_path = os.path.join(args.ckpt_out_dir, f"{arm_name}_macro.pt")
        micro_head.save_checkpoint(micro_ckpt_path, extra_meta={"arm": arm_name, "level": "micro"})
        macro_head.save_checkpoint(macro_ckpt_path, extra_meta={"arm": arm_name, "level": "macro"})

        arm_micro = evaluate_head_on_val_states(
            head=micro_head,
            val_bucket=cache["val"]["micro"],
            whitener=planner.whitener,
            device=device,
            flow_steps=eff_flow_steps,
            batch_size=int(args.batch_size),
            seed=int(args.seed),
        )
        arm_macro = evaluate_head_on_val_states(
            head=macro_head,
            val_bucket=cache["val"]["macro"],
            whitener=planner.whitener,
            device=device,
            flow_steps=eff_flow_steps,
            batch_size=int(args.batch_size),
            seed=int(args.seed) + 17,
        )
        arm_sc, arm_cl = evaluate_arm_closed_loop(
            planner=planner,
            micro_callosum=micro_head,
            macro_callosum=macro_head,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            val_prompts=val_cl_prompts,
            thresholds=thresholds,
            eval_args=eval_args,
            device=device,
        )

        arm_payload = {
            "arm": arm_name,
            "mode": mode,
            "elapsed_s": float(time.perf_counter() - t_arm),
            "ckpts": {"micro": micro_ckpt_path, "macro": macro_ckpt_path},
            "train_info": {"micro": micro_train_info, "macro": macro_train_info},
            "val_micro": arm_micro,
            "val_macro": arm_macro,
            "val_closed_loop": arm_cl,
            "showcase": arm_sc,
        }
        arms_results.append(arm_payload)
        print(
            f"[Arm{spec_i}:{arm_name}] micro wht={arm_micro['top1_wht_cos']:.3f} "
            f"trap={_fmt_pct(arm_micro['copy_prev_trap'])} pair={arm_micro['pair_cos_mean']:.3f} "
            f"orth={arm_micro['orth_dir_cos_top1']:.3f} ora_acc={_fmt_pct(arm_micro['oracle_acc'])} | "
            f"CL RT={arm_cl['mean_rt_cos']:.3f} CL_Trap={_fmt_pct(arm_cl['copy_prev_trap_cl'])} "
            f"({arm_payload['elapsed_s']:.1f}s)",
            flush=True,
        )

    acceptance_gates = {
        a["arm"]: evaluate_acceptance_gates(arms_results[0], a)
        for a in arms_results[1:]
    }

    report: Dict[str, Any] = {
        "meta": {
            "device": str(device),
            "seed": int(args.seed),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "synthetic_tiny": bool(args.synthetic_tiny),
            "cache_path": cache_path,
            "total_elapsed_s": float(time.perf_counter() - t_total),
            **cache["meta"],
        },
        "arms": arms_results,
        "acceptance_gates": acceptance_gates,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "callosum_v0_report.json")
    md_path = os.path.join(args.out_dir, "callosum_v0_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_callosum_markdown_report(report))
    print(
        f"[CallosumV0 DONE] Wrote {json_path} and {md_path} "
        f"({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_corpus_callosum_v0_probe(args)


if __name__ == "__main__":
    main()
