#!/usr/bin/env python3
"""NAT Iterative Commitment Scaling & Top-3 Phrasing Scaffold Probe (Task #140).

0-CU, inference-only (ZERO training!) local Apple Silicon MPS / CUDA / CPU diagnostic probe
over frozen `P1 v3` + frozen `v6.3 10k` + `#135` Arm 1 (`callosum_full_u_indep4_{micro,macro}.pt`)
+ frozen `#098 / v4.6` Left Brain on **pure Chinese full `1024-D` (`coarse_proj_k=None`,
`disable_pointer=True`)**.

Evaluates 4 controlled inference-only arms on identical `16` held-out Chinese Val prompts
(`lang == "zh"`, `seed=42`) + `3` curated Chinese showcase prompts (`zh_direct_qa`,
`zh_logic_math`, `zh_multihop_entity`):

  - `S0_Baseline_R4_K4`:
      Arm 1 -> `#098`, `num_rounds=4`, `k_simplex_candidates=4`, no scaffold.
  - `S1a_Commit_R8_K16`:
      Arm 1 -> `#098`, `num_rounds=8`, `k_simplex_candidates=16` (P1 RT-reranked), no scaffold.
  - `S1b_Commit_R12_K16`:
      Arm 1 -> `#098`, `num_rounds=12`, `k_simplex_candidates=16` (P1 RT-reranked), no scaffold.
  - `S2_Scaffold_Top3_R4_K4`:
      Arm 1 -> `#098`, `num_rounds=4`, `k_simplex_candidates=4`, WITH top-3 disjoint Train
      phrasing scaffold beats injected non-invasively into `a_ids / a_tokens` while keeping
      Arm 1's continuous predicted `z_chunk_raw` / `z_chunk_wht` 100% untouched.

Strict Engineering & MPS Safety Guardrails:
  - Zero edits to any existing file under `model/`, `training/`, or `experiments/`.
  - All runtime hooks/wrappers (`ScaffoldKnowledgeSelectorWrapper`, `CallosumStepTracker`)
    are non-invasive context managers cleanly restoring planner state in `finally:`.
  - Strict Train/Val disjointness for S2: `59,659` Train micro-beat texts reconstructed 1-to-1
    from `train_recs` (`split_train_val_records(..., n_val_turns=400, seed=42)`) in exact
    `_extract_split_states(..., include_think_micro=True, batch_size=32)` row order and
    mathematically verified (`cos_wht >= 0.995`) against `cache["train"]["micro"]["u_gt"]`.
  - ZERO `.index_copy_`, ZERO `.double()`, ZERO unconditional `non_blocking=True`, ZERO
    coupled `.to(device=..., dtype=...)`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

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
    _fmt_opt_f3,
    _fmt_opt_pct,
    _summarize_dist,
    compute_hubness_metrics,
)
from experiments.phase5_v6_reasoning.callosum_parametric_denoiser_probe import (
    CURATED_ZH_SHOWCASE_PROMPTS,
    ZH_SHOWCASE_TAGS,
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
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    attach_p4_pca_basis_if_present,
    attach_v46_cartridge_if_configured,
)


# ---------------------------------------------------------------------------
# 1. Exact 1-to-1 Train Micro-Beat Text Bank Reconstruction & Alignment Check
# ---------------------------------------------------------------------------


def _decode_tok_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if not token_ids:
        return ""
    ids_l = [int(t) for t in token_ids]
    try:
        return str(tokenizer.decode(ids_l, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(ids_l))


def reconstruct_train_micro_texts(
    train_records: Sequence[Dict[str, Any]],
    tokenizer: Any,
    use_bilingual_chunker: bool,
    max_think_beats: int = 10,
    kb_span_tokens: int = 40,
    max_chunk_tokens: int = 36,
    max_sent_chars: int = 120,
    max_sentences: int = 4,
    max_beats_per_sent: int = 8,
    batch_size: int = 32,
    include_think_micro: bool = True,
) -> Tuple[List[List[int]], List[str]]:
    """Reconstruct exact row-for-row Train micro-beat token IDs & strings matching `_extract_split_states`.

    Mirrors `_extract_split_states(..., include_think_micro=True)` in `corpus_callosum_v0_probe.py`:
      - Chunks `train_records` in identical `batch_size` blocks (default 32 in `#135`);
      - Within each batch, emits valid `<think>` beats (`t_i` outer, ascending batch index inner),
        followed by valid `<answer>` micro-beats (`s` outer, `k` middle, ascending batch index inner).
    """
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    step_bs = max(1, int(batch_size))
    tok_ids_out: List[List[int]] = []
    texts_out: List[str] = []

    for st in range(0, len(train_records), step_bs):
        ed = min(st + step_bs, len(train_records))
        raw_batch = _collate_cot_records_batch(
            recs=train_records[st:ed],
            tokenizer=tokenizer,
            use_bilingual_chunker=bool(use_bilingual_chunker),
            max_think_beats=int(max_think_beats),
            max_sentences=int(max_sentences),
            max_beats_per_sent=int(max_beats_per_sent),
            kb_span_tokens=int(kb_span_tokens),
            max_chunk_tokens=int(max_chunk_tokens),
            max_sent_chars=int(max_sent_chars),
        )

        # 1. Optional <think> micro-beats (exact order: t_i -> ascending batch idx)
        th_ids = raw_batch["think_beat_ids"]
        th_val = raw_batch["think_beat_valid"].bool()
        if bool(include_think_micro) and th_ids.size(1) > 0 and bool(th_val.any()):
            for t_i in range(int(th_ids.size(1))):
                act_t = th_val[:, t_i]
                if not bool(act_t.any()):
                    continue
                idx_t = torch.nonzero(act_t, as_tuple=False).squeeze(-1).tolist()
                for b_i in idx_t:
                    seq = [int(t) for t in th_ids[b_i, t_i].tolist() if int(t) != pad_id]
                    tok_ids_out.append(seq)
                    texts_out.append(_decode_tok_ids(tokenizer, seq))

        # 2. <answer> micro-beats (exact order: s -> k -> ascending batch idx)
        s_val = raw_batch["ans_sent_valid"].bool()
        b_val = raw_batch["ans_beat_valid"].bool() & s_val.unsqueeze(-1)
        ans_beat_ids = raw_batch["ans_beat_ids"]
        ans_beat_tok_mask = raw_batch["ans_beat_tok_mask"].bool()
        s_max = int(ans_beat_ids.size(1))
        m_max = int(ans_beat_ids.size(2))

        for s in range(s_max):
            if not bool(s_val[:, s].any()):
                continue
            for k in range(m_max):
                act_b = b_val[:, s, k]
                if not bool(act_b.any()):
                    continue
                idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1).tolist()
                for b_i in idx_b:
                    row_ids = ans_beat_ids[b_i, s, k]
                    row_m = ans_beat_tok_mask[b_i, s, k]
                    seq = [int(t) for t in row_ids[row_m].tolist() if int(t) != pad_id]
                    tok_ids_out.append(seq)
                    texts_out.append(_decode_tok_ids(tokenizer, seq))

    return tok_ids_out, texts_out


def reconstruct_train_micro_texts_for_planner(
    train_records: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    tokenizer: Any,
    batch_size: int = 32,
    include_think_micro: bool = True,
) -> Tuple[List[List[int]], List[str]]:
    """Invoke `reconstruct_train_micro_texts` with the exact planner chunking hyperparameters."""
    use_bil = bool(planner.use_bilingual_chunker)
    max_chunk_tokens = int(planner.max_en_chunk_tokens) if use_bil else 12
    kb_span_tokens = 40 if use_bil else 28
    max_sent_chars = 120 if use_bil else 88
    max_think_beats = min(10, max(1, int(planner.max_think_beats)))
    return reconstruct_train_micro_texts(
        train_records=train_records,
        tokenizer=tokenizer,
        use_bilingual_chunker=use_bil,
        max_think_beats=max_think_beats,
        kb_span_tokens=kb_span_tokens,
        max_chunk_tokens=max_chunk_tokens,
        max_sent_chars=max_sent_chars,
        max_sentences=4,
        max_beats_per_sent=8,
        batch_size=int(batch_size),
        include_think_micro=bool(include_think_micro),
    )


@torch.no_grad()
def verify_train_micro_bank_alignment(
    train_micro_tok_ids: Sequence[Sequence[int]],
    u_gt_bank: torch.Tensor,
    encoder: Any,
    whitener: Any,
    pad_id: int,
    device: torch.device,
    n_checks: int = 8,
    min_mean_cos: float = 0.995,
    min_single_cos: float = 0.990,
) -> Dict[str, Any]:
    """Verify exact 1-to-1 row alignment between `train_micro_tok_ids` and `u_gt_bank` via frozen P1 v3."""
    n_texts = len(train_micro_tok_ids)
    n_bank = int(u_gt_bank.size(0))
    if n_texts != n_bank:
        raise RuntimeError(
            f"Train micro-beat bank length mismatch: reconstructed {n_texts} rows vs "
            f"{n_bank} rows in u_gt_bank!"
        )
    if n_bank == 0:
        raise RuntimeError("Train micro-beat bank is empty (0 rows).")

    n_eff = min(max(1, int(n_checks)), n_bank)
    if n_eff == 1:
        check_idxs = [0]
    else:
        check_idxs = sorted(
            {
                int(round(float(i) * float(n_bank - 1) / float(n_eff - 1)))
                for i in range(n_eff)
            }
        )

    seqs = [list(train_micro_tok_ids[idx]) for idx in check_idxs]
    max_len = max(max((len(s) for s in seqs), default=1), 1)
    ids_mat, _ = pack_id_sequences(seqs, max_len=max_len, pad_id=int(pad_id))
    z_raw = _encode_flat_ids_zgod(encoder, ids_mat, int(pad_id), device, use_bf16=False)
    u_reenc = F.normalize(
        whitener.whiten_unit(z_raw).detach().cpu().float(), p=2, dim=-1, eps=1e-6
    )

    idx_t = torch.tensor(check_idxs, dtype=torch.long)
    u_ref = F.normalize(
        u_gt_bank.detach().cpu()[idx_t].float(), p=2, dim=-1, eps=1e-6
    )
    cos_vals = (u_reenc * u_ref).sum(dim=-1)
    cos_list = [float(x) for x in cos_vals.tolist()]
    mean_cos = float(cos_vals.mean().item())
    min_cos = float(cos_vals.min().item())

    if mean_cos < float(min_mean_cos) or min_cos < float(min_single_cos):
        raise RuntimeError(
            f"Train micro-beat bank alignment check FAILED! "
            f"mean_cos_wht={mean_cos:.6f} (threshold {min_mean_cos:.4f}), "
            f"min_cos_wht={min_cos:.6f} (threshold {min_single_cos:.4f}), "
            f"indices={check_idxs}, per_index_cos={[round(c, 5) for c in cos_list]}"
        )

    return {
        "n_bank": int(n_bank),
        "n_checked": len(check_idxs),
        "check_indices": check_idxs,
        "per_index_cos": cos_list,
        "mean_cos_wht": mean_cos,
        "min_cos_wht": min_cos,
        "aligned": True,
    }


# ---------------------------------------------------------------------------
# 2. Non-Invasive Callosum Step Tracker & ScaffoldKnowledgeSelectorWrapper
# ---------------------------------------------------------------------------


class CallosumStepTracker(nn.Module):
    """Non-invasive pass-through wrapper tracking the latest `u_pred` and `<think>` vs `<answer>` phase."""

    def __init__(self, base_head: CorpusCallosumReadoutV1) -> None:
        super().__init__()
        self.base_head = base_head
        self.last_is_answer: bool = True
        self.last_u_pred: Optional[torch.Tensor] = None

    def reset_state(self) -> None:
        self.last_is_answer = True
        self.last_u_pred = None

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
            steps=int(steps),
            num_candidates=int(num_candidates),
            deterministic=deterministic,
            generator=generator,
        )
        self.last_is_answer = u_macro is not None
        self.last_u_pred = out["u_pred"].detach()
        return out

    def get_latest_u_pred(self, expected_bsz: int) -> Optional[torch.Tensor]:
        if (
            self.last_u_pred is not None
            and self.last_u_pred.ndim == 2
            and int(self.last_u_pred.size(0)) == int(expected_bsz)
        ):
            return self.last_u_pred
        return None


class ScaffoldKnowledgeSelectorWrapper(nn.Module):
    """Non-invasive wrapper injecting top-K disjoint Train phrasing scaffolds into `a_ids / a_tokens`.

    Preserves 100% of original prompt active tokens first, appends up to `max_scaffold_tokens`
    from the top-K distinct nearest Train micro-beats (queried in FP32 `Principal-128` cosine),
    and re-encodes combined `a_ids` with frozen `encoder.encode_tokens` while leaving continuous
    Arm 1 `z_chunk_raw` / `z_chunk_wht` completely untouched.
    """

    def __init__(
        self,
        orig_selector: nn.Module,
        bank: ManifoldSnapBank,
        train_micro_tok_ids: Sequence[Sequence[int]],
        train_micro_texts: Sequence[str],
        encoder: Any,
        tokenizer: Any,
        top_k: int = 3,
        max_scaffold_tokens: int = 48,
        chunk_size: int = 16384,
        query_override_fn: Optional[Callable[[int], Optional[torch.Tensor]]] = None,
        is_answer_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__()
        if len(train_micro_tok_ids) != bank.n_bank or len(train_micro_texts) != bank.n_bank:
            raise ValueError(
                f"Scaffold bank length mismatch: bank={bank.n_bank}, "
                f"tok_ids={len(train_micro_tok_ids)}, texts={len(train_micro_texts)}"
            )
        self.orig_selector = orig_selector
        self.bank = bank
        self.train_micro_tok_ids = train_micro_tok_ids
        self.train_micro_texts = train_micro_texts
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.top_k = max(1, int(top_k))
        self.max_scaffold_tokens = max(0, int(max_scaffold_tokens))
        self.chunk_size = max(256, int(chunk_size))
        self.query_override_fn = query_override_fn
        self.is_answer_fn = is_answer_fn

        self._telemetry: List[Dict[str, Any]] = []
        self._answer_telemetry: List[Dict[str, Any]] = []

    def reset_telemetry(self) -> None:
        self._telemetry.clear()
        self._answer_telemetry.clear()

    def pop_telemetry(self) -> List[Dict[str, Any]]:
        out = list(self._telemetry)
        self._telemetry.clear()
        return out

    def pop_answer_telemetry(self) -> List[Dict[str, Any]]:
        out = list(self._answer_telemetry)
        self._answer_telemetry.clear()
        return out

    def score_spans(
        self,
        z_macro_wht: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        pool: FrozenKnowledgePool,
    ) -> Dict[str, torch.Tensor]:
        return self.orig_selector.score_spans(z_macro_wht, z_chunk_wht, pool)

    @torch.no_grad()
    def retrieve_top_k_scaffolds(
        self,
        z_query: torch.Tensor,
    ) -> Tuple[List[List[List[int]]], List[List[str]], List[List[float]], List[List[int]]]:
        """Chunked FP32 Principal-128 cosine top-K retrieval with string deduplication (MPS-safe)."""
        if z_query.ndim != 2 or int(z_query.size(-1)) != self.bank.d_z:
            raise ValueError(
                f"Expected z_query shape (B, {self.bank.d_z}), got {tuple(z_query.shape)}"
            )
        bsz = int(z_query.size(0))
        bank_dev = self.bank.device
        u_q = F.normalize(
            z_query.detach().float().to(device=bank_dev), p=2, dim=-1, eps=1e-6
        )
        q_128 = F.normalize(
            torch.matmul(u_q, self.bank.principal_basis), p=2, dim=-1, eps=1e-6
        )

        pool_k = min(self.bank.n_bank, max(self.top_k * 6, 24))
        best_vals: Optional[torch.Tensor] = None
        best_idx: Optional[torch.Tensor] = None

        for st in range(0, self.bank.n_bank, self.chunk_size):
            ed = min(st + self.chunk_size, self.bank.n_bank)
            sim_c = torch.matmul(q_128, self.bank.q_bank_128[st:ed].T)
            ck = min(pool_k, ed - st)
            vals_c, loc_idx_c = torch.topk(sim_c, k=ck, dim=-1)
            idx_c = loc_idx_c + int(st)
            if best_vals is None or best_idx is None:
                best_vals = vals_c
                best_idx = idx_c
            else:
                cat_v = torch.cat([best_vals, vals_c], dim=-1)
                cat_i = torch.cat([best_idx, idx_c], dim=-1)
                mk = min(pool_k, int(cat_v.size(-1)))
                top_v, top_pos = torch.topk(cat_v, k=mk, dim=-1)
                best_vals = top_v
                best_idx = cat_i.gather(1, top_pos)

        assert best_vals is not None and best_idx is not None
        vals_cpu = best_vals.detach().cpu().tolist()
        idx_cpu = best_idx.detach().cpu().tolist()

        tok_seqs_all: List[List[List[int]]] = []
        texts_all: List[List[str]] = []
        cos_all: List[List[float]] = []
        bank_ids_all: List[List[int]] = []

        for b in range(bsz):
            seen_norm: set[str] = set()
            b_toks: List[List[int]] = []
            b_txts: List[str] = []
            b_cos: List[float] = []
            b_ids: List[int] = []
            for cand_idx, cand_cos in zip(idx_cpu[b], vals_cpu[b]):
                c_i = int(cand_idx)
                txt = str(self.train_micro_texts[c_i])
                norm_txt = txt.strip()
                seq = list(self.train_micro_tok_ids[c_i])
                if not norm_txt or not seq:
                    continue
                if norm_txt in seen_norm:
                    continue
                seen_norm.add(norm_txt)
                b_toks.append([int(t) for t in seq])
                b_txts.append(txt)
                b_cos.append(float(cand_cos))
                b_ids.append(c_i)
                if len(b_txts) >= self.top_k:
                    break
            tok_seqs_all.append(b_toks)
            texts_all.append(b_txts)
            cos_all.append(b_cos)
            bank_ids_all.append(b_ids)

        return tok_seqs_all, texts_all, cos_all, bank_ids_all

    @torch.no_grad()
    def augment_active_pack(
        self,
        a_tokens: torch.Tensor,
        a_ids: torch.Tensor,
        a_mask: torch.Tensor,
        sel_info: Dict[str, Any],
        z_query: torch.Tensor,
        max_active_len: int = 192,
        pad_token_id: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Append top-K Train scaffold tokens after prompt active tokens & re-encode `a_tokens`."""
        device = a_ids.device
        bsz = int(a_ids.size(0))
        d_model = int(a_tokens.size(-1))
        max_act = max(1, int(max_active_len))
        pad_id = int(pad_token_id)

        q_eff = z_query
        if self.query_override_fn is not None:
            q_ov = self.query_override_fn(bsz)
            if q_ov is not None and tuple(q_ov.shape) == tuple(z_query.shape):
                q_eff = q_ov

        ret_tok_seqs, ret_texts, ret_cos128, ret_bank_ids = self.retrieve_top_k_scaffolds(q_eff)

        a_ids_cpu = a_ids.detach().cpu().long()
        a_mask_cpu = a_mask.detach().cpu()
        a_mask_b = a_mask_cpu.bool() if a_mask_cpu.dtype == torch.bool else (a_mask_cpu > 0.5)

        comb_rows: List[List[int]] = []
        prompt_lens: List[int] = []
        scaffold_lens: List[int] = []

        for b in range(bsz):
            p_raw = a_ids_cpu[b][a_mask_b[b]].tolist()
            p_toks = [int(t) for t in p_raw if int(t) != pad_id][:max_act]
            p_len = len(p_toks)
            prompt_lens.append(p_len)

            sc_budget = min(self.max_scaffold_tokens, max(0, max_act - p_len))
            sc_toks: List[int] = []
            for s_seq in ret_tok_seqs[b]:
                if len(sc_toks) >= sc_budget:
                    break
                rem = sc_budget - len(sc_toks)
                sc_toks.extend([int(t) for t in s_seq if int(t) != pad_id][:rem])
            scaffold_lens.append(len(sc_toks))
            comb_rows.append(p_toks + sc_toks)

        comb_lens = [len(r) for r in comb_rows]
        eff_len = max(max(comb_lens, default=0), 1)

        comb_ids_cpu = torch.full((bsz, eff_len), pad_id, dtype=torch.long)
        comb_mask_cpu = torch.zeros((bsz, eff_len), dtype=torch.bool)
        for b, row in enumerate(comb_rows):
            if row:
                comb_ids_cpu[b, : len(row)] = torch.tensor(row, dtype=torch.long)
                comb_mask_cpu[b, : len(row)] = True

        combined_ids = comb_ids_cpu.to(device=device)
        combined_mask = comb_mask_cpu.to(device=device)

        if bool(combined_mask.any()):
            safe_mask = combined_mask.clone()
            empty_rows = ~combined_mask.any(dim=1)
            if bool(empty_rows.any()):
                safe_mask[empty_rows, 0] = True
            combined_tokens = self.encoder.encode_tokens(
                combined_ids, attention_mask=safe_mask.float()
            ).float()
            combined_tokens = combined_tokens * combined_mask.unsqueeze(-1).float()
        else:
            combined_tokens = torch.zeros((bsz, eff_len, d_model), device=device, dtype=torch.float32)

        is_ans = True if self.is_answer_fn is None else bool(self.is_answer_fn())
        rec = {
            "retrieved_texts": ret_texts,
            "retrieved_cos128": ret_cos128,
            "retrieved_bank_ids": ret_bank_ids,
            "prompt_token_lens": prompt_lens,
            "scaffold_token_lens": scaffold_lens,
            "total_active_lens": comb_lens,
            "is_answer": is_ans,
        }
        self._telemetry.append(rec)
        if is_ans:
            self._answer_telemetry.append(rec)

        sel_info_out = dict(sel_info)
        sel_info_out["active_token_lens"] = comb_lens
        sel_info_out["scaffold_texts"] = ret_texts
        sel_info_out["scaffold_cos128"] = ret_cos128
        sel_info_out["scaffold_token_lens"] = scaffold_lens
        return combined_tokens, combined_ids, combined_mask, sel_info_out

    @torch.no_grad()
    def select_and_pack(
        self,
        z_macro_sel_eff: torch.Tensor,
        z_chunk_sel_eff: torch.Tensor,
        frozen_pool: FrozenKnowledgePool,
        max_active_len: int = 192,
        top_m_spans: int = 6,
        min_span_prob: float = 0.04,
        pad_token_id: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        a_tokens, a_ids, a_mask, sel_info = self.orig_selector.select_and_pack(
            z_macro_sel_eff,
            z_chunk_sel_eff,
            frozen_pool,
            max_active_len=max_active_len,
            top_m_spans=top_m_spans,
            min_span_prob=min_span_prob,
            pad_token_id=pad_token_id,
        )
        return self.augment_active_pack(
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            sel_info=sel_info,
            z_query=z_chunk_sel_eff,
            max_active_len=max_active_len,
            pad_token_id=pad_token_id,
        )


@contextmanager
def attach_scaffold_selector_ctx(
    planner: Any,
    bank: ManifoldSnapBank,
    train_micro_tok_ids: Sequence[Sequence[int]],
    train_micro_texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    top_k: int = 3,
    max_scaffold_tokens: int = 48,
    chunk_size: int = 16384,
    query_override_fn: Optional[Callable[[int], Optional[torch.Tensor]]] = None,
    is_answer_fn: Optional[Callable[[], bool]] = None,
) -> Iterator[ScaffoldKnowledgeSelectorWrapper]:
    """Non-invasively attach `ScaffoldKnowledgeSelectorWrapper` to `planner` with strict `finally:` restore.

    Intercepts BOTH `planner.knowledge_selector.select_and_pack(...)` AND
    `planner._select_and_pack_with_pointer(...)` (active on `v6.3 10k` `gated_deltanet_ptrgen`
    even when `disable_pointer=True` zeroes `ptr_pi`) without modifying any model file.
    """
    orig_selector = planner.knowledge_selector
    had_ptr_override = "_select_and_pack_with_pointer" in planner.__dict__
    orig_ptr_override = planner.__dict__.get("_select_and_pack_with_pointer")
    orig_ptr_bound = getattr(planner, "_select_and_pack_with_pointer", None)

    wrapper = ScaffoldKnowledgeSelectorWrapper(
        orig_selector=orig_selector,
        bank=bank,
        train_micro_tok_ids=train_micro_tok_ids,
        train_micro_texts=train_micro_texts,
        encoder=encoder,
        tokenizer=tokenizer,
        top_k=top_k,
        max_scaffold_tokens=max_scaffold_tokens,
        chunk_size=chunk_size,
        query_override_fn=query_override_fn,
        is_answer_fn=is_answer_fn,
    )

    try:
        planner.knowledge_selector = wrapper
        if orig_ptr_bound is not None:
            def _wrapped_select_and_pack_with_pointer(
                z_macro_sel_eff: torch.Tensor,
                z_chunk_sel_eff: torch.Tensor,
                frozen_pool: FrozenKnowledgePool,
                ptr_u_copy: torch.Tensor,
                ptr_pi: torch.Tensor,
                max_active_len: int = 192,
                pad_token_id: int = 256,
                narrow_top_m: int = 2,
                fallback_top_m: int = 6,
                fallback_min_prob: float = 0.02,
                min_floor_spans: Optional[int] = None,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
                a_tokens, a_ids, a_mask, sel_info = orig_ptr_bound(
                    z_macro_sel_eff=z_macro_sel_eff,
                    z_chunk_sel_eff=z_chunk_sel_eff,
                    frozen_pool=frozen_pool,
                    ptr_u_copy=ptr_u_copy,
                    ptr_pi=ptr_pi,
                    max_active_len=max_active_len,
                    pad_token_id=pad_token_id,
                    narrow_top_m=narrow_top_m,
                    fallback_top_m=fallback_top_m,
                    fallback_min_prob=fallback_min_prob,
                    min_floor_spans=min_floor_spans,
                )
                return wrapper.augment_active_pack(
                    a_tokens=a_tokens,
                    a_ids=a_ids,
                    a_mask=a_mask,
                    sel_info=sel_info,
                    z_query=z_chunk_sel_eff,
                    max_active_len=max_active_len,
                    pad_token_id=pad_token_id,
                )

            planner._select_and_pack_with_pointer = _wrapped_select_and_pack_with_pointer
        yield wrapper
    finally:
        planner.knowledge_selector = orig_selector
        if had_ptr_override:
            planner._select_and_pack_with_pointer = orig_ptr_override
        elif "_select_and_pack_with_pointer" in planner.__dict__:
            del planner.__dict__["_select_and_pack_with_pointer"]


# ---------------------------------------------------------------------------
# 3. Exact Verbatim Copy & Edit-vs-Copy Metrics
# ---------------------------------------------------------------------------


def _lcs_length(a: str, b: str) -> int:
    """Exact Longest Common Subsequence length between strings `a` and `b` in O(min(|a|, |b|)) memory."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        short_s, long_s = a, b
    else:
        short_s, long_s = b, a
    m = len(short_s)
    prev = [0] * (m + 1)
    for ch_l in long_s:
        curr = [0] * (m + 1)
        for j, ch_s in enumerate(short_s):
            if ch_l == ch_s:
                curr[j + 1] = prev[j] + 1
            else:
                v1 = prev[j + 1]
                v2 = curr[j]
                curr[j + 1] = v1 if v1 >= v2 else v2
        prev = curr
    return prev[m]


def _char_jaccard(a: str, b: str) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb)) / float(len(sa | sb))


def compute_beat_scaffold_metrics(
    gen_beat: str,
    scaffolds: Sequence[str],
    high_overlap_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Compare one decoded beat against the top-K retrieved scaffold strings fed to `#098`."""
    g = str(gen_beat or "").strip()
    sc_clean = [str(s or "").strip() for s in scaffolds if str(s or "").strip()]
    if not g or not sc_clean:
        return {
            "exact_copy": False,
            "high_overlap_copy": False,
            "lcs_ratio_max": 0.0,
            "char_jaccard_max": 0.0,
            "scaffold_token_reuse_rate": 0.0,
        }

    exact_copy = g in set(sc_clean)
    lcs_ratios = [
        float(_lcs_length(g, s)) / float(max(len(g), len(s), 1)) for s in sc_clean
    ]
    lcs_max = float(max(lcs_ratios))
    jac_max = float(max(_char_jaccard(g, s) for s in sc_clean))
    high_ov = bool(lcs_max >= float(high_overlap_threshold))

    sc_chars = set("".join(sc_clean))
    reuse = float(sum(1 for ch in g if ch in sc_chars)) / float(max(len(g), 1))
    return {
        "exact_copy": bool(exact_copy),
        "high_overlap_copy": bool(high_ov),
        "lcs_ratio_max": lcs_max,
        "char_jaccard_max": jac_max,
        "scaffold_token_reuse_rate": reuse,
    }


def compute_scaffold_copy_metrics(
    beat_scaffold_pairs: Sequence[Tuple[str, Sequence[str]]],
    high_overlap_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Aggregate exact-copy, LCS high-overlap (`>= 0.80`), Jaccard, and char reuse across beats."""
    if not beat_scaffold_pairs:
        return {
            "n_beats": 0,
            "scaffold_exact_copy_rate": 0.0,
            "scaffold_high_overlap_rate": 0.0,
            "mean_lcs_ratio_max": 0.0,
            "mean_char_jaccard_max": 0.0,
            "scaffold_token_reuse_rate": 0.0,
        }

    exact_flags: List[float] = []
    high_ov_flags: List[float] = []
    lcs_vals: List[float] = []
    jac_vals: List[float] = []
    reuse_vals: List[float] = []

    for gen_b, sc_list in beat_scaffold_pairs:
        m = compute_beat_scaffold_metrics(
            gen_beat=gen_b,
            scaffolds=sc_list,
            high_overlap_threshold=high_overlap_threshold,
        )
        exact_flags.append(1.0 if m["exact_copy"] else 0.0)
        high_ov_flags.append(1.0 if m["high_overlap_copy"] else 0.0)
        lcs_vals.append(float(m["lcs_ratio_max"]))
        jac_vals.append(float(m["char_jaccard_max"]))
        reuse_vals.append(float(m["scaffold_token_reuse_rate"]))

    return {
        "n_beats": len(beat_scaffold_pairs),
        "scaffold_exact_copy_rate": _safe_mean(exact_flags),
        "scaffold_high_overlap_rate": _safe_mean(high_ov_flags),
        "mean_lcs_ratio_max": _safe_mean(lcs_vals),
        "mean_char_jaccard_max": _safe_mean(jac_vals),
        "scaffold_token_reuse_rate": _safe_mean(reuse_vals),
    }


@torch.no_grad()
def audit_spoken_rt_against_train_bank(
    spoken_u_rt_list: Sequence[torch.Tensor],
    train_bank: ManifoldSnapBank,
    chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Audit re-encoded P1 `u_rt` of spoken `<answer>` beats against the disjoint Train bank (`full_1024`)."""
    flat_u: List[torch.Tensor] = []
    for u in spoken_u_rt_list:
        if isinstance(u, torch.Tensor) and u.numel() > 0:
            flat_u.append(u.detach().cpu().float().reshape(-1, train_bank.d_z))
    if not flat_u:
        return {
            "n_spoken_beats_audited": 0,
            "train_bank_vcr": 0.0,
            "spoken_nn_cos_1024_mean": 0.0,
            "spoken_nn_cos_1024_p50": 0.0,
            "spoken_nn_cos_1024_p90": 0.0,
            "spoken_unique_nearest_ratio": 0.0,
            "spoken_top10_hub_share": 0.0,
        }

    u_all = F.normalize(torch.cat(flat_u, dim=0), p=2, dim=-1, eps=1e-6)
    res = train_bank.query_1nn(
        u_all.to(device=train_bank.device),
        space="full_1024",
        chunk_size=int(chunk_size),
    )
    nn_cos = res["nn_cos_1024"].detach().cpu().float()
    nn_idx = res["nn_idx"].detach().cpu().long()
    dist = _summarize_dist(nn_cos)
    hub = compute_hubness_metrics(nn_idx)
    vcr = float((nn_cos > 0.98).float().mean().item())
    return {
        "n_spoken_beats_audited": int(u_all.size(0)),
        "train_bank_vcr": vcr,
        "spoken_nn_cos_1024_mean": float(dist["mean"]),
        "spoken_nn_cos_1024_p50": float(dist["p50"]),
        "spoken_nn_cos_1024_p90": float(dist["p90"]),
        "spoken_unique_nearest_ratio": float(hub["unique_ratio"]),
        "spoken_top10_hub_share": float(hub["top10_hub_share"]),
    }


# ---------------------------------------------------------------------------
# 4. Controlled Pure-Chinese Closed-Loop Evaluator (Arms S0, S1a, S1b, S2)
# ---------------------------------------------------------------------------


def _collect_beat_scaffold_pairs(
    beat_traces: Sequence[Dict[str, Any]],
    answer_telemetry: Sequence[Dict[str, Any]],
    prompt_indices_to_sample: Sequence[int],
    prompt_labels: Sequence[str],
    prompt_texts: Sequence[str],
) -> Tuple[List[Tuple[str, List[str]]], List[Dict[str, Any]]]:
    """Align active `<answer>` beats from `beat_traces` 1-to-1 with `answer_telemetry`."""
    pairs: List[Tuple[str, List[str]]] = []
    sample_set = set(int(i) for i in prompt_indices_to_sample)
    per_prompt_beats: Dict[int, List[Dict[str, Any]]] = {int(i): [] for i in prompt_indices_to_sample}

    n_steps = min(len(beat_traces), len(answer_telemetry))
    for step_i in range(n_steps):
        tr = beat_traces[step_i]
        tel = answer_telemetry[step_i]
        act_mask = tr["active_mask"]
        texts_step = tr["texts"]
        ret_texts = tel["retrieved_texts"]
        ret_cos = tel["retrieved_cos128"]
        bsz_step = min(len(texts_step), len(ret_texts))
        for b_i in range(bsz_step):
            if not bool(act_mask[b_i].item()):
                continue
            gen_b = str(texts_step[b_i])
            sc_b = list(ret_texts[b_i])
            cos_b = list(ret_cos[b_i])
            pairs.append((gen_b, sc_b))
            if b_i in sample_set:
                bm = compute_beat_scaffold_metrics(gen_b, sc_b)
                per_prompt_beats[b_i].append(
                    {
                        "beat_num": len(per_prompt_beats[b_i]) + 1,
                        "gen_beat": gen_b,
                        "scaffolds": sc_b,
                        "cos128": cos_b,
                        "lcs_ratio_max": float(bm["lcs_ratio_max"]),
                        "exact_copy": bool(bm["exact_copy"]),
                        "high_overlap_copy": bool(bm["high_overlap_copy"]),
                        "scaffold_token_reuse_rate": float(bm["scaffold_token_reuse_rate"]),
                    }
                )

    samples_out: List[Dict[str, Any]] = []
    for p_i in prompt_indices_to_sample:
        idx_i = int(p_i)
        samples_out.append(
            {
                "label": str(prompt_labels[idx_i]),
                "prompt": str(prompt_texts[idx_i]),
                "beats": per_prompt_beats.get(idx_i, []),
            }
        )
    return pairs, samples_out


@torch.no_grad()
def evaluate_arm_zh_closed_loop(
    arm_name: str,
    num_rounds: int,
    k_simplex_candidates: int,
    use_scaffold: bool,
    planner: Phase5V6ReasoningPlanner,
    arm1_micro: CorpusCallosumReadoutV1,
    arm1_macro: CorpusCallosumReadoutV1,
    micro_train_bank: ManifoldSnapBank,
    train_micro_tok_ids: Sequence[Sequence[int]],
    train_micro_texts: Sequence[str],
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_zh_prompts: Sequence[Dict[str, str]],
    thresholds: Dict[str, float],
    eval_args: argparse.Namespace,
    device: torch.device,
    top_k_scaffold: int = 3,
    max_scaffold_tokens: int = 48,
    chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Run one inference-only arm (`coarse_proj_k=None`, `disable_pointer=True`) on ZH Showcase + ZH Val."""
    t0 = time.perf_counter()
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = int(getattr(eval_args, "flow_steps", 8))

    mic_tracker = CallosumStepTracker(arm1_micro)

    showcase_rows: List[Dict[str, Any]] = []
    sc_spoken_u_rt: List[torch.Tensor] = []
    sc_scaffold_pairs: List[Tuple[str, List[str]]] = []
    sc_scaffold_samples: List[Dict[str, Any]] = []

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
    val_scaffold_pairs: List[Tuple[str, List[str]]] = []
    val_scaffold_samples: List[Dict[str, Any]] = []
    utf8_ok = 0

    @contextmanager
    def _maybe_scaffold_ctx() -> Iterator[Optional[ScaffoldKnowledgeSelectorWrapper]]:
        if use_scaffold:
            with attach_scaffold_selector_ctx(
                planner=planner,
                bank=micro_train_bank,
                train_micro_tok_ids=train_micro_tok_ids,
                train_micro_texts=train_micro_texts,
                encoder=encoder,
                tokenizer=tokenizer,
                top_k=int(top_k_scaffold),
                max_scaffold_tokens=int(max_scaffold_tokens),
                chunk_size=int(chunk_size),
                query_override_fn=mic_tracker.get_latest_u_pred,
                is_answer_fn=lambda: bool(mic_tracker.last_is_answer),
            ) as sc_wrap:
                yield sc_wrap
        else:
            yield None

    with attach_callosum_to_planner_ctx(
        planner,
        micro_callosum=mic_tracker,
        macro_callosum=arm1_macro,
        disable_pointer=True,
    ), _maybe_scaffold_ctx() as sc_wrapper:
        # 1. Pure Chinese Curated Showcase (3 prompts)
        mic_tracker.reset_state()
        if sc_wrapper is not None:
            sc_wrapper.reset_telemetry()

        sc_prompts = [item["prompt"] for item in CURATED_ZH_SHOWCASE_PROMPTS]
        sc_tags = [str(item["tag"]) for item in CURATED_ZH_SHOWCASE_PROMPTS]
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

        if sc_wrapper is not None:
            sc_ans_tel = sc_wrapper.pop_answer_telemetry()
            sc_wrapper.reset_telemetry()
            sc_pairs_b, sc_samps_b = _collect_beat_scaffold_pairs(
                beat_traces=sc_roll["beat_traces"],
                answer_telemetry=sc_ans_tel,
                prompt_indices_to_sample=list(range(len(sc_prompts))),
                prompt_labels=sc_tags,
                prompt_texts=sc_prompts,
            )
            sc_scaffold_pairs.extend(sc_pairs_b)
            sc_scaffold_samples.extend(sc_samps_b)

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
            mic_tracker.reset_state()
            if sc_wrapper is not None:
                sc_wrapper.reset_telemetry()

            batch_prompts = prompt_strs[st:ed]
            roll = planner.rollout_reasoning_closed_loop(
                prompt_texts=batch_prompts,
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

            if sc_wrapper is not None:
                val_ans_tel = sc_wrapper.pop_answer_telemetry()
                sc_wrapper.reset_telemetry()
                loc_sample_idxs = [
                    b_loc for b_loc in range(ed - st) if (st + b_loc) < 4
                ]
                loc_labels = [f"zh_val_{st + b_loc}" for b_loc in range(ed - st)]
                v_pairs_b, v_samps_b = _collect_beat_scaffold_pairs(
                    beat_traces=traces,
                    answer_telemetry=val_ans_tel,
                    prompt_indices_to_sample=loc_sample_idxs,
                    prompt_labels=loc_labels,
                    prompt_texts=batch_prompts,
                )
                val_scaffold_pairs.extend(v_pairs_b)
                val_scaffold_samples.extend(v_samps_b)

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

        if sc_wrapper is not None:
            sc_wrapper.reset_telemetry()
        mic_tracker.reset_state()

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
    val_bank_audit = audit_spoken_rt_against_train_bank(
        val_spoken_u_rt, micro_train_bank, chunk_size=int(chunk_size)
    )
    sc_bank_audit = audit_spoken_rt_against_train_bank(
        sc_spoken_u_rt, micro_train_bank, chunk_size=int(chunk_size)
    )

    val_scaffold_metrics = (
        compute_scaffold_copy_metrics(val_scaffold_pairs) if use_scaffold else None
    )
    sc_scaffold_metrics = (
        compute_scaffold_copy_metrics(sc_scaffold_pairs) if use_scaffold else None
    )

    sc_nat_texts = [r["answer_text"] for r in showcase_rows]
    sc_ent = compute_context_entity_recall(sc_nat_texts, sc_refs, sc_prompts)
    sc_metrics: Dict[str, Any] = {
        "n_prompts": len(showcase_rows),
        "mean_rt_cos": _safe_mean([float(r["mean_rt_cos"]) for r in showcase_rows]),
        "entity_recall": float(sc_ent["entity_recall"]),
        "non_stutter": _safe_mean([float(r["non_stutter"]) for r in showcase_rows]),
        "utf8_valid_rate": _safe_mean([1.0 if bool(r["utf8_valid"]) else 0.0 for r in showcase_rows]),
        "distinct_bigram_ratio": _safe_mean(
            [float(r["distinct_bigram_ratio"]) for r in showcase_rows]
        ),
        "scaffold_copy_metrics": sc_scaffold_metrics,
        **sc_bank_audit,
    }

    elapsed_s = float(time.perf_counter() - t0)
    cl_metrics: Dict[str, Any] = {
        "n_prompts": int(n_p),
        "lang_split": "pure_zh",
        "coarse_proj_k": None,
        "num_rounds": int(num_rounds),
        "k_simplex_candidates": int(k_simplex_candidates),
        "use_scaffold": bool(use_scaffold),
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
        "scaffold_copy_metrics": val_scaffold_metrics,
        **val_bank_audit,
    }

    sc_log = ""
    if val_scaffold_metrics is not None:
        sc_log = (
            f" ScExact={_fmt_pct(val_scaffold_metrics['scaffold_exact_copy_rate'])}"
            f" ScHighOv={_fmt_pct(val_scaffold_metrics['scaffold_high_overlap_rate'])}"
            f" ScReuse={_fmt_pct(val_scaffold_metrics['scaffold_token_reuse_rate'])}"
        )
    print(
        f"[NAT140:{arm_name}] R={num_rounds} K={k_simplex_candidates} "
        f"ValRT={cl_metrics['mean_rt_cos']:.3f} ScRT={sc_metrics['mean_rt_cos']:.3f} "
        f"SemR@1={_fmt_pct(cl_metrics['val_closed_loop_sem_r1'])} "
        f"EntRec={_fmt_pct(cl_metrics['entity_recall'])} "
        f"NonStut={_fmt_pct(cl_metrics['non_stutter'])} "
        f"TrainVCR={_fmt_pct(cl_metrics['train_bank_vcr'])}{sc_log} ({elapsed_s:.1f}s)",
        flush=True,
    )

    return {
        "arm": arm_name,
        "num_rounds": int(num_rounds),
        "k_simplex_candidates": int(k_simplex_candidates),
        "use_scaffold": bool(use_scaffold),
        "elapsed_s": elapsed_s,
        "val_zh_closed_loop": cl_metrics,
        "zh_showcase_metrics": sc_metrics,
        "zh_showcase": showcase_rows,
        "zh_val_samples": val_samples,
        "scaffold_showcase_samples": sc_scaffold_samples if use_scaffold else None,
        "scaffold_val_samples": val_scaffold_samples if use_scaffold else None,
    }


# ---------------------------------------------------------------------------
# 5. Decision Gates & Markdown Report Formatter
# ---------------------------------------------------------------------------


def evaluate_commitment_scaffold_gates(
    s0_arm: Dict[str, Any],
    candidate_arms: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate `Gate_Fluency`, `Gate_NonCopy`, and overall `Gate_Lift_For_Colab141` outcome."""
    s0_rt = float(s0_arm["val_zh_closed_loop"]["mean_rt_cos"])
    per_arm: Dict[str, Any] = {}
    full_pass_arms: List[str] = []
    lift_pass_arms: List[str] = []

    for cand in candidate_arms:
        a_name = str(cand["arm"])
        cl = cand["val_zh_closed_loop"]
        zh_rt = float(cl["mean_rt_cos"])
        rt_lift = zh_rt - s0_rt
        non_stut = float(cl["non_stutter"])
        utf8 = float(cl["utf8_valid_rate"])

        gate_fluency = bool(
            (zh_rt >= 0.860)
            and (zh_rt >= s0_rt + 0.050)
            and (non_stut >= 0.95)
            and (abs(utf8 - 1.0) < 1e-6)
        )

        train_vcr = float(cl["train_bank_vcr"])
        sc_m = cl.get("scaffold_copy_metrics")
        if isinstance(sc_m, dict):
            sc_high_ov: Optional[float] = float(sc_m["scaffold_high_overlap_rate"])
            sc_exact: Optional[float] = float(sc_m["scaffold_exact_copy_rate"])
            gate_non_copy = bool((train_vcr < 0.30) and (sc_high_ov < 0.30))
        else:
            sc_high_ov = None
            sc_exact = None
            gate_non_copy = bool(train_vcr < 0.30)

        substantial_lift = bool(
            (rt_lift >= 0.050)
            and (non_stut >= 0.95)
            and (abs(utf8 - 1.0) < 1e-6)
            and gate_non_copy
        )
        full_pass = bool(gate_fluency and gate_non_copy)

        if full_pass:
            full_pass_arms.append(a_name)
        if substantial_lift:
            lift_pass_arms.append(a_name)

        per_arm[a_name] = {
            "arm": a_name,
            "gate_fluency": {
                "pass": gate_fluency,
                "zh_val_cl_rt": zh_rt,
                "s0_zh_val_cl_rt": s0_rt,
                "rt_lift_vs_s0": rt_lift,
                "non_stutter": non_stut,
                "utf8_valid_rate": utf8,
                "criterion": "ZH_Val_CL_RT >= 0.860 AND >= S0 + 0.050 AND NonStut >= 0.95 AND UTF8 == 1.0",
            },
            "gate_non_copy": {
                "pass": gate_non_copy,
                "train_bank_vcr": train_vcr,
                "scaffold_high_overlap_rate": sc_high_ov,
                "scaffold_exact_copy_rate": sc_exact,
                "criterion": "TrainBank_VCR < 0.30 AND (for S2) Scaffold_HighOverlap_Rate < 0.30",
            },
            "substantial_lift_pass": substantial_lift,
            "full_pass": full_pass,
        }

    if full_pass_arms or lift_pass_arms:
        decision = "GO_COLAB_141"
        winning_arms = full_pass_arms if full_pass_arms else lift_pass_arms
        rationale = (
            f"Full Fluency + NonCopy gate passed by {full_pass_arms}."
            if full_pass_arms
            else f"Substantial lift (>= +0.050 RT with <30% copy & clean Chinese) achieved by {lift_pass_arms}."
        )
    else:
        decision = "STOP_NAT_LIMIT_ASK_USER_FOR_AR_DECISION"
        winning_arms = []
        rationale = (
            "Neither iterative NAT commitment scaling (S1a/S1b) nor top-3 Train phrasing scaffold (S2) "
            "achieved >= +0.050 RT lift with <30% copy and clean Chinese fluency."
        )

    return {
        "decision": decision,
        "winning_arms": winning_arms,
        "rationale": rationale,
        "per_arm": per_arm,
    }


def format_nat_commitment_scaffold_markdown_report(report: Dict[str, Any]) -> str:
    """Format full `#140` NAT Commitment & Phrasing Scaffold Probe report into Markdown."""
    meta = report.get("meta", {})
    align = report.get("train_bank_alignment", {})
    arms = report.get("arms", [])
    gates = report.get("gates", {})
    ref136 = report.get("ref_136")

    lines: List[str] = [
        "# NAT Iterative Commitment Scaling & Top-3 Phrasing Scaffold Probe (#140)",
        "",
        f"- **Device**: `{meta.get('device', 'unknown')}` | **Seed**: `{meta.get('seed', 42)}` | "
        f"**Training**: **`ZERO` (100% Inference-Only Probe)** | "
        f"**Elapsed**: `{float(meta.get('total_elapsed_s', 0.0)):.1f}s`",
        f"- **Evaluation Split**: Pure Chinese Full `1024-D` (`coarse_proj_k=None`, `disable_pointer=True`, "
        f"`{meta.get('n_zh_val_cl_prompts', 0)}` Held-Out ZH Val + `{meta.get('n_zh_showcase_prompts', 3)}` ZH Showcase)",
        f"- **Disjoint Train Phrasing Bank Alignment**: `n_bank={align.get('n_bank', 0)}` | "
        f"checked=`{align.get('n_checked', 0)}` | "
        f"`mean_cos_wht={_fmt_f3(float(align.get('mean_cos_wht', 0.0)))}` | "
        f"`min_cos_wht={_fmt_f3(float(align.get('min_cos_wht', 0.0)))}` | "
        f"**Aligned=`{bool(align.get('aligned', False))}`**",
        "",
        "## 0. Explicit Go / No-Go Decision Gate Scorecard",
        "",
        f"- **`Gate_Lift_For_Colab141` Outcome**: **`{gates.get('decision', 'UNKNOWN')}`**",
        f"- **Rationale**: {gates.get('rationale', '')}",
        "",
        "| Arm | `Gate_Fluency` | `ZH Val CL RT (Lift vs S0)` | `NonStut` / `UTF8` | `Gate_NonCopy (<30%)` | `TrainBank_VCR` | `Sc_HighOv / Sc_Exact` | **Substantial Lift** | **Full Pass** |",
        "|---|:---:|---:|---:|:---:|---:|---:|:---:|:---:|",
    ]
    per_arm = gates.get("per_arm", {})
    for a_name in ("S1a_Commit_R8_K16", "S1b_Commit_R12_K16", "S2_Scaffold_Top3_R4_K4"):
        g = per_arm.get(a_name)
        if not g:
            continue
        gf = g["gate_fluency"]
        gn = g["gate_non_copy"]
        sc_cell = (
            f"`{_fmt_opt_pct(gn['scaffold_high_overlap_rate'])}` / `{_fmt_opt_pct(gn['scaffold_exact_copy_rate'])}`"
            if gn["scaffold_high_overlap_rate"] is not None
            else "-"
        )
        lines.append(
            f"| `{a_name}` | **{'PASS' if gf['pass'] else 'FAIL'}** | "
            f"`{_fmt_f3(gf['zh_val_cl_rt'])}` (`{gf['rt_lift_vs_s0']:+.3f}`) | "
            f"`{_fmt_pct(gf['non_stutter'])}` / `{_fmt_pct(gf['utf8_valid_rate'])}` | "
            f"**{'PASS' if gn['pass'] else 'FAIL'}** | "
            f"`{_fmt_pct(gn['train_bank_vcr'])}` | {sc_cell} | "
            f"**{'YES' if g['substantial_lift_pass'] else 'NO'}** | "
            f"**{'YES' if g['full_pass'] else 'NO'}** |"
        )
    lines.append("")

    # Section 1: Main Scorecard across all 4 arms
    lines += [
        "## 1. Pure Chinese Full-1024 Closed-Loop Scorecard (`S0` vs `S1a` vs `S1b` vs `S2`)",
        "",
        "| Arm | `R` / `K` | `ZH Val CL RT` | `ZH Showcase RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` | `CL_Trap` | `DistBigram` | `StopBeat` | `TrainBank_VCR (>0.98)` | `Elapsed_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if isinstance(ref136, dict):
        c1a_ref = ref136.get("C1a_gt_full1024")
        if isinstance(c1a_ref, dict) and c1a_ref.get("val_bilingual_metrics"):
            m = c1a_ref["val_bilingual_metrics"]
            lines.append(
                f"| `C1a_gt_full1024 (#136 ref)` | `4` / `4` | `{_fmt_f3(m['mean_rt_cos'])}` (Bil) | "
                f"`{_fmt_f3(c1a_ref['zh_showcase_mean_rt_cos'])}` | `{_fmt_pct(m['val_closed_loop_sem_r1'])}` | "
                f"`{_fmt_pct(m['entity_recall'])}` | `{_fmt_pct(c1a_ref['zh_showcase_non_stutter'])}` | "
                f"`{_fmt_pct(m['utf8_valid_rate'])}` | - | `{_fmt_f3(m['distinct_bigram_ratio'])}` | - | - | - |"
            )

    for a in arms:
        cl = a["val_zh_closed_loop"]
        sc_m = a["zh_showcase_metrics"]
        lines.append(
            f"| `{a['arm']}` | `{a['num_rounds']}` / `{a['k_simplex_candidates']}` | "
            f"**`{_fmt_f3(cl['mean_rt_cos'])}`** | `{_fmt_f3(sc_m['mean_rt_cos'])}` | "
            f"**`{_fmt_pct(cl['val_closed_loop_sem_r1'])}`** | `{_fmt_pct(cl['entity_recall'])}` | "
            f"`{_fmt_pct(cl['non_stutter'])}` | `{_fmt_pct(cl['utf8_valid_rate'])}` | "
            f"`{_fmt_pct(cl['copy_prev_trap_cl'])}` | `{_fmt_f3(cl['distinct_bigram_ratio'])}` | "
            f"`{_fmt_f3(cl['mean_stop_beat'])}` | **`{_fmt_pct(cl['train_bank_vcr'])}`** | "
            f"`{float(a['elapsed_s']):.1f}s` |"
        )
    lines.append("")

    # Section 2: S2 Verbatim Copy vs Edit-Reuse Breakdown
    s2_arm = next((a for a in arms if a.get("use_scaffold")), None)
    if s2_arm is not None:
        val_sc_m = s2_arm["val_zh_closed_loop"].get("scaffold_copy_metrics") or {}
        sh_sc_m = s2_arm["zh_showcase_metrics"].get("scaffold_copy_metrics") or {}
        lines += [
            "## 2. Arm `S2` Phrasing Scaffold Edit-vs-Copy Telemetry",
            "",
            "| Split | `n_beats` | `Scaffold_ExactCopy_Rate` | `Scaffold_HighOverlap_Rate (LCS>=0.80)` | `Mean_LCS_Max` | `Mean_Char_Jaccard_Max` | `Scaffold_Token_Reuse_Rate` | `TrainBank_VCR (>0.98)` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| **ZH Val (16)** | `{int(val_sc_m.get('n_beats', 0))}` | "
            f"`{_fmt_pct(float(val_sc_m.get('scaffold_exact_copy_rate', 0.0)))}` | "
            f"**`{_fmt_pct(float(val_sc_m.get('scaffold_high_overlap_rate', 0.0)))}`** | "
            f"`{_fmt_f3(float(val_sc_m.get('mean_lcs_ratio_max', 0.0)))}` | "
            f"`{_fmt_f3(float(val_sc_m.get('mean_char_jaccard_max', 0.0)))}` | "
            f"`{_fmt_pct(float(val_sc_m.get('scaffold_token_reuse_rate', 0.0)))}` | "
            f"`{_fmt_pct(float(s2_arm['val_zh_closed_loop']['train_bank_vcr']))}` |",
            f"| ZH Showcase (3) | `{int(sh_sc_m.get('n_beats', 0))}` | "
            f"`{_fmt_pct(float(sh_sc_m.get('scaffold_exact_copy_rate', 0.0)))}` | "
            f"`{_fmt_pct(float(sh_sc_m.get('scaffold_high_overlap_rate', 0.0)))}` | "
            f"`{_fmt_f3(float(sh_sc_m.get('mean_lcs_ratio_max', 0.0)))}` | "
            f"`{_fmt_f3(float(sh_sc_m.get('mean_char_jaccard_max', 0.0)))}` | "
            f"`{_fmt_pct(float(sh_sc_m.get('scaffold_token_reuse_rate', 0.0)))}` | "
            f"`{_fmt_pct(float(s2_arm['zh_showcase_metrics']['train_bank_vcr']))}` |",
            "",
        ]

    # Section 3: Verbatim Side-by-Side Chinese Showcase Outputs (All 3 ZH Showcase Prompts)
    if arms and arms[0].get("zh_showcase"):
        lines += [
            "## 3. Verbatim Side-by-Side Chinese Showcase Outputs (`S0` vs `S1a` vs `S1b` vs `S2`)",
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

    # Section 5: S2 Retrieved Top-3 Scaffolds vs Decoded Beats (Visual Edit-vs-Copy Inspection)
    if s2_arm is not None:
        sc_insp = list(s2_arm.get("scaffold_showcase_samples") or []) + list(
            (s2_arm.get("scaffold_val_samples") or [])[:2]
        )
        if sc_insp:
            lines += [
                "## 5. Arm `S2` Retrieved Top-3 Train Scaffolds vs Decoded Beats (Edit-vs-Copy Visual Audit)",
                "",
            ]
            for entry in sc_insp:
                lines.append(f"### `{entry['label']}`")
                lines.append(f"- **Prompt**: `{_clean_md_cell(entry['prompt'])}`")
                lines.append("")
                lines.append(
                    "| Beat | Decoded Beat (`#098`) | Top-3 Retrieved Train Scaffolds (`cos128`) | `LCS_Max` | `Reuse` | `Exact` |"
                )
                lines.append("|---:|---|---|---:|---:|:---:|")
                for b_row in entry.get("beats", []):
                    sc_strs = [
                        f"({c:.2f}) {_clean_md_cell(s)}"
                        for s, c in zip(b_row.get("scaffolds", []), b_row.get("cos128", []))
                    ]
                    sc_joined = " ; ".join(sc_strs)
                    lines.append(
                        f"| `{b_row['beat_num']}` | `{_clean_md_cell(b_row['gen_beat'])}` | "
                        f"{sc_joined} | `{b_row['lcs_ratio_max']:.2f}` | "
                        f"`{_fmt_pct(b_row['scaffold_token_reuse_rate'])}` | "
                        f"`{'Y' if b_row['exact_copy'] else 'N'}` |"
                    )
                lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI & End-to-End Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="NAT Iterative Commitment Scaling & Top-3 Phrasing Scaffold Probe (#140)"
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
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/nat_commitment_scaffold_140",
    )
    p.add_argument("--v46_zh_k128_mode", type=str, default="exact", choices=["exact", "coarse"])
    p.add_argument("--v46_lora_r", type=int, default=16)
    p.add_argument("--v46_lora_alpha", type=float, default=16.0)
    p.add_argument("--v46_prior_weight", type=float, default=0.1)

    p.add_argument("--n_val_turns", type=int, default=400)
    p.add_argument("--n_cl_prompts", type=int, default=16)
    p.add_argument("--extract_batch_size", type=int, default=32)
    p.add_argument("--cl_batch_size", type=int, default=8)
    p.add_argument("--chunk_size", type=int, default=16384)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--top_k_scaffold", type=int, default=3)
    p.add_argument("--max_scaffold_tokens", type=int, default=48)
    p.add_argument("--alignment_checks", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic_tiny", action="store_true")
    return p


def run_nat_commitment_scaffold_probe(
    args: argparse.Namespace,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the 4-arm `#140` inference-only probe and write JSON + Markdown reports."""
    t_total = time.perf_counter()
    set_seed(int(args.seed))
    device = torch.device("cpu") if args.synthetic_tiny else resolve_s0_device(args.device)
    use_bf16 = bool(device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()

    print(
        f"[NAT140] device={device} synthetic_tiny={args.synthetic_tiny} "
        f"top_k={args.top_k_scaffold} max_sc_toks={args.max_scaffold_tokens} seed={args.seed}",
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

        cache = build_or_load_callosum_state_cache(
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
            .to(device)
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
            .to(device)
            .eval()
        )
        ref_136 = None
        arm_specs = [
            {
                "arm": "S0_Baseline_R4_K4",
                "num_rounds": 1,
                "k_simplex_candidates": 1,
                "use_scaffold": False,
            },
            {
                "arm": "S1a_Commit_R8_K16",
                "num_rounds": 2,
                "k_simplex_candidates": 2,
                "use_scaffold": False,
            },
            {
                "arm": "S1b_Commit_R12_K16",
                "num_rounds": 3,
                "k_simplex_candidates": 2,
                "use_scaffold": False,
            },
            {
                "arm": "S2_Scaffold_Top3_R4_K4",
                "num_rounds": 1,
                "k_simplex_candidates": 1,
                "use_scaffold": True,
            },
        ]
    else:
        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"]
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

        pca_basis = attach_p4_pca_basis_if_present(left_bundle, args.p4_ckpt, device)
        if pca_basis is None and args.pca_basis and os.path.isfile(args.pca_basis):
            pca_basis = PrincipalSubspaceBasis.load(args.pca_basis, device=device)
            left_bundle["pca"] = pca_basis
            print(f"[NAT140] Loaded PCA basis from {args.pca_basis}", flush=True)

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
                        cached_pb["principal_singular_vals"]
                        .detach()
                        .cpu()
                        .float()
                        .to(device=device)
                    )
                print(
                    f"[NAT140] Loaded principal_basis from {args.principal_basis_path}",
                    flush=True,
                )

        if not os.path.isfile(args.data_path):
            raise FileNotFoundError(
                f"CoT dataset JSONL required to reconstruct disjoint Train phrasing bank: {args.data_path}"
            )
        if not os.path.isfile(args.cache_path):
            raise FileNotFoundError(
                f"Cached #135 Right-Brain states not found at {args.cache_path}"
            )

        eff_n_val = int(args.n_val_turns)
        eff_n_cl = int(args.n_cl_prompts)
        eff_extract_bs = int(args.extract_batch_size)
        eff_flow_steps = int(args.flow_steps)
        eff_cl_bs = int(args.cl_batch_size)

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
        arm_specs = [
            {
                "arm": "S0_Baseline_R4_K4",
                "num_rounds": 4,
                "k_simplex_candidates": 4,
                "use_scaffold": False,
            },
            {
                "arm": "S1a_Commit_R8_K16",
                "num_rounds": 8,
                "k_simplex_candidates": 16,
                "use_scaffold": False,
            },
            {
                "arm": "S1b_Commit_R12_K16",
                "num_rounds": 12,
                "k_simplex_candidates": 16,
                "use_scaffold": False,
            },
            {
                "arm": "S2_Scaffold_Top3_R4_K4",
                "num_rounds": 4,
                "k_simplex_candidates": 4,
                "use_scaffold": True,
            },
        ]

    # Strictly freeze every parameter (ZERO training!)
    planner.eval()
    for p in planner.parameters():
        p.requires_grad_(False)
    for p in arm1_micro.parameters():
        p.requires_grad_(False)
    for p in arm1_macro.parameters():
        p.requires_grad_(False)

    # ------------------------------------------------------------------
    # Step 1: Exact 1-to-1 Disjoint Train Micro-Beat Bank Reconstruction
    # ------------------------------------------------------------------
    t_bank = time.perf_counter()
    train_micro_tok_ids, train_micro_texts = reconstruct_train_micro_texts_for_planner(
        train_records=train_recs,
        planner=planner,
        tokenizer=tokenizer,
        batch_size=eff_extract_bs,
        include_think_micro=True,
    )
    u_train_micro_cpu = cache["train"]["micro"]["u_gt"].detach().cpu().float()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    alignment_info = verify_train_micro_bank_alignment(
        train_micro_tok_ids=train_micro_tok_ids,
        u_gt_bank=u_train_micro_cpu,
        encoder=encoder,
        whitener=planner.whitener,
        pad_id=pad_id,
        device=device,
        n_checks=int(args.alignment_checks),
        min_mean_cos=0.995,
        min_single_cos=0.990,
    )
    print(
        f"[NAT140] Reconstructed & verified Train micro-beat phrasing bank: "
        f"N={alignment_info['n_bank']} mean_cos_wht={alignment_info['mean_cos_wht']:.5f} "
        f"min_cos_wht={alignment_info['min_cos_wht']:.5f} ({time.perf_counter() - t_bank:.1f}s)",
        flush=True,
    )

    micro_train_bank = ManifoldSnapBank(
        u_bank_full=u_train_micro_cpu,
        principal_basis=planner.whitener.principal_basis.detach().cpu().float(),
        device=device,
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

    # ------------------------------------------------------------------
    # Step 2: Evaluate All 4 Inference-Only Arms (S0, S1a, S1b, S2)
    # ------------------------------------------------------------------
    arms_results: List[Dict[str, Any]] = []
    for spec in arm_specs:
        res_arm = evaluate_arm_zh_closed_loop(
            arm_name=str(spec["arm"]),
            num_rounds=int(spec["num_rounds"]),
            k_simplex_candidates=int(spec["k_simplex_candidates"]),
            use_scaffold=bool(spec["use_scaffold"]),
            planner=planner,
            arm1_micro=arm1_micro,
            arm1_macro=arm1_macro,
            micro_train_bank=micro_train_bank,
            train_micro_tok_ids=train_micro_tok_ids,
            train_micro_texts=train_micro_texts,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            val_zh_prompts=val_zh_prompts,
            thresholds=thresholds,
            eval_args=eval_args,
            device=device,
            top_k_scaffold=int(args.top_k_scaffold),
            max_scaffold_tokens=int(args.max_scaffold_tokens),
            chunk_size=int(args.chunk_size),
        )
        arms_results.append(res_arm)

    # ------------------------------------------------------------------
    # Step 3: Decision Gates & Report Writing
    # ------------------------------------------------------------------
    s0_entry = arms_results[0]
    gates = evaluate_commitment_scaffold_gates(s0_entry, arms_results[1:])

    report: Dict[str, Any] = {
        "meta": {
            "task_id": 140,
            "device": str(device),
            "seed": int(args.seed),
            "flow_steps": int(eff_flow_steps),
            "extract_batch_size": int(eff_extract_bs),
            "cl_batch_size": int(eff_cl_bs),
            "top_k_scaffold": int(args.top_k_scaffold),
            "max_scaffold_tokens": int(args.max_scaffold_tokens),
            "synthetic_tiny": bool(args.synthetic_tiny),
            "n_train_turns": len(train_recs),
            "n_val_turns": len(val_recs),
            "n_zh_val_cl_prompts": len(val_zh_prompts),
            "n_zh_showcase_prompts": len(CURATED_ZH_SHOWCASE_PROMPTS),
            "total_elapsed_s": float(time.perf_counter() - t_total),
            **cache.get("meta", {}),
        },
        "train_bank_alignment": alignment_info,
        "ref_136": ref_136,
        "arms": arms_results,
        "gates": gates,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "nat_commitment_scaffold_report.json")
    md_path = os.path.join(args.out_dir, "nat_commitment_scaffold_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_nat_commitment_scaffold_markdown_report(report))
    print(
        f"[NAT140 DONE] Decision={gates['decision']} | Wrote {json_path} and {md_path} "
        f"({report['meta']['total_elapsed_s']:.1f}s)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_nat_commitment_scaffold_probe(args)


if __name__ == "__main__":
    main()
