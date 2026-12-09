#!/usr/bin/env python3
"""Phase 4 v4.3-1.6M Production Trainer for Continuous Simplex Flow Broca (#098).

Trains an 8-layer `SimplexFlowBrocaV43` (pure `z_god`, `num_sem_slots=0`) on 1.6M Omni
parquet chunks + 10% deduplicated 50k QA/dialogue/code pairs with:
  - Strict Val-1000 exact-string deduplication
  - Token-budget lossless micro-chunking (`split_into_micro_chunks_by_tokens`)
  - Online BF16 frozen Phase 1 v3 encoding & atomic whitening stats caching
  - Warmup-cosine LR, gradient accumulation, 3k-step atomic rolling resume
  - 25k mid-run evaluation (1-sample vs Best-of-K P1 rerank, UTF-8 Viterbi, Oracle len,
    Role-Swap, Cavity Sweep) and unified `.safetensors` graduation export.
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evals.verify_phase4_v3_cplus_50k import (
    _fmt_f3,
    _fmt_pct,
    _strip_gen_texts,
    build_full_sentence_cache,
    encode_ctx_batch,
    encode_raw_char_ids,
    encode_texts_dual_raw,
    pack_id_sequences,
    slice_cache,
)
from evals.verify_phase4_v3_holographic_50k import (
    SWAP_PROBE_SPECS,
    _select_side_by_side_examples,
    _spherical_mix_exact,
    _sync_if_cuda,
    check_entity_order,
    get_amp_context,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    resolve_device,
    set_seed,
)
from evals.verify_phase4_v4_anchor_50k import (
    ORACLE_REF_ROW,
    _move_state_to_cpu,
    encode_real_active_ctx,
    evaluate_v4_scorecard,
    pack_real_active_ctx_ids,
    score_generated_texts_v4,
)
from evals.verify_phase4_v42_pure_zgod_50k import apply_pure_zgod_cavity_augmentation
from evals.verify_phase4_v43_50k import _slice_active_ids
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import (
    sample_simplex_best_of_k_p1,
    split_into_micro_chunks_by_tokens,
)
from training.core.char_tokenizer import CharTokenizer

REF_ROWS_1P6M: List[Tuple[str, Dict[str, Any]]] = [
    (
        "#096 pure_zgod_12 (4-rd)",
        {
            "char_pred": 0.380, "char_ora": 0.473, "short": 0.449, "long": 0.223,
            "long_bi": 0.357, "bi_f1": 0.450, "order": 0.666, "rt": "0.783/0.681",
            "sem_r1": 0.871, "ent_rec": 0.252, "cav85": 0.333, "non_stut": 0.990,
        },
    ),
    (
        "#097 v43_simplex_flow (50k ref)",
        {
            "char_pred": 0.503, "char_ora": 0.663, "short": 0.573, "long": 0.343,
            "long_bi": 0.560, "bi_f1": 0.656, "order": 0.759, "rt": "0.937/0.908",
            "sem_r1": 0.984, "ent_rec": 0.393, "cav85": 0.504, "non_stut": 0.992,
        },
    ),
]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v4.3-1.6M Simplex Flow Production Trainer (#098)")
    p.add_argument("--p1_ckpt", type=str, required=True)
    p.add_argument("--omni_jsonl_path", type=str, default=None)
    p.add_argument("--parquet_path", type=str, default=None)
    p.add_argument("--val_corpus_path", type=str, default=None)
    p.add_argument("--mix_50k_prob", type=float, default=0.20)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--min_lr", type=float, default=1.5e-5)
    p.add_argument("--warmup_steps", type=int, default=2500)
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--d_flow", type=int, default=512)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--stabilize_bf16", dest="stabilize_bf16", action="store_true", default=True)
    p.add_argument("--no_stabilize_bf16", "--no-stabilize-bf16", dest="stabilize_bf16", action="store_false")
    p.add_argument("--target_chunk_tokens", type=int, default=10)
    p.add_argument("--max_chunk_tokens", type=int, default=12)
    p.add_argument("--max_canvas_len", type=int, default=16)
    p.add_argument("--canvas_margin", type=int, default=4)
    p.add_argument("--max_target_len", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=96)
    p.add_argument("--max_active_len", type=int, default=192)
    p.add_argument("--cavity_aug_prob", type=float, default=0.15)
    p.add_argument("--stutter_weight", type=float, default=15.0)
    p.add_argument("--locked_corrupt_prob", type=float, default=0.12)
    p.add_argument("--l_ref_jitter_prob", type=float, default=0.10)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--ode_steps_per_round", type=int, default=6)
    p.add_argument("--warm_start_t", type=float, default=0.35)
    p.add_argument("--k_rerank", type=int, default=4)
    p.add_argument("--save_every", type=int, default=3000)
    p.add_argument("--first_eval_step", type=int, default=10000)
    p.add_argument("--eval_every", type=int, default=25000)
    p.add_argument("--out_dir", type=str, default="checkpoints/phase4_v43_simplex_1p6m")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--stats_samples", type=int, default=32768)
    return p


def _warmup_cosine_lr(
    step_idx: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup 0 -> base_lr over warmup_steps, then cosine decay base_lr -> min_lr."""
    t_steps = max(1, int(total_steps))
    w_steps = min(max(0, int(warmup_steps)), t_steps)
    if w_steps > 0 and step_idx < w_steps:
        return float(base_lr) * float(step_idx + 1) / float(w_steps)
    denom = max(1, t_steps - w_steps)
    prog = min(1.0, max(0.0, float(step_idx - w_steps) / float(denom)))
    return float(min_lr) + 0.5 * (float(base_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: str, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _load_parquet_texts(parquet_path: str, max_train_rows: int = 0) -> Tuple[List[str], str]:
    """Load string column ('chunks' or first string col) from parquet with pyarrow/pandas fallback."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(parquet_path)
        schema = pf.schema_arrow
        col_name: Optional[str] = None
        if "chunks" in schema.names:
            col_name = "chunks"
        else:
            for field in schema:
                if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                    col_name = field.name
                    break
            if col_name is None and schema.names:
                col_name = schema.names[0]
        if col_name is None:
            return [], ""
        table = pq.read_table(parquet_path, columns=[col_name])
        if int(max_train_rows) > 0:
            table = table.slice(0, int(max_train_rows))
        raw_vals = table.column(col_name).to_pylist()
        return [("" if v is None else str(v)) for v in raw_vals], col_name
    except Exception:
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        if int(max_train_rows) > 0:
            df = df.iloc[: int(max_train_rows)]
        if "chunks" in df.columns:
            col_name = "chunks"
        else:
            str_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == "string"]
            col_name = str_cols[0] if str_cols else str(df.columns[0])
        return [("" if pd.isna(v) else str(v)) for v in df[col_name].tolist()], str(col_name)


_TURN_PRIMARY_DELIMS = set("。！？!?\n；;")
_TURN_SECONDARY_DELIMS = set("，,：:、 ")
_TURN_CLOSING_CHARS = set("”\"’')）】]』》")


def _split_long_target_into_turns(target: str, max_target_len: int = 88) -> List[str]:
    """Losslessly split multi-sentence target > max_target_len into sequential turns in [4, max_target_len]."""
    txt = target or ""
    max_l = max(8, int(max_target_len))
    n = len(txt)
    if n < 4:
        return []
    if n <= max_l:
        return [txt]

    min_seg = max(4, min(12, max_l // 2))
    segs: List[str] = []
    pos = 0
    while pos < n:
        if n - pos <= max_l:
            segs.append(txt[pos:n])
            break
        end_max = pos + max_l
        split_end = 0
        for delims in (_TURN_PRIMARY_DELIMS, _TURN_SECONDARY_DELIMS):
            for i in range(end_max - 1, pos - 1, -1):
                if (i + 1 - pos) < min_seg:
                    break
                if txt[i] in delims:
                    end = i + 1
                    while end < end_max and txt[end] in _TURN_CLOSING_CHARS:
                        end += 1
                    split_end = end
                    break
            if split_end > 0:
                break
        if split_end == 0:
            split_end = end_max
        segs.append(txt[pos:split_end])
        pos = split_end

    if len(segs) >= 2 and len(segs[-1]) < 4:
        comb = segs[-2] + segs[-1]
        if len(comb) <= max_l:
            segs[-2] = comb
            segs.pop()
        else:
            mid = max(4, min(max_l, len(comb) - max(4, min(12, len(comb) // 2))))
            segs[-2] = comb[:mid]
            segs[-1] = comb[mid:]
    return segs


class OmniOnlineBeatSampler:
    """Grounded Omni JSONL / Parquet + 50k online beat sampler with strict Val-1000 deduplication."""

    def __init__(
        self,
        tokenizer: Any,
        parquet_path: Optional[str] = None,
        val_corpus_path: Optional[str] = None,
        target_chunk_tokens: int = 10,
        max_chunk_tokens: int = 12,
        max_target_len: int = 88,
        max_ctx_len: int = 96,
        max_active_len: int = 192,
        max_train_rows: int = 0,
        seed: int = 42,
        mix_50k_prob: float = 0.20,
        omni_jsonl_path: Optional[str] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.pad_id = int(tokenizer.pad_token_id)
        self.target_chunk_tokens = int(target_chunk_tokens)
        self.max_chunk_tokens = int(max_chunk_tokens)
        self.max_target_len = int(max_target_len)
        self.max_ctx_len = int(max_ctx_len)
        self.max_active_len = int(max_active_len)
        self.mix_50k_prob = float(mix_50k_prob)

        splits, self.val_corpus_source = load_corpus_splits(
            corpus_path=val_corpus_path, max_train_samples=50000, max_val_samples=1000, seed=int(seed),
        )
        self.val_recs: List[dict] = list(splits["val"])
        self.val_exclude: set[str] = {str(r.get("target_text", "")).strip() for r in self.val_recs}

        # Bug Fix (#098): Support grounded 8-domain `omni_knowledge_corpus.jsonl` `(prompt, target)` pairs
        # as primary multi-beat & entity-copying corpus instead of single-clause P0/P1 parquet rows.
        self.omni_jsonl_pairs: List[Tuple[str, str]] = []
        self.omni_jsonl_rows_read: int = 0
        self.dedup_removed_omni_jsonl: int = 0
        if omni_jsonl_path and os.path.isfile(omni_jsonl_path):
            with open(omni_jsonl_path, "r", encoding="utf-8") as jf:
                for raw_line in jf:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if int(max_train_rows) > 0 and self.omni_jsonl_rows_read >= int(max_train_rows):
                        break
                    self.omni_jsonl_rows_read += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    prompt = str(rec.get("prompt", rec.get("ctx_text", rec.get("instruction", ""))) or "")
                    raw_tgt = str(
                        rec.get("target", rec.get("target_text", rec.get("output", rec.get("response", ""))))
                        or ""
                    )
                    if not raw_tgt:
                        continue
                    if raw_tgt.strip() in self.val_exclude:
                        self.dedup_removed_omni_jsonl += 1
                        continue
                    segs = _split_long_target_into_turns(raw_tgt, self.max_target_len)
                    clean_priors: List[str] = []
                    for seg in segs:
                        if not (4 <= len(seg) <= self.max_target_len):
                            continue
                        if seg.strip() in self.val_exclude:
                            self.dedup_removed_omni_jsonl += 1
                            continue
                        prior_turns = "".join(clean_priors)
                        if prompt and prior_turns:
                            ctx_m = f"{prompt}\n{prior_turns}".strip()
                        elif prompt:
                            ctx_m = prompt
                        else:
                            ctx_m = prior_turns
                        self.omni_jsonl_pairs.append((ctx_m, seg))
                        clean_priors.append(seg)

        self.omni_texts: List[str] = []
        self.parquet_col: str = ""
        self.valid_omni_indices: List[int] = []
        self.dedup_removed_parquet: int = 0
        if parquet_path and os.path.isfile(parquet_path):
            self.omni_texts, self.parquet_col = _load_parquet_texts(parquet_path, max_train_rows=max_train_rows)
            for idx, txt in enumerate(self.omni_texts):
                if not (4 <= len(txt) <= self.max_target_len):
                    continue
                if txt.strip() in self.val_exclude:
                    self.dedup_removed_parquet += 1
                    continue
                self.valid_omni_indices.append(idx)

        self.train_50k_pairs: List[Tuple[str, str]] = []
        self.dedup_removed_50k: int = 0
        for r in splits["train"]:
            t_txt = str(r.get("target_text", ""))
            if not (4 <= len(t_txt) <= self.max_target_len):
                continue
            if t_txt.strip() in self.val_exclude:
                self.dedup_removed_50k += 1
                continue
            self.train_50k_pairs.append((str(r.get("ctx_text", "")), t_txt))

        self.dedup_removed: int = (
            self.dedup_removed_omni_jsonl + self.dedup_removed_parquet + self.dedup_removed_50k
        )
        if not self.omni_jsonl_pairs and not self.valid_omni_indices and not self.train_50k_pairs:
            raise ValueError("OmniOnlineBeatSampler has zero valid training items after filtering/deduplication.")

    def sample_batch(self, batch_size: int, rng: Optional[random.Random] = None) -> Dict[str, Any]:
        """Sample a batch of random micro-chunk beats packed as CPU tensors."""
        gen = rng if rng is not None else random.Random(42)
        bsz = int(batch_size)
        has_omni_jsonl = len(self.omni_jsonl_pairs) > 0
        has_omni_pq = len(self.valid_omni_indices) > 0
        has_omni = has_omni_jsonl or has_omni_pq
        has_50k = len(self.train_50k_pairs) > 0

        tgt_seqs: List[List[int]] = []
        parent_seqs: List[List[int]] = []
        prefix_seqs: List[List[int]] = []
        beat_ks: List[int] = []
        active_ids = torch.full((bsz, self.max_active_len), self.pad_id, dtype=torch.long)
        target_texts: List[str] = []
        chunk_texts: List[str] = []

        for b in range(bsz):
            use_50k = (has_50k and not has_omni) or (has_50k and has_omni and gen.random() < self.mix_50k_prob)
            if use_50k:
                ctx_text, target_text = self.train_50k_pairs[gen.randrange(len(self.train_50k_pairs))]
            else:
                use_jsonl = has_omni_jsonl and (not has_omni_pq or gen.random() < 0.90)
                if use_jsonl:
                    ctx_text, target_text = self.omni_jsonl_pairs[gen.randrange(len(self.omni_jsonl_pairs))]
                else:
                    i = self.valid_omni_indices[gen.randrange(len(self.valid_omni_indices))]
                    target_text = self.omni_texts[i]
                    ctx_text = "".join(self.omni_texts[max(0, i - 3) : i])

            chunks = split_into_micro_chunks_by_tokens(
                target_text, self.tokenizer, self.target_chunk_tokens, self.max_chunk_tokens
            )
            if not chunks:
                chunks = [target_text[: self.max_chunk_tokens] or " "]
            k = gen.randrange(len(chunks))
            ck = chunks[k]
            prefix_text = ctx_text + "".join(chunks[:k])

            tgt_seqs.append(encode_raw_char_ids(ck, self.tokenizer, max_len=self.max_chunk_tokens, from_tail=False))
            parent_seqs.append(encode_raw_char_ids(target_text, self.tokenizer, max_len=self.max_target_len, from_tail=False))
            prefix_seqs.append(encode_raw_char_ids(prefix_text, self.tokenizer, max_len=self.max_ctx_len, from_tail=True))
            beat_ks.append(min(k, 15))
            target_texts.append(target_text)
            chunk_texts.append(ck)

            # Bug Fix (#098): Preserve prompt lead entities with head_keep + tail_keep matching
            # evaluation's `pack_real_active_ctx_ids` (112 head + 80 tail at max_active_len=192).
            raw_act = self.tokenizer.encode(ctx_text or "", add_special_tokens=False)
            if raw_act:
                if len(raw_act) <= self.max_active_len:
                    kept = raw_act
                else:
                    head_keep = min(112, (self.max_active_len * 7) // 12)
                    tail_keep = self.max_active_len - head_keep
                    kept = raw_act[:head_keep] + (raw_act[-tail_keep:] if tail_keep > 0 else [])
                active_ids[b, : len(kept)] = torch.tensor(kept, dtype=torch.long)

        tgt_ids, tgt_len = pack_id_sequences(tgt_seqs, max_len=self.max_chunk_tokens, pad_id=self.pad_id)
        parent_ids, _ = pack_id_sequences(parent_seqs, max_len=self.max_target_len, pad_id=self.pad_id)
        prefix_ids, _ = pack_id_sequences(prefix_seqs, max_len=self.max_ctx_len, pad_id=self.pad_id)
        return {
            "tgt_ids": tgt_ids,
            "tgt_len": tgt_len,
            "parent_ids": parent_ids,
            "prefix_ids": prefix_ids,
            "active_ids": active_ids,
            "beat_idx": torch.tensor(beat_ks, dtype=torch.long),
            "target_texts": target_texts,
            "chunk_texts": chunk_texts,
        }


@torch.no_grad()
def encode_online_batch(
    encoder: HolographicCharEncoderV3CUDA,
    batch: Dict[str, Any],
    pad_id: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Encode a sampled CPU beat batch on-the-fly with frozen Phase 1 v3 encoder (BF16 on CUDA)."""
    amp_ctx, _ = get_amp_context(device)
    tgt_ids = batch["tgt_ids"].to(device=device, dtype=torch.long, non_blocking=True)
    tgt_len = batch["tgt_len"].to(device=device, dtype=torch.long, non_blocking=True)
    parent_ids = batch["parent_ids"].to(device=device, dtype=torch.long, non_blocking=True)
    beat_idx = batch["beat_idx"].to(device=device, dtype=torch.long, non_blocking=True)

    tgt_mask = (tgt_ids != int(pad_id)).float()
    parent_mask = (parent_ids != int(pad_id)).float()
    with amp_ctx:
        z_chunk_raw = encoder.encode_dual(tgt_ids, attention_mask=tgt_mask, return_hidden=False)["z_god"].float()
        z_macro_raw = encoder.encode_dual(parent_ids, attention_mask=parent_mask, return_hidden=False)["z_god"].float()

    ctx_tokens, ctx_mask = encode_ctx_batch(encoder, batch["prefix_ids"], pad_id, device)
    active_ids_cpu = batch["active_ids"]
    a_tokens, _, a_mask = encode_real_active_ctx(encoder, active_ids_cpu, pad_id, device)
    a_ids = _slice_active_ids(active_ids_cpu, a_mask, pad_id, device)
    return {
        "tgt_ids": tgt_ids,
        "tgt_len": tgt_len,
        "beat_idx": beat_idx,
        "z_chunk_raw": z_chunk_raw,
        "z_macro_raw": z_macro_raw,
        "ctx_tokens": ctx_tokens,
        "ctx_mask": ctx_mask,
        "a_tokens": a_tokens,
        "a_ids": a_ids,
        "a_mask": a_mask,
    }


@torch.no_grad()
def compute_or_load_whitening_stats(
    sampler: OmniOnlineBeatSampler,
    encoder: HolographicCharEncoderV3CUDA,
    pad_id: int,
    out_dir: str,
    stats_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Load cached whitening stats or estimate (g_mean, g_std) over deterministic beat samples."""
    os.makedirs(out_dir, exist_ok=True)
    stats_path = os.path.join(out_dir, "whitening_stats.pt")
    if os.path.isfile(stats_path):
        loaded = torch.load(stats_path, map_location="cpu", weights_only=False)
        return {
            "g_mean": loaded["g_mean"].detach().cpu().float(),
            "g_std": loaded["g_std"].detach().cpu().float().clamp(min=1e-5),
        }

    total = max(1, int(stats_samples))
    bs_cap = max(1, int(batch_size))
    stats_rng = random.Random(int(seed) + 1337)
    amp_ctx, _ = get_amp_context(device)

    sum_z = torch.zeros(encoder.z_dim, dtype=torch.float64)
    sq_z = torch.zeros(encoder.z_dim, dtype=torch.float64)
    count = 0
    done = 0
    while done < total:
        cur_bs = min(bs_cap, total - done)
        batch = sampler.sample_batch(cur_bs, stats_rng)
        tgt_ids = batch["tgt_ids"].to(device=device, dtype=torch.long)
        par_ids = batch["parent_ids"].to(device=device, dtype=torch.long)
        with amp_ctx:
            zc = encoder.encode_dual(tgt_ids, attention_mask=(tgt_ids != int(pad_id)).float(), return_hidden=False)["z_god"]
            zm = encoder.encode_dual(par_ids, attention_mask=(par_ids != int(pad_id)).float(), return_hidden=False)["z_god"]
        both = torch.cat([zc.float().cpu(), zm.float().cpu()], dim=0).to(torch.float64)
        sum_z += both.sum(dim=0)
        sq_z += (both * both).sum(dim=0)
        count += int(both.size(0))
        done += cur_bs

    mean_f64 = sum_z / float(max(count, 1))
    var_f64 = (sq_z / float(max(count, 1)) - mean_f64 * mean_f64).clamp(min=1e-10)
    g_mean = mean_f64.float()
    g_std = torch.sqrt(var_f64).float().clamp(min=1e-5)

    tmp_path = f"{stats_path}.tmp"
    torch.save({"g_mean": g_mean, "g_std": g_std, "stats_samples": total, "seed": int(seed)}, tmp_path)
    os.replace(tmp_path, stats_path)
    return {"g_mean": g_mean, "g_std": g_std}


def build_simplex_1p6m_models(
    encoder: HolographicCharEncoderV3CUDA,
    tok_emb_unit: Optional[torch.Tensor],
    d_flow: int,
    n_layers: int,
    n_heads: int,
    device: torch.device,
    stabilize_bf16: bool = True,
) -> Tuple[SimplexFlowBrocaV43, AnchorV4ChunkLengthPredictor]:
    """Instantiate pure-z_god SimplexFlowBrocaV43 (num_sem_slots=0) and length predictor."""
    model = SimplexFlowBrocaV43(
        d_z=encoder.z_dim,
        d_model=encoder.d_model,
        d_macro=encoder.z_dim,
        d_ctx=encoder.d_model,
        d_flow=int(d_flow),
        n_layers=int(n_layers),
        n_heads=int(n_heads),
        vocab_size=encoder.vocab_size,
        max_beats=16,
        tok_emb_unit=tok_emb_unit,
        stabilize_bf16=bool(stabilize_bf16),
    ).to(device)
    length_predictor = AnchorV4ChunkLengthPredictor(
        d_z=encoder.z_dim,
        d_model=encoder.d_model,
        d_macro=encoder.z_dim,
        d_ctx=encoder.d_model,
        hidden_dim=int(d_flow),
        max_beats=16,
    ).to(device)
    return model, length_predictor


def _save_resume_ckpt(
    resume_path: str,
    step: int,
    steps: int,
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    optimizer: torch.optim.Optimizer,
    history: List[Dict[str, float]],
    eval_milestones: List[Dict[str, Any]],
    elapsed_s: float,
    stats: Dict[str, torch.Tensor],
    py_rng: random.Random,
    device: torch.device,
) -> None:
    _sync_if_cuda(device)
    os.makedirs(os.path.dirname(resume_path) or ".", exist_ok=True)
    rng_state: Dict[str, Any] = {
        "device_type": device.type,
        "cpu_rng_state": torch.get_rng_state(),
        "py_rng_state": py_rng.getstate(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        rng_state["cuda_rng_state"] = torch.cuda.get_rng_state(device)
    tmp_path = f"{resume_path}.tmp"
    torch.save(
        {
            "step": int(step),
            "steps": int(steps),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "length_predictor_state_dict": {k: v.detach().cpu() for k, v in length_predictor.state_dict().items()},
            "optimizer_state_dict": _move_state_to_cpu(optimizer.state_dict()),
            "history": history,
            "eval_milestones": eval_milestones,
            "elapsed_s": float(elapsed_s),
            "rng_state": rng_state,
            "g_mean": stats["g_mean"].detach().cpu().float(),
            "g_std": stats["g_std"].detach().cpu().float(),
        },
        tmp_path,
    )
    os.replace(tmp_path, resume_path)


def export_safetensors_production(
    out_dir: str,
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    dedup_removed: int,
    final_eval: Dict[str, Any],
) -> Tuple[str, str]:
    """Export unified `.safetensors` weights (`model.*`, `len_pred.*`, `stats.g_mean/g_std`) + config JSON."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    sf_path = os.path.join(out_dir, "phase4_v43_simplex_1p6m.safetensors")
    cfg_path = os.path.join(out_dir, "phase4_v43_simplex_1p6m_config.json")

    tensors: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        tensors[f"model.{k}"] = v.detach().cpu().clone().contiguous()
    for k, v in length_predictor.state_dict().items():
        tensors[f"len_pred.{k}"] = v.detach().cpu().clone().contiguous()
    tensors["stats.g_mean"] = stats["g_mean"].detach().cpu().float().clone().contiguous()
    tensors["stats.g_std"] = stats["g_std"].detach().cpu().float().clone().contiguous()

    tmp_sf = f"{sf_path}.tmp"
    save_file(tensors, tmp_sf)
    os.replace(tmp_sf, sf_path)

    cfg = {
        "model_kind": "simplex_flow",
        "uses_h_perp_slots": False,
        "num_sem_slots": 0,
        "d_z": int(model.d_z),
        "d_model": int(model.d_model),
        "d_macro": int(model.d_macro),
        "d_ctx": int(model.d_ctx),
        "d_flow": int(model.d_flow),
        "d_ptr": int(model.d_ptr),
        "n_layers": int(model.n_layers),
        "n_heads": int(model.n_heads),
        "vocab_size": int(model.vocab_size),
        "max_beats": int(model.max_beats),
        "simplex_gamma": float(model.simplex_gamma),
        "simplex_tau": float(model.simplex_tau),
        "stabilize_bf16": bool(model.stabilize_bf16),
        "mix_50k_prob": float(getattr(args, "mix_50k_prob", 0.20)),
        "target_chunk_tokens": int(args.target_chunk_tokens),
        "max_chunk_tokens": int(args.max_chunk_tokens),
        "max_canvas_len": int(args.max_canvas_len),
        "canvas_margin": int(args.canvas_margin),
        "max_target_len": int(args.max_target_len),
        "max_ctx_len": int(args.max_ctx_len),
        "max_active_len": int(args.max_active_len),
        "num_rounds": int(args.num_rounds),
        "ode_steps_per_round": int(args.ode_steps_per_round),
        "warm_start_t": float(args.warm_start_t),
        "k_rerank": int(args.k_rerank),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(args.warmup_steps),
        "cavity_aug_prob": float(args.cavity_aug_prob),
        "stutter_weight": float(args.stutter_weight),
        "locked_corrupt_prob": float(args.locked_corrupt_prob),
        "l_ref_jitter_prob": float(args.l_ref_jitter_prob),
        "dedup_removed": int(dedup_removed),
        "scorecard_1sample": final_eval.get("scorecard_1sample"),
        "scorecard_k4": final_eval.get("scorecard_k4"),
        "final_val_1sample": final_eval.get("val_1sample"),
        "final_val_k4": final_eval.get("val_k4"),
    }
    _atomic_write_json(cfg_path, cfg)
    return sf_path, cfg_path


@torch.no_grad()
def evaluate_simplex_1p6m_multibeat(
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    target_chunk_tokens: int,
    max_chunk_tokens: int,
    max_canvas_len: int,
    canvas_margin: int,
    max_target_len: int,
    max_ctx_len: int,
    max_active_len: int,
    batch_size: int,
    num_rounds: int,
    ode_steps_per_round: int,
    warm_start_t: float,
    device: torch.device,
    k_candidates: int = 1,
    use_utf8_viterbi: bool = True,
    revision_enabled: bool = True,
    use_macro: bool = True,
    use_true_len: bool = False,
    cavity_alpha: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sequential multi-beat Simplex rollout with token-budget chunking, UTF-8 Viterbi & Best-of-K P1 reranking."""
    model.eval()
    length_predictor.eval()
    pad_id = int(tokenizer.pad_token_id)
    target_texts, ctx_texts = cache["target_texts"], cache["ctx_texts"]
    n = len(target_texts)

    item_chunks: List[List[str]] = []
    flat_chunks: List[str] = []
    flat_map: List[List[int]] = []
    for t_txt in target_texts:
        cks = split_into_micro_chunks_by_tokens(t_txt, tokenizer, target_chunk_tokens, max_chunk_tokens)
        if not cks:
            cks = [t_txt[:max_chunk_tokens] or " "]
        item_chunks.append(cks)
        flat_map.append(list(range(len(flat_chunks), len(flat_chunks) + len(cks))))
        flat_chunks.extend(cks)

    nf = len(flat_chunks)
    flat_ids, flat_lens = pack_id_sequences(
        [encode_raw_char_ids(ck, tokenizer, max_len=max_chunk_tokens, from_tail=False) for ck in flat_chunks],
        max_len=max_chunk_tokens, pad_id=pad_id,
    )
    flat_z = torch.zeros((nf, encoder.z_dim), dtype=torch.float32)
    amp_ctx, _ = get_amp_context(device)
    for s in range(0, nf, batch_size):
        e = min(s + batch_size, nf)
        b_ids = flat_ids[s:e].to(device)
        b_mask = (b_ids != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=False)
        flat_z[s:e] = out["z_god"].float().cpu()

    macro_z_all = cache["target_z_god"].float()
    if cavity_alpha < 1.0 - 1e-7:
        gen = torch.Generator().manual_seed(int(seed))
        flat_z = _spherical_mix_exact(flat_z, torch.randn(flat_z.shape, generator=gen), cavity_alpha)
        macro_z_all = _spherical_mix_exact(macro_z_all, torch.randn(macro_z_all.shape, generator=gen), cavity_alpha)

    active_ctx_ids, _ = pack_real_active_ctx_ids(ctx_texts, tokenizer, max_active_len=max_active_len)
    g_mean, g_std = stats["g_mean"].to(device), stats["g_std"].to(device)
    max_m = max((len(cks) for cks in item_chunks), default=0)
    spoken: List[List[str]] = [[] for _ in range(n)]
    p_copy_wsum, rev_wsum, rt_wsum, utf8_repairs, beat_cnt = 0.0, 0.0, 0.0, 0, 0
    k_eff = max(1, int(k_candidates))
    eff_bs = max(1, int(batch_size) // k_eff)

    for k in range(max_m):
        active = [i for i in range(n) if len(item_chunks[i]) > k]
        for s in range(0, len(active), eff_bs):
            b_items = active[s : s + eff_bs]
            f_idx = torch.tensor([flat_map[i][k] for i in b_items], dtype=torch.long)
            z_ck_raw = flat_z[f_idx].to(device)
            z_ck_wht = (z_ck_raw - g_mean) / g_std
            z_mc_wht = (macro_z_all[b_items].to(device) - g_mean) / g_std
            has_m = torch.full((len(b_items),), 1.0 if use_macro else 0.0, device=device)
            b_idx_t = torch.full((len(b_items),), min(k, 15), dtype=torch.long, device=device)

            pfx_texts = [ctx_texts[i] + "".join(spoken[i]) for i in b_items]
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tokenizer, max_len=max_ctx_len, from_tail=True) for pt in pfx_texts],
                max_len=max_ctx_len, pad_id=pad_id,
            )
            ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
            b_act_ids = active_ctx_ids[b_items]
            a_tokens, _, a_mask = encode_real_active_ctx(encoder, b_act_ids, pad_id, device)
            a_ids = _slice_active_ids(b_act_ids, a_mask, pad_id, device)
            t_len = flat_lens[f_idx].to(device) if use_true_len else None

            with amp_ctx:
                out = sample_simplex_best_of_k_p1(
                    model=model, length_predictor=length_predictor, encoder=encoder, tokenizer=tokenizer,
                    z_chunk_raw=z_ck_raw, z_chunk_wht=z_ck_wht, z_macro_wht=z_mc_wht,
                    has_macro=has_m, beat_idx=b_idx_t, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
                    a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask, k_candidates=k_eff,
                    num_rounds=num_rounds, ode_steps_per_round=ode_steps_per_round,
                    warm_start_t=warm_start_t, revision_enabled=revision_enabled,
                    use_utf8_viterbi=use_utf8_viterbi, use_true_len=use_true_len, true_len=t_len,
                    canvas_margin=canvas_margin, max_canvas_len=max_canvas_len,
                    pad_token_id=pad_id, seed=int(seed) + k * 10007 + s,
                )
            p_copy_wsum += float(out.get("mean_p_copy", 0.0)) * len(b_items)
            rev_wsum += float(out.get("mean_revisions_per_beat", 0.0)) * len(b_items)
            rt_wsum += float(out.get("mean_best_rt_cos", 0.0)) * len(b_items)
            utf8_repairs += int(out.get("n_utf8_repairs", 0))
            beat_cnt += len(b_items)
            for i, hat_ck in zip(b_items, out["gen_texts"]):
                spoken[i].append(hat_ck)

    gen_texts = ["".join(sc) for sc in spoken]
    metrics = score_generated_texts_v4(
        gen_texts, target_texts, ctx_texts, cache["target_z_god"],
        stats, encoder, tokenizer, max_target_len, batch_size, device,
    )
    metrics["mean_beats"] = float(nf) / float(max(n, 1))
    metrics["mean_p_copy"] = p_copy_wsum / float(max(beat_cnt, 1))
    metrics["mean_revisions_per_beat"] = rev_wsum / float(max(beat_cnt, 1))
    metrics["mean_best_rt_cos"] = rt_wsum / float(max(beat_cnt, 1))
    metrics["n_utf8_repairs"] = int(utf8_repairs)
    metrics["k_candidates"] = k_eff
    metrics["gen_texts"] = gen_texts
    return metrics


def _cavity85_from_sweep(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    for r in rows:
        if abs(float(r.get("alpha", -1.0)) - 0.85) < 1e-3:
            return float(r["bigram_f1"])
    return None


@torch.no_grad()
def evaluate_role_swap_1p6m(
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate 5 Role-Swap pairs (10 sentences) with token-budget chunking + UTF-8 Viterbi."""
    recs = [{"target_text": txt, "ctx_text": ""} for sp in SWAP_PROBE_SPECS for txt in (sp["sent_a"], sp["sent_b"])]
    swap_cache = build_full_sentence_cache(recs, encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device)
    res = evaluate_simplex_1p6m_multibeat(
        model, length_predictor, encoder, tokenizer, swap_cache, stats,
        args.target_chunk_tokens, args.max_chunk_tokens, args.max_canvas_len, args.canvas_margin,
        args.max_target_len, args.max_ctx_len, args.max_active_len, args.batch_size,
        args.num_rounds, args.ode_steps_per_round, float(args.warm_start_t), device,
        k_candidates=1, use_utf8_viterbi=True, revision_enabled=True, use_macro=True,
        use_true_len=False, seed=args.seed,
    )
    gens = res["gen_texts"]
    _, _, _, hat_z = encode_texts_dual_raw(gens, encoder, tokenizer, args.max_target_len, args.batch_size, device)
    hat_u = F.normalize(hat_z.float(), dim=-1, eps=1e-8)
    gt_u = F.normalize(swap_cache["target_z_god"].float(), dim=-1, eps=1e-8)

    details, both_ok, sent_ok, disc_ok, margins = [], 0, 0, 0, []
    for idx, spec in enumerate(SWAP_PROBE_SPECS):
        ia, ib = 2 * idx, 2 * idx + 1
        ga, gb = gens[ia], gens[ib]
        ca = check_entity_order(ga, spec["entity_1"], spec["entity_2"], spec["entity_1_aliases"], spec["entity_2_aliases"])
        cb = check_entity_order(gb, spec["entity_2"], spec["entity_1"], spec["entity_2_aliases"], spec["entity_1_aliases"])
        sent_ok += int(ca["order_correct"]) + int(cb["order_correct"])
        p_ok = bool(ca["order_correct"] and cb["order_correct"])
        both_ok += int(p_ok)
        margin_a = float((hat_u[ia] * gt_u[ia]).sum().item() - (hat_u[ia] * gt_u[ib]).sum().item())
        margin_b = float((hat_u[ib] * gt_u[ib]).sum().item() - (hat_u[ib] * gt_u[ia]).sum().item())
        da, db = bool(margin_a > 0.0), bool(margin_b > 0.0)
        disc_ok += int(da) + int(db)
        margins.extend([margin_a, margin_b])
        details.append({
            "name": spec["name"], "gen_a": ga, "gen_b": gb,
            "a_order_ok": bool(ca["order_correct"]), "b_order_ok": bool(cb["order_correct"]),
            "pair_ok": p_ok, "sem_disc_a": da, "sem_disc_b": db,
            "margin_a": margin_a, "margin_b": margin_b,
        })
    n_pairs = max(len(SWAP_PROBE_SPECS), 1)
    return {
        "n_pairs": len(SWAP_PROBE_SPECS),
        "pair_order_acc": both_ok / n_pairs,
        "sent_order_acc": sent_ok / (2 * n_pairs),
        "sem_disc_acc": disc_ok / (2 * n_pairs),
        "sem_disc_margin": sum(margins) / max(len(margins), 1),
        "char_acc": float(res["char_acc"]),
        "bigram_f1": float(res["bigram_f1"]),
        "mean_revisions_per_beat": float(res["mean_revisions_per_beat"]),
        "n_utf8_repairs": int(res["n_utf8_repairs"]),
        "details": details,
    }


@torch.no_grad()
def evaluate_cavity_sweep_1p6m(
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    alphas: Tuple[float, ...] = (1.00, 0.85, 0.70, 0.55),
) -> List[Dict[str, Any]]:
    """Hypersphere cavity sweep (1.00/0.85/0.70/0.55) on up to 200 Val items."""
    sub_cache = slice_cache(val_cache, 200)
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        r = evaluate_simplex_1p6m_multibeat(
            model, length_predictor, encoder, tokenizer, sub_cache, stats,
            args.target_chunk_tokens, args.max_chunk_tokens, args.max_canvas_len, args.canvas_margin,
            args.max_target_len, args.max_ctx_len, args.max_active_len, args.batch_size,
            args.num_rounds, args.ode_steps_per_round, float(args.warm_start_t), device,
            k_candidates=1, use_utf8_viterbi=True, revision_enabled=True, use_macro=True,
            use_true_len=False, cavity_alpha=alpha, seed=args.seed,
        )
        rows.append({
            "alpha": float(alpha), "char_acc": float(r["char_acc"]), "bigram_f1": float(r["bigram_f1"]),
            "unigram_bag_f1": float(r["unigram_bag_f1"]), "order_retention": float(r["order_retention"]),
            "rt_zgod_cos_raw": float(r["rt_zgod_cos_raw"]), "sem_r1": float(r["sem_r1"]),
            "entity_recall": float(r["entity_recall"]), "non_stutter": float(r["non_stutter"]),
            "mean_revisions_per_beat": float(r["mean_revisions_per_beat"]),
            "n_utf8_repairs": int(r["n_utf8_repairs"]), "mean_p_copy": float(r["mean_p_copy"]),
        })
    return rows


def format_markdown_report_1p6m(
    eval_payload: Dict[str, Any],
    val_cache: Dict[str, Any],
    gens_1sample: Sequence[str],
    gens_k4: Sequence[str],
    title: str = "Phase 4 v4.3-1.6M Continuous Simplex Flow Report (#098)",
) -> str:
    """Render Markdown evaluation report with #096/#097 refs, 1-sample vs K=4, UTF-8 Repairs, Rev/Beat & 12 examples."""
    step = int(eval_payload.get("step", 0))
    k_rerank = int(eval_payload.get("k_rerank", 4))
    v1 = eval_payload["val_1sample"]
    vk = eval_payload["val_k4"]
    vo = eval_payload["val_oracle"]
    rs = eval_payload["role_swap"]
    sweep = eval_payload.get("cavity_sweep", [])
    cav85 = _cavity85_from_sweep(sweep)

    lines: List[str] = [
        f"# {title} (Step {step})",
        "",
        f"- **Dedup Removed (exact Val-1000)**: `{eval_payload.get('dedup_removed', 0)}` "
        f"(omni_jsonl={eval_payload.get('dedup_removed_omni_jsonl', 0)}, "
        f"parquet={eval_payload.get('dedup_removed_parquet', 0)}, "
        f"50k={eval_payload.get('dedup_removed_50k', 0)})",
        f"- **Elapsed**: `{float(eval_payload.get('elapsed_s', 0.0)):.1f}s` | **UTF-8 Viterbi**: `enabled`",
        "",
        "## Headline Comparison (Unseen Val-1000: 1-Sample vs K-Rerank)",
        "",
        "| Model / Mode | MeanBeats | Rev/Beat | UTF-8 Repairs | CharAcc Pred | CharAcc Ora | Short<=32 | Long 33-88 | Long BigramF1 | BigramF1 | OrderRet | RT z_god (raw/wht) | Val-1000 Sem R@1 | EntityRecall | Cavity85 | NonStut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _add_ref(label: str, r: Dict[str, Any]) -> None:
        lines.append(
            f"| {label} | - | - | - | {_fmt_pct(r['char_pred'])} | {_fmt_pct(r['char_ora'])} | "
            f"{_fmt_pct(r['short'])} | {_fmt_pct(r['long'])} | {_fmt_f3(r['long_bi'])} | "
            f"{_fmt_f3(r['bi_f1'])} | {_fmt_f3(r['order'])} | {r['rt']} | "
            f"{_fmt_pct(r['sem_r1'])} | {_fmt_pct(r['ent_rec'])} | {_fmt_f3(r['cav85'])} | {_fmt_pct(r['non_stut'])} |"
        )

    def _add_row(label: str, pm: Dict[str, Any], om: Optional[Dict[str, Any]], c85: Optional[float]) -> None:
        ora = om["char_acc"] if om is not None else None
        rt_str = f"{pm['rt_zgod_cos_raw']:.3f}/{pm['rt_zgod_cos_wht']:.3f}"
        lines.append(
            f"| {label} | {pm.get('mean_beats', 0.0):.2f} | {pm.get('mean_revisions_per_beat', 0.0):.2f} | "
            f"{int(pm.get('n_utf8_repairs', 0))} | {_fmt_pct(pm['char_acc'])} | {_fmt_pct(ora)} | "
            f"{_fmt_pct(pm['short_acc'])} | {_fmt_pct(pm['long_acc'])} | {_fmt_f3(pm.get('long_bigram_f1'))} | "
            f"{_fmt_f3(pm['bigram_f1'])} | {_fmt_f3(pm['order_retention'])} | {rt_str} | "
            f"{_fmt_pct(pm.get('sem_r1'))} | {_fmt_pct(pm.get('entity_recall'))} | {_fmt_f3(c85)} | {_fmt_pct(pm['non_stutter'])} |"
        )

    for label, r in REF_ROWS_1P6M:
        _add_ref(label, r)
    _add_row(f"#098 v43_simplex_1p6m step {step} (1-sample)", v1, vo, cav85)
    _add_row(f"#098 v43_simplex_1p6m step {step} (K={k_rerank} rerank)", vk, None, None)
    _add_ref(ORACLE_REF_ROW[0], ORACLE_REF_ROW[1])

    lines += ["", "## 3-Axis Paraphrase Scorecard", ""]
    for mode_label, pm, sc in (
        ("1-sample", v1, eval_payload["scorecard_1sample"]),
        (f"K={k_rerank} reranked", vk, eval_payload["scorecard_k4"]),
    ):
        verdict = "GO" if sc["all_passed"] else "NO-GO"
        lines.append(f"### `{mode_label}` — **{verdict}**")
        lines.append(f"- [{'x' if sc['axis1_rt_zgod_ge_085'] else ' '}] Axis 1a: RT z_god >= 0.85 ({pm['rt_zgod_cos_raw']:.3f} raw / {pm['rt_zgod_cos_wht']:.3f} wht)")
        lines.append(f"- [{'x' if sc['axis1_sem_r1_ge_85'] else ' '}] Axis 1b: Val-1000 Sem R@1 >= 85% ({_fmt_pct(pm['sem_r1'])}, R@5={_fmt_pct(pm['sem_r5'])}, MRR={pm['sem_mrr']:.3f})")
        lines.append(f"- [{'x' if sc['axis1_role_swap_disc_ge_80'] else ' '}] Axis 1c: Role-Swap SemDiscAcc ({_fmt_pct(rs['sem_disc_acc'])}, margin={rs['sem_disc_margin']:+.4f})")
        lines.append(f"- [{'x' if sc['axis2_non_stutter_ge_98'] else ' '}] Axis 2: NonStut >= 98% (target >=99%: {'PASS' if sc['axis2_non_stutter_ge_99'] else 'MISS'}, actual={_fmt_pct(pm['non_stutter'])})")
        lines.append(f"- [{'x' if sc['axis3_entity_recall_ge_50'] else ' '}] Axis 3: EntityRecall ({_fmt_pct(pm['entity_recall'])} micro / {_fmt_pct(pm['entity_recall_macro'])} macro)")
        lines.append(
            f"- Diagnostics: LenMAE={pm['len_mae']:.2f}, MeanBeats={pm.get('mean_beats', 0.0):.2f}, "
            f"Rev/Beat={pm.get('mean_revisions_per_beat', 0.0):.2f}, UTF-8 Repairs={int(pm.get('n_utf8_repairs', 0))}, "
            f"Mean p_copy={pm.get('mean_p_copy', 0.0):.3f}"
        )

    lines += [
        "", "## Role-Swap Reconstruction (5 Pairs / 10 Sentences)", "",
        "| Pair Order Acc | Sent Order Acc | SemDiscAcc | SemDiscMargin | CharAcc | BigramF1 | Rev/Beat | UTF-8 Repairs |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {_fmt_pct(rs['pair_order_acc'])} | {_fmt_pct(rs['sent_order_acc'])} | {_fmt_pct(rs['sem_disc_acc'])} | "
        f"{float(rs['sem_disc_margin']):+.4f} | {_fmt_pct(rs['char_acc'])} | {_fmt_f3(rs['bigram_f1'])} | "
        f"{float(rs.get('mean_revisions_per_beat', 0.0)):.2f} | {int(rs.get('n_utf8_repairs', 0))} |",
        "", "## Cavity Perturbation Sweep (200 Unseen Val)", "",
        "| alpha | CharAcc | BigramF1 | OrderRet | RT z_god raw | Sem R@1 | EntityRecall | NonStut | Rev/Beat | UTF-8 Repairs |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sweep:
        lines.append(
            f"| {row['alpha']:.2f} | {_fmt_pct(row['char_acc'])} | {_fmt_f3(row['bigram_f1'])} | "
            f"{_fmt_f3(row['order_retention'])} | {row['rt_zgod_cos_raw']:.3f} | {_fmt_pct(row['sem_r1'])} | "
            f"{_fmt_pct(row['entity_recall'])} | {_fmt_pct(row['non_stutter'])} | "
            f"{float(row.get('mean_revisions_per_beat', 0.0)):.2f} | {int(row.get('n_utf8_repairs', 0))} |"
        )

    lines += ["", "## Side-by-Side Unseen Val Examples (12)", ""]
    for idx, bucket in _select_side_by_side_examples(val_cache["recs"], val_cache["target_len"].tolist(), k=12):
        gt = val_cache["target_texts"][idx].replace("\n", " ")
        g1 = gens_1sample[idx].replace("\n", " ") if idx < len(gens_1sample) else ""
        gk = gens_k4[idx].replace("\n", " ") if idx < len(gens_k4) else ""
        lines.append(f"- **[{bucket} #{idx}]** GT (`len={len(gt)}`): `{gt}`")
        lines.append(f"  - `1-sample`: `{g1}`")
        lines.append(f"  - `K={k_rerank} reranked`: `{gk}`")
    lines.append("")
    return "\n".join(lines)


@torch.no_grad()
def run_milestone_eval(
    step: int,
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    sampler: OmniOnlineBeatSampler,
    elapsed_s: float,
    device: torch.device,
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Run full mid-run / final eval suite and atomically write eval_step_{step:06d}.json/.md."""
    common = dict(
        model=model, length_predictor=length_predictor, encoder=encoder, tokenizer=tokenizer,
        cache=val_cache, stats=stats,
        target_chunk_tokens=args.target_chunk_tokens, max_chunk_tokens=args.max_chunk_tokens,
        max_canvas_len=args.max_canvas_len, canvas_margin=args.canvas_margin,
        max_target_len=args.max_target_len, max_ctx_len=args.max_ctx_len,
        max_active_len=args.max_active_len, batch_size=args.batch_size,
        num_rounds=args.num_rounds, ode_steps_per_round=args.ode_steps_per_round,
        warm_start_t=float(args.warm_start_t), device=device,
        use_utf8_viterbi=True, revision_enabled=True, use_macro=True, seed=args.seed,
    )
    val_1sample = evaluate_simplex_1p6m_multibeat(**common, k_candidates=1, use_true_len=False)
    val_k4 = evaluate_simplex_1p6m_multibeat(**common, k_candidates=max(1, int(args.k_rerank)), use_true_len=False)
    val_oracle = evaluate_simplex_1p6m_multibeat(**common, k_candidates=1, use_true_len=True)
    role_swap = evaluate_role_swap_1p6m(model, length_predictor, encoder, tokenizer, stats, args, device)
    cavity_sweep = evaluate_cavity_sweep_1p6m(model, length_predictor, encoder, tokenizer, val_cache, stats, args, device)

    gens_1 = list(val_1sample["gen_texts"])
    gens_k = list(val_k4["gen_texts"])
    payload: Dict[str, Any] = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "k_rerank": int(args.k_rerank),
        "dedup_removed": int(sampler.dedup_removed),
        "dedup_removed_omni_jsonl": int(sampler.dedup_removed_omni_jsonl),
        "dedup_removed_parquet": int(sampler.dedup_removed_parquet),
        "dedup_removed_50k": int(sampler.dedup_removed_50k),
        "val_1sample": _strip_gen_texts(val_1sample),
        "val_k4": _strip_gen_texts(val_k4),
        "val_oracle": _strip_gen_texts(val_oracle),
        "role_swap": role_swap,
        "cavity_sweep": cavity_sweep,
        "scorecard_1sample": evaluate_v4_scorecard(val_1sample, role_swap),
        "scorecard_k4": evaluate_v4_scorecard(val_k4, role_swap),
    }

    eval_json_path = os.path.join(args.out_dir, f"eval_step_{step:06d}.json")
    eval_md_path = os.path.join(args.out_dir, f"eval_step_{step:06d}.md")
    _atomic_write_json(eval_json_path, payload)
    md_text = format_markdown_report_1p6m(
        payload, val_cache, gens_1, gens_k,
        title="Phase 4 v4.3-1.6M Mid-Run Milestone Evaluation (#098)",
    )
    _atomic_write_text(eval_md_path, md_text)
    print(
        f"[EVAL step {step}] 1-sample: CharAcc={_fmt_pct(val_1sample['char_acc'])} RT={val_1sample['rt_zgod_cos_raw']:.3f} "
        f"SemR@1={_fmt_pct(val_1sample['sem_r1'])} NonStut={_fmt_pct(val_1sample['non_stutter'])} "
        f"UTF8Rep={val_1sample['n_utf8_repairs']} | K={args.k_rerank}: CharAcc={_fmt_pct(val_k4['char_acc'])} "
        f"RT={val_k4['rt_zgod_cos_raw']:.3f} SemR@1={_fmt_pct(val_k4['sem_r1'])}",
        flush=True,
    )
    return payload, gens_1, gens_k


def train_simplex_1p6m(
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    sampler: OmniOnlineBeatSampler,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    macro_dropout: float = 0.20,
) -> Dict[str, Any]:
    """Train SimplexFlowBrocaV43 with grad_accum, warmup-cosine LR, atomic resume & mid-run evals."""
    pad_id = int(tokenizer.pad_token_id)
    grad_accum = max(1, int(args.grad_accum))
    params = list(model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(
        params, lr=float(args.lr), weight_decay=1e-2, betas=(0.9, 0.98), eps=1e-6
    )
    amp_ctx, _ = get_amp_context(device)
    py_rng = random.Random(int(args.seed))

    resume_path = os.path.join(args.out_dir, "resume_v43_1p6m.pt")
    start_step = 0
    history: List[Dict[str, float]] = []
    eval_milestones: List[Dict[str, Any]] = []
    elapsed_prior_s = 0.0

    if os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        length_predictor.load_state_dict(ckpt["length_predictor_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        history = list(ckpt.get("history", []))
        eval_milestones = list(ckpt.get("eval_milestones", []))
        elapsed_prior_s = float(ckpt.get("elapsed_s", 0.0))
        if "g_mean" in ckpt and "g_std" in ckpt:
            stats["g_mean"] = ckpt["g_mean"].detach().cpu().float()
            stats["g_std"] = ckpt["g_std"].detach().cpu().float().clamp(min=1e-5)
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict):
            if "py_rng_state" in rng_state:
                py_rng.setstate(rng_state["py_rng_state"])
            if rng_state.get("device_type") == device.type:
                if "cpu_rng_state" in rng_state:
                    torch.set_rng_state(rng_state["cpu_rng_state"].cpu().to(torch.uint8))
                if device.type == "cuda" and "cuda_rng_state" in rng_state and torch.cuda.is_available():
                    torch.cuda.set_rng_state(rng_state["cuda_rng_state"].cpu().to(torch.uint8), device)
        print(f"[RESUME] Loaded v43_simplex_1p6m from step {start_step}/{args.steps}", flush=True)

    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    model.train()
    length_predictor.train()

    last_eval_payload: Optional[Dict[str, Any]] = None
    last_gens_1: List[str] = []
    last_gens_k: List[str] = []
    t0 = time.perf_counter()

    for step in range(start_step + 1, int(args.steps) + 1):
        cur_lr = _warmup_cosine_lr(step - 1, int(args.steps), float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        acc_metrics: Dict[str, float] = {}
        for _ in range(grad_accum):
            raw_batch = sampler.sample_batch(int(args.batch_size), py_rng)
            enc_batch = encode_online_batch(encoder, raw_batch, pad_id, device)
            z_chunk_raw = enc_batch["z_chunk_raw"]
            z_chunk_clean_wht = (z_chunk_raw - g_mean) / g_std
            if float(args.cavity_aug_prob) > 0.0:
                z_aug_raw, _ = apply_pure_zgod_cavity_augmentation(z_chunk_raw, float(args.cavity_aug_prob), 0.85, 1.00)
                z_chunk_aug_wht = (z_aug_raw - g_mean) / g_std
            else:
                z_chunk_aug_wht = z_chunk_clean_wht

            z_macro_wht = (enc_batch["z_macro_raw"] - g_mean) / g_std
            has_macro = (torch.rand(int(args.batch_size), device=device) > float(macro_dropout)).float()

            with amp_ctx:
                loss, metrics = model.compute_loss(
                    target_ids=enc_batch["tgt_ids"], valid_len=enc_batch["tgt_len"],
                    z_chunk_wht=z_chunk_aug_wht, z_macro_wht=z_macro_wht, has_macro=has_macro,
                    beat_idx=enc_batch["beat_idx"], ctx_tokens=enc_batch["ctx_tokens"],
                    ctx_mask=enc_batch["ctx_mask"], a_tokens=enc_batch["a_tokens"],
                    a_ids=enc_batch["a_ids"], a_mask=enc_batch["a_mask"],
                    length_predictor=length_predictor, full_mask_prob=0.30,
                    locked_corrupt_prob=float(args.locked_corrupt_prob),
                    canvas_margin=int(args.canvas_margin), max_canvas_len=int(args.max_canvas_len),
                    pad_token_id=pad_id, z_chunk_clean_wht=z_chunk_clean_wht,
                    stutter_weight=float(args.stutter_weight),
                    l_ref_jitter_prob=float(args.l_ref_jitter_prob),
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss at step {step}: {float(loss.detach().item())}")
            (loss / float(grad_accum)).backward()
            for mk, mv in metrics.items():
                acc_metrics[mk] = acc_metrics.get(mk, 0.0) + float(mv) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step == 100 or step % 500 == 0 or step == int(args.steps):
            _sync_if_cuda(device)
            elapsed_now = elapsed_prior_s + float(time.perf_counter() - t0)
            row = {"step": float(step), "lr": float(cur_lr), "elapsed_s": elapsed_now}
            row.update(acc_metrics)
            history.append(row)
            print(
                f"[v43_1p6m] step {step}/{args.steps} | loss={row['loss_total']:.4f} "
                f"ce_v={row['loss_ce_valid']:.4f} ce_t={row['loss_ce_tail']:.4f} "
                f"len={row['loss_len']:.4f} stut={row['loss_stutter']:.4f} ptr={row['loss_ptr']:.4f} "
                f"p_copy={row['mean_p_copy']:.3f} lr={cur_lr:.2e} ({elapsed_now:.1f}s)",
                flush=True,
            )

        first_ev = int(getattr(args, "first_eval_step", 0))
        eval_ev = int(args.eval_every)
        if (first_ev > 0 and step == first_ev) or (eval_ev > 0 and (step % eval_ev == 0)):
            elapsed_now = elapsed_prior_s + float(time.perf_counter() - t0)
            ev_payload, g1, gk = run_milestone_eval(
                step, model, length_predictor, encoder, tokenizer, val_cache, stats, args, sampler, elapsed_now, device
            )
            eval_milestones.append(ev_payload)
            last_eval_payload, last_gens_1, last_gens_k = ev_payload, g1, gk
            model.train()
            length_predictor.train()

        if int(args.save_every) > 0 and (step % int(args.save_every) == 0):
            _save_resume_ckpt(
                resume_path, step, int(args.steps), model, length_predictor, optimizer,
                history, eval_milestones, elapsed_prior_s + float(time.perf_counter() - t0),
                stats, py_rng, device,
            )

    total_elapsed = elapsed_prior_s + float(time.perf_counter() - t0)
    if last_eval_payload is None or int(last_eval_payload.get("step", -1)) != int(args.steps):
        last_eval_payload, last_gens_1, last_gens_k = run_milestone_eval(
            int(args.steps), model, length_predictor, encoder, tokenizer, val_cache, stats, args, sampler, total_elapsed, device
        )
        eval_milestones.append(last_eval_payload)

    model.eval()
    length_predictor.eval()
    return {
        "history": history,
        "eval_milestones": eval_milestones,
        "final_eval": last_eval_payload,
        "final_gens_1sample": last_gens_1,
        "final_gens_k4": last_gens_k,
        "train_seconds": total_elapsed,
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = CharTokenizer()
    pad_id = int(tokenizer.pad_token_id)
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder: HolographicCharEncoderV3CUDA = p1_bundle["encoder"]

    sampler = OmniOnlineBeatSampler(
        tokenizer=tokenizer,
        parquet_path=args.parquet_path,
        val_corpus_path=args.val_corpus_path,
        target_chunk_tokens=args.target_chunk_tokens,
        max_chunk_tokens=args.max_chunk_tokens,
        max_target_len=args.max_target_len,
        max_ctx_len=args.max_ctx_len,
        max_active_len=args.max_active_len,
        max_train_rows=args.max_train_rows,
        seed=args.seed,
        mix_50k_prob=args.mix_50k_prob,
        omni_jsonl_path=args.omni_jsonl_path,
    )
    print(
        f"[DATA] omni_jsonl={len(sampler.omni_jsonl_pairs)} | "
        f"omni_parquet={len(sampler.valid_omni_indices)} (col={sampler.parquet_col or 'none'}) | "
        f"train_50k={len(sampler.train_50k_pairs)} | val={len(sampler.val_recs)} | "
        f"dedup_removed={sampler.dedup_removed} (omni_jsonl={sampler.dedup_removed_omni_jsonl}, "
        f"parquet={sampler.dedup_removed_parquet}, 50k={sampler.dedup_removed_50k})",
        flush=True,
    )

    stats = compute_or_load_whitening_stats(
        sampler=sampler, encoder=encoder, pad_id=pad_id, out_dir=args.out_dir,
        stats_samples=args.stats_samples, batch_size=args.batch_size, device=device, seed=args.seed,
    )
    val_cache = build_full_sentence_cache(
        sampler.val_recs, encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    model, length_predictor = build_simplex_1p6m_models(
        encoder=encoder, tok_emb_unit=p1_bundle["tok_emb_unit"],
        d_flow=args.d_flow, n_layers=args.n_layers, n_heads=args.n_heads, device=device,
        stabilize_bf16=bool(args.stabilize_bf16),
    )

    tr_res = train_simplex_1p6m(
        model=model, length_predictor=length_predictor, encoder=encoder, tokenizer=tokenizer,
        sampler=sampler, val_cache=val_cache, stats=stats, args=args, device=device,
    )
    final_eval = tr_res["final_eval"]
    sf_path, cfg_path = export_safetensors_production(
        out_dir=args.out_dir, model=model, length_predictor=length_predictor,
        stats=stats, args=args, dedup_removed=sampler.dedup_removed, final_eval=final_eval,
    )

    report: Dict[str, Any] = {
        "task": "train_phase4_v43_simplex_1p6m_098",
        "uses_h_perp_slots": False,
        "device": str(device),
        "val_corpus_source": sampler.val_corpus_source,
        "omni_jsonl_path": args.omni_jsonl_path,
        "parquet_path": args.parquet_path,
        "parquet_col": sampler.parquet_col,
        "n_omni_jsonl": len(sampler.omni_jsonl_pairs),
        "n_omni_valid": len(sampler.valid_omni_indices),
        "n_train_50k": len(sampler.train_50k_pairs),
        "n_val": len(sampler.val_recs),
        "dedup_removed": int(sampler.dedup_removed),
        "dedup_removed_omni_jsonl": int(sampler.dedup_removed_omni_jsonl),
        "dedup_removed_parquet": int(sampler.dedup_removed_parquet),
        "dedup_removed_50k": int(sampler.dedup_removed_50k),
        "args": vars(args),
        "train_seconds": float(tr_res["train_seconds"]),
        "history": tr_res["history"],
        "eval_milestones": tr_res["eval_milestones"],
        "final_eval": final_eval,
        "safetensors_path": sf_path,
        "config_path": cfg_path,
    }
    report_json_path = os.path.join(args.out_dir, "phase4_v43_1p6m_report.json")
    report_md_path = os.path.join(args.out_dir, "phase4_v43_1p6m_report.md")
    _atomic_write_json(report_json_path, report)
    report_md = format_markdown_report_1p6m(
        final_eval, val_cache, tr_res["final_gens_1sample"], tr_res["final_gens_k4"],
        title="Phase 4 v4.3-1.6M Continuous Simplex Flow Final Report (#098)",
    )
    _atomic_write_text(report_md_path, report_md)
    print(f"[DONE] Report: {report_json_path}, {report_md_path} | Weights: {sf_path}, {cfg_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
