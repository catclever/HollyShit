#!/usr/bin/env python3
"""Phase 5 v5-1.6M Production Trainer for Pure-z_god Bicameral Right Brain (#101).

Trains `Phase5V5RightBrain` (`DualRateMambaPlannerV5`: slow-clock sentence macro stream +
fast-clock micro-beat stream + 8-D Macro-Coverage Semantic Fuel Gauge + Arm 3
`ModeQuerySubspaceGeodesicHeadV5` + `AntiStagnationInfoNCELossV5` + position-invariant
`KnowledgeSelectorV5`) coupled to frozen Phase 1 v3 (`HolographicCharEncoderV3CUDA`) and
frozen `#098` Phase 4 v4.3-1.6M (`SimplexFlowBrocaV43`) on 1.55M grounded 8-domain
`omni_knowledge_corpus.jsonl` + 20% deduplicated `corpus_planb_50k.jsonl`:

  - Strict exact + sentence-level Val-1000 deduplication
  - Lossless hierarchical sentence (`S=1..4`) & micro-beat (`1..8` beats `<=12` tokens)
    decomposition with true `turn_ends_at_last_sent` supervision on sliding windows
  - Graveyard `#039` pure-prompt `FrozenKnowledgePool` (`head_keep + tail_keep`, zero
    assistant self-history tokens even when `s_start > 0`)
  - Flattened valid-only BF16 online Phase 1 v3 encoding
  - Exact `#098` Left-Brain `g_mean / g_std` coordinate lock + CPU `float64` QR-orthonormalized
    `Principal-128` subspace basis (`principal_basis_v5.pt`)
  - Warmup-cosine LR, gradient accumulation, atomic 500-step rolling resume, milestone
    latent + real bicameral closed-loop evaluations (`10k, 25k, 50k, 75k, 100k`), and
    unified `.safetensors` + `_config.json` production export.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evals.verify_phase4_v3_cplus_50k import (
    _fmt_f3,
    _fmt_pct,
    encode_raw_char_ids,
    pack_id_sequences,
)
from evals.verify_phase4_v3_holographic_50k import (
    _sync_if_cuda,
    char_bigram_f1,
    get_amp_context,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    resolve_device,
    set_seed,
)
from evals.verify_phase4_v4_anchor_50k import (
    _move_state_to_cpu,
    compute_context_entity_recall,
    extract_shared_context_entities,
)
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v43_utf8_utils import split_into_micro_chunks_by_tokens
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    DualRateMambaPlannerV5,
    FrozenKnowledgePool,
    Phase5V5RightBrain,
    PureZGodWhitenerV5,
    export_phase5_v5_safetensors,
    load_frozen_simplex_broca_v43,
)
from training.core.char_tokenizer import CharTokenizer

_TURN_PRIMARY_DELIMS = set("。！？!?\n；;")
_TURN_SECONDARY_DELIMS = set("，,：:、 ")
_TURN_CLOSING_CHARS = set("”\"’')）】]』》")
_FAST_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?\r\n；;]+")


# ---------------------------------------------------------------------------
# 1. CLI Argument Parser & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 5 v5-1.6M Pure-z_god Bicameral Right-Brain Production Trainer (#101)"
    )
    p.add_argument("--p1_ckpt", type=str, required=True)
    p.add_argument("--p4_ckpt", type=str, required=True)
    p.add_argument("--omni_jsonl_path", type=str, default=None)
    p.add_argument("--val_corpus_path", type=str, default=None)
    p.add_argument("--mix_50k_prob", type=float, default=0.20)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--min_lr", type=float, default=1.5e-5)
    p.add_argument("--warmup_steps", type=int, default=2500)
    p.add_argument("--d_mamba", type=int, default=768)
    p.add_argument("--cond_dim", type=int, default=768)
    p.add_argument("--principal_rank", type=int, default=128)
    p.add_argument("--num_modes", type=int, default=4)
    p.add_argument("--num_macro_layers", type=int, default=4)
    p.add_argument("--num_micro_layers", type=int, default=4)
    p.add_argument("--num_flow_layers", type=int, default=4)
    p.add_argument("--train_ode_steps", type=int, default=4)
    p.add_argument("--max_sentences", type=int, default=4)
    p.add_argument("--max_beats_per_sent", type=int, default=8)
    p.add_argument("--max_kb_spans", type=int, default=12)
    p.add_argument("--kb_span_tokens", type=int, default=16)
    p.add_argument("--target_chunk_tokens", type=int, default=10)
    p.add_argument("--max_chunk_tokens", type=int, default=12)
    p.add_argument("--max_sent_chars", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=96)
    p.add_argument("--max_active_len", type=int, default=192)
    p.add_argument("--scheduled_cavity_rollout_prob", type=float, default=0.30)
    p.add_argument("--principal_stats_samples", type=int, default=16384)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--first_eval_step", type=int, default=10000)
    p.add_argument("--eval_every", type=int, default=25000)
    p.add_argument("--eval_val_chains", type=int, default=256)
    p.add_argument("--eval_closed_loop_prompts", type=int, default=48)
    p.add_argument("--k_simplex_rerank", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="checkpoints/phase5_v5_right_brain_1p6m")
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--prefetch_workers", type=int, default=2)
    p.add_argument("--prefetch_batches", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


def _warmup_cosine_lr(
    step_idx: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup `0 -> base_lr` over `warmup_steps`, then cosine decay `base_lr -> min_lr`."""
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


def _hash_token_span(ids: Sequence[int]) -> int:
    mod = (1 << 61) - 1
    h = 1469598103934665603 % mod
    for tok in ids:
        h = ((h * 1099511628211) + int(tok) + 1) % mod
    return int(h)


# ---------------------------------------------------------------------------
# 2. Lossless Hierarchical Sentence/Beat Decomposition & Grounded Sampler
# ---------------------------------------------------------------------------


def _split_long_target_into_turns(target: str, max_target_len: int = 88) -> List[str]:
    """Losslessly split a segment `> max_target_len` into sequential clauses in `[4, max_target_len]`."""
    txt = target or ""
    max_l = max(8, int(max_target_len))
    n = len(txt)
    if n < 4:
        return [txt] if txt.strip() else []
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


def _split_primary_sentences_preserving_text(text: str, max_sent_chars: int = 88) -> List[str]:
    """Split text on primary sentence delimiters while keeping closing quotes & code indentation intact."""
    s = text or ""
    if not s.strip():
        return []
    n = len(s)
    raw_sents: List[str] = []
    start = 0
    i = 0
    while i < n:
        if s[i] in _TURN_PRIMARY_DELIMS:
            end = i + 1
            if s[i] != "\n":
                while end < n and s[end] in _TURN_CLOSING_CHARS:
                    end += 1
            seg = s[start:end]
            if seg.strip():
                raw_sents.append(seg)
            start = end
            i = end
        else:
            i += 1
    if start < n:
        tail = s[start:]
        if tail.strip():
            raw_sents.append(tail)
    if not raw_sents:
        return []

    # Merge tiny (<4 non-space char) fragments into neighboring sentences when within max_sent_chars
    merged: List[str] = []
    idx = 0
    while idx < len(raw_sents):
        seg = raw_sents[idx]
        if len(seg.strip()) < 4:
            if merged and (len(merged[-1]) + len(seg)) <= int(max_sent_chars):
                merged[-1] = merged[-1] + seg
                idx += 1
                continue
            if (idx + 1) < len(raw_sents) and (len(seg) + len(raw_sents[idx + 1])) <= int(max_sent_chars):
                raw_sents[idx + 1] = seg + raw_sents[idx + 1]
                idx += 1
                continue
        merged.append(seg)
        idx += 1
    return merged


def decompose_target_into_macro_and_beats(
    raw_tgt: str,
    tokenizer: Any,
    max_sent_chars: int = 88,
    max_beats_per_sent: int = 8,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
) -> List[Tuple[str, List[str]]]:
    """Losslessly decompose `raw_tgt` into `[(macro_sent, [beat_0, ...]), ...]` with `1..max_beats_per_sent` beats."""
    primary_sents = _split_primary_sentences_preserving_text(raw_tgt, max_sent_chars=max_sent_chars)
    if not primary_sents:
        return []

    max_c = max(8, int(max_sent_chars))
    m_cap = max(1, int(max_beats_per_sent))
    macro_candidates: List[str] = []
    for p_seg in primary_sents:
        if len(p_seg) > max_c:
            sub_turns = _split_long_target_into_turns(p_seg, max_target_len=max_c)
            macro_candidates.extend(sub_turns if sub_turns else [p_seg])
        else:
            macro_candidates.append(p_seg)

    out: List[Tuple[str, List[str]]] = []
    for m_seg in macro_candidates:
        if not m_seg or not m_seg.strip():
            continue
        cks = split_into_micro_chunks_by_tokens(
            m_seg,
            tokenizer,
            target_chunk_tokens=int(target_chunk_tokens),
            max_chunk_tokens=int(max_chunk_tokens),
        )
        cks = [ck for ck in cks if ck]
        if not cks:
            continue
        if len(cks) <= m_cap:
            out.append(("".join(cks), cks))
        else:
            for j in range(0, len(cks), m_cap):
                sub_cks = cks[j : j + m_cap]
                if sub_cks:
                    out.append(("".join(sub_cks), sub_cks))
    return out


def _char_token_len(ch: str, vocab: Optional[Dict[str, int]], tokenizer: Any) -> int:
    if vocab is not None:
        return 1 if ch in vocab else len(ch.encode("utf-8"))
    return max(1, len(tokenizer.encode(ch, add_special_tokens=False)))


def _extract_pure_prompt_kb_spans(
    prompt: str,
    tokenizer: Any,
    max_active_len: int = 192,
    max_kb_spans: int = 12,
    kb_span_tokens: int = 16,
) -> List[List[int]]:
    """Build `<= max_kb_spans` token spans strictly from `prompt` (`head_keep + tail_keep`, Graveyard `#039`)."""
    p_txt = prompt or ""
    if not p_txt:
        return []

    max_act = max(1, int(max_active_len))
    k_max = max(1, int(max_kb_spans))
    l_max = max(1, int(kb_span_tokens))
    target_l = min(12, l_max)
    vocab = getattr(tokenizer, "vocab", None)
    if not isinstance(vocab, dict):
        vocab = None

    char_lens = [_char_token_len(ch, vocab, tokenizer) for ch in p_txt]
    tot_toks = sum(char_lens)

    def _chunk_text_to_id_spans(txt_part: str) -> List[List[int]]:
        if not txt_part:
            return []
        cks = split_into_micro_chunks_by_tokens(
            txt_part,
            tokenizer,
            target_chunk_tokens=target_l,
            max_chunk_tokens=l_max,
        )
        spans: List[List[int]] = []
        for ck in cks:
            ids = [int(t) for t in tokenizer.encode(ck, add_special_tokens=False)[:l_max]]
            if ids:
                spans.append(ids)
        return spans

    if tot_toks <= max_act:
        all_spans = _chunk_text_to_id_spans(p_txt)
        if len(all_spans) <= k_max:
            return all_spans
        h_q = max(1, (k_max * 7) // 12)
        t_q = k_max - h_q
        return all_spans[:h_q] + (all_spans[-t_q:] if t_q > 0 else [])

    head_keep = min(112, (max_act * 7) // 12)
    tail_keep = max(0, max_act - head_keep)

    h_acc = 0
    h_end = 0
    for idx, cl in enumerate(char_lens):
        if h_acc + cl > head_keep:
            break
        h_acc += cl
        h_end = idx + 1

    t_acc = 0
    t_start = len(p_txt)
    if tail_keep > 0:
        for idx in range(len(p_txt) - 1, h_end - 1, -1):
            cl = char_lens[idx]
            if t_acc + cl > tail_keep:
                break
            t_acc += cl
            t_start = idx

    head_spans = _chunk_text_to_id_spans(p_txt[:h_end])
    tail_spans = _chunk_text_to_id_spans(p_txt[t_start:]) if t_start < len(p_txt) else []

    if len(head_spans) + len(tail_spans) <= k_max:
        return head_spans + tail_spans

    h_q = min(len(head_spans), max(1, (k_max * 7) // 12))
    t_q = k_max - h_q
    if t_q > len(tail_spans):
        t_q = len(tail_spans)
        h_q = min(len(head_spans), k_max - t_q)
    return head_spans[:h_q] + (tail_spans[-t_q:] if t_q > 0 else [])


class OmniHierarchicalChainSampler:
    """Grounded multi-sentence / multi-beat online sampler with strict Val-1000 deduplication."""

    def __init__(
        self,
        tokenizer: Any,
        omni_jsonl_path: Optional[str] = None,
        val_corpus_path: Optional[str] = None,
        mix_50k_prob: float = 0.20,
        max_sentences: int = 4,
        max_beats_per_sent: int = 8,
        max_kb_spans: int = 12,
        kb_span_tokens: int = 16,
        target_chunk_tokens: int = 10,
        max_chunk_tokens: int = 12,
        max_sent_chars: int = 88,
        max_ctx_len: int = 96,
        max_active_len: int = 192,
        max_train_rows: int = 0,
        seed: int = 42,
    ) -> None:
        self.tokenizer = tokenizer
        self.pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        self.unk_id = int(getattr(tokenizer, "unk_token_id", 0))
        self.mix_50k_prob = float(mix_50k_prob)
        self.max_sentences = max(1, int(max_sentences))
        self.max_beats_per_sent = max(1, int(max_beats_per_sent))
        self.max_kb_spans = max(1, int(max_kb_spans))
        self.kb_span_tokens = max(1, int(kb_span_tokens))
        self.target_chunk_tokens = max(1, int(target_chunk_tokens))
        self.max_chunk_tokens = max(1, int(max_chunk_tokens))
        self.max_sent_chars = max(8, int(max_sent_chars))
        self.max_ctx_len = max(8, int(max_ctx_len))
        self.max_active_len = max(16, int(max_active_len))
        self.max_sent_tokens = max(96, self.max_beats_per_sent * self.max_chunk_tokens)

        splits, self.val_corpus_source = load_corpus_splits(
            corpus_path=val_corpus_path,
            max_train_samples=50000,
            max_val_samples=1000,
            seed=int(seed),
        )
        self.val_recs: List[dict] = list(splits["val"])

        # Strict Val-1000 exclusion set: full stripped target_text + every split clause/sentence (len >= 4)
        self.val_exclude: set[str] = set()
        for r in self.val_recs:
            t_raw = str(r.get("target_text", "") or "")
            t_st = t_raw.strip()
            if t_st:
                self.val_exclude.add(t_st)
            for cl in _FAST_CLAUSE_SPLIT_RE.split(t_raw):
                cl_st = cl.strip()
                if len(cl_st) >= 4:
                    self.val_exclude.add(cl_st)
            for seg in _split_long_target_into_turns(t_raw, self.max_sent_chars):
                seg_st = seg.strip()
                if len(seg_st) >= 4:
                    self.val_exclude.add(seg_st)
            for m_sent, _ in decompose_target_into_macro_and_beats(
                t_raw,
                self.tokenizer,
                max_sent_chars=self.max_sent_chars,
                max_beats_per_sent=self.max_beats_per_sent,
                target_chunk_tokens=self.target_chunk_tokens,
                max_chunk_tokens=self.max_chunk_tokens,
            ):
                ms_st = m_sent.strip()
                if len(ms_st) >= 4:
                    self.val_exclude.add(ms_st)

        self.omni_pairs: List[Tuple[str, str]] = []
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
                    prompt = str(
                        rec.get("prompt", rec.get("ctx_text", rec.get("instruction", ""))) or ""
                    )
                    raw_tgt = str(
                        rec.get(
                            "target",
                            rec.get("target_text", rec.get("output", rec.get("response", ""))),
                        )
                        or ""
                    )
                    if len(raw_tgt.strip()) < 4:
                        continue
                    if self._has_val_leak(raw_tgt):
                        self.dedup_removed_omni_jsonl += 1
                        continue
                    self.omni_pairs.append((prompt, raw_tgt))

        self.train_50k_pairs: List[Tuple[str, str]] = []
        self.train_50k_chained_pairs: List[Tuple[str, str]] = []
        self.dedup_removed_50k: int = 0
        by_dom_50k: Dict[str, List[Tuple[str, str]]] = {}

        train_50k_iter = splits["train"]
        if int(max_train_rows) > 0 and not self.omni_pairs:
            train_50k_iter = train_50k_iter[: int(max_train_rows)]

        for r in train_50k_iter:
            t_txt = str(r.get("target_text", "") or "")
            if len(t_txt.strip()) < 4:
                continue
            if self._has_val_leak(t_txt):
                self.dedup_removed_50k += 1
                continue
            c_txt = str(r.get("ctx_text", "") or "")
            dom = str(r.get("domain", "general") or "general").lower()
            self.train_50k_pairs.append((c_txt, t_txt))
            by_dom_50k.setdefault(dom, []).append((c_txt, t_txt))

        # Build multi-sentence S=2..3 chained pairs strictly intra-50k-train (prompts -> prompts, targets -> targets)
        chain_rng = random.Random(int(seed) + 205)
        for dom_key in sorted(by_dom_50k.keys()):
            dom_items = list(by_dom_50k[dom_key])
            if len(dom_items) < 2:
                continue
            idx = 0
            while idx + 1 < len(dom_items):
                span_n = 2 if (idx + 2 >= len(dom_items) or chain_rng.random() < 0.65) else 3
                group = dom_items[idx : idx + span_n]
                comb_prompt = "\n".join(c.strip() for c, _ in group if c.strip())
                comb_tgt = "\n".join(t.strip() for _, t in group if t.strip())
                if len(comb_tgt) >= 4 and not self._has_val_leak(comb_tgt):
                    self.train_50k_chained_pairs.append((comb_prompt, comb_tgt))
                idx += span_n

        self.dedup_removed: int = self.dedup_removed_omni_jsonl + self.dedup_removed_50k
        if not self.omni_pairs and not self.train_50k_pairs:
            raise ValueError(
                "OmniHierarchicalChainSampler has zero valid training items after filtering/deduplication."
            )

    def _has_val_leak(self, raw_tgt: str) -> bool:
        st = raw_tgt.strip()
        if st in self.val_exclude:
            return True
        for cl in _FAST_CLAUSE_SPLIT_RE.split(raw_tgt):
            cl_st = cl.strip()
            if len(cl_st) >= 4 and cl_st in self.val_exclude:
                return True
        return False

    def _draw_raw_pair(self, gen: random.Random) -> Tuple[str, str]:
        has_omni = len(self.omni_pairs) > 0
        has_50k = len(self.train_50k_pairs) > 0
        use_50k = (has_50k and not has_omni) or (
            has_50k and has_omni and gen.random() < self.mix_50k_prob
        )
        if use_50k:
            if self.train_50k_chained_pairs and gen.random() < 0.35:
                return self.train_50k_chained_pairs[gen.randrange(len(self.train_50k_chained_pairs))]
            return self.train_50k_pairs[gen.randrange(len(self.train_50k_pairs))]
        return self.omni_pairs[gen.randrange(len(self.omni_pairs))]

    def sample_chain_batch(
        self,
        batch_size: int,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        """Sample a batch of multi-sentence (`S=1..max_sentences`) / multi-beat chains as CPU tensors."""
        gen = rng if rng is not None else random.Random(42)
        bsz = max(1, int(batch_size))
        s_max = self.max_sentences
        m_max = self.max_beats_per_sent
        k_kb = self.max_kb_spans
        l_kb = self.kb_span_tokens
        l_ck = self.max_chunk_tokens
        l_sent_cap = self.max_sent_tokens

        ctx_ids = torch.full((bsz, self.max_ctx_len), self.pad_id, dtype=torch.long)
        sent_ids = torch.full((bsz, s_max, l_sent_cap), self.pad_id, dtype=torch.long)
        sent_valid = torch.zeros((bsz, s_max), dtype=torch.bool)
        beat_ids = torch.full((bsz, s_max, m_max, l_ck), self.pad_id, dtype=torch.long)
        beat_tok_mask = torch.zeros((bsz, s_max, m_max, l_ck), dtype=torch.bool)
        beat_valid = torch.zeros((bsz, s_max, m_max), dtype=torch.bool)
        turn_ends_t = torch.ones((bsz,), dtype=torch.bool)

        kb_span_ids = torch.full((bsz, k_kb, l_kb), self.pad_id, dtype=torch.long)
        kb_span_tok_mask = torch.zeros((bsz, k_kb, l_kb), dtype=torch.bool)
        kb_span_valid = torch.zeros((bsz, k_kb), dtype=torch.bool)
        kb_hashes_rows: List[Tuple[int, ...]] = []

        prompts: List[str] = []
        ctx_texts: List[str] = []
        raw_targets: List[str] = []
        window_sentences: List[List[str]] = []
        window_beats: List[List[List[str]]] = []
        s_starts: List[int] = []

        for b in range(bsz):
            prompt = ""
            raw_tgt = ""
            all_sents: List[Tuple[str, List[str]]] = []
            for _ in range(8):
                prompt, raw_tgt = self._draw_raw_pair(gen)
                cand_sents = decompose_target_into_macro_and_beats(
                    raw_tgt,
                    self.tokenizer,
                    max_sent_chars=self.max_sent_chars,
                    max_beats_per_sent=m_max,
                    target_chunk_tokens=self.target_chunk_tokens,
                    max_chunk_tokens=l_ck,
                )
                if not cand_sents:
                    continue
                if any(
                    len(ms.strip()) >= 4 and ms.strip() in self.val_exclude
                    for ms, _ in cand_sents
                ):
                    continue
                all_sents = cand_sents
                break

            if not all_sents:
                # Defensive clean fallback (guaranteed Val-free)
                all_sents = [
                    (ms, bs)
                    for ms, bs in decompose_target_into_macro_and_beats(
                        raw_tgt or "。",
                        self.tokenizer,
                        max_sent_chars=self.max_sent_chars,
                        max_beats_per_sent=m_max,
                        target_chunk_tokens=self.target_chunk_tokens,
                        max_chunk_tokens=l_ck,
                    )
                    if ms.strip() not in self.val_exclude
                ] or [("。", ["。"])]

            n_s = len(all_sents)
            if n_s <= s_max:
                s_start = 0
                window = all_sents
                turn_ends = True
            else:
                if s_max >= 2 and gen.random() < 0.50:
                    k_tail = gen.randint(2, s_max)
                    s_start = n_s - k_tail
                    window = all_sents[s_start:n_s]
                    turn_ends = True
                else:
                    max_early = max(0, n_s - s_max - 1)
                    s_start = gen.randint(0, max_early)
                    window = all_sents[s_start : s_start + s_max]
                    turn_ends = False

            if s_start > 0:
                prior_txt = "".join(s_txt for s_txt, _ in all_sents[:s_start])
                ctx_text = f"{prompt}\n{prior_txt}".strip() if prompt else prior_txt.strip()
            else:
                ctx_text = prompt

            c_seq = encode_raw_char_ids(
                ctx_text, self.tokenizer, max_len=self.max_ctx_len, from_tail=True
            )
            if not c_seq:
                c_seq = [self.unk_id]
            ctx_ids[b, : len(c_seq)] = torch.tensor(c_seq, dtype=torch.long)

            row_sents: List[str] = []
            row_beats: List[List[str]] = []
            for s_i, (m_txt, b_list) in enumerate(window[:s_max]):
                row_sents.append(m_txt)
                row_beats.append(list(b_list[:m_max]))
                s_seq = encode_raw_char_ids(
                    m_txt, self.tokenizer, max_len=l_sent_cap, from_tail=False
                )
                if not s_seq:
                    s_seq = [self.unk_id]
                sent_ids[b, s_i, : len(s_seq)] = torch.tensor(s_seq, dtype=torch.long)
                sent_valid[b, s_i] = True

                for k_i, ck_txt in enumerate(b_list[:m_max]):
                    b_seq = encode_raw_char_ids(
                        ck_txt, self.tokenizer, max_len=l_ck, from_tail=False
                    )
                    if not b_seq:
                        b_seq = [self.unk_id]
                    ln_b = min(len(b_seq), l_ck)
                    beat_ids[b, s_i, k_i, :ln_b] = torch.tensor(b_seq[:ln_b], dtype=torch.long)
                    beat_tok_mask[b, s_i, k_i, :ln_b] = True
                    beat_valid[b, s_i, k_i] = True

            turn_ends_t[b] = bool(turn_ends)

            # CRITICAL Graveyard #039 Invariant: KB spans come EXCLUSIVELY from `prompt`,
            # NEVER from `ctx_text` / `all_sents[:s_start]` / `raw_tgt`!
            p_spans = _extract_pure_prompt_kb_spans(
                prompt,
                self.tokenizer,
                max_active_len=self.max_active_len,
                max_kb_spans=k_kb,
                kb_span_tokens=l_kb,
            )
            row_h: List[int] = []
            for sp_i in range(k_kb):
                if sp_i < len(p_spans) and p_spans[sp_i]:
                    sp_seq = p_spans[sp_i][:l_kb]
                    ln_sp = len(sp_seq)
                    kb_span_ids[b, sp_i, :ln_sp] = torch.tensor(sp_seq, dtype=torch.long)
                    kb_span_tok_mask[b, sp_i, :ln_sp] = True
                    kb_span_valid[b, sp_i] = True
                    row_h.append(_hash_token_span(sp_seq))
                else:
                    row_h.append(_hash_token_span(()))
            kb_hashes_rows.append(tuple(row_h))

            prompts.append(prompt)
            ctx_texts.append(ctx_text)
            raw_targets.append(raw_tgt)
            window_sentences.append(row_sents)
            window_beats.append(row_beats)
            s_starts.append(int(s_start))

        return {
            "ctx_ids": ctx_ids,
            "sent_ids": sent_ids,
            "sent_valid": sent_valid,
            "beat_ids": beat_ids,
            "beat_tok_mask": beat_tok_mask,
            "beat_valid": beat_valid,
            "turn_ends_at_last_sent": turn_ends_t,
            "kb_span_ids": kb_span_ids,
            "kb_span_tok_mask": kb_span_tok_mask,
            "kb_span_valid": kb_span_valid,
            "kb_span_hashes": tuple(kb_hashes_rows),
            "prompts": prompts,
            "ctx_texts": ctx_texts,
            "raw_targets": raw_targets,
            "window_sentences": window_sentences,
            "window_beats": window_beats,
            "s_starts": s_starts,
        }


class BatchPrefetcher:
    """Deterministic FIFO background CPU prefetcher for `OmniHierarchicalChainSampler` (#103).

    # Bug Fix / Deterministic Resume-Safe CPU Prefetching (#103):
    # (1) Problem: Synchronous `sampler.sample_chain_batch(...)` on the main thread stalled
    #     the GPU between micro-batches during regex/UTF-8 clause splitting and KB hashing,
    #     while naive multithreaded prefetching corrupts RNG resume state by advancing `py_rng`
    #     ahead of the last consumed training step.
    # (2) Resolution: Pre-draw `child_seed = py_rng.getrandbits(64)` and snapshot
    #     `snap_state = py_rng.getstate()` strictly in FIFO order on the main thread,
    #     dispatch `(sampler.sample_chain_batch, batch_size, random.Random(child_seed))`
    #     to `ThreadPoolExecutor`, and return `(batch_dict, consumed_py_rng_state)` from
    #     `next_batch()` so rolling resume checkpoints persist the exact consumed RNG state.
    # (3) Caveat: Always restore `py_rng.setstate(...)` BEFORE constructing `BatchPrefetcher`
    #     on resume, and ensure `close()` runs in a `try...finally` / `with` block.
    """

    def __init__(
        self,
        sampler: Any,
        batch_size: int,
        py_rng: random.Random,
        num_workers: int = 2,
        prefetch_batches: int = 4,
    ) -> None:
        self.sampler = sampler
        self.batch_size = max(1, int(batch_size))
        self.py_rng = py_rng
        self.num_workers = max(0, int(num_workers))
        self.prefetch_batches = max(1, int(prefetch_batches))
        self._closed = False
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=self.num_workers,
                thread_name_prefix="p5v5_prefetch",
            )
            if self.num_workers > 0
            else None
        )
        self._queue: deque[Tuple[Future, Any]] = deque()
        if self._executor is not None:
            for _ in range(self.prefetch_batches):
                self._enqueue_one()

    def _enqueue_one(self) -> None:
        if self._closed or self._executor is None:
            return
        child_seed = self.py_rng.getrandbits(64)
        snap_state = self.py_rng.getstate()
        child_rng = random.Random(child_seed)
        fut = self._executor.submit(
            self.sampler.sample_chain_batch, self.batch_size, child_rng
        )
        self._queue.append((fut, snap_state))

    def next_batch(self) -> Tuple[Dict[str, Any], Any]:
        if self._closed:
            raise RuntimeError("Cannot call next_batch() on a closed BatchPrefetcher.")
        if self._executor is None:
            child_seed = self.py_rng.getrandbits(64)
            snap_state = self.py_rng.getstate()
            batch = self.sampler.sample_chain_batch(
                self.batch_size, random.Random(child_seed)
            )
            return batch, snap_state

        if not self._queue:
            self._enqueue_one()
        fut, snap_state = self._queue.popleft()
        self._enqueue_one()
        batch = fut.result()
        return batch, snap_state

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while self._queue:
            fut, _ = self._queue.popleft()
            fut.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> "BatchPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 3. Flattened Valid-Only BF16 Online P1 v3 Encoding & Whitener Calibration
# ---------------------------------------------------------------------------


@torch.no_grad()
def _encode_flat_ids_zgod(
    encoder: Any,
    flat_ids: torch.Tensor,
    pad_id: int,
    device: torch.device,
    chunk_size: int = 512,
) -> torch.Tensor:
    # Bug Fix / Length-Sorted & Trailing-Pad-Trimmed Frozen P1 v3 Encoding (#103):
    # (1) Problem: Encoding `sent_ids` (`L=96`) and `ctx_ids` (`L=96`) in unsorted 256-row chunks
    #     without trimming trailing `<PAD>` columns wasted ~70% of 6-layer 1024-D RoPE Transformer
    #     attention/FFN FLOPs on pure padding tokens.
    # (2) Resolution: Increase `chunk_size` to `512`, compute each row's last non-pad column index
    #     (safely preserving any internal pad tokens before the last valid token), length-sort rows
    #     when `n > 32`, slice each chunk down to `max(1, chunk_max_valid_col)` before moving to
    #     `device` and calling `encoder.encode_dual`, then unsort back to original row order.
    # (3) Caveat: `HolographicCharEncoderV3CUDA` masks `<PAD>` tokens in RoPE attention and slot
    #     pooling, so trimming trailing pure-pad columns is mathematically lossless (`diff < 1e-5`).
    n = int(flat_ids.size(0))
    d_z = int(encoder.z_dim)
    if n == 0:
        return torch.zeros((0, d_z), device=device, dtype=torch.float32)

    seq_cap = int(flat_ids.size(1))
    c_size = max(1, int(chunk_size))
    pad_val = int(pad_id)
    amp_ctx, _ = get_amp_context(device)

    if seq_cap <= 1:
        out_z = torch.empty((n, d_z), device=device, dtype=torch.float32)
        for st in range(0, n, c_size):
            ed = min(st + c_size, n)
            sub_ids = flat_ids[st:ed].to(device=device, dtype=torch.long, non_blocking=True)
            sub_mask = (sub_ids != pad_val).float()
            with amp_ctx:
                z = encoder.encode_dual(sub_ids, attention_mask=sub_mask, return_hidden=False)[
                    "z_god"
                ]
            out_z[st:ed] = z.float()
        return out_z

    non_pad = flat_ids != pad_val
    col_idx = torch.arange(1, seq_cap + 1, device=flat_ids.device, dtype=torch.long).unsqueeze(0)
    row_eff_len = torch.where(non_pad, col_idx, torch.ones_like(col_idx)).max(dim=1).values
    row_eff_cpu = row_eff_len if row_eff_len.device.type == "cpu" else row_eff_len.cpu()

    if n > 32:
        order_cpu = torch.argsort(row_eff_cpu)
        sorted_lens_cpu = row_eff_cpu[order_cpu]
        order_src = order_cpu if flat_ids.device.type == "cpu" else order_cpu.to(flat_ids.device)
        work_ids = flat_ids[order_src]
    else:
        order_cpu = None
        sorted_lens_cpu = row_eff_cpu
        work_ids = flat_ids

    sorted_out = torch.empty((n, d_z), device=device, dtype=torch.float32)
    for st in range(0, n, c_size):
        ed = min(st + c_size, n)
        if order_cpu is not None:
            max_col = max(1, int(sorted_lens_cpu[ed - 1].item()))
        else:
            max_col = max(1, int(sorted_lens_cpu[st:ed].max().item()))
        sub_ids = work_ids[st:ed, :max_col].to(
            device=device, dtype=torch.long, non_blocking=True
        )
        sub_mask = (sub_ids != pad_val).float()
        with amp_ctx:
            z = encoder.encode_dual(sub_ids, attention_mask=sub_mask, return_hidden=False)["z_god"]
        sorted_out[st:ed] = z.float()

    if order_cpu is None:
        return sorted_out

    out_z = torch.empty((n, d_z), device=device, dtype=torch.float32)
    order_dev = order_cpu if device.type == "cpu" else order_cpu.to(device=device, non_blocking=True)
    out_z.index_copy_(0, order_dev, sorted_out)
    return out_z


@torch.no_grad()
def encode_hierarchical_batch(
    encoder: Any,
    whitener: PureZGodWhitenerV5,
    batch: Dict[str, Any],
    pad_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Encode ONLY valid `ctx`, `sent`, `beat`, and `kb_span` entries with frozen P1 v3 (BF16 on CUDA)."""
    d_z = int(encoder.z_dim)
    ctx_ids_cpu = batch["ctx_ids"]
    sent_valid_cpu = batch["sent_valid"].bool()
    beat_valid_cpu = batch["beat_valid"].bool() & sent_valid_cpu.unsqueeze(-1)
    kb_valid_cpu = batch["kb_span_valid"].bool()

    bsz, s_max = sent_valid_cpu.shape
    m_max = int(beat_valid_cpu.size(2))
    k_span = int(kb_valid_cpu.size(1))

    ctx_z_raw = _encode_flat_ids_zgod(encoder, ctx_ids_cpu, pad_id, device)

    sent_valid = sent_valid_cpu.to(device=device, non_blocking=True)
    sent_macro_z_raw = torch.zeros((bsz, s_max, d_z), device=device, dtype=torch.float32)
    if bool(sent_valid_cpu.any()):
        valid_sent_ids = batch["sent_ids"][sent_valid_cpu]
        valid_sent_z = _encode_flat_ids_zgod(encoder, valid_sent_ids, pad_id, device)
        sent_flat_idx = (
            torch.nonzero(sent_valid_cpu.reshape(-1), as_tuple=False)
            .reshape(-1)
            .to(device=device, non_blocking=True)
        )
        sent_macro_z_raw.view(-1, d_z).index_copy_(0, sent_flat_idx, valid_sent_z)

    beat_valid = beat_valid_cpu.to(device=device, non_blocking=True)
    beat_z_raw = torch.zeros((bsz, s_max, m_max, d_z), device=device, dtype=torch.float32)
    if bool(beat_valid_cpu.any()):
        valid_beat_ids = batch["beat_ids"][beat_valid_cpu]
        valid_beat_z = _encode_flat_ids_zgod(encoder, valid_beat_ids, pad_id, device)
        beat_flat_idx = (
            torch.nonzero(beat_valid_cpu.reshape(-1), as_tuple=False)
            .reshape(-1)
            .to(device=device, non_blocking=True)
        )
        beat_z_raw.view(-1, d_z).index_copy_(0, beat_flat_idx, valid_beat_z)

    kb_valid = kb_valid_cpu.to(device=device, non_blocking=True)
    kb_span_z_wht = torch.zeros((bsz, k_span, d_z), device=device, dtype=torch.float32)
    if bool(kb_valid_cpu.any()):
        valid_kb_ids = batch["kb_span_ids"][kb_valid_cpu]
        valid_kb_z_raw = _encode_flat_ids_zgod(encoder, valid_kb_ids, pad_id, device)
        kb_flat_idx = (
            torch.nonzero(kb_valid_cpu.reshape(-1), as_tuple=False)
            .reshape(-1)
            .to(device=device, non_blocking=True)
        )
        kb_span_z_wht.view(-1, d_z).index_copy_(0, kb_flat_idx, whitener.whiten(valid_kb_z_raw))

    kb_span_ids_dev = batch["kb_span_ids"].to(device=device, dtype=torch.long, non_blocking=True)
    kb_span_mask_dev = batch["kb_span_tok_mask"].to(
        device=device, dtype=torch.bool, non_blocking=True
    )
    kb_hashes = batch.get("kb_span_hashes")
    if kb_hashes is None:
        pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=kb_span_z_wht,
            span_valid=kb_valid,
            span_tokens=torch.zeros((bsz, k_span, 1, 1), device=device, dtype=torch.float32),
            span_ids=kb_span_ids_dev,
            span_tok_mask=kb_span_mask_dev,
            source_tag="turn_start_frozen",
        )
    else:
        pool = FrozenKnowledgePool(
            span_z_wht=kb_span_z_wht.detach(),
            span_valid=kb_valid.detach(),
            span_tokens=torch.zeros((bsz, k_span, 1, 1), device=device, dtype=torch.float32),
            span_ids=kb_span_ids_dev.detach(),
            span_tok_mask=kb_span_mask_dev.detach(),
            span_content_hashes=kb_hashes,
            source_tag="turn_start_frozen",
        )

    return {
        "ctx_z_raw": ctx_z_raw,
        "sent_macro_z_raw": sent_macro_z_raw,
        "sent_valid": sent_valid,
        "beat_z_raw": beat_z_raw,
        "beat_valid": beat_valid,
        "beat_target_ids": batch["beat_ids"].to(device=device, dtype=torch.long, non_blocking=True),
        "beat_target_mask": batch["beat_tok_mask"].to(
            device=device, dtype=torch.bool, non_blocking=True
        ),
        "turn_ends_at_last_sent": batch["turn_ends_at_last_sent"].to(
            device=device, dtype=torch.bool, non_blocking=True
        ),
        "knowledge_pool": pool,
    }


@torch.no_grad()
def calibrate_or_load_whitener_v5(
    whitener: PureZGodWhitenerV5,
    left_bundle: Dict[str, Any],
    sampler: OmniHierarchicalChainSampler,
    encoder: Any,
    pad_id: int,
    out_dir: str,
    principal_stats_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, float]:
    """Lock `whitener.g_mean/g_std` to frozen `#098` Left Brain (`max_diff == 0.0`) & fit/cache `Principal-128`."""
    os.makedirs(out_dir, exist_ok=True)
    d_z = int(whitener.d_z)
    rank = int(whitener.principal_rank)
    target_dev = whitener.g_mean.device

    left_g_mean = left_bundle["stats"]["g_mean"].detach().to(dtype=torch.float32).reshape(d_z)
    left_g_std = left_bundle["stats"]["g_std"].detach().to(dtype=torch.float32).reshape(d_z)

    basis_path = os.path.join(out_dir, "principal_basis_v5.pt")
    if os.path.isfile(basis_path):
        cached = torch.load(basis_path, map_location="cpu", weights_only=False)
        c_basis = cached.get("principal_basis")
        if isinstance(c_basis, torch.Tensor) and tuple(c_basis.shape) == (d_z, rank):
            whitener.principal_basis.copy_(c_basis.to(device=target_dev, dtype=torch.float32))
            if "principal_singular_vals" in cached:
                whitener.principal_singular_vals.copy_(
                    cached["principal_singular_vals"].to(device=target_dev, dtype=torch.float32)
                )
            evr = float(cached.get("explained_var_ratio", 1.0))
            pr = float(cached.get("participation_ratio", float(rank)))
            whitener.explained_var_ratio.fill_(evr)
            whitener.participation_ratio.fill_(pr)
            # Re-lock exact Left-Brain whitening stats (NEVER drift from frozen #098 Left Brain!)
            whitener.g_mean.copy_(left_g_mean.to(device=target_dev, dtype=torch.float32))
            whitener.g_std.copy_(left_g_std.to(device=target_dev, dtype=torch.float32))
            q64_chk = whitener.principal_basis.detach().to(device="cpu", dtype=torch.float64)
            ortho_err = float(
                (q64_chk.T @ q64_chk - torch.eye(rank, dtype=torch.float64)).abs().max().item()
            )
            return {
                "explained_var_ratio": evr,
                "participation_ratio": pr,
                "ortho_max_err": ortho_err,
                "loaded_from_cache": 1.0,
            }

    total = max(4, int(principal_stats_samples))
    n_beats_goal = total // 2
    n_sents_goal = total - n_beats_goal
    bs_draw = max(4, min(int(batch_size), 128))
    cal_rng = random.Random(int(seed) + 5101)

    beat_vecs: List[torch.Tensor] = []
    sent_vecs: List[torch.Tensor] = []
    n_beats_got = 0
    n_sents_got = 0

    while n_beats_got < n_beats_goal or n_sents_got < n_sents_goal:
        raw_b = sampler.sample_chain_batch(bs_draw, cal_rng)
        if n_beats_got < n_beats_goal:
            bv_mask = raw_b["beat_valid"].bool() & raw_b["sent_valid"].bool().unsqueeze(-1)
            if bool(bv_mask.any()):
                v_bids = raw_b["beat_ids"][bv_mask][: max(1, n_beats_goal - n_beats_got)]
                zb = _encode_flat_ids_zgod(encoder, v_bids, pad_id, device).cpu()
                beat_vecs.append(zb)
                n_beats_got += int(zb.size(0))
        if n_sents_got < n_sents_goal:
            sv_mask = raw_b["sent_valid"].bool()
            if bool(sv_mask.any()):
                v_sids = raw_b["sent_ids"][sv_mask][: max(1, n_sents_goal - n_sents_got)]
                zs = _encode_flat_ids_zgod(encoder, v_sids, pad_id, device).cpu()
                sent_vecs.append(zs)
                n_sents_got += int(zs.size(0))

    z_all = torch.cat(beat_vecs + sent_vecs, dim=0)[:total]
    z64 = z_all.to(device="cpu", dtype=torch.float64)
    mean64 = left_g_mean.to(device="cpu", dtype=torch.float64)
    std64 = left_g_std.to(device="cpu", dtype=torch.float64).clamp(min=1e-5)
    z_wht64 = (z64 - mean64.unsqueeze(0)) / std64.unsqueeze(0)

    n_samples = max(1, int(z_wht64.size(0)))
    try:
        cov64 = (z_wht64.T @ z_wht64) / float(n_samples)
        eigvals, eigvecs = torch.linalg.eigh(cov64)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp(min=0.0)
        v_top = eigvecs[:, order[:rank]]
    except RuntimeError:
        _, s_vals, v_h = torch.linalg.svd(z_wht64, full_matrices=False)
        eigvals = (s_vals.pow(2) / float(n_samples)).clamp(min=0.0)
        v_top = v_h[:rank, :].T
        if v_top.size(1) < rank:
            pad_cols = torch.eye(d_z, dtype=torch.float64)[:, : rank - v_top.size(1)]
            v_top = torch.cat([v_top, pad_cols], dim=1)

    q64, r64 = torch.linalg.qr(v_top, mode="reduced")
    diag_sign = torch.sign(torch.diagonal(r64))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q64 = q64 * diag_sign.unsqueeze(0)

    total_var = float(eigvals.sum().clamp(min=1e-12).item())
    top_var = float(eigvals[:rank].sum().item())
    evr = top_var / total_var
    pr = float((eigvals.sum().pow(2) / eigvals.pow(2).sum().clamp(min=1e-12)).item())
    top_svals = torch.zeros(rank, dtype=torch.float64)
    n_ev = min(rank, int(eigvals.numel()))
    top_svals[:n_ev] = eigvals[:n_ev].sqrt()

    whitener.principal_basis.copy_(q64.contiguous().to(device=target_dev, dtype=torch.float32))
    whitener.principal_singular_vals.copy_(
        top_svals.clamp(min=1e-4).to(device=target_dev, dtype=torch.float32)
    )
    whitener.explained_var_ratio.fill_(float(evr))
    whitener.participation_ratio.fill_(float(pr))

    # Bit-exact lock to frozen #098 Left-Brain whitening coordinates (max_diff === 0.0)
    whitener.g_mean.copy_(left_g_mean.to(device=target_dev, dtype=torch.float32))
    whitener.g_std.copy_(left_g_std.to(device=target_dev, dtype=torch.float32))

    ortho_err = float(
        (q64.T @ q64 - torch.eye(rank, dtype=torch.float64)).abs().max().item()
    )
    tmp_basis = f"{basis_path}.tmp"
    torch.save(
        {
            "principal_basis": whitener.principal_basis.detach().cpu(),
            "principal_singular_vals": whitener.principal_singular_vals.detach().cpu(),
            "explained_var_ratio": float(evr),
            "participation_ratio": float(pr),
            "ortho_max_err": float(ortho_err),
            "principal_stats_samples": int(z_all.size(0)),
            "seed": int(seed),
        },
        tmp_basis,
    )
    os.replace(tmp_basis, basis_path)

    return {
        "explained_var_ratio": float(evr),
        "participation_ratio": float(pr),
        "ortho_max_err": float(ortho_err),
        "loaded_from_cache": 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Deterministic Val Evaluation Dataset Builders & Milestone Evaluation
# ---------------------------------------------------------------------------


def _build_val_eval_batch(
    val_recs: List[dict],
    tokenizer: Any,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Construct unseen Val hierarchical chains (`S=1..max_sentences`) strictly from `val_recs`."""
    rng = random.Random(int(args.seed) + 9101)
    s_max = max(1, int(args.max_sentences))
    m_max = max(1, int(args.max_beats_per_sent))
    k_kb = max(1, int(args.max_kb_spans))
    l_kb = max(1, int(args.kb_span_tokens))
    l_ck = max(1, int(args.max_chunk_tokens))
    l_sent_cap = max(96, m_max * l_ck)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))

    if not val_recs:
        val_recs = [{"ctx_text": "prompt", "target_text": "默认验证句子。", "domain": "qa", "doc_id": "v0"}]

    n_goal = min(int(args.eval_val_chains), max(len(val_recs), 1))
    by_dom: Dict[str, List[dict]] = {"qa": [], "dialogue": [], "code": [], "other": []}
    for r in val_recs:
        d = str(r.get("domain", "other") or "other").lower()
        by_dom[d if d in by_dom else "other"].append(r)
    for d in by_dom:
        rng.shuffle(by_dom[d])

    active_doms = [d for d in ("qa", "dialogue", "code", "other") if by_dom[d]]
    dom_ptrs = {d: 0 for d in active_doms}

    def _next_val_rec(d: str) -> dict:
        lst = by_dom[d]
        rec = lst[dom_ptrs[d] % len(lst)]
        dom_ptrs[d] += 1
        return rec

    chain_specs: List[Tuple[str, List[Tuple[str, List[str]]], bool]] = []
    attempt = 0
    while len(chain_specs) < n_goal and attempt < n_goal * 4:
        d = active_doms[attempt % len(active_doms)]
        attempt += 1
        r1 = _next_val_rec(d)
        p1 = str(r1.get("ctx_text", "") or "").strip()
        t1 = str(r1.get("target_text", "") or "")
        sents1 = decompose_target_into_macro_and_beats(
            t1,
            tokenizer,
            max_sent_chars=args.max_sent_chars,
            max_beats_per_sent=m_max,
            target_chunk_tokens=args.target_chunk_tokens,
            max_chunk_tokens=l_ck,
        )
        if not sents1:
            continue

        prompt_parts = [p1] if p1 else []
        sent_chain = list(sents1)
        if len(sent_chain) == 1 and s_max >= 2 and len(by_dom[d]) >= 2 and rng.random() < 0.50:
            n_extra = 1 if (s_max == 2 or rng.random() < 0.70) else 2
            for _ in range(n_extra):
                if len(sent_chain) >= s_max:
                    break
                r_ext = _next_val_rec(d)
                if r_ext is r1:
                    continue
                ext_sents = decompose_target_into_macro_and_beats(
                    str(r_ext.get("target_text", "") or ""),
                    tokenizer,
                    max_sent_chars=args.max_sent_chars,
                    max_beats_per_sent=m_max,
                    target_chunk_tokens=args.target_chunk_tokens,
                    max_chunk_tokens=l_ck,
                )
                if ext_sents:
                    sent_chain.append(ext_sents[0])
                    p_ext = str(r_ext.get("ctx_text", "") or "").strip()
                    if p_ext:
                        prompt_parts.append(p_ext)

        turn_ends = len(sent_chain) <= s_max
        chain_specs.append(("\n".join(prompt_parts), sent_chain[:s_max], turn_ends))

    if not chain_specs:
        chain_specs = [("prompt", [("默认验证句子。", ["默认验证句子。"])], True)]

    bsz = len(chain_specs)
    ctx_ids = torch.full((bsz, int(args.max_ctx_len)), pad_id, dtype=torch.long)
    sent_ids = torch.full((bsz, s_max, l_sent_cap), pad_id, dtype=torch.long)
    sent_valid = torch.zeros((bsz, s_max), dtype=torch.bool)
    beat_ids = torch.full((bsz, s_max, m_max, l_ck), pad_id, dtype=torch.long)
    beat_tok_mask = torch.zeros((bsz, s_max, m_max, l_ck), dtype=torch.bool)
    beat_valid = torch.zeros((bsz, s_max, m_max), dtype=torch.bool)
    turn_ends_t = torch.ones((bsz,), dtype=torch.bool)

    kb_span_ids = torch.full((bsz, k_kb, l_kb), pad_id, dtype=torch.long)
    kb_span_tok_mask = torch.zeros((bsz, k_kb, l_kb), dtype=torch.bool)
    kb_span_valid = torch.zeros((bsz, k_kb), dtype=torch.bool)
    kb_hashes_rows: List[Tuple[int, ...]] = []

    for b, (prompt, window, turn_ends) in enumerate(chain_specs):
        c_seq = encode_raw_char_ids(prompt, tokenizer, max_len=int(args.max_ctx_len), from_tail=True)
        if not c_seq:
            c_seq = [unk_id]
        ctx_ids[b, : len(c_seq)] = torch.tensor(c_seq, dtype=torch.long)
        turn_ends_t[b] = bool(turn_ends)

        for s_i, (m_txt, b_list) in enumerate(window[:s_max]):
            s_seq = encode_raw_char_ids(m_txt, tokenizer, max_len=l_sent_cap, from_tail=False)
            if not s_seq:
                s_seq = [unk_id]
            sent_ids[b, s_i, : len(s_seq)] = torch.tensor(s_seq, dtype=torch.long)
            sent_valid[b, s_i] = True
            for k_i, ck_txt in enumerate(b_list[:m_max]):
                b_seq = encode_raw_char_ids(ck_txt, tokenizer, max_len=l_ck, from_tail=False)
                if not b_seq:
                    b_seq = [unk_id]
                ln_b = min(len(b_seq), l_ck)
                beat_ids[b, s_i, k_i, :ln_b] = torch.tensor(b_seq[:ln_b], dtype=torch.long)
                beat_tok_mask[b, s_i, k_i, :ln_b] = True
                beat_valid[b, s_i, k_i] = True

        p_spans = _extract_pure_prompt_kb_spans(
            prompt,
            tokenizer,
            max_active_len=int(args.max_active_len),
            max_kb_spans=k_kb,
            kb_span_tokens=l_kb,
        )
        row_h: List[int] = []
        for sp_i in range(k_kb):
            if sp_i < len(p_spans) and p_spans[sp_i]:
                sp_seq = p_spans[sp_i][:l_kb]
                ln_sp = len(sp_seq)
                kb_span_ids[b, sp_i, :ln_sp] = torch.tensor(sp_seq, dtype=torch.long)
                kb_span_tok_mask[b, sp_i, :ln_sp] = True
                kb_span_valid[b, sp_i] = True
                row_h.append(_hash_token_span(sp_seq))
            else:
                row_h.append(_hash_token_span(()))
        kb_hashes_rows.append(tuple(row_h))

    return {
        "ctx_ids": ctx_ids,
        "sent_ids": sent_ids,
        "sent_valid": sent_valid,
        "beat_ids": beat_ids,
        "beat_tok_mask": beat_tok_mask,
        "beat_valid": beat_valid,
        "turn_ends_at_last_sent": turn_ends_t,
        "kb_span_ids": kb_span_ids,
        "kb_span_tok_mask": kb_span_tok_mask,
        "kb_span_valid": kb_span_valid,
        "kb_span_hashes": tuple(kb_hashes_rows),
    }


def _select_stratified_val_closed_loop_prompts(
    val_recs: List[dict],
    tokenizer: Any,
    n_prompts: int = 48,
) -> List[Dict[str, Any]]:
    """Select unseen Val prompts stratified equally across QA, Dialogue, and Code (`16+16+16` at `48`)."""
    if not val_recs:
        return [
            {
                "doc_id": "v0",
                "domain": "qa",
                "ctx_text": "prompt",
                "target_text": "默认验证句子。",
                "ref_beats": 1,
            }
        ]

    n_goal = min(max(1, int(n_prompts)), len(val_recs))
    q_base = n_goal // 3
    quotas = {
        "qa": q_base + (1 if (n_goal % 3) >= 1 else 0),
        "dialogue": q_base + (1 if (n_goal % 3) >= 2 else 0),
        "code": q_base,
    }

    scored_by_dom: Dict[str, List[Tuple[int, int, int, dict]]] = {
        "qa": [],
        "dialogue": [],
        "code": [],
        "other": [],
    }
    for idx, r in enumerate(val_recs):
        dom = str(r.get("domain", "other") or "other").lower()
        bucket = dom if dom in ("qa", "dialogue", "code") else "other"
        ctx = str(r.get("ctx_text", "") or "").strip()
        tgt = str(r.get("target_text", "") or "").strip()
        if not tgt:
            continue
        cks = split_into_micro_chunks_by_tokens(tgt, tokenizer, 10, 12)
        ents = extract_shared_context_entities(ctx, tgt) if ctx else []
        valid_len_bonus = 1 if (len(ctx) >= 4 and len(tgt) >= 6) else 0
        scored_by_dom[bucket].append(
            (valid_len_bonus, min(len(ents), 4), min(len(cks), 5), -idx, r)
        )

    selected: List[Dict[str, Any]] = []
    leftovers: List[Tuple[int, int, int, int, dict]] = []
    for dom in ("qa", "dialogue", "code"):
        cands = sorted(scored_by_dom[dom], reverse=True)
        q = quotas[dom]
        for item in cands[:q]:
            rec = item[4]
            selected.append(
                {
                    "doc_id": str(rec.get("doc_id", "")),
                    "domain": dom,
                    "ctx_text": str(rec.get("ctx_text", "") or "").strip() or " ",
                    "target_text": str(rec.get("target_text", "") or "").strip(),
                    "ref_beats": int(item[2]),
                }
            )
        leftovers.extend(cands[q:])
    leftovers.extend(sorted(scored_by_dom["other"], reverse=True))

    if len(selected) < n_goal:
        for item in leftovers[: n_goal - len(selected)]:
            rec = item[4]
            selected.append(
                {
                    "doc_id": str(rec.get("doc_id", "")),
                    "domain": str(rec.get("domain", "qa") or "qa").lower(),
                    "ctx_text": str(rec.get("ctx_text", "") or "").strip() or " ",
                    "target_text": str(rec.get("target_text", "") or "").strip(),
                    "ref_beats": int(item[2]),
                }
            )
    return selected[:n_goal]


def _best_f1_threshold(probs: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
    if probs.numel() == 0:
        return 0.50, 0.0
    best_thr = 0.50
    best_f1 = -1.0
    t_b = targets > 0.5
    for thr_i in range(20, 86, 3):
        thr = float(thr_i) / 100.0
        p_b = probs >= thr
        tp = float((p_b & t_b).sum().item())
        fp = float((p_b & (~t_b)).sum().item())
        fn = float(((~p_b) & t_b).sum().item())
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr, max(best_f1, 0.0)


def _compute_binary_f1(probs: torch.Tensor, targets: torch.Tensor, thr: float) -> float:
    if probs.numel() == 0:
        return 0.0
    t_b = targets > 0.5
    p_b = probs >= float(thr)
    tp = float((p_b & t_b).sum().item())
    fp = float((p_b & (~t_b)).sum().item())
    fn = float(((~p_b) & t_b).sum().item())
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _mann_whitney_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(total, 1.0)


@torch.no_grad()
def _collect_boundary_probs_v5(
    planner: DualRateMambaPlannerV5,
    enc_ds: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    planner.eval()
    ctx_z = enc_ds["ctx_z_raw"].to(device)
    sent_z = enc_ds["sent_macro_z_raw"].to(device)
    s_val = enc_ds["sent_valid"].to(device).bool()
    beat_z = enc_ds["beat_z_raw"].to(device)
    b_val = enc_ds["beat_valid"].to(device).bool() & s_val.unsqueeze(-1)
    turn_ends = enc_ds["turn_ends_at_last_sent"].to(device).bool()
    pool: FrozenKnowledgePool = enc_ds["knowledge_pool"]

    n, s_max, m_max, _ = beat_z.shape
    sent_counts = s_val.long().sum(dim=1)
    beat_counts = b_val.long().sum(dim=2)

    h_ctx, u_ctx = planner._encode_ctx_summary(ctx_z, knowledge_pool=pool)
    u_sent_all = planner.whitener.whiten_unit(sent_z.reshape(-1, planner.d_z)).view(
        n, s_max, planner.d_z
    )
    u_beat_all = planner.whitener.whiten_unit(beat_z.reshape(-1, planner.d_z)).view(
        n, s_max, m_max, planner.d_z
    )

    macro_states = planner.macro_stream.init_state(n, device)
    micro_states = planner.micro_stream.init_state(n, device)
    u_prev_macro = torch.zeros((n, planner.d_z), device=device)
    u_last_micro = torch.zeros((n, planner.d_z), device=device)
    u_prev_beat = torch.zeros((n, planner.d_z), device=device)

    bs_probs_all, bs_tgts_all = [], []
    ts_probs_all, ts_tgts_all = [], []

    for s in range(s_max):
        act_s = s_val[:, s]
        if not bool(act_s.any()):
            continue
        hm_s, mc_s, next_ms = planner.step_macro(
            h_ctx, u_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = [
            torch.where(act_s.view(n, 1, 1), ns, os_t) for ns, os_t in zip(next_ms, macro_states)
        ]
        idx_s = torch.nonzero(act_s, as_tuple=False).squeeze(-1)
        um_pred, _ = planner.macro_flow_head.predict_prior(
            mc_s, u_prev=(u_prev_macro if s > 0 else None), u_macro=u_ctx
        )
        ts_l = planner.predict_turn_stop_logit(
            hm_s[idx_s], um_pred[idx_s], u_ctx[idx_s], u_prev_macro[idx_s], s
        )
        ts_probs_all.append(torch.sigmoid(ts_l).cpu())
        ts_tgts_all.append(((sent_counts[idx_s] == (s + 1)) & turn_ends[idx_s]).float().cpu())

        u_macro_eff = u_sent_all[:, s]
        u_cum = torch.zeros((n, planner.d_z), device=device)
        for k in range(m_max):
            act_b = b_val[:, s, k]
            if not bool(act_b.any()):
                continue
            b_idx_t = torch.full((n,), k, device=device, dtype=torch.long)
            h_mic, _, next_mics = planner.step_micro(
                h_ctx, hm_s, u_macro_eff, u_prev_beat, b_idx_t, micro_states
            )
            micro_states = [
                torch.where(act_b.view(n, 1, 1), ns, os_t)
                for ns, os_t in zip(next_mics, micro_states)
            ]
            idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1)
            u_cur = u_beat_all[:, s, k]
            u_prev_c = u_cum
            u_new_c = torch.where(act_b.unsqueeze(-1), u_cum + u_cur, u_cum)
            fuel = planner.compute_fuel_gauge_features(
                u_cur,
                u_new_c,
                u_prev_c,
                u_macro_eff,
                u_prev_beat,
                torch.full((n,), k, device=device, dtype=torch.long),
            )
            bs_l = planner.predict_beat_stop_logit(h_mic[idx_b], fuel[idx_b])
            is_last_b = beat_counts[idx_b, s] == (k + 1)
            bs_probs_all.append(torch.sigmoid(bs_l).cpu())
            bs_tgts_all.append(is_last_b.float().cpu())

            u_cum = u_new_c
            u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur, u_prev_beat)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur, u_last_micro)

        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_macro_eff, u_prev_macro)

    empty = torch.zeros(0, dtype=torch.float32)
    return {
        "bs_probs": torch.cat(bs_probs_all, dim=0) if bs_probs_all else empty,
        "bs_tgts": torch.cat(bs_tgts_all, dim=0) if bs_tgts_all else empty,
        "ts_probs": torch.cat(ts_probs_all, dim=0) if ts_probs_all else empty,
        "ts_tgts": torch.cat(ts_tgts_all, dim=0) if ts_tgts_all else empty,
    }


@torch.no_grad()
def evaluate_right_brain_val_chains(
    planner: DualRateMambaPlannerV5,
    val_enc: Dict[str, Any],
    bs_thr: float,
    ts_thr: float,
    device: torch.device,
    flow_steps: int = 8,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate Right-Brain latent manifold accuracy, anti-stagnation progression & stop F1 on Unseen Val."""
    planner.eval()
    ctx_z = val_enc["ctx_z_raw"].to(device)
    sent_z = val_enc["sent_macro_z_raw"].to(device)
    s_val = val_enc["sent_valid"].to(device).bool()
    beat_z = val_enc["beat_z_raw"].to(device)
    b_val = val_enc["beat_valid"].to(device).bool() & s_val.unsqueeze(-1)
    pool: FrozenKnowledgePool = val_enc["knowledge_pool"]

    n, s_max, m_max, d_z = beat_z.shape
    h_ctx, u_ctx = planner._encode_ctx_summary(ctx_z, knowledge_pool=pool)
    u_sent_gt = planner.whitener.whiten_unit(sent_z.reshape(-1, d_z)).view(n, s_max, d_z)
    u_beat_gt = planner.whitener.whiten_unit(beat_z.reshape(-1, d_z)).view(n, s_max, m_max, d_z)

    macro_states = planner.macro_stream.init_state(n, device)
    micro_states = planner.micro_stream.init_state(n, device)
    u_prev_macro = torch.zeros((n, d_z), device=device)
    u_last_micro = torch.zeros((n, d_z), device=device)
    u_prev_beat = torch.zeros((n, d_z), device=device)

    gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
    if gen is not None:
        gen.manual_seed(int(seed) + 808)

    macro_top1_raw_l: List[float] = []
    micro_top1_raw_l: List[float] = []
    micro_bo4_raw_l: List[float] = []
    micro_top1_wht_l: List[float] = []
    pre_proj_rms_l: List[float] = []
    pair_raw_l: List[float] = []
    win_modes_all: List[int] = []

    chain_pred_u: List[List[torch.Tensor]] = [[] for _ in range(n)]
    chain_gt_u: List[List[torch.Tensor]] = [[] for _ in range(n)]

    for s in range(s_max):
        act_s = s_val[:, s]
        if not bool(act_s.any()):
            continue
        hm_s, mc_s, next_ms = planner.step_macro(
            h_ctx, u_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = [
            torch.where(act_s.view(n, 1, 1), ns, os_t) for ns, os_t in zip(next_ms, macro_states)
        ]
        idx_s = torch.nonzero(act_s, as_tuple=False).squeeze(-1)

        m_out = planner.macro_flow_head.sample(
            mc_s[idx_s],
            planner.whitener,
            u_prev=(u_prev_macro[idx_s] if s > 0 else None),
            u_macro=u_ctx[idx_s],
            steps=flow_steps,
            deterministic=False,
            generator=gen,
        )
        m_gt_u_raw = F.normalize(sent_z[idx_s, s], p=2, dim=-1, eps=1e-6)
        m_hat_u_raw = F.normalize(m_out["z_raw_sphere"], p=2, dim=-1, eps=1e-6)
        macro_top1_raw_l.extend((m_hat_u_raw * m_gt_u_raw).sum(dim=-1).cpu().tolist())

        # Causal predicted macro compass for micro stream (zero oracle target sentence leak!)
        u_macro_pred_full = torch.zeros((n, d_z), device=device)
        u_macro_pred_full[idx_s] = m_out["u_pred"]

        for k in range(m_max):
            act_b = b_val[:, s, k]
            if not bool(act_b.any()):
                continue
            b_t = torch.full((n,), k, device=device, dtype=torch.long)
            _, mic_c, next_mics = planner.step_micro(
                h_ctx, hm_s, u_macro_pred_full, u_prev_beat, b_t, micro_states
            )
            micro_states = [
                torch.where(act_b.view(n, 1, 1), ns, os_t)
                for ns, os_t in zip(next_mics, micro_states)
            ]
            idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1)

            b_out = planner.micro_flow_head.sample(
                mic_c[idx_b],
                planner.whitener,
                u_prev=(u_prev_beat[idx_b] if (s > 0 or k > 0) else None),
                u_macro=u_macro_pred_full[idx_b],
                steps=flow_steps,
                deterministic=False,
                generator=gen,
            )
            pre_proj_rms_l.extend(b_out["pre_proj_wht_rms"].cpu().tolist())

            gt_raw = beat_z[idx_b, s, k]
            gt_u_raw = F.normalize(gt_raw, p=2, dim=-1, eps=1e-6)
            gt_u_wht = u_beat_gt[idx_b, s, k]

            hat_u_raw = F.normalize(b_out["z_raw_sphere"], p=2, dim=-1, eps=1e-6)
            hat_u_wht = F.normalize(b_out["z_wht_exact"], p=2, dim=-1, eps=1e-6)
            micro_top1_raw_l.extend((hat_u_raw * gt_u_raw).sum(dim=-1).cpu().tolist())
            micro_top1_wht_l.extend((hat_u_wht * gt_u_wht).sum(dim=-1).cpu().tolist())

            cand_u_raw = F.normalize(b_out["candidates_z_raw"], p=2, dim=-1, eps=1e-6)
            cand_raw_cos = (cand_u_raw * gt_u_raw.unsqueeze(1)).sum(dim=-1)
            micro_bo4_raw_l.extend(cand_raw_cos.max(dim=-1).values.cpu().tolist())
            win_modes_all.extend(cand_raw_cos.argmax(dim=-1).cpu().tolist())

            k_m = cand_u_raw.size(1)
            if k_m > 1:
                sim_kk = torch.bmm(cand_u_raw, cand_u_raw.transpose(1, 2))
                eye_k = torch.eye(k_m, device=device, dtype=torch.bool).unsqueeze(0)
                pair_vals = sim_kk.masked_select(~eye_k).view(-1, k_m * (k_m - 1)).mean(dim=-1)
                pair_raw_l.extend(pair_vals.cpu().tolist())
            else:
                pair_raw_l.extend([1.0] * int(idx_b.numel()))

            u_pred_cpu = b_out["u_pred"].detach().cpu()
            u_gt_cpu = gt_u_wht.detach().cpu()
            for loc_i, row_idx in enumerate(idx_b.tolist()):
                chain_pred_u[row_idx].append(u_pred_cpu[loc_i])
                chain_gt_u[row_idx].append(u_gt_cpu[loc_i])

            u_cur_gt = u_beat_gt[:, s, k]
            u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_prev_beat)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_last_micro)

        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_sent_gt[:, s], u_prev_macro)

    # Anti-stagnation intra-doc R@1, Copy-Prev Trap, and Same-Doc Progression AUC
    intra_hits: List[float] = []
    trap_flags: List[float] = []
    doc_aucs: List[float] = []
    for i in range(n):
        L = len(chain_gt_u[i])
        if L < 2:
            continue
        c_gt = torch.stack(chain_gt_u[i], dim=0)  # (L, D)
        for t in range(1, L):
            u_h = F.normalize(chain_pred_u[i][t].float(), p=2, dim=-1, eps=1e-6)
            cos_gt = float((u_h * c_gt[t]).sum().item())
            cos_prev = float((u_h * c_gt[t - 1]).sum().item())
            trap_flags.append(1.0 if cos_prev > cos_gt else 0.0)

            sims_intra = torch.mv(c_gt, u_h)
            intra_hits.append(1.0 if int(sims_intra.argmax().item()) == t else 0.0)
            neg_scores = [
                float(sims_intra[tau].item())
                for tau in range(L)
                if (tau <= t - 1) or (tau >= t + 2)
            ]
            if neg_scores:
                doc_aucs.append(_mann_whitney_auc([cos_gt], neg_scores))

    num_m = max(1, int(planner.num_modes))
    if win_modes_all:
        mode_hist = torch.bincount(
            torch.tensor(win_modes_all, dtype=torch.long), minlength=num_m
        ).float()
        mode_probs = (mode_hist / mode_hist.sum().clamp(min=1.0)).clamp(min=1e-6)
        mode_ent = float(-(mode_probs * torch.log(mode_probs)).sum().item())
    else:
        mode_ent = 0.0

    va_bnd = _collect_boundary_probs_v5(planner, val_enc, device)
    beat_f1 = _compute_binary_f1(va_bnd["bs_probs"], va_bnd["bs_tgts"], bs_thr)
    turn_f1 = _compute_binary_f1(va_bnd["ts_probs"], va_bnd["ts_tgts"], ts_thr)

    return {
        "n_val_chains": int(n),
        "n_val_beats": len(micro_top1_raw_l),
        "n_val_transitions": len(trap_flags),
        "micro_top1_raw_cos": sum(micro_top1_raw_l) / max(len(micro_top1_raw_l), 1),
        "micro_best4_raw_cos": sum(micro_bo4_raw_l) / max(len(micro_bo4_raw_l), 1),
        "micro_top1_wht_cos": sum(micro_top1_wht_l) / max(len(micro_top1_wht_l), 1),
        "funnel_hit_075": sum(1.0 for c in micro_bo4_raw_l if c >= 0.75)
        / max(len(micro_bo4_raw_l), 1),
        "funnel_hit_080": sum(1.0 for c in micro_bo4_raw_l if c >= 0.80)
        / max(len(micro_bo4_raw_l), 1),
        "pre_proj_wht_rms": sum(pre_proj_rms_l) / max(len(pre_proj_rms_l), 1),
        "k4_pairwise_raw_cos": sum(pair_raw_l) / max(len(pair_raw_l), 1),
        "mode_entropy": float(mode_ent),
        "confounded_intra_doc_r1": sum(intra_hits) / max(len(intra_hits), 1),
        "copy_prev_trap_rate": sum(trap_flags) / max(len(trap_flags), 1),
        "same_doc_progression_auc": sum(doc_aucs) / max(len(doc_aucs), 1),
        "beat_stop_f1": float(beat_f1),
        "turn_stop_f1": float(turn_f1),
        "macro_top1_raw_cos": sum(macro_top1_raw_l) / max(len(macro_top1_raw_l), 1),
    }


def _check_strict_utf8_beat_ids(gen_ids: torch.Tensor, gen_lens: torch.Tensor, text: str) -> bool:
    if "\ufffd" in text:
        return False
    n_k = int(gen_lens.item())
    ids = gen_ids[:n_k].tolist()
    byte_run: List[int] = []
    for tid in ids:
        t = int(tid)
        if 0 <= t < 256:
            byte_run.append(t)
        else:
            if byte_run:
                try:
                    bytes(byte_run).decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    return False
                byte_run = []
    if byte_run:
        try:
            bytes(byte_run).decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return False
    return True


def _distinct_char_bigram_ratio(text: str) -> float:
    s = "".join(ch for ch in text if not ch.isspace())
    if len(s) < 2:
        return 1.0
    bigrams = [s[i : i + 2] for i in range(len(s) - 1)]
    return float(len(set(bigrams))) / float(len(bigrams))


@torch.no_grad()
def _audit_selector_permutation_invariance(
    planner: Phase5V5RightBrain,
    prompt_texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Graveyard `#040` candidate span permutation invariance audit on real unseen Val prompts."""
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    sub_prompts = list(prompt_texts[: min(32, len(prompt_texts))]) or [" "]
    pool = FrozenKnowledgePool.build_from_turn_inputs(
        prompt_texts=sub_prompts,
        external_knowledge_texts=None,
        encoder=encoder,
        tokenizer=tokenizer,
        whitener=planner.whitener,
        device=device,
        pad_token_id=pad_id,
    )
    bsz, s_cnt, _ = pool.span_z_wht.shape
    p_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=96, from_tail=True) or [0]
        for t in sub_prompts
    ]
    p_ids, _ = pack_id_sequences(p_seqs, max_len=96, pad_id=pad_id)
    z_q_raw = _encode_flat_ids_zgod(encoder, p_ids, pad_id, device)
    z_q_wht = planner.whitener.whiten(z_q_raw)

    sc_0 = planner.knowledge_selector.score_spans(z_q_wht, z_q_wht, pool)
    tok_0, ids_0, mask_0, _ = planner.knowledge_selector.select_and_pack(
        z_q_wht, z_q_wht, pool, max_active_len=192, pad_token_id=pad_id
    )

    max_prob_diff = 0.0
    max_tok_diff = 0.0
    exact_id_matches = 0
    n_trials = 3
    for seed_p in (11, 29, 73):
        perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(seed_p))
        inv_perm = torch.argsort(perm)
        perm_dev = perm.to(device)
        inv_dev = inv_perm.to(device)
        pool_p = FrozenKnowledgePool.from_preencoded(
            span_z_wht=pool.span_z_wht[:, perm_dev],
            span_valid=pool.span_valid[:, perm_dev],
            span_tokens=pool.span_tokens[:, perm_dev],
            span_ids=pool.span_ids[:, perm_dev],
            span_tok_mask=pool.span_tok_mask[:, perm_dev],
        )
        sc_p = planner.knowledge_selector.score_spans(z_q_wht, z_q_wht, pool_p)
        p_diff = float((sc_0["span_probs"] - sc_p["span_probs"][:, inv_dev]).abs().max().item())
        s_diff = float((sc_0["sink_prob"] - sc_p["sink_prob"]).abs().max().item())
        max_prob_diff = max(max_prob_diff, p_diff, s_diff)

        tok_p, ids_p, mask_p, _ = planner.knowledge_selector.select_and_pack(
            z_q_wht, z_q_wht, pool_p, max_active_len=192, pad_token_id=pad_id
        )
        if torch.equal(ids_0, ids_p) and torch.equal(mask_0, mask_p):
            exact_id_matches += 1
        max_tok_diff = max(max_tok_diff, float((tok_0 - tok_p).abs().max().item()))

    return {
        "n_prompts": int(bsz),
        "n_candidate_spans_padded": int(s_cnt),
        "n_permutation_trials": int(n_trials),
        "max_abs_diff": float(max(max_prob_diff, max_tok_diff)),
        "exact_packed_id_match_rate": float(exact_id_matches) / float(n_trials),
    }


def _format_item_beat_trace(
    item_beats: Sequence[str],
    item_sent_bnds: Sequence[bool],
    first_stop_beat: int,
) -> str:
    parts: List[str] = []
    lim = min(len(item_beats), max(1, first_stop_beat))
    for k_i in range(lim):
        txt = item_beats[k_i].replace("\n", "\\n")
        tag = ""
        if (k_i + 1) == first_stop_beat:
            tag = "<STOP>"
        elif k_i < len(item_sent_bnds) and item_sent_bnds[k_i]:
            tag = "<S>"
        parts.append(f"b{k_i + 1}: {txt}{tag}")
    return " | ".join(parts)


@torch.no_grad()
def evaluate_bicameral_closed_loop_v5(
    planner: Phase5V5RightBrain,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    bs_thr: float,
    ts_thr: float,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run natural closed-loop generation driving frozen `#098` `SimplexFlowBrocaV43` (`force_full_beats=False`)."""
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    num_rounds = int(lb_cfg.get("num_rounds", 4))
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = 4 if num_rounds <= 2 else 8
    max_total_beats = min(16, max(6, int(args.max_sentences) * 3))
    chunk_bs = max(1, min(16, int(args.batch_size)))

    n_p = len(prompts)
    prompt_strs = [p["ctx_text"] for p in prompts]
    tgt_strs = [p["target_text"] for p in prompts]

    nat_texts: List[str] = []
    turn_stopped_all: List[bool] = []
    stop_beats_all: List[int] = []
    all_rt_cos: List[float] = []
    all_adj_echo: List[float] = []
    utf8_ok_beats = 0
    total_active_beats = 0
    item_annotated_traces: List[str] = []

    for st in range(0, n_p, chunk_bs):
        ed = min(st + chunk_bs, n_p)
        sub_p = prompt_strs[st:ed]
        roll = planner.rollout_bicameral_closed_loop(
            prompt_texts=sub_p,
            left_brain_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            max_total_beats=max_total_beats,
            max_sentences=int(args.max_sentences),
            max_beats_per_sent=int(args.max_beats_per_sent),
            beat_stop_threshold=float(bs_thr),
            turn_stop_threshold=float(ts_thr),
            feedback_mode="p1_reencode",
            poison_active_pool_with_self=False,
            force_full_beats=False,
            k_simplex_candidates=max(1, int(args.k_simplex_rerank)),
            num_rounds=num_rounds,
            ode_steps_per_round=ode_steps,
            flow_steps=flow_steps,
            max_ctx_len=int(args.max_ctx_len),
            max_active_len=int(args.max_active_len),
            deterministic_right_brain=False,
            seed=int(args.seed) + 404 + st,
        )
        traces = roll["beat_traces"]
        n_tr = len(traces)
        for b_loc in range(ed - st):
            nat_texts.append(roll["natural_texts"][b_loc])
            did_stop = bool(roll["turn_stopped"][b_loc])
            f_stop = int(roll["first_stop_beat"][b_loc])
            eff_stop = min(f_stop, max(n_tr, 1))
            turn_stopped_all.append(did_stop)
            stop_beats_all.append(eff_stop)

            sent_bnds_b: List[bool] = []
            for t_i in range(min(eff_stop, n_tr)):
                tr = traces[t_i]
                total_active_beats += 1
                all_rt_cos.append(float(tr["rt_cos"][b_loc].item()))
                if _check_strict_utf8_beat_ids(
                    tr["gen_ids"][b_loc], tr["gen_lens"][b_loc], tr["texts"][b_loc]
                ):
                    utf8_ok_beats += 1
                sent_bnds_b.append(bool(tr["sent_boundary"][b_loc]))
                if t_i > 0:
                    prev_txt = traces[t_i - 1]["texts"][b_loc]
                    cur_txt = tr["texts"][b_loc]
                    prev_c = float(tr["cos_vs_prev"][b_loc].item())
                    bi_ov = char_bigram_f1(cur_txt, prev_txt) if (cur_txt and prev_txt) else 0.0
                    all_adj_echo.append(1.0 if (prev_c > 0.92 or bi_ov >= 0.50) else 0.0)

            item_annotated_traces.append(
                _format_item_beat_trace(
                    roll["spoken_natural_beats"][b_loc],
                    sent_bnds_b,
                    eff_stop if did_stop else (n_tr + 1),
                )
            )

    # Full-turn generated z_god vs ground-truth reference target z_god + 48-way Sem R@1
    max_turn_eval_len = min(256, max(88, int(args.max_sent_chars) * 2))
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
    z_gen_raw = _encode_flat_ids_zgod(encoder, gen_ids_mat, pad_id, device)
    z_ref_raw = _encode_flat_ids_zgod(encoder, ref_ids_mat, pad_id, device)

    u_gen = F.normalize(z_gen_raw.float(), p=2, dim=-1, eps=1e-6)
    u_ref = F.normalize(z_ref_raw.float(), p=2, dim=-1, eps=1e-6)
    gen_vs_gt_cos = float((u_gen * u_ref).sum(dim=-1).mean().item())

    sim_mat = torch.matmul(u_gen, u_ref.T).cpu()  # (N_p, N_p)
    r1_hits = 0
    mrr_sum = 0.0
    for i in range(n_p):
        ranked = torch.argsort(sim_mat[i], descending=True).tolist()
        if ranked and (ranked[0] == i or tgt_strs[ranked[0]] == tgt_strs[i]):
            r1_hits += 1
        for rank_pos, j_idx in enumerate(ranked):
            if j_idx == i or tgt_strs[j_idx] == tgt_strs[i]:
                mrr_sum += 1.0 / float(rank_pos + 1)
                break

    ent_res = compute_context_entity_recall(nat_texts, tgt_strs, prompt_strs)
    distinct_bi = sum(_distinct_char_bigram_ratio(t) for t in nat_texts) / float(max(n_p, 1))
    non_stut = sum(non_stutter_rate(t) for t in nat_texts) / float(max(n_p, 1))
    runaway_rate = float(sum(1 for s in turn_stopped_all if not s)) / float(max(n_p, 1))
    perm_audit = _audit_selector_permutation_invariance(
        planner, prompt_strs, encoder, tokenizer, device
    )

    examples_12: List[Dict[str, Any]] = []
    picked_dom: Dict[str, int] = {"qa": 0, "dialogue": 0, "code": 0}
    used_indices: set[int] = set()
    for idx_p, pm in enumerate(prompts):
        d = pm["domain"]
        if d in picked_dom and picked_dom[d] < 4:
            picked_dom[d] += 1
            used_indices.add(idx_p)
            examples_12.append(
                {
                    "example_idx": len(examples_12) + 1,
                    "doc_id": pm["doc_id"],
                    "domain": d,
                    "prompt": pm["ctx_text"],
                    "reference_target": pm["target_text"],
                    "generated_natural_turn": nat_texts[idx_p],
                    "stop_beat": int(stop_beats_all[idx_p]),
                    "turn_stopped": bool(turn_stopped_all[idx_p]),
                    "beat_trace": item_annotated_traces[idx_p],
                }
            )
            if len(examples_12) >= 12:
                break

    if len(examples_12) < min(12, n_p):
        for idx_p, pm in enumerate(prompts):
            if idx_p in used_indices:
                continue
            examples_12.append(
                {
                    "example_idx": len(examples_12) + 1,
                    "doc_id": pm["doc_id"],
                    "domain": pm["domain"],
                    "prompt": pm["ctx_text"],
                    "reference_target": pm["target_text"],
                    "generated_natural_turn": nat_texts[idx_p],
                    "stop_beat": int(stop_beats_all[idx_p]),
                    "turn_stopped": bool(turn_stopped_all[idx_p]),
                    "beat_trace": item_annotated_traces[idx_p],
                }
            )
            if len(examples_12) >= min(12, n_p):
                break

    metrics = {
        "n_prompts": int(n_p),
        "k_simplex_rerank": int(args.k_simplex_rerank),
        "max_total_beats_cap": int(max_total_beats),
        "mean_rt_cos": sum(all_rt_cos) / max(len(all_rt_cos), 1),
        "gen_vs_gt_zgod_cos": float(gen_vs_gt_cos),
        "val_closed_loop_sem_r1": float(r1_hits) / float(max(n_p, 1)),
        "val_closed_loop_sem_mrr": float(mrr_sum) / float(max(n_p, 1)),
        "entity_recall": float(ent_res["entity_recall"]),
        "entity_recall_macro": float(ent_res.get("entity_recall_macro", ent_res["entity_recall"])),
        "distinct_bigram_ratio": float(distinct_bi),
        "adj_beat_echo_rate": sum(all_adj_echo) / max(len(all_adj_echo), 1),
        "non_stutter": float(non_stut),
        "utf8_valid_rate": float(utf8_ok_beats) / float(max(total_active_beats, 1)),
        "runaway_rate": float(runaway_rate),
        "mean_stop_beat": sum(stop_beats_all) / float(max(len(stop_beats_all), 1)),
        "selector_perm_max_abs_diff": float(perm_audit["max_abs_diff"]),
        "selector_perm_exact_id_match_rate": float(perm_audit["exact_packed_id_match_rate"]),
    }
    return metrics, examples_12


def format_phase5_v5_1p6m_markdown(
    eval_payload: Dict[str, Any],
    all_milestones: Sequence[Dict[str, Any]],
    whitener_info: Dict[str, float],
    title: str = "Phase 5 v5-1.6M Pure-z_god Bicameral Right-Brain Report (#101)",
) -> str:
    step = int(eval_payload["step"])
    lines: List[str] = [
        f"# {title} (Step {step})",
        "",
        f"- **Elapsed**: `{float(eval_payload['elapsed_s']):.1f}s` | **Calibrated Thresholds**: `beat_stop={eval_payload['beat_stop_threshold']:.2f}`, `turn_stop={eval_payload['turn_stop_threshold']:.2f}`",
        f"- **Val-1000 Dedup Removed**: `{eval_payload['dedup_removed']}` (`omni_jsonl={eval_payload['dedup_removed_omni_jsonl']}`, `50k={eval_payload['dedup_removed_50k']}`)",
        f"- **Frozen `#098` Left-Brain Coordinate Lock + Principal-128**: `EVR={whitener_info['explained_var_ratio']*100:.1f}%`, `PR={whitener_info['participation_ratio']:.2f}`, `||V^T V - I||_max={whitener_info['ortho_max_err']:.2e}`",
        f"- **Graveyard `#040` Selector Permutation Invariance**: `max_abs_diff={eval_payload['closed_loop']['selector_perm_max_abs_diff']:.2e}`, `exact_id_match={_fmt_pct(eval_payload['closed_loop']['selector_perm_exact_id_match_rate'])}`",
        "",
        "## 1. Right-Brain Latent Manifold, Anti-Stagnation & Boundary Stopping Progression (Unseen Val Chains)",
        "",
        "| Step | `micro_top1_raw` | `micro_best4_raw` | `micro_top1_wht` | `Funnel>=0.75` | `Funnel>=0.80` | `wht_rms` | `K4_pair_cos` | `H_mode` | `IntraDoc R@1` | `CopyPrev Trap` | `Prog AUC` | `beat_F1` | `turn_F1` | `macro_raw` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    rows_to_show = list(all_milestones)
    if not rows_to_show or int(rows_to_show[-1]["step"]) != step:
        rows_to_show.append(eval_payload)

    for m in rows_to_show:
        rb = m["right_brain_val"]
        lines.append(
            f"| `{m['step']}` | `{_fmt_f3(rb['micro_top1_raw_cos'])}` | `{_fmt_f3(rb['micro_best4_raw_cos'])}` | "
            f"`{_fmt_f3(rb['micro_top1_wht_cos'])}` | `{_fmt_pct(rb['funnel_hit_075'])}` | `{_fmt_pct(rb['funnel_hit_080'])}` | "
            f"`{rb['pre_proj_wht_rms']:.4f}` | `{_fmt_f3(rb['k4_pairwise_raw_cos'])}` | `{_fmt_f3(rb['mode_entropy'])}` | "
            f"`{_fmt_pct(rb['confounded_intra_doc_r1'])}` | `{_fmt_pct(rb['copy_prev_trap_rate'])}` | "
            f"`{_fmt_f3(rb['same_doc_progression_auc'])}` | `{_fmt_f3(rb['beat_stop_f1'])}` | "
            f"`{_fmt_f3(rb['turn_stop_f1'])}` | `{_fmt_f3(rb['macro_top1_raw_cos'])}` |"
        )

    lines += [
        "",
        "## 2. Bicameral Closed-Loop Generation Progression (Driving Frozen `#098` `SimplexFlowBrocaV43`)",
        "",
        "| Step | `K_Simplex` | `Mean RT z_god` | `Gen vs GT z_god` | `Closed-Loop Sem R@1` | `EntityRecall` | `DistinctBigram%` | `AdjBeatEcho%` | `NonStut` | `UTF-8 Valid%` | `Runaway%` | `MeanStopBeat` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in rows_to_show:
        cl = m["closed_loop"]
        lines.append(
            f"| `{m['step']}` | `{cl['k_simplex_rerank']}` | `{_fmt_f3(cl['mean_rt_cos'])}` | "
            f"`{_fmt_f3(cl['gen_vs_gt_zgod_cos'])}` | `{_fmt_pct(cl['val_closed_loop_sem_r1'])}` | "
            f"`{_fmt_pct(cl['entity_recall'])}` | `{_fmt_pct(cl['distinct_bigram_ratio'])}` | "
            f"`{_fmt_pct(cl['adj_beat_echo_rate'])}` | `{_fmt_pct(cl['non_stutter'])}` | "
            f"`{_fmt_pct(cl['utf8_valid_rate'])}` | `{_fmt_pct(cl['runaway_rate'])}` | "
            f"`{cl['mean_stop_beat']:.2f}` |"
        )

    lines += [
        "",
        "## 3. Side-by-Side Unseen Val Natural Closed-Loop Responses & Beat Traces (12 Stratified QA / Dialogue / Code)",
        "",
    ]
    for ex in eval_payload.get("examples_12", []):
        p_clean = ex["prompt"].replace("\n", " / ")
        ref_clean = ex["reference_target"].replace("\n", " / ")
        gen_clean = ex["generated_natural_turn"].replace("\n", " / ")
        stop_tag = f"stop@b{ex['stop_beat']}" if ex["turn_stopped"] else f"cap@b{ex['stop_beat']}"
        lines.append(f"### Example #{ex['example_idx']} (`{ex['domain']}` | `{ex['doc_id']}`)")
        lines.append(f"- **Prompt**: `{p_clean}`")
        lines.append(f"- **Reference Target**: `{ref_clean}`")
        lines.append(f"- **Bicameral Natural Turn (`{stop_tag}`)**: `{gen_clean}`")
        lines.append(f"  - *Beat Trace*: `{ex['beat_trace']}`")
        lines.append("")

    return "\n".join(lines)


@torch.no_grad()
def run_milestone_eval_v5(
    step: int,
    planner: Phase5V5RightBrain,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    cal_enc: Dict[str, Any],
    val_enc: Dict[str, Any],
    cl_prompts: List[Dict[str, Any]],
    sampler: OmniHierarchicalChainSampler,
    whitener_info: Dict[str, float],
    prior_milestones: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    elapsed_s: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Calibrate stop thresholds on train calibration chains, evaluate Val chains + closed loop, and write reports."""
    planner.eval()
    cal_bnd = _collect_boundary_probs_v5(planner, cal_enc, device)
    bs_thr, cal_bs_f1 = _best_f1_threshold(cal_bnd["bs_probs"], cal_bnd["bs_tgts"])
    ts_thr, cal_ts_f1 = _best_f1_threshold(cal_bnd["ts_probs"], cal_bnd["ts_tgts"])

    flow_steps = 4 if int(left_bundle.get("config", {}).get("num_rounds", 4)) <= 2 else 8
    rb_val = evaluate_right_brain_val_chains(
        planner=planner,
        val_enc=val_enc,
        bs_thr=bs_thr,
        ts_thr=ts_thr,
        device=device,
        flow_steps=flow_steps,
        seed=int(args.seed),
    )
    cl_metrics, examples_12 = evaluate_bicameral_closed_loop_v5(
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        prompts=cl_prompts,
        bs_thr=bs_thr,
        ts_thr=ts_thr,
        args=args,
        device=device,
    )

    payload: Dict[str, Any] = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "beat_stop_threshold": float(bs_thr),
        "turn_stop_threshold": float(ts_thr),
        "train_cal_beat_stop_f1": float(cal_bs_f1),
        "train_cal_turn_stop_f1": float(cal_ts_f1),
        "dedup_removed": int(sampler.dedup_removed),
        "dedup_removed_omni_jsonl": int(sampler.dedup_removed_omni_jsonl),
        "dedup_removed_50k": int(sampler.dedup_removed_50k),
        "right_brain_val": rb_val,
        "closed_loop": cl_metrics,
        "examples_12": examples_12,
    }

    eval_json_path = os.path.join(args.out_dir, f"eval_step_{step:06d}.json")
    eval_md_path = os.path.join(args.out_dir, f"eval_step_{step:06d}.md")
    _atomic_write_json(eval_json_path, payload)
    md_text = format_phase5_v5_1p6m_markdown(
        payload,
        prior_milestones,
        whitener_info,
        title="Phase 5 v5-1.6M Mid-Run Milestone Evaluation (#101)",
    )
    _atomic_write_text(eval_md_path, md_text)

    print(
        f"[EVAL step {step}] micro_raw={rb_val['micro_top1_raw_cos']:.3f}/bo4={rb_val['micro_best4_raw_cos']:.3f} "
        f"hit075={_fmt_pct(rb_val['funnel_hit_075'])} intraR@1={_fmt_pct(rb_val['confounded_intra_doc_r1'])} "
        f"progAUC={rb_val['same_doc_progression_auc']:.3f} beatF1={rb_val['beat_stop_f1']:.3f} "
        f"turnF1={rb_val['turn_stop_f1']:.3f} | ClosedLoop(K={args.k_simplex_rerank}): "
        f"RT={cl_metrics['mean_rt_cos']:.3f} GenGT={cl_metrics['gen_vs_gt_zgod_cos']:.3f} "
        f"SemR@1={_fmt_pct(cl_metrics['val_closed_loop_sem_r1'])} EntRec={_fmt_pct(cl_metrics['entity_recall'])} "
        f"NonStut={_fmt_pct(cl_metrics['non_stutter'])} UTF8={_fmt_pct(cl_metrics['utf8_valid_rate'])} "
        f"Runaway={_fmt_pct(cl_metrics['runaway_rate'])}",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 5. Atomic Rolling Resume & Main 100k Training Loop
# ---------------------------------------------------------------------------


def _compute_planner_mode_entropy(planner: DualRateMambaPlannerV5) -> float:
    probs = planner.micro_flow_head.branch_load_ema.detach().float().clamp(min=1e-6)
    probs = probs / probs.sum().clamp(min=1e-6)
    return float(-(probs * torch.log(probs)).sum().item())


def _save_resume_ckpt_v5(
    resume_path: str,
    step: int,
    steps: int,
    planner: Phase5V5RightBrain,
    optimizer: torch.optim.Optimizer,
    beat_stop_threshold: float,
    turn_stop_threshold: float,
    history: List[Dict[str, float]],
    eval_milestones: List[Dict[str, Any]],
    elapsed_s: float,
    py_rng: random.Random,
    device: torch.device,
    py_rng_state_override: Optional[Any] = None,
) -> None:
    _sync_if_cuda(device)
    os.makedirs(os.path.dirname(resume_path) or ".", exist_ok=True)
    py_state = py_rng.getstate() if py_rng_state_override is None else py_rng_state_override
    rng_state: Dict[str, Any] = {
        "device_type": device.type,
        "cpu_rng_state": torch.get_rng_state(),
        "py_rng_state": py_state,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        rng_state["cuda_rng_state"] = torch.cuda.get_rng_state(device)

    cfg = planner.get_config()
    cfg["beat_stop_threshold"] = float(beat_stop_threshold)
    cfg["turn_stop_threshold"] = float(turn_stop_threshold)

    tmp_path = f"{resume_path}.tmp"
    torch.save(
        {
            "step": int(step),
            "steps": int(steps),
            "planner_state_dict": {k: v.detach().cpu() for k, v in planner.state_dict().items()},
            "optimizer_state_dict": _move_state_to_cpu(optimizer.state_dict()),
            "config": cfg,
            "beat_stop_threshold": float(beat_stop_threshold),
            "turn_stop_threshold": float(turn_stop_threshold),
            "history": history,
            "eval_milestones": eval_milestones,
            "elapsed_s": float(elapsed_s),
            "py_rng_state": py_state,
            "rng_state": rng_state,
        },
        tmp_path,
    )
    os.replace(tmp_path, resume_path)


def train_phase5_v5_1p6m(
    planner: Phase5V5RightBrain,
    left_bundle: Dict[str, Any],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    sampler: OmniHierarchicalChainSampler,
    cal_enc: Dict[str, Any],
    val_enc: Dict[str, Any],
    cl_prompts: List[Dict[str, Any]],
    whitener_info: Dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Train Phase5V5RightBrain with BF16 AMP, grad_accum, 500-step atomic resume & milestone bicameral evals."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    grad_accum = max(1, int(args.grad_accum))
    optimizer = torch.optim.AdamW(
        planner.parameters(),
        lr=float(args.lr),
        weight_decay=1e-2,
        betas=(0.9, 0.98),
        eps=1e-6,
    )
    amp_ctx, _ = get_amp_context(device)
    py_rng = random.Random(int(args.seed))

    left_g_mean = left_bundle["stats"]["g_mean"].detach().to(device=device, dtype=torch.float32)
    left_g_std = left_bundle["stats"]["g_std"].detach().to(device=device, dtype=torch.float32)

    resume_path = os.path.join(args.out_dir, "resume_phase5_v5_1p6m.pt")
    start_step = 0
    history: List[Dict[str, float]] = []
    eval_milestones: List[Dict[str, Any]] = []
    elapsed_prior_s = 0.0
    cur_bs_thr = 0.50
    cur_ts_thr = 0.50

    if os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        planner.load_state_dict(ckpt["planner_state_dict"], strict=True)
        # Re-enforce bit-exact #098 Left-Brain coordinate lock after loading checkpoint
        planner.whitener.g_mean.copy_(left_g_mean)
        planner.whitener.g_std.copy_(left_g_std)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        history = list(ckpt.get("history", []))
        eval_milestones = list(ckpt.get("eval_milestones", []))
        elapsed_prior_s = float(ckpt.get("elapsed_s", 0.0))
        cur_bs_thr = float(ckpt.get("beat_stop_threshold", 0.50))
        cur_ts_thr = float(ckpt.get("turn_stop_threshold", 0.50))

        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict):
            if "py_rng_state" in rng_state:
                py_rng.setstate(rng_state["py_rng_state"])
            if rng_state.get("device_type") == device.type:
                if "cpu_rng_state" in rng_state:
                    torch.set_rng_state(rng_state["cpu_rng_state"].cpu().to(torch.uint8))
                if (
                    device.type == "cuda"
                    and "cuda_rng_state" in rng_state
                    and torch.cuda.is_available()
                ):
                    torch.cuda.set_rng_state(
                        rng_state["cuda_rng_state"].cpu().to(torch.uint8), device
                    )
        elif "py_rng_state" in ckpt:
            py_rng.setstate(ckpt["py_rng_state"])
        print(
            f"[RESUME] Loaded phase5_v5_1p6m from step {start_step}/{args.steps} "
            f"(bs_thr={cur_bs_thr:.2f}, ts_thr={cur_ts_thr:.2f})",
            flush=True,
        )

    planner.train()
    last_eval_payload: Optional[Dict[str, Any]] = (
        eval_milestones[-1] if eval_milestones else None
    )
    t0 = time.perf_counter()
    t_win = t0
    win_steps = 0

    latest_consumed_py_rng_state = py_rng.getstate()
    prefetch_workers = int(getattr(args, "prefetch_workers", 2))
    prefetch_batches = int(getattr(args, "prefetch_batches", 4))
    prefetcher: Optional[BatchPrefetcher] = None
    if start_step < int(args.steps):
        prefetcher = BatchPrefetcher(
            sampler=sampler,
            batch_size=int(args.batch_size),
            py_rng=py_rng,
            num_workers=prefetch_workers,
            prefetch_batches=prefetch_batches,
        )

    try:
        for step in range(start_step + 1, int(args.steps) + 1):
            cur_lr = _warmup_cosine_lr(
                step - 1,
                int(args.steps),
                float(args.lr),
                float(args.min_lr),
                int(args.warmup_steps),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            acc_metrics: Dict[str, float] = {}
            for _ in range(grad_accum):
                assert prefetcher is not None
                raw_batch, latest_consumed_py_rng_state = prefetcher.next_batch()
                enc_batch = encode_hierarchical_batch(
                    encoder=encoder,
                    whitener=planner.whitener,
                    batch=raw_batch,
                    pad_id=pad_id,
                    device=device,
                )
                with amp_ctx:
                    loss, metrics = planner.compute_loss(
                        ctx_z_raw=enc_batch["ctx_z_raw"],
                        sent_macro_z_raw=enc_batch["sent_macro_z_raw"],
                        sent_valid=enc_batch["sent_valid"],
                        beat_z_raw=enc_batch["beat_z_raw"],
                        beat_valid=enc_batch["beat_valid"],
                        knowledge_pool=enc_batch["knowledge_pool"],
                        beat_target_ids=enc_batch["beat_target_ids"],
                        beat_target_mask=enc_batch["beat_target_mask"],
                        scheduled_cavity_rollout_prob=float(args.scheduled_cavity_rollout_prob),
                        vocab_size=int(encoder.vocab_size),
                        turn_ends_at_last_sent=enc_batch["turn_ends_at_last_sent"],
                    )
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(
                        f"Non-finite loss at step {step}: {float(loss.detach().item())}"
                    )
                (loss / float(grad_accum)).backward()
                for mk, mv in metrics.items():
                    acc_metrics[mk] = acc_metrics.get(mk, 0.0) + float(mv) / float(grad_accum)

            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
            optimizer.step()
            win_steps += 1

            if step in (1, 50) or (step % 100 == 0) or (step == int(args.steps)):
                _sync_if_cuda(device)
                now = time.perf_counter()
                elapsed_now = elapsed_prior_s + float(now - t0)
                steps_per_s = float(win_steps) / max(float(now - t_win), 1e-6)
                mode_ent = _compute_planner_mode_entropy(planner)
                row = {
                    "step": float(step),
                    "lr": float(cur_lr),
                    "steps_per_s": steps_per_s,
                    "elapsed_s": elapsed_now,
                    "mode_ent": mode_ent,
                }
                row.update(acc_metrics)
                history.append(row)
                print(
                    f"[p5_v5_1p6m] step {step}/{args.steps} | loss_total={row['loss_total']:.4f} "
                    f"micro_flow={row['loss_micro_flow']:.4f} micro_nce={row['loss_micro_nce']:.4f} "
                    f"macro_flow={row['loss_macro_flow']:.4f} macro_nce={row['loss_macro_nce']:.4f} "
                    f"beat_stop={row['loss_beat_stop']:.4f} turn_stop={row['loss_turn_stop']:.4f} "
                    f"sel={row['loss_selector']:.4f} mode_ent={mode_ent:.3f} "
                    f"lr={cur_lr:.2e} {steps_per_s:.2f} steps/s ({elapsed_now:.1f}s)",
                    flush=True,
                )
                t_win = now
                win_steps = 0

            first_ev = int(getattr(args, "first_eval_step", 0))
            eval_ev = int(args.eval_every)
            is_eval_step = (
                (first_ev > 0 and step == first_ev)
                or (eval_ev > 0 and (step % eval_ev == 0))
                or (step == int(args.steps))
            )
            if is_eval_step:
                elapsed_now = elapsed_prior_s + float(time.perf_counter() - t0)
                ev_payload = run_milestone_eval_v5(
                    step=step,
                    planner=planner,
                    left_bundle=left_bundle,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    cal_enc=cal_enc,
                    val_enc=val_enc,
                    cl_prompts=cl_prompts,
                    sampler=sampler,
                    whitener_info=whitener_info,
                    prior_milestones=eval_milestones,
                    args=args,
                    elapsed_s=elapsed_now,
                    device=device,
                )
                eval_milestones.append(ev_payload)
                last_eval_payload = ev_payload
                cur_bs_thr = float(ev_payload["beat_stop_threshold"])
                cur_ts_thr = float(ev_payload["turn_stop_threshold"])
                planner.train()
                t_win = time.perf_counter()
                win_steps = 0

            if int(args.save_every) > 0 and (step % int(args.save_every) == 0):
                _save_resume_ckpt_v5(
                    resume_path=resume_path,
                    step=step,
                    steps=int(args.steps),
                    planner=planner,
                    optimizer=optimizer,
                    beat_stop_threshold=cur_bs_thr,
                    turn_stop_threshold=cur_ts_thr,
                    history=history,
                    eval_milestones=eval_milestones,
                    elapsed_s=elapsed_prior_s + float(time.perf_counter() - t0),
                    py_rng=py_rng,
                    device=device,
                    py_rng_state_override=latest_consumed_py_rng_state,
                )
    finally:
        if prefetcher is not None:
            prefetcher.close()

    total_elapsed = elapsed_prior_s + float(time.perf_counter() - t0)
    if last_eval_payload is None or int(last_eval_payload.get("step", -1)) != int(args.steps):
        ev_payload = run_milestone_eval_v5(
            step=int(args.steps),
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            cal_enc=cal_enc,
            val_enc=val_enc,
            cl_prompts=cl_prompts,
            sampler=sampler,
            whitener_info=whitener_info,
            prior_milestones=eval_milestones,
            args=args,
            elapsed_s=total_elapsed,
            device=device,
        )
        eval_milestones.append(ev_payload)
        last_eval_payload = ev_payload
        cur_bs_thr = float(ev_payload["beat_stop_threshold"])
        cur_ts_thr = float(ev_payload["turn_stop_threshold"])

    planner.eval()
    return {
        "history": history,
        "eval_milestones": eval_milestones,
        "final_eval": last_eval_payload,
        "beat_stop_threshold": float(cur_bs_thr),
        "turn_stop_threshold": float(cur_ts_thr),
        "train_seconds": float(total_elapsed),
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
    left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

    sampler = OmniHierarchicalChainSampler(
        tokenizer=tokenizer,
        omni_jsonl_path=args.omni_jsonl_path,
        val_corpus_path=args.val_corpus_path,
        mix_50k_prob=args.mix_50k_prob,
        max_sentences=args.max_sentences,
        max_beats_per_sent=args.max_beats_per_sent,
        max_kb_spans=args.max_kb_spans,
        kb_span_tokens=args.kb_span_tokens,
        target_chunk_tokens=args.target_chunk_tokens,
        max_chunk_tokens=args.max_chunk_tokens,
        max_sent_chars=args.max_sent_chars,
        max_ctx_len=args.max_ctx_len,
        max_active_len=args.max_active_len,
        max_train_rows=args.max_train_rows,
        seed=args.seed,
    )
    print(
        f"[DATA] omni_jsonl={len(sampler.omni_pairs)} | train_50k={len(sampler.train_50k_pairs)} "
        f"(chained_50k={len(sampler.train_50k_chained_pairs)}) | val={len(sampler.val_recs)} | "
        f"dedup_removed={sampler.dedup_removed} "
        f"(omni_jsonl={sampler.dedup_removed_omni_jsonl}, 50k={sampler.dedup_removed_50k})",
        flush=True,
    )

    planner = Phase5V5RightBrain(
        d_z=int(encoder.z_dim),
        d_mamba=int(args.d_mamba),
        cond_dim=int(args.cond_dim),
        principal_rank=int(args.principal_rank),
        num_modes=int(args.num_modes),
        num_macro_layers=int(args.num_macro_layers),
        num_micro_layers=int(args.num_micro_layers),
        num_flow_layers=int(args.num_flow_layers),
        train_ode_steps=int(args.train_ode_steps),
        max_beats_per_sent=max(16, int(args.max_beats_per_sent)),
        use_fuel_gauge=True,
        flat_single_rate=False,
    ).to(device)

    whitener_info = calibrate_or_load_whitener_v5(
        whitener=planner.whitener,
        left_bundle=left_bundle,
        sampler=sampler,
        encoder=encoder,
        pad_id=pad_id,
        out_dir=args.out_dir,
        principal_stats_samples=int(args.principal_stats_samples),
        batch_size=int(args.batch_size),
        device=device,
        seed=int(args.seed),
    )
    print(
        f"[WHITENER] Left-Brain coordinate lock OK (format={left_bundle['format']}) | "
        f"Principal-{planner.principal_rank} EVR={whitener_info['explained_var_ratio']*100:.1f}% "
        f"PR={whitener_info['participation_ratio']:.2f} "
        f"ortho_err={whitener_info['ortho_max_err']:.2e}",
        flush=True,
    )

    # Pre-encode deterministic train-calibration chains & unseen Val chains once
    n_cal = min(128, max(8, int(args.eval_val_chains) // 2))
    cal_raw = sampler.sample_chain_batch(n_cal, random.Random(int(args.seed) + 7001))
    cal_enc = encode_hierarchical_batch(encoder, planner.whitener, cal_raw, pad_id, device)

    val_raw_batch = _build_val_eval_batch(sampler.val_recs, tokenizer, args)
    val_enc = encode_hierarchical_batch(encoder, planner.whitener, val_raw_batch, pad_id, device)
    cl_prompts = _select_stratified_val_closed_loop_prompts(
        sampler.val_recs, tokenizer, n_prompts=int(args.eval_closed_loop_prompts)
    )

    tr_res = train_phase5_v5_1p6m(
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        sampler=sampler,
        cal_enc=cal_enc,
        val_enc=val_enc,
        cl_prompts=cl_prompts,
        whitener_info=whitener_info,
        args=args,
        device=device,
    )
    final_eval = tr_res["final_eval"]

    config_extra: Dict[str, Any] = {
        "task": "train_phase5_v5_right_brain_1p6m_101",
        "beat_stop_threshold": float(tr_res["beat_stop_threshold"]),
        "turn_stop_threshold": float(tr_res["turn_stop_threshold"]),
        "p1_ckpt": str(args.p1_ckpt),
        "p4_ckpt": str(args.p4_ckpt),
        "p4_format": str(left_bundle["format"]),
        "mix_50k_prob": float(args.mix_50k_prob),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": float(args.warmup_steps),
        "max_sentences": int(args.max_sentences),
        "sampler_max_beats_per_sent": int(args.max_beats_per_sent),
        "max_kb_spans": int(args.max_kb_spans),
        "kb_span_tokens": int(args.kb_span_tokens),
        "target_chunk_tokens": int(args.target_chunk_tokens),
        "max_chunk_tokens": int(args.max_chunk_tokens),
        "max_sent_chars": int(args.max_sent_chars),
        "max_ctx_len": int(args.max_ctx_len),
        "max_active_len": int(args.max_active_len),
        "scheduled_cavity_rollout_prob": float(args.scheduled_cavity_rollout_prob),
        "k_simplex_rerank": int(args.k_simplex_rerank),
        "dedup_removed": int(sampler.dedup_removed),
        "dedup_removed_omni_jsonl": int(sampler.dedup_removed_omni_jsonl),
        "dedup_removed_50k": int(sampler.dedup_removed_50k),
        "principal_explained_var_ratio": float(whitener_info["explained_var_ratio"]),
        "principal_participation_ratio": float(whitener_info["participation_ratio"]),
        "final_eval": {
            "step": final_eval["step"],
            "right_brain_val": final_eval["right_brain_val"],
            "closed_loop": final_eval["closed_loop"],
        },
    }
    sf_path, cfg_path = export_phase5_v5_safetensors(
        out_dir=args.out_dir,
        planner=planner,
        config_extra=config_extra,
        filename_stem="phase5_v5_right_brain_1p6m",
    )

    report: Dict[str, Any] = {
        "task": "train_phase5_v5_right_brain_1p6m_101",
        "uses_h_perp_slots": False,
        "num_sem_slots": 0,
        "device": str(device),
        "p1_ckpt": args.p1_ckpt,
        "p4_ckpt": args.p4_ckpt,
        "p4_format": left_bundle["format"],
        "val_corpus_source": sampler.val_corpus_source,
        "omni_jsonl_path": args.omni_jsonl_path,
        "n_omni_pairs": len(sampler.omni_pairs),
        "n_train_50k_pairs": len(sampler.train_50k_pairs),
        "n_train_50k_chained_pairs": len(sampler.train_50k_chained_pairs),
        "n_val_recs": len(sampler.val_recs),
        "dedup_removed": int(sampler.dedup_removed),
        "dedup_removed_omni_jsonl": int(sampler.dedup_removed_omni_jsonl),
        "dedup_removed_50k": int(sampler.dedup_removed_50k),
        "whitener_info": whitener_info,
        "beat_stop_threshold": float(tr_res["beat_stop_threshold"]),
        "turn_stop_threshold": float(tr_res["turn_stop_threshold"]),
        "args": vars(args),
        "train_seconds": float(tr_res["train_seconds"]),
        "history": tr_res["history"],
        "eval_milestones": tr_res["eval_milestones"],
        "final_eval": final_eval,
        "safetensors_path": sf_path,
        "config_path": cfg_path,
    }

    report_json_path = os.path.join(args.out_dir, "phase5_v5_1p6m_report.json")
    report_md_path = os.path.join(args.out_dir, "phase5_v5_1p6m_report.md")
    _atomic_write_json(report_json_path, report)
    report_md = format_phase5_v5_1p6m_markdown(
        final_eval,
        tr_res["eval_milestones"],
        whitener_info,
        title="Phase 5 v5-1.6M Pure-z_god Bicameral Right-Brain Final Report (#101)",
    )
    _atomic_write_text(report_md_path, report_md)
    print(
        f"[DONE] Report: {report_json_path}, {report_md_path} | Weights: {sf_path}, {cfg_path}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
