#!/usr/bin/env python3
"""Phase 4 v4.5 Single-Weight Bilingual Coarse-Conditioned Left-Brain Trainer (#120).

Warm-starts `#118` `phase4_v44_coarse_left_brain.safetensors` (`SimplexFlowBrocaV43`,
8L, d_flow=512, 8H, stabilize_bf16=True) + `AnchorV4ChunkLengthPredictor` on an exact
50%/25%/25% single-weight rebalanced mixture:
  - 50% Clean online bilingual beats (`70% k=1024 / 18% k=128 / 12% k=64` -> 35% exact k=1024)
  - 25% Calibrated coarse-degraded online bilingual beats (`40% k=64 / 60% k=128`)
  - 25% Real filtered v6 Chinese GTA beats (`65% k=128 / 25% k=64 / 10% k=1024`, reusing v44 cache)

Key `#120` upgrades:
  - Bilingual whole-word phrase chunking (`ZH <= 12`, `EN <= 36`, `max_canvas_len=40`, `max_target_len=120`)
  - Per-row `len_loss_weights` (`2.5` on clean `k=1024`, `1.0` on coarse/degraded/GTA; `z_chunk_clean_wht=None`)
  - Sharp alnum/digit pointer copy (`boost_alnum_ptr=True`, `ptr_loss_scale=1.5`)
  - 5-Gate Bilingual Scorecard with Step-0 baseline, atomic resume & unified `.safetensors` (`pca.*`) export.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import is_cjk_dominant, split_into_bilingual_micro_chunks
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5, _fp32_guard
from model.phase5_v6_reasoning_deltanet import load_phase5_v6_planner
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _move_state_to_cpu,
    _slice_active_ids,
    _spherical_mix_batched,
    _sync_if_cuda,
    build_full_sentence_cache,
    encode_ctx_batch,
    encode_raw_char_ids,
    encode_real_active_ctx,
    get_amp_context,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    pack_id_sequences,
    resolve_device,
    set_seed,
)
from training.phase4_v44_coarse_utils import (
    GTAShardDataset,
    PrincipalSubspaceBasis,
    apply_calibrated_coarse_degradation,
    warm_start_from_p4_safetensors,
)
from training.phase4_v45_eval_suite import evaluate_v45_five_gates, format_v45_markdown_report
from training.train_phase4_v43_simplex_1p6m_cuda import (
    _atomic_write_json,
    _atomic_write_text,
    _split_long_target_into_turns,
    _warmup_cosine_lr,
    build_simplex_1p6m_models,
)
from training.train_phase4_v44_coarse_left_brain_cuda import (
    _sample_clamped_ks,
    compute_mixed_sub_counts,
)

CLEAN_K_PROBS_V45: Dict[int, float] = {1024: 0.70, 128: 0.18, 64: 0.12}
DEG_K_PROBS_V45: Dict[int, float] = {64: 0.40, 128: 0.60}
GTA_K_PROBS_V45: Dict[int, float] = {128: 0.65, 64: 0.25, 1024: 0.10}

_PROD_DEFAULTS: Dict[str, int] = {
    "steps": 10000,
    "batch_size": 64,
    "grad_accum": 4,
    "eval_val_n": 200,
    "final_eval_val_n": 600,
    "eval_gta_n": 128,
    "eval_en_n": 128,
    "swap_n": 64,
    "k_rerank": 4,
    "num_rounds": 4,
    "ode_steps_per_round": 6,
    "save_every": 1000,
    "eval_every": 2500,
}

_SMOKE_DEFAULTS: Dict[str, int] = {
    "steps": 2,
    "batch_size": 6,
    "grad_accum": 1,
    "eval_val_n": 4,
    "final_eval_val_n": 4,
    "eval_gta_n": 4,
    "eval_en_n": 4,
    "swap_n": 4,
    "k_rerank": 2,
    "num_rounds": 2,
    "ode_steps_per_round": 2,
    "save_every": 1,
    "eval_every": 2,
}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v4.5 Bilingual Coarse Left-Brain Trainer (#120)")
    str_flags = (
        ("--p1_ckpt", "checkpoints/p1_v3/charencoder_pt_v3_best"),
        ("--p4_ckpt", "checkpoints/p4_v44_coarse_left_brain/phase4_v44_coarse_left_brain.safetensors"),
        ("--gta_cache_dir", "checkpoints/p4_v44_gta_cache"),
        ("--v6_ckpt", None),
        ("--omni_jsonl_path", None),
        ("--val_corpus_path", None),
        ("--out_dir", "checkpoints/phase4_v45_bilingual_coarse_left_brain"),
        ("--device", "auto"),
    )
    flt_flags = (
        ("--lr", 6e-5),
        ("--min_lr", 1e-5),
        ("--clean_ratio", 0.50),
        ("--deg_ratio", 0.25),
        ("--gta_ratio", 0.25),
        ("--en_online_ratio", 0.45),
        ("--clean_k1024_len_weight", 2.5),
        ("--ptr_loss_scale", 1.5),
        ("--en_lexicon_penalty_weight", 0.15),
        ("--macro_dropout", 0.35),
        ("--stutter_weight", 15.0),
        ("--locked_corrupt_prob", 0.12),
        ("--l_ref_jitter_prob", 0.10),
        ("--warm_start_t", 0.35),
    )
    for flag, dval in str_flags:
        p.add_argument(flag, type=str, default=dval)
    for flag, dval in flt_flags:
        p.add_argument(flag, type=float, default=dval)
    for flag, dval in (
        ("--warmup_steps", 500),
        ("--max_train_rows", 0),
        ("--seed", 42),
        ("--n_layers", 8),
        ("--d_flow", 512),
        ("--n_heads", 8),
    ):
        p.add_argument(flag, type=int, default=dval)
    for k in _PROD_DEFAULTS:
        p.add_argument(f"--{k}", type=int, default=None)

    p.add_argument("--boost_alnum_ptr", dest="boost_alnum_ptr", action="store_true", default=True)
    p.add_argument("--no_boost_alnum_ptr", dest="boost_alnum_ptr", action="store_false")
    p.add_argument("--whole_word_lock", dest="whole_word_lock", action="store_true", default=True)
    p.add_argument("--no_whole_word_lock", dest="whole_word_lock", action="store_false")
    p.add_argument("--eval_step_0", dest="eval_step_0", action="store_true", default=True)
    p.add_argument("--no_eval_step_0", dest="eval_step_0", action="store_false")
    p.add_argument("--smoke", action="store_true")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    args = build_arg_parser().parse_args(argv)
    for k, v in (_SMOKE_DEFAULTS if args.smoke else _PROD_DEFAULTS).items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.stabilize_bf16 = True
    args.target_zh_tokens = 10
    args.max_zh_tokens = 12
    args.target_en_tokens = 28
    args.max_en_tokens = 36
    args.max_canvas_len = 40
    args.canvas_margin = 4
    args.max_target_len = 120
    args.max_ctx_len = 96
    args.max_active_len = 192
    args.mix_50k_prob = 0.20
    args.full_mask_prob = 0.30
    return args


class OmniBilingualBeatSampler:
    """Bilingual Omni JSONL + 50k online beat sampler with strict Val-1000 exact + turn-level dedup."""

    def __init__(
        self,
        tokenizer: Any,
        val_corpus_path: Optional[str] = None,
        omni_jsonl_path: Optional[str] = None,
        target_zh_tokens: int = 10,
        max_zh_tokens: int = 12,
        target_en_tokens: int = 28,
        max_en_tokens: int = 36,
        max_target_len: int = 120,
        max_ctx_len: int = 96,
        max_active_len: int = 192,
        max_train_rows: int = 0,
        seed: int = 42,
        mix_50k_prob: float = 0.20,
        en_online_ratio: float = 0.45,
    ) -> None:
        self.tokenizer = tokenizer
        self.pad_id = int(tokenizer.pad_token_id)
        self.target_zh_tokens = int(target_zh_tokens)
        self.max_zh_tokens = int(max_zh_tokens)
        self.target_en_tokens = int(target_en_tokens)
        self.max_en_tokens = int(max_en_tokens)
        self.max_target_len = int(max_target_len)
        self.max_ctx_len = int(max_ctx_len)
        self.max_active_len = int(max_active_len)
        self.mix_50k_prob = float(mix_50k_prob)
        self.en_online_ratio = float(en_online_ratio)

        splits, self.val_corpus_source = load_corpus_splits(
            corpus_path=val_corpus_path, max_train_samples=50000, max_val_samples=1000, seed=int(seed),
        )
        self.val_recs: List[dict] = list(splits["val"])

        # Strict exact + turn-level Val-1000 exclusion set
        self.val_exclude: set[str] = set()
        for r in self.val_recs:
            vt = str(r.get("target_text", "") or "").strip()
            if not vt:
                continue
            self.val_exclude.add(vt)
            for seg in _split_long_target_into_turns(vt, self.max_target_len):
                s_strip = seg.strip()
                if s_strip:
                    self.val_exclude.add(s_strip)

        self.zh_omni_pairs: List[Tuple[str, str]] = []
        self.en_omni_pairs: List[Tuple[str, str]] = []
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
                        if is_cjk_dominant(seg):
                            self.zh_omni_pairs.append((ctx_m, seg))
                        else:
                            self.en_omni_pairs.append((ctx_m, seg))
                        clean_priors.append(seg)

        self.zh_50k_pairs: List[Tuple[str, str]] = []
        self.en_50k_pairs: List[Tuple[str, str]] = []
        self.dedup_removed_50k: int = 0
        for r in splits["train"]:
            prompt = str(r.get("ctx_text", "") or "")
            raw_tgt = str(r.get("target_text", "") or "")
            if not raw_tgt:
                continue
            if raw_tgt.strip() in self.val_exclude:
                self.dedup_removed_50k += 1
                continue
            segs = _split_long_target_into_turns(raw_tgt, self.max_target_len)
            clean_priors = []
            for seg in segs:
                if not (4 <= len(seg) <= self.max_target_len):
                    continue
                if seg.strip() in self.val_exclude:
                    self.dedup_removed_50k += 1
                    continue
                prior_turns = "".join(clean_priors)
                ctx_m = f"{prompt}\n{prior_turns}".strip() if (prompt and prior_turns) else (prompt or prior_turns)
                if is_cjk_dominant(seg):
                    self.zh_50k_pairs.append((ctx_m, seg))
                else:
                    self.en_50k_pairs.append((ctx_m, seg))
                clean_priors.append(seg)

        self.zh_pairs: List[Tuple[str, str]] = self.zh_omni_pairs + self.zh_50k_pairs
        self.en_pairs: List[Tuple[str, str]] = self.en_omni_pairs + self.en_50k_pairs
        self.dedup_removed: int = self.dedup_removed_omni_jsonl + self.dedup_removed_50k

        if not self.zh_pairs and not self.en_pairs:
            raise ValueError("OmniBilingualBeatSampler has zero valid training pairs after filtering/dedup.")

    def _pick_pair(self, gen: random.Random) -> Tuple[str, str, bool]:
        has_zh = len(self.zh_pairs) > 0
        has_en = len(self.en_pairs) > 0
        want_en = (has_en and not has_zh) or (has_en and has_zh and gen.random() < self.en_online_ratio)
        if want_en:
            has_o, has_5 = len(self.en_omni_pairs) > 0, len(self.en_50k_pairs) > 0
            use_50k = (has_5 and not has_o) or (has_5 and has_o and gen.random() < self.mix_50k_prob)
            pool = self.en_50k_pairs if use_50k else self.en_omni_pairs
            ctx_t, tgt_t = pool[gen.randrange(len(pool))]
            return ctx_t, tgt_t, True
        has_o, has_5 = len(self.zh_omni_pairs) > 0, len(self.zh_50k_pairs) > 0
        use_50k = (has_5 and not has_o) or (has_5 and has_o and gen.random() < self.mix_50k_prob)
        pool = self.zh_50k_pairs if use_50k else self.zh_omni_pairs
        ctx_t, tgt_t = pool[gen.randrange(len(pool))]
        return ctx_t, tgt_t, False

    def sample_batch(self, batch_size: int, rng: Optional[random.Random] = None) -> Dict[str, Any]:
        """Sample a bilingual micro-chunk beat batch packed as CPU tensors (`tgt_ids` up to `max_en_tokens`)."""
        gen = rng if rng is not None else random.Random(42)
        bsz = int(batch_size)
        head_keep = min(112, (self.max_active_len * 7) // 12)
        tail_keep = self.max_active_len - head_keep

        tgt_seqs: List[List[int]] = []
        parent_seqs: List[List[int]] = []
        prefix_seqs: List[List[int]] = []
        beat_ks: List[int] = []
        is_en_flags: List[bool] = []
        active_ids = torch.full((bsz, self.max_active_len), self.pad_id, dtype=torch.long)
        target_texts: List[str] = []
        chunk_texts: List[str] = []

        for b in range(bsz):
            ctx_text, target_text, is_en = self._pick_pair(gen)
            chunks = split_into_bilingual_micro_chunks(
                target_text,
                self.tokenizer,
                target_zh_tokens=self.target_zh_tokens,
                max_zh_tokens=self.max_zh_tokens,
                target_en_tokens=self.target_en_tokens,
                max_en_tokens=self.max_en_tokens,
            )
            if not chunks:
                chunks = [target_text[: self.max_en_tokens] or " "]
            k = gen.randrange(len(chunks))
            ck = chunks[k]
            prefix_text = ctx_text + "".join(chunks[:k])

            tgt_seqs.append(encode_raw_char_ids(ck, self.tokenizer, max_len=self.max_en_tokens, from_tail=False))
            parent_seqs.append(encode_raw_char_ids(target_text, self.tokenizer, max_len=self.max_target_len, from_tail=False))
            prefix_seqs.append(encode_raw_char_ids(prefix_text, self.tokenizer, max_len=self.max_ctx_len, from_tail=True))
            beat_ks.append(min(k, 15))
            is_en_flags.append(is_en)
            target_texts.append(target_text)
            chunk_texts.append(ck)

            raw_act = self.tokenizer.encode(ctx_text or "", add_special_tokens=False)
            if raw_act:
                kept = (
                    raw_act
                    if len(raw_act) <= self.max_active_len
                    else (raw_act[:head_keep] + (raw_act[-tail_keep:] if tail_keep > 0 else []))
                )
                active_ids[b, : len(kept)] = torch.tensor(kept, dtype=torch.long)

        tgt_ids, tgt_len = pack_id_sequences(tgt_seqs, max_len=self.max_en_tokens, pad_id=self.pad_id)
        parent_ids, _ = pack_id_sequences(parent_seqs, max_len=self.max_target_len, pad_id=self.pad_id)
        prefix_ids, _ = pack_id_sequences(prefix_seqs, max_len=self.max_ctx_len, pad_id=self.pad_id)
        return {
            "tgt_ids": tgt_ids,
            "tgt_len": tgt_len,
            "parent_ids": parent_ids,
            "prefix_ids": prefix_ids,
            "active_ids": active_ids,
            "beat_idx": torch.tensor(beat_ks, dtype=torch.long),
            "is_en": torch.tensor(is_en_flags, dtype=torch.bool),
            "target_texts": target_texts,
            "chunk_texts": chunk_texts,
        }


def _pad_and_cat_tgt_ids(
    tgt_list: Sequence[torch.Tensor], max_en_tokens: int, pad_id: int
) -> torch.Tensor:
    """Right-pad variable-width `tgt_ids` sub-batches (e.g., 12-tok GTA & 36-tok EN) to unified width <= max_en_tokens."""
    unified_l = min(int(max_en_tokens), max(int(t.size(1)) for t in tgt_list))
    padded = [
        F.pad(t, (0, unified_l - t.size(1)), value=int(pad_id))
        if t.size(1) < unified_l
        else t[:, :unified_l]
        for t in tgt_list
    ]
    return torch.cat(padded, dim=0)


@torch.no_grad()
def build_mixed_v45_batch(
    online_sampler: OmniBilingualBeatSampler,
    gta_dataset: GTAShardDataset,
    encoder: Any,
    tokenizer: Any,
    basis: PrincipalSubspaceBasis,
    whitener: PureZGodWhitenerV5,
    batch_size: int,
    clean_ratio: float = 0.50,
    deg_ratio: float = 0.25,
    gta_ratio: float = 0.25,
    macro_dropout: float = 0.35,
    clean_k1024_len_weight: float = 2.5,
    py_rng: Optional[random.Random] = None,
    device: torch.device = torch.device("cpu"),
    max_zh_tokens: int = 12,
    max_en_tokens: int = 36,
    max_ctx_len: int = 96,
    max_active_len: int = 192,
) -> Dict[str, Any]:
    """Build unified 50%/25%/25% single-weight bilingual coarse batch with per-row `len_loss_weights`."""
    rng = py_rng if py_rng is not None else random.Random(42)
    pad_id = int(tokenizer.pad_token_id)
    n_clean, n_deg, n_gta = compute_mixed_sub_counts(batch_size, clean_ratio, deg_ratio, gta_ratio)
    amp_ctx, _ = get_amp_context(device)

    tgt_ids_l: List[torch.Tensor] = []
    tgt_len_l: List[torch.Tensor] = []
    pfx_ids_l: List[torch.Tensor] = []
    act_ids_l: List[torch.Tensor] = []
    b_idx_l: List[torch.Tensor] = []
    z_ck_l: List[torch.Tensor] = []
    z_mc_l: List[torch.Tensor] = []
    len_w_l: List[torch.Tensor] = []
    is_c1024_l: List[torch.Tensor] = []
    n_clean_k1024 = 0

    n_online = n_clean + n_deg
    if n_online > 0:
        on_raw = online_sampler.sample_batch(n_online, rng)
        on_tgt = on_raw["tgt_ids"].to(device=device, dtype=torch.long, non_blocking=True)
        on_par = on_raw["parent_ids"].to(device=device, dtype=torch.long, non_blocking=True)
        with amp_ctx:
            z_ck_on = encoder.encode_dual(
                on_tgt, attention_mask=(on_tgt != pad_id).float(), return_hidden=False
            )["z_god"].float()
            z_mc_on = encoder.encode_dual(
                on_par, attention_mask=(on_par != pad_id).float(), return_hidden=False
            )["z_god"].float()
        z_ck_on_wht, z_mc_on_wht = whitener.whiten(z_ck_on), whitener.whiten(z_mc_on)

        if n_clean > 0:
            clean_ks = _sample_clamped_ks(n_clean, CLEAN_K_PROBS_V45, basis.d_z, rng)
            clean_kt = torch.tensor(clean_ks, dtype=torch.long)
            z_c_in = z_ck_on_wht[:n_clean]
            z_c_aug = torch.empty_like(z_c_in)
            with _fp32_guard(device):
                for kv in sorted(set(clean_ks)):
                    m = (clean_kt == kv).to(device)
                    if kv >= int(basis.d_z):
                        # Exact full-rank clean k=1024 vector (zero round-trip PCA drift)
                        z_c_aug[m] = z_c_in[m]
                    else:
                        z_c_aug[m] = basis.truncate_and_lift(z_c_in[m], kv, whitener)[1]
            is_c1024 = (clean_kt >= int(basis.d_z)).to(device)
            n_clean_k1024 = int(is_c1024.sum().item())
            w_clean = torch.where(
                is_c1024,
                torch.full((n_clean,), float(clean_k1024_len_weight), device=device, dtype=torch.float32),
                torch.ones((n_clean,), device=device, dtype=torch.float32),
            )
            z_ck_l.append(z_c_aug)
            z_mc_l.append(z_mc_on_wht[:n_clean])
            len_w_l.append(w_clean)
            is_c1024_l.append(is_c1024)

        if n_deg > 0:
            z_d_in, z_d_mac = z_ck_on_wht[n_clean:], z_mc_on_wht[n_clean:]
            act_d = on_raw["active_ids"][n_clean:].to(device=device, dtype=torch.long)
            act_m = act_d != pad_id
            has_row, z_pm_wht = act_m.any(dim=1), z_d_mac.clone()
            if bool(has_row.any()):
                eff_l = int(torch.nonzero(act_m.any(dim=0), as_tuple=False).max().item()) + 1
                with amp_ctx:
                    z_pm_raw = encoder.encode_dual(
                        act_d[has_row, :eff_l], attention_mask=act_m[has_row, :eff_l].float(), return_hidden=False
                    )["z_god"].float()
                z_pm_wht[has_row] = whitener.whiten(z_pm_raw)
            deg_ks = _sample_clamped_ks(n_deg, DEG_K_PROBS_V45, basis.d_z, rng)
            deg_kt = torch.tensor(deg_ks, dtype=torch.long)
            z_d_aug = torch.empty_like(z_d_in)
            with _fp32_guard(device):
                for kv in sorted(set(deg_ks)):
                    m = (deg_kt == kv).to(device)
                    z_d_aug[m] = apply_calibrated_coarse_degradation(
                        z_d_in[m], z_pm_wht[m], basis, whitener, kv,
                        pm_pull_range=(0.05, 0.35), cos_range=(0.45, 0.88), norm_scale_range=(0.98, 1.12),
                    )[1]
                z_d_mac_deg = _spherical_mix_batched(
                    z_d_mac, 0.50 + 0.50 * torch.rand((n_deg, 1), device=device, dtype=torch.float32)
                )
            z_ck_l.append(z_d_aug)
            z_mc_l.append(z_d_mac_deg)
            len_w_l.append(torch.ones((n_deg,), device=device, dtype=torch.float32))
            is_c1024_l.append(torch.zeros((n_deg,), device=device, dtype=torch.bool))

        tgt_ids_l.append(on_tgt)
        tgt_len_l.append(on_raw["tgt_len"].to(device, torch.long, non_blocking=True))
        pfx_ids_l.append(on_raw["prefix_ids"])
        act_ids_l.append(on_raw["active_ids"])
        b_idx_l.append(on_raw["beat_idx"].to(device, torch.long, non_blocking=True))

    if n_gta > 0:
        gb = gta_dataset.sample_batch(
            n_gta, tokenizer, whitener, basis, rng=rng, k_probs=GTA_K_PROBS_V45,
            max_chunk_tokens=max_zh_tokens, max_ctx_len=max_ctx_len, max_active_len=max_active_len, device=device,
        )
        tgt_ids_l.append(gb["tgt_ids"].to(device, torch.long, non_blocking=True))
        tgt_len_l.append(gb["tgt_len"].to(device, torch.long, non_blocking=True))
        pfx_ids_l.append(gb["prefix_ids"])
        act_ids_l.append(gb["active_ids"])
        b_idx_l.append(gb["beat_idx"].to(device, torch.long, non_blocking=True))
        z_ck_l.append(gb["z_chunk_aug_wht"])
        z_mc_l.append(gb["z_macro_wht"])
        len_w_l.append(torch.ones((n_gta,), device=device, dtype=torch.float32))
        is_c1024_l.append(torch.zeros((n_gta,), device=device, dtype=torch.bool))

    tgt_ids_cat = _pad_and_cat_tgt_ids(tgt_ids_l, max_en_tokens=max_en_tokens, pad_id=pad_id)
    tgt_len_cat = torch.cat(tgt_len_l, dim=0).clamp(min=1, max=int(tgt_ids_cat.size(1)))
    prefix_ids_cpu = torch.cat(pfx_ids_l, dim=0)
    active_ids_cpu = torch.cat(act_ids_l, dim=0)
    ctx_tokens, ctx_mask = encode_ctx_batch(encoder, prefix_ids_cpu, pad_id, device)
    a_tokens, _, a_mask = encode_real_active_ctx(encoder, active_ids_cpu, pad_id, device)
    a_ids = _slice_active_ids(active_ids_cpu, a_mask, pad_id, device)

    return {
        "tgt_ids": tgt_ids_cat,
        "tgt_len": tgt_len_cat,
        "beat_idx": torch.cat(b_idx_l, dim=0),
        "z_chunk_aug_wht": torch.cat(z_ck_l, dim=0),
        "z_macro_wht": torch.cat(z_mc_l, dim=0),
        "has_macro": (torch.rand(int(prefix_ids_cpu.size(0)), device=device) > float(macro_dropout)).float(),
        "len_loss_weights": torch.cat(len_w_l, dim=0),
        "is_clean_k1024": torch.cat(is_c1024_l, dim=0),
        "ctx_tokens": ctx_tokens,
        "ctx_mask": ctx_mask,
        "a_tokens": a_tokens,
        "a_ids": a_ids,
        "a_mask": a_mask,
        "counts": {"clean": n_clean, "clean_k1024": n_clean_k1024, "deg": n_deg, "gta": n_gta},
    }


def _save_v45_resume_ckpt(
    resume_path: str,
    step: int,
    steps: int,
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    optimizer: torch.optim.Optimizer,
    history: List[Dict[str, float]],
    eval_milestones: List[Dict[str, Any]],
    step0_ref: Optional[Dict[str, Any]],
    elapsed_s: float,
    stats: Dict[str, torch.Tensor],
    py_rng: random.Random,
    device: torch.device,
) -> None:
    _sync_if_cuda(device)
    os.makedirs(os.path.dirname(resume_path) or ".", exist_ok=True)
    rs: Dict[str, Any] = {
        "device_type": device.type,
        "cpu_rng_state": torch.get_rng_state(),
        "py_rng_state": py_rng.getstate(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        rs["cuda_rng_state"] = torch.cuda.get_rng_state(device)
    tmp_path = f"{resume_path}.tmp"
    torch.save(
        {
            "step": int(step),
            "steps": int(steps),
            "elapsed_s": float(elapsed_s),
            "rng_state": rs,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "length_predictor_state_dict": {k: v.detach().cpu() for k, v in length_predictor.state_dict().items()},
            "optimizer_state_dict": _move_state_to_cpu(optimizer.state_dict()),
            "history": history,
            "eval_milestones": eval_milestones,
            "step0_ref": step0_ref,
            "g_mean": stats["g_mean"].detach().cpu().float(),
            "g_std": stats["g_std"].detach().cpu().float(),
        },
        tmp_path,
    )
    os.replace(tmp_path, resume_path)


def export_v45_safetensors(
    out_dir: str,
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    stats: Dict[str, torch.Tensor],
    basis: PrincipalSubspaceBasis,
    args: Any,
    final_eval: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Export unified `.safetensors` (`model.*`, `len_pred.*`, `stats.*`, `pca.*`) + v4.5 config JSON."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    sf_path = os.path.join(out_dir, "phase4_v45_bilingual_coarse_left_brain.safetensors")
    cfg_path = os.path.join(out_dir, "phase4_v45_bilingual_coarse_left_brain_config.json")

    tensors: Dict[str, torch.Tensor] = {
        **{f"model.{k}": v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()},
        **{f"len_pred.{k}": v.detach().cpu().clone().contiguous() for k, v in length_predictor.state_dict().items()},
        "stats.g_mean": stats["g_mean"].detach().cpu().float().clone().contiguous(),
        "stats.g_std": stats["g_std"].detach().cpu().float().clone().contiguous(),
        **basis.to_safetensors_dict(),
    }
    tmp_sf = f"{sf_path}.tmp"
    save_file(tensors, tmp_sf)
    os.replace(tmp_sf, sf_path)

    cfg: Dict[str, Any] = {
        "model_kind": "simplex_flow_bilingual_coarse_v45",
        "chunker": "bilingual_zh12_en36",
        "has_pca_basis": True,
        "uses_h_perp_slots": False,
        "num_sem_slots": 0,
        **{
            k: int(getattr(model, k))
            for k in ("d_z", "d_model", "d_macro", "d_ctx", "d_flow", "d_ptr", "n_layers", "n_heads", "vocab_size", "max_beats")
        },
        "simplex_gamma": float(model.simplex_gamma),
        "simplex_tau": float(model.simplex_tau),
        "stabilize_bf16": bool(model.stabilize_bf16),
        "pca_evr_128": round(float(basis.evr_cumsum[min(127, int(basis.d_z) - 1)].item()), 6),
        "whole_word_lock": bool(getattr(args, "whole_word_lock", True)),
        "en_lexicon_penalty_weight": float(getattr(args, "en_lexicon_penalty_weight", 0.15)),
        "boost_alnum_ptr": bool(getattr(args, "boost_alnum_ptr", True)),
        "ptr_loss_scale": float(getattr(args, "ptr_loss_scale", 1.5)),
        "clean_k1024_len_weight": float(getattr(args, "clean_k1024_len_weight", 2.5)),
        "en_online_ratio": float(getattr(args, "en_online_ratio", 0.45)),
        "final_verdict_gates": final_eval.get("verdict_gates") if final_eval else None,
        **{
            k: int(getattr(args, k, dv))
            for k, dv in (
                ("target_zh_tokens", 10), ("max_zh_tokens", 12),
                ("target_en_tokens", 28), ("max_en_tokens", 36),
                ("max_canvas_len", 40), ("canvas_margin", 4),
                ("max_target_len", 120), ("max_ctx_len", 96), ("max_active_len", 192),
                ("num_rounds", 4), ("ode_steps_per_round", 6), ("k_rerank", 4),
                ("steps", 10000), ("batch_size", 64), ("grad_accum", 4), ("warmup_steps", 500),
            )
        },
        **{
            k: float(getattr(args, k, dv))
            for k, dv in (
                ("warm_start_t", 0.35), ("lr", 6e-5), ("min_lr", 1e-5),
                ("clean_ratio", 0.50), ("deg_ratio", 0.25), ("gta_ratio", 0.25),
                ("macro_dropout", 0.35), ("stutter_weight", 15.0),
                ("locked_corrupt_prob", 0.12), ("l_ref_jitter_prob", 0.10),
            )
        },
    }
    _atomic_write_json(cfg_path, cfg)
    return sf_path, cfg_path


def _write_milestone_files(
    out_dir: str, payload: Dict[str, Any], step0_ref: Optional[Dict[str, Any]]
) -> Tuple[str, str]:
    step = int(payload["step"])
    j_path = os.path.join(out_dir, f"eval_step_{step:06d}.json")
    m_path = os.path.join(out_dir, f"eval_step_{step:06d}.md")
    _atomic_write_json(j_path, payload)
    _atomic_write_text(m_path, format_v45_markdown_report(payload, step0_ref=step0_ref))
    g1, g2, g3, g4 = payload["gate1"], payload["gate2"], payload["gate3"], payload["gate4"]
    k10 = g1["k1024_bilingual_retention"]
    print(
        f"[EVAL step {step}] k1024 RT={k10['RT_cos']:.4f} CA={k10['CharAcc']:.4f} Ent={k10['EntityRecall']:.4f} "
        f"LMAE={k10['LenMAE']:.2f} | gta128 RT={g2['val_gta_real']['v6_tf_fused_k128']['RT_cos']:.4f} "
        f"R@1={g2['val_gta_real']['v6_tf_fused_k128']['Val_Sem_R1']:.4f} | "
        f"SwapWin={g3['degraded_swap_k128']['Swap_WinRate_pct']:.1f}% | "
        f"EN1024={g4['en_clean_k1024']['EnValidWord_pct']:.1f}% EN128={g4['en_clean_k128']['EnValidWord_pct']:.1f}% "
        f"(RT={g4['en_clean_k128']['RT_cos']:.4f})",
        flush=True,
    )
    return j_path, m_path


def train_phase4_v45(
    model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor,
    encoder: Any,
    tokenizer: Any,
    online_sampler: OmniBilingualBeatSampler,
    gta_dataset: GTAShardDataset,
    basis: PrincipalSubspaceBasis,
    whitener: PureZGodWhitenerV5,
    val_cache: Dict[str, Any],
    val_gta_pack: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    v6_planner: Optional[Any] = None,
) -> Dict[str, Any]:
    """Warm-started bilingual single-weight coarse training loop with Step-0 baseline & atomic resume."""
    pad_id = int(tokenizer.pad_token_id)
    grad_accum = max(1, int(args.grad_accum))
    params = list(model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=1e-2, betas=(0.9, 0.98), eps=1e-6)
    amp_ctx, _ = get_amp_context(device)
    py_rng = random.Random(int(args.seed))

    resume_path = os.path.join(args.out_dir, "resume_v45_bilingual_coarse_left_brain.pt")
    start_step, elapsed_prior_s = 0, 0.0
    history: List[Dict[str, float]] = []
    eval_milestones: List[Dict[str, Any]] = []
    step0_ref: Optional[Dict[str, Any]] = None

    if os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        length_predictor.load_state_dict(ckpt["length_predictor_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        elapsed_prior_s = float(ckpt.get("elapsed_s", 0.0))
        history = list(ckpt.get("history", []))
        eval_milestones = list(ckpt.get("eval_milestones", []))
        step0_ref = ckpt.get("step0_ref")
        if "g_mean" in ckpt and "g_std" in ckpt:
            stats["g_mean"] = ckpt["g_mean"].detach().cpu().float()
            stats["g_std"] = ckpt["g_std"].detach().cpu().float().clamp(min=1e-5)
            whitener.g_mean.copy_(stats["g_mean"].to(device))
            whitener.g_std.copy_(stats["g_std"].to(device))
        rs = ckpt.get("rng_state")
        if isinstance(rs, dict):
            if "py_rng_state" in rs:
                py_rng.setstate(rs["py_rng_state"])
            if rs.get("device_type") == device.type:
                if "cpu_rng_state" in rs:
                    torch.set_rng_state(rs["cpu_rng_state"].cpu().to(torch.uint8))
                if device.type == "cuda" and "cuda_rng_state" in rs and torch.cuda.is_available():
                    torch.cuda.set_rng_state(rs["cuda_rng_state"].cpu().to(torch.uint8), device)
        print(f"[RESUME] Loaded v45_bilingual_coarse_left_brain from step {start_step}/{args.steps}", flush=True)

    def _run_eval(ev_step: int, ev_val_n: int, ref_s0: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        ev = evaluate_v45_five_gates(
            model=model,
            length_predictor=length_predictor,
            encoder=encoder,
            tokenizer=tokenizer,
            basis=basis,
            whitener=whitener,
            stats=stats,
            val_cache=val_cache,
            val_gta_pack=val_gta_pack,
            val_recs=online_sampler.val_recs,
            args=args,
            device=device,
            v6_planner=v6_planner,
            step=ev_step,
            step0_ref=ref_s0,
            val_n=ev_val_n,
        )
        _write_milestone_files(args.out_dir, ev, step0_ref=ref_s0)
        eval_milestones.append(ev)
        return ev

    if start_step == 0 and bool(args.eval_step_0) and step0_ref is None:
        step0_ref = _run_eval(0, int(args.eval_val_n), None)

    last_eval: Optional[Dict[str, Any]] = eval_milestones[-1] if eval_milestones else None
    model.train()
    length_predictor.train()
    t0 = time.perf_counter()

    for step in range(start_step + 1, int(args.steps) + 1):
        cur_lr = _warmup_cosine_lr(
            step - 1, int(args.steps), float(args.lr), float(args.min_lr), int(args.warmup_steps)
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        acc_m: Dict[str, float] = {}

        for _ in range(grad_accum):
            mb = build_mixed_v45_batch(
                online_sampler=online_sampler,
                gta_dataset=gta_dataset,
                encoder=encoder,
                tokenizer=tokenizer,
                basis=basis,
                whitener=whitener,
                batch_size=int(args.batch_size),
                clean_ratio=float(args.clean_ratio),
                deg_ratio=float(args.deg_ratio),
                gta_ratio=float(args.gta_ratio),
                macro_dropout=float(args.macro_dropout),
                clean_k1024_len_weight=float(args.clean_k1024_len_weight),
                py_rng=py_rng,
                device=device,
                max_zh_tokens=int(args.max_zh_tokens),
                max_en_tokens=int(args.max_en_tokens),
                max_ctx_len=int(args.max_ctx_len),
                max_active_len=int(args.max_active_len),
            )
            with amp_ctx:
                loss, metrics = model.compute_loss(
                    target_ids=mb["tgt_ids"],
                    valid_len=mb["tgt_len"],
                    z_chunk_wht=mb["z_chunk_aug_wht"],
                    z_macro_wht=mb["z_macro_wht"],
                    has_macro=mb["has_macro"],
                    beat_idx=mb["beat_idx"],
                    ctx_tokens=mb["ctx_tokens"],
                    ctx_mask=mb["ctx_mask"],
                    a_tokens=mb["a_tokens"],
                    a_ids=mb["a_ids"],
                    a_mask=mb["a_mask"],
                    length_predictor=length_predictor,
                    full_mask_prob=float(args.full_mask_prob),
                    locked_corrupt_prob=float(args.locked_corrupt_prob),
                    canvas_margin=int(args.canvas_margin),
                    max_canvas_len=int(args.max_canvas_len),
                    pad_token_id=pad_id,
                    z_chunk_clean_wht=None,
                    stutter_weight=float(args.stutter_weight),
                    l_ref_jitter_prob=float(args.l_ref_jitter_prob),
                    boost_alnum_ptr=bool(args.boost_alnum_ptr),
                    ptr_loss_scale=float(args.ptr_loss_scale),
                    len_loss_weights=mb["len_loss_weights"],
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss at step {step}: {float(loss.detach().item())}")
            (loss / float(grad_accum)).backward()
            for mk, mv in metrics.items():
                acc_m[mk] = acc_m.get(mk, 0.0) + float(mv) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step == 1 or step == 100 or step % 250 == 0 or step == int(args.steps):
            _sync_if_cuda(device)
            el = elapsed_prior_s + float(time.perf_counter() - t0)
            row = {"step": float(step), "lr": float(cur_lr), "elapsed_s": round(el, 2), **acc_m}
            history.append(row)
            print(
                f"[v45_bilingual] step {step}/{args.steps} | loss={row['loss_total']:.4f} "
                f"ce_v={row['loss_ce_valid']:.4f} len={row['loss_len']:.4f} "
                f"stut={row['loss_stutter']:.4f} ptr={row['loss_ptr']:.4f} lr={cur_lr:.2e} ({el:.1f}s)",
                flush=True,
            )

        if int(args.eval_every) > 0 and (step % int(args.eval_every) == 0):
            ev_n = int(args.final_eval_val_n) if step == int(args.steps) else int(args.eval_val_n)
            last_eval = _run_eval(step, ev_n, step0_ref)
            model.train()
            length_predictor.train()

        if int(args.save_every) > 0 and (step % int(args.save_every) == 0):
            _save_v45_resume_ckpt(
                resume_path, step, int(args.steps), model, length_predictor, optimizer,
                history, eval_milestones, step0_ref, elapsed_prior_s + float(time.perf_counter() - t0),
                stats, py_rng, device,
            )

    total_el = elapsed_prior_s + float(time.perf_counter() - t0)
    if last_eval is None or int(last_eval.get("step", -1)) != int(args.steps):
        last_eval = _run_eval(int(args.steps), int(args.final_eval_val_n), step0_ref)
    if start_step < int(args.steps):
        _save_v45_resume_ckpt(
            resume_path, int(args.steps), int(args.steps), model, length_predictor, optimizer,
            history, eval_milestones, step0_ref, total_el, stats, py_rng, device,
        )
    model.eval()
    length_predictor.eval()
    return {
        "history": history,
        "eval_milestones": eval_milestones,
        "step0_ref": step0_ref,
        "final_eval": last_eval,
        "train_seconds": round(total_el, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(
        f"[Setup v4.5] device={device} smoke={args.smoke} steps={args.steps} "
        f"bs={args.batch_size}x{args.grad_accum} canvas={args.max_canvas_len} "
        f"mix={args.clean_ratio:.2f}/{args.deg_ratio:.2f}/{args.gta_ratio:.2f} en_r={args.en_online_ratio:.2f}",
        flush=True,
    )

    tokenizer = CharTokenizer()
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder = p1_bundle["encoder"]

    pca_path = os.path.join(args.gta_cache_dir, "pca_basis_v44.pt")
    val_pack_path = os.path.join(args.gta_cache_dir, "val_gta_eval_pack.pt")
    for req_p in (pca_path, val_pack_path):
        if not os.path.isfile(req_p):
            raise FileNotFoundError(f"Required GTA cache file missing: {req_p}")
    basis = PrincipalSubspaceBasis.load(pca_path, device=device)
    gta_dataset = GTAShardDataset(args.gta_cache_dir)
    val_gta_pack = torch.load(val_pack_path, map_location="cpu", weights_only=False)

    online_sampler = OmniBilingualBeatSampler(
        tokenizer=tokenizer,
        val_corpus_path=args.val_corpus_path,
        omni_jsonl_path=args.omni_jsonl_path,
        target_zh_tokens=args.target_zh_tokens,
        max_zh_tokens=args.max_zh_tokens,
        target_en_tokens=args.target_en_tokens,
        max_en_tokens=args.max_en_tokens,
        max_target_len=args.max_target_len,
        max_ctx_len=args.max_ctx_len,
        max_active_len=args.max_active_len,
        max_train_rows=args.max_train_rows,
        seed=args.seed,
        mix_50k_prob=args.mix_50k_prob,
        en_online_ratio=args.en_online_ratio,
    )
    print(
        f"[Data] ZH pairs={len(online_sampler.zh_pairs)} | EN pairs={len(online_sampler.en_pairs)} | "
        f"GTA beats={len(gta_dataset)} | Val dedup removed={online_sampler.dedup_removed}",
        flush=True,
    )

    val_cache = build_full_sentence_cache(
        online_sampler.val_recs[: max(int(args.eval_val_n), int(args.final_eval_val_n))],
        encoder, tokenizer, args.max_target_len, args.max_ctx_len, max(16, int(args.batch_size)), device,
    )
    model, length_predictor = build_simplex_1p6m_models(
        encoder=encoder,
        tok_emb_unit=p1_bundle["tok_emb_unit"],
        d_flow=args.d_flow,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        device=device,
        stabilize_bf16=bool(args.stabilize_bf16),
    )
    stats = warm_start_from_p4_safetensors(model, length_predictor, args.p4_ckpt, device)
    whitener = PureZGodWhitenerV5(d_z=int(encoder.z_dim), principal_rank=min(128, int(encoder.z_dim))).to(device)
    whitener.g_mean.copy_(stats["g_mean"].to(device))
    whitener.g_std.copy_(stats["g_std"].to(device))
    whitener.principal_basis.copy_(basis.V_all[:, : whitener.principal_rank].to(device))

    v6_planner = None
    if args.v6_ckpt and os.path.exists(args.v6_ckpt):
        v6_planner = load_phase5_v6_planner(args.v6_ckpt, device=device)["planner"].eval()
        gm_d = float((v6_planner.whitener.g_mean.cpu() - stats["g_mean"]).abs().max().item())
        gs_d = float((v6_planner.whitener.g_std.cpu() - stats["g_std"]).abs().max().item())
        assert gm_d < 1e-5 and gs_d < 1e-5, f"v6 whitener mismatch: g_mean={gm_d:.2e}, g_std={gs_d:.2e}"

    tr = train_phase4_v45(
        model, length_predictor, encoder, tokenizer, online_sampler, gta_dataset, basis, whitener,
        val_cache, val_gta_pack, stats, args, device, v6_planner=v6_planner,
    )
    sf_path, cfg_path = export_v45_safetensors(
        args.out_dir, model, length_predictor, stats, basis, args, final_eval=tr["final_eval"]
    )
    report = {
        "task": "train_phase4_v45_bilingual_coarse_left_brain_colab_120",
        "device": str(device),
        "gta_beats": len(gta_dataset),
        "zh_online_pairs": len(online_sampler.zh_pairs),
        "en_online_pairs": len(online_sampler.en_pairs),
        "val_corpus_source": online_sampler.val_corpus_source,
        "dedup_removed": int(online_sampler.dedup_removed),
        "args": vars(args),
        "train_seconds": tr["train_seconds"],
        "history": tr["history"],
        "step0_ref": tr["step0_ref"],
        "eval_milestones": tr["eval_milestones"],
        "final_eval": tr["final_eval"],
        "safetensors_path": sf_path,
        "config_path": cfg_path,
    }
    rep_j = os.path.join(args.out_dir, "phase4_v45_bilingual_coarse_left_brain_report.json")
    rep_m = os.path.join(args.out_dir, "phase4_v45_bilingual_coarse_left_brain_report.md")
    _atomic_write_json(rep_j, report)
    _atomic_write_text(rep_m, format_v45_markdown_report(tr["final_eval"], step0_ref=tr["step0_ref"]))
    print(f"[DONE] Exported {sf_path} | Report: {rep_j}, {rep_m}", flush=True)
    return report


if __name__ == "__main__":
    main()
