#!/usr/bin/env python3
"""Phase 4 v4.6 Cartridge Left-Brain Adapter Trainer (#127).

Trains ONLY the mountable parts of ``CartridgeLeftBrainV46`` (#126) — the frozen #098
``SimplexFlowBrocaV43`` + base ``AnchorV4ChunkLengthPredictor`` stay 100% frozen (verified by a
``requires_grad`` audit and a float64 weight fingerprint at startup, after the first step and at the end).

Per micro-step, each active mode runs ``set_mode -> forward -> (loss / grad_accum).backward()``
sequentially (low peak VRAM, isolated mode state):

* ``en``        en_heads + en_lora + k_mode_emb on strictly cartridge-encodable EN beats. Explicit
                k-conditioning (Graveyard #120): ``k_mode=0`` clean k=1024 / ``k_mode=1`` PCA k in
                ``--coarse_ks`` + angular noise ``cos ~ U[--en_noise_cos_lo, --en_noise_cos_hi]``.
                Format-head targets from ``cart.encode``; char-level answer ctx resegmented to pieces
                (``resegment_answer_context``) for the EN span pointer; ``z_chunk_clean_wht=None``.
* ``zh_coarse`` coarse_lora (+ length-predictor LoRA) on ZH / non-EN **coarse-only** beats: PCA
                truncation, #116 calibrated degradation and (optional) GTA v6 ``z_pred`` — never k=1024
                (exact ZH beats bypass coarse_lora and run pure frozen #098).
* ``gate``      ``LangGateV46`` on balanced ZH (incl. CJK-dominant MIXED) vs EN beats with clean (25%) /
                coarse (25%) / noisy-coarse ``cos ~ U[0.55, 0.85]`` (50%) views and 50% macro dropout.

Separate AdamW groups (EN heads / LoRA / gate), warmup + cosine, grad clip 1.0, bf16 autocast on CUDA,
full resume (adapters + optimizer + scheduler + step + RNG), milestone 6-gate evals and final exports.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.p15_en_bpe_cartridge import PAD_ID, AlphaBPECartridge, combine_p1_descriptor, char_vocab_hash  # noqa: E402
from model.phase4_v43_utf8_utils import is_cjk_dominant  # noqa: E402
from model.phase4_v46_cartridge_left_brain import (  # noqa: E402
    COARSE_ADAPTER,
    EN_ADAPTER,
    CartridgeLeftBrainV46,
    load_frozen_098,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5  # noqa: E402
from training.infra.bicameral_runtime_utils import (  # noqa: E402
    _move_state_to_cpu,
    _slice_active_ids,
    _sync_if_cuda,
    encode_ctx_batch,
    encode_real_active_ctx,
    get_amp_context,
    resolve_device,
    set_seed,
)
from training.phase4_v44_coarse_utils import (  # noqa: E402
    GTAShardDataset,
    PrincipalSubspaceBasis,
    apply_calibrated_coarse_degradation,
)
from training.phase4_v46_eval_suite import (  # noqa: E402
    build_v46_eval_pack,
    evaluate_v46_six_gates,
    format_v46_markdown_report,
    is_en_cartridge_beat,
)
from training.train_phase4_v43_simplex_1p6m_cuda import _atomic_write_json, _atomic_write_text, _warmup_cosine_lr  # noqa: E402
from training.train_phase4_v45_bilingual_coarse_left_brain_cuda import (  # noqa: E402
    OmniBilingualBeatSampler,
    _pad_and_cat_tgt_ids,
)

CHAR_PAD_ID = 256
STAGES: Dict[str, Tuple[str, ...]] = {
    "all": ("en", "zh_coarse", "gate"),
    "en_only": ("en",),
    "coarse_only": ("zh_coarse",),
    "gate_only": ("gate",),
}
RESUME_NAME = "resume_latest.pt"
RESUME_ADAPTERS_NAME = "resume_latest_adapters.safetensors"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v4.6 Cartridge Left-Brain adapter trainer (#127)")
    s = p.add_argument
    s("--base_098_ckpt", type=str, default="checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors")
    s("--p1_ckpt", type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")
    s("--cartridge_dir", type=str, default=None)
    s("--pca_basis_path", type=str, default=None, help="PrincipalSubspaceBasis .pt (v4.4/v4.5); auto-fit if absent")
    s("--pca_fit_n", type=int, default=4096)
    s("--corpus_50k", type=str, default=None, help="50k corpus jsonl (train + Val-1000 split)")
    s("--omni_jsonl", type=str, default=None)
    s("--gta_cache_dir", type=str, default=None)
    s("--val_gta_pack", type=str, default=None, help="Optional val_gta_eval_pack.pt for Gate 2 v6_tf_fused_k128")
    s("--output_dir", type=str, default="checkpoints/phase4_v46_cartridge_left_brain")
    s("--init_adapters", type=str, default=None, help="Warm-start adapter weights (.safetensors) without optimizer state (e.g. stage switch)")
    s("--resume_ckpt", type=str, default=None)
    s("--device", type=str, default="auto")
    s("--train_stage", type=str, default="all", choices=sorted(STAGES))
    s("--lora_r", type=int, default=16)
    s("--lora_alpha", type=float, default=16.0)
    p.add_argument("--lora_len_pred", dest="lora_len_pred", action="store_true", default=True)
    p.add_argument("--no_lora_len_pred", dest="lora_len_pred", action="store_false")
    for flag, val in (
        ("--max_steps", 6000), ("--stop_after_step", 0), ("--batch_size", 32), ("--gate_batch_size", 0), ("--grad_accum", 2), ("--seed", 42),
        ("--warmup_steps", 300), ("--eval_every", 1000), ("--save_every", 500), ("--log_every", 50),
        ("--max_canvas_len_en", 20), ("--max_canvas_len_zh", 16), ("--canvas_margin", 4),
        ("--max_train_rows", 0), ("--eval_val_turns", 400), ("--eval_max_beats", 200),
        ("--eval_k_candidates", 2), ("--eval_num_rounds", 4), ("--eval_ode_steps", 6),
    ):
        s(flag, type=int, default=val)
    for flag, val in (
        ("--lr_en_heads", 3e-4), ("--lr_lora", 2e-4), ("--lr_gate", 1e-3), ("--weight_decay", 0.01),
        ("--min_lr_ratio", 0.1), ("--grad_clip", 1.0),
        ("--en_coarse_prob", 0.50), ("--en_noise_cos_lo", 0.75), ("--en_noise_cos_hi", 0.95),
        ("--zh_gta_ratio", 0.50), ("--zh_deg_ratio", 0.50), ("--macro_dropout", 0.35),
        ("--gate_noise_cos_lo", 0.55), ("--gate_noise_cos_hi", 0.85), ("--gate_macro_dropout", 0.50),
        ("--format_weight", 0.3), ("--stutter_weight", 15.0), ("--ptr_loss_scale", 1.5),
        ("--full_mask_prob", 0.30), ("--locked_corrupt_prob", 0.12), ("--l_ref_jitter_prob", 0.10),
        ("--en_online_ratio", 0.45), ("--mix_50k_prob", 0.20), ("--prior_weight", 0.1),
    ):
        s(flag, type=float, default=val)
    s("--coarse_ks", type=str, default="128,64", help="comma list of PCA ranks for coarse views")
    p.add_argument("--boost_alnum_ptr", dest="boost_alnum_ptr", action="store_true", default=True)
    p.add_argument("--no_boost_alnum_ptr", dest="boost_alnum_ptr", action="store_false")
    p.add_argument("--eval_step_0", dest="eval_step_0", action="store_true", default=True)
    p.add_argument("--no_eval_step_0", dest="eval_step_0", action="store_false")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    args = build_arg_parser().parse_args(argv)
    args.coarse_ks = tuple(dict.fromkeys(int(x) for x in str(args.coarse_ks).split(",") if x.strip()))
    if not args.coarse_ks or any(k <= 0 for k in args.coarse_ks):
        raise ValueError("--coarse_ks must list at least one positive rank")
    return args


# ---------------------------------------------------------------------------
# Frozen-base guards
# ---------------------------------------------------------------------------
def _base_named_tensors(model: CartridgeLeftBrainV46) -> List[Tuple[str, torch.Tensor]]:
    out: List[Tuple[str, torch.Tensor]] = []
    for prefix, mod in (("base", model.base), ("length_predictor", model.length_predictor)):
        if mod is None:
            continue
        for n, p in mod.named_parameters():
            if "lora_" not in n:
                out.append((f"{prefix}.{n}", p))
    return out


@torch.no_grad()
def base_weight_fingerprint(model: CartridgeLeftBrainV46) -> Dict[str, Tuple[float, float]]:
    """float64 (sum, sum of squares) per frozen base tensor — cheap, order-sensitive enough to catch drift."""
    return {n: (float(p.double().sum().item()), float(p.double().pow(2).sum().item())) for n, p in _base_named_tensors(model)}


def assert_base_frozen(model: CartridgeLeftBrainV46, ref_fp: Optional[Dict[str, Tuple[float, float]]] = None) -> Dict[str, Tuple[float, float]]:
    bad = [n for n, p in _base_named_tensors(model) if p.requires_grad]
    if bad:
        raise RuntimeError(f"frozen #098 base has requires_grad=True tensors: {bad[:5]}")
    fp = base_weight_fingerprint(model)
    if ref_fp is not None:
        diff = [n for n in ref_fp if fp.get(n) != ref_fp[n]]
        if diff:
            raise RuntimeError(f"frozen #098 base weights changed: {diff[:5]}")
    return fp


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------
class PairPoolSampler(OmniBilingualBeatSampler):
    """``OmniBilingualBeatSampler`` built from in-memory (ctx, target) pairs (tests / local smoke).

    Reuses the v4.5 ``sample_batch`` / ``_pick_pair`` logic verbatim; only the corpus loading is bypassed.
    """

    def __init__(  # noqa: D401  (intentionally does not call the parent loader)
        self,
        tokenizer: Any,
        zh_pairs: Sequence[Tuple[str, str]],
        en_pairs: Sequence[Tuple[str, str]],
        val_pairs: Sequence[Tuple[str, str]] = (),
        max_target_len: int = 120,
        max_ctx_len: int = 96,
        max_active_len: int = 192,
        en_online_ratio: float = 0.45,
    ) -> None:
        self.tokenizer = tokenizer
        self.pad_id = int(tokenizer.pad_token_id)
        self.target_zh_tokens, self.max_zh_tokens = 10, 12
        self.target_en_tokens, self.max_en_tokens = 28, 36
        self.max_target_len, self.max_ctx_len, self.max_active_len = int(max_target_len), int(max_ctx_len), int(max_active_len)
        self.mix_50k_prob = 0.0
        self.en_online_ratio = float(en_online_ratio)
        self.zh_omni_pairs, self.en_omni_pairs = list(zh_pairs), list(en_pairs)
        self.zh_50k_pairs, self.en_50k_pairs = [], []
        self.zh_pairs, self.en_pairs = list(zh_pairs), list(en_pairs)
        self.val_recs = [{"ctx_text": c, "target_text": t} for c, t in val_pairs]
        self.val_corpus_source = "in_memory_pairs"
        self.dedup_removed = 0


def _select_rows(raw: Dict[str, Any], idx: List[int]) -> Dict[str, Any]:
    it = torch.tensor(idx, dtype=torch.long)
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[it]
        elif isinstance(v, list):
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v
    return out


def _concat_rows(parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in parts[0]:
        v0 = parts[0][k]
        if isinstance(v0, torch.Tensor):
            if v0.ndim == 2 and k in ("tgt_ids", "parent_ids", "prefix_ids", "active_ids"):
                w = max(int(p[k].size(1)) for p in parts)
                out[k] = torch.cat([F.pad(p[k], (0, w - p[k].size(1)), value=CHAR_PAD_ID) for p in parts], dim=0)
            else:
                out[k] = torch.cat([p[k] for p in parts], dim=0)
        elif isinstance(v0, list):
            out[k] = [x for p in parts for x in p[k]]
    return out


def sample_filtered_beats(
    sampler: OmniBilingualBeatSampler,
    n: int,
    want_en: bool,
    accept: Callable[[str, int], bool],
    rng: random.Random,
    max_tries: int = 12,
) -> Optional[Dict[str, Any]]:
    """Draw ``n`` beats from one language pool (v4.5 ``sample_batch``) keeping rows where
    ``accept(chunk_text, tgt_len)``; returns ``None`` if nothing acceptable was found."""
    if int(n) <= 0:
        return None
    saved = sampler.en_online_ratio
    sampler.en_online_ratio = 1.0 if want_en else 0.0
    parts: List[Dict[str, Any]] = []
    have = 0
    try:
        for _ in range(int(max_tries)):
            raw = sampler.sample_batch(max(2, 2 * (n - have)), rng)
            keep = [i for i, (t, l) in enumerate(zip(raw["chunk_texts"], raw["tgt_len"].tolist())) if accept(t, int(l))]
            if keep:
                keep = keep[: n - have]
                parts.append(_select_rows(raw, keep))
                have += len(keep)
            if have >= n:
                break
    finally:
        sampler.en_online_ratio = saved
    return _concat_rows(parts) if parts else None


def _pick_coarse_k(rng: random.Random, ks: Sequence[int]) -> int:
    """First rank (k=128 by default) 60%, the remaining ranks share 40%."""
    ks = list(ks)
    if len(ks) == 1:
        return int(ks[0])
    return int(rng.choices(ks, weights=[0.6] + [0.4 / (len(ks) - 1)] * (len(ks) - 1))[0])


def angular_noise_rows(z: torch.Tensor, cos_lo: float, cos_hi: float, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Rotate each row to a per-row target cosine ``c ~ U[cos_lo, cos_hi]`` (norm preserved)."""
    zf = z.float()
    b = zf.size(0)
    rdev = gen.device if gen is not None else zf.device
    c = (float(cos_lo) + (float(cos_hi) - float(cos_lo)) * torch.rand((b, 1), device=rdev, generator=gen)).to(zf.device)
    norm = zf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    zh = zf / norm
    n = torch.randn(zf.shape, device=rdev, generator=gen).to(zf.device)
    n = F.normalize(n - (n * zh).sum(-1, keepdim=True) * zh, dim=-1, eps=1e-6)
    return ((c * zh + torch.sqrt((1.0 - c * c).clamp(min=0.0)) * n) * norm).to(z.dtype)


def coarse_pca(z_wht: torch.Tensor, k: int, basis: PrincipalSubspaceBasis, whitener: Any) -> torch.Tensor:
    k_eff = max(1, min(int(k), int(basis.d_z)))
    if k_eff >= int(basis.d_z):
        return whitener.to_left_brain_pair(z_wht)[1]
    return basis.truncate_and_lift(z_wht, k_eff, whitener)[1]


@torch.no_grad()
def _encode_conditioning(raw: Dict[str, Any], encoder: Any, whitener: Any, device: torch.device) -> Dict[str, Any]:
    pad = CHAR_PAD_ID
    amp_ctx, _ = get_amp_context(device)
    tgt = raw["tgt_ids"].to(device)
    par = raw["parent_ids"].to(device)
    with amp_ctx:
        z_ck = encoder.encode_dual(tgt, attention_mask=(tgt != pad).float(), return_hidden=False)["z_god"].float()
        z_mc = encoder.encode_dual(par, attention_mask=(par != pad).float(), return_hidden=False)["z_god"].float()
    ctx_tokens, ctx_mask = encode_ctx_batch(encoder, raw["prefix_ids"], pad, device)
    a_tokens, _, a_mask = encode_real_active_ctx(encoder, raw["active_ids"], pad, device)
    a_ids = _slice_active_ids(raw["active_ids"], a_mask, pad, device)
    return {
        "z_raw": z_ck, "z_wht": whitener.whiten(z_ck).float(), "z_macro_wht": whitener.whiten(z_mc).float(),
        "ctx_tokens": ctx_tokens, "ctx_mask": ctx_mask, "a_tokens": a_tokens, "a_ids": a_ids, "a_mask": a_mask,
        "beat_idx": raw["beat_idx"].to(device),
    }


# ---------------------------------------------------------------------------
# Mode batch builders
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_en_batch(
    model: CartridgeLeftBrainV46, sampler: OmniBilingualBeatSampler, encoder: Any, whitener: Any,
    basis: PrincipalSubspaceBasis, args: Any, rng: random.Random, gen: torch.Generator, device: torch.device,
) -> Optional[Dict[str, Any]]:
    cart = model.cart
    assert cart is not None
    max_slots = int(args.max_canvas_len_en)

    def _acc(t: str, _l: int) -> bool:
        return is_en_cartridge_beat(t, cart) and 1 <= cart.n_slots(t) <= max_slots

    raw = sample_filtered_beats(sampler, int(args.batch_size), True, _acc, rng)
    if raw is None:
        return None
    b = len(raw["chunk_texts"])
    cond = _encode_conditioning(raw, encoder, whitener, device)
    encs = [cart.encode(t) for t in raw["chunk_texts"]]
    L = max(len(e) for e in encs)
    ids = torch.full((b, L), PAD_ID, dtype=torch.long)
    lead = torch.zeros((b, L), dtype=torch.long)
    case = torch.zeros((b, L), dtype=torch.long)
    for i, e in enumerate(encs):
        ids[i, : len(e)] = torch.tensor(e.ids)
        lead[i, : len(e)] = torch.tensor(e.lead_space)
        case[i, : len(e)] = torch.tensor(e.case)
    # explicit k-mode conditioning: exact k=1024 vs PCA coarse + mild angular noise
    k_mode = (torch.rand((b,), generator=gen) < float(args.en_coarse_prob)).long()
    z = cond["z_wht"].clone()
    if bool(k_mode.any()):
        rows = torch.nonzero(k_mode, as_tuple=False).squeeze(-1)
        ks = [_pick_coarse_k(rng, args.coarse_ks) for _ in range(rows.numel())]
        kt = torch.tensor(ks)
        for kv in sorted(set(ks)):
            sel = rows[kt == kv].to(device)
            zc = coarse_pca(z[sel], kv, basis, whitener)
            z[sel] = angular_noise_rows(zc, args.en_noise_cos_lo, args.en_noise_cos_hi, gen)
    a_ids, a_tok, a_mask = model.resegment_answer_context(cond["a_ids"], cond["a_tokens"], cond["a_mask"])
    has_macro = (torch.rand((b,), generator=gen) > float(args.macro_dropout)).float().to(device)
    return {
        "tgt_ids": ids.to(device), "tgt_len": torch.tensor([len(e) for e in encs], device=device),
        "lead": lead.to(device), "case": case.to(device), "k_mode": k_mode.to(device), "z_wht": z,
        "z_macro_wht": cond["z_macro_wht"], "has_macro": has_macro, "beat_idx": cond["beat_idx"],
        "ctx_tokens": cond["ctx_tokens"], "ctx_mask": cond["ctx_mask"],
        "a_ids": a_ids, "a_tokens": a_tok, "a_mask": a_mask, "texts": raw["chunk_texts"],
    }


@torch.no_grad()
def build_zh_coarse_batch(
    model: CartridgeLeftBrainV46, sampler: OmniBilingualBeatSampler, encoder: Any, whitener: Any,
    basis: PrincipalSubspaceBasis, args: Any, rng: random.Random, gen: torch.Generator, device: torch.device,
    gta_dataset: Optional[GTAShardDataset] = None, tokenizer: Any = None,
) -> Optional[Dict[str, Any]]:
    """Coarse-only ZH / non-EN batch: PCA truncation + calibrated degradation (+ GTA). Never k=1024."""
    # Graveyard #120 guard: exact k>=d_z (e.g. k=1024) must NEVER enter coarse_lora.
    if any(int(k) >= int(basis.d_z) for k in args.coarse_ks):
        raise ValueError(f"zh_coarse must never mix exact k>={basis.d_z} into coarse_lora (got coarse_ks={args.coarse_ks})")
    cart = model.cart
    bsz = int(args.batch_size)
    n_gta = int(round(bsz * float(args.zh_gta_ratio))) if gta_dataset is not None else 0
    n_on = bsz - n_gta
    max_len = int(args.max_canvas_len_zh)
    pieces: List[Dict[str, Any]] = []
    tgt_list: List[torch.Tensor] = []

    def _acc(t: str, l: int) -> bool:
        non_en = is_cjk_dominant(t) or cart is None or not is_en_cartridge_beat(t, cart)
        return non_en and 1 <= l <= max_len

    if n_on > 0:
        raw = sample_filtered_beats(sampler, n_on, False, _acc, rng)
        if raw is not None:
            b = len(raw["chunk_texts"])
            cond = _encode_conditioning(raw, encoder, whitener, device)
            ks = [_pick_coarse_k(rng, args.coarse_ks) for _ in range(b)]
            use_deg = torch.rand((b,), generator=gen) < float(args.zh_deg_ratio)
            z = torch.empty_like(cond["z_wht"])
            kt = torch.tensor(ks)
            for kv in sorted(set(ks)):
                for deg in (False, True):
                    m = (kt == kv) & (use_deg == deg)
                    if not bool(m.any()):
                        continue
                    md = m.to(device)
                    if deg and int(kv) < int(basis.d_z):
                        z[md] = apply_calibrated_coarse_degradation(
                            cond["z_wht"][md], cond["z_macro_wht"][md], basis, whitener, int(kv), generator=gen,
                        )[1]
                    else:
                        z[md] = coarse_pca(cond["z_wht"][md], int(kv), basis, whitener)
            tgt_list.append(raw["tgt_ids"])
            pieces.append({
                "tgt_len": raw["tgt_len"], "z_wht": z, "z_macro_wht": cond["z_macro_wht"], "beat_idx": cond["beat_idx"],
                "ctx_tokens": cond["ctx_tokens"], "ctx_mask": cond["ctx_mask"],
                "a_tokens": cond["a_tokens"], "a_ids": cond["a_ids"], "a_mask": cond["a_mask"],
            })
    if n_gta > 0 and gta_dataset is not None and tokenizer is not None:
        k_probs = {int(k): (0.65 if i == 0 else 0.35 / max(1, len(args.coarse_ks) - 1)) for i, k in enumerate(args.coarse_ks)}
        gb = gta_dataset.sample_batch(n_gta, tokenizer, whitener, basis, rng=rng, k_probs=k_probs, max_chunk_tokens=12, device=device)
        ctx_tokens, ctx_mask = encode_ctx_batch(encoder, gb["prefix_ids"], CHAR_PAD_ID, device)
        a_tokens, _, a_mask = encode_real_active_ctx(encoder, gb["active_ids"], CHAR_PAD_ID, device)
        tgt_list.append(gb["tgt_ids"])
        pieces.append({
            "tgt_len": gb["tgt_len"], "z_wht": gb["z_chunk_aug_wht"].float(), "z_macro_wht": gb["z_macro_wht"].float(),
            "beat_idx": gb["beat_idx"].to(device), "ctx_tokens": ctx_tokens, "ctx_mask": ctx_mask,
            "a_tokens": a_tokens, "a_ids": _slice_active_ids(gb["active_ids"], a_mask, CHAR_PAD_ID, device), "a_mask": a_mask,
        })
    if not pieces:
        return None
    out: Dict[str, Any] = {"tgt_ids": _pad_and_cat_tgt_ids(tgt_list, max_en_tokens=36, pad_id=CHAR_PAD_ID).to(device)}
    for k in ("tgt_len", "z_wht", "z_macro_wht", "beat_idx"):
        out[k] = torch.cat([p[k].to(device) for p in pieces], dim=0)
    for k_tok, k_mask in (("ctx_tokens", "ctx_mask"), ("a_tokens", "a_mask")):
        L = max(int(p[k_tok].size(1)) for p in pieces)
        out[k_tok] = torch.cat([F.pad(p[k_tok], (0, 0, 0, L - p[k_tok].size(1))) for p in pieces], dim=0)
        out[k_mask] = torch.cat([F.pad(p[k_mask], (0, L - p[k_mask].size(1)), value=False) for p in pieces], dim=0)
    La = int(out["a_tokens"].size(1))
    out["a_ids"] = torch.cat([F.pad(p["a_ids"], (0, La - p["a_ids"].size(1)), value=CHAR_PAD_ID) for p in pieces], dim=0)
    out["tgt_len"] = out["tgt_len"].clamp(min=1, max=max_len)
    out["has_macro"] = (torch.rand((out["z_wht"].size(0),), generator=gen) > float(args.macro_dropout)).float().to(device)
    return out


@torch.no_grad()
def build_gate_batch(
    model: CartridgeLeftBrainV46, sampler: OmniBilingualBeatSampler, encoder: Any, whitener: Any,
    basis: PrincipalSubspaceBasis, args: Any, rng: random.Random, gen: torch.Generator, device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Balanced ZH (incl. CJK-dominant MIXED) vs EN beats; clean 25% / coarse 25% / noisy-coarse 50%."""
    cart = model.cart
    assert cart is not None
    n = int(args.gate_batch_size) if int(args.gate_batch_size) > 0 else int(args.batch_size)
    n_en = max(1, n // 2)
    en_raw = sample_filtered_beats(sampler, n_en, True, lambda t, _l: is_en_cartridge_beat(t, cart), rng)
    zh_raw = sample_filtered_beats(sampler, n - n_en, False, lambda t, _l: not is_en_cartridge_beat(t, cart), rng)
    parts = [p for p in (en_raw, zh_raw) if p is not None]
    if not parts:
        return None
    raw = _concat_rows(parts)
    labels = torch.tensor([is_en_cartridge_beat(t, cart) for t in raw["chunk_texts"]], dtype=torch.long)
    amp_ctx, _ = get_amp_context(device)
    tgt, par = raw["tgt_ids"].to(device), raw["parent_ids"].to(device)
    with amp_ctx:
        z_ck = encoder.encode_dual(tgt, attention_mask=(tgt != CHAR_PAD_ID).float(), return_hidden=False)["z_god"].float()
        z_mc = encoder.encode_dual(par, attention_mask=(par != CHAR_PAD_ID).float(), return_hidden=False)["z_god"].float()
    z = whitener.whiten(z_ck).float()
    zm = whitener.whiten(z_mc).float()
    b = z.size(0)
    u = torch.rand((b,), generator=gen)
    view = torch.where(u < 0.25, 0, torch.where(u < 0.50, 1, 2))
    z_out = z.clone()
    k0 = int(args.coarse_ks[0])
    sel_c = torch.nonzero(view >= 1, as_tuple=False).squeeze(-1).to(device)
    if sel_c.numel() > 0:
        z_out[sel_c] = coarse_pca(z[sel_c], k0, basis, whitener)
    sel_n = torch.nonzero(view == 2, as_tuple=False).squeeze(-1).to(device)
    if sel_n.numel() > 0:
        z_out[sel_n] = angular_noise_rows(z_out[sel_n], args.gate_noise_cos_lo, args.gate_noise_cos_hi, gen)
    drop = (torch.rand((b,), generator=gen) < float(args.gate_macro_dropout)).to(device)
    zm = torch.where(drop.unsqueeze(-1), torch.zeros_like(zm), zm)  # zero == LangGateV46's z_macro=None fill
    return {"z_wht": z_out, "z_macro_wht": zm, "labels": labels.to(device), "views": view, "texts": raw["chunk_texts"]}


def compute_mode_loss(model: CartridgeLeftBrainV46, mode: str, batch: Dict[str, Any], args: Any) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Loss for one mode on its batch (sets the mode first)."""
    if mode == "gate":
        loss = model.gate.loss(batch["z_wht"], batch["labels"], batch["z_macro_wht"])
        with torch.no_grad():
            acc = (model.gate(batch["z_wht"], batch["z_macro_wht"]).argmax(-1) == batch["labels"]).float().mean()
        return loss, {"loss_total": float(loss.detach().item()), "gate_acc": float(acc.item())}
    model.set_mode(mode)
    common = dict(
        z_macro_wht=batch["z_macro_wht"], has_macro=batch["has_macro"], beat_idx=batch["beat_idx"],
        ctx_tokens=batch["ctx_tokens"], ctx_mask=batch["ctx_mask"],
        a_tokens=batch["a_tokens"], a_ids=batch["a_ids"], a_mask=batch["a_mask"],
        full_mask_prob=float(args.full_mask_prob), locked_corrupt_prob=float(args.locked_corrupt_prob),
        canvas_margin=int(args.canvas_margin), z_chunk_clean_wht=None, stutter_weight=float(args.stutter_weight),
        l_ref_jitter_prob=float(args.l_ref_jitter_prob), boost_alnum_ptr=bool(args.boost_alnum_ptr),
        ptr_loss_scale=float(args.ptr_loss_scale),
    )
    if mode == "en":
        return model.compute_loss(
            "en", batch["tgt_ids"], batch["tgt_len"], batch["z_wht"], k_mode=batch["k_mode"],
            format_lead=batch["lead"], format_case=batch["case"], format_weight=float(args.format_weight),
            pad_token_id=PAD_ID, max_canvas_len=int(args.max_canvas_len_en), **common,
        )
    if mode == "zh_coarse":
        return model.compute_loss(
            "zh_coarse", batch["tgt_ids"], batch["tgt_len"], batch["z_wht"],
            pad_token_id=CHAR_PAD_ID, max_canvas_len=int(args.max_canvas_len_zh), **common,
        )
    raise ValueError(f"unknown train mode {mode!r}")


# ---------------------------------------------------------------------------
# Optimizer / resume / exports
# ---------------------------------------------------------------------------
def build_param_groups(model: CartridgeLeftBrainV46, modes: Sequence[str], args: Any) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    if "en" in modes:
        groups.append({"name": "en_heads", "params": list(model.en_heads.parameters()), "lr": float(args.lr_en_heads)})
    lora: List[torch.nn.Parameter] = []
    if "en" in modes:
        lora += [p for _, p in model._lora_params(EN_ADAPTER)]
    if "zh_coarse" in modes:
        lora += [p for _, p in model._lora_params(COARSE_ADAPTER)]
    if lora:
        groups.append({"name": "lora", "params": lora, "lr": float(args.lr_lora)})
    if "gate" in modes:
        groups.append({"name": "gate", "params": list(model.gate.parameters()), "lr": float(args.lr_gate)})
    for g in groups:
        g["initial_lr"] = g["lr"]
        g["weight_decay"] = float(args.weight_decay)
    return groups


def _lr_lambda(args: Any) -> Callable[[int], float]:
    total, warm, mn = int(args.max_steps), int(args.warmup_steps), float(args.min_lr_ratio)
    return lambda i: _warmup_cosine_lr(i, total, 1.0, mn, warm)


def _save_resume(out_dir: str, model: CartridgeLeftBrainV46, opt, sched, step: int, py_rng: random.Random,
                 history: List[Dict[str, Any]], evals: List[Dict[str, Any]], step0: Optional[Dict[str, Any]],
                 args: Any, device: torch.device, gen: Optional[torch.Generator] = None) -> str:
    _sync_if_cuda(device)
    os.makedirs(out_dir, exist_ok=True)
    a_path = os.path.join(out_dir, RESUME_ADAPTERS_NAME)
    tmp_a = a_path + ".tmp.safetensors"
    model.save_adapter_weights(tmp_a)
    os.replace(tmp_a, a_path)
    rs: Dict[str, Any] = {"py": py_rng.getstate(), "torch_cpu": torch.get_rng_state(), "device_type": device.type}
    if gen is not None:
        rs["batch_gen"] = gen.get_state()
    if device.type == "cuda" and torch.cuda.is_available():
        rs["torch_cuda"] = torch.cuda.get_rng_state(device)
    r_path = os.path.join(out_dir, RESUME_NAME)
    torch.save({
        "step": int(step), "train_stage": str(args.train_stage), "adapters_file": RESUME_ADAPTERS_NAME,
        "optimizer": _move_state_to_cpu(opt.state_dict()), "scheduler": sched.state_dict(), "rng": rs,
        "history": history, "eval_milestones": evals, "step0_ref": step0,
        "cart_char_hash": char_vocab_hash(model.cart.char_tok) if model.cart is not None else None,
    }, r_path + ".tmp")
    os.replace(r_path + ".tmp", r_path)
    return r_path


def _load_resume(path: str, model: CartridgeLeftBrainV46, opt, sched, py_rng: random.Random, device: torch.device,
                 gen: Optional[torch.Generator] = None, expected_stage: Optional[str] = None) -> Dict[str, Any]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if expected_stage is not None and ck.get("train_stage") and str(ck["train_stage"]) != str(expected_stage):
        raise ValueError(
            f"resume checkpoint {path} was saved for train_stage={ck['train_stage']!r}, "
            f"cannot resume into train_stage={expected_stage!r}"
        )
    model.load_adapter_weights(os.path.join(os.path.dirname(path), ck.get("adapters_file", RESUME_ADAPTERS_NAME)))
    opt.load_state_dict(ck["optimizer"])
    sched.load_state_dict(ck["scheduler"])
    rs = ck.get("rng", {})
    if "py" in rs:
        py_rng.setstate(rs["py"])
    if gen is not None and "batch_gen" in rs:
        gen.set_state(rs["batch_gen"])
    if rs.get("device_type") == device.type and "torch_cpu" in rs:
        torch.set_rng_state(rs["torch_cpu"].cpu().to(torch.uint8))
        if device.type == "cuda" and "torch_cuda" in rs and torch.cuda.is_available():
            torch.cuda.set_rng_state(rs["torch_cuda"].cpu().to(torch.uint8), device)
    return ck


# ---------------------------------------------------------------------------
# Cartridge / descriptor setup
# ---------------------------------------------------------------------------
def _p1_encode_fn(encoder: Any, tokenizer: Any, kind: str, device: torch.device, max_chars: int = 32) -> Callable[[List[str]], torch.Tensor]:
    pad_id = int(tokenizer.pad_token_id)

    @torch.no_grad()
    def _fn(texts: List[str]) -> torch.Tensor:
        seqs = [tokenizer.encode(t, add_special_tokens=False)[:max_chars] or [pad_id] for t in texts]
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), ml), dtype=torch.float32, device=device)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, device=device)
            mask[i, : len(s)] = 1.0
        out = encoder.encode_dual(ids, attention_mask=mask, return_hidden=False, center_subspace=True)
        return combine_p1_descriptor(out["z_god"], out["s_pool"], out["h_sub"], mask, kind=kind).float().cpu()

    return _fn


def _pieces_hash(cart: AlphaBPECartridge) -> str:
    return hashlib.sha256(json.dumps(cart.pieces, ensure_ascii=True).encode("utf-8")).hexdigest()


def load_piece_init(
    cart: AlphaBPECartridge, cartridge_dir: Optional[str], desc_encode_fn: Optional[Callable], zgod_encode_fn: Optional[Callable],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(piece_desc D5, piece_zgod)`` from ``cartridge_dir/piece_init_cache.pt`` or computed (then cached)."""
    cache = os.path.join(cartridge_dir, "piece_init_cache.pt") if cartridge_dir else None
    h = char_vocab_hash(cart.char_tok)
    ph = _pieces_hash(cart)
    if cache and os.path.isfile(cache):
        ck = torch.load(cache, map_location="cpu", weights_only=True)
        ph_ok = ("pieces_hash" not in ck) or (ck.get("pieces_hash") == ph)
        if int(ck["n_pieces"]) == cart.n_pieces and ck.get("char_hash") == h and ph_ok:
            return ck["piece_desc"].float(), ck["piece_zgod"].float()
    if desc_encode_fn is None or zgod_encode_fn is None:
        raise ValueError("no valid piece_init_cache.pt and no descriptor encode fns supplied")
    desc = cart.build_piece_descriptors(desc_encode_fn, batch_size=512)
    zg = cart.build_piece_descriptors(zgod_encode_fn, batch_size=512)
    if cache:
        torch.save(
            {"n_pieces": cart.n_pieces, "char_hash": h, "pieces_hash": ph, "piece_desc": desc.cpu(), "piece_zgod": zg.cpu()},
            cache + ".tmp",
        )
        os.replace(cache + ".tmp", cache)
    return desc, zg


def _has_native_bf16(device: torch.device) -> bool:
    """True only on Ampere+ (CC >= 8.0) with hardware BF16 Tensor Cores (avoids slow Turing emulation)."""
    if device.type != "cuda":
        return False
    if int(torch.cuda.get_device_capability(device)[0]) < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _train_amp_context(device: torch.device):
    """CUDA hardware BF16 autocast when CC >= 8.0; strict FP32 on CPU, MPS, and Turing (T4) GPUs."""
    if _has_native_bf16(device):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _atomic_save_adapters(model: CartridgeLeftBrainV46, path: str, storage_dtype: Optional[torch.dtype] = None) -> None:
    tmp = path + ".tmp.safetensors"
    model.save_adapter_weights(tmp, storage_dtype=storage_dtype)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_phase4_v46(
    args: argparse.Namespace,
    model: Optional[CartridgeLeftBrainV46] = None,
    encoder: Any = None,
    cart: Optional[AlphaBPECartridge] = None,
    tokenizer: Any = None,
    sampler: Optional[OmniBilingualBeatSampler] = None,
    basis: Optional[PrincipalSubspaceBasis] = None,
    whitener: Any = None,
    gta_dataset: Optional[GTAShardDataset] = None,
    eval_pack: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
    desc_encode_fn: Optional[Callable] = None,
    zgod_encode_fn: Optional[Callable] = None,
    eval_cfg: Optional[Dict[str, Any]] = None,
    ref_model: Optional[Any] = None,
    gta_eval: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train the v4.6 adapters. Every heavy component can be injected (tests run a tiny CPU smoke);
    missing ones are built from ``args`` (#098 checkpoint, P1 v3 encoder, cartridge dir, corpora)."""
    dev = device or resolve_device(getattr(args, "device", "auto"))
    set_seed(int(args.seed))
    os.makedirs(args.output_dir, exist_ok=True)
    modes = STAGES[str(args.train_stage)]

    if tokenizer is None:
        from training.core.char_tokenizer import CharTokenizer

        tokenizer = CharTokenizer()
    stats = None
    if model is None:
        bundle = load_frozen_098(args.base_098_ckpt, device=dev)
        stats = bundle["stats"]
        model = CartridgeLeftBrainV46(
            bundle["broca"], bundle["length_predictor"], stats=stats, lora_r=int(args.lora_r),
            lora_alpha=float(args.lora_alpha), lora_len_pred=bool(args.lora_len_pred),
        ).to(dev)
    if encoder is None:
        from training.infra.bicameral_runtime_utils import load_frozen_phase1_v3_encoder

        encoder = load_frozen_phase1_v3_encoder(args.p1_ckpt, dev)["encoder"].eval()
    if whitener is None:
        if not hasattr(model, "g_mean"):
            raise ValueError("whitener not given and model has no whitening stats")
        whitener = PureZGodWhitenerV5(d_z=int(model.base.d_z), principal_rank=min(128, int(model.base.d_z))).to(dev)
        whitener.g_mean.copy_(model.g_mean)
        whitener.g_std.copy_(model.g_std)
    needs_cart = ("en" in modes) or ("gate" in modes)
    if cart is None and model.cart is None:
        if args.cartridge_dir:
            cart = AlphaBPECartridge.load(args.cartridge_dir, char_tok=tokenizer)
        elif needs_cart:
            raise ValueError("--cartridge_dir is required for stages using en/gate (or pass cart=...)")
    if model.cart is None and cart is not None:
        if desc_encode_fn is None:
            desc_encode_fn = _p1_encode_fn(encoder, tokenizer, "d5", dev)
        if zgod_encode_fn is None:
            zgod_encode_fn = _p1_encode_fn(encoder, tokenizer, "z_god", dev)
        p_desc, p_zg = load_piece_init(cart, args.cartridge_dir, desc_encode_fn, zgod_encode_fn)
        model.mount_cartridge(cart, piece_desc=p_desc, piece_zgod=p_zg)
    cart = model.cart
    if sampler is None:
        sampler = OmniBilingualBeatSampler(
            tokenizer=tokenizer, val_corpus_path=args.corpus_50k, omni_jsonl_path=args.omni_jsonl,
            max_train_rows=int(args.max_train_rows), seed=int(args.seed), mix_50k_prob=float(args.mix_50k_prob),
            en_online_ratio=float(args.en_online_ratio),
        )
    if gta_dataset is None and args.gta_cache_dir and os.path.isdir(args.gta_cache_dir):
        gta_dataset = GTAShardDataset(args.gta_cache_dir)
    if gta_eval is None and getattr(args, "val_gta_pack", None):
        if not os.path.isfile(args.val_gta_pack):
            raise FileNotFoundError(f"--val_gta_pack not found: {args.val_gta_pack}")
        gta_eval = torch.load(args.val_gta_pack, map_location="cpu", weights_only=False)
    py_rng = random.Random(int(args.seed))
    gen = torch.Generator().manual_seed(int(args.seed))
    if basis is None:
        basis = _load_or_fit_basis(args, sampler, encoder, whitener, py_rng, dev)
    if "zh_coarse" in modes and any(int(k) >= int(basis.d_z) for k in args.coarse_ks):
        raise ValueError(f"zh_coarse must never mix exact k>={basis.d_z} into coarse_lora (got coarse_ks={args.coarse_ks})")
    if eval_pack is None and int(args.eval_every) > 0:
        val_pairs = [(str(r.get("ctx_text", "") or ""), str(r.get("target_text", "") or "")) for r in sampler.val_recs[: int(args.eval_val_turns)]]
        eval_pack = build_v46_eval_pack(val_pairs, encoder, tokenizer, whitener, cart, dev,
                                        max_zh=int(args.eval_max_beats), max_en=int(args.eval_max_beats), max_gate=int(args.eval_max_beats),
                                        max_canvas_len_zh=int(args.max_canvas_len_zh), max_canvas_len_en=int(args.max_canvas_len_en))
    ev_cfg = {
        "k_candidates": int(args.eval_k_candidates), "num_rounds": int(args.eval_num_rounds),
        "ode_steps_per_round": int(args.eval_ode_steps), "coarse_ks": tuple(args.coarse_ks),
        "max_canvas_len_zh": int(args.max_canvas_len_zh), "max_canvas_len_en": int(args.max_canvas_len_en),
        "canvas_margin": int(args.canvas_margin), "prior_weight": float(args.prior_weight), "seed": int(args.seed),
        **(eval_cfg or {}),
    }

    # --- frozen-base audit + optimizer ---
    fp0 = assert_base_frozen(model)
    groups = build_param_groups(model, modes, args)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(args))
    all_trainable = [p for g in groups for p in g["params"]]
    amp_ctx = _train_amp_context(dev)

    history: List[Dict[str, Any]] = []
    evals: List[Dict[str, Any]] = []
    step0_ref: Optional[Dict[str, Any]] = None
    start = 0
    # Bug fix (#127 audit): Previously an explicit missing `--resume_ckpt` was silently ignored
    # and restarted from step 0, and resuming across mismatched `--train_stage` crashed inside
    # AdamW with an opaque param-group count error. Method: raise FileNotFoundError if explicit
    # `--resume_ckpt` does not exist, and validate `train_stage` inside `_load_resume`.
    if args.resume_ckpt:
        if not os.path.isfile(args.resume_ckpt):
            raise FileNotFoundError(f"--resume_ckpt not found: {args.resume_ckpt}")
        r_path: Optional[str] = args.resume_ckpt
    else:
        auto_r = os.path.join(args.output_dir, RESUME_NAME)
        r_path = auto_r if os.path.isfile(auto_r) else None
    if r_path is not None:
        ck = _load_resume(r_path, model, opt, sched, py_rng, dev, gen, expected_stage=str(args.train_stage))
        start = int(ck["step"])
        history, evals, step0_ref = list(ck.get("history", [])), list(ck.get("eval_milestones", [])), ck.get("step0_ref")
        assert_base_frozen(model, fp0)
        print(f"[RESUME] v4.6 adapters from step {start} ({r_path})", flush=True)
    elif getattr(args, "init_adapters", None):
        init_path = str(args.init_adapters)
        if not os.path.isfile(init_path):
            raise FileNotFoundError(f"--init_adapters not found: {init_path}")
        model.load_adapter_weights(init_path)
        assert_base_frozen(model, fp0)
        print(f"[INIT_ADAPTERS] warm-started v4.6 adapters from {init_path} (fresh optimizer, stage={args.train_stage})", flush=True)

    def _eval(step_i: int) -> Dict[str, Any]:
        ev = evaluate_v46_six_gates(model, encoder, tokenizer, eval_pack, basis, whitener, dev, cfg=ev_cfg,
                                    step=step_i, step0_ref=step0_ref, ref_model=ref_model, gta_eval=gta_eval)
        jp = os.path.join(args.output_dir, f"eval_step_{step_i:06d}.json")
        _atomic_write_json(jp, ev)
        _atomic_write_text(jp[:-5] + ".md", format_v46_markdown_report(ev, step0_ref=step0_ref))
        evals.append(ev)
        return ev

    if start == 0 and eval_pack is not None and bool(args.eval_step_0) and step0_ref is None:
        step0_ref = _eval(0)

    grad_accum = max(1, int(args.grad_accum))
    t0 = time.perf_counter()
    skipped: Dict[str, int] = {m: 0 for m in modes}
    model.train()
    # --stop_after_step: time-boxed session (e.g. Colab) — stop early but keep the full-length LR schedule
    last_step = int(args.max_steps) if int(args.stop_after_step) <= 0 else min(int(args.max_steps), int(args.stop_after_step))
    for step in range(start + 1, last_step + 1):
        opt.zero_grad(set_to_none=True)
        acc: Dict[str, float] = {}
        for _ in range(grad_accum):
            for mode in modes:
                if mode == "en":
                    batch = build_en_batch(model, sampler, encoder, whitener, basis, args, py_rng, gen, dev)
                elif mode == "zh_coarse":
                    batch = build_zh_coarse_batch(model, sampler, encoder, whitener, basis, args, py_rng, gen, dev,
                                                  gta_dataset=gta_dataset, tokenizer=tokenizer)
                else:
                    batch = build_gate_batch(model, sampler, encoder, whitener, basis, args, py_rng, gen, dev)
                if batch is None:
                    skipped[mode] += 1
                    continue
                with amp_ctx:
                    loss, metrics = compute_mode_loss(model, mode, batch, args)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"non-finite {mode} loss at step {step}: {float(loss.detach().item())}")
                (loss / float(grad_accum)).backward()
                for mk, mv in metrics.items():
                    key = f"{mode}/{mk}"
                    acc[key] = acc.get(key, 0.0) + float(mv) / float(grad_accum)
                del batch, loss
        if all_trainable:
            torch.nn.utils.clip_grad_norm_(all_trainable, float(args.grad_clip))
        step_lr_scale = float(opt.param_groups[0]["lr"] / max(1e-12, groups[0]["initial_lr"])) if groups else 0.0
        opt.step()
        sched.step()
        if step == start + 1:
            assert_base_frozen(model, fp0)
        if step == 1 or step % max(1, int(args.log_every)) == 0 or step == last_step:
            row = {"step": step, "lr_scale": step_lr_scale,
                   "elapsed_s": round(time.perf_counter() - t0, 2), **acc}
            history.append(row)
            print("[v46] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        # Save resume checkpoint BEFORE periodic eval so an eviction during eval never loses computed steps.
        if int(args.save_every) > 0 and step % int(args.save_every) == 0:
            _save_resume(args.output_dir, model, opt, sched, step, py_rng, history, evals, step0_ref, args, dev, gen)
        if eval_pack is not None and int(args.eval_every) > 0 and step % int(args.eval_every) == 0:
            _eval(step)
            model.train()

    end_step = max(start, last_step)
    fp_end = assert_base_frozen(model, fp0)
    if start < last_step:
        _save_resume(args.output_dir, model, opt, sched, end_step, py_rng, history, evals, step0_ref, args, dev, gen)
    final_eval = evals[-1] if evals else None
    if eval_pack is not None and (final_eval is None or int(final_eval.get("step", -1)) != end_step):
        final_eval = _eval(end_step)
    # Bug fix (#127 audit): `save_adapter_weights` writes a safetensors archive, not a torch.save
    # pickle; export with canonical `.safetensors` extension (matching #126 and resume_latest_adapters)
    # and write atomically via temp file + os.replace to prevent partial files on interrupted runs.
    bf16_path = os.path.join(args.output_dir, "phase4_v46_cartridge_adapters_bf16.safetensors")
    fp32_path = os.path.join(args.output_dir, "phase4_v46_cartridge_adapters_fp32.safetensors")
    _atomic_save_adapters(model, bf16_path, storage_dtype=torch.bfloat16)
    _atomic_save_adapters(model, fp32_path)
    model.eval()
    report = {
        "task": "phase4_v46_cartridge_trainer_and_eval_127",
        "device": str(dev),
        "train_stage": str(args.train_stage),
        "modes": list(modes),
        "start_step": start,
        "end_step": end_step,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "skipped_mode_batches": skipped,
        "base_frozen_verified": fp_end == fp0,
        "param_report": model.param_count_report(),
        "history": history,
        "step0_ref": step0_ref,
        "final_eval": final_eval,
        "exports": {"bf16": bf16_path, "fp32": fp32_path},
        "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()},
    }
    _atomic_write_json(os.path.join(args.output_dir, "phase4_v46_report.json"), report)
    md = "# Phase 4 v4.6 Cartridge Left Brain — training report\n\n"
    md += f"- stage: `{args.train_stage}` modes={list(modes)} steps {start}->{end_step} on `{dev}`\n"
    md += f"- base #098 frozen verified: {report['base_frozen_verified']}\n"
    md += f"- EN-mode trainable fraction: {report['param_report'].get('en_mode_frac_of_base')}\n\n"
    if final_eval is not None:
        md += format_v46_markdown_report(final_eval, step0_ref=step0_ref)
    _atomic_write_text(os.path.join(args.output_dir, "phase4_v46_report.md"), md)
    report["model"] = model
    return report


@torch.no_grad()
def _load_or_fit_basis(args: Any, sampler: OmniBilingualBeatSampler, encoder: Any, whitener: Any,
                       rng: random.Random, device: torch.device) -> PrincipalSubspaceBasis:
    if args.pca_basis_path and os.path.isfile(args.pca_basis_path):
        return PrincipalSubspaceBasis.load(args.pca_basis_path, device=device)
    zs: List[torch.Tensor] = []
    n_left = int(args.pca_fit_n)
    while n_left > 0:
        raw = sampler.sample_batch(min(256, n_left), random.Random(rng.random()))
        tgt = raw["tgt_ids"].to(device)
        zs.append(whitener.whiten(encoder.encode_dual(tgt, attention_mask=(tgt != CHAR_PAD_ID).float(), return_hidden=False)["z_god"].float()).cpu())
        n_left -= tgt.size(0)
    basis = PrincipalSubspaceBasis(d_z=int(whitener.d_z))
    basis.fit(torch.cat(zs, 0))
    out = args.pca_basis_path or os.path.join(args.output_dir, "pca_basis_v46.pt")
    basis.save(out)
    return basis.to(device)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    rep = train_phase4_v46(args)
    rep.pop("model", None)
    print(f"[DONE] v4.6 adapters -> {rep['exports']} | report -> {os.path.join(args.output_dir, 'phase4_v46_report.json')}", flush=True)
    return rep


if __name__ == "__main__":
    main()
