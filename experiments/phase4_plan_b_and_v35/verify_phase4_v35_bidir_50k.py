#!/usr/bin/env python3
"""
Phase 4 v3.5 Dual-Track Bidirectional Broca Flow 50k Two-Arm Verifier (#093).

Controlled 2-arm 50k benchmark comparing:
  - Arm 1 (`cplus_bidir_clean`): `cavity_aug_prob = 0.0` (clean `alpha=1.0`, strict control vs #091 `flat_zgod`).
  - Arm 2 (`cplus_bidir_cavity`): `cavity_aug_prob = 0.30` (spherical cavity aug `alpha ~ U(0.85, 1.00)` on
    30% of training rows applied to raw `z_chunk` BEFORE whitening).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_dual_track_bidir_v35_cuda import (
    DualTrackBidirBrocaFlowV3,
    DualTrackChunkLengthPredictor,
    split_into_micro_chunks,
)
from training.core.char_tokenizer import CharTokenizer
from evals.verify_phase4_v3_cplus_50k import (
    build_micro_chunk_cache,
    score_generated_texts,
)
from evals.verify_phase4_v3_holographic_50k import load_pretrained_translator_32d
from training.infra.bicameral_runtime_utils import (
    SWAP_PROBE_SPECS,
    _cosine_lr,
    _fmt_f3,
    _fmt_pct,
    _select_side_by_side_examples,
    _spherical_mix_exact,
    _strip_gen_texts,
    _sync_if_cuda,
    build_full_sentence_cache,
    char_bigram_f1,
    check_entity_order,
    compute_whitening_stats,
    encode_ctx_batch,
    encode_raw_char_ids,
    encode_texts_dual_raw,
    get_amp_context,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    pack_id_sequences,
    resolve_device,
    set_seed,
    slice_cache,
)

# Exact empirical historical reference rows (#075, #091, #092) for headline comparison
REF_ROWS: List[Tuple[str, Dict[str, Any]]] = [
    ("#075 Ref (P1 v2 flat)", {"char_pred": 0.268, "char_ora": 0.333, "short": 0.348, "long": 0.087, "long_bi": None, "bi_f1": 0.359, "uni_f1": None, "order": None, "rt": "-", "cav85": 0.286}),
    ("#091 flat_zgod (Bidir full)", {"char_pred": 0.323, "char_ora": 0.373, "short": 0.413, "long": 0.119, "long_bi": 0.260, "bi_f1": 0.401, "uni_f1": 0.659, "order": 0.609, "rt": "0.811/0.733", "cav85": 0.262}),
    ("#092 cplus_dual_track (Causal AR)", {"char_pred": 0.253, "char_ora": 0.300, "short": 0.323, "long": 0.092, "long_bi": None, "bi_f1": 0.296, "uni_f1": 0.477, "order": 0.620, "rt": "0.619/0.433", "cav85": 0.203}),
]
ORACLE_REF_ROW: Tuple[str, Dict[str, Any]] = (
    "#091 oracle_h_tokens (Upper Bound)",
    {"char_pred": 0.574, "char_ora": 0.746, "short": 0.677, "long": 0.342, "long_bi": 0.732, "bi_f1": 0.844, "uni_f1": 0.926, "order": 0.911, "rt": "0.962/0.948", "cav85": 0.778},
)


def apply_cavity_augmentation(
    z_raw: torch.Tensor,
    prob: float,
    alpha_min: float = 0.85,
    alpha_max: float = 1.00,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Spherical cavity perturbation on raw `z_chunk` BEFORE whitening (exact radius preserved)."""
    z_f = z_raw.float()
    bsz = z_f.size(0)
    if prob <= 0.0 or bsz == 0:
        return z_f.clone(), torch.zeros(bsz, device=z_f.device, dtype=torch.bool)
    aug_mask = torch.rand(bsz, device=z_f.device, generator=generator) < float(prob)
    if not bool(aug_mask.any()):
        return z_f.clone(), aug_mask
    norm_v = z_f.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u_v = z_f / norm_v
    eps = torch.randn(z_f.shape, device=z_f.device, dtype=torch.float32, generator=generator)
    eps_orth = eps - (eps * u_v).sum(dim=-1, keepdim=True) * u_v
    u_e = F.normalize(eps_orth, p=2, dim=-1, eps=1e-8)
    alpha = torch.empty((bsz, 1), device=z_f.device, dtype=torch.float32).uniform_(
        float(alpha_min), float(alpha_max), generator=generator
    )
    beta = torch.sqrt((1.0 - alpha * alpha).clamp(min=0.0))
    mixed = F.normalize(alpha * u_v + beta * u_e, p=2, dim=-1, eps=1e-8) * norm_v
    return torch.where(aug_mask.unsqueeze(-1), mixed, z_f), aug_mask


@torch.no_grad()
def score_generated_texts_v35(
    gen_texts: Sequence[str],
    gt_texts: Sequence[str],
    gt_z_god: torch.Tensor,
    stats: Dict[str, torch.Tensor],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Score full-sentence metrics + Long (33-88) BigramF1."""
    m = score_generated_texts(
        gen_texts, gt_texts, gt_z_god, stats, encoder, tokenizer, max_target_len, batch_size, device
    )
    long_bis = [
        char_bigram_f1(g, t)
        for g, t in zip(gen_texts, gt_texts)
        if len(tokenizer.encode(t, add_special_tokens=False)[:max_target_len]) > 32
    ]
    m["long_bigram_f1"] = float(sum(long_bis) / max(len(long_bis), 1)) if long_bis else 0.0
    return m


def evaluate_go_no_go(val_pred: Dict[str, Any]) -> Dict[str, Any]:
    """Check the 3 Phase 4 v3.5 Go/No-Go acceptance gates on 1,000 Unseen Val."""
    g1 = bool(val_pred["long_acc"] >= 0.25 and val_pred["long_bigram_f1"] >= 0.38)
    g2 = bool(val_pred["char_acc"] >= 0.38 and val_pred["bigram_f1"] >= 0.46)
    g3 = bool(val_pred["rt_zgod_cos_raw"] >= 0.82 and val_pred["non_stutter"] >= 0.97)
    return {
        "gate1_long": g1,
        "gate2_overall": g2,
        "gate3_rt_stutter": g3,
        "all_passed": bool(g1 and g2 and g3),
    }


def train_bidir_arm(
    arm_name: str,
    model: DualTrackBidirBrocaFlowV3,
    length_predictor: DualTrackChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    train_beats: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    pad_id: int,
    max_chunk_chars: int,
    cavity_aug_prob: float,
    device: torch.device,
    macro_dropout: float = 0.20,
    sc_prob: float = 0.50,
    canvas_margin: int = 4,
) -> Dict[str, Any]:
    """Train a bidirectional dual-track arm with optional pre-whitening spherical cavity aug."""
    translator.eval()
    for p in translator.parameters():
        p.requires_grad_(False)
    model.train()
    length_predictor.train()

    params = list(model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, betas=(0.9, 0.99))
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)
    amp_ctx, _ = get_amp_context(device)
    n_items = int(train_beats["chunk_ids"].size(0))
    max_canvas_len = int(max_chunk_chars) + int(canvas_margin)

    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step - 1, steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_items, (batch_size,))
        tgt_ids = train_beats["chunk_ids"][idx].to(device)
        tgt_len = train_beats["chunk_len"][idx].to(device)
        tgt_h = train_beats["chunk_h_sub"][idx].to(device)
        z_chunk_raw = train_beats["chunk_z_god"][idx].to(device)
        if cavity_aug_prob > 0.0:
            z_chunk_raw, _ = apply_cavity_augmentation(z_chunk_raw, cavity_aug_prob, 0.85, 1.00)
        z_chunk = (z_chunk_raw - g_mean) / g_std

        p_idx = train_beats["parent_idx"][idx]
        z_macro = (train_beats["parent_z_god"][p_idx].to(device) - g_mean) / g_std
        has_macro = (torch.rand(batch_size, device=device) > macro_dropout).float()
        beat_idx = train_beats["beat_idx"][idx].to(device)
        ctx_tokens, ctx_mask = encode_ctx_batch(
            encoder, train_beats["prefix_ctx_ids"][idx], pad_id, device
        )

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            loss, metrics = model.compute_loss(
                target_ids=tgt_ids,
                target_h_sub=tgt_h,
                valid_len=tgt_len,
                z_chunk_wht=z_chunk,
                translator=translator,
                z_macro_wht=z_macro,
                has_macro=has_macro,
                beat_idx=beat_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                length_predictor=length_predictor,
                sc_prob=sc_prob,
                canvas_margin=canvas_margin,
                max_canvas_len=max_canvas_len,
                pad_token_id=pad_id,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step == 100 or step % 500 == 0 or step == steps:
            _sync_if_cuda(device)
            row = {"step": float(step), "lr": float(cur_lr), "elapsed_s": float(time.perf_counter() - t0)}
            row.update(metrics)
            history.append(row)
            print(
                f"[{arm_name}] step {step}/{steps} | loss={row['loss_total']:.4f} "
                f"x1={row['loss_x1']:.4f} adj={row['loss_adj']:.4f} cos={row['loss_cos']:.4f} "
                f"ce={row['loss_trans_ce']:.4f} gate={row['loss_gate']:.4f} len={row['loss_len']:.4f} "
                f"lr={cur_lr:.2e} ({row['elapsed_s']:.1f}s)",
                flush=True,
            )

    model.eval()
    length_predictor.eval()
    return {"history": history, "train_seconds": float(time.perf_counter() - t0)}


@torch.no_grad()
def evaluate_multibeat_bidir(
    model: DualTrackBidirBrocaFlowV3,
    length_predictor: DualTrackChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    target_chunk_chars: int,
    max_chunk_chars: int,
    max_target_len: int,
    max_ctx_len: int,
    batch_size: int,
    ode_steps: int,
    device: torch.device,
    use_macro: bool = True,
    use_true_len: bool = False,
    cavity_alpha: float = 1.0,
    seed: int = 42,
    return_prefixes: bool = False,
) -> Dict[str, Any]:
    """End-to-end sequential multi-beat ODE rollout with strictly self-generated prefixes."""
    model.eval()
    length_predictor.eval()
    pad_id = int(tokenizer.pad_token_id)
    target_texts: List[str] = cache["target_texts"]
    ctx_texts: List[str] = cache["ctx_texts"]
    n = len(target_texts)

    item_chunks: List[List[str]] = []
    flat_chunks: List[str] = []
    flat_map: List[List[int]] = []
    for t_txt in target_texts:
        cks = split_into_micro_chunks(t_txt, target_chunk_chars, max_chunk_chars) or [t_txt[:max_chunk_chars] or " "]
        item_chunks.append(cks)
        flat_map.append(list(range(len(flat_chunks), len(flat_chunks) + len(cks))))
        flat_chunks.extend(cks)

    _, flat_lens, _, flat_z = encode_texts_dual_raw(
        flat_chunks, encoder, tokenizer, max_chunk_chars, batch_size, device
    )
    macro_z_all = cache["target_z_god"].float()
    if cavity_alpha < 1.0 - 1e-7:
        gen = torch.Generator().manual_seed(seed)
        flat_z = _spherical_mix_exact(flat_z, torch.randn(flat_z.shape, generator=gen), cavity_alpha)
        macro_z_all = _spherical_mix_exact(macro_z_all, torch.randn(macro_z_all.shape, generator=gen), cavity_alpha)

    g_mean, g_std = stats["g_mean"].to(device), stats["g_std"].to(device)
    amp_ctx, _ = get_amp_context(device)
    max_m = max((len(cks) for cks in item_chunks), default=0)
    spoken: List[List[str]] = [[] for _ in range(n)]
    prefixes_log: List[List[str]] = [[] for _ in range(n)]

    for k in range(max_m):
        active = [i for i in range(n) if len(item_chunks[i]) > k]
        for s in range(0, len(active), batch_size):
            b_items = active[s : s + batch_size]
            f_idx = torch.tensor([flat_map[i][k] for i in b_items], dtype=torch.long)
            z_ck = (flat_z[f_idx].to(device) - g_mean) / g_std
            z_mc = (macro_z_all[b_items].to(device) - g_mean) / g_std
            has_m = torch.full((len(b_items),), 1.0 if use_macro else 0.0, device=device)
            b_idx_t = torch.full((len(b_items),), k, dtype=torch.long, device=device)

            pfx_texts = [ctx_texts[i] + "".join(spoken[i]) for i in b_items]
            if return_prefixes:
                for i, pt in zip(b_items, pfx_texts):
                    prefixes_log[i].append(pt)
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tokenizer, max_len=max_ctx_len, from_tail=True) for pt in pfx_texts],
                max_len=max_ctx_len,
                pad_id=pad_id,
            )
            ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
            t_len = flat_lens[f_idx].to(device) if use_true_len else None
            sample_gen = torch.Generator(device=device).manual_seed(seed + k * 10007 + s) if device.type in ("cpu", "cuda") else None
            with amp_ctx:
                out = model.sample_batch(
                    z_chunk_wht=z_ck, translator=translator, z_macro_wht=z_mc, has_macro=has_m,
                    beat_idx=b_idx_t, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
                    length_predictor=length_predictor, ode_steps=ode_steps,
                    use_true_len=use_true_len, true_len=t_len, canvas_margin=4,
                    max_canvas_len=max_chunk_chars + 4, pad_token_id=pad_id,
                    tokenizer=tokenizer, generator=sample_gen,
                )
            for i, hat_ck in zip(b_items, out["gen_texts"]):
                spoken[i].append(hat_ck)

    gen_texts = ["".join(sc) for sc in spoken]
    metrics = score_generated_texts_v35(
        gen_texts, target_texts, cache["target_z_god"],
        stats, encoder, tokenizer, max_target_len, batch_size, device,
    )
    metrics["mean_beats"] = float(len(flat_chunks)) / float(max(n, 1))
    metrics["gen_texts"] = gen_texts
    if return_prefixes:
        metrics["prefixes_log"] = prefixes_log
        metrics["spoken_chunks"] = spoken
    return metrics


@torch.no_grad()
def evaluate_role_swap_bidir(
    model: DualTrackBidirBrocaFlowV3,
    length_predictor: DualTrackChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate 5 entity role-swap pairs (10 sentences) via multi-beat rollout."""
    recs = [
        {"target_text": txt, "ctx_text": ""}
        for spec in SWAP_PROBE_SPECS
        for txt in (spec["sent_a"], spec["sent_b"])
    ]
    swap_cache = build_full_sentence_cache(
        recs, encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    res = evaluate_multibeat_bidir(
        model, length_predictor, translator, encoder, tokenizer, swap_cache, stats,
        args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
        args.batch_size, args.ode_steps, device, use_macro=True, use_true_len=False, seed=args.seed,
    )
    gens, details, both_ok, sent_ok = res["gen_texts"], [], 0, 0
    for idx, spec in enumerate(SWAP_PROBE_SPECS):
        ga, gb = gens[2 * idx], gens[2 * idx + 1]
        ca = check_entity_order(ga, spec["entity_1"], spec["entity_2"], spec["entity_1_aliases"], spec["entity_2_aliases"])
        cb = check_entity_order(gb, spec["entity_2"], spec["entity_1"], spec["entity_2_aliases"], spec["entity_1_aliases"])
        sent_ok += int(ca["order_correct"]) + int(cb["order_correct"])
        p_ok = bool(ca["order_correct"] and cb["order_correct"])
        both_ok += int(p_ok)
        details.append({"name": spec["name"], "gen_a": ga, "gen_b": gb, "a_order_ok": bool(ca["order_correct"]), "b_order_ok": bool(cb["order_correct"]), "pair_ok": p_ok})
    return {
        "n_pairs": len(SWAP_PROBE_SPECS),
        "pair_order_acc": both_ok / max(len(SWAP_PROBE_SPECS), 1),
        "sent_order_acc": sent_ok / max(2 * len(SWAP_PROBE_SPECS), 1),
        "char_acc": float(res["char_acc"]),
        "bigram_f1": float(res["bigram_f1"]),
        "details": details,
    }


@torch.no_grad()
def evaluate_cavity_sweep_bidir(
    model: DualTrackBidirBrocaFlowV3,
    length_predictor: DualTrackChunkLengthPredictor,
    translator: nn.Module,
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    alphas: Tuple[float, ...] = (1.00, 0.85, 0.70, 0.55),
) -> List[Dict[str, Any]]:
    """Hypersphere cavity perturbation sweep on up to 200 Unseen Val items."""
    sub_cache = slice_cache(val_cache, 200)
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        r = evaluate_multibeat_bidir(
            model, length_predictor, translator, encoder, tokenizer, sub_cache, stats,
            args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
            args.batch_size, args.ode_steps, device,
            use_macro=True, use_true_len=False, cavity_alpha=alpha, seed=args.seed,
        )
        rows.append({
            "alpha": float(alpha), "char_acc": float(r["char_acc"]),
            "bigram_f1": float(r["bigram_f1"]), "unigram_bag_f1": float(r["unigram_bag_f1"]),
            "order_retention": float(r["order_retention"]), "rt_zgod_cos_raw": float(r["rt_zgod_cos_raw"]),
            "non_stutter": float(r["non_stutter"]),
        })
    return rows


def _cavity85_bigram(a_data: Dict[str, Any]) -> Optional[float]:
    for row in a_data.get("cavity_sweep", []):
        if abs(float(row.get("alpha", -1.0)) - 0.85) < 1e-3:
            return float(row["bigram_f1"])
    return None


def render_markdown_report(
    report: Dict[str, Any],
    val_cache: Dict[str, Any],
    val_gens_by_arm: Dict[str, List[str]],
) -> str:
    """Render Markdown report with exact #075/#091/#092 rows, Go/No-Go checklist, and 12 examples."""
    lines: List[str] = [
        "# Phase 4 v3.5 Dual-Track Bidirectional Broca Flow 50k Report (#093)",
        "",
        "## Headline Comparison (1,000 Unseen Val)",
        "",
        "| Model / Arm | CharAcc Pred | CharAcc Ora | Short<=32 | Long 33-88 | Long BigramF1 | BigramF1 | UnigramF1 | OrderRet | RT z_god (raw/wht) | Cavity85 | NonStut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _add_ref(label: str, r: Dict[str, Any]) -> None:
        lines.append(
            f"| {label} | {_fmt_pct(r['char_pred'])} | {_fmt_pct(r['char_ora'])} | "
            f"{_fmt_pct(r['short'])} | {_fmt_pct(r['long'])} | {_fmt_f3(r['long_bi'])} | "
            f"{_fmt_f3(r['bi_f1'])} | {_fmt_f3(r['uni_f1'])} | {_fmt_f3(r['order'])} | "
            f"{r['rt']} | {_fmt_f3(r['cav85'])} | - |"
        )

    def _add_arm(label: str, pred_m: Optional[Dict[str, Any]], ora_m: Optional[Dict[str, Any]], cav85: Optional[float]) -> None:
        if pred_m is None:
            return
        ora_acc = ora_m["char_acc"] if ora_m is not None else None
        rt_str = f"{pred_m['rt_zgod_cos_raw']:.3f}/{pred_m['rt_zgod_cos_wht']:.3f}"
        lines.append(
            f"| {label} | {_fmt_pct(pred_m['char_acc'])} | {_fmt_pct(ora_acc)} | "
            f"{_fmt_pct(pred_m['short_acc'])} | {_fmt_pct(pred_m['long_acc'])} | "
            f"{_fmt_f3(pred_m.get('long_bigram_f1'))} | {_fmt_f3(pred_m['bigram_f1'])} | "
            f"{_fmt_f3(pred_m['unigram_bag_f1'])} | {_fmt_f3(pred_m['order_retention'])} | "
            f"{rt_str} | {_fmt_f3(cav85)} | {_fmt_pct(pred_m['non_stutter'])} |"
        )

    for label, r in REF_ROWS:
        _add_ref(label, r)
    arms = report.get("arms", {})
    for arm_name in ("cplus_bidir_clean", "cplus_bidir_cavity"):
        if arm_name in arms:
            ad = arms[arm_name]
            _add_arm(f"#093 {arm_name}", ad.get("val_pred"), ad.get("val_oracle"), _cavity85_bigram(ad))
            _add_arm(f"#093 {arm_name} (chunk_only)", ad.get("val_chunk_only"), None, None)
    _add_ref(ORACLE_REF_ROW[0], ORACLE_REF_ROW[1])

    lines += ["", "## Go/No-Go Gate Checklist", ""]
    for arm_name, ad in arms.items():
        vp, g = ad["val_pred"], ad["go_no_go"]
        verdict = "GO" if g["all_passed"] else "NO-GO"
        lines.append(f"### `{arm_name}` — **{verdict}**")
        lines.append(f"- [{'x' if g['gate1_long'] else ' '}] Gate 1: Long CharAcc >= 25% ({_fmt_pct(vp['long_acc'])}) & Long BigramF1 >= 38% ({_fmt_pct(vp['long_bigram_f1'])})")
        lines.append(f"- [{'x' if g['gate2_overall'] else ' '}] Gate 2: Overall CharAcc >= 38% ({_fmt_pct(vp['char_acc'])}) & BigramF1 >= 46% ({_fmt_pct(vp['bigram_f1'])})")
        lines.append(f"- [{'x' if g['gate3_rt_stutter'] else ' '}] Gate 3: RT z_god >= 0.82 ({vp['rt_zgod_cos_raw']:.3f}) & NonStut >= 97% ({_fmt_pct(vp['non_stutter'])})")
        tr = ad["train_200"]
        lines.append(f"- Diagnostics: Train[:200] CharAcc={_fmt_pct(tr['char_acc'])}, LenMAE={vp['len_mae']:.2f}, MeanBeats={vp.get('mean_beats', 0.0):.2f}")

    lines += ["", "## Role-Swap Reconstruction (5 Pairs / 10 Sentences)", "", "| Arm | Pair Order Acc | Sent Order Acc | CharAcc | BigramF1 |", "|---|---:|---:|---:|---:|"]
    for arm_name, ad in arms.items():
        rs = ad.get("role_swap", {})
        lines.append(f"| {arm_name} | {_fmt_pct(rs.get('pair_order_acc'))} | {_fmt_pct(rs.get('sent_order_acc'))} | {_fmt_pct(rs.get('char_acc'))} | {_fmt_f3(rs.get('bigram_f1'))} |")

    lines += ["", "## Cavity Perturbation Sweep (200 Unseen Val)", "", "| Arm | alpha | CharAcc | BigramF1 | OrderRet | RT z_god raw | NonStut |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm_name, ad in arms.items():
        for row in ad.get("cavity_sweep", []):
            lines.append(f"| {arm_name} | {row['alpha']:.2f} | {_fmt_pct(row['char_acc'])} | {_fmt_f3(row['bigram_f1'])} | {_fmt_f3(row['order_retention'])} | {row['rt_zgod_cos_raw']:.3f} | {_fmt_pct(row['non_stutter'])} |")

    lines += ["", "## Side-by-Side Unseen Val Examples (12)", ""]
    for idx, bucket in _select_side_by_side_examples(val_cache["recs"], val_cache["target_len"].tolist(), k=12):
        gt = val_cache["target_texts"][idx].replace("\n", " ")
        lines.append(f"- **[{bucket} #{idx}]** GT (`len={len(gt)}`): `{gt}`")
        for arm_name, gens in val_gens_by_arm.items():
            g_str = gens[idx].replace("\n", " ") if idx < len(gens) else ""
            lines.append(f"  - `{arm_name}`: `{g_str}`")
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v3.5 Dual-Track Bidir Broca Flow 50k Verifier (#093)")
    p.add_argument("--p1_ckpt", type=str, required=True)
    p.add_argument("--translator_ckpt", type=str, required=True)
    p.add_argument("--corpus_path", type=str, default=None)
    p.add_argument("--arm", type=str, default="all", choices=("all", "cplus_bidir_clean", "cplus_bidir_cavity"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--target_chunk_chars", type=int, default=20)
    p.add_argument("--max_chunk_chars", type=int, default=24)
    p.add_argument("--ode_steps", type=int, default=12)
    p.add_argument("--cavity_aug_prob", type=float, default=0.30)
    p.add_argument("--max_train_samples", type=int, default=50000)
    p.add_argument("--max_val_samples", type=int, default=1000)
    p.add_argument("--max_target_len", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=96)
    p.add_argument("--d_flow", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--out_dir", type=str, default="evals/results_phase4_v35_bidir_50k")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p


def _save_arm_ckpt(
    out_dir: str,
    arm_name: str,
    model: DualTrackBidirBrocaFlowV3,
    length_predictor: DualTrackChunkLengthPredictor,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> str:
    ckpt_path = os.path.join(out_dir, f"phase4_v35_{arm_name}.pt")
    torch.save(
        {
            "arm": arm_name,
            "steps": args.steps,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "length_predictor_state_dict": {k: v.cpu() for k, v in length_predictor.state_dict().items()},
            "stats": {k: v.cpu() for k, v in stats.items()},
            "config": {
                "d_sub": model.d_sub, "d_z": model.d_z, "d_macro": model.d_macro, "d_ctx": model.d_ctx,
                "d_flow": model.d_flow, "n_layers": model.n_layers, "n_heads": model.n_heads,
                "vocab_size": model.vocab_size, "max_beats": model.max_beats,
                "target_chunk_chars": args.target_chunk_chars, "max_chunk_chars": args.max_chunk_chars,
                "ode_steps": args.ode_steps,
                "cavity_aug_prob": 0.0 if arm_name == "cplus_bidir_clean" else args.cavity_aug_prob,
            },
        },
        ckpt_path,
    )
    return ckpt_path


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = CharTokenizer()
    pad_id = int(tokenizer.pad_token_id)
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder: HolographicCharEncoderV3CUDA = p1_bundle["encoder"]
    translator = load_pretrained_translator_32d(args.translator_ckpt, encoder.d_sub, encoder.vocab_size, device)

    splits, corpus_src = load_corpus_splits(
        corpus_path=args.corpus_path, max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples, seed=args.seed,
    )
    train_full = build_full_sentence_cache(
        splits["train"], encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    val_full = build_full_sentence_cache(
        splits["val"], encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device
    )
    train_200 = slice_cache(train_full, 200)
    train_beats = build_micro_chunk_cache(
        train_full, encoder, tokenizer, args.target_chunk_chars,
        args.max_chunk_chars, args.max_ctx_len, args.batch_size, device,
    )
    shared_z = torch.cat([train_full["target_z_god"], train_beats["chunk_z_god"]], dim=0)
    stats = compute_whitening_stats(shared_z, train_beats["chunk_h_sub"], train_beats["chunk_len"])

    arms_to_run = ["cplus_bidir_clean", "cplus_bidir_cavity"] if args.arm == "all" else [args.arm]
    report: Dict[str, Any] = {
        "task": "verify_phase4_v35_dual_track_bidir_50k_093",
        "device": str(device), "corpus_source": corpus_src,
        "n_train": len(splits["train"]), "n_val": len(splits["val"]),
        "n_train_beats": int(train_beats["chunk_ids"].size(0)),
        "args": vars(args), "arms": {},
    }
    val_gens_by_arm: Dict[str, List[str]] = {}

    for arm_name in arms_to_run:
        set_seed(args.seed)
        aug_p = 0.0 if arm_name == "cplus_bidir_clean" else float(args.cavity_aug_prob)
        model = DualTrackBidirBrocaFlowV3(
            d_sub=encoder.d_sub, d_z=encoder.z_dim, d_macro=encoder.z_dim, d_ctx=encoder.d_model,
            d_flow=args.d_flow, n_layers=args.n_layers, n_heads=args.n_heads,
            vocab_size=encoder.vocab_size, sub_mean=stats["sub_mean"], sub_std=stats["sub_std"],
            proto_unit=p1_bundle["proto_unit"],
        ).to(device)
        len_pred = DualTrackChunkLengthPredictor(
            d_z=encoder.z_dim, d_macro=encoder.z_dim, d_ctx=encoder.d_model, hidden_dim=args.d_flow,
        ).to(device)
        tr_info = train_bidir_arm(
            arm_name, model, len_pred, translator, encoder, train_beats, stats,
            args.steps, args.batch_size, args.lr, pad_id, args.max_chunk_chars, aug_p, device,
        )
        val_pred = evaluate_multibeat_bidir(
            model, len_pred, translator, encoder, tokenizer, val_full, stats,
            args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
            args.batch_size, args.ode_steps, device, use_macro=True, use_true_len=False, seed=args.seed,
        )
        val_ora = evaluate_multibeat_bidir(
            model, len_pred, translator, encoder, tokenizer, val_full, stats,
            args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
            args.batch_size, args.ode_steps, device, use_macro=True, use_true_len=True, seed=args.seed,
        )
        val_ck = evaluate_multibeat_bidir(
            model, len_pred, translator, encoder, tokenizer, val_full, stats,
            args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
            args.batch_size, args.ode_steps, device, use_macro=False, use_true_len=False, seed=args.seed,
        )
        tr_200_m = evaluate_multibeat_bidir(
            model, len_pred, translator, encoder, tokenizer, train_200, stats,
            args.target_chunk_chars, args.max_chunk_chars, args.max_target_len, args.max_ctx_len,
            args.batch_size, args.ode_steps, device, use_macro=True, use_true_len=False, seed=args.seed,
        )
        arm_entry: Dict[str, Any] = {
            "cavity_aug_prob": aug_p, "train": tr_info,
            "val_pred": _strip_gen_texts(val_pred), "val_oracle": _strip_gen_texts(val_ora),
            "val_chunk_only": _strip_gen_texts(val_ck), "train_200": _strip_gen_texts(tr_200_m),
            "go_no_go": evaluate_go_no_go(val_pred),
            "role_swap": evaluate_role_swap_bidir(model, len_pred, translator, encoder, tokenizer, stats, args, device),
            "cavity_sweep": evaluate_cavity_sweep_bidir(model, len_pred, translator, encoder, tokenizer, val_full, stats, args, device),
        }
        val_gens_by_arm[arm_name] = val_pred["gen_texts"]
        if args.save_ckpt:
            arm_entry["ckpt_path"] = _save_arm_ckpt(args.out_dir, arm_name, model, len_pred, stats, args)
        report["arms"][arm_name] = arm_entry

    json_path = os.path.join(args.out_dir, "phase4_v35_bidir_report.json")
    md_path = os.path.join(args.out_dir, "phase4_v35_bidir_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown_report(report, val_full, val_gens_by_arm))
    print(f"[Done] Wrote {json_path} and {md_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
