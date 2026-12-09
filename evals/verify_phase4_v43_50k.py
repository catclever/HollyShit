#!/usr/bin/env python3
"""
Phase 4 v4.3 Two-Arm 50k Verifier (#097).

Controlled pure-z_god (`uses_h_perp_slots=False`, `num_sem_slots=0`) 50k benchmark
with identical `<=12`-char beat granularity (`target_chunk_chars=10, max_chunk_chars=12,
max_canvas_len=16, canvas_margin=4`) matching #096 `pure_zgod_12`:
  - Arm A (`v43_32d_revisable`): Revisable32DFlowV43 (prototype snapping + locked corruption + warm_start_t=0.50)
  - Arm B (`v43_simplex_flow`):  SimplexFlowBrocaV43 (direct simplex ODE + ExactSpanPointerSimplex + warm_start_t=0.35)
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v4_anchor_flow_cuda import (
    AnchorV4ChunkLengthPredictor,
    split_into_micro_chunks,
)
from model.phase4_v43_simplex_flow_cuda import (
    Revisable32DFlowV43,
    SimplexFlowBrocaV43,
    compute_char_prototypes_32d,
)
from training.core.char_tokenizer import CharTokenizer
from evals.verify_phase4_v3_cplus_50k import (
    _cosine_lr,
    _fmt_f3,
    _fmt_pct,
    _strip_gen_texts,
    build_full_sentence_cache,
    compute_whitening_stats,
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
    load_pretrained_translator_32d,
    resolve_device,
    set_seed,
)
from evals.verify_phase4_v4_anchor_50k import (
    ORACLE_REF_ROW,
    _cavity85_bigram,
    _move_state_to_cpu,
    encode_real_active_ctx,
    evaluate_v4_scorecard,
    pack_real_active_ctx_ids,
    score_generated_texts_v4,
)
from evals.verify_phase4_v42_pure_zgod_50k import (
    apply_pure_zgod_cavity_augmentation,
    build_pure_zgod_chunk_cache,
)

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "v43_32d_revisable": {
        "model_kind": "revisable_32d",
        "warm_start_t": 0.50,
        "target_chunk_chars": 10,
        "max_chunk_chars": 12,
        "max_canvas_len": 16,
        "canvas_margin": 4,
    },
    "v43_simplex_flow": {
        "model_kind": "simplex_flow",
        "warm_start_t": 0.35,
        "target_chunk_chars": 10,
        "max_chunk_chars": 12,
        "max_canvas_len": 16,
        "canvas_margin": 4,
    },
}

REF_ROWS: List[Tuple[str, Dict[str, Any]]] = [
    ("#093 cplus_bidir_clean", {"char_pred": 0.338, "char_ora": 0.417, "short": 0.407, "long": 0.177, "long_bi": 0.302, "bi_f1": 0.401, "order": 0.631, "rt": "0.748/0.635", "sem_r1": None, "ent_rec": None, "cav85": None, "non_stut": 0.988}),
    ("#094 clean (h_perp ref)", {"char_pred": 0.572, "char_ora": 0.668, "short": 0.641, "long": 0.414, "long_bi": 0.528, "bi_f1": 0.620, "order": 0.786, "rt": "0.864/0.802", "sem_r1": 0.954, "ent_rec": 0.500, "cav85": 0.404, "non_stut": 0.978}),
    ("#096 pure_zgod_24 (4-rd)", {"char_pred": 0.318, "char_ora": 0.400, "short": 0.382, "long": 0.169, "long_bi": 0.323, "bi_f1": 0.410, "order": 0.635, "rt": "0.772/0.659", "sem_r1": 0.826, "ent_rec": 0.218, "cav85": 0.328, "non_stut": 0.991}),
    ("#096 pure_zgod_12 (4-rd)", {"char_pred": 0.380, "char_ora": 0.473, "short": 0.449, "long": 0.223, "long_bi": 0.357, "bi_f1": 0.450, "order": 0.666, "rt": "0.783/0.681", "sem_r1": 0.871, "ent_rec": 0.252, "cav85": 0.333, "non_stut": 0.990}),
]


def _slice_active_ids(
    p_act_ids: torch.Tensor,
    a_mask: torch.Tensor,
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    bsz, eff_len = a_mask.size(0), a_mask.size(1)
    if bool(a_mask.any()):
        return p_act_ids[:, :eff_len].to(device=device, dtype=torch.long)
    return torch.full((bsz, eff_len), int(pad_id), device=device, dtype=torch.long)


def build_v43_arm_models(
    arm_spec: Dict[str, Any],
    encoder: HolographicCharEncoderV3CUDA,
    p1_bundle: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    char_proto_phys: Optional[torch.Tensor],
    pad_id: int,
    d_flow: int,
    n_layers: int,
    n_heads: int,
    device: torch.device,
) -> Tuple[nn.Module, AnchorV4ChunkLengthPredictor]:
    """Instantiate pure-z_god v4.3 decoder arm (`num_sem_slots=0`) + shared length predictor."""
    kind = str(arm_spec["model_kind"])
    if kind == "revisable_32d":
        model: nn.Module = Revisable32DFlowV43(
            d_sub=encoder.d_sub, d_z=encoder.z_dim, d_model=encoder.d_model,
            d_macro=encoder.z_dim, d_ctx=encoder.d_model, d_flow=d_flow,
            num_sem_slots=0, n_layers=n_layers, n_heads=n_heads,
            vocab_size=encoder.vocab_size, max_beats=16,
            sub_mean=stats["sub_mean"], sub_std=stats["sub_std"],
            proto_unit=p1_bundle["proto_unit"], tok_emb_unit=p1_bundle["tok_emb_unit"],
        ).to(device)
        if char_proto_phys is not None:
            model.set_char_proto_phys(char_proto_phys, pad_id=pad_id)
    elif kind == "simplex_flow":
        model = SimplexFlowBrocaV43(
            d_z=encoder.z_dim, d_model=encoder.d_model, d_macro=encoder.z_dim,
            d_ctx=encoder.d_model, d_flow=d_flow, n_layers=n_layers, n_heads=n_heads,
            vocab_size=encoder.vocab_size, max_beats=16,
            tok_emb_unit=p1_bundle["tok_emb_unit"],
        ).to(device)
    else:
        raise ValueError(f"Unsupported model_kind={kind!r}")

    len_pred = AnchorV4ChunkLengthPredictor(
        d_z=encoder.z_dim, d_model=encoder.d_model, d_macro=encoder.z_dim,
        d_ctx=encoder.d_model, hidden_dim=d_flow, max_beats=16,
    ).to(device)
    return model, len_pred


def _save_resume_ckpt(
    resume_path: str,
    arm_name: str,
    step: int,
    steps: int,
    model: nn.Module,
    length_predictor: AnchorV4ChunkLengthPredictor,
    optimizer: torch.optim.Optimizer,
    history: List[Dict[str, float]],
    elapsed_s: float,
    device: torch.device,
) -> None:
    _sync_if_cuda(device)
    os.makedirs(os.path.dirname(resume_path) or ".", exist_ok=True)
    rng_state: Dict[str, Any] = {"device_type": device.type, "cpu_rng_state": torch.get_rng_state()}
    if device.type == "cuda" and torch.cuda.is_available():
        rng_state["cuda_rng_state"] = torch.cuda.get_rng_state(device)
    tmp_path = f"{resume_path}.tmp"
    torch.save(
        {
            "arm": arm_name, "step": int(step), "steps": int(steps),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "length_predictor_state_dict": {k: v.detach().cpu() for k, v in length_predictor.state_dict().items()},
            "optimizer_state_dict": _move_state_to_cpu(optimizer.state_dict()),
            "history": history, "elapsed_s": float(elapsed_s), "rng_state": rng_state,
        },
        tmp_path,
    )
    os.replace(tmp_path, resume_path)


def train_v43_arm(
    arm_name: str,
    model: nn.Module,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: Optional[nn.Module],
    encoder: HolographicCharEncoderV3CUDA,
    train_beats: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    pad_id: int,
    max_canvas_len: int,
    canvas_margin: int,
    cavity_aug_prob: float,
    stutter_weight: float,
    locked_corrupt_prob: float,
    device: torch.device,
    full_mask_prob: float = 0.30,
    macro_dropout: float = 0.20,
    save_every: int = 3000,
    resume_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a pure-z_god v4.3 arm (`Revisable32DFlowV43` or `SimplexFlowBrocaV43`) with atomic resume."""
    if translator is not None:
        translator.eval()
        for p in translator.parameters():
            p.requires_grad_(False)
    model.train()
    length_predictor.train()

    params = list(model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, betas=(0.9, 0.99))
    g_mean, g_std = stats["g_mean"].to(device), stats["g_std"].to(device)
    amp_ctx, _ = get_amp_context(device)
    n_items = int(train_beats["chunk_ids"].size(0))

    resume_path = os.path.join(resume_dir, f"resume_{arm_name}.pt") if resume_dir else None
    start_step, history, elapsed_prior_s = 0, [], 0.0
    if resume_path is not None and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        length_predictor.load_state_dict(ckpt["length_predictor_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        history = list(ckpt.get("history", []))
        elapsed_prior_s = float(ckpt.get("elapsed_s", 0.0))
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict) and rng_state.get("device_type") == device.type:
            if "cpu_rng_state" in rng_state:
                torch.set_rng_state(rng_state["cpu_rng_state"].cpu().to(torch.uint8))
            if device.type == "cuda" and "cuda_rng_state" in rng_state and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng_state["cuda_rng_state"].cpu().to(torch.uint8), device)
        print(f"[RESUME] Loaded {arm_name} from step {start_step}/{steps}", flush=True)

    t0 = time.perf_counter()
    for step in range(start_step + 1, steps + 1):
        cur_lr = _cosine_lr(step - 1, steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_items, (batch_size,))
        p_idx = train_beats["parent_idx"][idx]
        tgt_ids = train_beats["chunk_ids"][idx].to(device)
        tgt_len = train_beats["chunk_len"][idx].to(device)
        tgt_h = train_beats["chunk_h_sub"][idx].to(device)
        z_chunk_raw = train_beats["chunk_z_god"][idx].to(device)
        z_chunk_clean_wht = (z_chunk_raw - g_mean) / g_std
        if cavity_aug_prob > 0.0:
            z_chunk_aug_raw, _ = apply_pure_zgod_cavity_augmentation(z_chunk_raw, cavity_aug_prob, 0.85, 1.00)
            z_chunk_aug_wht = (z_chunk_aug_raw - g_mean) / g_std
        else:
            z_chunk_aug_wht = z_chunk_clean_wht

        z_macro = (train_beats["parent_z_god"][p_idx].to(device) - g_mean) / g_std
        has_macro = (torch.rand(batch_size, device=device) > macro_dropout).float()
        beat_idx = train_beats["beat_idx"][idx].to(device)
        ctx_tokens, ctx_mask = encode_ctx_batch(encoder, train_beats["prefix_ctx_ids"][idx], pad_id, device)
        p_act_ids = train_beats["parent_active_ctx_ids"][p_idx]
        a_tokens, a_h_sub, a_mask = encode_real_active_ctx(encoder, p_act_ids, pad_id, device)
        a_ids = _slice_active_ids(p_act_ids, a_mask, pad_id, device)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            loss, metrics = model.compute_loss(
                target_ids=tgt_ids, target_h_sub=tgt_h, valid_len=tgt_len,
                z_chunk_wht=z_chunk_aug_wht, sem_slots=None, sem_slot_valid=None,
                translator=translator, z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
                ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
                length_predictor=length_predictor, full_mask_prob=full_mask_prob,
                canvas_margin=canvas_margin, max_canvas_len=max_canvas_len, pad_token_id=pad_id,
                a_ids=a_ids, z_chunk_clean_wht=z_chunk_clean_wht,
                stutter_weight=stutter_weight, locked_corrupt_prob=locked_corrupt_prob,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step == 100 or step % 500 == 0 or step == steps:
            _sync_if_cuda(device)
            elapsed_now = elapsed_prior_s + float(time.perf_counter() - t0)
            row = {"step": float(step), "lr": float(cur_lr), "elapsed_s": elapsed_now}
            row.update(metrics)
            history.append(row)
            core = (
                f"x1={row['loss_x1']:.4f} ce={row['loss_trans_ce']:.4f}"
                if "loss_x1" in row
                else f"ce_v={row.get('loss_ce_valid', 0.0):.4f} ce_t={row.get('loss_ce_tail', 0.0):.4f}"
            )
            print(
                f"[{arm_name}] step {step}/{steps} | loss={row['loss_total']:.4f} {core} "
                f"len={row['loss_len']:.4f} stut={row['loss_stutter']:.4f} ptr={row['loss_ptr']:.4f} "
                f"p_copy={row['mean_p_copy']:.3f} lock={row['locked_frac']:.2f} corr={row.get('corrupt_frac', 0.0):.2f} "
                f"lr={cur_lr:.2e} ({elapsed_now:.1f}s)",
                flush=True,
            )

        if resume_path is not None and int(save_every) > 0 and (step % int(save_every) == 0):
            _save_resume_ckpt(
                resume_path, arm_name, step, steps, model, length_predictor, optimizer,
                history, elapsed_prior_s + float(time.perf_counter() - t0), device,
            )

    model.eval()
    length_predictor.eval()
    return {"history": history, "train_seconds": elapsed_prior_s + float(time.perf_counter() - t0)}


@torch.no_grad()
def evaluate_v43_multibeat(
    model: nn.Module,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: Optional[nn.Module],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    target_chunk_chars: int,
    max_chunk_chars: int,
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
    revision_enabled: bool = True,
    use_macro: bool = True,
    use_true_len: bool = False,
    cavity_alpha: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sequential multi-beat pure z_god rollout with revisable Mask-Predict & revision telemetry."""
    model.eval()
    length_predictor.eval()
    pad_id = int(tokenizer.pad_token_id)
    target_texts, ctx_texts = cache["target_texts"], cache["ctx_texts"]
    n = len(target_texts)

    item_chunks, flat_chunks, flat_map = [], [], []
    for t_txt in target_texts:
        cks = split_into_micro_chunks(t_txt, target_chunk_chars, max_chunk_chars) or [t_txt[:max_chunk_chars] or " "]
        item_chunks.append(cks)
        flat_map.append(list(range(len(flat_chunks), len(flat_chunks) + len(cks))))
        flat_chunks.extend(cks)

    nf = len(flat_chunks)
    flat_ids, flat_lens = pack_id_sequences(
        [encode_raw_char_ids(ck, tokenizer, max_len=max_chunk_chars, from_tail=False) for ck in flat_chunks],
        max_len=max_chunk_chars, pad_id=pad_id,
    )
    flat_z = torch.zeros((nf, encoder.z_dim), dtype=torch.float32)
    amp_ctx, _ = get_amp_context(device)
    for s in range(0, nf, batch_size):
        e = min(s + batch_size, nf)
        b_ids = flat_ids[s:e].to(device)
        b_mask = (b_ids != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=False, center_subspace=True)
        flat_z[s:e] = out["z_god"].float().cpu()

    macro_z_all = cache["target_z_god"].float()
    if cavity_alpha < 1.0 - 1e-7:
        gen = torch.Generator().manual_seed(seed)
        flat_z = _spherical_mix_exact(flat_z, torch.randn(flat_z.shape, generator=gen), cavity_alpha)
        macro_z_all = _spherical_mix_exact(macro_z_all, torch.randn(macro_z_all.shape, generator=gen), cavity_alpha)

    active_ctx_ids, _ = pack_real_active_ctx_ids(ctx_texts, tokenizer, max_active_len=max_active_len)
    g_mean, g_std = stats["g_mean"].to(device), stats["g_std"].to(device)
    max_m = max((len(cks) for cks in item_chunks), default=0)
    spoken: List[List[str]] = [[] for _ in range(n)]
    p_copy_wsum, rev_wsum, beat_cnt = 0.0, 0.0, 0
    is_simplex = isinstance(model, SimplexFlowBrocaV43)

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
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tokenizer, max_len=max_ctx_len, from_tail=True) for pt in pfx_texts],
                max_len=max_ctx_len, pad_id=pad_id,
            )
            ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
            b_act_ids = active_ctx_ids[b_items]
            a_tokens, a_h_sub, a_mask = encode_real_active_ctx(encoder, b_act_ids, pad_id, device)
            t_len = flat_lens[f_idx].to(device) if use_true_len else None
            sample_gen = torch.Generator(device=device).manual_seed(seed + k * 10007 + s) if device.type in ("cpu", "cuda") else None

            sample_kwargs: Dict[str, Any] = {
                "z_chunk_wht": z_ck, "sem_slots": None, "sem_slot_valid": None, "translator": translator,
                "z_macro_wht": z_mc, "has_macro": has_m, "beat_idx": b_idx_t,
                "ctx_tokens": ctx_tokens, "ctx_mask": ctx_mask,
                "a_tokens": a_tokens, "a_h_sub": a_h_sub, "a_mask": a_mask,
                "length_predictor": length_predictor, "num_rounds": num_rounds,
                "ode_steps_per_round": ode_steps_per_round, "warm_start_t": warm_start_t,
                "revision_enabled": revision_enabled, "use_true_len": use_true_len, "true_len": t_len,
                "canvas_margin": canvas_margin, "max_canvas_len": max_canvas_len,
                "pad_token_id": pad_id, "tokenizer": tokenizer, "generator": sample_gen,
            }
            if is_simplex:
                sample_kwargs["a_ids"] = _slice_active_ids(b_act_ids, a_mask, pad_id, device)

            with amp_ctx:
                out = model.sample_batch_revisable(**sample_kwargs)
            p_copy_wsum += float(out["mean_p_copy"]) * len(b_items)
            rev_wsum += float(out.get("mean_revisions_per_beat", 0.0)) * len(b_items)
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
    metrics["gen_texts"] = gen_texts
    return metrics


@torch.no_grad()
def evaluate_role_swap_v43(
    model: nn.Module,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: Optional[nn.Module],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    stats: Dict[str, torch.Tensor],
    arm_spec: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate 5 Role-Swap pairs (10 sentences) in pure z_god v4.3 mode."""
    recs = [{"target_text": txt, "ctx_text": ""} for sp in SWAP_PROBE_SPECS for txt in (sp["sent_a"], sp["sent_b"])]
    swap_cache = build_full_sentence_cache(recs, encoder, tokenizer, args.max_target_len, args.max_ctx_len, args.batch_size, device)
    res = evaluate_v43_multibeat(
        model, length_predictor, translator, encoder, tokenizer, swap_cache, stats,
        arm_spec["target_chunk_chars"], arm_spec["max_chunk_chars"], arm_spec["max_canvas_len"], arm_spec["canvas_margin"],
        args.max_target_len, args.max_ctx_len, args.max_active_len, args.batch_size,
        args.num_rounds, args.ode_steps_per_round, float(arm_spec["warm_start_t"]), device,
        revision_enabled=True, use_macro=True, use_true_len=False, seed=args.seed,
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
        "details": details,
    }


@torch.no_grad()
def evaluate_cavity_sweep_v43(
    model: nn.Module,
    length_predictor: AnchorV4ChunkLengthPredictor,
    translator: Optional[nn.Module],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    val_cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    arm_spec: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    alphas: Tuple[float, ...] = (1.00, 0.85, 0.70, 0.55),
) -> List[Dict[str, Any]]:
    """Hypersphere cavity sweep (`z_chunk + z_macro` only, strictly zero h_perp) on up to 200 unseen Val items."""
    sub_cache = slice_cache(val_cache, 200)
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        r = evaluate_v43_multibeat(
            model, length_predictor, translator, encoder, tokenizer, sub_cache, stats,
            arm_spec["target_chunk_chars"], arm_spec["max_chunk_chars"], arm_spec["max_canvas_len"], arm_spec["canvas_margin"],
            args.max_target_len, args.max_ctx_len, args.max_active_len, args.batch_size,
            args.num_rounds, args.ode_steps_per_round, float(arm_spec["warm_start_t"]), device,
            revision_enabled=True, use_macro=True, use_true_len=False, cavity_alpha=alpha, seed=args.seed,
        )
        rows.append({
            "alpha": float(alpha), "char_acc": float(r["char_acc"]), "bigram_f1": float(r["bigram_f1"]),
            "unigram_bag_f1": float(r["unigram_bag_f1"]), "order_retention": float(r["order_retention"]),
            "rt_zgod_cos_raw": float(r["rt_zgod_cos_raw"]), "sem_r1": float(r["sem_r1"]),
            "entity_recall": float(r["entity_recall"]), "non_stutter": float(r["non_stutter"]),
            "mean_revisions_per_beat": float(r["mean_revisions_per_beat"]),
            "mean_p_copy": float(r["mean_p_copy"]),
        })
    return rows


def format_markdown_report_v43(
    report: Dict[str, Any],
    val_cache: Dict[str, Any],
    val_gens_by_arm: Dict[str, List[str]],
) -> str:
    """Render Markdown report with #093-#096 refs, Rev/Beat, ablations, scorecard & 12 side-by-side examples."""
    lines: List[str] = [
        "# Phase 4 v4.3 Revisable 32D vs Simplex Flow Two-Arm 50k Report (#097)",
        "",
        "## Headline Comparison (1,000 Unseen Val)",
        "",
        "| Model / Arm | MeanBeats | Rev/Beat | CharAcc Pred | CharAcc Ora | Short<=32 | Long 33-88 | Long BigramF1 | BigramF1 | OrderRet | RT z_god (raw/wht) | Val-1000 Sem R@1 | EntityRecall | Cavity85 | NonStut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _add_ref(label: str, r: Dict[str, Any]) -> None:
        lines.append(
            f"| {label} | - | - | {_fmt_pct(r['char_pred'])} | {_fmt_pct(r['char_ora'])} | "
            f"{_fmt_pct(r['short'])} | {_fmt_pct(r['long'])} | {_fmt_f3(r['long_bi'])} | "
            f"{_fmt_f3(r['bi_f1'])} | {_fmt_f3(r['order'])} | {r['rt']} | "
            f"{_fmt_pct(r['sem_r1'])} | {_fmt_pct(r['ent_rec'])} | {_fmt_f3(r['cav85'])} | {_fmt_pct(r['non_stut'])} |"
        )

    def _add_arm(label: str, pm: Optional[Dict[str, Any]], om: Optional[Dict[str, Any]], cav85: Optional[float]) -> None:
        if pm is None:
            return
        ora_acc = om["char_acc"] if om is not None else None
        rt_str = f"{pm['rt_zgod_cos_raw']:.3f}/{pm['rt_zgod_cos_wht']:.3f}"
        mb = f"{pm['mean_beats']:.2f}" if pm.get("mean_beats") is not None else "-"
        rb = f"{pm['mean_revisions_per_beat']:.2f}" if pm.get("mean_revisions_per_beat") is not None else "-"
        lines.append(
            f"| {label} | {mb} | {rb} | {_fmt_pct(pm['char_acc'])} | {_fmt_pct(ora_acc)} | "
            f"{_fmt_pct(pm['short_acc'])} | {_fmt_pct(pm['long_acc'])} | "
            f"{_fmt_f3(pm.get('long_bigram_f1'))} | {_fmt_f3(pm['bigram_f1'])} | "
            f"{_fmt_f3(pm['order_retention'])} | {rt_str} | "
            f"{_fmt_pct(pm.get('sem_r1'))} | {_fmt_pct(pm.get('entity_recall'))} | "
            f"{_fmt_f3(cav85)} | {_fmt_pct(pm['non_stutter'])} |"
        )

    for label, r in REF_ROWS:
        _add_ref(label, r)
    arms = report.get("arms", {})
    for arm_name in ("v43_32d_revisable", "v43_simplex_flow"):
        if arm_name in arms:
            ad = arms[arm_name]
            _add_arm(f"#097 {arm_name} (4-rd rev)", ad.get("val_pred"), ad.get("val_oracle"), _cavity85_bigram(ad))
            if ad.get("val_norev") is not None:
                _add_arm(f"#097 {arm_name} (val_norev)", ad.get("val_norev"), None, None)
            if ad.get("val_1round") is not None:
                _add_arm(f"#097 {arm_name} (val_1round)", ad.get("val_1round"), None, None)
            _add_arm(f"#097 {arm_name} (chunk_only)", ad.get("val_chunk_only"), None, None)
    _add_ref(ORACLE_REF_ROW[0], ORACLE_REF_ROW[1])

    lines += ["", "## 3-Axis Paraphrase Scorecard & Revision Telemetry", ""]
    for arm_name, ad in arms.items():
        vp, rs, sc = ad["val_pred"], ad["role_swap"], ad["scorecard"]
        verdict = "GO" if sc["all_passed"] else "NO-GO"
        lines.append(f"### `{arm_name}` — **{verdict}** (`uses_h_perp_slots={ad.get('uses_h_perp_slots', False)}`, `warm_start_t={ad.get('warm_start_t', 0.0):.2f}`)")
        lines.append(f"- [{'x' if sc['axis1_rt_zgod_ge_085'] else ' '}] Axis 1a: RT z_god >= 0.85 ({vp['rt_zgod_cos_raw']:.3f} raw / {vp['rt_zgod_cos_wht']:.3f} wht)")
        lines.append(f"- [{'x' if sc['axis1_sem_r1_ge_85'] else ' '}] Axis 1b: Val-1000 Sem R@1 >= 85% ({_fmt_pct(vp['sem_r1'])}, R@5={_fmt_pct(vp['sem_r5'])}, MRR={vp['sem_mrr']:.3f})")
        lines.append(f"- [{'x' if sc['axis1_role_swap_disc_ge_80'] else ' '}] Axis 1c: Role-Swap SemDiscAcc ({_fmt_pct(rs['sem_disc_acc'])}, margin={rs['sem_disc_margin']:+.4f})")
        lines.append(f"- [{'x' if sc['axis2_non_stutter_ge_98'] else ' '}] Axis 2: NonStut >= 98% (target >=99%: {'PASS' if sc['axis2_non_stutter_ge_99'] else 'MISS'}, actual={_fmt_pct(vp['non_stutter'])})")
        lines.append(f"- [{'x' if sc['axis3_entity_recall_ge_50'] else ' '}] Axis 3: EntityRecall ({_fmt_pct(vp['entity_recall'])} micro / {_fmt_pct(vp['entity_recall_macro'])} macro, {vp['n_entities_hit']}/{vp['n_entities_total']} across {vp['n_items_with_entities']} items)")
        tr = ad["train_200"]
        lines.append(
            f"- Diagnostics: Train[:200] CharAcc={_fmt_pct(tr['char_acc'])}, LenMAE={vp['len_mae']:.2f}, "
            f"MeanBeats={vp.get('mean_beats', 0.0):.2f}, Rev/Beat={vp.get('mean_revisions_per_beat', 0.0):.2f}, "
            f"Mean p_copy={vp.get('mean_p_copy', 0.0):.3f}"
        )
        if ad.get("val_norev") is not None:
            vn = ad["val_norev"]
            lines.append(
                f"- No-revision ablation (`val_norev`): CharAcc={_fmt_pct(vn['char_acc'])}, "
                f"BigramF1={_fmt_f3(vn['bigram_f1'])}, RT={vn['rt_zgod_cos_raw']:.3f}, "
                f"Sem R@1={_fmt_pct(vn['sem_r1'])}, NonStut={_fmt_pct(vn['non_stutter'])}, "
                f"Rev/Beat={vn.get('mean_revisions_per_beat', 0.0):.2f}"
            )
        if ad.get("val_1round") is not None:
            v1 = ad["val_1round"]
            lines.append(
                f"- 1-round ablation (`val_1round`, 1x16): CharAcc={_fmt_pct(v1['char_acc'])}, "
                f"BigramF1={_fmt_f3(v1['bigram_f1'])}, RT={v1['rt_zgod_cos_raw']:.3f}, "
                f"Sem R@1={_fmt_pct(v1['sem_r1'])}, NonStut={_fmt_pct(v1['non_stutter'])}"
            )

    lines += ["", "## Role-Swap Reconstruction (5 Pairs / 10 Sentences)", "", "| Arm | Pair Order Acc | Sent Order Acc | SemDiscAcc | SemDiscMargin | CharAcc | BigramF1 | Rev/Beat |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm_name, ad in arms.items():
        rs = ad.get("role_swap", {})
        lines.append(
            f"| {arm_name} | {_fmt_pct(rs.get('pair_order_acc'))} | {_fmt_pct(rs.get('sent_order_acc'))} | "
            f"{_fmt_pct(rs.get('sem_disc_acc'))} | {float(rs.get('sem_disc_margin', 0.0)):+.4f} | "
            f"{_fmt_pct(rs.get('char_acc'))} | {_fmt_f3(rs.get('bigram_f1'))} | {float(rs.get('mean_revisions_per_beat', 0.0)):.2f} |"
        )

    lines += ["", "## Cavity Perturbation Sweep (200 Unseen Val)", "", "| Arm | alpha | CharAcc | BigramF1 | OrderRet | RT z_god raw | Sem R@1 | EntityRecall | NonStut | Rev/Beat |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm_name, ad in arms.items():
        for row in ad.get("cavity_sweep", []):
            lines.append(
                f"| {arm_name} | {row['alpha']:.2f} | {_fmt_pct(row['char_acc'])} | {_fmt_f3(row['bigram_f1'])} | "
                f"{_fmt_f3(row['order_retention'])} | {row['rt_zgod_cos_raw']:.3f} | "
                f"{_fmt_pct(row['sem_r1'])} | {_fmt_pct(row['entity_recall'])} | {_fmt_pct(row['non_stutter'])} | "
                f"{float(row.get('mean_revisions_per_beat', 0.0)):.2f} |"
            )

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
    p = argparse.ArgumentParser(description="Phase 4 v4.3 Revisable 32D vs Simplex Flow 50k Verifier (#097)")
    p.add_argument("--p1_ckpt", type=str, required=True)
    p.add_argument("--translator_ckpt", type=str, required=True)
    p.add_argument("--corpus_path", type=str, default=None)
    p.add_argument("--arm", type=str, default="all", choices=("all", "v43_32d_revisable", "v43_simplex_flow"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d_flow", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--cavity_aug_prob", type=float, default=0.15)
    p.add_argument("--stutter_weight", type=float, default=15.0)
    p.add_argument("--locked_corrupt_prob", type=float, default=0.12)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--ode_steps_per_round", type=int, default=6)
    p.add_argument("--max_target_len", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=96)
    p.add_argument("--max_active_len", type=int, default=192)
    p.add_argument("--max_train_samples", type=int, default=50000)
    p.add_argument("--max_val_samples", type=int, default=1000)
    p.add_argument("--out_dir", type=str, default="evals/results_phase4_v43_50k")
    p.add_argument("--save_every", type=int, default=3000)
    p.add_argument("--resume_dir", type=str, default="")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


def _save_arm_ckpt(
    out_dir: str,
    arm_name: str,
    arm_spec: Dict[str, Any],
    model: nn.Module,
    length_predictor: AnchorV4ChunkLengthPredictor,
    stats: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> str:
    ckpt_path = os.path.join(out_dir, f"phase4_v43_{arm_name}.pt")
    cfg: Dict[str, Any] = {
        "model_kind": arm_spec["model_kind"],
        "warm_start_t": float(arm_spec["warm_start_t"]),
        "d_z": int(model.d_z), "d_model": int(model.d_model),
        "d_macro": int(model.d_macro), "d_ctx": int(model.d_ctx), "d_flow": int(model.d_flow),
        "num_sem_slots": 0, "uses_h_perp_slots": False,
        "n_layers": int(model.n_layers), "n_heads": int(model.n_heads),
        "vocab_size": int(model.vocab_size), "max_beats": int(model.max_beats),
        "target_chunk_chars": int(arm_spec["target_chunk_chars"]),
        "max_chunk_chars": int(arm_spec["max_chunk_chars"]),
        "max_canvas_len": int(arm_spec["max_canvas_len"]),
        "canvas_margin": int(arm_spec["canvas_margin"]),
        "num_rounds": int(args.num_rounds), "ode_steps_per_round": int(args.ode_steps_per_round),
        "max_active_len": int(args.max_active_len),
        "cavity_aug_prob": float(args.cavity_aug_prob),
        "stutter_weight": float(args.stutter_weight),
        "locked_corrupt_prob": float(args.locked_corrupt_prob),
    }
    if hasattr(model, "d_sub"):
        cfg["d_sub"] = int(model.d_sub)
    if hasattr(model, "simplex_gamma"):
        cfg["simplex_gamma"] = float(model.simplex_gamma)
        cfg["simplex_tau"] = float(model.simplex_tau)
    tmp_path = f"{ckpt_path}.tmp"
    torch.save(
        {
            "arm": arm_name, "model_kind": arm_spec["model_kind"],
            "steps": int(args.steps), "uses_h_perp_slots": False,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "length_predictor_state_dict": {k: v.detach().cpu() for k, v in length_predictor.state_dict().items()},
            "stats": {k: v.detach().cpu() for k, v in stats.items()},
            "config": cfg,
        },
        tmp_path,
    )
    os.replace(tmp_path, ckpt_path)
    return ckpt_path


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    resume_dir = args.resume_dir or args.out_dir
    os.makedirs(resume_dir, exist_ok=True)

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

    arms_to_run = ["v43_32d_revisable", "v43_simplex_flow"] if args.arm == "all" else [args.arm]
    report: Dict[str, Any] = {
        "task": "verify_phase4_v43_50k_097",
        "uses_h_perp_slots": False,
        "device": str(device), "corpus_source": corpus_src,
        "n_train": len(splits["train"]), "n_val": len(splits["val"]),
        "args": vars(args), "arms": {},
    }
    val_gens_by_arm: Dict[str, List[str]] = {}

    # Shared <=12-char pure-z_god beat cache, whitening stats & 32-D prototypes (computed ONCE for both arms)
    needs_work = any(not os.path.isfile(os.path.join(args.out_dir, f"arm_done_{a}.json")) for a in arms_to_run)
    train_beats: Optional[Dict[str, Any]] = None
    stats: Optional[Dict[str, torch.Tensor]] = None
    char_proto_phys: Optional[torch.Tensor] = None
    if needs_work:
        set_seed(args.seed)
        train_beats = build_pure_zgod_chunk_cache(
            train_full, encoder, tokenizer,
            target_chunk_chars=10, max_chunk_chars=12,
            max_ctx_len=args.max_ctx_len, max_active_len=args.max_active_len,
            batch_size=args.batch_size, device=device,
        )
        shared_z = torch.cat([train_full["target_z_god"], train_beats["chunk_z_god"]], dim=0)
        stats = compute_whitening_stats(shared_z, train_beats["chunk_h_sub"], train_beats["chunk_len"])
        char_proto_phys = compute_char_prototypes_32d(
            train_beats["chunk_ids"], train_beats["chunk_h_sub"], train_beats["chunk_len"],
            encoder.vocab_size, encoder=encoder, pad_id=pad_id, device=device,
        )

    for arm_name in arms_to_run:
        arm_spec = ARM_SPECS[arm_name]
        done_path = os.path.join(args.out_dir, f"arm_done_{arm_name}.json")
        resume_path = os.path.join(resume_dir, f"resume_{arm_name}.pt")
        if os.path.isfile(done_path):
            with open(done_path, "r", encoding="utf-8") as f:
                done_payload = json.load(f)
            report["arms"][arm_name] = done_payload["arm_entry"]
            val_gens_by_arm[arm_name] = list(done_payload.get("val_gens", []))
            print(f"[SKIP] Loaded completed arm {arm_name} from {done_path}", flush=True)
            continue

        assert train_beats is not None and stats is not None
        set_seed(args.seed)
        model, len_pred = build_v43_arm_models(
            arm_spec, encoder, p1_bundle, stats, char_proto_phys, pad_id,
            args.d_flow, args.n_layers, args.n_heads, device,
        )
        tr_info = train_v43_arm(
            arm_name, model, len_pred, translator, encoder, train_beats, stats,
            args.steps, args.batch_size, args.lr, pad_id,
            int(arm_spec["max_canvas_len"]), int(arm_spec["canvas_margin"]),
            float(args.cavity_aug_prob), float(args.stutter_weight), float(args.locked_corrupt_prob),
            device, save_every=args.save_every, resume_dir=resume_dir,
        )

        def _eval(
            cache_obj: Dict[str, Any], nr: int, osr: int,
            revision_enabled: bool = True, use_macro: bool = True, use_true_len: bool = False,
        ) -> Dict[str, Any]:
            return evaluate_v43_multibeat(
                model, len_pred, translator, encoder, tokenizer, cache_obj, stats,
                int(arm_spec["target_chunk_chars"]), int(arm_spec["max_chunk_chars"]),
                int(arm_spec["max_canvas_len"]), int(arm_spec["canvas_margin"]),
                args.max_target_len, args.max_ctx_len, args.max_active_len, args.batch_size,
                nr, osr, float(arm_spec["warm_start_t"]), device,
                revision_enabled=revision_enabled, use_macro=use_macro, use_true_len=use_true_len, seed=args.seed,
            )

        val_pred = _eval(val_full, args.num_rounds, args.ode_steps_per_round, revision_enabled=True)
        val_norev = _eval(val_full, args.num_rounds, args.ode_steps_per_round, revision_enabled=False)
        val_1round = _eval(val_full, 1, 16, revision_enabled=False)
        val_ora = _eval(val_full, args.num_rounds, args.ode_steps_per_round, revision_enabled=True, use_true_len=True)
        val_ck = _eval(val_full, args.num_rounds, args.ode_steps_per_round, revision_enabled=True, use_macro=False)
        tr_200_m = _eval(train_200, args.num_rounds, args.ode_steps_per_round, revision_enabled=True)
        role_swap = evaluate_role_swap_v43(model, len_pred, translator, encoder, tokenizer, stats, arm_spec, args, device)
        cavity_sweep = evaluate_cavity_sweep_v43(model, len_pred, translator, encoder, tokenizer, val_full, stats, arm_spec, args, device)

        arm_entry: Dict[str, Any] = {
            "uses_h_perp_slots": False, "model_kind": arm_spec["model_kind"],
            "warm_start_t": float(arm_spec["warm_start_t"]),
            "target_chunk_chars": int(arm_spec["target_chunk_chars"]),
            "max_chunk_chars": int(arm_spec["max_chunk_chars"]),
            "max_canvas_len": int(arm_spec["max_canvas_len"]),
            "n_train_beats": int(train_beats["chunk_ids"].size(0)),
            "cavity_aug_prob": float(args.cavity_aug_prob),
            "stutter_weight": float(args.stutter_weight),
            "locked_corrupt_prob": float(args.locked_corrupt_prob),
            "train": tr_info,
            "val_pred": _strip_gen_texts(val_pred), "val_norev": _strip_gen_texts(val_norev),
            "val_1round": _strip_gen_texts(val_1round), "val_oracle": _strip_gen_texts(val_ora),
            "val_chunk_only": _strip_gen_texts(val_ck), "train_200": _strip_gen_texts(tr_200_m),
            "scorecard": evaluate_v4_scorecard(val_pred, role_swap),
            "role_swap": role_swap, "cavity_sweep": cavity_sweep,
        }
        val_gens_by_arm[arm_name] = val_pred["gen_texts"]
        if args.save_ckpt:
            arm_entry["ckpt_path"] = _save_arm_ckpt(args.out_dir, arm_name, arm_spec, model, len_pred, stats, args)
        report["arms"][arm_name] = arm_entry

        done_tmp = f"{done_path}.tmp"
        with open(done_tmp, "w", encoding="utf-8") as f:
            json.dump({"arm_name": arm_name, "arm_entry": arm_entry, "val_gens": val_pred["gen_texts"]}, f, ensure_ascii=False, indent=2)
        os.replace(done_tmp, done_path)
        if os.path.isfile(resume_path):
            os.remove(resume_path)

    json_path = os.path.join(args.out_dir, "phase4_v43_ab_report.json")
    md_path = os.path.join(args.out_dir, "phase4_v43_ab_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(format_markdown_report_v43(report, val_full, val_gens_by_arm))
    print(f"[Done] Wrote {json_path} and {md_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
