#!/usr/bin/env python3
"""Phase 4 v4.4 Teacher-Forced v6 GTA Shard & PCA Basis Cacher (#117).

Pre-computes offline inputs for Stage A1-Train (`phase4_v44` Coarse-Conditioned Left Brain):
  1. `pca_basis_v44.pt`: Pure linear FP64 CPU SVD `PrincipalSubspaceBasis` on Val-1000-dedup beats.
  2. `gta_shard_XXXX.pt` + `gta_manifest.json`: Resumable atomic FP16 Teacher-Forced `v6_tf_fused`
     GTA pairs (fast GT-macro-only pass `use_pred_macro=False`), filtered by `Cos@128 >= min_cos128`.
  3. `val_gta_eval_pack.pt`: Clean zero-chained Val eval pack (`v6_tf_fused` & `v6_pred_macro_fused`).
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

from experiments.phase5_v6_reasoning.route_a_probe.v6_calibration_helpers import (
    _run_tf_answer_pass, extract_v6_teacher_forced_predictions, load_clean_val_and_train_turns,
)
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
    _encode_raw_z_god, encode_turns_p1, split_sentences_bilingual,
)
from model.phase4_v43_utf8_utils import split_into_micro_chunks_by_tokens
from model.phase5_v5_pure_zgod_right_brain_cuda import FrozenKnowledgePool, PureZGodWhitenerV5
from model.phase5_v6_reasoning_deltanet import (
    Phase5V6ReasoningPlanner, build_clause_intact_knowledge_pool, load_phase5_v6_planner,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    encode_texts_dual_raw, get_amp_context, load_corpus_splits,
    load_frozen_phase1_v3_encoder, resolve_device, set_seed,
)

from training.phase4_v44_coarse_utils import GTAShardWriter, PrincipalSubspaceBasis, _atomic_torch_save

DEFAULT_V6_CKPT = "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/p5_v6_step7000/resume_phase5_v6_reasoning.pt"
DEFAULT_VAL_CORPUS = "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/corpus_planb_50k.jsonl"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v4.4 Teacher-Forced v6 GTA Shard Cacher (#117)")
    for flag, kw in (
        ("--v6_ckpt", dict(type=str, default=DEFAULT_V6_CKPT)),
        ("--p1_ckpt", dict(type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")),
        ("--p4_ckpt", dict(type=str, default="checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors")),
        ("--omni_jsonl_path", dict(type=str, default=None)),
        ("--val_corpus_path", dict(type=str, default=DEFAULT_VAL_CORPUS)),
        ("--out_dir", dict(type=str, default="checkpoints/p4_v44_gta_cache")),
        ("--device", dict(type=str, default="auto")),
        ("--max_turns", dict(type=int, default=65000)),
        ("--pca_samples", dict(type=int, default=32768)),
        ("--min_cos128", dict(type=float, default=0.45)),
        ("--shard_size", dict(type=int, default=25000)),
        ("--batch_size", dict(type=int, default=32)),
        ("--flow_steps", dict(type=int, default=8)),
        ("--num_candidates", dict(type=int, default=4)),
        ("--val_turns_n", dict(type=int, default=240)),
        ("--mix_50k_ratio", dict(type=float, default=0.20)),
        ("--seed", dict(type=int, default=42)),
        ("--smoke", dict(action="store_true")),
    ):
        p.add_argument(flag, **kw)
    return p


def load_p4_whitening_stats(p4_ckpt: str) -> Dict[str, torch.Tensor]:
    """Read `#098` `stats.g_mean` / `stats.g_std` without loading full 290 MB Broca weights."""
    if not p4_ckpt or not os.path.exists(p4_ckpt):
        raise FileNotFoundError(f"Phase 4 checkpoint not found: {p4_ckpt}")
    sf_path = p4_ckpt if p4_ckpt.endswith(".safetensors") else (
        next((os.path.join(p4_ckpt, fn) for fn in sorted(os.listdir(p4_ckpt)) if fn.endswith(".safetensors")), None)
        if os.path.isdir(p4_ckpt) else None
    )
    if sf_path is not None:
        from safetensors import safe_open

        with safe_open(sf_path, framework="pt", device="cpu") as f:
            return {"g_mean": f.get_tensor("stats.g_mean").float().clone(), "g_std": f.get_tensor("stats.g_std").float().clamp(min=1e-5).clone()}
    raw = torch.load(p4_ckpt, map_location="cpu", weights_only=False)
    st = raw.get("stats", raw)
    return {"g_mean": st["g_mean"].detach().cpu().float().clone(), "g_std": st["g_std"].detach().cpu().float().clamp(min=1e-5).clone()}


def _row_to_turn(
    ctx_text: str, target_text: str, domain: str, tokenizer: Any, val_exclude: set[str],
    max_sents: int = 3, max_beats_per_sent: int = 4,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    ctx_s, tgt_s = str(ctx_text or "").strip(), str(target_text or "").strip()
    if not ctx_s or not tgt_s:
        return None, False
    if tgt_s in val_exclude:
        return None, True
    s_txts, s_beats = [], []
    for st in split_sentences_bilingual(tgt_s, max_sents=max_sents):
        if st.strip() in val_exclude:
            return None, True
        bs = split_into_micro_chunks_by_tokens(st, tokenizer, 10, 12)[:max_beats_per_sent]
        if bs:
            s_txts.append(st); s_beats.append(bs)
    if not s_beats:
        return None, False
    p_beats = split_into_micro_chunks_by_tokens(ctx_s, tokenizer, 10, 12)[:8] or [ctx_s[:24]]
    return {
        "ctx_text": str(ctx_text), "target_text": str(target_text), "domain": str(domain or "general"),
        "prompt_beats": p_beats, "sent_texts": s_txts, "sent_beats": s_beats, "is_native_multi_sent": len(s_beats) >= 2,
    }, False


def _sample_omni_raw_pairs(
    omni_jsonl_path: str, val_exclude: set[str], capacity: int, seed: int, smoke: bool = False
) -> Tuple[List[Tuple[str, str, str]], int]:
    """Deterministically reservoir-sample Val-1000-dedup `(ctx, tgt, dom)` from Omni JSONL."""
    rng, reservoir, seen_valid, dedup_removed = random.Random(int(seed) + 17), [], 0, 0
    cap, max_lines = max(1, int(capacity)), (400 if smoke else 0)
    with open(omni_jsonl_path, "r", encoding="utf-8") as jf:
        for line_i, raw_line in enumerate(jf):
            if max_lines > 0 and line_i >= max_lines:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ctx = str(rec.get("prompt", rec.get("ctx_text", rec.get("instruction", ""))) or "")
            tgt = str(rec.get("target", rec.get("target_text", rec.get("output", rec.get("response", "")))) or "")
            if not ctx.strip() or not tgt.strip():
                continue
            if tgt.strip() in val_exclude:
                dedup_removed += 1
                continue
            item = (ctx, tgt, str(rec.get("domain", "omni") or "omni"))
            seen_valid += 1
            if len(reservoir) < cap:
                reservoir.append(item)
            else:
                j = rng.randrange(seen_valid)
                if j < cap:
                    reservoir[j] = item
    return reservoir, dedup_removed


def build_dedup_train_turns_and_pca_beats(
    val_corpus_path: str, omni_jsonl_path: Optional[str], tokenizer: Any,
    max_turns: int, pca_samples: int, mix_50k_ratio: float, seed: int, smoke: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, int]]:
    """Build deterministic Val-1000-deduplicated train turns & PCA beat texts."""
    splits, _ = load_corpus_splits(corpus_path=val_corpus_path, max_train_samples=50000, max_val_samples=1000, seed=42)
    val_exclude: set[str] = {str(r.get("target_text", "")).strip() for r in splits["val"]}
    train_50k_rows = list(splits["train"])
    random.Random(int(seed) + 1).shuffle(train_50k_rows)

    has_omni = bool(omni_jsonl_path and os.path.isfile(omni_jsonl_path))
    n_target = max(1, int(max_turns))
    n_50k_target = int(round(n_target * float(mix_50k_ratio))) if has_omni else n_target
    n_omni_target = (n_target - n_50k_target) if has_omni else 0

    omni_turns: List[Dict[str, Any]] = []
    dedup_omni = 0
    if has_omni and n_omni_target > 0:
        raw_omni, dedup_omni = _sample_omni_raw_pairs(
            str(omni_jsonl_path), val_exclude, n_omni_target + max(256, n_omni_target // 10), seed, smoke=smoke
        )
        for ctx, tgt, dom in raw_omni:
            if len(omni_turns) >= n_omni_target:
                break
            turn, was_dup = _row_to_turn(ctx, tgt, dom, tokenizer, val_exclude)
            dedup_omni += int(was_dup)
            if turn is not None:
                omni_turns.append(turn)

    rem_50k, turns_50k, extra_pca, dedup_50k = max(n_50k_target, n_target - len(omni_turns)), [], [], 0
    pca_cap = max(1, int(pca_samples))
    est_beats = sum(len(bl) for t in omni_turns for bl in t["sent_beats"])
    for r in train_50k_rows:
        need_t, need_p = len(turns_50k) < rem_50k, (est_beats + len(extra_pca)) < pca_cap
        if not need_t and not need_p:
            break
        turn, was_dup = _row_to_turn(str(r.get("ctx_text", "")), str(r.get("target_text", "")), str(r.get("domain", "general")), tokenizer, val_exclude)
        dedup_50k += int(was_dup)
        if turn is None:
            continue
        if need_t:
            turns_50k.append(turn)
            est_beats += sum(len(bl) for bl in turn["sent_beats"])
        elif need_p:
            for bl in turn["sent_beats"]:
                extra_pca.extend(bl)

    train_turns = omni_turns + turns_50k
    random.Random(int(seed) + 2).shuffle(train_turns)
    train_turns = train_turns[:n_target]
    pca_beats = ([b for t in train_turns for bl in t["sent_beats"] for b in bl] + extra_pca)[:pca_cap]
    return train_turns, pca_beats, {
        "val_exclude_size": len(val_exclude), "n_omni_turns": len(omni_turns), "n_50k_turns": len(turns_50k),
        "n_train_turns": len(train_turns), "n_pca_beats": len(pca_beats),
        "dedup_removed_omni": dedup_omni, "dedup_removed_50k": dedup_50k, "dedup_removed_total": dedup_omni + dedup_50k,
    }


@torch.no_grad()
def _encode_turn_gt_grids_with_macro(
    sub_turns: Sequence[Dict[str, Any]], p1_bundle: Dict[str, Any], whitener: PureZGodWhitenerV5, device: torch.device
) -> Dict[str, torch.Tensor]:
    bsz, d_z = len(sub_turns), int(whitener.d_z)
    max_s, max_k = max(len(t["sent_texts"]) for t in sub_turns), max(len(bl) for t in sub_turns for bl in t["sent_beats"])
    uniq = list({txt for t in sub_turns for txt in list(t["sent_texts"]) + [b for bl in t["sent_beats"] for b in bl]})
    loc = {txt: z for txt, z in zip(uniq, _encode_raw_z_god(uniq, p1_bundle["encoder"], p1_bundle["tokenizer"], 64, 128, device).cpu())}
    s_raw, s_val = torch.zeros(bsz, max_s, d_z), torch.zeros(bsz, max_s, dtype=torch.bool)
    b_raw, b_val = torch.zeros(bsz, max_s, max_k, d_z), torch.zeros(bsz, max_s, max_k, dtype=torch.bool)
    for b, t in enumerate(sub_turns):
        for s, st in enumerate(t["sent_texts"]):
            s_raw[b, s], s_val[b, s] = loc[st], True
            for k, bt in enumerate(t["sent_beats"][s]):
                b_raw[b, s, k], b_val[b, s, k] = loc[bt], True
    s_w = whitener.whiten(s_raw.to(device).reshape(-1, d_z)).view(bsz, max_s, d_z)
    b_w = whitener.whiten(b_raw.to(device).reshape(-1, d_z)).view(bsz, max_s, max_k, d_z)
    return {
        "s_wht": s_w, "s_u": F.normalize(s_w, p=2, dim=-1, eps=1e-6), "s_valid": s_val.to(device),
        "b_raw": b_raw.to(device), "b_wht": b_w, "b_u": F.normalize(b_w, p=2, dim=-1, eps=1e-6), "b_valid": b_val.to(device),
    }


@torch.no_grad()
def extract_gt_macro_tf_batch(
    planner: Phase5V6ReasoningPlanner, sub_turns: Sequence[Dict[str, Any]], p1_bundle: Dict[str, Any],
    device: torch.device, flow_steps: int, num_candidates: int, seed: int,
) -> Dict[str, Any]:
    """Run fast GT-macro-only (`use_pred_macro=False`) Teacher-Forced v6 pass for 1 batch."""
    enc, tok = p1_bundle["encoder"], p1_bundle["tokenizer"]
    pad_id, p_txts = int(getattr(tok, "pad_token_id", 256)), [t["ctx_text"] for t in sub_turns]
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        enc_ret = planner._encode_prompt_beats_for_rollout(p_txts, enc, tok, device, max_ctx_len=96, return_micro=planner.uses_latent_pointer)
        p_z_raw, p_role, p_mask, ctx_z_raw = enc_ret[:4]
        pm_r, pm_ro, pm_m = enc_ret[4:7] if planner.uses_latent_pointer else (None, None, None)
        pool_fn = build_clause_intact_knowledge_pool if planner.uses_clause_intact_pool else FrozenKnowledgePool.build_from_turn_inputs
        pool = pool_fn(p_txts, None, enc, tok, planner.whitener, device, max_span_tokens=(28 if planner.uses_clause_intact_pool else 16), pad_token_id=pad_id, source_tag="turn_start_frozen")
        prefill = planner._encode_prompt_and_prefill(p_z_raw, p_role, p_mask, ctx_z_raw=ctx_z_raw, knowledge_pool=pool)
        u_query = planner._compute_prompt_query_anchor(prefill["prompt_u"], prefill["prompt_role"], prefill["prompt_mask"], prefill["u_ctx"])
        q_excl = planner._build_query_exclusion_mask(prefill["prompt_role"], prefill["prompt_mask"])
        p_mic_pool = planner._prepare_prompt_micro_pool(pm_r, pm_ro, pm_m, p_z_raw, prefill["prompt_u"], prefill["prompt_role"], prefill["prompt_mask"])
        mic_excl = planner._build_query_exclusion_mask(p_mic_pool[2], p_mic_pool[3])
        gt = _encode_turn_gt_grids_with_macro(sub_turns, p1_bundle, planner.whitener, device)
        p_gt = _run_tf_answer_pass(planner, prefill, gt, p_z_raw, p_mic_pool, u_query, q_excl, mic_excl, False, flow_steps, num_candidates, seed)

    gt_wc, mac_wc, fu_wc, pi_c = gt["b_wht"].cpu(), gt["s_wht"].cpu(), p_gt["fu_wht"], p_gt["pi"]
    p_list, sp_list, bt_list, gt_r, pr_r, mc_r, bi_r, pi_r = [], [], [], [], [], [], [], []
    for b, t in enumerate(sub_turns):
        spoken = ""
        for s, bl in enumerate(t["sent_beats"]):
            for k, bt in enumerate(bl):
                p_list.append(t["ctx_text"]); sp_list.append(spoken); bt_list.append(bt); spoken += bt
                gt_r.append(gt_wc[b, s, k]); pr_r.append(fu_wc[b, s, k]); mc_r.append(mac_wc[b, s])
                bi_r.append(min(k, 15)); pi_r.append(pi_c[b, s, k])
    d_z = int(planner.d_z)
    return {
        "prompt_texts": p_list, "spoken_prefixes": sp_list, "target_beat_texts": bt_list,
        "gt_z_wht": torch.stack(gt_r, 0) if gt_r else torch.zeros(0, d_z),
        "v6_pred_z_wht": torch.stack(pr_r, 0) if pr_r else torch.zeros(0, d_z),
        "z_macro_wht": torch.stack(mc_r, 0) if mc_r else torch.zeros(0, d_z),
        "beat_idx": torch.tensor(bi_r, dtype=torch.int16),
        "ptr_pi": torch.stack(pi_r, 0) if pi_r else torch.zeros(0),
    }


@torch.no_grad()
def build_val_gta_eval_pack(
    planner: Phase5V6ReasoningPlanner, p1_bundle: Dict[str, Any], basis: PrincipalSubspaceBasis,
    val_corpus_path: str, val_turns_n: int, batch_size: int, flow_steps: int, num_candidates: int,
    device: torch.device, seed: int, out_path: str,
) -> Dict[str, Any]:
    """Build & atomically save `val_gta_eval_pack.pt` on clean zero-chained Val turns."""
    enc, tok = p1_bundle["encoder"], p1_bundle["tokenizer"]
    _, val_turns = load_clean_val_and_train_turns(val_corpus_path, tok, n_train=1, n_val=int(val_turns_n))
    val_z_map = encode_turns_p1(val_turns, enc, tok, device, batch_size=max(64, int(batch_size) * 2))
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        tf = extract_v6_teacher_forced_predictions(
            planner, val_turns, p1_bundle, device, batch_size=int(batch_size),
            flow_steps=int(flow_steps), num_candidates=int(num_candidates), seed=int(seed), z_map=val_z_map,
        )

    macro_raw_rows, prompt_texts_per_beat = [], []
    for t in val_turns:
        for s, bl in enumerate(t["sent_beats"]):
            z_sent = val_z_map[t["sent_texts"][s]]
            for _bt in bl:
                macro_raw_rows.append(z_sent); prompt_texts_per_beat.append(t["ctx_text"])

    d_z = int(planner.d_z)
    z_macro_gt_wht = planner.whitener.whiten((torch.stack(macro_raw_rows, 0) if macro_raw_rows else torch.zeros(0, d_z)).to(device)).cpu().float()
    v6_tf_wht, v6_pm_wht = tf["preds"]["v6_tf_fused"]["z_wht"].cpu().float(), tf["preds"]["v6_pred_macro_fused"]["z_wht"].cpu().float()
    gt_wht, k_f = tf["gt_z_wht"].cpu().float(), min(128, basis.d_z)
    cos128_tf = F.cosine_similarity(basis.project(v6_tf_wht, k_f), basis.project(gt_wht, k_f), dim=-1, eps=1e-6).cpu()

    pack = {
        "gt_z_raw": tf["gt_z_raw"].cpu().float(), "gt_z_wht": gt_wht, "prompt_mean_z_wht": tf["prompt_mean_z_wht"].cpu().float(),
        "v6_tf_fused_z_wht": v6_tf_wht, "v6_pred_macro_fused_z_wht": v6_pm_wht, "z_macro_gt_wht": z_macro_gt_wht,
        "ptr_pi": tf["ptr_pi"].cpu().float(), "beat_texts": tf["beat_texts"], "beat_ctxs": tf["beat_ctxs"],
        "is_native_multi_sent": tf["is_native_multi_sent"].cpu(), "beat_idx": tf["beat_idx"].cpu(),
        "prompt_texts_per_beat": prompt_texts_per_beat, "cos128_tf_fused": cos128_tf,
        "meta": {
            "val_turns_n": len(val_turns), "n_val_native_multi_sent": sum(1 for t in val_turns if t["is_native_multi_sent"]),
            "n_beats": len(tf["beat_texts"]), "mean_cos128_tf_fused": round(float(cos128_tf.mean().item()), 4) if cos128_tf.numel() else 0.0,
            "seed": int(seed),
        },
    }
    _atomic_torch_save(out_path, pack)
    return pack


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.smoke:
        args.max_turns, args.pca_samples, args.shard_size = 8, 64, 16
        args.batch_size, args.flow_steps, args.num_candidates, args.val_turns_n = 4, 2, 2, 8

    t0 = time.time()
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[Setup] device={device} smoke={args.smoke} out_dir={args.out_dir}", flush=True)

    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    p1_bundle["tokenizer"] = CharTokenizer()
    p4_stats = load_p4_whitening_stats(args.p4_ckpt)
    planner = load_phase5_v6_planner(args.v6_ckpt, device=device)["planner"].eval()

    gm_diff = float((planner.whitener.g_mean.cpu() - p4_stats["g_mean"]).abs().max().item())
    gs_diff = float((planner.whitener.g_std.cpu() - p4_stats["g_std"]).abs().max().item())
    assert gm_diff < 1e-5 and gs_diff < 1e-5, f"Whitener mismatch vs #098: g_mean={gm_diff:.2e}, g_std={gs_diff:.2e}"
    print(f"[Setup] v6 ({planner.backbone_mode}, d_model={planner.d_model}) | whitener diff: mean={gm_diff:.2e} std={gs_diff:.2e}", flush=True)

    train_turns, pca_beats, data_stats = build_dedup_train_turns_and_pca_beats(
        args.val_corpus_path, args.omni_jsonl_path, p1_bundle["tokenizer"],
        args.max_turns, args.pca_samples, args.mix_50k_ratio, args.seed, smoke=bool(args.smoke),
    )
    print(f"[Data] turns={data_stats['n_train_turns']} (omni={data_stats['n_omni_turns']}, 50k={data_stats['n_50k_turns']}) | pca={data_stats['n_pca_beats']} | dedup={data_stats['dedup_removed_total']}", flush=True)

    pca_path = os.path.join(args.out_dir, "pca_basis_v44.pt")
    if os.path.isfile(pca_path):
        basis = PrincipalSubspaceBasis.load(pca_path, device=device)
        print(f"[PCA] Loaded existing {pca_path} (evr@128={float(basis.evr_cumsum[min(127, basis.d_z - 1)]):.4f})", flush=True)
    else:
        _, _, _, pca_raw = encode_texts_dual_raw(pca_beats, p1_bundle["encoder"], p1_bundle["tokenizer"], max_len=64, batch_size=max(64, int(args.batch_size) * 2), device=device)
        basis = PrincipalSubspaceBasis(d_z=int(planner.d_z))
        evr = basis.fit(planner.whitener.whiten(pca_raw.to(device)).cpu())
        basis.save(pca_path); basis = basis.to(device)
        print(f"[PCA] Saved {pca_path} | EVR@64={evr.get(64, 0):.4f} @128={evr.get(128, 0):.4f} @256={evr.get(256, 0):.4f}", flush=True)

    writer = GTAShardWriter(
        args.out_dir, shard_size=args.shard_size,
        meta={"v6_ckpt": str(args.v6_ckpt), "min_cos128": float(args.min_cos128), "flow_steps": int(args.flow_steps),
              "num_candidates": int(args.num_candidates), "seed": int(args.seed), "data_stats": data_stats},
    )
    n_turns = len(train_turns)
    if writer.completed and writer.next_turn_idx >= n_turns:
        print(f"[GTA] Already completed ({writer.total_beats_kept} beats, {len(writer.shards)} shards) — skipping.", flush=True)
    else:
        start_idx, k_filter, t_gta, b_num = min(writer.next_turn_idx, n_turns), min(128, basis.d_z), time.time(), 0
        print(f"[GTA] Extracting TF v6_tf_fused turns [{start_idx}..{n_turns}) min_cos128={args.min_cos128:.2f}...", flush=True)
        for s0 in range(start_idx, n_turns, int(args.batch_size)):
            s1, b_num = min(n_turns, s0 + int(args.batch_size)), b_num + 1
            ext = extract_gt_macro_tf_batch(planner, train_turns[s0:s1], p1_bundle, device, args.flow_steps, args.num_candidates, int(args.seed) + s0)
            gt_w, pr_w = ext["gt_z_wht"], ext["v6_pred_z_wht"]
            n_seen = int(gt_w.shape[0])
            if n_seen > 0:
                cos128 = F.cosine_similarity(basis.project(pr_w.to(device), k_filter), basis.project(gt_w.to(device), k_filter), dim=-1, eps=1e-6).cpu()
                keep_idx = torch.nonzero(cos128 >= float(args.min_cos128), as_tuple=False).squeeze(-1).tolist()
            else:
                cos128, keep_idx = torch.zeros(0), []
            n_kept = len(keep_idx)
            flushed = writer.add_batch(
                [ext["prompt_texts"][i] for i in keep_idx], [ext["spoken_prefixes"][i] for i in keep_idx], [ext["target_beat_texts"][i] for i in keep_idx],
                gt_w[keep_idx] if n_kept else torch.zeros(0, basis.d_z), pr_w[keep_idx] if n_kept else torch.zeros(0, basis.d_z),
                ext["z_macro_wht"][keep_idx] if n_kept else torch.zeros(0, basis.d_z),
                ext["beat_idx"][keep_idx] if n_kept else torch.zeros(0, dtype=torch.int16),
                ext["ptr_pi"][keep_idx] if n_kept else torch.zeros(0), cos128[keep_idx] if n_kept else torch.zeros(0),
                end_turn_idx=s1, n_seen=n_seen, n_filtered=n_seen - n_kept,
            )
            if flushed or (b_num % 20 == 0) or (s1 == n_turns):
                tot_s, tot_k, el = writer.total_beats_seen + writer._pending_seen, writer.total_beats_kept + writer._buf_count, time.time() - t_gta
                eta = (n_turns - s1) / max(1e-6, (s1 - start_idx) / max(el, 1e-6))
                print(f"  [GTA] turns {s1}/{n_turns} | kept={tot_k}/{tot_s} ({100.0 * tot_k / max(1, tot_s):.1f}%) | shards={len(writer.shards)} | {el:.1f}s (ETA {eta:.1f}s)" + (f" | flushed {flushed}" if flushed else ""), flush=True)
        writer.finalize(end_turn_idx=n_turns)
        print(f"[GTA] Finalized: {writer.total_beats_kept}/{writer.total_beats_seen} beats in {len(writer.shards)} shards.", flush=True)

    val_pack_path = os.path.join(args.out_dir, "val_gta_eval_pack.pt")
    if os.path.isfile(val_pack_path):
        val_meta = torch.load(val_pack_path, map_location="cpu", weights_only=False).get("meta", {})
        print(f"[ValPack] Existing {val_pack_path} ({val_meta}) — skipping.", flush=True)
    else:
        val_meta = build_val_gta_eval_pack(planner, p1_bundle, basis, args.val_corpus_path, args.val_turns_n, args.batch_size, args.flow_steps, args.num_candidates, device, args.seed, val_pack_path)["meta"]
        print(f"[ValPack] Saved {val_pack_path} ({val_meta})", flush=True)

    summary = {
        "out_dir": str(args.out_dir), "device": str(device), "pca_path": pca_path,
        "manifest_path": writer.manifest_path, "val_pack_path": val_pack_path,
        "num_shards": len(writer.shards), "total_beats_kept": int(writer.total_beats_kept),
        "total_beats_seen": int(writer.total_beats_seen), "val_meta": val_meta, "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[Done] GTA cache ready in {summary['elapsed_s']}s", flush=True)
    return summary


if __name__ == "__main__":
    main()
