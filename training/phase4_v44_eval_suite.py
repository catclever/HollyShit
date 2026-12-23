"""Phase 4 v4.4 Coarse-Conditioned Left-Brain 4-Gate Evaluation Suite (#118).

Evaluates Stage A1 (`SimplexFlowBrocaV43` + `AnchorV4ChunkLengthPredictor`) on:
  - Gate 1: Full `k=1024` Val retention (`evaluate_simplex_1p6m_multibeat`) + clean `k=128`/`k=64`.
  - Gate 2: Real v6 GTA beats (`v6_tf_fused_k128`, `v6_tf_fused_k64`, `v6_pred_macro_fused_k128`),
            10 side-by-side Chinese beats, and optional Hybrid Showcase (`pi>=0.5->1024, pi<0.5->128`).
  - Gate 3: Anti-collapse guard (Degraded Condition-Swap on `v6_tf_fused_k128` + `zero_mean_baseline`).
  - Gate 4: Explicit boolean verdict gates + scannable Markdown report with Step-0 deltas.
"""

from __future__ import annotations

import contextlib, time, types
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe.probe_runner import _select_sample_indices, build_swap_indices, compute_condition_swap_metrics
from experiments.phase5_v6_reasoning.route_a_probe.v6_calibration_helpers import build_zero_mean_baseline
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import SHOWCASE_PROMPTS, _decode_beats_left_brain, _encode_raw_z_god, _is_clean_utf8
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.infra.bicameral_runtime_utils import aligned_content_acc, char_bigram_f1, get_amp_context, non_stutter_rate, set_seed, slice_cache
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
from training.train_phase4_v43_simplex_1p6m_cuda import evaluate_simplex_1p6m_multibeat

__all__ = ["hybrid_projected_micro_beat_context", "build_live_left_bundle", "evaluate_v44_four_gates", "format_v44_markdown_report"]


def _restore_attr(obj: Any, name: str, had_attr: bool, orig_attr: Any) -> None:
    if had_attr:
        obj.__dict__[name] = orig_attr
    else:
        obj.__dict__.pop(name, None)


@contextlib.contextmanager
def hybrid_projected_micro_beat_context(
    planner: Any, basis: PrincipalSubspaceBasis, proj_k: Optional[int] = 128, pi_threshold: float = 0.5
) -> Iterator[Dict[str, int]]:
    """Hybrid closed-loop routing hook (`pi >= thr -> k=1024`, `pi < thr -> k=proj_k`).

    Wraps v6 `_apply_pointer_fusion_inference` for answer micro beats (`level_id == 1`), projecting
    ONLY rows where `ptr_out["pi"] < pi_threshold` to `proj_k` via `basis.truncate_and_lift` while
    keeping `pi >= pi_threshold` rows intact at full `k=1024`. Always restores in `finally`.
    """
    stats: Dict[str, int] = {"n_projected": 0, "n_full1024_copied": 0}
    if proj_k is None:
        yield stats
        return
    ki, thr = min(int(proj_k), int(basis.d_z)), float(pi_threshold)

    if getattr(planner, "uses_latent_pointer", False) and getattr(planner, "prompt_pointer_head", None) is not None:
        last_lvl = {"id": -1}
        handle = planner.prompt_pointer_head.register_forward_pre_hook(
            lambda _m, a, kw: last_lvl.__setitem__("id", int(kw.get("level_id", a[7] if len(a) > 7 else -1))),
            with_kwargs=True,
        )
        had = "_apply_pointer_fusion_inference" in planner.__dict__
        orig, orig_b = planner.__dict__.get("_apply_pointer_fusion_inference"), planner._apply_pointer_fusion_inference

        def _wrapped_fuse(
            self_p: Any, ptr_out: Dict[str, torch.Tensor], u_gen: torch.Tensor,
            prompt_beat_z_raw: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            u_o, z_r, z_w, snap = orig_b(ptr_out, u_gen, prompt_beat_z_raw=prompt_beat_z_raw)
            if last_lvl["id"] != 1:
                return u_o, z_r, z_w, snap
            last_lvl["id"] = -1
            pi = ptr_out["pi"].to(device=z_w.device, dtype=torch.float32).reshape(-1)
            proj_mask = pi < thr
            n_proj, n_copy = int(proj_mask.sum().item()), int((~proj_mask).sum().item())
            stats["n_projected"] += n_proj
            stats["n_full1024_copied"] += n_copy
            if n_proj == 0 or ki >= int(basis.d_z):
                return u_o, z_r, z_w, snap
            z_rp, z_wp, u_p = basis.truncate_and_lift(z_w[proj_mask], ki, self_p.whitener)
            u_out, z_raw_out, z_wht_out = u_o.clone(), z_r.clone(), z_w.clone()
            u_out[proj_mask] = u_p.to(device=u_o.device, dtype=u_o.dtype)
            z_raw_out[proj_mask] = z_rp.to(device=z_r.device, dtype=z_r.dtype)
            z_wht_out[proj_mask] = z_wp.to(device=z_w.device, dtype=z_w.dtype)
            return u_out, z_raw_out, z_wht_out, snap

        planner._apply_pointer_fusion_inference = types.MethodType(_wrapped_fuse, planner)
        try:
            yield stats
        finally:
            handle.remove()
            _restore_attr(planner, "_apply_pointer_fusion_inference", had, orig)
    else:
        head = planner.micro_flow_head
        had, orig, orig_s = "sample" in head.__dict__, head.__dict__.get("sample"), head.sample

        def _wrapped_sample(self_h: Any, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
            o = dict(orig_s(*args, **kwargs))
            z_w = o["z_wht_exact"]
            stats["n_projected"] += int(z_w.shape[0])
            if ki < int(basis.d_z):
                z_rp, z_wp, u_p = basis.truncate_and_lift(z_w, ki, planner.whitener)
                d = o["u_pred"].device
                o["z_raw_sphere"], o["z_wht_exact"], o["u_pred"] = (
                    z_rp.to(d, dtype=o["z_raw_sphere"].dtype),
                    z_wp.to(d, dtype=z_w.dtype),
                    u_p.to(d, dtype=o["u_pred"].dtype),
                )
            return o

        head.sample = types.MethodType(_wrapped_sample, head)
        try:
            yield stats
        finally:
            _restore_attr(head, "sample", had, orig)


def build_live_left_bundle(
    model: Any, length_predictor: Any, stats: Dict[str, torch.Tensor], args: Any
) -> Dict[str, Any]:
    """Wrap live trainable v4.4 `model` & `length_predictor` in canonical `left_bundle` format."""
    return {
        "broca": model, "length_predictor": length_predictor, "stats": stats,
        "config": {
            "num_rounds": int(getattr(args, "num_rounds", 4)),
            "ode_steps_per_round": int(getattr(args, "ode_steps_per_round", 6)),
            "warm_start_t": float(getattr(args, "warm_start_t", 0.35)),
            "max_canvas_len": int(getattr(args, "max_canvas_len", 16)),
            "canvas_margin": int(getattr(args, "canvas_margin", 4)),
            "max_ctx_len": int(getattr(args, "max_ctx_len", 96)),
            "max_active_len": int(getattr(args, "max_active_len", 192)),
        },
    }


@torch.no_grad()
def _eval_beat_condition(
    c_raw: torch.Tensor, c_wht: torch.Tensor, gt_raw: torch.Tensor, gt_wht: torch.Tensor,
    gt_texts: Sequence[str], ctx_texts: Sequence[str], left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any], device: torch.device, k_candidates: int, seed: int,
) -> Tuple[Dict[str, Any], List[str]]:
    """Decode one beat-level condition and score RT_cos, Val_Sem_R1, BigramF1, CharAcc, NonStut, UTF8."""
    enc, tok, dec_n = p1_bundle["encoder"], p1_bundle["tokenizer"], len(gt_texts)
    c_raw_d, c_wht_d = c_raw.to(device, torch.float32), c_wht.to(device, torch.float32)
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        gen_texts = _decode_beats_left_brain(
            c_raw_d, c_wht_d, left_bundle, p1_bundle, ctx_texts=ctx_texts, k_candidates=k_candidates, seed=seed
        )
    reenc = _encode_raw_z_god(gen_texts, enc, tok, max_len=64, batch_size=32, device=device)
    raw_cos = float(F.cosine_similarity(c_raw_d, gt_raw, dim=-1, eps=1e-6).mean().item())
    wht_cos = float(F.cosine_similarity(c_wht_d, gt_wht, dim=-1, eps=1e-6).mean().item())
    rt_cos = float(F.cosine_similarity(reenc, gt_raw, dim=-1, eps=1e-6).mean().item())
    cond_rt = float(F.cosine_similarity(reenc, c_raw_d, dim=-1, eps=1e-6).mean().item())
    sim = F.normalize(reenc, p=2, dim=-1) @ F.normalize(gt_raw, p=2, dim=-1).t()
    sem_r1 = float((sim.argmax(dim=-1) == torch.arange(dec_n, device=device)).float().mean().item())
    bf1 = sum(char_bigram_f1(g, gt) for g, gt in zip(gen_texts, gt_texts)) / max(1, dec_n)
    cacc = sum(
        aligned_content_acc(tok.encode(g, add_special_tokens=False), tok.encode(gt, add_special_tokens=False), tok)
        for g, gt in zip(gen_texts, gt_texts)
    ) / max(1, dec_n)
    nst = sum(non_stutter_rate(g) for g in gen_texts) / max(1, dec_n)
    utf8_pct = 100.0 * sum(_is_clean_utf8(g) for g in gen_texts) / max(1, dec_n)
    return {
        "raw_cos_vs_gt": round(raw_cos, 4), "wht_cos_vs_gt": round(wht_cos, 4),
        "RT_cos": round(rt_cos, 4), "Cond_RT_cos": round(cond_rt, 4), "Val_Sem_R1": round(sem_r1, 4),
        "BigramF1": round(bf1, 4), "CharAcc": round(cacc, 4), "NonStut": round(nst, 4), "UTF8_pct": round(utf8_pct, 2),
    }, gen_texts


@torch.no_grad()
def _run_hybrid_showcase(
    v6_planner: Any, basis: PrincipalSubspaceBasis, left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any], args: Any, device: torch.device, k_candidates: int,
) -> Dict[str, Any]:
    """Run closed-loop v6 showcase with hybrid (`pi>=0.5 -> k=1024`, `pi<0.5 -> k=128`) routing."""
    is_smoke, seed = bool(getattr(args, "smoke", False)), int(getattr(args, "seed", 42))
    prompts_spec = SHOWCASE_PROMPTS[:2] if is_smoke else SHOWCASE_PROMPTS
    set_seed(seed)
    v6_planner.eval()
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx, hybrid_projected_micro_beat_context(v6_planner, basis, proj_k=128, pi_threshold=0.5) as hst:
        roll = v6_planner.rollout_reasoning_closed_loop(
            prompt_texts=[sp["prompt"] for sp in prompts_spec], left_brain_bundle=left_bundle,
            encoder=p1_bundle["encoder"], tokenizer=p1_bundle["tokenizer"],
            force_zero_think=True, max_ans_sentences=3, max_ans_beats_per_sent=4, max_ans_total_beats=8,
            beat_stop_threshold=0.50, turn_stop_threshold=0.50, feedback_mode="p1_reencode",
            k_simplex_candidates=k_candidates, num_rounds=int(getattr(args, "num_rounds", 4)),
            ode_steps_per_round=int(getattr(args, "ode_steps_per_round", 6)), flow_steps=(2 if is_smoke else 8),
            max_ctx_len=int(getattr(args, "max_ctx_len", 96)), max_active_len=int(getattr(args, "max_active_len", 192)),
            deterministic_right_brain=False, seed=seed,
        )
    items: List[Dict[str, Any]] = []
    for i, sp in enumerate(prompts_spec):
        nat_txt, nat_beats = roll["natural_texts"][i], roll["spoken_natural_beats"][i]
        rt_v = [float(tr["rt_cos"][i].item()) for tr in roll["beat_traces"] if bool(tr["active_mask"][i].item())]
        pi_v = [float(tr["ptr_pi"][i].item()) for tr in roll["beat_traces"] if bool(tr["active_mask"][i].item())]
        items.append({
            "tag": sp["tag"], "prompt": sp["prompt"], "beats_used": len(nat_beats),
            "decoded_beats": nat_beats, "decoded_text": nat_txt,
            "NonStut": round(float(non_stutter_rate(nat_txt)), 4),
            "UTF8_pct": 100.0 if _is_clean_utf8(nat_txt) else 0.0,
            "mean_rt_cos": round(sum(rt_v) / max(1, len(rt_v)), 4),
            "mean_ptr_pi": round(sum(pi_v) / max(1, len(pi_v)), 4),
        })
    n_it = max(1, len(items))
    return {
        "n_projected": int(hst["n_projected"]), "n_full1024_copied": int(hst["n_full1024_copied"]),
        "mean_NonStut": round(sum(x["NonStut"] for x in items) / n_it, 4),
        "UTF8_pct": round(sum(x["UTF8_pct"] for x in items) / n_it, 2),
        "mean_rt_cos": round(sum(x["mean_rt_cos"] for x in items) / n_it, 4),
        "mean_ptr_pi": round(sum(x["mean_ptr_pi"] for x in items) / n_it, 4),
        "mean_beats_used": round(sum(x["beats_used"] for x in items) / n_it, 2),
        "items": items,
    }


def _compute_verdict_gates(
    gate1: Dict[str, Any], gate2: Dict[str, Any], gate3: Dict[str, Any], step0_ref: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Compute explicit boolean pass/fail gates for the 4-Gate Scorecard."""
    k1024, c128, c64 = gate1["k1024_retention"], gate1["clean_k128"], gate1["clean_k64"]
    g1_1024 = bool(k1024["RT_cos"] >= 0.96 and k1024["SemR@1"] >= 0.96 and k1024["EntityRecall"] >= 0.70 and k1024["NonStut"] >= 0.99)
    g1_128 = bool(c128["RT_cos"] >= 0.88 and c128["Val_Sem_R1"] >= 0.94)
    g1_64 = bool(c64["RT_cos"] >= 0.80 and c64["Val_Sem_R1"] >= 0.88)

    cur_gta = gate2["val_gta_real"]["v6_tf_fused_k128"]
    has_ref = step0_ref is not None and "gate2" in step0_ref
    if has_ref:
        ref_gta = step0_ref["gate2"]["val_gta_real"]["v6_tf_fused_k128"]
        d_r1 = round(float(cur_gta["Val_Sem_R1"]) - float(ref_gta["Val_Sem_R1"]), 4)
        d_rt = round(float(cur_gta["RT_cos"]) - float(ref_gta["RT_cos"]), 4)
        g2_lift = bool(d_r1 > 0.0 and d_rt > 0.0)
    else:
        d_r1, d_rt, g2_lift = 0.0, 0.0, False

    sw, zm = gate3["degraded_swap_k128"], gate3["zero_mean_baseline"]
    g3_anti = bool(sw["Swap_WinRate_pct"] >= 85.0 and sw["CondSwapWin_pct"] >= 95.0 and zm["Val_Sem_R1"] <= 0.10)

    vgr = gate2["val_gta_real"]
    fluency = [
        (k1024["NonStut"], k1024["UTF8_pct"]), (c128["NonStut"], c128["UTF8_pct"]), (c64["NonStut"], c64["UTF8_pct"]),
        (vgr["v6_tf_fused_k128"]["NonStut"], vgr["v6_tf_fused_k128"]["UTF8_pct"]),
        (vgr["v6_tf_fused_k64"]["NonStut"], vgr["v6_tf_fused_k64"]["UTF8_pct"]),
        (vgr["v6_pred_macro_fused_k128"]["NonStut"], vgr["v6_pred_macro_fused_k128"]["UTF8_pct"]),
    ]
    if gate2.get("hybrid_showcase") is not None:
        fluency.append((gate2["hybrid_showcase"]["mean_NonStut"], gate2["hybrid_showcase"]["UTF8_pct"]))
    min_nst, min_utf8 = round(min(x[0] for x in fluency), 4), round(min(x[1] for x in fluency), 2)
    g4_flu = bool(min_nst >= 0.99 and min_utf8 >= 100.0 - 1e-6)
    return {
        "gate1_k1024_retain": g1_1024, "gate1_clean_k128": g1_128, "gate1_clean_k64": g1_64,
        "gate2_gta_lift": g2_lift, "gate3_anti_collapse": g3_anti, "gate4_fluency_guard": g4_flu,
        "all_gates_passed": bool(g1_1024 and g1_128 and g1_64 and g2_lift and g3_anti and g4_flu),
        "has_step0_ref": bool(has_ref), "delta_gta128_sem_r1": d_r1, "delta_gta128_rt_cos": d_rt,
        "min_non_stut": min_nst, "min_utf8_pct": min_utf8,
    }


@torch.no_grad()
def evaluate_v44_four_gates(
    model: Any, length_predictor: Any, encoder: Any, tokenizer: Any, basis: PrincipalSubspaceBasis,
    whitener: PureZGodWhitenerV5, stats: Dict[str, torch.Tensor], val_cache: Dict[str, Any],
    val_gta_pack: Dict[str, Any], args: Any, device: torch.device, v6_planner: Optional[Any] = None,
    step: int = 0, step0_ref: Optional[Dict[str, Any]] = None, val_n: Optional[int] = None,
) -> Dict[str, Any]:
    """Run complete 4-Gate Scorecard evaluation on live Phase 4 v4.4 coarse Left Brain."""
    t0 = time.perf_counter()
    model.eval()
    length_predictor.eval()
    eff_val_n = int(getattr(args, "eval_val_n", 200)) if val_n is None else int(val_n)
    k_rerank, seed = max(1, int(getattr(args, "k_rerank", 4))), int(getattr(args, "seed", 42))
    k_beat = min(2, k_rerank)
    p1_bundle, left_bundle = {"encoder": encoder, "tokenizer": tokenizer}, build_live_left_bundle(model, length_predictor, stats, args)

    sub_cache = slice_cache(val_cache, eff_val_n)
    k1024_raw = evaluate_simplex_1p6m_multibeat(
        model=model, length_predictor=length_predictor, encoder=encoder, tokenizer=tokenizer, cache=sub_cache, stats=stats,
        target_chunk_tokens=int(getattr(args, "target_chunk_tokens", 10)), max_chunk_tokens=int(getattr(args, "max_chunk_tokens", 12)),
        max_canvas_len=int(getattr(args, "max_canvas_len", 16)), canvas_margin=int(getattr(args, "canvas_margin", 4)),
        max_target_len=int(getattr(args, "max_target_len", 88)), max_ctx_len=int(getattr(args, "max_ctx_len", 96)),
        max_active_len=int(getattr(args, "max_active_len", 192)), batch_size=max(1, int(getattr(args, "batch_size", 64))),
        num_rounds=int(getattr(args, "num_rounds", 4)), ode_steps_per_round=int(getattr(args, "ode_steps_per_round", 6)),
        warm_start_t=float(getattr(args, "warm_start_t", 0.35)), device=device, k_candidates=k_rerank,
        use_utf8_viterbi=True, revision_enabled=True, use_macro=True, use_true_len=False, seed=seed,
    )
    k1024_gens = k1024_raw["gen_texts"]
    k1024_retention = {
        "n_items": len(k1024_gens), "k_candidates": int(k1024_raw["k_candidates"]),
        "RT_cos": round(float(k1024_raw["rt_zgod_cos_raw"]), 4), "RT_cos_wht": round(float(k1024_raw["rt_zgod_cos_wht"]), 4),
        "SemR@1": round(float(k1024_raw["sem_r1"]), 4), "EntityRecall": round(float(k1024_raw["entity_recall"]), 4),
        "NonStut": round(float(k1024_raw["non_stutter"]), 4), "BigramF1": round(float(k1024_raw["bigram_f1"]), 4),
        "CharAcc": round(float(k1024_raw["char_acc"]), 4),
        "UTF8_pct": round(100.0 * sum(_is_clean_utf8(g) for g in k1024_gens) / max(1, len(k1024_gens)), 2),
        "LenMAE": round(float(k1024_raw["len_mae"]), 3), "mean_p_copy": round(float(k1024_raw["mean_p_copy"]), 4),
        "n_utf8_repairs": int(k1024_raw["n_utf8_repairs"]),
    }

    dec_n = min(int(getattr(args, "eval_gta_n", 128)), len(val_gta_pack["beat_texts"]))
    sw_n, k128, k64 = min(int(getattr(args, "swap_n", 64)), dec_n), min(128, int(basis.d_z)), min(64, int(basis.d_z))
    gt_raw = val_gta_pack["gt_z_raw"][:dec_n].to(device, torch.float32)
    gt_wht = val_gta_pack["gt_z_wht"][:dec_n].to(device, torch.float32)
    v6_tf_wht = val_gta_pack["v6_tf_fused_z_wht"][:dec_n].to(device, torch.float32)
    v6_pm_wht = val_gta_pack["v6_pred_macro_fused_z_wht"][:dec_n].to(device, torch.float32)
    gt_texts, ctx_texts = list(val_gta_pack["beat_texts"][:dec_n]), list(val_gta_pack["beat_ctxs"][:dec_n])

    ev_c = lambda cr, cw: _eval_beat_condition(cr, cw, gt_raw, gt_wht, gt_texts, ctx_texts, left_bundle, p1_bundle, device, k_beat, seed)
    clean_k128, gen_gt_k128 = ev_c(*basis.truncate_and_lift(gt_wht, k128, whitener)[:2])
    clean_k64, _ = ev_c(*basis.truncate_and_lift(gt_wht, k64, whitener)[:2])
    gate1 = {"k1024_retention": k1024_retention, "clean_k128": clean_k128, "clean_k64": clean_k64}

    tf128_r, tf128_w, _ = basis.truncate_and_lift(v6_tf_wht, k128, whitener)
    m_tf128, gen_tf128 = ev_c(tf128_r, tf128_w)
    m_tf64, gen_tf64 = ev_c(*basis.truncate_and_lift(v6_tf_wht, k64, whitener)[:2])
    m_pm128, _ = ev_c(*basis.truncate_and_lift(v6_pm_wht, k128, whitener)[:2])

    swap_idx = build_swap_indices(sw_n).to(device)
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        swap_gen = _decode_beats_left_brain(tf128_r[:sw_n][swap_idx], tf128_w[:sw_n][swap_idx], left_bundle, p1_bundle, ctx_texts=ctx_texts[:sw_n], k_candidates=k_beat, seed=seed + 1000)
    swap_reenc = _encode_raw_z_god(swap_gen, encoder, tokenizer, max_len=64, batch_size=32, device=device)
    swap_gt_m = compute_condition_swap_metrics(swap_reenc, gt_raw[:sw_n], gt_raw[:sw_n][swap_idx])
    swap_cond_m = compute_condition_swap_metrics(swap_reenc, tf128_r[:sw_n], tf128_r[:sw_n][swap_idx])
    degraded_swap_k128 = {**swap_gt_m, "CondSwap_Delta": swap_cond_m["Swap_Delta"], "CondSwapWin_pct": swap_cond_m["Swap_WinRate_pct"]}

    zm_r, zm_w = build_zero_mean_baseline(basis, whitener, dec_n)
    m_zm, gen_zm = ev_c(zm_r, zm_w)
    with amp_ctx:
        zm_sw_gen = _decode_beats_left_brain(zm_r[:sw_n][swap_idx], zm_w[:sw_n][swap_idx], left_bundle, p1_bundle, ctx_texts=ctx_texts[:sw_n], k_candidates=k_beat, seed=seed + 1000)
    zm_sw_reenc = _encode_raw_z_god(zm_sw_gen, encoder, tokenizer, max_len=64, batch_size=32, device=device)
    zero_mean_baseline = {**m_zm, "Swap_WinRate_pct": compute_condition_swap_metrics(zm_sw_reenc, gt_raw[:sw_n], gt_raw[:sw_n][swap_idx])["Swap_WinRate_pct"]}
    gate3 = {"degraded_swap_k128": degraded_swap_k128, "zero_mean_baseline": zero_mean_baseline}

    samples = [
        {"idx": i, "GT": gt_texts[i], "gt_k128": gen_gt_k128[i], "v6_tf_fused_k128": gen_tf128[i], "v6_tf_fused_k64": gen_tf64[i], "zero_mean_baseline": gen_zm[i]}
        for i in _select_sample_indices(gt_texts, 10)
    ]
    hybrid_showcase = _run_hybrid_showcase(v6_planner, basis, left_bundle, p1_bundle, args, device, k_beat) if v6_planner is not None else None
    gate2 = {
        "val_gta_real": {"v6_tf_fused_k128": m_tf128, "v6_tf_fused_k64": m_tf64, "v6_pred_macro_fused_k128": m_pm128},
        "samples": samples, "hybrid_showcase": hybrid_showcase,
    }
    return {
        "step": int(step), "elapsed_eval_s": round(float(time.perf_counter() - t0), 2),
        "eval_val_n": int(len(k1024_gens)), "eval_gta_n": int(dec_n), "swap_n": int(sw_n),
        "k_rerank": int(k_rerank), "k_beat": int(k_beat),
        "gate1": gate1, "gate2": gate2, "gate3": gate3,
        "verdict_gates": _compute_verdict_gates(gate1, gate2, gate3, step0_ref),
    }


def _fmt_d(cur: float, ref: Optional[float], digits: int = 4) -> str:
    return "-" if ref is None else f"{cur - ref:+.{digits}f}"


def _esc(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def format_v44_markdown_report(payload: Dict[str, Any], step0_ref: Optional[Dict[str, Any]] = None) -> str:
    """Format 4-Gate Scorecard payload into concise Markdown with Step-0 deltas & samples."""
    step = int(payload["step"])
    g1, g2, g3, vg = payload["gate1"], payload["gate2"], payload["gate3"], payload["verdict_gates"]
    has_ref = step0_ref is not None and "gate1" in step0_ref
    verdict = "ALL GATES PASS" if vg["all_gates_passed"] else ("STEP-0 BASELINE" if step == 0 else "IN PROGRESS")

    lines = [
        f"# Phase 4 v4.4 Coarse-Conditioned Left Brain 4-Gate Report (Step {step})", "",
        f"- **Status**: `{verdict}` | **Eval Elapsed**: `{payload['elapsed_eval_s']}s` | "
        f"**Val-N**: `{payload['eval_val_n']}` (`K={payload['k_rerank']}`) | "
        f"**GTA-N**: `{payload['eval_gta_n']}` (`K={payload['k_beat']}`) | **Swap-N**: `{payload['swap_n']}`",
        "", "## Gate 4: Verdict Checklist", "",
        f"- [{'x' if vg['gate1_k1024_retain'] else ' '}] `gate1_k1024_retain`: RT>=0.96, SemR@1>=0.96, EntRec>=0.70, NonStut>=0.99",
        f"- [{'x' if vg['gate1_clean_k128'] else ' '}] `gate1_clean_k128`: RT>=0.88, Val_Sem_R1>=0.94",
        f"- [{'x' if vg['gate1_clean_k64'] else ' '}] `gate1_clean_k64`: RT>=0.80, Val_Sem_R1>=0.88",
        f"- [{'x' if vg['gate2_gta_lift'] else ' '}] `gate2_gta_lift`: v6_tf_fused_k128 ΔSemR@1={vg['delta_gta128_sem_r1']:+.4f}, ΔRT={vg['delta_gta128_rt_cos']:+.4f}",
        f"- [{'x' if vg['gate3_anti_collapse'] else ' '}] `gate3_anti_collapse`: SwapWin>=85%, CondSwapWin>=95%, zero_mean SemR@1<=0.10",
        f"- [{'x' if vg['gate4_fluency_guard'] else ' '}] `gate4_fluency_guard`: min NonStut={vg['min_non_stut']:.4f} (>=0.99), min UTF8={vg['min_utf8_pct']:.1f}% (==100%)",
        "", "## Gate 1: Full k=1024 Retention & Clean Coarse Subspace (`k=128 / k=64`)", "",
        "| Split | RT_cos | ΔRT vs S0 | SemR@1 | ΔR@1 vs S0 | EntRec | BigramF1 | CharAcc | NonStut | UTF8% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    k1024 = g1["k1024_retention"]
    r10 = step0_ref["gate1"]["k1024_retention"] if has_ref else None
    lines.append(
        f"| k1024_retention | {k1024['RT_cos']:.4f} | {_fmt_d(k1024['RT_cos'], r10['RT_cos'] if r10 else None)} | "
        f"{k1024['SemR@1']:.4f} | {_fmt_d(k1024['SemR@1'], r10['SemR@1'] if r10 else None)} | "
        f"{k1024['EntityRecall']:.4f} | {k1024['BigramF1']:.4f} | {k1024['CharAcc']:.4f} | {k1024['NonStut']:.4f} | {k1024['UTF8_pct']:.1f} |"
    )
    for cname in ("clean_k128", "clean_k64"):
        c, rc = g1[cname], (step0_ref["gate1"][cname] if has_ref else None)
        lines.append(
            f"| {cname} | {c['RT_cos']:.4f} | {_fmt_d(c['RT_cos'], rc['RT_cos'] if rc else None)} | "
            f"{c['Val_Sem_R1']:.4f} | {_fmt_d(c['Val_Sem_R1'], rc['Val_Sem_R1'] if rc else None)} | "
            f"- | {c['BigramF1']:.4f} | {c['CharAcc']:.4f} | {c['NonStut']:.4f} | {c['UTF8_pct']:.1f} |"
        )
    lines += [
        "", "## Gate 2: Real v6 GTA Beats (`val_gta_real`)", "",
        "| Condition | WhtGT | RT_cos | ΔRT vs S0 | Val_Sem_R1 | ΔR@1 vs S0 | BigramF1 | CharAcc | NonStut | UTF8% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in ("v6_tf_fused_k128", "v6_tf_fused_k64", "v6_pred_macro_fused_k128"):
        c, rc = g2["val_gta_real"][cname], (step0_ref["gate2"]["val_gta_real"][cname] if has_ref else None)
        lines.append(
            f"| {cname} | {c['wht_cos_vs_gt']:.4f} | {c['RT_cos']:.4f} | {_fmt_d(c['RT_cos'], rc['RT_cos'] if rc else None)} | "
            f"{c['Val_Sem_R1']:.4f} | {_fmt_d(c['Val_Sem_R1'], rc['Val_Sem_R1'] if rc else None)} | "
            f"{c['BigramF1']:.4f} | {c['CharAcc']:.4f} | {c['NonStut']:.4f} | {c['UTF8_pct']:.1f} |"
        )
    sw, zm = g3["degraded_swap_k128"], g3["zero_mean_baseline"]
    r_sw = step0_ref["gate3"]["degraded_swap_k128"] if has_ref else None
    r_zm = step0_ref["gate3"]["zero_mean_baseline"] if has_ref else None
    lines += [
        "", "## Gate 3: Anti-Collapse Guard (Degraded Swap + Zero-Mean Ablation)", "",
        "| Probe | SwapTgt | SwapOrig | SwapDelta | SwapWin% | ΔSwapWin | CondSwapWin% | RT_cos | Val_Sem_R1 | BigramF1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| v6_tf_fused_k128_swap | {sw['Swap_Target_RT_cos']:.4f} | {sw['Swap_Orig_RT_cos']:.4f} | {sw['Swap_Delta']:+.4f} | "
        f"{sw['Swap_WinRate_pct']:.1f} | {_fmt_d(sw['Swap_WinRate_pct'], r_sw['Swap_WinRate_pct'] if r_sw else None, 1)} | "
        f"{sw['CondSwapWin_pct']:.1f} | - | - | - |",
        f"| zero_mean_baseline | - | - | - | {zm['Swap_WinRate_pct']:.1f} | "
        f"{_fmt_d(zm['Swap_WinRate_pct'], r_zm['Swap_WinRate_pct'] if r_zm else None, 1)} | - | "
        f"{zm['RT_cos']:.4f} | {zm['Val_Sem_R1']:.4f} | {zm['BigramF1']:.4f} |",
        "", "### Side-by-Side Decoded Chinese Beat Samples (10)", "",
        "| # | GT | gt_k128 | v6_tf_fused_k128 | v6_tf_fused_k64 | zero_mean_baseline |",
        "|---:|---|---|---|---|---|",
    ]
    for i, s in enumerate(g2["samples"], 1):
        lines.append(f"| {i} | `{_esc(s['GT'])}` | `{_esc(s['gt_k128'])}` | `{_esc(s['v6_tf_fused_k128'])}` | `{_esc(s['v6_tf_fused_k64'])}` | `{_esc(s['zero_mean_baseline'])}` |")
    hs = g2.get("hybrid_showcase")
    if hs is not None:
        lines += [
            "", "## Hybrid Closed-Loop Showcase (`pi >= 0.5 -> k=1024`, `pi < 0.5 -> k=128`)", "",
            f"- **Routing**: `n_projected={hs['n_projected']}`, `n_full1024_copied={hs['n_full1024_copied']}` | "
            f"**NonStut**: `{hs['mean_NonStut']:.4f}` | **UTF8%**: `{hs['UTF8_pct']:.1f}` | "
            f"**MeanRT**: `{hs['mean_rt_cos']:.4f}` | **MeanPi**: `{hs['mean_ptr_pi']:.4f}`", "",
        ]
        for it in hs["items"]:
            lines.append(f"- **[{it['tag']}]** (`{it['beats_used']}` beats, `NonStut={it['NonStut']:.3f}`, `RT={it['mean_rt_cos']:.3f}`, `pi={it['mean_ptr_pi']:.3f}`): `{_esc(it['decoded_text'])}`")
    lines.append("")
    return "\n".join(lines)
