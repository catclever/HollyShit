"""Route A Step A0.5 Runner (#116): Real Trained v6 Right-Brain Coarse Calibration.

Part A0.5-1: Teacher-forced v6 (step 7,000) Principal-k error geometry (quantiles, shrinkage,
             prompt-mean bias, NN_Cos, pointer pi) on clean unseen Val (all + native multi-sent).
Part A0.5-2: Frozen #098 Left-Brain decoding across 6 conditions (gt_k128, v6_tf_fused_full1024,
             v6_tf_fused_k128, v6_tf_fused_k64, v6_pred_macro_fused_k128, zero_mean_baseline)
             + Degraded Condition-Swap Sensitivity + 10 side-by-side Chinese beat samples.
Part A0.5-3: Controlled v6 closed-loop showcase rollout (full1024, proj_k128, proj_k64).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe.probe_modules import PrincipalSubspaceProjector
from experiments.phase5_v6_reasoning.route_a_probe.probe_runner import (
    _select_sample_indices, build_swap_indices, compute_condition_swap_metrics,
)
from experiments.phase5_v6_reasoning.route_a_probe.v6_calibration_helpers import (
    VARIANT_NAMES, build_zero_mean_baseline, compute_native_gt_cross_sent_macro_cos,
    compute_subspace_error_geometry, extract_v6_teacher_forced_predictions,
    load_clean_val_and_train_turns, run_v6_showcase_projected_rollout, summarize_quantiles,
)
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
    DEFAULT_CORPUS, DEFAULT_P1_CKPT, DEFAULT_P4_CKPT, SHOWCASE_PROMPTS,
    _decode_beats_left_brain, _encode_raw_z_god, _is_clean_utf8, encode_turns_p1,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import load_frozen_simplex_broca_v43
from model.phase5_v6_reasoning_deltanet import load_phase5_v6_planner
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    aligned_content_acc, char_bigram_f1, load_frozen_phase1_v3_encoder, non_stutter_rate, set_seed,
)

DEFAULT_V6_CKPT = (
    "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/"
    "scratch/p5_v6_step7000/resume_phase5_v6_reasoning.pt"
)
DEFAULT_OUT_DIR = "experiments/phase5_v6_reasoning/results/route_a_a05_v6_calibration_116"
A05_2_CONDITIONS: Tuple[str, ...] = (
    "gt_k128",
    "v6_tf_fused_full1024",
    "v6_tf_fused_k128",
    "v6_tf_fused_k64",
    "v6_pred_macro_fused_k128",
    "zero_mean_baseline",
)


def _summarize_pi(pi: torch.Tensor) -> Dict[str, float]:
    v = pi.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    q = summarize_quantiles(v)
    if v.numel() == 0:
        return {**q, "frac_ge_05": 0.0, "frac_ge_08": 0.0}
    return {
        **q,
        "frac_ge_05": round(float((v >= 0.5).float().mean().item()), 4),
        "frac_ge_08": round(float((v >= 0.8).float().mean().item()), 4),
    }


@torch.no_grad()
def run_a05_2_decode_and_swap(
    tf_data: Dict[str, Any],
    projector: PrincipalSubspaceProjector,
    whitener: Any,
    left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    device: torch.device,
    decode_n: int,
    swap_n: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Part A0.5-2: 6-condition frozen #098 decoding, swap sensitivity & 10 Chinese beat samples."""
    gt_raw = tf_data["gt_z_raw"].to(device=device, dtype=torch.float32)
    gt_wht = tf_data["gt_z_wht"].to(device=device, dtype=torch.float32)
    n_tot = int(gt_raw.shape[0])
    dec_n = min(int(decode_n), n_tot)
    sw_n = min(int(swap_n), dec_n)
    swap_idx = build_swap_indices(sw_n).to(device)
    tok_p1, enc_p1 = p1_bundle["tokenizer"], p1_bundle["encoder"]
    gt_sub = tf_data["beat_texts"][:dec_n]
    ctx_sub = tf_data["beat_ctxs"][:dec_n]

    fused_raw = tf_data["preds"]["v6_tf_fused"]["z_raw"][:dec_n].to(device=device, dtype=torch.float32)
    fused_wht = tf_data["preds"]["v6_tf_fused"]["z_wht"][:dec_n].to(device=device, dtype=torch.float32)
    pm_wht = tf_data["preds"]["v6_pred_macro_fused"]["z_wht"][:dec_n].to(device=device, dtype=torch.float32)

    cond_pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "gt_k128": projector.truncate_and_lift(gt_wht[:dec_n], 128, whitener, use_ridge_tail=False)[:2],
        "v6_tf_fused_full1024": (fused_raw, fused_wht),
        "v6_tf_fused_k128": projector.truncate_and_lift(fused_wht, 128, whitener, use_ridge_tail=False)[:2],
        "v6_tf_fused_k64": projector.truncate_and_lift(fused_wht, 64, whitener, use_ridge_tail=False)[:2],
        "v6_pred_macro_fused_k128": projector.truncate_and_lift(pm_wht, 128, whitener, use_ridge_tail=False)[:2],
        "zero_mean_baseline": build_zero_mean_baseline(projector, whitener, dec_n),
    }

    sample_rows = [{"idx": i, "gt": gt_sub[i], "preds": {}} for i in _select_sample_indices(gt_sub, 10)]
    cond_results: Dict[str, Any] = {}

    for cname in A05_2_CONDITIONS:
        t0 = time.time()
        c_raw, c_wht = cond_pairs[cname]
        c_raw = c_raw.to(device=device, dtype=torch.float32)
        c_wht = c_wht.to(device=device, dtype=torch.float32)

        raw_cos_gt = float(F.cosine_similarity(c_raw, gt_raw[:dec_n], dim=-1, eps=1e-6).mean().item())
        wht_cos_gt = float(F.cosine_similarity(c_wht, gt_wht[:dec_n], dim=-1, eps=1e-6).mean().item())

        gen_texts = _decode_beats_left_brain(
            c_raw, c_wht, left_bundle, p1_bundle, ctx_texts=ctx_sub, k_candidates=2, seed=seed
        )
        reenc = _encode_raw_z_god(gen_texts, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
        rt_cos = float(F.cosine_similarity(reenc, gt_raw[:dec_n], dim=-1, eps=1e-6).mean().item())
        cond_rt_cos = float(F.cosine_similarity(reenc, c_raw, dim=-1, eps=1e-6).mean().item())
        sim = F.normalize(reenc, p=2, dim=-1) @ F.normalize(gt_raw[:dec_n], p=2, dim=-1).t()
        val_sem_r1 = float((sim.argmax(dim=-1) == torch.arange(dec_n, device=device)).float().mean().item())
        bf1 = sum(char_bigram_f1(g, gt) for g, gt in zip(gen_texts, gt_sub)) / max(1, dec_n)
        cacc = sum(
            aligned_content_acc(tok_p1.encode(g, add_special_tokens=False), tok_p1.encode(gt, add_special_tokens=False), tok_p1)
            for g, gt in zip(gen_texts, gt_sub)
        ) / max(1, dec_n)
        nst = sum(non_stutter_rate(g) for g in gen_texts) / max(1, dec_n)
        utf8_pct = 100.0 * sum(_is_clean_utf8(g) for g in gen_texts) / max(1, dec_n)

        swap_gen = _decode_beats_left_brain(
            c_raw[:sw_n][swap_idx], c_wht[:sw_n][swap_idx], left_bundle, p1_bundle,
            ctx_texts=ctx_sub[:sw_n], k_candidates=2, seed=seed + 1000,
        )
        swap_reenc = _encode_raw_z_god(swap_gen, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
        swap_m = compute_condition_swap_metrics(swap_reenc, gt_raw[:sw_n], gt_raw[:sw_n][swap_idx])
        cond_swap_m = compute_condition_swap_metrics(swap_reenc, c_raw[:sw_n], c_raw[:sw_n][swap_idx])

        for row in sample_rows:
            row["preds"][cname] = gen_texts[row["idx"]]

        cond_results[cname] = {
            "raw_cos_vs_gt": round(raw_cos_gt, 4), "wht_cos_vs_gt": round(wht_cos_gt, 4),
            "RT_cos": round(rt_cos, 4), "Cond_RT_cos": round(cond_rt_cos, 4),
            "Val_Sem_R1": round(val_sem_r1, 4), "BigramF1": round(bf1, 4),
            "CharAcc": round(cacc, 4), "NonStut": round(nst, 4), "UTF8_pct": round(utf8_pct, 2),
            **swap_m,
            "CondSwap_Delta": cond_swap_m["Swap_Delta"],
            "CondSwap_WinRate_pct": cond_swap_m["Swap_WinRate_pct"],
            "elapsed_s": round(time.time() - t0, 2),
        }
        print(
            f"  [A0.5-2] {cname:26s} | Wht={wht_cos_gt:.4f} RT={rt_cos:.4f} R@1={val_sem_r1:.4f} "
            f"BF1={bf1:.4f} SwapD={swap_m['Swap_Delta']:+.4f} SwapWin={swap_m['Swap_WinRate_pct']:.1f}%",
            flush=True,
        )

    return {"decode_n": dec_n, "swap_n": sw_n, "conditions": cond_results, "samples": sample_rows}


def _fmt_geom_table(geom_dict: Dict[str, Any], title: str) -> List[str]:
    lines = [
        f"### {title}\n",
        "| Variant | N | FullWht (mean/med/p10/p90) | Cos@32 (m/med/p10/p90) | Cos@64 (m/med/p10/p90) | Cos@128 (m/med/p10/p90) | Cos@256 (m/med) | NormR@64/128 | PMeanPred/GT@128 | NN@64/128 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vn in VARIANT_NAMES:
        g = geom_dict[vn]
        fw = g["full_wht_cos"]
        k32, k64, k128, k256 = g["by_k"]["32"], g["by_k"]["64"], g["by_k"]["128"], g["by_k"]["256"]
        q4 = lambda d: f"{d['mean']:.3f}/{d['median']:.3f}/{d['p10']:.3f}/{d['p90']:.3f}"
        lines.append(
            f"| {vn} | {g['n_beats']} | {q4(fw)} | {q4(k32['Cos'])} | {q4(k64['Cos'])} | {q4(k128['Cos'])} | "
            f"{k256['Cos']['mean']:.3f}/{k256['Cos']['median']:.3f} | "
            f"{k64['NormRatio_mean']:.3f}/{k128['NormRatio_mean']:.3f} | "
            f"{k128['PromptMeanCos_Pred']:.3f}/{k128['PromptMeanCos_GT']:.3f} | "
            f"{k64['NN_Cos']:.3f}/{k128['NN_Cos']:.3f} |"
        )
    lines.append("")
    return lines


def write_markdown_report(report: Dict[str, Any], out_md: Path) -> None:
    meta, a1, a2, a3 = report["meta"], report["a05_1"], report["a05_2"], report["a05_3"]
    ng = a1["native_gt_cross_sent_macro_cos"]
    lines = [
        "# Route A Step A0.5: Real Trained v6 Right-Brain Coarse Calibration (#116)", "",
        f"- Device: `{meta['device']}` | Smoke: `{meta['smoke']}` | Train/Val turns: `{meta['n_train_turns']}/{meta['n_val_turns']}` "
        f"(Native multi-sent Val: `{meta['n_val_native_multi_sent']}`) | Val beats: `{meta['n_val_beats']}` | Elapsed: `{meta['elapsed_total_s']}s`",
        f"- v6 Checkpoint: `{meta['v6_ckpt']}` (`backbone={meta['backbone_mode']}`, `d_model={meta['d_model']}`, "
        f"whitener max diff: `g_mean={meta['whitener_g_mean_max_diff']:.2e}`, `g_std={meta['whitener_g_std_max_diff']:.2e}`)",
        f"- Native-Only Val GT `CrossSentMacroCos` (`{ng['n_native_turns']}` turns, `{ng['n_pairs']}` pairs): "
        f"`raw={ng['raw_cos']['mean']:.4f}` (med `{ng['raw_cos']['median']:.4f}`), "
        f"`wht={ng['wht_cos']['mean']:.4f}` (med `{ng['wht_cos']['median']:.4f}`)",
        "\n## Part A0.5-1: Teacher-Forced v6 Principal-k Subspace Error Geometry\n",
        "- Train EVR Curve: " + " | ".join(f"`k={k}`: {v:.4f}" for k, v in a1["evr_curve"].items()),
        f"- Predicted Macro vs GT `wht_cos`: mean `{a1['macro_pred_stats']['mean']:.4f}` (med `{a1['macro_pred_stats']['median']:.4f}`, p10 `{a1['macro_pred_stats']['p10']:.4f}`, p90 `{a1['macro_pred_stats']['p90']:.4f}`)",
        f"- Pointer `pi` stats: TF micro mean=`{a1['ptr_pi_stats']['micro_tf']['mean']:.4f}` (`>=0.5`: {a1['ptr_pi_stats']['micro_tf']['frac_ge_05']:.3f}, `>=0.8`: {a1['ptr_pi_stats']['micro_tf']['frac_ge_08']:.3f}) | "
        f"PredMacro micro mean=`{a1['ptr_pi_stats']['micro_pred_macro']['mean']:.4f}` | Macro mean=`{a1['ptr_pi_stats']['macro']['mean']:.4f}`\n",
    ]
    lines += _fmt_geom_table(a1["geometry_all"], "All Clean Val Beats")
    lines += _fmt_geom_table(a1["geometry_native_multi_sent"], "Native Multi-Sentence Val Beats Only")

    lines += [
        f"## Part A0.5-2: Frozen #098 Decode & Degraded Condition-Swap (`decode_n={a2['decode_n']}`, `swap_n={a2['swap_n']}`)\n",
        "| Condition | WhtGT | RT_cos | CondRT | ValSemR@1 | BigramF1 | CharAcc | NonStut | UTF8% | SwapTgt | SwapOrig | SwapDelta | SwapWin% | CondSwapWin% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in A05_2_CONDITIONS:
        v = a2["conditions"][cname]
        lines.append(
            f"| {cname} | {v['wht_cos_vs_gt']:.4f} | {v['RT_cos']:.4f} | {v['Cond_RT_cos']:.4f} | "
            f"{v['Val_Sem_R1']:.4f} | {v['BigramF1']:.4f} | {v['CharAcc']:.4f} | {v['NonStut']:.4f} | {v['UTF8_pct']:.1f} | "
            f"{v['Swap_Target_RT_cos']:.4f} | {v['Swap_Orig_RT_cos']:.4f} | {v['Swap_Delta']:+.4f} | "
            f"{v['Swap_WinRate_pct']:.1f} | {v['CondSwap_WinRate_pct']:.1f} |"
        )
    esc = lambda s: s.replace("|", "/").replace("\n", " ")
    lines += [
        "\n### A0.5-2 Side-by-Side Decoded Beat Samples\n",
        "| # | GT | " + " | ".join(A05_2_CONDITIONS) + " |",
        "|---:|---|" + "|".join(["---"] * len(A05_2_CONDITIONS)) + "|",
    ]
    for i, row in enumerate(a2["samples"], 1):
        lines.append(f"| {i} | `{esc(row['gt'])}` | " + " | ".join(f"`{esc(row['preds'][c])}`" for c in A05_2_CONDITIONS) + " |")

    lines += [
        "\n## Part A0.5-3: v6 Closed-Loop Showcase Rollout (`full1024` vs `proj_k128` vs `proj_k64`)\n",
        "| Arm | ProjK | MeanBeats | MeanRT | MeanPi | NonStut | UTF8% | ProjCalls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    arm_keys = list(a3.keys())
    for ak in arm_keys:
        av = a3[ak]
        pk_s = "None" if av["proj_k"] is None else str(av["proj_k"])
        lines.append(
            f"| {ak} | {pk_s} | {av['mean_beats_used']:.2f} | {av['mean_rt_cos']:.4f} | "
            f"{av['mean_ptr_pi']:.4f} | {av['mean_NonStut']:.4f} | {av['UTF8_pct']:.1f} | {av['projected_beat_calls']} |"
        )
    lines.append("")
    for idx in range(len(a3[arm_keys[0]]["items"])):
        it0 = a3[arm_keys[0]]["items"][idx]
        lines.append(f"#### [{it0['tag']}] `{esc(it0['prompt'])}`")
        for ak in arm_keys:
            it = a3[ak]["items"][idx]
            lines.append(
                f"- **{ak}** (`{it['beats_used']}` beats, `NonStut={it['NonStut']:.3f}`, `RT={it['mean_rt_cos']:.3f}`): `{esc(it['decoded_text'])}`"
            )
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    p = argparse.ArgumentParser(description="Route A Step A0.5: Real v6 Coarse Calibration (#116)")
    p.add_argument("--v6_ckpt", type=str, default=DEFAULT_V6_CKPT)
    p.add_argument("--corpus", type=str, default=DEFAULT_CORPUS)
    p.add_argument("--p1_ckpt", type=str, default=DEFAULT_P1_CKPT)
    p.add_argument("--p4_ckpt", type=str, default=DEFAULT_P4_CKPT)
    p.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n_train", type=int, default=1600)
    p.add_argument("--n_val", type=int, default=240)
    p.add_argument("--a05_decode_n", type=int, default=128)
    p.add_argument("--swap_n", type=int, default=64)
    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--num_candidates", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.smoke:
        args.n_train, args.n_val, args.a05_decode_n, args.swap_n, args.flow_steps, args.num_candidates = 24, 8, 4, 4, 2, 2

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    showcase_list = SHOWCASE_PROMPTS[:2] if args.smoke else SHOWCASE_PROMPTS

    t_start = time.time()
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    p1_bundle["tokenizer"] = CharTokenizer()
    left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)
    loaded_v6 = load_phase5_v6_planner(args.v6_ckpt, device=device)
    planner = loaded_v6["planner"].eval()

    gm_diff = float((planner.whitener.g_mean.cpu() - left_bundle["stats"]["g_mean"].cpu()).abs().max().item())
    gs_diff = float((planner.whitener.g_std.cpu() - left_bundle["stats"]["g_std"].cpu()).abs().max().item())
    print(f"[Setup] Loaded v6 ({planner.backbone_mode}, d_model={planner.d_model}) | whitener diff: mean={gm_diff:.2e} std={gs_diff:.2e}", flush=True)

    train_turns, val_turns = load_clean_val_and_train_turns(args.corpus, p1_bundle["tokenizer"], args.n_train, args.n_val)
    n_val_native = sum(1 for t in val_turns if t["is_native_multi_sent"])
    z_map = encode_turns_p1(train_turns + val_turns, p1_bundle["encoder"], p1_bundle["tokenizer"], device)

    train_raw_beats = torch.stack([z_map[b] for t in train_turns for bl in t["sent_beats"] for b in bl], dim=0)
    train_beats_wht = planner.whitener.whiten(train_raw_beats.to(device)).cpu()
    train_bank_wht = train_beats_wht[: (128 if args.smoke else 4096)]

    projector = PrincipalSubspaceProjector(d_z=int(planner.d_z)).to(device)
    evr_curve = projector.fit(train_beats_wht, ridge_ks=())

    print(f"[Part A0.5-1] Extracting teacher-forced v6 predictions on {len(val_turns)} clean Val turns ({n_val_native} native multi-sent)...", flush=True)
    native_gt_macro = compute_native_gt_cross_sent_macro_cos(val_turns, z_map, planner.whitener)
    tf_data = extract_v6_teacher_forced_predictions(
        planner, val_turns, p1_bundle, device, batch_size=args.batch_size,
        flow_steps=args.flow_steps, num_candidates=args.num_candidates, seed=args.seed, z_map=z_map,
    )
    nat_mask = tf_data["is_native_multi_sent"]
    geom_all: Dict[str, Any] = {}
    geom_nat: Dict[str, Any] = {}
    for vn in VARIANT_NAMES:
        pw = tf_data["preds"][vn]["z_wht"]
        geom_all[vn] = compute_subspace_error_geometry(pw, tf_data["gt_z_wht"], tf_data["prompt_mean_z_wht"], train_bank_wht, projector)
        geom_nat[vn] = compute_subspace_error_geometry(pw[nat_mask], tf_data["gt_z_wht"][nat_mask], tf_data["prompt_mean_z_wht"][nat_mask], train_bank_wht, projector)
        print(
            f"  [A0.5-1] {vn:20s} | fullWht={geom_all[vn]['full_wht_cos']['mean']:.4f} "
            f"Cos@64={geom_all[vn]['by_k']['64']['Cos']['mean']:.4f} "
            f"Cos@128={geom_all[vn]['by_k']['128']['Cos']['mean']:.4f} "
            f"NormR@128={geom_all[vn]['by_k']['128']['NormRatio_mean']:.4f}",
            flush=True,
        )

    a05_1 = {
        "evr_curve": {str(k): v for k, v in evr_curve.items()},
        "native_gt_cross_sent_macro_cos": native_gt_macro,
        "macro_pred_stats": summarize_quantiles(tf_data["macro_pred_wht_cos"]),
        "ptr_pi_stats": {
            "micro_tf": _summarize_pi(tf_data["ptr_pi"]),
            "micro_pred_macro": _summarize_pi(tf_data["ptr_pi_pred_macro"]),
            "macro": _summarize_pi(tf_data["macro_ptr_pi"]),
        },
        "geometry_all": geom_all,
        "geometry_native_multi_sent": geom_nat,
    }
    (out_dir / "a05_1_partial.json").write_text(json.dumps(a05_1, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Part A0.5-2] Running 6-condition frozen #098 decode & degraded swap probe on {device}...", flush=True)
    a05_2 = run_a05_2_decode_and_swap(
        tf_data, projector, planner.whitener, left_bundle, p1_bundle, device,
        decode_n=args.a05_decode_n, swap_n=args.swap_n, seed=args.seed,
    )

    print(f"[Part A0.5-3] Running v6 showcase closed-loop projected rollout ({len(showcase_list)} prompts)...", flush=True)
    a05_3 = run_v6_showcase_projected_rollout(
        planner, showcase_list, projector, left_bundle, p1_bundle, device,
        proj_ks=(None, 128, 64), seed=args.seed,
        beat_stop_threshold=loaded_v6["beat_stop_threshold"],
        turn_stop_threshold=loaded_v6["turn_stop_threshold"],
        flow_steps=args.flow_steps,
    )
    for ak, av in a05_3.items():
        print(f"  [A0.5-3] {ak:10s} | beats={av['mean_beats_used']:.2f} RT={av['mean_rt_cos']:.4f} NonStut={av['mean_NonStut']:.4f} UTF8={av['UTF8_pct']:.1f}%", flush=True)

    report = {
        "meta": {
            "device": str(device), "smoke": bool(args.smoke), "seed": int(args.seed),
            "v6_ckpt": str(args.v6_ckpt), "backbone_mode": str(planner.backbone_mode),
            "d_model": int(planner.d_model), "uses_latent_pointer": bool(planner.uses_latent_pointer),
            "whitener_g_mean_max_diff": gm_diff, "whitener_g_std_max_diff": gs_diff,
            "n_train_turns": len(train_turns), "n_val_turns": len(val_turns),
            "n_val_native_multi_sent": n_val_native, "n_val_beats": int(tf_data["gt_z_raw"].shape[0]),
            "a05_decode_n": int(a05_2["decode_n"]), "swap_n": int(a05_2["swap_n"]),
            "flow_steps": int(args.flow_steps), "num_candidates": int(args.num_candidates),
            "elapsed_total_s": round(time.time() - t_start, 2),
        },
        "a05_1": a05_1, "a05_2": a05_2, "a05_3": a05_3,
    }
    (out_dir / "route_a_a05_v6_calibration_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report, out_dir / "route_a_a05_v6_calibration_report.md")
    print(f"[Done] Route A0.5 report written to {out_dir} in {report['meta']['elapsed_total_s']}s", flush=True)
    return report


if __name__ == "__main__":
    main()
