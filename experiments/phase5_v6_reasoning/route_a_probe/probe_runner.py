"""Route A Phase A0 Probe Runner (#115):
Part A0-1: Principal-Subspace Coarse-Rank & Condition-Swap Sensitivity Probe with Frozen #098.
Part A0-2: Coarse-Intent Right Brain & Soft Gram-Schmidt Deflation Ablation (3 Arms) + Showcase.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe.probe_modules import (
    CoarseIntentRightBrainA0,
    PrincipalSubspaceProjector,
)
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
    DEFAULT_CORPUS, DEFAULT_P1_CKPT, DEFAULT_P4_CKPT, SHOWCASE_PROMPTS,
    _decode_beats_left_brain, _encode_raw_z_god, _f1_binary, _is_clean_utf8, _slice_batch,
    encode_turns_p1, extract_packed_beat_texts_and_ctxs, load_multi_sentence_turns, pack_turn_tensors,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    PureZGodWhitenerV5, load_frozen_simplex_broca_v43, split_into_micro_chunks_by_tokens,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    aligned_content_acc, char_bigram_f1, encode_texts_dual_raw,
    load_frozen_phase1_v3_encoder, non_stutter_rate, set_seed,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

A01_SWEEP_CONFIGS: List[Tuple[str, int, bool]] = [
    ("k32", 32, False), ("k64", 64, False), ("k64_ridge", 64, True),
    ("k128", 128, False), ("k128_ridge", 128, True), ("k256", 256, False), ("k1024_oracle", 1024, False),
]


def build_swap_indices(n: int) -> torch.Tensor:
    """Deterministic cyclic shift index (shift = max(1, n // 3)) for condition-swap probe."""
    if n <= 1:
        return torch.zeros(max(0, n), dtype=torch.long)
    return (torch.arange(n, dtype=torch.long) + max(1, n // 3)) % n


def compute_condition_swap_metrics(
    reenc_z: torch.Tensor, orig_z: torch.Tensor, target_z: torch.Tensor
) -> Dict[str, float]:
    """Measure whether decoded text follows the swapped condition rather than original context."""
    cos_t = F.cosine_similarity(reenc_z.float(), target_z.float(), dim=-1)
    cos_o = F.cosine_similarity(reenc_z.float(), orig_z.float(), dim=-1)
    t_mean = float(cos_t.mean().item()) if cos_t.numel() > 0 else 0.0
    o_mean = float(cos_o.mean().item()) if cos_o.numel() > 0 else 0.0
    win = float(100.0 * (cos_t > cos_o).float().mean().item()) if cos_t.numel() > 0 else 0.0
    return {
        "Swap_Target_RT_cos": round(t_mean, 4),
        "Swap_Orig_RT_cos": round(o_mean, 4),
        "Swap_Delta": round(t_mean - o_mean, 4),
        "Swap_WinRate_pct": round(win, 2),
    }


def _select_sample_indices(texts: Sequence[str], max_n: int = 10) -> List[int]:
    chosen = [i for i, t in enumerate(texts) if _CJK_RE.search(t)][:max_n]
    for i in range(len(texts)):
        if len(chosen) >= min(max_n, len(texts)):
            break
        if i not in chosen:
            chosen.append(i)
    return chosen


@torch.no_grad()
def run_a01_coarse_rank_probe(
    train_beats_wht: torch.Tensor, val_beats_raw: torch.Tensor, val_beats_wht: torch.Tensor,
    val_beat_texts: List[str], val_beat_ctxs: List[str], whitener: PureZGodWhitenerV5,
    left_bundle: Dict[str, Any], p1_bundle: Dict[str, Any], device: torch.device,
    a01_decode_n: int, swap_n: int, seed: int = 42, smoke: bool = False,
) -> Tuple[Dict[str, Any], PrincipalSubspaceProjector]:
    """Part A0-1: Sweep principal ranks k32..k1024 + ridge tails & condition-swap probe."""
    projector = PrincipalSubspaceProjector(d_z=1024).to(device)
    evr_curve = projector.fit(train_beats_wht, ridge_ks=(64, 128), ridge_lambda=1e-2)
    whitener = whitener.to(device)
    val_raw_dev, val_wht_dev = val_beats_raw.to(device), val_beats_wht.to(device)
    dec_n = min(int(a01_decode_n), val_raw_dev.shape[0])
    sw_n = min(int(swap_n), dec_n)
    swap_idx = build_swap_indices(sw_n).to(device)
    tok_p1, enc_p1 = p1_bundle["tokenizer"], p1_bundle["encoder"]

    gt_sub = val_beat_texts[:dec_n]
    sample_rows = [{"idx": i, "gt": gt_sub[i], "preds": {}} for i in _select_sample_indices(gt_sub, 10)]
    sweep_results: Dict[str, Any] = {}

    for name, k_rank, use_ridge in A01_SWEEP_CONFIGS:
        t0 = time.time()
        z_raw_k, z_wht_k, _ = projector.truncate_and_lift(val_wht_dev, k_rank, whitener, use_ridge_tail=use_ridge)
        raw_cos = float(F.cosine_similarity(z_raw_k, val_raw_dev, dim=-1).mean().item())
        wht_cos = float(F.cosine_similarity(z_wht_k, val_wht_dev, dim=-1).mean().item())
        evr_val = float(projector.evr_cumsum[k_rank - 1].item())

        gen_texts = _decode_beats_left_brain(
            z_raw_k[:dec_n], z_wht_k[:dec_n], left_bundle, p1_bundle,
            ctx_texts=val_beat_ctxs[:dec_n], k_candidates=2, seed=seed,
        )
        reenc = _encode_raw_z_god(gen_texts, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
        rt_cos = float(F.cosine_similarity(reenc, val_raw_dev[:dec_n].float(), dim=-1).mean().item())
        sim = F.normalize(reenc, p=2, dim=-1) @ F.normalize(val_raw_dev[:dec_n].float(), p=2, dim=-1).t()
        val_sem_r1 = float((sim.argmax(dim=-1) == torch.arange(dec_n, device=device)).float().mean().item())
        bf1 = sum(char_bigram_f1(g, gt) for g, gt in zip(gen_texts, gt_sub)) / max(1, dec_n)
        cacc = sum(
            aligned_content_acc(tok_p1.encode(g, add_special_tokens=False), tok_p1.encode(gt, add_special_tokens=False), tok_p1)
            for g, gt in zip(gen_texts, gt_sub)
        ) / max(1, dec_n)
        nst = sum(non_stutter_rate(g) for g in gen_texts) / max(1, dec_n)
        utf8_pct = 100.0 * sum(_is_clean_utf8(g) for g in gen_texts) / max(1, dec_n)

        swap_gen = _decode_beats_left_brain(
            z_raw_k[:sw_n][swap_idx], z_wht_k[:sw_n][swap_idx], left_bundle, p1_bundle,
            ctx_texts=val_beat_ctxs[:sw_n], k_candidates=2, seed=seed + 1000,
        )
        swap_reenc = _encode_raw_z_god(swap_gen, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
        swap_m = compute_condition_swap_metrics(swap_reenc, val_raw_dev[:sw_n], val_raw_dev[:sw_n][swap_idx])

        for row in sample_rows:
            row["preds"][name] = gen_texts[row["idx"]]

        sweep_results[name] = {
            "k": k_rank, "use_ridge_tail": use_ridge, "EVR": round(evr_val, 4),
            "raw_cos": round(raw_cos, 4), "wht_cos": round(wht_cos, 4),
            "CharAcc": round(cacc, 4), "BigramF1": round(bf1, 4), "RT_cos": round(rt_cos, 4),
            "Val_Sem_R1": round(val_sem_r1, 4), "NonStut": round(nst, 4), "UTF8_pct": round(utf8_pct, 2),
            **swap_m, "elapsed_s": round(time.time() - t0, 2),
        }
        print(
            f"  [A0-1] {name:12s} | EVR={evr_val:.4f} wht_cos={wht_cos:.4f} RT_cos={rt_cos:.4f} "
            f"BF1={bf1:.4f} R@1={val_sem_r1:.4f} SwapWin={swap_m['Swap_WinRate_pct']:.1f}%",
            flush=True,
        )

    if not smoke:
        oracle_rt = sweep_results["k1024_oracle"]["RT_cos"]
        assert oracle_rt >= 0.85, f"A0-1 k1024_oracle RT_cos sanity failed: {oracle_rt:.4f} < 0.85"
    return {"evr_curve": evr_curve, "sweep": sweep_results, "samples": sample_rows}, projector


def _compute_gt_cross_sent_macro_cos(val_data: Dict[str, torch.Tensor]) -> float:
    sent_u, sent_v = val_data["sent_macro_u"], val_data["sent_valid"]
    vals = [
        float(F.cosine_similarity(sent_u[i, s], sent_u[i, s - 1], dim=0).item())
        for i in range(sent_u.shape[0])
        for s in range(1, int(sent_v[i].sum().item()))
    ]
    return round(sum(vals) / max(1, len(vals)), 4)


def _train_coarse_planner(
    planner: CoarseIntentRightBrainA0, train_data: Dict[str, torch.Tensor], projector: PrincipalSubspaceProjector,
    device: torch.device, steps: int, batch_size: int, lr: float = 8e-4, seed: int = 42,
) -> Dict[str, float]:
    set_seed(seed)
    planner, projector = planner.to(device).train(), projector.to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    n_train = train_data["prompt_u"].shape[0]
    last_info: Dict[str, float] = {}
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, n_train, (min(batch_size, n_train),))
        opt.zero_grad(set_to_none=True)
        loss, info = planner.forward_turn_loss(_slice_batch(train_data, idx, device), projector, on_policy_prob=0.30)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        opt.step()
        sched.step()
        last_info = info
        if (step + 1) % 100 == 0 or (step + 1) == steps:
            print(
                f"    step {step + 1}/{steps} | loss={info['total']:.4f} micro={info['micro']:.4f} "
                f"alpha={info['alpha_macro']:.4f} ({time.time() - t0:.1f}s)",
                flush=True,
            )
    planner.eval()
    return last_info


@torch.no_grad()
def _evaluate_a02_arm(
    planner: CoarseIntentRightBrainA0, val_data: Dict[str, torch.Tensor], train_bank_wht: torch.Tensor,
    projector: PrincipalSubspaceProjector, whitener: PureZGodWhitenerV5, device: torch.device, batch_size: int = 32,
) -> Dict[str, Any]:
    planner.eval()
    projector, whitener = projector.to(device), whitener.to(device)
    k_c = planner.coarse_k
    bank_c = F.normalize(projector.project(train_bank_wht.to(device), k_c), p=2, dim=-1, eps=1e-6)

    n_val = val_data["prompt_u"].shape[0]
    sub_cos: Dict[int, List[float]] = {r: [] for r in (32, 64, 128) if r <= k_c}
    sub_nn, wht_c, raw_c, macro_c = [], [], [], []
    cp_h = cp_t = p2_h = p2_t = xs_h = xs_t = pr_ok = pr_t = r1_h = r1_t = 0
    bs_p, bs_g, ts_p, ts_g = [], [], [], []

    for s0 in range(0, n_val, batch_size):
        s1 = min(n_val, s0 + batch_size)
        b = _slice_batch(val_data, torch.arange(s0, s1), device)
        roll = planner.rollout_turn(
            b["prompt_u"], b["prompt_role"], b["prompt_mask"], projector, whitener,
            max_sentences=3, max_beats_per_sent=4, max_total_beats=10, use_ridge_tail=False,
        )
        for i in range(s1 - s0):
            sents, macros = roll["sentences"][i], roll["macros"][i]
            for m_i in range(1, len(macros)):
                macro_c.append(float(F.cosine_similarity(macros[m_i], macros[m_i - 1], dim=0).item()))

            flat_u, flat_c, flat_w, flat_r, prev_s_u = [], [], [], [], []
            for s_idx, sd in enumerate(sents):
                for u_b, c_b, zw_b, zr_b in zip(sd["u_beats"], sd["c_beats"], sd["z_wht_beats"], sd["z_raw_beats"]):
                    if flat_u:
                        cp_t += 1
                        cp_h += int(float(F.cosine_similarity(u_b, flat_u[-1], dim=0).item()) > 0.85)
                    if len(flat_u) >= 2:
                        p2_t += 1
                        p2_h += int(float(F.cosine_similarity(u_b, flat_u[-2], dim=0).item()) > 0.85)
                    if s_idx >= 1 and prev_s_u:
                        xs_t += 1
                        xs_h += int(max(float(F.cosine_similarity(u_b, pu, dim=0).item()) for pu in prev_s_u) > 0.82)
                    sub_nn.append(float((bank_c @ F.normalize(c_b.to(device), p=2, dim=0, eps=1e-6)).max().item()))
                    flat_u.append(u_b); flat_c.append(c_b); flat_w.append(zw_b); flat_r.append(zr_b)
                prev_s_u.extend(sd["u_beats"])

            gt_u, gt_w, gt_r = [], [], []
            ns_gt = int(b["sent_valid"][i].sum().item())
            for s_idx in range(ns_gt):
                ts_p.append(int(s_idx >= len(sents) - 1))
                ts_g.append(int(b["turn_stop_gt"][i, s_idx].item() > 0.5))
                nk_gt = int(b["beat_valid"][i, s_idx].sum().item())
                nk_pr = len(sents[s_idx]["u_beats"]) if s_idx < len(sents) else 0
                for k_idx in range(nk_gt):
                    bs_p.append(int(k_idx >= max(0, nk_pr - 1)))
                    bs_g.append(int(b["beat_stop_gt"][i, s_idx, k_idx].item() > 0.5))
                    gt_u.append(b["beat_u"][i, s_idx, k_idx].detach().cpu())
                    gt_w.append(b["beat_z_wht"][i, s_idx, k_idx].detach().cpu())
                    gt_r.append(b["beat_z_raw"][i, s_idx, k_idx].detach().cpu())

            if len(gt_u) >= 2 and flat_u:
                gt_mat = torch.stack(gt_u, dim=0)
                gt_c_mat = projector.project(torch.stack(gt_w, dim=0), k_c).cpu()
                for k_i in range(min(len(flat_u), len(gt_u))):
                    sims = gt_mat @ flat_u[k_i]
                    r1_t += 1; r1_h += int(int(sims.argmax().item()) == k_i)
                    if k_i >= 1:
                        pr_t += 1; pr_ok += int(float(sims[k_i].item()) > float(sims[k_i - 1].item()))
                    for r in sub_cos:
                        sub_cos[r].append(float(F.cosine_similarity(flat_c[k_i][:r], gt_c_mat[k_i][:r], dim=0).item()))
                    wht_c.append(float(F.cosine_similarity(flat_w[k_i], gt_w[k_i], dim=0).item()))
                    raw_c.append(float(F.cosine_similarity(flat_r[k_i], gt_r[k_i], dim=0).item()))

    avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4)
    return {
        "coarse_k": k_c, "use_soft_gs": planner.use_soft_gs,
        "alpha_macro": round(float(planner.current_alpha_macro().item()), 4),
        "Subspace_Cos@32": avg(sub_cos[32]), "Subspace_Cos@64": avg(sub_cos[64]),
        "Subspace_Cos@128": avg(sub_cos[128]) if 128 in sub_cos else None,
        "Subspace_NN_Cos@k": avg(sub_nn), "Lifted_Full_WhtCos": avg(wht_c), "Lifted_Full_RawCos": avg(raw_c),
        "CopyPrevTrap_pct": round(100.0 * cp_h / max(1, cp_t), 2),
        "Period2OscTrap_pct": round(100.0 * p2_h / max(1, p2_t), 2),
        "CrossSentRepeatTrap_pct": round(100.0 * xs_h / max(1, xs_t), 2),
        "CrossSentMacroCos": avg(macro_c), "SameDocProgAUC": round(pr_ok / max(1, pr_t), 4),
        "ConfoundedIntraDocR1": round(r1_h / max(1, r1_t), 4),
        "beat_stop_F1": round(_f1_binary(bs_p, bs_g), 4), "turn_stop_F1": round(_f1_binary(ts_p, ts_g), 4),
    }


@torch.no_grad()
def _run_showcase_closed_loop(
    planner: CoarseIntentRightBrainA0, showcase_prompts: List[Dict[str, str]],
    projector: PrincipalSubspaceProjector, whitener: PureZGodWhitenerV5,
    left_bundle: Dict[str, Any], p1_bundle: Dict[str, Any], device: torch.device, seed: int = 42,
) -> List[Dict[str, Any]]:
    planner.eval()
    tok_p1, enc_p1 = p1_bundle["tokenizer"], p1_bundle["encoder"]
    n_sh = len(showcase_prompts)
    sh_u = torch.zeros(n_sh, 8, 1024, device=device)
    sh_r = torch.zeros(n_sh, 8, dtype=torch.long, device=device)
    sh_m = torch.zeros(n_sh, 8, dtype=torch.bool, device=device)
    for i, sp in enumerate(showcase_prompts):
        pbs = split_into_micro_chunks_by_tokens(sp["prompt"], tok_p1, 10, 12)[:8] or [sp["prompt"][:24]]
        _, _, _, zg = encode_texts_dual_raw(pbs, enc_p1, tok_p1, max_len=64, batch_size=16, device=device)
        sh_u[i, : len(pbs)] = whitener.whiten_unit(zg.to(device))
        sh_m[i, : len(pbs)] = True

    prefixes = [sp["prompt"] for sp in showcase_prompts]

    def _lb_fn(z_raw: torch.Tensor, z_wht: torch.Tensor, active: torch.Tensor) -> Tuple[List[str], torch.Tensor]:
        texts = [""] * z_raw.shape[0]
        u_re = F.normalize(z_wht, p=2, dim=-1, eps=1e-6).clone()
        act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if act_idx.numel() == 0:
            return texts, u_re
        act_list = act_idx.tolist()
        dec = _decode_beats_left_brain(
            z_raw[act_idx], z_wht[act_idx], left_bundle, p1_bundle,
            ctx_texts=[prefixes[bi] for bi in act_list], k_candidates=2, seed=seed,
        )
        re_u = whitener.whiten_unit(_encode_raw_z_god(dec, enc_p1, tok_p1, max_len=64, batch_size=32, device=device))
        re_u = re_u.to(device=u_re.device, dtype=u_re.dtype)
        for pos, bi in enumerate(act_list):
            texts[bi] = dec[pos]
            prefixes[bi] += dec[pos]
            u_re[bi] = re_u[pos]
        return texts, u_re

    roll = planner.rollout_turn(
        sh_u, sh_r, sh_m, projector, whitener, max_sentences=3, max_beats_per_sent=4,
        max_total_beats=8, use_ridge_tail=False, left_brain_decode_fn=_lb_fn,
    )
    return [
        {
            "tag": sp["tag"], "prompt": sp["prompt"], "beats_used": roll["total_beats_used"][i],
            "decoded_sentences": ["".join(sd["texts"]).strip() for sd in roll["sentences"][i]],
            "decoded_text": " | ".join("".join(sd["texts"]).strip() for sd in roll["sentences"][i]),
        }
        for i, sp in enumerate(showcase_prompts)
    ]


def run_a02_coarse_right_brain_and_soft_gs(
    train_data: Dict[str, torch.Tensor], val_data: Dict[str, torch.Tensor], train_bank_wht: torch.Tensor,
    projector: PrincipalSubspaceProjector, whitener: PureZGodWhitenerV5, left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any], showcase_prompts: List[Dict[str, str]], device: torch.device,
    steps: int, batch_size: int, seed: int = 42,
) -> Dict[str, Any]:
    """Part A0-2: Train & evaluate 3 coarse Right-Brain arms + zero-shot #098 showcase."""
    gt_macro_cos = _compute_gt_cross_sent_macro_cos(val_data)
    print(f"[A0-2] Val GT CrossSentMacroCos reference = {gt_macro_cos:.4f}", flush=True)
    arm_specs = [
        ("rb_coarse_no_gs_k128", False, 128),
        ("rb_coarse_soft_gs_k128", True, 128),
        ("rb_coarse_soft_gs_k64", True, 64),
    ]
    arms_out: Dict[str, Any] = {}
    for arm_name, use_soft_gs, coarse_k in arm_specs:
        print(f"  [A0-2] Training {arm_name} (use_soft_gs={use_soft_gs}, k={coarse_k})...", flush=True)
        planner = CoarseIntentRightBrainA0(d_z=1024, d_model=256, num_layers=2, coarse_k=coarse_k, use_soft_gs=use_soft_gs)
        train_last = _train_coarse_planner(planner, train_data, projector, device, steps=steps, batch_size=batch_size, lr=8e-4, seed=seed)
        metrics = _evaluate_a02_arm(planner, val_data, train_bank_wht, projector, whitener, device)
        showcase = _run_showcase_closed_loop(planner, showcase_prompts, projector, whitener, left_bundle, p1_bundle, device, seed=seed)
        arms_out[arm_name] = {"train_last": train_last, "metrics": metrics, "showcase": showcase}
        print(f"  [A0-2 DONE] {arm_name} -> {metrics}", flush=True)
    return {"gt_cross_sent_macro_cos": gt_macro_cos, "arms": arms_out}


def write_markdown_report(report: Dict[str, Any], out_md: Path) -> None:
    meta, a01, a02 = report["meta"], report["a0_1"], report["a0_2"]
    lines = [
        "# Route A Phase A0 Probe: Coarse-Rank Subspace & Soft GS Deflation (#115)", "",
        f"- Device: `{meta['device']}` | Smoke: `{meta['smoke']}` | Train/Val turns: `{meta['n_train_turns']}/{meta['n_val_turns']}` | Elapsed: `{meta['elapsed_total_s']}s`",
        "\n## Part A0-1: Principal-Subspace Rank Sweep & Condition-Swap Sensitivity\n",
        "- Train EVR Curve: " + " | ".join(f"`k={k}`: {v:.4f}" for k, v in a01["evr_curve"].items()) + "\n",
        "| Config | EVR | RawCos | WhtCos | CharAcc | BigramF1 | RT_cos | ValSemR@1 | NonStut | UTF8% | SwapTgt | SwapOrig | SwapDelta | SwapWin% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, v in a01["sweep"].items():
        lines.append(
            f"| {name} | {v['EVR']:.4f} | {v['raw_cos']:.4f} | {v['wht_cos']:.4f} | {v['CharAcc']:.4f} | {v['BigramF1']:.4f} | "
            f"{v['RT_cos']:.4f} | {v['Val_Sem_R1']:.4f} | {v['NonStut']:.4f} | {v['UTF8_pct']:.1f} | "
            f"{v['Swap_Target_RT_cos']:.4f} | {v['Swap_Orig_RT_cos']:.4f} | {v['Swap_Delta']:+.4f} | {v['Swap_WinRate_pct']:.1f} |"
        )
    cfgs = [c[0] for c in A01_SWEEP_CONFIGS]
    lines += ["\n### A0-1 Side-by-Side Decoded Beat Samples (GT -> Pred across `k`)\n",
              "| # | GT | " + " | ".join(cfgs) + " |", "|---:|---|" + "|".join(["---"] * len(cfgs)) + "|"]
    esc = lambda s: s.replace("|", "/").replace("\n", " ")
    for i, row in enumerate(a01["samples"], 1):
        lines.append(f"| {i} | `{esc(row['gt'])}` | " + " | ".join(f"`{esc(row['preds'][c])}`" for c in cfgs) + " |")

    lines += [
        f"\n## Part A0-2: Coarse-Intent Right Brain & Soft GS Deflation (GT `CrossSentMacroCos` = `{a02['gt_cross_sent_macro_cos']:.4f}`)\n",
        "| Arm | alpha | Cos@32 | Cos@64 | Cos@128 | NN@k | LiftWht | LiftRaw | CopyPrev% | P2Osc% | XSentRep% | MacroCos | ProgAUC | IntraR@1 | BStopF1 | TStopF1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, av in a02["arms"].items():
        m = av["metrics"]
        c128 = f"{m['Subspace_Cos@128']:.4f}" if m["Subspace_Cos@128"] is not None else "N/A"
        lines.append(
            f"| {arm_name} | {m['alpha_macro']:.4f} | {m['Subspace_Cos@32']:.4f} | {m['Subspace_Cos@64']:.4f} | {c128} | "
            f"{m['Subspace_NN_Cos@k']:.4f} | {m['Lifted_Full_WhtCos']:.4f} | {m['Lifted_Full_RawCos']:.4f} | "
            f"{m['CopyPrevTrap_pct']:.2f} | {m['Period2OscTrap_pct']:.2f} | {m['CrossSentRepeatTrap_pct']:.2f} | "
            f"{m['CrossSentMacroCos']:.4f} | {m['SameDocProgAUC']:.4f} | {m['ConfoundedIntraDocR1']:.4f} | "
            f"{m['beat_stop_F1']:.4f} | {m['turn_stop_F1']:.4f} |"
        )
    lines.append("\n### A0-2 Zero-Shot Frozen #098 Closed-Loop Showcase\n")
    arm_names = list(a02["arms"].keys())
    for idx in range(len(a02["arms"][arm_names[0]]["showcase"])):
        it0 = a02["arms"][arm_names[0]]["showcase"][idx]
        lines.append(f"#### [{it0['tag']}] `{it0['prompt']}`")
        for an in arm_names:
            sh = a02["arms"][an]["showcase"][idx]
            lines.append(f"- **{an}** (`{sh['beats_used']}` beats): `{sh['decoded_text']}`")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    p = argparse.ArgumentParser(description="Route A Phase A0 Probe (#115)")
    p.add_argument("--corpus", type=str, default=DEFAULT_CORPUS)
    p.add_argument("--p1_ckpt", type=str, default=DEFAULT_P1_CKPT)
    p.add_argument("--p4_ckpt", type=str, default=DEFAULT_P4_CKPT)
    p.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n_train", type=int, default=1600)
    p.add_argument("--n_val", type=int, default=240)
    p.add_argument("--a01_decode_n", type=int, default=200)
    p.add_argument("--swap_n", type=int, default=64)
    p.add_argument("--a02_steps", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_dir", type=str, default="experiments/phase5_v6_reasoning/results/route_a_a0_probe_115")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.smoke:
        args.n_train, args.n_val, args.a01_decode_n, args.swap_n, args.a02_steps, args.batch_size = 24, 8, 4, 4, 4, 4

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    showcase_list = SHOWCASE_PROMPTS[:2] if args.smoke else SHOWCASE_PROMPTS

    t_start = time.time()
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    p1_bundle["tokenizer"] = CharTokenizer()
    left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

    train_turns, val_turns = load_multi_sentence_turns(args.corpus, p1_bundle["tokenizer"], args.n_train, args.n_val)
    z_map = encode_turns_p1(train_turns + val_turns, p1_bundle["encoder"], p1_bundle["tokenizer"], device)

    whitener = PureZGodWhitenerV5(d_z=1024, principal_rank=128)
    train_raw_beats = torch.stack([z_map[b] for t in train_turns for bl in t["sent_beats"] for b in bl], dim=0)
    whitener.fit(train_raw_beats, g_mean_override=left_bundle["stats"]["g_mean"], g_std_override=left_bundle["stats"]["g_std"])
    train_data = pack_turn_tensors(train_turns, z_map, whitener)
    val_data = pack_turn_tensors(val_turns, z_map, whitener)
    whitener = whitener.to(device)

    tr_mask, va_mask = train_data["beat_valid"], val_data["beat_valid"]
    val_beat_texts, val_beat_ctxs = extract_packed_beat_texts_and_ctxs(val_turns, max_sents=3, max_beats=4)
    assert len(val_beat_texts) == int(va_mask.sum().item()), "val_beat_texts alignment mismatch"

    train_beats_wht = train_data["beat_z_wht"][tr_mask]
    train_bank_wht = train_beats_wht[: (128 if args.smoke else 4096)]

    print(f"[Part A0-1] Running rank sweep on {device} (smoke={args.smoke})...", flush=True)
    a01_res, projector = run_a01_coarse_rank_probe(
        train_beats_wht, val_data["beat_z_raw"][va_mask], val_data["beat_z_wht"][va_mask],
        val_beat_texts, val_beat_ctxs, whitener, left_bundle, p1_bundle, device,
        a01_decode_n=args.a01_decode_n, swap_n=args.swap_n, seed=args.seed, smoke=args.smoke,
    )
    (out_dir / "a0_1_partial.json").write_text(json.dumps(a01_res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[Part A0-2] Running 3-arm coarse Right-Brain & Soft GS ablation...", flush=True)
    a02_res = run_a02_coarse_right_brain_and_soft_gs(
        train_data, val_data, train_bank_wht, projector, whitener, left_bundle, p1_bundle,
        showcase_list, device, steps=args.a02_steps, batch_size=args.batch_size, seed=args.seed,
    )
    report = {
        "meta": {
            "device": str(device), "smoke": bool(args.smoke), "seed": int(args.seed),
            "n_train_turns": len(train_turns), "n_val_turns": len(val_turns),
            "a01_decode_n": int(args.a01_decode_n), "swap_n": int(args.swap_n),
            "a02_steps": int(args.a02_steps), "elapsed_total_s": round(time.time() - t_start, 2),
        },
        "a0_1": a01_res, "a0_2": a02_res,
    }
    (out_dir / "route_a_a0_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report, out_dir / "route_a_a0_report.md")
    print(f"[Done] Route A0 report written to {out_dir} in {report['meta']['elapsed_total_s']}s", flush=True)
    return report


if __name__ == "__main__":
    main()
