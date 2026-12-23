"""Helpers for Route A Step A0.5: Real Trained v6 Right-Brain Coarse Calibration (#116)."""

from __future__ import annotations

import contextlib
import json
import types
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe.probe_modules import PrincipalSubspaceProjector
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import _encode_raw_z_god, _is_clean_utf8, split_sentences_bilingual
from model.phase4_v43_utf8_utils import split_into_micro_chunks_by_tokens
from model.phase5_v5_pure_zgod_right_brain_cuda import FrozenKnowledgePool, PureZGodWhitenerV5
from model.phase5_v6_reasoning_deltanet import Phase5V6ReasoningPlanner, build_clause_intact_knowledge_pool
from training.infra.bicameral_runtime_utils import non_stutter_rate, set_seed

VARIANT_NAMES: Tuple[str, ...] = ("v6_tf_mu", "v6_tf_flow", "v6_tf_fused", "v6_pred_macro_fused")


def summarize_quantiles(vals: torch.Tensor) -> Dict[str, float]:
    """MPS-safe summary statistics (mean, median, p10, p25, p75, p90) computed on CPU FP32."""
    v = vals.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if v.numel() == 0:
        return {"mean": 0.0, "median": 0.0, "p10": 0.0, "p25": 0.0, "p75": 0.0, "p90": 0.0}
    qs = torch.quantile(v, torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], dtype=torch.float32))
    return {
        "mean": round(float(v.mean().item()), 4), "median": round(float(qs[2].item()), 4),
        "p10": round(float(qs[0].item()), 4), "p25": round(float(qs[1].item()), 4),
        "p75": round(float(qs[3].item()), 4), "p90": round(float(qs[4].item()), 4),
    }


def load_clean_val_and_train_turns(
    corpus_path: str, tokenizer: Any, n_train: int = 1600, n_val: int = 240,
    max_sents: int = 3, max_beats_per_sent: int = 4,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load real train/val turns with ZERO synthetic 2-doc chaining.

    Train (`split != 'val'`) prioritizes native multi-sent then single-sent up to `n_train`.
    Val (`split == 'val'`) preserves ALL native multi-sent turns first (`is_native_multi_sent=True`),
    then real single-sent Val turns (`is_native_multi_sent=False`) up to `n_val`.
    """
    tr_multi, tr_single, va_multi, va_single = [], [], [], []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            is_val = row.get("split") == "val"
            if (not is_val) and len(tr_multi) >= n_train and len(tr_single) >= n_train:
                continue
            ctx_t, tgt_t = str(row.get("ctx_text", "")).strip(), str(row.get("target_text", "")).strip()
            if not ctx_t or not tgt_t:
                continue
            s_txts, s_beats = [], []
            for st in split_sentences_bilingual(tgt_t, max_sents=max_sents):
                bs = split_into_micro_chunks_by_tokens(st, tokenizer, 10, 12)[:max_beats_per_sent]
                if bs:
                    s_txts.append(st); s_beats.append(bs)
            if not s_beats:
                continue
            p_beats = split_into_micro_chunks_by_tokens(ctx_t, tokenizer, 10, 12)[:8] or [ctx_t[:24]]
            turn = {
                "ctx_text": row["ctx_text"], "target_text": row["target_text"],
                "domain": row.get("domain", "general"), "prompt_beats": p_beats,
                "sent_texts": s_txts, "sent_beats": s_beats, "is_native_multi_sent": len(s_beats) >= 2,
            }
            if is_val:
                (va_multi if turn["is_native_multi_sent"] else va_single).append(turn)
            elif turn["is_native_multi_sent"] and len(tr_multi) < n_train:
                tr_multi.append(turn)
            elif (not turn["is_native_multi_sent"]) and len(tr_single) < n_train:
                tr_single.append(turn)
    return (tr_multi + tr_single)[:n_train], (va_multi + va_single)[:n_val]


@torch.no_grad()
def compute_native_gt_cross_sent_macro_cos(
    val_turns: Sequence[Dict[str, Any]], z_map: Dict[str, torch.Tensor], whitener: PureZGodWhitenerV5
) -> Dict[str, Any]:
    """Compute native-only Val GT adjacent-sentence macro cosine (`raw_cos` and `wht_cos`)."""
    raw_a, raw_b, n_turns = [], [], 0
    for t in val_turns:
        if not t.get("is_native_multi_sent", False) or len(t["sent_texts"]) < 2:
            continue
        n_turns += 1
        for s in range(1, len(t["sent_texts"])):
            raw_a.append(z_map[t["sent_texts"][s - 1]].float().cpu())
            raw_b.append(z_map[t["sent_texts"][s]].float().cpu())
    if not raw_a:
        empty = summarize_quantiles(torch.zeros(0))
        return {"n_native_turns": 0, "n_pairs": 0, "raw_cos": empty, "wht_cos": empty}
    za, zb = torch.stack(raw_a, dim=0), torch.stack(raw_b, dim=0)
    dev = whitener.g_mean.device
    wa, wb = whitener.whiten(za.to(dev)).cpu(), whitener.whiten(zb.to(dev)).cpu()
    return {
        "n_native_turns": n_turns, "n_pairs": int(za.shape[0]),
        "raw_cos": summarize_quantiles(F.cosine_similarity(za, zb, dim=-1, eps=1e-6)),
        "wht_cos": summarize_quantiles(F.cosine_similarity(wa, wb, dim=-1, eps=1e-6)),
    }


@torch.no_grad()
def build_zero_mean_baseline(projector: PrincipalSubspaceProjector, whitener: PureZGodWhitenerV5, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean-condition ablation: `c_k = 0` (`mu_sub`) lifted via `whitener.to_left_brain_pair`."""
    mu = projector.mu_sub.to(device=whitener.g_mean.device, dtype=torch.float32).unsqueeze(0).expand(int(n), -1)
    z_raw, z_wht = whitener.to_left_brain_pair(mu)
    return z_raw.float(), z_wht.float()


@torch.no_grad()
def _encode_turn_gt_grids(
    sub_turns: Sequence[Dict[str, Any]], p1_bundle: Dict[str, Any], whitener: PureZGodWhitenerV5,
    device: torch.device, z_map: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    bsz, d_z = len(sub_turns), int(whitener.d_z)
    max_s, max_k = max(len(t["sent_texts"]) for t in sub_turns), max(len(bl) for t in sub_turns for bl in t["sent_beats"])
    missing = list({txt for t in sub_turns for txt in list(t["sent_texts"]) + [b for bl in t["sent_beats"] for b in bl] if z_map is None or txt not in z_map})
    loc = {txt: z for txt, z in zip(missing, _encode_raw_z_god(missing, p1_bundle["encoder"], p1_bundle["tokenizer"], 64, 64, device).cpu())} if missing else {}
    s_raw, s_val = torch.zeros(bsz, max_s, d_z), torch.zeros(bsz, max_s, dtype=torch.bool)
    b_raw, b_val = torch.zeros(bsz, max_s, max_k, d_z), torch.zeros(bsz, max_s, max_k, dtype=torch.bool)
    for b, t in enumerate(sub_turns):
        for s, st in enumerate(t["sent_texts"]):
            s_raw[b, s], s_val[b, s] = (z_map[st] if z_map and st in z_map else loc[st]).float().cpu(), True
            for k, bt in enumerate(t["sent_beats"][s]):
                b_raw[b, s, k], b_val[b, s, k] = (z_map[bt] if z_map and bt in z_map else loc[bt]).float().cpu(), True
    s_r_d, b_r_d = s_raw.to(device), b_raw.to(device)
    s_w = whitener.whiten(s_r_d.reshape(-1, d_z)).view(bsz, max_s, d_z)
    b_w = whitener.whiten(b_r_d.reshape(-1, d_z)).view(bsz, max_s, max_k, d_z)
    return {
        "s_u": F.normalize(s_w, p=2, dim=-1, eps=1e-6), "s_valid": s_val.to(device),
        "b_raw": b_r_d, "b_wht": b_w, "b_u": F.normalize(b_w, p=2, dim=-1, eps=1e-6), "b_valid": b_val.to(device),
    }


@torch.no_grad()
def _run_tf_answer_pass(
    planner: Phase5V6ReasoningPlanner, prefill: Dict[str, Any], gt: Dict[str, torch.Tensor],
    p_z_raw: torch.Tensor, p_mic_pool: Tuple[torch.Tensor, ...], u_query: torch.Tensor,
    query_excl: torch.Tensor, mic_query_excl: torch.Tensor, use_pred_macro: bool,
    flow_steps: int, num_candidates: int, seed: int,
) -> Dict[str, Any]:
    """Run one teacher-forced `<answer>` pass (Strict GT Macro or Predicted Macro)."""
    device, (bsz, max_s, max_k, d_z) = p_z_raw.device, gt["b_u"].shape
    p_mic_raw, p_mic_u, p_mic_role, p_mic_mask = p_mic_pool
    zeros_u = torch.zeros(bsz, d_z, device=device, dtype=torch.float32)
    h_ctx, u_ctx, r_prefill = prefill["h_ctx"], prefill["u_ctx"], prefill["r_prefill"]
    prompt_u, prompt_ctx_h, prompt_role, prompt_mask = prefill["prompt_u"], prefill["prompt_ctx_h"], prefill["prompt_role"], prefill["prompt_mask"]
    macro_states, micro_states = planner.macro_stream.init_state(bsz, device), [st.clone() for st in prefill["micro_states"]]
    r_prev, u_prev_macro, u_last_micro, u_prev_ans = r_prefill.clone(), zeros_u.clone(), zeros_u.clone(), zeros_u.clone()
    hist_u, hist_r, hist_m = [prompt_u], [prompt_role], [prompt_mask]
    set_seed(seed)
    rb_gen = torch.Generator(device=device).manual_seed(int(seed)) if device.type in ("cpu", "cuda") else None
    out = {k: torch.zeros(bsz, max_s, max_k, d_z, device=device) for k in ("mu_raw", "mu_wht", "fl_raw", "fl_wht", "fu_raw", "fu_wht")}
    out_pi, macro_cos_list, macro_pi_list = torch.zeros(bsz, max_s, max_k, device=device), [], []

    for s in range(max_s):
        act_s = gt["s_valid"][:, s]
        if not bool(act_s.any()):
            continue
        r_m_ctx = r_prev if planner.uses_r_prev_feedback else r_prefill
        h_mac, mac_cond, next_m_st = planner.step_macro(h_ctx, r_m_ctx, u_prev_macro, u_last_micro, s, macro_states)
        macro_states = planner._masked_state_select(act_s, next_m_st, macro_states)

        if use_pred_macro:
            m_out = planner.macro_flow_head.sample(
                mac_cond, planner.whitener, u_prev=(u_prev_macro if s > 0 else None),
                u_macro=u_ctx, steps=flow_steps, num_candidates=num_candidates, deterministic=False, generator=rb_gen,
            )
            if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
                ptr_m = planner.prompt_pointer_head(
                    q_state=h_mac, r_prompt=r_m_ctx, u_gen_prior=m_out["u_pred"], prompt_u=prompt_u,
                    prompt_role=prompt_role, prompt_mask=prompt_mask, visited_mask=query_excl,
                    level_id=2, u_anchor=(u_query if s == 0 else u_prev_macro),
                )
                u_mac_s = planner._apply_pointer_fusion_inference(ptr_m, m_out["u_pred"], prompt_beat_z_raw=p_z_raw)[0]
                macro_pi_list.append(ptr_m["pi"][act_s].detach().cpu())
            else:
                u_mac_s = m_out["u_pred"]
                macro_pi_list.append(torch.zeros(int(act_s.sum().item())))
            macro_cos_list.append(F.cosine_similarity(u_mac_s[act_s], gt["s_u"][act_s, s], dim=-1, eps=1e-6).cpu())
        else:
            u_mac_s = gt["s_u"][:, s]

        ans_vis = mic_query_excl.clone()
        for k in range(max_k):
            act_b = gt["b_valid"][:, s, k]
            if not bool(act_b.any()):
                continue
            hu = torch.cat(hist_u, dim=1) if planner.uses_hybrid_retrieval else None
            hr = torch.cat(hist_r, dim=1) if planner.uses_hybrid_retrieval else None
            hm = torch.cat(hist_m, dim=1) if planner.uses_hybrid_retrieval else None
            h_mic, mic_cond, r_pr, next_mic_st = planner.step_micro(
                phase_id=1, h_ctx=h_ctx, h_macro=h_mac, u_macro=u_mac_s, u_prev_beat=u_prev_ans,
                beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long), micro_states=micro_states,
                prompt_u=prompt_u, prompt_role=prompt_role, prompt_mask=prompt_mask,
                hist_u=hu, hist_role=hr, hist_mask=hm, prompt_ctx_h=prompt_ctx_h, r_prev_prompt=r_prev,
            )
            micro_states = planner._masked_state_select(act_b, next_mic_st, micro_states)
            r_prev = torch.where(act_b.unsqueeze(-1), r_pr, r_prev)

            u_prev_arg = u_prev_ans if ((s > 0) or (k > 0)) else None
            if not use_pred_macro:
                mu_u, _ = planner.micro_flow_head.predict_prior(mic_cond, u_prev=u_prev_arg, u_macro=u_mac_s)
                out["mu_raw"][:, s, k], out["mu_wht"][:, s, k] = planner.whitener.to_left_brain_pair(mu_u * planner.whitener.phys_radius)

            b_out = planner.micro_flow_head.sample(
                mic_cond, planner.whitener, u_prev=u_prev_arg, u_macro=u_mac_s,
                steps=flow_steps, num_candidates=num_candidates, deterministic=False, generator=rb_gen,
            )
            out["fl_raw"][:, s, k], out["fl_wht"][:, s, k] = b_out["z_raw_sphere"], b_out["z_wht_exact"]
            if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
                ptr_mic = planner.prompt_pointer_head(
                    q_state=h_mic, r_prompt=r_pr, u_gen_prior=b_out["u_pred"], prompt_u=p_mic_u,
                    prompt_role=p_mic_role, prompt_mask=p_mic_mask, visited_mask=ans_vis, level_id=1, u_anchor=u_mac_s,
                )
                _, out["fu_raw"][:, s, k], out["fu_wht"][:, s, k], _ = planner._apply_pointer_fusion_inference(ptr_mic, b_out["u_pred"], prompt_beat_z_raw=p_mic_raw)
                out_pi[:, s, k] = ptr_mic["pi"]
                if p_mic_u.size(1) > 0:
                    new_v = torch.zeros_like(ans_vis)
                    new_v.scatter_(1, ptr_mic["top1_idx"].unsqueeze(1).clamp(0, p_mic_u.size(1) - 1), (act_b & ptr_mic["has_any_eff"] & (ptr_mic["pi"] >= 0.5)).unsqueeze(1))
                    ans_vis = ans_vis | new_v
            else:
                out["fu_raw"][:, s, k], out["fu_wht"][:, s, k] = b_out["z_raw_sphere"], b_out["z_wht_exact"]

            u_gt_sk = gt["b_u"][:, s, k]
            if planner.uses_hybrid_retrieval:
                hist_u.append(u_gt_sk.unsqueeze(1)); hist_r.append(torch.full((bsz, 1), 3, device=device, dtype=torch.long)); hist_m.append(act_b.unsqueeze(1))
            u_prev_ans = torch.where(act_b.unsqueeze(-1), u_gt_sk, u_prev_ans)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_gt_sk, u_last_micro)
        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_mac_s, u_prev_macro)

    res = {k: v.cpu() for k, v in out.items()}
    res["pi"] = out_pi.cpu()
    res["macro_cos"] = torch.cat(macro_cos_list, dim=0) if macro_cos_list else torch.zeros(0)
    res["macro_pi"] = torch.cat(macro_pi_list, dim=0) if macro_pi_list else torch.zeros(0)
    return res


@torch.no_grad()
def extract_v6_teacher_forced_predictions(
    planner: Phase5V6ReasoningPlanner, val_turns: Sequence[Dict[str, Any]], p1_bundle: Dict[str, Any],
    device: torch.device, batch_size: int = 16, flow_steps: int = 8, num_candidates: int = 4,
    seed: int = 42, z_map: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Run canonical v6 (`force_zero_think=True`) teacher-forced prediction on `val_turns`."""
    planner.eval()
    enc, tok = p1_bundle["encoder"], p1_bundle["tokenizer"]
    pad_id, d_z = int(getattr(tok, "pad_token_id", 256)), int(planner.d_z)
    gt_r_rows, gt_w_rows, pm_rows = [], [], []
    pred_rows = {v: {"z_wht": [], "z_raw": []} for v in VARIANT_NAMES}
    pi_rows, pi_pm_rows, m_cos_all, m_pi_all = [], [], [], []
    beat_texts, beat_ctxs, native_flags, sent_idxs, beat_idxs = [], [], [], [], []

    for s0 in range(0, len(val_turns), batch_size):
        sub = val_turns[s0 : s0 + batch_size]
        bsz, p_txts = len(sub), [t["ctx_text"] for t in sub]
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
        p_wht = planner.whitener.whiten(p_z_raw.reshape(-1, d_z)).view(bsz, p_z_raw.size(1), d_z)
        pm_f = p_mask.float().unsqueeze(-1)
        pmean_b = ((p_wht * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp(min=1.0)).cpu()
        gt = _encode_turn_gt_grids(sub, p1_bundle, planner.whitener, device, z_map=z_map)
        p_gt = _run_tf_answer_pass(planner, prefill, gt, p_z_raw, p_mic_pool, u_query, q_excl, mic_excl, False, flow_steps, num_candidates, seed + s0)
        p_pm = _run_tf_answer_pass(planner, prefill, gt, p_z_raw, p_mic_pool, u_query, q_excl, mic_excl, True, flow_steps, num_candidates, seed + 10000 + s0)
        m_cos_all.append(p_pm["macro_cos"]); m_pi_all.append(p_pm["macro_pi"])

        gt_rc, gt_wc = gt["b_raw"].cpu(), gt["b_wht"].cpu()
        for b, t in enumerate(sub):
            pfx, is_nat = t["ctx_text"], bool(t.get("is_native_multi_sent", False))
            for s, bl in enumerate(t["sent_beats"]):
                for k, bt in enumerate(bl):
                    gt_r_rows.append(gt_rc[b, s, k]); gt_w_rows.append(gt_wc[b, s, k]); pm_rows.append(pmean_b[b])
                    for vn, pd, pk in (("v6_tf_mu", p_gt, "mu"), ("v6_tf_flow", p_gt, "fl"), ("v6_tf_fused", p_gt, "fu"), ("v6_pred_macro_fused", p_pm, "fu")):
                        pred_rows[vn]["z_raw"].append(pd[f"{pk}_raw"][b, s, k]); pred_rows[vn]["z_wht"].append(pd[f"{pk}_wht"][b, s, k])
                    pi_rows.append(p_gt["pi"][b, s, k]); pi_pm_rows.append(p_pm["pi"][b, s, k])
                    beat_texts.append(bt); beat_ctxs.append(pfx); pfx = pfx + bt
                    native_flags.append(is_nat); sent_idxs.append(s); beat_idxs.append(k)

    st = lambda xs: torch.stack(xs, dim=0) if xs else torch.zeros(0, d_z)
    return {
        "gt_z_raw": st(gt_r_rows), "gt_z_wht": st(gt_w_rows), "prompt_mean_z_wht": st(pm_rows),
        "preds": {v: {"z_wht": st(d["z_wht"]), "z_raw": st(d["z_raw"])} for v, d in pred_rows.items()},
        "ptr_pi": torch.stack(pi_rows, dim=0) if pi_rows else torch.zeros(0),
        "ptr_pi_pred_macro": torch.stack(pi_pm_rows, dim=0) if pi_pm_rows else torch.zeros(0),
        "macro_pred_wht_cos": torch.cat(m_cos_all, dim=0) if m_cos_all else torch.zeros(0),
        "macro_ptr_pi": torch.cat(m_pi_all, dim=0) if m_pi_all else torch.zeros(0),
        "beat_texts": beat_texts, "beat_ctxs": beat_ctxs,
        "is_native_multi_sent": torch.tensor(native_flags, dtype=torch.bool),
        "sent_idx": torch.tensor(sent_idxs, dtype=torch.long), "beat_idx": torch.tensor(beat_idxs, dtype=torch.long),
    }


@torch.no_grad()
def compute_subspace_error_geometry(
    pred_z_wht: torch.Tensor, gt_z_wht: torch.Tensor, prompt_mean_z_wht: torch.Tensor,
    train_bank_wht: torch.Tensor, projector: PrincipalSubspaceProjector, ks: Sequence[int] = (32, 64, 128, 256),
) -> Dict[str, Any]:
    """Compute full-1024 cosine and Principal-k error geometry (quantiles, shrinkage, bias, NN)."""
    dev = projector.mu_sub.device
    p_d, g_d = pred_z_wht.to(dev, dtype=torch.float32), gt_z_wht.to(dev, dtype=torch.float32)
    m_d, b_d = prompt_mean_z_wht.to(dev, dtype=torch.float32), train_bank_wht.to(dev, dtype=torch.float32)
    n = int(p_d.shape[0])
    full_cos = F.cosine_similarity(p_d, g_d, dim=-1, eps=1e-6) if n > 0 else torch.zeros(0)
    by_k: Dict[str, Any] = {}
    for k in ks:
        ki = int(k)
        if ki > projector.d_z:
            continue
        if n == 0:
            by_k[str(ki)] = {"k": ki, "Cos": summarize_quantiles(torch.zeros(0)), "NormRatio_mean": 0.0, "NormRatio_median": 0.0, "PromptMeanCos_Pred": 0.0, "PromptMeanCos_GT": 0.0, "PromptMeanCos_Delta": 0.0, "NN_Cos": 0.0}
            continue
        cp, cg, cm = projector.project(p_d, ki), projector.project(g_d, ki), projector.project(m_d, ki)
        cb = F.normalize(projector.project(b_d, ki), p=2, dim=-1, eps=1e-6)
        cos_k = F.cosine_similarity(cp, cg, dim=-1, eps=1e-6)
        nr = (cp.norm(p=2, dim=-1) / (cg.norm(p=2, dim=-1) + 1e-6)).cpu()
        pm_p = float(F.cosine_similarity(cp, cm, dim=-1, eps=1e-6).mean().item())
        pm_g = float(F.cosine_similarity(cg, cm, dim=-1, eps=1e-6).mean().item())
        cpu_u = F.normalize(cp, p=2, dim=-1, eps=1e-6)
        nn_m = float(torch.cat([(cpu_u[i : i + 256] @ cb.t()).max(dim=-1).values.cpu() for i in range(0, n, 256)]).mean().item()) if b_d.shape[0] > 0 else 0.0
        by_k[str(ki)] = {
            "k": ki, "Cos": summarize_quantiles(cos_k),
            "NormRatio_mean": round(float(nr.mean().item()), 4), "NormRatio_median": round(float(torch.median(nr).item()), 4),
            "PromptMeanCos_Pred": round(pm_p, 4), "PromptMeanCos_GT": round(pm_g, 4),
            "PromptMeanCos_Delta": round(pm_p - pm_g, 4), "NN_Cos": round(nn_m, 4),
        }
    return {"n_beats": n, "full_wht_cos": summarize_quantiles(full_cos), "by_k": by_k}


def _restore_attr(obj: Any, name: str, had_attr: bool, orig_attr: Any) -> None:
    if had_attr:
        obj.__dict__[name] = orig_attr
    else:
        obj.__dict__.pop(name, None)


@contextlib.contextmanager
def _projected_micro_beat_context(
    planner: Phase5V6ReasoningPlanner, projector: PrincipalSubspaceProjector, proj_k: Optional[int]
) -> Iterator[Dict[str, int]]:
    """Temporarily project emitted answer micro-beats (`level_id==1`) to Principal-k; always restores."""
    stats = {"projected_calls": 0}
    if proj_k is None:
        yield stats
        return
    ki = int(proj_k)
    if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
        last_lvl = {"id": -1}
        handle = planner.prompt_pointer_head.register_forward_pre_hook(
            lambda _m, a, kw: last_lvl.__setitem__("id", int(kw.get("level_id", a[7] if len(a) > 7 else -1))), with_kwargs=True,
        )
        had, orig, orig_b = "_apply_pointer_fusion_inference" in planner.__dict__, planner.__dict__.get("_apply_pointer_fusion_inference"), planner._apply_pointer_fusion_inference

        def _wrapped_fuse(self_p: Any, ptr_out: Dict[str, torch.Tensor], u_gen: torch.Tensor, prompt_beat_z_raw: Optional[torch.Tensor] = None):
            u_o, z_r, z_w, snap = orig_b(ptr_out, u_gen, prompt_beat_z_raw=prompt_beat_z_raw)
            if last_lvl["id"] != 1:
                return u_o, z_r, z_w, snap
            last_lvl["id"] = -1
            z_rp, z_wp, u_p = projector.truncate_and_lift(z_w, ki, self_p.whitener, use_ridge_tail=False)
            stats["projected_calls"] += 1
            return u_p.to(z_w.device), z_rp.to(z_w.device), z_wp.to(z_w.device), snap

        planner._apply_pointer_fusion_inference = types.MethodType(_wrapped_fuse, planner)  # type: ignore[method-assign]
        try:
            yield stats
        finally:
            handle.remove(); _restore_attr(planner, "_apply_pointer_fusion_inference", had, orig)
    else:
        head = planner.micro_flow_head
        had, orig, orig_s = "sample" in head.__dict__, head.__dict__.get("sample"), head.sample

        def _wrapped_sample(self_h: Any, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
            o = dict(orig_s(*args, **kwargs))
            z_rp, z_wp, u_p = projector.truncate_and_lift(o["z_wht_exact"], ki, planner.whitener, use_ridge_tail=False)
            stats["projected_calls"] += 1
            d = o["u_pred"].device
            o["z_raw_sphere"], o["z_wht_exact"], o["u_pred"] = z_rp.to(d), z_wp.to(d), u_p.to(d)
            return o

        head.sample = types.MethodType(_wrapped_sample, head)  # type: ignore[method-assign]
        try:
            yield stats
        finally:
            _restore_attr(head, "sample", had, orig)


@torch.no_grad()
def run_v6_showcase_projected_rollout(
    planner: Phase5V6ReasoningPlanner, showcase_prompts: Sequence[Dict[str, str]],
    projector: PrincipalSubspaceProjector, left_bundle: Dict[str, Any], p1_bundle: Dict[str, Any],
    device: torch.device, proj_ks: Sequence[Optional[int]] = (None, 128, 64), seed: int = 42,
    beat_stop_threshold: float = 0.50, turn_stop_threshold: float = 0.50, flow_steps: int = 8,
) -> Dict[str, Any]:
    """Run v6 canonical `rollout_reasoning_closed_loop` (`force_zero_think=True`) across `proj_ks`."""
    planner.eval()
    projector = projector.to(device)
    lb_cfg = left_bundle.get("config", {})
    num_rounds, ode_steps = int(lb_cfg.get("num_rounds", 4)), int(lb_cfg.get("ode_steps_per_round", 6))
    prompts, results = [sp["prompt"] for sp in showcase_prompts], {}

    for pk in proj_ks:
        key = "full1024" if pk is None else f"proj_k{int(pk)}"
        set_seed(seed)
        with _projected_micro_beat_context(planner, projector, pk) as hook_stats:
            roll = planner.rollout_reasoning_closed_loop(
                prompt_texts=prompts, left_brain_bundle=left_bundle, encoder=p1_bundle["encoder"],
                tokenizer=p1_bundle["tokenizer"], force_zero_think=True, max_ans_sentences=3,
                max_ans_beats_per_sent=4, max_ans_total_beats=8, beat_stop_threshold=beat_stop_threshold,
                turn_stop_threshold=turn_stop_threshold, feedback_mode="p1_reencode", k_simplex_candidates=2,
                num_rounds=num_rounds, ode_steps_per_round=ode_steps, flow_steps=flow_steps,
                max_ctx_len=96, max_active_len=192, deterministic_right_brain=False, seed=seed,
            )
        items = []
        for i, sp in enumerate(showcase_prompts):
            nat_txt, nat_beats = roll["natural_texts"][i], roll["spoken_natural_beats"][i]
            rt_v = [float(tr["rt_cos"][i].item()) for tr in roll["beat_traces"] if bool(tr["active_mask"][i].item())]
            pi_v = [float(tr["ptr_pi"][i].item()) for tr in roll["beat_traces"] if bool(tr["active_mask"][i].item())]
            items.append({
                "tag": sp["tag"], "prompt": sp["prompt"], "beats_used": len(nat_beats), "decoded_beats": nat_beats,
                "decoded_text": nat_txt, "NonStut": round(float(non_stutter_rate(nat_txt)), 4),
                "UTF8_pct": 100.0 if _is_clean_utf8(nat_txt) else 0.0,
                "mean_rt_cos": round(sum(rt_v) / max(1, len(rt_v)), 4), "mean_ptr_pi": round(sum(pi_v) / max(1, len(pi_v)), 4),
            })
        n_it = max(1, len(items))
        results[key] = {
            "proj_k": None if pk is None else int(pk), "projected_beat_calls": int(hook_stats["projected_calls"]),
            "mean_NonStut": round(sum(x["NonStut"] for x in items) / n_it, 4), "mean_beats_used": round(sum(x["beats_used"] for x in items) / n_it, 2),
            "mean_rt_cos": round(sum(x["mean_rt_cos"] for x in items) / n_it, 4), "mean_ptr_pi": round(sum(x["mean_ptr_pi"] for x in items) / n_it, 4),
            "UTF8_pct": round(sum(x["UTF8_pct"] for x in items) / n_it, 2), "items": items,
        }
    return results
