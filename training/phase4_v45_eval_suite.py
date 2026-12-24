"""Phase 4 v4.5 Bilingual Coarse-Conditioned Left-Brain 5-Gate Evaluation Suite (#120).

Evaluates the single-weight bilingual coarse Left Brain (`SimplexFlowBrocaV43`,
`max_canvas_len=40`, `whole_word_lock=True`, `en_lexicon_penalty_weight=0.15`) on:
  - Gate 1: Full `k=1024` bilingual retention (`evaluate_v45_bilingual_multibeat` with ZH/EN
            sub-metrics + 10 entity/digit samples) + clean coarse `k=128` / `k=64`.
  - Gate 2: Real v6 GTA beats (`v6_tf_fused_k128`, `v6_tf_fused_k64`, `v6_pred_macro_fused_k128`)
            + 10 side-by-side Chinese samples (+ optional Hybrid Showcase).
  - Gate 3: Anti-collapse guard (Degraded Condition-Swap on `v6_tf_fused_k128` + `zero_mean_baseline`).
  - Gate 4: English whole-word phrase gate (`en_clean_k1024`, `en_clean_k128`, `en_deg_k128`)
            with lexicon validity, Jabberwocky beat rate, and 10 side-by-side English samples.
  - Gate 5: Explicit boolean verdict gates + scannable Markdown report with Step-0 deltas.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe.probe_runner import (
    _select_sample_indices,
    build_swap_indices,
    compute_condition_swap_metrics,
)
from experiments.phase5_v6_reasoning.route_a_probe.v6_calibration_helpers import build_zero_mean_baseline
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
    SHOWCASE_PROMPTS,
    _encode_raw_z_god,
    _is_clean_utf8,
)
from model.phase4_v43_utf8_utils import (
    extract_allowlist_words,
    is_cjk_dominant,
    load_en_lexicon,
    sample_simplex_best_of_k_p1,
    score_english_lexicon_validity,
    split_into_bilingual_micro_chunks,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.infra.bicameral_runtime_utils import (
    _slice_active_ids,
    aligned_content_acc,
    char_bigram_f1,
    compute_context_entity_recall,
    compute_semantic_retrieval_metrics,
    encode_ctx_batch,
    encode_raw_char_ids,
    encode_real_active_ctx,
    encode_texts_dual_raw,
    extract_shared_context_entities,
    get_amp_context,
    non_stutter_rate,
    pack_id_sequences,
    pack_real_active_ctx_ids,
    set_seed,
    slice_cache,
)
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis, apply_calibrated_coarse_degradation
from training.phase4_v44_eval_suite import hybrid_projected_micro_beat_context

__all__ = [
    "build_live_left_bundle_v45",
    "_decode_beats_v45",
    "evaluate_v45_bilingual_multibeat",
    "evaluate_v45_five_gates",
    "format_v45_markdown_report",
]

_DIGIT_RE = re.compile(r"\d")
_ASCII_ENT_RE = re.compile(r"[A-Za-z0-9]{2,}")

_FALLBACK_EN_PROBES: Tuple[Tuple[str, str], ...] = (
    ("Explain how to build a great team.", "Clear communication builds strong trust."),
    ("Describe a calm morning walk.", "The fresh morning air felt crisp and quiet."),
    ("How does binary search work?", "It splits the sorted array in half each step."),
    ("Give advice for studying math.", "Daily practice sharpens problem solving."),
    ("Summarize the weather forecast.", "Light rain will clear before late afternoon."),
    ("Explain why backups matter.", "Regular backups protect important project files."),
    ("What makes good software design?", "Simple modular code is much easier to test."),
    ("Describe a balanced breakfast.", "Fresh fruit and warm oatmeal give steady energy."),
)


def build_live_left_bundle_v45(
    model: Any, length_predictor: Any, stats: Dict[str, torch.Tensor], args: Any
) -> Dict[str, Any]:
    """Wrap live trainable v4.5 `model` & `length_predictor` in canonical `left_bundle` format."""
    return {
        "broca": model,
        "length_predictor": length_predictor,
        "stats": stats,
        "config": {
            "num_rounds": int(getattr(args, "num_rounds", 4)),
            "ode_steps_per_round": int(getattr(args, "ode_steps_per_round", 6)),
            "warm_start_t": float(getattr(args, "warm_start_t", 0.35)),
            "max_canvas_len": int(getattr(args, "max_canvas_len", 40)),
            "canvas_margin": int(getattr(args, "canvas_margin", 4)),
            "max_ctx_len": int(getattr(args, "max_ctx_len", 96)),
            "max_active_len": int(getattr(args, "max_active_len", 192)),
            "whole_word_lock": bool(getattr(args, "whole_word_lock", True)),
            "en_lexicon_penalty_weight": float(getattr(args, "en_lexicon_penalty_weight", 0.15)),
        },
    }


@torch.no_grad()
def _decode_beats_v45(
    z_raw: torch.Tensor,
    z_wht: torch.Tensor,
    model: Any,
    length_predictor: Optional[Any],
    encoder: Any,
    tokenizer: Any,
    args: Any,
    device: torch.device,
    ctx_texts: Optional[Sequence[str]] = None,
    k_candidates: int = 2,
    batch_size: int = 16,
    seed: int = 42,
) -> List[str]:
    """Self-contained v4.5 single-beat decoder with real active-ctx pointer, whole-word lock & EN lexicon rerank."""
    pad_id = int(tokenizer.pad_token_id)
    num_rounds = int(getattr(args, "num_rounds", 4))
    ode_steps = int(getattr(args, "ode_steps_per_round", 6))
    warm_start_t = float(getattr(args, "warm_start_t", 0.35))
    max_canvas_len = int(getattr(args, "max_canvas_len", 40))
    canvas_margin = int(getattr(args, "canvas_margin", 4))
    max_ctx_len = int(getattr(args, "max_ctx_len", 96))
    max_active_len = int(getattr(args, "max_active_len", 192))
    whole_word_lock = bool(getattr(args, "whole_word_lock", True))
    en_lex_w = float(getattr(args, "en_lexicon_penalty_weight", 0.15))

    z_raw_d = z_raw.to(device=device, dtype=torch.float32)
    z_wht_d = z_wht.to(device=device, dtype=torch.float32)
    n = int(z_raw_d.shape[0])
    k_eff = max(1, int(k_candidates))
    eff_bs = max(1, int(batch_size) // k_eff)
    amp_ctx, _ = get_amp_context(device)

    out_texts: List[str] = []
    for s0 in range(0, n, eff_bs):
        s1 = min(n, s0 + eff_bs)
        bs = s1 - s0
        if ctx_texts is not None:
            sub_ctx = [str(ctx_texts[i]) if ctx_texts[i] else " " for i in range(s0, s1)]
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tokenizer, max_len=max_ctx_len, from_tail=True) for pt in sub_ctx],
                max_len=max_ctx_len,
                pad_id=pad_id,
            )
            ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
            act_ids_cpu, _ = pack_real_active_ctx_ids(sub_ctx, tokenizer, max_active_len=max_active_len)
            a_tokens, _, a_mask = encode_real_active_ctx(encoder, act_ids_cpu, pad_id, device)
            a_ids = _slice_active_ids(act_ids_cpu, a_mask, pad_id, device)
            len_pred = length_predictor
            allow_texts: Optional[List[str]] = sub_ctx
        else:
            ctx_tokens = ctx_mask = a_tokens = a_ids = a_mask = allow_texts = len_pred = None

        with amp_ctx:
            res = sample_simplex_best_of_k_p1(
                model=model,
                length_predictor=len_pred,
                encoder=encoder,
                tokenizer=tokenizer,
                z_chunk_raw=z_raw_d[s0:s1],
                z_chunk_wht=z_wht_d[s0:s1],
                has_macro=torch.zeros(bs, device=device, dtype=torch.float32),
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                a_tokens=a_tokens,
                a_ids=a_ids,
                a_mask=a_mask,
                k_candidates=k_eff,
                num_rounds=num_rounds,
                ode_steps_per_round=ode_steps,
                warm_start_t=warm_start_t,
                revision_enabled=True,
                use_utf8_viterbi=True,
                canvas_margin=canvas_margin,
                max_canvas_len=max_canvas_len,
                pad_token_id=pad_id,
                seed=int(seed) + s0,
                whole_word_lock=whole_word_lock,
                en_lexicon_penalty_weight=en_lex_w,
                context_allowlist_texts=allow_texts,
            )
        out_texts.extend(res["gen_texts"])
    return out_texts


@torch.no_grad()
def _eval_beat_condition_v45(
    c_raw: torch.Tensor,
    c_wht: torch.Tensor,
    gt_raw: torch.Tensor,
    gt_wht: torch.Tensor,
    gt_texts: Sequence[str],
    ctx_texts: Sequence[str],
    model: Any,
    length_predictor: Any,
    encoder: Any,
    tokenizer: Any,
    args: Any,
    device: torch.device,
    k_candidates: int,
    seed: int,
) -> Tuple[Dict[str, Any], List[str]]:
    """Decode one beat-level condition with `_decode_beats_v45` and compute bilingual & lexicon metrics."""
    dec_n = len(gt_texts)
    c_raw_d = c_raw.to(device, torch.float32)
    c_wht_d = c_wht.to(device, torch.float32)
    max_enc_len = max(64, int(getattr(args, "max_canvas_len", 40)))
    gen_texts = _decode_beats_v45(
        c_raw_d, c_wht_d, model, length_predictor, encoder, tokenizer, args, device,
        ctx_texts=ctx_texts, k_candidates=k_candidates, batch_size=max(8, min(32, int(getattr(args, "batch_size", 32)))),
        seed=seed,
    )
    reenc = _encode_raw_z_god(gen_texts, encoder, tokenizer, max_len=max_enc_len, batch_size=32, device=device)
    raw_cos = float(F.cosine_similarity(c_raw_d, gt_raw, dim=-1, eps=1e-6).mean().item())
    wht_cos = float(F.cosine_similarity(c_wht_d, gt_wht, dim=-1, eps=1e-6).mean().item())
    rt_cos = float(F.cosine_similarity(reenc, gt_raw, dim=-1, eps=1e-6).mean().item())
    cond_rt = float(F.cosine_similarity(reenc, c_raw_d, dim=-1, eps=1e-6).mean().item())
    sim = F.normalize(reenc, p=2, dim=-1, eps=1e-8) @ F.normalize(gt_raw, p=2, dim=-1, eps=1e-8).t()
    sem_r1 = float((sim.argmax(dim=-1) == torch.arange(dec_n, device=device)).float().mean().item())

    lex = load_en_lexicon()
    bf1_sum = cacc_sum = len_mae_sum = nst_sum = inv_ratio_sum = 0.0
    utf8_ok = jab_beats = 0
    for g, gt, ctx in zip(gen_texts, gt_texts, ctx_texts):
        g_ids = tokenizer.encode(g, add_special_tokens=False)
        gt_ids = tokenizer.encode(gt, add_special_tokens=False)
        bf1_sum += char_bigram_f1(g, gt)
        cacc_sum += aligned_content_acc(g_ids, gt_ids, tokenizer)
        len_mae_sum += abs(len(g_ids) - len(gt_ids))
        nst_sum += non_stutter_rate(g)
        utf8_ok += int(_is_clean_utf8(g))
        allow = extract_allowlist_words([ctx]) if ctx else frozenset()
        inv_r, n_inv, _ = score_english_lexicon_validity(g, allowlist=allow, lexicon=lex)
        inv_ratio_sum += inv_r
        if n_inv > 0:
            jab_beats += 1

    denom = max(1, dec_n)
    en_valid_pct = 100.0 * (1.0 - inv_ratio_sum / denom)
    return {
        "raw_cos_vs_gt": round(raw_cos, 4),
        "wht_cos_vs_gt": round(wht_cos, 4),
        "RT_cos": round(rt_cos, 4),
        "Cond_RT_cos": round(cond_rt, 4),
        "Val_Sem_R1": round(sem_r1, 4),
        "BigramF1": round(bf1_sum / denom, 4),
        "CharAcc": round(cacc_sum / denom, 4),
        "LenMAE": round(len_mae_sum / denom, 3),
        "EnValidWord_pct": round(en_valid_pct, 2),
        "Jabberwocky_beats_pct": round(100.0 * jab_beats / denom, 2),
        "NonStut": round(nst_sum / denom, 4),
        "UTF8_pct": round(100.0 * utf8_ok / denom, 2),
    }, gen_texts


def _summarize_bilingual_subset(
    indices: Sequence[int],
    gen_texts: Sequence[str],
    gt_texts: Sequence[str],
    ctx_texts: Sequence[str],
    hat_z: torch.Tensor,
    gt_z_god: torch.Tensor,
    stats: Dict[str, torch.Tensor],
    tokenizer: Any,
    max_target_len: int,
    lex: Any,
) -> Dict[str, Any]:
    """Compute Gate-1 bilingual metrics on an arbitrary index slice without re-encoding."""
    n = len(indices)
    if n == 0:
        return {
            "n_items": 0, "RT_cos": 0.0, "RT_cos_wht": 0.0, "SemR@1": 0.0,
            "CharAcc": 0.0, "BigramF1": 0.0, "EntityRecall": 0.0,
            "LenMAE": 0.0, "NonStut": 1.0, "UTF8_pct": 100.0, "EnValidWord_pct": 100.0,
        }
    idx_t = torch.tensor(list(indices), dtype=torch.long)
    sub_gen = [gen_texts[i] for i in indices]
    sub_gt = [gt_texts[i] for i in indices]
    sub_ctx = [ctx_texts[i] for i in indices]

    cacc_sum = bf1_sum = len_mae_sum = nst_sum = inv_r_sum = 0.0
    utf8_ok = 0
    for g, t, c in zip(sub_gen, sub_gt, sub_ctx):
        g_ids = tokenizer.encode(g, add_special_tokens=False)
        t_ids = tokenizer.encode(t, add_special_tokens=False)[:max_target_len]
        cacc_sum += aligned_content_acc(g_ids, t_ids, tokenizer)
        bf1_sum += char_bigram_f1(g, t)
        len_mae_sum += abs(len(g_ids) - len(t_ids))
        nst_sum += non_stutter_rate(g)
        utf8_ok += int(_is_clean_utf8(g))
        allow = extract_allowlist_words([c]) if c else frozenset()
        inv_r_sum += score_english_lexicon_validity(g, allowlist=allow, lexicon=lex)[0]

    sem_m = compute_semantic_retrieval_metrics(hat_z[idx_t], gt_z_god[idx_t], stats=stats)
    ent_m = compute_context_entity_recall(sub_gen, sub_gt, sub_ctx)
    return {
        "n_items": int(n),
        "RT_cos": round(float(sem_m["rt_zgod_cos_raw"]), 4),
        "RT_cos_wht": round(float(sem_m["rt_zgod_cos_wht"]), 4),
        "SemR@1": round(float(sem_m["sem_r1"]), 4),
        "CharAcc": round(cacc_sum / n, 4),
        "BigramF1": round(bf1_sum / n, 4),
        "EntityRecall": round(float(ent_m["entity_recall"]), 4),
        "LenMAE": round(len_mae_sum / n, 3),
        "NonStut": round(nst_sum / n, 4),
        "UTF8_pct": round(100.0 * utf8_ok / n, 2),
        "EnValidWord_pct": round(100.0 * (1.0 - inv_r_sum / n), 2),
    }


def _select_entity_digit_indices(
    gt_texts: Sequence[str], ctx_texts: Sequence[str], max_n: int = 10
) -> List[int]:
    """Prioritize Val turns with digits & shared context entities for k=1024 inspection."""
    t1: List[int] = []
    t2: List[int] = []
    t3: List[int] = []
    for i, (gt, ctx) in enumerate(zip(gt_texts, ctx_texts)):
        has_dig = bool(_DIGIT_RE.search(gt))
        has_ent = bool(extract_shared_context_entities(ctx, gt))
        has_ascii = bool(_ASCII_ENT_RE.search(gt))
        if has_dig and has_ent:
            t1.append(i)
        elif has_dig or has_ent or has_ascii:
            t2.append(i)
        else:
            t3.append(i)
    return (t1 + t2 + t3)[: min(max_n, len(gt_texts))]


@torch.no_grad()
def evaluate_v45_bilingual_multibeat(
    model: Any,
    length_predictor: Any,
    encoder: Any,
    tokenizer: Any,
    cache: Dict[str, Any],
    stats: Dict[str, torch.Tensor],
    target_zh_tokens: int = 10,
    max_zh_tokens: int = 12,
    target_en_tokens: int = 28,
    max_en_tokens: int = 36,
    max_canvas_len: int = 40,
    canvas_margin: int = 4,
    max_target_len: int = 120,
    max_ctx_len: int = 96,
    max_active_len: int = 192,
    batch_size: int = 64,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    warm_start_t: float = 0.35,
    device: torch.device = torch.device("cpu"),
    k_candidates: int = 4,
    whole_word_lock: bool = True,
    en_lexicon_penalty_weight: float = 0.15,
    use_utf8_viterbi: bool = True,
    revision_enabled: bool = True,
    use_macro: bool = True,
    use_true_len: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate bilingual Val turns at full `k=1024` with `split_into_bilingual_micro_chunks` & ZH/EN breakdown."""
    model.eval()
    length_predictor.eval()
    pad_id = int(tokenizer.pad_token_id)
    target_texts: List[str] = list(cache["target_texts"])
    ctx_texts: List[str] = list(cache["ctx_texts"])
    n = len(target_texts)

    item_chunks: List[List[str]] = []
    flat_chunks: List[str] = []
    flat_map: List[List[int]] = []
    for t_txt in target_texts:
        cks = split_into_bilingual_micro_chunks(
            t_txt,
            tokenizer,
            target_zh_tokens=target_zh_tokens,
            max_zh_tokens=max_zh_tokens,
            target_en_tokens=target_en_tokens,
            max_en_tokens=max_en_tokens,
        )
        if not cks:
            cks = [t_txt[:max_en_tokens] or " "]
        item_chunks.append(cks)
        flat_map.append(list(range(len(flat_chunks), len(flat_chunks) + len(cks))))
        flat_chunks.extend(cks)

    nf = len(flat_chunks)
    flat_ids, flat_lens = pack_id_sequences(
        [encode_raw_char_ids(ck, tokenizer, max_len=max_en_tokens, from_tail=False) for ck in flat_chunks],
        max_len=max_en_tokens,
        pad_id=pad_id,
    )
    flat_z = torch.zeros((nf, encoder.z_dim), dtype=torch.float32)
    amp_ctx, _ = get_amp_context(device)
    enc_bs = max(1, int(batch_size))
    for s in range(0, nf, enc_bs):
        e = min(s + enc_bs, nf)
        b_ids = flat_ids[s:e].to(device)
        b_mask = (b_ids != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=False)
        flat_z[s:e] = out["z_god"].float().cpu()

    macro_z_all = cache["target_z_god"].float()
    active_ctx_ids, _ = pack_real_active_ctx_ids(ctx_texts, tokenizer, max_active_len=max_active_len)
    g_mean = stats["g_mean"].to(device)
    g_std = stats["g_std"].to(device)

    max_m = max((len(cks) for cks in item_chunks), default=0)
    spoken: List[List[str]] = [[] for _ in range(n)]
    p_copy_wsum = 0.0
    utf8_repairs = 0
    beat_cnt = 0
    k_eff = max(1, int(k_candidates))
    eff_bs = max(1, int(batch_size) // k_eff)

    for k in range(max_m):
        active = [i for i in range(n) if len(item_chunks[i]) > k]
        for s in range(0, len(active), eff_bs):
            b_items = active[s : s + eff_bs]
            f_idx = torch.tensor([flat_map[i][k] for i in b_items], dtype=torch.long)
            z_ck_raw = flat_z[f_idx].to(device)
            z_ck_wht = (z_ck_raw - g_mean) / g_std
            z_mc_wht = (macro_z_all[b_items].to(device) - g_mean) / g_std
            has_m = torch.full((len(b_items),), 1.0 if use_macro else 0.0, device=device)
            b_idx_t = torch.full((len(b_items),), min(k, 15), dtype=torch.long, device=device)

            pfx_texts = [ctx_texts[i] + "".join(spoken[i]) for i in b_items]
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tokenizer, max_len=max_ctx_len, from_tail=True) for pt in pfx_texts],
                max_len=max_ctx_len,
                pad_id=pad_id,
            )
            ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
            b_act_ids = active_ctx_ids[b_items]
            a_tokens, _, a_mask = encode_real_active_ctx(encoder, b_act_ids, pad_id, device)
            a_ids = _slice_active_ids(b_act_ids, a_mask, pad_id, device)
            t_len = flat_lens[f_idx].to(device) if use_true_len else None

            with amp_ctx:
                out = sample_simplex_best_of_k_p1(
                    model=model,
                    length_predictor=length_predictor,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    z_chunk_raw=z_ck_raw,
                    z_chunk_wht=z_ck_wht,
                    z_macro_wht=z_mc_wht,
                    has_macro=has_m,
                    beat_idx=b_idx_t,
                    ctx_tokens=ctx_tokens,
                    ctx_mask=ctx_mask,
                    a_tokens=a_tokens,
                    a_ids=a_ids,
                    a_mask=a_mask,
                    k_candidates=k_eff,
                    num_rounds=num_rounds,
                    ode_steps_per_round=ode_steps_per_round,
                    warm_start_t=warm_start_t,
                    revision_enabled=revision_enabled,
                    use_utf8_viterbi=use_utf8_viterbi,
                    use_true_len=use_true_len,
                    true_len=t_len,
                    canvas_margin=canvas_margin,
                    max_canvas_len=max_canvas_len,
                    pad_token_id=pad_id,
                    seed=int(seed) + k * 10007 + s,
                    whole_word_lock=bool(whole_word_lock),
                    en_lexicon_penalty_weight=float(en_lexicon_penalty_weight),
                    context_allowlist_texts=[ctx_texts[i] for i in b_items],
                )
            p_copy_wsum += float(out.get("mean_p_copy", 0.0)) * len(b_items)
            utf8_repairs += int(out.get("n_utf8_repairs", 0))
            beat_cnt += len(b_items)
            for i, hat_ck in zip(b_items, out["gen_texts"]):
                spoken[i].append(hat_ck)

    gen_texts = ["".join(sc) for sc in spoken]
    _, _, _, hat_z = encode_texts_dual_raw(
        gen_texts, encoder, tokenizer, max_target_len, enc_bs, device
    )
    lex = load_en_lexicon()
    all_idx = list(range(n))
    zh_idx = [i for i, t in enumerate(target_texts) if is_cjk_dominant(t)]
    en_idx = [i for i, t in enumerate(target_texts) if not is_cjk_dominant(t)]

    overall = _summarize_bilingual_subset(
        all_idx, gen_texts, target_texts, ctx_texts, hat_z, macro_z_all, stats, tokenizer, max_target_len, lex
    )
    zh_sub = _summarize_bilingual_subset(
        zh_idx, gen_texts, target_texts, ctx_texts, hat_z, macro_z_all, stats, tokenizer, max_target_len, lex
    )
    en_sub = _summarize_bilingual_subset(
        en_idx, gen_texts, target_texts, ctx_texts, hat_z, macro_z_all, stats, tokenizer, max_target_len, lex
    )

    samples: List[Dict[str, Any]] = []
    for i in _select_entity_digit_indices(target_texts, ctx_texts, max_n=10):
        gt_i, gen_i, ctx_i = target_texts[i], gen_texts[i], ctx_texts[i]
        cacc_i = aligned_content_acc(
            tokenizer.encode(gen_i, add_special_tokens=False),
            tokenizer.encode(gt_i, add_special_tokens=False)[:max_target_len],
            tokenizer,
        )
        samples.append({
            "idx": int(i),
            "lang": "zh" if is_cjk_dominant(gt_i) else "en",
            "GT": gt_i,
            "Pred_k1024": gen_i,
            "CharAcc": round(float(cacc_i), 3),
            "entities": extract_shared_context_entities(ctx_i, gt_i)[:5],
        })

    return {
        **overall,
        "k_candidates": int(k_eff),
        "mean_p_copy": round(p_copy_wsum / float(max(beat_cnt, 1)), 4),
        "n_utf8_repairs": int(utf8_repairs),
        "mean_beats": round(float(nf) / float(max(n, 1)), 2),
        "zh_sub": zh_sub,
        "en_sub": en_sub,
        "samples": samples,
    }


def _build_en_val_beats(
    val_recs: Sequence[dict],
    tokenizer: Any,
    eval_en_n: int,
    target_zh_tokens: int = 10,
    max_zh_tokens: int = 12,
    target_en_tokens: int = 28,
    max_en_tokens: int = 36,
    max_target_len: int = 120,
) -> Tuple[List[str], List[str], bool]:
    """Extract up to `eval_en_n` real English phrase beats (28-36 chars) from Val with deterministic fallback."""
    long_pairs: List[Tuple[str, str]] = []
    short_pairs: List[Tuple[str, str]] = []

    for rec in val_recs:
        tgt = str(rec.get("target_text", "") or "")
        if not tgt or is_cjk_dominant(tgt):
            continue
        ctx = str(rec.get("ctx_text", "") or "")
        chunks = split_into_bilingual_micro_chunks(
            tgt[:max_target_len],
            tokenizer,
            target_zh_tokens=target_zh_tokens,
            max_zh_tokens=max_zh_tokens,
            target_en_tokens=target_en_tokens,
            max_en_tokens=max_en_tokens,
        )
        spoken = ""
        for ck in chunks:
            ck_strip = ck.strip()
            if ck_strip and not is_cjk_dominant(ck_strip):
                pair = (ctx + spoken, ck)
                tok_len = len(tokenizer.encode(ck, add_special_tokens=False))
                if tok_len >= 8:
                    long_pairs.append(pair)
                else:
                    short_pairs.append(pair)
            spoken += ck
        if len(long_pairs) >= int(eval_en_n):
            break

    picked = (long_pairs + short_pairs)[: int(eval_en_n)]
    if picked:
        return [p[1] for p in picked], [p[0] for p in picked], False

    fb = list(_FALLBACK_EN_PROBES[: max(1, int(eval_en_n))])
    return [p[1] for p in fb], [p[0] for p in fb], True


def _select_en_sample_indices(texts: Sequence[str], max_n: int = 10) -> List[int]:
    long_idx = [i for i, t in enumerate(texts) if len(t.strip()) >= 18]
    rest_idx = [i for i in range(len(texts)) if i not in set(long_idx)]
    return (long_idx + rest_idx)[: min(max_n, len(texts))]


@torch.no_grad()
def _run_hybrid_showcase_v45(
    v6_planner: Any,
    basis: PrincipalSubspaceBasis,
    left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    args: Any,
    device: torch.device,
    k_candidates: int,
) -> Dict[str, Any]:
    """Optional closed-loop v6 showcase with hybrid (`pi>=0.5 -> k=1024`, `pi<0.5 -> k=128`) routing."""
    is_smoke = bool(getattr(args, "smoke", False))
    seed = int(getattr(args, "seed", 42))
    prompts_spec = SHOWCASE_PROMPTS[:2] if is_smoke else SHOWCASE_PROMPTS
    set_seed(seed)
    v6_planner.eval()
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx, hybrid_projected_micro_beat_context(v6_planner, basis, proj_k=128, pi_threshold=0.5) as hst:
        roll = v6_planner.rollout_reasoning_closed_loop(
            prompt_texts=[sp["prompt"] for sp in prompts_spec],
            left_brain_bundle=left_bundle,
            encoder=p1_bundle["encoder"],
            tokenizer=p1_bundle["tokenizer"],
            force_zero_think=True,
            max_ans_sentences=3,
            max_ans_beats_per_sent=4,
            max_ans_total_beats=8,
            beat_stop_threshold=0.50,
            turn_stop_threshold=0.50,
            feedback_mode="p1_reencode",
            k_simplex_candidates=k_candidates,
            num_rounds=int(getattr(args, "num_rounds", 4)),
            ode_steps_per_round=int(getattr(args, "ode_steps_per_round", 6)),
            flow_steps=(2 if is_smoke else 8),
            max_ctx_len=int(getattr(args, "max_ctx_len", 96)),
            max_active_len=int(getattr(args, "max_active_len", 192)),
            deterministic_right_brain=False,
            seed=seed,
        )
    items: List[Dict[str, Any]] = []
    for i, sp in enumerate(prompts_spec):
        nat_txt = roll["natural_texts"][i]
        nat_beats = roll["spoken_natural_beats"][i]
        rt_v = [float(tr["rt_cos"][i].item()) for tr in roll["beat_traces"] if bool(tr["active_mask"][i].item())]
        pi_v = [float(tr["ptr_pi"][i].item()) for tr in roll["beat_traces"] if bool(tr["active_mask"][i].item())]
        items.append({
            "tag": sp["tag"],
            "prompt": sp["prompt"],
            "beats_used": len(nat_beats),
            "decoded_beats": nat_beats,
            "decoded_text": nat_txt,
            "NonStut": round(float(non_stutter_rate(nat_txt)), 4),
            "UTF8_pct": 100.0 if _is_clean_utf8(nat_txt) else 0.0,
            "mean_rt_cos": round(sum(rt_v) / max(1, len(rt_v)), 4),
            "mean_ptr_pi": round(sum(pi_v) / max(1, len(pi_v)), 4),
        })
    n_it = max(1, len(items))
    return {
        "n_projected": int(hst["n_projected"]),
        "n_full1024_copied": int(hst["n_full1024_copied"]),
        "mean_NonStut": round(sum(x["NonStut"] for x in items) / n_it, 4),
        "UTF8_pct": round(sum(x["UTF8_pct"] for x in items) / n_it, 2),
        "mean_rt_cos": round(sum(x["mean_rt_cos"] for x in items) / n_it, 4),
        "mean_ptr_pi": round(sum(x["mean_ptr_pi"] for x in items) / n_it, 4),
        "mean_beats_used": round(sum(x["beats_used"] for x in items) / n_it, 2),
        "items": items,
    }


def _compute_verdict_gates_v45(
    gate1: Dict[str, Any],
    gate2: Dict[str, Any],
    gate3: Dict[str, Any],
    gate4: Dict[str, Any],
    step0_ref: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute explicit 5-Gate boolean verdicts + Step-0 deltas."""
    k1024 = gate1["k1024_bilingual_retention"]
    c128 = gate1["clean_k128"]
    c64 = gate1["clean_k64"]

    g1_1024 = bool(
        k1024["RT_cos"] >= 0.96
        and k1024["SemR@1"] >= 0.96
        and k1024["CharAcc"] >= 0.65
        and k1024["EntityRecall"] >= 0.72
        and k1024["LenMAE"] <= 0.65
        and k1024["NonStut"] >= 0.99
    )
    g1_128 = bool(c128["RT_cos"] >= 0.88 and c128["Val_Sem_R1"] >= 0.94)
    g1_64 = bool(c64["RT_cos"] >= 0.80 and c64["Val_Sem_R1"] >= 0.88)

    vgr = gate2["val_gta_real"]
    cur_gta = vgr["v6_tf_fused_k128"]
    g2_gta = bool(cur_gta["RT_cos"] >= 0.68 and cur_gta["Val_Sem_R1"] >= 0.54)

    sw = gate3["degraded_swap_k128"]
    zm = gate3["zero_mean_baseline"]
    g3_anti = bool(
        sw["Swap_WinRate_pct"] >= 85.0
        and sw["CondSwapWin_pct"] >= 95.0
        and zm["Val_Sem_R1"] <= 0.10
    )

    en1024 = gate4["en_clean_k1024"]
    en128 = gate4["en_clean_k128"]
    en_deg = gate4["en_deg_k128"]
    g4_en = bool(
        en1024["EnValidWord_pct"] >= 90.0
        and en128["EnValidWord_pct"] >= 88.0
        and en128["RT_cos"] >= 0.85
    )

    fluency: List[Tuple[float, float]] = [
        (k1024["NonStut"], k1024["UTF8_pct"]),
        (c128["NonStut"], c128["UTF8_pct"]),
        (c64["NonStut"], c64["UTF8_pct"]),
        (vgr["v6_tf_fused_k128"]["NonStut"], vgr["v6_tf_fused_k128"]["UTF8_pct"]),
        (vgr["v6_tf_fused_k64"]["NonStut"], vgr["v6_tf_fused_k64"]["UTF8_pct"]),
        (vgr["v6_pred_macro_fused_k128"]["NonStut"], vgr["v6_pred_macro_fused_k128"]["UTF8_pct"]),
        (en1024["NonStut"], en1024["UTF8_pct"]),
        (en128["NonStut"], en128["UTF8_pct"]),
        (en_deg["NonStut"], en_deg["UTF8_pct"]),
    ]
    if gate2.get("hybrid_showcase") is not None:
        fluency.append((gate2["hybrid_showcase"]["mean_NonStut"], gate2["hybrid_showcase"]["UTF8_pct"]))
    min_nst = round(min(x[0] for x in fluency), 4)
    min_utf8 = round(min(x[1] for x in fluency), 2)
    g5_flu = bool(min_nst >= 0.99 and min_utf8 >= 100.0 - 1e-6)

    has_ref = step0_ref is not None and "gate1" in step0_ref and "gate2" in step0_ref and "gate4" in step0_ref
    if has_ref:
        ref_k10 = step0_ref["gate1"]["k1024_bilingual_retention"]
        ref_gta = step0_ref["gate2"]["val_gta_real"]["v6_tf_fused_k128"]
        ref_en128 = step0_ref["gate4"]["en_clean_k128"]
        d_k10_ca = round(float(k1024["CharAcc"]) - float(ref_k10["CharAcc"]), 4)
        d_k10_ent = round(float(k1024["EntityRecall"]) - float(ref_k10["EntityRecall"]), 4)
        d_gta_r1 = round(float(cur_gta["Val_Sem_R1"]) - float(ref_gta["Val_Sem_R1"]), 4)
        d_gta_rt = round(float(cur_gta["RT_cos"]) - float(ref_gta["RT_cos"]), 4)
        d_en128_val = round(float(en128["EnValidWord_pct"]) - float(ref_en128["EnValidWord_pct"]), 2)
        d_en128_rt = round(float(en128["RT_cos"]) - float(ref_en128["RT_cos"]), 4)
    else:
        d_k10_ca = d_k10_ent = d_gta_r1 = d_gta_rt = d_en128_val = d_en128_rt = 0.0

    return {
        "gate1_k1024_retain": g1_1024,
        "gate1_clean_k128": g1_128,
        "gate1_clean_k64": g1_64,
        "gate2_gta_retain": g2_gta,
        "gate3_anti_collapse": g3_anti,
        "gate4_en_whole_word": g4_en,
        "gate5_fluency_guard": g5_flu,
        "all_gates_passed": bool(g1_1024 and g1_128 and g1_64 and g2_gta and g3_anti and g4_en and g5_flu),
        "has_step0_ref": bool(has_ref),
        "delta_k1024_char_acc": d_k10_ca,
        "delta_k1024_entity_recall": d_k10_ent,
        "delta_gta128_sem_r1": d_gta_r1,
        "delta_gta128_rt_cos": d_gta_rt,
        "delta_en128_valid_pct": d_en128_val,
        "delta_en128_rt_cos": d_en128_rt,
        "min_non_stut": min_nst,
        "min_utf8_pct": min_utf8,
    }


@torch.no_grad()
def evaluate_v45_five_gates(
    model: Any,
    length_predictor: Any,
    encoder: Any,
    tokenizer: Any,
    basis: PrincipalSubspaceBasis,
    whitener: PureZGodWhitenerV5,
    stats: Dict[str, torch.Tensor],
    val_cache: Dict[str, Any],
    val_gta_pack: Dict[str, Any],
    val_recs: Sequence[dict],
    args: Any,
    device: torch.device,
    v6_planner: Optional[Any] = None,
    step: int = 0,
    step0_ref: Optional[Dict[str, Any]] = None,
    val_n: Optional[int] = None,
) -> Dict[str, Any]:
    """Run complete 5-Gate Bilingual Scorecard evaluation on live Phase 4 v4.5 Left Brain."""
    t0 = time.perf_counter()
    model.eval()
    length_predictor.eval()

    eff_val_n = int(getattr(args, "eval_val_n", 200)) if val_n is None else int(val_n)
    k_rerank = max(1, int(getattr(args, "k_rerank", 4)))
    k_beat = min(2, k_rerank)
    seed = int(getattr(args, "seed", 42))
    target_zh = int(getattr(args, "target_zh_tokens", 10))
    max_zh = int(getattr(args, "max_zh_tokens", 12))
    target_en = int(getattr(args, "target_en_tokens", 28))
    max_en = int(getattr(args, "max_en_tokens", 36))
    max_canvas_len = int(getattr(args, "max_canvas_len", 40))
    canvas_margin = int(getattr(args, "canvas_margin", 4))
    max_target_len = int(getattr(args, "max_target_len", 120))
    max_ctx_len = int(getattr(args, "max_ctx_len", 96))
    max_active_len = int(getattr(args, "max_active_len", 192))

    # Gate 1a: Full k=1024 bilingual multi-beat retention
    sub_cache = slice_cache(val_cache, eff_val_n)
    k1024_bilingual = evaluate_v45_bilingual_multibeat(
        model=model,
        length_predictor=length_predictor,
        encoder=encoder,
        tokenizer=tokenizer,
        cache=sub_cache,
        stats=stats,
        target_zh_tokens=target_zh,
        max_zh_tokens=max_zh,
        target_en_tokens=target_en,
        max_en_tokens=max_en,
        max_canvas_len=max_canvas_len,
        canvas_margin=canvas_margin,
        max_target_len=max_target_len,
        max_ctx_len=max_ctx_len,
        max_active_len=max_active_len,
        batch_size=max(1, int(getattr(args, "batch_size", 64))),
        num_rounds=int(getattr(args, "num_rounds", 4)),
        ode_steps_per_round=int(getattr(args, "ode_steps_per_round", 6)),
        warm_start_t=float(getattr(args, "warm_start_t", 0.35)),
        device=device,
        k_candidates=k_rerank,
        whole_word_lock=bool(getattr(args, "whole_word_lock", True)),
        en_lexicon_penalty_weight=float(getattr(args, "en_lexicon_penalty_weight", 0.15)),
        use_utf8_viterbi=True,
        revision_enabled=True,
        use_macro=True,
        use_true_len=False,
        seed=seed,
    )

    # Gate 1b + Gate 2 + Gate 3 on val_gta_eval_pack.pt (apples-to-apples vs #118)
    dec_n = min(int(getattr(args, "eval_gta_n", 128)), len(val_gta_pack["beat_texts"]))
    sw_n = min(int(getattr(args, "swap_n", 64)), dec_n)
    k128 = min(128, int(basis.d_z))
    k64 = min(64, int(basis.d_z))
    gt_raw = val_gta_pack["gt_z_raw"][:dec_n].to(device, torch.float32)
    gt_wht = val_gta_pack["gt_z_wht"][:dec_n].to(device, torch.float32)
    v6_tf_wht = val_gta_pack["v6_tf_fused_z_wht"][:dec_n].to(device, torch.float32)
    v6_pm_wht = val_gta_pack["v6_pred_macro_fused_z_wht"][:dec_n].to(device, torch.float32)
    gt_texts = list(val_gta_pack["beat_texts"][:dec_n])
    ctx_texts = list(val_gta_pack["beat_ctxs"][:dec_n])

    def _ev_gta(cr: torch.Tensor, cw: torch.Tensor) -> Tuple[Dict[str, Any], List[str]]:
        return _eval_beat_condition_v45(
            cr, cw, gt_raw, gt_wht, gt_texts, ctx_texts, model, length_predictor,
            encoder, tokenizer, args, device, k_beat, seed,
        )

    clean_k128, gen_gt_k128 = _ev_gta(*basis.truncate_and_lift(gt_wht, k128, whitener)[:2])
    clean_k64, _ = _ev_gta(*basis.truncate_and_lift(gt_wht, k64, whitener)[:2])
    gate1 = {
        "k1024_bilingual_retention": k1024_bilingual,
        "clean_k128": clean_k128,
        "clean_k64": clean_k64,
    }

    tf128_r, tf128_w, _ = basis.truncate_and_lift(v6_tf_wht, k128, whitener)
    m_tf128, gen_tf128 = _ev_gta(tf128_r, tf128_w)
    m_tf64, gen_tf64 = _ev_gta(*basis.truncate_and_lift(v6_tf_wht, k64, whitener)[:2])
    m_pm128, _ = _ev_gta(*basis.truncate_and_lift(v6_pm_wht, k128, whitener)[:2])

    swap_idx = build_swap_indices(sw_n).to(device)
    max_enc_len = max(64, max_canvas_len)
    swap_gen = _decode_beats_v45(
        tf128_r[:sw_n][swap_idx], tf128_w[:sw_n][swap_idx], model, length_predictor,
        encoder, tokenizer, args, device, ctx_texts=ctx_texts[:sw_n], k_candidates=k_beat, seed=seed + 1000,
    )
    swap_reenc = _encode_raw_z_god(swap_gen, encoder, tokenizer, max_len=max_enc_len, batch_size=32, device=device)
    swap_gt_m = compute_condition_swap_metrics(swap_reenc, gt_raw[:sw_n], gt_raw[:sw_n][swap_idx])
    swap_cond_m = compute_condition_swap_metrics(swap_reenc, tf128_r[:sw_n], tf128_r[:sw_n][swap_idx])
    degraded_swap_k128 = {
        **swap_gt_m,
        "CondSwap_Delta": swap_cond_m["Swap_Delta"],
        "CondSwapWin_pct": swap_cond_m["Swap_WinRate_pct"],
    }

    zm_r, zm_w = build_zero_mean_baseline(basis, whitener, dec_n)
    m_zm, gen_zm = _ev_gta(zm_r, zm_w)
    zm_sw_gen = _decode_beats_v45(
        zm_r[:sw_n][swap_idx], zm_w[:sw_n][swap_idx], model, length_predictor,
        encoder, tokenizer, args, device, ctx_texts=ctx_texts[:sw_n], k_candidates=k_beat, seed=seed + 1000,
    )
    zm_sw_reenc = _encode_raw_z_god(zm_sw_gen, encoder, tokenizer, max_len=max_enc_len, batch_size=32, device=device)
    zero_mean_baseline = {
        **m_zm,
        "Swap_WinRate_pct": compute_condition_swap_metrics(zm_sw_reenc, gt_raw[:sw_n], gt_raw[:sw_n][swap_idx])["Swap_WinRate_pct"],
    }
    gate3 = {"degraded_swap_k128": degraded_swap_k128, "zero_mean_baseline": zero_mean_baseline}

    gta_samples = [
        {
            "idx": int(i),
            "GT": gt_texts[i],
            "gt_k128": gen_gt_k128[i],
            "v6_tf_fused_k128": gen_tf128[i],
            "v6_tf_fused_k64": gen_tf64[i],
            "zero_mean_baseline": gen_zm[i],
        }
        for i in _select_sample_indices(gt_texts, 10)
    ]
    left_bundle = build_live_left_bundle_v45(model, length_predictor, stats, args)
    p1_bundle = {"encoder": encoder, "tokenizer": tokenizer}
    hybrid_showcase = (
        _run_hybrid_showcase_v45(v6_planner, basis, left_bundle, p1_bundle, args, device, k_beat)
        if v6_planner is not None
        else None
    )
    gate2 = {
        "val_gta_real": {
            "v6_tf_fused_k128": m_tf128,
            "v6_tf_fused_k64": m_tf64,
            "v6_pred_macro_fused_k128": m_pm128,
        },
        "samples": gta_samples,
        "hybrid_showcase": hybrid_showcase,
    }

    # Gate 4: English whole-word phrase gate (en_clean_k1024, en_clean_k128, en_deg_k128)
    eval_en_n = max(1, int(getattr(args, "eval_en_n", 128)))
    en_gt_texts, en_ctx_texts, used_en_fallback = _build_en_val_beats(
        val_recs, tokenizer, eval_en_n,
        target_zh_tokens=target_zh, max_zh_tokens=max_zh,
        target_en_tokens=target_en, max_en_tokens=max_en, max_target_len=max_target_len,
    )
    en_gt_raw = _encode_raw_z_god(en_gt_texts, encoder, tokenizer, max_len=max_enc_len, batch_size=32, device=device)
    en_gt_wht = whitener.whiten(en_gt_raw)
    en_pm_src = [c if c.strip() else t for c, t in zip(en_ctx_texts, en_gt_texts)]
    en_pm_raw = _encode_raw_z_god(en_pm_src, encoder, tokenizer, max_len=max_ctx_len, batch_size=32, device=device)
    en_pm_wht = whitener.whiten(en_pm_raw)

    def _ev_en(cr: torch.Tensor, cw: torch.Tensor, s_off: int) -> Tuple[Dict[str, Any], List[str]]:
        return _eval_beat_condition_v45(
            cr, cw, en_gt_raw, en_gt_wht, en_gt_texts, en_ctx_texts, model, length_predictor,
            encoder, tokenizer, args, device, k_beat, seed + s_off,
        )

    m_en1024, gen_en1024 = _ev_en(en_gt_raw, en_gt_wht, 2000)
    en128_r, en128_w, _ = basis.truncate_and_lift(en_gt_wht, k128, whitener)
    m_en128, gen_en128 = _ev_en(en128_r, en128_w, 2500)

    deg_gen = torch.Generator(device="cpu")
    deg_gen.manual_seed(seed + 4500)
    en_deg_r, en_deg_w, _ = apply_calibrated_coarse_degradation(
        en_gt_wht, en_pm_wht, basis, whitener, k128,
        pm_pull_range=(0.05, 0.35), cos_range=(0.45, 0.88), norm_scale_range=(0.98, 1.12),
        generator=deg_gen,
    )
    m_en_deg128, gen_en_deg128 = _ev_en(en_deg_r, en_deg_w, 3000)

    en_samples = [
        {
            "idx": int(i),
            "GT": en_gt_texts[i],
            "en_k1024": gen_en1024[i],
            "en_k128": gen_en128[i],
            "en_deg_k128": gen_en_deg128[i],
        }
        for i in _select_en_sample_indices(en_gt_texts, 10)
    ]
    gate4 = {
        "n_en_beats": int(len(en_gt_texts)),
        "used_fallback_probes": bool(used_en_fallback),
        "en_clean_k1024": m_en1024,
        "en_clean_k128": m_en128,
        "en_deg_k128": m_en_deg128,
        "samples": en_samples,
    }

    return {
        "step": int(step),
        "elapsed_eval_s": round(float(time.perf_counter() - t0), 2),
        "eval_val_n": int(k1024_bilingual["n_items"]),
        "eval_gta_n": int(dec_n),
        "eval_en_n": int(len(en_gt_texts)),
        "swap_n": int(sw_n),
        "k_rerank": int(k_rerank),
        "k_beat": int(k_beat),
        "gate1": gate1,
        "gate2": gate2,
        "gate3": gate3,
        "gate4": gate4,
        "verdict_gates": _compute_verdict_gates_v45(gate1, gate2, gate3, gate4, step0_ref),
    }


def _fmt_d(cur: float, ref: Optional[float], digits: int = 4) -> str:
    return "-" if ref is None else f"{cur - ref:+.{digits}f}"


def _esc(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def format_v45_markdown_report(payload: Dict[str, Any], step0_ref: Optional[Dict[str, Any]] = None) -> str:
    """Format 5-Gate Bilingual Scorecard payload into concise Markdown with Step-0 deltas & sample tables."""
    step = int(payload["step"])
    g1, g2, g3, g4, vg = payload["gate1"], payload["gate2"], payload["gate3"], payload["gate4"], payload["verdict_gates"]
    has_ref = step0_ref is not None and "gate1" in step0_ref and "gate4" in step0_ref
    verdict = "ALL GATES PASS" if vg["all_gates_passed"] else ("STEP-0 BASELINE" if step == 0 else "IN PROGRESS")

    lines = [
        f"# Phase 4 v4.5 Bilingual Coarse Left Brain 5-Gate Report (Step {step})",
        "",
        f"- **Status**: `{verdict}` | **Eval Elapsed**: `{payload['elapsed_eval_s']}s` | "
        f"**Val-N**: `{payload['eval_val_n']}` (`K={payload['k_rerank']}`) | "
        f"**GTA-N**: `{payload['eval_gta_n']}` (`K={payload['k_beat']}`) | "
        f"**EN-N**: `{payload['eval_en_n']}` | **Swap-N**: `{payload['swap_n']}`",
        "",
        "## Gate 5: Verdict Checklist",
        "",
        f"- [{'x' if vg['gate1_k1024_retain'] else ' '}] `gate1_k1024_retain`: RT>=0.96, SemR@1>=0.96, CharAcc>=0.65 (Δ{vg['delta_k1024_char_acc']:+.4f}), EntRec>=0.72 (Δ{vg['delta_k1024_entity_recall']:+.4f}), LenMAE<=0.65, NonStut>=0.99",
        f"- [{'x' if vg['gate1_clean_k128'] else ' '}] `gate1_clean_k128`: RT>=0.88, Val_Sem_R1>=0.94",
        f"- [{'x' if vg['gate1_clean_k64'] else ' '}] `gate1_clean_k64`: RT>=0.80, Val_Sem_R1>=0.88",
        f"- [{'x' if vg['gate2_gta_retain'] else ' '}] `gate2_gta_retain`: v6_tf_fused_k128 RT>=0.68 (Δ{vg['delta_gta128_rt_cos']:+.4f}), Val_Sem_R1>=0.54 (Δ{vg['delta_gta128_sem_r1']:+.4f})",
        f"- [{'x' if vg['gate3_anti_collapse'] else ' '}] `gate3_anti_collapse`: SwapWin>=85%, CondSwapWin>=95%, zero_mean SemR@1<=0.10",
        f"- [{'x' if vg['gate4_en_whole_word'] else ' '}] `gate4_en_whole_word`: en_k1024 EnValid>=90%, en_k128 EnValid>=88% (Δ{vg['delta_en128_valid_pct']:+.2f}pp) & RT>=0.85 (Δ{vg['delta_en128_rt_cos']:+.4f})",
        f"- [{'x' if vg['gate5_fluency_guard'] else ' '}] `gate5_fluency_guard`: min NonStut={vg['min_non_stut']:.4f} (>=0.99), min UTF8={vg['min_utf8_pct']:.1f}% (==100%)",
        "",
        "## Gate 1: Full k=1024 Bilingual Retention & Clean Coarse Subspace (`k=128 / k=64`)",
        "",
        "| Split | N | RT_cos | ΔRT | SemR@1 | CharAcc | ΔCA | BigramF1 | EntRec | LenMAE | EnValid% | NonStut | UTF8% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    k10 = g1["k1024_bilingual_retention"]
    r10 = step0_ref["gate1"]["k1024_bilingual_retention"] if has_ref else None
    lines.append(
        f"| k1024_bilingual_all | {k10['n_items']} | {k10['RT_cos']:.4f} | {_fmt_d(k10['RT_cos'], r10['RT_cos'] if r10 else None)} | "
        f"{k10['SemR@1']:.4f} | {k10['CharAcc']:.4f} | {_fmt_d(k10['CharAcc'], r10['CharAcc'] if r10 else None)} | "
        f"{k10['BigramF1']:.4f} | {k10['EntityRecall']:.4f} | {k10['LenMAE']:.3f} | "
        f"{k10['EnValidWord_pct']:.1f} | {k10['NonStut']:.4f} | {k10['UTF8_pct']:.1f} |"
    )
    for sub_k, label in (("zh_sub", "k1024_zh_sub"), ("en_sub", "k1024_en_sub")):
        sb = k10[sub_k]
        rsb = r10[sub_k] if (r10 and sub_k in r10) else None
        lines.append(
            f"| {label} | {sb['n_items']} | {sb['RT_cos']:.4f} | {_fmt_d(sb['RT_cos'], rsb['RT_cos'] if rsb else None)} | "
            f"{sb['SemR@1']:.4f} | {sb['CharAcc']:.4f} | {_fmt_d(sb['CharAcc'], rsb['CharAcc'] if rsb else None)} | "
            f"{sb['BigramF1']:.4f} | {sb['EntityRecall']:.4f} | {sb['LenMAE']:.3f} | "
            f"{sb['EnValidWord_pct']:.1f} | {sb['NonStut']:.4f} | {sb['UTF8_pct']:.1f} |"
        )
    for cname in ("clean_k128", "clean_k64"):
        c = g1[cname]
        rc = step0_ref["gate1"][cname] if has_ref else None
        lines.append(
            f"| {cname} | {payload['eval_gta_n']} | {c['RT_cos']:.4f} | {_fmt_d(c['RT_cos'], rc['RT_cos'] if rc else None)} | "
            f"{c['Val_Sem_R1']:.4f} | {c['CharAcc']:.4f} | {_fmt_d(c['CharAcc'], rc['CharAcc'] if rc else None)} | "
            f"{c['BigramF1']:.4f} | - | {c['LenMAE']:.3f} | {c['EnValidWord_pct']:.1f} | {c['NonStut']:.4f} | {c['UTF8_pct']:.1f} |"
        )

    lines += [
        "",
        "### Side-by-Side k=1024 Entity / Digit Samples (10)",
        "",
        "| # | Lang | CA | GT | Pred_k1024 |",
        "|---:|:---:|---:|---|---|",
    ]
    for i, s in enumerate(k10["samples"], 1):
        lines.append(f"| {i} | {s['lang']} | {s['CharAcc']:.3f} | `{_esc(s['GT'])}` | `{_esc(s['Pred_k1024'])}` |")

    lines += [
        "",
        "## Gate 2: Real v6 GTA Beats (`val_gta_real`)",
        "",
        "| Condition | WhtGT | RT_cos | ΔRT | Val_Sem_R1 | ΔR@1 | BigramF1 | CharAcc | NonStut | UTF8% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in ("v6_tf_fused_k128", "v6_tf_fused_k64", "v6_pred_macro_fused_k128"):
        c = g2["val_gta_real"][cname]
        rc = step0_ref["gate2"]["val_gta_real"][cname] if has_ref else None
        lines.append(
            f"| {cname} | {c['wht_cos_vs_gt']:.4f} | {c['RT_cos']:.4f} | {_fmt_d(c['RT_cos'], rc['RT_cos'] if rc else None)} | "
            f"{c['Val_Sem_R1']:.4f} | {_fmt_d(c['Val_Sem_R1'], rc['Val_Sem_R1'] if rc else None)} | "
            f"{c['BigramF1']:.4f} | {c['CharAcc']:.4f} | {c['NonStut']:.4f} | {c['UTF8_pct']:.1f} |"
        )
    lines += [
        "",
        "### Side-by-Side Decoded Chinese GTA Beat Samples (10)",
        "",
        "| # | GT | gt_k128 | v6_tf_fused_k128 | v6_tf_fused_k64 | zero_mean_baseline |",
        "|---:|---|---|---|---|---|",
    ]
    for i, s in enumerate(g2["samples"], 1):
        lines.append(
            f"| {i} | `{_esc(s['GT'])}` | `{_esc(s['gt_k128'])}` | `{_esc(s['v6_tf_fused_k128'])}` | "
            f"`{_esc(s['v6_tf_fused_k64'])}` | `{_esc(s['zero_mean_baseline'])}` |"
        )

    sw, zm = g3["degraded_swap_k128"], g3["zero_mean_baseline"]
    r_sw = step0_ref["gate3"]["degraded_swap_k128"] if has_ref else None
    r_zm = step0_ref["gate3"]["zero_mean_baseline"] if has_ref else None
    lines += [
        "",
        "## Gate 3: Anti-Collapse Guard (Degraded Swap + Zero-Mean Ablation)",
        "",
        "| Probe | SwapTgt | SwapOrig | SwapDelta | SwapWin% | ΔSwapWin | CondSwapWin% | RT_cos | Val_Sem_R1 | BigramF1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| v6_tf_fused_k128_swap | {sw['Swap_Target_RT_cos']:.4f} | {sw['Swap_Orig_RT_cos']:.4f} | {sw['Swap_Delta']:+.4f} | "
        f"{sw['Swap_WinRate_pct']:.1f} | {_fmt_d(sw['Swap_WinRate_pct'], r_sw['Swap_WinRate_pct'] if r_sw else None, 1)} | "
        f"{sw['CondSwapWin_pct']:.1f} | - | - | - |",
        f"| zero_mean_baseline | - | - | - | {zm['Swap_WinRate_pct']:.1f} | "
        f"{_fmt_d(zm['Swap_WinRate_pct'], r_zm['Swap_WinRate_pct'] if r_zm else None, 1)} | - | "
        f"{zm['RT_cos']:.4f} | {zm['Val_Sem_R1']:.4f} | {zm['BigramF1']:.4f} |",
        "",
        "## Gate 4: English Whole-Word Phrase Gate (`en_whole_word_gate`)",
        "",
        f"- **EN Beats**: `{g4['n_en_beats']}` | **Fallback Probes Used**: `{g4['used_fallback_probes']}`",
        "",
        "| Condition | WhtGT | RT_cos | ΔRT | Val_Sem_R1 | BigramF1 | CharAcc | LenMAE | EnValid% | ΔEnValid | JabBeats% | NonStut | UTF8% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in ("en_clean_k1024", "en_clean_k128", "en_deg_k128"):
        c = g4[cname]
        rc = step0_ref["gate4"][cname] if has_ref else None
        lines.append(
            f"| {cname} | {c['wht_cos_vs_gt']:.4f} | {c['RT_cos']:.4f} | {_fmt_d(c['RT_cos'], rc['RT_cos'] if rc else None)} | "
            f"{c['Val_Sem_R1']:.4f} | {c['BigramF1']:.4f} | {c['CharAcc']:.4f} | {c['LenMAE']:.3f} | "
            f"{c['EnValidWord_pct']:.2f} | {_fmt_d(c['EnValidWord_pct'], rc['EnValidWord_pct'] if rc else None, 2)} | "
            f"{c['Jabberwocky_beats_pct']:.1f} | {c['NonStut']:.4f} | {c['UTF8_pct']:.1f} |"
        )
    lines += [
        "",
        "### Side-by-Side English Phrase Decode Samples (10)",
        "",
        "| # | GT | en_k1024 | en_k128 | en_deg_k128 |",
        "|---:|---|---|---|---|",
    ]
    for i, s in enumerate(g4["samples"], 1):
        lines.append(
            f"| {i} | `{_esc(s['GT'])}` | `{_esc(s['en_k1024'])}` | `{_esc(s['en_k128'])}` | `{_esc(s['en_deg_k128'])}` |"
        )

    hs = g2.get("hybrid_showcase")
    if hs is not None:
        lines += [
            "",
            "## Hybrid Closed-Loop Showcase (`pi >= 0.5 -> k=1024`, `pi < 0.5 -> k=128`)",
            "",
            f"- **Routing**: `n_projected={hs['n_projected']}`, `n_full1024_copied={hs['n_full1024_copied']}` | "
            f"**NonStut**: `{hs['mean_NonStut']:.4f}` | **UTF8%**: `{hs['UTF8_pct']:.1f}` | "
            f"**MeanRT**: `{hs['mean_rt_cos']:.4f}` | **MeanPi**: `{hs['mean_ptr_pi']:.4f}`",
            "",
        ]
        for it in hs["items"]:
            lines.append(
                f"- **[{it['tag']}]** (`{it['beats_used']}` beats, `NonStut={it['NonStut']:.3f}`, "
                f"`RT={it['mean_rt_cos']:.3f}`, `pi={it['mean_ptr_pi']:.3f}`): `{_esc(it['decoded_text'])}`"
            )
    lines.append("")
    return "\n".join(lines)
