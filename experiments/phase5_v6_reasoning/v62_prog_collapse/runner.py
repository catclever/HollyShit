"""Phase 5 v6.2 Verification Suite (#114):
Exp 1: Subspace RVQ vs Naive Full-1024 RVQ + Frozen #098 Left-Brain Decode
Exp 2: 3-Arm Turn-Wide Gram-Schmidt Horizontal Progression Ablation
Exp 3: 4-Arm End-to-End Closed-Loop Collapse & Progression with Frozen #098 Left Brain
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from model.phase5_v5_pure_zgod_right_brain_cuda import (
    PureZGodWhitenerV5,
    load_frozen_simplex_broca_v43,
    sample_simplex_best_of_k_p1,
    split_into_micro_chunks_by_tokens,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    aligned_content_acc,
    char_bigram_f1,
    compute_context_entity_recall,
    encode_ctx_batch,
    encode_raw_char_ids,
    encode_texts_dual_raw,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    pack_id_sequences,
    set_seed,
)

try:
    from experiments.phase5_v6_reasoning.v62_prog_collapse.modules import (
        CompactProgressionPlannerV62,
        CoupledSubspaceCollapseHead,
        SubspaceRVQTokenizer,
    )
except ImportError:
    from experiments.phase5_v6_reasoning.v62_prog_collapse.modules import (
        CompactProgressionPlannerV62,
        CoupledSubspaceCollapseHead,
        SubspaceRVQTokenizer,
    )

DEFAULT_CORPUS = "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/corpus_planb_50k.jsonl"
DEFAULT_P1_CKPT = "checkpoints/p1_v3/charencoder_pt_v3_best"
DEFAULT_P4_CKPT = "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors"

SHOWCASE_PROMPTS: List[Dict[str, str]] = [
    {"tag": "zh_hashtable", "prompt": "什么是哈希表？请简要说明它的平均查找时间复杂度。"},
    {
        "tag": "zh_company_x_news",
        "prompt": "公司 X 宣布将在未来几个月内开展一项新项目，据悉该项目将重点关注可持续发展和环境保护\n根据提供的输入文本，生成一篇类似于新闻报道的文章。",
    },
    {
        "tag": "zh_luxury_car_rewrite",
        "prompt": "此次车展展出了最新型号的豪车，包括Buggati、Lamborghini、Ferrari等品牌，他们的价格高昂、配置豪华，吸引了大批车迷前来观展\n修改这篇文章，使其更容易理解。",
    },
    {"tag": "zh_ai_data_analysis", "prompt": "能否为我提供一些关于AI数据分析的小贴士？<eoh>"},
    {"tag": "en_team_dynamic", "prompt": "What advice would you give for building an effective team dynamic?<eoh>"},
    {"tag": "en_africa_countries", "prompt": "Select all countries that are located in Africa"},
    {"tag": "en_css_website", "prompt": "Create a cascading stylesheet for a website."},
    {
        "tag": "zh_aapl_stock",
        "prompt": "股票代码：AAPL（苹果公司）\n帮我生成一份五年内某支股票的股票价格报告。",
    },
]

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?\n；;])\s*")


def split_sentences_bilingual(text: str, max_sents: int = 3) -> List[str]:
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text.strip()) if p.strip()]
    merged: List[str] = []
    for p in parts:
        if merged and len(p) < 6:
            merged[-1] = merged[-1] + p
        else:
            merged.append(p)
    if not merged and text.strip():
        merged = [text.strip()]
    return merged[:max_sents]


def load_multi_sentence_turns(
    corpus_path: str,
    tokenizer: Any,
    n_train: int,
    n_val: int,
    max_sents: int = 3,
    max_beats_per_sent: int = 4,
    max_prompt_beats: int = 8,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build multi-sentence turns (native S>=2 + same-domain 2-doc chaining)."""
    train_raw: List[Dict[str, Any]] = []
    val_raw: List[Dict[str, Any]] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not row.get("ctx_text") or not row.get("target_text"):
                continue
            if row.get("split") == "val":
                val_raw.append(row)
            else:
                train_raw.append(row)

    def _build_split(rows: List[Dict[str, Any]], target_n: int) -> List[Dict[str, Any]]:
        turns: List[Dict[str, Any]] = []
        singles_by_dom: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            sents = split_sentences_bilingual(r["target_text"], max_sents=max_sents)
            if len(sents) >= 2:
                turns.append({"ctx_text": r["ctx_text"], "sents": sents, "target_text": r["target_text"]})
                if len(turns) >= target_n:
                    break
            else:
                singles_by_dom.setdefault(r.get("domain", "general"), []).append(r)

        # Chain same-domain single-sentence docs if more multi-sentence turns are needed
        if len(turns) < target_n:
            for dom_rows in singles_by_dom.values():
                for i in range(0, len(dom_rows) - 1, 2):
                    r1, r2 = dom_rows[i], dom_rows[i + 1]
                    s1 = split_sentences_bilingual(r1["target_text"], max_sents=1)
                    s2 = split_sentences_bilingual(r2["target_text"], max_sents=1)
                    if not s1 or not s2:
                        continue
                    turns.append(
                        {
                            "ctx_text": f"{r1['ctx_text']} {r2['ctx_text']}",
                            "sents": (s1 + s2)[:max_sents],
                            "target_text": f"{s1[0]} {s2[0]}",
                        }
                    )
                    if len(turns) >= target_n:
                        break
                if len(turns) >= target_n:
                    break

        out: List[Dict[str, Any]] = []
        for t in turns[:target_n]:
            p_beats = split_into_micro_chunks_by_tokens(t["ctx_text"], tokenizer, 10, 12)[:max_prompt_beats]
            if not p_beats:
                p_beats = [t["ctx_text"][:24]]
            s_beats: List[List[str]] = []
            s_texts: List[str] = []
            for st in t["sents"]:
                b = split_into_micro_chunks_by_tokens(st, tokenizer, 10, 12)[:max_beats_per_sent]
                if b:
                    s_beats.append(b)
                    s_texts.append(st)
            if s_beats:
                out.append(
                    {
                        "ctx_text": t["ctx_text"],
                        "target_text": t["target_text"],
                        "prompt_beats": p_beats,
                        "sent_texts": s_texts,
                        "sent_beats": s_beats,
                    }
                )
        return out

    return _build_split(train_raw, n_train), _build_split(val_raw, n_val)


@torch.no_grad()
def encode_turns_p1(
    turns: List[Dict[str, Any]],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Deduplicate all texts in turns and encode once with frozen P1 v3."""
    uniq: Dict[str, int] = {}
    texts: List[str] = []
    for t in turns:
        for s in t["prompt_beats"] + t["sent_texts"]:
            if s not in uniq:
                uniq[s] = len(texts)
                texts.append(s)
        for bl in t["sent_beats"]:
            for b in bl:
                if b not in uniq:
                    uniq[b] = len(texts)
                    texts.append(b)
    _, _, _, z_god = encode_texts_dual_raw(texts, encoder, tokenizer, max_len=64, batch_size=batch_size, device=device)
    z_god = z_god.float().cpu()
    return {txt: z_god[idx] for txt, idx in uniq.items()}


def pack_turn_tensors(
    turns: List[Dict[str, Any]],
    z_map: Dict[str, torch.Tensor],
    whitener: PureZGodWhitenerV5,
    max_sents: int = 3,
    max_beats: int = 4,
    max_prompt: int = 8,
) -> Dict[str, torch.Tensor]:
    """Pack encoded turns into contiguous CPU tensors for fast batching."""
    n = len(turns)
    d = whitener.d_z
    prompt_u = torch.zeros(n, max_prompt, d, dtype=torch.float32)
    prompt_role = torch.zeros(n, max_prompt, dtype=torch.long)
    prompt_mask = torch.zeros(n, max_prompt, dtype=torch.bool)
    sent_macro_u = torch.zeros(n, max_sents, d, dtype=torch.float32)
    sent_valid = torch.zeros(n, max_sents, dtype=torch.bool)
    turn_stop_gt = torch.zeros(n, max_sents, dtype=torch.float32)
    beat_u = torch.zeros(n, max_sents, max_beats, d, dtype=torch.float32)
    beat_z_wht = torch.zeros(n, max_sents, max_beats, d, dtype=torch.float32)
    beat_z_raw = torch.zeros(n, max_sents, max_beats, d, dtype=torch.float32)
    beat_valid = torch.zeros(n, max_sents, max_beats, dtype=torch.bool)
    beat_stop_gt = torch.zeros(n, max_sents, max_beats, dtype=torch.float32)

    all_z_raw_keys = list(z_map.keys())
    all_z_raw = torch.stack([z_map[k] for k in all_z_raw_keys], dim=0)
    w_cpu = whitener.to("cpu")
    all_z_wht = w_cpu.whiten(all_z_raw)
    all_u = F.normalize(all_z_wht, p=2, dim=-1, eps=1e-6)
    wht_map = {k: all_z_wht[i] for i, k in enumerate(all_z_raw_keys)}
    u_map = {k: all_u[i] for i, k in enumerate(all_z_raw_keys)}

    for i, t in enumerate(turns):
        for j, pb in enumerate(t["prompt_beats"][:max_prompt]):
            prompt_u[i, j] = u_map[pb]
            prompt_mask[i, j] = True
        ns = min(len(t["sent_texts"]), max_sents)
        for s in range(ns):
            sent_macro_u[i, s] = u_map[t["sent_texts"][s]]
            sent_valid[i, s] = True
            if s == ns - 1:
                turn_stop_gt[i, s] = 1.0
            bl = t["sent_beats"][s][:max_beats]
            for k, bt in enumerate(bl):
                beat_u[i, s, k] = u_map[bt]
                beat_z_wht[i, s, k] = wht_map[bt]
                beat_z_raw[i, s, k] = z_map[bt]
                beat_valid[i, s, k] = True
                if k == len(bl) - 1:
                    beat_stop_gt[i, s, k] = 1.0

    return {
        "prompt_u": prompt_u,
        "prompt_role": prompt_role,
        "prompt_mask": prompt_mask,
        "sent_macro_u": sent_macro_u,
        "sent_valid": sent_valid,
        "turn_stop_gt": turn_stop_gt,
        "beat_u": beat_u,
        "beat_z_wht": beat_z_wht,
        "beat_z_raw": beat_z_raw,
        "beat_valid": beat_valid,
        "beat_stop_gt": beat_stop_gt,
    }


@torch.no_grad()
def _encode_raw_z_god(
    texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    max_len: int = 64,
    batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    # [BugFix #114] reencode_texts_z_god() uses add_special_tokens=True (<BOS>/<EOS>),
    # causing massive cosine drop (0.44 vs 0.98) against encode_texts_dual_raw() which
    # uses add_special_tokens=False (the #098 Left-Brain & Phase 5 v6 canonical convention).
    # Method: wrap encode_texts_dual_raw()[3] directly and return float32 on target device.
    # Caveat: never mix add_special_tokens=True and False embeddings in the same cosine check.
    if not texts:
        return torch.zeros((0, encoder.z_dim), device=device, dtype=torch.float32)
    _, _, _, z_god = encode_texts_dual_raw(
        list(texts), encoder, tokenizer, max_len=max_len, batch_size=batch_size, device=device
    )
    return z_god.to(device=device, dtype=torch.float32)


def extract_packed_beat_texts_and_ctxs(
    turns: List[Dict[str, Any]],
    max_sents: int = 3,
    max_beats: int = 4,
) -> Tuple[List[str], List[str]]:
    # [BugFix #114] Previously val_beat_texts flattened all sentences/beats without applying
    # [:max_sents] and [:max_beats], misaligning val_beat_texts[i] vs val_data["beat_z_raw"][va_b_mask][i].
    # Also extract matching prefix context (ctx_text + spoken_so_far) for #098 Left-Brain decoding.
    texts: List[str] = []
    ctxs: List[str] = []
    for t in turns:
        spoken_pfx = t["ctx_text"]
        ns = min(len(t["sent_texts"]), max_sents)
        for s in range(ns):
            for bt in t["sent_beats"][s][:max_beats]:
                texts.append(bt)
                ctxs.append(spoken_pfx)
                spoken_pfx = spoken_pfx + bt
    return texts, ctxs


def _decode_beats_left_brain(
    z_raw: torch.Tensor,
    z_wht: torch.Tensor,
    left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    ctx_texts: Optional[Sequence[str]] = None,
    k_candidates: int = 2,
    num_rounds: Optional[int] = None,
    ode_steps: Optional[int] = None,
    batch_size: int = 16,
    seed: int = 42,
) -> List[str]:
    # [BugFix #114] AnchorV4ChunkLengthPredictor collapses pred_len to ~1.02 when ctx_tokens=None
    # because #098 was always trained with non-empty prompt/prefix ctx_tokens.
    # Method: read exact #098 decode hyperparams from left_bundle["config"], encode ctx_texts
    # via encode_ctx_batch() when provided, and fall back to length_predictor=None (full 16-slot
    # canvas, RT_cos ~0.97) if ctx_texts is omitted.
    broca_dev = next(left_bundle["broca"].parameters()).device
    lb_cfg = left_bundle.get("config", {})
    eff_rounds = int(lb_cfg.get("num_rounds", 4)) if num_rounds is None else int(num_rounds)
    eff_ode = int(lb_cfg.get("ode_steps_per_round", 6)) if ode_steps is None else int(ode_steps)
    warm_start_t = float(lb_cfg.get("warm_start_t", 0.35))
    max_canvas_len = int(lb_cfg.get("max_canvas_len", 16))
    canvas_margin = int(lb_cfg.get("canvas_margin", 4))
    max_ctx_len = int(lb_cfg.get("max_ctx_len", 96))
    tok = p1_bundle["tokenizer"]
    enc = p1_bundle["encoder"]
    pad_token_id = int(tok.pad_token_id)

    z_raw = z_raw.to(device=broca_dev, dtype=torch.float32)
    z_wht = z_wht.to(device=broca_dev, dtype=torch.float32)
    out_texts: List[str] = []
    n = z_raw.shape[0]
    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        bs = s1 - s0
        ctx_tokens: Optional[torch.Tensor] = None
        ctx_mask: Optional[torch.Tensor] = None
        len_pred = left_bundle["length_predictor"]
        if ctx_texts is not None:
            sub_ctx = [ctx_texts[i] if ctx_texts[i] else " " for i in range(s0, s1)]
            pfx_ids, _ = pack_id_sequences(
                [encode_raw_char_ids(pt, tok, max_len=max_ctx_len, from_tail=True) for pt in sub_ctx],
                max_len=max_ctx_len,
                pad_id=pad_token_id,
            )
            ctx_tokens, ctx_mask = encode_ctx_batch(enc, pfx_ids, pad_token_id, broca_dev)
        else:
            len_pred = None

        res = sample_simplex_best_of_k_p1(
            model=left_bundle["broca"],
            length_predictor=len_pred,
            encoder=enc,
            tokenizer=tok,
            z_chunk_raw=z_raw[s0:s1],
            z_chunk_wht=z_wht[s0:s1],
            has_macro=torch.zeros(bs, device=broca_dev, dtype=torch.float32),
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            k_candidates=k_candidates,
            num_rounds=eff_rounds,
            ode_steps_per_round=eff_ode,
            warm_start_t=warm_start_t,
            revision_enabled=True,
            use_utf8_viterbi=True,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            pad_token_id=pad_token_id,
            seed=seed + s0,
        )
        out_texts.extend(res["gen_texts"])
    return out_texts


def _is_clean_utf8(text: str) -> bool:
    if "\ufffd" in text:
        return False
    try:
        text.encode("utf-8").decode("utf-8")
        return True
    except UnicodeError:
        return False


def _distinct_bigram_pct(texts: Sequence[str]) -> float:
    all_bg: List[str] = []
    for t in texts:
        s = re.sub(r"\s+", "", t)
        for i in range(len(s) - 1):
            all_bg.append(s[i : i + 2])
    if not all_bg:
        return 0.0
    return 100.0 * len(set(all_bg)) / len(all_bg)


def run_exp1_subspace_rvq(
    train_beats_wht: torch.Tensor,
    val_beats_raw: torch.Tensor,
    val_beats_wht: torch.Tensor,
    val_beat_texts: List[str],
    val_beat_ctxs: List[str],
    whitener: PureZGodWhitenerV5,
    left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    device: torch.device,
    decode_n: int,
    vocab_size: int,
    seed: int = 42,
    smoke: bool = False,
) -> Tuple[Dict[str, Any], str, SubspaceRVQTokenizer]:
    """Exp 1: Oracle vs Naive Full-1024 RVQ8 vs Subspace P256 RVQ (16x2, 16x3, 32x2)."""
    configs = [
        ("oracle_clean_p1", None),
        ("naive_full1024_rvq8", dict(d_sub=1024, n_groups=1, n_stages=8, vocab_size=vocab_size, use_ridge_tail=False)),
        ("subspace_p256_rvq16x2", dict(d_sub=256, n_groups=16, n_stages=2, vocab_size=vocab_size, use_ridge_tail=True)),
        ("subspace_p256_rvq16x3", dict(d_sub=256, n_groups=16, n_stages=3, vocab_size=vocab_size, use_ridge_tail=True)),
        ("subspace_p256_rvq32x2", dict(d_sub=256, n_groups=32, n_stages=2, vocab_size=vocab_size, use_ridge_tail=True)),
    ]
    whitener = whitener.to(device)
    val_raw_dev = val_beats_raw.to(device)
    val_wht_dev = val_beats_wht.to(device)
    dec_n = min(decode_n, val_raw_dev.shape[0])
    tok_p1 = p1_bundle["tokenizer"]
    enc_p1 = p1_bundle["encoder"]

    results: Dict[str, Any] = {}
    tokenizers: Dict[str, SubspaceRVQTokenizer] = {}
    decoded_samples: Dict[str, List[Tuple[str, str]]] = {}
    oracle_bf1 = 1.0
    oracle_rt = 1.0

    for name, cfg in configs:
        t0 = time.time()
        if cfg is None:
            z_raw_rec, z_wht_rec = whitener.to_left_brain_pair(val_wht_dev)
            evr = 1.0
        else:
            tok = SubspaceRVQTokenizer(d_z=1024, **cfg).to(device)
            fit_info = tok.fit(train_beats_wht, n_iters=20, seed=seed)
            codes = tok.encode_codes(val_wht_dev)
            z_raw_rec, z_wht_rec, _ = tok.decode_codes(codes, whitener)
            evr = fit_info["evr_sub"]
            tokenizers[name] = tok

        raw_cos = F.cosine_similarity(z_raw_rec, val_raw_dev, dim=-1).mean().item()
        wht_cos = F.cosine_similarity(z_wht_rec, val_wht_dev, dim=-1).mean().item()

        gen_texts = _decode_beats_left_brain(
            z_raw_rec[:dec_n],
            z_wht_rec[:dec_n],
            left_bundle,
            p1_bundle,
            ctx_texts=val_beat_ctxs[:dec_n],
            k_candidates=2,
            seed=seed,
        )
        gt_sub = val_beat_texts[:dec_n]
        decoded_samples[name] = list(zip(gt_sub[:5], gen_texts[:5]))
        reenc_raw = _encode_raw_z_god(gen_texts, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
        rt_cos = F.cosine_similarity(reenc_raw, val_raw_dev[:dec_n].float(), dim=-1).mean().item()
        bf1 = sum(char_bigram_f1(g, gt) for g, gt in zip(gen_texts, gt_sub)) / max(1, dec_n)
        cacc = sum(
            aligned_content_acc(
                tok_p1.encode(g, add_special_tokens=False),
                tok_p1.encode(gt, add_special_tokens=False),
                tok_p1,
            )
            for g, gt in zip(gen_texts, gt_sub)
        ) / max(1, dec_n)
        nst = sum(non_stutter_rate(g) for g in gen_texts) / max(1, dec_n)
        utf8_pct = 100.0 * sum(_is_clean_utf8(g) for g in gen_texts) / max(1, dec_n)

        if name == "oracle_clean_p1":
            oracle_bf1 = max(bf1, 1e-6)
            oracle_rt = max(rt_cos, 1e-6)

        results[name] = {
            "evr_sub": round(evr, 4),
            "raw_cos": round(raw_cos, 4),
            "wht_cos": round(wht_cos, 4),
            "CharAcc": round(cacc, 4),
            "BigramF1": round(bf1, 4),
            "RT_cos": round(rt_cos, 4),
            "NonStut": round(nst, 4),
            "UTF8_pct": round(utf8_pct, 2),
            "BigramF1_ret_pct": round(100.0 * bf1 / oracle_bf1, 2),
            "RT_cos_ret_pct": round(100.0 * rt_cos / oracle_rt, 2),
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Select best subspace RVQ tokenizer by highest wht_cos
    sub_names = [k for k in tokenizers if k.startswith("subspace_")]
    best_name = max(sub_names, key=lambda k: results[k]["wht_cos"])

    if not smoke:
        print(f"  [Exp 1 Sanity] oracle_clean_p1 samples (gt -> pred): {decoded_samples['oracle_clean_p1']}", flush=True)
        print(f"  [Exp 1 Sanity] {best_name} samples (gt -> pred): {decoded_samples[best_name]}", flush=True)
        oracle_rt_val = results["oracle_clean_p1"]["RT_cos"]
        assert oracle_rt_val >= 0.85, (
            f"Exp 1 oracle_clean_p1 RT_cos sanity check failed: {oracle_rt_val:.4f} < 0.85! "
            f"Samples: {decoded_samples['oracle_clean_p1']}"
        )

    return results, best_name, tokenizers[best_name]


def _slice_batch(data: Dict[str, torch.Tensor], idx: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v[idx].to(device) for k, v in data.items()}


def _train_planner(
    planner: CompactProgressionPlannerV62,
    train_data: Dict[str, torch.Tensor],
    whitener: PureZGodWhitenerV5,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float = 8e-4,
    tokenizer: Optional[SubspaceRVQTokenizer] = None,
    seed: int = 42,
) -> Dict[str, float]:
    set_seed(seed)
    planner = planner.to(device).train()
    whitener = whitener.to(device)
    if tokenizer is not None:
        tokenizer = tokenizer.to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    n_train = train_data["prompt_u"].shape[0]
    last_info: Dict[str, float] = {}
    t_arm = time.time()
    for step in range(steps):
        idx = torch.randint(0, n_train, (min(batch_size, n_train),))
        batch = _slice_batch(train_data, idx, device)
        opt.zero_grad(set_to_none=True)
        loss, info = planner.forward_turn_loss(batch, whitener, tokenizer=tokenizer, on_policy_prob=0.30)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        opt.step()
        sched.step()
        last_info = info
        if steps >= 50 and ((step + 1) % 100 == 0 or (step + 1) == steps):
            print(
                f"    step {step + 1}/{steps} | loss={float(loss.item()):.4f} ({time.time() - t_arm:.1f}s)",
                flush=True,
            )
    planner.eval()
    return last_info


def _f1_binary(preds: List[int], gts: List[int]) -> float:
    tp = sum(p == 1 and g == 1 for p, g in zip(preds, gts))
    fp = sum(p == 1 and g == 0 for p, g in zip(preds, gts))
    fn = sum(p == 0 and g == 1 for p, g in zip(preds, gts))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


@torch.no_grad()
def evaluate_exp2_arm(
    planner: CompactProgressionPlannerV62,
    val_data: Dict[str, torch.Tensor],
    whitener: PureZGodWhitenerV5,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    """Measure horizontal progression traps, intra-doc R@1, micro cosine, and stop F1."""
    planner.eval()
    whitener = whitener.to(device)
    n_val = val_data["prompt_u"].shape[0]

    copy_prev_hits, copy_prev_tot = 0, 0
    p2_hits, p2_tot = 0, 0
    xsent_hits, xsent_tot = 0, 0
    xsent_macro_cos: List[float] = []
    prog_pairs_ok, prog_pairs_tot = 0, 0
    r1_hits, r1_tot = 0, 0
    raw_cos_list: List[float] = []
    wht_cos_list: List[float] = []
    bstop_pred, bstop_gt = [], []
    tstop_pred, tstop_gt = [], []

    for s0 in range(0, n_val, batch_size):
        s1 = min(n_val, s0 + batch_size)
        idx = torch.arange(s0, s1)
        b = _slice_batch(val_data, idx, device)
        roll = planner.rollout_turn(
            b["prompt_u"], b["prompt_role"], b["prompt_mask"], whitener,
            max_sentences=3, max_beats_per_sent=4, max_total_beats=10, deterministic=True,
        )
        bsz = s1 - s0
        for i in range(bsz):
            sents = roll["sentences"][i]
            macros = roll["macros"][i]
            for m_i in range(1, len(macros)):
                xsent_macro_cos.append(float(F.cosine_similarity(macros[m_i], macros[m_i - 1], dim=0).item()))

            flat_u: List[torch.Tensor] = []
            prev_sent_u: List[torch.Tensor] = []
            for s_idx, sd in enumerate(sents):
                for u_b in sd["u_beats"]:
                    if flat_u:
                        copy_prev_tot += 1
                        if float(F.cosine_similarity(u_b, flat_u[-1], dim=0).item()) > 0.85:
                            copy_prev_hits += 1
                    if len(flat_u) >= 2:
                        p2_tot += 1
                        if float(F.cosine_similarity(u_b, flat_u[-2], dim=0).item()) > 0.85:
                            p2_hits += 1
                    if s_idx >= 1 and prev_sent_u:
                        xsent_tot += 1
                        max_c = max(float(F.cosine_similarity(u_b, pu, dim=0).item()) for pu in prev_sent_u)
                        if max_c > 0.82:
                            xsent_hits += 1
                    flat_u.append(u_b)
                prev_sent_u.extend(sd["u_beats"])

            # Compare rollout beats vs GT beats in same turn (SameDocProgAUC & ConfoundedIntraDocR@1)
            gt_beats_u = []
            gt_beats_wht = []
            gt_beats_raw = []
            ns_gt = int(b["sent_valid"][i].sum().item())
            for s_idx in range(ns_gt):
                nk_gt = int(b["beat_valid"][i, s_idx].sum().item())
                for k_idx in range(nk_gt):
                    gt_beats_u.append(b["beat_u"][i, s_idx, k_idx].detach().cpu())
                    gt_beats_wht.append(b["beat_z_wht"][i, s_idx, k_idx].detach().cpu())
                    gt_beats_raw.append(b["beat_z_raw"][i, s_idx, k_idx].detach().cpu())

            # Stop F1 from rollout sentence/beat lengths vs GT lengths
            for s_idx in range(ns_gt):
                pred_last_s = int(s_idx >= len(sents) - 1)
                tstop_pred.append(pred_last_s)
                tstop_gt.append(int(b["turn_stop_gt"][i, s_idx].item() > 0.5))
                nk_gt = int(b["beat_valid"][i, s_idx].sum().item())
                nk_pr = len(sents[s_idx]["u_beats"]) if s_idx < len(sents) else 0
                for k_idx in range(nk_gt):
                    bstop_pred.append(int(k_idx >= max(0, nk_pr - 1)))
                    bstop_gt.append(int(b["beat_stop_gt"][i, s_idx, k_idx].item() > 0.5))

            if len(gt_beats_u) >= 2 and flat_u:
                gt_mat = torch.stack(gt_beats_u, dim=0)  # (M, D)
                n_cmp = min(len(flat_u), len(gt_beats_u))
                for k_i in range(n_cmp):
                    u_p = flat_u[k_i]
                    sims = (gt_mat @ u_p)
                    r1_tot += 1
                    if int(sims.argmax().item()) == k_i:
                        r1_hits += 1
                    if k_i >= 1:
                        prog_pairs_tot += 1
                        if float(sims[k_i].item()) > float(sims[k_i - 1].item()):
                            prog_pairs_ok += 1
                    z_r_p, z_w_p = whitener.to_left_brain_pair(u_p.unsqueeze(0).to(device) * whitener.phys_radius)
                    wht_cos_list.append(
                        float(F.cosine_similarity(z_w_p.cpu(), gt_beats_wht[k_i].unsqueeze(0), dim=-1).item())
                    )
                    raw_cos_list.append(
                        float(F.cosine_similarity(z_r_p.cpu(), gt_beats_raw[k_i].unsqueeze(0), dim=-1).item())
                    )

    return {
        "CopyPrevTrap_pct": round(100.0 * copy_prev_hits / max(1, copy_prev_tot), 2),
        "Period2OscTrap_pct": round(100.0 * p2_hits / max(1, p2_tot), 2),
        "CrossSentRepeatTrap_pct": round(100.0 * xsent_hits / max(1, xsent_tot), 2),
        "CrossSentMacroCos": round(sum(xsent_macro_cos) / max(1, len(xsent_macro_cos)), 4),
        "SameDocProgAUC": round(prog_pairs_ok / max(1, prog_pairs_tot), 4),
        "ConfoundedIntraDocR1": round(r1_hits / max(1, r1_tot), 4),
        "micro_raw_cos": round(sum(raw_cos_list) / max(1, len(raw_cos_list)), 4),
        "micro_wht_cos": round(sum(wht_cos_list) / max(1, len(wht_cos_list)), 4),
        "beat_stop_F1": round(_f1_binary(bstop_pred, bstop_gt), 4),
        "turn_stop_F1": round(_f1_binary(tstop_pred, tstop_gt), 4),
    }


def _train_standalone_collapse_head(
    train_data: Dict[str, torch.Tensor],
    tokenizer: SubspaceRVQTokenizer,
    device: torch.device,
    steps: int,
    batch_size: int = 64,
    coarse_rank: int = 64,
    seed: int = 42,
) -> CoupledSubspaceCollapseHead:
    """Pre-train standalone CoupledSubspaceCollapseHead for Wiring A on (u_coarse_64, u_rem, u_prev)."""
    set_seed(seed)
    tokenizer = tokenizer.to(device)
    head = CoupledSubspaceCollapseHead(
        cond_dim=coarse_rank + 1024 * 2,
        n_groups=tokenizer.n_groups,
        n_stages=tokenizer.n_stages,
        vocab_size=tokenizer.vocab_size,
        d_hid=256,
    ).to(device).train()

    # Flatten valid beats with their macro (proxy for u_rem) and previous beat
    z_list, rem_list, prev_list = [], [], []
    n_t, max_s, max_k, _ = train_data["beat_u"].shape
    for i in range(n_t):
        u_prev = train_data["prompt_u"][i, 0]
        for s in range(max_s):
            if not train_data["sent_valid"][i, s]:
                continue
            u_m = train_data["sent_macro_u"][i, s]
            for k in range(max_k):
                if not train_data["beat_valid"][i, s, k]:
                    continue
                z_list.append(train_data["beat_z_wht"][i, s, k])
                rem_list.append(u_m)
                prev_list.append(u_prev)
                u_prev = train_data["beat_u"][i, s, k]

    z_all = torch.stack(z_list, dim=0)
    rem_all = torch.stack(rem_list, dim=0)
    prev_all = torch.stack(prev_list, dim=0)
    n_b = z_all.shape[0]
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(steps):
        idx = torch.randint(0, n_b, (min(batch_size, n_b),))
        zb = z_all[idx].to(device)
        rb = rem_all[idx].to(device)
        pb = prev_all[idx].to(device)
        with torch.no_grad():
            codes = tokenizer.encode_codes(zb)
            u_c = tokenizer.project_coarse(zb, rank=coarse_rank)
        cond = torch.cat([u_c, rb, pb], dim=-1)
        opt.zero_grad(set_to_none=True)
        loss, _ = head.compute_loss(cond, codes, code_corrupt_prob=0.15)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
    head.eval()
    return head


@torch.no_grad()
def evaluate_exp3_closed_loop(
    planner: CompactProgressionPlannerV62,
    val_turns: List[Dict[str, Any]],
    val_data: Dict[str, torch.Tensor],
    showcase_prompts: List[Dict[str, str]],
    train_bank_u: torch.Tensor,
    whitener: PureZGodWhitenerV5,
    left_bundle: Dict[str, Any],
    p1_bundle: Dict[str, Any],
    device: torch.device,
    tokenizer: Optional[SubspaceRVQTokenizer] = None,
    standalone_collapse_head: Optional[CoupledSubspaceCollapseHead] = None,
    n_val_eval: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Closed-loop rollout with frozen #098 Left Brain on unseen Val + Showcase prompts."""
    planner.eval()
    whitener = whitener.to(device)
    enc_p1 = p1_bundle["encoder"]
    tok_p1 = p1_bundle["tokenizer"]
    bank_dev = F.normalize(train_bank_u.to(device), p=2, dim=-1, eps=1e-6)

    def _make_lb_decode_fn(base_prompts: Sequence[str]):
        running_prefixes = list(base_prompts)

        def _lb_decode_and_reencode(
            z_raw: torch.Tensor, z_wht: torch.Tensor, active_mask: torch.Tensor
        ) -> Tuple[List[str], torch.Tensor]:
            bsz = z_raw.shape[0]
            texts = [""] * bsz
            u_re = F.normalize(z_wht, p=2, dim=-1, eps=1e-6).clone()
            act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            if act_idx.numel() == 0:
                return texts, u_re
            act_list = act_idx.tolist()
            act_ctxs = [running_prefixes[bi] for bi in act_list]
            dec = _decode_beats_left_brain(
                z_raw[act_idx], z_wht[act_idx], left_bundle, p1_bundle,
                ctx_texts=act_ctxs, k_candidates=2, seed=seed,
            )
            # Re-encode decoded beats with canonical add_special_tokens=False convention
            re_raw = _encode_raw_z_god(dec, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
            re_u = whitener.whiten_unit(re_raw).to(device=u_re.device, dtype=u_re.dtype)
            for pos, bi in enumerate(act_list):
                texts[bi] = dec[pos]
                running_prefixes[bi] = running_prefixes[bi] + dec[pos]
                u_re[bi] = re_u[pos]
            return texts, u_re

        return _lb_decode_and_reencode

    nv = min(n_val_eval, len(val_turns))
    b = _slice_batch(val_data, torch.arange(nv), device)
    val_base_prompts = [val_turns[i]["ctx_text"] for i in range(nv)]
    roll = planner.rollout_turn(
        b["prompt_u"], b["prompt_role"], b["prompt_mask"], whitener,
        tokenizer=tokenizer, standalone_collapse_head=standalone_collapse_head,
        max_sentences=3, max_beats_per_sent=4, max_total_beats=8,
        deterministic=False, left_brain_decode_fn=_make_lb_decode_fn(val_base_prompts),
    )

    gen_answers: List[str] = []
    gt_answers = [val_turns[i]["target_text"] for i in range(nv)]
    ctx_texts = [val_turns[i]["ctx_text"] for i in range(nv)]
    nn_cos_vals: List[float] = []
    p2_echo_hits, p2_echo_tot = 0, 0
    xsent_ov_vals: List[float] = []
    runaway_cnt = 0

    for i in range(nv):
        sents = roll["sentences"][i]
        if roll["total_beats_used"][i] >= 8:
            runaway_cnt += 1
        sent_strs: List[str] = []
        flat_txt: List[str] = []
        for s_idx, sd in enumerate(sents):
            stxt = "".join(sd["texts"]).strip()
            if stxt:
                sent_strs.append(stxt)
            for u_b in sd["u_beats"]:
                u_d = F.normalize(u_b.to(device), p=2, dim=0, eps=1e-6)
                nn_cos_vals.append(float((bank_dev @ u_d).max().item()))
            for bt in sd["texts"]:
                if flat_txt:
                    p2_echo_tot += 1
                    echo = char_bigram_f1(bt, flat_txt[-1]) > 0.5
                    if len(flat_txt) >= 2:
                        echo = echo or (char_bigram_f1(bt, flat_txt[-2]) > 0.5)
                    if echo:
                        p2_echo_hits += 1
                flat_txt.append(bt)
        for s_idx in range(1, len(sent_strs)):
            xsent_ov_vals.append(max(char_bigram_f1(sent_strs[s_idx], sent_strs[j]) for j in range(s_idx)))
        gen_answers.append(" ".join(sent_strs) if sent_strs else "")

    # CL_SemR@1 (canonical add_special_tokens=False convention via _encode_raw_z_god)
    gen_z = _encode_raw_z_god(gen_answers, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
    gt_z = _encode_raw_z_god(gt_answers, enc_p1, tok_p1, max_len=64, batch_size=32, device=device)
    sim_mat = F.normalize(gen_z, p=2, dim=-1) @ F.normalize(gt_z, p=2, dim=-1).t()
    cl_r1 = float((sim_mat.argmax(dim=-1) == torch.arange(nv, device=device)).float().mean().item())
    ent_info = compute_context_entity_recall(gen_answers, gt_answers, ctx_texts)
    ent_rec = float(ent_info.get("mean_recall", ent_info.get("entity_recall", 0.0)))

    # Showcase prompts
    sh_p_u = torch.zeros(len(showcase_prompts), 8, 1024, device=device)
    sh_p_r = torch.zeros(len(showcase_prompts), 8, dtype=torch.long, device=device)
    sh_p_m = torch.zeros(len(showcase_prompts), 8, dtype=torch.bool, device=device)
    for i, sp in enumerate(showcase_prompts):
        pbs = split_into_micro_chunks_by_tokens(sp["prompt"], tok_p1, 10, 12)[:8] or [sp["prompt"][:24]]
        _, _, _, zg = encode_texts_dual_raw(pbs, enc_p1, tok_p1, max_len=64, batch_size=16, device=device)
        sh_p_u[i, : len(pbs)] = whitener.whiten_unit(zg.to(device))
        sh_p_m[i, : len(pbs)] = True

    sh_roll = planner.rollout_turn(
        sh_p_u, sh_p_r, sh_p_m, whitener,
        tokenizer=tokenizer, standalone_collapse_head=standalone_collapse_head,
        max_sentences=3, max_beats_per_sent=4, max_total_beats=8,
        deterministic=False,
        left_brain_decode_fn=_make_lb_decode_fn([sp["prompt"] for sp in showcase_prompts]),
    )
    showcase_decoded = []
    for i, sp in enumerate(showcase_prompts):
        sents_txt = ["".join(sd["texts"]).strip() for sd in sh_roll["sentences"][i]]
        showcase_decoded.append(
            {
                "tag": sp["tag"],
                "prompt": sp["prompt"],
                "beats_used": sh_roll["total_beats_used"][i],
                "decoded_sentences": sents_txt,
                "decoded_text": " | ".join(sents_txt),
            }
        )

    return {
        "metrics": {
            "Manifold_NN_WhtCos": round(sum(nn_cos_vals) / max(1, len(nn_cos_vals)), 4),
            "CL_SemR1": round(cl_r1, 4),
            "EntityRecall": round(ent_rec, 4),
            "DistinctBigram_pct": round(_distinct_bigram_pct(gen_answers), 2),
            "Period2BeatEcho_pct": round(100.0 * p2_echo_hits / max(1, p2_echo_tot), 2),
            "CrossSentTextOverlap_pct": round(100.0 * sum(xsent_ov_vals) / max(1, len(xsent_ov_vals)), 2),
            "Runaway_pct": round(100.0 * runaway_cnt / max(1, nv), 2),
            "NonStut": round(sum(non_stutter_rate(g) for g in gen_answers) / max(1, nv), 4),
            "UTF8_pct": round(100.0 * sum(_is_clean_utf8(g) for g in gen_answers) / max(1, nv), 2),
        },
        "showcase": showcase_decoded,
    }


def write_markdown_report(report: Dict[str, Any], out_md: Path) -> None:
    lines = ["# Phase 5 v6.2 Turn-Wide GS Progression & Coupled Subspace RVQ Collapse (#114)", ""]
    lines.append(f"- Device: `{report['meta']['device']}` | Smoke: `{report['meta']['smoke']}` | Best RVQ: `{report['exp1_best_rvq']}`")
    lines.append("\n## Exp 1: Subspace RVQ Reconstruction & Frozen #098 Left-Brain Decode\n")
    lines.append("| Config | EVR | RawCos | WhtCos | CharAcc | BigramF1 | RT_cos | NonStut | UTF8% | BF1_Ret% | RT_Ret% |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in report["exp1"].items():
        lines.append(
            f"| {k} | {v['evr_sub']:.4f} | {v['raw_cos']:.4f} | {v['wht_cos']:.4f} | {v['CharAcc']:.4f} | "
            f"{v['BigramF1']:.4f} | {v['RT_cos']:.4f} | {v['NonStut']:.4f} | {v['UTF8_pct']:.1f} | "
            f"{v['BigramF1_ret_pct']:.1f} | {v['RT_cos_ret_pct']:.1f} |"
        )
    lines.append("\n## Exp 2: 3-Arm Turn-Wide GS Horizontal Progression\n")
    lines.append("| Arm | CopyPrev% | Period2Osc% | CrossSentRep% | MacroCos | ProgAUC | IntraDocR@1 | RawCos | WhtCos | BeatStopF1 | TurnStopF1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in report["exp2"].items():
        lines.append(
            f"| {k} | {v['CopyPrevTrap_pct']:.2f} | {v['Period2OscTrap_pct']:.2f} | {v['CrossSentRepeatTrap_pct']:.2f} | "
            f"{v['CrossSentMacroCos']:.4f} | {v['SameDocProgAUC']:.4f} | {v['ConfoundedIntraDocR1']:.4f} | "
            f"{v['micro_raw_cos']:.4f} | {v['micro_wht_cos']:.4f} | {v['beat_stop_F1']:.4f} | {v['turn_stop_F1']:.4f} |"
        )
    lines.append("\n## Exp 3: 4-Arm Closed-Loop Frozen #098 Left-Brain\n")
    lines.append("| Arm | ManifoldNN | CL_SemR@1 | EntRec | DistBigram% | P2Echo% | XSentOvlp% | Runaway% | NonStut | UTF8% |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in report["exp3"].items():
        m = v["metrics"]
        lines.append(
            f"| {k} | {m['Manifold_NN_WhtCos']:.4f} | {m['CL_SemR1']:.4f} | {m['EntityRecall']:.4f} | "
            f"{m['DistinctBigram_pct']:.1f} | {m['Period2BeatEcho_pct']:.1f} | {m['CrossSentTextOverlap_pct']:.1f} | "
            f"{m['Runaway_pct']:.1f} | {m['NonStut']:.4f} | {m['UTF8_pct']:.1f} |"
        )
    lines.append("\n### Benchmark Showcase Side-by-Side Decoded Texts\n")
    arm_names = list(report["exp3"].keys())
    n_sh = len(report["exp3"][arm_names[0]]["showcase"])
    for idx in range(n_sh):
        item0 = report["exp3"][arm_names[0]]["showcase"][idx]
        lines.append(f"#### [{item0['tag']}] `{item0['prompt']}`")
        for an in arm_names:
            sh = report["exp3"][an]["showcase"][idx]
            lines.append(f"- **{an}** (`{sh['beats_used']}` beats): `{sh['decoded_text']}`")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    p = argparse.ArgumentParser(description="Phase 5 v6.2 Progression & Subspace RVQ Collapse (#114)")
    p.add_argument("--corpus_path", type=str, default=DEFAULT_CORPUS)
    p.add_argument("--p1_ckpt", type=str, default=DEFAULT_P1_CKPT)
    p.add_argument("--p4_ckpt", type=str, default=DEFAULT_P4_CKPT)
    p.add_argument("--out_dir", type=str, default="experiments/phase5_v6_reasoning/results/v62_prog_collapse")
    p.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exp2_steps", type=int, default=350)
    p.add_argument("--exp3_steps", type=int, default=350)
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Scale knobs cleanly between --smoke and full benchmark
    n_train = 32 if args.smoke else 1600
    n_val = 12 if args.smoke else 240
    exp1_decode_n = 8 if args.smoke else 64
    rvq_vocab = 32 if args.smoke else 1024
    exp2_steps = 12 if args.smoke else int(args.exp2_steps)
    exp3_steps = 12 if args.smoke else int(args.exp3_steps)
    batch_size = 4 if args.smoke else int(args.batch_size)
    n_val_cl = 4 if args.smoke else 24
    showcase_list = SHOWCASE_PROMPTS[:4] if args.smoke else SHOWCASE_PROMPTS

    t_start = time.time()
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    p1_bundle["tokenizer"] = CharTokenizer()
    left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

    train_turns, val_turns = load_multi_sentence_turns(args.corpus_path, p1_bundle["tokenizer"], n_train, n_val)
    z_map = encode_turns_p1(train_turns + val_turns, p1_bundle["encoder"], p1_bundle["tokenizer"], device)

    # Lock PureZGodWhitenerV5 bit-identically to #098 left_bundle
    whitener = PureZGodWhitenerV5(d_z=1024, principal_rank=128)
    train_raw_beats = torch.stack(
        [z_map[b] for t in train_turns for bl in t["sent_beats"] for b in bl], dim=0
    )
    whitener.fit(
        train_raw_beats,
        g_mean_override=left_bundle["stats"]["g_mean"],
        g_std_override=left_bundle["stats"]["g_std"],
    )

    train_data = pack_turn_tensors(train_turns, z_map, whitener)
    val_data = pack_turn_tensors(val_turns, z_map, whitener)
    whitener = whitener.to(device)

    # Flat beat pools for Exp 1 & Manifold_NN_WhtCos
    tr_b_mask = train_data["beat_valid"]
    va_b_mask = val_data["beat_valid"]
    val_beat_texts_all, val_beat_ctxs_all = extract_packed_beat_texts_and_ctxs(val_turns, max_sents=3, max_beats=4)
    assert len(val_beat_texts_all) == int(va_b_mask.sum().item()), (
        f"val_beat_texts alignment mismatch: {len(val_beat_texts_all)} vs {int(va_b_mask.sum().item())}"
    )
    train_beats_wht = train_data["beat_z_wht"][tr_b_mask][: (128 if args.smoke else 12000)]
    train_bank_u = train_data["beat_u"][tr_b_mask][: (128 if args.smoke else 4096)]
    val_beats_raw = val_data["beat_z_raw"][va_b_mask][: (32 if args.smoke else 2000)]
    val_beats_wht = val_data["beat_z_wht"][va_b_mask][: (32 if args.smoke else 2000)]
    val_beat_texts = val_beat_texts_all[: val_beats_raw.shape[0]]
    val_beat_ctxs = val_beat_ctxs_all[: val_beats_raw.shape[0]]

    print(f"[Exp 1] Fitting & decoding RVQ variants on {device} (smoke={args.smoke})...", flush=True)
    exp1_res, best_rvq_name, best_rvq_tok = run_exp1_subspace_rvq(
        train_beats_wht, val_beats_raw, val_beats_wht, val_beat_texts, val_beat_ctxs,
        whitener, left_bundle, p1_bundle, device, exp1_decode_n, rvq_vocab, seed=args.seed, smoke=args.smoke,
    )
    (out_dir / "exp1_partial.json").write_text(
        json.dumps({"best_rvq": best_rvq_name, "exp1": exp1_res}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[Exp 1 DONE] best_rvq={best_rvq_name} | summary="
        f"{ {k: (v['raw_cos'], v['wht_cos'], v['CharAcc'], v['BigramF1'], v['RT_cos'], v['BigramF1_ret_pct']) for k, v in exp1_res.items()} }",
        flush=True,
    )

    print(f"[Exp 2] Training 3-arm progression ablation (steps={exp2_steps}, bs={batch_size})...", flush=True)
    exp2_res: Dict[str, Any] = {}
    exp2_planners: Dict[str, CompactProgressionPlannerV62] = {}
    for arm_mode in ("v6_static_baseline", "v62_intra_sent_gs", "v62_turn_wide_gs"):
        print(f"  [Exp 2] Arm: {arm_mode}", flush=True)
        planner = CompactProgressionPlannerV62(mode=arm_mode, head_type="cont_flow")
        _train_planner(planner, train_data, whitener, device, steps=exp2_steps, batch_size=batch_size, seed=args.seed)
        exp2_res[arm_mode] = evaluate_exp2_arm(planner, val_data, whitener, device)
        exp2_planners[arm_mode] = planner
        print(f"  [Exp 2 DONE] {arm_mode} -> {exp2_res[arm_mode]}", flush=True)
    (out_dir / "exp2_partial.json").write_text(
        json.dumps(exp2_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[Exp 3] Running 4-arm closed-loop with best RVQ={best_rvq_name} (steps={exp3_steps}, bs={batch_size})...", flush=True)
    standalone_head = _train_standalone_collapse_head(
        train_data, best_rvq_tok, device, steps=max(12, exp3_steps), seed=args.seed
    )
    exp3_arms = [
        ("cl_static_cont_flow", "v6_static_baseline", "cont_flow"),
        ("cl_turn_gs_cont_flow", "v62_turn_wide_gs", "cont_flow"),
        ("cl_turn_gs_wiring_a_bridge", "v62_turn_wide_gs", "wiring_a_bridge"),
        ("cl_turn_gs_wiring_b_direct_rvq", "v62_turn_wide_gs", "wiring_b_direct_rvq"),
    ]
    exp3_res: Dict[str, Any] = {}
    for arm_name, arm_mode, head_type in exp3_arms:
        if head_type == "cont_flow" and exp3_steps == exp2_steps and arm_mode in exp2_planners:
            print(f"  [Exp 3] Reusing trained Exp 2 planner for {arm_name}", flush=True)
            planner = exp2_planners[arm_mode]
        else:
            print(f"  [Exp 3] Training {arm_name} ({arm_mode} / {head_type})...", flush=True)
            planner = CompactProgressionPlannerV62(
                mode=arm_mode,
                head_type=head_type,
                rvq_groups=best_rvq_tok.n_groups,
                rvq_stages=best_rvq_tok.n_stages,
                rvq_vocab=best_rvq_tok.vocab_size,
            )
            _train_planner(
                planner, train_data, whitener, device, steps=exp3_steps, batch_size=batch_size,
                tokenizer=best_rvq_tok if head_type != "cont_flow" else None, seed=args.seed,
            )
        exp3_res[arm_name] = evaluate_exp3_closed_loop(
            planner, val_turns, val_data, showcase_list, train_bank_u,
            whitener, left_bundle, p1_bundle, device,
            tokenizer=best_rvq_tok if head_type != "cont_flow" else None,
            standalone_collapse_head=standalone_head if head_type == "wiring_a_bridge" else None,
            n_val_eval=n_val_cl, seed=args.seed,
        )
        print(f"  [Exp 3 DONE] {arm_name} -> {exp3_res[arm_name]['metrics']}", flush=True)

    report = {
        "meta": {
            "device": str(device),
            "smoke": bool(args.smoke),
            "seed": int(args.seed),
            "n_train_turns": len(train_turns),
            "n_val_turns": len(val_turns),
            "elapsed_total_s": round(time.time() - t_start, 2),
        },
        "exp1_best_rvq": best_rvq_name,
        "exp1": exp1_res,
        "exp2": exp2_res,
        "exp3": exp3_res,
    }
    (out_dir / "v62_progression_collapse_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown_report(report, out_dir / "v62_progression_collapse_report.md")
    print(f"[Done] Report written to {out_dir} in {report['meta']['elapsed_total_s']}s", flush=True)
    return report


if __name__ == "__main__":
    main()
