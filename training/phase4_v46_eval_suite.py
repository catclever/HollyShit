#!/usr/bin/env python3
"""Phase 4 v4.6 Cartridge Left-Brain 6-Gate Evaluation Suite (#127).

Evaluates ``CartridgeLeftBrainV46`` (#126: frozen #098 + ``coarse_lora`` + EN cartridge + gate):

* Gate 1 ``zh_exact`` (k=1024): bit-exact vs the *unadapted* base (every ``LoRALinear`` swapped back to
  its frozen ``nn.Linear``) on a forward slice + CharAcc / EntRec / LenMAE / RT_cos on ZH val beats.
* Gate 2 ``zh_coarse`` (PCA k=128 & k=64, optional ``v6_tf_fused_k128`` GTA pack): RT_cos, SemR@1,
  LenMAE, SwapWin / CondSwap (condition-swap anti-collapse), ZM_R@1 (zero-mean baseline).
* Gate 3 ``en_lexical`` (``en_k1024`` & ``en_k128``): EnValid% (v4.5-comparable
  ``score_english_lexicon_validity``), OmniLexValid%, RT_cos, SemR@1, LenMAE_slots, LenMAE_chars.
* Gate 4 ``en_order_fluency``: chrF, OrderRet, WordBigramF1, WordRepeatRate, WordOmitRate
  (guards against the #077 bag-of-chars illusion).
* Gate 5 ``en_pointer_copy``: EnEntRec on context-present numbers / acronyms / rare or capitalised words.
* Gate 6 ``lang_gate``: PURE_ZH vs PURE_EN accuracy under clean_k1024 / coarse_k128 /
  noisy_coarse_cos065 + pure_zh_fp_pct + mixed_to_en_pct.

Plus explicit verdict booleans, a qualitative showcase and a Markdown formatter with Step-0 deltas.
Pure-Python EN metrics (``compute_chrf``, ``compute_word_order_metrics``) need no extra deps.
"""

from __future__ import annotations

import contextlib
import math
import re
import time
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe.probe_runner import build_swap_indices, compute_condition_swap_metrics
from experiments.phase5_v6_reasoning.route_a_probe.v6_calibration_helpers import build_zero_mean_baseline
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import _encode_raw_z_god
from model.p15_en_bpe_cartridge import AlphaBPECartridge, iter_prior_words
from model.phase4_v43_utf8_utils import (
    extract_allowlist_words,
    is_cjk_dominant,
    load_en_lexicon,
    score_english_lexicon_validity,
    split_into_bilingual_micro_chunks,
)
from model.phase4_v46_cartridge_left_brain import CartridgeLeftBrainV46, _set_submodule, noisy_coarse_augment
from training.infra.bicameral_runtime_utils import (
    _slice_active_ids,
    aligned_content_acc,
    compute_context_entity_recall,
    encode_ctx_batch,
    encode_raw_char_ids,
    encode_real_active_ctx,
    encode_texts_dual_raw,
    pack_id_sequences,
    pack_real_active_ctx_ids,
)
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis

__all__ = [
    "V46_EVAL_DEFAULTS",
    "V46_THRESHOLDS",
    "compute_chrf",
    "compute_word_order_metrics",
    "classify_beat_lang",
    "is_en_cartridge_beat",
    "build_v46_eval_pack",
    "evaluate_v46_six_gates",
    "compute_verdict_gates_v46",
    "format_v46_markdown_report",
]

V46_EVAL_DEFAULTS: Dict[str, Any] = {
    "k_candidates": 2,
    "num_rounds": 4,
    "ode_steps_per_round": 6,
    "warm_start_t": 0.35,
    "canvas_margin": 4,
    "max_canvas_len_zh": 16,
    "max_canvas_len_en": 20,
    "max_ctx_len": 96,
    "max_active_len": 192,
    "batch_size": 32,
    "coarse_ks": (128, 64),
    "prior_weight": 0.1,
    "seed": 42,
    "bit_exact_n": 4,
    "showcase_n": 10,
}

V46_THRESHOLDS: Dict[str, float] = {
    "g1_rt_regress_tol": 0.002,  # vs Step-0 (frozen #098) — should be exactly 0
    "g2_rt_regress_tol": 0.002,  # coarse RT may not drop below Step-0 (#098 without coarse_lora)
    "g2_swap_win_min_pct": 60.0,
    "g3_en_valid_k1024_min_pct": 75.0,  # v4.5 EN1024 = 61.6%
    "g3_en_valid_k128_min_pct": 65.0,
    "g4_order_ret_min": 0.60,
    "g4_word_repeat_max": 0.05,
    "g5_en_ent_rec_min": 0.50,
    "g6_noisy_acc_min_pct": 90.0,
    "g6_pure_zh_fp_max_pct": 5.0,
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_EN_WORD2_RE = re.compile(r"[A-Za-z]{2,}")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_ENT_TOKEN_RE = re.compile(r"\d+(?:[.,:]\d+)*|[A-Za-z][A-Za-z0-9]*")
_CAP_STOPWORDS = frozenset({
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where", "What",
    "Which", "Who", "Why", "How", "And", "But", "For", "With", "From", "Into", "About",
})


# ---------------------------------------------------------------------------
# Pure-Python EN metrics
# ---------------------------------------------------------------------------
# Bug fix (#127 audit): Previously `compute_chrf` skipped any order `n` where EITHER
# `len(p) < n` or `len(r) < n`, allowing a 1-char stub (e.g. "a" vs "abcdef") to score
# precision=1.0 on n=1 while ignoring missing n=2..6 n-grams. Method: follow Popovic (2015) /
# sacreBLEU by skipping order `n` only when BOTH strings are shorter than `n`, and scoring
# precision=0, recall=0 for orders present in only one string. Caveat: callers comparing very
# short strings (e.g. "ok" vs "ok") still get 1.0 because orders above max(len(p), len(r)) are skipped.
def compute_chrf(pred: str, ref: str, n_max: int = 6, beta: float = 2.0) -> float:
    """Standard chrF (Popovic 2015, sacrebleu convention: whitespace removed, P/R averaged over
    character n-gram orders 1..min(n_max, max(|p|,|r|)), then F-beta). Returns [0, 1]."""
    p = re.sub(r"\s+", "", pred or "")
    r = re.sub(r"\s+", "", ref or "")
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    precs: List[float] = []
    recs: List[float] = []
    for n in range(1, int(n_max) + 1):
        if len(p) < n and len(r) < n:
            continue
        if len(p) < n or len(r) < n:
            precs.append(0.0)
            recs.append(0.0)
            continue
        pg = Counter(p[i : i + n] for i in range(len(p) - n + 1))
        rg = Counter(r[i : i + n] for i in range(len(r) - n + 1))
        ov = sum((pg & rg).values())
        precs.append(ov / max(1, sum(pg.values())))
        recs.append(ov / max(1, sum(rg.values())))
    if not precs:
        return 0.0
    pm, rm = sum(precs) / len(precs), sum(recs) / len(recs)
    if pm + rm <= 0.0:
        return 0.0
    b2 = float(beta) ** 2
    return (1.0 + b2) * pm * rm / (b2 * pm + rm)


def _words(text: str) -> List[str]:
    return [w.lower() for w in _WORD_TOKEN_RE.findall(text or "")]


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def compute_word_order_metrics(pred: str, ref: str) -> Dict[str, float]:
    """Word-level order / fluency metrics (lowercased ``[A-Za-z0-9]+('x)?`` tokens).

    * ``order_ret``: LCS of the shared-word subsequences / the shorter of them (pure order signal,
      independent of omissions and repeats; 1.0 = same relative order; a shuffled bag scores low).
    * ``lcs_ratio``: plain word LCS / len(ref).
    * ``word_bigram_f1``: multiset word-bigram F1.
    * ``word_repeat_rate``: fraction of adjacent identical words in pred.
    * ``word_omit_rate``: fraction of reference words (multiset) missing from pred.
    """
    pw, rw = _words(pred), _words(ref)
    if not pw and not rw:
        return {"order_ret": 1.0, "lcs_ratio": 1.0, "word_bigram_f1": 1.0, "word_repeat_rate": 0.0, "word_omit_rate": 0.0}
    rset, pset = set(rw), set(pw)
    p_sh = [w for w in pw if w in rset]
    r_sh = [w for w in rw if w in pset]
    if p_sh and r_sh:
        order_ret = _lcs_len(p_sh, r_sh) / min(len(p_sh), len(r_sh))
    else:
        order_ret = 0.0
    lcs_ratio = _lcs_len(pw, rw) / max(1, len(rw))
    if len(pw) >= 2 and len(rw) >= 2:
        pb = Counter(zip(pw[:-1], pw[1:]))
        rb = Counter(zip(rw[:-1], rw[1:]))
        ov = sum((pb & rb).values())
        if ov == 0:
            bf1 = 0.0
        else:
            pr, rc = ov / sum(pb.values()), ov / sum(rb.values())
            bf1 = 2.0 * pr * rc / (pr + rc)
    else:
        bf1 = 1.0 if pw == rw else 0.0
    rep = sum(1 for a, b in zip(pw[:-1], pw[1:]) if a == b) / (len(pw) - 1) if len(pw) >= 2 else 0.0
    if rw:
        omit = 1.0 - sum((Counter(pw) & Counter(rw)).values()) / len(rw)
    else:
        omit = 0.0
    return {
        "order_ret": float(order_ret),
        "lcs_ratio": float(lcs_ratio),
        "word_bigram_f1": float(bf1),
        "word_repeat_rate": float(rep),
        "word_omit_rate": float(omit),
    }


def classify_beat_lang(text: str) -> int:
    """0 = PURE_ZH (CJK, no 2+ letter EN word), 1 = PURE_EN, 2 = MIXED, -1 = neither."""
    has_cjk = bool(_CJK_RE.search(text))
    has_en = bool(_EN_WORD2_RE.search(text))
    if has_cjk and not has_en:
        return 0
    if has_en and not has_cjk:
        return 1
    if has_cjk and has_en:
        return 2
    return -1


def is_en_cartridge_beat(text: str, cart: AlphaBPECartridge) -> bool:
    """Route label used for training/eval: non-CJK-dominant, cartridge-encodable, has an EN word."""
    return bool(text) and (not is_cjk_dominant(text)) and bool(_EN_WORD2_RE.search(text)) and cart.is_encodable(text)


def extract_en_copy_entities(ctx: str, ref: str, cart: Optional[AlphaBPECartridge] = None, rare_max_count: int = 3) -> List[str]:
    """Context-present copy targets in an EN reference beat: numbers, acronyms (>= 2 upper),
    capitalised words, and rare words (prior unigram count <= ``rare_max_count`` or OOV)."""
    if not ctx or not ref:
        return []
    ctx_toks = set(_ENT_TOKEN_RE.findall(ctx))
    out: List[str] = []
    prior = cart.prior if cart is not None else None
    for tok in _ENT_TOKEN_RE.findall(ref):
        if tok not in ctx_toks or tok in out:
            continue
        is_num = tok[0].isdigit()
        is_acr = len(tok) >= 2 and tok.isupper()
        is_cap = tok[0].isupper() and len(tok) >= 2 and (tok not in _CAP_STOPWORDS)
        is_rare = False
        if prior is not None and tok.isalpha() and len(tok) >= 3:
            wi = prior.word_to_id.get(tok.lower())
            is_rare = wi is None or prior.uni_counts[wi] <= int(rare_max_count)
        if is_num or is_acr or is_cap or is_rare:
            out.append(tok)
    return out


def _token_present(tok: str, text: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(tok) + r"(?![A-Za-z0-9])", text) is not None


# ---------------------------------------------------------------------------
# Eval pack
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_v46_eval_pack(
    val_pairs: Sequence[Tuple[str, str]],
    encoder: Any,
    tokenizer: Any,
    whitener: Any,
    cart: Optional[AlphaBPECartridge],
    device: torch.device,
    max_zh: int = 200,
    max_en: int = 200,
    max_gate: int = 300,
    max_canvas_len_zh: int = 16,
    max_canvas_len_en: int = 20,
) -> Dict[str, Any]:
    """Split held-out (ctx, target) turns into beats (same bilingual chunker as training) and encode them.

    Returns per-bucket dicts ``{"texts", "ctx", "z_raw", "z_wht", "z_macro_wht"}`` for ``zh``, ``en``,
    ``gate_pure_zh``, ``gate_pure_en``, ``gate_mixed``.
    """
    buckets: Dict[str, Dict[str, List[str]]] = {
        k: {"texts": [], "ctx": [], "parent": []} for k in ("zh", "en", "gate_pure_zh", "gate_pure_en", "gate_mixed")
    }
    caps = {"zh": max_zh, "en": max_en, "gate_pure_zh": max_gate, "gate_pure_en": max_gate, "gate_mixed": max_gate}
    for ctx, tgt in val_pairs:
        chunks = split_into_bilingual_micro_chunks(tgt, tokenizer, 10, 12, 28, 36)
        for k, ck in enumerate(chunks):
            if not ck.strip():
                continue
            c_ctx = (ctx or "") + "".join(chunks[:k])
            sel: List[str] = []
            if cart is not None and is_en_cartridge_beat(ck, cart) and cart.n_slots(ck) <= max_canvas_len_en:
                sel.append("en")
            elif is_cjk_dominant(ck) and len(tokenizer.encode(ck, add_special_tokens=False)) <= max_canvas_len_zh:
                sel.append("zh")
            lang = classify_beat_lang(ck)
            if lang == 0:
                sel.append("gate_pure_zh")
            elif lang == 1 and (cart is None or cart.is_encodable(ck)):
                sel.append("gate_pure_en")
            elif lang == 2:
                sel.append("gate_mixed")
            for b in sel:
                if len(buckets[b]["texts"]) < caps[b]:
                    buckets[b]["texts"].append(ck)
                    buckets[b]["ctx"].append(c_ctx)
                    buckets[b]["parent"].append(tgt)
    pack: Dict[str, Any] = {}
    for name, bk in buckets.items():
        n = len(bk["texts"])
        if n == 0:
            pack[name] = {"texts": [], "ctx": [], "z_raw": None, "z_wht": None, "z_macro_wht": None}
            continue
        _, _, _, z_raw = encode_texts_dual_raw(bk["texts"], encoder, tokenizer, max_len=64, batch_size=64, device=device)
        _, _, _, z_par = encode_texts_dual_raw(bk["parent"], encoder, tokenizer, max_len=120, batch_size=64, device=device)
        z_raw = z_raw.to(device)
        pack[name] = {
            "texts": list(bk["texts"]),
            "ctx": list(bk["ctx"]),
            "z_raw": z_raw,
            "z_wht": whitener.whiten(z_raw).float(),
            "z_macro_wht": whitener.whiten(z_par.to(device)).float(),
        }
    return pack


# ---------------------------------------------------------------------------
# Decoding helpers
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def unadapted_base(model: CartridgeLeftBrainV46) -> Iterator[None]:
    """Temporarily swap every ``LoRALinear`` back to its frozen ``nn.Linear`` (pure #098 graph)."""
    swaps: List[Tuple[Any, str, Any]] = []
    try:
        for full, mod in list(model._lora.items()) + list(model._lora_len.items()):
            root_name, sub = full.split(".", 1)
            root = getattr(model, root_name)
            _set_submodule(root, sub, mod.base)
            swaps.append((root, sub, mod))
        yield
    finally:
        for root, sub, mod in reversed(swaps):
            _set_submodule(root, sub, mod)


def _coarse_pair(z_wht: torch.Tensor, k: int, basis: PrincipalSubspaceBasis, whitener: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    k_eff = max(1, min(int(k), int(basis.d_z)))
    if k_eff >= int(basis.d_z):
        return whitener.to_left_brain_pair(z_wht)
    zr, zw, _ = basis.truncate_and_lift(z_wht, k_eff, whitener)
    return zr, zw


@torch.no_grad()
def _decode_v46(
    model: CartridgeLeftBrainV46,
    encoder: Any,
    tokenizer: Any,
    z_raw: torch.Tensor,
    z_wht: torch.Tensor,
    ctx_texts: Sequence[str],
    k_mode: int,
    is_en: Optional[bool],
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Batched ``model.sample_beats`` with real prefix ctx + active-ctx pointer (char-level a_ids)."""
    pad_id = int(tokenizer.pad_token_id)
    n = int(z_raw.size(0))
    bs = max(1, int(cfg["batch_size"]))
    texts: List[str] = []
    routes: List[bool] = []
    word_lens: List[int] = []
    for s0 in range(0, n, bs):
        s1 = min(n, s0 + bs)
        sub_ctx = [str(ctx_texts[i]) if ctx_texts[i] else " " for i in range(s0, s1)]
        pfx_ids, _ = pack_id_sequences(
            [encode_raw_char_ids(t, tokenizer, max_len=int(cfg["max_ctx_len"]), from_tail=True) for t in sub_ctx],
            max_len=int(cfg["max_ctx_len"]),
            pad_id=pad_id,
        )
        ctx_tokens, ctx_mask = encode_ctx_batch(encoder, pfx_ids, pad_id, device)
        act_ids, _ = pack_real_active_ctx_ids(sub_ctx, tokenizer, max_active_len=int(cfg["max_active_len"]))
        a_tokens, _, a_mask = encode_real_active_ctx(encoder, act_ids, pad_id, device)
        a_ids = _slice_active_ids(act_ids, a_mask, pad_id, device)
        b = s1 - s0
        en_t = None if is_en is None else torch.full((b,), bool(is_en), dtype=torch.bool, device=device)
        out = model.sample_beats(
            z_raw[s0:s1].to(device),
            z_wht[s0:s1].to(device),
            encoder,
            k_mode=torch.full((b,), int(k_mode), dtype=torch.long, device=device),
            is_en=en_t,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            k_candidates=int(cfg["k_candidates"]),
            num_rounds=int(cfg["num_rounds"]),
            ode_steps_per_round=int(cfg["ode_steps_per_round"]),
            warm_start_t=float(cfg["warm_start_t"]),
            canvas_margin=int(cfg["canvas_margin"]),
            max_canvas_len_zh=int(cfg["max_canvas_len_zh"]),
            max_canvas_len_en=int(cfg["max_canvas_len_en"]),
            seed=int(cfg["seed"]) + s0,
            prior_weight=float(cfg["prior_weight"]),
        )
        texts.extend(out["gen_text"])
        routes.extend(out["route"])
        if out["gen_word_lens"] is not None:
            word_lens.extend(int(x) for x in out["gen_word_lens"].tolist())
        else:
            word_lens.extend([0] * b)
    return {"texts": texts, "routes": routes, "word_lens": word_lens}


def _reencode(texts: Sequence[str], encoder: Any, tokenizer: Any, device: torch.device) -> torch.Tensor:
    return _encode_raw_z_god(list(texts), encoder, tokenizer, max_len=128, batch_size=32, device=device)


def _sem_metrics(reenc: torch.Tensor, gt_raw: torch.Tensor) -> Tuple[float, float]:
    n = int(gt_raw.size(0))
    rt = float(F.cosine_similarity(reenc.float(), gt_raw.float(), dim=-1, eps=1e-6).mean().item()) if n else 0.0
    if n == 0:
        return rt, 0.0
    sim = F.normalize(reenc.float(), dim=-1, eps=1e-8) @ F.normalize(gt_raw.float(), dim=-1, eps=1e-8).t()
    r1 = float((sim.argmax(dim=-1) == torch.arange(n, device=sim.device)).float().mean().item())
    return rt, r1


def _r4(x: float) -> float:
    return round(float(x), 4)


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
@torch.no_grad()
def _gate1_zh_exact(model, encoder, tokenizer, pack, cfg, device, ref_model=None) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    zh = pack["zh"]
    res: Dict[str, Any] = {"n_items": len(zh["texts"])}
    # (a) bit-exactness on a forward slice: zh_exact vs the unadapted base graph (or a provided ref model)
    # Bug fix (#127 audit): Previously (1) `ref_model` bypassed checking `length_predictor` against
    # `unadapted_base(model)`, and (2) `ctx_tokens=None` left `ctx_proj` (a LoRA-wrapped linear)
    # unverified. Method: always include dummy `ctx_tokens` and check `length_predictor` against
    # `unadapted_base(model)` even when `ref_model` is provided. Caveat: `ref_model` must be on `device`.
    n_be = min(int(cfg["bit_exact_n"]), len(zh["texts"])) if zh["texts"] else 0
    if n_be > 0:
        g = torch.Generator().manual_seed(int(cfg["seed"]))
        L = int(cfg["max_canvas_len_zh"])
        z_t = torch.randn((n_be, L, int(model.base.vocab_size)), generator=g).to(device)
        t = torch.rand((n_be,), generator=g).to(device)
        cm = torch.ones((n_be, L), device=device)
        zw = zh["z_wht"][:n_be].to(device)
        ctx_be = torch.randn((n_be, 4, int(model.base.d_ctx)), generator=g).to(device)
        ctx_m_be = torch.ones((n_be, 4), dtype=torch.bool, device=device)
        p_ad, gl_ad, _ = model("zh_exact", z_t, t, cm, zw, ctx_tokens=ctx_be, ctx_mask=ctx_m_be)
        lp_ad = model.length_predictor(zw, ctx_tokens=ctx_be, ctx_mask=ctx_m_be) if model.length_predictor is not None else None
        with unadapted_base(model):
            p_un, gl_un, _ = model.base(z_t, t, cm, zw, ctx_tokens=ctx_be, ctx_mask=ctx_m_be)
            lp_rf = model.length_predictor(zw, ctx_tokens=ctx_be, ctx_mask=ctx_m_be) if model.length_predictor is not None else None
        if ref_model is not None:
            p_rf, gl_rf, _ = ref_model(z_t, t, cm, zw, ctx_tokens=ctx_be, ctx_mask=ctx_m_be)
            ok = bool(torch.equal(p_ad, p_rf)) and bool(torch.equal(gl_ad, gl_rf))
            ok = ok and bool(torch.equal(p_ad, p_un)) and bool(torch.equal(gl_ad, gl_un))
        else:
            ok = bool(torch.equal(p_ad, p_un)) and bool(torch.equal(gl_ad, gl_un))
        if lp_ad is not None and lp_rf is not None:
            ok = ok and bool(torch.equal(lp_ad, lp_rf))
        res["bit_exact_ok"] = ok
        res["bit_exact_n"] = n_be
    else:
        res["bit_exact_ok"] = True
        res["bit_exact_n"] = 0
    rows: List[Dict[str, str]] = []
    if not zh["texts"]:
        res.update({"CharAcc": 0.0, "EntRec": 0.0, "LenMAE": 0.0, "RT_cos": 0.0, "SemR@1": 0.0})
        return res, rows
    dec = _decode_v46(model, encoder, tokenizer, zh["z_raw"], zh["z_wht"], zh["ctx"], 0, False, cfg, device)
    gen = dec["texts"]
    reenc = _reencode(gen, encoder, tokenizer, device)
    rt, r1 = _sem_metrics(reenc, zh["z_raw"])
    ca = lm = 0.0
    for g_t, t_t in zip(gen, zh["texts"]):
        gi = tokenizer.encode(g_t, add_special_tokens=False)
        ti = tokenizer.encode(t_t, add_special_tokens=False)
        ca += aligned_content_acc(gi, ti, tokenizer)
        lm += abs(len(gi) - len(ti))
    n = len(gen)
    ent = compute_context_entity_recall(gen, zh["texts"], zh["ctx"])
    res.update({
        "CharAcc": _r4(ca / n), "EntRec": _r4(ent["entity_recall"]), "LenMAE": round(lm / n, 3),
        "RT_cos": _r4(rt), "SemR@1": _r4(r1),
    })
    rows = [{"bucket": "zh_exact", "ref": t, "pred": p} for t, p in zip(zh["texts"], gen)][: int(cfg["showcase_n"])]
    return res, rows


def _normalize_gta_eval(
    gta_eval: Dict[str, Any], k0: int, basis: PrincipalSubspaceBasis, whitener: Any, device: torch.device
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
    """Normalize either canonical `val_gta_eval_pack.pt` or a pre-built dict into `(zr, zw, src)`."""
    if "beat_texts" in gta_eval and gta_eval["beat_texts"]:
        texts = list(gta_eval["beat_texts"])
        ctx = list(gta_eval.get("beat_ctxs", [""] * len(texts)))
        gt_raw = gta_eval["gt_z_raw"].to(device, torch.float32)
        v6_wht = gta_eval["v6_tf_fused_z_wht"].to(device, torch.float32)
        zr, zw = _coarse_pair(v6_wht, k0, basis, whitener)
        return zr, zw, {"texts": texts, "ctx": ctx, "gt_z_raw": gt_raw, "z_raw": gt_raw}
    if gta_eval.get("texts"):
        zr = gta_eval["z_raw"].to(device, torch.float32)
        zw = gta_eval["z_wht"].to(device, torch.float32)
        gt_raw = gta_eval.get("gt_z_raw", gta_eval["z_raw"]).to(device, torch.float32)
        return zr, zw, {"texts": list(gta_eval["texts"]), "ctx": list(gta_eval["ctx"]), "gt_z_raw": gt_raw, "z_raw": gt_raw}
    return None


@torch.no_grad()
def _gate2_zh_coarse(model, encoder, tokenizer, pack, basis, whitener, cfg, device, gta_eval=None):
    zh = pack["zh"]
    out: Dict[str, Any] = {}
    rows: List[Dict[str, str]] = []
    k0 = int(cfg["coarse_ks"][0])
    conds: List[Tuple[str, torch.Tensor, torch.Tensor, Dict[str, Any]]] = []
    if zh["texts"]:
        for k in cfg["coarse_ks"]:
            zr, zw = _coarse_pair(zh["z_wht"], int(k), basis, whitener)
            conds.append((f"k{int(k)}", zr, zw, zh))
    if gta_eval is not None:
        norm_gta = _normalize_gta_eval(gta_eval, k0, basis, whitener, device)
        if norm_gta is not None:
            conds.append(("v6_tf_fused_k128", norm_gta[0], norm_gta[1], norm_gta[2]))
    for name, zr, zw, src in conds:
        n = len(src["texts"])
        dec = _decode_v46(model, encoder, tokenizer, zr, zw, src["ctx"], 1, False, cfg, device)
        reenc = _reencode(dec["texts"], encoder, tokenizer, device)
        gt_raw = src.get("gt_z_raw", src["z_raw"]).to(device)
        rt, r1 = _sem_metrics(reenc, gt_raw)
        lm = sum(
            abs(len(tokenizer.encode(g, add_special_tokens=False)) - len(tokenizer.encode(t, add_special_tokens=False)))
            for g, t in zip(dec["texts"], src["texts"])
        ) / max(1, n)
        m: Dict[str, Any] = {"n_items": n, "RT_cos": _r4(rt), "SemR@1": _r4(r1), "LenMAE": round(lm, 3)}
        # Bug fix (#127 audit): Previously condition-swap (1) swapped `src["ctx"]` alongside `zr/zw`,
        # defeating the anti-collapse test because a context-copying decoder would still score high
        # SwapWin, and (2) logged GT `Swap_Delta` under `CondSwap` instead of condition-level swap
        # accuracy vs `zr`. Method: keep original `src["ctx"]` unswapped (matching v4.4/v4.5 and
        # probe_runner.py), shift seed by +1000, and compute both GT (`SwapWin`/`SwapDelta`) and
        # coarse-condition (`CondSwap`/`CondSwapDelta`) swap metrics. Caveat: `gta_eval` must pass
        # ground-truth `gt_z_raw` separately from the degraded v6 condition `z_raw`/`z_wht`.
        if n >= 2:
            sw = build_swap_indices(n).to(device)
            sw_cfg = {**cfg, "seed": int(cfg["seed"]) + 1000}
            dec_sw = _decode_v46(model, encoder, tokenizer, zr[sw], zw[sw], src["ctx"], 1, False, sw_cfg, device)
            sw_reenc = _reencode(dec_sw["texts"], encoder, tokenizer, device)
            sm_gt = compute_condition_swap_metrics(sw_reenc, gt_raw, gt_raw[sw])
            sm_cond = compute_condition_swap_metrics(sw_reenc, zr, zr[sw])
            m["SwapWin"] = sm_gt["Swap_WinRate_pct"]
            m["SwapDelta"] = sm_gt["Swap_Delta"]
            m["CondSwap"] = sm_cond["Swap_WinRate_pct"]
            m["CondSwapDelta"] = sm_cond["Swap_Delta"]
        else:
            m["SwapWin"], m["SwapDelta"], m["CondSwap"], m["CondSwapDelta"] = 0.0, 0.0, 0.0, 0.0
        # zero-mean baseline: a condition-blind decoder would retrieve as well from the PCA mean
        zm_raw, zm_wht = build_zero_mean_baseline(basis, whitener, n)
        dec_zm = _decode_v46(model, encoder, tokenizer, zm_raw.to(device), zm_wht.to(device), src["ctx"], 1, False, cfg, device)
        m["ZM_R@1"] = _r4(_sem_metrics(_reencode(dec_zm["texts"], encoder, tokenizer, device), gt_raw)[1])
        out[name] = m
        if name == f"k{k0}":
            rows = [{"bucket": "zh_coarse", "ref": t, "pred": p} for t, p in zip(src["texts"], dec["texts"])][: int(cfg["showcase_n"])]
    return out, rows


@torch.no_grad()
def _gate345_en(model, encoder, tokenizer, pack, basis, whitener, cart, cfg, device):
    en = pack["en"]
    g3: Dict[str, Any] = {}
    g4: Dict[str, Any] = {}
    g5: Dict[str, Any] = {}
    rows: List[Dict[str, str]] = []
    k0 = int(cfg["coarse_ks"][0])
    if not en["texts"] or not model.en_available:
        empty = {"n_items": 0}
        return {"en_k1024": empty, f"en_k{k0}": empty}, {"en_k1024": empty, f"en_k{k0}": empty}, {"n_items": 0, "EnEntRec": 0.0, "n_entities": 0}, rows
    lex = load_en_lexicon()
    conds = [("en_k1024", 0, en["z_raw"], en["z_wht"])]
    zr, zw = _coarse_pair(en["z_wht"], k0, basis, whitener)
    conds.append((f"en_k{k0}", 1, zr, zw))
    for name, km, c_raw, c_wht in conds:
        dec = _decode_v46(model, encoder, tokenizer, c_raw, c_wht, en["ctx"], km, True, cfg, device)
        gen = dec["texts"]
        n = len(gen)
        rt, r1 = _sem_metrics(_reencode(gen, encoder, tokenizer, device), en["z_raw"])
        inv = olex_ok = olex_tot = ls = lc = 0.0
        om = {"chrF": 0.0, "OrderRet": 0.0, "WordBigramF1": 0.0, "WordRepeatRate": 0.0, "WordOmitRate": 0.0}
        for g_t, t_t, c_t in zip(gen, en["texts"], en["ctx"]):
            allow = extract_allowlist_words([c_t]) if c_t else frozenset()
            inv += score_english_lexicon_validity(g_t, allowlist=allow, lexicon=lex)[0]
            for w in iter_prior_words(g_t):
                if len(w) < 2:
                    continue
                olex_tot += 1
                olex_ok += float((cart.prior is not None and w in cart.prior.word_to_id) or w in lex or w in allow)
            ls += abs(cart.n_slots(g_t) - cart.n_slots(t_t))
            lc += abs(len(g_t) - len(t_t))
            wm = compute_word_order_metrics(g_t, t_t)
            om["chrF"] += compute_chrf(g_t, t_t)
            om["OrderRet"] += wm["order_ret"]
            om["WordBigramF1"] += wm["word_bigram_f1"]
            om["WordRepeatRate"] += wm["word_repeat_rate"]
            om["WordOmitRate"] += wm["word_omit_rate"]
        g3[name] = {
            "n_items": n,
            "EnValid_pct": round(100.0 * (1.0 - inv / max(1, n)), 2),
            "OmniLexValid_pct": round(100.0 * olex_ok / max(1.0, olex_tot), 2),
            "RT_cos": _r4(rt),
            "SemR@1": _r4(r1),
            "LenMAE_slots": round(ls / max(1, n), 3),
            "LenMAE_chars": round(lc / max(1, n), 3),
        }
        g4[name] = {"n_items": n, **{k: _r4(v / max(1, n)) for k, v in om.items()}}
        bucket = "en_exact" if km == 0 else "en_coarse"
        rows.extend([{"bucket": bucket, "ref": t, "pred": p} for t, p in zip(en["texts"], gen)][: int(cfg["showcase_n"])])
        if name == "en_k1024":
            hits = tot = 0
            items = 0
            for g_t, t_t, c_t in zip(gen, en["texts"], en["ctx"]):
                ents = extract_en_copy_entities(c_t, t_t, cart)
                if not ents:
                    continue
                items += 1
                tot += len(ents)
                hits += sum(1 for e in ents if _token_present(e, g_t))
            g5 = {"n_items": items, "n_entities": tot, "n_hits": hits, "EnEntRec": _r4(hits / tot) if tot else 0.0}
    return g3, g4, g5, rows


@torch.no_grad()
def _gate6_lang(model, pack, basis, whitener, cfg, device) -> Dict[str, Any]:
    zh, en, mx = pack["gate_pure_zh"], pack["gate_pure_en"], pack["gate_mixed"]
    out: Dict[str, Any] = {"n_pure_zh": len(zh["texts"]), "n_pure_en": len(en["texts"]), "n_mixed": len(mx["texts"])}
    k0 = int(cfg["coarse_ks"][0])
    g = torch.Generator().manual_seed(int(cfg["seed"]) + 6)

    def _views(z_wht: torch.Tensor) -> Dict[str, torch.Tensor]:
        zc = _coarse_pair(z_wht, k0, basis, whitener)[1]
        return {"clean_k1024": z_wht, f"coarse_k{k0}": zc, "noisy_coarse_cos065": noisy_coarse_augment(zc, 0.65, generator=g)}

    vz = _views(zh["z_wht"]) if zh["texts"] else None
    ve = _views(en["z_wht"]) if en["texts"] else None
    vm = _views(mx["z_wht"]) if mx["texts"] else None
    for cname in ("clean_k1024", f"coarse_k{k0}", "noisy_coarse_cos065"):
        r_zh = model.gate.route(vz[cname].to(device)) if vz is not None else torch.zeros(0, dtype=torch.bool)
        r_en = model.gate.route(ve[cname].to(device)) if ve is not None else torch.zeros(0, dtype=torch.bool)
        n_pure = int(r_zh.numel() + r_en.numel())
        correct = int((~r_zh).sum().item() + r_en.sum().item())
        m: Dict[str, Any] = {
            "binary_acc_pct": round(100.0 * correct / max(1, n_pure), 2),
            "pure_zh_fp_pct": round(100.0 * float(r_zh.float().mean().item()), 2) if r_zh.numel() else 0.0,
            "pure_en_recall_pct": round(100.0 * float(r_en.float().mean().item()), 2) if r_en.numel() else 0.0,
        }
        if vm is not None:
            m["mixed_to_en_pct"] = round(100.0 * float(model.gate.route(vm[cname].to(device)).float().mean().item()), 2)
        else:
            m["mixed_to_en_pct"] = 0.0
        out[cname] = m
    return out


@torch.no_grad()
def _mixed_showcase(model, encoder, tokenizer, pack, cfg, device) -> List[Dict[str, str]]:
    zh, en = pack["zh"], pack["en"]
    h = max(1, int(cfg["showcase_n"]) // 2)
    nz, ne = min(h, len(zh["texts"])), min(h, len(en["texts"]) if model.en_available else 0)
    if nz + ne == 0:
        return []
    texts = zh["texts"][:nz] + en["texts"][:ne]
    ctx = zh["ctx"][:nz] + en["ctx"][:ne]
    zr = torch.cat([t for t in (zh["z_raw"][:nz] if nz else None, en["z_raw"][:ne] if ne else None) if t is not None])
    zw = torch.cat([t for t in (zh["z_wht"][:nz] if nz else None, en["z_wht"][:ne] if ne else None) if t is not None])
    dec = _decode_v46(model, encoder, tokenizer, zr, zw, ctx, 0, None if model.en_available else False, cfg, device)
    return [
        {"bucket": "mixed_batch", "ref": t, "pred": p, "route": "en" if r else "zh"}
        for t, p, r in zip(texts, dec["texts"], dec["routes"])
    ]


def compute_verdict_gates_v46(
    payload: Dict[str, Any], step0_ref: Optional[Dict[str, Any]] = None, thresholds: Optional[Dict[str, float]] = None
) -> Dict[str, bool]:
    th = {**V46_THRESHOLDS, **(thresholds or {})}
    g1, g2, g3, g4, g5, g6 = (payload.get(f"gate{i}", {}) for i in range(1, 7))
    k0 = int(payload.get("config", {}).get("coarse_ks", V46_EVAL_DEFAULTS["coarse_ks"])[0])
    kc = f"k{k0}"
    v: Dict[str, bool] = {}
    v["g1_zh_exact_bit_exact"] = bool(g1.get("bit_exact_ok", False))
    if step0_ref is not None and "gate1" in step0_ref:
        v["g1_zh_exact_no_regression"] = float(g1.get("RT_cos", 0.0)) >= float(step0_ref["gate1"].get("RT_cos", 0.0)) - th["g1_rt_regress_tol"]
    else:
        v["g1_zh_exact_no_regression"] = v["g1_zh_exact_bit_exact"]
    c = g2.get(kc, {})
    if step0_ref is not None and kc in step0_ref.get("gate2", {}):
        v["g2_zh_coarse_rt_not_worse"] = float(c.get("RT_cos", 0.0)) >= float(step0_ref["gate2"][kc].get("RT_cos", 0.0)) - th["g2_rt_regress_tol"]
    else:
        v["g2_zh_coarse_rt_not_worse"] = bool(c)
    v["g2_zh_coarse_swap_win"] = float(c.get("SwapWin", 0.0)) >= th["g2_swap_win_min_pct"]
    v["g3_en_valid_k1024"] = float(g3.get("en_k1024", {}).get("EnValid_pct", 0.0)) >= th["g3_en_valid_k1024_min_pct"]
    v["g3_en_valid_coarse"] = float(g3.get(f"en_{kc}", {}).get("EnValid_pct", 0.0)) >= th["g3_en_valid_k128_min_pct"]
    e4 = g4.get("en_k1024", {})
    v["g4_en_order_ret"] = float(e4.get("OrderRet", 0.0)) >= th["g4_order_ret_min"]
    v["g4_en_no_word_stutter"] = bool(e4.get("n_items", 0)) and float(e4.get("WordRepeatRate", 1.0)) <= th["g4_word_repeat_max"]
    v["g5_en_pointer_copy"] = float(g5.get("EnEntRec", 0.0)) >= th["g5_en_ent_rec_min"]
    nz = g6.get("noisy_coarse_cos065", {})
    v["g6_lang_gate_noisy_acc"] = float(nz.get("binary_acc_pct", 0.0)) >= th["g6_noisy_acc_min_pct"]
    v["g6_lang_gate_pure_zh_fp"] = bool(nz) and float(nz.get("pure_zh_fp_pct", 100.0)) <= th["g6_pure_zh_fp_max_pct"]
    v["all_passed"] = all(v.values())
    return v


@torch.no_grad()
def evaluate_v46_six_gates(
    model: CartridgeLeftBrainV46,
    encoder: Any,
    tokenizer: Any,
    pack: Dict[str, Any],
    basis: PrincipalSubspaceBasis,
    whitener: Any,
    device: torch.device,
    cfg: Optional[Dict[str, Any]] = None,
    step: int = 0,
    step0_ref: Optional[Dict[str, Any]] = None,
    ref_model: Optional[Any] = None,
    gta_eval: Optional[Dict[str, Any]] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run all 6 gates on an eval pack (``build_v46_eval_pack``) and return a JSON-able payload."""
    c = {**V46_EVAL_DEFAULTS, **(cfg or {})}
    t0 = time.perf_counter()
    was_training = model.training
    prev_mode = model.mode
    model.eval()
    try:
        g1, rows1 = _gate1_zh_exact(model, encoder, tokenizer, pack, c, device, ref_model=ref_model)
        g2, rows2 = _gate2_zh_coarse(model, encoder, tokenizer, pack, basis, whitener, c, device, gta_eval=gta_eval)
        g3, g4, g5, rows_en = _gate345_en(model, encoder, tokenizer, pack, basis, whitener, model.cart, c, device) if model.cart is not None else (
            {"en_k1024": {"n_items": 0}}, {"en_k1024": {"n_items": 0}}, {"n_items": 0, "EnEntRec": 0.0, "n_entities": 0}, []
        )
        g6 = _gate6_lang(model, pack, basis, whitener, c, device)
        rows_mix = _mixed_showcase(model, encoder, tokenizer, pack, c, device)
    finally:
        model.set_mode(prev_mode if (prev_mode != "en" or model.en_available) else "zh_exact")
        model.train(was_training)
    payload: Dict[str, Any] = {
        "step": int(step),
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()},
        "gate1": g1,
        "gate2": g2,
        "gate3": g3,
        "gate4": g4,
        "gate5": g5,
        "gate6": g6,
        "showcase": rows1 + rows2 + rows_en + rows_mix,
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }
    payload["verdict_gates"] = compute_verdict_gates_v46(payload, step0_ref, thresholds)
    return payload


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _esc(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", "\\n")


def _delta(cur: Any, ref: Any) -> str:
    if isinstance(cur, bool) or not isinstance(cur, (int, float)) or not isinstance(ref, (int, float)) or isinstance(ref, bool):
        return ""
    d = float(cur) - float(ref)
    return f"{d:+.4f}" if math.isfinite(d) else ""


def _table(title: str, cur: Dict[str, Any], ref: Optional[Dict[str, Any]]) -> List[str]:
    lines = [f"**{title}**", "", "| metric | value | Δ vs step0 |", "|---|---|---|"]
    for k, v in cur.items():
        if isinstance(v, dict):
            continue
        rv = ref.get(k) if isinstance(ref, dict) else None
        lines.append(f"| {_esc(k)} | {_esc(v)} | {_delta(v, rv)} |")
    lines.append("")
    return lines


def format_v46_markdown_report(payload: Dict[str, Any], step0_ref: Optional[Dict[str, Any]] = None) -> str:
    """Scannable Markdown report of a 6-gate payload (Δ columns vs ``step0_ref`` when given)."""
    s0 = step0_ref or {}
    out: List[str] = [f"# Phase 4 v4.6 Cartridge Left Brain — 6-Gate Report (step {payload.get('step', 0)})", ""]
    vg = payload.get("verdict_gates", {})
    out += ["## Verdict", "", "| gate | pass |", "|---|---|"]
    out += [f"| {_esc(k)} | {'✅' if v else '❌'} |" for k, v in vg.items()]
    out.append("")
    names = {
        "gate1": "Gate 1 — zh_exact (k=1024, frozen #098)",
        "gate2": "Gate 2 — zh_coarse (coarse_lora)",
        "gate3": "Gate 3 — EN lexical",
        "gate4": "Gate 4 — EN order / fluency",
        "gate5": "Gate 5 — EN pointer copy",
        "gate6": "Gate 6 — language gate",
    }
    for gk, title in names.items():
        cur = payload.get(gk, {})
        ref = s0.get(gk, {}) if isinstance(s0, dict) else {}
        out += [f"## {title}", ""]
        flat = {k: v for k, v in cur.items() if not isinstance(v, dict)}
        if flat:
            out += _table("summary", flat, ref)
        for sub, sv in cur.items():
            if isinstance(sv, dict):
                out += _table(sub, sv, ref.get(sub) if isinstance(ref, dict) else None)
    show = payload.get("showcase", [])
    if show:
        out += ["## Qualitative showcase", "", "| bucket | route | ref | pred |", "|---|---|---|---|"]
        for r in show:
            out.append(f"| {_esc(r.get('bucket', ''))} | {_esc(r.get('route', ''))} | {_esc(r.get('ref', ''))} | {_esc(r.get('pred', ''))} |")
        out.append("")
    out.append(f"_eval_seconds: {payload.get('eval_seconds', 0)}_")
    return "\n".join(out) + "\n"
