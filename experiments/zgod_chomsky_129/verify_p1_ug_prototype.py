#!/usr/bin/env python3
"""End-to-End Structural Training & Dual-Gate Falsification for P1-UG Role-Frame Prototype (#133).

Executes Epic #129 Step-1 Minimal Falsifiable Prototype on Apple Silicon MPS / CPU:
  1. Strict Zero-Leakage Bilingual Structural Dataset Builder (#076 Guardrail):
     - Programmatically extracts the Hard Blacklist of ALL benchmark sentences, ZH content spans,
       target verbs, and EN content words/tags from `#132` (`T1..T5`) and asserts `0` overlap.
     - Audits `#080` / `#132` surface shortcuts (`lex_char_bigram` & `surface_rel_pos`) on a
       validation sample before training, proving surface shortcuts fail (`<= 55%`).
  2. Two-Pass Chomskyan Constituent Isolation + Non-Saturating Multi-Task Training:
     - Calibrates frozen `mu_{zh,en}_span` and frozen top-64 PCA/SVD `W_concept_weight` once on
       isolated frozen `P1 v3` `z_god` vectors of `#133` training constituents + filtered wild
       short spans from `--wild_corpus_path` (zero trainable `1024x1024` rotation overfitting,
       zero full-sentence cross-argument self-attention smearing).
     - `loss_tok_role`: token role CE + predicate head BCE + role-attention span alignment.
     - `loss_pol`: non-vanishing `BCEWithLogitsLoss` on raw `frame_polarity_logits` + `0.25 *
       SmoothL1` on `frame_polarity = tanh(0.5 * logit)` across verbal & copular negations.
     - `loss_equiv`: `1 - frame_set_cosine` positive equivalence + in-batch proposition InfoNCE.
     - `loss_hsub_keep`: `2.0 * MSE(h_sub_cur, h_sub_frozen)` + `0.5 * MSE(h_tok_act, h_tok_froz)`.
  3. Hard Gate A — Zero-Shot Evaluation on Unmodified `#132` (`T1..T5`) + `32-D h_sub` Fidelity.
  4. Hard Gate B — Prototype-Assisted `FrameNATRealizerProbe` (#097 Parallel NAT Realization):
     - Balanced all-entity (`0..63`, even & odd) training triple coverage (`>= 15` Agent & `>= 15`
       Patient occurrences per entity, `0` overlap with held-out triples) + `64-D` `W_concept`
       lexical prototype readout head (`nat_steps=900`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.zgod_chomsky_129 import p1v3_crosslingual_proposition_probe as probe132

try:
    import experiments.zgod_chomsky_129.p1_ug_role_frame_model_task_133 as ug_mod
except ImportError:
    import experiments.zgod_chomsky_129.p1_ug_role_frame_model as ug_mod

from model.phase1_charencoder_v3_cuda import (
    HolographicCharEncoderV3CUDA,
    _fp32_autocast_ctx,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    DEFAULT_CORPUS_CANDIDATES,
    _cosine_lr,
    load_frozen_phase1_v3_encoder,
    pack_id_sequences,
    set_seed,
)

DEFAULT_WILD_CORPUS_PATH: str = (
    "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/"
    "scratch/corpus_planb_50k.jsonl"
)

_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"[，。；、！？：,.!?;:\n\t]+")
_LEADING_EN_DET_RE = re.compile(r"^(?:the|a|an)\s+", flags=re.IGNORECASE)

# Closed-class English grammatical function words permitted across any English grammar template
CLOSED_CLASS_EN_FUNC_WORDS: FrozenSet[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "was",
        "were",
        "is",
        "are",
        "be",
        "been",
        "by",
        "not",
        "does",
        "did",
        "do",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "up",
        "off",
        "down",
        "this",
        "that",
        "fail",
        "fails",
    }
)

# Closed-class Chinese grammatical morphemes (voice, negation, aspect, demonstratives)
CLOSED_CLASS_ZH_GRAMMAR_TOKENS: FrozenSet[str] = frozenset(
    {
        "被",
        "把",
        "给",
        "所",
        "了",
        "的",
        "不",
        "并非",
        "并不是",
        "不是",
        "并非不",
        "并不是不",
        "不是不",
        "并非未",
        "并非没有",
        "未",
        "没有",
        "该",
        "这条",
        "这项",
        "那串",
    }
)


# ---------------------------------------------------------------------------
# 1. Disjoint Zero-Leakage Bilingual Lexicon for #133
# ---------------------------------------------------------------------------

# (zh_name, en_name, needs_en_article)
TRAIN_ENTITY_BANK: Tuple[Tuple[str, str, bool], ...] = (
    # People & professions (20)
    ("面包师", "baker", True),
    ("木匠", "carpenter", True),
    ("裁缝", "tailor", True),
    ("园丁", "gardener", True),
    ("矿工", "miner", True),
    ("渔夫", "angler", True),
    ("牧羊人", "shepherd", True),
    ("钟表匠", "watchmaker", True),
    ("雕塑师", "sculptor", True),
    ("小提琴手", "violinist", True),
    ("舞者", "dancer", True),
    ("魔术师", "magician", True),
    ("药剂师", "pharmacist", True),
    ("建筑师", "architect", True),
    ("会计师", "accountant", True),
    ("图书员", "librarian", True),
    ("陶艺师", "potter", True),
    ("园艺师", "horticulturist", True),
    ("外交官", "diplomat", True),
    ("登山者", "climber", True),
    # Animals & organisms (16)
    ("水獭", "otter", True),
    ("海狸", "beaver", True),
    ("獾", "badger", True),
    ("黄鼠狼", "weasel", True),
    ("麋鹿", "moose", True),
    ("骆驼", "camel", True),
    ("袋鼠", "kangaroo", True),
    ("考拉", "koala", True),
    ("企鹅", "penguin", True),
    ("鹈鹕", "pelican", True),
    ("猫头鹰", "owl", True),
    ("啄木鸟", "woodpecker", True),
    ("蜥蜴", "lizard", True),
    ("陆龟", "tortoise", True),
    ("龙虾", "lobster", True),
    ("章鱼", "octopus", True),
    # Physical / scientific instruments (16)
    ("棱镜", "prism", True),
    ("透镜", "lens", True),
    ("摆锤", "pendulum", True),
    ("飞轮", "flywheel", True),
    ("活塞", "piston", True),
    ("阀门", "valve", True),
    ("轴承", "bearing", True),
    ("弹簧", "spring", True),
    ("变阻箱", "rheostat", True),
    ("电阻器", "resistor", True),
    ("二极管", "diode", True),
    ("热电偶", "thermocouple", True),
    ("光谱仪", "spectrometer", True),
    ("离心机", "centrifuge", True),
    ("反应釜", "autoclave", True),
    ("蒸馏塔", "distiller", True),
    # Distributed systems & alphanumeric code-named services (12)
    ("采集器Pylon", "Collector Pylon", False),
    ("协调器Boreal", "Coordinator Boreal", False),
    ("执行器Cinder", "Executor Cinder", False),
    ("渲染器Quasar", "Renderer Quasar", False),
    ("解析器Vortex", "Parser Vortex", False),
    ("采样器Cobalt", "Sampler Cobalt", False),
    ("聚合器Solace", "Aggregator Solace", False),
    ("流水线Nimbus", "Pipeline Nimbus", False),
    ("沙箱Talon", "Sandbox Talon", False),
    ("注册表Vertex", "Registry Vertex", False),
    ("工作流Beacon", "Workflow Beacon", False),
    ("账本Caliber", "Ledger Caliber", False),
)

# (verb_zh, verb_en_pres3sg, verb_en_past_act, verb_en_past_part)
TRAIN_TRANSITIVE_VERBS: Tuple[Tuple[str, str, str, str], ...] = (
    ("问候", "greets", "greeted", "greeted"),
    ("表扬", "praises", "praised", "praised"),
    ("批评", "criticizes", "criticized", "criticized"),
    ("邀请", "invites", "invited", "invited"),
    ("拜访", "visits", "visited", "visited"),
    ("安慰", "comforts", "comforted", "comforted"),
    ("鼓励", "encourages", "encouraged", "encouraged"),
    ("提醒", "reminds", "reminded", "reminded"),
    ("原谅", "forgives", "forgave", "forgiven"),
    ("钦佩", "admires", "admired", "admired"),
    ("模仿", "imitates", "imitated", "imitated"),
    ("挑战", "challenges", "challenged", "challenged"),
    ("雇佣", "hires", "hired", "hired"),
    ("培训", "trains", "trained", "trained"),
    ("观察", "observes", "observed", "observed"),
    ("安抚", "soothes", "soothed", "soothed"),
    ("加热", "heats", "heated", "heated"),
    ("冷却", "cools", "cooled", "cooled"),
    ("压缩", "compresses", "compressed", "compressed"),
    ("拉伸", "stretches", "stretched", "stretched"),
    ("校准", "calibrates", "calibrated", "calibrated"),
    ("清洁", "cleans", "cleaned", "cleaned"),
    ("抛光", "polishes", "polished", "polished"),
    ("润滑", "lubricates", "lubricated", "lubricated"),
    ("加固", "reinforces", "reinforced", "reinforced"),
    ("重塑", "reshapes", "reshaped", "reshaped"),
    ("触发", "triggers", "triggered", "triggered"),
    ("重置", "resets", "reset", "reset"),
    ("轮询", "polls", "polled", "polled"),
    ("探测", "probes", "probed", "probed"),
    ("刷新", "refreshes", "refreshed", "refreshed"),
    ("查询", "queries", "queried", "queried"),
)

# Verbal state/property predicates: (verb_zh, obj_zh, verb_en_3sg, verb_en_inf, obj_en)
TRAIN_STATE_PREDICATES: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("耗费", "额外电能", "consumes", "consume", "extra power"),
    ("发射", "紫外光束", "emits", "emit", "ultraviolet beams"),
    ("吸收", "低频振动", "absorbs", "absorb", "low vibrations"),
    ("反射", "红外辐射", "reflects", "reflect", "infrared rays"),
    ("容忍", "相位抖动", "tolerates", "tolerate", "phase jitter"),
    ("记录", "调试日志", "records", "record", "debug logs"),
    ("导出", "加密凭证", "exports", "export", "encrypted credentials"),
    ("暂存", "临时票据", "stages", "stage", "temporary tickets"),
    ("遵循", "严格协议", "obeys", "obey", "strict protocols"),
    ("需要", "人工调优", "requires", "require", "manual tuning"),
    ("产生", "有毒蒸汽", "produces", "produce", "toxic vapor"),
    ("泄露", "内部地址", "leaks", "leak", "internal addresses"),
    ("接受", "远程请求", "accepts", "accept", "remote requests"),
    ("开启", "节能模式", "enables", "enable", "eco mode"),
    ("携带", "声学水印", "carries", "carry", "acoustic watermarks"),
    ("抵御", "盐雾腐蚀", "resists", "resist", "salt corrosion"),
)

# Copular / adjectival state predicates covering `is [not] in a ...` / `was [not] ...` (Bug 2 Fix):
# (verb_zh, obj_zh, pre_func_en, pred_adj_en, bridge_func_en, obj_en)
TRAIN_COPULAR_STATES: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("维持", "平稳节拍", "in a ", "steady", " ", "rhythm"),
    ("保持", "静默待机", "in ", "quiet", " ", "standby"),
    ("具备", "容错余量", "", "ready", " for ", "fault recovery"),
    ("维持", "恒温平衡", "in ", "thermal", " ", "equilibrium"),
    ("展现", "敏捷响应", "", "capable", " of ", "swift response"),
    ("保持", "紧凑布局", "in a ", "compact", " ", "layout"),
    ("呈现", "清澈色泽", "", "bright", " in ", "clear luster"),
    ("保持", "充沛活力", "in ", "brisk", " ", "vitality"),
)


# ---------------------------------------------------------------------------
# 2. Programmatic #132 Hard Blacklist & Strict Zero-Leakage Auditor (#076)
# ---------------------------------------------------------------------------


def _normalize_sent(text: str) -> str:
    return "".join(ch.lower() for ch in text.strip() if not ch.isspace())


def _extract_en_content_words(text: str) -> Set[str]:
    words = set(_ASCII_WORD_RE.findall(text.lower()))
    return {w for w in words if len(w) >= 2 and w not in CLOSED_CLASS_EN_FUNC_WORDS}


def build_132_hard_blacklist(tokenizer: Optional[Any] = None) -> Dict[str, Set[str]]:
    """Extract ALL benchmark sentences, ZH content spans, verbs, and EN content words from #132."""
    tok = tokenizer if tokenizer is not None else CharTokenizer()
    sentences_raw: Set[str] = set()
    sentences_norm: Set[str] = set()
    zh_entities: Set[str] = set()
    zh_verbs: Set[str] = set()
    en_content_words: Set[str] = set()

    def _add_sent(s: str) -> None:
        sentences_raw.add(s)
        sentences_norm.add(_normalize_sent(s))
        en_content_words.update(_extract_en_content_words(s))

    for fam in probe132.T1_XLING_ROLE_FAMILIES:
        for k in ("Z_AB", "Z_BA", "E_AB", "E_BA"):
            _add_sent(fam[k])
        v_zh = fam["verb_zh"]
        zh_verbs.add(v_zh)
        en_content_words.update(_extract_en_content_words(fam["verb_en"]))
        parts = fam["Z_AB"].rstrip("。").split(v_zh)
        if len(parts) == 2:
            zh_entities.add(parts[0])
            zh_entities.add(parts[1])

    for fam in probe132.T2_VOICE_FAMILIES:
        for k in (
            "Z_act_AB",
            "Z_ba_AB",
            "Z_bei_AB",
            "Z_act_BA",
            "Z_ba_BA",
            "Z_bei_BA",
            "E_pass_AB",
            "E_pass_BA",
        ):
            _add_sent(fam[k])
        v_zh_full = fam["verb_zh"]
        v_zh_root = (
            v_zh_full[:-1] if v_zh_full.endswith("了") and len(v_zh_full) > 1 else v_zh_full
        )
        zh_verbs.add(v_zh_full)
        zh_verbs.add(v_zh_root)
        en_content_words.update(_extract_en_content_words(fam["verb_en"]))
        ba_body = fam["Z_ba_AB"].rstrip("。")
        if "把" in ba_body and ba_body.endswith(v_zh_full):
            ag, rest = ba_body.split("把", 1)
            pt = rest[: -len(v_zh_full)]
            zh_entities.add(ag)
            zh_entities.add(pt)

    for fam in probe132.T3_NEG_FAMILIES:
        for k in ("Z_pos", "Z_dneg", "Z_neg", "E_pos", "E_neg"):
            _add_sent(fam[k])
        zp = fam["Z_pos"].rstrip("。")
        zn = fam["Z_neg"].rstrip("。")
        lcp = 0
        while lcp < min(len(zp), len(zn)) and zp[lcp] == zn[lcp]:
            lcp += 1
        subj = zp[:lcp]
        vp = zp[lcp:]
        for dem in ("该", "这条", "这项", "那串"):
            if subj.startswith(dem) and len(subj) > len(dem):
                zh_entities.add(subj[len(dem) :])
        if subj:
            zh_entities.add(subj)
        if vp:
            zh_verbs.add(vp)
            if len(vp) >= 2:
                zh_verbs.add(vp[:2])

    for fam in probe132.T4_BINDING_FAMILIES:
        for k in (
            "Z_orig",
            "Z_clause_flip",
            "Z_cross_bind",
            "Z_cross_clause_flip",
            "E_orig",
            "E_clause_flip",
            "E_cross_bind",
            "E_cross_clause_flip",
        ):
            _add_sent(fam[k])
        v_zh = fam["verb_zh"]
        zh_verbs.add(v_zh)
        if len(v_zh) > 2 and v_zh[-1] in ("到", "至", "向"):
            zh_verbs.add(v_zh[:-1])
        en_content_words.update(_extract_en_content_words(fam["verb_en"]))
        for cl in fam["Z_orig"].rstrip("。").split("；"):
            parts = cl.split(v_zh)
            if len(parts) == 2:
                zh_entities.add(parts[0])
                zh_entities.add(parts[1])

    for pair_group in (probe132.T5_TEST_ENTITY_PAIRS, probe132.T5_TRAIN_ENTITY_PAIRS):
        for (z1, e1), (z2, e2) in pair_group:
            zh_entities.add(z1)
            zh_entities.add(z2)
            en_content_words.update(_extract_en_content_words(e1))
            en_content_words.update(_extract_en_content_words(e2))

    for verb_group in (probe132.T5_TEST_VERBS, probe132.T5_TRAIN_VERBS):
        for vz, vea, vep in verb_group:
            zh_verbs.add(vz)
            zh_verbs.add(f"{vz}了")
            en_content_words.update(_extract_en_content_words(vea))
            en_content_words.update(_extract_en_content_words(vep))

    t5_splits = probe132.build_t5_dataset(tok)
    for split_items in t5_splits.values():
        for it in split_items:
            _add_sent(it["text"])

    zh_entities = {s for s in zh_entities if s and s not in CLOSED_CLASS_ZH_GRAMMAR_TOKENS}
    zh_verbs = {s for s in zh_verbs if s and s not in CLOSED_CLASS_ZH_GRAMMAR_TOKENS}

    return {
        "sentences_raw": sentences_raw,
        "sentences_norm": sentences_norm,
        "zh_entities": zh_entities,
        "zh_verbs": zh_verbs,
        "zh_all_content": zh_entities | zh_verbs,
        "en_content_words": en_content_words,
    }


def audit_zero_leakage(
    blacklist: Dict[str, Set[str]],
    sampled_train_sentences: Sequence[str] = (),
) -> Dict[str, Any]:
    """Verify exact 0 overlap between `#133` training lexicon/sentences and `#132` Hard Blacklist."""
    train_zh_entities = {z for z, _, _ in TRAIN_ENTITY_BANK}
    train_zh_verbs = (
        {v for v, _, _, _ in TRAIN_TRANSITIVE_VERBS}
        | {v for v, _, _, _, _ in TRAIN_STATE_PREDICATES}
        | {v for v, _, _, _, _, _ in TRAIN_COPULAR_STATES}
    )
    train_zh_objects = {o for _, o, _, _, _ in TRAIN_STATE_PREDICATES} | {
        o for _, o, _, _, _, _ in TRAIN_COPULAR_STATES
    }
    train_zh_all = train_zh_entities | train_zh_verbs | train_zh_objects

    train_en_words: Set[str] = set()
    for zh_np, en_np, _ in TRAIN_ENTITY_BANK:
        train_en_words.update(_extract_en_content_words(en_np))
        train_en_words.update(_extract_en_content_words(zh_np))
    for _, v3, vp, vpp in TRAIN_TRANSITIVE_VERBS:
        train_en_words.update(_extract_en_content_words(f"{v3} {vp} {vpp}"))
    for _, _, v3, vi, obj_e in TRAIN_STATE_PREDICATES:
        train_en_words.update(_extract_en_content_words(f"{v3} {vi} {obj_e}"))
    for _, _, pre_e, adj_e, br_e, obj_e in TRAIN_COPULAR_STATES:
        train_en_words.update(_extract_en_content_words(f"{pre_e} {adj_e} {br_e} {obj_e}"))

    for sent in sampled_train_sentences:
        train_en_words.update(_extract_en_content_words(sent))

    zh_exact_overlap = sorted(train_zh_all & blacklist["zh_all_content"])

    zh_sub_overlap: List[str] = []
    for tr_item in sorted(train_zh_all):
        for bl_item in blacklist["zh_all_content"]:
            if len(bl_item) >= 2 and (
                bl_item in tr_item or (len(tr_item) >= 2 and tr_item in bl_item)
            ):
                zh_sub_overlap.append(f"{tr_item}<->{bl_item}")

    en_word_overlap = sorted(train_en_words & blacklist["en_content_words"])
    sent_overlap = sorted(
        {s for s in sampled_train_sentences if _normalize_sent(s) in blacklist["sentences_norm"]}
    )

    passed = (
        len(zh_exact_overlap) == 0
        and len(zh_sub_overlap) == 0
        and len(en_word_overlap) == 0
        and len(sent_overlap) == 0
    )
    if not passed:
        raise AssertionError(
            f"ZERO-LEAKAGE VIOLATION (#076): zh_exact={zh_exact_overlap}, "
            f"zh_sub={zh_sub_overlap[:8]}, en_words={en_word_overlap}, sents={sent_overlap[:4]}"
        )

    return {
        "passed": True,
        "blacklist_sentence_count": len(blacklist["sentences_norm"]),
        "blacklist_zh_content_count": len(blacklist["zh_all_content"]),
        "blacklist_en_word_count": len(blacklist["en_content_words"]),
        "train_entity_count": len(TRAIN_ENTITY_BANK),
        "train_transitive_verb_count": len(TRAIN_TRANSITIVE_VERBS),
        "train_state_predicate_count": len(TRAIN_STATE_PREDICATES) + len(TRAIN_COPULAR_STATES),
        "audited_train_sentence_count": len(sampled_train_sentences),
        "zh_exact_overlap": zh_exact_overlap,
        "zh_substring_overlap": zh_sub_overlap,
        "en_word_overlap": en_word_overlap,
        "sentence_overlap": sent_overlap,
    }


# ---------------------------------------------------------------------------
# 3. Safe Tokenization & Bilingual Structural Dataset / Batch Builder
# ---------------------------------------------------------------------------

_RESERVED_PUNCT_IDS: FrozenSet[int] = frozenset(
    set(ug_mod.DEFAULT_CLAUSE_DELIM_IDS) | set(ug_mod.DEFAULT_TERMINAL_PUNCT_IDS)
)


def remap_ids_safe_ug(ids: List[int], vocab_size: int, pad_id: int) -> List[int]:
    """No-op when `vocab_size >= 8000`; folds IDs >= `vocab_size` safely without hitting `;`/`；`."""
    if not ids or max(ids) < vocab_size:
        return ids
    base = min(max(260, int(pad_id) + 1), max(1, vocab_size - 1))
    span = max(1, vocab_size - base)
    out: List[int] = []
    for tid in ids:
        if tid < vocab_size and tid != pad_id:
            out.append(int(tid))
        elif tid == pad_id:
            out.append(int(pad_id) if pad_id < vocab_size else 0)
        else:
            mapped = base + ((int(tid) - base) % span)
            tries = 0
            while (mapped == pad_id or mapped in _RESERVED_PUNCT_IDS) and tries < 16:
                mapped = base + ((mapped - base + 1) % span)
                tries += 1
            out.append(int(mapped))
    return out


def encode_ug_text_ids(
    text: str,
    tokenizer: Any,
    vocab_size: int = 8000,
    pad_id: int = 256,
    max_len: int = 160,
) -> List[int]:
    raw = tokenizer.encode(text or "", add_special_tokens=False)[:max_len]
    if not raw:
        raw = [int(tokenizer.unk_token_id)]
    return remap_ids_safe_ug(raw, vocab_size=vocab_size, pad_id=pad_id)


def is_heldout_triple(ag_idx: int, v_idx: int, pt_idx: int) -> bool:
    """Deterministic held-out `(Agent, Verb, Patient)` split symmetric under `(ag <-> pt)`."""
    lo, hi = (ag_idx, pt_idx) if ag_idx <= pt_idx else (pt_idx, ag_idx)
    return ((lo * 13 + hi * 11 + v_idx * 5) % 7) == 0


def _en_np(ent_idx: int, capitalize: bool = False) -> Tuple[str, str]:
    _, en_name, needs_art = TRAIN_ENTITY_BANK[ent_idx]
    if needs_art:
        art = "The " if capitalize else "the "
        return art, en_name
    if capitalize and en_name:
        return "", en_name[0].upper() + en_name[1:]
    return "", en_name


def _pack_segmented_item(
    segments: Sequence[Tuple[str, int, int]],
    prop_uid: str,
    lang: str,
    clause_polarities: Sequence[float],
    clause_concepts: Sequence[Tuple[int, int, int]],
    tokenizer: Any,
    vocab_size: int,
    pad_id: int,
    max_len: int = 128,
) -> Dict[str, Any]:
    token_ids: List[int] = []
    role_ids: List[int] = []
    clause_spans: Dict[Tuple[int, int], List[int]] = {}
    parts: List[str] = []

    for seg_text, c_idx, r_id in segments:
        if not seg_text:
            continue
        parts.append(seg_text)
        s_raw = tokenizer.encode(seg_text, add_special_tokens=False)
        s_ids = remap_ids_safe_ug(s_raw, vocab_size=vocab_size, pad_id=pad_id)
        start = len(token_ids)
        token_ids.extend(s_ids)
        role_ids.extend([int(r_id)] * len(s_ids))
        if r_id in (ug_mod.ROLE_PRED, ug_mod.ROLE_ARG0, ug_mod.ROLE_ARG1, ug_mod.ROLE_ARG2):
            key = (int(c_idx), int(r_id))
            clause_spans.setdefault(key, []).extend(range(start, start + len(s_ids)))

    if len(token_ids) > max_len:
        token_ids = token_ids[:max_len]
        role_ids = role_ids[:max_len]
        clause_spans = {
            k: [i for i in idxs if i < max_len] for k, idxs in clause_spans.items()
        }

    return {
        "text": "".join(parts),
        "prop_uid": prop_uid,
        "lang": lang,
        "token_ids": token_ids,
        "role_ids": role_ids,
        "num_clauses": len(clause_polarities),
        "clause_polarities": [float(p) for p in clause_polarities],
        "clause_concepts": list(clause_concepts),
        "clause_spans": clause_spans,
    }


def _concept_id_entity(ent_idx: int) -> int:
    return int(ent_idx)


def _concept_id_trans_verb(v_idx: int) -> int:
    return 1000 + int(v_idx)


def _concept_id_state_verb(sv_idx: int) -> int:
    return 2000 + int(sv_idx)


def _concept_id_state_obj(sv_idx: int) -> int:
    return 3000 + int(sv_idx)


def build_voice_xling_group(
    ag_idx: int,
    pt_idx: int,
    v_idx: int,
    use_le: bool,
    use_past_en: bool,
    tokenizer: Any,
    vocab_size: int,
    pad_id: int,
    bei_particle: str = "",
) -> List[Dict[str, Any]]:
    """Build symmetric 10-way cross-voice + cross-lingual equivalence group (`AB` + role-swapped `BA`)."""
    a_zh = TRAIN_ENTITY_BANK[ag_idx][0]
    b_zh = TRAIN_ENTITY_BANK[pt_idx][0]
    v_zh, v_en_3s, v_en_past, v_en_pp = TRAIN_TRANSITIVE_VERBS[v_idx]
    v_en_act = v_en_past if use_past_en else v_en_3s
    le = "了" if use_le else ""

    art_a_cap, np_a_cap = _en_np(ag_idx, capitalize=True)
    art_a_low, np_a_low = _en_np(ag_idx, capitalize=False)
    art_b_cap, np_b_cap = _en_np(pt_idx, capitalize=True)
    art_b_low, np_b_low = _en_np(pt_idx, capitalize=False)

    p_ab = f"trans:{v_idx}:{ag_idx}->{pt_idx}:+1"
    p_ba = f"trans:{v_idx}:{pt_idx}->{ag_idx}:+1"
    c_ab = [(_concept_id_trans_verb(v_idx), _concept_id_entity(ag_idx), _concept_id_entity(pt_idx))]
    c_ba = [(_concept_id_trans_verb(v_idx), _concept_id_entity(pt_idx), _concept_id_entity(ag_idx))]

    R0, RP, RA0, RA1 = ug_mod.ROLE_OTHER, ug_mod.ROLE_PRED, ug_mod.ROLE_ARG0, ug_mod.ROLE_ARG1

    return [
        _pack_segmented_item(
            [(a_zh, 0, RA0), (v_zh, 0, RP), (le, 0, R0), (b_zh, 0, RA1), ("。", 0, R0)],
            p_ab, "zh", [1.0], c_ab, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (b_zh, 0, RA1), ("被", 0, R0), (a_zh, 0, RA0),
                (bei_particle, 0, R0), (v_zh, 0, RP), ("了。", 0, R0),
            ],
            p_ab, "zh", [1.0], c_ab, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [(a_zh, 0, RA0), ("把", 0, R0), (b_zh, 0, RA1), (v_zh, 0, RP), ("了。", 0, R0)],
            p_ab, "zh", [1.0], c_ab, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_a_cap, 0, R0), (np_a_cap, 0, RA0), (" ", 0, R0),
                (v_en_act, 0, RP), (f" {art_b_low}", 0, R0), (np_b_low, 0, RA1), (".", 0, R0),
            ],
            p_ab, "en", [1.0], c_ab, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_b_cap, 0, R0), (np_b_cap, 0, RA1), (" was ", 0, R0),
                (v_en_pp, 0, RP), (f" by {art_a_low}", 0, R0), (np_a_low, 0, RA0), (".", 0, R0),
            ],
            p_ab, "en", [1.0], c_ab, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [(b_zh, 0, RA0), (v_zh, 0, RP), (le, 0, R0), (a_zh, 0, RA1), ("。", 0, R0)],
            p_ba, "zh", [1.0], c_ba, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (a_zh, 0, RA1), ("被", 0, R0), (b_zh, 0, RA0),
                (bei_particle, 0, R0), (v_zh, 0, RP), ("了。", 0, R0),
            ],
            p_ba, "zh", [1.0], c_ba, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [(b_zh, 0, RA0), ("把", 0, R0), (a_zh, 0, RA1), (v_zh, 0, RP), ("了。", 0, R0)],
            p_ba, "zh", [1.0], c_ba, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_b_cap, 0, R0), (np_b_cap, 0, RA0), (" ", 0, R0),
                (v_en_act, 0, RP), (f" {art_a_low}", 0, R0), (np_a_low, 0, RA1), (".", 0, R0),
            ],
            p_ba, "en", [1.0], c_ba, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_a_cap, 0, R0), (np_a_cap, 0, RA1), (" was ", 0, R0),
                (v_en_pp, 0, RP), (f" by {art_b_low}", 0, R0), (np_b_low, 0, RA0), (".", 0, R0),
            ],
            p_ba, "en", [1.0], c_ba, tokenizer, vocab_size, pad_id,
        ),
    ]


_ZH_DNEG_MARKERS: Tuple[str, ...] = ("并非不", "并不是不", "不是不", "并非未", "并非没有")
_ZH_SNEG_MARKERS: Tuple[str, ...] = ("不", "未", "没有")


def build_polarity_group(
    ent_idx: int,
    sv_idx: int,
    variant_seed: int,
    tokenizer: Any,
    vocab_size: int,
    pad_id: int,
    use_copular: bool = False,
) -> List[Dict[str, Any]]:
    """Build 6-way polarity & double-negation group covering both verbal (`does/did not`)
    and copular/adjectival (`is/was not [in a] ...`) constructions.
    """
    s_zh = TRAIN_ENTITY_BANK[ent_idx][0]
    art_cap, np_cap = _en_np(ent_idx, capitalize=True)
    dneg_m = _ZH_DNEG_MARKERS[variant_seed % len(_ZH_DNEG_MARKERS)]
    sneg_m = _ZH_SNEG_MARKERS[variant_seed % len(_ZH_SNEG_MARKERS)]
    R0, RP, RA0, RA1 = ug_mod.ROLE_OTHER, ug_mod.ROLE_PRED, ug_mod.ROLE_ARG0, ug_mod.ROLE_ARG1

    if use_copular:
        c_idx = sv_idx % len(TRAIN_COPULAR_STATES)
        v_zh, o_zh, pre_e, adj_e, br_e, obj_e = TRAIN_COPULAR_STATES[c_idx]
        cop_pos = "was " if (variant_seed % 3 == 2) else "is "
        cop_neg = "was not " if (variant_seed % 3 == 2) else "is not "
        p_pos = f"copstate:{c_idx}:{ent_idx}:+1"
        p_neg = f"copstate:{c_idx}:{ent_idx}:-1"
        cid_offset = len(TRAIN_STATE_PREDICATES) + c_idx
        c_state = [
            (_concept_id_state_verb(cid_offset), _concept_id_entity(ent_idx), _concept_id_state_obj(cid_offset))
        ]
        return [
            _pack_segmented_item(
                [(s_zh, 0, RA0), (v_zh, 0, RP), (o_zh, 0, RA1), ("。", 0, R0)],
                p_pos, "zh", [1.0], c_state, tokenizer, vocab_size, pad_id,
            ),
            _pack_segmented_item(
                [(s_zh, 0, RA0), (dneg_m, 0, R0), (v_zh, 0, RP), (o_zh, 0, RA1), ("。", 0, R0)],
                p_pos, "zh", [1.0], c_state, tokenizer, vocab_size, pad_id,
            ),
            _pack_segmented_item(
                [(s_zh, 0, RA0), (sneg_m, 0, R0), (v_zh, 0, RP), (o_zh, 0, RA1), ("。", 0, R0)],
                p_neg, "zh", [-1.0], c_state, tokenizer, vocab_size, pad_id,
            ),
            _pack_segmented_item(
                [
                    (art_cap, 0, R0), (np_cap, 0, RA0), (f" {cop_pos}{pre_e}", 0, R0),
                    (adj_e, 0, RP), (br_e, 0, R0), (obj_e, 0, RA1), (".", 0, R0),
                ],
                p_pos, "en", [1.0], c_state, tokenizer, vocab_size, pad_id,
            ),
            _pack_segmented_item(
                [
                    (art_cap, 0, R0), (np_cap, 0, RA0), (f" does not fail to be {pre_e}", 0, R0),
                    (adj_e, 0, RP), (br_e, 0, R0), (obj_e, 0, RA1), (".", 0, R0),
                ],
                p_pos, "en", [1.0], c_state, tokenizer, vocab_size, pad_id,
            ),
            _pack_segmented_item(
                [
                    (art_cap, 0, R0), (np_cap, 0, RA0), (f" {cop_neg}{pre_e}", 0, R0),
                    (adj_e, 0, RP), (br_e, 0, R0), (obj_e, 0, RA1), (".", 0, R0),
                ],
                p_neg, "en", [-1.0], c_state, tokenizer, vocab_size, pad_id,
            ),
        ]

    v_idx_s = sv_idx % len(TRAIN_STATE_PREDICATES)
    v_zh, o_zh, v_en_3s, v_en_inf, o_en = TRAIN_STATE_PREDICATES[v_idx_s]
    en_aux_neg = "did not " if (variant_seed % 3 == 2) else "does not "
    p_pos = f"state:{v_idx_s}:{ent_idx}:+1"
    p_neg = f"state:{v_idx_s}:{ent_idx}:-1"
    c_state = [(_concept_id_state_verb(v_idx_s), _concept_id_entity(ent_idx), _concept_id_state_obj(v_idx_s))]

    return [
        _pack_segmented_item(
            [(s_zh, 0, RA0), (v_zh, 0, RP), (o_zh, 0, RA1), ("。", 0, R0)],
            p_pos, "zh", [1.0], c_state, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [(s_zh, 0, RA0), (dneg_m, 0, R0), (v_zh, 0, RP), (o_zh, 0, RA1), ("。", 0, R0)],
            p_pos, "zh", [1.0], c_state, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [(s_zh, 0, RA0), (sneg_m, 0, R0), (v_zh, 0, RP), (o_zh, 0, RA1), ("。", 0, R0)],
            p_neg, "zh", [-1.0], c_state, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_cap, 0, R0), (np_cap, 0, RA0), (" ", 0, R0),
                (v_en_3s, 0, RP), (" ", 0, R0), (o_en, 0, RA1), (".", 0, R0),
            ],
            p_pos, "en", [1.0], c_state, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_cap, 0, R0), (np_cap, 0, RA0), (" does not fail to ", 0, R0),
                (v_en_inf, 0, RP), (" ", 0, R0), (o_en, 0, RA1), (".", 0, R0),
            ],
            p_pos, "en", [1.0], c_state, tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_cap, 0, R0), (np_cap, 0, RA0), (f" {en_aux_neg}", 0, R0),
                (v_en_inf, 0, RP), (" ", 0, R0), (o_en, 0, RA1), (".", 0, R0),
            ],
            p_neg, "en", [-1.0], c_state, tokenizer, vocab_size, pad_id,
        ),
    ]


def build_two_clause_group(
    a_idx: int,
    b_idx: int,
    c_idx: int,
    d_idx: int,
    v1_idx: int,
    v2_idx: int,
    tokenizer: Any,
    vocab_size: int,
    pad_id: int,
) -> List[Dict[str, Any]]:
    """Build 2-clause 2-edge graph group (`C1;C2`, flipped `C2;C1`, EN equivalents, crossed `A->D; C->B`)."""
    az, bz = TRAIN_ENTITY_BANK[a_idx][0], TRAIN_ENTITY_BANK[b_idx][0]
    cz, dz = TRAIN_ENTITY_BANK[c_idx][0], TRAIN_ENTITY_BANK[d_idx][0]
    v1z, v1e, _, _ = TRAIN_TRANSITIVE_VERBS[v1_idx]
    v2z, v2e, _, _ = TRAIN_TRANSITIVE_VERBS[v2_idx]

    art_ac, np_ac = _en_np(a_idx, capitalize=True)
    art_al, np_al = _en_np(a_idx, capitalize=False)
    art_bl, np_bl = _en_np(b_idx, capitalize=False)
    art_cc, np_cc = _en_np(c_idx, capitalize=True)
    art_cl, np_cl = _en_np(c_idx, capitalize=False)
    art_dl, np_dl = _en_np(d_idx, capitalize=False)

    e1_uid = f"{v1_idx}:{a_idx}->{b_idx}"
    e2_uid = f"{v2_idx}:{c_idx}->{d_idx}"
    p_orig = "graph:" + "|".join(sorted([e1_uid, e2_uid]))

    ex1_uid = f"{v1_idx}:{a_idx}->{d_idx}"
    ex2_uid = f"{v2_idx}:{c_idx}->{b_idx}"
    p_cross = "graph:" + "|".join(sorted([ex1_uid, ex2_uid]))

    c1 = (_concept_id_trans_verb(v1_idx), _concept_id_entity(a_idx), _concept_id_entity(b_idx))
    c2 = (_concept_id_trans_verb(v2_idx), _concept_id_entity(c_idx), _concept_id_entity(d_idx))
    cx1 = (_concept_id_trans_verb(v1_idx), _concept_id_entity(a_idx), _concept_id_entity(d_idx))
    cx2 = (_concept_id_trans_verb(v2_idx), _concept_id_entity(c_idx), _concept_id_entity(b_idx))

    R0, RP, RA0, RA1 = ug_mod.ROLE_OTHER, ug_mod.ROLE_PRED, ug_mod.ROLE_ARG0, ug_mod.ROLE_ARG1

    return [
        _pack_segmented_item(
            [
                (az, 0, RA0), (v1z, 0, RP), (bz, 0, RA1), ("；", 0, R0),
                (cz, 1, RA0), (v2z, 1, RP), (dz, 1, RA1), ("。", 1, R0),
            ],
            p_orig, "zh", [1.0, 1.0], [c1, c2], tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (cz, 0, RA0), (v2z, 0, RP), (dz, 0, RA1), ("；", 0, R0),
                (az, 1, RA0), (v1z, 1, RP), (bz, 1, RA1), ("。", 1, R0),
            ],
            p_orig, "zh", [1.0, 1.0], [c2, c1], tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_ac, 0, R0), (np_ac, 0, RA0), (" ", 0, R0), (v1e, 0, RP), (f" {art_bl}", 0, R0), (np_bl, 0, RA1),
                ("; ", 0, R0),
                (art_cl, 1, R0), (np_cl, 1, RA0), (" ", 1, R0), (v2e, 1, RP), (f" {art_dl}", 1, R0), (np_dl, 1, RA1), (".", 1, R0),
            ],
            p_orig, "en", [1.0, 1.0], [c1, c2], tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_cc, 0, R0), (np_cc, 0, RA0), (" ", 0, R0), (v2e, 0, RP), (f" {art_dl}", 0, R0), (np_dl, 0, RA1),
                ("; ", 0, R0),
                (art_al, 1, R0), (np_al, 1, RA0), (" ", 1, R0), (v1e, 1, RP), (f" {art_bl}", 1, R0), (np_bl, 1, RA1), (".", 1, R0),
            ],
            p_orig, "en", [1.0, 1.0], [c2, c1], tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (az, 0, RA0), (v1z, 0, RP), (dz, 0, RA1), ("；", 0, R0),
                (cz, 1, RA0), (v2z, 1, RP), (bz, 1, RA1), ("。", 1, R0),
            ],
            p_cross, "zh", [1.0, 1.0], [cx1, cx2], tokenizer, vocab_size, pad_id,
        ),
        _pack_segmented_item(
            [
                (art_ac, 0, R0), (np_ac, 0, RA0), (" ", 0, R0), (v1e, 0, RP), (f" {art_dl}", 0, R0), (np_dl, 0, RA1),
                ("; ", 0, R0),
                (art_cl, 1, R0), (np_cl, 1, RA0), (" ", 1, R0), (v2e, 1, RP), (f" {art_bl}", 1, R0), (np_bl, 1, RA1), (".", 1, R0),
            ],
            p_cross, "en", [1.0, 1.0], [cx1, cx2], tokenizer, vocab_size, pad_id,
        ),
    ]


def sample_structural_training_batch(
    rng: random.Random,
    tokenizer: Any,
    vocab_size: int,
    pad_id: int,
    n_voice_groups: int = 2,
    n_pol_groups: int = 2,
    n_two_clause_groups: int = 2,
) -> List[Dict[str, Any]]:
    """Sample a balanced zero-leakage multi-construction training batch (~44 sentences/step)."""
    n_ent = len(TRAIN_ENTITY_BANK)
    n_v = len(TRAIN_TRANSITIVE_VERBS)
    n_sv = len(TRAIN_STATE_PREDICATES)
    n_cop = len(TRAIN_COPULAR_STATES)
    batch: List[Dict[str, Any]] = []

    for _ in range(n_voice_groups):
        for _attempt in range(32):
            ag, pt = rng.sample(range(n_ent), 2)
            v = rng.randrange(n_v)
            if not is_heldout_triple(ag, v, pt):
                break
        r_prt = rng.random()
        bei_prt = "" if r_prt < 0.60 else ("给" if r_prt < 0.80 else "所")
        batch.extend(
            build_voice_xling_group(
                ag,
                pt,
                v,
                use_le=(rng.random() < 0.5),
                use_past_en=(rng.random() < 0.4),
                tokenizer=tokenizer,
                vocab_size=vocab_size,
                pad_id=pad_id,
                bei_particle=bei_prt,
            )
        )

    for p_i in range(n_pol_groups):
        ent = rng.randrange(n_ent)
        use_cop = (p_i % 2 == 1) if n_pol_groups >= 2 else (rng.random() < 0.5)
        sv = rng.randrange(n_cop if use_cop else n_sv)
        vseed = rng.randrange(60)
        batch.extend(
            build_polarity_group(
                ent, sv, vseed, tokenizer, vocab_size, pad_id, use_copular=use_cop
            )
        )

    for _ in range(n_two_clause_groups):
        for _attempt in range(32):
            a, b, c, d = rng.sample(range(n_ent), 4)
            v1 = rng.randrange(n_v)
            v2 = v1 if rng.random() < 0.6 else rng.randrange(n_v)
            if (
                not is_heldout_triple(a, v1, b)
                and not is_heldout_triple(c, v2, d)
                and not is_heldout_triple(a, v1, d)
                and not is_heldout_triple(c, v2, b)
            ):
                break
        batch.extend(build_two_clause_group(a, b, c, d, v1, v2, tokenizer, vocab_size, pad_id))

    return batch


# ---------------------------------------------------------------------------
# 4. Pre-Training #080 / #132 Surface Shortcut Audit on #133 Constructions
# ---------------------------------------------------------------------------


def run_pretrain_shortcut_audit(
    tokenizer: Any,
    vocab_size: int = 8000,
    pad_id: int = 256,
    num_families: int = 24,
) -> Dict[str, float]:
    """Audit `lex_char_bigram` & `surface_rel_pos` on #133 constructions (must fail `<= 55%`)."""
    rng = random.Random(13300)
    n_ent = len(TRAIN_ENTITY_BANK)
    n_v = len(TRAIN_TRANSITIVE_VERBS)

    voice_fams: List[List[Dict[str, Any]]] = []
    clause_fams: List[List[Dict[str, Any]]] = []
    all_texts: List[str] = []

    for i in range(num_families):
        ag = (2 * i) % n_ent
        pt = (2 * i + 1) % n_ent
        v = i % n_v
        bei_prt = "给" if (i % 2 == 0) else ""
        vg = build_voice_xling_group(
            ag,
            pt,
            v,
            use_le=True,
            use_past_en=False,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            pad_id=pad_id,
            bei_particle=bei_prt,
        )
        voice_fams.append(vg)
        all_texts.extend(it["text"] for it in vg)

        a, b, c, d = rng.sample(range(n_ent), 4)
        cg = build_two_clause_group(a, b, c, d, v, v, tokenizer=tokenizer, vocab_size=vocab_size, pad_id=pad_id)
        clause_fams.append(cg)
        all_texts.extend(it["text"] for it in cg)

    lex_vecs = probe132.build_lex_char_bigram_vectors(list(dict.fromkeys(all_texts)))

    def _lsim(s1: str, s2: str) -> float:
        return float(torch.dot(lex_vecs[s1].to(torch.float64), lex_vecs[s2].to(torch.float64)).item())

    lex_passive_wins = 0.0
    lex_xling_wins = 0.0
    for vg in voice_fams:
        (
            z_act_ab,
            z_bei_ab,
            z_ba_ab,
            e_act_ab,
            e_pass_ab,
            z_act_ba,
            z_bei_ba,
            _z_ba_ba,
            e_act_ba,
            _e_pass_ba,
        ) = [it["text"] for it in vg]
        w_bei = (
            1.0
            if (_lsim(z_act_ab, z_bei_ab) - _lsim(z_bei_ab, z_bei_ba)) > 1e-7
            and (_lsim(z_act_ab, z_bei_ab) - _lsim(z_act_ab, z_act_ba)) > 1e-7
            else 0.0
        )
        w_ba = 1.0 if (_lsim(z_act_ab, z_ba_ab) - _lsim(z_ba_ab, z_act_ba)) > 1e-7 else 0.0
        w_en_pass = 1.0 if (_lsim(e_act_ab, e_pass_ab) - _lsim(e_pass_ab, e_act_ba)) > 1e-7 else 0.0
        lex_passive_wins += (w_bei + w_ba + w_en_pass) / 3.0

        w_xl = (
            1.0
            if (_lsim(z_act_ab, e_act_ab) - _lsim(z_act_ab, e_act_ba)) > 1e-7
            and (_lsim(z_act_ba, e_act_ba) - _lsim(z_act_ba, e_act_ab)) > 1e-7
            else 0.0
        )
        lex_xling_wins += w_xl

    lex_clause_wins = 0.0
    for cg in clause_fams:
        z_orig, z_flip, _, _, z_cross, _ = [it["text"] for it in cg]
        if (_lsim(z_orig, z_flip) - _lsim(z_orig, z_cross)) > 1e-7:
            lex_clause_wins += 1.0

    tr_pos, tr_lbl = [], []
    te_pos, te_lbl = [], []
    for vg in voice_fams:
        for idx_item, target_list in ((0, (tr_pos, tr_lbl)), (1, (te_pos, te_lbl)), (4, (te_pos, te_lbl))):
            it = vg[idx_item]
            seq_len = float(max(len(it["token_ids"]), 1))
            for r_id, lbl in ((ug_mod.ROLE_ARG0, 1.0), (ug_mod.ROLE_ARG1, 0.0)):
                idxs = it["clause_spans"].get((0, r_id), [0])
                m_pos = (sum(idxs) / float(max(len(idxs), 1)) + 0.5) / seq_len
                target_list[0].append([m_pos])
                target_list[1].append(lbl)

    pos_probe = probe132.fit_predict_ridge_fp64(
        torch.tensor(tr_pos, dtype=torch.float64),
        torch.tensor(tr_lbl, dtype=torch.float64),
        torch.tensor(te_pos, dtype=torch.float64),
        torch.tensor(te_lbl, dtype=torch.float64),
        ridge_lambda=1.0,
    )

    n_f = float(max(num_families, 1))
    audit = {
        "lex_char_bigram_zh_passive_acc": lex_passive_wins / n_f,
        "lex_char_bigram_xling_role_acc": lex_xling_wins / n_f,
        "lex_char_bigram_clause_flip_acc": lex_clause_wins / n_f,
        "surface_rel_pos_cross_passive_acc": float(pos_probe["acc"]),
    }
    max_shortcut = max(audit.values())
    audit["max_shortcut_acc"] = max_shortcut
    audit["shortcut_free_below_55pct"] = bool(max_shortcut <= 0.55)
    if not audit["shortcut_free_below_55pct"]:
        raise AssertionError(f"Surface shortcut exceeded 55% ceiling (#080): {audit}")
    return audit


# ---------------------------------------------------------------------------
# 5. Frozen PCA/SVD Constituent Concept Calibration & Non-Saturating Training
# ---------------------------------------------------------------------------


def load_filtered_wild_short_spans(
    wild_corpus_path: Optional[str],
    blacklist: Dict[str, Set[str]],
    max_zh_spans: int = 512,
    max_en_spans: int = 512,
) -> Tuple[List[str], List[str], str]:
    """Load short wild phrases from `--wild_corpus_path` (if present), strictly excluding `#132`."""
    if not wild_corpus_path:
        return [], [], "disabled"

    candidates = [wild_corpus_path]
    if not os.path.isabs(wild_corpus_path):
        candidates.append(os.path.join(_REPO_ROOT, wild_corpus_path))
    for c_def in DEFAULT_CORPUS_CANDIDATES:
        full_c = c_def if os.path.isabs(c_def) else os.path.join(_REPO_ROOT, c_def)
        if full_c not in candidates:
            candidates.append(full_c)

    resolved: Optional[str] = None
    for cand in candidates:
        try:
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                resolved = cand
                break
        except OSError:
            continue

    if resolved is None:
        return [], [], "not_found_fallback_to_training_spans"

    bl_sents = blacklist["sentences_norm"]
    zh_spans: List[str] = []
    en_spans: List[str] = []
    seen_zh: Set[str] = set()
    seen_en: Set[str] = set()

    try:
        with open(resolved, "r", encoding="utf-8") as f:
            for line in f:
                if len(zh_spans) >= max_zh_spans and len(en_spans) >= max_en_spans:
                    break
                line = line.strip()
                if not line:
                    continue
                texts_in_line: List[str] = []
                try:
                    obj = json.loads(line)
                    for k in ("target_text", "ctx_text", "text"):
                        v = obj.get(k)
                        if isinstance(v, str) and v.strip():
                            texts_in_line.append(v.strip())
                except json.JSONDecodeError:
                    texts_in_line.append(line)

                for raw_txt in texts_in_line:
                    if _normalize_sent(raw_txt) in bl_sents:
                        continue
                    for seg in _CLAUSE_SPLIT_RE.split(raw_txt):
                        seg = seg.strip()
                        if not seg or _normalize_sent(seg) in bl_sents:
                            continue
                        if probe132._detect_lang(seg) == "zh":
                            if 2 <= len(seg) <= 18 and seg not in seen_zh and len(zh_spans) < max_zh_spans:
                                seen_zh.add(seg)
                                zh_spans.append(seg)
                        else:
                            cleaned = _LEADING_EN_DET_RE.sub("", seg).strip()
                            if (
                                3 <= len(cleaned) <= 48
                                and cleaned not in seen_en
                                and len(en_spans) < max_en_spans
                            ):
                                seen_en.add(cleaned)
                                en_spans.append(cleaned)
    except OSError:
        return [], [], "read_blocked_fallback_to_training_spans"

    return zh_spans, en_spans, resolved


@torch.no_grad()
def _encode_isolated_strings_zgod(
    texts: Sequence[str],
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    if not texts:
        return torch.zeros((0, ug_encoder.z_span_dim), dtype=torch.float32)
    pad_id = int(ug_encoder.pad_token_id)
    vocab_size = int(ug_encoder.vocab_size)
    seqs = [
        encode_ug_text_ids(t, tokenizer, vocab_size=vocab_size, pad_id=pad_id, max_len=ug_encoder.max_span_len)
        for t in texts
    ]
    ids_cpu, _ = pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)
    nb = device.type == "cuda"
    chunks: List[torch.Tensor] = []
    for s in range(0, len(texts), batch_size):
        e = min(s + batch_size, len(texts))
        b_ids = ids_cpu[s:e].to(device=device, non_blocking=nb)
        b_mask = (b_ids != pad_id).float()
        chunks.append(ug_encoder.encode_frozen_p1v3_span_zgod(b_ids, b_mask).detach().float().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def calibrate_ug_from_training_lexicon(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
    blacklist: Optional[Dict[str, Set[str]]] = None,
    wild_corpus_path: Optional[str] = DEFAULT_WILD_CORPUS_PATH,
) -> Dict[str, Any]:
    """Calibrate frozen `mu_{zh,en}_span` and frozen top-64 PCA/SVD `W_concept_weight`
    from isolated constituent `z_god` vectors (`#133` lexicon + optional filtered wild spans).
    """
    ug_encoder.eval()
    vocab_size = int(ug_encoder.vocab_size)
    pad_id = int(ug_encoder.pad_token_id)

    # 1. Paired `#133` isolated constituent phrases (bare NPs, verbs, state predicates & objects)
    paired_zh: List[str] = []
    paired_en: List[str] = []
    for zh_np, en_np, _ in TRAIN_ENTITY_BANK:
        paired_zh.append(zh_np)
        paired_en.append(en_np)
    for vz, v3s, _vpast, vpp in TRAIN_TRANSITIVE_VERBS:
        paired_zh.append(vz)
        paired_en.append(v3s)
        paired_zh.append(f"{vz}了")
        paired_en.append(vpp)
    for vz, oz, v3s, _vinf, oe in TRAIN_STATE_PREDICATES:
        paired_zh.append(vz)
        paired_en.append(v3s)
        paired_zh.append(oz)
        paired_en.append(oe)
    for vz, oz, _pre, adj_e, _br, oe in TRAIN_COPULAR_STATES:
        paired_zh.append(vz)
        paired_en.append(adj_e)
        paired_zh.append(oz)
        paired_en.append(oe)

    z_paired_zgod = _encode_isolated_strings_zgod(paired_zh, ug_encoder, tokenizer, device)
    e_paired_zgod = _encode_isolated_strings_zgod(paired_en, ug_encoder, tokenizer, device)

    bl = blacklist if blacklist is not None else build_132_hard_blacklist(tokenizer=tokenizer)
    wild_zh_texts, wild_en_texts, wild_src = load_filtered_wild_short_spans(
        wild_corpus_path=wild_corpus_path,
        blacklist=bl,
    )
    z_wild_zgod = (
        _encode_isolated_strings_zgod(wild_zh_texts, ug_encoder, tokenizer, device)
        if wild_zh_texts
        else None
    )
    e_wild_zgod = (
        _encode_isolated_strings_zgod(wild_en_texts, ug_encoder, tokenizer, device)
        if wild_en_texts
        else None
    )

    # 2. Token-level `mu_{zh,en}_tok` for the lightweight straight-through `role_attn` bridge
    sample_items: List[Dict[str, Any]] = []
    n_ent = len(TRAIN_ENTITY_BANK)
    n_v = len(TRAIN_TRANSITIVE_VERBS)
    for i in range(0, n_ent, 2):
        pt = (i + 1) % n_ent
        v = (i // 2) % n_v
        grp = build_voice_xling_group(
            i, pt, v, use_le=True, use_past_en=False, tokenizer=tokenizer, vocab_size=vocab_size, pad_id=pad_id
        )
        sample_items.extend([grp[0], grp[3]])

    seqs = [it["token_ids"] for it in sample_items]
    ids_cpu, _ = pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)
    out_tok = ug_encoder.encode_ug(
        ids_cpu.to(device=device),
        attention_mask=(ids_cpu.to(device=device) != pad_id).float(),
        compute_hsub=False,
        compute_isolated_concepts=False,
    )
    htok_cpu = out_tok["h_tokens_frozen"].detach().float().cpu()
    cmask_cpu = out_tok["content_mask"].detach().cpu()
    zh_t_list = [
        htok_cpu[i][cmask_cpu[i]]
        for i, it in enumerate(sample_items)
        if it["lang"] == "zh" and bool(cmask_cpu[i].any())
    ]
    en_t_list = [
        htok_cpu[i][cmask_cpu[i]]
        for i, it in enumerate(sample_items)
        if it["lang"] == "en" and bool(cmask_cpu[i].any())
    ]
    mu_zh_tok = torch.cat(zh_t_list, dim=0).mean(dim=0)
    mu_en_tok = torch.cat(en_t_list, dim=0).mean(dim=0)

    stats = ug_encoder.calibrate_crosslingual_concept_space(
        zh_span_zgod=z_paired_zgod,
        en_span_zgod=e_paired_zgod,
        wild_zh_span_zgod=z_wild_zgod,
        wild_en_span_zgod=e_wild_zgod,
        zh_tok_mean=mu_zh_tok,
        en_tok_mean=mu_en_tok,
    )
    stats["wild_corpus_source"] = wild_src
    return stats


def _masked_multipos_infonce(
    sim_mat: torch.Tensor,
    same_id_mask: torch.Tensor,
    tau: float = 0.08,
) -> torch.Tensor:
    n = sim_mat.shape[0]
    if n <= 1:
        return sim_mat.new_tensor(0.0)
    diag = torch.eye(n, device=sim_mat.device, dtype=torch.bool)
    pos_mask = same_id_mask & (~diag)
    neg_mask = ~same_id_mask

    valid_rows = pos_mask.any(dim=-1) & neg_mask.any(dim=-1)
    if not bool(valid_rows.any()):
        return sim_mat.new_tensor(0.0)

    logits = sim_mat / float(tau)
    neg_exp_sum = torch.exp(logits.masked_fill(~neg_mask, -1e9)).sum(dim=-1, keepdim=True)
    log_denom = torch.log(torch.exp(logits) + neg_exp_sum + 1e-12)
    pair_nll = -(logits - log_denom)

    pos_f = pos_mask.float()
    row_loss = (pair_nll * pos_f).sum(dim=-1) / pos_f.sum(dim=-1).clamp(min=1.0)
    return row_loss[valid_rows].mean()


def compute_polarity_supervision_loss(
    raw_pol_logits: torch.Tensor,
    tanh_pol_preds: torch.Tensor,
    pol_targets: torch.Tensor,
) -> torch.Tensor:
    """Non-vanishing polarity loss combining `BCEWithLogitsLoss` on raw pre-`tanh` logits
    with `0.25 * SmoothL1Loss` on `tanh(0.5 * raw_pol_logits)` (Bug 2 Fix).
    """
    bin_targets = (pol_targets > 0.0).to(dtype=raw_pol_logits.dtype)
    loss_bce = F.binary_cross_entropy_with_logits(raw_pol_logits, bin_targets)
    loss_reg = F.smooth_l1_loss(tanh_pol_preds, pol_targets.to(dtype=tanh_pol_preds.dtype), beta=0.2)
    return loss_bce + 0.25 * loss_reg


def compute_multitask_ug_losses(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    batch_items: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute clean multi-task Chomskyan structural losses with `W_concept_weight` frozen."""
    pad_id = int(ug_encoder.pad_token_id)
    seqs = [it["token_ids"] for it in batch_items]
    max_l = max(len(s) for s in seqs)
    bsz = len(batch_items)
    nb = device.type == "cuda"

    ids_cpu, _ = pack_id_sequences(seqs, max_len=max_l, pad_id=pad_id)
    roles_cpu = torch.zeros((bsz, max_l), dtype=torch.long)
    for i, it in enumerate(batch_items):
        r_seq = it["role_ids"][:max_l]
        if r_seq:
            roles_cpu[i, : len(r_seq)] = torch.tensor(r_seq, dtype=torch.long)

    ids_dev = ids_cpu.to(device=device, non_blocking=nb)
    roles_dev = roles_cpu.to(device=device, non_blocking=nb)
    attn_mask = (ids_dev != pad_id).float()

    with _fp32_autocast_ctx(device.type):
        out = ug_encoder.encode_ug(
            ids_dev,
            attention_mask=attn_mask,
            compute_hsub=True,
            compute_isolated_concepts=True,
        )
        valid_mask = attn_mask > 0

        # 1a. Token-level grammatical role CE + predicate head BCE
        tok_logits = out["tok_role_logits"].float()
        loss_role_ce = F.cross_entropy(
            tok_logits[valid_mask],
            roles_dev[valid_mask],
            label_smoothing=0.02,
        )

        is_pred_tok = (roles_dev == ug_mod.ROLE_PRED).float()
        content_mask = out["content_mask"]
        head_logits = out["clause_head_logits"].float()
        loss_head_bce = F.binary_cross_entropy_with_logits(
            head_logits[content_mask],
            is_pred_tok[content_mask],
            pos_weight=head_logits.new_tensor(3.0),
        )

        # 1b. Explicit Role-Attention Alignment + 2. Non-Vanishing Compositional Polarity BCE
        sel_clauses = out["selected_clause_ids"].detach().cpu()
        role_attn = out["role_attn"].float()
        frame_pol = out["frame_polarity"].float()
        frame_pol_logits = out["frame_polarity_logits"].float()
        frames = out["frames"].float()

        attn_losses: List[torch.Tensor] = []
        pol_preds: List[torch.Tensor] = []
        pol_logit_preds: List[torch.Tensor] = []
        pol_tgts: List[float] = []

        for b_idx, it in enumerate(batch_items):
            n_cl = int(it["num_clauses"])
            for k in range(min(n_cl, ug_mod.NUM_EVENT_FRAMES)):
                c_id = int(sel_clauses[b_idx, k].item())
                if c_id < 0 or c_id >= n_cl:
                    continue
                pol_preds.append(frame_pol[b_idx, k])
                pol_logit_preds.append(frame_pol_logits[b_idx, k])
                pol_tgts.append(float(it["clause_polarities"][c_id]))

                for r_slot, r_tok_id in (
                    (0, ug_mod.ROLE_PRED),
                    (1, ug_mod.ROLE_ARG0),
                    (2, ug_mod.ROLE_ARG1),
                ):
                    sp = it["clause_spans"].get((c_id, r_tok_id), [])
                    if sp:
                        sp_t = torch.tensor(sp, device=device, dtype=torch.long)
                        alpha_span = role_attn[b_idx, k, r_slot].index_select(0, sp_t)
                        mass_loss = -torch.log(alpha_span.sum().clamp(min=1e-7))
                        unif_loss = -torch.log(alpha_span.clamp(min=1e-7)).mean()
                        attn_losses.append(0.8 * mass_loss + 0.2 * unif_loss)

        loss_role_attn = (
            torch.stack(attn_losses).mean() if attn_losses else tok_logits.new_tensor(0.0)
        )
        loss_tok_role = loss_role_ce + 0.5 * loss_head_bce + 0.6 * loss_role_attn

        if pol_preds:
            p_pred_t = torch.stack(pol_preds)
            p_logit_t = torch.stack(pol_logit_preds)
            p_tgt_t = torch.tensor(pol_tgts, device=device, dtype=torch.float32)
            loss_pol = compute_polarity_supervision_loss(p_logit_t, p_pred_t, p_tgt_t)
        else:
            loss_pol = tok_logits.new_tensor(0.0)

        # 3. Proposition Equivalence (`1 - frame_set_cosine` + in-batch InfoNCE; W_concept stays frozen!)
        uid_map: Dict[str, int] = {}
        prop_ids_list: List[int] = []
        for it in batch_items:
            u = it["prop_uid"]
            if u not in uid_map:
                uid_map[u] = len(uid_map)
            prop_ids_list.append(uid_map[u])
        pid_t = torch.tensor(prop_ids_list, device=device, dtype=torch.long)
        same_prop = pid_t.unsqueeze(0) == pid_t.unsqueeze(1)
        diag_b = torch.eye(bsz, device=device, dtype=torch.bool)
        pos_prop = same_prop & (~diag_b)

        f_sim_mat = ug_mod.pairwise_frame_set_cosine(
            frames, frames, pres_x=out["frame_presence"], pres_y=out["frame_presence"]
        )
        loss_pos_align = (
            (1.0 - f_sim_mat[pos_prop]).mean()
            if bool(pos_prop.any())
            else tok_logits.new_tensor(0.0)
        )
        loss_prop_nce = _masked_multipos_infonce(f_sim_mat, same_prop, tau=0.08)
        loss_equiv = loss_pos_align + 0.4 * loss_prop_nce

        # 4. #081 32-D `h_sub` & lexical backbone fidelity preservation
        loss_hsub = 2.0 * F.mse_loss(out["h_sub"][valid_mask], out["h_sub_frozen"][valid_mask])
        loss_htok_anchor = 0.5 * F.mse_loss(
            out["h_tokens_active"][valid_mask], out["h_tokens_frozen"][valid_mask]
        )
        loss_hsub_keep = loss_hsub + loss_htok_anchor

        total_loss = (
            1.0 * loss_tok_role
            + 1.5 * loss_pol
            + 0.8 * loss_equiv
            + 1.0 * loss_hsub_keep
        )

    metrics = {
        "loss_total": float(total_loss.detach().cpu().item()),
        "loss_tok_role": float(loss_tok_role.detach().cpu().item()),
        "loss_pol": float(loss_pol.detach().cpu().item()),
        "loss_xling_concept": 0.0,
        "loss_equiv": float(loss_equiv.detach().cpu().item()),
        "loss_hsub_keep": float(loss_hsub_keep.detach().cpu().item()),
    }
    return total_loss, metrics


def train_p1_ug_encoder(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
    blacklist: Optional[Dict[str, Set[str]]] = None,
    wild_corpus_path: Optional[str] = DEFAULT_WILD_CORPUS_PATH,
    steps: int = 650,
    lr: float = 1.2e-3,
    backbone_lr_scale: float = 0.08,
    weight_decay: float = 1e-2,
    seed: int = 133,
    log_every: int = 100,
) -> Dict[str, Any]:
    """Calibrate frozen cross-lingual concept PCA subspace and train `P1UGRoleFrameEncoder`."""
    t0 = time.time()
    calib_stats = calibrate_ug_from_training_lexicon(
        ug_encoder,
        tokenizer=tokenizer,
        device=device,
        blacklist=blacklist,
        wild_corpus_path=wild_corpus_path,
    )

    backbone_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = []
    for name, p in ug_encoder.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = [
        {"params": head_params, "lr": float(lr), "base_lr": float(lr)},
        {
            "params": backbone_params,
            "lr": float(lr) * float(backbone_lr_scale),
            "base_lr": float(lr) * float(backbone_lr_scale),
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))
    rng = random.Random(seed)

    history: List[Dict[str, float]] = []
    ug_encoder.train()

    for step in range(int(steps)):
        for pg in optimizer.param_groups:
            pg["lr"] = _cosine_lr(step, max(1, int(steps)), pg["base_lr"])

        batch_items = sample_structural_training_batch(
            rng,
            tokenizer=tokenizer,
            vocab_size=int(ug_encoder.vocab_size),
            pad_id=int(ug_encoder.pad_token_id),
        )
        optimizer.zero_grad(set_to_none=True)
        loss, step_m = compute_multitask_ug_losses(ug_encoder, batch_items, device=device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in ug_encoder.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()

        if step == 0 or (step + 1) == int(steps) or (log_every > 0 and (step + 1) % log_every == 0):
            rec = {"step": step + 1, **step_m}
            history.append(rec)
            if log_every > 0 and int(steps) >= 50:
                print(
                    f"[P1-UG Train] step {step + 1:4d}/{steps} | "
                    f"tot={step_m['loss_total']:.3f} role={step_m['loss_tok_role']:.3f} "
                    f"pol={step_m['loss_pol']:.3f} eq={step_m['loss_equiv']:.3f} "
                    f"hsub={step_m['loss_hsub_keep']:.4f}",
                    flush=True,
                )

    ug_encoder.eval()
    n_trainable = sum(p.numel() for p in ug_encoder.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in ug_encoder.parameters() if not p.requires_grad)

    return {
        "steps": int(steps),
        "elapsed_sec": float(time.time() - t0),
        "trainable_params": int(n_trainable),
        "frozen_params": int(n_frozen),
        "calibration": calib_stats,
        "history": history,
    }


# ---------------------------------------------------------------------------
# 6. Hard Gate A — Zero-Shot Evaluation on Unmodified #132 (T1..T5 + h_sub)
# ---------------------------------------------------------------------------


def fit_subspace_procrustes_transform_fp64(
    src_en: torch.Tensor,
    tgt_zh: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Exact Thin-QR reduction of `probe132.fit_orthogonal_procrustes_fp64` when `2N < D`."""
    x = src_en.detach().cpu().to(dtype=torch.float64)
    y = tgt_zh.detach().cpu().to(dtype=torch.float64)
    n_rows, d_dim = x.shape
    if 2 * n_rows >= d_dim:
        r_full = probe132.fit_orthogonal_procrustes_fp64(x, y)
        return lambda v: v.to(torch.float64) @ r_full

    joint_t = torch.cat([x, y], dim=0).t()
    q_basis, _ = torch.linalg.qr(joint_t, mode="reduced")
    x_sub = x @ q_basis
    y_sub = y @ q_basis
    r_sub = probe132.fit_orthogonal_procrustes_fp64(x_sub, y_sub)
    m_dim = r_sub.shape[0]
    delta_sub = r_sub - torch.eye(m_dim, dtype=torch.float64)

    def _apply(vec: torch.Tensor) -> torch.Tensor:
        vf = vec.to(dtype=torch.float64)
        return vf + ((vf @ q_basis) @ delta_sub) @ q_basis.t()

    return _apply


def _compute_fast_procrustes_loocv_fold(
    vec_map: Dict[str, torch.Tensor],
    suite_families: Sequence[Dict[str, str]],
    held_out_idx: int,
    pair_keys: Sequence[Tuple[str, str]],
    zh_keys: Sequence[str],
    en_keys: Sequence[str],
) -> Callable[[str, str], float]:
    train_zh = [
        vec_map[fam[zk]].detach().cpu().to(torch.float64)
        for j, fam in enumerate(suite_families)
        if j != held_out_idx
        for zk in zh_keys
    ]
    train_en = [
        vec_map[fam[ek]].detach().cpu().to(torch.float64)
        for j, fam in enumerate(suite_families)
        if j != held_out_idx
        for ek in en_keys
    ]
    mu_zh = torch.stack(train_zh, dim=0).mean(dim=0)
    mu_en = torch.stack(train_en, dim=0).mean(dim=0)

    src_en_pairs: List[torch.Tensor] = []
    tgt_zh_pairs: List[torch.Tensor] = []
    for j, fam in enumerate(suite_families):
        if j == held_out_idx:
            continue
        for ek, zk in pair_keys:
            src_en_pairs.append(
                F.normalize(
                    vec_map[fam[ek]].detach().cpu().to(torch.float64) - mu_en,
                    p=2,
                    dim=-1,
                    eps=1e-12,
                )
            )
            tgt_zh_pairs.append(
                F.normalize(
                    vec_map[fam[zk]].detach().cpu().to(torch.float64) - mu_zh,
                    p=2,
                    dim=-1,
                    eps=1e-12,
                )
            )

    apply_r = fit_subspace_procrustes_transform_fp64(
        torch.stack(src_en_pairs, dim=0),
        torch.stack(tgt_zh_pairs, dim=0),
    )
    aligned_cache: Dict[str, torch.Tensor] = {}

    def _get(text: str) -> torch.Tensor:
        if text not in aligned_cache:
            v = vec_map[text].detach().cpu().to(torch.float64)
            if probe132._detect_lang(text) == "zh":
                aligned_cache[text] = F.normalize(v - mu_zh, p=2, dim=-1, eps=1e-12)
            else:
                ec = F.normalize(v - mu_en, p=2, dim=-1, eps=1e-12)
                aligned_cache[text] = F.normalize(apply_r(ec), p=2, dim=-1, eps=1e-12)
        return aligned_cache[text]

    return lambda a, b: float(torch.dot(_get(a), _get(b)).item())


def evaluate_vector_map_across_views_fast(
    vec_map: Dict[str, torch.Tensor],
    family_records: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Exact Thin-QR-accelerated equivalent of `probe132.evaluate_vector_map_across_views`."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {"T1": {}, "T2": {}, "T3": {}, "T4": {}}

    def _raw_sim(a: str, b: str) -> float:
        va = F.normalize(vec_map[a].detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
        vb = F.normalize(vec_map[b].detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
        return float(torch.dot(va, vb).item())

    lofo_getter = probe132.build_lofo_centered_family_getter(vec_map, family_records)

    out["T1"]["raw"] = probe132.evaluate_t1_with_family_sims(
        probe132.T1_XLING_ROLE_FAMILIES, lambda _i: _raw_sim
    )
    out["T1"]["lang_centered"] = probe132.evaluate_t1_with_family_sims(
        probe132.T1_XLING_ROLE_FAMILIES, lambda i: lofo_getter(f"T1:{i}")
    )
    t1_folds = [
        _compute_fast_procrustes_loocv_fold(
            vec_map,
            probe132.T1_XLING_ROLE_FAMILIES,
            i,
            pair_keys=(("E_AB", "Z_AB"), ("E_BA", "Z_BA")),
            zh_keys=("Z_AB", "Z_BA"),
            en_keys=("E_AB", "E_BA"),
        )
        for i in range(len(probe132.T1_XLING_ROLE_FAMILIES))
    ]
    out["T1"]["procrustes_loocv"] = probe132.evaluate_t1_with_family_sims(
        probe132.T1_XLING_ROLE_FAMILIES, lambda i: t1_folds[i]
    )

    out["T2"]["raw"] = probe132.evaluate_t2_with_family_sims(
        probe132.T2_VOICE_FAMILIES, lambda _i: _raw_sim
    )
    out["T2"]["lang_centered"] = probe132.evaluate_t2_with_family_sims(
        probe132.T2_VOICE_FAMILIES, lambda i: lofo_getter(f"T2:{i}")
    )
    t2_folds = [
        _compute_fast_procrustes_loocv_fold(
            vec_map,
            probe132.T2_VOICE_FAMILIES,
            i,
            pair_keys=(
                ("E_pass_AB", "Z_act_AB"),
                ("E_pass_BA", "Z_act_BA"),
                ("E_pass_AB", "Z_bei_AB"),
                ("E_pass_BA", "Z_bei_BA"),
            ),
            zh_keys=("Z_act_AB", "Z_ba_AB", "Z_bei_AB", "Z_act_BA", "Z_ba_BA", "Z_bei_BA"),
            en_keys=("E_pass_AB", "E_pass_BA"),
        )
        for i in range(len(probe132.T2_VOICE_FAMILIES))
    ]
    out["T2"]["procrustes_loocv"] = probe132.evaluate_t2_with_family_sims(
        probe132.T2_VOICE_FAMILIES, lambda i: t2_folds[i]
    )

    out["T3"]["raw"] = probe132.evaluate_t3_with_family_sims(
        probe132.T3_NEG_FAMILIES, lambda _i: _raw_sim
    )
    out["T3"]["lang_centered"] = probe132.evaluate_t3_with_family_sims(
        probe132.T3_NEG_FAMILIES, lambda i: lofo_getter(f"T3:{i}")
    )
    t3_folds = [
        _compute_fast_procrustes_loocv_fold(
            vec_map,
            probe132.T3_NEG_FAMILIES,
            i,
            pair_keys=(("E_pos", "Z_pos"), ("E_neg", "Z_neg")),
            zh_keys=("Z_pos", "Z_dneg", "Z_neg"),
            en_keys=("E_pos", "E_neg"),
        )
        for i in range(len(probe132.T3_NEG_FAMILIES))
    ]
    out["T3"]["procrustes_loocv"] = probe132.evaluate_t3_with_family_sims(
        probe132.T3_NEG_FAMILIES, lambda i: t3_folds[i]
    )

    out["T4"]["raw"] = probe132.evaluate_t4_with_family_sims(
        probe132.T4_BINDING_FAMILIES, lambda _i: _raw_sim
    )
    out["T4"]["lang_centered"] = probe132.evaluate_t4_with_family_sims(
        probe132.T4_BINDING_FAMILIES, lambda i: lofo_getter(f"T4:{i}")
    )
    t4_folds = [
        _compute_fast_procrustes_loocv_fold(
            vec_map,
            probe132.T4_BINDING_FAMILIES,
            i,
            pair_keys=(
                ("E_orig", "Z_orig"),
                ("E_cross_bind", "Z_cross_bind"),
                ("E_clause_flip", "Z_clause_flip"),
                ("E_cross_clause_flip", "Z_cross_clause_flip"),
            ),
            zh_keys=("Z_orig", "Z_clause_flip", "Z_cross_bind", "Z_cross_clause_flip"),
            en_keys=("E_orig", "E_clause_flip", "E_cross_bind", "E_cross_clause_flip"),
        )
        for i in range(len(probe132.T4_BINDING_FAMILIES))
    ]
    out["T4"]["procrustes_loocv"] = probe132.evaluate_t4_with_family_sims(
        probe132.T4_BINDING_FAMILIES, lambda i: t4_folds[i]
    )
    return out


def build_frameset_family_getter(
    frame_map: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    family_records: Sequence[Dict[str, Any]],
    centered: bool = False,
) -> Callable[[str], Callable[[str, str], float]]:
    if not centered:
        cache: Dict[Tuple[str, str], float] = {}

        def _raw_get(_fam_uid: str) -> Callable[[str, str], float]:
            def _sim(a: str, b: str) -> float:
                key = (a, b) if a <= b else (b, a)
                if key not in cache:
                    fa, pa = frame_map[a]
                    fb, pb = frame_map[b]
                    cache[key] = float(ug_mod.frame_set_cosine(fa, pa, fb, pb).item())
                return cache[key]

            return _sim

        return _raw_get

    zh_sum = torch.zeros(ug_mod.FRAME_DIM, dtype=torch.float64)
    en_sum = torch.zeros(ug_mod.FRAME_DIM, dtype=torch.float64)
    zh_w = 0.0
    en_w = 0.0
    fam_acc: Dict[str, Tuple[torch.Tensor, float, torch.Tensor, float]] = {}

    def _acc_texts(texts: Sequence[str]) -> Tuple[torch.Tensor, float]:
        v_s = torch.zeros(ug_mod.FRAME_DIM, dtype=torch.float64)
        w_s = 0.0
        for t in texts:
            if t not in frame_map:
                continue
            fr, pr = frame_map[t]
            fr64 = fr.detach().cpu().to(torch.float64)
            pr64 = pr.detach().cpu().to(torch.float64)
            act = pr64 > 1e-4
            if bool(act.any()):
                v_s += fr64[act].sum(dim=0)
                w_s += float(act.to(torch.float64).sum().item())
        return v_s, w_s

    for rec in family_records:
        zv, zw = _acc_texts(rec["zh"])
        ev, ew = _acc_texts(rec["en"])
        fam_acc[rec["fam_uid"]] = (zv, zw, ev, ew)
        zh_sum += zv
        zh_w += zw
        en_sum += ev
        en_w += ew

    def _ctr_get(fam_uid: str) -> Callable[[str, str], float]:
        zv, zw, ev, ew = fam_acc.get(
            fam_uid,
            (
                torch.zeros(ug_mod.FRAME_DIM, dtype=torch.float64),
                0.0,
                torch.zeros(ug_mod.FRAME_DIM, dtype=torch.float64),
                0.0,
            ),
        )
        mu_zh = ((zh_sum - zv) / max(1.0, zh_w - zw)).to(torch.float32)
        mu_en = ((en_sum - ev) / max(1.0, en_w - ew)).to(torch.float32)

        def _prep(t: str) -> Tuple[torch.Tensor, torch.Tensor]:
            fr, pr = frame_map[t]
            mu = mu_zh if probe132._detect_lang(t) == "zh" else mu_en
            act = (pr > 1e-4).unsqueeze(-1)
            fr_c = torch.where(act, fr.float() - mu.unsqueeze(0), torch.zeros_like(fr.float()))
            return fr_c, pr

        def _sim(a: str, b: str) -> float:
            fa, pa = _prep(a)
            fb, pb = _prep(b)
            return float(ug_mod.frame_set_cosine(fa, pa, fb, pb).item())

        return _sim

    return _ctr_get


@torch.no_grad()
def evaluate_ug_t5_tok_probe(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
    ridge_lambda: float = 10.0,
    batch_size: int = 128,
    max_items_per_split: Optional[int] = None,
) -> Dict[str, Any]:
    """Run `#132` `T5_tok_probe` across `L6_active`, `h_rel`, `h_role_tok`, `h_sub`, `surface_rel_pos`."""
    splits_data = probe132.build_t5_dataset(
        tokenizer,
        vocab_size=int(ug_encoder.vocab_size),
        pad_id=int(ug_encoder.pad_token_id),
    )
    if max_items_per_split is not None and int(max_items_per_split) > 0:
        cap = int(max_items_per_split)
        all_items = splits_data["train"][:cap] + splits_data["test"][:cap]
    else:
        all_items = splits_data["train"] + splits_data["test"]

    pad_id = int(ug_encoder.pad_token_id)
    seqs = [
        remap_ids_safe_ug(it["token_ids"], vocab_size=int(ug_encoder.vocab_size), pad_id=pad_id)
        for it in all_items
    ]
    max_l = max((len(s) for s in seqs), default=1)
    ids_cpu, lens_cpu = pack_id_sequences(seqs, max_len=max_l, pad_id=pad_id)
    nb = device.type == "cuda"

    feat_names = ["L_top_frozen", "L_top_active", "h_rel", "h_role_tok", "h_sub", "surface_rel_pos"]
    span_vecs: Dict[str, List[torch.Tensor]] = {k: [] for k in feat_names}
    span_meta: List[Dict[str, Any]] = []

    ug_encoder.eval()
    for start in range(0, len(all_items), batch_size):
        end = min(start + batch_size, len(all_items))
        b_ids = ids_cpu[start:end].to(device=device, non_blocking=nb)
        b_mask = (b_ids != pad_id).float()
        # Pass-1 token features only (skip Pass-2 constituent `z_god` for 1,920 token-probe items)
        out = ug_encoder.encode_ug(
            b_ids, attention_mask=b_mask, compute_hsub=True, compute_isolated_concepts=False
        )

        tensors_cpu = {
            "L_top_frozen": out["h_tokens_frozen"].detach().float().cpu(),
            "L_top_active": out["h_tokens_active"].detach().float().cpu(),
            "h_rel": out["h_rel"].detach().float().cpu(),
            "h_role_tok": out["h_role_tok"].detach().float().cpu(),
            "h_sub": out["h_sub"].detach().float().cpu(),
        }
        for loc_i, item_idx in enumerate(range(start, end)):
            item = all_items[item_idx]
            seq_len = float(max(int(lens_cpu[item_idx].item()), 1))
            for sp in item["spans"]:
                ts, te = int(sp["tok_start"]), int(sp["tok_end"])
                for k_name, t_batch in tensors_cpu.items():
                    pooled = t_batch[loc_i, ts:te].mean(dim=0)
                    span_vecs[k_name].append(F.normalize(pooled, p=2, dim=-1, eps=1e-8))
                mean_pos = (0.5 * float(ts + te - 1) + 0.5) / seq_len
                span_vecs["surface_rel_pos"].append(torch.tensor([mean_pos], dtype=torch.float32))
                span_meta.append(
                    {
                        "split": item["split"],
                        "prop_id": item["prop_id"],
                        "construction": item["construction"],
                        "lang": item["lang"],
                        "role": int(sp["role"]),
                    }
                )

    stacked = {k: torch.stack(v, dim=0).to(torch.float64) for k, v in span_vecs.items()}
    labels = torch.tensor([m["role"] for m in span_meta], dtype=torch.float64)

    def _sel(split: str, constructions: Sequence[str]) -> torch.Tensor:
        cset = set(constructions)
        return torch.tensor(
            [i for i, m in enumerate(span_meta) if m["split"] == split and m["construction"] in cset],
            dtype=torch.long,
        )

    idx_tr_zh_svo = _sel("train", ("ZH_SVO",))
    idx_te_zh_svo = _sel("test", ("ZH_SVO",))
    idx_te_zh_bei = _sel("test", ("ZH_BEI",))
    idx_tr_zh_svo_bei = _sel("train", ("ZH_SVO", "ZH_BEI"))
    idx_te_zh_ba = _sel("test", ("ZH_BA",))
    idx_tr_en_act = _sel("train", ("EN_ACT",))
    idx_te_en_act = _sel("test", ("EN_ACT",))
    idx_te_en_pass = _sel("test", ("EN_PASS",))
    idx_tr_zh_all = _sel("train", ("ZH_SVO", "ZH_BA", "ZH_BEI"))
    idx_tr_en_all = _sel("train", ("EN_ACT", "EN_PASS"))
    idx_te_en_all = _sel("test", ("EN_ACT", "EN_PASS"))

    zh_prop_idx: Dict[str, List[int]] = {}
    en_prop_idx: Dict[str, List[int]] = {}
    for i, m in enumerate(span_meta):
        if m["split"] == "train":
            (zh_prop_idx if m["lang"] == "zh" else en_prop_idx).setdefault(m["prop_id"], []).append(i)
    shared_props = sorted(set(zh_prop_idx.keys()) & set(en_prop_idx.keys()))

    per_feature: Dict[str, Dict[str, Dict[str, float]]] = {}
    for fname in feat_names:
        x_all = stacked[fname]
        dim = x_all.shape[1]
        res: Dict[str, Dict[str, float]] = {
            "in_ZH_SVO": probe132.fit_predict_ridge_fp64(
                x_all[idx_tr_zh_svo], labels[idx_tr_zh_svo], x_all[idx_te_zh_svo], labels[idx_te_zh_svo], ridge_lambda
            ),
            "ZH_SVO_to_ZH_BEI": probe132.fit_predict_ridge_fp64(
                x_all[idx_tr_zh_svo], labels[idx_tr_zh_svo], x_all[idx_te_zh_bei], labels[idx_te_zh_bei], ridge_lambda
            ),
            "ZH_SVO_BEI_to_ZH_BA": probe132.fit_predict_ridge_fp64(
                x_all[idx_tr_zh_svo_bei], labels[idx_tr_zh_svo_bei], x_all[idx_te_zh_ba], labels[idx_te_zh_ba], ridge_lambda
            ),
            "in_EN_ACT": probe132.fit_predict_ridge_fp64(
                x_all[idx_tr_en_act], labels[idx_tr_en_act], x_all[idx_te_en_act], labels[idx_te_en_act], ridge_lambda
            ),
            "EN_ACT_to_EN_PASS": probe132.fit_predict_ridge_fp64(
                x_all[idx_tr_en_act], labels[idx_tr_en_act], x_all[idx_te_en_pass], labels[idx_te_en_pass], ridge_lambda
            ),
            "ZH_ALL_to_EN_ALL_raw": probe132.fit_predict_ridge_fp64(
                x_all[idx_tr_zh_all], labels[idx_tr_zh_all], x_all[idx_te_en_all], labels[idx_te_en_all], ridge_lambda
            ),
        }
        mu_zh = x_all[idx_tr_zh_all].mean(dim=0, keepdim=True)
        mu_en = x_all[idx_tr_en_all].mean(dim=0, keepdim=True)
        x_tr_c = x_all[idx_tr_zh_all] - mu_zh
        x_te_c = x_all[idx_te_en_all] - mu_en
        if dim > 1:
            x_tr_c = F.normalize(x_tr_c, p=2, dim=-1, eps=1e-12)
            x_te_c = F.normalize(x_te_c, p=2, dim=-1, eps=1e-12)
        res["ZH_ALL_to_EN_ALL_centered"] = probe132.fit_predict_ridge_fp64(
            x_tr_c, labels[idx_tr_zh_all], x_te_c, labels[idx_te_en_all], ridge_lambda
        )
        if dim > 1 and shared_props:
            src_b = [
                F.normalize(
                    x_all[torch.tensor(en_prop_idx[p])].mean(0) - mu_en.squeeze(0),
                    p=2,
                    dim=-1,
                    eps=1e-12,
                )
                for p in shared_props
            ]
            tgt_b = [
                F.normalize(
                    x_all[torch.tensor(zh_prop_idx[p])].mean(0) - mu_zh.squeeze(0),
                    p=2,
                    dim=-1,
                    eps=1e-12,
                )
                for p in shared_props
            ]
            r_u_fn = fit_subspace_procrustes_transform_fp64(
                torch.stack(src_b, 0), torch.stack(tgt_b, 0)
            )
            x_te_p = F.normalize(r_u_fn(x_te_c), p=2, dim=-1, eps=1e-12)
            res["ZH_ALL_to_EN_ALL_procrustes"] = probe132.fit_predict_ridge_fp64(
                x_tr_c, labels[idx_tr_zh_all], x_te_p, labels[idx_te_en_all], ridge_lambda
            )
        else:
            res["ZH_ALL_to_EN_ALL_procrustes"] = dict(res["ZH_ALL_to_EN_ALL_centered"])
        per_feature[fname] = res

    return {
        "feature_names": feat_names,
        "per_feature": per_feature,
    }


@torch.no_grad()
def evaluate_hard_gate_a(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    frozen_p1_zgod_map: Dict[str, torch.Tensor],
    tokenizer: Any,
    device: torch.device,
    max_len: int = 160,
    batch_size: int = 64,
    t5_max_items_per_split: Optional[int] = None,
) -> Dict[str, Any]:
    """Run zero-shot `#132` `T1..T5` + `32-D h_sub` fidelity check on `P1UGRoleFrameEncoder`."""
    t0 = time.time()
    ug_encoder.eval()
    all_texts = probe132.collect_all_t1_to_t4_texts()
    pad_id = int(ug_encoder.pad_token_id)
    vocab_size = int(ug_encoder.vocab_size)

    seqs = [
        encode_ug_text_ids(t, tokenizer, vocab_size=vocab_size, pad_id=pad_id, max_len=max_len)
        for t in all_texts
    ]
    eff_max = min(max_len, max((len(s) for s in seqs), default=1))
    ids_cpu, _ = pack_id_sequences(seqs, max_len=eff_max, pad_id=pad_id)
    nb = device.type == "cuda"

    flat_vecs: List[torch.Tensor] = []
    frames_list: List[torch.Tensor] = []
    pres_list: List[torch.Tensor] = []
    hsub_token_cos: List[torch.Tensor] = []
    native_hsub_cos_list: List[torch.Tensor] = []

    for s in range(0, len(all_texts), batch_size):
        e = min(s + batch_size, len(all_texts))
        b_ids = ids_cpu[s:e].to(device=device, non_blocking=nb)
        b_mask = (b_ids != pad_id).float()
        out = ug_encoder.encode_ug(
            b_ids,
            attention_mask=b_mask,
            compute_hsub=True,
            compute_isolated_concepts=True,
        )

        flat_vecs.append(out["z_ug_1024"].detach().float().cpu())
        frames_list.append(out["frames"].detach().float().cpu())
        pres_list.append(out["frame_presence"].detach().float().cpu())

        valid_tok = b_mask > 0
        cos_tok = F.cosine_similarity(
            out["h_sub"][valid_tok].float(),
            out["h_sub_frozen"][valid_tok].float(),
            dim=-1,
            eps=1e-8,
        )
        hsub_token_cos.append(cos_tok.detach().cpu())

        if s == 0:
            h_nat_cur = ug_encoder.backbone.encode_char_subspace(b_ids, attention_mask=b_mask)
            h0 = ug_encoder.backbone.get_normalized_embeddings(b_ids)
            hf = h0
            for idx_l in range(ug_encoder.n_freeze):
                hf = ug_encoder.backbone.layers[idx_l](hf, b_mask)
            for flayer in ug_encoder.frozen_top_layers:
                hf = flayer(hf, b_mask)
            hf = ug_encoder.frozen_final_ln(hf)
            h_nat_ref = ug_encoder.backbone._project_char_subspace_from_tokens(hf, b_mask, center=True)
            native_hsub_cos_list.append(
                F.cosine_similarity(
                    h_nat_cur[valid_tok].float(),
                    h_nat_ref[valid_tok].float(),
                    dim=-1,
                    eps=1e-8,
                ).detach().cpu()
            )

    flat_cat = torch.cat(flat_vecs, dim=0)
    frames_cat = torch.cat(frames_list, dim=0)
    pres_cat = torch.cat(pres_list, dim=0)
    all_hsub_cos = torch.cat(hsub_token_cos, dim=0)

    flat_map = {t: flat_cat[i] for i, t in enumerate(all_texts)}
    frame_map = {t: (frames_cat[i], pres_cat[i]) for i, t in enumerate(all_texts)}
    family_records = probe132._collect_benchmark_family_records()

    ev_frozen = evaluate_vector_map_across_views_fast(frozen_p1_zgod_map, family_records=family_records)
    ev_ug_flat = evaluate_vector_map_across_views_fast(flat_map, family_records=family_records)

    ev_ug_fset: Dict[str, Dict[str, Dict[str, float]]] = {"T1": {}, "T2": {}, "T3": {}, "T4": {}}
    for view, is_ctr in (("raw", False), ("lang_centered", True)):
        f_get = build_frameset_family_getter(frame_map, family_records, centered=is_ctr)
        ev_ug_fset["T1"][view] = probe132.evaluate_t1_with_family_sims(
            probe132.T1_XLING_ROLE_FAMILIES, lambda i, g=f_get: g(f"T1:{i}")
        )
        ev_ug_fset["T2"][view] = probe132.evaluate_t2_with_family_sims(
            probe132.T2_VOICE_FAMILIES, lambda i, g=f_get: g(f"T2:{i}")
        )
        ev_ug_fset["T3"][view] = probe132.evaluate_t3_with_family_sims(
            probe132.T3_NEG_FAMILIES, lambda i, g=f_get: g(f"T3:{i}")
        )
        ev_ug_fset["T4"][view] = probe132.evaluate_t4_with_family_sims(
            probe132.T4_BINDING_FAMILIES, lambda i, g=f_get: g(f"T4:{i}")
        )

    t5_ug = evaluate_ug_t5_tok_probe(
        ug_encoder,
        tokenizer=tokenizer,
        device=device,
        max_items_per_split=t5_max_items_per_split,
    )

    hsub_mean = float(all_hsub_cos.mean().item())
    hsub_min = float(all_hsub_cos.min().item())
    hsub_p05 = float(torch.quantile(all_hsub_cos, 0.05).item())
    native_hsub_mean = (
        float(torch.cat(native_hsub_cos_list, dim=0).mean().item())
        if native_hsub_cos_list
        else hsub_mean
    )

    fset_t1 = max(
        ev_ug_fset["T1"]["raw"]["xling_4quad_acc"],
        ev_ug_fset["T1"]["lang_centered"]["xling_4quad_acc"],
    )
    fset_t2_pass = max(
        ev_ug_fset["T2"]["raw"]["zh_passive_vs_actswap_acc"],
        ev_ug_fset["T2"]["lang_centered"]["zh_passive_vs_actswap_acc"],
    )
    fset_t2_xpass = max(
        ev_ug_fset["T2"]["raw"]["xling_act_to_enpass_4quad_acc"],
        ev_ug_fset["T2"]["lang_centered"]["xling_act_to_enpass_4quad_acc"],
    )
    fset_t3_dneg = ev_ug_fset["T3"]["raw"]["zh_dneg_vs_sneg_acc"]
    fset_t3_xpol = max(
        ev_ug_fset["T3"]["raw"]["xling_polarity_4quad_acc"],
        ev_ug_fset["T3"]["lang_centered"]["xling_polarity_4quad_acc"],
    )
    fset_t4_flip = ev_ug_fset["T4"]["raw"]["zh_flip_vs_cross_acc"]
    fset_t4_xbind = max(
        ev_ug_fset["T4"]["raw"]["xling_binding_4quad_acc"],
        ev_ug_fset["T4"]["lang_centered"]["xling_binding_4quad_acc"],
    )
    fset_t4_xcflip = max(
        ev_ug_fset["T4"]["raw"]["xling_binding_clauseflip_4quad_acc"],
        ev_ug_fset["T4"]["lang_centered"]["xling_binding_clauseflip_4quad_acc"],
    )

    rtok = t5_ug["per_feature"]["h_role_tok"]
    t5_svo_bei = rtok["ZH_SVO_to_ZH_BEI"]["acc"]
    t5_en_pass = rtok["EN_ACT_to_EN_PASS"]["acc"]
    t5_zh_en = max(
        rtok["ZH_ALL_to_EN_ALL_raw"]["acc"],
        rtok["ZH_ALL_to_EN_ALL_centered"]["acc"],
        rtok["ZH_ALL_to_EN_ALL_procrustes"]["acc"],
    )

    gate_a_checks = {
        "T1_xling_role_4quad": {"value": fset_t1, "threshold": 0.75, "passed": fset_t1 >= 0.75},
        "T2_passive_voice_inv": {
            "zh_passive_acc": fset_t2_pass,
            "xling_act_to_enpass_acc": fset_t2_xpass,
            "threshold": 0.75,
            "passed": (fset_t2_pass >= 0.75 and fset_t2_xpass >= 0.75),
        },
        "T3_double_neg_polarity": {
            "zh_dneg_acc": fset_t3_dneg,
            "xling_polarity_acc": fset_t3_xpol,
            "threshold": 0.75,
            "passed": (fset_t3_dneg >= 0.75 and fset_t3_xpol >= 0.75),
        },
        "T4_two_clause_binding": {
            "zh_flip_vs_cross_acc": fset_t4_flip,
            "xling_binding_acc": fset_t4_xbind,
            "xling_clauseflip_acc": fset_t4_xcflip,
            "threshold": 0.75,
            "passed": (fset_t4_flip >= 0.75 and fset_t4_xbind >= 0.75),
        },
        "T5_tok_role_transfer": {
            "zh_svo_to_bei_acc": t5_svo_bei,
            "en_act_to_pass_acc": t5_en_pass,
            "zh_all_to_en_all_acc": t5_zh_en,
            "threshold": 0.65,
            "passed": (t5_svo_bei >= 0.65 and t5_en_pass >= 0.65 and t5_zh_en >= 0.65),
        },
        "h_sub_32d_preservation": {
            "mean_cos": hsub_mean,
            "p05_cos": hsub_p05,
            "min_cos": hsub_min,
            "threshold": 0.99,
            "passed": hsub_mean >= 0.99,
        },
    }

    return {
        "elapsed_sec": float(time.time() - t0),
        "h_sub_preservation": {
            "mean_cos": hsub_mean,
            "native_api_mean_cos": native_hsub_mean,
            "p05_cos": hsub_p05,
            "min_cos": hsub_min,
            "num_tokens": int(all_hsub_cos.numel()),
        },
        "suites": {
            "T1_xling_role": {
                "p1v3_z_god_frozen": ev_frozen["T1"],
                "p1_ug_flat_1024": ev_ug_flat["T1"],
                "p1_ug_frame_set": ev_ug_fset["T1"],
            },
            "T2_voice": {
                "p1v3_z_god_frozen": ev_frozen["T2"],
                "p1_ug_flat_1024": ev_ug_flat["T2"],
                "p1_ug_frame_set": ev_ug_fset["T2"],
            },
            "T3_neg": {
                "p1v3_z_god_frozen": ev_frozen["T3"],
                "p1_ug_flat_1024": ev_ug_flat["T3"],
                "p1_ug_frame_set": ev_ug_fset["T3"],
            },
            "T4_binding": {
                "p1v3_z_god_frozen": ev_frozen["T4"],
                "p1_ug_flat_1024": ev_ug_flat["T4"],
                "p1_ug_frame_set": ev_ug_fset["T4"],
            },
            "T5_tok_probe": t5_ug,
        },
        "checks": gate_a_checks,
        "num_passed": sum(1 for c in gate_a_checks.values() if c["passed"]),
        "num_total": len(gate_a_checks),
    }


# ---------------------------------------------------------------------------
# 7. Hard Gate B — Balanced All-Entity Triples & Prototype-Assisted NAT Probe
# ---------------------------------------------------------------------------

PROBE_FUNC_TOKENS: Tuple[str, ...] = (
    "<PAD>",
    "<UNK>",
    "被",
    "把",
    "了",
    "。",
    "；",
    "The",
    "the",
    "was",
    "by",
    ".",
    ";",
)


class ProbeWordVocab:
    """Closed word/morpheme vocabulary for `FrameNATRealizerProbe` surface realization."""

    def __init__(self) -> None:
        self.pad_id: int = 0
        self.unk_id: int = 1
        self.tok2id: Dict[str, int] = {}
        self.id2tok: List[str] = []
        self.func_token_set: FrozenSet[str] = frozenset(PROBE_FUNC_TOKENS)

        for tok in PROBE_FUNC_TOKENS:
            self._add(tok)
        for zh_np, en_np, _ in TRAIN_ENTITY_BANK:
            self._add(zh_np)
            self._add(en_np)
        for vz, v3s, vpast, vpp in TRAIN_TRANSITIVE_VERBS:
            self._add(vz)
            self._add(v3s)
            self._add(vpast)
            self._add(vpp)

    def _add(self, tok: str) -> int:
        if tok not in self.tok2id:
            self.tok2id[tok] = len(self.id2tok)
            self.id2tok.append(tok)
        return self.tok2id[tok]

    @property
    def size(self) -> int:
        return len(self.id2tok)

    def encode_tokens(self, toks: Sequence[str], l_max: int = 32) -> Tuple[List[int], int]:
        ids = [self.tok2id.get(t, self.unk_id) for t in toks if t][:l_max]
        length = len(ids)
        padded = ids + [self.pad_id] * (l_max - length)
        return padded, length

    def decode_tokens(self, ids: Sequence[int], pred_len: Optional[int] = None) -> List[str]:
        lim = len(ids) if pred_len is None else max(0, min(int(pred_len), len(ids)))
        out: List[str] = []
        for tid in ids[:lim]:
            if int(tid) in (self.pad_id, self.unk_id):
                continue
            out.append(self.id2tok[int(tid)])
        return out

    @staticmethod
    def format_surface(toks: Sequence[str], lang_id: int) -> str:
        if lang_id == ug_mod.LANG_ZH:
            return "".join(toks)
        text = ""
        for t in toks:
            if t in (".", ";"):
                text += t
            elif not text:
                text = t
            else:
                text += " " + t
        return text


@torch.no_grad()
def build_probe_vocab_prototypes(
    pvocab: ProbeWordVocab,
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
) -> torch.Tensor:
    """Compute `(V_probe, 64)` `W_concept` lexical prototype matrix for all content tokens in `pvocab`."""
    proto_mat = torch.zeros((pvocab.size, ug_mod.CONCEPT_SLOT_DIM), dtype=torch.float32)
    content_indices: List[int] = []
    content_span_seqs: List[List[int]] = []

    pad_id = int(ug_encoder.pad_token_id)
    vocab_size = int(ug_encoder.vocab_size)
    for tid, tok_str in enumerate(pvocab.id2tok):
        if tok_str in pvocab.func_token_set:
            continue
        content_indices.append(tid)
        content_span_seqs.append(
            encode_ug_text_ids(
                tok_str,
                tokenizer,
                vocab_size=vocab_size,
                pad_id=pad_id,
                max_len=ug_encoder.max_span_len,
            )
        )

    if content_span_seqs:
        c64 = ug_encoder.embed_span_id_sequences(content_span_seqs, device=device).detach().cpu()
        for loc_i, tid in enumerate(content_indices):
            proto_mat[tid] = c64[loc_i]
    return proto_mat.to(device=device, dtype=torch.float32)


def build_gate_b_triple_splits(
    n_ent: int = len(TRAIN_ENTITY_BANK),
    n_v: int = len(TRAIN_TRANSITIVE_VERBS),
    rounds_per_entity: int = 18,
    max_heldout: int = 48,
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """Build strictly disjoint, uniform all-entity (`0..n_ent-1`, even & odd!) Gate B triple splits.

    Bug Fix 3 (Task 133):
      1) Problem: Previous `range(0, n_ent, 2)` + `triple_cap = 448` starved odd-indexed entities
         to `1/448 = 0.2%` training frequency, causing held-out odd entities to decode as frequent
         even entities.
      2) Method: Sweep uniformly across **all `e in range(n_ent)`** for `rounds_per_entity` rounds
         (default `18` rounds -> `1,152` triples: every even AND odd entity appears `>= 15` times
         as Agent and `>= 15` times as Patient, and every verb `0..31` appears `>= 30` times),
         skipping any `is_heldout_triple` pair so intersection with `heldout_triples` is exact `0`.
      3) Caveat: `is_heldout_triple(a, v, b)` is symmetric in `(a, b)`, so reversed `(b, v, a)`
         of any held-out triple is also automatically excluded from `train_triples`.
    """
    heldout_triples: List[Tuple[int, int, int]] = []
    for e_idx in range(n_ent):
        for step_k in range(1, n_ent):
            pt = (e_idx + step_k) % n_ent
            v = (e_idx + 3 * step_k) % n_v
            if is_heldout_triple(e_idx, v, pt):
                heldout_triples.append((e_idx, v, pt))
                break
        if len(heldout_triples) >= max_heldout:
            break

    train_triples: List[Tuple[int, int, int]] = []
    seen_train: Set[Tuple[int, int, int]] = set()

    for r_k in range(int(rounds_per_entity)):
        for ag in range(n_ent):
            v = (ag + 3 * r_k) % n_v
            base_pt = (ag + 5 * r_k + 1) % n_ent
            chosen_pt: Optional[int] = None
            for shift in range(n_ent):
                cand_pt = (base_pt + shift) % n_ent
                if cand_pt == ag:
                    continue
                if is_heldout_triple(ag, v, cand_pt):
                    continue
                if (ag, v, cand_pt) in seen_train:
                    continue
                chosen_pt = cand_pt
                break
            if chosen_pt is not None:
                triple = (ag, v, chosen_pt)
                seen_train.add(triple)
                train_triples.append(triple)

    # Guarantee symmetric Patient balance by ensuring any under-represented Patient gets top-up pairs
    pt_counts = Counter(pt for _, _, pt in train_triples)
    min_target = max(1, int(rounds_per_entity) - 3)
    for pt in range(n_ent):
        shift = 0
        while pt_counts[pt] < min_target and shift < n_ent * 2:
            ag = (pt + 7 + shift) % n_ent
            v = (pt + 2 * shift) % n_v
            shift += 1
            if ag != pt and not is_heldout_triple(ag, v, pt) and (ag, v, pt) not in seen_train:
                seen_train.add((ag, v, pt))
                train_triples.append((ag, v, pt))
                pt_counts[pt] += 1

    ho_set = set(heldout_triples) | {(pt, v, ag) for ag, v, pt in heldout_triples}
    assert len(seen_train & ho_set) == 0, "Gate B train/heldout triple leakage detected!"
    return train_triples, heldout_triples


def _target_tokens_single_clause(
    ag_idx: int,
    v_idx: int,
    pt_idx: int,
    lang_id: int,
    voice_id: int,
) -> List[str]:
    az = TRAIN_ENTITY_BANK[ag_idx][0]
    bz = TRAIN_ENTITY_BANK[pt_idx][0]
    vz, v3s, _, vpp = TRAIN_TRANSITIVE_VERBS[v_idx]

    _, ae, a_art = TRAIN_ENTITY_BANK[ag_idx]
    _, be, b_art = TRAIN_ENTITY_BANK[pt_idx]

    if lang_id == ug_mod.LANG_ZH:
        if voice_id == ug_mod.VOICE_ACTIVE:
            return [az, vz, "了", bz, "。"]
        if voice_id == ug_mod.VOICE_PASSIVE_BEI:
            return [bz, "被", az, vz, "了", "。"]
        if voice_id == ug_mod.VOICE_ZH_BA:
            return [az, "把", bz, vz, "了", "。"]
    else:
        if voice_id == ug_mod.VOICE_ACTIVE:
            seq: List[str] = []
            if a_art:
                seq.append("The")
            seq.extend([ae, v3s])
            if b_art:
                seq.append("the")
            seq.extend([be, "."])
            return seq
        if voice_id == ug_mod.VOICE_PASSIVE_BEI:
            seq = []
            if b_art:
                seq.append("The")
            seq.extend([be, "was", vpp, "by"])
            if a_art:
                seq.append("the")
            seq.extend([ae, "."])
            return seq
    raise ValueError(f"Unsupported single-clause (lang={lang_id}, voice={voice_id})")


def _target_tokens_two_clause(
    first_edge: Tuple[int, int, int],
    second_edge: Tuple[int, int, int],
    lang_id: int,
) -> List[str]:
    a1, v1, b1 = first_edge
    a2, v2, b2 = second_edge
    if lang_id == ug_mod.LANG_ZH:
        return [
            TRAIN_ENTITY_BANK[a1][0],
            TRAIN_TRANSITIVE_VERBS[v1][0],
            TRAIN_ENTITY_BANK[b1][0],
            "；",
            TRAIN_ENTITY_BANK[a2][0],
            TRAIN_TRANSITIVE_VERBS[v2][0],
            TRAIN_ENTITY_BANK[b2][0],
            "。",
        ]
    _, ae1, art_a1 = TRAIN_ENTITY_BANK[a1]
    _, be1, art_b1 = TRAIN_ENTITY_BANK[b1]
    _, ae2, art_a2 = TRAIN_ENTITY_BANK[a2]
    _, be2, art_b2 = TRAIN_ENTITY_BANK[b2]
    v1e = TRAIN_TRANSITIVE_VERBS[v1][1]
    v2e = TRAIN_TRANSITIVE_VERBS[v2][1]
    seq: List[str] = []
    if art_a1:
        seq.append("The")
    seq.extend([ae1, v1e])
    if art_b1:
        seq.append("the")
    seq.extend([be1, ";"])
    if art_a2:
        seq.append("the")
    seq.extend([ae2, v2e])
    if art_b2:
        seq.append("the")
    seq.extend([be2, "."])
    return seq


def train_and_evaluate_hard_gate_b(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    tokenizer: Any,
    device: torch.device,
    nat_steps: int = 900,
    nat_batch_size: int = 128,
    nat_lr: float = 2.0e-3,
    nat_d_dec: int = 256,
    rounds_per_entity: Optional[int] = None,
    l_max: int = 32,
    seed: int = 13302,
) -> Dict[str, Any]:
    """Train prototype-assisted `FrameNATRealizerProbe` on balanced all-entity triples & evaluate."""
    t0 = time.time()
    ug_encoder.eval()
    pvocab = ProbeWordVocab()
    rng = random.Random(seed)

    n_ent = len(TRAIN_ENTITY_BANK)
    n_v = len(TRAIN_TRANSITIVE_VERBS)
    pad_id = int(ug_encoder.pad_token_id)
    enc_vocab_size = int(ug_encoder.vocab_size)
    nb = device.type == "cuda"

    # Scale rounds smoothly only for 6-step CPU unit smoke test; full 18 rounds (`~1,152` triples) on real runs
    eff_rounds = (
        int(rounds_per_entity)
        if rounds_per_entity is not None
        else (18 if int(nat_steps) >= 100 else 1)
    )
    train_triples, heldout_triples = build_gate_b_triple_splits(
        n_ent=n_ent,
        n_v=n_v,
        rounds_per_entity=eff_rounds,
        max_heldout=48 if int(nat_steps) >= 100 else 24,
    )

    ag_counts = Counter(ag for ag, _, _ in train_triples)
    pt_counts = Counter(pt for _, _, pt in train_triples)
    min_ag_cov = min(ag_counts.get(i, 0) for i in range(n_ent))
    min_pt_cov = min(pt_counts.get(i, 0) for i in range(n_ent))

    n_2c_budget = 256 if int(nat_steps) >= 100 else 12
    train_2c_specs: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
    for i_2c in range(n_2c_budget):
        a = (2 * i_2c) % n_ent
        b = (a + 3 + (i_2c % 7)) % n_ent
        c = (a + 19 + (i_2c % 11)) % n_ent
        d = (c + 5 + (i_2c % 9)) % n_ent
        if len({a, b, c, d}) < 4:
            a, b, c, d = rng.sample(range(n_ent), 4)
        v1 = i_2c % n_v
        v2 = v1 if (i_2c % 2 == 0) else ((v1 + 7) % n_v)
        if not is_heldout_triple(a, v1, b) and not is_heldout_triple(c, v2, d):
            train_2c_specs.append(((a, v1, b), (c, v2, d)))

    heldout_2c_specs: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
    for idx_h in range(0, len(heldout_triples) - 1, 2):
        e1 = heldout_triples[idx_h]
        used_ents = {e1[0], e1[2]}
        for cand in heldout_triples[idx_h + 1 :]:
            if cand[0] not in used_ents and cand[2] not in used_ents:
                heldout_2c_specs.append((e1, cand))
                break
        if len(heldout_2c_specs) >= 24:
            break

    # Pre-encode training propositions into frozen `(frames_sorted, frame_presence_sorted)`
    src_texts: List[str] = []
    single_meta: List[Tuple[int, int, int]] = []
    for t_i, (ag, v, pt) in enumerate(train_triples):
        az, bz = TRAIN_ENTITY_BANK[ag][0], TRAIN_ENTITY_BANK[pt][0]
        vz, v3s, _, _ = TRAIN_TRANSITIVE_VERBS[v]
        # Primary ZH_SVO encoding (matches Gate B test-time input) + alternating passive/EN views
        src_texts.append(f"{az}{vz}了{bz}。")
        single_meta.append((ag, v, pt))
        if int(nat_steps) >= 100 and (t_i % 3 == 0):
            if (t_i // 3) % 2 == 0:
                src_texts.append(f"{bz}被{az}{vz}了。")
            else:
                art_ac, np_ac = _en_np(ag, capitalize=True)
                art_bl, np_bl = _en_np(pt, capitalize=False)
                src_texts.append(f"{art_ac}{np_ac} {v3s} {art_bl}{np_bl}.")
            single_meta.append((ag, v, pt))

    two_c_offset = len(src_texts)
    two_c_edges_per_row: List[Tuple[Tuple[int, int, int], Tuple[int, int, int], bool]] = []
    for (a1, v1, b1), (a2, v2, b2) in train_2c_specs:
        az1, bz1 = TRAIN_ENTITY_BANK[a1][0], TRAIN_ENTITY_BANK[b1][0]
        az2, bz2 = TRAIN_ENTITY_BANK[a2][0], TRAIN_ENTITY_BANK[b2][0]
        vz1, vz2 = TRAIN_TRANSITIVE_VERBS[v1][0], TRAIN_TRANSITIVE_VERBS[v2][0]
        src_texts.append(f"{az1}{vz1}{bz1}；{az2}{vz2}{bz2}。")
        two_c_edges_per_row.append(((a1, v1, b1), (a2, v2, b2), False))
        src_texts.append(f"{az2}{vz2}{bz2}；{az1}{vz1}{bz1}。")
        two_c_edges_per_row.append(((a1, v1, b1), (a2, v2, b2), True))

    seqs = [
        encode_ug_text_ids(t, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)
        for t in src_texts
    ]
    ids_cpu, _ = pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)

    cached_frames: List[torch.Tensor] = []
    cached_pres: List[torch.Tensor] = []
    cached_sort_ord: List[torch.Tensor] = []
    cached_sel_cl: List[torch.Tensor] = []

    with torch.no_grad():
        for s in range(0, len(src_texts), 128):
            e = min(s + 128, len(src_texts))
            b_ids = ids_cpu[s:e].to(device=device, non_blocking=nb)
            b_mask = (b_ids != pad_id).float()
            out = ug_encoder.encode_ug(
                b_ids,
                attention_mask=b_mask,
                compute_hsub=False,
                compute_isolated_concepts=True,
            )
            cached_frames.append(out["frames_sorted"].detach().float().cpu())
            cached_pres.append(out["frame_presence_sorted"].detach().float().cpu())
            cached_sort_ord.append(out["sort_order"].detach().cpu())
            cached_sel_cl.append(out["selected_clause_ids"].detach().cpu())

    all_f_cpu = torch.cat(cached_frames, dim=0)
    all_p_cpu = torch.cat(cached_pres, dim=0)
    all_ord_cpu = torch.cat(cached_sort_ord, dim=0)
    all_sel_cpu = torch.cat(cached_sel_cl, dim=0)

    nat_f_idx: List[int] = []
    nat_lang: List[int] = []
    nat_voice: List[int] = []
    nat_tgt_ids: List[List[int]] = []
    nat_tgt_len: List[int] = []

    single_modes = (
        (ug_mod.LANG_ZH, ug_mod.VOICE_ACTIVE),
        (ug_mod.LANG_ZH, ug_mod.VOICE_PASSIVE_BEI),
        (ug_mod.LANG_ZH, ug_mod.VOICE_ZH_BA),
        (ug_mod.LANG_EN, ug_mod.VOICE_ACTIVE),
        (ug_mod.LANG_EN, ug_mod.VOICE_PASSIVE_BEI),
    )
    for row_i, (ag, v, pt) in enumerate(single_meta):
        for lid, vid in single_modes:
            toks = _target_tokens_single_clause(ag, v, pt, lid, vid)
            t_ids, t_len = pvocab.encode_tokens(toks, l_max=l_max)
            nat_f_idx.append(row_i)
            nat_lang.append(lid)
            nat_voice.append(vid)
            nat_tgt_ids.append(t_ids)
            nat_tgt_len.append(t_len)

    for loc_j, (e_first, e_second, is_flipped) in enumerate(two_c_edges_per_row):
        row_i = two_c_offset + loc_j
        raw_slot_0 = int(all_ord_cpu[row_i, 0].item())
        clause_0 = int(all_sel_cpu[row_i, raw_slot_0].item())
        in_clauses = (e_second, e_first) if is_flipped else (e_first, e_second)
        canon_first = in_clauses[0] if clause_0 == 0 else in_clauses[1]
        canon_second = in_clauses[1] if clause_0 == 0 else in_clauses[0]

        for lid in (ug_mod.LANG_ZH, ug_mod.LANG_EN):
            toks = _target_tokens_two_clause(canon_first, canon_second, lid)
            t_ids, t_len = pvocab.encode_tokens(toks, l_max=l_max)
            nat_f_idx.append(row_i)
            nat_lang.append(lid)
            nat_voice.append(ug_mod.VOICE_TWO_CLAUSE)
            nat_tgt_ids.append(t_ids)
            nat_tgt_len.append(t_len)

    n_nat = len(nat_f_idx)
    f_idx_t = torch.tensor(nat_f_idx, dtype=torch.long)
    lang_t = torch.tensor(nat_lang, dtype=torch.long)
    voice_t = torch.tensor(nat_voice, dtype=torch.long)
    tgt_ids_t = torch.tensor(nat_tgt_ids, dtype=torch.long)
    tgt_len_t = torch.tensor(nat_tgt_len, dtype=torch.long)

    # Pre-compute `(V_probe, 64)` `W_concept` lexical prototypes & train `FrameNATRealizerProbe`
    vocab_concept_64 = build_probe_vocab_prototypes(
        pvocab=pvocab,
        ug_encoder=ug_encoder,
        tokenizer=tokenizer,
        device=device,
    )
    probe_net = ug_mod.FrameNATRealizerProbe(
        vocab_size=pvocab.size,
        d_dec=int(nat_d_dec),
        n_heads=4,
        n_layers=3,
        l_max=l_max,
        vocab_concept_64=vocab_concept_64,
        init_proto_scale=12.0,
    ).to(device)
    opt_nat = torch.optim.AdamW(probe_net.parameters(), lr=float(nat_lr), weight_decay=1e-2)
    probe_net.train()

    nat_loss_start = 0.0
    nat_loss_end = 0.0
    for step in range(int(nat_steps)):
        cur_lr = _cosine_lr(step, max(1, int(nat_steps)), float(nat_lr))
        for pg in opt_nat.param_groups:
            pg["lr"] = cur_lr

        b_sel = torch.randint(0, n_nat, (min(int(nat_batch_size), n_nat),))
        bf_idx = f_idx_t[b_sel]
        bf = all_f_cpu[bf_idx].to(device=device, non_blocking=nb)
        bp = all_p_cpu[bf_idx].to(device=device, non_blocking=nb)
        bl = lang_t[b_sel].to(device=device, non_blocking=nb)
        bv = voice_t[b_sel].to(device=device, non_blocking=nb)
        bt_ids = tgt_ids_t[b_sel].to(device=device, non_blocking=nb)
        bt_len = tgt_len_t[b_sel].to(device=device, non_blocking=nb)

        opt_nat.zero_grad(set_to_none=True)
        with _fp32_autocast_ctx(device.type):
            nout = probe_net(bf, bp, bl, bv)
            tok_loss = F.cross_entropy(
                nout["token_logits"].reshape(-1, pvocab.size),
                bt_ids.reshape(-1),
            )
            len_loss = F.cross_entropy(nout["length_logits"], bt_len)
            loss_nat = tok_loss + 0.3 * len_loss
        loss_nat.backward()
        torch.nn.utils.clip_grad_norm_(probe_net.parameters(), 1.0)
        opt_nat.step()

        lv = float(loss_nat.detach().cpu().item())
        if step == 0:
            nat_loss_start = lv
        if step + 1 == int(nat_steps):
            nat_loss_end = lv

    probe_net.eval()

    # Evaluate on Held-Out Unseen `(Agent, Verb, Patient)` Combinations from SINGLE `ZH_SVO` `z_ug`
    ho_zh_svo_texts = [
        f"{TRAIN_ENTITY_BANK[ag][0]}{TRAIN_TRANSITIVE_VERBS[v][0]}了{TRAIN_ENTITY_BANK[pt][0]}。"
        for ag, v, pt in heldout_triples
    ]
    ho_seqs = [
        encode_ug_text_ids(t, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)
        for t in ho_zh_svo_texts
    ]
    ho_ids, _ = pack_id_sequences(ho_seqs, max_len=max(len(s) for s in ho_seqs), pad_id=pad_id)

    with torch.no_grad():
        ho_out = ug_encoder.encode_ug(
            ho_ids.to(device=device),
            attention_mask=(ho_ids.to(device=device) != pad_id).float(),
            compute_hsub=False,
            compute_isolated_concepts=True,
        )
        ho_frames = ho_out["frames_sorted"]
        ho_pres = ho_out["frame_presence_sorted"]

    mode_specs = (
        ("ZH_ACTIVE", ug_mod.LANG_ZH, ug_mod.VOICE_ACTIVE),
        ("ZH_PASSIVE_BEI", ug_mod.LANG_ZH, ug_mod.VOICE_PASSIVE_BEI),
        ("ZH_BA", ug_mod.LANG_ZH, ug_mod.VOICE_ZH_BA),
        ("EN_ACTIVE", ug_mod.LANG_EN, ug_mod.VOICE_ACTIVE),
        ("EN_PASSIVE", ug_mod.LANG_EN, ug_mod.VOICE_PASSIVE_BEI),
    )

    per_mode_metrics: Dict[str, Dict[str, float]] = {}
    decoded_by_mode: Dict[str, List[str]] = {m[0]: [] for m in mode_specs}

    for mode_name, lid, vid in mode_specs:
        n_ho = len(heldout_triples)
        lid_t = torch.full((n_ho,), lid, device=device, dtype=torch.long)
        vid_t = torch.full((n_ho,), vid, device=device, dtype=torch.long)
        with torch.no_grad():
            p_out = probe_net(ho_frames, ho_pres, lid_t, vid_t)
            pred_ids = p_out["token_logits"].argmax(dim=-1).cpu().tolist()
            pred_lens = p_out["length_logits"].argmax(dim=-1).cpu().tolist()

        tok_accs: List[float] = []
        exact_wins: List[float] = []
        order_wins: List[float] = []

        for i, (ag, v, pt) in enumerate(heldout_triples):
            gold_toks = _target_tokens_single_clause(ag, v, pt, lid, vid)
            pred_toks = pvocab.decode_tokens(pred_ids[i], pred_len=pred_lens[i])
            decoded_by_mode[mode_name].append(pvocab.format_surface(pred_toks, lid))

            cmp_len = max(len(gold_toks), len(pred_toks), 1)
            matches = sum(
                1
                for idx_t in range(min(len(gold_toks), len(pred_toks)))
                if gold_toks[idx_t] == pred_toks[idx_t]
            )
            tok_accs.append(float(matches) / float(cmp_len))
            exact_wins.append(1.0 if pred_toks == gold_toks else 0.0)

            az, ae, _ = TRAIN_ENTITY_BANK[ag]
            bz, be, _ = TRAIN_ENTITY_BANK[pt]
            vz, v3s, _, vpp = TRAIN_TRANSITIVE_VERBS[v]

            def _ordered(req: Sequence[str], seq: Sequence[str]) -> bool:
                pos = -1
                for r_tok in req:
                    try:
                        nxt = seq.index(r_tok, pos + 1)
                    except ValueError:
                        return False
                    pos = nxt
                return True

            if mode_name == "ZH_ACTIVE":
                ok = _ordered((az, vz, bz), pred_toks)
            elif mode_name == "ZH_PASSIVE_BEI":
                ok = _ordered((bz, "被", az, vz), pred_toks)
            elif mode_name == "ZH_BA":
                ok = _ordered((az, "把", bz, vz), pred_toks)
            elif mode_name == "EN_ACTIVE":
                ok = _ordered((ae, v3s, be), pred_toks)
            else:
                ok = _ordered((be, "was", vpp, "by", ae), pred_toks)
            order_wins.append(1.0 if ok else 0.0)

        denom = float(max(n_ho, 1))
        per_mode_metrics[mode_name] = {
            "num_heldout_triples": n_ho,
            "role_order_acc": sum(order_wins) / denom,
            "token_acc": sum(tok_accs) / denom,
            "exact_match_acc": sum(exact_wins) / denom,
        }

    showcase_examples: List[Dict[str, str]] = []
    for i in range(min(8, len(heldout_triples))):
        showcase_examples.append(
            {
                "input_zh_svo": ho_zh_svo_texts[i],
                "decoded_zh_active": decoded_by_mode["ZH_ACTIVE"][i],
                "decoded_zh_passive_bei": decoded_by_mode["ZH_PASSIVE_BEI"][i],
                "decoded_zh_ba": decoded_by_mode["ZH_BA"][i],
                "decoded_en_active": decoded_by_mode["EN_ACTIVE"][i],
                "decoded_en_passive": decoded_by_mode["EN_PASSIVE"][i],
            }
        )

    # Evaluate Held-Out 2-Clause Graph Preservation (`C2；C1` encoded -> canonical `C1；C2` realized)
    c2_flip_inputs: List[str] = []
    c2_canon_specs: List[Tuple[Tuple[int, int, int], Tuple[int, int, int], str]] = []

    for e_a, e_b in heldout_2c_specs:
        s_ab = (
            f"{TRAIN_ENTITY_BANK[e_a[0]][0]}{TRAIN_TRANSITIVE_VERBS[e_a[1]][0]}{TRAIN_ENTITY_BANK[e_a[2]][0]}；"
            f"{TRAIN_ENTITY_BANK[e_b[0]][0]}{TRAIN_TRANSITIVE_VERBS[e_b[1]][0]}{TRAIN_ENTITY_BANK[e_b[2]][0]}。"
        )
        ids_ab = torch.tensor(
            [encode_ug_text_ids(s_ab, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)],
            device=device,
            dtype=torch.long,
        )
        with torch.no_grad():
            o_ab = ug_encoder.encode_ug(
                ids_ab,
                attention_mask=(ids_ab != pad_id).float(),
                compute_hsub=False,
                compute_isolated_concepts=True,
            )
            r_slot0 = int(o_ab["sort_order"][0, 0].item())
            cl0 = int(o_ab["selected_clause_ids"][0, r_slot0].item())
        c_first = e_a if cl0 == 0 else e_b
        c_second = e_b if cl0 == 0 else e_a
        flipped_zh = (
            f"{TRAIN_ENTITY_BANK[c_second[0]][0]}{TRAIN_TRANSITIVE_VERBS[c_second[1]][0]}{TRAIN_ENTITY_BANK[c_second[2]][0]}；"
            f"{TRAIN_ENTITY_BANK[c_first[0]][0]}{TRAIN_TRANSITIVE_VERBS[c_first[1]][0]}{TRAIN_ENTITY_BANK[c_first[2]][0]}。"
        )
        c2_flip_inputs.append(flipped_zh)
        c2_canon_specs.append((c_first, c_second, flipped_zh))

    c2_seqs = [
        encode_ug_text_ids(t, tokenizer, vocab_size=enc_vocab_size, pad_id=pad_id)
        for t in c2_flip_inputs
    ]
    c2_ids, _ = pack_id_sequences(c2_seqs, max_len=max(len(s) for s in c2_seqs), pad_id=pad_id)
    with torch.no_grad():
        c2_ug = ug_encoder.encode_ug(
            c2_ids.to(device=device),
            attention_mask=(c2_ids.to(device=device) != pad_id).float(),
            compute_hsub=False,
            compute_isolated_concepts=True,
        )
        n_2c = len(c2_flip_inputs)
        zh_2c_out = probe_net(
            c2_ug["frames_sorted"],
            c2_ug["frame_presence_sorted"],
            torch.full((n_2c,), ug_mod.LANG_ZH, device=device, dtype=torch.long),
            torch.full((n_2c,), ug_mod.VOICE_TWO_CLAUSE, device=device, dtype=torch.long),
        )
        en_2c_out = probe_net(
            c2_ug["frames_sorted"],
            c2_ug["frame_presence_sorted"],
            torch.full((n_2c,), ug_mod.LANG_EN, device=device, dtype=torch.long),
            torch.full((n_2c,), ug_mod.VOICE_TWO_CLAUSE, device=device, dtype=torch.long),
        )

    zh_2c_ids = zh_2c_out["token_logits"].argmax(dim=-1).cpu().tolist()
    zh_2c_lens = zh_2c_out["length_logits"].argmax(dim=-1).cpu().tolist()
    en_2c_ids = en_2c_out["token_logits"].argmax(dim=-1).cpu().tolist()
    en_2c_lens = en_2c_out["length_logits"].argmax(dim=-1).cpu().tolist()

    zh_graph_ok = 0.0
    en_graph_ok = 0.0
    zh_cross_err = 0.0
    en_cross_err = 0.0
    two_clause_showcase: List[Dict[str, str]] = []

    for i, (c1, c2, flip_in) in enumerate(c2_canon_specs):
        p_zh = pvocab.decode_tokens(zh_2c_ids[i], pred_len=zh_2c_lens[i])
        p_en = pvocab.decode_tokens(en_2c_ids[i], pred_len=en_2c_lens[i])

        zh_str = pvocab.format_surface(p_zh, ug_mod.LANG_ZH)
        en_str = pvocab.format_surface(p_en, ug_mod.LANG_EN)

        a_zh, b_zh = TRAIN_ENTITY_BANK[c1[0]][0], TRAIN_ENTITY_BANK[c1[2]][0]
        c_zh, d_zh = TRAIN_ENTITY_BANK[c2[0]][0], TRAIN_ENTITY_BANK[c2[2]][0]
        a_en, b_en = TRAIN_ENTITY_BANK[c1[0]][1], TRAIN_ENTITY_BANK[c1[2]][1]
        c_en, d_en = TRAIN_ENTITY_BANK[c2[0]][1], TRAIN_ENTITY_BANK[c2[2]][1]

        zh_parts = zh_str.rstrip("。").split("；")
        if len(zh_parts) == 2 and (a_zh in zh_parts[0] and b_zh in zh_parts[0]) and (
            c_zh in zh_parts[1] and d_zh in zh_parts[1]
        ):
            zh_graph_ok += 1.0
        if any((a_zh in cl and d_zh in cl) or (c_zh in cl and b_zh in cl) for cl in zh_parts):
            zh_cross_err += 1.0

        en_parts = en_str.rstrip(".").split(";")
        if len(en_parts) == 2 and (a_en in en_parts[0] and b_en in en_parts[0]) and (
            c_en in en_parts[1] and d_en in en_parts[1]
        ):
            en_graph_ok += 1.0
        if any((a_en in cl and d_en in cl) or (c_en in cl and b_en in cl) for cl in en_parts):
            en_cross_err += 1.0

        if len(two_clause_showcase) < 4:
            two_clause_showcase.append(
                {
                    "input_flipped_zh": flip_in,
                    "decoded_canonical_zh": zh_str,
                    "decoded_canonical_en": en_str,
                }
            )

    d2c = float(max(len(c2_canon_specs), 1))
    two_clause_metrics = {
        "num_heldout_graphs": len(c2_canon_specs),
        "zh_graph_binding_acc": zh_graph_ok / d2c,
        "en_graph_binding_acc": en_graph_ok / d2c,
        "zh_cross_binding_error_rate": zh_cross_err / d2c,
        "en_cross_binding_error_rate": en_cross_err / d2c,
    }

    gate_b_passed = (
        per_mode_metrics["ZH_ACTIVE"]["role_order_acc"] >= 0.85
        and per_mode_metrics["ZH_PASSIVE_BEI"]["role_order_acc"] >= 0.85
        and per_mode_metrics["EN_ACTIVE"]["role_order_acc"] >= 0.80
        and per_mode_metrics["EN_PASSIVE"]["role_order_acc"] >= 0.80
        and two_clause_metrics["zh_cross_binding_error_rate"] <= 0.05
    )

    return {
        "elapsed_sec": float(time.time() - t0),
        "probe_vocab_size": pvocab.size,
        "proto_scale_final": float(probe_net.proto_scale.detach().cpu().item()),
        "nat_steps": int(nat_steps),
        "nat_loss_start": nat_loss_start,
        "nat_loss_end": nat_loss_end,
        "num_train_triples": len(train_triples),
        "min_entity_agent_train_count": int(min_ag_cov),
        "min_entity_patient_train_count": int(min_pt_cov),
        "num_heldout_triples": len(heldout_triples),
        "single_clause_modes": per_mode_metrics,
        "two_clause_graph": two_clause_metrics,
        "showcase_single_clause": showcase_examples,
        "showcase_two_clause": two_clause_showcase,
        "gate_b_passed": bool(gate_b_passed),
    }


# ---------------------------------------------------------------------------
# 8. Markdown Report Renderer & Full End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _pct(v: float) -> str:
    return f"{100.0 * float(v):.1f}%"


def render_prototype_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = report["meta"]
    zl = report["zero_leakage_audit"]
    sc = report["pretrain_shortcut_audit"]
    tr = report["training"]
    cal = tr["calibration"]
    ga = report["gate_a_zero_shot_132"]
    gb = report["gate_b_nat_realizer"]

    lines.append("# P1-UG Chomskyan Role-Frame Prototype Verification Report (#133)")
    lines.append("")
    lines.append(
        f"- **Backbone**: `{meta['ckpt_path']}` (step `{meta['global_step']}`, device `{meta['device']}`, "
        f"total elapsed `{meta['total_elapsed_sec']:.2f}s`)"
    )
    lines.append(
        f"- **Two-Pass Constituent Isolation & Frozen PCA `W_concept`**: paired span cos "
        f"`{cal['raw_centered_span_pair_cos']:.3f}` -> 64-D `{cal['projected_64d_span_pair_cos']:.3f}` "
        f"(top-64 var `{_pct(cal['pca_top64_explained_var_ratio'])}`, wild spans "
        f"`ZH={cal['num_wild_zh_spans']}` / `EN={cal['num_wild_en_spans']}` from `{cal['wild_corpus_source']}`)"
    )
    lines.append(
        f"- **Tier-2 Freeze (`#081`)**: frozen `{tr['frozen_params']:,}` params (`tok_emb` + `L0..L{meta['arch_config']['n_freeze'] - 1}` + "
        f"`char_subspace_proj` + `W_concept`); trained `{tr['trainable_params']:,}` syntax/polarity params"
    )
    lines.append(
        f"- **Zero-Leakage Guardrail (`#076`)**: **`{'PASS (0 overlap)' if zl['passed'] else 'FAIL'}`** "
        f"(checked against `{zl['blacklist_sentence_count']}` `#132` sentences, "
        f"`{zl['blacklist_zh_content_count']}` ZH spans, `{zl['blacklist_en_word_count']}` EN words)"
    )
    lines.append(
        f"- **Pre-Training Surface Shortcut Audit (`#080`)**: max shortcut `{_pct(sc['max_shortcut_acc'])}` "
        f"(`lex_char_bigram` ZH-Passive `{_pct(sc['lex_char_bigram_zh_passive_acc'])}`, "
        f"Clause-Flip `{_pct(sc['lex_char_bigram_clause_flip_acc'])}`, "
        f"`surface_rel_pos` Cross-Passive `{_pct(sc['surface_rel_pos_cross_passive_acc'])}`)"
    )
    lines.append(
        f"- **Hard Gate A (`#132` Zero-Shot)**: **`{ga['num_passed']}/{ga['num_total']}` gates passed** "
        f"(`32-D h_sub` mean cosine `{ga['h_sub_preservation']['mean_cos']:.4f}`)"
    )
    lines.append(
        f"- **Hard Gate B (`FrameNATRealizerProbe`)**: **`{'PASS' if gb['gate_b_passed'] else 'PARTIAL/FAIL'}`** "
        f"on `{gb['num_heldout_triples']}` held-out unseen triples (`{gb['num_train_triples']}` balanced train triples, "
        f"min entity Agent/Patient count `{gb['min_entity_agent_train_count']}/{gb['min_entity_patient_train_count']}`, "
        f"`proto_scale={gb['proto_scale_final']:.2f}`)"
    )
    lines.append("")

    lines.append("## Hard Gate A: Zero-Shot `#132` Suites (`T1..T4`) — Frozen `P1 v3` vs `P1-UG`")
    lines.append("")
    lines.append(
        "| Representation | View | `T1 xling_4quad` | `T2 zh_passive` | `T2 zh_act->en_pass` | "
        "`T3 zh_dneg` | `T3 xling_pol` | `T4 zh_flip` | `T4 xling_bind` (`cflip`) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    s_ga = ga["suites"]
    repr_views = (
        ("p1v3_z_god_frozen", ("raw", "lang_centered", "procrustes_loocv")),
        ("p1_ug_flat_1024", ("raw", "lang_centered", "procrustes_loocv")),
        ("p1_ug_frame_set", ("raw", "lang_centered")),
    )
    for rname, views in repr_views:
        for vw in views:
            m1 = s_ga["T1_xling_role"][rname][vw]
            m2 = s_ga["T2_voice"][rname][vw]
            m3 = s_ga["T3_neg"][rname][vw]
            m4 = s_ga["T4_binding"][rname][vw]
            lines.append(
                f"| `{rname}` | `{vw}` | **{_pct(m1['xling_4quad_acc'])}** | "
                f"**{_pct(m2['zh_passive_vs_actswap_acc'])}** | **{_pct(m2['xling_act_to_enpass_4quad_acc'])}** | "
                f"**{_pct(m3['zh_dneg_vs_sneg_acc'])}** | **{_pct(m3['xling_polarity_4quad_acc'])}** | "
                f"**{_pct(m4['zh_flip_vs_cross_acc'])}** | **{_pct(m4['xling_binding_4quad_acc'])}** "
                f"(`{_pct(m4['xling_binding_clauseflip_4quad_acc'])}`) |"
            )
    lines.append("")

    lines.append("## Hard Gate A (`T5_tok_probe`): Unseen Token-Span Linear Role Transfer (`Ridge lambda=10.0`)")
    lines.append("")
    lines.append(
        "| Feature | `in_ZH_SVO` | `ZH_SVO->ZH_BEI` | `ZH_SVO+BEI->ZH_BA` | "
        "`EN_ACT->EN_PASS` | `ZH_ALL->EN_ALL` (raw) | `ZH_ALL->EN_ALL` (ctr) | `ZH_ALL->EN_ALL` (Procrustes) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    t5 = s_ga["T5_tok_probe"]
    for fname in t5["feature_names"]:
        fr = t5["per_feature"][fname]
        lines.append(
            f"| `{fname}` | {_pct(fr['in_ZH_SVO']['acc'])} | **{_pct(fr['ZH_SVO_to_ZH_BEI']['acc'])}** | "
            f"{_pct(fr['ZH_SVO_BEI_to_ZH_BA']['acc'])} | **{_pct(fr['EN_ACT_to_EN_PASS']['acc'])}** | "
            f"**{_pct(fr['ZH_ALL_to_EN_ALL_raw']['acc'])}** | {_pct(fr['ZH_ALL_to_EN_ALL_centered']['acc'])} | "
            f"{_pct(fr['ZH_ALL_to_EN_ALL_procrustes']['acc'])} |"
        )
    lines.append("")

    lines.append("## Hard Gate B: `FrameNATRealizerProbe` (Parallel Non-Autoregressive Decode from Single `ZH_SVO` `z_ug`)")
    lines.append("")
    lines.append(
        "| Target Realization Mode | Held-Out Triples | Exact Role-Order Acc | Parallel Token Acc | Exact Full-Seq Match |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for m_name, mm in gb["single_clause_modes"].items():
        lines.append(
            f"| `{m_name}` | {mm['num_heldout_triples']} | **{_pct(mm['role_order_acc'])}** | "
            f"{_pct(mm['token_acc'])} | {_pct(mm['exact_match_acc'])} |"
        )
    lines.append("")

    tc = gb["two_clause_graph"]
    lines.append(
        f"- **2-Clause Flipped Graph Preservation (`C2；C1` encoded -> canonical `C1；C2` realized, "
        f"`N={tc['num_heldout_graphs']}`)**: "
        f"ZH Binding Acc **`{_pct(tc['zh_graph_binding_acc'])}`** (Cross-Bind Error **`{_pct(tc['zh_cross_binding_error_rate'])}`**), "
        f"EN Binding Acc **`{_pct(tc['en_graph_binding_acc'])}`** (Cross-Bind Error **`{_pct(tc['en_cross_binding_error_rate'])}`**)"
    )
    lines.append("")

    lines.append("### Side-by-Side Parallel NAT Realizations from Single `ZH_SVO` `z_ug` (Unseen Triples)")
    lines.append("")
    lines.append("| Input (`ZH_SVO` only) | `(ZH, ACTIVE)` | `(ZH, PASSIVE_BEI)` | `(EN, ACTIVE)` | `(EN, PASSIVE)` |")
    lines.append("|---|---|---|---|---|")
    for ex in gb["showcase_single_clause"]:
        lines.append(
            f"| `{ex['input_zh_svo']}` | `{ex['decoded_zh_active']}` | `{ex['decoded_zh_passive_bei']}` | "
            f"`{ex['decoded_en_active']}` | `{ex['decoded_en_passive']}` |"
        )
    lines.append("")

    if gb["showcase_two_clause"]:
        lines.append("### 2-Clause Flipped Input (`C2；C1`) -> Canonical Parallel Realizations")
        lines.append("")
        lines.append("| Input (`C2；C1` Flipped) | Decoded `(ZH, TWO_CLAUSE)` | Decoded `(EN, TWO_CLAUSE)` |")
        lines.append("|---|---|---|")
        for ex2 in gb["showcase_two_clause"]:
            lines.append(
                f"| `{ex2['input_flipped_zh']}` | `{ex2['decoded_canonical_zh']}` | `{ex2['decoded_canonical_en']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def run_p1_ug_prototype_pipeline(
    backbone: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    device: torch.device,
    out_dir: Optional[str] = None,
    ckpt_path: str = "synthetic_in_memory",
    global_step: int = 0,
    steps: int = 650,
    nat_steps: int = 900,
    lr: float = 1.2e-3,
    nat_lr: float = 2.0e-3,
    unfreeze_top_layers: int = 2,
    d_rel: int = 256,
    seed: int = 133,
    log_every: int = 100,
    wild_corpus_path: Optional[str] = DEFAULT_WILD_CORPUS_PATH,
    t5_max_items_per_split: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Zero-Leakage Audit + Pre-Train Shortcut Audit + P1-UG Training + Gate A + Gate B."""
    t_start = time.time()
    set_seed(seed)
    backbone = backbone.float().to(device).eval()

    # 1. Programmatic Zero-Leakage Blacklist Audit (#076)
    blacklist = build_132_hard_blacklist(tokenizer=tokenizer)
    audit_rng = random.Random(seed + 7)
    audit_samples = [
        it["text"]
        for _ in range(16)
        for it in sample_structural_training_batch(
            audit_rng,
            tokenizer=tokenizer,
            vocab_size=int(backbone.vocab_size),
            pad_id=int(backbone.pad_token_id),
        )
    ]
    zero_leak_report = audit_zero_leakage(blacklist, sampled_train_sentences=audit_samples)

    # 2. Mandatory #080 / #132 Pre-Training Surface Shortcut Audit
    shortcut_report = run_pretrain_shortcut_audit(
        tokenizer=tokenizer,
        vocab_size=int(backbone.vocab_size),
        pad_id=int(backbone.pad_token_id),
    )

    # 3. Extract frozen `P1 v3` `z_god` baseline on #132 `T1..T4` BEFORE unfreezing top layers
    all_132_texts = probe132.collect_all_t1_to_t4_texts()
    frozen_feat = probe132.extract_p1v3_benchmark_features(
        all_132_texts,
        encoder=backbone,
        tokenizer=tokenizer,
        device=device,
    )
    frozen_zgod_map = frozen_feat["vectors_by_repr"]["p1_z_god"]

    # 4. Wrap in `P1UGRoleFrameEncoder` & run Two-Pass Structural Training
    ug_encoder = ug_mod.P1UGRoleFrameEncoder(
        backbone=backbone,
        unfreeze_top_layers=unfreeze_top_layers,
        d_rel=d_rel,
    ).to(device)

    train_report = train_p1_ug_encoder(
        ug_encoder=ug_encoder,
        tokenizer=tokenizer,
        device=device,
        blacklist=blacklist,
        wild_corpus_path=wild_corpus_path,
        steps=steps,
        lr=lr,
        seed=seed,
        log_every=log_every,
    )

    # 5. Hard Gate A: Zero-Shot #132 Evaluation
    gate_a_report = evaluate_hard_gate_a(
        ug_encoder=ug_encoder,
        frozen_p1_zgod_map=frozen_zgod_map,
        tokenizer=tokenizer,
        device=device,
        t5_max_items_per_split=t5_max_items_per_split,
    )

    # 6. Hard Gate B: Prototype-Assisted Parallel Non-Autoregressive `FrameNATRealizerProbe`
    gate_b_report = train_and_evaluate_hard_gate_b(
        ug_encoder=ug_encoder,
        tokenizer=tokenizer,
        device=device,
        nat_steps=nat_steps,
        nat_lr=nat_lr,
        nat_d_dec=min(256, max(64, int(d_rel))),
        seed=seed + 2,
    )

    total_elapsed = float(time.time() - t_start)
    report: Dict[str, Any] = {
        "meta": {
            "task_id": "verify_p1_ug_role_frame_prototype_133",
            "ckpt_path": ckpt_path,
            "global_step": int(global_step),
            "device": str(device),
            "arch_config": ug_encoder.get_config(),
            "total_elapsed_sec": total_elapsed,
        },
        "zero_leakage_audit": zero_leak_report,
        "pretrain_shortcut_audit": shortcut_report,
        "training": train_report,
        "gate_a_zero_shot_132": gate_a_report,
        "gate_b_nat_realizer": gate_b_report,
    }

    md_text = render_prototype_markdown_report(report)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json_path = os.path.join(out_dir, "p1_ug_prototype_report.json")
        md_path = os.path.join(out_dir, "p1_ug_prototype_report.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        report["meta"]["report_json_path"] = json_path
        report["meta"]["report_md_path"] = md_path

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-End Training & Dual-Gate Verification for P1-UG Role-Frame Prototype (#133)."
    )
    parser.add_argument(
        "--p1_ckpt",
        type=str,
        default="checkpoints/p1_v3/charencoder_pt_v3_best",
        help="Path to frozen Phase 1 v3 checkpoint directory or .pt bundle.",
    )
    parser.add_argument(
        "--wild_corpus_path",
        type=str,
        default=DEFAULT_WILD_CORPUS_PATH,
        help="Optional wild corpus JSONL for frozen PCA/SVD `W_concept` calibration (filtered vs #132).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device (`auto` resolves `mps -> cuda -> cpu`).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="experiments/zgod_chomsky_129/results/p1_ug_prototype_133",
        help="Output directory for `p1_ug_prototype_report.{json,md}`.",
    )
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--nat_steps", type=int, default=900)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--nat_lr", type=float, default=2.0e-3)
    parser.add_argument("--unfreeze_top_layers", type=int, default=2)
    parser.add_argument("--d_rel", type=int, default=256)
    parser.add_argument("--seed", type=int, default=133)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument(
        "--synthetic_tiny",
        action="store_true",
        help="Run with a tiny synthetic `HolographicCharEncoderV3CUDA` instead of loading `--p1_ckpt`.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    set_seed(args.seed)
    device = probe132.resolve_probe_device(args.device)
    tokenizer = CharTokenizer()

    if args.synthetic_tiny:
        backbone = HolographicCharEncoderV3CUDA(
            vocab_size=8000,
            d_model=64,
            n_heads=4,
            n_layers=6,
            z_dim=64,
            d_sub=32,
            num_slots=8,
            slot_code_dim=16,
        ).eval()
        ckpt_desc = "synthetic_tiny_v3"
        step = 0
    else:
        bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device=device)
        backbone = bundle["encoder"]
        ckpt_desc = str(bundle["ckpt_path"])
        step = int(bundle["global_step"])

    report = run_p1_ug_prototype_pipeline(
        backbone=backbone,
        tokenizer=tokenizer,
        device=device,
        out_dir=args.out_dir,
        ckpt_path=ckpt_desc,
        global_step=step,
        steps=args.steps,
        nat_steps=args.nat_steps,
        lr=args.lr,
        nat_lr=args.nat_lr,
        unfreeze_top_layers=args.unfreeze_top_layers,
        d_rel=args.d_rel,
        seed=args.seed,
        log_every=args.log_every,
        wild_corpus_path=args.wild_corpus_path,
    )
    ga = report["gate_a_zero_shot_132"]
    gb = report["gate_b_nat_realizer"]
    print(
        f"[P1-UG Prototype #133] Done in {report['meta']['total_elapsed_sec']:.2f}s on {device} | "
        f"GateA={ga['num_passed']}/{ga['num_total']} (h_sub_cos={ga['h_sub_preservation']['mean_cos']:.4f}) | "
        f"GateB={'PASS' if gb['gate_b_passed'] else 'PARTIAL'} | Out={args.out_dir}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
