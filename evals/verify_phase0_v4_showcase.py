#!/usr/bin/env python3
# =====================================================================================================
# [Verification & Local Tasting Suite - Task #085: Phase 0 v4 MUVERA+SONAR Showcase]
# 1. Purpose:
#    Read-only evaluation & intuitive tasting script for Phase 0 v4 checkpoints (`checkpoints/p0_v4`):
#      - [Section 1] Checkpoint Summary & Live 6-Teacher + MUVERA Pool Audit
#                    (PR, 6-Teacher ReconCos, L1/L2 Gate Acc / Active Cos / Pos MAE)
#      - [Section 2] SLERP Hyperspherical Geodesic Walk ("球面测地线句子变形记")
#      - [Section 3] Single-Vector z_god Holographic Unfolding X-Ray & Word-Order Flip Probe (#049)
#      - [Section 4] PAWS-Style Lexical Trap, Cross-Lingual Blind SONAR & Next-Clause Intuition
#      - [Section 5] Optional Zero-Shot SONAR Decoder Text Reconstruction (--sonar_decoder_model)
# 2. Precision & Safety Guarantees:
#    - Runs strictly under `torch.no_grad()` with `torch.autocast(..., enabled=False)` in `float32`.
#    - Compatible across `mps`, `cuda`, and `cpu`.
#    - Dynamically inspects `manifold_stats.pt` (with state-dict fallback) so both full 1024-D
#      checkpoints and compact test checkpoints load cleanly.
# =====================================================================================================

import argparse
import gc
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evals.verify_phase0_v3_ab import (
    _load_single_archive_prefix_f32,
    chunked_cosine_topk,
    format_clause_preview,
    load_clause_texts_graceful,
    load_teacher_pool_memory_safe,
    select_device,
    slerp_unit_vec,
)
from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import (
    AsymmetricNextClauseHeadCUDA,
    MultiViewReconstructionHeadsCUDA,
)
from model.phase0_god_encoder_v4_cuda import (
    FixedMuveraSimHashPartitionerCUDA,
    FrozenSonarOnlineTeacherCUDA,
    HierarchicalGodEncoderV4CUDA,
    HierarchicalGodUnfolderV4CUDA,
    MuveraBucketTargets,
)
from training.losses.phase0_god_manifold_loss import _compute_participation_ratio
from training.losses.phase0_god_manifold_v4_loss import compute_hierarchical_unfold_loss
from training.train_phase0_v4_cuda import (
    _torch_load_compat,
    load_phase0_v4_checkpoint,
    resolve_latest_phase0_v4_checkpoint,
)


SWAP_PROBE_PAIRS: List[Tuple[str, str]] = [
    ("小猫一直在院子里追逐那只灰老鼠", "灰老鼠一直在院子里追逐那只小猫"),
    ("年轻的医生连夜救活了重伤的病人", "重伤的病人连夜救活了年轻的医生"),
    ("哥哥主动把那本旧书借给了妹妹", "妹妹主动把那本旧书借给了哥哥"),
]

SEMANTIC_TRAP_GROUPS: List[Dict[str, str]] = [
    {
        "name": "Group 1 (Action / Role Swap)",
        "anchor_zh": "公司解雇了一位经验丰富的老工程师",
        "paraphrase_zh": "那名资深技术人员被企业辞退了",
        "trap_zh": "一位经验丰富的老工程师解雇了公司",
        "cross_en": "The company fired an experienced senior engineer.",
    },
    {
        "name": "Group 2 (Double Negation vs Opposite)",
        "anchor_zh": "我并不是不喜欢这种安静的生活方式",
        "paraphrase_zh": "我其实挺享受这样平淡安宁的日子",
        "trap_zh": "我非常讨厌这种安静的生活方式",
        "cross_en": "It is not that I dislike this quiet way of life.",
    },
    {
        "name": "Group 3 (Causal Direction Flip)",
        "anchor_zh": "连续暴雨导致下游河水漫过堤坝",
        "paraphrase_zh": "因为一直下大雨，下游江面涨破了河堤",
        "trap_zh": "下游河水漫过堤坝导致连续暴雨",
        "cross_en": "Continuous heavy rain caused the downstream river to overflow the levee.",
    },
]


# =====================================================================================================
# 1. Checkpoint Resolution & Dynamic Architecture Construction
# =====================================================================================================


def _has_v4_checkpoint_files(folder: str) -> bool:
    if not folder or not os.path.isdir(folder):
        return False
    required = ("god_encoder_v4.pt", "god_unfolder_v4.pt", "sense_fuser.pt")
    return all(os.path.isfile(os.path.join(folder, fn)) for fn in required)


def _read_v4_step_hint(folder: str) -> int:
    dl_path = os.path.join(folder, "dataloader.json")
    if os.path.isfile(dl_path):
        try:
            with open(dl_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and meta.get("global_step") is not None:
                return int(meta["global_step"])
        except Exception:
            pass
    ms_path = os.path.join(folder, "manifold_stats.pt")
    if os.path.isfile(ms_path):
        try:
            ms = _torch_load_compat(ms_path, map_location="cpu")
            if isinstance(ms, dict) and ms.get("global_step") is not None:
                return int(ms["global_step"])
        except Exception:
            pass
    m = re.search(r"step_(\d+)$", os.path.basename(folder.rstrip("/\\")))
    return int(m.group(1)) if m else 0


def resolve_v4_checkpoint_dir(ckpt_dir: str) -> str:
    """
    Resolves either a direct Phase 0 v4 checkpoint directory containing `god_encoder_v4.pt`
    or a parent directory via `resolve_latest_phase0_v4_checkpoint`.
    """
    cand = ckpt_dir
    if not os.path.exists(cand):
        ws_cand = os.path.join(PROJECT_ROOT, cand)
        if os.path.exists(ws_cand):
            cand = ws_cand

    if not os.path.exists(cand):
        raise FileNotFoundError(f"Phase 0 v4 checkpoint path does not exist: {ckpt_dir}")

    if _has_v4_checkpoint_files(cand):
        return os.path.abspath(cand)

    if not os.path.isdir(cand):
        raise FileNotFoundError(f"Checkpoint path is not a directory: {ckpt_dir}")

    entries = sorted(os.listdir(cand))
    prefixes = {"p0_v4_muvera_sonar", "p0_v4", ""}
    for entry in entries:
        m = re.match(r"^(.+)_step_\d+$", entry)
        if m:
            prefixes.add(m.group(1))
        elif entry.endswith("_latest_emergency"):
            prefixes.add(entry[: -len("_latest_emergency")])

    resolved: List[Tuple[int, int, str]] = []
    for pref in sorted(prefixes):
        res = resolve_latest_phase0_v4_checkpoint(cand, pref)
        if res and _has_v4_checkpoint_files(res):
            is_non_emerg = 0 if "emergency" in os.path.basename(res) else 1
            resolved.append((_read_v4_step_hint(res), is_non_emerg, os.path.abspath(res)))

    if resolved:
        resolved.sort(key=lambda item: (item[0], item[1], item[2]))
        return resolved[-1][2]

    # Fallback: check `best` / `*_best` or any child containing v4 weights
    fallback: List[Tuple[int, int, str]] = []
    for entry in entries:
        sub = os.path.join(cand, entry)
        if _has_v4_checkpoint_files(sub):
            is_best = 1 if (entry == "best" or entry.endswith("_best")) else 0
            fallback.append((is_best, _read_v4_step_hint(sub), os.path.abspath(sub)))
    if fallback:
        fallback.sort(key=lambda item: (item[0], item[1], item[2]))
        return fallback[-1][2]

    raise FileNotFoundError(
        f"No valid Phase 0 v4 checkpoint (`god_encoder_v4.pt`, `god_unfolder_v4.pt`, `sense_fuser.pt`) found under: {cand}"
    )


def _infer_arch_from_v4_state_dicts(ckpt_dir: str) -> Dict[str, Any]:
    fuser_sd = _torch_load_compat(os.path.join(ckpt_dir, "sense_fuser.pt"), map_location="cpu")
    enc_sd = _torch_load_compat(os.path.join(ckpt_dir, "god_encoder_v4.pt"), map_location="cpu")
    unf_sd = _torch_load_compat(os.path.join(ckpt_dir, "god_unfolder_v4.pt"), map_location="cpu")

    route_dims: Dict[int, int] = {}
    d_model = 1024
    for key, tensor in fuser_sd.items():
        m = re.match(r"adapters\.(\d+)\.net\.layers\.0\.weight$", key)
        if m:
            route_dims[int(m.group(1))] = int(tensor.shape[1])
            d_model = int(tensor.shape[0])

    emb_dims = [route_dims[i] for i in sorted(route_dims.keys())]
    z_dim = int(enc_sd["glob_lin.weight"].shape[0])
    d_model = int(enc_sd["glob_lin.weight"].shape[1])
    sketch_dim = int(enc_sd["slot_content_proj.weight"].shape[1]) // 2
    slot_code_dim = int(enc_sd["holo_dict"].shape[1])

    b1 = int(unf_sd["W_q1"].shape[0])
    m2 = int(unf_sd["W_q2"].shape[1])
    unfolder_hidden_dim = int(unf_sd["W_q1"].shape[2])

    return {
        "emb_dims": emb_dims,
        "d_model": d_model,
        "z_dim": z_dim,
        "num_l1_bits": int(round(math.log2(max(b1, 1)))),
        "num_l2_bits": int(round(math.log2(max(m2, 1)))),
        "sketch_dim": sketch_dim,
        "slot_code_dim": slot_code_dim,
        "unfolder_hidden_dim": unfolder_hidden_dim,
    }


def load_v4_showcase_bundle(
    ckpt_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Resolves checkpoint directory, inspects `manifold_stats.pt` first via `_torch_load_compat`,
    instantiates all Phase 0 v4 modules with exact matching dimensions, loads weights via
    `load_phase0_v4_checkpoint`, and switches every module to `.float().to(device).eval()`.
    """
    resolved_dir = resolve_v4_checkpoint_dir(ckpt_dir)

    ms_meta: Dict[str, Any] = {}
    ms_path = os.path.join(resolved_dir, "manifold_stats.pt")
    if os.path.isfile(ms_path):
        loaded_ms = _torch_load_compat(ms_path, map_location="cpu")
        if isinstance(loaded_ms, dict):
            ms_meta = loaded_ms

    train_args: Dict[str, Any] = {}
    ta_path = os.path.join(resolved_dir, "training_args.json")
    if os.path.isfile(ta_path):
        try:
            with open(ta_path, "r", encoding="utf-8") as f:
                loaded_ta = json.load(f)
            if isinstance(loaded_ta, dict):
                train_args = loaded_ta
        except Exception:
            pass

    needed_keys = (
        "emb_dims",
        "d_model",
        "z_dim",
        "num_l1_bits",
        "num_l2_bits",
        "sketch_dim",
        "slot_code_dim",
        "unfolder_hidden_dim",
    )
    inferred: Dict[str, Any] = {}
    if any(k not in ms_meta for k in needed_keys):
        inferred = _infer_arch_from_v4_state_dicts(resolved_dir)

    def _pick(key: str, default: Any) -> Any:
        if key in ms_meta and ms_meta[key] is not None:
            return ms_meta[key]
        if key in train_args and train_args[key] is not None:
            return train_args[key]
        if key in inferred and inferred[key] is not None:
            return inferred[key]
        return default

    emb_dims = [int(x) for x in _pick("emb_dims", [1024, 3584, 1792, 2048, 1792, 1024])]
    d_model = int(_pick("d_model", 1024))
    z_dim = int(_pick("z_dim", 1024))
    sphere_scale = bool(_pick("sphere_scale", True))
    num_l1_bits = int(_pick("num_l1_bits", 4))
    num_l2_bits = int(_pick("num_l2_bits", 1))
    sketch_dim = int(_pick("sketch_dim", 64))
    slot_code_dim = int(_pick("slot_code_dim", 64))
    unfolder_hidden_dim = int(_pick("unfolder_hidden_dim", 192))
    unmix_steps = int(_pick("unmix_steps", 2))
    muvera_seed = int(_pick("muvera_seed", 42))
    seq_dim = int(emb_dims[-1])

    num_l1_buckets = 1 << num_l1_bits
    num_l2_subbuckets = 1 << num_l2_bits

    partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=seq_dim,
        num_l1_bits=num_l1_bits,
        num_l2_bits=num_l2_bits,
        sketch_dim=sketch_dim,
        seed=muvera_seed,
    )
    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model)
    god_encoder = HierarchicalGodEncoderV4CUDA(
        d_model=d_model,
        z_dim=z_dim,
        num_l1_buckets=num_l1_buckets,
        num_l2_subbuckets=num_l2_subbuckets,
        sketch_dim=sketch_dim,
        slot_code_dim=slot_code_dim,
        sphere_scale=sphere_scale,
    )
    god_unfolder = HierarchicalGodUnfolderV4CUDA(
        z_dim=z_dim,
        num_l1_buckets=num_l1_buckets,
        num_l2_subbuckets=num_l2_subbuckets,
        sketch_dim=sketch_dim,
        hidden_dim=unfolder_hidden_dim,
        unmix_steps=unmix_steps,
    )

    recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = None
    rh_path = os.path.join(resolved_dir, "recon_heads.pt")
    if os.path.isfile(rh_path):
        rh_sd = _torch_load_compat(rh_path, map_location="cpu")
        rh_hidden = int(rh_sd["heads.0.fc1.weight"].shape[0]) if "heads.0.fc1.weight" in rh_sd else None
        recon_heads = MultiViewReconstructionHeadsCUDA(
            z_dim=z_dim,
            emb_dims=emb_dims,
            hidden_dim=rh_hidden,
        )

    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None
    nh_path = os.path.join(resolved_dir, "next_clause_head.pt")
    if os.path.isfile(nh_path):
        nh_sd = _torch_load_compat(nh_path, map_location="cpu")
        use_norm = "norm.weight" in nh_sd
        next_clause_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim, use_norm=use_norm)

    restored = load_phase0_v4_checkpoint(
        ckpt_dir=resolved_dir,
        fuser=fuser,
        god_encoder_v4=god_encoder,
        god_unfolder_v4=god_unfolder,
        muvera_partitioner=partitioner,
        recon_heads=recon_heads,
        next_clause_head=next_clause_head,
        device=torch.device("cpu"),
    )

    partitioner = partitioner.float().to(device).eval()
    fuser = fuser.float().to(device).eval()
    god_encoder = god_encoder.float().to(device).eval()
    god_unfolder = god_unfolder.float().to(device).eval()
    if recon_heads is not None:
        recon_heads = recon_heads.float().to(device).eval()
    if next_clause_head is not None:
        next_clause_head = next_clause_head.float().to(device).eval()

    return {
        "ckpt_dir": resolved_dir,
        "global_step": int(restored["global_step"]),
        "health_metrics": dict(restored.get("health_metrics", {})),
        "arch": {
            "emb_dims": emb_dims,
            "d_model": d_model,
            "z_dim": z_dim,
            "sphere_scale": sphere_scale,
            "num_l1_bits": num_l1_bits,
            "num_l2_bits": num_l2_bits,
            "num_l1_buckets": num_l1_buckets,
            "num_l2_subbuckets": num_l2_subbuckets,
            "sketch_dim": sketch_dim,
            "slot_code_dim": slot_code_dim,
            "unfolder_hidden_dim": unfolder_hidden_dim,
            "unmix_steps": unmix_steps,
            "muvera_seed": muvera_seed,
        },
        "partitioner": partitioner,
        "fuser": fuser,
        "god_encoder": god_encoder,
        "god_unfolder": god_unfolder,
        "recon_heads": recon_heads,
        "next_clause_head": next_clause_head,
    }


# =====================================================================================================
# 2. Text & Single-Modality SONAR Helpers
# =====================================================================================================


def _is_cjk_char(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_clean_chinese_clause(
    text: str,
    min_len: int = 14,
    max_len: int = 42,
    min_cjk_ratio: float = 0.4,
) -> bool:
    s = str(text).strip()
    if not (min_len <= len(s) <= max_len):
        return False
    if "\ufffd" in s:
        return False
    if any(unicodedata.category(ch).startswith("C") for ch in s):
        return False
    cjk_count = sum(1 for ch in s if _is_cjk_char(ch))
    return (float(cjk_count) / float(max(len(s), 1))) >= min_cjk_ratio


def char_unigram_cosine(text_a: str, text_b: str) -> float:
    """Zero-parameter #080 character-unigram cosine similarity baseline."""
    cnt_a = Counter(ch for ch in str(text_a) if not ch.isspace())
    cnt_b = Counter(ch for ch in str(text_b) if not ch.isspace())
    if not cnt_a or not cnt_b:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in cnt_a.values()))
    norm_b = math.sqrt(sum(v * v for v in cnt_b.values()))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    common = set(cnt_a.keys()) & set(cnt_b.keys())
    dot = sum(cnt_a[ch] * cnt_b[ch] for ch in common)
    return float(dot / (norm_a * norm_b))


@torch.no_grad()
def _encode_sonar_only_batch(
    texts: Sequence[str],
    sonar_teacher: FrozenSonarOnlineTeacherCUDA,
    partitioner: FixedMuveraSimHashPartitionerCUDA,
    fuser: SensoryFuserCUDA,
    god_encoder: HierarchicalGodEncoderV4CUDA,
    emb_dims: Sequence[int],
    device: torch.device,
    src_lang: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, MuveraBucketTargets]:
    """
    Encodes `texts` through SONAR alone (`modality_mask = [0, 0, 0, 0, 0, 1]`, zeros for missing
    base 5 teachers) + MUVERA buckets into `z_god`.
    Returns `(z_god, e_sonar, seq_embs, mask, bucket_targets)` in float32 on `device`.
    """
    orig_lang = getattr(sonar_teacher, "src_lang", None)
    if src_lang is not None and hasattr(sonar_teacher, "src_lang"):
        sonar_teacher.src_lang = src_lang
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            e_sonar, seq_embs, mask = sonar_teacher.encode_texts(list(texts), device=device)
            e_sonar = e_sonar.clone().to(device=device, dtype=torch.float32)
            seq_embs = seq_embs.clone().to(device=device, dtype=torch.float32)
            mask = mask.clone().to(device=device, dtype=torch.float32)

            bucket_targets = partitioner(seq_embs, mask)
            bsz = e_sonar.shape[0]
            n_views = len(emb_dims)
            embs_list = [
                torch.zeros((bsz, int(dim_m)), device=device, dtype=torch.float32)
                for dim_m in emb_dims[:-1]
            ] + [e_sonar]
            modality_mask = torch.zeros((bsz, n_views), device=device, dtype=torch.float32)
            modality_mask[:, -1] = 1.0
            weights = modality_mask / modality_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            f_sonar = fuser(embs_list, weights=weights)
            z_god = god_encoder(f_sonar, bucket_targets=bucket_targets).float()
            return z_god, e_sonar, seq_embs, mask, bucket_targets
    finally:
        if orig_lang is not None and hasattr(sonar_teacher, "src_lang"):
            sonar_teacher.src_lang = orig_lang


def _tokenize_single_for_display(
    text: str,
    sonar_teacher: FrozenSonarOnlineTeacherCUDA,
    src_lang: Optional[str] = None,
) -> List[str]:
    tokenizer = getattr(sonar_teacher, "tokenizer", None)
    if tokenizer is None:
        return list(str(text))

    orig_tok_lang = getattr(tokenizer, "src_lang", None)
    target_lang = src_lang if src_lang is not None else getattr(sonar_teacher, "src_lang", None)
    if target_lang is not None and hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = target_lang
    try:
        max_len = int(getattr(sonar_teacher, "max_seq_len", 256))
        encoded = tokenizer(
            [str(text)],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        ids = encoded["input_ids"][0].tolist()
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            raw_toks = list(tokenizer.convert_ids_to_tokens(ids))
        elif hasattr(tokenizer, "decode"):
            raw_toks = [str(tokenizer.decode([tid])) for tid in ids]
        else:
            raw_toks = [str(tid) for tid in ids]
        return [str(t) for t in raw_toks]
    finally:
        if orig_tok_lang is not None and hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = orig_tok_lang


@torch.no_grad()
def _compute_token_to_leaf_map(
    text: str,
    sonar_teacher: FrozenSonarOnlineTeacherCUDA,
    partitioner: FixedMuveraSimHashPartitionerCUDA,
    device: torch.device,
    src_lang: Optional[str] = None,
) -> Tuple[MuveraBucketTargets, Dict[int, List[str]]]:
    """
    Replicates `FixedMuveraSimHashPartitionerCUDA._compute_leaf_stats` bit assignment per token
    to map each active token string into its Level-2 leaf `(b1, m2) -> leaf_idx`.
    """
    orig_lang = getattr(sonar_teacher, "src_lang", None)
    if src_lang is not None and hasattr(sonar_teacher, "src_lang"):
        sonar_teacher.src_lang = src_lang
    try:
        tokens = _tokenize_single_for_display(text, sonar_teacher, src_lang=src_lang)
        with torch.autocast(device_type=device.type, enabled=False):
            _, seq_embs, mask = sonar_teacher.encode_texts([str(text)], device=device)
            seq_embs = seq_embs.clone().to(device=device, dtype=torch.float32)
            mask = mask.clone().to(device=device, dtype=torch.float32)
            bucket_targets = partitioner(seq_embs, mask)

            mask_f = (mask > 0).float()
            token_nonzero = (seq_embs.abs().amax(dim=-1) > 0.0).float()
            eff_mask = mask_f * token_nonzero

            dots = torch.matmul(seq_embs, partitioner.hyperplanes.float().T)
            bits = (dots >= 0.0).to(torch.long)
            l1_bits = bits[..., : partitioner.num_l1_bits]
            l2_bits = bits[..., partitioner.num_l1_bits :]

            p1 = partitioner.powers_l1.to(device=device).view(1, 1, partitioner.num_l1_bits)
            p2 = partitioner.powers_l2.to(device=device).view(1, 1, partitioner.num_l2_bits)
            l1_idx = (l1_bits * p1).sum(dim=-1)
            l2_idx = (l2_bits * p2).sum(dim=-1)
            leaf_idx = l1_idx * partitioner.num_l2_subbuckets + l2_idx  # (1, L)

            leaf_to_tokens: Dict[int, List[str]] = {}
            seq_len = min(len(tokens), int(seq_embs.shape[1]))
            for t in range(seq_len):
                if float(eff_mask[0, t].item()) <= 0.5:
                    continue
                lf = int(leaf_idx[0, t].item())
                tok_disp = tokens[t].replace("\u2581", "")
                if not tok_disp:
                    tok_disp = tokens[t]
                leaf_to_tokens.setdefault(lf, []).append(tok_disp)
            return bucket_targets, leaf_to_tokens
    finally:
        if orig_lang is not None and hasattr(sonar_teacher, "src_lang"):
            sonar_teacher.src_lang = orig_lang


# =====================================================================================================
# 3. Section 1: Pool Encoding & Live 6-Teacher + MUVERA Audit
# =====================================================================================================


@torch.no_grad()
def run_section_1_pool_audit(
    bundle: Dict[str, Any],
    sonar_teacher: FrozenSonarOnlineTeacherCUDA,
    teacher_names_base: Sequence[str],
    teacher_slices: Sequence[np.ndarray],
    texts: Sequence[str],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    partitioner: FixedMuveraSimHashPartitionerCUDA = bundle["partitioner"]
    fuser: SensoryFuserCUDA = bundle["fuser"]
    god_encoder: HierarchicalGodEncoderV4CUDA = bundle["god_encoder"]
    god_unfolder: HierarchicalGodUnfolderV4CUDA = bundle["god_unfolder"]
    recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = bundle["recon_heads"]
    arch = bundle["arch"]
    emb_dims: List[int] = arch["emb_dims"]
    z_dim: int = arch["z_dim"]
    seq_dim: int = int(emb_dims[-1])

    n_total = len(texts)
    teacher_names_6 = list(teacher_names_base) + ["sonar"]
    n_teachers = len(teacher_names_6)

    z_god_cpu = torch.empty((n_total, z_dim), dtype=torch.float32, device="cpu")
    e_sonar_cpu = torch.empty((n_total, seq_dim), dtype=torch.float32, device="cpu")
    recon_sonar_cpu = (
        torch.empty((n_total, seq_dim), dtype=torch.float32, device="cpu")
        if recon_heads is not None
        else None
    )

    recon_cos_sums = [0.0] * n_teachers

    # Exact pool-wide accumulators for L1 & L2 unfolding metrics
    l1_gate_correct = 0.0
    l1_gate_total = 0.0
    l1_cos_sum = 0.0
    l1_vec_denom = 0.0
    l1_pos_err_sum = 0.0
    l1_pos_denom = 0.0

    l2_gate_correct = 0.0
    l2_gate_total = 0.0
    l2_cos_sum = 0.0
    l2_vec_denom = 0.0
    l2_pos_err_sum = 0.0
    l2_pos_denom = 0.0

    t0 = time.perf_counter()
    with torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            cur_b = end - start
            batch_texts = list(texts[start:end])

            e_sonar, seq_embs, mask = sonar_teacher.encode_texts(batch_texts, device=device)
            e_sonar = e_sonar.clone().to(device=device, dtype=torch.float32)
            seq_embs = seq_embs.clone().to(device=device, dtype=torch.float32)
            mask = mask.clone().to(device=device, dtype=torch.float32)

            bucket_targets = partitioner(seq_embs, mask)
            batch_embs_6 = [
                torch.from_numpy(arr[start:end]).to(device=device, dtype=torch.float32)
                for arr in teacher_slices
            ] + [e_sonar]

            modality_mask = torch.ones((cur_b, n_teachers), device=device, dtype=torch.float32)
            weights = modality_mask / modality_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            f_mean = fuser(batch_embs_6, weights=weights)
            z_batch = god_encoder(f_mean, bucket_targets=bucket_targets).float()

            # Strict #049: pass ONLY `z_batch` to `god_unfolder`
            unfold_out = god_unfolder(z_batch)

            z_god_cpu[start:end].copy_(z_batch.cpu())
            e_sonar_cpu[start:end].copy_(e_sonar.cpu())

            if recon_heads is not None:
                recon_list = recon_heads(z_batch)
                if recon_sonar_cpu is not None and len(recon_list) >= 6:
                    recon_sonar_cpu[start:end].copy_(recon_list[5].float().cpu())
                for m_i, (pred_m, targ_m) in enumerate(zip(recon_list, batch_embs_6)):
                    cos_m = F.cosine_similarity(pred_m.float(), targ_m.float(), dim=-1)
                    recon_cos_sums[m_i] += float(cos_m.sum().item())

            # Unfolding metric accumulation (matching `compute_hierarchical_unfold_loss`)
            _l1_loss, _l2_loss, _batch_metrics = compute_hierarchical_unfold_loss(
                unfold_out, bucket_targets
            )
            g_l1 = unfold_out["gate_logits_l1"].float()
            c_hat = unfold_out["c_hat_l1"].float()
            p_hat_l1 = unfold_out["pos_hat_l1"].float()
            alpha = (bucket_targets.alpha_l1.float() > 0.5).float()
            c_targ = bucket_targets.c_l1.float()
            p_targ_l1 = bucket_targets.pos_l1.float()

            pred_alpha = (torch.sigmoid(g_l1) >= 0.5).float()
            l1_gate_correct += float((pred_alpha == alpha).float().sum().item())
            l1_gate_total += float(alpha.numel())
            vec_mask_l1 = alpha * (c_targ.norm(p=2, dim=-1) > 1e-6).float()
            cos_l1 = (
                F.normalize(c_hat, p=2, dim=-1, eps=1e-8)
                * F.normalize(c_targ, p=2, dim=-1, eps=1e-8)
            ).sum(dim=-1)
            l1_cos_sum += float((cos_l1 * vec_mask_l1).sum().item())
            l1_vec_denom += float(vec_mask_l1.sum().item())
            l1_pos_err_sum += float(((p_hat_l1 - p_targ_l1).abs() * alpha).sum().item())
            l1_pos_denom += float(alpha.sum().item())

            g_l2 = unfold_out["gate_logits_l2"].float()
            u_hat = unfold_out["u_hat_l2"].float()
            p_hat_l2 = unfold_out["pos_hat_l2"].float()
            beta = (bucket_targets.beta_l2.float() > 0.5).float()
            u_targ = bucket_targets.u_l2.float()
            p_targ_l2 = bucket_targets.pos_l2.float()

            pred_beta = (torch.sigmoid(g_l2) >= 0.5).float()
            l2_gate_correct += float((pred_beta == beta).float().sum().item())
            l2_gate_total += float(beta.numel())
            vec_mask_l2 = beta * (u_targ.norm(p=2, dim=-1) > 1e-6).float()
            cos_l2 = (
                F.normalize(u_hat, p=2, dim=-1, eps=1e-8)
                * F.normalize(u_targ, p=2, dim=-1, eps=1e-8)
            ).sum(dim=-1)
            l2_cos_sum += float((cos_l2 * vec_mask_l2).sum().item())
            l2_vec_denom += float(vec_mask_l2.sum().item())
            l2_pos_err_sum += float(((p_hat_l2 - p_targ_l2).abs() * beta).sum().item())
            l2_pos_denom += float(beta.sum().item())

    z_unit_cpu = F.normalize(z_god_cpu, p=2, dim=-1, eps=1e-8)
    raw_pr, whitened_pr = _compute_participation_ratio(z_god_cpu)
    pr_val = max(raw_pr, whitened_pr)

    per_teacher_recon_cos: Dict[str, float] = {}
    if recon_heads is not None:
        for m_i, name in enumerate(teacher_names_6):
            per_teacher_recon_cos[name] = recon_cos_sums[m_i] / float(max(n_total, 1))
        mean_recon_cos = float(sum(per_teacher_recon_cos.values()) / float(len(per_teacher_recon_cos)))
    else:
        mean_recon_cos = 0.0

    l1_gate_acc = l1_gate_correct / max(l1_gate_total, 1.0)
    l1_active_cos = l1_cos_sum / max(l1_vec_denom, 1.0) if l1_vec_denom > 0 else 1.0
    l1_pos_mae = l1_pos_err_sum / max(l1_pos_denom, 1.0) if l1_pos_denom > 0 else 0.0

    l2_gate_acc = l2_gate_correct / max(l2_gate_total, 1.0)
    l2_active_cos = l2_cos_sum / max(l2_vec_denom, 1.0) if l2_vec_denom > 0 else 1.0
    l2_pos_mae = l2_pos_err_sum / max(l2_pos_denom, 1.0) if l2_pos_denom > 0 else 0.0

    dt = time.perf_counter() - t0
    return {
        "pool_size": n_total,
        "encode_seconds": dt,
        "z_god": z_god_cpu,
        "z_unit": z_unit_cpu,
        "e_sonar": e_sonar_cpu,
        "recon_sonar": recon_sonar_cpu,
        "teacher_names_6": teacher_names_6,
        "pr": pr_val,
        "raw_pr": raw_pr,
        "whitened_pr": whitened_pr,
        "z_norm_mean": float(z_god_cpu.norm(dim=-1).mean().item()),
        "z_norm_std": float(z_god_cpu.norm(dim=-1).std().item()),
        "per_teacher_recon_cos": per_teacher_recon_cos,
        "mean_recon_cos": mean_recon_cos,
        "l1_gate_acc": l1_gate_acc,
        "l1_active_cos": l1_active_cos,
        "l1_pos_mae": l1_pos_mae,
        "l2_gate_acc": l2_gate_acc,
        "l2_active_cos": l2_active_cos,
        "l2_pos_mae": l2_pos_mae,
    }


def print_section_1_report(bundle: Dict[str, Any], s1: Dict[str, Any]):
    print("\n" + "=" * 100)
    print("🏛️  [Section 1] Checkpoint Summary & Live 6-Teacher + MUVERA Pool Audit")
    print("=" * 100)
    arch = bundle["arch"]
    print(
        f"  • Checkpoint    : {bundle['ckpt_dir']}\n"
        f"  • Global Step   : {bundle['global_step']:,} | d_model={arch['d_model']}, z_dim={arch['z_dim']}, "
        f"L1={arch['num_l1_buckets']} x L2={arch['num_l2_subbuckets']} (sketch_dim={arch['sketch_dim']}, "
        f"unmix_steps={arch['unmix_steps']})"
    )
    stored_hm = bundle.get("health_metrics") or {}
    if stored_hm:
        hm_parts = [
            f"{k}={stored_hm[k]:.4f}"
            for k in (
                "participation_ratio",
                "mean_teacher_recon_cos",
                "sonar_recon_cos",
                "relational_spearman",
                "l1_gate_acc",
                "l1_active_cos",
                "l1_pos_mae",
                "l2_gate_acc",
                "l2_active_cos",
                "l2_pos_mae",
            )
            if k in stored_hm
        ]
        if hm_parts:
            print(f"  • Stored Stats  : {' | '.join(hm_parts)}")

    print(
        f"  • Live Pool (N={s1['pool_size']:,}, {s1['encode_seconds']:.2f}s) | "
        f"PR={s1['pr']:.2f} (raw={s1['raw_pr']:.2f}, whitened={s1['whitened_pr']:.2f}) | "
        f"||z||_2={s1['z_norm_mean']:.3f} ± {s1['z_norm_std']:.3f}"
    )
    if s1["per_teacher_recon_cos"]:
        rec_str = " | ".join(
            f"{name}={s1['per_teacher_recon_cos'][name]:.4f}" for name in s1["teacher_names_6"]
        )
        print(f"  • 6-Teacher ReconCos (mean={s1['mean_recon_cos']:.4f}): {rec_str}")
    print(
        f"  • MUVERA Unfold L1 : Gate Acc={s1['l1_gate_acc']*100:.2f}% | "
        f"Active Cos={s1['l1_active_cos']:.4f} | Pos MAE={s1['l1_pos_mae']:.4f}"
    )
    print(
        f"  • MUVERA Unfold L2 : Gate Acc={s1['l2_gate_acc']*100:.2f}% | "
        f"Active Cos={s1['l2_active_cos']:.4f} | Pos MAE={s1['l2_pos_mae']:.4f}"
    )


# =====================================================================================================
# 4. Section 2: SLERP Hyperspherical Geodesic Walk ("球面测地线句子变形记")
# =====================================================================================================


def _select_slerp_pairs_v4(
    z_unit: torch.Tensor,
    texts: Sequence[str],
    num_pairs: int = 3,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    n_total = len(texts)
    valid = [i for i in range(n_total) if _is_clean_chinese_clause(texts[i], 14, 42, 0.4)]
    if len(valid) < num_pairs * 2:
        valid = [i for i in range(n_total) if len(str(texts[i]).strip()) >= 8]
    if len(valid) < 2:
        valid = list(range(n_total))

    rng = np.random.default_rng(seed + 202)
    cand = (
        np.sort(rng.choice(valid, size=min(512, len(valid)), replace=False))
        if len(valid) > 512
        else np.asarray(valid, dtype=np.int64)
    )
    cand_t = torch.from_numpy(cand).long()
    sim_mat = (z_unit[cand_t] @ z_unit[cand_t].T).numpy()

    selected: List[Tuple[int, int]] = []
    used: set = set()
    min_gap = max(1, n_total // 20)

    for w_i in range(num_pairs):
        start_pos = int((w_i * len(cand)) // max(num_pairs, 1)) % len(cand)
        chosen: Optional[Tuple[int, int]] = None

        for lo_cos, hi_cos in ((0.05, 0.35), (0.0, 0.55), (-1.0, 0.99)):
            for shift in range(len(cand)):
                pa = (start_pos + shift) % len(cand)
                ia = int(cand[pa])
                if ia in used:
                    continue
                cands_b: List[Tuple[float, int]] = []
                for pb in range(len(cand)):
                    ib = int(cand[pb])
                    if ib == ia or ib in used:
                        continue
                    if lo_cos >= 0.0 and abs(ib - ia) < min_gap:
                        continue
                    cval = float(sim_mat[pa, pb])
                    if lo_cos <= cval <= hi_cos:
                        cands_b.append((abs(cval - 0.20), ib))
                if cands_b:
                    cands_b.sort(key=lambda x: x[0])
                    chosen = (ia, cands_b[0][1])
                    break
            if chosen is not None:
                break

        if chosen is None:
            ia = int(cand[w_i % len(cand)])
            ib = int(cand[(w_i + len(cand) // 2) % len(cand)])
            if ib == ia:
                ib = (ia + 1) % n_total
            chosen = (ia, ib)
        used.add(chosen[0])
        used.add(chosen[1])
        selected.append(chosen)

    return selected


@torch.no_grad()
def run_section_2_slerp_walks(
    bundle: Dict[str, Any],
    z_god: torch.Tensor,
    z_unit: torch.Tensor,
    teacher_slices: Sequence[np.ndarray],
    e_sonar: torch.Tensor,
    texts: Sequence[str],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    pairs = _select_slerp_pairs_v4(z_unit=z_unit, texts=texts, num_pairs=3, seed=seed)
    t_steps = [0.00, 0.25, 0.50, 0.75, 1.00]

    fuser: SensoryFuserCUDA = bundle["fuser"]
    god_encoder: HierarchicalGodEncoderV4CUDA = bundle["god_encoder"]
    recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = bundle["recon_heads"]
    arch = bundle["arch"]
    z_dim: int = arch["z_dim"]
    sphere_scale: bool = arch["sphere_scale"]
    emb_dims: List[int] = arch["emb_dims"]

    walks: List[Dict[str, Any]] = []
    z_mids: List[torch.Tensor] = []

    with torch.autocast(device_type=device.type, enabled=False):
        for ia, ib in pairs:
            ua = z_unit[ia]
            ub = z_unit[ib]
            na = float(z_god[ia].norm().item())
            nb = float(z_god[ib].norm().item())
            endpoint_cos = float(torch.dot(ua, ub).item())

            u_interp = torch.stack([slerp_unit_vec(ua, ub, t) for t in t_steps], dim=0)
            topk_vals, topk_idxs = chunked_cosine_topk(
                u_interp, z_unit, topk=min(16, len(texts)), device=device
            )

            seen_bridges: set = set()
            steps_out: List[Dict[str, Any]] = []
            z_mid_pair: Optional[torch.Tensor] = None
            cycle_cos: Optional[float] = None
            recon_mid_cos: Optional[float] = None

            for s_i, t_val in enumerate(t_steps):
                u_t = u_interp[s_i]
                scale = math.sqrt(float(z_dim)) if sphere_scale else ((1.0 - t_val) * na + t_val * nb)
                z_t = u_t * scale

                vals_row = topk_vals[s_i].tolist()
                idxs_row = topk_idxs[s_i].tolist()
                top1_idx = int(idxs_row[0])
                top1_cos = float(vals_row[0])

                cos_to_a = float(torch.dot(u_t, ua).item())
                cos_to_b = float(torch.dot(u_t, ub).item())

                bridge_idx: Optional[int] = None
                bridge_cos: Optional[float] = None
                if 0.0 < t_val < 1.0:
                    # Prefer avoiding endpoints AND avoiding previously printed bridge sentences
                    for vc, ic in zip(vals_row, idxs_row):
                        ic_int = int(ic)
                        if ic_int not in (ia, ib) and ic_int not in seen_bridges:
                            bridge_idx = ic_int
                            bridge_cos = float(vc)
                            break
                    if bridge_idx is None:
                        # Scan full pool if all top-16 collided
                        all_sims = (z_unit @ u_t).clone()
                        all_sims[ia] = float("-inf")
                        all_sims[ib] = float("-inf")
                        for sb in seen_bridges:
                            all_sims[sb] = float("-inf")
                        cand_best = int(all_sims.argmax().item())
                        if float(all_sims[cand_best].item()) > float("-inf"):
                            bridge_idx = cand_best
                            bridge_cos = float(all_sims[cand_best].item())
                        else:
                            for vc, ic in zip(vals_row, idxs_row):
                                if int(ic) not in (ia, ib):
                                    bridge_idx = int(ic)
                                    bridge_cos = float(vc)
                                    break
                    if bridge_idx is not None:
                        seen_bridges.add(bridge_idx)

                if abs(t_val - 0.50) < 1e-6:
                    z_mid_pair = z_t.clone()
                    z_mids.append(z_mid_pair)
                    if recon_heads is not None:
                        z_mid_dev = z_mid_pair.unsqueeze(0).to(device=device, dtype=torch.float32)
                        recon_mid = recon_heads(z_mid_dev)
                        w_eq = torch.full(
                            (len(emb_dims),), 1.0 / float(len(emb_dims)), device=device, dtype=torch.float32
                        )
                        f_mid_cycle = fuser(recon_mid, weights=w_eq)
                        z_cycle = god_encoder(f_mid_cycle, bucket_targets=None).float()
                        cycle_cos = float(
                            F.cosine_similarity(
                                F.normalize(z_mid_dev, p=2, dim=-1),
                                F.normalize(z_cycle, p=2, dim=-1),
                            ).item()
                        )
                        # Recon cosine against midpoint teacher average
                        mid_cos_list: List[float] = []
                        for m_i in range(len(teacher_slices)):
                            t_avg = 0.5 * (
                                torch.from_numpy(teacher_slices[m_i][ia]).float()
                                + torch.from_numpy(teacher_slices[m_i][ib]).float()
                            )
                            c_m = float(
                                F.cosine_similarity(
                                    recon_mid[m_i].float().cpu(), t_avg.unsqueeze(0), dim=-1
                                ).item()
                            )
                            mid_cos_list.append(c_m)
                        sonar_avg = 0.5 * (e_sonar[ia].float() + e_sonar[ib].float())
                        mid_cos_list.append(
                            float(
                                F.cosine_similarity(
                                    recon_mid[-1].float().cpu(), sonar_avg.unsqueeze(0), dim=-1
                                ).item()
                            )
                        )
                        recon_mid_cos = float(sum(mid_cos_list) / float(len(mid_cos_list)))

                steps_out.append(
                    {
                        "t": t_val,
                        "top1_idx": top1_idx,
                        "top1_cos": top1_cos,
                        "top1_text": format_clause_preview(top1_idx, texts, max_chars=44),
                        "bridge_idx": bridge_idx,
                        "bridge_cos": bridge_cos,
                        "bridge_text": (
                            format_clause_preview(bridge_idx, texts, max_chars=44)
                            if bridge_idx is not None
                            else None
                        ),
                        "cos_to_a": cos_to_a,
                        "cos_to_b": cos_to_b,
                    }
                )

            walks.append(
                {
                    "idx_a": ia,
                    "idx_b": ib,
                    "text_a": str(texts[ia]).strip(),
                    "text_b": str(texts[ib]).strip(),
                    "endpoint_cos": endpoint_cos,
                    "midpoint_cycle_cos": cycle_cos,
                    "midpoint_recon_cos": recon_mid_cos,
                    "steps": steps_out,
                }
            )

    cycle_vals = [w["midpoint_cycle_cos"] for w in walks if w["midpoint_cycle_cos"] is not None]
    recon_vals = [w["midpoint_recon_cos"] for w in walks if w["midpoint_recon_cos"] is not None]
    return {
        "walks": walks,
        "z_mids": z_mids,
        "mean_midpoint_cycle_cos": float(np.mean(cycle_vals)) if cycle_vals else None,
        "mean_midpoint_recon_cos": float(np.mean(recon_vals)) if recon_vals else None,
    }


def print_section_2_report(s2: Dict[str, Any]):
    print("\n" + "=" * 100)
    print("🌌 [Section 2] 球面测地线句子变形记 (SLERP Hyperspherical Geodesic Walk)")
    print("=" * 100)
    for idx_w, w in enumerate(s2["walks"], start=1):
        cyc_str = f"{w['midpoint_cycle_cos']:.4f}" if w["midpoint_cycle_cos"] is not None else "N/A"
        rec_str = f"{w['midpoint_recon_cos']:.4f}" if w["midpoint_recon_cos"] is not None else "N/A"
        print(
            f"\n▶ Walk #{idx_w}: cos(A, B)={w['endpoint_cos']:.4f} | "
            f"Midpoint CycleCos={cyc_str} | Midpoint ReconCos={rec_str}"
        )
        print(f"  [A #{w['idx_a']}] {w['text_a']}")
        print(f"  [B #{w['idx_b']}] {w['text_b']}")
        for st in w["steps"]:
            line = (
                f"    t={st['t']:.2f} | cosA={st['cos_to_a']:.3f} cosB={st['cos_to_b']:.3f} | "
                f"Top1[#{st['top1_idx']}, {st['top1_cos']:.3f}]: {st['top1_text']}"
            )
            if st["bridge_idx"] is not None:
                line += (
                    f"  ||  Bridge[#{st['bridge_idx']}, {st['bridge_cos']:.3f}]: {st['bridge_text']}"
                )
            print(line)


# =====================================================================================================
# 5. Section 3: Holographic Unfolding X-Ray & Word-Order Flip Probe (Strict #049 Zero-Skip)
# =====================================================================================================


def _select_xray_clause_indices(texts: Sequence[str], num_clauses: int = 3) -> List[int]:
    n_total = len(texts)
    cands = [i for i in range(n_total) if _is_clean_chinese_clause(texts[i], 12, 30, 0.4)]
    if len(cands) < num_clauses:
        cands = [i for i in range(n_total) if len(str(texts[i]).strip()) >= 6]
    if len(cands) < num_clauses:
        cands = list(range(n_total))
    if not cands:
        return []
    picks: List[int] = []
    for k in range(num_clauses):
        pos = min(len(cands) - 1, (k * len(cands)) // max(num_clauses, 1))
        idx = cands[pos]
        while idx in picks and len(picks) < len(cands):
            pos = (pos + 1) % len(cands)
            idx = cands[pos]
        picks.append(idx)
    return picks


@torch.no_grad()
def run_section_3_unfold_and_swap(
    bundle: Dict[str, Any],
    sonar_teacher: FrozenSonarOnlineTeacherCUDA,
    z_god: torch.Tensor,
    texts: Sequence[str],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    partitioner: FixedMuveraSimHashPartitionerCUDA = bundle["partitioner"]
    fuser: SensoryFuserCUDA = bundle["fuser"]
    god_encoder: HierarchicalGodEncoderV4CUDA = bundle["god_encoder"]
    god_unfolder: HierarchicalGodUnfolderV4CUDA = bundle["god_unfolder"]
    emb_dims: List[int] = bundle["arch"]["emb_dims"]

    # --- 3A: Clause Token-to-Bucket Timeline ---
    xray_indices = _select_xray_clause_indices(texts, num_clauses=3)
    xray_clauses: List[Dict[str, Any]] = []

    with torch.autocast(device_type=device.type, enabled=False):
        for idx in xray_indices:
            text_i = str(texts[idx]).strip()
            bt_true, leaf_to_tokens = _compute_token_to_leaf_map(
                text_i, sonar_teacher=sonar_teacher, partitioner=partitioner, device=device
            )

            # Strict #049: pass ONLY z_god[idx] to god_unfolder.unfold_active
            unfolded = god_unfolder.unfold_active(
                z_god[idx].to(device=device, dtype=torch.float32), threshold=0.5
            )[0]

            slots_out: List[Dict[str, Any]] = []
            for slot in unfolded["l2"]:
                b1 = int(slot["l1_idx"])
                m2 = int(slot["l2_idx"])
                leaf = int(slot["leaf_idx"])
                is_true = bool(float(bt_true.beta_l2[0, b1, m2].item()) > 0.5)
                true_pos = float(bt_true.pos_l2[0, b1, m2].item()) if is_true else None
                u_true = bt_true.u_l2[0, b1, m2].float()
                if is_true and float(u_true.norm().item()) > 1e-6:
                    vec_cos = float(
                        F.cosine_similarity(
                            slot["vec"].float().unsqueeze(0), u_true.unsqueeze(0), dim=-1
                        ).item()
                    )
                else:
                    vec_cos = None
                slots_out.append(
                    {
                        "l1_idx": b1,
                        "l2_idx": m2,
                        "leaf_idx": leaf,
                        "pred_pos": float(slot["pos"]),
                        "true_pos": true_pos,
                        "gate_prob": float(slot["prob"]),
                        "vec_cos": vec_cos,
                        "tokens": leaf_to_tokens.get(leaf, []),
                    }
                )

            true_active_count = int((bt_true.beta_l2[0] > 0.5).sum().item())
            xray_clauses.append(
                {
                    "idx": idx,
                    "text": text_i,
                    "true_active_l2_count": true_active_count,
                    "pred_active_l2_count": len(slots_out),
                    "slots": slots_out,
                }
            )

        # --- 3B: Word-Order / Role Swap Position Flip ---
        swap_probes: List[Dict[str, Any]] = []
        for sent_a, sent_b in SWAP_PROBE_PAIRS:
            z_ab, _e_ab, _seq_ab, _mask_ab, _bt_ab = _encode_sonar_only_batch(
                [sent_a, sent_b],
                sonar_teacher=sonar_teacher,
                partitioner=partitioner,
                fuser=fuser,
                god_encoder=god_encoder,
                emb_dims=emb_dims,
                device=device,
                src_lang="zho_Hans",
            )
            z_a = z_ab[0:1]
            z_b = z_ab[1:2]
            cos_ab = float(F.cosine_similarity(z_a, z_b, dim=-1).item())

            # Strict #049: unfold ONLY from z_god
            unf_a = god_unfolder.unfold_active(z_a, threshold=0.5)[0]["l2"]
            unf_b = god_unfolder.unfold_active(z_b, threshold=0.5)[0]["l2"]

            _bt_a, leaf_tokens_a = _compute_token_to_leaf_map(
                sent_a, sonar_teacher=sonar_teacher, partitioner=partitioner, device=device, src_lang="zho_Hans"
            )
            _bt_b, leaf_tokens_b = _compute_token_to_leaf_map(
                sent_b, sonar_teacher=sonar_teacher, partitioner=partitioner, device=device, src_lang="zho_Hans"
            )

            map_a = {int(s["leaf_idx"]): s for s in unf_a}
            map_b = {int(s["leaf_idx"]): s for s in unf_b}
            shared_leaves = sorted(set(map_a.keys()) & set(map_b.keys()))

            shifts: List[Dict[str, Any]] = []
            for lf in shared_leaves:
                sa = map_a[lf]
                sb = map_b[lf]
                d_pos = float(sb["pos"]) - float(sa["pos"])
                shifts.append(
                    {
                        "l1_idx": int(sa["l1_idx"]),
                        "l2_idx": int(sa["l2_idx"]),
                        "leaf_idx": lf,
                        "pos_a": float(sa["pos"]),
                        "pos_b": float(sb["pos"]),
                        "delta_pos": d_pos,
                        "abs_delta": abs(d_pos),
                        "tokens_a": leaf_tokens_a.get(lf, []),
                        "tokens_b": leaf_tokens_b.get(lf, []),
                    }
                )
            shifts.sort(key=lambda item: item["abs_delta"], reverse=True)
            significant = [item for item in shifts if item["abs_delta"] >= 0.08]
            max_abs_delta = max((item["abs_delta"] for item in shifts), default=0.0)

            swap_probes.append(
                {
                    "sent_a": sent_a,
                    "sent_b": sent_b,
                    "cos_z_a_b": cos_ab,
                    "shared_active_l2_count": len(shared_leaves),
                    "max_abs_delta_pos": max_abs_delta,
                    "significant_shifts": significant,
                    "all_shared_shifts": shifts,
                }
            )

    return {"clauses": xray_clauses}, {"probes": swap_probes}


def print_section_3_report(s3a: Dict[str, Any], s3b: Dict[str, Any]):
    print("\n" + "=" * 100)
    print("🔬 [Section 3] Single-Vector z_god Holographic Unfolding X-Ray & Word-Order Flip (#049)")
    print("=" * 100)
    print("\n--- [3A] Clause Token-to-Bucket Timeline (Unfolded ONLY from z_god) ---")
    for cl in s3a["clauses"]:
        print(
            f"\n▶ Clause #{cl['idx']}: \"{cl['text']}\" "
            f"(pred_L2={cl['pred_active_l2_count']} / true_L2={cl['true_active_l2_count']})"
        )
        if not cl["slots"]:
            print("    (No L2 slots crossed threshold=0.5)")
            continue
        print(
            "    pred_pos vs true_pos |  L1.L2 (leaf) | gate_prob | vec_cos | tokens_in_bucket"
        )
        for sl in cl["slots"]:
            tpos_s = f"{sl['true_pos']:.3f}" if sl["true_pos"] is not None else "  N/A"
            vcos_s = f"{sl['vec_cos']:.3f}" if sl["vec_cos"] is not None else "  N/A"
            toks_s = " ".join(sl["tokens"]) if sl["tokens"] else "(fp/ghost)"
            print(
                f"     {sl['pred_pos']:.3f}  vs  {tpos_s}   | "
                f"{sl['l1_idx']:2d}.{sl['l2_idx']:1d} ({sl['leaf_idx']:2d})   |   "
                f"{sl['gate_prob']:.3f}   |  {vcos_s}  | {toks_s}"
            )

    print("\n--- [3B] Word-Order / Role Swap Position Flip (Single-Modality SONAR -> z_god -> Unfold) ---")
    for p_i, pr in enumerate(s3b["probes"], start=1):
        print(
            f"\n▶ Swap Pair #{p_i}: cos(z_A, z_B)={pr['cos_z_a_b']:.4f} | "
            f"shared_L2={pr['shared_active_l2_count']} | "
            f"max|Δpos|={pr['max_abs_delta_pos']:.3f} | "
            f"|Δpos|>=0.08 count={len(pr['significant_shifts'])}"
        )
        print(f"    A: {pr['sent_a']}")
        print(f"    B: {pr['sent_b']}")
        display_list = pr["significant_shifts"] if pr["significant_shifts"] else pr["all_shared_shifts"][:3]
        for sh in display_list:
            tok_a = " ".join(sh["tokens_a"]) if sh["tokens_a"] else "(none)"
            tok_b = " ".join(sh["tokens_b"]) if sh["tokens_b"] else "(none)"
            print(
                f"      Leaf {sh['l1_idx']:2d}.{sh['l2_idx']:1d} (#{sh['leaf_idx']:2d}): "
                f"pos {sh['pos_a']:.3f} -> {sh['pos_b']:.3f} (Δ={sh['delta_pos']:+.3f}) | "
                f"toksA=[{tok_a}] | toksB=[{tok_b}]"
            )


# =====================================================================================================
# 6. Section 4: PAWS Lexical Trap, Cross-Lingual Blind SONAR & Next-Clause Intuition
# =====================================================================================================


@torch.no_grad()
def run_section_4_traps_and_next(
    bundle: Dict[str, Any],
    sonar_teacher: FrozenSonarOnlineTeacherCUDA,
    z_god: torch.Tensor,
    z_unit: torch.Tensor,
    texts: Sequence[str],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    partitioner: FixedMuveraSimHashPartitionerCUDA = bundle["partitioner"]
    fuser: SensoryFuserCUDA = bundle["fuser"]
    god_encoder: HierarchicalGodEncoderV4CUDA = bundle["god_encoder"]
    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = bundle["next_clause_head"]
    emb_dims: List[int] = bundle["arch"]["emb_dims"]

    # --- 4A: Semantic Paraphrase vs Lexical Trap & Cross-Lingual EN ---
    trap_groups_out: List[Dict[str, Any]] = []
    with torch.autocast(device_type=device.type, enabled=False):
        for grp in SEMANTIC_TRAP_GROUPS:
            zh_texts = [grp["anchor_zh"], grp["paraphrase_zh"], grp["trap_zh"]]
            z_zh, *_ = _encode_sonar_only_batch(
                zh_texts,
                sonar_teacher=sonar_teacher,
                partitioner=partitioner,
                fuser=fuser,
                god_encoder=god_encoder,
                emb_dims=emb_dims,
                device=device,
                src_lang="zho_Hans",
            )
            z_en, *_ = _encode_sonar_only_batch(
                [grp["cross_en"]],
                sonar_teacher=sonar_teacher,
                partitioner=partitioner,
                fuser=fuser,
                god_encoder=god_encoder,
                emb_dims=emb_dims,
                device=device,
                src_lang="eng_Latn",
            )

            z_anc = F.normalize(z_zh[0:1], p=2, dim=-1)
            z_para = F.normalize(z_zh[1:2], p=2, dim=-1)
            z_trap = F.normalize(z_zh[2:3], p=2, dim=-1)
            z_cross = F.normalize(z_en[0:1], p=2, dim=-1)

            z_cos_para = float((z_anc * z_para).sum().item())
            z_cos_trap = float((z_anc * z_trap).sum().item())
            z_cos_en = float((z_anc * z_cross).sum().item())

            c_cos_para = char_unigram_cosine(grp["anchor_zh"], grp["paraphrase_zh"])
            c_cos_trap = char_unigram_cosine(grp["anchor_zh"], grp["trap_zh"])
            c_cos_en = char_unigram_cosine(grp["anchor_zh"], grp["cross_en"])

            trap_groups_out.append(
                {
                    "name": grp["name"],
                    "anchor_zh": grp["anchor_zh"],
                    "paraphrase_zh": grp["paraphrase_zh"],
                    "trap_zh": grp["trap_zh"],
                    "cross_en": grp["cross_en"],
                    "z_cos_paraphrase": z_cos_para,
                    "z_cos_trap": z_cos_trap,
                    "z_cos_cross_en": z_cos_en,
                    "z_margin": z_cos_para - z_cos_trap,
                    "char_cos_paraphrase": c_cos_para,
                    "char_cos_trap": c_cos_trap,
                    "char_cos_cross_en": c_cos_en,
                    "char_margin": c_cos_para - c_cos_trap,
                }
            )

        # --- 4B: Next-Clause Intuition via next_clause_head.pt ---
        n_total = len(texts)
        valid_pairs = [
            i
            for i in range(max(0, n_total - 1))
            if _is_clean_chinese_clause(texts[i], 10, 38, 0.4)
            and _is_clean_chinese_clause(texts[i + 1], 10, 38, 0.4)
        ]
        if len(valid_pairs) < 4:
            valid_pairs = [
                i
                for i in range(max(0, n_total - 1))
                if 10 <= len(str(texts[i]).strip()) <= 38
                and 10 <= len(str(texts[i + 1]).strip()) <= 38
            ]
        if len(valid_pairs) < 4:
            valid_pairs = list(range(max(0, n_total - 1)))

        selected_i: List[int] = []
        if valid_pairs:
            for k in range(min(4, len(valid_pairs))):
                pos = min(len(valid_pairs) - 1, (k * len(valid_pairs)) // min(4, len(valid_pairs)))
                cand_i = valid_pairs[pos]
                while cand_i in selected_i and len(selected_i) < len(valid_pairs):
                    pos = (pos + 1) % len(valid_pairs)
                    cand_i = valid_pairs[pos]
                selected_i.append(cand_i)

        next_examples: List[Dict[str, Any]] = []
        for idx_i in selected_i:
            z_in = z_god[idx_i].unsqueeze(0).to(device=device, dtype=torch.float32)
            raw_pred = next_clause_head(z_in) if next_clause_head is not None else z_in
            z_pred = F.normalize(raw_pred.float(), p=2, dim=-1, eps=1e-8).squeeze(0).cpu()

            sims = (z_unit @ z_pred).clone()
            sims[idx_i] = float("-inf")
            true_next_cos = float(sims[idx_i + 1].item())
            true_next_rank = int((sims > true_next_cos).sum().item()) + 1

            k_top = min(3, max(1, n_total - 1))
            top_vals, top_idxs = torch.topk(sims, k=k_top, largest=True, sorted=True)
            top3 = [
                {
                    "idx": int(ci),
                    "cos": float(cv),
                    "is_true_next": (int(ci) == idx_i + 1),
                    "text": format_clause_preview(int(ci), texts, max_chars=44),
                }
                for cv, ci in zip(top_vals.tolist(), top_idxs.tolist())
            ]
            next_examples.append(
                {
                    "idx": idx_i,
                    "true_next_idx": idx_i + 1,
                    "text_curr": str(texts[idx_i]).strip(),
                    "text_true_next": str(texts[idx_i + 1]).strip(),
                    "true_next_cos": true_next_cos,
                    "true_next_rank": true_next_rank,
                    "top3": top3,
                }
            )

    mean_rank = (
        float(np.mean([ex["true_next_rank"] for ex in next_examples])) if next_examples else None
    )
    return (
        {"groups": trap_groups_out},
        {"examples": next_examples, "mean_true_next_rank": mean_rank},
    )


def print_section_4_report(s4a: Dict[str, Any], s4b: Dict[str, Any]):
    print("\n" + "=" * 100)
    print("🎭 [Section 4] PAWS Lexical Trap, Cross-Lingual Blind SONAR & Next-Clause Intuition")
    print("=" * 100)
    print("\n--- [4A] Single-Modality SONAR -> z_god vs #080 Character-Unigram Baseline ---")
    for grp in s4a["groups"]:
        print(f"\n▶ {grp['name']}")
        print(f"    Anchor ZH     : {grp['anchor_zh']}")
        print(
            f"    Paraphrase ZH : {grp['paraphrase_zh']} | "
            f"z_cos={grp['z_cos_paraphrase']:.4f} | char_cos={grp['char_cos_paraphrase']:.4f}"
        )
        print(
            f"    Lexical Trap  : {grp['trap_zh']} | "
            f"z_cos={grp['z_cos_trap']:.4f} | char_cos={grp['char_cos_trap']:.4f}"
        )
        print(
            f"    Cross-Ling EN : {grp['cross_en']} | "
            f"z_cos={grp['z_cos_cross_en']:.4f} | char_cos={grp['char_cos_cross_en']:.4f}"
        )
        print(
            f"    Margin (Para - Trap): z_god={grp['z_margin']:+.4f} vs char_unigram={grp['char_margin']:+.4f}"
        )

    print("\n--- [4B] Next-Clause Intuition (`next_clause_head.pt`) ---")
    for ex in s4b["examples"]:
        print(
            f"\n▶ Clause #{ex['idx']} -> True Next #{ex['true_next_idx']} "
            f"(Rank={ex['true_next_rank']}, cos={ex['true_next_cos']:.4f})"
        )
        print(f"    Curr : {ex['text_curr']}")
        print(f"    Next*: {ex['text_true_next']}")
        for r_i, cand in enumerate(ex["top3"], start=1):
            tag = " [TRUE NEXT]" if cand["is_true_next"] else ""
            print(f"    Top{r_i} [#{cand['idx']}, {cand['cos']:.4f}]{tag}: {cand['text']}")


# =====================================================================================================
# 7. Section 5: Optional Zero-Shot SONAR Decoder Reconstruction
# =====================================================================================================


def _resolve_forced_bos_token_id(tokenizer: Any, lang_code: str) -> Optional[int]:
    lang_map = getattr(tokenizer, "lang_code_to_id", None)
    if isinstance(lang_map, dict) and lang_code in lang_map:
        return int(lang_map[lang_code])
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids(lang_code)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if tid is not None and tid != unk_id and int(tid) >= 0:
            return int(tid)
    return None


@torch.no_grad()
def run_section_5_sonar_decoder(
    z_god: torch.Tensor,
    recon_sonar: Optional[torch.Tensor],
    e_sonar: torch.Tensor,
    z_mids: Sequence[torch.Tensor],
    texts: Sequence[str],
    bundle: Dict[str, Any],
    sonar_decoder_model: str,
    local_files_only: bool,
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    if not sonar_decoder_model or not str(sonar_decoder_model).strip():
        return None

    print("\n" + "=" * 100)
    print(f"🗣️  [Section 5] Optional Zero-Shot SONAR Decoder ({sonar_decoder_model})")
    print("=" * 100)

    try:
        n_total = int(z_god.shape[0])
        n_test = 32 if n_total > 36 else max(1, n_total // 4)
        n_train = n_total - n_test

        def _build_ridge_features(z_in: torch.Tensor, r_in: Optional[torch.Tensor]) -> torch.Tensor:
            parts = [F.normalize(z_in.float().cpu(), p=2, dim=-1, eps=1e-8)]
            if r_in is not None:
                parts.append(F.normalize(r_in.float().cpu(), p=2, dim=-1, eps=1e-8))
            parts.append(torch.ones((z_in.shape[0], 1), dtype=torch.float32))
            return torch.cat(parts, dim=-1)

        with torch.autocast(device_type="cpu", enabled=False):
            X = _build_ridge_features(z_god, recon_sonar)
            Y = e_sonar.float().cpu()
            X_tr, Y_tr = X[:n_train], Y[:n_train]
            X_te, Y_te = X[n_train:], Y[n_train:]

            reg = torch.full((X.shape[1],), 10.0, dtype=torch.float32)
            reg[-1] = 0.0  # Unpenalized intercept
            XtX = X_tr.T @ X_tr + torch.diag(reg)
            W = torch.linalg.solve(XtX, X_tr.T @ Y_tr)

            Y_pred = X_te @ W
            heldout_cos = float(F.cosine_similarity(Y_pred, Y_te, dim=-1).mean().item())
            norm_ratio = float(
                (Y_pred.norm(dim=-1) / Y_te.norm(dim=-1).clamp(min=1e-8)).mean().item()
            )

        print(
            f"  • Ridge Calibration (alpha=10.0, train={n_train}, heldout={n_test}): "
            f"Held-out Cos={heldout_cos:.4f} | Norm Ratio={norm_ratio:.4f}"
        )

        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from transformers.modeling_outputs import BaseModelOutput

        dec_tok = AutoTokenizer.from_pretrained(
            sonar_decoder_model, local_files_only=local_files_only
        )
        dec_model = AutoModelForSeq2SeqLM.from_pretrained(
            sonar_decoder_model, local_files_only=local_files_only
        )
        dec_model = dec_model.float().to(device).eval()

        zho_bos = _resolve_forced_bos_token_id(dec_tok, "zho_Hans")
        eng_bos = _resolve_forced_bos_token_id(dec_tok, "eng_Latn")

        def _decode_batch(e_cal: torch.Tensor, forced_bos: Optional[int]) -> List[str]:
            enc_out = BaseModelOutput(
                last_hidden_state=e_cal.unsqueeze(1).to(device=device, dtype=torch.float32)
            )
            attn_mask = torch.ones((e_cal.shape[0], 1), dtype=torch.long, device=device)
            gen_kwargs: Dict[str, Any] = {"max_new_tokens": 64, "num_beams": 4}
            if forced_bos is not None:
                gen_kwargs["forced_bos_token_id"] = forced_bos
            out_ids = dec_model.generate(
                encoder_outputs=enc_out,
                attention_mask=attn_mask,
                **gen_kwargs,
            )
            return list(dec_tok.batch_decode(out_ids, skip_special_tokens=True))

        # 3 held-out clauses
        heldout_indices = list(range(n_train, min(n_train + 3, n_total)))
        heldout_vecs = Y_pred[: len(heldout_indices)]
        heldout_zh = _decode_batch(heldout_vecs, zho_bos)
        heldout_en = _decode_batch(heldout_vecs, eng_bos) if eng_bos is not None else [None] * len(heldout_indices)

        heldout_samples: List[Dict[str, Any]] = []
        print("\n  ▶ Held-out Clause Zero-Shot Decoding:")
        for i_loc, pool_idx in enumerate(heldout_indices):
            sample = {
                "idx": pool_idx,
                "reference": str(texts[pool_idx]).strip(),
                "decoded_zh": heldout_zh[i_loc],
                "decoded_en": heldout_en[i_loc],
            }
            heldout_samples.append(sample)
            print(f"    [#{pool_idx}] Ref : {sample['reference']}")
            print(f"             ZH  : {sample['decoded_zh']}")
            if sample["decoded_en"] is not None:
                print(f"             EN  : {sample['decoded_en']}")

        # 3 SLERP midpoints
        recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = bundle["recon_heads"]
        midpoint_samples: List[Dict[str, Any]] = []
        if z_mids:
            z_mid_stack = torch.stack(list(z_mids), dim=0)
            r_mid = None
            if recon_heads is not None:
                with torch.autocast(device_type=device.type, enabled=False):
                    r_mid = recon_heads(z_mid_stack.to(device=device, dtype=torch.float32))[5].cpu()
            X_mid = _build_ridge_features(z_mid_stack, r_mid)
            e_mid_cal = X_mid @ W
            mid_zh = _decode_batch(e_mid_cal, zho_bos)
            mid_en = _decode_batch(e_mid_cal, eng_bos) if eng_bos is not None else [None] * len(z_mids)
            print("\n  ▶ SLERP Midpoint (t=0.50) Zero-Shot Decoding:")
            for w_i, txt_zh in enumerate(mid_zh):
                sample = {
                    "walk_idx": w_i + 1,
                    "decoded_zh": txt_zh,
                    "decoded_en": mid_en[w_i],
                }
                midpoint_samples.append(sample)
                print(f"    [Walk #{w_i + 1} mid] ZH: {txt_zh}")
                if sample["decoded_en"] is not None:
                    print(f"                  EN: {sample['decoded_en']}")

        return {
            "heldout_cos": heldout_cos,
            "norm_ratio": norm_ratio,
            "heldout_samples": heldout_samples,
            "midpoint_samples": midpoint_samples,
        }
    except Exception as exc:
        print(f"⚠️  [Section 5 Warning] SONAR decoder tasting skipped due to {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}


# =====================================================================================================
# 8. Public API & CLI Entry Point
# =====================================================================================================


@torch.no_grad()
def run_showcase(
    ckpt_dir: str = "checkpoints/p0_v4",
    config_file: str = "dataset_config.json",
    npz_dir: str = "embs",
    parquet_path: str = "data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet",
    pool_size: int = 2048,
    batch_size: int = 128,
    device: Union[str, torch.device] = "auto",
    sonar_model: str = "cointegrated/SONAR_200_text_encoder",
    sonar_decoder_model: str = "",
    local_files_only: bool = False,
    seed: int = 42,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA] = None,
) -> Dict[str, Any]:
    """
    Executes the complete Phase 0 v4 showcase & local tasting pipeline in `torch.no_grad()`
    float32 mode and returns a structured metrics dictionary.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    eff_device = device if isinstance(device, torch.device) else select_device(str(device))
    print(f"🚀 [Phase 0 v4 Showcase] Device={eff_device} | seed={seed} | pool_size={pool_size}")

    bundle = load_v4_showcase_bundle(ckpt_dir=ckpt_dir, device=eff_device)
    emb_dims: List[int] = bundle["arch"]["emb_dims"]

    teacher_names_base, teacher_slices, actual_pool = load_teacher_pool_memory_safe(
        config_file=config_file,
        npz_dir=npz_dir,
        pool_size=pool_size,
    )
    loaded_base_dims = [int(arr.shape[1]) for arr in teacher_slices]
    if loaded_base_dims != emb_dims[:-1]:
        raise ValueError(
            f"Base-5 teacher dim mismatch: checkpoint expects {emb_dims[:-1]}, got {loaded_base_dims}"
        )

    texts, text_status = load_clause_texts_graceful(
        parquet_path=parquet_path,
        pool_size=actual_pool,
        no_text=False,
    )
    if texts is None and parquet_path == "data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet":
        fallback_pq = "data/Basic_ZH/chunked_mixed_omni.parquet"
        if os.path.exists(fallback_pq) or os.path.exists(os.path.join(PROJECT_ROOT, fallback_pq)):
            texts, text_status = load_clause_texts_graceful(
                parquet_path=fallback_pq,
                pool_size=actual_pool,
                no_text=False,
            )
    if texts is None:
        raise FileNotFoundError(
            f"Phase 0 v4 online showcase requires readable Parquet text chunks: {text_status}"
        )

    if len(texts) < actual_pool:
        actual_pool = len(texts)
        teacher_slices = [np.ascontiguousarray(arr[:actual_pool], dtype=np.float32) for arr in teacher_slices]
    else:
        texts = texts[:actual_pool]

    if sonar_teacher is None:
        sonar_dtype = (
            torch.bfloat16
            if eff_device.type == "cuda"
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        sonar_teacher = FrozenSonarOnlineTeacherCUDA(
            model_name_or_path=sonar_model,
            src_lang="zho_Hans",
            dtype=sonar_dtype,
            local_files_only=local_files_only,
        ).to(eff_device)
    else:
        sonar_teacher = sonar_teacher.to(eff_device)
    sonar_teacher.eval()

    if int(sonar_teacher.hidden_size) != int(emb_dims[-1]):
        raise ValueError(
            f"SONAR hidden_size ({sonar_teacher.hidden_size}) != checkpoint emb_dims[-1] ({emb_dims[-1]})"
        )

    # Section 1
    s1 = run_section_1_pool_audit(
        bundle=bundle,
        sonar_teacher=sonar_teacher,
        teacher_names_base=teacher_names_base,
        teacher_slices=teacher_slices,
        texts=texts,
        batch_size=batch_size,
        device=eff_device,
    )
    print_section_1_report(bundle, s1)

    z_god = s1["z_god"]
    z_unit = s1["z_unit"]
    e_sonar = s1["e_sonar"]
    recon_sonar = s1["recon_sonar"]

    # Section 2
    s2 = run_section_2_slerp_walks(
        bundle=bundle,
        z_god=z_god,
        z_unit=z_unit,
        teacher_slices=teacher_slices,
        e_sonar=e_sonar,
        texts=texts,
        device=eff_device,
        seed=seed,
    )
    print_section_2_report(s2)

    # Section 3
    s3a, s3b = run_section_3_unfold_and_swap(
        bundle=bundle,
        sonar_teacher=sonar_teacher,
        z_god=z_god,
        texts=texts,
        device=eff_device,
    )
    print_section_3_report(s3a, s3b)

    # Section 4
    s4a, s4b = run_section_4_traps_and_next(
        bundle=bundle,
        sonar_teacher=sonar_teacher,
        z_god=z_god,
        z_unit=z_unit,
        texts=texts,
        device=eff_device,
    )
    print_section_4_report(s4a, s4b)

    # Section 5 (Optional)
    s5 = run_section_5_sonar_decoder(
        z_god=z_god,
        recon_sonar=recon_sonar,
        e_sonar=e_sonar,
        z_mids=s2["z_mids"],
        texts=texts,
        bundle=bundle,
        sonar_decoder_model=sonar_decoder_model,
        local_files_only=local_files_only,
        device=eff_device,
    )

    gc.collect()
    return {
        "ckpt_dir": bundle["ckpt_dir"],
        "global_step": bundle["global_step"],
        "pool_size": actual_pool,
        "device": str(eff_device),
        "pr": s1["pr"],
        "raw_pr": s1["raw_pr"],
        "whitened_pr": s1["whitened_pr"],
        "per_teacher_recon_cos": s1["per_teacher_recon_cos"],
        "mean_recon_cos": s1["mean_recon_cos"],
        "l1_gate_acc": s1["l1_gate_acc"],
        "l1_active_cos": s1["l1_active_cos"],
        "l1_pos_mae": s1["l1_pos_mae"],
        "l2_gate_acc": s1["l2_gate_acc"],
        "l2_active_cos": s1["l2_active_cos"],
        "l2_pos_mae": s1["l2_pos_mae"],
        "slerp_walks": s2["walks"],
        "mean_midpoint_cycle_cos": s2["mean_midpoint_cycle_cos"],
        "mean_midpoint_recon_cos": s2["mean_midpoint_recon_cos"],
        "unfold_xray": s3a["clauses"],
        "swap_probes": s3b["probes"],
        "semantic_traps": s4a["groups"],
        "next_clause_intuition": s4b["examples"],
        "mean_true_next_rank": s4b["mean_true_next_rank"],
        "sonar_decoder": s5,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 0 v4 MUVERA + SONAR Showcase & Local Tasting Suite (PyTorch)"
    )
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints/p0_v4")
    parser.add_argument("--config_file", type=str, default="dataset_config.json")
    parser.add_argument("--npz_dir", type=str, default="embs")
    parser.add_argument(
        "--parquet_path",
        type=str,
        default="data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet",
    )
    parser.add_argument("--pool_size", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
    )
    parser.add_argument(
        "--sonar_model",
        type=str,
        default="cointegrated/SONAR_200_text_encoder",
    )
    parser.add_argument("--sonar_decoder_model", type=str, default="")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    run_showcase(
        ckpt_dir=args.ckpt_dir,
        config_file=args.config_file,
        npz_dir=args.npz_dir,
        parquet_path=args.parquet_path,
        pool_size=args.pool_size,
        batch_size=args.batch_size,
        device=args.device,
        sonar_model=args.sonar_model,
        sonar_decoder_model=args.sonar_decoder_model,
        local_files_only=args.local_files_only,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
