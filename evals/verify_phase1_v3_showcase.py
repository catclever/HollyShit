#!/usr/bin/env python3
# =====================================================================================================
# [Graduation Showcase & Blind Audit Suite - Task #087: Phase 1 v3 HolographicCharEncoderV3CUDA]
# 1. Purpose:
#    Permanent, read-only offline graduation verification & local 2,048-clause blind audit suite for
#    Phase 1 v3 (`HolographicCharEncoderV3CUDA`), covering:
#      - [Section 0] Checkpoint Metadata & Inference Latency Benchmark (single + batch-32)
#      - [Section 1] Gate 1 — 32-D Vocal-Cord Subspace Audit (CharTop1, PC1%, PR, Stiefel Ortho,
#                    exact <PAD> invariance, string reconstruction, polysemy orthogonal decoupling)
#      - [Section 2] Gate 2A — 1024-D Holographic z_god Pool Geometry & Teacher / SONAR Alignment
#                    (PR, anisotropy, RelSpearman vs 6-teacher consensus / SONAR, zero-skip MUVERA
#                    Unfold L1/L2 vs ground truth + Unfolder(z_student) vs Unfolder(z_teacher))
#      - [Section 3] Gate 2B — Zero-Skip Holographic Unfolding X-Ray & Role-Swap Position Flip (#049)
#                    (Long SWAP_PROBE_PAIRS + Short DEFAULT_ROLE_SWAP_PAIRS vs P0 v4 Teacher ceiling)
#      - [Section 4] Gate 2C — Zero-Overlap Paraphrase Retrieval, PAWS Semantic Traps (#076 Calibrated),
#                    Cross-Lingual EN<->ZH Blind Cosine, & SLERP Geodesic Walk on 2,048 Pool
#      - [Section 5] Gate 2D — Discourse Continuity via Frozen P0 v4 NextClauseHead
#                    (Pool AdjAUC, Fwd>Rev, Top-1/Top-5/MRR + Curated 8-Pair Zero-Overlap Intuition)
#      - [Section 6] Graduation Gate Verdict (PASS/WARN/FAIL) + Optional --compare_ckpt Diff + --json_out
# 2. Precision & Safety Guarantees:
#    - Strictly read-only: runs under `torch.no_grad()` and `torch.autocast(..., enabled=False)` in FP32.
#    - All `torch.linalg.eigvalsh` calls execute strictly on CPU FP32 to prevent Apple MPS eigvalsh bugs.
#    - Gracefully degrades when `--no_sonar`, `--skip_teacher_pool`, missing teacher checkpoint, or
#      missing local 5-teacher `.npz` archives are encountered.
# =====================================================================================================

import argparse
from contextlib import nullcontext
import gc
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_file

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evals.verify_phase0_v3_ab import (
    chunked_cosine_topk,
    format_clause_preview,
    load_clause_texts_graceful,
    load_teacher_pool_memory_safe,
    select_device,
    slerp_unit_vec,
    spearman_corr_fast,
    upper_triangle_flat,
)
from evals.verify_phase0_v4_showcase import (
    SEMANTIC_TRAP_GROUPS,
    SWAP_PROBE_PAIRS,
    _compute_token_to_leaf_map,
    _encode_sonar_only_batch,
    _select_slerp_pairs_v4,
    _select_xray_clause_indices,
    char_unigram_cosine,
)
from model.phase0_god_encoder_v4_cuda import (
    FixedMuveraSimHashPartitionerCUDA,
    FrozenSonarOnlineTeacherCUDA,
    HierarchicalGodUnfolderV4CUDA,
)
from model.phase1_charencoder_cuda import load_mlx_safetensors_into_torch
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from training.core.char_tokenizer import CharTokenizer
from training.losses.phase0_god_manifold_loss import (
    _compute_participation_ratio,
    _roc_auc_torch,
    compute_teacher_consensus_matrix,
)
from training.losses.phase0_god_manifold_v4_loss import _resolve_v4_teacher_weights
from training.losses.phase1_char_encoder_v2_loss import (
    CharSubspaceAnchorHeadCUDA,
    compute_centered_cosine_matrix,
)
from training.losses.phase1_char_encoder_v3_loss import DEFAULT_ROLE_SWAP_PAIRS
from training.train_phase0_v4_cuda import _torch_load_compat
from training.train_phase1_v3_charencoder_cuda import (
    load_frozen_phase0_v4_teacher,
    resolve_phase0_v4_teacher_checkpoint,
)


# =====================================================================================================
# 0. Curated Blind Probes (Gate 1 & Gate 2)
# =====================================================================================================

STUDENT_WEIGHT_CANDIDATES: Tuple[str, ...] = (
    "phase1_v3_charencoder.safetensors",
    "phase1_charencoder.safetensors",
    "student.safetensors",
    "student.pt",
)

STRING_RECON_PROBES: List[Dict[str, str]] = [
    {
        "category": "Classical Poetry",
        "text": "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
    },
    {
        "category": "Classical Couplet",
        "text": "落霞与孤鹜齐飞，秋水共长天一色。",
    },
    {
        "category": "Mixed ZH/EN/Code",
        "text": "使用 PyTorch 2.10 实现 RoPE: y = x * cos(t) + rot(x) * sin(t)",
    },
    {
        "category": "Rare CJK Chars",
        "text": "饕餮盛宴之上，耄耋老者凝望氤氲岚气与旖旎风光！",
    },
    {
        "category": "ASCII / Numeric",
        "text": "HTTP/1.1 200 OK — latency=12.34ms, PR=125.49",
    },
]

POLYSEMY_PROBES: List[Dict[str, str]] = [
    {
        "name": "行 (Bank vs Walk)",
        "char": "行",
        "sent_a": "我下午要去中国银行办理跨境汇款业务",
        "sent_b": "清晨沿着西湖堤岸慢慢步行非常惬意",
    },
    {
        "name": "苹 (Apple Phone vs Fruit)",
        "char": "苹",
        "sent_a": "他刚买了一部最新的苹果手机拍照效果很棒",
        "sent_b": "果园里刚摘下来的红苹果又脆又甜",
    },
    {
        "name": "打 (Play Ball vs Call Phone)",
        "char": "打",
        "sent_a": "周末约了几个老朋友去体育馆打篮球",
        "sent_b": "下班后记得给家里打一通电话报平安",
    },
]

PARAPHRASE_RETRIEVAL_PAIRS: List[Tuple[str, str]] = [
    ("这家初创企业终于拿到了首轮风投", "那间新兴科技公司成功获得天使轮融资"),
    ("连日大雪导致高速公路全线封闭", "持续暴风雪迫使城际快道彻底停运"),
    ("小伙子每天坚持晨跑五公里", "年轻男子日复一日清早慢跑十华里"),
    ("医生叮嘱他按时服药并戒烟酒", "大夫反复提醒患者规律吃药远离烟草烈酒"),
    ("秋天到来时山坡上的树叶染成金黄", "入秋之后漫山遍野的枝叶变得一片灿烂"),
    ("由于电量耗尽笔记本突然自动关机", "电池彻底没电了手提电脑瞬间断电黑屏"),
    ("她把所有积蓄都拿去资助山区儿童", "这位女士倾尽毕生存款帮扶偏远山村孩童"),
    ("这座千年古桥在地震中依然完好无损", "经历强震袭击后历史悠久的石拱桥毫发未伤"),
    ("厨师熟练地把蔬菜切成细丝下锅翻炒", "大厨麻利地将青菜切丝倒入热油锅快炒"),
    ("深夜图书馆里只剩下几盏孤灯亮着", "午夜时分阅览室唯有寥寥数盏台灯仍未熄灭"),
]

EXTRA_CROSS_LINGUAL_PROBES: List[Dict[str, str]] = [
    {
        "name": "Daily Weather",
        "zh": "今天清晨海边起雾，远处灯塔若隐若现",
        "en": "Fog rolled over the coast early this morning, making the distant lighthouse barely visible.",
    },
    {
        "name": "Science / AI",
        "zh": "科学家通过望远镜观测到一颗遥远的系外行星",
        "en": "Scientists observed a distant exoplanet through the telescope.",
    },
    {
        "name": "Economy / Market",
        "zh": "央行宣布下调基准利率以刺激消费增长",
        "en": "The central bank announced a benchmark interest rate cut to stimulate consumer growth.",
    },
]

CURATED_NEXT_CLAUSE_PAIRS: List[Tuple[str, str]] = [
    ("窗外突然乌云密布狂风大作", "没过几分钟倾盆大雨便砸落在玻璃上"),
    ("闹钟在清晨六点准时响起", "她揉了揉惺忪睡眼起身洗漱"),
    ("主裁判吹响了终场哨声", "看台上数万名球迷瞬间沸腾欢呼"),
    ("厨师往滚烫的铁锅里倒进花生油", "紧接着下入姜蒜爆出诱人香气"),
    ("旅客匆忙拖着行李冲进检票口", "好在赶在列车关门前顺利登上车厢"),
    ("研究员反复核对了三遍实验数据", "确认误差在阈值内后才提交论文"),
    ("停电后整栋写字楼陷入漆黑", "走廊尽头的应急照明灯随即亮起"),
    ("股票开盘后连续触及跌停板", "不少散户陷入恐慌开始抛售持仓"),
]


# =====================================================================================================
# 1. Precision, Sync, Serialization & Tokenization Utilities
# =====================================================================================================


def _fp32_autocast_ctx(device_type: str):
    if device_type in ("cuda", "cpu", "mps", "xpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return _sanitize_for_json(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _tokenize_texts_to_tensor(
    texts: Sequence[str],
    tokenizer: Any,
    max_seq_len: int,
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenizes `texts` with `add_special_tokens=True` (matching Phase 1 v3 training dataloaders),
    truncates to `max_seq_len`, pads to batch max length with `pad_token_id`, and returns
    `(input_ids[B, L], attention_mask[B, L])` on `device`.
    """
    encoded_list: List[List[int]] = []
    for txt in texts:
        s = str(txt)
        if hasattr(tokenizer, "encode"):
            try:
                ids = list(tokenizer.encode(s, add_special_tokens=True))[:max_seq_len]
            except TypeError:
                ids = list(tokenizer.encode(s))[:max_seq_len]
        else:
            out = tokenizer([s], padding=False, truncation=True, max_length=max_seq_len)
            ids = list(out["input_ids"][0])
        if not ids:
            ids = [int(pad_token_id)]
        encoded_list.append(ids)

    max_len = max(len(seq) for seq in encoded_list) if encoded_list else 1
    bsz = len(encoded_list)
    ids_tensor = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    for row_i, seq in enumerate(encoded_list):
        ids_tensor[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    ids_tensor = ids_tensor.to(device=device, dtype=torch.long)
    mask_tensor = (ids_tensor != int(pad_token_id)).to(device=device, dtype=torch.float32)
    return ids_tensor, mask_tensor


def _find_subsequence_indices(seq: Sequence[int], sub: Sequence[int]) -> List[int]:
    if not sub or len(sub) > len(seq):
        return []
    m = len(sub)
    for i in range(len(seq) - m + 1):
        if list(seq[i : i + m]) == list(sub):
            return list(range(i, i + m))
    return []


# =====================================================================================================
# 2. Checkpoint Resolution & Bundle Loading
# =====================================================================================================


def _has_p1_v3_student_weights(folder: str) -> bool:
    if not folder or not os.path.isdir(folder):
        return False
    return any(
        os.path.isfile(os.path.join(folder, fn)) and os.path.getsize(os.path.join(folder, fn)) > 0
        for fn in STUDENT_WEIGHT_CANDIDATES
    )


def _read_p1_v3_step_hint(folder: str) -> int:
    dl_path = os.path.join(folder, "dataloader.json")
    if os.path.isfile(dl_path) and os.path.getsize(dl_path) > 0:
        try:
            with open(dl_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and meta.get("global_step") is not None:
                return int(meta["global_step"])
        except Exception:
            pass

    stats_path = os.path.join(folder, "char_subspace_stats.pt")
    if os.path.isfile(stats_path) and os.path.getsize(stats_path) > 0:
        try:
            st = _torch_load_compat(stats_path, map_location="cpu")
            if isinstance(st, dict) and st.get("global_step") is not None:
                return int(st["global_step"])
        except Exception:
            pass

    m = re.search(r"(?:^|_)step_(\d+)$", os.path.basename(os.path.normpath(folder)))
    return int(m.group(1)) if m else 0


def resolve_p1_v3_checkpoint_dir(ckpt_dir: str) -> str:
    """
    Resolves either a direct Phase 1 v3 checkpoint directory containing
    `phase1_v3_charencoder.safetensors` / `student.safetensors` / `student.pt`,
    or a parent directory by choosing the valid child checkpoint with the highest
    `global_step` (preferring regular / `*_best` over emergency checkpoints on ties).
    """
    if not ckpt_dir:
        raise FileNotFoundError("Phase 1 v3 checkpoint path is empty.")

    cand = ckpt_dir
    if not os.path.exists(cand):
        ws_cand = os.path.join(PROJECT_ROOT, cand)
        if os.path.exists(ws_cand):
            cand = ws_cand

    if not os.path.exists(cand):
        raise FileNotFoundError(f"Phase 1 v3 checkpoint path does not exist: {ckpt_dir}")

    if _has_p1_v3_student_weights(cand):
        return os.path.abspath(cand)

    if not os.path.isdir(cand):
        raise FileNotFoundError(f"Phase 1 v3 checkpoint path is not a directory: {ckpt_dir}")

    candidates: List[Tuple[int, int, int, str]] = []
    for entry in sorted(os.listdir(cand)):
        child = os.path.join(cand, entry)
        if not _has_p1_v3_student_weights(child):
            continue
        is_emerg = (
            entry.endswith("_latest_emergency")
            or entry.endswith("_emergency")
            or entry == "latest_emergency"
        )
        is_best = entry == "best" or entry.endswith("_best")
        step_val = _read_p1_v3_step_hint(child)
        non_emerg_rank = 0 if is_emerg else 1
        best_tie_rank = 1 if is_best else 0
        candidates.append((step_val, non_emerg_rank, best_tie_rank, os.path.abspath(child)))

    if not candidates:
        raise FileNotFoundError(
            f"No valid Phase 1 v3 checkpoint ({', '.join(STUDENT_WEIGHT_CANDIDATES)}) found under: {cand}"
        )

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return candidates[-1][3]


def _load_p1_v3_raw_state_dict(ckpt_dir: str) -> Tuple[Dict[str, torch.Tensor], str]:
    for fn in STUDENT_WEIGHT_CANDIDATES:
        path = os.path.join(ckpt_dir, fn)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            if fn.endswith(".pt"):
                sd = _torch_load_compat(path, map_location="cpu")
            else:
                sd = load_safetensors_file(path, device="cpu")
            if isinstance(sd, dict):
                return sd, path
    raise FileNotFoundError(f"No readable Phase 1 v3 student weight file found under: {ckpt_dir}")


def _infer_p1_v3_arch_from_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    inferred: Dict[str, Any] = {}
    if "tok_emb.weight" in sd:
        inferred["vocab_size"] = int(sd["tok_emb.weight"].shape[0])
        inferred["d_model"] = int(sd["tok_emb.weight"].shape[1])

    if "char_subspace_proj.weight" in sd:
        inferred["d_sub"] = int(sd["char_subspace_proj.weight"].shape[0])
        inferred.setdefault("d_model", int(sd["char_subspace_proj.weight"].shape[1]))

    layer_indices: List[int] = []
    for k in sd.keys():
        m = re.match(r"^layers\.(\d+)\.", k)
        if m:
            layer_indices.append(int(m.group(1)))
    if layer_indices:
        inferred["n_layers"] = max(layer_indices) + 1

    if "layers.0.rope.inv_freq" in sd and "d_model" in inferred:
        head_dim = int(sd["layers.0.rope.inv_freq"].shape[0]) * 2
        if head_dim > 0 and inferred["d_model"] % head_dim == 0:
            inferred["n_heads"] = inferred["d_model"] // head_dim

    if "holo_pooler.holo_dict" in sd:
        ns, scd, zd = sd["holo_pooler.holo_dict"].shape
        inferred["num_slots"] = int(ns)
        inferred["slot_code_dim"] = int(scd)
        inferred["z_dim"] = int(zd)
    elif "holo_pooler.glob_lin.weight" in sd:
        inferred["z_dim"] = int(sd["holo_pooler.glob_lin.weight"].shape[0])

    if "holo_pooler.pos_mlp.0.weight" in sd:
        inferred["num_pos_freqs"] = max(1, int(sd["holo_pooler.pos_mlp.0.weight"].shape[1]) // 2)

    if "slot_code_dim" in inferred:
        scd = int(inferred["slot_code_dim"])
        if scd % 4 == 0:
            inferred["slot_attn_heads"] = 4
        elif scd % 2 == 0:
            inferred["slot_attn_heads"] = 2
        else:
            inferred["slot_attn_heads"] = 1

    return inferred


def _resolve_optional_teacher_dir(teacher_ckpt_dir: Optional[str]) -> Optional[str]:
    if not teacher_ckpt_dir or not str(teacher_ckpt_dir).strip():
        return None
    cand = str(teacher_ckpt_dir).strip()
    if not os.path.exists(cand):
        ws_cand = os.path.join(PROJECT_ROOT, cand)
        if os.path.exists(ws_cand):
            cand = ws_cand
        else:
            return None
    resolved = resolve_phase0_v4_teacher_checkpoint(cand)
    required = ("sense_fuser.pt", "god_encoder_v4.pt", "god_unfolder_v4.pt")
    if os.path.isdir(resolved) and all(
        os.path.isfile(os.path.join(resolved, fn)) and os.path.getsize(os.path.join(resolved, fn)) > 0
        for fn in required
    ):
        return os.path.abspath(resolved)
    return None


def load_p1_v3_bundle(
    ckpt_dir: str,
    teacher_ckpt_dir: Optional[str],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Resolves and loads a Phase 1 v3 checkpoint bundle strictly in read-only FP32 eval mode:
      - `HolographicCharEncoderV3CUDA` (with state-dict shape fallback for compact models)
      - Optional `CharSubspaceAnchorHeadCUDA` (if `char_anchor_head.pt` exists)
      - Optional frozen Phase 0 v4 teacher bundle (gracefully `None` if missing/omitted)
      - Metadata (`global_step`, `health_metrics`, `training_args`, `arch`, `param_count`)
    """
    resolved_dir = resolve_p1_v3_checkpoint_dir(ckpt_dir)

    stats_meta: Dict[str, Any] = {}
    stats_arch: Dict[str, Any] = {}
    saved_health: Dict[str, float] = {}
    stats_path = os.path.join(resolved_dir, "char_subspace_stats.pt")
    if os.path.isfile(stats_path) and os.path.getsize(stats_path) > 0:
        loaded_st = _torch_load_compat(stats_path, map_location="cpu")
        if isinstance(loaded_st, dict):
            stats_meta = loaded_st
            if isinstance(loaded_st.get("arch_config"), dict):
                stats_arch = dict(loaded_st["arch_config"])
            if isinstance(loaded_st.get("health_metrics"), dict):
                saved_health = {k: float(v) for k, v in loaded_st["health_metrics"].items()}

    train_args: Dict[str, Any] = {}
    ta_path = os.path.join(resolved_dir, "training_args.json")
    if os.path.isfile(ta_path) and os.path.getsize(ta_path) > 0:
        try:
            with open(ta_path, "r", encoding="utf-8") as f:
                loaded_ta = json.load(f)
            if isinstance(loaded_ta, dict):
                train_args = loaded_ta
        except Exception:
            pass

    dl_meta: Dict[str, Any] = {}
    dl_path = os.path.join(resolved_dir, "dataloader.json")
    if os.path.isfile(dl_path) and os.path.getsize(dl_path) > 0:
        try:
            with open(dl_path, "r", encoding="utf-8") as f:
                loaded_dl = json.load(f)
            if isinstance(loaded_dl, dict):
                dl_meta = loaded_dl
        except Exception:
            pass

    raw_sd, weight_path = _load_p1_v3_raw_state_dict(resolved_dir)
    inferred = _infer_p1_v3_arch_from_state_dict(raw_sd)

    ta_alias_map = {
        "d_model": "student_d_model",
        "n_heads": "student_n_heads",
        "n_layers": "student_n_layers",
        "d_sub": "student_d_sub",
    }

    def _pick_shape(key: str, default: Any) -> Any:
        # Prefer tensor-verified shapes from state dict first, then arch_config, then training_args
        if key in inferred and inferred[key] is not None:
            return inferred[key]
        if key in stats_arch and stats_arch[key] is not None:
            return stats_arch[key]
        if key in stats_meta and stats_meta[key] is not None:
            return stats_meta[key]
        ta_key = ta_alias_map.get(key, key)
        if ta_key in train_args and train_args[ta_key] is not None:
            return train_args[ta_key]
        return default

    def _pick_meta(key: str, default: Any) -> Any:
        if key in stats_arch and stats_arch[key] is not None:
            return stats_arch[key]
        if key in stats_meta and stats_meta[key] is not None:
            return stats_meta[key]
        ta_key = ta_alias_map.get(key, key)
        if ta_key in train_args and train_args[ta_key] is not None:
            return train_args[ta_key]
        if key in inferred and inferred[key] is not None:
            return inferred[key]
        return default

    vocab_size = int(_pick_shape("vocab_size", 8000))
    d_model = int(_pick_shape("d_model", 1024))
    n_heads = int(_pick_shape("n_heads", 8))
    n_layers = int(_pick_shape("n_layers", 6))
    z_dim = int(_pick_shape("z_dim", 1024))
    d_sub = int(_pick_shape("d_sub", 32))
    num_slots = int(_pick_shape("num_slots", 32))
    slot_code_dim = int(_pick_shape("slot_code_dim", 64))
    num_pos_freqs = int(_pick_shape("num_pos_freqs", 8))
    slot_attn_heads = int(_pick_meta("slot_attn_heads", 4))
    if slot_code_dim % max(slot_attn_heads, 1) != 0:
        slot_attn_heads = int(inferred.get("slot_attn_heads", 1))
    max_seq_len = int(_pick_meta("max_seq_len", 256))
    pad_token_id = int(_pick_meta("pad_token_id", 256))
    sphere_scale = bool(_pick_meta("sphere_scale", True))

    student = HolographicCharEncoderV3CUDA(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=max_seq_len,
        z_dim=z_dim,
        d_sub=d_sub,
        pad_token_id=pad_token_id,
        num_slots=num_slots,
        slot_code_dim=slot_code_dim,
        num_pos_freqs=num_pos_freqs,
        slot_attn_heads=slot_attn_heads,
        sphere_scale=sphere_scale,
    )

    try:
        student.load_state_dict(raw_sd, strict=True)
    except RuntimeError:
        load_mlx_safetensors_into_torch(student, weight_path)

    student = student.float().to(device).eval()
    for p in student.parameters():
        p.requires_grad_(False)

    char_anchor_head: Optional[CharSubspaceAnchorHeadCUDA] = None
    ca_path = os.path.join(resolved_dir, "char_anchor_head.pt")
    if os.path.isfile(ca_path) and os.path.getsize(ca_path) > 0:
        ca_sd = _torch_load_compat(ca_path, map_location="cpu")
        if isinstance(ca_sd, dict) and "char_prototypes" in ca_sd:
            ca_vocab, ca_dsub = ca_sd["char_prototypes"].shape
            char_anchor_head = CharSubspaceAnchorHeadCUDA(
                d_sub=int(ca_dsub),
                vocab_size=int(ca_vocab),
            )
            char_anchor_head.load_state_dict(ca_sd, strict=True)
            char_anchor_head = char_anchor_head.float().to(device).eval()
            for p in char_anchor_head.parameters():
                p.requires_grad_(False)

    global_step = _read_p1_v3_step_hint(resolved_dir)
    if dl_meta.get("global_step") is not None:
        global_step = int(dl_meta["global_step"])
    elif stats_meta.get("global_step") is not None:
        global_step = int(stats_meta["global_step"])

    # Optional frozen Phase 0 v4 teacher bundle
    teacher_bundle: Optional[Dict[str, Any]] = None
    teacher_status = "disabled"
    resolved_teacher = _resolve_optional_teacher_dir(teacher_ckpt_dir)
    if teacher_ckpt_dir and str(teacher_ckpt_dir).strip():
        if resolved_teacher is not None:
            try:
                tb = load_frozen_phase0_v4_teacher(resolved_teacher, device=device)
                if int(tb["arch"]["z_dim"]) != z_dim:
                    teacher_status = (
                        f"dim_mismatch(teacher_z_dim={tb['arch']['z_dim']} != student_z_dim={z_dim})"
                    )
                    print(f"⚠️  [Teacher] Skipping teacher bundle due to {teacher_status}")
                else:
                    teacher_bundle = tb
                    teacher_status = f"loaded(step={tb['global_step']}, dir={resolved_teacher})"
            except Exception as exc:
                teacher_status = f"load_error({type(exc).__name__}: {exc})"
                print(f"⚠️  [Teacher] Failed to load Phase 0 v4 teacher: {teacher_status}")
        else:
            teacher_status = f"not_found({teacher_ckpt_dir})"
            print(f"⚠️  [Teacher] Phase 0 v4 teacher checkpoint not found: {teacher_ckpt_dir} (continuing without teacher)")

    param_count = int(sum(p.numel() for p in student.parameters()))
    slot_fuse_scale = (
        float(student.holo_pooler.slot_fuse_scale.detach().float().item())
        if hasattr(student.holo_pooler, "slot_fuse_scale")
        else 0.0
    )

    return {
        "ckpt_dir": resolved_dir,
        "weight_path": weight_path,
        "global_step": global_step,
        "param_count": param_count,
        "slot_fuse_scale": slot_fuse_scale,
        "health_metrics": saved_health,
        "training_args": train_args,
        "arch": student.get_config(),
        "student": student,
        "char_anchor_head": char_anchor_head,
        "teacher_bundle": teacher_bundle,
        "teacher_status": teacher_status,
    }


# =====================================================================================================
# 3. Section 0: Metadata & Speed Benchmark
# =====================================================================================================


@torch.no_grad()
def run_section_0_metadata_and_speed(
    bundle: Dict[str, Any],
    texts: Sequence[str],
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    student: HolographicCharEncoderV3CUDA = bundle["student"]
    arch = bundle["arch"]
    max_seq_len = int(arch["max_seq_len"])
    pad_id = int(arch["pad_token_id"])

    single_text = [str(texts[0]) if texts else "小猫一直在院子里追逐那只灰老鼠"]
    b32_n = min(32, max(1, len(texts)))
    batch_texts = [str(texts[i % len(texts)]) for i in range(b32_n)] if texts else single_text * 32

    x_single, m_single = _tokenize_texts_to_tensor(single_text, tokenizer, max_seq_len, pad_id, device)
    x_batch, m_batch = _tokenize_texts_to_tensor(batch_texts, tokenizer, max_seq_len, pad_id, device)

    with _fp32_autocast_ctx(device.type):
        for _ in range(2):
            _ = student.encode_dual(x_single, m_single)
            _ = student.encode_dual(x_batch, m_batch)
        _sync_device(device)

        n_single_runs = 8
        t0 = time.perf_counter()
        for _ in range(n_single_runs):
            _ = student.encode_dual(x_single, m_single)
        _sync_device(device)
        single_ms = ((time.perf_counter() - t0) * 1000.0) / float(n_single_runs)

        n_batch_runs = 5
        t1 = time.perf_counter()
        for _ in range(n_batch_runs):
            _ = student.encode_dual(x_batch, m_batch)
        _sync_device(device)
        batch_ms = ((time.perf_counter() - t1) * 1000.0) / float(n_batch_runs)

    clauses_per_sec = (float(b32_n) / max(batch_ms / 1000.0, 1e-9))

    return {
        "ckpt_dir": bundle["ckpt_dir"],
        "global_step": int(bundle["global_step"]),
        "param_count": int(bundle["param_count"]),
        "param_millions": float(bundle["param_count"]) / 1e6,
        "slot_fuse_scale": float(bundle["slot_fuse_scale"]),
        "arch": dict(arch),
        "has_char_anchor_head": bundle["char_anchor_head"] is not None,
        "teacher_status": bundle["teacher_status"],
        "has_teacher_unfolder": (
            bundle["teacher_bundle"] is not None
            and bundle["teacher_bundle"].get("god_unfolder_v4") is not None
        ),
        "has_teacher_next_head": (
            bundle["teacher_bundle"] is not None
            and bundle["teacher_bundle"].get("next_clause_head") is not None
        ),
        "saved_health_metrics": dict(bundle["health_metrics"]),
        "speed_single_ms": float(single_ms),
        "speed_batch_n": int(b32_n),
        "speed_batch32_ms": float(batch_ms),
        "speed_batch32_clauses_per_sec": float(clauses_per_sec),
    }


def print_section_0_report(s0: Dict[str, Any], device: torch.device) -> None:
    print("\n" + "=" * 100)
    print("📋 [Section 0] Phase 1 v3 Checkpoint Metadata & Speed Benchmark")
    print("=" * 100)
    arch = s0["arch"]
    print(
        f"  • Checkpoint    : {s0['ckpt_dir']}\n"
        f"  • Global Step   : {s0['global_step']:,} | Params={s0['param_millions']:.2f}M ({s0['param_count']:,}) | "
        f"Device={device}\n"
        f"  • Architecture  : vocab={arch['vocab_size']} | d_model={arch['d_model']} | "
        f"layers={arch['n_layers']}x{arch['n_heads']}h | z_dim={arch['z_dim']} | d_sub={arch['d_sub']} | "
        f"slots={arch['num_slots']}x{arch['slot_code_dim']} | slot_fuse_scale={s0['slot_fuse_scale']:.3f}\n"
        f"  • Aux Modules   : char_anchor_head={'YES' if s0['has_char_anchor_head'] else 'NO'} | "
        f"P0 v4 Teacher={s0['teacher_status']}"
    )
    hm = s0.get("saved_health_metrics") or {}
    if hm:
        hm_keys = (
            "z_god_cos",
            "relational_spearman",
            "l1_gate_acc",
            "l2_gate_acc",
            "l2_pos_mae",
            "role_swap_max_delta_pos",
            "subspace_pc1_var_ratio",
            "subspace_participation_ratio",
            "subspace_char_top1_acc",
            "next_fwd_vs_rev_acc",
        )
        parts = [f"{k}={hm[k]:.4f}" for k in hm_keys if k in hm]
        if parts:
            print(f"  • Saved Health  : {' | '.join(parts)}")
    print(
        f"  • Latency (FP32): single={s0['speed_single_ms']:.2f} ms | "
        f"batch-{s0['speed_batch_n']}={s0['speed_batch32_ms']:.2f} ms "
        f"({s0['speed_batch32_clauses_per_sec']:.1f} clauses/s)"
    )


# =====================================================================================================
# 4. Section 1: Gate 1 — 32-D Vocal-Cord Subspace Audit (+ Pool Student Encoding)
# =====================================================================================================


@torch.no_grad()
def run_section_1_gate1_vocal_cord(
    bundle: Dict[str, Any],
    texts: Sequence[str],
    tokenizer: Any,
    batch_size: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    """
    Encodes the entire clause pool ONCE in FP32 (`z_god_cpu`, `z_unit_cpu`), while auditing Gate 1:
      - Exact 32-D subspace covariance eigenvalues on CPU FP32 (`PC1%`, `PR`)
      - Token-level `subspace_char_top1_acc` (`char_anchor_head` or prototype centroid fallback)
      - Stiefel orthogonality error `||W W^T - I||_F`
      - Exact `<PAD>` auto-mask vs explicit-mask & trailing-pad invariance
      - String reconstruction probes & polysemy orthogonal decoupling probes
    """
    student: HolographicCharEncoderV3CUDA = bundle["student"]
    char_anchor_head: Optional[CharSubspaceAnchorHeadCUDA] = bundle["char_anchor_head"]
    arch = bundle["arch"]
    z_dim = int(arch["z_dim"])
    d_sub = int(arch["d_sub"])
    max_seq_len = int(arch["max_seq_len"])
    pad_id = int(arch["pad_token_id"])
    n_total = len(texts)

    z_god_cpu = torch.empty((n_total, z_dim), dtype=torch.float32, device="cpu")

    sum_h = torch.zeros((d_sub,), dtype=torch.float64, device="cpu")
    sum_hh = torch.zeros((d_sub, d_sub), dtype=torch.float64, device="cpu")
    total_valid_tokens = 0
    correct_tokens = 0

    # Fallback storage only when `char_anchor_head` is absent
    fallback_h_chunks: List[torch.Tensor] = []
    fallback_tok_chunks: List[torch.Tensor] = []

    t0 = time.perf_counter()
    with _fp32_autocast_ctx(device.type):
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch_texts = texts[start:end]
            input_ids, attn_mask = _tokenize_texts_to_tensor(
                batch_texts, tokenizer, max_seq_len=max_seq_len, pad_token_id=pad_id, device=device
            )
            dual = student.encode_dual(input_ids, attn_mask, return_hidden=False)
            z_b = dual["z_god"].float()
            h_sub_b = dual["h_sub"].float()

            z_god_cpu[start:end].copy_(z_b.cpu())

            valid_mask = attn_mask > 0
            n_val = int(valid_mask.sum().item())
            if n_val > 0:
                h_valid = h_sub_b[valid_mask]
                tok_valid = input_ids[valid_mask].long()

                h_cpu64 = h_valid.detach().cpu().to(dtype=torch.float64)
                sum_h += h_cpu64.sum(dim=0)
                sum_hh += h_cpu64.T @ h_cpu64
                total_valid_tokens += n_val

                if char_anchor_head is not None:
                    tok_clamped = tok_valid.clamp(min=0, max=char_anchor_head.vocab_size - 1)
                    step_tok = max(int(getattr(char_anchor_head, "chunk_tokens", 4096)), 1)
                    for s_tok in range(0, n_val, step_tok):
                        logits_c = char_anchor_head(h_valid[s_tok : s_tok + step_tok])
                        correct_tokens += int(
                            (logits_c.argmax(dim=-1) == tok_clamped[s_tok : s_tok + step_tok])
                            .sum()
                            .item()
                        )
                else:
                    fallback_h_chunks.append(F.normalize(h_valid.detach().cpu().float(), p=2, dim=-1))
                    fallback_tok_chunks.append(tok_valid.detach().cpu())

    encode_seconds = time.perf_counter() - t0
    z_unit_cpu = F.normalize(z_god_cpu, p=2, dim=-1, eps=1e-8)

    # 1. Exact CPU FP32 eigvalsh for 32-D subspace isotropy
    if total_valid_tokens > 2:
        mean_h = sum_h / float(total_valid_tokens)
        cov_64 = (sum_hh - float(total_valid_tokens) * torch.outer(mean_h, mean_h)) / float(
            max(total_valid_tokens - 1, 1)
        )
        cov_32 = (0.5 * (cov_64 + cov_64.T)).to(dtype=torch.float32, device="cpu")
        eigvals = torch.linalg.eigvalsh(cov_32).clamp(min=0.0)
        eig_sum = eigvals.sum().clamp(min=1e-12)
        subspace_pc1_var_ratio = float((eigvals[-1] / eig_sum).item())
        subspace_pr = float(((eig_sum**2) / eigvals.pow(2).sum().clamp(min=1e-12)).item())
    else:
        subspace_pc1_var_ratio = 1.0 / float(max(d_sub, 1))
        subspace_pr = float(d_sub)

    # 2. Token-level character Top-1 accuracy
    if char_anchor_head is not None:
        char_top1_source = "char_anchor_head"
        subspace_char_top1_acc = (
            float(correct_tokens) / float(total_valid_tokens) if total_valid_tokens > 0 else 0.0
        )
    elif fallback_h_chunks:
        char_top1_source = "prototype_centroid"
        h_all = torch.cat(fallback_h_chunks, dim=0)
        tok_all = torch.cat(fallback_tok_chunks, dim=0)
        unique_ids, inv_idx = torch.unique(tok_all, return_inverse=True)
        centroids = torch.zeros((unique_ids.numel(), d_sub), dtype=torch.float32)
        centroids.index_add_(0, inv_idx, h_all)
        centroids = F.normalize(centroids, p=2, dim=-1, eps=1e-8)
        corr = 0
        step_c = 8192
        for s in range(0, h_all.size(0), step_c):
            sims = h_all[s : s + step_c] @ centroids.T
            preds = unique_ids[sims.argmax(dim=-1)]
            corr += int((preds == tok_all[s : s + step_c]).sum().item())
        subspace_char_top1_acc = float(corr) / float(max(h_all.size(0), 1))
        del h_all, tok_all
    else:
        char_top1_source = "none"
        subspace_char_top1_acc = 0.0

    # 3. Stiefel orthogonality error ||W W^T - I||_F (CPU FP32)
    w_sub = student.char_subspace_proj.weight.detach().float().cpu()
    gram_w = w_sub @ w_sub.T
    eye_sub = torch.eye(d_sub, dtype=torch.float32)
    stiefel_ortho_fro_err = float(torch.linalg.norm(gram_w - eye_sub, ord="fro").item())
    stiefel_max_abs_err = float((gram_w - eye_sub).abs().max().item())

    # 4. Exact <PAD> invariance check (auto-mask vs explicit-mask + trailing <PAD>)
    pad_probe_n = min(16, max(1, n_total))
    pad_texts = texts[:pad_probe_n]
    x_pad_test, m_pad_test = _tokenize_texts_to_tensor(
        pad_texts, tokenizer, max_seq_len=max_seq_len, pad_token_id=pad_id, device=device
    )
    with _fp32_autocast_ctx(device.type):
        dual_auto = student.encode_dual(x_pad_test, None, return_hidden=True)
        dual_expl = student.encode_dual(x_pad_test, m_pad_test, return_hidden=True)
        masked_vs_auto_mask_max_diff = float(
            max(
                (dual_auto["z_god"] - dual_expl["z_god"]).abs().max().item(),
                (dual_auto["s_pool"] - dual_expl["s_pool"]).abs().max().item(),
                (dual_auto["h_sub"] - dual_expl["h_sub"]).abs().max().item(),
                (dual_auto["h_tokens"] - dual_expl["h_tokens"]).abs().max().item(),
            )
        )

        extra_pad = 16
        l_orig = int(x_pad_test.shape[1])
        x_trailing = torch.full(
            (pad_probe_n, min(max_seq_len, l_orig + extra_pad)),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        x_trailing[:, :l_orig] = x_pad_test
        dual_trail = student.encode_dual(x_trailing, None, return_hidden=False)
        trailing_pad_max_diff = float(
            max(
                (dual_auto["z_god"] - dual_trail["z_god"]).abs().max().item(),
                (dual_auto["s_pool"] - dual_trail["s_pool"]).abs().max().item(),
                (dual_auto["h_sub"] - dual_trail["h_sub"][:, :l_orig]).abs().max().item(),
            )
        )

    # 5. Exact string reconstruction probes via 32-D h_sub
    # Build zero-shot fallback vocab table only if char_anchor_head is absent
    fallback_vocab_table: Optional[torch.Tensor] = None
    if char_anchor_head is None:
        with _fp32_autocast_ctx(device.type):
            tok_w = F.normalize(student.tok_emb.weight.detach().float(), p=2, dim=-1, eps=1e-8)
            mean_v = student.char_token_mean.detach().float().to(device=tok_w.device)
            proj_w = student.char_subspace_proj(tok_w - mean_v)
            fallback_vocab_table = F.normalize(proj_w, p=2, dim=-1, eps=1e-8)

    recon_results: List[Dict[str, Any]] = []
    with _fp32_autocast_ctx(device.type):
        for pr in STRING_RECON_PROBES:
            orig_text = pr["text"]
            x_r, m_r = _tokenize_texts_to_tensor(
                [orig_text], tokenizer, max_seq_len=max_seq_len, pad_token_id=pad_id, device=device
            )
            h_sub_r = student.encode_char_subspace(x_r, m_r, center=True).float()[0]
            valid_len = int((m_r[0] > 0).sum().item())
            target_ids = x_r[0, :valid_len]
            h_valid_r = h_sub_r[:valid_len]

            if char_anchor_head is not None:
                logits_r = char_anchor_head(h_valid_r)
                pred_ids = logits_r.argmax(dim=-1)
            else:
                assert fallback_vocab_table is not None
                sims_r = F.normalize(h_valid_r, p=2, dim=-1, eps=1e-8) @ fallback_vocab_table.T
                pred_ids = sims_r.argmax(dim=-1)

            tok_acc = float((pred_ids == target_ids).float().mean().item()) if valid_len > 0 else 0.0
            pred_list = [int(i) for i in pred_ids.detach().cpu().tolist()]
            decoded = (
                tokenizer.decode(pred_list, skip_special_tokens=True)
                if hasattr(tokenizer, "decode")
                else ""
            )
            exact_match = (decoded == orig_text)
            recon_results.append(
                {
                    "category": pr["category"],
                    "orig_text": orig_text,
                    "pred_text": decoded,
                    "num_tokens": valid_len,
                    "token_acc": tok_acc,
                    "exact_match": exact_match,
                }
            )

    recon_mean_tok_acc = float(np.mean([r["token_acc"] for r in recon_results])) if recon_results else 0.0
    recon_exact_rate = (
        float(np.mean([1.0 if r["exact_match"] else 0.0 for r in recon_results]))
        if recon_results
        else 0.0
    )

    # 6. Polysemy orthogonal decoupling probes (32-D char cos vs 1024-D context hidden cos vs z_god cos)
    polysemy_results: List[Dict[str, Any]] = []
    with _fp32_autocast_ctx(device.type):
        for pr in POLYSEMY_PROBES:
            ch = pr["char"]
            sent_a = pr["sent_a"]
            sent_b = pr["sent_b"]
            ch_ids = (
                list(tokenizer.encode(ch, add_special_tokens=False))
                if hasattr(tokenizer, "encode")
                else []
            )

            x_ab, m_ab = _tokenize_texts_to_tensor(
                [sent_a, sent_b], tokenizer, max_seq_len=max_seq_len, pad_token_id=pad_id, device=device
            )
            dual_ab = student.encode_dual(x_ab, m_ab, return_hidden=True)
            z_a = dual_ab["z_god"][0].float()
            z_b = dual_ab["z_god"][1].float()
            z_cos = float(F.cosine_similarity(z_a.unsqueeze(0), z_b.unsqueeze(0), dim=-1).item())

            seq_a = x_ab[0, : int((m_ab[0] > 0).sum().item())].detach().cpu().tolist()
            seq_b = x_ab[1, : int((m_ab[1] > 0).sum().item())].detach().cpu().tolist()
            pos_a = _find_subsequence_indices(seq_a, ch_ids)
            pos_b = _find_subsequence_indices(seq_b, ch_ids)

            if pos_a and pos_b:
                sub_a = dual_ab["h_sub"][0, pos_a].float().mean(dim=0)
                sub_b = dual_ab["h_sub"][1, pos_b].float().mean(dim=0)
                hid_a = dual_ab["h_tokens"][0, pos_a].float().mean(dim=0)
                hid_b = dual_ab["h_tokens"][1, pos_b].float().mean(dim=0)
                sub32_cos = float(F.cosine_similarity(sub_a.unsqueeze(0), sub_b.unsqueeze(0), dim=-1).item())
                hid1024_cos = float(F.cosine_similarity(hid_a.unsqueeze(0), hid_b.unsqueeze(0), dim=-1).item())
            else:
                sub32_cos = 0.0
                hid1024_cos = 0.0

            polysemy_results.append(
                {
                    "name": pr["name"],
                    "char": ch,
                    "sent_a": sent_a,
                    "sent_b": sent_b,
                    "sub32_cos": sub32_cos,
                    "hidden1024_cos": hid1024_cos,
                    "z_god_cos": z_cos,
                    "decoupling_gap": sub32_cos - hid1024_cos,
                }
            )

    mean_poly_sub32_cos = (
        float(np.mean([p["sub32_cos"] for p in polysemy_results])) if polysemy_results else 0.0
    )
    mean_poly_hid1024_cos = (
        float(np.mean([p["hidden1024_cos"] for p in polysemy_results])) if polysemy_results else 0.0
    )
    mean_poly_gap = mean_poly_sub32_cos - mean_poly_hid1024_cos

    s1 = {
        "pool_size": n_total,
        "total_valid_tokens": total_valid_tokens,
        "encode_seconds": encode_seconds,
        "char_top1_source": char_top1_source,
        "subspace_char_top1_acc": subspace_char_top1_acc,
        "subspace_pc1_var_ratio": subspace_pc1_var_ratio,
        "subspace_participation_ratio": subspace_pr,
        "stiefel_ortho_fro_err": stiefel_ortho_fro_err,
        "stiefel_max_abs_err": stiefel_max_abs_err,
        "masked_vs_auto_mask_max_diff": masked_vs_auto_mask_max_diff,
        "trailing_pad_max_diff": trailing_pad_max_diff,
        "string_recon_probes": recon_results,
        "string_recon_mean_token_acc": recon_mean_tok_acc,
        "string_recon_exact_rate": recon_exact_rate,
        "polysemy_probes": polysemy_results,
        "polysemy_mean_sub32_cos": mean_poly_sub32_cos,
        "polysemy_mean_hidden1024_cos": mean_poly_hid1024_cos,
        "polysemy_mean_decoupling_gap": mean_poly_gap,
    }
    return s1, z_god_cpu, z_unit_cpu


def print_section_1_report(s1: Dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print("🎙️  [Section 1] Gate 1 — 32-D Vocal-Cord Subspace Audit")
    print("=" * 100)
    print(
        f"  • Pool Audit    : N={s1['pool_size']:,} clauses | {s1['total_valid_tokens']:,} valid tokens "
        f"({s1['encode_seconds']:.2f}s)\n"
        f"  • Char Top-1    : {s1['subspace_char_top1_acc']*100:.2f}% (source={s1['char_top1_source']}) | "
        f"PR={s1['subspace_participation_ratio']:.2f} | PC1={s1['subspace_pc1_var_ratio']*100:.2f}%\n"
        f"  • Stiefel Ortho : ||W W^T - I||_F={s1['stiefel_ortho_fro_err']:.5f} "
        f"(max_abs={s1['stiefel_max_abs_err']:.5f})\n"
        f"  • <PAD> Safety  : auto_vs_explicit_diff={s1['masked_vs_auto_mask_max_diff']:.2e} | "
        f"trailing_pad_diff={s1['trailing_pad_max_diff']:.2e}"
    )

    print(
        f"\n  ▶ Exact String Reconstruction Probes "
        f"(TokenAcc={s1['string_recon_mean_token_acc']*100:.2f}%, Exact={s1['string_recon_exact_rate']*100:.0f}%):"
    )
    for r in s1["string_recon_probes"]:
        tag = "EXACT" if r["exact_match"] else "DIFF "
        print(f"    [{tag}] ({r['category']:<17s}) tok_acc={r['token_acc']*100:6.2f}% | {r['orig_text']}")
        if not r["exact_match"]:
            print(f"           Pred: {r['pred_text']}")

    print(
        f"\n  ▶ Polysemy Orthogonal Decoupling "
        f"(Mean 32D={s1['polysemy_mean_sub32_cos']:.4f} vs 1024D={s1['polysemy_mean_hidden1024_cos']:.4f} "
        f"| Gap={s1['polysemy_mean_decoupling_gap']:+.4f}):"
    )
    for p in s1["polysemy_probes"]:
        print(
            f"    • {p['name']:<28s} | 32D_char_cos={p['sub32_cos']:.4f} | "
            f"1024D_ctx_cos={p['hidden1024_cos']:.4f} | z_god_cos={p['z_god_cos']:.4f} | "
            f"gap={p['decoupling_gap']:+.4f}"
        )


# =====================================================================================================
# 5. Section 2: Gate 2A — 1024-D Holographic Pool Geometry & Teacher / SONAR Alignment
# =====================================================================================================


def _try_load_base5_teachers_optional(
    config_file: str,
    emb_dir: str,
    pool_size: int,
    expected_base_dims: Optional[Sequence[int]],
) -> Tuple[Optional[List[str]], Optional[List[np.ndarray]], str]:
    try:
        eff_cfg = config_file
        if eff_cfg and not os.path.exists(eff_cfg):
            ws_cfg = os.path.join(PROJECT_ROOT, eff_cfg)
            if os.path.exists(ws_cfg):
                eff_cfg = ws_cfg
        eff_emb = emb_dir
        if eff_emb and not os.path.exists(eff_emb):
            ws_emb = os.path.join(PROJECT_ROOT, eff_emb)
            if os.path.exists(ws_emb):
                eff_emb = ws_emb
        names, slices, loaded_n = load_teacher_pool_memory_safe(
            config_file=eff_cfg,
            npz_dir=eff_emb,
            pool_size=pool_size,
        )
        if loaded_n < pool_size:
            return None, None, f"insufficient_rows({loaded_n} < {pool_size})"
        got_dims = [int(a.shape[1]) for a in slices]
        if expected_base_dims is not None and list(got_dims) != [int(d) for d in expected_base_dims]:
            return None, None, f"dim_mismatch(got={got_dims}, expected={list(expected_base_dims)})"
        slices = [np.ascontiguousarray(a[:pool_size], dtype=np.float32) for a in slices]
        return names, slices, "loaded_5_teachers"
    except Exception as exc:
        return None, None, f"absent_or_unreadable({type(exc).__name__})"


def _accumulate_unfold_vs_gt(
    unfold_out: Dict[str, torch.Tensor],
    bucket_targets: Any,
    acc: Dict[str, float],
) -> None:
    g_l1 = unfold_out["gate_logits_l1"].float()
    c_hat = unfold_out["c_hat_l1"].float()
    p_hat_l1 = unfold_out["pos_hat_l1"].float()
    alpha = (bucket_targets.alpha_l1.float() > 0.5).float()
    c_targ = bucket_targets.c_l1.float()
    p_targ_l1 = bucket_targets.pos_l1.float()

    pred_alpha = (torch.sigmoid(g_l1) >= 0.5).float()
    acc["l1_gate_correct"] += float((pred_alpha == alpha).float().sum().item())
    acc["l1_gate_total"] += float(alpha.numel())
    vec_mask_l1 = alpha * (c_targ.norm(p=2, dim=-1) > 1e-6).float()
    cos_l1 = (
        F.normalize(c_hat, p=2, dim=-1, eps=1e-8)
        * F.normalize(c_targ, p=2, dim=-1, eps=1e-8)
    ).sum(dim=-1)
    acc["l1_cos_sum"] += float((cos_l1 * vec_mask_l1).sum().item())
    acc["l1_vec_denom"] += float(vec_mask_l1.sum().item())
    acc["l1_pos_err_sum"] += float(((p_hat_l1 - p_targ_l1).abs() * alpha).sum().item())
    acc["l1_pos_denom"] += float(alpha.sum().item())

    g_l2 = unfold_out["gate_logits_l2"].float()
    u_hat = unfold_out["u_hat_l2"].float()
    p_hat_l2 = unfold_out["pos_hat_l2"].float()
    beta = (bucket_targets.beta_l2.float() > 0.5).float()
    u_targ = bucket_targets.u_l2.float()
    p_targ_l2 = bucket_targets.pos_l2.float()

    pred_beta = (torch.sigmoid(g_l2) >= 0.5).float()
    acc["l2_gate_correct"] += float((pred_beta == beta).float().sum().item())
    acc["l2_gate_total"] += float(beta.numel())
    vec_mask_l2 = beta * (u_targ.norm(p=2, dim=-1) > 1e-6).float()
    cos_l2 = (
        F.normalize(u_hat, p=2, dim=-1, eps=1e-8)
        * F.normalize(u_targ, p=2, dim=-1, eps=1e-8)
    ).sum(dim=-1)
    acc["l2_cos_sum"] += float((cos_l2 * vec_mask_l2).sum().item())
    acc["l2_vec_denom"] += float(vec_mask_l2.sum().item())
    acc["l2_pos_err_sum"] += float(((p_hat_l2 - p_targ_l2).abs() * beta).sum().item())
    acc["l2_pos_denom"] += float(beta.sum().item())


def _finalize_unfold_stats(acc: Dict[str, float]) -> Dict[str, float]:
    return {
        "l1_gate_acc": acc["l1_gate_correct"] / max(acc["l1_gate_total"], 1.0),
        "l1_active_cos": acc["l1_cos_sum"] / max(acc["l1_vec_denom"], 1.0) if acc["l1_vec_denom"] > 0 else 1.0,
        "l1_pos_mae": acc["l1_pos_err_sum"] / max(acc["l1_pos_denom"], 1.0) if acc["l1_pos_denom"] > 0 else 0.0,
        "l2_gate_acc": acc["l2_gate_correct"] / max(acc["l2_gate_total"], 1.0),
        "l2_active_cos": acc["l2_cos_sum"] / max(acc["l2_vec_denom"], 1.0) if acc["l2_vec_denom"] > 0 else 1.0,
        "l2_pos_mae": acc["l2_pos_err_sum"] / max(acc["l2_pos_denom"], 1.0) if acc["l2_pos_denom"] > 0 else 0.0,
    }


def _new_unfold_acc() -> Dict[str, float]:
    return {
        "l1_gate_correct": 0.0,
        "l1_gate_total": 0.0,
        "l1_cos_sum": 0.0,
        "l1_vec_denom": 0.0,
        "l1_pos_err_sum": 0.0,
        "l1_pos_denom": 0.0,
        "l2_gate_correct": 0.0,
        "l2_gate_total": 0.0,
        "l2_cos_sum": 0.0,
        "l2_vec_denom": 0.0,
        "l2_pos_err_sum": 0.0,
        "l2_pos_denom": 0.0,
    }


@torch.no_grad()
def run_section_2_gate2a_geometry_and_alignment(
    bundle: Dict[str, Any],
    z_god_cpu: torch.Tensor,
    z_unit_cpu: torch.Tensor,
    texts: Sequence[str],
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA],
    skip_teacher_pool: bool,
    sonar_batch_size: int,
    config_file: str,
    emb_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    n_total, z_dim = z_god_cpu.shape

    # 1. Student z_god pool geometry (strictly CPU FP32)
    raw_pr, whitened_pr = _compute_participation_ratio(z_god_cpu)
    z_god_pr = max(raw_pr, whitened_pr)
    norms = z_god_cpu.norm(dim=-1)
    z_norm_mean = float(norms.mean().item())
    z_norm_std = float(norms.std().item()) if n_total > 1 else 0.0

    # z_god PC1 variance ratio via CPU FP32 eigvalsh
    if n_total > 2:
        zc = z_god_cpu - z_god_cpu.mean(dim=0, keepdim=True)
        cov_z = (zc.T @ zc) / float(max(n_total - 1, 1))
        cov_z = (0.5 * (cov_z + cov_z.T)).to(dtype=torch.float32, device="cpu")
        eig_z = torch.linalg.eigvalsh(cov_z).clamp(min=0.0)
        z_god_pc1_var_ratio = float((eig_z[-1] / eig_z.sum().clamp(min=1e-12)).item())
    else:
        z_god_pc1_var_ratio = 1.0 / float(max(z_dim, 1))

    # Off-diagonal pairwise cosine anisotropy
    m_sub = min(n_total, 1024)
    if n_total > m_sub:
        sub_idx = torch.linspace(0, n_total - 1, steps=m_sub).long()
    else:
        sub_idx = torch.arange(n_total, dtype=torch.long)

    z_sub_unit = z_unit_cpu[sub_idx]
    sim_mat = z_sub_unit @ z_sub_unit.T
    tri = upper_triangle_flat(sim_mat)
    pairwise_cos_mean = float(tri.mean().item()) if tri.numel() > 0 else 0.0
    pairwise_cos_std = float(tri.std().item()) if tri.numel() > 1 else 0.0
    pairwise_cos_p95 = float(torch.quantile(tri, 0.95).item()) if tri.numel() > 0 else 0.0

    # Student-only active slot stats via frozen unfolder (even without SONAR)
    teacher_bundle = bundle.get("teacher_bundle")
    god_unfolder: Optional[HierarchicalGodUnfolderV4CUDA] = (
        teacher_bundle.get("god_unfolder_v4") if teacher_bundle is not None else None
    )
    student_mean_active_l1: Optional[float] = None
    student_mean_active_l2: Optional[float] = None
    if god_unfolder is not None and (sonar_teacher is None or skip_teacher_pool):
        l1_cnt = 0.0
        l2_cnt = 0.0
        with _fp32_autocast_ctx(device.type):
            for st in range(0, n_total, max(sonar_batch_size, 64)):
                ed = min(st + max(sonar_batch_size, 64), n_total)
                unf_s = god_unfolder(z_god_cpu[st:ed].to(device=device, dtype=torch.float32))
                l1_cnt += float((torch.sigmoid(unf_s["gate_logits_l1"]) >= 0.5).float().sum().item())
                l2_cnt += float((torch.sigmoid(unf_s["gate_logits_l2"]) >= 0.5).float().sum().item())
        student_mean_active_l1 = l1_cnt / float(max(n_total, 1))
        student_mean_active_l2 = l2_cnt / float(max(n_total, 1))

    result: Dict[str, Any] = {
        "pool_size": n_total,
        "z_god_pr": z_god_pr,
        "raw_pr": raw_pr,
        "whitened_pr": whitened_pr,
        "z_god_pc1_var_ratio": z_god_pc1_var_ratio,
        "z_norm_mean": z_norm_mean,
        "z_norm_std": z_norm_std,
        "pairwise_cos_mean": pairwise_cos_mean,
        "pairwise_cos_std": pairwise_cos_std,
        "pairwise_cos_p95": pairwise_cos_p95,
        "student_mean_active_l1": student_mean_active_l1,
        "student_mean_active_l2": student_mean_active_l2,
        "sonar_pool_ran": False,
        "sonar_pool_status": "skipped_by_flag" if (sonar_teacher is None or skip_teacher_pool) else "pending",
        "rel_spearman_mode": None,
        "rel_spearman": None,
        "rel_spearman_sonar": None,
        "rel_spearman_teacher_z": None,
        "rel_spearman_6t_consensus": None,
        "student_vs_teacher_z_cos": None,
        "student_unfold_vs_gt": None,
        "teacher_unfold_vs_gt": None,
        "student_vs_teacher_unfold_consistency": None,
    }

    if sonar_teacher is None or skip_teacher_pool:
        return result

    # 2. Optional SONAR + Teacher Pool Audit
    t0 = time.perf_counter()
    emb_dims = teacher_bundle["arch"]["emb_dims"] if teacher_bundle is not None else None
    base5_names, base5_slices, base5_status = (
        _try_load_base5_teachers_optional(
            config_file=config_file,
            emb_dir=emb_dir,
            pool_size=n_total,
            expected_base_dims=emb_dims[:-1] if emb_dims is not None else None,
        )
        if teacher_bundle is not None
        else (None, None, "no_teacher_bundle")
    )
    has_base5 = base5_slices is not None and teacher_bundle is not None

    sonar_dim = int(getattr(sonar_teacher, "hidden_size", 1024))
    e_sonar_cpu = torch.empty((n_total, sonar_dim), dtype=torch.float32, device="cpu")
    z_teacher_cpu = (
        torch.empty((n_total, z_dim), dtype=torch.float32, device="cpu")
        if teacher_bundle is not None
        else None
    )

    partitioner: Optional[FixedMuveraSimHashPartitionerCUDA] = (
        teacher_bundle.get("partitioner") if teacher_bundle is not None else None
    )
    fuser = teacher_bundle.get("fuser") if teacher_bundle is not None else None
    god_encoder_v4 = teacher_bundle.get("god_encoder_v4") if teacher_bundle is not None else None

    stu_acc = _new_unfold_acc()
    tea_acc = _new_unfold_acc()
    cons_l1_agree = 0.0
    cons_l1_tot = 0.0
    cons_l1_cos_sum = 0.0
    cons_l1_pos_err = 0.0
    cons_l1_denom = 0.0
    cons_l2_agree = 0.0
    cons_l2_tot = 0.0
    cons_l2_cos_sum = 0.0
    cons_l2_pos_err = 0.0
    cons_l2_denom = 0.0
    stu_active_l1_sum = 0.0
    stu_active_l2_sum = 0.0
    student_vs_teacher_cos_sum = 0.0

    with _fp32_autocast_ctx(device.type):
        for start in range(0, n_total, sonar_batch_size):
            end = min(start + sonar_batch_size, n_total)
            cur_b = end - start
            batch_texts = list(texts[start:end])

            e_sonar, seq_embs, mask = sonar_teacher.encode_texts(batch_texts, device=device)
            e_sonar = e_sonar.clone().to(device=device, dtype=torch.float32)
            seq_embs = seq_embs.clone().to(device=device, dtype=torch.float32)
            mask = mask.clone().to(device=device, dtype=torch.float32)
            e_sonar_cpu[start:end].copy_(e_sonar.cpu())

            if teacher_bundle is not None and partitioner is not None and fuser is not None and god_encoder_v4 is not None:
                bucket_targets = partitioner(seq_embs, mask)
                if has_base5 and base5_slices is not None:
                    embs_6 = [
                        torch.from_numpy(arr[start:end]).to(device=device, dtype=torch.float32)
                        for arr in base5_slices
                    ] + [e_sonar]
                    modality_mask = torch.ones((cur_b, len(embs_6)), device=device, dtype=torch.float32)
                else:
                    assert emb_dims is not None
                    embs_6 = [
                        torch.zeros((cur_b, int(dim_m)), device=device, dtype=torch.float32)
                        for dim_m in emb_dims[:-1]
                    ] + [e_sonar]
                    modality_mask = torch.zeros((cur_b, len(emb_dims)), device=device, dtype=torch.float32)
                    modality_mask[:, -1] = 1.0

                weights = modality_mask / modality_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                f_fused = fuser(embs_6, weights=weights)
                z_tea = god_encoder_v4(f_fused, bucket_targets=bucket_targets).float()
                assert z_teacher_cpu is not None
                z_teacher_cpu[start:end].copy_(z_tea.cpu())

                z_stu = z_god_cpu[start:end].to(device=device, dtype=torch.float32)
                student_vs_teacher_cos_sum += float(
                    F.cosine_similarity(z_stu, z_tea, dim=-1).sum().item()
                )

                if god_unfolder is not None:
                    # Strict #049 zero-skip: pass ONLY z_stu / z_tea
                    unf_s = god_unfolder(z_stu)
                    unf_t = god_unfolder(z_tea)
                    _accumulate_unfold_vs_gt(unf_s, bucket_targets, stu_acc)
                    _accumulate_unfold_vs_gt(unf_t, bucket_targets, tea_acc)

                    s_l1_on = (torch.sigmoid(unf_s["gate_logits_l1"].float()) >= 0.5).float()
                    t_l1_on = (torch.sigmoid(unf_t["gate_logits_l1"].float()) >= 0.5).float()
                    stu_active_l1_sum += float(s_l1_on.sum().item())
                    cons_l1_agree += float((s_l1_on == t_l1_on).float().sum().item())
                    cons_l1_tot += float(s_l1_on.numel())
                    j_l1 = s_l1_on * t_l1_on
                    c_cos = (
                        F.normalize(unf_s["c_hat_l1"].float(), p=2, dim=-1, eps=1e-8)
                        * F.normalize(unf_t["c_hat_l1"].float(), p=2, dim=-1, eps=1e-8)
                    ).sum(dim=-1)
                    cons_l1_cos_sum += float((c_cos * j_l1).sum().item())
                    cons_l1_pos_err += float(
                        ((unf_s["pos_hat_l1"].float() - unf_t["pos_hat_l1"].float()).abs() * j_l1).sum().item()
                    )
                    cons_l1_denom += float(j_l1.sum().item())

                    s_l2_on = (torch.sigmoid(unf_s["gate_logits_l2"].float()) >= 0.5).float()
                    t_l2_on = (torch.sigmoid(unf_t["gate_logits_l2"].float()) >= 0.5).float()
                    stu_active_l2_sum += float(s_l2_on.sum().item())
                    cons_l2_agree += float((s_l2_on == t_l2_on).float().sum().item())
                    cons_l2_tot += float(s_l2_on.numel())
                    j_l2 = s_l2_on * t_l2_on
                    u_cos = (
                        F.normalize(unf_s["u_hat_l2"].float(), p=2, dim=-1, eps=1e-8)
                        * F.normalize(unf_t["u_hat_l2"].float(), p=2, dim=-1, eps=1e-8)
                    ).sum(dim=-1)
                    cons_l2_cos_sum += float((u_cos * j_l2).sum().item())
                    cons_l2_pos_err += float(
                        ((unf_s["pos_hat_l2"].float() - unf_t["pos_hat_l2"].float()).abs() * j_l2).sum().item()
                    )
                    cons_l2_denom += float(j_l2.sum().item())

    # Compute RelSpearman on deterministic subsample `sub_idx` (CPU FP32/FP64)
    s_stu = compute_centered_cosine_matrix(z_god_cpu[sub_idx])
    s_sonar = compute_centered_cosine_matrix(e_sonar_cpu[sub_idx])
    rel_spearman_sonar = spearman_corr_fast(upper_triangle_flat(s_stu), upper_triangle_flat(s_sonar))

    rel_spearman_teacher_z: Optional[float] = None
    rel_spearman_6t_consensus: Optional[float] = None
    if z_teacher_cpu is not None:
        s_zt = compute_centered_cosine_matrix(z_teacher_cpu[sub_idx])
        rel_spearman_teacher_z = spearman_corr_fast(upper_triangle_flat(s_stu), upper_triangle_flat(s_zt))
        if has_base5 and base5_slices is not None:
            sub_np = sub_idx.numpy()
            embs_sub_6 = [torch.from_numpy(arr[sub_np]).float() for arr in base5_slices] + [
                e_sonar_cpu[sub_idx].float()
            ]
            t_w = _resolve_v4_teacher_weights(n_teachers=len(embs_sub_6), teacher_weights=None, sonar_rel_boost=1.5)
            s_cons_6, _ = compute_teacher_consensus_matrix(embs_sub_6, teacher_weights=t_w)
            s_blended = 0.5 * s_zt + 0.5 * s_cons_6.float()
            rel_spearman_6t_consensus = spearman_corr_fast(
                upper_triangle_flat(s_stu), upper_triangle_flat(s_blended)
            )

    if rel_spearman_6t_consensus is not None:
        primary_rel_spearman = rel_spearman_6t_consensus
        rel_mode = "6_teacher_plus_p0_v4"
    else:
        primary_rel_spearman = rel_spearman_sonar
        rel_mode = "sonar_only_fallback" if teacher_bundle is not None else "sonar_only"

    result["sonar_pool_ran"] = True
    result["sonar_pool_seconds"] = time.perf_counter() - t0
    result["sonar_pool_status"] = f"ok(base5={base5_status})"
    result["rel_spearman_mode"] = rel_mode
    result["rel_spearman"] = float(primary_rel_spearman)
    result["rel_spearman_sonar"] = float(rel_spearman_sonar)
    result["rel_spearman_teacher_z"] = (
        float(rel_spearman_teacher_z) if rel_spearman_teacher_z is not None else None
    )
    result["rel_spearman_6t_consensus"] = (
        float(rel_spearman_6t_consensus) if rel_spearman_6t_consensus is not None else None
    )
    if z_teacher_cpu is not None:
        result["student_vs_teacher_z_cos"] = float(student_vs_teacher_cos_sum / float(max(n_total, 1)))
    if god_unfolder is not None and teacher_bundle is not None:
        result["student_mean_active_l1"] = stu_active_l1_sum / float(max(n_total, 1))
        result["student_mean_active_l2"] = stu_active_l2_sum / float(max(n_total, 1))
        result["student_unfold_vs_gt"] = _finalize_unfold_stats(stu_acc)
        result["teacher_unfold_vs_gt"] = _finalize_unfold_stats(tea_acc)
        result["student_vs_teacher_unfold_consistency"] = {
            "l1_gate_agree": cons_l1_agree / max(cons_l1_tot, 1.0),
            "l1_vec_cos": cons_l1_cos_sum / max(cons_l1_denom, 1.0) if cons_l1_denom > 0 else 1.0,
            "l1_pos_mae": cons_l1_pos_err / max(cons_l1_denom, 1.0) if cons_l1_denom > 0 else 0.0,
            "l2_gate_agree": cons_l2_agree / max(cons_l2_tot, 1.0),
            "l2_vec_cos": cons_l2_cos_sum / max(cons_l2_denom, 1.0) if cons_l2_denom > 0 else 1.0,
            "l2_pos_mae": cons_l2_pos_err / max(cons_l2_denom, 1.0) if cons_l2_denom > 0 else 0.0,
        }

    return result


def print_section_2_report(s2: Dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print("🌐 [Section 2] Gate 2A — 1024-D Holographic z_god Pool Geometry & Teacher / SONAR Alignment")
    print("=" * 100)
    print(
        f"  • Pool Geometry : N={s2['pool_size']:,} | PR={s2['z_god_pr']:.2f} "
        f"(raw={s2['raw_pr']:.2f}, whitened={s2['whitened_pr']:.2f}) | "
        f"PC1={s2['z_god_pc1_var_ratio']*100:.2f}% | "
        f"||z||_2={s2['z_norm_mean']:.3f} ± {s2['z_norm_std']:.3f}\n"
        f"  • Anisotropy    : off-diag cos mean={s2['pairwise_cos_mean']:.4f} ± {s2['pairwise_cos_std']:.4f} "
        f"(p95={s2['pairwise_cos_p95']:.4f})"
    )
    if s2["student_mean_active_l1"] is not None:
        print(
            f"  • Unfolder Load : Student mean active slots L1={s2['student_mean_active_l1']:.2f} | "
            f"L2={s2['student_mean_active_l2']:.2f}"
        )

    if not s2["sonar_pool_ran"]:
        print(f"  • SONAR/Teacher : Skipped ({s2['sonar_pool_status']})")
        return

    rel_parts = [f"Primary({s2['rel_spearman_mode']})={s2['rel_spearman']:.4f}"]
    if s2["rel_spearman_6t_consensus"] is not None:
        rel_parts.append(f"6T+P0v4={s2['rel_spearman_6t_consensus']:.4f}")
    if s2["rel_spearman_teacher_z"] is not None:
        rel_parts.append(f"vs_P0v4_z={s2['rel_spearman_teacher_z']:.4f}")
    rel_parts.append(f"vs_SONAR={s2['rel_spearman_sonar']:.4f}")
    if s2["student_vs_teacher_z_cos"] is not None:
        rel_parts.append(f"zCos(stu,tea)={s2['student_vs_teacher_z_cos']:.4f}")
    print(f"  • Alignment     : {' | '.join(rel_parts)} ({s2.get('sonar_pool_seconds', 0.0):.2f}s)")

    su = s2.get("student_unfold_vs_gt")
    tu = s2.get("teacher_unfold_vs_gt")
    cu = s2.get("student_vs_teacher_unfold_consistency")
    if su is not None:
        print(
            f"  • Student Unfold vs MUVERA GT : "
            f"L1 [Gate={su['l1_gate_acc']*100:.2f}%, Cos={su['l1_active_cos']:.4f}, PosMAE={su['l1_pos_mae']:.4f}] | "
            f"L2 [Gate={su['l2_gate_acc']*100:.2f}%, Cos={su['l2_active_cos']:.4f}, PosMAE={su['l2_pos_mae']:.4f}]"
        )
    if tu is not None:
        print(
            f"  • Teacher Unfold vs MUVERA GT : "
            f"L1 [Gate={tu['l1_gate_acc']*100:.2f}%, Cos={tu['l1_active_cos']:.4f}, PosMAE={tu['l1_pos_mae']:.4f}] | "
            f"L2 [Gate={tu['l2_gate_acc']*100:.2f}%, Cos={tu['l2_active_cos']:.4f}, PosMAE={tu['l2_pos_mae']:.4f}]"
        )
    if cu is not None:
        print(
            f"  • Unfold(Stu) vs Unfold(Tea)  : "
            f"L1 [Agree={cu['l1_gate_agree']*100:.2f}%, Cos={cu['l1_vec_cos']:.4f}, PosMAE={cu['l1_pos_mae']:.4f}] | "
            f"L2 [Agree={cu['l2_gate_agree']*100:.2f}%, Cos={cu['l2_vec_cos']:.4f}, PosMAE={cu['l2_pos_mae']:.4f}]"
        )


# =====================================================================================================
# 6. Section 3: Gate 2B — Zero-Skip Holographic Unfolding X-Ray & Role-Swap Position Flip (#049)
# =====================================================================================================


def _compute_pair_unfold_deltas(
    unf_a: Dict[str, torch.Tensor],
    unf_b: Dict[str, torch.Tensor],
    gate_threshold: float = 0.5,
    leaf_tokens_a: Optional[Dict[int, List[str]]] = None,
    leaf_tokens_b: Optional[Dict[int, List[str]]] = None,
) -> Dict[str, Any]:
    prob_a_2d = torch.sigmoid(unf_a["gate_logits_l2"].float())[0]
    prob_b_2d = torch.sigmoid(unf_b["gate_logits_l2"].float())[0]
    pos_a_2d = unf_a["pos_hat_l2"].float()[0]
    pos_b_2d = unf_b["pos_hat_l2"].float()[0]

    b1, m2 = prob_a_2d.shape
    prob_a = prob_a_2d.reshape(-1)
    prob_b = prob_b_2d.reshape(-1)
    pos_a = pos_a_2d.reshape(-1)
    pos_b = pos_b_2d.reshape(-1)

    active_a = int((prob_a >= gate_threshold).sum().item())
    active_b = int((prob_b >= gate_threshold).sum().item())
    joint_mask = (prob_a >= gate_threshold) & (prob_b >= gate_threshold)
    shared_count = int(joint_mask.sum().item())

    if joint_mask.any():
        sel_mask = joint_mask
        sel_mode = "joint"
    else:
        union_mask = (prob_a >= gate_threshold) | (prob_b >= gate_threshold)
        if union_mask.any():
            sel_mask = union_mask
            sel_mode = "union"
        else:
            k_top = min(4, int(prob_a.numel()))
            top_idx = torch.topk(prob_a + prob_b, k=k_top).indices
            sel_mask = torch.zeros_like(prob_a, dtype=torch.bool)
            sel_mask[top_idx] = True
            sel_mode = "top4_fallback"

    delta_abs = (pos_b - pos_a).abs()
    sel_indices = torch.nonzero(sel_mask, as_tuple=False).reshape(-1).tolist()
    shifts: List[Dict[str, Any]] = []
    for lf in sel_indices:
        pa = float(pos_a[lf].item())
        pb = float(pos_b[lf].item())
        d = pb - pa
        shifts.append(
            {
                "l1_idx": int(lf // m2),
                "l2_idx": int(lf % m2),
                "leaf_idx": int(lf),
                "pos_a": pa,
                "pos_b": pb,
                "delta_pos": d,
                "abs_delta": abs(d),
                "tokens_a": (leaf_tokens_a or {}).get(int(lf), []),
                "tokens_b": (leaf_tokens_b or {}).get(int(lf), []),
            }
        )
    shifts.sort(key=lambda item: item["abs_delta"], reverse=True)
    max_delta = float(delta_abs[sel_mask].max().item()) if sel_indices else 0.0
    mean_delta = float(delta_abs[sel_mask].mean().item()) if sel_indices else 0.0

    return {
        "active_l2_a": active_a,
        "active_l2_b": active_b,
        "shared_active_l2_count": shared_count,
        "selection_mode": sel_mode,
        "max_delta_pos": max_delta,
        "mean_delta_pos": mean_delta,
        "top_shifts": shifts[:4],
    }


@torch.no_grad()
def run_section_3_gate2b_unfold_and_swap(
    bundle: Dict[str, Any],
    z_god_cpu: torch.Tensor,
    texts: Sequence[str],
    tokenizer: Any,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA],
    device: torch.device,
) -> Dict[str, Any]:
    student: HolographicCharEncoderV3CUDA = bundle["student"]
    arch = bundle["arch"]
    max_seq_len = int(arch["max_seq_len"])
    pad_id = int(arch["pad_token_id"])

    teacher_bundle = bundle.get("teacher_bundle")
    god_unfolder: Optional[HierarchicalGodUnfolderV4CUDA] = (
        teacher_bundle.get("god_unfolder_v4") if teacher_bundle is not None else None
    )
    can_run_teacher_ceiling = (
        sonar_teacher is not None
        and teacher_bundle is not None
        and god_unfolder is not None
        and teacher_bundle.get("partitioner") is not None
        and teacher_bundle.get("fuser") is not None
        and teacher_bundle.get("god_encoder_v4") is not None
    )

    # 3A: Clause Token-to-Bucket Timeline X-Ray on 3 pool clauses
    xray_clauses: List[Dict[str, Any]] = []
    if god_unfolder is not None:
        xray_indices = _select_xray_clause_indices(texts, num_clauses=3)
        with _fp32_autocast_ctx(device.type):
            for idx in xray_indices:
                text_i = str(texts[idx]).strip()
                # Strict #049: pass ONLY z_god_cpu[idx]
                unfolded = god_unfolder.unfold_active(
                    z_god_cpu[idx].to(device=device, dtype=torch.float32), threshold=0.5
                )[0]

                bt_true = None
                leaf_to_tokens: Dict[int, List[str]] = {}
                if can_run_teacher_ceiling and sonar_teacher is not None and teacher_bundle is not None:
                    bt_true, leaf_to_tokens = _compute_token_to_leaf_map(
                        text_i,
                        sonar_teacher=sonar_teacher,
                        partitioner=teacher_bundle["partitioner"],
                        device=device,
                    )

                slots_out: List[Dict[str, Any]] = []
                for sl in unfolded["l2"]:
                    b1 = int(sl["l1_idx"])
                    m2 = int(sl["l2_idx"])
                    leaf = int(sl["leaf_idx"])
                    true_pos: Optional[float] = None
                    if bt_true is not None and float(bt_true.beta_l2[0, b1, m2].item()) > 0.5:
                        true_pos = float(bt_true.pos_l2[0, b1, m2].item())
                    slots_out.append(
                        {
                            "l1_idx": b1,
                            "l2_idx": m2,
                            "leaf_idx": leaf,
                            "pred_pos": float(sl["pos"]),
                            "true_pos": true_pos,
                            "gate_prob": float(sl["prob"]),
                            "tokens": leaf_to_tokens.get(leaf, []),
                        }
                    )
                xray_clauses.append(
                    {
                        "idx": int(idx),
                        "text": text_i,
                        "pred_active_l2_count": len(slots_out),
                        "true_active_l2_count": (
                            int((bt_true.beta_l2[0] > 0.5).sum().item()) if bt_true is not None else None
                        ),
                        "slots": slots_out,
                    }
                )

    # 3B: Role-Swap Position Flip Probes (Long SWAP_PROBE_PAIRS + Short DEFAULT_ROLE_SWAP_PAIRS)
    def _eval_swap_suite(pairs: Sequence[Tuple[str, str]], suite_name: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with _fp32_autocast_ctx(device.type):
            for sent_a, sent_b in pairs:
                x_ab, m_ab = _tokenize_texts_to_tensor(
                    [sent_a, sent_b], tokenizer, max_seq_len=max_seq_len, pad_token_id=pad_id, device=device
                )
                z_ab = student(x_ab, m_ab).float()
                z_a, z_b = z_ab[0:1], z_ab[1:2]
                stu_z_cos = float(F.cosine_similarity(z_a, z_b, dim=-1).item())

                row: Dict[str, Any] = {
                    "suite": suite_name,
                    "sent_a": sent_a,
                    "sent_b": sent_b,
                    "student_z_cos": stu_z_cos,
                    "student_max_delta_pos": None,
                    "student_mean_delta_pos": None,
                    "student_active_l2_a": None,
                    "student_active_l2_b": None,
                    "student_shared_active_l2": None,
                    "student_top_shifts": [],
                    "teacher_z_cos": None,
                    "teacher_max_delta_pos": None,
                    "teacher_mean_delta_pos": None,
                    "pct_of_teacher_max_delta_pos": None,
                }

                leaf_tokens_a: Dict[int, List[str]] = {}
                leaf_tokens_b: Dict[int, List[str]] = {}
                if can_run_teacher_ceiling and sonar_teacher is not None and teacher_bundle is not None:
                    _, leaf_tokens_a = _compute_token_to_leaf_map(
                        sent_a,
                        sonar_teacher=sonar_teacher,
                        partitioner=teacher_bundle["partitioner"],
                        device=device,
                        src_lang="zho_Hans",
                    )
                    _, leaf_tokens_b = _compute_token_to_leaf_map(
                        sent_b,
                        sonar_teacher=sonar_teacher,
                        partitioner=teacher_bundle["partitioner"],
                        device=device,
                        src_lang="zho_Hans",
                    )

                if god_unfolder is not None:
                    # Strict #049 zero-skip: pass ONLY z_a / z_b
                    unf_sa = god_unfolder(z_a)
                    unf_sb = god_unfolder(z_b)
                    s_info = _compute_pair_unfold_deltas(
                        unf_sa,
                        unf_sb,
                        gate_threshold=0.5,
                        leaf_tokens_a=leaf_tokens_a,
                        leaf_tokens_b=leaf_tokens_b,
                    )
                    row["student_max_delta_pos"] = s_info["max_delta_pos"]
                    row["student_mean_delta_pos"] = s_info["mean_delta_pos"]
                    row["student_active_l2_a"] = s_info["active_l2_a"]
                    row["student_active_l2_b"] = s_info["active_l2_b"]
                    row["student_shared_active_l2"] = s_info["shared_active_l2_count"]
                    row["student_top_shifts"] = s_info["top_shifts"]

                    if can_run_teacher_ceiling and sonar_teacher is not None and teacher_bundle is not None:
                        z_tab, *_ = _encode_sonar_only_batch(
                            [sent_a, sent_b],
                            sonar_teacher=sonar_teacher,
                            partitioner=teacher_bundle["partitioner"],
                            fuser=teacher_bundle["fuser"],
                            god_encoder=teacher_bundle["god_encoder_v4"],
                            emb_dims=teacher_bundle["arch"]["emb_dims"],
                            device=device,
                            src_lang="zho_Hans",
                        )
                        z_ta, z_tb = z_tab[0:1], z_tab[1:2]
                        row["teacher_z_cos"] = float(F.cosine_similarity(z_ta, z_tb, dim=-1).item())
                        unf_ta = god_unfolder(z_ta)
                        unf_tb = god_unfolder(z_tb)
                        t_info = _compute_pair_unfold_deltas(unf_ta, unf_tb, gate_threshold=0.5)
                        row["teacher_max_delta_pos"] = t_info["max_delta_pos"]
                        row["teacher_mean_delta_pos"] = t_info["mean_delta_pos"]
                        if t_info["max_delta_pos"] > 1e-6:
                            row["pct_of_teacher_max_delta_pos"] = (
                                100.0 * s_info["max_delta_pos"] / t_info["max_delta_pos"]
                            )
                        else:
                            row["pct_of_teacher_max_delta_pos"] = 0.0

                rows.append(row)
        return rows

    long_probes = _eval_swap_suite(SWAP_PROBE_PAIRS, "long")
    short_probes = _eval_swap_suite(DEFAULT_ROLE_SWAP_PAIRS, "short")

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
        max_ds = [r["student_max_delta_pos"] for r in rows if r["student_max_delta_pos"] is not None]
        mean_ds = [r["student_mean_delta_pos"] for r in rows if r["student_mean_delta_pos"] is not None]
        z_cs = [r["student_z_cos"] for r in rows]
        t_ds = [r["teacher_max_delta_pos"] for r in rows if r["teacher_max_delta_pos"] is not None]
        pcts = [r["pct_of_teacher_max_delta_pos"] for r in rows if r["pct_of_teacher_max_delta_pos"] is not None]
        return {
            "mean_max_delta_pos": float(np.mean(max_ds)) if max_ds else None,
            "peak_delta_pos": float(np.max(max_ds)) if max_ds else None,
            "mean_mean_delta_pos": float(np.mean(mean_ds)) if mean_ds else None,
            "mean_z_cos": float(np.mean(z_cs)) if z_cs else None,
            "teacher_mean_max_delta_pos": float(np.mean(t_ds)) if t_ds else None,
            "mean_pct_of_teacher": float(np.mean(pcts)) if pcts else None,
        }

    long_agg = _agg(long_probes)
    short_agg = _agg(short_probes)
    all_agg = _agg(long_probes + short_probes)

    return {
        "has_unfolder": god_unfolder is not None,
        "has_teacher_ceiling": can_run_teacher_ceiling,
        "xray_clauses": xray_clauses,
        "long_swap_probes": long_probes,
        "short_swap_probes": short_probes,
        "long_swap_summary": long_agg,
        "short_swap_summary": short_agg,
        "overall_swap_summary": all_agg,
    }


def print_section_3_report(s3: Dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print("🔬 [Section 3] Gate 2B — Zero-Skip Holographic Unfolding X-Ray & Role-Swap Flip (#049)")
    print("=" * 100)
    if not s3["has_unfolder"]:
        print("  ⚠️  Frozen Phase 0 v4 `god_unfolder_v4` unavailable; only z_cos reported.")

    if s3["xray_clauses"]:
        print("\n--- [3A] Student z_god Zero-Skip Unfolding X-Ray (3 Pool Clauses) ---")
        for cl in s3["xray_clauses"]:
            true_str = (
                f" / true_L2={cl['true_active_l2_count']}"
                if cl["true_active_l2_count"] is not None
                else ""
            )
            print(
                f"  ▶ Clause #{cl['idx']}: \"{cl['text']}\" "
                f"(pred_L2={cl['pred_active_l2_count']}{true_str})"
            )
            for sl in cl["slots"][:6]:
                tp = f" vs true={sl['true_pos']:.3f}" if sl["true_pos"] is not None else ""
                toks = f" | toks=[{' '.join(sl['tokens'])}]" if sl["tokens"] else ""
                print(
                    f"      L{sl['l1_idx']:2d}.{sl['l2_idx']:1d} (#{sl['leaf_idx']:2d}) | "
                    f"pos={sl['pred_pos']:.3f}{tp} | p={sl['gate_prob']:.3f}{toks}"
                )

    for label, rows, agg in (
        ("3B-1 Long Role-Swap Probes (SWAP_PROBE_PAIRS)", s3["long_swap_probes"], s3["long_swap_summary"]),
        ("3B-2 Short Role-Swap Probes (DEFAULT_ROLE_SWAP_PAIRS)", s3["short_swap_probes"], s3["short_swap_summary"]),
    ):
        print(f"\n--- [{label}] ---")
        for i, pr in enumerate(rows, start=1):
            d_str = (
                f"max|Δpos|={pr['student_max_delta_pos']:.3f} | mean|Δpos|={pr['student_mean_delta_pos']:.3f} | "
                f"L2={pr['student_active_l2_a']}/{pr['student_active_l2_b']} (shared={pr['student_shared_active_l2']})"
                if pr["student_max_delta_pos"] is not None
                else "unfolder=N/A"
            )
            tea_str = (
                f" || Teacher max|Δpos|={pr['teacher_max_delta_pos']:.3f} "
                f"(Inherited={pr['pct_of_teacher_max_delta_pos']:.1f}%)"
                if pr["teacher_max_delta_pos"] is not None
                else ""
            )
            print(f"  ▶ Pair #{i}: z_cos={pr['student_z_cos']:.4f} | {d_str}{tea_str}")
            print(f"      A: {pr['sent_a']}")
            print(f"      B: {pr['sent_b']}")
            for sh in pr["student_top_shifts"][:2]:
                tok_note = (
                    f" | toksA=[{' '.join(sh['tokens_a'])}] toksB=[{' '.join(sh['tokens_b'])}]"
                    if (sh["tokens_a"] or sh["tokens_b"])
                    else ""
                )
                print(
                    f"        Leaf {sh['l1_idx']:2d}.{sh['l2_idx']:1d}: "
                    f"pos {sh['pos_a']:.3f} -> {sh['pos_b']:.3f} (Δ={sh['delta_pos']:+.3f}){tok_note}"
                )
        if agg["mean_max_delta_pos"] is not None:
            t_sum = (
                f" | Teacher Mean={agg['teacher_mean_max_delta_pos']:.3f} "
                f"(Inherit={agg['mean_pct_of_teacher']:.1f}%)"
                if agg["teacher_mean_max_delta_pos"] is not None
                else ""
            )
            print(
                f"  ★ Summary: Mean max|Δpos|={agg['mean_max_delta_pos']:.3f} | "
                f"Peak={agg['peak_delta_pos']:.3f} | Mean z_cos={agg['mean_z_cos']:.4f}{t_sum}"
            )


# =====================================================================================================
# 7. Section 4: Gate 2C — Paraphrase Retrieval, PAWS Traps (#076), EN<->ZH, & SLERP Walk
# =====================================================================================================


@torch.no_grad()
def run_section_4_gate2c_semantics_and_slerp(
    bundle: Dict[str, Any],
    z_god_cpu: torch.Tensor,
    z_unit_cpu: torch.Tensor,
    texts: Sequence[str],
    tokenizer: Any,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    student: HolographicCharEncoderV3CUDA = bundle["student"]
    arch = bundle["arch"]
    max_seq_len = int(arch["max_seq_len"])
    pad_id = int(arch["pad_token_id"])

    teacher_bundle = bundle.get("teacher_bundle")
    god_unfolder: Optional[HierarchicalGodUnfolderV4CUDA] = (
        teacher_bundle.get("god_unfolder_v4") if teacher_bundle is not None else None
    )
    can_run_teacher_sonar = (
        sonar_teacher is not None
        and teacher_bundle is not None
        and teacher_bundle.get("partitioner") is not None
        and teacher_bundle.get("fuser") is not None
        and teacher_bundle.get("god_encoder_v4") is not None
    )

    def _encode_student_texts(txts: Sequence[str]) -> torch.Tensor:
        x_t, m_t = _tokenize_texts_to_tensor(
            txts, tokenizer, max_seq_len=max_seq_len, pad_token_id=pad_id, device=device
        )
        return student(x_t, m_t).float()

    # --- 4A: 10-Pair Zero/Low-Overlap Paraphrase Retrieval ---
    with _fp32_autocast_ctx(device.type):
        sents_a = [p[0] for p in PARAPHRASE_RETRIEVAL_PAIRS]
        sents_b = [p[1] for p in PARAPHRASE_RETRIEVAL_PAIRS]
        za = F.normalize(_encode_student_texts(sents_a), p=2, dim=-1, eps=1e-8)
        zb = F.normalize(_encode_student_texts(sents_b), p=2, dim=-1, eps=1e-8)
        sim_ab = (za @ zb.T).cpu()

    n_p = len(PARAPHRASE_RETRIEVAL_PAIRS)
    eye_p = torch.eye(n_p, dtype=torch.bool)
    pos_cos_vals = sim_ab[eye_p]
    neg_cos_vals = sim_ab[~eye_p]

    preds_a2b = sim_ab.argmax(dim=1)
    preds_b2a = sim_ab.argmax(dim=0)
    arange_p = torch.arange(n_p)
    top1_a2b = float((preds_a2b == arange_p).float().mean().item())
    top1_b2a = float((preds_b2a == arange_p).float().mean().item())
    paraphrase_top1 = 0.5 * (top1_a2b + top1_b2a)
    paraphrase_pos_cos = float(pos_cos_vals.mean().item())
    paraphrase_neg_cos = float(neg_cos_vals.mean().item())
    paraphrase_cos_gap = paraphrase_pos_cos - paraphrase_neg_cos

    para_rows: List[Dict[str, Any]] = []
    for i, (sa, sb) in enumerate(PARAPHRASE_RETRIEVAL_PAIRS):
        para_rows.append(
            {
                "sent_a": sa,
                "sent_b": sb,
                "pos_cos": float(sim_ab[i, i].item()),
                "char_cos": char_unigram_cosine(sa, sb),
                "a2b_hit": bool(int(preds_a2b[i].item()) == i),
                "b2a_hit": bool(int(preds_b2a[i].item()) == i),
            }
        )
    mean_para_char_cos = float(np.mean([r["char_cos"] for r in para_rows]))

    # --- 4B: PAWS Semantic Traps (#076 Calibrated) ---
    trap_rows: List[Dict[str, Any]] = []
    with _fp32_autocast_ctx(device.type):
        for grp in SEMANTIC_TRAP_GROUPS:
            z_3 = _encode_student_texts([grp["anchor_zh"], grp["paraphrase_zh"], grp["trap_zh"]])
            z_anc, z_para, z_trap = z_3[0:1], z_3[1:2], z_3[2:3]
            z_cos_para = float(F.cosine_similarity(z_anc, z_para, dim=-1).item())
            z_cos_trap = float(F.cosine_similarity(z_anc, z_trap, dim=-1).item())

            trap_max_dpos: Optional[float] = None
            trap_mean_dpos: Optional[float] = None
            if god_unfolder is not None:
                unf_anc = god_unfolder(z_anc)
                unf_trap = god_unfolder(z_trap)
                d_info = _compute_pair_unfold_deltas(unf_anc, unf_trap, gate_threshold=0.5)
                trap_max_dpos = d_info["max_delta_pos"]
                trap_mean_dpos = d_info["mean_delta_pos"]

            trap_rows.append(
                {
                    "name": grp["name"],
                    "anchor_zh": grp["anchor_zh"],
                    "paraphrase_zh": grp["paraphrase_zh"],
                    "trap_zh": grp["trap_zh"],
                    "z_cos_paraphrase": z_cos_para,
                    "z_cos_trap": z_cos_trap,
                    "z_margin": z_cos_para - z_cos_trap,
                    "char_cos_paraphrase": char_unigram_cosine(grp["anchor_zh"], grp["paraphrase_zh"]),
                    "char_cos_trap": char_unigram_cosine(grp["anchor_zh"], grp["trap_zh"]),
                    "trap_unfold_max_delta_pos": trap_max_dpos,
                    "trap_unfold_mean_delta_pos": trap_mean_dpos,
                }
            )

    # --- 4C: Cross-Lingual EN<->ZH Blind Cosine Check ---
    cross_items = [
        {"name": g["name"], "zh": g["anchor_zh"], "en": g["cross_en"]} for g in SEMANTIC_TRAP_GROUPS
    ] + list(EXTRA_CROSS_LINGUAL_PROBES)
    cross_rows: List[Dict[str, Any]] = []
    with _fp32_autocast_ctx(device.type):
        for item in cross_items:
            z_2 = _encode_student_texts([item["zh"], item["en"]])
            stu_cos = float(F.cosine_similarity(z_2[0:1], z_2[1:2], dim=-1).item())

            tea_cos: Optional[float] = None
            if can_run_teacher_sonar and sonar_teacher is not None and teacher_bundle is not None:
                z_t_zh, *_ = _encode_sonar_only_batch(
                    [item["zh"]],
                    sonar_teacher=sonar_teacher,
                    partitioner=teacher_bundle["partitioner"],
                    fuser=teacher_bundle["fuser"],
                    god_encoder=teacher_bundle["god_encoder_v4"],
                    emb_dims=teacher_bundle["arch"]["emb_dims"],
                    device=device,
                    src_lang="zho_Hans",
                )
                z_t_en, *_ = _encode_sonar_only_batch(
                    [item["en"]],
                    sonar_teacher=sonar_teacher,
                    partitioner=teacher_bundle["partitioner"],
                    fuser=teacher_bundle["fuser"],
                    god_encoder=teacher_bundle["god_encoder_v4"],
                    emb_dims=teacher_bundle["arch"]["emb_dims"],
                    device=device,
                    src_lang="eng_Latn",
                )
                tea_cos = float(F.cosine_similarity(z_t_zh, z_t_en, dim=-1).item())

            cross_rows.append(
                {
                    "name": item["name"],
                    "zh": item["zh"],
                    "en": item["en"],
                    "student_en_zh_cos": stu_cos,
                    "teacher_sonar_en_zh_cos": tea_cos,
                    "char_cos": char_unigram_cosine(item["zh"], item["en"]),
                }
            )
    mean_en_zh_cos = float(np.mean([r["student_en_zh_cos"] for r in cross_rows]))

    # --- 4D: SLERP Hyperspherical Geodesic Walk on Pool ---
    pairs = _select_slerp_pairs_v4(z_unit=z_unit_cpu, texts=texts, num_pairs=3, seed=seed)
    t_steps = [0.00, 0.25, 0.50, 0.75, 1.00]
    walks: List[Dict[str, Any]] = []
    midpoint_bridge_cos_list: List[float] = []
    midpoint_ep_cos_list: List[float] = []

    with _fp32_autocast_ctx(device.type):
        for ia, ib in pairs:
            ua = z_unit_cpu[ia]
            ub = z_unit_cpu[ib]
            endpoint_cos = float(torch.dot(ua, ub).item())

            u_interp = torch.stack([slerp_unit_vec(ua, ub, t) for t in t_steps], dim=0)
            topk_vals, topk_idxs = chunked_cosine_topk(
                u_interp, z_unit_cpu, topk=min(16, len(texts)), device=device
            )

            seen_bridges: set = set()
            steps_out: List[Dict[str, Any]] = []
            mid_bridge_cos: Optional[float] = None
            mid_ep_cos: Optional[float] = None

            for s_i, t_val in enumerate(t_steps):
                u_t = u_interp[s_i]
                vals_row = topk_vals[s_i].tolist()
                idxs_row = topk_idxs[s_i].tolist()
                top1_idx = int(idxs_row[0])
                top1_cos = float(vals_row[0])
                cos_to_a = float(torch.dot(u_t, ua).item())
                cos_to_b = float(torch.dot(u_t, ub).item())

                bridge_idx: Optional[int] = None
                bridge_cos: Optional[float] = None
                if 0.0 < t_val < 1.0:
                    for vc, ic in zip(vals_row, idxs_row):
                        ic_int = int(ic)
                        if ic_int not in (ia, ib) and ic_int not in seen_bridges:
                            bridge_idx = ic_int
                            bridge_cos = float(vc)
                            break
                    if bridge_idx is None:
                        all_sims = (z_unit_cpu @ u_t).clone()
                        all_sims[ia] = float("-inf")
                        all_sims[ib] = float("-inf")
                        for sb in seen_bridges:
                            all_sims[sb] = float("-inf")
                        best_i = int(all_sims.argmax().item())
                        if float(all_sims[best_i].item()) > float("-inf"):
                            bridge_idx = best_i
                            bridge_cos = float(all_sims[best_i].item())
                        else:
                            for vc, ic in zip(vals_row, idxs_row):
                                if int(ic) not in (ia, ib):
                                    bridge_idx = int(ic)
                                    bridge_cos = float(vc)
                                    break
                    if bridge_idx is not None:
                        seen_bridges.add(bridge_idx)

                if abs(t_val - 0.50) < 1e-6:
                    mid_ep_cos = 0.5 * (cos_to_a + cos_to_b)
                    midpoint_ep_cos_list.append(mid_ep_cos)
                    if bridge_cos is not None:
                        mid_bridge_cos = bridge_cos
                        midpoint_bridge_cos_list.append(bridge_cos)

                steps_out.append(
                    {
                        "t": t_val,
                        "cos_to_a": cos_to_a,
                        "cos_to_b": cos_to_b,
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
                    }
                )

            walks.append(
                {
                    "idx_a": ia,
                    "idx_b": ib,
                    "text_a": str(texts[ia]).strip(),
                    "text_b": str(texts[ib]).strip(),
                    "endpoint_cos": endpoint_cos,
                    "midpoint_bridge_cos": mid_bridge_cos,
                    "midpoint_endpoint_cos": mid_ep_cos,
                    "steps": steps_out,
                }
            )

    mean_mid_bridge_cos = float(np.mean(midpoint_bridge_cos_list)) if midpoint_bridge_cos_list else 0.0
    mean_mid_ep_cos = float(np.mean(midpoint_ep_cos_list)) if midpoint_ep_cos_list else 0.0

    return {
        "paraphrase_retrieval": {
            "top1_acc": paraphrase_top1,
            "top1_a2b": top1_a2b,
            "top1_b2a": top1_b2a,
            "pos_cos_mean": paraphrase_pos_cos,
            "neg_cos_mean": paraphrase_neg_cos,
            "cos_gap": paraphrase_cos_gap,
            "mean_char_overlap_cos": mean_para_char_cos,
            "pairs": para_rows,
        },
        "semantic_traps": {
            "calibration_note": (
                "#076 Boundary: High global z_cos on same-topic lexical swaps is expected on a "
                "cavity-free hypersphere; never penalize globally — verify structural flip via unfolded Δpos."
            ),
            "groups": trap_rows,
        },
        "cross_lingual": {
            "mean_en_zh_cos": mean_en_zh_cos,
            "pairs": cross_rows,
        },
        "slerp_walks": {
            "mean_midpoint_bridge_cos": mean_mid_bridge_cos,
            "mean_midpoint_endpoint_cos": mean_mid_ep_cos,
            "walks": walks,
        },
    }


def print_section_4_report(s4: Dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print("🎭 [Section 4] Gate 2C — Paraphrase Retrieval, PAWS Traps (#076), EN<->ZH & SLERP Walk")
    print("=" * 100)

    pr = s4["paraphrase_retrieval"]
    print(
        f"\n--- [4A] 10-Pair Zero/Low-Overlap Paraphrase Retrieval ---\n"
        f"  • Top-1 Acc : {pr['top1_acc']*100:.1f}% (A->B={pr['top1_a2b']*100:.1f}%, B->A={pr['top1_b2a']*100:.1f}%) | "
        f"PosCos={pr['pos_cos_mean']:.4f} vs UnrelCos={pr['neg_cos_mean']:.4f} | "
        f"Gap={pr['cos_gap']:+.4f} | CharOverlap={pr['mean_char_overlap_cos']:.4f}"
    )
    for i, r in enumerate(pr["pairs"], start=1):
        hit = "HIT " if (r["a2b_hit"] and r["b2a_hit"]) else "MISS"
        print(
            f"    [{hit}] #{i:2d} cos={r['pos_cos']:.4f} (char={r['char_cos']:.2f}) | "
            f"{r['sent_a']}  <->  {r['sent_b']}"
        )

    tr = s4["semantic_traps"]
    print(f"\n--- [4B] PAWS Semantic Traps (#076 Calibrated) ---")
    print(f"  ℹ️  {tr['calibration_note']}")
    for g in tr["groups"]:
        dp_str = (
            f"Unfold max|Δpos|={g['trap_unfold_max_delta_pos']:.3f} "
            f"(mean={g['trap_unfold_mean_delta_pos']:.3f})"
            if g["trap_unfold_max_delta_pos"] is not None
            else "Unfold=N/A"
        )
        print(
            f"  ▶ {g['name']} | z_para={g['z_cos_paraphrase']:.4f} vs z_trap={g['z_cos_trap']:.4f} "
            f"(margin={g['z_margin']:+.4f}) | {dp_str}"
        )

    cl = s4["cross_lingual"]
    print(f"\n--- [4C] Cross-Lingual EN<->ZH Blind Cosine (Mean={cl['mean_en_zh_cos']:.4f}) ---")
    for r in cl["pairs"]:
        tea_s = (
            f" | P0v4_SONAR={r['teacher_sonar_en_zh_cos']:.4f}"
            if r["teacher_sonar_en_zh_cos"] is not None
            else ""
        )
        print(f"    • {r['name']:<34s} | Student={r['student_en_zh_cos']:.4f}{tea_s} | char={r['char_cos']:.3f}")

    sl = s4["slerp_walks"]
    print(
        f"\n--- [4D] SLERP Hyperspherical Geodesic Walk "
        f"(Midpoint BridgeCos={sl['mean_midpoint_bridge_cos']:.4f} | "
        f"Midpoint EndpointCos={sl['mean_midpoint_endpoint_cos']:.4f}) ---"
    )
    for w_i, w in enumerate(sl["walks"], start=1):
        mb = f"{w['midpoint_bridge_cos']:.4f}" if w["midpoint_bridge_cos"] is not None else "N/A"
        print(f"  ▶ Walk #{w_i}: cos(A,B)={w['endpoint_cos']:.4f} | Midpoint BridgeCos={mb}")
        print(f"      [A #{w['idx_a']}] {w['text_a']}")
        print(f"      [B #{w['idx_b']}] {w['text_b']}")
        for st in w["steps"]:
            line = (
                f"      t={st['t']:.2f} | cosA={st['cos_to_a']:.3f} cosB={st['cos_to_b']:.3f} | "
                f"Top1[#{st['top1_idx']}, {st['top1_cos']:.3f}]: {st['top1_text']}"
            )
            if st["bridge_idx"] is not None:
                line += f"  ||  Bridge[#{st['bridge_idx']}, {st['bridge_cos']:.3f}]: {st['bridge_text']}"
            print(line)


# =====================================================================================================
# 8. Section 5: Gate 2D — Discourse Continuity (Frozen P0 v4 NextClauseHead)
# =====================================================================================================


@torch.no_grad()
def run_section_5_gate2d_discourse_continuity(
    bundle: Dict[str, Any],
    z_god_cpu: torch.Tensor,
    z_unit_cpu: torch.Tensor,
    tokenizer: Any,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    student: HolographicCharEncoderV3CUDA = bundle["student"]
    arch = bundle["arch"]
    max_seq_len = int(arch["max_seq_len"])
    pad_id = int(arch["pad_token_id"])

    teacher_bundle = bundle.get("teacher_bundle")
    next_head = teacher_bundle.get("next_clause_head") if teacher_bundle is not None else None
    has_next_head = next_head is not None

    n_total = int(z_god_cpu.shape[0])

    def _project_next(z_in_cpu: torch.Tensor) -> torch.Tensor:
        if next_head is None:
            return F.normalize(z_in_cpu.float(), p=2, dim=-1, eps=1e-8)
        out_chunks: List[torch.Tensor] = []
        bs = 256
        with _fp32_autocast_ctx(device.type):
            for st in range(0, z_in_cpu.shape[0], bs):
                ed = min(st + bs, z_in_cpu.shape[0])
                zb = z_in_cpu[st:ed].to(device=device, dtype=torch.float32)
                qb = F.normalize(next_head(zb).float(), p=2, dim=-1, eps=1e-8)
                out_chunks.append(qb.cpu())
        return torch.cat(out_chunks, dim=0)

    # 5A: Pool Consecutive Clauses Continuity
    if n_total >= 4:
        q_all = _project_next(z_god_cpu)
        q_curr = q_all[:-1]
        q_next = q_all[1:]
        k_curr = z_unit_cpu[:-1]
        k_next = z_unit_cpu[1:]

        sim_fwd = (q_curr * k_next).sum(dim=-1)
        sim_rev = (q_next * k_curr).sum(dim=-1)
        next_fwd_vs_rev_acc = float((sim_fwd > sim_rev).float().mean().item())

        rng = np.random.default_rng(seed + 505)
        n_pairs = n_total - 1
        rand_idx = np.empty(n_pairs, dtype=np.int64)
        for t in range(n_pairs):
            cand = int(rng.integers(0, n_total))
            tries = 0
            while abs(cand - t) <= 5 and tries < 20:
                cand = int(rng.integers(0, n_total))
                tries += 1
            if cand == t:
                cand = (t + n_total // 2) % n_total
            rand_idx[t] = cand
        rand_idx_t = torch.from_numpy(rand_idx).long()
        sim_rand = (q_curr * z_unit_cpu[rand_idx_t]).sum(dim=-1)
        if n_pairs > 4096:
            auc_sub = torch.linspace(0, n_pairs - 1, steps=4096).long()
            adj_auc = _roc_auc_torch(sim_fwd[auc_sub], sim_rand[auc_sub])
        else:
            adj_auc = _roc_auc_torch(sim_fwd, sim_rand)

        raw_sim_adj = (k_curr * k_next).sum(dim=-1)
        raw_sim_rand = (k_curr * z_unit_cpu[rand_idx_t]).sum(dim=-1)
        if n_pairs > 4096:
            raw_adj_auc = _roc_auc_torch(raw_sim_adj[auc_sub], raw_sim_rand[auc_sub])
        else:
            raw_adj_auc = _roc_auc_torch(raw_sim_adj, raw_sim_rand)

        # Exact pool retrieval Top-1 / Top-5 / MRR
        top1_hits = 0
        top5_hits = 0
        mrr_sum = 0.0
        rank_sum = 0.0
        bs_ret = 256
        k_pool_t = z_unit_cpu.T
        for st in range(0, n_pairs, bs_ret):
            ed = min(st + bs_ret, n_pairs)
            sims = q_curr[st:ed] @ k_pool_t
            row_ids = torch.arange(ed - st)
            self_cols = torch.arange(st, ed)
            true_cols = self_cols + 1
            sims[row_ids, self_cols] = float("-inf")
            true_scores = sims[row_ids, true_cols].unsqueeze(1)
            ranks = (sims > true_scores).sum(dim=1) + 1
            top1_hits += int((ranks == 1).sum().item())
            top5_hits += int((ranks <= 5).sum().item())
            mrr_sum += float((1.0 / ranks.float()).sum().item())
            rank_sum += float(ranks.float().sum().item())

        pool_next_top1 = float(top1_hits) / float(n_pairs)
        pool_next_top5 = float(top5_hits) / float(n_pairs)
        pool_next_mrr = float(mrr_sum) / float(n_pairs)
        pool_next_mean_rank = float(rank_sum) / float(n_pairs)
        pool_mean_fwd_cos = float(sim_fwd.mean().item())
        pool_mean_rev_cos = float(sim_rev.mean().item())
        pool_mean_rand_cos = float(sim_rand.mean().item())
    else:
        adj_auc = 0.5
        raw_adj_auc = 0.5
        next_fwd_vs_rev_acc = 0.5
        pool_next_top1 = 0.0
        pool_next_top5 = 0.0
        pool_next_mrr = 0.0
        pool_next_mean_rank = float(max(n_total, 1))
        pool_mean_fwd_cos = 0.0
        pool_mean_rev_cos = 0.0
        pool_mean_rand_cos = 0.0

    # 5B: Curated 8-Pair Zero-Overlap Next-Clause Intuition Ranking
    cur_curr = [p[0] for p in CURATED_NEXT_CLAUSE_PAIRS]
    cur_next = [p[1] for p in CURATED_NEXT_CLAUSE_PAIRS]
    with _fp32_autocast_ctx(device.type):
        xc, mc = _tokenize_texts_to_tensor(cur_curr, tokenizer, max_seq_len, pad_id, device)
        xn, mn = _tokenize_texts_to_tensor(cur_next, tokenizer, max_seq_len, pad_id, device)
        zc_cur = student(xc, mc).float().cpu()
        zn_cur = student(xn, mn).float().cpu()

    qc_cur = _project_next(zc_cur)
    qn_cur = _project_next(zn_cur)
    kc_cur = F.normalize(zc_cur, p=2, dim=-1, eps=1e-8)
    kn_cur = F.normalize(zn_cur, p=2, dim=-1, eps=1e-8)

    sim_cur = qc_cur @ kn_cur.T  # (8, 8)
    n_cur = len(CURATED_NEXT_CLAUSE_PAIRS)
    eye_cur = torch.eye(n_cur, dtype=torch.bool)
    cur_pos_cos = float(sim_cur[eye_cur].mean().item())
    cur_neg_cos = float(sim_cur[~eye_cur].mean().item())

    cur_rows: List[Dict[str, Any]] = []
    cur_hits = 0
    cur_mrr_sum = 0.0
    cur_fwd_gt_rev = 0
    for i, (sc, sn) in enumerate(CURATED_NEXT_CLAUSE_PAIRS):
        s_true = float(sim_cur[i, i].item())
        s_rev = float((qn_cur[i] * kc_cur[i]).sum().item())
        rank_i = int((sim_cur[i] > s_true).sum().item()) + 1
        top1_j = int(sim_cur[i].argmax().item())
        if rank_i == 1:
            cur_hits += 1
        cur_mrr_sum += 1.0 / float(rank_i)
        if s_true > s_rev:
            cur_fwd_gt_rev += 1
        cur_rows.append(
            {
                "curr": sc,
                "true_next": sn,
                "true_rank": rank_i,
                "fwd_cos": s_true,
                "rev_cos": s_rev,
                "fwd_gt_rev": bool(s_true > s_rev),
                "top1_pred": cur_next[top1_j],
            }
        )

    return {
        "has_next_clause_head": has_next_head,
        "pool_size": n_total,
        "adj_auc": float(adj_auc),
        "raw_adj_auc": float(raw_adj_auc),
        "next_fwd_vs_rev_acc": float(next_fwd_vs_rev_acc),
        "pool_next_top1": float(pool_next_top1),
        "pool_next_top5": float(pool_next_top5),
        "pool_next_mrr": float(pool_next_mrr),
        "pool_next_mean_rank": float(pool_next_mean_rank),
        "pool_mean_fwd_cos": float(pool_mean_fwd_cos),
        "pool_mean_rev_cos": float(pool_mean_rev_cos),
        "pool_mean_rand_cos": float(pool_mean_rand_cos),
        "curated_top1": float(cur_hits) / float(n_cur),
        "curated_mrr": float(cur_mrr_sum) / float(n_cur),
        "curated_fwd_vs_rev_acc": float(cur_fwd_gt_rev) / float(n_cur),
        "curated_pos_cos": cur_pos_cos,
        "curated_neg_cos": cur_neg_cos,
        "curated_pairs": cur_rows,
    }


def print_section_5_report(s5: Dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print("🔗 [Section 5] Gate 2D — Discourse Continuity (Frozen P0 v4 NextClauseHead)")
    print("=" * 100)
    head_tag = "Frozen P0 v4 NextClauseHead" if s5["has_next_clause_head"] else "Identity Fallback (No NextHead)"
    print(
        f"  • Head Mode     : {head_tag}\n"
        f"  • Pool (N={s5['pool_size']:,}) : AdjAUC={s5['adj_auc']:.4f} (raw={s5['raw_adj_auc']:.4f}) | "
        f"Fwd>Rev={s5['next_fwd_vs_rev_acc']*100:.2f}% "
        f"(fwd={s5['pool_mean_fwd_cos']:.4f}, rev={s5['pool_mean_rev_cos']:.4f}, rand={s5['pool_mean_rand_cos']:.4f})\n"
        f"  • Pool Retrieval: Next Top-1={s5['pool_next_top1']*100:.2f}% | "
        f"Top-5={s5['pool_next_top5']*100:.2f}% | MRR={s5['pool_next_mrr']:.4f} | "
        f"MeanRank={s5['pool_next_mean_rank']:.1f}"
    )
    print(
        f"\n  ▶ Curated 8-Pair Zero-Overlap Next-Clause Intuition "
        f"(Top-1={s5['curated_top1']*100:.1f}% | MRR={s5['curated_mrr']:.3f} | "
        f"Fwd>Rev={s5['curated_fwd_vs_rev_acc']*100:.1f}% | "
        f"Pos={s5['curated_pos_cos']:.4f} vs Neg={s5['curated_neg_cos']:.4f}):"
    )
    for i, r in enumerate(s5["curated_pairs"], start=1):
        dir_tag = "FWD>REV" if r["fwd_gt_rev"] else "REV>=FWD"
        print(
            f"    #{i} Rank={r['true_rank']}/8 | cos={r['fwd_cos']:.3f} vs rev={r['rev_cos']:.3f} [{dir_tag}] | "
            f"{r['curr']} -> {r['true_next']}"
        )


# =====================================================================================================
# 9. Section 6: Graduation Gate Verdict & Side-by-Side Comparison
# =====================================================================================================


def compute_graduation_verdict(
    s1: Dict[str, Any],
    s2: Dict[str, Any],
    s3: Dict[str, Any],
    s4: Dict[str, Any],
    s5: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Computes structured PASS / WARN / FAIL graduation gate verdict:
      - Gate 1 (vocal_cord_32d):
          char_top1 >= 0.995, pr >= 30.0, pc1 <= 0.05, mask_diff <= 1e-5 -> PASS/FAIL
      - Gate 2 (holographic_1024d):
          paraphrase_top1 >= 0.90, long_swap_max_delta_pos >= 0.30,
          next_fwd_vs_rev_acc >= 0.58, z_god_pr >= 40.0,
          and (if SONAR/teacher ran) rel_spearman >= 0.90 (PASS), 0.85..0.90 (WARN), < 0.85 (FAIL).
    """
    # Gate 1
    g1_char = float(s1["subspace_char_top1_acc"])
    g1_pr = float(s1["subspace_participation_ratio"])
    g1_pc1 = float(s1["subspace_pc1_var_ratio"])
    g1_mask = float(s1["masked_vs_auto_mask_max_diff"])

    g1_checks = {
        "char_top1": {"value": g1_char, "threshold": ">= 0.995", "passed": g1_char >= 0.995},
        "pr": {"value": g1_pr, "threshold": ">= 30.0", "passed": g1_pr >= 30.0},
        "pc1": {"value": g1_pc1, "threshold": "<= 0.05", "passed": g1_pc1 <= 0.05},
        "mask_diff": {"value": g1_mask, "threshold": "<= 1e-5", "passed": g1_mask <= 1e-5},
    }
    g1_status = "PASS" if all(c["passed"] for c in g1_checks.values()) else "FAIL"

    # Gate 2
    para_top1 = float(s4["paraphrase_retrieval"]["top1_acc"])
    long_swap_val = s3["long_swap_summary"].get("mean_max_delta_pos")
    next_fwd_rev = float(s5["next_fwd_vs_rev_acc"])
    z_pr = float(s2["z_god_pr"])
    rel_sp = s2.get("rel_spearman") if s2.get("sonar_pool_ran") else None

    g2_checks: Dict[str, Dict[str, Any]] = {
        "paraphrase_top1": {
            "value": para_top1,
            "threshold": ">= 0.90",
            "status": "PASS" if para_top1 >= 0.90 else "FAIL",
            "passed": para_top1 >= 0.90,
        },
        "long_swap_max_delta_pos": {
            "value": float(long_swap_val) if long_swap_val is not None else None,
            "threshold": ">= 0.30",
            "status": (
                ("PASS" if float(long_swap_val) >= 0.30 else "FAIL")
                if long_swap_val is not None
                else "WARN"
            ),
            "passed": (float(long_swap_val) >= 0.30) if long_swap_val is not None else None,
        },
        "next_fwd_vs_rev_acc": {
            "value": next_fwd_rev,
            "threshold": ">= 0.58",
            "status": "PASS" if next_fwd_rev >= 0.58 else "FAIL",
            "passed": next_fwd_rev >= 0.58,
        },
        "z_god_pr": {
            "value": z_pr,
            "threshold": ">= 40.0",
            "status": "PASS" if z_pr >= 40.0 else "FAIL",
            "passed": z_pr >= 40.0,
        },
    }
    if rel_sp is not None:
        rel_f = float(rel_sp)
        if rel_f >= 0.90:
            rel_status = "PASS"
        elif rel_f >= 0.85:
            rel_status = "WARN"
        else:
            rel_status = "FAIL"
        g2_checks["rel_spearman"] = {
            "value": rel_f,
            "threshold": ">= 0.90 (WARN 0.85..0.90)",
            "status": rel_status,
            "passed": rel_f >= 0.85,
        }
    else:
        g2_checks["rel_spearman"] = {
            "value": None,
            "threshold": ">= 0.90 (WARN 0.85..0.90, optional)",
            "status": "SKIP",
            "passed": None,
        }

    g2_statuses = [c["status"] for c in g2_checks.values() if c["status"] != "SKIP"]
    if "FAIL" in g2_statuses:
        g2_status = "FAIL"
    elif "WARN" in g2_statuses:
        g2_status = "WARN"
    else:
        g2_status = "PASS"

    if g1_status == "FAIL" or g2_status == "FAIL":
        overall = "FAIL"
    elif g1_status == "WARN" or g2_status == "WARN":
        overall = "WARN"
    else:
        overall = "PASS"

    return {
        "overall_status": overall,
        "vocal_cord_32d": {
            "status": g1_status,
            "checks": g1_checks,
        },
        "holographic_1024d": {
            "status": g2_status,
            "checks": g2_checks,
        },
    }


def _extract_flat_summary_metrics(report: Dict[str, Any]) -> Dict[str, Optional[float]]:
    s0 = report["section_0_metadata"]
    s1 = report["section_1_gate1_vocal_cord"]
    s2 = report["section_2_gate2a_geometry"]
    s3 = report["section_3_gate2b_unfold_swap"]
    s4 = report["section_4_gate2c_semantics"]
    s5 = report["section_5_gate2d_continuity"]
    su = s2.get("student_unfold_vs_gt") or {}

    return {
        "global_step": float(s0["global_step"]),
        "g1_char_top1": float(s1["subspace_char_top1_acc"]),
        "g1_subspace_pr": float(s1["subspace_participation_ratio"]),
        "g1_subspace_pc1": float(s1["subspace_pc1_var_ratio"]),
        "g1_stiefel_err": float(s1["stiefel_ortho_fro_err"]),
        "g1_mask_diff": float(s1["masked_vs_auto_mask_max_diff"]),
        "g2_z_god_pr": float(s2["z_god_pr"]),
        "g2_pairwise_cos_mean": float(s2["pairwise_cos_mean"]),
        "g2_rel_spearman": float(s2["rel_spearman"]) if s2.get("rel_spearman") is not None else None,
        "g2_l1_gate_acc": float(su["l1_gate_acc"]) if "l1_gate_acc" in su else None,
        "g2_l2_gate_acc": float(su["l2_gate_acc"]) if "l2_gate_acc" in su else None,
        "g2_l2_pos_mae": float(su["l2_pos_mae"]) if "l2_pos_mae" in su else None,
        "g2_long_swap_max_dpos": (
            float(s3["long_swap_summary"]["mean_max_delta_pos"])
            if s3["long_swap_summary"].get("mean_max_delta_pos") is not None
            else None
        ),
        "g2_short_swap_max_dpos": (
            float(s3["short_swap_summary"]["mean_max_delta_pos"])
            if s3["short_swap_summary"].get("mean_max_delta_pos") is not None
            else None
        ),
        "g2_paraphrase_top1": float(s4["paraphrase_retrieval"]["top1_acc"]),
        "g2_paraphrase_gap": float(s4["paraphrase_retrieval"]["cos_gap"]),
        "g2_en_zh_cos": float(s4["cross_lingual"]["mean_en_zh_cos"]),
        "g2_slerp_mid_bridge_cos": float(s4["slerp_walks"]["mean_midpoint_bridge_cos"]),
        "g2_adj_auc": float(s5["adj_auc"]),
        "g2_next_fwd_vs_rev": float(s5["next_fwd_vs_rev_acc"]),
        "g2_pool_next_top1": float(s5["pool_next_top1"]),
        "g2_pool_next_mrr": float(s5["pool_next_mrr"]),
        "g2_curated_next_top1": float(s5["curated_top1"]),
    }


def build_side_by_side_comparison(
    report_a: Dict[str, Any],
    report_b: Dict[str, Any],
) -> Dict[str, Any]:
    flat_a = _extract_flat_summary_metrics(report_a)
    flat_b = _extract_flat_summary_metrics(report_b)

    rows: Dict[str, Dict[str, Optional[float]]] = {}
    for k in flat_a.keys():
        va = flat_a[k]
        vb = flat_b[k]
        delta = (vb - va) if (va is not None and vb is not None) else None
        rows[k] = {"ckpt_a": va, "ckpt_b": vb, "delta_b_minus_a": delta}

    return {
        "ckpt_a": report_a["section_0_metadata"]["ckpt_dir"],
        "step_a": report_a["section_0_metadata"]["global_step"],
        "verdict_a": report_a["gate_verdict"]["overall_status"],
        "ckpt_b": report_b["section_0_metadata"]["ckpt_dir"],
        "step_b": report_b["section_0_metadata"]["global_step"],
        "verdict_b": report_b["gate_verdict"]["overall_status"],
        "metrics": rows,
    }


def print_section_6_verdict_and_compare(
    verdict: Dict[str, Any],
    comparison: Optional[Dict[str, Any]] = None,
) -> None:
    print("\n" + "=" * 100)
    print(f"🏁 [Section 6] Graduation Gate Verdict Summary — OVERALL: {verdict['overall_status']}")
    print("=" * 100)

    g1 = verdict["vocal_cord_32d"]
    print(f"\n  ▶ Gate 1 (`vocal_cord_32d`): [{g1['status']}]")
    for k, info in g1["checks"].items():
        tag = "PASS" if info["passed"] else "FAIL"
        val_s = f"{info['value']:.2e}" if k == "mask_diff" else f"{info['value']:.4f}"
        print(f"      [{tag}] {k:<24s} = {val_s:<12s} (target {info['threshold']})")

    g2 = verdict["holographic_1024d"]
    print(f"\n  ▶ Gate 2 (`holographic_1024d`): [{g2['status']}]")
    for k, info in g2["checks"].items():
        val_s = f"{info['value']:.4f}" if info["value"] is not None else "N/A"
        print(f"      [{info['status']:<4s}] {k:<24s} = {val_s:<12s} (target {info['threshold']})")

    if comparison is not None:
        print("\n" + "-" * 100)
        print(
            f"📊 Side-by-Side Comparison: "
            f"A=step_{comparison['step_a']} ({comparison['verdict_a']}) vs "
            f"B=step_{comparison['step_b']} ({comparison['verdict_b']})"
        )
        print(f"  {'Metric':<26s} | {'Ckpt A':>12s} | {'Ckpt B':>12s} | {'Delta (B-A)':>12s}")
        print("  " + "-" * 72)
        for k, row in comparison["metrics"].items():
            if row["ckpt_a"] is None and row["ckpt_b"] is None:
                continue
            fmt = "{:.2e}" if k == "g1_mask_diff" else ("{:.0f}" if k == "global_step" else "{:.4f}")
            sa = fmt.format(row["ckpt_a"]) if row["ckpt_a"] is not None else "N/A"
            sb = fmt.format(row["ckpt_b"]) if row["ckpt_b"] is not None else "N/A"
            sd = (
                (f"{row['delta_b_minus_a']:+.2e}" if k == "g1_mask_diff" else f"{row['delta_b_minus_a']:+.4f}")
                if row["delta_b_minus_a"] is not None
                else "N/A"
            )
            print(f"  {k:<26s} | {sa:>12s} | {sb:>12s} | {sd:>12s}")


# =====================================================================================================
# 10. Public Pipeline & CLI Entry Point
# =====================================================================================================


def _load_pool_texts_strict(parquet_path: str, pool_size: int) -> List[str]:
    texts, status = load_clause_texts_graceful(
        parquet_path=parquet_path, pool_size=pool_size, no_text=False
    )
    if texts is None and parquet_path == "data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet":
        fallback_pq = "data/Basic_ZH/chunked_mixed_omni.parquet"
        if os.path.exists(fallback_pq) or os.path.exists(os.path.join(PROJECT_ROOT, fallback_pq)):
            texts, status = load_clause_texts_graceful(
                parquet_path=fallback_pq, pool_size=pool_size, no_text=False
            )
    if texts is None or len(texts) == 0:
        raise FileNotFoundError(
            f"Phase 1 v3 showcase requires readable Parquet clauses: {status}"
        )
    return texts[:pool_size]


def _maybe_load_sonar(
    no_sonar: bool,
    sonar_model: str,
    local_files_only: bool,
    device: torch.device,
    sonar_teacher_override: Optional[FrozenSonarOnlineTeacherCUDA] = None,
) -> Tuple[Optional[FrozenSonarOnlineTeacherCUDA], str]:
    if no_sonar:
        return None, "disabled_by_no_sonar"
    if sonar_teacher_override is not None:
        st = sonar_teacher_override.to(device).eval()
        for p in st.parameters():
            p.requires_grad_(False)
        return st, "injected"
    try:
        sonar_dtype = (
            torch.bfloat16
            if device.type == "cuda"
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        st = FrozenSonarOnlineTeacherCUDA(
            model_name_or_path=sonar_model,
            src_lang="zho_Hans",
            dtype=sonar_dtype,
            local_files_only=local_files_only,
        ).to(device)
        st.eval()
        for p in st.parameters():
            p.requires_grad_(False)
        return st, f"loaded({sonar_model})"
    except Exception as exc:
        msg = f"unavailable({type(exc).__name__}: {exc})"
        print(f"⚠️  [SONAR] Could not load frozen SONAR teacher ({msg}); continuing in student-only mode.")
        return None, msg


@torch.no_grad()
def _run_single_checkpoint_audit(
    ckpt_dir: str,
    teacher_ckpt: Optional[str],
    texts: Sequence[str],
    tokenizer: Any,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA],
    batch_size: int,
    sonar_batch_size: int,
    skip_teacher_pool: bool,
    config_file: str,
    emb_dir: str,
    device: torch.device,
    seed: int,
    teacher_bundle_override: Optional[Dict[str, Any]] = None,
    print_reports: bool = True,
) -> Dict[str, Any]:
    bundle = load_p1_v3_bundle(
        ckpt_dir=ckpt_dir,
        teacher_ckpt_dir=None if teacher_bundle_override is not None else teacher_ckpt,
        device=device,
    )
    if teacher_bundle_override is not None:
        if int(teacher_bundle_override["arch"]["z_dim"]) == int(bundle["arch"]["z_dim"]):
            bundle["teacher_bundle"] = teacher_bundle_override
            bundle["teacher_status"] = (
                f"reused(step={teacher_bundle_override.get('global_step', 0)})"
            )

    # Guard SONAR dim compatibility against teacher if both loaded
    eff_sonar = sonar_teacher
    if eff_sonar is not None and bundle["teacher_bundle"] is not None:
        expected_sonar_dim = int(bundle["teacher_bundle"]["arch"]["emb_dims"][-1])
        actual_sonar_dim = int(getattr(eff_sonar, "hidden_size", expected_sonar_dim))
        if actual_sonar_dim != expected_sonar_dim:
            print(
                f"⚠️  [SONAR] Dim mismatch (sonar={actual_sonar_dim} != teacher_seq_dim={expected_sonar_dim}); "
                f"disabling SONAR audit."
            )
            eff_sonar = None

    s0 = run_section_0_metadata_and_speed(bundle, texts, tokenizer=tokenizer, device=device)
    if print_reports:
        print_section_0_report(s0, device=device)

    s1, z_god_cpu, z_unit_cpu = run_section_1_gate1_vocal_cord(
        bundle=bundle,
        texts=texts,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
    )
    if print_reports:
        print_section_1_report(s1)

    s2 = run_section_2_gate2a_geometry_and_alignment(
        bundle=bundle,
        z_god_cpu=z_god_cpu,
        z_unit_cpu=z_unit_cpu,
        texts=texts,
        sonar_teacher=eff_sonar,
        skip_teacher_pool=skip_teacher_pool,
        sonar_batch_size=sonar_batch_size,
        config_file=config_file,
        emb_dir=emb_dir,
        device=device,
    )
    if print_reports:
        print_section_2_report(s2)

    s3 = run_section_3_gate2b_unfold_and_swap(
        bundle=bundle,
        z_god_cpu=z_god_cpu,
        texts=texts,
        tokenizer=tokenizer,
        sonar_teacher=eff_sonar,
        device=device,
    )
    if print_reports:
        print_section_3_report(s3)

    s4 = run_section_4_gate2c_semantics_and_slerp(
        bundle=bundle,
        z_god_cpu=z_god_cpu,
        z_unit_cpu=z_unit_cpu,
        texts=texts,
        tokenizer=tokenizer,
        sonar_teacher=eff_sonar,
        device=device,
        seed=seed,
    )
    if print_reports:
        print_section_4_report(s4)

    s5 = run_section_5_gate2d_discourse_continuity(
        bundle=bundle,
        z_god_cpu=z_god_cpu,
        z_unit_cpu=z_unit_cpu,
        tokenizer=tokenizer,
        device=device,
        seed=seed,
    )
    if print_reports:
        print_section_5_report(s5)

    verdict = compute_graduation_verdict(s1=s1, s2=s2, s3=s3, s4=s4, s5=s5)

    return {
        "device": str(device),
        "section_0_metadata": s0,
        "section_1_gate1_vocal_cord": s1,
        "section_2_gate2a_geometry": s2,
        "section_3_gate2b_unfold_swap": s3,
        "section_4_gate2c_semantics": s4,
        "section_5_gate2d_continuity": s5,
        "gate_verdict": verdict,
        "_teacher_bundle_ref": bundle["teacher_bundle"],
    }


@torch.no_grad()
def run_showcase(
    args: Union[argparse.Namespace, Dict[str, Any]],
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Executes the complete Phase 1 v3 graduation showcase & 2,048-clause blind audit suite
    strictly in `torch.no_grad()` FP32 mode and returns a JSON-serializable report dictionary.
    """
    if isinstance(args, dict):
        ns = argparse.Namespace(**args)
    else:
        ns = args

    ckpt_dir = str(getattr(ns, "ckpt_dir", "checkpoints/p1_v3"))
    teacher_ckpt = getattr(ns, "teacher_ckpt", "checkpoints/p0_v4/p0_v4_muvera_sonar_step_48000")
    compare_ckpt = str(getattr(ns, "compare_ckpt", "") or "").strip()
    parquet_path = str(
        getattr(ns, "parquet_path", "data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet")
    )
    config_file = str(getattr(ns, "config_file", "dataset_config.json"))
    emb_dir = str(getattr(ns, "emb_dir", "embs"))
    pool_size = int(getattr(ns, "pool_size", 2048))
    batch_size = int(getattr(ns, "batch_size", 64))
    sonar_batch_size = int(getattr(ns, "sonar_batch_size", 64))
    sonar_model = str(getattr(ns, "sonar_model", "cointegrated/SONAR_200_text_encoder"))
    device_arg = getattr(ns, "device", "auto")
    local_files_only = bool(getattr(ns, "local_files_only", False))
    no_sonar = bool(getattr(ns, "no_sonar", False))
    skip_teacher_pool = bool(getattr(ns, "skip_teacher_pool", False))
    seed = int(getattr(ns, "seed", 42))
    json_out = str(getattr(ns, "json_out", "") or "").strip()

    torch.manual_seed(seed)
    np.random.seed(seed)
    eff_device = (
        device_arg if isinstance(device_arg, torch.device) else select_device(str(device_arg))
    )
    print(
        f"🚀 [Phase 1 v3 Graduation Showcase] Device={eff_device} | seed={seed} | "
        f"pool_size={pool_size} | no_sonar={no_sonar}"
    )

    eff_tokenizer = tokenizer if tokenizer is not None else CharTokenizer()
    texts = _load_pool_texts_strict(parquet_path=parquet_path, pool_size=pool_size)

    eff_sonar, sonar_status = _maybe_load_sonar(
        no_sonar=no_sonar,
        sonar_model=sonar_model,
        local_files_only=local_files_only,
        device=eff_device,
        sonar_teacher_override=sonar_teacher,
    )

    report = _run_single_checkpoint_audit(
        ckpt_dir=ckpt_dir,
        teacher_ckpt=teacher_ckpt,
        texts=texts,
        tokenizer=eff_tokenizer,
        sonar_teacher=eff_sonar,
        batch_size=batch_size,
        sonar_batch_size=sonar_batch_size,
        skip_teacher_pool=skip_teacher_pool,
        config_file=config_file,
        emb_dir=emb_dir,
        device=eff_device,
        seed=seed,
        print_reports=True,
    )
    reused_teacher = report.pop("_teacher_bundle_ref", None)
    report["sonar_status"] = sonar_status

    comparison: Optional[Dict[str, Any]] = None
    compare_report: Optional[Dict[str, Any]] = None
    if compare_ckpt:
        print("\n" + "#" * 100)
        print(f"🔁 [Compare Mode] Running side-by-side audit on --compare_ckpt: {compare_ckpt}")
        print("#" * 100)
        compare_report = _run_single_checkpoint_audit(
            ckpt_dir=compare_ckpt,
            teacher_ckpt=teacher_ckpt,
            texts=texts,
            tokenizer=eff_tokenizer,
            sonar_teacher=eff_sonar,
            batch_size=batch_size,
            sonar_batch_size=sonar_batch_size,
            skip_teacher_pool=skip_teacher_pool,
            config_file=config_file,
            emb_dir=emb_dir,
            device=eff_device,
            seed=seed,
            teacher_bundle_override=reused_teacher,
            print_reports=False,
        )
        compare_report.pop("_teacher_bundle_ref", None)
        comparison = build_side_by_side_comparison(report, compare_report)

    print_section_6_verdict_and_compare(report["gate_verdict"], comparison=comparison)

    report["comparison"] = comparison
    report["compare_report"] = compare_report
    clean_report = _sanitize_for_json(report)

    if json_out:
        out_abs = os.path.abspath(json_out)
        out_parent = os.path.dirname(out_abs)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        with open(out_abs, "w", encoding="utf-8") as f:
            json.dump(clean_report, f, indent=2, ensure_ascii=False)
        print(f"\n💾 [JSON] Saved graduation showcase report to: {out_abs}")

    gc.collect()
    return clean_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 1 v3 HolographicCharEncoderV3CUDA Graduation Showcase & "
            "Local 2,048-Clause Blind Audit Suite (Gate 1 + Gate 2)"
        )
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="checkpoints/p1_v3",
        help="Phase 1 v3 checkpoint directory or parent directory containing step_* checkpoints",
    )
    parser.add_argument(
        "--teacher_ckpt",
        type=str,
        default="checkpoints/p0_v4/p0_v4_muvera_sonar_step_48000",
        help="Frozen Phase 0 v4 teacher checkpoint directory (pass '' to disable)",
    )
    parser.add_argument(
        "--compare_ckpt",
        type=str,
        default="",
        help="Optional second Phase 1 v3 checkpoint for side-by-side delta table",
    )
    parser.add_argument(
        "--parquet_path",
        type=str,
        default="data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet",
        help="Parquet file with aligned clause chunks",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default="dataset_config.json",
        help="Optional dataset config JSON for local 5-teacher .npz discovery",
    )
    parser.add_argument(
        "--emb_dir",
        type=str,
        default="embs",
        help="Optional local 5-teacher .npz root directory (gracefully skipped if absent)",
    )
    parser.add_argument("--pool_size", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--sonar_batch_size", type=int, default=64)
    parser.add_argument(
        "--sonar_model",
        type=str,
        default="cointegrated/SONAR_200_text_encoder",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
    )
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--no_sonar", action="store_true")
    parser.add_argument("--skip_teacher_pool", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json_out", type=str, default="")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_showcase(args)


if __name__ == "__main__":
    main()
