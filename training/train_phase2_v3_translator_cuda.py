#!/usr/bin/env python3
"""
Phase 2 v3 Production Training Pipeline for `ContinuousToTextTranslator32DCUDA`.

Trains the #074/#075-proven 32-D continuous character-subspace translator against a
frozen Phase 1 v3 (`HolographicCharEncoderV3CUDA`) or Phase 1 v2 (`TinyCharEncoderCUDA`)
encoder across variable-length clauses (`max_seq_len=128`, breaking the 32-char wall).

Key properties:
  - Auto-loads frozen Phase 1 v3 (`phase1_v3_charencoder.safetensors` / `student.pt` +
    `char_subspace_stats.pt`) or v2 (`TinyCharEncoderCUDA`) via `--encoder_ckpt` &
    `--encoder_version auto|v3|v2`.
  - Multi-format corpus reader (`.parquet`, `.jsonl`, `.json`, `.txt`) with optional
    punctuation splitting (`--split_by_punctuation`) and strict document-disjoint
    train/val split (`--val_ratio`).
  - Automatic `sub_std` calibration pass over valid frozen-encoder `h_sub` tokens.
  - Strict Graveyard #1/#2 & #075 training: clean noiseless valid centers, widened
    per-item PAD noise `u ~ U(0.0, 0.25) * sub_std`, decoupled `valid_head`, FP32 loss
    accumulation under BF16/FP16 AMP, cosine warmup LR, gradient clipping.
  - Periodic 4-sigma noise-robustness evaluation (`sigma in [0.0, 0.05, 0.10, 0.20]`)
    reporting Overall / Short (<=32) / Long (33..128) Token Acc & Valid/PAD Acc.
  - Exports `translator_32d_step_<N>` and `translator_32d_best` (`.pt` + `.safetensors`
    + `_meta.json`), `--auto_resume`, rolling checkpoint pruning, Colab Drive mount
    guard (#064), and optional `--hf_ckpt_repo` mirroring.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from contextlib import nullcontext
import glob
import json
import math
import random
import re
import shutil
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from safetensors.torch import load_file as load_safetensors_file
from torch.utils.data import DataLoader, Dataset

# Ensure repository root is importable regardless of cwd
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_cuda import (
    TinyCharEncoderCUDA,
    load_mlx_safetensors_into_torch,
)
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase2_translator_v3_cuda import (
    ContinuousToTextTranslator32DCUDA,
    load_translator_v3_checkpoint,
    save_translator_v3_checkpoint,
)
from training.core.char_tokenizer import CharTokenizer
from training.data.dialogue_dataset import (
    _clean_forum_boilerplate,
    _split_into_raw_clauses,
    _split_overlong_span,
)
from training.infra.colab_drive_guard import (
    assert_colab_drive_mounted,
    cosine_warmup_lr_schedule,
    mirror_checkpoint_to_hf_hub,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def _torch_load_compat(path: str, map_location: Union[str, torch.device] = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        return torch.load(path, map_location=map_location, weights_only=False)


# ==============================================================================
# 1. Frozen Phase 1 Encoder Auto-Resolution & Loading (v3 + v2 Compatible)
# ==============================================================================

_ENCODER_WEIGHT_CANDIDATES: Tuple[str, ...] = (
    "phase1_v3_charencoder.safetensors",
    "phase1_charencoder.safetensors",
    "student.safetensors",
    "student.pt",
)


def _find_encoder_weight_in_dir(ckpt_dir: str) -> Optional[str]:
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    for fn in _ENCODER_WEIGHT_CANDIDATES:
        cand = os.path.join(ckpt_dir, fn)
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return cand
    return None


def _extract_encoder_step(ckpt_dir: str) -> int:
    stats_path = os.path.join(ckpt_dir, "char_subspace_stats.pt")
    if os.path.isfile(stats_path) and os.path.getsize(stats_path) > 0:
        try:
            st = _torch_load_compat(stats_path, map_location="cpu")
            if isinstance(st, dict) and st.get("global_step") is not None:
                return int(st["global_step"])
        except Exception:
            pass

    dl_path = os.path.join(ckpt_dir, "dataloader.json")
    if os.path.isfile(dl_path) and os.path.getsize(dl_path) > 0:
        try:
            with open(dl_path, "r", encoding="utf-8") as f:
                dl = json.load(f)
            if isinstance(dl, dict) and dl.get("global_step") is not None:
                return int(dl["global_step"])
        except Exception:
            pass

    m = re.search(r"(?:^|_)step_(\d+)$", os.path.basename(os.path.normpath(ckpt_dir)))
    return int(m.group(1)) if m else 0


def resolve_phase1_encoder_checkpoint(encoder_ckpt: str) -> Tuple[str, str]:
    """
    Resolves `--encoder_ckpt` into `(weight_file_path, ckpt_dir)`.
    Accepts:
      - a direct `.safetensors` or `.pt` file path,
      - a single checkpoint directory containing Phase 1 v3/v2 weights, or
      - a parent directory containing `*_step_*`, `*_best`, or `*_latest_emergency`
        subdirectories (picks highest step, preferring regular/best over emergency).
    """
    if not encoder_ckpt or not os.path.exists(encoder_ckpt):
        raise FileNotFoundError(f"Phase 1 encoder checkpoint not found: {encoder_ckpt}")

    if os.path.isfile(encoder_ckpt):
        return encoder_ckpt, os.path.dirname(os.path.abspath(encoder_ckpt))

    direct = _find_encoder_weight_in_dir(encoder_ckpt)
    if direct is not None:
        return direct, encoder_ckpt

    candidates: List[Tuple[int, int, int, str, str]] = []
    for entry in sorted(os.listdir(encoder_ckpt)):
        child = os.path.join(encoder_ckpt, entry)
        w_path = _find_encoder_weight_in_dir(child)
        if w_path is None:
            continue
        is_emerg = (
            entry.endswith("_latest_emergency")
            or entry.endswith("_emergency")
            or entry == "latest_emergency"
        )
        is_best = entry == "best" or entry.endswith("_best")
        step_val = _extract_encoder_step(child)
        candidates.append((step_val, 0 if is_emerg else 1, 1 if is_best else 0, w_path, child))

    if not candidates:
        raise FileNotFoundError(
            f"No Phase 1 v3/v2 weights ({_ENCODER_WEIGHT_CANDIDATES}) found under: {encoder_ckpt}"
        )

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[4]))
    best = candidates[-1]
    print(
        f"[Encoder] Auto-resolved Phase 1 checkpoint: {best[4]} "
        f"(weight={os.path.basename(best[3])}, step={best[0]})"
    )
    return best[3], best[4]


def _load_raw_state_dict(weight_path: str) -> Dict[str, torch.Tensor]:
    if weight_path.endswith(".safetensors"):
        return dict(load_safetensors_file(weight_path))
    obj = _torch_load_compat(weight_path, map_location="cpu")
    if isinstance(obj, dict) and "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
        return obj["model_state_dict"]
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    if isinstance(obj, dict):
        return obj
    raise ValueError(f"Unsupported encoder state_dict format in {weight_path}: {type(obj)}")


def _infer_encoder_arch(
    state_dict: Dict[str, torch.Tensor],
    stats_meta: Dict[str, Any],
    train_args: Dict[str, Any],
    detected_version: str,
    default_vocab_size: int = 8000,
    default_pad_token_id: int = 256,
) -> Dict[str, Any]:
    arch_meta = (
        dict(stats_meta["arch_config"])
        if isinstance(stats_meta.get("arch_config"), dict)
        else {}
    )

    # Shape inference directly from state_dict tensors
    tok_w = state_dict.get("tok_emb.weight")
    inferred_vocab = int(tok_w.shape[0]) if tok_w is not None else int(default_vocab_size)
    inferred_d_model = int(tok_w.shape[1]) if tok_w is not None else 1024

    layer_indices = set()
    for k in state_dict.keys():
        m = re.match(r"^layers\.(\d+)\.", k)
        if m:
            layer_indices.add(int(m.group(1)))
    inferred_n_layers = (max(layer_indices) + 1) if layer_indices else 6

    inv_freq = state_dict.get("layers.0.rope.inv_freq")
    if inv_freq is not None and inv_freq.numel() > 0:
        head_dim = int(inv_freq.numel()) * 2
        inferred_n_heads = max(1, inferred_d_model // max(head_dim, 1))
    else:
        inferred_n_heads = 8 if inferred_d_model % 8 == 0 else max(1, inferred_d_model // 64)

    sub_w = state_dict.get("char_subspace_proj.weight")
    inferred_d_sub = int(sub_w.shape[0]) if sub_w is not None else int(stats_meta.get("d_sub", 32))

    def _pick(key: str, default: Any, arg_aliases: Tuple[str, ...] = ()) -> Any:
        if key in arch_meta and arch_meta[key] is not None:
            return arch_meta[key]
        if key in stats_meta and stats_meta[key] is not None:
            return stats_meta[key]
        for alias in (key, *arg_aliases):
            if alias in train_args and train_args[alias] is not None:
                return train_args[alias]
        return default

    cfg: Dict[str, Any] = {
        "vocab_size": int(_pick("vocab_size", inferred_vocab)),
        "d_model": int(_pick("d_model", inferred_d_model, ("student_d_model",))),
        "n_heads": int(_pick("n_heads", inferred_n_heads, ("student_n_heads",))),
        "n_layers": int(_pick("n_layers", inferred_n_layers, ("student_n_layers",))),
        "max_seq_len": int(_pick("max_seq_len", 512)),
        "d_sub": int(_pick("d_sub", inferred_d_sub, ("student_d_sub",))),
        "pad_token_id": int(_pick("pad_token_id", default_pad_token_id)),
    }

    if detected_version == "v3":
        holo_dict = state_dict.get("holo_pooler.holo_dict")
        glob_lin = state_dict.get("holo_pooler.glob_lin.weight")
        pos_mlp0 = state_dict.get("holo_pooler.pos_mlp.0.weight")

        inferred_num_slots = int(holo_dict.shape[0]) if holo_dict is not None else 32
        inferred_slot_code_dim = int(holo_dict.shape[1]) if holo_dict is not None else 64
        inferred_z_dim = (
            int(holo_dict.shape[2])
            if holo_dict is not None
            else (int(glob_lin.shape[0]) if glob_lin is not None else cfg["d_model"])
        )
        inferred_num_pos_freqs = int(pos_mlp0.shape[1]) // 2 if pos_mlp0 is not None else 8
        default_slot_heads = 4 if inferred_slot_code_dim % 4 == 0 else (
            2 if inferred_slot_code_dim % 2 == 0 else 1
        )

        cfg.update(
            {
                "z_dim": int(_pick("z_dim", inferred_z_dim)),
                "num_slots": int(_pick("num_slots", inferred_num_slots)),
                "slot_code_dim": int(_pick("slot_code_dim", inferred_slot_code_dim)),
                "num_pos_freqs": int(_pick("num_pos_freqs", inferred_num_pos_freqs)),
                "slot_attn_heads": int(_pick("slot_attn_heads", default_slot_heads)),
                "sphere_scale": bool(_pick("sphere_scale", True)),
            }
        )
    else:
        out_proj = state_dict.get("out_proj.weight")
        inferred_z_dim = int(out_proj.shape[0]) if out_proj is not None else cfg["d_model"]
        cfg["z_dim"] = int(_pick("z_dim", inferred_z_dim))

    return cfg


def load_frozen_phase1_encoder(
    encoder_ckpt: str,
    device: torch.device,
    encoder_version: str = "auto",
    default_vocab_size: int = 8000,
    default_pad_token_id: int = 256,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Loads and permanently freezes a Phase 1 v3 (`HolographicCharEncoderV3CUDA`) or
    Phase 1 v2 (`TinyCharEncoderCUDA`) character encoder from `encoder_ckpt`.

    Returns:
        `(encoder, encoder_info_dict)`
    """
    if encoder_version not in ("auto", "v3", "v2"):
        raise ValueError(f"Unsupported encoder_version={encoder_version!r}; expected auto|v3|v2")

    weight_path, ckpt_dir = resolve_phase1_encoder_checkpoint(encoder_ckpt)
    state_dict = _load_raw_state_dict(weight_path)

    stats_meta: Dict[str, Any] = {}
    stats_path = os.path.join(ckpt_dir, "char_subspace_stats.pt")
    if os.path.isfile(stats_path) and os.path.getsize(stats_path) > 0:
        loaded_st = _torch_load_compat(stats_path, map_location="cpu")
        if isinstance(loaded_st, dict):
            stats_meta = loaded_st

    train_args: Dict[str, Any] = {}
    ta_path = os.path.join(ckpt_dir, "training_args.json")
    if os.path.isfile(ta_path) and os.path.getsize(ta_path) > 0:
        try:
            with open(ta_path, "r", encoding="utf-8") as f:
                loaded_ta = json.load(f)
            if isinstance(loaded_ta, dict):
                train_args = loaded_ta
        except Exception:
            train_args = {}

    if encoder_version == "auto":
        has_holo_keys = any(k.startswith("holo_pooler.") for k in state_dict.keys())
        arch_meta = stats_meta.get("arch_config") if isinstance(stats_meta.get("arch_config"), dict) else {}
        is_v3_meta = (
            stats_meta.get("version") == 3
            or arch_meta.get("version") == 3
            or "num_slots" in arch_meta
            or os.path.basename(weight_path) == "phase1_v3_charencoder.safetensors"
        )
        detected_version = "v3" if (has_holo_keys or is_v3_meta) else "v2"
    else:
        detected_version = encoder_version

    arch_cfg = _infer_encoder_arch(
        state_dict=state_dict,
        stats_meta=stats_meta,
        train_args=train_args,
        detected_version=detected_version,
        default_vocab_size=default_vocab_size,
        default_pad_token_id=default_pad_token_id,
    )

    if detected_version == "v3":
        encoder: nn.Module = HolographicCharEncoderV3CUDA(
            vocab_size=arch_cfg["vocab_size"],
            d_model=arch_cfg["d_model"],
            n_heads=arch_cfg["n_heads"],
            n_layers=arch_cfg["n_layers"],
            max_seq_len=arch_cfg["max_seq_len"],
            z_dim=arch_cfg["z_dim"],
            d_sub=arch_cfg["d_sub"],
            pad_token_id=arch_cfg["pad_token_id"],
            num_slots=arch_cfg["num_slots"],
            slot_code_dim=arch_cfg["slot_code_dim"],
            num_pos_freqs=arch_cfg["num_pos_freqs"],
            slot_attn_heads=arch_cfg["slot_attn_heads"],
            sphere_scale=arch_cfg["sphere_scale"],
        )
        encoder.load_state_dict(state_dict, strict=True)
    else:
        encoder = TinyCharEncoderCUDA(
            vocab_size=arch_cfg["vocab_size"],
            d_model=arch_cfg["d_model"],
            n_heads=arch_cfg["n_heads"],
            n_layers=arch_cfg["n_layers"],
            max_seq_len=arch_cfg["max_seq_len"],
            z_dim=arch_cfg["z_dim"],
            d_sub=arch_cfg["d_sub"],
            pad_token_id=arch_cfg["pad_token_id"],
        )
        if weight_path.endswith(".safetensors") and any(
            ".wq." in k or ".net.layers." in k for k in state_dict.keys()
        ):
            load_mlx_safetensors_into_torch(encoder, weight_path)
        else:
            incompat = encoder.load_state_dict(state_dict, strict=False)
            if incompat.missing_keys:
                print(f"[Encoder] v2 compatibility missing keys: {incompat.missing_keys}")
            if incompat.unexpected_keys:
                print(f"[Encoder] v2 compatibility unexpected keys: {incompat.unexpected_keys}")

    # Restore char_token_mean / char_subspace_proj from stats if absent in legacy checkpoint
    with torch.no_grad():
        if "char_token_mean" not in state_dict and isinstance(stats_meta.get("char_token_mean"), torch.Tensor):
            encoder.char_token_mean.copy_(stats_meta["char_token_mean"].detach().float())
        if "char_subspace_proj.weight" not in state_dict:
            if isinstance(stats_meta.get("char_subspace_proj"), torch.Tensor):
                encoder.char_subspace_proj.weight.copy_(
                    stats_meta["char_subspace_proj"].detach().float()
                )
            elif isinstance(stats_meta.get("subspace_proj"), torch.Tensor):
                encoder.char_subspace_proj.weight.copy_(
                    stats_meta["subspace_proj"].detach().float().t()
                )

    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    info = {
        "version": detected_version,
        "encoder_class": encoder.__class__.__name__,
        "weight_path": weight_path,
        "ckpt_dir": ckpt_dir,
        "global_step": int(stats_meta.get("global_step", _extract_encoder_step(ckpt_dir))),
        "arch_config": arch_cfg,
        "d_sub": int(arch_cfg["d_sub"]),
        "d_model": int(arch_cfg["d_model"]),
        "vocab_size": int(arch_cfg["vocab_size"]),
        "pad_token_id": int(arch_cfg["pad_token_id"]),
    }
    print(
        f"[Encoder] Frozen Phase 1 {detected_version} ({info['encoder_class']}) loaded: "
        f"d_model={info['d_model']}, d_sub={info['d_sub']}, vocab={info['vocab_size']}, "
        f"pad_id={info['pad_token_id']}, step={info['global_step']}"
    )
    return encoder, info


# ==============================================================================
# 2. Multi-Format Variable-Length Corpus Reader & Document-Disjoint Split
# ==============================================================================

_TEXT_COLUMN_CANDIDATES: Tuple[str, ...] = (
    "chunks",
    "chunk",
    "clause",
    "text",
    "target",
    "output",
    "response",
    "assistant",
    "answer",
    "completion",
    "content",
    "sentence",
)

_PROMPT_AUX_KEYS: Tuple[str, ...] = (
    "prompt",
    "instruction",
    "question",
    "input",
    "query",
    "user",
)


def _collect_data_files(data_path: Union[str, Sequence[str]]) -> List[str]:
    raw_items: List[str] = []
    if isinstance(data_path, str):
        for piece in data_path.split(","):
            piece = piece.strip()
            if piece:
                raw_items.append(piece)
    else:
        for piece in data_path:
            if piece and str(piece).strip():
                raw_items.append(str(piece).strip())

    files: List[str] = []
    for item in raw_items:
        if os.path.isdir(item):
            for ext in ("*.parquet", "*.jsonl", "*.json", "*.txt"):
                files.extend(glob.glob(os.path.join(item, ext)))
        elif "*" in item or "?" in item:
            files.extend(glob.glob(item))
        elif os.path.isfile(item):
            files.append(item)
        else:
            raise FileNotFoundError(f"Corpus path not found: {item}")

    resolved = sorted(set(files))
    if not resolved:
        raise FileNotFoundError(f"No readable corpus files (.parquet/.jsonl/.json/.txt) found at: {data_path}")
    return resolved


def _segment_text_variable_length(
    text: str,
    max_clause_chars: int,
    min_len: int,
    split_by_punctuation: bool,
    rng: random.Random,
) -> List[str]:
    """
    Produces variable-length clauses spanning BOTH short (`<= 32` chars) and long
    (`33..max_clause_chars` chars) regimes, breaking the legacy 32-char wall.
    """
    cleaned = _clean_forum_boilerplate(text)
    if not cleaned or len(cleaned) < min_len:
        return []

    if not split_by_punctuation:
        if len(cleaned) <= max_clause_chars:
            return [cleaned]
        # Split overlong raw documents into natural multi-clause spans up to max_clause_chars
        raw_clauses = _split_into_raw_clauses(cleaned, short_paren_limit=16) or [cleaned]
        spans: List[str] = []
        buf = ""
        for rc in raw_clauses:
            sub_pieces = (
                _split_overlong_span(rc, max_clause_chars=max_clause_chars, min_clause_chars=max(min_len, 8))
                if len(rc) > max_clause_chars
                else [rc]
            )
            for piece in sub_pieces:
                if not buf:
                    buf = piece
                elif len(buf) + len(piece) <= max_clause_chars:
                    buf = f"{buf}{piece}"
                else:
                    if len(buf) >= min_len:
                        spans.append(buf)
                    buf = piece
        if buf and len(buf) >= min_len:
            spans.append(buf)
        return spans

    # Punctuation-split mode with variable-length grouping (mixes short <=32 and long 33..max_clause_chars)
    raw_clauses = _split_into_raw_clauses(cleaned, short_paren_limit=16) or [cleaned]
    bounded: List[str] = []
    for rc in raw_clauses:
        if len(rc) > max_clause_chars:
            bounded.extend(
                _split_overlong_span(rc, max_clause_chars=max_clause_chars, min_clause_chars=max(min_len, 6))
            )
        elif len(rc) >= min_len:
            bounded.append(rc)

    if len(bounded) <= 1:
        return [c for c in bounded if len(c) >= min_len]

    results: List[str] = []
    i = 0
    while i < len(bounded):
        # 55% short single-clause target (<=32), 45% multi-clause target up to max_clause_chars
        target_budget = 32 if rng.random() < 0.55 else rng.randint(min(36, max_clause_chars), max_clause_chars)
        acc = bounded[i]
        i += 1
        while i < len(bounded) and len(acc) + len(bounded[i]) <= target_budget:
            acc = f"{acc}{bounded[i]}"
            i += 1
        if len(acc) >= min_len:
            results.append(acc)
    return results


def _extract_texts_from_json_obj(
    obj: Any,
    text_col: Optional[str] = None,
    include_prompts: bool = True,
) -> List[str]:
    if isinstance(obj, str):
        return [obj]
    if not isinstance(obj, dict):
        return []

    texts: List[str] = []
    if text_col and text_col in obj and obj[text_col]:
        val = obj[text_col]
        if isinstance(val, list):
            texts.extend(str(x) for x in val if x)
        else:
            texts.append(str(val))
        return texts

    # OpenAI / ShareGPT conversational lists
    for conv_key in ("messages", "conversations"):
        turns = obj.get(conv_key)
        if isinstance(turns, list):
            for turn in turns:
                if isinstance(turn, dict):
                    content = turn.get("content", turn.get("value", ""))
                    if content and isinstance(content, str):
                        texts.append(content)
            if texts:
                return texts

    for key in _TEXT_COLUMN_CANDIDATES:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
            break
        elif isinstance(val, list):
            valid_items = [str(x) for x in val if isinstance(x, str) and x.strip()]
            if valid_items:
                texts.extend(valid_items)
                break

    if include_prompts:
        for p_key in _PROMPT_AUX_KEYS:
            val = obj.get(p_key)
            if isinstance(val, str) and val.strip():
                texts.append(val)
                break

    return texts


def load_text_records(
    data_path: Union[str, Sequence[str]],
    max_seq_len: int = 128,
    min_len: int = 2,
    max_clause_chars: Optional[int] = None,
    split_by_punctuation: bool = False,
    text_col: Optional[str] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """
    Loads `(doc_id, text_clause)` pairs from `.parquet`, `.jsonl`, `.json`, or `.txt`.
    """
    files = _collect_data_files(data_path)
    eff_max_chars = (
        int(max_clause_chars)
        if max_clause_chars is not None and int(max_clause_chars) > 0
        else max(8, int(max_seq_len) - 4)
    )
    rng = random.Random(int(seed))
    records: List[Tuple[str, str]] = []

    for f_idx, fpath in enumerate(files):
        if max_samples and len(records) >= max_samples:
            break

        lower = fpath.lower()
        if lower.endswith(".parquet"):
            try:
                import pyarrow.parquet as pq

                table = pq.read_table(fpath)
                col_names = list(table.column_names)
                chosen_col = text_col if (text_col and text_col in col_names) else next(
                    (c for c in _TEXT_COLUMN_CANDIDATES if c in col_names), None
                )
                if chosen_col is None:
                    raise ValueError(
                        f"Parquet file {fpath} has no recognizable text column "
                        f"(available={col_names}; pass --text_col explicitly)."
                    )
                doc_col = next((c for c in ("doc_id", "document_id", "id", "source_id") if c in col_names), None)
                text_vals = table[chosen_col].to_pylist()
                doc_vals = table[doc_col].to_pylist() if doc_col is not None else None
            except ImportError:
                import pandas as pd

                df = pd.read_parquet(fpath)
                col_names = list(df.columns)
                chosen_col = text_col if (text_col and text_col in col_names) else next(
                    (c for c in _TEXT_COLUMN_CANDIDATES if c in col_names), None
                )
                if chosen_col is None:
                    raise ValueError(
                        f"Parquet file {fpath} has no recognizable text column (available={col_names})."
                    )
                doc_col = next((c for c in ("doc_id", "document_id", "id", "source_id") if c in col_names), None)
                text_vals = df[chosen_col].tolist()
                doc_vals = df[doc_col].tolist() if doc_col is not None else None

            for row_idx, raw_text in enumerate(text_vals):
                if max_samples and len(records) >= max_samples:
                    break
                if raw_text is None:
                    continue
                doc_id = (
                    f"{f_idx}:{doc_vals[row_idx]}"
                    if doc_vals is not None and doc_vals[row_idx] is not None
                    else f"{f_idx}:{row_idx}"
                )
                for seg in _segment_text_variable_length(
                    str(raw_text), eff_max_chars, min_len, split_by_punctuation, rng
                ):
                    records.append((doc_id, seg))
                    if max_samples and len(records) >= max_samples:
                        break

        elif lower.endswith(".jsonl"):
            with open(fpath, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    if max_samples and len(records) >= max_samples:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    doc_raw = (
                        obj.get("doc_id", obj.get("document_id", obj.get("id")))
                        if isinstance(obj, dict)
                        else None
                    )
                    doc_id = f"{f_idx}:{doc_raw}" if doc_raw is not None else f"{f_idx}:{line_idx}"
                    for raw_text in _extract_texts_from_json_obj(obj, text_col=text_col):
                        for seg in _segment_text_variable_length(
                            raw_text, eff_max_chars, min_len, split_by_punctuation, rng
                        ):
                            records.append((doc_id, seg))
                            if max_samples and len(records) >= max_samples:
                                break
                        if max_samples and len(records) >= max_samples:
                            break

        elif lower.endswith(".json"):
            with open(fpath, "r", encoding="utf-8") as f:
                payload = json.load(f)
            items = payload if isinstance(payload, list) else [payload]
            for item_idx, obj in enumerate(items):
                if max_samples and len(records) >= max_samples:
                    break
                doc_raw = (
                    obj.get("doc_id", obj.get("document_id", obj.get("id")))
                    if isinstance(obj, dict)
                    else None
                )
                doc_id = f"{f_idx}:{doc_raw}" if doc_raw is not None else f"{f_idx}:{item_idx}"
                for raw_text in _extract_texts_from_json_obj(obj, text_col=text_col):
                    for seg in _segment_text_variable_length(
                        raw_text, eff_max_chars, min_len, split_by_punctuation, rng
                    ):
                        records.append((doc_id, seg))
                        if max_samples and len(records) >= max_samples:
                            break
                    if max_samples and len(records) >= max_samples:
                        break

        elif lower.endswith(".txt"):
            with open(fpath, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    if max_samples and len(records) >= max_samples:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    doc_id = f"{f_idx}:{line_idx}"
                    for seg in _segment_text_variable_length(
                        line, eff_max_chars, min_len, split_by_punctuation, rng
                    ):
                        records.append((doc_id, seg))
                        if max_samples and len(records) >= max_samples:
                            break

    if not records:
        raise ValueError(
            f"Loaded 0 valid clauses (min_len={min_len}, max_seq_len={max_seq_len}) from {data_path}"
        )
    return records


def split_records_document_disjoint(
    records: Sequence[Tuple[str, str]],
    val_ratio: float = 0.02,
    max_val_samples: int = 2000,
    seed: int = 42,
) -> Tuple[List[str], List[str], Dict[str, int]]:
    """
    Splits `(doc_id, text)` records into strictly document-disjoint train and val text lists.
    """
    doc_to_texts: Dict[str, List[str]] = {}
    for doc_id, text in records:
        doc_to_texts.setdefault(doc_id, []).append(text)

    unique_docs = list(doc_to_texts.keys())
    rng = random.Random(int(seed))
    rng.shuffle(unique_docs)

    if len(unique_docs) < 2:
        all_texts = [t for _, t in records]
        rng.shuffle(all_texts)
        n_val = max(1, min(int(round(len(all_texts) * val_ratio)), max_val_samples, len(all_texts) - 1))
        val_texts = all_texts[:n_val]
        train_texts = all_texts[n_val:] if len(all_texts) > n_val else all_texts
        return train_texts, val_texts, {
            "train_docs": len(unique_docs),
            "val_docs": len(unique_docs),
            "doc_disjoint": 0,
        }

    target_val_samples = max(1, min(int(round(len(records) * float(val_ratio))), int(max_val_samples)))
    val_docs = set()
    val_count = 0
    for doc_id in unique_docs:
        if len(val_docs) >= len(unique_docs) - 1:
            break
        val_docs.add(doc_id)
        val_count += len(doc_to_texts[doc_id])
        if val_count >= target_val_samples:
            break

    train_texts: List[str] = []
    val_texts: List[str] = []
    for doc_id in unique_docs:
        if doc_id in val_docs:
            val_texts.extend(doc_to_texts[doc_id])
        else:
            train_texts.extend(doc_to_texts[doc_id])

    if max_val_samples > 0 and len(val_texts) > max_val_samples:
        rng.shuffle(val_texts)
        val_texts = val_texts[:max_val_samples]

    return train_texts, val_texts, {
        "train_docs": len(unique_docs) - len(val_docs),
        "val_docs": len(val_docs),
        "doc_disjoint": 1,
    }


class VariableLengthClauseDataset(Dataset):
    """
    Tokenizes variable-length clauses into `[<BOS>, ..., <EOS>]` sequences bounded by
    `max_valid_len = max_seq_len - 2` (reserving >= 2 trailing `<PAD>` slots in every
    batch so `valid_head` always observes exact `<EOS> -> <PAD>` transitions).
    """

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: CharTokenizer,
        max_seq_len: int = 128,
        min_len: int = 2,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.min_len = int(min_len)
        self.pad_token_id = int(tokenizer.pad_token_id)
        self.eos_token_id = int(tokenizer.eos_token_id)
        self.max_valid_len = max(4, self.max_seq_len - 2)

        self.token_seqs: List[List[int]] = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=True)
            if len(ids) < self.min_len + 2:
                continue
            if len(ids) > self.max_valid_len:
                ids = ids[: self.max_valid_len - 1] + [self.eos_token_id]
            self.token_seqs.append(ids)

        if not self.token_seqs:
            raise ValueError(
                f"VariableLengthClauseDataset produced 0 sequences (min_len={min_len}, max_seq_len={max_seq_len})."
            )

    def __len__(self) -> int:
        return len(self.token_seqs)

    def __getitem__(self, idx: int) -> List[int]:
        return self.token_seqs[idx]


def make_padded_collate_fn(
    pad_token_id: int,
    max_seq_len: int,
    fixed_seq_len: bool = False,
):
    pad_id = int(pad_token_id)
    max_l = int(max_seq_len)

    def _collate(batch_seqs: Sequence[List[int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = len(batch_seqs)
        lengths = [len(s) for s in batch_seqs]
        if fixed_seq_len:
            pad_len = max_l
        else:
            # Always keep >= 4 PAD slots (capped at max_seq_len) for strong valid/PAD boundary learning
            pad_len = min(max_l, max(max(lengths) + 4, 16))
        token_ids = torch.full((bsz, pad_len), pad_id, dtype=torch.long)
        valid_mask = torch.zeros((bsz, pad_len), dtype=torch.float32)
        seq_lens = torch.tensor(lengths, dtype=torch.long)
        for i, seq in enumerate(batch_seqs):
            l_i = min(len(seq), pad_len)
            token_ids[i, :l_i] = torch.tensor(seq[:l_i], dtype=torch.long)
            valid_mask[i, :l_i] = 1.0
        return token_ids, valid_mask, seq_lens

    return _collate


# ==============================================================================
# 3. Calibration (`sub_std`) & 4-Sigma Noise-Robustness Evaluation
# ==============================================================================


@torch.no_grad()
def calibrate_sub_std(
    encoder: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    d_sub: int,
    max_samples: int = 8192,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Computes exact FP32 per-dimension standard deviation `sub_std (d_sub,)` strictly
    over valid (`valid_mask > 0`) tokens produced by the frozen Phase 1 encoder.
    """
    encoder.eval()
    amp_device_type = "cuda" if device.type == "cuda" else "cpu"

    count = 0
    sum_vec = torch.zeros(d_sub, dtype=torch.float64, device=device)
    sum_sq_vec = torch.zeros(d_sub, dtype=torch.float64, device=device)
    seen_samples = 0

    for token_ids, valid_mask, _seq_lens in dataloader:
        token_ids = token_ids.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        with torch.autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp):
            h_sub = encoder.encode_char_subspace(token_ids, attention_mask=valid_mask, center=True)

        valid_bool = valid_mask > 0
        if bool(valid_bool.any().item()):
            vals = h_sub.float()[valid_bool].double()
            sum_vec += vals.sum(dim=0)
            sum_sq_vec += (vals * vals).sum(dim=0)
            count += int(vals.size(0))

        seen_samples += int(token_ids.size(0))
        if max_samples > 0 and seen_samples >= max_samples:
            break

    if count <= 1:
        return torch.ones(d_sub, dtype=torch.float32, device=device)

    mean = sum_vec / float(count)
    var = (sum_sq_vec / float(count) - mean * mean).clamp(min=0.0)
    sub_std = torch.sqrt(var).float().clamp(min=1e-4)
    return sub_std


@torch.no_grad()
def evaluate_translator_32d_noise_sweep(
    translator: ContinuousToTextTranslator32DCUDA,
    encoder: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    sigmas: Sequence[float] = (0.0, 0.05, 0.10, 0.20),
    short_max_len: int = 32,
    seed: int = 42,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """
    Runs deterministic multi-sigma noise-robustness evaluation (`sigma in [0.0..0.20]`)
    over the validation split, reporting:
      - `token_acc_overall`
      - `token_acc_short` (clauses with valid length <= `short_max_len`, default 32)
      - `token_acc_long`  (clauses with valid length > `short_max_len`, e.g. 33..128)
      - `valid_pad_acc`, `valid_acc`, `pad_acc`
    """
    translator.eval()
    encoder.eval()
    amp_device_type = "cuda" if device.type == "cuda" else "cpu"
    sub_std_dev = translator.sub_std.detach().float().to(device).view(1, 1, -1)

    # Encode validation split once into CPU float32 buffers so all 4 sigmas share exact encoded inputs
    cached_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for token_ids, valid_mask, seq_lens in val_loader:
        token_ids_d = token_ids.to(device, non_blocking=True)
        valid_mask_d = valid_mask.to(device, non_blocking=True)
        with torch.autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp):
            h_sub = encoder.encode_char_subspace(token_ids_d, attention_mask=valid_mask_d, center=True)
        cached_batches.append(
            (
                h_sub.detach().float().cpu(),
                token_ids.cpu(),
                (valid_mask > 0).cpu(),
                seq_lens.cpu(),
            )
        )

    sweep: Dict[str, Dict[str, float]] = {}
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)

    for sigma in sigmas:
        sigma_f = float(sigma)
        tot_c, tot_n = 0, 0
        sh_c, sh_n = 0, 0
        lg_c, lg_n = 0, 0
        vp_c, vp_n = 0, 0
        val_c, val_n = 0, 0
        pad_c, pad_n = 0, 0

        for h_sub_cpu, t_ids_cpu, v_bool_cpu, seq_lens_cpu in cached_batches:
            h_sub = h_sub_cpu.to(device, non_blocking=True)
            t_ids = t_ids_cpu.to(device, non_blocking=True)
            v_bool = v_bool_cpu.to(device, non_blocking=True)
            p_bool = ~v_bool
            seq_lens = seq_lens_cpu.to(device, non_blocking=True)

            if sigma_f > 0.0:
                noise = torch.randn(h_sub.shape, generator=gen, dtype=torch.float32).to(device)
                x_in = h_sub + sigma_f * sub_std_dev * noise
            else:
                x_in = h_sub

            vocab_logits, valid_logits = translator(x_in, apply_neighbor_jitter=False)
            preds = vocab_logits.argmax(dim=-1)
            v_preds = valid_logits.argmax(dim=-1)
            correct = preds == t_ids

            tot_c += int(correct[v_bool].sum().item())
            tot_n += int(v_bool.sum().item())

            is_short = seq_lens <= int(short_max_len)
            is_long = seq_lens > int(short_max_len)
            sh_mask = v_bool & is_short.unsqueeze(1)
            lg_mask = v_bool & is_long.unsqueeze(1)
            sh_c += int(correct[sh_mask].sum().item())
            sh_n += int(sh_mask.sum().item())
            lg_c += int(correct[lg_mask].sum().item())
            lg_n += int(lg_mask.sum().item())

            v_label = v_bool.long()
            vp_c += int((v_preds == v_label).sum().item())
            vp_n += int(v_label.numel())
            val_c += int((v_preds[v_bool] == 1).sum().item())
            val_n += int(v_bool.sum().item())
            pad_c += int((v_preds[p_bool] == 0).sum().item())
            pad_n += int(p_bool.sum().item())

        sweep[f"{sigma_f:.2f}"] = {
            "sigma": sigma_f,
            "token_acc_overall": tot_c / max(tot_n, 1),
            "token_acc_short": sh_c / max(sh_n, 1) if sh_n > 0 else float("nan"),
            "token_acc_long": lg_c / max(lg_n, 1) if lg_n > 0 else float("nan"),
            "valid_pad_acc": vp_c / max(vp_n, 1),
            "valid_acc": val_c / max(val_n, 1),
            "pad_acc": pad_c / max(pad_n, 1) if pad_n > 0 else 1.0,
            "n_valid_tokens": float(tot_n),
            "n_short_tokens": float(sh_n),
            "n_long_tokens": float(lg_n),
            "n_pad_tokens": float(pad_n),
        }

    # Replace NaN with overall acc ONLY in JSON-safe summary if a split lacked short or long clauses
    clean_metrics = sweep.get("0.00", next(iter(sweep.values())))
    noisy_key = "0.20" if "0.20" in sweep else sorted(sweep.keys())[-1]
    noisy_metrics = sweep[noisy_key]
    selection_score = (
        0.50 * float(clean_metrics["token_acc_overall"])
        + 0.30 * float(noisy_metrics["token_acc_overall"])
        + 0.20 * float(noisy_metrics["valid_pad_acc"])
    )

    for s_key, row in sweep.items():
        if math.isnan(row["token_acc_short"]):
            row["token_acc_short"] = -1.0
        if math.isnan(row["token_acc_long"]):
            row["token_acc_long"] = -1.0

    return {
        "clean": sweep.get("0.00", clean_metrics),
        "noise_sweep": sweep,
        "selection_score": float(selection_score),
    }


# ==============================================================================
# 4. Checkpoint Lifecycle (Auto-Resume, Rolling Prune, HF Hub Mirror)
# ==============================================================================


def _expected_ckpt_dir(out_dir: str, prefix: str, step: int, kind: str = "step") -> str:
    if kind == "best":
        base = "best"
    elif kind == "emergency":
        base = "latest_emergency"
    else:
        base = f"step_{int(step)}"
    folder = f"{prefix}_{base}" if prefix else base
    return os.path.join(out_dir, folder)


def _is_valid_translator_ckpt_dir(ckpt_dir: str) -> Tuple[bool, Optional[int]]:
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return False, None
    has_weights = any(
        os.path.isfile(os.path.join(ckpt_dir, fn))
        and os.path.getsize(os.path.join(ckpt_dir, fn)) > 0
        for fn in ("translator_32d.safetensors", "translator_32d.pt")
    )
    if not has_weights:
        return False, None

    meta_path = os.path.join(ckpt_dir, "translator_32d_meta.json")
    if os.path.isfile(meta_path) and os.path.getsize(meta_path) > 0:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and meta.get("global_step") is not None:
                return True, int(meta["global_step"])
        except Exception:
            pass

    m = re.search(r"(?:^|_)step_(\d+)$", os.path.basename(os.path.normpath(ckpt_dir)))
    return True, (int(m.group(1)) if m else 0)


def resolve_latest_translator_checkpoint(out_dir: str, prefix: str) -> Optional[str]:
    if not out_dir or not os.path.isdir(out_dir):
        return None
    step_re = re.compile(rf"^{re.escape(prefix)}_step_(\d+)$" if prefix else r"^step_(\d+)$")
    emerg_name = f"{prefix}_latest_emergency" if prefix else "latest_emergency"

    candidates: List[Tuple[int, int, str]] = []
    for entry in os.listdir(out_dir):
        is_emerg = entry == emerg_name
        is_step = bool(step_re.match(entry))
        if not (is_emerg or is_step):
            continue
        cand = os.path.join(out_dir, entry)
        ok, step_val = _is_valid_translator_ckpt_dir(cand)
        if not ok or step_val is None:
            continue
        candidates.append((step_val, 0 if is_emerg else 1, cand))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[-1][2]


def prune_old_translator_checkpoints(out_dir: str, prefix: str, keep_last: int) -> List[str]:
    removed: List[str] = []
    if keep_last <= 0 or not out_dir or not os.path.isdir(out_dir):
        return removed

    step_re = re.compile(rf"^{re.escape(prefix)}_step_(\d+)$" if prefix else r"^step_(\d+)$")
    emerg_name = f"{prefix}_latest_emergency" if prefix else "latest_emergency"

    valid_steps: List[Tuple[int, str]] = []
    for entry in os.listdir(out_dir):
        if not step_re.match(entry):
            continue
        cand = os.path.join(out_dir, entry)
        ok, step_val = _is_valid_translator_ckpt_dir(cand)
        if ok and step_val is not None:
            valid_steps.append((step_val, cand))

    valid_steps.sort(key=lambda item: (item[0], item[1]))
    if len(valid_steps) > keep_last:
        for _step, old_path in valid_steps[:-keep_last]:
            shutil.rmtree(old_path, ignore_errors=True)
            removed.append(old_path)

    if valid_steps:
        newest_step = valid_steps[-1][0]
        emerg_path = os.path.join(out_dir, emerg_name)
        if os.path.isdir(emerg_path):
            ok_e, e_step = _is_valid_translator_ckpt_dir(emerg_path)
            if (not ok_e) or (e_step is not None and e_step <= newest_step):
                shutil.rmtree(emerg_path, ignore_errors=True)
                removed.append(emerg_path)
    return removed


def _mirror_translator_ckpt(ckpt_dir: str, hf_ckpt_repo: Optional[str]) -> bool:
    if not hf_ckpt_repo:
        return False
    return mirror_checkpoint_to_hf_hub(
        ckpt_dir=ckpt_dir,
        hf_ckpt_repo=hf_ckpt_repo,
        include_optimizer=False,
        subfolder_prefix="p2_v3",
        stage_label="Phase 2 v3 Translator32D",
    )


# ==============================================================================
# 5. CLI Argument Parser & Main Training Loop
# ==============================================================================


def get_phase2_v3_translator_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2 v3 Production Training: ContinuousToTextTranslator32DCUDA "
            "(Frozen Phase 1 v3/v2 Encoder, Variable-Length Clauses up to max_seq_len=128)"
        )
    )

    # Frozen Phase 1 encoder
    parser.add_argument(
        "--encoder_ckpt",
        type=str,
        required=True,
        help="Path to frozen Phase 1 v3 or v2 encoder checkpoint (dir, parent dir, .safetensors, or .pt)",
    )
    parser.add_argument(
        "--encoder_version",
        type=str,
        default="auto",
        choices=["auto", "v3", "v2"],
        help="Phase 1 encoder architecture version (default: auto-detect from checkpoint)",
    )

    # Corpus & variable-length clauses
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/Basic_ZH/chunked_mixed_omni.parquet",
        help="Corpus path(s): .parquet, .jsonl, .json, .txt, directory, glob, or comma-separated list",
    )
    parser.add_argument(
        "--text_col",
        type=str,
        default=None,
        help="Explicit text/clause column or JSON key name (auto-detected if omitted)",
    )
    parser.add_argument("--max_seq_len", type=int, default=128, help="Max token length (breaks 32-char wall)")
    parser.add_argument("--min_len", type=int, default=2, help="Minimum clause character length")
    parser.add_argument(
        "--max_clause_chars",
        type=int,
        default=None,
        help="Max characters per clause (defaults to max_seq_len - 4)",
    )
    parser.add_argument(
        "--split_by_punctuation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Split long records on punctuation into mixed short (<=32) & long (33..max_clause_chars) clauses",
    )
    parser.add_argument(
        "--fixed_seq_len",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pad every batch to exact --max_seq_len instead of dynamic batch padding",
    )
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on loaded clauses")
    parser.add_argument("--val_ratio", type=float, default=0.02, help="Document-disjoint validation ratio")
    parser.add_argument("--max_val_samples", type=int, default=2000, help="Cap on validation set size")
    parser.add_argument("--calib_samples", type=int, default=8192, help="Samples used for initial sub_std calibration")

    # Translator architecture & Graveyard #1/#2/#075 hyperparameters
    parser.add_argument("--d_sub", type=int, default=32, help="Character subspace dimension (auto-aligned to encoder)")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Translator hidden width")
    parser.add_argument("--neighbor_jitter_std", type=float, default=0.05, help="Neighbor-only jitter std scale")
    parser.add_argument(
        "--pad_noise_max",
        type=float,
        default=0.25,
        help="#075 widened per-item PAD noise upper bound U(0, pad_noise_max) * sub_std",
    )
    parser.add_argument(
        "--valid_loss_weight",
        type=float,
        default=1.0,
        help="Weight of decoupled valid/PAD CE loss",
    )

    # Optimization & schedule
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--val_batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=0, help="If > 0, stop after this many optimizer steps")
    parser.add_argument("--total_steps", type=int, default=0, help="Cosine schedule horizon (auto if 0)")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    # Precision, device, logging & checkpointing
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
    )
    parser.add_argument("--log_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--out_dir", type=str, default="checkpoints/p2_v3_translator")
    parser.add_argument("--ckpt_prefix", type=str, default="translator_32d")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument(
        "--auto_resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--keep_last_ckpts", type=int, default=3)
    parser.add_argument("--hf_ckpt_repo", type=str, default=None)

    return parser


def _print_noise_sweep_summary(step: int, eval_res: Dict[str, Any]) -> None:
    print(f"  🧪 [Phase 2 v3 Noise-Sweep Eval @ Step {step}] score={eval_res['selection_score']:.5f}")
    for s_key in sorted(eval_res["noise_sweep"].keys(), key=float):
        row = eval_res["noise_sweep"][s_key]
        sh_str = f"{row['token_acc_short']:.4f}" if row["token_acc_short"] >= 0.0 else "n/a"
        lg_str = f"{row['token_acc_long']:.4f}" if row["token_acc_long"] >= 0.0 else "n/a"
        print(
            f"     sigma={s_key} | TokAcc={row['token_acc_overall']:.4f} "
            f"(short<=32: {sh_str}, long>32: {lg_str}) | "
            f"Valid/PAD={row['valid_pad_acc']:.4f} "
            f"(valid={row['valid_acc']:.4f}, pad={row['pad_acc']:.4f})"
        )


def run_phase2_v3_translator_training(
    args: argparse.Namespace,
    tokenizer_override: Optional[CharTokenizer] = None,
) -> Dict[str, Any]:
    args.hf_ckpt_repo = (getattr(args, "hf_ckpt_repo", None) or "").strip() or None

    # Second-0 Colab Drive mount safety guard (#064)
    assert_colab_drive_mounted(args.out_dir)

    _set_seed(int(args.seed))
    device = _resolve_device(str(args.device))
    print(f"\n🚀 [Phase 2 v3 Translator32D] Device: {device} | max_seq_len={args.max_seq_len}")

    tokenizer = tokenizer_override if tokenizer_override is not None else CharTokenizer()

    # 1. Load & freeze Phase 1 v3 / v2 encoder
    encoder, encoder_info = load_frozen_phase1_encoder(
        encoder_ckpt=args.encoder_ckpt,
        device=device,
        encoder_version=args.encoder_version,
        default_vocab_size=int(tokenizer.vocab_size),
        default_pad_token_id=int(tokenizer.pad_token_id),
    )
    eff_d_sub = int(encoder_info["d_sub"])
    eff_vocab_size = int(encoder_info["vocab_size"])
    eff_pad_id = int(encoder_info["pad_token_id"])
    if int(args.d_sub) != eff_d_sub:
        print(f"[Config] Aligning translator d_sub {args.d_sub} -> {eff_d_sub} to match frozen encoder.")
        args.d_sub = eff_d_sub

    # 2. Load multi-format text corpus & build document-disjoint train/val splits
    records = load_text_records(
        data_path=args.data_path,
        max_seq_len=args.max_seq_len,
        min_len=args.min_len,
        max_clause_chars=args.max_clause_chars,
        split_by_punctuation=bool(args.split_by_punctuation),
        text_col=args.text_col,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    train_texts, val_texts, split_info = split_records_document_disjoint(
        records=records,
        val_ratio=args.val_ratio,
        max_val_samples=args.max_val_samples,
        seed=args.seed,
    )
    train_ds = VariableLengthClauseDataset(
        train_texts,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        min_len=args.min_len,
    )
    val_ds = VariableLengthClauseDataset(
        val_texts,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        min_len=args.min_len,
    )

    n_short_tr = sum(1 for seq in train_ds.token_seqs if len(seq) <= 32)
    n_long_tr = len(train_ds.token_seqs) - n_short_tr
    n_short_va = sum(1 for seq in val_ds.token_seqs if len(seq) <= 32)
    n_long_va = len(val_ds.token_seqs) - n_short_va
    print(
        f"[Data] Loaded {len(records):,} records -> Train={len(train_ds):,} "
        f"(short<=32: {n_short_tr:,}, long>32: {n_long_tr:,}) | "
        f"Val={len(val_ds):,} (short<=32: {n_short_va:,}, long>32: {n_long_va:,}) | "
        f"doc_disjoint={bool(split_info['doc_disjoint'])}"
    )

    collate_fn = make_padded_collate_fn(
        pad_token_id=eff_pad_id,
        max_seq_len=args.max_seq_len,
        fixed_seq_len=bool(args.fixed_seq_len),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    calib_loader = DataLoader(
        train_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    # 3. Precision / AMP setup
    if device.type == "cuda" and args.mixed_precision != "fp32":
        bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        if args.mixed_precision == "bf16" or (args.mixed_precision == "auto" and bf16_ok):
            use_amp = True
            amp_dtype = torch.bfloat16
            use_scaler = False
            print("⚡ [AMP] Using CUDA bfloat16 mixed precision (FP32 loss/stats, GradScaler disabled).")
        else:
            use_amp = True
            amp_dtype = torch.float16
            use_scaler = True
            print("⚡ [AMP] Using CUDA float16 mixed precision (FP32 loss/stats, GradScaler enabled).")
    else:
        use_amp = False
        amp_dtype = torch.float32
        use_scaler = False
        print(f"⚡ [AMP] Using full float32 precision on {device.type}.")

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    # 4. Instantiate Translator32D + Optimizer + Optional Auto-Resume
    translator = ContinuousToTextTranslator32DCUDA(
        d_sub=eff_d_sub,
        hidden_dim=args.hidden_dim,
        vocab_size=eff_vocab_size,
        neighbor_jitter_std=args.neighbor_jitter_std,
    ).to(device)

    optimizer = optim.AdamW(
        translator.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    global_step = 0
    best_score = -1.0
    best_dir: Optional[str] = None
    last_eval: Optional[Dict[str, Any]] = None
    last_train_metrics: Dict[str, float] = {}
    loss_history: List[float] = []

    resume_dir = args.resume_from
    if not resume_dir and args.auto_resume:
        resume_dir = resolve_latest_translator_checkpoint(args.out_dir, args.ckpt_prefix)
        if resume_dir:
            print(f"[Auto-Resume] Found latest valid Translator32D checkpoint: {resume_dir}")

    resumed = False
    if resume_dir and os.path.exists(resume_dir):
        print(f"[Resume] Restoring Translator32D + optimizer from {resume_dir}...")
        restored_model, restored_meta = load_translator_v3_checkpoint(
            resume_dir,
            device=device,
            optimizer=optimizer,
        )
        if restored_model.get_config() != translator.get_config():
            translator = restored_model
            optimizer = optim.AdamW(
                translator.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
            )
            load_translator_v3_checkpoint(resume_dir, device=device, optimizer=optimizer)
        else:
            translator.load_state_dict(restored_model.state_dict(), strict=True)
        global_step = int(restored_meta.get("global_step", 0))
        prev_metrics = restored_meta.get("metrics", {})
        if isinstance(prev_metrics, dict) and prev_metrics.get("best_score") is not None:
            best_score = float(prev_metrics["best_score"])
        cand_best = _expected_ckpt_dir(args.out_dir, args.ckpt_prefix, global_step, kind="best")
        if os.path.isdir(cand_best):
            best_dir = cand_best
        resumed = True
        print(f"[Resume] Restored at global_step={global_step} (best_score={best_score:.5f})")

    # Initial `sub_std` calibration pass (fresh runs only; resumed runs keep calibrated sub_std)
    if not resumed:
        print(f"[Calib] Computing initial per-dim sub_std over up to {args.calib_samples} train clauses...")
        sub_std = calibrate_sub_std(
            encoder=encoder,
            dataloader=calib_loader,
            device=device,
            d_sub=eff_d_sub,
            max_samples=args.calib_samples,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        translator.set_sub_std(sub_std)
        print(
            f"[Calib] sub_std calibrated: min={sub_std.min().item():.4f}, "
            f"mean={sub_std.mean().item():.4f}, max={sub_std.max().item():.4f}"
        )

    steps_per_epoch = max(1, len(train_loader))
    if args.total_steps > 0:
        eff_total_steps = int(args.total_steps)
    elif args.max_steps > 0:
        eff_total_steps = int(args.max_steps)
    else:
        eff_total_steps = steps_per_epoch * max(1, int(args.epochs))

    amp_device_type = "cuda" if device.type == "cuda" else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    def _build_ckpt_metrics() -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "train": dict(last_train_metrics),
            "best_score": float(best_score),
            "encoder_info": encoder_info,
        }
        if last_eval is not None:
            payload["eval"] = last_eval
        return payload

    def _run_eval_and_update_best(step_now: int) -> None:
        nonlocal best_score, best_dir, last_eval
        last_eval = evaluate_translator_32d_noise_sweep(
            translator=translator,
            encoder=encoder,
            val_loader=val_loader,
            device=device,
            seed=args.seed,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        _print_noise_sweep_summary(step_now, last_eval)
        score = float(last_eval["selection_score"])
        if score > best_score:
            best_score = score
            target_best = _expected_ckpt_dir(args.out_dir, args.ckpt_prefix, step_now, kind="best")
            save_translator_v3_checkpoint(
                out_dir=target_best,
                model=translator,
                optimizer=None,
                global_step=step_now,
                metrics=_build_ckpt_metrics(),
                training_args=vars(args),
            )
            best_dir = target_best
            print(f"  🏆 [Best] Updated {os.path.basename(target_best)} (score={best_score:.5f})")
            _mirror_translator_ckpt(target_best, args.hf_ckpt_repo)
        translator.train()

    final_dir: Optional[str] = None
    last_eval_step = -1

    try:
        stop_early = False
        if args.max_steps > 0 and global_step >= args.max_steps:
            print(
                f"[Train] Resumed global_step={global_step} already >= max_steps={args.max_steps}; "
                f"running final eval/export."
            )
            stop_early = True

        epoch = 0
        while not stop_early:
            if args.max_steps <= 0 and epoch >= args.epochs:
                break
            epoch += 1
            translator.train()

            for token_ids, valid_mask, _seq_lens in train_loader:
                global_step += 1
                lr = cosine_warmup_lr_schedule(
                    step=global_step,
                    max_lr=float(args.lr),
                    warmup_steps=int(args.warmup_steps),
                    total_steps=eff_total_steps,
                    min_lr_ratio=float(args.min_lr_ratio),
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                token_ids = token_ids.to(device, non_blocking=True)
                valid_mask = valid_mask.to(device, non_blocking=True)

                with torch.no_grad():
                    with torch.autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp):
                        h_sub = encoder.encode_char_subspace(
                            token_ids, attention_mask=valid_mask, center=True
                        )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp):
                    loss, metrics = translator.compute_loss(
                        x_phys=h_sub,
                        target_ids=token_ids,
                        valid_mask=valid_mask,
                        pad_noise_max=float(args.pad_noise_max),
                        valid_loss_weight=float(args.valid_loss_weight),
                        apply_neighbor_jitter=True,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(translator.parameters(), max_norm=float(args.grad_clip))
                scaler.step(optimizer)
                scaler.update()

                last_train_metrics = {k: float(v.item()) for k, v in metrics.items()}
                loss_history.append(last_train_metrics["loss_total"])

                if args.log_steps > 0 and (global_step == 1 or global_step % args.log_steps == 0):
                    print(
                        f"Epoch {epoch} | Step {global_step}/{eff_total_steps} | LR {lr:.2e} | "
                        f"Loss {last_train_metrics['loss_total']:.4f} "
                        f"(vocab={last_train_metrics['loss_vocab']:.4f}, "
                        f"valid={last_train_metrics['loss_valid']:.4f}) | "
                        f"TokAcc={last_train_metrics['token_acc']:.4f} | "
                        f"ValidAcc={last_train_metrics['valid_acc']:.4f} "
                        f"(pad={last_train_metrics['pad_acc']:.4f})",
                        flush=True,
                    )

                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    _run_eval_and_update_best(global_step)
                    last_eval_step = global_step

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    step_dir = _expected_ckpt_dir(args.out_dir, args.ckpt_prefix, global_step, kind="step")
                    save_translator_v3_checkpoint(
                        out_dir=step_dir,
                        model=translator,
                        optimizer=optimizer,
                        global_step=global_step,
                        metrics=_build_ckpt_metrics(),
                        training_args=vars(args),
                    )
                    print(f"[Checkpoint] Saved Translator32D checkpoint to {step_dir}")
                    _mirror_translator_ckpt(step_dir, args.hf_ckpt_repo)
                    if args.keep_last_ckpts > 0:
                        pruned = prune_old_translator_checkpoints(
                            args.out_dir, args.ckpt_prefix, args.keep_last_ckpts
                        )
                        if pruned:
                            print(
                                f"[Checkpoint] Pruned {len(pruned)} old checkpoint(s): "
                                f"{[os.path.basename(p) for p in pruned]}"
                            )

                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop_early = True
                    break

        # Final evaluation & final checkpoint export
        if last_eval_step != global_step:
            _run_eval_and_update_best(global_step)

        final_dir = _expected_ckpt_dir(args.out_dir, args.ckpt_prefix, global_step, kind="step")
        save_translator_v3_checkpoint(
            out_dir=final_dir,
            model=translator,
            optimizer=optimizer,
            global_step=global_step,
            metrics=_build_ckpt_metrics(),
            training_args=vars(args),
        )
        _mirror_translator_ckpt(final_dir, args.hf_ckpt_repo)
        if args.keep_last_ckpts > 0:
            prune_old_translator_checkpoints(args.out_dir, args.ckpt_prefix, args.keep_last_ckpts)
        print(f"🎉 Phase 2 v3 Translator32D Training Complete! Final: {final_dir} | Best: {best_dir}")

    except KeyboardInterrupt:
        print(f"\n[Interrupt] Saving emergency Translator32D checkpoint at step {global_step}...")
        emerg_dir = _expected_ckpt_dir(args.out_dir, args.ckpt_prefix, global_step, kind="emergency")
        save_translator_v3_checkpoint(
            out_dir=emerg_dir,
            model=translator,
            optimizer=optimizer,
            global_step=global_step,
            metrics=_build_ckpt_metrics(),
            training_args=vars(args),
        )
        _mirror_translator_ckpt(emerg_dir, args.hf_ckpt_repo)
    except Exception as crash_err:
        if global_step > 0:
            print(
                f"\n⚠️ [Crash-Guard] Unexpected error at step {global_step}: {crash_err}\n"
                f"💾 Saving emergency Translator32D checkpoint before exiting..."
            )
            try:
                emerg_dir = _expected_ckpt_dir(args.out_dir, args.ckpt_prefix, global_step, kind="emergency")
                save_translator_v3_checkpoint(
                    out_dir=emerg_dir,
                    model=translator,
                    optimizer=optimizer,
                    global_step=global_step,
                    metrics=_build_ckpt_metrics(),
                    training_args=vars(args),
                )
                print(f"[Crash-Guard] ✅ Saved emergency checkpoint to {emerg_dir}")
                _mirror_translator_ckpt(emerg_dir, args.hf_ckpt_repo)
            except Exception as save_err:
                print(f"[Crash-Guard] ❌ Failed to save emergency checkpoint: {save_err}")
        raise

    return {
        "global_step": global_step,
        "resumed": resumed,
        "final_dir": final_dir,
        "best_dir": best_dir,
        "best_score": best_score,
        "last_train_metrics": last_train_metrics,
        "last_eval": last_eval,
        "loss_history": loss_history,
        "translator": translator,
        "encoder_info": encoder_info,
    }


def main() -> None:
    parser = get_phase2_v3_translator_parser()
    args = parser.parse_args()
    run_phase2_v3_translator_training(args)


if __name__ == "__main__":
    main()
