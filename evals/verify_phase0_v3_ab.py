#!/usr/bin/env python3
# =====================================================================================================
# [Verification Suite - Task #063: Phase 0 v2 vs Phase 0 v3 Comprehensive A/B Manifold Audit]
# 1. Purpose:
#    Evaluates Phase 0 v2 (char-CE + BoW joint WeakDecoder supervision) and/or Phase 0 v3
#    (cavity-free isotropic hyperspherical 5-teacher distillation) side-by-side on local cached
#    5-teacher embeddings (`embs/catclever/emb_npy/*_0000000_0500000.npz`) + aligned clause texts
#    (`data/Basic_ZH/chunked_mixed_omni.parquet`) across four rigorous dimensions:
#      - [维度 1] Audit #055 几何丰满度与白化语义保真审计 (PR, PC1%, Raw/Whitened Spearman, AdjAUC,
#                NextClause@64, 5-Teacher ReconCos & Fair Ridge Linear Probe)
#      - [维度 2] 球面测地线漫游与空腔探测 (SLERP Geodesic Walk & Midpoint Cavity Probe)
#      - [维度 3] 「真懂语义 vs 只认字形」反词袋检索测试 (Semantic Paraphrase vs Lexical Overlap Trap)
#      - [维度 4] 五师合一单路盲测对齐 (Single-Teacher One-Hot Blind Modality Alignment & 1000-Way Top-1)
# 2. Memory & Precision Guarantees:
#    - Streams only the contiguous `[:pool_size]` prefix one teacher `.npz` archive at a time and
#      immediately closes/frees the archive handle so peak RAM stays < 2.5 GB at `pool_size=50000`.
#    - Runs strictly under `torch.no_grad()` with `autocast` disabled and all distance / covariance /
#      ZCA whitening / Ridge probe / Spearman / ROC-AUC computations in `float32` (`float64` for ranks
#      and small `D x D` eigensolves on CPU for universal CUDA/MPS/CPU reproducibility).
#    - Gracefully falls back to `[Clause #idx]` placeholders if `--no_text` is passed or if Parquet
#      cannot be read (e.g. missing file or sandbox permission boundary).
# =====================================================================================================

import argparse
import gc
import glob
import json
import math
import os
import re
import sys
import time
import unicodedata
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import (
    AsymmetricNextClauseHeadCUDA,
    GodEncoderCUDA,
    MultiViewReconstructionHeadsCUDA,
    project_to_sphere,
)
from training.losses.phase0_god_manifold_loss import _compute_participation_ratio, _roc_auc_torch
from training.train_phase0_v3_cuda import (
    infer_teacher_arch_from_ckpt,
    load_manifold_stats_from_ckpt,
    load_mlx_safetensors_into_torch,
    resolve_latest_phase0_v3_checkpoint,
)

DEFAULT_TEACHER_NAMES = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
DEFAULT_CHUNK_PATTERNS = {
    "bge": "bge_m3/bge_embeddings_chunk_{start:07d}_{end:07d}.npz",
    "qwen": "gte_qwen/gte_qwen2_embeddings_chunk_{start:07d}_{end:07d}.npz",
    "xiaobu": "xiaobu/xiaobu_embeddings_chunk_{start:07d}_{end:07d}.npz",
    "youtu": "youtu/youtu_embeddings_chunk_{start:07d}_{end:07d}.npz",
    "conan_v1": "conan/conan_v1_embeddings_chunk_{start:07d}_{end:07d}.npz",
}


# =====================================================================================================
# 1. Hardware Selection & Numeric Utilities
# =====================================================================================================


def select_device(device_arg: str = "auto") -> torch.device:
    req = (device_arg or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is not available.")
        return torch.device("cuda")
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested --device mps, but Apple MPS is not available.")
        return torch.device("mps")
    return torch.device("cpu")


def _rankdata_average_ties_np(arr_1d: np.ndarray) -> np.ndarray:
    """Computes exact 1D average-tie ranks in float64 without requiring scipy."""
    flat = np.asarray(arr_1d, dtype=np.float64).reshape(-1)
    n = flat.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(flat, kind="mergesort")
    sorted_vals = flat[order]
    ranks = np.empty(n, dtype=np.float64)

    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:-1] = sorted_vals[1:] != sorted_vals[:-1]
    diff[-1] = True
    starts = np.flatnonzero(diff)

    # Fast path when there are zero ties (typical for continuous float32 cosines)
    if starts.size == n + 1:
        ranks[order] = np.arange(n, dtype=np.float64)
        return ranks

    for k in range(starts.size - 1):
        s, e = int(starts[k]), int(starts[k + 1])
        ranks[order[s:e]] = 0.5 * float(s + e - 1)
    return ranks


def spearman_corr_fast(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    """Tie-aware exact Spearman rank correlation computed in CPU float64."""
    x_np = x.detach().cpu().numpy().reshape(-1)
    y_np = y.detach().cpu().numpy().reshape(-1)
    if x_np.size <= 1 or y_np.size <= 1:
        return 0.0
    rx = _rankdata_average_ties_np(x_np)
    ry = _rankdata_average_ties_np(y_np)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= eps:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def upper_triangle_flat(mat: torch.Tensor) -> torch.Tensor:
    """Extracts strict upper-triangle (offset=1) entries of a square matrix as a 1D float32 tensor."""
    m = mat.shape[0]
    triu = torch.triu_indices(m, m, offset=1, device=mat.device)
    return mat[triu[0], triu[1]].float()


def format_clause_preview(
    idx: int,
    texts: Optional[Sequence[str]],
    max_chars: int = 44,
) -> str:
    if texts is None or idx < 0 or idx >= len(texts):
        return f"[Clause #{idx}]"
    clean = " ".join(str(texts[idx]).replace("\r", " ").replace("\n", " ").split())
    if len(clean) > max_chars:
        clean = clean[: max_chars - 1] + "…"
    return clean if clean else f"[Empty Clause #{idx}]"


_EXPLICIT_PUNCT_CHARS = set(
    "，。、；：！？“”‘’（）【】《》〈〉「」『』—…·～"
    ",.!?;:'\"()[]{}<>-_/\\|@#$%^&*+=~`"
)
_ULTRA_COMMON_STOP_CHARS = set("的了是在有和与及或也就都而于之其着过把被让给")


def extract_content_charset(text: str) -> set:
    """
    Extracts content character set for lexical Jaccard:
    strips whitespace, ASCII/CJK punctuation & symbols, and ultra-common grammatical particles
    (falling back to punctuation-stripped characters if a short clause has < 3 content chars).
    """
    if not text:
        return set()
    no_punct = {
        ch
        for ch in text
        if (not ch.isspace())
        and (ch not in _EXPLICIT_PUNCT_CHARS)
        and (not unicodedata.category(ch).startswith(("P", "S")))
    }
    content = {ch for ch in no_punct if ch not in _ULTRA_COMMON_STOP_CHARS}
    if len(content) >= 3:
        return content
    if no_punct:
        return no_punct
    return {ch for ch in text if not ch.isspace()}


# =====================================================================================================
# 2. Memory-Safe Single-Teacher Chunk Streaming & Graceful Parquet Loader
# =====================================================================================================


def _resolve_teacher_npz_paths(
    config_file: str,
    npz_dir: str,
    emb_paths_override: Optional[Sequence[str]],
) -> Tuple[List[str], List[str]]:
    ds_cfg: Dict[str, Any] = {}
    if config_file and os.path.isfile(config_file):
        with open(config_file, "r", encoding="utf-8") as f:
            ds_cfg = json.load(f)

    teacher_names = list(ds_cfg.get("base_models", DEFAULT_TEACHER_NAMES))
    if emb_paths_override:
        if len(emb_paths_override) != len(teacher_names):
            teacher_names = [f"teacher_{i}" for i in range(len(emb_paths_override))]
        return teacher_names, [os.path.abspath(p) for p in emb_paths_override]

    patterns = ds_cfg.get("chunk_name_patterns", DEFAULT_CHUNK_PATTERNS)
    ms_repo_id = ds_cfg.get("modelscope_repo_id", "catclever/emb_npy")

    search_roots = [os.path.abspath(npz_dir)]
    if ms_repo_id:
        nested = os.path.abspath(os.path.join(npz_dir, ms_repo_id))
        if nested not in search_roots:
            search_roots.append(nested)
    default_ws_dir = os.path.join(PROJECT_ROOT, "embs", "catclever", "emb_npy")
    if default_ws_dir not in search_roots:
        search_roots.append(default_ws_dir)

    resolved_paths: List[str] = []
    for name in teacher_names:
        rel_tmpl = patterns.get(name, DEFAULT_CHUNK_PATTERNS.get(name, ""))
        rel_default = rel_tmpl.format(start=0, end=500000) if "{start" in rel_tmpl else rel_tmpl
        found: Optional[str] = None

        for root in search_roots:
            cand = os.path.join(root, rel_default)
            if os.path.isfile(cand):
                found = cand
                break
            # Fallback glob for alternative chunk end bounds (e.g. synthetic or custom chunk size)
            subdir = os.path.dirname(os.path.join(root, rel_default))
            if os.path.isdir(subdir):
                matches = sorted(
                    glob.glob(os.path.join(subdir, "*_chunk_0000000_*.npz"))
                    or glob.glob(os.path.join(subdir, "*.npz"))
                    or glob.glob(os.path.join(subdir, "*.npy"))
                )
                if matches:
                    found = matches[0]
                    break

        if found is None:
            raise FileNotFoundError(
                f"无法找到 Teacher `{name}` 的本地向量分片文件（已搜索根目录: {search_roots}，期望相对路径: {rel_default}）"
            )
        resolved_paths.append(found)

    return teacher_names, resolved_paths


def _load_single_archive_prefix_f32(path: str, pool_size: int) -> Tuple[np.ndarray, int, str]:
    """
    Loads ONLY the contiguous prefix `[:pool_size]` from a `.npz` (key `'features'`) or `.npy` file,
    returning `(prefix_float32_contiguous, total_rows_in_archive, orig_dtype_str)`.
    Uses streaming `.npy` header parsing inside `.npz` ZipFile so only `pool_size` rows are inflated
    into RAM (avoiding decompressing all 500,000 rows), with automatic fallback to `np.load`.
    """
    if path.endswith(".npy"):
        arr_mmap = np.load(path, mmap_mode="r")
        total_rows = int(arr_mmap.shape[0])
        orig_dtype = str(arr_mmap.dtype)
        take = min(int(pool_size), total_rows)
        out = np.ascontiguousarray(arr_mmap[:take], dtype=np.float32).copy()
        del arr_mmap
        gc.collect()
        return out, total_rows, orig_dtype

    # Fast streaming path for standard C-contiguous `.npz` archives
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            member = "features.npy" if "features.npy" in names else names[0]
            with zf.open(member, "r") as fp:
                version = np.lib.format.read_magic(fp)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(fp)
                elif version == (2, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(fp)
                else:
                    shape, fortran_order, dtype = np.lib.format._read_array_header(fp, version)

                if (not fortran_order) and len(shape) == 2 and (not dtype.hasobject):
                    total_rows = int(shape[0])
                    n_cols = int(shape[1])
                    take = min(int(pool_size), total_rows)
                    needed_bytes = take * n_cols * int(dtype.itemsize)
                    raw_buf = bytearray(needed_bytes)
                    mem = memoryview(raw_buf)
                    offset = 0
                    chunk_bytes = 16 * 1024 * 1024
                    while offset < needed_bytes:
                        piece = fp.read(min(chunk_bytes, needed_bytes - offset))
                        if not piece:
                            raise EOFError(f"Unexpected EOF while streaming {path}")
                        mem[offset : offset + len(piece)] = piece
                        offset += len(piece)
                    arr_view = np.frombuffer(raw_buf, dtype=dtype).reshape(take, n_cols)
                    out = np.ascontiguousarray(arr_view, dtype=np.float32).copy()
                    orig_dtype = str(dtype)
                    del arr_view, mem, raw_buf
                    gc.collect()
                    return out, total_rows, orig_dtype
    except (KeyError, ValueError, EOFError, NotImplementedError):
        pass

    # Fallback standard np.load path (still strictly one archive at a time + immediate close/del)
    with np.load(path) as npz_obj:
        key = "features" if "features" in npz_obj.files else npz_obj.files[0]
        full_arr = npz_obj[key]
        total_rows = int(full_arr.shape[0])
        orig_dtype = str(full_arr.dtype)
        take = min(int(pool_size), total_rows)
        out = np.ascontiguousarray(full_arr[:take], dtype=np.float32).copy()
        del full_arr
    gc.collect()
    return out, total_rows, orig_dtype


def load_teacher_pool_memory_safe(
    config_file: str,
    npz_dir: str,
    pool_size: int,
    emb_paths_override: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[np.ndarray], int]:
    """
    Sequentially loads `[:pool_size]` float32 teacher slices one teacher archive at a time.
    """
    teacher_names, paths = _resolve_teacher_npz_paths(config_file, npz_dir, emb_paths_override)
    slices: List[np.ndarray] = []
    t0_all = time.perf_counter()

    print(f"\n📦 [Data] 内存安全逐路流式加载 5-Teacher 向量池 (目标 pool_size={pool_size:,})...")
    min_rows: Optional[int] = None
    total_mb = 0.0

    for idx, (t_name, path) in enumerate(zip(teacher_names, paths), start=1):
        t0 = time.perf_counter()
        arr_f32, archive_rows, orig_dtype = _load_single_archive_prefix_f32(path, pool_size)
        dt = time.perf_counter() - t0
        mb = arr_f32.nbytes / (1024.0 * 1024.0)
        total_mb += mb
        min_rows = arr_f32.shape[0] if min_rows is None else min(min_rows, int(arr_f32.shape[0]))
        slices.append(arr_f32)
        print(
            f"  [{idx}/{len(teacher_names)}] {t_name:<9s} | shape={str(arr_f32.shape):<16s} "
            f"(源 {orig_dtype}, 总行数 {archive_rows:,}) | 常驻={mb:6.1f} MB | {dt:.2f}s"
        )

    assert min_rows is not None and min_rows >= 4, f"Pool size too small after loading: {min_rows}"
    if any(arr.shape[0] != min_rows for arr in slices):
        slices = [np.ascontiguousarray(arr[:min_rows], dtype=np.float32) for arr in slices]

    dt_all = time.perf_counter() - t0_all
    print(
        f"✅ [Data] 5-Teacher 向量池就绪: N={min_rows:,} 条子句 | "
        f"总常驻内存={total_mb:.1f} MB ({total_mb / 1024.0:.2f} GB) | 总耗时={dt_all:.2f}s"
    )
    return teacher_names, slices, int(min_rows)


def load_clause_texts_graceful(
    parquet_path: str,
    pool_size: int,
    no_text: bool = False,
) -> Tuple[Optional[List[str]], str]:
    """
    Loads aligned clause strings `df['chunks'].explode().dropna().iloc[:pool_size].tolist()`
    with graceful fallback to `(None, reason)` on `--no_text`, missing file, or `PermissionError`/`OSError`.
    """
    if no_text:
        msg = "已通过 --no_text 显式关闭 Parquet 文本加载，启用 [Clause #idx] 占位符模式。"
        print(f"ℹ️  [Text] {msg}")
        return None, msg

    candidates = [parquet_path]
    if parquet_path and not os.path.isabs(parquet_path):
        candidates.append(os.path.join(PROJECT_ROOT, parquet_path))

    last_err: Optional[str] = None
    for cand in candidates:
        if not cand:
            continue
        try:
            import pandas as pd

            t0 = time.perf_counter()
            df = pd.read_parquet(cand)
            if "chunks" in df.columns:
                series = df["chunks"].explode().dropna()
            elif "text" in df.columns:
                series = df["text"].dropna()
            else:
                first_col = df.columns[0]
                series = df[first_col].explode().dropna()

            texts = [str(x) for x in series.iloc[:pool_size].tolist()]
            del series, df
            gc.collect()
            dt = time.perf_counter() - t0
            if not texts:
                last_err = f"Parquet 文件为空: {cand}"
                continue
            info = f"已从 {cand} 加载 {len(texts):,} 条对齐子句文本 ({dt:.2f}s)"
            print(f"📖 [Text] {info}")
            return texts, info
        except (FileNotFoundError, PermissionError, OSError, ImportError, Exception) as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    notice = (
        f"Parquet 文本池不可访问 ({last_err or parquet_path})；"
        f"自动降级为 [Clause #idx] 占位符模式继续完成评估（不中断运行）。"
    )
    print(f"⚠️  [Text Notice] {notice}")
    return None, notice


# =====================================================================================================
# 3. Dual Checkpoint Resolution & Model Wrapper (Phase 0 v2 & Phase 0 v3)
# =====================================================================================================


@dataclass
class LoadedPhase0Model:
    tag: str  # "v2" or "v3"
    label: str
    ckpt_dir: str
    fuser: SensoryFuserCUDA
    god_encoder: GodEncoderCUDA
    recon_heads: Optional[MultiViewReconstructionHeadsCUDA]
    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA]
    emb_dims: List[int]
    d_model: int
    z_dim: int
    sphere_scale: bool
    global_step: Optional[int] = None
    ckpt_health: Dict[str, float] = field(default_factory=dict)


def _has_phase0_weights(folder: str) -> bool:
    if not folder or not os.path.isdir(folder):
        return False
    has_fuser = any(
        os.path.isfile(os.path.join(folder, fn))
        for fn in ("sense_fuser.pt", "sense_fuser.safetensors", "sense_adapter.safetensors")
    )
    has_god = any(
        os.path.isfile(os.path.join(folder, fn))
        for fn in ("god_encoder.pt", "god_encoder.safetensors")
    )
    return has_fuser and has_god


def _read_ckpt_step_hint(folder: str) -> int:
    for json_fn in ("dataloader.json",):
        p = os.path.join(folder, json_fn)
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if isinstance(meta, dict) and meta.get("global_step") is not None:
                    return int(meta["global_step"])
            except Exception:
                pass
    ms_path = os.path.join(folder, "manifold_stats.pt")
    if os.path.isfile(ms_path):
        try:
            ms = torch.load(ms_path, map_location="cpu")
            if isinstance(ms, dict) and ms.get("global_step") is not None:
                return int(ms["global_step"])
        except Exception:
            pass
    m = re.search(r"step_(\d+)", os.path.basename(folder.rstrip("/\\")))
    return int(m.group(1)) if m else 0


def resolve_phase0_ckpt_dir(raw_path: str, is_v3: bool = True) -> str:
    """
    Resolves either a direct checkpoint directory or a parent directory containing
    `best`, `*_best`, `{prefix}_step_*`, or `p0_v3_*` subfolders.
    """
    cand = raw_path
    if not os.path.isabs(cand):
        ws_cand = os.path.join(PROJECT_ROOT, cand)
        if os.path.exists(ws_cand):
            cand = ws_cand

    if not os.path.exists(cand):
        raise FileNotFoundError(f"Checkpoint path does not exist: {raw_path}")
    if _has_phase0_weights(cand):
        return os.path.abspath(cand)
    if not os.path.isdir(cand):
        raise FileNotFoundError(f"Checkpoint path is not a valid directory: {raw_path}")

    # 1. Prefer explicit `best` / `*_best` subfolder if present and valid
    entries = sorted(os.listdir(cand))
    best_dirs: List[Tuple[int, str]] = []
    for entry in entries:
        sub = os.path.join(cand, entry)
        if (entry == "best" or entry.endswith("_best")) and _has_phase0_weights(sub):
            best_dirs.append((_read_ckpt_step_hint(sub), sub))
    if best_dirs:
        best_dirs.sort(key=lambda x: (x[0], x[1]))
        return os.path.abspath(best_dirs[-1][1])

    # 2. Try `resolve_latest_phase0_v3_checkpoint` across discovered prefixes
    if is_v3:
        prefixes = {"p0_v3_5models", "p0_v3", ""}
        for entry in entries:
            m = re.match(r"^(.+)_step_\d+$", entry)
            if m:
                prefixes.add(m.group(1))
            elif entry.endswith("_latest_emergency"):
                prefixes.add(entry[: -len("_latest_emergency")])
        resolved_candidates: List[Tuple[int, str]] = []
        for pref in prefixes:
            res = resolve_latest_phase0_v3_checkpoint(cand, pref)
            if res and _has_phase0_weights(res):
                resolved_candidates.append((_read_ckpt_step_hint(res), res))
        if resolved_candidates:
            resolved_candidates.sort(key=lambda x: (x[0], x[1]))
            return os.path.abspath(resolved_candidates[-1][1])

    # 3. General scan of any child directory containing Phase 0 weights
    fallback_dirs: List[Tuple[int, int, str]] = []
    for entry in entries:
        sub = os.path.join(cand, entry)
        if _has_phase0_weights(sub):
            is_non_emerg = 0 if "emergency" in entry else 1
            fallback_dirs.append((_read_ckpt_step_hint(sub), is_non_emerg, sub))
    if fallback_dirs:
        fallback_dirs.sort(key=lambda x: (x[0], x[1], x[2]))
        return os.path.abspath(fallback_dirs[-1][2])

    raise FileNotFoundError(
        f"未在目录 `{cand}` 及其子目录中找到有效的 Phase 0 权重 (sense_fuser + god_encoder)。"
    )


def _infer_arch_flexible(ckpt_dir: str) -> Tuple[List[int], int, int]:
    """
    Infers `(emb_dims, d_model, z_dim)` using `infer_teacher_arch_from_ckpt` when `.safetensors`
    are available, or directly from `.pt` / `manifold_stats.pt` when only PyTorch files exist.
    """
    try:
        _fp, _gp, emb_dims, d_model, z_dim = infer_teacher_arch_from_ckpt(ckpt_dir)
        return emb_dims, d_model, z_dim
    except FileNotFoundError:
        pass

    fuser_pt = os.path.join(ckpt_dir, "sense_fuser.pt")
    god_pt = os.path.join(ckpt_dir, "god_encoder.pt")
    if not (os.path.isfile(fuser_pt) and os.path.isfile(god_pt)):
        raise FileNotFoundError(f"Missing both .safetensors and .pt weights in {ckpt_dir}")

    fuser_sd = torch.load(fuser_pt, map_location="cpu")
    god_sd = torch.load(god_pt, map_location="cpu")

    route_dims: Dict[int, int] = {}
    d_model: Optional[int] = None
    for key, tensor in fuser_sd.items():
        m = re.match(r"adapters\.(\d+)\.(?:net\.layers\.0|fc1)\.weight$", key)
        if m:
            route_dims[int(m.group(1))] = int(tensor.shape[1])
            d_model = int(tensor.shape[0])

    z_dim: Optional[int] = None
    for key, tensor in god_sd.items():
        if key in {"net.layers.2.weight", "fc2.weight"}:
            z_dim = int(tensor.shape[0])
            if d_model is None:
                d_model = int(tensor.shape[1])
            break

    if not route_dims or d_model is None or z_dim is None:
        raise RuntimeError(f"Failed to infer architecture from .pt state dicts in {ckpt_dir}")

    emb_dims = [route_dims[i] for i in sorted(route_dims.keys())]
    return emb_dims, d_model, z_dim


def _load_module_weights_flexible(
    module: nn.Module,
    ckpt_dir: str,
    pt_names: Sequence[str],
    st_names: Sequence[str],
) -> str:
    for fn in pt_names:
        p = os.path.join(ckpt_dir, fn)
        if os.path.isfile(p):
            sd = torch.load(p, map_location="cpu")
            module.load_state_dict(sd, strict=True)
            return p
    for fn in st_names:
        p = os.path.join(ckpt_dir, fn)
        if os.path.isfile(p):
            load_mlx_safetensors_into_torch(module, p)
            return p
    raise FileNotFoundError(f"Could not find any of {list(pt_names) + list(st_names)} in {ckpt_dir}")


def load_phase0_checkpoint(
    raw_path: str,
    tag: str,
    device: torch.device,
) -> LoadedPhase0Model:
    is_v3 = tag == "v3"
    ckpt_dir = resolve_phase0_ckpt_dir(raw_path, is_v3=is_v3)
    emb_dims, d_model, z_dim = _infer_arch_flexible(ckpt_dir)

    # Determine `sphere_scale` and step metadata from `manifold_stats.pt` / `training_args.json`
    sphere_scale = True if is_v3 else False
    train_args_path = os.path.join(ckpt_dir, "training_args.json")
    if os.path.isfile(train_args_path):
        try:
            with open(train_args_path, "r", encoding="utf-8") as f:
                t_args = json.load(f)
            if isinstance(t_args, dict) and "sphere_scale" in t_args:
                sphere_scale = bool(t_args["sphere_scale"])
        except Exception:
            pass

    _z_m, _z_s, ckpt_health, ms_step = load_manifold_stats_from_ckpt(
        ckpt_dir, device=torch.device("cpu"), z_dim=z_dim
    )
    ms_path = os.path.join(ckpt_dir, "manifold_stats.pt")
    if os.path.isfile(ms_path):
        try:
            ms_raw = torch.load(ms_path, map_location="cpu")
            if isinstance(ms_raw, dict) and "sphere_scale" in ms_raw:
                sphere_scale = bool(ms_raw["sphere_scale"])
        except Exception:
            pass

    step_val = ms_step if ms_step is not None else (_read_ckpt_step_hint(ckpt_dir) or None)

    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model)
    god_encoder = GodEncoderCUDA(d_model=d_model, z_dim=z_dim, sphere_scale=sphere_scale)

    _load_module_weights_flexible(
        fuser,
        ckpt_dir,
        pt_names=("sense_fuser.pt",),
        st_names=("sense_fuser.safetensors", "sense_adapter.safetensors"),
    )
    _load_module_weights_flexible(
        god_encoder,
        ckpt_dir,
        pt_names=("god_encoder.pt",),
        st_names=("god_encoder.safetensors",),
    )

    fuser = fuser.float().to(device).eval()
    god_encoder = god_encoder.float().to(device).eval()

    recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = None
    rh_path = os.path.join(ckpt_dir, "recon_heads.pt")
    if os.path.isfile(rh_path):
        rh_sd = torch.load(rh_path, map_location="cpu")
        hidden_dim: Optional[int] = None
        if "heads.0.fc1.weight" in rh_sd:
            hidden_dim = int(rh_sd["heads.0.fc1.weight"].shape[0])
        recon_heads = MultiViewReconstructionHeadsCUDA(
            z_dim=z_dim, emb_dims=emb_dims, hidden_dim=hidden_dim
        )
        recon_heads.load_state_dict(rh_sd, strict=True)
        recon_heads = recon_heads.float().to(device).eval()

    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None
    nh_path = os.path.join(ckpt_dir, "next_clause_head.pt")
    if os.path.isfile(nh_path):
        nh_sd = torch.load(nh_path, map_location="cpu")
        use_norm = "norm.weight" in nh_sd
        next_clause_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim, use_norm=use_norm)
        next_clause_head.load_state_dict(nh_sd, strict=True)
        next_clause_head = next_clause_head.float().to(device).eval()

    step_str = f"step={step_val}" if step_val is not None else os.path.basename(ckpt_dir)
    label = f"Phase 0 {tag.upper()} ({step_str})"
    print(
        f"🏛️  [Model] 已加载 {label}: dir={ckpt_dir} | d_model={d_model}, z_dim={z_dim}, "
        f"sphere_scale={sphere_scale}, recon_heads={'YES' if recon_heads is not None else 'NO'}, "
        f"next_clause_head={'YES' if next_clause_head is not None else 'NO'}"
    )
    return LoadedPhase0Model(
        tag=tag,
        label=label,
        ckpt_dir=ckpt_dir,
        fuser=fuser,
        god_encoder=god_encoder,
        recon_heads=recon_heads,
        next_clause_head=next_clause_head,
        emb_dims=emb_dims,
        d_model=d_model,
        z_dim=z_dim,
        sphere_scale=sphere_scale,
        global_step=step_val,
        ckpt_health=ckpt_health,
    )


# =====================================================================================================
# 4. Batch Encoding & Chunked GPU/MPS Retrieval Helpers
# =====================================================================================================


@torch.no_grad()
def encode_pool_z_god(
    model: LoadedPhase0Model,
    teacher_slices: Sequence[np.ndarray],
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Encodes all `N` sentences into float32 CPU tensors `z_god` `(N, z_dim)` and
    unit-normalized `z_unit` `(N, z_dim)`.
    """
    n_total = int(teacher_slices[0].shape[0])
    z_out = torch.empty((n_total, model.z_dim), dtype=torch.float32, device="cpu")
    t0 = time.perf_counter()

    with torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch_embs = [
                torch.from_numpy(arr[start:end]).to(device=device, dtype=torch.float32)
                for arr in teacher_slices
            ]
            f_mean = model.fuser(batch_embs, weights=None)
            z_batch = model.god_encoder(f_mean).float()
            z_out[start:end].copy_(z_batch.cpu())

    z_unit = F.normalize(z_out, p=2, dim=-1, eps=1e-8)
    dt = time.perf_counter() - t0
    print(
        f"⚡ [Encode] {model.label}: 完成 N={n_total:,} 条 z_god 编码 | "
        f"||z||_2 = {z_out.norm(dim=-1).mean().item():.3f} ± {z_out.norm(dim=-1).std().item():.3f} | {dt:.2f}s"
    )
    return z_out, z_unit


@torch.no_grad()
def chunked_cosine_topk(
    queries_unit: torch.Tensor,
    pool_unit: torch.Tensor,
    topk: int,
    device: torch.device,
    chunk_size: int = 25000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes exact Top-K cosine similarities and indices of `queries_unit` `(Q, D)` against
    `pool_unit` `(N, D)` in float32 chunks on `device` so memory stays minimal even at N=200,000.
    """
    n_pool = int(pool_unit.shape[0])
    k = min(int(topk), n_pool)
    q_dev = queries_unit.to(device=device, dtype=torch.float32)

    best_vals: Optional[torch.Tensor] = None
    best_idxs: Optional[torch.Tensor] = None

    with torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, n_pool, chunk_size):
            end = min(start + chunk_size, n_pool)
            p_chunk = pool_unit[start:end].to(device=device, dtype=torch.float32)
            sims = q_dev @ p_chunk.T  # (Q, cur_chunk)
            c_k = min(k, end - start)
            vals, idxs = torch.topk(sims, k=c_k, dim=-1, largest=True, sorted=True)
            idxs = idxs + start
            if best_vals is None:
                best_vals, best_idxs = vals, idxs
            else:
                assert best_idxs is not None
                cat_vals = torch.cat([best_vals, vals], dim=-1)
                cat_idxs = torch.cat([best_idxs, idxs], dim=-1)
                top_v, pos = torch.topk(cat_vals, k=k, dim=-1, largest=True, sorted=True)
                best_vals = top_v
                best_idxs = torch.gather(cat_idxs, dim=-1, index=pos)

    assert best_vals is not None and best_idxs is not None
    return best_vals.cpu(), best_idxs.cpu()


# =====================================================================================================
# 5. [维度 1] Audit #055 几何丰满度与白化语义保真审计
# =====================================================================================================


@torch.no_grad()
def evaluate_dimension_1_audit_055(
    model: LoadedPhase0Model,
    z_god: torch.Tensor,
    z_unit: torch.Tensor,
    teacher_names: Sequence[str],
    teacher_slices: Sequence[np.ndarray],
    device: torch.device,
    subsample_m: int = 2048,
    whiten_eps: float = 1e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    n_total = int(z_god.shape[0])
    rng = np.random.default_rng(seed)
    m = min(int(subsample_m), n_total)
    sub_idx = rng.choice(n_total, size=m, replace=False)

    z_sub = z_god[sub_idx].float()  # (M, D) CPU float32
    z_unit_sub = z_unit[sub_idx].float()

    # 1 & 2. Participation Ratio, PC1%, Top5-PC%, and ||z||_2 norm statistics
    z_c = z_sub - z_sub.mean(dim=0, keepdim=True)
    cov_64 = (z_c.double().T @ z_c.double()) / float(max(m - 1, 1))
    eigvals = torch.linalg.eigvalsh(cov_64).clamp(min=0.0).flip(0)  # descending float64
    eig_sum = eigvals.sum().clamp(min=1e-15)
    eig_sq_sum = eigvals.pow(2).sum().clamp(min=1e-30)

    pr_raw = float(((eig_sum ** 2) / eig_sq_sum).item())
    _, pr_var_whitened = _compute_participation_ratio(z_sub)
    pc1_pct = float((100.0 * eigvals[0] / eig_sum).item())
    top5_pct = float((100.0 * eigvals[: min(5, eigvals.numel())].sum() / eig_sum).item())

    norms = z_god.norm(p=2, dim=-1)
    z_norm_mean = float(norms.mean().item())
    z_norm_std = float(norms.std(unbiased=True).item()) if n_total > 1 else 0.0

    # 3. Raw Cosine Spearman vs each teacher & vs 5-teacher average similarity matrix
    s_z_raw = z_unit_sub @ z_unit_sub.T
    s_z_raw_vec = upper_triangle_flat(s_z_raw)

    raw_spearman_per_teacher: Dict[str, float] = {}
    s_teacher_avg = torch.zeros((m, m), dtype=torch.float32)
    s_teacher_centered_avg = torch.zeros((m, m), dtype=torch.float32)

    teacher_sub_tensors: List[torch.Tensor] = []
    for t_name, arr in zip(teacher_names, teacher_slices):
        e_sub = torch.from_numpy(arr[sub_idx]).float()
        teacher_sub_tensors.append(e_sub)
        e_unit = F.normalize(e_sub, p=2, dim=-1, eps=1e-8)
        s_m = e_unit @ e_unit.T
        s_teacher_avg += s_m / float(len(teacher_names))

        e_cent = F.normalize(e_sub - e_sub.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-8)
        s_teacher_centered_avg += (e_cent @ e_cent.T) / float(len(teacher_names))

        raw_spearman_per_teacher[t_name] = spearman_corr_fast(
            s_z_raw_vec, upper_triangle_flat(s_m)
        )

    raw_spearman_5t_avg = spearman_corr_fast(s_z_raw_vec, upper_triangle_flat(s_teacher_avg))
    raw_spearman_5t_centered = spearman_corr_fast(
        s_z_raw_vec, upper_triangle_flat(s_teacher_centered_avg)
    )

    # 4. Whitened Cosine Spearman (Audit #055 Killer Metric!)
    # Fit regularized ZCA/PCA whitening on first half M_fit, evaluate on held-out second half M_eval
    m_fit = max(2, m // 2)
    z_fit = z_sub[:m_fit].double()
    z_eval = z_sub[m_fit:].double()
    mu_fit = z_fit.mean(dim=0, keepdim=True)
    z_fit_c = z_fit - mu_fit
    cov_fit = (z_fit_c.T @ z_fit_c) / float(max(m_fit - 1, 1))
    w_evals, w_evecs = torch.linalg.eigh(cov_fit)
    inv_sqrt = torch.rsqrt(w_evals.clamp(min=0.0) + float(whiten_eps))
    w_zca = w_evecs @ (inv_sqrt.unsqueeze(-1) * w_evecs.T)

    z_eval_whitened = ((z_eval - mu_fit) @ w_zca).float()
    z_eval_w_unit = F.normalize(z_eval_whitened, p=2, dim=-1, eps=1e-8)
    s_z_whitened_vec = upper_triangle_flat(z_eval_w_unit @ z_eval_w_unit.T)

    m_eval = int(z_eval.shape[0])
    s_eval_5t_avg = torch.zeros((m_eval, m_eval), dtype=torch.float32)
    s_eval_5t_centered = torch.zeros((m_eval, m_eval), dtype=torch.float32)
    whitened_spearman_per_teacher: Dict[str, float] = {}

    for t_name, e_sub in zip(teacher_names, teacher_sub_tensors):
        e_eval = e_sub[m_fit:]
        e_eval_unit = F.normalize(e_eval, p=2, dim=-1, eps=1e-8)
        s_m_eval = e_eval_unit @ e_eval_unit.T
        s_eval_5t_avg += s_m_eval / float(len(teacher_names))

        e_eval_c = F.normalize(e_eval - e_eval.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-8)
        s_eval_5t_centered += (e_eval_c @ e_eval_c.T) / float(len(teacher_names))

        whitened_spearman_per_teacher[t_name] = spearman_corr_fast(
            s_z_whitened_vec, upper_triangle_flat(s_m_eval)
        )

    whitened_spearman_5t_avg = spearman_corr_fast(
        s_z_whitened_vec, upper_triangle_flat(s_eval_5t_avg)
    )
    whitened_spearman_5t_centered = spearman_corr_fast(
        s_z_whitened_vec, upper_triangle_flat(s_eval_5t_centered)
    )

    # 5. Contiguous Context Continuity (AdjAUC, AdjCosGap & NextClause@64)
    rng_adj = np.random.default_rng(seed + 101)
    n_adj = min(1000, max(2, n_total - 2))
    adj_starts = rng_adj.choice(n_total - 1, size=n_adj, replace=False)
    rand_offsets = rng_adj.integers(10, max(11, n_total - 10), size=n_adj)
    rand_partners = (adj_starts + rand_offsets) % n_total

    pos_cos = (z_unit[adj_starts] * z_unit[adj_starts + 1]).sum(dim=-1)
    neg_cos = (z_unit[adj_starts] * z_unit[rand_partners]).sum(dim=-1)
    adj_auc = _roc_auc_torch(pos_cos, neg_cos)
    adj_cos_gap = float((pos_cos.mean() - neg_cos.mean()).item())

    # Also compute in-document teacher-gated AdjAUC (excluding hard document boundaries)
    teacher_adj_cos = torch.zeros(n_adj, dtype=torch.float32)
    for arr in teacher_slices:
        ea = F.normalize(torch.from_numpy(arr[adj_starts]).float(), p=2, dim=-1, eps=1e-8)
        eb = F.normalize(torch.from_numpy(arr[adj_starts + 1]).float(), p=2, dim=-1, eps=1e-8)
        teacher_adj_cos += (ea * eb).sum(dim=-1) / float(len(teacher_slices))
    indoc_mask = teacher_adj_cos > 0.25
    adj_auc_indoc = (
        _roc_auc_torch(pos_cos[indoc_mask], neg_cos) if int(indoc_mask.sum().item()) >= 10 else adj_auc
    )

    # NextClause@64 block retrieval accuracy (both raw z_t and asymmetric W_fwd(z_t) if present)
    block_sz = min(64, max(2, (n_total - 1) // 2))
    max_blocks = min(16, max(1, (n_total - 1) // block_sz))
    stride = max(block_sz, (n_total - 1) // max_blocks)
    raw_nc64_accs: List[float] = []
    asym_nc64_accs: List[float] = []

    for b_idx in range(max_blocks):
        s_idx = b_idx * stride
        if s_idx + block_sz + 1 > n_total:
            break
        q_z = z_god[s_idx : s_idx + block_sz]
        k_unit = z_unit[s_idx + 1 : s_idx + block_sz + 1]
        q_raw_unit = F.normalize(q_z, p=2, dim=-1, eps=1e-8)
        sim_raw = q_raw_unit @ k_unit.T
        labels_b = torch.arange(block_sz)
        raw_nc64_accs.append(float((sim_raw.argmax(dim=-1) == labels_b).float().mean().item()))

        if model.next_clause_head is not None:
            q_dev = q_z.to(device=device, dtype=torch.float32)
            with torch.autocast(device_type=device.type, enabled=False):
                pred_next = model.next_clause_head(q_dev).float().cpu()
            pred_unit = F.normalize(pred_next, p=2, dim=-1, eps=1e-8)
            sim_asym = pred_unit @ k_unit.T
            asym_nc64_accs.append(
                float((sim_asym.argmax(dim=-1) == labels_b).float().mean().item())
            )

    raw_next_at_64 = float(np.mean(raw_nc64_accs)) if raw_nc64_accs else 0.0
    asym_next_at_64 = float(np.mean(asym_nc64_accs)) if asym_nc64_accs else None

    # 6a. 5-Teacher Reverse Reconstruction Cosine (if `recon_heads.pt` exists)
    recon_per_teacher: Optional[Dict[str, float]] = None
    recon_mean_cos: Optional[float] = None
    if model.recon_heads is not None:
        n_rec = min(4096, n_total)
        rec_idx = np.arange(n_rec)
        sums = [0.0 for _ in teacher_names]
        bs = 512
        with torch.autocast(device_type=device.type, enabled=False):
            for st in range(0, n_rec, bs):
                ed = min(st + bs, n_rec)
                zb = z_god[rec_idx[st:ed]].to(device=device, dtype=torch.float32)
                preds = model.recon_heads(zb)
                for m_i, pred_m in enumerate(preds):
                    targ_m = torch.from_numpy(teacher_slices[m_i][rec_idx[st:ed]]).to(
                        device=device, dtype=torch.float32
                    )
                    p_n = F.normalize(pred_m.float(), p=2, dim=-1, eps=1e-8)
                    t_n = F.normalize(targ_m, p=2, dim=-1, eps=1e-8)
                    sums[m_i] += float((p_n * t_n).sum(dim=-1).sum().item())
        recon_per_teacher = {
            t_name: sums[i] / float(n_rec) for i, t_name in enumerate(teacher_names)
        }
        recon_mean_cos = float(sum(recon_per_teacher.values()) / max(len(recon_per_teacher), 1))

    # 6b. Fair Closed-Form Ridge Regression Linear Probe (4096 train / 1024 test, alpha=1.0)
    rng_probe = np.random.default_rng(seed + 202)
    n_probe = min(5120, n_total)
    probe_idx = rng_probe.choice(n_total, size=n_probe, replace=False)
    n_train = max(2, int(round(0.8 * n_probe)))
    if n_train >= n_probe:
        n_train = n_probe - 1
    tr_idx = probe_idx[:n_train]
    te_idx = probe_idx[n_train:]

    z_tr = z_god[tr_idx].double()
    z_te = z_god[te_idx].double()
    mu_z = z_tr.mean(dim=0, keepdim=True)
    z_tr_c = z_tr - mu_z
    z_te_c = z_te - mu_z

    d_z = int(z_god.shape[1])
    gram_ridge = z_tr_c.T @ z_tr_c + 1.0 * torch.eye(d_z, dtype=torch.float64)
    chol_L = torch.linalg.cholesky(gram_ridge)

    probe_cos_per_teacher: Dict[str, float] = {}
    probe_top1_per_teacher: Dict[str, float] = {}
    for t_name, arr in zip(teacher_names, teacher_slices):
        y_tr = F.normalize(torch.from_numpy(arr[tr_idx]).double(), p=2, dim=-1, eps=1e-12)
        y_te = F.normalize(torch.from_numpy(arr[te_idx]).double(), p=2, dim=-1, eps=1e-12)
        mu_y = y_tr.mean(dim=0, keepdim=True)
        rhs = z_tr_c.T @ (y_tr - mu_y)
        w_ridge = torch.cholesky_solve(rhs, chol_L)
        y_pred = F.normalize((z_te_c @ w_ridge + mu_y).float(), p=2, dim=-1, eps=1e-8)
        y_te_f = y_te.float()

        cos_val = float((y_pred * y_te_f).sum(dim=-1).mean().item())
        sim_te = y_pred @ y_te_f.T
        top1_acc = float(
            (sim_te.argmax(dim=-1) == torch.arange(y_te_f.shape[0])).float().mean().item()
        )
        probe_cos_per_teacher[t_name] = cos_val
        probe_top1_per_teacher[t_name] = top1_acc

    probe_cos_mean = float(
        sum(probe_cos_per_teacher.values()) / max(len(probe_cos_per_teacher), 1)
    )

    return {
        "subsample_m": m,
        "pr": pr_raw,
        "whitened_pr": pr_var_whitened,
        "pc1_pct": pc1_pct,
        "top5_pct": top5_pct,
        "z_norm_mean": z_norm_mean,
        "z_norm_std": z_norm_std,
        "raw_spearman_per_teacher": raw_spearman_per_teacher,
        "raw_spearman_5t_avg": raw_spearman_5t_avg,
        "raw_spearman_5t_centered": raw_spearman_5t_centered,
        "whitened_spearman_per_teacher": whitened_spearman_per_teacher,
        "whitened_spearman_5t_avg": whitened_spearman_5t_avg,
        "whitened_spearman_5t_centered": whitened_spearman_5t_centered,
        "adj_auc": adj_auc,
        "adj_auc_indoc": adj_auc_indoc,
        "adj_cos_gap": adj_cos_gap,
        "next_clause_block_size": block_sz,
        "raw_next_at_64": raw_next_at_64,
        "asym_next_at_64": asym_next_at_64,
        "recon_per_teacher": recon_per_teacher,
        "recon_mean_cos": recon_mean_cos,
        "probe_train_n": int(tr_idx.size),
        "probe_test_n": int(te_idx.size),
        "probe_cos_per_teacher": probe_cos_per_teacher,
        "probe_top1_per_teacher": probe_top1_per_teacher,
        "probe_cos_5t_mean": probe_cos_mean,
    }


# =====================================================================================================
# 6. [维度 2] 球面测地线漫游 (SLERP Geodesic Walk & Cavity Probe)
# =====================================================================================================


def slerp_unit_vec(u: torch.Tensor, v: torch.Tensor, alpha: float, eps: float = 1e-7) -> torch.Tensor:
    u_f = F.normalize(u.float(), p=2, dim=-1, eps=1e-8)
    v_f = F.normalize(v.float(), p=2, dim=-1, eps=1e-8)
    if alpha <= 0.0:
        return u_f
    if alpha >= 1.0:
        return v_f
    dot = torch.clamp(torch.dot(u_f, v_f), -1.0 + eps, 1.0 - eps)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if float(sin_omega.abs().item()) < 1e-5:
        return F.normalize((1.0 - alpha) * u_f + alpha * v_f, p=2, dim=-1, eps=1e-8)
    w1 = torch.sin((1.0 - alpha) * omega) / sin_omega
    w2 = torch.sin(alpha * omega) / sin_omega
    return F.normalize(w1 * u_f + w2 * v_f, p=2, dim=-1, eps=1e-8)


def select_slerp_walk_pairs(
    n_total: int,
    teacher_slices: Sequence[np.ndarray],
    texts: Optional[Sequence[str]],
    num_walks: int = 3,
    walk_pairs_arg: str = "",
    seed: int = 42,
) -> List[Tuple[int, int]]:
    if walk_pairs_arg and walk_pairs_arg.strip():
        pairs: List[Tuple[int, int]] = []
        for token in walk_pairs_arg.split(","):
            token = token.strip()
            if not token:
                continue
            parts = token.split(":")
            if len(parts) != 2:
                raise ValueError(f"Invalid --walk_pairs item '{token}', expected 'idx_a:idx_b'")
            ia, ib = int(parts[0]), int(parts[1])
            if not (0 <= ia < n_total and 0 <= ib < n_total and ia != ib):
                raise ValueError(f"--walk_pairs ({ia}:{ib}) out of range [0, {n_total})")
            pairs.append((ia, ib))
        if pairs:
            return pairs

    # Deterministic selection of well-spaced readable clause pairs with moderate teacher similarity
    if texts is not None:
        valid_pool = [
            i
            for i in range(min(n_total, len(texts)))
            if 12 <= len(texts[i].strip()) <= 35 and len(extract_content_charset(texts[i])) >= 8
        ]
        if len(valid_pool) < max(10, num_walks * 4):
            valid_pool = list(range(n_total))
    else:
        valid_pool = list(range(n_total))

    rng = np.random.default_rng(seed + 303)
    cand_sub = (
        rng.choice(valid_pool, size=min(512, len(valid_pool)), replace=False)
        if len(valid_pool) > 512
        else np.asarray(valid_pool, dtype=np.int64)
    )
    cand_sub = np.sort(cand_sub)

    # Compute 5-teacher average cosine on candidate pool to pick semantically distinct yet relatable pairs
    s_cand = np.zeros((cand_sub.size, cand_sub.size), dtype=np.float32)
    for arr in teacher_slices:
        sub_e = arr[cand_sub].astype(np.float32)
        norms = np.linalg.norm(sub_e, axis=-1, keepdims=True).clip(min=1e-8)
        sub_n = sub_e / norms
        s_cand += (sub_n @ sub_n.T) / float(len(teacher_slices))

    selected: List[Tuple[int, int]] = []
    used: set = set()
    min_gap = max(1, n_total // 20)

    for w_i in range(num_walks):
        anchor_pos = int((w_i * cand_sub.size) // max(num_walks, 1) + min(7, cand_sub.size - 1)) % cand_sub.size
        chosen_pair: Optional[Tuple[int, int]] = None
        for shift in range(cand_sub.size):
            p_a = (anchor_pos + shift) % cand_sub.size
            ia = int(cand_sub[p_a])
            if ia in used:
                continue
            # Prefer partner at distance >= min_gap with teacher cosine around ~0.35
            scores = []
            for p_b in range(cand_sub.size):
                ib = int(cand_sub[p_b])
                if ib == ia or ib in used or abs(ib - ia) < min_gap:
                    continue
                sim_val = float(s_cand[p_a, p_b])
                if 0.18 <= sim_val <= 0.58:
                    scores.append((abs(sim_val - 0.36), p_b, ib))
            if scores:
                scores.sort(key=lambda item: item[0])
                ib = scores[0][2]
                chosen_pair = (ia, ib)
                break
        if chosen_pair is None:
            ia = int(cand_sub[w_i % cand_sub.size])
            ib = int(cand_sub[(w_i * 7 + cand_sub.size // 2) % cand_sub.size])
            if ib == ia:
                ib = (ia + 1) % n_total
            chosen_pair = (ia, ib)
        used.add(chosen_pair[0])
        used.add(chosen_pair[1])
        selected.append(chosen_pair)

    return selected


@torch.no_grad()
def evaluate_dimension_2_slerp_walks(
    model: LoadedPhase0Model,
    z_god: torch.Tensor,
    z_unit: torch.Tensor,
    walk_pairs: Sequence[Tuple[int, int]],
    teacher_slices: Sequence[np.ndarray],
    texts: Optional[Sequence[str]],
    device: torch.device,
) -> Dict[str, Any]:
    alphas = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    walks_report: List[Dict[str, Any]] = []
    midpoint_nn_cos_list: List[float] = []
    midpoint_excl_ab_cos_list: List[float] = []
    midpoint_bridge_hits = 0
    midpoint_recon_cos_list: List[float] = []

    for ia, ib in walk_pairs:
        ua = z_unit[ia]
        ub = z_unit[ib]
        na = float(z_god[ia].norm().item())
        nb = float(z_god[ib].norm().item())

        interp_units = torch.stack([slerp_unit_vec(ua, ub, a) for a in alphas], dim=0)  # (7, D)
        top_vals, top_idxs = chunked_cosine_topk(interp_units, z_unit, topk=5, device=device)

        # Optional ReconCos(alpha) if recon_heads is available
        recon_alpha_cos: List[Optional[float]] = [None] * len(alphas)
        if model.recon_heads is not None:
            scales = [
                math.sqrt(float(model.z_dim))
                if model.sphere_scale
                else ((1.0 - a) * na + a * nb)
                for a in alphas
            ]
            z_scaled = interp_units * torch.tensor(scales, dtype=torch.float32).unsqueeze(-1)
            with torch.autocast(device_type=device.type, enabled=False):
                preds = model.recon_heads(z_scaled.to(device=device, dtype=torch.float32))
            per_a_means = torch.zeros(len(alphas), dtype=torch.float32)
            for m_i, pred_m in enumerate(preds):
                ea = torch.from_numpy(teacher_slices[m_i][ia]).float()
                eb = torch.from_numpy(teacher_slices[m_i][ib]).float()
                a_t = torch.tensor(alphas, dtype=torch.float32).unsqueeze(-1)
                t_interp = F.normalize((1.0 - a_t) * ea.unsqueeze(0) + a_t * eb.unsqueeze(0), dim=-1)
                p_norm = F.normalize(pred_m.float().cpu(), dim=-1)
                per_a_means += (p_norm * t_interp).sum(dim=-1) / float(len(preds))
            recon_alpha_cos = [float(x) for x in per_a_means.tolist()]

        steps_data: List[Dict[str, Any]] = []
        for s_i, alpha in enumerate(alphas):
            vals_row = top_vals[s_i].tolist()
            idxs_row = top_idxs[s_i].tolist()
            nn_cos = float(vals_row[0])

            # Best neighbor strictly excluding endpoints ia and ib
            excl_cos = float("-inf")
            excl_idx = -1
            for v_cand, i_cand in zip(vals_row, idxs_row):
                if int(i_cand) not in (ia, ib):
                    excl_cos = float(v_cand)
                    excl_idx = int(i_cand)
                    break

            top3_items = [
                {
                    "idx": int(idxs_row[r]),
                    "cos": float(vals_row[r]),
                    "text": format_clause_preview(int(idxs_row[r]), texts, max_chars=40),
                }
                for r in range(min(3, len(idxs_row)))
            ]
            steps_data.append(
                {
                    "alpha": alpha,
                    "nn_cos": nn_cos,
                    "excl_ab_cos": excl_cos,
                    "excl_ab_idx": excl_idx,
                    "recon_cos": recon_alpha_cos[s_i],
                    "top3": top3_items,
                }
            )

            if abs(alpha - 0.5) < 1e-6:
                midpoint_nn_cos_list.append(nn_cos)
                midpoint_excl_ab_cos_list.append(excl_cos)
                if int(idxs_row[0]) not in (ia, ib):
                    midpoint_bridge_hits += 1
                if recon_alpha_cos[s_i] is not None:
                    midpoint_recon_cos_list.append(float(recon_alpha_cos[s_i]))

        endpoint_cos = float(torch.dot(ua, ub).item())
        walks_report.append(
            {
                "idx_a": ia,
                "idx_b": ib,
                "text_a": format_clause_preview(ia, texts, max_chars=48),
                "text_b": format_clause_preview(ib, texts, max_chars=48),
                "endpoint_z_cos": endpoint_cos,
                "steps": steps_data,
            }
        )

    return {
        "walks": walks_report,
        "midpoint_nn_cos_mean": float(np.mean(midpoint_nn_cos_list)) if midpoint_nn_cos_list else 0.0,
        "midpoint_excl_ab_cos_mean": (
            float(np.mean(midpoint_excl_ab_cos_list)) if midpoint_excl_ab_cos_list else 0.0
        ),
        "midpoint_top1_bridge_rate": (
            float(midpoint_bridge_hits) / float(max(len(walk_pairs), 1))
        ),
        "midpoint_recon_cos_mean": (
            float(np.mean(midpoint_recon_cos_list)) if midpoint_recon_cos_list else None
        ),
    }


# =====================================================================================================
# 7. [维度 3] 「真懂语义 vs 只认字形」反词袋检索测试 (Semantic vs Lexical Overlap Trap)
# =====================================================================================================


@torch.no_grad()
def prepare_lexical_trap_benchmark(
    teacher_slices: Sequence[np.ndarray],
    texts: Sequence[str],
    num_queries: int = 200,
    max_cand_pool: int = 20000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Constructs model-agnostic semantic paraphrase vs lexical trap queries from the aligned text pool
    so Phase 0 v2 and Phase 0 v3 are judged on the exact same anchors, semantic positives, and traps.
    """
    n_avail = min(int(teacher_slices[0].shape[0]), len(texts))
    n_cand = min(int(max_cand_pool), n_avail)
    cand_texts = [texts[i] for i in range(n_cand)]
    char_sets = [extract_content_charset(t) for t in cand_texts]
    set_lens = np.array([len(s) for s in char_sets], dtype=np.int32)

    # Inverted index char -> candidate indices for fast exact Jaccard over 20,000 candidates
    char_to_cands: Dict[str, List[int]] = {}
    for j, cset in enumerate(char_sets):
        for ch in cset:
            char_to_cands.setdefault(ch, []).append(j)
    char_to_arr = {ch: np.asarray(idxs, dtype=np.int32) for ch, idxs in char_to_cands.items()}

    # Pre-normalize centered & raw teacher candidate matrices on CPU float32
    centered_teachers: List[torch.Tensor] = []
    raw_teachers: List[torch.Tensor] = []
    for arr in teacher_slices:
        e_c = torch.from_numpy(arr[:n_cand]).float()
        raw_teachers.append(F.normalize(e_c, p=2, dim=-1, eps=1e-8))
        centered_teachers.append(
            F.normalize(e_c - e_c.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-8)
        )

    anchor_pool = [
        i
        for i in range(n_cand)
        if 10 <= len(cand_texts[i].strip()) <= 35 and set_lens[i] >= 5
    ]
    if len(anchor_pool) < min(20, num_queries):
        anchor_pool = [i for i in range(n_cand) if set_lens[i] >= 3]

    rng = np.random.default_rng(seed + 404)
    rng.shuffle(anchor_pool)

    # Batch-scan candidate anchors in chunks of 128:
    # Pass 1 uses strict thresholds (Top-5 S_teacher with Jaccard <= 0.25 vs Trap Jaccard >= 0.35).
    # Pass 2 (adaptive quantile fallback) triggers ONLY if a tiny/formulaic pool yields too few queries.
    valid_queries: List[Dict[str, Any]] = []
    seen_q: set = set()
    scan_limit = min(len(anchor_pool), max(num_queries * 12, 1000))
    scan_anchors = anchor_pool[:scan_limit]
    min_strict_target = min(15, max(5, num_queries // 5))

    def _run_scan_pass(adaptive_fallback: bool):
        for b_st in range(0, len(scan_anchors), 128):
            if len(valid_queries) >= num_queries:
                break
            q_batch = [q for q in scan_anchors[b_st : b_st + 128] if q not in seen_q]
            if not q_batch:
                continue
            q_idx_t = torch.tensor(q_batch, dtype=torch.long)

            s_cent = torch.zeros((len(q_batch), n_cand), dtype=torch.float32)
            s_raw = torch.zeros((len(q_batch), n_cand), dtype=torch.float32)
            for ct, rt in zip(centered_teachers, raw_teachers):
                s_cent += (ct[q_idx_t] @ ct.T) / float(len(centered_teachers))
                s_raw += (rt[q_idx_t] @ rt.T) / float(len(raw_teachers))

            s_cent_np = s_cent.numpy()
            s_raw_np = s_raw.numpy()

            for row_i, q in enumerate(q_batch):
                if len(valid_queries) >= num_queries:
                    break
                q_set = char_sets[q]
                if not q_set:
                    continue

                inter = np.zeros(n_cand, dtype=np.int32)
                for ch in q_set:
                    inter[char_to_arr[ch]] += 1
                union = np.maximum(len(q_set) + set_lens - inter, 1)
                jaccard = inter.astype(np.float32) / union.astype(np.float32)

                valid_mask = np.ones(n_cand, dtype=bool)
                lo = max(0, q - 3)
                hi = min(n_cand, q + 4)
                valid_mask[lo:hi] = False
                valid_mask &= jaccard < 0.92
                if int(valid_mask.sum()) < 10:
                    continue

                sc_q = s_cent_np[row_i].copy()
                sr_q = s_raw_np[row_i].copy()
                med_cent = float(np.median(sc_q[valid_mask]))
                med_raw = float(np.median(sr_q[valid_mask]))

                if not adaptive_fallback:
                    pos_jacc_cap = 0.25
                    trap_jacc_floor = 0.35
                    sem_k = min(5, n_cand - 1)
                else:
                    nz_jacc = jaccard[valid_mask & (jaccard > 0.0)]
                    pos_jacc_cap = max(
                        0.25,
                        min(0.40, float(np.quantile(jaccard[valid_mask], 0.35))),
                    )
                    q_hi = float(np.quantile(nz_jacc, 0.80)) if nz_jacc.size > 0 else 0.20
                    trap_jacc_floor = min(0.35, max(0.18, q_hi))
                    if trap_jacc_floor <= pos_jacc_cap:
                        pos_jacc_cap = max(0.10, trap_jacc_floor - 0.08)
                    sem_k = min(10, n_cand - 1)

                sc_masked = np.where(valid_mask, sc_q, -1e9)
                top_sem = np.argpartition(-sc_masked, kth=sem_k)[:sem_k]
                top_sem = top_sem[np.argsort(-sc_masked[top_sem])]

                pos_cands = [
                    int(j) for j in top_sem if valid_mask[j] and jaccard[j] <= pos_jacc_cap
                ]
                low_lex_mask = valid_mask & (jaccard <= pos_jacc_cap)
                if not np.any(low_lex_mask):
                    continue
                best_low_lex_j = int(np.where(low_lex_mask, sc_q, -1e9).argmax())

                trap_mask = valid_mask & (jaccard >= trap_jacc_floor) & (
                    (sc_q < med_cent) | (sr_q < min(0.45, med_raw))
                )
                trap_idxs = np.flatnonzero(trap_mask)

                if pos_cands and trap_idxs.size > 0:
                    trap_order = trap_idxs[np.argsort(-jaccard[trap_idxs])[:5]]
                    seen_q.add(int(q))
                    valid_queries.append(
                        {
                            "q": int(q),
                            "pos_sem": pos_cands,
                            "best_low_lex_top1": best_low_lex_j,
                            "neg_lex": [int(x) for x in trap_order.tolist()],
                            "pos_teacher_sim": float(sr_q[pos_cands[0]]),
                            "pos_jaccard": float(jaccard[pos_cands[0]]),
                            "trap_teacher_sim": float(sr_q[int(trap_order[0])]),
                            "trap_jaccard": float(jaccard[int(trap_order[0])]),
                            "strict_tier": (not adaptive_fallback),
                        }
                    )

    _run_scan_pass(adaptive_fallback=False)
    if len(valid_queries) < min_strict_target:
        _run_scan_pass(adaptive_fallback=True)

    return {
        "n_cand": n_cand,
        "queries": valid_queries,
        "char_sets": char_sets,
        "raw_teachers": raw_teachers,
    }


@torch.no_grad()
def evaluate_dimension_3_for_model(
    z_unit: torch.Tensor,
    benchmark: Dict[str, Any],
    texts: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    queries = benchmark["queries"]
    if not queries:
        return {
            "num_valid_queries": 0,
            "win_rate": 0.0,
            "pair_auc": 0.5,
            "low_lex_recall_at_5": 0.0,
            "low_lex_recall_at_20": 0.0,
            "per_query_details": [],
        }

    wins = 0
    total_pairs = 0
    all_pos_scores: List[float] = []
    all_neg_scores: List[float] = []

    q_indices = torch.tensor([item["q"] for item in queries], dtype=torch.long)
    q_vecs = z_unit[q_indices]  # (Q, D)

    # Full-pool retrieval (excluding |j - q| <= 3) for Recall@5 / Recall@20 & Top-3 qualitative display
    top_vals, top_idxs = chunked_cosine_topk(q_vecs, z_unit, topk=30, device=device)

    recall5_hits = 0
    recall20_hits = 0
    per_query_details: List[Dict[str, Any]] = []

    for qi, item in enumerate(queries):
        q = item["q"]
        qv = z_unit[q]
        pos_list = item["pos_sem"]
        neg_list = item["neg_lex"]

        pos_sims = (z_unit[pos_list] @ qv).tolist()
        neg_sims = (z_unit[neg_list] @ qv).tolist()
        all_pos_scores.extend(pos_sims)
        all_neg_scores.extend(neg_sims)

        for ps in pos_sims:
            for ns in neg_sims:
                total_pairs += 1
                if ps > ns:
                    wins += 1
                elif ps == ns:
                    wins += 0.5

        # Filter out self and immediate neighbors |j - q| <= 3 from full-pool retrieved list
        filtered_retrieved: List[Tuple[int, float]] = []
        q_text = texts[q] if q < len(texts) else ""
        for v_c, i_c in zip(top_vals[qi].tolist(), top_idxs[qi].tolist()):
            ic = int(i_c)
            if abs(ic - q) <= 3:
                continue
            if ic < len(texts) and texts[ic] == q_text:
                continue
            filtered_retrieved.append((ic, float(v_c)))
            if len(filtered_retrieved) >= 20:
                break

        target_low_lex = item["best_low_lex_top1"]
        top5_ids = {idx for idx, _ in filtered_retrieved[:5]}
        top20_ids = {idx for idx, _ in filtered_retrieved[:20]}
        if target_low_lex in top5_ids or any(p in top5_ids for p in pos_list):
            recall5_hits += 1
        if target_low_lex in top20_ids or any(p in top20_ids for p in pos_list):
            recall20_hits += 1

        q_cset = extract_content_charset(q_text)
        top3_formatted = []
        for idx_r, cos_r in filtered_retrieved[:3]:
            r_text = texts[idx_r] if idx_r < len(texts) else f"[Clause #{idx_r}]"
            r_cset = extract_content_charset(r_text)
            union_len = max(len(q_cset | r_cset), 1)
            jacc_r = float(len(q_cset & r_cset)) / float(union_len)
            top3_formatted.append(
                {
                    "idx": idx_r,
                    "cos_z": cos_r,
                    "jaccard": jacc_r,
                    "text": format_clause_preview(idx_r, texts, max_chars=42),
                }
            )

        per_query_details.append(
            {
                "q": q,
                "pos_cos_z": float(pos_sims[0]),
                "trap_cos_z": float(neg_sims[0]),
                "margin": float(pos_sims[0] - neg_sims[0]),
                "top3": top3_formatted,
            }
        )

    pair_auc = _roc_auc_torch(
        torch.tensor(all_pos_scores, dtype=torch.float32),
        torch.tensor(all_neg_scores, dtype=torch.float32),
    )
    n_q = len(queries)
    return {
        "num_valid_queries": n_q,
        "win_rate": float(wins) / float(max(total_pairs, 1)),
        "pair_auc": pair_auc,
        "low_lex_recall_at_5": float(recall5_hits) / float(n_q),
        "low_lex_recall_at_20": float(recall20_hits) / float(n_q),
        "per_query_details": per_query_details,
    }


# =====================================================================================================
# 8. [维度 4] 五师合一盲测 (Single-Teacher Blind Modality Alignment)
# =====================================================================================================


@torch.no_grad()
def evaluate_dimension_4_blind_modality(
    model: LoadedPhase0Model,
    teacher_names: Sequence[str],
    teacher_slices: Sequence[np.ndarray],
    device: torch.device,
    blind_samples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    n_total = int(teacher_slices[0].shape[0])
    b_eval = min(int(blind_samples), n_total)
    rng = np.random.default_rng(seed + 505)
    test_idx = rng.choice(n_total, size=b_eval, replace=False)

    embs_dev = [
        torch.from_numpy(arr[test_idx]).to(device=device, dtype=torch.float32)
        for arr in teacher_slices
    ]
    n_views = len(embs_dev)

    with torch.autocast(device_type=device.type, enabled=False):
        f_stack = model.fuser.encode_views(embs_dev)  # (B, 5, d_model)
        f_full = model.fuser.fuse_encoded_views(f_stack, weights=None)
        z_full = model.god_encoder(f_full).float()
        z_full_unit = F.normalize(z_full, p=2, dim=-1, eps=1e-8)

        labels = torch.arange(b_eval, device=device)
        per_teacher_blind: Dict[str, Dict[str, float]] = {}

        for m_i, t_name in enumerate(teacher_names):
            w_onehot = torch.zeros(n_views, dtype=torch.float32, device=device)
            w_onehot[m_i] = 1.0
            f_single = model.fuser.fuse_encoded_views(f_stack, weights=w_onehot)
            z_single = model.god_encoder(f_single).float()
            z_single_unit = F.normalize(z_single, p=2, dim=-1, eps=1e-8)

            mean_cos = float((z_single_unit * z_full_unit).sum(dim=-1).mean().item())
            sim_mat = z_single_unit @ z_full_unit.T  # (B, B)
            top1_acc = float((sim_mat.argmax(dim=-1) == labels).float().mean().item())
            k5 = min(5, b_eval)
            top5_idxs = torch.topk(sim_mat, k=k5, dim=-1).indices
            top5_acc = float((top5_idxs == labels.unsqueeze(-1)).any(dim=-1).float().mean().item())

            per_teacher_blind[t_name] = {
                "cos_to_5t": mean_cos,
                "top1_acc": top1_acc,
                "top5_acc": top5_acc,
            }

    mean_cos_all = float(
        np.mean([v["cos_to_5t"] for v in per_teacher_blind.values()])
    )
    mean_top1_all = float(
        np.mean([v["top1_acc"] for v in per_teacher_blind.values()])
    )
    mean_top5_all = float(
        np.mean([v["top5_acc"] for v in per_teacher_blind.values()])
    )
    return {
        "blind_samples": b_eval,
        "per_teacher": per_teacher_blind,
        "mean_cos_to_5t": mean_cos_all,
        "mean_top1_acc": mean_top1_all,
        "mean_top5_acc": mean_top5_all,
    }


# =====================================================================================================
# 9. Rich Chinese + Metric Terminal Reporting
# =====================================================================================================


def _fmt_opt(val: Optional[float], fmt: str = "{:.4f}", na: str = "N/A") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return na
    return fmt.format(val)


def print_dimension_1_report(
    models: Sequence[LoadedPhase0Model],
    d1_results: Dict[str, Dict[str, Any]],
    teacher_names: Sequence[str],
):
    print("\n" + "=" * 100)
    print("📐 [维度 1] #055 几何丰满度与白化语义保真审计 (Audit #055 Geometry & Whitened Semantics)")
    print("=" * 100)
    for m in models:
        r = d1_results[m.tag]
        print(f"\n▶ {m.label}  (审计抽样 M={r['subsample_m']}, 线性探针 {r['probe_train_n']} train / {r['probe_test_n']} test)")
        print(
            f"  • 谱几何健康度 : PR = {r['pr']:.2f} (方差标准化 PR = {r['whitened_pr']:.2f}) | "
            f"PC1% = {r['pc1_pct']:.2f}% | Top5-PC% = {r['top5_pct']:.2f}% | "
            f"||z||_2 = {r['z_norm_mean']:.3f} ± {r['z_norm_std']:.3f}"
        )
        raw_t_str = " | ".join(
            f"{tn}={r['raw_spearman_per_teacher'][tn]:.4f}" for tn in teacher_names
        )
        print(
            f"  • RawCos Spearman      : 5师均值={r['raw_spearman_5t_avg']:.4f} "
            f"(中心化共识={r['raw_spearman_5t_centered']:.4f})  [{raw_t_str}]"
        )
        wh_t_str = " | ".join(
            f"{tn}={r['whitened_spearman_per_teacher'][tn]:.4f}" for tn in teacher_names
        )
        print(
            f"  • Whitened Spearman ★  : 5师均值={r['whitened_spearman_5t_avg']:.4f} "
            f"(中心化共识={r['whitened_spearman_5t_centered']:.4f})  [{wh_t_str}]"
        )
        asym_str = (
            f"{r['asym_next_at_64'] * 100.0:.2f}%"
            if r["asym_next_at_64"] is not None
            else "N/A (无 next_clause_head)"
        )
        print(
            f"  • 相邻语境连续性       : AdjAUC={r['adj_auc']:.4f} (段内 InDoc={r['adj_auc_indoc']:.4f}) | "
            f"AdjCosGap=+{r['adj_cos_gap']:.4f} | RawNext@{r['next_clause_block_size']}={r['raw_next_at_64'] * 100.0:.2f}% | "
            f"AsymNext@{r['next_clause_block_size']}={asym_str}"
        )
        if r["recon_per_teacher"] is not None:
            rec_str = " | ".join(
                f"{tn}={r['recon_per_teacher'][tn]:.4f}" for tn in teacher_names
            )
            print(
                f"  • 5师反向重建头余弦    : Mean ReconCos={r['recon_mean_cos']:.4f}  [{rec_str}]"
            )
        else:
            print("  • 5师反向重建头余弦    : N/A (该检查点不含 recon_heads.pt)")

        probe_bge = r["probe_cos_per_teacher"].get("bge")
        probe_qwen = r["probe_cos_per_teacher"].get("qwen")
        top1_bge = r["probe_top1_per_teacher"].get("bge")
        print(
            f"  • 公平线性探针 (Ridge) : 5师均值 Cos={r['probe_cos_5t_mean']:.4f} | "
            f"LinearProbeCos_BGE={_fmt_opt(probe_bge)} (Top1@{r['probe_test_n']}={_fmt_opt(top1_bge, '{:.2%}')}) | "
            f"LinearProbeCos_Qwen={_fmt_opt(probe_qwen)}"
        )


def print_dimension_2_report(
    models: Sequence[LoadedPhase0Model],
    d2_results: Dict[str, Dict[str, Any]],
):
    print("\n" + "=" * 100)
    print("🌐 [维度 2] 球面测地线漫游与空腔探测 (SLERP Geodesic Walk & Midpoint Cavity Probe)")
    print("=" * 100)
    num_walks = len(d2_results[models[0].tag]["walks"])
    for w_idx in range(num_walks):
        w0 = d2_results[models[0].tag]["walks"][w_idx]
        print(
            f"\n🧭 漫游轨迹 #{w_idx + 1}: [#{w0['idx_a']}] {w0['text_a']}  ==>  [#{w0['idx_b']}] {w0['text_b']}"
        )
        for m in models:
            w = d2_results[m.tag]["walks"][w_idx]
            print(f"  ── {m.label} (端点余弦 cos(z_A, z_B) = {w['endpoint_z_cos']:.4f}):")
            for st in w["steps"]:
                rec_part = (
                    f" | ReconCos={st['recon_cos']:.3f}" if st["recon_cos"] is not None else ""
                )
                mid_flag = " ★[中点]" if abs(st["alpha"] - 0.5) < 1e-6 else "        "
                top3_str = " ; ".join(
                    f"#{it['idx']}({it['cos']:.3f}) {it['text']}" for it in st["top3"]
                )
                print(
                    f"     α={st['alpha']:.1f}{mid_flag} | NN_Cos={st['nn_cos']:.4f} "
                    f"(非端点ExclAB={st['excl_ab_cos']:.4f}){rec_part} -> {top3_str}"
                )


def print_dimension_3_report(
    models: Sequence[LoadedPhase0Model],
    benchmark: Optional[Dict[str, Any]],
    d3_results: Dict[str, Optional[Dict[str, Any]]],
    texts: Optional[Sequence[str]],
    num_examples: int = 3,
):
    print("\n" + "=" * 100)
    print("🧠 [维度 3] 「真懂语义 vs 只认字形」反词袋检索测试 (Semantic Paraphrase vs Lexical Overlap Trap)")
    print("=" * 100)
    if benchmark is None or texts is None:
        print("  ⚠️ 当前未加载 Parquet 文本（--no_text 或沙盒文件权限受限），已优雅跳过维度 3 词形陷阱评测。")
        return

    queries = benchmark["queries"]
    if not queries:
        print("  ⚠️ 候选池中未筛选出满足严格字面低重叠/高语义反差条件的查询样本。")
        return

    for m in models:
        r = d3_results[m.tag]
        assert r is not None
        print(
            f"  ▶ {m.label} (有效锚点查询数={r['num_valid_queries']}, 候选池={benchmark['n_cand']:,}): "
            f"反词袋胜率 WinRate={r['win_rate'] * 100.0:.2f}% | Pairwise AUC={r['pair_auc']:.4f} | "
            f"低字面重叠 Teacher-Top1 Recall@5={r['low_lex_recall_at_5'] * 100.0:.2f}% "
            f"(Recall@20={r['low_lex_recall_at_20'] * 100.0:.2f}%)"
        )

    # Select `num_examples` vivid examples (preferring largest v3-v2 improvement when both exist, else top semantic contrast)
    n_ex = min(int(num_examples), len(queries))
    if len(models) == 2 and d3_results.get("v2") and d3_results.get("v3"):
        det_v2 = d3_results["v2"]["per_query_details"]
        det_v3 = d3_results["v3"]["per_query_details"]
        order = sorted(
            range(len(queries)),
            key=lambda i: (det_v3[i]["margin"] - det_v2[i]["margin"], det_v3[i]["margin"]),
            reverse=True,
        )
    else:
        det_m = d3_results[models[0].tag]["per_query_details"]  # type: ignore[index]
        order = sorted(range(len(queries)), key=lambda i: det_m[i]["margin"], reverse=True)

    print(f"\n  🔍 反词袋定性对决案例展示 (Top-{n_ex}):")
    for rank_i, qi in enumerate(order[:n_ex], start=1):
        q_meta = queries[qi]
        q_idx = q_meta["q"]
        pos_idx = q_meta["pos_sem"][0]
        trap_idx = q_meta["neg_lex"][0]
        print(
            f"\n  [案例 #{rank_i}] 锚点原句 [#{q_idx}]: {format_clause_preview(q_idx, texts, 60)}"
        )
        print(
            f"    ├─ 5师真语义同义句 [#{pos_idx}] (TeacherCos={q_meta['pos_teacher_sim']:.3f}, 字面Jaccard={q_meta['pos_jaccard']:.2f}): "
            f"{format_clause_preview(pos_idx, texts, 56)}"
        )
        print(
            f"    ├─ 高字面重叠陷阱   [#{trap_idx}] (TeacherCos={q_meta['trap_teacher_sim']:.3f}, 字面Jaccard={q_meta['trap_jaccard']:.2f}): "
            f"{format_clause_preview(trap_idx, texts, 56)}"
        )
        for m in models:
            det = d3_results[m.tag]["per_query_details"][qi]  # type: ignore[index]
            t3_str = " | ".join(
                f"#{it['idx']}(cos={it['cos_z']:.3f}, Jac={it['jaccard']:.2f}) {it['text']}"
                for it in det["top3"]
            )
            print(
                f"    └─ {m.label} [cos(正)={det['pos_cos_z']:.3f} vs cos(陷阱)={det['trap_cos_z']:.3f}, Δ={det['margin']:+.3f}] "
                f"Top-3: {t3_str}"
            )


def print_dimension_4_report(
    models: Sequence[LoadedPhase0Model],
    d4_results: Dict[str, Dict[str, Any]],
    teacher_names: Sequence[str],
):
    print("\n" + "=" * 100)
    print("🎯 [维度 4] 五师合一单路盲测对齐 (Single-Teacher Blind Modality Alignment)")
    print("=" * 100)
    for m in models:
        r = d4_results[m.tag]
        print(
            f"\n▶ {m.label}  ({r['blind_samples']}-way 跨视图盲测: 单师 One-Hot -> z_god 检索五师融合 z_god)"
        )
        print(
            f"  • 五路平均 : Mean Cos={r['mean_cos_to_5t']:.4f} | "
            f"{r['blind_samples']}-way Top-1={r['mean_top1_acc'] * 100.0:.2f}% | "
            f"Top-5={r['mean_top5_acc'] * 100.0:.2f}%"
        )
        for tn in teacher_names:
            tr = r["per_teacher"][tn]
            print(
                f"    - {tn:<10s} only : Cos(z_single, z_5T) = {tr['cos_to_5t']:.4f} | "
                f"Top-1 = {tr['top1_acc'] * 100.0:6.2f}% | Top-5 = {tr['top5_acc'] * 100.0:6.2f}%"
            )


def print_executive_summary_table(
    models: Sequence[LoadedPhase0Model],
    d1: Dict[str, Dict[str, Any]],
    d2: Dict[str, Dict[str, Any]],
    d3: Dict[str, Optional[Dict[str, Any]]],
    d4: Dict[str, Dict[str, Any]],
):
    print("\n" + "=" * 108)
    print("🏆 终局总览对比表 (Phase 0 Manifold Verification Executive Summary)")
    print("=" * 108)

    def _extract_rows_for_tag(tag: str) -> List[Tuple[str, Optional[float], str, bool]]:
        # (metric_name, numeric_val, formatted_str, higher_is_better)
        r1 = d1[tag]
        r2 = d2[tag]
        r3 = d3.get(tag)
        r4 = d4[tag]
        bge_wh = r1["whitened_spearman_per_teacher"].get("bge")
        qwen_wh = r1["whitened_spearman_per_teacher"].get("qwen")
        bge_prb = r1["probe_cos_per_teacher"].get("bge")
        qwen_prb = r1["probe_cos_per_teacher"].get("qwen")

        return [
            ("[D1] 参与比 Participation Ratio (PR ↑)", r1["pr"], f"{r1['pr']:.2f}", True),
            ("[D1] PC1 方差垄断率 PC1% (↓)", r1["pc1_pct"], f"{r1['pc1_pct']:.2f}%", False),
            ("[D1] Top-5 主成分累计方差 Top5-PC% (↓)", r1["top5_pct"], f"{r1['top5_pct']:.2f}%", False),
            (
                "[D1] Raw Spearman vs 5-Teacher Avg (↑)",
                r1["raw_spearman_5t_avg"],
                f"{r1['raw_spearman_5t_avg']:.4f}",
                True,
            ),
            (
                "[D1] ★ Whitened Spearman vs BGE (#055 ↑)",
                bge_wh,
                _fmt_opt(bge_wh),
                True,
            ),
            (
                "[D1] ★ Whitened Spearman vs Qwen (↑)",
                qwen_wh,
                _fmt_opt(qwen_wh),
                True,
            ),
            (
                "[D1] ★ Whitened Spearman vs 5T Consensus (↑)",
                r1["whitened_spearman_5t_centered"],
                f"{r1['whitened_spearman_5t_centered']:.4f}",
                True,
            ),
            ("[D1] 相邻句连续性 AdjAUC (↑)", r1["adj_auc"], f"{r1['adj_auc']:.4f}", True),
            (
                "[D1] 下一句检索 RawNext@64 / AsymNext@64 (↑)",
                r1["asym_next_at_64"] if r1["asym_next_at_64"] is not None else r1["raw_next_at_64"],
                (
                    f"{r1['raw_next_at_64'] * 100.0:.1f}% / {r1['asym_next_at_64'] * 100.0:.1f}%"
                    if r1["asym_next_at_64"] is not None
                    else f"{r1['raw_next_at_64'] * 100.0:.1f}% / N/A"
                ),
                True,
            ),
            (
                "[D1] 5师反向重建头余弦 ReconCos Mean (↑)",
                r1["recon_mean_cos"],
                _fmt_opt(r1["recon_mean_cos"]),
                True,
            ),
            (
                "[D1] 公平线性探针 LinearProbeCos BGE (↑)",
                bge_prb,
                _fmt_opt(bge_prb),
                True,
            ),
            (
                "[D1] 公平线性探针 LinearProbeCos Qwen (↑)",
                qwen_prb,
                _fmt_opt(qwen_prb),
                True,
            ),
            (
                "[D2] SLERP 中点(α=0.5) 最近邻 NN_Cos (↑)",
                r2["midpoint_nn_cos_mean"],
                f"{r2['midpoint_nn_cos_mean']:.4f}",
                True,
            ),
            (
                "[D2] SLERP 中点非端点桥接 ExclAB_Cos (↑)",
                r2["midpoint_excl_ab_cos_mean"],
                f"{r2['midpoint_excl_ab_cos_mean']:.4f}",
                True,
            ),
            (
                "[D3] 反词袋同义辨析胜率 LexTrap WinRate (↑)",
                r3["win_rate"] if r3 else None,
                f"{r3['win_rate'] * 100.0:.2f}%" if r3 else "N/A (无文本)",
                True,
            ),
            (
                "[D3] 低字面重叠语义召回 LowLex Recall@5 (↑)",
                r3["low_lex_recall_at_5"] if r3 else None,
                f"{r3['low_lex_recall_at_5'] * 100.0:.2f}%" if r3 else "N/A (无文本)",
                True,
            ),
            (
                "[D4] 单师盲测对齐均值余弦 BlindCos Mean (↑)",
                r4["mean_cos_to_5t"],
                f"{r4['mean_cos_to_5t']:.4f}",
                True,
            ),
            (
                "[D4] 单师盲测 1000-way Top-1 准确率 (↑)",
                r4["mean_top1_acc"],
                f"{r4['mean_top1_acc'] * 100.0:.2f}%",
                True,
            ),
        ]

    if len(models) == 1:
        tag = models[0].tag
        rows = _extract_rows_for_tag(tag)
        print(f"{'指标 (Metric)':<46s} | {models[0].label:<28s}")
        print("-" * 80)
        for name, _val, s_val, _hib in rows:
            print(f"{name:<46s} | {s_val:<28s}")
        print("=" * 108)
        return

    rows_v2 = _extract_rows_for_tag("v2")
    rows_v3 = _extract_rows_for_tag("v3")
    print(
        f"{'指标 (Metric)':<46s} | {'Phase 0 v2':<18s} | {'Phase 0 v3':<18s} | {'Δ (v3 - v2)':<14s}"
    )
    print("-" * 108)
    for (name, v2_num, v2_s, hib), (_n3, v3_num, v3_s, _h3) in zip(rows_v2, rows_v3):
        if v2_num is not None and v3_num is not None:
            diff = v3_num - v2_num
            good = (diff > 1e-6) if hib else (diff < -1e-6)
            badge = "✅" if good else ("➖" if abs(diff) <= 1e-6 else "⚠️")
            delta_s = f"{diff:+.4f} {badge}"
        else:
            delta_s = "—"
        print(f"{name:<46s} | {v2_s:<18s} | {v3_s:<18s} | {delta_s:<14s}")
    print("=" * 108)


# =====================================================================================================
# 10. CLI Entry Point
# =====================================================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 0 v2 vs Phase 0 v3 Comprehensive 4-Dimension Manifold Verification Suite (PyTorch)"
    )
    parser.add_argument(
        "--v2_ckpt",
        type=str,
        default="checkpoints/p0_v2_step_202913",
        help="Path to Phase 0 v2 checkpoint folder (pass '' or 'none' to skip v2)",
    )
    parser.add_argument(
        "--v3_ckpt",
        type=str,
        default="",
        help="Path to Phase 0 v3 checkpoint folder or parent directory containing p0_v3_* subfolders",
    )
    parser.add_argument("--config_file", type=str, default="dataset_config.json")
    parser.add_argument("--npz_dir", type=str, default="embs/catclever/emb_npy")
    parser.add_argument("--emb_paths", nargs="*", default=None)
    parser.add_argument(
        "--parquet_path",
        type=str,
        default="data/Basic_ZH/chunked_mixed_omni.parquet",
    )
    parser.add_argument("--no_text", action="store_true", help="Skip loading Parquet text chunks")
    parser.add_argument("--pool_size", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--audit_subsample", type=int, default=2048)
    parser.add_argument("--whiten_eps", type=float, default=1e-4)
    parser.add_argument("--num_walks", type=int, default=3)
    parser.add_argument(
        "--walk_pairs",
        type=str,
        default="",
        help="Optional explicit SLERP walk pairs, e.g. '100:25000,500:40000'",
    )
    parser.add_argument("--num_queries", type=int, default=200)
    parser.add_argument("--num_examples", type=int, default=3)
    parser.add_argument("--blind_samples", type=int, default=1000)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_json", type=str, default="", help="Optional output JSON report path")
    return parser


def _is_skipped_ckpt_arg(val: Optional[str]) -> bool:
    if val is None:
        return True
    return val.strip().lower() in ("", "none", "null", "skip", "false")


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    print(f"🚀 [Init] Phase 0 v2/v3 流形对决验证套件启动 | 计算设备: {device} | 计算精度: float32")

    # 1. Resolve and load requested checkpoint(s)
    models: List[LoadedPhase0Model] = []
    default_v2 = "checkpoints/p0_v2_step_202913"

    if not _is_skipped_ckpt_arg(args.v2_ckpt):
        v2_cand = args.v2_ckpt
        v2_exists = os.path.exists(v2_cand) or os.path.exists(os.path.join(PROJECT_ROOT, v2_cand))
        if (not v2_exists) and v2_cand == default_v2 and (not _is_skipped_ckpt_arg(args.v3_ckpt)):
            print(f"ℹ️  [Model] 默认 v2 路径 `{v2_cand}` 不存在，自动切换为仅评估 Phase 0 v3。")
        else:
            models.append(load_phase0_checkpoint(v2_cand, tag="v2", device=device))

    if not _is_skipped_ckpt_arg(args.v3_ckpt):
        models.append(load_phase0_checkpoint(args.v3_ckpt, tag="v3", device=device))

    if not models:
        raise ValueError("必须至少提供一个有效的检查点（--v2_ckpt 和/或 --v3_ckpt）。")

    # 2. Memory-safe 5-teacher slice loading + graceful Parquet text loading
    teacher_names, teacher_slices, actual_pool = load_teacher_pool_memory_safe(
        config_file=args.config_file,
        npz_dir=args.npz_dir,
        pool_size=args.pool_size,
        emb_paths_override=args.emb_paths,
    )
    texts, text_status = load_clause_texts_graceful(
        parquet_path=args.parquet_path,
        pool_size=actual_pool,
        no_text=args.no_text,
    )

    # Validate embedding dimensions match loaded checkpoint adapters
    loaded_dims = [int(arr.shape[1]) for arr in teacher_slices]
    for m in models:
        if list(m.emb_dims) != loaded_dims:
            raise ValueError(
                f"{m.label} 期望的 5-Teacher 维度 {m.emb_dims} 与数据分片实际维度 {loaded_dims} 不一致！"
            )

    # 3. Encode full N-sentence pool for each model
    encoded_pools: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for m in models:
        encoded_pools[m.tag] = encode_pool_z_god(
            model=m,
            teacher_slices=teacher_slices,
            batch_size=args.batch_size,
            device=device,
        )

    # Shared deterministic SLERP walk pairs & Lexical Trap benchmark across models
    walk_pairs = select_slerp_walk_pairs(
        n_total=actual_pool,
        teacher_slices=teacher_slices,
        texts=texts,
        num_walks=args.num_walks,
        walk_pairs_arg=args.walk_pairs,
        seed=args.seed,
    )
    lex_benchmark: Optional[Dict[str, Any]] = None
    if texts is not None:
        lex_benchmark = prepare_lexical_trap_benchmark(
            teacher_slices=teacher_slices,
            texts=texts,
            num_queries=args.num_queries,
            max_cand_pool=min(20000, actual_pool),
            seed=args.seed,
        )

    # 4. Run all 4 verification dimensions
    d1_results: Dict[str, Dict[str, Any]] = {}
    d2_results: Dict[str, Dict[str, Any]] = {}
    d3_results: Dict[str, Optional[Dict[str, Any]]] = {}
    d4_results: Dict[str, Dict[str, Any]] = {}

    for m in models:
        z_god, z_unit = encoded_pools[m.tag]
        d1_results[m.tag] = evaluate_dimension_1_audit_055(
            model=m,
            z_god=z_god,
            z_unit=z_unit,
            teacher_names=teacher_names,
            teacher_slices=teacher_slices,
            device=device,
            subsample_m=args.audit_subsample,
            whiten_eps=args.whiten_eps,
            seed=args.seed,
        )
        d2_results[m.tag] = evaluate_dimension_2_slerp_walks(
            model=m,
            z_god=z_god,
            z_unit=z_unit,
            walk_pairs=walk_pairs,
            teacher_slices=teacher_slices,
            texts=texts,
            device=device,
        )
        if lex_benchmark is not None and texts is not None:
            d3_results[m.tag] = evaluate_dimension_3_for_model(
                z_unit=z_unit,
                benchmark=lex_benchmark,
                texts=texts,
                device=device,
            )
        else:
            d3_results[m.tag] = None

        d4_results[m.tag] = evaluate_dimension_4_blind_modality(
            model=m,
            teacher_names=teacher_names,
            teacher_slices=teacher_slices,
            device=device,
            blind_samples=args.blind_samples,
            seed=args.seed,
        )

    # 5. Print comprehensive side-by-side reports
    print_dimension_1_report(models, d1_results, teacher_names)
    print_dimension_2_report(models, d2_results)
    print_dimension_3_report(models, lex_benchmark, d3_results, texts, num_examples=args.num_examples)
    print_dimension_4_report(models, d4_results, teacher_names)
    print_executive_summary_table(models, d1_results, d2_results, d3_results, d4_results)

    if args.save_json:
        payload = {
            "pool_size": actual_pool,
            "device": str(device),
            "text_status": text_status,
            "models": {
                m.tag: {
                    "label": m.label,
                    "ckpt_dir": m.ckpt_dir,
                    "sphere_scale": m.sphere_scale,
                    "global_step": m.global_step,
                    "dim1_audit_055": d1_results[m.tag],
                    "dim2_slerp_walk": d2_results[m.tag],
                    "dim3_lexical_trap": d3_results[m.tag],
                    "dim4_blind_modality": d4_results[m.tag],
                }
                for m in models
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\n💾 [JSON] 已保存完整评测报告至: {args.save_json}")


if __name__ == "__main__":
    main()
