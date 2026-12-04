import os

# Optimization (#071): Enable expandable CUDA memory segments prior to importing torch.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from contextlib import nullcontext
import glob
import json
import math
import re
import shutil
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file

# Ensure workspace root is at the front of sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir in sys.path and os.path.exists(os.path.join(script_dir, "model.py")):
    sys.path = [p for p in sys.path if p != script_dir] + [script_dir]

from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import AsymmetricNextClauseHeadCUDA
from model.phase0_god_encoder_v4_cuda import (
    FixedMuveraSimHashPartitionerCUDA,
    FrozenSonarOnlineTeacherCUDA,
    HierarchicalGodEncoderV4CUDA,
    HierarchicalGodUnfolderV4CUDA,
    MuveraBucketTargets,
)
from model.phase1_charencoder_cuda import load_mlx_safetensors_into_torch
from model.phase1_charencoder_v3_cuda import (
    HolographicCharEncoderV3CUDA,
    TinyCharEncoderV3CUDA,
)
from training.core.char_tokenizer import CharTokenizer
from training.data.alignment_dataloader import (
    Phase1_ChunkedNpzDataLoader,
    Phase1_MultiEmbDataLoader,
)
from training.infra.colab_drive_guard import (
    assert_colab_drive_mounted,
    cosine_warmup_lr_schedule,
    is_colab_drive_mounted,
    load_optional_config,
    mirror_checkpoint_to_hf_hub as _mirror_checkpoint_to_hf_hub,
    resolve_or_fetch_parquet_path,
    resolve_path_maybe_relative,
)
from training.infra.npz_chunk_router import (
    attach_chunk_download_router,
    disable_chunk_prefetch,
    enable_download_only_prefetch,
)
from training.losses.phase1_char_encoder_v2_loss import CharSubspaceAnchorHeadCUDA
from training.losses.phase1_char_encoder_v3_loss import (
    Phase1V3LossWeights,
    compute_phase1_v3_distill_loss,
    evaluate_phase1_v3_health,
)
from training.train_phase0_v4_cuda import (
    _normalize_data_source,
    _resolve_sonar_torch_dtype,
    _torch_load_compat,
    encode_sonar_and_muvera_microbatched,
    load_phase0_v4_checkpoint,
)


PHASE0_V4_TEACHER_ARTIFACTS: Tuple[str, ...] = (
    "sense_fuser.safetensors",
    "god_encoder_v4.safetensors",
    "god_unfolder_v4.safetensors",
    "muvera_partitioner.safetensors",
    "sense_fuser.pt",
    "god_encoder_v4.pt",
    "god_unfolder_v4.pt",
    "muvera_partitioner.pt",
    "recon_heads.pt",
    "next_clause_head.pt",
    "manifold_stats.pt",
    "training_args.json",
    "dataloader.json",
)


def mirror_checkpoint_to_hf_hub(
    ckpt_dir: str,
    hf_ckpt_repo: Optional[str],
    include_optimizer: bool = False,
    subfolder_prefix: str = "p1_v3",
    stage_label: str = "Phase 1 v3",
) -> bool:
    """
    Mirrors a saved Phase 1 v3 checkpoint directory to a private Hugging Face model repository
    under `p1_v3/<basename(ckpt_dir)>`. Non-fatal on network/API errors so training never crashes.
    """
    return _mirror_checkpoint_to_hf_hub(
        ckpt_dir=ckpt_dir,
        hf_ckpt_repo=hf_ckpt_repo,
        include_optimizer=include_optimizer,
        subfolder_prefix=subfolder_prefix,
        stage_label=stage_label,
    )


def mirror_phase1_v3_checkpoint_to_hf_hub(
    ckpt_dir: str,
    hf_ckpt_repo: Optional[str],
    include_optimizer: bool = False,
) -> bool:
    return mirror_checkpoint_to_hf_hub(
        ckpt_dir=ckpt_dir,
        hf_ckpt_repo=hf_ckpt_repo,
        include_optimizer=include_optimizer,
        subfolder_prefix="p1_v3",
        stage_label="Phase 1 v3",
    )


# ==============================================================================
# 1. Phase 0 v4 Teacher Resolution, Best-Alias Sync & Frozen Loading
# ==============================================================================


def _has_valid_phase0_v4_teacher_files(ckpt_dir: str) -> bool:
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return False
    required = ("sense_fuser.pt", "god_encoder_v4.pt", "god_unfolder_v4.pt")
    return all(
        os.path.isfile(os.path.join(ckpt_dir, fn))
        and os.path.getsize(os.path.join(ckpt_dir, fn)) > 0
        for fn in required
    )


def _extract_phase0_v4_step(ckpt_dir: str) -> int:
    ms_path = os.path.join(ckpt_dir, "manifold_stats.pt")
    if os.path.isfile(ms_path) and os.path.getsize(ms_path) > 0:
        try:
            ms_obj = _torch_load_compat(ms_path, map_location="cpu")
            if isinstance(ms_obj, dict) and ms_obj.get("global_step") is not None:
                return int(ms_obj["global_step"])
        except Exception:
            pass

    dl_path = os.path.join(ckpt_dir, "dataloader.json")
    if os.path.isfile(dl_path) and os.path.getsize(dl_path) > 0:
        try:
            with open(dl_path, "r", encoding="utf-8") as f:
                dl_obj = json.load(f)
            if isinstance(dl_obj, dict) and dl_obj.get("global_step") is not None:
                return int(dl_obj["global_step"])
        except Exception:
            pass

    m = re.search(r"(?:^|_)step_(\d+)$", os.path.basename(os.path.normpath(ckpt_dir)))
    return int(m.group(1)) if m else 0


def resolve_phase0_v4_teacher_checkpoint(ckpt_path: str) -> str:
    """
    Resolves either a direct Phase 0 v4 checkpoint directory containing
    `("sense_fuser.pt", "god_encoder_v4.pt", "god_unfolder_v4.pt")` or scans child
    directories (`*_step_*`, `*_best`, `best`, `*_latest_emergency`) and picks the
    valid directory with the highest `global_step` (preferring regular/best over
    emergency on ties, and preferring `*_best`/`best` when tied with regular at the
    same highest `global_step`).
    """
    if not ckpt_path:
        return ckpt_path
    if _has_valid_phase0_v4_teacher_files(ckpt_path):
        return ckpt_path
    if not os.path.isdir(ckpt_path):
        return ckpt_path

    candidates: List[Tuple[int, int, int, str]] = []
    for entry in sorted(os.listdir(ckpt_path)):
        child = os.path.join(ckpt_path, entry)
        if not _has_valid_phase0_v4_teacher_files(child):
            continue
        is_emerg = entry.endswith("_latest_emergency") or entry.endswith("_emergency") or entry == "latest_emergency"
        is_best = entry == "best" or entry.endswith("_best")
        step_val = _extract_phase0_v4_step(child)
        non_emerg_rank = 0 if is_emerg else 1
        best_tie_rank = 1 if is_best else 0
        candidates.append((step_val, non_emerg_rank, best_tie_rank, child))

    if not candidates:
        return ckpt_path

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    chosen = candidates[-1][3]
    print(
        f"[Teacher] Auto-resolved Phase 0 v4 checkpoint: {chosen} "
        f"(global_step={candidates[-1][0]})"
    )
    return chosen


def sync_phase0_v4_best_if_newer(
    p0_v4_root: str,
    prefix: str = "p0_v4_muvera_sonar",
) -> str:
    """
    If `p0_v4_root` contains a regular `step_*` Phase 0 v4 checkpoint with a strictly higher
    `global_step` than `{prefix}_best` (e.g. `step_48000` vs stale `best` at `step_4840`),
    atomically refreshes `{prefix}_best` with all 13 non-optimizer artifacts (guarded by
    `assert_colab_drive_mounted`), and returns the resolved active teacher directory.
    """
    if not p0_v4_root or not os.path.isdir(p0_v4_root):
        return p0_v4_root
    if _has_valid_phase0_v4_teacher_files(p0_v4_root):
        return p0_v4_root

    pref_re = (
        re.compile(rf"^{re.escape(prefix)}_step_(\d+)$")
        if prefix
        else re.compile(r"^step_(\d+)$")
    )
    any_step_re = re.compile(r"(?:^|_)step_(\d+)$")

    pref_regulars: List[Tuple[int, str]] = []
    any_regulars: List[Tuple[int, str]] = []
    for entry in sorted(os.listdir(p0_v4_root)):
        child = os.path.join(p0_v4_root, entry)
        if not _has_valid_phase0_v4_teacher_files(child):
            continue
        if entry.endswith("_emergency") or entry == "latest_emergency":
            continue
        if pref_re.match(entry):
            pref_regulars.append((_extract_phase0_v4_step(child), child))
        elif any_step_re.search(entry):
            any_regulars.append((_extract_phase0_v4_step(child), child))

    regulars = pref_regulars if pref_regulars else any_regulars
    if regulars:
        regulars.sort(key=lambda item: (item[0], item[1]))
        newest_step, newest_src = regulars[-1]

        best_name = f"{prefix}_best" if prefix else "best"
        best_dir = os.path.join(p0_v4_root, best_name)
        cur_best_step = (
            _extract_phase0_v4_step(best_dir)
            if _has_valid_phase0_v4_teacher_files(best_dir)
            else -1
        )

        if newest_step > cur_best_step:
            assert_colab_drive_mounted(p0_v4_root)
            assert_colab_drive_mounted(best_dir)
            os.makedirs(best_dir, exist_ok=True)
            copied_count = 0
            for fn in PHASE0_V4_TEACHER_ARTIFACTS:
                src_file = os.path.join(newest_src, fn)
                if not (os.path.isfile(src_file) and os.path.getsize(src_file) > 0):
                    continue
                dst_file = os.path.join(best_dir, fn)
                tmp_file = f"{dst_file}.sync_{os.getpid()}_{threading.get_ident()}.tmp"
                try:
                    shutil.copy2(src_file, tmp_file)
                    os.replace(tmp_file, dst_file)
                    copied_count += 1
                finally:
                    if os.path.exists(tmp_file):
                        try:
                            os.remove(tmp_file)
                        except OSError:
                            pass
            print(
                f"[Teacher Sync] Refreshed {best_name} (step {cur_best_step} -> {newest_step}, "
                f"{copied_count} artifacts) from {newest_src}"
            )

    return resolve_phase0_v4_teacher_checkpoint(p0_v4_root)


def _infer_phase0_v4_arch_from_state_dicts(ckpt_dir: str) -> Dict[str, Any]:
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
    num_pos_freqs = int(enc_sd["pos_mlp.0.weight"].shape[1]) // 2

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
        "num_pos_freqs": num_pos_freqs,
        "unfolder_hidden_dim": unfolder_hidden_dim,
    }


def load_frozen_phase0_v4_teacher(
    ckpt_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Resolves a Phase 0 v4 checkpoint, discovers its exact architecture from
    `manifold_stats.pt` -> `training_args.json` -> state-dict shapes -> defaults,
    instantiates & loads `partitioner`, `fuser`, `god_encoder_v4`, `god_unfolder_v4`,
    and optional `next_clause_head`, moves every module to `.float().to(device).eval()`,
    and permanently freezes every parameter (`requires_grad_(False)`).
    """
    resolved_dir = resolve_phase0_v4_teacher_checkpoint(ckpt_dir)
    if not _has_valid_phase0_v4_teacher_files(resolved_dir):
        raise FileNotFoundError(
            f"Valid Phase 0 v4 teacher checkpoint (`sense_fuser.pt`, `god_encoder_v4.pt`, "
            f"`god_unfolder_v4.pt`) not found at: {ckpt_dir}"
        )

    ms_meta: Dict[str, Any] = {}
    ms_path = os.path.join(resolved_dir, "manifold_stats.pt")
    if os.path.isfile(ms_path) and os.path.getsize(ms_path) > 0:
        loaded_ms = _torch_load_compat(ms_path, map_location="cpu")
        if isinstance(loaded_ms, dict):
            ms_meta = loaded_ms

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
        inferred = _infer_phase0_v4_arch_from_state_dicts(resolved_dir)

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
    num_pos_freqs = int(_pick("num_pos_freqs", 8))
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
    god_encoder_v4 = HierarchicalGodEncoderV4CUDA(
        d_model=d_model,
        z_dim=z_dim,
        num_l1_buckets=num_l1_buckets,
        num_l2_subbuckets=num_l2_subbuckets,
        sketch_dim=sketch_dim,
        slot_code_dim=slot_code_dim,
        sphere_scale=sphere_scale,
        num_pos_freqs=num_pos_freqs,
    )
    god_unfolder_v4 = HierarchicalGodUnfolderV4CUDA(
        z_dim=z_dim,
        num_l1_buckets=num_l1_buckets,
        num_l2_subbuckets=num_l2_subbuckets,
        sketch_dim=sketch_dim,
        hidden_dim=unfolder_hidden_dim,
        unmix_steps=unmix_steps,
    )

    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None
    nh_path = os.path.join(resolved_dir, "next_clause_head.pt")
    if os.path.isfile(nh_path) and os.path.getsize(nh_path) > 0:
        nh_sd = _torch_load_compat(nh_path, map_location="cpu")
        use_norm = isinstance(nh_sd, dict) and ("norm.weight" in nh_sd)
        next_clause_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim, use_norm=use_norm)

    restored = load_phase0_v4_checkpoint(
        ckpt_dir=resolved_dir,
        fuser=fuser,
        god_encoder_v4=god_encoder_v4,
        god_unfolder_v4=god_unfolder_v4,
        muvera_partitioner=partitioner,
        recon_heads=None,
        next_clause_head=next_clause_head,
        device=torch.device("cpu"),
    )

    modules_to_freeze: List[torch.nn.Module] = [
        partitioner,
        fuser,
        god_encoder_v4,
        god_unfolder_v4,
    ]
    if next_clause_head is not None:
        modules_to_freeze.append(next_clause_head)

    for idx, mod in enumerate(modules_to_freeze):
        mod = mod.float().to(device).eval()
        for param in mod.parameters():
            param.requires_grad_(False)
        modules_to_freeze[idx] = mod

    partitioner, fuser, god_encoder_v4, god_unfolder_v4 = modules_to_freeze[:4]  # type: ignore[assignment]
    if next_clause_head is not None:
        next_clause_head = modules_to_freeze[4]  # type: ignore[assignment]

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
            "num_pos_freqs": num_pos_freqs,
        },
        "partitioner": partitioner,
        "fuser": fuser,
        "god_encoder_v4": god_encoder_v4,
        "god_unfolder_v4": god_unfolder_v4,
        "next_clause_head": next_clause_head,
    }


# ==============================================================================
# 2. Dual-Mode Dataloader & Teacher Target Preparation
# ==============================================================================


def _build_batch_contiguous_pairs(
    dataloader: Any, batch_size: int, device: torch.device
) -> Optional[torch.Tensor]:
    g_idx = getattr(dataloader, "last_batch_global_indices", None)
    if g_idx is None:
        return None
    if len(g_idx) != batch_size or batch_size < 2:
        return torch.empty((0, 2), dtype=torch.long, device=device)

    pos_map = {int(g): idx for idx, g in enumerate(g_idx)}
    pairs: List[List[int]] = []
    for i, g in enumerate(g_idx):
        nxt_pos = pos_map.get(int(g) + 1)
        if nxt_pos is not None and nxt_pos != i:
            pairs.append([i, nxt_pos])
    if not pairs:
        return torch.empty((0, 2), dtype=torch.long, device=device)
    return torch.tensor(pairs, dtype=torch.long, device=device)


def build_phase1_v3_dataloader(
    args: argparse.Namespace,
    tokenizer: Any,
    ds_config: Optional[dict] = None,
) -> Tuple[Any, Optional[int]]:
    """
    Constructs the Phase 1 v3 dual-mode dataloader (ALWAYS tokenized with Parquet text):
      - `online`: strips `"sonar"` and `muvera_route` (loads 5 base teacher `.npz` routes +
        Parquet text + `CharTokenizer`), returns `(loader, None)`.
      - `offline`: requires `muvera_route` (loads 7 `.npz` routes: 6 teachers + `sonar_muvera`
        + Parquet text + `CharTokenizer`), returns `(loader, muvera_route_idx)`.
    Attaches `attach_chunk_download_router` and honors `--download_only_prefetch` / `--no-prefetch`.
    """
    ds_config = ds_config or {}
    sonar_mode = getattr(args, "sonar_mode", "online")
    muvera_route = str(ds_config.get("muvera_route", "sonar_muvera"))

    config_base_dir = (
        os.path.dirname(os.path.abspath(args.config_file))
        if getattr(args, "config_file", None)
        else os.getcwd()
    )
    raw_parquet = getattr(args, "parquet_path", None)
    if isinstance(raw_parquet, str):
        raw_parquet = raw_parquet.strip() or None
    parquet_path = raw_parquet or ds_config.get(
        "parquet_path", "data/Basic_ZH/chunked_mixed_omni.parquet"
    )
    parquet_path = resolve_path_maybe_relative(parquet_path, config_base_dir)
    parquet_path = resolve_or_fetch_parquet_path(parquet_path, args, ds_config)

    has_chunked_conf = bool(ds_config.get("base_models") and ds_config.get("chunk_name_patterns"))
    raw_data_source = getattr(args, "data_source", None) or ds_config.get("default_source", "ms")
    data_source = _normalize_data_source(raw_data_source)
    gdrive_dir = getattr(args, "gdrive_dir", None) or ds_config.get(
        "gdrive_dir", "/content/drive/MyDrive/hollyshit/embs"
    )
    download_cache_dir = getattr(args, "download_cache_dir", None) or args.data_dir

    muvera_route_idx: Optional[int] = None

    if has_chunked_conf:
        models = list(ds_config["base_models"])
        chunk_patterns = dict(ds_config["chunk_name_patterns"])

        if sonar_mode == "online":
            models = [m for m in models if m not in ("sonar", muvera_route)]
        else:
            if muvera_route not in models:
                raise ValueError(
                    f"Offline mode requires muvera_route={muvera_route!r} in config base_models, "
                    f"got {models}"
                )
            muvera_route_idx = models.index(muvera_route)

        raw_hf_arg = getattr(args, "hf_repo_id", None)
        hf_repo_id = (
            raw_hf_arg if raw_hf_arg is not None else ds_config.get("huggingface_repo_id")
        )
        if isinstance(hf_repo_id, str):
            hf_repo_id = hf_repo_id.strip() or None

        raw_ms_arg = getattr(args, "ms_repo_id", None)
        ms_repo_id = (
            raw_ms_arg if raw_ms_arg is not None else ds_config.get("modelscope_repo_id")
        )
        if isinstance(ms_repo_id, str):
            ms_repo_id = ms_repo_id.strip() or None

        print(
            f"[Data] Phase 1 v3 ({sonar_mode}) Phase1_ChunkedNpzDataLoader: "
            f"routes={models}, source={data_source}, pair_shuffle=True"
        )
        loader: Any = Phase1_ChunkedNpzDataLoader(
            parquet_path=parquet_path,
            models=models,
            chunk_patterns=chunk_patterns,
            tokenizer=tokenizer,
            ms_repo_id=ms_repo_id,
            chunk_size=args.chunk_size,
            local_npz_dir=args.data_dir,
            cache_dir=download_cache_dir,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            shuffle=True,
            lazy_start=True,
            backend="torch",
            embedding_only=False,
            hf_repo_id=hf_repo_id,
            data_source=data_source,
            gdrive_dir=gdrive_dir,
            pair_shuffle=True,
        )
    else:
        emb_paths = getattr(args, "emb_paths", None) or ds_config.get("emb_paths")
        if not emb_paths:
            emb_paths = sorted(glob.glob(os.path.join(args.emb_dir, "*embeddings*.npy")))
        if not emb_paths:
            raise FileNotFoundError(
                "No teacher embedding files found; provide --config_file or --emb_paths."
            )
        if sonar_mode == "offline":
            muvera_route_idx = len(emb_paths) - 1
        print(
            f"[Data] Phase 1 v3 ({sonar_mode}) Phase1_MultiEmbDataLoader: "
            f"{len(emb_paths)} routes, parquet={parquet_path}"
        )
        loader = Phase1_MultiEmbDataLoader(
            parquet_path=parquet_path,
            emb_paths=emb_paths,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            backend="torch",
            embedding_only=False,
        )

    if sonar_mode == "online":
        text_chunks = getattr(loader, "text_chunks", None)
        if not text_chunks or len(text_chunks) == 0:
            if hasattr(loader, "close"):
                loader.close()
            raise RuntimeError(
                f"[Phase 1 v3] --sonar_mode online requires non-empty `text_chunks` from Parquet "
                f"(parquet_path={parquet_path!r}). Verify the parquet file exists and contains a 'chunks' column."
            )

    loader = attach_chunk_download_router(loader, args.data_dir, download_cache_dir)
    if getattr(args, "download_only_prefetch", False):
        loader = enable_download_only_prefetch(loader)
    elif not getattr(args, "prefetch", True):
        loader = disable_chunk_prefetch(loader)

    return loader, muvera_route_idx


def prepare_phase1_v3_teacher_targets(
    batch_embs: Sequence[torch.Tensor],
    dataloader: Any,
    sonar_mode: str,
    teacher_bundle: Dict[str, Any],
    device: torch.device,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA] = None,
    muvera_route_idx: Optional[int] = None,
    sonar_batch_size: int = 128,
    batch_texts: Optional[Sequence[str]] = None,
) -> Tuple[torch.Tensor, MuveraBucketTargets, List[torch.Tensor]]:
    """
    Produces frozen Phase 0 v4 supervision targets `(z_god_teacher, bucket_targets, teacher_embs_6)`:
      - `online`: encodes `batch_texts` via `encode_sonar_and_muvera_microbatched`, appends
        `e_sonar.float()` as 6th teacher.
      - `offline`: unpacks `batch_embs[muvera_route_idx]` via `partitioner.unpack_from_2d`
        and drops that packed route, leaving 6 teachers.
    Runs frozen `god_encoder_v4(fuser(teacher_embs_6), bucket_targets=bucket_targets)` under
    `torch.no_grad()` in FP32 and clears any `is_inference()` tensors (`#082`).
    """
    partitioner: FixedMuveraSimHashPartitionerCUDA = teacher_bundle["partitioner"]
    fuser: SensoryFuserCUDA = teacher_bundle["fuser"]
    god_encoder_v4: HierarchicalGodEncoderV4CUDA = teacher_bundle["god_encoder_v4"]

    if sonar_mode == "online":
        if sonar_teacher is None:
            raise RuntimeError("sonar_teacher is required in --sonar_mode online")
        if batch_texts is None:
            batch_indices = getattr(dataloader, "last_batch_global_indices", None)
            if batch_indices is None:
                raise RuntimeError("dataloader.last_batch_global_indices is missing in online mode")
            text_chunks = getattr(dataloader, "text_chunks", None)
            if not text_chunks:
                raise RuntimeError("dataloader.text_chunks is empty in online mode")
            batch_texts = [text_chunks[int(idx)] for idx in batch_indices]

        e_sonar, bucket_targets = encode_sonar_and_muvera_microbatched(
            batch_texts,
            sonar_teacher=sonar_teacher,
            partitioner=partitioner,
            device=device,
            sonar_batch_size=sonar_batch_size,
        )
        teacher_embs_6 = [emb.to(device, non_blocking=True).float() for emb in batch_embs] + [
            e_sonar.float()
        ]
    else:
        if muvera_route_idx is None:
            raise RuntimeError("muvera_route_idx is required in --sonar_mode offline")
        packed_2d = batch_embs[muvera_route_idx].to(device, non_blocking=True)
        bucket_targets = partitioner.unpack_from_2d(packed_2d)
        teacher_embs_6 = [
            emb.to(device, non_blocking=True).float()
            for idx, emb in enumerate(batch_embs)
            if idx != muvera_route_idx
        ]

    expected_n = len(fuser.emb_dims)
    if len(teacher_embs_6) != expected_n:
        raise ValueError(
            f"Teacher route mismatch: frozen Phase 0 v4 fuser expects {expected_n} routes "
            f"(emb_dims={fuser.emb_dims}), got {len(teacher_embs_6)}"
        )

    ctx = (
        torch.autocast(device_type=device.type, enabled=False)
        if device.type in ("cuda", "cpu", "mps", "xpu")
        else nullcontext()
    )
    with torch.no_grad(), ctx:
        f_fused = fuser(teacher_embs_6)
        z_god_teacher = god_encoder_v4(f_fused, bucket_targets=bucket_targets).float()

    if z_god_teacher.is_inference():
        z_god_teacher = z_god_teacher.clone()
    teacher_embs_6 = [e.clone() if e.is_inference() else e for e in teacher_embs_6]
    bucket_targets = MuveraBucketTargets(
        alpha_l1=bucket_targets.alpha_l1.clone()
        if bucket_targets.alpha_l1.is_inference()
        else bucket_targets.alpha_l1,
        c_l1=bucket_targets.c_l1.clone()
        if bucket_targets.c_l1.is_inference()
        else bucket_targets.c_l1,
        pos_l1=bucket_targets.pos_l1.clone()
        if bucket_targets.pos_l1.is_inference()
        else bucket_targets.pos_l1,
        beta_l2=bucket_targets.beta_l2.clone()
        if bucket_targets.beta_l2.is_inference()
        else bucket_targets.beta_l2,
        u_l2=bucket_targets.u_l2.clone()
        if bucket_targets.u_l2.is_inference()
        else bucket_targets.u_l2,
        pos_l2=bucket_targets.pos_l2.clone()
        if bucket_targets.pos_l2.is_inference()
        else bucket_targets.pos_l2,
    )

    return z_god_teacher, bucket_targets, teacher_embs_6


# ==============================================================================
# 3. Checkpoint Lifecycle (Save / Load / Auto-Resume / Rolling Prune)
# ==============================================================================


def expected_checkpoint_dir(
    out_dir: str,
    prefix: str,
    step: int,
    is_emergency: bool = False,
) -> str:
    base_name = "latest_emergency" if is_emergency else f"step_{step}"
    folder_name = f"{prefix}_{base_name}" if prefix else base_name
    return os.path.join(out_dir, folder_name)


def _is_valid_phase1_v3_ckpt_dir(ckpt_dir: str) -> Tuple[bool, Optional[int]]:
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return False, None

    student_files = (
        "phase1_v3_charencoder.safetensors",
        "phase1_charencoder.safetensors",
        "student.safetensors",
        "student.pt",
    )
    has_student = any(
        os.path.isfile(os.path.join(ckpt_dir, fn))
        and os.path.getsize(os.path.join(ckpt_dir, fn)) > 0
        for fn in student_files
    )
    if not has_student:
        return False, None

    stats_path = os.path.join(ckpt_dir, "char_subspace_stats.pt")
    if not os.path.isfile(stats_path) or os.path.getsize(stats_path) <= 0:
        return False, None

    dl_path = os.path.join(ckpt_dir, "dataloader.json")
    if os.path.isfile(dl_path) and os.path.getsize(dl_path) > 0:
        try:
            with open(dl_path, "r", encoding="utf-8") as f:
                dl_meta = json.load(f)
            if isinstance(dl_meta, dict) and dl_meta.get("global_step") is not None:
                return True, int(dl_meta["global_step"])
        except (OSError, ValueError, TypeError):
            pass

    try:
        st_meta = _torch_load_compat(stats_path, map_location="cpu")
    except Exception:
        return False, None
    if isinstance(st_meta, dict) and st_meta.get("global_step") is not None:
        try:
            return True, int(st_meta["global_step"])
        except (ValueError, TypeError):
            pass

    m = re.search(r"(?:^|_)step_(\d+)$", os.path.basename(os.path.normpath(ckpt_dir)))
    return True, (int(m.group(1)) if m else 0)


def resolve_latest_phase1_v3_checkpoint(out_dir: str, prefix: str) -> Optional[str]:
    if not out_dir or not os.path.isdir(out_dir):
        return None

    step_re = re.compile(
        rf"^{re.escape(prefix)}_step_(\d+)$" if prefix else r"^step_(\d+)$"
    )
    emerg_name = f"{prefix}_latest_emergency" if prefix else "latest_emergency"

    candidates: List[Tuple[int, int, str]] = []
    for entry in os.listdir(out_dir):
        is_emerg = entry == emerg_name
        is_step = bool(step_re.match(entry))
        if not (is_emerg or is_step):
            continue
        cand_path = os.path.join(out_dir, entry)
        ok, step_val = _is_valid_phase1_v3_ckpt_dir(cand_path)
        if not ok or step_val is None:
            continue
        non_emerg_rank = 0 if is_emerg else 1
        candidates.append((step_val, non_emerg_rank, cand_path))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][2]


def prune_old_phase1_v3_checkpoints(out_dir: str, prefix: str, keep_last: int) -> List[str]:
    removed: List[str] = []
    if keep_last <= 0 or not out_dir or not os.path.isdir(out_dir):
        return removed

    step_re = re.compile(
        rf"^{re.escape(prefix)}_step_(\d+)$" if prefix else r"^step_(\d+)$"
    )
    emerg_name = f"{prefix}_latest_emergency" if prefix else "latest_emergency"

    valid_steps: List[Tuple[int, str]] = []
    for entry in os.listdir(out_dir):
        if not step_re.match(entry):
            continue
        cand_path = os.path.join(out_dir, entry)
        ok, step_val = _is_valid_phase1_v3_ckpt_dir(cand_path)
        if not ok or step_val is None:
            continue
        valid_steps.append((step_val, cand_path))

    valid_steps.sort(key=lambda item: (item[0], item[1]))
    if len(valid_steps) > keep_last:
        for _old_step, old_path in valid_steps[:-keep_last]:
            shutil.rmtree(old_path, ignore_errors=True)
            removed.append(old_path)

    if valid_steps:
        newest_regular_step = valid_steps[-1][0]
        emerg_path = os.path.join(out_dir, emerg_name)
        if os.path.isdir(emerg_path):
            ok_emerg, emerg_step = _is_valid_phase1_v3_ckpt_dir(emerg_path)
            if (not ok_emerg) or (emerg_step is not None and emerg_step <= newest_regular_step):
                shutil.rmtree(emerg_path, ignore_errors=True)
                removed.append(emerg_path)

    return removed


def save_phase1_v3_checkpoint(
    out_dir: str,
    prefix: str,
    step: int,
    student: HolographicCharEncoderV3CUDA,
    char_anchor_head: Optional[CharSubspaceAnchorHeadCUDA] = None,
    optimizer: Optional[optim.Optimizer] = None,
    dataloader: Any = None,
    args: Optional[argparse.Namespace] = None,
    teacher_ckpt: Optional[str] = None,
    health_metrics: Optional[Dict[str, float]] = None,
    is_emergency: bool = False,
) -> str:
    assert_colab_drive_mounted(out_dir)
    ckpt_dir = expected_checkpoint_dir(out_dir, prefix, step, is_emergency=is_emergency)
    assert_colab_drive_mounted(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    student_cpu_state = {
        k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()
    }
    save_safetensors_file(
        student_cpu_state, os.path.join(ckpt_dir, "phase1_v3_charencoder.safetensors")
    )
    save_safetensors_file(
        student_cpu_state, os.path.join(ckpt_dir, "phase1_charencoder.safetensors")
    )
    save_safetensors_file(
        student_cpu_state, os.path.join(ckpt_dir, "student.safetensors")
    )
    torch.save(student_cpu_state, os.path.join(ckpt_dir, "student.pt"))

    if char_anchor_head is not None:
        torch.save(
            {k: v.detach().cpu().contiguous() for k, v in char_anchor_head.state_dict().items()},
            os.path.join(ckpt_dir, "char_anchor_head.pt"),
        )
    if optimizer is not None:
        torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))

    if dataloader is not None and hasattr(dataloader, "state_dict"):
        dl_state = dict(dataloader.state_dict())
        dl_state["global_step"] = int(step)
        with open(os.path.join(ckpt_dir, "dataloader.json"), "w", encoding="utf-8") as f:
            json.dump(dl_state, f)

    if args is not None:
        with open(os.path.join(ckpt_dir, "training_args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4, ensure_ascii=False, default=str)

    w_sub = student.char_subspace_proj.weight.detach().cpu().contiguous()
    stats_payload = {
        "version": 3,
        "arch_config": student.get_config(),
        "char_subspace_proj": w_sub,
        "subspace_proj": w_sub.t().contiguous(),
        "char_token_mean": student.char_token_mean.detach().cpu().contiguous(),
        "d_sub": int(student.d_sub),
        "d_model": int(student.d_model),
        "z_dim": int(student.z_dim),
        "pad_token_id": int(student.pad_token_id),
        "global_step": int(step),
        "teacher_ckpt": teacher_ckpt or (getattr(args, "teacher_ckpt", None) if args is not None else None),
        "health_metrics": dict(health_metrics) if health_metrics else {},
    }
    torch.save(stats_payload, os.path.join(ckpt_dir, "char_subspace_stats.pt"))
    return ckpt_dir


def load_phase1_v3_checkpoint(
    ckpt_dir: str,
    student: HolographicCharEncoderV3CUDA,
    char_anchor_head: Optional[CharSubspaceAnchorHeadCUDA] = None,
    optimizer: Optional[optim.Optimizer] = None,
    dataloader: Any = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    map_loc = device if device is not None else "cpu"

    stu_pt = os.path.join(ckpt_dir, "student.pt")
    stu_v3_st = os.path.join(ckpt_dir, "phase1_v3_charencoder.safetensors")
    stu_p1_st = os.path.join(ckpt_dir, "phase1_charencoder.safetensors")
    stu_st = os.path.join(ckpt_dir, "student.safetensors")
    if os.path.isfile(stu_pt):
        student.load_state_dict(_torch_load_compat(stu_pt, map_location=map_loc), strict=True)
    elif os.path.isfile(stu_v3_st):
        student.load_state_dict(load_safetensors_file(stu_v3_st), strict=True)
    elif os.path.isfile(stu_p1_st):
        student.load_state_dict(load_safetensors_file(stu_p1_st), strict=True)
    elif os.path.isfile(stu_st):
        load_mlx_safetensors_into_torch(student, stu_st)
    else:
        raise FileNotFoundError(f"No Phase 1 v3 student weight file found under: {ckpt_dir}")

    ca_path = os.path.join(ckpt_dir, "char_anchor_head.pt")
    if char_anchor_head is not None and os.path.isfile(ca_path):
        char_anchor_head.load_state_dict(_torch_load_compat(ca_path, map_location=map_loc))

    opt_path = os.path.join(ckpt_dir, "optimizer.pt")
    if optimizer is not None and os.path.isfile(opt_path):
        optimizer.load_state_dict(_torch_load_compat(opt_path, map_location=map_loc))

    global_step = 0
    dl_path = os.path.join(ckpt_dir, "dataloader.json")
    if os.path.isfile(dl_path):
        with open(dl_path, "r", encoding="utf-8") as f:
            dl_state = json.load(f)
        if dataloader is not None and hasattr(dataloader, "load_state_dict"):
            dataloader.load_state_dict(dl_state)
        if isinstance(dl_state, dict) and dl_state.get("global_step") is not None:
            global_step = int(dl_state["global_step"])

    last_health: Dict[str, float] = {}
    arch_config: Dict[str, Any] = {}
    stats_path = os.path.join(ckpt_dir, "char_subspace_stats.pt")
    if os.path.isfile(stats_path):
        st_meta = _torch_load_compat(stats_path, map_location="cpu")
        if isinstance(st_meta, dict):
            if isinstance(st_meta.get("health_metrics"), dict):
                last_health = {k: float(v) for k, v in st_meta["health_metrics"].items()}
            if isinstance(st_meta.get("arch_config"), dict):
                arch_config = dict(st_meta["arch_config"])
            if global_step == 0 and st_meta.get("global_step") is not None:
                global_step = int(st_meta["global_step"])

    return {
        "global_step": global_step,
        "health_metrics": last_health,
        "arch_config": arch_config,
    }


# ==============================================================================
# 4. CLI Argument Parser & Main Training Loop
# ==============================================================================


def get_phase1_v3_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 1 v3: Holographic Dual-Head Masked Character Encoder Distillation "
            "(Aligned to Frozen Phase 0 v4 Teacher + Zero-Skip HierarchicalGodUnfolderV4CUDA)"
        )
    )
    parser.add_argument(
        "--teacher_ckpt",
        "--p0_ckpt",
        dest="teacher_ckpt",
        type=str,
        default="checkpoints/p0_v4",
        help="Frozen Phase 0 v4 checkpoint directory or parent directory (alias: --p0_ckpt)",
    )
    parser.add_argument(
        "--sync_teacher_best",
        action="store_true",
        default=False,
        help="Refresh p0_v4_muvera_sonar_best if a newer step_* checkpoint exists under --teacher_ckpt",
    )

    # SONAR 6th teacher / MUVERA mode
    parser.add_argument(
        "--sonar_mode",
        type=str,
        default="online",
        choices=["online", "offline"],
    )
    parser.add_argument(
        "--sonar_model",
        type=str,
        default="cointegrated/SONAR_200_text_encoder",
    )
    parser.add_argument("--sonar_lang", type=str, default="zho_Hans")
    parser.add_argument(
        "--sonar_dtype",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
    )
    parser.add_argument("--sonar_local_files_only", action="store_true")
    parser.add_argument("--sonar_batch_size", type=int, default=128)

    # Optimization & schedule
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=2500)
    parser.add_argument("--total_steps", type=int, default=0)
    parser.add_argument("--max_seq_len", type=int, default=256)

    # Logging & checkpointing
    parser.add_argument("--save_steps", type=int, default=2000)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--log_steps", type=int, default=20)
    parser.add_argument("--out_dir", type=str, default="checkpoints/p1_v3")
    parser.add_argument("--ckpt_prefix", type=str, default="charencoder_pt_v3")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument(
        "--auto_resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--keep_last_ckpts", type=int, default=3)
    parser.add_argument("--hf_ckpt_repo", type=str, default=None)

    # Data routing
    parser.add_argument("--config_file", type=str, default=None)
    parser.add_argument(
        "--data_source",
        type=str,
        default="ms",
        choices=["ms", "gdrive", "hf", "local", "modelscope", "huggingface"],
    )
    parser.add_argument(
        "--gdrive_dir",
        type=str,
        default="/content/drive/MyDrive/hollyshit/embs",
    )
    parser.add_argument("--hf_repo_id", type=str, default=None)
    parser.add_argument("--ms_repo_id", type=str, default=None)
    parser.add_argument("--emb_paths", nargs="*", default=None)
    parser.add_argument("--emb_dir", type=str, default="data/Basic_ZH/embs/hy-tmp")
    parser.add_argument("--parquet_path", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./embs")
    parser.add_argument("--download_cache_dir", type=str, default=None)
    parser.add_argument("--chunk_size", type=int, default=500000)
    parser.add_argument(
        "--strict_route_check",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--prefetch",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--download_only_prefetch", action="store_true")

    # Student architecture
    parser.add_argument("--student_d_model", type=int, default=1024)
    parser.add_argument("--student_n_heads", type=int, default=8)
    parser.add_argument("--student_n_layers", type=int, default=6)
    parser.add_argument("--student_d_sub", type=int, default=32)
    parser.add_argument("--num_slots", type=int, default=32)
    parser.add_argument("--slot_code_dim", type=int, default=64)
    parser.add_argument("--num_pos_freqs", type=int, default=8)
    parser.add_argument("--slot_attn_heads", type=int, default=4)
    parser.add_argument(
        "--sphere_scale",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--anchor_chunk_tokens", type=int, default=4096)

    # Loss weights
    parser.add_argument("--w_distill", type=float, default=2.5)
    parser.add_argument("--w_rel", type=float, default=2.0)
    parser.add_argument("--w_unfold_l1", type=float, default=1.5)
    parser.add_argument("--w_unfold_l2", type=float, default=2.0)
    parser.add_argument("--w_unfold_pos", type=float, default=4.0)
    parser.add_argument("--w_next", type=float, default=0.5)
    parser.add_argument("--w_char_iso", type=float, default=2.0)
    parser.add_argument("--w_char_id", type=float, default=1.0)
    parser.add_argument("--sonar_rel_boost", type=float, default=1.5)
    parser.add_argument("--ema_momentum", type=float, default=0.05)
    parser.add_argument(
        "--use_frozen_next_head",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Precision & memory
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
    )
    parser.add_argument(
        "--grad_checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def run_phase1_v3_training(
    args: argparse.Namespace,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA] = None,
    teacher_bundle: Optional[Dict[str, Any]] = None,
    dataloader_override: Any = None,
    tokenizer_override: Any = None,
) -> Dict[str, Any]:
    args.hf_ckpt_repo = (getattr(args, "hf_ckpt_repo", None) or "").strip() or None
    if dataloader_override is None and not getattr(args, "config_file", None) and not getattr(args, "emb_paths", None):
        if args.sonar_mode == "online":
            args.config_file = "dataset_config.json"
        else:
            args.config_file = (
                "configs/dataset_phase0_v4.json"
                if os.path.exists("configs/dataset_phase0_v4.json")
                or not os.path.exists("dataset_config_v4.json")
                else "dataset_config_v4.json"
            )

    # Hard Drive mount guard at second 0
    assert_colab_drive_mounted(args.out_dir)
    if _normalize_data_source(getattr(args, "data_source", "ms")) == "gdrive":
        assert_colab_drive_mounted(args.gdrive_dir)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("\n🔥 [Hardware] CUDA detected. Booting Phase 1 v3 Holographic Distillation Engine...")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("\n🍏 [Hardware] Apple Silicon MPS detected. Booting Phase 1 v3 Engine...")
    else:
        device = torch.device("cpu")
        print("\n🐢 [Hardware] CPU detected. Booting Phase 1 v3 Engine...")

    if args.download_cache_dir is None:
        args.download_cache_dir = args.data_dir

    # 1. Resolve & load frozen Phase 0 v4 Teacher + Zero-Skip Unfolder
    if teacher_bundle is None:
        if getattr(args, "sync_teacher_best", False):
            resolved_teacher_dir = sync_phase0_v4_best_if_newer(args.teacher_ckpt)
        else:
            resolved_teacher_dir = resolve_phase0_v4_teacher_checkpoint(args.teacher_ckpt)
        teacher_bundle = load_frozen_phase0_v4_teacher(resolved_teacher_dir, device=device)
    else:
        resolved_teacher_dir = teacher_bundle.get("ckpt_dir", args.teacher_ckpt)
        for mod_key in ("partitioner", "fuser", "god_encoder_v4", "god_unfolder_v4", "next_clause_head"):
            mod = teacher_bundle.get(mod_key)
            if mod is not None:
                mod = mod.float().to(device).eval()
                for p in mod.parameters():
                    p.requires_grad_(False)
                teacher_bundle[mod_key] = mod

    teacher_arch = teacher_bundle["arch"]
    z_dim = int(teacher_arch["z_dim"])
    frozen_god_unfolder: HierarchicalGodUnfolderV4CUDA = teacher_bundle["god_unfolder_v4"]
    frozen_next_clause_head = (
        teacher_bundle.get("next_clause_head")
        if getattr(args, "use_frozen_next_head", True)
        else None
    )
    print(
        f"[Teacher] Frozen Phase 0 v4 loaded: ckpt={resolved_teacher_dir} | "
        f"step={teacher_bundle.get('global_step', 0)} | emb_dims={teacher_arch['emb_dims']} -> "
        f"z_dim={z_dim} | next_head={'ENABLED' if frozen_next_clause_head is not None else 'DISABLED'}"
    )

    # 2. Tokenizer & optional online SONAR 6th teacher
    tokenizer = tokenizer_override if tokenizer_override is not None else CharTokenizer()
    vocab_size = int(getattr(tokenizer, "vocab_size", 8000))
    pad_token_id = int(getattr(tokenizer, "pad_token_id", 256))

    if args.sonar_mode == "online":
        if sonar_teacher is None:
            sonar_dtype = _resolve_sonar_torch_dtype(args.sonar_dtype, device)
            sonar_teacher = FrozenSonarOnlineTeacherCUDA(
                model_name_or_path=args.sonar_model,
                src_lang=args.sonar_lang,
                max_seq_len=args.max_seq_len,
                dtype=sonar_dtype,
                local_files_only=args.sonar_local_files_only,
            ).to(device)
        else:
            sonar_teacher = sonar_teacher.to(device)
        sonar_teacher.eval()
        for p in sonar_teacher.parameters():
            p.requires_grad_(False)

    # 3. Dataloader
    if dataloader_override is not None:
        dataloader = dataloader_override
        muvera_route_idx = getattr(dataloader, "muvera_route_idx", None)
    else:
        ds_config = load_optional_config(args.config_file) if args.config_file else {}
        dataloader, muvera_route_idx = build_phase1_v3_dataloader(
            args, tokenizer=tokenizer, ds_config=ds_config
        )

    if args.total_steps > 0:
        eff_total_steps = int(args.total_steps)
    elif args.max_steps > 0:
        eff_total_steps = int(args.max_steps)
    else:
        eff_total_steps = max(
            1,
            int(math.ceil(max(getattr(dataloader, "total_samples", 0), 1) / float(args.batch_size)))
            * args.epochs,
        )

    # 4. Instantiate Phase 1 v3 Student + 32-D Character Anchor Head
    student = HolographicCharEncoderV3CUDA(
        vocab_size=vocab_size,
        d_model=args.student_d_model,
        n_heads=args.student_n_heads,
        n_layers=args.student_n_layers,
        max_seq_len=args.max_seq_len,
        z_dim=z_dim,
        d_sub=args.student_d_sub,
        pad_token_id=pad_token_id,
        num_slots=args.num_slots,
        slot_code_dim=args.slot_code_dim,
        num_pos_freqs=args.num_pos_freqs,
        slot_attn_heads=args.slot_attn_heads,
        sphere_scale=args.sphere_scale,
    ).to(device)
    student.set_gradient_checkpointing(bool(args.grad_checkpoint))

    char_anchor_head = CharSubspaceAnchorHeadCUDA(
        d_sub=args.student_d_sub,
        vocab_size=vocab_size,
        chunk_tokens=args.anchor_chunk_tokens,
    ).to(device)

    trainable_params = list(student.parameters()) + list(char_anchor_head.parameters())
    optimizer = optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if device.type == "cuda" and args.mixed_precision != "fp32":
        bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        if args.mixed_precision == "bf16" or (args.mixed_precision == "auto" and bf16_ok):
            use_amp = True
            amp_dtype = torch.bfloat16
            use_scaler = False
            print("⚡ [AMP] Using CUDA bfloat16 mixed precision (overflow-free, GradScaler disabled).")
        else:
            use_amp = True
            amp_dtype = torch.float16
            use_scaler = True
            print("⚡ [AMP] Using CUDA float16 mixed precision (GradScaler enabled).")
    else:
        use_amp = False
        amp_dtype = torch.float32
        use_scaler = False
        print(f"⚡ [AMP] Using full float32 precision on {device.type}.")

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    loss_weights = Phase1V3LossWeights(
        w_distill=args.w_distill,
        w_rel=args.w_rel,
        w_unfold_l1=args.w_unfold_l1,
        w_unfold_l2=args.w_unfold_l2,
        w_unfold_pos=args.w_unfold_pos,
        w_next=args.w_next,
        w_char_iso=args.w_char_iso,
        w_char_id=args.w_char_id,
        sonar_rel_boost=args.sonar_rel_boost,
        ema_momentum=args.ema_momentum,
    )

    global_step = 0
    last_health: Dict[str, float] = {}
    last_metrics: Dict[str, float] = {}
    final_dir: Optional[str] = None

    resume_dir = args.resume_from
    if not resume_dir and args.auto_resume:
        resume_dir = resolve_latest_phase1_v3_checkpoint(args.out_dir, args.ckpt_prefix)
        if resume_dir:
            print(f"[Auto-Resume] Found latest valid Phase 1 v3 checkpoint: {resume_dir}")

    if resume_dir and os.path.isdir(resume_dir):
        args.resume_from = resume_dir
        print(f"[Resume] Loading Phase 1 v3 state from {resume_dir}...")
        restored = load_phase1_v3_checkpoint(
            ckpt_dir=resume_dir,
            student=student,
            char_anchor_head=char_anchor_head,
            optimizer=optimizer,
            dataloader=dataloader,
            device=device,
        )
        global_step = int(restored["global_step"])
        last_health = dict(restored["health_metrics"])

    print(
        f"\n🚀 Phase 1 v3 Holographic Dual-Head Engine Ignited! "
        f"Batch={args.batch_size} | Slots={args.num_slots}x{args.slot_code_dim} | "
        f"d_sub={args.student_d_sub} | Peak LR={args.lr} | Total Steps={eff_total_steps}"
    )

    amp_device_type = "cuda" if device.type == "cuda" else "cpu"

    try:
        stop_early = False
        start_epoch = int(getattr(dataloader, "current_epoch", 0))
        for epoch in range(start_epoch, args.epochs):
            if stop_early:
                break
            for token_inputs, batch_embs, attention_mask in dataloader:
                global_step += 1
                lr = cosine_warmup_lr_schedule(
                    global_step, args.lr, args.warmup_steps, eff_total_steps
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                token_inputs = token_inputs.to(device, non_blocking=True)
                attention_mask = (
                    attention_mask.to(device, non_blocking=True)
                    if attention_mask is not None
                    else None
                )
                contig_pairs = _build_batch_contiguous_pairs(
                    dataloader, int(token_inputs.size(0)), device
                )

                z_god_teacher, bucket_targets, teacher_embs_6 = prepare_phase1_v3_teacher_targets(
                    batch_embs=batch_embs,
                    dataloader=dataloader,
                    sonar_mode=args.sonar_mode,
                    teacher_bundle=teacher_bundle,
                    device=device,
                    sonar_teacher=sonar_teacher,
                    muvera_route_idx=muvera_route_idx,
                    sonar_batch_size=getattr(args, "sonar_batch_size", 128),
                )

                optimizer.zero_grad(set_to_none=True)
                student.train()
                char_anchor_head.train()

                with torch.autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp):
                    loss, metrics = compute_phase1_v3_distill_loss(
                        student=student,
                        token_inputs=token_inputs,
                        attention_mask=attention_mask,
                        z_god_teacher=z_god_teacher,
                        bucket_targets=bucket_targets,
                        frozen_god_unfolder=frozen_god_unfolder,
                        teacher_embs=teacher_embs_6,
                        char_anchor_head=char_anchor_head,
                        frozen_next_clause_head=frozen_next_clause_head,
                        contiguous_pairs=contig_pairs,
                        weights=loss_weights,
                        update_ema=True,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                last_metrics = {k: float(v.item()) for k, v in metrics.items()}

                if args.log_steps > 0 and global_step % args.log_steps == 0:
                    print(
                        f"Epoch {epoch + 1} | Step {global_step} | LR {lr:.2e} | "
                        f"Loss {last_metrics['loss_total']:.4f} "
                        f"(Distill {last_metrics['loss_distill']:.3f} [cos={last_metrics['z_god_cos']:.3f}] | "
                        f"Rel {last_metrics['loss_rel']:.3f} | "
                        f"UnfL1 {last_metrics['loss_unfold_l1']:.3f} [acc={last_metrics['l1_gate_acc']:.3f}, cos={last_metrics['l1_active_cos']:.3f}] | "
                        f"UnfL2 {last_metrics['loss_unfold_l2']:.3f} [acc={last_metrics['l2_gate_acc']:.3f}, posMAE={last_metrics['l2_pos_mae']:.3f}] | "
                        f"Next {last_metrics['loss_next']:.3f} | "
                        f"CharIso {last_metrics['loss_char_iso']:.3f} [PC1={last_metrics['subspace_pc1_var_ratio']:.3f}] | "
                        f"CharID {last_metrics['loss_char_id']:.3f} [top1={last_metrics['subspace_char_top1_acc']:.2f}])"
                    )

                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    last_health = evaluate_phase1_v3_health(
                        student=student,
                        token_inputs=token_inputs,
                        attention_mask=attention_mask,
                        z_god_teacher=z_god_teacher,
                        bucket_targets=bucket_targets,
                        frozen_god_unfolder=frozen_god_unfolder,
                        teacher_embs=teacher_embs_6,
                        char_anchor_head=char_anchor_head,
                        frozen_next_clause_head=frozen_next_clause_head,
                        contiguous_pairs=contig_pairs,
                        sonar_rel_boost=args.sonar_rel_boost,
                        tokenizer=tokenizer,
                    )
                    print(
                        f"  🩺 [Phase 1 v3 Health @ Step {global_step}] "
                        f"zCos={last_health['z_god_cos']:.4f} | "
                        f"Spearman={last_health['relational_spearman']:.4f} | "
                        f"L1Acc={last_health['l1_gate_acc']:.3f}/Cos={last_health['l1_active_cos']:.3f} | "
                        f"L2Acc={last_health['l2_gate_acc']:.3f}/PosMAE={last_health['l2_pos_mae']:.4f} | "
                        f"SwapΔPos={last_health.get('role_swap_max_delta_pos', 0.0):.3f} "
                        f"(cos={last_health.get('role_swap_z_cos', 0.0):.3f}, slotScale={last_health.get('slot_fuse_scale', 0.0):.2f}) | "
                        f"PC1={last_health['subspace_pc1_var_ratio']:.4f} | "
                        f"PR={last_health['subspace_participation_ratio']:.1f} | "
                        f"CharTop1={last_health['subspace_char_top1_acc']:.3f}"
                    )

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    saved_dir = save_phase1_v3_checkpoint(
                        out_dir=args.out_dir,
                        prefix=args.ckpt_prefix,
                        step=global_step,
                        student=student,
                        char_anchor_head=char_anchor_head,
                        optimizer=optimizer,
                        dataloader=dataloader,
                        args=args,
                        teacher_ckpt=resolved_teacher_dir,
                        health_metrics=last_health,
                    )
                    print(f"[Checkpoint] Saved Phase 1 v3 artifacts to {saved_dir}")
                    if args.hf_ckpt_repo:
                        mirror_phase1_v3_checkpoint_to_hf_hub(saved_dir, args.hf_ckpt_repo)
                    if args.keep_last_ckpts > 0:
                        pruned = prune_old_phase1_v3_checkpoints(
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

        final_dir = save_phase1_v3_checkpoint(
            out_dir=args.out_dir,
            prefix=args.ckpt_prefix,
            step=global_step,
            student=student,
            char_anchor_head=char_anchor_head,
            optimizer=optimizer,
            dataloader=dataloader,
            args=args,
            teacher_ckpt=resolved_teacher_dir,
            health_metrics=last_health,
        )
        if args.hf_ckpt_repo:
            mirror_phase1_v3_checkpoint_to_hf_hub(final_dir, args.hf_ckpt_repo)
        if args.keep_last_ckpts > 0:
            prune_old_phase1_v3_checkpoints(args.out_dir, args.ckpt_prefix, args.keep_last_ckpts)
        print(f"🎉 Phase 1 v3 Holographic Distillation Complete! Final checkpoint: {final_dir}")

    except KeyboardInterrupt:
        print(f"\n[Interrupt] Saving emergency Phase 1 v3 checkpoint at step {global_step}...")
        emerg_dir = save_phase1_v3_checkpoint(
            out_dir=args.out_dir,
            prefix=args.ckpt_prefix,
            step=global_step,
            student=student,
            char_anchor_head=char_anchor_head,
            optimizer=optimizer,
            dataloader=dataloader,
            args=args,
            teacher_ckpt=resolved_teacher_dir,
            health_metrics=last_health,
            is_emergency=True,
        )
        if args.hf_ckpt_repo:
            mirror_phase1_v3_checkpoint_to_hf_hub(emerg_dir, args.hf_ckpt_repo)
    except Exception as crash_err:
        if global_step > 0:
            print(
                f"\n⚠️ [Crash-Guard] Unexpected error at step {global_step}: {crash_err}\n"
                f"💾 Saving emergency Phase 1 v3 checkpoint before exiting..."
            )
            try:
                emerg_dir = save_phase1_v3_checkpoint(
                    out_dir=args.out_dir,
                    prefix=args.ckpt_prefix,
                    step=global_step,
                    student=student,
                    char_anchor_head=char_anchor_head,
                    optimizer=optimizer,
                    dataloader=dataloader,
                    args=args,
                    teacher_ckpt=resolved_teacher_dir,
                    health_metrics=last_health,
                    is_emergency=True,
                )
                print(f"[Crash-Guard] ✅ Saved emergency checkpoint to {emerg_dir}")
                if args.hf_ckpt_repo:
                    mirror_phase1_v3_checkpoint_to_hf_hub(emerg_dir, args.hf_ckpt_repo)
            except Exception as save_err:
                print(f"[Crash-Guard] ❌ Failed to save emergency checkpoint: {save_err}")
        raise
    finally:
        if hasattr(dataloader, "close"):
            try:
                dataloader.close()
            except Exception:
                pass

    return {
        "global_step": global_step,
        "final_dir": final_dir,
        "last_metrics": last_metrics,
        "last_health": last_health,
        "student": student,
        "char_anchor_head": char_anchor_head,
        "teacher_ckpt": resolved_teacher_dir,
    }


def main() -> None:
    parser = get_phase1_v3_parser()
    args = parser.parse_args()
    run_phase1_v3_training(args)


if __name__ == "__main__":
    main()
