import argparse
import glob
import json
import os
import re
import shutil
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file

# Ensure workspace root is at the front of sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir in sys.path and os.path.exists(os.path.join(script_dir, "model.py")):
    sys.path = [p for p in sys.path if p != script_dir] + [script_dir]

from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import (
    AsymmetricNextClauseHeadCUDA,
    GodEncoderCUDA,
    MultiViewReconstructionHeadsCUDA,
)
from training.data.alignment_dataloader import (
    Phase1_ChunkedNpzDataLoader,
    Phase1_MultiEmbDataLoader,
    is_valid_npz_archive,
    repair_gdrive_chunk_from_remote,
    resolve_gdrive_chunk_file,
    validate_npz_archive,
)
from training.infra.colab_drive_guard import (
    _cleanup_hf_download_metadata,
    _collect_resolved_target_paths,
    _download_hf_dataset_chunk_file,
    _get_hf_token,
    assert_colab_drive_mounted,
    cosine_warmup_lr_schedule,
    is_colab_drive_mounted,
    load_optional_config,
    mirror_checkpoint_to_hf_hub,
    resolve_path_maybe_relative,
)
from training.infra.npz_chunk_router import (
    attach_chunk_download_router,
    disable_chunk_prefetch,
    enable_download_only_prefetch,
    load_npz_features_with_repair,
)
from training.losses.phase0_god_manifold_loss import (
    GodManifoldLossWeights,
    ManifoldFIFOQueue,
    compute_god_manifold_loss,
    evaluate_god_manifold_health,
)


def expected_checkpoint_dir(
    out_dir: str,
    prefix: str,
    step: int,
    is_emergency: bool = False,
) -> str:
    base_name = "latest_emergency" if is_emergency else f"step_{step}"
    folder_name = f"{prefix}_{base_name}" if prefix else base_name
    return os.path.join(out_dir, folder_name)


def _is_valid_phase0_v3_ckpt_dir(ckpt_dir: str) -> Tuple[bool, Optional[int]]:
    """
    Checks whether `ckpt_dir` contains required Phase 0 v3 artifacts (`sense_fuser.pt`,
    `god_encoder.pt`, `dataloader.json`) and returns `(True, global_step)` if valid.
    """
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return False, None
    required_files = ("sense_fuser.pt", "god_encoder.pt", "dataloader.json")
    for fn in required_files:
        if not os.path.isfile(os.path.join(ckpt_dir, fn)):
            return False, None

    dl_path = os.path.join(ckpt_dir, "dataloader.json")
    try:
        with open(dl_path, "r", encoding="utf-8") as f:
            dl_meta = json.load(f)
    except (OSError, ValueError, TypeError):
        return False, None

    if not isinstance(dl_meta, dict):
        return False, None

    step_val = dl_meta.get("global_step")
    if step_val is not None:
        try:
            return True, int(step_val)
        except (ValueError, TypeError):
            return False, None

    m = re.search(r"step_(\d+)$", os.path.basename(ckpt_dir))
    return True, (int(m.group(1)) if m else 0)


def resolve_latest_phase0_v3_checkpoint(out_dir: str, prefix: str) -> Optional[str]:
    """
    Scans `out_dir` for `{prefix}_step_*` and `{prefix}_latest_emergency` (or `step_*` /
    `latest_emergency` when `prefix` is empty), filters to valid Phase 0 v3 checkpoints,
    and returns the directory with the highest `global_step` (preferring regular `step_*`
    over `latest_emergency` on ties).
    """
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
        ok, step_val = _is_valid_phase0_v3_ckpt_dir(cand_path)
        if not ok or step_val is None:
            continue
        non_emerg_rank = 0 if is_emerg else 1
        candidates.append((step_val, non_emerg_rank, cand_path))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][2]


def prune_old_phase0_v3_checkpoints(out_dir: str, prefix: str, keep_last: int) -> List[str]:
    """
    When `keep_last > 0`, retains only the newest `keep_last` valid `{prefix}_step_*`
    checkpoint directories in `out_dir` and removes older ones. Also removes
    `{prefix}_latest_emergency` once a regular `step_*` checkpoint at or beyond its
    step has been saved.
    """
    removed: List[str] = []
    if keep_last <= 0 or not out_dir or not os.path.isdir(out_dir):
        return removed

    step_re = re.compile(
        rf"^{re.escape(prefix)}_step_(\d+)$" if prefix else r"^step_(\d+)$"
    )
    emerg_name = f"{prefix}_latest_emergency" if prefix else "latest_emergency"

    valid_steps: List[Tuple[int, str]] = []
    for entry in os.listdir(out_dir):
        m = step_re.match(entry)
        if not m:
            continue
        cand_path = os.path.join(out_dir, entry)
        ok, step_val = _is_valid_phase0_v3_ckpt_dir(cand_path)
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
            ok_emerg, emerg_step = _is_valid_phase0_v3_ckpt_dir(emerg_path)
            if (not ok_emerg) or (emerg_step is not None and emerg_step <= newest_regular_step):
                shutil.rmtree(emerg_path, ignore_errors=True)
                removed.append(emerg_path)

    return removed


def load_manifold_stats_from_ckpt(
    ckpt_dir: str,
    device: torch.device,
    z_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], Optional[int]]:
    """
    Restores `(running_z_mean, running_z_std, last_health, saved_step)` from
    `manifold_stats.pt` inside `ckpt_dir` if present, falling back to `(0, 1, {}, None)`.
    """
    z_mean = torch.zeros(z_dim, dtype=torch.float32, device=device)
    z_std = torch.ones(z_dim, dtype=torch.float32, device=device)
    health: Dict[str, float] = {}
    saved_step: Optional[int] = None

    ms_path = os.path.join(ckpt_dir, "manifold_stats.pt")
    if not os.path.isfile(ms_path):
        return z_mean, z_std, health, saved_step

    ms_state = torch.load(ms_path, map_location=device)
    if isinstance(ms_state, dict):
        if ms_state.get("z_mean") is not None:
            z_mean = ms_state["z_mean"].to(device=device, dtype=torch.float32)
        if ms_state.get("z_std") is not None:
            z_std = ms_state["z_std"].to(device=device, dtype=torch.float32)
        if isinstance(ms_state.get("health_metrics"), dict):
            health = {k: float(v) for k, v in ms_state["health_metrics"].items()}
        if ms_state.get("global_step") is not None:
            saved_step = int(ms_state["global_step"])

    return z_mean, z_std, health, saved_step


def load_mlx_safetensors_into_torch(torch_module: nn.Module, safetensor_path: str):
    """
    Loads an MLX/PyTorch safetensors file into a PyTorch nn.Module without requiring mlx installed.
    """
    if not os.path.exists(safetensor_path):
        raise FileNotFoundError(f"Safetensors file not found at {safetensor_path}")

    state_dict = load_safetensors_file(safetensor_path)
    target_keys = set(torch_module.state_dict().keys())

    remapped = {}
    for k, v in state_dict.items():
        new_k = (
            k.replace(".wq.", ".query_proj.")
            .replace(".wk.", ".key_proj.")
            .replace(".wv.", ".value_proj.")
            .replace(".wo.", ".out_proj.")
        )
        if new_k not in target_keys:
            test_k1 = (
                new_k.replace(".net.layers.0.", ".fc1.")
                .replace(".net.layers.2.", ".fc2.")
                .replace("net.layers.0.", "fc1.")
                .replace("net.layers.2.", "fc2.")
            )
            test_k2 = new_k.replace(".net.layers.0.", ".linear1.").replace(
                ".net.layers.2.", ".linear2."
            )
            if test_k1 in target_keys:
                new_k = test_k1
            elif test_k2 in target_keys:
                new_k = test_k2
        remapped[new_k] = v

    torch_module.load_state_dict(remapped, strict=False)


def infer_teacher_arch_from_ckpt(p0_ckpt: str) -> Tuple[str, str, List[int], int, int]:
    """
    Infers teacher route count, embedding dimensions, d_model, and z_dim directly from a
    Phase 0 checkpoint directory containing sense_fuser.safetensors and god_encoder.safetensors.
    """
    fuser_path = os.path.join(p0_ckpt, "sense_fuser.safetensors")
    if not os.path.exists(fuser_path):
        fuser_path = os.path.join(p0_ckpt, "sense_adapter.safetensors")
    if not os.path.exists(fuser_path):
        raise FileNotFoundError(f"Missing sense_fuser/sense_adapter checkpoint under: {p0_ckpt}")

    god_path = os.path.join(p0_ckpt, "god_encoder.safetensors")
    if not os.path.exists(god_path):
        raise FileNotFoundError(f"Missing god_encoder.safetensors under: {p0_ckpt}")

    fuser_state = load_safetensors_file(fuser_path)
    god_state = load_safetensors_file(god_path)

    route_dims: Dict[int, int] = {}
    d_model: Optional[int] = None
    for key, tensor in fuser_state.items():
        m = re.match(r"adapters\.(\d+)\.(?:net\.layers\.0|fc1)\.weight$", key)
        if m:
            idx = int(m.group(1))
            route_dims[idx] = int(tensor.shape[1])
            d_model = int(tensor.shape[0])

    if not route_dims:
        raise RuntimeError(f"Could not infer adapter routes from {fuser_path}")

    emb_dims = [route_dims[i] for i in sorted(route_dims.keys())]

    z_dim: Optional[int] = None
    for key, tensor in god_state.items():
        if key in {"net.layers.2.weight", "fc2.weight"}:
            z_dim = int(tensor.shape[0])
            if d_model is None:
                d_model = int(tensor.shape[1])
            break

    if z_dim is None:
        raise RuntimeError(f"Could not infer z_dim from {god_path}")
    if d_model is None:
        raise RuntimeError(f"Could not infer d_model from {fuser_path}/{god_path}")

    return fuser_path, god_path, emb_dims, d_model, z_dim


def sample_contiguous_triplets_from_loader(
    loader,
    num_triplets: int,
    device: torch.device,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]]:
    """
    Samples `num_triplets` contiguous clause triplets (i, i+1, i+2) directly from the active
    chunk buffer (`loader.active_chunk_embs`) or memory-mapped embeddings (`loader.embs`).
    """
    if num_triplets <= 0:
        return None

    source_arrays = None
    if getattr(loader, "active_chunk_embs", None) is not None:
        source_arrays = loader.active_chunk_embs
    elif getattr(loader, "embs", None) is not None:
        source_arrays = loader.embs

    if not source_arrays or len(source_arrays) == 0:
        return None

    n_avail = min(int(arr.shape[0]) for arr in source_arrays)
    if n_avail < 3:
        return None

    gen = rng if rng is not None else np.random.default_rng()
    k = min(int(num_triplets), n_avail - 2)
    start_indices = gen.integers(0, n_avail - 2, size=k)

    embs_prev: List[torch.Tensor] = []
    embs_curr: List[torch.Tensor] = []
    embs_next: List[torch.Tensor] = []

    for arr in source_arrays:
        e0_np = np.asarray(arr[start_indices], dtype=np.float32).copy()
        e1_np = np.asarray(arr[start_indices + 1], dtype=np.float32).copy()
        e2_np = np.asarray(arr[start_indices + 2], dtype=np.float32).copy()
        embs_prev.append(torch.from_numpy(e0_np).to(device))
        embs_curr.append(torch.from_numpy(e1_np).to(device))
        embs_next.append(torch.from_numpy(e2_np).to(device))

    return embs_prev, embs_curr, embs_next


def save_phase0_v3_checkpoint(
    out_dir: str,
    prefix: str,
    step: int,
    fuser: SensoryFuserCUDA,
    god_encoder: GodEncoderCUDA,
    recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = None,
    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None,
    optimizer: Optional[optim.Optimizer] = None,
    dataloader=None,
    args: Optional[argparse.Namespace] = None,
    z_mean_stat: Optional[torch.Tensor] = None,
    z_std_stat: Optional[torch.Tensor] = None,
    health_metrics: Optional[Dict[str, float]] = None,
    is_emergency: bool = False,
) -> str:
    """
    Saves Phase 0 v3 checkpoint in both PyTorch (.pt) and MLX-compatible (.safetensors) formats.
    """
    assert_colab_drive_mounted(out_dir)
    ckpt_dir = expected_checkpoint_dir(out_dir, prefix, step, is_emergency=is_emergency)
    assert_colab_drive_mounted(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    fuser_cpu_state = {k: v.detach().cpu().contiguous() for k, v in fuser.state_dict().items()}
    god_cpu_state = {k: v.detach().cpu().contiguous() for k, v in god_encoder.state_dict().items()}

    save_safetensors_file(fuser_cpu_state, os.path.join(ckpt_dir, "sense_fuser.safetensors"))
    save_safetensors_file(god_cpu_state, os.path.join(ckpt_dir, "god_encoder.safetensors"))

    torch.save(fuser_cpu_state, os.path.join(ckpt_dir, "sense_fuser.pt"))
    torch.save(god_cpu_state, os.path.join(ckpt_dir, "god_encoder.pt"))

    if recon_heads is not None:
        torch.save(recon_heads.state_dict(), os.path.join(ckpt_dir, "recon_heads.pt"))
    if next_clause_head is not None:
        torch.save(next_clause_head.state_dict(), os.path.join(ckpt_dir, "next_clause_head.pt"))
    if optimizer is not None:
        torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))

    if dataloader is not None and hasattr(dataloader, "state_dict"):
        dl_state = dataloader.state_dict()
        dl_state["global_step"] = int(step)
        with open(os.path.join(ckpt_dir, "dataloader.json"), "w", encoding="utf-8") as f:
            json.dump(dl_state, f)

    if args is not None:
        with open(os.path.join(ckpt_dir, "training_args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4, ensure_ascii=False)

    manifold_payload = {
        "global_step": int(step),
        "emb_dims": list(fuser.emb_dims),
        "d_model": int(fuser.d_model),
        "z_dim": int(god_encoder.z_dim),
        "sphere_scale": bool(god_encoder.sphere_scale),
        "z_mean": (
            z_mean_stat.detach().cpu()
            if z_mean_stat is not None
            else torch.zeros(god_encoder.z_dim, dtype=torch.float32)
        ),
        "z_std": (
            z_std_stat.detach().cpu()
            if z_std_stat is not None
            else torch.ones(god_encoder.z_dim, dtype=torch.float32)
        ),
        "health_metrics": dict(health_metrics) if health_metrics is not None else {},
    }
    torch.save(manifold_payload, os.path.join(ckpt_dir, "manifold_stats.pt"))
    return ckpt_dir


def build_phase0_v3_dataloader(args, tokenizer=None, ds_config: Optional[dict] = None):
    ds_config = ds_config or {}
    has_chunked_conf = bool(ds_config.get("base_models") and ds_config.get("chunk_name_patterns"))
    config_base_dir = (
        os.path.dirname(os.path.abspath(args.config_file)) if args.config_file else os.getcwd()
    )
    parquet_path = args.parquet_path or ds_config.get(
        "parquet_path", "data/Basic_ZH/chunked_mixed_omni.parquet"
    )
    parquet_path = resolve_path_maybe_relative(parquet_path, config_base_dir)

    raw_data_source = getattr(args, "data_source", None) or ds_config.get("default_source", "ms")
    ds_lower = (raw_data_source or "ms").strip().lower()
    if ds_lower in ("ms", "modelscope"):
        data_source = "ms"
    elif ds_lower in ("gdrive", "google_drive", "googledrive"):
        data_source = "gdrive"
    elif ds_lower in ("hf", "huggingface", "hugging_face"):
        data_source = "hf"
    elif ds_lower in ("local", "dir", "local_dir"):
        data_source = "local"
    else:
        data_source = "ms"

    gdrive_dir = getattr(args, "gdrive_dir", None) or ds_config.get(
        "gdrive_dir", "/content/drive/MyDrive/hollyshit/embs"
    )

    if has_chunked_conf:
        models = ds_config["base_models"]
        chunk_patterns = ds_config["chunk_name_patterns"]

        raw_hf_arg = getattr(args, "hf_repo_id", None)
        hf_repo_id = (
            raw_hf_arg if raw_hf_arg is not None else ds_config.get("huggingface_repo_id")
        )
        if isinstance(hf_repo_id, str):
            hf_repo_id = hf_repo_id.strip()
        if not hf_repo_id:
            hf_repo_id = None

        raw_ms_arg = getattr(args, "ms_repo_id", None)
        ms_repo_id = (
            raw_ms_arg if raw_ms_arg is not None else ds_config.get("modelscope_repo_id")
        )
        if isinstance(ms_repo_id, str):
            ms_repo_id = ms_repo_id.strip()
        if not ms_repo_id:
            ms_repo_id = None

        if data_source == "ms":
            src_desc = f"ms_repo_id={ms_repo_id or 'catclever/emb_npy'}"
        elif data_source == "gdrive":
            src_desc = f"gdrive_dir={gdrive_dir} (staged to {args.download_cache_dir or args.data_dir})"
        elif data_source == "hf":
            src_desc = f"hf_repo_id={hf_repo_id or 'drunkencat/emb_npy'}"
        else:
            src_desc = f"local_npz_dir={args.data_dir}"

        print(
            f"[Data] Using Phase1_ChunkedNpzDataLoader (embedding_only=True, {len(models)} teacher routes: {models}, source={data_source}, {src_desc})."
        )
        return Phase1_ChunkedNpzDataLoader(
            parquet_path=parquet_path,
            models=models,
            chunk_patterns=chunk_patterns,
            tokenizer=None,
            ms_repo_id=ms_repo_id,
            chunk_size=args.chunk_size,
            local_npz_dir=args.data_dir,
            cache_dir=args.download_cache_dir,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            shuffle=True,
            lazy_start=True,
            backend="torch",
            embedding_only=True,
            hf_repo_id=hf_repo_id,
            data_source=data_source,
            gdrive_dir=gdrive_dir,
        )

    emb_paths = args.emb_paths or ds_config.get("emb_paths")
    if not emb_paths:
        emb_paths = sorted(glob.glob(os.path.join(args.emb_dir, "*embeddings*.npy")))
    if not emb_paths:
        raise FileNotFoundError(
            "No teacher embedding files found; provide --config_file or --emb_paths."
        )
    print(
        f"[Data] Using Phase1_MultiEmbDataLoader (embedding_only=True, {len(emb_paths)} routes): {emb_paths}"
    )
    return Phase1_MultiEmbDataLoader(
        parquet_path=parquet_path,
        emb_paths=emb_paths,
        tokenizer=None,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        backend="torch",
        embedding_only=True,
    )


def get_phase0_v3_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 0 v3: Cavity-Free Isotropic 5-Teacher GodEncoder Manifold Distillation (PyTorch CUDA/MPS/CPU)"
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--triplet_batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--total_steps", type=int, default=100000)
    parser.add_argument("--d_model", type=int, default=1024)
    parser.add_argument("--z_dim", type=int, default=1024)
    parser.add_argument(
        "--sphere_scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Project z_god onto the hypersphere of radius sqrt(z_dim)",
    )
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--save_steps", type=int, default=5000)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--log_steps", type=int, default=20)
    parser.add_argument("--out_dir", type=str, default="checkpoints/p0_v3")
    parser.add_argument("--ckpt_prefix", type=str, default="p0_v3_5models")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument(
        "--auto_resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically resume from latest valid checkpoint in --out_dir (pass --no-auto_resume to disable)",
    )
    parser.add_argument(
        "--keep_last_ckpts",
        type=int,
        default=3,
        help="Keep only the N most recent step_* checkpoints in --out_dir to save Drive space (0 = keep all)",
    )
    parser.add_argument("--config_file", type=str, default="dataset_config.json")
    parser.add_argument(
        "--data_source",
        type=str,
        default="ms",
        choices=["ms", "gdrive", "hf", "local", "modelscope", "huggingface"],
        help="Data source: 'ms' (ModelScope, default), 'gdrive' (Google Drive staged NVMe), 'hf' (Hugging Face CDN), or 'local'",
    )
    parser.add_argument(
        "--gdrive_dir",
        type=str,
        default="/content/drive/MyDrive/hollyshit/embs",
        help="Google Drive directory holding persistent .npz chunks (used when --data_source gdrive)",
    )
    parser.add_argument(
        "--hf_repo_id",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo ID overriding dataset_config.json (e.g. drunkencat/emb_npy)",
    )
    parser.add_argument(
        "--ms_repo_id",
        type=str,
        default=None,
        help="Optional ModelScope dataset repo ID override",
    )
    parser.add_argument(
        "--hf_ckpt_repo",
        type=str,
        default=None,
        help="Optional Hugging Face model repo ID to mirror saved checkpoints (e.g. user/hollyshit-checkpoints)",
    )
    parser.add_argument("--emb_paths", nargs="*", default=None)
    parser.add_argument("--emb_dir", type=str, default="data/Basic_ZH/embs/hy-tmp")
    parser.add_argument("--parquet_path", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./embs")
    parser.add_argument("--download_cache_dir", type=str, default=None)
    parser.add_argument("--chunk_size", type=int, default=500000)
    parser.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--download_only_prefetch", action="store_true")

    # Loss weights
    parser.add_argument("--w_recon", type=float, default=2.0)
    parser.add_argument("--w_rel", type=float, default=1.5)
    parser.add_argument("--w_cloud", type=float, default=1.0)
    parser.add_argument("--w_iso", type=float, default=1.0)
    parser.add_argument("--w_unif", type=float, default=0.5)
    parser.add_argument("--w_momentum", type=float, default=0.3)
    parser.add_argument("--w_next", type=float, default=0.5)
    parser.add_argument("--dirichlet_alpha", type=float, default=1.0)
    parser.add_argument("--modality_drop_prob", type=float, default=0.15)
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
        help="CUDA mixed precision mode: 'auto' uses bf16 on Ampere+ (L4/A100) and fp16 on T4",
    )
    return parser


def main():
    parser = get_phase0_v3_parser()
    args = parser.parse_args()

    # Hard Drive mount guard at second 0 (before building dataloaders or models!)
    assert_colab_drive_mounted(args.out_dir)
    if args.data_source in ("gdrive",):
        assert_colab_drive_mounted(args.gdrive_dir)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("\n🔥 [Hardware] CUDA detected. Booting Phase 0 v3 Isotropic God Manifold Engine...")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("\n🍏 [Hardware] Apple Silicon MPS detected. Booting Phase 0 v3 Engine...")
    else:
        device = torch.device("cpu")
        print("\n🐢 [Hardware] CPU detected. Booting Phase 0 v3 Engine...")

    ds_config = load_optional_config(args.config_file) if args.config_file else {}
    if args.download_cache_dir is None:
        args.download_cache_dir = args.data_dir

    emb_dims = ds_config.get("emb_dims", [1024, 3584, 1792, 2048, 1792])

    dataloader = build_phase0_v3_dataloader(args, tokenizer=None, ds_config=ds_config)
    dataloader = attach_chunk_download_router(dataloader, args.data_dir, args.download_cache_dir)
    if args.download_only_prefetch:
        dataloader = enable_download_only_prefetch(dataloader)
    elif not args.prefetch:
        dataloader = disable_chunk_prefetch(dataloader)

    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=args.d_model).to(device)
    god_encoder = GodEncoderCUDA(
        d_model=args.d_model, z_dim=args.z_dim, sphere_scale=args.sphere_scale
    ).to(device)
    recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=args.z_dim, emb_dims=emb_dims).to(device)
    next_clause_head = AsymmetricNextClauseHeadCUDA(z_dim=args.z_dim).to(device)

    all_params = (
        list(fuser.parameters())
        + list(god_encoder.parameters())
        + list(recon_heads.parameters())
        + list(next_clause_head.parameters())
    )
    optimizer = optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)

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

    loss_weights = GodManifoldLossWeights(
        w_recon=args.w_recon,
        w_rel=args.w_rel,
        w_cloud=args.w_cloud,
        w_iso=args.w_iso,
        w_unif=args.w_unif,
        w_momentum=args.w_momentum,
        w_next=args.w_next,
        dirichlet_alpha=args.dirichlet_alpha,
        modality_drop_prob=args.modality_drop_prob,
    )

    global_step = 0
    running_z_mean = torch.zeros(args.z_dim, dtype=torch.float32, device=device)
    running_z_std = torch.ones(args.z_dim, dtype=torch.float32, device=device)
    manifold_queue = ManifoldFIFOQueue(max_size=max(2048, args.z_dim * 2))
    last_health: Dict[str, float] = {}

    resume_dir = args.resume_from
    if not resume_dir and args.auto_resume:
        resume_dir = resolve_latest_phase0_v3_checkpoint(args.out_dir, args.ckpt_prefix)
        if resume_dir:
            print(f"[Auto-Resume] Found latest valid Phase 0 v3 checkpoint: {resume_dir}")

    if resume_dir and os.path.isdir(resume_dir):
        args.resume_from = resume_dir
        print(f"[Resume] Loading Phase 0 v3 state from {resume_dir}...")
        fuser.load_state_dict(
            torch.load(os.path.join(resume_dir, "sense_fuser.pt"), map_location=device)
        )
        god_encoder.load_state_dict(
            torch.load(os.path.join(resume_dir, "god_encoder.pt"), map_location=device)
        )
        rh_path = os.path.join(resume_dir, "recon_heads.pt")
        if os.path.exists(rh_path):
            recon_heads.load_state_dict(torch.load(rh_path, map_location=device))
        nh_path = os.path.join(resume_dir, "next_clause_head.pt")
        if os.path.exists(nh_path):
            next_clause_head.load_state_dict(torch.load(nh_path, map_location=device))
        opt_path = os.path.join(resume_dir, "optimizer.pt")
        if os.path.exists(opt_path):
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))
        dl_path = os.path.join(resume_dir, "dataloader.json")
        if os.path.exists(dl_path):
            with open(dl_path, "r", encoding="utf-8") as f:
                dl_state = json.load(f)
            dataloader.load_state_dict(dl_state)
            global_step = int(dl_state.get("global_step", 0))

        running_z_mean, running_z_std, last_health, ms_step = load_manifold_stats_from_ckpt(
            resume_dir, device=device, z_dim=args.z_dim
        )
        if global_step == 0 and ms_step is not None:
            global_step = ms_step

    rng = np.random.default_rng(42)

    try:
        for epoch in range(dataloader.current_epoch, args.epochs):
            for _token_inputs, batch_embs, _attention_mask in dataloader:
                global_step += 1
                lr = cosine_warmup_lr_schedule(
                    global_step, args.lr, args.warmup_steps, args.total_steps
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                batch_embs = [emb.to(device, non_blocking=True).float() for emb in batch_embs]
                triplet_embs = sample_contiguous_triplets_from_loader(
                    dataloader, args.triplet_batch_size, device=device, rng=rng
                )

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, metrics, aux = compute_god_manifold_loss(
                        fuser=fuser,
                        god_encoder=god_encoder,
                        recon_heads=recon_heads,
                        teacher_embs=batch_embs,
                        next_clause_head=next_clause_head,
                        triplet_teacher_embs=triplet_embs,
                        weights=loss_weights,
                        manifold_queue=manifold_queue,
                        enqueue_to_queue=(global_step >= max(15, args.warmup_steps // 10)),
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                with torch.no_grad():
                    z_cur = aux["z_mean"].float()
                    batch_mean = z_cur.mean(dim=0)
                    batch_std = z_cur.std(dim=0, unbiased=True).clamp(min=1e-6)
                    ema = 0.05 if global_step > 1 else 1.0
                    running_z_mean = (1.0 - ema) * running_z_mean + ema * batch_mean
                    running_z_std = (1.0 - ema) * running_z_std + ema * batch_std

                if global_step % args.log_steps == 0:
                    print(
                        f"Epoch {epoch + 1} | Step {global_step} | LR {lr:.2e} | "
                        f"Loss {metrics['total_loss']:.4f} "
                        f"(Recon {metrics['loss_recon']:.3f} [cos={metrics['mean_teacher_recon_cos']:.3f}] | "
                        f"Rel {metrics['loss_rel']:.3f} | Cloud {metrics['loss_cloud']:.3f} | "
                        f"Iso {metrics['loss_iso']:.3f} | Unif {metrics['loss_unif']:.3f} | "
                        f"Mom {metrics['loss_momentum']:.3f} | Next {metrics['loss_next']:.3f})"
                    )

                if global_step % args.eval_steps == 0:
                    z_eval_pool = manifold_queue.get()
                    last_health = evaluate_god_manifold_health(
                        fuser=fuser,
                        god_encoder=god_encoder,
                        recon_heads=recon_heads,
                        teacher_embs=batch_embs,
                        next_clause_head=next_clause_head,
                        triplet_teacher_embs=triplet_embs,
                        z_eval_pool=z_eval_pool,
                        dirichlet_alpha=args.dirichlet_alpha,
                        modality_drop_prob=args.modality_drop_prob,
                    )
                    print(
                        f"  🩺 [Manifold Health @ Step {global_step}] "
                        f"PR={last_health['participation_ratio']:.1f} | "
                        f"ReconCos={last_health['mean_teacher_recon_cos']:.3f} | "
                        f"RelSpearman={last_health['relational_spearman']:.3f} | "
                        f"CloudTop1={last_health['cloud_view_top1_acc']:.3f} | "
                        f"MidpointCos={last_health['midpoint_cavity_recon_cos']:.3f} | "
                        f"NextTop1={last_health['next_clause_top1_acc']:.3f} | "
                        f"AdjAUC={last_health['adjacent_auc']:.3f}"
                    )

                if global_step % args.save_steps == 0:
                    saved_dir = save_phase0_v3_checkpoint(
                        out_dir=args.out_dir,
                        prefix=args.ckpt_prefix,
                        step=global_step,
                        fuser=fuser,
                        god_encoder=god_encoder,
                        recon_heads=recon_heads,
                        next_clause_head=next_clause_head,
                        optimizer=optimizer,
                        dataloader=dataloader,
                        args=args,
                        z_mean_stat=running_z_mean,
                        z_std_stat=running_z_std,
                        health_metrics=last_health,
                    )
                    print(f"[Checkpoint] Saved Phase 0 v3 artifacts to {saved_dir}")
                    if args.hf_ckpt_repo:
                        mirror_checkpoint_to_hf_hub(saved_dir, args.hf_ckpt_repo)
                    if args.keep_last_ckpts > 0:
                        pruned = prune_old_phase0_v3_checkpoints(
                            args.out_dir, args.ckpt_prefix, args.keep_last_ckpts
                        )
                        if pruned:
                            print(
                                f"[Checkpoint] Pruned {len(pruned)} old checkpoint(s): "
                                f"{[os.path.basename(p) for p in pruned]}"
                            )

        final_dir = save_phase0_v3_checkpoint(
            out_dir=args.out_dir,
            prefix=args.ckpt_prefix,
            step=global_step,
            fuser=fuser,
            god_encoder=god_encoder,
            recon_heads=recon_heads,
            next_clause_head=next_clause_head,
            optimizer=optimizer,
            dataloader=dataloader,
            args=args,
            z_mean_stat=running_z_mean,
            z_std_stat=running_z_std,
            health_metrics=last_health,
        )
        if args.hf_ckpt_repo:
            mirror_checkpoint_to_hf_hub(final_dir, args.hf_ckpt_repo)
        if args.keep_last_ckpts > 0:
            prune_old_phase0_v3_checkpoints(args.out_dir, args.ckpt_prefix, args.keep_last_ckpts)
        print(f"🎉 Phase 0 v3 Training Complete! Final checkpoint: {final_dir}")

    except KeyboardInterrupt:
        print(f"\n[Interrupt] Saving emergency Phase 0 v3 checkpoint at step {global_step}...")
        emerg_dir = save_phase0_v3_checkpoint(
            out_dir=args.out_dir,
            prefix=args.ckpt_prefix,
            step=global_step,
            fuser=fuser,
            god_encoder=god_encoder,
            recon_heads=recon_heads,
            next_clause_head=next_clause_head,
            optimizer=optimizer,
            dataloader=dataloader,
            args=args,
            z_mean_stat=running_z_mean,
            z_std_stat=running_z_std,
            health_metrics=last_health,
            is_emergency=True,
        )
        if args.hf_ckpt_repo:
            mirror_checkpoint_to_hf_hub(emerg_dir, args.hf_ckpt_repo)
    # Bug Fix (Task 069):
    # 1) Problem:Previously only `KeyboardInterrupt` saved `latest_emergency`; any runtime exception
    #    (e.g. I/O error or OOM at Step 2260 before `--save_steps 5000`) discarded all trained steps
    #    since the last periodic checkpoint.
    # 2) Method: Catch `Exception as crash_err` when `global_step > 0`, save `is_emergency=True`
    #    checkpoint (plus optional HF Hub mirror) inside a guarded try/except, and re-raise the original error.
    # 3) Caveats: Always re-raises `crash_err` so the full traceback and non-zero exit code are preserved.
    except Exception as crash_err:
        if global_step > 0:
            print(
                f"\n⚠️ [Crash-Guard] Unexpected error at step {global_step}: {crash_err}\n"
                f"💾 Saving emergency Phase 0 v3 checkpoint before exiting..."
            )
            try:
                emerg_dir = save_phase0_v3_checkpoint(
                    out_dir=args.out_dir,
                    prefix=args.ckpt_prefix,
                    step=global_step,
                    fuser=fuser,
                    god_encoder=god_encoder,
                    recon_heads=recon_heads,
                    next_clause_head=next_clause_head,
                    optimizer=optimizer,
                    dataloader=dataloader,
                    args=args,
                    z_mean_stat=running_z_mean,
                    z_std_stat=running_z_std,
                    health_metrics=last_health,
                    is_emergency=True,
                )
                print(f"[Crash-Guard] ✅ Saved emergency checkpoint to {emerg_dir}")
                if args.hf_ckpt_repo:
                    mirror_checkpoint_to_hf_hub(emerg_dir, args.hf_ckpt_repo)
            except Exception as save_err:
                print(f"[Crash-Guard] ❌ Failed to save emergency checkpoint: {save_err}")
        raise


if __name__ == "__main__":
    main()
