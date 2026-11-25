import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import glob
import json
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim
from safetensors.torch import save_file as save_safetensors_file

# Ensure workspace root is at the front of sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir in sys.path and os.path.exists(os.path.join(script_dir, "model.py")):
    sys.path = [p for p in sys.path if p != script_dir] + [script_dir]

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
from training.data.alignment_dataloader import (
    Phase1_ChunkedNpzDataLoader,
    Phase1_MultiEmbDataLoader,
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
    mirror_checkpoint_to_hf_hub as _mirror_checkpoint_to_hf_hub,
    resolve_or_fetch_parquet_path,
    resolve_path_maybe_relative,
)
from training.infra.npz_chunk_router import (
    attach_chunk_download_router,
    disable_chunk_prefetch,
    enable_download_only_prefetch,
    load_npz_features_with_repair,
)
from training.losses.phase0_god_manifold_v4_loss import (
    GodManifoldV4LossWeights,
    ManifoldFIFOQueue,
    compute_god_v4_manifold_loss,
    evaluate_god_v4_health,
)
from training.train_phase0_v3_cuda import (
    expected_checkpoint_dir,
    load_manifold_stats_from_ckpt,
)


def mirror_checkpoint_to_hf_hub(
    ckpt_dir: str,
    hf_ckpt_repo: Optional[str],
    include_optimizer: bool = False,
    subfolder_prefix: str = "p0_v4",
) -> bool:
    """
    Mirrors a saved Phase 0 v4 checkpoint directory to a private Hugging Face model repository
    under `p0_v4/<basename(ckpt_dir)>`. Non-fatal on network/API errors so training never crashes.
    """
    return _mirror_checkpoint_to_hf_hub(
        ckpt_dir=ckpt_dir,
        hf_ckpt_repo=hf_ckpt_repo,
        include_optimizer=include_optimizer,
        subfolder_prefix=subfolder_prefix,
        stage_label="Phase 0 v4",
    )


def mirror_v4_checkpoint_to_hf_hub(
    ckpt_dir: str,
    hf_ckpt_repo: Optional[str],
    include_optimizer: bool = False,
) -> bool:
    """
    Mirrors a saved Phase 0 v4 checkpoint directory to a private Hugging Face model repository
    under `p0_v4/<basename(ckpt_dir)>`. Non-fatal on network/API errors so training never crashes.
    """
    return mirror_checkpoint_to_hf_hub(
        ckpt_dir=ckpt_dir,
        hf_ckpt_repo=hf_ckpt_repo,
        include_optimizer=include_optimizer,
        subfolder_prefix="p0_v4",
    )


# Bug Fix (Task 084):
# 1) Problem: PyTorch >= 2.6 changed `torch.load` default to `weights_only=True`, which can fail
#    when restoring `manifold_stats.pt` or `optimizer.pt` containing non-tensor metadata, and
#    `train_phase0_v3_cuda.load_manifold_stats_from_ckpt` calls `torch.load` without `weights_only`.
# 2) Method: Provide `_torch_load_compat` using `weights_only=False` with a `TypeError` fallback
#    for older PyTorch versions, and use it across `_is_valid_phase0_v4_ckpt_dir` and
#    `load_phase0_v4_checkpoint` (including loading `manifold_stats.pt` directly).
# 3) Caveats: Keeps `training/train_phase0_v3_cuda.py` untouched while guaranteeing resume safety.
def _torch_load_compat(path: str, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _is_valid_phase0_v4_ckpt_dir(ckpt_dir: str) -> Tuple[bool, Optional[int]]:
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return False, None
    required_files = ("sense_fuser.pt", "god_encoder_v4.pt", "god_unfolder_v4.pt")
    for fn in required_files:
        if not os.path.isfile(os.path.join(ckpt_dir, fn)):
            return False, None

    dl_path = os.path.join(ckpt_dir, "dataloader.json")
    if os.path.isfile(dl_path):
        try:
            with open(dl_path, "r", encoding="utf-8") as f:
                dl_meta = json.load(f)
            if isinstance(dl_meta, dict) and dl_meta.get("global_step") is not None:
                return True, int(dl_meta["global_step"])
        except (OSError, ValueError, TypeError):
            return False, None

    ms_path = os.path.join(ckpt_dir, "manifold_stats.pt")
    if os.path.isfile(ms_path):
        try:
            ms_meta = _torch_load_compat(ms_path, map_location="cpu")
            if isinstance(ms_meta, dict) and ms_meta.get("global_step") is not None:
                return True, int(ms_meta["global_step"])
        except Exception:
            pass

    m = re.search(r"step_(\d+)$", os.path.basename(ckpt_dir))
    return True, (int(m.group(1)) if m else 0)


def resolve_latest_phase0_v4_checkpoint(out_dir: str, prefix: str) -> Optional[str]:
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
        ok, step_val = _is_valid_phase0_v4_ckpt_dir(cand_path)
        if not ok or step_val is None:
            continue
        non_emerg_rank = 0 if is_emerg else 1
        candidates.append((step_val, non_emerg_rank, cand_path))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][2]


def prune_old_phase0_v4_checkpoints(out_dir: str, prefix: str, keep_last: int) -> List[str]:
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
        ok, step_val = _is_valid_phase0_v4_ckpt_dir(cand_path)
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
            ok_emerg, emerg_step = _is_valid_phase0_v4_ckpt_dir(emerg_path)
            if (not ok_emerg) or (emerg_step is not None and emerg_step <= newest_regular_step):
                shutil.rmtree(emerg_path, ignore_errors=True)
                removed.append(emerg_path)

    return removed


def save_phase0_v4_checkpoint(
    out_dir: str,
    prefix: str,
    step: int,
    fuser: SensoryFuserCUDA,
    god_encoder_v4: HierarchicalGodEncoderV4CUDA,
    god_unfolder_v4: HierarchicalGodUnfolderV4CUDA,
    muvera_partitioner: FixedMuveraSimHashPartitionerCUDA,
    recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = None,
    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None,
    optimizer: Optional[optim.Optimizer] = None,
    dataloader: Any = None,
    args: Optional[argparse.Namespace] = None,
    z_mean_stat: Optional[torch.Tensor] = None,
    z_std_stat: Optional[torch.Tensor] = None,
    health_metrics: Optional[Dict[str, float]] = None,
    is_emergency: bool = False,
) -> str:
    """
    Saves Phase 0 v4 checkpoint in both PyTorch (.pt) and Safetensors (.safetensors) formats:
      - sense_fuser.{pt,safetensors}
      - god_encoder_v4.{pt,safetensors}
      - god_unfolder_v4.{pt,safetensors}
      - muvera_partitioner.{pt,safetensors}
      - recon_heads.pt, next_clause_head.pt, optimizer.pt
      - dataloader.json, training_args.json, manifold_stats.pt
    """
    assert_colab_drive_mounted(out_dir)
    ckpt_dir = expected_checkpoint_dir(out_dir, prefix, step, is_emergency=is_emergency)
    assert_colab_drive_mounted(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    fuser_cpu = {k: v.detach().cpu().contiguous() for k, v in fuser.state_dict().items()}
    enc_cpu = {k: v.detach().cpu().contiguous() for k, v in god_encoder_v4.state_dict().items()}
    unf_cpu = {k: v.detach().cpu().contiguous() for k, v in god_unfolder_v4.state_dict().items()}
    part_cpu = {
        k: v.detach().cpu().contiguous() for k, v in muvera_partitioner.state_dict().items()
    }

    save_safetensors_file(fuser_cpu, os.path.join(ckpt_dir, "sense_fuser.safetensors"))
    save_safetensors_file(enc_cpu, os.path.join(ckpt_dir, "god_encoder_v4.safetensors"))
    save_safetensors_file(unf_cpu, os.path.join(ckpt_dir, "god_unfolder_v4.safetensors"))
    save_safetensors_file(part_cpu, os.path.join(ckpt_dir, "muvera_partitioner.safetensors"))

    torch.save(fuser_cpu, os.path.join(ckpt_dir, "sense_fuser.pt"))
    torch.save(enc_cpu, os.path.join(ckpt_dir, "god_encoder_v4.pt"))
    torch.save(unf_cpu, os.path.join(ckpt_dir, "god_unfolder_v4.pt"))
    torch.save(part_cpu, os.path.join(ckpt_dir, "muvera_partitioner.pt"))

    if recon_heads is not None:
        torch.save(
            {k: v.detach().cpu().contiguous() for k, v in recon_heads.state_dict().items()},
            os.path.join(ckpt_dir, "recon_heads.pt"),
        )
    if next_clause_head is not None:
        torch.save(
            {k: v.detach().cpu().contiguous() for k, v in next_clause_head.state_dict().items()},
            os.path.join(ckpt_dir, "next_clause_head.pt"),
        )
    if optimizer is not None:
        torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))

    if dataloader is not None and hasattr(dataloader, "state_dict"):
        dl_state = dataloader.state_dict()
        dl_state["global_step"] = int(step)
        with open(os.path.join(ckpt_dir, "dataloader.json"), "w", encoding="utf-8") as f:
            json.dump(dl_state, f)

    if args is not None:
        with open(os.path.join(ckpt_dir, "training_args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4, ensure_ascii=False, default=str)

    manifold_payload = {
        "version": 4,
        "global_step": int(step),
        "emb_dims": list(fuser.emb_dims),
        "d_model": int(fuser.d_model),
        "z_dim": int(god_encoder_v4.z_dim),
        "sphere_scale": bool(god_encoder_v4.sphere_scale),
        "num_l1_bits": int(muvera_partitioner.num_l1_bits),
        "num_l2_bits": int(muvera_partitioner.num_l2_bits),
        "sketch_dim": int(muvera_partitioner.sketch_dim),
        "slot_code_dim": int(god_encoder_v4.slot_code_dim),
        "unfolder_hidden_dim": int(god_unfolder_v4.hidden_dim),
        "unmix_steps": int(god_unfolder_v4.unmix_steps),
        "muvera_seed": int(muvera_partitioner.seed),
        "sonar_mode": getattr(args, "sonar_mode", "online") if args is not None else "online",
        "z_mean": (
            z_mean_stat.detach().cpu()
            if z_mean_stat is not None
            else torch.zeros(god_encoder_v4.z_dim, dtype=torch.float32)
        ),
        "z_std": (
            z_std_stat.detach().cpu()
            if z_std_stat is not None
            else torch.ones(god_encoder_v4.z_dim, dtype=torch.float32)
        ),
        "health_metrics": dict(health_metrics) if health_metrics is not None else {},
    }
    torch.save(manifold_payload, os.path.join(ckpt_dir, "manifold_stats.pt"))
    return ckpt_dir


def load_phase0_v4_checkpoint(
    ckpt_dir: str,
    fuser: SensoryFuserCUDA,
    god_encoder_v4: HierarchicalGodEncoderV4CUDA,
    god_unfolder_v4: HierarchicalGodUnfolderV4CUDA,
    muvera_partitioner: Optional[FixedMuveraSimHashPartitionerCUDA] = None,
    recon_heads: Optional[MultiViewReconstructionHeadsCUDA] = None,
    next_clause_head: Optional[AsymmetricNextClauseHeadCUDA] = None,
    optimizer: Optional[optim.Optimizer] = None,
    dataloader: Any = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    map_loc = device if device is not None else "cpu"
    fuser.load_state_dict(
        _torch_load_compat(os.path.join(ckpt_dir, "sense_fuser.pt"), map_location=map_loc)
    )
    god_encoder_v4.load_state_dict(
        _torch_load_compat(os.path.join(ckpt_dir, "god_encoder_v4.pt"), map_location=map_loc)
    )
    god_unfolder_v4.load_state_dict(
        _torch_load_compat(os.path.join(ckpt_dir, "god_unfolder_v4.pt"), map_location=map_loc)
    )
    part_path = os.path.join(ckpt_dir, "muvera_partitioner.pt")
    if muvera_partitioner is not None and os.path.isfile(part_path):
        muvera_partitioner.load_state_dict(_torch_load_compat(part_path, map_location=map_loc))

    rh_path = os.path.join(ckpt_dir, "recon_heads.pt")
    if recon_heads is not None and os.path.isfile(rh_path):
        recon_heads.load_state_dict(_torch_load_compat(rh_path, map_location=map_loc))

    nh_path = os.path.join(ckpt_dir, "next_clause_head.pt")
    if next_clause_head is not None and os.path.isfile(nh_path):
        next_clause_head.load_state_dict(_torch_load_compat(nh_path, map_location=map_loc))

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
        if dl_state.get("global_step") is not None:
            global_step = int(dl_state["global_step"])

    eff_dev = torch.device(map_loc)
    z_mean = torch.zeros(god_encoder_v4.z_dim, dtype=torch.float32, device=eff_dev)
    z_std = torch.ones(god_encoder_v4.z_dim, dtype=torch.float32, device=eff_dev)
    health: Dict[str, float] = {}
    ms_step: Optional[int] = None
    ms_path = os.path.join(ckpt_dir, "manifold_stats.pt")
    if os.path.isfile(ms_path):
        ms_state = _torch_load_compat(ms_path, map_location=eff_dev)
        if isinstance(ms_state, dict):
            if ms_state.get("z_mean") is not None:
                z_mean = ms_state["z_mean"].to(device=eff_dev, dtype=torch.float32)
            if ms_state.get("z_std") is not None:
                z_std = ms_state["z_std"].to(device=eff_dev, dtype=torch.float32)
            if isinstance(ms_state.get("health_metrics"), dict):
                health = {k: float(v) for k, v in ms_state["health_metrics"].items()}
            if ms_state.get("global_step") is not None:
                ms_step = int(ms_state["global_step"])
    if global_step == 0 and ms_step is not None:
        global_step = ms_step

    return {
        "global_step": global_step,
        "z_mean": z_mean,
        "z_std": z_std,
        "health_metrics": health,
    }


def _normalize_data_source(raw_source: Optional[str]) -> str:
    ds_lower = (raw_source or "ms").strip().lower()
    if ds_lower in ("ms", "modelscope"):
        return "ms"
    if ds_lower in ("gdrive", "google_drive", "googledrive"):
        return "gdrive"
    if ds_lower in ("hf", "huggingface", "hugging_face"):
        return "hf"
    if ds_lower in ("local", "dir", "local_dir"):
        return "local"
    return "ms"


def build_phase0_v4_dataloader(
    args: argparse.Namespace,
    ds_config: Optional[dict] = None,
) -> Tuple[Any, Optional[int]]:
    """
    Constructs the Phase 0 v4 dataloader:
      - `sonar_mode == 'online'`: loads the 5 base teacher `.npz` routes + Parquet `text_chunks`
        with `embedding_only=False, tokenizer=None` and verifies non-empty `text_chunks`.
      - `sonar_mode == 'offline'`: loads all 7 `.npz` routes (6 teachers + `sonar_muvera` 2D route)
        with `embedding_only=True`.
    Returns `(dataloader, muvera_route_idx)` where `muvera_route_idx` is `None` in online mode.
    """
    ds_config = ds_config or {}
    sonar_mode = getattr(args, "sonar_mode", "online")
    embedding_only = sonar_mode == "offline"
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
    if sonar_mode == "online":
        parquet_path = resolve_or_fetch_parquet_path(parquet_path, args, ds_config)

    has_chunked_conf = bool(ds_config.get("base_models") and ds_config.get("chunk_name_patterns"))
    raw_data_source = getattr(args, "data_source", None) or ds_config.get("default_source", "ms")
    data_source = _normalize_data_source(raw_data_source)
    gdrive_dir = getattr(args, "gdrive_dir", None) or ds_config.get(
        "gdrive_dir", "/content/drive/MyDrive/hollyshit/embs"
    )

    muvera_route_idx: Optional[int] = None

    if has_chunked_conf:
        models = list(ds_config["base_models"])
        chunk_patterns = dict(ds_config["chunk_name_patterns"])

        if sonar_mode == "online":
            # Online mode loads the 5 base teachers + Parquet text_chunks and computes SONAR + MUVERA live
            models = [m for m in models if m not in ("sonar", muvera_route)]
        else:
            if muvera_route not in models:
                raise ValueError(
                    f"Offline mode requires muvera_route={muvera_route!r} in config base_models, got {models}"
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
            f"[Data] Phase 0 v4 ({sonar_mode}) Phase1_ChunkedNpzDataLoader: "
            f"embedding_only={embedding_only}, routes={models}, source={data_source}"
        )
        loader = Phase1_ChunkedNpzDataLoader(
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
            embedding_only=embedding_only,
            hf_repo_id=hf_repo_id,
            data_source=data_source,
            gdrive_dir=gdrive_dir,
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
            f"[Data] Phase 0 v4 ({sonar_mode}) Phase1_MultiEmbDataLoader: "
            f"embedding_only={embedding_only}, {len(emb_paths)} routes"
        )
        loader = Phase1_MultiEmbDataLoader(
            parquet_path=parquet_path,
            emb_paths=emb_paths,
            tokenizer=None,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            backend="torch",
            embedding_only=embedding_only,
        )

    if sonar_mode == "online":
        text_chunks = getattr(loader, "text_chunks", None)
        if not text_chunks or len(text_chunks) == 0:
            if hasattr(loader, "close"):
                loader.close()
            raise RuntimeError(
                f"[Phase 0 v4] --sonar_mode online requires non-empty `text_chunks` from Parquet "
                f"(parquet_path={parquet_path!r}). Verify the parquet file exists and contains a 'chunks' column, "
                f"or switch to --sonar_mode offline."
            )

    return loader, muvera_route_idx


# Optimization (Task 084):
# 1) Problem: Encoding a full batch (`B=512`) or triplet batch (`3*128=384` clauses) in one
#    `FrozenSonarOnlineTeacherCUDA.encode_texts` call materializes `(B, L, 1024)` padded sequences
#    all at once, spiking CUDA VRAM and stalling on worst-case padding length across the whole batch.
# 2) Method: Sort clause indices by text length (`sorted_idx`), encode and run `partitioner` in
#    micro-batches of `sonar_batch_size`, drop intermediate `(B_sub, L_sub, D)` tensors immediately,
#    and scatter results back to original order via `inv_idx` and `index_select`.
# 3) Caveats: Preserves Task 082 cloning outside `@torch.inference_mode()` before `partitioner` and
#    produces bit-exact / `< 1e-6` equivalent `(e_sonar, MuveraBucketTargets)` in original order.
def encode_sonar_and_muvera_microbatched(
    texts: Sequence[str],
    sonar_teacher: FrozenSonarOnlineTeacherCUDA,
    partitioner: FixedMuveraSimHashPartitionerCUDA,
    device: torch.device,
    sonar_batch_size: int = 128,
) -> Tuple[torch.Tensor, MuveraBucketTargets]:
    n = len(texts)
    if n == 0:
        h = sonar_teacher.hidden_size
        return (
            torch.zeros((0, h), device=device, dtype=torch.float32),
            partitioner(
                torch.zeros((0, 0, h), device=device, dtype=torch.float32),
                torch.zeros((0, 0), device=device, dtype=torch.float32),
            ),
        )

    # Bug Fix (Task 082):
    # 1) Problem: `FrozenSonarOnlineTeacherCUDA.encode_texts` runs under `@torch.inference_mode()`,
    #    returning inference-mode tensors that raise `RuntimeError: Inference tensors cannot be
    #    saved for backward` when consumed by `SensoryFuserCUDA` or `HierarchicalGodEncoderV4CUDA`.
    # 2) Method: Clone `e_sonar`, `seq_embs`, and `seq_mask` outside `inference_mode()` before
    #    passing into `partitioner` and autograd-tracked loss computation.
    # 3) Caveats: Cloning must occur outside `@torch.inference_mode()` to clear `is_inference()`.
    if sonar_batch_size <= 0 or n <= sonar_batch_size:
        e_sonar, seq_embs, seq_mask = sonar_teacher.encode_texts(texts, device=device)
        e_sonar = e_sonar.clone()
        seq_embs = seq_embs.clone()
        seq_mask = seq_mask.clone()
        bucket_targets = partitioner(seq_embs, seq_mask)
        return e_sonar, bucket_targets

    sorted_idx = sorted(range(n), key=lambda i: len(str(texts[i])))
    e_chunks: List[torch.Tensor] = []
    alpha_l1_chunks: List[torch.Tensor] = []
    c_l1_chunks: List[torch.Tensor] = []
    pos_l1_chunks: List[torch.Tensor] = []
    beta_l2_chunks: List[torch.Tensor] = []
    u_l2_chunks: List[torch.Tensor] = []
    pos_l2_chunks: List[torch.Tensor] = []

    for start in range(0, n, sonar_batch_size):
        sub_indices = sorted_idx[start : start + sonar_batch_size]
        sub_texts = [texts[i] for i in sub_indices]
        e_sub, seq_sub, mask_sub = sonar_teacher.encode_texts(sub_texts, device=device)
        e_sub = e_sub.clone()
        seq_sub = seq_sub.clone()
        mask_sub = mask_sub.clone()
        bt_sub = partitioner(seq_sub, mask_sub)
        del seq_sub, mask_sub

        e_chunks.append(e_sub)
        alpha_l1_chunks.append(bt_sub.alpha_l1)
        c_l1_chunks.append(bt_sub.c_l1)
        pos_l1_chunks.append(bt_sub.pos_l1)
        beta_l2_chunks.append(bt_sub.beta_l2)
        u_l2_chunks.append(bt_sub.u_l2)
        pos_l2_chunks.append(bt_sub.pos_l2)

    e_sorted = torch.cat(e_chunks, dim=0)
    bt_sorted = MuveraBucketTargets(
        alpha_l1=torch.cat(alpha_l1_chunks, dim=0),
        c_l1=torch.cat(c_l1_chunks, dim=0),
        pos_l1=torch.cat(pos_l1_chunks, dim=0),
        beta_l2=torch.cat(beta_l2_chunks, dim=0),
        u_l2=torch.cat(u_l2_chunks, dim=0),
        pos_l2=torch.cat(pos_l2_chunks, dim=0),
    )

    inv_order = [0] * n
    for sorted_pos, orig_pos in enumerate(sorted_idx):
        inv_order[orig_pos] = sorted_pos
    inv_idx = torch.tensor(inv_order, dtype=torch.long, device=e_sorted.device)

    e_sonar = torch.index_select(e_sorted, 0, inv_idx)
    bucket_targets = bt_sorted.index_select(inv_idx)
    return e_sonar, bucket_targets


def _sample_v4_contiguous_triplets(
    loader: Any,
    num_triplets: int,
    sonar_mode: str,
    partitioner: FixedMuveraSimHashPartitionerCUDA,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA],
    device: torch.device,
    muvera_route_idx: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    sonar_batch_size: int = 128,
) -> Tuple[
    Optional[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]],
    Optional[Tuple[MuveraBucketTargets, MuveraBucketTargets, MuveraBucketTargets]],
]:
    if num_triplets <= 0:
        return None, None

    if getattr(loader, "active_chunk_embs", None) is not None:
        source_arrays = loader.active_chunk_embs
        global_offset = int(getattr(loader, "active_global_start", 0))
    elif getattr(loader, "embs", None) is not None:
        source_arrays = loader.embs
        global_offset = 0
    else:
        return None, None

    if not source_arrays or len(source_arrays) == 0:
        return None, None

    n_avail = min(int(arr.shape[0]) for arr in source_arrays)
    if sonar_mode == "online" and getattr(loader, "text_chunks", None) is not None:
        n_avail = min(n_avail, max(0, len(loader.text_chunks) - global_offset))
    if n_avail < 3:
        return None, None

    gen = rng if rng is not None else np.random.default_rng()
    k = min(int(num_triplets), n_avail - 2)
    start_indices = gen.integers(0, n_avail - 2, size=k)

    if sonar_mode == "online":
        if sonar_teacher is None:
            raise RuntimeError("sonar_teacher must be provided in online mode")
        embs_prev = [
            torch.from_numpy(np.asarray(arr[start_indices], dtype=np.float32).copy()).to(device)
            for arr in source_arrays
        ]
        embs_curr = [
            torch.from_numpy(np.asarray(arr[start_indices + 1], dtype=np.float32).copy()).to(device)
            for arr in source_arrays
        ]
        embs_next = [
            torch.from_numpy(np.asarray(arr[start_indices + 2], dtype=np.float32).copy()).to(device)
            for arr in source_arrays
        ]
        texts = loader.text_chunks
        t_prev = [texts[global_offset + int(i)] for i in start_indices]
        t_curr = [texts[global_offset + int(i) + 1] for i in start_indices]
        t_next = [texts[global_offset + int(i) + 2] for i in start_indices]

        e_all, bt_all = encode_sonar_and_muvera_microbatched(
            t_prev + t_curr + t_next,
            sonar_teacher=sonar_teacher,
            partitioner=partitioner,
            device=device,
            sonar_batch_size=sonar_batch_size,
        )

        embs_prev.append(e_all[:k].float())
        embs_curr.append(e_all[k : 2 * k].float())
        embs_next.append(e_all[2 * k :].float())

        bt_prev = bt_all.index_select(slice(0, k))
        bt_curr = bt_all.index_select(slice(k, 2 * k))
        bt_next = bt_all.index_select(slice(2 * k, 3 * k))
        return (embs_prev, embs_curr, embs_next), (bt_prev, bt_curr, bt_next)

    # Offline mode: unpack `muvera_route_idx` and retain the 6 teacher routes
    embs_prev: List[torch.Tensor] = []
    embs_curr: List[torch.Tensor] = []
    embs_next: List[torch.Tensor] = []
    packed_prev = None
    packed_curr = None
    packed_next = None

    for idx, arr in enumerate(source_arrays):
        t0 = torch.from_numpy(np.asarray(arr[start_indices], dtype=np.float32).copy()).to(device)
        t1 = torch.from_numpy(np.asarray(arr[start_indices + 1], dtype=np.float32).copy()).to(device)
        t2 = torch.from_numpy(np.asarray(arr[start_indices + 2], dtype=np.float32).copy()).to(device)
        if muvera_route_idx is not None and idx == muvera_route_idx:
            packed_prev, packed_curr, packed_next = t0, t1, t2
        else:
            embs_prev.append(t0)
            embs_curr.append(t1)
            embs_next.append(t2)

    if packed_prev is None or packed_curr is None or packed_next is None:
        raise RuntimeError("Missing MUVERA 2D packed route in offline triplet sampling")

    bt_prev = partitioner.unpack_from_2d(packed_prev)
    bt_curr = partitioner.unpack_from_2d(packed_curr)
    bt_next = partitioner.unpack_from_2d(packed_next)
    return (embs_prev, embs_curr, embs_next), (bt_prev, bt_curr, bt_next)


def prepare_v4_batch_and_triplets(
    batch_embs: Sequence[torch.Tensor],
    dataloader: Any,
    sonar_mode: str,
    partitioner: FixedMuveraSimHashPartitionerCUDA,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA],
    device: torch.device,
    muvera_route_idx: Optional[int] = None,
    triplet_batch_size: int = 64,
    rng: Optional[np.random.Generator] = None,
    sonar_batch_size: int = 128,
) -> Tuple[
    List[torch.Tensor],
    MuveraBucketTargets,
    Optional[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]],
    Optional[Tuple[MuveraBucketTargets, MuveraBucketTargets, MuveraBucketTargets]],
]:
    if sonar_mode == "online":
        if sonar_teacher is None:
            raise RuntimeError("sonar_teacher is required in online mode")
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
        teacher_embs = [emb.to(device, non_blocking=True).float() for emb in batch_embs] + [
            e_sonar.float()
        ]
    else:
        if muvera_route_idx is None:
            raise RuntimeError("muvera_route_idx is required in offline mode")
        packed_2d = batch_embs[muvera_route_idx].to(device, non_blocking=True)
        bucket_targets = partitioner.unpack_from_2d(packed_2d)
        teacher_embs = [
            emb.to(device, non_blocking=True).float()
            for idx, emb in enumerate(batch_embs)
            if idx != muvera_route_idx
        ]

    triplet_teacher_embs, triplet_bucket_targets = _sample_v4_contiguous_triplets(
        loader=dataloader,
        num_triplets=triplet_batch_size,
        sonar_mode=sonar_mode,
        partitioner=partitioner,
        sonar_teacher=sonar_teacher,
        device=device,
        muvera_route_idx=muvera_route_idx,
        rng=rng,
        sonar_batch_size=sonar_batch_size,
    )
    return teacher_embs, bucket_targets, triplet_teacher_embs, triplet_bucket_targets


def _resolve_sonar_torch_dtype(sonar_dtype_str: str, device: torch.device) -> torch.dtype:
    if sonar_dtype_str == "bf16":
        return torch.bfloat16
    if sonar_dtype_str == "fp16":
        return torch.float16
    if sonar_dtype_str == "fp32":
        return torch.float32
    if device.type == "cuda":
        bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        return torch.bfloat16 if bf16_ok else torch.float16
    return torch.float32


def get_phase0_v4_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 0 v4: MUVERA Fixed-Hyperplane SimHash + SONAR 6th Teacher + "
            "Bidirectional Holographic Foldable/Unfoldable z_god (PyTorch CUDA/MPS/CPU)"
        )
    )
    parser.add_argument(
        "--sonar_mode",
        type=str,
        default="online",
        choices=["online", "offline"],
        help="'online' extracts 6th SONAR teacher + MUVERA buckets from text_chunks on-the-fly; 'offline' reads 7 .npz routes",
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
    parser.add_argument(
        "--sonar_batch_size",
        type=int,
        default=128,
        help="Micro-batch size for online SONAR+MUVERA teacher encoding to bound (B, L, 1024) VRAM",
    )

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--triplet_batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=0)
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

    # Hierarchical MUVERA / Unfolder geometry
    parser.add_argument("--num_l1_bits", type=int, default=4)
    parser.add_argument("--num_l2_bits", type=int, default=1)
    parser.add_argument("--sketch_dim", type=int, default=64)
    parser.add_argument("--slot_code_dim", type=int, default=64)
    parser.add_argument("--unfolder_hidden_dim", type=int, default=192)
    parser.add_argument("--unmix_steps", type=int, default=2)
    parser.add_argument("--muvera_seed", type=int, default=42)

    parser.add_argument("--save_steps", type=int, default=5000)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--log_steps", type=int, default=20)
    parser.add_argument("--out_dir", type=str, default="checkpoints/p0_v4")
    parser.add_argument("--ckpt_prefix", type=str, default="p0_v4_muvera_sonar")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument(
        "--auto_resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically resume from latest valid checkpoint in --out_dir",
    )
    parser.add_argument(
        "--keep_last_ckpts",
        type=int,
        default=3,
        help="Keep only the N most recent step_* checkpoints in --out_dir (0 = keep all)",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default=None,
        help="Defaults to dataset_config.json (online) or configs/dataset_phase0_v4.json (offline)",
    )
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
    parser.add_argument("--hf_ckpt_repo", type=str, default=None)
    parser.add_argument("--emb_paths", nargs="*", default=None)
    parser.add_argument("--emb_dir", type=str, default="data/Basic_ZH/embs/hy-tmp")
    parser.add_argument("--parquet_path", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./embs")
    parser.add_argument("--download_cache_dir", type=str, default=None)
    parser.add_argument("--chunk_size", type=int, default=500000)
    parser.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--download_only_prefetch", action="store_true")

    # Loss weights
    parser.add_argument("--w_recon", type=float, default=2.5)
    parser.add_argument("--w_rel", type=float, default=2.0)
    parser.add_argument("--sonar_rel_boost", type=float, default=1.5)
    parser.add_argument("--w_cloud", type=float, default=1.0)
    parser.add_argument("--w_iso", type=float, default=1.0)
    parser.add_argument("--w_unif", type=float, default=0.5)
    parser.add_argument("--w_unfold_l1", type=float, default=2.0)
    parser.add_argument("--w_unfold_l2", type=float, default=1.5)
    parser.add_argument("--w_fde_ip", type=float, default=0.5)
    parser.add_argument("--w_momentum", type=float, default=0.3)
    parser.add_argument("--w_next", type=float, default=0.5)
    parser.add_argument("--dirichlet_alpha", type=float, default=1.0)
    parser.add_argument("--modality_drop_prob", type=float, default=0.15)
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
    )
    return parser


def run_phase0_v4_training(
    args: argparse.Namespace,
    sonar_teacher: Optional[FrozenSonarOnlineTeacherCUDA] = None,
) -> Dict[str, Any]:
    args.hf_ckpt_repo = (getattr(args, "hf_ckpt_repo", None) or "").strip() or None
    if not getattr(args, "config_file", None):
        if args.sonar_mode == "online":
            args.config_file = "dataset_config.json"
        else:
            args.config_file = (
                "configs/dataset_phase0_v4.json"
                if os.path.exists("configs/dataset_phase0_v4.json")
                or not os.path.exists("dataset_config_v4.json")
                else "dataset_config_v4.json"
            )
    elif args.config_file == "dataset_config_v4.json" and not os.path.exists(args.config_file):
        if os.path.exists("configs/dataset_phase0_v4.json"):
            args.config_file = "configs/dataset_phase0_v4.json"

    assert_colab_drive_mounted(args.out_dir)
    if args.data_source in ("gdrive",):
        assert_colab_drive_mounted(args.gdrive_dir)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("\n🔥 [Hardware] CUDA detected. Booting Phase 0 v4 MUVERA+SONAR Engine...")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("\n🍏 [Hardware] Apple Silicon MPS detected. Booting Phase 0 v4 Engine...")
    else:
        device = torch.device("cpu")
        print("\n🐢 [Hardware] CPU detected. Booting Phase 0 v4 Engine...")

    ds_config = load_optional_config(args.config_file) if args.config_file else {}
    if args.download_cache_dir is None:
        args.download_cache_dir = args.data_dir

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
        seq_dim = sonar_teacher.hidden_size
        base_dims = list(ds_config.get("emb_dims", [1024, 3584, 1792, 2048, 1792]))
        if len(base_dims) == 5:
            emb_dims = base_dims + [seq_dim]
        else:
            emb_dims = base_dims
    else:
        emb_dims = list(ds_config.get("emb_dims", [1024, 3584, 1792, 2048, 1792, 1024]))
        seq_dim = int(emb_dims[-1])

    muvera_partitioner = FixedMuveraSimHashPartitionerCUDA(
        seq_dim=seq_dim,
        num_l1_bits=args.num_l1_bits,
        num_l2_bits=args.num_l2_bits,
        sketch_dim=args.sketch_dim,
        seed=args.muvera_seed,
    ).to(device)

    dataloader, muvera_route_idx = build_phase0_v4_dataloader(args, ds_config=ds_config)
    dataloader = attach_chunk_download_router(dataloader, args.data_dir, args.download_cache_dir)
    if args.download_only_prefetch:
        dataloader = enable_download_only_prefetch(dataloader)
    elif not args.prefetch:
        dataloader = disable_chunk_prefetch(dataloader)

    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=args.d_model).to(device)
    god_encoder_v4 = HierarchicalGodEncoderV4CUDA(
        d_model=args.d_model,
        z_dim=args.z_dim,
        num_l1_buckets=muvera_partitioner.num_l1_buckets,
        num_l2_subbuckets=muvera_partitioner.num_l2_subbuckets,
        sketch_dim=args.sketch_dim,
        slot_code_dim=args.slot_code_dim,
        sphere_scale=args.sphere_scale,
    ).to(device)
    god_unfolder_v4 = HierarchicalGodUnfolderV4CUDA(
        z_dim=args.z_dim,
        num_l1_buckets=muvera_partitioner.num_l1_buckets,
        num_l2_subbuckets=muvera_partitioner.num_l2_subbuckets,
        sketch_dim=args.sketch_dim,
        hidden_dim=args.unfolder_hidden_dim,
        unmix_steps=args.unmix_steps,
    ).to(device)
    recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=args.z_dim, emb_dims=emb_dims).to(device)
    next_clause_head = AsymmetricNextClauseHeadCUDA(z_dim=args.z_dim).to(device)

    all_params = (
        list(fuser.parameters())
        + list(god_encoder_v4.parameters())
        + list(god_unfolder_v4.parameters())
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

    loss_weights = GodManifoldV4LossWeights(
        w_recon=args.w_recon,
        w_rel=args.w_rel,
        sonar_rel_boost=args.sonar_rel_boost,
        w_cloud=args.w_cloud,
        w_iso=args.w_iso,
        w_unif=args.w_unif,
        w_unfold_l1=args.w_unfold_l1,
        w_unfold_l2=args.w_unfold_l2,
        w_fde_ip=args.w_fde_ip,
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
    last_metrics: Dict[str, float] = {}
    final_dir: Optional[str] = None

    resume_dir = args.resume_from
    if not resume_dir and args.auto_resume:
        resume_dir = resolve_latest_phase0_v4_checkpoint(args.out_dir, args.ckpt_prefix)
        if resume_dir:
            print(f"[Auto-Resume] Found latest valid Phase 0 v4 checkpoint: {resume_dir}")

    if resume_dir and os.path.isdir(resume_dir):
        args.resume_from = resume_dir
        print(f"[Resume] Loading Phase 0 v4 state from {resume_dir}...")
        restored = load_phase0_v4_checkpoint(
            ckpt_dir=resume_dir,
            fuser=fuser,
            god_encoder_v4=god_encoder_v4,
            god_unfolder_v4=god_unfolder_v4,
            muvera_partitioner=muvera_partitioner,
            recon_heads=recon_heads,
            next_clause_head=next_clause_head,
            optimizer=optimizer,
            dataloader=dataloader,
            device=device,
        )
        global_step = restored["global_step"]
        running_z_mean = restored["z_mean"]
        running_z_std = restored["z_std"]
        last_health = restored["health_metrics"]

    rng = np.random.default_rng(42)

    try:
        stop_early = False
        for epoch in range(dataloader.current_epoch, args.epochs):
            if stop_early:
                break
            for _token_inputs, batch_embs, _attention_mask in dataloader:
                global_step += 1
                lr = cosine_warmup_lr_schedule(
                    global_step, args.lr, args.warmup_steps, args.total_steps
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                teacher_embs, bucket_targets, triplet_embs, triplet_buckets = (
                    prepare_v4_batch_and_triplets(
                        batch_embs=batch_embs,
                        dataloader=dataloader,
                        sonar_mode=args.sonar_mode,
                        partitioner=muvera_partitioner,
                        sonar_teacher=sonar_teacher,
                        device=device,
                        muvera_route_idx=muvera_route_idx,
                        triplet_batch_size=args.triplet_batch_size,
                        rng=rng,
                        sonar_batch_size=getattr(args, "sonar_batch_size", 128),
                    )
                )

                optimizer.zero_grad(set_to_none=True)

                amp_device_type = "cuda" if device.type == "cuda" else "cpu"
                with torch.autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp):
                    loss, metrics, aux = compute_god_v4_manifold_loss(
                        fuser=fuser,
                        god_encoder=god_encoder_v4,
                        god_unfolder=god_unfolder_v4,
                        recon_heads=recon_heads,
                        teacher_embs=teacher_embs,
                        bucket_targets=bucket_targets,
                        next_clause_head=next_clause_head,
                        triplet_teacher_embs=triplet_embs,
                        triplet_bucket_targets=triplet_buckets,
                        weights=loss_weights,
                        manifold_queue=manifold_queue,
                        enqueue_to_queue=(global_step >= max(15, args.warmup_steps // 10)),
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                last_metrics = metrics
                with torch.no_grad():
                    z_cur = aux["z_mean"].float()
                    batch_mean = z_cur.mean(dim=0)
                    batch_std = (
                        z_cur.std(dim=0, unbiased=True).clamp(min=1e-6)
                        if z_cur.shape[0] > 1
                        else torch.ones_like(running_z_std)
                    )
                    ema = 0.05 if global_step > 1 else 1.0
                    running_z_mean = (1.0 - ema) * running_z_mean + ema * batch_mean
                    running_z_std = (1.0 - ema) * running_z_std + ema * batch_std

                if args.log_steps > 0 and global_step % args.log_steps == 0:
                    print(
                        f"Epoch {epoch + 1} | Step {global_step} | LR {lr:.2e} | "
                        f"Loss {metrics['total_loss']:.4f} "
                        f"(Recon {metrics['loss_recon']:.3f} [cos={metrics['mean_teacher_recon_cos']:.3f}, "
                        f"sonar={metrics['sonar_recon_cos']:.3f}] | "
                        f"Rel {metrics['loss_rel']:.3f} | Cloud {metrics['loss_cloud']:.3f} | "
                        f"UnfL1 {metrics['loss_unfold_l1']:.3f} [cos={metrics['l1_active_cos']:.3f}, "
                        f"acc={metrics['l1_gate_acc']:.3f}] | "
                        f"UnfL2 {metrics['loss_unfold_l2']:.3f} [cos={metrics['l2_active_cos']:.3f}, "
                        f"acc={metrics['l2_gate_acc']:.3f}] | "
                        f"FDE {metrics['loss_fde_ip']:.3f} | Iso {metrics['loss_iso']:.3f})"
                    )

                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    z_eval_pool = manifold_queue.get()
                    last_health = evaluate_god_v4_health(
                        fuser=fuser,
                        god_encoder=god_encoder_v4,
                        god_unfolder=god_unfolder_v4,
                        recon_heads=recon_heads,
                        teacher_embs=teacher_embs,
                        bucket_targets=bucket_targets,
                        next_clause_head=next_clause_head,
                        triplet_teacher_embs=triplet_embs,
                        triplet_bucket_targets=triplet_buckets,
                        z_eval_pool=z_eval_pool,
                        dirichlet_alpha=args.dirichlet_alpha,
                        modality_drop_prob=args.modality_drop_prob,
                        sonar_rel_boost=args.sonar_rel_boost,
                    )
                    print(
                        f"  🩺 [Manifold v4 Health @ Step {global_step}] "
                        f"PR={last_health['participation_ratio']:.1f} | "
                        f"ReconCos={last_health['mean_teacher_recon_cos']:.3f} | "
                        f"SonarCos={last_health['sonar_recon_cos']:.3f} | "
                        f"L1Cos={last_health['l1_active_cos']:.3f} (Acc={last_health['l1_gate_acc']:.3f}) | "
                        f"L2Cos={last_health['l2_active_cos']:.3f} (Acc={last_health['l2_gate_acc']:.3f}) | "
                        f"RelSpearman={last_health['relational_spearman']:.3f}"
                    )

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    saved_dir = save_phase0_v4_checkpoint(
                        out_dir=args.out_dir,
                        prefix=args.ckpt_prefix,
                        step=global_step,
                        fuser=fuser,
                        god_encoder_v4=god_encoder_v4,
                        god_unfolder_v4=god_unfolder_v4,
                        muvera_partitioner=muvera_partitioner,
                        recon_heads=recon_heads,
                        next_clause_head=next_clause_head,
                        optimizer=optimizer,
                        dataloader=dataloader,
                        args=args,
                        z_mean_stat=running_z_mean,
                        z_std_stat=running_z_std,
                        health_metrics=last_health,
                    )
                    print(f"[Checkpoint] Saved Phase 0 v4 artifacts to {saved_dir}")
                    if args.hf_ckpt_repo:
                        mirror_v4_checkpoint_to_hf_hub(saved_dir, args.hf_ckpt_repo)
                    if args.keep_last_ckpts > 0:
                        pruned = prune_old_phase0_v4_checkpoints(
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

        final_dir = save_phase0_v4_checkpoint(
            out_dir=args.out_dir,
            prefix=args.ckpt_prefix,
            step=global_step,
            fuser=fuser,
            god_encoder_v4=god_encoder_v4,
            god_unfolder_v4=god_unfolder_v4,
            muvera_partitioner=muvera_partitioner,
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
            mirror_v4_checkpoint_to_hf_hub(final_dir, args.hf_ckpt_repo)
        if args.keep_last_ckpts > 0:
            prune_old_phase0_v4_checkpoints(args.out_dir, args.ckpt_prefix, args.keep_last_ckpts)
        print(f"🎉 Phase 0 v4 Training Complete! Final checkpoint: {final_dir}")

    except KeyboardInterrupt:
        print(f"\n[Interrupt] Saving emergency Phase 0 v4 checkpoint at step {global_step}...")
        emerg_dir = save_phase0_v4_checkpoint(
            out_dir=args.out_dir,
            prefix=args.ckpt_prefix,
            step=global_step,
            fuser=fuser,
            god_encoder_v4=god_encoder_v4,
            god_unfolder_v4=god_unfolder_v4,
            muvera_partitioner=muvera_partitioner,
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
            mirror_v4_checkpoint_to_hf_hub(emerg_dir, args.hf_ckpt_repo)
    except Exception as crash_err:
        if global_step > 0:
            print(
                f"\n⚠️ [Crash-Guard] Unexpected error at step {global_step}: {crash_err}\n"
                f"💾 Saving emergency Phase 0 v4 checkpoint before exiting..."
            )
            try:
                emerg_dir = save_phase0_v4_checkpoint(
                    out_dir=args.out_dir,
                    prefix=args.ckpt_prefix,
                    step=global_step,
                    fuser=fuser,
                    god_encoder_v4=god_encoder_v4,
                    god_unfolder_v4=god_unfolder_v4,
                    muvera_partitioner=muvera_partitioner,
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
                    mirror_v4_checkpoint_to_hf_hub(emerg_dir, args.hf_ckpt_repo)
            except Exception as save_err:
                print(f"[Crash-Guard] ❌ Failed to save emergency checkpoint: {save_err}")
        raise
    finally:
        if hasattr(dataloader, "close"):
            dataloader.close()

    return {
        "global_step": global_step,
        "final_dir": final_dir,
        "last_metrics": last_metrics,
        "last_health": last_health,
        "fuser": fuser,
        "god_encoder_v4": god_encoder_v4,
        "god_unfolder_v4": god_unfolder_v4,
        "muvera_partitioner": muvera_partitioner,
        "recon_heads": recon_heads,
        "next_clause_head": next_clause_head,
    }


def main():
    parser = get_phase0_v4_parser()
    args = parser.parse_args()
    run_phase0_v4_training(args)


if __name__ == "__main__":
    main()
