"""Shared cloud training infrastructure helpers for HollyShit."""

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

__all__ = [
    "is_colab_drive_mounted",
    "_collect_resolved_target_paths",
    "assert_colab_drive_mounted",
    "_get_hf_token",
    "_cleanup_hf_download_metadata",
    "_download_hf_dataset_chunk_file",
    "mirror_checkpoint_to_hf_hub",
    "cosine_warmup_lr_schedule",
    "load_optional_config",
    "resolve_path_maybe_relative",
    "load_npz_features_with_repair",
    "attach_chunk_download_router",
    "enable_download_only_prefetch",
    "disable_chunk_prefetch",
]
