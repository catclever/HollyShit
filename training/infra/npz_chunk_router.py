import os
import shutil
import threading
import time
import zipfile
import zlib
from typing import Dict, Optional

import numpy as np

from training.data.alignment_dataloader import (
    is_valid_npz_archive,
    repair_gdrive_chunk_from_remote,
    resolve_gdrive_chunk_file,
    validate_npz_archive,
)
from training.infra.colab_drive_guard import (
    _cleanup_hf_download_metadata,
    _download_hf_dataset_chunk_file,
    assert_colab_drive_mounted,
)


# Bug Fix (Task 069):
# 1) Problem: When a Google Drive `.npz` file had mid-stream deflate/CRC corruption or truncated
#    EOF central directory, `load_npz_features_with_repair` repeatedly re-copied the same broken
#    Google Drive file to local NVMe 3 times before crashing with `RuntimeError: Failed to load npz
#    after retries ... BadZipFile: File is not a zip file` (as observed at Step 2260).
# 2) Method: Catch `(zipfile.BadZipFile, zlib.error, OSError, ValueError, KeyError, EOFError)` and,
#    when `data_source == "gdrive"` with `allow_gdrive_remote_repair` enabled, invoke
#    `repair_gdrive_chunk_from_remote` directly on retry so the corrupt cloud archive is atomically
#    replaced from ModelScope / Hugging Face and staged cleanly to NVMe.
# 3) Caveats: Persistent files in `gdrive_dir` and `local_npz_dir` remain strictly protected from
#    raw `os.remove`; Drive replacement happens exclusively via validated `.repair_*.tmp` + `os.replace`.
def load_npz_features_with_repair(
    loader,
    path: str,
    cand_name: Optional[str] = None,
    max_retries: int = 2,
) -> np.ndarray:
    attempt = 0
    last_err = None
    while attempt <= max_retries:
        try:
            return np.load(path)["features"]
        except (zipfile.BadZipFile, zlib.error, OSError, ValueError, KeyError, EOFError) as e:
            last_err = e
            attempt += 1
            if attempt > max_retries:
                break
            data_source = getattr(loader, "data_source", "ms")
            gdrive_dir = getattr(loader, "gdrive_dir", None)
            local_npz_dir = getattr(loader, "npz_dir", None)
            abs_p = os.path.abspath(path) if path else ""
            real_p = os.path.realpath(path) if path else ""
            is_protected_persistent = False
            if gdrive_dir:
                gd_abs = os.path.abspath(gdrive_dir)
                if (
                    abs_p == gd_abs
                    or abs_p.startswith(gd_abs + os.sep)
                    or real_p == gd_abs
                    or real_p.startswith(gd_abs + os.sep)
                ):
                    is_protected_persistent = True
            if data_source == "local" and local_npz_dir:
                loc_abs = os.path.abspath(local_npz_dir)
                if (
                    abs_p == loc_abs
                    or abs_p.startswith(loc_abs + os.sep)
                    or real_p == loc_abs
                    or real_p.startswith(loc_abs + os.sep)
                ):
                    is_protected_persistent = True

            if not is_protected_persistent:
                try:
                    if os.path.islink(path):
                        real_link = os.path.realpath(path)
                        os.remove(path)
                        if real_link and os.path.exists(real_link):
                            os.remove(real_link)
                    elif os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass

            if (
                cand_name
                and data_source == "gdrive"
                and gdrive_dir
                and getattr(loader, "allow_gdrive_remote_repair", True)
                and attempt >= 1
            ):
                file_map = getattr(loader, "_gdrive_file_map", None)
                broken_src: Optional[str] = None
                try:
                    broken_src = resolve_gdrive_chunk_file(
                        gdrive_dir,
                        cand_name,
                        file_map=file_map,
                        source_label="Google Drive",
                    )
                except FileNotFoundError:
                    broken_src = None

                # Force repair if gdrive_src is corrupt or if full-body np.load failed on retry:
                # note that repair_gdrive_chunk_from_remote skips overwriting dest_gdrive if valid,
                # so if broken_src passed header check yet failed full-body np.load, overwrite it
                # atomically by staging to a temp file and replacing broken_src after remote fetch.
                stage_dir = getattr(loader, "npz_dir", None) or getattr(loader, "cache_dir", None)
                eff_ms = (
                    getattr(loader, "ms_repo_id", None)
                    or getattr(loader, "_fallback_ms_repo_id", None)
                    or "catclever/emb_npy"
                )
                eff_hf = (
                    getattr(loader, "hf_repo_id", None)
                    or getattr(loader, "_fallback_hf_repo_id", None)
                    or "drunkencat/emb_npy"
                )
                path = repair_gdrive_chunk_from_remote(
                    gdrive_dir,
                    cand_name,
                    cache_dir=stage_dir,
                    ms_repo_id=eff_ms,
                    hf_repo_id=eff_hf,
                    file_map=file_map,
                    broken_gdrive_path=broken_src,
                )
                if (
                    broken_src
                    and os.path.abspath(path) != os.path.abspath(broken_src)
                    and os.path.isfile(path)
                ):
                    # Ensure full-body CRC corruption in broken_src is also replaced on Drive
                    assert_colab_drive_mounted(broken_src)
                    tmp_gd = f"{broken_src}.repair_{os.getpid()}_{threading.get_ident()}.tmp"
                    try:
                        shutil.copy2(path, tmp_gd)
                        validate_npz_archive(tmp_gd)
                        os.replace(tmp_gd, broken_src)
                    finally:
                        if os.path.exists(tmp_gd):
                            try:
                                os.remove(tmp_gd)
                            except OSError:
                                pass
            elif cand_name and hasattr(loader, "_resolve_npz_path"):
                path = loader._resolve_npz_path(cand_name)
            elif cand_name and data_source == "gdrive":
                if gdrive_dir:
                    src = resolve_gdrive_chunk_file(
                        gdrive_dir,
                        cand_name,
                        file_map=getattr(loader, "_gdrive_file_map", None),
                        source_label="Google Drive",
                    )
                    cache_dir = getattr(loader, "cache_dir", None) or "./datas"
                    staged = os.path.join(cache_dir, cand_name)
                    if os.path.abspath(src) != os.path.abspath(staged):
                        os.makedirs(os.path.dirname(staged), exist_ok=True)
                        shutil.copy2(src, staged)
                        path = staged
                    else:
                        path = src
                else:
                    raise
            elif cand_name and (data_source == "hf" or getattr(loader, "hf_repo_id", None)):
                cache_dir = getattr(loader, "cache_dir", None) or getattr(loader, "npz_dir", "./datas")
                path = _download_hf_dataset_chunk_file(
                    loader.hf_repo_id or "drunkencat/emb_npy",
                    cand_name,
                    local_dir=cache_dir,
                    cache_dir=cache_dir,
                )
                _cleanup_hf_download_metadata(path, [cache_dir, getattr(loader, "npz_dir", None)])
            elif cand_name and (data_source == "ms" or getattr(loader, "ms_repo_id", None)):
                from modelscope.hub.file_download import dataset_file_download

                path = dataset_file_download(
                    loader.ms_repo_id or "catclever/emb_npy", cand_name, cache_dir=loader.cache_dir
                )
            else:
                raise
    raise RuntimeError(f"Failed to load npz after retries: {path} | last_error={last_err}")


def attach_chunk_download_router(loader, local_data_dir: str, download_cache_dir: str):
    if not hasattr(loader, "models") or not hasattr(loader, "chunk_patterns"):
        return loader

    local_data_dir = os.path.abspath(local_data_dir)
    download_cache_dir = os.path.abspath(download_cache_dir)
    loader.npz_dir = local_data_dir
    loader.cache_dir = download_cache_dir
    _cand_locks: Dict[str, threading.Lock] = {}
    _cand_locks_guard = threading.Lock()
    _last_temp_cleanup_at = 0.0

    def _cleanup_stale_temp_artifacts(now_ts: Optional[float] = None, stale_seconds: int = 600):
        nonlocal _last_temp_cleanup_at
        if now_ts is None:
            now_ts = time.time()
        if now_ts - _last_temp_cleanup_at < 30:
            return
        _last_temp_cleanup_at = now_ts

        gdrive_dir_chk = getattr(loader, "gdrive_dir", None)
        gd_abs_chk = os.path.abspath(gdrive_dir_chk) if gdrive_dir_chk else None

        roots = {
            os.path.join(local_data_dir, "._____temp"),
            os.path.join(download_cache_dir, "._____temp"),
            os.path.join(local_data_dir, ".cache", "huggingface", "download"),
            os.path.join(download_cache_dir, ".cache", "huggingface", "download"),
            local_data_dir,
            download_cache_dir,
        }
        for root in roots:
            if not root or not os.path.exists(root):
                continue
            abs_r = os.path.abspath(root)
            if gd_abs_chk and (abs_r == gd_abs_chk or abs_r.startswith(gd_abs_chk + os.sep)):
                continue
            for dp, _, fs in os.walk(root, topdown=False):
                for fn in fs:
                    fp = os.path.join(dp, fn)
                    try:
                        age = now_ts - os.path.getmtime(fp)
                    except OSError:
                        continue
                    if age < stale_seconds:
                        continue
                    is_temp = (
                        fn.endswith(".incomplete")
                        or fn.endswith(".tmp")
                        or fn.endswith(".partial")
                        or ".tmp." in fn
                        or ".repair_" in fn
                    )
                    if is_temp:
                        try:
                            os.remove(fp)
                        except OSError:
                            pass

    def _get_cand_lock(cand_name: str) -> threading.Lock:
        with _cand_locks_guard:
            if cand_name not in _cand_locks:
                _cand_locks[cand_name] = threading.Lock()
            return _cand_locks[cand_name]

    def _resolve_npz_path(cand_name: str) -> str:
        _cleanup_stale_temp_artifacts()
        local_path = os.path.join(local_data_dir, cand_name)
        cand_lock = _get_cand_lock(cand_name)
        with cand_lock:
            data_source = getattr(loader, "data_source", "ms")
            hf_repo = getattr(loader, "hf_repo_id", None)
            ms_repo = getattr(loader, "ms_repo_id", None)
            gdrive_dir = getattr(loader, "gdrive_dir", None)

            # Bug Fix (Task 069):
            # 1) Problem: Cached NVMe hits (`os.path.exists(local_path)`) and Google Drive sources
            #    were returned/copied without validating `.npz` ZIP central-directory & `.npy` header
            #    integrity, letting truncated files poison local cache and crash `--no-prefetch` runs.
            # 2) Method: Validate cached `local_path` (removing corrupt NVMe copies unless inside
            #    `gdrive_dir`), validate `gdrive_src` via `validate_npz_archive`, and trigger
            #    `repair_gdrive_chunk_from_remote` whenever a Google Drive chunk is missing or corrupt.
            # 3) Caveats: `data_source == "local"` originals and healthy `gdrive_dir` files are never
            #    deleted or modified.
            if os.path.exists(local_path):
                if data_source == "local" or is_valid_npz_archive(local_path):
                    return local_path
                is_inside_gdrive = False
                if gdrive_dir:
                    gd_abs = os.path.abspath(gdrive_dir)
                    lp_abs = os.path.abspath(local_path)
                    lp_real = os.path.realpath(local_path)
                    if (
                        lp_abs == gd_abs
                        or lp_abs.startswith(gd_abs + os.sep)
                        or lp_real == gd_abs
                        or lp_real.startswith(gd_abs + os.sep)
                    ):
                        is_inside_gdrive = True
                if not is_inside_gdrive:
                    try:
                        os.remove(local_path)
                    except OSError:
                        pass

            if data_source == "gdrive":
                if not gdrive_dir:
                    raise ValueError("[attach_chunk_download_router] loader.data_source 为 'gdrive' 但未配置 gdrive_dir")
                file_map = getattr(loader, "_gdrive_file_map", None)
                if file_map is None:
                    file_map = {}
                    loader._gdrive_file_map = file_map
                broken_src: Optional[str] = None
                try:
                    gdrive_src = resolve_gdrive_chunk_file(
                        gdrive_dir,
                        cand_name,
                        file_map=file_map,
                        source_label="Google Drive",
                    )
                    broken_src = gdrive_src
                    validate_npz_archive(gdrive_src)
                except (
                    FileNotFoundError,
                    zipfile.BadZipFile,
                    zlib.error,
                    OSError,
                    ValueError,
                    KeyError,
                    EOFError,
                ):
                    if getattr(loader, "allow_gdrive_remote_repair", True):
                        eff_ms = (
                            ms_repo
                            or getattr(loader, "_fallback_ms_repo_id", None)
                            or "catclever/emb_npy"
                        )
                        eff_hf = (
                            hf_repo
                            or getattr(loader, "_fallback_hf_repo_id", None)
                            or "drunkencat/emb_npy"
                        )
                        return repair_gdrive_chunk_from_remote(
                            gdrive_dir,
                            cand_name,
                            cache_dir=local_data_dir,
                            ms_repo_id=eff_ms,
                            hf_repo_id=eff_hf,
                            file_map=file_map,
                            broken_gdrive_path=broken_src,
                        )
                    raise

                if os.path.abspath(gdrive_src) == os.path.abspath(local_path):
                    return local_path
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                shutil.copy2(gdrive_src, local_path)
                validate_npz_archive(local_path)
                downloaded_path = local_path
            elif data_source == "hf" or (data_source is None and hf_repo):
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                last_err = None
                downloaded_path = None
                for _retry in range(3):
                    try:
                        downloaded_path = _download_hf_dataset_chunk_file(
                            hf_repo or "drunkencat/emb_npy",
                            cand_name,
                            local_dir=local_data_dir,
                            cache_dir=download_cache_dir,
                        )
                        break
                    except Exception as e:
                        last_err = e
                        time.sleep(0.5)
                if downloaded_path is None:
                    raise last_err
                downloaded_path = os.path.abspath(downloaded_path)
                _cleanup_hf_download_metadata(
                    local_path, [local_data_dir, download_cache_dir]
                )
            elif data_source == "ms" or (data_source is None and ms_repo):
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                from modelscope.hub.file_download import dataset_file_download

                last_err = None
                downloaded_path = None
                for _retry in range(3):
                    try:
                        downloaded_path = dataset_file_download(
                            ms_repo or "catclever/emb_npy", cand_name, cache_dir=download_cache_dir
                        )
                        break
                    except FileNotFoundError as e:
                        last_err = e
                        time.sleep(0.5)
                if downloaded_path is None:
                    raise last_err
                downloaded_path = os.path.abspath(downloaded_path)
            else:
                # Bug Fix (Task 068):
                # 1) Problem: Local mode previously fell through to `os.replace(downloaded_path, local_path)`,
                #    moving persistent flat/nested files and failing on nested ModelScope directories.
                # 2) Method: Reuse `loader._local_file_map` and return `resolve_gdrive_chunk_file(...)` directly.
                # 3) Caveats: Early return guarantees persistent local originals are never moved or deleted.
                local_map = getattr(loader, "_local_file_map", None)
                if local_map is None:
                    local_map = {}
                    loader._local_file_map = local_map
                return resolve_gdrive_chunk_file(
                    local_data_dir,
                    cand_name,
                    file_map=local_map,
                    source_label="local",
                )

            if downloaded_path != os.path.abspath(local_path):
                is_link = os.path.islink(downloaded_path)
                real_src = os.path.realpath(downloaded_path) if is_link else None
                if is_link:
                    try:
                        os.remove(downloaded_path)
                    except OSError:
                        pass
                    if not real_src or not os.path.exists(real_src):
                        raise FileNotFoundError(
                            f"Broken HF cache symlink {downloaded_path} -> {real_src}"
                        )
                    try:
                        os.replace(real_src, local_path)
                    except OSError:
                        shutil.copy2(real_src, local_path)
                        try:
                            os.remove(real_src)
                        except OSError:
                            pass
                else:
                    try:
                        os.replace(downloaded_path, local_path)
                    except OSError:
                        shutil.copy2(downloaded_path, local_path)
                        try:
                            os.remove(downloaded_path)
                        except OSError:
                            pass
                _cleanup_hf_download_metadata(
                    downloaded_path, [local_data_dir, download_cache_dir]
                )
            return local_path

    loader._resolve_npz_path = _resolve_npz_path
    return loader


def disable_chunk_prefetch(loader):
    if not hasattr(loader, "chunk_bounds") or not hasattr(loader, "macro_chunk_indices"):
        return loader

    try:
        if hasattr(loader, "stop_event"):
            loader.stop_event.set()
        if hasattr(loader, "_drain_and_cleanup_prefetch_queue"):
            loader._drain_and_cleanup_prefetch_queue()
        if hasattr(loader, "prefetch_thread") and loader.prefetch_thread.is_alive():
            loader.prefetch_thread.join(timeout=2.0)
        if hasattr(loader, "_drain_and_cleanup_prefetch_queue"):
            loader._drain_and_cleanup_prefetch_queue()
    except Exception:
        pass

    def _load_payload_sync(macro_ptr):
        if macro_ptr >= len(loader.macro_chunk_indices):
            return None
        chunk_idx = loader.macro_chunk_indices[macro_ptr]
        start_idx, end_idx = loader.chunk_bounds[chunk_idx]
        cur_chunk_size = end_idx - start_idx
        active_chunk_embs = []
        cached_paths = []
        for model_name in loader.models:
            pattern = loader.chunk_patterns.get(
                model_name, f"{model_name}_chunk_{{start:07d}}_{{end:07d}}.npz"
            )
            model_end = loader._per_model_bounds.get(model_name, {}).get(start_idx, end_idx)
            cand_name = pattern.format(start=start_idx, end=model_end)
            if hasattr(loader, "_resolve_npz_path"):
                path = loader._resolve_npz_path(cand_name)
            else:
                path = os.path.join(loader.npz_dir, cand_name)
            arr = load_npz_features_with_repair(loader, path, cand_name=cand_name)
            if arr.shape[0] > cur_chunk_size:
                arr = arr[:cur_chunk_size]
            active_chunk_embs.append(arr)
            cached_paths.append(path)

        eff_chunk_rows = (
            min(cur_chunk_size, *(int(a.shape[0]) for a in active_chunk_embs))
            if active_chunk_embs
            else cur_chunk_size
        )
        if eff_chunk_rows < cur_chunk_size:
            active_chunk_embs = [a[:eff_chunk_rows] for a in active_chunk_embs]

        if loader.shuffle and eff_chunk_rows > 1:
            rng = np.random.default_rng(loader.seed + macro_ptr + loader.current_epoch)
            if getattr(loader, "pair_shuffle", False) and eff_chunk_rows >= 2:
                n_pairs = eff_chunk_rows // 2
                pairs = np.arange(n_pairs * 2).reshape(n_pairs, 2)
                perm = rng.permutation(n_pairs)
                shuffled_pairs = pairs[perm].reshape(-1)
                if eff_chunk_rows % 2 == 1:
                    active_micro_indices = np.concatenate(
                        [shuffled_pairs, np.array([eff_chunk_rows - 1], dtype=shuffled_pairs.dtype)]
                    )
                else:
                    active_micro_indices = shuffled_pairs
            else:
                active_micro_indices = np.arange(eff_chunk_rows)
                rng.shuffle(active_micro_indices)
        else:
            active_micro_indices = np.arange(eff_chunk_rows)

        return {
            "embs": active_chunk_embs,
            "micro_indices": active_micro_indices,
            "global_start": start_idx,
            "macro_idx_ptr": macro_ptr,
            "cached_paths": cached_paths,
        }

    def _start_prefetching_sync(start_macro_ptr):
        loader._sync_next_macro_ptr = start_macro_ptr

    def _pop_next_chunk_sync():
        if loader.auto_cleanup and getattr(loader, "_prev_chunk_paths", []):
            loader._cleanup_cached_files(loader._prev_chunk_paths)
            loader._prev_chunk_paths = []
        if not hasattr(loader, "_sync_next_macro_ptr"):
            loader._sync_next_macro_ptr = getattr(loader, "active_macro_idx_ptr", 0)
        payload = _load_payload_sync(loader._sync_next_macro_ptr)
        if payload is None:
            raise StopIteration
        loader.active_chunk_embs = payload["embs"]
        loader.active_micro_indices = payload["micro_indices"]
        loader.active_global_start = payload["global_start"]
        loader.active_macro_idx_ptr = payload["macro_idx_ptr"]
        loader.active_micro_ptr = 0
        loader._prev_chunk_paths = payload.get("cached_paths", [])
        loader._sync_next_macro_ptr += 1
        if not hasattr(loader, "emb_dims"):
            loader.emb_dims = [arr.shape[-1] for arr in loader.active_chunk_embs]
            print(f"[DataLoader] 自动侦测到多路特征维度: {loader.emb_dims}")

    loader._start_prefetching = _start_prefetching_sync
    loader._pop_next_chunk = _pop_next_chunk_sync
    return loader


def enable_download_only_prefetch(loader):
    return disable_chunk_prefetch(loader)
