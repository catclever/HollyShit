import glob
import json
import math
import os
import re
import shutil
import tempfile
import threading
from typing import List, Optional, Sequence


def is_colab_drive_mounted(
    mount_root: str = "/content/drive",
    mounts_file: str = "/proc/mounts",
) -> bool:
    """
    Returns True iff `mount_root` is actively mounted as a filesystem (`os.path.ismount`
    or `mounts_file` contains a mountpoint equal to `mount_root` or under `mount_root + "/"`).
    """
    if not mount_root:
        return False
    norm_root = os.path.abspath(mount_root).rstrip("/") or "/"
    real_root = os.path.realpath(mount_root).rstrip("/") or "/"
    root_variants = {norm_root, real_root}

    try:
        if os.path.exists(mount_root) and os.path.ismount(mount_root):
            return True
    except OSError:
        pass

    if mounts_file and os.path.isfile(mounts_file):
        try:
            with open(mounts_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    mp = parts[1].replace("\\040", " ").rstrip("/") or "/"
                    for r in root_variants:
                        if mp == r or mp.startswith(r + "/"):
                            return True
        except OSError:
            pass

    return False


def _collect_resolved_target_paths(target_path: str) -> List[str]:
    """
    Collects `abspath(target_path)`, `realpath(target_path)`, and resolved targets for any
    symlinked ancestor component (including dangling/broken symlinks whose leaf directories
    do not exist yet, e.g. `checkpoints -> /content/drive/MyDrive/...` before `p0_v3` exists).
    """
    abs_target = os.path.abspath(target_path)
    candidates = [abs_target, os.path.realpath(abs_target)]

    cur = abs_target
    suffix_parts: List[str] = []
    while cur and cur != os.path.dirname(cur):
        if os.path.islink(cur):
            try:
                raw_link = os.readlink(cur)
                link_abs = (
                    os.path.abspath(raw_link)
                    if os.path.isabs(raw_link)
                    else os.path.abspath(os.path.join(os.path.dirname(cur), raw_link))
                )
                joined_abs = (
                    os.path.abspath(os.path.join(link_abs, *reversed(suffix_parts)))
                    if suffix_parts
                    else link_abs
                )
                candidates.extend(
                    [link_abs, os.path.realpath(cur), joined_abs, os.path.realpath(joined_abs)]
                )
            except OSError:
                pass
        suffix_parts.append(os.path.basename(cur))
        cur = os.path.dirname(cur)

    # Deduplicate while preserving order
    seen = set()
    ordered: List[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


def assert_colab_drive_mounted(
    target_path: str,
    mount_root: str = "/content/drive",
    mounts_file: str = "/proc/mounts",
) -> None:
    """
    Hard safety gate preventing silent checkpoint loss on unmounted Colab runtimes:
    If `target_path` (or any symlink ancestor's resolved target) points inside `mount_root`,
    verifies `is_colab_drive_mounted(mount_root, mounts_file=mounts_file)` and immediately
    raises `RuntimeError` if `mount_root` is NOT mounted.
    """
    if not target_path or not mount_root:
        return

    norm_root = os.path.abspath(mount_root).rstrip("/") or "/"
    real_root = os.path.realpath(mount_root).rstrip("/") or "/"
    root_variants = {norm_root, real_root}

    resolved_candidates = _collect_resolved_target_paths(target_path)
    matched_drive_paths: List[str] = []
    for cand in resolved_candidates:
        cand_norm = cand.rstrip("/") or "/"
        for r in root_variants:
            if cand_norm == r or cand_norm.startswith(r + "/"):
                matched_drive_paths.append(cand)
                break

    if not matched_drive_paths:
        return

    if not is_colab_drive_mounted(mount_root=mount_root, mounts_file=mounts_file):
        raise RuntimeError(
            f"❌ [Colab Mount Guard] 致命安全拦截：目标路径 {target_path!r} "
            f"(解析路径: {matched_drive_paths[0]!r}) 指向 Google Drive 挂载区 {mount_root!r}，"
            f"但检测到 {mount_root!r} 当前并未挂载！(os.path.ismount 与 {mounts_file} 均未命中)\n"
            f"👉 已拒绝在 Colab 容器本地临时 SSD 创建伪目录写入权重（断开运行时将导致权重永久丢失）。\n"
            f"👉 解决方法：请先在 Colab 单元格执行 `from google.colab import drive; drive.mount('/content/drive')` 并完成授权！"
        )


def _get_hf_token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    tok = tok.strip()
    return tok if tok else None


def _cleanup_hf_download_metadata(file_path: str, roots: Sequence[Optional[str]]) -> None:
    if not file_path:
        return
    abs_p = os.path.abspath(file_path)
    seen_roots = set()
    for root in roots:
        if not root:
            continue
        abs_root = os.path.abspath(root)
        if abs_root in seen_roots:
            continue
        seen_roots.add(abs_root)
        prefix = abs_root.rstrip(os.sep) + os.sep
        if not abs_p.startswith(prefix):
            continue
        rel = os.path.relpath(abs_p, abs_root)
        dl_meta_dir = os.path.join(
            abs_root, ".cache", "huggingface", "download", os.path.dirname(rel)
        )
        base_fn = os.path.basename(rel)
        if not os.path.isdir(dl_meta_dir):
            continue
        try:
            for fn in os.listdir(dl_meta_dir):
                is_match = fn in {
                    f"{base_fn}.metadata",
                    f"{base_fn}.incomplete",
                    f"{base_fn}.lock",
                } or (
                    fn.startswith(base_fn + ".")
                    and fn.endswith((".metadata", ".incomplete", ".lock"))
                )
                if is_match:
                    try:
                        os.remove(os.path.join(dl_meta_dir, fn))
                    except OSError:
                        pass
        except OSError:
            pass


def _download_hf_dataset_chunk_file(
    repo_id: str,
    filename: str,
    local_dir: str,
    cache_dir: Optional[str] = None,
) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError("请安装 huggingface_hub: pip install huggingface_hub")

    hf_token = _get_hf_token()
    os.makedirs(local_dir, exist_ok=True)
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=local_dir,
            token=hf_token,
        )
    except TypeError:
        fallback_cache = cache_dir or local_dir
        os.makedirs(fallback_cache, exist_ok=True)
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=fallback_cache,
            token=hf_token,
        )


def mirror_checkpoint_to_hf_hub(
    ckpt_dir: str,
    hf_ckpt_repo: Optional[str],
    include_optimizer: bool = False,
    subfolder_prefix: str = "p0_v3",
    stage_label: Optional[str] = None,
) -> bool:
    """
    Mirrors a saved checkpoint directory to a private Hugging Face model repository
    under `<subfolder_prefix>/<basename(ckpt_dir)>`. Non-fatal on network/API errors
    so training never crashes.
    """
    if not hf_ckpt_repo or not hf_ckpt_repo.strip():
        return False
    repo_id = hf_ckpt_repo.strip()
    prefix_clean = (subfolder_prefix or "p0_v3").strip().strip("/")
    eff_label = stage_label or {
        "p0_v3": "Phase 0 v3",
        "p0_v4": "Phase 0 v4",
        "p1_v2": "Phase 1 v2",
    }.get(prefix_clean, prefix_clean or "checkpoint")
    try:
        from huggingface_hub import HfApi

        hf_token = _get_hf_token()
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        folder_name = os.path.basename(os.path.normpath(ckpt_dir))
        path_in_repo = f"{prefix_clean}/{folder_name}" if prefix_clean else folder_name
        ignore_patterns = [] if include_optimizer else ["optimizer.pt"]
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=ckpt_dir,
            path_in_repo=path_in_repo,
            ignore_patterns=ignore_patterns,
        )
        print(
            f"[HF-Backup] ☁️ Mirrored {eff_label} checkpoint to https://huggingface.co/{repo_id}/tree/main/{path_in_repo}"
        )
        return True
    except Exception as e:
        print(f"[HF-Backup] ⚠️ Failed to mirror checkpoint {ckpt_dir} to {repo_id}: {e}")
        return False


def cosine_warmup_lr_schedule(
    step: int,
    max_lr: float,
    warmup_steps: int,
    total_steps: int = 100000,
    min_lr_ratio: float = 0.1,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (float(step) / float(warmup_steps))
    if total_steps <= warmup_steps:
        return max_lr
    progress = min(max(float(step - warmup_steps) / float(total_steps - warmup_steps), 0.0), 1.0)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor)


def load_optional_config(config_file: str) -> dict:
    if not config_file:
        return {}
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")
    with open(config_file, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path_maybe_relative(path_value: str, base_dir: str) -> str:
    if not path_value:
        return path_value
    if os.path.isabs(path_value):
        return path_value
    candidate = os.path.join(base_dir, path_value)
    if os.path.exists(candidate):
        return candidate
    return path_value


# Bug Fix (Task 070):
# 1) Problem: Unlike Phase 0 v3 (`embedding_only=True`), Phase 1 v2 (and Phase 0 v4 online mode)
#    requires the aligned clause text Parquet (`chunked_mixed_omni.parquet`), which may reside under
#    `/content/drive/MyDrive/hollyshit/data` or a remote dataset repo rather than the container working directory.
# 2) Method: Check direct `parquet_path` first, search candidate Drive/local data directories for
#    `os.path.basename(parquet_path)`, and if still missing, attempt remote fetch from ModelScope
#    (`catclever/emb_npy`) -> Hugging Face (`drunkencat/emb_npy`) with `assert_colab_drive_mounted`
#    and atomic `.tmp` + `os.replace` write-back.
# 3) Caveats: Never swallows `[Colab Mount Guard]` `RuntimeError`; on benign offline/missing-remote
#    errors, logs a concise warning and returns `parquet_path` for `Phase1_ChunkedNpzDataLoader` validation.
def resolve_or_fetch_parquet_path(parquet_path: str, args, ds_config: Optional[dict]) -> str:
    ds_config = ds_config or {}
    if parquet_path and os.path.isfile(parquet_path) and os.path.getsize(parquet_path) > 0:
        return parquet_path

    cfg_rel = ds_config.get("parquet_path", "data/Basic_ZH/chunked_mixed_omni.parquet")
    base_name = os.path.basename(parquet_path or cfg_rel or "chunked_mixed_omni.parquet")

    search_roots: List[str] = ["/content/drive/MyDrive/hollyshit/data"]
    gdrive_dir = getattr(args, "gdrive_dir", None) if args is not None else None
    if gdrive_dir:
        search_roots.append(gdrive_dir)
        gd_parent = os.path.dirname(os.path.abspath(gdrive_dir.rstrip("/")))
        if gd_parent:
            search_roots.append(os.path.join(gd_parent, "data"))
            search_roots.append(gd_parent)
    data_dir = getattr(args, "data_dir", None) if args is not None else None
    if data_dir:
        search_roots.append(data_dir)
    search_roots.append(os.path.abspath("data"))

    seen_roots = set()
    for root in search_roots:
        if not root:
            continue
        abs_r = os.path.abspath(root)
        if abs_r in seen_roots or not os.path.isdir(abs_r):
            continue
        seen_roots.add(abs_r)

        direct_cands = [
            os.path.join(abs_r, base_name),
            os.path.join(abs_r, "Basic_ZH", base_name),
            os.path.join(abs_r, "data", "Basic_ZH", base_name),
        ]
        for dc in direct_cands:
            if os.path.isfile(dc) and os.path.getsize(dc) > 0:
                print(f"[Data] Resolved existing Parquet corpus at: {dc}")
                return dc

        for hit in glob.glob(os.path.join(abs_r, "**", base_name), recursive=True):
            if os.path.isfile(hit) and os.path.getsize(hit) > 0:
                print(f"[Data] Resolved existing Parquet corpus at: {hit}")
                return os.path.abspath(hit)

    eff_ms_repo = (
        (getattr(args, "ms_repo_id", None) if args is not None else None)
        or ds_config.get("modelscope_repo_id")
        or "catclever/emb_npy"
    ).strip()
    eff_hf_repo = (
        (getattr(args, "hf_repo_id", None) if args is not None else None)
        or ds_config.get("huggingface_repo_id")
        or "drunkencat/emb_npy"
    ).strip()

    remote_candidates: List[str] = []
    for rc in (
        cfg_rel.replace("\\", "/").lstrip("/"),
        re.sub(r"^data/", "", cfg_rel.replace("\\", "/").lstrip("/")),
        f"Basic_ZH/{base_name}",
        f"data/Basic_ZH/{base_name}",
        base_name,
    ):
        if rc and rc not in remote_candidates:
            remote_candidates.append(rc)

    stage_base = (
        (getattr(args, "download_cache_dir", None) if args is not None else None)
        or (getattr(args, "data_dir", None) if args is not None else None)
        or tempfile.gettempdir()
    )
    work_dir = os.path.join(
        os.path.abspath(stage_base),
        f"_parquet_fetch_{os.getpid()}_{threading.get_ident()}",
    )

    dl_path: Optional[str] = None
    try:
        os.makedirs(work_dir, exist_ok=True)
        # 1. Probe ModelScope first
        try:
            from modelscope.hub.api import HubApi
            from modelscope.hub.file_download import dataset_file_download

            ms_cands = list(remote_candidates)
            try:
                ms_api = HubApi()
                ms_tok = (
                    os.environ.get("MODELSCOPE_API_TOKEN")
                    or os.environ.get("MS_TOKEN")
                    or ""
                ).strip()
                if ms_tok:
                    try:
                        ms_api.login(ms_tok)
                    except Exception:
                        pass
                repo_items = ms_api.get_dataset_files(eff_ms_repo, recursive=True)
                repo_paths = [
                    it.get("Path", it.get("Name", "")).replace("\\", "/").lstrip("/")
                    for it in repo_items
                ]
                matched_ms = [
                    rp for rp in repo_paths if os.path.basename(rp) == base_name or rp in ms_cands
                ]
                ms_cands = matched_ms if matched_ms else []
            except Exception:
                pass

            for rc in ms_cands:
                try:
                    cand_dl = dataset_file_download(eff_ms_repo, rc, cache_dir=work_dir)
                    if cand_dl and os.path.isfile(cand_dl) and os.path.getsize(cand_dl) > 0:
                        dl_path = cand_dl
                        break
                except Exception:
                    continue
        except Exception:
            pass

        # 2. Fallback to Hugging Face Hub
        if dl_path is None:
            try:
                from huggingface_hub import HfApi

                hf_cands = list(remote_candidates)
                try:
                    hf_files = [
                        rf.replace("\\", "/").lstrip("/")
                        for rf in HfApi(token=_get_hf_token()).list_repo_files(
                            repo_id=eff_hf_repo, repo_type="dataset"
                        )
                    ]
                    matched_hf = [
                        rf for rf in hf_files if os.path.basename(rf) == base_name or rf in hf_cands
                    ]
                    hf_cands = matched_hf if matched_hf else []
                except Exception:
                    pass

                for rc in hf_cands:
                    try:
                        cand_dl = _download_hf_dataset_chunk_file(
                            eff_hf_repo, rc, local_dir=work_dir, cache_dir=work_dir
                        )
                        if cand_dl and os.path.isfile(cand_dl) and os.path.getsize(cand_dl) > 0:
                            dl_path = cand_dl
                            break
                    except Exception:
                        continue
            except Exception:
                pass

        if dl_path is not None and parquet_path:
            real_dl = os.path.realpath(dl_path) if os.path.islink(dl_path) else os.path.abspath(dl_path)
            assert_colab_drive_mounted(parquet_path)
            dest_abs = os.path.abspath(parquet_path)
            os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
            tmp_dest = f"{dest_abs}.fetch_{os.getpid()}_{threading.get_ident()}.tmp"
            try:
                shutil.copy2(real_dl, tmp_dest)
                if os.path.getsize(tmp_dest) <= 0:
                    raise ValueError(f"Fetched empty Parquet file: {tmp_dest}")
                os.replace(tmp_dest, dest_abs)
            finally:
                if os.path.exists(tmp_dest):
                    try:
                        os.remove(tmp_dest)
                    except OSError:
                        pass
            print(f"[Data] ✅ Auto-fetched Parquet corpus to: {dest_abs}")
            return dest_abs
    except RuntimeError as rt_err:
        if "[Colab Mount Guard]" in str(rt_err):
            raise
        print(f"[Data] ⚠️ Remote Parquet probe skipped ({rt_err}); keeping path: {parquet_path}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"[Data] ⚠️ Parquet corpus not found locally or in remote dataset repos ({base_name}); "
        f"keeping target path: {parquet_path}"
    )
    return parquet_path
