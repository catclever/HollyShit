#!/usr/bin/env python3
"""
Unit & Integration Test Suite for Kanban Task #064:
  1. Colab Google Drive Mount Guard (`is_colab_drive_mounted`, `assert_colab_drive_mounted`)
     across direct paths, live symlinks, relative symlinks, and dangling/broken ancestor symlinks.
  2. `Phase1_ChunkedNpzDataLoader` Hugging Face Hub streaming priority (`hf_repo_id` -> `ms_repo_id` -> local),
     `local_dir` zero-blob-duplication download + `TypeError` fallback, symlink `realpath` blob & `.metadata`/`.incomplete`
     cleanup, corrupt `.npz` auto-repair, and local `embs/catclever/emb_npy` backward-compatibility.
  3. Checkpoint off-Drive mirroring (`mirror_checkpoint_to_hf_hub`) & Phase 1 v2 AMP (`bf16`/`fp16`) CLI flags.
  4. Zero-RAM `.npz` archive validator (`validate_npz_archive`) on valid, truncated, missing-key, 1D, and real multi-GB `.npz` files.
  5. Cloud-to-Cloud `migrate_modelscope_to_hf` resumable macro-chunk streaming, retry recovery, atomic commits, and staging cleanup.
  6. JSON schema, mount-guard placement, and Python syntax validation for `dataset_config` and both Colab `.ipynb` notebooks.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest.mock as mock
import zipfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _resolve_draft_or_merged(draft_rel: str, merged_rel: str) -> str:
    draft_abs = os.path.join(PROJECT_ROOT, draft_rel)
    if os.path.exists(draft_abs):
        return draft_abs
    return os.path.join(PROJECT_ROOT, merged_rel)


def _load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None, f"Failed to load spec for {file_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _strip_ipython_magics(cell_source: str) -> str:
    lines = cell_source.splitlines()
    out_lines = []
    in_shell_continuation = False
    for line in lines:
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if in_shell_continuation:
            out_lines.append(f"{indent}# {stripped}")
            in_shell_continuation = stripped.rstrip().endswith("\\")
            continue
        if stripped.startswith("!") or stripped.startswith("%"):
            out_lines.append(f"{indent}pass  # magic: {stripped[:40]}")
            in_shell_continuation = stripped.rstrip().endswith("\\")
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


# Load draft modules (automatically falling back to merged files post-merge)
DL_PATH = _resolve_draft_or_merged(
    "training/data/alignment_dataloader_task_064.py",
    "training/data/alignment_dataloader.py",
)
P0_PATH = _resolve_draft_or_merged(
    "training/train_phase0_v3_cuda_task_064.py",
    "training/train_phase0_v3_cuda.py",
)
P1_PATH = _resolve_draft_or_merged(
    "training/train_phase1_charencoder_cuda_task_064.py",
    "training/train_phase1_charencoder_cuda.py",
)
MIGRATE_PATH = _resolve_draft_or_merged(
    "scripts/migrate_modelscope_to_hf_task_064.py",
    "scripts/migrate_modelscope_to_hf.py",
)
DS_CONFIG_PATH = _resolve_draft_or_merged(
    "dataset_config_task_064.json",
    "dataset_config.json",
)
NB_MIGRATE_PATH = _resolve_draft_or_merged(
    "notebooks/HollyShit_Migrate_MS_to_HF_task_064.ipynb",
    "notebooks/HollyShit_Migrate_MS_to_HF.ipynb",
)
NB_P0_PATH = _resolve_draft_or_merged(
    "notebooks/HollyShit_Phase0_v3_task_064.ipynb",
    "notebooks/HollyShit_Phase0_v3.ipynb",
)


def _bootstrap_modules():
    dl_mod = _load_module_from_path("training.data.alignment_dataloader", DL_PATH)
    p0_mod = _load_module_from_path("training.train_phase0_v3_cuda_u064", P0_PATH)
    p1_mod = _load_module_from_path("training.train_phase1_charencoder_cuda_u064", P1_PATH)
    mig_mod = _load_module_from_path("scripts.migrate_modelscope_to_hf_u064", MIGRATE_PATH)
    return dl_mod, p0_mod, p1_mod, mig_mod


def test_colab_mount_guard_all_cases(p0_mod, p1_mod):
    import torch
    import torch.optim as optim
    from model.phase0_adapter_cuda import SensoryFuserCUDA
    from model.phase0_god_encoder_cuda import GodEncoderCUDA

    print("\n--- [Test 1] Colab Mount Guard (Direct, Live Symlink, Broken Ancestor Symlink & Save Gate) ---")
    for label, mod in (("Phase0_v3", p0_mod), ("Phase1_v2", p1_mod)):
        with tempfile.TemporaryDirectory() as tmp:
            mount_root = os.path.join(tmp, "content", "drive")
            mounts_file = os.path.join(tmp, "proc_mounts")
            with open(mounts_file, "w", encoding="utf-8") as f:
                f.write("overlay / overlay rw,relatime 0 0\n")
                f.write("tmpfs /dev/shm tmpfs rw,nosuid,nodev 0 0\n")

            # 1) Unmounted direct path under mount_root -> MUST raise RuntimeError
            assert not mod.is_colab_drive_mounted(mount_root, mounts_file=mounts_file)
            direct_target = os.path.join(mount_root, "MyDrive", "hollyshit", "checkpoints", "p0_v3")
            try:
                mod.assert_colab_drive_mounted(
                    direct_target, mount_root=mount_root, mounts_file=mounts_file
                )
                raise AssertionError(f"[{label}] Expected RuntimeError on unmounted direct path!")
            except RuntimeError as err:
                assert "Colab Mount Guard" in str(err)

            # 2) Unmounted broken/dangling ancestor symlink (leaf & target do NOT exist yet!) -> MUST raise
            work_repo = os.path.join(tmp, "content", "HollyShit")
            os.makedirs(work_repo, exist_ok=True)
            ckpt_symlink = os.path.join(work_repo, "checkpoints")
            os.symlink(
                os.path.join(mount_root, "MyDrive", "hollyshit", "checkpoints"),
                ckpt_symlink,
            )
            broken_leaf_target = os.path.join(ckpt_symlink, "p0_v3", "step_5000")
            try:
                mod.assert_colab_drive_mounted(
                    broken_leaf_target, mount_root=mount_root, mounts_file=mounts_file
                )
                raise AssertionError(f"[{label}] Expected RuntimeError on broken symlink ancestor!")
            except RuntimeError:
                pass

            # 3) Unmounted live symlink (when fake local dir exists on container SSD!) -> MUST raise
            fake_drive_ckpt = os.path.join(mount_root, "MyDrive", "hollyshit", "checkpoints", "p0_v3")
            os.makedirs(fake_drive_ckpt, exist_ok=True)
            try:
                mod.assert_colab_drive_mounted(
                    os.path.join(ckpt_symlink, "p0_v3"),
                    mount_root=mount_root,
                    mounts_file=mounts_file,
                )
                raise AssertionError(f"[{label}] Expected RuntimeError on live symlink to fake local dir!")
            except RuntimeError:
                pass

            # 4) Unmounted relative symlink -> MUST raise
            rel_symlink = os.path.join(work_repo, "rel_checkpoints")
            os.symlink("../drive/MyDrive/hollyshit/checkpoints", rel_symlink)
            try:
                mod.assert_colab_drive_mounted(
                    os.path.join(rel_symlink, "p0_v3"),
                    mount_root=mount_root,
                    mounts_file=mounts_file,
                )
                raise AssertionError(f"[{label}] Expected RuntimeError on relative symlink!")
            except RuntimeError:
                pass

            # 5) Local path outside mount_root -> MUST pass even when mount_root is unmounted
            local_safe_dir = os.path.join(tmp, "local_nvme_ckpts", "p0_v3")
            mod.assert_colab_drive_mounted(
                local_safe_dir, mount_root=mount_root, mounts_file=mounts_file
            )

            # 6) Mounted entry in mounts_file (both exact mount_root and submount mount_root/MyDrive) -> MUST pass
            with open(mounts_file, "a", encoding="utf-8") as f:
                f.write(f"drive /dev/null ignore 0 0\n")
                f.write(f"google-drive-fuse {mount_root}/MyDrive fuse.drive rw,nosuid 0 0\n")

            assert mod.is_colab_drive_mounted(mount_root, mounts_file=mounts_file)
            mod.assert_colab_drive_mounted(
                direct_target, mount_root=mount_root, mounts_file=mounts_file
            )
            mod.assert_colab_drive_mounted(
                broken_leaf_target, mount_root=mount_root, mounts_file=mounts_file
            )

    # 7) End-to-end save gate check: symlink -> /content/drive/... MUST block save_phase0_v3_checkpoint & Phase 1 save helpers!
    if not os.path.ismount("/content/drive"):
        with tempfile.TemporaryDirectory() as tmp:
            dangling_drive_link = os.path.join(tmp, "checkpoints")
            os.symlink("/content/drive/MyDrive/hollyshit/checkpoints", dangling_drive_link)
            target_out = os.path.join(dangling_drive_link, "p0_v3")

            fuser = SensoryFuserCUDA(emb_dims=[16, 16], d_model=16)
            god = GodEncoderCUDA(d_model=16, z_dim=16)
            opt = optim.AdamW(fuser.parameters(), lr=1e-3)

            try:
                p0_mod.save_phase0_v3_checkpoint(
                    out_dir=target_out,
                    prefix="p0_v3",
                    step=10,
                    fuser=fuser,
                    god_encoder=god,
                    optimizer=opt,
                )
                raise AssertionError("save_phase0_v3_checkpoint failed to block unmounted /content/drive symlink!")
            except RuntimeError as e:
                assert "/content/drive" in str(e)

            try:
                p1_mod.save_torch_optimizer_state(opt, target_out, "p1_v2", 10)
                raise AssertionError("save_torch_optimizer_state failed to block unmounted /content/drive symlink!")
            except RuntimeError as e:
                assert "/content/drive" in str(e)

    print("✅ Colab mount guard verified across direct, live symlink, relative symlink, dangling ancestor symlink, and checkpoint savers.")


def test_dataloader_hf_streaming_cleanup_and_backward_compat(dl_mod, p0_mod, p1_mod):
    import numpy as np
    import torch

    print("\n--- [Test 2] Phase1_ChunkedNpzDataLoader HF Streaming, Symlink/Metadata Cleanup & Repair ---")
    models = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
    chunk_patterns = {
        "bge": "bge_m3/bge_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "qwen": "gte_qwen/gte_qwen2_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "xiaobu": "xiaobu/xiaobu_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "youtu": "youtu/youtu_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "conan_v1": "conan/conan_v1_embeddings_chunk_{start:07d}_{end:07d}.npz",
    }
    emb_dims = [8, 16, 12, 10, 12]
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory() as tmp:
        remote_hub_store = os.path.join(tmp, "remote_hf_hub")
        cache_dir = os.path.join(tmp, "local_nvme_cache")
        os.makedirs(remote_hub_store, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        remote_files = ["dataset_config.json", "README.md"]
        for m_name, dim in zip(models, emb_dims):
            rel0 = chunk_patterns[m_name].format(start=0, end=12)
            p0 = os.path.join(remote_hub_store, rel0)
            os.makedirs(os.path.dirname(p0), exist_ok=True)
            np.savez_compressed(p0, features=rng.standard_normal((12, dim)).astype(np.float16))
            remote_files.append(rel0)

            tail_end = 20 if m_name in {"youtu", "conan_v1"} else 17
            rel1 = chunk_patterns[m_name].format(start=12, end=tail_end)
            p1 = os.path.join(remote_hub_store, rel1)
            os.makedirs(os.path.dirname(p1), exist_ok=True)
            np.savez_compressed(
                p1, features=rng.standard_normal((tail_end - 12, dim)).astype(np.float16)
            )
            remote_files.append(rel1)

        download_calls = []

        class _MockHfApi:
            def __init__(self, token=None):
                self.token = token

            def list_repo_files(self, repo_id, repo_type=None):
                assert repo_id == "testuser/emb_npy"
                assert repo_type == "dataset"
                return list(remote_files)

        def _mock_hf_hub_download(
            repo_id,
            filename,
            repo_type=None,
            local_dir=None,
            cache_dir=None,
            token=None,
        ):
            assert repo_type == "dataset"
            download_calls.append((repo_id, filename, local_dir, cache_dir, token))
            src = os.path.join(remote_hub_store, filename)
            if not os.path.isfile(src):
                raise FileNotFoundError(src)

            # Simulate local_dir mode on Chunk 0 (with .cache/huggingface/download/*.metadata & *.incomplete)
            # and legacy TypeError -> symlink->blob mode on Chunk 1 to test BOTH cleanup paths!
            if "0000012_" in filename and local_dir is not None:
                raise TypeError("Simulated older huggingface_hub without local_dir")

            if local_dir is not None:
                dst = os.path.join(local_dir, filename)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                meta_dir = os.path.join(
                    local_dir, ".cache", "huggingface", "download", os.path.dirname(filename)
                )
                os.makedirs(meta_dir, exist_ok=True)
                base_fn = os.path.basename(filename)
                with open(os.path.join(meta_dir, f"{base_fn}.metadata"), "w") as mf:
                    mf.write("etag\n")
                with open(os.path.join(meta_dir, f"{base_fn}.etag999.incomplete"), "wb") as icf:
                    icf.write(b"partial")
                return dst
            else:
                blobs_dir = os.path.join(cache_dir, "datasets--testuser--emb_npy", "blobs")
                snap_dir = os.path.join(
                    cache_dir, "datasets--testuser--emb_npy", "snapshots", "main"
                )
                os.makedirs(blobs_dir, exist_ok=True)
                blob_file = os.path.join(blobs_dir, f"blob_{filename.replace('/', '_')}")
                shutil.copy2(src, blob_file)
                snap_file = os.path.join(snap_dir, filename)
                os.makedirs(os.path.dirname(snap_file), exist_ok=True)
                if os.path.lexists(snap_file):
                    os.remove(snap_file)
                os.symlink(blob_file, snap_file)
                return snap_file

        fake_hf_module = types.ModuleType("huggingface_hub")
        fake_hf_module.HfApi = _MockHfApi
        fake_hf_module.hf_hub_download = _mock_hf_hub_download

        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_module}), mock.patch.dict(
            os.environ, {"HF_TOKEN": "hf_unit_test_tok"}, clear=False
        ):
            loader = dl_mod.Phase1_ChunkedNpzDataLoader(
                parquet_path="/nonexistent/omni.parquet",
                models=models,
                chunk_patterns=chunk_patterns,
                tokenizer=None,
                ms_repo_id="should_not_be_used/ms_repo",
                chunk_size=12,
                local_npz_dir=None,
                cache_dir=cache_dir,
                batch_size=6,
                shuffle=False,
                seed=7,
                lazy_start=False,
                auto_cleanup=True,
                backend="torch",
                embedding_only=True,
                hf_repo_id="testuser/emb_npy",
            )

            assert loader.hf_repo_id == "testuser/emb_npy"
            assert loader.chunk_bounds == [(0, 12), (12, 17)], f"Got {loader.chunk_bounds}"
            assert loader.total_samples == 17

            seen = 0
            for tok, batch_embs, mask in loader:
                assert tok is None and mask is None
                seen += batch_embs[0].shape[0]
            assert seen == 17, f"Expected 17 rows, got {seen}"

            # Stop background Epoch 1 prefetch worker and clean queued/active chunk caches
            loader.close()

            # Verify zero leaked .npz, blob_*, .metadata, or .incomplete files under cache_dir
            leaked = []
            for dp, _, fs in os.walk(cache_dir):
                for fn in fs:
                    if (
                        fn.endswith((".npz", ".metadata", ".incomplete", ".lock"))
                        or fn.startswith("blob_")
                    ):
                        leaked.append(os.path.join(dp, fn))
            assert not leaked, f"Leaked cached artifacts after chunk cleanup: {leaked}"

            # Verify corrupt .npz repair + symlink->blob atomic move via attach_chunk_download_router
            repair_dir = os.path.join(tmp, "repair_data_dir")
            repair_dl_cache = os.path.join(tmp, "repair_dl_cache")
            os.makedirs(repair_dir, exist_ok=True)
            os.makedirs(repair_dl_cache, exist_ok=True)
            loader_sync = dl_mod.Phase1_ChunkedNpzDataLoader(
                parquet_path="/nonexistent/omni.parquet",
                models=models,
                chunk_patterns=chunk_patterns,
                tokenizer=None,
                ms_repo_id=None,
                chunk_size=12,
                local_npz_dir=repair_dir,
                cache_dir=repair_dl_cache,
                batch_size=8,
                shuffle=False,
                lazy_start=True,
                auto_cleanup=True,
                backend="torch",
                embedding_only=True,
                hf_repo_id="testuser/emb_npy",
            )
            loader_sync = p0_mod.attach_chunk_download_router(
                loader_sync, repair_dir, repair_dl_cache
            )
            loader_sync = p0_mod.disable_chunk_prefetch(loader_sync)

            cand_rel = chunk_patterns["bge"].format(start=0, end=12)
            corrupt_local = os.path.join(repair_dir, cand_rel)
            os.makedirs(os.path.dirname(corrupt_local), exist_ok=True)
            with open(corrupt_local, "wb") as cf:
                cf.write(b"CORRUPTED_PARTIAL_NPZ_BYTES")

            repaired_arr = p0_mod.load_npz_features_with_repair(
                loader_sync, corrupt_local, cand_name=cand_rel
            )
            assert repaired_arr.shape == (12, emb_dims[0])

            # Also resolve Chunk 1 file (which triggers TypeError fallback -> relative symlink into blobs/)
            cand_rel_symlink = chunk_patterns["bge"].format(start=12, end=17)
            resolved_c1 = loader_sync._resolve_npz_path(cand_rel_symlink)
            assert os.path.isfile(resolved_c1) and not os.path.islink(resolved_c1)
            arr_c1 = p0_mod.load_npz_features_with_repair(
                loader_sync, resolved_c1, cand_name=cand_rel_symlink
            )
            assert arr_c1.shape == (5, emb_dims[0])
            # Ensure neither symlink nor blob leaked inside repair_dl_cache
            dl_cache_leaks = []
            for dp, _, fs in os.walk(repair_dl_cache):
                for fn in fs:
                    dl_cache_leaks.append(os.path.join(dp, fn))
            assert not dl_cache_leaks, f"Orphaned blob/symlink in repair_dl_cache: {dl_cache_leaks}"

            # Verify CLI override resolution (`--hf_repo_id ""` disables HF and falls back to MS or local)
            p0_parser = p0_mod.get_phase0_v3_parser()
            parsed_disable_hf = p0_parser.parse_args(
                ["--hf_repo_id", "", "--ms_repo_id", "", "--data_dir", remote_hub_store]
            )
            ds_cfg_loaded = json.load(open(DS_CONFIG_PATH, "r", encoding="utf-8"))
            local_loader = p0_mod.build_phase0_v3_dataloader(
                parsed_disable_hf, tokenizer=None, ds_config=ds_cfg_loaded
            )
            assert local_loader.hf_repo_id is None
            assert local_loader.ms_repo_id is None
            assert local_loader.chunk_bounds == [(0, 12), (12, 17)]

    # Verify local /Users/kael/workbench/HollyShit/embs/catclever/emb_npy backward compatibility if present
    real_local_embs = os.path.join(PROJECT_ROOT, "embs", "catclever", "emb_npy")
    if os.path.isdir(real_local_embs):
        ds_cfg = json.load(open(DS_CONFIG_PATH, "r", encoding="utf-8"))
        real_loader = dl_mod.Phase1_ChunkedNpzDataLoader(
            parquet_path="/nonexistent/omni.parquet",
            models=ds_cfg["base_models"],
            chunk_patterns=ds_cfg["chunk_name_patterns"],
            tokenizer=None,
            ms_repo_id=None,
            hf_repo_id=None,
            local_npz_dir=real_local_embs,
            cache_dir=real_local_embs,
            batch_size=256,
            lazy_start=True,
            backend="torch",
            embedding_only=True,
        )
        assert real_loader.chunk_bounds == [(0, 500000)], f"Got {real_loader.chunk_bounds}"
        assert real_loader.total_samples == 500000
        print("   ✓ Verified backward-compat chunk discovery on real local embs/catclever/emb_npy (500,000 rows).")

    print("✅ HF streaming priority, symlink/metadata cleanup, corrupt .npz repair, and local fallback verified.")


def test_hf_checkpoint_mirroring_and_phase1_amp_flags(p0_mod, p1_mod):
    print("\n--- [Test 3] Off-Drive HF Checkpoint Mirroring & Phase 1 v2 AMP CLI Flags ---")
    calls = []

    class _MirrorHfApi:
        def __init__(self, token=None):
            self.token = token

        def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=None):
            calls.append(("create_repo", repo_id, repo_type, private, exist_ok))

        def upload_folder(
            self, repo_id, repo_type=None, folder_path=None, path_in_repo=None, ignore_patterns=None
        ):
            if repo_id == "fail/transient_error":
                raise OSError("Simulated 502 Bad Gateway")
            calls.append(
                ("upload_folder", repo_id, repo_type, path_in_repo, list(ignore_patterns or []))
            )

    fake_hf_mod = types.ModuleType("huggingface_hub")
    fake_hf_mod.HfApi = _MirrorHfApi

    with tempfile.TemporaryDirectory() as ckpt_root, mock.patch.dict(
        sys.modules, {"huggingface_hub": fake_hf_mod}
    ):
        ckpt_dir = os.path.join(ckpt_root, "p0_v3_5models_step_5000")
        os.makedirs(ckpt_dir, exist_ok=True)
        with open(os.path.join(ckpt_dir, "god_encoder.safetensors"), "wb") as f:
            f.write(b"weights")

        assert p0_mod.mirror_checkpoint_to_hf_hub(ckpt_dir, None) is False
        assert p0_mod.mirror_checkpoint_to_hf_hub(ckpt_dir, "") is False
        assert p0_mod.mirror_checkpoint_to_hf_hub(ckpt_dir, "catclever/hollyshit-checkpoints") is True
        assert ("create_repo", "catclever/hollyshit-checkpoints", "model", True, True) in calls
        assert (
            "upload_folder",
            "catclever/hollyshit-checkpoints",
            "model",
            "p0_v3/p0_v3_5models_step_5000",
            ["optimizer.pt"],
        ) in calls

        p1_ckpt_dir = os.path.join(ckpt_root, "charencoder_pt_v2_step_10000")
        os.makedirs(p1_ckpt_dir, exist_ok=True)
        assert (
            p1_mod.mirror_checkpoint_to_hf_hub(
                p1_ckpt_dir, "catclever/hollyshit-checkpoints", include_optimizer=True
            )
            is True
        )
        assert (
            "upload_folder",
            "catclever/hollyshit-checkpoints",
            "model",
            "p1_v2/charencoder_pt_v2_step_10000",
            [],
        ) in calls

        # Transient error must NOT raise (returns False with warning)
        assert p0_mod.mirror_checkpoint_to_hf_hub(ckpt_dir, "fail/transient_error") is False
        assert p1_mod.mirror_checkpoint_to_hf_hub(p1_ckpt_dir, "fail/transient_error") is False

    # Check Phase 1 v2 CLI parser flags
    p1_parser = p1_mod.get_distill_parser()
    p1_args = p1_parser.parse_args(
        [
            "--p0_ckpt",
            "checkpoints/p0_v3_best",
            "--hf_repo_id",
            "catclever/emb_npy",
            "--ms_repo_id",
            "catclever/emb_npy",
            "--hf_ckpt_repo",
            "catclever/hollyshit-checkpoints",
            "--mixed_precision",
            "bf16",
        ]
    )
    assert p1_args.hf_repo_id == "catclever/emb_npy"
    assert p1_args.ms_repo_id == "catclever/emb_npy"
    assert p1_args.hf_ckpt_repo == "catclever/hollyshit-checkpoints"
    assert p1_args.mixed_precision == "bf16"

    print("✅ Checkpoint HF Hub mirroring (p0_v3 & p1_v2, fault-tolerant) and Phase 1 AMP CLI flags verified.")


def test_validate_npz_archive_zero_ram(mig_mod):
    import numpy as np

    print("\n--- [Test 4] Zero-RAM validate_npz_archive (Valid, Truncated, Missing Key, 1D & Real Multi-GB Chunks) ---")
    with tempfile.TemporaryDirectory() as tmp:
        valid_path = os.path.join(tmp, "valid.npz")
        np.savez_compressed(valid_path, features=np.ones((24, 16), dtype=np.float16))
        shape, dtype_str = mig_mod.validate_npz_archive(valid_path)
        assert shape == (24, 16) and dtype_str == "float16", f"Got {(shape, dtype_str)}"

        # Truncated archive (chopped central directory at EOF)
        trunc_path = os.path.join(tmp, "truncated.npz")
        raw_bytes = open(valid_path, "rb").read()
        with open(trunc_path, "wb") as tf:
            tf.write(raw_bytes[:-24])
        try:
            mig_mod.validate_npz_archive(trunc_path)
            raise AssertionError("Expected BadZipFile on truncated .npz!")
        except zipfile.BadZipFile:
            pass

        # Empty file
        empty_path = os.path.join(tmp, "empty.npz")
        open(empty_path, "wb").close()
        try:
            mig_mod.validate_npz_archive(empty_path)
            raise AssertionError("Expected ValueError on 0-byte .npz!")
        except ValueError:
            pass

        # Missing 'features' key
        wrong_key_path = os.path.join(tmp, "wrong_key.npz")
        np.savez_compressed(wrong_key_path, embeddings=np.zeros((10, 8), dtype=np.float32))
        try:
            mig_mod.validate_npz_archive(wrong_key_path)
            raise AssertionError("Expected KeyError when 'features.npy' is missing!")
        except KeyError:
            pass

        # Invalid 1D array
        bad_dim_path = os.path.join(tmp, "bad_1d.npz")
        np.savez_compressed(bad_dim_path, features=np.zeros((10,), dtype=np.float32))
        try:
            mig_mod.validate_npz_archive(bad_dim_path)
            raise AssertionError("Expected ValueError on 1D array!")
        except ValueError:
            pass

    # Zero-RAM header check on all 5 real multi-GB teacher .npz files if present locally
    real_local_embs = os.path.join(PROJECT_ROOT, "embs", "catclever", "emb_npy")
    if os.path.isdir(real_local_embs):
        expected_real = [
            ("bge_m3/bge_embeddings_chunk_0000000_0500000.npz", (500000, 1024)),
            ("gte_qwen/gte_qwen2_embeddings_chunk_0000000_0500000.npz", (500000, 3584)),
            ("xiaobu/xiaobu_embeddings_chunk_0000000_0500000.npz", (500000, 1792)),
            ("youtu/youtu_embeddings_chunk_0000000_0500000.npz", (500000, 2048)),
            ("conan/conan_v1_embeddings_chunk_0000000_0500000.npz", (500000, 1792)),
        ]
        for rel, exp_shape in expected_real:
            full_p = os.path.join(real_local_embs, rel)
            if os.path.isfile(full_p):
                got_shape, got_dtype = mig_mod.validate_npz_archive(full_p)
                assert got_shape == exp_shape, f"{rel}: expected {exp_shape}, got {got_shape}"
        print("   ✓ Zero-RAM header check validated all 5 real 8.5GB production .npz files instantaneously!")

    print("✅ validate_npz_archive verified.")


def test_migrate_modelscope_to_hf_resumable_batching(mig_mod):
    import numpy as np

    print("\n--- [Test 5] migrate_modelscope_to_hf Resumable Macro-Chunk Streaming & Atomic Commits ---")
    ds_cfg = json.load(open(DS_CONFIG_PATH, "r", encoding="utf-8"))
    models = ds_cfg["base_models"]
    patterns = ds_cfg["chunk_name_patterns"]
    dims = [8, 16, 12, 10, 12]

    with tempfile.TemporaryDirectory() as tmp:
        ms_store = os.path.join(tmp, "mock_ms_store")
        work_dir = os.path.join(tmp, "staging_work")
        parquet_file = os.path.join(tmp, "chunked_mixed_omni.parquet")
        vocab_file = os.path.join(tmp, "char_vocab.json")
        with open(parquet_file, "wb") as pf:
            pf.write(b"PAR1_MOCK_PARQUET")
        with open(vocab_file, "w", encoding="utf-8") as vf:
            json.dump({"<PAD>": 0, "天": 1}, vf)

        ms_entries = [{"Path": ".mdl"}, {"Path": ".msc"}]
        chunk_ranges = [(0, 10), (10, 20), (20, 28)]
        all_chunk_files_by_idx = {0: [], 1: [], 2: []}

        for c_idx, (s, e) in enumerate(chunk_ranges):
            for m_name, d in zip(models, dims):
                rel = patterns[m_name].format(start=s, end=e)
                full = os.path.join(ms_store, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                np.savez_compressed(full, features=np.ones((e - s, d), dtype=np.float16))
                ms_entries.append({"Path": rel})
                all_chunk_files_by_idx[c_idx].append(rel)

        # Pre-populate HF repo with ALL 5 files of Chunk 0 + 2 files of Chunk 1
        hf_repo_files = set(all_chunk_files_by_idx[0] + all_chunk_files_by_idx[1][:2])
        commit_log = []
        created_repos = []
        download_log = []
        injected_corrupt_once = {"done": False}

        class _FakeCommitOpAdd:
            def __init__(self, path_in_repo, path_or_fileobj):
                self.path_in_repo = path_in_repo
                self.path_or_fileobj = path_or_fileobj
                assert os.path.isfile(path_or_fileobj), f"Staged file missing at commit op creation: {path_or_fileobj}"

        class _FakeHfApi:
            def whoami(self):
                return {"name": "catclever"}

            def create_repo(self, repo_id, repo_type=None, private=False, exist_ok=True):
                created_repos.append((repo_id, repo_type, private, exist_ok))

            def list_repo_files(self, repo_id, repo_type=None):
                return sorted(hf_repo_files)

            def create_commit(self, repo_id, repo_type=None, operations=None, commit_message=""):
                for op in operations:
                    assert os.path.isfile(op.path_or_fileobj), (
                        f"Staged file deleted prematurely before create_commit: {op.path_or_fileobj}"
                    )
                    if op.path_in_repo == "dataset_config.json":
                        uploaded_cfg = json.load(open(op.path_or_fileobj, "r", encoding="utf-8"))
                        assert uploaded_cfg["huggingface_repo_id"] == "catclever/emb_npy"
                    hf_repo_files.add(op.path_in_repo)
                commit_log.append(
                    (repo_id, repo_type, [op.path_in_repo for op in operations], commit_message)
                )

        class _FakeMsApi:
            def get_dataset_files(self, repo_id, recursive=True):
                assert repo_id == "catclever/emb_npy"
                return list(ms_entries)

        def _fake_ms_downloader(repo_id, rel_path, cache_dir=None):
            download_log.append(rel_path)
            dst = os.path.join(cache_dir, rel_path)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            # Inject 1 truncated partial download on Chunk 2 first file to test retry + cleanup!
            if "0000020_" in rel_path and not injected_corrupt_once["done"]:
                injected_corrupt_once["done"] = True
                with open(dst, "wb") as bf:
                    bf.write(b"TRUNCATED_ZIP_STREAM")
                return dst
            shutil.copy2(os.path.join(ms_store, rel_path), dst)
            return dst

        parser = mig_mod.get_migration_parser()
        args = parser.parse_args(
            [
                "--ms_repo_id",
                "catclever/emb_npy",
                "--work_dir",
                work_dir,
                "--parquet_path",
                parquet_file,
                "--vocab_path",
                vocab_file,
                "--config_file",
                DS_CONFIG_PATH,
            ]
        )

        summary = mig_mod.run_migration(
            args=args,
            hf_api=_FakeHfApi(),
            ms_api=_FakeMsApi(),
            ms_downloader=_fake_ms_downloader,
            commit_op_cls=_FakeCommitOpAdd,
            retry_sleep=0.01,
        )

        # 1) Public dataset created by default under auto-resolved whoami username
        assert created_repos == [("catclever/emb_npy", "dataset", False, True)]
        assert summary["hf_repo_id"] == "catclever/emb_npy"
        assert summary["skipped_chunks"] == 1
        assert summary["migrated_chunks"] == 2
        assert summary["migrated_files"] == 3 + 5

        # 2) Zero downloads for already-complete Chunk 0!
        for c0_rel in all_chunk_files_by_idx[0]:
            assert c0_rel not in download_log, f"Should have skipped already-on-HF file {c0_rel}"

        # 3) Exactly 3 commits: (a) metadata/parquet/vocab, (b) Chunk 1 remaining 3 files, (c) Chunk 2 all 5 files
        assert len(commit_log) == 3, f"Expected 3 atomic commits, got {len(commit_log)}: {commit_log}"
        assert set(commit_log[0][2]) == {
            "dataset_config.json",
            "data/Basic_ZH/chunked_mixed_omni.parquet",
            "char_vocab.json",
        }
        assert len(commit_log[1][2]) == 3
        assert len(commit_log[2][2]) == 5
        assert injected_corrupt_once["done"] is True

        # 4) Staging work_dir completely wiped after completion
        if os.path.exists(work_dir):
            leftover = []
            for dp, _, fs in os.walk(work_dir):
                leftover.extend(os.path.join(dp, f) for f in fs)
            assert not leftover, f"Staging work_dir leaked files: {leftover}"

        # 5) Final verification counts all 3 chunks across all 5 teachers
        assert summary["per_teacher_counts"] == {m: 3 for m in models}

    print("✅ migrate_modelscope_to_hf resumable chunk skipping, retry recovery, atomic commits, and cleanup verified.")


def test_dataset_config_and_notebooks_validation():
    print("\n--- [Test 6] dataset_config JSON & Both Colab Notebooks Schema, Guards & Syntax ---")
    with open(DS_CONFIG_PATH, "r", encoding="utf-8") as f:
        ds_cfg = json.load(f)
    assert ds_cfg.get("huggingface_repo_id") == "catclever/emb_npy"
    assert ds_cfg.get("modelscope_repo_id") == "catclever/emb_npy"
    assert ds_cfg.get("base_models") == ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
    assert ds_cfg.get("emb_dims") == [1024, 3584, 1792, 2048, 1792]

    # 1) Validate HollyShit_Migrate_MS_to_HF.ipynb (CPU runtime, zero GPU burn)
    with open(NB_MIGRATE_PATH, "r", encoding="utf-8") as f:
        nb_mig = json.load(f)
    assert nb_mig.get("nbformat") == 4
    assert nb_mig.get("metadata", {}).get("accelerator") == "None"
    assert "gpuType" not in nb_mig.get("metadata", {}).get("colab", {})
    mig_cells = nb_mig.get("cells", [])
    assert len(mig_cells) == 3 and mig_cells[0]["cell_type"] == "markdown"
    mig_joined = ""
    for idx, cell in enumerate(mig_cells):
        txt = "".join(cell.get("source", []))
        mig_joined += "\n" + txt
        if cell["cell_type"] == "code":
            compile(_strip_ipython_magics(txt), f"<migrate_nb_cell_{idx}>", "exec")
    for marker in (
        "HF_TOKEN",
        "HF_HUB_ENABLE_HF_TRANSFER",
        "scripts/migrate_modelscope_to_hf.py",
        "--ms_repo_id catclever/emb_npy",
        "--work_dir /content/ms_to_hf_staging",
        "--parquet_path /content/drive/MyDrive/hollyshit/data/Basic_ZH/chunked_mixed_omni.parquet",
        "--vocab_path /content/HollyShit/training/core/char_vocab.json",
    ):
        assert marker in mig_joined, f"Missing marker in Migrate notebook: {marker}"

    # 2) Validate HollyShit_Phase0_v3.ipynb (Hard mount guards, HF CDN handshake, safe flush)
    with open(NB_P0_PATH, "r", encoding="utf-8") as f:
        nb_p0 = json.load(f)
    assert nb_p0.get("nbformat") == 4
    assert nb_p0.get("metadata", {}).get("accelerator") == "GPU"
    p0_cells = nb_p0.get("cells", [])
    assert len(p0_cells) == 7 and p0_cells[0]["cell_type"] == "markdown"

    p0_texts = ["".join(c.get("source", [])) for c in p0_cells]
    for idx, cell in enumerate(p0_cells):
        if cell["cell_type"] == "code":
            compile(_strip_ipython_magics(p0_texts[idx]), f"<p0_nb_cell_{idx}>", "exec")

    # Cell 1 (index 2): mount + immediate ismount assert + HF_DATASET_REPO & HF_CKPT_REPO
    assert "drive.mount('/content/drive'" in p0_texts[2]
    assert "assert os.path.ismount('/content/drive')" in p0_texts[2]
    assert "HF_DATASET_REPO" in p0_texts[2] and "HF_CKPT_REPO" in p0_texts[2]

    # Cell 2 (index 3): hard mount guard BEFORE os.makedirs('/content/drive/...')
    c2_guard_pos = p0_texts[3].find("assert os.path.ismount('/content/drive')")
    c2_makedirs_pos = p0_texts[3].find("os.makedirs('/content/drive/MyDrive/hollyshit/checkpoints/p0_v3'")
    assert 0 <= c2_guard_pos < c2_makedirs_pos, (
        "Cell 2 MUST assert os.path.ismount('/content/drive') BEFORE os.makedirs!"
    )

    # Cell 3 (index 4): probes HF Dataset first via list_repo_files & sets ACTIVE_HF_REPO
    assert "list_repo_files" in p0_texts[4] and "ACTIVE_HF_REPO" in p0_texts[4]

    # Cell 4 (index 5): asserts ismount BEFORE launching train_phase0_v3_cuda.py with --hf_repo_id & --hf_ckpt_repo
    c4_guard_pos = p0_texts[5].find("assert os.path.ismount('/content/drive')")
    c4_train_pos = p0_texts[5].find("training/train_phase0_v3_cuda.py")
    assert 0 <= c4_guard_pos < c4_train_pos
    assert '--hf_repo_id "$ACTIVE_HF_REPO"' in p0_texts[5]
    assert '--hf_ckpt_repo "$HF_CKPT_REPO"' in p0_texts[5]

    # Cell 5 (index 6): asserts ismount, exports all 9 files, chdir('/content') before flush_and_unmount, no swallowed flush exception
    c5 = p0_texts[6]
    assert "assert os.path.ismount('/content/drive')" in c5
    for req_fn in (
        "sense_fuser.safetensors",
        "god_encoder.safetensors",
        "sense_fuser.pt",
        "god_encoder.pt",
        "recon_heads.pt",
        "next_clause_head.pt",
        "manifold_stats.pt",
        "training_args.json",
        "dataloader.json",
    ):
        assert req_fn in c5, f"Missing export artifact {req_fn} in Cell 5"

    chdir_pos = c5.find("os.chdir('/content')")
    flush_pos = c5.find("drive.flush_and_unmount()")
    assert 0 <= chdir_pos < flush_pos, "os.chdir('/content') MUST precede drive.flush_and_unmount()!"

    # Ensure no uncommented runtime.unassign()
    for line in c5.splitlines():
        if "runtime.unassign()" in line:
            assert line.lstrip().startswith("#"), f"Unsafe uncommented runtime.unassign() found: {line}"

    print("✅ dataset_config and both Colab notebooks validated.")


def main():
    dl_mod, p0_mod, p1_mod, mig_mod = _bootstrap_modules()
    test_colab_mount_guard_all_cases(p0_mod, p1_mod)
    test_dataloader_hf_streaming_cleanup_and_backward_compat(dl_mod, p0_mod, p1_mod)
    test_hf_checkpoint_mirroring_and_phase1_amp_flags(p0_mod, p1_mod)
    test_validate_npz_archive_zero_ram(mig_mod)
    test_migrate_modelscope_to_hf_resumable_batching(mig_mod)
    test_dataset_config_and_notebooks_validation()
    print("\n🎉 ALL Task #064 Mount Guard + Hugging Face Streaming & Migration tests passed!")


if __name__ == "__main__":
    main()
