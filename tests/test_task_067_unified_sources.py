"""
Unit test suite for Kanban Tasks #067, #068, and #069:
Unified Multi-Source DataLoader Pipeline (ModelScope default, Google Drive staged NVMe +
Nested Cache Resolution + Corrupt/Missing NPZ Online Self-Healing, Hugging Face, Local).
"""

import ast
import glob
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import MagicMock, patch

# Ensure HollyShit root is in sys.path
WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from training.data.alignment_dataloader import (
    Phase1_ChunkedNpzDataLoader,
    Phase1_MultiEmbDataLoader,
    is_valid_npz_archive,
    repair_gdrive_chunk_from_remote,
    resolve_gdrive_chunk_file,
    validate_npz_archive,
)
from training.train_phase0_v3_cuda import (
    assert_colab_drive_mounted,
    attach_chunk_download_router,
    build_phase0_v3_dataloader,
    disable_chunk_prefetch,
    get_phase0_v3_parser,
)
from training.train_phase1_charencoder_cuda import (
    attach_chunk_download_router as attach_phase1_chunk_download_router,
    get_distill_parser,
)


class TestTask067UnifiedSources(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_hollyshit_067_")
        self.mock_gdrive_dir = os.path.join(self.temp_dir, "gdrive_embs")
        self.mock_cache_dir = os.path.join(self.temp_dir, "local_cache")
        self.mock_local_dir = os.path.join(self.temp_dir, "local_embs")
        os.makedirs(self.mock_gdrive_dir, exist_ok=True)
        os.makedirs(self.mock_cache_dir, exist_ok=True)
        os.makedirs(self.mock_local_dir, exist_ok=True)

        self.models = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
        self.patterns = {
            "bge": "bge_m3/bge_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "qwen": "gte_qwen/gte_qwen2_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "xiaobu": "xiaobu/xiaobu_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "youtu": "youtu/youtu_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "conan_v1": "conan/conan_v1_embeddings_chunk_{start:07d}_{end:07d}.npz",
        }
        self.dims = [1024, 3584, 1792, 2048, 1792]

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_mock_chunk_files(self, base_dir: str, start: int = 0, end: int = 100):
        import numpy as np

        for m_name, dim in zip(self.models, self.dims):
            rel_path = self.patterns[m_name].format(start=start, end=end)
            full_path = os.path.join(base_dir, rel_path)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            dummy_feats = np.random.randn(end - start, dim).astype(np.float32)
            np.savez_compressed(full_path, features=dummy_feats)

    # --------------------------------------------------------------------------
    # 1. Test ModelScope Default Path
    # --------------------------------------------------------------------------
    def test_default_data_source_is_modelscope(self):
        """Default data_source must be 'ms' (ModelScope) zero-config."""
        with patch("modelscope.hub.api.HubApi") as mock_hub:
            instance = mock_hub.return_value
            instance.get_dataset_files.return_value = [
                {"Path": "bge_m3/bge_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "gte_qwen/gte_qwen2_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "xiaobu/xiaobu_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "youtu/youtu_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "conan/conan_v1_embeddings_chunk_0000000_0000100.npz"},
            ]
            loader = Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                cache_dir=self.mock_cache_dir,
                lazy_start=True,
                embedding_only=True,
            )
            self.assertEqual(loader.data_source, "ms")
            self.assertEqual(loader.ms_repo_id, "catclever/emb_npy")
            self.assertEqual(loader.chunk_bounds, [(0, 100)])
            self.assertEqual(loader.total_samples, 100)

    def test_modelscope_aliases_normalized(self):
        """'modelscope' string is normalized to 'ms'."""
        with patch("modelscope.hub.api.HubApi") as mock_hub:
            instance = mock_hub.return_value
            instance.get_dataset_files.return_value = [
                {"Path": "bge_m3/bge_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "gte_qwen/gte_qwen2_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "xiaobu/xiaobu_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "youtu/youtu_embeddings_chunk_0000000_0000100.npz"},
                {"Path": "conan/conan_v1_embeddings_chunk_0000000_0000100.npz"},
            ]
            loader = Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                data_source="modelscope",
                cache_dir=self.mock_cache_dir,
                lazy_start=True,
                embedding_only=True,
            )
            self.assertEqual(loader.data_source, "ms")

    # --------------------------------------------------------------------------
    # 2. Test Google Drive Path: Discovery, NVMe Staging, Consumption, and Intact Cloud Files
    # --------------------------------------------------------------------------
    def test_gdrive_missing_dir_raises_filenotfound(self):
        """Non-existent gdrive_dir must immediately raise clear FileNotFoundError."""
        non_existent = os.path.join(self.temp_dir, "does_not_exist_drive")
        with self.assertRaises(FileNotFoundError) as ctx:
            Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                data_source="gdrive",
                gdrive_dir=non_existent,
                lazy_start=True,
                embedding_only=True,
            )
        self.assertIn("Google Drive 数据源目录不存在", str(ctx.exception))

    def test_gdrive_staging_and_clean_without_modifying_originals(self):
        """
        Verify that Google Drive mode:
        1. Discovers chunks from gdrive_dir.
        2. Stages chunks to cache_dir.
        3. Consumes tensors.
        4. Cleans staged copy from cache_dir.
        5. NEVER deletes or modifies original persistent chunks in gdrive_dir!
        """
        import numpy as np

        # Create 2 mock chunks in mock_gdrive_dir
        self._create_mock_chunk_files(self.mock_gdrive_dir, start=0, end=100)
        self._create_mock_chunk_files(self.mock_gdrive_dir, start=100, end=200)

        # Snapshot original file mtimes & sizes in gdrive_dir
        orig_files = glob.glob(os.path.join(self.mock_gdrive_dir, "**", "*.npz"), recursive=True)
        self.assertEqual(len(orig_files), 10)  # 5 models * 2 chunks
        orig_snapshot = {p: (os.path.getsize(p), os.path.getmtime(p)) for p in orig_files}

        loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=self.patterns,
            data_source="gdrive",
            gdrive_dir=self.mock_gdrive_dir,
            cache_dir=self.mock_cache_dir,
            batch_size=32,
            shuffle=False,
            lazy_start=False,
            auto_cleanup=True,
            embedding_only=True,
            backend="torch",
        )

        self.assertEqual(loader.data_source, "gdrive")
        self.assertEqual(loader.chunk_bounds, [(0, 100), (100, 200)])
        self.assertEqual(loader.total_samples, 200)

        # Active chunk was popped into memory
        self.assertIsNotNone(loader.active_chunk_embs)
        self.assertEqual(len(loader.active_chunk_embs), 5)

        # Verify staged copies exist in cache_dir
        staged_files_1 = glob.glob(os.path.join(self.mock_cache_dir, "**", "*.npz"), recursive=True)
        self.assertGreaterEqual(len(staged_files_1), 5)

        # Consume batches for first chunk (100 samples / 32 batch_size = 4 batches: 32, 32, 32, 4)
        batches = 0
        total_samples_consumed = 0
        for _t, embs, _m in loader:
            batches += 1
            b_len = embs[0].shape[0]
            total_samples_consumed += b_len
            self.assertEqual(len(embs), 5)
            if total_samples_consumed >= 100:
                break

        self.assertEqual(total_samples_consumed, 100)

        # Advance to second chunk (pops next chunk, triggers cleanup of chunk 1 from cache_dir)
        try:
            loader._pop_next_chunk()
        except StopIteration:
            pass

        # Close dataloader safely
        loader.close()

        # Hard invariant: All original files in mock_gdrive_dir MUST be 100% untouched!
        for p, (orig_size, orig_mtime) in orig_snapshot.items():
            self.assertTrue(os.path.exists(p), f"Persistent Google Drive file missing: {p}")
            self.assertEqual(os.path.getsize(p), orig_size, f"Persistent Google Drive file altered: {p}")

        # Explicit safety test on _cleanup_cached_files:
        # If someone accidentally feeds gdrive_dir files into _cleanup_cached_files, it MUST refuse to delete them!
        loader._cleanup_cached_files(list(orig_snapshot.keys()))
        for p in orig_snapshot.keys():
            self.assertTrue(os.path.exists(p), f"Critical bug: _cleanup_cached_files deleted gdrive file {p}!")

    # --------------------------------------------------------------------------
    # 3. Test Hugging Face Path
    # --------------------------------------------------------------------------
    def test_huggingface_data_source(self):
        """data_source='hf' or 'huggingface' discovers repo files via HfApi."""
        with patch("huggingface_hub.HfApi") as mock_hf_api:
            instance = mock_hf_api.return_value
            instance.list_repo_files.return_value = [
                "bge_m3/bge_embeddings_chunk_0000000_0000100.npz",
                "gte_qwen/gte_qwen2_embeddings_chunk_0000000_0000100.npz",
                "xiaobu/xiaobu_embeddings_chunk_0000000_0000100.npz",
                "youtu/youtu_embeddings_chunk_0000000_0000100.npz",
                "conan/conan_v1_embeddings_chunk_0000000_0000100.npz",
            ]
            loader = Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                data_source="huggingface",
                cache_dir=self.mock_cache_dir,
                lazy_start=True,
                embedding_only=True,
            )
            self.assertEqual(loader.data_source, "hf")
            self.assertEqual(loader.hf_repo_id, "drunkencat/emb_npy")
            self.assertEqual(loader.chunk_bounds, [(0, 100)])

    # --------------------------------------------------------------------------
    # 4. Test Local Path
    # --------------------------------------------------------------------------
    def test_local_data_source(self):
        """data_source='local' reads directly from local_npz_dir."""
        self._create_mock_chunk_files(self.mock_local_dir, start=0, end=100)

        loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=self.patterns,
            data_source="local",
            local_npz_dir=self.mock_local_dir,
            cache_dir=self.mock_cache_dir,
            lazy_start=True,
            embedding_only=True,
        )
        self.assertEqual(loader.data_source, "local")
        self.assertEqual(loader.chunk_bounds, [(0, 100)])

    def test_invalid_data_source_raises_value_error(self):
        """Unknown data_source raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                data_source="s3_bucket",
                lazy_start=True,
                embedding_only=True,
            )
        self.assertIn("未知数据源", str(ctx.exception))

    # --------------------------------------------------------------------------
    # 5. Test Parser Flags & Mount Guard
    # --------------------------------------------------------------------------
    def test_phase0_and_phase1_parsers(self):
        """Verify CLI flags exist and have correct defaults."""
        p0_parser = get_phase0_v3_parser()
        p0_args = p0_parser.parse_args([])
        self.assertEqual(p0_args.data_source, "ms")
        self.assertEqual(p0_args.gdrive_dir, "/content/drive/MyDrive/hollyshit/embs")

        p0_custom = p0_parser.parse_args([
            "--data_source", "gdrive",
            "--gdrive_dir", "/custom/drive/embs",
        ])
        self.assertEqual(p0_custom.data_source, "gdrive")
        self.assertEqual(p0_custom.gdrive_dir, "/custom/drive/embs")

        p1_parser = get_distill_parser()
        p1_args = p1_parser.parse_args(["--p0_ckpt", "mock/ckpt"])
        self.assertEqual(p1_args.data_source, "ms")
        self.assertEqual(p1_args.gdrive_dir, "/content/drive/MyDrive/hollyshit/embs")

    def test_assert_colab_drive_mounted(self):
        """assert_colab_drive_mounted raises RuntimeError when target is in /content/drive on non-Colab machine."""
        with self.assertRaises(RuntimeError) as ctx:
            assert_colab_drive_mounted("/content/drive/MyDrive/hollyshit/embs")
        self.assertIn("[Colab Mount Guard]", str(ctx.exception))

        # Local workspace path should pass without error
        assert_colab_drive_mounted(self.temp_dir)

    # --------------------------------------------------------------------------
    # 6. Test JSON Config & Notebook AST
    # --------------------------------------------------------------------------
    def test_dataset_config_task_067_schema(self):
        """Validate dataset_config.json contains clean required schema."""
        cfg_path = os.path.join(WORKSPACE_ROOT, "dataset_config.json")
        self.assertTrue(os.path.isfile(cfg_path))
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.assertEqual(cfg["default_source"], "ms")
        self.assertEqual(cfg["modelscope_repo_id"], "catclever/emb_npy")
        self.assertEqual(cfg["huggingface_repo_id"], "drunkencat/emb_npy")
        self.assertEqual(cfg["gdrive_dir"], "/content/drive/MyDrive/hollyshit/embs")
        self.assertEqual(cfg["base_models"], ["bge", "qwen", "xiaobu", "youtu", "conan_v1"])
        self.assertEqual(len(cfg["chunk_name_patterns"]), 5)
        self.assertEqual(cfg["emb_dims"], [1024, 3584, 1792, 2048, 1792])

    def test_notebook_task_067_structure_and_ast(self):
        """Validate HollyShit_Phase0_v3.ipynb structure, cell variables, and AST."""
        nb_path = os.path.join(WORKSPACE_ROOT, "notebooks", "HollyShit_Phase0_v3.ipynb")
        self.assertTrue(os.path.isfile(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        # Check total cells
        self.assertEqual(len(nb["cells"]), 8)

        # Cell 3 should declare DATA_SOURCE and GDRIVE_DIR
        cell3_text = "".join(nb["cells"][3]["source"])
        self.assertIn('DATA_SOURCE = "ms"', cell3_text)
        self.assertIn('GDRIVE_DIR = "/content/drive/MyDrive/hollyshit/embs"', cell3_text)

        # Cell 4 should filter ModelScope temp artifacts and run pre-flight NPZ integrity scan/repair
        cell4_text = "".join(nb["cells"][4]["source"])
        self.assertIn("._____temp/", cell4_text)
        self.assertIn("is_valid_npz_archive", cell4_text)
        self.assertIn("repair_gdrive_chunk_from_remote", cell4_text)

        # Optional download-to-gdrive cell (index 5)
        cell5_text = "".join(nb["cells"][5]["source"])
        self.assertIn("DOWNLOAD_TO_GDRIVE", cell5_text)
        self.assertIn("dataset_file_download", cell5_text)
        self.assertIn("._____temp/", cell5_text)
        self.assertIn("local_dir=GDRIVE_DIR", cell5_text)
        self.assertIn("is_valid_npz_archive", cell5_text)
        self.assertIn("validate_npz_archive", cell5_text)

        # Training cell (index 6)
        train_cell_text = "".join(nb["cells"][6]["source"])
        self.assertIn("--data_source $DATA_SOURCE", train_cell_text)
        self.assertIn('--gdrive_dir "$GDRIVE_DIR"', train_cell_text)
        self.assertIn("--save_steps 2000", train_cell_text)

        # AST compile check on all code cells
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            cleaned = []
            in_cont = False
            for line in cell["source"]:
                s = line.strip()
                if in_cont:
                    cleaned.append("# " + line)
                    if not s.endswith("\\"):
                        in_cont = False
                elif s.startswith(("!", "%")):
                    cleaned.append("# " + line)
                    if s.endswith("\\"):
                        in_cont = True
                else:
                    cleaned.append(line)

            fixed = []
            lines = "".join(cleaned).splitlines()
            for l_idx, l in enumerate(lines):
                fixed.append(l)
                if not l.strip().startswith("#") and l.strip().endswith(":"):
                    has_body = False
                    for nxt in lines[l_idx + 1:]:
                        if not nxt.strip():
                            continue
                        if nxt.strip().startswith("#"):
                            continue
                        if len(nxt) - len(nxt.lstrip()) > len(l) - len(l.lstrip()):
                            has_body = True
                        break
                    if not has_body:
                        indent = len(l) - len(l.lstrip()) + 4
                        fixed.append(" " * indent + "pass")

            code_str = "\n".join(fixed)
            ast.parse(code_str)

    # --------------------------------------------------------------------------
    # 7. Test Nested ModelScope Cache Resolution & Local Router Protection (Task 068)
    # --------------------------------------------------------------------------
    def test_gdrive_nested_modelscope_cache_async_prefetch(self):
        """
        Verify Google Drive mode resolves nested ModelScope cache paths
        (<gdrive_dir>/catclever/emb_npy/<prefix>/<chunk>.npz), ignores `._____temp/`
        corrupt/incomplete artifacts, stages to mock_cache_dir via async prefetch,
        cleans mock_cache_dir on close(), and never touches nested originals.
        """
        nested_root = os.path.join(self.mock_gdrive_dir, "catclever", "emb_npy")
        self._create_mock_chunk_files(nested_root, start=0, end=100)

        # Plant corrupt/dummy files under ._____temp (both nested and shorter paths) & .incomplete
        temp_nested = os.path.join(
            self.mock_gdrive_dir,
            "._____temp",
            "catclever",
            "emb_npy",
            self.patterns["bge"].format(start=0, end=100),
        )
        os.makedirs(os.path.dirname(temp_nested), exist_ok=True)
        with open(temp_nested, "wb") as f:
            f.write(b"corrupt_temp_npz_bytes")

        temp_short = os.path.join(
            self.mock_gdrive_dir,
            "._____temp",
            self.patterns["bge"].format(start=0, end=100),
        )
        os.makedirs(os.path.dirname(temp_short), exist_ok=True)
        with open(temp_short, "wb") as f:
            f.write(b"corrupt_short_temp_npz_bytes")

        for m_name in self.models:
            ghost_temp = os.path.join(
                self.mock_gdrive_dir,
                "._____temp",
                "catclever",
                "emb_npy",
                self.patterns[m_name].format(start=900, end=1000),
            )
            os.makedirs(os.path.dirname(ghost_temp), exist_ok=True)
            with open(ghost_temp, "wb") as f:
                f.write(b"ghost_temp_chunk")

        incomplete_file = os.path.join(
            nested_root, self.patterns["bge"].format(start=0, end=100) + ".incomplete"
        )
        with open(incomplete_file, "wb") as f:
            f.write(b"partial_download")

        orig_files = [
            os.path.join(nested_root, self.patterns[m].format(start=0, end=100))
            for m in self.models
        ]
        orig_snapshot = {p: (os.path.getsize(p), os.path.getmtime(p)) for p in orig_files}

        loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=self.patterns,
            data_source="gdrive",
            gdrive_dir=self.mock_gdrive_dir,
            cache_dir=self.mock_cache_dir,
            batch_size=32,
            shuffle=False,
            lazy_start=False,
            auto_cleanup=True,
            embedding_only=True,
            backend="torch",
        )

        self.assertEqual(loader.chunk_bounds, [(0, 100)])
        self.assertEqual(loader.total_samples, 100)
        for indexed_path in loader._gdrive_file_map.values():
            self.assertNotIn("._____temp", indexed_path)
            self.assertFalse(indexed_path.endswith(".incomplete"))

        staged = glob.glob(os.path.join(self.mock_cache_dir, "**", "*.npz"), recursive=True)
        self.assertEqual(len(staged), 5)

        total_samples = 0
        for _t, embs, _m in loader:
            self.assertEqual(len(embs), 5)
            for idx, dim in enumerate(self.dims):
                self.assertEqual(embs[idx].shape[1], dim)
            total_samples += embs[0].shape[0]
        self.assertEqual(total_samples, 100)

        loader.close()

        remaining_cache = glob.glob(os.path.join(self.mock_cache_dir, "**", "*.npz"), recursive=True)
        self.assertEqual(remaining_cache, [])

        for p, (orig_size, orig_mtime) in orig_snapshot.items():
            self.assertTrue(os.path.isfile(p))
            self.assertEqual(os.path.getsize(p), orig_size)
            self.assertEqual(os.path.getmtime(p), orig_mtime)

    def test_gdrive_nested_modelscope_cache_sync_no_prefetch_router(self):
        """
        Exercise the exact Colab --no-prefetch call stack:
        Phase1_ChunkedNpzDataLoader(..., lazy_start=True) + attach_chunk_download_router
        + disable_chunk_prefetch across 2 nested chunks, plus Phase 1 attach_chunk_download_router.
        """
        import numpy as np

        nested_root = os.path.join(self.mock_gdrive_dir, "catclever", "emb_npy")
        self._create_mock_chunk_files(nested_root, start=0, end=64)
        self._create_mock_chunk_files(nested_root, start=64, end=128)

        temp_corrupt = os.path.join(
            self.mock_gdrive_dir,
            "._____temp",
            "catclever",
            "emb_npy",
            self.patterns["bge"].format(start=0, end=64),
        )
        os.makedirs(os.path.dirname(temp_corrupt), exist_ok=True)
        with open(temp_corrupt, "wb") as f:
            f.write(b"corrupt_temp_file")

        orig_files = []
        for s, e in ((0, 64), (64, 128)):
            for m in self.models:
                orig_files.append(os.path.join(nested_root, self.patterns[m].format(start=s, end=e)))
        orig_snapshot = {p: (os.path.getsize(p), os.path.getmtime(p)) for p in orig_files}

        loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=self.patterns,
            local_npz_dir=self.mock_cache_dir,
            cache_dir=self.mock_cache_dir,
            batch_size=32,
            shuffle=False,
            lazy_start=True,
            auto_cleanup=True,
            embedding_only=True,
            backend="torch",
            data_source="gdrive",
            gdrive_dir=self.mock_gdrive_dir,
        )
        loader = attach_chunk_download_router(loader, self.mock_cache_dir, self.mock_cache_dir)
        loader = disable_chunk_prefetch(loader)

        self.assertEqual(loader.chunk_bounds, [(0, 64), (64, 128)])
        it = iter(loader)

        # Chunk 0 staged in mock_cache_dir
        staged_c0 = sorted(
            os.path.basename(p)
            for p in glob.glob(os.path.join(self.mock_cache_dir, "**", "*.npz"), recursive=True)
        )
        self.assertEqual(len(staged_c0), 5)
        self.assertTrue(all(fn.endswith("0000000_0000064.npz") for fn in staged_c0))

        # Consume 2 batches of chunk 0 (64 samples)
        _, b0, _ = next(it)
        _, b1, _ = next(it)
        self.assertEqual(b0[0].shape[0] + b1[0].shape[0], 64)

        # Batch 3 transitions to chunk 1 and must clean chunk 0 from cache_dir
        _, b2, _ = next(it)
        staged_c1 = sorted(
            os.path.basename(p)
            for p in glob.glob(os.path.join(self.mock_cache_dir, "**", "*.npz"), recursive=True)
        )
        self.assertEqual(len(staged_c1), 5)
        self.assertTrue(all(fn.endswith("0000064_0000128.npz") for fn in staged_c1))

        _, b3, _ = next(it)
        self.assertEqual(b2[0].shape[0] + b3[0].shape[0], 64)

        with self.assertRaises(StopIteration):
            next(it)
        loader.close()
        self.assertEqual(
            glob.glob(os.path.join(self.mock_cache_dir, "**", "*.npz"), recursive=True),
            [],
        )

        # Also exercise Phase 1 attach_chunk_download_router with nested gdrive_dir
        p1_cache_dir = os.path.join(self.temp_dir, "p1_cache")
        os.makedirs(p1_cache_dir, exist_ok=True)
        p1_loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=self.patterns,
            local_npz_dir=p1_cache_dir,
            cache_dir=p1_cache_dir,
            batch_size=32,
            shuffle=False,
            lazy_start=True,
            auto_cleanup=True,
            embedding_only=True,
            backend="torch",
            data_source="gdrive",
            gdrive_dir=self.mock_gdrive_dir,
        )
        p1_loader = attach_phase1_chunk_download_router(p1_loader, p1_cache_dir, p1_cache_dir)
        for m_name in self.models:
            cand = self.patterns[m_name].format(start=0, end=64)
            resolved = p1_loader._resolve_npz_path(cand)
            self.assertTrue(os.path.abspath(resolved).startswith(os.path.abspath(p1_cache_dir) + os.sep))
            self.assertEqual(np.load(resolved)["features"].shape[0], 64)
        p1_loader.close()

        # Verify all persistent nested gdrive originals remain completely untouched
        for p, (orig_size, orig_mtime) in orig_snapshot.items():
            self.assertTrue(os.path.isfile(p))
            self.assertEqual(os.path.getsize(p), orig_size)
            self.assertEqual(os.path.getmtime(p), orig_mtime)

    def test_local_nested_and_flat_not_moved_by_router(self):
        """
        Verify data_source='local' with nested or flat layout via attach_chunk_download_router
        returns the persistent original path without moving (os.replace) or deleting it.
        """
        nested_local_root = os.path.join(self.mock_local_dir, "catclever", "emb_npy")
        self._create_mock_chunk_files(nested_local_root, start=0, end=64)

        loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=self.patterns,
            data_source="local",
            local_npz_dir=self.mock_local_dir,
            cache_dir=self.mock_cache_dir,
            batch_size=32,
            shuffle=False,
            lazy_start=True,
            auto_cleanup=True,
            embedding_only=True,
            backend="torch",
        )
        loader = attach_chunk_download_router(loader, self.mock_local_dir, self.mock_cache_dir)

        for m_name in self.models:
            cand_name = self.patterns[m_name].format(start=0, end=64)
            expected_nested = os.path.abspath(os.path.join(nested_local_root, cand_name))
            resolved = loader._resolve_npz_path(cand_name)
            self.assertEqual(os.path.abspath(resolved), expected_nested)
            self.assertTrue(os.path.isfile(expected_nested))
            self.assertFalse(os.path.exists(os.path.join(self.mock_local_dir, cand_name)))

        loader = disable_chunk_prefetch(loader)
        total = 0
        for _t, embs, _m in loader:
            total += embs[0].shape[0]
        self.assertEqual(total, 64)
        loader.close()

        for m_name in self.models:
            expected_nested = os.path.abspath(
                os.path.join(nested_local_root, self.patterns[m_name].format(start=0, end=64))
            )
            self.assertTrue(os.path.isfile(expected_nested))

        # Verify flat local layout is not moved into subdirs by either Phase 0 or Phase 1 router
        import numpy as np

        flat_local_dir = os.path.join(self.temp_dir, "local_flat")
        os.makedirs(flat_local_dir, exist_ok=True)
        flat_patterns = {
            m: (
                "qwen_embeddings_chunk_{start:07d}_{end:07d}.npz"
                if m == "qwen"
                else os.path.basename(p)
            )
            for m, p in self.patterns.items()
        }
        for m_name, dim in zip(self.models, self.dims):
            flat_f = os.path.join(flat_local_dir, flat_patterns[m_name].format(start=0, end=64))
            np.savez_compressed(flat_f, features=np.random.randn(64, dim).astype(np.float32))

        flat_loader_p0 = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=flat_patterns,
            data_source="local",
            local_npz_dir=flat_local_dir,
            cache_dir=self.mock_cache_dir,
            batch_size=32,
            shuffle=False,
            lazy_start=True,
            auto_cleanup=True,
            embedding_only=True,
            backend="torch",
        )
        flat_loader_p0 = attach_chunk_download_router(flat_loader_p0, flat_local_dir, self.mock_cache_dir)
        for m_name in self.models:
            cand_with_subdir = f"{m_name}/{flat_patterns[m_name].format(start=0, end=64)}"
            expected_flat = os.path.abspath(
                os.path.join(flat_local_dir, flat_patterns[m_name].format(start=0, end=64))
            )
            resolved_p0 = flat_loader_p0._resolve_npz_path(cand_with_subdir)
            self.assertEqual(os.path.abspath(resolved_p0), expected_flat)
            self.assertTrue(os.path.isfile(expected_flat))
            self.assertFalse(os.path.exists(os.path.join(flat_local_dir, cand_with_subdir)))
        flat_loader_p0.close()

        flat_loader_p1 = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=flat_patterns,
            data_source="local",
            local_npz_dir=flat_local_dir,
            cache_dir=self.mock_cache_dir,
            batch_size=32,
            shuffle=False,
            lazy_start=True,
            auto_cleanup=True,
            embedding_only=True,
            backend="torch",
        )
        flat_loader_p1 = attach_phase1_chunk_download_router(flat_loader_p1, flat_local_dir, self.mock_cache_dir)
        for m_name in self.models:
            cand_with_subdir = f"{m_name}/{flat_patterns[m_name].format(start=0, end=64)}"
            expected_flat = os.path.abspath(
                os.path.join(flat_local_dir, flat_patterns[m_name].format(start=0, end=64))
            )
            resolved_p1 = flat_loader_p1._resolve_npz_path(cand_with_subdir)
            self.assertEqual(os.path.abspath(resolved_p1), expected_flat)
            self.assertTrue(os.path.isfile(expected_flat))
            self.assertFalse(os.path.exists(os.path.join(flat_local_dir, cand_with_subdir)))
        flat_loader_p1.close()

        # Also check direct resolve_gdrive_chunk_file lookup behavior
        self.assertEqual(
            resolve_gdrive_chunk_file(
                self.mock_local_dir,
                self.patterns["bge"].format(start=0, end=64),
                source_label="local",
            ),
            os.path.abspath(os.path.join(nested_local_root, self.patterns["bge"].format(start=0, end=64))),
        )

    # --------------------------------------------------------------------------
    # 8. Test Corrupt/Truncated/Missing Google Drive NPZ Self-Healing (Task 069)
    # --------------------------------------------------------------------------
    def test_validate_npz_archive_catches_truncated_and_corrupt_files(self):
        """
        Verify validate_npz_archive / is_valid_npz_archive catches:
        1) Valid .npz -> ((rows, cols), 'float32') / True
        2) Truncated .npz (> 2048 bytes missing EOF central dir) -> BadZipFile / False
        3) Valid zip missing 'features.npy' -> KeyError / False
        4) 0-byte file -> ValueError / False
        """
        import numpy as np

        valid_path = os.path.join(self.temp_dir, "valid_chunk.npz")
        np.savez_compressed(valid_path, features=np.random.randn(32, 64).astype(np.float32))
        shape, dtype_str = validate_npz_archive(valid_path)
        self.assertEqual(shape, (32, 64))
        self.assertEqual(dtype_str, "float32")
        self.assertTrue(is_valid_npz_archive(valid_path))

        # Truncated real .npz (> 2048 bytes, missing trailing ZIP central directory)
        big_valid_path = os.path.join(self.temp_dir, "big_valid.npz")
        np.savez_compressed(big_valid_path, features=np.random.randn(64, 128).astype(np.float32))
        with open(big_valid_path, "rb") as rf:
            raw_bytes = rf.read()
        self.assertGreater(len(raw_bytes), 4096)

        truncated_real_path = os.path.join(self.temp_dir, "truncated_real.npz")
        with open(truncated_real_path, "wb") as wf:
            wf.write(raw_bytes[:-64])
        self.assertGreater(os.path.getsize(truncated_real_path), 2048)
        self.assertFalse(is_valid_npz_archive(truncated_real_path))
        with self.assertRaises(zipfile.BadZipFile):
            validate_npz_archive(truncated_real_path)

        # Truncated PK\x03\x04 stream without central directory
        truncated_pk_path = os.path.join(self.temp_dir, "truncated_pk.npz")
        with open(truncated_pk_path, "wb") as wf:
            wf.write(b"PK\x03\x04" + b"x" * 4092)
        self.assertFalse(is_valid_npz_archive(truncated_pk_path))
        with self.assertRaises(zipfile.BadZipFile):
            validate_npz_archive(truncated_pk_path)

        # Valid zip missing features.npy
        wrong_key_path = os.path.join(self.temp_dir, "wrong_key.npz")
        np.savez_compressed(wrong_key_path, other_array=np.ones((8, 16), dtype=np.float32))
        self.assertFalse(is_valid_npz_archive(wrong_key_path))
        with self.assertRaises(KeyError):
            validate_npz_archive(wrong_key_path)

        # 0-byte file
        empty_path = os.path.join(self.temp_dir, "empty.npz")
        with open(empty_path, "wb"):
            pass
        self.assertFalse(is_valid_npz_archive(empty_path))
        with self.assertRaises(ValueError):
            validate_npz_archive(empty_path)

    def test_gdrive_corrupt_chunk_online_self_healing_sync_no_prefetch(self):
        """
        Reproduce the exact Step 2260 crash:
        `gte_qwen/gte_qwen2_embeddings_chunk_0000100_0000200.npz` inside
        `<mock_gdrive_dir>/catclever/emb_npy/gte_qwen/...` is a 4096-byte truncated non-zip file,
        while the other 9 files across chunks `0_100` and `100_200` are healthy.
        Verify zero crash, all 200 samples load, in-place atomic healing of the broken nested file,
        no leftover `.repair_*.tmp`, and 100% untouched `(size, mtime)` on the 9 healthy files.
        """
        import numpy as np

        nested_root = os.path.join(self.mock_gdrive_dir, "catclever", "emb_npy")
        self._create_mock_chunk_files(nested_root, start=0, end=100)
        self._create_mock_chunk_files(nested_root, start=100, end=200)

        qwen_cand = self.patterns["qwen"].format(start=100, end=200)
        corrupt_qwen_path = os.path.abspath(os.path.join(nested_root, qwen_cand))
        with open(corrupt_qwen_path, "wb") as wf:
            wf.write(b"PK\x03\x04" + b"x" * 4092)
        self.assertEqual(os.path.getsize(corrupt_qwen_path), 4096)
        self.assertFalse(is_valid_npz_archive(corrupt_qwen_path))

        all_initial_files = [
            os.path.abspath(os.path.join(nested_root, self.patterns[m].format(start=s, end=e)))
            for s, e in ((0, 100), (100, 200))
            for m in self.models
        ]
        healthy_9 = [p for p in all_initial_files if p != corrupt_qwen_path]
        self.assertEqual(len(healthy_9), 9)
        healthy_snapshot = {p: (os.path.getsize(p), os.path.getmtime(p)) for p in healthy_9}

        remote_fixture_dir = os.path.join(self.temp_dir, "remote_ms_fixture")
        remote_qwen_clean = os.path.join(remote_fixture_dir, qwen_cand)
        os.makedirs(os.path.dirname(remote_qwen_clean), exist_ok=True)
        np.savez_compressed(
            remote_qwen_clean,
            features=np.random.randn(100, 3584).astype(np.float32),
        )

        def _fake_ms_download(repo_id, file_path, cache_dir=None, **kwargs):
            self.assertEqual(repo_id, "catclever/emb_npy")
            self.assertEqual(file_path, qwen_cand)
            out_p = os.path.join(cache_dir, "catclever", "emb_npy", file_path)
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            shutil.copy2(remote_qwen_clean, out_p)
            return out_p

        with patch(
            "modelscope.hub.file_download.dataset_file_download",
            side_effect=_fake_ms_download,
        ) as mock_ms_dl:
            loader = Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                local_npz_dir=self.mock_cache_dir,
                cache_dir=self.mock_cache_dir,
                batch_size=32,
                shuffle=False,
                lazy_start=True,
                auto_cleanup=True,
                embedding_only=True,
                backend="torch",
                data_source="gdrive",
                gdrive_dir=self.mock_gdrive_dir,
            )
            loader = attach_chunk_download_router(loader, self.mock_cache_dir, self.mock_cache_dir)
            loader = disable_chunk_prefetch(loader)

            total_samples = 0
            for _tok, batch_embs, _mask in loader:
                self.assertEqual(len(batch_embs), 5)
                for idx, expected_dim in enumerate(self.dims):
                    self.assertEqual(batch_embs[idx].shape[1], expected_dim)
                total_samples += batch_embs[0].shape[0]

            self.assertEqual(total_samples, 200)
            self.assertEqual(mock_ms_dl.call_count, 1)
            loader.close()

        # Broken nested file on Google Drive was healed in-place!
        self.assertTrue(is_valid_npz_archive(corrupt_qwen_path))
        self.assertEqual(np.load(corrupt_qwen_path)["features"].shape, (100, 3584))

        # No .repair_*.tmp leftovers and no duplicate .npz files in mock_gdrive_dir
        tmp_leftovers = glob.glob(
            os.path.join(self.mock_gdrive_dir, "**", "*repair*"), recursive=True
        )
        self.assertEqual(tmp_leftovers, [])
        final_gd_npz = glob.glob(
            os.path.join(self.mock_gdrive_dir, "**", "*.npz"), recursive=True
        )
        self.assertEqual(len(final_gd_npz), 10)

        # All other 9 healthy persistent files are 100% untouched
        for p, (orig_size, orig_mtime) in healthy_snapshot.items():
            self.assertTrue(os.path.isfile(p))
            self.assertEqual(os.path.getsize(p), orig_size)
            self.assertEqual(os.path.getmtime(p), orig_mtime)

    def test_gdrive_corrupt_chunk_hf_fallback_when_ms_fails(self):
        """
        Verify that if ModelScope raises an exception during repair_gdrive_chunk_from_remote,
        it falls back to Hugging Face (_download_hf_dataset_file), heals the broken Google Drive
        file in-place, and loads the features cleanly.
        """
        import numpy as np

        nested_root = os.path.join(self.mock_gdrive_dir, "catclever", "emb_npy")
        self._create_mock_chunk_files(nested_root, start=0, end=100)

        qwen_cand = self.patterns["qwen"].format(start=0, end=100)
        corrupt_qwen_path = os.path.abspath(os.path.join(nested_root, qwen_cand))
        with open(corrupt_qwen_path, "wb") as wf:
            wf.write(b"PK\x03\x04" + b"z" * 4092)
        self.assertFalse(is_valid_npz_archive(corrupt_qwen_path))

        hf_fixture_dir = os.path.join(self.temp_dir, "remote_hf_fixture")
        hf_qwen_clean = os.path.join(hf_fixture_dir, qwen_cand)
        os.makedirs(os.path.dirname(hf_qwen_clean), exist_ok=True)
        np.savez_compressed(
            hf_qwen_clean,
            features=np.random.randn(100, 3584).astype(np.float32),
        )

        def _fake_hf_download(repo_id, filename, cache_dir):
            self.assertEqual(repo_id, "drunkencat/emb_npy")
            self.assertEqual(filename, qwen_cand)
            out_p = os.path.join(cache_dir, filename)
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            shutil.copy2(hf_qwen_clean, out_p)
            return out_p

        with patch(
            "modelscope.hub.file_download.dataset_file_download",
            side_effect=RuntimeError("Simulated ModelScope outage"),
        ), patch(
            "training.data.alignment_dataloader._download_hf_dataset_file",
            side_effect=_fake_hf_download,
        ) as mock_hf_dl, patch("training.data.alignment_dataloader.time.sleep"):
            loader = Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                local_npz_dir=self.mock_cache_dir,
                cache_dir=self.mock_cache_dir,
                batch_size=50,
                shuffle=False,
                lazy_start=True,
                auto_cleanup=True,
                embedding_only=True,
                backend="torch",
                data_source="gdrive",
                gdrive_dir=self.mock_gdrive_dir,
            )
            loader = attach_chunk_download_router(loader, self.mock_cache_dir, self.mock_cache_dir)
            loader = disable_chunk_prefetch(loader)

            total = 0
            for _tok, batch_embs, _mask in loader:
                total += batch_embs[0].shape[0]
            self.assertEqual(total, 100)
            self.assertEqual(mock_hf_dl.call_count, 1)
            loader.close()

        self.assertTrue(is_valid_npz_archive(corrupt_qwen_path))
        self.assertEqual(np.load(corrupt_qwen_path)["features"].shape, (100, 3584))

    def test_gdrive_single_teacher_missing_chunk_union_auto_heal(self):
        """
        Verify that if 1 of 5 teacher files for chunk `100_200` is completely missing from
        `mock_gdrive_dir`, `Phase1_ChunkedNpzDataLoader.__init__` includes `(100, 200)` via the
        union-repair queue and `_prefetch_worker` heals it online into `mock_gdrive_dir`.
        """
        import numpy as np

        nested_root = os.path.join(self.mock_gdrive_dir, "catclever", "emb_npy")
        self._create_mock_chunk_files(nested_root, start=0, end=100)
        self._create_mock_chunk_files(nested_root, start=100, end=200)

        youtu_cand = self.patterns["youtu"].format(start=100, end=200)
        missing_youtu_nested = os.path.abspath(os.path.join(nested_root, youtu_cand))
        os.remove(missing_youtu_nested)
        self.assertFalse(os.path.exists(missing_youtu_nested))

        existing_9 = glob.glob(
            os.path.join(self.mock_gdrive_dir, "**", "*.npz"), recursive=True
        )
        self.assertEqual(len(existing_9), 9)
        healthy_snapshot = {
            os.path.abspath(p): (os.path.getsize(p), os.path.getmtime(p))
            for p in existing_9
        }

        remote_fixture_dir = os.path.join(self.temp_dir, "remote_youtu_fixture")
        remote_youtu_clean = os.path.join(remote_fixture_dir, youtu_cand)
        os.makedirs(os.path.dirname(remote_youtu_clean), exist_ok=True)
        np.savez_compressed(
            remote_youtu_clean,
            features=np.random.randn(100, 2048).astype(np.float32),
        )

        def _fake_ms_download(repo_id, file_path, cache_dir=None, **kwargs):
            self.assertEqual(file_path, youtu_cand)
            out_p = os.path.join(cache_dir, file_path)
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            shutil.copy2(remote_youtu_clean, out_p)
            return out_p

        with patch(
            "modelscope.hub.file_download.dataset_file_download",
            side_effect=_fake_ms_download,
        ) as mock_ms_dl:
            loader = Phase1_ChunkedNpzDataLoader(
                parquet_path="",
                models=self.models,
                chunk_patterns=self.patterns,
                data_source="gdrive",
                gdrive_dir=self.mock_gdrive_dir,
                cache_dir=self.mock_cache_dir,
                batch_size=50,
                shuffle=False,
                lazy_start=False,
                auto_cleanup=True,
                embedding_only=True,
                backend="torch",
            )
            self.assertEqual(loader.chunk_bounds, [(0, 100), (100, 200)])
            self.assertEqual(loader.total_samples, 200)

            total_samples = 0
            for _tok, batch_embs, _mask in loader:
                self.assertEqual(len(batch_embs), 5)
                total_samples += batch_embs[0].shape[0]
            self.assertEqual(total_samples, 200)
            self.assertEqual(mock_ms_dl.call_count, 1)
            loader.close()

        healed_youtu = resolve_gdrive_chunk_file(
            self.mock_gdrive_dir, youtu_cand, source_label="Google Drive"
        )
        self.assertTrue(is_valid_npz_archive(healed_youtu))
        self.assertEqual(np.load(healed_youtu)["features"].shape, (100, 2048))

        # All 9 pre-existing healthy files remain untouched
        for p, (orig_size, orig_mtime) in healthy_snapshot.items():
            self.assertTrue(os.path.isfile(p))
            self.assertEqual(os.path.getsize(p), orig_size)
            self.assertEqual(os.path.getmtime(p), orig_mtime)


if __name__ == "__main__":
    unittest.main()
