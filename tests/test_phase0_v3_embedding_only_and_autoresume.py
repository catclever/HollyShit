import json
import os
import re
import sys
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

NOTEBOOK_PATH = os.path.join(
    PROJECT_ROOT,
    "notebooks",
    "HollyShit_Phase0_v3.ipynb",
)


def _strip_ipython_magics(cell_source: str) -> str:
    """
    Replaces IPython `!` shell commands (including `\\` line continuations) and `%` line
    magics with `pass` so pure Python `compile(..., 'exec')` can validate syntax.
    """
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


def test_colab_notebook_structure_and_syntax():
    print("\n--- [Test 4] Colab Notebook JSON Schema, Flags & Python Cell Syntax ---")
    assert os.path.isfile(NOTEBOOK_PATH), f"Missing notebook: {NOTEBOOK_PATH}"

    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    assert nb.get("nbformat") == 4, f"Expected nbformat=4, got {nb.get('nbformat')}"
    assert nb.get("metadata", {}).get("accelerator") == "GPU"
    cells = nb.get("cells", [])
    assert len(cells) == 7, f"Expected 7 cells (Cells 0..6), got {len(cells)}"
    assert cells[0]["cell_type"] == "markdown"

    full_source_joined = ""
    for idx, cell in enumerate(cells):
        src_list = cell.get("source", [])
        assert isinstance(src_list, list) and len(src_list) > 0, f"Cell {idx} has empty source"
        cell_text = "".join(src_list)
        full_source_joined += "\n" + cell_text
        if cell["cell_type"] == "code":
            py_code = _strip_ipython_magics(cell_text)
            compile(py_code, f"<notebook_cell_{idx}>", "exec")

    expected_markers = [
        "catclever/emb_npy",
        "/content/embs_cache",
        "training/train_phase0_v3_cuda.py",
        "--no-prefetch",
        "--keep_last_ckpts 3",
        "--auto_resume",
        "sense_fuser.safetensors",
        "god_encoder.safetensors",
        "drive.flush_and_unmount()",
    ]
    for marker in expected_markers:
        assert marker in full_source_joined, f"Missing expected marker in notebook: {marker}"

    print("✅ Colab Notebook JSON structure, flags, and Python syntax verified.")


def test_chunked_npz_dataloader_embedding_only():
    import numpy as np
    import torch

    from training.data.alignment_dataloader import (
        Phase1_ChunkedNpzDataLoader,
    )
    from training.train_phase0_v3_cuda import (
        attach_chunk_download_router,
        disable_chunk_prefetch,
        sample_contiguous_triplets_from_loader,
    )

    print("\n--- [Test 1] Phase1_ChunkedNpzDataLoader (embedding_only=True, No Parquet) ---")
    models = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
    chunk_patterns = {
        "bge": "bge_m3/bge_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "qwen": "gte_qwen/gte_qwen2_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "xiaobu": "xiaobu/xiaobu_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "youtu": "youtu/youtu_embeddings_chunk_{start:07d}_{end:07d}.npz",
        "conan_v1": "conan/conan_v1_embeddings_chunk_{start:07d}_{end:07d}.npz",
    }
    emb_dims = [16, 32, 24, 20, 24]

    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Chunk 0: 0..20 across all 5 models
        # Chunk 1 (tail): 20..33 for bge/qwen/xiaobu, 20..40 (zero-padded) for youtu/conan_v1
        for m_name, dim in zip(models, emb_dims):
            rel_0 = chunk_patterns[m_name].format(start=0, end=20)
            p0 = os.path.join(tmp_dir, rel_0)
            os.makedirs(os.path.dirname(p0), exist_ok=True)
            np.savez_compressed(
                p0, features=rng.standard_normal((20, dim)).astype(np.float16)
            )

            tail_end = 40 if m_name in {"youtu", "conan_v1"} else 33
            rel_1 = chunk_patterns[m_name].format(start=20, end=tail_end)
            p1 = os.path.join(tmp_dir, rel_1)
            np.savez_compressed(
                p1, features=rng.standard_normal((tail_end - 20, dim)).astype(np.float16)
            )

        loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="/nonexistent/does_not_exist.parquet",
            models=models,
            chunk_patterns=chunk_patterns,
            tokenizer=None,
            ms_repo_id=None,
            chunk_size=20,
            local_npz_dir=tmp_dir,
            cache_dir=tmp_dir,
            batch_size=8,
            shuffle=True,
            seed=42,
            lazy_start=True,
            auto_cleanup=False,
            backend="torch",
            embedding_only=True,
        )
        loader = attach_chunk_download_router(loader, tmp_dir, tmp_dir)
        loader = disable_chunk_prefetch(loader)

        assert loader.text_chunks is None
        assert loader.chunk_bounds == [(0, 20), (20, 33)], f"Got {loader.chunk_bounds}"
        assert loader.total_samples == 33, f"Expected total_samples=33, got {loader.total_samples}"

        seen_rows = 0
        consumed_rows = 0
        saved_mid_state = None
        expected_post_resume_bge = []
        for step_idx, (tok, batch_embs, mask) in enumerate(loader):
            assert tok is None and mask is None
            assert len(batch_embs) == 5
            bsz = batch_embs[0].shape[0]
            for emb, dim in zip(batch_embs, emb_dims):
                assert emb.dtype == torch.float32
                assert emb.shape == (bsz, dim)
            triplets = sample_contiguous_triplets_from_loader(
                loader, num_triplets=6, device=torch.device("cpu"), rng=rng
            )
            assert triplets is not None
            assert len(triplets[0]) == 5 and triplets[0][0].shape[1] == emb_dims[0]
            seen_rows += bsz
            if step_idx == 1:
                saved_mid_state = loader.state_dict()
                consumed_rows = seen_rows
            elif step_idx > 1:
                expected_post_resume_bge.append(batch_embs[0].clone())

        assert seen_rows == 33, f"Expected 33 yielded rows across epoch, got {seen_rows}"
        assert saved_mid_state is not None and consumed_rows > 0

        # Verify state_dict / load_state_dict resume without parquet
        loader_resumed = Phase1_ChunkedNpzDataLoader(
            parquet_path="/nonexistent/does_not_exist.parquet",
            models=models,
            chunk_patterns=chunk_patterns,
            tokenizer=None,
            ms_repo_id=None,
            chunk_size=20,
            local_npz_dir=tmp_dir,
            cache_dir=tmp_dir,
            batch_size=8,
            shuffle=True,
            seed=42,
            lazy_start=True,
            auto_cleanup=False,
            backend="torch",
            embedding_only=True,
        )
        loader_resumed = attach_chunk_download_router(loader_resumed, tmp_dir, tmp_dir)
        loader_resumed = disable_chunk_prefetch(loader_resumed)
        loader_resumed.load_state_dict(saved_mid_state)

        resumed_batches = [b for _, b, _ in loader_resumed]
        rem_rows = sum(b[0].shape[0] for b in resumed_batches)
        assert consumed_rows + rem_rows == 33, (
            f"Expected consumed_rows ({consumed_rows}) + rem_rows ({rem_rows}) == 33"
        )
        assert len(resumed_batches) == len(expected_post_resume_bge), (
            f"Expected {len(expected_post_resume_bge)} post-resume batches, got {len(resumed_batches)}"
        )
        for rb, exp_bge in zip(resumed_batches, expected_post_resume_bge):
            assert torch.allclose(rb[0], exp_bge), "Resumed batch embeddings diverged from uninterrupted stream!"

    print("✅ Phase1_ChunkedNpzDataLoader embedding_only=True + tail-bound intersection + resume verified.")


def test_multi_emb_dataloader_embedding_only():
    import numpy as np
    import torch

    from training.data.alignment_dataloader import (
        Phase1_MultiEmbDataLoader,
    )

    print("\n--- [Test 2] Phase1_MultiEmbDataLoader (embedding_only=True, No Parquet) ---")
    emb_dims = [16, 32, 24, 20, 24]
    n_rows = 25
    rng = np.random.default_rng(7)

    with tempfile.TemporaryDirectory() as tmp_dir:
        emb_paths = []
        for idx, dim in enumerate(emb_dims):
            p = os.path.join(tmp_dir, f"model_{idx}_embeddings.npy")
            np.save(p, rng.standard_normal((n_rows, dim)).astype(np.float16))
            emb_paths.append(p)

        loader = Phase1_MultiEmbDataLoader(
            parquet_path="/nonexistent/missing.parquet",
            emb_paths=emb_paths,
            tokenizer=None,
            batch_size=10,
            shuffle=True,
            backend="torch",
            embedding_only=True,
        )
        assert loader.total_samples == n_rows
        total_seen = 0
        for tok, batch_embs, mask in loader:
            assert tok is None and mask is None
            assert len(batch_embs) == 5
            bsz = batch_embs[0].shape[0]
            for emb, dim in zip(batch_embs, emb_dims):
                assert emb.dtype == torch.float32
                assert emb.shape == (bsz, dim)
            total_seen += bsz
        assert total_seen == n_rows

    print("✅ Phase1_MultiEmbDataLoader embedding_only=True verified.")


def test_checkpoint_autoresume_prune_and_manifold_stats():
    import torch
    import torch.optim as optim

    from model.phase0_adapter_cuda import SensoryFuserCUDA
    from model.phase0_god_encoder_cuda import (
        AsymmetricNextClauseHeadCUDA,
        GodEncoderCUDA,
        MultiViewReconstructionHeadsCUDA,
    )
    from training.train_phase0_v3_cuda import (
        load_manifold_stats_from_ckpt,
        prune_old_phase0_v3_checkpoints,
        resolve_latest_phase0_v3_checkpoint,
        save_phase0_v3_checkpoint,
    )

    print("\n--- [Test 3] Auto-Resume Resolution, Rolling Checkpoint Prune & manifold_stats Restore ---")
    emb_dims = [16, 32, 24, 20, 24]
    d_model = 32
    z_dim = 32
    device = torch.device("cpu")

    fuser = SensoryFuserCUDA(emb_dims=emb_dims, d_model=d_model).to(device)
    god_encoder = GodEncoderCUDA(d_model=d_model, z_dim=z_dim, sphere_scale=True).to(device)
    recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=z_dim, emb_dims=emb_dims).to(device)
    next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim).to(device)
    opt = optim.AdamW(list(fuser.parameters()) + list(god_encoder.parameters()), lr=3e-4)

    class _DummyLoader:
        def state_dict(self):
            return {
                "current_epoch": 1,
                "active_macro_idx_ptr": 3,
                "macro_chunk_indices": [2, 0, 1, 3],
                "active_micro_ptr": 128,
                "seed_snapshot": 42,
            }

    dummy_loader = _DummyLoader()
    prefix = "p0_v3_5models"

    with tempfile.TemporaryDirectory() as out_dir:
        for s in (100, 200, 300):
            save_phase0_v3_checkpoint(
                out_dir=out_dir,
                prefix=prefix,
                step=s,
                fuser=fuser,
                god_encoder=god_encoder,
                recon_heads=recon_heads,
                next_clause_head=next_head,
                optimizer=opt,
                dataloader=dummy_loader,
            )

        # Save an emergency checkpoint at step 350 (> 300): should be preferred by auto-resume
        save_phase0_v3_checkpoint(
            out_dir=out_dir,
            prefix=prefix,
            step=350,
            fuser=fuser,
            god_encoder=god_encoder,
            recon_heads=recon_heads,
            next_clause_head=next_head,
            optimizer=opt,
            dataloader=dummy_loader,
            is_emergency=True,
        )
        best_emerg = resolve_latest_phase0_v3_checkpoint(out_dir, prefix)
        assert best_emerg == os.path.join(out_dir, f"{prefix}_latest_emergency"), f"Got {best_emerg}"

        # Save regular checkpoint at step 400 with custom manifold_stats & prune with keep_last=2
        custom_mean = torch.arange(z_dim, dtype=torch.float32) * 0.01
        custom_std = torch.ones(z_dim, dtype=torch.float32) * 1.25
        custom_health = {"participation_ratio": 29.5, "mean_teacher_recon_cos": 0.912}

        ckpt_400 = save_phase0_v3_checkpoint(
            out_dir=out_dir,
            prefix=prefix,
            step=400,
            fuser=fuser,
            god_encoder=god_encoder,
            recon_heads=recon_heads,
            next_clause_head=next_head,
            optimizer=opt,
            dataloader=dummy_loader,
            z_mean_stat=custom_mean,
            z_std_stat=custom_std,
            health_metrics=custom_health,
        )
        prune_old_phase0_v3_checkpoints(out_dir, prefix, keep_last=2)

        remaining = sorted(os.listdir(out_dir))
        assert remaining == [f"{prefix}_step_300", f"{prefix}_step_400"], f"Remaining: {remaining}"

        resolved = resolve_latest_phase0_v3_checkpoint(out_dir, prefix)
        assert resolved == ckpt_400, f"Expected {ckpt_400}, got {resolved}"

        restored_mean, restored_std, restored_health, restored_step = load_manifold_stats_from_ckpt(
            resolved, device=device, z_dim=z_dim
        )
        assert restored_step == 400
        assert torch.allclose(restored_mean, custom_mean)
        assert torch.allclose(restored_std, custom_std)
        assert abs(restored_health["participation_ratio"] - 29.5) < 1e-6
        assert abs(restored_health["mean_teacher_recon_cos"] - 0.912) < 1e-6

    print("✅ Auto-resume, keep_last_ckpts pruning, and manifold_stats restoration verified.")


def main():
    test_colab_notebook_structure_and_syntax()
    test_chunked_npz_dataloader_embedding_only()
    test_multi_emb_dataloader_embedding_only()
    test_checkpoint_autoresume_prune_and_manifold_stats()
    print("\n🎉 ALL Task #060 Phase 0 v3 tests passed!")


if __name__ == "__main__":
    main()
