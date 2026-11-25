"""
Unit test suite for Kanban Task #070:
Phase 1 v2 Colab Notebook (`HollyShit_Phase1_v2.ipynb`) & Training Pipeline Hardening
(Checkpointing, Auto-Resume, Rolling Prune, Phase 0 v3 Teacher Auto-Discovery,
`--no-prefetch` Sync Iteration, and Parquet/NPZ Bound Clamping).
"""

import argparse
import ast
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from safetensors.torch import save_file as save_safetensors_file

WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from model.phase0_adapter_cuda import SensoryFuserCUDA
from model.phase0_god_encoder_cuda import GodEncoderCUDA
from model.phase1_charencoder_cuda import (
    TinyCharEncoderCUDA,
    load_mlx_safetensors_into_torch,
)
from training.core.char_tokenizer import CharTokenizer
from training.data.alignment_dataloader import Phase1_ChunkedNpzDataLoader
from training.losses.phase1_char_encoder_v2_loss import (
    AsymmetricNextClauseHeadCUDA,
    CharSubspaceAnchorHeadCUDA,
    OrderDirectionHeadCUDA,
    compute_phase1_v2_distill_loss,
    compute_token_subspace_vicreg_loss,
    evaluate_phase1_v2_health,
)
from training.train_phase1_charencoder_cuda import (
    _build_batch_contiguous_pairs,
    _infer_teacher_sphere_scale,
    attach_chunk_download_router,
    disable_chunk_prefetch,
    get_distill_parser,
    infer_teacher_arch_from_ckpt,
    prune_old_phase1_v2_checkpoints,
    resolve_latest_phase1_v2_checkpoint,
    resolve_or_fetch_parquet_path,
    resolve_p0_teacher_ckpt_dir,
    save_phase1_v2_checkpoint,
)


class _DummyDataLoader:
    def __init__(self, epoch: int = 1, macro_ptr: int = 2, micro_ptr: int = 64):
        self.epoch = epoch
        self.macro_ptr = macro_ptr
        self.micro_ptr = micro_ptr

    def state_dict(self):
        return {
            "current_epoch": self.epoch,
            "active_macro_idx_ptr": self.macro_ptr,
            "macro_chunk_indices": [1, 0, 2],
            "active_micro_ptr": self.micro_ptr,
            "seed_snapshot": 42,
        }


class TestTask070Phase1V2ColabReady(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_hollyshit_070_")
        self.models = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
        self.patterns = {
            "bge": "bge_m3/bge_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "qwen": "gte_qwen/gte_qwen2_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "xiaobu": "xiaobu/xiaobu_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "youtu": "youtu/youtu_embeddings_chunk_{start:07d}_{end:07d}.npz",
            "conan_v1": "conan/conan_v1_embeddings_chunk_{start:07d}_{end:07d}.npz",
        }
        self.dims = [16, 32, 24, 20, 24]

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_mock_p0_ckpt(self, ckpt_dir: str, step: int = 42000, sphere_scale: bool = True):
        os.makedirs(ckpt_dir, exist_ok=True)
        fuser = SensoryFuserCUDA(self.dims, d_model=32)
        god = GodEncoderCUDA(d_model=32, z_dim=32, sphere_scale=sphere_scale)
        save_safetensors_file(
            {k: v.cpu().contiguous() for k, v in fuser.state_dict().items()},
            os.path.join(ckpt_dir, "sense_fuser.safetensors"),
        )
        save_safetensors_file(
            {k: v.cpu().contiguous() for k, v in god.state_dict().items()},
            os.path.join(ckpt_dir, "god_encoder.safetensors"),
        )
        torch.save(
            {
                "global_step": int(step),
                "emb_dims": list(self.dims),
                "d_model": 32,
                "z_dim": 32,
                "sphere_scale": bool(sphere_scale),
                "health_metrics": {"participation_ratio": 28.4},
            },
            os.path.join(ckpt_dir, "manifold_stats.pt"),
        )
        with open(os.path.join(ckpt_dir, "dataloader.json"), "w", encoding="utf-8") as f:
            json.dump({"global_step": int(step), "current_epoch": 2}, f)

    # --------------------------------------------------------------------------
    # Test 1: Checkpoint Save, Resume, Rolling Prune & Downstream Safetensors
    # --------------------------------------------------------------------------
    def test_phase1_v2_checkpoint_save_resume_prune_and_downstream_safetensors(self):
        torch.manual_seed(70)
        vocab_size = 128
        d_model = 64
        z_dim = 64
        d_sub = 16

        student = TinyCharEncoderCUDA(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_layers=2,
            max_seq_len=64,
            z_dim=z_dim,
            d_sub=d_sub,
            pad_token_id=0,
        )
        with torch.no_grad():
            student.char_token_mean.copy_(torch.linspace(-0.25, 0.25, d_model))

        order_head = OrderDirectionHeadCUDA(z_dim=z_dim, hidden_dim=32)
        next_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim)
        anchor_head = CharSubspaceAnchorHeadCUDA(d_sub=d_sub, vocab_size=vocab_size)
        optimizer = optim.AdamW(
            list(student.parameters())
            + list(order_head.parameters())
            + list(next_head.parameters())
            + list(anchor_head.parameters()),
            lr=1.5e-4,
        )
        dummy_dl = _DummyDataLoader()
        parser = get_distill_parser()
        args = parser.parse_args(["--p0_ckpt", "mock_p0"])

        out_dir = os.path.join(self.temp_dir, "ckpts_p1_v2")
        prefix = "charencoder_pt_v2"

        for s in (100, 200, 300):
            save_phase1_v2_checkpoint(
                out_dir=out_dir,
                prefix=prefix,
                step=s,
                student=student,
                order_head=order_head,
                next_clause_head=next_head,
                char_anchor_head=anchor_head,
                optimizer=optimizer,
                dataloader=dummy_dl,
                args=args,
            )

        # Emergency save at step 350 (> 300)
        save_phase1_v2_checkpoint(
            out_dir=out_dir,
            prefix=prefix,
            step=350,
            student=student,
            order_head=order_head,
            next_clause_head=next_head,
            char_anchor_head=anchor_head,
            optimizer=optimizer,
            dataloader=dummy_dl,
            args=args,
            is_emergency=True,
        )
        self.assertEqual(
            resolve_latest_phase1_v2_checkpoint(out_dir, prefix),
            os.path.join(out_dir, f"{prefix}_latest_emergency"),
        )

        # Save regular step 400 and prune with keep_last=2 -> keeps 300 & 400, cleans 350 emergency
        health_400 = {
            "mean_distill_cos": 0.934,
            "relational_spearman": 0.891,
            "order_pair_acc": 0.962,
            "char_subspace_ortho_dev": 0.0012,
            "char_anchor_top1_acc": 0.945,
        }
        ckpt_400 = save_phase1_v2_checkpoint(
            out_dir=out_dir,
            prefix=prefix,
            step=400,
            student=student,
            order_head=order_head,
            next_clause_head=next_head,
            char_anchor_head=anchor_head,
            optimizer=optimizer,
            dataloader=dummy_dl,
            args=args,
            health_metrics=health_400,
        )
        prune_old_phase1_v2_checkpoints(out_dir, prefix, keep_last=2)
        self.assertEqual(
            sorted(os.listdir(out_dir)),
            [f"{prefix}_step_300", f"{prefix}_step_400"],
        )
        self.assertEqual(resolve_latest_phase1_v2_checkpoint(out_dir, prefix), ckpt_400)

        # Emergency save at step 450 (> 400) must be preferred by auto-resume
        emerg_450 = save_phase1_v2_checkpoint(
            out_dir=out_dir,
            prefix=prefix,
            step=450,
            student=student,
            order_head=order_head,
            next_clause_head=next_head,
            char_anchor_head=anchor_head,
            optimizer=optimizer,
            dataloader=dummy_dl,
            args=args,
            is_emergency=True,
        )
        self.assertEqual(resolve_latest_phase1_v2_checkpoint(out_dir, prefix), emerg_450)

        # Verify downstream safetensors compatibility for Translator & Phase 4 Left Brain
        st_path = os.path.join(ckpt_400, "phase1_charencoder.safetensors")
        self.assertTrue(os.path.isfile(st_path) and os.path.getsize(st_path) > 0)
        self.assertTrue(os.path.isfile(os.path.join(ckpt_400, "student.safetensors")))
        self.assertTrue(os.path.isfile(os.path.join(ckpt_400, "student.pt")))

        fresh_student = TinyCharEncoderCUDA(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_layers=2,
            max_seq_len=64,
            z_dim=z_dim,
            d_sub=d_sub,
            pad_token_id=0,
        )
        load_mlx_safetensors_into_torch(fresh_student, st_path)
        self.assertTrue(
            torch.equal(fresh_student.char_subspace_proj.weight, student.char_subspace_proj.weight)
        )
        self.assertTrue(torch.equal(fresh_student.char_token_mean, student.char_token_mean))

        sample_tokens = torch.tensor([[2, 11, 25, 3, 0, 0]], dtype=torch.long)
        student.eval()
        fresh_student.eval()
        with torch.no_grad():
            d_orig = student.encode_dual(sample_tokens)
            d_loaded = fresh_student.encode_dual(sample_tokens)
        self.assertTrue(torch.allclose(d_orig["z_god"], d_loaded["z_god"], atol=1e-6))
        self.assertTrue(torch.allclose(d_orig["h_sub"], d_loaded["h_sub"], atol=1e-6))

        stats_obj = torch.load(
            os.path.join(ckpt_400, "char_subspace_stats.pt"),
            map_location="cpu",
            weights_only=False,
        )
        self.assertEqual(stats_obj["global_step"], 400)
        self.assertEqual(stats_obj["d_sub"], d_sub)
        self.assertEqual(stats_obj["d_model"], d_model)
        self.assertAlmostEqual(stats_obj["health_metrics"]["mean_distill_cos"], 0.934, places=5)

    # --------------------------------------------------------------------------
    # Test 2: Phase 0 v3 Teacher Checkpoint Auto-Discovery
    # --------------------------------------------------------------------------
    def test_resolve_p0_teacher_ckpt_dir_auto_discovery(self):
        p0_root = os.path.join(self.temp_dir, "p0_v3")
        step_38k = os.path.join(p0_root, "p0_v3_5models_step_38000")
        step_42k = os.path.join(p0_root, "p0_v3_5models_step_42000")
        emerg_39k = os.path.join(p0_root, "p0_v3_5models_latest_emergency")

        self._write_mock_p0_ckpt(step_38k, step=38000, sphere_scale=True)
        self._write_mock_p0_ckpt(step_42k, step=42000, sphere_scale=True)
        self._write_mock_p0_ckpt(emerg_39k, step=39000, sphere_scale=True)

        # Case 1: Direct checkpoint directory
        self.assertEqual(resolve_p0_teacher_ckpt_dir(step_38k), step_38k)
        _, _, inferred_dims, d_m, z_d = infer_teacher_arch_from_ckpt(step_38k)
        self.assertEqual(inferred_dims, self.dims)
        self.assertEqual((d_m, z_d), (32, 32))
        self.assertTrue(_infer_teacher_sphere_scale(step_38k))

        # Case 2: Parent directory with only step_38000, step_42000, and emergency_39000 -> picks 42000
        self.assertEqual(resolve_p0_teacher_ckpt_dir(p0_root), step_42k)

        # Case 3: Parent directory also has p0_v3_5models_best -> prefers best alias
        best_dir = os.path.join(p0_root, "p0_v3_5models_best")
        self._write_mock_p0_ckpt(best_dir, step=42000, sphere_scale=True)
        self.assertEqual(resolve_p0_teacher_ckpt_dir(p0_root), best_dir)

        # Also verify resolve_or_fetch_parquet_path resolves existing Parquet under Drive sibling data/
        mock_holly_root = os.path.join(self.temp_dir, "mock_drive_hollyshit")
        mock_gd_embs = os.path.join(mock_holly_root, "embs")
        mock_pq = os.path.join(mock_holly_root, "data", "Basic_ZH", "chunked_mixed_omni.parquet")
        os.makedirs(mock_gd_embs, exist_ok=True)
        os.makedirs(os.path.dirname(mock_pq), exist_ok=True)
        pd.DataFrame({"chunks": [["测试句子一", "测试句子二"]]}).to_parquet(mock_pq)

        probe_args = argparse.Namespace(
            gdrive_dir=mock_gd_embs,
            data_dir=os.path.join(self.temp_dir, "cache"),
            download_cache_dir=os.path.join(self.temp_dir, "cache"),
            ms_repo_id=None,
            hf_repo_id=None,
        )
        resolved_pq = resolve_or_fetch_parquet_path(
            os.path.join(self.temp_dir, "nonexistent", "chunked_mixed_omni.parquet"),
            probe_args,
            {"parquet_path": "data/Basic_ZH/chunked_mixed_omni.parquet"},
        )
        self.assertEqual(os.path.abspath(resolved_pq), os.path.abspath(mock_pq))

    # --------------------------------------------------------------------------
    # Test 3: `--no-prefetch` Sync Iteration & Parquet/NPZ Tail Bound Clamping
    # --------------------------------------------------------------------------
    def test_phase1_no_prefetch_sync_iteration_and_parquet_bound_clamping(self):
        mock_gdrive = os.path.join(self.temp_dir, "gdrive_embs")
        nested_root = os.path.join(mock_gdrive, "catclever", "emb_npy")
        mock_cache = os.path.join(self.temp_dir, "nvme_cache")
        os.makedirs(nested_root, exist_ok=True)
        os.makedirs(mock_cache, exist_ok=True)

        rng = np.random.default_rng(70)
        orig_files = []
        for m_name, dim in zip(self.models, self.dims):
            rel_p = self.patterns[m_name].format(start=0, end=100)
            full_p = os.path.join(nested_root, rel_p)
            os.makedirs(os.path.dirname(full_p), exist_ok=True)
            np.savez_compressed(full_p, features=rng.standard_normal((100, dim)).astype(np.float32))
            orig_files.append(full_p)
        orig_snapshot = {p: (os.path.getsize(p), os.path.getmtime(p)) for p in orig_files}

        tokenizer = CharTokenizer()

        # Missing Parquet in tokenized mode must fail fast with descriptive FileNotFoundError
        with self.assertRaises(FileNotFoundError) as ctx:
            Phase1_ChunkedNpzDataLoader(
                parquet_path=os.path.join(self.temp_dir, "missing.parquet"),
                models=self.models,
                chunk_patterns=self.patterns,
                tokenizer=tokenizer,
                data_source="gdrive",
                gdrive_dir=mock_gdrive,
                cache_dir=mock_cache,
                lazy_start=True,
                embedding_only=False,
            )
        self.assertIn("Phase 1 文本分词模式需要有效的基准 Parquet 语料文件", str(ctx.exception))

        # Backward compatibility: tokenizer=None with parquet_path="" still succeeds
        legacy_loader = Phase1_ChunkedNpzDataLoader(
            parquet_path="",
            models=self.models,
            chunk_patterns=self.patterns,
            tokenizer=None,
            data_source="gdrive",
            gdrive_dir=mock_gdrive,
            cache_dir=mock_cache,
            lazy_start=True,
            embedding_only=False,
        )
        legacy_loader.close()

        # Create Parquet with 70 clauses (< 100 rows in .npz)
        clauses = [f"第{i:03d}条连续语义流形测试子句，验证掩码与对齐。" for i in range(70)]
        parquet_path = os.path.join(self.temp_dir, "chunked_mixed_omni.parquet")
        pd.DataFrame({"chunks": [clauses[:35], clauses[35:70]]}).to_parquet(parquet_path)

        loader = Phase1_ChunkedNpzDataLoader(
            parquet_path=parquet_path,
            models=self.models,
            chunk_patterns=self.patterns,
            tokenizer=tokenizer,
            local_npz_dir=mock_cache,
            cache_dir=mock_cache,
            batch_size=16,
            max_seq_len=64,
            shuffle=True,
            lazy_start=True,
            auto_cleanup=True,
            embedding_only=False,
            backend="torch",
            data_source="gdrive",
            gdrive_dir=mock_gdrive,
            pair_shuffle=True,
        )
        loader = attach_chunk_download_router(loader, mock_cache, mock_cache)
        loader = disable_chunk_prefetch(loader)

        self.assertEqual(loader.total_samples, 70)
        self.assertEqual(loader.chunk_bounds, [(0, 70)])

        total_yielded = 0
        first_batch = None
        first_contig_pairs = None
        for token_inputs, batch_embs, attention_mask in loader:
            bsz = int(token_inputs.shape[0])
            self.assertEqual(token_inputs.dtype, torch.long)
            self.assertEqual(attention_mask.dtype, torch.float32)
            self.assertEqual(token_inputs.shape, attention_mask.shape)
            self.assertEqual(len(batch_embs), 5)
            for emb, dim in zip(batch_embs, self.dims):
                self.assertEqual(emb.dtype, torch.float32)
                self.assertEqual(tuple(emb.shape), (bsz, dim))
            if first_batch is None:
                first_batch = (token_inputs, batch_embs, attention_mask)
                first_contig_pairs = _build_batch_contiguous_pairs(
                    loader, bsz, torch.device("cpu")
                )
            total_yielded += bsz

        self.assertEqual(total_yielded, 70)
        self.assertEqual(loader.emb_dims, self.dims)
        self.assertIsNotNone(first_contig_pairs)
        self.assertGreater(first_contig_pairs.shape[0], 0)
        loader.close()

        # Verify end-to-end loss & health execution on yielded batch
        tok_b, embs_b, mask_b = first_batch
        fuser = SensoryFuserCUDA(self.dims, d_model=32)
        god = GodEncoderCUDA(d_model=32, z_dim=32, sphere_scale=True)
        student = TinyCharEncoderCUDA(
            vocab_size=tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=2,
            max_seq_len=64,
            z_dim=32,
            d_sub=16,
            pad_token_id=tokenizer.pad_token_id,
        )
        order_head = OrderDirectionHeadCUDA(z_dim=32, hidden_dim=32)
        next_head = AsymmetricNextClauseHeadCUDA(z_dim=32)
        anchor_head = CharSubspaceAnchorHeadCUDA(d_sub=16, vocab_size=tokenizer.vocab_size)

        with torch.no_grad():
            z_god = god(fuser(embs_b))
        loss, metrics = compute_phase1_v2_distill_loss(
            student=student,
            token_inputs=tok_b,
            attention_mask=mask_b,
            z_target_truth=z_god,
            batch_embs=embs_b,
            order_head=order_head,
            next_clause_head=next_head,
            char_anchor_head=anchor_head,
            contiguous_pairs=first_contig_pairs,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        health = evaluate_phase1_v2_health(
            student=student,
            token_inputs=tok_b,
            attention_mask=mask_b,
            z_target_truth=z_god,
            batch_embs=embs_b,
            order_head=order_head,
            char_anchor_head=anchor_head,
        )
        self.assertIn("z_god_cos", health)
        self.assertEqual(health["masked_vs_auto_mask_max_diff"], 0.0)

        # Verify persistent Google Drive .npz chunks were never modified or deleted
        for p, (orig_size, orig_mtime) in orig_snapshot.items():
            self.assertTrue(os.path.isfile(p))
            self.assertEqual(os.path.getsize(p), orig_size)
            self.assertEqual(os.path.getmtime(p), orig_mtime)

    # --------------------------------------------------------------------------
    # Test 4: Notebook Structure, Guard Assertions, GPU Tiers & Python AST
    # --------------------------------------------------------------------------
    def test_notebook_phase1_v2_structure_and_ast(self):
        nb_path = os.path.join(WORKSPACE_ROOT, "notebooks", "HollyShit_Phase1_v2.ipynb")
        self.assertTrue(os.path.isfile(nb_path), f"Missing notebook: {nb_path}")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(len(nb["cells"]), 8)
        self.assertEqual(nb["cells"][0]["cell_type"], "markdown")

        joined_all = "\n".join("".join(c["source"]) for c in nb["cells"])
        required_markers = [
            "os.path.ismount('/content/drive')",
            "PYTORCH_CUDA_ALLOC_CONF",
            "ACTIVE_P0_CKPT",
            "P1_BATCH_SIZE",
            "'1024'",
            "'512'",
            "'256'",
            "--save_steps 2000",
            "--no-prefetch",
            "--auto_resume",
            "charencoder_pt_v2_best",
            "phase1_charencoder.safetensors",
            "drive.flush_and_unmount()",
        ]
        for marker in required_markers:
            self.assertIn(marker, joined_all, f"Missing marker in notebook: {marker}")

        cell6_src = "".join(nb["cells"][6]["source"])
        self.assertIn("PYTORCH_CUDA_ALLOC_CONF", cell6_src)
        self.assertIn("expandable_segments:True", cell6_src)
        self.assertLess(
            cell6_src.index("assert os.path.ismount('/content/drive')"),
            cell6_src.index("PYTORCH_CUDA_ALLOC_CONF"),
        )
        self.assertLess(
            cell6_src.index("PYTORCH_CUDA_ALLOC_CONF"),
            cell6_src.index("%cd /content/HollyShit"),
        )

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
                    for nxt in lines[l_idx + 1 :]:
                        if not nxt.strip() or nxt.strip().startswith("#"):
                            continue
                        if len(nxt) - len(nxt.lstrip()) > len(l) - len(l.lstrip()):
                            has_body = True
                        break
                    if not has_body:
                        indent = len(l) - len(l.lstrip()) + 4
                        fixed.append(" " * indent + "pass")

            ast.parse("\n".join(fixed), filename=f"<HollyShit_Phase1_v2_cell_{idx}>")

    # --------------------------------------------------------------------------
    # Test 5: Task 071 Chunked Anchor CE & Gradient Checkpointing Exact Equivalence
    # --------------------------------------------------------------------------
    def test_chunked_anchor_ce_and_grad_checkpoint_exact_equivalence(self):
        torch.manual_seed(71)

        # 1) Chunked vs unchunked CharSubspaceAnchorHeadCUDA forward/backward & no_grad equivalence
        head_chunked = CharSubspaceAnchorHeadCUDA(d_sub=32, vocab_size=512, chunk_tokens=16)
        head_full = CharSubspaceAnchorHeadCUDA(d_sub=32, vocab_size=512, chunk_tokens=100000)
        head_full.load_state_dict(head_chunked.state_dict())
        self.assertEqual(
            set(head_chunked.state_dict().keys()),
            set(head_full.state_dict().keys()),
        )

        B, L, d_sub, vocab_size = 8, 12, 32, 512
        valid_lens = [11, 9, 8, 11, 7, 10, 8, 9]  # 73 valid tokens spanning 5 chunks of 16
        token_inputs = torch.randint(4, vocab_size, (B, L), dtype=torch.long)
        for b, vlen in enumerate(valid_lens):
            token_inputs[b, 0] = 2
            token_inputs[b, vlen - 1] = 3
            token_inputs[b, vlen:] = 0
        attention_mask = (token_inputs != 0).float()

        h_base = torch.randn(B, L, d_sub)
        h_c = h_base.clone().detach().requires_grad_(True)
        h_f = h_base.clone().detach().requires_grad_(True)

        loss_c, acc_c = head_chunked.compute_loss_and_acc(h_c, token_inputs, attention_mask)
        loss_f, acc_f = head_full.compute_loss_and_acc(h_f, token_inputs, attention_mask)
        self.assertLess(float((loss_c - loss_f).abs().item()), 1e-6)
        self.assertLess(float((acc_c - acc_f).abs().item()), 1e-6)

        loss_c.backward()
        loss_f.backward()

        self.assertIsNotNone(h_c.grad)
        self.assertIsNotNone(h_f.grad)
        self.assertLess(float((h_c.grad - h_f.grad).abs().max().item()), 1e-5)

        for p_c, p_f, name in (
            (head_chunked.char_prototypes, head_full.char_prototypes, "char_prototypes"),
            (head_chunked.char_bias, head_full.char_bias, "char_bias"),
            (head_chunked.logit_scale, head_full.logit_scale, "logit_scale"),
            (head_chunked.bigram_proj.weight, head_full.bigram_proj.weight, "bigram_proj.weight"),
        ):
            self.assertIsNotNone(p_c.grad, f"Missing chunked grad for {name}")
            self.assertIsNotNone(p_f.grad, f"Missing full grad for {name}")
            self.assertLess(float((p_c.grad - p_f.grad).abs().max().item()), 1e-5)

        with torch.no_grad():
            loss_c_ng, acc_c_ng = head_chunked.compute_loss_and_acc(
                h_base, token_inputs, attention_mask
            )
            loss_f_ng, acc_f_ng = head_full.compute_loss_and_acc(
                h_base, token_inputs, attention_mask
            )
        self.assertLess(float((loss_c_ng - loss_f_ng).abs().item()), 1e-6)
        self.assertLess(float((acc_c_ng - acc_f_ng).abs().item()), 1e-6)
        self.assertLess(float((loss_c_ng - loss_c.detach()).abs().item()), 1e-6)

        # 2) TinyCharEncoderCUDA gradient checkpointing (False vs True) full loss + backward equivalence
        s1 = TinyCharEncoderCUDA(
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_layers=3,
            max_seq_len=32,
            z_dim=64,
            d_sub=16,
        )
        s2 = TinyCharEncoderCUDA(
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_layers=3,
            max_seq_len=32,
            z_dim=64,
            d_sub=16,
        )
        s2.load_state_dict(s1.state_dict())
        self.assertEqual(set(s1.state_dict().keys()), set(s2.state_dict().keys()))
        s1.set_gradient_checkpointing(False)
        s2.set_gradient_checkpointing(True)
        s1.train()
        s2.train()

        oh1 = OrderDirectionHeadCUDA(z_dim=64, hidden_dim=32)
        oh2 = OrderDirectionHeadCUDA(z_dim=64, hidden_dim=32)
        oh2.load_state_dict(oh1.state_dict())

        nh1 = AsymmetricNextClauseHeadCUDA(z_dim=64)
        nh2 = AsymmetricNextClauseHeadCUDA(z_dim=64)
        nh2.load_state_dict(nh1.state_dict())

        ah1 = CharSubspaceAnchorHeadCUDA(d_sub=16, vocab_size=256, chunk_tokens=100000)
        ah2 = CharSubspaceAnchorHeadCUDA(d_sub=16, vocab_size=256, chunk_tokens=16)
        ah2.load_state_dict(ah1.state_dict())

        tok = torch.randint(4, 256, (6, 14), dtype=torch.long)
        for b, vlen in enumerate((12, 10, 14, 9, 11, 13)):
            tok[b, 0] = 2
            tok[b, vlen - 1] = 3
            if vlen < 14:
                tok[b, vlen:] = 0
        mask = (tok != 0).float()
        z_t = torch.randn(6, 64)
        embs = [torch.randn(6, 32) for _ in range(5)]
        contig_pairs = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.long)

        loss1, _ = compute_phase1_v2_distill_loss(
            student=s1,
            token_inputs=tok,
            attention_mask=mask,
            z_target_truth=z_t,
            batch_embs=embs,
            order_head=oh1,
            next_clause_head=nh1,
            char_anchor_head=ah1,
            contiguous_pairs=contig_pairs,
        )
        loss2, _ = compute_phase1_v2_distill_loss(
            student=s2,
            token_inputs=tok,
            attention_mask=mask,
            z_target_truth=z_t,
            batch_embs=embs,
            order_head=oh2,
            next_clause_head=nh2,
            char_anchor_head=ah2,
            contiguous_pairs=contig_pairs,
        )
        self.assertLess(float((loss1 - loss2).abs().item()), 1e-6)

        loss1.backward()
        loss2.backward()

        named_p1 = (
            [(f"student.{n}", p) for n, p in s1.named_parameters()]
            + [(f"order.{n}", p) for n, p in oh1.named_parameters()]
            + [(f"next.{n}", p) for n, p in nh1.named_parameters()]
            + [(f"anchor.{n}", p) for n, p in ah1.named_parameters()]
        )
        named_p2 = (
            [(f"student.{n}", p) for n, p in s2.named_parameters()]
            + [(f"order.{n}", p) for n, p in oh2.named_parameters()]
            + [(f"next.{n}", p) for n, p in nh2.named_parameters()]
            + [(f"anchor.{n}", p) for n, p in ah2.named_parameters()]
        )
        for (n1, p1), (n2, p2) in zip(named_p1, named_p2):
            self.assertEqual(n1, n2)
            self.assertIsNotNone(p1.grad, f"Missing grad1 for {n1}")
            self.assertIsNotNone(p2.grad, f"Missing grad2 for {n2}")
            self.assertLess(
                float((p1.grad - p2.grad).abs().max().item()),
                1e-5,
                f"Grad mismatch on {n1}",
            )

        health = evaluate_phase1_v2_health(
            student=s2,
            token_inputs=tok,
            attention_mask=mask,
            z_target_truth=z_t,
            batch_embs=embs,
            order_head=oh2,
            char_anchor_head=ah2,
        )
        self.assertEqual(health["masked_vs_auto_mask_max_diff"], 0.0)

        # 3) Verify CLI --grad_checkpoint / --no-grad_checkpoint parser flags
        parser = get_distill_parser()
        args_default = parser.parse_args(["--p0_ckpt", "mock_p0"])
        self.assertTrue(args_default.grad_checkpoint)
        args_disabled = parser.parse_args(["--p0_ckpt", "mock_p0", "--no-grad_checkpoint"])
        self.assertFalse(args_disabled.grad_checkpoint)

    # --------------------------------------------------------------------------
    # Test 6: Task 072 BFloat16 Autocast Safety for VICReg eigvalsh & Loss Heads
    # --------------------------------------------------------------------------
    def test_bfloat16_autocast_distill_loss_and_health_safety(self):
        torch.manual_seed(72)
        student = TinyCharEncoderCUDA(
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_layers=2,
            max_seq_len=32,
            z_dim=64,
            d_sub=16,
        )
        student.set_gradient_checkpointing(True)
        student.train()

        order_head = OrderDirectionHeadCUDA(z_dim=64, hidden_dim=32)
        next_head = AsymmetricNextClauseHeadCUDA(z_dim=64)
        anchor_head = CharSubspaceAnchorHeadCUDA(d_sub=16, vocab_size=256, chunk_tokens=16)

        tok = torch.randint(4, 256, (6, 14), dtype=torch.long)
        for b, vlen in enumerate((12, 10, 14, 9, 11, 13)):
            tok[b, 0] = 2
            tok[b, vlen - 1] = 3
            if vlen < 14:
                tok[b, vlen:] = 0
        mask = (tok != 0).float()
        z_t = torch.randn(6, 64)
        embs = [torch.randn(6, 32) for _ in range(5)]
        contig_pairs = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.long)

        # Bug Fix (Task 072):
        # 1) Problem: `student.encode_tokens(tok, mask)` ends at `self.final_ln(h)` (`nn.LayerNorm`),
        #    which keeps/promotes its output back to `torch.float32` under CPU `bfloat16` autocast,
        #    causing an assertion expecting `encode_tokens` to return `torch.bfloat16` to fail.
        # 2) Method: Verify `nn.Linear` projection outputs (`student.encode_char_subspace(tok, mask)`
        #    and `student(tok, mask)`) have `dtype == torch.bfloat16` inside `autocast`, and directly
        #    exercise `compute_token_subspace_vicreg_loss` on `bfloat16` tensors both inside and
        #    outside `autocast` so `torch.linalg.eigvalsh` is guaranteed never to receive `BFloat16`.
        # 3) Caveats: Under PyTorch AMP, Pre-LN residual highways + `nn.LayerNorm` remain `float32`
        #    while `nn.Linear` GEMMs autocast to `bfloat16`/`float16`.
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            h_tokens_amp = student.encode_tokens(tok, mask)
            self.assertEqual(h_tokens_amp.dtype, torch.float32)

            # nn.Linear head projections execute in bfloat16 under autocast
            h_sub_amp = student.encode_char_subspace(tok, mask)
            z_amp = student(tok, mask)
            self.assertEqual(h_sub_amp.dtype, torch.bfloat16)
            self.assertEqual(z_amp.dtype, torch.bfloat16)

            # Direct bfloat16 tensor input inside autocast -> eigvalsh & loss stay float32
            h_sub_bf16_in = h_sub_amp.detach().to(dtype=torch.bfloat16).requires_grad_(True)
            ortho_bf16_in = student.orthogonal_subspace_loss().detach().to(dtype=torch.bfloat16)
            vic_loss_in, vic_metrics_in = compute_token_subspace_vicreg_loss(
                h_sub_bf16_in, mask, ortho_bf16_in
            )
            self.assertEqual(vic_loss_in.dtype, torch.float32)
            self.assertTrue(torch.isfinite(vic_loss_in))
            self.assertEqual(vic_metrics_in["subspace_pc1_var_ratio"].dtype, torch.float32)
            self.assertEqual(vic_metrics_in["subspace_participation_ratio"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(vic_metrics_in["subspace_pc1_var_ratio"]))
            self.assertTrue(torch.isfinite(vic_metrics_in["subspace_participation_ratio"]))

            # Full distillation loss suite runs cleanly in float32 under bfloat16 autocast
            loss, metrics = compute_phase1_v2_distill_loss(
                student=student,
                token_inputs=tok,
                attention_mask=mask,
                z_target_truth=z_t,
                batch_embs=embs,
                order_head=order_head,
                next_clause_head=next_head,
                char_anchor_head=anchor_head,
                contiguous_pairs=contig_pairs,
            )
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(student.orthogonal_subspace_loss().dtype, torch.float32)
            for m_key, m_val in metrics.items():
                self.assertEqual(m_val.dtype, torch.float32, f"Expected float32 metric for {m_key}")
                self.assertTrue(torch.isfinite(m_val).all(), f"Non-finite metric for {m_key}")

        vic_loss_in.backward()
        self.assertIsNotNone(h_sub_bf16_in.grad)
        self.assertTrue(torch.isfinite(h_sub_bf16_in.grad).all())

        # Direct bfloat16 tensor input outside autocast -> eigvalsh still receives float32
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        h_sub_bf16_out = h_sub_amp.detach().to(dtype=torch.bfloat16).requires_grad_(True)
        ortho_bf16_out = student.orthogonal_subspace_loss().detach().to(dtype=torch.bfloat16)
        vic_loss_out, vic_metrics_out = compute_token_subspace_vicreg_loss(
            h_sub_bf16_out, mask, ortho_bf16_out
        )
        self.assertEqual(vic_loss_out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(vic_loss_out))
        self.assertEqual(vic_metrics_out["subspace_pc1_var_ratio"].dtype, torch.float32)
        self.assertEqual(vic_metrics_out["subspace_participation_ratio"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(vic_metrics_out["subspace_pc1_var_ratio"]))
        self.assertTrue(torch.isfinite(vic_metrics_out["subspace_participation_ratio"]))
        vic_loss_out.backward()
        self.assertIsNotNone(h_sub_bf16_out.grad)
        self.assertTrue(torch.isfinite(h_sub_bf16_out.grad).all())

        # Backward through student + all auxiliary heads produces finite float32 parameter grads
        loss.backward()
        for name, param in (
            [(f"student.{n}", p) for n, p in student.named_parameters()]
            + [(f"order.{n}", p) for n, p in order_head.named_parameters()]
            + [(f"next.{n}", p) for n, p in next_head.named_parameters()]
            + [(f"anchor.{n}", p) for n, p in anchor_head.named_parameters()]
        ):
            self.assertIsNotNone(param.grad, f"Missing grad under bf16 autocast for {name}")
            self.assertEqual(param.grad.dtype, torch.float32, f"Non-fp32 grad for {name}")
            self.assertTrue(
                torch.isfinite(param.grad).all(), f"Non-finite grad under bf16 autocast for {name}"
            )

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            health = evaluate_phase1_v2_health(
                student=student,
                token_inputs=tok,
                attention_mask=mask,
                z_target_truth=z_t.to(dtype=torch.bfloat16),
                batch_embs=[e.to(dtype=torch.bfloat16) for e in embs],
                order_head=order_head,
                char_anchor_head=anchor_head,
            )
        for h_key, h_val in health.items():
            self.assertTrue(np.isfinite(h_val), f"Non-finite health metric for {h_key}")
        self.assertEqual(health["masked_vs_auto_mask_max_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
