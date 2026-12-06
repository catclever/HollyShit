import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evals.verify_phase1_v3_showcase import (
    build_arg_parser,
    compute_graduation_verdict,
    load_p1_v3_bundle,
    resolve_p1_v3_checkpoint_dir,
    run_showcase,
)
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
)
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from training.core.char_tokenizer import CharTokenizer
from training.losses.phase1_char_encoder_v2_loss import CharSubspaceAnchorHeadCUDA
from training.train_phase0_v4_cuda import save_phase0_v4_checkpoint
from training.train_phase1_v3_charencoder_cuda import save_phase1_v3_checkpoint


class _MockSonarTokenizer:
    def __init__(self):
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.eos_token = "</s>"
        self.eos_token_id = 2
        self.src_lang = "zho_Hans"
        self._id_to_tok = {0: "<pad>", 2: "</s>"}

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ):
        lang_offset = 1000 if self.src_lang == "eng_Latn" else 0
        encoded = []
        for text in texts:
            ids = []
            for ch in str(text)[: max(1, max_length - 1)]:
                tid = 10 + ((ord(ch) + lang_offset) % 240)
                self._id_to_tok[tid] = ch
                ids.append(tid)
            ids.append(self.eos_token_id)
            encoded.append(ids)

        max_len = max(len(seq) for seq in encoded) if padding else len(encoded[0])
        input_ids = []
        attention_mask = []
        for seq in encoded:
            pad_n = max_len - len(seq)
            input_ids.append(seq + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(seq) + [0] * pad_n)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    def convert_ids_to_tokens(self, ids):
        return [self._id_to_tok.get(int(i), f"tok_{int(i)}") for i in ids]


class _MockSonarEncoder(nn.Module):
    def __init__(self, vocab_size: int = 260, d_model: int = 64):
        super().__init__()
        self.config = type("Cfg", (), {"d_model": d_model, "hidden_size": d_model})()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(512, d_model)
        self.proj = nn.Linear(d_model, d_model)
        gen = torch.Generator(device="cpu").manual_seed(87)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(vocab_size, d_model, generator=gen) * 0.5)
            self.pos_embed.weight.copy_(torch.randn(512, d_model, generator=gen) * 0.25)
            q, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=gen))
            self.proj.weight.copy_(q)
            self.proj.bias.zero_()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.proj(self.embed(input_ids % self.embed.num_embeddings) + self.pos_embed(pos_ids))
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        return type("Out", (), {"last_hidden_state": h})()


def _build_synthetic_clauses(n_total: int = 36) -> list:
    subjects = ["清晨的阳光", "远处的山脉", "老旧的火车", "勇敢的探险者", "湖面的微风", "安静的图书馆"]
    verbs = ["轻轻穿过", "慢慢映照着", "悄悄唤醒了", "稳稳载着", "仔细记录着", "温柔抚平了"]
    objects = ["石板铺成的小巷", "云雾缭绕的峡谷", "落满秋叶的站台", "泛黄的手写笔记本", "波光粼粼的港湾", "堆满古籍的木架"]
    tails = ["并留下温暖的回响。", "直到夜色渐渐降临。", "带来一阵清新的气息。", "让人忍不住驻足聆听。"]
    clauses = []
    for i in range(n_total):
        s = subjects[i % len(subjects)]
        v = verbs[(i // len(subjects) + i) % len(verbs)]
        o = objects[(i * 3 + 1) % len(objects)]
        t = tails[(i * 5 + 2) % len(tails)]
        clause = f"{s}{v}{o}{t}"[:24]
        if len(clause) < 15:
            clause = clause + "真美"
        clauses.append(clause)
    return clauses


def _assert_all_floats_finite(obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_floats_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_floats_finite(v, f"{path}[{idx}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


def _hash_directory_files(folder: str) -> dict:
    hashes = {}
    for root, _dirs, files in os.walk(folder):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, folder)
            h = hashlib.sha256()
            with open(fp, "rb") as f:
                h.update(f.read())
            hashes[rel] = h.hexdigest()
    return hashes


class TestVerifyPhase1V3Showcase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.pool_size = 36

        # Tiny compatible dims for fast (<10s) CPU offline execution
        self.emb_dims = [32, 48, 40, 56, 44, 64]
        self.d_model = 64
        self.z_dim = 64
        self.d_sub = 16
        self.num_l1_bits = 2
        self.num_l2_bits = 1
        self.sketch_dim = 16
        self.slot_code_dim = 16
        self.unfolder_hidden_dim = 32
        self.unmix_steps = 2
        self.muvera_seed = 42

        torch.manual_seed(8701)
        np.random.seed(8701)

        self.tokenizer = CharTokenizer()
        self.vocab_size = self.tokenizer.vocab_size
        self.pad_id = self.tokenizer.pad_token_id

        self.mock_tok = _MockSonarTokenizer()
        self.mock_enc = _MockSonarEncoder(d_model=self.emb_dims[-1])
        self.sonar_teacher = FrozenSonarOnlineTeacherCUDA(
            model_name_or_path="mock-sonar",
            src_lang="zho_Hans",
            max_seq_len=64,
            dtype=torch.float32,
            encoder=self.mock_enc,
            tokenizer=self.mock_tok,
        )

        # Synthetic Parquet
        self.clauses = _build_synthetic_clauses(self.pool_size)
        self.parquet_path = os.path.join(self.root, "clauses.parquet")
        pd.DataFrame({"chunks": [[c] for c in self.clauses]}).to_parquet(
            self.parquet_path, index=False
        )

        # Synthetic 5-teacher .npz + dataset_config.json (for 6-teacher consensus test)
        self.npz_dir = os.path.join(self.root, "embs")
        os.makedirs(self.npz_dir, exist_ok=True)
        e_sonar, _seq_embs, _mask = self.sonar_teacher.encode_texts(
            self.clauses, device=torch.device("cpu")
        )
        e_sonar_f = e_sonar.clone().float()

        teacher_names = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
        patterns = {}
        gen = torch.Generator(device="cpu").manual_seed(8702)
        for name, dim_m in zip(teacher_names, self.emb_dims[:-1]):
            proj = torch.randn(self.emb_dims[-1], dim_m, generator=gen) / math.sqrt(
                float(self.emb_dims[-1])
            )
            emb_m = F.normalize(e_sonar_f @ proj, p=2, dim=-1) * math.sqrt(float(dim_m))
            arr = emb_m.numpy().astype(np.float16)
            sub_dir = os.path.join(self.npz_dir, name)
            os.makedirs(sub_dir, exist_ok=True)
            patterns[name] = f"{name}/{name}_embeddings_chunk_{{start:07d}}_{{end:07d}}.npz"
            np.savez_compressed(
                os.path.join(sub_dir, f"{name}_embeddings_chunk_0000000_0000036.npz"),
                features=arr,
            )

        self.config_path = os.path.join(self.root, "dataset_config.json")
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_models": teacher_names,
                    "chunk_name_patterns": patterns,
                    "emb_dims": self.emb_dims[:-1],
                    "parquet_path": self.parquet_path,
                },
                f,
            )

        # Tiny Phase 0 v4 teacher checkpoint
        self.teacher_parent = os.path.join(self.root, "checkpoints", "p0_v4")
        os.makedirs(self.teacher_parent, exist_ok=True)
        partitioner = FixedMuveraSimHashPartitionerCUDA(
            seq_dim=self.emb_dims[-1],
            num_l1_bits=self.num_l1_bits,
            num_l2_bits=self.num_l2_bits,
            sketch_dim=self.sketch_dim,
            seed=self.muvera_seed,
        )
        fuser = SensoryFuserCUDA(emb_dims=self.emb_dims, d_model=self.d_model)
        god_enc = HierarchicalGodEncoderV4CUDA(
            d_model=self.d_model,
            z_dim=self.z_dim,
            num_l1_buckets=1 << self.num_l1_bits,
            num_l2_subbuckets=1 << self.num_l2_bits,
            sketch_dim=self.sketch_dim,
            slot_code_dim=self.slot_code_dim,
            sphere_scale=True,
        )
        god_unf = HierarchicalGodUnfolderV4CUDA(
            z_dim=self.z_dim,
            num_l1_buckets=1 << self.num_l1_bits,
            num_l2_subbuckets=1 << self.num_l2_bits,
            sketch_dim=self.sketch_dim,
            hidden_dim=self.unfolder_hidden_dim,
            unmix_steps=self.unmix_steps,
        )
        recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=self.z_dim, emb_dims=self.emb_dims)
        next_head = AsymmetricNextClauseHeadCUDA(z_dim=self.z_dim)

        self.teacher_ckpt_dir = save_phase0_v4_checkpoint(
            out_dir=self.teacher_parent,
            prefix="p0_v4_muvera_sonar",
            step=48000,
            fuser=fuser,
            god_encoder_v4=god_enc,
            god_unfolder_v4=god_unf,
            muvera_partitioner=partitioner,
            recon_heads=recon_heads,
            next_clause_head=next_head,
            health_metrics={"participation_ratio": 15.0, "l1_gate_acc": 0.99},
        )

        # Tiny Phase 1 v3 student checkpoints (step_100 and step_200)
        self.p1_parent = os.path.join(self.root, "checkpoints", "p1_v3")
        os.makedirs(self.p1_parent, exist_ok=True)
        student_a = HolographicCharEncoderV3CUDA(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_heads=4,
            n_layers=2,
            max_seq_len=64,
            z_dim=self.z_dim,
            d_sub=self.d_sub,
            pad_token_id=self.pad_id,
            num_slots=8,
            slot_code_dim=self.slot_code_dim,
            num_pos_freqs=4,
            slot_attn_heads=4,
            sphere_scale=True,
        )
        anchor_a = CharSubspaceAnchorHeadCUDA(d_sub=self.d_sub, vocab_size=self.vocab_size)
        self.ckpt_step100 = save_phase1_v3_checkpoint(
            out_dir=self.p1_parent,
            prefix="charencoder_pt_v3",
            step=100,
            student=student_a,
            char_anchor_head=anchor_a,
            teacher_ckpt=self.teacher_ckpt_dir,
            health_metrics={"z_god_cos": 0.72, "subspace_char_top1_acc": 0.95},
        )

        # Create step_200 with slightly perturbed weights for comparison test
        with torch.no_grad():
            for p in student_a.parameters():
                p.add_(torch.randn_like(p) * 0.01)
        self.ckpt_step200 = save_phase1_v3_checkpoint(
            out_dir=self.p1_parent,
            prefix="charencoder_pt_v3",
            step=200,
            student=student_a,
            char_anchor_head=anchor_a,
            teacher_ckpt=self.teacher_ckpt_dir,
            health_metrics={"z_god_cos": 0.85, "subspace_char_top1_acc": 0.99},
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_arg_parser_defaults(self):
        parser = build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.ckpt_dir, "checkpoints/p1_v3")
        self.assertEqual(args.teacher_ckpt, "checkpoints/p0_v4/p0_v4_muvera_sonar_step_48000")
        self.assertEqual(args.compare_ckpt, "")
        self.assertEqual(args.parquet_path, "data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet")
        self.assertEqual(args.pool_size, 2048)
        self.assertEqual(args.batch_size, 64)
        self.assertEqual(args.sonar_batch_size, 64)
        self.assertEqual(args.device, "auto")
        self.assertFalse(args.local_files_only)
        self.assertFalse(args.no_sonar)
        self.assertFalse(args.skip_teacher_pool)
        self.assertEqual(args.json_out, "")

    def test_resolve_p1_v3_checkpoint_dir(self):
        # 1. Parent dir picks highest step (200 > 100)
        resolved_parent = resolve_p1_v3_checkpoint_dir(self.p1_parent)
        self.assertEqual(resolved_parent, os.path.abspath(self.ckpt_step200))

        # 2. Regular step_200 beats emergency at same step 200
        emerg_dir = os.path.join(self.p1_parent, "charencoder_pt_v3_latest_emergency")
        shutil.copytree(self.ckpt_step200, emerg_dir)
        self.assertEqual(resolve_p1_v3_checkpoint_dir(self.p1_parent), os.path.abspath(self.ckpt_step200))

        # 3. Direct slim dir containing ONLY phase1_v3_charencoder.safetensors
        slim_dir = os.path.join(self.root, "slim_ckpt")
        os.makedirs(slim_dir, exist_ok=True)
        shutil.copy2(
            os.path.join(self.ckpt_step100, "phase1_v3_charencoder.safetensors"),
            os.path.join(slim_dir, "phase1_v3_charencoder.safetensors"),
        )
        self.assertEqual(resolve_p1_v3_checkpoint_dir(slim_dir), os.path.abspath(slim_dir))

        # 4. Direct dir containing ONLY student.pt
        pt_only_dir = os.path.join(self.root, "pt_only_ckpt")
        os.makedirs(pt_only_dir, exist_ok=True)
        shutil.copy2(
            os.path.join(self.ckpt_step100, "student.pt"),
            os.path.join(pt_only_dir, "student.pt"),
        )
        self.assertEqual(resolve_p1_v3_checkpoint_dir(pt_only_dir), os.path.abspath(pt_only_dir))

        # 5. Missing dir & empty dir raise FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            resolve_p1_v3_checkpoint_dir(os.path.join(self.root, "does_not_exist"))
        empty_dir = os.path.join(self.root, "empty_dir")
        os.makedirs(empty_dir, exist_ok=True)
        with self.assertRaises(FileNotFoundError):
            resolve_p1_v3_checkpoint_dir(empty_dir)

    def test_load_bundle_state_dict_fallback_and_optional_teacher(self):
        # Create checkpoint with ONLY safetensors (no char_subspace_stats.pt, no training_args.json)
        bare_dir = os.path.join(self.root, "bare_step_150")
        os.makedirs(bare_dir, exist_ok=True)
        shutil.copy2(
            os.path.join(self.ckpt_step100, "phase1_v3_charencoder.safetensors"),
            os.path.join(bare_dir, "phase1_v3_charencoder.safetensors"),
        )
        bundle = load_p1_v3_bundle(
            ckpt_dir=bare_dir,
            teacher_ckpt_dir=os.path.join(self.root, "missing_teacher"),
            device=torch.device("cpu"),
        )
        self.assertEqual(bundle["global_step"], 150)
        self.assertEqual(bundle["arch"]["d_model"], self.d_model)
        self.assertEqual(bundle["arch"]["z_dim"], self.z_dim)
        self.assertEqual(bundle["arch"]["d_sub"], self.d_sub)
        self.assertEqual(bundle["arch"]["n_layers"], 2)
        self.assertEqual(bundle["arch"]["n_heads"], 4)
        self.assertIsNone(bundle["char_anchor_head"])
        self.assertIsNone(bundle["teacher_bundle"])
        self.assertFalse(bundle["student"].training)
        for p in bundle["student"].parameters():
            self.assertFalse(p.requires_grad)

    def test_run_showcase_no_sonar_and_json_out(self):
        json_path = os.path.join(self.root, "out", "report_no_sonar.json")
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--ckpt_dir",
                self.ckpt_step100,
                "--teacher_ckpt",
                self.teacher_ckpt_dir,
                "--parquet_path",
                self.parquet_path,
                "--pool_size",
                str(self.pool_size),
                "--batch_size",
                "16",
                "--device",
                "cpu",
                "--no_sonar",
                "--json_out",
                json_path,
            ]
        )

        report = run_showcase(args, tokenizer=self.tokenizer)
        _assert_all_floats_finite(report)

        # Verify JSON output file
        self.assertTrue(os.path.isfile(json_path))
        with open(json_path, "r", encoding="utf-8") as f:
            reloaded = json.load(f)
        self.assertEqual(reloaded["section_0_metadata"]["global_step"], 100)

        # Section 1 (Gate 1)
        s1 = report["section_1_gate1_vocal_cord"]
        self.assertEqual(s1["pool_size"], self.pool_size)
        self.assertEqual(s1["char_top1_source"], "char_anchor_head")
        self.assertLessEqual(s1["masked_vs_auto_mask_max_diff"], 1e-5)
        self.assertLessEqual(s1["trailing_pad_max_diff"], 1e-5)
        self.assertGreater(s1["subspace_participation_ratio"], 1.0)
        self.assertEqual(len(s1["string_recon_probes"]), 5)
        self.assertEqual(len(s1["polysemy_probes"]), 3)

        # Section 2 (Gate 2A — SONAR skipped cleanly)
        s2 = report["section_2_gate2a_geometry"]
        self.assertFalse(s2["sonar_pool_ran"])
        self.assertGreater(s2["z_god_pr"], 1.0)
        self.assertIsNotNone(s2["student_mean_active_l1"])

        # Section 3 (Gate 2B — Role Swap without Teacher Ceiling)
        s3 = report["section_3_gate2b_unfold_swap"]
        self.assertTrue(s3["has_unfolder"])
        self.assertFalse(s3["has_teacher_ceiling"])
        self.assertEqual(len(s3["long_swap_probes"]), 3)
        self.assertEqual(len(s3["short_swap_probes"]), 4)
        self.assertIsNotNone(s3["long_swap_summary"]["mean_max_delta_pos"])

        # Section 4 (Gate 2C — Paraphrase, PAWS #076, EN<->ZH, SLERP)
        s4 = report["section_4_gate2c_semantics"]
        self.assertEqual(len(s4["paraphrase_retrieval"]["pairs"]), 10)
        self.assertIn("#076", s4["semantic_traps"]["calibration_note"])
        self.assertEqual(len(s4["semantic_traps"]["groups"]), 3)
        self.assertEqual(len(s4["cross_lingual"]["pairs"]), 6)
        self.assertEqual(len(s4["slerp_walks"]["walks"]), 3)
        for walk in s4["slerp_walks"]["walks"]:
            self.assertEqual([round(st["t"], 2) for st in walk["steps"]], [0.0, 0.25, 0.5, 0.75, 1.0])
            for st in walk["steps"]:
                if 0.0 < st["t"] < 1.0:
                    self.assertIsNotNone(st["bridge_idx"])
                    self.assertNotIn(st["bridge_idx"], (walk["idx_a"], walk["idx_b"]))

        # Section 5 (Gate 2D — Discourse Continuity)
        s5 = report["section_5_gate2d_continuity"]
        self.assertTrue(s5["has_next_clause_head"])
        self.assertEqual(len(s5["curated_pairs"]), 8)

        # Section 6 (Verdict)
        gv = report["gate_verdict"]
        self.assertIn(gv["overall_status"], ("PASS", "WARN", "FAIL"))
        self.assertIn(gv["vocal_cord_32d"]["status"], ("PASS", "FAIL"))
        self.assertIn(gv["holographic_1024d"]["status"], ("PASS", "WARN", "FAIL"))

    def test_run_showcase_with_mock_sonar_compare_and_zero_skip(self):
        # Verify strict #049 zero-skip signatures on unfolder
        self.assertEqual(
            list(inspect.signature(HierarchicalGodUnfolderV4CUDA.forward).parameters.keys()),
            ["self", "z_god"],
        )

        unfold_forward_shapes = []
        orig_forward = HierarchicalGodUnfolderV4CUDA.forward

        def spy_forward(self_mod, z_god):
            unfold_forward_shapes.append(tuple(z_god.shape))
            return orig_forward(self_mod, z_god)

        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--ckpt_dir",
                self.ckpt_step100,
                "--teacher_ckpt",
                self.teacher_ckpt_dir,
                "--compare_ckpt",
                self.ckpt_step200,
                "--parquet_path",
                self.parquet_path,
                "--config_file",
                os.path.join(self.root, "nonexistent_config.json"),
                "--emb_dir",
                os.path.join(self.root, "nonexistent_embs"),
                "--pool_size",
                str(self.pool_size),
                "--batch_size",
                "16",
                "--sonar_batch_size",
                "16",
                "--device",
                "cpu",
                "--local_files_only",
            ]
        )

        with patch.object(HierarchicalGodUnfolderV4CUDA, "forward", new=spy_forward):
            report = run_showcase(args, sonar_teacher=self.sonar_teacher, tokenizer=self.tokenizer)

        _assert_all_floats_finite(report)
        self.assertGreater(len(unfold_forward_shapes), 10)
        for shp in unfold_forward_shapes:
            self.assertEqual(shp[-1], self.z_dim)

        # SONAR-only graceful fallback when 5-teacher .npz are absent
        s2 = report["section_2_gate2a_geometry"]
        self.assertTrue(s2["sonar_pool_ran"])
        self.assertEqual(s2["rel_spearman_mode"], "sonar_only_fallback")
        self.assertIsNotNone(s2["rel_spearman"])
        self.assertIsNotNone(s2["student_unfold_vs_gt"])
        self.assertIsNotNone(s2["teacher_unfold_vs_gt"])
        self.assertIsNotNone(s2["student_vs_teacher_unfold_consistency"])

        # Role-swap Teacher ceiling comparison populated
        s3 = report["section_3_gate2b_unfold_swap"]
        self.assertTrue(s3["has_teacher_ceiling"])
        for pr in s3["long_swap_probes"]:
            self.assertIsNotNone(pr["teacher_max_delta_pos"])
            self.assertIsNotNone(pr["pct_of_teacher_max_delta_pos"])

        # Side-by-side comparison populated
        comp = report["comparison"]
        self.assertIsNotNone(comp)
        self.assertEqual(comp["step_a"], 100)
        self.assertEqual(comp["step_b"], 200)
        self.assertIn("g1_char_top1", comp["metrics"])
        self.assertIn("g2_long_swap_max_dpos", comp["metrics"])
        self.assertIsNotNone(comp["metrics"]["g2_z_god_pr"]["delta_b_minus_a"])

        # Ensure SONAR src_lang restored after cross-lingual EN encoding
        self.assertEqual(self.sonar_teacher.src_lang, "zho_Hans")

    def test_run_showcase_with_6teacher_npz_consensus(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--ckpt_dir",
                self.ckpt_step200,
                "--teacher_ckpt",
                self.teacher_ckpt_dir,
                "--parquet_path",
                self.parquet_path,
                "--config_file",
                self.config_path,
                "--emb_dir",
                self.npz_dir,
                "--pool_size",
                str(self.pool_size),
                "--batch_size",
                "16",
                "--sonar_batch_size",
                "16",
                "--device",
                "cpu",
                "--local_files_only",
            ]
        )
        report = run_showcase(args, sonar_teacher=self.sonar_teacher, tokenizer=self.tokenizer)
        _assert_all_floats_finite(report)

        s2 = report["section_2_gate2a_geometry"]
        self.assertTrue(s2["sonar_pool_ran"])
        self.assertEqual(s2["rel_spearman_mode"], "6_teacher_plus_p0_v4")
        self.assertIsNotNone(s2["rel_spearman_6t_consensus"])
        self.assertIsNotNone(s2["rel_spearman_teacher_z"])
        self.assertIsNotNone(s2["student_vs_teacher_z_cos"])

    def test_graduation_gate_verdict_pass_warn_fail(self):
        base_s1 = {
            "subspace_char_top1_acc": 0.998,
            "subspace_participation_ratio": 31.4,
            "subspace_pc1_var_ratio": 0.036,
            "masked_vs_auto_mask_max_diff": 0.0,
        }
        base_s2 = {"z_god_pr": 95.0, "sonar_pool_ran": True, "rel_spearman": 0.92}
        base_s3 = {"long_swap_summary": {"mean_max_delta_pos": 0.42}}
        base_s4 = {"paraphrase_retrieval": {"top1_acc": 1.0}}
        base_s5 = {"next_fwd_vs_rev_acc": 0.72}

        # 1. Full PASS
        v_pass = compute_graduation_verdict(base_s1, base_s2, base_s3, base_s4, base_s5)
        self.assertEqual(v_pass["overall_status"], "PASS")
        self.assertEqual(v_pass["vocal_cord_32d"]["status"], "PASS")
        self.assertEqual(v_pass["holographic_1024d"]["status"], "PASS")

        # 2. WARN when 0.85 <= rel_spearman < 0.90
        s2_warn = dict(base_s2, rel_spearman=0.87)
        v_warn = compute_graduation_verdict(base_s1, s2_warn, base_s3, base_s4, base_s5)
        self.assertEqual(v_warn["overall_status"], "WARN")
        self.assertEqual(v_warn["holographic_1024d"]["status"], "WARN")
        self.assertEqual(v_warn["holographic_1024d"]["checks"]["rel_spearman"]["status"], "WARN")

        # 3. FAIL when rel_spearman < 0.85
        s2_fail = dict(base_s2, rel_spearman=0.81)
        v_fail_rel = compute_graduation_verdict(base_s1, s2_fail, base_s3, base_s4, base_s5)
        self.assertEqual(v_fail_rel["overall_status"], "FAIL")
        self.assertEqual(v_fail_rel["holographic_1024d"]["status"], "FAIL")

        # 4. FAIL when Gate 1 fails (e.g., mask_diff > 1e-5)
        s1_fail = dict(base_s1, masked_vs_auto_mask_max_diff=1e-3)
        v_fail_g1 = compute_graduation_verdict(s1_fail, base_s2, base_s3, base_s4, base_s5)
        self.assertEqual(v_fail_g1["overall_status"], "FAIL")
        self.assertEqual(v_fail_g1["vocal_cord_32d"]["status"], "FAIL")

    def test_read_only_no_grad_and_zero_weight_edits(self):
        before_student_hashes = _hash_directory_files(self.ckpt_step100)
        before_teacher_hashes = _hash_directory_files(self.teacher_ckpt_dir)

        grad_flags_observed = []
        orig_encode_dual = HolographicCharEncoderV3CUDA.encode_dual

        def spy_encode_dual(self_mod, *args, **kwargs):
            grad_flags_observed.append(torch.is_grad_enabled())
            return orig_encode_dual(self_mod, *args, **kwargs)

        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--ckpt_dir",
                self.ckpt_step100,
                "--teacher_ckpt",
                self.teacher_ckpt_dir,
                "--parquet_path",
                self.parquet_path,
                "--pool_size",
                str(self.pool_size),
                "--batch_size",
                "16",
                "--device",
                "cpu",
                "--no_sonar",
            ]
        )

        with patch.object(HolographicCharEncoderV3CUDA, "encode_dual", new=spy_encode_dual):
            _ = run_showcase(args, tokenizer=self.tokenizer)

        self.assertGreater(len(grad_flags_observed), 0)
        self.assertTrue(all(flag is False for flag in grad_flags_observed))
        self.assertEqual(_hash_directory_files(self.ckpt_step100), before_student_hashes)
        self.assertEqual(_hash_directory_files(self.teacher_ckpt_dir), before_teacher_hashes)


if __name__ == "__main__":
    unittest.main()
