import inspect
import json
import math
import os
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

from evals.verify_phase0_v4_showcase import (
    build_arg_parser,
    char_unigram_cosine,
    load_v4_showcase_bundle,
    resolve_v4_checkpoint_dir,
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
from training.losses.phase0_god_manifold_v4_loss import (
    GodManifoldV4LossWeights,
    compute_god_v4_manifold_loss,
)
from training.train_phase0_v4_cuda import save_phase0_v4_checkpoint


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

    def decode(self, ids, skip_special_tokens=True):
        toks = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in (self.pad_token_id, self.eos_token_id):
                continue
            toks.append(self._id_to_tok.get(ii, ""))
        return "".join(toks)


class _MockSonarEncoder(nn.Module):
    def __init__(self, vocab_size: int = 260, d_model: int = 128):
        super().__init__()
        self.config = type("Cfg", (), {"d_model": d_model, "hidden_size": d_model})()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(512, d_model)
        self.proj = nn.Linear(d_model, d_model)
        gen = torch.Generator(device="cpu").manual_seed(77)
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


def _build_synthetic_clauses(n_total: int = 48) -> list:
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
        # Keep length strictly within [15, 25] chars
        clause = f"{s}{v}{o}{t}"[:24]
        if len(clause) < 15:
            clause = clause + "真美"
        clauses.append(clause)
    return clauses


class TestVerifyPhase0V4Showcase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.pool_size = 48
        self.emb_dims = [64, 96, 80, 112, 88, 128]
        self.d_model = 128
        self.z_dim = 128
        self.num_l1_bits = 2
        self.num_l2_bits = 1
        self.sketch_dim = 16
        self.slot_code_dim = 16
        self.unfolder_hidden_dim = 32
        self.unmix_steps = 2
        self.muvera_seed = 42

        torch.manual_seed(42)
        np.random.seed(42)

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

        self.clauses = _build_synthetic_clauses(self.pool_size)
        self.parquet_path = os.path.join(self.root, "clauses.parquet")
        pd.DataFrame({"chunks": [[c] for c in self.clauses]}).to_parquet(
            self.parquet_path, index=False
        )

        # Build 5 base teacher .npz files aligned with SONAR encodings
        self.npz_dir = os.path.join(self.root, "embs")
        os.makedirs(self.npz_dir, exist_ok=True)
        e_sonar, seq_embs, mask = self.sonar_teacher.encode_texts(
            self.clauses, device=torch.device("cpu")
        )
        e_sonar_f = e_sonar.clone().float()

        teacher_names = ["bge", "qwen", "xiaobu", "youtu", "conan_v1"]
        patterns = {}
        self.base_slices = []
        gen = torch.Generator(device="cpu").manual_seed(123)
        for name, dim_m in zip(teacher_names, self.emb_dims[:-1]):
            proj = torch.randn(self.emb_dims[-1], dim_m, generator=gen) / math.sqrt(
                float(self.emb_dims[-1])
            )
            emb_m = F.normalize(e_sonar_f @ proj, p=2, dim=-1) * math.sqrt(float(dim_m))
            arr = emb_m.numpy().astype(np.float16)
            self.base_slices.append(torch.from_numpy(arr.astype(np.float32)))
            sub_dir = os.path.join(self.npz_dir, name)
            os.makedirs(sub_dir, exist_ok=True)
            rel_path = f"{name}/{name}_embeddings_chunk_{{start:07d}}_{{end:07d}}.npz"
            patterns[name] = rel_path
            np.savez_compressed(
                os.path.join(sub_dir, f"{name}_embeddings_chunk_0000000_0000048.npz"),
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

        # Train a compact Phase 0 v4 model for 3 steps so checkpoint weights are non-degenerate
        self.ckpt_parent = os.path.join(self.root, "checkpoints", "p0_v4")
        os.makedirs(self.ckpt_parent, exist_ok=True)
        partitioner = FixedMuveraSimHashPartitionerCUDA(
            seq_dim=self.emb_dims[-1],
            num_l1_bits=self.num_l1_bits,
            num_l2_bits=self.num_l2_bits,
            sketch_dim=self.sketch_dim,
            seed=self.muvera_seed,
        )
        fuser = SensoryFuserCUDA(emb_dims=self.emb_dims, d_model=self.d_model)
        god_encoder = HierarchicalGodEncoderV4CUDA(
            d_model=self.d_model,
            z_dim=self.z_dim,
            num_l1_buckets=1 << self.num_l1_bits,
            num_l2_subbuckets=1 << self.num_l2_bits,
            sketch_dim=self.sketch_dim,
            slot_code_dim=self.slot_code_dim,
            sphere_scale=True,
        )
        god_unfolder = HierarchicalGodUnfolderV4CUDA(
            z_dim=self.z_dim,
            num_l1_buckets=1 << self.num_l1_bits,
            num_l2_subbuckets=1 << self.num_l2_bits,
            sketch_dim=self.sketch_dim,
            hidden_dim=self.unfolder_hidden_dim,
            unmix_steps=self.unmix_steps,
        )
        recon_heads = MultiViewReconstructionHeadsCUDA(z_dim=self.z_dim, emb_dims=self.emb_dims)
        next_head = AsymmetricNextClauseHeadCUDA(z_dim=self.z_dim)

        bt_all = partitioner(seq_embs.clone().float(), mask.clone().float())
        all_6 = self.base_slices + [e_sonar_f]
        opt = torch.optim.AdamW(
            list(fuser.parameters())
            + list(god_encoder.parameters())
            + list(god_unfolder.parameters())
            + list(recon_heads.parameters())
            + list(next_head.parameters()),
            lr=3e-3,
        )
        weights = GodManifoldV4LossWeights()
        for _ in range(3):
            opt.zero_grad()
            loss, _metrics, _aux = compute_god_v4_manifold_loss(
                fuser=fuser,
                god_encoder=god_encoder,
                god_unfolder=god_unfolder,
                recon_heads=recon_heads,
                teacher_embs=all_6,
                bucket_targets=bt_all,
                next_clause_head=next_head,
                weights=weights,
            )
            loss.backward()
            opt.step()

        self.saved_ckpt_dir = save_phase0_v4_checkpoint(
            out_dir=self.ckpt_parent,
            prefix="p0_v4_muvera_sonar",
            step=100,
            fuser=fuser,
            god_encoder_v4=god_encoder,
            god_unfolder_v4=god_unfolder,
            muvera_partitioner=partitioner,
            recon_heads=recon_heads,
            next_clause_head=next_head,
            health_metrics={"participation_ratio": 12.34, "l1_gate_acc": 0.95},
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_flags_and_char_unigram_baseline(self):
        parser = build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.ckpt_dir, "checkpoints/p0_v4")
        self.assertEqual(args.config_file, "dataset_config.json")
        self.assertEqual(args.npz_dir, "embs")
        self.assertEqual(args.parquet_path, "data/Basic_ZH/chunked_mixed_omni_prefix20k.parquet")
        self.assertEqual(args.pool_size, 2048)
        self.assertEqual(args.batch_size, 128)
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.sonar_model, "cointegrated/SONAR_200_text_encoder")
        self.assertEqual(args.sonar_decoder_model, "")
        self.assertFalse(args.local_files_only)
        self.assertEqual(args.seed, 42)

        c_trap = char_unigram_cosine(
            "公司解雇了一位经验丰富的老工程师",
            "一位经验丰富的老工程师解雇了公司",
        )
        c_para = char_unigram_cosine(
            "公司解雇了一位经验丰富的老工程师",
            "那名资深技术人员被企业辞退了",
        )
        self.assertGreater(c_trap, 0.95)
        self.assertLess(c_para, 0.25)

    def test_dynamic_checkpoint_resolution_and_loading(self):
        resolved_from_parent = resolve_v4_checkpoint_dir(self.ckpt_parent)
        resolved_from_direct = resolve_v4_checkpoint_dir(self.saved_ckpt_dir)
        self.assertEqual(resolved_from_parent, os.path.abspath(self.saved_ckpt_dir))
        self.assertEqual(resolved_from_direct, os.path.abspath(self.saved_ckpt_dir))

        bundle = load_v4_showcase_bundle(self.ckpt_parent, device=torch.device("cpu"))
        self.assertEqual(bundle["global_step"], 100)
        self.assertEqual(bundle["arch"]["emb_dims"], self.emb_dims)
        self.assertEqual(bundle["arch"]["d_model"], self.d_model)
        self.assertEqual(bundle["arch"]["z_dim"], self.z_dim)
        self.assertEqual(bundle["arch"]["num_l1_bits"], self.num_l1_bits)
        self.assertEqual(bundle["arch"]["num_l2_bits"], self.num_l2_bits)
        self.assertEqual(bundle["arch"]["sketch_dim"], self.sketch_dim)
        self.assertEqual(bundle["arch"]["unfolder_hidden_dim"], self.unfolder_hidden_dim)
        self.assertFalse(bundle["god_encoder"].training)
        self.assertFalse(bundle["god_unfolder"].training)

    def test_end_to_end_showcase_offline_and_zero_skip_enforced(self):
        # Verify strict #049 unfolder signatures before running
        self.assertEqual(
            list(inspect.signature(HierarchicalGodUnfolderV4CUDA.forward).parameters.keys()),
            ["self", "z_god"],
        )
        self.assertEqual(
            list(inspect.signature(HierarchicalGodUnfolderV4CUDA.unfold_active).parameters.keys()),
            ["self", "z_god", "threshold"],
        )

        unfold_active_calls = []
        unfold_forward_calls = []
        orig_unfold_active = HierarchicalGodUnfolderV4CUDA.unfold_active
        orig_unfold_forward = HierarchicalGodUnfolderV4CUDA.forward

        def spy_unfold_active(self_mod, z_god, threshold=0.5):
            unfold_active_calls.append((z_god.shape, threshold))
            return orig_unfold_active(self_mod, z_god, threshold=threshold)

        def spy_unfold_forward(self_mod, z_god):
            unfold_forward_calls.append(z_god.shape)
            return orig_unfold_forward(self_mod, z_god)

        with (
            patch.object(HierarchicalGodUnfolderV4CUDA, "unfold_active", new=spy_unfold_active),
            patch.object(HierarchicalGodUnfolderV4CUDA, "forward", new=spy_unfold_forward),
        ):
            res = run_showcase(
                ckpt_dir=self.ckpt_parent,
                config_file=self.config_path,
                npz_dir=self.npz_dir,
                parquet_path=self.parquet_path,
                pool_size=self.pool_size,
                batch_size=16,
                device="cpu",
                sonar_decoder_model="",
                local_files_only=True,
                seed=42,
                sonar_teacher=self.sonar_teacher,
            )

        self.assertEqual(res["global_step"], 100)
        self.assertEqual(res["pool_size"], self.pool_size)
        self.assertTrue(math.isfinite(res["pr"]) and res["pr"] > 1.0)
        self.assertTrue(math.isfinite(res["mean_recon_cos"]))
        self.assertEqual(
            set(res["per_teacher_recon_cos"].keys()),
            {"bge", "qwen", "xiaobu", "youtu", "conan_v1", "sonar"},
        )
        for key in (
            "l1_gate_acc",
            "l1_active_cos",
            "l1_pos_mae",
            "l2_gate_acc",
            "l2_active_cos",
            "l2_pos_mae",
        ):
            self.assertIn(key, res)
            self.assertTrue(math.isfinite(res[key]), f"{key} is not finite: {res[key]}")

        self.assertEqual(len(res["slerp_walks"]), 3)
        for walk in res["slerp_walks"]:
            self.assertEqual([round(s["t"], 2) for s in walk["steps"]], [0.0, 0.25, 0.5, 0.75, 1.0])
            for st in walk["steps"]:
                if 0.0 < st["t"] < 1.0:
                    self.assertIsNotNone(st["bridge_idx"])
                    self.assertNotIn(st["bridge_idx"], (walk["idx_a"], walk["idx_b"]))

        self.assertEqual(len(res["unfold_xray"]), 3)
        self.assertEqual(len(res["swap_probes"]), 3)
        self.assertEqual(len(res["semantic_traps"]), 3)
        self.assertEqual(len(res["next_clause_intuition"]), 4)
        self.assertIsNone(res["sonar_decoder"])

        # Section 3 called unfold_active 3 (xray) + 6 (3 swap pairs x 2) = 9 times using ONLY z_god
        self.assertEqual(len(unfold_active_calls), 9)
        for shape, thresh in unfold_active_calls:
            self.assertEqual(shape[-1], self.z_dim)
            self.assertEqual(thresh, 0.5)
        self.assertGreaterEqual(len(unfold_forward_calls), 12)
        for shape in unfold_forward_calls:
            self.assertEqual(shape[-1], self.z_dim)

        # Ensure src_lang was cleanly restored after EN encoding in Section 4A
        self.assertEqual(self.sonar_teacher.src_lang, "zho_Hans")

    def test_optional_sonar_decoder_graceful_fallback(self):
        res = run_showcase(
            ckpt_dir=self.saved_ckpt_dir,
            config_file=self.config_path,
            npz_dir=self.npz_dir,
            parquet_path=self.parquet_path,
            pool_size=self.pool_size,
            batch_size=24,
            device="cpu",
            sonar_decoder_model="/nonexistent/local/sonar_decoder_model",
            local_files_only=True,
            seed=42,
            sonar_teacher=self.sonar_teacher,
        )
        self.assertIsInstance(res["sonar_decoder"], dict)
        self.assertIn("error", res["sonar_decoder"])

    def test_optional_sonar_decoder_mocked_success(self):
        class _FakeDecTok:
            lang_code_to_id = {"zho_Hans": 250001, "eng_Latn": 250002}
            unk_token_id = 3

            def batch_decode(self, ids, skip_special_tokens=True):
                return [f"decoded_{int(row[0])}" for row in ids.tolist()]

        class _FakeDecModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))
                self.seen_shapes = []
                self.seen_bos = []

            def generate(self, encoder_outputs=None, attention_mask=None, **kwargs):
                self.seen_shapes.append(tuple(encoder_outputs.last_hidden_state.shape))
                self.seen_bos.append(kwargs.get("forced_bos_token_id"))
                bsz = encoder_outputs.last_hidden_state.shape[0]
                bos = int(kwargs.get("forced_bos_token_id") or 1)
                return torch.full((bsz, 2), bos, dtype=torch.long)

        fake_tok = _FakeDecTok()
        fake_model = _FakeDecModel()

        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
            patch("transformers.AutoModelForSeq2SeqLM.from_pretrained", return_value=fake_model),
        ):
            res = run_showcase(
                ckpt_dir=self.saved_ckpt_dir,
                config_file=self.config_path,
                npz_dir=self.npz_dir,
                parquet_path=self.parquet_path,
                pool_size=self.pool_size,
                batch_size=24,
                device="cpu",
                sonar_decoder_model="mock/SONAR_200_text_decoder",
                local_files_only=True,
                seed=42,
                sonar_teacher=self.sonar_teacher,
            )

        dec = res["sonar_decoder"]
        self.assertIsNotNone(dec)
        self.assertNotIn("error", dec)
        self.assertTrue(math.isfinite(dec["heldout_cos"]))
        self.assertTrue(math.isfinite(dec["norm_ratio"]))
        self.assertEqual(len(dec["heldout_samples"]), 3)
        self.assertEqual(len(dec["midpoint_samples"]), 3)
        self.assertEqual(fake_model.seen_shapes, [(3, 1, self.emb_dims[-1])] * 4)
        self.assertEqual(fake_model.seen_bos, [250001, 250002, 250001, 250002])


if __name__ == "__main__":
    unittest.main()
