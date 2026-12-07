#!/usr/bin/env python3
"""Offline CPU integration tests for Phase 4 v3.5 Dual-Track Bidir 50k Verifier (#093)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import evals.verify_phase4_v35_bidir_50k as v35_mod
except ModuleNotFoundError:
    import evals.verify_phase4_v35_bidir_50k_task_093 as v35_mod

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA
from training.core.char_tokenizer import CharTokenizer


def _make_tiny_encoder_and_translator(tokenizer: CharTokenizer):
    vocab_size = tokenizer.vocab_size
    encoder = HolographicCharEncoderV3CUDA(
        vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        z_dim=64,
        d_sub=32,
        pad_token_id=tokenizer.pad_token_id,
        num_slots=8,
        slot_code_dim=16,
        num_pos_freqs=4,
        slot_attn_heads=2,
    ).eval()
    translator = ContinuousToTextTranslator32DCUDA(
        d_sub=32, hidden_dim=64, vocab_size=vocab_size
    ).eval()
    return encoder, translator


class TestVerifyPhase4V35Bidir50k(unittest.TestCase):
    def test_cli_arg_parser_contract(self) -> None:
        parser = v35_mod.build_arg_parser()
        args = parser.parse_args(
            ["--p1_ckpt", "/tmp/p1.pt", "--translator_ckpt", "/tmp/tr.pt"]
        )
        self.assertEqual(args.p1_ckpt, "/tmp/p1.pt")
        self.assertEqual(args.translator_ckpt, "/tmp/tr.pt")
        self.assertIsNone(args.corpus_path)
        self.assertEqual(args.arm, "all")
        self.assertEqual(args.steps, 10000)
        self.assertEqual(args.batch_size, 128)
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertEqual(args.target_chunk_chars, 20)
        self.assertEqual(args.max_chunk_chars, 24)
        self.assertEqual(args.ode_steps, 12)
        self.assertAlmostEqual(args.cavity_aug_prob, 0.30)
        self.assertEqual(args.max_train_samples, 50000)
        self.assertEqual(args.max_val_samples, 1000)
        self.assertEqual(args.max_target_len, 88)
        self.assertEqual(args.max_ctx_len, 96)
        self.assertEqual(args.d_flow, 512)
        self.assertEqual(args.n_layers, 6)
        self.assertEqual(args.n_heads, 8)
        self.assertFalse(args.save_ckpt)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.device, "auto")

    def test_cavity_aug_preserves_sphere_norm_and_clean_ratio(self) -> None:
        gen = torch.Generator().manual_seed(42)
        radius = 64.0 ** 0.5
        z_raw = F.normalize(torch.randn(512, 64, generator=gen), dim=-1) * radius

        # Clean mode (prob=0.0): exact bit-identical copy
        z_clean, mask_clean = v35_mod.apply_cavity_augmentation(z_raw, prob=0.0, generator=gen)
        self.assertEqual(int(mask_clean.sum().item()), 0)
        self.assertTrue(torch.allclose(z_clean, z_raw, atol=1e-6))

        # Cavity mode (prob=0.30): ~30% perturbed with alpha in [0.85, 1.00], exact sphere norm
        z_aug, mask_aug = v35_mod.apply_cavity_augmentation(z_raw, prob=0.30, alpha_min=0.85, alpha_max=1.00, generator=gen)
        aug_ratio = float(mask_aug.float().mean().item())
        self.assertGreater(aug_ratio, 0.20)
        self.assertLess(aug_ratio, 0.40)
        norms = z_aug.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.full_like(norms, radius), atol=1e-4))
        cos_all = F.cosine_similarity(z_aug, z_raw, dim=-1)
        self.assertTrue(torch.allclose(z_aug[~mask_aug], z_raw[~mask_aug], atol=1e-6))
        self.assertGreaterEqual(float(cos_all[mask_aug].min().item()), 0.85 - 1e-4)
        self.assertLessEqual(float(cos_all[mask_aug].max().item()), 1.00 + 1e-4)

    def test_end_to_end_mini_pipeline_both_arms(self) -> None:
        v35_mod.set_seed(123)
        tokenizer = CharTokenizer()
        encoder, translator = _make_tiny_encoder_and_translator(tokenizer)

        short_samples = [
            "今天天气真不错。",
            "小猫在院子里晒太阳。",
            "请帮我检查一下代码。",
            "人工智能正在快速发展。",
        ]
        long_samples = [
            "年轻的医生连夜抢救了重伤的病人，清晨时分大家终于松了一口气，病房里恢复了平静。",
            "我们在实验室里完成了双向微拍流架构的初步验证，结果表明长句词序保持率显著提升。",
            "def add(a, b): return a + b  # 简单函数示例，用于验证代码与长文本混合切分效果。",
            "山谷里的风吹过松林，远处的溪水潺潺流淌，夕阳把云层染成了温暖的橘红色和金黄色。",
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path = os.path.join(tmpdir, "tiny_p1.pt")
            tr_path = os.path.join(tmpdir, "translator_32d.pt")
            corpus_path = os.path.join(tmpdir, "mini_corpus.jsonl")
            out_dir = os.path.join(tmpdir, "out")

            torch.save(
                {"config": encoder.get_config(), "student_state": encoder.state_dict(), "global_step": 10},
                p1_path,
            )
            torch.save({"model_state_dict": translator.state_dict()}, tr_path)

            with open(corpus_path, "w", encoding="utf-8") as f:
                for i in range(24):
                    split = "train" if i < 16 else "val"
                    txt = short_samples[i % 4] if (i % 2 == 0) else long_samples[i % 4]
                    dom = "code" if "def " in txt else ("dialogue" if i % 2 == 0 else "general")
                    rec = {
                        "split": split, "ctx_text": f"上下文提示{i}：", "target_text": txt,
                        "domain": dom, "category": dom, "doc_id": f"doc_{i}",
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            report = v35_mod.main(
                [
                    "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                    "--arm", "all", "--steps", "3", "--batch_size", "4", "--d_flow", "64",
                    "--n_layers", "2", "--n_heads", "4", "--ode_steps", "3",
                    "--max_train_samples", "16", "--max_val_samples", "8",
                    "--out_dir", out_dir, "--save_ckpt", "--device", "cpu",
                ]
            )

            json_path = os.path.join(out_dir, "phase4_v35_bidir_report.json")
            md_path = os.path.join(out_dir, "phase4_v35_bidir_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            for arm_name in ("cplus_bidir_clean", "cplus_bidir_cavity"):
                self.assertIn(arm_name, report["arms"])
                self.assertIn(arm_name, loaded["arms"])
                arm_d = loaded["arms"][arm_name]
                for key in ("val_pred", "val_oracle", "val_chunk_only", "train_200", "role_swap", "cavity_sweep", "go_no_go"):
                    self.assertIn(key, arm_d)
                self.assertIn("long_bigram_f1", arm_d["val_pred"])
                self.assertEqual(len(arm_d["cavity_sweep"]), 4)
                ckpt_file = os.path.join(out_dir, f"phase4_v35_{arm_name}.pt")
                self.assertTrue(os.path.isfile(ckpt_file))
                ckpt_obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                self.assertIn("model_state_dict", ckpt_obj)
                self.assertIn("length_predictor_state_dict", ckpt_obj)

            self.assertIn("## Go/No-Go Gate Checklist", md_text)
            self.assertIn("#091 flat_zgod (Bidir full)", md_text)
            self.assertIn("32.3%", md_text)
            self.assertIn("#075 Ref (P1 v2 flat)", md_text)
            self.assertIn("#092 cplus_dual_track (Causal AR)", md_text)
            self.assertIn("#091 oracle_h_tokens (Upper Bound)", md_text)


if __name__ == "__main__":
    unittest.main()
