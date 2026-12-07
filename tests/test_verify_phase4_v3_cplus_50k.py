#!/usr/bin/env python3
"""Offline CPU integration tests for Phase 4 v3 C+ 50k two-arm verifier (#092)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import evals.verify_phase4_v3_cplus_50k as cplus_mod
except ModuleNotFoundError:
    import evals.verify_phase4_v3_cplus_50k_task_092 as cplus_mod

from evals.verify_phase4_v3_holographic_50k import ContinuousToTextTranslator32D
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_causal_broca_v3_cuda import CausalBrocaFlowLeftBrainV3, split_into_micro_chunks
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
    translator = ContinuousToTextTranslator32D(
        d_sub=32, hidden_dim=64, vocab_size=vocab_size
    ).eval()
    return encoder, translator


class TestVerifyPhase4V3CPlus50k(unittest.TestCase):
    def test_cli_arg_parser_contract(self) -> None:
        parser = cplus_mod.build_arg_parser()
        args = parser.parse_args(
            ["--p1_ckpt", "/tmp/p1.pt", "--translator_ckpt", "/tmp/tr.pt"]
        )
        self.assertEqual(args.p1_ckpt, "/tmp/p1.pt")
        self.assertEqual(args.translator_ckpt, "/tmp/tr.pt")
        self.assertEqual(args.p0_ckpt, "")
        self.assertIsNone(args.corpus_path)
        self.assertEqual(args.arm, "all")
        self.assertEqual(args.steps, 10000)
        self.assertEqual(args.batch_size, 128)
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertEqual(args.target_chunk_chars, 20)
        self.assertEqual(args.max_chunk_chars, 24)
        self.assertEqual(args.refiner_steps, 3)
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

    def test_multibeat_rollout_uses_self_generated_prefix(self) -> None:
        cplus_mod.set_seed(7)
        tokenizer = CharTokenizer()
        device = torch.device("cpu")
        encoder, translator = _make_tiny_encoder_and_translator(tokenizer)
        recs = [
            {"ctx_text": "问：短句？", "target_text": "这是短回复。", "domain": "dialogue"},
            {
                "ctx_text": "背景：长句测试。",
                "target_text": "第一句话用于测试多拍生成，第二句话继续延伸内容，第三句话收尾。",
                "domain": "general",
            },
        ]
        cache = cplus_mod.build_full_sentence_cache(
            recs, encoder, tokenizer, max_target_len=88, max_ctx_len=64, batch_size=2, device=device
        )
        stats = cplus_mod.compute_whitening_stats(
            cache["target_z_god"], cache["target_h_sub"], cache["target_len"]
        )
        model = CausalBrocaFlowLeftBrainV3(
            d_sub=32, d_z=64, d_model=64, d_flow=64, n_layers=2, n_heads=4,
            vocab_size=tokenizer.vocab_size, refiner_steps=2,
            sub_mean=stats["sub_mean"], sub_std=stats["sub_std"],
        ).eval()
        res = cplus_mod.evaluate_multibeat_rollout(
            model, translator, encoder, tokenizer, cache, stats,
            target_chunk_chars=12, max_chunk_chars=16, max_target_len=88,
            max_ctx_len=64, batch_size=2, device=device,
            use_macro=True, use_true_len=True, return_prefixes=True,
        )
        self.assertEqual(len(res["gen_texts"]), 2)
        self.assertGreater(len(res["spoken_chunks"][1]), 1)
        for i, rec in enumerate(recs):
            gt_chunks = split_into_micro_chunks(rec["target_text"], 12, 16)
            pfxs = res["prefixes_log"][i]
            spoken = res["spoken_chunks"][i]
            self.assertEqual(len(pfxs), len(gt_chunks))
            self.assertEqual(pfxs[0], rec["ctx_text"])
            for k in range(1, len(pfxs)):
                expected_self_pfx = rec["ctx_text"] + "".join(spoken[:k])
                self.assertEqual(pfxs[k], expected_self_pfx)
                oracle_pfx = rec["ctx_text"] + "".join(gt_chunks[:k])
                if spoken[:k] != gt_chunks[:k]:
                    self.assertNotEqual(pfxs[k], oracle_pfx)

    def test_end_to_end_mini_pipeline_both_arms(self) -> None:
        cplus_mod.set_seed(123)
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
            "我们在实验室里完成了多拍因果流架构的初步验证，结果表明长句词序保持率显著提升。",
            "def add(a, b): return a + b  # 简单函数示例，用于验证代码与长文本混合切分效果。",
            "山谷里的风吹过松林，远处的溪水潺潺流淌，夕阳把云层染成了温暖的橘红色和金黄色。",
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path = os.path.join(tmpdir, "tiny_p1.pt")
            tr_path = os.path.join(tmpdir, "translator_32d.pt")
            corpus_path = os.path.join(tmpdir, "mini_corpus.jsonl")
            out_dir = os.path.join(tmpdir, "out")

            torch.save(
                {
                    "config": encoder.get_config(),
                    "student_state": encoder.state_dict(),
                    "global_step": 10,
                },
                p1_path,
            )
            torch.save({"model_state_dict": translator.state_dict()}, tr_path)

            with open(corpus_path, "w", encoding="utf-8") as f:
                for i in range(24):
                    split = "train" if i < 16 else "val"
                    txt = short_samples[i % 4] if (i % 2 == 0) else long_samples[i % 4]
                    dom = "code" if "def " in txt else ("dialogue" if i % 2 == 0 else "general")
                    rec = {
                        "split": split,
                        "ctx_text": f"上下文提示{i}：",
                        "target_text": txt,
                        "domain": dom,
                        "category": dom,
                        "doc_id": f"doc_{i}",
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            report = cplus_mod.main(
                [
                    "--p1_ckpt", p1_path,
                    "--translator_ckpt", tr_path,
                    "--corpus_path", corpus_path,
                    "--arm", "all",
                    "--steps", "3",
                    "--batch_size", "4",
                    "--d_flow", "64",
                    "--n_layers", "2",
                    "--n_heads", "4",
                    "--max_train_samples", "16",
                    "--max_val_samples", "8",
                    "--out_dir", out_dir,
                    "--save_ckpt",
                    "--device", "cpu",
                ]
            )

            json_path = os.path.join(out_dir, "phase4_v3_cplus_report.json")
            md_path = os.path.join(out_dir, "phase4_v3_cplus_report.md")
            ckpt_arm1 = os.path.join(out_dir, "phase4_v3_cplus_causal_full_flat.pt")
            ckpt_arm2 = os.path.join(out_dir, "phase4_v3_cplus_cplus_dual_track.pt")

            for p in (json_path, md_path, ckpt_arm1, ckpt_arm2):
                self.assertTrue(os.path.isfile(p), f"Missing expected artifact: {p}")

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertIn("causal_full_flat", loaded["arms"])
            self.assertIn("cplus_dual_track", loaded["arms"])
            for arm_name in ("causal_full_flat", "cplus_dual_track"):
                a = loaded["arms"][arm_name]
                self.assertIn("val_pred", a)
                self.assertIn("val_oracle", a)
                self.assertIn("train_200", a)
                self.assertIn("role_swap", a)
                self.assertEqual(len(a["cavity_sweep"]), 4)
                self.assertGreaterEqual(a["val_pred"]["char_acc"], 0.0)
                self.assertLessEqual(a["val_pred"]["char_acc"], 1.0)
            self.assertIn("val_chunk_only", loaded["arms"]["cplus_dual_track"])
            self.assertEqual(report["n_train"], 16)
            self.assertEqual(report["n_val"], 8)

            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()
            for marker in ("#075 Ref", "#092 causal_full_flat", "#092 cplus_dual_track", "#092 cplus_chunk_only"):
                self.assertIn(marker, md_text)


if __name__ == "__main__":
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestVerifyPhase4V3CPlus50k)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0
    print(f"\n[Summary] Ran {result.testsRun} tests in {elapsed:.2f}s | failures={len(result.failures)} errors={len(result.errors)}")
    sys.exit(0 if result.wasSuccessful() else 1)
