#!/usr/bin/env python3
"""Offline CPU integration tests for Phase 4 v4.1 Anchor-Locking 50k Verifier (#095)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import evals.verify_phase4_v4_anchor_50k_task_095 as v4_eval
except ModuleNotFoundError:
    import evals.verify_phase4_v4_anchor_50k as v4_eval

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA
from training.core.char_tokenizer import CharTokenizer


def _make_tiny_encoder_and_translator(tokenizer: CharTokenizer):
    vocab_size = tokenizer.vocab_size
    encoder = HolographicCharEncoderV3CUDA(
        vocab_size=vocab_size, d_model=64, n_heads=4, n_layers=2,
        max_seq_len=256, z_dim=64, d_sub=32, pad_token_id=tokenizer.pad_token_id,
        num_slots=8, slot_code_dim=16, num_pos_freqs=4, slot_attn_heads=2,
    ).eval()
    translator = ContinuousToTextTranslator32DCUDA(
        d_sub=32, hidden_dim=64, vocab_size=vocab_size
    ).eval()
    return encoder, translator


def _write_mini_fixture(tmpdir: str, encoder: HolographicCharEncoderV3CUDA, translator: ContinuousToTextTranslator32DCUDA):
    samples = [
        ("请说明永动机与热力学第一定律的关系：", "永动机违背了热力学第一定律，不能凭空做功。"),
        ("介绍GPT-4在100℃监测任务中的作用：", "GPT-4可以分析100℃高温传感器的实时日志数据，并在系统出现异常时自动生成清晰的告警与排查步骤。"),
        ("请检查Python3.11中的def add(a, b)实现：", "在Python3.11里def add(a, b)直接返回两数之和。"),
        ("关于量子纠缠与贝尔不等式的实验说明：", "贝尔不等式实验验证了量子纠缠的非局域相关性，推动了量子通信协议与高精度传感器的工程化落地。"),
    ]
    p1_path = os.path.join(tmpdir, "tiny_p1.pt")
    tr_path = os.path.join(tmpdir, "translator_32d.pt")
    corpus_path = os.path.join(tmpdir, "mini_corpus.jsonl")
    torch.save({"config": encoder.get_config(), "student_state": encoder.state_dict(), "global_step": 10}, p1_path)
    torch.save({"model_state_dict": translator.state_dict()}, tr_path)
    with open(corpus_path, "w", encoding="utf-8") as f:
        for i in range(24):
            ctx, txt = samples[i % len(samples)]
            rec = {
                "split": "train" if i < 16 else "val", "ctx_text": f"[#{i}]{ctx}",
                "target_text": txt, "domain": "code" if "Python3.11" in txt else "general",
                "category": "general", "doc_id": f"doc_{i}",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p1_path, tr_path, corpus_path


class TestVerifyPhase4V4Anchor50k(unittest.TestCase):
    def test_cli_and_3axis_metric_helpers(self) -> None:
        args = v4_eval.build_arg_parser().parse_args(
            ["--p1_ckpt", "/tmp/p1.pt", "--translator_ckpt", "/tmp/tr.pt"]
        )
        self.assertEqual(args.arm, "all")
        self.assertEqual(args.steps, 10000)
        self.assertEqual(args.batch_size, 128)
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertEqual(args.num_sem_slots, 4)
        self.assertEqual(args.slot_bottleneck_dim, 256)
        self.assertEqual(args.target_chunk_chars, 20)
        self.assertEqual(args.max_chunk_chars, 24)
        self.assertEqual(args.num_rounds, 4)
        self.assertEqual(args.ode_steps_per_round, 4)
        self.assertEqual(args.max_active_len, 192)
        self.assertAlmostEqual(args.cavity_aug_prob, 0.30)
        self.assertEqual(args.max_train_samples, 50000)
        self.assertEqual(args.max_val_samples, 1000)
        self.assertEqual(args.max_target_len, 88)
        self.assertEqual(args.max_ctx_len, 96)
        self.assertEqual(args.d_flow, 512)
        self.assertEqual(args.n_layers, 6)
        self.assertEqual(args.n_heads, 8)
        self.assertFalse(args.save_ckpt)
        self.assertEqual(args.save_every, 3000)
        self.assertIsNone(args.resume_dir)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.device, "auto")

        eye = torch.eye(10, dtype=torch.float32)
        m_id = v4_eval.compute_semantic_retrieval_metrics(eye, eye)
        self.assertAlmostEqual(m_id["rt_zgod_cos_raw"], 1.0, places=5)
        self.assertAlmostEqual(m_id["sem_r1"], 1.0, places=5)
        self.assertAlmostEqual(m_id["sem_r5"], 1.0, places=5)
        self.assertAlmostEqual(m_id["sem_mrr"], 1.0, places=5)
        m_shift = v4_eval.compute_semantic_retrieval_metrics(torch.roll(eye, 1, dims=0), eye)
        self.assertAlmostEqual(m_shift["sem_r1"], 0.0, places=5)

        ctx = "请解释为什么永动机违背了热力学第一定律，以及GPT-4在100℃环境下的表现。"
        tgt = "永动机不可能存在，因为它违背了热力学第一定律；而GPT-4在100℃下需要散热。"
        ents = v4_eval.extract_shared_context_entities(ctx, tgt)
        for expected in ("GPT-4", "100℃", "永动机", "热力学第一定律"):
            self.assertIn(expected, ents)
        r_full = v4_eval.compute_context_entity_recall([tgt], [tgt], [ctx])
        self.assertAlmostEqual(r_full["entity_recall"], 1.0, places=5)
        r_half = v4_eval.compute_context_entity_recall(["永动机和GPT-4都可以讨论。"], [tgt], [ctx])
        self.assertAlmostEqual(r_half["entity_recall"], 2.0 / len(ents), places=5)
        r_zero = v4_eval.compute_context_entity_recall(["今天天气真不错。"], [tgt], [ctx])
        self.assertAlmostEqual(r_zero["entity_recall"], 0.0, places=5)

    def test_active_pool_strictly_real_ctx_and_zero_slot_leak(self) -> None:
        v4_eval.set_seed(7)
        tokenizer = CharTokenizer()
        encoder, _ = _make_tiny_encoder_and_translator(tokenizer)
        device = torch.device("cpu")
        w_sub_ortho = v4_eval.orthonormalize_subspace_rows_f64(encoder.char_subspace_proj.weight)

        long_head = "永动机与热力学第一定律是物理学经典命题。"
        long_mid = "这是一段用于测试超长上下文截断行为的中间填充内容，" * 12
        long_tail = "请直接给出严谨结论并引用GPT-4参数："
        long_ctx = long_head + long_mid + long_tail
        self.assertGreater(len(tokenizer.encode(long_ctx, add_special_tokens=False)), 192)

        recs = [
            {"ctx_text": long_ctx, "target_text": "永动机违背了热力学第一定律，因此无法实现，相关实验已在GPT-4报告中详细记录并反复验证。"},
            {"ctx_text": "", "target_text": "无上下文短句测试。"},
        ]
        full_cache = v4_eval.build_full_sentence_cache(recs, encoder, tokenizer, 88, 96, 4, device)
        beat_cache = v4_eval.build_v4_micro_chunk_cache(
            full_cache, encoder, tokenizer, w_sub_ortho,
            target_chunk_chars=20, max_chunk_chars=24, max_ctx_len=96,
            max_active_len=192, num_sem_slots=4, batch_size=4, device=device,
        )
        self.assertEqual(beat_cache["chunk_sem_slots"].dtype, torch.float16)
        self.assertEqual(beat_cache["chunk_sem_slots"].shape[1:], (4, encoder.d_model))
        self.assertLess(beat_cache["max_slot_subspace_leak"], 1e-5)

        slots_clean, valid_clean = v4_eval.prepare_semantic_slots_batch(
            beat_cache["chunk_sem_slots"], beat_cache["chunk_sem_valid"], w_sub_ortho, device
        )
        self.assertLess(float(torch.matmul(slots_clean, w_sub_ortho.T).abs().max().item()), 1e-5)
        _, slots_aug, _ = v4_eval.apply_v4_cavity_augmentation(
            beat_cache["chunk_z_god"], slots_clean, valid_clean, w_sub_ortho, prob=1.0,
            generator=torch.Generator().manual_seed(11),
        )
        self.assertLess(float(torch.matmul(slots_aug, w_sub_ortho.T).abs().max().item()), 1e-5)

        active_ids = beat_cache["parent_active_ctx_ids"]
        decoded_0 = tokenizer.decode(active_ids[0].tolist(), skip_special_tokens=True)
        self.assertEqual(int(beat_cache["parent_active_ctx_lens"][0].item()), 192)
        self.assertIn("永动机与热力学第一定律", decoded_0)
        self.assertIn("引用GPT-4参数", decoded_0)
        self.assertNotIn("反复验证", decoded_0)

        a_tok, a_sub, a_mask = v4_eval.encode_real_active_ctx(encoder, active_ids, tokenizer.pad_token_id, device)
        self.assertEqual(tuple(a_tok.shape), (2, 192, encoder.d_model))
        self.assertEqual(tuple(a_sub.shape), (2, 192, encoder.d_sub))
        self.assertTrue(bool(a_mask[0].all().item()))
        self.assertFalse(bool(a_mask[1].any().item()))
        self.assertTrue(torch.isfinite(a_tok).all() and torch.isfinite(a_sub).all())

    def test_end_to_end_mini_pipeline_both_arms(self) -> None:
        v4_eval.set_seed(123)
        tokenizer = CharTokenizer()
        encoder, translator = _make_tiny_encoder_and_translator(tokenizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path, tr_path, corpus_path = _write_mini_fixture(tmpdir, encoder, translator)
            out_dir = os.path.join(tmpdir, "out")

            report = v4_eval.main([
                "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                "--arm", "all", "--steps", "3", "--batch_size", "4", "--d_flow", "64",
                "--n_layers", "2", "--n_heads", "4", "--num_sem_slots", "4", "--slot_bottleneck_dim", "32",
                "--num_rounds", "2", "--ode_steps_per_round", "2",
                "--max_train_samples", "16", "--max_val_samples", "8",
                "--out_dir", out_dir, "--save_ckpt", "--device", "cpu",
            ])
            json_path = os.path.join(out_dir, "phase4_v4_anchor_report.json")
            md_path = os.path.join(out_dir, "phase4_v4_anchor_report.md")
            self.assertTrue(os.path.isfile(json_path) and os.path.isfile(md_path))
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            for arm_name in ("v4_k4_anchor_clean", "v4_k4_anchor_cavity"):
                self.assertIn(arm_name, report["arms"])
                ad = loaded["arms"][arm_name]
                for key in ("val_pred", "val_oracle", "val_chunk_only", "train_200", "role_swap", "cavity_sweep", "scorecard"):
                    self.assertIn(key, ad)
                for m_key in ("sem_r1", "sem_r5", "sem_mrr", "entity_recall", "mean_p_copy"):
                    self.assertIn(m_key, ad["val_pred"])
                self.assertIn("loss_stutter", ad["train"]["history"][-1])
                self.assertIn("loss_ptr", ad["train"]["history"][-1])
                self.assertIn("sem_disc_acc", ad["role_swap"])
                self.assertEqual(len(ad["cavity_sweep"]), 4)
                ckpt_file = os.path.join(out_dir, f"phase4_v4_{arm_name}.pt")
                self.assertTrue(os.path.isfile(ckpt_file))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f"arm_done_{arm_name}.json")))
                self.assertFalse(os.path.isfile(os.path.join(out_dir, f"resume_{arm_name}.pt")))
                ckpt_obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                self.assertIn("model_state_dict", ckpt_obj)
                self.assertIn("length_predictor_state_dict", ckpt_obj)
            self.assertIsNotNone(loaded["arms"]["v4_k4_anchor_clean"]["val_1round"])
            for marker in (
                "# Phase 4 v4.1 Anchor-Locking MaskGIT-Flow 50k Report (#095)",
                "Val-1000 Sem R@1",
                "1-round",
                "#093 cplus_bidir_clean",
                "33.8%",
                "0.314",
                "#094 v4_k4_anchor_clean",
                "57.2%",
                "48.9%",
            ):
                self.assertIn(marker, md_text)

    def test_rolling_checkpoint_save_and_resume(self) -> None:
        v4_eval.set_seed(99)
        tokenizer = CharTokenizer()
        encoder, translator = _make_tiny_encoder_and_translator(tokenizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path, tr_path, corpus_path = _write_mini_fixture(tmpdir, encoder, translator)
            out_dir = os.path.join(tmpdir, "out")
            resume_dir = os.path.join(tmpdir, "resume")

            # Phase 1: run 2 steps, save rolling ckpt at step 2, simulate preemption at step 3
            orig_compute_loss = v4_eval.AnchorLockingBrocaFlowV4.compute_loss
            crash_counter = {"n": 0}

            def _crash_on_step3(self_m, *args, **kwargs):
                crash_counter["n"] += 1
                if crash_counter["n"] >= 3:
                    raise RuntimeError("simulated preemption at step 3")
                return orig_compute_loss(self_m, *args, **kwargs)

            with mock.patch.object(v4_eval.AnchorLockingBrocaFlowV4, "compute_loss", _crash_on_step3):
                with self.assertRaisesRegex(RuntimeError, "simulated preemption at step 3"):
                    v4_eval.main([
                        "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                        "--arm", "v4_k4_anchor_clean", "--steps", "4", "--save_every", "2",
                        "--batch_size", "4", "--d_flow", "64", "--n_layers", "2", "--n_heads", "4",
                        "--num_sem_slots", "4", "--slot_bottleneck_dim", "32",
                        "--num_rounds", "2", "--ode_steps_per_round", "2",
                        "--max_train_samples", "16", "--max_val_samples", "8",
                        "--out_dir", out_dir, "--resume_dir", resume_dir, "--device", "cpu",
                    ])

            resume_ckpt_path = os.path.join(resume_dir, "resume_v4_k4_anchor_clean.pt")
            self.assertTrue(os.path.isfile(resume_ckpt_path))
            saved_ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(saved_ckpt["step"], 2)
            self.assertEqual(saved_ckpt["steps"], 4)

            # Phase 2: resume from step 2 -> runs only steps 3..4 without re-running steps 1..2
            resumed_calls = {"n": 0}

            def _count_resumed(self_m, *args, **kwargs):
                resumed_calls["n"] += 1
                return orig_compute_loss(self_m, *args, **kwargs)

            with mock.patch.object(v4_eval.AnchorLockingBrocaFlowV4, "compute_loss", _count_resumed):
                rep_resumed = v4_eval.main([
                    "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                    "--arm", "v4_k4_anchor_clean", "--steps", "4", "--save_every", "2",
                    "--batch_size", "4", "--d_flow", "64", "--n_layers", "2", "--n_heads", "4",
                    "--num_sem_slots", "4", "--slot_bottleneck_dim", "32",
                    "--num_rounds", "2", "--ode_steps_per_round", "2",
                    "--max_train_samples", "16", "--max_val_samples", "8",
                    "--out_dir", out_dir, "--resume_dir", resume_dir, "--device", "cpu",
                ])

            self.assertEqual(resumed_calls["n"], 2)
            self.assertEqual(rep_resumed["arms"]["v4_k4_anchor_clean"]["train"]["history"][-1]["step"], 4.0)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "arm_done_v4_k4_anchor_clean.json")))
            self.assertFalse(os.path.isfile(resume_ckpt_path))

            # Phase 3: multi-arm recovery skips completed clean arm and trains only cavity arm (4 steps)
            multi_calls = {"n": 0}

            def _count_multi(self_m, *args, **kwargs):
                multi_calls["n"] += 1
                return orig_compute_loss(self_m, *args, **kwargs)

            with mock.patch.object(v4_eval.AnchorLockingBrocaFlowV4, "compute_loss", _count_multi):
                rep_all = v4_eval.main([
                    "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                    "--arm", "all", "--steps", "4", "--save_every", "2",
                    "--batch_size", "4", "--d_flow", "64", "--n_layers", "2", "--n_heads", "4",
                    "--num_sem_slots", "4", "--slot_bottleneck_dim", "32",
                    "--num_rounds", "2", "--ode_steps_per_round", "2",
                    "--max_train_samples", "16", "--max_val_samples", "8",
                    "--out_dir", out_dir, "--resume_dir", resume_dir, "--device", "cpu",
                ])

            self.assertEqual(multi_calls["n"], 4)
            self.assertIn("v4_k4_anchor_clean", rep_all["arms"])
            self.assertIn("v4_k4_anchor_cavity", rep_all["arms"])


if __name__ == "__main__":
    unittest.main()
