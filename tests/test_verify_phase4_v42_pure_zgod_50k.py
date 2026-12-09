#!/usr/bin/env python3
"""Offline CPU integration tests for Phase 4 v4.2 Pure z_god Two-Arm 50k Verifier (#096)."""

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

import evals.verify_phase4_v42_pure_zgod_50k as v42_eval
from tests.test_verify_phase4_v4_anchor_50k import (
    _make_tiny_encoder_and_translator,
    _write_mini_fixture,
)
from training.core.char_tokenizer import CharTokenizer


class TestVerifyPhase4V42PureZgod50k(unittest.TestCase):
    def test_cli_flags_and_pure_zgod_cache(self) -> None:
        args = v42_eval.build_arg_parser().parse_args(
            ["--p1_ckpt", "/tmp/p1.pt", "--translator_ckpt", "/tmp/tr.pt"]
        )
        self.assertEqual(args.arm, "all")
        self.assertEqual(args.steps, 10000)
        self.assertEqual(args.batch_size, 128)
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertAlmostEqual(args.cavity_aug_prob, 0.15)
        self.assertAlmostEqual(args.stutter_weight, 15.0)
        self.assertEqual(args.num_rounds, 4)
        self.assertEqual(args.ode_steps_per_round, 4)
        self.assertEqual(args.max_active_len, 192)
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

        v42_eval.set_seed(7)
        tokenizer = CharTokenizer()
        encoder, _ = _make_tiny_encoder_and_translator(tokenizer)
        device = torch.device("cpu")
        recs = [
            {"ctx_text": "介绍GPT-4：", "target_text": "GPT-4可以分析100℃高温传感器的实时日志数据，并在系统出现异常时自动生成清晰的告警与排查步骤。"},
            {"ctx_text": "说明热力学：", "target_text": "永动机违背了热力学第一定律，不能凭空做功。"},
        ]
        full_cache = v42_eval.build_full_sentence_cache(recs, encoder, tokenizer, 88, 96, 4, device)
        c24 = v42_eval.build_pure_zgod_chunk_cache(full_cache, encoder, tokenizer, 20, 24, 96, 192, 4, device)
        c12 = v42_eval.build_pure_zgod_chunk_cache(full_cache, encoder, tokenizer, 10, 12, 96, 192, 4, device)
        self.assertFalse(c24["uses_h_perp_slots"])
        self.assertFalse(c12["uses_h_perp_slots"])
        self.assertNotIn("chunk_sem_slots", c24)
        self.assertNotIn("chunk_sem_slots", c12)
        self.assertGreater(c12["mean_beats"], c24["mean_beats"])

    def test_end_to_end_mini_pipeline_both_arms(self) -> None:
        v42_eval.set_seed(123)
        tokenizer = CharTokenizer()
        encoder, translator = _make_tiny_encoder_and_translator(tokenizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path, tr_path, corpus_path = _write_mini_fixture(tmpdir, encoder, translator)
            out_dir = os.path.join(tmpdir, "out")

            report = v42_eval.main([
                "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                "--arm", "all", "--steps", "3", "--batch_size", "4", "--d_flow", "64",
                "--n_layers", "2", "--n_heads", "4", "--num_rounds", "2", "--ode_steps_per_round", "2",
                "--max_train_samples", "16", "--max_val_samples", "8",
                "--out_dir", out_dir, "--save_ckpt", "--device", "cpu",
            ])
            json_path = os.path.join(out_dir, "phase4_v42_pure_zgod_report.json")
            md_path = os.path.join(out_dir, "phase4_v42_pure_zgod_report.md")
            self.assertTrue(os.path.isfile(json_path) and os.path.isfile(md_path))
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            self.assertFalse(loaded["uses_h_perp_slots"])
            for arm_name in ("pure_zgod_24", "pure_zgod_12"):
                self.assertIn(arm_name, report["arms"])
                ad = loaded["arms"][arm_name]
                self.assertFalse(ad["uses_h_perp_slots"])
                for key in ("val_pred", "val_1round", "val_oracle", "val_chunk_only", "train_200", "role_swap", "cavity_sweep", "scorecard"):
                    self.assertIsNotNone(ad.get(key))
                self.assertEqual(len(ad["cavity_sweep"]), 4)
                ckpt_file = os.path.join(out_dir, f"phase4_v42_{arm_name}.pt")
                self.assertTrue(os.path.isfile(ckpt_file))
                ckpt_obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                self.assertFalse(ckpt_obj["uses_h_perp_slots"])
                self.assertEqual(ckpt_obj["config"]["num_sem_slots"], 0)

            mb_24 = loaded["arms"]["pure_zgod_24"]["val_pred"]["mean_beats"]
            mb_12 = loaded["arms"]["pure_zgod_12"]["val_pred"]["mean_beats"]
            self.assertGreater(mb_12, mb_24)
            for marker in (
                "# Phase 4 v4.2 Pure z_god Two-Arm 50k Report (#096)",
                "MeanBeats", "#093 cplus_bidir_clean", "33.8%", "0.314",
                "#094", "57.2%", "#095", "49.7%", "#096 pure_zgod_24", "#096 pure_zgod_12",
            ):
                self.assertIn(marker, md_text)

    def test_rolling_checkpoint_save_and_resume(self) -> None:
        v42_eval.set_seed(99)
        tokenizer = CharTokenizer()
        encoder, translator = _make_tiny_encoder_and_translator(tokenizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path, tr_path, corpus_path = _write_mini_fixture(tmpdir, encoder, translator)
            out_dir = os.path.join(tmpdir, "out")
            resume_dir = os.path.join(tmpdir, "resume")

            orig_compute_loss = v42_eval.AnchorLockingBrocaFlowV4.compute_loss
            crash_counter = {"n": 0}

            def _crash_on_step3(self_m, *args, **kwargs):
                crash_counter["n"] += 1
                if crash_counter["n"] >= 3:
                    raise RuntimeError("simulated preemption at step 3")
                return orig_compute_loss(self_m, *args, **kwargs)

            with mock.patch.object(v42_eval.AnchorLockingBrocaFlowV4, "compute_loss", _crash_on_step3):
                with self.assertRaisesRegex(RuntimeError, "simulated preemption at step 3"):
                    v42_eval.main([
                        "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                        "--arm", "pure_zgod_24", "--steps", "4", "--save_every", "2",
                        "--batch_size", "4", "--d_flow", "64", "--n_layers", "2", "--n_heads", "4",
                        "--num_rounds", "2", "--ode_steps_per_round", "2",
                        "--max_train_samples", "16", "--max_val_samples", "8",
                        "--out_dir", out_dir, "--resume_dir", resume_dir, "--device", "cpu",
                    ])

            resume_ckpt_path = os.path.join(resume_dir, "resume_pure_zgod_24.pt")
            self.assertTrue(os.path.isfile(resume_ckpt_path))
            saved_ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(saved_ckpt["step"], 2)
            self.assertEqual(saved_ckpt["steps"], 4)

            resumed_calls = {"n": 0}

            def _count_resumed(self_m, *args, **kwargs):
                resumed_calls["n"] += 1
                return orig_compute_loss(self_m, *args, **kwargs)

            with mock.patch.object(v42_eval.AnchorLockingBrocaFlowV4, "compute_loss", _count_resumed):
                rep_resumed = v42_eval.main([
                    "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                    "--arm", "pure_zgod_24", "--steps", "4", "--save_every", "2",
                    "--batch_size", "4", "--d_flow", "64", "--n_layers", "2", "--n_heads", "4",
                    "--num_rounds", "2", "--ode_steps_per_round", "2",
                    "--max_train_samples", "16", "--max_val_samples", "8",
                    "--out_dir", out_dir, "--resume_dir", resume_dir, "--device", "cpu",
                ])

            self.assertEqual(resumed_calls["n"], 2)
            self.assertEqual(rep_resumed["arms"]["pure_zgod_24"]["train"]["history"][-1]["step"], 4.0)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "arm_done_pure_zgod_24.json")))
            self.assertFalse(os.path.isfile(resume_ckpt_path))

            multi_calls = {"n": 0}

            def _count_multi(self_m, *args, **kwargs):
                multi_calls["n"] += 1
                return orig_compute_loss(self_m, *args, **kwargs)

            with mock.patch.object(v42_eval.AnchorLockingBrocaFlowV4, "compute_loss", _count_multi):
                rep_all = v42_eval.main([
                    "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                    "--arm", "all", "--steps", "4", "--save_every", "2",
                    "--batch_size", "4", "--d_flow", "64", "--n_layers", "2", "--n_heads", "4",
                    "--num_rounds", "2", "--ode_steps_per_round", "2",
                    "--max_train_samples", "16", "--max_val_samples", "8",
                    "--out_dir", out_dir, "--resume_dir", resume_dir, "--device", "cpu",
                ])

            self.assertEqual(multi_calls["n"], 4)
            self.assertIn("pure_zgod_24", rep_all["arms"])
            self.assertIn("pure_zgod_12", rep_all["arms"])


if __name__ == "__main__":
    unittest.main()
