#!/usr/bin/env python3
"""Offline CPU unit & integration tests for Phase 4 v4.3 Two-Arm 50k Verifier (#097)."""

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

import evals.verify_phase4_v43_50k as v43_eval
from tests.test_verify_phase4_v4_anchor_50k import (
    _make_tiny_encoder_and_translator,
    _write_mini_fixture,
)
from training.core.char_tokenizer import CharTokenizer


class TestVerifyPhase4V4350k(unittest.TestCase):
    def test_arm_specs_and_cli_flags_match_vm_runner(self) -> None:
        self.assertEqual(set(v43_eval.ARM_SPECS.keys()), {"v43_32d_revisable", "v43_simplex_flow"})
        for arm_name, spec in v43_eval.ARM_SPECS.items():
            self.assertEqual(spec["target_chunk_chars"], 10, arm_name)
            self.assertEqual(spec["max_chunk_chars"], 12, arm_name)
            self.assertEqual(spec["max_canvas_len"], 16, arm_name)
            self.assertEqual(spec["canvas_margin"], 4, arm_name)
        self.assertEqual(v43_eval.ARM_SPECS["v43_32d_revisable"]["model_kind"], "revisable_32d")
        self.assertAlmostEqual(v43_eval.ARM_SPECS["v43_32d_revisable"]["warm_start_t"], 0.50)
        self.assertEqual(v43_eval.ARM_SPECS["v43_simplex_flow"]["model_kind"], "simplex_flow")
        self.assertAlmostEqual(v43_eval.ARM_SPECS["v43_simplex_flow"]["warm_start_t"], 0.35)

        parser = v43_eval.build_arg_parser()
        args = parser.parse_args(["--p1_ckpt", "/tmp/p1.pt", "--translator_ckpt", "/tmp/tr.pt"])
        self.assertEqual(args.p1_ckpt, "/tmp/p1.pt")
        self.assertEqual(args.translator_ckpt, "/tmp/tr.pt")
        self.assertIsNone(args.corpus_path)
        self.assertEqual(args.arm, "all")
        self.assertEqual(args.steps, 10000)
        self.assertEqual(args.batch_size, 128)
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertEqual(args.d_flow, 512)
        self.assertEqual(args.n_layers, 6)
        self.assertEqual(args.n_heads, 8)
        self.assertAlmostEqual(args.cavity_aug_prob, 0.15)
        self.assertAlmostEqual(args.stutter_weight, 15.0)
        self.assertAlmostEqual(args.locked_corrupt_prob, 0.12)
        self.assertEqual(args.num_rounds, 4)
        self.assertEqual(args.ode_steps_per_round, 6)
        self.assertEqual(args.max_target_len, 88)
        self.assertEqual(args.max_ctx_len, 96)
        self.assertEqual(args.max_active_len, 192)
        self.assertEqual(args.max_train_samples, 50000)
        self.assertEqual(args.max_val_samples, 1000)
        self.assertEqual(args.save_every, 3000)
        self.assertEqual(args.resume_dir, "")
        self.assertFalse(args.save_ckpt)
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.seed, 42)

        for arm_choice in ("v43_32d_revisable", "v43_simplex_flow"):
            parsed = parser.parse_args([
                "--p1_ckpt", "/tmp/p1.pt", "--translator_ckpt", "/tmp/tr.pt",
                "--corpus_path", "/tmp/c.jsonl", "--arm", arm_choice,
                "--out_dir", "/tmp/out", "--resume_dir", "/tmp/res", "--save_ckpt",
            ])
            self.assertEqual(parsed.arm, arm_choice)
            self.assertTrue(parsed.save_ckpt)
            self.assertEqual(parsed.resume_dir, "/tmp/res")

    def test_train_eval_and_resume_both_arms_cpu(self) -> None:
        v43_eval.set_seed(43)
        tokenizer = CharTokenizer()
        pad_id = int(tokenizer.pad_token_id)
        encoder, translator = _make_tiny_encoder_and_translator(tokenizer)
        device = torch.device("cpu")
        p1_bundle = {
            "encoder": encoder,
            "proto_unit": torch.nn.functional.normalize(torch.randn(encoder.vocab_size, encoder.d_sub), dim=-1),
            "tok_emb_unit": torch.nn.functional.normalize(torch.randn(encoder.vocab_size, encoder.d_model), dim=-1),
        }

        recs = [
            {"ctx_text": "介绍GPT-4：", "target_text": "GPT-4分析100℃传感器日志并生成排查步骤。"},
            {"ctx_text": "说明热力学：", "target_text": "永动机违背热力学第一定律，不能凭空做功。"},
            {"ctx_text": "解释量子：", "target_text": "量子纠缠允许远距粒子共享联合状态。"},
            {"ctx_text": "描述算法：", "target_text": "快速排序在平均情况下复杂度为线性对数。"},
        ]
        train_full = v43_eval.build_full_sentence_cache(recs, encoder, tokenizer, 88, 96, 4, device)
        val_full = v43_eval.build_full_sentence_cache(recs[:3], encoder, tokenizer, 88, 96, 4, device)
        train_beats = v43_eval.build_pure_zgod_chunk_cache(
            train_full, encoder, tokenizer, target_chunk_chars=10, max_chunk_chars=12,
            max_ctx_len=96, max_active_len=192, batch_size=4, device=device,
        )
        self.assertFalse(train_beats["uses_h_perp_slots"])
        self.assertNotIn("chunk_sem_slots", train_beats)

        shared_z = torch.cat([train_full["target_z_god"], train_beats["chunk_z_god"]], dim=0)
        stats = v43_eval.compute_whitening_stats(shared_z, train_beats["chunk_h_sub"], train_beats["chunk_len"])
        char_proto_phys = v43_eval.compute_char_prototypes_32d(
            train_beats["chunk_ids"], train_beats["chunk_h_sub"], train_beats["chunk_len"],
            encoder.vocab_size, encoder=encoder, pad_id=pad_id, device=device,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            resume_dir = os.path.join(tmpdir, "resume")
            for arm_name, spec in v43_eval.ARM_SPECS.items():
                model, len_pred = v43_eval.build_v43_arm_models(
                    spec, encoder, p1_bundle, stats, char_proto_phys, pad_id,
                    d_flow=64, n_layers=2, n_heads=4, device=device,
                )
                self.assertEqual(model.num_sem_slots, 0)
                if arm_name == "v43_32d_revisable":
                    self.assertGreater(float(model.char_proto_wht.abs().sum().item()), 0.0)

                tr2 = v43_eval.train_v43_arm(
                    arm_name, model, len_pred, translator, encoder, train_beats, stats,
                    steps=2, batch_size=4, lr=3e-4, pad_id=pad_id,
                    max_canvas_len=spec["max_canvas_len"], canvas_margin=spec["canvas_margin"],
                    cavity_aug_prob=0.15, stutter_weight=15.0, locked_corrupt_prob=0.12,
                    device=device, save_every=2, resume_dir=resume_dir,
                )
                self.assertEqual(tr2["history"][-1]["step"], 2.0)
                resume_ckpt = os.path.join(resume_dir, f"resume_{arm_name}.pt")
                self.assertTrue(os.path.isfile(resume_ckpt))
                self.assertFalse(os.path.exists(f"{resume_ckpt}.tmp"))
                ckpt_obj = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
                self.assertEqual(ckpt_obj["step"], 2)
                for req_k in ("model_state_dict", "length_predictor_state_dict", "optimizer_state_dict", "history", "elapsed_s", "rng_state"):
                    self.assertIn(req_k, ckpt_obj)

                model2, len_pred2 = v43_eval.build_v43_arm_models(
                    spec, encoder, p1_bundle, stats, char_proto_phys, pad_id,
                    d_flow=64, n_layers=2, n_heads=4, device=device,
                )
                orig_loss = type(model2).compute_loss
                resumed_calls = {"n": 0}

                def _count_loss(self_m, *a, _orig=orig_loss, _c=resumed_calls, **kw):
                    _c["n"] += 1
                    return _orig(self_m, *a, **kw)

                with mock.patch.object(type(model2), "compute_loss", _count_loss):
                    tr4 = v43_eval.train_v43_arm(
                        arm_name, model2, len_pred2, translator, encoder, train_beats, stats,
                        steps=4, batch_size=4, lr=3e-4, pad_id=pad_id,
                        max_canvas_len=spec["max_canvas_len"], canvas_margin=spec["canvas_margin"],
                        cavity_aug_prob=0.15, stutter_weight=15.0, locked_corrupt_prob=0.12,
                        device=device, save_every=2, resume_dir=resume_dir,
                    )
                self.assertEqual(resumed_calls["n"], 2)
                self.assertEqual(tr4["history"][-1]["step"], 4.0)

                ev_rev = v43_eval.evaluate_v43_multibeat(
                    model2, len_pred2, translator, encoder, tokenizer, val_full, stats,
                    spec["target_chunk_chars"], spec["max_chunk_chars"], spec["max_canvas_len"], spec["canvas_margin"],
                    88, 96, 192, 4, num_rounds=2, ode_steps_per_round=2, warm_start_t=spec["warm_start_t"],
                    device=device, revision_enabled=True, seed=42,
                )
                ev_norev = v43_eval.evaluate_v43_multibeat(
                    model2, len_pred2, translator, encoder, tokenizer, val_full, stats,
                    spec["target_chunk_chars"], spec["max_chunk_chars"], spec["max_canvas_len"], spec["canvas_margin"],
                    88, 96, 192, 4, num_rounds=2, ode_steps_per_round=2, warm_start_t=spec["warm_start_t"],
                    device=device, revision_enabled=False, seed=42,
                )
                self.assertIn("mean_revisions_per_beat", ev_rev)
                self.assertIn("mean_p_copy", ev_rev)
                self.assertGreaterEqual(ev_rev["mean_revisions_per_beat"], 0.0)
                self.assertAlmostEqual(ev_norev["mean_revisions_per_beat"], 0.0)

            p1_path, tr_path, corpus_path = _write_mini_fixture(tmpdir, encoder, translator)
            out_dir = os.path.join(tmpdir, "out_e2e")
            rep = v43_eval.main([
                "--p1_ckpt", p1_path, "--translator_ckpt", tr_path, "--corpus_path", corpus_path,
                "--arm", "all", "--steps", "2", "--batch_size", "4", "--d_flow", "64",
                "--n_layers", "2", "--n_heads", "4", "--num_rounds", "2", "--ode_steps_per_round", "2",
                "--max_train_samples", "12", "--max_val_samples", "6",
                "--out_dir", out_dir, "--save_ckpt", "--device", "cpu",
            ])
            self.assertFalse(rep["uses_h_perp_slots"])
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "phase4_v43_ab_report.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "phase4_v43_ab_report.md")))
            for arm_name in ("v43_32d_revisable", "v43_simplex_flow"):
                self.assertIn(arm_name, rep["arms"])
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f"phase4_v43_{arm_name}.pt")))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f"arm_done_{arm_name}.json")))
                ad = rep["arms"][arm_name]
                self.assertFalse(ad["uses_h_perp_slots"])
                for k in ("val_pred", "val_norev", "val_1round", "val_oracle", "val_chunk_only", "train_200", "role_swap", "cavity_sweep", "scorecard"):
                    self.assertIsNotNone(ad.get(k))
                self.assertIn("mean_revisions_per_beat", ad["val_pred"])

    def test_markdown_report_contains_096_refs_and_revision_telemetry(self) -> None:
        def _fake_metric(acc: float, rev: float, p_copy: float) -> dict:
            return {
                "char_acc": acc, "short_acc": acc + 0.05, "long_acc": acc - 0.10,
                "long_bigram_f1": 0.410, "bigram_f1": 0.505, "unigram_bag_f1": 0.720,
                "order_retention": 0.712, "rt_zgod_cos_raw": 0.861, "rt_zgod_cos_wht": 0.790,
                "sem_r1": 0.910, "sem_r5": 0.975, "sem_mrr": 0.935,
                "entity_recall": 0.420, "entity_recall_macro": 0.450,
                "n_entities_hit": 21, "n_entities_total": 50, "n_items_with_entities": 18,
                "non_stutter": 0.992, "len_mae": 1.15, "mean_beats": 4.20,
                "mean_revisions_per_beat": rev, "mean_p_copy": p_copy,
            }

        def _fake_arm(acc: float, rev: float, p_copy: float, ws_t: float) -> dict:
            vp = _fake_metric(acc, rev, p_copy)
            rs = {"pair_order_acc": 0.8, "sent_order_acc": 0.9, "sem_disc_acc": 0.9, "sem_disc_margin": 0.1234, "char_acc": acc, "bigram_f1": 0.5, "mean_revisions_per_beat": rev}
            return {
                "uses_h_perp_slots": False, "warm_start_t": ws_t,
                "val_pred": vp, "val_norev": _fake_metric(acc - 0.03, 0.0, p_copy),
                "val_1round": _fake_metric(acc - 0.06, 0.0, p_copy),
                "val_oracle": _fake_metric(acc + 0.07, rev, p_copy),
                "val_chunk_only": _fake_metric(acc - 0.02, rev, p_copy),
                "train_200": _fake_metric(acc + 0.12, rev, p_copy),
                "scorecard": v43_eval.evaluate_v4_scorecard(vp, rs),
                "role_swap": rs,
                "cavity_sweep": [{"alpha": 0.85, "char_acc": acc - 0.04, "bigram_f1": 0.402, "order_retention": 0.68, "rt_zgod_cos_raw": 0.81, "sem_r1": 0.84, "entity_recall": 0.36, "non_stutter": 0.99, "mean_revisions_per_beat": rev}],
            }

        report = {
            "arms": {
                "v43_32d_revisable": _fake_arm(0.455, 1.35, 0.215, 0.50),
                "v43_simplex_flow": _fake_arm(0.492, 0.88, 0.342, 0.35),
            }
        }
        val_cache = {
            "recs": [{"target_text": f"测试示例句子编号{i}号。", "ctx_text": "上下文："} for i in range(12)],
            "target_texts": [f"测试示例句子编号{i}号。" for i in range(12)],
            "target_len": torch.tensor([11] * 12, dtype=torch.long),
        }
        val_gens = {
            "v43_32d_revisable": [f"32D预测{i}" for i in range(12)],
            "v43_simplex_flow": [f"Simplex预测{i}" for i in range(12)],
        }
        md = v43_eval.format_markdown_report_v43(report, val_cache, val_gens)
        for marker in (
            "#093 cplus_bidir_clean", "33.8%", "0.748/0.635", "98.8%",
            "#094 clean (h_perp ref)", "57.2%", "95.4%", "50.0%", "0.404",
            "#096 pure_zgod_24 (4-rd)", "31.8%", "82.6%", "99.1%",
            "#096 pure_zgod_12 (4-rd)", "38.0%", "47.3%", "87.1%", "25.2%", "0.333", "99.0%",
            "Rev/Beat", "v43_32d_revisable", "v43_simplex_flow",
            "val_norev", "val_1round", "1.35", "0.88", "0.342",
            "## Side-by-Side Unseen Val Examples (12)", "32D预测0", "Simplex预测0",
        ):
            self.assertIn(marker, md, f"Missing marker: {marker}")


if __name__ == "__main__":
    unittest.main()
