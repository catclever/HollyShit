#!/usr/bin/env python3
"""Offline CPU unit & integration tests for Phase 4 v4.3-1.6M Production Trainer (#098)."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file as load_safetensors_file

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evals.verify_phase4_v4_anchor_50k import pack_real_active_ctx_ids
import training.train_phase4_v43_simplex_1p6m_cuda as trainer
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import split_into_micro_chunks_by_tokens
from training.core.char_tokenizer import CharTokenizer


def _make_tiny_p1_encoder(tokenizer: CharTokenizer) -> HolographicCharEncoderV3CUDA:
    return HolographicCharEncoderV3CUDA(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=256,
        z_dim=64,
        d_sub=32,
        pad_token_id=tokenizer.pad_token_id,
        num_slots=8,
        slot_code_dim=16,
        num_pos_freqs=4,
        slot_attn_heads=2,
    ).eval()


def _write_synthetic_corpus_and_parquet(
    tmpdir: str,
    encoder: HolographicCharEncoderV3CUDA,
) -> tuple[str, str, str, list[str]]:
    p1_path = os.path.join(tmpdir, "tiny_p1.pt")
    corpus_path = os.path.join(tmpdir, "val_corpus.jsonl")
    parquet_path = os.path.join(tmpdir, "omni_tiny.parquet")

    torch.save(
        {"config": encoder.get_config(), "student_state": encoder.state_dict(), "global_step": 10},
        p1_path,
    )

    train_samples = [
        ("请说明热力学：", "热力学第一定律说明能量既不会凭空产生也不会凭空消失。"),
        ("解释排序算法：", "快速排序在平均情况下时间复杂度为O(n log n)，工程效率极高。"),
        ("介绍神经网络：", "注意力机制允许模型在长上下文中直接建立跨位置信息路由。"),
        ("Python语法：", "在Python3.11中def f(x): return x * 2可以直接求倍值。"),
    ]
    val_samples = [
        ("评估量子通信：", "量子纠缠验证了非局域相关性，推动高精度传感落地。"),
        ("评估GPT-4日志：", "GPT-4分析100℃传感器告警日志并自动给出排查步骤。"),
        ("评估代码能力：", "使用def add(a, b): return a + b实现两个整数相加。"),
        ("评估中文长句：", "分布式系统在节点发生网络分区时需要在一致性与可用性之间做权衡。"),
    ]
    with open(corpus_path, "w", encoding="utf-8") as f:
        for i, (ctx, tgt) in enumerate(train_samples):
            f.write(json.dumps({
                "split": "train", "ctx_text": ctx, "target_text": tgt,
                "domain": "code" if "Python" in tgt else "general", "category": "general", "doc_id": f"tr_{i}",
            }, ensure_ascii=False) + "\n")
        for i, (ctx, tgt) in enumerate(val_samples):
            f.write(json.dumps({
                "split": "val", "ctx_text": ctx, "target_text": tgt,
                "domain": "code" if "def add" in tgt else "general", "category": "general", "doc_id": f"va_{i}",
            }, ensure_ascii=False) + "\n")

    val_targets = [t for _, t in val_samples]
    omni_rows = [
        "太短",  # len < 4 -> filtered
        val_targets[0],  # exact Val duplicate -> dedup_removed
        f"  {val_targets[1]}  ",  # stripped Val duplicate -> dedup_removed
        "第一段中文语料：用于验证在线采样器的上下文拼接与分块能力。",
        "第二段包含代码与符号：for i in range(10): print(i, '🚀𠮷OK！')",
        "第三段历史背景：工业革命极大地推动了蒸汽机与铁路网络的普及。",
        "第四段科学常识：光在真空中的传播速度约为每秒三十万公里。",
        "超" * 120,  # len > 88 -> filtered
    ]
    pq.write_table(pa.table({"chunks": pa.array(omni_rows, type=pa.string())}), parquet_path)
    return p1_path, corpus_path, parquet_path, val_targets


class TestTrainPhase4V43Simplex1p6m(unittest.TestCase):
    def test_cli_flags_match_vm_runner(self) -> None:
        parser = trainer.build_arg_parser()
        args = parser.parse_args(["--p1_ckpt", "/tmp/p1_v3"])
        self.assertEqual(args.p1_ckpt, "/tmp/p1_v3")
        self.assertIsNone(args.omni_jsonl_path)
        self.assertIsNone(args.parquet_path)
        self.assertIsNone(args.val_corpus_path)
        self.assertAlmostEqual(args.mix_50k_prob, 0.20)
        self.assertEqual(args.steps, 100000)
        self.assertEqual(args.batch_size, 256)
        self.assertEqual(args.grad_accum, 1)
        self.assertAlmostEqual(args.lr, 2.5e-4)
        self.assertAlmostEqual(args.min_lr, 1.5e-5)
        self.assertEqual(args.warmup_steps, 2500)
        self.assertEqual(args.n_layers, 8)
        self.assertEqual(args.d_flow, 512)
        self.assertEqual(args.n_heads, 8)
        self.assertTrue(args.stabilize_bf16)
        self.assertEqual(args.target_chunk_tokens, 10)
        self.assertEqual(args.max_chunk_tokens, 12)
        self.assertEqual(args.max_canvas_len, 16)
        self.assertEqual(args.canvas_margin, 4)
        self.assertEqual(args.max_target_len, 88)
        self.assertEqual(args.max_ctx_len, 96)
        self.assertEqual(args.max_active_len, 192)
        self.assertAlmostEqual(args.cavity_aug_prob, 0.15)
        self.assertAlmostEqual(args.stutter_weight, 15.0)
        self.assertAlmostEqual(args.locked_corrupt_prob, 0.12)
        self.assertAlmostEqual(args.l_ref_jitter_prob, 0.10)
        self.assertEqual(args.num_rounds, 4)
        self.assertEqual(args.ode_steps_per_round, 6)
        self.assertAlmostEqual(args.warm_start_t, 0.35)
        self.assertEqual(args.k_rerank, 4)
        self.assertEqual(args.save_every, 3000)
        self.assertEqual(args.first_eval_step, 10000)
        self.assertEqual(args.eval_every, 25000)
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.max_train_rows, 0)
        self.assertEqual(args.stats_samples, 32768)

        full = parser.parse_args([
            "--p1_ckpt", "/a/p1", "--omni_jsonl_path", "/a/omni.jsonl",
            "--parquet_path", "/a/omni.parquet", "--mix_50k_prob", "0.15",
            "--val_corpus_path", "/a/val.jsonl", "--steps", "50000", "--batch_size", "128",
            "--grad_accum", "2", "--lr", "3e-4", "--min_lr", "1e-5", "--warmup_steps", "1000",
            "--n_layers", "6", "--d_flow", "384", "--n_heads", "6", "--no_stabilize_bf16",
            "--target_chunk_tokens", "8", "--max_chunk_tokens", "12",
            "--max_canvas_len", "16", "--canvas_margin", "4",
            "--max_target_len", "88", "--max_ctx_len", "96", "--max_active_len", "192",
            "--cavity_aug_prob", "0.2", "--stutter_weight", "10.0",
            "--locked_corrupt_prob", "0.1", "--l_ref_jitter_prob", "0.2",
            "--num_rounds", "4", "--ode_steps_per_round", "6", "--warm_start_t", "0.4",
            "--k_rerank", "4", "--save_every", "1500", "--first_eval_step", "5000",
            "--eval_every", "10000", "--out_dir", "/tmp/out_1p6m", "--device", "cpu",
            "--seed", "7", "--max_train_rows", "500", "--stats_samples", "1024",
        ])
        self.assertEqual(full.omni_jsonl_path, "/a/omni.jsonl")
        self.assertAlmostEqual(full.mix_50k_prob, 0.15)
        self.assertFalse(full.stabilize_bf16)
        self.assertEqual(full.first_eval_step, 5000)
        self.assertEqual(full.grad_accum, 2)
        self.assertEqual(full.out_dir, "/tmp/out_1p6m")
        self.assertEqual(full.max_train_rows, 500)
        self.assertEqual(full.stats_samples, 1024)

        # Verify warmup-cosine LR endpoints
        self.assertAlmostEqual(trainer._warmup_cosine_lr(0, 100, 4e-4, 2e-5, 10), 4e-5)
        self.assertAlmostEqual(trainer._warmup_cosine_lr(9, 100, 4e-4, 2e-5, 10), 4e-4)
        self.assertAlmostEqual(trainer._warmup_cosine_lr(10, 100, 4e-4, 2e-5, 10), 4e-4)
        self.assertAlmostEqual(trainer._warmup_cosine_lr(100, 100, 4e-4, 2e-5, 10), 2e-5)

    def test_omni_sampler_deduplicates_val_and_token_chunks_losslessly(self) -> None:
        tokenizer = CharTokenizer()
        encoder = _make_tiny_p1_encoder(tokenizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            _, corpus_path, parquet_path, val_targets = _write_synthetic_corpus_and_parquet(tmpdir, encoder)
            sampler = trainer.OmniOnlineBeatSampler(
                tokenizer=tokenizer,
                parquet_path=parquet_path,
                val_corpus_path=corpus_path,
                target_chunk_tokens=10,
                max_chunk_tokens=12,
                max_target_len=88,
                max_ctx_len=96,
                max_active_len=192,
                seed=42,
            )
            self.assertEqual(sampler.parquet_col, "chunks")
            self.assertEqual(sampler.dedup_removed_parquet, 2)
            self.assertGreaterEqual(sampler.dedup_removed, 2)
            self.assertEqual(len(sampler.valid_omni_indices), 4)

            val_set = {t.strip() for t in val_targets}
            for idx in sampler.valid_omni_indices:
                txt = sampler.omni_texts[idx]
                self.assertGreaterEqual(len(txt), 4)
                self.assertLessEqual(len(txt), 88)
                self.assertNotIn(txt.strip(), val_set)
            for _, t_txt in sampler.train_50k_pairs:
                self.assertNotIn(t_txt.strip(), val_set)

            batch = sampler.sample_batch(batch_size=8, rng=random.Random(123))
            self.assertEqual(tuple(batch["tgt_ids"].shape), (8, 12))
            self.assertEqual(tuple(batch["tgt_len"].shape), (8,))
            self.assertEqual(tuple(batch["parent_ids"].shape), (8, 88))
            self.assertEqual(tuple(batch["prefix_ids"].shape), (8, 96))
            self.assertEqual(tuple(batch["active_ids"].shape), (8, 192))
            self.assertEqual(tuple(batch["beat_idx"].shape), (8,))
            self.assertTrue(bool((batch["tgt_len"] >= 1).all() and (batch["tgt_len"] <= 12).all()))

            for tgt_txt, ck_txt in zip(batch["target_texts"], batch["chunk_texts"]):
                self.assertNotIn(tgt_txt.strip(), val_set)
                cks = split_into_micro_chunks_by_tokens(tgt_txt, tokenizer, 10, 12)
                self.assertEqual("".join(cks), tgt_txt)
                self.assertIn(ck_txt, cks)
                ck_toks = tokenizer.encode(ck_txt, add_special_tokens=False)
                self.assertLessEqual(len(ck_toks), 12)

            # Also verify max_train_rows cap
            capped = trainer.OmniOnlineBeatSampler(
                tokenizer=tokenizer, parquet_path=parquet_path, val_corpus_path=corpus_path,
                max_train_rows=4, seed=42,
            )
            self.assertEqual(len(capped.omni_texts), 4)
            self.assertEqual(len(capped.valid_omni_indices), 1)


    def test_train_resume_mid_eval_and_safetensors_export_cpu(self) -> None:
        trainer.set_seed(98)
        tokenizer = CharTokenizer()
        encoder = _make_tiny_p1_encoder(tokenizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path, corpus_path, parquet_path, _ = _write_synthetic_corpus_and_parquet(tmpdir, encoder)
            out_dir = os.path.join(tmpdir, "out_1p6m")

            common_cli = [
                "--p1_ckpt", p1_path,
                "--parquet_path", parquet_path,
                "--val_corpus_path", corpus_path,
                "--batch_size", "2",
                "--grad_accum", "2",
                "--lr", "4e-4",
                "--min_lr", "2e-5",
                "--warmup_steps", "2",
                "--n_layers", "2",
                "--d_flow", "64",
                "--n_heads", "4",
                "--num_rounds", "2",
                "--ode_steps_per_round", "2",
                "--k_rerank", "4",
                "--save_every", "2",
                "--eval_every", "4",
                "--stats_samples", "8",
                "--out_dir", out_dir,
                "--device", "cpu",
                "--seed", "42",
            ]

            # Phase 1: Train 2 steps with grad_accum=2 -> writes resume_v43_1p6m.pt
            rep2 = trainer.main(common_cli + ["--steps", "2"])
            resume_path = os.path.join(out_dir, "resume_v43_1p6m.pt")
            stats_path = os.path.join(out_dir, "whitening_stats.pt")
            self.assertTrue(os.path.isfile(resume_path))
            self.assertFalse(os.path.exists(f"{resume_path}.tmp"))
            self.assertTrue(os.path.isfile(stats_path))
            self.assertGreaterEqual(rep2["dedup_removed"], 2)

            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["step"], 2)
            for req_key in (
                "step", "model_state_dict", "length_predictor_state_dict",
                "optimizer_state_dict", "history", "eval_milestones",
                "elapsed_s", "rng_state", "g_mean", "g_std",
            ):
                self.assertIn(req_key, ckpt, f"Missing resume key: {req_key}")

            # Phase 2: Resume from step 2 -> step 4 with eval_every=4 (exact 2*grad_accum=4 compute_loss calls)
            orig_compute_loss = SimplexFlowBrocaV43.compute_loss
            orig_milestone_eval = trainer.run_milestone_eval
            call_counts = {"loss": 0, "eval": 0}

            def _count_loss(self_m, *a, **kw):
                call_counts["loss"] += 1
                return orig_compute_loss(self_m, *a, **kw)

            def _count_eval(*a, **kw):
                call_counts["eval"] += 1
                return orig_milestone_eval(*a, **kw)

            with (
                mock.patch.object(SimplexFlowBrocaV43, "compute_loss", _count_loss),
                mock.patch.object(trainer, "run_milestone_eval", _count_eval),
            ):
                rep4 = trainer.main(common_cli + ["--steps", "4"])

            self.assertEqual(call_counts["loss"], 4)  # 2 remaining steps * grad_accum=2
            self.assertEqual(call_counts["eval"], 1)  # no duplicate eval when steps % eval_every == 0
            self.assertEqual(rep4["final_eval"]["step"], 4)

            eval4_json = os.path.join(out_dir, "eval_step_000004.json")
            eval4_md = os.path.join(out_dir, "eval_step_000004.md")
            rep_json = os.path.join(out_dir, "phase4_v43_1p6m_report.json")
            rep_md = os.path.join(out_dir, "phase4_v43_1p6m_report.md")
            sf_path = os.path.join(out_dir, "phase4_v43_simplex_1p6m.safetensors")
            cfg_path = os.path.join(out_dir, "phase4_v43_simplex_1p6m_config.json")
            for p in (eval4_json, eval4_md, rep_json, rep_md, sf_path, cfg_path):
                self.assertTrue(os.path.isfile(p), f"Missing output file: {p}")

            with open(eval4_md, "r", encoding="utf-8") as f:
                md_text = f.read()
            for marker in (
                "#096 pure_zgod_12",
                "#097 v43_simplex_flow",
                "50.3%",
                "0.937/0.908",
                "1-sample",
                "K=4 rerank",
                "UTF-8 Repairs",
                "Rev/Beat",
                "## Side-by-Side Unseen Val Examples (12)",
                "`K=4 reranked`",
            ):
                self.assertIn(marker, md_text, f"Missing markdown marker: {marker}")

            # Verify safetensors reload into fresh model + length_predictor + stats
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.assertEqual(cfg["max_chunk_tokens"], 12)
            self.assertTrue(cfg["stabilize_bf16"])
            self.assertGreaterEqual(cfg["dedup_removed"], 2)
            self.assertIn("simplex_gamma", cfg)
            self.assertIn("simplex_tau", cfg)

            sf_tensors = load_safetensors_file(sf_path)
            self.assertIn("stats.g_mean", sf_tensors)
            self.assertIn("stats.g_std", sf_tensors)
            self.assertEqual(tuple(sf_tensors["stats.g_mean"].shape), (encoder.z_dim,))
            self.assertEqual(tuple(sf_tensors["stats.g_std"].shape), (encoder.z_dim,))

            model_sd = {k[len("model."):]: v for k, v in sf_tensors.items() if k.startswith("model.")}
            lp_sd = {k[len("len_pred."):]: v for k, v in sf_tensors.items() if k.startswith("len_pred.")}
            fresh_model = SimplexFlowBrocaV43(
                d_z=cfg["d_z"], d_model=cfg["d_model"], d_macro=cfg["d_macro"],
                d_ctx=cfg["d_ctx"], d_flow=cfg["d_flow"], d_ptr=cfg["d_ptr"],
                n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                vocab_size=cfg["vocab_size"], max_beats=cfg["max_beats"],
                simplex_gamma=cfg["simplex_gamma"], simplex_tau=cfg["simplex_tau"],
                stabilize_bf16=cfg.get("stabilize_bf16", False),
            )
            fresh_lp = AnchorV4ChunkLengthPredictor(
                d_z=cfg["d_z"], d_model=cfg["d_model"], d_macro=cfg["d_macro"],
                d_ctx=cfg["d_ctx"], hidden_dim=cfg["d_flow"], max_beats=cfg["max_beats"],
            )
            self.assertEqual(set(model_sd.keys()), set(fresh_model.state_dict().keys()))
            self.assertEqual(set(lp_sd.keys()), set(fresh_lp.state_dict().keys()))
            fresh_model.load_state_dict(model_sd, strict=True)
            fresh_lp.load_state_dict(lp_sd, strict=True)

    def test_omni_jsonl_multi_turn_splitting_dedup_and_head_tail_active_ctx(self) -> None:
        tokenizer = CharTokenizer()
        encoder = _make_tiny_p1_encoder(tokenizer)
        with tempfile.TemporaryDirectory() as tmpdir:
            _, corpus_path, _, val_targets = _write_synthetic_corpus_and_parquet(tmpdir, encoder)
            omni_jsonl_path = os.path.join(tmpdir, "omni_knowledge_tiny.jsonl")

            long_prompt = (
                "HEAD_ENTITY_ALPHA_2026 "
                + ("背景材料说明段落，" * 25)
                + " TAIL_ENTITY_OMEGA_99"
            )
            self.assertGreater(len(tokenizer.encode(long_prompt, add_special_tokens=False)), 220)

            s1 = "第一句解答详细阐述了HEAD_ENTITY_ALPHA_2026在高温超导磁体中的关键物理机制与实验边界条件。"
            s2 = "第二句进一步推导了数值方程并验证1/2 x 3 x 5 = 7.5的几何面积恒等关系以及工程误差上限。"
            s3 = "第三句总结了TAIL_ENTITY_OMEGA_99在生产环境部署时的安全监控指标与自动回滚策略。"
            long_target = s1 + s2 + s3
            self.assertGreater(len(long_target), 110)

            turns = trainer._split_long_target_into_turns(long_target, max_target_len=88)
            self.assertGreaterEqual(len(turns), 2)
            self.assertEqual("".join(turns), long_target)
            for seg in turns:
                self.assertTrue(4 <= len(seg) <= 88)

            follow_up_turn = "随后补充一段超过六十个字符的全新独立工程实现细节与边界条件说明以确保跨回合长句自动切分能够准确触发并保留后半段有效训练语料。"
            self.assertTrue(55 <= len(follow_up_turn) <= 88)
            records = [
                {"prompt": "短提示1", "target": val_targets[0], "domain": "qa"},
                {"prompt": "复合提示含验证集首回合子句", "target": f"{val_targets[2]}{follow_up_turn}", "domain": "code"},
                {"prompt": long_prompt, "target": long_target, "domain": "chat_instruct", "source": "belle_1m"},
            ]
            with open(omni_jsonl_path, "w", encoding="utf-8") as jf:
                for rec in records:
                    jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            sampler = trainer.OmniOnlineBeatSampler(
                tokenizer=tokenizer,
                omni_jsonl_path=omni_jsonl_path,
                val_corpus_path=corpus_path,
                max_target_len=88,
                max_ctx_len=96,
                max_active_len=192,
                mix_50k_prob=0.0,
                seed=42,
            )
            self.assertGreaterEqual(sampler.dedup_removed_omni_jsonl, 2)
            val_set = {t.strip() for t in val_targets}
            for ctx_m, seg_m in sampler.omni_jsonl_pairs:
                self.assertNotIn(seg_m.strip(), val_set)
                self.assertTrue(4 <= len(seg_m) <= 88)

            # Verify multi-turn progressive context: turn 0 has prompt, turn 1 has prompt + "\n" + turns[0]
            matching = [(c, t) for c, t in sampler.omni_jsonl_pairs if t in turns]
            self.assertEqual(len(matching), len(turns))
            self.assertEqual(matching[0][0], long_prompt)
            self.assertEqual(matching[1][0], f"{long_prompt}\n{turns[0]}".strip())

            # Verify head_keep=112 + tail_keep=80 active_ids truncation matches pack_real_active_ctx_ids
            only_long = trainer.OmniOnlineBeatSampler(
                tokenizer=tokenizer,
                omni_jsonl_path=omni_jsonl_path,
                val_corpus_path=corpus_path,
                max_target_len=88,
                max_ctx_len=96,
                max_active_len=192,
                mix_50k_prob=0.0,
                seed=42,
            )
            only_long.omni_jsonl_pairs = [(long_prompt, turns[0])]
            batch = only_long.sample_batch(batch_size=1, rng=random.Random(7))
            expected_active, _ = pack_real_active_ctx_ids([long_prompt], tokenizer, max_active_len=192)
            self.assertTrue(torch.equal(batch["active_ids"], expected_active))
            act_decoded = tokenizer.decode(batch["active_ids"][0].tolist(), skip_special_tokens=True)
            self.assertIn("HEAD_ENTITY_ALPHA_2026", act_decoded)
            self.assertIn("TAIL_ENTITY_OMEGA_99", act_decoded)
            for ctx_m, seg_m in sampler.omni_jsonl_pairs:
                for vt in val_set:
                    self.assertNotIn(vt, ctx_m)
                    self.assertNotIn(vt, seg_m)


if __name__ == "__main__":
    unittest.main()
