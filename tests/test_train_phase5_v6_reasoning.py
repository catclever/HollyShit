#!/usr/bin/env python3
"""Offline unit & integration tests for Phase 5 v6 Pure-Linear 70M Production Trainer & Notebook (#111)."""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v6_reasoning_deltanet import (
    Phase5V6ReasoningPlanner,
    SharedBeatRetrievalHeadV6,
    load_phase5_v6_planner,
)
from training.core.char_tokenizer import CharTokenizer
import training.train_phase5_v6_reasoning_cuda as trainer


def _make_tiny_p1_encoder(tokenizer: CharTokenizer, d_z: int = 64) -> HolographicCharEncoderV3CUDA:
    return HolographicCharEncoderV3CUDA(
        vocab_size=tokenizer.vocab_size,
        d_model=d_z,
        n_heads=4,
        n_layers=1,
        max_seq_len=256,
        z_dim=d_z,
        d_sub=16,
        pad_token_id=tokenizer.pad_token_id,
        num_slots=4,
        slot_code_dim=16,
        num_pos_freqs=4,
        slot_attn_heads=2,
    ).eval()


def _write_tiny_p1_and_p4_safetensors(
    tmpdir: str,
    encoder: HolographicCharEncoderV3CUDA,
) -> tuple[str, str, torch.Tensor, torch.Tensor]:
    d_z = int(encoder.z_dim)
    p1_path = os.path.join(tmpdir, "tiny_p1_v3.pt")
    torch.save(
        {"config": encoder.get_config(), "student_state": encoder.state_dict(), "global_step": 10},
        p1_path,
    )

    tok_unit = F.normalize(encoder.tok_emb.weight.detach().float(), p=2, dim=-1)
    broca = SimplexFlowBrocaV43(
        d_z=d_z,
        d_model=d_z,
        d_macro=d_z,
        d_ctx=d_z,
        d_flow=32,
        d_ptr=16,
        n_layers=1,
        n_heads=2,
        vocab_size=encoder.vocab_size,
        max_beats=16,
        tok_emb_unit=tok_unit,
        stabilize_bf16=True,
    ).eval()
    len_pred = AnchorV4ChunkLengthPredictor(
        d_z=d_z,
        d_model=d_z,
        d_macro=d_z,
        d_ctx=d_z,
        hidden_dim=32,
        max_beats=16,
    ).eval()

    gm = torch.linspace(-1.75, 1.75, d_z, dtype=torch.float32)
    gs = torch.linspace(0.35, 1.85, d_z, dtype=torch.float32)

    p4_dir = os.path.join(tmpdir, "tiny_p4_1p6m")
    os.makedirs(p4_dir, exist_ok=True)
    sf_path = os.path.join(p4_dir, "phase4_v43_simplex_1p6m.safetensors")
    cfg_path = os.path.join(p4_dir, "phase4_v43_simplex_1p6m_config.json")

    tensors: dict[str, torch.Tensor] = {}
    for k, v in broca.state_dict().items():
        tensors[f"model.{k}"] = v.detach().cpu().clone().contiguous()
    for k, v in len_pred.state_dict().items():
        tensors[f"len_pred.{k}"] = v.detach().cpu().clone().contiguous()
    tensors["stats.g_mean"] = gm.detach().cpu().clone().contiguous()
    tensors["stats.g_std"] = gs.detach().cpu().clone().contiguous()
    save_safetensors_file(tensors, sf_path)

    cfg = {
        "model_kind": "simplex_flow",
        "uses_h_perp_slots": False,
        "num_sem_slots": 0,
        "d_z": d_z,
        "d_model": d_z,
        "d_macro": d_z,
        "d_ctx": d_z,
        "d_flow": 32,
        "d_ptr": 16,
        "n_layers": 1,
        "n_heads": 2,
        "vocab_size": int(encoder.vocab_size),
        "max_beats": 16,
        "simplex_gamma": 4.0,
        "simplex_tau": 0.20,
        "stabilize_bf16": True,
        "num_rounds": 2,
        "ode_steps_per_round": 2,
        "warm_start_t": 0.35,
        "max_canvas_len": 12,
        "canvas_margin": 2,
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    return p1_path, sf_path, gm, gs


def _write_synthetic_dual_source_corpora(
    tmpdir: str,
) -> tuple[str, str, str, list[str]]:
    omni_path = os.path.join(tmpdir, "omni_tiny.jsonl")
    val_50k_path = os.path.join(tmpdir, "corpus_50k_tiny.jsonl")
    cot_path = os.path.join(tmpdir, "reasoning_cot_v6_tiny.jsonl")

    val_items = [
        ("qa", "请评估量子传感实验：", "量子纠缠第一句验证非局域关联。量子纠缠第二句推动高精传感落地。"),
        ("dialogue", "用户询问告警排查：", "GPT-4分析100℃传感器告警日志并给出步骤。"),
        ("code", "编写加法函数：", "def add_val(a, b): return a + b"),
        ("qa", "解释分布式定理：", "分布式系统在网络分区时需权衡一致性与可用性。"),
    ]
    val_targets = [t for _, _, t in val_items]

    train_50k_items = [
        ("qa", "热力学提问：", "热力学第一定律说明能量守恒不灭。"),
        ("qa", "重复验证过滤：", val_targets[3]),  # Val duplicate -> dedup_removed_50k
        ("dialogue", "English support:", "Please check the worker timeout configuration."),
        ("code", "Python list comp:", "squares = [i * i for i in range(8)]"),
    ]
    with open(val_50k_path, "w", encoding="utf-8") as vf:
        for i, (dom, ctx, tgt) in enumerate(train_50k_items):
            vf.write(
                json.dumps(
                    {
                        "doc_id": f"tr50k_{i}",
                        "split": "train",
                        "domain": dom,
                        "ctx_text": ctx,
                        "target_text": tgt,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        for i, (dom, ctx, tgt) in enumerate(val_items):
            vf.write(
                json.dumps(
                    {
                        "doc_id": f"va50k_{i}",
                        "split": "val",
                        "domain": dom,
                        "ctx_text": ctx,
                        "target_text": tgt,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    pure_prompt_6sent = "PROMPT_ONLY_ALPHA 请按六个步骤说明冷却规程 PROMPT_ONLY_OMEGA"
    long_6sent_target = (
        "【甲】第一步检查真空夹层密封压强。"
        "【乙】第二步启动预冷液氮回路降温。"
        "【丙】第三步切换液氦监测超导电阻。"
        "【丁】第四步缓慢爬升励磁电流校准。"
        "【戊】第五步锁定恒流反馈防止失超。"
        "【己】第六步归档遥测曲线完成验收。"
    )
    omni_records = [
        {"prompt": "完全重复验证：", "target": f"  {val_targets[1]}  ", "domain": "dialogue"},
        {
            "prompt": "单句验证泄漏：",
            "target": "量子纠缠第二句推动高精传感落地。随后补充全新的测试描述。",
            "domain": "qa",
        },
        {"prompt": pure_prompt_6sent, "target": long_6sent_target, "domain": "qa"},
        {
            "prompt": "Explain binary search briefly.",
            "target": "Binary search halves a sorted array each step for O(log n) lookup.",
            "domain": "qa",
        },
        {
            "prompt": "Explain hash table collisions.",
            "target": "Hash tables resolve collisions via chaining or open addressing.",
            "domain": "qa",
        },
        {
            "prompt": "解释什么是快速排序。",
            "target": "快速排序通过选定基准元素划分数组并递归排序。",
            "domain": "qa",
        },
    ]
    with open(omni_path, "w", encoding="utf-8") as of:
        for rec in omni_records:
            of.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cot_records = [
        {
            "prompt_text": "节点Orion连向网关Lyra；网关Lyra状态为降级；节点Draco连向缓存Vega；缓存Vega状态为正常。请问节点Orion最终状态？",
            "prompt_beats": [
                "节点Orion连向网关Lyra；",
                "网关Lyra状态为降级；",
                "节点Draco连向缓存Vega；",
                "缓存Vega状态为正常。",
                "请问节点Orion最终状态？",
            ],
            "prompt_roles": [0, 0, 0, 0, 1],
            "need_think": True,
            "think_beats": ["节点Orion连向网关Lyra；", "网关Lyra状态为降级；"],
            "ans_sents": ["节点Orion最终状态为降级。"],
            "lang": "zh",
            "domain": "multihop",
            "source": "unit_test",
        },
        {
            "prompt_text": "Service Atlas calls Cache Helix; Cache Helix status is throttled. What is the status of Atlas?",
            "prompt_beats": [
                "Service Atlas calls Cache Helix;",
                "Cache Helix status is throttled.",
                "What is the status of Atlas?",
            ],
            "prompt_roles": [0, 0, 1],
            "need_think": True,
            "think_beats": ["Service Atlas calls Cache Helix;", "Cache Helix status is throttled."],
            "ans_sents": ["Service Atlas has final status throttled."],
            "lang": "en",
            "domain": "multihop",
            "source": "unit_test",
        },
        {
            "prompt_text": "验证集泄漏CoT测试",
            "prompt_beats": ["验证集泄漏CoT测试"],
            "prompt_roles": [1],
            "need_think": True,
            "think_beats": ["测试思考"],
            "ans_sents": [val_targets[0]],  # Val duplicate -> dedup_removed_cot
            "lang": "zh",
            "domain": "qa",
            "source": "unit_test",
        },
    ]
    with open(cot_path, "w", encoding="utf-8") as cf:
        for rec in cot_records:
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return omni_path, val_50k_path, cot_path, val_targets


class TestTrainPhase5V6Reasoning(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261216)

    def test_production_70m_param_count_and_zero_self_attention(self) -> None:
        args = trainer.build_arg_parser().parse_args(
            ["--p1_ckpt", "dummy_p1", "--p4_ckpt", "dummy_p4"]
        )
        self.assertEqual(args.backbone_mode, "gated_deltanet_ptrgen")
        self.assertTrue(args.pure_scalar_gate)
        self.assertEqual(args.d_model, 512)
        self.assertEqual(args.cond_dim, 512)
        self.assertEqual(args.num_macro_layers, 4)
        self.assertEqual(args.num_micro_layers, 4)
        self.assertEqual(args.num_flow_layers, 4)
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.grad_accum, 4)
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertEqual(args.warmup_steps, 2000)
        self.assertEqual(args.max_steps, 100000)
        self.assertEqual(args.save_every, 500)
        self.assertEqual(args.eval_every, 10000)
        self.assertTrue(args.bf16)
        self.assertTrue(args.auto_resume)

        planner = Phase5V6ReasoningPlanner(
            backbone_mode=args.backbone_mode,
            d_z=1024,
            d_model=args.d_model,
            cond_dim=args.cond_dim,
            principal_rank=args.principal_rank,
            num_modes=args.num_modes,
            num_macro_layers=args.num_macro_layers,
            num_micro_layers=args.num_micro_layers,
            num_flow_layers=args.num_flow_layers,
            train_ode_steps=args.train_ode_steps,
            deltanet_heads=args.deltanet_heads,
            deltanet_d_k=args.deltanet_d_k,
            deltanet_d_v=args.deltanet_d_v,
            deltanet_ffn_mult=args.deltanet_ffn_mult,
            d_ptr=args.d_ptr,
            d_sel=args.d_sel,
            pure_scalar_gate=args.pure_scalar_gate,
        )
        n_params = sum(p.numel() for p in planner.parameters())
        self.assertGreaterEqual(n_params, 65_000_000, msg=f"Expected ~65-85M params, got {n_params:,}")
        self.assertLessEqual(n_params, 85_000_000, msg=f"Expected ~65-85M params, got {n_params:,}")
        self.assertFalse(any(isinstance(m, nn.MultiheadAttention) for m in planner.modules()))
        self.assertFalse(any(isinstance(m, SharedBeatRetrievalHeadV6) for m in planner.modules()))
        assert planner.prompt_pointer_head is not None
        self.assertTrue(planner.prompt_pointer_head.pure_scalar_gate)
        self.assertEqual(planner.prompt_pointer_head.ptr_gate_head[0].normalized_shape, (32 + 4,))

        # Verify ZERO evals./experiments. imports in trainer (#108 rule)
        trainer_src_path = os.path.join(_REPO_ROOT, "training", "train_phase5_v6_reasoning_cuda.py")
        with open(trainer_src_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIsNone(re.search(r"^\s*(from|import)\s+(evals|experiments)\b", src, re.MULTILINE))

    def test_dual_source_mixed_batch_dedup_zh_oversample_and_39_isolation(self) -> None:
        tok = CharTokenizer()
        with tempfile.TemporaryDirectory() as tmpdir:
            omni_p, val50k_p, cot_p, _ = _write_synthetic_dual_source_corpora(tmpdir)

            # 1. Dual-source with CoT + Val dedup
            sampler = trainer.DualSourceReasoningSamplerV6(
                tokenizer=tok,
                omni_jsonl_path=omni_p,
                val_corpus_path=val50k_p,
                cot_jsonl_path=cot_p,
                cot_mix_ratio=0.50,
                mix_50k_prob=0.20,
                base_zh_oversample=1.5,
                max_sentences=4,
                max_beats_per_sent=8,
                seed=42,
            )
            self.assertEqual(sampler.dedup_removed_omni_jsonl, 2)
            self.assertEqual(sampler.dedup_removed_50k, 1)
            self.assertEqual(sampler.dedup_removed_cot, 1)
            self.assertEqual(len(sampler.cot_records), 2)

            batch = sampler.sample_batch(batch_size=16, rng=random.Random(123))
            nt_vals = batch["need_think"].tolist()
            self.assertIn(0.0, nt_vals, msg="Mixed batch must contain base need_think=False items")
            self.assertIn(1.0, nt_vals, msg="Mixed batch must contain CoT need_think=True items")
            self.assertGreater(int(batch["think_beat_valid"].sum().item()), 0)
            self.assertGreater(int(batch["prompt_beat_mask"].sum().item()), 0)
            self.assertGreater(int(batch["prompt_micro_mask"].sum().item()), 0)

            # Graveyard #039 check: target-exclusive markers 【甲】..【己】 NEVER appear in KB spans or prompt beats
            forbidden = ("【甲】", "【乙】", "【丙】", "【丁】", "【戊】", "【己】")
            for b in range(batch["kb_span_ids"].size(0)):
                for s_i in range(batch["kb_span_ids"].size(1)):
                    if batch["kb_span_valid"][b, s_i]:
                        ids = batch["kb_span_ids"][b, s_i][batch["kb_span_tok_mask"][b, s_i]].tolist()
                        txt = tok.decode(ids, skip_special_tokens=True)
                        for mark in forbidden:
                            self.assertNotIn(mark, txt)
                for p_i in range(batch["prompt_beat_ids"].size(1)):
                    if batch["prompt_beat_mask"][b, p_i]:
                        ids = [int(x) for x in batch["prompt_beat_ids"][b, p_i].tolist() if int(x) != tok.pad_token_id]
                        txt = tok.decode(ids, skip_special_tokens=True)
                        for mark in forbidden:
                            self.assertNotIn(mark, txt)

            # 2. Verify base_zh_oversample boosts Chinese draw ratio
            s_even = trainer.DualSourceReasoningSamplerV6(
                tokenizer=tok,
                omni_jsonl_path=omni_p,
                val_corpus_path=val50k_p,
                cot_jsonl_path=None,
                mix_50k_prob=0.0,
                base_zh_oversample=1.0,
                seed=42,
            )
            s_boost = trainer.DualSourceReasoningSamplerV6(
                tokenizer=tok,
                omni_jsonl_path=omni_p,
                val_corpus_path=val50k_p,
                cot_jsonl_path=None,
                mix_50k_prob=0.0,
                base_zh_oversample=4.0,
                seed=42,
            )
            rng1, rng2 = random.Random(7), random.Random(7)
            zh_even = sum(1 for _ in range(400) if trainer._is_zh_text(s_even._draw_base_pair(rng1)[1]))
            zh_boost = sum(1 for _ in range(400) if trainer._is_zh_text(s_boost._draw_base_pair(rng2)[1]))
            self.assertGreater(zh_boost, zh_even + 40)

            # 3. Graceful base-only fallback when cot_jsonl_path is omitted
            b_base_only = s_even.sample_batch(batch_size=4, rng=random.Random(9))
            self.assertTrue(bool((b_base_only["need_think"] == 0.0).all()))

    def test_end_to_end_3step_cpu_train_atomic_resume_milestone_eval_and_export(self) -> None:
        tok = CharTokenizer()
        with tempfile.TemporaryDirectory() as tmpdir:
            enc = _make_tiny_p1_encoder(tok, d_z=64)
            p1_ckpt, p4_sf, gm_expected, gs_expected = _write_tiny_p1_and_p4_safetensors(tmpdir, enc)
            omni_p, val50k_p, cot_p, _ = _write_synthetic_dual_source_corpora(tmpdir)
            out_dir = os.path.join(tmpdir, "run_v6_out")

            common_argv = [
                "--p1_ckpt", p1_ckpt,
                "--p4_ckpt", p4_sf,
                "--omni_jsonl_path", omni_p,
                "--val_corpus_path", val50k_p,
                "--cot_jsonl", cot_p,
                "--cot_mix_ratio", "0.50",
                "--backbone_mode", "gated_deltanet_ptrgen",
                "--pure_scalar_gate",
                "--d_model", "64",
                "--cond_dim", "64",
                "--principal_rank", "16",
                "--num_modes", "4",
                "--num_macro_layers", "1",
                "--num_micro_layers", "1",
                "--num_flow_layers", "2",
                "--train_ode_steps", "2",
                "--deltanet_heads", "4",
                "--deltanet_d_k", "16",
                "--deltanet_d_v", "16",
                "--d_ptr", "64",
                "--d_sel", "32",
                "--batch_size", "4",
                "--grad_accum", "1",
                "--lr", "1e-3",
                "--warmup_steps", "1",
                "--save_every", "2",
                "--eval_every", "2",
                "--milestone_steps", "",
                "--principal_stats_samples", "16",
                "--eval_val_chains", "4",
                "--eval_closed_loop_prompts", "3",
                "--k_simplex_rerank", "2",
                "--prefetch_workers", "1",
                "--prefetch_batches", "2",
                "--device", "cpu",
                "--out_dir", out_dir,
                "--seed", "42",
            ]

            # Phase A: Run steps 1..2 -> saves resume + milestone step 2 + final export
            rep2 = trainer.main(common_argv + ["--max_steps", "2", "--auto_resume"])
            self.assertEqual(rep2["final_eval"]["step"], 2)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "resume_phase5_v6_reasoning.pt")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "principal_basis_v6.pt")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "phase5_v6_reasoning_step_000002.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "eval_step_000002.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "eval_step_000002.md")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "phase5_v6_reasoning_1p6m.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "phase5_v6_reasoning_report.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "phase5_v6_reasoning_report.md")))

            # Verify Bilingual Showcase (6 curated ZH/EN prompts, valid UTF-8)
            showcase = rep2["final_eval"]["bilingual_showcase"]
            self.assertEqual(len(showcase), len(trainer.CURATED_BILINGUAL_SHOWCASE_PROMPTS))
            for row in showcase:
                self.assertTrue(row["utf8_valid"])
                self.assertTrue(math.isfinite(row["need_think_prob"]))

            # Verify bit-exact #098 g_mean/g_std lock & load_phase5_v6_planner round-trip
            sf_final = os.path.join(out_dir, "phase5_v6_reasoning_1p6m.safetensors")
            tensors = load_safetensors_file(sf_final)
            self.assertEqual(
                float((tensors["planner.whitener.g_mean"].float() - gm_expected).abs().max().item()),
                0.0,
            )
            self.assertEqual(
                float((tensors["planner.whitener.g_std"].float() - gs_expected).abs().max().item()),
                0.0,
            )
            loaded = load_phase5_v6_planner(sf_final, device="cpu")
            self.assertTrue(loaded["planner"].pure_scalar_gate)
            self.assertEqual(loaded["planner"].backbone_mode, "gated_deltanet_ptrgen")

            # Phase B: Atomic resume from step 2 -> step 3
            rep3 = trainer.main(common_argv + ["--max_steps", "3", "--auto_resume"])
            self.assertEqual(rep3["final_eval"]["step"], 3)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "phase5_v6_reasoning_step_000003.safetensors")))
            res_ckpt = torch.load(
                os.path.join(out_dir, "resume_phase5_v6_reasoning.pt"),
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(int(res_ckpt["step"]), 3)
            self.assertEqual(
                float((res_ckpt["planner_state_dict"]["whitener.g_mean"].float() - gm_expected).abs().max().item()),
                0.0,
            )

            # #064 Colab Drive mount guard check (unmounted /content/drive must fail fast)
            with self.assertRaises(RuntimeError):
                trainer.main(
                    [
                        "--p1_ckpt", p1_ckpt,
                        "--p4_ckpt", p4_sf,
                        "--out_dir", "/content/drive/MyDrive/hollyshit_unmounted_guard_test",
                    ]
                )

    def test_colab_notebook_json_schema_and_command_contract(self) -> None:
        nb_path = os.path.join(
            _REPO_ROOT, "notebooks", "HollyShit_Phase5_v6_Reasoning_1p6M.ipynb"
        )
        self.assertTrue(os.path.isfile(nb_path), msg=f"Missing notebook: {nb_path}")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 6)

        code_sources: list[str] = []
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                compile(src, f"<cell_{idx}>", "exec")
                code_sources.append(src)

        joined = "\n\n".join(code_sources)
        self.assertIsNone(re.search(r"^\s*(from|import)\s+(evals|experiments)\b", joined, re.MULTILINE))
        self.assertIn("assert_colab_drive_mounted", joined)
        self.assertIn("os.path.realpath", joined)
        self.assertIn("drive.flush_and_unmount", joined)
        self.assertIn("catclever/HollyShit.git", joined)
        self.assertIn("scripts/build_phase5_v6_reasoning_corpus.py", joined)
        self.assertIn("--max_samples", joined)
        self.assertIn("300000", joined)
        self.assertIn("training/train_phase5_v6_reasoning_cuda.py", joined)
        self.assertIn("--auto_resume", joined)
        self.assertIn("--save_every", joined)
        self.assertIn("--pure_scalar_gate", joined)
        self.assertIn("--cot_jsonl", joined)
        self.assertIn("--drive-chunk-size", joined)
        self.assertIn("128M", joined)
        self.assertIn("load_phase5_v6_planner", joined)


if __name__ == "__main__":
    unittest.main()
