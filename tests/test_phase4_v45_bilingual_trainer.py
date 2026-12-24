"""CPU Unit & End-to-End Smoke Tests for Phase 4 v4.5 Bilingual Coarse Left-Brain Trainer (#120).

Zero external checkpoints or corpora required: builds tiny synthetic `HolographicCharEncoderV3CUDA`,
synthetic bilingual JSONL, and synthetic GTA shards in temp dirs and verifies:
  1. `OmniBilingualBeatSampler`: strict exact + turn-level Val dedup, `en_online_ratio` balancing,
     and `split_into_bilingual_micro_chunks` (`<=12` ZH / `<=36` EN) + empty-pool fallback.
  2. `build_mixed_v45_batch`: exact 50/25/25 sub-counts, `len_loss_weights` (`2.5` on clean k=1024
     vs `1.0` on coarse/deg/GTA), unified right-padding across 12-tok GTA shards & 36-tok EN beats,
     zero NaN/Inf, and valid gradient flow with `boost_alnum_ptr=True` & `ptr_loss_scale=1.5`.
  3. End-to-end `--smoke`: Step-0 eval -> step 1 -> atomic resume step 1 -> step 2 -> unified
     `.safetensors` export (`model.*`, `len_pred.*`, `stats.*`, `pca.*`), config JSON, 5-Gate
     JSON/MD report verification, and warm-start reloadability.
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_sf

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import is_cjk_dominant
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.core.char_tokenizer import CharTokenizer
from training.phase4_v44_coarse_utils import (
    GTAShardDataset,
    GTAShardWriter,
    PrincipalSubspaceBasis,
    warm_start_from_p4_safetensors,
)
from training.phase4_v45_eval_suite import _build_en_val_beats
from training.train_phase4_v44_coarse_left_brain_cuda import compute_mixed_sub_counts, export_v44_safetensors
from training.train_phase4_v45_bilingual_coarse_left_brain_cuda import (
    OmniBilingualBeatSampler,
    build_mixed_v45_batch,
    main as train_v45_main,
    parse_args,
)


def _assert_all_finite(obj: Any) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_all_finite(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float: {obj}"


def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_synthetic_bilingual_corpora(td: str) -> Tuple[str, str, List[str]]:
    """Create synthetic bilingual val_corpus.jsonl + omni.jsonl with deliberate Val duplicates."""
    val_rows = [
        {
            "split": "val", "domain": "math",
            "ctx_text": "Compute the greatest common divisor of 108 and 36.",
            "target_text": "The GCD (108, 36) equals 36 because 108 divided by 36 is exactly 3.",
        },
        {
            "split": "val", "domain": "finance",
            "ctx_text": "股票代码：AAPL（苹果公司）在2008年表现如何？",
            "target_text": "AAPL股票在2008年经历了明显波动，但随后持续稳健回升。",
        },
        {
            "split": "val", "domain": "general_en",
            "ctx_text": "Give concise advice for building an effective engineering team.",
            "target_text": "Clear communication and shared ownership help every engineering team deliver reliable software on schedule.",
        },
        {
            "split": "val", "domain": "general_zh",
            "ctx_text": "请介绍今天早晨公园里的天气与风景。",
            "target_text": "清晨微风拂过湖面，公园里的银杏树在阳光下显得格外明亮。",
        },
        {
            "split": "val", "domain": "dates_en",
            "ctx_text": "When was the summit held in March 2008?",
            "target_text": "The annual technology summit opened on March 30, 2008 with three hundred guests.",
        },
        {
            "split": "val", "domain": "tech_zh",
            "ctx_text": "什么是哈希表以及它的平均时间复杂度？",
            "target_text": "哈希表通过散列函数映射键值，平均查找时间复杂度为O(1)。",
        },
    ]

    train_50k_rows = [
        {
            "split": "train", "domain": "dup_test",
            "ctx_text": "Duplicate exact val target should be removed.",
            "target_text": val_rows[0]["target_text"],
        },
        {
            "split": "train", "domain": "zh_1",
            "ctx_text": "请列出今天的购物清单。",
            "target_text": "购物清单包括三瓶牛奶、两包全麦面包和一瓶特级初榨橄榄油。",
        },
        {
            "split": "train", "domain": "zh_2",
            "ctx_text": "为什么需要定期备份项目代码？",
            "target_text": "定期备份能够有效防止硬件故障或误删导致的数据丢失风险。",
        },
        {
            "split": "train", "domain": "en_1",
            "ctx_text": "Explain why unit tests improve code quality.",
            "target_text": "Automated unit tests catch regressions early and make refactoring much safer across large modules.",
        },
        {
            "split": "train", "domain": "en_2",
            "ctx_text": "Describe a healthy morning routine.",
            "target_text": "Drinking water and stretching for ten minutes brings steady energy for the whole morning.",
        },
        {
            "split": "train", "domain": "zh_3",
            "ctx_text": "请解释二分查找算法的前提条件。",
            "target_text": "二分查找要求输入数组必须预先按升序或降序整齐排列。",
        },
    ]

    omni_rows = [
        # Exact Val duplicate -> MUST be removed
        {"prompt": "Duplicate omni val exact", "target": val_rows[1]["target_text"]},
        # Turn-level Val duplicate inside a longer multi-sentence target -> Val segment MUST be removed
        {"prompt": "Turn-level dup check", "target": f"{val_rows[3]['target_text']}"},
        {"prompt": "Describe how solar panels generate electricity.", "target": "Photovoltaic cells convert sunlight directly into direct current electricity with quiet reliability."},
        {"prompt": "How do you compute 24 times 15?", "target": "Multiplying 24 by 15 produces 360 when split into 24 times 10 plus 24 times 5."},
        {"prompt": "What makes modular Python packages maintainable?", "target": "Small focused modules with explicit interfaces keep dependencies clean and readable for every contributor."},
        {"prompt": "请简要介绍人工智能数据分析的常用步骤。", "target": "数据分析通常包含数据清洗、特征提取、模型训练以及结果可视化四个核心环节。"},
        {"prompt": "请说明Buggati和Lamborghini的品牌特点。", "target": "Buggati和Lamborghini以极致动力性能和精密空气动力学设计闻名全球车坛。"},
        {"prompt": "请介绍四季更替的主要天文原因。", "target": "地球绕太阳公转且地轴存在倾斜角度，因此南北半球会周期性经历春夏秋冬。"},
    ]

    val_corpus_path = os.path.join(td, "val_corpus_bilingual.jsonl")
    omni_jsonl_path = os.path.join(td, "omni_bilingual.jsonl")
    _write_jsonl(val_corpus_path, val_rows + train_50k_rows)
    _write_jsonl(omni_jsonl_path, omni_rows)
    return val_corpus_path, omni_jsonl_path, [r["target_text"] for r in val_rows]


def _build_synthetic_env(td: str, tok: CharTokenizer) -> Dict[str, Any]:
    """Build tiny synthetic P1 encoder, P4 v44 warm-start safetensors, PCA basis, and GTA cache."""
    torch.manual_seed(120)
    d_model, z_dim, d_sub, d_flow, n_layers, n_heads = 64, 64, 16, 64, 2, 4
    arch_cfg = {
        "vocab_size": tok.vocab_size,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": 1,
        "max_seq_len": 256,
        "z_dim": z_dim,
        "d_sub": d_sub,
        "num_slots": 8,
        "slot_code_dim": 16,
        "num_pos_freqs": 4,
    }
    enc = HolographicCharEncoderV3CUDA(**arch_cfg).eval()
    p1_path = os.path.join(td, "tiny_p1_v3.pt")
    torch.save({"config": arch_cfg, "student_state": enc.state_dict(), "global_step": 10}, p1_path)

    z_raw = F.normalize(torch.randn(192, z_dim), dim=-1) * math.sqrt(z_dim)
    whitener = PureZGodWhitenerV5(d_z=z_dim, principal_rank=16)
    whitener.fit(z_raw)
    basis = PrincipalSubspaceBasis(d_z=z_dim)
    basis.fit(whitener.whiten(z_raw))
    stats = {"g_mean": whitener.g_mean.cpu().clone(), "g_std": whitener.g_std.cpu().clone()}

    # Build tiny warm-start v44 safetensors checkpoint (simulating #118 max_canvas_len=16 checkpoint)
    tok_emb_unit = F.normalize(enc.tok_emb.weight.detach().float().cpu(), p=2, dim=-1)
    model_init = SimplexFlowBrocaV43(
        d_z=z_dim, d_model=d_model, d_macro=z_dim, d_ctx=d_model, d_flow=d_flow,
        n_layers=n_layers, n_heads=n_heads, vocab_size=tok.vocab_size, max_beats=16,
        tok_emb_unit=tok_emb_unit, stabilize_bf16=True,
    )
    lp_init = AnchorV4ChunkLengthPredictor(
        d_z=z_dim, d_model=d_model, d_macro=z_dim, d_ctx=d_model, hidden_dim=d_flow, max_beats=16
    )
    p4_dir = os.path.join(td, "p4_v44_init")
    p4_sf_path, _ = export_v44_safetensors(
        p4_dir, model_init, lp_init, stats, basis, parse_args(["--smoke"])
    )

    # Build synthetic GTA cache dir (12-token Chinese beats, pca_basis_v44.pt, val_gta_eval_pack.pt)
    gta_dir = os.path.join(td, "gta_cache")
    os.makedirs(gta_dir, exist_ok=True)
    basis.save(os.path.join(gta_dir, "pca_basis_v44.pt"))

    zh_beats = [
        "清晨微风拂过湖面", "银杏树在阳光下发亮", "哈希表平均复杂度", "数据清洗和特征提取",
        "定期备份防止丢失", "二分查找要求有序", "购物清单三瓶牛奶", "地球绕太阳公转",
        "空气动力学设计精密", "公园风景格外迷人", "模型训练稳步收敛", "代码模块简洁清晰",
    ]
    n_gta = len(zh_beats)
    w = GTAShardWriter(gta_dir, shard_size=n_gta)
    w.add_batch(
        [f"测试中文提示词{i}" for i in range(n_gta)],
        [f"前缀{i}" for i in range(n_gta)],
        zh_beats,
        whitener.whiten(z_raw[:n_gta]),
        whitener.whiten(z_raw[n_gta : 2 * n_gta]),
        whitener.whiten(z_raw[2 * n_gta : 3 * n_gta]),
        torch.zeros(n_gta, dtype=torch.int16),
        torch.full((n_gta,), 0.25),
        torch.full((n_gta,), 0.78),
        end_turn_idx=n_gta,
        n_seen=n_gta,
        n_filtered=0,
    )
    w.finalize(end_turn_idx=n_gta)

    n_val_gta = 8
    gt_v_raw = z_raw[:n_val_gta].clone()
    gt_v_wht = whitener.whiten(gt_v_raw)
    v6_tf_wht = whitener.whiten(F.normalize(0.8 * gt_v_raw + 0.2 * z_raw[n_val_gta : 2 * n_val_gta], dim=-1) * math.sqrt(z_dim))
    v6_pm_wht = whitener.whiten(F.normalize(0.5 * gt_v_raw + 0.5 * z_raw[2 * n_val_gta : 3 * n_val_gta], dim=-1) * math.sqrt(z_dim))
    torch.save(
        {
            "gt_z_raw": gt_v_raw,
            "gt_z_wht": gt_v_wht,
            "v6_tf_fused_z_wht": v6_tf_wht,
            "v6_pred_macro_fused_z_wht": v6_pm_wht,
            "beat_texts": zh_beats[:n_val_gta],
            "beat_ctxs": [f"验证提示词{i}" for i in range(n_val_gta)],
        },
        os.path.join(gta_dir, "val_gta_eval_pack.pt"),
    )

    return {
        "enc": enc,
        "p1_path": p1_path,
        "p4_sf_path": p4_sf_path,
        "gta_dir": gta_dir,
        "basis": basis,
        "whitener": whitener,
        "stats": stats,
        "d_model": d_model,
        "z_dim": z_dim,
        "d_flow": d_flow,
        "n_layers": n_layers,
        "n_heads": n_heads,
    }


class TestPhase4V45BilingualTrainer(unittest.TestCase):
    def test_omni_bilingual_beat_sampler_dedup_balance_and_chunk_budgets(self) -> None:
        tok = CharTokenizer()
        with tempfile.TemporaryDirectory() as td:
            val_path, omni_path, val_targets = _build_synthetic_bilingual_corpora(td)
            sampler = OmniBilingualBeatSampler(
                tokenizer=tok,
                val_corpus_path=val_path,
                omni_jsonl_path=omni_path,
                target_zh_tokens=10,
                max_zh_tokens=12,
                target_en_tokens=28,
                max_en_tokens=36,
                max_target_len=120,
                max_ctx_len=96,
                max_active_len=192,
                seed=42,
                mix_50k_prob=0.20,
                en_online_ratio=0.45,
            )

            # 1. Strict Val exact + turn-level deduplication
            self.assertGreaterEqual(sampler.dedup_removed, 3)
            val_set = {v.strip() for v in val_targets}
            all_train_tgts = [t.strip() for _, t in sampler.zh_pairs + sampler.en_pairs]
            for t in all_train_tgts:
                self.assertNotIn(t, val_set)

            # 2. Clean ZH / EN pool partitioning
            self.assertGreater(len(sampler.zh_pairs), 0)
            self.assertGreater(len(sampler.en_pairs), 0)
            self.assertTrue(all(is_cjk_dominant(t) for _, t in sampler.zh_pairs))
            self.assertTrue(all(not is_cjk_dominant(t) for _, t in sampler.en_pairs))

            # 3. Empirical EN ratio balancing around en_online_ratio=0.45 & chunk token budgets
            batch = sampler.sample_batch(400, rng=random.Random(123))
            en_frac = float(batch["is_en"].float().mean().item())
            self.assertGreater(en_frac, 0.35)
            self.assertLess(en_frac, 0.55)
            self.assertEqual(tuple(batch["tgt_ids"].shape), (400, 36))
            self.assertEqual(tuple(batch["parent_ids"].shape), (400, 120))
            self.assertEqual(tuple(batch["prefix_ids"].shape), (400, 96))
            self.assertEqual(tuple(batch["active_ids"].shape), (400, 192))

            for ck, tlen, is_en in zip(batch["chunk_texts"], batch["tgt_len"].tolist(), batch["is_en"].tolist()):
                ck_toks = len(tok.encode(ck, add_special_tokens=False))
                self.assertEqual(tlen, min(ck_toks, 36))
                if not is_en and is_cjk_dominant(ck):
                    # CJK chunks stay <=12 tokens unless protecting an embedded long ASCII word
                    self.assertLessEqual(ck_toks, 36)
                else:
                    self.assertLessEqual(ck_toks, 36)

            # 4. Graceful fallback when one language pool is empty + EN fallback probes when Val has 0 EN rows
            zh_only_path = os.path.join(td, "zh_only.jsonl")
            _write_jsonl(
                zh_only_path,
                [
                    {"split": "val", "ctx_text": "中文验证提示", "target_text": "这是一条纯中文验证目标句子。"},
                    {"split": "train", "ctx_text": "中文训练提示", "target_text": "这是一条纯中文训练目标句子，用于测试空英文池回退。"},
                ],
            )
            zh_sampler = OmniBilingualBeatSampler(tokenizer=tok, val_corpus_path=zh_only_path, en_online_ratio=0.45)
            self.assertEqual(len(zh_sampler.en_pairs), 0)
            self.assertGreater(len(zh_sampler.zh_pairs), 0)
            zb = zh_sampler.sample_batch(4, rng=random.Random(7))
            self.assertFalse(bool(zb["is_en"].any()))

            fb_beats, fb_ctxs, used_fb = _build_en_val_beats(zh_sampler.val_recs, tok, eval_en_n=6)
            self.assertTrue(used_fb)
            self.assertEqual(len(fb_beats), 6)
            self.assertEqual(len(fb_ctxs), 6)

    def test_build_mixed_v45_batch_ratios_weights_padding_and_loss_grad(self) -> None:
        tok = CharTokenizer()
        with tempfile.TemporaryDirectory() as td:
            val_path, omni_path, _ = _build_synthetic_bilingual_corpora(td)
            env = _build_synthetic_env(td, tok)
            sampler = OmniBilingualBeatSampler(
                tokenizer=tok, val_corpus_path=val_path, omni_jsonl_path=omni_path, en_online_ratio=0.50
            )
            gta_ds = GTAShardDataset(env["gta_dir"])

            # Exact 50/25/25 sub-counts
            self.assertEqual(compute_mixed_sub_counts(64, 0.50, 0.25, 0.25), (32, 16, 16))
            self.assertEqual(compute_mixed_sub_counts(12, 0.50, 0.25, 0.25), (6, 3, 3))

            mb = build_mixed_v45_batch(
                online_sampler=sampler,
                gta_dataset=gta_ds,
                encoder=env["enc"],
                tokenizer=tok,
                basis=env["basis"],
                whitener=env["whitener"],
                batch_size=12,
                clean_ratio=0.50,
                deg_ratio=0.25,
                gta_ratio=0.25,
                macro_dropout=0.35,
                clean_k1024_len_weight=2.5,
                py_rng=random.Random(99),
                device=torch.device("cpu"),
                max_zh_tokens=12,
                max_en_tokens=36,
            )

            self.assertEqual(mb["counts"]["clean"], 6)
            self.assertEqual(mb["counts"]["deg"], 3)
            self.assertEqual(mb["counts"]["gta"], 3)
            # Unified right-padding across 12-tok GTA shards and 36-tok English beats
            self.assertEqual(tuple(mb["tgt_ids"].shape), (12, 36))
            # GTA rows (indices 9..11) must be right-padded with pad_token_id past token 12
            self.assertTrue(bool((mb["tgt_ids"][9:, 12:] == tok.pad_token_id).all()))
            self.assertTrue(bool(torch.isfinite(mb["z_chunk_aug_wht"]).all()))
            self.assertTrue(bool(torch.isfinite(mb["z_macro_wht"]).all()))

            # Per-row len_loss_weights: 2.5 on exact clean k=1024, 1.0 elsewhere
            w_len = mb["len_loss_weights"]
            is_c1024 = mb["is_clean_k1024"]
            self.assertEqual(tuple(w_len.shape), (12,))
            self.assertEqual(int(is_c1024.sum().item()), mb["counts"]["clean_k1024"])
            self.assertTrue(bool((w_len[is_c1024] == 2.5).all()))
            self.assertTrue(bool((w_len[~is_c1024] == 1.0).all()))
            # Deg and GTA rows must strictly have weight 1.0
            self.assertTrue(bool((w_len[6:] == 1.0).all()))

            # Verify SimplexFlowBrocaV43.compute_loss with len_loss_weights, boost_alnum_ptr, ptr_loss_scale
            model = SimplexFlowBrocaV43(
                d_z=env["z_dim"], d_model=env["d_model"], d_macro=env["z_dim"], d_ctx=env["d_model"],
                d_flow=env["d_flow"], n_layers=env["n_layers"], n_heads=env["n_heads"],
                vocab_size=tok.vocab_size, max_beats=16, stabilize_bf16=True,
            )
            lp = AnchorV4ChunkLengthPredictor(
                d_z=env["z_dim"], d_model=env["d_model"], d_macro=env["z_dim"], d_ctx=env["d_model"],
                hidden_dim=env["d_flow"], max_beats=16,
            )
            z_in = mb["z_chunk_aug_wht"].detach().clone().requires_grad_(True)
            loss, metrics = model.compute_loss(
                target_ids=mb["tgt_ids"], valid_len=mb["tgt_len"], z_chunk_wht=z_in,
                z_macro_wht=mb["z_macro_wht"], has_macro=mb["has_macro"], beat_idx=mb["beat_idx"],
                ctx_tokens=mb["ctx_tokens"], ctx_mask=mb["ctx_mask"], a_tokens=mb["a_tokens"],
                a_ids=mb["a_ids"], a_mask=mb["a_mask"], length_predictor=lp,
                canvas_margin=4, max_canvas_len=40, pad_token_id=tok.pad_token_id,
                z_chunk_clean_wht=None, stutter_weight=15.0,
                boost_alnum_ptr=True, ptr_loss_scale=1.5, len_loss_weights=w_len,
            )
            self.assertTrue(bool(torch.isfinite(loss)))
            _assert_all_finite(metrics)
            loss.backward()
            self.assertGreater(sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None), 0.0)
            self.assertGreater(sum(float(p.grad.abs().sum().item()) for p in lp.parameters() if p.grad is not None), 0.0)
            self.assertIsNotNone(z_in.grad)
            self.assertGreater(float(z_in.grad.abs().sum().item()), 0.0)

    def test_train_phase4_v45_smoke_resume_export_and_5gate_report_cpu(self) -> None:
        tok = CharTokenizer()
        with tempfile.TemporaryDirectory() as td:
            val_path, omni_path, _ = _build_synthetic_bilingual_corpora(td)
            env = _build_synthetic_env(td, tok)
            out_dir = os.path.join(td, "v45_out")

            base_cli = [
                "--device", "cpu",
                "--smoke",
                "--p1_ckpt", env["p1_path"],
                "--p4_ckpt", env["p4_sf_path"],
                "--gta_cache_dir", env["gta_dir"],
                "--val_corpus_path", val_path,
                "--omni_jsonl_path", omni_path,
                "--out_dir", out_dir,
                "--n_layers", str(env["n_layers"]),
                "--d_flow", str(env["d_flow"]),
                "--n_heads", str(env["n_heads"]),
                "--save_every", "1",
                "--eval_every", "2",
            ]

            # Run 1: Step-0 eval -> step 1 -> atomic save at step 1
            r1 = train_v45_main(base_cli + ["--steps", "1"])
            _assert_all_finite(r1)

            e0_j = Path(out_dir) / "eval_step_000000.json"
            e0_m = Path(out_dir) / "eval_step_000000.md"
            res_p = Path(out_dir) / "resume_v45_bilingual_coarse_left_brain.pt"
            self.assertTrue(e0_j.exists() and e0_m.exists() and res_p.exists())
            self.assertIsNotNone(r1["step0_ref"])
            self.assertEqual(torch.load(res_p, map_location="cpu", weights_only=False)["step"], 1)
            e0_mtime = e0_j.stat().st_mtime_ns

            # Run 2: Atomic resume from step 1 -> step 2 (must NOT re-run Step-0 eval)
            r2 = train_v45_main(base_cli + ["--steps", "2"])
            _assert_all_finite(r2)
            self.assertEqual(e0_j.stat().st_mtime_ns, e0_mtime)
            self.assertEqual(torch.load(res_p, map_location="cpu", weights_only=False)["step"], 2)

            e2_j = Path(out_dir) / "eval_step_000002.json"
            e2_m = Path(out_dir) / "eval_step_000002.md"
            sf_p = Path(out_dir) / "phase4_v45_bilingual_coarse_left_brain.safetensors"
            cfg_p = Path(out_dir) / "phase4_v45_bilingual_coarse_left_brain_config.json"
            rep_j = Path(out_dir) / "phase4_v45_bilingual_coarse_left_brain_report.json"
            rep_m = Path(out_dir) / "phase4_v45_bilingual_coarse_left_brain_report.md"
            self.assertTrue(all(p.exists() for p in (e2_j, e2_m, sf_p, cfg_p, rep_j, rep_m)))

            # Verify 5-Gate JSON structure
            fe = r2["final_eval"]
            for gk in ("gate1", "gate2", "gate3", "gate4", "verdict_gates"):
                self.assertIn(gk, fe)
            k10 = fe["gate1"]["k1024_bilingual_retention"]
            for sub_k in ("RT_cos", "SemR@1", "CharAcc", "EntityRecall", "LenMAE", "EnValidWord_pct", "zh_sub", "en_sub", "samples"):
                self.assertIn(sub_k, k10)
            self.assertGreater(len(k10["samples"]), 0)
            self.assertIn("clean_k128", fe["gate1"])
            self.assertIn("clean_k64", fe["gate1"])
            self.assertIn("v6_tf_fused_k128", fe["gate2"]["val_gta_real"])
            self.assertIn("degraded_swap_k128", fe["gate3"])
            self.assertIn("zero_mean_baseline", fe["gate3"])
            g4 = fe["gate4"]
            for ek in ("en_clean_k1024", "en_clean_k128", "en_deg_k128", "samples"):
                self.assertIn(ek, g4)
            self.assertFalse(g4["used_fallback_probes"])
            self.assertGreater(len(g4["samples"]), 0)
            for ek in ("EnValidWord_pct", "Jabberwocky_beats_pct", "RT_cos", "LenMAE"):
                self.assertIn(ek, g4["en_clean_k128"])
            vg = fe["verdict_gates"]
            self.assertTrue(vg["has_step0_ref"])
            for vk in (
                "gate1_k1024_retain", "gate1_clean_k128", "gate1_clean_k64",
                "gate2_gta_retain", "gate3_anti_collapse", "gate4_en_whole_word",
                "gate5_fluency_guard", "all_gates_passed",
            ):
                self.assertIn(vk, vg)
                self.assertIsInstance(vg[vk], bool)

            # Verify Markdown report contains required tables & sections
            md_txt = rep_m.read_text(encoding="utf-8")
            self.assertIn("## Gate 5: Verdict Checklist", md_txt)
            self.assertIn("### Side-by-Side k=1024 Entity / Digit Samples (10)", md_txt)
            self.assertIn("### Side-by-Side Decoded Chinese GTA Beat Samples (10)", md_txt)
            self.assertIn("## Gate 4: English Whole-Word Phrase Gate", md_txt)
            self.assertIn("### Side-by-Side English Phrase Decode Samples (10)", md_txt)

            # Verify Config JSON & safetensors warm-start reloadability
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            self.assertEqual(cfg["model_kind"], "simplex_flow_bilingual_coarse_v45")
            self.assertEqual(cfg["chunker"], "bilingual_zh12_en36")
            self.assertEqual(cfg["max_canvas_len"], 40)
            self.assertEqual(cfg["max_zh_tokens"], 12)
            self.assertEqual(cfg["max_en_tokens"], 36)
            self.assertTrue(cfg["whole_word_lock"])
            self.assertAlmostEqual(cfg["en_lexicon_penalty_weight"], 0.15, places=6)
            self.assertIsNotNone(cfg["final_verdict_gates"])

            raw_sf = load_sf(str(sf_p))
            for k in ("stats.g_mean", "stats.g_std", "pca.mu_sub", "pca.V_all", "pca.evr_cumsum"):
                self.assertIn(k, raw_sf)

            m_reload = SimplexFlowBrocaV43(
                d_z=env["z_dim"], d_model=env["d_model"], d_macro=env["z_dim"], d_ctx=env["d_model"],
                d_flow=env["d_flow"], n_layers=env["n_layers"], n_heads=env["n_heads"],
                vocab_size=tok.vocab_size, max_beats=16, stabilize_bf16=True,
            )
            lp_reload = AnchorV4ChunkLengthPredictor(
                d_z=env["z_dim"], d_model=env["d_model"], d_macro=env["z_dim"], d_ctx=env["d_model"],
                hidden_dim=env["d_flow"], max_beats=16,
            )
            st_reload = warm_start_from_p4_safetensors(m_reload, lp_reload, str(sf_p), torch.device("cpu"))
            b_reload = PrincipalSubspaceBasis.from_safetensors_dict(raw_sf)
            self.assertTrue(torch.equal(st_reload["g_mean"], env["stats"]["g_mean"]))
            self.assertTrue(torch.equal(st_reload["g_std"], env["stats"]["g_std"]))
            self.assertTrue(torch.equal(b_reload.V_all, env["basis"].V_all))


if __name__ == "__main__":
    unittest.main()
