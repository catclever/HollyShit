#!/usr/bin/env python3
"""Offline unit & integration tests for Phase 5 v5-1.6M Right-Brain Production Trainer (#101)."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest
from unittest import mock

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
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    AdaLNFlowResBlockV5,
    ClauseMambaBlockV5,
    DualRateMambaPlannerV5,
    FrozenKnowledgePool,
    ModeQuerySubspaceGeodesicHeadV5,
    PureZGodWhitenerV5,
    export_phase5_v5_safetensors,
    load_frozen_simplex_broca_v43,
    load_phase5_v5_right_brain,
)
from training.core.char_tokenizer import CharTokenizer
import training.train_phase5_v5_right_brain_cuda as trainer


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
    g_mean: torch.Tensor | None = None,
    g_std: torch.Tensor | None = None,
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

    gm = torch.linspace(-1.75, 1.75, d_z, dtype=torch.float32) if g_mean is None else g_mean.float()
    gs = torch.linspace(0.35, 1.85, d_z, dtype=torch.float32) if g_std is None else g_std.float()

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


def _write_synthetic_omni_and_50k(tmpdir: str) -> tuple[str, str, list[str], set[str]]:
    omni_path = os.path.join(tmpdir, "omni_tiny.jsonl")
    val_50k_path = os.path.join(tmpdir, "corpus_50k_tiny.jsonl")

    val_items = [
        ("qa", "请评估量子传感实验：", "量子纠缠第一句验证非局域关联。量子纠缠第二句推动高精传感落地。"),
        ("dialogue", "用户询问告警排查：", "GPT-4分析100℃传感器告警日志并给出步骤。"),
        ("code", "编写加法函数：", "def add_val(a, b): return a + b"),
        ("qa", "解释分布式定理：", "分布式系统在网络分区时需权衡一致性与可用性。"),
        ("dialogue", "用户咨询数据分析：", "先清洗原始业务表字段。再构建可复现特征流水线。"),
        ("code", "编写平方函数：", "def sq_val(x): return x * x"),
    ]
    val_targets = [t for _, _, t in val_items]
    val_forbidden_clauses = set(val_targets) | {
        "量子纠缠第一句验证非局域关联",
        "量子纠缠第二句推动高精传感落地",
        "先清洗原始业务表字段",
        "再构建可复现特征流水线",
    }

    train_50k_items = [
        ("qa", "热力学提问：", "热力学第一定律说明能量守恒不灭。"),
        ("qa", "光学提问：", "光在真空中传播速度约为每秒三十万公里。"),
        ("qa", "重复验证集过滤：", val_targets[3]),  # exact Val duplicate -> dedup_removed_50k
        ("dialogue", "客服对话1：", "您好，请问有什么可以帮您解决的技术问题？"),
        ("dialogue", "客服对话2：", "请提供服务器日志时间戳以便定位异常线程。"),
        ("code", "Python列表推导：", "squares = [i * i for i in range(8)]"),
        ("code", "Python字典过滤：", "clean = {k: v for k, v in data.items() if v}"),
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

    # Notice: `long_6sent_target` uses target-exclusive markers 【甲】【乙】【丙】【丁】【戊】【己】
    # that NEVER appear in `pure_prompt_6sent`, allowing strict #039 zero-target-token verification!
    pure_prompt_6sent = "PROMPT_ONLY_HEADER_ALPHA 请按六个步骤说明超导磁体冷却规程 PROMPT_ONLY_TAIL_OMEGA"
    long_6sent_target = (
        "【甲】第一步检查低温杜瓦真空夹层密封压强达标。"
        "【乙】第二步启动预冷液氮回路将腔体平稳降温。"
        "【丙】第三步切换液氦循环并监测临界超导转变电阻。"
        "【丁】第四步缓慢爬升励磁电流并校准霍尔探头零点。"
        "【戊】第五步锁定恒流电源闭环反馈增益防止失超。"
        "【己】第六步归档全部温度与磁场遥测曲线完成验收。"
    )
    dense_ascii_target = " ".join([f"step_{i}=compute_val({i})+offset_{i}" for i in range(14)])

    omni_records = [
        {"prompt": "完全重复验证集：", "target": f"  {val_targets[1]}  ", "domain": "dialogue"},
        {
            "prompt": "包含验证集单句泄漏：",
            "target": "量子纠缠第二句推动高精传感落地。随后附加一段全新的工业工程测试描述。",
            "domain": "qa",
        },
        {"prompt": pure_prompt_6sent, "target": long_6sent_target, "domain": "qa"},
        {"prompt": "生成长代码表达式：", "target": dense_ascii_target, "domain": "code"},
        {
            "prompt": "多句架构问答：",
            "target": "右脑慢钟负责句级语义罗盘规划。右脑快钟负责短拍节拍推进与油量表停拍。左脑在十二词元内非自回归落字。",
            "domain": "qa",
        },
    ]
    with open(omni_path, "w", encoding="utf-8") as of:
        for rec in omni_records:
            of.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return omni_path, val_50k_path, val_targets, val_forbidden_clauses


class TestTrainPhase5V5RightBrain1p6m(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261212)

    def test_bf16_bounded_adaln_mamba_and_turn_end_mask(self) -> None:
        # 1. Verify AdaLNFlowResBlockV5 zero-init & extreme 1e3 conditioning bounds
        blk = AdaLNFlowResBlockV5(hidden_dim=64, mlp_ratio=2)
        c_zero = torch.randn(4, 64)
        sh0, sc0, gt0 = blk.compute_modulation(c_zero)
        self.assertTrue(torch.allclose(sh0, torch.zeros_like(sh0)))
        self.assertTrue(torch.allclose(1.0 + sc0, torch.ones_like(sc0)))
        self.assertTrue(torch.allclose(gt0, torch.full_like(gt0, 0.625)))

        with torch.no_grad():
            nn.init.normal_(blk.ada_mod.weight, mean=0.0, std=0.15)
            nn.init.normal_(blk.ada_mod.bias, mean=0.0, std=0.10)

        c_moderate = torch.linspace(-2.0, 2.0, 8 * 64).view(8, 64)
        _, sc_mod, gt_mod = blk.compute_modulation(c_moderate)
        eff_mod = 1.0 + sc_mod
        self.assertTrue(bool((eff_mod > 0.5).all() and (eff_mod < 1.5).all()))
        self.assertTrue(bool((gt_mod > 0.25).all() and (gt_mod < 1.0).all()))

        c_extreme = torch.cat([torch.full((4, 64), 1e3), torch.full((4, 64), -1e3)], dim=0)
        _, sc_ext, gt_ext = blk.compute_modulation(c_extreme)
        eff_ext = 1.0 + sc_ext
        self.assertTrue(bool((eff_ext >= 0.5).all() and (eff_ext <= 1.5).all()))
        self.assertTrue(bool((gt_ext >= 0.25).all() and (gt_ext <= 1.0).all()))
        self.assertTrue(bool((gt_ext > 0.0).all()))
        out_ext = blk(torch.randn(8, 64), c_extreme)
        self.assertTrue(bool(torch.isfinite(out_ext).all()))

        # Also verify _SharedVelocityFieldV5.c_out_norm keeps AdaLN gate strictly inside (0.25, 1.0) even at cond=1e3
        head = ModeQuerySubspaceGeodesicHeadV5(
            d_z=64, cond_dim=64, hidden_dim=64, principal_rank=16, num_modes=4, num_layers=2
        )
        with torch.no_grad():
            nn.init.normal_(head.vel_net.blocks[0].ada_mod.weight, mean=0.0, std=0.20)
        c_fused_normed = head.vel_net.c_out_norm(
            head.vel_net.c_fuse(torch.full((4, 64), 1e3))
        )
        _, sc_vn, gt_vn = head.vel_net.blocks[0].compute_modulation(c_fused_normed)
        self.assertTrue(bool(((1.0 + sc_vn) > 0.5).all() and ((1.0 + sc_vn) < 1.5).all()))
        self.assertTrue(bool((gt_vn > 0.25).all() and (gt_vn < 1.0).all()))

        # 2. Verify ClauseMambaBlockV5 dt<=5.0 & A_log in [-6.0, 4.0] clamping in step() & forward() + BF16 AMP
        mamba_blk = ClauseMambaBlockV5(hidden_dim=64, d_state=8, expand=2)
        with torch.no_grad():
            mamba_blk.dt_proj.bias.fill_(80.0)
            mamba_blk.A_log.copy_(
                torch.linspace(-50.0, 50.0, mamba_blk.A_log.numel()).view_as(mamba_blk.A_log)
            )
            x_probe = torch.randn(3, 5, 64)
            u_p, _ = mamba_blk.in_proj(mamba_blk.norm(x_probe)).chunk(2, dim=-1)
            dt_raw_p, _, _ = torch.split(
                mamba_blk.x_proj(F.silu(u_p)),
                [mamba_blk.dt_rank, mamba_blk.d_state, mamba_blk.d_state],
                dim=-1,
            )
            dt_clamped = F.softplus(mamba_blk.dt_proj(dt_raw_p)).float().clamp(max=5.0)
            self.assertAlmostEqual(float(dt_clamped.max().item()), 5.0, places=5)

            y_fwd, st_fwd = mamba_blk(x_probe, return_state=True)
            st_cur = None
            ys_step = []
            for t in range(5):
                yt, st_cur = mamba_blk.step(x_probe[:, t, :], st_cur)
                ys_step.append(yt)
            y_step = torch.stack(ys_step, dim=1)
            self.assertTrue(bool(torch.isfinite(y_fwd).all() and torch.isfinite(st_fwd).all()))
            self.assertLess(float((y_fwd - y_step).abs().max().item()), 1e-5)

        # 3. Verify turn_ends_at_last_sent=False produces ZERO positive turn_stop targets on truncated 4-sent windows
        d_z = 64
        bsz, s_max, m_max = 4, 4, 2
        planner = DualRateMambaPlannerV5(
            d_z=d_z,
            d_mamba=64,
            cond_dim=64,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=1,
            num_micro_layers=1,
            num_flow_layers=2,
            train_ode_steps=2,
        )
        z_fit = math.sqrt(float(d_z)) * F.normalize(torch.randn(64, d_z), p=2, dim=-1)
        planner.whitener.fit(z_fit)

        ctx_z = z_fit[:bsz]
        sent_z = z_fit[bsz : bsz + bsz * s_max].view(bsz, s_max, d_z)
        sent_valid = torch.ones((bsz, s_max), dtype=torch.bool)
        beat_z = math.sqrt(float(d_z)) * F.normalize(
            torch.randn(bsz, s_max, m_max, d_z), p=2, dim=-1
        )
        beat_valid = torch.ones((bsz, s_max, m_max), dtype=torch.bool)

        loss_trunc, m_trunc = planner.compute_loss(
            ctx_z_raw=ctx_z,
            sent_macro_z_raw=sent_z,
            sent_valid=sent_valid,
            beat_z_raw=beat_z,
            beat_valid=beat_valid,
            turn_ends_at_last_sent=torch.zeros(bsz, dtype=torch.bool),
        )
        self.assertEqual(m_trunc["turn_stop_pos_targets"], 0.0)
        self.assertTrue(math.isfinite(float(loss_trunc.item())))

        loss_full, m_full = planner.compute_loss(
            ctx_z_raw=ctx_z,
            sent_macro_z_raw=sent_z,
            sent_valid=sent_valid,
            beat_z_raw=beat_z,
            beat_valid=beat_valid,
            turn_ends_at_last_sent=None,
        )
        self.assertEqual(m_full["turn_stop_pos_targets"], float(bsz))
        self.assertTrue(math.isfinite(float(loss_full.item())))

        loss_half, m_half = planner.compute_loss(
            ctx_z_raw=ctx_z,
            sent_macro_z_raw=sent_z,
            sent_valid=sent_valid,
            beat_z_raw=beat_z,
            beat_valid=beat_valid,
            turn_ends_at_last_sent=torch.tensor([True, False, True, False]),
        )
        self.assertEqual(m_half["turn_stop_pos_targets"], 2.0)

        # Verify CPU BF16 autocast forward + backward safety across full loss (including KB selector & cavity rollout)
        pool_bf16 = FrozenKnowledgePool.from_preencoded(
            span_z_wht=torch.randn(bsz, 3, d_z),
            span_valid=torch.ones((bsz, 3), dtype=torch.bool),
            span_tokens=torch.zeros((bsz, 3, 1, 1)),
            span_ids=torch.randint(40, 120, (bsz, 3, 6)),
            span_tok_mask=torch.ones((bsz, 3, 6), dtype=torch.bool),
        )
        beat_tgt_ids = torch.randint(40, 120, (bsz, s_max, m_max, 6))
        beat_tgt_mask = torch.ones((bsz, s_max, m_max, 6), dtype=torch.bool)
        planner.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss_bf16, _ = planner.compute_loss(
                ctx_z_raw=ctx_z,
                sent_macro_z_raw=sent_z,
                sent_valid=sent_valid,
                beat_z_raw=beat_z,
                beat_valid=beat_valid,
                knowledge_pool=pool_bf16,
                beat_target_ids=beat_tgt_ids,
                beat_target_mask=beat_tgt_mask,
                scheduled_cavity_rollout_prob=0.30,
                vocab_size=300,
                turn_ends_at_last_sent=torch.tensor([True, False, True, False]),
            )
        loss_bf16.backward()
        for name, p in planner.named_parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all()), msg=f"Non-finite BF16 grad in {name}")

    def test_omni_hierarchical_sampler_dedup_and_pure_prompt_kb(self) -> None:
        tokenizer = CharTokenizer()
        with tempfile.TemporaryDirectory() as tmpdir:
            omni_path, val_50k_path, val_targets, forbidden = _write_synthetic_omni_and_50k(tmpdir)
            sampler = trainer.OmniHierarchicalChainSampler(
                tokenizer=tokenizer,
                omni_jsonl_path=omni_path,
                val_corpus_path=val_50k_path,
                mix_50k_prob=0.25,
                max_sentences=4,
                max_beats_per_sent=8,
                max_kb_spans=12,
                kb_span_tokens=16,
                target_chunk_tokens=10,
                max_chunk_tokens=12,
                max_sent_chars=88,
                seed=42,
            )

            self.assertEqual(sampler.dedup_removed_omni_jsonl, 2)
            self.assertEqual(sampler.dedup_removed_50k, 1)
            self.assertEqual(sampler.dedup_removed, 3)
            self.assertGreaterEqual(len(sampler.train_50k_chained_pairs), 2)

            for _, raw_t in sampler.omni_pairs + sampler.train_50k_pairs + sampler.train_50k_chained_pairs:
                self.assertNotIn(raw_t.strip(), {v.strip() for v in val_targets})
                for fb in forbidden:
                    self.assertNotIn(fb, raw_t)

            # Verify lossless macro/micro decomposition on >8-beat dense ASCII target
            dense_txt = " ".join([f"step_{i}=compute_val({i})+offset_{i}" for i in range(14)])
            decomp = trainer.decompose_target_into_macro_and_beats(
                dense_txt, tokenizer, max_sent_chars=88, max_beats_per_sent=8
            )
            self.assertGreaterEqual(len(decomp), 2)
            self.assertEqual("".join(m for m, _ in decomp), dense_txt)
            for m_sent, beats in decomp:
                self.assertTrue(1 <= len(beats) <= 8)
                self.assertEqual("".join(beats), m_sent)

            # Sample large batch to verify both early (turn_ends=False) & tail (turn_ends=True, s_start>0) windows
            # and strict Graveyard #039 pure-prompt KB spans
            target_only_markers = {
                tok
                for mark in ("【", "】", "甲", "乙", "丙", "丁", "戊", "己")
                for tok in tokenizer.encode(mark, add_special_tokens=False)
            }
            saw_early_trunc = False
            saw_shifted_start = False
            saw_multi_sent = False

            batch = sampler.sample_chain_batch(batch_size=48, rng=random.Random(77))
            for b in range(48):
                n_s_b = int(batch["sent_valid"][b].sum().item())
                self.assertTrue(1 <= n_s_b <= 4)
                if n_s_b >= 2:
                    saw_multi_sent = True
                for s_i in range(n_s_b):
                    n_b_s = int(batch["beat_valid"][b, s_i].sum().item())
                    self.assertTrue(1 <= n_b_s <= 8)

                for ws in batch["window_sentences"][b]:
                    for fb in forbidden:
                        self.assertNotIn(fb, ws)

                prompt_b = batch["prompts"][b]
                prompt_tok_set = set(tokenizer.encode(prompt_b, add_special_tokens=False))
                valid_kb_toks = batch["kb_span_ids"][b][batch["kb_span_tok_mask"][b]].tolist()
                self.assertTrue(set(valid_kb_toks).issubset(prompt_tok_set))

                if "PROMPT_ONLY_HEADER_ALPHA" in prompt_b:
                    self.assertTrue(set(valid_kb_toks).isdisjoint(target_only_markers))
                    if batch["s_starts"][b] > 0:
                        saw_shifted_start = True
                        # Prior assistant turns entered ctx_text, yet ZERO target marker leaked into KB spans!
                        self.assertIn("【甲】", batch["ctx_texts"][b])
                        self.assertTrue(set(valid_kb_toks).isdisjoint(target_only_markers))
                    if not bool(batch["turn_ends_at_last_sent"][b].item()):
                        saw_early_trunc = True
                        self.assertEqual(n_s_b, 4)

            self.assertTrue(saw_multi_sent)
            self.assertTrue(saw_shifted_start)
            self.assertTrue(saw_early_trunc)

    def test_flattened_online_encoding_and_left_brain_whitener_lock(self) -> None:
        tokenizer = CharTokenizer()
        pad_id = int(tokenizer.pad_token_id)
        device = torch.device("cpu")
        encoder = _make_tiny_p1_encoder(tokenizer, d_z=64)

        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path, p4_path, left_gm, left_gs = _write_tiny_p1_and_p4_safetensors(tmpdir, encoder)
            omni_path, val_50k_path, _, _ = _write_synthetic_omni_and_50k(tmpdir)
            p1_bundle = trainer.load_frozen_phase1_v3_encoder(p1_path, device)
            left_bundle = load_frozen_simplex_broca_v43(p4_path, p1_bundle=p1_bundle, device=device)

            sampler = trainer.OmniHierarchicalChainSampler(
                tokenizer=tokenizer,
                omni_jsonl_path=omni_path,
                val_corpus_path=val_50k_path,
                max_sentences=4,
                max_beats_per_sent=8,
                max_kb_spans=8,
                kb_span_tokens=16,
                seed=42,
            )
            whitener = PureZGodWhitenerV5(d_z=64, principal_rank=16).to(device)
            out_dir = os.path.join(tmpdir, "wht_out")
            w_info = trainer.calibrate_or_load_whitener_v5(
                whitener=whitener,
                left_bundle=left_bundle,
                sampler=sampler,
                encoder=encoder,
                pad_id=pad_id,
                out_dir=out_dir,
                principal_stats_samples=32,
                batch_size=8,
                device=device,
                seed=42,
            )
            self.assertEqual(w_info["loaded_from_cache"], 0.0)
            self.assertEqual(float((whitener.g_mean.cpu() - left_gm).abs().max().item()), 0.0)
            self.assertEqual(float((whitener.g_std.cpu() - left_gs).abs().max().item()), 0.0)

            v_mat = whitener.principal_basis.cpu()
            ortho_err = float((v_mat.T @ v_mat - torch.eye(16)).abs().max().item())
            self.assertLess(ortho_err, 1e-5)

            # Verify cached reload preserves bit-exact Left-Brain lock & basis
            whitener_reload = PureZGodWhitenerV5(d_z=64, principal_rank=16).to(device)
            w_info_cached = trainer.calibrate_or_load_whitener_v5(
                whitener=whitener_reload,
                left_bundle=left_bundle,
                sampler=sampler,
                encoder=encoder,
                pad_id=pad_id,
                out_dir=out_dir,
                principal_stats_samples=32,
                batch_size=8,
                device=device,
                seed=42,
            )
            self.assertEqual(w_info_cached["loaded_from_cache"], 1.0)
            self.assertEqual(float((whitener_reload.g_mean.cpu() - left_gm).abs().max().item()), 0.0)
            self.assertEqual(float((whitener_reload.g_std.cpu() - left_gs).abs().max().item()), 0.0)
            self.assertTrue(torch.equal(whitener.principal_basis, whitener_reload.principal_basis))

            # Verify flattened valid-only encoding matches dense 1-by-1 per-item encoding to < 1e-5
            raw_batch = sampler.sample_chain_batch(batch_size=6, rng=random.Random(101))
            enc_fast = trainer.encode_hierarchical_batch(
                encoder=encoder,
                whitener=whitener,
                batch=raw_batch,
                pad_id=pad_id,
                device=device,
            )

            with torch.no_grad():
                for b in range(6):
                    cid = raw_batch["ctx_ids"][b : b + 1]
                    z_c = encoder.encode_dual(
                        cid, attention_mask=(cid != pad_id).float(), return_hidden=False
                    )["z_god"][0]
                    self.assertLess(float((enc_fast["ctx_z_raw"][b] - z_c).abs().max().item()), 1e-5)

                    for s in range(4):
                        if bool(raw_batch["sent_valid"][b, s].item()):
                            sid = raw_batch["sent_ids"][b, s].unsqueeze(0)
                            z_s = encoder.encode_dual(
                                sid, attention_mask=(sid != pad_id).float(), return_hidden=False
                            )["z_god"][0]
                            self.assertLess(
                                float((enc_fast["sent_macro_z_raw"][b, s] - z_s).abs().max().item()),
                                1e-5,
                            )
                        else:
                            self.assertEqual(
                                float(enc_fast["sent_macro_z_raw"][b, s].abs().max().item()), 0.0
                            )

                        for k in range(8):
                            is_vb = bool(
                                raw_batch["sent_valid"][b, s].item()
                                and raw_batch["beat_valid"][b, s, k].item()
                            )
                            if is_vb:
                                bid = raw_batch["beat_ids"][b, s, k].unsqueeze(0)
                                z_b = encoder.encode_dual(
                                    bid, attention_mask=(bid != pad_id).float(), return_hidden=False
                                )["z_god"][0]
                                self.assertLess(
                                    float((enc_fast["beat_z_raw"][b, s, k] - z_b).abs().max().item()),
                                    1e-5,
                                )
                            else:
                                self.assertEqual(
                                    float(enc_fast["beat_z_raw"][b, s, k].abs().max().item()), 0.0
                                )

                    for sp in range(8):
                        if bool(raw_batch["kb_span_valid"][b, sp].item()):
                            kid = raw_batch["kb_span_ids"][b, sp].unsqueeze(0)
                            z_k_raw = encoder.encode_dual(
                                kid, attention_mask=(kid != pad_id).float(), return_hidden=False
                            )["z_god"]
                            z_k_wht = whitener.whiten(z_k_raw)[0]
                            self.assertLess(
                                float(
                                    (
                                        enc_fast["knowledge_pool"].span_z_wht[b, sp] - z_k_wht
                                    ).abs().max().item()
                                ),
                                1e-5,
                            )
                        else:
                            self.assertEqual(
                                float(
                                    enc_fast["knowledge_pool"].span_z_wht[b, sp].abs().max().item()
                                ),
                                0.0,
                            )

    def test_end_to_end_mini_train_resume_eval_and_safetensors_roundtrip(self) -> None:
        tokenizer = CharTokenizer()
        encoder = _make_tiny_p1_encoder(tokenizer, d_z=64)

        with tempfile.TemporaryDirectory() as tmpdir:
            p1_path, p4_path, left_gm, left_gs = _write_tiny_p1_and_p4_safetensors(tmpdir, encoder)
            omni_path, val_50k_path, _, _ = _write_synthetic_omni_and_50k(tmpdir)
            out_dir = os.path.join(tmpdir, "out_p5_1p6m")

            common_cli = [
                "--p1_ckpt", p1_path,
                "--p4_ckpt", p4_path,
                "--omni_jsonl_path", omni_path,
                "--val_corpus_path", val_50k_path,
                "--batch_size", "2",
                "--grad_accum", "2",
                "--lr", "3e-4",
                "--min_lr", "2e-5",
                "--warmup_steps", "2",
                "--d_mamba", "64",
                "--cond_dim", "64",
                "--principal_rank", "16",
                "--num_modes", "4",
                "--num_macro_layers", "1",
                "--num_micro_layers", "1",
                "--num_flow_layers", "2",
                "--train_ode_steps", "2",
                "--max_sentences", "3",
                "--max_beats_per_sent", "4",
                "--max_kb_spans", "6",
                "--kb_span_tokens", "12",
                "--principal_stats_samples", "16",
                "--save_every", "2",
                "--first_eval_step", "2",
                "--eval_every", "2",
                "--eval_val_chains", "4",
                "--eval_closed_loop_prompts", "3",
                "--k_simplex_rerank", "2",
                "--out_dir", out_dir,
                "--device", "cpu",
                "--seed", "42",
            ]

            step2_snapshot = os.path.join(tmpdir, "resume_step2_snapshot.pt")
            orig_save_resume = trainer._save_resume_ckpt_v5

            def _hook_save_resume(*args, **kwargs):
                orig_save_resume(*args, **kwargs)
                st = kwargs.get("step", args[1] if len(args) > 1 else -1)
                r_path = kwargs.get("resume_path", args[0] if len(args) > 0 else "")
                if int(st) == 2 and os.path.isfile(r_path):
                    shutil.copy2(r_path, step2_snapshot)

            with mock.patch.object(trainer, "_save_resume_ckpt_v5", _hook_save_resume):
                rep4 = trainer.main(common_cli + ["--steps", "4"])

            self.assertEqual(rep4["final_eval"]["step"], 4)
            self.assertTrue(os.path.isfile(step2_snapshot))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "eval_step_000002.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "eval_step_000004.json")))

            # Restore step=2 checkpoint and resume cleanly from step=2 -> step=6
            resume_path = os.path.join(out_dir, "resume_phase5_v5_1p6m.pt")
            shutil.copy2(step2_snapshot, resume_path)

            orig_compute_loss = DualRateMambaPlannerV5.compute_loss
            loss_calls = {"count": 0}

            def _counted_loss(self_p, *a, **kw):
                loss_calls["count"] += 1
                return orig_compute_loss(self_p, *a, **kw)

            with mock.patch.object(DualRateMambaPlannerV5, "compute_loss", _counted_loss):
                rep6 = trainer.main(common_cli + ["--steps", "6"])

            # 4 remaining steps (3, 4, 5, 6) * grad_accum=2 == 8 micro-batches
            self.assertEqual(loss_calls["count"], 8)
            self.assertEqual(rep6["final_eval"]["step"], 6)

            eval6_json = os.path.join(out_dir, "eval_step_000006.json")
            eval6_md = os.path.join(out_dir, "eval_step_000006.md")
            rep_json = os.path.join(out_dir, "phase5_v5_1p6m_report.json")
            rep_md = os.path.join(out_dir, "phase5_v5_1p6m_report.md")
            sf_path = os.path.join(out_dir, "phase5_v5_right_brain_1p6m.safetensors")
            cfg_path = os.path.join(out_dir, "phase5_v5_right_brain_1p6m_config.json")
            basis_path = os.path.join(out_dir, "principal_basis_v5.pt")
            for req_file in (
                resume_path,
                eval6_json,
                eval6_md,
                rep_json,
                rep_md,
                sf_path,
                cfg_path,
                basis_path,
            ):
                self.assertTrue(os.path.isfile(req_file), msg=f"Missing artifact: {req_file}")

            sf_tensors = load_safetensors_file(sf_path)
            for req_buf in (
                "planner.whitener.g_mean",
                "planner.whitener.g_std",
                "planner.whitener.principal_basis",
                "planner.macro_flow_head.branch_load_ema",
                "planner.micro_flow_head.branch_load_ema",
            ):
                self.assertIn(req_buf, sf_tensors)

            loaded_sf = load_phase5_v5_right_brain(sf_path, device="cpu")
            loaded_pt = load_phase5_v5_right_brain(resume_path, device="cpu")
            self.assertEqual(loaded_sf["format"], "safetensors")
            self.assertEqual(loaded_pt["format"], "pt")
            self.assertAlmostEqual(
                loaded_sf["beat_stop_threshold"], rep6["beat_stop_threshold"], places=6
            )
            self.assertAlmostEqual(
                loaded_sf["turn_stop_threshold"], rep6["turn_stop_threshold"], places=6
            )

            planner_sf: DualRateMambaPlannerV5 = loaded_sf["planner"]
            planner_pt: DualRateMambaPlannerV5 = loaded_pt["planner"]
            self.assertFalse(planner_sf.training)
            self.assertEqual(float((planner_sf.whitener.g_mean - left_gm).abs().max().item()), 0.0)
            self.assertEqual(float((planner_sf.whitener.g_std - left_gs).abs().max().item()), 0.0)

            sd_sf = planner_sf.state_dict()
            sd_pt = planner_pt.state_dict()
            self.assertEqual(set(sd_sf.keys()), set(sd_pt.keys()))
            for k in sd_sf:
                self.assertTrue(
                    torch.equal(sd_sf[k], sd_pt[k]),
                    msg=f"Parameter/buffer mismatch between .safetensors and .pt on {k}",
                )

            # Also verify standalone export_phase5_v5_safetensors + bare .safetensors inference without JSON
            bare_dir = os.path.join(tmpdir, "bare_export")
            bare_sf, bare_cfg = export_phase5_v5_safetensors(
                bare_dir, planner_sf, filename_stem="custom_rb"
            )
            os.remove(bare_cfg)
            loaded_bare = load_phase5_v5_right_brain(bare_sf, device="cpu")
            for k in sd_sf:
                self.assertTrue(torch.equal(sd_sf[k], loaded_bare["planner"].state_dict()[k]))

    def test_real_098_safetensors_compatibility_smoke(self) -> None:
        real_p4_sf = os.path.join(
            _REPO_ROOT,
            "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors",
        )
        if not os.path.isfile(real_p4_sf):
            self.skipTest("Local #098 phase4_v43_simplex_1p6m.safetensors not present")

        left_bundle = load_frozen_simplex_broca_v43(real_p4_sf, p1_bundle=None, device="cpu")
        self.assertEqual(left_bundle["format"], "safetensors")
        broca: SimplexFlowBrocaV43 = left_bundle["broca"]
        self.assertEqual(int(broca.n_layers), 8)
        self.assertTrue(bool(broca.stabilize_bf16))
        self.assertEqual(tuple(left_bundle["stats"]["g_mean"].shape), (1024,))
        self.assertEqual(tuple(left_bundle["stats"]["g_std"].shape), (1024,))

        whitener = PureZGodWhitenerV5(d_z=1024, principal_rank=128)
        whitener.g_mean.copy_(left_bundle["stats"]["g_mean"])
        whitener.g_std.copy_(left_bundle["stats"]["g_std"])
        self.assertEqual(
            float((whitener.g_mean - left_bundle["stats"]["g_mean"]).abs().max().item()), 0.0
        )
        self.assertEqual(
            float((whitener.g_std - left_bundle["stats"]["g_std"]).abs().max().item()), 0.0
        )
        z_probe = 32.0 * F.normalize(torch.randn(4, 1024), p=2, dim=-1)
        z_raw_rt, z_wht_rt = whitener.to_left_brain_pair(whitener.whiten(z_probe))
        self.assertLess(float((z_raw_rt.norm(dim=-1) - 32.0).abs().max().item()), 1e-4)
        self.assertTrue(bool(torch.isfinite(z_wht_rt).all()))


if __name__ == "__main__":
    unittest.main()
