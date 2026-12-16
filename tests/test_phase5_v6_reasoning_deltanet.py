"""Offline unit tests for Phase 5 v6 Reasoning Pure-z_god Right Brain (`GatedDeltaNet` R1 + R2)."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from typing import Any, Dict, List
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import experiments.phase5_v6_reasoning.verify_reasoning_ablation as _e_v6
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    GatedDeltaNetBlockV6,
    GatedDeltaNetStreamV6,
    KnowledgeSelectorV5,
    LatentPromptPointerHeadV6,
    Phase5V6ReasoningPlanner,
    PromptCrossReadoutV6,
    SharedBeatRetrievalHeadV6,
    VALID_BACKBONE_MODES,
    build_clause_intact_knowledge_pool,
    export_phase5_v6_safetensors,
    load_phase5_v6_planner,
)


class _MockTinyTokenizer:
    pad_token_id = 256
    unk_token_id = 0
    vocab_size = 300

    @staticmethod
    def encode(text: str, add_special_tokens: bool = False) -> List[int]:
        _ = add_special_tokens
        return [int(b) for b in (text or "").encode("utf-8")]

    @staticmethod
    def decode(token_ids: List[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        raw = bytes([int(t) for t in token_ids if 0 <= int(t) < 256])
        return raw.decode("utf-8", errors="replace")


class _MockTinyP1Encoder(nn.Module):
    def __init__(self, vocab_size: int = 300, d_model: int = 64, z_dim: int = 64) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_z = int(z_dim)
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_z)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.emb(ids.clamp(0, self.vocab_size - 1)) * attention_mask.float().unsqueeze(-1)

    def encode_dual(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden: bool = False,
        center_subspace: bool = True,
    ) -> Dict[str, torch.Tensor]:
        _ = center_subspace
        m = attention_mask.float().unsqueeze(-1)
        h_tok = self.emb(ids.clamp(0, self.vocab_size - 1)) * m
        pooled = h_tok.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        z_raw = math.sqrt(float(self.d_z)) * F.normalize(
            self.proj(pooled), p=2, dim=-1, eps=1e-6
        )
        out: Dict[str, torch.Tensor] = {"z_god": z_raw}
        if return_hidden:
            out["h_tokens"] = h_tok
        return out


class TestPhase5V6ReasoningDeltaNet(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261214)

    def test_deltanet_step_vs_forward_and_key_overwrite(self) -> None:
        stream = GatedDeltaNetStreamV6(
            hidden_dim=64, num_layers=2, num_heads=4, d_k=16, d_v=16, ffn_hidden=128
        ).eval()
        bsz, seq_len = 3, 7
        x_seq = torch.randn(bsz, seq_len, 64)

        h_fwd, st_fwd = stream(x_seq, return_state=True)
        st_step = stream.init_state(bsz, x_seq.device)
        hs_step: List[torch.Tensor] = []
        for t in range(seq_len):
            h_t, st_step = stream.step(x_seq[:, t], st_step)
            hs_step.append(h_t)
        h_step_cat = torch.stack(hs_step, dim=1)
        self.assertLess(float((h_fwd - h_step_cat).abs().max().item()), 1e-5)
        for s_f, s_s in zip(st_fwd, st_step):
            self.assertLess(float((s_f - s_s).abs().max().item()), 1e-5)

        mask = torch.tensor(
            [
                [True, True, True, True, True, False, False],
                [True, True, True, False, False, False, False],
                [True, True, True, True, True, True, True],
            ]
        )
        _, st_masked = stream(x_seq, mask=mask, return_state=True)
        _, st_row1_trunc = stream(x_seq[1:2, :3], return_state=True)
        for sm, st_t in zip(st_masked, st_row1_trunc):
            self.assertLess(float((sm[1:2] - st_t).abs().max().item()), 1e-5)

        block = GatedDeltaNetBlockV6(hidden_dim=64, num_heads=4, d_k=16, d_v=16)
        st = block.init_state(batch_size=2, device=torch.device("cpu"))
        k_same = F.normalize(torch.randn(2, 4, 16), p=2, dim=-1)
        v_old = F.normalize(torch.randn(2, 4, 16), p=2, dim=-1)
        v_new = F.normalize(
            v_old - (v_old * torch.randn(2, 4, 16)).sum(-1, keepdim=True) * v_old + torch.randn(2, 4, 16),
            p=2,
            dim=-1,
        )
        v_new = F.normalize(v_new - 0.9 * (v_new * v_old).sum(dim=-1, keepdim=True) * v_old, p=2, dim=-1)

        alpha_hi = torch.full((2, 4, 1, 1), 0.98)
        beta_hi = torch.full((2, 4, 1), 0.999)
        _, st_after_old = block._delta_update_fp32(st, k_same, k_same, v_old, alpha_hi, beta_hi)
        out_after_new, _ = block._delta_update_fp32(
            st_after_old, k_same, k_same, v_new, alpha_hi, beta_hi
        )
        cos_to_new = float(F.cosine_similarity(out_after_new, v_new, dim=-1).mean().item())
        cos_to_old = float(F.cosine_similarity(out_after_new, v_old, dim=-1).mean().item())
        self.assertGreater(cos_to_new, 0.98)
        self.assertLess(abs(cos_to_old), 0.15)
        self.assertGreater(cos_to_new - abs(cos_to_old), 0.80)

    def test_arm_a_vs_arm_b_param_parity_and_no_self_attn_in_pure_arms(self) -> None:
        self.assertIn("gated_deltanet_pure_r2", VALID_BACKBONE_MODES)
        for d_mod in (128, 256):
            arm_a = Phase5V6ReasoningPlanner(
                backbone_mode="gated_deltanet_pure",
                d_z=1024,
                d_model=d_mod,
            )
            arm_b = Phase5V6ReasoningPlanner(
                backbone_mode="gated_deltanet_hybrid1",
                d_z=1024,
                d_model=d_mod,
            )
            arm_r2 = Phase5V6ReasoningPlanner(
                backbone_mode="gated_deltanet_pure_r2",
                d_z=1024,
                d_model=d_mod,
            )
            self.assertIsNone(arm_a.beat_retrieval_head)
            self.assertIsInstance(arm_b.beat_retrieval_head, SharedBeatRetrievalHeadV6)
            self.assertIsNone(arm_r2.beat_retrieval_head)
            self.assertIsInstance(arm_r2.prompt_bwd_stream, GatedDeltaNetStreamV6)
            self.assertIsNotNone(arm_r2.sel_hidden_proj)
            self.assertIsNotNone(arm_r2.selector_query_proj)
            self.assertEqual(arm_r2.selector_loss_weight, 0.85)
            self.assertEqual(arm_a.selector_loss_weight, 0.30)

            for pure_arm, label in ((arm_a, "Arm A"), (arm_r2, "Arm A R2")):
                self.assertFalse(
                    any(isinstance(m, nn.MultiheadAttention) for m in pure_arm.modules()),
                    msg=f"{label} must contain ZERO nn.MultiheadAttention modules",
                )
                self.assertFalse(
                    any(isinstance(m, SharedBeatRetrievalHeadV6) for m in pure_arm.modules()),
                    msg=f"{label} must contain ZERO SharedBeatRetrievalHeadV6 modules",
                )

            p_a = sum(p.numel() for p in arm_a.parameters())
            p_b = sum(p.numel() for p in arm_b.parameters())
            rel_diff = abs(p_b - p_a) / float(p_a)
            self.assertLess(
                rel_diff,
                0.02,
                msg=f"d_model={d_mod}: Arm A={p_a}, Arm B={p_b}, rel_diff={rel_diff:.4f} >= 0.02",
            )

    def test_39_and_40_memory_isolation_and_perm_invariance(self) -> None:
        d_z = 64
        d_model = 64
        bsz = 4
        s_cnt = 6
        l_span = 5

        span_z_wht = torch.randn(bsz, s_cnt, d_z)
        span_valid = torch.ones((bsz, s_cnt), dtype=torch.bool)
        span_valid[:, -1] = False
        span_tokens = torch.randn(bsz, s_cnt, l_span, d_model)
        span_ids = torch.randint(10, 200, (bsz, s_cnt, l_span))
        span_tok_mask = torch.ones((bsz, s_cnt, l_span), dtype=torch.bool)

        with self.assertRaises(ValueError):
            FrozenKnowledgePool.from_preencoded(
                span_z_wht=span_z_wht,
                span_valid=span_valid,
                span_tokens=span_tokens,
                span_ids=span_ids,
                span_tok_mask=span_tok_mask,
                source_tag="self_generated",
            )

        pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=span_z_wht,
            span_valid=span_valid,
            span_tokens=span_tokens,
            span_ids=span_ids,
            span_tok_mask=span_tok_mask,
        )
        selector = KnowledgeSelectorV5(d_z=d_z, d_sel=32)
        readout_r1 = PromptCrossReadoutV6(d_model=d_model, d_z=d_z, num_heads=4, use_ctx_h=False)
        readout_r2 = PromptCrossReadoutV6(d_model=d_model, d_z=d_z, num_heads=4, use_ctx_h=True)

        for ro in (readout_r1, readout_r2):
            for n, _ in list(ro.named_parameters()) + list(ro.named_buffers()):
                self.assertNotIn("pos", n.lower())

        q_state = torch.randn(bsz, d_model)
        z_macro = torch.randn(bsz, d_z)
        z_chunk = torch.randn(bsz, d_z)
        p_u = F.normalize(torch.randn(bsz, s_cnt, d_z), p=2, dim=-1)
        p_ctx_h = torch.randn(bsz, s_cnt, d_model)
        p_role = torch.tensor([[0, 0, 0, 1, 0, 0]] * bsz, dtype=torch.long)
        p_mask = span_valid.clone()

        sc_0 = selector.score_spans(z_macro, z_chunk, pool)
        r1_0, attn1_0 = readout_r1(q_state, p_u, p_role, p_mask)
        r2_0, attn2_0 = readout_r2(q_state, p_u, p_role, p_mask, prompt_ctx_h=p_ctx_h)

        for seed_p in (11, 29, 73):
            perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(seed_p))
            inv_perm = torch.argsort(perm)
            pool_p = FrozenKnowledgePool.from_preencoded(
                span_z_wht=span_z_wht[:, perm],
                span_valid=span_valid[:, perm],
                span_tokens=span_tokens[:, perm],
                span_ids=span_ids[:, perm],
                span_tok_mask=span_tok_mask[:, perm],
            )
            sc_p = selector.score_spans(z_macro, z_chunk, pool_p)
            self.assertLess(
                float((sc_0["span_probs"] - sc_p["span_probs"][:, inv_perm]).abs().max().item()),
                1e-6,
            )

            r1_p, attn1_p = readout_r1(q_state, p_u[:, perm], p_role[:, perm], p_mask[:, perm])
            self.assertLess(float((r1_0 - r1_p).abs().max().item()), 1e-6)
            self.assertLess(float((attn1_0 - attn1_p[:, inv_perm]).abs().max().item()), 1e-6)

            r2_p, attn2_p = readout_r2(
                q_state,
                p_u[:, perm],
                p_role[:, perm],
                p_mask[:, perm],
                prompt_ctx_h=p_ctx_h[:, perm],
            )
            self.assertLess(float((r2_0 - r2_p).abs().max().item()), 1e-6)
            self.assertLess(float((attn2_0 - attn2_p[:, inv_perm]).abs().max().item()), 1e-6)

    def test_clause_intact_pool_preserves_entity_action_value_clauses(self) -> None:
        from training.core.char_tokenizer import CharTokenizer

        tok = CharTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=tok.vocab_size, d_model=64, z_dim=64).eval()
        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_pure_r2",
            d_z=64,
            d_model=64,
            principal_rank=16,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
        )
        planner.whitener.fit(math.sqrt(64.0) * F.normalize(torch.randn(64, 64), p=2, dim=-1))

        prompt = (
            "曜石光电负责执行回滚，指标为535；"
            "节点Vega负责部署镜像，指标为175；"
            "缓存Sigma负责清理缓存，指标为295。"
            "请问曜石光电实际采取了什么措施及数值？"
        )
        with self.assertRaises(ValueError):
            build_clause_intact_knowledge_pool(
                prompt_texts=[prompt],
                external_knowledge_texts=None,
                encoder=enc,
                tokenizer=tok,
                whitener=planner.whitener,
                device=torch.device("cpu"),
                source_tag="self_generated",
            )

        pool = build_clause_intact_knowledge_pool(
            prompt_texts=[prompt],
            external_knowledge_texts=None,
            encoder=enc,
            tokenizer=tok,
            whitener=planner.whitener,
            device=torch.device("cpu"),
            max_span_tokens=28,
            source_tag="turn_start_frozen",
        )
        decoded_spans: List[str] = []
        for s_idx in range(pool.span_valid.size(1)):
            if pool.span_valid[0, s_idx]:
                ids = pool.span_ids[0, s_idx][pool.span_tok_mask[0, s_idx]].tolist()
                decoded_spans.append(tok.decode(ids, skip_special_tokens=True))

        self.assertEqual(len(decoded_spans), 4)
        self.assertTrue(any(("曜石光电" in sp and "535" in sp) for sp in decoded_spans))
        self.assertTrue(any(("节点Vega" in sp and "175" in sp) for sp in decoded_spans))
        self.assertTrue(any(("缓存Sigma" in sp and "295" in sp) for sp in decoded_spans))

    def test_r2_bidirectional_prompt_and_r_prev_gradient_flow(self) -> None:
        d_z = 64
        d_model = 64
        vocab_size = 300
        bsz = 4

        z_fit = math.sqrt(float(d_z)) * F.normalize(torch.randn(64, d_z), p=2, dim=-1)
        p_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, 4, d_z), p=2, dim=-1)
        p_role = torch.tensor([[0, 0, 0, 1]] * bsz, dtype=torch.long)
        p_mask = torch.ones((bsz, 4), dtype=torch.bool)
        need_think = torch.tensor([1.0, 1.0, 1.0, 1.0])
        th_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, 2, d_z), p=2, dim=-1)
        th_val = torch.ones((bsz, 2), dtype=torch.bool)
        ans_macro_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, 1, d_z), p=2, dim=-1)
        ans_sent_val = torch.ones((bsz, 1), dtype=torch.bool)
        ans_beat_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, 1, 2, d_z), p=2, dim=-1)
        ans_beat_val = torch.ones((bsz, 1, 2), dtype=torch.bool)
        pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=torch.randn(bsz, 4, d_z),
            span_valid=torch.ones((bsz, 4), dtype=torch.bool),
            span_tokens=torch.randn(bsz, 4, 5, d_z),
            span_ids=torch.randint(40, 120, (bsz, 4, 5)),
            span_tok_mask=torch.ones((bsz, 4, 5), dtype=torch.bool),
        )
        ans_tids = torch.randint(40, 120, (bsz, 1, 2, 5))
        ans_tmask = torch.ones((bsz, 1, 2, 5), dtype=torch.bool)

        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_pure_r2",
            d_z=d_z,
            d_model=d_model,
            cond_dim=d_model,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=1,
            num_micro_layers=1,
            num_flow_layers=2,
            train_ode_steps=2,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
        )
        planner.whitener.fit(z_fit)

        # Two steps so zero-init selector_query_proj propagates gradient into sel_hidden_proj on step 2
        opt = torch.optim.AdamW(planner.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss, _ = planner.compute_loss(
                prompt_beat_z_raw=p_z,
                prompt_beat_role=p_role,
                prompt_beat_mask=p_mask,
                need_think=need_think,
                think_beat_z_raw=th_z,
                think_beat_valid=th_val,
                ans_sent_macro_z_raw=ans_macro_z,
                ans_sent_valid=ans_sent_val,
                ans_beat_z_raw=ans_beat_z,
                ans_beat_valid=ans_beat_val,
                knowledge_pool=pool,
                ans_beat_target_ids=ans_tids,
                ans_beat_target_mask=ans_tmask,
                vocab_size=vocab_size,
            )
            loss.backward()
            opt.step()

        # Verify non-zero gradients in Bi-GatedDeltaNet, ctx readout proj, selector adapter, and r_prev slice
        opt.zero_grad(set_to_none=True)
        loss2, _ = planner.compute_loss(
            prompt_beat_z_raw=p_z,
            prompt_beat_role=p_role,
            prompt_beat_mask=p_mask,
            need_think=need_think,
            think_beat_z_raw=th_z,
            think_beat_valid=th_val,
            ans_sent_macro_z_raw=ans_macro_z,
            ans_sent_valid=ans_sent_val,
            ans_beat_z_raw=ans_beat_z,
            ans_beat_valid=ans_beat_val,
            knowledge_pool=pool,
            ans_beat_target_ids=ans_tids,
            ans_beat_target_mask=ans_tmask,
            vocab_size=vocab_size,
        )
        loss2.backward()

        assert planner.prompt_bwd_stream is not None
        assert planner.prompt_bi_proj is not None
        assert planner.sel_hidden_proj is not None
        assert planner.selector_query_proj is not None
        bwd_grad_norm = sum(
            float(p.grad.abs().sum().item())
            for p in planner.prompt_bwd_stream.parameters()
            if p.grad is not None
        )
        self.assertGreater(bwd_grad_norm, 0.0)
        sel_hid_grad_norm = sum(
            float(p.grad.abs().sum().item())
            for p in planner.sel_hidden_proj.parameters()
            if p.grad is not None
        )
        self.assertGreater(sel_hid_grad_norm, 0.0)

        # Verify r_prev_prompt slice inside micro_in_proj receives gradient
        micro_in_linear = planner.micro_in_proj[1]
        assert isinstance(micro_in_linear, nn.Linear)
        assert micro_in_linear.weight.grad is not None
        r_prev_start = 2 * d_z + 2 * d_model
        r_prev_slice_grad = float(
            micro_in_linear.weight.grad[:, r_prev_start : r_prev_start + d_model].abs().sum().item()
        )
        self.assertGreater(r_prev_slice_grad, 0.0)

    def test_compute_loss_backward_and_closed_loop_smoke(self) -> None:
        d_z = 64
        d_model = 64
        vocab_size = 300
        bsz = 4
        m_p = 4
        t_th = 3
        s_max = 2
        m_max = 2

        z_fit = math.sqrt(float(d_z)) * F.normalize(torch.randn(96, d_z), p=2, dim=-1)
        p_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, m_p, d_z), p=2, dim=-1)
        p_role = torch.tensor([[0, 0, 0, 1]] * bsz, dtype=torch.long)
        p_mask = torch.ones((bsz, m_p), dtype=torch.bool)
        need_think = torch.tensor([0.0, 1.0, 0.0, 1.0])
        th_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, t_th, d_z), p=2, dim=-1)
        th_val = torch.tensor(
            [
                [False, False, False],
                [True, True, True],
                [False, False, False],
                [True, True, False],
            ]
        )
        ans_macro_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, s_max, d_z), p=2, dim=-1)
        ans_sent_val = torch.tensor([[True, False], [True, True], [True, False], [True, True]])
        ans_beat_z = math.sqrt(float(d_z)) * F.normalize(
            torch.randn(bsz, s_max, m_max, d_z), p=2, dim=-1
        )
        ans_beat_val = torch.tensor(
            [
                [[True, False], [False, False]],
                [[True, True], [True, False]],
                [[True, True], [False, False]],
                [[True, False], [True, True]],
            ]
        )
        pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=torch.randn(bsz, 4, d_z),
            span_valid=torch.ones((bsz, 4), dtype=torch.bool),
            span_tokens=torch.randn(bsz, 4, 5, d_z),
            span_ids=torch.randint(40, 120, (bsz, 4, 5)),
            span_tok_mask=torch.ones((bsz, 4, 5), dtype=torch.bool),
        )
        ans_tids = torch.randint(40, 120, (bsz, s_max, m_max, 5))
        ans_tmask = torch.ones((bsz, s_max, m_max, 5), dtype=torch.bool)

        tok = _MockTinyTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=vocab_size, d_model=d_z, z_dim=d_z).eval()
        tok_unit = F.normalize(enc.emb.weight.detach().float(), dim=-1)
        broca = SimplexFlowBrocaV43(
            d_z=d_z,
            d_model=d_z,
            d_macro=d_z,
            d_ctx=d_z,
            d_flow=32,
            d_ptr=16,
            n_layers=1,
            n_heads=2,
            vocab_size=vocab_size,
            max_beats=16,
            tok_emb_unit=tok_unit,
            stabilize_bf16=True,
        ).eval()
        lp = AnchorV4ChunkLengthPredictor(
            d_z=d_z, d_model=d_z, d_macro=d_z, d_ctx=d_z, hidden_dim=32, max_beats=16
        ).eval()
        lb_bundle = {
            "broca": broca,
            "length_predictor": lp,
            "config": {"warm_start_t": 0.35, "max_canvas_len": 8, "canvas_margin": 2},
        }

        for arm in VALID_BACKBONE_MODES:
            planner = Phase5V6ReasoningPlanner(
                backbone_mode=arm,
                d_z=d_z,
                d_model=d_model,
                cond_dim=d_model,
                principal_rank=16,
                num_modes=4,
                num_macro_layers=1,
                num_micro_layers=1,
                num_flow_layers=2,
                train_ode_steps=2,
                deltanet_heads=4,
                deltanet_d_k=16,
                deltanet_d_v=16,
                hybrid_attn_dim=32,
                d_sel=32,
            )
            planner.whitener.fit(z_fit)
            opt = torch.optim.AdamW(planner.parameters(), lr=1e-3)

            for step in range(2):
                opt.zero_grad(set_to_none=True)
                loss, metrics = planner.compute_loss(
                    prompt_beat_z_raw=p_z,
                    prompt_beat_role=p_role,
                    prompt_beat_mask=p_mask,
                    need_think=need_think,
                    think_beat_z_raw=th_z,
                    think_beat_valid=th_val,
                    ans_sent_macro_z_raw=ans_macro_z,
                    ans_sent_valid=ans_sent_val,
                    ans_beat_z_raw=ans_beat_z,
                    ans_beat_valid=ans_beat_val,
                    knowledge_pool=pool,
                    ans_beat_target_ids=ans_tids,
                    ans_beat_target_mask=ans_tmask,
                    scheduled_cavity_rollout_prob=0.25 if step == 1 else 0.0,
                    vocab_size=vocab_size,
                )
                self.assertTrue(math.isfinite(float(loss.item())), msg=f"{arm} step {step} non-finite")
                self.assertIn("loss_need_think", metrics)
                self.assertIn("loss_think_stop", metrics)
                self.assertIn("loss_selector", metrics)
                loss.backward()
                for n, p in planner.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(
                            bool(torch.isfinite(p.grad).all()),
                            msg=f"{arm} non-finite grad on {n}",
                        )
                opt.step()

            roll_nat = planner.rollout_reasoning_closed_loop(
                prompt_texts=["A调用B；B状态过载。请查询A状态？", "什么是哈希表？"],
                left_brain_bundle=lb_bundle,
                encoder=enc,
                tokenizer=tok,
                force_zero_think=False,
                need_think_threshold=0.0,
                max_think_beats=2,
                max_ans_sentences=1,
                max_ans_beats_per_sent=2,
                max_ans_total_beats=2,
                k_simplex_candidates=2,
                num_rounds=2,
                ode_steps_per_round=2,
                flow_steps=2,
            )
            roll_f0 = planner.rollout_reasoning_closed_loop(
                prompt_texts=["A调用B；B状态过载。请查询A状态？", "什么是哈希表？"],
                left_brain_bundle=lb_bundle,
                encoder=enc,
                tokenizer=tok,
                force_zero_think=True,
                max_think_beats=2,
                max_ans_sentences=1,
                max_ans_beats_per_sent=2,
                max_ans_total_beats=2,
                k_simplex_candidates=2,
                num_rounds=2,
                ode_steps_per_round=2,
                flow_steps=2,
            )
            self.assertEqual(len(roll_nat["natural_texts"]), 2)
            self.assertGreaterEqual(min(roll_nat["actual_think_beats"]), 1)
            self.assertLessEqual(max(roll_nat["actual_think_beats"]), 2)
            self.assertEqual(roll_f0["actual_think_beats"], [0, 0])
            self.assertIn("pool_span_ids", roll_nat)
            self.assertTrue(len(roll_nat["beat_traces"]) >= 1)
            self.assertIn("sink_prob", roll_nat["beat_traces"][0])
            self.assertIn("span_probs", roll_nat["beat_traces"][0])
            self.assertIn("active_ids", roll_nat["beat_traces"][0])
            for txt in roll_nat["natural_texts"] + roll_f0["natural_texts"]:
                self.assertNotIn("\ufffd", txt)

    def test_ablation_dataset_arms_cli_and_observable_metrics(self) -> None:
        tok = _MockTinyTokenizer()
        train_items, val_items = _e_v6.generate_reasoning_ablation_splits(
            tokenizer=tok, n_train=60, n_val=30, corpus_path=None, seed=123
        )
        _e_v6.assert_train_val_disjoint(train_items, val_items)

        g1_positions = [
            it["eval_meta"]["target_pos"]
            for it in train_items
            if it["family"] == "gate1_multi_entity"
        ]
        self.assertEqual(len(g1_positions), 12)
        self.assertEqual(g1_positions.count(0), 4)
        self.assertEqual(g1_positions.count(1), 4)
        self.assertEqual(g1_positions.count(2), 4)

        g2a_items = [it for it in val_items if it["family"] == "gate2a_multi_hop"]
        g2a_chains = [it["eval_meta"]["target_chain"] for it in g2a_items]
        self.assertEqual(len(g2a_chains), 6)
        self.assertEqual(g2a_chains.count(0), 3)
        self.assertEqual(g2a_chains.count(1), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            rc = _e_v6.main(
                [
                    "--smoke_test",
                    "--arms",
                    "gated_deltanet_pure,gated_deltanet_pure_r2",
                    "--seeds",
                    "42,43",
                    "--data_seed",
                    "42",
                    "--steps",
                    "4",
                    "--batch_size",
                    "4",
                    "--d_model",
                    "128",
                    "--train_items",
                    "20",
                    "--val_items",
                    "15",
                    "--out_dir",
                    tmpdir,
                ]
            )
            self.assertEqual(rc, 0)
            rep_json = os.path.join(tmpdir, "phase5_v6_reasoning_ablation_report.json")
            rep_md = os.path.join(tmpdir, "phase5_v6_reasoning_ablation_report.md")
            self.assertTrue(os.path.isfile(rep_json))
            self.assertTrue(os.path.isfile(rep_md))
            with open(rep_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            with open(rep_md, "r", encoding="utf-8") as f:
                md_text = f.read()

            self.assertEqual(
                data["evaluated_arms"],
                ["gated_deltanet_pure", "gated_deltanet_pure_r2"],
            )
            self.assertEqual(data["seeds"], [42, 43])
            self.assertEqual(data["data_seed"], 42)
            self.assertEqual(data["closed_loop_per_family"], 32)
            self.assertIn(
                data["decision"]["winner"],
                ("gated_deltanet_pure", "gated_deltanet_pure_r2", "tie"),
            )
            self.assertIn("zero_param_baselines", data)
            for space in ("raw", "wht"):
                self.assertIn(space, data["zero_param_baselines"])
                for fam in _e_v6.GATED_FAMILIES:
                    bl = data["zero_param_baselines"][space][fam]
                    for key in ("B0_r1", "B0_cos_tgt", "B1_r1", "B1_cos_tgt", "B2_r1", "B2_cos_tgt"):
                        self.assertIn(key, bl)
            self.assertIn("Zero-Parameter Baselines", md_text)
            self.assertIn("B0 copy-best-fact", md_text)
            self.assertIn("Gate 5 Paraphrase", md_text)

            for arm in ("gated_deltanet_pure", "gated_deltanet_pure_r2"):
                ev = data["arms"][arm]["eval"]
                ci = data["arms"][arm]["ci"]
                self.assertIn("cos_tgt_wht", ev["gate1_latent"])
                self.assertIn("cos_tgt_raw", ev["gate1_latent"])
                self.assertIn("multihop_cos_tgt_wht", ev["gate2_latent"])
                self.assertIn("multihop_cos_tgt_raw", ev["gate2_latent"])
                self.assertIn("r1_wht", ev["gate5_latent"])
                self.assertIn("cos_tgt_wht", ev["gate5_latent"])
                self.assertIn(_e_v6.PRIMARY_CI_KEY, ci)
                self.assertEqual(len(ci[_e_v6.PRIMARY_CI_KEY]["per_seed"]), 2)
                sel = ev["selector_latent"]
                self.assertIn("selector_top1_hit_rate", sel)
                self.assertIn("selector_top6_recall", sel)
                self.assertIn("mean_sink_prob", sel)
                self.assertIn("a_active_target_coverage", sel)

    def test_gate2a_redesign_and_gate5_paraphrase_contracts(self) -> None:
        tok = _MockTinyTokenizer()
        train_items, val_items = _e_v6.generate_reasoning_ablation_splits(
            tokenizer=tok, n_train=100, n_val=80, corpus_path=None, seed=42
        )
        _e_v6.assert_train_val_disjoint(train_items, val_items)

        # Gate 2A: no path entities in answer or distractor; distractor differs ONLY in terminal state
        g2a_val = [it for it in val_items if it["family"] == "gate2a_multi_hop"]
        self.assertEqual(len(g2a_val), 16)
        self.assertEqual(sum(1 for it in g2a_val if it["eval_meta"]["target_state_last"]), 8)
        for it in g2a_val:
            meta = it["eval_meta"]
            src = meta["target_ent"]
            t_st = meta["target_state"]
            o_st = meta["other_state"]
            ans = it["ans_text"]
            self.assertEqual(len(it["distractor_texts"]), 1)
            dist = it["distractor_texts"][0]
            self.assertEqual(ans, f"{src}最终状态为{t_st}。")
            self.assertEqual(dist, f"{src}最终状态为{o_st}。")
            for mid in meta["path"][1:] + meta["other_path"]:
                self.assertNotIn(mid, ans)
                self.assertNotIn(mid, dist)
            # Think beats end with terminal state of the target chain's last node
            self.assertTrue(it["think_beats"][-1].endswith(f"{meta['path'][-1]}状态为{t_st}。"))

        # Gate 5: paraphrase answer not verbatim in prompt; distractors use same template
        g5_val = [it for it in val_items if it["family"] == "gate5_paraphrase"]
        self.assertEqual(len(g5_val), 16)
        for it in g5_val:
            meta = it["eval_meta"]
            ans = it["ans_text"]
            expected = _e_v6.PARAPHRASE_ANSWER_TEMPLATE.format(
                ent=meta["target_ent"], val=meta["target_val"], act=meta["target_act"]
            )
            self.assertEqual(ans, expected)
            self.assertNotIn(ans, it["prompt_text"])
            self.assertEqual(len(it["distractor_texts"]), 2)
            for d_txt in it["distractor_texts"]:
                self.assertIn("的数值是", d_txt)
                self.assertIn("，它的工作是", d_txt)
                self.assertNotIn(meta["target_ent"], d_txt)
            # Closed-loop scorer handles gate5_paraphrase
            sc_ok = _e_v6._score_closed_loop_item(it, ans)
            self.assertTrue(sc_ok["hit"])
            self.assertTrue(sc_ok["full_hit"])
            self.assertFalse(sc_ok["leak"])
            sc_leak = _e_v6._score_closed_loop_item(it, it["distractor_texts"][0])
            self.assertFalse(sc_leak["hit"])
            self.assertTrue(sc_leak["leak"])

    def test_zero_param_baselines_bootstrap_ci_and_decision_rule(self) -> None:
        args_default = _e_v6.parse_args([])
        self.assertEqual(args_default.closed_loop_per_family, 32)
        self.assertEqual(args_default.data_seed, 42)
        self.assertEqual(args_default.n_boot, 1000)

        tok = _MockTinyTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=tok.vocab_size, d_model=64, z_dim=64).eval()
        _, val_items = _e_v6.generate_reasoning_ablation_splits(
            tokenizer=tok, n_train=25, n_val=20, corpus_path=None, seed=42
        )
        val_enc = _e_v6.preencode_reasoning_split(val_items, enc, tok, device=torch.device("cpu"))
        zb = _e_v6.compute_zero_param_baselines(val_enc)
        for fam in _e_v6.GATED_FAMILIES:
            self.assertIn(fam, zb)
            for k in ("B0_r1", "B1_r1", "B2_r1"):
                self.assertGreaterEqual(zb[fam][k], 0.0)
                self.assertLessEqual(zb[fam][k], 1.0)

        ci_res = _e_v6.bootstrap_mean_ci([0.0, 1.0, 1.0, 0.0, 1.0, 1.0], n_boot=500, seed=7)
        self.assertLessEqual(ci_res["ci_lo"], ci_res["mean"])
        self.assertLessEqual(ci_res["mean"], ci_res["ci_hi"])
        self.assertEqual(ci_res["n"], 6)

        # Decision rule: non-overlapping CIs -> winner
        dec_win = _e_v6.decide_winner_arm(
            {
                "gated_deltanet_pure": {
                    "ci": {_e_v6.PRIMARY_CI_KEY: {"mean": 0.60, "ci_lo": 0.52, "ci_hi": 0.68}},
                    "eval": {"closed_loop": {"gate2_combined_natural_acc": 1.0}},
                },
                "gated_deltanet_pure_r2": {
                    "ci": {_e_v6.PRIMARY_CI_KEY: {"mean": 0.85, "ci_lo": 0.79, "ci_hi": 0.91}},
                    "eval": {"closed_loop": {"gate2_combined_natural_acc": 0.0}},
                },
            }
        )
        self.assertEqual(dec_win["winner"], "gated_deltanet_pure_r2")

        # Decision rule: overlapping CIs -> tie even if closed-loop differs wildly
        dec_tie = _e_v6.decide_winner_arm(
            {
                "gated_deltanet_pure": {
                    "ci": {_e_v6.PRIMARY_CI_KEY: {"mean": 0.72, "ci_lo": 0.65, "ci_hi": 0.79}},
                    "eval": {"closed_loop": {"gate2_combined_natural_acc": 0.10}},
                },
                "gated_deltanet_hybrid1": {
                    "ci": {_e_v6.PRIMARY_CI_KEY: {"mean": 0.76, "ci_lo": 0.69, "ci_hi": 0.83}},
                    "eval": {"closed_loop": {"gate2_combined_natural_acc": 0.95}},
                },
            }
        )
        self.assertEqual(dec_tie["winner"], "tie")
        self.assertEqual(dec_tie["preferred_on_tie"], "gated_deltanet_pure")

    def test_ptrgen_zero_self_attn_and_clean_unidirectional_config(self) -> None:
        self.assertIn("gated_deltanet_ptrgen", VALID_BACKBONE_MODES)
        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_ptrgen",
            d_z=128,
            d_model=128,
            principal_rank=32,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
            d_ptr=64,
        )
        self.assertIsNone(planner.beat_retrieval_head)
        self.assertIsNone(planner.prompt_bwd_stream)
        self.assertFalse(planner.uses_bidirectional_prompt)
        self.assertTrue(planner.uses_r_prev_feedback)
        self.assertTrue(planner.uses_selector_hidden_adapter)
        self.assertTrue(planner.uses_selector_onpolicy_jitter)
        self.assertTrue(planner.uses_clause_intact_pool)
        self.assertTrue(planner.uses_latent_pointer)
        self.assertIsInstance(planner.prompt_pointer_head, LatentPromptPointerHeadV6)
        assert planner.prompt_readout is not None
        self.assertFalse(planner.prompt_readout.use_ctx_h)
        self.assertFalse(
            any(isinstance(m, nn.MultiheadAttention) for m in planner.modules()),
            msg="gated_deltanet_ptrgen must contain ZERO nn.MultiheadAttention modules",
        )
        self.assertFalse(
            any(isinstance(m, SharedBeatRetrievalHeadV6) for m in planner.modules()),
            msg="gated_deltanet_ptrgen must contain ZERO SharedBeatRetrievalHeadV6 modules",
        )

    def test_ptrgen_pointer_perm_invariance_st_jacobian_and_visited_exclusion(self) -> None:
        torch.manual_seed(20261215)
        d_z = 64
        d_model = 64
        bsz = 4
        m_p = 5
        ptr_head = LatentPromptPointerHeadV6(
            d_model=d_model, d_z=d_z, d_ptr=64, num_heads=4, d_role=16, d_level=16
        )

        # #040: ZERO pos_emb parameters or buffers anywhere in LatentPromptPointerHeadV6
        for n, _ in list(ptr_head.named_parameters()) + list(ptr_head.named_buffers()):
            self.assertNotIn("pos", n.lower())

        q_state = torch.randn(bsz, d_model)
        r_prompt = torch.randn(bsz, d_model)
        u_gen = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        p_u = F.normalize(torch.randn(bsz, m_p, d_z), p=2, dim=-1)
        p_role = torch.tensor([[0, 0, 0, 1, 0]] * bsz, dtype=torch.long)
        p_mask = torch.tensor([[True, True, True, True, False]] * bsz, dtype=torch.bool)

        out0 = ptr_head(q_state, r_prompt, u_gen, p_u, p_role, p_mask, level_id=0)

        # Forward exact alpha = 1.00 check: u_copy_unit equals exact hard top-1 prompt beat
        u_hard_expected = p_u.gather(
            1, out0["top1_idx"].view(bsz, 1, 1).expand(bsz, 1, d_z)
        ).squeeze(1)
        self.assertLess(float((out0["u_copy_unit"] - u_hard_expected).abs().max().item()), 1e-6)

        # #040 strict permutation invariance across prompt slots
        for seed_p in (7, 31, 97):
            perm = torch.randperm(m_p, generator=torch.Generator().manual_seed(seed_p))
            inv_perm = torch.argsort(perm)
            out_p = ptr_head(
                q_state,
                r_prompt,
                u_gen,
                p_u[:, perm],
                p_role[:, perm],
                p_mask[:, perm],
                level_id=0,
            )
            self.assertLess(float((out0["u_copy_unit"] - out_p["u_copy_unit"]).abs().max().item()), 1e-5)
            self.assertLess(float((out0["pi"] - out_p["pi"]).abs().max().item()), 1e-5)
            self.assertLess(float((out0["sink_prob"] - out_p["sink_prob"]).abs().max().item()), 1e-5)
            self.assertLess(
                float((out0["probs_facts"] - out_p["probs_facts"][:, inv_perm]).abs().max().item()),
                1e-5,
            )

        # #040 ST Top-1 Jacobian check: non-zero gradient flows through u_copy_unit -> u_soft_unit -> q_proj & k_proj
        ptr_head.zero_grad(set_to_none=True)
        out_g = ptr_head(q_state, r_prompt, u_gen, p_u, p_role, p_mask, level_id=1)
        u_tgt = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        st_loss = (1.0 - (out_g["u_copy_unit"] * u_tgt).sum(dim=-1)).mean()
        st_loss.backward()
        assert ptr_head.q_proj.weight.grad is not None
        assert ptr_head.k_proj.weight.grad is not None
        self.assertGreater(float(ptr_head.q_proj.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(ptr_head.k_proj.weight.grad.abs().sum().item()), 0.0)

        # Visited-beat exclusion during <think> multi-hop (Hop-1 beat is masked on Hop-2)
        visited = torch.zeros((bsz, m_p), dtype=torch.bool)
        visited.scatter_(1, out0["top1_idx"].unsqueeze(1), True)
        out_hop2 = ptr_head(
            q_state, r_prompt, u_gen, p_u, p_role, p_mask, visited_mask=visited, level_id=0
        )
        for b in range(bsz):
            hop1_idx = int(out0["top1_idx"][b].item())
            hop2_idx = int(out_hop2["top1_idx"][b].item())
            self.assertNotEqual(hop1_idx, hop2_idx)
            self.assertEqual(float(out_hop2["probs_facts"][b, hop1_idx].item()), 0.0)

        # End-to-end rollout_latent_answer visited-beat exclusion check
        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_ptrgen",
            d_z=d_z,
            d_model=d_model,
            cond_dim=d_model,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=1,
            num_micro_layers=1,
            num_flow_layers=2,
            train_ode_steps=2,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
            d_ptr=64,
        )
        planner.whitener.fit(math.sqrt(float(d_z)) * F.normalize(torch.randn(64, d_z), p=2, dim=-1))
        p_z_raw = math.sqrt(float(d_z)) * p_u
        roll = planner.rollout_latent_answer(
            prompt_beat_z_raw=p_z_raw,
            prompt_beat_role=p_role,
            prompt_beat_mask=p_mask,
            force_zero_think=False,
            need_think_threshold=0.0,
            think_stop_threshold=1.1,
            max_think_beats=2,
            max_ans_beats=2,
            flow_steps=2,
            deterministic=True,
            seed=42,
        )
        self.assertEqual(len(roll["think_ptr_top1_trace"]), 2)
        for b in range(bsz):
            self.assertNotEqual(
                int(roll["think_ptr_top1_trace"][0][b].item()),
                int(roll["think_ptr_top1_trace"][1][b].item()),
            )

    def test_ptrgen_ablation_smoke_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = _e_v6.main(
                [
                    "--smoke_test",
                    "--steps",
                    "4",
                    "--seeds",
                    "42,43",
                    "--data_seed",
                    "42",
                    "--arms",
                    "gated_deltanet_pure,gated_deltanet_ptrgen",
                    "--batch_size",
                    "4",
                    "--d_model",
                    "128",
                    "--train_items",
                    "20",
                    "--val_items",
                    "15",
                    "--out_dir",
                    tmpdir,
                ]
            )
            self.assertEqual(rc, 0)
            rep_json = os.path.join(tmpdir, "phase5_v6_reasoning_ablation_report.json")
            rep_md = os.path.join(tmpdir, "phase5_v6_reasoning_ablation_report.md")
            self.assertTrue(os.path.isfile(rep_json))
            self.assertTrue(os.path.isfile(rep_md))
            with open(rep_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            with open(rep_md, "r", encoding="utf-8") as f:
                md_text = f.read()
            self.assertEqual(
                data["evaluated_arms"],
                ["gated_deltanet_pure", "gated_deltanet_ptrgen"],
            )
            self.assertIn("Pointer-Generator Diagnostics", md_text)
            ptr_arm = data["arms"]["gated_deltanet_ptrgen"]
            self.assertIn("loss_ptr", ptr_arm["train"]["final_train_metrics"])
            self.assertIn("loss_ptr_gate", ptr_arm["train"]["final_train_metrics"])
            self.assertIn("gate1_multi_entity_macro_pi", ptr_arm["eval"]["ptr_diagnostics"])
            self.assertIn("gate1_multi_entity_micro_pi", ptr_arm["eval"]["ptr_diagnostics"])
            self.assertIn("gate5_paraphrase_macro_pi", ptr_arm["eval"]["ptr_diagnostics"])
            self.assertIn("gate5_paraphrase_micro_pi", ptr_arm["eval"]["ptr_diagnostics"])

    def test_ptrgen_micro_pool_and_1024d_anchor_residual_zero_shot(self) -> None:
        torch.manual_seed(20261216)
        d_z = 128
        d_model = 64
        bsz = 4
        m_p = 6

        # 1. Zero-shot unseen-entity matching at random init via frozen 1024-D cosine residual
        ptr_head = LatentPromptPointerHeadV6(
            d_model=d_model, d_z=d_z, d_ptr=64, num_heads=4, d_role=16, d_level=16
        )
        for n, _ in list(ptr_head.named_parameters()) + list(ptr_head.named_buffers()):
            self.assertNotIn("pos", n.lower())

        # Construct orthogonal-ish unseen entity slots; u_anchor aligns with target_slots[b]
        q_state = torch.randn(bsz, d_model)
        r_prompt = torch.randn(bsz, d_model)
        u_gen = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        p_u = F.normalize(torch.randn(bsz, m_p, d_z), p=2, dim=-1)
        p_role = torch.tensor([[0, 0, 0, 0, 0, 1]] * bsz, dtype=torch.long)
        p_mask = torch.ones((bsz, m_p), dtype=torch.bool)
        target_slots = torch.tensor([2, 0, 4, 1], dtype=torch.long)
        u_anchor = p_u[torch.arange(bsz), target_slots]

        out0 = ptr_head(
            q_state, r_prompt, u_gen, p_u, p_role, p_mask, level_id=0, u_anchor=u_anchor
        )
        self.assertTrue(
            bool((out0["top1_idx"] == target_slots).all()),
            msg=f"Expected zero-shot u_anchor top1={target_slots.tolist()}, got {out0['top1_idx'].tolist()}",
        )

        # #040 strict permutation invariance WITH u_anchor
        for seed_p in (13, 41, 89):
            perm = torch.randperm(m_p, generator=torch.Generator().manual_seed(seed_p))
            inv_perm = torch.argsort(perm)
            out_p = ptr_head(
                q_state,
                r_prompt,
                u_gen,
                p_u[:, perm],
                p_role[:, perm],
                p_mask[:, perm],
                level_id=0,
                u_anchor=u_anchor,
            )
            self.assertLess(float((out0["u_copy_unit"] - out_p["u_copy_unit"]).abs().max().item()), 1e-5)
            self.assertLess(float((out0["pi"] - out_p["pi"]).abs().max().item()), 1e-5)
            self.assertLess(float((out0["sink_prob"] - out_p["sink_prob"]).abs().max().item()), 1e-5)
            self.assertLess(
                float((out0["probs_facts"] - out_p["probs_facts"][:, inv_perm]).abs().max().item()),
                1e-5,
            )

        # 2. Micro-beat prompt pool granularity (<=12t chunks, Turn-Start read-only #039)
        from training.core.char_tokenizer import CharTokenizer

        tok = CharTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=tok.vocab_size, d_model=d_z, z_dim=d_z).eval()
        _, val_items = _e_v6.generate_reasoning_ablation_splits(
            tokenizer=tok, n_train=25, n_val=20, corpus_path=None, seed=42
        )
        g1_items = [it for it in val_items if it["family"] == "gate1_multi_entity"]
        self.assertTrue(len(g1_items) >= 2)
        for it in g1_items:
            self.assertIn("prompt_micro_beats", it)
            self.assertGreater(len(it["prompt_micro_beats"]), len(it["prompt_beats"]))
            for pmb in it["prompt_micro_beats"]:
                self.assertLessEqual(len(tok.encode(pmb, add_special_tokens=False)), 12)
            # Gate 1 first answer micro-beat matches a prompt micro-beat verbatim
            ans_b0 = it["ans_beats_per_sent"][0][0]
            self.assertIn(ans_b0, it["prompt_micro_beats"])

        val_enc = _e_v6.preencode_reasoning_split(g1_items[:4], enc, tok, device=torch.device("cpu"))
        col = _e_v6.collate_reasoning_batch(val_enc, device=torch.device("cpu"), d_z=d_z)
        self.assertIn("prompt_micro_z_raw", col)
        self.assertEqual(col["prompt_micro_z_raw"].shape[-1], d_z)
        self.assertGreater(col["prompt_micro_z_raw"].shape[1], col["prompt_beat_z_raw"].shape[1])

        # 3. `anchor_cos_scale` receives non-zero gradient in `compute_loss` across all 3 levels
        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_ptrgen",
            d_z=d_z,
            d_model=d_model,
            cond_dim=d_model,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=1,
            num_micro_layers=1,
            num_flow_layers=2,
            train_ode_steps=2,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
            d_ptr=64,
        )
        planner.whitener.fit(math.sqrt(float(d_z)) * F.normalize(torch.randn(64, d_z), p=2, dim=-1))
        planner.zero_grad(set_to_none=True)
        loss, metrics = planner.compute_loss(
            prompt_beat_z_raw=col["prompt_beat_z_raw"],
            prompt_beat_role=col["prompt_beat_role"],
            prompt_beat_mask=col["prompt_beat_mask"],
            need_think=col["need_think"],
            think_beat_z_raw=col["think_beat_z_raw"],
            think_beat_valid=col["think_beat_valid"],
            ans_sent_macro_z_raw=col["ans_sent_macro_z_raw"],
            ans_sent_valid=col["ans_sent_valid"],
            ans_beat_z_raw=col["ans_beat_z_raw"],
            ans_beat_valid=col["ans_beat_valid"],
            ctx_z_raw=col["ctx_z_raw"],
            prompt_micro_z_raw=col["prompt_micro_z_raw"],
            prompt_micro_role=col["prompt_micro_role"],
            prompt_micro_mask=col["prompt_micro_mask"],
            vocab_size=tok.vocab_size,
        )
        self.assertTrue(math.isfinite(float(loss.item())))
        self.assertIn("ptr_pi_macro_mean", metrics)
        self.assertIn("ptr_pi_micro_mean", metrics)
        loss.backward()
        assert planner.prompt_pointer_head is not None
        assert planner.prompt_pointer_head.anchor_cos_scale.grad is not None
        anc_grad = planner.prompt_pointer_head.anchor_cos_scale.grad
        self.assertTrue(bool(torch.isfinite(anc_grad).all()))
        self.assertGreater(float(anc_grad.abs().sum().item()), 0.0)
        for lvl in range(3):
            self.assertGreater(
                float(anc_grad[lvl].abs().item()),
                0.0,
                msg=f"anchor_cos_scale[{lvl}] grad should be non-zero",
            )

        # Verify _encode_prompt_beats_for_rollout(..., return_micro=True) produces <=12t micro pool
        _, _, _, _, pm_z, pm_r, pm_m = planner._encode_prompt_beats_for_rollout(
            prompt_texts=[it["prompt_text"] for it in g1_items[:2]],
            encoder=enc,
            tokenizer=tok,
            device=torch.device("cpu"),
            prompt_beat_texts=[it["prompt_beats"] for it in g1_items[:2]],
            prompt_beat_roles=[it["prompt_roles"] for it in g1_items[:2]],
            return_micro=True,
        )
        self.assertEqual(pm_z.shape[0], 2)
        self.assertEqual(pm_z.shape[2], d_z)
        self.assertGreater(int(pm_m[0].sum().item()), len(g1_items[0]["prompt_beats"]))
        self.assertEqual(pm_r.shape, pm_m.shape)

    def test_ptrgen_last_copied_think_handoff_preserves_high_pi_fact(self) -> None:
        torch.manual_seed(20261216)
        d_z = 64
        d_model = 64
        bsz = 2
        m_p = 4

        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_ptrgen",
            d_z=d_z,
            d_model=d_model,
            cond_dim=d_model,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=1,
            num_micro_layers=1,
            num_flow_layers=2,
            train_ode_steps=2,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
            d_ptr=64,
        )
        planner.whitener.fit(math.sqrt(float(d_z)) * F.normalize(torch.randn(64, d_z), p=2, dim=-1))

        # Construct orthonormal-ish prompt slots: 3 facts (role 0) + 1 query (role 1)
        p_z_raw = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, m_p, d_z), p=2, dim=-1)
        p_role = torch.tensor([[0, 0, 0, 1]] * bsz, dtype=torch.long)
        p_mask = torch.ones((bsz, m_p), dtype=torch.bool)
        p_u_expected = planner.whitener.whiten_unit(p_z_raw.reshape(-1, d_z)).view(bsz, m_p, d_z)

        # 1. Rollout check: step 0 has high pi (0.95 -> copied fact), step 1 has low pi (0.05 -> non-copyable)
        assert planner.prompt_pointer_head is not None
        orig_ptr_fwd = planner.prompt_pointer_head.forward
        orig_step_macro = planner.step_macro
        recorded: Dict[str, Any] = {"think_step": 0, "step0_u_copy": None, "macro_u_anchor": None, "macro_u_last_micro": None}

        def _spy_ptr_fwd(*args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
            out = orig_ptr_fwd(*args, **kwargs)
            lvl = int(kwargs.get("level_id", 0))
            if lvl == 0:
                t_idx = int(recorded["think_step"])
                recorded["think_step"] = t_idx + 1
                if t_idx == 0:
                    # Force high pointer confidence on beat 0
                    out = {**out, "pi": torch.full_like(out["pi"], 0.95)}
                    recorded["step0_u_copy"] = out["u_copy_unit"].detach().clone()
                else:
                    # Force low pointer confidence on trailing verification beat 1
                    out = {**out, "pi": torch.full_like(out["pi"], 0.05)}
            elif lvl == 2:
                recorded["macro_u_anchor"] = kwargs.get("u_anchor").detach().clone()
            return out

        def _spy_step_macro(
            h_ctx: torch.Tensor,
            r_prefill: torch.Tensor,
            u_prev_macro: torch.Tensor,
            u_last_micro: torch.Tensor,
            sent_idx: int,
            macro_states: Any,
        ) -> Any:
            recorded["macro_u_last_micro"] = u_last_micro.detach().clone()
            return orig_step_macro(h_ctx, r_prefill, u_prev_macro, u_last_micro, sent_idx, macro_states)

        planner.prompt_pointer_head.forward = _spy_ptr_fwd  # type: ignore[method-assign]
        planner.step_macro = _spy_step_macro  # type: ignore[method-assign]
        try:
            roll = planner.rollout_latent_answer(
                prompt_beat_z_raw=p_z_raw,
                prompt_beat_role=p_role,
                prompt_beat_mask=p_mask,
                force_zero_think=False,
                need_think_threshold=0.0,
                think_stop_threshold=1.1,
                max_think_beats=2,
                max_ans_beats=1,
                flow_steps=2,
                deterministic=True,
                seed=42,
            )
        finally:
            planner.prompt_pointer_head.forward = orig_ptr_fwd  # type: ignore[method-assign]
            planner.step_macro = orig_step_macro  # type: ignore[method-assign]

        self.assertEqual(recorded["think_step"], 2)
        self.assertTrue(bool(roll["has_copied_think"].all()))
        assert recorded["step0_u_copy"] is not None
        assert recorded["macro_u_anchor"] is not None
        assert recorded["macro_u_last_micro"] is not None
        # Trailing low-pi think beat 1 must NOT overwrite u_last_copied_think from beat 0!
        self.assertLess(
            float((roll["u_last_copied_think"] - recorded["step0_u_copy"]).abs().max().item()), 1e-6
        )
        self.assertLess(
            float((recorded["macro_u_anchor"] - recorded["step0_u_copy"]).abs().max().item()), 1e-6
        )
        self.assertLess(
            float((recorded["macro_u_last_micro"] - recorded["step0_u_copy"]).abs().max().item()), 1e-6
        )

        # 2. Training (`compute_loss`) check: beat 0 matches fact 1 exactly (`is_copy=True`),
        #    beat 1 is orthogonal (`is_copy=False`) -> macro receives exact fact 1 (`prompt_u[:, 1]`)!
        th_z_raw = torch.zeros((bsz, 2, d_z), dtype=torch.float32)
        th_z_raw[:, 0] = p_z_raw[:, 1]  # Exact match to prompt fact slot 1
        # Beat 1: construct vector orthogonal to all prompt_u slots in whitened space
        rand_v = torch.randn(bsz, d_z)
        for j in range(m_p):
            u_j = p_u_expected[:, j]
            rand_v = rand_v - (rand_v * u_j).sum(dim=-1, keepdim=True) * u_j
        u_orth = F.normalize(rand_v, p=2, dim=-1)
        z_orth_raw, _ = planner.whitener.to_left_brain_pair(planner.whitener.unit_to_wht_shell(u_orth))
        th_z_raw[:, 1] = z_orth_raw

        tr_recorded: Dict[str, Any] = {"macro_u_anchor": None, "macro_u_last_micro": None}

        def _spy_ptr_train(*args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
            if int(kwargs.get("level_id", 0)) == 2:
                tr_recorded["macro_u_anchor"] = kwargs.get("u_anchor").detach().clone()
            return orig_ptr_fwd(*args, **kwargs)

        def _spy_macro_train(
            h_ctx: torch.Tensor,
            r_prefill: torch.Tensor,
            u_prev_macro: torch.Tensor,
            u_last_micro: torch.Tensor,
            sent_idx: int,
            macro_states: Any,
        ) -> Any:
            tr_recorded["macro_u_last_micro"] = u_last_micro.detach().clone()
            return orig_step_macro(h_ctx, r_prefill, u_prev_macro, u_last_micro, sent_idx, macro_states)

        planner.prompt_pointer_head.forward = _spy_ptr_train  # type: ignore[method-assign]
        planner.step_macro = _spy_macro_train  # type: ignore[method-assign]
        try:
            loss, _ = planner.compute_loss(
                prompt_beat_z_raw=p_z_raw,
                prompt_beat_role=p_role,
                prompt_beat_mask=p_mask,
                need_think=torch.ones(bsz),
                think_beat_z_raw=th_z_raw,
                think_beat_valid=torch.ones((bsz, 2), dtype=torch.bool),
                ans_sent_macro_z_raw=p_z_raw[:, 1:2],
                ans_sent_valid=torch.ones((bsz, 1), dtype=torch.bool),
                ans_beat_z_raw=p_z_raw[:, 1:2].unsqueeze(2),
                ans_beat_valid=torch.ones((bsz, 1, 1), dtype=torch.bool),
                scheduled_cavity_rollout_prob=0.5,
            )
            self.assertTrue(math.isfinite(float(loss.item())))
        finally:
            planner.prompt_pointer_head.forward = orig_ptr_fwd  # type: ignore[method-assign]
            planner.step_macro = orig_step_macro  # type: ignore[method-assign]

        assert tr_recorded["macro_u_anchor"] is not None
        assert tr_recorded["macro_u_last_micro"] is not None
        self.assertLess(
            float((tr_recorded["macro_u_anchor"] - p_u_expected[:, 1]).abs().max().item()), 1e-5
        )
        self.assertLess(
            float((tr_recorded["macro_u_last_micro"] - p_u_expected[:, 1]).abs().max().item()), 1e-5
        )

    def test_pure_scalar_gate_zero_entity_input_invariance_and_bf16_safety(self) -> None:
        torch.manual_seed(20261216)
        d_z = 64
        d_model = 64
        d_level = 16
        bsz = 4
        m_p = 5

        # Legacy default remains False (backward compatibility)
        ptr_legacy = LatentPromptPointerHeadV6(
            d_model=d_model, d_z=d_z, d_ptr=64, num_heads=4, d_role=16, d_level=d_level
        )
        self.assertFalse(ptr_legacy.pure_scalar_gate)
        self.assertEqual(ptr_legacy.ptr_gate_head[0].normalized_shape, (2 * d_model + d_level + 3,))

        # Pure-scalar gate takes ONLY [lvl_e, ptr_max_prob, ptr_entropy, sink_prob, top1_top2_margin]
        ptr_scalar = LatentPromptPointerHeadV6(
            d_model=d_model,
            d_z=d_z,
            d_ptr=64,
            num_heads=4,
            d_role=16,
            d_level=d_level,
            pure_scalar_gate=True,
        )
        self.assertTrue(ptr_scalar.pure_scalar_gate)
        self.assertEqual(ptr_scalar.ptr_gate_head[0].normalized_shape, (d_level + 4,))
        for n, _ in list(ptr_scalar.named_parameters()) + list(ptr_scalar.named_buffers()):
            self.assertNotIn("pos", n.lower())

        q_state = torch.randn(bsz, d_model)
        r_prompt = torch.randn(bsz, d_model)
        u_gen = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        p_u = F.normalize(torch.randn(bsz, m_p, d_z), p=2, dim=-1)
        p_role = torch.tensor([[0, 0, 0, 1, 0]] * bsz, dtype=torch.long)
        p_mask = torch.tensor([[True, True, True, True, False]] * bsz, dtype=torch.bool)
        u_anc = p_u[:, 2]

        out0 = ptr_scalar(
            q_state, r_prompt, u_gen, p_u, p_role, p_mask, level_id=1, u_anchor=u_anc
        )

        # Verify exact top1_top2_margin and exact pure-scalar gate input contract (zero q_state/r_prompt/cos_prior)
        top2_exp = out0["probs_facts"].topk(2, dim=-1).values
        margin_exp = (top2_exp[:, 0] - top2_exp[:, 1]).clamp(min=0.0)
        self.assertLess(float((out0["top1_top2_margin"] - margin_exp).abs().max().item()), 1e-6)

        lvl_e = ptr_scalar.level_emb(torch.full((bsz,), 1, dtype=torch.long)).float()
        n_valid = p_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        max_p = out0["probs_facts"].max(dim=-1, keepdim=True).values
        ent_p = -(out0["probs_facts"] * torch.log(out0["probs_facts"].clamp(min=1e-8))).sum(
            dim=-1, keepdim=True
        ) / torch.log(n_valid.clamp(min=2.0))
        direct_gate_in = torch.cat(
            [
                lvl_e,
                max_p,
                ent_p,
                out0["sink_prob"].unsqueeze(-1),
                out0["top1_top2_margin"].unsqueeze(-1),
            ],
            dim=-1,
        )
        direct_logit = ptr_scalar.ptr_gate_head(direct_gate_in).squeeze(-1)
        self.assertLess(float((out0["ptr_gate_logit"] - direct_logit).abs().max().item()), 1e-6)

        # m_p == 1 fallback: top1_top2_margin == ptr_max_prob; m_p == 0 fallback: finite
        out_m1 = ptr_scalar(
            q_state, r_prompt, u_gen, p_u[:, :1], p_role[:, :1], p_mask[:, :1], level_id=0
        )
        self.assertLess(
            float((out_m1["top1_top2_margin"] - out_m1["probs_facts"][:, 0]).abs().max().item()),
            1e-6,
        )
        out_m0 = ptr_scalar(
            q_state,
            r_prompt,
            u_gen,
            torch.zeros(bsz, 0, d_z),
            torch.zeros(bsz, 0, dtype=torch.long),
            torch.zeros(bsz, 0, dtype=torch.bool),
            level_id=2,
        )
        self.assertTrue(bool(torch.isfinite(out_m0["ptr_gate_logit"]).all()))
        self.assertTrue(bool((out_m0["pi"] == 0.0).all()))

        # #040 strict permutation invariance with pure_scalar_gate=True + u_anchor
        for seed_p in (17, 53, 101):
            perm = torch.randperm(m_p, generator=torch.Generator().manual_seed(seed_p))
            inv_perm = torch.argsort(perm)
            out_p = ptr_scalar(
                q_state,
                r_prompt,
                u_gen,
                p_u[:, perm],
                p_role[:, perm],
                p_mask[:, perm],
                level_id=1,
                u_anchor=u_anc,
            )
            self.assertLess(float((out0["u_copy_unit"] - out_p["u_copy_unit"]).abs().max().item()), 1e-5)
            self.assertLess(float((out0["pi"] - out_p["pi"]).abs().max().item()), 1e-5)
            self.assertLess(
                float((out0["top1_top2_margin"] - out_p["top1_top2_margin"]).abs().max().item()),
                1e-5,
            )
            self.assertLess(
                float((out0["probs_facts"] - out_p["probs_facts"][:, inv_perm]).abs().max().item()),
                1e-5,
            )

        # BF16 autocast forward + backward safety on Phase5V6ReasoningPlanner(pure_scalar_gate=True)
        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_ptrgen",
            d_z=d_z,
            d_model=d_model,
            cond_dim=d_model,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=1,
            num_micro_layers=1,
            num_flow_layers=2,
            train_ode_steps=2,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
            d_ptr=64,
            pure_scalar_gate=True,
        )
        self.assertTrue(planner.pure_scalar_gate)
        self.assertTrue(planner.get_config()["pure_scalar_gate"])
        planner.whitener.fit(math.sqrt(float(d_z)) * F.normalize(torch.randn(64, d_z), p=2, dim=-1))

        p_z_raw = math.sqrt(float(d_z)) * p_u
        th_z_raw = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, 2, d_z), p=2, dim=-1)
        ans_mac = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, 1, d_z), p=2, dim=-1)
        ans_beat = math.sqrt(float(d_z)) * F.normalize(torch.randn(bsz, 1, 2, d_z), p=2, dim=-1)
        planner.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss, metrics = planner.compute_loss(
                prompt_beat_z_raw=p_z_raw,
                prompt_beat_role=p_role,
                prompt_beat_mask=p_mask,
                need_think=torch.tensor([1.0, 0.0, 1.0, 0.0]),
                think_beat_z_raw=th_z_raw,
                think_beat_valid=torch.tensor(
                    [[True, True], [False, False], [True, False], [False, False]]
                ),
                ans_sent_macro_z_raw=ans_mac,
                ans_sent_valid=torch.ones((bsz, 1), dtype=torch.bool),
                ans_beat_z_raw=ans_beat,
                ans_beat_valid=torch.ones((bsz, 1, 2), dtype=torch.bool),
            )
        self.assertTrue(math.isfinite(float(loss.item())))
        self.assertTrue(math.isfinite(metrics["loss_ptr_gate"]))
        loss.backward()
        assert planner.prompt_pointer_head is not None
        gate_grad_sum = sum(
            float(p.grad.abs().sum().item())
            for p in planner.prompt_pointer_head.ptr_gate_head.parameters()
            if p.grad is not None
        )
        self.assertGreater(gate_grad_sum, 0.0)
        for n, p in planner.named_parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all()), msg=f"BF16 non-finite grad on {n}")

    def test_export_and_load_phase5_v6_safetensors_roundtrip(self) -> None:
        torch.manual_seed(20261217)
        d_z = 64
        d_model = 64
        planner = Phase5V6ReasoningPlanner(
            backbone_mode="gated_deltanet_ptrgen",
            d_z=d_z,
            d_model=d_model,
            cond_dim=d_model,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=2,
            num_micro_layers=2,
            num_flow_layers=2,
            train_ode_steps=2,
            deltanet_heads=4,
            deltanet_d_k=16,
            deltanet_d_v=16,
            d_sel=32,
            d_ptr=64,
            pure_scalar_gate=True,
        ).eval()
        planner.whitener.fit(math.sqrt(float(d_z)) * F.normalize(torch.randn(64, d_z), p=2, dim=-1))

        with tempfile.TemporaryDirectory() as tmpdir:
            sf_path, cfg_path = export_phase5_v6_safetensors(
                planner=planner,
                out_dir=tmpdir,
                stem="phase5_v6_unit_test",
                extra_config={"step": 123, "need_think_threshold": 0.42},
            )
            self.assertTrue(os.path.isfile(sf_path))
            self.assertTrue(os.path.isfile(cfg_path))
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg_saved = json.load(f)
            self.assertEqual(cfg_saved["backbone_mode"], "gated_deltanet_ptrgen")
            self.assertTrue(cfg_saved["pure_scalar_gate"])
            self.assertEqual(cfg_saved["step"], 123)
            self.assertAlmostEqual(float(cfg_saved["need_think_threshold"]), 0.42, places=6)
            self.assertIn("whitener_stats", cfg_saved)

            # 1. Load directly from .safetensors (with _config.json)
            loaded = load_phase5_v6_planner(sf_path, device="cpu")
            self.assertEqual(loaded["format"], "safetensors")
            self.assertAlmostEqual(loaded["need_think_threshold"], 0.42, places=6)
            p2 = loaded["planner"]
            self.assertTrue(p2.pure_scalar_gate)
            self.assertEqual(p2.backbone_mode, "gated_deltanet_ptrgen")

            sd1 = planner.state_dict()
            sd2 = p2.state_dict()
            self.assertEqual(set(sd1.keys()), set(sd2.keys()))
            for k in sd1:
                self.assertLess(float((sd1[k].float() - sd2[k].float()).abs().max().item()), 1e-6)

            # Deterministic latent rollout parity
            p_z = math.sqrt(float(d_z)) * F.normalize(torch.randn(2, 4, d_z), p=2, dim=-1)
            p_role = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=torch.long)
            p_mask = torch.ones((2, 4), dtype=torch.bool)
            r1 = planner.rollout_latent_answer(p_z, p_role, p_mask, flow_steps=2, deterministic=True, seed=99)
            r2 = p2.rollout_latent_answer(p_z, p_role, p_mask, flow_steps=2, deterministic=True, seed=99)
            self.assertLess(float((r1["u_macro_0"] - r2["u_macro_0"]).abs().max().item()), 1e-5)
            self.assertLess(float((r1["macro_ptr_pi"] - r2["macro_ptr_pi"]).abs().max().item()), 1e-5)

            # 2. Load from directory without sidecar config JSON (tests pure state_dict inference)
            os.remove(cfg_path)
            loaded_nocfg = load_phase5_v6_planner(tmpdir, device="cpu")
            self.assertTrue(loaded_nocfg["planner"].pure_scalar_gate)
            self.assertEqual(loaded_nocfg["planner"].backbone_mode, "gated_deltanet_ptrgen")


if __name__ == "__main__":
    unittest.main()
