"""Unit tests for Phase 4 v4.3 Revisable 32-D Anchor Flow & Continuous Simplex Flow (CPU-only)."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
import model.phase4_v43_simplex_flow_cuda as v43


class _DummyTokenizer:
    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(65 + (int(tid) % 26)) for tid in token_ids)


class _DummyEncoder:
    def __init__(self, d_sub: int = 32) -> None:
        self.d_sub = d_sub
        self.calls = 0

    def encode_dual(self, ids, attention_mask=None, return_hidden=False, center_subspace=True):
        _ = (attention_mask, return_hidden, center_subspace)
        self.calls += 1
        # Deterministic unique 32-D vector per token id
        b, l = ids.shape
        base = ids.float().unsqueeze(-1) + torch.arange(self.d_sub, dtype=torch.float32).view(1, 1, -1) * 0.1
        return {"h_sub": base.view(b, l, self.d_sub)}


class _FlippingTranslator(torch.nn.Module):
    """Test double that flips its preferred token after round 0 to verify revision triggers."""

    def __init__(self, vocab_size: int = 64) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.call_count = 0

    def forward(self, x_phys: torch.Tensor, apply_neighbor_jitter: bool = False):
        _ = apply_neighbor_jitter
        bsz, seq_len, _ = x_phys.shape
        self.call_count += 1
        logits = torch.full((bsz, seq_len, self.vocab_size), -6.0, device=x_phys.device, dtype=torch.float32)
        if self.call_count == 1:
            # Round 0: strongly prefer token 5 with varying confidence across slots
            for j in range(seq_len):
                logits[:, j, 5] = 4.0 + 0.2 * j
        else:
            # Later rounds: strongly prefer token 17 on all slots (conflicting with locked token 5)
            logits[:, :, 17] = 8.0
        valid_logits = torch.zeros((bsz, seq_len, 2), device=x_phys.device, dtype=torch.float32)
        valid_logits[..., 1] = 5.0
        return logits, valid_logits


def _make_small_v43_arm_a(vocab_size: int = 64, d_model: int = 64):
    flow = v43.Revisable32DFlowV43(
        d_sub=32, d_z=64, d_model=d_model, d_macro=64, d_ctx=64, d_flow=64,
        slot_bottleneck_dim=32, num_sem_slots=0, d_ptr=32, n_layers=2, n_heads=4,
        ffn_mult=2, vocab_size=vocab_size, max_beats=8,
    )
    len_pred = AnchorV4ChunkLengthPredictor(
        d_z=64, d_model=d_model, d_macro=64, d_ctx=64, d_beat=16, hidden_dim=64, max_beats=8,
    )
    translator = ContinuousToTextTranslator32DCUDA(d_sub=32, hidden_dim=64, vocab_size=vocab_size)
    return flow, len_pred, translator


class TestPhase4V43SimplexFlow(unittest.TestCase):
    def test_compute_char_prototypes_32d_and_pad_zero(self) -> None:
        torch.manual_seed(7)
        vocab_size, d_sub, pad_id = 64, 32, 63
        # 2 beats: token 3 appears twice (valid), token 10 appears once, token 5 only in padded tail (ignored)
        chunk_ids = torch.tensor([[3, 10, 3, 5, 5], [10, 63, 5, 5, 5]], dtype=torch.long)
        chunk_len = torch.tensor([3, 2], dtype=torch.long)
        chunk_h = torch.randn(2, 5, d_sub)

        proto_no_enc = v43.compute_char_prototypes_32d(
            chunk_ids, chunk_h, chunk_len, vocab_size=vocab_size, encoder=None, pad_id=pad_id,
        )
        self.assertEqual(tuple(proto_no_enc.shape), (vocab_size, d_sub))
        self.assertEqual(proto_no_enc.dtype, torch.float32)
        self.assertEqual(proto_no_enc.device.type, "cpu")

        expected_3 = 0.5 * (chunk_h[0, 0] + chunk_h[0, 2])
        expected_10 = 0.5 * (chunk_h[0, 1] + chunk_h[1, 0])
        self.assertLess((proto_no_enc[3] - expected_3).abs().max().item(), 1e-6)
        self.assertLess((proto_no_enc[10] - expected_10).abs().max().item(), 1e-6)
        # PAD token is strictly zero
        self.assertEqual(proto_no_enc[pad_id].abs().max().item(), 0.0)
        # Token 5 only appeared past chunk_len -> unseen -> equals mean of seen prototypes (3, 10, 63)
        seen_mean = torch.stack([expected_3, expected_10, chunk_h[1, 1]], dim=0).mean(dim=0)
        self.assertLess((proto_no_enc[5] - seen_mean).abs().max().item(), 1e-5)

        # With encoder fallback for unseen tokens
        enc = _DummyEncoder(d_sub=d_sub)
        proto_enc = v43.compute_char_prototypes_32d(
            chunk_ids, chunk_h, chunk_len, vocab_size=vocab_size, encoder=enc, pad_id=pad_id,
        )
        self.assertGreaterEqual(enc.calls, 1)
        expected_5 = 5.0 + torch.arange(d_sub, dtype=torch.float32) * 0.1
        self.assertLess((proto_enc[5] - expected_5).abs().max().item(), 1e-5)
        self.assertEqual(proto_enc[pad_id].abs().max().item(), 0.0)

    def test_revisable_32d_forward_loss_and_locked_corrupt_grad(self) -> None:
        torch.manual_seed(19)
        vocab_size, pad_id = 64, 63
        flow, len_pred, translator = _make_small_v43_arm_a(vocab_size=vocab_size, d_model=64)
        self.assertEqual(flow.num_sem_slots, 0)

        sub_mean = torch.randn(32) * 0.2
        sub_std = torch.rand(32) * 0.5 + 0.5
        flow.set_subspace_stats(sub_mean, sub_std)
        proto_phys = torch.randn(vocab_size, 32)
        flow.set_char_proto_phys(proto_phys, pad_id=pad_id)

        # Verify char_proto_wht[pad_id] == whiten_sub(zeros)
        zero_wht = flow.whiten_sub(torch.zeros(1, 32)).squeeze(0)
        self.assertLess((flow.char_proto_wht[pad_id] - zero_wht).abs().max().item(), 1e-6)
        self.assertLess((flow.char_proto_wht[7] - flow.whiten_sub(proto_phys[7])).abs().max().item(), 1e-6)

        bsz, seq_len, pool_m = 4, 10, 6
        tgt_ids = torch.randint(0, vocab_size - 1, (bsz, seq_len))
        tgt_h = torch.randn(bsz, seq_len, 32)
        valid_len = torch.tensor([8, 6, 9, 5], dtype=torch.long)
        z_chunk = torch.randn(bsz, 64)
        z_chunk_clean = z_chunk + 0.05 * torch.randn_like(z_chunk)
        z_macro = torch.randn(bsz, 64)
        has_macro = torch.tensor([1.0, 0.0, 1.0, 1.0])
        beat_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        ctx_tokens = torch.randn(bsz, 5, 64)
        ctx_mask = torch.ones(bsz, 5)
        a_tokens = torch.randn(bsz, pool_m, 64)
        a_h_sub = torch.randn(bsz, pool_m, 32)
        a_ids = tgt_ids[:, :pool_m].clone()
        a_mask = torch.tensor(
            [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]],
            dtype=torch.float32,
        )

        loss, metrics = flow.compute_loss(
            target_ids=tgt_ids, target_h_sub=tgt_h, valid_len=valid_len, z_chunk_wht=z_chunk,
            translator=translator, z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
            ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub,
            a_mask=a_mask, a_ids=a_ids, length_predictor=len_pred,
            full_mask_prob=0.0, locked_corrupt_prob=0.50, pad_token_id=pad_id,
            z_chunk_clean_wht=z_chunk_clean,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("corrupt_frac", metrics)
        self.assertGreater(metrics["locked_frac"], 0.0)
        self.assertGreater(metrics["corrupt_frac"], 0.0)

        loss.backward()
        self.assertIsNotNone(flow.out_32.weight.grad)
        self.assertTrue(torch.isfinite(flow.out_32.weight.grad).all())
        self.assertGreater(flow.out_32.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(flow.span_pointer.q_proj.weight.grad)
        self.assertGreater(flow.span_pointer.q_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(len_pred.mlp[0].weight.grad)
        self.assertGreater(len_pred.mlp[0].weight.grad.abs().sum().item(), 0.0)

    def test_revisable_32d_sampling_snaps_to_proto_and_allows_revision(self) -> None:
        torch.manual_seed(31)
        vocab_size, pad_id = 64, 63
        flow, len_pred, translator = _make_small_v43_arm_a(vocab_size=vocab_size, d_model=64)
        flow.eval()
        len_pred.eval()
        translator.eval()

        proto_phys = torch.randn(vocab_size, 32)
        flow.set_subspace_stats(torch.randn(32) * 0.1, torch.rand(32) + 0.5)
        flow.set_char_proto_phys(proto_phys, pad_id=pad_id)

        bsz = 2
        z_chunk = torch.randn(bsz, 64)
        true_len = torch.tensor([8, 6], dtype=torch.long)

        # 1. Verify exact prototype snapping on locked slots across rounds
        out = flow.sample_batch_revisable(
            z_chunk_wht=z_chunk, translator=translator, length_predictor=len_pred,
            num_rounds=4, ode_steps_per_round=3, warm_start_t=0.50, revision_enabled=True,
            use_true_len=True, true_len=true_len, pad_token_id=pad_id,
            tokenizer=_DummyTokenizer(), return_round_trace=True,
        )
        self.assertEqual(len(out["round_trace"]), 4)
        self.assertEqual(tuple(out["gen_lens"].tolist()), (8, 6))
        self.assertEqual(len(out["gen_texts"]), bsz)
        self.assertGreaterEqual(out["mean_revisions_per_beat"], 0.0)
        for tr in out["round_trace"]:
            l_mask = tr["locked_mask"]
            if bool(l_mask.any()):
                expected = F.embedding(tr["locked_ids"], flow.char_proto_wht)
                err = (tr["x_locked_wht"][l_mask] - expected[l_mask]).abs().max().item()
                self.assertLess(err, 1e-6)

        # 2. Controlled flipping translator: revision_enabled=True triggers revisions, False triggers 0
        flip_on = _FlippingTranslator(vocab_size=vocab_size)
        out_rev = flow.sample_batch_revisable(
            z_chunk_wht=z_chunk, translator=flip_on, num_rounds=3, ode_steps_per_round=2,
            warm_start_t=0.50, revision_enabled=True, use_true_len=True, true_len=true_len,
            pad_token_id=pad_id,
        )
        self.assertGreater(out_rev["mean_revisions_per_beat"], 0.0)

        flip_off = _FlippingTranslator(vocab_size=vocab_size)
        out_norev = flow.sample_batch_revisable(
            z_chunk_wht=z_chunk, translator=flip_off, num_rounds=3, ode_steps_per_round=2,
            warm_start_t=0.50, revision_enabled=False, use_true_len=True, true_len=true_len,
            pad_token_id=pad_id,
        )
        self.assertEqual(out_norev["mean_revisions_per_beat"], 0.0)

    def test_exact_span_pointer_simplex_position_invariant_and_valid_dist(self) -> None:
        torch.manual_seed(43)
        vocab_size = 64
        ptr = v43.ExactSpanPointerSimplex(d_flow=64, d_ctx=64, d_ptr=32, vocab_size=vocab_size)
        ptr.eval()
        self.assertAlmostEqual(float(ptr.sink_logit.item()), 1.0, places=5)

        bsz, seq_len, pool_m = 2, 7, 9
        h_dec = torch.randn(bsz, seq_len, 64)
        a_tokens = torch.randn(bsz, pool_m, 64)
        # Include repeated IDs (e.g. 5 appears twice) to verify scatter_add_ accumulation
        a_ids = torch.tensor(
            [[5, 12, 5, 20, 31, 7, 8, 9, 10], [3, 3, 14, 22, 22, 1, 2, 4, 6]],
            dtype=torch.long,
        )
        a_mask = torch.tensor(
            [[1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 1, 0, 0]],
            dtype=torch.float32,
        )
        perm = torch.tensor([4, 0, 8, 2, 6, 1, 7, 3, 5], dtype=torch.long)

        with torch.no_grad():
            p_ptr, p_cp, det = ptr(h_dec, a_tokens, a_ids, a_mask, return_details=True)
            p_ptr_p, p_cp_p = ptr(h_dec, a_tokens[:, perm], a_ids[:, perm], a_mask[:, perm])

        self.assertEqual(tuple(p_ptr.shape), (bsz, seq_len, vocab_size))
        self.assertEqual(tuple(p_cp.shape), (bsz, seq_len, 1))
        self.assertEqual(tuple(det["w_cond"].shape), (bsz, seq_len, pool_m))
        # Position-invariant under arbitrary permutation
        self.assertLess((p_ptr - p_ptr_p).abs().max().item(), 1e-5)
        self.assertLess((p_cp - p_cp_p).abs().max().item(), 1e-5)
        # Valid probability distribution on Delta^{V-1}
        self.assertGreaterEqual(p_ptr.min().item(), 0.0)
        self.assertLess((p_ptr.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)
        p_gen = F.softmax(torch.randn(bsz, seq_len, vocab_size), dim=-1)
        p_fused = ptr.fuse(p_gen, p_ptr, p_cp)
        self.assertGreaterEqual(p_fused.min().item(), 0.0)
        self.assertLess((p_fused.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)

        # All-zero mask and empty L_a=0 must force exact p_copy == 0 and p_fused == p_gen
        zero_mask = torch.zeros_like(a_mask)
        with torch.no_grad():
            p_empty, pc_empty = ptr(h_dec, a_tokens * 50.0, a_ids, zero_mask)
            p_m0, pc_m0, d_m0 = ptr(h_dec, a_tokens[:, :0], a_ids[:, :0], zero_mask[:, :0], return_details=True)
        self.assertEqual(pc_empty.abs().max().item(), 0.0)
        self.assertEqual(p_empty.abs().max().item(), 0.0)
        self.assertEqual(pc_m0.abs().max().item(), 0.0)
        self.assertEqual(tuple(d_m0["w_cond"].shape), (bsz, seq_len, 0))
        self.assertLess((ptr.fuse(p_gen, p_empty, pc_empty) - p_gen).abs().max().item(), 1e-6)

    def test_simplex_flow_forward_loss_and_sampling_end_to_end(self) -> None:
        torch.manual_seed(97)
        vocab_size, d_flow, pad_id = 64, 64, 63
        tok_emb = torch.randn(vocab_size, 64)
        model = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=d_flow, d_ptr=32,
            n_layers=2, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
            simplex_gamma=4.0, simplex_tau=0.20, tok_emb_unit=tok_emb,
        )
        len_pred = AnchorV4ChunkLengthPredictor(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_beat=16, hidden_dim=64, max_beats=8,
        )
        self.assertEqual(model.num_sem_slots, 0)
        rms = model.vocab_emb.pow(2).mean(dim=-1).sqrt()
        self.assertLess((rms - 1.0).abs().max().item(), 1e-5)

        bsz, seq_len, pool_m = 4, 10, 6
        tgt_ids = torch.randint(0, vocab_size - 1, (bsz, seq_len))
        valid_len = torch.tensor([8, 6, 9, 5], dtype=torch.long)
        z_chunk = torch.randn(bsz, 64)
        z_chunk_clean = z_chunk + 0.05 * torch.randn_like(z_chunk)
        z_macro = torch.randn(bsz, 64)
        has_macro = torch.tensor([1.0, 0.0, 1.0, 1.0])
        beat_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        ctx_tokens = torch.randn(bsz, 5, 64)
        ctx_mask = torch.ones(bsz, 5)
        a_tokens = torch.randn(bsz, pool_m, 64)
        a_ids = tgt_ids[:, :pool_m].clone()
        a_mask = torch.tensor(
            [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]],
            dtype=torch.float32,
        )

        # Direct forward check: p1_hat strictly on simplex
        z_t = torch.randn(bsz, seq_len, vocab_size)
        p1_hat, gate_logits, aux = model.forward(
            z_t, torch.full((bsz,), 0.5), torch.ones(bsz, seq_len), z_chunk,
            z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
            ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
            a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask,
        )
        self.assertEqual(tuple(p1_hat.shape), (bsz, seq_len, vocab_size))
        self.assertEqual(tuple(gate_logits.shape), (bsz, seq_len))
        self.assertGreaterEqual(p1_hat.min().item(), 0.0)
        self.assertLess((p1_hat.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)
        self.assertEqual(aux["p_copy"][3].abs().max().item(), 0.0)

        # Compute loss & backward
        loss, metrics = model.compute_loss(
            target_ids=tgt_ids, valid_len=valid_len, z_chunk_wht=z_chunk,
            z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
            ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask,
            length_predictor=len_pred, full_mask_prob=0.0, locked_corrupt_prob=0.50,
            pad_token_id=pad_id, z_chunk_clean_wht=z_chunk_clean,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["corrupt_frac"], 0.0)
        loss.backward()
        for param in (model.vocab_emb, model.vocab_head.weight, model.span_pointer.q_proj.weight, len_pred.mlp[0].weight):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0.0)

        # Sampling: multi-round revisable + single-round ablation
        model.eval()
        len_pred.eval()
        out_multi = model.sample_batch_revisable(
            z_chunk_wht=z_chunk, z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
            ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask,
            length_predictor=len_pred, num_rounds=4, ode_steps_per_round=3, warm_start_t=0.35,
            revision_enabled=True, use_true_len=True, true_len=valid_len, pad_token_id=pad_id,
            tokenizer=_DummyTokenizer(), return_round_trace=True,
        )
        self.assertEqual(len(out_multi["round_trace"]), 4)
        self.assertEqual(tuple(out_multi["gen_lens"].tolist()), tuple(valid_len.tolist()))
        self.assertEqual(len(out_multi["gen_texts"]), bsz)
        self.assertLess((out_multi["p1_final"].sum(dim=-1) - 1.0).abs().max().item(), 1e-5)

        out_1r = model.sample_batch_revisable(
            z_chunk_wht=z_chunk, a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask,
            length_predictor=len_pred, num_rounds=1, ode_steps_per_round=4,
            use_true_len=False, pad_token_id=pad_id, tokenizer=_DummyTokenizer(),
        )
        self.assertEqual(tuple(out_1r["gen_lens"].shape), (bsz,))
        self.assertTrue((out_1r["gen_lens"] >= 1).all())
        self.assertEqual(out_1r["mean_revisions_per_beat"], 0.0)


if __name__ == "__main__":
    unittest.main()
