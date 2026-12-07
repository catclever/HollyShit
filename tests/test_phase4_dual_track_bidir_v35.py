"""Unit tests for Phase 4 v3.5 Dual-Track Bidirectional Broca Flow (CPU-only, <5s)."""

from __future__ import annotations

import unittest

import torch

from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA

try:
    import model.phase4_dual_track_bidir_v35_cuda as bidir_mod
except ModuleNotFoundError:
    import model.phase4_dual_track_bidir_v35_cuda_task_093 as bidir_mod


class _DummyTokenizer:
    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(65 + (int(tid) % 26)) for tid in token_ids)


def _make_small_models(vocab_size: int = 64):
    flow = bidir_mod.DualTrackBidirBrocaFlowV3(
        d_sub=32,
        d_z=64,
        d_macro=64,
        d_ctx=64,
        d_flow=64,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        vocab_size=vocab_size,
        max_beats=8,
    )
    len_pred = bidir_mod.DualTrackChunkLengthPredictor(
        d_z=64,
        d_macro=64,
        d_ctx=64,
        d_beat=16,
        hidden_dim=64,
        max_beats=8,
    )
    translator = ContinuousToTextTranslator32DCUDA(
        d_sub=32,
        hidden_dim=64,
        vocab_size=vocab_size,
    )
    return flow, len_pred, translator


class TestDualTrackBidirBrocaV35(unittest.TestCase):
    def test_bidirectional_shapes_and_canvas_mask_isolation(self) -> None:
        torch.manual_seed(42)
        flow, _, _ = _make_small_models()
        flow.eval()

        bsz, l_base, l_ext = 2, 10, 14
        z_chunk = torch.randn(bsz, 64)
        z_macro = torch.randn(bsz, 64)
        has_macro = torch.tensor([1.0, 1.0])
        beat_idx = torch.tensor([0, 3])
        ctx_tokens = torch.randn(bsz, 5, 64)
        ctx_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.float32)
        t = torch.tensor([0.35, 0.75])
        l_ref = torch.tensor([6, 4])

        mask_a = torch.zeros(bsz, l_base)
        mask_a[0, :7] = 1.0
        mask_a[1, :5] = 1.0
        x_a = torch.randn(bsz, l_base, 32)
        sc_a = torch.randn(bsz, l_base, 32)

        # Variation 1: extreme values injected strictly into padded slots
        x_b = x_a.clone()
        sc_b = sc_a.clone()
        x_b[0, 7:] = 1e3
        x_b[1, 5:] = -1e3
        sc_b[0, 7:] = -5e2
        sc_b[1, 5:] = 5e2

        # Variation 2: extended canvas with extra padded tail slots
        mask_c = torch.zeros(bsz, l_ext)
        mask_c[:, :l_base] = mask_a
        x_c = torch.randn(bsz, l_ext, 32) * 100.0
        sc_c = torch.randn(bsz, l_ext, 32) * 100.0
        x_c[:, :l_base] = x_a
        sc_c[:, :l_base] = sc_a

        with torch.no_grad():
            out_a, gate_a, aux_a = flow(
                x_a, t, mask_a, z_chunk, z_macro_wht=z_macro, has_macro=has_macro,
                beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
                x1_sc=sc_a, sc_flag=torch.ones(bsz), l_ref=l_ref,
            )
            out_b, gate_b, _ = flow(
                x_b, t, mask_a, z_chunk, z_macro_wht=z_macro, has_macro=has_macro,
                beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
                x1_sc=sc_b, sc_flag=torch.ones(bsz), l_ref=l_ref,
            )
            out_c, gate_c, _ = flow(
                x_c, t, mask_c, z_chunk, z_macro_wht=z_macro, has_macro=has_macro,
                beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
                x1_sc=sc_c, sc_flag=torch.ones(bsz), l_ref=l_ref,
            )

        self.assertEqual(tuple(out_a.shape), (bsz, l_base, 32))
        self.assertEqual(tuple(gate_a.shape), (bsz, l_base))
        self.assertEqual(tuple(aux_a["h_phys"].shape), (bsz, l_base, 32))

        valid_bool = mask_a > 0.5
        self.assertLess((out_a[valid_bool] - out_b[valid_bool]).abs().max().item(), 1e-5)
        self.assertLess((gate_a[valid_bool] - gate_b[valid_bool]).abs().max().item(), 1e-5)
        self.assertLess((out_a[valid_bool] - out_c[:, :l_base][valid_bool]).abs().max().item(), 1e-5)
        self.assertLess((gate_a[valid_bool] - gate_c[:, :l_base][valid_bool]).abs().max().item(), 1e-5)


    def test_macro_dropout_and_empty_ctx_safety(self) -> None:
        torch.manual_seed(7)
        flow, len_pred, translator = _make_small_models()
        translator.eval()
        for p in translator.parameters():
            p.requires_grad_(False)

        bsz, l_seq = 2, 8
        z_chunk = torch.randn(bsz, 64)
        z_macro = torch.randn(bsz, 64)
        has_macro = torch.zeros(bsz)
        ctx_tokens = torch.randn(bsz, 4, 64)
        ctx_mask = torch.zeros(bsz, 4)
        target_ids = torch.randint(0, 60, (bsz, l_seq))
        target_h_sub = torch.randn(bsz, l_seq, 32)
        valid_len = torch.tensor([6, 4])

        loss, metrics = flow.compute_loss(
            target_ids=target_ids,
            target_h_sub=target_h_sub,
            valid_len=valid_len,
            z_chunk_wht=z_chunk,
            translator=translator,
            z_macro_wht=z_macro,
            has_macro=has_macro,
            beat_idx=torch.tensor([0, 2]),
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            length_predictor=len_pred,
            sc_prob=0.5,
        )
        self.assertTrue(torch.isfinite(loss).item())
        for k, v in metrics.items():
            self.assertTrue(torch.isfinite(torch.tensor(v)).item(), f"Non-finite metric {k}={v}")
        loss.backward()
        for name, p in flow.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad in {name}")

    def test_frozen_translator_grad_flow_and_pure_32d_loss(self) -> None:
        torch.manual_seed(11)
        flow, len_pred, translator = _make_small_models()
        translator.eval()
        for p in translator.parameters():
            p.requires_grad_(False)

        bsz, l_seq = 3, 10
        z_chunk = torch.randn(bsz, 64)
        z_macro = torch.randn(bsz, 64)
        has_macro = torch.tensor([1.0, 0.0, 1.0])
        ctx_tokens = torch.randn(bsz, 5, 64)
        ctx_mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float32)
        target_ids = torch.randint(0, 60, (bsz, l_seq))
        target_h_sub = torch.randn(bsz, l_seq, 32)
        valid_len = torch.tensor([8, 5, 10])

        loss, _ = flow.compute_loss(
            target_ids=target_ids,
            target_h_sub=target_h_sub,
            valid_len=valid_len,
            z_chunk_wht=z_chunk,
            translator=translator,
            z_macro_wht=z_macro,
            has_macro=has_macro,
            beat_idx=torch.tensor([0, 1, 4]),
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            length_predictor=len_pred,
            sc_prob=1.0,
        )
        loss.backward()

        for name, p in translator.named_parameters():
            self.assertIsNone(p.grad, f"Frozen translator param {name} received grad")

        flow_has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in flow.parameters())
        len_has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in len_pred.parameters())
        self.assertTrue(flow_has_grad)
        self.assertTrue(len_has_grad)

    def test_sample_batch_ode_both_len_modes(self) -> None:
        torch.manual_seed(21)
        flow, len_pred, translator = _make_small_models()
        flow.eval()
        len_pred.eval()
        translator.eval()

        bsz = 2
        z_chunk = torch.randn(bsz, 64)
        z_macro = torch.randn(bsz, 64)
        ctx_tokens = torch.randn(bsz, 4, 64)
        ctx_mask = torch.ones(bsz, 4)
        true_len = torch.tensor([5, 9])
        tok = _DummyTokenizer()

        out_pred = flow.sample_batch(
            z_chunk_wht=z_chunk,
            translator=translator,
            z_macro_wht=z_macro,
            has_macro=torch.ones(bsz),
            beat_idx=torch.tensor([0, 1]),
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            length_predictor=len_pred,
            ode_steps=4,
            use_true_len=False,
            max_canvas_len=20,
            pad_token_id=63,
            tokenizer=tok,
        )
        self.assertEqual(out_pred["h_phys_gen"].shape[-1], 32)
        self.assertEqual(len(out_pred["gen_texts"]), bsz)
        self.assertTrue(torch.isfinite(out_pred["h_phys_gen"]).all().item())
        self.assertTrue((out_pred["gen_lens"] >= 1).all().item())

        out_ora = flow.sample_batch(
            z_chunk_wht=z_chunk,
            translator=translator,
            z_macro_wht=z_macro,
            has_macro=torch.zeros(bsz),
            beat_idx=torch.tensor([0, 1]),
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            length_predictor=len_pred,
            ode_steps=4,
            use_true_len=True,
            true_len=true_len,
            max_canvas_len=20,
            pad_token_id=63,
            tokenizer=tok,
        )
        self.assertEqual(out_ora["gen_lens"].tolist(), [5, 9])
        self.assertEqual([len(t) for t in out_ora["gen_texts"]], [5, 9])


if __name__ == "__main__":
    unittest.main(verbosity=2)
