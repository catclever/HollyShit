"""Unit tests for Phase 4 v4.1 Anchor-Locking MaskGIT-Flow Broca Decoder (CPU-only, <5s)."""

from __future__ import annotations

import unittest

import torch

from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA

try:
    import model.phase4_v4_anchor_flow_cuda_task_096 as v4_mod
except ModuleNotFoundError:
    import model.phase4_v4_anchor_flow_cuda as v4_mod


class _DummyTokenizer:
    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(65 + (int(tid) % 26)) for tid in token_ids)


def _make_small_models(vocab_size: int = 64, d_model: int = 64):
    flow = v4_mod.AnchorLockingBrocaFlowV4(
        d_sub=32,
        d_z=64,
        d_model=d_model,
        d_macro=64,
        d_ctx=64,
        d_flow=64,
        slot_bottleneck_dim=32,
        num_sem_slots=4,
        d_ptr=32,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        vocab_size=vocab_size,
        max_beats=8,
    )
    len_pred = v4_mod.AnchorV4ChunkLengthPredictor(
        d_z=64,
        d_model=d_model,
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


class TestAnchorLockingBrocaFlowV4(unittest.TestCase):
    def test_k4_semantic_slots_strict_zero_char_leak(self) -> None:
        torch.manual_seed(11)
        d_sub, d_model = 32, 128
        w_sub_raw = torch.randn(d_sub, d_model) * 3.0
        q_ortho = v4_mod.orthonormalize_subspace_rows_f64(w_sub_raw)

        ortho_err = (q_ortho @ q_ortho.T - torch.eye(d_sub)).abs().max().item()
        self.assertLess(ortho_err, 1e-6)

        # Large-norm random hidden states; row 0 has L=10, row 1 has L=2 (< 4)
        h_tokens = torch.randn(2, 10, d_model) * 15.0
        valid_mask = torch.zeros(2, 10)
        valid_mask[0, :10] = 1.0
        valid_mask[1, :2] = 1.0

        slots, slot_valid = v4_mod.extract_k_semantic_slots(h_tokens, valid_mask, q_ortho, num_slots=4)
        self.assertEqual(tuple(slots.shape), (2, 4, d_model))
        self.assertEqual(tuple(slot_valid.shape), (2, 4))
        self.assertEqual(slots.dtype, torch.float32)

        leak = torch.matmul(slots, q_ortho.T).abs().max().item()
        self.assertLess(leak, 1e-5)

        self.assertTrue(torch.equal(slot_valid[0], torch.tensor([1.0, 1.0, 1.0, 1.0])))
        self.assertEqual(int(slot_valid[1].sum().item()), 2)
        invalid_mask = slot_valid < 0.5
        self.assertEqual(slots[invalid_mask].abs().max().item(), 0.0)

    def test_span_pointer_position_invariant_and_empty_safe(self) -> None:
        torch.manual_seed(23)
        ptr = v4_mod.ExactSpanPointer32D(d_flow=64, d_ctx=64, d_ptr=32, d_sub=32)
        ptr.eval()
        self.assertAlmostEqual(float(ptr.sink_logit.item()), 1.0, places=5)

        bsz, seq_len, pool_m = 2, 7, 9
        h_dec = torch.randn(bsz, seq_len, 64)
        a_tokens = torch.randn(bsz, pool_m, 64)
        a_h_sub = torch.randn(bsz, pool_m, 32)
        a_mask = torch.tensor(
            [[1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 1, 0, 0]],
            dtype=torch.float32,
        )

        perm = torch.tensor([4, 0, 8, 2, 6, 1, 7, 3, 5], dtype=torch.long)
        with torch.no_grad():
            h_cp, p_cp = ptr(h_dec, a_tokens, a_h_sub, a_mask)
            h_cp_p, p_cp_p, details = ptr(h_dec, a_tokens[:, perm], a_h_sub[:, perm], a_mask[:, perm], return_details=True)

        self.assertEqual(tuple(h_cp.shape), (bsz, seq_len, 32))
        self.assertEqual(tuple(p_cp.shape), (bsz, seq_len, 1))
        self.assertIn("w_cond", details)
        self.assertIn("logits_active", details)
        self.assertEqual(tuple(details["w_cond"].shape), (bsz, seq_len, pool_m))
        self.assertLess((h_cp - h_cp_p).abs().max().item(), 1e-5)
        self.assertLess((p_cp - p_cp_p).abs().max().item(), 1e-5)

        # All-zero a_mask must force exact p_copy == 0.0 and finite outputs
        zero_mask = torch.zeros_like(a_mask)
        with torch.no_grad():
            h_empty, p_empty = ptr(h_dec, a_tokens * 100.0, a_h_sub * 100.0, zero_mask)
            h_m0, p_m0, d_m0 = ptr(h_dec, a_tokens[:, :0], a_h_sub[:, :0], zero_mask[:, :0], return_details=True)
        self.assertTrue(torch.isfinite(h_empty).all() and torch.isfinite(p_empty).all())
        self.assertEqual(p_empty.abs().max().item(), 0.0)
        self.assertEqual(h_empty.abs().max().item(), 0.0)
        self.assertEqual(p_m0.abs().max().item(), 0.0)
        self.assertEqual(tuple(d_m0["w_cond"].shape), (bsz, seq_len, 0))

    def test_length_predictor_radial_scale_invariance(self) -> None:
        torch.manual_seed(29)
        _, len_pred, _ = _make_small_models(vocab_size=64, d_model=64)
        len_pred.eval()

        bsz = 3
        z_chunk = torch.randn(bsz, 64)
        sem_slots = torch.randn(bsz, 4, 64)
        sem_valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)
        z_macro = torch.randn(bsz, 64)
        has_macro = torch.tensor([1.0, 0.0, 1.0])
        beat_idx = torch.tensor([0, 2, 1])
        ctx_tokens = torch.randn(bsz, 5, 64)
        ctx_mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float32)

        with torch.no_grad():
            out_base = len_pred(
                z_chunk, sem_slots=sem_slots, sem_slot_valid=sem_valid,
                z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
                ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
            )
            for alpha in (0.85, 0.55, 1.75):
                out_scaled = len_pred(
                    alpha * z_chunk, sem_slots=alpha * sem_slots, sem_slot_valid=sem_valid,
                    z_macro_wht=alpha * z_macro, has_macro=has_macro, beat_idx=beat_idx,
                    ctx_tokens=alpha * ctx_tokens, ctx_mask=ctx_mask,
                )
                self.assertTrue(torch.isfinite(out_scaled).all())
                self.assertLess((out_base - out_scaled).abs().max().item(), 1e-4)

    def test_loss_stutter_non_repeat_vs_true_double(self) -> None:
        torch.manual_seed(31)
        flow, len_pred, translator = _make_small_models(vocab_size=64, d_model=64)
        for p in translator.parameters():
            p.requires_grad_(False)
        translator.eval()

        bsz, l_max = 2, 4
        valid_len = torch.tensor([4, 4])
        z_chunk = torch.randn(bsz, 64)
        sem_slots = torch.randn(bsz, 4, 64)
        sem_slot_valid = torch.ones(bsz, 4)

        # True adjacent repeats ([5, 5, 5, 5]) must NOT trigger stutter penalty
        tgt_repeat = torch.full((bsz, l_max), 5, dtype=torch.long)
        tgt_h = torch.randn(bsz, l_max, 32)
        with torch.no_grad():
            _, m_rep = flow.compute_loss(
                tgt_repeat, tgt_h, valid_len, z_chunk, sem_slots, sem_slot_valid, translator,
                length_predictor=len_pred, full_mask_prob=1.0, sc_prob=0.0,
                canvas_margin=2, max_canvas_len=8, pad_token_id=63,
            )
        self.assertEqual(m_rep["loss_stutter"], 0.0)

        # Non-repeating GT ([1, 2, 3, 4]) starting from a collapsed/stuttering output
        # triggers stutter > 0 and drops cleanly under optimization
        with torch.no_grad():
            flow.out_32.weight.zero_()
            flow.out_32.bias.copy_(flow.whiten_sub(flow.proto_unit[5]))
        tgt_distinct = torch.tensor([[1, 2, 3, 4], [10, 11, 12, 13]], dtype=torch.long)
        opt = torch.optim.AdamW(flow.parameters(), lr=5e-3)
        stut_vals = []
        for _ in range(10):
            torch.manual_seed(123)
            opt.zero_grad(set_to_none=True)
            loss, m_dist = flow.compute_loss(
                tgt_distinct, tgt_h, valid_len, z_chunk, sem_slots, sem_slot_valid, translator,
                length_predictor=len_pred, full_mask_prob=1.0, sc_prob=0.0,
                canvas_margin=2, max_canvas_len=8, pad_token_id=63,
            )
            loss.backward()
            opt.step()
            stut_vals.append(m_dist["loss_stutter"])
        self.assertGreater(stut_vals[0], 0.0)
        self.assertLess(stut_vals[-1], stut_vals[0])

    def test_loss_ptr_grad_flows_to_span_pointer(self) -> None:
        torch.manual_seed(41)
        flow, len_pred, translator = _make_small_models(vocab_size=64, d_model=64)
        for p in translator.parameters():
            p.requires_grad_(False)
        translator.eval()

        bsz, l_max = 2, 6
        target_ids = torch.tensor([[42, 43, 1, 2, 3, 4], [44, 2, 3, 4, 5, 6]], dtype=torch.long)
        target_h_sub = torch.randn(bsz, l_max, 32)
        valid_len = torch.tensor([6, 6])
        z_chunk = torch.randn(bsz, 64)
        sem_slots = torch.randn(bsz, 4, 64)
        sem_slot_valid = torch.ones(bsz, 4)
        a_ids = torch.tensor([[42, 43, 50, 51, 63], [44, 52, 53, 63, 63]], dtype=torch.long)
        a_tokens = torch.randn(bsz, 5, 64)
        a_h_sub = torch.randn(bsz, 5, 32)
        a_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)

        flow.zero_grad(set_to_none=True)
        loss, metrics = flow.compute_loss(
            target_ids, target_h_sub, valid_len, z_chunk, sem_slots, sem_slot_valid, translator,
            a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask, length_predictor=len_pred,
            full_mask_prob=1.0, sc_prob=0.0, canvas_margin=2, max_canvas_len=10,
            pad_token_id=63, a_ids=a_ids,
        )
        self.assertGreater(metrics["loss_ptr"], 0.0)
        loss.backward()
        for pname in ("q_proj.weight", "k_proj.weight", "sink_logit"):
            g = dict(flow.span_pointer.named_parameters())[pname].grad
            self.assertIsNotNone(g, f"Missing grad for span_pointer.{pname}")
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().sum().item(), 0.0)

    def test_anchor_maskgit_training_and_frozen_translator_grad(self) -> None:
        torch.manual_seed(37)
        flow, len_pred, translator = _make_small_models(vocab_size=64, d_model=64)
        for p in translator.parameters():
            p.requires_grad_(False)
        translator.eval()

        bsz, l_max = 4, 8
        target_ids = torch.randint(0, 60, (bsz, l_max))
        target_h_sub = torch.randn(bsz, l_max, 32)
        valid_len = torch.tensor([8, 6, 5, 4])
        z_chunk = torch.randn(bsz, 64)
        sem_slots = torch.randn(bsz, 4, 64)
        sem_slot_valid = torch.ones(bsz, 4)
        z_macro = torch.randn(bsz, 64)
        has_macro = torch.tensor([1.0, 0.0, 1.0, 1.0])
        beat_idx = torch.tensor([0, 1, 2, 3])
        ctx_tokens = torch.randn(bsz, 5, 64)
        ctx_mask = torch.ones(bsz, 5)
        a_tokens = torch.randn(bsz, 6, 64)
        a_h_sub = torch.randn(bsz, 6, 32)
        a_mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.float32)

        for full_prob in (1.0, 0.30):
            flow.zero_grad(set_to_none=True)
            len_pred.zero_grad(set_to_none=True)
            loss, metrics = flow.compute_loss(
                target_ids, target_h_sub, valid_len, z_chunk, sem_slots, sem_slot_valid, translator,
                z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx,
                ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
                length_predictor=len_pred, full_mask_prob=full_prob, sc_prob=0.50,
                canvas_margin=4, max_canvas_len=16, pad_token_id=63,
            )
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("mean_p_copy", metrics)
            self.assertIn("loss_stutter", metrics)
            self.assertIn("loss_ptr", metrics)
            loss.backward()

            for p in translator.parameters():
                self.assertIsNone(p.grad)

            for mod_name, mod in (
                ("flow.out_32", flow.out_32),
                ("flow.sem_slot_bottleneck", flow.sem_slot_bottleneck),
                ("flow.span_pointer", flow.span_pointer),
                ("len_pred", len_pred),
            ):
                grads = [p.grad for p in mod.parameters() if p.requires_grad and p.grad is not None]
                self.assertTrue(len(grads) > 0, f"Missing grads in {mod_name}")
                self.assertTrue(all(torch.isfinite(g).all() for g in grads), f"Non-finite grads in {mod_name}")
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.0, f"Zero grads in {mod_name}")

            if full_prob < 1.0 and metrics["locked_frac"] > 0.0:
                self.assertIsNotNone(flow.locked_tok_proj.weight.grad)
                self.assertGreater(flow.locked_tok_proj.weight.grad.abs().sum().item(), 0.0)

    def test_4round_anchor_locking_and_1round_ablation_sampling(self) -> None:
        torch.manual_seed(53)
        flow, len_pred, translator = _make_small_models(vocab_size=64, d_model=64)
        flow.eval()
        len_pred.eval()
        translator.eval()
        tok = _DummyTokenizer()

        bsz = 2
        z_chunk = torch.randn(bsz, 64)
        sem_slots = torch.randn(bsz, 4, 64)
        sem_slot_valid = torch.ones(bsz, 4)
        ctx_tokens = torch.randn(bsz, 4, 64)
        ctx_mask = torch.ones(bsz, 4)
        a_tokens = torch.randn(bsz, 5, 64)
        a_h_sub = torch.randn(bsz, 5, 32)
        a_mask = torch.ones(bsz, 5)
        true_len = torch.tensor([7, 5])

        for num_rounds, steps_per_round, use_true in ((4, 4, False), (4, 4, True), (1, 12, False)):
            res = flow.sample_batch_anchor_lock(
                z_chunk, sem_slots, sem_slot_valid, translator,
                ctx_tokens=ctx_tokens, ctx_mask=ctx_mask, a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask,
                length_predictor=len_pred, num_rounds=num_rounds, ode_steps_per_round=steps_per_round,
                use_true_len=use_true, true_len=true_len, canvas_margin=4, max_canvas_len=16,
                pad_token_id=63, tokenizer=tok, generator=torch.Generator().manual_seed(99),
            )
            self.assertEqual(res["h_phys_gen"].ndim, 3)
            self.assertEqual(res["h_phys_gen"].size(0), bsz)
            self.assertEqual(res["h_phys_gen"].size(2), 32)
            self.assertTrue(torch.isfinite(res["h_phys_gen"]).all())
            self.assertEqual(len(res["gen_texts"]), bsz)
            self.assertTrue(all(len(s) >= 1 for s in res["gen_texts"]))
            self.assertGreaterEqual(res["mean_p_copy"], 0.0)
            self.assertLessEqual(res["mean_p_copy"], 1.0)
            if use_true:
                self.assertTrue(torch.equal(res["gen_lens"], true_len))

    def test_locked_slots_preserved_across_rounds(self) -> None:
        torch.manual_seed(71)
        flow, len_pred, translator = _make_small_models(vocab_size=64, d_model=64)
        flow.eval()
        translator.eval()

        bsz = 2
        z_chunk = torch.randn(bsz, 64)
        sem_slots = torch.randn(bsz, 4, 64)
        sem_slot_valid = torch.ones(bsz, 4)
        true_len = torch.tensor([8, 6])

        res = flow.sample_batch_anchor_lock(
            z_chunk, sem_slots, sem_slot_valid, translator,
            length_predictor=len_pred, num_rounds=4, ode_steps_per_round=3,
            use_true_len=True, true_len=true_len, canvas_margin=4, max_canvas_len=16,
            pad_token_id=63, generator=torch.Generator().manual_seed(123), return_round_trace=True,
        )
        trace = res["round_trace"]
        self.assertEqual(len(trace), 4)

        lock_r0 = trace[0]["locked_mask"]
        x_lock_r0 = trace[0]["x_locked_wht"]
        ids_r0 = trace[0]["locked_ids"]
        self.assertEqual(int(lock_r0[0].sum().item()), 2)
        self.assertEqual(int(lock_r0[1].sum().item()), 2)

        for r in range(1, 4):
            prev_lock = trace[r - 1]["locked_mask"]
            prev_x = trace[r - 1]["x_locked_wht"]
            cur_lock = trace[r]["locked_mask"]
            # Monotonic locking & bit-exact preservation across subsequent ODE updates
            self.assertFalse((prev_lock & (~cur_lock)).any().item())
            self.assertEqual((trace[r]["x_cur"][prev_lock] - prev_x[prev_lock]).abs().max().item(), 0.0)
            self.assertTrue(torch.equal(trace[r]["locked_ids"][lock_r0], ids_r0[lock_r0]))

        expected_phys_r0 = flow.unwhiten_sub(x_lock_r0)
        self.assertLess((res["h_phys_gen"][lock_r0] - expected_phys_r0[lock_r0]).abs().max().item(), 1e-6)

    def test_pure_zgod_mode_internal_phrase_expansion_and_clean_len_head(self) -> None:
        torch.manual_seed(96)
        vocab_size, d_model = 64, 64
        flow = v4_mod.AnchorLockingBrocaFlowV4(
            d_sub=32, d_z=64, d_model=d_model, d_macro=64, d_ctx=64, d_flow=64,
            num_sem_slots=0, d_ptr=32, n_layers=2, n_heads=4, ffn_mult=2,
            vocab_size=vocab_size, max_beats=8,
        )
        len_pred = v4_mod.AnchorV4ChunkLengthPredictor(
            d_z=64, d_model=d_model, d_macro=64, d_ctx=64, d_beat=16, hidden_dim=64, max_beats=8,
        )
        translator = ContinuousToTextTranslator32DCUDA(d_sub=32, hidden_dim=64, vocab_size=vocab_size)
        for p in translator.parameters():
            p.requires_grad_(False)
        translator.eval()

        # Verify pure z_god architecture: no external sem_slot modules, has internal 4-phrase expander
        self.assertIsNone(flow.sem_slot_bottleneck)
        self.assertIsNone(flow.sem_slot_order_emb)
        self.assertIsNone(flow.sem_slot_summary_proj)
        self.assertIsNotNone(flow.z_internal_phrase_proj)
        self.assertIsNotNone(flow.z_internal_phrase_order)
        self.assertIsNotNone(flow.z_internal_phrase_summary)

        bsz, l_max = 2, 6
        z_clean = torch.randn(bsz, 64)
        z_noisy = z_clean + 2.5 * torch.randn(bsz, 64)
        t_glob = torch.tensor([0.3, 0.7])
        cond_a, kv_a, valid_a = flow.build_conditioning(t_glob, z_clean, sem_slots=None, sem_slot_valid=None)
        cond_b, kv_b, valid_b = flow.build_conditioning(
            t_glob, z_clean, sem_slots=torch.randn(bsz, 4, d_model) * 100.0, sem_slot_valid=torch.ones(bsz, 4)
        )
        # Strictly zero external sem_slots/h_perp read in pure z_god mode
        self.assertEqual(tuple(kv_a.shape), (bsz, 10, 64))
        self.assertTrue(torch.equal(valid_a[:, 4:8], torch.ones((bsz, 4), dtype=torch.bool)))
        self.assertEqual((cond_a - cond_b).abs().max().item(), 0.0)
        self.assertEqual((kv_a - kv_b).abs().max().item(), 0.0)

        target_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [10, 11, 12, 13, 14, 15]], dtype=torch.long)
        target_h_sub = torch.randn(bsz, l_max, 32)
        valid_len = torch.tensor([6, 5])
        a_ids = torch.tensor([[1, 2, 50, 63], [10, 11, 51, 63]], dtype=torch.long)
        a_tokens = torch.randn(bsz, 4, 64)
        a_h_sub = torch.randn(bsz, 4, 32)
        a_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.bool)

        # Clean length-head conditioning matches un-noised z_clean exactly
        expected_len_loss = float(
            torch.nn.functional.smooth_l1_loss(
                len_pred(z_clean, sem_slots=None, sem_slot_valid=None).float(),
                valid_len.float(),
                beta=1.5,
            ).item()
        )
        torch.manual_seed(777)
        loss_05, m_05 = flow.compute_loss(
            target_ids=target_ids, target_h_sub=target_h_sub, valid_len=valid_len,
            z_chunk_wht=z_noisy, sem_slots=None, sem_slot_valid=None, translator=translator,
            a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask, a_ids=a_ids,
            length_predictor=len_pred, full_mask_prob=1.0, sc_prob=0.0,
            canvas_margin=2, max_canvas_len=10, pad_token_id=63,
            z_chunk_clean_wht=z_clean, stutter_weight=0.50,
        )
        torch.manual_seed(777)
        loss_15, m_15 = flow.compute_loss(
            target_ids=target_ids, target_h_sub=target_h_sub, valid_len=valid_len,
            z_chunk_wht=z_noisy, sem_slots=None, sem_slot_valid=None, translator=translator,
            a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask, a_ids=a_ids,
            length_predictor=len_pred, full_mask_prob=1.0, sc_prob=0.0,
            canvas_margin=2, max_canvas_len=10, pad_token_id=63,
            z_chunk_clean_wht=z_clean, stutter_weight=15.0,
        )
        self.assertAlmostEqual(m_15["loss_len"], expected_len_loss, places=5)
        self.assertGreater(m_15["loss_stutter"], 0.0)
        self.assertAlmostEqual(
            float((loss_15 - loss_05).item()),
            14.5 * m_15["loss_stutter"],
            places=4,
        )

        flow.zero_grad(set_to_none=True)
        len_pred.zero_grad(set_to_none=True)
        loss_15.backward()
        for p in translator.parameters():
            self.assertIsNone(p.grad)
        for name, tensor in (
            ("z_internal_phrase_proj", flow.z_internal_phrase_proj[0].weight),
            ("z_internal_phrase_order", flow.z_internal_phrase_order),
            ("z_internal_phrase_summary", flow.z_internal_phrase_summary.weight),
            ("out_32", flow.out_32.weight),
            ("span_pointer", flow.span_pointer.q_proj.weight),
            ("len_pred", len_pred.mlp[0].weight),
        ):
            self.assertIsNotNone(tensor.grad, f"Missing grad for {name}")
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0.0)

        # 4-round sampling with zero h_perp / sem_slots=None
        flow.eval()
        len_pred.eval()
        res = flow.sample_batch_anchor_lock(
            z_chunk_wht=z_clean, sem_slots=None, sem_slot_valid=None, translator=translator,
            a_tokens=a_tokens, a_h_sub=a_h_sub, a_mask=a_mask, length_predictor=len_pred,
            num_rounds=4, ode_steps_per_round=2, canvas_margin=4, max_canvas_len=16,
            pad_token_id=63, tokenizer=_DummyTokenizer(), generator=torch.Generator().manual_seed(96),
        )
        self.assertEqual(tuple(res["h_phys_gen"].shape[:1]) + tuple(res["h_phys_gen"].shape[2:]), (bsz, 32))
        self.assertTrue(torch.isfinite(res["h_phys_gen"]).all())
        self.assertEqual(len(res["gen_texts"]), bsz)
        self.assertTrue(all(len(s) >= 1 for s in res["gen_texts"]))


if __name__ == "__main__":
    unittest.main()
