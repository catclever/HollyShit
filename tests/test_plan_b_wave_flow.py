import importlib
import os
import sys
import unittest
import warnings

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _import_wave_module():
    for mod_name in (
        "evals.verify_plan_b_wave_flow",
        "evals.verify_plan_b_wave_flow_task_075",
    ):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    raise ImportError("Unable to import Plan B Wave Flow verification module (#075)")


class _StubTokenizer:
    pad_token_id = 256
    unk_token_id = 257
    bos_token_id = 258
    eos_token_id = 259

    def decode(self, ids, skip_special_tokens=True):
        special = {self.pad_token_id, self.unk_token_id, self.bos_token_id, self.eos_token_id}
        kept = [chr(65 + (i % 26)) for i in ids if not (skip_special_tokens and i in special)]
        return "".join(kept)


class TestPlanBWaveFlow(unittest.TestCase):
    def test_per_slot_timestep_locked_grounding_forward_backward_l16_l64(self):
        mod = _import_wave_module()
        torch.manual_seed(7)

        vocab_size, d_sub, d_model, z_dim = 512, 32, 1024, 1024
        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        sub_mean = torch.randn(d_sub) * 0.15
        sub_std = torch.rand(d_sub) * 0.4 + 0.8

        # Pass tok_emb_unit=None to verify automatic unit embedding buffer initialization
        flow = mod.BrocaWaveFlowLeftBrain(
            proto_unit=proto_unit,
            tok_emb_unit=None,
            sub_mean=sub_mean,
            sub_std=sub_std,
            vocab_size=vocab_size,
            d_sub=d_sub,
            d_model=d_model,
            z_dim=z_dim,
            d_flow=512,
            n_heads=8,
            n_layers=6,
            max_seq_len=128,
        )
        len_pred = mod.ClauseLengthPredictor(d_model=d_model, z_dim=z_dim, hidden_dim=256)

        self.assertEqual(flow.slot_in_proj.in_features, 67)
        self.assertEqual(flow.tok_emb_unit.shape, (vocab_size, d_model))

        zeros = torch.zeros(2, 4, d_sub)
        self.assertTrue(torch.allclose(flow.unwhiten_sub(flow.whiten_sub(zeros)), zeros, atol=1e-5))

        b, l_ctx = 2, 10
        s_pool_wht = torch.randn(b, d_model)
        z_god_wht = torch.randn(b, z_dim)
        ctx_tokens = torch.randn(b, l_ctx, d_model)
        ctx_mask_all_pad = torch.zeros(b, l_ctx)

        # Verify forward/backward at BOTH L=16 and L=64 (>32 wall) with all-PAD ctx_mask NaN safety
        for l_seq in (16, 64):
            flow.train()
            len_pred.train()

            true_len = torch.tensor([l_seq - 6, l_seq - 2], dtype=torch.long)
            pos = torch.arange(l_seq).unsqueeze(0).expand(b, l_seq)
            t_mask = (pos < true_len.unsqueeze(1)).float()
            c_mask = (pos < torch.clamp(true_len.unsqueeze(1) + 6, max=l_seq)).float()
            rel_pos = pos.float() / (true_len.unsqueeze(1).float() - 1.0).clamp(min=1.0)

            # Construct heterogeneous wave per-slot timesteps: [0..6) locked at 1.0, [6..12) active, [12..) draft
            t_slot = torch.full((b, l_seq), 0.45, dtype=torch.float32)
            t_slot[:, :6] = 1.0
            t_slot[:, 6:12] = 0.72
            locked_mask = torch.zeros(b, l_seq, dtype=torch.float32)
            locked_mask[:, :6] = 1.0
            committed_ids = torch.randint(0, vocab_size, (b, l_seq))

            x_1 = torch.randn(b, l_seq, d_sub) * t_mask.unsqueeze(-1)
            x_t = (1.0 - t_slot.unsqueeze(-1)) * torch.randn(b, l_seq, d_sub) + t_slot.unsqueeze(-1) * x_1
            x1_sc = torch.where((locked_mask > 0.5).unsqueeze(-1), x_1, 0.2 * x_1)
            sc_flag = torch.ones(b, l_seq)

            x1_pred, valid_logits, aux = flow(
                x_t=x_t,
                t_slot=t_slot,
                s_pool_wht=s_pool_wht,
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask_all_pad,
                locked_mask=locked_mask,
                committed_ids=committed_ids,
                canvas_mask=c_mask,
                rel_pos=rel_pos,
                x1_sc=x1_sc,
                sc_flag=sc_flag,
            )
            pred_l = len_pred(s_pool_wht, z_god_wht, ctx_tokens, ctx_mask_all_pad)

            self.assertEqual(x1_pred.shape, (b, l_seq, d_sub))
            self.assertEqual(valid_logits.shape, (b, l_seq))
            self.assertEqual(aux["h_phys"].shape, (b, l_seq, d_sub))
            self.assertTrue(torch.isfinite(x1_pred).all(), f"Non-finite x1_pred at L={l_seq}")
            self.assertTrue(torch.isfinite(valid_logits).all(), f"Non-finite valid_logits at L={l_seq}")
            self.assertTrue(torch.isfinite(pred_l).all(), f"Non-finite pred_l at L={l_seq}")

            # Supervise strictly unlocked slots to verify gradients propagate into committed_tok_proj too
            unlk_valid = (t_mask > 0) & (locked_mask < 0.5)
            loss_x1 = F.mse_loss(x1_pred[unlk_valid], x_1[unlk_valid])
            adj_mask = (t_mask[:, :-1] > 0) & (t_mask[:, 1:] > 0) & (locked_mask[:, 1:] < 0.5)
            loss_adj = F.mse_loss(
                (x1_pred[:, 1:] - x1_pred[:, :-1])[adj_mask],
                (x_1[:, 1:] - x_1[:, :-1])[adj_mask],
            )
            sims = F.normalize(aux["h_phys"][unlk_valid], dim=-1) @ flow.proto_unit.t()
            ce_slot = F.cross_entropy(sims * 20.0, committed_ids[unlk_valid], reduction="none")
            loss_ce = ((0.2 + 0.8 * t_slot[unlk_valid]) * ce_slot).mean()
            gate_unlk = (c_mask > 0) & (locked_mask < 0.5)
            loss_gate = F.binary_cross_entropy_with_logits(valid_logits[gate_unlk], t_mask[gate_unlk])
            loss_len = F.smooth_l1_loss(pred_l, true_len.float(), beta=2.0)

            loss = loss_x1 + 0.5 * loss_adj + 0.75 * loss_ce + 0.5 * loss_gate + 0.1 * loss_len
            flow.zero_grad()
            len_pred.zero_grad()
            loss.backward()

            self.assertGreater(flow.slot_in_proj.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(flow.committed_tok_proj[0].weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(flow.intent_proj.weight.grad.abs().sum().item(), 0.0)
            for idx, blk in enumerate(flow.blocks):
                self.assertGreater(blk.sa_q.weight.grad.abs().sum().item(), 0.0, f"L={l_seq} blk {idx} sa_q")
                self.assertGreater(blk.ca_q.weight.grad.abs().sum().item(), 0.0, f"L={l_seq} blk {idx} ca_q")
                self.assertGreater(blk.dw_conv.weight.grad.abs().sum().item(), 0.0, f"L={l_seq} blk {idx} dw")
                self.assertGreater(blk.fc1.weight.grad.abs().sum().item(), 0.0, f"L={l_seq} blk {idx} fc1")
                self.assertGreater(blk.adaLN[1].weight.grad.abs().sum().item(), 0.0, f"L={l_seq} blk {idx} adaLN")
            self.assertGreater(flow.out_32.weight.grad.abs().sum().item(), 0.0)
            self.assertIsNotNone(flow.proto_gate.grad)
            self.assertGreater(flow.proto_gate.grad.abs().item(), 0.0)
            self.assertGreater(flow.valid_gate_head.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(len_pred.head[-1].weight.grad.abs().sum().item(), 0.0)

        # Verify eval-mode determinism (10% committed token dropout disabled when eval)
        flow.eval()
        with torch.no_grad():
            y1, _, _ = flow(
                x_t=x_t,
                t_slot=t_slot,
                s_pool_wht=s_pool_wht,
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask_all_pad,
                locked_mask=locked_mask,
                committed_ids=committed_ids,
                canvas_mask=c_mask,
                rel_pos=rel_pos,
            )
            y2, _, _ = flow(
                x_t=x_t,
                t_slot=t_slot,
                s_pool_wht=s_pool_wht,
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask_all_pad,
                locked_mask=locked_mask,
                committed_ids=committed_ids,
                canvas_mask=c_mask,
                rel_pos=rel_pos,
            )
        self.assertTrue(torch.allclose(y1, y2, atol=1e-6))

    def test_all_3_sample_modes_and_consistent_plus6_canvas(self):
        mod = _import_wave_module()
        torch.manual_seed(11)

        vocab_size, d_sub, d_model, z_dim = 512, 32, 1024, 1024
        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        tok_emb_unit = F.normalize(torch.randn(vocab_size, d_model), p=2, dim=-1)
        flow = mod.BrocaWaveFlowLeftBrain(
            proto_unit=proto_unit,
            tok_emb_unit=tok_emb_unit,
            vocab_size=vocab_size,
            d_sub=d_sub,
            d_model=d_model,
            z_dim=z_dim,
            d_flow=512,
            n_heads=8,
            n_layers=6,
            max_seq_len=128,
        )
        len_pred = mod.ClauseLengthPredictor(d_model=d_model, z_dim=z_dim, hidden_dim=256)
        translator = mod.ContinuousToTextTranslator32D(
            d_sub=d_sub, hidden_dim=256, vocab_size=vocab_size
        )
        tok = _StubTokenizer()

        b, l_ctx = 2, 8
        s_pool_wht = torch.randn(b, d_model)
        z_god_wht = torch.randn(b, z_dim)
        ctx_tokens = torch.randn(b, l_ctx, d_model)
        ctx_mask = torch.ones(b, l_ctx)
        true_len = torch.tensor([14, 40], dtype=torch.long)

        for mode in ("parallel_1shot", "b1_blockwise", "wave_2plus1"):
            gen_pred = torch.Generator(device="cpu").manual_seed(99)
            out_pred = flow.sample(
                s_pool_wht=s_pool_wht,
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                mode=mode,
                block_size=6,
                t_draft=0.45,
                draft_steps=2,
                block_steps=2,
                ode_steps_1shot=3,
                use_true_len=False,
                length_predictor=len_pred,
                translator=translator,
                tokenizer=tok,
                max_target_len=88,
                generator=gen_pred,
            )
            expected_pred_canvas = (
                out_pred["pred_len"].round().long().clamp(min=2, max=88) + 6
            ).clamp(min=6, max=88)
            self.assertEqual(out_pred["l_item_canvas"].tolist(), expected_pred_canvas.tolist())
            self.assertEqual(out_pred["h_sub_gen"].shape[-1], 32)
            self.assertTrue(torch.isfinite(out_pred["h_sub_gen"]).all(), f"Non-finite h_sub_gen in {mode}")
            self.assertEqual(len(out_pred["gen_id_seqs"]), b)
            self.assertEqual(len(out_pred["gen_texts"]), b)
            self.assertEqual(len(out_pred["gen_confs"]), b)

            gen_ora = torch.Generator(device="cpu").manual_seed(101)
            out_ora = flow.sample(
                s_pool_wht=s_pool_wht,
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                mode=mode,
                block_size=6,
                t_draft=0.45,
                draft_steps=2,
                block_steps=2,
                ode_steps_1shot=3,
                use_true_len=True,
                true_len=true_len,
                length_predictor=len_pred,
                translator=translator,
                tokenizer=tok,
                max_target_len=88,
                generator=gen_ora,
            )
            # Consistent +6 canvas: [14 + 6, 40 + 6] = [20, 46] -> max canvas 46 (>32 tokens!)
            self.assertEqual(out_ora["l_item_canvas"].tolist(), [20, 46])
            self.assertEqual(out_ora["h_sub_gen"].shape, (b, 46, 32))
            self.assertEqual(out_ora["pred_ids_full"].shape, (b, 46))
            self.assertTrue(torch.isfinite(out_ora["x1_pred"]).all(), f"Non-finite x1_pred in {mode}")
            self.assertTrue(torch.isfinite(out_ora["valid_gate_logits"]).all())

        # Verify char_bigram_f1 metric helper
        self.assertAlmostEqual(mod.char_bigram_f1("人工智能系统", "人工智能系统"), 1.0, places=6)
        self.assertEqual(mod.char_bigram_f1("甲乙丙", "丁戊己"), 0.0)
        self.assertGreater(mod.char_bigram_f1("人工智能模型", "人工智能系统"), 0.5)

    def test_upgraded_translator_32d_center_mask_decoupled_head_and_pad_noise(self):
        mod = _import_wave_module()
        torch.manual_seed(23)

        b, l, d_sub, vocab_size = 2, 12, 32, 512
        translator = mod.ContinuousToTextTranslator32D(
            d_sub=d_sub, hidden_dim=256, vocab_size=vocab_size
        )
        translator.train()

        x = torch.randn(b, l, d_sub)
        vocab_logits, valid_logits = translator(x, apply_neighbor_jitter=False)
        self.assertEqual(vocab_logits.shape, (b, l, vocab_size))
        self.assertEqual(valid_logits.shape, (b, l, 2))

        # 1) Center tap weight [:, :, 1] strictly zero-masked in gradient & forward
        tgt_tok = torch.randint(0, vocab_size, (b, l))
        loss_tok = F.cross_entropy(vocab_logits.view(-1, vocab_size), tgt_tok.view(-1))
        translator.zero_grad()
        loss_tok.backward()

        self.assertGreater(translator.anchor_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(translator.neighbor_conv.weight.grad[:, :, 1].abs().max().item(), 0.0)
        self.assertGreater(translator.neighbor_conv.weight.grad[:, :, 0].abs().sum().item(), 0.0)
        self.assertGreater(translator.neighbor_conv.weight.grad[:, :, 2].abs().sum().item(), 0.0)
        self.assertIsNone(translator.valid_head[0].weight.grad)

        # 2) Decoupled valid_head backward leaves vocab_head untouched
        translator.zero_grad()
        _, valid_logits_2 = translator(x, apply_neighbor_jitter=False)
        tgt_valid = torch.randint(0, 2, (b, l))
        F.cross_entropy(valid_logits_2.view(-1, 2), tgt_valid.view(-1)).backward()
        self.assertIsNone(translator.vocab_head.weight.grad)
        self.assertGreater(translator.valid_head[0].weight.grad.abs().sum().item(), 0.0)

        # 3) Center tap invariance in neighbor conv
        x_alt = x.clone()
        x_alt[:, 5, :] += 12.0
        w_masked = translator.neighbor_conv.weight * translator.center_zero_mask
        nbr_1 = F.conv1d(x.transpose(1, 2), w_masked, translator.neighbor_conv.bias, padding=1)
        nbr_2 = F.conv1d(x_alt.transpose(1, 2), w_masked, translator.neighbor_conv.bias, padding=1)
        self.assertTrue(torch.allclose(nbr_1[:, :, 5], nbr_2[:, :, 5], atol=1e-6))

        # 4) Verify train_translator_32d with widened u ~ U(0, 0.25) PAD noise emits zero UserWarnings
        n_syn = 8
        pad_id = 256
        syn_ids = torch.randint(0, vocab_size, (n_syn, l), dtype=torch.int16)
        syn_ids[:, 8:] = pad_id
        syn_h = torch.randn(n_syn, l, d_sub, dtype=torch.float16)
        syn_h[:, 8:] = 0.0
        syn_cache = {
            "pad_id": pad_id,
            "target_ids": syn_ids,
            "target_len": torch.full((n_syn,), 8, dtype=torch.int16),
            "target_h_sub": syn_h,
        }
        syn_stats = {"sub_std": torch.ones(d_sub, dtype=torch.float32)}

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tr_summary = mod.train_translator_32d(
                translator,
                syn_cache,
                syn_stats,
                steps=3,
                device=torch.device("cpu"),
                batch_size=4,
            )
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(len(user_warnings), 0, f"Unexpected UserWarnings: {user_warnings}")
        self.assertIn("final_train_pad_acc", tr_summary)

    def test_mini_end_to_end_pipeline_cache_train_eval_and_report(self):
        mod = _import_wave_module()
        torch.manual_seed(31)
        device = torch.device("cpu")

        vocab_size, d_model, z_dim, d_sub = 512, 64, 64, 32
        tok = _StubTokenizer()
        tok.vocab_size = vocab_size
        tok.encode = lambda txt, add_special_tokens=True: (
            ([tok.bos_token_id] if add_special_tokens else [])
            + [ord(c) % 250 for c in txt]
            + ([tok.eos_token_id] if add_special_tokens else [])
        )

        encoder = mod.TinyCharEncoderCUDA(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_layers=1,
            max_seq_len=128,
            z_dim=z_dim,
            d_sub=d_sub,
            pad_token_id=tok.pad_token_id,
        ).eval()
        for p in encoder.parameters():
            p.requires_grad_(False)

        domains = ["dialogue", "qa", "general", "code"]
        train_recs = [
            {
                "doc_id": f"tr_{i}",
                "split": "train",
                "domain": domains[i % 4],
                "ctx_text": f"context question {i}?",
                "target_text": "hello world wave flow test" * (1 + (i % 2)),
            }
            for i in range(16)
        ]
        val_recs = [
            {
                "doc_id": f"va_{i}",
                "split": "val",
                "domain": domains[i % 4],
                "ctx_text": f"val context {i}?",
                "target_text": "unseen validation clause sequence" * (1 + (i % 2)),
            }
            for i in range(12)
        ]

        tr_cache = mod.encode_records_split(
            train_recs, encoder, tok, device, max_target_len=88, max_ctx_len=64, encode_batch_size=8
        )
        va_cache = mod.encode_records_split(
            val_recs, encoder, tok, device, max_target_len=88, max_ctx_len=64, encode_batch_size=8
        )
        # Verify strictly 0.0 on PAD positions in float16 target_h_sub cache
        pad_mask = tr_cache["target_ids"] == tok.pad_token_id
        self.assertEqual(tr_cache["target_h_sub"][pad_mask].abs().max().item(), 0.0)

        stats = mod.compute_train_whitening(tr_cache, chunk_size=8)
        translator = mod.ContinuousToTextTranslator32D(d_sub=d_sub, hidden_dim=64, vocab_size=vocab_size)
        tr_trans = mod.train_translator_32d(translator, tr_cache, stats, steps=2, device=device, batch_size=8)
        exp1 = mod.evaluate_translator_32d(translator, va_cache, stats, batch_size=8, device=device, seed=42)
        exp1["train_summary"] = tr_trans

        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        tok_emb_unit = F.normalize(encoder.tok_emb.weight.detach().float(), p=2, dim=-1)
        flow = mod.BrocaWaveFlowLeftBrain(
            proto_unit=proto_unit,
            tok_emb_unit=tok_emb_unit,
            sub_mean=stats["sub_mean"],
            sub_std=stats["sub_std"],
            vocab_size=vocab_size,
            d_sub=d_sub,
            d_model=d_model,
            z_dim=z_dim,
            d_flow=64,
            n_heads=4,
            n_layers=2,
            max_seq_len=128,
        )
        len_pred = mod.ClauseLengthPredictor(d_model=d_model, z_dim=z_dim, hidden_dim=64)

        tr_flow = mod.train_broca_wave_flow(
            flow_model=flow,
            length_predictor=len_pred,
            encoder=encoder,
            train_cache=tr_cache,
            stats=stats,
            logit_scale=20.0,
            steps=4,
            batch_size=8,
            block_size=6,
            max_target_len=88,
            device=device,
        )
        exp2 = mod.evaluate_exp2_head_to_head(
            flow_model=flow,
            length_predictor=len_pred,
            translator=translator,
            encoder=encoder,
            tokenizer=tok,
            train_cache=tr_cache,
            val_cache=va_cache,
            stats=stats,
            block_size=6,
            t_draft=0.45,
            draft_steps=2,
            block_steps=2,
            ode_steps_1shot=2,
            max_target_len=88,
            batch_size=8,
            device=device,
            seed=42,
        )
        self.assertEqual(len(exp2["side_by_side_examples_12"]), 12)

        exp3 = mod.evaluate_exp3_cavity_perturbation(
            flow_model=flow,
            length_predictor=len_pred,
            translator=translator,
            encoder=encoder,
            tokenizer=tok,
            val_cache=va_cache,
            stats=stats,
            block_size=6,
            t_draft=0.45,
            draft_steps=2,
            block_steps=2,
            ode_steps_1shot=2,
            max_target_len=88,
            batch_size=8,
            device=device,
            seed=42,
            n_items=6,
        )
        self.assertEqual(len(exp3["qualitative_samples"]), 6)

        report = {
            "meta": {
                "source_ckpt": "synthetic",
                "corpus_file": "synthetic.jsonl",
                "device": "cpu",
                "seed": 42,
                "hyperparams": {
                    "trans_steps": 2,
                    "flow_steps": 4,
                    "batch_size": 8,
                    "block_size": 6,
                    "t_draft": 0.45,
                    "draft_steps": 2,
                    "block_steps": 2,
                    "ode_steps_1shot": 2,
                    "max_target_len": 88,
                    "max_ctx_len": 64,
                },
                "counts": {"train": 16, "val": 12, "val_short": 6, "val_long": 6},
                "cache_mb": {"train": tr_cache["cache_mb"], "val": va_cache["cache_mb"]},
                "timings_sec": {"total": 1.0},
            },
            "exp1_translator_32d": exp1,
            "exp2_flow_train_summary": tr_flow,
            "exp2_head_to_head": exp2,
            "exp3_cavity_perturbation": exp3,
        }
        md = mod.render_markdown_report(report)
        self.assertIn("2+1 Rolling Wave", md)
        self.assertIn("Side-by-Side Unseen Val Qualitative Examples", md)


if __name__ == "__main__":
    unittest.main()
