import importlib
import os
import sys
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _import_planb_module():
    for mod_name in (
        "evals.verify_plan_b_broca_left_brain",
        "evals.verify_plan_b_broca_left_brain_task_074",
    ):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    raise ImportError("Unable to import Plan B verification module")


class _StubTokenizer:
    pad_token_id = 256
    unk_token_id = 257
    bos_token_id = 258
    eos_token_id = 259

    def decode(self, ids, skip_special_tokens=True):
        special = {self.pad_token_id, self.unk_token_id, self.bos_token_id, self.eos_token_id}
        kept = [str(i) for i in ids if not (skip_special_tokens and i in special)]
        return " ".join(kept)


class TestPlanBBrocaLeftBrain(unittest.TestCase):
    def test_translator_32d_center_mask_and_decoupled_heads(self):
        mod = _import_planb_module()
        torch.manual_seed(0)

        b, l, d_sub, vocab_size = 2, 10, 32, 512
        translator = mod.ContinuousToTextTranslator32D(
            d_sub=d_sub, hidden_dim=256, vocab_size=vocab_size
        )
        translator.train()

        x = torch.randn(b, l, d_sub)
        vocab_logits, valid_logits = translator(x, apply_neighbor_jitter=False)
        self.assertEqual(vocab_logits.shape, (b, l, vocab_size))
        self.assertEqual(valid_logits.shape, (b, l, 2))
        self.assertTrue(torch.isfinite(vocab_logits).all())
        self.assertTrue(torch.isfinite(valid_logits).all())

        # Verify center tap weight in neighbor_conv[:, :, 1] receives strictly 0 gradient
        # while anchor_proj and outer neighbor taps receive nonzero gradient.
        tgt_tok = torch.randint(0, vocab_size, (b, l))
        loss_tok = F.cross_entropy(vocab_logits.view(-1, vocab_size), tgt_tok.view(-1))
        translator.zero_grad()
        loss_tok.backward()

        self.assertIsNotNone(translator.anchor_proj.weight.grad)
        self.assertGreater(translator.anchor_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(translator.neighbor_conv.weight.grad)
        self.assertEqual(translator.neighbor_conv.weight.grad[:, :, 1].abs().max().item(), 0.0)
        self.assertGreater(translator.neighbor_conv.weight.grad[:, :, 0].abs().sum().item(), 0.0)
        self.assertGreater(translator.neighbor_conv.weight.grad[:, :, 2].abs().sum().item(), 0.0)
        # Valid head must stay decoupled from vocab CE
        self.assertIsNone(translator.valid_head[0].weight.grad)

        # Verify valid_head trains independently without touching vocab_head
        translator.zero_grad()
        _, valid_logits_2 = translator(x, apply_neighbor_jitter=False)
        tgt_valid = torch.randint(0, 2, (b, l))
        loss_valid = F.cross_entropy(valid_logits_2.view(-1, 2), tgt_valid.view(-1))
        loss_valid.backward()
        self.assertIsNone(translator.vocab_head.weight.grad)
        self.assertIsNotNone(translator.valid_head[0].weight.grad)
        self.assertGreater(translator.valid_head[0].weight.grad.abs().sum().item(), 0.0)

        # Verify center tap invariance in neighbor branch forward
        x_alt = x.clone()
        x_alt[:, 4, :] += 10.0
        w_masked = translator.neighbor_conv.weight * translator.center_zero_mask
        nbr_1 = F.conv1d(x.transpose(1, 2), w_masked, translator.neighbor_conv.bias, padding=1)
        nbr_2 = F.conv1d(x_alt.transpose(1, 2), w_masked, translator.neighbor_conv.bias, padding=1)
        self.assertTrue(torch.allclose(nbr_1[:, :, 4], nbr_2[:, :, 4], atol=1e-6))

    def test_broca_flow_multi_length_and_all_pad_ctx_no_nan(self):
        mod = _import_planb_module()
        torch.manual_seed(1)

        vocab_size, d_sub, d_model, z_dim = 512, 32, 1024, 1024
        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        sub_mean = torch.randn(d_sub) * 0.2
        sub_std = torch.rand(d_sub) * 0.5 + 0.7

        flow = mod.BrocaSequenceFlowLeftBrain(
            proto_unit=proto_unit,
            sub_mean=sub_mean,
            sub_std=sub_std,
            vocab_size=vocab_size,
            d_sub=d_sub,
            d_model=d_model,
            z_dim=z_dim,
            d_flow=384,
            n_heads=6,
            n_layers=6,
            max_seq_len=128,
        )
        len_pred = mod.ClauseLengthPredictor(d_model=d_model, z_dim=z_dim, hidden_dim=256)
        flow.eval()
        len_pred.eval()

        # Physical 0.0 round-trip whitening check
        zeros = torch.zeros(2, 4, d_sub)
        rt_zeros = flow.unwhiten_sub(flow.whiten_sub(zeros))
        self.assertTrue(torch.allclose(rt_zeros, zeros, atol=1e-6))

        b, l_ctx = 2, 12
        s_pool_wht = torch.randn(b, d_model)
        z_god_wht = torch.randn(b, z_dim)
        ctx_tokens = torch.randn(b, l_ctx, d_model)

        # Test both L=16 and L=64 (breaking the 32-char wall) + all-PAD ctx_mask
        for l_seq in (16, 64):
            x_t = torch.randn(b, l_seq, d_sub)
            t = torch.tensor([0.25, 0.75])
            ctx_mask_all_pad = torch.zeros(b, l_ctx)

            with torch.no_grad():
                x1_pred, valid_logits, aux = flow(
                    x_t=x_t,
                    t=t,
                    s_pool_wht=s_pool_wht,
                    z_god_wht=z_god_wht,
                    ctx_tokens=ctx_tokens,
                    ctx_mask=ctx_mask_all_pad,
                )
                pred_l = len_pred(s_pool_wht, z_god_wht, ctx_tokens, ctx_mask_all_pad)

            self.assertEqual(x1_pred.shape, (b, l_seq, d_sub))
            self.assertEqual(valid_logits.shape, (b, l_seq))
            self.assertEqual(aux["h_phys"].shape, (b, l_seq, d_sub))
            self.assertEqual(pred_l.shape, (b,))
            self.assertTrue(torch.isfinite(x1_pred).all())
            self.assertTrue(torch.isfinite(valid_logits).all())
            self.assertTrue(torch.isfinite(pred_l).all())
            self.assertTrue((pred_l >= 2.0).all())

    def test_gradients_flow_blocks_proto_gate_and_length_predictor(self):
        mod = _import_planb_module()
        torch.manual_seed(2)

        vocab_size, d_sub, d_model, z_dim = 512, 32, 1024, 1024
        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        flow = mod.BrocaSequenceFlowLeftBrain(
            proto_unit=proto_unit,
            sub_mean=torch.zeros(d_sub),
            sub_std=torch.ones(d_sub),
            vocab_size=vocab_size,
            d_sub=d_sub,
            d_model=d_model,
            z_dim=z_dim,
            d_flow=384,
            n_heads=6,
            n_layers=6,
            max_seq_len=128,
        )
        len_pred = mod.ClauseLengthPredictor(d_model=d_model, z_dim=z_dim, hidden_dim=256)
        flow.train()
        len_pred.train()

        b, l_seq, l_ctx = 2, 64, 10
        true_len = torch.tensor([20, 56], dtype=torch.long)
        pos = torch.arange(l_seq).unsqueeze(0).expand(b, l_seq)
        t_mask = (pos < true_len.unsqueeze(1)).float()
        c_mask = (pos < torch.clamp(true_len.unsqueeze(1) + 6, max=l_seq)).float()
        rel_pos = pos.float() / (true_len.unsqueeze(1).float() - 1.0)

        x_1 = torch.randn(b, l_seq, d_sub) * t_mask.unsqueeze(-1)
        x_t = 0.5 * torch.randn(b, l_seq, d_sub) + 0.5 * x_1
        t = torch.tensor([0.4, 0.8])
        t_ids = torch.randint(0, vocab_size, (b, l_seq))

        s_pool_wht = torch.randn(b, d_model)
        z_god_wht = torch.randn(b, z_dim)
        ctx_tokens = torch.randn(b, l_ctx, d_model)
        ctx_mask = torch.ones(b, l_ctx)

        x1_pred, valid_logits, aux = flow(
            x_t=x_t,
            t=t,
            s_pool_wht=s_pool_wht,
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            canvas_mask=c_mask,
            rel_pos=rel_pos,
            x1_sc=x_1 * 0.1,
            sc_flag=torch.ones(b),
        )
        p_len = len_pred(s_pool_wht, z_god_wht, ctx_tokens, ctx_mask)

        loss_x1 = F.mse_loss(x1_pred, x_1)
        adj = (t_mask[:, :-1] > 0) & (t_mask[:, 1:] > 0)
        loss_adj = F.mse_loss(x1_pred[:, 1:][adj], x_1[:, 1:][adj])
        valid_bool = t_mask > 0
        sims = F.normalize(aux["h_phys"][valid_bool], dim=-1) @ flow.proto_unit.t()
        loss_ce = F.cross_entropy(sims * 20.0, t_ids[valid_bool])
        loss_gate = F.binary_cross_entropy_with_logits(valid_logits[c_mask > 0], t_mask[c_mask > 0])
        loss_len = F.smooth_l1_loss(p_len, true_len.float(), beta=2.0)

        loss = loss_x1 + 0.5 * loss_adj + 0.25 * loss_ce + 0.5 * loss_gate + 0.1 * loss_len
        flow.zero_grad()
        len_pred.zero_grad()
        loss.backward()

        self.assertGreater(flow.slot_in_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(flow.intent_proj.weight.grad.abs().sum().item(), 0.0)
        for idx, blk in enumerate(flow.blocks):
            self.assertGreater(blk.sa_q.weight.grad.abs().sum().item(), 0.0, f"block {idx} sa_q grad zero")
            self.assertGreater(blk.ca_q.weight.grad.abs().sum().item(), 0.0, f"block {idx} ca_q grad zero")
            self.assertGreater(blk.dw_conv.weight.grad.abs().sum().item(), 0.0, f"block {idx} dw_conv grad zero")
            self.assertGreater(blk.fc1.weight.grad.abs().sum().item(), 0.0, f"block {idx} fc1 grad zero")
            self.assertGreater(blk.adaLN[1].weight.grad.abs().sum().item(), 0.0, f"block {idx} adaLN grad zero")

        self.assertGreater(flow.out_32.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(flow.proto_gate.grad)
        self.assertGreater(flow.proto_gate.grad.abs().item(), 0.0)
        self.assertGreater(flow.valid_gate_head.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(len_pred.head[-1].weight.grad.abs().sum().item(), 0.0)

    def test_euler_ode_sample_end_to_end(self):
        mod = _import_planb_module()
        torch.manual_seed(3)

        vocab_size, d_sub, d_model, z_dim = 512, 32, 1024, 1024
        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        flow = mod.BrocaSequenceFlowLeftBrain(
            proto_unit=proto_unit,
            vocab_size=vocab_size,
            d_sub=d_sub,
            d_model=d_model,
            z_dim=z_dim,
            d_flow=384,
            n_heads=6,
            n_layers=6,
            max_seq_len=128,
        )
        len_pred = mod.ClauseLengthPredictor(d_model=d_model, z_dim=z_dim, hidden_dim=256)
        translator = mod.ContinuousToTextTranslator32D(
            d_sub=d_sub, hidden_dim=256, vocab_size=vocab_size
        )
        tok = _StubTokenizer()

        b, l_ctx = 2, 10
        s_pool_wht = torch.randn(b, d_model)
        z_god_wht = torch.randn(b, z_dim)
        ctx_tokens = torch.randn(b, l_ctx, d_model)
        ctx_mask = torch.ones(b, l_ctx)

        out_pred = flow.sample(
            s_pool_wht=s_pool_wht,
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            ode_steps=4,
            use_true_len=False,
            length_predictor=len_pred,
            translator=translator,
            tokenizer=tok,
            max_target_len=96,
        )
        self.assertEqual(out_pred["h_sub_gen"].shape[-1], 32)
        self.assertTrue(torch.isfinite(out_pred["h_sub_gen"]).all())
        self.assertEqual(len(out_pred["gen_id_seqs"]), b)
        self.assertEqual(len(out_pred["gen_texts"]), b)
        self.assertEqual(len(out_pred["gen_confs"]), b)

        # Oracle length at L=48 (>32) verifies >32-token ODE sampling
        out_oracle = flow.sample(
            s_pool_wht=s_pool_wht,
            z_god_wht=z_god_wht,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            ode_steps=4,
            use_true_len=True,
            true_len=torch.tensor([16, 48]),
            length_predictor=len_pred,
            translator=translator,
            tokenizer=tok,
            max_target_len=96,
        )
        self.assertEqual(out_oracle["h_sub_gen"].shape, (b, 50, 32))
        self.assertEqual(out_oracle["l_item_canvas"].tolist(), [18, 50])
        self.assertTrue(torch.isfinite(out_oracle["x1_pred"]).all())


if __name__ == "__main__":
    unittest.main()
