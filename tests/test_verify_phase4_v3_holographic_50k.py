import inspect
import json
import os
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import evals.verify_phase4_v3_holographic_50k as mod
from model.phase0_god_encoder_v4_cuda import HierarchicalGodUnfolderV4CUDA
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA


class _StubCharTokenizer:
    """Fast 100% offline deterministic char tokenizer for synthetic unit tests."""

    pad_token_id = 256
    unk_token_id = 257
    bos_token_id = 258
    eos_token_id = 259

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = int(vocab_size)
        self._char_to_id = {}
        self._id_to_char = {}
        self._next_id = 260

    def _get_id(self, ch: str) -> int:
        if ch in self._char_to_id:
            return self._char_to_id[ch]
        if self._next_id < self.vocab_size:
            cid = self._next_id
            self._next_id += 1
        else:
            cid = 260 + (ord(ch) % max(self.vocab_size - 260, 1))
        self._char_to_id[ch] = cid
        self._id_to_char[cid] = ch
        return cid

    def encode(self, text: str, add_special_tokens: bool = True):
        ids = [self._get_id(ch) for ch in text]
        if add_special_tokens:
            return [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        special = {self.pad_token_id, self.unk_token_id, self.bos_token_id, self.eos_token_id}
        out = []
        for idx in ids:
            i = int(idx)
            if skip_special_tokens and i in special:
                continue
            out.append(self._id_to_char.get(i, chr(65 + (i % 26))))
        return "".join(out)


class TestVerifyPhase4V3Holographic50k(unittest.TestCase):
    def test_1_holographic_slot_conditioner_zero_skip_ordering_safety_and_grads(self):
        torch.manual_seed(101)
        b, z_dim, b1, m2, d_s, d_flow = 3, 64, 16, 2, 16, 64
        num_slots = b1 * m2

        # 1) Strict #049 zero-skip signature check: consumes ONLY unfold_out (+ optional threshold)
        sig = inspect.signature(mod.HolographicSlotConditioner.forward)
        param_names = [p for p in sig.parameters.keys() if p != "self"]
        self.assertEqual(param_names[0], "unfold_out")
        for forbidden in ("h_tokens", "s_pool", "target_ids", "input_ids"):
            self.assertNotIn(forbidden, param_names)

        unfolder = HierarchicalGodUnfolderV4CUDA(
            z_dim=z_dim,
            num_l1_buckets=b1,
            num_l2_subbuckets=m2,
            sketch_dim=d_s,
            hidden_dim=32,
            unmix_steps=1,
            attn_heads=4,
        ).eval()
        for p in unfolder.parameters():
            p.requires_grad_(False)

        conditioner = mod.HolographicSlotConditioner(
            num_l1_buckets=b1,
            num_l2_subbuckets=m2,
            sketch_dim=d_s,
            d_flow=d_flow,
            num_pos_freqs=8,
            slot_id_dim=16,
            slot_gate_threshold=0.5,
            min_active_slots=2,
        )

        # 2) Active slots sorted monotonically left-to-right by pos_hat_l2 & precede inactive slots
        gate_l1 = torch.zeros(b, b1)
        c_l1 = torch.randn(b, b1, d_s)
        gate_l2 = torch.full((b, b1, m2), -4.0)
        # Activate 5 specific leaves per sample with deliberately unsorted positions
        pos_l2 = torch.rand(b, b1, m2)
        active_leaves = [(12, 1, 0.85), (3, 0, 0.12), (9, 1, 0.55), (0, 0, 0.34), (15, 0, 0.96)]
        for l1_i, l2_i, pos_v in active_leaves:
            gate_l1[:, l1_i] = 3.0
            gate_l2[:, l1_i, l2_i] = 3.0
            pos_l2[:, l1_i, l2_i] = pos_v
        u_l2 = torch.randn(b, b1, m2, d_s)

        out = conditioner(
            {
                "gate_logits_l1": gate_l1,
                "c_hat_l1": c_l1,
                "pos_hat_l1": torch.rand(b, b1),
                "gate_logits_l2": gate_l2,
                "u_hat_l2": u_l2,
                "pos_hat_l2": pos_l2,
            }
        )
        self.assertEqual(out["holo_tokens"].shape, (b, num_slots, d_flow))
        self.assertEqual(out["holo_valid"].shape, (b, num_slots))
        self.assertEqual(out["holo_valid"].dtype, torch.bool)
        self.assertEqual(out["holo_summary"].shape, (b, d_flow))
        self.assertEqual(out["active_count"].shape, (b, 1))
        self.assertTrue(torch.isfinite(out["holo_tokens"]).all())

        for bi in range(b):
            n_act = int(out["holo_valid"][bi].sum().item())
            self.assertEqual(n_act, 5)
            # All 5 active slots must occupy prefix [0..5) and inactive slots [5..32)
            self.assertTrue(out["holo_valid"][bi, :n_act].all().item())
            self.assertFalse(out["holo_valid"][bi, n_act:].any().item())
            act_pos = out["sorted_pos_l2"][bi, :n_act].tolist()
            self.assertEqual(act_pos, sorted(act_pos))
            self.assertAlmostEqual(act_pos[0], 0.12, places=5)
            self.assertAlmostEqual(act_pos[-1], 0.96, places=5)

        # 3) All-low-gate safety: never all-False holo_valid (guaranteed >= min_active_slots=2)
        all_low = {
            "gate_logits_l1": torch.full((b, b1), -12.0),
            "c_hat_l1": torch.randn(b, b1, d_s),
            "pos_hat_l1": torch.rand(b, b1),
            "gate_logits_l2": torch.full((b, b1, m2), -12.0),
            "u_hat_l2": torch.randn(b, b1, m2, d_s),
            "pos_hat_l2": torch.rand(b, b1, m2),
        }
        out_low = conditioner(all_low)
        self.assertTrue((out_low["holo_valid"].sum(dim=-1) >= 2).all().item())
        self.assertTrue(torch.isfinite(out_low["holo_tokens"]).all())
        self.assertTrue(torch.isfinite(out_low["holo_summary"]).all())

        # 4) Finite gradients flow into conditioner while frozen unfolder receives zero gradients
        z_god = F.normalize(torch.randn(b, z_dim), p=2, dim=-1) * (z_dim ** 0.5)
        unf_out = unfolder(z_god)
        cond_out = conditioner(unf_out)
        loss = cond_out["holo_tokens"].pow(2).mean() + cond_out["holo_summary"].pow(2).mean()
        conditioner.zero_grad()
        loss.backward()

        self.assertGreater(conditioner.slot_id_emb.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(conditioner.slot_proj[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(conditioner.pos_align_proj[0].weight.grad.abs().sum().item(), 0.0)
        for p in conditioner.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        for p in unfolder.parameters():
            self.assertIsNone(p.grad)

    def test_2_left_brain_forward_backward_l16_l64_all_3_modes_and_oracle_subspace_proj(self):
        torch.manual_seed(202)
        vocab_size, d_sub, d_model, z_dim, d_flow = 512, 32, 128, 64, 64
        b, l_ctx, b1, m2, d_s = 2, 8, 16, 2, 16

        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        tok_emb_unit = F.normalize(torch.randn(vocab_size, d_model), p=2, dim=-1)
        sub_mean = torch.randn(d_sub) * 0.1
        sub_std = torch.rand(d_sub) * 0.4 + 0.8
        # Deliberately non-orthogonal full-rank W_sub (non-zero off-diagonal cosines & non-unit row norms)
        w_sub_raw = F.normalize(torch.randn(d_sub, d_model) + 0.35, p=2, dim=-1) * 1.15
        w_sub_unit = F.normalize(w_sub_raw, p=2, dim=-1)

        unfolder = HierarchicalGodUnfolderV4CUDA(
            z_dim=z_dim,
            num_l1_buckets=b1,
            num_l2_subbuckets=m2,
            sketch_dim=d_s,
            hidden_dim=32,
            unmix_steps=1,
            attn_heads=4,
        ).eval()
        for p in unfolder.parameters():
            p.requires_grad_(False)

        z_god_raw = F.normalize(torch.randn(b, z_dim), p=2, dim=-1) * (z_dim ** 0.5)
        z_god_wht = torch.randn(b, z_dim)
        ctx_tokens = torch.randn(b, l_ctx, d_model)
        ctx_mask_all_pad = torch.zeros(b, l_ctx)  # All-PAD SDPA NaN safety guard!

        for cond_mode in ("holo_unfold", "flat_zgod", "oracle_h_tokens"):
            conditioner = (
                mod.HolographicSlotConditioner(
                    num_l1_buckets=b1,
                    num_l2_subbuckets=m2,
                    sketch_dim=d_s,
                    d_flow=d_flow,
                    num_pos_freqs=8,
                    slot_id_dim=16,
                )
                if cond_mode == "holo_unfold"
                else None
            )
            flow = mod.HolographicBrocaWaveFlowLeftBrain(
                cond_mode=cond_mode,
                proto_unit=proto_unit,
                tok_emb_unit=tok_emb_unit,
                sub_mean=sub_mean,
                sub_std=sub_std,
                w_sub=w_sub_raw,
                vocab_size=vocab_size,
                d_sub=d_sub,
                d_model=d_model,
                z_dim=z_dim,
                d_flow=d_flow,
                n_heads=4,
                n_layers=2,
                max_seq_len=128,
            )
            len_pred = mod.HolographicClauseLengthPredictor(
                d_model=d_model,
                z_dim=z_dim,
                d_flow=d_flow,
                hidden_dim=32,
                use_holo=(cond_mode == "holo_unfold"),
            )

            # Verify oracle_h_tokens strictly projects out 32-D subspace: ||proj_perp @ W_sub.T|| < 1e-5
            if cond_mode == "oracle_h_tokens":
                h_probe = torch.randn(b, 20, d_model)
                h_perp = flow.project_oracle_perp(h_probe)
                leak_w = torch.matmul(h_perp.float(), w_sub_raw.float().t()).abs().max().item()
                leak_unit = torch.matmul(h_perp.float(), w_sub_unit.float().t()).abs().max().item()
                leak_q = torch.matmul(h_perp.float(), flow.w_sub_ortho.float().t()).abs().max().item()
                self.assertLess(leak_w, 1e-5, f"Oracle 32-D W_sub leak too high: {leak_w}")
                self.assertLess(leak_unit, 1e-5, f"Oracle 32-D unit W_sub leak too high: {leak_unit}")
                self.assertLess(leak_q, 1e-5, f"Oracle 32-D Q leak too high: {leak_q}")

            for l_seq in (16, 64):
                flow.train()
                len_pred.train()
                if conditioner is not None:
                    conditioner.train()

                true_len = torch.tensor([l_seq - 6, l_seq - 2], dtype=torch.long)
                pos = torch.arange(l_seq).unsqueeze(0).expand(b, l_seq)
                t_mask = (pos < true_len.unsqueeze(1)).float()
                c_mask = (pos < torch.clamp(true_len.unsqueeze(1) + 6, max=l_seq)).float()
                rel_pos = pos.float() / (true_len.unsqueeze(1).float() - 1.0).clamp(min=1.0)

                t_slot = torch.full((b, l_seq), 0.45, dtype=torch.float32)
                t_slot[:, :6] = 1.0
                t_slot[:, 6:12] = 0.72
                locked_mask = torch.zeros(b, l_seq, dtype=torch.float32)
                locked_mask[:, :6] = 1.0
                committed_ids = torch.randint(0, vocab_size, (b, l_seq))

                x_1 = torch.randn(b, l_seq, d_sub) * t_mask.unsqueeze(-1)
                x_t = (
                    (1.0 - t_slot.unsqueeze(-1)) * torch.randn(b, l_seq, d_sub)
                    + t_slot.unsqueeze(-1) * x_1
                )

                holo_cond = conditioner(unfolder(z_god_raw)) if conditioner is not None else None
                ora_h = torch.randn(b, l_seq, d_model) if cond_mode == "oracle_h_tokens" else None
                ora_m = t_mask if cond_mode == "oracle_h_tokens" else None

                x1_pred, valid_logits, aux = flow(
                    x_t=x_t,
                    t_slot=t_slot,
                    z_god_wht=z_god_wht,
                    ctx_tokens=ctx_tokens,
                    ctx_mask=ctx_mask_all_pad,
                    holo_tokens=holo_cond["holo_tokens"] if holo_cond is not None else None,
                    holo_valid=holo_cond["holo_valid"] if holo_cond is not None else None,
                    oracle_h_tokens=ora_h,
                    oracle_mask=ora_m,
                    locked_mask=locked_mask,
                    committed_ids=committed_ids,
                    canvas_mask=c_mask,
                    rel_pos=rel_pos,
                )
                pred_l = len_pred(
                    z_god_wht=z_god_wht,
                    ctx_tokens=ctx_tokens,
                    ctx_mask=ctx_mask_all_pad,
                    holo_summary=holo_cond["holo_summary"] if holo_cond is not None else None,
                    active_count=holo_cond["active_count"] if holo_cond is not None else None,
                )

                self.assertEqual(x1_pred.shape, (b, l_seq, d_sub))
                self.assertEqual(valid_logits.shape, (b, l_seq))
                self.assertTrue(torch.isfinite(x1_pred).all(), f"Non-finite x1_pred ({cond_mode}, L={l_seq})")
                self.assertTrue(torch.isfinite(valid_logits).all())
                self.assertTrue(torch.isfinite(pred_l).all())

                if cond_mode == "oracle_h_tokens":
                    leak_aux_w = (
                        torch.matmul(aux["oracle_h_perp"].float(), w_sub_raw.float().t())
                        .abs()
                        .max()
                        .item()
                    )
                    leak_aux_q = (
                        torch.matmul(aux["oracle_h_perp"].float(), flow.w_sub_ortho.float().t())
                        .abs()
                        .max()
                        .item()
                    )
                    self.assertLess(leak_aux_w, 1e-5)
                    self.assertLess(leak_aux_q, 1e-5)

                unlk = (t_mask > 0) & (locked_mask < 0.5)
                loss = (
                    F.mse_loss(x1_pred[unlk], x_1[unlk])
                    + F.binary_cross_entropy_with_logits(valid_logits[c_mask > 0], t_mask[c_mask > 0])
                    + 0.1 * F.smooth_l1_loss(pred_l, true_len.float(), beta=2.0)
                )
                flow.zero_grad()
                len_pred.zero_grad()
                if conditioner is not None:
                    conditioner.zero_grad()
                loss.backward()

                self.assertGreater(flow.slot_in_proj.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(flow.canvas_pos_proj[0].weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(flow.committed_tok_proj[0].weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(flow.intent_proj.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(flow.out_32.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(len_pred.head[-1].weight.grad.abs().sum().item(), 0.0)
                if conditioner is not None:
                    self.assertGreater(conditioner.slot_proj[0].weight.grad.abs().sum().item(), 0.0)
                if cond_mode == "oracle_h_tokens":
                    self.assertGreater(flow.oracle_proj[0].weight.grad.abs().sum().item(), 0.0)

    def test_3_all_3_sampling_modes_and_unified_plus6_canvas_fix(self):
        torch.manual_seed(303)
        vocab_size, d_sub, d_model, z_dim, d_flow = 512, 32, 128, 64, 64
        b, l_ctx, b1, m2, d_s = 2, 8, 16, 2, 16

        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        tok_emb_unit = F.normalize(torch.randn(vocab_size, d_model), p=2, dim=-1)
        tok = _StubCharTokenizer(vocab_size=vocab_size)
        translator = mod.ContinuousToTextTranslator32D(
            d_sub=d_sub, hidden_dim=64, vocab_size=vocab_size
        )
        unfolder = HierarchicalGodUnfolderV4CUDA(
            z_dim=z_dim,
            num_l1_buckets=b1,
            num_l2_subbuckets=m2,
            sketch_dim=d_s,
            hidden_dim=32,
            unmix_steps=1,
            attn_heads=4,
        ).eval()
        conditioner = mod.HolographicSlotConditioner(
            num_l1_buckets=b1,
            num_l2_subbuckets=m2,
            sketch_dim=d_s,
            d_flow=d_flow,
            num_pos_freqs=8,
            slot_id_dim=16,
        ).eval()
        flow = mod.HolographicBrocaWaveFlowLeftBrain(
            cond_mode="holo_unfold",
            proto_unit=proto_unit,
            tok_emb_unit=tok_emb_unit,
            vocab_size=vocab_size,
            d_sub=d_sub,
            d_model=d_model,
            z_dim=z_dim,
            d_flow=d_flow,
            n_heads=4,
            n_layers=2,
            max_seq_len=128,
        ).eval()
        len_pred = mod.HolographicClauseLengthPredictor(
            d_model=d_model, z_dim=z_dim, d_flow=d_flow, hidden_dim=32, use_holo=True
        ).eval()

        z_god_raw = F.normalize(torch.randn(b, z_dim), p=2, dim=-1) * (z_dim ** 0.5)
        z_god_wht = torch.randn(b, z_dim)
        ctx_tokens = torch.randn(b, l_ctx, d_model)
        ctx_mask = torch.ones(b, l_ctx)
        true_len = torch.tensor([14, 40], dtype=torch.long)
        unfold_out = unfolder(z_god_raw)

        for mode in ("parallel_1shot", "b1_blockwise", "wave_2plus1"):
            out_pred = flow.sample(
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                unfold_out=unfold_out,
                slot_conditioner=conditioner,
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
                generator=torch.Generator(device="cpu").manual_seed(42),
            )
            expected_pred_canvas = (
                out_pred["pred_len"].round().long().clamp(min=2, max=88) + 6
            ).clamp(min=6, max=88)
            self.assertEqual(out_pred["l_item_canvas"].tolist(), expected_pred_canvas.tolist())
            self.assertTrue(torch.isfinite(out_pred["h_sub_gen"]).all(), f"Non-finite in {mode}")
            self.assertEqual(len(out_pred["gen_texts"]), b)

            out_ora = flow.sample(
                z_god_wht=z_god_wht,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                unfold_out=unfold_out,
                slot_conditioner=conditioner,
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
                generator=torch.Generator(device="cpu").manual_seed(43),
            )
            # Unified exact +6 canvas fix (#074/#075): [14+6, 40+6] = [20, 46] (>32 wall)
            self.assertEqual(out_ora["l_item_canvas"].tolist(), [20, 46])
            self.assertEqual(out_ora["h_sub_gen"].shape, (b, 46, 32))
            self.assertEqual(out_ora["pred_ids_full"].shape, (b, 46))
            self.assertTrue(torch.isfinite(out_ora["x1_pred"]).all())
            self.assertTrue(torch.isfinite(out_ora["valid_gate_logits"]).all())

    def test_4_order_sensitive_metrics_detect_scrambled_char_bag_and_role_swaps(self):
        gt = "小猫一直在院子里追逐那只灰老鼠"
        # Exact match
        self.assertAlmostEqual(mod.char_unigram_bag_f1(gt, gt), 1.0, places=6)
        self.assertAlmostEqual(mod.char_bigram_f1(gt, gt), 1.0, places=6)
        self.assertAlmostEqual(
            mod.order_retention_score(mod.char_bigram_f1(gt, gt), mod.char_unigram_bag_f1(gt, gt)),
            1.0,
            places=6,
        )

        # Reversed / scrambled bag-of-chars (#075/#077 guard):
        # Must get UnigramBagF1 == 1.0 but BigramF1 ~ 0.0 and OrderRetention ~ 0.0
        scrambled = gt[::-1]
        ug_scr = mod.char_unigram_bag_f1(scrambled, gt)
        bg_scr = mod.char_bigram_f1(scrambled, gt)
        ord_scr = mod.order_retention_score(bg_scr, ug_scr)
        self.assertAlmostEqual(ug_scr, 1.0, places=6)
        self.assertLess(bg_scr, 0.10)
        self.assertLess(ord_scr, 0.10)

        # Role-swap entity order check
        sent_a = "小猫一直在院子里追逐那只灰老鼠"
        sent_b = "灰老鼠一直在院子里追逐那只小猫"
        chk_a = mod.check_entity_order(sent_a, "小猫", "灰老鼠", ["小猫", "猫"], ["灰老鼠", "老鼠"])
        chk_b_wrong = mod.check_entity_order(
            sent_b, "小猫", "灰老鼠", ["小猫", "猫"], ["灰老鼠", "老鼠"]
        )
        chk_b_right = mod.check_entity_order(
            sent_b, "灰老鼠", "小猫", ["灰老鼠", "老鼠"], ["小猫", "猫"]
        )
        self.assertTrue(chk_a["order_correct"])
        self.assertTrue(chk_a["exact_order_correct"])
        self.assertFalse(chk_b_wrong["order_correct"])
        self.assertTrue(chk_b_right["order_correct"])

        # CharAcc on scrambled token sequence drops sharply
        tok = _StubCharTokenizer()
        gt_ids = tok.encode(gt, add_special_tokens=True)
        scr_ids = tok.encode(scrambled, add_special_tokens=True)
        self.assertAlmostEqual(mod.aligned_content_acc(gt_ids, gt_ids, tok), 1.0, places=6)
        self.assertLess(mod.aligned_content_acc(scr_ids, gt_ids, tok), 0.25)

    def test_5_mini_end_to_end_smoke_role_swap_cavity_and_json_report(self):
        torch.manual_seed(505)
        device = torch.device("cpu")
        vocab_size, d_model, z_dim, d_sub = 512, 64, 64, 32
        b1, m2, d_s = 16, 2, 16

        tok = _StubCharTokenizer(vocab_size=vocab_size)
        encoder = HolographicCharEncoderV3CUDA(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=4,
            n_layers=1,
            max_seq_len=128,
            z_dim=z_dim,
            d_sub=d_sub,
            pad_token_id=tok.pad_token_id,
            num_slots=b1 * m2,
            slot_code_dim=16,
            num_pos_freqs=8,
            slot_attn_heads=4,
        ).eval()
        for p in encoder.parameters():
            p.requires_grad_(False)

        god_unfolder = HierarchicalGodUnfolderV4CUDA(
            z_dim=z_dim,
            num_l1_buckets=b1,
            num_l2_subbuckets=m2,
            sketch_dim=d_s,
            hidden_dim=32,
            unmix_steps=1,
            attn_heads=4,
        ).eval()
        for p in god_unfolder.parameters():
            p.requires_grad_(False)

        domains = ["dialogue", "qa", "general", "code"]
        train_recs = [
            {
                "doc_id": f"tr_{i}",
                "split": "train",
                "domain": domains[i % 4],
                "ctx_text": f"上下文问题{i}？",
                "target_text": ("小猫在院子里追逐灰老鼠" * (1 + (i % 3)))[:70],
            }
            for i in range(12)
        ]
        val_recs = [
            {
                "doc_id": f"va_{i}",
                "split": "val",
                "domain": domains[i % 4],
                "ctx_text": f"验证上下文{i}？",
                "target_text": ("年轻医生连夜救活了重伤病人" * (1 + (i % 3)))[:70],
            }
            for i in range(8)
        ]

        tr_cache = mod.encode_records_split(
            train_recs,
            encoder=encoder,
            god_unfolder=god_unfolder,
            tokenizer=tok,
            device=device,
            max_target_len=88,
            max_ctx_len=48,
            encode_batch_size=8,
        )
        va_cache = mod.encode_records_split(
            val_recs,
            encoder=encoder,
            god_unfolder=god_unfolder,
            tokenizer=tok,
            device=device,
            max_target_len=88,
            max_ctx_len=48,
            encode_batch_size=8,
        )
        # Verify cached unfolded tensors and strict 0.0 on PAD target_h_sub
        self.assertEqual(tr_cache["unfold_u_hat_l2"].shape, (12, b1, m2, d_s))
        pad_mask = tr_cache["target_ids"] == tok.pad_token_id
        self.assertEqual(tr_cache["target_h_sub"][pad_mask].abs().max().item(), 0.0)

        stats = mod.compute_train_whitening(tr_cache, chunk_size=4)
        translator = mod.ContinuousToTextTranslator32D(
            d_sub=d_sub, hidden_dim=64, vocab_size=vocab_size
        )
        tr_trans = mod.train_translator_32d(
            translator, tr_cache, stats, steps=2, device=device, batch_size=4
        )
        trans_eval = mod.evaluate_translator_32d(
            translator, va_cache, stats, batch_size=4, device=device, seed=42
        )
        trans_eval["train_summary"] = tr_trans

        proto_unit = F.normalize(torch.randn(vocab_size, d_sub), p=2, dim=-1)
        tok_emb_unit = F.normalize(encoder.tok_emb.weight.detach().float(), p=2, dim=-1)
        w_sub = encoder.char_subspace_proj.weight.detach().float()

        with tempfile.TemporaryDirectory() as tmpdir:
            cond_results = {}
            for cm in ("holo_unfold", "flat_zgod"):
                cond_results[cm] = mod.run_single_cond_mode_experiment(
                    cond_mode=cm,
                    encoder=encoder,
                    god_unfolder=god_unfolder,
                    translator=translator,
                    tokenizer=tok,
                    train_cache=tr_cache,
                    val_cache=va_cache,
                    stats=stats,
                    proto_unit=proto_unit,
                    tok_emb_unit=tok_emb_unit,
                    w_sub=w_sub,
                    logit_scale=20.0,
                    steps=2,
                    batch_size=4,
                    d_flow=64,
                    n_heads=4,
                    n_layers=1,
                    block_size=6,
                    t_draft=0.45,
                    draft_steps=2,
                    block_steps=2,
                    ode_steps_1shot=2,
                    max_target_len=88,
                    slot_gate_threshold=0.5,
                    min_active_slots=2,
                    cavity_items=4,
                    device=device,
                    seed=42,
                    decoding_modes=("parallel_1shot", "wave_2plus1"),
                    save_ckpt_dir=tmpdir,
                )

            # Verify Role-Swap Reconstruction fields
            rs = cond_results["holo_unfold"]["role_swap"]
            self.assertEqual(rs["num_pairs"], len(mod.SWAP_PROBE_SPECS))
            self.assertIn("entity_order_correct_rate", rs)
            self.assertIn("mean_unfold_max_delta_pos", rs)
            self.assertEqual(len(rs["pairs"]), len(mod.SWAP_PROBE_SPECS))
            for pr in rs["pairs"]:
                self.assertIn("gen_a", pr)
                self.assertIn("gen_b", pr)
                self.assertIn("unfold_max_delta_pos", pr)

            # Verify Cavity Perturbation Sweep pre-unfolder exact hypersphere alpha cosines
            cv = cond_results["holo_unfold"]["cavity_sweep"]
            self.assertAlmostEqual(cv["by_alpha"]["1.00"]["input_z_god_cos"], 1.0, places=4)
            self.assertAlmostEqual(cv["by_alpha"]["0.85"]["input_z_god_cos"], 0.85, places=3)
            self.assertAlmostEqual(cv["by_alpha"]["0.70"]["input_z_god_cos"], 0.70, places=3)
            self.assertAlmostEqual(cv["by_alpha"]["0.55"]["input_z_god_cos"], 0.55, places=3)
            self.assertEqual(len(cv["qualitative_samples"]), 4)

            # Verify saved checkpoint artifact exists
            self.assertTrue(os.path.isfile(cond_results["holo_unfold"]["saved_ckpt"]))

            # Build, serialize, reload JSON report & render Markdown report
            val_lens = va_cache["target_len"].long().cpu()
            report = {
                "meta": {
                    "p1_ckpt": "synthetic_p1_v3",
                    "p1_step": 0,
                    "p0_ckpt": "synthetic_p0_v4",
                    "p0_step": 0,
                    "translator_source": "on_the_fly_2steps",
                    "corpus_source": "synthetic",
                    "cond_modes_run": list(cond_results.keys()),
                    "device": "cpu",
                    "seed": 42,
                    "hyperparams": {
                        "d_flow": 64,
                        "n_heads": 4,
                        "n_layers": 1,
                        "steps": 2,
                        "trans_steps": 2,
                        "batch_size": 4,
                        "block_size": 6,
                        "t_draft": 0.45,
                        "draft_steps": 2,
                        "block_steps": 2,
                        "ode_steps_1shot": 2,
                        "max_target_len": 88,
                        "max_ctx_len": 48,
                        "slot_gate_threshold": 0.5,
                        "min_active_slots": 2,
                        "cavity_items": 4,
                    },
                    "counts": {
                        "train": len(train_recs),
                        "val": len(val_recs),
                        "val_short": int((val_lens <= 32).sum().item()),
                        "val_long": int(((val_lens >= 33) & (val_lens <= 88)).sum().item()),
                    },
                    "cache_mb": {"train": tr_cache["cache_mb"], "val": va_cache["cache_mb"]},
                    "timings_sec": {"preencode": 0.1, "translator": 0.1, "total": 1.0},
                },
                "translator_32d": trans_eval,
                "cond_modes": cond_results,
            }
            json_path = os.path.join(tmpdir, "phase4_v3_holographic_report.json")
            with open(json_path, "w", encoding="utf-8") as fj:
                json.dump(report, fj, ensure_ascii=False, indent=2)
            with open(json_path, "r", encoding="utf-8") as fj:
                reloaded = json.load(fj)
            self.assertIn("holo_unfold", reloaded["cond_modes"])
            self.assertIn("flat_zgod", reloaded["cond_modes"])

            md = mod.render_markdown_report(reloaded)
            self.assertIn("OrderRetention", md)
            self.assertIn("UnigramBagF1", md)
            self.assertIn("RT `z_god`", md)
            self.assertIn("RT Unfold L2 PosMAE", md)
            self.assertIn("Role-Swap End-to-End Reconstruction", md)
            self.assertIn("Cavity Perturbation Sweep", md)
            self.assertNotIn("RT `s_pool`", md)

            # Verify CLI arg parser accepts all expected Gate 3 flags cleanly
            args = mod.parse_args(
                [
                    "--p1_ckpt",
                    "checkpoints/p1_v3",
                    "--p0_ckpt",
                    "checkpoints/p0_v4",
                    "--cond_mode",
                    "all",
                    "--steps",
                    "10000",
                    "--batch_size",
                    "128",
                    "--out_dir",
                    tmpdir,
                    "--seed",
                    "7",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(args.cond_mode, "all")
            self.assertEqual(args.steps, 10000)
            self.assertEqual(args.batch_size, 128)


if __name__ == "__main__":
    unittest.main()
