#!/usr/bin/env python3
"""CPU Unit Tests for Task #142 Semi-Parallel Wave vs Content-Anchor LoRA Probe."""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from model import semi_parallel_broca_lora_v1_task_142 as model_mod
    from model.semi_parallel_broca_lora_v1_task_142 import (
        ARM_S0_FROZEN,
        ARM_W0_SCATTERED,
        ARM_W1_BLOCKWAVE,
        ARM_W2_ANCHORGLUE,
        SemiParallelLoRABrocaV1,
        build_zh_function_stoplist_ids,
        extract_content_anchor_mask,
        group_utf8_char_units,
    )
except ModuleNotFoundError:
    from model import semi_parallel_broca_lora_v1 as model_mod
    from model.semi_parallel_broca_lora_v1 import (
        ARM_S0_FROZEN,
        ARM_W0_SCATTERED,
        ARM_W1_BLOCKWAVE,
        ARM_W2_ANCHORGLUE,
        SemiParallelLoRABrocaV1,
        build_zh_function_stoplist_ids,
        extract_content_anchor_mask,
        group_utf8_char_units,
    )

try:
    from experiments.phase5_v6_reasoning import (
        semi_parallel_lora_probe_task_142 as probe_mod,
    )
    from experiments.phase5_v6_reasoning.semi_parallel_lora_probe_task_142 import (
        _is_token_seq_strict_utf8,
        build_arg_parser,
        evaluate_semi_parallel_gates,
        run_semi_parallel_lora_probe,
    )
except ModuleNotFoundError:
    from experiments.phase5_v6_reasoning import (
        semi_parallel_lora_probe as probe_mod,
    )
    from experiments.phase5_v6_reasoning.semi_parallel_lora_probe import (
        _is_token_seq_strict_utf8,
        build_arg_parser,
        evaluate_semi_parallel_gates,
        run_semi_parallel_lora_probe,
    )

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import set_seed


class TestSemiParallelLoRAProbe142(unittest.TestCase):
    """6+ CPU unit tests covering #120 isolation, UTF-8 anchor/wave safety, AST audit, and E2E."""

    def _build_tiny_broca_and_inputs(
        self,
        vocab_size: int = 1024,
        bsz: int = 4,
        seed: int = 142,
    ) -> Dict[str, Any]:
        set_seed(seed)
        device = torch.device("cpu")
        d_z = 32
        d_ctx = 24
        d_flow = 32
        base = SimplexFlowBrocaV43(
            d_z=d_z,
            d_model=d_ctx,
            d_macro=d_z,
            d_ctx=d_ctx,
            d_flow=d_flow,
            d_ptr=16,
            n_layers=2,
            n_heads=4,
            vocab_size=vocab_size,
            max_beats=8,
            stabilize_bf16=True,
        ).to(device=device).eval()
        len_pred = AnchorV4ChunkLengthPredictor(
            d_z=d_z,
            d_model=d_ctx,
            d_macro=d_z,
            d_ctx=d_ctx,
            hidden_dim=24,
            max_beats=8,
        ).to(device=device).eval()

        z_chunk_wht = torch.randn(bsz, d_z, device=device)
        z_macro_wht = torch.randn(bsz, d_z, device=device)
        has_macro = torch.ones(bsz, device=device)
        beat_idx = torch.arange(bsz, device=device, dtype=torch.long) % 4
        ctx_tokens = torch.randn(bsz, 6, d_ctx, device=device)
        ctx_mask = torch.ones(bsz, 6, device=device, dtype=torch.bool)
        a_tokens = torch.randn(bsz, 5, d_ctx, device=device)
        a_ids = torch.randint(260, vocab_size, (bsz, 5), device=device, dtype=torch.long)
        a_mask = torch.ones(bsz, 5, device=device, dtype=torch.bool)
        tgt_ids = torch.randint(260, vocab_size, (bsz, 10), device=device, dtype=torch.long)
        valid_len = torch.tensor([3, 6, 9, 10][:bsz], device=device, dtype=torch.long)
        return {
            "base": base,
            "len_pred": len_pred,
            "z_chunk_wht": z_chunk_wht,
            "z_macro_wht": z_macro_wht,
            "has_macro": has_macro,
            "beat_idx": beat_idx,
            "ctx_tokens": ctx_tokens,
            "ctx_mask": ctx_mask,
            "a_tokens": a_tokens,
            "a_ids": a_ids,
            "a_mask": a_mask,
            "tgt_ids": tgt_ids,
            "valid_len": valid_len,
        }

    def _assert_all_finite(self, obj: Any, path: str = "root") -> None:
        if isinstance(obj, float):
            self.assertTrue(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_all_finite(v, path=f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                self._assert_all_finite(v, path=f"{path}[{i}]")

    # ------------------------------------------------------------------
    # Test 1: Bit-exact `set_arm_mode(None)` & Strict Adapter Isolation
    # ------------------------------------------------------------------
    def test_1_bit_exact_s0_restoration_and_adapter_isolation(self) -> None:
        fx = self._build_tiny_broca_and_inputs(vocab_size=512, bsz=4, seed=101)
        pristine_base = copy.deepcopy(fx["base"]).eval()
        pristine_len = copy.deepcopy(fx["len_pred"]).eval()

        semi = SemiParallelLoRABrocaV1(
            base=fx["base"],
            length_predictor=fx["len_pred"],
            lora_r=4,
            lora_alpha=4.0,
            identical_adapter_init=True,
        ).eval()

        # Verify identical initial Kaiming-A / zero-B across W0, W1, W2
        for mod in semi._lora.values():
            self.assertTrue(torch.equal(mod.lora_A[ARM_W0_SCATTERED], mod.lora_A[ARM_W1_BLOCKWAVE]))
            self.assertTrue(torch.equal(mod.lora_A[ARM_W0_SCATTERED], mod.lora_A[ARM_W2_ANCHORGLUE]))
            self.assertEqual(float(mod.lora_B[ARM_W0_SCATTERED].abs().max().item()), 0.0)

        base_snap = {k: p.detach().clone() for k, p in semi.base_only_parameters()}
        w1_snap = {k: p.detach().clone() for k, p in semi._arm_named_parameters(ARM_W1_BLOCKWAVE)}
        w2_snap = {k: p.detach().clone() for k, p in semi._arm_named_parameters(ARM_W2_ANCHORGLUE)}
        w0_snap = {k: p.detach().clone() for k, p in semi._arm_named_parameters(ARM_W0_SCATTERED)}

        # Train W0 for 2 steps so both lora_B and lora_A move away from initialization
        w0_params = semi.trainable_parameters_for_arm(ARM_W0_SCATTERED)
        opt = torch.optim.AdamW(w0_params, lr=5e-2)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss, _ = semi.compute_loss_w0_scattered(
                target_ids=fx["tgt_ids"],
                valid_len=fx["valid_len"],
                z_chunk_wht=fx["z_chunk_wht"],
                z_macro_wht=fx["z_macro_wht"],
                has_macro=fx["has_macro"],
                beat_idx=fx["beat_idx"],
                ctx_tokens=fx["ctx_tokens"],
                ctx_mask=fx["ctx_mask"],
                a_tokens=fx["a_tokens"],
                a_ids=fx["a_ids"],
                a_mask=fx["a_mask"],
                max_canvas_len=14,
            )
            loss.backward()
            opt.step()

        # Verify W0 actually updated, while Base, LengthPredictor, W1, and W2 are 100% untouched
        w0_changed = any(
            not torch.equal(p.detach(), w0_snap[k])
            for k, p in semi._arm_named_parameters(ARM_W0_SCATTERED)
        )
        self.assertTrue(w0_changed, "Expected W0 LoRA parameters to change after 2 AdamW steps")
        for k, p in semi.base_only_parameters():
            self.assertTrue(torch.equal(p.detach(), base_snap[k]), f"Base param {k} mutated!")
        for k, p in semi._arm_named_parameters(ARM_W1_BLOCKWAVE):
            self.assertTrue(torch.equal(p.detach(), w1_snap[k]), f"W1 param {k} mutated during W0!")
        for k, p in semi._arm_named_parameters(ARM_W2_ANCHORGLUE):
            self.assertTrue(torch.equal(p.detach(), w2_snap[k]), f"W2 param {k} mutated during W0!")

        # Forward check: active W0 differs from pristine_base, whereas None / s0_frozen098 is bit-exact
        z_t = torch.randn(4, 12, 512)
        t_vec = torch.full((4,), 0.40)
        c_mask = torch.ones(4, 12)

        with torch.no_grad():
            p1_ref, gate_ref, aux_ref = pristine_base(
                z_t,
                t_vec,
                c_mask,
                fx["z_chunk_wht"],
                z_macro_wht=fx["z_macro_wht"],
                has_macro=fx["has_macro"],
                beat_idx=fx["beat_idx"],
                ctx_tokens=fx["ctx_tokens"],
                ctx_mask=fx["ctx_mask"],
                a_tokens=fx["a_tokens"],
                a_ids=fx["a_ids"],
                a_mask=fx["a_mask"],
            )
            semi.set_arm_mode(ARM_W0_SCATTERED)
            p1_w0, _, _ = semi(
                z_t,
                t_vec,
                c_mask,
                fx["z_chunk_wht"],
                z_macro_wht=fx["z_macro_wht"],
                has_macro=fx["has_macro"],
                beat_idx=fx["beat_idx"],
                ctx_tokens=fx["ctx_tokens"],
                ctx_mask=fx["ctx_mask"],
                a_tokens=fx["a_tokens"],
                a_ids=fx["a_ids"],
                a_mask=fx["a_mask"],
            )
            self.assertFalse(torch.equal(p1_ref, p1_w0))

            for frozen_mode in (None, ARM_S0_FROZEN):
                semi.set_arm_mode(frozen_mode)
                self.assertIsNone(semi._final_norm_hook_handle)
                p1_s0, gate_s0, aux_s0 = semi(
                    z_t,
                    t_vec,
                    c_mask,
                    fx["z_chunk_wht"],
                    z_macro_wht=fx["z_macro_wht"],
                    has_macro=fx["has_macro"],
                    beat_idx=fx["beat_idx"],
                    ctx_tokens=fx["ctx_tokens"],
                    ctx_mask=fx["ctx_mask"],
                    a_tokens=fx["a_tokens"],
                    a_ids=fx["a_ids"],
                    a_mask=fx["a_mask"],
                )
                self.assertTrue(torch.equal(p1_ref, p1_s0))
                self.assertTrue(torch.equal(gate_ref, gate_s0))
                self.assertTrue(torch.equal(aux_ref["log_p1"], aux_s0["log_p1"]))

            # Bit-exact sampling restoration check
            g1 = torch.Generator(device="cpu").manual_seed(777)
            out_ref = pristine_base.sample_batch_revisable(
                z_chunk_wht=fx["z_chunk_wht"],
                z_macro_wht=fx["z_macro_wht"],
                has_macro=fx["has_macro"],
                beat_idx=fx["beat_idx"],
                ctx_tokens=fx["ctx_tokens"],
                ctx_mask=fx["ctx_mask"],
                a_tokens=fx["a_tokens"],
                a_ids=fx["a_ids"],
                a_mask=fx["a_mask"],
                length_predictor=pristine_len,
                num_rounds=2,
                ode_steps_per_round=3,
                use_utf8_viterbi=True,
                max_canvas_len=12,
                generator=g1,
            )
            g2 = torch.Generator(device="cpu").manual_seed(777)
            semi.set_arm_mode(None)
            out_s0 = semi.sample_batch_revisable(
                z_chunk_wht=fx["z_chunk_wht"],
                z_macro_wht=fx["z_macro_wht"],
                has_macro=fx["has_macro"],
                beat_idx=fx["beat_idx"],
                ctx_tokens=fx["ctx_tokens"],
                ctx_mask=fx["ctx_mask"],
                a_tokens=fx["a_tokens"],
                a_ids=fx["a_ids"],
                a_mask=fx["a_mask"],
                length_predictor=fx["len_pred"],
                num_rounds=2,
                ode_steps_per_round=3,
                use_utf8_viterbi=True,
                max_canvas_len=12,
                generator=g2,
            )
            self.assertTrue(torch.equal(out_ref["gen_ids"], out_s0["gen_ids"]))
            self.assertTrue(torch.equal(out_ref["p1_final"], out_s0["p1_final"]))

            # Lightweight checkpoint save/load round-trip
            with tempfile.TemporaryDirectory() as tmpd:
                ckpt_p = os.path.join(tmpd, "w0.pt")
                semi.save_arm_checkpoint(ARM_W0_SCATTERED, ckpt_p, extra_meta={"step": 2})
                saved_w0 = {
                    k: p.detach().clone()
                    for k, p in semi._arm_named_parameters(ARM_W0_SCATTERED)
                }
                for _, p in semi._arm_named_parameters(ARM_W0_SCATTERED):
                    p.zero_()
                meta_loaded = semi.load_arm_checkpoint(ARM_W0_SCATTERED, ckpt_p)
                self.assertEqual(meta_loaded.get("step"), 2)
                for k, p in semi._arm_named_parameters(ARM_W0_SCATTERED):
                    self.assertTrue(torch.equal(p.detach(), saved_w0[k]))

    # ------------------------------------------------------------------
    # Test 2: `extract_content_anchor_mask` Scoring, Spacing & UTF-8 Units
    # ------------------------------------------------------------------
    def test_2_extract_content_anchor_mask_scoring_spacing_and_utf8_units(self) -> None:
        tok = CharTokenizer()
        stoplist = build_zh_function_stoplist_ids(tok)
        pad_id = int(tok.pad_token_id)

        for sw in ("的", "了", "是", "在", "，", "。"):
            ids_sw = tok.encode(sw, add_special_tokens=False)
            if len(ids_sw) == 1:
                self.assertIn(ids_sw[0], stoplist)
        for cw in ("8", "A", "散", "列"):
            ids_cw = tok.encode(cw, add_special_tokens=False)
            self.assertEqual(len(ids_cw), 1)
            self.assertNotIn(ids_cw[0], stoplist)

        # Row 0: "的 8 是 在 A 了 ， 散 。" -> 9 single-slot tokens; content at idx 1 ('8'), 4 ('A'), 7 ('散')
        row0 = tok.encode("的8是在A了，散。", add_special_tokens=False)
        self.assertEqual(len(row0), 9)

        # Row 1: stopword + 3-byte UTF-8 [0xE9, 0xBE, 0x98] ("龘") + stopwords + 4-byte UTF-8 [0xF0, 0x9F, 0x9A, 0x80] + punct
        id_de = tok.encode("的", add_special_tokens=False)[0]
        id_shi = tok.encode("是", add_special_tokens=False)[0]
        id_zai = tok.encode("在", add_special_tokens=False)[0]
        id_period = tok.encode("。", add_special_tokens=False)[0]
        row1 = [id_de, 0xE9, 0xBE, 0x98, id_shi, id_zai, 0xF0, 0x9F, 0x9A, 0x80, id_period]
        self.assertEqual(len(row1), 11)

        l_cap = 12
        tgt = torch.full((2, l_cap), pad_id, dtype=torch.long)
        tgt[0, : len(row0)] = torch.tensor(row0, dtype=torch.long)
        tgt[1, : len(row1)] = torch.tensor(row1, dtype=torch.long)
        v_len = torch.tensor([len(row0), len(row1)], dtype=torch.long)

        anc_mask = extract_content_anchor_mask(
            tgt_ids=tgt,
            valid_len=v_len,
            stoplist_ids_set=stoplist,
            pad_idx=pad_id,
            anchor_frac=0.35,
            min_spacing=2,
        )
        self.assertEqual(tuple(anc_mask.shape), (2, l_cap))
        self.assertEqual(anc_mask.dtype, torch.bool)

        # Row 0: k_anc = round(0.35 * 9) = 3 -> must select exactly indices {1, 4, 7} ('8', 'A', '散')
        sel_r0 = torch.nonzero(anc_mask[0], as_tuple=False).squeeze(-1).tolist()
        self.assertEqual(sel_r0, [1, 4, 7])
        for a_idx, b_idx in zip(sel_r0[:-1], sel_r0[1:]):
            self.assertGreaterEqual(b_idx - a_idx, 2)

        # Row 1: verify multi-byte UTF-8 runs [1:4) and [6:10) are NEVER sheared mid-character!
        r1_units = group_utf8_char_units(row1, len(row1))
        self.assertIn((1, 4), r1_units)
        self.assertIn((6, 10), r1_units)
        m1 = anc_mask[1].tolist()
        self.assertTrue(
            all(m1[1:4]) or (not any(m1[1:4])),
            f"3-byte UTF-8 unit [1:4) was sheared: {m1[1:4]}",
        )
        self.assertTrue(
            all(m1[6:10]) or (not any(m1[6:10])),
            f"4-byte UTF-8 unit [6:10) was sheared: {m1[6:10]}",
        )
        # At least one multi-byte rare content character must be selected over surrounding stopwords
        self.assertTrue(all(m1[1:4]) or all(m1[6:10]))
        self.assertFalse(m1[0])
        self.assertFalse(m1[10])
        self.assertFalse(any(m1[len(row1) :]))

    # ------------------------------------------------------------------
    # Test 3: Arm W1 Loss, Gradients, Prefix Dropout & UTF-8 3-Wave Output
    # ------------------------------------------------------------------
    def test_3_w1_blockwave_loss_gradients_and_utf8_3wave_sampling(self) -> None:
        tok = CharTokenizer()
        fx = self._build_tiny_broca_and_inputs(vocab_size=tok.vocab_size, bsz=4, seed=202)
        # Inject a 3-byte UTF-8 sequence crossing block boundary 4 (`j = 3, 4, 5`) in row 2
        fx["tgt_ids"][2, 3:6] = torch.tensor([0xE4, 0xB8, 0xAD], dtype=torch.long)

        semi = SemiParallelLoRABrocaV1(
            base=fx["base"],
            length_predictor=fx["len_pred"],
            lora_r=4,
            lora_alpha=4.0,
        )
        w1_params = semi.trainable_parameters_for_arm(ARM_W1_BLOCKWAVE)
        opt = torch.optim.AdamW(w1_params, lr=2e-2)

        lora_a_grad_norm_step2 = 0.0
        lora_b_grad_norm_step1 = 0.0
        for step_idx in range(2):
            opt.zero_grad(set_to_none=True)
            loss, metrics = semi.compute_loss_w1_blockwave(
                target_ids=fx["tgt_ids"],
                valid_len=fx["valid_len"],
                z_chunk_wht=fx["z_chunk_wht"],
                z_macro_wht=fx["z_macro_wht"],
                has_macro=fx["has_macro"],
                beat_idx=fx["beat_idx"],
                ctx_tokens=fx["ctx_tokens"],
                ctx_mask=fx["ctx_mask"],
                a_tokens=fx["a_tokens"],
                a_ids=fx["a_ids"],
                a_mask=fx["a_mask"],
                prefix_dropout_prob=0.25,
                max_canvas_len=16,
            )
            self.assertTrue(bool(torch.isfinite(loss).item()))
            self._assert_all_finite(metrics)
            loss.backward()

            if step_idx == 0:
                lora_b_grad_norm_step1 = sum(
                    float(p.grad.abs().sum().item())
                    for k, p in semi._arm_named_parameters(ARM_W1_BLOCKWAVE)
                    if k.endswith(".B") and p.grad is not None
                )
            else:
                lora_a_grad_norm_step2 = sum(
                    float(p.grad.abs().sum().item())
                    for k, p in semi._arm_named_parameters(ARM_W1_BLOCKWAVE)
                    if k.endswith(".A") and p.grad is not None
                )

            # Base #098 and inactive arms MUST have zero gradients
            for k, p in semi.base_only_parameters():
                self.assertIsNone(p.grad, f"Unexpected gradient on frozen base param {k}")
            for other in (ARM_W0_SCATTERED, ARM_W2_ANCHORGLUE):
                for k, p in semi._arm_named_parameters(other):
                    self.assertIsNone(p.grad, f"Unexpected gradient on inactive {other} param {k}")
            opt.step()

        self.assertGreater(lora_b_grad_norm_step1, 0.0)
        self.assertGreater(lora_a_grad_norm_step2, 0.0)

        # Verify `prefix_dropout_prob=0.25` produces both dropped-to-unlocked and corrupted prefix slots
        set_seed(1420)
        big_bsz = 32
        _, big_m = semi.compute_loss_w1_blockwave(
            target_ids=fx["tgt_ids"][:1].expand(big_bsz, -1),
            valid_len=torch.full((big_bsz,), 10, dtype=torch.long),
            z_chunk_wht=fx["z_chunk_wht"][:1].expand(big_bsz, -1),
            max_canvas_len=16,
            prefix_dropout_prob=0.25,
        )
        self.assertGreater(big_m["prefix_dropped_frac"], 0.0)
        self.assertGreater(big_m["corrupt_frac"], 0.0)

        # Force high bias on raw UTF-8 multi-byte bytes so Wave-0/1 boundary alignment is stress-tested
        with torch.no_grad():
            semi.base.vocab_head.bias[0xE4] += 5.0
            semi.base.vocab_head.bias[0xB8] += 5.0
            semi.base.vocab_head.bias[0xAD] += 5.0

        semi.eval()
        out = semi.sample_batch_revisable(
            z_chunk_wht=fx["z_chunk_wht"],
            z_macro_wht=fx["z_macro_wht"],
            has_macro=fx["has_macro"],
            beat_idx=fx["beat_idx"],
            ctx_tokens=fx["ctx_tokens"],
            ctx_mask=fx["ctx_mask"],
            a_tokens=fx["a_tokens"],
            a_ids=fx["a_ids"],
            a_mask=fx["a_mask"],
            length_predictor=fx["len_pred"],
            ode_steps_per_round=3,
            use_true_len=True,
            true_len=torch.tensor([6, 9, 10, 11], dtype=torch.long),
            max_canvas_len=16,
            tokenizer=tok,
            generator=torch.Generator(device="cpu").manual_seed(303),
            return_round_trace=True,
        )
        self.assertEqual(len(out["round_trace"]), 3)
        for b in range(4):
            n_keep = int(out["gen_lens"][b].item())
            seq = out["gen_ids"][b, :n_keep].tolist()
            self.assertTrue(_is_token_seq_strict_utf8(seq, pad_id=tok.pad_token_id))
            self.assertNotIn("\ufffd", out["gen_texts"][b])
            # Wave-0 locked prefix must also be strict UTF-8 (never sheared mid-sequence!)
            w0_mask = out["round_trace"][0]["locked_mask"][b]
            w0_ids = out["round_trace"][0]["locked_ids"][b][w0_mask].tolist()
            self.assertTrue(_is_token_seq_strict_utf8(w0_ids, pad_id=tok.pad_token_id))

    # ------------------------------------------------------------------
    # Test 4: Arm W2 Loss, Salience Head Gradients & UTF-8 2-Wave Output
    # ------------------------------------------------------------------
    def test_4_w2_anchorglue_loss_salience_gradients_and_utf8_2wave_sampling(self) -> None:
        tok = CharTokenizer()
        fx = self._build_tiny_broca_and_inputs(vocab_size=tok.vocab_size, bsz=4, seed=404)
        semi = SemiParallelLoRABrocaV1(
            base=fx["base"],
            length_predictor=fx["len_pred"],
            lora_r=4,
            lora_alpha=4.0,
        )
        w2_params = semi.trainable_parameters_for_arm(ARM_W2_ANCHORGLUE)
        opt = torch.optim.AdamW(w2_params, lr=2e-2)

        sal_grad_step1 = 0.0
        lora_b_grad_step1 = 0.0
        lora_a_grad_step2 = 0.0

        for step_idx in range(2):
            opt.zero_grad(set_to_none=True)
            loss, metrics = semi.compute_loss_w2_anchorglue(
                target_ids=fx["tgt_ids"],
                valid_len=fx["valid_len"],
                z_chunk_wht=fx["z_chunk_wht"],
                z_macro_wht=fx["z_macro_wht"],
                has_macro=fx["has_macro"],
                beat_idx=fx["beat_idx"],
                ctx_tokens=fx["ctx_tokens"],
                ctx_mask=fx["ctx_mask"],
                a_tokens=fx["a_tokens"],
                a_ids=fx["a_ids"],
                a_mask=fx["a_mask"],
                max_canvas_len=16,
            )
            self.assertTrue(bool(torch.isfinite(loss).item()))
            self._assert_all_finite(metrics)
            self.assertGreater(metrics["loss_salience"], 0.0)
            loss.backward()

            if step_idx == 0:
                sal_grad_step1 = sum(
                    float(p.grad.abs().sum().item())
                    for p in semi.w2_anchor_salience_head.parameters()
                    if p.grad is not None
                )
                lora_b_grad_step1 = sum(
                    float(p.grad.abs().sum().item())
                    for k, p in semi._arm_named_parameters(ARM_W2_ANCHORGLUE)
                    if k.startswith("lora.") and k.endswith(".B") and p.grad is not None
                )
            else:
                lora_a_grad_step2 = sum(
                    float(p.grad.abs().sum().item())
                    for k, p in semi._arm_named_parameters(ARM_W2_ANCHORGLUE)
                    if k.startswith("lora.") and k.endswith(".A") and p.grad is not None
                )

            for k, p in semi.base_only_parameters():
                self.assertIsNone(p.grad, f"Unexpected gradient on frozen base param {k}")
            for other in (ARM_W0_SCATTERED, ARM_W1_BLOCKWAVE):
                for k, p in semi._arm_named_parameters(other):
                    self.assertIsNone(p.grad, f"Unexpected gradient on inactive {other} param {k}")
            opt.step()

        self.assertGreater(sal_grad_step1, 0.0, "w2_anchor_salience_head received zero gradient")
        self.assertGreater(lora_b_grad_step1, 0.0, "W2 LoRA B received zero gradient")
        self.assertGreater(lora_a_grad_step2, 0.0, "W2 LoRA A received zero gradient")

        with torch.no_grad():
            semi.base.vocab_head.bias[0xE6] += 4.5
            semi.base.vocab_head.bias[0xB1] += 4.5
            semi.base.vocab_head.bias[0x89] += 4.5

        semi.eval()
        true_lens = torch.tensor([6, 8, 9, 10], dtype=torch.long)
        out = semi.sample_batch_revisable(
            z_chunk_wht=fx["z_chunk_wht"],
            z_macro_wht=fx["z_macro_wht"],
            has_macro=fx["has_macro"],
            beat_idx=fx["beat_idx"],
            ctx_tokens=fx["ctx_tokens"],
            ctx_mask=fx["ctx_mask"],
            a_tokens=fx["a_tokens"],
            a_ids=fx["a_ids"],
            a_mask=fx["a_mask"],
            length_predictor=fx["len_pred"],
            ode_steps_per_round=3,
            use_true_len=True,
            true_len=true_lens,
            max_canvas_len=16,
            tokenizer=tok,
            generator=torch.Generator(device="cpu").manual_seed(505),
            return_round_trace=True,
        )
        self.assertEqual(len(out["round_trace"]), 2)
        self.assertIn("salience_prob", out["round_trace"][0])
        for b in range(4):
            w0_locked_cnt = int(out["round_trace"][0]["locked_mask"][b].long().sum().item())
            self.assertGreater(w0_locked_cnt, 0)
            self.assertLess(w0_locked_cnt, int(true_lens[b].item()))
            n_keep = int(out["gen_lens"][b].item())
            seq = out["gen_ids"][b, :n_keep].tolist()
            self.assertTrue(_is_token_seq_strict_utf8(seq, pad_id=tok.pad_token_id))
            self.assertNotIn("\ufffd", out["gen_texts"][b])

    # ------------------------------------------------------------------
    # Test 5: MPS & float64 AST Safety Audit Across Model + Probe
    # ------------------------------------------------------------------
    def test_5_mps_and_float64_ast_safety_audit(self) -> None:
        target_files = [
            os.path.abspath(model_mod.__file__),
            os.path.abspath(probe_mod.__file__),
        ]
        for src_path in target_files:
            with open(src_path, "r", encoding="utf-8") as f:
                src_text = f.read()
            tree = ast.parse(src_text, filename=src_path)

            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotEqual(
                        node.attr,
                        "float64",
                        f"Forbidden float64 attribute at line {node.lineno} in {src_path}",
                    )
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "non_blocking":
                            is_const_true = (
                                isinstance(kw.value, ast.Constant) and kw.value.value is True
                            )
                            self.assertFalse(
                                is_const_true,
                                f"Forbidden non_blocking=True at line {node.lineno} in {src_path}",
                            )
                    if isinstance(node.func, ast.Attribute):
                        attr = node.func.attr
                        self.assertNotEqual(
                            attr,
                            "index_copy_",
                            f"Forbidden .index_copy_ at line {node.lineno} in {src_path}",
                        )
                        self.assertNotEqual(
                            attr,
                            "double",
                            f"Forbidden .double() at line {node.lineno} in {src_path}",
                        )
                        if attr == "to":
                            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                            self.assertFalse(
                                ("device" in kw_names and "dtype" in kw_names),
                                f"Forbidden coupled .to(device=..., dtype=...) at line {node.lineno} in {src_path}",
                            )
                            self.assertLess(
                                len(node.args),
                                2,
                                f"Forbidden positional coupled .to(dev, dtype) at line {node.lineno} in {src_path}",
                            )

    # ------------------------------------------------------------------
    # Test 6: End-to-End `--synthetic_tiny` CPU Smoke Test & Hard Gates
    # ------------------------------------------------------------------
    def test_6_end_to_end_synthetic_tiny_smoke_and_hard_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            out_dir = os.path.join(tmpd, "results")
            ckpt_dir = os.path.join(tmpd, "lora_ckpts")
            args = build_arg_parser().parse_args(
                [
                    "--synthetic_tiny",
                    "--steps",
                    "3",
                    "--batch_size",
                    "4",
                    "--n_val_beat_eval",
                    "6",
                    "--n_cond_swap_pairs",
                    "6",
                    "--lora_ckpt_dir",
                    ckpt_dir,
                    "--out_dir",
                    out_dir,
                    "--seed",
                    "42",
                ]
            )
            report = run_semi_parallel_lora_probe(args)

            json_path = os.path.join(out_dir, "semi_parallel_lora_report.json")
            md_path = os.path.join(out_dir, "semi_parallel_lora_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            for arm_m in (ARM_W0_SCATTERED, ARM_W1_BLOCKWAVE, ARM_W2_ANCHORGLUE):
                self.assertTrue(os.path.isfile(os.path.join(ckpt_dir, f"{arm_m}_lora.pt")))

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            self._assert_all_finite(loaded)
            self.assertEqual(float(loaded["meta"]["base_weights_max_abs_diff"]), 0.0)
            arm_names = [a["arm"] for a in loaded["arms"]]
            self.assertEqual(
                arm_names,
                ["S0_Frozen098", "W0_Scattered", "W1_BlockWave3x4", "W2_AnchorGlue2W"],
            )
            for arm_entry in loaded["arms"]:
                sa = arm_entry["suite_a_single_beat"]
                cl = arm_entry["val_zh_closed_loop"]
                self.assertGreaterEqual(float(sa["cond_swap_win_rate"]), 0.0)
                self.assertLessEqual(float(sa["cond_swap_win_rate"]), 1.0)
                self.assertAlmostEqual(float(sa["utf8_valid_rate"]), 1.0, places=6)
                self.assertAlmostEqual(float(cl["utf8_valid_rate"]), 1.0, places=6)
                self.assertEqual(len(arm_entry["zh_showcase"]), 3)

            for token in (
                "S0_Frozen098",
                "W0_Scattered",
                "W1_BlockWave3x4",
                "W2_AnchorGlue2W",
                "CondSwap_WinRate",
                "TrainBank_VCR",
                "zh_direct_qa",
            ):
                self.assertIn(token, md_text)
            _ = report

        # Deterministic Hard Gate unit check (Gate 1 + Gate 2 + Gate 3)
        def _mock_arm(name: str, rt: float, swap: float, vcr: float) -> Dict[str, Any]:
            return {
                "arm": name,
                "suite_a_single_beat": {"cond_swap_win_rate": swap},
                "val_zh_closed_loop": {
                    "mean_rt_cos": rt,
                    "non_stutter": 0.98,
                    "utf8_valid_rate": 1.0,
                    "train_bank_vcr": vcr,
                },
            }

        g_ok = evaluate_semi_parallel_gates(
            [
                _mock_arm("S0_Frozen098", rt=0.770, swap=0.95, vcr=0.01),
                _mock_arm("W0_Scattered", rt=0.790, swap=0.94, vcr=0.01),
                _mock_arm("W1_BlockWave3x4", rt=0.845, swap=0.93, vcr=0.02),
                _mock_arm("W2_AnchorGlue2W", rt=0.855, swap=0.85, vcr=0.02),  # fails Gate 2 (<0.90)
            ]
        )
        self.assertEqual(g_ok["decision"], "GO_SEMI_PARALLEL_TOPOLOGY_VALIDATED")
        self.assertEqual(g_ok["winning_arms"], ["W1_BlockWave3x4"])
        self.assertFalse(
            g_ok["per_arm"]["W2_AnchorGlue2W"]["gate2_anti_092_obedience"]["pass"]
        )


if __name__ == "__main__":
    unittest.main()
