#!/usr/bin/env python3
"""CPU Unit Tests for Task #146 Pure t=0 Masked Simplex Block-Size Ladder LoRA Probe."""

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
    from model import pure_mask_block_ladder_lora_v1_task_146 as model_mod
    from model.pure_mask_block_ladder_lora_v1_task_146 import (
        ARM_BLOCK_SIZES,
        ARM_S0_FROZEN,
        ARM_T0_B4,
        ARM_T1_B2,
        ARM_T2_B1,
        LORA_ADAPTER_ARMS,
        PureMaskBlockLadderBrocaV1,
        compute_utf8_block_cuts,
    )
except ModuleNotFoundError:
    from model import pure_mask_block_ladder_lora_v1 as model_mod
    from model.pure_mask_block_ladder_lora_v1 import (
        ARM_BLOCK_SIZES,
        ARM_S0_FROZEN,
        ARM_T0_B4,
        ARM_T1_B2,
        ARM_T2_B1,
        LORA_ADAPTER_ARMS,
        PureMaskBlockLadderBrocaV1,
        compute_utf8_block_cuts,
    )

try:
    from experiments.phase5_v6_reasoning import (
        pure_mask_block_ladder_probe_task_146 as probe_mod,
    )
    from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe_task_146 import (
        build_arg_parser,
        build_zh_train_bigram_table,
        compute_zh_bigram_hit_rate,
        evaluate_pure_mask_ladder_gates,
        run_pure_mask_block_ladder_probe,
    )
except ModuleNotFoundError:
    from experiments.phase5_v6_reasoning import (
        pure_mask_block_ladder_probe as probe_mod,
    )
    from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
        build_arg_parser,
        build_zh_train_bigram_table,
        compute_zh_bigram_hit_rate,
        evaluate_pure_mask_ladder_gates,
        run_pure_mask_block_ladder_probe,
    )

from experiments.phase5_v6_reasoning.semi_parallel_lora_probe import (
    _is_token_seq_strict_utf8,
)
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import set_seed


class TestPureMaskBlockLadderProbe146(unittest.TestCase):
    """6 CPU unit tests covering #120 isolation, zero t_row*gamma leak, UTF-8 K=4, BigramHit, AST & E2E."""

    def _build_tiny_broca_and_inputs(
        self,
        vocab_size: int = 1024,
        bsz: int = 4,
        seed: int = 146,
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

        ladder = PureMaskBlockLadderBrocaV1(
            base=fx["base"],
            length_predictor=fx["len_pred"],
            lora_r=4,
            lora_alpha=4.0,
            identical_adapter_init=True,
        ).eval()

        # Verify identical initial Kaiming-A / zero-B across T0, T1, T2
        for mod in ladder._lora.values():
            self.assertTrue(torch.equal(mod.lora_A[ARM_T0_B4], mod.lora_A[ARM_T1_B2]))
            self.assertTrue(torch.equal(mod.lora_A[ARM_T0_B4], mod.lora_A[ARM_T2_B1]))
            self.assertEqual(float(mod.lora_B[ARM_T0_B4].abs().max().item()), 0.0)

        base_snap = {k: p.detach().clone() for k, p in ladder.base_only_parameters()}
        t0_snap = {k: p.detach().clone() for k, p in ladder._arm_named_parameters(ARM_T0_B4)}
        t1_snap = {k: p.detach().clone() for k, p in ladder._arm_named_parameters(ARM_T1_B2)}
        t2_snap = {k: p.detach().clone() for k, p in ladder._arm_named_parameters(ARM_T2_B1)}

        # Train T0 for 2 steps so both lora_B and lora_A move away from initialization
        t0_params = ladder.trainable_parameters_for_arm(ARM_T0_B4)
        opt = torch.optim.AdamW(t0_params, lr=5e-2)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss, _ = ladder.compute_loss_pure_mask_block(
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
                block_size=4,
                max_canvas_len=14,
            )
            loss.backward()
            opt.step()

        # Verify T0 changed, while Base, LengthPredictor, T1, and T2 are 100% untouched
        t0_changed = any(
            not torch.equal(p.detach(), t0_snap[k])
            for k, p in ladder._arm_named_parameters(ARM_T0_B4)
        )
        self.assertTrue(t0_changed, "Expected T0 LoRA parameters to change after 2 AdamW steps")
        for k, p in ladder.base_only_parameters():
            self.assertEqual(
                float((p.detach() - base_snap[k]).abs().max().item()),
                0.0,
                f"Base param {k} mutated!",
            )
        for k, p in ladder._arm_named_parameters(ARM_T1_B2):
            self.assertTrue(torch.equal(p.detach(), t1_snap[k]), f"T1 param {k} mutated during T0!")
        for k, p in ladder._arm_named_parameters(ARM_T2_B1):
            self.assertTrue(torch.equal(p.detach(), t2_snap[k]), f"T2 param {k} mutated during T0!")

        # Forward check: active T0 differs from pristine_base, whereas None / s0_frozen098 is bit-exact
        z_t = torch.zeros(4, 12, 512)
        t_vec = torch.zeros(4, 12)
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
            ladder.set_arm_mode(ARM_T0_B4)
            p1_t0, _, _ = ladder(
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
            self.assertFalse(torch.equal(p1_ref, p1_t0))

            for frozen_mode in (None, ARM_S0_FROZEN):
                ladder.set_arm_mode(frozen_mode)
                p1_s0, gate_s0, aux_s0 = ladder(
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
            ladder.set_arm_mode(None)
            out_s0 = ladder.sample_batch_revisable(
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
                ckpt_p = os.path.join(tmpd, "t0.pt")
                ladder.save_arm_checkpoint(ARM_T0_B4, ckpt_p, extra_meta={"step": 2})
                saved_t0 = {
                    k: p.detach().clone()
                    for k, p in ladder._arm_named_parameters(ARM_T0_B4)
                }
                for _, p in ladder._arm_named_parameters(ARM_T0_B4):
                    p.zero_()
                meta_loaded = ladder.load_arm_checkpoint(ARM_T0_B4, ckpt_p)
                self.assertEqual(meta_loaded.get("step"), 2)
                for k, p in ladder._arm_named_parameters(ARM_T0_B4):
                    self.assertTrue(torch.equal(p.detach(), saved_t0[k]))

    # ------------------------------------------------------------------
    # Test 2: Mathematical Zero `t_row * gamma` Leak Proof via Pre-Hook
    # ------------------------------------------------------------------
    def test_2_zero_t_row_gamma_leak_proof_across_t0_t1_t2(self) -> None:
        fx = self._build_tiny_broca_and_inputs(vocab_size=512, bsz=8, seed=202)
        fx["tgt_ids"] = torch.randint(260, 512, (8, 12), dtype=torch.long)
        fx["valid_len"] = torch.tensor([6, 8, 9, 10, 11, 12, 7, 10], dtype=torch.long)

        ladder = PureMaskBlockLadderBrocaV1(
            base=fx["base"],
            length_predictor=fx["len_pred"],
            lora_r=4,
            lora_alpha=4.0,
        )

        captured: List[Dict[str, torch.Tensor]] = []

        def _pre_hook(_mod: Any, args: Any, kwargs: Any) -> None:
            z_t_in = args[0]
            t_slot_in = args[1]
            locked_mask_in = kwargs["locked_mask"]
            locked_ids_in = kwargs["locked_ids"]
            captured.append(
                {
                    "z_t": z_t_in.detach().clone(),
                    "t_slot": t_slot_in.detach().clone(),
                    "locked_mask": locked_mask_in.detach().clone(),
                    "locked_ids": locked_ids_in.detach().clone(),
                }
            )

        handle = ladder.base.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        try:
            for arm_mode in LORA_ADAPTER_ARMS:
                bs = ARM_BLOCK_SIZES[arm_mode]
                ladder.trainable_parameters_for_arm(arm_mode)
                captured.clear()
                set_seed(1460 + bs)
                loss, metrics = ladder.compute_loss_pure_mask_block(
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
                    block_size=bs,
                    prefix_dropout_prob=0.25,
                    max_canvas_len=16,
                )
                self.assertTrue(bool(torch.isfinite(loss).item()))
                self._assert_all_finite(metrics)
                self.assertIn("ce_active_t0", metrics)
                self.assertGreater(metrics["ce_active_t0"], 0.0)
                self.assertEqual(len(captured), 1)

                cap = captured[0]
                z_t = cap["z_t"]
                t_slot = cap["t_slot"]
                locked_bool = cap["locked_mask"] > 0.5
                locked_ids = cap["locked_ids"]
                unlocked_bool = ~locked_bool

                self.assertTrue(bool(unlocked_bool.any()), f"No unlocked slots in {arm_mode}")
                # MATHEMATICAL ZERO-LEAK PROOF: every unlocked slot has z_t == 0.0 and t_slot == 0.0!
                max_unlocked_z = float(z_t[unlocked_bool].abs().max().item())
                max_unlocked_t = float(t_slot[unlocked_bool].abs().max().item())
                self.assertEqual(
                    max_unlocked_z,
                    0.0,
                    f"[{arm_mode}] Non-zero z_t leak on unlocked slots: {max_unlocked_z}",
                )
                self.assertEqual(
                    max_unlocked_t,
                    0.0,
                    f"[{arm_mode}] Non-zero t_slot on unlocked slots: {max_unlocked_t}",
                )

                # Locked slots must have t_slot == 1.0 and z_t == +simplex_gamma ONLY at locked_ids
                if bool(locked_bool.any()):
                    self.assertEqual(
                        float((t_slot[locked_bool] - 1.0).abs().max().item()),
                        0.0,
                    )
                    locked_z = z_t[locked_bool]
                    locked_id_vals = locked_ids[locked_bool].clamp(0, ladder.vocab_size - 1)
                    gathered = locked_z.gather(-1, locked_id_vals.unsqueeze(-1)).squeeze(-1)
                    self.assertEqual(
                        float((gathered - ladder.simplex_gamma).abs().max().item()),
                        0.0,
                    )
                    # Total row sum on locked slot equals simplex_gamma (0.0 everywhere else)
                    self.assertEqual(
                        float((locked_z.abs().sum(dim=-1) - ladder.simplex_gamma).abs().max().item()),
                        0.0,
                    )
        finally:
            handle.remove()

        # Verify prefix_dropout_prob=0.25 produces both dropped and corrupted prefix slots
        set_seed(1469)
        big_n = 32
        _, big_m = ladder.compute_loss_pure_mask_block(
            target_ids=fx["tgt_ids"][:1].expand(big_n, -1),
            valid_len=torch.full((big_n,), 12, dtype=torch.long),
            z_chunk_wht=fx["z_chunk_wht"][:1].expand(big_n, -1),
            block_size=2,
            prefix_dropout_prob=0.25,
            max_canvas_len=16,
        )
        self.assertGreater(big_m["prefix_dropped_frac"], 0.0)
        self.assertGreater(big_m["corrupt_frac"], 0.0)

    # ------------------------------------------------------------------
    # Test 3: UTF-8 Multi-Byte Safety, K=4 Diversity & Exact FwdPasses Ordering
    # ------------------------------------------------------------------
    def test_3_utf8_boundary_safety_k4_diversity_and_fwd_passes_ordering(self) -> None:
        tok = CharTokenizer()
        # Verify compute_utf8_block_cuts never shears 3-byte [3:6) or 4-byte [7:11) UTF-8 units
        row_mixed = [260, 261, 262, 0xE4, 0xB8, 0xAD, 263, 0xF0, 0x9F, 0x9A, 0x80, 264]
        for bs in (4, 2, 1):
            cuts = compute_utf8_block_cuts(row_mixed, len(row_mixed), block_size=bs)
            self.assertEqual(cuts[0], 0)
            self.assertEqual(cuts[-1], len(row_mixed))
            for c in cuts[1:-1]:
                self.assertFalse(
                    128 <= row_mixed[c] <= 191,
                    f"block_size={bs} cut {c} landed on UTF-8 continuation byte!",
                )
        # For block_size=1, every UTF-8 unit is its own cut -> 7 units = 8 cut points
        cuts_b1 = compute_utf8_block_cuts(row_mixed, len(row_mixed), block_size=1)
        self.assertEqual(cuts_b1, [0, 1, 2, 3, 6, 7, 11, 12])

        # Build tiny Broca with CharTokenizer vocab & stress-test raw UTF-8 bytes + K=4 diversity
        fx = self._build_tiny_broca_and_inputs(vocab_size=tok.vocab_size, bsz=2, seed=303)
        ladder = PureMaskBlockLadderBrocaV1(
            base=fx["base"],
            length_predictor=fx["len_pred"],
            lora_r=4,
            lora_alpha=4.0,
            default_sample_temp=0.55,
            default_top_k=12,
        ).eval()

        # Boost both 3-byte UTF-8 ("中": E4 B8 AD) and several CJK tokens so top-12 has rich UTF-8 mix
        with torch.no_grad():
            ladder.base.vocab_head.bias[0xE4] += 4.5
            ladder.base.vocab_head.bias[0xB8] += 4.5
            ladder.base.vocab_head.bias[0xAD] += 4.5
            for tid in range(300, 320):
                ladder.base.vocab_head.bias[tid] += 4.0

        # Repeat bsz=2 items K=4 times consecutively (mimicking sample_simplex_best_of_k_p1)
        k = 4
        zc_rep = fx["z_chunk_wht"].repeat_interleave(k, dim=0)
        zm_rep = fx["z_macro_wht"].repeat_interleave(k, dim=0)
        hm_rep = fx["has_macro"].repeat_interleave(k, dim=0)
        bi_rep = fx["beat_idx"].repeat_interleave(k, dim=0)
        ct_rep = fx["ctx_tokens"].repeat_interleave(k, dim=0)
        cm_rep = fx["ctx_mask"].repeat_interleave(k, dim=0)
        at_rep = fx["a_tokens"].repeat_interleave(k, dim=0)
        ai_rep = fx["a_ids"].repeat_interleave(k, dim=0)
        am_rep = fx["a_mask"].repeat_interleave(k, dim=0)
        tlen_rep = torch.full((2 * k,), 8, dtype=torch.long)

        fwd_by_arm: Dict[str, float] = {}
        for arm_mode in LORA_ADAPTER_ARMS:
            ladder.set_arm_mode(arm_mode)
            out1 = ladder.sample_batch_revisable(
                z_chunk_wht=zc_rep,
                z_macro_wht=zm_rep,
                has_macro=hm_rep,
                beat_idx=bi_rep,
                ctx_tokens=ct_rep,
                ctx_mask=cm_rep,
                a_tokens=at_rep,
                a_ids=ai_rep,
                a_mask=am_rep,
                length_predictor=fx["len_pred"],
                use_true_len=True,
                true_len=tlen_rep,
                max_canvas_len=16,
                tokenizer=tok,
                generator=torch.Generator(device="cpu").manual_seed(111),
                return_round_trace=True,
            )
            out2 = ladder.sample_batch_revisable(
                z_chunk_wht=zc_rep,
                z_macro_wht=zm_rep,
                has_macro=hm_rep,
                beat_idx=bi_rep,
                ctx_tokens=ct_rep,
                ctx_mask=cm_rep,
                a_tokens=at_rep,
                a_ids=ai_rep,
                a_mask=am_rep,
                length_predictor=fx["len_pred"],
                use_true_len=True,
                true_len=tlen_rep,
                max_canvas_len=16,
                tokenizer=tok,
                generator=torch.Generator(device="cpu").manual_seed(999),
            )
            fwd_by_arm[arm_mode] = float(out1["mean_forward_passes_per_beat"])

            # Candidate 0 of each K=4 group MUST be deterministic greedy regardless of seed!
            for g_idx in range(2):
                r0 = g_idx * k
                self.assertTrue(
                    torch.equal(out1["gen_ids"][r0], out2["gen_ids"][r0]),
                    f"[{arm_mode}] Candidate 0 was not deterministic greedy!",
                )
                # Candidates 0..3 must be 100% strict UTF-8 AND contain distinct phrasings
                group_seqs = set()
                for c in range(k):
                    r = r0 + c
                    nk = int(out1["gen_lens"][r].item())
                    seq = out1["gen_ids"][r, :nk].tolist()
                    self.assertTrue(
                        _is_token_seq_strict_utf8(seq, pad_id=tok.pad_token_id),
                        f"[{arm_mode}] Row {r} failed strict UTF-8: {seq}",
                    )
                    self.assertNotIn("\ufffd", out1["gen_texts"][r])
                    group_seqs.add(tuple(seq))
                self.assertGreater(
                    len(group_seqs),
                    1,
                    f"[{arm_mode}] K=4 candidates lacked phrasing diversity!",
                )

            # Every wave's locked prefix must also be strict UTF-8 (no mid-char shearing!)
            for tr in out1["round_trace"]:
                for r in range(2 * k):
                    lm = tr["locked_mask"][r]
                    lids = tr["locked_ids"][r][lm].tolist()
                    self.assertTrue(_is_token_seq_strict_utf8(lids, pad_id=tok.pad_token_id))

        # Check strict FwdPasses/Beat ordering: T0 (b=4) < T1 (b=2) < T2 (b=1) < S0 (24)
        ladder.set_arm_mode(None)
        out_s0 = ladder.sample_batch_revisable(
            z_chunk_wht=fx["z_chunk_wht"],
            length_predictor=fx["len_pred"],
            num_rounds=4,
            ode_steps_per_round=6,
            use_true_len=True,
            true_len=torch.tensor([8, 8], dtype=torch.long),
            max_canvas_len=16,
            tokenizer=tok,
            generator=torch.Generator(device="cpu").manual_seed(42),
        )
        self.assertLess(fwd_by_arm[ARM_T0_B4], fwd_by_arm[ARM_T1_B2])
        self.assertLess(fwd_by_arm[ARM_T1_B2], fwd_by_arm[ARM_T2_B1])
        self.assertLess(fwd_by_arm[ARM_T2_B1], float(out_s0["mean_forward_passes_per_beat"]))

    # ------------------------------------------------------------------
    # Test 4: `ZH_Bigram_HitRate` Natural Chinese vs Torn Compound Audit
    # ------------------------------------------------------------------
    def test_4_zh_bigram_hit_rate_natural_vs_torn_compounds(self) -> None:
        train_recs = [
            {
                "prompt_text": "请解释什么是人工智能和深度学习。",
                "think_beats": ["人工智能是计算机科学的重要分支。", "深度学习利用多层神经网络。"],
                "ans_sents": [
                    "人工智能是研究如何让计算机模拟人类智能的技术，",
                    "深度学习通过多层神经网络自动提取数据特征。",
                ],
                "lang": "zh",
            },
            {
                "prompt_text": "今天北京的天气怎么样？",
                "think_beats": ["天气预报显示晴朗温暖。"],
                "ans_sents": ["今天北京天气晴朗，温度适宜外出散步。"],
                "lang": "zh",
            },
        ]
        bg_table = build_zh_train_bigram_table(train_recs)
        self.assertGreater(len(bg_table), 20)
        self.assertIn("人工", bg_table)
        self.assertIn("智能", bg_table)
        self.assertIn("深度", bg_table)
        # Punctuation boundary must NOT create cross-sentence bigram ("术深")
        self.assertNotIn("术深", bg_table)

        natural_zh = "人工智能和深度学习利用多层神经网络自动提取特征。"
        torn_zh = "姓表主址好障哈异"
        nat_score = compute_zh_bigram_hit_rate(natural_zh, bg_table)
        torn_score = compute_zh_bigram_hit_rate(torn_zh, bg_table)

        self.assertGreater(nat_score, 0.80, f"Natural ZH score too low: {nat_score}")
        self.assertEqual(torn_score, 0.0, f"Torn compound score should be 0.0, got {torn_score}")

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
            report = run_pure_mask_block_ladder_probe(args)

            json_path = os.path.join(out_dir, "pure_mask_ladder_report.json")
            md_path = os.path.join(out_dir, "pure_mask_ladder_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            for arm_m in LORA_ADAPTER_ARMS:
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
                ["S0_Frozen098", "T0_PureMask_B4", "T1_PureMask_B2", "T2_PureMask_B1"],
            )

            by_name = {a["arm"]: a for a in loaded["arms"]}
            for arm_entry in loaded["arms"]:
                sa = arm_entry["suite_a_single_beat"]
                cl = arm_entry["val_zh_closed_loop"]
                self.assertGreater(float(sa["val_ce_t0"]), 0.0)
                self.assertGreaterEqual(float(sa["cond_swap_win_rate"]), 0.0)
                self.assertLessEqual(float(sa["cond_swap_win_rate"]), 1.0)
                self.assertGreaterEqual(float(sa["zh_bigram_hit_rate"]), 0.0)
                self.assertLessEqual(float(sa["zh_bigram_hit_rate"]), 1.0)
                self.assertGreater(float(sa["fwd_passes_per_beat"]), 0.0)
                self.assertGreater(float(cl["fwd_passes_per_beat"]), 0.0)
                self.assertAlmostEqual(float(sa["utf8_valid_rate"]), 1.0, places=6)
                self.assertAlmostEqual(float(cl["utf8_valid_rate"]), 1.0, places=6)
                self.assertEqual(len(arm_entry["zh_showcase"]), 3)

            # Verify FwdPasses/Beat ordering: T0 <= T1 <= T2
            t0_fwd = float(by_name["T0_PureMask_B4"]["suite_a_single_beat"]["fwd_passes_per_beat"])
            t1_fwd = float(by_name["T1_PureMask_B2"]["suite_a_single_beat"]["fwd_passes_per_beat"])
            t2_fwd = float(by_name["T2_PureMask_B1"]["suite_a_single_beat"]["fwd_passes_per_beat"])
            self.assertLessEqual(t0_fwd, t1_fwd)
            self.assertLessEqual(t1_fwd, t2_fwd)

            for token in (
                "S0_Frozen098",
                "T0_PureMask_B4",
                "T1_PureMask_B2",
                "T2_PureMask_B1",
                "Val_CE_t0",
                "ZH_Bigram_HitRate",
                "CondSwap_WinRate",
                "TrainBank_VCR",
                "FwdPasses/Beat",
                "zh_direct_qa",
            ):
                self.assertIn(token, md_text)
            _ = report

        # Deterministic Hard Gate unit check (Gate 1 + Gate 2 + Gate 3)
        def _mock_arm(name: str, rt: float, bg: float, swap: float, vcr: float) -> Dict[str, Any]:
            return {
                "arm": name,
                "suite_a_single_beat": {
                    "cond_swap_win_rate": swap,
                    "zh_bigram_hit_rate": bg,
                },
                "val_zh_closed_loop": {
                    "mean_rt_cos": rt,
                    "zh_bigram_hit_rate": bg,
                    "non_stutter": 0.98,
                    "utf8_valid_rate": 1.0,
                    "train_bank_vcr": vcr,
                },
            }

        g_ok = evaluate_pure_mask_ladder_gates(
            [
                _mock_arm("S0_Frozen098", rt=0.770, bg=0.45, swap=0.95, vcr=0.01),
                _mock_arm("T0_PureMask_B4", rt=0.790, bg=0.52, swap=0.94, vcr=0.01),  # bg lift +0.07 < +0.10
                _mock_arm("T1_PureMask_B2", rt=0.810, bg=0.62, swap=0.93, vcr=0.02),  # PASSES all 3
                _mock_arm("T2_PureMask_B1", rt=0.820, bg=0.70, swap=0.85, vcr=0.02),  # fails Gate 2 (<0.90)
            ]
        )
        self.assertEqual(g_ok["decision"], "GO_PURE_MASK_LADDER_VALIDATED")
        self.assertEqual(g_ok["winning_arms"], ["T1_PureMask_B2"])
        self.assertFalse(
            g_ok["per_arm"]["T0_PureMask_B4"]["gate1_compound_tearing_and_fluency"]["pass"]
        )
        self.assertTrue(
            g_ok["per_arm"]["T1_PureMask_B2"]["all_gates_pass"]
        )
        self.assertFalse(
            g_ok["per_arm"]["T2_PureMask_B1"]["gate2_anti_092_obedience"]["pass"]
        )


if __name__ == "__main__":
    unittest.main()
