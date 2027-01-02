#!/usr/bin/env python3
"""CPU Unit Tests for Fine-Span Bi-DeltaNet + Multi-Span Compositional Readout Probe (Task #157)."""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from model import fine_span_compositional_readout_v1_task_157 as fs_mod
except ImportError:
    from model import fine_span_compositional_readout_v1 as fs_mod

try:
    from experiments.phase5_v6_reasoning import (
        v63_fine_span_compositional_probe_task_157 as probe157,
    )
except ImportError:
    from experiments.phase5_v6_reasoning import (
        v63_fine_span_compositional_probe as probe157,
    )

from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
)
from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
    _max_base_param_abs_diff,
    _snapshot_base_params_cpu,
)
from experiments.phase5_v6_reasoning.v63_unfrozen_3beat_self_rollout_probe import (
    compute_whitener_max_abs_diff,
    snapshot_whitener_buffers,
)
from model.pure_mask_block_ladder_lora_v1 import (
    ARM_T2_B1,
    PureMaskBlockLadderBrocaV1,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import set_seed


def _ast_mps_safety_violations(src_path: str) -> list[str]:
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=src_path)

    violations: list[str] = []
    base_fn = os.path.basename(src_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "float64":
            violations.append(f"{base_fn}:L{node.lineno}: forbidden torch.float64 reference")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "double":
                violations.append(f"{base_fn}:L{node.lineno}: forbidden .double() call")
            if attr == "index_copy_":
                violations.append(f"{base_fn}:L{node.lineno}: forbidden .index_copy_() call")
            if attr == "to":
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                if "device" in kw_names and "dtype" in kw_names:
                    violations.append(
                        f"{base_fn}:L{node.lineno}: forbidden coupled .to(device=..., dtype=...)"
                    )
            for kw in node.keywords:
                if kw.arg == "non_blocking":
                    if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        violations.append(
                            f"{base_fn}:L{node.lineno}: forbidden unconditional non_blocking=True"
                        )
    return violations


class TestV63FineSpanCompositionalProbe157(unittest.TestCase):
    def test_1_fine_span_splitter_on_orion_spring_and_math(self) -> None:
        """Verify fine-span segmentation on Orion, val_198 spring, and Mrs. Yang math + greedy oracle."""
        # 1. Orion -> Lyra multi-hop prompt
        orion_spans, orion_roles = fs_mod.split_prompt_into_fine_spans(
            probe157.ORION_CANONICAL_PROMPT, max_span_chars=10, max_fine_spans=32
        )
        for sp in orion_spans:
            self.assertLessEqual(len(sp), 10, msg=f"Orion span exceeded 10 chars: {sp!r}")
        for expected_brick in (
            "节点Orion",
            "网关Lyra",
            "状态为降级",
            "节点Draco",
            "缓存Vega",
            "状态为正常",
        ):
            self.assertIn(expected_brick, orion_spans)

        # Greedy oracle multi-span matcher on Orion target beat
        ora_orion = fs_mod.compute_greedy_oracle_multispan_targets(
            fine_spans=orion_spans,
            span_roles=orion_roles,
            target_beat_text="因此节点Orion最终处于降级状态",
            k_pick=3,
            null_index=len(orion_spans),
        )
        self.assertEqual(ora_orion["picked_spans"], ["节点Orion", "状态为降级"])
        self.assertEqual(ora_orion["target_indices"][2], len(orion_spans))
        self.assertGreater(ora_orion["needs_glue"], 0.5)

        # 2. val_198 spring sentence-splitting prompt (both prefixed & raw quoted clause)
        for spring_prompt in (
            probe157.SPRING_VAL198_FALLBACK_PROMPT,
            "美好的春天，温暖的阳光照耀着大地，小草从地里钻出来，迎接这个美好的季节。",
        ):
            sp_spans, sp_roles = fs_mod.split_prompt_into_fine_spans(
                spring_prompt, max_span_chars=10, max_fine_spans=32
            )
            for sp in sp_spans:
                self.assertLessEqual(len(sp), 12, msg=f"Spring span exceeded 12 chars: {sp!r}")
            for clause in (
                "美好的春天",
                "温暖的阳光照耀着大地",
                "小草从地里钻出来",
                "迎接这个美好的季节",
            ):
                self.assertIn(clause, sp_spans)

            ora_grass = fs_mod.compute_greedy_oracle_multispan_targets(
                fine_spans=sp_spans,
                span_roles=sp_roles,
                target_beat_text="小草从地里钻出来",
                k_pick=3,
                null_index=len(sp_spans),
            )
            self.assertEqual(ora_grass["picked_spans"], ["小草从地里钻出来"])
            self.assertEqual(ora_grass["target_indices"][1], len(sp_spans))
            self.assertEqual(ora_grass["target_indices"][2], len(sp_spans))
            self.assertEqual(ora_grass["needs_glue"], 0.0)

        # 3. val_185 Mrs. Yang beanies & 48t pool math numbers stay intact
        beanie_spans, _ = fs_mod.split_prompt_into_fine_spans(
            probe157.BEANIE_VAL185_FALLBACK_PROMPT, max_span_chars=10, max_fine_spans=32
        )
        for sp in beanie_spans:
            self.assertLessEqual(len(sp), 12, msg=f"Math span exceeded 12 chars: {sp!r}")
        joined_beanie = " | ".join(beanie_spans)
        self.assertIn("10顶", joined_beanie)
        self.assertIn("5个孤儿院", joined_beanie)

        pool_spans, _ = fs_mod.split_prompt_into_fine_spans(
            probe157.POOL_48T_PROMPT, max_span_chars=10, max_fine_spans=32
        )
        joined_pool = " | ".join(pool_spans)
        self.assertIn("12吨", joined_pool)
        self.assertIn("4吨", joined_pool)
        self.assertIn("48吨", joined_pool)

    def test_2_bideltanet_directional_sensitivity_and_zero_posemb_lock(self) -> None:
        """Verify ZERO slot pos_emb (#040) and asymmetric directional binding (`Orion->Lyra` != `Lyra->Orion`)."""
        set_seed(42)
        reader = fs_mod.BiDeltaNetFineSpanReader(
            d_z=64,
            d_model=32,
            num_layers=2,
            num_heads=4,
            d_k=8,
            d_v=8,
            num_sweeps=3,
        ).eval()
        comp = fs_mod.MultiSpanCompositionalHeadV1(
            d_model=32, d_z=64, k_pick=3, d_attn=32, num_heads=4
        ).eval()

        for mod_name, mod in (("reader", reader), ("comp_head", comp)):
            for p_name, _ in list(mod.named_parameters()) + list(mod.named_buffers()):
                low_n = p_name.lower()
                self.assertNotIn("pos_emb", low_n, msg=f"#040 violation in {mod_name}: {p_name}")
                self.assertNotIn("position", low_n, msg=f"#040 violation in {mod_name}: {p_name}")

        # Construct unit embeddings for [节点Orion, 连向, 网关Lyra] vs [网关Lyra, 连向, 节点Orion]
        g = torch.Generator(device="cpu")
        g.manual_seed(157)
        u_orion = F.normalize(torch.randn((1, 64), generator=g), p=2, dim=-1)
        u_edge = F.normalize(torch.randn((1, 64), generator=g), p=2, dim=-1)
        u_lyra = F.normalize(torch.randn((1, 64), generator=g), p=2, dim=-1)

        seq_ab = torch.stack([u_orion, u_edge, u_lyra], dim=1)  # Orion -> 连向 -> Lyra
        seq_ba = torch.stack([u_lyra, u_edge, u_orion], dim=1)  # Lyra -> 连向 -> Orion
        roles = torch.zeros((1, 3), dtype=torch.long)
        mask = torch.ones((1, 3), dtype=torch.bool)

        out_ab = reader(seq_ab, roles, mask)
        out_ba = reader(seq_ba, roles, mask)

        # Even comparing the EXACT SAME entity `节点Orion` (slot 0 in AB vs slot 2 in BA),
        # `h_span` must differ because Orion is upstream source in AB vs downstream target in BA!
        h_orion_as_src = out_ab["h_span"][:, 0, :]
        h_orion_as_dst = out_ba["h_span"][:, 2, :]
        h_lyra_as_dst = out_ab["h_span"][:, 2, :]
        h_lyra_as_src = out_ba["h_span"][:, 0, :]

        self.assertGreater(float((h_orion_as_src - h_orion_as_dst).abs().max().item()), 1e-3)
        self.assertGreater(float((h_lyra_as_dst - h_lyra_as_src).abs().max().item()), 1e-3)
        self.assertGreater(
            float((out_ab["h_bi_ctx"] - out_ba["h_bi_ctx"]).abs().max().item()), 1e-3
        )

        # Verify #039 guard rejects self_generated spans
        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=torch.device("cpu"), seed=42)
        with self.assertRaises(ValueError):
            fs_mod.build_fine_span_token_pool(
                prompt_texts=["测试"],
                encoder=syn["encoder"],
                tokenizer=tokenizer,
                whitener=syn["planner"].whitener,
                device=torch.device("cpu"),
                source_tag="self_generated",
            )

    def test_3_multispan_composer_st_jacobian_and_targeted_a_ids(self) -> None:
        """Verify sphere-normalized ST gradients (#040), <NULL> dropout, and targeted a_ids packing."""
        set_seed(157)
        d_z, d_model, bsz, m_f = 64, 32, 2, 5
        whitener = fs_mod.PureZGodWhitenerV5(d_z=d_z, principal_rank=16)
        q_orth, _ = torch.linalg.qr(torch.randn(d_z, 16))
        whitener.principal_basis.copy_(q_orth)
        whitener.g_mean.zero_()
        whitener.g_std.fill_(1.0)

        reader = fs_mod.BiDeltaNetFineSpanReader(
            d_z=d_z, d_model=d_model, num_layers=2, num_heads=4, d_k=8, d_v=8, num_sweeps=2
        )
        comp = fs_mod.MultiSpanCompositionalHeadV1(
            d_model=d_model, d_z=d_z, k_pick=3, d_attn=32, num_heads=4
        )

        span_z_raw = 32.0 * F.normalize(torch.randn((bsz, m_f, d_z)), p=2, dim=-1)
        span_u = whitener.whiten_unit(span_z_raw.view(-1, d_z)).view(bsz, m_f, d_z)
        span_role = torch.tensor([[0, 0, 0, 0, 1], [0, 0, 0, 1, 1]], dtype=torch.long)
        span_mask = torch.tensor(
            [[True, True, True, True, True], [True, True, True, True, False]], dtype=torch.bool
        )

        h_micro = torch.randn((bsz, d_model), requires_grad=True)
        h_macro = torch.randn((bsz, d_model), requires_grad=True)
        r_prompt = torch.randn((bsz, d_model), requires_grad=True)
        u_gen_base = F.normalize(torch.randn((bsz, d_z)), p=2, dim=-1)
        usage = torch.zeros((bsz, m_f), dtype=torch.float32)

        r_out = reader(span_u, span_role, span_mask)
        c_out = comp(
            h_micro=h_micro,
            h_macro=h_macro,
            r_prompt=r_prompt,
            beat_idx=0,
            u_gen_base=u_gen_base,
            h_span=r_out["h_span"],
            span_u=span_u,
            span_role=span_role,
            span_mask=span_mask,
            span_usage_accum=usage,
            whitener=whitener,
            h_bi_ctx=r_out["h_bi_ctx"],
            u_query_anchor=r_out["u_query_anchor"],
            span_rel_feats=r_out["span_rel_feats"],
            span_z_raw=span_z_raw,
        )

        u_tgt = F.normalize(torch.randn((bsz, d_z)), p=2, dim=-1)
        loss = (1.0 - (c_out["u_comp_unit"] * u_tgt).sum(dim=-1)).mean()
        loss.backward()

        self.assertIsNotNone(h_micro.grad)
        self.assertTrue(bool(torch.isfinite(h_micro.grad).all().item()))
        self.assertGreater(float(h_micro.grad.abs().max().item()), 1e-6)

        comp_q_grads = [
            p.grad.abs().max().item() for p in comp.q_projs.parameters() if p.grad is not None
        ]
        reader_grads = [
            p.grad.abs().max().item() for p in reader.parameters() if p.grad is not None
        ]
        self.assertTrue(len(comp_q_grads) > 0 and max(comp_q_grads) > 1e-7)
        self.assertTrue(len(reader_grads) > 0 and max(reader_grads) > 1e-7)

        # Force all 3 heads to `<NULL>` and verify smooth fallback to `u_gen_base`
        with torch.no_grad():
            comp_null = fs_mod.MultiSpanCompositionalHeadV1(
                d_model=d_model, d_z=d_z, k_pick=3, d_attn=32, num_heads=4
            ).eval()
            comp_null.null_base_logits.fill_(30.0)
            out_null = comp_null(
                h_micro=h_micro.detach(),
                h_macro=h_macro.detach(),
                r_prompt=r_prompt.detach(),
                beat_idx=0,
                u_gen_base=u_gen_base,
                h_span=r_out["h_span"].detach(),
                span_u=span_u,
                span_role=span_role,
                span_mask=span_mask,
                span_usage_accum=usage,
                whitener=whitener,
            )
            self.assertEqual(out_null["picked_span_indices"], [[], []])
            self.assertTrue(torch.allclose(out_null["u_comp_unit"], u_gen_base, atol=1e-4))

        # Verify `pack_selected_spans_for_t2_a_ids` packs ONLY selected non-null span tokens
        span_tokens = torch.randn((2, 4, 3, 16))
        span_ids = torch.tensor(
            [
                [[11, 12, 256], [21, 22, 23], [31, 256, 256], [41, 42, 256]],
                [[51, 52, 256], [61, 62, 256], [71, 72, 256], [81, 82, 256]],
            ],
            dtype=torch.long,
        )
        span_tok_mask = span_ids != 256
        span_valid = torch.tensor([[True, True, True, True], [True, True, True, False]])
        # Row 0 picks spans [2, 0, 2] (duplicate 2 deduplicated -> [31, 11, 12]); Row 1 all <NULL> ([])
        a_tok, a_ids, a_mask = fs_mod.pack_selected_spans_for_t2_a_ids(
            picked_span_indices=[[2, 0, 2], []],
            span_tokens=span_tokens,
            span_ids=span_ids,
            span_tok_mask=span_tok_mask,
            span_valid=span_valid,
            pad_token_id=256,
        )
        self.assertEqual(a_ids[0][a_mask[0]].tolist(), [31, 11, 12])
        self.assertNotIn(21, a_ids[0][a_mask[0]].tolist())
        self.assertNotIn(41, a_ids[0][a_mask[0]].tolist())
        self.assertEqual(int(a_mask[1].long().sum().item()), 0)

    def test_4_strict_entity_disjointness_and_zero_val_leak(self) -> None:
        """Assert 0% overlap between TRAIN_ENTITIES and VAL_ENTITIES and zero prompt/entity leak."""
        self.assertEqual(len(set(probe157.TRAIN_ENTITIES) & set(probe157.VAL_ENTITIES)), 0)
        for unseen_name in ("Orion", "Lyra", "Draco", "Vega", "Zeta", "Kappa", "翠微信息"):
            for tr_e in probe157.TRAIN_ENTITIES:
                self.assertNotIn(unseen_name.lower(), tr_e.lower())

        synth_600 = probe157.generate_train_entity_chains_600(n_total=120, seed=42)
        mh_32 = probe157.build_unseen_val_multihop_32(n_total=32, seed=42)
        val_stub = [{"prompt_text": it["prompt"], "ans_sents": [it["gt_text"]]} for it in mh_32]

        info = probe157.assert_strict_entity_and_prompt_disjointness(
            train_records=synth_600,
            val_records=val_stub,
            train_entities=probe157.TRAIN_ENTITIES,
            val_entities=probe157.VAL_ENTITIES,
        )
        self.assertEqual(info["entity_overlap"], 0)
        self.assertEqual(info["prompt_overlap"], 0)

        # Confirm injecting Orion into train triggers immediate AssertionError
        leaked_train = list(synth_600) + [
            {"prompt_text": "节点Orion状态正常。", "ans_sents": ["正常。"]}
        ]
        with self.assertRaises(AssertionError):
            probe157.assert_strict_entity_and_prompt_disjointness(
                train_records=leaked_train,
                val_records=val_stub,
            )

    def test_5_mps_float64_ast_safety_and_frozen_098_lock(self) -> None:
        """AST safety lock (#131/#139) + zero #098 base & whitener weight drift (#120)."""
        violations = _ast_mps_safety_violations(fs_mod.__file__) + _ast_mps_safety_violations(
            probe157.__file__
        )
        self.assertEqual(
            violations, [], msg="MPS AST safety violations:\n" + "\n".join(violations)
        )

        tokenizer = CharTokenizer()
        syn = _build_synthetic_tiny_env(tokenizer=tokenizer, device=torch.device("cpu"), seed=42)
        ladder_broca = PureMaskBlockLadderBrocaV1(
            base=syn["left_bundle"]["broca"],
            length_predictor=syn["left_bundle"].get("length_predictor"),
            lora_r=4,
            lora_alpha=16.0,
        )
        base_snap = _snapshot_base_params_cpu(ladder_broca)
        ladder_broca.set_arm_mode(ARM_T2_B1)
        ladder_broca.eval()
        left_bundle_t2 = {**syn["left_bundle"], "broca": ladder_broca, "v46_model": None}

        whitener_snap = snapshot_whitener_buffers(syn["planner"])
        fs_planner = fs_mod.FineSpanCompositionalPlannerV1(
            base_planner=syn["planner"],
            reader_layers=1,
            reader_sweeps=2,
            k_pick=3,
            comp_heads=2,
        ).eval()

        roll = fs_planner.rollout_closed_loop_t2(
            prompt_texts=[probe157.ORION_CANONICAL_PROMPT],
            left_brain_bundle=left_bundle_t2,
            encoder=syn["encoder"],
            tokenizer=tokenizer,
            thresholds=syn["thresholds"],
            max_think_beats=1,
            max_ans_sentences=1,
            max_ans_beats_per_sent=2,
            max_ans_total_beats=2,
            k_simplex_candidates=1,
            num_rounds=1,
            ode_steps_per_round=2,
            flow_steps=2,
            seed=42,
        )
        self.assertEqual(len(roll["natural_texts"]), 1)
        self.assertGreaterEqual(len(roll["brick_traces"][0]), 1)
        self.assertEqual(_max_base_param_abs_diff(ladder_broca, base_snap), 0.0)
        self.assertEqual(compute_whitener_max_abs_diff(fs_planner.base_planner, whitener_snap), 0.0)

    def test_6_end_to_end_smoke_pipeline(self) -> None:
        """Run `--smoke` end-to-end and verify JSON + Markdown reports across Suites 1, 2 & 3."""
        with tempfile.TemporaryDirectory() as td:
            parser = probe157.build_arg_parser()
            args = parser.parse_args(
                [
                    "--smoke",
                    "--steps",
                    "2",
                    "--batch_size",
                    "2",
                    "--n_boot",
                    "20",
                    "--out_dir",
                    td,
                ]
            )
            report = probe157.run_probe(args)

            json_path = os.path.join(td, "v63_finespan_report.json")
            md_path = os.path.join(td, "v63_finespan_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as fj:
                rep_disk = json.load(fj)
            with open(md_path, "r", encoding="utf-8") as fm:
                md_text = fm.read()

            self.assertEqual(rep_disk["meta"]["entity_overlap"], 0)
            self.assertEqual(rep_disk["meta"]["prompt_overlap"], 0)
            self.assertEqual(rep_disk["meta"]["frozen_v63_max_abs_diff"], 0.0)
            self.assertEqual(rep_disk["meta"]["left_brain_base_max_abs_diff"], 0.0)
            self.assertEqual(
                rep_disk["training"]["Arm_Coarse_v63_Control"]["whitener_max_abs_diff"], 0.0
            )
            self.assertEqual(
                rep_disk["training"]["Arm_FineSpan_Comp"]["whitener_max_abs_diff"], 0.0
            )
            self.assertGreater(
                rep_disk["training"]["Arm_Coarse_v63_Control"]["weights_max_abs_diff"], 0.0
            )

            # Suite 1, 2, 3 coverage checks
            for aname in probe157.ARM_NAMES_ALL:
                self.assertIn(aname, rep_disk["suite1_t2_text_grounded"]["Sub_EntityExtraction"])
                self.assertIn(aname, rep_disk["suite1_full178_continuity"]["Bucket_Grounded"])
                self.assertIn(aname, rep_disk["suite2_unseen_multihop_32"])

            self.assertEqual(len(rep_disk["suite3_showcases_6"]), 6)
            for sc in rep_disk["suite3_showcases_6"]:
                self.assertGreater(len(sc["fine_spans"]), 1)
                fs_arm = sc["arms"]["Arm_FineSpan_Comp"]
                self.assertGreaterEqual(len(fs_arm["brick_traces"]), 1)

            self.assertIn("Suite 1A", md_text)
            self.assertIn("Suite 2", md_text)
            self.assertIn("Suite 3", md_text)
            self.assertIn("Orion -> Lyra", md_text)
            self.assertIn("春天小草断句", md_text)
            self.assertEqual(report["verdict"]["verdict_code"], rep_disk["verdict"]["verdict_code"])


if __name__ == "__main__":
    unittest.main()
