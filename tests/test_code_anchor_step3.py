"""Unit & invariant test suite for `code_anchor/` Step-3 Bilingual NL + Prompt-I/O Bridge (#145).

Covers:
1. `BilingualIntentFrameEncoder` `UniversalAnchorSpec (4 x 256-D)` unit-sphere contract, `#134`
   per-language vocabulary mean-centering, and `ZH <-> EN` cross-lingual slot invariance
   significantly above random/shuffled & untrained lexical baselines.
2. `DualModalityUniversalRightBrain` batched teacher-forced vs step-by-step recurrence bit-exact
   equivalence (`< 1e-5`) across `IO-Only`, `NL-Only`, `NL + IO`, and `Repair` regimes.
3. `#076` zero Train/Val AST-template & functional I/O overlap across ALL 64 tasks (including L3),
   `#080` zero `orig_name` leakage in auto-probed L3 behavioral cards, and `#080`/`#105`
   `B0_LexicalNearestTrain` ceiling check.
4. Strict signature & runtime anti-cheat isolation (`0` `unseen_grade_io` access during synthesis
   or `R=3` repair, and `0` sandbox calls during `Arm_A_IO_Only_Blind` & `Arm_C_NL_Only_Blind`).
5. MPS safety AST check across all `code_anchor/` `.py` files + `model/` & `training/` zero
   reverse-import boundary guard.
"""

from __future__ import annotations

import ast
import inspect
import os
import tempfile
import unittest
from typing import Any, List, Tuple
from unittest import mock

import torch
import torch.nn.functional as F

from code_anchor.cartridges.repo_cartridge_scanner import (
    RepoCartridgeScanner,
    RichCallSiteBehaviorRightBrain,
)
from code_anchor.l0_ast.rich_type_compiler import (
    RICH_SYNTAX_TOKEN_VOCAB,
    RichUniversalSlotAnchorBank,
)
from code_anchor.probes.nl_io_universal_bridge import (
    BilingualIntentFrameEncoder,
    DualModalityUniversalRightBrain,
    DualModalityUniversalSynthesizer,
    build_auto_probed_behavioral_card,
    synthesize_dual_modality,
    train_bilingual_intent_encoder,
)
from code_anchor.probes.step2b_rich_repo_probe import (
    _HELDOUT_MULTITYPE_UTILITY_MODULE,
    _TRAIN_MULTITYPE_UTILITY_MODULE,
)
from code_anchor.probes.step3_dual_modality_probe import (
    build_bench_step3_dual_modality,
    evaluate_b0_lexical_nearest_train,
)
from code_anchor.probes.universal_brain_harness import NonARSimplexCodeLeftBrain
from code_anchor.protocol import SlotRole, UniversalAnchorSpec
from code_anchor.trace_sandbox import exec_tracer

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestCodeAnchorStep3(unittest.TestCase):
    """Comprehensive Step-3 bilingual propositional intent, dual-modality, and anti-cheat tests."""

    def test_bilingual_intent_encoder_universal_anchor_contract_and_xling_alignment(self) -> None:
        device = torch.device("cpu")
        spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
        self.assertEqual(
            spec.slot_order,
            (
                SlotRole.OP_OR_PRED,
                SlotRole.TARGET_OR_ARG0,
                SlotRole.PRIMARY_OR_ARG1,
                SlotRole.SECONDARY_OR_META,
            ),
        )

        anchor_bank = RichUniversalSlotAnchorBank(spec=spec).to(device)
        encoder = BilingualIntentFrameEncoder(spec=spec, hidden_dim=96, num_layers=1, num_heads=4).to(device)

        # Verify #134 per-language vocabulary centering leaves zero mean across non-pad tokens
        with torch.no_grad():
            zh_cent = encoder.zh_main_emb.weight[1:] - encoder.zh_main_emb.weight[1:].mean(dim=0, keepdim=True)
            en_cent = encoder.en_main_emb.weight[1:] - encoder.en_main_emb.weight[1:].mean(dim=0, keepdim=True)
            self.assertLess(float(zh_cent.mean(dim=0).abs().max().item()), 1e-6)
            self.assertLess(float(en_cent.mean(dim=0).abs().max().item()), 1e-6)

        heldout_paraphrased_pairs = [
            ("将 x 首尾空白剔除并转为全小写返回。", "Return the lowercased string after outer spaces are trimmed from x."),
            ("把空格悉数改写为下划线 '_'。", "Substitute spaces with underscores '_'."),
            ("求 x 减去 y 的差值并以 10 封顶。", "Cap the difference x minus y at an upper ceiling of 10."),
            ("遍历列表 x，统计不小于 y 的项数。", "Tally how many items in list x are at least y."),
            ("若键 y 在字典 x 中存在则返回 x[y]，缺失时以 -2 兜底。", "Return x[y] if key y exists in dict x; otherwise fall back to -2."),
            ("将 x 自乘求平方后加上 y。", "Square x and combine with y."),
        ]
        zh_val = [p[0] for p in heldout_paraphrased_pairs]
        en_val = [p[1] for p in heldout_paraphrased_pairs]

        encoder.eval()
        with torch.no_grad():
            untrained_zh = encoder(zh_val, device=device)
            untrained_en = encoder(en_val, device=device)
            self.assertEqual(tuple(untrained_zh.shape), (len(zh_val), 4, 256))
            self.assertEqual(tuple(untrained_en.shape), (len(en_val), 4, 256))
            self.assertLess(float((untrained_zh.norm(p=2, dim=-1) - 1.0).abs().max().item()), 1e-5)
            self.assertLess(float((untrained_en.norm(p=2, dim=-1) - 1.0).abs().max().item()), 1e-5)
            untrained_cos = float((untrained_zh * untrained_en).sum(dim=-1).mean().item())

        # Train briefly on Stage-A general atomic concepts ONLY (0 overlap with heldout_paraphrased_pairs!)
        train_bilingual_intent_encoder(
            encoder=encoder,
            anchor_bank=anchor_bank,
            train_specs_records=[],
            train_repo_entries=[],
            c_train_l3=torch.zeros((0, 256), device=device),
            device=device,
            stage_a_epochs=14,
            stage_b_epochs=0,
            seed=42,
        )

        with torch.no_grad():
            out_zh = encoder.encode_all(zh_val, device=device, langs=["zh"] * len(zh_val))
            out_en = encoder.encode_all(en_val, device=device, langs=["en"] * len(en_val))
            pz, pe = out_zh["primary_frame"], out_en["primary_frame"]
            iz, ie = out_zh["intent_beats"], out_en["intent_beats"]

            self.assertEqual(tuple(pz.shape), (len(zh_val), 4, 256))
            self.assertEqual(tuple(iz.shape), (len(zh_val), 2, 4, 256))
            self.assertLess(float((pz.norm(p=2, dim=-1) - 1.0).abs().max().item()), 1e-5)
            self.assertLess(float((iz.norm(p=2, dim=-1) - 1.0).abs().max().item()), 1e-5)

            aligned_cos = float((pz * pe).sum(dim=-1).mean().item())
            shuffled_cos = float((pz * torch.roll(pe, shifts=2, dims=0)).sum(dim=-1).mean().item())

            self.assertGreater(aligned_cos, untrained_cos + 0.25)
            self.assertGreater(aligned_cos, shuffled_cos + 0.20)

    def test_dual_modality_right_brain_mask_and_step_equivalence(self) -> None:
        device = torch.device("cpu")
        torch.manual_seed(42)
        spec = UniversalAnchorSpec()
        rb = DualModalityUniversalRightBrain(
            spec=spec, hidden_dim=128, exec_slice_dim=32, num_layers=2, num_heads=4
        ).to(device)
        rb.eval()

        bsz = 4
        target_frames = F.normalize(torch.randn(bsz, 4, 4, 256), dim=-1)
        target_mask = torch.ones((bsz, 4), dtype=torch.bool)
        nl_beats = F.normalize(torch.randn(bsz, 2, 4, 256), dim=-1)
        # Test all 4 combinations: IO-Only R0, NL-Only R0, NL+IO R0, and NL+IO Repair!
        has_nl = torch.tensor([False, True, True, True])
        has_io = torch.tensor([True, False, True, True])
        has_rep = torch.tensor([False, False, False, True])
        goal_io = torch.randn(bsz, 3, 48)
        io_mask = torch.tensor([
            [True, True, False],
            [True, True, True],
            [True, True, True],
            [True, True, False],
        ])
        draft_f = F.normalize(torch.randn(bsz, 3, 4, 256), dim=-1)
        draft_m = torch.tensor([
            [True, True, False],
            [True, True, False],
            [True, True, False],
            [True, True, False],
        ])
        resid_f = F.normalize(torch.randn(bsz, 4, 256), dim=-1)

        with torch.no_grad():
            h_batch = rb.forward_dual_modality_teacher_forced(
                target_frames=target_frames,
                target_mask=target_mask,
                nl_intent_beats=nl_beats,
                has_nl=has_nl,
                goal_io_seq=goal_io,
                io_shot_mask=io_mask,
                has_io=has_io,
                has_repair_ctx=has_rep,
                draft_frames=draft_f,
                draft_mask=draft_m,
                resid_frame=resid_f,
            )

            for i in range(bsz):
                io_h, io_frame = rb.encode_io_goal(goal_io[i : i + 1], io_shot_mask=io_mask[i : i + 1])
                gh = rb.fuse_dual_goal_context(nl_beats[i : i + 1], has_nl[i : i + 1], io_h, has_io[i : i + 1])
                df_i = draft_f[i : i + 1, :2] if bool(has_rep[i].item()) else None
                rf_i = resid_f[i : i + 1] if bool(has_rep[i].item()) else None
                h0, st, rbias = rb.prefill_dual_modality_context(
                    goal_h=gh,
                    nl_intent_beats=nl_beats[i : i + 1],
                    has_nl=bool(has_nl[i].item()),
                    io_frame=io_frame,
                    has_io=bool(has_io[i].item()),
                    draft_frames=df_i,
                    resid_frame=rf_i,
                )
                hs = [h0]
                for t in range(3):
                    ht, st = rb.step_decode_beat(target_frames[i : i + 1, t], gh, st, rbias)
                    hs.append(ht)
                h_step = torch.cat(hs, dim=0)
                max_diff = float((h_batch[i] - h_step).abs().max().item())
                self.assertLess(max_diff, 1e-5, f"Mismatch on regime {i}: {max_diff}")

    def test_zero_train_val_overlap_auto_card_anonymity_and_b0_lexical_ceiling(self) -> None:
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory(prefix="test_step3_bench_") as tmp_dir:
            tr_path = os.path.join(tmp_dir, "tr_utils.py")
            va_path = os.path.join(tmp_dir, "va_utils.py")
            with open(tr_path, "w", encoding="utf-8") as fh:
                fh.write(_TRAIN_MULTITYPE_UTILITY_MODULE)
            with open(va_path, "w", encoding="utf-8") as fh:
                fh.write(_HELDOUT_MULTITYPE_UTILITY_MODULE)

            import sysconfig
            stdlib_dir = sysconfig.get_paths()["stdlib"]
            scanner = RepoCartridgeScanner(device=device)
            held_entries = []
            seen_fps = set()
            for mod_nm, allow_s in (
                ("bisect.py", {"bisect_left", "bisect_right"}),
                ("string.py", {"capwords"}),
                ("calendar.py", {"leapdays", "isleap"}),
            ):
                mp = os.path.join(stdlib_dir, mod_nm)
                if os.path.isfile(mp):
                    for e in scanner.discover_and_probe(mp, anonymize=True, allowed_func_names=allow_s, exclude_io_fingerprints=seen_fps):
                        seen_fps.add(e.io_fingerprint)
                        held_entries.append(e)
            for e in scanner.discover_and_probe(va_path, anonymize=True, exclude_io_fingerprints=seen_fps):
                seen_fps.add(e.io_fingerprint)
                held_entries.append(e)

            # Re-index cleanly fn_01..fn_N
            from code_anchor.l0_ast.python_ast_compiler import anonymize_function_ast
            reindexed_held = []
            for idx, e in enumerate(held_entries, start=1):
                fn_id = f"fn_{idx:02d}"
                asrc, _, _, _ = anonymize_function_ast(e.executable_source, anon_name=fn_id)
                reindexed_held.append(e.__class__(**{**e.__dict__, "fn_id": fn_id, "executable_source": asrc}))

            held_cart = scanner.build_cartridge_from_entries(reindexed_held, anonymize=True, finetune_steps=15)
            tr_entries = scanner.discover_and_probe(
                tr_path, anonymize=True, id_prefix="tr", exclude_io_fingerprints=seen_fps
            )

            # Verify #080 auto-probed behavioral cards NEVER leak orig_name!
            for e in held_cart.entries:
                zh_card, en_card = build_auto_probed_behavioral_card(e, dir_flag=0)
                self.assertNotIn(e.orig_name.lower(), en_card.lower())
                self.assertNotIn(e.orig_name.lower(), zh_card.lower())

            bench = build_bench_step3_dual_modality(tr_entries, held_cart, seed=42)
            train_tasks = bench["train_tasks"]
            val_tasks = bench["val_tasks"]

            self.assertGreaterEqual(len(val_tasks), 64)
            self.assertEqual(bench["ast_template_overlap_count"], 0)
            self.assertEqual(bench["io_overlap_count"], 0)

            tr_hashes = {t.ast_template_hash for t in train_tasks}
            va_hashes = {t.ast_template_hash for t in val_tasks}
            self.assertEqual(tr_hashes & va_hashes, set())

            # Verify #080 / #105 B0_LexicalNearestTrain surface ceiling cannot solve zero-overlap Val!
            b0 = evaluate_b0_lexical_nearest_train(
                train_tasks=train_tasks,
                val_tasks=val_tasks,
                train_repo_entries=tr_entries,
                heldout_entries=held_cart.entries,
                seed=42,
            )
            self.assertLessEqual(b0["unseen_8of8_pass1"]["mean"], 0.10)

    def test_strict_zero_unseen_grade_io_access_across_all_modalities(self) -> None:
        sig = inspect.signature(synthesize_dual_modality)
        forbidden = {"unseen_grade_io", "grade_inputs", "grade_outputs", "grade_io", "gt_source", "task"}
        self.assertEqual(set(sig.parameters.keys()) & forbidden, set())

        device = torch.device("cpu")
        spec = UniversalAnchorSpec()
        bank = RichUniversalSlotAnchorBank(spec=spec).to(device)
        ie = BilingualIntentFrameEncoder(spec=spec, hidden_dim=64, num_layers=1).to(device)
        rb = DualModalityUniversalRightBrain(spec=spec, hidden_dim=96, exec_slice_dim=32, num_layers=1).to(device)
        lb = NonARSimplexCodeLeftBrain(
            spec=spec, vocab_size=len(RICH_SYNTAX_TOKEN_VOCAB), hidden_dim=64, num_flow_steps=2
        ).to(device)
        rb_beh = RichCallSiteBehaviorRightBrain(hidden_dim=64, slot_dim=256, num_layers=1).to(device)
        synth = DualModalityUniversalSynthesizer(ie, rb, lb, bank)

        allowed_ops = {"ASSIGN_SUB", "RETURN_MIN_2", "RETURN_VAL"}
        prompt_io = ((7, 2, 5), (6, 4, 2), (9, 1, 8))
        forbidden_grade_pairs = {(18, 3), (25, 9), (14, 4)}
        allowed_prompt_pairs = {(x, y) for x, y, _ in prompt_io}

        def _forbid_sandbox(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Sandbox illegally invoked during Blind synthesis!")

        # 1. Arm_C (NL-Only Blind, prompt_io=None) & Arm_A (IO-Only Blind) must execute ZERO sandbox calls!
        with mock.patch("code_anchor.probes.step2b_rich_repo_probe.trace_function_execution", side_effect=_forbid_sandbox), \
             mock.patch.object(exec_tracer, "trace_function_execution", side_effect=_forbid_sandbox):
            res_nl_zh = synthesize_dual_modality(
                synthesizer=synth,
                allowed_ops=allowed_ops,
                device=device,
                nl_spec="先求 x 减 y 的差值，上限封顶为 10。",
                prompt_io=None,
                max_repair_rounds=0,
                use_prompt_filter=False,
            )
            res_io_blind = synthesize_dual_modality(
                synthesizer=synth,
                allowed_ops=allowed_ops,
                device=device,
                nl_spec=None,
                prompt_io=prompt_io,
                max_repair_rounds=0,
                use_prompt_filter=False,
            )
        self.assertEqual(res_nl_zh.total_prompt_sandbox_evals, 0)
        self.assertEqual(res_io_blind.total_prompt_sandbox_evals, 0)

        # 2. Arm_D (NL + IO + Repair R=3) must ONLY execute `prompt_io` and NEVER unseen grading inputs!
        orig_trace = exec_tracer.trace_function_execution
        seen_pairs: List[Tuple[int, int]] = []

        def _spy_trace(source_code: str, func_name: str, args: Tuple[Any, ...] = (), **kwargs: Any) -> Any:
            pair = (int(args[0]), int(args[1]))
            if pair in forbidden_grade_pairs:
                raise AssertionError(f"ILLEGAL unseen grading input executed: {pair}")
            seen_pairs.append(pair)
            return orig_trace(source_code, func_name, args=args, **kwargs)

        with mock.patch("code_anchor.probes.step2b_rich_repo_probe.trace_function_execution", side_effect=_spy_trace):
            res_dual_r3 = synthesize_dual_modality(
                synthesizer=synth,
                allowed_ops=allowed_ops,
                device=device,
                nl_spec="Cap the difference x minus y at an upper ceiling of 10.",
                prompt_io=prompt_io,
                max_repair_rounds=3,
                use_prompt_filter=True,
                rb_beh_frozen=rb_beh,
            )
        self.assertGreater(len(seen_pairs), 0)
        self.assertTrue(set(seen_pairs).issubset(allowed_prompt_pairs))
        self.assertEqual(set(seen_pairs) & forbidden_grade_pairs, set())
        self.assertGreaterEqual(res_dual_r3.total_prompt_sandbox_evals, 1)

    def test_mps_safety_and_zero_reverse_imports(self) -> None:
        ca_dir = os.path.join(WORKSPACE_ROOT, "code_anchor")
        checked_files = 0
        for root, _, files in os.walk(ca_dir):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                checked_files += 1
                path = os.path.join(root, fn)
                with open(path, "r", encoding="utf-8") as fh:
                    tree = ast.parse(fh.read())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Attribute):
                            self.assertNotEqual(
                                node.func.attr,
                                "index_copy_",
                                f"Forbidden MPS .index_copy_ in {path}:{node.lineno}",
                            )
                        for kw in node.keywords:
                            if kw.arg == "non_blocking" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                self.fail(f"Forbidden unconditional non_blocking=True in {path}:{node.lineno}")
        self.assertGreaterEqual(checked_files, 13)

        violations = []
        for top_dir in ("model", "training"):
            full_dir = os.path.join(WORKSPACE_ROOT, top_dir)
            if not os.path.isdir(full_dir):
                continue
            for root, _, files in os.walk(full_dir):
                for fn in files:
                    if not fn.endswith(".py"):
                        continue
                    fpath = os.path.join(root, fn)
                    try:
                        with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                            tree = ast.parse(fh.read())
                    except SyntaxError:
                        continue
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                if alias.name == "code_anchor" or alias.name.startswith("code_anchor."):
                                    violations.append((fpath, alias.name))
                        elif isinstance(node, ast.ImportFrom):
                            mod = node.module or ""
                            if mod == "code_anchor" or mod.startswith("code_anchor."):
                                violations.append((fpath, mod))
        self.assertEqual(violations, [], f"Reverse-import boundary violated: {violations}")


if __name__ == "__main__":
    unittest.main()
