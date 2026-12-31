"""CPU-only unit & synthetic end-to-end smoke tests for Corpus Callosum v0 (Task #135).

Verifies:
  1. `u_prev` physical isolation: `_CallosumVelocityField.forward`, `predict_mode_priors`, and
     `CallosumCandidateScorer.forward` have ZERO `u_prev` arguments; `u_prev.grad` through
     `vel_net`, mode anchors, and `compute_loss` is strictly `None`; Arm 1 (`full_u_indep4`)
     outputs are invariant to `u_prev`.
  2. Bounded soft carry-over (`0 < alpha_t < 0.65`, `0 < beta_t < 0.65`), beat-0 (`u_prev=0`
     / `None`) safety, exact polar innovation reconstruction
     `Normalize(b_t + rho_gt * hat_delta_gt) == u_gt` (`< 1e-5`), and spherical jitter cosine.
  3. `K=4` independent mode anchors (no shared `mu_u`), EMA load-balance updates, finite
     gradients across Arm 1 & Arm 2 `compute_loss`, drop-in `sample()` shapes & unit-sphere
     norms (`||u|| == 1.0`, `pre_proj_wht_rms == 1.0`), checkpoint round-trip, and
     exception-safe `attach_callosum_to_planner_ctx`.
  4. `#131` MPS-safety AST check banning `.index_copy_`, unconditional `non_blocking=True`,
     and raw `nn.LayerNorm` in both new `.py` files.
  5. End-to-end `--synthetic_tiny` 3-arm pipeline smoke test (`cache -> train Arm 1 & 2 ->
     eval Arm 0/1/2 -> closed-loop rollout -> callosum_v0_report.{md,json}`).
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
import sys
import tempfile
from typing import Any, List
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import model.corpus_callosum_v1_task_135 as cc_mod
except ModuleNotFoundError:
    import model.corpus_callosum_v1 as cc_mod

try:
    import experiments.phase5_v6_reasoning.corpus_callosum_v0_probe_task_135 as cc_probe
except ModuleNotFoundError:
    import experiments.phase5_v6_reasoning.corpus_callosum_v0_probe as cc_probe

from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5


def _make_fitted_whitener(d_z: int = 64, principal_rank: int = 16) -> PureZGodWhitenerV5:
    torch.manual_seed(13500)
    w = PureZGodWhitenerV5(d_z=d_z, principal_rank=principal_rank)
    z_train = math.sqrt(float(d_z)) * F.normalize(torch.randn(128, d_z), p=2, dim=-1)
    w.fit(z_train)
    return w


class TestCorpusCallosumV0(unittest.TestCase):
    def _assert_all_finite(self, obj: Any, path: str = "root") -> None:
        if isinstance(obj, float):
            self.assertTrue(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_all_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                self._assert_all_finite(v, f"{path}[{i}]")

    # ------------------------------------------------------------------
    # Test 1: u_prev Physical Isolation
    # ------------------------------------------------------------------
    def test_1_u_prev_physical_isolation(self) -> None:
        # 1a. Signatures must physically omit `u_prev`
        vel_sig = inspect.signature(cc_mod._CallosumVelocityField.forward)
        self.assertNotIn("u_prev", vel_sig.parameters)
        self.assertFalse(hasattr(cc_mod._CallosumVelocityField(d_z=64, cond_dim=32, hidden_dim=32, num_layers=1), "prev_in"))

        prior_sig = inspect.signature(cc_mod.CorpusCallosumReadoutV1.predict_mode_priors)
        self.assertNotIn("u_prev", prior_sig.parameters)

        unroll_sig = inspect.signature(cc_mod.CorpusCallosumReadoutV1._unroll_k_geodesic)
        self.assertNotIn("u_prev", unroll_sig.parameters)

        scorer_sig = inspect.signature(cc_mod.CallosumCandidateScorer.forward)
        self.assertNotIn("u_prev", scorer_sig.parameters)

        # 1b. Autograd verification: u_prev.grad is strictly None through anchors, vel_net, and compute_loss
        torch.manual_seed(13501)
        d_z, cond_dim, rank = 64, 32, 16
        whitener = _make_fitted_whitener(d_z=d_z, principal_rank=rank)
        bsz = 8
        cond = torch.randn(bsz, cond_dim)
        u_macro = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_gt = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)

        for mode in ("full_u_indep4", "delta_innovation"):
            head = cc_mod.CorpusCallosumReadoutV1(
                mode=mode,
                d_z=d_z,
                cond_dim=cond_dim,
                hidden_dim=32,
                principal_rank=rank,
                num_modes=4,
                num_layers=2,
                train_ode_steps=2,
            )
            u_prev = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1).detach().requires_grad_(True)
            loss, _ = head.compute_loss(
                z1_wht=u_gt,
                cond=cond,
                whitener=whitener,
                u_prev=u_prev,
                u_macro=u_macro,
                u_ctx=u_macro,
            )
            loss.backward()
            self.assertIsNone(
                u_prev.grad,
                f"Expected u_prev.grad to be None in mode={mode}, got norm={u_prev.grad.norm() if u_prev.grad is not None else 0}",
            )

        # 1c. Arm 1 (`full_u_indep4`) sample() must be bit-for-bit invariant to u_prev
        arm1 = cc_mod.CorpusCallosumReadoutV1(
            mode="full_u_indep4",
            d_z=d_z,
            cond_dim=cond_dim,
            hidden_dim=32,
            principal_rank=rank,
            num_modes=4,
            num_layers=2,
        ).eval()
        u_prev_a = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_prev_b = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        gen_a = torch.Generator(device="cpu").manual_seed(999)
        gen_b = torch.Generator(device="cpu").manual_seed(999)
        out_a = arm1.sample(cond, whitener, u_prev=u_prev_a, u_macro=u_macro, steps=4, generator=gen_a)
        out_b = arm1.sample(cond, whitener, u_prev=u_prev_b, u_macro=u_macro, steps=4, generator=gen_b)
        self.assertLess((out_a["u_pred"] - out_b["u_pred"]).abs().max().item(), 1e-6)
        self.assertLess((out_a["u_bk"] - out_b["u_bk"]).abs().max().item(), 1e-6)

    # ------------------------------------------------------------------
    # Test 2: Bounded Soft Carry-Over, Beat-0 Safety & Exact Polar Reconstruction
    # ------------------------------------------------------------------
    def test_2_soft_carryover_and_exact_polar_reconstruction(self) -> None:
        torch.manual_seed(13502)
        d_z, cond_dim, rank = 64, 32, 16
        bsz = 16
        head = cc_mod.CorpusCallosumReadoutV1(
            mode="delta_innovation",
            d_z=d_z,
            cond_dim=cond_dim,
            hidden_dim=32,
            principal_rank=rank,
            num_modes=4,
            num_layers=1,
            alpha_max=0.65,
            beta_max=0.65,
        ).eval()

        cond = torch.randn(bsz, cond_dim) * 3.0
        u_prev = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_macro = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_gt = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)

        # 2a. Strict bounds: 0 < alpha_t < 0.65 and 0 < beta_t < 0.65
        bg = head.compute_soft_carryover(cond, u_prev=u_prev, u_macro=u_macro)
        self.assertTrue(bool((bg["alpha_t"] > 0.0).all().item()))
        self.assertTrue(bool((bg["alpha_t"] < 0.65).all().item()))
        self.assertTrue(bool((bg["beta_t"] > 0.0).all().item()))
        self.assertTrue(bool((bg["beta_t"] < 0.65).all().item()))

        # 2b. Beat-0 safety: u_prev=None and u_prev=zeros both yield alpha_eff == 0 and b_t == beta_t * c_ctx
        bg_none = head.compute_soft_carryover(cond, u_prev=None, u_macro=u_macro)
        bg_zero = head.compute_soft_carryover(cond, u_prev=torch.zeros_like(u_prev), u_macro=u_macro)
        self.assertEqual(float(bg_none["alpha_eff"].abs().max().item()), 0.0)
        self.assertEqual(float(bg_zero["alpha_eff"].abs().max().item()), 0.0)
        self.assertLess((bg_none["b_t"] - bg_none["beta_t"] * bg_none["c_ctx"]).abs().max().item(), 1e-6)
        self.assertLess((bg_none["b_t"] - bg_zero["b_t"]).abs().max().item(), 1e-6)
        self.assertTrue(bool(torch.isfinite(bg_zero["b_t"]).all().item()))

        # 2c. Exact polar innovation reconstruction: Normalize(b_t + rho_gt * hat_delta_gt) == u_gt (< 1e-5)
        hat_delta_gt, rho_gt, _ = head.decompose_innovation_target(u_gt, bg["b_t"])
        u_recon = head.synthesize_from_innovation(bg["b_t"], hat_delta_gt, rho_gt)
        recon_err = float((u_recon - u_gt).abs().max().item())
        self.assertLess(recon_err, 1e-5, f"Polar reconstruction error too large: {recon_err}")

        # 2d. Spherical write-back jitter exact cosine test
        u_prev_mix = u_prev.clone()
        u_prev_mix[0].zero_()  # Beat-0 row must remain zero
        u_jit = cc_mod.apply_spherical_prev_jitter(
            u_prev_mix, jitter_cos=0.80, jitter_prob=1.0, generator=torch.Generator().manual_seed(7)
        )
        assert u_jit is not None
        self.assertEqual(float(u_jit[0].abs().max().item()), 0.0)
        cos_jit = (u_jit[1:] * u_prev_mix[1:]).sum(dim=-1)
        self.assertLess((cos_jit - 0.80).abs().max().item(), 1e-4)

    # ------------------------------------------------------------------
    # Test 3: K=4 Independent Mode Anchors, EMA Balance, Gradients & Norms
    # ------------------------------------------------------------------
    def test_3_independent_anchors_ema_grads_and_norms(self) -> None:
        torch.manual_seed(13503)
        d_z, cond_dim, rank = 64, 32, 16
        whitener = _make_fitted_whitener(d_z=d_z, principal_rank=rank)
        bsz = 12
        cond = torch.randn(bsz, cond_dim)
        u_prev = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_macro = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_gt = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)

        for mode in ("full_u_indep4", "delta_innovation"):
            head = cc_mod.CorpusCallosumReadoutV1(
                mode=mode,
                d_z=d_z,
                cond_dim=cond_dim,
                hidden_dim=32,
                principal_rank=rank,
                num_modes=4,
                num_layers=2,
                train_ode_steps=2,
            )
            # No shared regressed mu_u head
            self.assertFalse(hasattr(head, "direct_mu_head"))
            self.assertFalse(hasattr(head, "tangent_dir_head"))

            priors = head.predict_mode_priors(cond, u_macro=u_macro)
            self.assertEqual(tuple(priors["mu_k"].shape), (bsz, 4, d_z))
            self.assertEqual(tuple(priors["sigma_128_k"].shape), (bsz, 4, rank))
            self.assertEqual(tuple(priors["rho_k"].shape), (bsz, 4, 1))
            # Independent anchors start separated (not collapsed)
            sim_init = torch.bmm(priors["mu_k"], priors["mu_k"].transpose(1, 2))
            tri = torch.triu(torch.ones((4, 4), dtype=torch.bool), diagonal=1)
            self.assertLess(float(sim_init[:, tri].mean().item()), 0.50)

            # EMA load balance updates during train() and stays constant during eval()
            ema_before = head.branch_load_ema.clone()
            head.train()
            loss, metrics = head.compute_loss(
                z1_wht=u_gt,
                cond=cond,
                whitener=whitener,
                u_prev=u_prev,
                u_macro=u_macro,
                u_ctx=u_macro,
                prev_jitter_cos=(0.80 if mode == "delta_innovation" else None),
                prev_jitter_prob=(0.50 if mode == "delta_innovation" else 0.0),
            )
            self.assertTrue(bool(torch.isfinite(loss).item()))
            self._assert_all_finite(metrics, path=f"{mode}.metrics")
            loss.backward()

            # Verify every trainable parameter receives finite gradients and at least core modules have non-zero grad
            nonzero_params = 0
            for pname, p in head.named_parameters():
                if p.requires_grad and p.grad is not None:
                    self.assertTrue(
                        bool(torch.isfinite(p.grad).all().item()),
                        f"Non-finite gradient in {mode}.{pname}",
                    )
                    if float(p.grad.abs().max().item()) > 0.0:
                        nonzero_params += 1
            self.assertGreater(nonzero_params, 10)

            ema_after_train = head.branch_load_ema.clone()
            self.assertAlmostEqual(float(ema_after_train.sum().item()), 1.0, places=5)
            # In eval mode, EMA must NOT mutate
            head.eval()
            with torch.no_grad():
                head.compute_loss(u_gt, cond, whitener, u_prev=u_prev, u_macro=u_macro)
            self.assertLess((head.branch_load_ema - ema_after_train).abs().max().item(), 1e-7)
            _ = ema_before

            # Drop-in sample() shapes, unit-sphere norms, and pre_proj_wht_rms == 1.0
            out = head.sample(cond, whitener, u_prev=u_prev, u_macro=u_macro, steps=4)
            self.assertEqual(tuple(out["u_pred"].shape), (bsz, d_z))
            self.assertEqual(tuple(out["z_raw_sphere"].shape), (bsz, d_z))
            self.assertEqual(tuple(out["z_wht_exact"].shape), (bsz, d_z))
            self.assertEqual(tuple(out["candidates_u_wht"].shape), (bsz, 4, d_z))
            self.assertEqual(tuple(out["energy_scores"].shape), (bsz, 4))
            self.assertLess((out["u_pred"].norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
            self.assertLess((out["candidates_u_wht"].norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
            self.assertLess((out["pre_proj_wht_rms"] - 1.0).abs().max().item(), 1e-4)

            # Checkpoint round-trip
            with tempfile.TemporaryDirectory() as tmpd:
                ckpt_p = os.path.join(tmpd, f"{mode}.pt")
                head.save_checkpoint(ckpt_p)
                reloaded = cc_mod.CorpusCallosumReadoutV1.load_checkpoint(ckpt_p, device="cpu").eval()
                out_r = reloaded.sample(cond, whitener, u_prev=u_prev, u_macro=u_macro, steps=4, deterministic=True)
                out_o = head.sample(cond, whitener, u_prev=u_prev, u_macro=u_macro, steps=4, deterministic=True)
                self.assertLess((out_r["u_pred"] - out_o["u_pred"]).abs().max().item(), 1e-6)

        # Exception-safe attach_callosum_to_planner_ctx check
        from training.core.char_tokenizer import CharTokenizer

        syn = cc_probe._build_synthetic_tiny_env(CharTokenizer(), torch.device("cpu"), seed=42)
        planner = syn["planner"]
        orig_mic = planner.micro_flow_head
        orig_mac = planner.macro_flow_head
        orig_thr = float(planner.copy_snap_threshold)
        dummy_head = cc_mod.CorpusCallosumReadoutV1(
            mode="delta_innovation",
            d_z=planner.d_z,
            cond_dim=planner.cond_dim,
            hidden_dim=planner.cond_dim,
            principal_rank=planner.principal_rank,
            num_modes=planner.num_modes,
            num_layers=1,
        ).eval()

        with self.assertRaises(RuntimeError):
            with cc_mod.attach_callosum_to_planner_ctx(
                planner, micro_callosum=dummy_head, macro_callosum=dummy_head, disable_pointer=True
            ):
                self.assertIs(planner.micro_flow_head, dummy_head)
                self.assertIs(planner.macro_flow_head, dummy_head)
                self.assertGreaterEqual(planner.copy_snap_threshold, 1.01)
                raise RuntimeError("forced test exception")

        self.assertIs(planner.micro_flow_head, orig_mic)
        self.assertIs(planner.macro_flow_head, orig_mac)
        self.assertAlmostEqual(float(planner.copy_snap_threshold), orig_thr, places=6)
        self.assertEqual(len(planner.prompt_pointer_head._forward_hooks), 0)

    # ------------------------------------------------------------------
    # Test 4: #131 PyTorch MPS Safety AST Audit
    # ------------------------------------------------------------------
    def test_4_mps_safety_ast_audit(self) -> None:
        files_to_audit: List[str] = [
            os.path.abspath(cc_mod.__file__),
            os.path.abspath(cc_probe.__file__),
        ]
        for fpath in files_to_audit:
            with open(fpath, "r", encoding="utf-8") as f:
                src = f.read()
            tree = ast.parse(src, filename=fpath)
            for node in ast.walk(tree):
                # Ban `.index_copy_` anywhere
                if isinstance(node, ast.Attribute) and node.attr == "index_copy_":
                    self.fail(f"MPS-unsafe `.index_copy_` found in {fpath}:{node.lineno}")
                # Ban unconditional `non_blocking=True` literal
                if isinstance(node, ast.keyword) and node.arg == "non_blocking":
                    if isinstance(node.value, ast.Constant) and node.value.value is True:
                        self.fail(
                            f"MPS-unsafe unconditional `non_blocking=True` found in {fpath}:{node.lineno}"
                        )
                # Ban raw `nn.LayerNorm` (must use `MPSafeLayerNorm`)
                if isinstance(node, ast.Attribute) and node.attr == "LayerNorm":
                    self.fail(f"Raw `nn.LayerNorm` found in {fpath}:{node.lineno}; use MPSafeLayerNorm")

    # ------------------------------------------------------------------
    # Test 5: End-to-End `--synthetic_tiny` 3-Arm Pipeline Smoke Test
    # ------------------------------------------------------------------
    def test_5_end_to_end_synthetic_tiny_three_arm_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            cache_dir = os.path.join(tmpd, "cache")
            out_dir = os.path.join(tmpd, "results")
            ckpt_dir = os.path.join(tmpd, "ckpts")

            report = cc_probe.main(
                [
                    "--synthetic_tiny",
                    "--steps",
                    "4",
                    "--batch_size",
                    "8",
                    "--lr",
                    "1e-3",
                    "--n_val_turns",
                    "4",
                    "--n_cl_prompts",
                    "4",
                    "--flow_steps",
                    "2",
                    "--seed",
                    "42",
                    "--cache_dir",
                    cache_dir,
                    "--out_dir",
                    out_dir,
                    "--ckpt_out_dir",
                    ckpt_dir,
                ]
            )

            # Verify artifacts exist
            cache_file = os.path.join(cache_dir, "callosum_v0_states_cache.pt")
            json_file = os.path.join(out_dir, "callosum_v0_report.json")
            md_file = os.path.join(out_dir, "callosum_v0_report.md")
            self.assertTrue(os.path.isfile(cache_file))
            self.assertTrue(os.path.isfile(json_file))
            self.assertTrue(os.path.isfile(md_file))

            for arm_name in ("callosum_full_u_indep4", "callosum_delta_v0"):
                self.assertTrue(os.path.isfile(os.path.join(ckpt_dir, f"{arm_name}_micro.pt")))
                self.assertTrue(os.path.isfile(os.path.join(ckpt_dir, f"{arm_name}_macro.pt")))

            # Verify JSON structure & finite values across all 3 arms
            with open(json_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self._assert_all_finite(loaded, path="callosum_v0_report")
            self.assertEqual(len(loaded["arms"]), 3)
            self.assertEqual(
                [a["arm"] for a in loaded["arms"]],
                ["legacy_v63_no_ptr", "callosum_full_u_indep4", "callosum_delta_v0"],
            )
            for arm in loaded["arms"]:
                for lvl in ("val_micro", "val_macro"):
                    m = arm[lvl]
                    for key in (
                        "top1_wht_cos",
                        "oracle_best4_wht_cos",
                        "copy_prev_trap",
                        "pair_cos_mean",
                        "gt_par_E",
                        "pred_par_E",
                        "orth_dir_cos_top1",
                        "orth_dir_cos_oracle",
                        "oracle_acc",
                        "branch_load_entropy",
                        "mean_alpha",
                        "mean_beta",
                        "mean_rho",
                    ):
                        self.assertIn(key, m, f"Missing {key} in {arm['arm']}.{lvl}")
                cl = arm["val_closed_loop"]
                for key in (
                    "mean_rt_cos",
                    "val_closed_loop_sem_r1",
                    "entity_recall",
                    "non_stutter",
                    "copy_prev_trap_cl",
                ):
                    self.assertIn(key, cl, f"Missing {key} in {arm['arm']}.val_closed_loop")
                self.assertGreater(len(arm["showcase"]), 0)

            self.assertIn("callosum_full_u_indep4", loaded["acceptance_gates"])
            self.assertIn("callosum_delta_v0", loaded["acceptance_gates"])

            with open(md_file, "r", encoding="utf-8") as f:
                md_text = f.read()
            self.assertIn("legacy_v63_no_ptr", md_text)
            self.assertIn("callosum_full_u_indep4", md_text)
            self.assertIn("callosum_delta_v0", md_text)
            self.assertIn("Acceptance Gates Evaluation", md_text)
            _ = report


if __name__ == "__main__":
    unittest.main()
