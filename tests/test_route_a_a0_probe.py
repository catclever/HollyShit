"""CPU Unit & End-to-End Smoke Tests for Route A Phase A0 Probe (#115):
Coarse-Rank Principal Subspace & Soft Gram-Schmidt Deflation.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe import (
    CoarseIntentRightBrainA0,
    PrincipalSubspaceProjector,
    SoftTurnSpokenSubspaceDeflator,
)
from experiments.phase5_v6_reasoning.route_a_probe.probe_runner import (
    A01_SWEEP_CONFIGS,
    build_swap_indices,
    compute_condition_swap_metrics,
    main as runner_main,
)
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
    DEFAULT_CORPUS,
    DEFAULT_P1_CKPT,
    DEFAULT_P4_CKPT,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5


def _assert_all_finite(obj) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_all_finite(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float encountered: {obj}"


class TestRouteAA0Probe(unittest.TestCase):
    def test_principal_subspace_projector_orthonormality_and_nested_evr(self) -> None:
        torch.manual_seed(115)
        d_z = 128
        # Curved low-rank manifold: top-16 Gaussian coords + smooth nonlinear tail
        n_train, n_val = 320, 80
        latent = torch.randn(n_train + n_val, 16)
        w_lin = torch.randn(16, d_z)
        w_nl = torch.randn(16, d_z) * 0.25
        z_raw = latent @ w_lin + F.silu(latent) @ w_nl + 0.02 * torch.randn(n_train + n_val, d_z)

        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=32)
        whitener.fit(z_raw[:n_train])
        z_wht = whitener.whiten(z_raw)
        z_tr, z_va = z_wht[:n_train], z_wht[n_train:]

        proj = PrincipalSubspaceProjector(d_z=d_z)
        evr = proj.fit(z_tr, ridge_ks=(16, 32), ridge_lambda=1e-2)

        # V^T V == I
        eye = torch.eye(d_z)
        ortho_err = float((proj.V_all.t() @ proj.V_all - eye).abs().max().item())
        self.assertLess(ortho_err, 1e-4)

        # Monotonic EVR ending at 1.0
        evr_vals = [evr[k] for k in sorted(evr.keys())]
        for i in range(1, len(evr_vals)):
            self.assertGreaterEqual(evr_vals[i] + 1e-6, evr_vals[i - 1])
        self.assertAlmostEqual(evr[d_z], 1.0, places=4)

        # Exact reconstruction at full rank k=d_z
        c_full = proj.project(z_va, d_z)
        z_rec_full = proj.lift(c_full, d_z, use_ridge_tail=False)
        self.assertLess(float((z_rec_full - z_va).abs().max().item()), 1e-3)

        # Nonlinear ridge tail reduces held-out reconstruction MSE vs plain truncation
        c16 = proj.project(z_va, 16)
        mse_plain = float(F.mse_loss(proj.lift(c16, 16, use_ridge_tail=False), z_va).item())
        mse_ridge = float(F.mse_loss(proj.lift(c16, 16, use_ridge_tail=True), z_va).item())
        self.assertLess(mse_ridge, mse_plain)

        # truncate_and_lift round-trip via whitener.to_left_brain_pair
        z_raw_k, z_wht_k, u_k = proj.truncate_and_lift(z_va, 32, whitener, use_ridge_tail=True)
        self.assertEqual(tuple(z_raw_k.shape), (n_val, d_z))
        self.assertEqual(tuple(z_wht_k.shape), (n_val, d_z))
        self.assertTrue(torch.allclose(u_k.norm(dim=-1), torch.ones(n_val), atol=1e-4))

        # Small-N (< d_z) QR completion preserves orthonormality
        proj_small = PrincipalSubspaceProjector(d_z=d_z)
        proj_small.fit(z_tr[:12], ridge_ks=(16,), ridge_lambda=1e-2)
        ortho_small = float((proj_small.V_all.t() @ proj_small.V_all - eye).abs().max().item())
        self.assertLess(ortho_small, 1e-4)

    def test_soft_deflator_preserves_shared_topic_vs_hard_deflation(self) -> None:
        torch.manual_seed(7)
        bsz, d_z = 4, 128
        defl = SoftTurnSpokenSubspaceDeflator(batch_size=bsz, d_z=d_z, r_max=8, persist_across_sentences=True)

        # Build shared topic axis + sentence-0 detail + sentence-1 detail
        e_topic = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        e_s0 = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        e_s0 = F.normalize(e_s0 - (e_s0 * e_topic).sum(-1, keepdim=True) * e_topic, p=2, dim=-1)
        e_s1 = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        e_s1 = F.normalize(
            e_s1 - (e_s1 * e_topic).sum(-1, keepdim=True) * e_topic - (e_s1 * e_s0).sum(-1, keepdim=True) * e_s0,
            p=2,
            dim=-1,
        )

        u_spoken = F.normalize(0.75 * e_topic + 0.66 * e_s0, p=2, dim=-1)
        u_next = F.normalize(0.75 * e_topic + 0.66 * e_s1, p=2, dim=-1)
        defl.push_spoken(u_spoken)

        # alpha=0 is exact identity
        u_a0, rho0 = defl.soft_deflate(u_next, alpha=0.0)
        self.assertTrue(torch.allclose(u_a0, u_next, atol=1e-5))

        # alpha=1 matches hard deflate()
        u_a1, rho1 = defl.soft_deflate(u_next, alpha=1.0)
        u_hard, rho_hard = defl.deflate(u_next)
        self.assertTrue(torch.allclose(u_a1, u_hard, atol=1e-5))
        self.assertTrue(torch.allclose(rho0, rho_hard, atol=1e-5))
        self.assertTrue(torch.allclose(rho1, rho_hard, atol=1e-5))

        # alpha=0.2 preserves high shared-topic cosine while reducing spoken component
        u_soft, _ = defl.soft_deflate(u_next, alpha=0.2)
        cos_topic_soft = float((u_soft * e_topic).sum(-1).mean().item())
        cos_topic_hard = float((u_hard * e_topic).sum(-1).mean().item())
        cos_spoken_orig = float((u_next * u_spoken).sum(-1).mean().item())
        cos_spoken_soft = float((u_soft * u_spoken).sum(-1).mean().item())
        self.assertGreater(cos_topic_soft, cos_topic_hard + 0.15)
        self.assertLess(cos_spoken_soft, cos_spoken_orig)
        self.assertGreater(cos_spoken_soft, 0.25)

        # Autograd flows cleanly through differentiable alpha and u_target even after subsequent push_spoken
        alpha_param = torch.tensor(0.2, requires_grad=True)
        u_in = u_next.clone().detach().requires_grad_(True)
        u_out, _ = defl.soft_deflate(u_in, alpha_param)
        defl.push_spoken(e_s1)  # Must not mutate autograd-saved Q in place
        loss = (1.0 - (u_out * e_s1).sum(dim=-1)).mean()
        loss.backward()
        self.assertIsNotNone(alpha_param.grad)
        self.assertIsNotNone(u_in.grad)
        self.assertTrue(torch.isfinite(alpha_param.grad).all() and alpha_param.grad.abs().item() > 1e-6)
        self.assertTrue(torch.isfinite(u_in.grad).all() and u_in.grad.norm().item() > 1e-6)

    def test_coarse_right_brain_forward_and_rollout_all_arms(self) -> None:
        torch.manual_seed(29)
        bsz, d_z, tp, ns, nk = 4, 256, 3, 2, 2
        z_raw = torch.randn(96, d_z)
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=64)
        whitener.fit(z_raw)
        z_wht = whitener.whiten(z_raw)

        proj = PrincipalSubspaceProjector(d_z=d_z)
        proj.fit(z_wht, ridge_ks=(64, 128), ridge_lambda=1e-2)

        beat_z_wht = torch.randn(bsz, ns, nk, d_z)
        batch = {
            "prompt_u": F.normalize(torch.randn(bsz, tp, d_z), dim=-1),
            "prompt_role": torch.zeros(bsz, tp, dtype=torch.long),
            "prompt_mask": torch.ones(bsz, tp, dtype=torch.bool),
            "sent_macro_u": F.normalize(torch.randn(bsz, ns, d_z), dim=-1),
            "sent_valid": torch.ones(bsz, ns, dtype=torch.bool),
            "turn_stop_gt": torch.tensor([[0.0, 1.0]] * bsz),
            "beat_u": F.normalize(beat_z_wht, dim=-1),
            "beat_z_wht": beat_z_wht,
            "beat_valid": torch.ones(bsz, ns, nk, dtype=torch.bool),
            "beat_stop_gt": torch.tensor([[[0.0, 1.0], [0.0, 1.0]]] * bsz),
        }

        arms = [
            ("rb_coarse_no_gs_k128", False, 128),
            ("rb_coarse_soft_gs_k128", True, 128),
            ("rb_coarse_soft_gs_k64", True, 64),
        ]
        for arm_name, use_soft_gs, coarse_k in arms:
            model = CoarseIntentRightBrainA0(
                d_z=d_z, d_model=64, num_layers=1, coarse_k=coarse_k, use_soft_gs=use_soft_gs, r_max=8
            )
            loss, info = model.forward_turn_loss(batch, proj, on_policy_prob=0.30)
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for {arm_name}")
            loss.backward()

            if use_soft_gs:
                self.assertIsNotNone(model.alpha_macro_logit.grad, f"Missing alpha grad for {arm_name}")
                self.assertGreater(model.alpha_macro_logit.grad.abs().item(), 0.0)
                self.assertAlmostEqual(info["alpha_macro"], 0.20, delta=0.01)
            else:
                self.assertEqual(info["alpha_macro"], 0.0)

            model.eval()
            roll = model.rollout_turn(
                batch["prompt_u"], batch["prompt_role"], batch["prompt_mask"],
                proj, whitener, max_sentences=2, max_beats_per_sent=2, max_total_beats=4,
            )
            self.assertEqual(len(roll["sentences"]), bsz)
            self.assertGreater(sum(roll["total_beats_used"]), 0)
            for sents in roll["sentences"]:
                for sd in sents:
                    for c_b, u_b in zip(sd["c_beats"], sd["u_beats"]):
                        self.assertEqual(tuple(c_b.shape), (coarse_k,))
                        self.assertEqual(tuple(u_b.shape), (d_z,))
                        self.assertTrue(torch.isfinite(c_b).all() and torch.isfinite(u_b).all())

    def test_condition_swap_metric_helper(self) -> None:
        idx = build_swap_indices(9)
        self.assertEqual(tuple(idx.shape), (9,))
        self.assertTrue((idx != torch.arange(9)).all())

        # Perfect condition following -> 100% win rate, positive delta
        orig = F.normalize(torch.eye(4, 8), dim=-1)
        target = F.normalize(torch.eye(4, 8).roll(shifts=4, dims=1), dim=-1)
        m_win = compute_condition_swap_metrics(target, orig, target)
        self.assertAlmostEqual(m_win["Swap_WinRate_pct"], 100.0, places=2)
        self.assertAlmostEqual(m_win["Swap_Target_RT_cos"], 1.0, places=4)
        self.assertAlmostEqual(m_win["Swap_Orig_RT_cos"], 0.0, places=4)
        self.assertAlmostEqual(m_win["Swap_Delta"], 1.0, places=4)

        # Half follow target, half follow orig -> 50% win rate
        mixed = torch.cat([target[:2], orig[2:]], dim=0)
        m_half = compute_condition_swap_metrics(mixed, orig, target)
        self.assertAlmostEqual(m_half["Swap_WinRate_pct"], 50.0, places=2)
        self.assertAlmostEqual(m_half["Swap_Delta"], 0.0, places=4)

    def test_runner_smoke_cpu(self) -> None:
        if not (Path(DEFAULT_CORPUS).exists() and Path(DEFAULT_P1_CKPT).exists() and Path(DEFAULT_P4_CKPT).exists()):
            self.skipTest("Staged corpus or frozen checkpoints not present in workspace.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            report = runner_main(["--device", "cpu", "--smoke", "--out_dir", tmp_dir])
            out_partial = Path(tmp_dir) / "a0_1_partial.json"
            out_json = Path(tmp_dir) / "route_a_a0_report.json"
            out_md = Path(tmp_dir) / "route_a_a0_report.md"
            self.assertTrue(out_partial.exists() and out_json.exists() and out_md.exists())

            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            _assert_all_finite(parsed)

            for cfg_name, _, _ in A01_SWEEP_CONFIGS:
                self.assertIn(cfg_name, parsed["a0_1"]["sweep"])
                row = parsed["a0_1"]["sweep"][cfg_name]
                for key in ("EVR", "raw_cos", "wht_cos", "CharAcc", "BigramF1", "RT_cos", "Val_Sem_R1", "Swap_WinRate_pct"):
                    self.assertIn(key, row)

            self.assertIn("gt_cross_sent_macro_cos", parsed["a0_2"])
            for arm_name in ("rb_coarse_no_gs_k128", "rb_coarse_soft_gs_k128", "rb_coarse_soft_gs_k64"):
                self.assertIn(arm_name, parsed["a0_2"]["arms"])
                m = parsed["a0_2"]["arms"][arm_name]["metrics"]
                for key in (
                    "alpha_macro", "Subspace_Cos@32", "Subspace_Cos@64", "Subspace_NN_Cos@k",
                    "Lifted_Full_WhtCos", "Lifted_Full_RawCos", "CopyPrevTrap_pct",
                    "Period2OscTrap_pct", "CrossSentRepeatTrap_pct", "CrossSentMacroCos",
                    "SameDocProgAUC", "ConfoundedIntraDocR1", "beat_stop_F1", "turn_stop_F1",
                ):
                    self.assertIn(key, m)
                self.assertGreater(len(parsed["a0_2"]["arms"][arm_name]["showcase"]), 0)

            self.assertIsNone(parsed["a0_2"]["arms"]["rb_coarse_soft_gs_k64"]["metrics"]["Subspace_Cos@128"])
            self.assertIsNotNone(parsed["a0_2"]["arms"]["rb_coarse_soft_gs_k128"]["metrics"]["Subspace_Cos@128"])
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Part A0-1", md_text)
            self.assertIn("Part A0-2", md_text)
            self.assertIn("Closed-Loop Showcase", md_text)


if __name__ == "__main__":
    unittest.main()
