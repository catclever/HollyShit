"""CPU-only unit & synthetic end-to-end smoke tests for Parametric Manifold Denoiser Probe (#137).

Covers:
  1. `build_completed_orthogonal_basis`: exact orthonormality (`||Q^T Q - I||_max < 1e-5`),
     exact preservation of `V_128` in first `R` columns (`||Q[:, :R] - V_128||_max < 1e-5`),
     sign stability, `R == D` edge case, and deterministic repeatability.
  2. `corrupt_off_manifold_mixture`: unit-norm preservation on $S^{D-1}$, identity at zero
     corruption, monotonic controllable off-manifold cosine drop, and orthogonal tail washout.
  3. `GeodesicCFMRefinerV1` (Arm R1): pure geodesic velocity loss (`#036` white-noise start,
     zero NaN, tangent orthogonality, loss decrease over >=20 steps on a synthetic 2-point
     manifold) and finite non-zero gradient flow `du_refined / du_rough` via `refine_differentiable`.
  4. `ProductSubspaceProjectorV1` (Arm R2): `#040`-compliant pre-normalized Straight-Through
     forward (`z_st == z_hard` in value, unit norm) + backward gradient flow (`u_rough.grad`
     and `codebooks.grad` finite and non-zero), high active prototype entropy on spread data,
     and loss convergence without collapse.
  5. `ParametricRefinerCallosumWrapper`: zero-bank drop-in `sample()` compatibility with
     `CorpusCallosumReadoutV1` (`R0`, `R1`, `R2`), checkpoint round-trip, exception-safe
     `attach_callosum_to_planner_ctx` restoration, and `#131` MPS-safety AST audit.
  6. Full `--synthetic_tiny` end-to-end CPU smoke test verifying `parametric_denoiser_report.{json,md}`
     generation, 3-arm Chinese evaluation, and all 3 Step 1A -> Step 1B gate evaluations.
  7. MPS `float64` single-call `.to(device="cpu", dtype=torch.float64)` regression test (AST audit
     forbidding coupled `(device, dtype)` `.to(...)` / `.double()` calls, runtime `_MockMPSTensor`
     trap test on `build_completed_orthogonal_basis` & `ProductSubspaceProjectorV1`, and partial
     `--reuse_refiner_ckpts` R1-only resume test).
"""

from __future__ import annotations

import ast
import json
import math
import os
import sys
import tempfile
from typing import Any
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import model.callosum_manifold_refiner_v1_task_137 as refiner_mod
    from model.callosum_manifold_refiner_v1_task_137 import (
        GeodesicCFMRefinerV1,
        ParametricRefinerCallosumWrapper,
        ProductSubspaceProjectorV1,
        build_completed_orthogonal_basis,
        corrupt_off_manifold_mixture,
    )
except ModuleNotFoundError:
    import model.callosum_manifold_refiner_v1 as refiner_mod
    from model.callosum_manifold_refiner_v1 import (
        GeodesicCFMRefinerV1,
        ParametricRefinerCallosumWrapper,
        ProductSubspaceProjectorV1,
        build_completed_orthogonal_basis,
        corrupt_off_manifold_mixture,
    )

try:
    import experiments.phase5_v6_reasoning.callosum_parametric_denoiser_probe_task_137 as denoiser_probe
except ModuleNotFoundError:
    import experiments.phase5_v6_reasoning.callosum_parametric_denoiser_probe as denoiser_probe

from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import _build_synthetic_tiny_env
from model.corpus_callosum_v1 import (
    CorpusCallosumReadoutV1,
    attach_callosum_to_planner_ctx,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.core.char_tokenizer import CharTokenizer


def _make_whitener(d_z: int = 64, principal_rank: int = 16) -> PureZGodWhitenerV5:
    torch.manual_seed(13700)
    w = PureZGodWhitenerV5(d_z=d_z, principal_rank=principal_rank)
    z_tr = math.sqrt(float(d_z)) * F.normalize(torch.randn(160, d_z), p=2, dim=-1)
    w.fit(z_tr)
    return w


class _MockMPSTensor(torch.Tensor):
    """Simulates PyTorch MPS tensor rejecting single-call `.to(device='cpu', dtype=torch.float64)`."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> "_MockMPSTensor":
        base = data.as_subclass(torch.Tensor)
        return torch.Tensor._make_subclass(cls, torch.Tensor.detach(base).float())

    def cpu(self, memory_format: Any = torch.preserve_format) -> torch.Tensor:  # type: ignore[override]
        # Moving to CPU first strips the MPS device and returns a plain CPU float32 Tensor
        return torch.Tensor.cpu(self.as_subclass(torch.Tensor), memory_format=memory_format)

    def double(self, memory_format: Any = torch.preserve_format) -> torch.Tensor:  # type: ignore[override]
        _ = memory_format
        raise TypeError(
            "Cannot convert a float64 Tensor to MPS as the MPS framework doesn't support float64."
        )

    def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        has_f64 = (kwargs.get("dtype") == torch.float64) or any(
            a == torch.float64 for a in args
        )
        if has_f64:
            raise TypeError(
                "Cannot convert a float64 Tensor to MPS as the MPS framework doesn't support float64."
            )
        return torch.Tensor.to(self.as_subclass(torch.Tensor), *args, **kwargs)


class TestCallosumParametricDenoiser137(unittest.TestCase):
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
    # Test 1: build_completed_orthogonal_basis Orthonormality & V_128 Preservation
    # ------------------------------------------------------------------
    def test_1_build_completed_orthogonal_basis(self) -> None:
        torch.manual_seed(13701)
        for d_z, rank in ((128, 32), (1024, 128), (32, 32)):
            raw_q, _ = torch.linalg.qr(torch.randn(d_z, d_z, dtype=torch.float64))
            # Flip arbitrary column signs (including negative diagonal elements) to test sign preservation
            v_r = raw_q[:, :rank].clone()
            v_r[:, 0] = -v_r[:, 0]
            if rank > 3:
                v_r[:, 3] = -v_r[:, 3]
            v_r_f32 = v_r.to(dtype=torch.float32)

            q_full = build_completed_orthogonal_basis(v_r_f32, seed=13701)
            self.assertEqual(tuple(q_full.shape), (d_z, d_z))
            self.assertEqual(q_full.dtype, torch.float32)

            eye_d = torch.eye(d_z, dtype=torch.float32)
            qtq_err = (q_full.T @ q_full - eye_d).abs().max().item()
            qqt_err = (q_full @ q_full.T - eye_d).abs().max().item()
            lead_err = (q_full[:, :rank] - v_r_f32).abs().max().item()

            self.assertLess(qtq_err, 1e-5, f"||Q^T Q - I||_max={qtq_err} >= 1e-5 for ({d_z}, {rank})")
            self.assertLess(qqt_err, 1e-5, f"||Q Q^T - I||_max={qqt_err} >= 1e-5 for ({d_z}, {rank})")
            self.assertLess(lead_err, 1e-5, f"First R columns drifted by {lead_err} >= 1e-5")

            # Deterministic repeatability
            q_full_2 = build_completed_orthogonal_basis(v_r_f32, seed=13701)
            self.assertTrue(bool(torch.equal(q_full, q_full_2)))

    # ------------------------------------------------------------------
    # Test 2: corrupt_off_manifold_mixture Unit-Norm & Controllable Drop
    # ------------------------------------------------------------------
    def test_2_corrupt_off_manifold_mixture(self) -> None:
        torch.manual_seed(13702)
        bsz, d_z, rank = 64, 128, 16
        v_r = torch.linalg.qr(torch.randn(d_z, d_z))[0][:, :rank]
        u_clean = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_partner = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)

        # 2a. Zero corruption -> exact identity on unit sphere
        u_zero = corrupt_off_manifold_mixture(
            u_clean,
            u_partner,
            mix_max=0.0,
            noise_min=0.0,
            noise_max=0.0,
            principal_basis=v_r,
            tail_damp_prob=0.0,
        )
        self.assertLess((u_zero - u_clean).abs().max().item(), 1e-5)

        # 2b. Mild vs strong corruption -> unit norm preserved + monotonic cosine drop
        gen_a = torch.Generator(device="cpu").manual_seed(111)
        u_mild = corrupt_off_manifold_mixture(
            u_clean,
            u_partner,
            mix_max=0.15,
            noise_min=0.05,
            noise_max=0.12,
            principal_basis=v_r,
            tail_damp_prob=0.25,
            generator=gen_a,
        )
        gen_b = torch.Generator(device="cpu").manual_seed(222)
        u_strong = corrupt_off_manifold_mixture(
            u_clean,
            u_partner,
            mix_max=0.45,
            noise_min=0.25,
            noise_max=0.50,
            principal_basis=v_r,
            tail_damp_prob=0.75,
            generator=gen_b,
        )
        self.assertLess((u_mild.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
        self.assertLess((u_strong.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)

        cos_mild = float((u_mild * u_clean).sum(dim=-1).mean().item())
        cos_strong = float((u_strong * u_clean).sum(dim=-1).mean().item())
        self.assertLess(cos_mild, 0.999)
        self.assertGreater(cos_mild, cos_strong + 0.05)
        self.assertGreater(cos_strong, 0.35)

        # 2c. Pure tail washout increases Principal-R energy ratio while preserving unit norm
        u_washed = corrupt_off_manifold_mixture(
            u_clean,
            u_partner,
            mix_max=0.0,
            noise_min=0.0,
            noise_max=0.0,
            principal_basis=v_r,
            tail_damp_prob=1.0,
        )
        self.assertLess((u_washed.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
        prin_e_clean = float((u_clean @ v_r).pow(2).sum(dim=-1).mean().item())
        prin_e_washed = float((u_washed @ v_r).pow(2).sum(dim=-1).mean().item())
        self.assertGreater(prin_e_washed, prin_e_clean + 0.05)

    # ------------------------------------------------------------------
    # Test 3: GeodesicCFMRefinerV1 Pure Velocity Loss & Differentiable Flow
    # ------------------------------------------------------------------
    def test_3_geodesic_cfm_refiner_velocity_loss_and_grad(self) -> None:
        torch.manual_seed(13703)
        d_z, rank = 64, 16
        whitener = _make_whitener(d_z=d_z, principal_rank=rank)
        refiner = GeodesicCFMRefinerV1(
            d_z=d_z,
            principal_rank=rank,
            hidden_dim=64,
            num_layers=2,
            cfg_drop_prob=0.15,
            default_steps=8,
            default_cfg_scale=1.5,
            principal_basis=whitener.principal_basis,
        )

        # Verify predicted velocity is strictly orthogonal to x_tau (<x_tau, v_pred> == 0)
        x_tau = F.normalize(torch.randn(8, d_z), p=2, dim=-1)
        tau = torch.rand(8) * 0.90
        cond_h = refiner.encode_condition(F.normalize(torch.randn(8, d_z), p=2, dim=-1), whitener)
        v_pred = refiner.forward_velocity(x_tau, tau, cond_h)
        self.assertLess((x_tau * v_pred).sum(dim=-1).abs().max().item(), 1e-5)

        # Synthetic 2-point manifold {u_a, -u_a_orth}: train 28 steps and verify velocity loss drops
        u_a = F.normalize(torch.randn(1, d_z), p=2, dim=-1)
        u_b = F.normalize(torch.randn(1, d_z), p=2, dim=-1)
        bsz = 64
        u_clean = torch.cat([u_a.expand(bsz // 2, -1), u_b.expand(bsz // 2, -1)], dim=0)

        opt = torch.optim.AdamW(refiner.parameters(), lr=3e-3, weight_decay=1e-3)
        refiner.train()
        losses = []
        for step_i in range(28):
            gen_s = torch.Generator(device="cpu").manual_seed(5000 + step_i)
            u_noisy = F.normalize(
                u_clean + 0.10 * torch.randn(u_clean.shape, generator=gen_s), p=2, dim=-1
            )
            opt.zero_grad(set_to_none=True)
            loss, metrics = refiner.compute_loss(u_clean, u_noisy, whitener=whitener, generator=gen_s)
            self.assertTrue(bool(torch.isfinite(loss).item()))
            loss.backward()
            opt.step()
            losses.append(float(metrics["loss_vel"]))

        first_avg = sum(losses[:4]) / 4.0
        last_avg = sum(losses[-4:]) / 4.0
        self.assertLess(
            last_avg,
            first_avg * 0.85,
            f"Expected GeodesicCFM velocity loss to decrease: {first_avg:.4f} -> {last_avg:.4f}",
        )

        # Differentiable ODE unroll propagates finite, non-zero gradients to u_rough
        refiner.eval()
        u_rough_leaf = F.normalize(torch.randn(6, d_z), p=2, dim=-1).detach().requires_grad_(True)
        u_tgt = F.normalize(torch.randn(6, d_z), p=2, dim=-1)
        u_ref_diff = refiner.refine_differentiable(
            u_rough_leaf, whitener=whitener, steps=4, cfg_scale=1.2
        )
        self.assertLess((u_ref_diff.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
        loss_probe = (1.0 - (u_ref_diff * u_tgt).sum(dim=-1)).mean()
        loss_probe.backward()
        self.assertIsNotNone(u_rough_leaf.grad)
        assert u_rough_leaf.grad is not None
        self.assertTrue(bool(torch.isfinite(u_rough_leaf.grad).all().item()))
        self.assertGreater(float(u_rough_leaf.grad.norm().item()), 1e-6)

    # ------------------------------------------------------------------
    # Test 4: ProductSubspaceProjectorV1 #040 ST Gradient & Prototype Entropy
    # ------------------------------------------------------------------
    def test_4_product_subspace_projector_st_grad_and_entropy(self) -> None:
        torch.manual_seed(13704)
        d_z, rank, groups, codes = 64, 16, 16, 32
        whitener = _make_whitener(d_z=d_z, principal_rank=rank)
        proj = ProductSubspaceProjectorV1(
            d_z=d_z,
            principal_rank=rank,
            num_groups=groups,
            num_codes=codes,
            hidden_dim=64,
            temp=0.07,
            balance_weight=0.15,
            principal_basis=whitener.principal_basis,
        )

        # 4a. #040 Straight-Through forward exactness + backward gradient flow
        u_rough = F.normalize(torch.randn(16, d_z), p=2, dim=-1).detach().requires_grad_(True)
        u_tgt = F.normalize(torch.randn(16, d_z), p=2, dim=-1)
        det = proj.forward_details(u_rough, hard=True)
        # Forward value of z_st MUST equal z_hard bit-for-bit while carrying z_soft_unit Jacobian
        self.assertLess((det["z_st"].detach() - det["z_hard"].detach()).abs().max().item(), 1e-6)
        self.assertLess((det["u_out"].norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
        self.assertLess((det["w_g"].pow(2).sum(dim=-1) - 1.0).abs().max().item(), 1e-5)

        loss_st = (1.0 - (det["u_out"] * u_tgt).sum(dim=-1)).mean()
        loss_st.backward()
        self.assertIsNotNone(u_rough.grad)
        self.assertIsNotNone(proj.codebooks.grad)
        assert u_rough.grad is not None and proj.codebooks.grad is not None
        self.assertTrue(bool(torch.isfinite(u_rough.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(proj.codebooks.grad).all().item()))
        self.assertTrue(bool((u_rough.grad.norm(p=2, dim=-1) > 1e-6).all().item()))
        self.assertGreater(float(proj.codebooks.grad.norm().item()), 1e-6)
        proj.zero_grad(set_to_none=True)

        # 4b. Train 20 steps on spread manifold samples; verify loss drops & active entropy stays high
        u_spread = F.normalize(torch.randn(128, d_z), p=2, dim=-1)
        proj.init_group_energy_from_samples(u_spread)
        opt = torch.optim.AdamW(proj.parameters(), lr=3e-3, weight_decay=0.0)
        proj.train()
        losses = []
        for step_i in range(20):
            u_noisy = F.normalize(u_spread + 0.15 * torch.randn_like(u_spread), p=2, dim=-1)
            opt.zero_grad(set_to_none=True)
            loss, metrics = proj.compute_loss(u_spread, u_noisy)
            self.assertTrue(bool(torch.isfinite(loss).item()))
            loss.backward()
            opt.step()
            proj.retract_codebooks_()
            losses.append(float(metrics["loss_total"]))

        self.assertLess(losses[-1], losses[0], f"Expected R2 loss drop: {losses[0]} -> {losses[-1]}")

        proj.eval()
        with torch.no_grad():
            det_eval = proj.forward_details(u_spread, hard=True)
        usage = denoiser_probe.compute_subspace_code_usage_metrics(
            det_eval["hard_idx"], num_codes=codes, num_principal_groups=4
        )
        self.assertGreater(
            usage["normalized_code_entropy"],
            0.70,
            f"Expected high prototype entropy on spread data, got {usage['normalized_code_entropy']:.3f}",
        )
        self.assertGreater(usage["active_code_perplexity"], float(codes) * 0.35)

    # ------------------------------------------------------------------
    # Test 5: ParametricRefinerCallosumWrapper, Checkpoints & MPS AST Audit
    # ------------------------------------------------------------------
    def test_5_wrapper_compatibility_checkpoints_and_mps_ast(self) -> None:
        torch.manual_seed(13705)
        d_z, cond_dim, rank = 64, 32, 16
        whitener = _make_whitener(d_z=d_z, principal_rank=rank)
        base_head = CorpusCallosumReadoutV1(
            mode="full_u_indep4",
            d_z=d_z,
            cond_dim=cond_dim,
            hidden_dim=32,
            principal_rank=rank,
            num_modes=4,
            num_layers=1,
        ).eval()

        r1 = GeodesicCFMRefinerV1(
            d_z=d_z,
            principal_rank=rank,
            hidden_dim=32,
            num_layers=1,
            default_steps=4,
            principal_basis=whitener.principal_basis,
        ).eval()
        r2 = ProductSubspaceProjectorV1(
            d_z=d_z,
            principal_rank=rank,
            num_groups=16,
            num_codes=16,
            hidden_dim=32,
            principal_basis=whitener.principal_basis,
        ).eval()

        cond = torch.randn(3, cond_dim)
        u_macro = F.normalize(torch.randn(3, d_z), p=2, dim=-1)

        # 5a. R0, R1, R2 wrapper drop-in compatibility (ZERO sentence bank!)
        for ref_mod, kwargs in ((None, {}), (r1, {"steps": 4, "cfg_scale": 1.5}), (r2, {"hard": True})):
            wrap = ParametricRefinerCallosumWrapper(
                base_head=base_head, refiner=ref_mod, refiner_kwargs=kwargs, record_traces=True
            )
            self.assertFalse(hasattr(wrap, "bank"))
            out = wrap.sample(cond, whitener, u_macro=u_macro, steps=2, deterministic=True)
            self.assertEqual(tuple(out["u_pred"].shape), (3, d_z))
            self.assertLess((out["u_pred"].norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
            self.assertLess((out["pre_proj_wht_rms"] - 1.0).abs().max().item(), 1e-4)
            self.assertLess(
                (out["z_raw_sphere"].norm(p=2, dim=-1) - math.sqrt(float(d_z))).abs().max().item(),
                1e-3,
            )
            steps_rec = wrap.pop_recorded_answer_steps()
            self.assertEqual(len(steps_rec), 1)
            self.assertEqual(tuple(steps_rec[0].shape), (3, d_z))

        # 5b. Checkpoint save/load round-trip for R1 and R2
        with tempfile.TemporaryDirectory() as tmpd:
            p_r1 = os.path.join(tmpd, "r1.pt")
            p_r2 = os.path.join(tmpd, "r2.pt")
            r1.save_checkpoint(p_r1)
            r2.save_checkpoint(p_r2)
            r1_loaded = GeodesicCFMRefinerV1.load_checkpoint(p_r1, device="cpu").eval()
            r2_loaded = ProductSubspaceProjectorV1.load_checkpoint(p_r2, device="cpu").eval()

            u_q = F.normalize(torch.randn(4, d_z), p=2, dim=-1)
            gen1 = torch.Generator(device="cpu").manual_seed(999)
            gen2 = torch.Generator(device="cpu").manual_seed(999)
            self.assertLess(
                (
                    r1.refine(u_q, whitener, steps=4, generator=gen1)
                    - r1_loaded.refine(u_q, whitener, steps=4, generator=gen2)
                )
                .abs()
                .max()
                .item(),
                1e-6,
            )
            self.assertLess(
                (r2.refine(u_q, whitener, hard=True) - r2_loaded.refine(u_q, whitener, hard=True))
                .abs()
                .max()
                .item(),
                1e-6,
            )

        # 5c. Exception-safe attach_callosum_to_planner_ctx restoration
        syn = _build_synthetic_tiny_env(CharTokenizer(), torch.device("cpu"), seed=42)
        planner = syn["planner"]
        orig_mic = planner.micro_flow_head
        orig_mac = planner.macro_flow_head
        orig_thr = float(planner.copy_snap_threshold)
        wrap_r2 = ParametricRefinerCallosumWrapper(base_head=base_head, refiner=r2)
        with self.assertRaises(RuntimeError):
            with attach_callosum_to_planner_ctx(
                planner, micro_callosum=wrap_r2, macro_callosum=wrap_r2, disable_pointer=True
            ):
                self.assertIs(planner.micro_flow_head, wrap_r2)
                raise RuntimeError("intentional_ctx_error")
        self.assertIs(planner.micro_flow_head, orig_mic)
        self.assertIs(planner.macro_flow_head, orig_mac)
        self.assertEqual(float(planner.copy_snap_threshold), orig_thr)

        # 5d. #131 MPS-safety AST check on BOTH model and probe files
        for mod_obj in (refiner_mod, denoiser_probe):
            src_path = os.path.abspath(mod_obj.__file__)
            with open(src_path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=src_path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotEqual(
                        node.attr, "index_copy_", f"Forbidden .index_copy_ in {src_path}"
                    )
                if isinstance(node, ast.keyword) and node.arg == "non_blocking":
                    if isinstance(node.value, ast.Constant) and node.value.value is True:
                        self.fail(f"Forbidden unconditional non_blocking=True in {src_path}")

    # ------------------------------------------------------------------
    # Test 6: Full --synthetic_tiny End-to-End CPU Smoke Test
    # ------------------------------------------------------------------
    def test_6_end_to_end_synthetic_tiny_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            out_dir = os.path.join(tmpd, "results")
            ckpt_dir = os.path.join(tmpd, "ckpts")
            report = denoiser_probe.main(
                [
                    "--synthetic_tiny",
                    "--out_dir",
                    out_dir,
                    "--ckpt_out_dir",
                    ckpt_dir,
                    "--seed",
                    "42",
                ]
            )
            json_path = os.path.join(out_dir, "parametric_denoiser_report.json")
            md_path = os.path.join(out_dir, "parametric_denoiser_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))
            self.assertTrue(os.path.isfile(os.path.join(ckpt_dir, "r1_geodesic_cfm_micro.pt")))
            self.assertTrue(os.path.isfile(os.path.join(ckpt_dir, "r2_product_subspace_micro.pt")))

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            arm_names = [a["arm"] for a in loaded["arms"]]
            self.assertEqual(
                arm_names,
                ["R0_NoRefiner_ZH1024", "R1_GeodesicCFM", "R2_ProductSubspace"],
            )

            for a in loaded["arms"]:
                self.assertTrue(bool(a["parametric_zero_bank"]))
                self.assertEqual(len(a["zh_showcase"]), 3)
                for sc_row in a["zh_showcase"]:
                    self.assertEqual(sc_row["lang"], "zh")
                for vs_row in a["zh_val_samples"]:
                    self.assertEqual(vs_row["lang"], "zh")
                vm = a["val_micro"]
                self.assertIn("verbatim_copy_rate", vm)
                self.assertIn("nn_cos_1024_to_train_bank", vm)
                if a["arm"] == "R2_ProductSubspace":
                    self.assertIsNotNone(vm["active_code_perplexity"])
                    self.assertIsNotNone(vm["normalized_code_entropy"])
                cl = a["val_zh_closed_loop"]
                self.assertIn("verbatim_train_copy_rate", cl)
                self.assertIn("mean_rt_cos", cl)

            for g_arm in ("R1_GeodesicCFM", "R2_ProductSubspace"):
                self.assertIn(g_arm, loaded["gates"])
                g = loaded["gates"][g_arm]
                self.assertIn("gate1_fluency_manifold", g)
                self.assertIn("gate2_generativity_anti_memorization", g)
                self.assertIn("gate3_differentiable_joint_ready", g)
                self.assertTrue(
                    bool(g["gate3_differentiable_joint_ready"]["pass"]),
                    f"Gate 3 differentiable grad flow failed for {g_arm}",
                )

            for expected_tok in (
                "R0_NoRefiner_ZH1024",
                "R1_GeodesicCFM",
                "R2_ProductSubspace",
                "zh_direct_qa",
                "zh_logic_math",
                "zh_multihop_entity",
            ):
                self.assertIn(expected_tok, md_text)

            self._assert_all_finite(loaded, path="report")
            _ = report

    # ------------------------------------------------------------------
    # Test 7: MPS float64 Single-Call .to(...) Regression & Partial R1 Ckpt Reuse
    # ------------------------------------------------------------------
    def test_7_mps_float64_safety_and_partial_ckpt_reuse(self) -> None:
        # 7a. AST audit: forbid `.double()` and forbid ANY coupled `(device, dtype)` `.to(...)` call
        for mod_obj in (refiner_mod, denoiser_probe):
            src_path = os.path.abspath(mod_obj.__file__)
            with open(src_path, "r", encoding="utf-8") as f:
                src_text = f.read()
            tree = ast.parse(src_text, filename=src_path)

            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(
                        node.func.attr,
                        "double",
                        f"Forbidden .double() call at line {node.lineno} in {src_path}",
                    )
                    if node.func.attr == "to":
                        kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                        # Forbid coupling device and dtype in a single .to(...) call
                        self.assertFalse(
                            ("device" in kw_names and "dtype" in kw_names),
                            f"Forbidden coupled .to(device=..., dtype=...) at line {node.lineno} in {src_path}",
                        )
                        call_seg = ast.get_source_segment(src_text, node) or ""
                        if "float64" in call_seg:
                            total_args = len(node.args) + len(node.keywords)
                            self.assertEqual(
                                total_args,
                                1,
                                f"Single-call .to(...) with float64 must not include device arg "
                                f"(line {node.lineno} in {src_path}: {call_seg})",
                            )
                            self.assertNotIn("device", kw_names)

        # 7b. Runtime _MockMPSTensor trap test: confirm mock catches the old bug, while fixed code passes
        torch.manual_seed(13707)
        d_z, rank = 64, 16
        v_raw = torch.linalg.qr(torch.randn(d_z, d_z))[0][:, :rank]
        mock_mps_v = _MockMPSTensor(v_raw)

        with self.assertRaises(TypeError):
            _ = mock_mps_v.detach().to(device="cpu", dtype=torch.float64)
        with self.assertRaises(TypeError):
            _ = mock_mps_v.double()

        q_from_mock = build_completed_orthogonal_basis(mock_mps_v, seed=13701)
        self.assertEqual(tuple(q_from_mock.shape), (d_z, d_z))
        self.assertEqual(q_from_mock.dtype, torch.float32)
        self.assertLess(
            (q_from_mock.T @ q_from_mock - torch.eye(d_z)).abs().max().item(),
            1e-5,
        )

        proj_from_mock = ProductSubspaceProjectorV1(
            d_z=d_z,
            principal_rank=rank,
            num_groups=16,
            num_codes=16,
            hidden_dim=32,
            principal_basis=mock_mps_v,
        )
        self.assertEqual(proj_from_mock.q_basis.dtype, torch.float32)

        # 7c. Partial `--reuse_refiner_ckpts` resume test (R1 pre-saved, R2 trained fresh)
        with tempfile.TemporaryDirectory() as tmpd:
            ckpt_dir = os.path.join(tmpd, "ckpts_resume")
            out_dir = os.path.join(tmpd, "results_resume")
            os.makedirs(ckpt_dir, exist_ok=True)

            # Synthetic tiny uses d_z=128, principal_rank=32, hidden_dim=64, r1_num_layers=1
            r1_pre_mic = GeodesicCFMRefinerV1(
                d_z=128, principal_rank=32, hidden_dim=64, num_layers=1, default_steps=4
            )
            r1_pre_mac = GeodesicCFMRefinerV1(
                d_z=128, principal_rank=32, hidden_dim=64, num_layers=1, default_steps=4
            )
            r1_pre_mic.save_checkpoint(os.path.join(ckpt_dir, "r1_geodesic_cfm_micro.pt"))
            r1_pre_mac.save_checkpoint(os.path.join(ckpt_dir, "r1_geodesic_cfm_macro.pt"))
            self.assertFalse(
                os.path.isfile(os.path.join(ckpt_dir, "r2_product_subspace_micro.pt"))
            )

            rep = denoiser_probe.main(
                [
                    "--synthetic_tiny",
                    "--reuse_refiner_ckpts",
                    "--ckpt_out_dir",
                    ckpt_dir,
                    "--out_dir",
                    out_dir,
                    "--seed",
                    "42",
                ]
            )
            arm_map = {a["arm"]: a for a in rep["arms"]}
            self.assertTrue(bool(arm_map["R1_GeodesicCFM"]["train_info"].get("reused_ckpts")))
            self.assertIn("micro", arm_map["R2_ProductSubspace"]["train_info"])
            self.assertTrue(
                os.path.isfile(os.path.join(ckpt_dir, "r2_product_subspace_micro.pt"))
            )
            self.assertTrue(
                os.path.isfile(os.path.join(ckpt_dir, "r2_product_subspace_macro.pt"))
            )
            self._assert_all_finite(rep, path="resume_report")


if __name__ == "__main__":
    unittest.main()
