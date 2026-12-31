"""CPU-only unit & synthetic end-to-end smoke tests for Manifold-Snap & Oracle Ceiling Probe (Task #136).

Covers:
  1. `slerp_unit_sphere`: boundary values (`tau=0, 0.5, 0.7, 1.0`), exact angular interpolation,
     near-parallel (`cos > 0.9999`) stability, antipodal (`cos < -0.9999`) stability, and 2D/3D shapes.
  2. `ManifoldSnapBank`: exact 1-NN in `principal_128` vs `full_1024`, chunked equality,
     `extra_u_full` prompt bank hits (`is_extra=True`), and `tabu_ids` strict exclusion plus
     graceful fallback when all bank + extra IDs are masked.
  3. `audit_off_manifold_and_hubness` / `compute_hubness_metrics`: `#114` hubness collapse
     detection (`top10_hub_share=1.0`, `unique_ratio=1/N`) vs spread queries (`normalized_entropy=1.0`),
     plus `snap_pair_cos`, `oracle_bo4_wht_snapped`, and `snap_copy_prev_trap`.
  4. `ManifoldSnapCallosumWrapper`: non-invasive drop-in `sample()` compatibility with
     `CorpusCallosumReadoutV1` (`C2_NoTrunc`, `C2a`, `C2b` tabu accumulation/reset, `C2c` SLERP),
     exception-safe `attach_callosum_to_planner_ctx` restoration, and `#131` MPS-safety AST check.
  5. End-to-end `--synthetic_tiny` CPU smoke test producing valid
     `callosum_manifold_snap_report.{md,json}` with all sections (`C1a`, `C1b`, `C3`,
     `C2_NoTrunc`, `C2a`, `C2b`, `C2c`, `verdict`) and zero NaN/Inf.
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
    import experiments.phase5_v6_reasoning.callosum_manifold_snap_probe_task_136 as snap_probe
except ModuleNotFoundError:
    import experiments.phase5_v6_reasoning.callosum_manifold_snap_probe as snap_probe

from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import _build_synthetic_tiny_env
from model.corpus_callosum_v1 import (
    CorpusCallosumReadoutV1,
    attach_callosum_to_planner_ctx,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.core.char_tokenizer import CharTokenizer


def _make_whitener(d_z: int = 64, principal_rank: int = 16) -> PureZGodWhitenerV5:
    torch.manual_seed(13600)
    w = PureZGodWhitenerV5(d_z=d_z, principal_rank=principal_rank)
    z_tr = math.sqrt(float(d_z)) * F.normalize(torch.randn(128, d_z), p=2, dim=-1)
    w.fit(z_tr)
    return w


class TestCallosumManifoldSnapProbe136(unittest.TestCase):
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
    # Test 1: slerp_unit_sphere Boundary, Angular Midpoint & Edge Cases
    # ------------------------------------------------------------------
    def test_1_slerp_unit_sphere_accuracy_and_edges(self) -> None:
        torch.manual_seed(13601)
        d = 64
        u_src = F.normalize(torch.randn(8, d), p=2, dim=-1)
        u_dst = F.normalize(torch.randn(8, d), p=2, dim=-1)

        # Boundary tau=0.0 and tau=1.0
        s0 = snap_probe.slerp_unit_sphere(u_src, u_dst, 0.0)
        s1 = snap_probe.slerp_unit_sphere(u_src, u_dst, 1.0)
        self.assertLess((s0 - u_src).abs().max().item(), 1e-6)
        self.assertLess((s1 - u_dst).abs().max().item(), 1e-6)

        # Angular accuracy at tau=0.5 and tau=0.7
        theta = torch.acos((u_src * u_dst).sum(dim=-1).clamp(-1.0, 1.0))
        for tau in (0.5, 0.7):
            s_t = snap_probe.slerp_unit_sphere(u_src, u_dst, tau)
            self.assertLess((s_t.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
            ang_from_src = torch.acos((s_t * u_src).sum(dim=-1).clamp(-1.0, 1.0))
            ang_from_dst = torch.acos((s_t * u_dst).sum(dim=-1).clamp(-1.0, 1.0))
            self.assertLess((ang_from_src - tau * theta).abs().max().item(), 1e-4)
            self.assertLess((ang_from_dst - (1.0 - tau) * theta).abs().max().item(), 1e-4)

        # Near-parallel (cos > 0.9999) stability
        u_near = F.normalize(u_src + 1e-4 * torch.randn_like(u_src), p=2, dim=-1)
        s_near = snap_probe.slerp_unit_sphere(u_src, u_near, 0.5)
        self.assertTrue(bool(torch.isfinite(s_near).all().item()))
        self.assertLess((s_near.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)

        # Antipodal (u_dst == -u_src) stability: unit norm, finite, orthogonal at tau=0.5
        s_anti = snap_probe.slerp_unit_sphere(u_src, -u_src, 0.5)
        self.assertTrue(bool(torch.isfinite(s_anti).all().item()))
        self.assertLess((s_anti.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)
        self.assertLess((s_anti * u_src).sum(dim=-1).abs().max().item(), 1e-4)

        # 3D (B, K, D) shape support
        u3_a = F.normalize(torch.randn(4, 3, d), p=2, dim=-1)
        u3_b = F.normalize(torch.randn(4, 3, d), p=2, dim=-1)
        s3 = snap_probe.slerp_unit_sphere(u3_a, u3_b, 0.7)
        self.assertEqual(tuple(s3.shape), (4, 3, d))
        self.assertLess((s3.norm(p=2, dim=-1) - 1.0).abs().max().item(), 1e-5)

    # ------------------------------------------------------------------
    # Test 2: ManifoldSnapBank 1-NN, Chunking, Extra Bank & Tabu Masking
    # ------------------------------------------------------------------
    def test_2_manifold_snap_bank_exact_1nn_chunking_extra_and_tabu(self) -> None:
        torch.manual_seed(13602)
        d, r = 32, 8
        # Canonical orthonormal basis V_r = first r standard axes
        V = torch.zeros(d, r, dtype=torch.float32)
        for i in range(r):
            V[i, i] = 1.0

        # Build bank where item 0 matches query strictly in Principal-r (first r coords),
        # while item 1 matches query better in Full-D (orthogonal complement).
        u_q = torch.zeros(1, d)
        u_q[0, 0] = 0.5
        u_q[0, r] = math.sqrt(1.0 - 0.25)
        u_q = F.normalize(u_q, p=2, dim=-1)

        u_bank = F.normalize(torch.randn(20, d), p=2, dim=-1)
        # Item 0: exact match on axis 0 (principal_r), opposite on axis r (orthogonal)
        u_bank[0].zero_()
        u_bank[0, 0] = 0.6
        u_bank[0, r] = -0.8
        # Item 1: small component on axis 1 (principal_r, orthogonal to axis 0), strong match on axis r
        u_bank[1].zero_()
        u_bank[1, 1] = 0.2
        u_bank[1, r] = math.sqrt(1.0 - 0.04)

        bank = snap_probe.ManifoldSnapBank(u_bank, V)
        r128 = bank.query_1nn(u_q, space="principal_128", chunk_size=1024)
        r1024 = bank.query_1nn(u_q, space="full_1024", chunk_size=1024)
        self.assertEqual(int(r128["nn_idx"][0].item()), 0)
        self.assertEqual(int(r1024["nn_idx"][0].item()), 1)
        self.assertAlmostEqual(float(r128["nn_cos_128"][0].item()), 1.0, places=5)
        self.assertGreater(float(r1024["nn_cos_1024"][0].item()), 0.80)
        self.assertFalse(bool(r128["is_extra"][0].item()))

        # Chunked equality (chunk_size=3 vs chunk_size=1024) on 3D (B, K, D) queries
        q3 = F.normalize(torch.randn(5, 4, d), p=2, dim=-1)
        for sp in ("principal_128", "full_1024"):
            res_full = bank.query_1nn(q3, space=sp, chunk_size=1024)
            res_chunk = bank.query_1nn(q3, space=sp, chunk_size=3)
            self.assertTrue(bool(torch.equal(res_full["nn_idx"], res_chunk["nn_idx"])))
            self.assertLess((res_full["nn_cos_query"] - res_chunk["nn_cos_query"]).abs().max().item(), 1e-6)
            self.assertEqual(tuple(res_chunk["u_nn_full"].shape), (5, 4, d))

        # extra_u_full prompt bank hit (index >= N, is_extra == True)
        extra_u = torch.cat([u_q.clone(), F.normalize(torch.randn(2, d), p=2, dim=-1)], dim=0)
        res_ex = bank.query_1nn(u_q, space="full_1024", extra_u_full=extra_u, chunk_size=7)
        self.assertEqual(int(res_ex["nn_idx"][0].item()), bank.n_bank)
        self.assertTrue(bool(res_ex["is_extra"][0].item()))
        self.assertAlmostEqual(float(res_ex["nn_cos_1024"][0].item()), 1.0, places=5)

        # tabu_ids strict exclusion (masking index 0 forces another neighbor)
        res_tabu = bank.query_1nn(u_q, space="principal_128", tabu_ids={0}, chunk_size=7)
        self.assertNotEqual(int(res_tabu["nn_idx"][0].item()), 0)

        # Graceful fallback when EVERY candidate (base + extra) is masked by tabu_ids
        all_ids = set(range(bank.n_bank + extra_u.size(0)))
        res_all_masked = bank.query_1nn(
            u_q, space="full_1024", extra_u_full=extra_u, tabu_ids=all_ids, chunk_size=7
        )
        self.assertTrue(bool(torch.isfinite(res_all_masked["u_nn_full"]).all().item()))
        self.assertEqual(int(res_all_masked["nn_idx"][0].item()), bank.n_bank)

    # ------------------------------------------------------------------
    # Test 3: Hubness Collapse Detection & Off-Manifold Audit
    # ------------------------------------------------------------------
    def test_3_audit_off_manifold_and_hubness(self) -> None:
        torch.manual_seed(13603)
        d, r = 32, 8
        n_bank, n_val = 40, 20
        V = torch.linalg.qr(torch.randn(d, d))[0][:, :r]
        u_bank = F.normalize(torch.randn(n_bank, d), p=2, dim=-1)
        bank = snap_probe.ManifoldSnapBank(u_bank, V)

        # 3a. Collapsed queries: all n_val queries identical to bank[5]
        q_collapsed = u_bank[5:6].expand(n_val, d).unsqueeze(1).repeat(1, 4, 1)
        u_gt = u_bank[:n_val].clone()
        u_prev = u_bank[n_val : 2 * n_val].clone()
        has_prev = torch.ones((n_val,), dtype=torch.bool)
        scores = torch.tensor([[1.0, 0.5, 0.2, 0.1]]).expand(n_val, 4)

        aud_col = snap_probe.audit_source_against_bank(
            u_bk=q_collapsed,
            energy_scores=scores,
            u_gt=u_gt,
            u_prev=u_prev,
            has_prev=has_prev,
            bank=bank,
            is_gt_source=False,
        )
        e_col = aud_col["full_1024"]
        self.assertEqual(e_col["unique_bank_ids"], 1)
        self.assertAlmostEqual(e_col["unique_ratio"], 1.0 / float(n_val), places=6)
        self.assertAlmostEqual(e_col["top1_hub_share"], 1.0, places=6)
        self.assertAlmostEqual(e_col["top10_hub_share"], 1.0, places=6)
        self.assertAlmostEqual(e_col["retrieval_entropy"], 0.0, places=6)
        self.assertAlmostEqual(e_col["normalized_entropy"], 0.0, places=6)
        self.assertAlmostEqual(e_col["snap_pair_cos"], 1.0, places=5)
        self.assertEqual(e_col["top5_hub_counts"], [[5, n_val]])

        # 3b. Spread queries: each query matches a distinct bank vector (0..n_val-1)
        q_spread = u_bank[:n_val].unsqueeze(1).repeat(1, 4, 1)
        # Perturb branch 1..3 slightly to distinct bank entries so oracle_bo4_wht_snapped is tested
        q_spread[:, 1, :] = u_bank[n_val : 2 * n_val]
        aud_spr = snap_probe.audit_source_against_bank(
            u_bk=q_spread,
            energy_scores=scores,
            u_gt=u_gt,
            u_prev=u_prev,
            has_prev=has_prev,
            bank=bank,
            is_gt_source=False,
        )
        e_spr = aud_spr["full_1024"]
        self.assertEqual(e_spr["unique_bank_ids"], n_val)
        self.assertAlmostEqual(e_spr["unique_ratio"], 1.0, places=6)
        self.assertAlmostEqual(e_spr["normalized_entropy"], 1.0, places=5)
        self.assertAlmostEqual(e_spr["top1_wht_snapped"], 1.0, places=5)
        self.assertAlmostEqual(e_spr["oracle_bo4_wht_snapped"], 1.0, places=5)
        self.assertAlmostEqual(e_spr["snap_copy_prev_trap"], 0.0, places=6)

    # ------------------------------------------------------------------
    # Test 4: ManifoldSnapCallosumWrapper, Tabu Accumulation & AST MPS Check
    # ------------------------------------------------------------------
    def test_4_wrapper_compatibility_tabu_ctx_and_mps_ast(self) -> None:
        torch.manual_seed(13604)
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

        u_bank = F.normalize(torch.randn(30, d_z), p=2, dim=-1)
        bank = snap_probe.ManifoldSnapBank(u_bank, whitener.principal_basis)
        cond = torch.randn(1, cond_dim)
        u_macro = F.normalize(torch.randn(1, d_z), p=2, dim=-1)

        # 4a. C2_NoTrunc (snap_enabled=False) is bit-for-bit identical to base_head.sample()
        w_notrunc = snap_probe.ManifoldSnapCallosumWrapper(
            base_head=base_head, bank=bank, snap_enabled=False
        )
        out_base = base_head.sample(cond, whitener, u_macro=u_macro, steps=2, deterministic=True)
        out_nt = w_notrunc.sample(cond, whitener, u_macro=u_macro, steps=2, deterministic=True)
        self.assertLess((out_base["u_pred"] - out_nt["u_pred"]).abs().max().item(), 1e-6)
        self.assertEqual(w_notrunc.summarize_telemetry()["n_snaps"], 0)

        # 4b. C2a (tau=1.0) snaps onto bank vector with pre_proj_wht_rms == 1.0
        w_hard = snap_probe.ManifoldSnapCallosumWrapper(
            base_head=base_head, bank=bank, snap_enabled=True, tau=1.0, query_space="principal_128"
        )
        out_hard = w_hard.sample(cond, whitener, u_macro=u_macro, steps=2, deterministic=True)
        nn_idx_0 = int(out_hard["snap_nn_idx"][0].item())
        self.assertLess((out_hard["u_pred"][0] - u_bank[nn_idx_0]).abs().max().item(), 1e-5)
        self.assertLess((out_hard["pre_proj_wht_rms"] - 1.0).abs().max().item(), 1e-4)

        # 4c. C2c (tau=0.70) matches exact SLERP between base u_pred and snapped bank vector
        w_soft = snap_probe.ManifoldSnapCallosumWrapper(
            base_head=base_head, bank=bank, snap_enabled=True, tau=0.70, query_space="principal_128"
        )
        out_soft = w_soft.sample(cond, whitener, u_macro=u_macro, steps=2, deterministic=True)
        expected_slerp = snap_probe.slerp_unit_sphere(
            out_base["u_pred"], u_bank[nn_idx_0 : nn_idx_0 + 1], 0.70
        )
        self.assertLess((out_soft["u_pred"] - expected_slerp).abs().max().item(), 1e-5)

        # 4d. C2b (use_tabu=True) accumulates tabu IDs across sequential calls and resets cleanly
        w_tabu = snap_probe.ManifoldSnapCallosumWrapper(
            base_head=base_head,
            bank=bank,
            snap_enabled=True,
            tau=1.0,
            query_space="principal_128",
            use_tabu=True,
        )
        chosen = []
        for _ in range(4):
            o = w_tabu.sample(cond, whitener, u_macro=u_macro, steps=2, deterministic=True)
            chosen.append(int(o["snap_nn_idx"][0].item()))
        self.assertEqual(len(set(chosen)), 4, f"Expected 4 distinct tabu hits, got {chosen}")
        # Resetting turn context allows index chosen[0] to be selected again
        w_tabu.set_turn_context(extra_u_full=None, reset_tabu=True)
        o_reset = w_tabu.sample(cond, whitener, u_macro=u_macro, steps=2, deterministic=True)
        self.assertEqual(int(o_reset["snap_nn_idx"][0].item()), chosen[0])

        # 4e. Exception-safe attach_callosum_to_planner_ctx restoration
        syn = _build_synthetic_tiny_env(CharTokenizer(), torch.device("cpu"), seed=42)
        planner = syn["planner"]
        orig_mic = planner.micro_flow_head
        orig_mac = planner.macro_flow_head
        orig_thr = float(planner.copy_snap_threshold)
        with self.assertRaises(RuntimeError):
            with attach_callosum_to_planner_ctx(
                planner, micro_callosum=w_hard, macro_callosum=w_hard, disable_pointer=True
            ):
                self.assertIs(planner.micro_flow_head, w_hard)
                raise RuntimeError("intentional_ctx_error")
        self.assertIs(planner.micro_flow_head, orig_mic)
        self.assertIs(planner.macro_flow_head, orig_mac)
        self.assertEqual(float(planner.copy_snap_threshold), orig_thr)

        # 4f. MPS-safety AST check: zero .index_copy_ and zero non_blocking=True
        src_path = os.path.abspath(snap_probe.__file__)
        with open(src_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotEqual(node.attr, "index_copy_", "Forbidden .index_copy_ on MPS")
            if isinstance(node, ast.keyword) and node.arg == "non_blocking":
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    self.fail("Forbidden unconditional non_blocking=True on MPS")

    # ------------------------------------------------------------------
    # Test 5: Full End-to-End --synthetic_tiny CPU Smoke Test
    # ------------------------------------------------------------------
    def test_5_end_to_end_synthetic_tiny_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            report = snap_probe.main(
                [
                    "--synthetic_tiny",
                    "--out_dir",
                    tmpd,
                    "--seed",
                    "42",
                ]
            )
            json_path = os.path.join(tmpd, "callosum_manifold_snap_report.json")
            md_path = os.path.join(tmpd, "callosum_manifold_snap_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

            # Check all required sections exist
            self.assertIn("C1a_gt_full1024", loaded["c1_oracle_ceiling"])
            self.assertIn("C1b_gt_coarse128", loaded["c1_oracle_ceiling"])
            self.assertEqual(len(loaded["c1_oracle_ceiling"]["C1a_gt_full1024"]["showcase"]), 6)

            for lvl in ("micro", "macro"):
                self.assertIn(lvl, loaded["c3_off_manifold_audit"])
                for src in ("val_gt", "arm0_legacy_v63", "arm1_callosum_full_u"):
                    self.assertIn(src, loaded["c3_off_manifold_audit"][lvl]["sources"])
                    for sp in ("principal_128", "full_1024"):
                        self.assertIn(sp, loaded["c3_off_manifold_audit"][lvl]["sources"][src])

            c2_names = [a["arm"] for a in loaded["c2_closed_loop_snap"]]
            self.assertEqual(
                c2_names,
                [
                    "C2_NoTrunc",
                    "C2a_HardTrain1NN",
                    "C2b_TurnAugTabu1NN",
                    "C2c_SoftPull070",
                ],
            )
            self.assertIn("primary_case", loaded["verdict"])
            self.assertIn("C1a_gt_full1024", md_text)
            self.assertIn("C1b_gt_coarse128", md_text)
            self.assertIn("C2_NoTrunc", md_text)
            self.assertIn("C2a_HardTrain1NN", md_text)
            self.assertIn("C2b_TurnAugTabu1NN", md_text)
            self.assertIn("C2c_SoftPull070", md_text)

            # Strict zero NaN / Inf across entire JSON report
            self._assert_all_finite(loaded, path="report")
            _ = report


if __name__ == "__main__":
    unittest.main()
