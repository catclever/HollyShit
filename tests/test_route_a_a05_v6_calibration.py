"""CPU Unit & End-to-End Smoke Tests for Route A Step A0.5 v6 Coarse Calibration (#116)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.route_a_probe.probe_modules import PrincipalSubspaceProjector
from experiments.phase5_v6_reasoning.route_a_probe.probe_runner import (
    build_swap_indices, compute_condition_swap_metrics,
)
from experiments.phase5_v6_reasoning.route_a_probe.v6_calibration_helpers import (
    VARIANT_NAMES, build_zero_mean_baseline, compute_subspace_error_geometry,
    load_clean_val_and_train_turns,
)
from experiments.phase5_v6_reasoning.route_a_probe.v6_calibration_runner import (
    A05_2_CONDITIONS, DEFAULT_V6_CKPT, main as runner_main,
)
from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
    DEFAULT_CORPUS, DEFAULT_P1_CKPT, DEFAULT_P4_CKPT,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.core.char_tokenizer import CharTokenizer


def _assert_all_finite(obj) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_all_finite(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float encountered: {obj}"


class TestRouteAA05V6Calibration(unittest.TestCase):
    def test_clean_val_split_no_chained_docs(self) -> None:
        tok = CharTokenizer()
        # 1. Synthetic corpus check (always runs)
        synth_rows = [
            {"split": "train", "domain": "qa", "ctx_text": "什么是哈希表？", "target_text": "哈希表支持常数查找。碰撞可以用链地址法解决。"},
            {"split": "train", "domain": "qa", "ctx_text": "什么是队列？", "target_text": "队列遵循先进先出原则。"},
            {"split": "val", "domain": "qa", "ctx_text": "单句问题一？", "target_text": "这是第一条单句回答。"},
            {"split": "val", "domain": "qa", "ctx_text": "单句问题二？", "target_text": "这是第二条单句回答。"},
            {"split": "val", "domain": "qa", "ctx_text": "多句问题一？", "target_text": "第一句话说明概念。第二句话给出时间复杂度示例。"},
        ]
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "synth.jsonl"
            cpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in synth_rows), encoding="utf-8")
            tr, va = load_clean_val_and_train_turns(str(cpath), tok, n_train=10, n_val=10)
            self.assertEqual(len(tr), 2)
            self.assertEqual(len(va), 3)
            # Native multi-sent Val comes first; single-sent Val follows verbatim (no 2-doc chaining!)
            self.assertTrue(va[0]["is_native_multi_sent"])
            self.assertEqual(va[0]["ctx_text"], "多句问题一？")
            self.assertFalse(va[1]["is_native_multi_sent"])
            self.assertFalse(va[2]["is_native_multi_sent"])
            val_pairs = {(r["ctx_text"], r["target_text"]) for r in synth_rows if r["split"] == "val"}
            for t in va:
                self.assertIn((t["ctx_text"], t["target_text"]), val_pairs)

        # 2. Real corpus check when staged
        if Path(DEFAULT_CORPUS).exists():
            real_val_pairs = set()
            with open(DEFAULT_CORPUS, "r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("split") == "val" and r.get("ctx_text") and r.get("target_text"):
                        real_val_pairs.add((r["ctx_text"], r["target_text"]))
            _, val_turns = load_clean_val_and_train_turns(DEFAULT_CORPUS, tok, n_train=32, n_val=240)
            self.assertEqual(len(val_turns), 240)
            n_native = sum(1 for t in val_turns if t["is_native_multi_sent"])
            self.assertEqual(n_native, 97)
            self.assertTrue(all(t["is_native_multi_sent"] for t in val_turns[:97]))
            self.assertTrue(all(not t["is_native_multi_sent"] for t in val_turns[97:]))
            for t in val_turns:
                self.assertIn((t["ctx_text"], t["target_text"]), real_val_pairs)
                if t["is_native_multi_sent"]:
                    self.assertGreaterEqual(len(t["sent_beats"]), 2)
                else:
                    self.assertEqual(len(t["sent_beats"]), 1)

    def test_subspace_error_geometry_shrinkage_and_quantiles(self) -> None:
        torch.manual_seed(116)
        d_z, n_tr, n_va = 128, 300, 96
        mu_true = torch.randn(d_z) * 0.5
        z_tr = mu_true + torch.randn(n_tr, 32) @ torch.randn(32, d_z) * 0.4 + 0.05 * torch.randn(n_tr, d_z)
        z_gt = mu_true + torch.randn(n_va, 32) @ torch.randn(32, d_z) * 0.4 + 0.05 * torch.randn(n_va, d_z)
        z_pm = mu_true + torch.randn(n_va, 32) @ torch.randn(32, d_z) * 0.4 + 0.05 * torch.randn(n_va, d_z)

        proj = PrincipalSubspaceProjector(d_z=d_z)
        proj.fit(z_tr, ridge_ks=())
        ks = (16, 32, 64)

        # 1. Exact identity
        g_id = compute_subspace_error_geometry(z_gt, z_gt, z_pm, z_tr, proj, ks=ks)
        self.assertAlmostEqual(g_id["full_wht_cos"]["mean"], 1.0, places=3)
        for k in ks:
            row = g_id["by_k"][str(k)]
            self.assertAlmostEqual(row["Cos"]["mean"], 1.0, places=3)
            self.assertAlmostEqual(row["NormRatio_mean"], 1.0, places=3)
            self.assertAlmostEqual(row["NormRatio_median"], 1.0, places=3)

        # 2. 0.5x shrinkage toward global mean mu_sub -> NormRatio@k == 0.50
        z_shrunk = proj.mu_sub.unsqueeze(0) + 0.5 * (z_gt - proj.mu_sub.unsqueeze(0))
        g_sh = compute_subspace_error_geometry(z_shrunk, z_gt, z_pm, z_tr, proj, ks=ks)
        for k in ks:
            row = g_sh["by_k"][str(k)]
            self.assertAlmostEqual(row["NormRatio_mean"], 0.5, places=2)
            self.assertAlmostEqual(row["NormRatio_median"], 0.5, places=2)
            self.assertAlmostEqual(row["Cos"]["mean"], 1.0, places=3)

        # 3. Regression toward prompt mean -> PromptMeanCos_Pred >> PromptMeanCos_GT
        z_bias = 0.2 * z_gt + 0.8 * z_pm
        g_pm = compute_subspace_error_geometry(z_bias, z_gt, z_pm, z_tr, proj, ks=ks)
        for k in ks:
            row = g_pm["by_k"][str(k)]
            self.assertGreater(row["PromptMeanCos_Pred"], row["PromptMeanCos_GT"] + 0.25)
            self.assertGreater(row["PromptMeanCos_Delta"], 0.25)

        # 4. Noisy predictions -> strictly monotonic quantiles p10 <= p25 <= med <= p75 <= p90
        z_noisy = z_gt + 0.8 * torch.randn_like(z_gt)
        g_no = compute_subspace_error_geometry(z_noisy, z_gt, z_pm, z_tr, proj, ks=ks)
        _assert_all_finite(g_no)
        for qdict in [g_no["full_wht_cos"]] + [g_no["by_k"][str(k)]["Cos"] for k in ks]:
            self.assertLessEqual(qdict["p10"], qdict["p25"])
            self.assertLessEqual(qdict["p25"], qdict["median"])
            self.assertLessEqual(qdict["median"], qdict["p75"])
            self.assertLessEqual(qdict["p75"], qdict["p90"])

    def test_zero_mean_ablation_and_swap_metrics(self) -> None:
        torch.manual_seed(17)
        d_z = 128
        z_raw_tr = F.normalize(torch.randn(200, d_z), dim=-1) * math.sqrt(d_z)
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=32)
        whitener.fit(z_raw_tr)
        proj = PrincipalSubspaceProjector(d_z=d_z)
        proj.fit(whitener.whiten(z_raw_tr), ridge_ks=())

        z_r0, z_w0 = build_zero_mean_baseline(proj, whitener, n=8)
        self.assertEqual(tuple(z_r0.shape), (8, d_z))
        self.assertEqual(tuple(z_w0.shape), (8, d_z))
        self.assertTrue(torch.allclose(z_r0, z_r0[0:1].expand(8, -1), atol=1e-6))
        self.assertTrue(torch.allclose(z_r0.norm(dim=-1), torch.full((8,), math.sqrt(d_z)), atol=1e-3))

        # Exact equivalence with c_k = 0 -> projector.lift -> whitener.to_left_brain_pair
        ref_r, ref_w = whitener.to_left_brain_pair(proj.lift(torch.zeros(8, 64), 64, use_ridge_tail=False))
        self.assertTrue(torch.allclose(z_r0, ref_r, atol=1e-5))
        self.assertTrue(torch.allclose(z_w0, ref_w, atol=1e-5))

        # Swap metrics: condition-following vs context-stuck ablation
        orig = F.normalize(torch.randn(12, d_z), dim=-1)
        sw_idx = build_swap_indices(12)
        tgt = orig[sw_idx]
        m_follow = compute_condition_swap_metrics(tgt, orig, tgt)
        self.assertAlmostEqual(m_follow["Swap_WinRate_pct"], 100.0, places=2)
        self.assertGreater(m_follow["Swap_Delta"], 0.5)
        m_stuck = compute_condition_swap_metrics(orig, orig, tgt)
        self.assertAlmostEqual(m_stuck["Swap_WinRate_pct"], 0.0, places=2)
        self.assertLess(m_stuck["Swap_Delta"], -0.5)

    def test_v6_calibration_runner_smoke_cpu(self) -> None:
        required_paths = [DEFAULT_V6_CKPT, DEFAULT_CORPUS, DEFAULT_P1_CKPT, DEFAULT_P4_CKPT]
        if not all(Path(p).exists() for p in required_paths):
            self.skipTest("Staged v6 checkpoint, corpus, or frozen P1/P4 checkpoints missing.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            runner_main(["--device", "cpu", "--smoke", "--out_dir", tmp_dir])
            p_partial = Path(tmp_dir) / "a05_1_partial.json"
            p_json = Path(tmp_dir) / "route_a_a05_v6_calibration_report.json"
            p_md = Path(tmp_dir) / "route_a_a05_v6_calibration_report.md"
            self.assertTrue(p_partial.exists() and p_json.exists() and p_md.exists())

            parsed = json.loads(p_json.read_text(encoding="utf-8"))
            _assert_all_finite(parsed)

            # Meta & whitener alignment
            self.assertLess(parsed["meta"]["whitener_g_mean_max_diff"], 1e-5)
            self.assertLess(parsed["meta"]["whitener_g_std_max_diff"], 1e-5)
            self.assertGreater(parsed["meta"]["n_val_native_multi_sent"], 0)

            # Part A0.5-1 keys
            a1 = parsed["a05_1"]
            self.assertIn("native_gt_cross_sent_macro_cos", a1)
            self.assertGreater(a1["native_gt_cross_sent_macro_cos"]["n_pairs"], 0)
            for gkey in ("geometry_all", "geometry_native_multi_sent"):
                for vn in VARIANT_NAMES:
                    self.assertIn(vn, a1[gkey])
                    for k_str in ("32", "64", "128", "256"):
                        row = a1[gkey][vn]["by_k"][k_str]
                        for m in ("Cos", "NormRatio_mean", "PromptMeanCos_Pred", "PromptMeanCos_GT", "NN_Cos"):
                            self.assertIn(m, row)

            # Part A0.5-2 keys & sanity
            a2 = parsed["a05_2"]
            for cname in A05_2_CONDITIONS:
                self.assertIn(cname, a2["conditions"])
                crow = a2["conditions"][cname]
                for m in ("RT_cos", "Val_Sem_R1", "BigramF1", "CharAcc", "NonStut", "UTF8_pct",
                          "Swap_Target_RT_cos", "Swap_Orig_RT_cos", "Swap_Delta", "Swap_WinRate_pct"):
                    self.assertIn(m, crow)
            self.assertGreater(a2["conditions"]["gt_k128"]["RT_cos"], a2["conditions"]["zero_mean_baseline"]["RT_cos"])
            self.assertGreater(len(a2["samples"]), 0)

            # Part A0.5-3 keys & projection hook firing
            a3 = parsed["a05_3"]
            for ak in ("full1024", "proj_k128", "proj_k64"):
                self.assertIn(ak, a3)
                self.assertGreater(len(a3[ak]["items"]), 0)
                self.assertIn("mean_NonStut", a3[ak])
            self.assertEqual(a3["full1024"]["projected_beat_calls"], 0)
            self.assertGreater(a3["proj_k128"]["projected_beat_calls"], 0)
            self.assertGreater(a3["proj_k64"]["projected_beat_calls"], 0)

            md_text = p_md.read_text(encoding="utf-8")
            self.assertIn("Part A0.5-1", md_text)
            self.assertIn("Part A0.5-2", md_text)
            self.assertIn("Part A0.5-3", md_text)


if __name__ == "__main__":
    unittest.main()
