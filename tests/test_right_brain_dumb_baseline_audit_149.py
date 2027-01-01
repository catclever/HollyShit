#!/usr/bin/env python3
"""Offline CPU-only unit tests for Task #149 Right-Brain Dumb Baselines & Same-Turn Probe Audit."""

from __future__ import annotations

import os
import re
import unittest

import torch
import torch.nn.functional as F

from experiments.phase5_v6_reasoning.right_brain_dumb_baseline_audit_probe import (
    build_same_turn_examples,
    compute_answer_content_metrics,
    compute_b3_same_turn_oracle_nn,
    compute_hard80_audit,
    compute_principal_basis_pca,
    enforce_cpu_device,
    evaluate_ranker_metrics,
    extract_content_entities,
    extract_numbers,
    group_turns_by_u_ctx,
    orthogonal_innovation_cosine,
    run_module_b_level,
    score_ranker_on_packed,
    _pack_examples_padded,
)


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROBE_PATH = os.path.join(
    _REPO_ROOT,
    "experiments",
    "phase5_v6_reasoning",
    "right_brain_dumb_baseline_audit_probe.py",
)


class TestRightBrainDumbBaselineAudit149(unittest.TestCase):
    def test_orthogonal_innovation_cosine_zero_in_span_and_exact_orthogonal(self) -> None:
        torch.manual_seed(42)
        n, d = 16, 64
        u_ctx = F.normalize(torch.randn(n, d), dim=-1)
        u_prev = F.normalize(torch.randn(n, d), dim=-1)
        u_gt = F.normalize(torch.randn(n, d), dim=-1)
        has_prev = torch.ones((n,), dtype=torch.bool)

        # 1. Exact prompt copy -> exact 0.0
        oc_ctx, valid_ctx = orthogonal_innovation_cosine(u_ctx, u_gt, u_ctx, u_prev, has_prev)
        self.assertTrue(torch.allclose(oc_ctx, torch.zeros_like(oc_ctx), atol=1e-6))
        self.assertFalse(bool(valid_ctx.any().item()))

        # 2. Exact prev copy -> exact 0.0
        oc_prev, valid_prev = orthogonal_innovation_cosine(u_prev, u_gt, u_ctx, u_prev, has_prev)
        self.assertTrue(torch.allclose(oc_prev, torch.zeros_like(oc_prev), atol=1e-6))
        self.assertFalse(bool(valid_prev.any().item()))

        # 3. Arbitrary linear combination inside span(u_ctx, u_prev) -> exact 0.0
        u_blend = F.normalize(0.7 * u_ctx - 0.3 * u_prev, dim=-1)
        oc_blend, valid_blend = orthogonal_innovation_cosine(u_blend, u_gt, u_ctx, u_prev, has_prev)
        self.assertTrue(torch.allclose(oc_blend, torch.zeros_like(oc_blend), atol=1e-6))
        self.assertFalse(bool(valid_blend.any().item()))

        # 4. Same orthogonal component + different span(u_ctx, u_prev) offset -> exact +1.0
        # Build unit vector strictly orthogonal to span(u_ctx, u_prev)
        e1 = u_ctx
        v2 = u_prev - (u_prev * e1).sum(dim=-1, keepdim=True) * e1
        e2 = F.normalize(v2, dim=-1)
        raw_orth = torch.randn(n, d)
        raw_orth = raw_orth - (raw_orth * e1).sum(dim=-1, keepdim=True) * e1
        raw_orth = raw_orth - (raw_orth * e2).sum(dim=-1, keepdim=True) * e2
        orth_dir = F.normalize(raw_orth, dim=-1)

        gt_syn = F.normalize(0.5 * e1 + 0.2 * e2 + 0.8 * orth_dir, dim=-1)
        pred_syn = F.normalize(-0.4 * e1 + 0.6 * e2 + 0.5 * orth_dir, dim=-1)
        oc_match, valid_match = orthogonal_innovation_cosine(pred_syn, gt_syn, u_ctx, u_prev, has_prev)
        self.assertTrue(bool(valid_match.all().item()))
        self.assertTrue(torch.allclose(oc_match, torch.ones_like(oc_match), atol=1e-5))

    def test_same_turn_grouping_disjoint_and_b3_excludes_self(self) -> None:
        torch.manual_seed(7)
        d = 32
        # 3 turns of 4 beats each
        turn_ctxs = F.normalize(torch.randn(3, d), dim=-1)
        u_ctx = torch.cat([turn_ctxs[t].unsqueeze(0).expand(4, d) for t in range(3)], dim=0)
        tids = group_turns_by_u_ctx(u_ctx)
        self.assertEqual(tids, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

        # Construct u_gt where each beat has unique unit vector; B3 must NEVER return self!
        u_gt = F.normalize(torch.randn(12, d), dim=-1)
        u_b3, valid = compute_b3_same_turn_oracle_nn(u_gt, tids)
        self.assertTrue(bool(valid.all().item()))
        self_cos = (u_b3 * u_gt).sum(dim=-1)
        # Since all 4 random vectors in R^32 are distinct, cosine to nearest OTHER beat must be < 0.999
        self.assertTrue(bool((self_cos < 0.999).all().item()))

        # Check singleton turn yields valid == False
        u_gt_s = torch.cat([u_gt, F.normalize(torch.randn(1, d), dim=-1)], dim=0)
        u_b3_s, valid_s = compute_b3_same_turn_oracle_nn(u_gt_s, tids + [99])
        self.assertFalse(bool(valid_s[-1].item()))

        # Verify build_same_turn_examples excludes prev from excl_prev and includes it in incl_prev
        u_prev = torch.zeros_like(u_gt)
        has_prev = torch.zeros((12,), dtype=torch.bool)
        meta = []
        for idx, tid in enumerate(tids):
            step = idx % 4
            if step > 0:
                u_prev[idx] = u_gt[idx - 1]
                has_prev[idx] = True
            meta.append(
                {
                    "turn_id": tid,
                    "phase": "ans",
                    "sent_idx": 0,
                    "beat_idx": step,
                    "step_in_phase": step,
                    "has_prev": step > 0,
                }
            )
        bucket = {
            "u_gt": u_gt,
            "u_prev": u_prev,
            "u_ctx": u_ctx,
            "u_macro": u_ctx,
            "cond": torch.randn(12, 16),
            "has_prev": has_prev,
        }
        st_set = build_same_turn_examples(bucket, meta, level_name="micro", min_turn_len=4)
        self.assertEqual(st_set["n_groups"], 3)
        self.assertEqual(st_set["n_examples"], 9)  # 3 turns * 3 has_prev steps
        for ex in st_set["examples"]:
            self.assertIn(ex["row_idx"], ex["cand_excl_prev"])
            self.assertNotIn(ex["prev_row_idx"], ex["cand_excl_prev"])
            self.assertIn(ex["prev_row_idx"], ex["cand_incl_prev"])
            self.assertEqual(ex["cand_excl_prev"][ex["pos_in_excl"]], ex["row_idx"])
            self.assertEqual(ex["cand_incl_prev"][ex["pos_in_incl"]], ex["row_idx"])
            # Negative pool strictly excludes pos
            negs = [c for j, c in enumerate(ex["cand_excl_prev"]) if j != ex["pos_in_excl"]]
            self.assertNotIn(ex["row_idx"], negs)

    def test_hard80_subset_guarantees_prev_only_zero_r1(self) -> None:
        torch.manual_seed(11)
        n_turns, k_turn, d = 20, 5, 32
        rows_u_gt, rows_u_prev, rows_u_ctx, rows_hp, meta = [], [], [], [], []
        for t in range(n_turns):
            ctx_v = F.normalize(torch.randn(d), dim=-1)
            turn_vecs = F.normalize(torch.randn(k_turn, d), dim=-1)
            # Inject an exact tie on turn 0 step 1 to verify tie-conservative ranking
            if t == 0:
                turn_vecs[2] = turn_vecs[1].clone()
            for s in range(k_turn):
                rows_u_gt.append(turn_vecs[s])
                rows_u_ctx.append(ctx_v)
                if s > 0:
                    rows_u_prev.append(turn_vecs[s - 1])
                    rows_hp.append(True)
                else:
                    rows_u_prev.append(torch.zeros(d))
                    rows_hp.append(False)
                meta.append(
                    {
                        "turn_id": t,
                        "phase": "ans",
                        "sent_idx": 0,
                        "beat_idx": s,
                        "step_in_phase": s,
                        "has_prev": s > 0,
                    }
                )
        bucket = {
            "u_gt": torch.stack(rows_u_gt),
            "u_prev": torch.stack(rows_u_prev),
            "u_ctx": torch.stack(rows_u_ctx),
            "u_macro": torch.stack(rows_u_ctx),
            "cond": torch.randn(n_turns * k_turn, 16),
            "has_prev": torch.tensor(rows_hp, dtype=torch.bool),
        }
        st = build_same_turn_examples(bucket, meta, level_name="micro", min_turn_len=4)
        hard80 = compute_hard80_audit(bucket, st["examples"])
        self.assertGreater(hard80["n_hard80"], 0)

        packed_ex = _pack_examples_padded(bucket, st["examples"], "cand_excl_prev")
        packed_in = _pack_examples_padded(bucket, st["examples"], "cand_incl_prev")
        up = F.normalize(bucket["u_prev"][packed_ex["row_idx"]], dim=-1)
        sc_ex = torch.bmm(packed_ex["cands"], up.unsqueeze(-1)).squeeze(-1)
        sc_in = torch.bmm(packed_in["cands"], up.unsqueeze(-1)).squeeze(-1)

        summ, pe = evaluate_ranker_metrics(
            "Ctrl_PrevOnly_ZeroParam",
            sc_ex,
            packed_ex,
            sc_in,
            packed_in,
            hard80["hard_mask"],
            n_boot=100,
            seed=42,
        )
        # Mathematical invariant: PrevOnly gets EXACTLY 0.0% on Strict #080 Hard-Subset!
        self.assertEqual(summ["hard80_r1"]["mean"], 0.0)
        self.assertEqual(float(pe["r1_hard80"].sum().item()), 0.0)
        # On incl_prev, u_prev matches itself (cos=1.0) so R@1 must also be 0.0%
        self.assertEqual(summ["incl_prev_r1"]["mean"], 0.0)

    def test_entity_and_number_extractor_bilingual(self) -> None:
        zh_gt = "水池每小时净进水12减4等于8吨，效率达到80.5%，推荐使用八正散或哈希表，复杂度O(1)。"
        nums = extract_numbers(zh_gt)
        self.assertIn("12", nums)
        self.assertIn("4", nums)
        self.assertIn("8", nums)
        self.assertIn("80.5%", nums)
        self.assertIn("1", nums)

        ents = extract_content_entities(zh_gt)
        self.assertIn("水池", ents)
        self.assertIn("八正散", ents)
        self.assertIn("哈希表", ents)
        self.assertIn("80.5%", ents)

        en_gt = "Service Atlas calls Broker Nova with latency 3.14ms and 212 degrees Fahrenheit (v4.6)."
        en_nums = extract_numbers(en_gt)
        self.assertIn("3.14", en_nums)
        self.assertIn("212", en_nums)
        en_ents = extract_content_entities(en_gt)
        self.assertIn("atlas", en_ents)
        self.assertIn("nova", en_ents)
        self.assertIn("v4.6", en_ents)
        self.assertNotIn("with", en_ents)
        self.assertNotIn("and", en_ents)

        # Novel answer entities must exclude prompt-copied terms
        m = compute_answer_content_metrics(
            pred_texts=["Service Atlas is mentioned here."],
            gt_texts=["Service Atlas returns 42 via Helix."],
            prompt_texts=["What does Service Atlas return?"],
        )
        self.assertGreater(m["ans_ent_rec_micro"], 0.0)
        self.assertEqual(m["novel_ans_ent_rec_micro"], 0.0)
        self.assertEqual(m["ans_num_rec_micro"], 0.0)

    def test_cpu_only_enforcement_and_isolation(self) -> None:
        self.assertEqual(enforce_cpu_device("cpu"), torch.device("cpu"))
        with self.assertRaises(ValueError):
            enforce_cpu_device("mps")
        with self.assertRaises(ValueError):
            enforce_cpu_device("cuda")
        with self.assertRaises(ValueError):
            enforce_cpu_device("auto")

        # Static source audit: ZERO MPS device creation, ZERO pure_mask_* references
        with open(_PROBE_PATH, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIsNone(re.search(r'torch\.device\(\s*["\']mps["\']\s*\)', src))
        self.assertIsNone(re.search(r'\.to\(\s*["\']mps["\']\s*\)', src))
        self.assertNotIn("pure_mask_", src)

        # Verify ZERO reverse imports of this audit probe in model/ or training/
        for subdir in ("model", "training"):
            root = os.path.join(_REPO_ROOT, subdir)
            for dirpath, _, filenames in os.walk(root):
                for fn in filenames:
                    if not fn.endswith(".py"):
                        continue
                    with open(os.path.join(dirpath, fn), "r", encoding="utf-8", errors="ignore") as f:
                        body = f.read()
                    self.assertNotIn("right_brain_dumb_baseline_audit_probe", body)

    def test_synthetic_module_b_signal_recovery_on_cpu(self) -> None:
        """Verify Module B probe recovers true h_t signal strictly on CPU with zero train/val leakage."""
        torch.manual_seed(123)
        d_z, d_cond = 32, 24
        # Fixed hidden linear map from u_gt -> cond so h_t carries exact target signal
        w_true = F.normalize(torch.randn(d_z, d_cond), dim=-1)

        def _make_split(n_turns: int, start_tid: int):
            u_gt_l, u_prev_l, u_ctx_l, cond_l, hp_l, meta = [], [], [], [], [], []
            for i in range(n_turns):
                tid = start_tid + i
                ctx_v = F.normalize(torch.randn(d_z), dim=-1)
                vecs = F.normalize(torch.randn(4, d_z), dim=-1)
                for s in range(4):
                    u_gt_l.append(vecs[s])
                    u_ctx_l.append(ctx_v)
                    u_prev_l.append(vecs[s - 1] if s > 0 else torch.zeros(d_z))
                    hp_l.append(s > 0)
                    # Signal embedded strictly in cond
                    cond_l.append(vecs[s] @ w_true + 0.05 * torch.randn(d_cond))
                    meta.append(
                        {
                            "turn_id": tid,
                            "phase": "macro",
                            "sent_idx": s,
                            "beat_idx": -1,
                            "step_in_phase": s,
                            "has_prev": s > 0,
                        }
                    )
            return {
                "u_gt": torch.stack(u_gt_l),
                "u_prev": torch.stack(u_prev_l),
                "u_ctx": torch.stack(u_ctx_l),
                "u_macro": torch.stack(u_ctx_l),
                "cond": torch.stack(cond_l),
                "has_prev": torch.tensor(hp_l, dtype=torch.bool),
            }, meta

        tr_b, tr_m = _make_split(80, 0)
        va_b, va_m = _make_split(24, 1000)
        u_arm1_bk = F.normalize(torch.randn(va_b["u_gt"].size(0), 4, d_z), dim=-1)
        res = run_module_b_level(
            level_name="macro",
            train_bucket=tr_b,
            val_bucket=va_b,
            train_meta=tr_m,
            val_meta=va_m,
            u_bk_arm1_val=u_arm1_bk,
            u_top1_arm1_val=u_arm1_bk[:, 0, :],
            min_turn_len=3,
            same_sentence_only=False,
            epochs=20,
            batch_size=32,
            n_boot=100,
            seed=42,
        )
        # h_t carries exact target signal -> Probe_ht_Linear must crush Ctrl_PrevCtx_LinearProbe
        ht_r1 = res["rankers"]["Probe_ht_Linear"]["hard80_r1"]["mean"]
        ctrl_r1 = res["rankers"]["Ctrl_PrevCtx_LinearProbe"]["hard80_r1"]["mean"]
        prev_r1 = res["rankers"]["Ctrl_PrevOnly_ZeroParam"]["hard80_r1"]["mean"]
        self.assertEqual(prev_r1, 0.0)
        self.assertGreater(ht_r1, ctrl_r1 + 0.30)

        # Also sanity check PCA basis orthonormality
        pb = compute_principal_basis_pca(tr_b["u_gt"], rank=8)
        self.assertEqual(tuple(pb.shape), (d_z, 8))
        ortho_err = (pb.T @ pb - torch.eye(8)).abs().max().item()
        self.assertLess(ortho_err, 1e-4)


if __name__ == "__main__":
    unittest.main()
