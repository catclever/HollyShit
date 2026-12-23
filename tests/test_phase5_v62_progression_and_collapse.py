"""CPU Unit & End-to-End Smoke Tests for Phase 5 v6.2 Turn-Wide GS Progression
and Coupled Subspace RVQ Collapse (#114).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5

try:
    from experiments.phase5_v6_reasoning.v62_prog_collapse.modules import (
        CompactProgressionPlannerV62,
        CoupledSubspaceCollapseHead,
        SubspaceRVQTokenizer,
        TurnSpokenSubspaceDeflator,
    )
    from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
        DEFAULT_CORPUS,
        DEFAULT_P1_CKPT,
        DEFAULT_P4_CKPT,
        main as runner_main,
    )
except ImportError:
    from experiments.phase5_v6_reasoning.v62_prog_collapse.modules import (
        CompactProgressionPlannerV62,
        CoupledSubspaceCollapseHead,
        SubspaceRVQTokenizer,
        TurnSpokenSubspaceDeflator,
    )
    from experiments.phase5_v6_reasoning.v62_prog_collapse.runner import (
        DEFAULT_CORPUS,
        DEFAULT_P1_CKPT,
        DEFAULT_P4_CKPT,
        main as runner_main,
    )


class TestPhase5V62ProgressionAndCollapse(unittest.TestCase):
    def test_1_turn_spoken_subspace_deflator(self) -> None:
        torch.manual_seed(7)
        bsz, d_z = 4, 128
        defl = TurnSpokenSubspaceDeflator(batch_size=bsz, d_z=d_z, r_max=8, persist_across_sentences=True)

        u_target = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_a = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_b = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        u_c = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)

        _, rho0 = defl.deflate(u_target)
        self.assertTrue(torch.allclose(rho0, torch.ones(bsz), atol=1e-5))

        # Push A, B, C across simulated sentences (persist_across_sentences=True)
        defl.push_spoken(u_a)
        u_rem1, rho1 = defl.deflate(u_target)
        defl.push_spoken(u_b)
        u_rem2, rho2 = defl.deflate(u_target)
        defl.push_spoken(u_c)
        u_rem3, rho3 = defl.deflate(u_target)

        # Monotone non-increasing rho_abs
        self.assertTrue((rho1 <= rho0 + 1e-5).all())
        self.assertTrue((rho2 <= rho1 + 1e-5).all())
        self.assertTrue((rho3 <= rho2 + 1e-5).all())

        # Exact orthogonality <u_rem, q_m> < 1e-5 for all stored basis vectors
        for slot in range(3):
            dots = (u_rem3 * defl.Q[:, slot, :]).sum(dim=-1).abs()
            self.assertLess(float(dots.max().item()), 1e-5)

        # Period-2 (A -> B -> A) annihilation: deflating A or combo(A, B) gives rho < 1e-5
        u_ab = F.normalize(0.6 * u_a - 0.8 * u_b, p=2, dim=-1)
        _, rho_a = defl.deflate(u_a)
        _, rho_ab = defl.deflate(u_ab)
        self.assertLess(float(rho_a.max().item()), 1e-5)
        self.assertLess(float(rho_ab.max().item()), 1e-5)

        # Reset restores full norm
        defl.reset()
        _, rho_after_reset = defl.deflate(u_a)
        self.assertTrue(torch.allclose(rho_after_reset, torch.ones(bsz), atol=1e-5))

    def test_2_subspace_rvq_tokenizer(self) -> None:
        torch.manual_seed(11)
        d_z = 128
        # Low-rank structured synthetic whitened vectors
        basis = torch.randn(d_z, 32)
        z_raw = (torch.randn(160, 32) @ basis.t() + 0.05 * torch.randn(160, d_z))
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=32)
        whitener.fit(z_raw)
        z_wht = whitener.whiten(z_raw)

        cos_by_cfg = []
        for cfg in (
            dict(d_sub=32, n_groups=8, n_stages=2, vocab_size=16, use_ridge_tail=True),
            dict(d_sub=32, n_groups=16, n_stages=2, vocab_size=16, use_ridge_tail=True),
            dict(d_sub=d_z, n_groups=1, n_stages=4, vocab_size=16, use_ridge_tail=False),
        ):
            tok = SubspaceRVQTokenizer(d_z=d_z, **cfg)
            info = tok.fit(z_wht[:120], n_iters=10, seed=11)
            self.assertGreater(info["evr_sub"], 0.0)
            # Train-only PCA orthonormality
            eye = torch.eye(tok.d_sub)
            self.assertLess(float((tok.V_sub.t() @ tok.V_sub - eye).abs().max().item()), 1e-4)
            if tok.d_sub < d_z:
                self.assertLess(float((tok.V_sub.t() @ tok.V_tail).abs().max().item()), 1e-4)

            codes = tok.encode_codes(z_wht[120:])
            self.assertEqual(tuple(codes.shape), (40, tok.n_groups, tok.n_stages))
            z_rec_raw, z_rec_wht, u_rec = tok.decode_codes(codes, whitener)
            self.assertEqual(tuple(z_rec_raw.shape), (40, d_z))
            self.assertTrue(torch.isfinite(z_rec_raw).all() and torch.isfinite(z_rec_wht).all())
            self.assertTrue(torch.allclose(u_rec.norm(dim=-1), torch.ones(40), atol=1e-4))
            cos = F.cosine_similarity(z_rec_wht, z_wht[120:], dim=-1).mean().item()
            cos_by_cfg.append(cos)
            self.assertGreater(cos, 0.70 if cfg["d_sub"] < d_z else 0.25)
        # Subspace RVQ strictly dominates naive full-dim RVQ at the same vocab size
        self.assertGreater(cos_by_cfg[0], cos_by_cfg[2])
        self.assertGreater(cos_by_cfg[1], cos_by_cfg[2])

    def test_3_coupled_subspace_collapse_head(self) -> None:
        torch.manual_seed(17)
        bsz, cond_dim, g_n, s_n, v_n = 4, 64, 8, 2, 16
        head = CoupledSubspaceCollapseHead(
            cond_dim=cond_dim, n_groups=g_n, n_stages=s_n, vocab_size=v_n, d_hid=64, code_emb_dim=16
        )
        cond = torch.randn(bsz, cond_dim)
        codes_a = torch.randint(0, v_n, (bsz, g_n, s_n))
        codes_b = codes_a.clone()
        codes_b[:, 0, 0] = (codes_b[:, 0, 0] + 1) % v_n

        head.eval()
        logits_a = head.forward_logits(cond, codes_a, code_corrupt_prob=0.0)
        logits_b = head.forward_logits(cond, codes_b, code_corrupt_prob=0.0)
        # Group 0 stage 0 must be identical (causal), while subsequent stage/groups must depend on g=0
        self.assertTrue(torch.allclose(logits_a[:, 0, 0], logits_b[:, 0, 0], atol=1e-6))
        diff_downstream = (logits_a[:, 1:, :, :] - logits_b[:, 1:, :, :]).abs().max().item()
        self.assertGreater(diff_downstream, 1e-4)

        # Training loss & finite grads with 15% code corruption
        head.train()
        loss, info = head.compute_loss(cond, codes_a, code_corrupt_prob=0.15)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in head.parameters() if p.grad is not None]
        self.assertGreater(sum(grad_norms), 0.0)

        # Deterministic vs stochastic sampling
        d_z = 128
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=32)
        z_raw = torch.randn(64, d_z)
        whitener.fit(z_raw)
        tok = SubspaceRVQTokenizer(d_z=d_z, d_sub=32, n_groups=g_n, n_stages=s_n, vocab_size=v_n)
        tok.fit(whitener.whiten(z_raw), n_iters=5, seed=17)
        head.eval()
        c1, zr1, zw1, u1 = head.sample(cond, tok, whitener, deterministic=True)
        c2, _, _, _ = head.sample(cond, tok, whitener, deterministic=True)
        self.assertTrue(torch.equal(c1, c2))
        self.assertEqual(tuple(zr1.shape), (bsz, d_z))
        self.assertTrue(torch.isfinite(zw1).all() and torch.isfinite(u1).all())

    def test_4_compact_planner_all_modes_and_heads(self) -> None:
        torch.manual_seed(23)
        bsz, d_z, tp, ns, nk = 2, 128, 3, 2, 2
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=32)
        z_raw = torch.randn(80, d_z)
        whitener.fit(z_raw)
        tok = SubspaceRVQTokenizer(d_z=d_z, d_sub=32, n_groups=8, n_stages=2, vocab_size=16)
        tok.fit(whitener.whiten(z_raw), n_iters=5, seed=23)

        batch = {
            "prompt_u": F.normalize(torch.randn(bsz, tp, d_z), dim=-1),
            "prompt_role": torch.zeros(bsz, tp, dtype=torch.long),
            "prompt_mask": torch.ones(bsz, tp, dtype=torch.bool),
            "sent_macro_u": F.normalize(torch.randn(bsz, ns, d_z), dim=-1),
            "sent_valid": torch.ones(bsz, ns, dtype=torch.bool),
            "turn_stop_gt": torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
            "beat_u": F.normalize(torch.randn(bsz, ns, nk, d_z), dim=-1),
            "beat_z_wht": torch.randn(bsz, ns, nk, d_z),
            "beat_valid": torch.ones(bsz, ns, nk, dtype=torch.bool),
            "beat_stop_gt": torch.tensor([[[0.0, 1.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]]),
        }
        standalone = CoupledSubspaceCollapseHead(
            cond_dim=16 + d_z * 2, n_groups=8, n_stages=2, vocab_size=16, d_hid=64, code_emb_dim=16
        )

        combos = [
            ("v6_static_baseline", "cont_flow"),
            ("v62_intra_sent_gs", "cont_flow"),
            ("v62_turn_wide_gs", "cont_flow"),
            ("v62_turn_wide_gs", "wiring_a_bridge"),
            ("v62_turn_wide_gs", "wiring_b_direct_rvq"),
        ]
        for mode, head_type in combos:
            planner = CompactProgressionPlannerV62(
                d_z=d_z, d_model=64, num_layers=1, mode=mode, head_type=head_type,
                rvq_groups=8, rvq_stages=2, rvq_vocab=16, coarse_rank=16, principal_rank=32, r_max=8,
            )
            loss, info = planner.forward_turn_loss(batch, whitener, tokenizer=tok, on_policy_prob=0.30)
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for {mode}/{head_type}")
            loss.backward()
            planner.eval()
            roll = planner.rollout_turn(
                batch["prompt_u"], batch["prompt_role"], batch["prompt_mask"], whitener,
                tokenizer=tok, standalone_collapse_head=standalone if head_type == "wiring_a_bridge" else None,
                max_sentences=2, max_beats_per_sent=2, max_total_beats=4, deterministic=True,
            )
            self.assertEqual(len(roll["sentences"]), bsz)
            self.assertGreater(sum(roll["total_beats_used"]), 0)

    def test_5_runner_smoke_end_to_end_cpu(self) -> None:
        if not (Path(DEFAULT_CORPUS).exists() and Path(DEFAULT_P1_CKPT).exists() and Path(DEFAULT_P4_CKPT).exists()):
            self.skipTest("Staged corpus or frozen checkpoints not present in workspace.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            report = runner_main(["--smoke", "--device", "cpu", "--out_dir", tmp_dir])
            out_json = Path(tmp_dir) / "v62_progression_collapse_report.json"
            out_md = Path(tmp_dir) / "v62_progression_collapse_report.md"
            self.assertTrue(out_json.exists() and out_md.exists())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("subspace_p256_rvq32x2", parsed["exp1"])
            self.assertGreaterEqual(parsed["exp1"]["oracle_clean_p1"]["RT_cos"], 0.85)
            self.assertGreaterEqual(parsed["exp1"]["oracle_clean_p1"]["BigramF1"], 0.50)
            self.assertIn("v62_turn_wide_gs", parsed["exp2"])
            self.assertIn("cl_turn_gs_wiring_b_direct_rvq", parsed["exp3"])
            self.assertGreater(len(parsed["exp3"]["cl_turn_gs_wiring_b_direct_rvq"]["showcase"]), 0)
            self.assertIn("Benchmark Showcase", out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
