"""CPU Unit & End-to-End Smoke Tests for Phase 4 v4.4 Coarse Utils & GTA Cache (#117)."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_sf, save_file as save_sf

from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import load_corpus_splits, pack_real_active_ctx_ids
from training.train_phase4_v43_simplex_1p6m_cuda import build_simplex_1p6m_models

from training.phase4_v44_coarse_utils import (
    GTAShardDataset, GTAShardWriter, PrincipalSubspaceBasis,
    apply_calibrated_coarse_degradation, warm_start_from_p4_safetensors,
)
from training.cache_phase4_v44_gta_cuda import (
    DEFAULT_V6_CKPT, DEFAULT_VAL_CORPUS, build_dedup_train_turns_and_pca_beats, main as cache_main,
)

P1_CKPT = "checkpoints/p1_v3/charencoder_pt_v3_best"
P4_CKPT = "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors"


class TestPhase4V44GTACache(unittest.TestCase):
    def test_principal_subspace_basis_svd_and_safetensors_roundtrip(self) -> None:
        torch.manual_seed(117)
        d_z = 64
        for n_samples in (192, 24):  # Covers both N > D and N < D QR orthonormal completion
            z_raw = F.normalize(torch.randn(n_samples, d_z), dim=-1) * math.sqrt(d_z)
            whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=16)
            whitener.fit(z_raw)
            z_wht = whitener.whiten(z_raw)
            basis = PrincipalSubspaceBasis(d_z=d_z)
            evr = basis.fit(z_wht)

            eye = torch.eye(d_z)
            self.assertLess((basis.V_all.t() @ basis.V_all - eye).abs().max().item(), 1e-5)
            self.assertLess((basis.V_all @ basis.V_all.t() - eye).abs().max().item(), 1e-5)
            self.assertTrue(bool(((basis.evr_cumsum[1:] - basis.evr_cumsum[:-1]) >= -1e-6).all()))
            self.assertAlmostEqual(evr[d_z], 1.0, places=4)

            c_k = basis.project(z_wht[:8], 16)
            self.assertTrue(torch.allclose(basis.project(basis.lift(c_k, 16), 16), c_k, atol=1e-4))
            self.assertTrue(torch.allclose(basis.lift(basis.project(z_wht[:8], d_z), d_z), z_wht[:8], atol=1e-4))
            zr, zw, uk = basis.truncate_and_lift(z_wht[:8], 16, whitener)
            self.assertTrue(torch.allclose(zr.norm(dim=-1), torch.full((8,), math.sqrt(d_z)), atol=1e-3))
            self.assertTrue(torch.allclose(uk.norm(dim=-1), torch.ones(8), atol=1e-4))
            self.assertTrue(torch.allclose(whitener.whiten(zr), zw, atol=1e-4))

        with tempfile.TemporaryDirectory() as td:
            pt_p, sf_p = os.path.join(td, "pca_basis_v44.pt"), os.path.join(td, "pca_basis.safetensors")
            basis.save(pt_p)
            b_pt = PrincipalSubspaceBasis.load(pt_p)
            self.assertTrue(torch.equal(basis.mu_sub, b_pt.mu_sub) and torch.equal(basis.V_all, b_pt.V_all))

            sf_dict = basis.to_safetensors_dict()
            self.assertEqual(set(sf_dict.keys()), {"pca.mu_sub", "pca.V_all", "pca.evr_cumsum"})
            save_sf(sf_dict, sf_p)
            b_sf = PrincipalSubspaceBasis.from_safetensors_dict(load_sf(sf_p))
            self.assertTrue(torch.equal(basis.mu_sub, b_sf.mu_sub) and torch.equal(basis.V_all, b_sf.V_all))
            self.assertTrue(torch.equal(basis.evr_cumsum, b_sf.evr_cumsum))

    def test_calibrated_coarse_degradation_cos_range_norm_and_prompt_pull(self) -> None:
        torch.manual_seed(77)
        d_z, k, bsz = 128, 32, 128
        z_raw = F.normalize(torch.randn(256, d_z), dim=-1) * math.sqrt(d_z)
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=32)
        whitener.fit(z_raw)
        z_wht = whitener.whiten(z_raw)
        basis = PrincipalSubspaceBasis(d_z=d_z)
        basis.fit(z_wht)

        z_gt, z_pm = z_wht[:bsz], z_wht[bsz : 2 * bsz]
        zr_deg, zw_deg, cos_k = apply_calibrated_coarse_degradation(
            z_gt, z_pm, basis, whitener, k=k, pm_pull_range=(0.15, 0.35),
            cos_range=(0.45, 0.88), norm_scale_range=(0.98, 1.12), generator=torch.Generator().manual_seed(123),
        )
        self.assertGreaterEqual(float(cos_k.min().item()), 0.45 - 1e-4)
        self.assertLessEqual(float(cos_k.max().item()), 0.88 + 1e-4)
        self.assertTrue(torch.allclose(zr_deg.norm(dim=-1), torch.full((bsz,), math.sqrt(d_z)), atol=1e-3))

        c_gt, c_deg, c_pm = basis.project(z_gt, k), basis.project(zw_deg, k), basis.project(z_pm, k)
        self.assertGreater(float((c_deg.norm(dim=-1) / c_gt.norm(dim=-1).clamp(min=1e-6)).mean().item()), 0.95)

        _, zw_nopull, _ = apply_calibrated_coarse_degradation(
            z_gt, z_pm, basis, whitener, k=k, pm_pull_range=(0.0, 0.0),
            cos_range=(0.45, 0.88), norm_scale_range=(0.98, 1.12), generator=torch.Generator().manual_seed(123),
        )
        pm_pull = float(F.cosine_similarity(c_deg, c_pm, dim=-1).mean().item())
        pm_nopull = float(F.cosine_similarity(basis.project(zw_nopull, k), c_pm, dim=-1).mean().item())
        self.assertGreater(pm_pull, pm_nopull + 0.10)

        zr_rep, _, cos_rep = apply_calibrated_coarse_degradation(
            z_gt, z_pm, basis, whitener, k=k, pm_pull_range=(0.15, 0.35),
            cos_range=(0.45, 0.88), norm_scale_range=(0.98, 1.12), generator=torch.Generator().manual_seed(123),
        )
        self.assertTrue(torch.allclose(zr_deg, zr_rep, atol=1e-6) and torch.allclose(cos_k, cos_rep, atol=1e-6))
        zr_n, zw_n, cos_n = apply_calibrated_coarse_degradation(z_gt[:8], None, basis, whitener, k=k)
        self.assertTrue(torch.isfinite(zr_n).all() and torch.isfinite(zw_n).all() and torch.isfinite(cos_n).all())

    def test_gta_shard_writer_dataset_and_active_ctx_packing(self) -> None:
        torch.manual_seed(99)
        tok, d_z = CharTokenizer(), 64
        z_raw = F.normalize(torch.randn(128, d_z), dim=-1) * math.sqrt(d_z)
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=16)
        whitener.fit(z_raw)
        basis = PrincipalSubspaceBasis(d_z=d_z)
        basis.fit(whitener.whiten(z_raw))

        long_prompt = "HEAD_ENTITY_ALPHA " + ("填充文本用于测试截断规则。" * 25) + " TAIL_ENTITY_OMEGA"
        with tempfile.TemporaryDirectory() as td:
            w1 = GTAShardWriter(td, shard_size=5, meta={"tag": "unit"})
            w1.add_batch(
                [long_prompt] * 5, [""] * 5, ["第一拍内容"] * 5,
                torch.randn(5, d_z), torch.randn(5, d_z), torch.randn(5, d_z),
                torch.arange(5, dtype=torch.int16), torch.full((5,), 0.2), torch.full((5,), 0.72),
                end_turn_idx=3, n_seen=6, n_filtered=1,
            )
            self.assertEqual((w1.next_shard_idx, w1.next_turn_idx), (1, 3))

            w2 = GTAShardWriter(td, shard_size=5)
            self.assertEqual((w2.next_shard_idx, w2.next_turn_idx), (1, 3))
            w2.add_batch(
                [long_prompt] * 3, ["第一拍"] * 3, ["第二拍内容"] * 3,
                torch.randn(3, d_z), torch.randn(3, d_z), torch.randn(3, d_z),
                torch.tensor([1, 2, 3], dtype=torch.int16), torch.full((3,), 0.8), torch.full((3,), 0.81),
                end_turn_idx=5, n_seen=3, n_filtered=0,
            )
            fin = w2.finalize(end_turn_idx=5)
            self.assertEqual((fin["num_shards"], fin["total_beats_kept"], fin["completed"]), (2, 8, True))

            sh0 = torch.load(os.path.join(td, "gta_shard_0000.pt"), map_location="cpu", weights_only=False)
            for fk, dt in (("gt_z_wht", torch.float16), ("v6_pred_z_wht", torch.float16), ("z_macro_wht", torch.float16),
                           ("beat_idx", torch.int16), ("ptr_pi", torch.float16), ("cos128", torch.float16)):
                self.assertEqual(sh0[fk].dtype, dt)

            ds = GTAShardDataset(td)
            self.assertEqual(len(ds), 8)
            batch = ds.sample_batch(4, tok, whitener, basis, rng=random.Random(7), k_probs={16: 0.5, 64: 0.5}, device="cpu")
            for req_k in ("tgt_ids", "tgt_len", "prefix_ids", "active_ids", "beat_idx",
                          "z_chunk_aug_wht", "z_chunk_raw_aug", "z_macro_wht", "ptr_pi", "cos128", "chosen_k"):
                self.assertIn(req_k, batch)
            self.assertEqual((tuple(batch["tgt_ids"].shape), tuple(batch["active_ids"].shape)), ((4, 12), (4, 192)))
            self.assertTrue(torch.allclose(batch["z_chunk_raw_aug"].norm(dim=-1), torch.full((4,), math.sqrt(d_z)), atol=1e-3))

            ref_act, _ = pack_real_active_ctx_ids([long_prompt] * 4, tok, max_active_len=192, head_keep=112)
            self.assertTrue(torch.equal(batch["active_ids"], ref_act))
            dec_act = tok.decode(batch["active_ids"][0].tolist(), skip_special_tokens=True)
            self.assertTrue("HEAD_ENTITY_ALPHA" in dec_act and "TAIL_ENTITY_OMEGA" in dec_act)

    def test_warm_start_from_real_p4_safetensors(self) -> None:
        if not os.path.isfile(P4_CKPT):
            self.skipTest(f"Real #098 checkpoint missing: {P4_CKPT}")
        dummy_enc = types.SimpleNamespace(z_dim=1024, d_model=1024, vocab_size=8000)
        model, len_pred = build_simplex_1p6m_models(
            dummy_enc, tok_emb_unit=None, d_flow=512, n_layers=8, n_heads=8,
            device=torch.device("cpu"), stabilize_bf16=True,
        )
        stats = warm_start_from_p4_safetensors(model, len_pred, P4_CKPT, torch.device("cpu"))
        self.assertEqual((tuple(stats["g_mean"].shape), tuple(stats["g_std"].shape)), ((1024,), (1024,)))
        self.assertEqual(stats["g_mean"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(stats["g_mean"]).all() and (stats["g_std"] > 0).all())
        self.assertTrue(all(p.requires_grad for p in model.parameters()) and all(p.requires_grad for p in len_pred.parameters()))
        self.assertTrue(torch.equal(model.vocab_emb.detach().cpu(), load_sf(P4_CKPT)["model.vocab_emb"].float()))

    def test_cache_phase4_v44_gta_smoke_and_resume_cpu(self) -> None:
        if not all(Path(p).exists() for p in (DEFAULT_V6_CKPT, DEFAULT_VAL_CORPUS, P1_CKPT, P4_CKPT)):
            self.skipTest("Staged v6/P1/P4 checkpoints or corpus missing.")
        with tempfile.TemporaryDirectory() as td:
            s1 = cache_main(["--device", "cpu", "--smoke", "--out_dir", td])
            pca_p, man_p, val_p = Path(td) / "pca_basis_v44.pt", Path(td) / "gta_manifest.json", Path(td) / "val_gta_eval_pack.pt"
            self.assertTrue(pca_p.exists() and man_p.exists() and val_p.exists())
            self.assertGreater(s1["total_beats_kept"], 0)
            self.assertGreaterEqual(s1["num_shards"], 1)

            man1 = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertTrue(man1["completed"])
            ds = GTAShardDataset(td)
            self.assertEqual(len(ds), s1["total_beats_kept"])
            self.assertGreaterEqual(float(ds.cos128.float().min().item()), 0.45 - 1e-3)

            splits, _ = load_corpus_splits(corpus_path=DEFAULT_VAL_CORPUS, max_train_samples=50000, max_val_samples=1000, seed=42)
            val_exclude = {str(r.get("target_text", "")).strip() for r in splits["val"]}
            dedup_turns, _, d_stats = build_dedup_train_turns_and_pca_beats(
                DEFAULT_VAL_CORPUS, None, CharTokenizer(), max_turns=256, pca_samples=128, mix_50k_ratio=0.2, seed=42
            )
            self.assertGreater(d_stats["dedup_removed_total"], 0)
            self.assertTrue(all(t["target_text"].strip() not in val_exclude for t in dedup_turns))

            val_pack = torch.load(val_p, map_location="cpu", weights_only=False)
            for k in ("gt_z_raw", "gt_z_wht", "prompt_mean_z_wht", "v6_tf_fused_z_wht",
                      "v6_pred_macro_fused_z_wht", "z_macro_gt_wht", "ptr_pi", "beat_texts",
                      "beat_ctxs", "is_native_multi_sent", "beat_idx", "prompt_texts_per_beat"):
                self.assertIn(k, val_pack)
            n_vb = len(val_pack["beat_texts"])
            self.assertGreater(n_vb, 0)
            self.assertEqual(val_pack["z_macro_gt_wht"].shape, (n_vb, 1024))
            self.assertEqual(len(val_pack["prompt_texts_per_beat"]), n_vb)

            # Second run into same dir must resume cleanly & idempotently
            mtimes = (pca_p.stat().st_mtime_ns, man_p.stat().st_mtime_ns, val_p.stat().st_mtime_ns)
            s2 = cache_main(["--device", "cpu", "--smoke", "--out_dir", td])
            self.assertEqual(man1, json.loads(man_p.read_text(encoding="utf-8")))
            self.assertEqual((s1["num_shards"], s1["total_beats_kept"]), (s2["num_shards"], s2["total_beats_kept"]))
            self.assertEqual((pca_p.stat().st_mtime_ns, man_p.stat().st_mtime_ns, val_p.stat().st_mtime_ns), mtimes)


if __name__ == "__main__":
    unittest.main()
