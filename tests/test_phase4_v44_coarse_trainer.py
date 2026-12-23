"""CPU Unit & End-to-End Smoke Tests for Phase 4 v4.4 Coarse Left-Brain Trainer (#118)."""

from __future__ import annotations

import json, math, os, random, tempfile, types, unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_sf

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5
from training.cache_phase4_v44_gta_cuda import DEFAULT_V6_CKPT, DEFAULT_VAL_CORPUS, main as cache_main
from training.core.char_tokenizer import CharTokenizer
from training.phase4_v44_coarse_utils import (
    GTAShardDataset, GTAShardWriter, PrincipalSubspaceBasis, warm_start_from_p4_safetensors,
)
from training.phase4_v44_eval_suite import hybrid_projected_micro_beat_context
from training.train_phase4_v44_coarse_left_brain_cuda import (
    build_mixed_v44_batch, compute_mixed_sub_counts, export_v44_safetensors, main as train_main,
)

P1_CKPT = "checkpoints/p1_v3/charencoder_pt_v3_best"
P4_CKPT = "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors"


def _assert_all_finite(obj) -> None:
    if isinstance(obj, dict):
        for v in obj.values(): _assert_all_finite(v)
    elif isinstance(obj, list):
        for v in obj: _assert_all_finite(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float: {obj}"


class _TinyEncoder(nn.Module):
    def __init__(self, vocab_size: int = 320, d_model: int = 64, z_dim: int = 64, d_sub: int = 16) -> None:
        super().__init__()
        self.vocab_size, self.d_model, self.z_dim, self.d_sub = vocab_size, d_model, z_dim, d_sub
        self.emb, self.sub_proj = nn.Embedding(vocab_size, d_model), nn.Linear(d_model, d_sub, bias=False)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.emb(ids.clamp(0, self.vocab_size - 1)) * attention_mask.unsqueeze(-1)

    def encode_dual(self, ids: torch.Tensor, attention_mask: torch.Tensor, return_hidden: bool = False, center_subspace: bool = False) -> dict:
        h = self.encode_tokens(ids, attention_mask)
        z = F.normalize(h.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1.0), p=2, dim=-1, eps=1e-6) * math.sqrt(self.z_dim)
        return {"z_god": z, "h_tokens": h, "h_sub": self.sub_proj(h)} if return_hidden else {"z_god": z}


class _TinyOnlineSampler:
    def __init__(self, pad_id: int = 256) -> None:
        self.pad_id = pad_id

    def sample_batch(self, batch_size: int, rng: random.Random) -> dict:
        tgt, tgt_len = torch.randint(10, 120, (batch_size, 12)), torch.randint(4, 11, (batch_size,))
        for i in range(batch_size): tgt[i, tgt_len[i] :] = self.pad_id
        act = torch.full((batch_size, 192), self.pad_id, dtype=torch.long)
        for i in range(max(0, batch_size - 1)): act[i, :16] = torch.randint(10, 120, (16,))
        return {
            "tgt_ids": tgt, "tgt_len": tgt_len, "parent_ids": torch.randint(10, 120, (batch_size, 24)),
            "prefix_ids": torch.randint(10, 120, (batch_size, 96)), "active_ids": act, "beat_idx": torch.zeros(batch_size, dtype=torch.long),
        }


class TestPhase4V44CoarseTrainer(unittest.TestCase):
    def test_mixed_v44_batch_ratios_and_length_predictor_grad_on_degraded_inputs(self) -> None:
        torch.manual_seed(118)
        d_z, d_m, v_sz = 64, 64, 320
        self.assertEqual(compute_mixed_sub_counts(10, 0.30, 0.40, 0.30), (3, 4, 3))
        self.assertEqual(compute_mixed_sub_counts(64, 0.30, 0.40, 0.30), (19, 26, 19))

        z_raw = F.normalize(torch.randn(192, d_z), dim=-1) * math.sqrt(d_z)
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=16)
        whitener.fit(z_raw)
        basis = PrincipalSubspaceBasis(d_z=d_z)
        basis.fit(whitener.whiten(z_raw))
        tok = CharTokenizer()
        enc = _TinyEncoder(vocab_size=v_sz, d_model=d_m, z_dim=d_z)

        with tempfile.TemporaryDirectory() as td:
            w = GTAShardWriter(td, shard_size=8)
            w.add_batch(
                ["测试提示词"] * 8, ["已说前缀"] * 8, ["目标节拍文本"] * 8,
                whitener.whiten(z_raw[:8]), whitener.whiten(z_raw[8:16]), whitener.whiten(z_raw[16:24]),
                torch.zeros(8, dtype=torch.int16), torch.full((8,), 0.2), torch.full((8,), 0.7),
                end_turn_idx=4, n_seen=8, n_filtered=0,
            )
            w.finalize(end_turn_idx=4)
            gta_ds = GTAShardDataset(td)
            mb = build_mixed_v44_batch(
                _TinyOnlineSampler(tok.pad_token_id), gta_ds, enc, tok, basis, whitener,
                batch_size=10, clean_ratio=0.30, deg_ratio=0.40, gta_ratio=0.30,
                macro_dropout=0.35, py_rng=random.Random(7), device=torch.device("cpu"),
            )

        self.assertEqual(mb["counts"], {"clean": 3, "deg": 4, "gta": 3})
        self.assertEqual(tuple(mb["tgt_ids"].shape), (10, 12))
        self.assertEqual(tuple(mb["z_chunk_aug_wht"].shape), (10, d_z))
        self.assertTrue(torch.isfinite(mb["z_chunk_aug_wht"]).all() and torch.isfinite(mb["z_macro_wht"]).all())

        model = SimplexFlowBrocaV43(
            d_z=d_z, d_model=d_m, d_macro=d_z, d_ctx=d_m, d_flow=64, n_layers=2, n_heads=4,
            vocab_size=v_sz, max_beats=16, stabilize_bf16=True,
        )
        len_pred = AnchorV4ChunkLengthPredictor(d_z=d_z, d_model=d_m, d_macro=d_z, d_ctx=d_m, hidden_dim=64, max_beats=16)
        z_in = mb["z_chunk_aug_wht"].detach().clone().requires_grad_(True)
        loss, _ = model.compute_loss(
            target_ids=mb["tgt_ids"], valid_len=mb["tgt_len"], z_chunk_wht=z_in,
            z_macro_wht=mb["z_macro_wht"], has_macro=mb["has_macro"], beat_idx=mb["beat_idx"],
            ctx_tokens=mb["ctx_tokens"], ctx_mask=mb["ctx_mask"], a_tokens=mb["a_tokens"],
            a_ids=mb["a_ids"], a_mask=mb["a_mask"], length_predictor=len_pred,
            pad_token_id=tok.pad_token_id, z_chunk_clean_wht=None, stutter_weight=15.0,
        )
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        m_g = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
        l_g = sum(float(p.grad.abs().sum().item()) for p in len_pred.parameters() if p.grad is not None)
        self.assertGreater(m_g, 0.0); self.assertGreater(l_g, 0.0)
        self.assertIsNotNone(z_in.grad); self.assertGreater(float(z_in.grad.abs().sum().item()), 0.0)

    def test_hybrid_projected_micro_beat_context_routing_and_restore(self) -> None:
        torch.manual_seed(119)
        d_z, proj_k = 64, 16
        z_raw = F.normalize(torch.randn(192, d_z), dim=-1) * math.sqrt(d_z)
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=proj_k); whitener.fit(z_raw)
        basis = PrincipalSubspaceBasis(d_z=d_z); basis.fit(whitener.whiten(z_raw))
        z_r0, z_w0 = whitener.to_left_brain_pair(whitener.whiten(z_raw[:4]))
        u_0, snap_0 = F.normalize(z_w0, p=2, dim=-1, eps=1e-6), torch.tensor([False, False, True, True])

        class _DummyPtrHead(nn.Module):
            def forward(self, level_id: int = -1, pi: torch.Tensor = None) -> dict: return {"pi": pi}

        class _MockPlanner:
            def __init__(self) -> None:
                self.uses_latent_pointer, self.prompt_pointer_head, self.whitener = True, _DummyPtrHead(), whitener
            def _apply_pointer_fusion_inference(self, ptr_out, u_gen, prompt_beat_z_raw=None):
                return u_0.clone(), z_r0.clone(), z_w0.clone(), snap_0.clone()

        planner = _MockPlanner()
        orig_method = planner._apply_pointer_fusion_inference
        pi_vec = torch.tensor([0.10, 0.49, 0.50, 0.92])

        with hybrid_projected_micro_beat_context(planner, basis, proj_k=proj_k, pi_threshold=0.5) as hst:
            # level_id=2 (macro) must NOT be projected or counted
            ptr_mac = planner.prompt_pointer_head(level_id=2, pi=pi_vec)
            um, zrm, zwm, _ = planner._apply_pointer_fusion_inference(ptr_mac, u_0)
            self.assertTrue(torch.equal(zwm, z_w0))
            self.assertEqual(hst, {"n_projected": 0, "n_full1024_copied": 0})

            # level_id=1 (micro) must project ONLY rows 0,1 (pi < 0.5) and keep rows 2,3 intact
            ptr_mic = planner.prompt_pointer_head(level_id=1, pi=pi_vec)
            uo, zro, zwo, sno = planner._apply_pointer_fusion_inference(ptr_mic, u_0)
            exp_r, exp_w, exp_u = basis.truncate_and_lift(z_w0[:2], proj_k, whitener)
            self.assertTrue(torch.allclose(zwo[:2], exp_w, atol=1e-5))
            self.assertTrue(torch.allclose(zro[:2], exp_r, atol=1e-5))
            self.assertTrue(torch.allclose(uo[:2], exp_u, atol=1e-5))
            self.assertFalse(torch.allclose(zwo[:2], z_w0[:2], atol=1e-3))
            self.assertTrue(torch.equal(zwo[2:], z_w0[2:]) and torch.equal(zro[2:], z_r0[2:]) and torch.equal(uo[2:], u_0[2:]))
            self.assertTrue(torch.equal(sno, snap_0))
            self.assertEqual(hst, {"n_projected": 2, "n_full1024_copied": 2})

        self.assertNotIn("_apply_pointer_fusion_inference", planner.__dict__)
        self.assertEqual(planner._apply_pointer_fusion_inference.__func__, orig_method.__func__)
        with self.assertRaises(RuntimeError):
            with hybrid_projected_micro_beat_context(planner, basis, proj_k=proj_k, pi_threshold=0.5):
                raise RuntimeError("boom")
        self.assertNotIn("_apply_pointer_fusion_inference", planner.__dict__)

    def test_v44_safetensors_export_and_pca_reload_roundtrip(self) -> None:
        torch.manual_seed(120)
        d_z = 64
        z_raw = F.normalize(torch.randn(128, d_z), dim=-1) * math.sqrt(d_z)
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=16); whitener.fit(z_raw)
        basis = PrincipalSubspaceBasis(d_z=d_z); basis.fit(whitener.whiten(z_raw))
        model = SimplexFlowBrocaV43(d_z=d_z, d_model=64, d_macro=d_z, d_ctx=64, d_flow=64, n_layers=2, n_heads=4, vocab_size=320, stabilize_bf16=True)
        lp = AnchorV4ChunkLengthPredictor(d_z=d_z, d_model=64, d_macro=d_z, d_ctx=64, hidden_dim=64, max_beats=16)
        stats = {"g_mean": whitener.g_mean.cpu().clone(), "g_std": whitener.g_std.cpu().clone()}

        with tempfile.TemporaryDirectory() as td:
            sf_p, cfg_p = export_v44_safetensors(td, model, lp, stats, basis, types.SimpleNamespace(steps=10))
            cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
            self.assertEqual(cfg["model_kind"], "simplex_flow_coarse_v44")
            self.assertTrue(cfg["has_pca_basis"])
            raw = load_sf(sf_p)
            for k in ("stats.g_mean", "stats.g_std", "pca.mu_sub", "pca.V_all", "pca.evr_cumsum"):
                self.assertIn(k, raw)
            m2 = SimplexFlowBrocaV43(d_z=d_z, d_model=64, d_macro=d_z, d_ctx=64, d_flow=64, n_layers=2, n_heads=4, vocab_size=320, stabilize_bf16=True)
            lp2 = AnchorV4ChunkLengthPredictor(d_z=d_z, d_model=64, d_macro=d_z, d_ctx=64, hidden_dim=64, max_beats=16)
            st2 = warm_start_from_p4_safetensors(m2, lp2, sf_p, torch.device("cpu"))
            b2 = PrincipalSubspaceBasis.from_safetensors_dict(raw)
            self.assertTrue(torch.equal(st2["g_mean"], stats["g_mean"]) and torch.equal(st2["g_std"], stats["g_std"]))
            self.assertTrue(torch.equal(b2.mu_sub, basis.mu_sub) and torch.equal(b2.V_all, basis.V_all) and torch.equal(b2.evr_cumsum, basis.evr_cumsum))
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, m2.state_dict()[k]))
            for k, v in lp.state_dict().items():
                self.assertTrue(torch.equal(v, lp2.state_dict()[k]))

    def test_train_phase4_v44_smoke_and_resume_cpu(self) -> None:
        if not all(Path(p).exists() for p in (DEFAULT_V6_CKPT, DEFAULT_VAL_CORPUS, P1_CKPT, P4_CKPT)):
            self.skipTest("Staged v6/P1/P4 checkpoints or corpus missing.")
        with tempfile.TemporaryDirectory() as td:
            gta_dir, out_dir = os.path.join(td, "gta"), os.path.join(td, "out")
            cache_main(["--device", "cpu", "--smoke", "--out_dir", gta_dir])
            r1 = train_main([
                "--device", "cpu", "--smoke", "--steps", "2", "--gta_cache_dir", gta_dir,
                "--v6_ckpt", DEFAULT_V6_CKPT, "--val_corpus_path", DEFAULT_VAL_CORPUS, "--out_dir", out_dir,
            ])
            _assert_all_finite(r1)
            e0_j, e0_m = Path(out_dir) / "eval_step_000000.json", Path(out_dir) / "eval_step_000000.md"
            e2_j, e2_m = Path(out_dir) / "eval_step_000002.json", Path(out_dir) / "eval_step_000002.md"
            res_p = Path(out_dir) / "resume_v44_coarse_left_brain.pt"
            sf_p = Path(out_dir) / "phase4_v44_coarse_left_brain.safetensors"
            self.assertTrue(all(p.exists() for p in (e0_j, e0_m, e2_j, e2_m, res_p, sf_p)))
            self.assertIsNotNone(r1["step0_ref"])
            hs = r1["final_eval"]["gate2"]["hybrid_showcase"]
            self.assertIsNotNone(hs)
            self.assertGreater(hs["n_projected"] + hs["n_full1024_copied"], 0)
            self.assertEqual(torch.load(res_p, map_location="cpu", weights_only=False)["step"], 2)
            e0_mtime = e0_j.stat().st_mtime_ns

            # Resume to step 3: Step-0 must not re-run; resume must land on step 3 with exported PCA basis
            r2 = train_main([
                "--device", "cpu", "--smoke", "--steps", "3", "--gta_cache_dir", gta_dir,
                "--v6_ckpt", DEFAULT_V6_CKPT, "--val_corpus_path", DEFAULT_VAL_CORPUS, "--out_dir", out_dir,
            ])
            _assert_all_finite(r2)
            self.assertEqual(e0_j.stat().st_mtime_ns, e0_mtime)
            self.assertEqual(torch.load(res_p, map_location="cpu", weights_only=False)["step"], 3)
            self.assertTrue((Path(out_dir) / "eval_step_000003.json").exists() and (Path(out_dir) / "eval_step_000003.md").exists())
            self.assertTrue(r2["final_eval"]["verdict_gates"]["has_step0_ref"])
            raw_sf = load_sf(str(sf_p))
            self.assertTrue({"pca.mu_sub", "pca.V_all", "pca.evr_cumsum", "stats.g_mean", "stats.g_std"}.issubset(raw_sf.keys()))


if __name__ == "__main__":
    unittest.main()
