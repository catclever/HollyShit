"""Offline unit tests for Phase 5 v5 Pure-z_god Bicameral Right Brain (`< 15s` execution)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math
import os
import tempfile
from typing import Dict, List
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    AntiStagnationInfoNCELossV5,
    ClauseMambaStreamV5,
    DualRateMambaPlannerV5,
    FrozenKnowledgePool,
    KnowledgeSelectorV5,
    MPSafeLayerNorm,
    ModeQuerySubspaceGeodesicHeadV5,
    NaiveLinearCFMHeadV5,
    PrincipalSubspaceResidualFlowHeadV5,
    PureZGodWhitenerV5,
    SphericalGeodesicFlowHeadV5,
    load_frozen_simplex_broca_v43,
    project_tangent,
    spherical_exp_map,
    spherical_log_map,
    spherical_tangent_advance,
)


class _MockTinyTokenizer:
    pad_token_id = 256
    unk_token_id = 0

    @staticmethod
    def encode(text: str, add_special_tokens: bool = False) -> List[int]:
        _ = add_special_tokens
        return [int(b) for b in (text or "").encode("utf-8")]

    @staticmethod
    def decode(token_ids: List[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        raw = bytes([int(t) for t in token_ids if 0 <= int(t) < 256])
        return raw.decode("utf-8", errors="replace")


class _MockTinyP1Encoder(nn.Module):
    def __init__(self, vocab_size: int = 300, d_model: int = 64, z_dim: int = 64) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.z_dim = int(z_dim)
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.proj = nn.Linear(self.d_model, self.z_dim)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.emb(ids.clamp(0, self.vocab_size - 1)) * attention_mask.float().unsqueeze(-1)

    def encode_dual(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden: bool = False,
        center_subspace: bool = True,
    ) -> Dict[str, torch.Tensor]:
        _ = center_subspace
        m = attention_mask.float().unsqueeze(-1)
        h_tok = self.emb(ids.clamp(0, self.vocab_size - 1)) * m
        pooled = h_tok.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        z_raw = math.sqrt(float(self.z_dim)) * F.normalize(
            self.proj(pooled), p=2, dim=-1, eps=1e-6
        )
        out: Dict[str, torch.Tensor] = {"z_god": z_raw}
        if return_hidden:
            out["h_tokens"] = h_tok
        return out


class TestPhase5V5PureZGodRightBrain(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261209)

    def test_mps_safe_layernorm_and_pure_zgod_whitener_geometry(self) -> None:
        devices = [torch.device("cpu")]
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devices.append(torch.device("mps"))

        for dev in devices:
            for force_guard in (False, True):
                ln = MPSafeLayerNorm(128, force_leaf_guard=force_guard).to(dev)
                x_frozen = torch.randn(16, 128, device=dev, requires_grad=False)
                out1 = ln(x_frozen)
                loss1 = (out1 * torch.linspace(-1.0, 1.0, 128, device=dev)).sum()
                loss1.backward()
                self.assertIsNotNone(ln.weight.grad)
                self.assertIsNotNone(ln.bias.grad)
                self.assertTrue(bool(torch.isfinite(ln.weight.grad).all()))
                self.assertTrue(bool(torch.isfinite(ln.bias.grad).all()))
                g_w1 = ln.weight.grad.detach().cpu().clone()

                ln.zero_grad(set_to_none=True)
                loss2 = (ln(x_frozen) * torch.linspace(-1.0, 1.0, 128, device=dev)).sum()
                loss2.backward()
                g_w2 = ln.weight.grad.detach().cpu().clone()
                self.assertLess(float((g_w1 - g_w2).abs().max().item()), 1e-6)

            stream = ClauseMambaStreamV5(hidden_dim=64, num_layers=2).to(dev)
            seq_frozen = torch.randn(4, 5, 64, device=dev, requires_grad=False)
            h_seq = stream(seq_frozen)
            h_seq.pow(2).mean().backward()
            for p in stream.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(bool(torch.isfinite(p.grad).all()))

        # Verify PureZGodWhitenerV5 Principal-128 SVD, #036 RMS restoration, and exact radius=32.0
        d_z = 1024
        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=128)
        g = torch.Generator().manual_seed(99)
        low_rank = torch.randn(320, 48, generator=g) @ torch.randn(48, d_z, generator=g) * 0.8
        skew_mean = torch.linspace(-4.0, 4.0, d_z)
        aniso_scale = torch.linspace(0.15, 2.2, d_z)
        z_train_raw = 32.0 * F.normalize(low_rank * aniso_scale + skew_mean, p=2, dim=-1)
        fit_info = whitener.fit(z_train_raw)

        self.assertGreater(fit_info["explained_var_ratio"], 0.80)
        v128 = whitener.principal_basis
        self.assertEqual(tuple(v128.shape), (1024, 128))
        ortho_err = float((v128.T @ v128 - torch.eye(128)).abs().max().item())
        self.assertLess(ortho_err, 1e-5)

        # Pass severely cavity-shrunk whitened vector (RMS = 0.20)
        z_true_wht = whitener.whiten(z_train_raw[:16])
        z_shrunk_wht = 0.20 * (z_true_wht / z_true_wht.pow(2).mean(dim=-1, keepdim=True).sqrt())
        z_raw_sphere, z_wht_exact, diag = whitener.to_left_brain_pair(
            z_shrunk_wht, return_diagnostics=True
        )
        self.assertTrue(torch.allclose(diag["pre_proj_wht_rms"], torch.full((16,), 0.20), atol=1e-4))
        phys_norm_err = float((z_raw_sphere.norm(dim=-1) - 32.0).abs().max().item())
        self.assertLess(phys_norm_err, 1e-4)

        # Confirm #036 Item 4: shrunk vector recovers identical direction as unshrunk vector!
        z_raw_unshrunk, _ = whitener.to_left_brain_pair(z_true_wht)
        self.assertLess(float((z_raw_sphere - z_raw_unshrunk).abs().max().item()), 1e-4)
        self.assertLess(float((whitener.whiten(z_raw_sphere) - z_wht_exact).abs().max().item()), 1e-5)

    def test_spherical_geodesic_ops_and_anti_stagnation_infonce(self) -> None:
        d_z = 1024
        bsz = 24
        u_base = F.normalize(torch.randn(bsz, d_z), p=2, dim=-1)
        raw_v = torch.randn(bsz, d_z)
        v_tan = project_tangent(u_base, raw_v)
        self.assertLess(float((u_base * v_tan).sum(dim=-1).abs().max().item()), 1e-5)

        # Test round-trip exp_map / log_map across wide angle range including Taylor small-angle regime
        angles = torch.cat(
            [
                torch.full((4, 1), 1e-6),
                torch.linspace(0.05, 2.75, bsz - 4).unsqueeze(1),
            ],
            dim=0,
        )
        v_scaled = F.normalize(v_tan, p=2, dim=-1) * angles
        u_exp = spherical_exp_map(u_base, v_scaled)
        self.assertLess(float((u_exp.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)

        v_rec = spherical_log_map(u_base, u_exp)
        self.assertLess(float((v_rec - v_scaled).abs().max().item()), 1e-4)
        u_roundtrip = spherical_exp_map(u_base, v_rec)
        self.assertLess(float((u_roundtrip - u_exp).abs().max().item()), 1e-4)

        # Test spherical_tangent_advance orthogonality & exact step angle
        step_angles = torch.linspace(0.15, 2.20, bsz)
        u_next, v_adv = spherical_tangent_advance(
            u_base, torch.randn(bsz, d_z), step_angles, return_tangent=True
        )
        self.assertLess(float((u_base * v_adv).sum(dim=-1).abs().max().item()), 1e-5)
        self.assertLess(float((u_next.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)
        actual_angles = torch.acos((u_base * u_next).sum(dim=-1).clamp(-0.99999, 0.99999))
        self.assertLess(float((actual_angles - step_angles).abs().max().item()), 1e-4)

        # Test AntiStagnationInfoNCELossV5 strictly penalizes copy_prev > true_next
        nce = AntiStagnationInfoNCELossV5(temperature=0.07, hard_neg_boost=0.15, progression_margin=0.04)
        u_prev = u_base
        u_true, _ = spherical_tangent_advance(
            u_prev, torch.randn(bsz, d_z), torch.full((bsz,), 0.65), return_tangent=True
        )
        u_earlier = F.normalize(torch.randn(bsz, 2, d_z), p=2, dim=-1)
        u_hist = torch.cat([u_earlier, u_prev.unsqueeze(1)], dim=1)  # (B, 3, D)
        hist_mask = torch.ones((bsz, 3), dtype=torch.bool)

        u_pred_copy = u_prev.clone().requires_grad_(True)
        u_pred_true = u_true.clone().requires_grad_(True)
        loss_copy = nce(u_pred_copy, u_true, u_hist=u_hist, hist_mask=hist_mask, u_prev=u_prev)
        loss_true = nce(u_pred_true, u_true, u_hist=u_hist, hist_mask=hist_mask, u_prev=u_prev)
        self.assertGreater(float(loss_copy.item()), float(loss_true.item()) + 1.0)
        loss_copy.backward()
        self.assertIsNotNone(u_pred_copy.grad)
        self.assertTrue(bool(torch.isfinite(u_pred_copy.grad).all()))

    def test_exp3_all_four_flow_heads_shapes_norms_and_gradients(self) -> None:
        d_z = 1024
        cond_dim = 128
        hidden_dim = 128
        bsz = 8

        whitener = PureZGodWhitenerV5(d_z=d_z, principal_rank=128)
        z_fit = 32.0 * F.normalize(torch.randn(160, 64) @ torch.randn(64, d_z), p=2, dim=-1)
        whitener.fit(z_fit)

        cond = torch.randn(bsz, cond_dim)
        z1_wht = whitener.whiten(z_fit[:bsz])
        u_prev = whitener.whiten_unit(z_fit[bsz : 2 * bsz])
        u_macro = whitener.whiten_unit(z_fit[2 * bsz : 3 * bsz])

        heads = {
            "arm0": NaiveLinearCFMHeadV5(d_z=d_z, cond_dim=cond_dim, hidden_dim=hidden_dim, num_layers=2),
            "arm1": SphericalGeodesicFlowHeadV5(
                d_z=d_z, cond_dim=cond_dim, hidden_dim=hidden_dim, num_layers=2, train_ode_steps=2
            ),
            "arm2": PrincipalSubspaceResidualFlowHeadV5(
                d_z=d_z,
                cond_dim=cond_dim,
                hidden_dim=hidden_dim,
                principal_rank=128,
                num_layers=2,
                train_ode_steps=2,
            ),
            "arm3": ModeQuerySubspaceGeodesicHeadV5(
                d_z=d_z,
                cond_dim=cond_dim,
                hidden_dim=hidden_dim,
                principal_rank=128,
                num_modes=4,
                num_layers=2,
                train_ode_steps=2,
            ),
        }

        for name, head in heads.items():
            loss, metrics = head.compute_loss(
                z1_wht, cond, whitener, u_prev=u_prev, u_macro=u_macro
            )
            self.assertTrue(math.isfinite(float(loss.item())), msg=f"Non-finite loss in {name}")
            self.assertIn("loss_total", metrics)
            loss.backward()
            grad_norms = [
                float(p.grad.norm().item()) for p in head.parameters() if p.grad is not None
            ]
            self.assertGreater(len(grad_norms), 0, msg=f"No grads in {name}")
            self.assertTrue(all(math.isfinite(gn) for gn in grad_norms), msg=f"NaN grad in {name}")

            out = head.sample(
                cond, whitener, u_prev=u_prev, u_macro=u_macro, steps=3, num_candidates=4
            )
            self.assertEqual(tuple(out["z_raw_sphere"].shape), (bsz, d_z))
            self.assertEqual(tuple(out["candidates_z_raw"].shape), (bsz, 4, d_z))
            self.assertLess(float((out["z_raw_sphere"].norm(dim=-1) - 32.0).abs().max().item()), 1e-4)

            if name in ("arm1", "arm3"):
                # Exact S^{1023} geodesic preservation: pre_proj_wht_rms === 1.0
                self.assertLess(
                    float((out["pre_proj_wht_rms"] - 1.0).abs().max().item()),
                    1e-5,
                    msg=f"{name} violated exact pre_proj_wht_rms == 1.0",
                )
            if name == "arm3":
                self.assertEqual(tuple(out["energy_scores"].shape), (bsz, 4))
                self.assertTrue(bool(torch.isfinite(out["energy_scores"]).all()))

        # Verify Arm 2 injects noise strictly inside Principal-128 (zero 896-D tail component!)
        arm2: PrincipalSubspaceResidualFlowHeadV5 = heads["arm2"]  # type: ignore[assignment]
        z0, mu, _ = arm2.sample_prior(cond, whitener, u_prev=u_prev, u_macro=u_macro, deterministic=False)
        noise = z0 - mu
        v128 = whitener.principal_basis
        proj_128 = (noise @ v128) @ v128.T
        tail_896 = noise - proj_128
        self.assertGreater(float(noise.norm().item()), 0.5)
        self.assertLess(float(tail_896.abs().max().item()), 1e-5)

    def test_knowledge_selector_v5_zero_pos_emb_permutation_invariance_and_no_self_poison(self) -> None:
        d_z = 64
        d_model = 64
        bsz = 4
        s_cnt = 7
        l_span = 6

        selector = KnowledgeSelectorV5(d_z=d_z, d_sel=32)
        param_names = [n for n, _ in selector.named_parameters()] + [
            n for n, _ in selector.named_buffers()
        ]
        for n in param_names:
            self.assertNotIn("pos", n.lower())

        span_z_wht = torch.randn(bsz, s_cnt, d_z)
        span_valid = torch.ones((bsz, s_cnt), dtype=torch.bool)
        span_valid[:, -1] = False
        span_tokens = torch.randn(bsz, s_cnt, l_span, d_model)
        span_ids = torch.randint(10, 200, (bsz, s_cnt, l_span))
        span_tok_mask = torch.ones((bsz, s_cnt, l_span), dtype=torch.bool)

        pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=span_z_wht,
            span_valid=span_valid,
            span_tokens=span_tokens,
            span_ids=span_ids,
            span_tok_mask=span_tok_mask,
        )

        # #039 immutability & self-generated rejection
        self.assertFalse(hasattr(pool, "append"))
        with self.assertRaises(FrozenInstanceError):
            pool.source_tag = "mutated"  # type: ignore[misc]
        with self.assertRaises(ValueError):
            FrozenKnowledgePool.from_preencoded(
                span_z_wht=span_z_wht,
                span_valid=span_valid,
                span_tokens=span_tokens,
                span_ids=span_ids,
                span_tok_mask=span_tok_mask,
                source_tag="self_generated",
            )

        z_macro_wht = torch.randn(bsz, d_z)
        z_chunk_wht = torch.randn(bsz, d_z)
        sc_orig = selector.score_spans(z_macro_wht, z_chunk_wht, pool)
        a_tok_0, a_ids_0, a_mask_0, _ = selector.select_and_pack(
            z_macro_wht, z_chunk_wht, pool, max_active_len=32, pad_token_id=256
        )

        # #040 Exact permutation invariance across candidate spans
        for seed_p in (7, 19, 43):
            perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(seed_p))
            inv_perm = torch.argsort(perm)
            pool_perm = FrozenKnowledgePool.from_preencoded(
                span_z_wht=span_z_wht[:, perm],
                span_valid=span_valid[:, perm],
                span_tokens=span_tokens[:, perm],
                span_ids=span_ids[:, perm],
                span_tok_mask=span_tok_mask[:, perm],
            )
            sc_perm = selector.score_spans(z_macro_wht, z_chunk_wht, pool_perm)
            probs_unpermed = sc_perm["span_probs"][:, inv_perm]
            max_diff = float((sc_orig["span_probs"] - probs_unpermed).abs().max().item())
            self.assertLess(max_diff, 1e-6)
            self.assertLess(
                float((sc_orig["sink_prob"] - sc_perm["sink_prob"]).abs().max().item()), 1e-6
            )

            a_tok_p, a_ids_p, a_mask_p, _ = selector.select_and_pack(
                z_macro_wht, z_chunk_wht, pool_perm, max_active_len=32, pad_token_id=256
            )
            self.assertTrue(torch.equal(a_ids_0, a_ids_p))
            self.assertTrue(torch.equal(a_mask_0, a_mask_p))
            self.assertLess(float((a_tok_0 - a_tok_p).abs().max().item()), 1e-6)

    def test_dual_rate_planner_and_dual_format_v43_loader(self) -> None:
        from safetensors.torch import save_file

        d_z = 64
        vocab_size = 300
        bsz = 4
        s_max = 2
        m_max = 3

        planner = DualRateMambaPlannerV5(
            d_z=d_z,
            d_mamba=64,
            cond_dim=64,
            principal_rank=16,
            num_modes=4,
            num_macro_layers=1,
            num_micro_layers=1,
            num_flow_layers=2,
            train_ode_steps=2,
            use_fuel_gauge=True,
            d_sel=32,
        )
        z_fit = math.sqrt(float(d_z)) * F.normalize(torch.randn(80, d_z), p=2, dim=-1)
        planner.whitener.fit(z_fit)

        ctx_z = z_fit[:bsz]
        sent_z = z_fit[bsz : bsz + bsz * s_max].view(bsz, s_max, d_z)
        sent_valid = torch.tensor([[True, True], [True, False], [True, True], [True, True]])
        beat_z = math.sqrt(float(d_z)) * F.normalize(
            torch.randn(bsz, s_max, m_max, d_z), p=2, dim=-1
        )
        beat_valid = torch.zeros((bsz, s_max, m_max), dtype=torch.bool)
        beat_valid[0, 0, :2] = True
        beat_valid[0, 1, :3] = True
        beat_valid[1, 0, :2] = True
        beat_valid[2, 0, :1] = True
        beat_valid[2, 1, :2] = True
        beat_valid[3, 0, :3] = True
        beat_valid[3, 1, :1] = True

        pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=torch.randn(bsz, 4, d_z),
            span_valid=torch.ones((bsz, 4), dtype=torch.bool),
            span_tokens=torch.randn(bsz, 4, 5, d_z),
            span_ids=torch.randint(40, 120, (bsz, 4, 5)),
            span_tok_mask=torch.ones((bsz, 4, 5), dtype=torch.bool),
        )
        beat_tgt_ids = torch.randint(40, 120, (bsz, s_max, m_max, 5))
        beat_tgt_mask = torch.ones((bsz, s_max, m_max, 5), dtype=torch.bool)

        loss, metrics = planner.compute_loss(
            ctx_z_raw=ctx_z,
            sent_macro_z_raw=sent_z,
            sent_valid=sent_valid,
            beat_z_raw=beat_z,
            beat_valid=beat_valid,
            knowledge_pool=pool,
            beat_target_ids=beat_tgt_ids,
            beat_target_mask=beat_tgt_mask,
            scheduled_cavity_rollout_prob=0.50,
            vocab_size=vocab_size,
        )
        self.assertTrue(math.isfinite(float(loss.item())))
        self.assertGreater(metrics["loss_total"], 0.0)
        loss.backward()
        self.assertIsNotNone(planner.beat_stop_head[1].weight.grad)
        self.assertIsNotNone(planner.turn_stop_head[1].weight.grad)
        self.assertIsNotNone(planner.knowledge_selector.q_proj.weight.grad)

        # Dual-format loader test (.pt #097 format AND .safetensors + _config.json #098 format)
        tok = _MockTinyTokenizer()
        enc = _MockTinyP1Encoder(vocab_size=vocab_size, d_model=d_z, z_dim=d_z).eval()
        tok_unit = F.normalize(enc.emb.weight.detach().float(), dim=-1)
        broca_orig = SimplexFlowBrocaV43(
            d_z=d_z,
            d_model=d_z,
            d_macro=d_z,
            d_ctx=d_z,
            d_flow=32,
            d_ptr=16,
            n_layers=1,
            n_heads=2,
            vocab_size=vocab_size,
            max_beats=16,
            tok_emb_unit=tok_unit,
        )
        lp_orig = AnchorV4ChunkLengthPredictor(
            d_z=d_z, d_model=d_z, d_macro=d_z, d_ctx=d_z, hidden_dim=32, max_beats=16
        )
        stats_orig = {
            "g_mean": planner.whitener.g_mean.clone(),
            "g_std": planner.whitener.g_std.clone(),
        }
        cfg_orig = {
            "model_kind": "simplex_flow",
            "d_z": d_z,
            "d_model": d_z,
            "d_macro": d_z,
            "d_ctx": d_z,
            "d_flow": 32,
            "d_ptr": 16,
            "n_layers": 1,
            "n_heads": 2,
            "vocab_size": vocab_size,
            "max_beats": 16,
            "warm_start_t": 0.35,
            "max_canvas_len": 10,
            "canvas_margin": 2,
            "simplex_gamma": 4.0,
            "simplex_tau": 0.20,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            pt_file = os.path.join(tmpdir, "phase4_v43_simplex.pt")
            torch.save(
                {
                    "model_state_dict": broca_orig.state_dict(),
                    "length_predictor_state_dict": lp_orig.state_dict(),
                    "stats": stats_orig,
                    "config": cfg_orig,
                },
                pt_file,
            )

            sf_dir = os.path.join(tmpdir, "sf_1p6m")
            os.makedirs(sf_dir, exist_ok=True)
            sf_file = os.path.join(sf_dir, "phase4_v43_simplex_1p6m.safetensors")
            cfg_file = os.path.join(sf_dir, "phase4_v43_simplex_1p6m_config.json")
            sf_tensors: Dict[str, torch.Tensor] = {}
            for k, v in broca_orig.state_dict().items():
                sf_tensors[f"model.{k}"] = v.detach().cpu().clone().contiguous()
            for k, v in lp_orig.state_dict().items():
                sf_tensors[f"len_pred.{k}"] = v.detach().cpu().clone().contiguous()
            sf_tensors["stats.g_mean"] = stats_orig["g_mean"].detach().cpu().clone().contiguous()
            sf_tensors["stats.g_std"] = stats_orig["g_std"].detach().cpu().clone().contiguous()
            save_file(sf_tensors, sf_file)
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump(cfg_orig, f)

            b_pt = load_frozen_simplex_broca_v43(pt_file, p1_bundle={"tok_emb_unit": tok_unit})
            b_sf = load_frozen_simplex_broca_v43(sf_file, p1_bundle={"tok_emb_unit": tok_unit})
            self.assertEqual(b_pt["format"], "pt")
            self.assertEqual(b_sf["format"], "safetensors")
            self.assertTrue(all(not p.requires_grad for p in b_pt["broca"].parameters()))
            self.assertTrue(all(not p.requires_grad for p in b_sf["broca"].parameters()))

            for k_sd in b_pt["broca"].state_dict():
                self.assertTrue(
                    torch.allclose(
                        b_pt["broca"].state_dict()[k_sd],
                        b_sf["broca"].state_dict()[k_sd],
                        atol=1e-6,
                    )
                )

            # Verify #098 BF16-stabilized .safetensors loading (both with config JSON and bare fallback)
            broca_stab = SimplexFlowBrocaV43(
                d_z=d_z,
                d_model=d_z,
                d_macro=d_z,
                d_ctx=d_z,
                d_flow=32,
                d_ptr=16,
                n_layers=1,
                n_heads=2,
                vocab_size=vocab_size,
                max_beats=16,
                tok_emb_unit=tok_unit,
                stabilize_bf16=True,
            )
            sf_stab_dir = os.path.join(tmpdir, "sf_1p6m_stab")
            os.makedirs(sf_stab_dir, exist_ok=True)
            sf_stab_file = os.path.join(sf_stab_dir, "phase4_v43_simplex_1p6m.safetensors")
            cfg_stab_file = os.path.join(sf_stab_dir, "phase4_v43_simplex_1p6m_config.json")
            stab_tensors: Dict[str, torch.Tensor] = {}
            for k, v in broca_stab.state_dict().items():
                stab_tensors[f"model.{k}"] = v.detach().cpu().clone().contiguous()
            for k, v in lp_orig.state_dict().items():
                stab_tensors[f"len_pred.{k}"] = v.detach().cpu().clone().contiguous()
            stab_tensors["stats.g_mean"] = stats_orig["g_mean"].detach().cpu().clone().contiguous()
            stab_tensors["stats.g_std"] = stats_orig["g_std"].detach().cpu().clone().contiguous()
            save_file(stab_tensors, sf_stab_file)
            cfg_stab = dict(cfg_orig)
            cfg_stab["stabilize_bf16"] = True
            with open(cfg_stab_file, "w", encoding="utf-8") as f:
                json.dump(cfg_stab, f)

            b_sf_stab = load_frozen_simplex_broca_v43(sf_stab_file, p1_bundle={"tok_emb_unit": tok_unit})
            self.assertTrue(b_sf_stab["broca"].stabilize_bf16)
            self.assertTrue(bool(b_sf_stab["config"].get("stabilize_bf16")))
            for k_sd in broca_stab.state_dict():
                self.assertTrue(
                    torch.allclose(
                        broca_stab.state_dict()[k_sd],
                        b_sf_stab["broca"].state_dict()[k_sd],
                        atol=1e-6,
                    )
                )

            # Bare .safetensors without sidecar config JSON must auto-infer stabilize_bf16=True
            bare_stab_file = os.path.join(tmpdir, "bare_stab.safetensors")
            save_file(stab_tensors, bare_stab_file)
            b_sf_bare = load_frozen_simplex_broca_v43(bare_stab_file, p1_bundle={"tok_emb_unit": tok_unit})
            self.assertTrue(b_sf_bare["broca"].stabilize_bf16)
            self.assertTrue(bool(b_sf_bare["config"].get("stabilize_bf16")))

            # Closed-loop bicameral rollout verification in both p1_reencode and latent_direct modes
            for fb_mode in ("p1_reencode", "latent_direct"):
                roll = planner.rollout_bicameral_closed_loop(
                    prompt_texts=["hello world", "test python code"],
                    left_brain_bundle=b_sf_stab,
                    encoder=enc,
                    tokenizer=tok,
                    max_total_beats=4,
                    force_full_beats=True,
                    feedback_mode=fb_mode,
                    k_simplex_candidates=2,
                    num_rounds=2,
                    ode_steps_per_round=2,
                    flow_steps=2,
                )
                self.assertEqual(len(roll["full_8beat_texts"]), 2)
                self.assertEqual(len(roll["beat_traces"]), 4)
                for txt in roll["full_8beat_texts"]:
                    self.assertNotIn("\ufffd", txt)


if __name__ == "__main__":
    unittest.main()
