"""Offline CPU unit tests for Phase 5 v6.3 Right-Brain <-> Phase 4 v4.6 Cartridge Left-Brain bridge (#121 + #126/#128/#130).

Covers:
  1. Mixed ZH+EN closed-loop rollout through `CartridgeLeftBrainV46.sample_beats(...)` preserving
     the `#098` char-ID contract (`gen_ids < 8000`) into `encoder.encode_dual(...)`.
  2. `v46_zh_k128_mode="exact"` vs `"coarse"` routing at `k=128` (and automatic `zh_coarse` at `k=64`),
     while keeping EN coarse beats at `k_mode=1` in both modes.
  3. Clean fallback to `sample_simplex_best_of_k_p1` when `left_brain_bundle.get("v46_model")` is `None`.
  4. `attach_v46_cartridge_if_configured` CLI parsing, no-op when omitted, `FileNotFoundError` guards,
     and full cartridge + adapter `.safetensors` disk round-trip.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from typing import Any, Dict, List
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.p15_en_bpe_cartridge import AlphaBPECartridge
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v46_cartridge_left_brain import CartridgeLeftBrainV46
from model.phase5_v6_reasoning_deltanet import Phase5V6ReasoningPlanner
from training.core.char_tokenizer import CharTokenizer
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
import training.train_phase5_v6_reasoning_cuda as train_v6


class _TinyP1Encoder8k(nn.Module):
    """Tiny deterministic P1-compatible encoder over the full #098 CharTokenizer vocab (8000)."""

    def __init__(self, vocab_size: int = 8000, d_model: int = 64, z_dim: int = 160) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_z = int(z_dim)
        self.z_dim = int(z_dim)
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_z)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if bool((ids < 0).any()) or bool((ids >= self.vocab_size).any()):
            raise ValueError(
                f"Token ID out of #098 char vocab range [0, {self.vocab_size}): "
                f"min={int(ids.min().item())}, max={int(ids.max().item())}"
            )
        return self.emb(ids) * attention_mask.float().unsqueeze(-1)

    def encode_dual(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden: bool = False,
        center_subspace: bool = True,
    ) -> Dict[str, torch.Tensor]:
        _ = center_subspace
        if bool((ids < 0).any()) or bool((ids >= self.vocab_size).any()):
            raise ValueError(
                f"Token ID out of #098 char vocab range [0, {self.vocab_size}): "
                f"min={int(ids.min().item())}, max={int(ids.max().item())}"
            )
        m = attention_mask.float().unsqueeze(-1)
        h_tok = self.emb(ids) * m
        pooled = h_tok.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        z_raw = math.sqrt(float(self.d_z)) * F.normalize(
            self.proj(pooled), p=2, dim=-1, eps=1e-6
        )
        out: Dict[str, torch.Tensor] = {"z_god": z_raw}
        if return_hidden:
            out["h_tokens"] = h_tok
        return out


def _build_tiny_cartridge(char_tok: CharTokenizer) -> AlphaBPECartridge:
    beats = [
        "Service Atlas calls Broker Nova.",
        "Broker Nova routes to Cache Helix.",
        "Cache Helix status is throttled.",
        "What is the boiling point of water at standard pressure?",
        "Water boils at 100 degrees Celsius under normal atmospheric pressure.",
        "The quick brown fox jumps over the lazy dog.",
    ] * 8
    return AlphaBPECartridge.build(
        word_freq=None,
        train_beats=beats,
        vocab_size=200,
        min_frequency=1,
        max_passthrough=128,
        char_tok=char_tok,
    )


def _make_tiny_v63_planner(d_z: int = 160) -> Phase5V6ReasoningPlanner:
    return Phase5V6ReasoningPlanner(
        backbone_mode="gated_deltanet_ptrgen",
        d_z=d_z,
        d_model=64,
        cond_dim=64,
        principal_rank=32,
        num_modes=2,
        num_macro_layers=1,
        num_micro_layers=1,
        num_flow_layers=1,
        train_ode_steps=2,
        max_beats_per_sent=6,
        max_think_beats=4,
        deltanet_heads=4,
        deltanet_d_k=16,
        deltanet_d_v=16,
        d_sel=32,
        d_ptr=32,
        pure_scalar_gate=True,
        use_soft_gs=True,
        a_ids_min_floor_spans=2,
        use_bilingual_chunker=True,
        ans_copy_hi_thresh=0.65,
        ans_copy_lo_thresh=0.52,
        ans_copy_margin_thresh=0.10,
        copy_snap_threshold=0.55,
    ).eval()


def _make_tiny_broca_and_len(
    d_z: int = 160,
    d_model: int = 64,
    vocab_size: int = 8000,
) -> tuple[SimplexFlowBrocaV43, AnchorV4ChunkLengthPredictor, Dict[str, torch.Tensor]]:
    broca = SimplexFlowBrocaV43(
        d_z=d_z,
        d_model=d_model,
        d_macro=d_z,
        d_ctx=d_model,
        d_flow=64,
        d_ptr=32,
        n_layers=1,
        n_heads=4,
        vocab_size=vocab_size,
        max_beats=8,
        stabilize_bf16=True,
    ).eval()
    len_pred = AnchorV4ChunkLengthPredictor(
        d_z=d_z, d_model=d_model, d_macro=d_z, d_ctx=d_model, hidden_dim=64, max_beats=8
    ).eval()
    stats = {
        "g_mean": torch.zeros(d_z, dtype=torch.float32),
        "g_std": torch.ones(d_z, dtype=torch.float32),
    }
    return broca, len_pred, stats


def _make_mounted_v46(
    char_tok: CharTokenizer,
    d_z: int = 160,
    d_model: int = 64,
    lora_r: int = 4,
    lora_alpha: float = 4.0,
) -> tuple[CartridgeLeftBrainV46, AlphaBPECartridge, Dict[str, torch.Tensor]]:
    broca, len_pred, stats = _make_tiny_broca_and_len(
        d_z=d_z, d_model=d_model, vocab_size=char_tok.vocab_size
    )
    cart = _build_tiny_cartridge(char_tok)
    v46 = CartridgeLeftBrainV46(
        base=broca,
        length_predictor=len_pred,
        stats=stats,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
    )
    piece_desc = torch.randn(cart.n_pieces, 64)
    piece_zgod = torch.randn(cart.n_pieces, d_model)
    v46.mount_cartridge(cart, piece_desc=piece_desc, piece_zgod=piece_zgod)
    v46.eval()
    return v46, cart, stats


class TestPhase5V63V46Bridge(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261226)
        self.char_tok = CharTokenizer()
        self.d_z = 160
        self.d_model = 64
        self.encoder = _TinyP1Encoder8k(
            vocab_size=self.char_tok.vocab_size, d_model=self.d_model, z_dim=self.d_z
        ).eval()
        self.pca = PrincipalSubspaceBasis(d_z=self.d_z)
        self.pca.fit(torch.randn(192, self.d_z))

    # ------------------------------------------------------------------
    # 1. Mixed ZH+EN rollout through v4.6 + #098 char-ID contract
    # ------------------------------------------------------------------
    def test_1_mixed_zh_en_rollout_through_v46_and_char_id_contract(self) -> None:
        planner = _make_tiny_v63_planner(d_z=self.d_z)
        v46, _, stats = _make_mounted_v46(self.char_tok, d_z=self.d_z, d_model=self.d_model)

        # Configure gate deterministically so beat 0 -> ZH (False) and beat 1 -> EN (True)
        # by mocking gate.route cleanly (while still exercising is_en=None automatic routing).
        gate_decision = torch.tensor([False, True], dtype=torch.bool)
        captured_calls: List[Dict[str, Any]] = []
        orig_sample_beats = v46.sample_beats

        def _spy_sample_beats(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            out = orig_sample_beats(*args, **kwargs)
            captured_calls.append(
                {
                    "k_mode": kwargs["k_mode"].detach().cpu().tolist(),
                    "is_en_arg": kwargs["is_en"],
                    "route": list(out["route"]),
                    "mode": list(out["mode"]),
                    "gen_ids": out["gen_ids"].detach().cpu(),
                    "gen_lens": out["gen_lens"].detach().cpu(),
                }
            )
            return out

        lb = {
            "broca": v46.base,
            "length_predictor": v46.length_predictor,
            "stats": stats,
            "config": {"warm_start_t": 0.35, "max_canvas_len": 12, "canvas_margin": 2},
            "pca": self.pca,
            "v46_model": v46,
            "v46_zh_k128_mode": "exact",
            "v46_prior_weight": 0.1,
        }

        prompts = ["什么是哈希表？", "What is the boiling point of water?"]
        with (
            mock.patch.object(v46.gate, "route", return_value=gate_decision),
            mock.patch.object(v46, "sample_beats", side_effect=_spy_sample_beats),
            mock.patch.object(
                sys.modules["model.phase5_v6_reasoning_deltanet"],
                "sample_simplex_best_of_k_p1",
                side_effect=AssertionError("Fallback v4.3 sampler must not run when v46_model is mounted"),
            ),
        ):
            roll = planner.rollout_reasoning_closed_loop(
                prompt_texts=prompts,
                left_brain_bundle=lb,
                encoder=self.encoder,
                tokenizer=self.char_tok,
                force_zero_think=True,
                max_ans_sentences=2,
                max_ans_beats_per_sent=1,
                max_ans_total_beats=2,
                beat_stop_threshold=0.0,
                turn_stop_threshold=1.1,
                k_simplex_candidates=2,
                num_rounds=1,
                ode_steps_per_round=2,
                flow_steps=2,
                deterministic_right_brain=True,
                coarse_proj_k=128,
                coarse_pi_threshold=1.1,  # force all beats to be coarse free-gen
                seed=42,
            )

        self.assertEqual(len(captured_calls), 2)
        self.assertEqual(len(roll["beat_traces"]), 2)
        for call, tr in zip(captured_calls, roll["beat_traces"]):
            # Automatic LangGateV46 routing (is_en=None forwarded)
            self.assertIsNone(call["is_en_arg"])
            # ZH k=128 defaults to zh_exact (k_mode=0), EN coarse keeps k_mode=1
            self.assertEqual(call["k_mode"], [0, 1])
            self.assertEqual(call["route"], [False, True])
            self.assertEqual(call["mode"], ["zh_exact", "en"])
            # External char-ID contract (< 8000) strictly maintained
            self.assertTrue(bool((call["gen_ids"] >= 0).all()))
            self.assertTrue(bool((call["gen_ids"] < self.char_tok.vocab_size).all()))
            # Trace exposes v46_route / v46_mode
            self.assertEqual(tr["v46_route"], [False, True])
            self.assertEqual(tr["v46_mode"], ["zh_exact", "en"])
            self.assertTrue(bool(torch.isfinite(tr["rt_cos"]).all()))

    # ------------------------------------------------------------------
    # 2. v46_zh_k128_mode='exact' vs 'coarse' & k=64 coarse routing
    # ------------------------------------------------------------------
    def test_2_zh_k128_mode_exact_vs_coarse_and_k64_coarse(self) -> None:
        planner = _make_tiny_v63_planner(d_z=self.d_z)
        v46, _, stats = _make_mounted_v46(self.char_tok, d_z=self.d_z, d_model=self.d_model)

        # Perturb coarse_lora.B so zh_coarse is measurably different from zh_exact if activated
        with torch.no_grad():
            for _, p in v46._lora_params("coarse_lora"):
                if p.ndim == 2:
                    p.fill_(0.25)

        def _run_with(zh_k128_mode: str, coarse_k: int) -> List[Dict[str, Any]]:
            seen: List[Dict[str, Any]] = []
            orig = v46.sample_beats

            def _spy(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                out = orig(*args, **kwargs)
                seen.append({"k_mode": kwargs["k_mode"].detach().cpu().tolist(), "mode": list(out["mode"])})
                return out

            lb = {
                "broca": v46.base,
                "length_predictor": v46.length_predictor,
                "stats": stats,
                "config": {"warm_start_t": 0.35, "max_canvas_len": 12, "canvas_margin": 2},
                "pca": self.pca,
                "v46_model": v46,
                "v46_zh_k128_mode": zh_k128_mode,
            }
            with mock.patch.object(v46, "sample_beats", side_effect=_spy):
                planner.rollout_reasoning_closed_loop(
                    prompt_texts=["什么是哈希表？", "What is water?"],
                    left_brain_bundle=lb,
                    encoder=self.encoder,
                    tokenizer=self.char_tok,
                    force_zero_think=True,
                    max_ans_sentences=1,
                    max_ans_beats_per_sent=1,
                    max_ans_total_beats=1,
                    k_simplex_candidates=1,
                    num_rounds=1,
                    ode_steps_per_round=2,
                    flow_steps=2,
                    deterministic_right_brain=True,
                    coarse_proj_k=coarse_k,
                    coarse_pi_threshold=1.1,
                    v46_is_en=torch.tensor([False, True], dtype=torch.bool),
                    seed=77,
                )
            return seen

        # k=128 + exact -> ZH uses zh_exact (k_mode=0), EN stays coarse (k_mode=1)
        res_exact_128 = _run_with("exact", 128)
        self.assertEqual(res_exact_128[0]["k_mode"], [0, 1])
        self.assertEqual(res_exact_128[0]["mode"], ["zh_exact", "en"])

        # k=128 + coarse -> ZH uses zh_coarse (k_mode=1), EN stays coarse (k_mode=1)
        res_coarse_128 = _run_with("coarse", 128)
        self.assertEqual(res_coarse_128[0]["k_mode"], [1, 1])
        self.assertEqual(res_coarse_128[0]["mode"], ["zh_coarse", "en"])

        # k=64 + exact -> k < 128 automatically enables zh_coarse per #128 finding (+0.0231)
        res_exact_64 = _run_with("exact", 64)
        self.assertEqual(res_exact_64[0]["k_mode"], [1, 1])
        self.assertEqual(res_exact_64[0]["mode"], ["zh_coarse", "en"])

    # ------------------------------------------------------------------
    # 3. Clean fallback when v46_model is None
    # ------------------------------------------------------------------
    def test_3_fallback_when_v46_model_is_none(self) -> None:
        planner = _make_tiny_v63_planner(d_z=self.d_z)
        broca, len_pred, stats = _make_tiny_broca_and_len(
            d_z=self.d_z, d_model=self.d_model, vocab_size=self.char_tok.vocab_size
        )
        lb = {
            "broca": broca,
            "length_predictor": len_pred,
            "stats": stats,
            "config": {"warm_start_t": 0.35, "max_canvas_len": 12, "canvas_margin": 2},
            "pca": self.pca,
        }
        orig_v43 = sys.modules["model.phase5_v6_reasoning_deltanet"].sample_simplex_best_of_k_p1
        n_calls = 0

        def _spy_v43(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            nonlocal n_calls
            n_calls += 1
            return orig_v43(*args, **kwargs)

        with mock.patch.object(
            sys.modules["model.phase5_v6_reasoning_deltanet"],
            "sample_simplex_best_of_k_p1",
            side_effect=_spy_v43,
        ):
            roll = planner.rollout_reasoning_closed_loop(
                prompt_texts=["什么是哈希表？"],
                left_brain_bundle=lb,
                encoder=self.encoder,
                tokenizer=self.char_tok,
                force_zero_think=True,
                max_ans_sentences=1,
                max_ans_beats_per_sent=1,
                max_ans_total_beats=1,
                k_simplex_candidates=1,
                num_rounds=1,
                ode_steps_per_round=2,
                flow_steps=2,
                deterministic_right_brain=True,
                coarse_proj_k=128,
                seed=55,
            )
        self.assertEqual(n_calls, 1)
        self.assertNotIn("v46_route", roll["beat_traces"][0])
        self.assertNotIn("v46_mode", roll["beat_traces"][0])

    # ------------------------------------------------------------------
    # 4. attach_v46_cartridge_if_configured: CLI, no-op, error guards & round-trip
    # ------------------------------------------------------------------
    def test_4_attach_v46_cartridge_cli_noop_roundtrip_and_error_guards(self) -> None:
        # 4a. Default CLI args + no-op when omitted
        args_default = train_v6.parse_args(["--p1_ckpt", "p1.pt", "--p4_ckpt", "p4.sf"])
        self.assertIsNone(args_default.v46_adapters_path)
        self.assertIsNone(args_default.v46_cartridge_dir)
        self.assertEqual(args_default.v46_zh_k128_mode, "exact")
        self.assertEqual(args_default.v46_lora_r, 16)
        self.assertAlmostEqual(args_default.v46_lora_alpha, 16.0, places=6)
        self.assertAlmostEqual(args_default.v46_prior_weight, 0.1, places=6)

        broca, len_pred, stats = _make_tiny_broca_and_len(
            d_z=self.d_z, d_model=self.d_model, vocab_size=self.char_tok.vocab_size
        )
        lb_noop: Dict[str, Any] = {"broca": broca, "length_predictor": len_pred, "stats": stats}
        res_noop = train_v6.attach_v46_cartridge_if_configured(
            lb_noop, args_default, torch.device("cpu")
        )
        self.assertIsNone(res_noop)
        self.assertNotIn("v46_model", lb_noop)

        # 4b. Error guards for missing adapters path / missing cartridge dir
        args_bad_adap = train_v6.parse_args(
            ["--p1_ckpt", "p1.pt", "--p4_ckpt", "p4.sf", "--v46_adapters_path", "/nonexistent/v46.safetensors"]
        )
        with self.assertRaises(FileNotFoundError):
            train_v6.attach_v46_cartridge_if_configured(lb_noop, args_bad_adap, torch.device("cpu"))

        args_bad_cart = train_v6.parse_args(
            ["--p1_ckpt", "p1.pt", "--p4_ckpt", "p4.sf", "--v46_cartridge_dir", "/nonexistent/cart_dir"]
        )
        with self.assertRaises(FileNotFoundError):
            train_v6.attach_v46_cartridge_if_configured(lb_noop, args_bad_cart, torch.device("cpu"))

        # 4c. Save tiny cartridge + v4.6 adapter weights, then reload via attach_v46_cartridge_if_configured
        v46_src, cart_src, _ = _make_mounted_v46(
            self.char_tok, d_z=self.d_z, d_model=self.d_model, lora_r=4, lora_alpha=8.0
        )
        with torch.no_grad():
            v46_src.gate.proj.bias.copy_(torch.tensor([-0.3, 0.7]))

        with tempfile.TemporaryDirectory() as td:
            cart_dir = os.path.join(td, "en_cart")
            adap_path = os.path.join(td, "v46_adapters.safetensors")
            cart_src.save(cart_dir)
            v46_src.save_adapter_weights(adap_path)

            # Guard: has_en=True adapter without --v46_cartridge_dir raises FileNotFoundError
            args_missing_cart = train_v6.parse_args(
                ["--p1_ckpt", "p1.pt", "--p4_ckpt", "p4.sf", "--v46_adapters_path", adap_path, "--v46_lora_r", "4"]
            )
            with self.assertRaises(FileNotFoundError):
                train_v6.attach_v46_cartridge_if_configured(
                    lb_noop, args_missing_cart, torch.device("cpu")
                )

            # Full mount round-trip
            args_full = train_v6.parse_args(
                [
                    "--p1_ckpt", "p1.pt",
                    "--p4_ckpt", "p4.sf",
                    "--v46_adapters_path", adap_path,
                    "--v46_cartridge_dir", cart_dir,
                    "--v46_zh_k128_mode", "coarse",
                    "--v46_lora_r", "4",
                    "--v46_lora_alpha", "8.0",
                    "--v46_prior_weight", "0.25",
                ]
            )
            broca_fresh, len_fresh, stats_fresh = _make_tiny_broca_and_len(
                d_z=self.d_z, d_model=self.d_model, vocab_size=self.char_tok.vocab_size
            )
            lb_mount: Dict[str, Any] = {
                "broca": broca_fresh,
                "length_predictor": len_fresh,
                "stats": stats_fresh,
                "config": {},
            }
            mounted = train_v6.attach_v46_cartridge_if_configured(
                lb_mount, args_full, torch.device("cpu")
            )
            self.assertIsNotNone(mounted)
            self.assertIs(lb_mount["v46_model"], mounted)
            self.assertEqual(lb_mount["v46_zh_k128_mode"], "coarse")
            self.assertAlmostEqual(lb_mount["v46_prior_weight"], 0.25, places=6)
            self.assertTrue(mounted.en_available)
            self.assertFalse(mounted.training)
            self.assertTrue(all(not p.requires_grad for p in mounted.parameters()))
            self.assertTrue(
                torch.allclose(mounted.gate.proj.bias, torch.tensor([-0.3, 0.7]), atol=1e-6)
            )


if __name__ == "__main__":
    unittest.main()
