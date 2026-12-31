"""CPU-only unit & synthetic end-to-end tests for Stage 2A Bilingual Concept Cartridge (#134).

Fast (< 5s on CPU), zero HuggingFace model load, zero network access, zero Metal/MPS dependency:
  1. `test_01_zero_residual_atomic_bpe_anchor_and_multipiece_composition`:
     - Verifies `is_single_atomic_piece == True` outputs bit-exact `c_base_64` (`max_err < 1e-6`)
       both before and after training, with zero gradients leaking from atomic words into
       `ENBPEConstituentComposer`.
     - Verifies multi-piece words (`['com', 'forts']`, `['pra', 'ises']`) and multi-word alphanumeric
       IDs (`'Gateway Lyra'`) receive non-zero composer gradients and converge to `cos > 0.98` on
       synthetic subword composition targets.
  2. `test_02_zh_ridge_init_and_embedded_ascii_identifier_lock`:
     - Verifies `SonarConceptBasis` registers per-language bare-span centroids `mu_sonar_zh` and
       `mu_sonar_en` (plus telemetry `mu_sonar = 0.5 * (mu_zh + mu_en)`) and preserves bit-exact
       `F.normalize(project_256(z, is_zh=...)[:, :64]) == project_64(z, is_zh=...)`.
     - Verifies closed-form FP64 Ridge initialization (`fit_ridge_init`, `lam=50.0`) immediately
       lowers MSE vs random init on synthetic ZH features and step-0 matches exact Ridge optimum.
     - Verifies `"网关Lyra"` and `"Gateway Lyra"` share the exact mounted `"lyra"` BPE vector
       (`max_err < 1e-6`) and lock together over distractor `"Gateway Kronos"` zero-shot.
  3. `test_03_strict_132_blacklist_on_wild_zh_and_en_miners`:
     - Mixes `#132` `T1..T5` benchmark sentences, substrings, and inflected words with clean wild
       ZH/EN strings and verifies 100% of `#132` items are rejected (`0` leakage).
  4. `test_04_end_to_end_synthetic_stage2a_pipeline`:
     - Runs full offline `sonar_stage2a_cache.pt` build, stale-fingerprint invalidation, & reload ->
       Stage 2A distillation -> `P1UGRoleFrameEncoder` attach -> Gate A + Gate B ->
       `stage2a_report.{json,md}` generation with `StubSonarTeacher`, synthetic `AlphaBPECartridge`,
       and tiny `HolographicCharEncoderV3CUDA`.
  5. `test_05_per_language_sonar_basis_prevents_antipodal_offset_collapse` (Rework Bug 1 Regression):
     - Verifies that under realistic bare-span language offsets (`cos(mu_zh, mu_en) ~ 0.70`),
       per-language centered `SonarConceptBasis` preserves high `paired_proj64_cos >= 0.55` (whereas
       shared-midpoint centering collapses) and maintains bit-exact atomic 1-piece EN BPE equivalence
       (`max_err < 1e-6`).
  6. `test_06_stiefel_orthonormal_ste_proj_and_bounded_ste_gradients` (Rework Bug 2 Regression):
     - Verifies `calibrate_ste_bridge_to_concept_head` projects rank-deficient rectangular Ridge
       weights onto the row-orthonormal Stiefel manifold (`||W @ W.T - I_64||_max < 1e-5`) and
       `_compute_soft_ste_concepts` keeps STE gradients strictly finite and bounded even under
       near-zero pooled vector cancellation (`||pooled|| -> 0`), restoring `#133` cleanly on detach.
  7. `test_07_autonomous_syntax_then_zeroshot_cartridge_hot_mount` (Run-2 Decoupling Regression):
     - Verifies hot-mounting `MountableBilingualConceptHead` zero-shot onto an autonomously trained
       `P1UGRoleFrameEncoder` leaves Pass-1 (`tok_role_logits`, `clause_head_logits`,
       `frame_polarity`, `h_sub`) bit-identical (`max_abs_diff == 0.0`) while immediately switching
       Pass-2 `frames` (`PRED/ARG0/ARG1` `64-D` slots) and `embed_span_id_sequences` to the mounted
       bilingual concept cartridge (and preserving pristine frozen `P1 v3` span features).
  8. `test_08_char_to_bpe_word_atomicity_space_preservation_and_punct_trim` (Run-3 Span Bridge):
     - Verifies non-adjacent ASCII words (`"red"` + `' '` + `"fox"`) reconstruct `"red fox"` (never
       glued `"redfox"`), mid-word split logits pool across `[A-Za-z0-9]+` words (`"fox"` + `"hunter"`,
       never `"fo"` + `"xhunter"`), leading oblique prepositions (`"to Vault Delta"`, `"by the hunter"`)
       strip cleanly, and `"；化学导师"` / `"催化小组。"` yield bit-identical (`max_err == 0.0`) `64-D`
       vectors to `"化学导师"` / `"催化小组"`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from typing import Any
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.zgod_chomsky_129 import p1_ug_role_frame_model as ug_mod
from experiments.zgod_chomsky_129 import p1v3_crosslingual_proposition_probe as probe132
from experiments.zgod_chomsky_129 import verify_p1_ug_prototype as verify133

try:
    import experiments.zgod_chomsky_129.bilingual_concept_cartridge_task_134 as cart_mod
except ImportError:
    import experiments.zgod_chomsky_129.bilingual_concept_cartridge as cart_mod

try:
    import experiments.zgod_chomsky_129.verify_stage2a_concept_cartridge_task_134 as verify2a_mod
except ImportError:
    import experiments.zgod_chomsky_129.verify_stage2a_concept_cartridge as verify2a_mod

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import pack_id_sequences


def _get_scratch_base() -> str | None:
    env_dir = os.environ.get("ANTIGRAVITY_SCRATCH_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    brain_root = "/Users/kael/.gemini/antigravity/brain/ca3cad21-df0d-45ad-b1ef-04455dd216af"
    if os.path.isdir(brain_root):
        sb = os.path.join(brain_root, "scratch")
        os.makedirs(sb, exist_ok=True)
        return sb
    return None


def _assert_all_numbers_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise AssertionError(f"Non-finite numeric value at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, path=f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_numbers_finite(v, path=f"{path}[{idx}]")
        return


class TestStage2AConceptCartridge134(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = CharTokenizer()
        clean_beats = [
            "talented sculptors polished warm marble pillars carefully",
            "brass pendulums oscillate steadily during thermal calibration",
            "ceramic resistors regulated voltage fluctuations smoothly",
            "rotating flywheels stabilized mechanical bearings reliably",
            "optical spectrometers recorded ultraviolet emissions accurately",
            "compact centrifuges separated dense emulsions rapidly",
        ] * 12
        cls.cartridge = cart_mod.build_synthetic_bpe_cartridge(
            prior_sentences=clean_beats,
            char_tok=cls.tokenizer,
        )

    def _make_tiny_backbone(
        self,
        seed: int = 13401,
        d_model: int = 64,
        z_dim: int = 64,
        n_layers: int = 6,
        num_slots: int = 8,
    ) -> HolographicCharEncoderV3CUDA:
        torch.manual_seed(seed)
        return HolographicCharEncoderV3CUDA(
            vocab_size=8000,
            d_model=d_model,
            n_heads=4,
            n_layers=n_layers,
            z_dim=z_dim,
            d_sub=32,
            num_slots=num_slots,
            slot_code_dim=16,
        ).eval()

    def test_01_zero_residual_atomic_bpe_anchor_and_multipiece_composition(self) -> None:
        torch.manual_seed(13411)
        backbone = self._make_tiny_backbone(seed=13411)
        stub_sonar = cart_mod.StubSonarTeacher(hidden_size=256, seed=13412)
        basis = cart_mod.SonarConceptBasis(d_sonar=256, basis_dim=256, concept_dim=64)

        stub_sonar.src_lang = "zho_Hans"
        sample_zh, _, _ = stub_sonar.encode_texts(["面包师", "木匠", "水獭", "棱镜"])
        stub_sonar.src_lang = "eng_Latn"
        sample_en, _, _ = stub_sonar.encode_texts(["baker", "carpenter", "otter", "prism"])
        basis.fit(sample_zh, sample_en)

        pieces_e, _, _ = stub_sonar.encode_texts(self.cartridge.pieces)
        piece_256 = basis.project_256(pieces_e, is_zh=False)

        head = cart_mod.MountableBilingualConceptHead(
            cartridge=self.cartridge,
            piece_sonar_256=piece_256,
            d_model=64,
            z_span_dim=64,
            d_comp=64,
            comp_heads=4,
            comp_layers=2,
            zh_hidden_dim=128,
            dropout=0.0,
        )

        # Verify piece segmentation: atomic 1-piece vs multi-piece vs multi-word alphanumeric ID
        atomic_texts = ["hunter", "fox", "knight", "invites"]
        multi_texts = ["comforts", "praises", "Gateway Lyra", "acid solution", "hunter2"]

        tok_atomic = head.tokenize_en_spans_to_bpe(atomic_texts)
        self.assertTrue(bool(tok_atomic["is_single_atomic_piece"].all().item()))

        # Confirm 'comforts' and 'praises' split into >= 2 subword pieces
        comforts_pieces = [
            self.cartridge.id_to_string(eid)
            for eid in self.cartridge._encode_lower_word("comforts")
        ]
        praises_pieces = [
            self.cartridge.id_to_string(eid)
            for eid in self.cartridge._encode_lower_word("praises")
        ]
        self.assertGreaterEqual(len(comforts_pieces), 2)
        self.assertGreaterEqual(len(praises_pieces), 2)

        tok_multi = head.tokenize_en_spans_to_bpe(multi_texts)
        self.assertFalse(bool(tok_multi["is_single_atomic_piece"].any().item()))

        def _pack_ids(texts: list[str]) -> torch.Tensor:
            seqs = [
                verify133.encode_ug_text_ids(
                    t, self.tokenizer, vocab_size=8000, pad_id=backbone.pad_token_id
                )
                for t in texts
            ]
            ids, _ = pack_id_sequences(
                seqs, max_len=max(len(s) for s in seqs), pad_id=backbone.pad_token_id
            )
            return ids

        # 1. Atomic words MUST output bit-exact `c_base_64` (`max_err < 1e-6`) & zero composer grads
        head.train()
        head.zero_grad(set_to_none=True)
        atomic_ids = _pack_ids(atomic_texts)
        atomic_out = head(atomic_ids, atomic_texts, backbone)
        max_atomic_err_init = float((atomic_out - tok_atomic["c_base_64"]).abs().max().item())
        self.assertLess(max_atomic_err_init, 1e-6)

        g_target = torch.Generator().manual_seed(13413)
        rand_atomic_tgt = F.normalize(
            torch.randn((len(atomic_texts), 64), generator=g_target), dim=-1
        )
        atomic_loss = (1.0 - (atomic_out * rand_atomic_tgt).sum(dim=-1)).mean()
        self.assertFalse(atomic_loss.requires_grad)

        # Also verify mixed batch `[atomic, multi-piece]` keeps atomic row bit-exact & zero-grad
        mixed_texts = ["hunter", "comforts"]
        mixed_ids = _pack_ids(mixed_texts)
        mixed_out = head(mixed_ids, mixed_texts, backbone)
        self.assertLess(
            float((mixed_out[0] - tok_atomic["c_base_64"][0]).abs().max().item()), 1e-6
        )
        head.zero_grad(set_to_none=True)
        (mixed_out[0] * rand_atomic_tgt[0]).sum().backward()
        self.assertAlmostEqual(
            float(head.en_composer.composer_gate.grad.abs().item()), 0.0, places=9
        )

        # 2. Multi-piece words & alphanumeric IDs MUST receive non-zero composer gradients & fit > 0.98
        comp_texts = ["comforts", "praises", "Gateway Lyra", "acid solution"]
        comp_ids = _pack_ids(comp_texts)
        comp_p1 = cart_mod.extract_frozen_p1v3_span_features(backbone, comp_ids)
        comp_bpe = head.tokenize_en_spans_to_bpe(comp_texts)

        synth_targets = F.normalize(torch.randn((len(comp_texts), 64), generator=g_target), dim=-1)

        head.zero_grad(set_to_none=True)
        pred0, _ = head.forward_en_from_features(comp_bpe, comp_p1["feat_en_summary"])
        loss0 = (1.0 - (pred0 * synth_targets).sum(dim=-1)).mean()
        loss0.backward()

        self.assertIsNotNone(head.en_composer.composer_gate.grad)
        self.assertGreater(float(head.en_composer.composer_gate.grad.abs().item()), 0.0)
        p1_sum_grads = [
            float(p.grad.norm().item())
            for p in head.en_composer.p1_summary_proj.parameters()
            if p.grad is not None
        ]
        self.assertGreater(len(p1_sum_grads), 0)
        self.assertGreater(max(p1_sum_grads), 0.0)

        opt = torch.optim.AdamW(head.en_composer.parameters(), lr=1.5e-2, weight_decay=1e-4)
        for _ in range(90):
            opt.zero_grad(set_to_none=True)
            pred_step, _ = head.forward_en_from_features(comp_bpe, comp_p1["feat_en_summary"])
            l_step = (1.0 - (pred_step * synth_targets).sum(dim=-1)).mean()
            l_step.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            pred_final, _ = head.forward_en_from_features(comp_bpe, comp_p1["feat_en_summary"])
            mean_comp_cos = float((pred_final * synth_targets).sum(dim=-1).mean().item())
            atomic_after = head(atomic_ids, atomic_texts, backbone)
            max_atomic_err_after = float(
                (atomic_after - tok_atomic["c_base_64"]).abs().max().item()
            )

        self.assertGreater(mean_comp_cos, 0.98)
        self.assertLess(max_atomic_err_after, 1e-6)

    def test_02_zh_ridge_init_and_embedded_ascii_identifier_lock(self) -> None:
        g = torch.Generator().manual_seed(13421)

        # (a) Verify SonarConceptBasis per-language centers & 256->64 slice exactness
        zh_raw = F.normalize(torch.randn((48, 128), generator=g) + 0.4, dim=-1)
        en_raw = F.normalize(torch.randn((48, 128), generator=g) - 0.2, dim=-1)
        basis = cart_mod.SonarConceptBasis(d_sonar=128, basis_dim=256, concept_dim=64)
        basis.fit(zh_raw, en_raw)

        expected_mu_zh = zh_raw.double().mean(0)
        expected_mu_en = en_raw.double().mean(0)
        expected_mu_shared = 0.5 * (expected_mu_zh + expected_mu_en)
        self.assertLess(float((basis.mu_sonar_zh.double() - expected_mu_zh).abs().max().item()), 1e-6)
        self.assertLess(float((basis.mu_sonar_en.double() - expected_mu_en).abs().max().item()), 1e-6)
        self.assertLess(float((basis.mu_sonar.double() - expected_mu_shared).abs().max().item()), 1e-6)

        q_vec = torch.randn((10, 128), generator=g)
        for is_zh_flag in (False, True):
            p256 = basis.project_256(q_vec, is_zh=is_zh_flag)
            p64 = basis.project_64(q_vec, is_zh=is_zh_flag)
            p64_from_slice = F.normalize(p256[:, :64], p=2, dim=-1, eps=1e-8)
            self.assertLess(float((p64 - p64_from_slice).abs().max().item()), 1e-6)

        # (b) Verify FP64 Ridge initialization immediately lowers MSE vs random init & step-0 exactness
        feat_dim = 192
        true_w = torch.randn((feat_dim, 64), generator=g) * (feat_dim ** -0.5)
        x_all = torch.randn((220, feat_dim), generator=g)
        y_all = F.normalize(x_all @ true_w + 0.12 * torch.randn((220, 64), generator=g), dim=-1)
        x_tr, y_tr = x_all[:170], y_all[:170]
        x_va, y_va = x_all[170:], y_all[170:]

        adapter = cart_mod.ZHConstituentAdapter(
            feat_dim=feat_dim, concept_dim=64, hidden_dim=128, dropout=0.1
        ).eval()
        with torch.no_grad():
            pred_rand_tr = adapter(x_tr)
            pred_rand_va = adapter(x_va)
            mse_rand_tr = float(((pred_rand_tr - y_tr) ** 2).mean().item())
            mse_rand_va = float(((pred_rand_va - y_va) ** 2).mean().item())

        ridge_info = adapter.fit_ridge_init(x_tr, y_tr, lam=50.0)
        with torch.no_grad():
            pred_ridge_tr = adapter(x_tr)
            pred_ridge_va = adapter(x_va)
            mse_ridge_tr = float(((pred_ridge_tr - y_tr) ** 2).mean().item())
            mse_ridge_va = float(((pred_ridge_va - y_va) ** 2).mean().item())
            exact_lin = F.normalize(adapter.W_ridge(x_va), p=2, dim=-1, eps=1e-8)
            step0_res_diff = float((pred_ridge_va - exact_lin).abs().max().item())

        self.assertLess(mse_ridge_tr, 0.35 * mse_rand_tr)
        self.assertLess(mse_ridge_va, 0.45 * mse_rand_va)
        self.assertGreater(ridge_info["train_mean_cos"], 0.80)
        self.assertLess(step0_res_diff, 1e-6)

        # (c) Verify embedded ASCII identifier lock: `"网关Lyra"` <-> `"Gateway Lyra"`
        backbone = self._make_tiny_backbone(seed=13422)
        stub_sonar = cart_mod.StubSonarTeacher(
            hidden_size=256,
            concept_groups=[["网关", "gateway"], ["服务", "service"]],
            seed=13423,
        )
        basis256 = cart_mod.SonarConceptBasis(d_sonar=256, basis_dim=256, concept_dim=64)
        stub_sonar.src_lang = "zho_Hans"
        sz, _, _ = stub_sonar.encode_texts(["网关", "服务", "面包师", "木匠"])
        stub_sonar.src_lang = "eng_Latn"
        se, _, _ = stub_sonar.encode_texts(["gateway", "service", "baker", "carpenter"])
        pe, _, _ = stub_sonar.encode_texts(self.cartridge.pieces)
        basis256.fit(sz, torch.cat([se, pe], dim=0))
        head = cart_mod.MountableBilingualConceptHead(
            cartridge=self.cartridge,
            piece_sonar_256=basis256.project_256(pe, is_zh=False),
            d_model=64,
            z_span_dim=64,
            d_comp=64,
            zh_hidden_dim=128,
        ).eval()

        ascii_vecs, has_ascii = head.extract_embedded_ascii_bpe_64(
            ["网关Lyra", "服务Atlas", "面包师"]
        )
        self.assertEqual(has_ascii.tolist(), [True, True, False])
        lyra_bpe = head.tokenize_en_spans_to_bpe(["Lyra"])["c_base_64"][0]
        atlas_bpe = head.tokenize_en_spans_to_bpe(["Atlas"])["c_base_64"][0]
        self.assertLess(float((ascii_vecs[0] - lyra_bpe).abs().max().item()), 1e-6)
        self.assertLess(float((ascii_vecs[1] - atlas_bpe).abs().max().item()), 1e-6)

        test_spans = ["网关Lyra", "Gateway Lyra", "Gateway Kronos", "服务Atlas", "Service Atlas"]
        seqs = [
            verify133.encode_ug_text_ids(
                s, self.tokenizer, vocab_size=8000, pad_id=backbone.pad_token_id
            )
            for s in test_spans
        ]
        ids, _ = pack_id_sequences(
            seqs, max_len=max(len(s) for s in seqs), pad_id=backbone.pad_token_id
        )
        with torch.no_grad():
            embs = head(ids, test_spans, backbone)
            cos_lyra_match = float(F.cosine_similarity(embs[0:1], embs[1:2]).item())
            cos_lyra_kronos = float(F.cosine_similarity(embs[0:1], embs[2:3]).item())
            cos_atlas_match = float(F.cosine_similarity(embs[3:4], embs[4:5]).item())
            cos_atlas_lyra = float(F.cosine_similarity(embs[3:4], embs[1:2]).item())

        self.assertGreater(cos_lyra_match, cos_lyra_kronos + 0.10)
        self.assertGreater(cos_atlas_match, cos_atlas_lyra + 0.10)

    def test_03_strict_132_blacklist_on_wild_zh_and_en_miners(self) -> None:
        blacklist = verify133.build_132_hard_blacklist(tokenizer=self.tokenizer)
        self.assertGreaterEqual(len(blacklist["sentences_norm"]), 2300)
        self.assertGreaterEqual(len(blacklist["zh_all_content"]), 320)
        self.assertGreaterEqual(len(blacklist["en_content_words"]), 350)

        mixed_prior_beats = [
            "the hunter chases the fox across the ridge",
            "brave hunters chased wild foxes yesterday",
            "the knight defeats the swordsman near Gateway Lyra",
            "Service Atlas connects to Broker Nova",
            "skilled sculptors polished warm marble pillars carefully",
            "brass pendulums oscillate steadily during thermal calibration",
            "ceramic resistors regulated voltage fluctuations smoothly",
        ] * 10
        mixed_cart = cart_mod.build_synthetic_bpe_cartridge(
            prior_sentences=mixed_prior_beats,
            char_tok=self.tokenizer,
        )

        with tempfile.TemporaryDirectory(dir=_get_scratch_base()) as tmp_d:
            mixed_jsonl = os.path.join(tmp_d, "mixed_wild_and_132.jsonl")
            records = [
                # Exact #132 T1..T4 sentences (MUST be 100% rejected)
                {"target_text": probe132.T1_XLING_ROLE_FAMILIES[0]["Z_AB"]},
                {"target_text": probe132.T1_XLING_ROLE_FAMILIES[0]["E_AB"]},
                {"target_text": probe132.T1_XLING_ROLE_FAMILIES[16]["Z_AB"]},
                {"target_text": probe132.T2_VOICE_FAMILIES[0]["Z_bei_AB"]},
                {"target_text": probe132.T3_NEG_FAMILIES[0]["Z_dneg"]},
                {"target_text": probe132.T3_NEG_FAMILIES[0]["E_neg"]},
                {"target_text": probe132.T4_BINDING_FAMILIES[0]["Z_orig"]},
                {"target_text": probe132.T4_BINDING_FAMILIES[0]["E_orig"]},
                # Wild sentences embedding #132 entities/verbs/stems (MUST be rejected)
                {"target_text": "森林里的猎人正在休息，远处的狐狸跑过小溪。"},
                {"target_text": "网关Kronos在凌晨完成了配置更新。"},
                {
                    "prompt_text": "The brave hunters tracked foxes;",
                    "ans_sents": ["Gateway Lyra restarted."],
                },
                # Clean zero-leakage ZH & EN sentences (MUST be retained)
                {"target_text": "清晨的春风拂过宁静的山岗，水獭潜入清澈溪流。"},
                {"target_text": "精密的黄铜摆锤在真空腔室中平稳摆动。"},
                {
                    "prompt_text": "Talented sculptors polished warm marble pillars.",
                    "ans_sents": ["Ceramic resistors regulated voltage fluctuations reliably."],
                },
            ]
            with open(mixed_jsonl, "w", encoding="utf-8") as fw:
                for rec in records:
                    fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

            bank = verify2a_mod.build_stage2a_distillation_bank(
                cartridge=mixed_cart,
                blacklist=blacklist,
                corpus_paths=[mixed_jsonl],
                target_zh_spans=500,
                target_en_multipiece=200,
                target_en_atomic=100,
                target_en_phrases=100,
                include_133_concepts=True,
            )

        self.assertTrue(bank["audit"]["passed"])
        self.assertGreater(bank["zh_mined"]["rejected_blacklist_count"], 0)
        self.assertGreater(bank["en_mined"]["rejected_blacklist_count"], 0)

        zh_all = bank["zh_mined"]["all_spans"]
        en_all = bank["en_mined"]["all_spans"]
        en_lower_tokens = {
            w.lower() for sp in en_all for w in verify2a_mod._EN_ALNUM_TOKEN_RE.findall(sp.lower())
        }

        for forbidden_zh in ("猎人", "狐狸", "追赶", "网关Lyra", "网关Kronos", "服务Atlas"):
            self.assertFalse(
                any(forbidden_zh in s for s in zh_all), msg=f"Leaked ZH: {forbidden_zh}"
            )
        for forbidden_en in (
            "hunter",
            "hunters",
            "fox",
            "foxes",
            "chases",
            "chased",
            "lyra",
            "atlas",
            "kronos",
        ):
            self.assertNotIn(forbidden_en, en_lower_tokens, msg=f"Leaked EN: {forbidden_en}")

        self.assertTrue(any("春风" in s or "黄铜摆锤" in s for s in bank["zh_mined"]["wild_spans"]))
        self.assertTrue(
            any(
                "marble" in s.lower() or "voltage" in s.lower() or "sculptors" in s.lower()
                for s in en_all
            )
        )

        # Deliberate leak injection must raise AssertionError
        with self.assertRaises(AssertionError):
            verify2a_mod.audit_stage2a_distillation_bank(
                zh_spans=list(zh_all) + ["森林里的猎人"],
                en_spans=en_all,
                blacklist=blacklist,
            )
        with self.assertRaises(AssertionError):
            verify2a_mod.audit_stage2a_distillation_bank(
                zh_spans=zh_all,
                en_spans=list(en_all) + ["Gateway Lyra"],
                blacklist=blacklist,
            )

    def test_04_end_to_end_synthetic_stage2a_pipeline(self) -> None:
        t0 = time.time()
        backbone = self._make_tiny_backbone(seed=13441, n_layers=4, num_slots=4)
        synth_cart = self.cartridge
        concept_groups = [
            [r["zh"], r["en"]] for r in verify2a_mod.collect_133_bilingual_concept_pairs()
        ]
        stub_sonar = cart_mod.StubSonarTeacher(
            hidden_size=256,
            concept_groups=concept_groups,
            seed=13442,
        )

        with tempfile.TemporaryDirectory(dir=_get_scratch_base()) as tmp_root:
            cache_dir = os.path.join(tmp_root, "cache")
            out_dir = os.path.join(tmp_root, "out")
            os.makedirs(cache_dir, exist_ok=True)
            # Pre-seed a stale v1 shared-center cache payload to verify automatic invalidation
            cache_file = os.path.join(cache_dir, verify2a_mod.CACHE_FILENAME)
            torch.save({"fingerprint": "stale_v1_shared_center_fingerprint"}, cache_file)

            wild_p = os.path.join(tmp_root, "wild_clean.jsonl")
            with open(wild_p, "w", encoding="utf-8") as fw:
                for line_txt in (
                    "清晨的春风拂过宁静的山岗，水獭潜入清澈溪流。",
                    "精密的黄铜摆锤在真空腔室中平稳摆动，飞轮保持恒定转速。",
                    "陶瓷电阻器平滑电压波动，光谱仪记录紫外光束。",
                    "离心机分离高密度乳液，蒸馏塔维持恒温平衡。",
                    "温润的晨曦照亮古老石桥，青苔铺满潮湿阶梯。",
                    "高山融雪汇入蜿蜒河道，松林缓冲凛冽秋风。",
                    "Talented sculptors polished warm marble pillars during calibration.",
                    "Ceramic resistors regulated voltage fluctuations inside vacuum chambers.",
                ):
                    fw.write(json.dumps({"target_text": line_txt}, ensure_ascii=False) + "\n")

            report = verify2a_mod.run_stage2a_pipeline(
                backbone=backbone,
                cartridge=synth_cart,
                tokenizer=self.tokenizer,
                device=torch.device("cpu"),
                out_dir=out_dir,
                cache_dir=cache_dir,
                corpus_paths=[wild_p],
                sonar_teacher=stub_sonar,
                ckpt_path="unit_test_synthetic_tiny",
                cartridge_desc="unit_test_synthetic_cartridge",
                global_step=0,
                target_zh_spans=240,
                target_en_multipiece=90,
                target_en_atomic=45,
                target_en_phrases=45,
                distill_steps=4,
                distill_batch_size=32,
                ug_steps=3,
                nat_steps=3,
                d_rel=64,
                d_comp=64,
                zh_hidden_dim=128,
                seed=134,
                log_every=0,
                t5_max_items_per_split=32,
            )
            elapsed = time.time() - t0
            self.assertLess(
                elapsed,
                5.0,
                msg=f"Synthetic Stage 2A CPU pipeline exceeded 5s budget ({elapsed:.2f}s)",
            )
            # Stale v1 cache MUST have missed and been overwritten cleanly
            self.assertFalse(report["meta"]["sonar_cache_hit"])

            # Verify offline SONAR v2 cache file exists and hits cleanly on reload
            self.assertTrue(os.path.isfile(cache_file))
            blacklist = verify133.build_132_hard_blacklist(tokenizer=self.tokenizer)
            bank_reload = verify2a_mod.build_stage2a_distillation_bank(
                cartridge=synth_cart,
                blacklist=blacklist,
                corpus_paths=[wild_p],
                target_zh_spans=240,
                target_en_multipiece=90,
                target_en_atomic=45,
                target_en_phrases=45,
            )
            reloaded_cache = verify2a_mod.build_or_load_sonar_stage2a_cache(
                cartridge=synth_cart,
                bank=bank_reload,
                device=torch.device("cpu"),
                cache_dir=cache_dir,
                sonar_teacher=stub_sonar,
            )
            self.assertTrue(reloaded_cache["cache_hit"])
            self.assertEqual(
                reloaded_cache.get("basis_version"), verify2a_mod.CACHE_BASIS_VERSION_TAG
            )

            _assert_all_numbers_finite(report)
            self.assertTrue(report["train133_zero_leakage_audit"]["passed"])
            self.assertTrue(report["distillation_bank_audit"]["passed"])
            self.assertLess(
                report["concept_distillation"]["atomic_zero_residual_max_err"], 1e-6
            )
            self.assertEqual(
                report["meta"]["arch_config"]["concept_head"], "MountableBilingualConceptHead"
            )
            self.assertTrue(report["meta"]["arch_config"]["concept_head_frozen"])
            self.assertEqual(
                report["ug_syntax_training"]["mounting_mode"],
                "autonomous_syntax_then_zeroshot_hot_mount",
            )
            self.assertEqual(report["ug_syntax_training"]["post_mount_syntax_steps"], 0)
            self.assertEqual(report["ug_syntax_training"]["ug_seed"], 133)
            self.assertAlmostEqual(
                report["ug_syntax_training"]["backbone_lr_scale"], 0.08, places=6
            )
            self.assertGreater(report["ug_syntax_training"]["pre_mount_span_cache_entries"], 0)
            self.assertLess(
                report["ug_syntax_training"]["ste_bridge"]["orthonormal_max_err"], 1e-5
            )
            self.assertGreater(report["ug_syntax_training"]["span_cache_entries"], 0)

            json_path = os.path.join(out_dir, "stage2a_report.json")
            md_path = os.path.join(out_dir, "stage2a_report.md")
            head_ckpt_path = os.path.join(out_dir, "stage2a_concept_head.pt")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))
            self.assertTrue(os.path.isfile(head_ckpt_path))

            en_act = report["gate_b_nat_realizer"]["single_clause_modes"]["EN_ACTIVE"]
            self.assertIn("agent_noun_acc", en_act)
            self.assertIn("patient_noun_acc", en_act)
            self.assertIn("verb_translation_acc", en_act)

            with open(md_path, "r", encoding="utf-8") as fm:
                md_text = fm.read()
            self.assertIn("SonarConceptBasis` v2", md_text)
            self.assertIn("Built-In Retrospective Check 1", md_text)
            self.assertIn("`#132` Frozen `P1 v3`", md_text)
            self.assertIn("`#133` P1-UG Run-2", md_text)
            self.assertIn("Verb Translation Acc", md_text)
            self.assertIn("Self-Critical Retrospective & Stage 2B Open-Domain Readiness Audit", md_text)

    def test_05_per_language_sonar_basis_prevents_antipodal_offset_collapse(self) -> None:
        """Regression test for Bug 1: per-language bare-span centering in `SonarConceptBasis`
        eliminates the shared-midpoint `+Delta / -Delta` antipodal language-ID collapse while
        preserving bit-exact atomic 1-piece English BPE equivalence (`max_err < 1e-6`).
        """
        g = torch.Generator().manual_seed(13451)
        d_sonar = 256
        n_fit = 280
        n_eval = 40
        n_pairs = n_fit + n_eval

        # Construct realistic bare-word geometry matching empirical MPS telemetry:
        #   cos(mu_zh, mu_en) ~ 0.707, raw paired cross-lingual cos ~ 0.68,
        #   power-law 140-D bilingual concept spectrum (so top-64 captures ~55% of concept variance
        #   while rank-1 antipodal `+/-Delta` captures 100% of language-ID offset in PC1 if uncentered).
        shared_dir = F.normalize(torch.randn((1, d_sonar), generator=g), dim=-1)
        lang_axis = torch.randn((1, d_sonar), generator=g)
        lang_axis = F.normalize(
            lang_axis - (lang_axis * shared_dir).sum(dim=-1, keepdim=True) * shared_dir,
            dim=-1,
        )

        k_concept = 140
        raw_sub = torch.randn((k_concept, d_sonar), generator=g)
        raw_sub = raw_sub - (raw_sub @ shared_dir.t()) * shared_dir
        raw_sub = raw_sub - (raw_sub @ lang_axis.t()) * lang_axis
        q_sub, _ = torch.linalg.qr(raw_sub.t(), mode="reduced")  # (256, 140)
        spec_weights = (torch.arange(1, k_concept + 1, dtype=torch.float32) + 6.0).pow(-0.65)
        weighted_coords = torch.randn((n_pairs, k_concept), generator=g) * spec_weights.unsqueeze(0)
        concept_coords = F.normalize(weighted_coords, dim=-1)
        concept_vecs = concept_coords @ q_sub.t()  # (N, 256) unit concept signal

        noise_zh = 0.42 * F.normalize(torch.randn((n_pairs, d_sonar), generator=g), dim=-1)
        noise_en = 0.42 * F.normalize(torch.randn((n_pairs, d_sonar), generator=g), dim=-1)

        zh_sonar = F.normalize(
            0.966 * shared_dir + 0.40 * lang_axis + 0.62 * concept_vecs + noise_zh,
            dim=-1,
        )
        en_sonar = F.normalize(
            0.966 * shared_dir - 0.40 * lang_axis + 0.62 * concept_vecs + noise_en,
            dim=-1,
        )

        mu_zh = zh_sonar.mean(dim=0)
        mu_en = en_sonar.mean(dim=0)
        raw_center_cos = float(F.cosine_similarity(mu_zh.unsqueeze(0), mu_en.unsqueeze(0)).item())
        raw_paired_cos = float((zh_sonar * en_sonar).sum(dim=-1).mean().item())
        self.assertTrue(0.65 <= raw_center_cos <= 0.76, msg=f"raw_center_cos={raw_center_cos:.4f}")
        self.assertTrue(0.60 <= raw_paired_cos <= 0.76, msg=f"raw_paired_cos={raw_paired_cos:.4f}")

        # Verify naive v1 shared-midpoint centering indeed injects antipodal +/-Delta collapse
        mu_shared = 0.5 * (mu_zh[:n_fit] if mu_zh.ndim > 1 else zh_sonar[:n_fit].mean(dim=0) + en_sonar[:n_fit].mean(dim=0))
        naive_joint = torch.cat(
            [zh_sonar[:n_fit] - mu_shared, en_sonar[:n_fit] - mu_shared], dim=0
        ).double()
        _, _, vh_naive = torch.linalg.svd(naive_joint, full_matrices=False)
        w64_naive = vh_naive[:64].float()
        zh_naive_64 = F.normalize((zh_sonar[n_fit:] - mu_shared) @ w64_naive.t(), dim=-1)
        en_naive_64 = F.normalize((en_sonar[n_fit:] - mu_shared) @ w64_naive.t(), dim=-1)
        naive_paired_cos = float((zh_naive_64 * en_naive_64).sum(dim=-1).mean().item())
        self.assertLess(naive_paired_cos, 0.30)

        # Now fit fixed v2 `SonarConceptBasis` (per-language bare-span centering)
        basis = cart_mod.SonarConceptBasis(d_sonar=d_sonar, basis_dim=256, concept_dim=64)
        tel = basis.fit(zh_sonar=zh_sonar[:n_fit], en_sonar=en_sonar[:n_fit])
        self.assertAlmostEqual(tel["zh_en_raw_mean_cos"], raw_center_cos, delta=0.03)

        # Evaluate on unseen held-out pairs [n_fit:]
        zh_ho = zh_sonar[n_fit:]
        en_ho = en_sonar[n_fit:]
        zh_64 = basis.project_64(zh_ho, is_zh=True)
        en_64 = basis.project_64(en_ho, is_zh=False)
        paired_proj64_cos = float((zh_64 * en_64).sum(dim=-1).mean().item())
        top1_acc = float(
            ((zh_64 @ en_64.t()).argmax(dim=-1) == torch.arange(n_eval)).float().mean().item()
        )

        self.assertGreaterEqual(
            paired_proj64_cos,
            0.55,
            msg=f"Expected paired_proj64_cos >= 0.55, got {paired_proj64_cos:.4f} (naive={naive_paired_cos:.4f})",
        )
        self.assertGreater(paired_proj64_cos, naive_paired_cos + 0.35)
        self.assertGreaterEqual(top1_acc, 0.95)

        # Verify 1-D boolean Tensor `is_zh` routing matches scalar `is_zh=True/False` bit-for-bit
        mixed_in = torch.cat([zh_ho[:6], en_ho[:6]], dim=0)
        mixed_mask = torch.tensor([True] * 6 + [False] * 6, dtype=torch.bool)
        mixed_64 = basis.project_64(mixed_in, is_zh=mixed_mask)
        mixed_256 = basis.project_256(mixed_in, is_zh=mixed_mask)
        expected_64 = torch.cat([zh_64[:6], en_64[:6]], dim=0)
        expected_256 = torch.cat(
            [basis.project_256(zh_ho[:6], is_zh=True), basis.project_256(en_ho[:6], is_zh=False)],
            dim=0,
        )
        self.assertLess(float((mixed_64 - expected_64).abs().max().item()), 1e-6)
        self.assertLess(float((mixed_256 - expected_256).abs().max().item()), 1e-6)

        # Verify bit-exact atomic 1-piece EN BPE equivalence through `MountableBilingualConceptHead`
        stub_sonar = cart_mod.StubSonarTeacher(hidden_size=d_sonar, seed=13452)
        stub_sonar.src_lang = "eng_Latn"
        pieces_raw, _, _ = stub_sonar.encode_texts(self.cartridge.pieces)
        piece_256 = basis.project_256(pieces_raw, is_zh=False)

        backbone = self._make_tiny_backbone(seed=13453)
        head = cart_mod.MountableBilingualConceptHead(
            cartridge=self.cartridge,
            piece_sonar_256=piece_256,
            d_model=64,
            z_span_dim=64,
            d_comp=64,
            zh_hidden_dim=128,
        ).eval()

        atomic_words = ["hunter", "fox", "knight", "invites"]
        raw_words_en, _, _ = stub_sonar.encode_texts(atomic_words)
        direct_sonar_64 = basis.project_64(raw_words_en, is_zh=False)

        seqs = [
            verify133.encode_ug_text_ids(
                w, self.tokenizer, vocab_size=8000, pad_id=backbone.pad_token_id
            )
            for w in atomic_words
        ]
        ids, _ = pack_id_sequences(
            seqs, max_len=max(len(s) for s in seqs), pad_id=backbone.pad_token_id
        )
        with torch.no_grad():
            head_atomic_64 = head(ids, atomic_words, backbone)

        for idx, w in enumerate(atomic_words):
            en_ids = self.cartridge._encode_lower_word(w)
            self.assertEqual(len(en_ids), 1)
            tbl_idx = int(en_ids[0] - cart_mod.N_SPECIAL) + 1
            slice_64 = F.normalize(head.piece_sonar_256[tbl_idx, :64], p=2, dim=-1, eps=1e-8)
            self.assertLess(
                float((slice_64 - direct_sonar_64[idx]).abs().max().item()), 1e-6
            )
            self.assertLess(
                float((head_atomic_64[idx] - direct_sonar_64[idx]).abs().max().item()), 1e-6
            )

    def test_06_stiefel_orthonormal_ste_proj_and_bounded_ste_gradients(self) -> None:
        """Regression test for Bug 2: `calibrate_ste_bridge_to_concept_head` projects rectangular
        rank-deficient Ridge weights onto the row-orthonormal Stiefel manifold (`W @ W.T = I_64`),
        and `_compute_soft_ste_concepts` bounds STE gradients cleanly even as `||pooled|| -> 0`.
        """
        # Use rectangular `d_model=128 > concept_dim=64` so `tok_ste_proj` is `(64, 128)` with
        # rank-deficient calibration spans (`N_sp < 128`), mirroring real P1 v3 `(64, 1024)`.
        backbone = self._make_tiny_backbone(seed=13461, d_model=128, z_dim=128)
        stub_sonar = cart_mod.StubSonarTeacher(hidden_size=256, seed=13462)
        basis = cart_mod.SonarConceptBasis(d_sonar=256, basis_dim=256, concept_dim=64)
        stub_sonar.src_lang = "zho_Hans"
        sz, _, _ = stub_sonar.encode_texts(["面包师", "木匠", "水獭", "追赶", "赞扬"])
        stub_sonar.src_lang = "eng_Latn"
        se, _, _ = stub_sonar.encode_texts(["baker", "carpenter", "otter", "chases", "praises"])
        basis.fit(sz, se)
        pe, _, _ = stub_sonar.encode_texts(self.cartridge.pieces)

        head = cart_mod.MountableBilingualConceptHead(
            cartridge=self.cartridge,
            piece_sonar_256=basis.project_256(pe, is_zh=False),
            d_model=128,
            z_span_dim=128,
            d_comp=64,
            zh_hidden_dim=128,
        ).eval()

        ug_encoder = ug_mod.P1UGRoleFrameEncoder(
            backbone=backbone,
            unfreeze_top_layers=2,
            d_rel=64,
        )
        orig_soft_fn = ug_encoder.role_frame_pooler._compute_soft_ste_concepts

        cart_mod.attach_bilingual_concept_head(
            ug_encoder,
            concept_head=head,
            char_tokenizer=self.tokenizer,
            freeze_concept_head=True,
        )

        # Sample only 6 bilingual active items (~36 spans < d_model=128 -> rank-deficient regime!)
        sample_items = []
        for idx in range(0, 12, 2):
            grp = verify133.build_voice_xling_group(
                idx,
                (idx + 1) % len(verify133.TRAIN_ENTITY_BANK),
                (idx // 2) % len(verify133.TRAIN_TRANSITIVE_VERBS),
                use_le=True,
                use_past_en=False,
                tokenizer=self.tokenizer,
                vocab_size=int(ug_encoder.vocab_size),
                pad_id=int(ug_encoder.pad_token_id),
            )
            sample_items.extend([grp[0], grp[3]])

        ste_stats = cart_mod.calibrate_ste_bridge_to_concept_head(
            ug_encoder,
            sample_items=sample_items,
            device=torch.device("cpu"),
            ridge_lambda=25.0,
        )
        self.assertGreaterEqual(ste_stats["num_spans"], 12)
        self.assertLess(ste_stats["num_spans"], 128)
        self.assertTrue(math.isfinite(ste_stats["ste_ridge_cos"]))
        self.assertTrue(math.isfinite(ste_stats["ste_ortho_cos"]))

        w_ste = ug_encoder.role_frame_pooler.tok_ste_proj.detach().double()
        self.assertEqual(tuple(w_ste.shape), (64, 128))
        gram_err = float(((w_ste @ w_ste.t()) - torch.eye(64, dtype=torch.float64)).abs().max().item())
        self.assertLess(gram_err, 1e-5)
        self.assertLess(ste_stats["orthonormal_max_err"], 1e-5)

        # Construct an adversarial near-zero cancellation batch (`||pooled|| ~ 1e-7`) where
        # unfloored `F.normalize(pooled, eps=1e-8)` would blow up Jacobian by `~1e7`!
        bsz, n_frames, n_roles, seq_len = 2, 2, 4, 6
        h_half = torch.randn((bsz, seq_len // 2, 128), generator=torch.Generator().manual_seed(13463))
        mu_en = ug_encoder.role_frame_pooler.mu_en_tok.detach().unsqueeze(0).unsqueeze(0)
        # Anti-symmetric token states around `mu_en` so uniform attention cancels `pooled` to ~0
        h_tokens = torch.cat([mu_en + h_half, mu_en - h_half + 1e-7], dim=1).requires_grad_(True)
        raw_logits = torch.zeros((bsz, n_frames, n_roles, seq_len), requires_grad=True)
        role_attn = F.softmax(raw_logits, dim=-1)
        x_ids = torch.full((bsz, seq_len), 65, dtype=torch.long)
        clause_id = torch.zeros((bsz, seq_len), dtype=torch.long)
        valid_mask = torch.ones((bsz, seq_len), dtype=torch.bool)

        soft_64 = ug_encoder.role_frame_pooler._compute_soft_ste_concepts(
            role_attn=role_attn,
            h_tokens_src=h_tokens,
            x_ids=x_ids,
            clause_id=clause_id,
            valid_mask=valid_mask,
        )
        # Simulate `tau=0.08` (`12.5x`) `loss_equiv` backward through `iso_64 + (soft_64 - soft_64.detach())`
        target_dir = F.normalize(
            torch.randn_like(soft_64.detach()), p=2, dim=-1
        )
        bound_64 = target_dir + (soft_64 - soft_64.detach())
        adv_loss = (bound_64 * (-target_dir)).sum() / 0.08
        adv_loss.backward()

        self.assertIsNotNone(raw_logits.grad)
        self.assertIsNotNone(h_tokens.grad)
        self.assertTrue(bool(torch.isfinite(raw_logits.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(h_tokens.grad).all().item()))

        logit_grad_norm = float(raw_logits.grad.norm().item())
        htok_grad_norm = float(h_tokens.grad.norm().item())
        self.assertGreater(logit_grad_norm, 0.0)
        self.assertLess(
            logit_grad_norm,
            50.0,
            msg=f"STE logit gradient exploded ({logit_grad_norm:.2f}) instead of staying bounded",
        )
        self.assertLess(
            htok_grad_norm,
            250.0,
            msg=f"STE token gradient exploded ({htok_grad_norm:.2f}) instead of staying bounded",
        )

        # Also run one full end-to-end `compute_multitask_ug_losses` backward pass on `ug_encoder`
        ug_encoder.train()
        ug_encoder.zero_grad(set_to_none=True)
        loss_ug, metrics_ug = verify133.compute_multitask_ug_losses(
            ug_encoder, sample_items[:4], device=torch.device("cpu")
        )
        loss_ug.backward()
        total_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in ug_encoder.parameters() if p.requires_grad], max_norm=1e9
            ).item()
        )
        self.assertTrue(math.isfinite(total_grad_norm))
        self.assertGreater(total_grad_norm, 0.0)
        self.assertLess(total_grad_norm, 500.0)
        _assert_all_numbers_finite(metrics_ug)

        # Detaching (`concept_head=None`) MUST cleanly restore `#133`'s original `_compute_soft_ste_concepts`
        cart_mod.attach_bilingual_concept_head(ug_encoder, concept_head=None)
        self.assertIsNone(ug_encoder.concept_head)
        self.assertEqual(ug_encoder.role_frame_pooler._compute_soft_ste_concepts, orig_soft_fn)

    def test_07_autonomous_syntax_then_zeroshot_cartridge_hot_mount(self) -> None:
        """Regression test for Run-2 Architectural Decoupling: autonomous Pass-1 `P1UGRoleFrameEncoder`
        training followed by zero-shot Pass-2 `attach_bilingual_concept_head` leaves all Pass-1
        outputs (`tok_role_logits`, `clause_head_logits`, `frame_polarity`, `h_sub`) bit-identical
        (`max_abs_diff == 0.0`) while immediately switching Pass-2 `frames` and
        `embed_span_id_sequences` to the mounted bilingual concept cartridge.
        """
        import copy

        backbone = self._make_tiny_backbone(seed=13471, n_layers=4, num_slots=4)
        pristine_backbone = copy.deepcopy(backbone).eval()

        # Step 1: Build `MountableBilingualConceptHead` while `backbone` is pristine
        stub_sonar = cart_mod.StubSonarTeacher(
            hidden_size=256,
            concept_groups=[["猎人", "hunter"], ["狐狸", "fox"], ["网关", "gateway"]],
            seed=13472,
        )
        basis = cart_mod.SonarConceptBasis(d_sonar=256, basis_dim=256, concept_dim=64)
        stub_sonar.src_lang = "zho_Hans"
        sz, _, _ = stub_sonar.encode_texts(["猎人", "狐狸", "网关", "面包师", "木匠", "水獭"])
        stub_sonar.src_lang = "eng_Latn"
        se, _, _ = stub_sonar.encode_texts(["hunter", "fox", "gateway", "baker", "carpenter", "otter"])
        pe, _, _ = stub_sonar.encode_texts(self.cartridge.pieces)
        basis.fit(sz, torch.cat([se, pe], dim=0))

        head = cart_mod.MountableBilingualConceptHead(
            cartridge=self.cartridge,
            piece_sonar_256=basis.project_256(pe, is_zh=False),
            d_model=64,
            z_span_dim=64,
            d_comp=64,
            zh_hidden_dim=128,
        ).eval()

        # Step 2: Train `P1UGRoleFrameEncoder` AUTONOMOUSLY (0 mounted cartridge, #133 exact mode)
        ug_encoder = ug_mod.P1UGRoleFrameEncoder(
            backbone=backbone,
            unfreeze_top_layers=2,
            d_rel=64,
        )
        verify133.train_p1_ug_encoder(
            ug_encoder=ug_encoder,
            tokenizer=self.tokenizer,
            device=torch.device("cpu"),
            steps=2,
            lr=1.2e-3,
            backbone_lr_scale=0.08,
            seed=133,
            log_every=0,
            wild_corpus_path="",
        )
        ug_encoder.eval()
        self.assertIsNone(getattr(ug_encoder, "concept_head", None))

        # Confirm autonomous syntax training actually modified `backbone.layers[-1]` vs frozen snapshot
        top_layer_drift = max(
            float((p_act - p_froz).abs().max().item())
            for p_act, p_froz in zip(
                ug_encoder.backbone.layers[-1].parameters(),
                ug_encoder.frozen_top_layers[-1].parameters(),
            )
        )
        self.assertGreater(top_layer_drift, 0.0)

        probe_texts = [
            "猎人追赶了狐狸。",
            "狐狸被猎人追赶了。",
            "The hunter chases the fox.",
            "The fox was caught by the hunter.",
            "网关Lyra连接服务Atlas；骑士击败了剑客。",
        ]
        pad_id = int(ug_encoder.pad_token_id)
        probe_seqs = [
            verify133.encode_ug_text_ids(
                t, self.tokenizer, vocab_size=8000, pad_id=pad_id
            )
            for t in probe_texts
        ]
        probe_ids, _ = pack_id_sequences(
            probe_seqs, max_len=max(len(s) for s in probe_seqs), pad_id=pad_id
        )
        probe_mask = (probe_ids != pad_id).float()

        span_texts = ["猎人", "hunter", "comforts", "网关Lyra", "Gateway Lyra"]
        span_seqs = [
            verify133.encode_ug_text_ids(
                s, self.tokenizer, vocab_size=8000, pad_id=pad_id
            )
            for s in span_texts
        ]
        span_ids, _ = pack_id_sequences(
            span_seqs, max_len=max(len(s) for s in span_seqs), pad_id=pad_id
        )

        with torch.no_grad():
            out_before = ug_encoder.encode_ug(
                probe_ids,
                attention_mask=probe_mask,
                compute_hsub=True,
                compute_isolated_concepts=True,
            )
            spans_before = ug_encoder.embed_span_id_sequences(
                span_seqs, device=torch.device("cpu")
            ).clone()

        # Step 3: Zero-Shot Hot-Mount `MountableBilingualConceptHead` (`0` post-mount syntax steps!)
        cart_mod.attach_bilingual_concept_head(
            ug_encoder,
            concept_head=head,
            char_tokenizer=self.tokenizer,
            freeze_concept_head=True,
        )
        ste_items = verify2a_mod._build_ste_bridge_sample_items(
            tokenizer=self.tokenizer,
            vocab_size=int(ug_encoder.vocab_size),
            pad_id=pad_id,
        )
        cart_mod.calibrate_ste_bridge_to_concept_head(
            ug_encoder, sample_items=ste_items[:8], device=torch.device("cpu")
        )
        ug_encoder.eval()

        with torch.no_grad():
            out_after = ug_encoder.encode_ug(
                probe_ids,
                attention_mask=probe_mask,
                compute_hsub=True,
                compute_isolated_concepts=True,
            )
            spans_after = ug_encoder.embed_span_id_sequences(
                span_seqs, device=torch.device("cpu")
            ).clone()
            direct_head_via_ug = head(
                span_ids, span_texts, ug_encoder, span_mask=(span_ids != pad_id).float()
            )
            direct_head_via_pristine = head(
                span_ids, span_texts, pristine_backbone, span_mask=(span_ids != pad_id).float()
            )

        # Pass-1 syntax & vocal-cord `h_sub` outputs MUST be bit-identical (`max_abs_diff == 0.0`)
        for pass1_key in ("tok_role_logits", "clause_head_logits", "frame_polarity", "h_sub"):
            max_diff = float((out_after[pass1_key] - out_before[pass1_key]).abs().max().item())
            self.assertEqual(
                max_diff,
                0.0,
                msg=f"Pass-1 output {pass1_key!r} changed after zero-shot cartridge hot-mount ({max_diff})",
            )

        # Pass-2 `PRED/ARG0/ARG1` `64-D` concept slots & `embed_span_id_sequences` MUST switch immediately
        frames_core_diff = float(
            (out_after["frames"][:, :, :192] - out_before["frames"][:, :, :192]).abs().max().item()
        )
        spans_diff = float((spans_after - spans_before).abs().max().item())
        self.assertGreater(frames_core_diff, 0.05)
        self.assertGreater(spans_diff, 0.05)
        self.assertLess(
            float((spans_after - direct_head_via_ug).abs().max().item()), 1e-6
        )
        # And `ug_encoder.frozen_top_layers` MUST preserve exact pristine frozen `P1 v3` span features
        self.assertLess(
            float((direct_head_via_ug - direct_head_via_pristine).abs().max().item()), 1e-6
        )

        # Hot-unmounting (`concept_head=None`) MUST restore `#133`'s Pass-2 `frames` to FP32 precision
        cart_mod.attach_bilingual_concept_head(ug_encoder, concept_head=None)
        with torch.no_grad():
            out_unmounted = ug_encoder.encode_ug(
                probe_ids,
                attention_mask=probe_mask,
                compute_hsub=True,
                compute_isolated_concepts=True,
            )
        self.assertLess(
            float((out_unmounted["frames"] - out_before["frames"]).abs().max().item()), 1e-6
        )

    def test_08_char_to_bpe_word_atomicity_space_preservation_and_punct_trim(self) -> None:
        """Regression test for Run-3 Character-to-BPE Constituent Span Bridge:
          (a) Non-adjacent ASCII words separated by `ROLE_OTHER` space reconstruct `"red fox"`,
          (b) Mid-word split logits on `"fox"` pool across `[A-Za-z0-9]+` to keep `"fox"` whole,
          (c) Leading oblique prepositions (`"to Vault Delta"`, `"by the hunter"`) strip cleanly,
          (d) `"；化学导师"` & `"催化小组。"` trim to bit-identical `64-D` vectors (`max_err == 0.0`).
        """
        backbone = self._make_tiny_backbone(seed=13481, n_layers=4, num_slots=4)
        bridge_cart = cart_mod.build_synthetic_bpe_cartridge(
            atomic_words=(
                "red",
                "fox",
                "hunter",
                "chases",
                "caught",
                "vault",
                "delta",
                "backs",
                "up",
                "baker",
            ),
            char_tok=self.tokenizer,
        )
        stub_sonar = cart_mod.StubSonarTeacher(hidden_size=256, seed=13482)
        basis = cart_mod.SonarConceptBasis(d_sonar=256, basis_dim=256, concept_dim=64)
        stub_sonar.src_lang = "zho_Hans"
        sz, _, _ = stub_sonar.encode_texts(["化学导师", "催化小组", "物理导师", "光学小组"])
        stub_sonar.src_lang = "eng_Latn"
        pe, _, _ = stub_sonar.encode_texts(bridge_cart.pieces)
        basis.fit(sz, pe)

        head = cart_mod.MountableBilingualConceptHead(
            cartridge=bridge_cart,
            piece_sonar_256=basis.project_256(pe, is_zh=False),
            d_model=64,
            z_span_dim=64,
            d_comp=64,
            zh_hidden_dim=128,
        ).eval()

        ug_encoder = ug_mod.P1UGRoleFrameEncoder(
            backbone=backbone,
            unfreeze_top_layers=0,
            d_rel=64,
        ).eval()
        cart_mod.attach_bilingual_concept_head(
            ug_encoder,
            concept_head=head,
            char_tokenizer=self.tokenizer,
            freeze_concept_head=True,
        )
        pad_id = int(ug_encoder.pad_token_id)
        punct_ids = cart_mod.get_span_boundary_punct_token_ids(self.tokenizer)

        def _enc(s: str) -> list[int]:
            return verify133.encode_ug_text_ids(s, self.tokenizer, vocab_size=8000, pad_id=pad_id)

        def _make_single_clause_routed(seq_len: int) -> dict[str, torch.Tensor]:
            active = torch.tensor([[True, False, False, False]], dtype=torch.bool)
            same_cl = torch.zeros((1, 4, seq_len), dtype=torch.bool)
            same_cl[0, 0, :] = True
            arg2_p = torch.zeros((1, 4), dtype=torch.float32)
            attn = torch.full((1, 4, 4, seq_len), 1.0 / max(seq_len, 1), dtype=torch.float32)
            return {
                "active_frame_mask": active,
                "same_clause_kl": same_cl,
                "arg2_presence": arg2_p,
                "role_attn": attn,
            }

        # (a) Space preservation: `"red"` (4..7) + `ROLE_OTHER` `' '` (7) + `"fox"` (8..11) -> `"red fox"`
        sent_np = "The red fox chases the hunter."
        np_seq = _enc(sent_np)
        self.assertEqual(len(np_seq), len(sent_np))
        non_adj_idxs = [4, 5, 6, 8, 9, 10]
        rec_ids = cart_mod.reconstruct_constituent_span_ids(
            np_seq, non_adj_idxs, punct_ids=punct_ids, pad_id=pad_id
        )
        self.assertEqual(
            self.tokenizer.decode(rec_ids, skip_special_tokens=True),
            "red fox",
        )

        logits_np = torch.zeros((1, len(np_seq), ug_mod.NUM_TOKEN_ROLES), dtype=torch.float32)
        logits_np[:, :, ug_mod.ROLE_OTHER] = 5.0
        for idx in non_adj_idxs:
            logits_np[0, idx, :] = 0.0
            logits_np[0, idx, ug_mod.ROLE_ARG0] = 5.0
        for idx in range(12, 18):  # "chases"
            logits_np[0, idx, :] = 0.0
            logits_np[0, idx, ug_mod.ROLE_PRED] = 5.0
        for idx in range(23, 29):  # "hunter"
            logits_np[0, idx, :] = 0.0
            logits_np[0, idx, ug_mod.ROLE_ARG1] = 5.0

        pass2_np = ug_encoder._extract_and_embed_constituents_pass2(
            torch.tensor([np_seq], dtype=torch.long),
            logits_np,
            _make_single_clause_routed(len(np_seq)),
        )
        ref_red_fox_vs_glued = ug_encoder.embed_span_id_sequences(
            [_enc("red fox"), _enc("redfox")], device=torch.device("cpu")
        )
        tok_rf = head.tokenize_en_spans_to_bpe(["red fox", "redfox"])
        self.assertEqual(tok_rf["word_indices"][0, :2].tolist(), [0, 1])
        self.assertEqual(
            tok_rf["boundary_types"][0, :2].tolist(),
            [cart_mod.BOUNDARY_WHOLE_WORD, cart_mod.BOUNDARY_WHOLE_WORD],
        )
        self.assertEqual(tok_rf["word_indices"][1, :2].tolist(), [0, 0])
        self.assertLess(
            float((pass2_np[0, 0, 1] - ref_red_fox_vs_glued[0]).abs().max().item()), 1e-6
        )
        self.assertGreater(
            float((pass2_np[0, 0, 1] - ref_red_fox_vs_glued[1]).abs().max().item()), 1e-3
        )

        # (b) Mid-word split logits on `"fox"` ('f','o' -> ARG1, 'x' -> ARG0) MUST pool to whole `"fox"`
        sent_pass = "The fox was caught by the hunter."
        pass_seq = _enc(sent_pass)
        self.assertEqual(len(pass_seq), len(sent_pass))
        logits_pass = torch.zeros((1, len(pass_seq), ug_mod.NUM_TOKEN_ROLES), dtype=torch.float32)
        logits_pass[:, :, ug_mod.ROLE_OTHER] = 4.0
        # 'f' (4), 'o' (5) strongly favor ARG1; 'x' (6) slightly favors ARG0 (shearing under raw argmax!)
        logits_pass[0, 4, :] = torch.tensor([0.0, 0.0, 0.0, 3.2, 0.0])
        logits_pass[0, 5, :] = torch.tensor([0.0, 0.0, 0.0, 3.0, 0.0])
        logits_pass[0, 6, :] = torch.tensor([0.0, 0.0, 1.1, 0.6, 0.0])
        for idx in range(12, 18):  # "caught"
            logits_pass[0, idx, :] = torch.tensor([0.0, 4.0, 0.0, 0.0, 0.0])
        for idx in range(26, 32):  # "hunter"
            logits_pass[0, idx, :] = torch.tensor([0.0, 0.0, 4.0, 0.0, 0.0])

        # Confirm raw per-character argmax shears `'x'` into ARG0 (`"fo"` + `"xhunter"`)
        self.assertEqual(int(logits_pass[0, 6].argmax().item()), ug_mod.ROLE_ARG0)
        pooled_pass, _ = cart_mod.pool_ascii_word_role_logits(
            torch.tensor([pass_seq], dtype=torch.long), logits_pass, pad_id=pad_id
        )
        self.assertEqual(
            pooled_pass[0, 4:7].argmax(dim=-1).tolist(),
            [ug_mod.ROLE_ARG1, ug_mod.ROLE_ARG1, ug_mod.ROLE_ARG1],
        )

        pass2_sheared_fix = ug_encoder._extract_and_embed_constituents_pass2(
            torch.tensor([pass_seq], dtype=torch.long),
            logits_pass,
            _make_single_clause_routed(len(pass_seq)),
        )
        ref_fox_hunter = ug_encoder.embed_span_id_sequences(
            [_enc("hunter"), _enc("fox"), _enc("xhunter"), _enc("fo")],
            device=torch.device("cpu"),
        )
        self.assertLess(
            float((pass2_sheared_fix[0, 0, 1] - ref_fox_hunter[0]).abs().max().item()), 1e-6
        )
        self.assertLess(
            float((pass2_sheared_fix[0, 0, 2] - ref_fox_hunter[1]).abs().max().item()), 1e-6
        )
        self.assertGreater(
            float((pass2_sheared_fix[0, 0, 1] - ref_fox_hunter[2]).abs().max().item()), 0.05
        )
        self.assertGreater(
            float((pass2_sheared_fix[0, 0, 2] - ref_fox_hunter[3]).abs().max().item()), 0.05
        )

        # (c) Leading oblique prepositions strip cleanly while trailing particle `"backs up"` stays intact
        oblique_tok = head.tokenize_en_spans_to_bpe(
            ["to Vault Delta", "Vault Delta", "by the hunter", "hunter", "backs up"]
        )
        self.assertEqual(
            oblique_tok["piece_table_ids"][0].tolist(),
            oblique_tok["piece_table_ids"][1].tolist(),
        )
        self.assertEqual(
            float((oblique_tok["c_base_64"][0] - oblique_tok["c_base_64"][1]).abs().max().item()),
            0.0,
        )
        self.assertTrue(bool(oblique_tok["is_single_atomic_piece"][2].item()))
        self.assertTrue(bool(oblique_tok["is_single_atomic_piece"][3].item()))
        self.assertEqual(
            float((oblique_tok["c_base_64"][2] - oblique_tok["c_base_64"][3]).abs().max().item()),
            0.0,
        )
        self.assertFalse(bool(oblique_tok["is_single_atomic_piece"][4].item()))

        # (d) `"；化学导师"` & `"催化小组。"` MUST trim to bit-identical `64-D` vectors (`max_err == 0.0`)
        punct_variants = ["；化学导师", "化学导师", "催化小组。", "催化小组", "  ；化学导师。 "]
        zh_embs = ug_encoder.embed_span_id_sequences(
            [_enc(s) for s in punct_variants], device=torch.device("cpu")
        )
        self.assertEqual(float((zh_embs[0] - zh_embs[1]).abs().max().item()), 0.0)
        self.assertEqual(float((zh_embs[2] - zh_embs[3]).abs().max().item()), 0.0)
        self.assertEqual(float((zh_embs[4] - zh_embs[1]).abs().max().item()), 0.0)

        # Also test 2-clause Pass-2 extraction when `'；'` has ARG0 and `'。'` has ARG1 in Clause 1
        zh_2c = "物理导师指导光学小组；化学导师指导催化小组。"
        zh_2c_seq = _enc(zh_2c)
        self.assertEqual(len(zh_2c_seq), len(zh_2c))
        logits_2c = torch.zeros((1, len(zh_2c_seq), ug_mod.NUM_TOKEN_ROLES), dtype=torch.float32)
        logits_2c[:, :, ug_mod.ROLE_OTHER] = 4.0
        # Clause 1 begins at index 10 (`'；'`), `"化学导师"` (11..15), `"指导"` (15..17), `"催化小组"` (17..21), `'。'` (21)
        for idx in range(10, 15):  # includes `'；'` at index 10!
            logits_2c[0, idx, :] = torch.tensor([0.0, 0.0, 5.0, 0.0, 0.0])
        for idx in range(15, 17):
            logits_2c[0, idx, :] = torch.tensor([0.0, 5.0, 0.0, 0.0, 0.0])
        for idx in range(17, 22):  # includes `'。'` at index 21!
            logits_2c[0, idx, :] = torch.tensor([0.0, 0.0, 0.0, 5.0, 0.0])

        routed_2c = _make_single_clause_routed(len(zh_2c_seq))
        routed_2c["same_clause_kl"][0, 0, :10] = False
        routed_2c["same_clause_kl"][0, 0, 10:] = True
        pass2_2c = ug_encoder._extract_and_embed_constituents_pass2(
            torch.tensor([zh_2c_seq], dtype=torch.long),
            logits_2c,
            routed_2c,
        )
        self.assertEqual(float((pass2_2c[0, 0, 1] - zh_embs[1]).abs().max().item()), 0.0)
        self.assertEqual(float((pass2_2c[0, 0, 2] - zh_embs[3]).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
