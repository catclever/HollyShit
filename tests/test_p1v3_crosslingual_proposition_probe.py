"""CPU-only unit & synthetic smoke tests for P1 v3 Cross-Lingual Proposition Probe (#132).

Verifies:
  1. 4-quadrant margin `Delta_xling` is identically `0.0` (`< 1e-6`) and `xling_4quad_acc == 0.0`
     for ANY purely additive bag-of-tokens embedding across `raw`, `lang_centered`, and
     `procrustes_loocv`, and reaches `1.0` (`100%`) when role-bound (`Agent` vs `Patient`
     orthogonal role operators bound to shared cross-lingual entity vectors).
  2. Leave-One-Family-Out Orthogonal Procrustes (`procrustes_loocv`) recovers `100%` 4-quadrant
     accuracy when EN role-bound vectors are rotated by a random orthogonal matrix `Q in O(D)`
     (including reflections `det(Q) = -1` and language mean shift) relative to ZH, with bit-exact
     zero train/test family leakage.
  3. Dataset integrity across all 5 suites (`T1 >= 24` families with distinct verbs, `T2/T3/T4 >= 16`
     families each, `T4` exact 100% character-bag invariance across clause-flip & cross-bind, and
     `T5` exact `0` train/test entity, verb, and CJK character intersection + 50/50 role balance).
  4. Full end-to-end synthetic CPU smoke test (`HolographicCharEncoderV3CUDA(vocab_size=512,
     d_model=64, z_dim=64, n_layers=2, n_heads=4, num_slots=8, slot_code_dim=16)`) across
     Part 0 + `T1..T5`, verifying `p1v3_xling_probe_report.json` and `.md` write cleanly with
     all finite metrics and exact `holo_pooler` / `encode_tokens` dissection parity.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
import re
import sys
import tempfile
from typing import Any, Dict, Set
import unittest

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import experiments.zgod_chomsky_129.p1v3_crosslingual_proposition_probe_task_132 as probe
except ModuleNotFoundError:
    import experiments.zgod_chomsky_129.p1v3_crosslingual_proposition_probe as probe

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from training.core.char_tokenizer import CharTokenizer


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


class TestP1V3CrossLingualPropositionProbe132(unittest.TestCase):
    def test_01_additive_bag_zero_margin_vs_role_bound_perfect_4quad(self) -> None:
        g = torch.Generator().manual_seed(13201)
        dim = 64
        family_records = [
            {
                "fam_uid": f"T1:{i}",
                "zh": [fam["Z_AB"], fam["Z_BA"]],
                "en": [fam["E_AB"], fam["E_BA"]],
            }
            for i, fam in enumerate(probe.T1_XLING_ROLE_FAMILIES)
        ]

        # 1. Purely additive bag-of-tokens embedding (case-folded words/chars)
        tok_table: Dict[str, torch.Tensor] = {}

        def _bag_embed(text: str) -> torch.Tensor:
            if re.search(r"[\u4e00-\u9fff]", text):
                tokens = [ch.lower() for ch in text if not ch.isspace()]
            else:
                tokens = re.findall(r"[a-z0-9]+|[.;,!?]", text.lower())
            acc = torch.zeros(dim, dtype=torch.float64)
            for tok in tokens:
                if tok not in tok_table:
                    tok_table[tok] = torch.randn(dim, generator=g, dtype=torch.float64)
                acc = acc + tok_table[tok]
            return F.normalize(acc, p=2, dim=-1, eps=1e-12).float()

        bag_vec_map: Dict[str, torch.Tensor] = {}
        for fam in probe.T1_XLING_ROLE_FAMILIES:
            for k in ("Z_AB", "Z_BA", "E_AB", "E_BA"):
                bag_vec_map[fam[k]] = _bag_embed(fam[k])

        bag_eval = probe.evaluate_vector_map_across_views(
            bag_vec_map, family_records=family_records, suites_to_eval=("T1",)
        )["T1"]
        for view in ("raw", "lang_centered", "procrustes_loocv"):
            self.assertLess(
                abs(bag_eval[view]["xling_margin"]),
                1e-6,
                msg=f"Additive bag-of-tokens had non-zero margin in view={view}",
            )
            self.assertEqual(
                bag_eval[view]["xling_4quad_acc"],
                0.0,
                msg=f"Additive bag-of-tokens had >0 4-quadrant accuracy in view={view}",
            )

        # 2. Orthogonal role-bound cross-lingual embedding (Agent ⊥ Patient ⊥ Verb subspaces)
        q_full, _ = torch.linalg.qr(torch.randn((dim, dim), generator=g, dtype=torch.float64))
        r_agent = q_full[:, 0:20]   # (64, 20)
        r_patient = q_full[:, 20:40]  # (64, 20), orthogonal to r_agent
        r_verb = q_full[:, 40:56]   # (64, 16), orthogonal to both

        role_vec_map: Dict[str, torch.Tensor] = {}
        for fam in probe.T1_XLING_ROLE_FAMILIES:
            e_a = F.normalize(torch.randn(20, generator=g, dtype=torch.float64), p=2, dim=-1)
            e_b = F.normalize(torch.randn(20, generator=g, dtype=torch.float64), p=2, dim=-1)
            # Orthogonalize entity B component slightly so A != B are clearly distinct concepts
            e_b = F.normalize(e_b - torch.dot(e_b, e_a) * e_a, p=2, dim=-1)
            e_v = F.normalize(torch.randn(16, generator=g, dtype=torch.float64), p=2, dim=-1)

            prop_ab = F.normalize(r_agent @ e_a + r_patient @ e_b + 0.5 * (r_verb @ e_v), p=2, dim=-1)
            prop_ba = F.normalize(r_agent @ e_b + r_patient @ e_a + 0.5 * (r_verb @ e_v), p=2, dim=-1)
            role_vec_map[fam["Z_AB"]] = prop_ab.float()
            role_vec_map[fam["Z_BA"]] = prop_ba.float()
            role_vec_map[fam["E_AB"]] = prop_ab.float()
            role_vec_map[fam["E_BA"]] = prop_ba.float()

        role_eval = probe.evaluate_vector_map_across_views(
            role_vec_map, family_records=family_records, suites_to_eval=("T1",)
        )["T1"]
        for view in ("raw", "lang_centered", "procrustes_loocv"):
            self.assertEqual(role_eval[view]["xling_4quad_acc"], 1.0)
            self.assertEqual(role_eval[view]["xling_dir_acc"], 1.0)
            self.assertEqual(role_eval[view]["xling_vs_zswap_acc"], 1.0)
            self.assertGreater(role_eval[view]["xling_margin"], 0.35)

    def test_02_procrustes_loocv_recovers_random_orthogonal_rotation_zero_leakage(self) -> None:
        g = torch.Generator().manual_seed(13202)
        dim = 32  # 23 training families * 2 propositions = 46 > 32 -> full rank on independent concepts
        family_records = [
            {
                "fam_uid": f"T1:{i}",
                "zh": [fam["Z_AB"], fam["Z_BA"]],
                "en": [fam["E_AB"], fam["E_BA"]],
            }
            for i, fam in enumerate(probe.T1_XLING_ROLE_FAMILIES)
        ]

        # Random orthogonal matrix Q in O(32) with det(Q) = -1 (improper rotation / reflection)
        q_orth, _ = torch.linalg.qr(torch.randn((dim, dim), generator=g, dtype=torch.float64))
        if torch.linalg.det(q_orth) > 0:
            q_orth[:, 0] = -q_orth[:, 0]
        self.assertAlmostEqual(float(torch.linalg.det(q_orth).item()), -1.0, places=6)

        lang_shift_en = 1.75 * F.normalize(
            torch.randn(dim, generator=g, dtype=torch.float64), p=2, dim=-1
        )

        rot_vec_map: Dict[str, torch.Tensor] = {}
        for fam in probe.T1_XLING_ROLE_FAMILIES:
            e_a = F.normalize(torch.randn(12, generator=g, dtype=torch.float64), p=2, dim=-1)
            e_b = F.normalize(torch.randn(12, generator=g, dtype=torch.float64), p=2, dim=-1)
            e_b = F.normalize(e_b - torch.dot(e_b, e_a) * e_a, p=2, dim=-1)
            e_v = 0.4 * F.normalize(torch.randn(8, generator=g, dtype=torch.float64), p=2, dim=-1)

            z_ab = F.normalize(torch.cat([e_a, e_b, e_v], dim=0), p=2, dim=-1)
            z_ba = F.normalize(torch.cat([e_b, e_a, e_v], dim=0), p=2, dim=-1)

            # Rotate EN by Q^T (so E @ Q = Z) and inject constant language-ID offset before unit norm
            e_ab = F.normalize((z_ab @ q_orth.t()) + lang_shift_en, p=2, dim=-1)
            e_ba = F.normalize((z_ba @ q_orth.t()) + lang_shift_en, p=2, dim=-1)

            rot_vec_map[fam["Z_AB"]] = z_ab.float()
            rot_vec_map[fam["Z_BA"]] = z_ba.float()
            rot_vec_map[fam["E_AB"]] = e_ab.float()
            rot_vec_map[fam["E_BA"]] = e_ba.float()

        ev = probe.evaluate_vector_map_across_views(
            rot_vec_map, family_records=family_records, suites_to_eval=("T1",)
        )["T1"]
        self.assertLess(
            ev["raw"]["xling_4quad_acc"],
            0.55,
            msg="Random O(D) rotation should break raw unaligned cosine!",
        )
        self.assertEqual(
            ev["procrustes_loocv"]["xling_4quad_acc"],
            1.0,
            msg="LOOCV Orthogonal Procrustes failed to recover 100% 4-quadrant accuracy!",
        )
        self.assertEqual(ev["procrustes_loocv"]["xling_dir_acc"], 1.0)

        # Bit-exact zero leakage check on held-out family index 5
        held_idx = 5
        _, fold_orig = probe.compute_procrustes_loocv_fold(
            rot_vec_map,
            probe.T1_XLING_ROLE_FAMILIES,
            held_out_idx=held_idx,
            pair_keys=(("E_AB", "Z_AB"), ("E_BA", "Z_BA")),
            zh_keys=("Z_AB", "Z_BA"),
            en_keys=("E_AB", "E_BA"),
        )
        corrupted_map = dict(rot_vec_map)
        held_fam = probe.T1_XLING_ROLE_FAMILIES[held_idx]
        for k in ("Z_AB", "Z_BA", "E_AB", "E_BA"):
            corrupted_map[held_fam[k]] = torch.randn(dim, generator=g, dtype=torch.float32) * 77.0

        _, fold_corrupted = probe.compute_procrustes_loocv_fold(
            corrupted_map,
            probe.T1_XLING_ROLE_FAMILIES,
            held_out_idx=held_idx,
            pair_keys=(("E_AB", "Z_AB"), ("E_BA", "Z_BA")),
            zh_keys=("Z_AB", "Z_BA"),
            en_keys=("E_AB", "E_BA"),
        )
        self.assertTrue(torch.equal(fold_orig["mu_zh"], fold_corrupted["mu_zh"]))
        self.assertTrue(torch.equal(fold_orig["mu_en"], fold_corrupted["mu_en"]))
        self.assertTrue(torch.equal(fold_orig["R"], fold_corrupted["R"]))
        eye = torch.eye(dim, dtype=torch.float64)
        self.assertTrue(torch.allclose(fold_orig["R"].t() @ fold_orig["R"], eye, atol=1e-12))

    def test_03_dataset_integrity_across_all_five_suites(self) -> None:
        # T1: >= 24 families, distinct ZH & EN verbs, non-empty distinct quadrant sentences
        self.assertGreaterEqual(len(probe.T1_XLING_ROLE_FAMILIES), 24)
        t1_zh_verbs = [f["verb_zh"] for f in probe.T1_XLING_ROLE_FAMILIES]
        t1_en_verbs = [f["verb_en"] for f in probe.T1_XLING_ROLE_FAMILIES]
        self.assertEqual(len(set(t1_zh_verbs)), len(t1_zh_verbs))
        self.assertEqual(len(set(t1_en_verbs)), len(t1_en_verbs))
        for fam in probe.T1_XLING_ROLE_FAMILIES:
            vals = [fam[k] for k in ("Z_AB", "Z_BA", "E_AB", "E_BA")]
            for s in vals:
                self.assertTrue(isinstance(s, str) and len(s.strip()) > 0 and s == s.strip())
            self.assertEqual(len(set(vals)), 4)
            self.assertEqual(Counter(fam["Z_AB"]), Counter(fam["Z_BA"]))

        # T2: >= 16 families, distinct verbs, all 8 voice variants non-empty & distinct
        self.assertGreaterEqual(len(probe.T2_VOICE_FAMILIES), 16)
        self.assertEqual(
            len({f["verb_zh"] for f in probe.T2_VOICE_FAMILIES}), len(probe.T2_VOICE_FAMILIES)
        )
        self.assertEqual(
            len({f["verb_en"] for f in probe.T2_VOICE_FAMILIES}), len(probe.T2_VOICE_FAMILIES)
        )
        t2_keys = (
            "Z_act_AB",
            "Z_ba_AB",
            "Z_bei_AB",
            "Z_act_BA",
            "Z_ba_BA",
            "Z_bei_BA",
            "E_pass_AB",
            "E_pass_BA",
        )
        for fam in probe.T2_VOICE_FAMILIES:
            vals = [fam[k] for k in t2_keys]
            for s in vals:
                self.assertTrue(isinstance(s, str) and len(s.strip()) > 0)
            self.assertEqual(len(set(vals)), 8)

        # T3: >= 16 families, distinct predicates, all 5 polarity variants non-empty & distinct
        self.assertGreaterEqual(len(probe.T3_NEG_FAMILIES), 16)
        self.assertEqual(
            len({f["predicate"] for f in probe.T3_NEG_FAMILIES}), len(probe.T3_NEG_FAMILIES)
        )
        for fam in probe.T3_NEG_FAMILIES:
            vals = [fam[k] for k in ("Z_pos", "Z_dneg", "Z_neg", "E_pos", "E_neg")]
            for s in vals:
                self.assertTrue(isinstance(s, str) and len(s.strip()) > 0)
            self.assertEqual(len(set(vals)), 5)

        # T4: >= 16 families, distinct verbs, exact 100% char-bag match across clause_flip & cross_bind
        self.assertGreaterEqual(len(probe.T4_BINDING_FAMILIES), 16)
        self.assertEqual(
            len({f["verb_zh"] for f in probe.T4_BINDING_FAMILIES}), len(probe.T4_BINDING_FAMILIES)
        )
        self.assertEqual(
            len({f["verb_en"] for f in probe.T4_BINDING_FAMILIES}), len(probe.T4_BINDING_FAMILIES)
        )
        t4_keys = (
            "Z_orig",
            "Z_clause_flip",
            "Z_cross_bind",
            "Z_cross_clause_flip",
            "E_orig",
            "E_clause_flip",
            "E_cross_bind",
            "E_cross_clause_flip",
        )
        for fam in probe.T4_BINDING_FAMILIES:
            vals = [fam[k] for k in t4_keys]
            self.assertEqual(len(set(vals)), 8)
            self.assertEqual(Counter(fam["Z_orig"]), Counter(fam["Z_clause_flip"]))
            self.assertEqual(Counter(fam["Z_orig"]), Counter(fam["Z_cross_bind"]))
            self.assertEqual(Counter(fam["Z_orig"]), Counter(fam["Z_cross_clause_flip"]))
            self.assertEqual(Counter(fam["E_orig"].lower()), Counter(fam["E_clause_flip"].lower()))
            self.assertEqual(Counter(fam["E_orig"].lower()), Counter(fam["E_cross_bind"].lower()))

        # T5: Exact 0 intersection across Train vs Test entities, verbs, and single CJK characters
        self.assertGreaterEqual(len(probe.T5_TRAIN_ENTITY_PAIRS), 24)
        self.assertGreaterEqual(len(probe.T5_TEST_ENTITY_PAIRS), 24)
        self.assertGreaterEqual(len(probe.T5_TRAIN_VERBS), 8)
        self.assertGreaterEqual(len(probe.T5_TEST_VERBS), 8)

        tr_zh_ents: Set[str] = {
            zh for pair in probe.T5_TRAIN_ENTITY_PAIRS for (zh, _en) in pair
        }
        te_zh_ents: Set[str] = {
            zh for pair in probe.T5_TEST_ENTITY_PAIRS for (zh, _en) in pair
        }
        tr_en_ents: Set[str] = {
            en.lower() for pair in probe.T5_TRAIN_ENTITY_PAIRS for (_zh, en) in pair
        }
        te_en_ents: Set[str] = {
            en.lower() for pair in probe.T5_TEST_ENTITY_PAIRS for (_zh, en) in pair
        }
        self.assertEqual(len(tr_zh_ents), 2 * len(probe.T5_TRAIN_ENTITY_PAIRS))
        self.assertEqual(len(te_zh_ents), 2 * len(probe.T5_TEST_ENTITY_PAIRS))
        self.assertEqual(tr_zh_ents & te_zh_ents, set())
        self.assertEqual(tr_en_ents & te_en_ents, set())

        tr_zh_verbs = {v[0] for v in probe.T5_TRAIN_VERBS}
        te_zh_verbs = {v[0] for v in probe.T5_TEST_VERBS}
        tr_en_verbs = {w.lower() for v in probe.T5_TRAIN_VERBS for w in v[1:]}
        te_en_verbs = {w.lower() for v in probe.T5_TEST_VERBS for w in v[1:]}
        self.assertEqual(tr_zh_verbs & te_zh_verbs, set())
        self.assertEqual(tr_en_verbs & te_en_verbs, set())

        tr_cjk_chars = set("".join(tr_zh_ents | tr_zh_verbs))
        te_cjk_chars = set("".join(te_zh_ents | te_zh_verbs))
        self.assertEqual(
            tr_cjk_chars & te_cjk_chars,
            set(),
            msg=f"T5 CJK char leakage detected: {tr_cjk_chars & te_cjk_chars}",
        )

        # Verify T5 token span alignment & exact 50/50 Agent/Patient balance per entity
        tok = CharTokenizer()
        t5_data = probe.build_t5_dataset(tok, vocab_size=tok.vocab_size, pad_id=tok.pad_token_id)
        role_counts: Dict[str, List[int]] = {}
        for split_name in ("train", "test"):
            for item in t5_data[split_name]:
                self.assertEqual(len(item["spans"]), 2)
                for sp in item["spans"]:
                    ts, te = sp["tok_start"], sp["tok_end"]
                    self.assertGreater(te, ts)
                    expected_ids = tok.encode(sp["entity"], add_special_tokens=False)
                    self.assertEqual(item["token_ids"][ts:te], expected_ids)
                    role_counts.setdefault(f"{split_name}:{sp['entity']}", [0, 0])[sp["role"]] += 1
        for ent_key, counts in role_counts.items():
            self.assertEqual(
                counts[0],
                counts[1],
                msg=f"Imbalanced Agent/Patient count for {ent_key}: {counts}",
            )

    def test_04_end_to_end_synthetic_cpu_smoke_probe_and_reports(self) -> None:
        torch.manual_seed(13204)
        encoder = HolographicCharEncoderV3CUDA(
            vocab_size=512,
            d_model=64,
            n_heads=4,
            n_layers=2,
            z_dim=64,
            d_sub=16,
            num_slots=8,
            slot_code_dim=16,
        ).eval()
        tokenizer = CharTokenizer()

        with tempfile.TemporaryDirectory() as tmpdir:
            report = probe.run_full_probe(
                encoder=encoder,
                tokenizer=tokenizer,
                device=torch.device("cpu"),
                out_dir=tmpdir,
                ckpt_path="synthetic_cpu_unit_test",
                global_step=132,
                corpus_cal_path=os.path.join(tmpdir, "nonexistent_cal.jsonl"),
                max_len=160,
                batch_size=64,
                ridge_lambda=10.0,
            )

            json_path = os.path.join(tmpdir, "p1v3_xling_probe_report.json")
            md_path = os.path.join(tmpdir, "p1v3_xling_probe_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = f.read()

        _assert_all_numbers_finite(loaded)
        self.assertLess(loaded["part0_holo_anatomy"]["dissection_parity_max_abs_err"], 1e-5)
        self.assertLess(
            loaded["suites"]["T5_tok_probe"]["encode_tokens_parity_max_abs_err"], 1e-5
        )

        # Verify #079 surface_rel_pos baseline behaves theoretically as expected
        pos_res = loaded["suites"]["T5_tok_probe"]["per_layer"]["surface_rel_pos"]
        self.assertEqual(pos_res["in_ZH_SVO"]["acc"], 1.0)
        self.assertEqual(pos_res["ZH_SVO_to_ZH_BEI"]["acc"], 0.0)
        self.assertEqual(pos_res["EN_ACT_to_EN_PASS"]["acc"], 0.0)

        # Verify all expected sections exist in Markdown output
        for header in (
            "## Automatic Architectural Verdict Summary",
            "## Part 0: Internal `holo_pooler` Anatomy Telemetry",
            "## Suite T1:",
            "## Suite T2:",
            "## Suite T3:",
            "## Suite T4:",
            "## Suite T5:",
        ):
            self.assertIn(header, md_text)
        self.assertIn(report["verdict"]["overall_verdict"], md_text)


if __name__ == "__main__":
    unittest.main()
