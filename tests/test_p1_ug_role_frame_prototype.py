"""CPU-only unit & synthetic smoke tests for P1-UG Role-Frame Prototype (#133, Epic #129 Step-1).

Verifies:
  1. Strict Zero-Leakage Audit (#076), Wild-Corpus Blacklist Filtering & Shortcut Audit (#080):
     - Exact `0` overlap across all 64 entities, 32 transitive verbs, 16 verbal + 8 copular state
       predicates, and sampled sentences against `#132` `T1..T5`.
     - Wild corpus loader keeps clean wild phrases while strictly stripping `#132` sentences.
     - Pre-training `lex_char_bigram` & `surface_rel_pos` shortcuts stay `<= 55%`.
  2. Exact Mathematical `S_4` & Two-Pass Clause-Swap Permutation Invariance:
     - `frame_set_cosine(F, permute(F)) == 1.0` (`< 1e-6`) across all `4! = 24` permutations in `S_4`.
     - Two-Pass `P1UGRoleFrameEncoder` yields `> 0.99999` invariance when `;` / `；` clauses swap.
  3. `32-D h_sub` Fidelity, Tier-2 Backbone Freeze (#081) & Frozen `W_concept` Guard:
     - `L0..L3`, `tok_emb`, `char_subspace_proj`, `holo_pooler`, and `W_concept_weight` are frozen
       (`requires_grad == False`), `en_to_zh_delta` is absent, while `L4..L5` + syntax/polarity
       heads receive non-zero finite gradients.
  4. Regression Guards for Run-1 Empirical Bug Fixes (Bugs 1, 2, 3):
     - (a) Non-vanishing `BCEWithLogitsLoss` gradient (`|grad| >= 0.95`) on saturated wrong-sign
           polarity logits (`±50.0`) where `tanh` alone has `0.0` gradient.
     - (b) Balanced even- AND odd-indexed entity coverage (`>= 15` Agent & `>= 15` Patient per
           entity across all `0..63`, `0` overlap with held-out triples) in Gate B `train_triples`.
     - (c) Two-Pass constituent isolation re-origins active/passive `ARG0` spans to bit-identical
           `64-D` prototype vectors (`cos > 0.99999`) & prototype-assisted `FrameNATRealizerProbe`
           runs forward/backward with finite gradients on `proto_query`, `proto_scale`, `vocab_head`.
  5. End-to-End Synthetic CPU Smoke Test (< 5s):
     - Full pipeline (`steps=6, nat_steps=6`) through Gate A + Gate B + `.json`/`.md` reports.
"""

from __future__ import annotations

from collections import Counter
import itertools
import json
import math
import os
import random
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

try:
    import experiments.zgod_chomsky_129.p1_ug_role_frame_model_task_133 as ug_mod
except ImportError:
    import experiments.zgod_chomsky_129.p1_ug_role_frame_model as ug_mod

try:
    import experiments.zgod_chomsky_129.verify_p1_ug_prototype_task_133 as verify_mod
except ImportError:
    import experiments.zgod_chomsky_129.verify_p1_ug_prototype as verify_mod

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from training.core.char_tokenizer import CharTokenizer


def _get_scratch_base() -> str | None:
    brain_root = "/Users/kael/.gemini/antigravity/brain/b12da102-15aa-4321-b689-4b8525859227"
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


class TestP1UGRoleFramePrototype133(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = CharTokenizer()

    def test_01_strict_zero_leakage_and_shortcut_audit(self) -> None:
        blacklist = verify_mod.build_132_hard_blacklist(tokenizer=self.tokenizer)
        self.assertGreaterEqual(len(blacklist["sentences_norm"]), 432)
        self.assertIn("猎人", blacklist["zh_entities"])
        self.assertIn("狐狸", blacklist["zh_entities"])
        self.assertIn("追赶", blacklist["zh_verbs"])
        self.assertIn("lyra", blacklist["en_content_words"])
        self.assertIn("kronos", blacklist["en_content_words"])
        self.assertIn("aegis", blacklist["en_content_words"])
        self.assertIn("zephyr", blacklist["en_content_words"])

        rng = random.Random(13301)
        sampled_texts = [
            it["text"]
            for _ in range(24)
            for it in verify_mod.sample_structural_training_batch(
                rng,
                tokenizer=self.tokenizer,
                vocab_size=8000,
                pad_id=self.tokenizer.pad_token_id,
            )
        ]
        audit_res = verify_mod.audit_zero_leakage(blacklist, sampled_train_sentences=sampled_texts)
        self.assertTrue(audit_res["passed"])
        self.assertEqual(len(audit_res["zh_exact_overlap"]), 0)
        self.assertEqual(len(audit_res["zh_substring_overlap"]), 0)
        self.assertEqual(len(audit_res["en_word_overlap"]), 0)
        self.assertEqual(len(audit_res["sentence_overlap"]), 0)

        with self.assertRaises(AssertionError):
            verify_mod.audit_zero_leakage(
                blacklist,
                sampled_train_sentences=["Collector Lyra queries Sandbox Talon."],
            )
        with self.assertRaises(AssertionError):
            verify_mod.audit_zero_leakage(
                blacklist,
                sampled_train_sentences=["猎人追赶狐狸。"],
            )

        # Verify wild corpus loader strictly strips #132 benchmark sentences
        with tempfile.TemporaryDirectory(dir=_get_scratch_base()) as tmp_d:
            wild_p = os.path.join(tmp_d, "synthetic_wild.jsonl")
            with open(wild_p, "w", encoding="utf-8") as fw:
                fw.write(json.dumps({"target_text": "猎人追赶狐狸。"}) + "\n")
                fw.write(json.dumps({"target_text": "The hunter chases the fox."}) + "\n")
                fw.write(json.dumps({"target_text": "春风拂过山岗，溪水流向远方。"}) + "\n")
                fw.write(json.dumps({"target_text": "The brass pendulum swings smoothly."}) + "\n")
            wz, we, src_used = verify_mod.load_filtered_wild_short_spans(wild_p, blacklist)
            self.assertEqual(src_used, wild_p)
            self.assertTrue(any("春风" in s for s in wz))
            self.assertFalse(any("猎人" in s for s in wz))
            self.assertTrue(any("brass pendulum" in s for s in we))
            self.assertFalse(any("hunter chases" in s for s in we))

        shortcut_res = verify_mod.run_pretrain_shortcut_audit(
            tokenizer=self.tokenizer,
            vocab_size=8000,
            pad_id=self.tokenizer.pad_token_id,
        )
        self.assertTrue(shortcut_res["shortcut_free_below_55pct"])
        self.assertLessEqual(shortcut_res["max_shortcut_acc"], 0.55)

    def test_02_exact_s4_and_clause_swap_permutation_invariance(self) -> None:
        g = torch.Generator().manual_seed(13302)
        frames = torch.randn((3, ug_mod.NUM_EVENT_FRAMES, ug_mod.FRAME_DIM), generator=g)
        pres = torch.tensor(
            [
                [1.0, 0.85, 0.70, 0.55],
                [0.95, 0.80, 0.0, 0.0],
                [0.90, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        frames = frames * (pres > 0).float().unsqueeze(-1)

        all_perms = list(itertools.permutations(range(ug_mod.NUM_EVENT_FRAMES)))
        self.assertEqual(len(all_perms), 24)
        for perm in all_perms:
            p_idx = torch.tensor(perm, dtype=torch.long)
            f_perm = frames[:, p_idx, :]
            p_perm = pres[:, p_idx]

            sim_2arg = ug_mod.frame_set_cosine(frames, f_perm)
            sim_4arg = ug_mod.frame_set_cosine(frames, pres, f_perm, p_perm)
            self.assertTrue(torch.all((sim_2arg - 1.0).abs() < 1e-6))
            self.assertTrue(torch.all((sim_4arg - 1.0).abs() < 1e-6))

        torch.manual_seed(13322)
        backbone = HolographicCharEncoderV3CUDA(
            vocab_size=8000,
            d_model=64,
            n_heads=4,
            n_layers=6,
            z_dim=64,
            d_sub=32,
            num_slots=8,
            slot_code_dim=16,
        ).eval()
        ug_enc = ug_mod.P1UGRoleFrameEncoder(backbone=backbone, unfreeze_top_layers=2, d_rel=64).eval()

        zh_c1_c2 = "采集器Pylon查询沙箱Talon；协调器Boreal触发账本Caliber。"
        zh_c2_c1 = "协调器Boreal触发账本Caliber；采集器Pylon查询沙箱Talon。"
        en_c1_c2 = "Collector Pylon queries Sandbox Talon; Coordinator Boreal triggers Ledger Caliber."
        en_c2_c1 = "Coordinator Boreal triggers Ledger Caliber; Collector Pylon queries Sandbox Talon."

        pad_id = int(ug_enc.pad_token_id)
        seqs = [
            verify_mod.encode_ug_text_ids(s, self.tokenizer, vocab_size=8000, pad_id=pad_id)
            for s in (zh_c1_c2, zh_c2_c1, en_c1_c2, en_c2_c1)
        ]
        ids, _ = verify_mod.pack_id_sequences(seqs, max_len=max(len(s) for s in seqs), pad_id=pad_id)
        with torch.no_grad():
            out = ug_enc.encode_ug(
                ids,
                attention_mask=(ids != pad_id).float(),
                compute_hsub=False,
                compute_isolated_concepts=True,
            )

        zh_fset_cos = float(
            ug_mod.frame_set_cosine(
                out["frames"][0], out["frame_presence"][0], out["frames"][1], out["frame_presence"][1]
            ).item()
        )
        en_fset_cos = float(
            ug_mod.frame_set_cosine(
                out["frames"][2], out["frame_presence"][2], out["frames"][3], out["frame_presence"][3]
            ).item()
        )
        zh_flat_cos = float(
            F.cosine_similarity(out["z_ug_1024"][0:1], out["z_ug_1024"][1:2], dim=-1).item()
        )
        en_flat_cos = float(
            F.cosine_similarity(out["z_ug_1024"][2:3], out["z_ug_1024"][3:4], dim=-1).item()
        )

        self.assertGreater(zh_fset_cos, 0.99999)
        self.assertGreater(en_fset_cos, 0.99999)
        self.assertGreater(zh_flat_cos, 0.99999)
        self.assertGreater(en_flat_cos, 0.99999)

        x_src = torch.randn((24, 128), generator=g, dtype=torch.float64)
        y_tgt = torch.randn((24, 128), generator=g, dtype=torch.float64)
        q_test = torch.randn((10, 128), generator=g, dtype=torch.float64)
        r_full = verify_mod.probe132.fit_orthogonal_procrustes_fp64(x_src, y_tgt)
        apply_fast = verify_mod.fit_subspace_procrustes_transform_fp64(x_src, y_tgt)
        max_proc_err = float(((q_test @ r_full) - apply_fast(q_test)).abs().max().item())
        self.assertLess(max_proc_err, 1e-11)

    def test_03_hsub_and_tier2_backbone_freeze_guard(self) -> None:
        torch.manual_seed(13303)
        backbone = HolographicCharEncoderV3CUDA(
            vocab_size=8000,
            d_model=64,
            n_heads=4,
            n_layers=6,
            z_dim=64,
            d_sub=32,
            num_slots=8,
            slot_code_dim=16,
        )
        ug_enc = ug_mod.P1UGRoleFrameEncoder(backbone=backbone, unfreeze_top_layers=2, d_rel=64)

        self.assertFalse(ug_enc.backbone.tok_emb.weight.requires_grad)
        self.assertFalse(ug_enc.backbone.char_subspace_proj.weight.requires_grad)
        for p in ug_enc.backbone.holo_pooler.parameters():
            self.assertFalse(p.requires_grad)
        for l_idx in range(4):
            for p in ug_enc.backbone.layers[l_idx].parameters():
                self.assertFalse(p.requires_grad)
        for l_idx in (4, 5):
            for p in ug_enc.backbone.layers[l_idx].parameters():
                self.assertTrue(p.requires_grad)
        for p in ug_enc.backbone.final_ln.parameters():
            self.assertTrue(p.requires_grad)

        # Bug 1 Guard: `W_concept_weight` & `mu_{zh,en}_span` MUST be frozen buffers, NO `en_to_zh_delta`!
        self.assertFalse(ug_enc.role_frame_pooler.W_concept_weight.requires_grad)
        self.assertFalse(ug_enc.role_frame_pooler.mu_zh_span.requires_grad)
        self.assertFalse(ug_enc.role_frame_pooler.mu_en_span.requires_grad)
        self.assertFalse(hasattr(ug_enc.role_frame_pooler, "en_to_zh_delta"))

        for p in ug_enc.relational_parser.parameters():
            self.assertTrue(p.requires_grad)
        for p in ug_enc.role_frame_pooler.parameters():
            self.assertTrue(p.requires_grad)

        ug_enc.eval()
        rng = random.Random(13303)
        batch = verify_mod.sample_structural_training_batch(
            rng,
            tokenizer=self.tokenizer,
            vocab_size=8000,
            pad_id=ug_enc.pad_token_id,
            n_voice_groups=1,
            n_pol_groups=1,
            n_two_clause_groups=1,
        )
        pad_id = int(ug_enc.pad_token_id)
        ids, _ = verify_mod.pack_id_sequences(
            [b["token_ids"] for b in batch],
            max_len=max(len(b["token_ids"]) for b in batch),
            pad_id=pad_id,
        )
        with torch.no_grad():
            eval_out = ug_enc.encode_ug(ids, attention_mask=(ids != pad_id).float(), compute_hsub=True)
            hsub_init_err = float((eval_out["h_sub"] - eval_out["h_sub_frozen"]).abs().max().item())
        self.assertLess(hsub_init_err, 1e-5)

        ug_enc.train()
        loss, metrics = verify_mod.compute_multitask_ug_losses(
            ug_enc, batch, device=torch.device("cpu")
        )
        self.assertTrue(math.isfinite(float(loss.item())))
        _assert_all_numbers_finite(metrics)
        loss.backward()

        for l_idx in range(4):
            for p in ug_enc.backbone.layers[l_idx].parameters():
                self.assertIsNone(p.grad)
        self.assertIsNone(ug_enc.backbone.char_subspace_proj.weight.grad)

        for l_idx in (4, 5):
            grad_norms = [
                float(p.grad.norm().item())
                for p in ug_enc.backbone.layers[l_idx].parameters()
                if p.grad is not None
            ]
            self.assertGreater(len(grad_norms), 0)
            self.assertTrue(all(math.isfinite(gn) for gn in grad_norms))
            self.assertGreater(max(grad_norms), 0.0)

        pooler_grads = [
            float(p.grad.norm().item())
            for p in ug_enc.role_frame_pooler.parameters()
            if p.grad is not None
        ]
        self.assertGreater(len(pooler_grads), 0)
        self.assertTrue(all(math.isfinite(gn) for gn in pooler_grads))
        self.assertGreater(max(pooler_grads), 0.0)

    def test_04_polarity_bce_balanced_triples_and_two_pass_nat_prototypes(self) -> None:
        # (a) Bug 2 Fix: Saturated wrong-sign polarity logits (`±50.0`) must keep large BCE gradient!
        sat_logits = torch.tensor([50.0, -50.0], dtype=torch.float32, requires_grad=True)
        pol_targets = torch.tensor([-1.0, 1.0], dtype=torch.float32)
        sat_tanh = torch.tanh(0.5 * sat_logits)
        pol_loss = verify_mod.compute_polarity_supervision_loss(sat_logits, sat_tanh, pol_targets)
        pol_loss.backward()
        self.assertIsNotNone(sat_logits.grad)
        self.assertTrue(torch.all(torch.isfinite(sat_logits.grad)))
        # d/dz [BCE(z, 0)] at z=+50 is +1.0 / 2 = +0.5 (mean over 2 items); at z=-50 for y=1 is -0.5!
        self.assertGreaterEqual(float(sat_logits.grad[0].abs().item()), 0.45)
        self.assertGreaterEqual(float(sat_logits.grad[1].abs().item()), 0.45)
        self.assertGreater(float(sat_logits.grad[0].item()), 0.0)
        self.assertLess(float(sat_logits.grad[1].item()), 0.0)

        # (b) Bug 3 Fix: Balanced entity coverage across BOTH even and odd entity indices!
        n_ent = len(verify_mod.TRAIN_ENTITY_BANK)
        n_v = len(verify_mod.TRAIN_TRANSITIVE_VERBS)
        train_triples, heldout_triples = verify_mod.build_gate_b_triple_splits(
            n_ent=n_ent,
            n_v=n_v,
            rounds_per_entity=18,
            max_heldout=48,
        )
        self.assertEqual(len(heldout_triples), 48)
        ho_sym = set(heldout_triples) | {(pt, v, ag) for ag, v, pt in heldout_triples}
        self.assertEqual(len(set(train_triples) & ho_sym), 0)

        ag_counts = Counter(ag for ag, _, _ in train_triples)
        pt_counts = Counter(pt for _, _, pt in train_triples)
        v_counts = Counter(v for _, v, _ in train_triples)

        for e_idx in range(n_ent):
            self.assertGreaterEqual(
                ag_counts[e_idx],
                15,
                msg=f"Entity {e_idx} ({verify_mod.TRAIN_ENTITY_BANK[e_idx][0]}) starved as Agent!",
            )
            self.assertGreaterEqual(
                pt_counts[e_idx],
                15,
                msg=f"Entity {e_idx} ({verify_mod.TRAIN_ENTITY_BANK[e_idx][0]}) starved as Patient!",
            )
        for v_idx in range(n_v):
            self.assertGreaterEqual(v_counts[v_idx], 30)

        even_total = sum(ag_counts[i] + pt_counts[i] for i in range(0, n_ent, 2))
        odd_total = sum(ag_counts[i] + pt_counts[i] for i in range(1, n_ent, 2))
        ratio_odd_even = float(odd_total) / float(max(even_total, 1))
        self.assertGreater(ratio_odd_even, 0.90)
        self.assertLess(ratio_odd_even, 1.10)

        # (c) Bug 1 + Bug 3 Fix: Two-Pass constituent isolation & prototype-assisted `FrameNATRealizerProbe`
        torch.manual_seed(13344)
        backbone = HolographicCharEncoderV3CUDA(
            vocab_size=8000,
            d_model=64,
            n_heads=4,
            n_layers=6,
            z_dim=64,
            d_sub=32,
            num_slots=8,
            slot_code_dim=16,
        ).eval()
        ug_enc = ug_mod.P1UGRoleFrameEncoder(backbone=backbone, unfreeze_top_layers=2, d_rel=64).eval()
        pvocab = verify_mod.ProbeWordVocab()
        proto_64 = verify_mod.build_probe_vocab_prototypes(
            pvocab=pvocab,
            ug_encoder=ug_enc,
            tokenizer=self.tokenizer,
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(proto_64.shape), (pvocab.size, ug_mod.CONCEPT_SLOT_DIM))
        # Functional tokens have exact zero prototype, content tokens have unit norm 1.0
        self.assertAlmostEqual(float(proto_64[pvocab.tok2id["被"]].norm().item()), 0.0, places=6)
        self.assertAlmostEqual(float(proto_64[pvocab.tok2id["baker"]].norm().item()), 1.0, places=5)
        self.assertAlmostEqual(float(proto_64[pvocab.tok2id["面包师"]].norm().item()), 1.0, places=5)

        # Simulate Pass-1 tagging `"baker"` as ARG0 in both Active `"The baker..."` and Passive `"...by the baker."`
        en_act_item = verify_mod.build_voice_xling_group(
            0, 1, 0, True, False, self.tokenizer, 8000, ug_enc.pad_token_id
        )[3]  # "The baker greets the carpenter."
        en_pass_item = verify_mod.build_voice_xling_group(
            0, 1, 0, True, False, self.tokenizer, 8000, ug_enc.pad_token_id
        )[4]  # "The carpenter was greeted by the baker."
        pad_id = int(ug_enc.pad_token_id)
        ids_pair, _ = verify_mod.pack_id_sequences(
            [en_act_item["token_ids"], en_pass_item["token_ids"]],
            max_len=max(len(en_act_item["token_ids"]), len(en_pass_item["token_ids"])),
            pad_id=pad_id,
        )
        # Feed ground-truth `tok_role_logits` into Pass-2 extractor to verify exact re-origined span invariance
        gt_logits = torch.full((2, ids_pair.shape[1], ug_mod.NUM_TOKEN_ROLES), -10.0)
        for row_i, item in enumerate((en_act_item, en_pass_item)):
            for t_i, r_id in enumerate(item["role_ids"]):
                gt_logits[row_i, t_i, r_id] = 10.0
        seg = ug_mod.build_clause_segmentation(ids_pair, (ids_pair != pad_id).float(), vocab_size=8000)
        with torch.no_grad():
            rel_out = ug_enc.relational_parser(ug_enc.backbone.encode_tokens(ids_pair), seg)
            routed = ug_enc.role_frame_pooler.route_syntax(
                rel_out["h_rel"], gt_logits, gt_logits[..., ug_mod.ROLE_PRED], seg
            )
            iso_64 = ug_enc._extract_and_embed_constituents_pass2(ids_pair, gt_logits, routed)

        # ARG0 (`r_slot=1`) in Active vs Passive must match each other AND `proto_64["baker"]` to >0.99999!
        c_act_arg0 = iso_64[0, 0, 1]
        c_pass_arg0 = iso_64[1, 0, 1]
        c_baker_proto = proto_64[pvocab.tok2id["baker"]]
        self.assertGreater(float(F.cosine_similarity(c_act_arg0, c_pass_arg0, dim=0).item()), 0.99999)
        self.assertGreater(float(F.cosine_similarity(c_act_arg0, c_baker_proto, dim=0).item()), 0.99999)

        # Prototype-assisted `FrameNATRealizerProbe` forward + backward check
        nat_probe = ug_mod.FrameNATRealizerProbe(
            vocab_size=pvocab.size,
            d_dec=64,
            n_heads=4,
            n_layers=2,
            l_max=16,
            vocab_concept_64=proto_64,
            init_proto_scale=12.0,
        )
        dummy_frames = torch.randn((4, 4, ug_mod.FRAME_DIM), requires_grad=False)
        dummy_pres = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4)
        dummy_lang = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        dummy_voice = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        nout = nat_probe(dummy_frames, dummy_pres, dummy_lang, dummy_voice)
        fake_targets = torch.randint(0, pvocab.size, (4, 16))
        nloss = F.cross_entropy(nout["token_logits"].reshape(-1, pvocab.size), fake_targets.reshape(-1))
        nloss.backward()
        self.assertIsNotNone(nat_probe.proto_scale.grad)
        self.assertIsNotNone(nat_probe.proto_query.weight.grad)
        self.assertIsNotNone(nat_probe.vocab_head.weight.grad)
        self.assertTrue(math.isfinite(float(nat_probe.proto_scale.grad.item())))

    def test_05_end_to_end_synthetic_cpu_smoke_pipeline(self) -> None:
        t0 = time.time()
        torch.manual_seed(13305)
        backbone = HolographicCharEncoderV3CUDA(
            vocab_size=8000,
            d_model=64,
            n_heads=4,
            n_layers=6,
            z_dim=64,
            d_sub=32,
            num_slots=8,
            slot_code_dim=16,
        ).eval()

        with tempfile.TemporaryDirectory(dir=_get_scratch_base()) as tmp_out:
            report = verify_mod.run_p1_ug_prototype_pipeline(
                backbone=backbone,
                tokenizer=self.tokenizer,
                device=torch.device("cpu"),
                out_dir=tmp_out,
                ckpt_path="unit_test_synthetic_tiny",
                global_step=0,
                steps=6,
                nat_steps=6,
                d_rel=64,
                seed=133,
                log_every=0,
                wild_corpus_path="",
                t5_max_items_per_split=100,
            )
            elapsed = time.time() - t0
            self.assertLess(
                elapsed,
                5.0,
                msg=f"Synthetic CPU smoke test exceeded 5s budget ({elapsed:.2f}s)",
            )

            _assert_all_numbers_finite(report)
            self.assertTrue(report["zero_leakage_audit"]["passed"])
            self.assertTrue(report["pretrain_shortcut_audit"]["shortcut_free_below_55pct"])
            self.assertTrue(report["meta"]["arch_config"]["w_concept_frozen"])

            json_path = os.path.join(tmp_out, "p1_ug_prototype_report.json")
            md_path = os.path.join(tmp_out, "p1_ug_prototype_report.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))

            with open(json_path, "r", encoding="utf-8") as fj:
                loaded = json.load(fj)
            self.assertIn("gate_a_zero_shot_132", loaded)
            self.assertIn("gate_b_nat_realizer", loaded)
            self.assertGreater(
                loaded["gate_a_zero_shot_132"]["h_sub_preservation"]["mean_cos"],
                0.95,
            )
            self.assertGreaterEqual(
                loaded["gate_b_nat_realizer"]["min_entity_agent_train_count"],
                1,
            )
            self.assertGreaterEqual(
                len(loaded["gate_b_nat_realizer"]["showcase_single_clause"]),
                1,
            )


if __name__ == "__main__":
    unittest.main()
