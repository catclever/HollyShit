#!/usr/bin/env python3
"""Fast CPU tests for the Phase 4 v4.6 cartridge trainer + 6-gate eval suite (#127).

No real checkpoints: tiny random ``SimplexFlowBrocaV43`` (d_flow=64, 2 layers, real 8000-char vocab),
vocab-2000 cartridge (local omni sample, synthetic fallback), a fake P1 encoder, synthetic bilingual turns.

Run:  .venv/bin/python -m unittest tests.test_phase4_v46_cartridge_trainer -v
"""

from __future__ import annotations

import collections
import copy
import os
import random
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.p15_en_bpe_cartridge import AlphaBPECartridge, iter_bpe_train_words  # noqa: E402
from model.phase4_v46_cartridge_left_brain import COARSE_ADAPTER, EN_ADAPTER, CartridgeLeftBrainV46  # noqa: E402
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5  # noqa: E402
from tests.test_p15_en_bpe_cartridge import EXTRA_CHARS, _load_corpus  # noqa: E402
from tests.test_phase4_v46_cartridge_left_brain import D, _tiny_base  # noqa: E402
from training.core.char_tokenizer import CharTokenizer  # noqa: E402
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis  # noqa: E402
from training.phase4_v46_eval_suite import (  # noqa: E402
    build_v46_eval_pack,
    compute_chrf,
    compute_word_order_metrics,
    evaluate_v46_six_gates,
    format_v46_markdown_report,
)
from training.train_phase4_v46_cartridge_left_brain_cuda import (  # noqa: E402
    PairPoolSampler,
    build_en_batch,
    build_gate_batch,
    build_zh_coarse_batch,
    compute_mode_loss,
    load_piece_init,
    parse_args,
    train_phase4_v46,
)

ZH_PAIRS: List[Tuple[str, str]] = [
    ("请介绍一下北京的天气。", "北京今天天气晴朗，气温二十五度，适合出门散步。"),
    ("你喜欢什么运动？", "我喜欢跑步和游泳，每周锻炼三次，身体越来越好。"),
    ("怎么学习数学？", "每天坚持练习，认真复习错题，慢慢就会进步。"),
    ("介绍一下苹果公司。", "苹果公司AAPL今天股价上涨，市场反应很好。"),
    ("周末有什么计划？", "周末我打算去公园看书，然后和朋友一起吃饭。"),
    ("如何保持健康？", "多喝水，早睡早起，保持好心情最重要。"),
]
EN_PAIRS: List[Tuple[str, str]] = [
    ("What is the price of AAPL in 2024?", "The price of AAPL was 182 dollars in 2024."),
    ("How do I build a great team?", "Clear communication builds strong trust in the team."),
    ("Describe a calm morning walk.", "The fresh morning air felt quiet and calm."),
    ("Give advice for studying math.", "Daily practice makes problem solving much easier."),
    ("Why do backups matter for NASA?", "NASA keeps regular backups of important project files."),
    ("Summarize the weather today.", "Light rain will clear before the late afternoon."),
]
VAL_PAIRS: List[Tuple[str, str]] = [
    ("今天北京天气怎么样？", "今天北京有小雨，记得带伞出门。"),
    ("你周末做什么？", "我周末在家看书，也去公园跑步。"),
    ("What did IBM report in 2023?", "IBM reported strong growth in 2023 with new products."),
    ("How should I start a project?", "Start with a clear plan and simple goals for the team."),
    ("介绍一下NASA。", "NASA是美国的航天机构，负责太空探索。"),
]


class FakeP1EncoderV2(nn.Module):
    """Deterministic P1 v3 stand-in with the full interface used by the trainer/eval
    (``encode_dual`` incl. h_tokens/h_sub/s_pool, ``encode_tokens``, ``z_dim``/``d_model``/``d_sub``)."""

    def __init__(self, d: int = D, d_sub: int = 8, vocab: int = 8000) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(11)
        self.emb = nn.Parameter(torch.randn(vocab, d, generator=g), requires_grad=False)
        self.sub = nn.Parameter(torch.randn(d, d_sub, generator=g) / d ** 0.5, requires_grad=False)
        self.z_dim, self.d_model, self.d_sub, self.vocab_size = d, d, d_sub, vocab

    def encode_tokens(self, ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = torch.ones_like(ids, dtype=torch.float32) if attention_mask is None else attention_mask.float()
        return self.emb[ids.clamp(0, self.vocab_size - 1)] * m.unsqueeze(-1)

    def encode_dual(self, ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                    return_hidden: bool = False, **_: Any) -> Dict[str, torch.Tensor]:
        m = torch.ones_like(ids, dtype=torch.float32) if attention_mask is None else attention_mask.float()
        h = self.encode_tokens(ids, m)
        z = h.sum(1) / m.sum(1, keepdim=True).clamp(min=1.0) * 3.0
        out = {"z_god": z, "s_pool": z.clone(), "h_sub": h @ self.sub}
        if return_hidden:
            out["h_tokens"] = h
        return out


def _snapshot(params: List[torch.nn.Parameter]) -> List[torch.Tensor]:
    return [p.detach().clone() for p in params]


def _all_equal(params: List[torch.nn.Parameter], snap: List[torch.Tensor]) -> bool:
    return all(torch.equal(p, s) for p, s in zip(params, snap))


class TestV46EnMetrics(unittest.TestCase):
    def test_chrf(self) -> None:
        self.assertAlmostEqual(compute_chrf("the cat sat", "the cat sat"), 1.0)
        self.assertEqual(compute_chrf("", ""), 1.0)
        self.assertEqual(compute_chrf("abc", ""), 0.0)
        self.assertGreater(compute_chrf("the cat sat", "the cat sits"), compute_chrf("xyz qq", "the cat sits"))
        self.assertLess(compute_chrf("the cat sat", "the cat sat on the mat"), 1.0)
        self.assertAlmostEqual(compute_chrf("ok", "ok"), 1.0)
        # Short-stub penalty: 1-char prediction of a longer ref must not score inflated precision
        self.assertLess(compute_chrf("a", "abcdef"), 0.1)

    def test_word_order_metrics(self) -> None:
        ref = "the quick brown fox jumps over the lazy dog"
        ex = compute_word_order_metrics(ref, ref)
        self.assertEqual(ex["order_ret"], 1.0)
        self.assertEqual(ex["word_bigram_f1"], 1.0)
        self.assertEqual(ex["word_repeat_rate"], 0.0)
        self.assertEqual(ex["word_omit_rate"], 0.0)
        shuf = " ".join(reversed(ref.split()))  # 100% word overlap, order destroyed
        sm = compute_word_order_metrics(shuf, ref)
        self.assertEqual(sm["word_omit_rate"], 0.0)
        self.assertLess(sm["order_ret"], 0.35)
        self.assertLess(sm["word_bigram_f1"], 0.2)
        st = compute_word_order_metrics("the the quick quick brown brown fox", "the quick brown fox")
        self.assertGreater(st["word_repeat_rate"], 0.4)
        dr = compute_word_order_metrics("the fox", ref)
        self.assertGreater(dr["word_omit_rate"], 0.7)
        self.assertEqual(dr["order_ret"], 1.0)  # what remains is in order


class TestV46Trainer(unittest.TestCase):
    cart: AlphaBPECartridge

    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = CharTokenizer()
        tr_beats, _, has_sample = _load_corpus()
        wf: collections.Counter = collections.Counter()
        for b in tr_beats:
            wf.update(iter_bpe_train_words(b))
        for _, t in EN_PAIRS + VAL_PAIRS:
            wf.update(iter_bpe_train_words(t))
        cls.cart = AlphaBPECartridge.build(
            wf, tr_beats + [t for _, t in EN_PAIRS], vocab_size=2000 if has_sample else 300,
            extra_passthrough_chars=EXTRA_CHARS, char_tok=cls.tok,
        )
        g = torch.Generator().manual_seed(5)
        cls.piece_desc = torch.randn(cls.cart.n_pieces, 40, generator=g)
        cls.piece_zgod = torch.randn(cls.cart.n_pieces, D, generator=g)
        cls.encoder = FakeP1EncoderV2()
        cls.whitener = PureZGodWhitenerV5(d_z=D, principal_rank=8)
        cls.basis = PrincipalSubspaceBasis(d_z=D)
        cls.basis.fit(torch.randn(256, D, generator=g))
        cls.sampler = PairPoolSampler(cls.tok, ZH_PAIRS, EN_PAIRS, VAL_PAIRS)

    def _model(self) -> Tuple[CartridgeLeftBrainV46, Any, Any]:
        ref, ref_lp = _tiny_base(seed=0)
        lb = CartridgeLeftBrainV46(copy.deepcopy(ref), copy.deepcopy(ref_lp), lora_r=4, lora_alpha=8.0, lora_len_pred=True)
        lb.mount_cartridge(self.cart, piece_desc=self.piece_desc, piece_zgod=self.piece_zgod)
        return lb, ref, ref_lp

    def _args(self, out_dir: str, *extra: str):
        return parse_args([
            "--output_dir", out_dir, "--max_steps", "4", "--batch_size", "4", "--grad_accum", "1",
            "--warmup_steps", "1", "--eval_every", "0", "--save_every", "1", "--log_every", "1",
            "--coarse_ks", "8,4", "--device", "cpu", *extra,
        ])

    def _train(self, model, args, **kw):
        return train_phase4_v46(args, model=model, encoder=self.encoder, cart=self.cart, tokenizer=self.tok,
                                sampler=self.sampler, basis=self.basis, whitener=self.whitener,
                                device=torch.device("cpu"), **kw)

    # ------------------------------------------------------------------ batches & grads
    def test_mode_losses_grad_isolation(self) -> None:
        lb, _, _ = self._model()
        lb.train()
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            args = self._args(td)
        rng, gen = random.Random(0), torch.Generator().manual_seed(0)
        groups = {
            "en": {id(p) for p in lb.trainable_parameters("en")},
            "zh_coarse": {id(p) for p in lb.trainable_parameters("zh_coarse")},
            "gate": {id(p) for p in lb.trainable_parameters("gate")},
        }
        builders = {
            "en": lambda: build_en_batch(lb, self.sampler, self.encoder, self.whitener, self.basis, args, rng, gen, dev),
            "zh_coarse": lambda: build_zh_coarse_batch(lb, self.sampler, self.encoder, self.whitener, self.basis, args, rng, gen, dev, tokenizer=self.tok),
            "gate": lambda: build_gate_batch(lb, self.sampler, self.encoder, self.whitener, self.basis, args, rng, gen, dev),
        }
        for mode, build in builders.items():
            with self.subTest(mode=mode):
                batch = build()
                self.assertIsNotNone(batch)
                if mode == "en":
                    self.assertTrue(all(self.cart.is_encodable(t) for t in batch["texts"]))
                    self.assertEqual(set(batch["k_mode"].tolist()) <= {0, 1}, True)
                    self.assertLess(int(batch["a_ids"].max()), self.cart.vocab_size)
                if mode == "zh_coarse":
                    self.assertLessEqual(int(batch["tgt_len"].max()), int(args.max_canvas_len_zh))
                if mode == "gate":
                    self.assertEqual(set(batch["labels"].tolist()), {0, 1})
                lb.zero_grad(set_to_none=True)
                loss, metrics = compute_mode_loss(lb, mode, batch, args)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                n_nonzero = 0
                for n, p in lb.named_parameters():
                    if p.grad is not None and float(p.grad.abs().sum()) > 0:
                        self.assertIn(id(p), groups[mode], f"{mode}: unexpected grad on {n}")
                        n_nonzero += 1
                self.assertGreater(n_nonzero, 0)
                base_grads = [p.grad for n, p in lb.base.named_parameters() if "lora_" not in n]
                self.assertTrue(all(g is None for g in base_grads))

    # ---------------------------------------------------------------------- e2e smoke
    def test_train_all_smoke_exports_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
            # (A) continuous 4 steps
            lb_a, ref, ref_lp = self._model()
            rep_a = self._train(lb_a, self._args(td_a))
            self.assertEqual((rep_a["start_step"], rep_a["end_step"]), (0, 4))
            self.assertTrue(rep_a["base_frozen_verified"])
            for n, p in lb_a.base.named_parameters():
                if "lora_" not in n:
                    self.assertTrue(torch.equal(p, ref.get_parameter(n.replace(".base.", ".")) if ".base." in n else ref.get_parameter(n)), n)
            last = rep_a["history"][-1]
            for k in ("en/loss_total", "zh_coarse/loss_total", "gate/loss_total"):
                self.assertIn(k, last)
                self.assertTrue(torch.isfinite(torch.tensor(last[k])))
            self.assertIn("en/loss_format", last)
            for fn in ("phase4_v46_cartridge_adapters_bf16.safetensors", "phase4_v46_cartridge_adapters_fp32.safetensors",
                       "phase4_v46_report.json", "phase4_v46_report.md", "resume_latest.pt"):
                self.assertTrue(os.path.isfile(os.path.join(td_a, fn)), fn)
            # exports: zero base keys, reload cleanly (fp32 exact, bf16 rounded)
            from safetensors import safe_open

            for fn in ("phase4_v46_cartridge_adapters_bf16.safetensors", "phase4_v46_cartridge_adapters_fp32.safetensors"):
                with safe_open(os.path.join(td_a, fn), framework="pt", device="cpu") as f:
                    self.assertTrue(all(k.split(".")[0] in ("lora", "en", "gate") for k in f.keys()))
            lb_r, _, _ = self._model()
            lb_r.unmount_cartridge()
            lb_r.mount_cartridge(self.cart, weights_path=os.path.join(td_a, "phase4_v46_cartridge_adapters_fp32.safetensors"))
            for k, v in lb_a.adapter_state().items():
                self.assertTrue(torch.equal(v, lb_r.adapter_state()[k]), k)
            lb_r.mount_cartridge(self.cart, weights_path=os.path.join(td_a, "phase4_v46_cartridge_adapters_bf16.safetensors"))
            st_r = lb_r.adapter_state()
            for k, v in lb_a.adapter_state().items():
                exp = v.to(torch.bfloat16).to(v.dtype) if v.is_floating_point() else v
                self.assertTrue(torch.equal(exp, st_r[k]), k)

            # (B) interrupted after 2 steps (same 4-step schedule), then resume 2 -> 4 on a fresh model;
            # must match the continuous run exactly (adapters + optimizer + scheduler + all RNG streams)
            lb_b1, _, _ = self._model()
            rep_b1 = self._train(lb_b1, self._args(td_b, "--stop_after_step", "2"))
            self.assertEqual((rep_b1["start_step"], rep_b1["end_step"]), (0, 2))
            lb_b2, _, _ = self._model()
            rep_b2 = self._train(lb_b2, self._args(td_b))
            self.assertEqual((rep_b2["start_step"], rep_b2["end_step"]), (2, 4))
            self.assertEqual([int(h["step"]) for h in rep_b2["history"]], [1, 2, 3, 4])
            st_a, st_b = lb_a.adapter_state(), lb_b2.adapter_state()
            max_diff = max(float((st_a[k].float() - st_b[k].float()).abs().max()) for k in st_a)
            self.assertLess(max_diff, 1e-6)

    def test_selective_stages_leave_inactive_unchanged(self) -> None:
        for stage, active in (("en_only", "en"), ("coarse_only", "zh_coarse"), ("gate_only", "gate")):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as td:
                lb, ref, _ = self._model()
                groups = {m: lb.trainable_parameters(m) for m in ("en", "zh_coarse", "gate")}
                snaps = {m: _snapshot(ps) for m, ps in groups.items()}
                rep = self._train(lb, self._args(td, "--train_stage", stage, "--max_steps", "1"))
                self.assertEqual(rep["modes"], [active])
                self.assertTrue(rep["base_frozen_verified"])
                for m in groups:
                    if m == active:
                        self.assertFalse(_all_equal(groups[m], snaps[m]), f"{stage}: {m} did not train")
                    else:
                        self.assertTrue(_all_equal(groups[m], snaps[m]), f"{stage}: inactive {m} changed")
                last = rep["history"][-1]
                self.assertIn(f"{active}/loss_total", last)
                self.assertEqual([k for k in last if "/" in k and not k.startswith(active + "/")], [])

    def test_train_with_milestone_eval_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lb, _, _ = self._model()
            pack = build_v46_eval_pack(VAL_PAIRS, self.encoder, self.tok, self.whitener, self.cart, torch.device("cpu"))
            cfg = {"k_candidates": 2, "num_rounds": 1, "ode_steps_per_round": 1, "batch_size": 8, "showcase_n": 2}
            rep = self._train(lb, self._args(td, "--max_steps", "2", "--eval_every", "2"), eval_pack=pack, eval_cfg=cfg)
            for s in (0, 2):
                for ext in ("json", "md"):
                    self.assertTrue(os.path.isfile(os.path.join(td, f"eval_step_{s:06d}.{ext}")), (s, ext))
            self.assertEqual(rep["step0_ref"]["step"], 0)
            self.assertEqual(rep["final_eval"]["step"], 2)
            self.assertTrue(rep["final_eval"]["gate1"]["bit_exact_ok"])
            self.assertIn("g6_lang_gate_noisy_acc", rep["final_eval"]["verdict_gates"])
            with open(os.path.join(td, "phase4_v46_report.md"), encoding="utf-8") as f:
                self.assertIn("6-Gate Report", f.read())

    # ------------------------------------------------------------------------- eval
    def test_six_gate_eval_and_markdown(self) -> None:
        lb, ref, _ = self._model()
        dev = torch.device("cpu")
        pack = build_v46_eval_pack(VAL_PAIRS + ZH_PAIRS[:2] + EN_PAIRS[:2], self.encoder, self.tok, self.whitener, self.cart, dev)
        self.assertGreater(len(pack["zh"]["texts"]), 1)
        self.assertGreater(len(pack["en"]["texts"]), 1)
        cfg = {"k_candidates": 2, "num_rounds": 1, "ode_steps_per_round": 1, "batch_size": 8, "coarse_ks": (8, 4), "showcase_n": 3}
        ev = evaluate_v46_six_gates(lb, self.encoder, self.tok, pack, self.basis, self.whitener, dev, cfg=cfg, step=0)
        for i in range(1, 7):
            self.assertIsInstance(ev[f"gate{i}"], dict)
        self.assertTrue(ev["gate1"]["bit_exact_ok"])
        for key in ("CharAcc", "EntRec", "LenMAE", "RT_cos"):
            self.assertIn(key, ev["gate1"])
        for key in ("RT_cos", "SemR@1", "LenMAE", "SwapWin", "CondSwap", "ZM_R@1"):
            self.assertIn(key, ev["gate2"]["k8"])
        for key in ("EnValid_pct", "OmniLexValid_pct", "RT_cos", "SemR@1", "LenMAE_slots", "LenMAE_chars"):
            self.assertIn(key, ev["gate3"]["en_k1024"])
            self.assertIn(key, ev["gate3"]["en_k8"])
        for key in ("chrF", "OrderRet", "WordBigramF1", "WordRepeatRate", "WordOmitRate"):
            self.assertIn(key, ev["gate4"]["en_k1024"])
        self.assertIn("EnEntRec", ev["gate5"])
        self.assertGreater(ev["gate5"]["n_entities"], 0)  # AAPL / 2024 / IBM / NASA present in ctx
        for cond in ("clean_k1024", "coarse_k8", "noisy_coarse_cos065"):
            for key in ("binary_acc_pct", "pure_zh_fp_pct", "mixed_to_en_pct"):
                self.assertIn(key, ev["gate6"][cond])
        self.assertTrue(all(isinstance(v, bool) for v in ev["verdict_gates"].values()))
        self.assertTrue(ev["verdict_gates"]["g1_zh_exact_bit_exact"])
        buckets = {r["bucket"] for r in ev["showcase"]}
        self.assertTrue({"zh_exact", "zh_coarse", "en_exact", "en_coarse", "mixed_batch"} <= buckets)
        md = format_v46_markdown_report(ev, step0_ref=ev)
        self.assertIn("Gate 6", md)
        self.assertIn("Verdict", md)
        self.assertIn("+0.0000", md)  # deltas vs step0 rendered
        self.assertEqual(lb.mode, "zh_exact")
        # unadapted-base check still holds after perturbing coarse LoRA (zh_exact never uses it)
        with torch.no_grad():
            for _, p in lb._lora_params(COARSE_ADAPTER):
                p.normal_(std=0.1)
        ev2 = evaluate_v46_six_gates(lb, self.encoder, self.tok, pack, self.basis, self.whitener, dev,
                                     cfg={**cfg, "showcase_n": 1}, step=1, step0_ref=ev, ref_model=ref)
        self.assertTrue(ev2["gate1"]["bit_exact_ok"])
        self.assertEqual(ev2["gate1"]["RT_cos"], ev["gate1"]["RT_cos"])  # frozen #098 path unchanged
        # optional Gate 2 GTA pack (canonical val_gta_eval_pack schema with distinct gt_z_raw vs v6_tf_fused_z_wht)
        g_gta = torch.Generator().manual_seed(99)
        gta_pack = {
            "beat_texts": pack["zh"]["texts"],
            "beat_ctxs": pack["zh"]["ctx"],
            "gt_z_raw": pack["zh"]["z_raw"],
            "v6_tf_fused_z_wht": pack["zh"]["z_wht"] + 0.1 * torch.randn(pack["zh"]["z_wht"].shape, generator=g_gta),
        }
        ev3 = evaluate_v46_six_gates(lb, self.encoder, self.tok, pack, self.basis, self.whitener, dev,
                                     cfg={**cfg, "showcase_n": 1}, step=2, step0_ref=ev, gta_eval=gta_pack)
        self.assertIn("v6_tf_fused_k128", ev3["gate2"])
        for key in ("RT_cos", "SemR@1", "LenMAE", "SwapWin", "CondSwap", "ZM_R@1"):
            self.assertIn(key, ev3["gate2"]["v6_tf_fused_k128"])
        self.assertIn("v6_tf_fused_k128", format_v46_markdown_report(ev3, step0_ref=ev))

    def test_guards_resume_errors_piece_cache_and_cartless_coarse(self) -> None:
        dev = torch.device("cpu")
        # 1. Graveyard #120 guard: zh_coarse rejects exact k >= d_z
        lb, _, _ = self._model()
        with tempfile.TemporaryDirectory() as td:
            bad_args = self._args(td, "--coarse_ks", f"{D},4")
            with self.assertRaises(ValueError):
                build_zh_coarse_batch(
                    lb, self.sampler, self.encoder, self.whitener, self.basis,
                    bad_args, random.Random(0), torch.Generator().manual_seed(0), dev, tokenizer=self.tok,
                )
        # 2. Explicit missing --resume_ckpt raises FileNotFoundError; cross-stage resume raises ValueError
        with tempfile.TemporaryDirectory() as td:
            lb2, _, _ = self._model()
            with self.assertRaises(FileNotFoundError):
                self._train(lb2, self._args(td, "--resume_ckpt", os.path.join(td, "missing.pt")))
            self._train(lb2, self._args(td, "--train_stage", "en_only", "--max_steps", "1"))
            lb3, _, _ = self._model()
            with self.assertRaises(ValueError):
                self._train(lb3, self._args(td, "--train_stage", "coarse_only", "--max_steps", "2"))
        # 3. piece_init_cache write, hit, and pieces_hash invalidation
        calls = {"n": 0}

        def _fake_enc(texts: List[str]) -> torch.Tensor:
            calls["n"] += 1
            return torch.ones((len(texts), 8), dtype=torch.float32)

        with tempfile.TemporaryDirectory() as td:
            d1, z1 = load_piece_init(self.cart, td, _fake_enc, _fake_enc)
            self.assertGreater(calls["n"], 0)
            c_after_build = calls["n"]
            d2, z2 = load_piece_init(self.cart, td, _fake_enc, _fake_enc)
            self.assertEqual(calls["n"], c_after_build)  # cache hit
            self.assertTrue(torch.equal(d1, d2) and torch.equal(z1, z2))
            ck_p = os.path.join(td, "piece_init_cache.pt")
            ck = torch.load(ck_p, map_location="cpu", weights_only=True)
            ck["pieces_hash"] = "stale_hash"
            torch.save(ck, ck_p)
            load_piece_init(self.cart, td, _fake_enc, _fake_enc)
            self.assertGreater(calls["n"], c_after_build)  # recomputed on hash mismatch
        # 4. coarse_only runs cleanly without mounting an EN cartridge
        with tempfile.TemporaryDirectory() as td:
            ref, ref_lp = _tiny_base(seed=0)
            lb_zh = CartridgeLeftBrainV46(copy.deepcopy(ref), copy.deepcopy(ref_lp), lora_r=4, lora_alpha=8.0, lora_len_pred=True)
            pack_zh = build_v46_eval_pack(VAL_PAIRS, self.encoder, self.tok, self.whitener, None, dev)
            cfg = {"k_candidates": 2, "num_rounds": 1, "ode_steps_per_round": 1, "batch_size": 8, "coarse_ks": (8, 4), "showcase_n": 1}
            rep = train_phase4_v46(
                self._args(td, "--train_stage", "coarse_only", "--max_steps", "1", "--eval_every", "1"),
                model=lb_zh, encoder=self.encoder, cart=None, tokenizer=self.tok, sampler=self.sampler,
                basis=self.basis, whitener=self.whitener, eval_pack=pack_zh, eval_cfg=cfg, device=dev,
            )
            self.assertTrue(rep["base_frozen_verified"])
            self.assertTrue(rep["final_eval"]["gate1"]["bit_exact_ok"])


if __name__ == "__main__":
    unittest.main()
