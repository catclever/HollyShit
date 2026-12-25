#!/usr/bin/env python3
"""Unit tests for the Phase 4 v4.6 Cartridge Left Brain (#126).

Fast: tiny random ``SimplexFlowBrocaV43`` (d_flow=64, 2 layers, real 8000-char vocab), a small
vocab-2000 ``AlphaBPECartridge`` built from the local omni EN sample (synthetic fallback), fake
descriptors and a fake P1 encoder. One optional test loads the real #098 checkpoint (skipped if
absent, or when ``P46_SKIP_REAL=1``).

Run:  .venv/bin/python -m unittest tests.test_phase4_v46_cartridge_left_brain -v
"""

from __future__ import annotations

import collections
import copy
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.p15_en_bpe_cartridge import N_SPECIAL, PAD_ID, UNK_ID, AlphaBPECartridge, iter_bpe_train_words, iter_prior_words  # noqa: E402
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor  # noqa: E402
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43  # noqa: E402
from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1  # noqa: E402
from model.phase4_v46_cartridge_left_brain import (  # noqa: E402
    COARSE_ADAPTER,
    EN_ADAPTER,
    CartridgeLeftBrainV46,
    LangGateV46,
    LoRALinear,
    load_frozen_098,
    neutralize_wordless_prior,
    noisy_coarse_augment,
    project_piece_descriptors,
)
from tests.test_p15_en_bpe_cartridge import EXTRA_CHARS, _load_corpus  # noqa: E402
from training.core.char_tokenizer import CharTokenizer  # noqa: E402

D = 32  # d_z = d_model = d_macro = d_ctx for the tiny model
REAL_CKPT = os.path.join(PROJECT_ROOT, "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors")


class FakeP1Encoder(nn.Module):
    """Deterministic stand-in for frozen P1 v3: masked-mean char embedding as z_god."""

    def __init__(self, d: int = D, vocab: int = 8000) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.emb = nn.Parameter(torch.randn(vocab, d, generator=g), requires_grad=False)

    def encode_dual(self, ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, **_: Any) -> Dict[str, torch.Tensor]:
        m = torch.ones_like(ids, dtype=torch.float32) if attention_mask is None else attention_mask.float()
        e = self.emb[ids.clamp(0, self.emb.size(0) - 1)]
        return {"z_god": (e * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1.0)}


def _tiny_base(seed: int = 0) -> tuple:
    torch.manual_seed(seed)
    base = SimplexFlowBrocaV43(
        d_z=D, d_model=D, d_macro=D, d_ctx=D, d_flow=64, d_ptr=16, n_layers=2, n_heads=4,
        vocab_size=8000, max_beats=16, stabilize_bf16=True,
    ).eval()
    lp = AnchorV4ChunkLengthPredictor(d_z=D, d_model=D, d_macro=D, d_ctx=D, hidden_dim=64, max_beats=16).eval()
    for p in list(base.parameters()) + list(lp.parameters()):
        p.requires_grad_(False)
    return base, lp


def _inputs(bsz: int, seed: int = 1) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "z_raw": torch.randn(bsz, D, generator=g),
        "z_wht": torch.randn(bsz, D, generator=g),
        "z_macro": torch.randn(bsz, D, generator=g),
        "ctx": torch.randn(bsz, 5, D, generator=g),
        "ctx_mask": torch.ones(bsz, 5),
        "a_tok": torch.randn(bsz, 6, D, generator=g),
        "a_ids": torch.randint(260, 600, (bsz, 6), generator=g),
        "a_mask": torch.ones(bsz, 6),
    }


class TestPhase4V46CartridgeLeftBrain(unittest.TestCase):
    cart: AlphaBPECartridge

    @classmethod
    def setUpClass(cls) -> None:
        cls.ctok = CharTokenizer()
        tr_beats, cls.val_beats, has_sample = _load_corpus()
        wf: collections.Counter = collections.Counter()
        for b in tr_beats:
            wf.update(iter_bpe_train_words(b))
        cls.cart = AlphaBPECartridge.build(
            wf, tr_beats, vocab_size=2000 if has_sample else 300, extra_passthrough_chars=EXTRA_CHARS, char_tok=cls.ctok
        )
        g = torch.Generator().manual_seed(3)
        cls.piece_desc = torch.randn(cls.cart.n_pieces, 40, generator=g)
        cls.piece_zgod = torch.randn(cls.cart.n_pieces, D, generator=g)
        cls.encoder = FakeP1Encoder()

    def setUp(self) -> None:
        self.ref, self.ref_lp = _tiny_base()
        base, lp = copy.deepcopy(self.ref), copy.deepcopy(self.ref_lp)
        self.lb = CartridgeLeftBrainV46(base, lp, lora_r=4, lora_alpha=8.0, lora_len_pred=True).eval()
        self.lb.mount_cartridge(self.cart, piece_desc=self.piece_desc, piece_zgod=self.piece_zgod)

    # ----------------------------------------------------------------- helpers
    def _fwd_args(self, inp: Dict[str, torch.Tensor], vocab: int, seq: int = 9, seed: int = 5):
        g = torch.Generator().manual_seed(seed)
        b = inp["z_wht"].size(0)
        z_t = torch.randn(b, seq, vocab, generator=g)
        t = torch.rand(b, generator=g)
        cmask = torch.ones(b, seq)
        cmask[0, -2:] = 0.0
        return (z_t, t, cmask, inp["z_wht"]), dict(
            z_macro_wht=inp["z_macro"], ctx_tokens=inp["ctx"], ctx_mask=inp["ctx_mask"],
            a_tokens=inp["a_tok"], a_ids=inp["a_ids"], a_mask=inp["a_mask"],
        )

    def _en_batch(self, texts: List[str]):
        encs = [self.cart.encode(t) for t in texts]
        L = max(len(e) for e in encs)
        ids = torch.full((len(texts), L), PAD_ID, dtype=torch.long)
        lead = torch.zeros((len(texts), L), dtype=torch.long)
        case = torch.zeros((len(texts), L), dtype=torch.long)
        for i, e in enumerate(encs):
            ids[i, : len(e)] = torch.tensor(e.ids)
            lead[i, : len(e)] = torch.tensor(e.lead_space)
            case[i, : len(e)] = torch.tensor(e.case)
        return ids, torch.tensor([len(e) for e in encs]), lead, case

    # ------------------------------------------------------------------- LoRA
    def test_lora_linear_exactness(self) -> None:
        torch.manual_seed(0)
        lin = nn.Linear(8, 5)
        w = LoRALinear(lin)
        w.add_adapter("a", r=2, alpha=4.0)
        x = torch.randn(3, 8)
        self.assertTrue(torch.equal(w(x), lin(x)))
        w.set_active_adapter("a")
        self.assertTrue(torch.equal(w(x), lin(x)))  # zero-init B
        with torch.no_grad():
            w.lora_B["a"].normal_()
        self.assertFalse(torch.equal(w(x), lin(x)))
        w.set_active_adapter(None)
        self.assertTrue(torch.equal(w(x), lin(x)))
        w.remove_adapter("a")
        self.assertIsNone(w.active_adapter)
        self.assertIs(w.weight, lin.weight)

    def test_lora_injected_targets(self) -> None:
        names = set(self.lb._lora)
        for blk in ("sa_qkv", "sa_out", "ca_q", "ca_kv", "ca_out", "ffn.0", "ffn.2", "adaln.1"):
            self.assertIn(f"base.blocks.0.{blk}", names)
        for top in ("chunk_intent_proj", "chunk_feat_proj.0", "chunk_feat_proj.2", "z_internal_phrase_proj.0",
                    "z_internal_phrase_proj.3", "macro_feat_proj", "macro_kv_proj", "ctx_proj", "slot_in_proj"):
            self.assertIn(f"base.{top}", names)
        self.assertFalse(any("span_pointer" in n or "vocab_head" in n for n in names))
        self.assertEqual(set(self.lb._lora_len), {"length_predictor.mlp.0", "length_predictor.mlp.2"})

    # ------------------------------------------------------------- zh parity
    def test_zh_exact_forward_bit_exact(self) -> None:
        inp = _inputs(3)
        args, kw = self._fwd_args(inp, 8000)
        with torch.no_grad():
            p_ref, g_ref, a_ref = self.ref(*args, **kw)
            p, g, a = self.lb("zh_exact", *args, **kw)
        self.assertTrue(torch.equal(p_ref, p))
        self.assertTrue(torch.equal(g_ref, g))
        self.assertTrue(torch.equal(a_ref["log_p1"], a["log_p1"]))

    def test_zh_exact_compute_loss_bit_exact(self) -> None:
        inp = _inputs(3)
        tgt = torch.randint(260, 900, (3, 10))
        vlen = torch.tensor([10, 6, 8])
        kw = dict(z_macro_wht=inp["z_macro"], ctx_tokens=inp["ctx"], ctx_mask=inp["ctx_mask"],
                  a_tokens=inp["a_tok"], a_ids=inp["a_ids"], a_mask=inp["a_mask"], max_canvas_len=16)
        torch.manual_seed(123)
        l_ref, m_ref = self.ref.compute_loss(tgt, vlen, inp["z_wht"], length_predictor=self.ref_lp, **kw)
        torch.manual_seed(123)
        l_lb, m_lb = self.lb.compute_loss("zh_exact", tgt, vlen, inp["z_wht"], **kw)
        self.assertTrue(torch.equal(l_ref, l_lb))
        self.assertEqual(m_ref, m_lb)

    def _sample_kwargs(self) -> Dict[str, Any]:
        # valid_threshold=0: keep slots until a PAD id so random weights still yield multi-slot beats
        return dict(k_candidates=2, num_rounds=2, ode_steps_per_round=2, seed=11, valid_threshold=0.0)

    def test_zh_exact_sampler_bit_exact(self) -> None:
        inp = _inputs(2)
        ref_out = sample_simplex_best_of_k_p1(
            self.ref, self.ref_lp, self.encoder, self.ctok, inp["z_raw"], inp["z_wht"], z_macro_wht=inp["z_macro"],
            ctx_tokens=inp["ctx"], ctx_mask=inp["ctx_mask"], max_canvas_len=16, pad_token_id=256, **self._sample_kwargs(),
        )
        out = self.lb.sample_beats(
            inp["z_raw"], inp["z_wht"], self.encoder, k_mode=torch.zeros(2, dtype=torch.long),
            is_en=torch.zeros(2, dtype=torch.bool), z_macro_wht=inp["z_macro"], ctx_tokens=inp["ctx"],
            ctx_mask=inp["ctx_mask"], **self._sample_kwargs(),
        )
        self.assertEqual(out["mode"], ["zh_exact", "zh_exact"])
        self.assertIsNone(out["gen_word_ids"])
        for i in range(2):
            n = int(ref_out["gen_lens"][i])
            self.assertGreater(n, 1)
            self.assertEqual(int(out["gen_lens"][i]), n)
            self.assertTrue(torch.equal(out["gen_ids"][i, :n], ref_out["gen_ids"][i, :n]))
            self.assertEqual(out["gen_text"][i], ref_out["gen_texts"][i])

    def test_zh_coarse_zero_b_exact_then_differs(self) -> None:
        inp = _inputs(2)
        args, kw = self._fwd_args(inp, 8000)
        with torch.no_grad():
            p_ref = self.ref(*args, **kw)[0]
            self.assertTrue(torch.equal(self.lb("zh_coarse", *args, **kw)[0], p_ref))
            for m in self.lb._lora.values():
                m.lora_B[COARSE_ADAPTER].normal_(std=0.05)
            self.assertFalse(torch.equal(self.lb("zh_coarse", *args, **kw)[0], p_ref))
            self.assertTrue(torch.equal(self.lb("zh_exact", *args, **kw)[0], p_ref))  # coarse inactive in exact

    # ---------------------------------------------------------------- EN loss
    def test_en_loss_grad_isolation(self) -> None:
        lb = self.lb
        lb.train()
        inp = _inputs(3)
        ids, vlen, lead, case = self._en_batch(["The cat sat on the mat.", " Hello World", " iPhone 15 costs 3.5"])
        a_ids, a_tok, a_mask = lb.resegment_answer_context(
            torch.tensor([self.cart.to_char_ids(" Hello World 2024")] * 3), torch.randn(3, 17, D), torch.ones(3, 17)
        )
        base_snap = {n: p.detach().clone() for n, p in lb.base.named_parameters() if "lora_" not in n}
        base_snap.update({f"lp.{n}": p.detach().clone() for n, p in lb.length_predictor.named_parameters() if "lora_" not in n})
        coarse_snap = {k: p.detach().clone() for k, p in lb._lora_params(COARSE_ADAPTER)}
        en_params = lb.trainable_parameters("en")
        en_ids = {id(p) for p in en_params}
        opt = torch.optim.AdamW(en_params, lr=1e-2)
        torch.manual_seed(0)
        loss, metrics = lb.compute_loss(
            "en", ids, vlen, inp["z_wht"], k_mode=torch.tensor([0, 1, 1]), format_lead=lead, format_case=case,
            z_macro_wht=inp["z_macro"], ctx_tokens=inp["ctx"], ctx_mask=inp["ctx_mask"],
            a_tokens=a_tok, a_ids=a_ids, a_mask=a_mask,
        )
        self.assertIn("loss_format", metrics)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        all_named = list(lb.named_parameters())
        for n, p in all_named:
            if p.grad is not None and bool(p.grad.abs().sum() > 0):
                self.assertIn(id(p), en_ids, f"unexpected grad on {n}")
        for k, p in lb._lora_params(COARSE_ADAPTER):
            self.assertIsNone(p.grad, k)
        heads = lb.en_heads
        assert heads is not None
        self.assertGreater(float(heads.k_mode_emb.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(heads.format_head.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(heads.piece_emb.grad.abs().sum()), 0.0)
        self.assertGreater(float(heads.en_length_predictor.mlp[0].weight.grad.abs().sum()), 0.0)
        en_b = [p for k, p in lb._lora_params(EN_ADAPTER) if k.endswith(".B")]
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in en_b))
        before = heads.en_vocab_head.weight.detach().clone()
        opt.step()
        self.assertFalse(torch.equal(before, heads.en_vocab_head.weight))
        for n, p in lb.base.named_parameters():
            if "lora_" not in n:
                self.assertTrue(torch.equal(p, base_snap[n]), n)
        for n, p in lb.length_predictor.named_parameters():
            if "lora_" not in n:
                self.assertTrue(torch.equal(p, base_snap[f"lp.{n}"]), n)
        for k, p in lb._lora_params(COARSE_ADAPTER):
            self.assertTrue(torch.equal(p, coarse_snap[k]), k)
        # zh_exact still bit-exact after EN training
        lb.eval()
        args, kw = self._fwd_args(_inputs(2), 8000)
        with torch.no_grad():
            self.assertTrue(torch.equal(lb("zh_exact", *args, **kw)[0], self.ref(*args, **kw)[0]))

    def test_en_forward_shapes_and_kmode_zero_init(self) -> None:
        inp = _inputs(2)
        V = self.cart.vocab_size
        args, kw = self._fwd_args(inp, V)
        kw["a_tokens"], kw["a_ids"], kw["a_mask"] = None, None, None
        with torch.no_grad():
            p0, g0, aux0 = self.lb("en", *args, k_mode=torch.tensor([0, 0]), **kw)
            p1, _, _ = self.lb("en", *args, k_mode=torch.tensor([1, 1]), **kw)
        self.assertEqual(tuple(p0.shape), (2, 9, V))
        self.assertEqual(tuple(aux0["h_f32"].shape), (2, 9, 64))
        self.assertTrue(torch.equal(p0, p1))  # zero-init k_mode embedding
        with torch.no_grad():
            self.lb.en_heads.k_mode_emb.weight[1].normal_()
            p1b, _, _ = self.lb("en", *args, k_mode=torch.tensor([1, 1]), **kw)
        self.assertFalse(torch.equal(p0, p1b))

    # ----------------------------------------------------------- mount/unmount
    def test_unmount_restores_pure_base(self) -> None:
        inp = _inputs(2)
        args, kw = self._fwd_args(inp, 8000)
        with torch.no_grad():
            for _, p in self.lb._lora_params(EN_ADAPTER):
                p.normal_()
        self.lb.unmount_cartridge()
        self.assertFalse(self.lb.en_available)
        with self.assertRaises(RuntimeError):
            self.lb.set_mode("en")
        self.assertEqual(self.lb._lora_params(EN_ADAPTER), [])
        with torch.no_grad():
            self.assertTrue(torch.equal(self.lb("zh_exact", *args, **kw)[0], self.ref(*args, **kw)[0]))
            self.assertTrue(torch.equal(self.lb("zh_coarse", *args, **kw)[0], self.ref(*args, **kw)[0]))
        self.lb.mount_cartridge(self.cart, piece_desc=self.piece_desc, piece_zgod=self.piece_zgod)
        self.assertTrue(self.lb.en_available)

    def test_adapter_save_load_roundtrip(self) -> None:
        from safetensors import safe_open

        lb = self.lb
        with torch.no_grad():
            for _, p in lb._lora_params(EN_ADAPTER) + lb._lora_params(COARSE_ADAPTER):
                p.normal_(std=0.02)
            lb.en_heads.piece_emb.normal_(std=0.1)
            lb.en_heads.k_mode_emb.weight.normal_(std=0.1)
            lb.gate.proj.weight.normal_()
        inp = _inputs(2)
        V = self.cart.vocab_size
        args, kw = self._fwd_args(inp, V)
        kw["a_tokens"], kw["a_ids"], kw["a_mask"] = None, None, None
        zargs, zkw = self._fwd_args(inp, 8000)
        with torch.no_grad():
            p_en = lb("en", *args, k_mode=torch.tensor([0, 1]), **kw)[0]
            p_co = lb("zh_coarse", *zargs, **zkw)[0]
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "adapters.safetensors")
            lb.save_adapter_weights(path)
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = list(f.keys())
                numel = sum(f.get_tensor(k).numel() for k in keys)
            self.assertTrue(all(k.split(".")[0] in ("lora", "en", "gate") for k in keys))
            self.assertFalse(any(k.endswith("piece_desc") for k in keys))
            base_names = {f"en.{n}" for n, _ in lb.base.named_parameters()}
            self.assertFalse(base_names & set(keys))
            self.assertNotIn("en.vocab_emb", keys)
            self.assertLess(numel, sum(p.numel() for p in self.ref.parameters()))

            # (a) fresh wrapper, descriptors available
            b2, lp2 = _tiny_base(seed=0)
            lb2 = CartridgeLeftBrainV46(b2, lp2, lora_r=4, lora_alpha=8.0, lora_len_pred=True).eval()
            lb2.mount_cartridge(self.cart, weights_path=path, piece_desc=self.piece_desc, piece_zgod=self.piece_zgod)
            with torch.no_grad():
                self.assertTrue(torch.equal(lb2("en", *args, k_mode=torch.tensor([0, 1]), **kw)[0], p_en))
                self.assertTrue(torch.equal(lb2("zh_coarse", *zargs, **zkw)[0], p_co))
                self.assertTrue(torch.equal(lb2.gate.proj.weight, lb.gate.proj.weight))
            # (b) inference mount without descriptors: single exact load path
            b3, lp3 = _tiny_base(seed=0)
            lb3 = CartridgeLeftBrainV46(b3, lp3, lora_r=4, lora_alpha=8.0, lora_len_pred=True).eval()
            lb3.mount_cartridge(self.cart, weights_path=path)
            self.assertFalse(hasattr(lb3.en_heads, "piece_desc"))
            self.assertTrue(torch.equal(lb3.en_heads.piece_emb, lb.en_heads.piece_emb))
            self.assertTrue(torch.equal(lb3.en_heads.en_tok_emb_unit, lb.en_heads.en_tok_emb_unit))
            with torch.no_grad():
                self.assertTrue(torch.equal(lb3("en", *args, k_mode=torch.tensor([0, 1]), **kw)[0], p_en))
            # (c) rank mismatch rejected
            b4, lp4 = _tiny_base(seed=0)
            lb4 = CartridgeLeftBrainV46(b4, lp4, lora_r=8, lora_alpha=8.0, lora_len_pred=True)
            with self.assertRaises(ValueError):
                lb4.load_adapter_weights(path)

    def test_adapter_bf16_storage_roundtrip(self) -> None:
        from safetensors import safe_open

        lb = self.lb
        with torch.no_grad():
            for _, p in lb._lora_params(EN_ADAPTER) + lb._lora_params(COARSE_ADAPTER):
                p.normal_(std=0.02)
            lb.gate.proj.weight.normal_()
        with tempfile.TemporaryDirectory() as td:
            p32 = os.path.join(td, "a32.safetensors")
            p16 = os.path.join(td, "a16.safetensors")
            lb.save_adapter_weights(p32)
            lb.save_adapter_weights(p16, storage_dtype=torch.bfloat16)
            with safe_open(p16, framework="pt", device="cpu") as f:
                dts = {k: f.get_tensor(k).dtype for k in f.keys()}
            self.assertEqual(dts["en.fixed_char_ids"], torch.long)  # integer buffers untouched
            self.assertTrue(all(dt in (torch.bfloat16, torch.long) for dt in dts.values()))
            self.assertLess(os.path.getsize(p16), 0.55 * os.path.getsize(p32))
            b2, lp2 = _tiny_base(seed=0)
            lb2 = CartridgeLeftBrainV46(b2, lp2, lora_r=4, lora_alpha=8.0, lora_len_pred=True).eval()
            lb2.mount_cartridge(self.cart, weights_path=p16)

            def _bf(t: torch.Tensor) -> torch.Tensor:
                return t.detach().to(torch.bfloat16).to(torch.float32)

            src = dict(lb._lora_params(EN_ADAPTER) + lb._lora_params(COARSE_ADAPTER))
            for k, p in lb2._lora_params(EN_ADAPTER) + lb2._lora_params(COARSE_ADAPTER):
                self.assertEqual(p.dtype, torch.float32)
                self.assertTrue(torch.equal(p, _bf(src[k])), k)
            for (k1, v1), (k2, v2) in zip(lb.en_heads.state_dict().items(), lb2.en_heads.state_dict().items()):
                self.assertEqual(k1, k2)
                self.assertEqual(v1.dtype, v2.dtype)
                self.assertTrue(torch.equal(v2, _bf(v1) if v1.is_floating_point() else v1), k1)
            self.assertTrue(torch.equal(lb2.gate.proj.weight, _bf(lb.gate.proj.weight)))
            inp = _inputs(2)
            args, kw = self._fwd_args(inp, self.cart.vocab_size)
            kw["a_tokens"], kw["a_ids"], kw["a_mask"] = None, None, None
            with torch.no_grad():
                pa = lb("en", *args, k_mode=torch.tensor([0, 1]), **kw)[0]
                pb = lb2("en", *args, k_mode=torch.tensor([0, 1]), **kw)[0]
            self.assertTrue(torch.isfinite(pb).all())
            self.assertLess(float((pa - pb).abs().max()), 0.05)

    # ------------------------------------------------------ piece embedding init
    def test_piece_emb_init_from_descriptors(self) -> None:
        h = self.lb.en_heads
        exp = project_piece_descriptors(self.piece_desc, 64)
        self.assertTrue(torch.equal(project_piece_descriptors(self.piece_desc, 64, seed=46126), exp))  # deterministic
        self.assertTrue(torch.equal(h.piece_emb.detach(), exp))
        self.assertTrue(torch.allclose(h.piece_emb.pow(2).mean(-1), torch.ones(self.cart.n_pieces), atol=1e-4))
        self.assertFalse(hasattr(h, "piece_desc"))  # descriptors are not kept (0 extra FLOPs)
        V = self.cart.vocab_size
        self.assertEqual(tuple(h.vocab_emb_matrix().shape), (V, 64))
        s0, s1 = N_SPECIAL, self.cart.passthrough_offset
        self.assertTrue(torch.equal(h.vocab_emb_matrix()[s0:s1], h.piece_emb))
        row_norm = float(self.ref.vocab_head.weight.norm(dim=-1).mean())
        self.assertTrue(torch.allclose(h.en_vocab_head.weight[s0:s1], F.normalize(exp, dim=-1) * row_norm, atol=1e-5))
        # passthrough rows are exact copies of the #098 rows of their char id
        cid = torch.tensor(self.cart.passthrough_char_ids)
        self.assertTrue(torch.equal(h.vocab_emb_matrix()[s1:], self.ref.vocab_emb[cid]))
        self.assertTrue(torch.equal(h.en_vocab_head.weight[s1:], self.ref.vocab_head.weight[cid]))
        self.assertTrue(torch.equal(h.en_tok_emb_unit[s1:], self.ref.tok_emb_unit[cid]))

    def test_mount_after_to_len_pred_is_pristine(self) -> None:
        lb = self.lb
        with torch.no_grad():  # perturb coarse LoRA on the base length predictor
            for k, p in lb._lora_params(COARSE_ADAPTER):
                if "length_predictor" in k:
                    p.normal_(std=0.5)
        lb.unmount_cartridge()
        lb.to("cpu")
        lb.mount_cartridge(self.cart, piece_desc=self.piece_desc, piece_zgod=self.piece_zgod)
        en_lp = lb.en_heads.en_length_predictor
        self.assertFalse(any(isinstance(m, LoRALinear) for m in en_lp.modules()))
        self.assertEqual(set(en_lp.state_dict()), set(self.ref_lp.state_dict()))
        for k, v in self.ref_lp.state_dict().items():
            self.assertTrue(torch.equal(en_lp.state_dict()[k], v), k)
        self.assertEqual(next(en_lp.parameters()).device, lb.base.vocab_emb.device)
        z = _inputs(3)["z_wht"]
        with torch.no_grad():
            self.assertTrue(torch.equal(en_lp(z), self.ref_lp(z)))
            lb.set_mode("zh_coarse")
            self.assertFalse(torch.equal(lb.length_predictor(z), self.ref_lp(z)))  # coarse LoRA active
            lb.set_mode("zh_exact")
            self.assertTrue(torch.equal(lb.length_predictor(z), self.ref_lp(z)))
        self.assertFalse(any("pristine" in k for k in lb.__dict__))

    # ------------------------------------------------------- answer context
    def test_resegment_answer_context(self) -> None:
        texts = [" Hello World 3.14", "iPhone 😀 ok"]
        cids = [self.cart.to_char_ids(t) for t in texts]
        La = max(len(c) for c in cids) + 2
        a_ids = torch.full((2, La), 256, dtype=torch.long)
        a_mask = torch.zeros(2, La)
        for i, c in enumerate(cids):
            a_ids[i, : len(c)] = torch.tensor(c)
            a_mask[i, : len(c)] = 1.0
        a_tok = torch.randn(2, La, D)
        ids, tok, mask = self.lb.resegment_answer_context(a_ids, a_tok, a_mask)
        e0 = self.cart.encode(texts[0])
        e1 = self.cart.encode(texts[1], strict=False)
        S = max(len(e0), len(e1))
        self.assertEqual(tuple(ids.shape), (2, S))
        self.assertEqual(tuple(tok.shape), (2, S, D))
        self.assertEqual(tuple(mask.shape), (2, S))
        self.assertEqual(ids[0, : len(e0)].tolist(), e0.ids)
        self.assertEqual(ids[1, : len(e1)].tolist(), e1.ids)
        self.assertTrue(bool(mask[0, : len(e0)].all()))
        self.assertFalse(bool(mask[0, len(e0):].any()))
        # pooling: each slot key = mean of its char-span tokens (row 0 is pure single-id chars)
        for k, (s, e) in enumerate(e0.char_spans):
            self.assertTrue(torch.allclose(tok[0, k], a_tok[0, s:e].mean(0), atol=1e-6))
        # emoji (4 byte-ids) -> <unk> slot, masked out; its key pools all 4 byte positions
        k_unk = e1.ids.index(UNK_ID)
        self.assertFalse(bool(mask[1, k_unk]))
        s, e = e1.char_spans[k_unk]
        offs = [0]
        for ch in texts[1]:
            offs.append(offs[-1] + len(self.ctok.encode(ch)))
        self.assertTrue(torch.allclose(tok[1, k_unk], a_tok[1, offs[s] : offs[e]].mean(0), atol=1e-6))
        self.assertEqual(offs[e] - offs[s], 5)  # ' ' absorbed + 4 bytes

    # ------------------------------------------------------------- sampling
    def _check_en_row(self, out: Dict[str, Any], i: int) -> None:
        n = int(out["gen_word_lens"][i])
        txt = self.cart.decode(out["gen_word_ids"][i, :n], out["gen_word_lead"][i, :n], out["gen_word_case"][i, :n])
        nc = int(out["gen_lens"][i])
        self.assertEqual(self.ctok.decode(out["gen_ids"][i, :nc].tolist()), txt)
        self.assertEqual(out["gen_text"][i], txt)
        self.assertNotIn(UNK_ID, out["gen_word_ids"][i, :n].tolist())
        self.assertGreater(n, 1)  # non-trivial multi-slot beat
        for wid, cs in zip(out["gen_word_ids"][i, :n].tolist(), out["gen_word_case"][i, :n].tolist()):
            if not self.cart.is_piece_id(wid):
                self.assertEqual(cs, 0)  # passthrough slots carry case=lower

    def test_en_sampler_char_id_contract(self) -> None:
        inp = _inputs(2)
        out = self.lb.sample_beats(
            inp["z_raw"], inp["z_wht"], self.encoder, k_mode=torch.tensor([0, 1]), is_en=torch.ones(2, dtype=torch.bool),
            z_macro_wht=inp["z_macro"], ctx_tokens=inp["ctx"], ctx_mask=inp["ctx_mask"],
            a_tokens=torch.randn(2, 12, D), a_ids=torch.tensor([self.cart.to_char_ids("Hello World!")] * 2),
            a_mask=torch.ones(2, 12), **self._sample_kwargs(),
        )
        self.assertEqual(out["mode"], ["en", "en"])
        self.assertTrue(bool((out["gen_ids"] < 8000).all()))
        self.assertTrue(bool((out["gen_ids"] >= 0).all()))
        for i in range(2):
            self._check_en_row(out, i)

    def test_mixed_route_batch(self) -> None:
        inp = _inputs(4)
        is_en = torch.tensor([False, True, False, True])
        km = torch.tensor([0, 0, 1, 1])
        common = dict(z_macro_wht=inp["z_macro"], ctx_tokens=inp["ctx"], ctx_mask=inp["ctx_mask"])
        out = self.lb.sample_beats(inp["z_raw"], inp["z_wht"], self.encoder, k_mode=km, is_en=is_en, **common, **self._sample_kwargs())
        self.assertEqual(out["mode"], ["zh_exact", "en", "zh_coarse", "en"])
        self.assertEqual(out["route"], [False, True, False, True])
        self.assertTrue(bool((out["gen_ids"] < 8000).all()))
        for i in (1, 3):
            self._check_en_row(out, i)
        for i in (0, 2):
            self.assertEqual(int(out["gen_word_lens"][i]), 0)
            self.assertTrue(bool((out["gen_word_ids"][i] == PAD_ID).all()))
        # row 0 (the only zh_exact row) equals a standalone run of that row
        solo = self.lb.sample_beats(
            inp["z_raw"][:1], inp["z_wht"][:1], self.encoder, k_mode=km[:1], is_en=is_en[:1],
            z_macro_wht=inp["z_macro"][:1], ctx_tokens=inp["ctx"][:1], ctx_mask=inp["ctx_mask"][:1], **self._sample_kwargs(),
        )
        n = int(solo["gen_lens"][0])
        self.assertEqual(int(out["gen_lens"][0]), n)
        self.assertTrue(torch.equal(out["gen_ids"][0, :n], solo["gen_ids"][0, :n]))
        self.assertEqual(self.lb.mode, "zh_exact")

    def test_wordless_candidate_gets_no_prior_bonus(self) -> None:
        prior = self.cart.prior
        rows = [["the cat sat on the mat", "!!! 12 ...", "mat the on sat cat the"], ["123", "...", "4, 5"]]
        lp = torch.tensor([[prior.logprob_per_word(t) for t in r] for r in rows])
        hw = torch.tensor([[next(iter_prior_words(t), None) is not None for t in r] for r in rows])
        self.assertEqual(hw.tolist(), [[True, False, True], [False, False, False]])
        self.assertEqual(float(lp[0, 1]), 0.0)  # the raw fake bonus
        self.assertGreater(float(lp[0, 1]), float(lp[0, 0]))
        out = neutralize_wordless_prior(lp, hw)
        self.assertEqual(float(out[0, 1]), float(torch.minimum(lp[0, 0], lp[0, 2])))
        self.assertEqual(float(out[0, 0]), float(lp[0, 0]))
        self.assertEqual(float(out[0, 2]), float(lp[0, 2]))
        self.assertLess(float(out[0, 1]), float(out[0, 0]))  # garbage no longer beats English on prior
        self.assertEqual(out[1].tolist(), [0.0, 0.0, 0.0])  # all-wordless beat stays neutral

    def test_dedup_adjacent_pieces(self) -> None:
        cart = self.cart
        pid = cart.encode("cat").ids
        self.assertEqual(len(pid), 1)
        p1 = torch.zeros(3, cart.vocab_size)
        alt = cart.encode("dog").ids[0]
        p1[:, alt] = 0.5
        out = self.lb._dedup_adjacent([pid[0], pid[0], alt], [1, 1, 1], p1)
        self.assertNotEqual(out[1], pid[0])
        self.assertEqual(out[1], alt)

    # --------------------------------------------------------------- gate
    def test_lang_gate_and_noisy_augment(self) -> None:
        g = torch.Generator().manual_seed(0)
        z = torch.randn(256, 1024, generator=g) * 3.0
        za = noisy_coarse_augment(z, 0.65, generator=g)
        cos = F.cosine_similarity(za, z, dim=-1)
        self.assertLess(float((cos - 0.65).abs().max()), 0.03)
        self.assertTrue(torch.allclose(za.norm(dim=-1), z.norm(dim=-1), rtol=1e-4))
        gate = LangGateV46(1024, use_macro=True)
        self.assertEqual(tuple(gate(z[:4]).shape), (4, 2))
        self.assertEqual(tuple(gate(z[:4], z[4:8]).shape), (4, 2))
        with torch.no_grad():
            gate.proj.weight.zero_()
            gate.proj.bias.copy_(torch.tensor([-5.0, 5.0]))  # always EN
        self.assertTrue(bool(gate.route(z[:3]).all()))
        r = gate.route(z[:3], texts=["hello there", "emoji 😀", "ok"], cart=self.cart)
        self.assertEqual(r.tolist(), [True, False, True])
        loss = gate.loss(za[:8], torch.tensor([0, 1] * 4))
        self.assertTrue(torch.isfinite(loss))

    def test_param_count_report(self) -> None:
        rep = self.lb.param_count_report()
        for k in ("base_frozen_params", "coarse_lora", "en_lora", "en_heads_total", "en_mode_frac_of_base"):
            self.assertIn(k, rep)
        len_pred_lora = sum(p.numel() for k, p in self.lb._lora_params(COARSE_ADAPTER) if "length_predictor" in k)
        self.assertGreater(len_pred_lora, 0)
        self.assertEqual(rep["coarse_lora"] - rep["en_lora"], len_pred_lora)  # en_lora is trunk-only
        self.assertEqual(self.lb.trainable_parameters("zh_exact"), [])
        self.assertEqual(sum(p.numel() for p in self.lb.trainable_parameters("en")), rep["en_mode_trainable_total"])

    def test_en_boost_alnum_ptr_uses_cartridge_digits_and_case_not_ascii_ids(self) -> None:
        from model.p15_en_bpe_cartridge import CASE_LOWER, CASE_TITLE, CASE_UPPER
        from model.phase4_v43_simplex_flow_cuda import _compute_rarity_pointer_loss

        heads = self.lb.en_heads
        assert heads is not None
        # Digit lookup must be False for specials and BPE pieces (including IDs 48..57 & 65..90)
        self.assertFalse(bool(heads.is_digit_token[: self.cart.passthrough_offset].any().item()))
        self.assertEqual(int(heads.is_digit_token.sum().item()), 10)  # ASCII '0'..'9'
        for d in "0123456789":
            enc = self.cart.encode(d)
            self.assertEqual(len(enc.ids), 1)
            self.assertTrue(bool(heads.is_digit_token[enc.ids[0]].item()))

        # Compare pointer loss when target is BPE ID 50 (common lowercase piece) with 4+ batch occurrences:
        # explicit boost_ptr_mask=False must NOT falsely boost ID 50, whereas boost_ptr_mask=True MUST.
        B, L, M = 1, 4, 4
        tgt = torch.full((B, L), 50, dtype=torch.long)
        valid = torch.ones((B, L), dtype=torch.bool)
        tw = torch.ones((B, L), dtype=torch.float32)
        p_copy = torch.full((B, L), 0.1, dtype=torch.float32)
        ptr_w = torch.full((B, L, M), 1.0 / M, dtype=torch.float32)
        a_ids = torch.full((B, M), 50, dtype=torch.long)
        a_mask = torch.ones((B, M), dtype=torch.bool)
        loss_unboosted = _compute_rarity_pointer_loss(
            ptr_w, p_copy, tgt, valid, valid, tw, a_ids, a_mask, self.cart.vocab_size,
            boost_alnum_ptr=False, boost_ptr_mask=torch.zeros((B, L), dtype=torch.bool),
        )
        loss_boosted = _compute_rarity_pointer_loss(
            ptr_w, p_copy, tgt, valid, valid, tw, a_ids, a_mask, self.cart.vocab_size,
            boost_alnum_ptr=False, boost_ptr_mask=torch.ones((B, L), dtype=torch.bool),
        )
        self.assertGreater(float(loss_boosted.item()), float(loss_unboosted.item()) * 2.0)

        # End-to-end EnCartridgeViewV46.compute_loss with boost_alnum_ptr=True, digits + UPPER + mid-Title
        enc = self.cart.encode("NASA launched 42 rockets")
        t_ids = torch.tensor([enc.ids], dtype=torch.long)
        v_len = torch.tensor([len(enc.ids)], dtype=torch.long)
        f_lead = torch.tensor([enc.lead_space], dtype=torch.long)
        f_case = torch.tensor([enc.case], dtype=torch.long)
        z = torch.randn(1, 32)
        a_tok = torch.randn(1, len(enc.ids), 32)
        a_m = torch.ones(1, len(enc.ids), dtype=torch.bool)
        self.assertEqual(enc.case[0], CASE_UPPER)
        loss, metrics = self.lb.compute_loss(
            "en", t_ids, v_len, z,
            a_tokens=a_tok, a_ids=t_ids, a_mask=a_m,
            format_lead=f_lead, format_case=f_case,
            boost_alnum_ptr=True,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["loss_ptr"], 0.0)

    # ------------------------------------------------------- real checkpoint
    @unittest.skipUnless(os.path.isfile(REAL_CKPT) and os.environ.get("P46_SKIP_REAL") != "1", "real #098 checkpoint absent")
    def test_real_098_zh_exact_parity_and_param_fraction(self) -> None:
        bundle = load_frozen_098(REAL_CKPT, device="cpu")
        base, lp, stats = bundle["broca"], bundle["length_predictor"], bundle["stats"]
        g = torch.Generator().manual_seed(0)
        B, L = 2, 16
        z_raw = torch.randn(B, 1024, generator=g)
        z_wht = (z_raw - stats["g_mean"]) / stats["g_std"]
        z_t = torch.randn(B, L, 8000, generator=g)
        t = torch.rand(B, generator=g)
        cmask = torch.ones(B, L)
        with torch.no_grad():
            p_ref, gate_ref, _ = base(z_t, t, cmask, z_wht)
            len_ref = lp(z_wht)
        lb = CartridgeLeftBrainV46(base, lp, stats=stats, lora_r=16, lora_alpha=16.0).eval()
        with torch.no_grad():
            p, gl, _ = lb("zh_exact", z_t, t, cmask, z_wht)
            pc, _, _ = lb("zh_coarse", z_t, t, cmask, z_wht)
        self.assertTrue(torch.equal(p, p_ref))
        self.assertTrue(torch.equal(gl, gate_ref))
        self.assertTrue(torch.equal(pc, p_ref))  # zero-init coarse B
        self.assertTrue(torch.equal(lb.whiten(z_raw), z_wht))
        self.assertTrue(torch.equal(lb.length_predictor(z_wht), len_ref))
        gd = torch.Generator().manual_seed(1)
        lb.mount_cartridge(
            self.cart,
            piece_desc=torch.randn(self.cart.n_pieces, 2440, generator=gd),
            piece_zgod=torch.randn(self.cart.n_pieces, 1024, generator=gd),
        )
        with torch.no_grad():
            self.assertTrue(torch.equal(lb("zh_exact", z_t, t, cmask, z_wht)[0], p_ref))
        rep = lb.param_count_report()
        print(f"\n[real #098 param report, cartridge V_en={self.cart.vocab_size}] {rep}")
        self.assertGreater(rep["base_frozen_params"], 50_000_000)
        self.assertLess(rep["coarse_frac_of_base"], 0.10)


if __name__ == "__main__":
    unittest.main()
