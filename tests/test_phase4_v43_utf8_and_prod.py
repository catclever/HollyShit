"""Unit tests for Phase 4 v4.3-1.6M UTF-8 safety, token chunking, l_ref jitter & Best-of-K (CPU)."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
import model.phase4_v43_simplex_flow_cuda as v43
from model.phase4_v43_utf8_utils import (
    decode_simplex_utf8_viterbi,
    sample_simplex_best_of_k_p1,
    split_into_micro_chunks_by_tokens,
)


class _ByteUtf8Tokenizer:
    """Byte-level UTF-8 tokenizer stub (ids 0..255 are raw UTF-8 bytes; 256..259 specials)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        _ = add_special_tokens
        return list(text.encode("utf-8"))

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        parts: List[str] = []
        for tid in token_ids:
            t = int(tid)
            if skip_special_tokens and 256 <= t <= 259:
                continue
            if 0 <= t <= 255:
                raw.append(t)
            else:
                if raw:
                    parts.append(bytes(raw).decode("utf-8", errors="replace"))
                    raw.clear()
                parts.append(f"<T{t}>")
        if raw:
            parts.append(bytes(raw).decode("utf-8", errors="replace"))
        return "".join(parts)


def _assert_strict_utf8_byte_runs(tc: unittest.TestCase, token_ids: List[int]) -> None:
    """Assert every contiguous run of raw byte IDs 0..255 decodes strictly as RFC 3629 UTF-8."""
    run: List[int] = []
    for tid in token_ids:
        t = int(tid)
        if 0 <= t <= 255:
            run.append(t)
        else:
            if run:
                bytes(run).decode("utf-8", errors="strict")
                run.clear()
    if run:
        bytes(run).decode("utf-8", errors="strict")


class _ExactLengthPredictor(torch.nn.Module):
    def __init__(self, target_lens: torch.Tensor) -> None:
        super().__init__()
        self._target_lens = target_lens.float()

    def forward(self, z_chunk_wht: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        _ = kwargs
        return self._target_lens.to(device=z_chunk_wht.device)


class TestPhase4V43Utf8AndProd(unittest.TestCase):
    def test_split_into_micro_chunks_by_tokens_preserves_multibyte_and_emoji(self) -> None:
        tok = _ByteUtf8Tokenizer()
        text = (
            "你好世界！🚀🔥测试罕见四字节汉字𠮷以及代码："
            "def f(x): return [x + 1, x * 2]; print('🚀𠮷OK！')"
        )
        chunks = split_into_micro_chunks_by_tokens(
            text, tok, target_chunk_tokens=10, max_chunk_tokens=12
        )
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)
        for ch in chunks:
            self.assertGreater(len(ch), 0)
            self.assertEqual(ch.encode("utf-8").decode("utf-8", errors="strict"), ch)
            toks = tok.encode(ch, add_special_tokens=False)
            self.assertLessEqual(len(toks), 12)
        for special_char in ("🚀", "🔥", "𠮷"):
            self.assertTrue(any(special_char in ch for ch in chunks))

        self.assertEqual(split_into_micro_chunks_by_tokens("", tok, max_chunk_tokens=12), [])
        self.assertEqual(split_into_micro_chunks_by_tokens("Hi🚀", tok, max_chunk_tokens=12), ["Hi🚀"])

    def test_utf8_viterbi_repairs_all_adversarial_invalid_byte_patterns(self) -> None:
        vocab_size, seq_len, pad_id = 300, 8, 256
        # Rows:
        # 0: lone continuation byte 0x9A
        # 1: truncated 4-byte lead 0xF0 at end (valid_len=3)
        # 2: overlong 3-byte 0xE0 0x80 0x80
        # 3: UTF-16 surrogate 0xED 0xA0 0x80
        # 4: BPE token 270 interrupting incomplete 3-byte sequence [0xE4, 270, 0xAD]
        patterns = [
            [0x41, 0x9A, 0x42, 0x43],
            [0x48, 0x69, 0xF0],
            [0xE0, 0x80, 0x80, 0x41],
            [0xED, 0xA0, 0x80, 0x42],
            [0xE4, 270, 0xAD, 0x43],
        ]
        bsz = len(patterns)
        valid_lens = torch.tensor([len(p) for p in patterns], dtype=torch.long)
        logits = torch.full((bsz, seq_len, vocab_size), -6.0, dtype=torch.float32)
        for b, pat in enumerate(patterns):
            for j, tid in enumerate(pat):
                logits[b, j, tid] = 8.0
                # Give ASCII fallback a reasonable runner-up probability
                logits[b, j, 0x20 + ((b + j) % 26)] = 1.0
        probs = F.softmax(logits, dim=-1)

        out_ids, n_repaired = decode_simplex_utf8_viterbi(probs, valid_lens, pad_token_id=pad_id)
        self.assertEqual(tuple(out_ids.shape), (bsz, seq_len))
        self.assertGreater(n_repaired, 0)
        for b, pat in enumerate(patterns):
            nk = len(pat)
            row_valid = out_ids[b, :nk].tolist()
            row_pad = out_ids[b, nk:].tolist()
            self.assertTrue(all(t not in (256, 257, 258, 259) for t in row_valid))
            self.assertTrue(all(t == pad_id for t in row_pad))
            _assert_strict_utf8_byte_runs(self, row_valid)

        # Clean valid Chinese + 4-byte emoji should incur 0 repairs
        clean_bytes = list("中🚀".encode("utf-8"))  # 3 + 4 = 7 bytes
        c_logits = torch.full((1, len(clean_bytes), vocab_size), -6.0, dtype=torch.float32)
        for j, b_val in enumerate(clean_bytes):
            c_logits[0, j, b_val] = 8.0
        c_out, c_rep = decode_simplex_utf8_viterbi(
            F.softmax(c_logits, dim=-1), torch.tensor([len(clean_bytes)]), pad_token_id=pad_id
        )
        self.assertEqual(c_rep, 0)
        self.assertEqual(c_out[0].tolist(), clean_bytes)

    def test_simplex_lref_jitter_and_utf8_viterbi_sampling(self) -> None:
        torch.manual_seed(98)
        vocab_size, d_flow, pad_id = 300, 64, 256
        model = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=d_flow, d_ptr=32,
            n_layers=2, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
        )
        bsz, seq_len = 4, 10
        tgt_ids = torch.randint(32, 126, (bsz, seq_len))
        valid_len = torch.tensor([8, 6, 9, 5], dtype=torch.long)
        z_chunk = torch.randn(bsz, 64)
        exact_lp = _ExactLengthPredictor(valid_len)

        recorded_lref: List[Optional[torch.Tensor]] = []
        orig_forward = model.forward

        def _spy_forward(*args: Any, **kwargs: Any):
            recorded_lref.append(kwargs.get("l_ref").clone() if kwargs.get("l_ref") is not None else None)
            return orig_forward(*args, **kwargs)

        model.forward = _spy_forward  # type: ignore[method-assign]
        try:
            loss0, m0 = model.compute_loss(
                target_ids=tgt_ids, valid_len=valid_len, z_chunk_wht=z_chunk,
                length_predictor=exact_lp, pad_token_id=pad_id, l_ref_jitter_prob=0.0,
            )
            self.assertTrue(torch.isfinite(loss0))
            self.assertEqual(recorded_lref[-1].tolist(), valid_len.tolist())  # type: ignore[union-attr]
            self.assertAlmostEqual(m0["loss_len"], 0.0, places=6)

            loss1, m1 = model.compute_loss(
                target_ids=tgt_ids, valid_len=valid_len, z_chunk_wht=z_chunk,
                length_predictor=exact_lp, pad_token_id=pad_id, l_ref_jitter_prob=1.0,
                max_canvas_len=16,
            )
            self.assertTrue(torch.isfinite(loss1))
            jittered = recorded_lref[-1]
            self.assertIsNotNone(jittered)
            diffs = (jittered - valid_len).abs()  # type: ignore[operator]
            self.assertTrue(bool((diffs == 1).all()))
            # loss_len still uses exact unjittered valid_len
            self.assertAlmostEqual(m1["loss_len"], 0.0, places=6)
            loss1.backward()
            self.assertIsNotNone(model.vocab_head.weight.grad)
        finally:
            model.forward = orig_forward  # type: ignore[method-assign]

        # Force vocab_head to strongly emit illegal lone continuation byte 0x9A
        model.eval()
        with torch.no_grad():
            model.vocab_head.weight.zero_()
            model.vocab_head.bias.fill_(-6.0)
            model.vocab_head.bias[0x9A] = 10.0
            model.vocab_head.bias[0x41] = 2.0

        tok = _ByteUtf8Tokenizer()
        gen_off = torch.Generator(device="cpu").manual_seed(123)
        out_off = model.sample_batch_revisable(
            z_chunk_wht=z_chunk, num_rounds=3, ode_steps_per_round=2,
            use_true_len=True, true_len=valid_len, use_utf8_viterbi=False,
            pad_token_id=pad_id, tokenizer=tok, generator=gen_off,
        )
        self.assertEqual(out_off["n_utf8_repairs"], 0)
        self.assertTrue(any("\ufffd" in t for t in out_off["gen_texts"]))

        gen_on = torch.Generator(device="cpu").manual_seed(123)
        out_on = model.sample_batch_revisable(
            z_chunk_wht=z_chunk, num_rounds=3, ode_steps_per_round=2,
            use_true_len=True, true_len=valid_len, use_utf8_viterbi=True,
            pad_token_id=pad_id, tokenizer=tok, generator=gen_on,
        )
        self.assertGreater(out_on["n_utf8_repairs"], 0)
        for b in range(bsz):
            nk = int(out_on["gen_lens"][b].item())
            _assert_strict_utf8_byte_runs(self, out_on["gen_ids"][b, :nk].tolist())
            self.assertNotIn("\ufffd", out_on["gen_texts"][b])

    def test_sample_simplex_best_of_k_p1_selects_highest_cosine(self) -> None:
        bsz, k_cand, seq_len, d_z, vocab_size = 3, 4, 6, 8, 300
        z_chunk_raw = F.normalize(torch.eye(d_z)[:bsz], dim=-1)
        z_chunk_wht = torch.randn(bsz, d_z)
        # Desired winning candidate index per batch row: [2, 0, 3]
        target_winners = [2, 0, 3]

        class _ControlledModel:
            def __init__(self) -> None:
                self.call_batches: List[int] = []

            def sample_batch_revisable(self, z_chunk_wht: torch.Tensor, **kwargs: Any) -> Dict[str, Any]:
                _ = kwargs
                n_total = z_chunk_wht.size(0)
                self.call_batches.append(n_total)
                gen_ids = torch.full((n_total, seq_len), 256, dtype=torch.long)
                gen_lens = torch.full((n_total,), 4, dtype=torch.long)
                gen_confs = torch.full((n_total,), 0.5, dtype=torch.float32)
                pred_len = torch.full((n_total,), 4.0, dtype=torch.float32)
                p1_final = F.softmax(torch.zeros((n_total, seq_len, vocab_size)), dim=-1)
                gen_texts: List[str] = []
                for idx in range(n_total):
                    gen_ids[idx, :4] = 65 + idx
                    gen_texts.append(f"cand_{idx}")
                return {
                    "gen_ids": gen_ids, "gen_lens": gen_lens, "pred_len": pred_len,
                    "p1_final": p1_final, "gen_texts": gen_texts, "gen_confs": gen_confs,
                    "mean_p_copy": 0.1, "mean_revisions_per_beat": 0.2, "n_utf8_repairs": 1,
                }

        class _ControlledEncoder:
            def __init__(self) -> None:
                self.last_mask: Optional[torch.Tensor] = None

            def encode_dual(self, ids: torch.Tensor, attention_mask: torch.Tensor, return_hidden: bool = False):
                _ = return_hidden
                self.last_mask = attention_mask.clone()
                n_total = ids.size(0)
                z_out = torch.zeros((n_total, d_z), dtype=torch.float32)
                for idx in range(n_total):
                    tok0 = int(ids[idx, 0].item()) - 65
                    b = tok0 // k_cand if n_total == bsz * k_cand else idx
                    c = tok0 % k_cand if n_total == bsz * k_cand else 0
                    if c == target_winners[b]:
                        z_out[idx] = z_chunk_raw[b]  # cosine = +1.0
                    else:
                        z_out[idx] = -z_chunk_raw[b]  # cosine = -1.0
                return {"z_god": z_out}

        ctrl_model = _ControlledModel()
        ctrl_enc = _ControlledEncoder()
        out = sample_simplex_best_of_k_p1(
            model=ctrl_model, length_predictor=None, encoder=ctrl_enc, tokenizer=_ByteUtf8Tokenizer(),
            z_chunk_raw=z_chunk_raw, z_chunk_wht=z_chunk_wht, k_candidates=k_cand, seed=77,
        )
        self.assertEqual(ctrl_model.call_batches, [bsz * k_cand])
        self.assertEqual(out["k_candidates"], k_cand)
        self.assertAlmostEqual(out["mean_best_rt_cos"], 1.0, places=5)
        expected_win_flat = [b * k_cand + target_winners[b] for b in range(bsz)]
        self.assertEqual(out["gen_texts"], [f"cand_{i}" for i in expected_win_flat])
        self.assertEqual(out["gen_ids"][:, 0].tolist(), [65 + i for i in expected_win_flat])
        self.assertEqual(tuple(ctrl_enc.last_mask.shape), (bsz * k_cand, seq_len))  # type: ignore[union-attr]

        # Also verify k_candidates=1 fast path & real SimplexFlowBrocaV43 integration
        out_k1 = sample_simplex_best_of_k_p1(
            model=ctrl_model, length_predictor=None, encoder=ctrl_enc, tokenizer=_ByteUtf8Tokenizer(),
            z_chunk_raw=z_chunk_raw, z_chunk_wht=z_chunk_wht, k_candidates=1, seed=77,
        )
        self.assertEqual(out_k1["k_candidates"], 1)
        self.assertEqual(len(out_k1["gen_texts"]), bsz)

        real_model = v43.SimplexFlowBrocaV43(
            d_z=8, d_model=8, d_macro=8, d_ctx=8, d_flow=16, d_ptr=8,
            n_layers=1, n_heads=2, ffn_mult=2, vocab_size=300, max_beats=4,
        ).eval()
        real_lp = AnchorV4ChunkLengthPredictor(
            d_z=8, d_model=8, d_macro=8, d_ctx=8, d_beat=8, hidden_dim=16, max_beats=4,
        ).eval()

        class _HashEncoder:
            def encode_dual(self, ids: torch.Tensor, attention_mask: torch.Tensor, return_hidden: bool = False):
                _ = return_hidden
                w = (ids.float() * attention_mask.float()).sum(dim=1, keepdim=True) + 1.0
                vec = torch.sin(w * torch.arange(1, d_z + 1, dtype=torch.float32).unsqueeze(0))
                return {"z_god": F.normalize(vec, dim=-1)}

        out_real = sample_simplex_best_of_k_p1(
            model=real_model, length_predictor=real_lp, encoder=_HashEncoder(),
            tokenizer=_ByteUtf8Tokenizer(), z_chunk_raw=z_chunk_raw, z_chunk_wht=z_chunk_wht,
            k_candidates=3, num_rounds=2, ode_steps_per_round=2, use_utf8_viterbi=True,
            pad_token_id=256, seed=42,
        )
        self.assertEqual(tuple(out_real["gen_lens"].shape), (bsz,))
        self.assertEqual(out_real["k_candidates"], 3)
        self.assertTrue(-1.01 <= out_real["mean_best_rt_cos"] <= 1.01)

    def test_best_of_k_utf8_repairs_counts_only_selected_winners(self) -> None:
        bsz, k_cand, seq_len, d_z, vocab_size = 3, 4, 6, 8, 300
        z_chunk_raw = F.normalize(torch.eye(d_z)[:bsz], dim=-1)
        z_chunk_wht = torch.randn(bsz, d_z)
        target_winners = [2, 0, 3]
        winner_repairs = [1, 0, 2]

        # Also verify decode_simplex_utf8_viterbi(..., return_per_row=True)
        logits = torch.full((2, 4, vocab_size), -6.0)
        logits[0, :, 0x41] = 8.0  # 0 repairs
        logits[1, :, 0x41] = 1.0
        logits[1, 0, 0x9A] = 8.0  # 1 lone continuation repair
        logits[1, 2, 0x9A] = 8.0  # +1 lone continuation repair -> 2 repairs on row 1
        probs = F.softmax(logits, dim=-1)
        out2, n_rep2 = decode_simplex_utf8_viterbi(probs, torch.tensor([4, 4]), pad_token_id=256)
        out3, n_rep3, per_row = decode_simplex_utf8_viterbi(
            probs, torch.tensor([4, 4]), pad_token_id=256, return_per_row=True
        )
        self.assertTrue(torch.equal(out2, out3))
        self.assertEqual(n_rep2, 2)
        self.assertEqual(n_rep3, 2)
        self.assertEqual(per_row.tolist(), [0, 2])

        class _PerRowRepairModel:
            def sample_batch_revisable(self, z_chunk_wht: torch.Tensor, **kwargs: Any) -> Dict[str, Any]:
                _ = kwargs
                n_total = z_chunk_wht.size(0)
                gen_ids = torch.full((n_total, seq_len), 256, dtype=torch.long)
                gen_lens = torch.full((n_total,), 4, dtype=torch.long)
                gen_confs = torch.full((n_total,), 0.5, dtype=torch.float32)
                pred_len = torch.full((n_total,), 4.0, dtype=torch.float32)
                per_row_rep = torch.full((n_total,), 5, dtype=torch.long)
                gen_texts: List[str] = []
                for idx in range(n_total):
                    b, c = idx // k_cand, idx % k_cand
                    if c == target_winners[b]:
                        per_row_rep[idx] = winner_repairs[b]
                    gen_ids[idx, :4] = 65 + idx
                    gen_texts.append(f"cand_{idx}")
                return {
                    "gen_ids": gen_ids, "gen_lens": gen_lens, "pred_len": pred_len,
                    "gen_texts": gen_texts, "gen_confs": gen_confs,
                    "mean_p_copy": 0.1, "mean_revisions_per_beat": 0.2,
                    "n_utf8_repairs": int(per_row_rep.sum().item()),
                    "n_utf8_repairs_per_row": per_row_rep,
                }

        class _WinnerEncoder:
            def encode_dual(self, ids: torch.Tensor, attention_mask: torch.Tensor, return_hidden: bool = False):
                _ = (attention_mask, return_hidden)
                n_total = ids.size(0)
                z_out = torch.zeros((n_total, d_z), dtype=torch.float32)
                for idx in range(n_total):
                    tok0 = int(ids[idx, 0].item()) - 65
                    b, c = tok0 // k_cand, tok0 % k_cand
                    z_out[idx] = z_chunk_raw[b] if c == target_winners[b] else -z_chunk_raw[b]
                return {"z_god": z_out}

        out = sample_simplex_best_of_k_p1(
            model=_PerRowRepairModel(), length_predictor=None, encoder=_WinnerEncoder(),
            tokenizer=_ByteUtf8Tokenizer(), z_chunk_raw=z_chunk_raw, z_chunk_wht=z_chunk_wht,
            k_candidates=k_cand, seed=98,
        )
        # Must equal sum(winner_repairs) == 3, NOT sum across all 12 candidates (3 + 9*5 = 48)!
        self.assertEqual(out["n_utf8_repairs"], sum(winner_repairs))
        self.assertEqual(out["n_utf8_repairs_per_row"].tolist(), winner_repairs)

        # End-to-end check on real SimplexFlowBrocaV43 forced to emit 0x9A on fixed true_len=4
        real_m = v43.SimplexFlowBrocaV43(
            d_z=d_z, d_model=d_z, d_macro=d_z, d_ctx=d_z, d_flow=16, d_ptr=8,
            n_layers=1, n_heads=2, ffn_mult=2, vocab_size=vocab_size, max_beats=4,
        ).eval()
        with torch.no_grad():
            real_m.vocab_head.weight.zero_()
            real_m.vocab_head.bias.fill_(-6.0)
            real_m.vocab_head.bias[0x9A] = 10.0
            real_m.vocab_head.bias[0x41] = 2.0

        class _ConstEnc:
            def encode_dual(self, ids: torch.Tensor, attention_mask: torch.Tensor, return_hidden: bool = False):
                _ = (attention_mask, return_hidden)
                return {"z_god": torch.ones((ids.size(0), d_z), dtype=torch.float32)}

        t_lens = torch.full((bsz,), 4, dtype=torch.long)
        out_k1 = sample_simplex_best_of_k_p1(
            model=real_m, length_predictor=None, encoder=_ConstEnc(), tokenizer=_ByteUtf8Tokenizer(),
            z_chunk_raw=z_chunk_raw, z_chunk_wht=z_chunk_wht, k_candidates=1,
            num_rounds=2, ode_steps_per_round=2, use_utf8_viterbi=True,
            use_true_len=True, true_len=t_lens, pad_token_id=256, seed=7,
        )
        out_k4 = sample_simplex_best_of_k_p1(
            model=real_m, length_predictor=None, encoder=_ConstEnc(), tokenizer=_ByteUtf8Tokenizer(),
            z_chunk_raw=z_chunk_raw, z_chunk_wht=z_chunk_wht, k_candidates=4,
            num_rounds=2, ode_steps_per_round=2, use_utf8_viterbi=True,
            use_true_len=True, true_len=t_lens, pad_token_id=256, seed=7,
        )
        self.assertEqual(out_k1["n_utf8_repairs"], bsz)
        # Before #098 fix, K=4 inflated n_utf8_repairs 4x to 4*bsz=12; now it equals bsz=3!
        self.assertEqual(out_k4["n_utf8_repairs"], out_k1["n_utf8_repairs"])

    def test_stabilize_bf16_backward_compat_logit_bound_log_p1_and_step0_grads(self) -> None:
        torch.manual_seed(2098)
        vocab_size, d_flow, pad_id = 128, 64, 127
        m_legacy = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=d_flow, d_ptr=32,
            n_layers=4, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
        )
        self.assertFalse(m_legacy.stabilize_bf16)
        legacy_keys = set(m_legacy.state_dict().keys())
        for forbidden in ("cond_norm.weight", "kv_norm.weight", "blocks.0.sa_q_norm.weight", "blocks.0.ca_k_norm.weight"):
            self.assertNotIn(forbidden, legacy_keys)

        m_stab = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=d_flow, d_ptr=32,
            n_layers=4, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
            stabilize_bf16=True,
        )
        self.assertTrue(m_stab.stabilize_bf16)
        stab_keys = set(m_stab.state_dict().keys())
        for req in ("cond_norm.weight", "kv_norm.weight", "blocks.0.sa_q_norm.weight", "blocks.0.ca_k_norm.weight"):
            self.assertIn(req, stab_keys)

        # 1. Verify log_p1 matches p1_hat in FP32 and step-0 gradients flow to ALL parameters
        bsz, seq_len, pool_m = 4, 8, 5
        z_t = torch.randn(bsz, seq_len, vocab_size)
        t_vec = torch.full((bsz,), 0.4)
        c_mask = torch.ones(bsz, seq_len)
        z_c = torch.randn(bsz, 64)
        z_m = torch.randn(bsz, 64)
        has_m = torch.tensor([1.0, 1.0, 0.0, 1.0])
        b_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        ctx = torch.randn(bsz, 6, 64)
        ctx_m = torch.ones(bsz, 6)
        a_tok = torch.randn(bsz, pool_m, 64)
        a_ids = torch.randint(0, vocab_size - 1, (bsz, pool_m))
        a_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32)

        p1_hat, _, aux = m_stab(
            z_t, t_vec, c_mask, z_c, z_macro_wht=z_m, has_macro=has_m, beat_idx=b_idx,
            ctx_tokens=ctx, ctx_mask=ctx_m, a_tokens=a_tok, a_ids=a_ids, a_mask=a_mask,
        )
        self.assertIn("log_p1", aux)
        self.assertLess((torch.exp(aux["log_p1"]) - p1_hat).abs().max().item(), 1e-5)

        tgt_ids = torch.randint(0, vocab_size - 1, (bsz, seq_len))
        v_len = torch.tensor([6, 5, 7, 4], dtype=torch.long)
        loss, _ = m_stab.compute_loss(
            target_ids=tgt_ids, valid_len=v_len, z_chunk_wht=z_c, z_macro_wht=z_m,
            has_macro=has_m, beat_idx=b_idx, ctx_tokens=ctx, ctx_mask=ctx_m,
            a_tokens=a_tok, a_ids=a_ids, a_mask=a_mask, pad_token_id=pad_id,
            full_mask_prob=0.0, locked_corrupt_prob=0.5,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in m_stab.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad on {name}")
            self.assertTrue(bool(torch.isfinite(p.grad).all()), f"Non-finite grad on {name}")
            self.assertGreater(p.grad.abs().sum().item(), 0.0, f"Zero step-0 grad on {name}")

        # 2. Under 2.5x weight growth + adaln std=0.14 on 8-layer model, stabilized SA logits remain bounded
        m8_stab = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=64, d_ptr=32,
            n_layers=8, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
            stabilize_bf16=True,
        ).eval()
        with torch.no_grad():
            for name, p in m8_stab.named_parameters():
                if p.ndim >= 2 and "adaln" not in name:
                    p.mul_(2.5)
                elif "adaln" in name and p.ndim >= 2:
                    p.normal_(0.0, 0.14)
            cond_v, kv_b, kv_val = m8_stab.build_conditioning(
                t_vec, z_c, z_macro_wht=z_m, has_macro=has_m, beat_idx=b_idx, ctx_tokens=ctx, ctx_mask=ctx_m
            )
            h_cur = torch.randn(bsz, seq_len, 64)
            max_sa_sc = 0.0
            for blk in m8_stab.blocks:
                sh_sa, r_sc_sa, _, _, _, _ = blk.adaln(cond_v).unsqueeze(1).chunk(6, dim=-1)
                h_sa = blk.norm_sa(h_cur) * (1.0 + 0.5 * torch.tanh(r_sc_sa)) + sh_sa
                q, k, _ = blk.sa_qkv(h_sa).chunk(3, dim=-1)
                qf = F.layer_norm(blk._split(q).float(), (blk.head_dim,), blk.sa_q_norm.weight.float(), blk.sa_q_norm.bias.float(), blk.sa_q_norm.eps)
                kf = F.layer_norm(blk._split(k).float(), (blk.head_dim,), blk.sa_k_norm.weight.float(), blk.sa_k_norm.bias.float(), blk.sa_k_norm.eps)
                sc = torch.matmul(qf, kf.transpose(-2, -1)) * (blk.head_dim ** -0.5)
                max_sa_sc = max(max_sa_sc, float(sc.abs().max().item()))
                h_cur = blk(h_cur, cond_v, c_mask, kv_b, kv_val)
            self.assertLess(max_sa_sc, 30.0)
            self.assertTrue(bool(torch.isfinite(h_cur).all()))


if __name__ == "__main__":
    unittest.main()
