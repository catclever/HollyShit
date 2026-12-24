"""Unit tests for Phase 4 v4.5 bilingual micro-chunker, English lexicon reranking,
whole-word atomic locking, alnum pointer boost, and weighted length loss (CPU-only)."""

from __future__ import annotations

import os
import re
import time
import unittest
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
import model.phase4_v43_simplex_flow_cuda as v43
from model.phase4_v43_utf8_utils import (
    extract_allowlist_words,
    is_cjk_dominant,
    load_en_lexicon,
    sample_simplex_best_of_k_p1,
    score_english_lexicon_validity,
    split_into_bilingual_micro_chunks,
    split_into_micro_chunks_by_tokens,
)
from training.core.char_tokenizer import CharTokenizer


def _assert_no_split_ascii_words(tc: unittest.TestCase, chunks: List[str]) -> None:
    """Assert no boundary between adjacent chunks cuts inside an `[A-Za-z0-9]` word or contraction."""
    for a, b in zip(chunks[:-1], chunks[1:]):
        if not a or not b:
            continue
        left, right = a[-1], b[0]
        both_alnum = left.isascii() and left.isalnum() and right.isascii() and right.isalnum()
        tc.assertFalse(
            both_alnum,
            f"Mid-word split detected between {a!r} and {b!r}",
        )
        if left == "'" and len(a) >= 2 and a[-2].isascii() and a[-2].isalpha():
            tc.assertFalse(
                right.isascii() and right.isalpha(),
                f"Contraction split detected between {a!r} and {b!r}",
            )
        if right == "'" and len(b) >= 2 and b[1].isascii() and b[1].isalpha():
            tc.assertFalse(
                left.isascii() and left.isalpha(),
                f"Contraction split detected between {a!r} and {b!r}",
            )


def _assert_no_partial_ascii_word_lock(
    tc: unittest.TestCase, cand_ids: List[int], locked: List[bool]
) -> None:
    """Assert every maximal contiguous ASCII word run in `cand_ids` is either all-locked or all-unlocked."""
    n = len(cand_ids)
    j = 0
    while j < n:
        tid = cand_ids[j]
        if (48 <= tid <= 57) or (65 <= tid <= 90) or (97 <= tid <= 122):
            s = j
            j += 1
            while j < n:
                t = cand_ids[j]
                if (48 <= t <= 57) or (65 <= t <= 90) or (97 <= t <= 122):
                    j += 1
                elif (
                    t == 39
                    and (j + 1) < n
                    and ((65 <= cand_ids[j - 1] <= 90) or (97 <= cand_ids[j - 1] <= 122))
                    and ((65 <= cand_ids[j + 1] <= 90) or (97 <= cand_ids[j + 1] <= 122))
                ):
                    j += 1
                else:
                    break
            if (j - s) >= 2:
                flags = locked[s:j]
                tc.assertTrue(
                    all(flags) or (not any(flags)),
                    f"Partial lock inside ASCII word span [{s}:{j}] ids={cand_ids[s:j]} flags={flags}",
                )
        else:
            j += 1


class _ExactLengthPredictor(torch.nn.Module):
    def __init__(self, target_lens: torch.Tensor) -> None:
        super().__init__()
        self._target_lens = target_lens.float()

    def forward(self, z_chunk_wht: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        _ = kwargs
        return self._target_lens.to(device=z_chunk_wht.device)


class TestPhase4V45BilingualSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = CharTokenizer()

    def test_char_tokenizer_ascii_ids(self) -> None:
        self.assertEqual(self.tok.encode("0", add_special_tokens=False), [48])
        self.assertEqual(self.tok.encode("9", add_special_tokens=False), [57])
        self.assertEqual(self.tok.encode("A", add_special_tokens=False), [65])
        self.assertEqual(self.tok.encode("Z", add_special_tokens=False), [90])
        self.assertEqual(self.tok.encode("a", add_special_tokens=False), [97])
        self.assertEqual(self.tok.encode("z", add_special_tokens=False), [122])
        self.assertEqual(self.tok.encode(" ", add_special_tokens=False), [32])
        self.assertEqual(self.tok.encode("'", add_special_tokens=False), [39])
        for code in range(128):
            self.assertEqual(self.tok.encode(chr(code), add_special_tokens=False), [code])

    def test_bilingual_micro_chunker_lossless_and_word_protection(self) -> None:
        tok = self.tok
        self.assertTrue(is_cjk_dominant("机器学习是人工智能的核心"))
        self.assertFalse(is_cjk_dominant("To build an effective team dynamic"))
        self.assertFalse(is_cjk_dominant("   "))

        # 1. Pure Chinese: exact <= 12 tokens per beat, 100% lossless
        zh_text = "机器学习是人工智能的一个重要分支，它通过数据不断学习规律，从而实现对未知样本的准确预测与泛化。"
        zh_chunks = split_into_bilingual_micro_chunks(zh_text, tok)
        self.assertEqual("".join(zh_chunks), zh_text)
        self.assertGreater(len(zh_chunks), 2)
        for ch in zh_chunks:
            self.assertLessEqual(len(tok.encode(ch, add_special_tokens=False)), 12)
        # Legacy function remains 100% intact
        legacy_zh = split_into_micro_chunks_by_tokens(zh_text, tok, max_chunk_tokens=12)
        self.assertEqual("".join(legacy_zh), zh_text)

        # 2. Pure English: <= 36 whole-word phrases, zero split words, 100% lossless
        en_text = (
            "To build an effective team dynamic, consider the following tips: "
            "communicate transparently, establish clear milestones, and don't overlook "
            "constructive feedback during every sprint review."
        )
        en_chunks = split_into_bilingual_micro_chunks(en_text, tok)
        self.assertEqual("".join(en_chunks), en_text)
        self.assertGreater(len(en_chunks), 2)
        _assert_no_split_ascii_words(self, en_chunks)
        for ch in en_chunks:
            self.assertLessEqual(len(tok.encode(ch, add_special_tokens=False)), 36)

        # 3. Mixed ZH + EN with embedded brands/tickers/years
        mixed_cases = [
            "我非常喜欢开 Lamborghini、Buggati 和 Ferrari 超级跑车，它们在2008年就闻名全球。",
            "北京奥运会恰好是在2008年夏天举办的，当年AAPL股价也经历了剧烈波动！",
            "你好！🚀In 2008, AAPL and Buggati outperformed expectations across global markets. 𠮷测试结束。",
        ]
        for text in mixed_cases:
            chunks = split_into_bilingual_micro_chunks(text, tok)
            self.assertEqual("".join(chunks), text)
            _assert_no_split_ascii_words(self, chunks)
            for ch in chunks:
                self.assertEqual(ch.encode("utf-8").decode("utf-8", errors="strict"), ch)
                self.assertLessEqual(len(tok.encode(ch, add_special_tokens=False)), 36)
        # Verify key entities stay intact inside a single chunk
        mixed_0 = split_into_bilingual_micro_chunks(mixed_cases[0], tok)
        for ent in ("Lamborghini", "Buggati", "Ferrari", "2008"):
            self.assertTrue(any(ent in c for c in mixed_0), f"Entity {ent} split in {mixed_0}")

        # 4. Long single unbroken token fallback (> 36 tokens)
        long_tok = "a" * 50
        long_chunks = split_into_bilingual_micro_chunks(long_tok, tok)
        self.assertEqual("".join(long_chunks), long_tok)
        self.assertEqual([len(c) for c in long_chunks], [36, 14])

        # 5. Tiny trailing rebalance without splitting an English word
        en_tiny_tail = (
            "To build an effective team dynamic, consider the following great strategies now."
        )
        en_tail_chunks = split_into_bilingual_micro_chunks(en_tiny_tail, tok)
        self.assertEqual("".join(en_tail_chunks), en_tiny_tail)
        _assert_no_split_ascii_words(self, en_tail_chunks)
        for ch in en_tail_chunks:
            self.assertLessEqual(len(tok.encode(ch, add_special_tokens=False)), 36)
        self.assertGreater(len(tok.encode(en_tail_chunks[-1], add_special_tokens=False)), 6)

        # CJK tiny trailing rebalance (13 chars -> 6 + 7, both <= 12)
        zh_13 = "一二三四五六七八九十甲乙丙"
        zh_13_chunks = split_into_bilingual_micro_chunks(zh_13, tok)
        self.assertEqual("".join(zh_13_chunks), zh_13)
        self.assertEqual(len(zh_13_chunks), 2)
        for ch in zh_13_chunks:
            self.assertLessEqual(len(tok.encode(ch, add_special_tokens=False)), 12)
            self.assertGreater(len(tok.encode(ch, add_special_tokens=False)), 2)

        # Empty input
        self.assertEqual(split_into_bilingual_micro_chunks("", tok), [])

    def test_english_lexicon_validity_and_allowlist(self) -> None:
        gz_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "model",
            "data",
            "en_lexicon_v45.txt.gz",
        )
        self.assertTrue(os.path.isfile(gz_path), f"Missing lexicon file: {gz_path}")

        load_en_lexicon.cache_clear()
        t0 = time.perf_counter()
        lex = load_en_lexicon()
        load_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(len(lex), 200_000)
        self.assertLess(load_ms, 500.0)

        # 1. All v6 Jabberwocky tokens must be flagged INVALID
        jabber = (
            "corintaples mentive woile coutried foctrien contiticer "
            "postimel contifles auign tuices andicaples buildingold woud"
        )
        inv_ratio, n_inv, n_chk = score_english_lexicon_validity(jabber)
        self.assertEqual(n_chk, 13)
        self.assertEqual(n_inv, 13)
        self.assertAlmostEqual(inv_ratio, 1.0, places=6)

        # 2. Clean real English sentences must score 0 invalid
        clean_sentences = [
            "To build an effective team dynamic, consider the following tips:",
            "Here is a list of countries located in Africa: Nigeria, Egypt, Kenya.",
            "Don't worry, it's what you're looking for; we've been running and stopped early.",
            "The happiest developers quickly improved performance and scalability.",
        ]
        for s in clean_sentences:
            r, ni, nc = score_english_lexicon_validity(s)
            self.assertGreater(nc, 0)
            self.assertEqual(ni, 0, f"Unexpected invalid words in {s!r}: ratio={r}, ni={ni}/{nc}")
            self.assertEqual(r, 0.0)

        # 3. Prompt allowlist protects proper nouns, brands, tickers, code identifiers
        allow = extract_allowlist_words([
            "Compare AAPL, Buggati, DeltaNet, PyTorch, and Kaelina in 2008."
        ])
        for w in ("aapl", "buggati", "deltanet", "pytorch", "kaelina", "2008"):
            self.assertIn(w, allow)
        r_allow, ni_allow, nc_allow = score_english_lexicon_validity(
            "In 2008, AAPL and Buggati outperformed expectations with DeltaNet and Kaelina.",
            allowlist=allow,
        )
        self.assertGreater(nc_allow, 0)
        self.assertEqual(ni_allow, 0)
        self.assertEqual(r_allow, 0.0)

        # 4. Short ALL-CAPS acronyms, numbers, and CJK are skipped
        r_skip, ni_skip, nc_skip = score_english_lexicon_validity("2008年 USA AI GDP AAPL 增长！")
        self.assertEqual((r_skip, ni_skip, nc_skip), (0.0, 0, 0))

    def test_whole_word_atomic_locking_in_revisable_round_rerank(self) -> None:
        tok = self.tok
        # Row 0: English phrase with contraction ("don't build team")
        # Row 1: Pure CJK ("机器学习算法模型")
        en_ids = tok.encode("don't build team", add_special_tokens=False)
        zh_ids = tok.encode("机器学习算法模型", add_special_tokens=False)
        seq_len = max(len(en_ids), len(zh_ids))
        pad_id = tok.pad_token_id

        best_id = torch.full((2, seq_len), pad_id, dtype=torch.long)
        best_id[0, : len(en_ids)] = torch.tensor(en_ids, dtype=torch.long)
        best_id[1, : len(zh_ids)] = torch.tensor(zh_ids, dtype=torch.long)
        l_ref = torch.tensor([len(en_ids), len(zh_ids)], dtype=torch.long)

        # Deliberately alternate high/low confidences inside English words to trigger partial locking
        # when whole_word_lock=False, and verify whole_word_lock=True NEVER partially locks a word!
        best_prob = torch.zeros((2, seq_len), dtype=torch.float32)
        for j in range(len(en_ids)):
            best_prob[0, j] = 0.95 if (j % 2 == 0) else 0.25
        # Make "team" clearly highest-confidence whole word
        team_start = len("don't build ")
        best_prob[0, team_start : team_start + 4] = torch.tensor([0.92, 0.88, 0.91, 0.89])
        for j in range(len(zh_ids)):
            best_prob[1, j] = 0.10 + 0.10 * j

        # Compare whole_word_lock=False (legacy per-slot) vs whole_word_lock=True
        lb_legacy = torch.zeros((2, seq_len), dtype=torch.bool)
        li_legacy = torch.full((2, seq_len), pad_id, dtype=torch.long)
        v43._revisable_round_rerank(
            lb_legacy, li_legacy, best_prob, best_id, best_prob,
            l_ref, r_idx=0, n_rounds=4, pad_idx=pad_id,
            revision_enabled=True, whole_word_lock=False,
        )
        # Legacy topk locks exactly ceil(16 * 1/4) = 4 individual slots across words
        self.assertEqual(int(lb_legacy[0, : len(en_ids)].sum().item()), 4)

        lb_ww = torch.zeros((2, seq_len), dtype=torch.bool)
        li_ww = torch.full((2, seq_len), pad_id, dtype=torch.long)
        for r_idx in range(3):
            v43._revisable_round_rerank(
                lb_ww, li_ww, best_prob, best_id, best_prob,
                l_ref, r_idx=r_idx, n_rounds=4, pad_idx=pad_id,
                revision_enabled=True, whole_word_lock=True,
            )
            _assert_no_partial_ascii_word_lock(
                self, en_ids, lb_ww[0, : len(en_ids)].tolist()
            )
            # CJK row still locks exact per-character schedule: ceil(8 * (r+1)/4) = 2, 4, 6
            self.assertEqual(int(lb_ww[1, : len(zh_ids)].sum().item()), 2 * (r_idx + 1))

        # Round 0 should have locked the high-confidence whole word "team" atomically
        lb_r0 = torch.zeros((2, seq_len), dtype=torch.bool)
        li_r0 = torch.full((2, seq_len), pad_id, dtype=torch.long)
        v43._revisable_round_rerank(
            lb_r0, li_r0, best_prob, best_id, best_prob,
            l_ref, r_idx=0, n_rounds=4, pad_idx=pad_id,
            revision_enabled=True, whole_word_lock=True,
        )
        self.assertTrue(all(lb_r0[0, team_start : team_start + 4].tolist()))

    def test_simplex_max_canvas_40_state_dict_alnum_ptr_and_len_weights(self) -> None:
        torch.manual_seed(119)
        vocab_size, d_flow, pad_id = 300, 64, 256
        model_16 = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=d_flow, d_ptr=32,
            n_layers=2, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
            stabilize_bf16=True,
        )
        model_40 = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=d_flow, d_ptr=32,
            n_layers=2, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
            stabilize_bf16=True,
        )
        # Verify zero parameter shape changes between max_canvas_len=16 and max_canvas_len=40
        sd_16 = model_16.state_dict()
        sd_40 = model_40.state_dict()
        self.assertEqual(set(sd_16.keys()), set(sd_40.keys()))
        for k in sd_16:
            self.assertEqual(tuple(sd_16[k].shape), tuple(sd_40[k].shape))
        model_40.load_state_dict(sd_16)

        len_pred = AnchorV4ChunkLengthPredictor(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_beat=16, hidden_dim=64, max_beats=8,
        )

        # 1. Verify _compute_rarity_pointer_loss boost_alnum_ptr boosts frequent digits/uppercase
        # Create a batch where '2' (50) and 'A' (65) appear frequently (above median) & ctx_occ=4 (>3, <=6)
        tgt_p = torch.tensor([[50, 50, 50, 65, 65, 65]], dtype=torch.long)
        a_ids_p = torch.tensor([[50, 50, 50, 50, 65, 65, 65, 65]], dtype=torch.long)
        a_mask_p = torch.ones_like(a_ids_p, dtype=torch.float32)
        valid_p = torch.ones_like(tgt_p, dtype=torch.bool)
        t_w_p = torch.ones_like(tgt_p, dtype=torch.float32)
        ptr_w_p = torch.full((1, 6, 8), 1.0 / 8.0, dtype=torch.float32)
        # When p_copy is already 0.85, boosted target (0.85) has much lower BCE than unboosted (0.35)
        p_copy_hi = torch.full((1, 6), 0.85, dtype=torch.float32)
        l_off = v43._compute_rarity_pointer_loss(
            ptr_w_p, p_copy_hi, tgt_p, valid_p, valid_p, t_w_p,
            a_ids_p, a_mask_p, vocab_size, boost_alnum_ptr=False,
        )
        l_on = v43._compute_rarity_pointer_loss(
            ptr_w_p, p_copy_hi, tgt_p, valid_p, valid_p, t_w_p,
            a_ids_p, a_mask_p, vocab_size, boost_alnum_ptr=True,
        )
        self.assertLess(float(l_on.item()), float(l_off.item()))

        # 2. Verify len_loss_weights exact weighted SmoothL1 behavior
        bsz, seq_len = 4, 36
        tgt_ids = torch.randint(48, 122, (bsz, seq_len))
        valid_len = torch.tensor([34, 28, 12, 36], dtype=torch.long)
        z_chunk = torch.randn(bsz, 64)
        a_tokens = torch.randn(bsz, 8, 64)
        a_ids = tgt_ids[:, :8].clone()
        a_mask = torch.ones(bsz, 8)

        # Deterministic length predictor with known errors [2.0, 0.0, 0.0, 0.0]
        fixed_lp = _ExactLengthPredictor(torch.tensor([32.0, 28.0, 12.0, 36.0]))
        torch.manual_seed(555)
        _, m_none = model_40.compute_loss(
            target_ids=tgt_ids, valid_len=valid_len, z_chunk_wht=z_chunk,
            a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask, length_predictor=fixed_lp,
            max_canvas_len=40, pad_token_id=pad_id, len_loss_weights=None,
        )
        torch.manual_seed(555)
        _, m_ones = model_40.compute_loss(
            target_ids=tgt_ids, valid_len=valid_len, z_chunk_wht=z_chunk,
            a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask, length_predictor=fixed_lp,
            max_canvas_len=40, pad_token_id=pad_id, len_loss_weights=torch.ones(bsz),
        )
        self.assertAlmostEqual(m_none["loss_len"], m_ones["loss_len"], places=6)

        torch.manual_seed(555)
        _, m_w0 = model_40.compute_loss(
            target_ids=tgt_ids, valid_len=valid_len, z_chunk_wht=z_chunk,
            a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask, length_predictor=fixed_lp,
            max_canvas_len=40, pad_token_id=pad_id,
            len_loss_weights=torch.tensor([2.5, 0.0, 0.0, 0.0]),
        )
        expected_row0 = float(F.smooth_l1_loss(torch.tensor(32.0), torch.tensor(34.0), beta=1.5).item())
        self.assertAlmostEqual(m_w0["loss_len"], expected_row0, places=5)

        # 3. Full forward + backward at max_canvas_len=40 with all v4.5 options enabled
        loss, metrics = model_40.compute_loss(
            target_ids=tgt_ids, valid_len=valid_len, z_chunk_wht=z_chunk,
            a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask, length_predictor=len_pred,
            max_canvas_len=40, pad_token_id=pad_id,
            boost_alnum_ptr=True, ptr_loss_scale=1.5,
            len_loss_weights=torch.tensor([2.5, 1.0, 2.5, 1.0]),
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model_40.vocab_head.weight.grad)
        self.assertTrue(bool(torch.isfinite(model_40.vocab_head.weight.grad).all()))
        self.assertIsNotNone(len_pred.mlp[0].weight.grad)

        # 4. Sampling at max_canvas_len=40 with whole_word_lock=True
        model_40.eval()
        len_pred.eval()
        out_ww = model_40.sample_batch_revisable(
            z_chunk_wht=z_chunk, a_tokens=a_tokens, a_ids=a_ids, a_mask=a_mask,
            length_predictor=len_pred, num_rounds=4, ode_steps_per_round=2,
            use_utf8_viterbi=True, use_true_len=True, true_len=valid_len,
            max_canvas_len=40, pad_token_id=pad_id, tokenizer=self.tok,
            whole_word_lock=True, return_round_trace=True,
        )
        self.assertEqual(tuple(out_ww["gen_ids"].shape), (bsz, 40))
        self.assertEqual(out_ww["gen_lens"].tolist(), valid_len.tolist())
        # Round 0 starts with empty prev_locked so cand_ids == best_id identically
        tr0 = out_ww["round_trace"][0]
        for b in range(bsz):
            l_b = int(valid_len[b].item())
            _assert_no_partial_ascii_word_lock(
                self, tr0["best_id"][b, :l_b].tolist(), tr0["locked_mask"][b, :l_b].tolist()
            )

        # Controlled English-phrase logits: verify ZERO partial ASCII word locks across ALL rounds
        phrase = "build effective team tips"
        p_ids = self.tok.encode(phrase, add_special_tokens=False)
        p_len = len(p_ids)
        phrase_model = v43.SimplexFlowBrocaV43(
            d_z=64, d_model=64, d_macro=64, d_ctx=64, d_flow=64, d_ptr=32,
            n_layers=1, n_heads=4, ffn_mult=2, vocab_size=vocab_size, max_beats=8,
            stabilize_bf16=True,
        ).eval()
        orig_fwd = phrase_model.forward

        def _phrase_fwd(z_t, t, canvas_mask, z_chunk_wht, **kwargs):
            p1_hat, gate_logits, aux = orig_fwd(z_t, t, canvas_mask, z_chunk_wht, **kwargs)
            b_sz, l_seq, v_sz = p1_hat.shape
            logits = torch.full((b_sz, l_seq, v_sz), -4.0, device=p1_hat.device)
            for j, tid in enumerate(p_ids):
                if j < l_seq:
                    # Vary per-letter strength inside words to stress whole-word atomic locking
                    logits[:, j, tid] = 2.0 + (3.0 if (j % 2 == 0) else 0.5)
            p1_ctrl = F.softmax(logits, dim=-1)
            return p1_ctrl, gate_logits, aux

        phrase_model.forward = _phrase_fwd  # type: ignore[method-assign]
        out_phrase = phrase_model.sample_batch_revisable(
            z_chunk_wht=z_chunk[:2], num_rounds=4, ode_steps_per_round=2,
            use_utf8_viterbi=True, use_true_len=True,
            true_len=torch.tensor([p_len, p_len], dtype=torch.long),
            max_canvas_len=40, pad_token_id=pad_id, tokenizer=self.tok,
            whole_word_lock=True, return_round_trace=True,
        )
        for tr in out_phrase["round_trace"][:-1]:
            for b in range(2):
                _assert_no_partial_ascii_word_lock(
                    self, p_ids, tr["locked_mask"][b, :p_len].tolist()
                )
        self.assertEqual(out_phrase["gen_texts"], [phrase, phrase])

    def test_best_of_k_en_lexicon_penalty_and_a_ids_allowlist(self) -> None:
        tok = self.tok
        bsz, k_cand, d_z, seq_len = 2, 3, 8, 40
        z_raw = F.normalize(torch.eye(d_z)[:bsz], dim=-1)
        z_wht = torch.randn(bsz, d_z)

        # Row 0: cand 0 is Jabberwocky with slightly higher cosine (0.95); cand 1 is clean English (0.90)
        # Row 1: cand 0 has prompt entity "Buggati DeltaNet Kaelina" (0.95) -> MUST NOT be penalized!
        cand_texts_by_row = [
            [
                "corintaples mentive woile coutried",
                "consider the following effective tips",
                "foctrien postimel contifles woud",
            ],
            [
                "In 2008, Buggati and DeltaNet helped Kaelina.",
                "In 2008, a good car helped everyone.",
                "buildingold auign tuices andicaples",
            ],
        ]
        cos_by_row = [
            [0.95, 0.90, 0.80],
            [0.95, 0.90, 0.80],
        ]

        # Build a_ids containing Row 1's prompt entities ("Buggati DeltaNet Kaelina")
        a_row0 = tok.encode("tips", add_special_tokens=False)
        a_row1 = tok.encode("Buggati DeltaNet Kaelina", add_special_tokens=False)
        a_max = max(len(a_row0), len(a_row1))
        a_ids = torch.full((bsz, a_max), tok.pad_token_id, dtype=torch.long)
        a_mask = torch.zeros((bsz, a_max), dtype=torch.float32)
        a_ids[0, : len(a_row0)] = torch.tensor(a_row0, dtype=torch.long)
        a_mask[0, : len(a_row0)] = 1.0
        a_ids[1, : len(a_row1)] = torch.tensor(a_row1, dtype=torch.long)
        a_mask[1, : len(a_row1)] = 1.0

        class _LexTestModel:
            def __init__(self) -> None:
                self.last_whole_word_lock: Optional[bool] = None

            def sample_batch_revisable(self, z_chunk_wht: torch.Tensor, **kwargs: Any) -> Dict[str, Any]:
                self.last_whole_word_lock = kwargs.get("whole_word_lock")
                n_total = z_chunk_wht.size(0)
                gen_ids = torch.full((n_total, seq_len), tok.pad_token_id, dtype=torch.long)
                gen_lens = torch.ones((n_total,), dtype=torch.long)
                gen_confs = torch.full((n_total,), 0.8, dtype=torch.float32)
                pred_len = torch.full((n_total,), 20.0, dtype=torch.float32)
                gen_texts: List[str] = []
                for idx in range(n_total):
                    b, c = idx // k_cand, idx % k_cand
                    txt = cand_texts_by_row[b][c]
                    enc = tok.encode(txt, add_special_tokens=False)[:seq_len]
                    gen_ids[idx, : len(enc)] = torch.tensor(enc, dtype=torch.long)
                    gen_lens[idx] = len(enc)
                    # Tag last slot with candidate index for deterministic encoder lookup
                    gen_ids[idx, -1] = idx
                    gen_texts.append(txt)
                return {
                    "gen_ids": gen_ids, "gen_lens": gen_lens, "pred_len": pred_len,
                    "gen_texts": gen_texts, "gen_confs": gen_confs,
                    "mean_p_copy": 0.1, "mean_revisions_per_beat": 0.0,
                    "n_utf8_repairs": 0,
                    "n_utf8_repairs_per_row": torch.zeros((n_total,), dtype=torch.long),
                }

        class _CosEncoder:
            def encode_dual(self, ids: torch.Tensor, attention_mask: torch.Tensor, return_hidden: bool = False):
                _ = (attention_mask, return_hidden)
                n_total = ids.size(0)
                z_out = torch.zeros((n_total, d_z), dtype=torch.float32)
                for idx in range(n_total):
                    b, c = idx // k_cand, idx % k_cand
                    cos_t = cos_by_row[b][c]
                    ortho = torch.zeros(d_z, dtype=torch.float32)
                    ortho[(b + 2) % d_z] = 1.0
                    z_out[idx] = cos_t * z_raw[b] + ((1.0 - cos_t * cos_t) ** 0.5) * ortho
                return {"z_god": z_out}

        m = _LexTestModel()
        enc = _CosEncoder()

        # Default (penalty=0.0): picks cand 0 on both rows by raw cosine
        out_off = sample_simplex_best_of_k_p1(
            model=m, length_predictor=None, encoder=enc, tokenizer=tok,
            z_chunk_raw=z_raw, z_chunk_wht=z_wht, a_ids=a_ids, a_mask=a_mask,
            k_candidates=k_cand, max_canvas_len=40,
        )
        self.assertFalse(m.last_whole_word_lock)
        self.assertEqual(out_off["gen_texts"][0], cand_texts_by_row[0][0])
        self.assertEqual(out_off["gen_texts"][1], cand_texts_by_row[1][0])
        self.assertIn("mean_en_invalid_ratio", out_off)

        # With en_lexicon_penalty_weight=0.15 + whole_word_lock=True (and context_allowlist_texts=None!):
        # Row 0 flips from Jabberwocky (0.95 - 0.15 = 0.80) -> clean English (0.90 - 0.0 = 0.90)
        # Row 1 keeps cand 0 because a_ids automatically allowlists Buggati/DeltaNet/Kaelina!
        out_on = sample_simplex_best_of_k_p1(
            model=m, length_predictor=None, encoder=enc, tokenizer=tok,
            z_chunk_raw=z_raw, z_chunk_wht=z_wht, a_ids=a_ids, a_mask=a_mask,
            k_candidates=k_cand, max_canvas_len=40,
            whole_word_lock=True, en_lexicon_penalty_weight=0.15,
        )
        self.assertTrue(m.last_whole_word_lock)
        self.assertEqual(out_on["gen_texts"][0], cand_texts_by_row[0][1])
        self.assertEqual(out_on["gen_texts"][1], cand_texts_by_row[1][0])
        self.assertAlmostEqual(out_on["mean_en_invalid_ratio"], 0.0, places=6)

        # Real SimplexFlowBrocaV43 integration with max_canvas_len=40, whole_word_lock=True, penalty=0.15
        real_model = v43.SimplexFlowBrocaV43(
            d_z=d_z, d_model=d_z, d_macro=d_z, d_ctx=d_z, d_flow=16, d_ptr=8,
            n_layers=1, n_heads=2, ffn_mult=2, vocab_size=300, max_beats=4,
        ).eval()

        class _HashEnc:
            def encode_dual(self, ids: torch.Tensor, attention_mask: torch.Tensor, return_hidden: bool = False):
                _ = return_hidden
                w = (ids.float() * attention_mask.float()).sum(dim=1, keepdim=True) + 1.0
                return {"z_god": F.normalize(torch.sin(w * torch.arange(1, d_z + 1).unsqueeze(0)), dim=-1)}

        out_real = sample_simplex_best_of_k_p1(
            model=real_model, length_predictor=None, encoder=_HashEnc(), tokenizer=tok,
            z_chunk_raw=z_raw, z_chunk_wht=z_wht, a_ids=a_ids, a_mask=a_mask,
            k_candidates=2, num_rounds=2, ode_steps_per_round=2,
            use_true_len=True, true_len=torch.tensor([24, 30], dtype=torch.long),
            max_canvas_len=40, pad_token_id=tok.pad_token_id,
            whole_word_lock=True, en_lexicon_penalty_weight=0.15,
            context_allowlist_texts=["CustomTokenX", "CustomTokenY"],
        )
        # max(true_len)=30 + canvas_margin=4 = 34 (<= max_canvas_len=40)
        self.assertEqual(tuple(out_real["gen_ids"].shape), (bsz, 34))
        self.assertEqual(out_real["gen_lens"].tolist(), [24, 30])
        self.assertIn("mean_en_invalid_ratio", out_real)


if __name__ == "__main__":
    unittest.main()
