#!/usr/bin/env python3
"""Unit tests for the P1.5 English Alpha-BPE cartridge (#125).

Fast (no checkpoint, no network). Builds a small (vocab 2000) cartridge from the local omni EN
sample when available (override with env ``P15_SAMPLE_JSON``); otherwise falls back to a tiny
embedded synthetic corpus and skips the sample-only checks.

Run:  .venv/bin/python -m unittest tests.test_p15_en_bpe_cartridge -v
"""

from __future__ import annotations

import collections
import json
import os
import random
import shutil
import sys
import tempfile
import unittest
from typing import List, Tuple

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.p15_en_bpe_cartridge import (  # noqa: E402
    CASE_LOWER,
    CASE_TITLE,
    CASE_UPPER,
    META_FILE,
    N_SPECIAL,
    UNK_ID,
    AlphaBPECartridge,
    CharVocabMismatchError,
    combine_p1_descriptor,
    evaluate_beats,
    iter_bpe_train_words,
    split_case_subruns,
)
from model.phase4_v43_utf8_utils import split_into_bilingual_micro_chunks  # noqa: E402
from training.core.char_tokenizer import CharTokenizer  # noqa: E402

DEFAULT_SAMPLE = (
    "/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/"
    "probe_p15_out/omni_en_freq_and_val.json"
)
SAMPLE_JSON = os.environ.get("P15_SAMPLE_JSON", DEFAULT_SAMPLE)

_SYNTHETIC = (
    "The cat sat on the mat. The dog sat on the rug. I am happy that the cat is on the mat. "
    "We went to the market and bought apples, bread and milk for 3.50 dollars at 10:30. "
    "It's a nice day; the sun is shining and the birds are singing in the trees. "
    "She said that the results were good, and they agreed to continue the project next week. "
)

TRICKY = [
    "Hello, World!  It's 3.14 at 10:30\n",
    "iPhone HTTPServer McDONALD I am A.",
    "naïve café — “quoted”",
    "当年AAPL股价",
    "Version 2.0.1 released on 2024-05-17 (build #42) & 99% passed",
    " leading single space",
    "  two leading spaces",
    "trailing spaces   ",
    "tab\tand\nnewline \n x",
    "ABc XYZw a I",
    "",
]
EXTRA_CHARS = "当年股价"  # force a few CJK chars into the test passthrough table


def _load_corpus() -> Tuple[List[str], List[str], bool]:
    ct = CharTokenizer()
    if os.path.isfile(SAMPLE_JSON):
        with open(SAMPLE_JSON, "r", encoding="utf-8") as f:
            d = json.load(f)
        val_ex = {t.strip() for _, t in d["val_omni_en"]} | {t.strip() for _, t in d["val_50k_en"]}
        train = [t for _, t in d["train_en_sample"] if t.strip() not in val_ex]
        tr_beats = [b for t in train for b in split_into_bilingual_micro_chunks(t, ct, 10, 12, 28, 36)]
        va_beats = [b for _, t in d["val_omni_en"] for b in split_into_bilingual_micro_chunks(t, ct, 10, 12, 28, 36)]
        return tr_beats, va_beats, True
    text = _SYNTHETIC * 40
    return split_into_bilingual_micro_chunks(text, ct, 10, 12, 28, 36), [], False


class TestP15EnBpeCartridge(unittest.TestCase):
    cart: AlphaBPECartridge
    val_beats: List[str]
    has_sample: bool

    @classmethod
    def setUpClass(cls) -> None:
        cls.char_tok = CharTokenizer()
        tr_beats, cls.val_beats, cls.has_sample = _load_corpus()
        wf: collections.Counter = collections.Counter()
        for b in tr_beats:
            wf.update(iter_bpe_train_words(b))
        cls.cart = AlphaBPECartridge.build(
            wf,
            tr_beats,
            vocab_size=2000 if cls.has_sample else 300,
            extra_passthrough_chars=EXTRA_CHARS,
            char_tok=cls.char_tok,
        )

    # ------------------------------------------------------------------ segmentation
    def test_case_subrun_split(self) -> None:
        self.assertEqual(split_case_subruns("HTTPServer"), ["HTTP", "Server"])
        self.assertEqual(split_case_subruns("iPhone"), ["i", "Phone"])
        self.assertEqual(split_case_subruns("McDONALD"), ["Mc", "DONALD"])
        self.assertEqual(split_case_subruns("I"), ["I"])
        self.assertEqual(split_case_subruns("ABc"), ["A", "Bc"])
        self.assertEqual(list(iter_bpe_train_words("iPhone HTTPServer")), ["i", "phone", "http", "server"])

    def test_roundtrip_tricky_strings(self) -> None:
        for s in TRICKY:
            with self.subTest(s=s):
                if self.cart.is_encodable(s):
                    e = self.cart.encode(s)
                    self.assertEqual(self.cart.decode(e.ids, e.lead_space, e.case), s)
                    self.assertNotIn(UNK_ID, e.ids)
                    # spans tile the text and each slot renders exactly its span
                    pos = 0
                    for i, (a, b) in enumerate(e.char_spans):
                        self.assertEqual(a, pos)
                        self.assertEqual(self.cart.decode([e.ids[i]], [e.lead_space[i]], [e.case[i]]), s[a:b])
                        pos = b
                    self.assertEqual(pos, len(s))
                    self.assertEqual(self.cart.n_slots(s), len(e))
                else:
                    with self.assertRaises(ValueError):
                        self.cart.encode(s)
                    self.assertIn(UNK_ID, self.cart.encode(s, strict=False).ids)

    def test_unencodable_is_consistent(self) -> None:
        s = "emoji 😀 here"  # multi-byte in CharTokenizer -> never a single passthrough id
        self.assertFalse(self.cart.is_encodable(s))
        with self.assertRaises(ValueError):
            self.cart.encode(s)
        e = self.cart.encode(s, strict=False)
        self.assertEqual(e.ids.count(UNK_ID), 1)
        self.assertEqual(self.cart.decode(e.ids, e.lead_space, e.case), "emoji \ufffd here")
        self.assertTrue(self.cart.is_encodable("当年AAPL股价"))  # extra passthrough chars

    def test_digits_are_char_passthrough(self) -> None:
        e = self.cart.encode("2024 0.5")
        self.assertEqual(e.is_piece, [False] * len(e))
        self.assertEqual([self.cart.id_to_string(i) for i in e.ids], ["2", "0", "2", "4", "0", ".", "5"])
        self.assertEqual(e.lead_space, [0, 0, 0, 0, 1, 0, 0])

    # ------------------------------------------------------------------- format head
    def _slots(self, s: str) -> List[Tuple[str, int, int, str]]:
        e = self.cart.encode(s)
        return [(self.cart.id_to_string(i), ls, cs, s[a:b]) for i, ls, cs, (a, b) in zip(e.ids, e.lead_space, e.case, e.char_spans)]

    def test_format_head_case_and_space(self) -> None:
        s = "iPhone HTTPServer McDONALD I am A."
        sl = self._slots(s)
        by_start = {}
        e = self.cart.encode(s)
        for k, (a, _) in enumerate(e.char_spans):
            by_start[a] = k
        # 'i' of iPhone: lower, no lead space
        k = by_start[0]
        self.assertEqual((e.case[k], e.lead_space[k]), (CASE_LOWER, 0))
        # 'Phone': first piece Title, others lower
        k = by_start[1]
        self.assertEqual(e.case[k], CASE_TITLE)
        j = k + 1
        while j < len(e) and e.char_spans[j][1] <= 6:
            self.assertEqual(e.case[j], CASE_LOWER)
            j += 1
        # ' HTTP': lead space on first piece, all pieces UPPER
        k = by_start[6]
        self.assertEqual(e.lead_space[k], 1)
        j = k
        while e.char_spans[j][1] <= 11:
            self.assertEqual(e.case[j], CASE_UPPER)
            j += 1
        self.assertEqual(e.case[j], CASE_TITLE)  # 'Server'
        # 'DONALD' all UPPER
        for k2 in range(len(e)):
            a, b = e.char_spans[k2]
            if 20 <= a and b <= 26:
                self.assertEqual(e.case[k2], CASE_UPPER)
        # single-letter uppercase 'I' and 'A' -> Title, with lead space
        for txt in (" I", " A"):
            hits = [x for x in sl if x[3] == txt]
            self.assertEqual(len(hits), 1, (txt, sl))
            self.assertEqual(hits[0][:3], (txt.strip().lower(), 1, CASE_TITLE))

    def test_whitespace_convention(self) -> None:
        sl = self._slots("a  b")
        self.assertEqual([(p, ls) for p, ls, _, _ in sl], [("a", 0), (" ", 0), ("b", 1)])
        sl = self._slots(" x\n y ")
        self.assertEqual([(p, ls) for p, ls, _, _ in sl], [("x", 1), ("\n", 0), ("y", 1), (" ", 0)])
        sl = self._slots("x \n")
        self.assertEqual([(p, ls) for p, ls, _, _ in sl], [("x", 0), ("\n", 1)])
        e = self.cart.encode("tab\there   end  ")
        for i, ls in zip(e.ids, e.lead_space):
            if self.cart.id_to_string(i) == " ":
                self.assertEqual(ls, 0)  # explicit space slots never carry lead_space

    # -------------------------------------------------------------------- id space
    def test_compact_id_space_disjoint(self) -> None:
        c = self.cart
        sp = set(c.special_ids)
        pc = set(c.piece_ids.tolist())
        pt = set(c.passthrough_ids.tolist())
        self.assertEqual(len(sp), N_SPECIAL)
        self.assertEqual(len(pc), c.n_pieces)
        self.assertFalse(sp & pc or sp & pt or pc & pt)
        self.assertEqual(sp | pc | pt, set(range(c.vocab_size)))
        self.assertTrue(all(p.isascii() and p.isalpha() and p.islower() for p in c.pieces))
        self.assertNotIn("<unk>", c.pieces)
        self.assertEqual(len(set(c.pieces)), c.n_pieces)
        for ch in "abcdefghijklmnopqrstuvwxyz":
            self.assertIn(ch, c.pieces)
        for ch in "0123456789 .,!?;:'\"-()\n\t":
            self.assertIn(ch, c.passthrough_chars)
        self.assertFalse(any(ch.isascii() and ch.isalpha() for ch in c.passthrough_chars))

    def test_passthrough_char_id_mapping(self) -> None:
        c = self.cart
        self.assertEqual(c.passthrough_char_id_tensor.tolist(), [c.en_to_char_id[i] for i in c.passthrough_ids.tolist()])
        for en_id, cid in c.en_to_char_id.items():
            ch = c.id_to_string(en_id)
            self.assertEqual(self.char_tok.encode(ch, add_special_tokens=False), [cid])
            self.assertEqual(c.char_id_to_en[cid], en_id)
        self.assertEqual(len(set(c.en_to_char_id.values())), len(c.en_to_char_id))

    # ------------------------------------------------------------- char-id contract
    def test_resegment_char_ids_matches_encode(self) -> None:
        for s in TRICKY:
            if not self.cart.is_encodable(s):
                continue
            with self.subTest(s=s):
                cids = self.cart.to_char_ids(s)
                self.assertEqual(cids, self.char_tok.encode(s, add_special_tokens=False))
                e = self.cart.encode(s)
                self.assertEqual(self.cart.resegment_char_ids(cids), e)
                self.assertEqual(self.cart.resegment_char_ids(torch.tensor(cids, dtype=torch.long)), e)
                self.assertEqual(self.cart.decode_to_char_ids(e.ids, e.lead_space, e.case), cids)

    def test_decode_skips_specials_and_accepts_tensors(self) -> None:
        e = self.cart.encode("Hi there")
        ids = [2] + e.ids + [3, 0, 0]
        ls = [0] + e.lead_space + [1, 0, 0]
        cs = [0] + e.case + [0, 0, 0]
        t = e.to_tensors()
        self.assertEqual(self.cart.decode(ids, ls, cs), "Hi there")
        self.assertEqual(self.cart.decode(t["ids"], t["lead_space"], t["case"]), "Hi there")
        with self.assertRaises(ValueError):
            self.cart.decode([self.cart.vocab_size], [0], [0])

    # ----------------------------------------------------------------- save / load
    def test_save_load_roundtrip_and_hash_guard(self) -> None:
        tmp = tempfile.mkdtemp(prefix="p15_cart_test_")
        try:
            self.cart.save(tmp)
            for fn in ("tokenizer.json", META_FILE, "word_prior.pt"):
                self.assertTrue(os.path.isfile(os.path.join(tmp, fn)), fn)
            c2 = AlphaBPECartridge.load(tmp, char_tok=self.char_tok)
            self.assertEqual(c2.pieces, self.cart.pieces)
            self.assertEqual(c2.passthrough_chars, self.cart.passthrough_chars)
            self.assertEqual(c2.en_to_char_id, self.cart.en_to_char_id)
            self.assertEqual(c2.vocab_size, self.cart.vocab_size)
            self.assertEqual(c2.meta(), self.cart.meta())
            for s in TRICKY + (self.val_beats[:200] if self.has_sample else []):
                self.assertEqual(c2.encode(s, strict=False), self.cart.encode(s, strict=False))
            for s in ("the cat sat on the mat", "mat the on sat cat the"):
                self.assertAlmostEqual(c2.prior_logprob(s), self.cart.prior_logprob(s), places=9)

            # (a) tampered hash in meta
            mp = os.path.join(tmp, META_FILE)
            with open(mp, "r", encoding="utf-8") as f:
                meta = json.load(f)
            good = meta["char_vocab_sha256"]
            meta["char_vocab_sha256"] = "0" * 64
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(meta, f)
            with self.assertRaises(CharVocabMismatchError):
                AlphaBPECartridge.load(tmp, char_tok=self.char_tok)
            meta["char_vocab_sha256"] = good
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(meta, f)
            # (b) runtime char vocab differs
            other = CharTokenizer()
            other.vocab = dict(other.vocab)
            other.vocab["<NEW_TOKEN>"] = 8000
            with self.assertRaises(CharVocabMismatchError):
                AlphaBPECartridge.load(tmp, char_tok=other)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------------ prior
    def test_prior_prefers_natural_order(self) -> None:
        c = self.cart
        nat = "the cat sat on the mat"
        rng = random.Random(0)
        words = nat.split()
        for _ in range(5):
            sh = words[:]
            while sh == words:
                rng.shuffle(sh)
            self.assertGreater(c.prior_logprob(nat), c.prior_logprob(" ".join(sh)), sh)
        for bad in ("the the the the the the", "the cat cat sat sat on", "the cat the cat the cat"):
            self.assertGreater(c.prior_logprob_per_word(nat), c.prior_logprob_per_word(bad), bad)
        self.assertEqual(c.prior_logprob("12 34 !!"), 0.0)
        # the plain bigram LM (no repetition defense) still prefers natural vs shuffled order
        self.assertGreater(
            c.prior_logprob(nat, penalize_repeats=False), c.prior_logprob("mat the on sat cat the", penalize_repeats=False)
        )

    # ------------------------------------------------------------------ descriptors
    def test_descriptor_builder_with_fake_encoder(self) -> None:
        calls: List[int] = []

        def fake(strs: List[str]) -> torch.Tensor:
            calls.append(len(strs))
            return torch.tensor(
                [[len(s), sum(ch in "aeiou" for ch in s), ord(s[0]) - 96, 1.0] for s in strs], dtype=torch.float32
            )

        d = self.cart.build_piece_descriptors(fake, batch_size=97)
        self.assertEqual(tuple(d.shape), (self.cart.n_pieces, 4))
        self.assertEqual(sum(calls), self.cart.n_pieces)
        self.assertTrue(all(n <= 97 for n in calls))
        self.assertTrue(torch.allclose(d.norm(dim=-1), torch.ones(self.cart.n_pieces), atol=1e-5))
        k = self.cart.pieces.index("the") if "the" in self.cart.pieces else 0
        p = self.cart.pieces[k]
        ref = torch.tensor([len(p), sum(ch in "aeiou" for ch in p), ord(p[0]) - 96, 1.0])
        self.assertTrue(torch.allclose(d[k], ref / ref.norm(), atol=1e-6))
        with self.assertRaises(ValueError):
            self.cart.build_piece_descriptors(lambda s: torch.zeros(len(s) + 1, 3))

    def test_combine_p1_descriptor_shapes(self) -> None:
        g = torch.Generator().manual_seed(0)
        b, l = 5, 7
        zg = torch.randn(b, 1024, generator=g)
        sp = torch.randn(b, 1024, generator=g)
        hs = torch.randn(b, l, 32, generator=g)
        mask = torch.ones(b, l)
        mask[0, 2:] = 0.0  # a 2-char word
        d5 = combine_p1_descriptor(zg, sp, hs, mask, kind="d5")
        self.assertEqual(tuple(d5.shape), (b, 2440))  # matches #124 D5 dim
        self.assertTrue(torch.allclose(d5.norm(dim=-1), torch.ones(b), atol=1e-5))
        d1 = combine_p1_descriptor(zg, sp, hs, mask, kind="z_god")
        self.assertEqual(tuple(d1.shape), (b, 1024))
        with self.assertRaises(ValueError):
            combine_p1_descriptor(zg, sp, hs, mask, kind="nope")

    # ------------------------------------------------------------------ val beats
    def test_val_beats_slots_and_roundtrip(self) -> None:
        if not self.has_sample:
            self.skipTest(f"local sample not found: {SAMPLE_JSON}")
        beats = self.val_beats  # all held-out val_omni_en beats (~7k, evaluates in <0.5s)
        st = evaluate_beats(self.cart, beats)
        self.assertEqual(st["roundtrip_exact_pct_of_encodable"], 100.0)
        self.assertEqual(st["coverage_pct"], 100.0)
        self.assertGreaterEqual(st["encodable_pct"], 97.0)
        self.assertGreaterEqual(st["le16_pct"], 95.0)  # vocab 2000 test cartridge; 16k is higher
        n16 = sum(1 for b in beats if self.cart.n_slots(b) <= 16)
        self.assertGreaterEqual(n16 / len(beats), 0.95)
        for b in beats[:300]:
            if self.cart.is_encodable(b):
                self.assertEqual(self.cart.resegment_char_ids(self.cart.to_char_ids(b)), self.cart.encode(b))


if __name__ == "__main__":
    unittest.main()
