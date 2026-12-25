#!/usr/bin/env python3
"""P1.5 Mountable English Cartridge: Alphabetic BPE subword vocabulary (#125).

The frozen #098 Left Brain (`SimplexFlowBrocaV43`) decodes over the 8000-id char vocabulary of
`training.core.char_tokenizer.CharTokenizer`. Letter-by-letter English collapses under NAT
letter-slot phase collision, so English beats are re-expressed in a *compact EN id space*
`V_en` made of lowercase alphabetic BPE pieces plus a char-passthrough table that reuses the
#098 char ids for everything that is not an ASCII letter. This module is the tokenizer / data
layer only (no neural model).

Slot convention (lossless, byte-exact)
--------------------------------------
A beat string is scanned left to right into *slots*. Every slot carries three fields:

* ``id``          compact EN id (special | BPE piece | passthrough char)
* ``lead_space``  0/1 — a single ASCII space ``' '`` rendered *before* the slot
* ``case``        0 = lower, 1 = Title (first char upper), 2 = UPPER. Always 0 for passthrough.

1. **Letters.** Every maximal ``[A-Za-z]+`` run is split at case transitions with the regex
   ``[A-Z]+(?![a-z]) | [A-Z][a-z]* | [a-z]+`` so each *sub-run* is exactly one of
   lower / Title / UPPER::

       HTTPServer -> HTTP | Server      iPhone -> i | Phone      McDONALD -> Mc | DONALD

   Each sub-run is lowercased and BPE-encoded into >= 1 pieces. Per-piece case:

   * lower sub-run  -> every piece ``case=0``
   * Title sub-run  -> first piece ``case=1``, remaining pieces ``case=0``
   * UPPER sub-run  -> every piece ``case=2``
   * A **1-letter uppercase sub-run** (``I``, ``A``, the ``A`` in ``ABc``) is canonicalised as
     **Title** (``case=1``) — it renders identically and keeps the encoding unique.

   Decoding a piece is purely local: lower -> as-is, Title -> ``s[0].upper() + s[1:]``,
   UPPER -> ``s.upper()``. The encoder is deterministic, so ``encode(decode(e)) == e`` for any
   canonical encoding ``e``.

2. **Passthrough.** Every other character (digits, punctuation, whitespace, CJK, accented
   letters, symbols) is one passthrough slot carrying its #098 CharTokenizer id. A character is
   representable only if CharTokenizer maps it to exactly ONE id (ASCII -> byte id, or a vocab
   entry) AND that id is in the cartridge passthrough table. Otherwise ``is_encodable`` is
   False and the caller must route the beat to the plain #098 char path (``encode(...,
   strict=False)`` emits ``<unk>`` slots instead of raising).

3. **Whitespace.** A space at position ``i`` is *absorbed* as ``lead_space=1`` of the next slot
   iff ``i + 1 < len(text)`` and ``text[i + 1] != ' '`` — i.e. the last space of every space run
   that is followed by a non-space character (this includes a single leading space at the
   beginning of a beat, and a space before ``\\n``). All other spaces (the first ``k-1`` spaces
   of a ``k``-space run, and trailing spaces at the end of the text) become explicit ``' '``
   passthrough slots with ``lead_space=0``. ``\\n``, ``\\t``, ``\\r`` are always explicit
   passthrough slots. Consequently explicit space slots never carry ``lead_space=1``.

4. ``char_spans[k] = (start, end)`` are offsets into the original text covering exactly the
   characters slot ``k`` decodes to (an absorbed space is *included* in its slot span), so the
   spans tile the text.

Compact id space ``V_en``
-------------------------
``[0..4] specials (<pad>, <unk>, <bos>, <eos>, <mask>)`` + ``[BPE pieces]`` (HF tokenizer order,
``<unk>`` excluded) + ``[passthrough table]`` (mandatory ASCII non-letters ``0x20..0x7E`` and
``\\t \\n \\r`` first, then non-ASCII-letter chars observed in EN train beats by frequency,
capped by ``max_passthrough``). ``en_to_char_id`` maps passthrough rows to #098 char ids so the
next card can copy #098 ``vocab_emb`` / ``vocab_head`` rows.

Omni word prior
---------------
Unigram + bigram model over lowercased whole ``[A-Za-z]+`` words of train beats (bigrams of
adjacent word tokens inside a beat). Unigram: add-k with an OOV bucket over the top-N words.
Bigram: interpolated absolute discounting renormalised over the *kept* (top-N) bigrams::

    P(w | v) = max(c(v,w) - D, 0) / c(v,.) + lambda(v) * P_uni(w)
    lambda(v) = 1 - sum_{w kept} max(c(v,w) - D, 0) / c(v,.)

which sums to 1 for every context. Intended for Best-of-K reranking (order / repetition defense).
Because a plain bigram LM rates loops of frequent words (``the the the``) as cheap, ``logprob``
adds two configurable heuristic penalties by default (``penalize_repeats=False`` gives the pure
LM): ``repeat_penalty`` (6 nats) per unattested immediate self-repeat ``w w`` and
``loop_penalty`` (3 nats) per re-occurring identical bigram within the text.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math
import os
import re
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from training.core.char_tokenizer import CharTokenizer

FORMAT_VERSION = 1
TOKENIZER_FILE = "tokenizer.json"
META_FILE = "cartridge_meta.json"
PRIOR_FILE = "word_prior.pt"

SPECIAL_TOKENS: Tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>", "<mask>")
PAD_ID, UNK_ID, BOS_ID, EOS_ID, MASK_ID = range(len(SPECIAL_TOKENS))
N_SPECIAL = len(SPECIAL_TOKENS)

CASE_LOWER, CASE_TITLE, CASE_UPPER = 0, 1, 2

_ALPHA_RUN_RE = re.compile(r"[A-Za-z]+")
_SUBRUN_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+")
_REPEAT_JUNK_RE = re.compile(r"^(.)\1{2,}$")
_MAX_BPE_TRAIN_WORD_LEN = 24
_MANDATORY_PASSTHROUGH: Tuple[str, ...] = tuple(
    ch for ch in (chr(c) for c in range(0x20, 0x7F)) if not ch.isalpha()
) + ("\t", "\n", "\r")

IdSeq = Union[Sequence[int], torch.Tensor]


class CharVocabMismatchError(ValueError):
    """Raised when a saved cartridge was built against a different #098 char vocabulary."""


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------
def _is_ascii_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def split_case_subruns(run: str) -> List[str]:
    """Split an ``[A-Za-z]+`` run at case transitions into lower / Title / UPPER sub-runs."""
    return _SUBRUN_RE.findall(run)


def subrun_case(sub: str) -> int:
    """Canonical case class of a sub-run (1-letter uppercase -> Title)."""
    if sub.islower():
        return CASE_LOWER
    if len(sub) == 1 or sub[1:].islower():
        return CASE_TITLE
    return CASE_UPPER


def iter_bpe_train_words(text: str) -> Iterator[str]:
    """Lowercased case sub-runs of ``text`` — the exact units the encoder feeds to BPE."""
    for m in _ALPHA_RUN_RE.finditer(text):
        for sub in split_case_subruns(m.group(0)):
            yield sub.lower()


def iter_prior_words(text: str) -> Iterator[str]:
    """Lowercased whole ``[A-Za-z]+`` words used by the omni word prior."""
    for m in _ALPHA_RUN_RE.finditer(text):
        yield m.group(0).lower()


def char_vocab_hash(char_tok: CharTokenizer) -> str:
    """Stable sha256 over the sorted (char, id) pairs of the #098 char vocabulary."""
    payload = json.dumps(sorted(char_tok.vocab.items(), key=lambda kv: kv[1]), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _render_piece(piece: str, case: int) -> str:
    if case == CASE_TITLE:
        return piece[:1].upper() + piece[1:]
    if case == CASE_UPPER:
        return piece.upper()
    return piece


def _as_int_list(x: IdSeq) -> List[int]:
    if isinstance(x, torch.Tensor):
        return [int(v) for v in x.reshape(-1).tolist()]
    return [int(v) for v in x]


def _quantile(sorted_vals: Sequence[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class CartridgeEncoding:
    """Per-slot factorized encoding of one beat."""

    ids: List[int]
    lead_space: List[int]
    case: List[int]
    is_piece: List[bool]
    char_spans: List[Tuple[int, int]]

    def __len__(self) -> int:
        return len(self.ids)

    def to_tensors(self) -> Dict[str, torch.Tensor]:
        return {
            "ids": torch.tensor(self.ids, dtype=torch.long),
            "lead_space": torch.tensor(self.lead_space, dtype=torch.long),
            "case": torch.tensor(self.case, dtype=torch.long),
            "is_piece": torch.tensor(self.is_piece, dtype=torch.bool),
        }


class CartridgeStatsAccumulator:
    """Single-pass streaming accumulator over EN train beats.

    Collects (a) passthrough char frequencies, (b) whole-word unigram counts, (c) adjacent-word
    bigram counts + exact left-context totals for the word prior. To bound memory on the full
    omni stream, bigram counts are pruned with a lossy-counting floor once the table exceeds
    ``bigram_prune_threshold`` entries (kept counts are then lower bounds; left-context totals
    stay exact, so the renormalised prior remains a proper distribution).
    """

    def __init__(self, bigram_prune_threshold: int = 5_000_000) -> None:
        self.char_freq: collections.Counter = collections.Counter()
        self.uni: collections.Counter = collections.Counter()
        self.ctx: collections.Counter = collections.Counter()
        self.bigram: collections.Counter = collections.Counter()
        self.bigram_prune_threshold = int(bigram_prune_threshold)
        self._prune_floor = 1
        self.n_beats = 0
        self.n_words = 0
        self.n_bigram_prunes = 0

    def add_beat(self, beat: str) -> None:
        self.n_beats += 1
        for ch in beat:
            if not _is_ascii_letter(ch):
                self.char_freq[ch] += 1
        prev: Optional[str] = None
        for w in iter_prior_words(beat):
            self.uni[w] += 1
            self.n_words += 1
            if prev is not None:
                self.ctx[prev] += 1
                self.bigram[(prev, w)] += 1
            prev = w
        if len(self.bigram) > self.bigram_prune_threshold:
            self._prune()

    def _prune(self) -> None:
        while len(self.bigram) > self.bigram_prune_threshold // 2:
            floor = self._prune_floor
            self.bigram = collections.Counter({k: v for k, v in self.bigram.items() if v > floor})
            self._prune_floor += 1
        self.n_bigram_prunes += 1


# ---------------------------------------------------------------------------
# Omni word prior
# ---------------------------------------------------------------------------
class OmniWordPrior:
    """Unigram (add-k, OOV bucket) + renormalised absolute-discount bigram word prior."""

    def __init__(
        self,
        words: List[str],
        uni_counts: List[int],
        ctx_counts: List[int],
        big_left: List[int],
        big_right: List[int],
        big_counts: List[int],
        total_tokens: int,
        add_k: float = 0.1,
        discount: float = 0.75,
        repeat_penalty: float = 6.0,
        repeat_min_count: int = 2,
        loop_penalty: float = 3.0,
    ) -> None:
        self.repeat_penalty = float(repeat_penalty)
        self.repeat_min_count = int(repeat_min_count)
        self.loop_penalty = float(loop_penalty)
        self.words = list(words)
        self.uni_counts = [int(c) for c in uni_counts]
        self.ctx_counts = [int(c) for c in ctx_counts]
        self.big_left = [int(x) for x in big_left]
        self.big_right = [int(x) for x in big_right]
        self.big_counts = [int(x) for x in big_counts]
        self.total_tokens = int(total_tokens)
        self.add_k = float(add_k)
        self.discount = float(discount)
        self.word_to_id = {w: i for i, w in enumerate(self.words)}
        denom = float(self.total_tokens) + self.add_k * (len(self.words) + 1)
        self._log_denom = math.log(max(denom, 1e-12))
        self._oov_logp = math.log(self.add_k) - self._log_denom
        self._big_disc: Dict[Tuple[int, int], float] = {}
        self._big_count: Dict[Tuple[int, int], int] = {}
        kept_mass = [0.0] * len(self.words)
        for l, r, c in zip(self.big_left, self.big_right, self.big_counts):
            cv = max(self.ctx_counts[l], 1)
            d = max(c - self.discount, 0.0) / cv
            self._big_disc[(l, r)] = d
            self._big_count[(l, r)] = c
            kept_mass[l] += d
        self._lambda = [min(1.0, max(1e-9, 1.0 - m)) for m in kept_mass]

    # -- construction -----------------------------------------------------------------------
    @classmethod
    def from_stats(
        cls,
        stats: CartridgeStatsAccumulator,
        max_unigrams: int = 200_000,
        max_bigrams: int = 200_000,
        add_k: float = 0.1,
        discount: float = 0.75,
        repeat_penalty: float = 6.0,
        loop_penalty: float = 3.0,
    ) -> "OmniWordPrior":
        top = stats.uni.most_common(int(max_unigrams))
        words = [w for w, _ in top]
        w2i = {w: i for i, w in enumerate(words)}
        uni_counts = [int(c) for _, c in top]
        ctx_counts = [int(stats.ctx.get(w, 0)) for w in words]
        cand = ((k, v) for k, v in stats.bigram.items() if k[0] in w2i and k[1] in w2i)
        kept = sorted(cand, key=lambda kv: (-kv[1], kv[0]))[: int(max_bigrams)]
        return cls(
            words=words,
            uni_counts=uni_counts,
            ctx_counts=ctx_counts,
            big_left=[w2i[k[0]] for k, _ in kept],
            big_right=[w2i[k[1]] for k, _ in kept],
            big_counts=[int(v) for _, v in kept],
            total_tokens=int(sum(stats.uni.values())),
            add_k=add_k,
            discount=discount,
            repeat_penalty=repeat_penalty,
            loop_penalty=loop_penalty,
        )

    # -- scoring ----------------------------------------------------------------------------
    def unigram_logprob(self, w: str) -> float:
        i = self.word_to_id.get(w)
        if i is None:
            return self._oov_logp
        return math.log(self.uni_counts[i] + self.add_k) - self._log_denom

    def bigram_logprob(self, prev: str, w: str) -> float:
        lp_uni = self.unigram_logprob(w)
        pi = self.word_to_id.get(prev)
        if pi is None or self.ctx_counts[pi] <= 0:
            return lp_uni
        wi = self.word_to_id.get(w)
        disc = self._big_disc.get((pi, wi), 0.0) if wi is not None else 0.0
        return math.log(disc + self._lambda[pi] * math.exp(lp_uni))

    def _self_bigram_count(self, w: str) -> int:
        wi = self.word_to_id.get(w)
        if wi is None:
            return 0
        return self._big_count.get((wi, wi), 0)

    def logprob_words(self, words: Sequence[str], penalize_repeats: bool = True) -> float:
        """Bigram log-prob (+ optional repetition-defense penalties) of a lowercased word list.

        A plain bigram model rates degenerate loops of frequent words (``the the the``) as
        cheap, because backoff mass x a large unigram is still large. For Best-of-K reranking
        of NAT outputs we therefore add two explicit heuristic penalties (nats):

        * ``repeat_penalty`` for an immediate self-repeat ``w w`` whose self-bigram was seen
          fewer than ``repeat_min_count`` times in train (``had had`` style repeats survive);
        * ``loop_penalty`` for every re-occurrence of an identical bigram within the same text.
        """
        if not words:
            return 0.0
        lp = self.unigram_logprob(words[0])
        seen_bigrams: set = set()
        for prev, w in zip(words[:-1], words[1:]):
            lp += self.bigram_logprob(prev, w)
            if penalize_repeats:
                if w == prev and self._self_bigram_count(w) < self.repeat_min_count:
                    lp -= self.repeat_penalty
                if (prev, w) in seen_bigrams:
                    lp -= self.loop_penalty
                seen_bigrams.add((prev, w))
        return lp

    def logprob(self, text: str, penalize_repeats: bool = True) -> float:
        return self.logprob_words(list(iter_prior_words(text)), penalize_repeats)

    def logprob_per_word(self, text: str, penalize_repeats: bool = True) -> float:
        words = list(iter_prior_words(text))
        return self.logprob_words(words, penalize_repeats) / len(words) if words else 0.0

    # -- persistence ------------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "words": self.words,
            "uni_counts": torch.tensor(self.uni_counts, dtype=torch.long),
            "ctx_counts": torch.tensor(self.ctx_counts, dtype=torch.long),
            "big_left": torch.tensor(self.big_left, dtype=torch.long),
            "big_right": torch.tensor(self.big_right, dtype=torch.long),
            "big_counts": torch.tensor(self.big_counts, dtype=torch.long),
            "total_tokens": int(self.total_tokens),
            "add_k": float(self.add_k),
            "discount": float(self.discount),
            "repeat_penalty": float(self.repeat_penalty),
            "repeat_min_count": int(self.repeat_min_count),
            "loop_penalty": float(self.loop_penalty),
        }

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "OmniWordPrior":
        return cls(
            words=list(sd["words"]),
            uni_counts=sd["uni_counts"].tolist(),
            ctx_counts=sd["ctx_counts"].tolist(),
            big_left=sd["big_left"].tolist(),
            big_right=sd["big_right"].tolist(),
            big_counts=sd["big_counts"].tolist(),
            total_tokens=int(sd["total_tokens"]),
            add_k=float(sd["add_k"]),
            discount=float(sd["discount"]),
            repeat_penalty=float(sd.get("repeat_penalty", 6.0)),
            repeat_min_count=int(sd.get("repeat_min_count", 2)),
            loop_penalty=float(sd.get("loop_penalty", 3.0)),
        )


# ---------------------------------------------------------------------------
# BPE training
# ---------------------------------------------------------------------------
def _bpe_train_lines(word_freq: collections.Counter, chunk: int = 200) -> Iterator[str]:
    """Lazily yield weighted training lines (each word repeated by its exact count)."""
    for w, cnt in word_freq.items():
        if not (w.isascii() and w.isalpha() and w.islower() and len(w) <= _MAX_BPE_TRAIN_WORD_LEN):
            continue
        if _REPEAT_JUNK_RE.match(w):
            continue
        rem = int(cnt)
        while rem > 0:
            take = min(rem, chunk)
            yield (" " + w) * take
            rem -= take


def train_alpha_bpe(word_freq: collections.Counter, vocab_size: int, min_frequency: int = 2) -> Tokenizer:
    """Lowercase ASCII alphabetic BPE (HF `tokenizers`), ported from the #124 probe."""
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        min_frequency=int(min_frequency),
        special_tokens=["<unk>"],
        initial_alphabet=list("abcdefghijklmnopqrstuvwxyz"),
        show_progress=False,
    )
    tok.train_from_iterator(_bpe_train_lines(word_freq), trainer=trainer)
    return tok


# ---------------------------------------------------------------------------
# P1 piece descriptors
# ---------------------------------------------------------------------------
def four_zone_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Parameter-free 4-zone soft triangular positional pooling over (B, L, D) -> (B, 4*D)."""
    bsz, seq_len, _ = x.shape
    device = x.device
    m = (mask > 0).float()
    valid_len = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, seq_len)
    denom = (valid_len - 1.0).clamp(min=1.0)
    rel = torch.where(valid_len > 1.5, pos / denom, torch.full_like(pos, 0.5))
    centers = torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], device=device, dtype=torch.float32)
    dist = (rel.unsqueeze(-1) - centers.view(1, 1, 4)).abs()
    w = (1.0 - dist / 0.45).clamp(min=0.0) + 0.02
    w = w * m.unsqueeze(-1)
    w_norm = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
    pooled = torch.einsum("blz,bld->bzd", w_norm, x.float())
    pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-6)
    return pooled.reshape(bsz, -1)


def exact_edge_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """First-4 + last-4 exact slots (zero-padded if shorter) + 4-zone pool -> (B, 12*D)."""
    bsz, seq_len, d = x.shape
    device = x.device
    lens = (mask > 0).long().sum(dim=1).clamp(min=1)
    first4 = torch.zeros((bsz, 4, d), device=device, dtype=torch.float32)
    last4 = torch.zeros((bsz, 4, d), device=device, dtype=torch.float32)
    xu = F.normalize(x.float(), p=2, dim=-1, eps=1e-6)
    for k in range(4):
        valid = (lens > k).float().unsqueeze(-1)
        if k < seq_len:
            first4[:, k] = xu[:, k] * valid
        idx = (lens - 1 - k).clamp(min=0)
        picked = xu.gather(1, idx.view(bsz, 1, 1).expand(bsz, 1, d)).squeeze(1)
        last4[:, k] = picked * valid
    return torch.cat([first4.reshape(bsz, 4 * d), last4.reshape(bsz, 4 * d), four_zone_pool(x, mask)], dim=-1)


def exact_char_len_feat(lengths: torch.Tensor) -> torch.Tensor:
    """8-D smooth sinusoidal + log length feature."""
    ln = lengths.float().clamp(min=1.0)
    log_l = torch.log(ln) / math.log(24.0)
    lin_l = (ln - 1.0) / 16.0
    freqs = torch.tensor([1.0, 2.0, 4.0], device=ln.device, dtype=torch.float32) * math.pi
    ang = lin_l.unsqueeze(-1) * freqs.view(1, -1)
    return torch.cat([log_l.unsqueeze(-1), lin_l.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)


def combine_p1_descriptor(
    z_god: torch.Tensor,
    s_pool: torch.Tensor,
    h_sub: torch.Tensor,
    mask: torch.Tensor,
    kind: str = "d5",
) -> torch.Tensor:
    """Combine raw P1 v3 `encode_dual` outputs into a unit descriptor.

    * ``"z_god"`` : normalised z_god (D1).
    * ``"d5"``    : #124 "D5 exact-edge h_sub" =
      ``normalize([0.7*zg, 0.7*sp, 2.0*edge(h_sub), 0.5*len])`` with each part unit-normalised.
    """
    zg = F.normalize(z_god.float(), p=2, dim=-1, eps=1e-6)
    if kind == "z_god":
        return zg
    if kind != "d5":
        raise ValueError(f"unknown descriptor kind {kind!r} (expected 'z_god' or 'd5')")
    sp = F.normalize(s_pool.float(), p=2, dim=-1, eps=1e-6)
    ed = F.normalize(exact_edge_pool(h_sub.float(), mask), p=2, dim=-1, eps=1e-6)
    lens = (mask > 0).long().sum(dim=1)
    lf = F.normalize(exact_char_len_feat(lens), p=2, dim=-1, eps=1e-6)
    return F.normalize(torch.cat([0.7 * zg, 0.7 * sp, 2.0 * ed, 0.5 * lf], dim=-1), p=2, dim=-1, eps=1e-6)


def make_p1_v3_encode_fn(
    p1_ckpt: str = "checkpoints/p1_v3/charencoder_pt_v3_best",
    device: Optional[torch.device] = None,
    kind: str = "d5",
    max_chars: int = 32,
    char_tok: Optional[CharTokenizer] = None,
) -> Callable[[List[str]], torch.Tensor]:
    """Lazily load the frozen Phase-1 v3 encoder and return ``encode_fn(list[str]) -> (B, d)``.

    The heavy import / checkpoint load happens only when this function is called, never at
    module import, so unit tests do not need the checkpoint. NOTE: z_god here is the raw P1
    output (L2-normalised), NOT #098-whitened with ``stats.g_mean/g_std`` — same as the #124
    D1/D5 descriptor probes.
    """
    from training.infra.bicameral_runtime_utils import load_frozen_phase1_v3_encoder

    dev = device or torch.device("cpu")
    tok = char_tok or CharTokenizer()
    encoder = load_frozen_phase1_v3_encoder(p1_ckpt, dev)["encoder"].eval()
    pad_id = int(tok.pad_token_id)

    @torch.no_grad()
    def _encode(texts: List[str]) -> torch.Tensor:
        seqs = [tok.encode(t, add_special_tokens=False)[:max_chars] or [pad_id] for t in texts]
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), pad_id, device=dev, dtype=torch.long)
        mask = torch.zeros((len(seqs), ml), device=dev, dtype=torch.float32)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, device=dev, dtype=torch.long)
            mask[i, : len(seq)] = 1.0
        out = encoder.encode_dual(ids, attention_mask=mask, return_hidden=False, center_subspace=True)
        return combine_p1_descriptor(out["z_god"], out["s_pool"], out["h_sub"], mask, kind=kind).cpu()

    return _encode


# ---------------------------------------------------------------------------
# The cartridge
# ---------------------------------------------------------------------------
class AlphaBPECartridge:
    """Mountable English cartridge: alphabetic BPE pieces + #098 char passthrough."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        passthrough_chars: Sequence[str],
        passthrough_counts: Optional[Sequence[int]] = None,
        prior: Optional[OmniWordPrior] = None,
        char_tok: Optional[CharTokenizer] = None,
        build_stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.char_tok = char_tok or CharTokenizer()
        self.prior = prior
        self.build_stats: Dict[str, Any] = dict(build_stats or {})

        # --- BPE pieces (HF order, <unk> excluded) ---
        hf_size = tokenizer.get_vocab_size(with_added_tokens=True)
        self.pieces: List[str] = []
        self._hf_to_en: Dict[int, int] = {}
        for hf_id in range(hf_size):
            t = tokenizer.id_to_token(hf_id)
            if t is None or t == "<unk>":
                continue
            if not (t.isascii() and t.isalpha() and t.islower()):
                raise ValueError(f"non-lowercase-alpha BPE piece {t!r}")
            self._hf_to_en[hf_id] = N_SPECIAL + len(self.pieces)
            self.pieces.append(t)
        self.n_pieces = len(self.pieces)
        missing = [c for c in "abcdefghijklmnopqrstuvwxyz" if c not in set(self.pieces)]
        if missing:
            raise ValueError(f"BPE vocab lacks single-letter pieces {missing}; encoding would not be total")

        # --- passthrough table ---
        self.passthrough_chars: List[str] = []
        self.passthrough_counts: List[int] = []
        self.passthrough_char_ids: List[int] = []
        counts = list(passthrough_counts) if passthrough_counts is not None else [0] * len(passthrough_chars)
        seen: set = set()
        for ch, cnt in zip(passthrough_chars, counts):
            if ch in seen:
                continue
            if len(ch) != 1 or _is_ascii_letter(ch):
                raise ValueError(f"invalid passthrough char {ch!r}")
            cids = self.char_tok.encode(ch, add_special_tokens=False)
            if len(cids) != 1:
                raise ValueError(f"passthrough char {ch!r} does not map to a single #098 char id ({cids})")
            seen.add(ch)
            self.passthrough_chars.append(ch)
            self.passthrough_counts.append(int(cnt))
            self.passthrough_char_ids.append(int(cids[0]))
        self.passthrough_offset = N_SPECIAL + self.n_pieces
        self.vocab_size = self.passthrough_offset + len(self.passthrough_chars)
        self._char_to_en: Dict[str, int] = {
            ch: self.passthrough_offset + i for i, ch in enumerate(self.passthrough_chars)
        }
        self.en_to_char_id: Dict[int, int] = {
            self.passthrough_offset + i: cid for i, cid in enumerate(self.passthrough_char_ids)
        }
        self.char_id_to_en: Dict[int, int] = {cid: en for en, cid in self.en_to_char_id.items()}
        self.special_char_ids: Dict[int, Optional[int]] = {
            PAD_ID: int(self.char_tok.pad_token_id),
            UNK_ID: int(self.char_tok.unk_token_id),
            BOS_ID: int(self.char_tok.bos_token_id),
            EOS_ID: int(self.char_tok.eos_token_id),
            MASK_ID: None,
        }
        self._piece_cache: Dict[str, Tuple[int, ...]] = {}

    # ----------------------------------------------------------------------------------- ids
    @property
    def special_ids(self) -> List[int]:
        return list(range(N_SPECIAL))

    @property
    def piece_ids(self) -> torch.Tensor:
        return torch.arange(N_SPECIAL, N_SPECIAL + self.n_pieces, dtype=torch.long)

    @property
    def passthrough_ids(self) -> torch.Tensor:
        return torch.arange(self.passthrough_offset, self.vocab_size, dtype=torch.long)

    @property
    def passthrough_char_id_tensor(self) -> torch.Tensor:
        """#098 char ids aligned with ``passthrough_ids`` (rows to copy from vocab_emb/vocab_head)."""
        return torch.tensor(self.passthrough_char_ids, dtype=torch.long)

    def is_piece_id(self, en_id: int) -> bool:
        return N_SPECIAL <= en_id < self.passthrough_offset

    def is_passthrough_id(self, en_id: int) -> bool:
        return self.passthrough_offset <= en_id < self.vocab_size

    def id_to_string(self, en_id: int) -> str:
        if en_id < N_SPECIAL:
            return SPECIAL_TOKENS[en_id]
        if en_id < self.passthrough_offset:
            return self.pieces[en_id - N_SPECIAL]
        return self.passthrough_chars[en_id - self.passthrough_offset]

    # ---------------------------------------------------------------------------- encoding
    def _encode_lower_word(self, lw: str) -> Tuple[int, ...]:
        cached = self._piece_cache.get(lw)
        if cached is not None:
            return cached
        hf_ids = self.tokenizer.encode(lw).ids
        try:
            res = tuple(self._hf_to_en[i] for i in hf_ids)
        except KeyError as exc:  # pragma: no cover - alphabet guarantees totality
            raise ValueError(f"BPE produced <unk> for {lw!r}") from exc
        if not res:  # pragma: no cover
            raise ValueError(f"BPE produced no pieces for {lw!r}")
        if len(self._piece_cache) > 500_000:
            self._piece_cache.clear()
        self._piece_cache[lw] = res
        return res

    def is_encodable(self, text: str) -> bool:
        """True iff every char is an ASCII letter or in the passthrough table."""
        c2e = self._char_to_en
        return all(_is_ascii_letter(ch) or ch in c2e for ch in text)

    def encode(self, text: str, strict: bool = True) -> CartridgeEncoding:
        """Losslessly segment ``text`` into cartridge slots (see module docstring)."""
        ids: List[int] = []
        lead: List[int] = []
        cases: List[int] = []
        is_piece: List[bool] = []
        spans: List[Tuple[int, int]] = []
        n = len(text)
        i = 0
        while i < n:
            ch = text[i]
            start = i
            ls = 0
            if ch == " " and i + 1 < n and text[i + 1] != " ":
                ls = 1
                i += 1
                ch = text[i]
            if _is_ascii_letter(ch):
                j = i + 1
                while j < n and _is_ascii_letter(text[j]):
                    j += 1
                off = i
                slot_start = start  # first piece of the run also owns the absorbed space
                first = True
                for sub in split_case_subruns(text[i:j]):
                    cs = subrun_case(sub)
                    for k, pid in enumerate(self._encode_lower_word(sub.lower())):
                        plen = len(self.pieces[pid - N_SPECIAL])
                        ids.append(pid)
                        lead.append(ls if first else 0)
                        first = False
                        if cs == CASE_TITLE:
                            cases.append(CASE_TITLE if k == 0 else CASE_LOWER)
                        else:
                            cases.append(cs)
                        is_piece.append(True)
                        spans.append((slot_start, off + plen))
                        off += plen
                        slot_start = off
                if off != j:  # pragma: no cover - BPE pieces must tile the run
                    raise RuntimeError(f"piece tiling mismatch for {text[i:j]!r}")
                i = j
                continue
            en = self._char_to_en.get(ch)
            if en is None:
                if strict:
                    raise ValueError(
                        f"char {ch!r} (U+{ord(ch):04X}) at {i} is not representable by the EN cartridge; "
                        "check is_encodable() and route to the #098 char path"
                    )
                en = UNK_ID
            ids.append(en)
            lead.append(ls)
            cases.append(CASE_LOWER)
            is_piece.append(False)
            spans.append((start, i + 1))
            i += 1
        return CartridgeEncoding(ids=ids, lead_space=lead, case=cases, is_piece=is_piece, char_spans=spans)

    def n_slots(self, text: str) -> int:
        return len(self.encode(text, strict=False))

    def decode(self, ids: IdSeq, lead_space: IdSeq, case: IdSeq, unk_text: str = "\ufffd") -> str:
        """Render slots back to text. PAD/BOS/EOS/MASK slots are skipped entirely."""
        id_l, ls_l, cs_l = _as_int_list(ids), _as_int_list(lead_space), _as_int_list(case)
        if not (len(id_l) == len(ls_l) == len(cs_l)):
            raise ValueError(f"length mismatch ids={len(id_l)} lead_space={len(ls_l)} case={len(cs_l)}")
        out: List[str] = []
        po = self.passthrough_offset
        for en, ls, cs in zip(id_l, ls_l, cs_l):
            if en < N_SPECIAL:
                if en != UNK_ID:
                    continue
                s = unk_text
            elif en < po:
                s = _render_piece(self.pieces[en - N_SPECIAL], cs)
            elif en < self.vocab_size:
                s = self.passthrough_chars[en - po]
            else:
                raise ValueError(f"EN id {en} out of range (V_en={self.vocab_size})")
            if ls:
                out.append(" ")
            out.append(s)
        return "".join(out)

    # ------------------------------------------------------------------- char-id contract
    def to_char_ids(self, text: str) -> List[int]:
        """External #098 char-id contract (CharTokenizer, no specials)."""
        return [int(x) for x in self.char_tok.encode(text, add_special_tokens=False)]

    def decode_to_char_ids(self, ids: IdSeq, lead_space: IdSeq, case: IdSeq) -> List[int]:
        return self.to_char_ids(self.decode(ids, lead_space, case))

    def resegment_char_ids(self, char_ids: IdSeq, strict: bool = True) -> CartridgeEncoding:
        """Convert #098 char-level ids (e.g. Right-Brain ``a_ids``) into cartridge slots."""
        return self.encode(self.char_tok.decode(_as_int_list(char_ids), skip_special_tokens=True), strict=strict)

    # ----------------------------------------------------------------------------- prior
    def prior_logprob(self, text: str, penalize_repeats: bool = True) -> float:
        if self.prior is None:
            raise RuntimeError("cartridge has no word prior")
        return self.prior.logprob(text, penalize_repeats)

    def prior_logprob_per_word(self, text: str, penalize_repeats: bool = True) -> float:
        if self.prior is None:
            raise RuntimeError("cartridge has no word prior")
        return self.prior.logprob_per_word(text, penalize_repeats)

    # ------------------------------------------------------------------------ descriptors
    def build_piece_descriptors(
        self,
        encode_fn: Callable[[List[str]], torch.Tensor],
        batch_size: int = 256,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Encode every BPE piece string (lowercase) with ``encode_fn`` -> ``(n_pieces, d)``.

        Row ``k`` corresponds to EN id ``N_SPECIAL + k`` (i.e. ``piece_ids[k]``).
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        outs: List[torch.Tensor] = []
        for s0 in range(0, self.n_pieces, batch_size):
            chunk = self.pieces[s0 : s0 + batch_size]
            v = encode_fn(list(chunk))
            if not isinstance(v, torch.Tensor) or v.dim() != 2 or v.size(0) != len(chunk):
                raise ValueError(f"encode_fn must return a (B, d) tensor for B={len(chunk)}")
            outs.append(v.detach().float().cpu())
        desc = torch.cat(outs, dim=0)
        return F.normalize(desc, p=2, dim=-1, eps=1e-6) if normalize else desc

    def build_p1_piece_descriptors(
        self,
        p1_ckpt: str = "checkpoints/p1_v3/charencoder_pt_v3_best",
        device: Optional[torch.device] = None,
        kind: str = "d5",
        batch_size: int = 512,
    ) -> torch.Tensor:
        """Wire ``build_piece_descriptors`` to the real frozen Phase-1 v3 encoder (lazy load)."""
        fn = make_p1_v3_encode_fn(p1_ckpt, device=device, kind=kind, char_tok=self.char_tok)
        return self.build_piece_descriptors(fn, batch_size=batch_size, normalize=True)

    # ------------------------------------------------------------------------------ build
    @staticmethod
    def select_passthrough(
        char_freq: collections.Counter,
        char_tok: CharTokenizer,
        max_passthrough: int = 1024,
        min_count: int = 1,
        extra_chars: Iterable[str] = (),
    ) -> Tuple[List[str], List[int]]:
        """Mandatory ASCII non-letters + extras, then observed single-id chars by frequency."""
        chars: List[str] = []
        counts: List[int] = []
        seen: set = set()

        def _ok(ch: str) -> bool:
            return (
                len(ch) == 1
                and not _is_ascii_letter(ch)
                and ch not in seen
                and len(char_tok.encode(ch, add_special_tokens=False)) == 1
            )

        for ch in list(_MANDATORY_PASSTHROUGH) + list(extra_chars):
            if _ok(ch):
                seen.add(ch)
                chars.append(ch)
                counts.append(int(char_freq.get(ch, 0)))
        observed = sorted(
            ((ch, c) for ch, c in char_freq.items() if c >= min_count and _ok(ch)),
            key=lambda kv: (-kv[1], ord(kv[0])),
        )
        for ch, c in observed[: max(0, int(max_passthrough))]:
            seen.add(ch)
            chars.append(ch)
            counts.append(int(c))
        return chars, counts

    @classmethod
    def build_from_stats(
        cls,
        word_freq: collections.Counter,
        stats: CartridgeStatsAccumulator,
        vocab_size: int = 16384,
        min_frequency: int = 2,
        max_passthrough: int = 1024,
        min_passthrough_count: int = 1,
        extra_passthrough_chars: Iterable[str] = (),
        max_prior_unigrams: int = 200_000,
        max_prior_bigrams: int = 200_000,
        prior_add_k: float = 0.1,
        prior_discount: float = 0.75,
        prior_repeat_penalty: float = 6.0,
        prior_loop_penalty: float = 3.0,
        char_tok: Optional[CharTokenizer] = None,
    ) -> "AlphaBPECartridge":
        ctok = char_tok or CharTokenizer()
        tok = train_alpha_bpe(word_freq, vocab_size, min_frequency=min_frequency)
        pt_chars, pt_counts = cls.select_passthrough(
            stats.char_freq, ctok, max_passthrough, min_passthrough_count, extra_passthrough_chars
        )
        prior = OmniWordPrior.from_stats(
            stats,
            max_prior_unigrams,
            max_prior_bigrams,
            add_k=prior_add_k,
            discount=prior_discount,
            repeat_penalty=prior_repeat_penalty,
            loop_penalty=prior_loop_penalty,
        )
        n_bpe_words = sum(1 for w in word_freq if w.isascii() and w.isalpha() and len(w) <= _MAX_BPE_TRAIN_WORD_LEN)
        n_obs_pt = sum(1 for ch in stats.char_freq if len(ctok.encode(ch, add_special_tokens=False)) == 1)
        build_stats = {
            "requested_vocab_size": int(vocab_size),
            "min_frequency": int(min_frequency),
            "n_unique_bpe_train_words": int(n_bpe_words),
            "n_train_beats": int(stats.n_beats),
            "n_train_word_tokens": int(stats.n_words),
            "n_observed_nonletter_chars": len(stats.char_freq),
            "n_observed_single_id_nonletter_chars": int(n_obs_pt),
            "max_passthrough": int(max_passthrough),
            "prior_unigrams": len(prior.words),
            "prior_bigrams": len(prior.big_counts),
            "prior_bigram_prunes": int(stats.n_bigram_prunes),
        }
        return cls(tok, pt_chars, pt_counts, prior=prior, char_tok=ctok, build_stats=build_stats)

    @classmethod
    def build(
        cls,
        word_freq: Optional[collections.Counter],
        train_beats: Iterable[str],
        vocab_size: int = 16384,
        **kwargs: Any,
    ) -> "AlphaBPECartridge":
        """Build from BPE word frequencies + one pass over EN train beats.

        ``word_freq`` should count lowercased case sub-runs (``iter_bpe_train_words``) over the
        EN train corpus; if ``None`` it is derived from ``train_beats``.
        """
        stats = CartridgeStatsAccumulator(kwargs.pop("bigram_prune_threshold", 5_000_000))
        derive = word_freq is None
        wf: collections.Counter = collections.Counter() if derive else word_freq
        for beat in train_beats:
            stats.add_beat(beat)
            if derive:
                wf.update(iter_bpe_train_words(beat))
        return cls.build_from_stats(wf, stats, vocab_size=vocab_size, **kwargs)

    # ------------------------------------------------------------------------- persistence
    def meta(self) -> Dict[str, Any]:
        return {
            "format_version": FORMAT_VERSION,
            "kind": "p15_alpha_bpe_en_cartridge",
            "special_tokens": list(SPECIAL_TOKENS),
            "special_ids": {t: i for i, t in enumerate(SPECIAL_TOKENS)},
            "special_char_ids": {SPECIAL_TOKENS[k]: v for k, v in self.special_char_ids.items()},
            "n_special": N_SPECIAL,
            "n_pieces": self.n_pieces,
            "piece_id_range": [N_SPECIAL, self.passthrough_offset],
            "passthrough_id_range": [self.passthrough_offset, self.vocab_size],
            "vocab_size_en": self.vocab_size,
            "passthrough": [
                {"en_id": self.passthrough_offset + i, "char": ch, "char_id": cid, "count": cnt}
                for i, (ch, cid, cnt) in enumerate(
                    zip(self.passthrough_chars, self.passthrough_char_ids, self.passthrough_counts)
                )
            ],
            "char_vocab_size": int(self.char_tok.vocab_size),
            "char_vocab_sha256": char_vocab_hash(self.char_tok),
            "conventions": {
                "case": {"0": "lower", "1": "Title", "2": "UPPER", "single_letter_upper": "Title"},
                "subrun_regex": _SUBRUN_RE.pattern,
                "lead_space": "last space of a space run followed by a non-space char is absorbed",
            },
            "build_stats": self.build_stats,
        }

    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        self.tokenizer.save(os.path.join(out_dir, TOKENIZER_FILE))
        with open(os.path.join(out_dir, META_FILE), "w", encoding="utf-8") as f:
            json.dump(self.meta(), f, ensure_ascii=False, indent=2)
        if self.prior is not None:
            torch.save(self.prior.state_dict(), os.path.join(out_dir, PRIOR_FILE))

    @classmethod
    def load(cls, in_dir: str, char_tok: Optional[CharTokenizer] = None) -> "AlphaBPECartridge":
        ctok = char_tok or CharTokenizer()
        with open(os.path.join(in_dir, META_FILE), "r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("format_version", -1)) != FORMAT_VERSION:
            raise ValueError(f"unsupported cartridge format_version {meta.get('format_version')}")
        h = char_vocab_hash(ctok)
        if meta.get("char_vocab_sha256") != h or int(meta.get("char_vocab_size", -1)) != int(ctok.vocab_size):
            raise CharVocabMismatchError(
                f"char vocab mismatch: cartridge sha={meta.get('char_vocab_sha256')} "
                f"size={meta.get('char_vocab_size')} vs runtime sha={h} size={ctok.vocab_size}"
            )
        tok = Tokenizer.from_file(os.path.join(in_dir, TOKENIZER_FILE))
        pt = meta["passthrough"]
        prior: Optional[OmniWordPrior] = None
        pp = os.path.join(in_dir, PRIOR_FILE)
        if os.path.isfile(pp):
            prior = OmniWordPrior.from_state_dict(torch.load(pp, map_location="cpu", weights_only=True))
        cart = cls(
            tok,
            [r["char"] for r in pt],
            [int(r.get("count", 0)) for r in pt],
            prior=prior,
            char_tok=ctok,
            build_stats=meta.get("build_stats", {}),
        )
        for r in pt:  # verify the saved id layout reproduces exactly
            if cart._char_to_en.get(r["char"]) != int(r["en_id"]) or cart.en_to_char_id[int(r["en_id"])] != int(r["char_id"]):
                raise CharVocabMismatchError(f"passthrough row mismatch for {r!r}")
        if cart.n_pieces != int(meta["n_pieces"]) or cart.vocab_size != int(meta["vocab_size_en"]):
            raise ValueError("cartridge id layout mismatch after load")
        return cart


# ---------------------------------------------------------------------------
# Evaluation helper (used by the CLI and tests)
# ---------------------------------------------------------------------------
def evaluate_beats(cart: AlphaBPECartridge, beats: Sequence[str]) -> Dict[str, Any]:
    """Coverage / atomicity / slot-count / round-trip metrics over EN beats."""
    slots: List[int] = []
    n_enc = 0
    n_rt = 0
    w_tot = 0
    w_atom = 0
    w_cov = 0
    piece_hist: collections.Counter = collections.Counter()
    for b in beats:
        enc = cart.encode(b, strict=False)
        slots.append(len(enc))
        if cart.is_encodable(b):
            n_enc += 1
            if cart.decode(enc.ids, enc.lead_space, enc.case) == b:
                n_rt += 1
        for m in _ALPHA_RUN_RE.finditer(b):
            np_ = sum(len(cart._encode_lower_word(s.lower())) for s in split_case_subruns(m.group(0)))
            w_tot += 1
            w_cov += 1  # a-z initial alphabet => every alphabetic word is piece-covered
            if np_ == 1:
                w_atom += 1
            piece_hist[str(min(np_, 4)) + ("+" if np_ >= 4 else "")] += 1
    s_sorted = sorted(slots)
    nb = max(1, len(beats))
    return {
        "n_beats": len(beats),
        "n_words": w_tot,
        "coverage_pct": round(100.0 * w_cov / max(1, w_tot), 2),
        "atomic_1piece_pct": round(100.0 * w_atom / max(1, w_tot), 2),
        "pieces_per_word_hist": dict(sorted(piece_hist.items())),
        "slots_mean": round(sum(slots) / nb, 2),
        "slots_p50": round(_quantile(s_sorted, 0.50), 1),
        "slots_p95": round(_quantile(s_sorted, 0.95), 1),
        "slots_p99": round(_quantile(s_sorted, 0.99), 1),
        "slots_max": int(s_sorted[-1]) if s_sorted else 0,
        "le12_pct": round(100.0 * sum(1 for s in slots if s <= 12) / nb, 2),
        "le16_pct": round(100.0 * sum(1 for s in slots if s <= 16) / nb, 2),
        "encodable_pct": round(100.0 * n_enc / nb, 2),
        "roundtrip_exact_pct_of_encodable": round(100.0 * n_rt / max(1, n_enc), 2),
    }
