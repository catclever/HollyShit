#!/usr/bin/env python3
"""Build the P1.5 English Alpha-BPE cartridge (#125) from omni EN data.

Input modes (exactly one):
  --omni_jsonl PATH   stream an omni jsonl file
  --stdin             stream omni jsonl lines from stdin (e.g. ``rclone cat ... | python ...``)
  --sample_json PATH  local sample produced by ``build_omni_freq.py`` (keys ``train_en_sample``,
                      ``val_omni_en``, ``val_50k_en``)

Held-out rule (identical to ``build_omni_freq.py`` so train / val never leak):
  EN target = ``target | target_text | output``; ctx = ``prompt | ctx_text | instruction``.
  Counting every non-empty line as ``n_read``, skip rows with ``len(tgt) < 12``,
  ``is_cjk_dominant(tgt)``, or ``tgt`` in the 50k val set (``--corpus_50k``, ``split == "val"``).
  The first ``--n_val`` (1500) surviving rows with ``n_read % --val_mod (53) == 0`` are the
  held-out ``val_omni_en``; everything else is train. Additionally (stricter than the original
  rule) a train row whose target exactly equals an already-collected val target is dropped.

Train targets are split into beats with
``split_into_bilingual_micro_chunks(tgt, char_tok, 10, 12, 28, 36)``. BPE word frequencies are
counted over lowercased case sub-runs of full train targets; passthrough chars and the word
prior are collected from train beats. Prints build stats + held-out eval and writes them into
``cartridge_meta.json``.

Example:
  .venv/bin/python training/build_p15_en_bpe_cartridge.py \
      --sample_json /path/omni_en_freq_and_val.json --vocab_size 16384 --out_dir /path/out
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Set, TextIO, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.p15_en_bpe_cartridge import (  # noqa: E402
    META_FILE,
    AlphaBPECartridge,
    CartridgeStatsAccumulator,
    evaluate_beats,
    iter_bpe_train_words,
)
from model.phase4_v43_utf8_utils import is_cjk_dominant, split_into_bilingual_micro_chunks  # noqa: E402
from training.core.char_tokenizer import CharTokenizer  # noqa: E402

BEAT_ARGS = (10, 12, 28, 36)


def load_50k_val(path: Optional[str]) -> Tuple[Set[str], List[Tuple[str, str]]]:
    """Return (exclusion set of 50k val targets, EN val (ctx, tgt) pairs)."""
    excl: Set[str] = set()
    val_en: List[Tuple[str, str]] = []
    if not path:
        return excl, val_en
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = str(r.get("target_text", "") or "").strip()
            if r.get("split") == "val":
                excl.add(t)
                if t and not is_cjk_dominant(t):
                    val_en.append((str(r.get("ctx_text", "") or ""), t))
    return excl, val_en


def split_beats(text: str, char_tok: CharTokenizer) -> List[str]:
    return split_into_bilingual_micro_chunks(text, char_tok, *BEAT_ARGS)


def stream_omni(
    lines: Iterable[str],
    char_tok: CharTokenizer,
    val_50k_exclude: Set[str],
    word_freq: collections.Counter,
    stats: CartridgeStatsAccumulator,
    n_val: int,
    val_mod: int,
    val_trunc: int,
    limit_rows: int,
    log_every: int = 200_000,
) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    t0 = time.perf_counter()
    val_omni: List[Tuple[str, str]] = []
    val_full: Set[str] = set()
    n_read = n_train = n_dup = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        n_read += 1
        if limit_rows and n_read > limit_rows:
            break
        if log_every and n_read % log_every == 0:
            print(
                f"[stream] rows={n_read} en_train={n_train} val={len(val_omni)} uniq_bpe_words={len(word_freq)} "
                f"beats={stats.n_beats} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        try:
            rec = json.loads(line)
        except Exception:
            continue
        tgt = str(rec.get("target", rec.get("target_text", rec.get("output", ""))) or "").strip()
        ctx = str(rec.get("prompt", rec.get("ctx_text", rec.get("instruction", ""))) or "").strip()
        if len(tgt) < 12 or is_cjk_dominant(tgt) or tgt in val_50k_exclude:
            continue
        if len(val_omni) < n_val and (n_read % val_mod == 0):
            val_omni.append((ctx[:400], tgt[:val_trunc] if val_trunc > 0 else tgt))
            val_full.add(tgt)
            continue
        if tgt in val_full:
            n_dup += 1
            continue
        n_train += 1
        word_freq.update(iter_bpe_train_words(tgt))
        for b in split_beats(tgt, char_tok):
            stats.add_beat(b)
    return val_omni, {"n_omni_rows_read": n_read, "n_omni_en_train": n_train, "n_train_dup_of_val_dropped": n_dup}


def from_sample(
    path: str,
    char_tok: CharTokenizer,
    word_freq: collections.Counter,
    stats: CartridgeStatsAccumulator,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], Dict[str, int]]:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    val_omni = [tuple(x) for x in d["val_omni_en"]]
    val_50k = [tuple(x) for x in d.get("val_50k_en", [])]
    excl = {t.strip() for _, t in val_omni} | {t.strip() for _, t in val_50k}
    n_train = n_dup = 0
    for _, tgt in d["train_en_sample"]:
        if tgt.strip() in excl:
            n_dup += 1
            continue
        n_train += 1
        word_freq.update(iter_bpe_train_words(tgt))
        for b in split_beats(tgt, char_tok):
            stats.add_beat(b)
    return val_omni, val_50k, {"n_sample_en_train": n_train, "n_train_dup_of_val_dropped": n_dup}  # type: ignore[return-value]


def fmt_eval(name: str, st: Dict[str, Any]) -> str:
    return (
        f"[EVAL {name}] beats={st['n_beats']} words={st['n_words']} | coverage={st['coverage_pct']}% "
        f"atomic_1piece={st['atomic_1piece_pct']}% hist={st['pieces_per_word_hist']} | "
        f"slots mean={st['slots_mean']} p50={st['slots_p50']} p95={st['slots_p95']} p99={st['slots_p99']} "
        f"max={st['slots_max']} | <=12: {st['le12_pct']}% <=16: {st['le16_pct']}% | "
        f"encodable={st['encodable_pct']}% roundtrip_exact={st['roundtrip_exact_pct_of_encodable']}% (of encodable)"
    )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--omni_jsonl", type=str, help="omni jsonl file to stream")
    src.add_argument("--stdin", action="store_true", help="stream omni jsonl lines from stdin")
    src.add_argument("--sample_json", type=str, help="local omni EN sample json (build_omni_freq.py output)")
    ap.add_argument("--corpus_50k", type=str, default=None, help="corpus_planb_50k.jsonl for val exclusion/eval")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--min_frequency", type=int, default=2)
    ap.add_argument("--max_passthrough", type=int, default=1024)
    ap.add_argument("--min_passthrough_count", type=int, default=1)
    ap.add_argument("--max_prior_unigrams", type=int, default=200_000)
    ap.add_argument("--max_prior_bigrams", type=int, default=200_000)
    ap.add_argument("--prior_add_k", type=float, default=0.1)
    ap.add_argument("--prior_discount", type=float, default=0.75)
    ap.add_argument("--bigram_prune_threshold", type=int, default=5_000_000)
    ap.add_argument("--n_val", type=int, default=1500)
    ap.add_argument("--val_mod", type=int, default=53)
    ap.add_argument("--val_trunc", type=int, default=240, help="truncate val targets like build_omni_freq (0=off)")
    ap.add_argument("--limit_rows", type=int, default=0, help="debug: stop after N omni rows (0=all)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    char_tok = CharTokenizer()
    word_freq: collections.Counter = collections.Counter()
    stats = CartridgeStatsAccumulator(args.bigram_prune_threshold)
    excl_50k, val_50k = load_50k_val(args.corpus_50k)

    if args.sample_json:
        val_omni, val_50k_s, src_stats = from_sample(args.sample_json, char_tok, word_freq, stats)
        if not val_50k:
            val_50k = val_50k_s
        src_name = f"sample_json:{args.sample_json}"
    else:
        fh: TextIO
        if args.stdin:
            fh = sys.stdin
            src_name = "stdin"
        else:
            fh = open(args.omni_jsonl, "r", encoding="utf-8")
            src_name = f"omni_jsonl:{args.omni_jsonl}"
        try:
            val_omni, src_stats = stream_omni(
                fh, char_tok, excl_50k, word_freq, stats, args.n_val, args.val_mod, args.val_trunc, args.limit_rows
            )
        finally:
            if not args.stdin:
                fh.close()
    t_collect = time.perf_counter() - t0
    print(
        f"[collect] source={src_name} {src_stats} uniq_bpe_words={len(word_freq)} train_beats={stats.n_beats} "
        f"val_omni_en={len(val_omni)} val_50k_en={len(val_50k)} ({t_collect:.1f}s)",
        flush=True,
    )

    t1 = time.perf_counter()
    cart = AlphaBPECartridge.build_from_stats(
        word_freq,
        stats,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_passthrough=args.max_passthrough,
        min_passthrough_count=args.min_passthrough_count,
        max_prior_unigrams=args.max_prior_unigrams,
        max_prior_bigrams=args.max_prior_bigrams,
        prior_add_k=args.prior_add_k,
        prior_discount=args.prior_discount,
        char_tok=char_tok,
    )
    t_build = time.perf_counter() - t1
    print(
        f"[build] requested_vocab={args.vocab_size} actual_hf_vocab={cart.tokenizer.get_vocab_size()} "
        f"n_pieces={cart.n_pieces} n_passthrough={len(cart.passthrough_chars)} V_en={cart.vocab_size} "
        f"prior_unigrams={len(cart.prior.words) if cart.prior else 0} "
        f"prior_bigrams={len(cart.prior.big_counts) if cart.prior else 0} ({t_build:.1f}s)",
        flush=True,
    )

    evals: Dict[str, Any] = {}
    val_omni_beats = [b for _, t in val_omni for b in split_beats(t, char_tok)]
    evals["val_omni_en"] = evaluate_beats(cart, val_omni_beats)
    print(fmt_eval("val_omni_en", evals["val_omni_en"]), flush=True)
    if val_50k:
        val_50k_beats = [b for _, t in val_50k for b in split_beats(t, char_tok)]
        evals["val_50k_en"] = evaluate_beats(cart, val_50k_beats)
        print(fmt_eval("val_50k_en", evals["val_50k_en"]), flush=True)

    nat, shuf, rep = "the cat sat on the mat", "mat the on sat cat the", "the the the the the the"
    if cart.prior is not None:
        print(
            f"[prior] per-word logp: natural={cart.prior_logprob_per_word(nat):.3f} "
            f"shuffled={cart.prior_logprob_per_word(shuf):.3f} repeated={cart.prior_logprob_per_word(rep):.3f}",
            flush=True,
        )

    cart.build_stats.update(
        {
            "source": src_name,
            "source_stats": src_stats,
            "n_val_omni_en_turns": len(val_omni),
            "n_val_50k_en_turns": len(val_50k),
            "actual_hf_vocab_size": int(cart.tokenizer.get_vocab_size()),
            "eval": evals,
            "collect_seconds": round(t_collect, 2),
            "build_seconds": round(t_build, 2),
            "beat_split_args": list(BEAT_ARGS),
            "held_out_rule": {"n_val": args.n_val, "val_mod": args.val_mod, "val_trunc": args.val_trunc},
        }
    )
    cart.save(args.out_dir)
    print(f"[DONE] saved cartridge to {args.out_dir} ({META_FILE}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
