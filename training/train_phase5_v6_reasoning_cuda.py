#!/usr/bin/env python3
"""Phase 5 v6 Pure-Linear 70M Reasoning Right-Brain Production Trainer (#111).

Trains `Phase5V6ReasoningPlanner` (`gated_deltanet_ptrgen` — 100% pure state-space
`GatedDeltaNet` with ZERO Transformer softmax self-attention + Pure-Scalar Pointer Gate
`pure_scalar_gate=True` + read-only `PromptCrossReadoutV6` + Principal-128 Geodesic Flow +
clause-intact `FrozenKnowledgePool`) coupled to frozen Phase 1 v3 (`HolographicCharEncoderV3CUDA`)
and frozen `#098` Phase 4 v4.3-1.6M (`SimplexFlowBrocaV43`):

  - Dual-source streaming/indexed training mix:
      * Base Grounded Corpus (`need_think=False`, default 72% mix): `omni_knowledge_corpus.jsonl`
        + 20% `corpus_planb_50k.jsonl` with strict exact + clause-level Val-1000 deduplication
        and `--base_zh_oversample` (default 1.5x) for balanced ~55:45 ZH:EN coverage.
      * Reasoning CoT Corpus (`need_think=True`, default 28% mix, graceful fallback to base-only
        if `--cot_jsonl` is omitted): `#110` bilingual `reasoning_cot_v6.jsonl` schema.
  - Every item provides BOTH clause-level `(prompt_beat_z_raw, prompt_beat_role, prompt_beat_mask)`
    AND `<=12t` micro-level `(prompt_micro_z_raw, prompt_micro_role, prompt_micro_mask)` plus a
    strict `#039` turn-start pure-prompt clause-intact `FrozenKnowledgePool` (ZERO assistant
    self-history tokens!).
  - Exact `#098` Left-Brain `g_mean / g_std` coordinate lock (`max_diff == 0.0`) + cached CPU
    `float64` QR-orthonormalized `Principal-128` subspace basis (`principal_basis_v6.pt`).
  - Throughput & Colab safety (`#064` + `#103`): hard `assert_colab_drive_mounted` check,
    length-sorted trailing-pad-trimmed valid-only BF16 online P1 v3 encoding, deterministic FIFO
    background `ThreadPoolExecutor` batch prefetching, atomic 500-step rolling resume
    (`resume_phase5_v6_reasoning.pt`), milestone `.safetensors` exports
    (`phase5_v6_reasoning_step_XXXXXX.safetensors`), and self-contained milestone evaluation
    (Bilingual `<think>` + `<answer>` Closed-Loop Showcase + Val-1000 Latent & Closed-Loop
    Scorecard + `#040` permutation invariance audit).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v43_utf8_utils import (
    split_into_bilingual_micro_chunks,
    split_into_micro_chunks_by_tokens,
)
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
    PureZGodWhitenerV5,
    SoftTurnSpokenSubspaceDeflatorV6,
    VALID_BACKBONE_MODES,
    _split_text_intact_clauses,
    build_clause_intact_knowledge_pool,
    export_phase5_v6_safetensors,
    load_frozen_simplex_broca_v43,
)
from training.phase4_v44_coarse_utils import PrincipalSubspaceBasis
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _fmt_f3,
    _fmt_pct,
    _move_state_to_cpu,
    _sync_if_cuda,
    char_bigram_f1,
    compute_context_entity_recall,
    encode_raw_char_ids,
    extract_shared_context_entities,
    get_amp_context,
    load_corpus_splits,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    pack_id_sequences,
    resolve_device,
    set_seed,
)
from training.infra.colab_drive_guard import assert_colab_drive_mounted

_TURN_PRIMARY_DELIMS = set("。！？!?\n；;")
_TURN_SECONDARY_DELIMS = set("，,：:、 ")
_TURN_CLOSING_CHARS = set("”\"’')）】]』》")
_FAST_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?\r\n；;]+")


CURATED_BILINGUAL_SHOWCASE_PROMPTS: List[Dict[str, Any]] = [
    {
        "tag": "zh_direct_qa",
        "lang": "zh",
        "expected_need_think": False,
        "prompt": "什么是哈希表？请简要说明它的平均查找时间复杂度。",
    },
    {
        "tag": "en_direct_qa",
        "lang": "en",
        "expected_need_think": False,
        "prompt": "What is the boiling point of water at standard atmospheric pressure?",
    },
    {
        "tag": "zh_logic_math",
        "lang": "zh",
        "expected_need_think": True,
        "prompt": "一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？",
    },
    {
        "tag": "zh_multihop_entity",
        "lang": "zh",
        "expected_need_think": True,
        "prompt": (
            "节点Orion连向网关Lyra；网关Lyra状态为降级；"
            "节点Draco连向缓存Vega；缓存Vega状态为正常。"
            "请问节点Orion最终处于何种状态？"
        ),
    },
    {
        "tag": "en_multihop_entity",
        "lang": "en",
        "expected_need_think": True,
        "prompt": (
            "Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix; "
            "Cache Helix status is throttled; Service Titan calls Cache Mira; "
            "Cache Mira status is healthy. What is the final status of Service Atlas?"
        ),
    },
    {
        "tag": "en_code_debug",
        "lang": "en",
        "expected_need_think": True,
        "prompt": (
            "In Python, nums = [1, 2, 3, 4]; res = [x * 2 for x in nums if x % 2 == 0]. "
            "What is sum(res) and why?"
        ),
    },
]


# ---------------------------------------------------------------------------
# 1. CLI Argument Parser & Atomic I/O / Schedule Helpers
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 5 v6 Pure-Linear 70M Reasoning Right-Brain Production Trainer (#111)"
    )
    p.add_argument("--p1_ckpt", type=str, required=True)
    p.add_argument("--p4_ckpt", type=str, required=True)
    p.add_argument("--omni_jsonl_path", type=str, default=None)
    p.add_argument("--val_corpus_path", type=str, default=None)
    p.add_argument("--cot_jsonl", type=str, default=None)
    p.add_argument("--cot_mix_ratio", type=float, default=0.28)
    p.add_argument("--mix_50k_prob", type=float, default=0.20)
    p.add_argument("--base_zh_oversample", type=float, default=1.5)

    # Model architecture (~68.6M params at production defaults)
    p.add_argument(
        "--backbone_mode",
        type=str,
        default="gated_deltanet_ptrgen",
        choices=list(VALID_BACKBONE_MODES),
    )
    p.add_argument(
        "--pure_scalar_gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable pure-scalar ptr_gate_head ([lvl_e, max_p, ent, sink, margin], zero entity vectors).",
    )
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--cond_dim", type=int, default=512)
    p.add_argument("--principal_rank", type=int, default=128)
    p.add_argument("--num_modes", type=int, default=4)
    p.add_argument("--num_macro_layers", type=int, default=4)
    p.add_argument("--num_micro_layers", type=int, default=4)
    p.add_argument("--num_flow_layers", type=int, default=4)
    p.add_argument("--train_ode_steps", type=int, default=4)
    p.add_argument("--deltanet_heads", type=int, default=8)
    p.add_argument("--deltanet_d_k", type=int, default=64)
    p.add_argument("--deltanet_d_v", type=int, default=64)
    p.add_argument("--deltanet_ffn_mult", type=float, default=2.5)
    p.add_argument("--d_ptr", type=int, default=256)
    p.add_argument("--d_sel", type=int, default=256)
    p.add_argument("--copy_snap_threshold", type=float, default=0.80)

    # Phase 5 v6.3 Route A Stage A2 opt-in upgrades (all default to legacy v6 behavior)
    p.add_argument(
        "--v63_preset",
        action="store_true",
        default=False,
        help="Activate full Phase 5 v6.3 A2 configuration (overrides only flags left at legacy defaults).",
    )
    p.add_argument(
        "--use_soft_gs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable differentiable Soft Gram-Schmidt macro progression (v6.3).",
    )
    p.add_argument("--soft_gs_alpha_max", type=float, default=0.58)
    p.add_argument("--soft_gs_alpha_init_logit", type=float, default=0.0)
    p.add_argument("--soft_gs_loss_weight", type=float, default=0.25)
    p.add_argument("--a_ids_min_floor_spans", type=int, default=0)
    p.add_argument(
        "--use_bilingual_chunker",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable bilingual semantic-density micro-chunker (ZH <=12t, EN <=36t whole-word).",
    )
    p.add_argument("--ans_copy_hi_thresh", type=float, default=0.80)
    p.add_argument("--ans_copy_lo_thresh", type=float, default=0.72)
    p.add_argument("--ans_copy_margin_thresh", type=float, default=None)
    p.add_argument(
        "--warm_start_v6_ckpt",
        type=str,
        default=None,
        help="Optional existing v6 .safetensors or resume_*.pt checkpoint to warm-start from at step 0.",
    )
    p.add_argument(
        "--eval_coarse_proj_k",
        type=int,
        default=None,
        help="Optional Route A coarse PCA projection rank during closed-loop eval (e.g. 128 under --v63_preset).",
    )
    p.add_argument(
        "--pca_basis_path",
        type=str,
        default=None,
        help="Optional standalone PrincipalSubspaceBasis .pt file (e.g. pca_basis_v44.pt) when --p4_ckpt lacks pca.* tensors.",
    )

    # Phase 4 v4.6 Cartridge Left Brain mount options (all opt-in; omitted => pure #098/v4.5 path)
    p.add_argument(
        "--v46_adapters_path",
        type=str,
        default=None,
        help="Optional Phase 4 v4.6 adapter .safetensors (lora.*, en.*, gate.*).",
    )
    p.add_argument(
        "--v46_cartridge_dir",
        type=str,
        default=None,
        help="Optional P1.5 AlphaBPECartridge directory for v4.6 EN cartridge decoding.",
    )
    p.add_argument(
        "--v46_zh_k128_mode",
        type=str,
        default="exact",
        choices=["exact", "coarse"],
        help="ZH routing at k=128 under v4.6: 'exact' (pure #098, default per #128/#130) or 'coarse' (coarse_lora).",
    )
    p.add_argument("--v46_lora_r", type=int, default=16)
    p.add_argument("--v46_lora_alpha", type=float, default=16.0)
    p.add_argument("--v46_prior_weight", type=float, default=0.1)

    # Optimization & BF16 schedule
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=1.5e-5)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--max_steps", "--steps", dest="max_steps", type=int, default=100000)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-enable BF16 autocast on CUDA Ampere/Ada GPUs.",
    )
    p.add_argument(
        "--auto_resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically resume from resume_phase5_v6_reasoning.pt if present in --out_dir.",
    )
    p.add_argument("--scheduled_cavity_rollout_prob", type=float, default=0.25)

    # Sequence & span packing budgets
    p.add_argument("--max_prompt_beats", type=int, default=16)
    p.add_argument("--max_prompt_micro_beats", type=int, default=32)
    p.add_argument("--max_think_beats", type=int, default=10)
    p.add_argument("--max_sentences", type=int, default=4)
    p.add_argument("--max_beats_per_sent", type=int, default=8)
    p.add_argument("--max_kb_spans", type=int, default=16)
    p.add_argument("--kb_span_tokens", type=int, default=28)
    p.add_argument("--target_chunk_tokens", type=int, default=10)
    p.add_argument("--max_chunk_tokens", type=int, default=12)
    p.add_argument("--max_sent_chars", type=int, default=88)
    p.add_argument("--max_ctx_len", type=int, default=96)
    p.add_argument("--max_active_len", type=int, default=192)

    # Calibration, checkpointing, and milestone evaluation
    p.add_argument("--principal_stats_samples", type=int, default=16384)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--eval_every", type=int, default=10000)
    p.add_argument("--milestone_steps", type=str, default="10000,25000,50000,75000,100000")
    p.add_argument("--eval_val_chains", type=int, default=256)
    p.add_argument("--eval_closed_loop_prompts", type=int, default=24)
    p.add_argument("--k_simplex_rerank", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="checkpoints/phase5_v6_reasoning_1p6m")
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--max_cot_rows", type=int, default=0)
    p.add_argument("--prefetch_workers", type=int, default=2)
    p.add_argument("--prefetch_batches", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


_V63_PRESET_SPECS: Tuple[Tuple[str, Any, Tuple[str, ...]], ...] = (
    ("use_soft_gs", True, ("--use_soft_gs", "--no-use_soft_gs")),
    ("a_ids_min_floor_spans", 2, ("--a_ids_min_floor_spans",)),
    ("use_bilingual_chunker", True, ("--use_bilingual_chunker", "--no-use_bilingual_chunker")),
    ("ans_copy_hi_thresh", 0.65, ("--ans_copy_hi_thresh",)),
    ("ans_copy_lo_thresh", 0.52, ("--ans_copy_lo_thresh",)),
    ("ans_copy_margin_thresh", 0.10, ("--ans_copy_margin_thresh",)),
    ("copy_snap_threshold", 0.55, ("--copy_snap_threshold",)),
    ("max_sent_chars", 120, ("--max_sent_chars",)),
    ("kb_span_tokens", 40, ("--kb_span_tokens",)),
    ("max_chunk_tokens", 36, ("--max_chunk_tokens",)),
    ("eval_coarse_proj_k", 128, ("--eval_coarse_proj_k",)),
)


def apply_v63_preset(
    args: argparse.Namespace,
    raw_argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    """Apply Phase 5 v6.3 A2 defaults when `--v63_preset` is set, respecting explicit CLI overrides."""
    if not bool(getattr(args, "v63_preset", False)):
        return args
    seen_flags: set[str] = set()
    if raw_argv is not None:
        for tok in raw_argv:
            if isinstance(tok, str) and tok.startswith("--"):
                seen_flags.add(tok.split("=", 1)[0])
    for attr_name, preset_val, cli_flags in _V63_PRESET_SPECS:
        if not any(fl in seen_flags for fl in cli_flags):
            setattr(args, attr_name, preset_val)
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments and apply `--v63_preset` overrides cleanly."""
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = build_arg_parser().parse_args(raw_argv)
    return apply_v63_preset(args, raw_argv=raw_argv)


def _warmup_cosine_lr(
    step_idx: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup `0 -> base_lr` over `warmup_steps`, then cosine decay `base_lr -> min_lr`."""
    t_steps = max(1, int(total_steps))
    w_steps = min(max(0, int(warmup_steps)), t_steps)
    if w_steps > 0 and step_idx < w_steps:
        return float(base_lr) * float(step_idx + 1) / float(w_steps)
    denom = max(1, t_steps - w_steps)
    prog = min(1.0, max(0.0, float(step_idx - w_steps) / float(denom)))
    return float(min_lr) + 0.5 * (float(base_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _has_native_bf16(device: torch.device) -> bool:
    """True only on Ampere+ (CC >= 8.0) with hardware BF16 Tensor Cores (avoids slow Turing emulation)."""
    if device.type != "cuda":
        return False
    if int(torch.cuda.get_device_capability(device)[0]) < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _get_train_amp_context(device: torch.device, use_bf16: bool):
    if not use_bf16:
        return nullcontext(), torch.float32
    if _has_native_bf16(device):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16), torch.bfloat16
    return nullcontext(), torch.float32


def _parse_milestone_steps(spec: str) -> set[int]:
    out: set[int] = set()
    for part in str(spec or "").split(","):
        s = part.strip()
        if s.isdigit() and int(s) > 0:
            out.add(int(s))
    return out


def _atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: str, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _hash_token_span(ids: Sequence[int]) -> int:
    mod = (1 << 61) - 1
    h = 1469598103934665603 % mod
    for tok in ids:
        h = ((h * 1099511628211) + int(tok) + 1) % mod
    return int(h)


def _is_zh_text(text: str) -> bool:
    if not text:
        return False
    cjk = 0
    non_space = 0
    for ch in text:
        if not ch.isspace():
            non_space += 1
            if "\u4e00" <= ch <= "\u9fff":
                cjk += 1
                if cjk >= 2:
                    return True
    return non_space > 0 and (float(cjk) / float(non_space)) >= 0.15


# ---------------------------------------------------------------------------
# 2. Lossless Hierarchical Decomposition & Dual-Source Grounded + CoT Sampler
# ---------------------------------------------------------------------------


def _split_long_target_into_turns(target: str, max_target_len: int = 88) -> List[str]:
    """Losslessly split a segment `> max_target_len` into sequential clauses in `[4, max_target_len]`."""
    txt = target or ""
    max_l = max(8, int(max_target_len))
    n = len(txt)
    if n < 4:
        return [txt] if txt.strip() else []
    if n <= max_l:
        return [txt]

    min_seg = max(4, min(12, max_l // 2))
    segs: List[str] = []
    pos = 0
    while pos < n:
        if n - pos <= max_l:
            segs.append(txt[pos:n])
            break
        end_max = pos + max_l
        split_end = 0
        for delims in (_TURN_PRIMARY_DELIMS, _TURN_SECONDARY_DELIMS):
            for i in range(end_max - 1, pos - 1, -1):
                if (i + 1 - pos) < min_seg:
                    break
                if txt[i] in delims:
                    end = i + 1
                    while end < end_max and txt[end] in _TURN_CLOSING_CHARS:
                        end += 1
                    split_end = end
                    break
            if split_end > 0:
                break
        if split_end == 0:
            split_end = end_max
        segs.append(txt[pos:split_end])
        pos = split_end

    if len(segs) >= 2 and len(segs[-1]) < 4:
        comb = segs[-2] + segs[-1]
        if len(comb) <= max_l:
            segs[-2] = comb
            segs.pop()
        else:
            mid = max(4, min(max_l, len(comb) - max(4, min(12, len(comb) // 2))))
            segs[-2] = comb[:mid]
            segs[-1] = comb[mid:]
    return segs


def _split_primary_sentences_preserving_text(text: str, max_sent_chars: int = 88) -> List[str]:
    """Split text on primary sentence delimiters while keeping closing quotes & indentation intact."""
    s = text or ""
    if not s.strip():
        return []
    n = len(s)
    raw_sents: List[str] = []
    start = 0
    i = 0
    while i < n:
        if s[i] in _TURN_PRIMARY_DELIMS:
            end = i + 1
            if s[i] != "\n":
                while end < n and s[end] in _TURN_CLOSING_CHARS:
                    end += 1
            seg = s[start:end]
            if seg.strip():
                raw_sents.append(seg)
            start = end
            i = end
        else:
            i += 1
    if start < n:
        tail = s[start:]
        if tail.strip():
            raw_sents.append(tail)
    if not raw_sents:
        return []

    merged: List[str] = []
    idx = 0
    while idx < len(raw_sents):
        seg = raw_sents[idx]
        if len(seg.strip()) < 4:
            if merged and (len(merged[-1]) + len(seg)) <= int(max_sent_chars):
                merged[-1] = merged[-1] + seg
                idx += 1
                continue
            if (idx + 1) < len(raw_sents) and (len(seg) + len(raw_sents[idx + 1])) <= int(
                max_sent_chars
            ):
                raw_sents[idx + 1] = seg + raw_sents[idx + 1]
                idx += 1
                continue
        merged.append(seg)
        idx += 1
    return merged


def _chunk_beats_for_training(
    text: str,
    tokenizer: Any,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
    use_bilingual_chunker: bool = False,
) -> List[str]:
    """Split text into micro-beats, preserving ZH 10/12 and EN 28/max_chunk_tokens under v6.3."""
    if use_bilingual_chunker:
        en_max = max(12, int(max_chunk_tokens))
        return split_into_bilingual_micro_chunks(
            text,
            tokenizer,
            target_zh_tokens=min(int(target_chunk_tokens), 10),
            max_zh_tokens=12,
            target_en_tokens=min(28, en_max),
            max_en_tokens=en_max,
        )
    return split_into_micro_chunks_by_tokens(
        text,
        tokenizer,
        target_chunk_tokens=int(target_chunk_tokens),
        max_chunk_tokens=int(max_chunk_tokens),
    )


def decompose_target_into_macro_and_beats(
    raw_tgt: str,
    tokenizer: Any,
    max_sent_chars: int = 88,
    max_beats_per_sent: int = 8,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
    use_bilingual_chunker: bool = False,
) -> List[Tuple[str, List[str]]]:
    """Losslessly decompose `raw_tgt` into `[(macro_sent, [beat_0, ...]), ...]`."""
    primary_sents = _split_primary_sentences_preserving_text(
        raw_tgt, max_sent_chars=max_sent_chars
    )
    if not primary_sents:
        return []

    max_c = max(8, int(max_sent_chars))
    m_cap = max(1, int(max_beats_per_sent))
    macro_candidates: List[str] = []
    for p_seg in primary_sents:
        if len(p_seg) > max_c:
            sub_turns = _split_long_target_into_turns(p_seg, max_target_len=max_c)
            macro_candidates.extend(sub_turns if sub_turns else [p_seg])
        else:
            macro_candidates.append(p_seg)

    out: List[Tuple[str, List[str]]] = []
    for m_seg in macro_candidates:
        if not m_seg or not m_seg.strip():
            continue
        cks = _chunk_beats_for_training(
            m_seg,
            tokenizer,
            target_chunk_tokens=int(target_chunk_tokens),
            max_chunk_tokens=int(max_chunk_tokens),
            use_bilingual_chunker=bool(use_bilingual_chunker),
        )
        cks = [ck for ck in cks if ck]
        if not cks:
            continue
        if len(cks) <= m_cap:
            out.append(("".join(cks), cks))
        else:
            for j in range(0, len(cks), m_cap):
                sub_cks = cks[j : j + m_cap]
                if sub_cks:
                    out.append(("".join(sub_cks), sub_cks))
    return out


def _build_pure_prompt_beats_and_micros(
    prompt_text: str,
    tokenizer: Any,
    explicit_beats: Optional[Sequence[str]] = None,
    explicit_roles: Optional[Sequence[int]] = None,
    max_prompt_beats: int = 16,
    max_prompt_micro_beats: int = 32,
    kb_span_tokens: int = 28,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
    unk_id: int = 0,
    use_bilingual_chunker: bool = False,
) -> Tuple[List[List[int]], List[int], List[List[int]], List[int], List[List[int]]]:
    """Build strictly turn-start pure-prompt clause beats, micro beats, and intact KB spans (#039).

    Returns `(prompt_beat_ids, prompt_beat_roles, prompt_micro_ids, prompt_micro_roles, kb_span_ids)`.
    """
    max_pb = max(1, int(max_prompt_beats))
    max_pm = max(1, int(max_prompt_micro_beats))
    l_clause = max(1, int(kb_span_tokens))
    l_mic = max(1, int(max_chunk_tokens))

    if explicit_beats:
        clause_txts = [str(b) for b in explicit_beats if str(b).strip()]
    else:
        clause_txts = _split_text_intact_clauses(
            prompt_text or " ",
            tokenizer,
            max_span_tokens=l_clause,
            use_bilingual_chunker=bool(use_bilingual_chunker),
        )
    if not clause_txts:
        clause_txts = [prompt_text.strip() if (prompt_text and prompt_text.strip()) else " "]

    if explicit_roles and len(explicit_roles) >= len(clause_txts):
        roles = [int(r) & 1 for r in explicit_roles[: len(clause_txts)]]
    elif explicit_roles:
        roles = [int(r) & 1 for r in explicit_roles]
        while len(roles) < len(clause_txts):
            roles.append(1 if len(roles) == len(clause_txts) - 1 else 0)
    else:
        roles = [1 if i == len(clause_txts) - 1 else 0 for i in range(len(clause_txts))]

    # Cap clause beats while preserving head facts + trailing query (#039 head+tail retention)
    if len(clause_txts) > max_pb:
        h_q = max(1, (max_pb * 7) // 12)
        t_q = max_pb - h_q
        clause_txts = clause_txts[:h_q] + (clause_txts[-t_q:] if t_q > 0 else [])
        roles = roles[:h_q] + (roles[-t_q:] if t_q > 0 else [])

    pb_ids: List[List[int]] = []
    pb_roles: List[int] = []
    pm_ids: List[List[int]] = []
    pm_roles: List[int] = []
    kb_ids: List[List[int]] = []

    for txt_c, rl_c in zip(clause_txts, roles):
        ids_c = [int(t) for t in tokenizer.encode(txt_c, add_special_tokens=False)[:l_clause]]
        if not ids_c:
            ids_c = [int(unk_id)]
        pb_ids.append(ids_c)
        pb_roles.append(int(rl_c))
        kb_ids.append(ids_c)

        sub_cks = _chunk_beats_for_training(
            txt_c,
            tokenizer,
            target_chunk_tokens=int(target_chunk_tokens),
            max_chunk_tokens=l_mic,
            use_bilingual_chunker=bool(use_bilingual_chunker),
        )
        sub_cks = [ck for ck in sub_cks if ck] or [txt_c[:l_mic] or " "]
        for ck in sub_cks:
            m_seq = [int(t) for t in tokenizer.encode(ck, add_special_tokens=False)[:l_mic]]
            pm_ids.append(m_seq if m_seq else [int(unk_id)])
            pm_roles.append(int(rl_c))

    if len(pm_ids) > max_pm:
        h_m = max(1, (max_pm * 7) // 12)
        t_m = max_pm - h_m
        pm_ids = pm_ids[:h_m] + (pm_ids[-t_m:] if t_m > 0 else [])
        pm_roles = pm_roles[:h_m] + (pm_roles[-t_m:] if t_m > 0 else [])

    return pb_ids, pb_roles, pm_ids, pm_roles, kb_ids


class DualSourceReasoningSamplerV6:
    """Dual-source Grounded (`need_think=False`) + Bilingual CoT (`need_think=True`) sampler.

    - Strictly deduplicates against Val-1000 at full-target and clause levels across omni, 50k,
      and CoT sources.
    - Supports `--base_zh_oversample` (zero extra RAM via ZH/EN index partitioning) so the
      combined base + CoT stream hits ~55:45 ZH:EN balance.
    - Enforces Graveyard `#039`: `prompt_beats`, `prompt_micro_beats`, and `kb_spans` are ALWAYS
      built strictly from turn-start `prompt_text`, NEVER from prior assistant turns or `<think>`.
    """

    def __init__(
        self,
        tokenizer: Any,
        omni_jsonl_path: Optional[str] = None,
        val_corpus_path: Optional[str] = None,
        cot_jsonl_path: Optional[str] = None,
        cot_mix_ratio: float = 0.28,
        mix_50k_prob: float = 0.20,
        base_zh_oversample: float = 1.5,
        max_prompt_beats: int = 16,
        max_prompt_micro_beats: int = 32,
        max_think_beats: int = 8,
        max_sentences: int = 4,
        max_beats_per_sent: int = 8,
        max_kb_spans: int = 16,
        kb_span_tokens: int = 28,
        target_chunk_tokens: int = 10,
        max_chunk_tokens: int = 12,
        max_sent_chars: int = 88,
        max_ctx_len: int = 96,
        max_active_len: int = 192,
        max_train_rows: int = 0,
        max_cot_rows: int = 0,
        seed: int = 42,
        use_bilingual_chunker: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        self.unk_id = int(getattr(tokenizer, "unk_token_id", 0))
        self.cot_mix_ratio = min(max(float(cot_mix_ratio), 0.0), 1.0)
        self.mix_50k_prob = min(max(float(mix_50k_prob), 0.0), 1.0)
        self.base_zh_oversample = max(0.0, float(base_zh_oversample))
        self.use_bilingual_chunker = bool(use_bilingual_chunker)

        self.max_prompt_beats = max(1, int(max_prompt_beats))
        self.max_prompt_micro_beats = max(1, int(max_prompt_micro_beats))
        self.max_think_beats = max(1, int(max_think_beats))
        self.max_sentences = max(1, int(max_sentences))
        self.max_beats_per_sent = max(1, int(max_beats_per_sent))
        self.max_kb_spans = max(1, int(max_kb_spans))
        self.kb_span_tokens = max(1, int(kb_span_tokens))
        self.target_chunk_tokens = max(1, int(target_chunk_tokens))
        self.max_chunk_tokens = max(1, int(max_chunk_tokens))
        self.max_sent_chars = max(8, int(max_sent_chars))
        self.max_ctx_len = max(8, int(max_ctx_len))
        self.max_active_len = max(16, int(max_active_len))
        self.max_sent_tokens = max(96, self.max_beats_per_sent * self.max_chunk_tokens)

        splits, self.val_corpus_source = load_corpus_splits(
            corpus_path=val_corpus_path,
            max_train_samples=50000,
            max_val_samples=1000,
            seed=int(seed),
        )
        self.val_recs: List[dict] = list(splits["val"])

        # Strict Val-1000 exclusion set (full target + clause + decomposed macro sentences)
        self.val_exclude: set[str] = set()
        for r in self.val_recs:
            t_raw = str(r.get("target_text", "") or "")
            t_st = t_raw.strip()
            if t_st:
                self.val_exclude.add(t_st)
            for cl in _FAST_CLAUSE_SPLIT_RE.split(t_raw):
                cl_st = cl.strip()
                if len(cl_st) >= 4:
                    self.val_exclude.add(cl_st)
            for seg in _split_long_target_into_turns(t_raw, self.max_sent_chars):
                seg_st = seg.strip()
                if len(seg_st) >= 4:
                    self.val_exclude.add(seg_st)
            for m_sent, _ in decompose_target_into_macro_and_beats(
                t_raw,
                self.tokenizer,
                max_sent_chars=self.max_sent_chars,
                max_beats_per_sent=self.max_beats_per_sent,
                target_chunk_tokens=self.target_chunk_tokens,
                max_chunk_tokens=self.max_chunk_tokens,
                use_bilingual_chunker=self.use_bilingual_chunker,
            ):
                ms_st = m_sent.strip()
                if len(ms_st) >= 4:
                    self.val_exclude.add(ms_st)

        # 1. Load Base Omni Grounded Corpus
        self.omni_pairs: List[Tuple[str, str]] = []
        self.omni_zh_idx: List[int] = []
        self.omni_en_idx: List[int] = []
        self.omni_jsonl_rows_read: int = 0
        self.dedup_removed_omni_jsonl: int = 0
        if omni_jsonl_path and os.path.isfile(omni_jsonl_path):
            with open(omni_jsonl_path, "r", encoding="utf-8") as jf:
                for raw_line in jf:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if int(max_train_rows) > 0 and self.omni_jsonl_rows_read >= int(max_train_rows):
                        break
                    self.omni_jsonl_rows_read += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    prompt = str(
                        rec.get("prompt", rec.get("ctx_text", rec.get("instruction", ""))) or ""
                    )
                    raw_tgt = str(
                        rec.get(
                            "target",
                            rec.get("target_text", rec.get("output", rec.get("response", ""))),
                        )
                        or ""
                    )
                    if len(raw_tgt.strip()) < 4:
                        continue
                    if self._has_val_leak(raw_tgt):
                        self.dedup_removed_omni_jsonl += 1
                        continue
                    idx_new = len(self.omni_pairs)
                    self.omni_pairs.append((prompt, raw_tgt))
                    if _is_zh_text(prompt) or _is_zh_text(raw_tgt):
                        self.omni_zh_idx.append(idx_new)
                    else:
                        self.omni_en_idx.append(idx_new)

        # 2. Load 50k Base Split + Intra-50k Chained Pairs
        self.train_50k_pairs: List[Tuple[str, str]] = []
        self.train_50k_zh_idx: List[int] = []
        self.train_50k_en_idx: List[int] = []
        self.train_50k_chained_pairs: List[Tuple[str, str]] = []
        self.dedup_removed_50k: int = 0
        by_dom_50k: Dict[str, List[Tuple[str, str]]] = {}

        train_50k_iter = splits["train"]
        if int(max_train_rows) > 0 and not self.omni_pairs:
            train_50k_iter = train_50k_iter[: int(max_train_rows)]

        for r in train_50k_iter:
            t_txt = str(r.get("target_text", "") or "")
            if len(t_txt.strip()) < 4:
                continue
            if self._has_val_leak(t_txt):
                self.dedup_removed_50k += 1
                continue
            c_txt = str(r.get("ctx_text", "") or "")
            dom = str(r.get("domain", "general") or "general").lower()
            idx_new = len(self.train_50k_pairs)
            self.train_50k_pairs.append((c_txt, t_txt))
            if _is_zh_text(c_txt) or _is_zh_text(t_txt):
                self.train_50k_zh_idx.append(idx_new)
            else:
                self.train_50k_en_idx.append(idx_new)
            by_dom_50k.setdefault(dom, []).append((c_txt, t_txt))

        chain_rng = random.Random(int(seed) + 205)
        for dom_key in sorted(by_dom_50k.keys()):
            dom_items = list(by_dom_50k[dom_key])
            if len(dom_items) < 2:
                continue
            idx = 0
            while idx + 1 < len(dom_items):
                span_n = 2 if (idx + 2 >= len(dom_items) or chain_rng.random() < 0.65) else 3
                group = dom_items[idx : idx + span_n]
                comb_prompt = "\n".join(c.strip() for c, _ in group if c.strip())
                comb_tgt = "\n".join(t.strip() for _, t in group if t.strip())
                if len(comb_tgt) >= 4 and not self._has_val_leak(comb_tgt):
                    self.train_50k_chained_pairs.append((comb_prompt, comb_tgt))
                idx += span_n

        # 3. Load Reasoning CoT Corpus (#110 schema; graceful base-only fallback if omitted)
        self.cot_records: List[Dict[str, Any]] = []
        self.cot_rows_read: int = 0
        self.dedup_removed_cot: int = 0
        self.cot_zh_count: int = 0
        self.cot_en_count: int = 0
        if cot_jsonl_path:
            if os.path.isfile(cot_jsonl_path):
                with open(cot_jsonl_path, "r", encoding="utf-8") as cf:
                    for raw_line in cf:
                        line = raw_line.strip()
                        if not line:
                            continue
                        if int(max_cot_rows) > 0 and self.cot_rows_read >= int(max_cot_rows):
                            break
                        self.cot_rows_read += 1
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        p_txt = str(rec.get("prompt_text", rec.get("prompt", "")) or "").strip()
                        ans_raw = rec.get("ans_sents")
                        if isinstance(ans_raw, list):
                            ans_sents = [str(s) for s in ans_raw if str(s).strip()]
                        elif isinstance(ans_raw, str) and ans_raw.strip():
                            ans_sents = [ans_raw.strip()]
                        else:
                            alt_ans = str(rec.get("ans_text", rec.get("answer", "")) or "").strip()
                            ans_sents = [alt_ans] if alt_ans else []
                        if not p_txt or not ans_sents:
                            continue
                        joined_ans = "".join(ans_sents)
                        if len(joined_ans.strip()) < 2:
                            continue
                        if self._has_val_leak(joined_ans):
                            self.dedup_removed_cot += 1
                            continue
                        raw_th = rec.get("think_beats") or []
                        think_beats = (
                            [str(b).strip() for b in raw_th if str(b).strip()]
                            if isinstance(raw_th, list)
                            else []
                        )
                        raw_pb = rec.get("prompt_beats") or []
                        p_beats = (
                            [str(b) for b in raw_pb if str(b).strip()]
                            if isinstance(raw_pb, list)
                            else []
                        )
                        raw_pr = rec.get("prompt_roles") or []
                        p_roles = (
                            [int(r) & 1 for r in raw_pr]
                            if isinstance(raw_pr, list)
                            else []
                        )
                        need_th = bool(rec.get("need_think", bool(think_beats))) and bool(think_beats)
                        lang = str(rec.get("lang", "") or "").lower().strip()
                        if not lang:
                            lang = "zh" if (_is_zh_text(p_txt) or _is_zh_text(joined_ans)) else "en"
                        if lang.startswith("zh"):
                            self.cot_zh_count += 1
                        else:
                            self.cot_en_count += 1
                        self.cot_records.append(
                            {
                                "prompt_text": p_txt,
                                "prompt_beats": p_beats,
                                "prompt_roles": p_roles,
                                "need_think": need_th,
                                "think_beats": think_beats,
                                "ans_sents": ans_sents,
                                "lang": lang,
                                "domain": str(rec.get("domain", "reasoning") or "reasoning"),
                                "source": str(rec.get("source", "cot") or "cot"),
                            }
                        )
            else:
                print(
                    f"[WARN] --cot_jsonl path {cot_jsonl_path!r} not found; falling back to base-only.",
                    flush=True,
                )

        self.dedup_removed: int = (
            self.dedup_removed_omni_jsonl + self.dedup_removed_50k + self.dedup_removed_cot
        )
        if not self.omni_pairs and not self.train_50k_pairs and not self.cot_records:
            raise ValueError(
                "DualSourceReasoningSamplerV6 has zero valid training items after filtering/deduplication."
            )

    def _has_val_leak(self, raw_tgt: str) -> bool:
        st = raw_tgt.strip()
        if st in self.val_exclude:
            return True
        for cl in _FAST_CLAUSE_SPLIT_RE.split(raw_tgt):
            cl_st = cl.strip()
            if len(cl_st) >= 4 and cl_st in self.val_exclude:
                return True
        return False

    def _draw_index_with_zh_oversample(
        self,
        zh_idx: List[int],
        en_idx: List[int],
        total_len: int,
        gen: random.Random,
    ) -> int:
        if zh_idx and en_idx and self.base_zh_oversample != 1.0:
            w_zh = float(len(zh_idx)) * self.base_zh_oversample
            p_zh = w_zh / max(w_zh + float(len(en_idx)), 1e-9)
            if gen.random() < p_zh:
                return zh_idx[gen.randrange(len(zh_idx))]
            return en_idx[gen.randrange(len(en_idx))]
        return gen.randrange(total_len)

    def _draw_base_pair(self, gen: random.Random) -> Tuple[str, str]:
        has_omni = len(self.omni_pairs) > 0
        has_50k = len(self.train_50k_pairs) > 0
        use_50k = (has_50k and not has_omni) or (
            has_50k and has_omni and gen.random() < self.mix_50k_prob
        )
        if use_50k:
            if self.train_50k_chained_pairs and gen.random() < 0.35:
                return self.train_50k_chained_pairs[gen.randrange(len(self.train_50k_chained_pairs))]
            idx = self._draw_index_with_zh_oversample(
                self.train_50k_zh_idx, self.train_50k_en_idx, len(self.train_50k_pairs), gen
            )
            return self.train_50k_pairs[idx]
        idx = self._draw_index_with_zh_oversample(
            self.omni_zh_idx, self.omni_en_idx, len(self.omni_pairs), gen
        )
        return self.omni_pairs[idx]

    def _prepare_base_item(self, gen: random.Random) -> Dict[str, Any]:
        s_max = self.max_sentences
        m_max = self.max_beats_per_sent
        l_ck = self.max_chunk_tokens

        prompt = ""
        raw_tgt = ""
        all_sents: List[Tuple[str, List[str]]] = []
        for _ in range(8):
            prompt, raw_tgt = self._draw_base_pair(gen)
            cand_sents = decompose_target_into_macro_and_beats(
                raw_tgt,
                self.tokenizer,
                max_sent_chars=self.max_sent_chars,
                max_beats_per_sent=m_max,
                target_chunk_tokens=self.target_chunk_tokens,
                max_chunk_tokens=l_ck,
                use_bilingual_chunker=self.use_bilingual_chunker,
            )
            if not cand_sents:
                continue
            if any(len(ms.strip()) >= 4 and ms.strip() in self.val_exclude for ms, _ in cand_sents):
                continue
            all_sents = cand_sents
            break

        if not all_sents:
            all_sents = [("。", ["。"])]

        n_s = len(all_sents)
        if n_s <= s_max:
            s_start = 0
            window = all_sents
            turn_ends = True
        else:
            if s_max >= 2 and gen.random() < 0.50:
                k_tail = gen.randint(2, s_max)
                s_start = n_s - k_tail
                window = all_sents[s_start:n_s]
                turn_ends = True
            else:
                max_early = max(0, n_s - s_max - 1)
                s_start = gen.randint(0, max_early)
                window = all_sents[s_start : s_start + s_max]
                turn_ends = False

        if s_start > 0:
            prior_txt = "".join(s_txt for s_txt, _ in all_sents[:s_start])
            ctx_text = f"{prompt}\n{prior_txt}".strip() if prompt else prior_txt.strip()
        else:
            ctx_text = prompt

        # #039 Strict Turn-Start Pure-Prompt Pool & Beats (ZERO assistant self-history!)
        pb_ids, pb_roles, pm_ids, pm_roles, kb_ids = _build_pure_prompt_beats_and_micros(
            prompt_text=prompt,
            tokenizer=self.tokenizer,
            explicit_beats=None,
            explicit_roles=None,
            max_prompt_beats=self.max_prompt_beats,
            max_prompt_micro_beats=self.max_prompt_micro_beats,
            kb_span_tokens=self.kb_span_tokens,
            target_chunk_tokens=self.target_chunk_tokens,
            max_chunk_tokens=self.max_chunk_tokens,
            unk_id=self.unk_id,
            use_bilingual_chunker=self.use_bilingual_chunker,
        )
        return {
            "source_kind": "base",
            "prompt_text": prompt,
            "ctx_text": ctx_text,
            "prompt_beat_ids": pb_ids,
            "prompt_beat_roles": pb_roles,
            "prompt_micro_ids": pm_ids,
            "prompt_micro_roles": pm_roles,
            "kb_span_ids": kb_ids[: self.max_kb_spans],
            "need_think": False,
            "think_beat_ids": [],
            "ans_window": window[:s_max],
            "turn_ends": bool(turn_ends),
        }

    def _prepare_cot_item(self, gen: random.Random) -> Dict[str, Any]:
        rec = self.cot_records[gen.randrange(len(self.cot_records))]
        prompt = rec["prompt_text"]
        pb_ids, pb_roles, pm_ids, pm_roles, kb_ids = _build_pure_prompt_beats_and_micros(
            prompt_text=prompt,
            tokenizer=self.tokenizer,
            explicit_beats=rec["prompt_beats"] or None,
            explicit_roles=rec["prompt_roles"] or None,
            max_prompt_beats=self.max_prompt_beats,
            max_prompt_micro_beats=self.max_prompt_micro_beats,
            kb_span_tokens=self.kb_span_tokens,
            target_chunk_tokens=self.target_chunk_tokens,
            max_chunk_tokens=self.max_chunk_tokens,
            unk_id=self.unk_id,
            use_bilingual_chunker=self.use_bilingual_chunker,
        )

        think_ids: List[List[int]] = []
        if rec["need_think"]:
            for tb in rec["think_beats"][: self.max_think_beats]:
                seq = [
                    int(t)
                    for t in self.tokenizer.encode(tb, add_special_tokens=False)[
                        : self.kb_span_tokens
                    ]
                ]
                if seq:
                    think_ids.append(seq)

        ans_window: List[Tuple[str, List[str]]] = []
        for s_txt in rec["ans_sents"]:
            dec = decompose_target_into_macro_and_beats(
                s_txt,
                self.tokenizer,
                max_sent_chars=self.max_sent_chars,
                max_beats_per_sent=self.max_beats_per_sent,
                target_chunk_tokens=self.target_chunk_tokens,
                max_chunk_tokens=self.max_chunk_tokens,
                use_bilingual_chunker=self.use_bilingual_chunker,
            )
            ans_window.extend(dec)
        if not ans_window:
            ans_window = [("。", ["。"])]

        turn_ends = len(ans_window) <= self.max_sentences
        return {
            "source_kind": "cot",
            "prompt_text": prompt,
            "ctx_text": prompt,
            "prompt_beat_ids": pb_ids,
            "prompt_beat_roles": pb_roles,
            "prompt_micro_ids": pm_ids,
            "prompt_micro_roles": pm_roles,
            "kb_span_ids": kb_ids[: self.max_kb_spans],
            "need_think": bool(rec["need_think"] and len(think_ids) > 0),
            "think_beat_ids": think_ids,
            "ans_window": ans_window[: self.max_sentences],
            "turn_ends": bool(turn_ends),
        }

    def sample_batch(
        self,
        batch_size: int,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        """Sample a mixed batch combining Base Grounded (`need_think=False`) and CoT (`need_think=True`)."""
        gen = rng if rng is not None else random.Random(42)
        bsz = max(1, int(batch_size))
        has_base = bool(self.omni_pairs or self.train_50k_pairs)
        has_cot = bool(self.cot_records)

        items: List[Dict[str, Any]] = []
        for _ in range(bsz):
            use_cot = (has_cot and not has_base) or (
                has_cot and has_base and (gen.random() < self.cot_mix_ratio)
            )
            if use_cot:
                items.append(self._prepare_cot_item(gen))
            else:
                items.append(self._prepare_base_item(gen))

        return self._collate_items(items)

    def _collate_items(self, items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        bsz = len(items)
        s_max = self.max_sentences
        m_max = self.max_beats_per_sent
        k_kb = self.max_kb_spans
        l_kb = self.kb_span_tokens
        l_ck = self.max_chunk_tokens
        l_sent_cap = self.max_sent_tokens

        p_max = max(max((len(it["prompt_beat_ids"]) for it in items), default=1), 1)
        pm_max = max(max((len(it["prompt_micro_ids"]) for it in items), default=1), 1)
        th_max = max((len(it["think_beat_ids"]) for it in items), default=0)

        ctx_ids = torch.full((bsz, self.max_ctx_len), self.pad_id, dtype=torch.long)
        prompt_beat_ids = torch.full((bsz, p_max, l_kb), self.pad_id, dtype=torch.long)
        prompt_beat_role = torch.zeros((bsz, p_max), dtype=torch.long)
        prompt_beat_mask = torch.zeros((bsz, p_max), dtype=torch.bool)

        prompt_micro_ids = torch.full((bsz, pm_max, l_ck), self.pad_id, dtype=torch.long)
        prompt_micro_role = torch.zeros((bsz, pm_max), dtype=torch.long)
        prompt_micro_mask = torch.zeros((bsz, pm_max), dtype=torch.bool)

        need_think_t = torch.zeros((bsz,), dtype=torch.float32)
        think_beat_ids = torch.full((bsz, th_max, l_kb), self.pad_id, dtype=torch.long)
        think_beat_valid = torch.zeros((bsz, th_max), dtype=torch.bool)

        ans_sent_ids = torch.full((bsz, s_max, l_sent_cap), self.pad_id, dtype=torch.long)
        ans_sent_valid = torch.zeros((bsz, s_max), dtype=torch.bool)
        ans_beat_ids = torch.full((bsz, s_max, m_max, l_ck), self.pad_id, dtype=torch.long)
        ans_beat_tok_mask = torch.zeros((bsz, s_max, m_max, l_ck), dtype=torch.bool)
        ans_beat_valid = torch.zeros((bsz, s_max, m_max), dtype=torch.bool)
        turn_ends_t = torch.ones((bsz,), dtype=torch.bool)

        kb_span_ids = torch.full((bsz, k_kb, l_kb), self.pad_id, dtype=torch.long)
        kb_span_tok_mask = torch.zeros((bsz, k_kb, l_kb), dtype=torch.bool)
        kb_span_valid = torch.zeros((bsz, k_kb), dtype=torch.bool)
        kb_hashes_rows: List[Tuple[int, ...]] = []
        source_kinds: List[str] = []

        for b, it in enumerate(items):
            source_kinds.append(str(it["source_kind"]))
            c_seq = encode_raw_char_ids(
                it["ctx_text"], self.tokenizer, max_len=self.max_ctx_len, from_tail=True
            )
            if not c_seq:
                c_seq = [self.unk_id]
            ctx_ids[b, : len(c_seq)] = torch.tensor(c_seq, dtype=torch.long)

            for pi, (seq_p, rl_p) in enumerate(zip(it["prompt_beat_ids"], it["prompt_beat_roles"])):
                ln = min(len(seq_p), l_kb)
                prompt_beat_ids[b, pi, :ln] = torch.tensor(seq_p[:ln], dtype=torch.long)
                prompt_beat_role[b, pi] = int(rl_p)
                prompt_beat_mask[b, pi] = True

            for mi, (seq_m, rl_m) in enumerate(
                zip(it["prompt_micro_ids"], it["prompt_micro_roles"])
            ):
                ln = min(len(seq_m), l_ck)
                prompt_micro_ids[b, mi, :ln] = torch.tensor(seq_m[:ln], dtype=torch.long)
                prompt_micro_role[b, mi] = int(rl_m)
                prompt_micro_mask[b, mi] = True

            need_think_t[b] = 1.0 if it["need_think"] else 0.0
            for ti, seq_th in enumerate(it["think_beat_ids"][:th_max]):
                ln = min(len(seq_th), l_kb)
                think_beat_ids[b, ti, :ln] = torch.tensor(seq_th[:ln], dtype=torch.long)
                think_beat_valid[b, ti] = True

            for si, (m_txt, b_list) in enumerate(it["ans_window"][:s_max]):
                s_seq = encode_raw_char_ids(
                    m_txt, self.tokenizer, max_len=l_sent_cap, from_tail=False
                )
                if not s_seq:
                    s_seq = [self.unk_id]
                ans_sent_ids[b, si, : len(s_seq)] = torch.tensor(s_seq, dtype=torch.long)
                ans_sent_valid[b, si] = True
                for ki, ck_txt in enumerate(b_list[:m_max]):
                    b_seq = encode_raw_char_ids(
                        ck_txt, self.tokenizer, max_len=l_ck, from_tail=False
                    )
                    if not b_seq:
                        b_seq = [self.unk_id]
                    ln_b = min(len(b_seq), l_ck)
                    ans_beat_ids[b, si, ki, :ln_b] = torch.tensor(b_seq[:ln_b], dtype=torch.long)
                    ans_beat_tok_mask[b, si, ki, :ln_b] = True
                    ans_beat_valid[b, si, ki] = True

            turn_ends_t[b] = bool(it["turn_ends"])

            row_h: List[int] = []
            kb_list = it["kb_span_ids"]
            for sp_i in range(k_kb):
                if sp_i < len(kb_list) and kb_list[sp_i]:
                    sp_seq = kb_list[sp_i][:l_kb]
                    ln_sp = len(sp_seq)
                    kb_span_ids[b, sp_i, :ln_sp] = torch.tensor(sp_seq, dtype=torch.long)
                    kb_span_tok_mask[b, sp_i, :ln_sp] = True
                    kb_span_valid[b, sp_i] = True
                    row_h.append(_hash_token_span(sp_seq))
                else:
                    row_h.append(_hash_token_span(()))
            kb_hashes_rows.append(tuple(row_h))

        return {
            "ctx_ids": ctx_ids,
            "prompt_beat_ids": prompt_beat_ids,
            "prompt_beat_role": prompt_beat_role,
            "prompt_beat_mask": prompt_beat_mask,
            "prompt_micro_ids": prompt_micro_ids,
            "prompt_micro_role": prompt_micro_role,
            "prompt_micro_mask": prompt_micro_mask,
            "need_think": need_think_t,
            "think_beat_ids": think_beat_ids,
            "think_beat_valid": think_beat_valid,
            "ans_sent_ids": ans_sent_ids,
            "ans_sent_valid": ans_sent_valid,
            "ans_beat_ids": ans_beat_ids,
            "ans_beat_tok_mask": ans_beat_tok_mask,
            "ans_beat_valid": ans_beat_valid,
            "turn_ends_at_last_sent": turn_ends_t,
            "kb_span_ids": kb_span_ids,
            "kb_span_tok_mask": kb_span_tok_mask,
            "kb_span_valid": kb_span_valid,
            "kb_span_hashes": tuple(kb_hashes_rows),
            "source_kinds": source_kinds,
        }


class BatchPrefetcher:
    """Deterministic FIFO background CPU prefetcher for `DualSourceReasoningSamplerV6` (#103)."""

    def __init__(
        self,
        sampler: DualSourceReasoningSamplerV6,
        batch_size: int,
        py_rng: random.Random,
        num_workers: int = 2,
        prefetch_batches: int = 4,
    ) -> None:
        self.sampler = sampler
        self.batch_size = max(1, int(batch_size))
        self.py_rng = py_rng
        self.num_workers = max(0, int(num_workers))
        self.prefetch_batches = max(1, int(prefetch_batches))
        self._closed = False
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=self.num_workers,
                thread_name_prefix="p5v6_prefetch",
            )
            if self.num_workers > 0
            else None
        )
        self._queue: deque[Tuple[Future, Any]] = deque()
        if self._executor is not None:
            for _ in range(self.prefetch_batches):
                self._enqueue_one()

    def _enqueue_one(self) -> None:
        if self._closed or self._executor is None:
            return
        child_seed = self.py_rng.getrandbits(64)
        snap_state = self.py_rng.getstate()
        child_rng = random.Random(child_seed)
        fut = self._executor.submit(
            self.sampler.sample_batch, self.batch_size, child_rng
        )
        self._queue.append((fut, snap_state))

    def next_batch(self) -> Tuple[Dict[str, Any], Any]:
        if self._closed:
            raise RuntimeError("Cannot call next_batch() on a closed BatchPrefetcher.")
        if self._executor is None:
            child_seed = self.py_rng.getrandbits(64)
            snap_state = self.py_rng.getstate()
            batch = self.sampler.sample_batch(self.batch_size, random.Random(child_seed))
            return batch, snap_state

        if not self._queue:
            self._enqueue_one()
        fut, snap_state = self._queue.popleft()
        self._enqueue_one()
        batch = fut.result()
        return batch, snap_state

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while self._queue:
            fut, _ = self._queue.popleft()
            fut.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> "BatchPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 3. Flattened Valid-Only BF16 Online P1 v3 Encoding & Whitener Lock (#098)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _encode_flat_ids_zgod(
    encoder: Any,
    flat_ids: torch.Tensor,
    pad_id: int,
    device: torch.device,
    chunk_size: int = 512,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Length-sorted, trailing-pad-trimmed online P1 v3 encoding (`#103` optimization)."""
    n = int(flat_ids.size(0))
    d_z = int(encoder.z_dim)
    if n == 0:
        return torch.zeros((0, d_z), device=device, dtype=torch.float32)

    # Bug Fix / PyTorch MPS Async `non_blocking=True` + `index_copy_` Silent Corruption (#131):
    # (1) Problem: On Apple Silicon MPS, `cpu_tensor.to(device="mps", non_blocking=True)` followed
    #     immediately by `index_copy_(0, idx, src)` (especially on `.view(-1, d_z)` of 3D/4D grids)
    #     races against the async H2D transfer and reads stale zero indices, leaving rows `1..N-1`
    #     all-zero (in `_encode_masked_grid`) or uninitialized `torch.empty` garbage (when `n > 32`).
    # (2) Resolution: Gate `non_blocking=(device.type == "cuda")` across `_encode_flat_ids_zgod`,
    #     `_encode_masked_grid`, and `encode_reasoning_batch`, allocate `torch.zeros`, and replace
    #     all `.index_copy_(0, idx, src)` calls with direct indexed assignment (`out_flat[idx] = src`).
    # (3) Caveat: NEVER use `non_blocking=True` unconditionally on non-CUDA backends, and never
    #     re-introduce `index_copy_` on flattened multi-dim views without verifying on real MPS.
    seq_cap = int(flat_ids.size(1))
    c_size = max(1, int(chunk_size))
    pad_val = int(pad_id)
    nb = device.type == "cuda"
    amp_ctx, _ = _get_train_amp_context(device, use_bf16=use_bf16)

    if seq_cap <= 1:
        out_z = torch.zeros((n, d_z), device=device, dtype=torch.float32)
        for st in range(0, n, c_size):
            ed = min(st + c_size, n)
            sub_ids = flat_ids[st:ed].to(device=device, dtype=torch.long, non_blocking=nb)
            sub_mask = (sub_ids != pad_val).float()
            with amp_ctx:
                z = encoder.encode_dual(sub_ids, attention_mask=sub_mask, return_hidden=False)[
                    "z_god"
                ]
            out_z[st:ed] = z.float()
        return out_z

    non_pad = flat_ids != pad_val
    col_idx = torch.arange(1, seq_cap + 1, device=flat_ids.device, dtype=torch.long).unsqueeze(0)
    row_eff_len = torch.where(non_pad, col_idx, torch.ones_like(col_idx)).max(dim=1).values
    row_eff_cpu = row_eff_len if row_eff_len.device.type == "cpu" else row_eff_len.cpu()

    if n > 32:
        order_cpu = torch.argsort(row_eff_cpu)
        sorted_lens_cpu = row_eff_cpu[order_cpu]
        order_src = order_cpu if flat_ids.device.type == "cpu" else order_cpu.to(flat_ids.device)
        work_ids = flat_ids[order_src]
    else:
        order_cpu = None
        sorted_lens_cpu = row_eff_cpu
        work_ids = flat_ids

    sorted_out = torch.zeros((n, d_z), device=device, dtype=torch.float32)
    for st in range(0, n, c_size):
        ed = min(st + c_size, n)
        if order_cpu is not None:
            max_col = max(1, int(sorted_lens_cpu[ed - 1].item()))
        else:
            max_col = max(1, int(sorted_lens_cpu[st:ed].max().item()))
        sub_ids = work_ids[st:ed, :max_col].to(
            device=device, dtype=torch.long, non_blocking=nb
        )
        sub_mask = (sub_ids != pad_val).float()
        with amp_ctx:
            z = encoder.encode_dual(sub_ids, attention_mask=sub_mask, return_hidden=False)["z_god"]
        sorted_out[st:ed] = z.float()

    if order_cpu is None:
        return sorted_out

    out_z = torch.zeros((n, d_z), device=device, dtype=torch.float32)
    order_dev = order_cpu if device.type == "cpu" else order_cpu.to(device=device, non_blocking=nb)
    out_z[order_dev] = sorted_out
    return out_z


@torch.no_grad()
def _encode_masked_grid(
    encoder: Any,
    ids_cpu: torch.Tensor,
    valid_cpu: torch.Tensor,
    pad_id: int,
    device: torch.device,
    use_bf16: bool = True,
) -> torch.Tensor:
    d_z = int(encoder.z_dim)
    nb = device.type == "cuda"
    grid_shape = tuple(valid_cpu.shape)
    out = torch.zeros((*grid_shape, d_z), device=device, dtype=torch.float32)
    if valid_cpu.numel() == 0 or not bool(valid_cpu.any()):
        return out
    flat_valid_ids = ids_cpu[valid_cpu]
    flat_z = _encode_flat_ids_zgod(encoder, flat_valid_ids, pad_id, device, use_bf16=use_bf16)
    flat_idx = (
        torch.nonzero(valid_cpu.reshape(-1), as_tuple=False)
        .reshape(-1)
        .to(device=device, non_blocking=nb)
    )
    out_flat = out.reshape(-1, d_z)
    out_flat[flat_idx] = flat_z
    return out


@torch.no_grad()
def encode_reasoning_batch(
    encoder: Any,
    whitener: PureZGodWhitenerV5,
    batch: Dict[str, Any],
    pad_id: int,
    device: torch.device,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Encode ONLY valid prompt/micro/think/answer/KB entries via frozen P1 v3 (BF16 on CUDA)."""
    d_z = int(encoder.z_dim)
    nb = device.type == "cuda"
    pb_mask_cpu = batch["prompt_beat_mask"].bool()
    pm_mask_cpu = batch["prompt_micro_mask"].bool()
    th_val_cpu = batch["think_beat_valid"].bool()
    s_val_cpu = batch["ans_sent_valid"].bool()
    b_val_cpu = batch["ans_beat_valid"].bool() & s_val_cpu.unsqueeze(-1)
    kb_val_cpu = batch["kb_span_valid"].bool()

    bsz = int(pb_mask_cpu.size(0))
    k_span = int(kb_val_cpu.size(1))

    ctx_z_raw = _encode_flat_ids_zgod(
        encoder, batch["ctx_ids"], pad_id, device, use_bf16=use_bf16
    )
    prompt_beat_z_raw = _encode_masked_grid(
        encoder, batch["prompt_beat_ids"], pb_mask_cpu, pad_id, device, use_bf16=use_bf16
    )
    prompt_micro_z_raw = _encode_masked_grid(
        encoder, batch["prompt_micro_ids"], pm_mask_cpu, pad_id, device, use_bf16=use_bf16
    )
    think_beat_z_raw = _encode_masked_grid(
        encoder, batch["think_beat_ids"], th_val_cpu, pad_id, device, use_bf16=use_bf16
    )
    ans_sent_macro_z_raw = _encode_masked_grid(
        encoder, batch["ans_sent_ids"], s_val_cpu, pad_id, device, use_bf16=use_bf16
    )
    ans_beat_z_raw = _encode_masked_grid(
        encoder, batch["ans_beat_ids"], b_val_cpu, pad_id, device, use_bf16=use_bf16
    )

    kb_span_z_wht = torch.zeros((bsz, k_span, d_z), device=device, dtype=torch.float32)
    if bool(kb_val_cpu.any()):
        kb_raw_flat = _encode_flat_ids_zgod(
            encoder, batch["kb_span_ids"][kb_val_cpu], pad_id, device, use_bf16=use_bf16
        )
        kb_flat_idx = (
            torch.nonzero(kb_val_cpu.reshape(-1), as_tuple=False)
            .reshape(-1)
            .to(device=device, non_blocking=nb)
        )
        kb_flat = kb_span_z_wht.reshape(-1, d_z)
        kb_flat[kb_flat_idx] = whitener.whiten(kb_raw_flat)

    kb_valid = kb_val_cpu.to(device=device, non_blocking=nb)
    kb_span_ids_dev = batch["kb_span_ids"].to(device=device, dtype=torch.long, non_blocking=nb)
    kb_span_mask_dev = batch["kb_span_tok_mask"].to(
        device=device, dtype=torch.bool, non_blocking=nb
    )
    kb_hashes = batch.get("kb_span_hashes")
    if kb_hashes is None:
        pool = FrozenKnowledgePool.from_preencoded(
            span_z_wht=kb_span_z_wht,
            span_valid=kb_valid,
            span_tokens=torch.zeros((bsz, k_span, 1, 1), device=device, dtype=torch.float32),
            span_ids=kb_span_ids_dev,
            span_tok_mask=kb_span_mask_dev,
            source_tag="turn_start_frozen",
        )
    else:
        pool = FrozenKnowledgePool(
            span_z_wht=kb_span_z_wht.detach(),
            span_valid=kb_valid.detach(),
            span_tokens=torch.zeros((bsz, k_span, 1, 1), device=device, dtype=torch.float32),
            span_ids=kb_span_ids_dev.detach(),
            span_tok_mask=kb_span_mask_dev.detach(),
            span_content_hashes=kb_hashes,
            source_tag="turn_start_frozen",
        )

    return {
        "ctx_z_raw": ctx_z_raw,
        "prompt_beat_z_raw": prompt_beat_z_raw,
        "prompt_beat_role": batch["prompt_beat_role"].to(
            device=device, dtype=torch.long, non_blocking=nb
        ),
        "prompt_beat_mask": pb_mask_cpu.to(device=device, non_blocking=nb),
        "prompt_micro_z_raw": prompt_micro_z_raw,
        "prompt_micro_role": batch["prompt_micro_role"].to(
            device=device, dtype=torch.long, non_blocking=nb
        ),
        "prompt_micro_mask": pm_mask_cpu.to(device=device, non_blocking=nb),
        "need_think": batch["need_think"].to(device=device, dtype=torch.float32, non_blocking=nb),
        "think_beat_z_raw": think_beat_z_raw,
        "think_beat_valid": th_val_cpu.to(device=device, non_blocking=nb),
        "ans_sent_macro_z_raw": ans_sent_macro_z_raw,
        "ans_sent_valid": s_val_cpu.to(device=device, non_blocking=nb),
        "ans_beat_z_raw": ans_beat_z_raw,
        "ans_beat_valid": b_val_cpu.to(device=device, non_blocking=nb),
        "ans_beat_target_ids": batch["ans_beat_ids"].to(
            device=device, dtype=torch.long, non_blocking=nb
        ),
        "ans_beat_target_mask": batch["ans_beat_tok_mask"].to(
            device=device, dtype=torch.bool, non_blocking=nb
        ),
        "turn_ends_at_last_sent": batch["turn_ends_at_last_sent"].to(
            device=device, dtype=torch.bool, non_blocking=nb
        ),
        "knowledge_pool": pool,
    }


@torch.no_grad()
def calibrate_or_load_whitener_v6(
    whitener: PureZGodWhitenerV5,
    left_bundle: Dict[str, Any],
    sampler: DualSourceReasoningSamplerV6,
    encoder: Any,
    pad_id: int,
    out_dir: str,
    principal_stats_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Lock `whitener.g_mean/g_std` bit-exactly to frozen `#098` Left Brain & fit/cache `Principal-128`."""
    os.makedirs(out_dir, exist_ok=True)
    d_z = int(whitener.d_z)
    rank = int(whitener.principal_rank)
    target_dev = whitener.g_mean.device

    left_g_mean = left_bundle["stats"]["g_mean"].detach().to(dtype=torch.float32).reshape(d_z)
    left_g_std = left_bundle["stats"]["g_std"].detach().to(dtype=torch.float32).reshape(d_z)

    basis_path = os.path.join(out_dir, "principal_basis_v6.pt")
    if os.path.isfile(basis_path):
        cached = torch.load(basis_path, map_location="cpu", weights_only=False)
        c_basis = cached.get("principal_basis")
        if isinstance(c_basis, torch.Tensor) and tuple(c_basis.shape) == (d_z, rank):
            whitener.principal_basis.copy_(c_basis.to(device=target_dev, dtype=torch.float32))
            if "principal_singular_vals" in cached:
                whitener.principal_singular_vals.copy_(
                    cached["principal_singular_vals"].to(device=target_dev, dtype=torch.float32)
                )
            evr = float(cached.get("explained_var_ratio", 1.0))
            pr = float(cached.get("participation_ratio", float(rank)))
            whitener.explained_var_ratio.fill_(evr)
            whitener.participation_ratio.fill_(pr)
            whitener.g_mean.copy_(left_g_mean.to(device=target_dev, dtype=torch.float32))
            whitener.g_std.copy_(left_g_std.to(device=target_dev, dtype=torch.float32))
            q64_chk = whitener.principal_basis.detach().to(device="cpu", dtype=torch.float64)
            ortho_err = float(
                (q64_chk.T @ q64_chk - torch.eye(rank, dtype=torch.float64)).abs().max().item()
            )
            return {
                "explained_var_ratio": evr,
                "participation_ratio": pr,
                "ortho_max_err": ortho_err,
                "loaded_from_cache": 1.0,
            }

    total = max(4, int(principal_stats_samples))
    n_beats_goal = total // 2
    n_sents_goal = total - n_beats_goal
    bs_draw = max(4, min(int(batch_size), 64))
    cal_rng = random.Random(int(seed) + 6101)

    beat_vecs: List[torch.Tensor] = []
    sent_vecs: List[torch.Tensor] = []
    n_beats_got = 0
    n_sents_got = 0

    while n_beats_got < n_beats_goal or n_sents_got < n_sents_goal:
        raw_b = sampler.sample_batch(bs_draw, cal_rng)
        if n_beats_got < n_beats_goal:
            bv_mask = raw_b["ans_beat_valid"].bool() & raw_b["ans_sent_valid"].bool().unsqueeze(-1)
            if bool(bv_mask.any()):
                v_bids = raw_b["ans_beat_ids"][bv_mask][: max(1, n_beats_goal - n_beats_got)]
                zb = _encode_flat_ids_zgod(
                    encoder, v_bids, pad_id, device, use_bf16=use_bf16
                ).cpu()
                beat_vecs.append(zb)
                n_beats_got += int(zb.size(0))
        if n_sents_got < n_sents_goal:
            sv_mask = raw_b["ans_sent_valid"].bool()
            if bool(sv_mask.any()):
                v_sids = raw_b["ans_sent_ids"][sv_mask][: max(1, n_sents_goal - n_sents_got)]
                zs = _encode_flat_ids_zgod(
                    encoder, v_sids, pad_id, device, use_bf16=use_bf16
                ).cpu()
                sent_vecs.append(zs)
                n_sents_got += int(zs.size(0))
            if n_sents_got < n_sents_goal and bool(raw_b["think_beat_valid"].any()):
                v_th = raw_b["think_beat_ids"][raw_b["think_beat_valid"]][
                    : max(1, n_sents_goal - n_sents_got)
                ]
                zt = _encode_flat_ids_zgod(
                    encoder, v_th, pad_id, device, use_bf16=use_bf16
                ).cpu()
                sent_vecs.append(zt)
                n_sents_got += int(zt.size(0))

    z_all = torch.cat(beat_vecs + sent_vecs, dim=0)[:total]
    z64 = z_all.to(device="cpu", dtype=torch.float64)
    mean64 = left_g_mean.to(device="cpu", dtype=torch.float64)
    std64 = left_g_std.to(device="cpu", dtype=torch.float64).clamp(min=1e-5)
    z_wht64 = (z64 - mean64.unsqueeze(0)) / std64.unsqueeze(0)

    n_samples = max(1, int(z_wht64.size(0)))
    try:
        cov64 = (z_wht64.T @ z_wht64) / float(n_samples)
        eigvals, eigvecs = torch.linalg.eigh(cov64)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp(min=0.0)
        v_top = eigvecs[:, order[:rank]]
    except RuntimeError:
        _, s_vals, v_h = torch.linalg.svd(z_wht64, full_matrices=False)
        eigvals = (s_vals.pow(2) / float(n_samples)).clamp(min=0.0)
        v_top = v_h[:rank, :].T
        if v_top.size(1) < rank:
            pad_cols = torch.eye(d_z, dtype=torch.float64)[:, : rank - v_top.size(1)]
            v_top = torch.cat([v_top, pad_cols], dim=1)

    q64, r64 = torch.linalg.qr(v_top, mode="reduced")
    diag_sign = torch.sign(torch.diagonal(r64))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q64 = q64 * diag_sign.unsqueeze(0)

    total_var = float(eigvals.sum().clamp(min=1e-12).item())
    top_var = float(eigvals[:rank].sum().item())
    evr = top_var / total_var
    pr = float((eigvals.sum().pow(2) / eigvals.pow(2).sum().clamp(min=1e-12)).item())
    top_svals = torch.zeros(rank, dtype=torch.float64)
    n_ev = min(rank, int(eigvals.numel()))
    top_svals[:n_ev] = eigvals[:n_ev].sqrt()

    whitener.principal_basis.copy_(q64.contiguous().to(device=target_dev, dtype=torch.float32))
    whitener.principal_singular_vals.copy_(
        top_svals.clamp(min=1e-4).to(device=target_dev, dtype=torch.float32)
    )
    whitener.explained_var_ratio.fill_(float(evr))
    whitener.participation_ratio.fill_(float(pr))

    # Bit-exact lock to frozen #098 Left-Brain whitening coordinates (max_diff == 0.0)
    whitener.g_mean.copy_(left_g_mean.to(device=target_dev, dtype=torch.float32))
    whitener.g_std.copy_(left_g_std.to(device=target_dev, dtype=torch.float32))

    ortho_err = float(
        (q64.T @ q64 - torch.eye(rank, dtype=torch.float64)).abs().max().item()
    )
    tmp_basis = f"{basis_path}.tmp"
    torch.save(
        {
            "principal_basis": whitener.principal_basis.detach().cpu(),
            "principal_singular_vals": whitener.principal_singular_vals.detach().cpu(),
            "explained_var_ratio": float(evr),
            "participation_ratio": float(pr),
            "ortho_max_err": float(ortho_err),
            "principal_stats_samples": int(z_all.size(0)),
            "seed": int(seed),
        },
        tmp_basis,
    )
    os.replace(tmp_basis, basis_path)

    return {
        "explained_var_ratio": float(evr),
        "participation_ratio": float(pr),
        "ortho_max_err": float(ortho_err),
        "loaded_from_cache": 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Deterministic Val-1000 & Bilingual Closed-Loop Milestone Evaluation
# ---------------------------------------------------------------------------


def _build_val_eval_batch_v6(
    val_recs: List[dict],
    sampler: DualSourceReasoningSamplerV6,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Construct unseen Val-1000 hierarchical chains strictly from `val_recs`."""
    rng = random.Random(int(args.seed) + 9201)
    s_max = max(1, int(args.max_sentences))
    m_max = max(1, int(args.max_beats_per_sent))
    l_ck = max(1, int(args.max_chunk_tokens))

    if not val_recs:
        val_recs = [
            {"ctx_text": "prompt", "target_text": "默认验证句子。", "domain": "qa", "doc_id": "v0"}
        ]

    n_goal = min(int(args.eval_val_chains), max(len(val_recs), 1))
    by_dom: Dict[str, List[dict]] = {"qa": [], "dialogue": [], "code": [], "other": []}
    for r in val_recs:
        d = str(r.get("domain", "other") or "other").lower()
        by_dom[d if d in by_dom else "other"].append(r)
    for d in by_dom:
        rng.shuffle(by_dom[d])

    active_doms = [d for d in ("qa", "dialogue", "code", "other") if by_dom[d]]
    dom_ptrs = {d: 0 for d in active_doms}

    def _next_val(d: str) -> dict:
        lst = by_dom[d]
        rec = lst[dom_ptrs[d] % len(lst)]
        dom_ptrs[d] += 1
        return rec

    items: List[Dict[str, Any]] = []
    attempt = 0
    while len(items) < n_goal and attempt < n_goal * 4:
        d = active_doms[attempt % len(active_doms)]
        attempt += 1
        r1 = _next_val(d)
        p1 = str(r1.get("ctx_text", "") or "").strip() or " "
        t1 = str(r1.get("target_text", "") or "")
        sents1 = decompose_target_into_macro_and_beats(
            t1,
            sampler.tokenizer,
            max_sent_chars=args.max_sent_chars,
            max_beats_per_sent=m_max,
            target_chunk_tokens=args.target_chunk_tokens,
            max_chunk_tokens=l_ck,
            use_bilingual_chunker=sampler.use_bilingual_chunker,
        )
        if not sents1:
            continue
        pb_ids, pb_roles, pm_ids, pm_roles, kb_ids = _build_pure_prompt_beats_and_micros(
            prompt_text=p1,
            tokenizer=sampler.tokenizer,
            max_prompt_beats=sampler.max_prompt_beats,
            max_prompt_micro_beats=sampler.max_prompt_micro_beats,
            kb_span_tokens=sampler.kb_span_tokens,
            target_chunk_tokens=sampler.target_chunk_tokens,
            max_chunk_tokens=sampler.max_chunk_tokens,
            unk_id=sampler.unk_id,
            use_bilingual_chunker=sampler.use_bilingual_chunker,
        )
        items.append(
            {
                "source_kind": "val",
                "prompt_text": p1,
                "ctx_text": p1,
                "prompt_beat_ids": pb_ids,
                "prompt_beat_roles": pb_roles,
                "prompt_micro_ids": pm_ids,
                "prompt_micro_roles": pm_roles,
                "kb_span_ids": kb_ids[: sampler.max_kb_spans],
                "need_think": False,
                "think_beat_ids": [],
                "ans_window": sents1[:s_max],
                "turn_ends": len(sents1) <= s_max,
            }
        )

    if not items:
        pb_ids, pb_roles, pm_ids, pm_roles, kb_ids = _build_pure_prompt_beats_and_micros(
            prompt_text="prompt", tokenizer=sampler.tokenizer, unk_id=sampler.unk_id
        )
        items = [
            {
                "source_kind": "val",
                "prompt_text": "prompt",
                "ctx_text": "prompt",
                "prompt_beat_ids": pb_ids,
                "prompt_beat_roles": pb_roles,
                "prompt_micro_ids": pm_ids,
                "prompt_micro_roles": pm_roles,
                "kb_span_ids": kb_ids[: sampler.max_kb_spans],
                "need_think": False,
                "think_beat_ids": [],
                "ans_window": [("默认验证句子。", ["默认验证句子。"])],
                "turn_ends": True,
            }
        ]
    return sampler._collate_items(items)


def _select_stratified_val_closed_loop_prompts(
    val_recs: List[dict],
    tokenizer: Any,
    n_prompts: int = 24,
    use_bilingual_chunker: bool = False,
    max_chunk_tokens: int = 12,
) -> List[Dict[str, Any]]:
    """Select unseen Val-1000 prompts stratified across QA, Dialogue, and Code."""
    if not val_recs:
        return [
            {
                "doc_id": "v0",
                "domain": "qa",
                "ctx_text": "prompt",
                "target_text": "默认验证句子。",
                "ref_beats": 1,
            }
        ]
    n_goal = min(max(1, int(n_prompts)), len(val_recs))
    q_base = n_goal // 3
    quotas = {
        "qa": q_base + (1 if (n_goal % 3) >= 1 else 0),
        "dialogue": q_base + (1 if (n_goal % 3) >= 2 else 0),
        "code": q_base,
    }
    scored_by_dom: Dict[str, List[Tuple[int, int, int, int, dict]]] = {
        "qa": [],
        "dialogue": [],
        "code": [],
        "other": [],
    }
    for idx, r in enumerate(val_recs):
        dom = str(r.get("domain", "other") or "other").lower()
        bucket = dom if dom in ("qa", "dialogue", "code") else "other"
        ctx = str(r.get("ctx_text", "") or "").strip()
        tgt = str(r.get("target_text", "") or "").strip()
        if not tgt:
            continue
        cks = _chunk_beats_for_training(
            tgt,
            tokenizer,
            target_chunk_tokens=10,
            max_chunk_tokens=int(max_chunk_tokens),
            use_bilingual_chunker=bool(use_bilingual_chunker),
        )
        ents = extract_shared_context_entities(ctx, tgt) if ctx else []
        valid_len_bonus = 1 if (len(ctx) >= 4 and len(tgt) >= 6) else 0
        scored_by_dom[bucket].append(
            (valid_len_bonus, min(len(ents), 4), min(len(cks), 5), -idx, r)
        )

    selected: List[Dict[str, Any]] = []
    leftovers: List[Tuple[int, int, int, int, dict]] = []
    for dom in ("qa", "dialogue", "code"):
        cands = sorted(scored_by_dom[dom], reverse=True)
        q = quotas[dom]
        for item in cands[:q]:
            rec = item[4]
            selected.append(
                {
                    "doc_id": str(rec.get("doc_id", "")),
                    "domain": dom,
                    "ctx_text": str(rec.get("ctx_text", "") or "").strip() or " ",
                    "target_text": str(rec.get("target_text", "") or "").strip(),
                    "ref_beats": int(item[2]),
                }
            )
        leftovers.extend(cands[q:])
    leftovers.extend(sorted(scored_by_dom["other"], reverse=True))
    if len(selected) < n_goal:
        for item in leftovers[: n_goal - len(selected)]:
            rec = item[4]
            selected.append(
                {
                    "doc_id": str(rec.get("doc_id", "")),
                    "domain": str(rec.get("domain", "qa") or "qa").lower(),
                    "ctx_text": str(rec.get("ctx_text", "") or "").strip() or " ",
                    "target_text": str(rec.get("target_text", "") or "").strip(),
                    "ref_beats": int(item[2]),
                }
            )
    return selected[:n_goal]


def _best_f1_threshold(probs: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
    if probs.numel() == 0:
        return 0.50, 0.0
    best_thr = 0.50
    best_f1 = -1.0
    t_b = targets > 0.5
    for thr_i in range(20, 86, 3):
        thr = float(thr_i) / 100.0
        p_b = probs >= thr
        tp = float((p_b & t_b).sum().item())
        fp = float((p_b & (~t_b)).sum().item())
        fn = float(((~p_b) & t_b).sum().item())
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr, max(best_f1, 0.0)


def _compute_binary_f1(probs: torch.Tensor, targets: torch.Tensor, thr: float) -> float:
    if probs.numel() == 0:
        return 0.0
    t_b = targets > 0.5
    p_b = probs >= float(thr)
    tp = float((p_b & t_b).sum().item())
    fp = float((p_b & (~t_b)).sum().item())
    fn = float(((~p_b) & t_b).sum().item())
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _mann_whitney_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(total, 1.0)


def _distinct_char_bigram_ratio(text: str) -> float:
    s = "".join(ch for ch in text if not ch.isspace())
    if len(s) < 2:
        return 1.0
    bigrams = [s[i : i + 2] for i in range(len(s) - 1)]
    return float(len(set(bigrams))) / float(len(bigrams))


@torch.no_grad()
def _collect_boundary_probs_v6(
    planner: Phase5V6ReasoningPlanner,
    enc_ds: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Collect `need_think`, `think_stop`, `beat_stop`, and `turn_stop` probabilities on a calibration set."""
    planner.eval()
    p_z = enc_ds["prompt_beat_z_raw"].to(device)
    p_r = enc_ds["prompt_beat_role"].to(device)
    p_m = enc_ds["prompt_beat_mask"].to(device)
    ctx_z = enc_ds["ctx_z_raw"].to(device)
    pool: FrozenKnowledgePool = enc_ds["knowledge_pool"]
    nt_tgt = enc_ds["need_think"].to(device)
    th_z = enc_ds["think_beat_z_raw"].to(device)
    th_val = enc_ds["think_beat_valid"].to(device).bool()
    sent_z = enc_ds["ans_sent_macro_z_raw"].to(device)
    s_val = enc_ds["ans_sent_valid"].to(device).bool()
    beat_z = enc_ds["ans_beat_z_raw"].to(device)
    b_val = enc_ds["ans_beat_valid"].to(device).bool() & s_val.unsqueeze(-1)
    turn_ends = enc_ds["turn_ends_at_last_sent"].to(device).bool()

    n, s_max, m_max, d_z = beat_z.shape
    t_th_max = th_z.size(1)

    prefill = planner._encode_prompt_and_prefill(
        prompt_beat_z_raw=p_z,
        prompt_beat_role=p_r,
        prompt_beat_mask=p_m,
        ctx_z_raw=ctx_z,
        knowledge_pool=pool,
    )
    h_ctx = prefill["h_ctx"]
    u_ctx = prefill["u_ctx"]
    h_prefill = prefill["h_prefill"]
    r_prefill = prefill["r_prefill"]
    prompt_u = prefill["prompt_u"]
    prompt_ctx_h = prefill["prompt_ctx_h"]
    prompt_role = prefill["prompt_role"]
    prompt_mask = prefill["prompt_mask"]
    micro_states = prefill["micro_states"]

    nt_probs = torch.sigmoid(planner.predict_need_think_logit(h_prefill, r_prefill, u_ctx)).cpu()

    zeros_u = torch.zeros((n, d_z), device=device, dtype=torch.float32)
    zeros_h = torch.zeros((n, planner.d_model), device=device, dtype=torch.float32)
    r_prev_prompt = r_prefill.clone()
    u_prev_think = zeros_u.clone()
    u_last_think = zeros_u.clone()
    think_counts = th_val.long().sum(dim=1)

    ths_probs_all, ths_tgts_all = [], []
    if t_th_max > 0:
        u_th_all = planner.whitener.whiten_unit(th_z.reshape(-1, d_z)).view(n, t_th_max, d_z)
        for t in range(t_th_max):
            act_t = th_val[:, t]
            if not bool(act_t.any()):
                continue
            h_mic_t, _, r_p_t, next_ms = planner.step_micro(
                phase_id=0,
                h_ctx=h_ctx,
                h_macro=zeros_h,
                u_macro=zeros_u,
                u_prev_beat=u_prev_think,
                beat_idx=torch.full((n,), t, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = planner._masked_state_select(act_t, next_ms, micro_states)
            r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_p_t, r_prev_prompt)
            u_cur_th = u_th_all[:, t]
            idx_t = torch.nonzero(act_t, as_tuple=False).squeeze(-1)
            th_l = planner.predict_think_stop_logit(
                h_mic_t[idx_t],
                r_p_t[idx_t],
                u_cur_th[idx_t],
                u_ctx[idx_t],
                u_prev_think[idx_t],
                t,
            )
            ths_probs_all.append(torch.sigmoid(th_l).cpu())
            ths_tgts_all.append((think_counts[idx_t] == (t + 1)).float().cpu())
            u_prev_think = torch.where(act_t.unsqueeze(-1), u_cur_th, u_prev_think)
            u_last_think = torch.where(act_t.unsqueeze(-1), u_cur_th, u_last_think)

    u_sent_all = planner.whitener.whiten_unit(sent_z.reshape(-1, d_z)).view(n, s_max, d_z)
    u_beat_all = planner.whitener.whiten_unit(beat_z.reshape(-1, d_z)).view(n, s_max, m_max, d_z)
    sent_counts = s_val.long().sum(dim=1)
    beat_counts = b_val.long().sum(dim=2)

    macro_states = planner.macro_stream.init_state(n, device)
    u_prev_macro = zeros_u.clone()
    u_last_micro = u_last_think.clone()
    u_prev_beat = zeros_u.clone()

    bs_probs_all, bs_tgts_all = [], []
    ts_probs_all, ts_tgts_all = [], []

    for s in range(s_max):
        act_s = s_val[:, s]
        if not bool(act_s.any()):
            continue
        r_macro_ctx = r_prev_prompt if planner.uses_r_prev_feedback else r_prefill
        hm_s, mc_s, next_mac = planner.step_macro(
            h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = planner._masked_state_select(act_s, next_mac, macro_states)
        idx_s = torch.nonzero(act_s, as_tuple=False).squeeze(-1)
        um_pred, _ = planner.macro_flow_head.predict_prior(
            mc_s, u_prev=(u_prev_macro if s > 0 else None), u_macro=u_ctx
        )
        ts_l = planner.predict_turn_stop_logit(
            hm_s[idx_s], um_pred[idx_s], u_ctx[idx_s], u_prev_macro[idx_s], s
        )
        ts_probs_all.append(torch.sigmoid(ts_l).cpu())
        ts_tgts_all.append(((sent_counts[idx_s] == (s + 1)) & turn_ends[idx_s]).float().cpu())

        u_macro_eff = u_sent_all[:, s]
        u_cum = zeros_u.clone()
        for k in range(m_max):
            act_b = b_val[:, s, k]
            if not bool(act_b.any()):
                continue
            h_mic, _, r_p_k, next_mics = planner.step_micro(
                phase_id=1,
                h_ctx=h_ctx,
                h_macro=hm_s,
                u_macro=u_macro_eff,
                u_prev_beat=u_prev_beat,
                beat_idx=torch.full((n,), k, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = planner._masked_state_select(act_b, next_mics, micro_states)
            r_prev_prompt = torch.where(act_b.unsqueeze(-1), r_p_k, r_prev_prompt)
            idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1)
            u_cur = u_beat_all[:, s, k]
            u_prev_c = u_cum
            u_new_c = torch.where(act_b.unsqueeze(-1), u_cum + u_cur, u_cum)
            fuel = planner.compute_fuel_gauge_features(
                u_cur,
                u_new_c,
                u_prev_c,
                u_macro_eff,
                u_prev_beat,
                torch.full((n,), k, device=device, dtype=torch.long),
            )
            bs_l = planner.predict_beat_stop_logit(h_mic[idx_b], fuel[idx_b])
            bs_probs_all.append(torch.sigmoid(bs_l).cpu())
            bs_tgts_all.append((beat_counts[idx_b, s] == (k + 1)).float().cpu())
            u_cum = u_new_c
            u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur, u_prev_beat)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur, u_last_micro)
        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_macro_eff, u_prev_macro)

    empty = torch.zeros(0, dtype=torch.float32)
    return {
        "nt_probs": nt_probs,
        "nt_tgts": nt_tgt.cpu(),
        "ths_probs": torch.cat(ths_probs_all, dim=0) if ths_probs_all else empty,
        "ths_tgts": torch.cat(ths_tgts_all, dim=0) if ths_tgts_all else empty,
        "bs_probs": torch.cat(bs_probs_all, dim=0) if bs_probs_all else empty,
        "bs_tgts": torch.cat(bs_tgts_all, dim=0) if bs_tgts_all else empty,
        "ts_probs": torch.cat(ts_probs_all, dim=0) if ts_probs_all else empty,
        "ts_tgts": torch.cat(ts_tgts_all, dim=0) if ts_tgts_all else empty,
    }


@torch.no_grad()
def evaluate_val_latent_v6(
    planner: Phase5V6ReasoningPlanner,
    val_enc: Dict[str, Any],
    bs_thr: float,
    ts_thr: float,
    device: torch.device,
    flow_steps: int = 8,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate Phase 5 v6 latent manifold cosine, progression AUC, pointer stats, & stop F1 on Val-1000."""
    planner.eval()
    p_z = val_enc["prompt_beat_z_raw"].to(device)
    p_r = val_enc["prompt_beat_role"].to(device)
    p_m = val_enc["prompt_beat_mask"].to(device)
    p_mic_z = val_enc["prompt_micro_z_raw"].to(device)
    p_mic_r = val_enc["prompt_micro_role"].to(device)
    p_mic_m = val_enc["prompt_micro_mask"].to(device)
    ctx_z = val_enc["ctx_z_raw"].to(device)
    sent_z = val_enc["ans_sent_macro_z_raw"].to(device)
    s_val = val_enc["ans_sent_valid"].to(device).bool()
    beat_z = val_enc["ans_beat_z_raw"].to(device)
    b_val = val_enc["ans_beat_valid"].to(device).bool() & s_val.unsqueeze(-1)
    pool: FrozenKnowledgePool = val_enc["knowledge_pool"]

    n, s_max, m_max, d_z = beat_z.shape
    prefill = planner._encode_prompt_and_prefill(
        prompt_beat_z_raw=p_z,
        prompt_beat_role=p_r,
        prompt_beat_mask=p_m,
        ctx_z_raw=ctx_z,
        knowledge_pool=pool,
    )
    h_ctx = prefill["h_ctx"]
    u_ctx = prefill["u_ctx"]
    r_prefill = prefill["r_prefill"]
    prompt_u = prefill["prompt_u"]
    prompt_ctx_h = prefill["prompt_ctx_h"]
    prompt_role = prefill["prompt_role"]
    prompt_mask = prefill["prompt_mask"]
    micro_states = prefill["micro_states"]

    u_query = planner._compute_prompt_query_anchor(prompt_u, prompt_role, prompt_mask, u_ctx)
    query_excl_mask = planner._build_query_exclusion_mask(prompt_role, prompt_mask)
    p_mic_z_eff, p_mic_u, p_mic_role, p_mic_mask = planner._prepare_prompt_micro_pool(
        prompt_micro_z_raw=p_mic_z,
        prompt_micro_role=p_mic_r,
        prompt_micro_mask=p_mic_m,
        prompt_beat_z_raw=p_z,
        prompt_u=prompt_u,
        prompt_role=prompt_role,
        prompt_mask=prompt_mask,
    )
    mic_query_excl = planner._build_query_exclusion_mask(p_mic_role, p_mic_mask)

    u_sent_gt = planner.whitener.whiten_unit(sent_z.reshape(-1, d_z)).view(n, s_max, d_z)
    u_beat_gt = planner.whitener.whiten_unit(beat_z.reshape(-1, d_z)).view(n, s_max, m_max, d_z)

    macro_states = planner.macro_stream.init_state(n, device)
    zeros_u = torch.zeros((n, d_z), device=device, dtype=torch.float32)
    u_prev_macro = zeros_u.clone()
    u_last_micro = zeros_u.clone()
    u_prev_beat = zeros_u.clone()
    r_prev_prompt = r_prefill.clone()

    gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
    if gen is not None:
        gen.manual_seed(int(seed) + 808)

    macro_top1_raw_l: List[float] = []
    micro_top1_raw_l: List[float] = []
    micro_bo4_raw_l: List[float] = []
    micro_top1_wht_l: List[float] = []
    ptr_pi_micro_l: List[float] = []
    pre_proj_rms_l: List[float] = []

    chain_pred_u: List[List[torch.Tensor]] = [[] for _ in range(n)]
    chain_gt_u: List[List[torch.Tensor]] = [[] for _ in range(n)]
    soft_deflator: Optional[SoftTurnSpokenSubspaceDeflatorV6] = (
        SoftTurnSpokenSubspaceDeflatorV6(n, d_z, r_max=16, device=device)
        if planner.use_soft_gs
        else None
    )

    for s in range(s_max):
        act_s = s_val[:, s]
        if not bool(act_s.any()):
            continue
        r_macro_ctx = r_prev_prompt if planner.uses_r_prev_feedback else r_prefill
        hm_s, mc_s, next_mac = planner.step_macro(
            h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, s, macro_states
        )
        macro_states = planner._masked_state_select(act_s, next_mac, macro_states)
        idx_s = torch.nonzero(act_s, as_tuple=False).squeeze(-1)

        m_out = planner.macro_flow_head.sample(
            mc_s[idx_s],
            planner.whitener,
            u_prev=(u_prev_macro[idx_s] if s > 0 else None),
            u_macro=u_ctx[idx_s],
            steps=flow_steps,
            deterministic=False,
            generator=gen,
        )
        u_gen_mac_s = m_out["u_pred"]
        if soft_deflator is not None and s >= 1:
            u_gen_mac_s, _ = soft_deflator.soft_deflate(
                u_gen_mac_s, alpha=planner.current_soft_gs_alpha(), row_indices=idx_s
            )
        if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
            u_anc_m = u_query[idx_s] if s == 0 else u_prev_macro[idx_s]
            ptr_m = planner.prompt_pointer_head(
                q_state=hm_s[idx_s],
                r_prompt=r_macro_ctx[idx_s],
                u_gen_prior=u_gen_mac_s,
                prompt_u=prompt_u[idx_s],
                prompt_role=prompt_role[idx_s],
                prompt_mask=prompt_mask[idx_s],
                visited_mask=query_excl_mask[idx_s],
                level_id=2,
                u_anchor=u_anc_m,
            )
            u_m_pred, z_m_raw_pred, _, _ = planner._apply_pointer_fusion_inference(
                ptr_m, u_gen_mac_s, prompt_beat_z_raw=p_z[idx_s]
            )
        else:
            u_m_pred = u_gen_mac_s
            if soft_deflator is not None and s >= 1:
                z_m_raw_pred, _ = planner.whitener.to_left_brain_pair(
                    planner.whitener.unit_to_wht_shell(u_m_pred)
                )
            else:
                z_m_raw_pred = m_out["z_raw_sphere"]

        m_gt_u_raw = F.normalize(sent_z[idx_s, s], p=2, dim=-1, eps=1e-6)
        m_hat_u_raw = F.normalize(z_m_raw_pred, p=2, dim=-1, eps=1e-6)
        macro_top1_raw_l.extend((m_hat_u_raw * m_gt_u_raw).sum(dim=-1).cpu().tolist())

        u_macro_pred_full = zeros_u.clone()
        u_macro_pred_full[idx_s] = u_m_pred
        ans_micro_visited = mic_query_excl.clone()

        for k in range(m_max):
            act_b = b_val[:, s, k]
            if not bool(act_b.any()):
                continue
            h_mic, mic_c, r_p_k, next_mics = planner.step_micro(
                phase_id=1,
                h_ctx=h_ctx,
                h_macro=hm_s,
                u_macro=u_macro_pred_full,
                u_prev_beat=u_prev_beat,
                beat_idx=torch.full((n,), k, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = planner._masked_state_select(act_b, next_mics, micro_states)
            r_prev_prompt = torch.where(act_b.unsqueeze(-1), r_p_k, r_prev_prompt)
            idx_b = torch.nonzero(act_b, as_tuple=False).squeeze(-1)

            b_out = planner.micro_flow_head.sample(
                mic_c[idx_b],
                planner.whitener,
                u_prev=(u_prev_beat[idx_b] if (s > 0 or k > 0) else None),
                u_macro=u_macro_pred_full[idx_b],
                steps=flow_steps,
                deterministic=False,
                generator=gen,
            )
            pre_proj_rms_l.extend(b_out["pre_proj_wht_rms"].cpu().tolist())

            if planner.uses_latent_pointer and planner.prompt_pointer_head is not None:
                ptr_b = planner.prompt_pointer_head(
                    q_state=h_mic[idx_b],
                    r_prompt=r_p_k[idx_b],
                    u_gen_prior=b_out["u_pred"],
                    prompt_u=p_mic_u[idx_b],
                    prompt_role=p_mic_role[idx_b],
                    prompt_mask=p_mic_mask[idx_b],
                    visited_mask=ans_micro_visited[idx_b],
                    level_id=1,
                    u_anchor=u_macro_pred_full[idx_b],
                )
                u_b_pred, z_b_raw_pred, z_b_wht_pred, _ = planner._apply_pointer_fusion_inference(
                    ptr_b, b_out["u_pred"], prompt_beat_z_raw=p_mic_z_eff[idx_b]
                )
                ptr_pi_micro_l.extend(ptr_b["pi"].cpu().tolist())
            else:
                u_b_pred = b_out["u_pred"]
                z_b_raw_pred = b_out["z_raw_sphere"]
                z_b_wht_pred = b_out["z_wht_exact"]

            gt_u_raw = F.normalize(beat_z[idx_b, s, k], p=2, dim=-1, eps=1e-6)
            gt_u_wht = u_beat_gt[idx_b, s, k]
            hat_u_raw = F.normalize(z_b_raw_pred, p=2, dim=-1, eps=1e-6)
            hat_u_wht = F.normalize(z_b_wht_pred, p=2, dim=-1, eps=1e-6)

            micro_top1_raw_l.extend((hat_u_raw * gt_u_raw).sum(dim=-1).cpu().tolist())
            micro_top1_wht_l.extend((hat_u_wht * gt_u_wht).sum(dim=-1).cpu().tolist())

            cand_u_raw = F.normalize(b_out["candidates_z_raw"], p=2, dim=-1, eps=1e-6)
            cand_raw_cos = (cand_u_raw * gt_u_raw.unsqueeze(1)).sum(dim=-1)
            micro_bo4_raw_l.extend(cand_raw_cos.max(dim=-1).values.cpu().tolist())

            u_pred_cpu = u_b_pred.detach().cpu()
            u_gt_cpu = gt_u_wht.detach().cpu()
            for loc_i, row_idx in enumerate(idx_b.tolist()):
                chain_pred_u[row_idx].append(u_pred_cpu[loc_i])
                chain_gt_u[row_idx].append(u_gt_cpu[loc_i])

            u_cur_gt = u_beat_gt[:, s, k]
            u_prev_beat = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_prev_beat)
            u_last_micro = torch.where(act_b.unsqueeze(-1), u_cur_gt, u_last_micro)

        u_prev_macro = torch.where(act_s.unsqueeze(-1), u_sent_gt[:, s], u_prev_macro)
        if soft_deflator is not None:
            soft_deflator.push(u_sent_gt[:, s], active_mask=act_s)

    intra_hits: List[float] = []
    trap_flags: List[float] = []
    doc_aucs: List[float] = []
    for i in range(n):
        ln = len(chain_gt_u[i])
        if ln < 2:
            continue
        c_gt = torch.stack(chain_gt_u[i], dim=0)
        for t in range(1, ln):
            u_h = F.normalize(chain_pred_u[i][t].float(), p=2, dim=-1, eps=1e-6)
            cos_gt = float((u_h * c_gt[t]).sum().item())
            cos_prev = float((u_h * c_gt[t - 1]).sum().item())
            trap_flags.append(1.0 if cos_prev > cos_gt else 0.0)
            sims_intra = torch.mv(c_gt, u_h)
            intra_hits.append(1.0 if int(sims_intra.argmax().item()) == t else 0.0)
            neg_scores = [
                float(sims_intra[tau].item())
                for tau in range(ln)
                if (tau <= t - 1) or (tau >= t + 2)
            ]
            if neg_scores:
                doc_aucs.append(_mann_whitney_auc([cos_gt], neg_scores))

    va_bnd = _collect_boundary_probs_v6(planner, val_enc, device)
    beat_f1 = _compute_binary_f1(va_bnd["bs_probs"], va_bnd["bs_tgts"], bs_thr)
    turn_f1 = _compute_binary_f1(va_bnd["ts_probs"], va_bnd["ts_tgts"], ts_thr)

    return {
        "n_val_chains": int(n),
        "n_val_beats": len(micro_top1_raw_l),
        "micro_top1_raw_cos": sum(micro_top1_raw_l) / max(len(micro_top1_raw_l), 1),
        "micro_best4_raw_cos": sum(micro_bo4_raw_l) / max(len(micro_bo4_raw_l), 1),
        "micro_top1_wht_cos": sum(micro_top1_wht_l) / max(len(micro_top1_wht_l), 1),
        "macro_top1_raw_cos": sum(macro_top1_raw_l) / max(len(macro_top1_raw_l), 1),
        "funnel_hit_075": sum(1.0 for c in micro_bo4_raw_l if c >= 0.75)
        / max(len(micro_bo4_raw_l), 1),
        "funnel_hit_080": sum(1.0 for c in micro_bo4_raw_l if c >= 0.80)
        / max(len(micro_bo4_raw_l), 1),
        "pre_proj_wht_rms": sum(pre_proj_rms_l) / max(len(pre_proj_rms_l), 1),
        "val_ptr_pi_micro_mean": sum(ptr_pi_micro_l) / max(len(ptr_pi_micro_l), 1),
        "confounded_intra_doc_r1": sum(intra_hits) / max(len(intra_hits), 1),
        "copy_prev_trap_rate": sum(trap_flags) / max(len(trap_flags), 1),
        "same_doc_progression_auc": sum(doc_aucs) / max(len(doc_aucs), 1),
        "beat_stop_f1": float(beat_f1),
        "turn_stop_f1": float(turn_f1),
    }


@torch.no_grad()
def _audit_v6_permutation_invariance(
    planner: Phase5V6ReasoningPlanner,
    prompt_texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, float]:
    """Audit `#040` strict slot permutation invariance for both `KnowledgeSelectorV5` and `LatentPromptPointerHeadV6`."""
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    sub_prompts = list(prompt_texts[: min(8, len(prompt_texts))]) or ["A连向B；B状态正常。请问A状态？"]
    pool = build_clause_intact_knowledge_pool(
        prompt_texts=sub_prompts,
        external_knowledge_texts=None,
        encoder=encoder,
        tokenizer=tokenizer,
        whitener=planner.whitener,
        device=device,
        max_span_tokens=28,
        pad_token_id=pad_id,
        source_tag="turn_start_frozen",
    )
    bsz, s_cnt, _ = pool.span_z_wht.shape
    z_q = pool.span_z_wht[:, 0]
    sc_0 = planner.knowledge_selector.score_spans(z_q, z_q, pool)

    max_sel_diff = 0.0
    max_ptr_diff = 0.0
    for seed_p in (11, 29, 73):
        perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(seed_p))
        inv_perm = torch.argsort(perm)
        perm_dev = perm.to(device)
        inv_dev = inv_perm.to(device)
        pool_p = FrozenKnowledgePool.from_preencoded(
            span_z_wht=pool.span_z_wht[:, perm_dev],
            span_valid=pool.span_valid[:, perm_dev],
            span_tokens=pool.span_tokens[:, perm_dev],
            span_ids=pool.span_ids[:, perm_dev],
            span_tok_mask=pool.span_tok_mask[:, perm_dev],
        )
        sc_p = planner.knowledge_selector.score_spans(z_q, z_q, pool_p)
        max_sel_diff = max(
            max_sel_diff,
            float((sc_0["span_probs"] - sc_p["span_probs"][:, inv_dev]).abs().max().item()),
            float((sc_0["sink_prob"] - sc_p["sink_prob"]).abs().max().item()),
        )

    if planner.uses_latent_pointer and planner.prompt_pointer_head is not None and s_cnt >= 2:
        p_u = F.normalize(pool.span_z_wht.float(), p=2, dim=-1, eps=1e-6)
        p_role = torch.zeros((bsz, s_cnt), device=device, dtype=torch.long)
        p_role[:, -1] = 1
        p_mask = pool.span_valid.bool()
        q_st = torch.zeros((bsz, planner.d_model), device=device, dtype=torch.float32)
        r_p = torch.zeros((bsz, planner.d_model), device=device, dtype=torch.float32)
        u_gen = p_u[:, 0]
        ptr_0 = planner.prompt_pointer_head(
            q_st, r_p, u_gen, p_u, p_role, p_mask, level_id=0, u_anchor=p_u[:, -1]
        )
        for seed_p in (13, 37, 83):
            perm = torch.randperm(s_cnt, generator=torch.Generator().manual_seed(seed_p))
            inv_perm = torch.argsort(perm)
            perm_dev = perm.to(device)
            inv_dev = inv_perm.to(device)
            ptr_p = planner.prompt_pointer_head(
                q_st,
                r_p,
                u_gen,
                p_u[:, perm_dev],
                p_role[:, perm_dev],
                p_mask[:, perm_dev],
                level_id=0,
                u_anchor=p_u[:, -1],
            )
            max_ptr_diff = max(
                max_ptr_diff,
                float((ptr_0["pi"] - ptr_p["pi"]).abs().max().item()),
                float((ptr_0["probs_facts"] - ptr_p["probs_facts"][:, inv_dev]).abs().max().item()),
                float((ptr_0["u_copy_unit"] - ptr_p["u_copy_unit"]).abs().max().item()),
            )

    return {
        "selector_perm_max_abs_diff": float(max_sel_diff),
        "pointer_perm_max_abs_diff": float(max_ptr_diff),
    }


@torch.no_grad()
def evaluate_bilingual_showcase_and_val_closed_loop(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    val_prompts: List[Dict[str, Any]],
    need_think_thr: float,
    think_stop_thr: float,
    beat_stop_thr: float,
    turn_stop_thr: float,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run (1) Bilingual `<think>`+`<answer>` Closed-Loop Showcase and (2) Val-1000 Closed-Loop Scorecard."""
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    lb_cfg = left_bundle.get("config", {})
    num_rounds = int(lb_cfg.get("num_rounds", 4))
    ode_steps = int(lb_cfg.get("ode_steps_per_round", 6))
    flow_steps = 4 if num_rounds <= 2 else 8

    # 1. Curated Bilingual Closed-Loop Showcase (visible <think> + <answer>)
    sc_prompts = [item["prompt"] for item in CURATED_BILINGUAL_SHOWCASE_PROMPTS]
    sc_roll = planner.rollout_reasoning_closed_loop(
        prompt_texts=sc_prompts,
        left_brain_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        force_zero_think=False,
        need_think_threshold=float(need_think_thr),
        think_stop_threshold=float(think_stop_thr),
        max_think_beats=min(6, int(args.max_think_beats)),
        max_ans_sentences=min(2, int(args.max_sentences)),
        max_ans_beats_per_sent=min(4, int(args.max_beats_per_sent)),
        max_ans_total_beats=min(8, int(args.max_sentences) * 2),
        beat_stop_threshold=float(beat_stop_thr),
        turn_stop_threshold=float(turn_stop_thr),
        feedback_mode="p1_reencode",
        decode_think_beats=True,
        k_simplex_candidates=max(1, int(args.k_simplex_rerank)),
        num_rounds=num_rounds,
        ode_steps_per_round=ode_steps,
        flow_steps=flow_steps,
        max_ctx_len=int(args.max_ctx_len),
        max_active_len=int(args.max_active_len),
        deterministic_right_brain=False,
        seed=int(args.seed) + 1111,
        coarse_proj_k=getattr(args, "eval_coarse_proj_k", None),
    )
    showcase_rows: List[Dict[str, Any]] = []
    for idx, meta in enumerate(CURATED_BILINGUAL_SHOWCASE_PROMPTS):
        nat_txt = sc_roll["natural_texts"][idx]
        th_txt = sc_roll["decoded_think_texts"][idx]
        rt_vals = [float(tr["rt_cos"][idx].item()) for tr in sc_roll["beat_traces"]]
        pi_vals = [float(tr["ptr_pi"][idx].item()) for tr in sc_roll["beat_traces"]]
        showcase_rows.append(
            {
                "tag": meta["tag"],
                "lang": meta["lang"],
                "expected_need_think": bool(meta["expected_need_think"]),
                "prompt": meta["prompt"],
                "need_think_prob": float(sc_roll["need_think_probs"][idx].item()),
                "actual_think_beats": int(sc_roll["actual_think_beats"][idx]),
                "decoded_think": th_txt,
                "answer_text": nat_txt,
                "mean_rt_cos": sum(rt_vals) / max(len(rt_vals), 1),
                "mean_ptr_pi": sum(pi_vals) / max(len(pi_vals), 1),
                "utf8_valid": ("\ufffd" not in nat_txt) and ("\ufffd" not in th_txt),
                "non_stutter": float(non_stutter_rate(nat_txt)),
            }
        )

    # 2. Stratified Unseen Val-1000 Closed-Loop Scorecard
    n_p = len(val_prompts)
    prompt_strs = [p["ctx_text"] for p in val_prompts]
    tgt_strs = [p["target_text"] for p in val_prompts]
    chunk_bs = max(1, min(8, int(args.batch_size)))
    max_total_beats = min(12, max(4, int(args.max_sentences) * 3))

    nat_texts: List[str] = []
    turn_stopped_all: List[bool] = []
    stop_beats_all: List[int] = []
    all_rt_cos: List[float] = []
    all_ptr_pi: List[float] = []
    utf8_ok = 0

    for st in range(0, n_p, chunk_bs):
        ed = min(st + chunk_bs, n_p)
        roll = planner.rollout_reasoning_closed_loop(
            prompt_texts=prompt_strs[st:ed],
            left_brain_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            force_zero_think=False,
            need_think_threshold=float(need_think_thr),
            think_stop_threshold=float(think_stop_thr),
            max_think_beats=min(4, int(args.max_think_beats)),
            max_ans_sentences=int(args.max_sentences),
            max_ans_beats_per_sent=int(args.max_beats_per_sent),
            max_ans_total_beats=max_total_beats,
            beat_stop_threshold=float(beat_stop_thr),
            turn_stop_threshold=float(turn_stop_thr),
            feedback_mode="p1_reencode",
            decode_think_beats=False,
            k_simplex_candidates=max(1, int(args.k_simplex_rerank)),
            num_rounds=num_rounds,
            ode_steps_per_round=ode_steps,
            flow_steps=flow_steps,
            max_ctx_len=int(args.max_ctx_len),
            max_active_len=int(args.max_active_len),
            deterministic_right_brain=False,
            seed=int(args.seed) + 2222 + st,
            coarse_proj_k=getattr(args, "eval_coarse_proj_k", None),
        )
        traces = roll["beat_traces"]
        for b_loc in range(ed - st):
            txt_b = roll["natural_texts"][b_loc]
            nat_texts.append(txt_b)
            if "\ufffd" not in txt_b:
                utf8_ok += 1
            turn_stopped_all.append(bool(roll["turn_stopped"][b_loc]))
            stop_beats_all.append(min(int(roll["first_stop_beat"][b_loc]), max(len(traces), 1)))
            for tr in traces:
                all_rt_cos.append(float(tr["rt_cos"][b_loc].item()))
                all_ptr_pi.append(float(tr["ptr_pi"][b_loc].item()))

    max_turn_eval_len = min(256, max(88, int(args.max_sent_chars) * 2))
    gen_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=max_turn_eval_len, from_tail=False) or [unk_id]
        for t in nat_texts
    ]
    ref_seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=max_turn_eval_len, from_tail=False) or [unk_id]
        for t in tgt_strs
    ]
    gen_ids_mat, _ = pack_id_sequences(gen_seqs, max_len=max_turn_eval_len, pad_id=pad_id)
    ref_ids_mat, _ = pack_id_sequences(ref_seqs, max_len=max_turn_eval_len, pad_id=pad_id)
    z_gen_raw = _encode_flat_ids_zgod(
        encoder, gen_ids_mat, pad_id, device, use_bf16=bool(args.bf16)
    )
    z_ref_raw = _encode_flat_ids_zgod(
        encoder, ref_ids_mat, pad_id, device, use_bf16=bool(args.bf16)
    )
    u_gen = F.normalize(z_gen_raw.float(), p=2, dim=-1, eps=1e-6)
    u_ref = F.normalize(z_ref_raw.float(), p=2, dim=-1, eps=1e-6)
    gen_vs_gt_cos = float((u_gen * u_ref).sum(dim=-1).mean().item())

    sim_mat = torch.matmul(u_gen, u_ref.T).cpu()
    r1_hits = 0
    for i in range(n_p):
        ranked = torch.argsort(sim_mat[i], descending=True).tolist()
        if ranked and (ranked[0] == i or tgt_strs[ranked[0]] == tgt_strs[i]):
            r1_hits += 1

    ent_res = compute_context_entity_recall(nat_texts, tgt_strs, prompt_strs)
    perm_audit = _audit_v6_permutation_invariance(
        planner, sc_prompts, encoder, tokenizer, device
    )

    cl_metrics = {
        "n_prompts": int(n_p),
        "k_simplex_rerank": int(args.k_simplex_rerank),
        "mean_rt_cos": sum(all_rt_cos) / max(len(all_rt_cos), 1),
        "mean_ptr_pi": sum(all_ptr_pi) / max(len(all_ptr_pi), 1),
        "gen_vs_gt_zgod_cos": float(gen_vs_gt_cos),
        "val_closed_loop_sem_r1": float(r1_hits) / float(max(n_p, 1)),
        "entity_recall": float(ent_res["entity_recall"]),
        "distinct_bigram_ratio": sum(_distinct_char_bigram_ratio(t) for t in nat_texts)
        / float(max(n_p, 1)),
        "non_stutter": sum(non_stutter_rate(t) for t in nat_texts) / float(max(n_p, 1)),
        "utf8_valid_rate": float(utf8_ok) / float(max(n_p, 1)),
        "runaway_rate": float(sum(1 for s in turn_stopped_all if not s)) / float(max(n_p, 1)),
        "mean_stop_beat": sum(stop_beats_all) / float(max(len(stop_beats_all), 1)),
        "selector_perm_max_abs_diff": float(perm_audit["selector_perm_max_abs_diff"]),
        "pointer_perm_max_abs_diff": float(perm_audit["pointer_perm_max_abs_diff"]),
    }
    return showcase_rows, cl_metrics


def format_phase5_v6_markdown(
    eval_payload: Dict[str, Any],
    all_milestones: Sequence[Dict[str, Any]],
    whitener_info: Dict[str, float],
    title: str = "Phase 5 v6 Pure-Linear 70M Reasoning Right-Brain Report (#111)",
) -> str:
    step = int(eval_payload["step"])
    cl = eval_payload["val_closed_loop"]
    lines: List[str] = [
        f"# {title} (Step {step})",
        "",
        f"- **Elapsed**: `{float(eval_payload['elapsed_s']):.1f}s` | "
        f"**Thresholds**: `need_think={eval_payload['need_think_threshold']:.2f}`, "
        f"`think_stop={eval_payload['think_stop_threshold']:.2f}`, "
        f"`beat_stop={eval_payload['beat_stop_threshold']:.2f}`, "
        f"`turn_stop={eval_payload['turn_stop_threshold']:.2f}`",
        f"- **Val-1000 Dedup Removed**: `{eval_payload['dedup_removed']}`",
        f"- **Frozen `#098` Coordinate Lock + Principal-128**: "
        f"`EVR={whitener_info['explained_var_ratio']*100:.1f}%`, "
        f"`PR={whitener_info['participation_ratio']:.2f}`, "
        f"`||V^T V - I||_max={whitener_info['ortho_max_err']:.2e}`",
        f"- **Graveyard `#040` Permutation Invariance**: "
        f"`selector_diff={cl['selector_perm_max_abs_diff']:.2e}`, "
        f"`pointer_diff={cl['pointer_perm_max_abs_diff']:.2e}`",
        "",
        "## 1. Val-1000 Latent & Closed-Loop Progression",
        "",
        "| Step | `micro_raw` | `bo4_raw` | `micro_wht` | `macro_raw` | `ProgAUC` | `CopyPrevTrap` | `beat_F1` | `turn_F1` | `CL RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    rows = list(all_milestones)
    if not rows or int(rows[-1]["step"]) != step:
        rows.append(eval_payload)
    for m in rows:
        lv = m["val_latent"]
        vc = m["val_closed_loop"]
        lines.append(
            f"| `{m['step']}` | `{_fmt_f3(lv['micro_top1_raw_cos'])}` | `{_fmt_f3(lv['micro_best4_raw_cos'])}` | "
            f"`{_fmt_f3(lv['micro_top1_wht_cos'])}` | `{_fmt_f3(lv['macro_top1_raw_cos'])}` | "
            f"`{_fmt_f3(lv['same_doc_progression_auc'])}` | `{_fmt_pct(lv['copy_prev_trap_rate'])}` | "
            f"`{_fmt_f3(lv['beat_stop_f1'])}` | `{_fmt_f3(lv['turn_stop_f1'])}` | "
            f"`{_fmt_f3(vc['mean_rt_cos'])}` | `{_fmt_pct(vc['val_closed_loop_sem_r1'])}` | "
            f"`{_fmt_pct(vc['entity_recall'])}` | `{_fmt_pct(vc['non_stutter'])}` | `{_fmt_pct(vc['utf8_valid_rate'])}` |"
        )

    lines += [
        "",
        "## 2. Bilingual Closed-Loop Showcase (`<think>` + `<answer>`, Frozen `#098` Left Brain)",
        "",
    ]
    for row in eval_payload.get("bilingual_showcase", []):
        lines.append(
            f"### `{row['tag']}` (`{row['lang']}` | `p_think={row['need_think_prob']:.2f}` | "
            f"`think_beats={row['actual_think_beats']}` | `RT={row['mean_rt_cos']:.3f}` | `pi={row['mean_ptr_pi']:.2f}`)"
        )
        lines.append(f"- **Prompt**: `{row['prompt']}`")
        lines.append(f"- **`<think>`**: `{row['decoded_think'] or '(0-think direct)'}`")
        lines.append(f"- **`<answer>`**: `{row['answer_text']}`")
        lines.append("")

    return "\n".join(lines)


@torch.no_grad()
def run_milestone_eval_v6(
    step: int,
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: Any,
    tokenizer: Any,
    cal_enc: Dict[str, Any],
    val_enc: Dict[str, Any],
    cl_prompts: List[Dict[str, Any]],
    sampler: DualSourceReasoningSamplerV6,
    whitener_info: Dict[str, float],
    prior_milestones: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    elapsed_s: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Run threshold calibration, Val-1000 latent + closed-loop eval, bilingual showcase & milestone export."""
    planner.eval()
    cal_bnd = _collect_boundary_probs_v6(planner, cal_enc, device)
    nt_thr, _ = _best_f1_threshold(cal_bnd["nt_probs"], cal_bnd["nt_tgts"]) if cal_bnd["nt_tgts"].sum() > 0 else (0.50, 0.0)
    ths_thr, _ = _best_f1_threshold(cal_bnd["ths_probs"], cal_bnd["ths_tgts"]) if cal_bnd["ths_probs"].numel() > 0 else (0.50, 0.0)
    bs_thr, _ = _best_f1_threshold(cal_bnd["bs_probs"], cal_bnd["bs_tgts"])
    ts_thr, _ = _best_f1_threshold(cal_bnd["ts_probs"], cal_bnd["ts_tgts"])

    flow_steps = 4 if int(left_bundle.get("config", {}).get("num_rounds", 4)) <= 2 else 8
    val_latent = evaluate_val_latent_v6(
        planner=planner,
        val_enc=val_enc,
        bs_thr=bs_thr,
        ts_thr=ts_thr,
        device=device,
        flow_steps=flow_steps,
        seed=int(args.seed),
    )
    showcase_rows, val_cl = evaluate_bilingual_showcase_and_val_closed_loop(
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        val_prompts=cl_prompts,
        need_think_thr=nt_thr,
        think_stop_thr=ths_thr,
        beat_stop_thr=bs_thr,
        turn_stop_thr=ts_thr,
        args=args,
        device=device,
    )

    milestone_sf, milestone_cfg = export_phase5_v6_safetensors(
        planner=planner,
        out_dir=args.out_dir,
        stem=f"phase5_v6_reasoning_step_{step:06d}",
        extra_config={
            "step": int(step),
            "need_think_threshold": float(nt_thr),
            "think_stop_threshold": float(ths_thr),
            "beat_stop_threshold": float(bs_thr),
            "turn_stop_threshold": float(ts_thr),
            "val_latent": val_latent,
            "val_closed_loop": val_cl,
        },
    )

    payload: Dict[str, Any] = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "need_think_threshold": float(nt_thr),
        "think_stop_threshold": float(ths_thr),
        "beat_stop_threshold": float(bs_thr),
        "turn_stop_threshold": float(ts_thr),
        "dedup_removed": int(sampler.dedup_removed),
        "val_latent": val_latent,
        "val_closed_loop": val_cl,
        "bilingual_showcase": showcase_rows,
        "milestone_safetensors": milestone_sf,
        "milestone_config": milestone_cfg,
    }

    _atomic_write_json(os.path.join(args.out_dir, f"eval_step_{step:06d}.json"), payload)
    _atomic_write_text(
        os.path.join(args.out_dir, f"eval_step_{step:06d}.md"),
        format_phase5_v6_markdown(
            payload,
            prior_milestones,
            whitener_info,
            title="Phase 5 v6 Milestone Evaluation (#111)",
        ),
    )

    print(
        f"[EVAL step {step}] micro_raw={val_latent['micro_top1_raw_cos']:.3f}/bo4={val_latent['micro_best4_raw_cos']:.3f} "
        f"progAUC={val_latent['same_doc_progression_auc']:.3f} beatF1={val_latent['beat_stop_f1']:.3f} "
        f"turnF1={val_latent['turn_stop_f1']:.3f} | CL(K={args.k_simplex_rerank}): "
        f"RT={val_cl['mean_rt_cos']:.3f} SemR@1={_fmt_pct(val_cl['val_closed_loop_sem_r1'])} "
        f"EntRec={_fmt_pct(val_cl['entity_recall'])} NonStut={_fmt_pct(val_cl['non_stutter'])} "
        f"UTF8={_fmt_pct(val_cl['utf8_valid_rate'])} | Exported {os.path.basename(milestone_sf)}",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 5. Atomic Rolling Resume & Main Production Training Loop
# ---------------------------------------------------------------------------


def attach_p4_pca_basis_if_present(
    left_bundle: Dict[str, Any],
    p4_ckpt: str,
    device: torch.device,
) -> Optional[PrincipalSubspaceBasis]:
    """Read `pca.*` tensors from `--p4_ckpt` `.safetensors` (v4.4/v4.5) and populate `left_bundle["pca"]`."""
    if not p4_ckpt or not os.path.exists(p4_ckpt):
        return None
    sf_path: Optional[str] = None
    if os.path.isdir(p4_ckpt):
        for fn in sorted(os.listdir(p4_ckpt)):
            full = os.path.join(p4_ckpt, fn)
            if fn.endswith(".safetensors") and os.path.isfile(full):
                sf_path = full
    elif p4_ckpt.endswith(".safetensors") and os.path.isfile(p4_ckpt):
        sf_path = p4_ckpt

    if sf_path is None:
        return None

    from safetensors.torch import load_file as load_safetensors_file

    tensors = load_safetensors_file(sf_path)
    if (
        "pca.mu_sub" in tensors
        and "pca.V_all" in tensors
        and "pca.evr_cumsum" in tensors
    ):
        pca_basis = PrincipalSubspaceBasis.from_safetensors_dict(tensors, device=device)
        left_bundle["pca"] = pca_basis
        return pca_basis
    return None


def attach_v46_cartridge_if_configured(
    left_bundle: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> Optional[Any]:
    """Wrap frozen #098 Left Brain in `CartridgeLeftBrainV46` when v4.6 CLI flags are provided.

    When both `--v46_adapters_path` and `--v46_cartridge_dir` are omitted, acts as a clean no-op
    so pure `#098`/`v4.5` loading behaves identically.
    """
    adapters_path = getattr(args, "v46_adapters_path", None)
    cartridge_dir = getattr(args, "v46_cartridge_dir", None)
    if not adapters_path and not cartridge_dir:
        return None

    if not adapters_path or not os.path.isfile(str(adapters_path)):
        raise FileNotFoundError(
            f"Phase 4 v4.6 adapters file not found: {adapters_path!r}"
        )
    if cartridge_dir is not None and not os.path.isdir(str(cartridge_dir)):
        raise FileNotFoundError(
            f"Phase 4 v4.6 cartridge directory not found: {cartridge_dir!r}"
        )

    from model.p15_en_bpe_cartridge import AlphaBPECartridge
    from model.phase4_v46_cartridge_left_brain import CartridgeLeftBrainV46

    zh_k128_mode = str(getattr(args, "v46_zh_k128_mode", "exact")).lower()
    if zh_k128_mode not in ("exact", "coarse"):
        raise ValueError(
            f"--v46_zh_k128_mode must be 'exact' or 'coarse', got {zh_k128_mode!r}"
        )
    lora_r = int(getattr(args, "v46_lora_r", 16))
    lora_alpha = float(getattr(args, "v46_lora_alpha", 16.0))
    prior_weight = float(getattr(args, "v46_prior_weight", 0.1))

    meta = CartridgeLeftBrainV46._read_adapter_meta(str(adapters_path))
    if bool(meta.get("has_en", False)) and not cartridge_dir:
        raise FileNotFoundError(
            f"Phase 4 v4.6 adapters {adapters_path!r} contain EN cartridge heads (has_en=True), "
            "but --v46_cartridge_dir was not provided."
        )
    # Honor adapter metadata (lora_len_pred, lora_r, lora_alpha, block_targets, top_targets)
    # so adapters saved with --lora_len_pred (default in v4.6 trainer) mount without KeyError.
    eff_lora_r = int(meta.get("lora_r", lora_r))
    eff_lora_alpha = float(meta.get("lora_alpha", lora_alpha))
    eff_lora_len_pred = bool(meta.get("lora_len_pred", False))
    eff_block_targets = tuple(meta["block_targets"]) if meta.get("block_targets") is not None else None
    eff_top_targets = tuple(meta["top_targets"]) if meta.get("top_targets") is not None else None

    lb_kwargs: Dict[str, Any] = {
        "base": left_bundle["broca"],
        "length_predictor": left_bundle.get("length_predictor"),
        "stats": left_bundle.get("stats"),
        "lora_r": eff_lora_r,
        "lora_alpha": eff_lora_alpha,
        "lora_len_pred": eff_lora_len_pred,
    }
    if eff_block_targets is not None:
        lb_kwargs["block_targets"] = eff_block_targets
    if eff_top_targets is not None:
        lb_kwargs["top_targets"] = eff_top_targets
    v46_model = CartridgeLeftBrainV46(**lb_kwargs)
    lora_r, lora_alpha = eff_lora_r, eff_lora_alpha
    if cartridge_dir:
        cart = AlphaBPECartridge.load(str(cartridge_dir))
        v46_model.mount_cartridge(cart, weights_path=str(adapters_path))
    else:
        v46_model.load_adapter_weights(str(adapters_path))

    v46_model = v46_model.to(device).eval()
    for p in v46_model.parameters():
        p.requires_grad_(False)

    left_bundle["v46_model"] = v46_model
    left_bundle["v46_zh_k128_mode"] = zh_k128_mode
    left_bundle["v46_prior_weight"] = prior_weight

    rep = v46_model.param_count_report()
    print(
        f"[P4_V46] Mounted CartridgeLeftBrainV46 (en_available={v46_model.en_available}, "
        f"zh_k128_mode={zh_k128_mode}, lora_r={lora_r}, lora_alpha={lora_alpha}, "
        f"prior_weight={prior_weight}) | base_frozen={rep['base_frozen_params']:,} "
        f"coarse_lora={rep['coarse_lora']:,} en_total={rep['en_mode_trainable_total']:,} "
        f"gate={rep['gate']:,}",
        flush=True,
    )
    return v46_model


def load_warm_start_v6_weights(
    planner: Phase5V6ReasoningPlanner,
    ckpt_path: str,
) -> Dict[str, Any]:
    """Warm-start a v6.3 planner from an existing v6 `.safetensors` or `resume_*.pt` checkpoint.

    Loads with `strict=False` and strictly verifies:
      - ZERO unexpected keys exist, and
      - ONLY expected new v6.3 parameters (e.g. `soft_gs_alpha_logit` when `use_soft_gs=True`) are missing.
    """
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Warm-start checkpoint not found: {ckpt_path}")

    sf_path: Optional[str] = None
    pt_path: Optional[str] = None
    if os.path.isdir(ckpt_path):
        sf_cands: List[str] = []
        pt_cands: List[str] = []
        for fn in sorted(os.listdir(ckpt_path)):
            full = os.path.join(ckpt_path, fn)
            if not os.path.isfile(full):
                continue
            if fn.endswith(".safetensors"):
                sf_cands.append(full)
            elif fn.endswith(".pt") and ("resume" in fn or "phase5" in fn):
                pt_cands.append(full)
        if sf_cands:
            sf_path = sf_cands[-1]
        elif pt_cands:
            pt_path = pt_cands[-1]
    elif ckpt_path.endswith(".safetensors"):
        sf_path = ckpt_path
    else:
        pt_path = ckpt_path

    if sf_path is not None:
        from safetensors.torch import load_file as load_safetensors_file

        raw_tensors = load_safetensors_file(sf_path)
        if any(k.startswith("planner.") for k in raw_tensors.keys()):
            planner_sd = {
                k[len("planner.") :]: v.float()
                for k, v in raw_tensors.items()
                if k.startswith("planner.")
            }
        else:
            planner_sd = {k: v.float() for k, v in raw_tensors.items()}
        src_path = sf_path
        src_fmt = "safetensors"
    elif pt_path is not None:
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise ValueError(f"Unsupported warm-start payload in {pt_path}: {type(raw)!r}")
        raw_sd = (
            raw.get("planner_state_dict")
            or raw.get("model_state_dict")
            or raw.get("state_dict")
            or raw
        )
        planner_sd = {
            (k[len("planner.") :] if k.startswith("planner.") else k): v.float()
            for k, v in raw_sd.items()
        }
        src_path = pt_path
        src_fmt = "pt"
    else:
        raise FileNotFoundError(f"No valid .safetensors or .pt warm-start checkpoint in: {ckpt_path}")

    incompatible = planner.load_state_dict(planner_sd, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)

    if unexpected_keys:
        raise RuntimeError(
            f"Warm-start from {src_path!r} found unexpected keys (must be 0): {unexpected_keys}"
        )
    allowed_missing = {"soft_gs_alpha_logit"} if planner.use_soft_gs else set()
    disallowed_missing = sorted(set(missing_keys) - allowed_missing)
    if disallowed_missing:
        raise RuntimeError(
            f"Warm-start from {src_path!r} has unexpected missing keys: {disallowed_missing} "
            f"(allowed={sorted(allowed_missing)})"
        )
    return {
        "source_path": src_path,
        "format": src_fmt,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "loaded_keys": len(planner_sd),
    }


def _compute_planner_mode_entropy(planner: Phase5V6ReasoningPlanner) -> float:
    probs = planner.micro_flow_head.branch_load_ema.detach().float().clamp(min=1e-6)
    probs = probs / probs.sum().clamp(min=1e-6)
    return float(-(probs * torch.log(probs)).sum().item())


def _save_resume_ckpt_v6(
    resume_path: str,
    step: int,
    max_steps: int,
    planner: Phase5V6ReasoningPlanner,
    optimizer: torch.optim.Optimizer,
    thresholds: Dict[str, float],
    history: List[Dict[str, float]],
    eval_milestones: List[Dict[str, Any]],
    elapsed_s: float,
    py_rng: random.Random,
    device: torch.device,
    py_rng_state_override: Optional[Any] = None,
) -> None:
    _sync_if_cuda(device)
    assert_colab_drive_mounted(resume_path)
    os.makedirs(os.path.dirname(resume_path) or ".", exist_ok=True)
    py_state = py_rng.getstate() if py_rng_state_override is None else py_rng_state_override
    rng_state: Dict[str, Any] = {
        "device_type": device.type,
        "cpu_rng_state": torch.get_rng_state(),
        "py_rng_state": py_state,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        rng_state["cuda_rng_state"] = torch.cuda.get_rng_state(device)

    cfg = planner.get_config()
    cfg.update(thresholds)

    tmp_path = f"{resume_path}.tmp"
    torch.save(
        {
            "step": int(step),
            "max_steps": int(max_steps),
            "planner_state_dict": {k: v.detach().cpu() for k, v in planner.state_dict().items()},
            "optimizer_state_dict": _move_state_to_cpu(optimizer.state_dict()),
            "config": cfg,
            "need_think_threshold": float(thresholds["need_think_threshold"]),
            "think_stop_threshold": float(thresholds["think_stop_threshold"]),
            "beat_stop_threshold": float(thresholds["beat_stop_threshold"]),
            "turn_stop_threshold": float(thresholds["turn_stop_threshold"]),
            "history": history,
            "eval_milestones": eval_milestones,
            "elapsed_s": float(elapsed_s),
            "py_rng_state": py_state,
            "rng_state": rng_state,
        },
        tmp_path,
    )
    os.replace(tmp_path, resume_path)


def train_phase5_v6_reasoning(
    planner: Phase5V6ReasoningPlanner,
    left_bundle: Dict[str, Any],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    sampler: DualSourceReasoningSamplerV6,
    cal_enc: Dict[str, Any],
    val_enc: Dict[str, Any],
    cl_prompts: List[Dict[str, Any]],
    whitener_info: Dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Train `Phase5V6ReasoningPlanner` with BF16 AMP, grad_accum, 500-step atomic resume & milestone evals."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    grad_accum = max(1, int(args.grad_accum))
    max_steps = max(1, int(args.max_steps))
    optimizer = torch.optim.AdamW(
        planner.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        betas=(0.9, 0.98),
        eps=1e-6,
    )
    amp_ctx, amp_dtype = _get_train_amp_context(device, use_bf16=bool(args.bf16))
    py_rng = random.Random(int(args.seed))

    left_g_mean = left_bundle["stats"]["g_mean"].detach().to(device=device, dtype=torch.float32)
    left_g_std = left_bundle["stats"]["g_std"].detach().to(device=device, dtype=torch.float32)

    resume_path = os.path.join(args.out_dir, "resume_phase5_v6_reasoning.pt")
    start_step = 0
    history: List[Dict[str, float]] = []
    eval_milestones: List[Dict[str, Any]] = []
    elapsed_prior_s = 0.0
    thresholds: Dict[str, float] = {
        "need_think_threshold": 0.50,
        "think_stop_threshold": 0.50,
        "beat_stop_threshold": 0.50,
        "turn_stop_threshold": 0.50,
    }

    if bool(args.auto_resume) and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        planner.load_state_dict(ckpt["planner_state_dict"], strict=True)
        # Re-enforce bit-exact #098 Left-Brain coordinate lock after loading checkpoint
        planner.whitener.g_mean.copy_(left_g_mean)
        planner.whitener.g_std.copy_(left_g_std)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        history = list(ckpt.get("history", []))
        eval_milestones = list(ckpt.get("eval_milestones", []))
        elapsed_prior_s = float(ckpt.get("elapsed_s", 0.0))
        for tk in list(thresholds.keys()):
            thresholds[tk] = float(ckpt.get(tk, thresholds[tk]))

        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict):
            if "py_rng_state" in rng_state:
                py_rng.setstate(rng_state["py_rng_state"])
            if rng_state.get("device_type") == device.type:
                if "cpu_rng_state" in rng_state:
                    torch.set_rng_state(rng_state["cpu_rng_state"].cpu().to(torch.uint8))
                if (
                    device.type == "cuda"
                    and "cuda_rng_state" in rng_state
                    and torch.cuda.is_available()
                ):
                    torch.cuda.set_rng_state(
                        rng_state["cuda_rng_state"].cpu().to(torch.uint8), device
                    )
        elif "py_rng_state" in ckpt:
            py_rng.setstate(ckpt["py_rng_state"])
        print(
            f"[RESUME] Loaded resume_phase5_v6_reasoning.pt from step {start_step}/{max_steps} "
            f"(amp={amp_dtype}, thresholds={thresholds})",
            flush=True,
        )
    elif getattr(args, "warm_start_v6_ckpt", None):
        ws_info = load_warm_start_v6_weights(planner, str(args.warm_start_v6_ckpt))
        # Re-enforce bit-exact Left-Brain whitening coordinate lock after warm-start
        planner.whitener.g_mean.copy_(left_g_mean)
        planner.whitener.g_std.copy_(left_g_std)
        print(
            f"[WARM_START] Loaded {ws_info['source_path']} ({ws_info['format']}, "
            f"loaded={ws_info['loaded_keys']}, missing={ws_info['missing_keys']}, unexpected=[])",
            flush=True,
        )

    milestone_set = _parse_milestone_steps(getattr(args, "milestone_steps", ""))
    planner.train()
    last_eval_payload: Optional[Dict[str, Any]] = eval_milestones[-1] if eval_milestones else None
    t0 = time.perf_counter()
    t_win = t0
    win_steps = 0

    latest_consumed_py_rng_state = py_rng.getstate()
    prefetcher: Optional[BatchPrefetcher] = None
    if start_step < max_steps:
        prefetcher = BatchPrefetcher(
            sampler=sampler,
            batch_size=int(args.batch_size),
            py_rng=py_rng,
            num_workers=int(args.prefetch_workers),
            prefetch_batches=int(args.prefetch_batches),
        )

    try:
        for step in range(start_step + 1, max_steps + 1):
            cur_lr = _warmup_cosine_lr(
                step - 1,
                max_steps,
                float(args.lr),
                float(args.min_lr),
                int(args.warmup_steps),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            acc_metrics: Dict[str, float] = {}
            for _ in range(grad_accum):
                assert prefetcher is not None
                raw_batch, latest_consumed_py_rng_state = prefetcher.next_batch()
                enc_batch = encode_reasoning_batch(
                    encoder=encoder,
                    whitener=planner.whitener,
                    batch=raw_batch,
                    pad_id=pad_id,
                    device=device,
                    use_bf16=bool(args.bf16),
                )
                with amp_ctx:
                    loss, metrics = planner.compute_loss(
                        prompt_beat_z_raw=enc_batch["prompt_beat_z_raw"],
                        prompt_beat_role=enc_batch["prompt_beat_role"],
                        prompt_beat_mask=enc_batch["prompt_beat_mask"],
                        need_think=enc_batch["need_think"],
                        think_beat_z_raw=enc_batch["think_beat_z_raw"],
                        think_beat_valid=enc_batch["think_beat_valid"],
                        ans_sent_macro_z_raw=enc_batch["ans_sent_macro_z_raw"],
                        ans_sent_valid=enc_batch["ans_sent_valid"],
                        ans_beat_z_raw=enc_batch["ans_beat_z_raw"],
                        ans_beat_valid=enc_batch["ans_beat_valid"],
                        ctx_z_raw=enc_batch["ctx_z_raw"],
                        knowledge_pool=enc_batch["knowledge_pool"],
                        ans_beat_target_ids=enc_batch["ans_beat_target_ids"],
                        ans_beat_target_mask=enc_batch["ans_beat_target_mask"],
                        scheduled_cavity_rollout_prob=float(args.scheduled_cavity_rollout_prob),
                        vocab_size=int(encoder.vocab_size),
                        turn_ends_at_last_sent=enc_batch["turn_ends_at_last_sent"],
                        prompt_micro_z_raw=enc_batch["prompt_micro_z_raw"],
                        prompt_micro_role=enc_batch["prompt_micro_role"],
                        prompt_micro_mask=enc_batch["prompt_micro_mask"],
                    )
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(
                        f"Non-finite loss at step {step}: {float(loss.detach().item())}"
                    )
                (loss / float(grad_accum)).backward()
                for mk, mv in metrics.items():
                    acc_metrics[mk] = acc_metrics.get(mk, 0.0) + float(mv) / float(grad_accum)

            torch.nn.utils.clip_grad_norm_(planner.parameters(), float(args.grad_clip))
            optimizer.step()
            win_steps += 1

            if step in (1, 50) or (step % 100 == 0) or (step == max_steps):
                _sync_if_cuda(device)
                now = time.perf_counter()
                elapsed_now = elapsed_prior_s + float(now - t0)
                steps_per_s = float(win_steps) / max(float(now - t_win), 1e-6)
                mode_ent = _compute_planner_mode_entropy(planner)
                row = {
                    "step": float(step),
                    "lr": float(cur_lr),
                    "steps_per_s": steps_per_s,
                    "elapsed_s": elapsed_now,
                    "mode_ent": mode_ent,
                }
                row.update(acc_metrics)
                history.append(row)
                sgs_tag = (
                    f" sgs={row.get('loss_soft_gs', 0.0):.4f}(a={row.get('soft_gs_alpha', 0.0):.3f})"
                    if planner.use_soft_gs
                    else ""
                )
                print(
                    f"[p5_v6] step {step}/{max_steps} | total={row['loss_total']:.4f} "
                    f"mic_f={row['loss_micro_flow']:.4f} mac_f={row['loss_macro_flow']:.4f} "
                    f"nt={row['loss_need_think']:.4f} ptr={row['loss_ptr']:.4f} "
                    f"gate={row['loss_ptr_gate']:.4f} pi={row['ptr_pi_mean']:.3f} "
                    f"sel={row['loss_selector']:.4f}{sgs_tag} H={mode_ent:.3f} "
                    f"lr={cur_lr:.2e} {steps_per_s:.2f} st/s ({elapsed_now:.1f}s)",
                    flush=True,
                )
                t_win = now
                win_steps = 0

            # Save resume checkpoint BEFORE periodic eval so an eviction during eval never loses computed steps (#128 lesson).
            if int(args.save_every) > 0 and (
                (step % int(args.save_every) == 0) or (step == max_steps)
            ):
                _save_resume_ckpt_v6(
                    resume_path=resume_path,
                    step=step,
                    max_steps=max_steps,
                    planner=planner,
                    optimizer=optimizer,
                    thresholds=thresholds,
                    history=history,
                    eval_milestones=eval_milestones,
                    elapsed_s=elapsed_prior_s + float(time.perf_counter() - t0),
                    py_rng=py_rng,
                    device=device,
                    py_rng_state_override=latest_consumed_py_rng_state,
                )

            eval_ev = int(args.eval_every)
            is_eval_step = (
                (step in milestone_set)
                or (eval_ev > 0 and (step % eval_ev == 0))
                or (step == max_steps)
            )
            if is_eval_step:
                elapsed_now = elapsed_prior_s + float(time.perf_counter() - t0)
                ev_payload = run_milestone_eval_v6(
                    step=step,
                    planner=planner,
                    left_bundle=left_bundle,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    cal_enc=cal_enc,
                    val_enc=val_enc,
                    cl_prompts=cl_prompts,
                    sampler=sampler,
                    whitener_info=whitener_info,
                    prior_milestones=eval_milestones,
                    args=args,
                    elapsed_s=elapsed_now,
                    device=device,
                )
                eval_milestones.append(ev_payload)
                last_eval_payload = ev_payload
                for tk in list(thresholds.keys()):
                    thresholds[tk] = float(ev_payload[tk])
                planner.train()
                t_win = time.perf_counter()
                win_steps = 0
    finally:
        if prefetcher is not None:
            prefetcher.close()

    total_elapsed = elapsed_prior_s + float(time.perf_counter() - t0)
    if last_eval_payload is None or int(last_eval_payload.get("step", -1)) != max_steps:
        ev_payload = run_milestone_eval_v6(
            step=max_steps,
            planner=planner,
            left_bundle=left_bundle,
            encoder=encoder,
            tokenizer=tokenizer,
            cal_enc=cal_enc,
            val_enc=val_enc,
            cl_prompts=cl_prompts,
            sampler=sampler,
            whitener_info=whitener_info,
            prior_milestones=eval_milestones,
            args=args,
            elapsed_s=total_elapsed,
            device=device,
        )
        eval_milestones.append(ev_payload)
        last_eval_payload = ev_payload
        for tk in list(thresholds.keys()):
            thresholds[tk] = float(ev_payload[tk])

    planner.eval()
    return {
        "history": history,
        "eval_milestones": eval_milestones,
        "final_eval": last_eval_payload,
        "thresholds": thresholds,
        "train_seconds": float(total_elapsed),
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    assert_colab_drive_mounted(args.out_dir)
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = CharTokenizer()
    pad_id = int(tokenizer.pad_token_id)
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder: HolographicCharEncoderV3CUDA = p1_bundle["encoder"]
    left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)
    pca_basis = attach_p4_pca_basis_if_present(left_bundle, args.p4_ckpt, device)
    pca_src = args.p4_ckpt
    if pca_basis is None and getattr(args, "pca_basis_path", None):
        pb_path = str(args.pca_basis_path)
        if not os.path.isfile(pb_path):
            raise FileNotFoundError(f"--pca_basis_path not found: {pb_path}")
        pca_basis = PrincipalSubspaceBasis.load(pb_path, device=device)
        left_bundle["pca"] = pca_basis
        pca_src = pb_path
    if pca_basis is not None:
        k_log = min(128, int(pca_basis.d_z))
        evr_k = float(pca_basis.evr_cumsum[k_log - 1].item())
        print(
            f"[P4_PCA] Loaded pca.* from {pca_src} (d_z={pca_basis.d_z}, "
            f"EVR@{k_log}={evr_k * 100:.1f}%, eval_coarse_proj_k={args.eval_coarse_proj_k})",
            flush=True,
        )
    attach_v46_cartridge_if_configured(left_bundle, args, device)

    sampler = DualSourceReasoningSamplerV6(
        tokenizer=tokenizer,
        omni_jsonl_path=args.omni_jsonl_path,
        val_corpus_path=args.val_corpus_path,
        cot_jsonl_path=args.cot_jsonl,
        cot_mix_ratio=args.cot_mix_ratio,
        mix_50k_prob=args.mix_50k_prob,
        base_zh_oversample=args.base_zh_oversample,
        max_prompt_beats=args.max_prompt_beats,
        max_prompt_micro_beats=args.max_prompt_micro_beats,
        max_think_beats=args.max_think_beats,
        max_sentences=args.max_sentences,
        max_beats_per_sent=args.max_beats_per_sent,
        max_kb_spans=args.max_kb_spans,
        kb_span_tokens=args.kb_span_tokens,
        target_chunk_tokens=args.target_chunk_tokens,
        max_chunk_tokens=args.max_chunk_tokens,
        max_sent_chars=args.max_sent_chars,
        max_ctx_len=args.max_ctx_len,
        max_active_len=args.max_active_len,
        max_train_rows=args.max_train_rows,
        max_cot_rows=args.max_cot_rows,
        seed=args.seed,
        use_bilingual_chunker=bool(args.use_bilingual_chunker),
    )
    print(
        f"[DATA] omni={len(sampler.omni_pairs)} (zh={len(sampler.omni_zh_idx)}, en={len(sampler.omni_en_idx)}) | "
        f"50k={len(sampler.train_50k_pairs)} (chained={len(sampler.train_50k_chained_pairs)}) | "
        f"cot={len(sampler.cot_records)} (zh={sampler.cot_zh_count}, en={sampler.cot_en_count}, mix={sampler.cot_mix_ratio:.2f}) | "
        f"val={len(sampler.val_recs)} | dedup_removed={sampler.dedup_removed}",
        flush=True,
    )

    planner = Phase5V6ReasoningPlanner(
        backbone_mode=str(args.backbone_mode),
        d_z=int(encoder.z_dim),
        d_model=int(args.d_model),
        cond_dim=int(args.cond_dim),
        principal_rank=int(args.principal_rank),
        num_modes=int(args.num_modes),
        num_macro_layers=int(args.num_macro_layers),
        num_micro_layers=int(args.num_micro_layers),
        num_flow_layers=int(args.num_flow_layers),
        train_ode_steps=int(args.train_ode_steps),
        max_beats_per_sent=max(16, int(args.max_beats_per_sent)),
        max_think_beats=max(8, int(args.max_think_beats)),
        deltanet_heads=int(args.deltanet_heads),
        deltanet_d_k=int(args.deltanet_d_k),
        deltanet_d_v=int(args.deltanet_d_v),
        deltanet_ffn_mult=float(args.deltanet_ffn_mult),
        use_fuel_gauge=True,
        d_sel=int(args.d_sel),
        d_ptr=int(args.d_ptr),
        copy_snap_threshold=float(args.copy_snap_threshold),
        pure_scalar_gate=bool(args.pure_scalar_gate),
        use_soft_gs=bool(args.use_soft_gs),
        soft_gs_alpha_max=float(args.soft_gs_alpha_max),
        soft_gs_alpha_init_logit=float(args.soft_gs_alpha_init_logit),
        soft_gs_loss_weight=float(args.soft_gs_loss_weight),
        a_ids_min_floor_spans=int(args.a_ids_min_floor_spans),
        use_bilingual_chunker=bool(args.use_bilingual_chunker),
        max_en_chunk_tokens=max(12, int(args.max_chunk_tokens)),
        ans_copy_hi_thresh=float(args.ans_copy_hi_thresh),
        ans_copy_lo_thresh=float(args.ans_copy_lo_thresh),
        ans_copy_margin_thresh=(
            None if args.ans_copy_margin_thresh is None else float(args.ans_copy_margin_thresh)
        ),
    ).to(device)
    n_params = sum(p.numel() for p in planner.parameters())
    print(
        f"[MODEL] Phase5V6ReasoningPlanner mode={planner.backbone_mode} pure_scalar_gate={planner.pure_scalar_gate} "
        f"use_soft_gs={planner.use_soft_gs} floor_spans={planner.a_ids_min_floor_spans} "
        f"bilingual_chunker={planner.use_bilingual_chunker} "
        f"ans_ptr=({planner.ans_copy_hi_thresh}/{planner.ans_copy_lo_thresh}/m={planner.ans_copy_margin_thresh}) "
        f"d_model={planner.d_model} layers={planner.num_macro_layers}/{planner.num_micro_layers}/{planner.num_flow_layers} "
        f"params={n_params:,} ({n_params / 1e6:.2f}M)",
        flush=True,
    )

    whitener_info = calibrate_or_load_whitener_v6(
        whitener=planner.whitener,
        left_bundle=left_bundle,
        sampler=sampler,
        encoder=encoder,
        pad_id=pad_id,
        out_dir=args.out_dir,
        principal_stats_samples=int(args.principal_stats_samples),
        batch_size=int(args.batch_size),
        device=device,
        seed=int(args.seed),
        use_bf16=bool(args.bf16),
    )
    print(
        f"[WHITENER] Frozen #098 Left-Brain lock OK | Principal-{planner.principal_rank} "
        f"EVR={whitener_info['explained_var_ratio']*100:.1f}% "
        f"PR={whitener_info['participation_ratio']:.2f} "
        f"ortho_err={whitener_info['ortho_max_err']:.2e}",
        flush=True,
    )

    n_cal = min(64, max(4, int(args.eval_val_chains) // 2))
    cal_raw = sampler.sample_batch(n_cal, random.Random(int(args.seed) + 7101))
    cal_enc = encode_reasoning_batch(
        encoder, planner.whitener, cal_raw, pad_id, device, use_bf16=bool(args.bf16)
    )

    val_raw_batch = _build_val_eval_batch_v6(sampler.val_recs, sampler, args)
    val_enc = encode_reasoning_batch(
        encoder, planner.whitener, val_raw_batch, pad_id, device, use_bf16=bool(args.bf16)
    )
    cl_prompts = _select_stratified_val_closed_loop_prompts(
        sampler.val_recs,
        tokenizer,
        n_prompts=int(args.eval_closed_loop_prompts),
        use_bilingual_chunker=bool(args.use_bilingual_chunker),
        max_chunk_tokens=int(args.max_chunk_tokens),
    )

    tr_res = train_phase5_v6_reasoning(
        planner=planner,
        left_bundle=left_bundle,
        encoder=encoder,
        tokenizer=tokenizer,
        sampler=sampler,
        cal_enc=cal_enc,
        val_enc=val_enc,
        cl_prompts=cl_prompts,
        whitener_info=whitener_info,
        args=args,
        device=device,
    )
    final_eval = tr_res["final_eval"]
    thresholds = tr_res["thresholds"]

    extra_cfg: Dict[str, Any] = {
        "task": "train_phase5_v6_reasoning_111",
        "num_parameters": int(n_params),
        "need_think_threshold": float(thresholds["need_think_threshold"]),
        "think_stop_threshold": float(thresholds["think_stop_threshold"]),
        "beat_stop_threshold": float(thresholds["beat_stop_threshold"]),
        "turn_stop_threshold": float(thresholds["turn_stop_threshold"]),
        "p1_ckpt": str(args.p1_ckpt),
        "p4_ckpt": str(args.p4_ckpt),
        "p4_format": str(left_bundle["format"]),
        "v46_adapters_path": getattr(args, "v46_adapters_path", None),
        "v46_cartridge_dir": getattr(args, "v46_cartridge_dir", None),
        "v46_zh_k128_mode": str(getattr(args, "v46_zh_k128_mode", "exact")),
        "cot_mix_ratio": float(args.cot_mix_ratio),
        "mix_50k_prob": float(args.mix_50k_prob),
        "base_zh_oversample": float(args.base_zh_oversample),
        "max_steps": int(args.max_steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(args.warmup_steps),
        "dedup_removed": int(sampler.dedup_removed),
        "principal_explained_var_ratio": float(whitener_info["explained_var_ratio"]),
        "principal_participation_ratio": float(whitener_info["participation_ratio"]),
        "final_eval": {
            "step": final_eval["step"],
            "val_latent": final_eval["val_latent"],
            "val_closed_loop": final_eval["val_closed_loop"],
        },
    }
    sf_path, cfg_path = export_phase5_v6_safetensors(
        planner=planner,
        out_dir=args.out_dir,
        stem="phase5_v6_reasoning_1p6m",
        extra_config=extra_cfg,
    )

    report: Dict[str, Any] = {
        "task": "train_phase5_v6_reasoning_111",
        "backbone_mode": planner.backbone_mode,
        "pure_scalar_gate": bool(planner.pure_scalar_gate),
        "num_parameters": int(n_params),
        "device": str(device),
        "p1_ckpt": args.p1_ckpt,
        "p4_ckpt": args.p4_ckpt,
        "val_corpus_source": sampler.val_corpus_source,
        "omni_jsonl_path": args.omni_jsonl_path,
        "cot_jsonl": args.cot_jsonl,
        "n_omni_pairs": len(sampler.omni_pairs),
        "n_train_50k_pairs": len(sampler.train_50k_pairs),
        "n_cot_records": len(sampler.cot_records),
        "n_val_recs": len(sampler.val_recs),
        "dedup_removed": int(sampler.dedup_removed),
        "whitener_info": whitener_info,
        "thresholds": thresholds,
        "args": vars(args),
        "train_seconds": float(tr_res["train_seconds"]),
        "history": tr_res["history"],
        "eval_milestones": tr_res["eval_milestones"],
        "final_eval": final_eval,
        "safetensors_path": sf_path,
        "config_path": cfg_path,
    }

    report_json_path = os.path.join(args.out_dir, "phase5_v6_reasoning_report.json")
    report_md_path = os.path.join(args.out_dir, "phase5_v6_reasoning_report.md")
    _atomic_write_json(report_json_path, report)
    _atomic_write_text(
        report_md_path,
        format_phase5_v6_markdown(
            final_eval,
            tr_res["eval_milestones"],
            whitener_info,
            title="Phase 5 v6 Pure-Linear 70M Reasoning Right-Brain Final Report (#111)",
        ),
    )
    print(
        f"[DONE] Report: {report_json_path}, {report_md_path} | Weights: {sf_path}, {cfg_path}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
