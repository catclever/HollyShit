#!/usr/bin/env python3
"""Semi-Parallel Symmetry-Breaking LoRA Wrapper for Frozen #098 SimplexFlowBrocaV43 (Task #142).

Implements three controlled LoRA (`r=16, alpha=16.0`) symmetry-breaking topologies on top of
100% frozen `#098` `SimplexFlowBrocaV43` + frozen `AnchorV4ChunkLengthPredictor`:

  - `None` / `"s0_frozen098"`:
      All LoRA adapters inactive (`set_active_adapter(None)`), restoring bit-exact `#098`.
  - `"w0_scattered"`:
      Control LoRA trained with `#098`'s standard scattered random-ratio Mask-Predict objective
      (`full_mask_prob=0.30, locked_corrupt_prob=0.12, stutter_weight=2.0`) and 4-round scattered
      revisable sampling. Isolates domain-adaptation lift from topological symmetry breaking.
  - `"w1_blockwave_3x4"`:
      Semi-autoregressive 3-wave contiguous block flow (`[0:4)`, `[4:8)`, `[8:L)`) with `25%`
      prefix dropout/corruption during training (`12.5%` dropped to unlocked + `12.5%` corrupted
      to random token `!= tgt_ids` to block `#092` causal AR posterior collapse) and fresh
      Gaussian noise reset (`warm_start_t = 0.0`) on unlocked slots at the start of every wave,
      with RFC 3629 UTF-8 Viterbi boundary alignment so multi-byte sequences are never sheared.
  - `"w2_anchorglue_2wave"`:
      2-wave Content-Anchor -> Parallel-Glue topology with an isolated `w2_anchor_salience_head`
      (`nn.Linear(d_flow, 1)`). Wave 0 predicts global content anchors (digits/entities/rare CJK
      spaced by `min_spacing >= 2`); Wave 1 resets all unlocked function-word/glue slots to fresh
      Gaussian noise (`warm_start_t = 0.0`), pins Wave-0 content anchors, and fills in all glue
      slots simultaneously in one 6-step Simplex ODE pass.

Strict Guardrails (#120, #131, #139):
  - 100% frozen base `#098` weights (`requires_grad=False`) and frozen `length_predictor`.
  - ZERO edits to `SimplexFlowBrocaV43` or any existing tracked file.
  - ZERO `.index_copy_`, ZERO `.double()` / `float64`, ZERO coupled `.to(device=..., dtype=...)`,
    ZERO unconditional `non_blocking=True`.
"""

from __future__ import annotations

import functools
import math
import os
from typing import AbstractSet, Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import (
    SimplexFlowBrocaV43,
    _compute_rarity_pointer_loss,
    _is_ascii_word_id,
    _sample_corrupt_ids,
)
from model.phase4_v43_utf8_utils import decode_simplex_utf8_viterbi
from model.phase4_v46_cartridge_left_brain import (
    DEFAULT_BLOCK_TARGETS,
    DEFAULT_TOP_TARGETS,
    LoRALinear,
    inject_lora,
)
from training.core.char_tokenizer import CharTokenizer

__all__ = [
    "ARM_S0_FROZEN",
    "ARM_W0_SCATTERED",
    "ARM_W1_BLOCKWAVE",
    "ARM_W2_ANCHORGLUE",
    "LORA_ADAPTER_ARMS",
    "VALID_ARM_MODES",
    "ZH_FUNCTION_AND_PUNCT_CHARS",
    "is_utf8_cont_byte",
    "is_utf8_lead_byte",
    "group_utf8_char_units",
    "build_zh_function_stoplist_ids",
    "extract_content_anchor_mask",
    "SemiParallelLoRABrocaV1",
]

ARM_S0_FROZEN = "s0_frozen098"
ARM_W0_SCATTERED = "w0_scattered"
ARM_W1_BLOCKWAVE = "w1_blockwave_3x4"
ARM_W2_ANCHORGLUE = "w2_anchorglue_2wave"

LORA_ADAPTER_ARMS: Tuple[str, ...] = (
    ARM_W0_SCATTERED,
    ARM_W1_BLOCKWAVE,
    ARM_W2_ANCHORGLUE,
)
VALID_ARM_MODES: Tuple[Optional[str], ...] = (
    None,
    ARM_S0_FROZEN,
    ARM_W0_SCATTERED,
    ARM_W1_BLOCKWAVE,
    ARM_W2_ANCHORGLUE,
)

ZH_FUNCTION_AND_PUNCT_CHARS: str = (
    "的了是在有和与及或而但把被将对从向为以之等个种这那你我他她它人们"
    "也都很更最不没无非可要会能应让给于着过呢吗吧啊"
    "地得就还只又并却则"
    "，。、：；？！（）“”‘’《》【】—… -:"
    "\t\n\r,.;?!()[]{}\"'/_+=<>|~·「」『』〈〉"
)


def is_utf8_cont_byte(tid: int) -> bool:
    """Return True iff CharTokenizer token ID is a raw UTF-8 continuation byte (`128..191`)."""
    t = int(tid)
    return 128 <= t <= 191


def is_utf8_lead_byte(tid: int) -> bool:
    """Return True iff CharTokenizer token ID is a raw UTF-8 multi-byte lead byte (`192..247`)."""
    t = int(tid)
    return 192 <= t <= 247


def group_utf8_char_units(row_ids: Sequence[int], valid_len: int) -> List[Tuple[int, int]]:
    """Partition `row_ids[:valid_len]` into indivisible `(start, end)` UTF-8 character units.

    Any raw UTF-8 multi-byte lead byte (`192..247`) is grouped together with its contiguous
    continuation bytes (`128..191`, up to 1/2/3 bytes per RFC 3629) so multi-byte characters
    are never sheared mid-sequence by block boundaries, prefix dropout, or anchor selection.
    """
    limit = min(max(0, int(valid_len)), len(row_ids))
    units: List[Tuple[int, int]] = []
    j = 0
    while j < limit:
        tid = int(row_ids[j])
        if 192 <= tid <= 247:
            max_cont = 1 if tid < 224 else (2 if tid < 240 else 3)
            end = j + 1
            while end < limit and (end - (j + 1)) < max_cont and (128 <= int(row_ids[end]) <= 191):
                end += 1
            units.append((j, end))
            j = end
        else:
            units.append((j, j + 1))
            j += 1
    return units


def _group_joint_utf8_units(
    ids_a: Sequence[int],
    ids_b: Sequence[int],
    limit: int,
) -> List[Tuple[int, int]]:
    """Partition `[0, limit)` into minimal spans closed under UTF-8 units of BOTH `ids_a` and `ids_b`."""
    lim = min(max(0, int(limit)), len(ids_a), len(ids_b))
    if lim <= 0:
        return []
    bounds_a = {e for _, e in group_utf8_char_units(ids_a, lim)}
    bounds_b = {e for _, e in group_utf8_char_units(ids_b, lim)}
    shared_ends = sorted(bounds_a.intersection(bounds_b))
    if not shared_ends or shared_ends[-1] != lim:
        shared_ends.append(lim)
    out: List[Tuple[int, int]] = []
    prev = 0
    for e in shared_ends:
        if e > prev:
            out.append((prev, e))
            prev = e
    return out


@functools.lru_cache(maxsize=1)
def _default_zh_stoplist_bundle() -> Tuple[FrozenSet[int], FrozenSet[Tuple[int, ...]]]:
    tok = CharTokenizer()
    return _build_zh_stoplist_bundle_with_tok(tok)


def _build_zh_stoplist_bundle_with_tok(
    tokenizer: Any,
) -> Tuple[FrozenSet[int], FrozenSet[Tuple[int, ...]]]:
    single_ids: set[int] = {256, 257, 258, 259}
    for attr in ("pad_token_id", "unk_token_id", "bos_token_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            single_ids.add(int(val))

    # All non-alphanumeric ASCII bytes (0..127) belong to whitespace/punctuation/control stoplist
    for b in range(128):
        if not _is_ascii_word_id(b):
            single_ids.add(b)

    multi_seqs: set[Tuple[int, ...]] = set()
    for ch in ZH_FUNCTION_AND_PUNCT_CHARS:
        ids = [int(x) for x in tokenizer.encode(ch, add_special_tokens=False)]
        if len(ids) == 1:
            tid = ids[0]
            if not (128 <= tid <= 255):
                single_ids.add(tid)
        elif len(ids) > 1:
            multi_seqs.add(tuple(ids))
    return frozenset(single_ids), frozenset(multi_seqs)


def build_zh_function_stoplist_ids(tokenizer: Optional[Any] = None) -> FrozenSet[int]:
    """Build Chinese function-word, punctuation & special-token ID stoplist for `CharTokenizer`."""
    if tokenizer is None:
        return _default_zh_stoplist_bundle()[0]
    return _build_zh_stoplist_bundle_with_tok(tokenizer)[0]


def _select_spaced_utf8_units(
    scored_units: Sequence[Tuple[int, int, float]],
    k_anc: int,
    valid_len: int,
    min_spacing: int = 2,
) -> List[Tuple[int, int]]:
    """Greedily select `k_anc` anchor slots enforcing `min_spacing` first, relaxing only if needed."""
    if k_anc <= 0 or valid_len <= 0 or not scored_units:
        return []

    ranked = sorted(scored_units, key=lambda item: (-float(item[2]), int(item[0])))
    selected: List[Tuple[int, int]] = []
    locked_slots = 0
    init_gap = max(0, int(min_spacing) - 1)

    def _can_place(s: int, e: int, gap: int) -> bool:
        for s_sel, e_sel in selected:
            if not (e_sel + gap <= s or e + gap <= s_sel):
                return False
        return True

    def _fits_budget(u_len: int) -> bool:
        if locked_slots >= k_anc:
            return False
        if u_len <= 1:
            return (locked_slots + 1) <= k_anc
        # Keep multi-byte UTF-8 units intact even when u_len > 1
        return locked_slots == 0 or (locked_slots + u_len) < valid_len

    for cur_gap in range(init_gap, -1, -1):
        if locked_slots >= k_anc:
            break
        for s, e, _ in ranked:
            if locked_slots >= k_anc:
                break
            if (s, e) in selected:
                continue
            u_len = int(e - s)
            if u_len <= 0 or not _fits_budget(u_len):
                continue
            if _can_place(s, e, cur_gap):
                selected.append((s, e))
                locked_slots += u_len

    selected.sort(key=lambda pair: pair[0])
    return selected


def extract_content_anchor_mask(
    tgt_ids: torch.Tensor,
    valid_len: torch.Tensor,
    stoplist_ids_set: Optional[AbstractSet[int]] = None,
    pad_idx: int = 256,
    anchor_frac: float = 0.35,
    min_spacing: int = 2,
) -> torch.Tensor:
    """Extract spaced content-word anchor boolean mask `(B, L_cap)` preserving UTF-8 byte units.

    Scoring per valid character unit in `[0, l_b)`:
      - `-10.0` for `stoplist_ids_set` / `pad_idx` / special IDs (`256..259`).
      - `+3.0 + (-log((count + 1.0) / total_valid))` for ASCII alphanumeric (`0-9, A-Z, a-z`).
      - `-log((count + 1.0) / total_valid)` for non-stoplist content CJK tokens (`>= 257`) and
        indivisible multi-byte UTF-8 OOV character units (`192..247` + `128..191`).
      - `-5.0` for any remaining non-alphanumeric raw byte.
    """
    if tgt_ids.ndim != 2:
        raise ValueError(f"Expected tgt_ids shape (B, L_cap), got {tuple(tgt_ids.shape)}")
    bsz, l_cap = int(tgt_ids.size(0)), int(tgt_ids.size(1))
    device = tgt_ids.device
    if bsz == 0 or l_cap == 0:
        return torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)

    if stoplist_ids_set is None:
        stoplist, multi_stop = _default_zh_stoplist_bundle()
    else:
        stoplist = stoplist_ids_set
        multi_stop = _default_zh_stoplist_bundle()[1]

    ids_cpu = tgt_ids.detach().long().cpu().tolist()
    lens_cpu = valid_len.detach().long().cpu().clamp(min=0, max=l_cap).tolist()
    pad_i = int(pad_idx)

    tok_counts: Dict[int, int] = {}
    multi_counts: Dict[Tuple[int, ...], int] = {}
    row_units_all: List[List[Tuple[int, int]]] = []
    total_valid_slots = 0

    for b in range(bsz):
        l_b = int(lens_cpu[b])
        total_valid_slots += l_b
        units = group_utf8_char_units(ids_cpu[b], l_b)
        row_units_all.append(units)
        for s, e in units:
            if (e - s) == 1:
                tid = int(ids_cpu[b][s])
                tok_counts[tid] = tok_counts.get(tid, 0) + 1
            else:
                key = tuple(int(x) for x in ids_cpu[b][s:e])
                multi_counts[key] = multi_counts.get(key, 0) + 1

    denom = max(float(total_valid_slots), 2.0)
    anc_cpu = torch.zeros((bsz, l_cap), dtype=torch.bool)

    for b in range(bsz):
        l_b = int(lens_cpu[b])
        if l_b <= 0:
            continue
        k_anc = max(1, min(max(l_b - 1, 1), int(round(float(anchor_frac) * float(l_b)))))
        scored_units: List[Tuple[int, int, float]] = []
        row_b = ids_cpu[b]
        for s, e in row_units_all[b]:
            if (e - s) == 1:
                tid = int(row_b[s])
                if tid == pad_i or (256 <= tid <= 259) or (tid in stoplist):
                    sc = -10.0
                elif _is_ascii_word_id(tid):
                    cnt = float(tok_counts.get(tid, 1))
                    inv_freq = -math.log(min(1.0, (cnt + 1.0) / denom))
                    sc = 3.0 + inv_freq
                elif tid >= 257:
                    cnt = float(tok_counts.get(tid, 1))
                    sc = -math.log(min(1.0, (cnt + 1.0) / denom))
                else:
                    sc = -5.0
            else:
                seq_key = tuple(int(x) for x in row_b[s:e])
                if seq_key in multi_stop:
                    sc = -10.0
                else:
                    cnt = float(multi_counts.get(seq_key, 1))
                    sc = -math.log(min(1.0, (cnt + 1.0) / denom))
            scored_units.append((s, e, sc))

        chosen = _select_spaced_utf8_units(
            scored_units=scored_units,
            k_anc=k_anc,
            valid_len=l_b,
            min_spacing=int(min_spacing),
        )
        for s, e in chosen:
            anc_cpu[b, s:e] = True

    return anc_cpu.to(device=device)


def _sample_utf8_safe_corrupt_ids(
    tgt_ids: torch.Tensor,
    vocab_size: int,
    pad_idx: int,
) -> torch.Tensor:
    """Sample corrupt token IDs `!= tgt_ids` and `!= pad_idx`, avoiding raw UTF-8 bytes `128..259`."""
    v = int(vocab_size)
    if v <= 265:
        return _sample_corrupt_ids(tgt_ids, v, int(pad_idx))
    device = tgt_ids.device
    rand_ids = torch.randint(260, v, tgt_ids.shape, device=device, dtype=torch.long)
    pad_i = int(pad_idx)
    for _ in range(4):
        bad = (rand_ids == tgt_ids) | (rand_ids == pad_i)
        if not bool(bad.any()):
            return rand_ids
        fresh = torch.randint(260, v, tgt_ids.shape, device=device, dtype=torch.long)
        rand_ids = torch.where(bad, fresh, rand_ids)
    bad = (rand_ids == tgt_ids) | (rand_ids == pad_i)
    if bool(bad.any()):
        span = max(1, v - 260)
        shifted = 260 + ((rand_ids - 260 + 1) % span)
        rand_ids = torch.where(bad, shifted, rand_ids)
    return rand_ids


def _compute_w1_utf8_block_cuts(
    row_ids: Sequence[int],
    l_b: int,
    block_size: int = 4,
    max_waves: int = 3,
) -> List[int]:
    """Partition `[0, l_b)` into up to `max_waves` contiguous blocks (`~block_size`) without shearing UTF-8."""
    if l_b <= 0:
        return [0, 0]
    bs = max(1, int(block_size))
    mw = max(1, int(max_waves))
    cuts: List[int] = [0]
    for w in range(1, mw):
        raw_cut = w * bs
        if raw_cut >= l_b:
            break
        adj_cut = raw_cut
        while adj_cut < l_b and is_utf8_cont_byte(int(row_ids[adj_cut])):
            adj_cut += 1
        if adj_cut >= l_b:
            break
        if adj_cut > cuts[-1]:
            cuts.append(adj_cut)
    if cuts[-1] < l_b:
        cuts.append(l_b)
    if len(cuts) < 2:
        cuts.append(l_b)
    return cuts


class SemiParallelLoRABrocaV1(nn.Module):
    """Pluggable 3-Arm Named-LoRA Wrapper over Frozen `#098` `SimplexFlowBrocaV43` (#142)."""

    def __init__(
        self,
        base: SimplexFlowBrocaV43,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        lora_r: int = 16,
        lora_alpha: float = 16.0,
        block_targets: Sequence[str] = DEFAULT_BLOCK_TARGETS,
        top_targets: Sequence[str] = DEFAULT_TOP_TARGETS,
        identical_adapter_init: bool = True,
        stoplist_ids_set: Optional[AbstractSet[int]] = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.length_predictor = length_predictor

        # Freeze 100% of base #098 weights and length_predictor permanently (Graveyard #120)
        for p in self.base.parameters():
            p.requires_grad_(False)
        if self.length_predictor is not None:
            for p in self.length_predictor.parameters():
                p.requires_grad_(False)

        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.block_targets = tuple(block_targets)
        self.top_targets = tuple(top_targets)
        self._stoplist_ids: FrozenSet[int] = (
            frozenset(int(x) for x in stoplist_ids_set)
            if stoplist_ids_set is not None
            else build_zh_function_stoplist_ids()
        )

        self._lora: Dict[str, LoRALinear] = {}
        for name, mod in inject_lora(self.base, self.block_targets, self.top_targets).items():
            self._lora[name] = mod

        for mod in self._lora.values():
            for arm_name in LORA_ADAPTER_ARMS:
                if arm_name not in mod.lora_A:
                    mod.add_adapter(arm_name, r=self.lora_r, alpha=self.lora_alpha)
            if identical_adapter_init:
                with torch.no_grad():
                    a_ref = mod.lora_A[ARM_W0_SCATTERED].detach().clone()
                    b_ref = mod.lora_B[ARM_W0_SCATTERED].detach().clone()
                    for other_arm in (ARM_W1_BLOCKWAVE, ARM_W2_ANCHORGLUE):
                        mod.lora_A[other_arm].copy_(a_ref)
                        mod.lora_B[other_arm].copy_(b_ref)

        base_dev = self.base.vocab_emb.device
        self.w2_anchor_salience_head = nn.Linear(int(self.base.d_flow), 1).to(device=base_dev)

        # Bug Fix / Architecture Note (#142):
        # (1) Problem: `SimplexFlowBrocaV43.forward` computes `valid_gate_logits` via functional
        #     `F.linear(h_f32, self.valid_gate_head.weight.float(), ...)` without invoking
        #     `self.valid_gate_head.__call__`, so a hook on `valid_gate_head` would never fire.
        # (2) Resolution: Attach the lightweight forward hook to `self.base.final_norm` ONLY while
        #     `"w2_anchorglue_2wave"` is active, capturing `output.float()` (`== h_f32`) with full
        #     autograd graph intact during W2 training and removing the hook completely in all
        #     other modes (`None` / `S0`, `W0`, `W1`).
        # (3) Caveat: Always clear `self._last_h_f32` after consuming it so no stale autograd graph
        #     reference lingers across steps.
        self._final_norm_hook_handle: Optional[Any] = None
        self._last_h_f32: Optional[torch.Tensor] = None
        self.arm_mode: Optional[str] = None
        self.set_arm_mode(None)

    # ------------------------------------------------------------------
    # SimplexFlowBrocaV43 drop-in attribute forwarding
    # ------------------------------------------------------------------
    @property
    def d_z(self) -> int:
        return int(self.base.d_z)

    @property
    def d_model(self) -> int:
        return int(self.base.d_model)

    @property
    def d_macro(self) -> int:
        return int(self.base.d_macro)

    @property
    def d_ctx(self) -> int:
        return int(self.base.d_ctx)

    @property
    def d_flow(self) -> int:
        return int(self.base.d_flow)

    @property
    def d_ptr(self) -> int:
        return int(self.base.d_ptr)

    @property
    def n_layers(self) -> int:
        return int(self.base.n_layers)

    @property
    def n_heads(self) -> int:
        return int(self.base.n_heads)

    @property
    def vocab_size(self) -> int:
        return int(self.base.vocab_size)

    @property
    def max_beats(self) -> int:
        return int(self.base.max_beats)

    @property
    def num_sem_slots(self) -> int:
        return int(self.base.num_sem_slots)

    @property
    def simplex_gamma(self) -> float:
        return float(self.base.simplex_gamma)

    @property
    def simplex_tau(self) -> float:
        return float(self.base.simplex_tau)

    @property
    def vocab_emb(self) -> torch.Tensor:
        return self.base.vocab_emb

    @property
    def tok_emb_unit(self) -> torch.Tensor:
        return self.base.tok_emb_unit

    # ------------------------------------------------------------------
    # Hook management & strict adapter mode switching
    # ------------------------------------------------------------------
    def _enable_w2_hook(self) -> None:
        if self._final_norm_hook_handle is None:
            def _capture_final_norm(_mod: nn.Module, _inp: Any, output: torch.Tensor) -> None:
                self._last_h_f32 = output.float()

            self._final_norm_hook_handle = self.base.final_norm.register_forward_hook(
                _capture_final_norm
            )

    def _disable_w2_hook(self) -> None:
        if self._final_norm_hook_handle is not None:
            self._final_norm_hook_handle.remove()
            self._final_norm_hook_handle = None
        self._last_h_f32 = None

    def set_arm_mode(self, mode: Optional[str]) -> None:
        """Activate a specific arm (`None`/`'s0_frozen098'`, `'w0_scattered'`, `'w1_blockwave_3x4'`, `'w2_anchorglue_2wave'`)."""
        norm_mode: Optional[str] = None if (mode is None or mode == ARM_S0_FROZEN) else str(mode)
        if norm_mode not in (None, ARM_W0_SCATTERED, ARM_W1_BLOCKWAVE, ARM_W2_ANCHORGLUE):
            raise ValueError(f"Unsupported arm mode {mode!r}; expected one of {VALID_ARM_MODES}")

        # Freeze every parameter first (base, length_predictor, all LoRAs, W2 salience head)
        for p in self.base.parameters():
            p.requires_grad_(False)
        if self.length_predictor is not None:
            for p in self.length_predictor.parameters():
                p.requires_grad_(False)
        for p in self.w2_anchor_salience_head.parameters():
            p.requires_grad_(False)

        for mod in self._lora.values():
            mod.set_active_adapter(norm_mode)
            if norm_mode is not None and norm_mode in mod.lora_A:
                mod.lora_A[norm_mode].requires_grad_(True)
                mod.lora_B[norm_mode].requires_grad_(True)

        if norm_mode == ARM_W2_ANCHORGLUE:
            for p in self.w2_anchor_salience_head.parameters():
                p.requires_grad_(True)
            self._enable_w2_hook()
        else:
            self._disable_w2_hook()

        self.arm_mode = norm_mode

    def _arm_named_parameters(self, mode: str) -> List[Tuple[str, nn.Parameter]]:
        if mode not in LORA_ADAPTER_ARMS:
            raise ValueError(f"Expected trainable arm in {LORA_ADAPTER_ARMS}, got {mode!r}")
        out: List[Tuple[str, nn.Parameter]] = []
        for name, mod in self._lora.items():
            if mode in mod.lora_A:
                out.append((f"lora.{name}.{mode}.A", mod.lora_A[mode]))
                out.append((f"lora.{name}.{mode}.B", mod.lora_B[mode]))
        if mode == ARM_W2_ANCHORGLUE:
            for k, p in self.w2_anchor_salience_head.named_parameters():
                out.append((f"w2_anchor_salience_head.{k}", p))
        return out

    def trainable_parameters_for_arm(self, mode: str) -> List[nn.Parameter]:
        """Activate `mode`, freeze all other parameters, and return ONLY `mode`'s trainable parameters."""
        if mode not in LORA_ADAPTER_ARMS:
            raise ValueError(f"Expected trainable arm in {LORA_ADAPTER_ARMS}, got {mode!r}")
        self.set_arm_mode(mode)
        return [p for _, p in self._arm_named_parameters(mode)]

    def base_only_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        """Return all frozen `#098` base parameters (excluding all injected LoRA parameters)."""
        lora_param_ids: set[int] = set()
        for mod in self._lora.values():
            for p in mod.lora_A.values():
                lora_param_ids.add(id(p))
            for p in mod.lora_B.values():
                lora_param_ids.add(id(p))
        out: List[Tuple[str, nn.Parameter]] = []
        for name, p in self.base.named_parameters():
            if id(p) not in lora_param_ids:
                out.append((f"base.{name}", p))
        if self.length_predictor is not None:
            for name, p in self.length_predictor.named_parameters():
                out.append((f"length_predictor.{name}", p))
        return out

    def param_count_report(self) -> Dict[str, int]:
        base_n = sum(p.numel() for _, p in self.base_only_parameters())
        rep: Dict[str, int] = {"base_frozen_params": int(base_n)}
        for arm in LORA_ADAPTER_ARMS:
            rep[arm] = int(sum(p.numel() for _, p in self._arm_named_parameters(arm)))
        rep["w2_anchor_salience_head"] = int(
            sum(p.numel() for p in self.w2_anchor_salience_head.parameters())
        )
        return rep

    # ------------------------------------------------------------------
    # Lightweight Adapter Checkpoint I/O (~9 MB per arm, ZERO base weights)
    # ------------------------------------------------------------------
    def save_arm_checkpoint(
        self,
        mode: str,
        path: str,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        if mode not in LORA_ADAPTER_ARMS:
            raise ValueError(f"Cannot save checkpoint for non-LoRA mode {mode!r}")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        for key, param in self._arm_named_parameters(mode):
            tensors[key] = param.detach().cpu()
        payload = {
            "format": "semi_parallel_broca_lora_v1_task_142",
            "arm_mode": str(mode),
            "lora_r": int(self.lora_r),
            "lora_alpha": float(self.lora_alpha),
            "d_flow": int(self.d_flow),
            "tensors": tensors,
            "meta": dict(extra_meta or {}),
        }
        tmp_path = f"{path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return path

    @torch.no_grad()
    def load_arm_checkpoint(self, mode: str, path: str) -> Dict[str, Any]:
        if mode not in LORA_ADAPTER_ARMS:
            raise ValueError(f"Cannot load checkpoint for non-LoRA mode {mode!r}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        saved_mode = payload.get("arm_mode")
        if saved_mode is not None and str(saved_mode) != str(mode):
            raise ValueError(
                f"Checkpoint arm_mode mismatch: expected {mode!r}, found {saved_mode!r} in {path}"
            )
        tensors: Dict[str, torch.Tensor] = payload["tensors"]
        expected = dict(self._arm_named_parameters(mode))
        missing = [k for k in expected if k not in tensors]
        if missing:
            raise KeyError(f"Missing {len(missing)} adapter tensors for {mode!r}: {missing[:4]}")
        for key, target_param in expected.items():
            src_cpu = tensors[key].detach().to(dtype=target_param.dtype)
            target_param.copy_(src_cpu.to(device=target_param.device))
        return dict(payload.get("meta") or {})

    # ------------------------------------------------------------------
    # Forward & Shared Simplex Interpolant Helpers
    # ------------------------------------------------------------------
    def forward(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        return self.base(*args, **kwargs)

    def _prepare_canvas_targets(
        self,
        target_ids: torch.Tensor,
        valid_len: torch.Tensor,
        device: torch.device,
        canvas_margin: int,
        max_canvas_len: int,
        pad_token_id: int,
    ) -> Tuple[
        int,
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        pad_idx = int(pad_token_id) if 0 <= int(pad_token_id) < self.vocab_size else (self.vocab_size - 1)
        v_len = valid_len.long().to(device=device).clamp(min=1, max=int(max_canvas_len))
        l_item_canvas = torch.maximum(
            (v_len + int(canvas_margin)).clamp(min=4, max=int(max_canvas_len)),
            v_len,
        )
        l_cap = int(l_item_canvas.max().item())

        tgt_raw = target_ids.long().to(device=device)
        if tgt_raw.size(1) < l_cap:
            tgt_raw = F.pad(tgt_raw, (0, l_cap - tgt_raw.size(1)), value=pad_idx)
        else:
            tgt_raw = tgt_raw[:, :l_cap]

        pos = torch.arange(l_cap, device=device).unsqueeze(0)
        valid_slot = pos < v_len.unsqueeze(1)
        canvas_bool = pos < l_item_canvas.unsqueeze(1)
        tail_slot = (~valid_slot) & canvas_bool
        canvas_mask = canvas_bool.float()
        tgt_ids = torch.where(
            valid_slot,
            tgt_raw.clamp(0, self.vocab_size - 1),
            torch.full_like(tgt_raw, pad_idx),
        )
        return (
            pad_idx,
            l_cap,
            v_len,
            l_item_canvas,
            valid_slot,
            canvas_bool,
            tail_slot,
            canvas_mask,
            tgt_ids,
        )

    def _build_simplex_interpolant(
        self,
        tgt_ids: torch.Tensor,
        locked_bool: torch.Tensor,
        locked_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, l_cap = int(tgt_ids.size(0)), int(tgt_ids.size(1))
        device = tgt_ids.device
        u_lo = torch.rand(bsz, device=device, dtype=torch.float32) * 0.65
        u_hi = 0.65 + torch.rand(bsz, device=device, dtype=torch.float32) * 0.35
        t_row = torch.where(torch.rand(bsz, device=device) < 0.75, u_lo, u_hi)

        z_t = torch.randn((bsz, l_cap, self.vocab_size), device=device, dtype=torch.float32)
        z_t.mul_((1.0 - t_row.view(bsz, 1, 1)) * (~locked_bool).float().unsqueeze(-1))
        gamma = float(self.simplex_gamma)
        src_val = torch.where(
            locked_bool,
            torch.full((bsz, l_cap), gamma, device=device, dtype=torch.float32),
            (t_row * gamma).unsqueeze(1).expand(bsz, l_cap),
        ).unsqueeze(-1)
        src_idx = torch.where(locked_bool, locked_ids, tgt_ids).unsqueeze(-1)
        z_t.scatter_add_(dim=-1, index=src_idx, src=src_val)
        t_slot = torch.where(
            locked_bool,
            torch.ones((bsz, l_cap), device=device, dtype=torch.float32),
            t_row.unsqueeze(1).expand(bsz, l_cap),
        )
        return z_t, t_slot, t_row

    @staticmethod
    def _compute_stutter_loss(
        p1_hat: torch.Tensor,
        tgt_ids: torch.Tensor,
        valid_slot: torch.Tensor,
        clean_locked: torch.Tensor,
        t_row: torch.Tensor,
    ) -> torch.Tensor:
        bsz, l_cap = int(tgt_ids.size(0)), int(tgt_ids.size(1))
        device = tgt_ids.device
        if l_cap <= 1:
            return torch.zeros((), device=device, dtype=torch.float32)
        pair_valid = (
            valid_slot[:, :-1]
            & valid_slot[:, 1:]
            & ((~clean_locked[:, :-1]) | (~clean_locked[:, 1:]))
        )
        stut_mask = pair_valid & (tgt_ids[:, :-1] != tgt_ids[:, 1:])
        if not bool(stut_mask.any()):
            return torch.zeros((), device=device, dtype=torch.float32)
        p1_f = p1_hat.float()
        adj_coll = (p1_f[:, :-1, :] * p1_f[:, 1:, :]).sum(dim=-1)
        t_pair = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap - 1)
        return (adj_coll * t_pair)[stut_mask].mean()

    # ------------------------------------------------------------------
    # Three Controlled Training Losses (length_predictor=None strictly!)
    # ------------------------------------------------------------------
    def compute_loss_w0_scattered(
        self,
        target_ids: torch.Tensor,
        valid_len: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        full_mask_prob: float = 0.30,
        locked_corrupt_prob: float = 0.12,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
        stutter_weight: float = 2.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Arm W0: Scattered random-ratio Mask-Predict LoRA control (`length_predictor=None`)."""
        return self.base.compute_loss(
            target_ids=target_ids,
            valid_len=valid_len,
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            length_predictor=None,
            full_mask_prob=float(full_mask_prob),
            locked_corrupt_prob=float(locked_corrupt_prob),
            canvas_margin=int(canvas_margin),
            max_canvas_len=int(max_canvas_len),
            pad_token_id=int(pad_token_id),
            stutter_weight=float(stutter_weight),
        )

    def compute_loss_w1_blockwave(
        self,
        target_ids: torch.Tensor,
        valid_len: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        block_size: int = 4,
        max_waves: int = 3,
        prefix_dropout_prob: float = 0.25,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
        stutter_weight: float = 2.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Arm W1: 3-Wave Contiguous Block Flow (`[0:4), [4:8), [8:L)`) with `25%` anti-#092 prefix noise."""
        bsz = int(z_chunk_wht.size(0))
        device = z_chunk_wht.device
        (
            pad_idx,
            l_cap,
            v_len,
            _l_item_canvas,
            valid_slot,
            canvas_bool,
            tail_slot,
            canvas_mask,
            tgt_ids,
        ) = self._prepare_canvas_targets(
            target_ids=target_ids,
            valid_len=valid_len,
            device=device,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            pad_token_id=pad_token_id,
        )

        locked_bool = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        corrupt_bool = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        active_blk_mask = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        future_blk_mask = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        prefix_slot_mask = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)

        ids_cpu = tgt_ids.detach().cpu().tolist()
        lens_cpu = v_len.detach().cpu().tolist()
        drop_half = 0.5 * max(0.0, min(1.0, float(prefix_dropout_prob)))

        for b in range(bsz):
            l_b = int(lens_cpu[b])
            cuts = _compute_w1_utf8_block_cuts(
                ids_cpu[b], l_b, block_size=int(block_size), max_waves=int(max_waves)
            )
            n_blk = max(1, len(cuts) - 1)
            w_b = int(torch.randint(0, n_blk, (1,), device=device).item())
            pref_end = int(cuts[w_b])
            blk_end = int(cuts[w_b + 1])

            if pref_end > 0:
                prefix_slot_mask[b, :pref_end] = True
                for s, e in group_utf8_char_units(ids_cpu[b], pref_end):
                    u_r = float(torch.rand((), device=device).item())
                    if u_r < drop_half:
                        # 12.5%: dropped to unlocked so Broca must still read z_chunk_wht (#092 guard)
                        locked_bool[b, s:e] = False
                    elif u_r < 2.0 * drop_half:
                        # 12.5%: locked & corrupted to random token != tgt_ids (revision guard)
                        locked_bool[b, s:e] = True
                        corrupt_bool[b, s:e] = True
                    else:
                        # 75.0%: clean locked prefix
                        locked_bool[b, s:e] = True

            if blk_end > pref_end:
                active_blk_mask[b, pref_end:blk_end] = True
            if l_b > blk_end:
                future_blk_mask[b, blk_end:l_b] = True

        corrupt_ids = _sample_utf8_safe_corrupt_ids(tgt_ids, self.vocab_size, pad_idx)
        locked_ids = torch.where(
            locked_bool,
            torch.where(corrupt_bool, corrupt_ids, tgt_ids),
            torch.full_like(tgt_ids, pad_idx),
        )

        z_t, t_slot, t_row = self._build_simplex_interpolant(tgt_ids, locked_bool, locked_ids)
        p1_hat, valid_gate_logits, aux = self.base(
            z_t,
            t_slot,
            canvas_mask,
            z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            locked_mask=locked_bool.float(),
            locked_ids=locked_ids,
            l_ref=v_len,
        )
        p_copy = aux["p_copy"].squeeze(-1)
        log_p1 = aux["log_p1"].float()

        prefix_dropped = prefix_slot_mask & (~locked_bool)
        active_sup_valid = active_blk_mask | corrupt_bool | prefix_dropped
        clean_locked = locked_bool & (~corrupt_bool)
        unlocked_tail = tail_slot & (~locked_bool)
        unlocked_canvas = canvas_bool & (~locked_bool)
        active_for_ptr = (valid_slot & (~locked_bool)) | corrupt_bool

        zero = torch.zeros((), device=device, dtype=torch.float32)
        loss_ce_active = (
            F.nll_loss(log_p1[active_sup_valid], tgt_ids[active_sup_valid])
            if bool(active_sup_valid.any())
            else zero
        )
        loss_ce_future = (
            F.nll_loss(log_p1[future_blk_mask], tgt_ids[future_blk_mask])
            if bool(future_blk_mask.any())
            else zero
        )
        loss_ce_tail = (
            F.nll_loss(log_p1[unlocked_tail], tgt_ids[unlocked_tail])
            if bool(unlocked_tail.any())
            else zero
        )
        loss_ce_clean_lock = (
            F.nll_loss(log_p1[clean_locked], tgt_ids[clean_locked])
            if bool(clean_locked.any())
            else zero
        )
        loss_gate = (
            F.binary_cross_entropy_with_logits(
                valid_gate_logits.float()[unlocked_canvas],
                valid_slot.float()[unlocked_canvas],
            )
            if bool(unlocked_canvas.any())
            else zero
        )
        loss_stutter = self._compute_stutter_loss(
            p1_hat=p1_hat,
            tgt_ids=tgt_ids,
            valid_slot=valid_slot,
            clean_locked=clean_locked,
            t_row=t_row,
        )
        t_w = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap)
        t_w_active = torch.where(corrupt_bool, torch.ones_like(t_w), t_w)
        loss_ptr = _compute_rarity_pointer_loss(
            aux.get("ptr_w_cond"),
            p_copy,
            tgt_ids,
            valid_slot,
            active_for_ptr,
            t_w_active,
            a_ids,
            a_mask,
            self.vocab_size,
        )

        total_loss = (
            1.00 * loss_ce_active
            + 0.25 * loss_ce_future
            + 0.20 * loss_ce_tail
            + 0.15 * loss_ce_clean_lock
            + 0.50 * loss_gate
            + float(stutter_weight) * loss_stutter
            + loss_ptr
        )

        pref_total = prefix_slot_mask.float().sum().clamp(min=1.0)
        prefix_dropped_frac = (
            float((prefix_dropped.float().sum() / pref_total).item())
            if bool(prefix_slot_mask.any())
            else 0.0
        )
        corrupt_frac = (
            float((corrupt_bool.float().sum() / pref_total).item())
            if bool(prefix_slot_mask.any())
            else 0.0
        )
        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_ce_valid": float(loss_ce_active.detach().item()),
            "loss_ce_future": float(loss_ce_future.detach().item()),
            "loss_ce_tail": float(loss_ce_tail.detach().item()),
            "loss_ce_clean_lock": float(loss_ce_clean_lock.detach().item()),
            "loss_gate": float(loss_gate.detach().item()),
            "loss_stutter": float(loss_stutter.detach().item()),
            "loss_ptr": float(loss_ptr.detach().item()),
            "mean_p_copy": (
                float(p_copy[active_for_ptr].mean().detach().item())
                if bool(active_for_ptr.any())
                else 0.0
            ),
            "locked_frac": float(
                (locked_bool.float().sum() / valid_slot.float().sum().clamp(min=1.0)).item()
            ),
            "prefix_dropped_frac": prefix_dropped_frac,
            "corrupt_frac": corrupt_frac,
        }
        return total_loss, metrics

    def compute_loss_w2_anchorglue(
        self,
        target_ids: torch.Tensor,
        valid_len: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        stoplist_ids_set: Optional[AbstractSet[int]] = None,
        anchor_frac: float = 0.35,
        min_spacing: int = 2,
        anchor_dropout_prob: float = 0.20,
        anchor_corrupt_prob: float = 0.10,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
        stutter_weight: float = 2.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Arm W2: 2-Wave Content-Anchor (`Wave 0`) + Parallel Glue Fill-In (`Wave 1`) LoRA loss."""
        bsz = int(z_chunk_wht.size(0))
        device = z_chunk_wht.device
        (
            pad_idx,
            l_cap,
            v_len,
            _l_item_canvas,
            valid_slot,
            canvas_bool,
            tail_slot,
            canvas_mask,
            tgt_ids,
        ) = self._prepare_canvas_targets(
            target_ids=target_ids,
            valid_len=valid_len,
            device=device,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            pad_token_id=pad_token_id,
        )

        eff_stoplist = self._stoplist_ids if stoplist_ids_set is None else stoplist_ids_set
        anc_mask = extract_content_anchor_mask(
            tgt_ids=tgt_ids,
            valid_len=v_len,
            stoplist_ids_set=eff_stoplist,
            pad_idx=pad_idx,
            anchor_frac=float(anchor_frac),
            min_spacing=int(min_spacing),
        ) & valid_slot

        # 50% Wave 0 rows (0 locked) + 50% Wave 1 rows (anchors locked with 20% drop + 10% corrupt)
        if bsz >= 2:
            perm = torch.randperm(bsz, device=device)
            n_w0 = bsz // 2
            is_wave1_row = torch.ones((bsz,), device=device, dtype=torch.bool)
            is_wave1_row[perm[:n_w0]] = False
        else:
            is_wave1_row = torch.rand((bsz,), device=device) >= 0.50

        locked_bool = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)
        corrupt_bool = torch.zeros((bsz, l_cap), device=device, dtype=torch.bool)

        ids_cpu = tgt_ids.detach().cpu().tolist()
        lens_cpu = v_len.detach().cpu().tolist()
        anc_cpu = anc_mask.detach().cpu().tolist()
        w1_rows_cpu = is_wave1_row.detach().cpu().tolist()
        p_drop = max(0.0, min(1.0, float(anchor_dropout_prob)))
        p_corr = max(0.0, min(1.0 - p_drop, float(anchor_corrupt_prob)))

        for b in range(bsz):
            if not bool(w1_rows_cpu[b]):
                continue
            l_b = int(lens_cpu[b])
            for s, e in group_utf8_char_units(ids_cpu[b], l_b):
                if not bool(anc_cpu[b][s]):
                    continue
                u_r = float(torch.rand((), device=device).item())
                if u_r < p_drop:
                    locked_bool[b, s:e] = False
                elif u_r < (p_drop + p_corr):
                    locked_bool[b, s:e] = True
                    corrupt_bool[b, s:e] = True
                else:
                    locked_bool[b, s:e] = True

        corrupt_ids = _sample_utf8_safe_corrupt_ids(tgt_ids, self.vocab_size, pad_idx)
        locked_ids = torch.where(
            locked_bool,
            torch.where(corrupt_bool, corrupt_ids, tgt_ids),
            torch.full_like(tgt_ids, pad_idx),
        )

        z_t, t_slot, t_row = self._build_simplex_interpolant(tgt_ids, locked_bool, locked_ids)
        self._enable_w2_hook()
        self._last_h_f32 = None
        p1_hat, valid_gate_logits, aux = self.base(
            z_t,
            t_slot,
            canvas_mask,
            z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            locked_mask=locked_bool.float(),
            locked_ids=locked_ids,
            l_ref=v_len,
        )
        h_f32 = self._last_h_f32
        self._last_h_f32 = None
        if h_f32 is None:
            raise RuntimeError("W2 final_norm forward hook failed to capture h_f32")
        if self.arm_mode != ARM_W2_ANCHORGLUE:
            self._disable_w2_hook()

        salience_logits = F.linear(
            h_f32,
            self.w2_anchor_salience_head.weight.float(),
            self.w2_anchor_salience_head.bias.float(),
        ).squeeze(-1)

        p_copy = aux["p_copy"].squeeze(-1)
        log_p1 = aux["log_p1"].float()
        nll_mat = F.nll_loss(
            log_p1.reshape(-1, self.vocab_size),
            tgt_ids.reshape(-1),
            reduction="none",
        ).view(bsz, l_cap)
        sal_bce_mat = F.binary_cross_entropy_with_logits(
            salience_logits.float(),
            anc_mask.float(),
            reduction="none",
        )

        zero = torch.zeros((), device=device, dtype=torch.float32)
        w0_row_mask = (~is_wave1_row).unsqueeze(1)
        w1_row_mask = is_wave1_row.unsqueeze(1)

        n_w0_f = float((~is_wave1_row).long().sum().item())
        n_w1_f = float(is_wave1_row.long().sum().item())
        frac_w0 = n_w0_f / float(max(1, bsz))
        frac_w1 = n_w1_f / float(max(1, bsz))

        # Wave 0 loss terms: weighted valid CE (1.5 on anchors, 0.4 on glue) + 0.40 * salience BCE
        w0_valid = w0_row_mask & valid_slot
        if bool(w0_valid.any()):
            w0_weights = (
                1.5 * (w0_valid & anc_mask).float()
                + 0.4 * (w0_valid & (~anc_mask)).float()
            )
            ce_w0 = (nll_mat * w0_weights).sum() / w0_weights.sum().clamp(min=1.0)
            sal_w0 = sal_bce_mat[w0_valid].mean()
        else:
            ce_w0 = zero
            sal_w0 = zero

        # Wave 1 loss terms: 1.0 * CE(unlocked_glue | corrupt_anchors) + 0.15 * CE(clean_anchors) + 0.15 * salience BCE
        w1_valid = w1_row_mask & valid_slot
        w1_active = w1_row_mask & ((valid_slot & (~locked_bool)) | corrupt_bool)
        w1_clean_lock = w1_row_mask & locked_bool & (~corrupt_bool)

        ce_w1_active = nll_mat[w1_active].mean() if bool(w1_active.any()) else zero
        ce_w1_clean = nll_mat[w1_clean_lock].mean() if bool(w1_clean_lock.any()) else zero
        sal_w1 = sal_bce_mat[w1_valid].mean() if bool(w1_valid.any()) else zero

        loss_ce_valid_total = frac_w0 * ce_w0 + frac_w1 * (1.0 * ce_w1_active + 0.15 * ce_w1_clean)
        loss_salience = frac_w0 * (0.40 * sal_w0) + frac_w1 * (0.15 * sal_w1)

        clean_locked = locked_bool & (~corrupt_bool)
        unlocked_tail = tail_slot & (~locked_bool)
        unlocked_canvas = canvas_bool & (~locked_bool)
        active_for_ptr = (valid_slot & (~locked_bool)) | corrupt_bool

        loss_ce_tail = (
            nll_mat[unlocked_tail].mean() if bool(unlocked_tail.any()) else zero
        )
        loss_gate = (
            F.binary_cross_entropy_with_logits(
                valid_gate_logits.float()[unlocked_canvas],
                valid_slot.float()[unlocked_canvas],
            )
            if bool(unlocked_canvas.any())
            else zero
        )
        loss_stutter = self._compute_stutter_loss(
            p1_hat=p1_hat,
            tgt_ids=tgt_ids,
            valid_slot=valid_slot,
            clean_locked=clean_locked,
            t_row=t_row,
        )
        t_w = (0.2 + 0.8 * t_row).unsqueeze(1).expand(bsz, l_cap)
        t_w_active = torch.where(corrupt_bool, torch.ones_like(t_w), t_w)
        loss_ptr = _compute_rarity_pointer_loss(
            aux.get("ptr_w_cond"),
            p_copy,
            tgt_ids,
            valid_slot,
            active_for_ptr,
            t_w_active,
            a_ids,
            a_mask,
            self.vocab_size,
        )

        total_loss = (
            loss_ce_valid_total
            + loss_salience
            + 0.20 * loss_ce_tail
            + 0.50 * loss_gate
            + float(stutter_weight) * loss_stutter
            + loss_ptr
        )

        w1_anc_total = (w1_row_mask & anc_mask).float().sum().clamp(min=1.0)
        corrupt_frac = (
            float((corrupt_bool.float().sum() / w1_anc_total).item())
            if bool((w1_row_mask & anc_mask).any())
            else 0.0
        )
        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_ce_valid": float(loss_ce_valid_total.detach().item()),
            "loss_ce_w0": float(ce_w0.detach().item()),
            "loss_ce_w1_active": float(ce_w1_active.detach().item()),
            "loss_ce_clean_lock": float(ce_w1_clean.detach().item()),
            "loss_salience": float(loss_salience.detach().item()),
            "loss_ce_tail": float(loss_ce_tail.detach().item()),
            "loss_gate": float(loss_gate.detach().item()),
            "loss_stutter": float(loss_stutter.detach().item()),
            "loss_ptr": float(loss_ptr.detach().item()),
            "anchor_frac_actual": float(
                (anc_mask.float().sum() / valid_slot.float().sum().clamp(min=1.0)).item()
            ),
            "locked_frac": float(
                (locked_bool.float().sum() / valid_slot.float().sum().clamp(min=1.0)).item()
            ),
            "corrupt_frac": corrupt_frac,
        }
        return total_loss, metrics

    def compute_loss(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Dispatch `compute_loss` to the currently active arm mode."""
        if self.arm_mode == ARM_W1_BLOCKWAVE:
            return self.compute_loss_w1_blockwave(*args, **kwargs)
        if self.arm_mode == ARM_W2_ANCHORGLUE:
            return self.compute_loss_w2_anchorglue(*args, **kwargs)
        return self.compute_loss_w0_scattered(*args, **kwargs)

    # ------------------------------------------------------------------
    # Multi-Wave Inference Samplers (Drop-In `sample_batch_revisable`)
    # ------------------------------------------------------------------
    def _predict_canvas_geometry(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor],
        has_macro: Optional[torch.Tensor],
        beat_idx: Optional[torch.Tensor],
        ctx_tokens: Optional[torch.Tensor],
        ctx_mask: Optional[torch.Tensor],
        length_predictor: Optional[AnchorV4ChunkLengthPredictor],
        use_true_len: bool,
        true_len: Optional[torch.Tensor],
        canvas_margin: int,
        max_canvas_len: int,
        pad_token_id: int,
    ) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        bsz, device = int(z_chunk_wht.size(0)), z_chunk_wht.device
        max_ref = max(1, int(max_canvas_len) - int(canvas_margin))
        pad_idx = int(pad_token_id) if 0 <= int(pad_token_id) < self.vocab_size else (self.vocab_size - 1)
        eff_len_pred = length_predictor if length_predictor is not None else self.length_predictor

        if eff_len_pred is not None:
            pred_len = eff_len_pred(
                z_chunk_wht,
                sem_slots=None,
                sem_slot_valid=None,
                z_macro_wht=z_macro_wht,
                has_macro=has_macro,
                beat_idx=beat_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
            ).float()
        elif true_len is not None:
            pred_len = true_len.float().to(device=device)
        else:
            pred_len = torch.full((bsz,), float(max_ref), device=device, dtype=torch.float32)

        if use_true_len:
            if true_len is None:
                raise ValueError("true_len must be provided when use_true_len=True")
            l_ref = true_len.long().to(device=device).clamp(min=1, max=int(max_canvas_len))
        else:
            l_ref = pred_len.round().long().clamp(min=1, max=max_ref)

        l_item_canvas = torch.maximum(
            (l_ref + int(canvas_margin)).clamp(min=4, max=int(max_canvas_len)),
            l_ref,
        )
        l_canvas_max = int(l_item_canvas.max().item())
        canvas_bool = torch.arange(l_canvas_max, device=device).unsqueeze(0) < l_item_canvas.unsqueeze(1)
        canvas_mask = canvas_bool.float()
        return pad_idx, pred_len, l_ref, l_item_canvas, l_canvas_max, canvas_bool, canvas_mask

    def _run_fresh_noise_simplex_wave(
        self,
        steps: int,
        l_canvas_max: int,
        locked_bool: torch.Tensor,
        locked_ids: torch.Tensor,
        canvas_bool: torch.Tensor,
        canvas_mask: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor],
        has_macro: Optional[torch.Tensor],
        beat_idx: Optional[torch.Tensor],
        ctx_tokens: Optional[torch.Tensor],
        ctx_mask: Optional[torch.Tensor],
        a_tokens: Optional[torch.Tensor],
        a_ids: Optional[torch.Tensor],
        a_mask: Optional[torch.Tensor],
        l_ref: torch.Tensor,
        generator: Optional[torch.Generator],
    ) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
        """Run one Simplex ODE wave starting ALL unlocked slots from fresh Gaussian noise (`t=0.0`)."""
        bsz, device = int(z_chunk_wht.size(0)), z_chunk_wht.device
        n_steps = max(1, int(steps))
        dt = 1.0 / float(n_steps)
        gamma = float(self.simplex_gamma)

        z_cur = torch.randn(
            (bsz, l_canvas_max, self.vocab_size),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        z_cur = self.base._pin_locked_vertices(z_cur, locked_bool, locked_ids)

        last_p1 = torch.zeros((bsz, l_canvas_max, self.vocab_size), device=device, dtype=torch.float32)
        last_gate_logits = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)
        p_copy_sum = 0.0
        p_copy_cnt = 0

        for m in range(n_steps):
            t_m = float(m) / float(n_steps)
            t_slot = torch.where(
                locked_bool,
                torch.ones((bsz, l_canvas_max), device=device, dtype=torch.float32),
                torch.full((bsz, l_canvas_max), t_m, device=device, dtype=torch.float32),
            )
            p1_hat, gate_logits, aux = self.base(
                z_cur,
                t_slot,
                canvas_mask,
                z_chunk_wht,
                z_macro_wht=z_macro_wht,
                has_macro=has_macro,
                beat_idx=beat_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                a_tokens=a_tokens,
                a_ids=a_ids,
                a_mask=a_mask,
                locked_mask=locked_bool.float(),
                locked_ids=locked_ids,
                l_ref=l_ref,
            )
            if bool(canvas_bool.any()):
                p_copy_sum += float(aux["p_copy"].squeeze(-1)[canvas_bool].mean().item())
                p_copy_cnt += 1
            z_cur = z_cur + dt * ((gamma * p1_hat.float() - z_cur) / max(1.0 - t_m, 1e-4))
            z_cur = self.base._pin_locked_vertices(z_cur, locked_bool, locked_ids)
            last_p1 = p1_hat.float()
            last_gate_logits = gate_logits.float()

        return last_p1, last_gate_logits, p_copy_sum, p_copy_cnt

    def _apply_utf8_safe_locked_revision(
        self,
        locked_bool: torch.Tensor,
        locked_ids: torch.Tensor,
        viterbi_ids: torch.Tensor,
        last_p1: torch.Tensor,
        limit_lens: Sequence[int],
        margin: float = 0.20,
    ) -> Tuple[int, torch.Tensor]:
        """Revise already-locked units only where `vit_prob > agree_prob + margin`, preserving UTF-8."""
        bsz, l_canvas_max = int(locked_bool.size(0)), int(locked_bool.size(1))
        device = locked_bool.device
        vit_prob = last_p1.gather(
            -1, viterbi_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)
        ).squeeze(-1)
        agree_prob = last_p1.gather(
            -1, locked_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)
        ).squeeze(-1)

        overridden = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.bool)
        revisions = 0

        lock_b_cpu = locked_bool.detach().cpu().tolist()
        lock_id_cpu = locked_ids.detach().cpu().tolist()
        vit_id_cpu = viterbi_ids.detach().cpu().tolist()
        vit_p_cpu = vit_prob.detach().cpu().tolist()
        agr_p_cpu = agree_prob.detach().cpu().tolist()

        for i in range(bsz):
            lim_i = min(max(0, int(limit_lens[i])), l_canvas_max)
            if lim_i <= 0:
                continue
            for s, e in _group_joint_utf8_units(lock_id_cpu[i], vit_id_cpu[i], lim_i):
                if not all(bool(lock_b_cpu[i][j]) for j in range(s, e)):
                    continue
                if lock_id_cpu[i][s:e] == vit_id_cpu[i][s:e]:
                    continue
                u_len = float(max(1, e - s))
                b_p = sum(float(vit_p_cpu[i][j]) for j in range(s, e)) / u_len
                a_p = sum(float(agr_p_cpu[i][j]) for j in range(s, e)) / u_len
                if b_p > (a_p + float(margin)):
                    locked_ids[i, s:e] = viterbi_ids[i, s:e]
                    overridden[i, s:e] = True
                    revisions += int(e - s)

        return revisions, overridden

    def _finalize_wave_output(
        self,
        last_p1: torch.Tensor,
        last_gate_logits: torch.Tensor,
        locked_bool: torch.Tensor,
        locked_ids: torch.Tensor,
        final_overridden: torch.Tensor,
        pred_len: torch.Tensor,
        l_ref: torch.Tensor,
        l_item_canvas: torch.Tensor,
        use_true_len: bool,
        valid_threshold: float,
        pad_token_id: int,
        pad_idx: int,
        tokenizer: Optional[Any],
        p_copy_sum: float,
        p_copy_cnt: int,
        total_revisions: int,
        round_trace: Optional[List[Dict[str, torch.Tensor]]],
    ) -> Dict[str, Any]:
        bsz, l_canvas_max = int(locked_bool.size(0)), int(locked_bool.size(1))
        device = locked_bool.device

        best_id_f = last_p1.argmax(dim=-1)
        raw_ids = torch.where(locked_bool, locked_ids, best_id_f)
        gate_prob = torch.sigmoid(last_gate_logits)

        gen_ids = torch.full((bsz, l_canvas_max), int(pad_token_id), device=device, dtype=torch.long)
        gen_lens = torch.ones(bsz, device=device, dtype=torch.long)
        gen_confs = torch.zeros(bsz, device=device, dtype=torch.float32)

        raw_cpu = raw_ids.detach().cpu().tolist()
        gate_cpu = gate_prob.detach().cpu().tolist()
        lock_b_cpu = locked_bool.detach().cpu().tolist()
        cap_cpu = l_item_canvas.detach().cpu().tolist()
        ref_cpu = l_ref.detach().cpu().tolist()

        for i in range(bsz):
            cap_i = int(cap_cpu[i])
            if use_true_len:
                n_keep = int(ref_cpu[i])
            else:
                n_keep = 0
                for j in range(cap_i):
                    if j >= 1 and (
                        float(gate_cpu[i][j]) < float(valid_threshold)
                        or int(raw_cpu[i][j]) == pad_idx
                    ):
                        break
                    n_keep = j + 1
                n_keep = max(1, n_keep)
                # Never truncate in the middle of an already-locked multi-byte UTF-8 sequence
                while (
                    n_keep < cap_i
                    and bool(lock_b_cpu[i][n_keep])
                    and is_utf8_cont_byte(int(raw_cpu[i][n_keep]))
                ):
                    n_keep += 1
            gen_lens[i] = n_keep

        keep_locked = locked_bool & (~final_overridden)
        if bool(keep_locked.any()):
            lock_oh = F.one_hot(
                locked_ids.clamp(0, self.vocab_size - 1),
                num_classes=self.vocab_size,
            ).float()
            p1_eff = torch.where(
                keep_locked.unsqueeze(-1),
                0.95 * lock_oh + 0.05 * last_p1,
                last_p1,
            )
        else:
            p1_eff = last_p1

        sel_ids, n_utf8_repairs, per_row_repairs = decode_simplex_utf8_viterbi(
            p1_eff,
            gen_lens,
            pad_token_id=int(pad_token_id),
            return_per_row=True,
        )
        sel_confs = last_p1.gather(
            -1, sel_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)
        ).squeeze(-1)

        gen_texts: List[str] = []
        for i in range(bsz):
            n_keep = int(gen_lens[i].item())
            gen_ids[i, :n_keep] = sel_ids[i, :n_keep]
            gen_confs[i] = sel_confs[i, :n_keep].mean()
            gen_texts.append(self.base._decode_ids(tokenizer, gen_ids[i, :n_keep].tolist()))

        out: Dict[str, Any] = {
            "gen_ids": gen_ids,
            "gen_lens": gen_lens,
            "pred_len": pred_len,
            "p1_final": last_p1,
            "gen_texts": gen_texts,
            "gen_confs": gen_confs,
            "mean_p_copy": p_copy_sum / float(max(1, p_copy_cnt)),
            "mean_revisions_per_beat": float(total_revisions) / float(max(1, bsz)),
            "n_utf8_repairs": int(n_utf8_repairs),
            "n_utf8_repairs_per_row": per_row_repairs,
        }
        if round_trace is not None:
            out["round_trace"] = round_trace
        return out

    @torch.no_grad()
    def _sample_w1_blockwave_3x4(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor],
        has_macro: Optional[torch.Tensor],
        beat_idx: Optional[torch.Tensor],
        ctx_tokens: Optional[torch.Tensor],
        ctx_mask: Optional[torch.Tensor],
        a_tokens: Optional[torch.Tensor],
        a_ids: Optional[torch.Tensor],
        a_mask: Optional[torch.Tensor],
        length_predictor: Optional[AnchorV4ChunkLengthPredictor],
        ode_steps_per_round: int,
        revision_enabled: bool,
        use_true_len: bool,
        true_len: Optional[torch.Tensor],
        canvas_margin: int,
        max_canvas_len: int,
        valid_threshold: float,
        pad_token_id: int,
        tokenizer: Optional[Any],
        generator: Optional[torch.Generator],
        return_round_trace: bool,
    ) -> Dict[str, Any]:
        bsz, device = int(z_chunk_wht.size(0)), z_chunk_wht.device
        (
            pad_idx,
            pred_len,
            l_ref,
            l_item_canvas,
            l_canvas_max,
            canvas_bool,
            canvas_mask,
        ) = self._predict_canvas_geometry(
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            length_predictor=length_predictor,
            use_true_len=use_true_len,
            true_len=true_len,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            pad_token_id=pad_token_id,
        )

        locked_bool = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.bool)
        locked_ids = torch.full((bsz, l_canvas_max), pad_idx, device=device, dtype=torch.long)
        prev_bnds = [0 for _ in range(bsz)]
        ref_cpu = l_ref.detach().cpu().tolist()
        cap_cpu = l_item_canvas.detach().cpu().tolist()

        last_p1 = torch.zeros((bsz, l_canvas_max, self.vocab_size), device=device, dtype=torch.float32)
        last_gate_logits = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)
        p_copy_sum = 0.0
        p_copy_cnt = 0
        total_revisions = 0
        final_overridden = torch.zeros_like(locked_bool)
        round_trace: Optional[List[Dict[str, torch.Tensor]]] = [] if return_round_trace else None

        for w_idx in range(3):
            last_p1, last_gate_logits, pc_s, pc_c = self._run_fresh_noise_simplex_wave(
                steps=ode_steps_per_round,
                l_canvas_max=l_canvas_max,
                locked_bool=locked_bool,
                locked_ids=locked_ids,
                canvas_bool=canvas_bool,
                canvas_mask=canvas_mask,
                z_chunk_wht=z_chunk_wht,
                z_macro_wht=z_macro_wht,
                has_macro=has_macro,
                beat_idx=beat_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                a_tokens=a_tokens,
                a_ids=a_ids,
                a_mask=a_mask,
                l_ref=l_ref,
                generator=generator,
            )
            p_copy_sum += pc_s
            p_copy_cnt += pc_c

            viterbi_ids, _ = decode_simplex_utf8_viterbi(
                last_p1,
                l_item_canvas,
                pad_token_id=int(pad_token_id),
            )
            best_prob, best_id = last_p1.max(dim=-1)

            if bool(revision_enabled) and w_idx >= 1:
                revs, ov_mask = self._apply_utf8_safe_locked_revision(
                    locked_bool=locked_bool,
                    locked_ids=locked_ids,
                    viterbi_ids=viterbi_ids,
                    last_p1=last_p1,
                    limit_lens=prev_bnds,
                    margin=0.20,
                )
                total_revisions += revs
                if w_idx == 2:
                    final_overridden = ov_mask

            if w_idx < 2:
                vit_cpu = viterbi_ids.detach().cpu().tolist()
                for i in range(bsz):
                    est_len = int(ref_cpu[i])
                    cap_i = int(cap_cpu[i])
                    bnd_i = min(4 * (w_idx + 1), est_len)
                    while bnd_i < cap_i and is_utf8_cont_byte(int(vit_cpu[i][bnd_i])):
                        bnd_i += 1
                    p_bnd = prev_bnds[i]
                    if bnd_i > p_bnd:
                        locked_bool[i, p_bnd:bnd_i] = True
                        locked_ids[i, p_bnd:bnd_i] = viterbi_ids[i, p_bnd:bnd_i]
                        prev_bnds[i] = bnd_i

            if round_trace is not None:
                round_trace.append(
                    {
                        "wave_idx": torch.tensor(w_idx, dtype=torch.long),
                        "locked_mask": locked_bool.clone(),
                        "locked_ids": locked_ids.clone(),
                        "best_prob": best_prob.clone(),
                        "best_id": best_id.clone(),
                    }
                )

        return self._finalize_wave_output(
            last_p1=last_p1,
            last_gate_logits=last_gate_logits,
            locked_bool=locked_bool,
            locked_ids=locked_ids,
            final_overridden=final_overridden,
            pred_len=pred_len,
            l_ref=l_ref,
            l_item_canvas=l_item_canvas,
            use_true_len=use_true_len,
            valid_threshold=valid_threshold,
            pad_token_id=pad_token_id,
            pad_idx=pad_idx,
            tokenizer=tokenizer,
            p_copy_sum=p_copy_sum,
            p_copy_cnt=p_copy_cnt,
            total_revisions=total_revisions,
            round_trace=round_trace,
        )

    @torch.no_grad()
    def _sample_w2_anchorglue_2wave(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor],
        has_macro: Optional[torch.Tensor],
        beat_idx: Optional[torch.Tensor],
        ctx_tokens: Optional[torch.Tensor],
        ctx_mask: Optional[torch.Tensor],
        a_tokens: Optional[torch.Tensor],
        a_ids: Optional[torch.Tensor],
        a_mask: Optional[torch.Tensor],
        length_predictor: Optional[AnchorV4ChunkLengthPredictor],
        ode_steps_per_round: int,
        revision_enabled: bool,
        use_true_len: bool,
        true_len: Optional[torch.Tensor],
        canvas_margin: int,
        max_canvas_len: int,
        valid_threshold: float,
        pad_token_id: int,
        tokenizer: Optional[Any],
        generator: Optional[torch.Generator],
        return_round_trace: bool,
    ) -> Dict[str, Any]:
        bsz, device = int(z_chunk_wht.size(0)), z_chunk_wht.device
        (
            pad_idx,
            pred_len,
            l_ref,
            l_item_canvas,
            l_canvas_max,
            canvas_bool,
            canvas_mask,
        ) = self._predict_canvas_geometry(
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            length_predictor=length_predictor,
            use_true_len=use_true_len,
            true_len=true_len,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            pad_token_id=pad_token_id,
        )

        locked_bool = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.bool)
        locked_ids = torch.full((bsz, l_canvas_max), pad_idx, device=device, dtype=torch.long)
        round_trace: Optional[List[Dict[str, torch.Tensor]]] = [] if return_round_trace else None

        # Wave 0 (0 locked): 6-step Simplex ODE from fresh noise -> salience * token_prob spaced anchors
        self._enable_w2_hook()
        self._last_h_f32 = None
        p1_w0, _gate_w0, pc_s0, pc_c0 = self._run_fresh_noise_simplex_wave(
            steps=ode_steps_per_round,
            l_canvas_max=l_canvas_max,
            locked_bool=locked_bool,
            locked_ids=locked_ids,
            canvas_bool=canvas_bool,
            canvas_mask=canvas_mask,
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            l_ref=l_ref,
            generator=generator,
        )
        h_f32_w0 = self._last_h_f32
        self._last_h_f32 = None
        if h_f32_w0 is None:
            raise RuntimeError("W2 Wave-0 forward hook failed to capture h_f32")

        salience_prob = torch.sigmoid(
            F.linear(
                h_f32_w0,
                self.w2_anchor_salience_head.weight.float(),
                self.w2_anchor_salience_head.bias.float(),
            ).squeeze(-1)
        )
        viterbi_w0, _ = decode_simplex_utf8_viterbi(
            p1_w0,
            l_item_canvas,
            pad_token_id=int(pad_token_id),
        )
        tok_prob_w0 = p1_w0.gather(
            -1, viterbi_w0.clamp(0, self.vocab_size - 1).unsqueeze(-1)
        ).squeeze(-1)
        slot_scores_w0 = salience_prob * tok_prob_w0

        vit_w0_cpu = viterbi_w0.detach().cpu().tolist()
        sc_w0_cpu = slot_scores_w0.detach().cpu().tolist()
        ref_cpu = l_ref.detach().cpu().tolist()
        cap_cpu = l_item_canvas.detach().cpu().tolist()
        anchor_scan_lens: List[int] = [0 for _ in range(bsz)]

        for i in range(bsz):
            est_len = int(ref_cpu[i])
            cap_i = int(cap_cpu[i])
            scan_len = est_len
            while scan_len < cap_i and is_utf8_cont_byte(int(vit_w0_cpu[i][scan_len])):
                scan_len += 1
            anchor_scan_lens[i] = scan_len
            k_anc = max(1, min(max(est_len - 1, 1), int(round(0.35 * float(est_len)))))
            units = group_utf8_char_units(vit_w0_cpu[i], scan_len)
            scored_units: List[Tuple[int, int, float]] = []
            for s, e in units:
                if s >= est_len:
                    continue
                tid0 = int(vit_w0_cpu[i][s])
                if (e - s) == 1 and (tid0 == pad_idx or (256 <= tid0 <= 259)):
                    u_sc = -10.0
                else:
                    u_sc = sum(float(sc_w0_cpu[i][j]) for j in range(s, e)) / float(max(1, e - s))
                scored_units.append((s, e, u_sc))

            chosen = _select_spaced_utf8_units(
                scored_units=scored_units,
                k_anc=k_anc,
                valid_len=scan_len,
                min_spacing=2,
            )
            for s, e in chosen:
                locked_bool[i, s:e] = True
                locked_ids[i, s:e] = viterbi_w0[i, s:e]

        if round_trace is not None:
            bp0, bi0 = p1_w0.max(dim=-1)
            round_trace.append(
                {
                    "wave_idx": torch.tensor(0, dtype=torch.long),
                    "locked_mask": locked_bool.clone(),
                    "locked_ids": locked_ids.clone(),
                    "salience_prob": salience_prob.clone(),
                    "best_prob": bp0.clone(),
                    "best_id": bi0.clone(),
                }
            )

        # Wave 1 (Parallel Glue Fill-In): reset ALL unlocked glue slots to fresh noise (t=0.0)
        p1_w1, gate_w1, pc_s1, pc_c1 = self._run_fresh_noise_simplex_wave(
            steps=ode_steps_per_round,
            l_canvas_max=l_canvas_max,
            locked_bool=locked_bool,
            locked_ids=locked_ids,
            canvas_bool=canvas_bool,
            canvas_mask=canvas_mask,
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            l_ref=l_ref,
            generator=generator,
        )
        self._last_h_f32 = None
        if self.arm_mode != ARM_W2_ANCHORGLUE:
            self._disable_w2_hook()

        viterbi_w1, _ = decode_simplex_utf8_viterbi(
            p1_w1,
            l_item_canvas,
            pad_token_id=int(pad_token_id),
        )
        total_revisions = 0
        final_overridden = torch.zeros_like(locked_bool)
        if bool(revision_enabled):
            total_revisions, final_overridden = self._apply_utf8_safe_locked_revision(
                locked_bool=locked_bool,
                locked_ids=locked_ids,
                viterbi_ids=viterbi_w1,
                last_p1=p1_w1,
                limit_lens=anchor_scan_lens,
                margin=0.20,
            )

        if round_trace is not None:
            bp1, bi1 = p1_w1.max(dim=-1)
            round_trace.append(
                {
                    "wave_idx": torch.tensor(1, dtype=torch.long),
                    "locked_mask": locked_bool.clone(),
                    "locked_ids": locked_ids.clone(),
                    "best_prob": bp1.clone(),
                    "best_id": bi1.clone(),
                }
            )

        return self._finalize_wave_output(
            last_p1=p1_w1,
            last_gate_logits=gate_w1,
            locked_bool=locked_bool,
            locked_ids=locked_ids,
            final_overridden=final_overridden,
            pred_len=pred_len,
            l_ref=l_ref,
            l_item_canvas=l_item_canvas,
            use_true_len=use_true_len,
            valid_threshold=valid_threshold,
            pad_token_id=pad_token_id,
            pad_idx=pad_idx,
            tokenizer=tokenizer,
            p_copy_sum=pc_s0 + pc_s1,
            p_copy_cnt=pc_c0 + pc_c1,
            total_revisions=total_revisions,
            round_trace=round_trace,
        )

    @torch.no_grad()
    def sample_batch_revisable(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        num_rounds: int = 4,
        ode_steps_per_round: int = 6,
        warm_start_t: float = 0.35,
        revision_enabled: bool = True,
        use_utf8_viterbi: bool = False,
        use_true_len: bool = False,
        true_len: Optional[torch.Tensor] = None,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        valid_threshold: float = 0.5,
        pad_token_id: int = 256,
        tokenizer: Optional[Any] = None,
        generator: Optional[torch.Generator] = None,
        return_round_trace: bool = False,
        whole_word_lock: bool = False,
        translator: Optional[Any] = None,
        sem_slots: Optional[torch.Tensor] = None,
        sem_slot_valid: Optional[torch.Tensor] = None,
        a_h_sub: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Drop-in `sample_batch_revisable` dispatching dynamically by `self.arm_mode`."""
        if self.arm_mode == ARM_W1_BLOCKWAVE:
            return self._sample_w1_blockwave_3x4(
                z_chunk_wht=z_chunk_wht,
                z_macro_wht=z_macro_wht,
                has_macro=has_macro,
                beat_idx=beat_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                a_tokens=a_tokens,
                a_ids=a_ids,
                a_mask=a_mask,
                length_predictor=length_predictor,
                ode_steps_per_round=ode_steps_per_round,
                revision_enabled=revision_enabled,
                use_true_len=use_true_len,
                true_len=true_len,
                canvas_margin=canvas_margin,
                max_canvas_len=max_canvas_len,
                valid_threshold=valid_threshold,
                pad_token_id=pad_token_id,
                tokenizer=tokenizer,
                generator=generator,
                return_round_trace=return_round_trace,
            )
        if self.arm_mode == ARM_W2_ANCHORGLUE:
            return self._sample_w2_anchorglue_2wave(
                z_chunk_wht=z_chunk_wht,
                z_macro_wht=z_macro_wht,
                has_macro=has_macro,
                beat_idx=beat_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=ctx_mask,
                a_tokens=a_tokens,
                a_ids=a_ids,
                a_mask=a_mask,
                length_predictor=length_predictor,
                ode_steps_per_round=ode_steps_per_round,
                revision_enabled=revision_enabled,
                use_true_len=use_true_len,
                true_len=true_len,
                canvas_margin=canvas_margin,
                max_canvas_len=max_canvas_len,
                valid_threshold=valid_threshold,
                pad_token_id=pad_token_id,
                tokenizer=tokenizer,
                generator=generator,
                return_round_trace=return_round_trace,
            )
        return self.base.sample_batch_revisable(
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            length_predictor=length_predictor,
            num_rounds=num_rounds,
            ode_steps_per_round=ode_steps_per_round,
            warm_start_t=warm_start_t,
            revision_enabled=revision_enabled,
            use_utf8_viterbi=use_utf8_viterbi,
            use_true_len=use_true_len,
            true_len=true_len,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            valid_threshold=valid_threshold,
            pad_token_id=pad_token_id,
            tokenizer=tokenizer,
            generator=generator,
            return_round_trace=return_round_trace,
            whole_word_lock=whole_word_lock,
            translator=translator,
            sem_slots=sem_slots,
            sem_slot_valid=sem_slot_valid,
            a_h_sub=a_h_sub,
        )
