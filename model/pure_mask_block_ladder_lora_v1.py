#!/usr/bin/env python3
"""Pure t=0 Masked Simplex Block-Size Ladder LoRA Wrapper over Frozen #098 (Task #146).

Implements a 3-arm controlled block-size ladder (`block_size = 4, 2, 1`) in the **Pure `t = 0`
Masked Simplex** regime on top of 100% frozen `#098` `SimplexFlowBrocaV43` + frozen
`AnchorV4ChunkLengthPredictor`:

  - `None` / `"s0_frozen098"`:
      All LoRA adapters inactive (`set_active_adapter(None)`), restoring bit-exact `#098`
      (4 rounds x 6 ODE steps = 24 forward passes per beat).
  - `"t0_puremask_b4"`:
      `LoRA (r=16, alpha=16.0)` with `block_size = 4` (up to `4` waves for `L <= 16`),
      1 single forward pass per wave (ZERO 6-step ODE!).
  - `"t1_puremask_b2"`:
      `LoRA (r=16, alpha=16.0)` with `block_size = 2` (up to `8` waves for `L <= 16`),
      1 single forward pass per wave.
  - `"t2_puremask_b1"`:
      `LoRA (r=16, alpha=16.0)` with `block_size = 1` (up to `16` waves for `L <= 16`),
      1 single forward pass per wave (pure character-level semi-AR over masked canvas).

Core Architectural Fix vs #142 (`grave_semi_parallel_3x4_wave_and_anchor_glue_intra_block_collision_142`):
  - Eliminates `#142`'s `t_row * gamma` ground-truth answer leak: on ALL unlocked slots
    (`~locked_bool`), `z_t` is ALWAYS identically `0.0` (deterministic uniform `p_t = 1/V`)
    and `t_slot = 0.0` (ZERO `tgt_ids` leak, ZERO Gaussian noise!).
  - On locked slots (`locked_bool`), pins `z_t` to `+simplex_gamma` (`8.0`) at `locked_ids`
    (`0.0` elsewhere) and sets `t_slot = 1.0`.
  - Preserves `#142`'s anti-`#092` obedience guard (`prefix_dropout_prob = 0.25`: `12.5%`
    dropped to unlocked + `12.5%` corrupted to random UTF-8-safe token `!= tgt_ids`) across
    all three arms (`T0`, `T1`, `T2`).
  - Supports `K=4` Best-of-K phrasing diversity via candidate-0 deterministic greedy (`T=0.0`)
    and candidates `1..K-1` temperature (`T=0.55`) + `top_k=12` Gumbel-max perturbation passed
    through exact RFC 3629 UTF-8 Viterbi decoding (`100%` UTF-8 validity guaranteed).

Strict Guardrails (#092, #120, #131, #139):
  - 100% frozen base `#098` weights (`requires_grad=False`) and frozen `length_predictor`.
  - ZERO edits to `SimplexFlowBrocaV43` or any existing tracked file.
  - ZERO `.index_copy_`, ZERO `.double()` / `float64`, ZERO coupled `.to(device=..., dtype=...)`,
    ZERO unconditional `non_blocking=True`.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import (
    SimplexFlowBrocaV43,
    _compute_rarity_pointer_loss,
)
from model.phase4_v43_utf8_utils import decode_simplex_utf8_viterbi
from model.phase4_v46_cartridge_left_brain import (
    DEFAULT_BLOCK_TARGETS,
    DEFAULT_TOP_TARGETS,
    LoRALinear,
    inject_lora,
)
from model.semi_parallel_broca_lora_v1 import (
    _sample_utf8_safe_corrupt_ids,
    group_utf8_char_units,
    is_utf8_cont_byte,
    is_utf8_lead_byte,
)

__all__ = [
    "ARM_S0_FROZEN",
    "ARM_T0_B4",
    "ARM_T1_B2",
    "ARM_T2_B1",
    "LORA_ADAPTER_ARMS",
    "ARM_BLOCK_SIZES",
    "VALID_ARM_MODES",
    "is_utf8_cont_byte",
    "is_utf8_lead_byte",
    "group_utf8_char_units",
    "compute_utf8_block_cuts",
    "PureMaskBlockLadderBrocaV1",
]

ARM_S0_FROZEN = "s0_frozen098"
ARM_T0_B4 = "t0_puremask_b4"
ARM_T1_B2 = "t1_puremask_b2"
ARM_T2_B1 = "t2_puremask_b1"

LORA_ADAPTER_ARMS: Tuple[str, ...] = (
    ARM_T0_B4,
    ARM_T1_B2,
    ARM_T2_B1,
)

ARM_BLOCK_SIZES: Dict[str, int] = {
    ARM_T0_B4: 4,
    ARM_T1_B2: 2,
    ARM_T2_B1: 1,
}

VALID_ARM_MODES: Tuple[Optional[str], ...] = (
    None,
    ARM_S0_FROZEN,
    ARM_T0_B4,
    ARM_T1_B2,
    ARM_T2_B1,
)


def compute_utf8_block_cuts(
    row_ids: Sequence[int],
    l_b: int,
    block_size: int = 4,
) -> List[int]:
    """Partition `[0, l_b)` into contiguous UTF-8-safe block cuts of size `block_size`.

    Guarantees:
      - Covers the entire `[0, l_b)` span (`cuts[0] == 0` and `cuts[-1] == l_b`).
      - Never splits a multi-byte UTF-8 character across any cut boundary.
      - For `block_size == 1`, every indivisible UTF-8 char unit becomes its own cut.
    """
    lim = max(0, int(l_b))
    if lim <= 0:
        return [0, 0]
    bs = max(1, int(block_size))
    units = group_utf8_char_units(row_ids, lim)
    if not units:
        return [0, lim]

    cuts: List[int] = [0]
    cur_start = 0
    for _s, e in units:
        if (e - cur_start) >= bs:
            cuts.append(int(e))
            cur_start = int(e)
    if cuts[-1] < lim:
        cuts.append(lim)
    if len(cuts) < 2:
        cuts.append(lim)
    return cuts


class PureMaskBlockLadderBrocaV1(nn.Module):
    """Pluggable 3-Arm Pure `t=0` Masked Simplex Block-Ladder Wrapper over Frozen `#098` (#146)."""

    def __init__(
        self,
        base: SimplexFlowBrocaV43,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        lora_r: int = 16,
        lora_alpha: float = 16.0,
        block_targets: Sequence[str] = DEFAULT_BLOCK_TARGETS,
        top_targets: Sequence[str] = DEFAULT_TOP_TARGETS,
        identical_adapter_init: bool = True,
        default_sample_temp: float = 0.55,
        default_top_k: int = 12,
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
        self.default_sample_temp = float(default_sample_temp)
        self.default_top_k = int(default_top_k)

        self._lora: Dict[str, LoRALinear] = {}
        for name, mod in inject_lora(self.base, self.block_targets, self.top_targets).items():
            self._lora[name] = mod

        for mod in self._lora.values():
            for arm_name in LORA_ADAPTER_ARMS:
                if arm_name not in mod.lora_A:
                    mod.add_adapter(arm_name, r=self.lora_r, alpha=self.lora_alpha)
            if identical_adapter_init:
                with torch.no_grad():
                    a_ref = mod.lora_A[ARM_T0_B4].detach().clone()
                    b_ref = mod.lora_B[ARM_T0_B4].detach().clone()
                    for other_arm in (ARM_T1_B2, ARM_T2_B1):
                        mod.lora_A[other_arm].copy_(a_ref)
                        mod.lora_B[other_arm].copy_(b_ref)

        self.arm_mode: Optional[str] = None
        self._fwd_pass_sum: float = 0.0
        self._fwd_beat_count: int = 0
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
    # Forward-pass telemetry tracker (tracks across Best-of-K & closed-loop)
    # ------------------------------------------------------------------
    def reset_forward_pass_stats(self) -> None:
        self._fwd_pass_sum = 0.0
        self._fwd_beat_count = 0

    def mean_forward_passes_per_beat(self) -> float:
        if self._fwd_beat_count <= 0:
            return 0.0
        return float(self._fwd_pass_sum) / float(self._fwd_beat_count)

    # ------------------------------------------------------------------
    # Strict adapter mode switching & parameter isolation (#120)
    # ------------------------------------------------------------------
    def set_arm_mode(self, mode: Optional[str]) -> None:
        """Activate a specific arm (`None`/`'s0_frozen098'`, `'t0_puremask_b4'`, `'t1_puremask_b2'`, `'t2_puremask_b1'`)."""
        norm_mode: Optional[str] = None if (mode is None or mode == ARM_S0_FROZEN) else str(mode)
        if norm_mode not in (None, ARM_T0_B4, ARM_T1_B2, ARM_T2_B1):
            raise ValueError(f"Unsupported arm mode {mode!r}; expected one of {VALID_ARM_MODES}")

        for p in self.base.parameters():
            p.requires_grad_(False)
        if self.length_predictor is not None:
            for p in self.length_predictor.parameters():
                p.requires_grad_(False)

        for mod in self._lora.values():
            mod.set_active_adapter(norm_mode)
            if norm_mode is not None and norm_mode in mod.lora_A:
                mod.lora_A[norm_mode].requires_grad_(True)
                mod.lora_B[norm_mode].requires_grad_(True)

        self.arm_mode = norm_mode

    def _arm_named_parameters(self, mode: str) -> List[Tuple[str, nn.Parameter]]:
        if mode not in LORA_ADAPTER_ARMS:
            raise ValueError(f"Expected trainable arm in {LORA_ADAPTER_ARMS}, got {mode!r}")
        out: List[Tuple[str, nn.Parameter]] = []
        for name, mod in self._lora.items():
            if mode in mod.lora_A:
                out.append((f"lora.{name}.{mode}.A", mod.lora_A[mode]))
                out.append((f"lora.{name}.{mode}.B", mod.lora_B[mode]))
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
            "format": "pure_mask_block_ladder_lora_v1_task_146",
            "arm_mode": str(mode),
            "block_size": int(ARM_BLOCK_SIZES[mode]),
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
    # Forward & Pure t=0 Masked Simplex Canvas Helper
    # ------------------------------------------------------------------
    def forward(
        self, *args: Any, **kwargs: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        return self.base(*args, **kwargs)

    def _build_pure_t0_masked_canvas(
        self,
        locked_bool: torch.Tensor,
        locked_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build a strict zero-leak Pure `t=0` Masked Simplex canvas.

        - Unlocked slots (`~locked_bool`): `z_t = 0.0` (deterministic uniform `p_t = 1/V`,
          ZERO `t_row * gamma` ground-truth leak, ZERO Gaussian noise) and `t_slot = 0.0`.
        - Locked slots (`locked_bool`): `z_t = +simplex_gamma` at `locked_ids` (`0.0` elsewhere)
          and `t_slot = 1.0`.
        """
        bsz, l_cap = int(locked_bool.size(0)), int(locked_bool.size(1))
        device = locked_bool.device
        z_t = torch.zeros((bsz, l_cap, self.vocab_size), device=device, dtype=torch.float32)
        z_t = self.base._pin_locked_vertices(z_t, locked_bool, locked_ids)
        t_slot = locked_bool.float()
        return z_t, t_slot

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
        pad_idx = (
            int(pad_token_id) if 0 <= int(pad_token_id) < self.vocab_size else (self.vocab_size - 1)
        )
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
    # Pure t=0 Masked Simplex Block-Ladder Training Loss
    # ------------------------------------------------------------------
    def compute_loss_pure_mask_block(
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
        block_size: Optional[int] = None,
        prefix_dropout_prob: float = 0.25,
        canvas_margin: int = 4,
        max_canvas_len: int = 28,
        pad_token_id: int = 256,
        stutter_weight: float = 2.0,
        force_full_mask: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Pure `t=0` Masked Simplex block loss with ZERO `t_row * gamma` answer leak.

        - Samples a UTF-8-safe wave `w_b ~ Uniform{0, ..., n_blk - 1}` for each row.
        - Applies `prefix_dropout_prob = 0.25` (`12.5%` dropped to unlocked + `12.5%`
          corrupted to random UTF-8-safe token `!= tgt_ids`) across locked prefix `< pref_end`.
        - Builds a deterministic Pure `t=0` canvas (`z_t = 0.0`, `t_slot = 0.0` on ALL unlocked
          slots — STRICTLY ZERO `tgt_ids` leak into `z_t`!).
        - Returns `(total_loss, metrics)` with explicit zero-leak `ce_active_t0`.
        """
        eff_bs = (
            int(block_size)
            if block_size is not None
            else int(ARM_BLOCK_SIZES.get(str(self.arm_mode), 4))
        )
        eff_bs = max(1, eff_bs)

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
            if bool(force_full_mask):
                if l_b > 0:
                    active_blk_mask[b, :l_b] = True
                continue

            cuts = compute_utf8_block_cuts(ids_cpu[b], l_b, block_size=eff_bs)
            n_blk = max(1, len(cuts) - 1)
            w_b = int(torch.randint(0, n_blk, (1,), device=device).item())
            pref_end = int(cuts[w_b])
            blk_end = int(cuts[w_b + 1])

            if pref_end > 0:
                prefix_slot_mask[b, :pref_end] = True
                for s, e in group_utf8_char_units(ids_cpu[b], pref_end):
                    if drop_half <= 0.0:
                        locked_bool[b, s:e] = True
                    else:
                        u_r = float(torch.rand((), device=device).item())
                        if u_r < drop_half:
                            # 12.5%: dropped to unlocked so Broca must read z_chunk_wht (#092 guard)
                            locked_bool[b, s:e] = False
                        elif u_r < 2.0 * drop_half:
                            # 12.5%: locked & corrupted to random UTF-8-safe token != tgt_ids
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

        # Pure t=0 masked canvas: STRICTLY ZERO tgt_ids in z_t on any unlocked slot!
        z_t, t_slot = self._build_pure_t0_masked_canvas(locked_bool, locked_ids)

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
        loss_ce_active_blk_only = (
            F.nll_loss(log_p1[active_blk_mask], tgt_ids[active_blk_mask])
            if bool(active_blk_mask.any())
            else zero
        )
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

        # Full-strength t_w = 1.0 for anti-stutter & pointer supervision in 1-step t=0 regime
        t_row_ones = torch.ones((bsz,), device=device, dtype=torch.float32)
        loss_stutter = self._compute_stutter_loss(
            p1_hat=p1_hat,
            tgt_ids=tgt_ids,
            valid_slot=valid_slot,
            clean_locked=clean_locked,
            t_row=t_row_ones,
        )
        t_w_active = torch.ones((bsz, l_cap), device=device, dtype=torch.float32)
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
            "ce_active_t0": float(loss_ce_active_blk_only.detach().item()),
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
            "block_size": float(eff_bs),
        }
        return total_loss, metrics

    def compute_loss(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Dispatch `compute_loss` using the active arm's `block_size`."""
        if "block_size" not in kwargs or kwargs["block_size"] is None:
            kwargs["block_size"] = int(ARM_BLOCK_SIZES.get(str(self.arm_mode), 4))
        return self.compute_loss_pure_mask_block(*args, **kwargs)

    # ------------------------------------------------------------------
    # 1-Forward-Per-Wave Inference (ZERO 6-step ODE!)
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
        pad_idx = (
            int(pad_token_id) if 0 <= int(pad_token_id) < self.vocab_size else (self.vocab_size - 1)
        )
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
        canvas_bool = (
            torch.arange(l_canvas_max, device=device).unsqueeze(0) < l_item_canvas.unsqueeze(1)
        )
        canvas_mask = canvas_bool.float()
        return pad_idx, pred_len, l_ref, l_item_canvas, l_canvas_max, canvas_bool, canvas_mask

    @staticmethod
    def _infer_k_group_size(
        z_chunk_wht: torch.Tensor,
        k_group_size: Optional[int],
        sample_temp: float,
    ) -> int:
        if k_group_size is not None:
            return max(1, int(k_group_size))
        bsz = int(z_chunk_wht.size(0))
        if bsz < 2 or float(sample_temp) <= 0.0:
            return 1
        # Auto-detect `sample_simplex_best_of_k_p1` repeated-candidate layout (default K=4)
        z_det = z_chunk_wht.detach()
        for cand_k in (4, 8, 2):
            if bsz % cand_k == 0:
                reshaped = z_det.view(bsz // cand_k, cand_k, -1)
                if bool(torch.equal(reshaped[:, :1, :].expand_as(reshaped), reshaped)):
                    return cand_k
        return 1

    def _apply_topk_gumbel_perturbation(
        self,
        p1_slice: torch.Tensor,
        sampled_row_mask: torch.Tensor,
        sample_temp: float,
        top_k: int,
        pad_idx: int,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """Apply top-k Gumbel-max perturbation on sampled rows while keeping greedy rows exact.

        Returns probability tensors suitable for `decode_simplex_utf8_viterbi` so that
        strict RFC 3629 UTF-8 validity is guaranteed even under temperature sampling.
        """
        if float(sample_temp) <= 0.0 or not bool(sampled_row_mask.any()):
            return p1_slice

        device = p1_slice.device
        out_probs = p1_slice.clone()
        samp_idx = torch.nonzero(sampled_row_mask, as_tuple=False).squeeze(-1)
        p_sub = p1_slice.index_select(0, samp_idx).float()

        log_p = torch.log(p_sub.clamp(min=1e-9))
        # Mask special/pad IDs from top-k selection so top-k captures real lexical alternatives
        logits_for_topk = log_p / max(float(sample_temp), 1e-4)
        for sid in (256, 257, 258, 259, int(pad_idx)):
            if 0 <= sid < self.vocab_size:
                logits_for_topk[..., sid] = -1e4

        k_eff = min(max(1, int(top_k)), self.vocab_size)
        top_vals, top_idx = torch.topk(logits_for_topk, k=k_eff, dim=-1)

        u = torch.rand(
            top_vals.shape,
            device=device,
            dtype=torch.float32,
            generator=generator,
        ).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))

        max_top = top_vals.max(dim=-1, keepdim=True).values
        min_top = top_vals.min(dim=-1, keepdim=True).values
        # Non-top-k entries remain finite (smooth UTF-8 fallback) yet strictly below top-k
        perturbed = logits_for_topk - (max_top - min_top + 12.0)
        perturbed.scatter_(dim=-1, index=top_idx, src=top_vals + gumbel)
        p_pert = F.softmax(perturbed, dim=-1)

        out_probs[samp_idx] = p_pert
        return out_probs

    @staticmethod
    def _opt_index_select(t: Optional[torch.Tensor], idx: torch.Tensor) -> Optional[torch.Tensor]:
        if t is None:
            return None
        return t.index_select(0, idx)

    @torch.no_grad()
    def _sample_pure_mask_block_waves(
        self,
        block_size: int,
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
        use_true_len: bool,
        true_len: Optional[torch.Tensor],
        canvas_margin: int,
        max_canvas_len: int,
        valid_threshold: float,
        pad_token_id: int,
        tokenizer: Optional[Any],
        generator: Optional[torch.Generator],
        return_round_trace: bool,
        k_group_size: Optional[int],
        sample_temp: float,
        top_k: int,
    ) -> Dict[str, Any]:
        """1-Forward-Per-Wave Pure `t=0` Masked Block Sampling (ZERO 6-step ODE)."""
        bsz, device = int(z_chunk_wht.size(0)), z_chunk_wht.device
        eff_bs = max(1, int(block_size))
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

        eff_k_group = self._infer_k_group_size(z_chunk_wht, k_group_size, sample_temp)
        row_is_sampled: List[bool] = [
            (eff_k_group > 1 and (i % eff_k_group) != 0 and float(sample_temp) > 0.0)
            for i in range(bsz)
        ]

        ref_cpu = l_ref.detach().cpu().tolist()
        cap_cpu = l_item_canvas.detach().cpu().tolist()
        target_lens: List[int] = [
            int(ref_cpu[i]) if bool(use_true_len) else int(cap_cpu[i])
            for i in range(bsz)
        ]

        locked_bool = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.bool)
        locked_ids = torch.full((bsz, l_canvas_max), pad_idx, device=device, dtype=torch.long)
        last_p1 = torch.zeros(
            (bsz, l_canvas_max, self.vocab_size), device=device, dtype=torch.float32
        )
        committed_confs = torch.zeros((bsz, l_canvas_max), device=device, dtype=torch.float32)

        cursors: List[int] = [0 for _ in range(bsz)]
        finished: List[bool] = [False for _ in range(bsz)]
        gen_lens_list: List[int] = [1 for _ in range(bsz)]
        row_fwd_passes: List[int] = [0 for _ in range(bsz)]
        row_utf8_repairs: List[int] = [0 for _ in range(bsz)]

        # Allow enough waves to cover the full canvas (including a final stop-check wave if needed)
        max_waves = max(1, int(math.ceil(float(l_canvas_max) / float(eff_bs))) + 1)
        p_copy_sum = 0.0
        p_copy_cnt = 0
        round_trace: Optional[List[Dict[str, torch.Tensor]]] = [] if return_round_trace else None

        for wave_idx in range(max_waves):
            active_rows = [i for i in range(bsz) if not finished[i]]
            if not active_rows:
                break

            for i in active_rows:
                row_fwd_passes[i] += 1

            n_act = len(active_rows)
            all_active = n_act == bsz
            if all_active:
                lb_act = locked_bool
                li_act = locked_ids
                cm_act = canvas_mask
                cb_act = canvas_bool
                zc_act = z_chunk_wht
                zm_act = z_macro_wht
                hm_act = has_macro
                bi_act = beat_idx
                ct_act = ctx_tokens
                cmk_act = ctx_mask
                at_act = a_tokens
                ai_act = a_ids
                am_act = a_mask
                lr_act = l_ref
            else:
                act_idx = torch.tensor(active_rows, device=device, dtype=torch.long)
                lb_act = locked_bool.index_select(0, act_idx)
                li_act = locked_ids.index_select(0, act_idx)
                cm_act = canvas_mask.index_select(0, act_idx)
                cb_act = canvas_bool.index_select(0, act_idx)
                zc_act = z_chunk_wht.index_select(0, act_idx)
                zm_act = self._opt_index_select(z_macro_wht, act_idx)
                hm_act = self._opt_index_select(has_macro, act_idx)
                bi_act = self._opt_index_select(beat_idx, act_idx)
                ct_act = self._opt_index_select(ctx_tokens, act_idx)
                cmk_act = self._opt_index_select(ctx_mask, act_idx)
                at_act = self._opt_index_select(a_tokens, act_idx)
                ai_act = self._opt_index_select(a_ids, act_idx)
                am_act = self._opt_index_select(a_mask, act_idx)
                lr_act = l_ref.index_select(0, act_idx)

            # 1. Build Pure t=0 Masked Simplex Canvas (ZERO noise, ZERO tgt_ids leak)
            z_t_act, t_slot_act = self._build_pure_t0_masked_canvas(lb_act, li_act)

            # 2. ONE single forward pass for this wave!
            p1_act, gate_act, aux_act = self.base(
                z_t_act,
                t_slot_act,
                cm_act,
                zc_act,
                z_macro_wht=zm_act,
                has_macro=hm_act,
                beat_idx=bi_act,
                ctx_tokens=ct_act,
                ctx_mask=cmk_act,
                a_tokens=at_act,
                a_ids=ai_act,
                a_mask=am_act,
                locked_mask=lb_act.float(),
                locked_ids=li_act,
                l_ref=lr_act,
            )
            p1_act_f = p1_act.float()
            gate_prob_act = torch.sigmoid(gate_act.float())
            raw_argmax_act = p1_act_f.argmax(dim=-1)

            if bool(cb_act.any()):
                p_copy_sum += float(aux_act["p_copy"].squeeze(-1)[cb_act].mean().item())
                p_copy_cnt += 1

            # 3. Vectorized suffix shift + optional top-k Gumbel perturbation + ONE batched UTF-8 Viterbi
            rem_lens_list = [max(1, target_lens[i] - cursors[i]) for i in active_rows]
            max_rem = max(rem_lens_list)
            cur_t = torch.tensor(
                [cursors[i] for i in active_rows], device=device, dtype=torch.long
            )
            rem_lens_t = torch.tensor(rem_lens_list, device=device, dtype=torch.long)
            slot_offsets = torch.arange(max_rem, device=device, dtype=torch.long).unsqueeze(0)
            gather_pos = (cur_t.unsqueeze(1) + slot_offsets).clamp(max=l_canvas_max - 1)
            p1_shifted = p1_act_f.gather(
                1, gather_pos.unsqueeze(-1).expand(n_act, max_rem, self.vocab_size)
            )

            samp_mask_act = torch.tensor(
                [row_is_sampled[i] for i in active_rows], device=device, dtype=torch.bool
            )
            p1_for_viterbi = self._apply_topk_gumbel_perturbation(
                p1_slice=p1_shifted,
                sampled_row_mask=samp_mask_act,
                sample_temp=float(sample_temp),
                top_k=int(top_k),
                pad_idx=pad_idx,
                generator=generator,
            )

            cand_shifted, _n_rep_w, per_row_rep_w = decode_simplex_utf8_viterbi(
                p1_for_viterbi,
                rem_lens_t,
                pad_token_id=int(pad_token_id),
                return_per_row=True,
            )

            cand_cpu = cand_shifted.detach().cpu().tolist()
            gate_cpu = gate_prob_act.detach().cpu().tolist()
            raw_arg_cpu = raw_argmax_act.detach().cpu().tolist()
            rep_cpu = per_row_rep_w.detach().cpu().tolist()

            # 4. Commit next UTF-8-safe block for each active row
            for loc_i, i in enumerate(active_rows):
                cur = cursors[i]
                tgt_l = target_lens[i]
                last_p1[i] = p1_act_f[loc_i]

                if cur >= tgt_l:
                    finished[i] = True
                    gen_lens_list[i] = max(1, cur)
                    continue

                if (not bool(use_true_len)) and cur >= 1:
                    if (
                        float(gate_cpu[loc_i][cur]) < float(valid_threshold)
                        or int(raw_arg_cpu[loc_i][cur]) == pad_idx
                    ):
                        finished[i] = True
                        gen_lens_list[i] = cur
                        continue

                rem_l = rem_lens_list[loc_i]
                cand_row = cand_cpu[loc_i][:rem_l]
                units = group_utf8_char_units(cand_row, rem_l)

                rel_end = 0
                hit_stop = False
                for u_s, u_e in units:
                    abs_s = cur + u_s
                    if (not bool(use_true_len)) and abs_s >= 1:
                        if (
                            float(gate_cpu[loc_i][abs_s]) < float(valid_threshold)
                            or int(raw_arg_cpu[loc_i][abs_s]) == pad_idx
                        ):
                            hit_stop = True
                            break
                    rel_end = u_e
                    if rel_end >= eff_bs:
                        break

                if rel_end > 0:
                    bnd = min(cur + rel_end, tgt_l)
                    commit_ids = cand_shifted[loc_i, : (bnd - cur)]
                    locked_bool[i, cur:bnd] = True
                    locked_ids[i, cur:bnd] = commit_ids
                    commit_probs = p1_act_f[loc_i, cur:bnd].gather(
                        -1, commit_ids.clamp(0, self.vocab_size - 1).unsqueeze(-1)
                    ).squeeze(-1)
                    committed_confs[i, cur:bnd] = commit_probs
                    cursors[i] = bnd
                    row_utf8_repairs[i] += int(rep_cpu[loc_i])

                if hit_stop or cursors[i] >= tgt_l:
                    finished[i] = True
                    gen_lens_list[i] = max(1, cursors[i])

            if round_trace is not None:
                bp_all, bi_all = last_p1.max(dim=-1)
                round_trace.append(
                    {
                        "wave_idx": torch.tensor(wave_idx, dtype=torch.long),
                        "n_active_rows": torch.tensor(n_act, dtype=torch.long),
                        "locked_mask": locked_bool.clone(),
                        "locked_ids": locked_ids.clone(),
                        "best_prob": bp_all.clone(),
                        "best_id": bi_all.clone(),
                    }
                )

        # Finalize outputs
        gen_ids = torch.full((bsz, l_canvas_max), int(pad_token_id), device=device, dtype=torch.long)
        gen_lens = torch.ones((bsz,), device=device, dtype=torch.long)
        gen_confs = torch.zeros((bsz,), device=device, dtype=torch.float32)
        gen_texts: List[str] = []

        for i in range(bsz):
            n_keep = max(1, int(gen_lens_list[i]) if finished[i] else max(1, cursors[i]))
            n_keep = min(n_keep, l_canvas_max)
            gen_lens[i] = n_keep
            gen_ids[i, :n_keep] = locked_ids[i, :n_keep]
            gen_confs[i] = committed_confs[i, :n_keep].mean()
            gen_texts.append(self.base._decode_ids(tokenizer, gen_ids[i, :n_keep].tolist()))

        total_fwd = float(sum(row_fwd_passes))
        mean_fwd = total_fwd / float(max(1, bsz))
        self._fwd_pass_sum += total_fwd
        self._fwd_beat_count += int(bsz)

        per_row_repairs_t = torch.tensor(row_utf8_repairs, device=device, dtype=torch.long)
        out: Dict[str, Any] = {
            "gen_ids": gen_ids,
            "gen_lens": gen_lens,
            "pred_len": pred_len,
            "p1_final": last_p1,
            "gen_texts": gen_texts,
            "gen_confs": gen_confs,
            "mean_p_copy": p_copy_sum / float(max(1, p_copy_cnt)),
            "mean_revisions_per_beat": 0.0,
            "n_utf8_repairs": int(per_row_repairs_t.sum().item()),
            "n_utf8_repairs_per_row": per_row_repairs_t,
            "mean_forward_passes_per_beat": mean_fwd,
            "forward_passes_per_row": list(row_fwd_passes),
        }
        if round_trace is not None:
            out["round_trace"] = round_trace
        return out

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
        k_group_size: Optional[int] = None,
        sample_temp: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Drop-in `sample_batch_revisable` dispatching by `self.arm_mode`."""
        if self.arm_mode in ARM_BLOCK_SIZES:
            eff_temp = (
                self.default_sample_temp if sample_temp is None else float(sample_temp)
            )
            eff_topk = self.default_top_k if top_k is None else int(top_k)
            return self._sample_pure_mask_block_waves(
                block_size=ARM_BLOCK_SIZES[self.arm_mode],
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
                use_true_len=use_true_len,
                true_len=true_len,
                canvas_margin=canvas_margin,
                max_canvas_len=max_canvas_len,
                valid_threshold=valid_threshold,
                pad_token_id=pad_token_id,
                tokenizer=tokenizer,
                generator=generator,
                return_round_trace=return_round_trace,
                k_group_size=k_group_size,
                sample_temp=eff_temp,
                top_k=eff_topk,
            )

        # `None` / `"s0_frozen098"`: bit-exact delegation to frozen #098
        out = self.base.sample_batch_revisable(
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
        bsz = int(z_chunk_wht.size(0))
        s0_fwd = float(max(1, int(num_rounds)) * max(1, int(ode_steps_per_round)))
        self._fwd_pass_sum += s0_fwd * float(bsz)
        self._fwd_beat_count += bsz
        out["mean_forward_passes_per_beat"] = s0_fwd
        return out
