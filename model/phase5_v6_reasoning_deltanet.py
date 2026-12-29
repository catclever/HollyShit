"""Phase 5 v6 Reasoning Pure-z_god Right Brain (`GatedDeltaNet` + Read-Only Episodic Bank).

Implements the Phase 5 v6 Reasoning Pure-`z_god` (`d_z=1024`, `radius=32.0`, `num_sem_slots=0`)
Right-Brain planner coupled to frozen Phase 1 v3 (`HolographicCharEncoderV3CUDA`) and frozen
Phase 4 v4.3 (`SimplexFlowBrocaV43`), supporting controlled ablation arms:

  - Control (`v5_mamba_pooled`):
    Pools prompt beats into a single summary `ctx_z_raw` (no prompt sequence prefill, no
    `PromptCrossReadoutV6`, `ClauseMambaStreamV5` SSM).
  - Arm A (`gated_deltanet_pure`):
    100% pure state-space associative matrix memory (`GatedDeltaNetStreamV6`, ZERO Transformer
    softmax self-attention) + sequential prompt prefill + read-only `PromptCrossReadoutV6` (read-only
    over prompt beats) + adaptive `0..N` `<think>` -> `<answer>` two-phase planning.
  - Arm B (`gated_deltanet_hybrid1`):
    Same as Arm A + single `SharedBeatRetrievalHeadV6` reading causal beat cache
    `[prompt_beats, think_beats, answer_beats_so_far]`, parameter-matched to Arm A within `< 2%`.
  - Arm A R2 (`gated_deltanet_pure_r2`):
    Round-2 pure-linear upgrade (ZERO Transformer softmax self-attention):
      1) Pure-linear `Bi-GatedDeltaNet` ONLY on turn-start read-only `[prompt_beats]` (`#039`/`#040`)
         producing contextualized `H_prompt` (`prompt_ctx_h`) for `PromptCrossReadoutV6`, plus
         recurrent `r_prev_prompt` readout feedback into `micro_in_proj` for multi-hop chaining.
      2) Query-side residual hidden adapter (`sel_hidden_proj` + zero-init `selector_query_proj`)
         + on-policy noisy query mixing during training + intact-clause `FrozenKnowledgePool`
         (`build_clause_intact_knowledge_pool`) keeping `Entity+Action+Value` intact in one span.
  - Scheme B (`gated_deltanet_ptrgen`):
    Pure-linear unidirectional `GatedDeltaNet` (ZERO Transformer softmax self-attention, NO
    `Bi-GatedDeltaNet` prompt blending) + isolated `PromptCrossReadoutV6(use_ctx_h=False)` +
    `r_prev_prompt` feedback + `LatentPromptPointerHeadV6` (`#039`/`#040` compliant, zero `pos_emb`,
    `0.5*mean + 0.5*amax` multi-head scoring, sphere-normalized ST Top-1 copy, visited-beat masking
    during `<think>`, domain-agnostic cosine self-supervision, pointer-narrowed `A_active` pool).

Graveyard compliance:
  - `#035`, `#036`, `#076`, `#080`: Per-dim whitening via `PureZGodWhitenerV5`, Principal-128
    geodesic flow (`K=4`), zero linear `tau*z_1` bridge, anti-stagnation NCE + soft progression.
  - `#039`: `FrozenKnowledgePool` & `PromptCrossReadoutV6` strictly reject/exclude model
    self-generated beats from the read-only knowledge/prompt episodic pools.
  - `#040`: Zero slot `pos_emb` in `KnowledgeSelectorV5` and `PromptCrossReadoutV6`.
  - Apple MPS / CUDA AMP safety: All LayerNorms use `MPSafeLayerNorm`; matrix state updates,
    spherical primitives, and softmax masking run inside `_fp32_guard` with `float("-inf")`.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.infra.bicameral_runtime_utils import load_frozen_phase1_v3_encoder
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import (
    sample_simplex_best_of_k_p1,
    split_into_bilingual_micro_chunks,
    split_into_micro_chunks_by_tokens,
)
from model.phase5_v5_pure_zgod_right_brain_cuda import (
    AntiStagnationInfoNCELossV5,
    ClauseMambaStreamV5,
    FrozenKnowledgePool,
    KnowledgeSelectorV5,
    MPSafeLayerNorm,
    ModeQuerySubspaceGeodesicHeadV5,
    PureZGodWhitenerV5,
    _balanced_bce_with_logits,
    _cast_for_mod,
    _fp32_guard,
    _spherical_cavity_jitter_unit,
    load_frozen_simplex_broca_v43,
    project_tangent,
    spherical_exp_map,
    spherical_log_map,
    spherical_tangent_advance,
)

__all__ = [
    "VALID_BACKBONE_MODES",
    "GatedDeltaNetBlockV6",
    "GatedDeltaNetStreamV6",
    "PromptCrossReadoutV6",
    "LatentPromptPointerHeadV6",
    "SharedBeatRetrievalHeadV6",
    "SoftTurnSpokenSubspaceDeflatorV6",
    "build_clause_intact_knowledge_pool",
    "Phase5V6ReasoningPlanner",
    "Phase5V6RightBrain",
    "export_phase5_v6_safetensors",
    "load_phase5_v6_planner",
    # Re-exported Phase 5 v5 / P1 / P4 primitives for unified downstream imports
    "PureZGodWhitenerV5",
    "ModeQuerySubspaceGeodesicHeadV5",
    "AntiStagnationInfoNCELossV5",
    "FrozenKnowledgePool",
    "KnowledgeSelectorV5",
    "ClauseMambaStreamV5",
    "MPSafeLayerNorm",
    "_fp32_guard",
    "_balanced_bce_with_logits",
    "spherical_exp_map",
    "spherical_log_map",
    "spherical_tangent_advance",
    "load_frozen_phase1_v3_encoder",
    "load_frozen_simplex_broca_v43",
]

VALID_BACKBONE_MODES = (
    "v5_mamba_pooled",
    "gated_deltanet_pure",
    "gated_deltanet_hybrid1",
    "gated_deltanet_pure_r2",
    "gated_deltanet_ptrgen",
)

_PRIMARY_CLAUSE_DELIMS = set("。！？!?；;\n")
_CLAUSE_CLOSING_CHARS = set("”\"’')）】]』》")


# ---------------------------------------------------------------------------
# 0. Intact-Clause FrozenKnowledgePool Builder (#039 / #040 Compliant)
# ---------------------------------------------------------------------------


def _chunk_micro_text(
    text: str,
    tokenizer: Any,
    target_zh: int = 10,
    max_zh: int = 12,
    use_bilingual: bool = False,
    target_en: int = 28,
    max_en: int = 36,
) -> List[str]:
    """Chunk text using bilingual semantic-density chunker when enabled, else legacy token chunker."""
    if use_bilingual:
        return split_into_bilingual_micro_chunks(
            text,
            tokenizer,
            target_zh_tokens=int(target_zh),
            max_zh_tokens=int(max_zh),
            target_en_tokens=int(target_en),
            max_en_tokens=int(max_en),
        )
    return split_into_micro_chunks_by_tokens(
        text,
        tokenizer,
        target_chunk_tokens=int(target_zh),
        max_chunk_tokens=int(max_zh),
    )


def _split_text_intact_clauses(
    text: str,
    tokenizer: Any,
    max_span_tokens: int = 28,
    use_bilingual_chunker: bool = False,
) -> List[str]:
    """Split text along primary clause delimiters so `Entity+Action+Value` stays intact in 1 span."""
    if not text:
        return []
    clauses: List[str] = []
    n = len(text)
    start = 0
    i = 0
    while i < n:
        if text[i] in _PRIMARY_CLAUSE_DELIMS:
            end = i + 1
            while end < n and text[end] in _CLAUSE_CLOSING_CHARS:
                end += 1
            seg = text[start:end]
            if seg.strip():
                clauses.append(seg)
            start = end
            i = end
        else:
            i += 1
    if start < n:
        rem = text[start:n]
        if rem.strip():
            clauses.append(rem)
    if not clauses:
        clauses = [text]

    out: List[str] = []
    max_l = max(1, int(max_span_tokens))
    for cl in clauses:
        ids = tokenizer.encode(cl, add_special_tokens=False)
        if len(ids) <= max_l:
            if ids:
                out.append(cl)
        else:
            sub_cks = _chunk_micro_text(
                cl,
                tokenizer,
                target_zh=max(1, max_l - 4),
                max_zh=max_l,
                use_bilingual=bool(use_bilingual_chunker),
                target_en=max(1, max_l - 4),
                max_en=max_l,
            )
            out.extend([s for s in sub_cks if s])
    return out


@torch.no_grad()
def build_clause_intact_knowledge_pool(
    prompt_texts: Sequence[str],
    external_knowledge_texts: Optional[Sequence[Sequence[str]]],
    encoder: Any,
    tokenizer: Any,
    whitener: PureZGodWhitenerV5,
    device: torch.device,
    max_span_tokens: int = 28,
    max_spans: int = 24,
    pad_token_id: Optional[int] = None,
    source_tag: str = "turn_start_frozen",
    use_bilingual_chunker: bool = False,
) -> FrozenKnowledgePool:
    """Build an immutable `FrozenKnowledgePool` preserving primary clauses intact in single spans.

    Avoids splitting 17..24-token `Entity+Action+Value` clauses across secondary commas while
    enforcing Graveyard `#039` (`self_generated` rejection) and `#040` (zero slot `pos_emb`).
    """
    tag_norm = str(source_tag).strip().lower()
    if tag_norm == "self_generated" or ("self" in tag_norm and "gen" in tag_norm):
        raise ValueError(
            f"Graveyard #039 violation: self-generated model history ({source_tag!r}) "
            "must NEVER enter FrozenKnowledgePool!"
        )

    bsz = len(prompt_texts)
    pad_id = (
        int(getattr(tokenizer, "pad_token_id", 256))
        if pad_token_id is None
        else int(pad_token_id)
    )
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    d_z = int(whitener.d_z)
    d_model = int(getattr(encoder, "d_model", d_z))
    max_l = max(1, int(max_span_tokens))

    per_item_spans: List[List[List[int]]] = []
    max_s_found = 1
    for b in range(bsz):
        sources: List[str] = []
        if prompt_texts[b]:
            sources.append(str(prompt_texts[b]))
        if external_knowledge_texts is not None and b < len(external_knowledge_texts):
            for kb_txt in external_knowledge_texts[b]:
                if kb_txt:
                    sources.append(str(kb_txt))

        tok_spans: List[List[int]] = []
        for src in sources:
            chunks = _split_text_intact_clauses(
                src,
                tokenizer,
                max_span_tokens=max_l,
                use_bilingual_chunker=bool(use_bilingual_chunker),
            )
            for ck in chunks:
                ids = tokenizer.encode(ck, add_special_tokens=False)[:max_l]
                if ids:
                    tok_spans.append([int(t) for t in ids])
                if len(tok_spans) >= int(max_spans):
                    break
            if len(tok_spans) >= int(max_spans):
                break
        per_item_spans.append(tok_spans)
        max_s_found = max(max_s_found, len(tok_spans))

    span_ids = torch.full((bsz, max_s_found, max_l), pad_id, device=device, dtype=torch.long)
    span_tok_mask = torch.zeros((bsz, max_s_found, max_l), device=device, dtype=torch.bool)
    span_valid = torch.zeros((bsz, max_s_found), device=device, dtype=torch.bool)
    span_z_wht = torch.zeros((bsz, max_s_found, d_z), device=device, dtype=torch.float32)
    span_tokens = torch.zeros(
        (bsz, max_s_found, max_l, d_model), device=device, dtype=torch.float32
    )

    flat_coords: List[Tuple[int, int]] = []
    flat_ids_list: List[List[int]] = []
    for b, spans_b in enumerate(per_item_spans):
        for s, ids in enumerate(spans_b):
            ln = min(len(ids), max_l)
            if ln <= 0:
                continue
            span_ids[b, s, :ln] = torch.tensor(ids[:ln], device=device, dtype=torch.long)
            span_tok_mask[b, s, :ln] = True
            span_valid[b, s] = True
            flat_coords.append((b, s))
            flat_ids_list.append(ids[:ln])

    if flat_coords:
        n_flat = len(flat_coords)
        flat_ids = torch.full((n_flat, max_l), pad_id, device=device, dtype=torch.long)
        flat_mask = torch.zeros((n_flat, max_l), device=device, dtype=torch.float32)
        for idx, seq in enumerate(flat_ids_list):
            ln = len(seq)
            flat_ids[idx, :ln] = torch.tensor(
                seq if seq else [unk_id], device=device, dtype=torch.long
            )
            flat_mask[idx, :ln] = 1.0

        for st in range(0, n_flat, 128):
            ed = min(st + 128, n_flat)
            out = encoder.encode_dual(
                flat_ids[st:ed],
                attention_mask=flat_mask[st:ed],
                return_hidden=True,
            )
            z_w = whitener.whiten(out["z_god"].float())
            h_t = out["h_tokens"].float() * flat_mask[st:ed].unsqueeze(-1)
            for local_i, (b, s) in enumerate(flat_coords[st:ed]):
                span_z_wht[b, s] = z_w[local_i]
                span_tokens[b, s] = h_t[local_i]

    return FrozenKnowledgePool.from_preencoded(
        span_z_wht=span_z_wht,
        span_valid=span_valid,
        span_tokens=span_tokens,
        span_ids=span_ids,
        span_tok_mask=span_tok_mask,
        source_tag=source_tag,
    )


# ---------------------------------------------------------------------------
# 0b. Self-Contained Differentiable Soft Gram-Schmidt Spoken Basis Tracker (#115/#121)
# ---------------------------------------------------------------------------


class SoftTurnSpokenSubspaceDeflatorV6:
    """Self-contained batched FP32 two-pass Modified Gram-Schmidt turn-wide spoken basis tracker.

    Avoids Graveyard `#114` hard 100% deflation by softly attenuating projection onto the spoken
    orthonormal basis `Q`:
        u_soft = normalize(u - alpha * (u - r_orth))
    preserving shared turn topic while providing smooth differentiable progression gradients.
    """

    def __init__(
        self,
        batch_size: int,
        d_z: int = 1024,
        r_max: int = 16,
        device: Optional[torch.device] = None,
    ) -> None:
        self.batch_size = int(batch_size)
        self.d_z = int(d_z)
        self.r_max = int(r_max)
        self.device = device if device is not None else torch.device("cpu")
        self.Q = torch.zeros(
            self.batch_size, self.r_max, self.d_z, device=self.device, dtype=torch.float32
        )
        self.q_valid = torch.zeros(
            self.batch_size, self.r_max, device=self.device, dtype=torch.bool
        )

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        # Avoid in-place mutation so prior soft_deflate() autograd graphs remain valid (#114).
        if mask is None:
            self.Q = torch.zeros_like(self.Q)
            self.q_valid = torch.zeros_like(self.q_valid)
        else:
            m = mask.to(device=self.device, dtype=torch.bool)
            if bool(m.any()):
                new_q = self.Q.clone()
                new_v = self.q_valid.clone()
                new_q[m] = 0.0
                new_v[m] = False
                self.Q = new_q
                self.q_valid = new_v

    def _two_pass_mgs_residual(
        self,
        v: torch.Tensor,
        row_indices: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        with _fp32_guard(self.device):
            r = v.to(device=self.device, dtype=torch.float32)
            if row_indices is None:
                q_snap = self.Q.detach()
                v_snap = self.q_valid.detach()
            elif isinstance(row_indices, int):
                q_snap = self.Q[row_indices : row_indices + 1].detach()
                v_snap = self.q_valid[row_indices : row_indices + 1].detach()
            else:
                idx = row_indices.to(device=self.device, dtype=torch.long)
                q_snap = self.Q.index_select(0, idx).detach()
                v_snap = self.q_valid.index_select(0, idx).detach()
            for _ in range(2):
                for slot in range(self.r_max):
                    valid = v_snap[:, slot]
                    if not bool(valid.any()):
                        continue
                    q_s = q_snap[:, slot, :]
                    coeff = (r * q_s).sum(dim=-1, keepdim=True) * valid.float().unsqueeze(-1)
                    r = r - coeff * q_s
            return r

    def deflate(
        self,
        u_target: torch.Tensor,
        row_indices: Optional[Union[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with _fp32_guard(self.device):
            u = F.normalize(
                u_target.to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-6
            )
            rem = self._two_pass_mgs_residual(u, row_indices=row_indices)
            rho_abs = rem.norm(p=2, dim=-1).clamp(min=0.0, max=1.0)
            safe_unit = F.normalize(rem, p=2, dim=-1, eps=1e-6)
            zero_mask = (rho_abs < 1e-5).unsqueeze(-1)
            u_rem_unit = torch.where(zero_mask, torch.zeros_like(safe_unit), safe_unit)
            return u_rem_unit, rho_abs

    def soft_deflate(
        self,
        u_target: torch.Tensor,
        alpha: Union[float, torch.Tensor],
        row_indices: Optional[Union[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiably attenuate spoken subspace projection: `normalize(u - alpha * (u - r_orth))`."""
        with _fp32_guard(self.device):
            u = F.normalize(
                u_target.to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-6
            )
            r_orth = self._two_pass_mgs_residual(u, row_indices=row_indices)
            rho_abs = r_orth.norm(p=2, dim=-1).clamp(min=0.0, max=1.0)
            proj_q = u - r_orth
            if isinstance(alpha, torch.Tensor):
                a = alpha.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)
                while a.ndim < u.ndim:
                    a = a.unsqueeze(-1)
            else:
                a = max(0.0, min(1.0, float(alpha)))
            u_soft_raw = u - a * proj_q
            safe_unit = F.normalize(u_soft_raw, p=2, dim=-1, eps=1e-6)
            zero_mask = (u_soft_raw.norm(p=2, dim=-1) < 1e-5).unsqueeze(-1)
            return torch.where(zero_mask, torch.zeros_like(safe_unit), safe_unit), rho_abs

    def push(
        self,
        u_spoken: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        min_norm: float = 0.15,
        row_indices: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Two-pass MGS orthogonalize `u_spoken` and insert into first free slot if norm > `min_norm`."""
        with _fp32_guard(self.device):
            u = F.normalize(
                u_spoken.detach().to(device=self.device, dtype=torch.float32),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            rem = self._two_pass_mgs_residual(u, row_indices=row_indices)
            norm = rem.norm(p=2, dim=-1)
            q_new = F.normalize(rem, p=2, dim=-1, eps=1e-6)

            if row_indices is None:
                rows_dev = torch.arange(self.batch_size, device=self.device, dtype=torch.long)
            elif isinstance(row_indices, int):
                rows_dev = torch.tensor([row_indices], device=self.device, dtype=torch.long)
            else:
                rows_dev = row_indices.to(device=self.device, dtype=torch.long)

            if active_mask is None:
                act = torch.ones(rows_dev.numel(), device=self.device, dtype=torch.bool)
            else:
                act = active_mask.to(device=self.device, dtype=torch.bool)

            sub_valid = self.q_valid.index_select(0, rows_dev)
            free_exists = (~sub_valid).any(dim=-1)
            can_insert = act & (norm > float(min_norm)) & free_exists
            if bool(can_insert.any()):
                first_free = (~sub_valid).float().argmax(dim=-1)
                loc_idx = torch.nonzero(can_insert, as_tuple=False).squeeze(-1)
                target_rows = rows_dev[loc_idx]
                slots = first_free[loc_idx]
                new_q = self.Q.clone()
                new_v = self.q_valid.clone()
                new_q[target_rows, slots, :] = q_new[loc_idx]
                new_v[target_rows, slots] = True
                self.Q = new_q
                self.q_valid = new_v
            return can_insert

    push_spoken = push


# ---------------------------------------------------------------------------
# 1. GatedDeltaNet Matrix Associative State-Space Memory (Zero Self-Attention)
# ---------------------------------------------------------------------------


class GatedDeltaNetBlockV6(nn.Module):
    """Pure state-space matrix associative memory block with Householder Delta Rule + SwiGLU FFN.

    Maintains a per-head matrix state `S in R^{B x H x d_v x d_k}` updated via exact
    Gated Householder Delta recurrence inside `_fp32_guard`:

      v_old = S_{t-1} @ k_t
      S_erased = S_{t-1} - beta_t * outer(v_old, k_t)
      S_t = alpha_t * S_erased + beta_t * outer(v_t, k_t)
      out_t = (S_t @ q_t) * silu(g_t)

    where `k_t, q_t` are L2-normalized per head, `alpha_t in (0, 1)` is the retention decay,
    and `beta_t in (0, 1)` is the delta overwrite rate. When `beta_t -> 1`, writing a new
    value `v_new` at an existing unit key `k` cleanly erases `v_old` (`(1 - beta_t) -> 0`).
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 4,
        d_k: int = 32,
        d_v: int = 32,
        ffn_hidden: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.ffn_hidden = (
            max(self.hidden_dim, int(round(self.hidden_dim * 2.5)))
            if ffn_hidden is None
            else max(1, int(ffn_hidden))
        )

        self.norm = MPSafeLayerNorm(self.hidden_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.num_heads * self.d_k, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.num_heads * self.d_k, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.num_heads * self.d_v, bias=False)
        self.g_proj = nn.Linear(self.hidden_dim, self.num_heads * self.d_v)
        self.alpha_proj = nn.Linear(self.hidden_dim, self.num_heads)
        self.beta_proj = nn.Linear(self.hidden_dim, self.num_heads)
        self.o_proj = nn.Linear(self.num_heads * self.d_v, self.hidden_dim)

        # Initialize alpha bias slightly positive (~0.88 retention) and beta near ~0.5
        with torch.no_grad():
            nn.init.constant_(self.alpha_proj.bias, 2.0)
            nn.init.zeros_(self.beta_proj.bias)
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.o_proj.bias)

        # SwiGLU residual feed-forward sub-block
        self.ffn_norm = MPSafeLayerNorm(self.hidden_dim)
        self.ffn_in = nn.Linear(self.hidden_dim, 2 * self.ffn_hidden)
        self.ffn_out = nn.Linear(self.ffn_hidden, self.hidden_dim)
        with torch.no_grad():
            nn.init.normal_(self.ffn_out.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ffn_out.bias)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros(
            (batch_size, self.num_heads, self.d_v, self.d_k),
            device=device,
            dtype=dtype,
        )

    def _delta_update_fp32(
        self,
        state_prev: torch.Tensor,
        q_t: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        alpha_t: torch.Tensor,
        beta_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_old = torch.einsum("bhvk,bhk->bhv", state_prev, k_t)
        s_erased = state_prev - torch.einsum("bhv,bhk->bhvk", beta_t * v_old, k_t)
        state_next = alpha_t * s_erased + torch.einsum("bhv,bhk->bhvk", beta_t * v_t, k_t)
        out_t = torch.einsum("bhvk,bhk->bhv", state_next, q_t)
        return out_t, state_next

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = x_t.size(0)
        curr_state = (
            self.init_state(bsz, x_t.device, dtype=torch.float32)
            if state is None
            else state.float()
        )

        x_norm = self.norm(x_t)
        q_raw = self.q_proj(x_norm).view(bsz, self.num_heads, self.d_k)
        k_raw = self.k_proj(x_norm).view(bsz, self.num_heads, self.d_k)
        v_raw = self.v_proj(x_norm).view(bsz, self.num_heads, self.d_v)
        g_gate = self.g_proj(x_norm).view(bsz, self.num_heads, self.d_v)
        alpha_raw = self.alpha_proj(x_norm)
        beta_raw = self.beta_proj(x_norm)

        with _fp32_guard(x_t.device):
            q_t = F.normalize(q_raw.float(), p=2, dim=-1, eps=1e-6)
            k_t = F.normalize(k_raw.float(), p=2, dim=-1, eps=1e-6)
            v_t = v_raw.float()
            alpha_t = torch.sigmoid(alpha_raw.float()).view(bsz, self.num_heads, 1, 1)
            beta_t = torch.sigmoid(beta_raw.float()).view(bsz, self.num_heads, 1)
            out_t, next_state = self._delta_update_fp32(
                curr_state, q_t, k_t, v_t, alpha_t, beta_t
            )

        out_gated = (out_t.to(dtype=g_gate.dtype) * F.silu(g_gate)).reshape(
            bsz, self.num_heads * self.d_v
        )
        h = x_t + self.o_proj(out_gated)

        f_gate, f_val = self.ffn_in(self.ffn_norm(h)).chunk(2, dim=-1)
        h_out = h + self.ffn_out(F.silu(f_gate) * f_val)
        return h_out, next_state

    def forward(
        self,
        x_seq: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x_seq.shape
        curr_state = (
            self.init_state(bsz, x_seq.device, dtype=torch.float32)
            if state is None
            else state.float()
        )

        x_norm = self.norm(x_seq)
        q_raw = self.q_proj(x_norm).view(bsz, seq_len, self.num_heads, self.d_k)
        k_raw = self.k_proj(x_norm).view(bsz, seq_len, self.num_heads, self.d_k)
        v_raw = self.v_proj(x_norm).view(bsz, seq_len, self.num_heads, self.d_v)
        g_seq = self.g_proj(x_norm).view(bsz, seq_len, self.num_heads, self.d_v)
        alpha_raw = self.alpha_proj(x_norm)
        beta_raw = self.beta_proj(x_norm)

        m_bool: Optional[torch.Tensor] = None
        if mask is not None:
            m_bool = (
                mask.to(device=x_seq.device)
                if mask.dtype == torch.bool
                else (mask.to(device=x_seq.device) > 0.5)
            )

        with _fp32_guard(x_seq.device):
            q_seq = F.normalize(q_raw.float(), p=2, dim=-1, eps=1e-6)
            k_seq = F.normalize(k_raw.float(), p=2, dim=-1, eps=1e-6)
            v_seq = v_raw.float()
            alpha_seq = torch.sigmoid(alpha_raw.float()).view(bsz, seq_len, self.num_heads, 1, 1)
            beta_seq = torch.sigmoid(beta_raw.float()).view(bsz, seq_len, self.num_heads, 1)

            outs: List[torch.Tensor] = []
            for t in range(seq_len):
                out_t, cand_state = self._delta_update_fp32(
                    curr_state,
                    q_seq[:, t],
                    k_seq[:, t],
                    v_seq[:, t],
                    alpha_seq[:, t],
                    beta_seq[:, t],
                )
                if m_bool is not None:
                    act_t = m_bool[:, t]
                    curr_state = torch.where(act_t.view(bsz, 1, 1, 1), cand_state, curr_state)
                    out_t = torch.where(act_t.view(bsz, 1, 1), out_t, torch.zeros_like(out_t))
                else:
                    curr_state = cand_state
                outs.append(out_t.to(dtype=g_seq.dtype))

        out_seq = torch.stack(outs, dim=1)
        out_gated = (out_seq * F.silu(g_seq)).reshape(bsz, seq_len, self.num_heads * self.d_v)
        h = x_seq + self.o_proj(out_gated)

        f_gate, f_val = self.ffn_in(self.ffn_norm(h)).chunk(2, dim=-1)
        h_seq = h + self.ffn_out(F.silu(f_gate) * f_val)
        if m_bool is not None:
            h_seq = torch.where(m_bool.unsqueeze(-1), h_seq, x_seq.to(dtype=h_seq.dtype))
        if return_state:
            return h_seq, curr_state
        return h_seq


class GatedDeltaNetStreamV6(nn.Module):
    """Multi-layer `GatedDeltaNetBlockV6` stream hardened with `MPSafeLayerNorm`."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        d_k: int = 32,
        d_v: int = 32,
        ffn_hidden: Optional[int] = None,
        input_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.input_dim = self.hidden_dim if input_dim is None else int(input_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)

        if self.input_dim != self.hidden_dim:
            self.in_bridge: Optional[nn.Module] = nn.Linear(self.input_dim, self.hidden_dim)
            self.out_bridge: Optional[nn.Module] = nn.Linear(self.hidden_dim, self.input_dim)
        else:
            self.in_bridge = None
            self.out_bridge = None

        self.layers = nn.ModuleList(
            [
                GatedDeltaNetBlockV6(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    d_k=self.d_k,
                    d_v=self.d_v,
                    ffn_hidden=ffn_hidden,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = MPSafeLayerNorm(self.input_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> List[torch.Tensor]:
        return [layer.init_state(batch_size, device, dtype=dtype) for layer in self.layers]

    def step(
        self,
        x_t: torch.Tensor,
        states: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        state_list: Sequence[Optional[torch.Tensor]] = (
            [None] * len(self.layers) if states is None else states
        )
        new_states: List[torch.Tensor] = []
        h = self.in_bridge(x_t) if self.in_bridge is not None else x_t
        for layer, st in zip(self.layers, state_list):
            h, next_st = layer.step(h, st)
            new_states.append(next_st)
        if self.out_bridge is not None:
            h = x_t + self.out_bridge(h)
        return self.final_norm(h), new_states

    def forward(
        self,
        x_seq: torch.Tensor,
        states: Optional[Sequence[Optional[torch.Tensor]]] = None,
        mask: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        state_list: Sequence[Optional[torch.Tensor]] = (
            [None] * len(self.layers) if states is None else states
        )
        new_states: List[torch.Tensor] = []
        h = self.in_bridge(x_seq) if self.in_bridge is not None else x_seq
        for layer, st in zip(self.layers, state_list):
            h, next_st = layer(h, state=st, mask=mask, return_state=True)
            new_states.append(next_st)
        if self.out_bridge is not None:
            h = x_seq + self.out_bridge(h)
        h = self.final_norm(h)
        if mask is not None:
            m_b = (
                mask.to(device=x_seq.device)
                if mask.dtype == torch.bool
                else (mask.to(device=x_seq.device) > 0.5)
            )
            h = torch.where(m_b.unsqueeze(-1), h, torch.zeros_like(h))
        if return_state:
            return h, new_states
        return h


# ---------------------------------------------------------------------------
# 2. Read-Only Prompt Episodic Bank Cross-Readout & Hybrid-1 Beat Retrieval
# ---------------------------------------------------------------------------


class PromptCrossReadoutV6(nn.Module):
    """Read-only content+role attention over frozen prompt beats (zero `pos_emb`, `#039`/`#040`).

    Queries ONLY the turn-start prompt episodic beats `(prompt_beat_u, prompt_role, prompt_mask)`
    where `prompt_role` is `0=[FACT]` or `1=[QUERY]`. Optionally consumes bidirectional linear
    prompt context `prompt_ctx_h` (`use_ctx_h=True` in R2) while remaining strictly position-free
    across prompt slots (`#040` permutation invariant) and never storing self-generated beats (`#039`).
    """

    def __init__(
        self,
        d_model: int = 256,
        d_z: int = 1024,
        num_heads: int = 4,
        d_role: int = 32,
        use_ctx_h: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_z = int(d_z)
        self.num_heads = int(num_heads)
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by num_heads={self.num_heads}"
            )
        self.d_head = self.d_model // self.num_heads
        self.d_role = int(d_role)
        self.use_ctx_h = bool(use_ctx_h)

        # ZERO pos_emb anywhere (#040 permutation invariance)
        self.role_emb = nn.Embedding(2, self.d_role)
        self.q_norm = MPSafeLayerNorm(self.d_model)
        self.kv_norm = MPSafeLayerNorm(self.d_z)
        if self.use_ctx_h:
            self.ctx_kv_norm: Optional[MPSafeLayerNorm] = MPSafeLayerNorm(self.d_model)
            kv_dim = self.d_z + self.d_model + self.d_role
        else:
            self.ctx_kv_norm = None
            kv_dim = self.d_z + self.d_role
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(kv_dim, self.d_model)
        self.v_proj = nn.Linear(kv_dim, self.d_model)
        self.o_proj = nn.Linear(self.d_model, self.d_model)

        with torch.no_grad():
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.o_proj.bias)

    def forward(
        self,
        q_state: torch.Tensor,
        prompt_beat_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        prompt_ctx_h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, m_p, _ = prompt_beat_u.shape
        device = q_state.device
        if m_p == 0:
            return (
                torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32),
                torch.zeros((bsz, 0), device=device, dtype=torch.float32),
            )

        roles = prompt_role.to(device=device, dtype=torch.long).clamp(0, 1)
        r_emb = self.role_emb(roles)
        u_norm = self.kv_norm(prompt_beat_u.to(device=device, dtype=torch.float32))
        if self.use_ctx_h and self.ctx_kv_norm is not None:
            ctx_raw = (
                torch.zeros((bsz, m_p, self.d_model), device=device, dtype=torch.float32)
                if prompt_ctx_h is None
                else prompt_ctx_h.to(device=device, dtype=torch.float32)
            )
            ctx_norm = self.ctx_kv_norm(ctx_raw)
            kv_in = torch.cat([u_norm, ctx_norm, r_emb], dim=-1)
        else:
            kv_in = torch.cat([u_norm, r_emb], dim=-1)

        q = self.q_proj(self.q_norm(q_state.float())).view(bsz, self.num_heads, 1, self.d_head)
        k = self.k_proj(kv_in).view(bsz, m_p, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, m_p, self.num_heads, self.d_head).transpose(1, 2)

        with _fp32_guard(device):
            p_mask = (
                prompt_mask.to(device=device)
                if prompt_mask.dtype == torch.bool
                else (prompt_mask.to(device=device) > 0.5)
            )
            has_any = p_mask.any(dim=-1)  # (B,)
            safe_mask = p_mask.clone()
            safe_mask[:, 0] = safe_mask[:, 0] | (~has_any)

            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (self.d_head ** -0.5)
            scores = scores.masked_fill(~safe_mask.view(bsz, 1, 1, m_p), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            attn = attn * p_mask.view(bsz, 1, 1, m_p).float()

            ctx = torch.matmul(attn, v.float()).squeeze(2).reshape(bsz, self.d_model)
            attn_mean = attn.squeeze(2).mean(dim=1)  # (B, M_p)

        out = self.o_proj(_cast_for_mod(ctx, self.o_proj.weight))
        out = out * has_any.to(dtype=out.dtype).unsqueeze(-1)
        return out, attn_mean


class LatentPromptPointerHeadV6(nn.Module):
    """Pure-linear latent pointer-generator head over read-only prompt beats (`#039`/`#040`).

    Scores ONLY turn-start read-only `(prompt_u, prompt_role, prompt_mask)` — NEVER self-generated
    `<think>` or `<answer>` beats (`#039`). Contains ZERO `pos_emb` anywhere (`#040` strict
    permutation invariance across prompt slots).

    Key mathematical invariants:
      - Multi-head (`num_heads=4`) content+role scoring aggregated strictly via
        `0.5 * mean_h + 0.5 * amax_h` (`#040`), plus length-invariant sink logit
        `sink_logit + sink_proj(q) + 0.5 * log(n_valid)`.
      - Optional `visited_mask` (`(B, M_p)` bool) masks out already-pointed prompt beats during
        `<think>` multi-hop steps while always keeping the null/sink logit finite.
      - Sphere-Normalized Straight-Through Top-1 Copy (`#040` Jacobian rule):
        normalizes `u_soft` onto the unit sphere (`u_soft_unit`) BEFORE the straight-through swap
        `u_copy_unit = u_hard.detach() + (u_soft_unit - u_soft_unit.detach())`, yielding exact
        `alpha = 1.00` prompt beats forward and non-zero normalized Jacobian backward.
      - Pointer gate `pi = sigmoid(ptr_gate_logit)` decides copy vs flow-generation blend.
    """

    def __init__(
        self,
        d_model: int = 256,
        d_z: int = 1024,
        d_ptr: int = 128,
        num_heads: int = 4,
        d_role: int = 32,
        d_level: int = 32,
        pure_scalar_gate: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_z = int(d_z)
        self.d_ptr = int(d_ptr)
        self.num_heads = int(num_heads)
        if self.d_ptr % self.num_heads != 0:
            raise ValueError(
                f"d_ptr={self.d_ptr} must be divisible by num_heads={self.num_heads}"
            )
        self.d_head = self.d_ptr // self.num_heads
        self.d_role = int(d_role)
        self.d_level = int(d_level)
        self.pure_scalar_gate = bool(pure_scalar_gate)

        # ZERO pos_emb anywhere (#040 strict permutation invariance)
        self.role_emb = nn.Embedding(2, self.d_role)  # 0=[FACT], 1=[QUERY]
        self.level_emb = nn.Embedding(3, self.d_level)  # 0=think, 1=ans_micro, 2=ans_macro

        q_in_dim = 2 * self.d_model + self.d_level
        self.q_norm = MPSafeLayerNorm(q_in_dim)
        self.k_norm = MPSafeLayerNorm(self.d_z)
        self.q_proj = nn.Linear(q_in_dim, self.d_ptr)
        self.k_proj = nn.Linear(self.d_z + self.d_role, self.d_ptr)

        self.sink_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.sink_proj = nn.Linear(q_in_dim, 1)
        with torch.no_grad():
            nn.init.zeros_(self.sink_proj.weight)
            nn.init.zeros_(self.sink_proj.bias)

        # Bug Fix / #109 Round-2 Metric-Preserving 1024-D Residual Score:
        # (1) Problem: Scoring solely via learned `1024 -> d_ptr` projections (`q_proj`, `k_proj`)
        #     overfitted the 40 training entities and lost zero-shot entity matching on unseen Val
        #     entities (Gate 2A = 51.4% vs zero-param 1024-D cosine B1 = 72.9%).
        # (2) Resolution: Add a learnable positive per-level scale (`softplus(anchor_cos_scale[lvl])`,
        #     initialized to ~4.0) multiplying the frozen 1024-D unit-space cosine similarity
        #     `cos(u_anchor, prompt_u_j)` directly into `raw_fact_logits`.
        # (3) Caveat: Strictly zero `pos_emb` (#040 permutation invariant) and strictly read-only
        #     over prompt beats (#039). Callers passing `u_anchor = u_query` should exclude `[QUERY]`
        #     slots via `visited_mask` whenever `[FACT]` slots exist so the query does not self-match.
        init_inv_sp = math.log(math.expm1(4.0))
        self.anchor_cos_scale = nn.Parameter(torch.full((3,), init_inv_sp, dtype=torch.float32))

        # Bug Fix / #111 Pure-Scalar Pointer Gate (Entity-Memorization Elimination):
        # (1) Problem: Feeding high-dimensional `q_state` and `r_prompt` into `ptr_gate_head`
        #     allowed the copy gate `pi` to memorize training-entity embeddings and collapse on
        #     unseen validation entities despite high pointer sharpness.
        # (2) Resolution: When `pure_scalar_gate=True`, `ptr_gate_head` receives ONLY
        #     `[lvl_e, ptr_max_prob, ptr_entropy, sink_prob, top1_top2_margin]` (`d_level + 4`
        #     dims — ZERO `q_state`, ZERO `r_prompt`, ZERO entity/content vectors, ZERO `cos_prior`),
        #     evaluated strictly in FP32 inside `_fp32_guard` to preserve margin precision under BF16.
        # (3) Caveat: Defaults to `pure_scalar_gate=False` so all legacy checkpoints & tests remain
        #     100% backward-compatible; production Phase 5 v6 training enables `pure_scalar_gate=True`.
        if self.pure_scalar_gate:
            gate_in_dim = self.d_level + 4
            gate_hidden = max(32, self.d_level * 2)
        else:
            # Legacy gate features: [q_state (D), r_prompt (D), level_emb (d_level),
            #                        ptr_max_prob, ptr_entropy, sink_prob]
            gate_in_dim = 2 * self.d_model + self.d_level + 3
            gate_hidden = max(32, self.d_model // 2)
        self.ptr_gate_head = nn.Sequential(
            MPSafeLayerNorm(gate_in_dim),
            nn.Linear(gate_in_dim, gate_hidden),
            nn.SiLU(),
            nn.Linear(gate_hidden, 1),
        )

    def forward(
        self,
        q_state: torch.Tensor,
        r_prompt: Optional[torch.Tensor],
        u_gen_prior: torch.Tensor,
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        visited_mask: Optional[torch.Tensor] = None,
        level_id: int = 0,
        u_anchor: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, m_p, _ = prompt_u.shape
        device = q_state.device

        r_p = (
            torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
            if r_prompt is None
            else r_prompt.to(device=device, dtype=torch.float32)
        )
        lvl_ids = torch.full((bsz,), int(level_id), device=device, dtype=torch.long).clamp(0, 2)
        lvl_e = self.level_emb(lvl_ids).float()
        q_raw = torch.cat([q_state.float(), r_p, lvl_e], dim=-1)
        q_normed = self.q_norm(q_raw)

        with _fp32_guard(device):
            u_gen_n = F.normalize(u_gen_prior.to(device=device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            if m_p == 0:
                sink_val = (
                    self.sink_logit.float().view(1, 1).expand(bsz, 1)
                    + self.sink_proj(q_normed.float()).float()
                )
                zero_s = torch.zeros((bsz, 1), device=device, dtype=torch.float32)
                one_s = torch.ones((bsz, 1), device=device, dtype=torch.float32)
                if self.pure_scalar_gate:
                    gate_in = torch.cat([lvl_e, zero_s, zero_s, one_s, zero_s], dim=-1)
                else:
                    gate_in = torch.cat([q_state.float(), r_p, lvl_e, zero_s, zero_s, one_s], dim=-1)
                gate_logit = self.ptr_gate_head(gate_in).float().squeeze(-1)
                return {
                    "all_logits": sink_val,
                    "fact_logits": torch.zeros((bsz, 0), device=device, dtype=torch.float32),
                    "probs_facts": torch.zeros((bsz, 0), device=device, dtype=torch.float32),
                    "sink_prob": torch.ones((bsz,), device=device, dtype=torch.float32),
                    "top1_idx": torch.zeros((bsz,), device=device, dtype=torch.long),
                    "top1_top2_margin": torch.zeros((bsz,), device=device, dtype=torch.float32),
                    "u_copy_unit": u_gen_n,
                    "u_soft_unit": u_gen_n,
                    "ptr_gate_logit": gate_logit,
                    "pi": torch.zeros((bsz,), device=device, dtype=torch.float32),
                    "has_any_eff": torch.zeros((bsz,), device=device, dtype=torch.bool),
                }

            p_mask = (
                prompt_mask.to(device=device)
                if prompt_mask.dtype == torch.bool
                else (prompt_mask.to(device=device) > 0.5)
            )
            if visited_mask is not None:
                v_mask = (
                    visited_mask.to(device=device)
                    if visited_mask.dtype == torch.bool
                    else (visited_mask.to(device=device) > 0.5)
                )
                eff_mask = p_mask & (~v_mask)
            else:
                eff_mask = p_mask

            has_any_eff = eff_mask.any(dim=-1)  # (B,)
            n_valid = eff_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)  # (B, 1)

            roles = prompt_role.to(device=device, dtype=torch.long).clamp(0, 1)
            r_emb = self.role_emb(roles).float()
            p_u_f = prompt_u.to(device=device, dtype=torch.float32)
            p_u_unit = F.normalize(p_u_f, p=2, dim=-1, eps=1e-6)
            k_in = torch.cat([self.k_norm(p_u_f).float(), r_emb], dim=-1)

            q_h = self.q_proj(q_normed.float()).float().view(bsz, self.num_heads, 1, self.d_head)
            k_h = (
                self.k_proj(k_in)
                .float()
                .view(bsz, m_p, self.num_heads, self.d_head)
                .transpose(1, 2)
            )
            # Multi-head content+role logits aggregated strictly via 0.5*mean_h + 0.5*amax_h (#040)
            head_logits = torch.matmul(q_h, k_h.transpose(-1, -2)).squeeze(2) * (
                self.d_head ** -0.5
            )  # (B, H, M_p)
            raw_fact_logits = 0.5 * head_logits.mean(dim=1) + 0.5 * head_logits.amax(dim=1)  # (B, M_p)
            if u_anchor is not None:
                u_anc_f = u_anchor.to(device=device, dtype=torch.float32)
                has_anc = u_anc_f.norm(p=2, dim=-1, keepdim=True) > 1e-4  # (B, 1)
                u_anc_unit = F.normalize(u_anc_f, p=2, dim=-1, eps=1e-6)
                raw_cos_1024 = (u_anc_unit.unsqueeze(1) * p_u_unit).sum(dim=-1)  # (B, M_p)
                lvl_clamped = max(0, min(int(level_id), 2))
                anc_scale = F.softplus(self.anchor_cos_scale[lvl_clamped].float())
                raw_fact_logits = raw_fact_logits + torch.where(
                    has_anc, anc_scale * raw_cos_1024, torch.zeros_like(raw_cos_1024)
                )
            masked_fact_logits = raw_fact_logits.masked_fill(~eff_mask, float("-inf"))

            sink_eff = (
                self.sink_logit.float().view(1, 1)
                + self.sink_proj(q_normed.float()).float()
                + 0.5 * torch.log(n_valid)
            )  # (B, 1)
            all_logits = torch.cat([masked_fact_logits, sink_eff], dim=-1)  # (B, M_p + 1)
            all_probs = F.softmax(all_logits, dim=-1)
            sink_prob = all_probs[:, -1:]  # (B, 1)

            # Softmax over valid unmasked prompt beats (excluding sink) for ST Top-1 copy
            safe_fact_mask = eff_mask.clone()
            safe_fact_mask[:, 0] = safe_fact_mask[:, 0] | (~has_any_eff)
            safe_fact_logits = raw_fact_logits.masked_fill(~safe_fact_mask, float("-inf"))
            probs_facts = F.softmax(safe_fact_logits, dim=-1) * eff_mask.float()  # (B, M_p)

            # Sphere-Normalized Straight-Through Top-1 Copy (#040 Jacobian Rule):
            # Normalize u_soft onto the unit sphere BEFORE the straight-through swap!
            u_soft = torch.bmm(probs_facts.unsqueeze(1), p_u_unit).squeeze(1)  # (B, d_z)
            u_soft_unit = F.normalize(u_soft, p=2, dim=-1, eps=1e-6)
            top1_idx = probs_facts.argmax(dim=-1)  # (B,)
            u_hard = p_u_unit.gather(
                1, top1_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_z)
            ).squeeze(1)
            u_copy_unit = u_hard.detach() + (u_soft_unit - u_soft_unit.detach())
            u_copy_unit = torch.where(has_any_eff.unsqueeze(-1), u_copy_unit, u_gen_n)
            u_soft_unit_eff = torch.where(has_any_eff.unsqueeze(-1), u_soft_unit, u_gen_n)

            ptr_max_prob = probs_facts.max(dim=-1, keepdim=True).values
            if m_p <= 1:
                top1_top2_margin = ptr_max_prob
            else:
                top2_vals = probs_facts.topk(2, dim=-1).values
                top1_top2_margin = (top2_vals[:, 0:1] - top2_vals[:, 1:2]).clamp(min=0.0)
            safe_p = probs_facts.clamp(min=1e-8)
            raw_ent = -(probs_facts * torch.log(safe_p)).sum(dim=-1, keepdim=True)
            ptr_entropy = raw_ent / torch.log(n_valid.clamp(min=2.0))

            if self.pure_scalar_gate:
                gate_in = torch.cat(
                    [
                        lvl_e,
                        ptr_max_prob,
                        ptr_entropy,
                        sink_prob,
                        top1_top2_margin,
                    ],
                    dim=-1,
                )
            else:
                gate_in = torch.cat(
                    [
                        q_state.float(),
                        r_p,
                        lvl_e,
                        ptr_max_prob,
                        ptr_entropy,
                        sink_prob,
                    ],
                    dim=-1,
                )
            ptr_gate_logit = self.ptr_gate_head(gate_in).float().squeeze(-1)
            pi = torch.sigmoid(ptr_gate_logit)
            pi = torch.where(has_any_eff, pi, torch.zeros_like(pi))

        return {
            "all_logits": all_logits,
            "fact_logits": masked_fact_logits,
            "probs_facts": probs_facts,
            "sink_prob": sink_prob.squeeze(-1),
            "top1_idx": top1_idx,
            "top1_top2_margin": top1_top2_margin.squeeze(-1),
            "u_copy_unit": u_copy_unit,
            "u_soft_unit": u_soft_unit_eff,
            "ptr_gate_logit": ptr_gate_logit,
            "pi": pi,
            "has_any_eff": has_any_eff,
        }


class SharedBeatRetrievalHeadV6(nn.Module):
    """Single shared multi-head causal cross-beat retrieval head (ONLY enabled in Arm B)."""

    def __init__(
        self,
        d_model: int = 256,
        d_z: int = 1024,
        d_attn: int = 128,
        num_heads: int = 4,
        d_role: int = 32,
        max_hist_beats: int = 48,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_z = int(d_z)
        self.d_attn = int(d_attn)
        self.num_heads = int(num_heads)
        if self.d_attn % self.num_heads != 0:
            raise ValueError(
                f"d_attn={self.d_attn} must be divisible by num_heads={self.num_heads}"
            )
        self.d_head = self.d_attn // self.num_heads
        self.d_role = int(d_role)
        self.max_hist_beats = int(max_hist_beats)

        # Roles: 0=prompt_fact, 1=prompt_query, 2=think_beat, 3=answer_beat
        self.role_emb = nn.Embedding(4, self.d_role)
        self.pos_emb = nn.Embedding(self.max_hist_beats, self.d_role)
        self.q_norm = MPSafeLayerNorm(self.d_model)
        self.kv_norm = MPSafeLayerNorm(self.d_z)
        self.q_proj = nn.Linear(self.d_model, self.d_attn)
        self.k_proj = nn.Linear(self.d_z + 2 * self.d_role, self.d_attn)
        self.v_proj = nn.Linear(self.d_z + 2 * self.d_role, self.d_attn)
        self.o_proj = nn.Linear(self.d_attn, self.d_model)
        self.gate_proj = nn.Linear(self.d_model, self.d_model)

        with torch.no_grad():
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.o_proj.bias)

    def forward(
        self,
        q_state: torch.Tensor,
        hist_u: torch.Tensor,
        hist_role: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, t_hist, _ = hist_u.shape
        device = q_state.device
        if t_hist == 0:
            return (
                torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32),
                torch.zeros((bsz, 0), device=device, dtype=torch.float32),
            )

        roles = hist_role.to(device=device, dtype=torch.long).clamp(0, 3)
        pos_ids = (
            torch.arange(t_hist, device=device, dtype=torch.long)
            .clamp(0, self.max_hist_beats - 1)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        r_emb = self.role_emb(roles)
        p_emb = self.pos_emb(pos_ids)
        u_norm = self.kv_norm(hist_u.to(device=device, dtype=torch.float32))
        kv_in = torch.cat([u_norm, r_emb, p_emb], dim=-1)

        q_n = self.q_norm(q_state.float())
        q = self.q_proj(q_n).view(bsz, self.num_heads, 1, self.d_head)
        k = self.k_proj(kv_in).view(bsz, t_hist, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, t_hist, self.num_heads, self.d_head).transpose(1, 2)

        with _fp32_guard(device):
            h_mask = (
                hist_mask.to(device=device)
                if hist_mask.dtype == torch.bool
                else (hist_mask.to(device=device) > 0.5)
            )
            has_any = h_mask.any(dim=-1)
            safe_mask = h_mask.clone()
            safe_mask[:, 0] = safe_mask[:, 0] | (~has_any)

            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (self.d_head ** -0.5)
            scores = scores.masked_fill(~safe_mask.view(bsz, 1, 1, t_hist), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            attn = attn * h_mask.view(bsz, 1, 1, t_hist).float()

            ctx = torch.matmul(attn, v.float()).squeeze(2).reshape(bsz, self.d_attn)
            attn_mean = attn.squeeze(2).mean(dim=1)

        gate = torch.sigmoid(self.gate_proj(q_n))
        out = gate * self.o_proj(ctx)
        out = out * has_any.float().unsqueeze(-1)
        return out, attn_mean


# ---------------------------------------------------------------------------
# 3. Phase 5 v6 Reasoning Planner (Control / Arm A / Arm B / Arm A R2)
# ---------------------------------------------------------------------------


class Phase5V6ReasoningPlanner(nn.Module):
    """Phase 5 v6 Reasoning Pure-`z_god` Right-Brain Planner supporting controlled arms.

    Arms (`backbone_mode`):
      - `"v5_mamba_pooled"`: Control using `ClauseMambaStreamV5` and pooled prompt summary only.
      - `"gated_deltanet_pure"`: Arm A with `GatedDeltaNetStreamV6` (0 self-attention) +
        sequential prompt prefill + read-only `PromptCrossReadoutV6`.
      - `"gated_deltanet_hybrid1"`: Arm B = Arm A + single `SharedBeatRetrievalHeadV6`
        reading causal `[prompt, think, answer_so_far]` beat cache, parameter-matched `< 2%`.
      - `"gated_deltanet_pure_r2"`: Round-2 Pure-Linear Arm A (0 self-attention) with
        `Bi-GatedDeltaNet` prompt prefix encoder, `r_prev_prompt` recurrent readout feedback,
        query-side selector hidden adapter + on-policy noise-robust selector training, and
        clause-intact `FrozenKnowledgePool`.
      - `"gated_deltanet_ptrgen"`: Scheme B Pure-Linear Pointer-Generator (0 self-attention)
        using clean unidirectional `GatedDeltaNet`, isolated `PromptCrossReadoutV6(use_ctx_h=False)`,
        `r_prev_prompt` feedback, `LatentPromptPointerHeadV6` (`#039`/`#040` compliant), and
        pointer-narrowed `A_active` pool selection.
    """

    FUEL_DIM = 8

    def __init__(
        self,
        backbone_mode: str = "gated_deltanet_pure",
        d_z: int = 1024,
        d_model: int = 256,
        cond_dim: Optional[int] = None,
        principal_rank: int = 128,
        num_modes: int = 4,
        num_macro_layers: int = 2,
        num_micro_layers: int = 2,
        num_flow_layers: int = 3,
        train_ode_steps: int = 4,
        max_beats_per_sent: int = 16,
        max_think_beats: int = 8,
        deltanet_heads: int = 4,
        deltanet_d_k: int = 32,
        deltanet_d_v: int = 32,
        deltanet_ffn_mult: float = 2.5,
        hybrid_attn_dim: int = 128,
        use_fuel_gauge: bool = True,
        d_sel: int = 128,
        selector_loss_weight: Optional[float] = None,
        use_bidirectional_prompt: Optional[bool] = None,
        use_r_prev_feedback: Optional[bool] = None,
        use_selector_hidden_adapter: Optional[bool] = None,
        use_selector_onpolicy_jitter: Optional[bool] = None,
        use_clause_intact_pool: Optional[bool] = None,
        d_ptr: int = 128,
        copy_snap_threshold: float = 0.80,
        pure_scalar_gate: bool = False,
        use_soft_gs: bool = False,
        soft_gs_alpha_max: float = 0.58,
        soft_gs_alpha_init_logit: float = 0.0,
        soft_gs_loss_weight: float = 0.25,
        a_ids_min_floor_spans: int = 0,
        use_bilingual_chunker: bool = False,
        max_en_chunk_tokens: int = 36,
        ans_copy_hi_thresh: float = 0.80,
        ans_copy_lo_thresh: float = 0.72,
        ans_copy_margin_thresh: Optional[float] = None,
    ) -> None:
        super().__init__()
        if backbone_mode not in VALID_BACKBONE_MODES:
            raise ValueError(
                f"Unsupported backbone_mode={backbone_mode!r}; expected one of {VALID_BACKBONE_MODES}"
            )
        self.backbone_mode = str(backbone_mode)
        self.d_z = int(d_z)
        self.d_model = int(d_model)
        self.cond_dim = self.d_model if cond_dim is None else int(cond_dim)
        self.principal_rank = min(int(principal_rank), self.d_z)
        self.num_modes = int(num_modes)
        self.num_macro_layers = int(num_macro_layers)
        self.num_micro_layers = int(num_micro_layers)
        self.num_flow_layers = int(num_flow_layers)
        self.train_ode_steps = int(train_ode_steps)
        self.max_beats_per_sent = int(max_beats_per_sent)
        self.max_think_beats = int(max_think_beats)
        self.deltanet_heads = int(deltanet_heads)
        self.deltanet_d_k = int(deltanet_d_k)
        self.deltanet_d_v = int(deltanet_d_v)
        self.deltanet_ffn_mult = float(deltanet_ffn_mult)
        self.hybrid_attn_dim = int(hybrid_attn_dim)
        self.use_fuel_gauge = bool(use_fuel_gauge)
        self.d_sel = int(d_sel)

        self.is_r2 = self.backbone_mode == "gated_deltanet_pure_r2"
        self.is_ptrgen = self.backbone_mode == "gated_deltanet_ptrgen"
        self.is_deltanet = self.backbone_mode in (
            "gated_deltanet_pure",
            "gated_deltanet_hybrid1",
            "gated_deltanet_pure_r2",
            "gated_deltanet_ptrgen",
        )
        self.uses_prompt_readout = self.is_deltanet
        self.uses_hybrid_retrieval = self.backbone_mode == "gated_deltanet_hybrid1"
        self.uses_latent_pointer = self.is_ptrgen
        self.d_ptr = int(d_ptr)
        self.copy_snap_threshold = float(copy_snap_threshold)
        self.pure_scalar_gate = bool(pure_scalar_gate)
        self.use_soft_gs = bool(use_soft_gs)
        self.soft_gs_alpha_max = float(soft_gs_alpha_max)
        self.soft_gs_alpha_init_logit = float(soft_gs_alpha_init_logit)
        self.soft_gs_loss_weight = float(soft_gs_loss_weight)
        self.a_ids_min_floor_spans = max(0, int(a_ids_min_floor_spans))
        self.use_bilingual_chunker = bool(use_bilingual_chunker)
        self.max_en_chunk_tokens = max(1, int(max_en_chunk_tokens))
        self.ans_copy_hi_thresh = float(ans_copy_hi_thresh)
        self.ans_copy_lo_thresh = float(ans_copy_lo_thresh)
        self.ans_copy_margin_thresh = (
            None if ans_copy_margin_thresh is None else float(ans_copy_margin_thresh)
        )

        self.uses_bidirectional_prompt = bool(
            self.is_r2 if use_bidirectional_prompt is None else use_bidirectional_prompt
        )
        self.uses_r_prev_feedback = bool(
            (self.is_r2 or self.is_ptrgen) if use_r_prev_feedback is None else use_r_prev_feedback
        )
        self.uses_selector_hidden_adapter = bool(
            (self.is_r2 or self.is_ptrgen)
            if use_selector_hidden_adapter is None
            else use_selector_hidden_adapter
        )
        self.uses_selector_onpolicy_jitter = bool(
            (self.is_r2 or self.is_ptrgen)
            if use_selector_onpolicy_jitter is None
            else use_selector_onpolicy_jitter
        )
        self.uses_clause_intact_pool = bool(
            (self.is_r2 or self.is_ptrgen)
            if use_clause_intact_pool is None
            else use_clause_intact_pool
        )
        self.selector_loss_weight = float(
            (0.85 if (self.is_r2 or self.is_ptrgen) else 0.30)
            if selector_loss_weight is None
            else selector_loss_weight
        )

        self.whitener = PureZGodWhitenerV5(d_z=self.d_z, principal_rank=self.principal_rank)

        # Prompt summary / prefill projections
        self.ctx_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_z),
            nn.Linear(self.d_z, self.d_model),
            nn.SiLU(),
        )
        self.kb_summary_proj = nn.Linear(self.d_z, self.d_model, bias=False)

        # Hybrid-1 retrieval module (created before DeltaNet streams so Arm A vs Arm B exact-match params)
        base_ffn_hidden = max(self.d_model, int(round(self.d_model * self.deltanet_ffn_mult)))
        if self.uses_hybrid_retrieval:
            self.beat_retrieval_head: Optional[SharedBeatRetrievalHeadV6] = (
                SharedBeatRetrievalHeadV6(
                    d_model=self.d_model,
                    d_z=self.d_z,
                    d_attn=self.hybrid_attn_dim,
                    num_heads=self.deltanet_heads,
                    d_role=32,
                    max_hist_beats=48,
                )
            )
            ret_params = sum(p.numel() for p in self.beat_retrieval_head.parameters())
            total_dn_layers = max(1, self.num_macro_layers + self.num_micro_layers)
            params_per_ffn_unit = total_dn_layers * (3 * self.d_model + 2)
            delta_m = int(round(float(ret_params) / float(max(params_per_ffn_unit, 1))))
            eff_ffn_hidden = max(self.d_model // 2, base_ffn_hidden - delta_m)
        else:
            self.beat_retrieval_head = None
            eff_ffn_hidden = base_ffn_hidden

        if self.uses_prompt_readout:
            self.prompt_role_emb = nn.Embedding(2, 32)
            self.prompt_prefill_proj = nn.Sequential(
                MPSafeLayerNorm(self.d_z + 32),
                nn.Linear(self.d_z + 32, self.d_model),
                nn.SiLU(),
            )
            self.prefill_to_ctx = nn.Linear(self.d_model, self.d_model, bias=False)
            self.prompt_readout: Optional[PromptCrossReadoutV6] = PromptCrossReadoutV6(
                d_model=self.d_model,
                d_z=self.d_z,
                num_heads=self.deltanet_heads,
                d_role=32,
                use_ctx_h=self.uses_bidirectional_prompt,
            )
            if self.uses_bidirectional_prompt:
                self.prompt_bwd_stream: Optional[GatedDeltaNetStreamV6] = GatedDeltaNetStreamV6(
                    hidden_dim=self.d_model,
                    num_layers=self.num_micro_layers,
                    num_heads=self.deltanet_heads,
                    d_k=self.deltanet_d_k,
                    d_v=self.deltanet_d_v,
                    ffn_hidden=eff_ffn_hidden,
                )
                self.prompt_bi_proj: Optional[nn.Module] = nn.Sequential(
                    MPSafeLayerNorm(2 * self.d_model),
                    nn.Linear(2 * self.d_model, self.d_model),
                    nn.SiLU(),
                )
                self.prompt_bwd_prefill_proj: Optional[nn.Module] = nn.Sequential(
                    MPSafeLayerNorm(self.d_model),
                    nn.Linear(self.d_model, self.d_model),
                )
            else:
                self.prompt_bwd_stream = None
                self.prompt_bi_proj = None
                self.prompt_bwd_prefill_proj = None
        else:
            self.prompt_role_emb = None
            self.prompt_prefill_proj = None
            self.prefill_to_ctx = None
            self.prompt_readout = None
            self.prompt_bwd_stream = None
            self.prompt_bi_proj = None
            self.prompt_bwd_prefill_proj = None

        # Adaptive 0..N <think> router head
        self.need_think_u_proj = nn.Linear(self.d_z, self.d_model // 2)
        self.need_think_head = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_model + (self.d_model // 2)),
            nn.Linear(2 * self.d_model + (self.d_model // 2), self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )

        # Shared phase and beat embeddings
        self.phase_emb = nn.Embedding(2, 64)  # 0=<think>, 1=<answer>
        max_beat_slots = max(self.max_beats_per_sent, self.max_think_beats, 16)
        self.beat_emb = nn.Embedding(max_beat_slots, 64)

        # Slow Clock (sentence-level macro compass for <answer>)
        self.macro_in_proj = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_z + 2 * self.d_model + 1),
            nn.Linear(2 * self.d_z + 2 * self.d_model + 1, self.d_model),
            nn.SiLU(),
        )
        if self.is_deltanet:
            self.macro_stream: nn.Module = GatedDeltaNetStreamV6(
                hidden_dim=self.d_model,
                num_layers=self.num_macro_layers,
                num_heads=self.deltanet_heads,
                d_k=self.deltanet_d_k,
                d_v=self.deltanet_d_v,
                ffn_hidden=eff_ffn_hidden,
            )
        else:
            self.macro_stream = ClauseMambaStreamV5(
                hidden_dim=self.d_model,
                num_layers=self.num_macro_layers,
            )
        self.macro_cond_proj = nn.Sequential(
            MPSafeLayerNorm(3 * self.d_model),
            nn.Linear(3 * self.d_model, self.cond_dim),
            nn.SiLU(),
        )
        self.macro_flow_head = ModeQuerySubspaceGeodesicHeadV5(
            d_z=self.d_z,
            cond_dim=self.cond_dim,
            hidden_dim=self.cond_dim,
            principal_rank=self.principal_rank,
            num_modes=self.num_modes,
            num_layers=self.num_flow_layers,
            train_ode_steps=self.train_ode_steps,
        )
        self.turn_stop_u_proj = nn.Linear(self.d_z, self.d_model // 2)
        self.turn_stop_head = nn.Sequential(
            MPSafeLayerNorm(self.d_model + (self.d_model // 2) + 3),
            nn.Linear(self.d_model + (self.d_model // 2) + 3, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, 1),
        )

        # Fast Clock (shared across <think> and <answer> micro-beats)
        # Input: [u_prev_beat (d_z), u_macro_eff (d_z), h_macro_eff (D), h_ctx (D), (opt r_prev_prompt (D)), phase_emb (64), beat_emb (64)]
        micro_in_dim = (
            2 * self.d_z
            + (3 if self.uses_r_prev_feedback else 2) * self.d_model
            + 128
        )
        self.micro_in_proj = nn.Sequential(
            MPSafeLayerNorm(micro_in_dim),
            nn.Linear(micro_in_dim, self.d_model),
            nn.SiLU(),
        )
        if self.is_deltanet:
            self.micro_stream: nn.Module = GatedDeltaNetStreamV6(
                hidden_dim=self.d_model,
                num_layers=self.num_micro_layers,
                num_heads=self.deltanet_heads,
                d_k=self.deltanet_d_k,
                d_v=self.deltanet_d_v,
                ffn_hidden=eff_ffn_hidden,
            )
        else:
            self.micro_stream = ClauseMambaStreamV5(
                hidden_dim=self.d_model,
                num_layers=self.num_micro_layers,
            )
        # Cond input: [h_micro (D), h_macro_eff (D), u_macro_eff (d_z), r_prompt (D), r_ret (D), phase_emb (64)]
        self.micro_cond_proj = nn.Sequential(
            MPSafeLayerNorm(4 * self.d_model + self.d_z + 64),
            nn.Linear(4 * self.d_model + self.d_z + 64, self.cond_dim),
            nn.SiLU(),
        )
        self.micro_flow_head = ModeQuerySubspaceGeodesicHeadV5(
            d_z=self.d_z,
            cond_dim=self.cond_dim,
            hidden_dim=self.cond_dim,
            principal_rank=self.principal_rank,
            num_modes=self.num_modes,
            num_layers=self.num_flow_layers,
            train_ode_steps=self.train_ode_steps,
        )

        # Stop heads: <think> stop head + <answer> beat stop head
        self.think_stop_u_proj = nn.Linear(self.d_z, self.d_model // 2)
        self.think_stop_head = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_model + (self.d_model // 2) + 3),
            nn.Linear(2 * self.d_model + (self.d_model // 2) + 3, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, 1),
        )
        self.beat_stop_head = nn.Sequential(
            MPSafeLayerNorm(self.d_model + self.FUEL_DIM),
            nn.Linear(self.d_model + self.FUEL_DIM, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, 1),
        )

        self.anti_stag_nce = AntiStagnationInfoNCELossV5()
        self.knowledge_selector = KnowledgeSelectorV5(d_z=self.d_z, d_sel=self.d_sel)

        # Optional query-side hidden adapter for on-policy noise-robust KnowledgeSelector (R2)
        if self.uses_selector_hidden_adapter:
            self.sel_hidden_proj: Optional[nn.Module] = nn.Sequential(
                MPSafeLayerNorm(2 * self.d_model),
                nn.Linear(2 * self.d_model, self.d_model),
                nn.SiLU(),
            )
            self.selector_query_proj: Optional[nn.Linear] = nn.Linear(self.d_model, 2 * self.d_z)
            with torch.no_grad():
                nn.init.zeros_(self.selector_query_proj.weight)
                nn.init.zeros_(self.selector_query_proj.bias)
        else:
            self.sel_hidden_proj = None
            self.selector_query_proj = None

        # Scheme B: Latent Prompt Pointer-Generator head (strict #039/#040, 0% self-attention)
        if self.uses_latent_pointer:
            self.prompt_pointer_head: Optional[LatentPromptPointerHeadV6] = (
                LatentPromptPointerHeadV6(
                    d_model=self.d_model,
                    d_z=self.d_z,
                    d_ptr=self.d_ptr,
                    num_heads=self.deltanet_heads,
                    d_role=32,
                    d_level=32,
                    pure_scalar_gate=self.pure_scalar_gate,
                )
            )
        else:
            self.prompt_pointer_head = None

        # Phase 5 v6.3 Soft Gram-Schmidt learnable alpha parameter (ONLY registered when enabled
        # so use_soft_gs=False produces ZERO extra state_dict keys for strict legacy compatibility).
        if self.use_soft_gs:
            self.soft_gs_alpha_logit = nn.Parameter(
                torch.tensor(float(self.soft_gs_alpha_init_logit), dtype=torch.float32)
            )

    def current_soft_gs_alpha(self) -> torch.Tensor:
        """Return bounded learnable Soft Gram-Schmidt alpha in `(0, soft_gs_alpha_max)` when enabled, else `0.0`."""
        if not self.use_soft_gs or not hasattr(self, "soft_gs_alpha_logit"):
            return torch.zeros((), device=self.whitener.g_mean.device, dtype=torch.float32)
        return float(self.soft_gs_alpha_max) * torch.sigmoid(self.soft_gs_alpha_logit.float())

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_kind": "phase5_v6_reasoning_deltanet",
            "backbone_mode": self.backbone_mode,
            "uses_h_perp_slots": False,
            "num_sem_slots": 0,
            "d_z": int(self.d_z),
            "d_model": int(self.d_model),
            "cond_dim": int(self.cond_dim),
            "principal_rank": int(self.principal_rank),
            "num_modes": int(self.num_modes),
            "num_macro_layers": int(self.num_macro_layers),
            "num_micro_layers": int(self.num_micro_layers),
            "num_flow_layers": int(self.num_flow_layers),
            "train_ode_steps": int(self.train_ode_steps),
            "max_beats_per_sent": int(self.max_beats_per_sent),
            "max_think_beats": int(self.max_think_beats),
            "deltanet_heads": int(self.deltanet_heads),
            "deltanet_d_k": int(self.deltanet_d_k),
            "deltanet_d_v": int(self.deltanet_d_v),
            "deltanet_ffn_mult": float(self.deltanet_ffn_mult),
            "hybrid_attn_dim": int(self.hybrid_attn_dim),
            "use_fuel_gauge": bool(self.use_fuel_gauge),
            "d_sel": int(self.d_sel),
            "selector_loss_weight": float(self.selector_loss_weight),
            "uses_bidirectional_prompt": bool(self.uses_bidirectional_prompt),
            "uses_r_prev_feedback": bool(self.uses_r_prev_feedback),
            "uses_selector_hidden_adapter": bool(self.uses_selector_hidden_adapter),
            "uses_selector_onpolicy_jitter": bool(self.uses_selector_onpolicy_jitter),
            "uses_clause_intact_pool": bool(self.uses_clause_intact_pool),
            "uses_latent_pointer": bool(self.uses_latent_pointer),
            "d_ptr": int(self.d_ptr),
            "copy_snap_threshold": float(self.copy_snap_threshold),
            "pure_scalar_gate": bool(self.pure_scalar_gate),
            "use_soft_gs": bool(self.use_soft_gs),
            "soft_gs_alpha_max": float(self.soft_gs_alpha_max),
            "soft_gs_alpha_init_logit": float(self.soft_gs_alpha_init_logit),
            "soft_gs_loss_weight": float(self.soft_gs_loss_weight),
            "a_ids_min_floor_spans": int(self.a_ids_min_floor_spans),
            "use_bilingual_chunker": bool(self.use_bilingual_chunker),
            "max_en_chunk_tokens": int(self.max_en_chunk_tokens),
            "ans_copy_hi_thresh": float(self.ans_copy_hi_thresh),
            "ans_copy_lo_thresh": float(self.ans_copy_lo_thresh),
            "ans_copy_margin_thresh": self.ans_copy_margin_thresh,
        }

    def _apply_selector_query_adapter(
        self,
        z_macro_wht: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        h_micro: Optional[torch.Tensor] = None,
        r_prompt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply zero-init residual hidden adapter strictly to the selector query (never pool keys)."""
        if (
            not self.uses_selector_hidden_adapter
            or self.sel_hidden_proj is None
            or self.selector_query_proj is None
            or h_micro is None
            or r_prompt is None
        ):
            return z_macro_wht, z_chunk_wht
        hid = self.sel_hidden_proj(torch.cat([h_micro.float(), r_prompt.float()], dim=-1))
        delta_q = self.selector_query_proj(hid)
        dz_m, dz_c = delta_q.chunk(2, dim=-1)
        return z_macro_wht.float() + dz_m, z_chunk_wht.float() + dz_c

    def _compute_pointer_step_losses(
        self,
        ptr_out: Dict[str, torch.Tensor],
        u_tgt: torch.Tensor,
        mu_gen: torch.Tensor,
        prompt_u: torch.Tensor,
        prompt_mask: torch.Tensor,
        active_mask: torch.Tensor,
        visited_mask: Optional[torch.Tensor] = None,
        copy_hi_thresh: float = 0.80,
        copy_lo_thresh: float = 0.72,
        margin_thresh: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Domain-agnostic pointer-generator self-supervision using `cos(prompt_u_j, u_tgt)` only.

        - `best_sim >= copy_hi_thresh` (or optional margin rule `best_sim >= copy_lo_thresh` with
          `best_sim - second_sim >= margin_thresh` for `<think>` hops): copyable beat -> CE target
          = `best_idx`, gate BCE target = `1.0`.
        - `best_sim < copy_lo_thresh` (or no unmasked prompt beat): non-copyable -> CE target = sink
          (`M_p`), gate BCE target = `0.0`.
        - Mid-band `copy_lo_thresh <= best_sim < copy_hi_thresh`: masked out of pointer CE, soft
          gate target in `[0, 1]`.
        - Also supervises `u_blend = normalize(pi * u_copy_unit + (1 - pi) * mu_gen)` against `u_tgt`
          for `#040` ST Top-1 Jacobian flow and anti-atrophy alignment.
        """
        device = u_tgt.device
        bsz, m_p, _ = prompt_u.shape
        act = active_mask.to(device=device).bool()
        act_f = act.float()
        denom_act = act_f.sum().clamp(min=1.0)

        with _fp32_guard(device):
            u_tgt_n = F.normalize(u_tgt.float(), p=2, dim=-1, eps=1e-6)
            mu_gen_n = F.normalize(mu_gen.float(), p=2, dim=-1, eps=1e-6)
            has_any_eff = ptr_out["has_any_eff"].to(device=device).bool()

            if m_p > 0:
                p_mask = (
                    prompt_mask.to(device=device)
                    if prompt_mask.dtype == torch.bool
                    else (prompt_mask.to(device=device) > 0.5)
                )
                if visited_mask is not None:
                    v_mask = (
                        visited_mask.to(device=device)
                        if visited_mask.dtype == torch.bool
                        else (visited_mask.to(device=device) > 0.5)
                    )
                    eff_mask = p_mask & (~v_mask)
                else:
                    eff_mask = p_mask
                p_u_n = F.normalize(prompt_u.to(device=device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
                sim_p = (p_u_n * u_tgt_n.unsqueeze(1)).sum(dim=-1)  # (B, M_p)
                sim_p_masked = sim_p.masked_fill(~eff_mask, -2.0)
                best_sim, best_idx = sim_p_masked.max(dim=-1)  # (B,), (B,)
                if m_p >= 2:
                    second_sim = sim_p_masked.topk(2, dim=-1).values[:, 1]
                else:
                    second_sim = torch.full((bsz,), -2.0, device=device, dtype=torch.float32)
            else:
                best_sim = torch.full((bsz,), -2.0, device=device, dtype=torch.float32)
                second_sim = torch.full((bsz,), -2.0, device=device, dtype=torch.float32)
                best_idx = torch.zeros((bsz,), device=device, dtype=torch.long)

            if margin_thresh is not None:
                clear_margin = (best_sim >= float(copy_lo_thresh)) & (
                    (best_sim - second_sim) >= float(margin_thresh)
                )
                is_copy = ((best_sim >= float(copy_hi_thresh)) | clear_margin) & has_any_eff
            else:
                is_copy = (best_sim >= float(copy_hi_thresh)) & has_any_eff
            is_non_copy = (best_sim < float(copy_lo_thresh)) | (~has_any_eff)
            ce_valid = act & (is_copy | is_non_copy)

            sink_idx = torch.full((bsz,), m_p, device=device, dtype=torch.long)
            ptr_targets = torch.where(is_copy, best_idx, sink_idx)
            log_probs_all = F.log_softmax(ptr_out["all_logits"].float(), dim=-1)
            nll_row = -log_probs_all.gather(1, ptr_targets.unsqueeze(1)).squeeze(1)
            nll_row = torch.where(ce_valid, nll_row, torch.zeros_like(nll_row))
            loss_ptr_ce = nll_row.sum() / ce_valid.float().sum().clamp(min=1.0)

            span_w = max(float(copy_hi_thresh) - float(copy_lo_thresh), 1e-4)
            soft_pi_tgt = ((best_sim - float(copy_lo_thresh)) / span_w).clamp(0.0, 1.0)
            pi_tgt = torch.where(
                is_copy,
                torch.ones_like(soft_pi_tgt),
                torch.where(is_non_copy, torch.zeros_like(soft_pi_tgt), soft_pi_tgt),
            )
            gate_bce_row = F.binary_cross_entropy_with_logits(
                ptr_out["ptr_gate_logit"].float(), pi_tgt, reduction="none"
            )
            gate_bce_row = torch.where(act, gate_bce_row, torch.zeros_like(gate_bce_row))
            loss_ptr_gate = gate_bce_row.sum() / denom_act

            pi = ptr_out["pi"].float()
            u_copy = ptr_out["u_copy_unit"].float()
            u_blend = F.normalize(
                pi.unsqueeze(-1) * u_copy + (1.0 - pi.unsqueeze(-1)) * mu_gen_n,
                p=2,
                dim=-1,
                eps=1e-6,
            )
            blend_cos_loss = 1.0 - (u_blend * u_tgt_n).sum(dim=-1)
            blend_cos_loss = torch.where(act, blend_cos_loss, torch.zeros_like(blend_cos_loss))
            loss_ptr_blend = blend_cos_loss.sum() / denom_act

            mean_pi = (torch.where(act, pi, torch.zeros_like(pi))).sum() / denom_act

        return loss_ptr_ce, loss_ptr_gate, loss_ptr_blend, mean_pi, best_idx, is_copy

    @torch.no_grad()
    def _apply_pointer_fusion_inference(
        self,
        ptr_out: Dict[str, torch.Tensor],
        u_gen: torch.Tensor,
        prompt_beat_z_raw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse pointer copy and flow generation at inference with exact `alpha=1.00` snap."""
        device = u_gen.device
        bsz = u_gen.size(0)
        with _fp32_guard(device):
            u_gen_n = F.normalize(u_gen.float(), p=2, dim=-1, eps=1e-6)
            u_copy = ptr_out["u_copy_unit"].float()
            pi = ptr_out["pi"].float()
            has_any_eff = ptr_out["has_any_eff"].bool()

            u_blend = F.normalize(
                pi.unsqueeze(-1) * u_copy + (1.0 - pi.unsqueeze(-1)) * u_gen_n,
                p=2,
                dim=-1,
                eps=1e-6,
            )
            snap = (pi >= float(self.copy_snap_threshold)) & has_any_eff
            u_out = torch.where(snap.unsqueeze(-1), u_copy, u_blend)

            z_raw_blend, z_wht_blend = self.whitener.to_left_brain_pair(
                self.whitener.unit_to_wht_shell(u_blend)
            )
            if prompt_beat_z_raw is not None and prompt_beat_z_raw.size(1) > 0:
                top1_idx = ptr_out["top1_idx"].long().clamp(0, prompt_beat_z_raw.size(1) - 1)
                z_raw_hard = (
                    prompt_beat_z_raw.to(device=device, dtype=torch.float32)
                    .gather(1, top1_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_z))
                    .squeeze(1)
                )
                z_wht_hard = self.whitener.whiten(z_raw_hard)
                z_raw_out = torch.where(snap.unsqueeze(-1), z_raw_hard, z_raw_blend)
                z_wht_out = torch.where(snap.unsqueeze(-1), z_wht_hard, z_wht_blend)
            else:
                z_raw_out, z_wht_out = self.whitener.to_left_brain_pair(
                    self.whitener.unit_to_wht_shell(u_out)
                )
        return u_out, z_raw_out, z_wht_out, snap

    @torch.no_grad()
    def _select_and_pack_with_pointer(
        self,
        z_macro_sel_eff: torch.Tensor,
        z_chunk_sel_eff: torch.Tensor,
        frozen_pool: FrozenKnowledgePool,
        ptr_u_copy: torch.Tensor,
        ptr_pi: torch.Tensor,
        max_active_len: int = 192,
        pad_token_id: int = 256,
        narrow_top_m: int = 2,
        fallback_top_m: int = 6,
        fallback_min_prob: float = 0.02,
        min_floor_spans: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Pointer-narrowed `A_active` packing (`#107` Probe A, `#039`/`#040` compliant).

        When `ptr_pi >= 0.5`, narrows `A_active` to `top_m_spans=2` prioritizing the turn-start
        frozen clause span with highest content cosine to `ptr_u_copy`; when `ptr_pi < 0.5`, falls
        back to `top_m_spans=6`. When `min_floor_spans > 0` (`v6.3`), never early-exits to empty
        `a_ids` on high `sink_prob` and guarantees at least `min(floor_k, len(cands))` top
        content-ranked prompt spans. Strictly zero slot `pos_emb` (tie-broken only by content hash).
        """
        scores = self.knowledge_selector.score_spans(z_macro_sel_eff, z_chunk_sel_eff, frozen_pool)
        device = z_chunk_sel_eff.device
        bsz = z_chunk_sel_eff.size(0)
        d_model = int(frozen_pool.span_tokens.size(-1))
        max_act = max(1, int(max_active_len))
        floor_k = (
            self.a_ids_min_floor_spans
            if min_floor_spans is None
            else max(0, int(min_floor_spans))
        )

        with _fp32_guard(device):
            p_copy_n = F.normalize(ptr_u_copy.to(device=device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            span_u = F.normalize(
                frozen_pool.span_z_wht.to(device=device, dtype=torch.float32), p=2, dim=-1, eps=1e-6
            )
            ptr_span_cos = (span_u * p_copy_n.unsqueeze(1)).sum(dim=-1)  # (B, S)

        raw_logits_cpu = scores["raw_logits"].detach().cpu().tolist()
        span_probs_cpu = scores["span_probs"].detach().cpu().tolist()
        sink_probs_cpu = scores["sink_prob"].detach().cpu().tolist()
        ptr_cos_cpu = ptr_span_cos.detach().cpu().tolist()
        ptr_pi_cpu = ptr_pi.detach().cpu().tolist()
        valid_cpu = frozen_pool.span_valid.detach().cpu().tolist()
        tok_mask_cpu = frozen_pool.span_tok_mask.detach().cpu()
        ids_dev = frozen_pool.span_ids.to(device=device, dtype=torch.long)
        toks_dev = frozen_pool.span_tokens.to(device=device, dtype=torch.float32)

        packed_toks_rows: List[torch.Tensor] = []
        packed_ids_rows: List[torch.Tensor] = []
        packed_lens: List[int] = []

        for b in range(bsz):
            is_copy_mode = float(ptr_pi_cpu[b]) >= 0.5
            if (floor_k <= 0) and (not is_copy_mode) and float(sink_probs_cpu[b]) > 0.94:
                packed_toks_rows.append(torch.zeros((0, d_model), device=device, dtype=torch.float32))
                packed_ids_rows.append(torch.zeros((0,), device=device, dtype=torch.long))
                packed_lens.append(0)
                continue

            cands: List[Tuple[float, int, Tuple[int, ...], int]] = []
            for s_idx, is_v in enumerate(valid_cpu[b]):
                if not is_v:
                    continue
                c_hash = int(frozen_pool.span_content_hashes[b][s_idx])
                s_len = int(tok_mask_cpu[b, s_idx].sum().item())
                id_tuple = tuple(
                    int(x) for x in frozen_pool.span_ids[b, s_idx, :s_len].detach().cpu().tolist()
                )
                if is_copy_mode:
                    # Boost pointer-matched intact clause span first (strictly content-based, zero pos_emb)
                    sort_score = -(2.0 * float(ptr_cos_cpu[b][s_idx]) + 0.25 * float(raw_logits_cpu[b][s_idx]))
                else:
                    sort_score = -float(raw_logits_cpu[b][s_idx])
                cands.append((sort_score, c_hash, id_tuple, s_idx))

            cands.sort(key=lambda item: (item[0], item[1], item[2]))
            top_m_eff = int(narrow_top_m) if is_copy_mode else int(fallback_top_m)
            if floor_k > 0:
                top_m_eff = max(top_m_eff, floor_k)
            min_p_eff = 0.0 if is_copy_mode else float(fallback_min_prob)

            chosen_toks: List[torch.Tensor] = []
            chosen_ids: List[torch.Tensor] = []
            running_len = 0
            kept_spans = 0
            for rank_i, (_, _, _, s_idx) in enumerate(cands):
                if kept_spans >= top_m_eff or running_len >= max_act:
                    break
                prob_s = float(span_probs_cpu[b][s_idx])
                if floor_k > 0:
                    if rank_i >= floor_k and prob_s < min_p_eff:
                        continue
                else:
                    if rank_i > 0 and prob_s < min_p_eff:
                        continue
                t_mask = frozen_pool.span_tok_mask[b, s_idx].to(device=device)
                n_tok = int(t_mask.sum().item())
                if n_tok <= 0:
                    continue
                take = min(n_tok, max_act - running_len)
                chosen_toks.append(toks_dev[b, s_idx][t_mask][:take])
                chosen_ids.append(ids_dev[b, s_idx][t_mask][:take])
                running_len += take
                kept_spans += 1

            if chosen_toks:
                packed_toks_rows.append(torch.cat(chosen_toks, dim=0))
                packed_ids_rows.append(torch.cat(chosen_ids, dim=0))
                packed_lens.append(running_len)
            else:
                packed_toks_rows.append(torch.zeros((0, d_model), device=device, dtype=torch.float32))
                packed_ids_rows.append(torch.zeros((0,), device=device, dtype=torch.long))
                packed_lens.append(0)

        eff_len = max(max(packed_lens, default=0), 1)
        a_tokens = torch.zeros((bsz, eff_len, d_model), device=device, dtype=torch.float32)
        a_ids = torch.full((bsz, eff_len), int(pad_token_id), device=device, dtype=torch.long)
        a_mask = torch.zeros((bsz, eff_len), device=device, dtype=torch.bool)

        for b, ln in enumerate(packed_lens):
            if ln > 0:
                a_tokens[b, :ln] = packed_toks_rows[b]
                a_ids[b, :ln] = packed_ids_rows[b]
                a_mask[b, :ln] = True

        return a_tokens, a_ids, a_mask, {
            "span_probs": scores["span_probs"],
            "sink_prob": scores["sink_prob"],
            "active_token_lens": packed_lens,
        }

    def _pool_prompt_ctx_raw(
        self,
        prompt_beat_z_raw: torch.Tensor,
        prompt_beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        with _fp32_guard(prompt_beat_z_raw.device):
            m_f = prompt_beat_mask.to(device=prompt_beat_z_raw.device, dtype=torch.float32)
            mean_raw = (prompt_beat_z_raw.float() * m_f.unsqueeze(-1)).sum(dim=1) / m_f.sum(
                dim=1, keepdim=True
            ).clamp(min=1.0)
            return self.whitener.phys_radius * F.normalize(mean_raw, p=2, dim=-1, eps=1e-6)

    def _encode_prompt_and_prefill(
        self,
        prompt_beat_z_raw: torch.Tensor,
        prompt_beat_role: torch.Tensor,
        prompt_beat_mask: torch.Tensor,
        ctx_z_raw: Optional[torch.Tensor] = None,
        knowledge_pool: Optional[FrozenKnowledgePool] = None,
    ) -> Dict[str, Any]:
        bsz, m_p, _ = prompt_beat_z_raw.shape
        device = prompt_beat_z_raw.device
        p_mask = (
            prompt_beat_mask.to(device=device)
            if prompt_beat_mask.dtype == torch.bool
            else (prompt_beat_mask.to(device=device) > 0.5)
        )
        p_roles = prompt_beat_role.to(device=device, dtype=torch.long).clamp(0, 1)

        if ctx_z_raw is None:
            ctx_raw = self._pool_prompt_ctx_raw(prompt_beat_z_raw, p_mask)
        else:
            ctx_raw = ctx_z_raw.to(device=device, dtype=torch.float32)

        u_ctx = self.whitener.whiten_unit(ctx_raw)
        z_ctx_wht = self.whitener.whiten(ctx_raw)
        h_ctx = self.ctx_proj(z_ctx_wht)
        if knowledge_pool is not None:
            v_f = knowledge_pool.span_valid.to(device=device, dtype=torch.float32)
            kb_mean = (
                knowledge_pool.span_z_wht.to(device=device, dtype=torch.float32) * v_f.unsqueeze(-1)
            ).sum(dim=1) / v_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_ctx = h_ctx + self.kb_summary_proj(kb_mean) * (v_f.sum(dim=1, keepdim=True) > 0.5).float()

        prompt_u = self.whitener.whiten_unit(prompt_beat_z_raw.reshape(-1, self.d_z)).view(
            bsz, m_p, self.d_z
        )

        prompt_ctx_h: Optional[torch.Tensor] = None
        if self.uses_prompt_readout and self.prompt_role_emb is not None and self.prompt_prefill_proj is not None:
            r_emb = self.prompt_role_emb(p_roles)
            p_seq_in = self.prompt_prefill_proj(torch.cat([prompt_u, r_emb], dim=-1))
            has_any = p_mask.any(dim=-1).float().unsqueeze(-1)
            if m_p > 0:
                p_fwd, micro_states = self.micro_stream(
                    p_seq_in, mask=p_mask, return_state=True
                )
                last_idx = (p_mask.long().sum(dim=1) - 1).clamp(min=0)
                h_prefill_fwd = p_fwd.gather(
                    1, last_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
                ).squeeze(1)
                h_prefill_fwd = h_prefill_fwd * has_any

                if (
                    self.uses_bidirectional_prompt
                    and self.prompt_bwd_stream is not None
                    and self.prompt_bi_proj is not None
                    and self.prompt_bwd_prefill_proj is not None
                ):
                    # Seed backward prompt-only scan with pooled [QUERY] representation (prompt_role == 1)
                    q_mask = p_mask & (p_roles == 1)
                    has_query = q_mask.any(dim=-1)
                    q_seed = (p_seq_in * q_mask.float().unsqueeze(-1)).sum(dim=1) / (
                        q_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                    )
                    _, bwd_init_states = self.prompt_bwd_stream(
                        q_seed.unsqueeze(1),
                        mask=has_query.unsqueeze(1),
                        return_state=True,
                    )
                    p_bwd_rev, _ = self.prompt_bwd_stream(
                        torch.flip(p_seq_in, dims=[1]),
                        states=bwd_init_states,
                        mask=torch.flip(p_mask, dims=[1]),
                        return_state=True,
                    )
                    p_bwd = torch.flip(p_bwd_rev, dims=[1]) * p_mask.float().unsqueeze(-1)
                    prompt_ctx_h = (
                        self.prompt_bi_proj(torch.cat([p_fwd, p_bwd], dim=-1))
                        * p_mask.float().unsqueeze(-1)
                    )
                    first_idx = p_mask.long().argmax(dim=1)
                    h_prefill_bwd = p_bwd.gather(
                        1, first_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
                    ).squeeze(1)
                    h_prefill = (
                        h_prefill_fwd + self.prompt_bwd_prefill_proj(h_prefill_bwd)
                    ) * has_any
                else:
                    h_prefill = h_prefill_fwd
            else:
                micro_states = self.micro_stream.init_state(bsz, device)
                h_prefill = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
                if self.uses_bidirectional_prompt:
                    prompt_ctx_h = torch.zeros(
                        (bsz, 0, self.d_model), device=device, dtype=torch.float32
                    )
            r_prefill, _ = self.prompt_readout(
                h_prefill, prompt_u, p_roles, p_mask, prompt_ctx_h=prompt_ctx_h
            )
            if self.prefill_to_ctx is not None:
                h_ctx = h_ctx + self.prefill_to_ctx(h_prefill)
        else:
            micro_states = self.micro_stream.init_state(bsz, device)
            h_prefill = h_ctx
            r_prefill = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)

        return {
            "h_ctx": h_ctx,
            "u_ctx": u_ctx,
            "h_prefill": h_prefill,
            "r_prefill": r_prefill,
            "prompt_u": prompt_u,
            "prompt_ctx_h": prompt_ctx_h,
            "prompt_role": p_roles,
            "prompt_mask": p_mask,
            "micro_states": micro_states,
        }

    def predict_need_think_logit(
        self,
        h_prefill: torch.Tensor,
        r_prefill: torch.Tensor,
        u_ctx: torch.Tensor,
    ) -> torch.Tensor:
        u_feat = F.silu(self.need_think_u_proj(_cast_for_mod(u_ctx, self.need_think_u_proj.weight)))
        feat = torch.cat([h_prefill.float(), r_prefill.float(), u_feat.float()], dim=-1)
        return self.need_think_head(feat).float().squeeze(-1)

    def predict_think_stop_logit(
        self,
        h_micro: torch.Tensor,
        r_prompt: torch.Tensor,
        u_curr: torch.Tensor,
        u_ctx: torch.Tensor,
        u_prev: torch.Tensor,
        think_idx: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        bsz = h_micro.size(0)
        device = h_micro.device
        with _fp32_guard(device):
            u_cur_n = F.normalize(u_curr.float(), p=2, dim=-1, eps=1e-6)
            u_ctx_n = F.normalize(u_ctx.float(), p=2, dim=-1, eps=1e-6)
            cos_ctx = (u_cur_n * u_ctx_n).sum(dim=-1, keepdim=True)
            has_prev = u_prev.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
            u_p_n = F.normalize(u_prev.float(), p=2, dim=-1, eps=1e-6)
            cos_prev = torch.where(
                has_prev, (u_cur_n * u_p_n).sum(dim=-1, keepdim=True), torch.zeros_like(cos_ctx)
            )
            if isinstance(think_idx, torch.Tensor):
                t_ratio = (
                    think_idx.to(device=device, dtype=torch.float32).reshape(bsz, 1)
                    / float(max(self.max_think_beats - 1, 1))
                ).clamp(0.0, 1.0)
            else:
                t_ratio = torch.full(
                    (bsz, 1),
                    min(float(think_idx) / float(max(self.max_think_beats - 1, 1)), 1.0),
                    device=device,
                    dtype=torch.float32,
                )
        u_proj = F.silu(self.think_stop_u_proj(_cast_for_mod(u_cur_n, self.think_stop_u_proj.weight)))
        feat = torch.cat(
            [h_micro.float(), r_prompt.float(), u_proj.float(), cos_ctx, cos_prev, t_ratio],
            dim=-1,
        )
        return self.think_stop_head(feat).float().squeeze(-1)

    def compute_fuel_gauge_features(
        self,
        u_curr: torch.Tensor,
        u_cum_sum: torch.Tensor,
        u_prev_cum_sum: torch.Tensor,
        u_macro: torch.Tensor,
        u_prev: torch.Tensor,
        beat_idx: torch.Tensor,
    ) -> torch.Tensor:
        bsz = u_curr.size(0)
        device = u_curr.device
        if not self.use_fuel_gauge:
            return torch.zeros((bsz, self.FUEL_DIM), device=device, dtype=torch.float32)

        with _fp32_guard(device):
            u_c = F.normalize(u_curr.float(), p=2, dim=-1, eps=1e-6)
            u_m = F.normalize(u_macro.float(), p=2, dim=-1, eps=1e-6)
            u_cum = F.normalize(u_cum_sum.float(), p=2, dim=-1, eps=1e-6)

            cos_curr_macro = (u_c * u_m).sum(dim=-1, keepdim=True)
            cos_cum_macro = (u_cum * u_m).sum(dim=-1, keepdim=True)

            has_prev_cum = u_prev_cum_sum.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
            u_prev_cum = F.normalize(u_prev_cum_sum.float(), p=2, dim=-1, eps=1e-6)
            cos_prev_cum = torch.where(
                has_prev_cum,
                (u_prev_cum * u_m).sum(dim=-1, keepdim=True),
                torch.zeros_like(cos_cum_macro),
            )
            delta_cov = cos_cum_macro - cos_prev_cum
            proj_cum = cos_cum_macro * u_cum
            uncovered_norm = (u_m - proj_cum).norm(p=2, dim=-1, keepdim=True)

            has_prev = u_prev.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
            u_p = F.normalize(u_prev.float(), p=2, dim=-1, eps=1e-6)
            cos_curr_prev = torch.where(
                has_prev, (u_c * u_p).sum(dim=-1, keepdim=True), torch.zeros_like(cos_curr_macro)
            )

            k_f = beat_idx.to(device=device, dtype=torch.float32).view(bsz, 1)
            cum_energy_ratio = u_cum_sum.float().norm(p=2, dim=-1, keepdim=True) / (k_f + 1.0)
            beat_ratio = k_f / float(max(self.max_beats_per_sent - 1, 1))
            beat_log = torch.log1p(k_f) / math.log(float(self.max_beats_per_sent + 1))

            return torch.cat(
                [
                    cos_curr_macro,
                    cos_cum_macro,
                    uncovered_norm,
                    delta_cov,
                    cos_curr_prev,
                    cum_energy_ratio,
                    beat_ratio,
                    beat_log,
                ],
                dim=-1,
            )

    def step_macro(
        self,
        h_ctx: torch.Tensor,
        r_prefill: torch.Tensor,
        u_prev_macro: torch.Tensor,
        u_last_micro: torch.Tensor,
        sent_idx: int,
        macro_states: Optional[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        bsz = h_ctx.size(0)
        device = h_ctx.device
        is_first = torch.full((bsz, 1), 1.0 if sent_idx == 0 else 0.0, device=device, dtype=torch.float32)
        m_in = self.macro_in_proj(
            torch.cat(
                [u_prev_macro.float(), u_last_micro.float(), h_ctx.float(), r_prefill.float(), is_first],
                dim=-1,
            )
        )
        h_macro, next_macro_states = self.macro_stream.step(m_in, macro_states)
        macro_cond = self.macro_cond_proj(
            torch.cat([h_macro.float(), h_ctx.float(), r_prefill.float()], dim=-1)
        )
        return h_macro, macro_cond, next_macro_states

    def predict_turn_stop_logit(
        self,
        h_macro: torch.Tensor,
        u_macro_curr: torch.Tensor,
        u_ctx: torch.Tensor,
        u_prev_macro: torch.Tensor,
        sent_idx: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        bsz = h_macro.size(0)
        device = h_macro.device
        with _fp32_guard(device):
            u_m = F.normalize(u_macro_curr.float(), p=2, dim=-1, eps=1e-6)
            u_c = F.normalize(u_ctx.float(), p=2, dim=-1, eps=1e-6)
            cos_ctx = (u_m * u_c).sum(dim=-1, keepdim=True)
            has_prev = u_prev_macro.float().norm(p=2, dim=-1, keepdim=True) > 1e-4
            u_pm = F.normalize(u_prev_macro.float(), p=2, dim=-1, eps=1e-6)
            cos_prev = torch.where(
                has_prev, (u_m * u_pm).sum(dim=-1, keepdim=True), torch.zeros_like(cos_ctx)
            )
            if isinstance(sent_idx, torch.Tensor):
                s_ratio = (
                    sent_idx.to(device=device, dtype=torch.float32).reshape(bsz, 1) / 4.0
                ).clamp(0.0, 1.0)
            else:
                s_ratio = torch.full(
                    (bsz, 1), min(float(sent_idx) / 4.0, 1.0), device=device, dtype=torch.float32
                )
        u_proj = F.silu(self.turn_stop_u_proj(_cast_for_mod(u_m, self.turn_stop_u_proj.weight)))
        feat = torch.cat([h_macro.float(), u_proj.float(), cos_ctx, cos_prev, s_ratio], dim=-1)
        return self.turn_stop_head(feat).float().squeeze(-1)

    def step_micro(
        self,
        phase_id: int,
        h_ctx: torch.Tensor,
        h_macro: torch.Tensor,
        u_macro: torch.Tensor,
        u_prev_beat: torch.Tensor,
        beat_idx: torch.Tensor,
        micro_states: Optional[List[torch.Tensor]],
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        hist_u: Optional[torch.Tensor] = None,
        hist_role: Optional[torch.Tensor] = None,
        hist_mask: Optional[torch.Tensor] = None,
        prompt_ctx_h: Optional[torch.Tensor] = None,
        r_prev_prompt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        bsz = h_ctx.size(0)
        device = h_ctx.device
        max_slot = self.beat_emb.num_embeddings - 1
        b_clamped = beat_idx.to(device=device, dtype=torch.long).clamp(0, max_slot)
        b_emb = self.beat_emb(b_clamped).float()
        p_emb = self.phase_emb(
            torch.full((bsz,), int(phase_id), device=device, dtype=torch.long)
        ).float()

        if self.uses_r_prev_feedback:
            r_fb = (
                torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
                if r_prev_prompt is None
                else r_prev_prompt.float()
            )
            in_parts = [
                u_prev_beat.float(),
                u_macro.float(),
                h_macro.float(),
                h_ctx.float(),
                r_fb,
                p_emb,
                b_emb,
            ]
        else:
            in_parts = [
                u_prev_beat.float(),
                u_macro.float(),
                h_macro.float(),
                h_ctx.float(),
                p_emb,
                b_emb,
            ]

        x_in = self.micro_in_proj(torch.cat(in_parts, dim=-1))
        h_micro, next_micro_states = self.micro_stream.step(x_in, micro_states)

        if self.uses_prompt_readout and self.prompt_readout is not None:
            r_prompt, _ = self.prompt_readout(
                h_micro, prompt_u, prompt_role, prompt_mask, prompt_ctx_h=prompt_ctx_h
            )
        else:
            r_prompt = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)

        if (
            self.uses_hybrid_retrieval
            and self.beat_retrieval_head is not None
            and hist_u is not None
            and hist_role is not None
            and hist_mask is not None
        ):
            r_ret, _ = self.beat_retrieval_head(h_micro, hist_u, hist_role, hist_mask)
        else:
            r_ret = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)

        micro_cond = self.micro_cond_proj(
            torch.cat(
                [h_micro.float(), h_macro.float(), u_macro.float(), r_prompt.float(), r_ret.float(), p_emb],
                dim=-1,
            )
        )
        return h_micro, micro_cond, r_prompt, next_micro_states

    def predict_beat_stop_logit(
        self,
        h_micro: torch.Tensor,
        fuel_feats: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.beat_stop_head(torch.cat([h_micro.float(), fuel_feats.float()], dim=-1))
            .float()
            .squeeze(-1)
        )

    @staticmethod
    def _masked_state_select(
        active: torch.Tensor,
        next_states: List[torch.Tensor],
        old_states: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        bsz = active.size(0)
        out: List[torch.Tensor] = []
        for ns, os_t in zip(next_states, old_states):
            view_shape = (bsz,) + (1,) * (ns.ndim - 1)
            out.append(torch.where(active.view(*view_shape), ns, os_t))
        return out

    @staticmethod
    def _compute_prompt_query_anchor(
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
        u_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Mean normalized `prompt_u` where `prompt_role == 1` ([QUERY]), fallback to `u_ctx`."""
        device = u_ctx.device
        with _fp32_guard(device):
            u_ctx_n = F.normalize(u_ctx.float(), p=2, dim=-1, eps=1e-6)
            if prompt_u.size(1) == 0:
                return u_ctx_n
            p_m = (
                prompt_mask.to(device=device)
                if prompt_mask.dtype == torch.bool
                else (prompt_mask.to(device=device) > 0.5)
            )
            q_mask = p_m & (prompt_role.to(device=device, dtype=torch.long) == 1)
            has_q = q_mask.any(dim=-1, keepdim=True)
            q_sum = (prompt_u.to(device=device, dtype=torch.float32) * q_mask.float().unsqueeze(-1)).sum(
                dim=1
            )
            q_mean = F.normalize(q_sum, p=2, dim=-1, eps=1e-6)
            return torch.where(has_q, q_mean, u_ctx_n)

    @staticmethod
    def _build_query_exclusion_mask(
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Exclude `[QUERY]` slots (`role == 1`) from pointer targets whenever `[FACT]` slots exist."""
        device = prompt_role.device
        if prompt_role.size(1) == 0:
            return torch.zeros_like(prompt_role, dtype=torch.bool)
        p_m = (
            prompt_mask.to(device=device)
            if prompt_mask.dtype == torch.bool
            else (prompt_mask.to(device=device) > 0.5)
        )
        roles = prompt_role.to(device=device, dtype=torch.long)
        has_facts = (p_m & (roles == 0)).any(dim=-1, keepdim=True)
        return (roles == 1) & has_facts

    def _prepare_prompt_micro_pool(
        self,
        prompt_micro_z_raw: Optional[torch.Tensor],
        prompt_micro_role: Optional[torch.Tensor],
        prompt_micro_mask: Optional[torch.Tensor],
        prompt_beat_z_raw: torch.Tensor,
        prompt_u: torch.Tensor,
        prompt_role: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare turn-start read-only `<=12t` micro-beat pointer pool with clause-level fallback.

        Bug Fix / #109 Round-2 Micro-Beat Granularity Alignment:
        (1) Problem: Clause-level `prompt_beats` (~17t) had `cos < 0.72` against `<=12t` answer
            micro-beats, suppressing Gate 1 micro `ptr_pi` to 0.221 and blocking `alpha=1.00` snap.
        (2) Resolution: Index turn-start read-only `<=12t` prompt micro-chunks (`#039`/`#040`)
            for `<answer>` micro pointer steps (`level_id=1`), while keeping clause-level beats
            for `<think>` and `macro` steps. Seamlessly falls back to clause-level beats if omitted.
        (3) Caveat: `prompt_micro_*` MUST ONLY come from read-only turn-start user prompts (`#039`).
        """
        device = prompt_u.device
        if prompt_micro_z_raw is None:
            return prompt_beat_z_raw, prompt_u, prompt_role, prompt_mask
        bsz_m, m_pm, _ = prompt_micro_z_raw.shape
        p_mic_z_raw = prompt_micro_z_raw.to(device=device, dtype=torch.float32)
        if m_pm > 0:
            p_mic_u = self.whitener.whiten_unit(p_mic_z_raw.reshape(-1, self.d_z)).view(
                bsz_m, m_pm, self.d_z
            )
        else:
            p_mic_u = torch.zeros((bsz_m, 0, self.d_z), device=device, dtype=torch.float32)
        p_mic_role = (
            prompt_micro_role.to(device=device, dtype=torch.long).clamp(0, 1)
            if prompt_micro_role is not None
            else torch.zeros((bsz_m, m_pm), device=device, dtype=torch.long)
        )
        p_mic_mask = (
            (
                prompt_micro_mask.to(device=device)
                if prompt_micro_mask.dtype == torch.bool
                else (prompt_micro_mask.to(device=device) > 0.5)
            )
            if prompt_micro_mask is not None
            else torch.ones((bsz_m, m_pm), device=device, dtype=torch.bool)
        )
        return p_mic_z_raw, p_mic_u, p_mic_role, p_mic_mask

    def compute_loss(
        self,
        prompt_beat_z_raw: torch.Tensor,
        prompt_beat_role: torch.Tensor,
        prompt_beat_mask: torch.Tensor,
        need_think: torch.Tensor,
        think_beat_z_raw: torch.Tensor,
        think_beat_valid: torch.Tensor,
        ans_sent_macro_z_raw: torch.Tensor,
        ans_sent_valid: torch.Tensor,
        ans_beat_z_raw: torch.Tensor,
        ans_beat_valid: torch.Tensor,
        ctx_z_raw: Optional[torch.Tensor] = None,
        knowledge_pool: Optional[FrozenKnowledgePool] = None,
        ans_beat_target_ids: Optional[torch.Tensor] = None,
        ans_beat_target_mask: Optional[torch.Tensor] = None,
        scheduled_cavity_rollout_prob: float = 0.0,
        vocab_size: int = 8000,
        turn_ends_at_last_sent: Optional[torch.Tensor] = None,
        prompt_micro_z_raw: Optional[torch.Tensor] = None,
        prompt_micro_role: Optional[torch.Tensor] = None,
        prompt_micro_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Jointly train prompt prefill/readout, `need_think`, `<think>` phase, `<answer>` phase & selector."""
        device = prompt_beat_z_raw.device
        bsz, s_max, m_max, _ = ans_beat_z_raw.shape
        t_th_max = think_beat_z_raw.size(1)

        th_val = (
            think_beat_valid.to(device=device)
            if think_beat_valid.dtype == torch.bool
            else (think_beat_valid.to(device=device) > 0.5)
        )
        s_val = (
            ans_sent_valid.to(device=device)
            if ans_sent_valid.dtype == torch.bool
            else (ans_sent_valid.to(device=device) > 0.5)
        )
        b_val = (
            (
                ans_beat_valid.to(device=device)
                if ans_beat_valid.dtype == torch.bool
                else (ans_beat_valid.to(device=device) > 0.5)
            )
            & s_val.unsqueeze(-1)
        )
        nt_target = (
            need_think.to(device=device, dtype=torch.float32)
            if need_think.dtype != torch.bool
            else need_think.to(device=device).float()
        ).reshape(bsz)

        th_val_cpu = th_val.detach().cpu()
        s_val_cpu = s_val.detach().cpu()
        b_val_cpu = b_val.detach().cpu()
        th_step_counts_cpu: List[int] = [int(x) for x in th_val_cpu.long().sum(dim=0).tolist()]
        s_step_counts_cpu: List[int] = [int(x) for x in s_val_cpu.long().sum(dim=0).tolist()]
        b_step_counts_cpu: List[List[int]] = [
            [int(x) for x in row] for row in b_val_cpu.long().sum(dim=0).tolist()
        ]
        beat_counts_cpu = b_val_cpu.long().sum(dim=2)

        th_active_steps: List[int] = [t for t in range(t_th_max) if th_step_counts_cpu[t] > 0]
        t_think = len(th_active_steps)

        s_active_steps: List[int] = [s for s in range(s_max) if s_step_counts_cpu[s] > 0]
        t_macro = len(s_active_steps)

        b_active_coords: List[Tuple[int, int]] = [
            (s, k)
            for s in s_active_steps
            for k in range(m_max)
            if b_step_counts_cpu[s][k] > 0
        ]
        t_micro = len(b_active_coords)

        if turn_ends_at_last_sent is None:
            turn_ends_b = torch.ones((bsz,), device=device, dtype=torch.bool)
        elif turn_ends_at_last_sent.dtype == torch.bool:
            turn_ends_b = turn_ends_at_last_sent.to(device=device).reshape(bsz)
        else:
            turn_ends_b = (
                turn_ends_at_last_sent.to(device=device, dtype=torch.float32).reshape(bsz) > 0.5
            )

        # 1. Prompt prefill & adaptive `need_think` routing loss
        prefill = self._encode_prompt_and_prefill(
            prompt_beat_z_raw=prompt_beat_z_raw,
            prompt_beat_role=prompt_beat_role,
            prompt_beat_mask=prompt_beat_mask,
            ctx_z_raw=ctx_z_raw,
            knowledge_pool=knowledge_pool,
        )
        h_ctx: torch.Tensor = prefill["h_ctx"]
        u_ctx: torch.Tensor = prefill["u_ctx"]
        h_prefill: torch.Tensor = prefill["h_prefill"]
        r_prefill: torch.Tensor = prefill["r_prefill"]
        prompt_u: torch.Tensor = prefill["prompt_u"]
        prompt_ctx_h: Optional[torch.Tensor] = prefill["prompt_ctx_h"]
        prompt_role: torch.Tensor = prefill["prompt_role"]
        prompt_mask: torch.Tensor = prefill["prompt_mask"]
        micro_states: List[torch.Tensor] = prefill["micro_states"]

        nt_logits = self.predict_need_think_logit(h_prefill, r_prefill, u_ctx)
        loss_need_think = _balanced_bce_with_logits(nt_logits, nt_target)

        # Pre-whiten <think> and <answer> targets
        if t_th_max > 0:
            u_think_gt_all = self.whitener.whiten_unit(
                think_beat_z_raw.reshape(-1, self.d_z)
            ).view(bsz, t_th_max, self.d_z)
            z_think_wht_all = self.whitener.whiten(
                think_beat_z_raw.reshape(-1, self.d_z)
            ).view(bsz, t_th_max, self.d_z)
        else:
            u_think_gt_all = torch.zeros((bsz, 0, self.d_z), device=device, dtype=torch.float32)
            z_think_wht_all = torch.zeros((bsz, 0, self.d_z), device=device, dtype=torch.float32)

        u_macro_gt_all = self.whitener.whiten_unit(
            ans_sent_macro_z_raw.reshape(-1, self.d_z)
        ).view(bsz, s_max, self.d_z)
        z_macro_wht_all = self.whitener.whiten(
            ans_sent_macro_z_raw.reshape(-1, self.d_z)
        ).view(bsz, s_max, self.d_z)
        u_beat_gt_all = self.whitener.whiten_unit(
            ans_beat_z_raw.reshape(-1, self.d_z)
        ).view(bsz, s_max, m_max, self.d_z)
        z_beat_wht_all = self.whitener.whiten(
            ans_beat_z_raw.reshape(-1, self.d_z)
        ).view(bsz, s_max, m_max, self.d_z)

        zeros_u = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
        cav_prob = float(scheduled_cavity_rollout_prob)

        # Causal beat cache for Arm B (and NCE hard negatives for prompt/think)
        hist_u_list: List[torch.Tensor] = [prompt_u]
        hist_role_list: List[torch.Tensor] = [prompt_role]
        hist_mask_list: List[torch.Tensor] = [prompt_mask]

        # 2. <think> Phase (phase_id = 0)
        u_query = self._compute_prompt_query_anchor(prompt_u, prompt_role, prompt_mask, u_ctx)
        query_excl_mask = self._build_query_exclusion_mask(prompt_role, prompt_mask)
        _, p_mic_u, p_mic_role, p_mic_mask = self._prepare_prompt_micro_pool(
            prompt_micro_z_raw=prompt_micro_z_raw,
            prompt_micro_role=prompt_micro_role,
            prompt_micro_mask=prompt_micro_mask,
            prompt_beat_z_raw=prompt_beat_z_raw,
            prompt_u=prompt_u,
            prompt_role=prompt_role,
            prompt_mask=prompt_mask,
        )
        mic_query_excl_mask = self._build_query_exclusion_mask(p_mic_role, p_mic_mask)

        # Bug Fix / #109 Round-3 Pointer-Grounded <think> -> <answer> Handoff (Fix A & Fix B):
        # (1) Problem: (A) `u_last_think_anchor` blindly overwrote with the final `<think>` beat,
        #     so trailing non-copyable verification beats (e.g. `排除干扰...`) poisoned `macro`'s
        #     `u_anchor`, crashing Gate 1 `macro_pi -> 0.026` / `micro_pi -> 0.044`; (B) training fed
        #     synthetic GT `<think>` text vectors into `u_prev_think` and `step_macro`, whereas
        #     rollout fed exact pointer-copied prompt fact vectors, causing train/rollout mismatch.
        # (2) Resolution: Track `u_last_copied_think` + `has_copied_think` updated ONLY on
        #     pointer-grounded `<think>` steps (training: `is_copy`; inference: `pi >= 0.50`), feed
        #     exact matched `prompt_u[best_idx]` as on-policy `u_fb_t` on copyable `<think>` steps,
        #     and hand `u_last_copied_think` (fallback `u_query` / `u_last_think`) to both
        #     `step_macro` and `macro` pointer `u_anchor` identically across train and rollout.
        # (3) Caveat: Strictly zero task-family labels; `u_last_copied_think` updates purely from
        #     domain-agnostic cosine/margin (train) and pointer confidence `pi >= 0.50` (inference).
        think_counts = th_val.long().sum(dim=1)
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        u_prev_think_anchor = zeros_u.clone()
        u_last_copied_think = zeros_u.clone()
        has_copied_think = torch.zeros((bsz,), device=device, dtype=torch.bool)
        r_prev_prompt = r_prefill.clone()
        think_visited = query_excl_mask.clone()

        ptr_ce_losses: List[torch.Tensor] = []
        ptr_gate_losses: List[torch.Tensor] = []
        ptr_blend_losses: List[torch.Tensor] = []
        ptr_pi_means: List[torch.Tensor] = []
        ptr_pi_macro_means: List[torch.Tensor] = []
        ptr_pi_micro_means: List[torch.Tensor] = []

        th_z1_steps: List[torch.Tensor] = []
        th_cond_steps: List[torch.Tensor] = []
        th_uprev_steps: List[torch.Tensor] = []
        th_mu_steps: List[torch.Tensor] = []
        th_sig_steps: List[torch.Tensor] = []
        th_mask_steps: List[torch.Tensor] = []
        th_nce_losses: List[torch.Tensor] = []

        th_stop_h_list: List[torch.Tensor] = []
        th_stop_r_list: List[torch.Tensor] = []
        th_stop_u_list: List[torch.Tensor] = []
        th_stop_uprev_list: List[torch.Tensor] = []
        th_stop_tidx_list: List[torch.Tensor] = []
        th_stop_tgt_list: List[torch.Tensor] = []

        # Bug Fix / PyTorch MPS Async `non_blocking=True` Race Guard (#131):
        # (1) Problem: Unconditional `non_blocking=True` on CPU->MPS transfers of index/mask
        #     tensors can race with subsequent MPS indexing kernels and read stale zeros.
        # (2) Resolution: Gate `non_blocking=(device.type == "cuda")` so CUDA keeps async H2D
        #     overlap while MPS/CPU execute synchronous transfers.
        # (3) Caveat: Keep `nb_h2d = (device.type == "cuda")` for all CPU->device mask/index copies.
        nb_h2d = device.type == "cuda"
        if t_think > 0:
            th_mask_cpu = torch.stack([th_val_cpu[:, t] for t in th_active_steps], dim=0)
            th_t_cpu, th_b_cpu = torch.nonzero(th_mask_cpu, as_tuple=True)
            th_active_counts = [th_step_counts_cpu[t] for t in th_active_steps]
            th_mask_dev = th_mask_cpu.to(device=device, non_blocking=nb_h2d)
            th_t_dev = th_t_cpu.to(device=device, non_blocking=nb_h2d)
            th_b_dev = th_b_cpu.to(device=device, non_blocking=nb_h2d)
        else:
            th_active_counts = []
            th_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            th_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            th_b_dev = torch.zeros((0,), device=device, dtype=torch.long)

        th_cursor = 0
        for t_idx_step, t in enumerate(th_active_steps):
            n_t = th_active_counts[t_idx_step]
            act_t = th_val[:, t]
            idx_t = th_b_dev[th_cursor : th_cursor + n_t]
            th_cursor += n_t

            hist_u_cat = torch.cat(hist_u_list, dim=1) if self.uses_hybrid_retrieval else None
            hist_r_cat = torch.cat(hist_role_list, dim=1) if self.uses_hybrid_retrieval else None
            hist_m_cat = torch.cat(hist_mask_list, dim=1) if self.uses_hybrid_retrieval else None

            h_micro_t, micro_cond_t, r_prompt_t, next_micro_states = self.step_micro(
                phase_id=0,
                h_ctx=h_ctx,
                h_macro=zeros_h,
                u_macro=zeros_u,
                u_prev_beat=u_prev_think,
                beat_idx=torch.full((bsz,), t, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                hist_u=hist_u_cat,
                hist_role=hist_r_cat,
                hist_mask=hist_m_cat,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = self._masked_state_select(act_t, next_micro_states, micro_states)
            r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_prompt_t, r_prev_prompt)

            u_gt_t = u_think_gt_all[:, t, :]
            z_wht_t = z_think_wht_all[:, t, :]
            has_prev_t = t > 0
            mu_t, sig_t = self.micro_flow_head.predict_prior(
                micro_cond_t,
                u_prev=(u_prev_think if has_prev_t else None),
                u_macro=None,
            )
            th_z1_steps.append(z_wht_t)
            th_cond_steps.append(micro_cond_t)
            th_uprev_steps.append(u_prev_think if has_prev_t else zeros_u)
            th_mu_steps.append(mu_t)
            th_sig_steps.append(sig_t)
            th_mask_steps.append(act_t)

            is_copy_th = torch.zeros((bsz,), device=device, dtype=torch.bool)
            u_ptr_th_fb: Optional[torch.Tensor] = None
            if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                u_anc_th = u_query if t == 0 else u_prev_think_anchor
                ptr_th = self.prompt_pointer_head(
                    q_state=h_micro_t,
                    r_prompt=r_prompt_t,
                    u_gen_prior=mu_t,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    visited_mask=think_visited,
                    level_id=0,
                    u_anchor=u_anc_th,
                )
                l_ce, l_gate, l_blend, m_pi, best_idx, is_copy = self._compute_pointer_step_losses(
                    ptr_out=ptr_th,
                    u_tgt=u_gt_t,
                    mu_gen=mu_t,
                    prompt_u=prompt_u,
                    prompt_mask=prompt_mask,
                    active_mask=act_t,
                    visited_mask=think_visited,
                    copy_hi_thresh=0.55,
                    copy_lo_thresh=0.45,
                    margin_thresh=0.10,
                )
                ptr_ce_losses.append(l_ce)
                ptr_gate_losses.append(l_gate)
                ptr_blend_losses.append(l_blend)
                ptr_pi_means.append(m_pi)
                if prompt_u.size(1) > 0:
                    is_copy_th = is_copy
                    upd_vis = act_t & is_copy_th
                    new_vis = torch.zeros_like(think_visited)
                    new_vis.scatter_(
                        1,
                        best_idx.unsqueeze(1).clamp(0, prompt_u.size(1) - 1),
                        upd_vis.unsqueeze(1),
                    )
                    think_visited = think_visited | new_vis
                    u_matched_fact = (
                        prompt_u.gather(
                            1,
                            best_idx.view(bsz, 1, 1)
                            .clamp(0, prompt_u.size(1) - 1)
                            .expand(bsz, 1, self.d_z),
                        )
                        .squeeze(1)
                        .detach()
                    )
                    u_last_copied_think = torch.where(
                        upd_vis.unsqueeze(-1), u_matched_fact, u_last_copied_think
                    )
                    has_copied_think = has_copied_think | upd_vis
                    u_hop_anc = torch.where(
                        is_copy_th.unsqueeze(-1),
                        u_matched_fact,
                        torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_gt_t),
                    )
                    u_ptr_th_fb = torch.where(is_copy_th.unsqueeze(-1), u_matched_fact, u_gt_t)
                else:
                    u_hop_anc = u_gt_t
                u_prev_think_anchor = torch.where(act_t.unsqueeze(-1), u_hop_anc, u_prev_think_anchor)

            if n_t >= 2:
                nce_hist_u = torch.cat(hist_u_list, dim=1)[idx_t]
                nce_hist_m = torch.cat(hist_mask_list, dim=1)[idx_t]
                th_nce_losses.append(
                    self.anti_stag_nce(
                        mu_t[idx_t],
                        u_gt_t[idx_t],
                        u_hist=nce_hist_u,
                        hist_mask=nce_hist_m,
                        u_prev=(u_prev_think[idx_t] if has_prev_t else None),
                    )
                )

            u_fb_base = u_ptr_th_fb if u_ptr_th_fb is not None else u_gt_t
            if cav_prob > 0.0:
                use_cav = (
                    (torch.rand((bsz, 1), device=device) < cav_prob)
                    & act_t.unsqueeze(-1)
                    & (~is_copy_th.unsqueeze(-1))
                )
                u_fb_t = torch.where(use_cav, _spherical_cavity_jitter_unit(mu_t.detach()), u_fb_base)
            else:
                u_fb_t = u_fb_base

            th_stop_h_list.append(h_micro_t)
            th_stop_r_list.append(r_prompt_t)
            th_stop_u_list.append(u_fb_t)
            th_stop_uprev_list.append(u_prev_think)
            th_stop_tidx_list.append(torch.full((bsz,), t, device=device, dtype=torch.long))
            th_stop_tgt_list.append((think_counts == (t + 1)).float())

            hist_u_list.append(u_fb_t.unsqueeze(1))
            hist_role_list.append(torch.full((bsz, 1), 2, device=device, dtype=torch.long))
            hist_mask_list.append(act_t.unsqueeze(1))

            u_prev_think = torch.where(act_t.unsqueeze(-1), u_fb_t, u_prev_think)
            u_last_think = torch.where(act_t.unsqueeze(-1), u_fb_t, u_last_think)

        # 3. <answer> Phase (phase_id = 1)
        if t_macro > 0:
            macro_mask_cpu = torch.stack([s_val_cpu[:, s] for s in s_active_steps], dim=0)
            macro_t_cpu, macro_b_cpu = torch.nonzero(macro_mask_cpu, as_tuple=True)
            macro_active_counts = [s_step_counts_cpu[s] for s in s_active_steps]
            macro_mask_dev = macro_mask_cpu.to(device=device, non_blocking=nb_h2d)
            macro_t_dev = macro_t_cpu.to(device=device, non_blocking=nb_h2d)
            macro_b_dev = macro_b_cpu.to(device=device, non_blocking=nb_h2d)
            u_macro_gt_steps = torch.stack(
                [u_macro_gt_all[:, s, :] for s in s_active_steps], dim=1
            )
            v_macro_gt_steps = macro_mask_dev.transpose(0, 1)
        else:
            macro_active_counts = []
            macro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            macro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            macro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)
            u_macro_gt_steps = None
            v_macro_gt_steps = None

        if t_micro > 0:
            micro_mask_cpu = torch.stack(
                [b_val_cpu[:, s, k] for (s, k) in b_active_coords], dim=0
            )
            micro_t_cpu, micro_b_cpu = torch.nonzero(micro_mask_cpu, as_tuple=True)
            micro_active_counts = [b_step_counts_cpu[s][k] for (s, k) in b_active_coords]
            micro_mask_dev = micro_mask_cpu.to(device=device, non_blocking=nb_h2d)
            micro_t_dev = micro_t_cpu.to(device=device, non_blocking=nb_h2d)
            micro_b_dev = micro_b_cpu.to(device=device, non_blocking=nb_h2d)
            u_micro_gt_steps = torch.stack(
                [u_beat_gt_all[:, s, k, :] for (s, k) in b_active_coords], dim=1
            )
            v_micro_gt_steps = micro_mask_dev.transpose(0, 1)
        else:
            micro_active_counts = []
            micro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            micro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            micro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)
            u_micro_gt_steps = None
            v_micro_gt_steps = None

        sent_counts = s_val.long().sum(dim=1)
        beat_counts = b_val.long().sum(dim=2)

        macro_states = self.macro_stream.init_state(bsz, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = (
            torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_last_think)
            if self.uses_latent_pointer
            else u_last_think.clone()
        )
        u_prev_ans_beat = zeros_u.clone()

        macro_nce_losses: List[torch.Tensor] = []
        micro_nce_losses: List[torch.Tensor] = []

        macro_z1_steps: List[torch.Tensor] = []
        macro_cond_steps: List[torch.Tensor] = []
        macro_uprev_steps: List[torch.Tensor] = []
        macro_umacro_steps: List[torch.Tensor] = []
        macro_mu_steps: List[torch.Tensor] = []
        macro_sig_steps: List[torch.Tensor] = []

        ts_h_steps: List[torch.Tensor] = []
        ts_um_steps: List[torch.Tensor] = []
        ts_uprev_steps: List[torch.Tensor] = []
        ts_target_steps: List[torch.Tensor] = []

        micro_z1_steps: List[torch.Tensor] = []
        micro_cond_steps: List[torch.Tensor] = []
        micro_uprev_steps: List[torch.Tensor] = []
        micro_umacro_steps: List[torch.Tensor] = []
        micro_mu_steps: List[torch.Tensor] = []
        micro_sig_steps: List[torch.Tensor] = []

        bs_hmicro_steps: List[torch.Tensor] = []
        bs_fuel_steps: List[torch.Tensor] = []
        bs_target_steps: List[torch.Tensor] = []

        use_selector = (
            knowledge_pool is not None
            and ans_beat_target_ids is not None
            and ans_beat_target_mask is not None
        )
        sel_zm_steps: List[torch.Tensor] = []
        sel_zc_steps: List[torch.Tensor] = []
        sel_tids_steps: List[torch.Tensor] = []
        sel_tmask_steps: List[torch.Tensor] = []

        macro_cursor = 0
        micro_cursor = 0
        t_mic = 0

        soft_deflator: Optional[SoftTurnSpokenSubspaceDeflatorV6] = (
            SoftTurnSpokenSubspaceDeflatorV6(bsz, self.d_z, r_max=16, device=device)
            if self.use_soft_gs
            else None
        )
        soft_gs_losses: List[torch.Tensor] = []

        for t_mac, s in enumerate(s_active_steps):
            n_s = macro_active_counts[t_mac]
            active_s = s_val[:, s]
            idx_s = macro_b_dev[macro_cursor : macro_cursor + n_s]
            macro_cursor += n_s

            r_macro_ctx = r_prev_prompt if self.uses_r_prev_feedback else r_prefill
            h_macro_s, macro_cond_s, next_macro_states = self.step_macro(
                h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, s, macro_states
            )
            macro_states = self._masked_state_select(active_s, next_macro_states, macro_states)

            u_macro_gt_s = u_macro_gt_all[:, s, :]
            z_macro_wht_s = z_macro_wht_all[:, s, :]
            mu_macro_all, sig_macro_all = self.macro_flow_head.predict_prior(
                macro_cond_s,
                u_prev=(u_prev_macro if s > 0 else None),
                u_macro=u_ctx,
            )
            if soft_deflator is not None and s >= 1:
                mu_macro_eff, _ = soft_deflator.soft_deflate(
                    mu_macro_all, alpha=self.current_soft_gs_alpha()
                )
                with _fp32_guard(device):
                    u_m_gt_n = F.normalize(u_macro_gt_s.float(), p=2, dim=-1, eps=1e-6)
                    soft_gs_losses.append(
                        (1.0 - (mu_macro_eff.float() * u_m_gt_n).sum(dim=-1))[active_s].mean()
                    )
            else:
                mu_macro_eff = mu_macro_all

            macro_z1_steps.append(z_macro_wht_s)
            macro_cond_steps.append(macro_cond_s)
            macro_uprev_steps.append(u_prev_macro if s > 0 else zeros_u)
            macro_umacro_steps.append(u_ctx)
            macro_mu_steps.append(mu_macro_all)
            macro_sig_steps.append(sig_macro_all)

            if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                u_anc_mac = (
                    torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_query)
                    if s == 0
                    else u_prev_macro
                )
                ptr_mac = self.prompt_pointer_head(
                    q_state=h_macro_s,
                    r_prompt=r_macro_ctx,
                    u_gen_prior=mu_macro_all,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    visited_mask=query_excl_mask,
                    level_id=2,
                    u_anchor=u_anc_mac,
                )
                l_ce, l_gate, l_blend, m_pi, _, _ = self._compute_pointer_step_losses(
                    ptr_out=ptr_mac,
                    u_tgt=u_macro_gt_s,
                    mu_gen=mu_macro_all,
                    prompt_u=prompt_u,
                    prompt_mask=prompt_mask,
                    active_mask=active_s,
                    visited_mask=query_excl_mask,
                    copy_hi_thresh=self.ans_copy_hi_thresh,
                    copy_lo_thresh=self.ans_copy_lo_thresh,
                    margin_thresh=self.ans_copy_margin_thresh,
                )
                ptr_ce_losses.append(l_ce)
                ptr_gate_losses.append(l_gate)
                ptr_blend_losses.append(l_blend)
                ptr_pi_means.append(m_pi)
                ptr_pi_macro_means.append(m_pi)

            if n_s >= 2:
                prev_m_sub = u_prev_macro[idx_s] if s > 0 else None
                if t_mac > 0 and u_macro_gt_steps is not None and v_macro_gt_steps is not None:
                    mh_u = u_macro_gt_steps[idx_s, :t_mac, :]
                    mh_v = v_macro_gt_steps[idx_s, :t_mac]
                    macro_nce_losses.append(
                        self.anti_stag_nce(
                            mu_macro_eff[idx_s],
                            u_macro_gt_s[idx_s],
                            u_hist=mh_u,
                            hist_mask=mh_v,
                            u_prev=prev_m_sub,
                        )
                    )
                else:
                    macro_nce_losses.append(
                        self.anti_stag_nce(mu_macro_eff[idx_s], u_macro_gt_s[idx_s])
                    )

            if cav_prob > 0.0:
                use_pred_m = (torch.rand((bsz, 1), device=device) < cav_prob) & active_s.unsqueeze(-1)
                u_macro_for_micro = torch.where(
                    use_pred_m, _spherical_cavity_jitter_unit(mu_macro_all.detach()), u_macro_gt_s
                )
            else:
                u_macro_for_micro = u_macro_gt_s

            ts_h_steps.append(h_macro_s)
            ts_um_steps.append(u_macro_for_micro)
            ts_uprev_steps.append(u_prev_macro)
            ts_target_steps.append(((sent_counts == (s + 1)) & turn_ends_b).float())

            u_cum_sum = zeros_u.clone()
            ans_micro_visited = mic_query_excl_mask.clone()
            for k in range(m_max):
                n_b = b_step_counts_cpu[s][k]
                if n_b == 0:
                    continue
                active_b = b_val[:, s, k]
                idx_b = micro_b_dev[micro_cursor : micro_cursor + n_b]
                micro_cursor += n_b

                hist_u_cat = torch.cat(hist_u_list, dim=1) if self.uses_hybrid_retrieval else None
                hist_r_cat = torch.cat(hist_role_list, dim=1) if self.uses_hybrid_retrieval else None
                hist_m_cat = torch.cat(hist_mask_list, dim=1) if self.uses_hybrid_retrieval else None

                h_micro_sk, micro_cond_sk, r_prompt_sk, next_micro_states = self.step_micro(
                    phase_id=1,
                    h_ctx=h_ctx,
                    h_macro=h_macro_s,
                    u_macro=u_macro_for_micro,
                    u_prev_beat=u_prev_ans_beat,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    hist_u=hist_u_cat,
                    hist_role=hist_r_cat,
                    hist_mask=hist_m_cat,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = self._masked_state_select(active_b, next_micro_states, micro_states)
                r_prev_prompt = torch.where(active_b.unsqueeze(-1), r_prompt_sk, r_prev_prompt)

                u_gt_sk = u_beat_gt_all[:, s, k, :]
                z_wht_sk = z_beat_wht_all[:, s, k, :]
                has_prev_beat = (s > 0) or (k > 0)

                mu_micro_all, sig_micro_all = self.micro_flow_head.predict_prior(
                    micro_cond_sk,
                    u_prev=(u_prev_ans_beat if has_prev_beat else None),
                    u_macro=u_macro_for_micro,
                )
                micro_z1_steps.append(z_wht_sk)
                micro_cond_steps.append(micro_cond_sk)
                micro_uprev_steps.append(u_prev_ans_beat if has_prev_beat else zeros_u)
                micro_umacro_steps.append(u_macro_for_micro)
                micro_mu_steps.append(mu_micro_all)
                micro_sig_steps.append(sig_micro_all)

                if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                    ptr_mic = self.prompt_pointer_head(
                        q_state=h_micro_sk,
                        r_prompt=r_prompt_sk,
                        u_gen_prior=mu_micro_all,
                        prompt_u=p_mic_u,
                        prompt_role=p_mic_role,
                        prompt_mask=p_mic_mask,
                        visited_mask=ans_micro_visited,
                        level_id=1,
                        u_anchor=u_macro_for_micro,
                    )
                    l_ce, l_gate, l_blend, m_pi, best_mic_idx, is_mic_copy = (
                        self._compute_pointer_step_losses(
                            ptr_out=ptr_mic,
                            u_tgt=u_gt_sk,
                            mu_gen=mu_micro_all,
                            prompt_u=p_mic_u,
                            prompt_mask=p_mic_mask,
                            active_mask=active_b,
                            visited_mask=ans_micro_visited,
                            copy_hi_thresh=self.ans_copy_hi_thresh,
                            copy_lo_thresh=self.ans_copy_lo_thresh,
                            margin_thresh=self.ans_copy_margin_thresh,
                        )
                    )
                    ptr_ce_losses.append(l_ce)
                    ptr_gate_losses.append(l_gate)
                    ptr_blend_losses.append(l_blend)
                    ptr_pi_means.append(m_pi)
                    ptr_pi_micro_means.append(m_pi)
                    if p_mic_u.size(1) > 0:
                        upd_m_vis = active_b & is_mic_copy
                        new_m_vis = torch.zeros_like(ans_micro_visited)
                        new_m_vis.scatter_(
                            1,
                            best_mic_idx.unsqueeze(1).clamp(0, p_mic_u.size(1) - 1),
                            upd_m_vis.unsqueeze(1),
                        )
                        ans_micro_visited = ans_micro_visited | new_m_vis

                if n_b >= 2:
                    prev_b_sub = u_prev_ans_beat[idx_b] if has_prev_beat else None
                    if t_mic > 0 and u_micro_gt_steps is not None and v_micro_gt_steps is not None:
                        bh_u = u_micro_gt_steps[idx_b, :t_mic, :]
                        bh_v = v_micro_gt_steps[idx_b, :t_mic]
                        micro_nce_losses.append(
                            self.anti_stag_nce(
                                mu_micro_all[idx_b],
                                u_gt_sk[idx_b],
                                u_hist=bh_u,
                                hist_mask=bh_v,
                                u_prev=prev_b_sub,
                            )
                        )
                    else:
                        micro_nce_losses.append(
                            self.anti_stag_nce(mu_micro_all[idx_b], u_gt_sk[idx_b])
                        )

                if cav_prob > 0.0:
                    use_cav = (torch.rand((bsz, 1), device=device) < cav_prob) & active_b.unsqueeze(-1)
                    u_fb = torch.where(
                        use_cav, _spherical_cavity_jitter_unit(mu_micro_all.detach()), u_gt_sk
                    )
                else:
                    u_fb = u_gt_sk

                u_prev_cum = u_cum_sum
                u_new_cum = torch.where(active_b.unsqueeze(-1), u_cum_sum + u_fb, u_cum_sum)
                fuel = self.compute_fuel_gauge_features(
                    u_curr=u_fb,
                    u_cum_sum=u_new_cum,
                    u_prev_cum_sum=u_prev_cum,
                    u_macro=u_macro_for_micro,
                    u_prev=u_prev_ans_beat,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                )
                bs_hmicro_steps.append(h_micro_sk)
                bs_fuel_steps.append(fuel)
                bs_target_steps.append((beat_counts[:, s] == (k + 1)).float())

                if use_selector and ans_beat_target_ids is not None and ans_beat_target_mask is not None:
                    if self.uses_selector_onpolicy_jitter:
                        # Mix clean GT, spherical cavity jitter, and on-policy predicted prior
                        p_m = torch.rand((bsz, 1), device=device)
                        u_m_jit = _spherical_cavity_jitter_unit(u_macro_gt_s, 0.72, 0.96)
                        u_m_onp = _spherical_cavity_jitter_unit(mu_macro_all.detach(), 0.80, 0.98)
                        u_sel_m = torch.where(
                            p_m < 0.40,
                            u_m_onp,
                            torch.where(p_m < 0.75, u_m_jit, u_macro_for_micro),
                        )

                        p_c = torch.rand((bsz, 1), device=device)
                        u_c_jit = _spherical_cavity_jitter_unit(u_gt_sk, 0.72, 0.96)
                        u_c_onp = _spherical_cavity_jitter_unit(mu_micro_all.detach(), 0.78, 0.98)
                        u_sel_c = torch.where(
                            p_c < 0.40,
                            u_c_onp,
                            torch.where(p_c < 0.75, u_c_jit, u_gt_sk),
                        )

                        zm_base = self.whitener.unit_to_wht_shell(u_sel_m)
                        zc_base = self.whitener.unit_to_wht_shell(u_sel_c)
                    else:
                        zm_base = self.whitener.unit_to_wht_shell(u_macro_for_micro)
                        zc_base = z_wht_sk

                    zm_sel, zc_sel = self._apply_selector_query_adapter(
                        zm_base, zc_base, h_micro=h_micro_sk, r_prompt=r_prompt_sk
                    )
                    sel_zm_steps.append(zm_sel)
                    sel_zc_steps.append(zc_sel)
                    sel_tids_steps.append(ans_beat_target_ids[:, s, k])
                    sel_tmask_steps.append(ans_beat_target_mask[:, s, k])

                hist_u_list.append(u_fb.unsqueeze(1))
                hist_role_list.append(torch.full((bsz, 1), 3, device=device, dtype=torch.long))
                hist_mask_list.append(active_b.unsqueeze(1))

                u_cum_sum = u_new_cum
                u_prev_ans_beat = torch.where(active_b.unsqueeze(-1), u_fb, u_prev_ans_beat)
                u_last_micro = torch.where(active_b.unsqueeze(-1), u_fb, u_last_micro)
                t_mic += 1

            u_prev_macro = torch.where(active_s.unsqueeze(-1), u_macro_for_micro, u_prev_macro)
            if soft_deflator is not None:
                soft_deflator.push(u_macro_gt_s, active_mask=active_s)

        zero = torch.zeros((), device=device, dtype=torch.float32)

        # Combine <think> and <answer> micro-beat flow losses through shared `micro_flow_head`
        all_micro_z1: List[torch.Tensor] = list(th_z1_steps) + list(micro_z1_steps)
        all_micro_cond: List[torch.Tensor] = list(th_cond_steps) + list(micro_cond_steps)
        all_micro_uprev: List[torch.Tensor] = list(th_uprev_steps) + list(micro_uprev_steps)
        all_micro_umacro: List[torch.Tensor] = (
            [zeros_u for _ in th_z1_steps] + list(micro_umacro_steps)
        )
        all_micro_mu: List[torch.Tensor] = list(th_mu_steps) + list(micro_mu_steps)
        all_micro_sig: List[torch.Tensor] = list(th_sig_steps) + list(micro_sig_steps)

        if (t_think + t_micro) > 0:
            comb_counts = list(th_active_counts) + list(micro_active_counts)
            comb_mask_dev = torch.cat([th_mask_dev, micro_mask_dev], dim=0)
            comb_t_dev = torch.cat(
                [th_t_dev, micro_t_dev + t_think], dim=0
            )
            comb_b_dev = torch.cat([th_b_dev, micro_b_dev], dim=0)
            loss_micro_flow, _ = self.micro_flow_head.compute_loss_batched(
                z1_wht_steps=torch.stack(all_micro_z1, dim=0),
                cond_steps=torch.stack(all_micro_cond, dim=0),
                whitener=self.whitener,
                active_mask=comb_mask_dev,
                u_prev_steps=torch.stack(all_micro_uprev, dim=0),
                u_macro_steps=torch.stack(all_micro_umacro, dim=0),
                mu_u_steps=torch.stack(all_micro_mu, dim=0),
                sigma_128_steps=torch.stack(all_micro_sig, dim=0),
                step_idx=comb_t_dev,
                batch_idx=comb_b_dev,
                step_counts=comb_counts,
                return_metrics=False,
            )
        else:
            loss_micro_flow = zero

        loss_think_nce = torch.stack(th_nce_losses).mean() if th_nce_losses else zero
        loss_micro_nce = torch.stack(micro_nce_losses).mean() if micro_nce_losses else zero

        if t_think > 0:
            ts_h_th = torch.stack(th_stop_h_list, dim=0)[th_t_dev, th_b_dev]
            ts_r_th = torch.stack(th_stop_r_list, dim=0)[th_t_dev, th_b_dev]
            ts_u_th = torch.stack(th_stop_u_list, dim=0)[th_t_dev, th_b_dev]
            ts_up_th = torch.stack(th_stop_uprev_list, dim=0)[th_t_dev, th_b_dev]
            ts_idx_th = torch.stack(th_stop_tidx_list, dim=0)[th_t_dev, th_b_dev]
            ts_tgt_th = torch.stack(th_stop_tgt_list, dim=0)[th_t_dev, th_b_dev]
            ts_ctx_th = u_ctx[th_b_dev]
            th_stop_logits = self.predict_think_stop_logit(
                ts_h_th, ts_r_th, ts_u_th, ts_ctx_th, ts_up_th, ts_idx_th
            )
            loss_think_stop = _balanced_bce_with_logits(th_stop_logits, ts_tgt_th)
        else:
            loss_think_stop = zero

        if t_macro > 0:
            loss_macro_flow, _ = self.macro_flow_head.compute_loss_batched(
                z1_wht_steps=torch.stack(macro_z1_steps, dim=0),
                cond_steps=torch.stack(macro_cond_steps, dim=0),
                whitener=self.whitener,
                active_mask=macro_mask_dev,
                u_prev_steps=torch.stack(macro_uprev_steps, dim=0),
                u_macro_steps=torch.stack(macro_umacro_steps, dim=0),
                mu_u_steps=torch.stack(macro_mu_steps, dim=0),
                sigma_128_steps=torch.stack(macro_sig_steps, dim=0),
                step_idx=macro_t_dev,
                batch_idx=macro_b_dev,
                step_counts=macro_active_counts,
                return_metrics=False,
            )
            s_active_dev = torch.tensor(s_active_steps, device=device, dtype=torch.long)
            ts_h_all = torch.stack(ts_h_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_um_all = torch.stack(ts_um_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_uprev_all = torch.stack(ts_uprev_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_ctx_all = u_ctx[macro_b_dev]
            ts_sidx_all = s_active_dev[macro_t_dev]
            ts_all_targets = torch.stack(ts_target_steps, dim=0)[macro_t_dev, macro_b_dev]
            ts_all_logits = self.predict_turn_stop_logit(
                ts_h_all, ts_um_all, ts_ctx_all, ts_uprev_all, ts_sidx_all
            )
            loss_turn_stop = _balanced_bce_with_logits(ts_all_logits, ts_all_targets)
        else:
            loss_macro_flow = zero
            loss_turn_stop = zero

        loss_macro_nce = torch.stack(macro_nce_losses).mean() if macro_nce_losses else zero

        if t_micro > 0:
            bs_h_all = torch.stack(bs_hmicro_steps, dim=0)[micro_t_dev, micro_b_dev]
            bs_fuel_all = torch.stack(bs_fuel_steps, dim=0)[micro_t_dev, micro_b_dev]
            bs_tgts_all = torch.stack(bs_target_steps, dim=0)[micro_t_dev, micro_b_dev]
            bs_logits_all = self.predict_beat_stop_logit(bs_h_all, bs_fuel_all)
            loss_beat_stop = _balanced_bce_with_logits(bs_logits_all, bs_tgts_all)
        else:
            loss_beat_stop = zero

        if use_selector and knowledge_pool is not None and t_micro > 0:
            loss_selector = self.knowledge_selector.compute_alignment_loss_batched(
                z_macro_wht_steps=torch.stack(sel_zm_steps, dim=0),
                z_chunk_wht_steps=torch.stack(sel_zc_steps, dim=0),
                pool=knowledge_pool,
                target_ids_steps=torch.stack(sel_tids_steps, dim=0),
                target_valid_mask_steps=torch.stack(sel_tmask_steps, dim=0),
                active_mask=micro_mask_dev,
                vocab_size=vocab_size,
                step_idx=micro_t_dev,
                batch_idx=micro_b_dev,
            )
        else:
            loss_selector = zero

        loss_ptr = torch.stack(ptr_ce_losses).mean() if ptr_ce_losses else zero
        loss_ptr_gate = torch.stack(ptr_gate_losses).mean() if ptr_gate_losses else zero
        loss_ptr_blend = torch.stack(ptr_blend_losses).mean() if ptr_blend_losses else zero
        ptr_pi_mean = torch.stack(ptr_pi_means).mean() if ptr_pi_means else zero
        ptr_pi_macro_mean = torch.stack(ptr_pi_macro_means).mean() if ptr_pi_macro_means else zero
        ptr_pi_micro_mean = torch.stack(ptr_pi_micro_means).mean() if ptr_pi_micro_means else zero
        loss_soft_gs = torch.stack(soft_gs_losses).mean() if soft_gs_losses else zero
        soft_gs_alpha_val = self.current_soft_gs_alpha()

        total = (
            1.0 * loss_micro_flow
            + 0.35 * loss_micro_nce
            + 0.35 * loss_think_nce
            + 0.75 * loss_macro_flow
            + 0.25 * loss_macro_nce
            + 0.55 * loss_need_think
            + 0.55 * loss_think_stop
            + 0.60 * loss_beat_stop
            + 0.50 * loss_turn_stop
            + self.selector_loss_weight * loss_selector
            + 0.60 * loss_ptr
            + 0.50 * loss_ptr_gate
            + 0.40 * loss_ptr_blend
            + (self.soft_gs_loss_weight * loss_soft_gs if self.use_soft_gs else zero)
        )
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_micro_flow": float(loss_micro_flow.detach().item()),
            "loss_micro_nce": float(loss_micro_nce.detach().item()),
            "loss_think_nce": float(loss_think_nce.detach().item()),
            "loss_macro_flow": float(loss_macro_flow.detach().item()),
            "loss_need_think": float(loss_need_think.detach().item()),
            "loss_think_stop": float(loss_think_stop.detach().item()),
            "loss_beat_stop": float(loss_beat_stop.detach().item()),
            "loss_turn_stop": float(loss_turn_stop.detach().item()),
            "loss_selector": float(loss_selector.detach().item()),
            "loss_ptr": float(loss_ptr.detach().item()),
            "loss_ptr_gate": float(loss_ptr_gate.detach().item()),
            "loss_ptr_blend": float(loss_ptr_blend.detach().item()),
            "ptr_pi_mean": float(ptr_pi_mean.detach().item()),
            "ptr_pi_macro_mean": float(ptr_pi_macro_mean.detach().item()),
            "ptr_pi_micro_mean": float(ptr_pi_micro_mean.detach().item()),
            "loss_soft_gs": float(loss_soft_gs.detach().item()),
            "soft_gs_alpha": float(soft_gs_alpha_val.detach().item()),
        }

    @torch.no_grad()
    def _encode_prompt_beats_for_rollout(
        self,
        prompt_texts: Sequence[str],
        encoder: Any,
        tokenizer: Any,
        device: torch.device,
        prompt_beat_texts: Optional[Sequence[Sequence[str]]] = None,
        prompt_beat_roles: Optional[Sequence[Sequence[int]]] = None,
        max_ctx_len: int = 96,
        max_beat_tokens: int = 16,
        return_micro: bool = False,
        use_bilingual_chunker: Optional[bool] = None,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ]:
        bsz = len(prompt_texts)
        pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        unk_id = int(getattr(tokenizer, "unk_token_id", 0))

        # Encode pooled prompt ctx_z_raw
        ctx_id_seqs: List[List[int]] = []
        for txt in prompt_texts:
            ids = tokenizer.encode(txt or "", add_special_tokens=False)[-max_ctx_len:]
            ctx_id_seqs.append(ids if ids else [unk_id])
        c_max = max(max((len(s) for s in ctx_id_seqs), default=1), 1)
        ctx_ids = torch.full((bsz, c_max), pad_id, device=device, dtype=torch.long)
        for i, seq in enumerate(ctx_id_seqs):
            ctx_ids[i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
        ctx_z_raw = encoder.encode_dual(
            ctx_ids, attention_mask=(ctx_ids != pad_id).float(), return_hidden=False
        )["z_god"].float()

        # Prepare ordered prompt clause-level beats & roles (and optional micro-beats)
        use_bi = (
            self.use_bilingual_chunker
            if use_bilingual_chunker is None
            else bool(use_bilingual_chunker)
        )
        beat_id_lists: List[List[List[int]]] = []
        role_lists: List[List[int]] = []
        micro_id_lists: List[List[List[int]]] = []
        micro_role_lists: List[List[int]] = []
        max_mp = 1
        max_mp_micro = 1
        clause_floor = 40 if use_bi else 28
        eff_max_beat_tokens = (
            max(int(max_beat_tokens), clause_floor)
            if self.uses_clause_intact_pool
            else int(max_beat_tokens)
        )
        mic_tok_cap = int(self.max_en_chunk_tokens) if use_bi else 12
        for b in range(bsz):
            if prompt_beat_texts is not None and b < len(prompt_beat_texts) and prompt_beat_texts[b]:
                b_txts = [str(t) for t in prompt_beat_texts[b] if str(t)]
                if prompt_beat_roles is not None and b < len(prompt_beat_roles):
                    r_vals = [int(r) for r in prompt_beat_roles[b][: len(b_txts)]]
                    while len(r_vals) < len(b_txts):
                        r_vals.append(1 if len(r_vals) == len(b_txts) - 1 else 0)
                else:
                    r_vals = [1 if i == len(b_txts) - 1 else 0 for i in range(len(b_txts))]
            else:
                if self.uses_clause_intact_pool:
                    b_txts = _split_text_intact_clauses(
                        prompt_texts[b] or " ",
                        tokenizer,
                        max_span_tokens=eff_max_beat_tokens,
                        use_bilingual_chunker=use_bi,
                    )
                else:
                    b_txts = _chunk_micro_text(
                        prompt_texts[b] or " ",
                        tokenizer,
                        target_zh=min(12, eff_max_beat_tokens),
                        max_zh=eff_max_beat_tokens,
                        use_bilingual=use_bi,
                        target_en=min(28, max(eff_max_beat_tokens, mic_tok_cap)),
                        max_en=max(eff_max_beat_tokens, mic_tok_cap),
                    )
                if not b_txts:
                    b_txts = [" "]
                r_vals = [1 if i == len(b_txts) - 1 else 0 for i in range(len(b_txts))]

            b_ids = []
            b_r_clean = []
            m_ids_b: List[List[int]] = []
            m_r_b: List[int] = []
            for txt_c, role_c in zip(b_txts, r_vals):
                ids = tokenizer.encode(txt_c, add_special_tokens=False)[:eff_max_beat_tokens]
                b_ids.append(ids if ids else [unk_id])
                b_r_clean.append(int(role_c))
                if return_micro:
                    sub_cks = _chunk_micro_text(
                        txt_c,
                        tokenizer,
                        target_zh=10,
                        max_zh=12,
                        use_bilingual=use_bi,
                        target_en=min(28, mic_tok_cap),
                        max_en=mic_tok_cap,
                    )
                    if not sub_cks:
                        sub_cks = [txt_c[:mic_tok_cap] or " "]
                    for ck in sub_cks:
                        ck_ids = tokenizer.encode(ck, add_special_tokens=False)[:mic_tok_cap]
                        m_ids_b.append(ck_ids if ck_ids else [unk_id])
                        m_r_b.append(int(role_c))
            beat_id_lists.append(b_ids)
            role_lists.append(b_r_clean)
            max_mp = max(max_mp, len(b_ids))
            if return_micro:
                if not m_ids_b:
                    m_ids_b = [[unk_id]]
                    m_r_b = [0]
                micro_id_lists.append(m_ids_b)
                micro_role_lists.append(m_r_b)
                max_mp_micro = max(max_mp_micro, len(m_ids_b))

        def _batch_encode_grid(
            id_lists: List[List[List[int]]],
            r_lists: List[List[int]],
            max_slots: int,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z_grid = torch.zeros((bsz, max_slots, self.d_z), device=device, dtype=torch.float32)
            r_grid = torch.zeros((bsz, max_slots), device=device, dtype=torch.long)
            m_grid = torch.zeros((bsz, max_slots), device=device, dtype=torch.bool)
            f_coords: List[Tuple[int, int]] = []
            f_seqs: List[List[int]] = []
            max_l = 1
            for b_i, (seqs_b, roles_b) in enumerate(zip(id_lists, r_lists)):
                for m_i, (seq, rl) in enumerate(zip(seqs_b, roles_b)):
                    r_grid[b_i, m_i] = int(rl)
                    m_grid[b_i, m_i] = True
                    f_coords.append((b_i, m_i))
                    f_seqs.append(seq)
                    max_l = max(max_l, len(seq))
            if f_seqs:
                f_ids = torch.full((len(f_seqs), max_l), pad_id, device=device, dtype=torch.long)
                f_m = torch.zeros((len(f_seqs), max_l), device=device, dtype=torch.float32)
                for idx, seq in enumerate(f_seqs):
                    f_ids[idx, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
                    f_m[idx, : len(seq)] = 1.0
                for st in range(0, len(f_seqs), 128):
                    ed = min(st + 128, len(f_seqs))
                    z_out = encoder.encode_dual(
                        f_ids[st:ed], attention_mask=f_m[st:ed], return_hidden=False
                    )["z_god"].float()
                    for local_i, (b_i, m_i) in enumerate(f_coords[st:ed]):
                        z_grid[b_i, m_i] = z_out[local_i]
            return z_grid, r_grid, m_grid

        p_z_raw, p_role, p_mask = _batch_encode_grid(beat_id_lists, role_lists, max_mp)
        if return_micro:
            p_mic_z_raw, p_mic_role, p_mic_mask = _batch_encode_grid(
                micro_id_lists, micro_role_lists, max_mp_micro
            )
            return p_z_raw, p_role, p_mask, ctx_z_raw, p_mic_z_raw, p_mic_role, p_mic_mask
        return p_z_raw, p_role, p_mask, ctx_z_raw

    @torch.no_grad()
    def rollout_latent_answer(
        self,
        prompt_beat_z_raw: torch.Tensor,
        prompt_beat_role: torch.Tensor,
        prompt_beat_mask: torch.Tensor,
        ctx_z_raw: Optional[torch.Tensor] = None,
        knowledge_pool: Optional[FrozenKnowledgePool] = None,
        force_zero_think: bool = False,
        need_think_threshold: float = 0.50,
        think_stop_threshold: float = 0.50,
        max_think_beats: int = 6,
        max_ans_beats: int = 4,
        max_ans_sentences: int = 1,
        beat_stop_threshold: float = 0.50,
        turn_stop_threshold: float = 0.50,
        flow_steps: int = 8,
        deterministic: bool = True,
        seed: int = 42,
        prompt_micro_z_raw: Optional[torch.Tensor] = None,
        prompt_micro_role: Optional[torch.Tensor] = None,
        prompt_micro_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Fast latent-only `<think>` -> `<answer>` rollout for Gate 1/2/3 R@1 & routing eval."""
        was_training = self.training
        self.eval()

        device = prompt_beat_z_raw.device
        bsz = prompt_beat_z_raw.size(0)
        prefill = self._encode_prompt_and_prefill(
            prompt_beat_z_raw=prompt_beat_z_raw,
            prompt_beat_role=prompt_beat_role,
            prompt_beat_mask=prompt_beat_mask,
            ctx_z_raw=ctx_z_raw,
            knowledge_pool=knowledge_pool,
        )
        h_ctx: torch.Tensor = prefill["h_ctx"]
        u_ctx: torch.Tensor = prefill["u_ctx"]
        h_prefill: torch.Tensor = prefill["h_prefill"]
        r_prefill: torch.Tensor = prefill["r_prefill"]
        prompt_u: torch.Tensor = prefill["prompt_u"]
        prompt_ctx_h: Optional[torch.Tensor] = prefill["prompt_ctx_h"]
        prompt_role: torch.Tensor = prefill["prompt_role"]
        prompt_mask: torch.Tensor = prefill["prompt_mask"]
        micro_states: List[torch.Tensor] = prefill["micro_states"]

        p_need_think = torch.sigmoid(
            self.predict_need_think_logit(h_prefill, r_prefill, u_ctx)
        )
        predicted_need_think = p_need_think >= float(need_think_threshold)
        think_active = (
            torch.zeros((bsz,), device=device, dtype=torch.bool)
            if force_zero_think
            else predicted_need_think.clone()
        )

        rb_gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
        if rb_gen is not None:
            rb_gen.manual_seed(int(seed))

        zeros_u = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
        hist_u_list: List[torch.Tensor] = [prompt_u]
        hist_role_list: List[torch.Tensor] = [prompt_role]
        hist_mask_list: List[torch.Tensor] = [prompt_mask]

        u_query = self._compute_prompt_query_anchor(prompt_u, prompt_role, prompt_mask, u_ctx)
        query_excl_mask = self._build_query_exclusion_mask(prompt_role, prompt_mask)
        p_mic_z_raw, p_mic_u, p_mic_role, p_mic_mask = self._prepare_prompt_micro_pool(
            prompt_micro_z_raw=prompt_micro_z_raw,
            prompt_micro_role=prompt_micro_role,
            prompt_micro_mask=prompt_micro_mask,
            prompt_beat_z_raw=prompt_beat_z_raw,
            prompt_u=prompt_u,
            prompt_role=prompt_role,
            prompt_mask=prompt_mask,
        )
        mic_query_excl_mask = self._build_query_exclusion_mask(p_mic_role, p_mic_mask)

        actual_think_beats = torch.zeros((bsz,), device=device, dtype=torch.long)
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        u_prev_think_anchor = zeros_u.clone()
        u_last_copied_think = zeros_u.clone()
        has_copied_think = torch.zeros((bsz,), device=device, dtype=torch.bool)
        r_prev_prompt = r_prefill.clone()
        think_visited = query_excl_mask.clone()
        think_ptr_top1_trace: List[torch.Tensor] = []
        macro_ptr_pi = torch.zeros((bsz,), device=device, dtype=torch.float32)
        micro_ptr_pi_list: List[torch.Tensor] = []

        for t_th in range(int(max_think_beats)):
            if not bool(think_active.any()):
                break
            act_t = think_active.clone()
            hist_u_cat = torch.cat(hist_u_list, dim=1) if self.uses_hybrid_retrieval else None
            hist_r_cat = torch.cat(hist_role_list, dim=1) if self.uses_hybrid_retrieval else None
            hist_m_cat = torch.cat(hist_mask_list, dim=1) if self.uses_hybrid_retrieval else None

            h_micro_t, micro_cond_t, r_prompt_t, next_micro_states = self.step_micro(
                phase_id=0,
                h_ctx=h_ctx,
                h_macro=zeros_h,
                u_macro=zeros_u,
                u_prev_beat=u_prev_think,
                beat_idx=torch.full((bsz,), t_th, device=device, dtype=torch.long),
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                hist_u=hist_u_cat,
                hist_role=hist_r_cat,
                hist_mask=hist_m_cat,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = self._masked_state_select(act_t, next_micro_states, micro_states)
            r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_prompt_t, r_prev_prompt)

            th_out = self.micro_flow_head.sample(
                micro_cond_t,
                self.whitener,
                u_prev=(u_prev_think if t_th > 0 else None),
                u_macro=None,
                steps=flow_steps,
                deterministic=deterministic,
                generator=rb_gen,
            )
            if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                u_anc_th = u_query if t_th == 0 else u_prev_think_anchor
                ptr_th = self.prompt_pointer_head(
                    q_state=h_micro_t,
                    r_prompt=r_prompt_t,
                    u_gen_prior=th_out["u_pred"],
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    visited_mask=think_visited,
                    level_id=0,
                    u_anchor=u_anc_th,
                )
                u_fb_th, _, _, _ = self._apply_pointer_fusion_inference(
                    ptr_th, th_out["u_pred"], prompt_beat_z_raw=prompt_beat_z_raw
                )
                think_ptr_top1_trace.append(ptr_th["top1_idx"].detach())
                is_copied_th = act_t & ptr_th["has_any_eff"] & (ptr_th["pi"] >= 0.50)
                u_last_copied_think = torch.where(
                    is_copied_th.unsqueeze(-1), ptr_th["u_copy_unit"], u_last_copied_think
                )
                has_copied_think = has_copied_think | is_copied_th
                u_hop_anc = torch.where(
                    is_copied_th.unsqueeze(-1),
                    ptr_th["u_copy_unit"],
                    torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_fb_th),
                )
                u_prev_think_anchor = torch.where(act_t.unsqueeze(-1), u_hop_anc, u_prev_think_anchor)
                if prompt_u.size(1) > 0:
                    upd_vis = act_t & ptr_th["has_any_eff"]
                    new_vis = torch.zeros_like(think_visited)
                    new_vis.scatter_(
                        1,
                        ptr_th["top1_idx"].unsqueeze(1).clamp(0, prompt_u.size(1) - 1),
                        upd_vis.unsqueeze(1),
                    )
                    think_visited = think_visited | new_vis
            else:
                u_fb_th = th_out["u_pred"]
            th_stop_prob = torch.sigmoid(
                self.predict_think_stop_logit(
                    h_micro_t, r_prompt_t, u_fb_th, u_ctx, u_prev_think, t_th
                )
            )
            hist_u_list.append(u_fb_th.unsqueeze(1))
            hist_role_list.append(torch.full((bsz, 1), 2, device=device, dtype=torch.long))
            hist_mask_list.append(act_t.unsqueeze(1))

            actual_think_beats = actual_think_beats + act_t.long()
            u_prev_think = torch.where(act_t.unsqueeze(-1), u_fb_th, u_prev_think)
            u_last_think = torch.where(act_t.unsqueeze(-1), u_fb_th, u_last_think)
            think_active = act_t & (th_stop_prob < float(think_stop_threshold))

        # Answer Sentences 0..max_ans_sentences-1 macro compass + micro beats
        n_ans_sents = max(1, int(max_ans_sentences))
        macro_states = self.macro_stream.init_state(bsz, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = (
            torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_last_think)
            if self.uses_latent_pointer
            else u_last_think.clone()
        )
        soft_deflator: Optional[SoftTurnSpokenSubspaceDeflatorV6] = (
            SoftTurnSpokenSubspaceDeflatorV6(bsz, self.d_z, r_max=16, device=device)
            if self.use_soft_gs
            else None
        )

        ans_beat_u_list: List[torch.Tensor] = []
        ans_beat_raw_list: List[torch.Tensor] = []
        ans_beat_valid_list: List[torch.Tensor] = []
        ans_macros_u_list: List[torch.Tensor] = []
        u_macro_0 = zeros_u.clone()
        z_macro_raw_0 = zeros_u.clone()
        u_prev_ans = zeros_u.clone()
        sent_alive = torch.ones((bsz,), device=device, dtype=torch.bool)

        for s in range(n_ans_sents):
            if not bool(sent_alive.any()):
                break
            r_macro_ctx = r_prev_prompt if self.uses_r_prev_feedback else r_prefill
            h_macro_s, macro_cond_s, next_macro_states = self.step_macro(
                h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, s, macro_states
            )
            macro_states = self._masked_state_select(sent_alive, next_macro_states, macro_states)
            m_out = self.macro_flow_head.sample(
                macro_cond_s,
                self.whitener,
                u_prev=(u_prev_macro if s > 0 else None),
                u_macro=u_ctx,
                steps=flow_steps,
                deterministic=deterministic,
                generator=rb_gen,
            )
            u_gen_mac = m_out["u_pred"]
            if soft_deflator is not None and s >= 1:
                u_gen_mac, _ = soft_deflator.soft_deflate(
                    u_gen_mac, alpha=self.current_soft_gs_alpha()
                )
            if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                u_anc_mac = (
                    torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_query)
                    if s == 0
                    else u_prev_macro
                )
                ptr_mac = self.prompt_pointer_head(
                    q_state=h_macro_s,
                    r_prompt=r_macro_ctx,
                    u_gen_prior=u_gen_mac,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    visited_mask=query_excl_mask,
                    level_id=2,
                    u_anchor=u_anc_mac,
                )
                u_macro_s, z_macro_raw_s, _, _ = self._apply_pointer_fusion_inference(
                    ptr_mac, u_gen_mac, prompt_beat_z_raw=prompt_beat_z_raw
                )
                if s == 0:
                    macro_ptr_pi = ptr_mac["pi"].detach()
            else:
                u_macro_s = u_gen_mac
                if soft_deflator is not None and s >= 1:
                    z_macro_raw_s, _ = self.whitener.to_left_brain_pair(
                        self.whitener.unit_to_wht_shell(u_macro_s)
                    )
                else:
                    z_macro_raw_s = m_out["z_raw_sphere"]

            if s == 0:
                u_macro_0 = u_macro_s
                z_macro_raw_0 = z_macro_raw_s
            ans_macros_u_list.append(u_macro_s)

            ans_active = sent_alive.clone()
            u_cum_sum = zeros_u.clone()
            ans_micro_visited = mic_query_excl_mask.clone()

            for k in range(int(max_ans_beats)):
                if not bool(ans_active.any()):
                    break
                act_k = ans_active.clone()
                hist_u_cat = torch.cat(hist_u_list, dim=1) if self.uses_hybrid_retrieval else None
                hist_r_cat = torch.cat(hist_role_list, dim=1) if self.uses_hybrid_retrieval else None
                hist_m_cat = torch.cat(hist_mask_list, dim=1) if self.uses_hybrid_retrieval else None

                h_micro_k, micro_cond_k, r_prompt_k, next_micro_states = self.step_micro(
                    phase_id=1,
                    h_ctx=h_ctx,
                    h_macro=h_macro_s,
                    u_macro=u_macro_s,
                    u_prev_beat=u_prev_ans,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    hist_u=hist_u_cat,
                    hist_role=hist_r_cat,
                    hist_mask=hist_m_cat,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = self._masked_state_select(act_k, next_micro_states, micro_states)
                r_prev_prompt = torch.where(act_k.unsqueeze(-1), r_prompt_k, r_prev_prompt)

                b_out = self.micro_flow_head.sample(
                    micro_cond_k,
                    self.whitener,
                    u_prev=(u_prev_ans if (s > 0 or k > 0) else None),
                    u_macro=u_macro_s,
                    steps=flow_steps,
                    deterministic=deterministic,
                    generator=rb_gen,
                )
                if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                    ptr_mic = self.prompt_pointer_head(
                        q_state=h_micro_k,
                        r_prompt=r_prompt_k,
                        u_gen_prior=b_out["u_pred"],
                        prompt_u=p_mic_u,
                        prompt_role=p_mic_role,
                        prompt_mask=p_mic_mask,
                        visited_mask=ans_micro_visited,
                        level_id=1,
                        u_anchor=u_macro_s,
                    )
                    u_b_k, z_b_raw_k, _, _ = self._apply_pointer_fusion_inference(
                        ptr_mic, b_out["u_pred"], prompt_beat_z_raw=p_mic_z_raw
                    )
                    micro_ptr_pi_list.append(ptr_mic["pi"].detach())
                    if p_mic_u.size(1) > 0:
                        upd_m_vis = act_k & ptr_mic["has_any_eff"] & (ptr_mic["pi"] >= 0.5)
                        new_m_vis = torch.zeros_like(ans_micro_visited)
                        new_m_vis.scatter_(
                            1,
                            ptr_mic["top1_idx"].unsqueeze(1).clamp(0, p_mic_u.size(1) - 1),
                            upd_m_vis.unsqueeze(1),
                        )
                        ans_micro_visited = ans_micro_visited | new_m_vis
                else:
                    u_b_k = b_out["u_pred"]
                    z_b_raw_k = b_out["z_raw_sphere"]
                ans_beat_u_list.append(u_b_k)
                ans_beat_raw_list.append(z_b_raw_k)
                ans_beat_valid_list.append(act_k)

                u_prev_cum = u_cum_sum.clone()
                u_cum_sum = u_cum_sum + torch.where(act_k.unsqueeze(-1), u_b_k, zeros_u)
                fuel = self.compute_fuel_gauge_features(
                    u_curr=u_b_k,
                    u_cum_sum=u_cum_sum,
                    u_prev_cum_sum=u_prev_cum,
                    u_macro=u_macro_s,
                    u_prev=u_prev_ans,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                )
                bs_prob = torch.sigmoid(self.predict_beat_stop_logit(h_micro_k, fuel))

                hist_u_list.append(u_b_k.unsqueeze(1))
                hist_role_list.append(torch.full((bsz, 1), 3, device=device, dtype=torch.long))
                hist_mask_list.append(act_k.unsqueeze(1))

                u_prev_ans = torch.where(act_k.unsqueeze(-1), u_b_k, u_prev_ans)
                u_last_micro = torch.where(act_k.unsqueeze(-1), u_b_k, u_last_micro)
                ans_active = act_k & (bs_prob < float(beat_stop_threshold))

            if soft_deflator is not None:
                has_cum = u_cum_sum.norm(p=2, dim=-1, keepdim=True) > 1e-4
                u_sent_emit = torch.where(
                    has_cum,
                    F.normalize(u_cum_sum, p=2, dim=-1, eps=1e-6),
                    u_macro_s,
                )
                soft_deflator.push(u_sent_emit, active_mask=sent_alive)

            u_prev_macro = torch.where(sent_alive.unsqueeze(-1), u_macro_s, u_prev_macro)
            if s + 1 < n_ans_sents:
                ts_prob = torch.sigmoid(
                    self.predict_turn_stop_logit(h_macro_s, u_macro_s, u_ctx, u_prev_macro, s)
                )
                sent_alive = sent_alive & (ts_prob < float(turn_stop_threshold))

        if ans_beat_raw_list:
            beats_raw = torch.stack(ans_beat_raw_list, dim=1)  # (B, K_a, d_z)
            beats_u = torch.stack(ans_beat_u_list, dim=1)
            beats_m = torch.stack(ans_beat_valid_list, dim=1).float().unsqueeze(-1)
            u_beats_mean = F.normalize((beats_u * beats_m).sum(dim=1) / beats_m.sum(dim=1).clamp(min=1.0), p=2, dim=-1, eps=1e-6)
        else:
            beats_raw = z_macro_raw_0.unsqueeze(1)
            beats_u = u_macro_0.unsqueeze(1)
            u_beats_mean = u_macro_0

        if micro_ptr_pi_list:
            micro_ptr_pi_stack = torch.stack(micro_ptr_pi_list, dim=1)  # (B, K_a)
            beats_m_1d = torch.stack(ans_beat_valid_list, dim=1).float()
            micro_ptr_pi_mean = (micro_ptr_pi_stack * beats_m_1d).sum(dim=1) / beats_m_1d.sum(dim=1).clamp(min=1.0)
        else:
            micro_ptr_pi_mean = torch.zeros((bsz,), device=device, dtype=torch.float32)

        if was_training:
            self.train()

        return {
            "need_think_probs": p_need_think.detach(),
            "predicted_need_think": predicted_need_think.detach(),
            "actual_think_beats": actual_think_beats.detach(),
            "u_macro_0": u_macro_0.detach(),
            "z_macro_raw_0": z_macro_raw_0.detach(),
            "u_beats_mean": u_beats_mean.detach(),
            "ans_beats_raw": beats_raw.detach(),
            "ans_beats_u": beats_u.detach(),
            "macro_ptr_pi": macro_ptr_pi.detach(),
            "micro_ptr_pi_mean": micro_ptr_pi_mean.detach(),
            "think_ptr_top1_trace": think_ptr_top1_trace,
            "u_last_copied_think": u_last_copied_think.detach(),
            "has_copied_think": has_copied_think.detach(),
            "ans_macros_u": torch.stack(ans_macros_u_list, dim=1).detach()
            if ans_macros_u_list
            else u_macro_0.unsqueeze(1).detach(),
        }

    @torch.no_grad()
    def rollout_reasoning_closed_loop(
        self,
        prompt_texts: Sequence[str],
        left_brain_bundle: Dict[str, Any],
        encoder: Any,
        tokenizer: Any,
        external_knowledge_texts: Optional[Sequence[Sequence[str]]] = None,
        prompt_beat_texts: Optional[Sequence[Sequence[str]]] = None,
        prompt_beat_roles: Optional[Sequence[Sequence[int]]] = None,
        force_zero_think: bool = False,
        need_think_threshold: float = 0.50,
        think_stop_threshold: float = 0.50,
        max_think_beats: int = 6,
        max_ans_sentences: int = 3,
        max_ans_beats_per_sent: int = 6,
        max_ans_total_beats: int = 8,
        beat_stop_threshold: float = 0.50,
        turn_stop_threshold: float = 0.50,
        feedback_mode: str = "p1_reencode",
        decode_think_beats: bool = True,
        k_simplex_candidates: int = 2,
        num_rounds: int = 4,
        ode_steps_per_round: int = 6,
        flow_steps: int = 8,
        max_ctx_len: int = 96,
        max_active_len: int = 192,
        max_pool_span_tokens: Optional[int] = None,
        deterministic_right_brain: bool = False,
        seed: int = 42,
        whole_word_lock: Optional[bool] = None,
        en_lexicon_penalty_weight: Optional[float] = None,
        max_canvas_len: Optional[int] = None,
        canvas_margin: Optional[int] = None,
        coarse_proj_k: Optional[int] = None,
        coarse_pi_threshold: float = 0.5,
        pca_basis: Optional[Any] = None,
        v46_is_en: Optional[torch.Tensor] = None,
        v46_zh_k128_mode: Optional[str] = None,
        v46_prior_weight: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Adaptive `<think>` -> `<answer>` bicameral closed-loop rollout driving `SimplexFlowBrocaV43` / `CartridgeLeftBrainV46`."""
        if feedback_mode not in ("p1_reencode", "latent_direct"):
            raise ValueError(f"Unsupported feedback_mode={feedback_mode!r}")

        was_training = self.training
        self.eval()

        v46_model: Optional[Any] = left_brain_bundle.get("v46_model")
        broca: SimplexFlowBrocaV43 = (
            left_brain_bundle["broca"]
            if ("broca" in left_brain_bundle and left_brain_bundle["broca"] is not None)
            else v46_model.base
        )
        len_pred: Optional[AnchorV4ChunkLengthPredictor] = left_brain_bundle.get("length_predictor")
        lb_cfg: Dict[str, Any] = left_brain_bundle.get("config", {})
        warm_start_t = float(lb_cfg.get("warm_start_t", 0.35))
        eff_max_canvas_len = (
            int(lb_cfg.get("max_canvas_len", 16))
            if max_canvas_len is None
            else int(max_canvas_len)
        )
        eff_canvas_margin = (
            int(lb_cfg.get("canvas_margin", 4))
            if canvas_margin is None
            else int(canvas_margin)
        )
        eff_whole_word_lock = (
            bool(lb_cfg.get("whole_word_lock", False))
            if whole_word_lock is None
            else bool(whole_word_lock)
        )
        eff_en_lex_weight = (
            float(lb_cfg.get("en_lexicon_penalty_weight", 0.0))
            if en_lexicon_penalty_weight is None
            else float(en_lexicon_penalty_weight)
        )
        eff_pca_basis = pca_basis if pca_basis is not None else left_brain_bundle.get("pca")
        eff_v46_zh_k128_mode = str(
            left_brain_bundle.get("v46_zh_k128_mode", "exact")
            if v46_zh_k128_mode is None
            else v46_zh_k128_mode
        ).lower()
        if eff_v46_zh_k128_mode not in ("exact", "coarse"):
            raise ValueError(
                f"v46_zh_k128_mode must be 'exact' or 'coarse', got {eff_v46_zh_k128_mode!r}"
            )
        eff_v46_prior_weight = float(
            left_brain_bundle.get("v46_prior_weight", lb_cfg.get("v46_prior_weight", 0.1))
            if v46_prior_weight is None
            else v46_prior_weight
        )
        eff_v46_gate_threshold = float(
            left_brain_bundle.get("v46_gate_threshold", lb_cfg.get("v46_gate_threshold", 0.5))
        )
        eff_max_canvas_len_en = int(lb_cfg.get("max_canvas_len_en", 20))

        device = next(self.parameters()).device
        bsz = len(prompt_texts)
        pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        unk_id = int(getattr(tokenizer, "unk_token_id", 0))

        # 1. Encode prompt beats + build immutable turn-start FrozenKnowledgePool (#039)
        if self.uses_latent_pointer:
            (
                p_z_raw,
                p_role,
                p_mask,
                ctx_z_raw,
                p_mic_z_raw_enc,
                p_mic_role_enc,
                p_mic_mask_enc,
            ) = self._encode_prompt_beats_for_rollout(
                prompt_texts=prompt_texts,
                encoder=encoder,
                tokenizer=tokenizer,
                device=device,
                prompt_beat_texts=prompt_beat_texts,
                prompt_beat_roles=prompt_beat_roles,
                max_ctx_len=max_ctx_len,
                return_micro=True,
            )
        else:
            p_z_raw, p_role, p_mask, ctx_z_raw = self._encode_prompt_beats_for_rollout(
                prompt_texts=prompt_texts,
                encoder=encoder,
                tokenizer=tokenizer,
                device=device,
                prompt_beat_texts=prompt_beat_texts,
                prompt_beat_roles=prompt_beat_roles,
                max_ctx_len=max_ctx_len,
                return_micro=False,
            )
            p_mic_z_raw_enc = None
            p_mic_role_enc = None
            p_mic_mask_enc = None
        if self.uses_clause_intact_pool:
            default_span_toks = 40 if self.use_bilingual_chunker else 28
            eff_span_tokens = default_span_toks if max_pool_span_tokens is None else int(max_pool_span_tokens)
            frozen_pool = build_clause_intact_knowledge_pool(
                prompt_texts=prompt_texts,
                external_knowledge_texts=external_knowledge_texts,
                encoder=encoder,
                tokenizer=tokenizer,
                whitener=self.whitener,
                device=device,
                max_span_tokens=eff_span_tokens,
                pad_token_id=pad_id,
                source_tag="turn_start_frozen",
                use_bilingual_chunker=self.use_bilingual_chunker,
            )
        else:
            eff_span_tokens = 16 if max_pool_span_tokens is None else int(max_pool_span_tokens)
            frozen_pool = FrozenKnowledgePool.build_from_turn_inputs(
                prompt_texts=prompt_texts,
                external_knowledge_texts=external_knowledge_texts,
                encoder=encoder,
                tokenizer=tokenizer,
                whitener=self.whitener,
                device=device,
                max_span_tokens=eff_span_tokens,
                pad_token_id=pad_id,
                source_tag="turn_start_frozen",
            )
        prefill = self._encode_prompt_and_prefill(
            prompt_beat_z_raw=p_z_raw,
            prompt_beat_role=p_role,
            prompt_beat_mask=p_mask,
            ctx_z_raw=ctx_z_raw,
            knowledge_pool=frozen_pool,
        )
        h_ctx: torch.Tensor = prefill["h_ctx"]
        u_ctx: torch.Tensor = prefill["u_ctx"]
        h_prefill: torch.Tensor = prefill["h_prefill"]
        r_prefill: torch.Tensor = prefill["r_prefill"]
        prompt_u: torch.Tensor = prefill["prompt_u"]
        prompt_ctx_h: Optional[torch.Tensor] = prefill["prompt_ctx_h"]
        prompt_role: torch.Tensor = prefill["prompt_role"]
        prompt_mask: torch.Tensor = prefill["prompt_mask"]
        micro_states: List[torch.Tensor] = prefill["micro_states"]

        p_need_think = torch.sigmoid(
            self.predict_need_think_logit(h_prefill, r_prefill, u_ctx)
        )
        predicted_need_think: List[bool] = [
            bool(float(p_need_think[b].item()) >= float(need_think_threshold))
            for b in range(bsz)
        ]
        do_think: List[bool] = (
            [False for _ in range(bsz)] if force_zero_think else list(predicted_need_think)
        )

        rb_gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
        if rb_gen is not None:
            rb_gen.manual_seed(int(seed))

        zeros_u = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)

        hist_u_list: List[torch.Tensor] = [prompt_u]
        hist_role_list: List[torch.Tensor] = [prompt_role]
        hist_mask_list: List[torch.Tensor] = [prompt_mask]

        sel_top_m = 8 if self.is_r2 else 6
        sel_min_prob = 0.02 if self.is_r2 else 0.04

        def _decode_micro_batch(
            z_chunk_raw: torch.Tensor,
            z_chunk_wht: torch.Tensor,
            z_macro_sel: torch.Tensor,
            z_macro_broca: Optional[torch.Tensor],
            has_macro_flag: float,
            broca_b_idx: torch.Tensor,
            pfx_texts: Sequence[str],
            step_seed: int,
            h_micro_sel: Optional[torch.Tensor] = None,
            r_prompt_sel: Optional[torch.Tensor] = None,
            ptr_u_copy: Optional[torch.Tensor] = None,
            ptr_pi: Optional[torch.Tensor] = None,
            is_coarse_beat: Optional[torch.Tensor] = None,
        ) -> Tuple[List[str], torch.Tensor, torch.Tensor, Dict[str, Any]]:
            z_macro_sel_eff, z_chunk_sel_eff = self._apply_selector_query_adapter(
                z_macro_sel, z_chunk_wht, h_micro=h_micro_sel, r_prompt=r_prompt_sel
            )
            if self.uses_latent_pointer and ptr_u_copy is not None and ptr_pi is not None:
                a_tokens, a_ids, a_mask, sel_info = self._select_and_pack_with_pointer(
                    z_macro_sel_eff=z_macro_sel_eff,
                    z_chunk_sel_eff=z_chunk_sel_eff,
                    frozen_pool=frozen_pool,
                    ptr_u_copy=ptr_u_copy,
                    ptr_pi=ptr_pi,
                    max_active_len=max_active_len,
                    pad_token_id=pad_id,
                    narrow_top_m=2,
                    fallback_top_m=6,
                    fallback_min_prob=0.02,
                    min_floor_spans=self.a_ids_min_floor_spans,
                )
            else:
                a_tokens, a_ids, a_mask, sel_info = self.knowledge_selector.select_and_pack(
                    z_macro_sel_eff,
                    z_chunk_sel_eff,
                    frozen_pool,
                    max_active_len=max_active_len,
                    top_m_spans=sel_top_m,
                    min_span_prob=sel_min_prob,
                    pad_token_id=pad_id,
                )
            pfx_seqs: List[List[int]] = []
            for txt in pfx_texts:
                p_ids = tokenizer.encode(txt or "", add_special_tokens=False)[-max_ctx_len:]
                pfx_seqs.append(p_ids if p_ids else [unk_id])
            p_len_max = max(max((len(s) for s in pfx_seqs), default=1), 1)
            pfx_ids = torch.full((bsz, p_len_max), pad_id, device=device, dtype=torch.long)
            for b_i, seq in enumerate(pfx_seqs):
                pfx_ids[b_i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            pfx_mask = pfx_ids != pad_id
            ctx_tokens = encoder.encode_tokens(pfx_ids, attention_mask=pfx_mask.float()).float()
            has_macro_t = torch.full((bsz,), float(has_macro_flag), device=device, dtype=torch.float32)
            if v46_model is not None:
                coarse_b = (
                    torch.zeros((bsz,), device=device, dtype=torch.bool)
                    if is_coarse_beat is None
                    else is_coarse_beat.to(device=device, dtype=torch.bool)
                )
                # #128/#130 empirical routing: EN coarse beats always use k_mode=1; ZH coarse beats
                # at k>=128 default to zh_exact (pure #098) unless v46_zh_k128_mode=="coarse",
                # while k<128 (e.g. k=64) uses zh_coarse (coarse_lora).
                zh_k128_force_exact = (
                    eff_v46_zh_k128_mode == "exact"
                    and (coarse_proj_k is None or int(coarse_proj_k) >= 128)
                )
                if zh_k128_force_exact and bool(coarse_b.any()):
                    if v46_is_en is not None:
                        routed_en = v46_is_en.to(device=device, dtype=torch.bool)
                    elif getattr(v46_model, "en_available", False):
                        routed_en = v46_model.gate.route(
                            z_chunk_wht, z_macro_broca, threshold=eff_v46_gate_threshold
                        ).to(device=device, dtype=torch.bool)
                    else:
                        routed_en = torch.zeros((bsz,), device=device, dtype=torch.bool)
                    k_mode_t = (coarse_b & routed_en).long()
                else:
                    k_mode_t = coarse_b.long()

                dec_out = v46_model.sample_beats(
                    z_chunk_raw=z_chunk_raw,
                    z_chunk_wht=z_chunk_wht,
                    encoder=encoder,
                    k_mode=k_mode_t,
                    is_en=(
                        None
                        if v46_is_en is None
                        else v46_is_en.to(device=device, dtype=torch.bool)
                    ),
                    z_macro_wht=z_macro_broca,
                    has_macro=has_macro_t,
                    beat_idx=broca_b_idx,
                    ctx_tokens=ctx_tokens,
                    ctx_mask=pfx_mask,
                    a_tokens=a_tokens,
                    a_ids=a_ids,
                    a_mask=a_mask,
                    k_candidates=max(1, int(k_simplex_candidates)),
                    num_rounds=num_rounds,
                    ode_steps_per_round=ode_steps_per_round,
                    warm_start_t=warm_start_t,
                    revision_enabled=True,
                    use_utf8_viterbi=True,
                    canvas_margin=eff_canvas_margin,
                    max_canvas_len_zh=eff_max_canvas_len,
                    max_canvas_len_en=eff_max_canvas_len_en,
                    seed=int(step_seed),
                    prior_weight=eff_v46_prior_weight,
                    gate_threshold=eff_v46_gate_threshold,
                )
                dec_texts = list(dec_out["gen_text"])
            else:
                dec_out = sample_simplex_best_of_k_p1(
                    model=broca,
                    length_predictor=len_pred,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    z_chunk_raw=z_chunk_raw,
                    z_chunk_wht=z_chunk_wht,
                    z_macro_wht=z_macro_broca,
                    has_macro=has_macro_t,
                    beat_idx=broca_b_idx,
                    ctx_tokens=ctx_tokens,
                    ctx_mask=pfx_mask,
                    a_tokens=a_tokens,
                    a_ids=a_ids,
                    a_mask=a_mask,
                    k_candidates=max(1, int(k_simplex_candidates)),
                    num_rounds=num_rounds,
                    ode_steps_per_round=ode_steps_per_round,
                    warm_start_t=warm_start_t,
                    revision_enabled=True,
                    use_utf8_viterbi=True,
                    canvas_margin=eff_canvas_margin,
                    max_canvas_len=eff_max_canvas_len,
                    pad_token_id=pad_id,
                    seed=int(step_seed),
                    whole_word_lock=eff_whole_word_lock,
                    en_lexicon_penalty_weight=eff_en_lex_weight,
                    context_allowlist_texts=prompt_texts,
                )
                dec_texts = list(dec_out["gen_texts"])
            gen_ids = dec_out["gen_ids"]
            gen_lens = dec_out["gen_lens"]
            gen_mask = (
                torch.arange(gen_ids.size(1), device=device).unsqueeze(0) < gen_lens.unsqueeze(1)
            ).float()
            z_rt_raw = encoder.encode_dual(
                gen_ids, attention_mask=gen_mask, return_hidden=False
            )["z_god"].float()
            u_rt = self.whitener.whiten_unit(z_rt_raw)
            rt_cos = F.cosine_similarity(z_rt_raw, z_chunk_raw, dim=-1, eps=1e-6)
            sel_diag: Dict[str, Any] = {
                "span_probs": sel_info["span_probs"].detach().cpu(),
                "sink_prob": sel_info["sink_prob"].detach().cpu(),
                "active_token_lens": list(sel_info["active_token_lens"]),
                "active_ids": [a_ids[b_i][a_mask[b_i]].detach().cpu() for b_i in range(bsz)],
            }
            if v46_model is not None:
                if "route" in dec_out:
                    sel_diag["v46_route"] = list(dec_out["route"])
                if "mode" in dec_out:
                    sel_diag["v46_mode"] = list(dec_out["mode"])
            return dec_texts, u_rt, rt_cos, sel_diag

        # 2. Adaptive <think> Phase
        u_query = self._compute_prompt_query_anchor(prompt_u, prompt_role, prompt_mask, u_ctx)
        query_excl_mask = self._build_query_exclusion_mask(prompt_role, prompt_mask)
        p_mic_z_raw, p_mic_u, p_mic_role, p_mic_mask = self._prepare_prompt_micro_pool(
            prompt_micro_z_raw=p_mic_z_raw_enc,
            prompt_micro_role=p_mic_role_enc,
            prompt_micro_mask=p_mic_mask_enc,
            prompt_beat_z_raw=p_z_raw,
            prompt_u=prompt_u,
            prompt_role=prompt_role,
            prompt_mask=prompt_mask,
        )
        mic_query_excl_mask = self._build_query_exclusion_mask(p_mic_role, p_mic_mask)

        decoded_think_beats: List[List[str]] = [[] for _ in range(bsz)]
        think_u_trace: List[List[torch.Tensor]] = [[] for _ in range(bsz)]
        actual_think_beats: List[int] = [0 for _ in range(bsz)]
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        u_prev_think_anchor = zeros_u.clone()
        u_last_copied_think = zeros_u.clone()
        has_copied_think = torch.zeros((bsz,), device=device, dtype=torch.bool)
        r_prev_prompt = r_prefill.clone()
        think_visited = query_excl_mask.clone()
        think_active = list(do_think)

        if any(think_active) and int(max_think_beats) > 0:
            for t_th in range(int(max_think_beats)):
                if not any(think_active):
                    break
                act_tensor = torch.tensor(think_active, device=device, dtype=torch.bool)
                hist_u_cat = torch.cat(hist_u_list, dim=1) if self.uses_hybrid_retrieval else None
                hist_r_cat = torch.cat(hist_role_list, dim=1) if self.uses_hybrid_retrieval else None
                hist_m_cat = torch.cat(hist_mask_list, dim=1) if self.uses_hybrid_retrieval else None

                h_micro_t, micro_cond_t, r_prompt_t, next_micro_states = self.step_micro(
                    phase_id=0,
                    h_ctx=h_ctx,
                    h_macro=zeros_h,
                    u_macro=zeros_u,
                    u_prev_beat=u_prev_think,
                    beat_idx=torch.full((bsz,), t_th, device=device, dtype=torch.long),
                    micro_states=micro_states,
                    prompt_u=prompt_u,
                    prompt_role=prompt_role,
                    prompt_mask=prompt_mask,
                    hist_u=hist_u_cat,
                    hist_role=hist_r_cat,
                    hist_mask=hist_m_cat,
                    prompt_ctx_h=prompt_ctx_h,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = self._masked_state_select(act_tensor, next_micro_states, micro_states)
                r_prev_prompt = torch.where(act_tensor.unsqueeze(-1), r_prompt_t, r_prev_prompt)

                th_out = self.micro_flow_head.sample(
                    micro_cond_t,
                    self.whitener,
                    u_prev=(u_prev_think if t_th > 0 else None),
                    u_macro=None,
                    steps=flow_steps,
                    deterministic=deterministic_right_brain,
                    generator=rb_gen,
                )
                ptr_th_u_copy: Optional[torch.Tensor] = None
                ptr_th_pi: Optional[torch.Tensor] = None
                snap_th: Optional[torch.Tensor] = None
                if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                    u_anc_th = u_query if t_th == 0 else u_prev_think_anchor
                    ptr_th = self.prompt_pointer_head(
                        q_state=h_micro_t,
                        r_prompt=r_prompt_t,
                        u_gen_prior=th_out["u_pred"],
                        prompt_u=prompt_u,
                        prompt_role=prompt_role,
                        prompt_mask=prompt_mask,
                        visited_mask=think_visited,
                        level_id=0,
                        u_anchor=u_anc_th,
                    )
                    u_pred_th, z_th_raw, z_th_wht, snap_th = self._apply_pointer_fusion_inference(
                        ptr_th, th_out["u_pred"], prompt_beat_z_raw=p_z_raw
                    )
                    ptr_th_u_copy = ptr_th["u_copy_unit"]
                    ptr_th_pi = ptr_th["pi"]
                    is_copied_th = act_tensor & ptr_th["has_any_eff"] & (ptr_th["pi"] >= 0.50)
                    u_last_copied_think = torch.where(
                        is_copied_th.unsqueeze(-1), ptr_th["u_copy_unit"], u_last_copied_think
                    )
                    has_copied_think = has_copied_think | is_copied_th
                    u_hop_anc = torch.where(
                        is_copied_th.unsqueeze(-1),
                        ptr_th["u_copy_unit"],
                        torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_pred_th),
                    )
                    u_prev_think_anchor = torch.where(
                        act_tensor.unsqueeze(-1), u_hop_anc, u_prev_think_anchor
                    )
                    if prompt_u.size(1) > 0:
                        upd_vis = act_tensor & ptr_th["has_any_eff"]
                        new_vis = torch.zeros_like(think_visited)
                        new_vis.scatter_(
                            1,
                            ptr_th["top1_idx"].unsqueeze(1).clamp(0, prompt_u.size(1) - 1),
                            upd_vis.unsqueeze(1),
                        )
                        think_visited = think_visited | new_vis
                else:
                    u_pred_th = th_out["u_pred"]
                    z_th_raw = th_out["z_raw_sphere"]
                    z_th_wht = th_out["z_wht_exact"]

                if decode_think_beats:
                    pfx_th = [
                        (prompt_texts[b_i] or "") + "".join(decoded_think_beats[b_i])
                        for b_i in range(bsz)
                    ]
                    th_texts, u_rt_th, _, _ = _decode_micro_batch(
                        z_chunk_raw=z_th_raw,
                        z_chunk_wht=z_th_wht,
                        z_macro_sel=z_th_wht,
                        z_macro_broca=None,
                        has_macro_flag=0.0,
                        broca_b_idx=torch.full(
                            (bsz,), min(t_th, int(broca.max_beats) - 1), device=device, dtype=torch.long
                        ),
                        pfx_texts=pfx_th,
                        step_seed=int(seed) + 1000 + t_th * 10007,
                        h_micro_sel=h_micro_t,
                        r_prompt_sel=r_prompt_t,
                        ptr_u_copy=ptr_th_u_copy,
                        ptr_pi=ptr_th_pi,
                    )
                    if feedback_mode == "p1_reencode":
                        u_fb_th = (
                            torch.where(snap_th.unsqueeze(-1), u_pred_th, u_rt_th)
                            if snap_th is not None
                            else u_rt_th
                        )
                    else:
                        u_fb_th = u_pred_th
                else:
                    th_texts = [f"<think_{t_th}>" for _ in range(bsz)]
                    u_fb_th = u_pred_th

                th_stop_prob = torch.sigmoid(
                    self.predict_think_stop_logit(
                        h_micro_t, r_prompt_t, u_fb_th, u_ctx, u_prev_think, t_th
                    )
                )

                hist_u_list.append(u_fb_th.unsqueeze(1))
                hist_role_list.append(torch.full((bsz, 1), 2, device=device, dtype=torch.long))
                hist_mask_list.append(act_tensor.unsqueeze(1))

                for b_i in range(bsz):
                    if not think_active[b_i]:
                        continue
                    decoded_think_beats[b_i].append(th_texts[b_i])
                    think_u_trace[b_i].append(u_fb_th[b_i].detach().cpu())
                    actual_think_beats[b_i] += 1
                    if float(th_stop_prob[b_i].item()) >= float(think_stop_threshold) or (
                        t_th + 1 >= int(max_think_beats)
                    ):
                        think_active[b_i] = False

                u_prev_think = torch.where(act_tensor.unsqueeze(-1), u_fb_th, u_prev_think)
                u_last_think = torch.where(act_tensor.unsqueeze(-1), u_fb_th, u_last_think)

        # 3. <answer> Phase
        macro_states = self.macro_stream.init_state(bsz, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = (
            torch.where(has_copied_think.unsqueeze(-1), u_last_copied_think, u_last_think)
            if self.uses_latent_pointer
            else u_last_think.clone()
        )
        u_prev_ans_beat = zeros_u.clone()
        u_cum_sum = zeros_u.clone()

        sent_idx = [0 for _ in range(bsz)]
        beat_in_sent = [0 for _ in range(bsz)]
        needs_new_macro = [True for _ in range(bsz)]
        turn_stopped = [False for _ in range(bsz)]
        first_stop_beat = [int(max_ans_total_beats) + 1 for _ in range(bsz)]

        h_macro_cur = zeros_h.clone()
        u_macro_cur = zeros_u.clone()
        z_macro_wht_cur = zeros_u.clone()
        turn_stop_prob_cur = torch.zeros(bsz, device=device, dtype=torch.float32)

        spoken_all_beats: List[List[str]] = [[] for _ in range(bsz)]
        spoken_natural_beats: List[List[str]] = [[] for _ in range(bsz)]
        ans_u_trace: List[List[torch.Tensor]] = [[] for _ in range(bsz)]
        beat_traces: List[Dict[str, Any]] = []
        ans_micro_visited = mic_query_excl_mask.clone()
        soft_deflator: Optional[SoftTurnSpokenSubspaceDeflatorV6] = (
            SoftTurnSpokenSubspaceDeflatorV6(bsz, self.d_z, r_max=16, device=device)
            if self.use_soft_gs
            else None
        )

        for t_beat in range(int(max_ans_total_beats)):
            need_mask = torch.tensor(needs_new_macro, device=device, dtype=torch.bool)
            if bool(need_mask.any()):
                idx_m = torch.nonzero(need_mask, as_tuple=False).squeeze(-1)
                for b_i in idx_m.tolist():
                    sb = slice(b_i, b_i + 1)
                    st_sub = [st[sb] for st in macro_states]
                    r_macro_ctx = r_prev_prompt[sb] if self.uses_r_prev_feedback else r_prefill[sb]
                    hm, mc, next_st = self.step_macro(
                        h_ctx[sb],
                        r_macro_ctx,
                        u_prev_macro[sb],
                        u_last_micro[sb],
                        sent_idx[b_i],
                        st_sub,
                    )
                    for l_idx in range(len(macro_states)):
                        macro_states[l_idx][sb] = next_st[l_idx]
                    m_out = self.macro_flow_head.sample(
                        mc,
                        self.whitener,
                        u_prev=(u_prev_macro[sb] if sent_idx[b_i] > 0 else None),
                        u_macro=u_ctx[sb],
                        steps=flow_steps,
                        deterministic=deterministic_right_brain,
                        generator=rb_gen,
                    )
                    u_gen_mac = m_out["u_pred"]
                    if soft_deflator is not None and sent_idx[b_i] >= 1:
                        u_gen_mac, _ = soft_deflator.soft_deflate(
                            u_gen_mac,
                            alpha=self.current_soft_gs_alpha(),
                            row_indices=b_i,
                        )
                    if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                        if sent_idx[b_i] == 0:
                            u_anc_mac_b = (
                                u_last_copied_think[sb]
                                if bool(has_copied_think[b_i].item())
                                else u_query[sb]
                            )
                        else:
                            u_anc_mac_b = u_prev_macro[sb]
                        ptr_mac = self.prompt_pointer_head(
                            q_state=hm,
                            r_prompt=r_macro_ctx,
                            u_gen_prior=u_gen_mac,
                            prompt_u=prompt_u[sb],
                            prompt_role=prompt_role[sb],
                            prompt_mask=prompt_mask[sb],
                            visited_mask=query_excl_mask[sb],
                            level_id=2,
                            u_anchor=u_anc_mac_b,
                        )
                        u_m_new, _, z_m_wht_new, _ = self._apply_pointer_fusion_inference(
                            ptr_mac, u_gen_mac, prompt_beat_z_raw=p_z_raw[sb]
                        )
                    else:
                        u_m_new = u_gen_mac
                        if soft_deflator is not None and sent_idx[b_i] >= 1:
                            _, z_m_wht_new = self.whitener.to_left_brain_pair(
                                self.whitener.unit_to_wht_shell(u_m_new)
                            )
                        else:
                            z_m_wht_new = m_out["z_wht_exact"]
                    ts_logit = self.predict_turn_stop_logit(
                        hm, u_m_new, u_ctx[sb], u_prev_macro[sb], sent_idx[b_i]
                    )
                    h_macro_cur[sb] = hm
                    u_macro_cur[sb] = u_m_new
                    z_macro_wht_cur[sb] = z_m_wht_new
                    turn_stop_prob_cur[sb] = torch.sigmoid(ts_logit)
                    u_cum_sum[sb] = 0.0
                    ans_micro_visited[sb] = mic_query_excl_mask[sb]
                    needs_new_macro[b_i] = False

            b_idx_t = torch.tensor(
                [min(k_s, self.max_beats_per_sent - 1) for k_s in beat_in_sent],
                device=device,
                dtype=torch.long,
            )
            active_ans_mask = torch.tensor(
                [not ts for ts in turn_stopped], device=device, dtype=torch.bool
            )
            hist_u_cat = torch.cat(hist_u_list, dim=1) if self.uses_hybrid_retrieval else None
            hist_r_cat = torch.cat(hist_role_list, dim=1) if self.uses_hybrid_retrieval else None
            hist_m_cat = torch.cat(hist_mask_list, dim=1) if self.uses_hybrid_retrieval else None

            h_micro, micro_cond, r_prompt, next_micro_states = self.step_micro(
                phase_id=1,
                h_ctx=h_ctx,
                h_macro=h_macro_cur,
                u_macro=u_macro_cur,
                u_prev_beat=u_prev_ans_beat,
                beat_idx=b_idx_t,
                micro_states=micro_states,
                prompt_u=prompt_u,
                prompt_role=prompt_role,
                prompt_mask=prompt_mask,
                hist_u=hist_u_cat,
                hist_role=hist_r_cat,
                hist_mask=hist_m_cat,
                prompt_ctx_h=prompt_ctx_h,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = self._masked_state_select(active_ans_mask, next_micro_states, micro_states)
            r_prev_prompt = torch.where(active_ans_mask.unsqueeze(-1), r_prompt, r_prev_prompt)

            micro_out = self.micro_flow_head.sample(
                micro_cond,
                self.whitener,
                u_prev=(u_prev_ans_beat if t_beat > 0 else None),
                u_macro=u_macro_cur,
                steps=flow_steps,
                deterministic=deterministic_right_brain,
                generator=rb_gen,
            )
            ptr_mic_u_copy: Optional[torch.Tensor] = None
            ptr_mic_pi: Optional[torch.Tensor] = None
            if self.uses_latent_pointer and self.prompt_pointer_head is not None:
                ptr_mic = self.prompt_pointer_head(
                    q_state=h_micro,
                    r_prompt=r_prompt,
                    u_gen_prior=micro_out["u_pred"],
                    prompt_u=p_mic_u,
                    prompt_role=p_mic_role,
                    prompt_mask=p_mic_mask,
                    visited_mask=ans_micro_visited,
                    level_id=1,
                    u_anchor=u_macro_cur,
                )
                u_pred_curr, z_chunk_raw, z_chunk_wht, _ = self._apply_pointer_fusion_inference(
                    ptr_mic, micro_out["u_pred"], prompt_beat_z_raw=p_mic_z_raw
                )
                ptr_mic_u_copy = ptr_mic["u_copy_unit"]
                ptr_mic_pi = ptr_mic["pi"]
                if p_mic_u.size(1) > 0:
                    upd_m_vis = active_ans_mask & ptr_mic["has_any_eff"] & (ptr_mic["pi"] >= 0.5)
                    new_m_vis = torch.zeros_like(ans_micro_visited)
                    new_m_vis.scatter_(
                        1,
                        ptr_mic["top1_idx"].unsqueeze(1).clamp(0, p_mic_u.size(1) - 1),
                        upd_m_vis.unsqueeze(1),
                    )
                    ans_micro_visited = ans_micro_visited | new_m_vis
            else:
                z_chunk_raw = micro_out["z_raw_sphere"]
                z_chunk_wht = micro_out["z_wht_exact"]
                u_pred_curr = micro_out["u_pred"]

            # Native Route A coarse projection for free-gen answer micro beats (ptr_pi < threshold)
            ans_coarse_mask = torch.zeros((bsz,), device=device, dtype=torch.bool)
            if (
                coarse_proj_k is not None
                and int(coarse_proj_k) > 0
                and eff_pca_basis is not None
                and hasattr(eff_pca_basis, "truncate_and_lift")
            ):
                k_proj = min(int(coarse_proj_k), int(self.d_z))
                if ptr_mic_pi is not None:
                    free_gen_mask = (
                        ptr_mic_pi.to(device=device, dtype=torch.float32)
                        < float(coarse_pi_threshold)
                    )
                else:
                    free_gen_mask = torch.ones((bsz,), device=device, dtype=torch.bool)
                ans_coarse_mask = free_gen_mask
                if bool(free_gen_mask.any()):
                    z_raw_k, z_wht_k, u_k = eff_pca_basis.truncate_and_lift(
                        z_chunk_wht, k_proj, self.whitener
                    )
                    m_fg = free_gen_mask.unsqueeze(-1)
                    z_chunk_raw = torch.where(
                        m_fg, z_raw_k.to(device=device, dtype=z_chunk_raw.dtype), z_chunk_raw
                    )
                    z_chunk_wht = torch.where(
                        m_fg, z_wht_k.to(device=device, dtype=z_chunk_wht.dtype), z_chunk_wht
                    )
                    u_pred_curr = torch.where(
                        m_fg, u_k.to(device=device, dtype=u_pred_curr.dtype), u_pred_curr
                    )

            pfx_ans = [
                (prompt_texts[b_i] or "") + "".join(spoken_all_beats[b_i])
                for b_i in range(bsz)
            ]
            broca_b_idx = torch.tensor(
                [min(k_s, int(broca.max_beats) - 1) for k_s in beat_in_sent],
                device=device,
                dtype=torch.long,
            )
            gen_texts, u_rt, rt_cos, sel_diag = _decode_micro_batch(
                z_chunk_raw=z_chunk_raw,
                z_chunk_wht=z_chunk_wht,
                z_macro_sel=z_macro_wht_cur,
                z_macro_broca=z_macro_wht_cur,
                has_macro_flag=1.0,
                broca_b_idx=broca_b_idx,
                pfx_texts=pfx_ans,
                step_seed=int(seed) + 50000 + t_beat * 10007,
                h_micro_sel=h_micro,
                r_prompt_sel=r_prompt,
                ptr_u_copy=ptr_mic_u_copy,
                ptr_pi=ptr_mic_pi,
                is_coarse_beat=ans_coarse_mask,
            )
            u_feedback = u_rt if feedback_mode == "p1_reencode" else u_pred_curr

            u_prev_cum = u_cum_sum.clone()
            u_cum_sum = u_cum_sum + u_feedback
            fuel = self.compute_fuel_gauge_features(
                u_curr=u_feedback,
                u_cum_sum=u_cum_sum,
                u_prev_cum_sum=u_prev_cum,
                u_macro=u_macro_cur,
                u_prev=u_prev_ans_beat,
                beat_idx=torch.tensor(beat_in_sent, device=device, dtype=torch.long),
            )
            bs_prob = torch.sigmoid(self.predict_beat_stop_logit(h_micro, fuel))

            hist_u_list.append(u_feedback.unsqueeze(1))
            hist_role_list.append(torch.full((bsz, 1), 3, device=device, dtype=torch.long))
            hist_mask_list.append(active_ans_mask.unsqueeze(1))

            for b_i in range(bsz):
                txt_b = gen_texts[b_i]
                spoken_all_beats[b_i].append(txt_b)
                if not turn_stopped[b_i]:
                    spoken_natural_beats[b_i].append(txt_b)
                    ans_u_trace[b_i].append(u_feedback[b_i].detach().cpu())

                b_stop = (float(bs_prob[b_i].item()) >= float(beat_stop_threshold)) or (
                    beat_in_sent[b_i] + 1 >= int(max_ans_beats_per_sent)
                )
                t_stop = False
                if b_stop and (
                    float(turn_stop_prob_cur[b_i].item()) >= float(turn_stop_threshold)
                    or (sent_idx[b_i] + 1 >= int(max_ans_sentences))
                ):
                    t_stop = True

                if t_stop and not turn_stopped[b_i]:
                    turn_stopped[b_i] = True
                    first_stop_beat[b_i] = t_beat + 1

                if b_stop:
                    if soft_deflator is not None:
                        sb_push = slice(b_i, b_i + 1)
                        u_sent_emit = u_cum_sum[sb_push]
                        if float(u_sent_emit.norm(p=2, dim=-1).item()) > 1e-4:
                            u_push = F.normalize(u_sent_emit, p=2, dim=-1, eps=1e-6)
                        else:
                            u_push = u_macro_cur[sb_push]
                        soft_deflator.push(u_push, row_indices=b_i)
                    u_prev_macro[b_i] = u_macro_cur[b_i]
                    u_last_micro[b_i] = u_feedback[b_i]
                    needs_new_macro[b_i] = True
                    sent_idx[b_i] += 1
                    beat_in_sent[b_i] = 0
                else:
                    beat_in_sent[b_i] += 1

            u_prev_ans_beat = u_feedback
            trace_entry: Dict[str, Any] = {
                "beat_step": t_beat + 1,
                "texts": gen_texts,
                "rt_cos": rt_cos.detach().cpu(),
                "beat_stop_prob": bs_prob.detach().cpu(),
                "turn_stop_prob": turn_stop_prob_cur.detach().cpu().clone(),
                "active_mask": active_ans_mask.detach().cpu(),
                "span_probs": sel_diag["span_probs"],
                "sink_prob": sel_diag["sink_prob"],
                "active_token_lens": sel_diag["active_token_lens"],
                "active_ids": sel_diag["active_ids"],
                "ptr_pi": (
                    ptr_mic_pi.detach().cpu()
                    if ptr_mic_pi is not None
                    else torch.zeros((bsz,), dtype=torch.float32)
                ),
            }
            if "v46_route" in sel_diag:
                trace_entry["v46_route"] = sel_diag["v46_route"]
            if "v46_mode" in sel_diag:
                trace_entry["v46_mode"] = sel_diag["v46_mode"]
            beat_traces.append(trace_entry)
            if all(turn_stopped):
                break

        if was_training:
            self.train()

        return {
            "backbone_mode": self.backbone_mode,
            "force_zero_think": bool(force_zero_think),
            "need_think_probs": p_need_think.detach().cpu(),
            "predicted_need_think": predicted_need_think,
            "actual_think_beats": actual_think_beats,
            "decoded_think_beats": decoded_think_beats,
            "decoded_think_texts": [" | ".join(bs) for bs in decoded_think_beats],
            "natural_texts": ["".join(bs) for bs in spoken_natural_beats],
            "spoken_natural_beats": spoken_natural_beats,
            "spoken_all_beats": spoken_all_beats,
            "turn_stopped": turn_stopped,
            "first_stop_beat": first_stop_beat,
            "think_u_trace": think_u_trace,
            "ans_u_trace": ans_u_trace,
            "beat_traces": beat_traces,
            "pool_span_ids": frozen_pool.span_ids.detach().cpu(),
            "pool_span_tok_mask": frozen_pool.span_tok_mask.detach().cpu(),
            "pool_span_valid": frozen_pool.span_valid.detach().cpu(),
        }


Phase5V6RightBrain = Phase5V6ReasoningPlanner


# ---------------------------------------------------------------------------
# 4. Unified Production SafeTensors Export & Loader
# ---------------------------------------------------------------------------


def export_phase5_v6_safetensors(
    planner: Phase5V6ReasoningPlanner,
    out_dir: str,
    stem: str = "phase5_v6_reasoning",
    extra_config: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Atomically export `Phase5V6ReasoningPlanner` (`planner.*` weights & buffers) to `.safetensors` + `_config.json`."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    sf_path = os.path.join(out_dir, f"{stem}.safetensors")
    cfg_path = os.path.join(out_dir, f"{stem}_config.json")

    tensors: Dict[str, torch.Tensor] = {}
    for k, v in planner.state_dict().items():
        tensors[f"planner.{k}"] = v.detach().cpu().clone().contiguous()

    # Explicitly guarantee critical whitener & mode-balancing buffers are persisted
    required_buffers = {
        "planner.whitener.g_mean": planner.whitener.g_mean,
        "planner.whitener.g_std": planner.whitener.g_std,
        "planner.whitener.principal_basis": planner.whitener.principal_basis,
        "planner.whitener.principal_singular_vals": planner.whitener.principal_singular_vals,
        "planner.whitener.explained_var_ratio": planner.whitener.explained_var_ratio,
        "planner.whitener.participation_ratio": planner.whitener.participation_ratio,
        "planner.macro_flow_head.branch_load_ema": planner.macro_flow_head.branch_load_ema,
        "planner.micro_flow_head.branch_load_ema": planner.micro_flow_head.branch_load_ema,
    }
    for req_k, req_buf in required_buffers.items():
        if req_k not in tensors:
            tensors[req_k] = req_buf.detach().cpu().clone().contiguous()

    tmp_sf = f"{sf_path}.tmp"
    save_file(tensors, tmp_sf)
    os.replace(tmp_sf, sf_path)

    cfg: Dict[str, Any] = planner.get_config()
    cfg.setdefault("need_think_threshold", 0.50)
    cfg.setdefault("think_stop_threshold", 0.50)
    cfg.setdefault("beat_stop_threshold", 0.50)
    cfg.setdefault("turn_stop_threshold", 0.50)
    cfg["whitener_stats"] = {
        "d_z": int(planner.whitener.d_z),
        "principal_rank": int(planner.whitener.principal_rank),
        "explained_var_ratio": float(planner.whitener.explained_var_ratio.detach().item()),
        "participation_ratio": float(planner.whitener.participation_ratio.detach().item()),
    }
    if extra_config is not None:
        cfg.update(dict(extra_config))

    tmp_cfg = f"{cfg_path}.tmp"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp_cfg, cfg_path)

    return sf_path, cfg_path


def load_phase5_v6_planner(
    ckpt_path: str,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load `Phase5V6ReasoningPlanner` from `.safetensors` (+ `_config.json`), directory, or `.pt` resume checkpoint."""
    dev = torch.device(device)
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Phase 5 v6 checkpoint not found: {ckpt_path}")

    sf_path: Optional[str] = None
    cfg_path: Optional[str] = None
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
            elif fn.endswith("_config.json") or fn == "config.json":
                cfg_path = full
            elif fn.endswith(".pt") and ("resume" in fn or "phase5" in fn):
                pt_cands.append(full)
        if sf_cands:
            sf_path = sf_cands[-1]
            stem = sf_path[: -len(".safetensors")]
            exact_cfg = f"{stem}_config.json"
            if os.path.isfile(exact_cfg):
                cfg_path = exact_cfg
        elif pt_cands:
            pt_path = pt_cands[-1]
    elif ckpt_path.endswith(".safetensors"):
        sf_path = ckpt_path
        stem = ckpt_path[: -len(".safetensors")]
        for cand in (f"{stem}_config.json", os.path.join(os.path.dirname(ckpt_path), "config.json")):
            if os.path.isfile(cand):
                cfg_path = cand
                break
    else:
        pt_path = ckpt_path

    cfg: Dict[str, Any] = {}
    need_think_thr = 0.50
    think_stop_thr = 0.50
    beat_stop_thr = 0.50
    turn_stop_thr = 0.50

    if sf_path is not None:
        from safetensors.torch import load_file as load_safetensors_file

        tensors = load_safetensors_file(sf_path)
        if cfg_path is not None and os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = dict(json.load(f))
        if any(k.startswith("planner.") for k in tensors.keys()):
            planner_sd = {
                k[len("planner.") :]: v.float()
                for k, v in tensors.items()
                if k.startswith("planner.")
            }
        else:
            planner_sd = {k: v.float() for k, v in tensors.items()}
        need_think_thr = float(cfg.get("need_think_threshold", 0.50))
        think_stop_thr = float(cfg.get("think_stop_threshold", 0.50))
        beat_stop_thr = float(cfg.get("beat_stop_threshold", 0.50))
        turn_stop_thr = float(cfg.get("turn_stop_threshold", 0.50))
        ckpt_format = "safetensors"
    elif pt_path is not None:
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            if isinstance(raw.get("config"), dict):
                cfg = dict(raw["config"])
            raw_sd = (
                raw.get("planner_state_dict")
                or raw.get("model_state_dict")
                or raw.get("state_dict")
                or raw
            )
            need_think_thr = float(
                raw.get("need_think_threshold", cfg.get("need_think_threshold", 0.50))
            )
            think_stop_thr = float(
                raw.get("think_stop_threshold", cfg.get("think_stop_threshold", 0.50))
            )
            beat_stop_thr = float(
                raw.get("beat_stop_threshold", cfg.get("beat_stop_threshold", 0.50))
            )
            turn_stop_thr = float(
                raw.get("turn_stop_threshold", cfg.get("turn_stop_threshold", 0.50))
            )
        else:
            raise ValueError(f"Unsupported checkpoint payload in {pt_path}: {type(raw)!r}")
        planner_sd = {
            (k[len("planner.") :] if k.startswith("planner.") else k): v.float()
            for k, v in raw_sd.items()
        }
        ckpt_format = "pt"
    else:
        raise FileNotFoundError(f"No valid .safetensors or .pt checkpoint found in: {ckpt_path}")

    # Infer architectural hyperparameters cleanly when sidecar config JSON is omitted
    has_ptr = any(k.startswith("prompt_pointer_head.") for k in planner_sd)
    has_bwd = any(k.startswith("prompt_bwd_stream.") for k in planner_sd)
    has_ret = any(k.startswith("beat_retrieval_head.") for k in planner_sd)
    has_prompt_ro = any(k.startswith("prompt_readout.") for k in planner_sd)
    if "backbone_mode" in cfg:
        backbone_mode = str(cfg["backbone_mode"])
    elif has_ptr:
        backbone_mode = "gated_deltanet_ptrgen"
    elif has_bwd:
        backbone_mode = "gated_deltanet_pure_r2"
    elif has_ret:
        backbone_mode = "gated_deltanet_hybrid1"
    elif has_prompt_ro:
        backbone_mode = "gated_deltanet_pure"
    else:
        backbone_mode = "v5_mamba_pooled"

    d_z = int(cfg.get("d_z", planner_sd["whitener.g_mean"].shape[0]))
    principal_rank = int(cfg.get("principal_rank", planner_sd["whitener.principal_basis"].shape[1]))
    d_model = int(cfg.get("d_model", planner_sd["ctx_proj.1.weight"].shape[0]))
    cond_dim = int(cfg.get("cond_dim", planner_sd["micro_cond_proj.1.weight"].shape[0]))
    num_modes = int(cfg.get("num_modes", planner_sd["micro_flow_head.mode_queries"].shape[0]))

    macro_layer_idxs = {
        int(k.split(".")[2]) for k in planner_sd.keys() if k.startswith("macro_stream.layers.")
    }
    micro_layer_idxs = {
        int(k.split(".")[2]) for k in planner_sd.keys() if k.startswith("micro_stream.layers.")
    }
    flow_layer_idxs = {
        int(k.split(".")[3])
        for k in planner_sd.keys()
        if k.startswith("micro_flow_head.vel_net.blocks.")
    }
    num_macro_layers = int(
        cfg.get("num_macro_layers", (max(macro_layer_idxs) + 1) if macro_layer_idxs else 4)
    )
    num_micro_layers = int(
        cfg.get("num_micro_layers", (max(micro_layer_idxs) + 1) if micro_layer_idxs else 4)
    )
    num_flow_layers = int(
        cfg.get("num_flow_layers", (max(flow_layer_idxs) + 1) if flow_layer_idxs else 4)
    )
    train_ode_steps = int(cfg.get("train_ode_steps", 4))
    max_beats_per_sent = int(
        cfg.get("max_beats_per_sent", planner_sd["beat_emb.weight"].shape[0])
    )
    max_think_beats = int(cfg.get("max_think_beats", 8))

    if "macro_stream.layers.0.alpha_proj.weight" in planner_sd:
        inferred_heads = int(planner_sd["macro_stream.layers.0.alpha_proj.weight"].shape[0])
        inferred_dk = int(planner_sd["macro_stream.layers.0.q_proj.weight"].shape[0]) // max(inferred_heads, 1)
        inferred_dv = int(planner_sd["macro_stream.layers.0.v_proj.weight"].shape[0]) // max(inferred_heads, 1)
        inferred_ffn = int(planner_sd["macro_stream.layers.0.ffn_out.weight"].shape[1])
        inferred_ffn_mult = float(inferred_ffn) / float(max(d_model, 1))
    else:
        inferred_heads, inferred_dk, inferred_dv, inferred_ffn_mult = 4, 32, 32, 2.5

    deltanet_heads = int(cfg.get("deltanet_heads", inferred_heads))
    deltanet_d_k = int(cfg.get("deltanet_d_k", inferred_dk))
    deltanet_d_v = int(cfg.get("deltanet_d_v", inferred_dv))
    deltanet_ffn_mult = float(cfg.get("deltanet_ffn_mult", inferred_ffn_mult))

    hybrid_attn_dim = int(
        cfg.get(
            "hybrid_attn_dim",
            planner_sd["beat_retrieval_head.q_proj.weight"].shape[0]
            if "beat_retrieval_head.q_proj.weight" in planner_sd
            else 128,
        )
    )
    use_fuel_gauge = bool(cfg.get("use_fuel_gauge", True))
    d_sel = int(cfg.get("d_sel", planner_sd["knowledge_selector.q_proj.weight"].shape[0]))
    d_ptr = int(
        cfg.get(
            "d_ptr",
            planner_sd["prompt_pointer_head.q_proj.weight"].shape[0]
            if "prompt_pointer_head.q_proj.weight" in planner_sd
            else 128,
        )
    )
    copy_snap_threshold = float(cfg.get("copy_snap_threshold", 0.80))

    if "pure_scalar_gate" in cfg:
        pure_scalar_gate = bool(cfg["pure_scalar_gate"])
    elif "prompt_pointer_head.ptr_gate_head.0.weight" in planner_sd:
        gate_in_w = int(planner_sd["prompt_pointer_head.ptr_gate_head.0.weight"].shape[0])
        d_lvl_inf = int(planner_sd["prompt_pointer_head.level_emb.weight"].shape[1])
        pure_scalar_gate = gate_in_w == (d_lvl_inf + 4)
    else:
        pure_scalar_gate = False

    use_soft_gs = bool(cfg.get("use_soft_gs", "soft_gs_alpha_logit" in planner_sd))
    soft_gs_alpha_max = float(cfg.get("soft_gs_alpha_max", 0.58))
    soft_gs_alpha_init_logit = float(cfg.get("soft_gs_alpha_init_logit", 0.0))
    soft_gs_loss_weight = float(cfg.get("soft_gs_loss_weight", 0.25))
    a_ids_min_floor_spans = int(cfg.get("a_ids_min_floor_spans", 0))
    use_bilingual_chunker = bool(cfg.get("use_bilingual_chunker", False))
    max_en_chunk_tokens = int(cfg.get("max_en_chunk_tokens", 36))
    ans_copy_hi_thresh = float(cfg.get("ans_copy_hi_thresh", 0.80))
    ans_copy_lo_thresh = float(cfg.get("ans_copy_lo_thresh", 0.72))
    raw_margin_thr = cfg.get("ans_copy_margin_thresh", None)
    ans_copy_margin_thresh = None if raw_margin_thr is None else float(raw_margin_thr)

    planner = Phase5V6ReasoningPlanner(
        backbone_mode=backbone_mode,
        d_z=d_z,
        d_model=d_model,
        cond_dim=cond_dim,
        principal_rank=principal_rank,
        num_modes=num_modes,
        num_macro_layers=num_macro_layers,
        num_micro_layers=num_micro_layers,
        num_flow_layers=num_flow_layers,
        train_ode_steps=train_ode_steps,
        max_beats_per_sent=max_beats_per_sent,
        max_think_beats=max_think_beats,
        deltanet_heads=deltanet_heads,
        deltanet_d_k=deltanet_d_k,
        deltanet_d_v=deltanet_d_v,
        deltanet_ffn_mult=deltanet_ffn_mult,
        hybrid_attn_dim=hybrid_attn_dim,
        use_fuel_gauge=use_fuel_gauge,
        d_sel=d_sel,
        selector_loss_weight=cfg.get("selector_loss_weight"),
        use_bidirectional_prompt=cfg.get("uses_bidirectional_prompt"),
        use_r_prev_feedback=cfg.get("uses_r_prev_feedback"),
        use_selector_hidden_adapter=cfg.get("uses_selector_hidden_adapter"),
        use_selector_onpolicy_jitter=cfg.get("uses_selector_onpolicy_jitter"),
        use_clause_intact_pool=cfg.get("uses_clause_intact_pool"),
        d_ptr=d_ptr,
        copy_snap_threshold=copy_snap_threshold,
        pure_scalar_gate=pure_scalar_gate,
        use_soft_gs=use_soft_gs,
        soft_gs_alpha_max=soft_gs_alpha_max,
        soft_gs_alpha_init_logit=soft_gs_alpha_init_logit,
        soft_gs_loss_weight=soft_gs_loss_weight,
        a_ids_min_floor_spans=a_ids_min_floor_spans,
        use_bilingual_chunker=use_bilingual_chunker,
        max_en_chunk_tokens=max_en_chunk_tokens,
        ans_copy_hi_thresh=ans_copy_hi_thresh,
        ans_copy_lo_thresh=ans_copy_lo_thresh,
        ans_copy_margin_thresh=ans_copy_margin_thresh,
    )
    planner.load_state_dict(planner_sd, strict=True)
    planner = planner.float().to(dev).eval()

    merged_cfg = planner.get_config()
    merged_cfg.update(cfg)
    merged_cfg.setdefault("need_think_threshold", need_think_thr)
    merged_cfg.setdefault("think_stop_threshold", think_stop_thr)
    merged_cfg.setdefault("beat_stop_threshold", beat_stop_thr)
    merged_cfg.setdefault("turn_stop_threshold", turn_stop_thr)

    return {
        "planner": planner,
        "config": merged_cfg,
        "need_think_threshold": float(need_think_thr),
        "think_stop_threshold": float(think_stop_thr),
        "beat_stop_threshold": float(beat_stop_thr),
        "turn_stop_threshold": float(turn_stop_thr),
        "format": ckpt_format,
    }
