"""Phase 1 Chomskyan Universal-Grammar (UG) Role-Frame Encoder & Parallel NAT Realizer Probe (#133).

Epic #129 Step-1 Minimal Falsifiable Prototype replacing `P1 v3`'s `[0, 1]` surface-position +
`95.7%` `h_glob` arithmetic-mean bottleneck with a Two-Pass Chomskyan Deep-Structure encoder:

  1. `P1UGRoleFrameEncoder`:
     - Tier-2 backbone freezing (#081): freezes `tok_emb`, bottom `L0..L{n_freeze-1}` layers,
       `char_subspace_proj`, `char_token_mean`, and legacy `holo_pooler`; unfreezes top layers
       (`L4..L5` + `final_ln`) while keeping a lightweight frozen top-layer snapshot so both the
       32-D vocal-cord `h_sub` subspace (`cos > 0.99`) and pristine `P1 v3` `SONAR_200` constituent
       `z_god` embeddings remain 100% anchored.
     - Pass 1 (`SyntacticRelationalParser` + `RoleFramePooler` syntax routing):
       2 Pre-LN RoPE Transformer layers (`d_rel=256`, `n_heads=4`) under an intra-clause phase mask
       (`;` / `；` boundaries, boundary-whitespace stripped, ZERO `[0, 1]` global `token_pos`)
       predicting `tok_role_logits (B, L, 5)`, `clause_head_logits (B, L)`, `role_attn`, and
       non-saturating `frame_polarity_logits (B, 4)` -> `frame_polarity = tanh(0.5 * logit)`.
     - Pass 2 (Two-Pass Chomskyan Constituent Isolation):
       Extracts each active role's raw constituent token span (`PRED`, `ARG0`, `ARG1`, `ARG2`,
       automatically stripping `ROLE_OTHER` function words like `The/the/was/by/被/把/了`),
       re-origins each constituent at token index `0`, encodes it via pristine frozen `P1 v3`
       `encode_dual` (`z_god`, eliminating full-sentence cross-argument self-attention smearing
       and passive-vs-active RoPE position mismatch), language-centers via `mu_zh_span` /
       `mu_en_span`, and projects through a **100% frozen PCA/SVD `W_concept` buffer** (`64 x z_dim`,
       zero trainable `1024x1024` rotation parameters, zero random JL noise).

  2. `FrameNATRealizerProbe` (#097 Non-Autoregressive Decode Probe — Hard Gate B):
     - Expands `4 x 5 = 20` typed role memory tokens into `L_max = 32` parallel target slots via
       3 Pre-LN Cross-Attention + Bidirectional Self-Attention blocks (ZERO causal mask, ZERO
       teacher-forced previous tokens) and decodes via a dual grammatical-vocab + `64-D`
       `W_concept` cosine lexical-prototype readout head.
"""

from __future__ import annotations

import copy
import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase0_god_encoder_v4_cuda import (
    _deterministic_orthonormal_rows,
    _mps_safe_layernorm,
)
from model.phase1_charencoder_cuda import (
    RoPETransformerLayerCUDA,
    RotaryPositionalEmbeddingsCUDA,
)
from model.phase1_charencoder_v3_cuda import (
    HolographicCharEncoderV3CUDA,
    _fp32_autocast_ctx,
)

# ---------------------------------------------------------------------------
# Constants: Universal Grammatical Roles, Frame Slices & Target Realizations
# ---------------------------------------------------------------------------

ROLE_OTHER: int = 0
ROLE_PRED: int = 1
ROLE_ARG0: int = 2
ROLE_ARG1: int = 3
ROLE_ARG2: int = 4
NUM_TOKEN_ROLES: int = 5

ROLE_NAMES: Tuple[str, ...] = (
    "OTHER_FUNC",
    "PRED",
    "ARG0_AGENT",
    "ARG1_PATIENT",
    "ARG2_MOD",
)

NUM_EVENT_FRAMES: int = 4
CONCEPT_SLOT_DIM: int = 64
ARG2_SLOT_DIM: int = 48
POL_VEC_DIM: int = 14
POL_META_DIM: int = 16
FRAME_DIM: int = 256  # 64 (PRED) + 64 (ARG0) + 64 (ARG1) + 48 (ARG2) + 16 (POL_META)
UG_FLAT_DIM: int = NUM_EVENT_FRAMES * FRAME_DIM  # 1024

LANG_ZH: int = 0
LANG_EN: int = 1

VOICE_ACTIVE: int = 0
VOICE_PASSIVE_BEI: int = 1
VOICE_ZH_BA: int = 2
VOICE_TWO_CLAUSE: int = 3
NUM_VOICES: int = 4

# Default CharTokenizer IDs for clause delimiters & terminal sentence punctuation:
# ASCII ';' = 59, CJK '；' = 474; ASCII '.' = 46, '!' = 33, '?' = 63; CJK '。' = 262, '？' = 317, '！' = 696
DEFAULT_CLAUSE_DELIM_IDS: Tuple[int, ...] = (59, 474)
DEFAULT_TERMINAL_PUNCT_IDS: Tuple[int, ...] = (46, 33, 63, 262, 317, 696)

_PERMS_S4_LIST: List[Tuple[int, int, int, int]] = list(itertools.permutations(range(NUM_EVENT_FRAMES)))
_PERMS_S4_TENSOR: torch.Tensor = torch.tensor(_PERMS_S4_LIST, dtype=torch.long)  # (24, 4)
_ROWS_S4_TENSOR: torch.Tensor = torch.arange(NUM_EVENT_FRAMES, dtype=torch.long).unsqueeze(0).expand(
    len(_PERMS_S4_LIST), -1
)  # (24, 4)


# ---------------------------------------------------------------------------
# Exact S_4 Permutation-Invariant Frame-Set Similarity Helpers
# ---------------------------------------------------------------------------


def _apply_optional_presence_mask(
    frames: torch.Tensor,
    pres: Optional[torch.Tensor],
) -> torch.Tensor:
    if pres is None:
        return frames
    p_mask = (pres > 1e-6).to(dtype=frames.dtype, device=frames.device)
    return frames * p_mask.unsqueeze(-1)


def frame_set_cosine(
    frames_a: torch.Tensor,
    pres_a_or_frames_b: torch.Tensor,
    frames_b: Optional[torch.Tensor] = None,
    pres_b: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact vectorized max over all `4! = 24` permutations `pi in S_4` of normalized inner product.

    Supports both:
      - 4-argument call: `frame_set_cosine(frames_a, pres_a, frames_b, pres_b)`
      - 2-argument call: `frame_set_cosine(frames_a, frames_b)`
    Accepts unbatched `(4, D)` or arbitrary leading batch shapes `(..., 4, D)`.
    """
    if frames_b is None:
        fa_in = frames_a
        fb_in = pres_a_or_frames_b
        pa_in: Optional[torch.Tensor] = None
        pb_in: Optional[torch.Tensor] = None
    else:
        fa_in = frames_a
        pa_in = pres_a_or_frames_b
        fb_in = frames_b
        pb_in = pres_b

    unbatched = fa_in.dim() == 2
    if unbatched:
        fa_in = fa_in.unsqueeze(0)
        fb_in = fb_in.unsqueeze(0)
        if pa_in is not None:
            pa_in = pa_in.unsqueeze(0)
        if pb_in is not None:
            pb_in = pb_in.unsqueeze(0)

    dev_type = fa_in.device.type
    with _fp32_autocast_ctx(dev_type):
        fa = _apply_optional_presence_mask(fa_in.float(), pa_in)
        fb = _apply_optional_presence_mask(fb_in.float(), pb_in)

        norm_a = fa.flatten(start_dim=-2).norm(p=2, dim=-1).clamp(min=eps)
        norm_b = fb.flatten(start_dim=-2).norm(p=2, dim=-1).clamp(min=eps)
        denom = norm_a * norm_b

        gram = torch.einsum("...id,...jd->...ij", fa, fb)  # (..., 4, 4)
        rows = _ROWS_S4_TENSOR.to(device=gram.device)
        cols = _PERMS_S4_TENSOR.to(device=gram.device)
        perm_dots = gram[..., rows, cols].sum(dim=-1)  # (..., 24)
        best_dot = perm_dots.max(dim=-1).values
        sim = best_dot / denom

    return sim.squeeze(0) if unbatched else sim


def pairwise_frame_set_cosine(
    frames_x: torch.Tensor,
    frames_y: torch.Tensor,
    pres_x: Optional[torch.Tensor] = None,
    pres_y: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute `(N, M)` exact `S_4`-invariant frame-set cosine matrix between two batches."""
    dev_type = frames_x.device.type
    with _fp32_autocast_ctx(dev_type):
        fx = _apply_optional_presence_mask(frames_x.float(), pres_x)
        fy = _apply_optional_presence_mask(frames_y.float(), pres_y)

        nx = fx.flatten(start_dim=-2).norm(p=2, dim=-1).clamp(min=eps).view(-1, 1, 1)
        ny = fy.flatten(start_dim=-2).norm(p=2, dim=-1).clamp(min=eps).view(-1, 1, 1)
        ux = fx / nx
        uy = fy / ny

        gram_all = torch.einsum("nid,mjd->nmij", ux, uy)  # (N, M, 4, 4)
        rows = _ROWS_S4_TENSOR.to(device=gram_all.device)
        cols = _PERMS_S4_TENSOR.to(device=gram_all.device)
        perm_dots = gram_all[:, :, rows, cols].sum(dim=-1)  # (N, M, 24)
        return perm_dots.max(dim=-1).values


# ---------------------------------------------------------------------------
# MPS-Safe Clause-Segmented RoPE Execution Helpers
# ---------------------------------------------------------------------------


def build_clause_segmentation(
    x: torch.Tensor,
    attention_mask: torch.Tensor,
    clause_delim_ids: Sequence[int] = DEFAULT_CLAUSE_DELIM_IDS,
    terminal_punct_ids: Sequence[int] = DEFAULT_TERMINAL_PUNCT_IDS,
    vocab_size: int = 8000,
) -> Dict[str, torch.Tensor]:
    """Segment token IDs `(B, L)` into independent clause phases separated by `;` / `；`.

    Excludes clause delimiters (`;`, `；`), sentence-final punctuation (`.`, `。`, `!`, `?`), and
    clause-boundary whitespace (e.g. the separator space in English `"; "`) from intra-clause
    attention keys so `Clause1 ； Clause2 。` and `Clause2 ； Clause1 。` (and EN `; `) yield
    bit-identical relative RoPE neighborhoods for both `Clause1` and `Clause2`.
    """
    bsz, seq_len = x.shape
    valid = attention_mask > 0

    is_delim = torch.zeros_like(valid)
    for did in clause_delim_ids:
        if 0 <= int(did) < int(vocab_size):
            is_delim = is_delim | (x == int(did))
    is_delim = is_delim & valid

    is_term = torch.zeros_like(valid)
    for pid in terminal_punct_ids:
        if 0 <= int(pid) < int(vocab_size):
            is_term = is_term | (x == int(pid))
    is_term = is_term & valid

    clause_id = torch.cumsum(is_delim.to(dtype=torch.long), dim=-1)  # (B, L)

    is_ws = ((x == 32) | (x == 9) | (x == 10)) & valid
    prev_delim_or_bos = torch.ones_like(valid)
    if seq_len > 1:
        prev_delim_or_bos[:, 1:] = is_delim[:, :-1] | (~valid[:, :-1])
    next_delim_or_eos = torch.ones_like(valid)
    if seq_len > 1:
        next_delim_or_eos[:, :-1] = is_delim[:, 1:] | is_term[:, 1:] | (~valid[:, 1:])
    is_boundary_ws = is_ws & (prev_delim_or_bos | next_delim_or_eos)

    content_mask = valid & (~is_delim) & (~is_term) & (~is_boundary_ws)

    has_content = content_mask.any(dim=-1, keepdim=True)
    content_mask = torch.where(has_content, content_mask, valid)
    has_any_valid = content_mask.any(dim=-1, keepdim=True)
    eye_first = torch.zeros_like(content_mask)
    if seq_len > 0:
        eye_first[:, 0] = True
    safe_content = torch.where(has_any_valid, content_mask, eye_first)

    same_clause = clause_id.unsqueeze(2) == clause_id.unsqueeze(1)  # (B, L, L)
    intra_attn = same_clause & safe_content.unsqueeze(1)  # (B, L, L)
    diag = torch.eye(seq_len, device=x.device, dtype=torch.bool).unsqueeze(0).expand(bsz, -1, -1)
    row_has_key = intra_attn.any(dim=-1, keepdim=True)
    intra_attn_safe = torch.where(row_has_key, intra_attn, diag)

    return {
        "valid_mask": valid,
        "is_delim": is_delim,
        "is_term": is_term,
        "content_mask": content_mask,
        "safe_content_mask": safe_content,
        "clause_id": clause_id,
        "intra_attn_4d": intra_attn_safe.unsqueeze(1),  # (B, 1, L, L)
    }


def _run_rope_layer_mps_safe(
    layer: RoPETransformerLayerCUDA,
    x: torch.Tensor,
    attn_mask_4d: torch.Tensor,
) -> torch.Tensor:
    """Execute a `RoPETransformerLayerCUDA` in pure FP32 with `_mps_safe_layernorm` and 4D mask."""
    bsz, seq_len, _ = x.shape
    dev_type = x.device.type
    with _fp32_autocast_ctx(dev_type):
        res = x.float()
        h = _mps_safe_layernorm(layer.norm1, res).float()

        q = layer.query_proj(h.to(layer.query_proj.weight.dtype)).float()
        k = layer.key_proj(h.to(layer.key_proj.weight.dtype)).float()
        v = layer.value_proj(h.to(layer.value_proj.weight.dtype)).float()

        q = q.view(bsz, seq_len, layer.n_heads, layer.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, layer.n_heads, layer.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, layer.n_heads, layer.head_dim).transpose(1, 2)

        q, k = layer.rope(q, k)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (float(layer.head_dim) ** -0.5)
        scores = scores.masked_fill(~attn_mask_4d, -1e9)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        out = layer.out_proj(out.to(layer.out_proj.weight.dtype)).float()
        x_mid = res + out

        h2 = _mps_safe_layernorm(layer.norm2, x_mid).float()
        ff = layer.fc2(F.gelu(layer.fc1(h2.to(layer.fc1.weight.dtype)))).float()
        return (x_mid + ff).to(dtype=x.dtype)


def _apply_rope_at_positions(
    rope: RotaryPositionalEmbeddingsCUDA,
    vec: torch.Tensor,
    pos_idx: torch.Tensor,
) -> torch.Tensor:
    """Rotate `vec` of shape `(B, H, N, D_h)` at explicit integer/float positions `pos_idx (B, N)`."""
    inv_freq = rope.inv_freq.to(device=vec.device, dtype=torch.float32)
    angles = pos_idx.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)  # (B, N, D_h/2)
    emb = torch.cat((angles, angles), dim=-1).unsqueeze(1)  # (B, 1, N, D_h)
    cos = emb.cos()
    sin = emb.sin()
    vf = vec.float()
    d1, d2 = vf.chunk(2, dim=-1)
    v_half = torch.cat((-d2, d1), dim=-1)
    return ((vf * cos) + (v_half * sin)).to(dtype=vec.dtype)


def fit_anchored_procrustes_fp64(
    src_en: torch.Tensor,
    tgt_zh: torch.Tensor,
) -> torch.Tensor:
    """Minimum-chordal-distance Orthogonal Procrustes `min_{R in O(D)} ||src_en @ R - tgt_zh||_F^2`
    in CPU FP64, preserving exact identity behavior on the `(D - r)` unseen orthogonal complement.
    """
    x = src_en.detach().cpu().to(dtype=torch.float64)
    y = tgt_zh.detach().cpu().to(dtype=torch.float64)
    m = x.t() @ y
    u, s, vh = torch.linalg.svd(m, full_matrices=True)
    d = m.shape[0]
    if s.numel() == 0 or float(s[0].item()) <= 1e-12:
        return torch.eye(d, dtype=torch.float64)

    tol = 1e-7 * float(s[0].item())
    r = int((s > tol).sum().item())
    if r >= d:
        return u @ vh

    u_r, u_0 = u[:, :r], u[:, r:]
    vh_r, vh_0 = vh[:r, :], vh[r:, :]
    u_n, _, vh_n = torch.linalg.svd(u_0.t() @ vh_0.t(), full_matrices=True)
    w_star = u_n @ vh_n
    return (u_r @ vh_r) + (u_0 @ w_star @ vh_0)


# ---------------------------------------------------------------------------
# Syntactic Relational Parser (2 Pre-LN RoPE Layers, ZERO `[0, 1]` token_pos)
# ---------------------------------------------------------------------------


class SyntacticRelationalParser(nn.Module):
    """2-layer Pre-LN RoPE Relational Parser mapping contextual tokens to universal role states."""

    def __init__(
        self,
        d_model: int = 1024,
        d_rel: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.10,
        train_token_noise_std: float = 0.04,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_rel = int(d_rel)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.train_token_noise_std = float(train_token_noise_std)

        self.in_norm = nn.LayerNorm(self.d_model)
        self.in_drop = nn.Dropout(float(dropout))
        self.in_proj = nn.Linear(self.d_model, self.d_rel)

        self.layers = nn.ModuleList(
            [RoPETransformerLayerCUDA(self.d_rel, self.n_heads) for _ in range(self.n_layers)]
        )
        self.out_norm = nn.LayerNorm(self.d_rel)

        self.tok_role_head = nn.Sequential(
            nn.Linear(self.d_rel, self.d_rel),
            nn.GELU(),
            nn.Linear(self.d_rel, NUM_TOKEN_ROLES),
        )
        self.clause_head_proj = nn.Sequential(
            nn.Linear(self.d_rel, self.d_rel // 2),
            nn.GELU(),
            nn.Linear(self.d_rel // 2, 1),
        )

        self.register_buffer(
            "role_proj_basis",
            _deterministic_orthonormal_rows(NUM_TOKEN_ROLES, self.d_rel, seed=13305),
            persistent=True,
        )

    def forward(
        self,
        h_tokens: torch.Tensor,
        seg: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        dev_type = h_tokens.device.type
        valid_3d = seg["valid_mask"].unsqueeze(-1)
        content_f = seg["content_mask"].to(dtype=torch.float32)

        with _fp32_autocast_ctx(dev_type):
            h_in = _mps_safe_layernorm(self.in_norm, h_tokens.float()).float()
            if self.training and self.train_token_noise_std > 0.0:
                rms = h_in.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                h_in = h_in + self.train_token_noise_std * rms * torch.randn_like(h_in)
            h_in = self.in_drop(h_in)
            h = self.in_proj(h_in)

            for layer in self.layers:
                h = _run_rope_layer_mps_safe(layer, h, seg["intra_attn_4d"])

            h_rel = _mps_safe_layernorm(self.out_norm, h).float()
            h_rel = torch.where(valid_3d, h_rel, torch.zeros_like(h_rel))

            tok_role_logits = self.tok_role_head(h_rel)
            pred_margin = tok_role_logits[..., ROLE_PRED] - tok_role_logits[..., ROLE_OTHER]
            clause_head_logits = self.clause_head_proj(h_rel).squeeze(-1) + 0.5 * pred_margin
            clause_head_logits = torch.where(
                seg["content_mask"],
                clause_head_logits,
                torch.full_like(clause_head_logits, -12.0),
            )

            role_probs = F.softmax(tok_role_logits, dim=-1)
            role_sem = torch.matmul(role_probs, self.role_proj_basis.to(device=h_rel.device))
            h_rel_unit = F.normalize(h_rel, p=2, dim=-1, eps=1e-8)
            h_role_tok = F.normalize(0.35 * h_rel_unit + 0.65 * role_sem, p=2, dim=-1, eps=1e-8)
            h_role_tok = torch.where(valid_3d, h_role_tok, torch.zeros_like(h_role_tok))

        return {
            "h_rel": h_rel,
            "tok_role_logits": tok_role_logits,
            "clause_head_logits": clause_head_logits,
            "h_role_tok": h_role_tok,
            "content_float": content_f,
        }


# ---------------------------------------------------------------------------
# Clause-Permutation-Invariant RoleFramePooler (Frozen PCA W_concept + BCE Pol)
# ---------------------------------------------------------------------------


class RoleFramePooler(nn.Module):
    """Multi-event Chomskyan Role-Frame Pooler separating syntax routing from frozen concept space.

    Bug Fix 1 & Bug Fix 2 (Task 133):
      1) Problem Solved:
         (a) Trainable `en_to_zh_delta (1024x1024)` + trainable `W_concept` overfitted the 112
             training concepts and rotated unseen `#132` words & shared ASCII tags out of alignment,
             while pooling `L6` `h_tokens_frozen` suffered cross-argument self-attention smearing.
         (b) `frame_polarity = tanh(raw_logit)` supervised only via `smooth_l1_loss` on `tanh`
             saturated English negations on the wrong sign (`sech^2 -> 0`, stuck at `0.1357`),
             aggravated by `sigmoid(0)=0.5` saturating `clamp(-8, 8)` on 45-char English clauses.
      2) Resolution Logic:
         (a) Delete `en_to_zh_delta` completely and register `W_concept_weight (64, z_dim)` +
             `mu_zh_span (z_dim,)` + `mu_en_span (z_dim,)` as **frozen buffers** (`requires_grad=False`)
             calibrated via PCA/SVD on centered frozen `P1 v3` `z_god` vectors of isolated phrases;
             accept Pass-2 isolated constituent `z_god` concept vectors with a lightweight
             straight-through gradient bridge for `role_attn`.
         (b) Initialize `pol_op_gate.bias = -2.5` (sparse negation operator gate), add clause
             max-pooled negation features + Pre-LN normalization, and expose raw pre-`tanh`
             `frame_polarity_logits` (`frame_polarity = tanh(0.5 * logit)`) for non-vanishing
             `BCEWithLogitsLoss` supervision.
      3) Subsequent Development Caveats:
         Never unfreeze `W_concept_weight` on small synthetic datasets (<10k concepts); update it
         only via `calibrate_crosslingual_concept_space` (which invalidates `_span_concept_cache`).
    """

    def __init__(
        self,
        d_model: int = 1024,
        z_span_dim: int = 1024,
        d_rel: int = 256,
        num_frames: int = NUM_EVENT_FRAMES,
        concept_dim: int = CONCEPT_SLOT_DIM,
        arg2_dim: int = ARG2_SLOT_DIM,
        role_attn_heads: int = 4,
        local_head_radius: int = 4,
        pol_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.z_span_dim = int(z_span_dim)
        self.d_rel = int(d_rel)
        self.num_frames = int(num_frames)
        self.concept_dim = int(concept_dim)
        self.arg2_dim = int(arg2_dim)
        self.role_attn_heads = int(role_attn_heads)
        self.head_dim = self.d_rel // self.role_attn_heads
        self.local_head_radius = int(local_head_radius)
        self.pol_scale = float(pol_scale)

        if self.d_rel % self.role_attn_heads != 0:
            raise ValueError(
                f"d_rel ({self.d_rel}) must be divisible by role_attn_heads ({self.role_attn_heads})"
            )

        self.num_bound_roles = 4
        self.role_q = nn.Linear(self.d_rel, self.num_bound_roles * self.d_rel, bias=False)
        self.role_k = nn.Linear(self.d_rel, self.num_bound_roles * self.d_rel, bias=False)
        self.role_rope = RotaryPositionalEmbeddingsCUDA(self.head_dim)

        self.rel_dir_proj = nn.Sequential(
            nn.Linear(self.d_rel, self.d_rel // 2),
            nn.SiLU(),
            nn.Linear(self.d_rel // 2, self.num_bound_roles * 3),
        )
        self.role_logit_prior_scale = nn.Parameter(
            torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.float32)
        )

        # Frozen PCA/SVD cross-lingual concept projection buffer `W_concept_weight (64, z_span_dim)`
        init_w_span = self._build_orthonormal_proj(self.concept_dim, self.z_span_dim, seed=13307)
        init_w_tok = self._build_orthonormal_proj(self.concept_dim, self.d_model, seed=13309)
        self.register_buffer("W_concept_weight", init_w_span, persistent=True)
        self.register_buffer("tok_ste_proj", init_w_tok, persistent=True)

        self.register_buffer(
            "mu_zh_span", torch.zeros(self.z_span_dim, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "mu_en_span", torch.zeros(self.z_span_dim, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "mu_zh_tok", torch.zeros(self.d_model, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "mu_en_tok", torch.zeros(self.d_model, dtype=torch.float32), persistent=True
        )

        # Non-saturating Compositional Polarity Head (attention + sparse gated sum + clause max)
        half_rel = self.d_rel // 2
        self.pol_q = nn.Linear(self.d_rel, half_rel, bias=False)
        self.pol_k = nn.Linear(self.d_rel, half_rel, bias=False)
        self.pol_tok_bias = nn.Linear(self.d_rel, 1)
        self.pol_op_gate = nn.Linear(self.d_rel, half_rel)
        self.pol_op_val = nn.Linear(self.d_rel, half_rel)
        self.pol_max_proj = nn.Linear(self.d_rel, half_rel)
        nn.init.constant_(self.pol_op_gate.bias, -2.5)

        pol_feat_dim = self.d_rel + self.d_rel + half_rel + half_rel
        self.pol_in_norm = nn.LayerNorm(pol_feat_dim)
        self.pol_mlp = nn.Sequential(
            nn.Linear(pol_feat_dim, self.d_rel),
            nn.GELU(),
            nn.Linear(self.d_rel, half_rel),
            nn.GELU(),
            nn.Linear(half_rel, 1),
        )

        u_pol = _deterministic_orthonormal_rows(1, POL_VEC_DIM, seed=13314).squeeze(0)
        w_canon = _deterministic_orthonormal_rows(1, 3 * self.concept_dim, seed=13319).squeeze(0)
        self.register_buffer("u_pol", F.normalize(u_pol, p=2, dim=-1), persistent=True)
        self.register_buffer("w_canon", F.normalize(w_canon, p=2, dim=-1), persistent=True)

    @staticmethod
    def _build_orthonormal_proj(out_dim: int, in_dim: int, seed: int) -> torch.Tensor:
        if in_dim >= out_dim:
            return _deterministic_orthonormal_rows(out_dim, in_dim, seed=seed)
        cols = _deterministic_orthonormal_rows(in_dim, out_dim, seed=seed)
        return cols.t().contiguous()

    def project_isolated_span_zgod(
        self,
        span_z_god: torch.Tensor,
        is_zh_span: torch.Tensor,
    ) -> torch.Tensor:
        """Center unit-normalized frozen `P1 v3` `z_god (M, z_span_dim)` by `mu_{zh,en}_span`
        and project through frozen PCA/SVD `W_concept_weight -> (M, 64)` unit concept vectors.
        """
        dev_type = span_z_god.device.type
        with _fp32_autocast_ctx(dev_type):
            z_u = F.normalize(span_z_god.float(), p=2, dim=-1, eps=1e-8)
            mu_zh = self.mu_zh_span.to(device=z_u.device, dtype=torch.float32)
            mu_en = self.mu_en_span.to(device=z_u.device, dtype=torch.float32)
            mu = torch.where(is_zh_span.unsqueeze(-1), mu_zh, mu_en)
            z_c = F.normalize(z_u - mu, p=2, dim=-1, eps=1e-8)
            w = self.W_concept_weight.to(device=z_u.device, dtype=torch.float32)
            return F.normalize(F.linear(z_c, w), p=2, dim=-1, eps=1e-8)

    def _compute_soft_ste_concepts(
        self,
        role_attn: torch.Tensor,
        h_tokens_src: torch.Tensor,
        x_ids: torch.Tensor,
        clause_id: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Lightweight soft token-pooled `64-D` concepts providing straight-through `role_attn` grads."""
        dev_type = h_tokens_src.device.type
        with _fp32_autocast_ctx(dev_type):
            is_non_ascii = (x_ids >= 128) & valid_mask
            same_c = clause_id.unsqueeze(2) == clause_id.unsqueeze(1)
            clause_is_zh = (same_c & is_non_ascii.unsqueeze(1)).any(dim=-1)
            mu_zh = self.mu_zh_tok.to(device=h_tokens_src.device, dtype=torch.float32)
            mu_en = self.mu_en_tok.to(device=h_tokens_src.device, dtype=torch.float32)
            mu_t = torch.where(clause_is_zh.unsqueeze(-1), mu_zh, mu_en)
            h_u = F.normalize(h_tokens_src.float() - mu_t, p=2, dim=-1, eps=1e-8)
            h_u = torch.where(valid_mask.unsqueeze(-1), h_u, torch.zeros_like(h_u))
            w_tok = self.tok_ste_proj.to(device=h_u.device, dtype=torch.float32)
            tok_64 = F.linear(h_u, w_tok)
            pooled = torch.einsum("bkrl,bld->bkrd", role_attn, tok_64)
            return F.normalize(pooled, p=2, dim=-1, eps=1e-8)

    def route_syntax(
        self,
        h_rel: torch.Tensor,
        tok_role_logits: torch.Tensor,
        clause_head_logits: torch.Tensor,
        seg: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Step A (Event-Head Selection) + Step B1 (Role Attention & Non-Saturating Polarity)."""
        bsz, seq_len, _ = h_rel.shape
        dev_type = h_rel.device.type
        content_mask = seg["content_mask"]
        clause_id = seg["clause_id"]

        with _fp32_autocast_ctx(dev_type):
            pos_idx = (
                torch.arange(seq_len, device=h_rel.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            salience = torch.sigmoid(clause_head_logits.float()) * content_mask.float()
            rem = salience

            q_anchors: List[torch.Tensor] = []
            peak_indices: List[torch.Tensor] = []
            sel_clauses: List[torch.Tensor] = []
            pres_list: List[torch.Tensor] = []

            for _k in range(self.num_frames):
                has_rem = (rem > 1e-7).any(dim=-1)
                t_k = rem.argmax(dim=-1)
                c_k = clause_id.gather(1, t_k.unsqueeze(1)).squeeze(1)

                in_clause_k = content_mask & (clause_id == c_k.unsqueeze(1))
                dist = (pos_idx - t_k.unsqueeze(1)).abs()
                local_win = in_clause_k & (dist <= self.local_head_radius)
                win_has_any = local_win.any(dim=-1, keepdim=True)
                safe_win = torch.where(win_has_any, local_win, seg["safe_content_mask"])

                head_scores = clause_head_logits.float() - 0.25 * (dist.float() ** 2)
                head_scores = head_scores.masked_fill(~safe_win, -1e9)
                w_head = F.softmax(head_scores, dim=-1)

                q_k = torch.einsum("bl,bld->bd", w_head, h_rel.float())
                s_k = torch.einsum("bl,bl->b", w_head, torch.sigmoid(clause_head_logits.float()))
                g_k = torch.where(has_rem, (0.25 + 0.75 * s_k).clamp(0.0, 1.0), torch.zeros_like(s_k))

                q_anchors.append(q_k)
                peak_indices.append(t_k)
                sel_clauses.append(c_k)
                pres_list.append(g_k)

                rem = rem.masked_fill(in_clause_k, 0.0)

            q_stack = torch.stack(q_anchors, dim=1)  # (B, K_e, d_rel)
            t_stack = torch.stack(peak_indices, dim=1)  # (B, K_e)
            c_stack = torch.stack(sel_clauses, dim=1)  # (B, K_e)
            frame_presence = torch.stack(pres_list, dim=1)  # (B, K_e)
            active_frame_mask = frame_presence > 1e-6  # (B, K_e)

            same_clause_kl = content_mask.unsqueeze(1) & (
                clause_id.unsqueeze(1) == c_stack.unsqueeze(2)
            )  # (B, K_e, L)
            clause_has_tok = same_clause_kl.any(dim=-1, keepdim=True)
            fallback_tok = seg["safe_content_mask"].unsqueeze(1).expand(-1, self.num_frames, -1)
            safe_clause_kl = torch.where(clause_has_tok, same_clause_kl, fallback_tok)

            n_rh = self.num_bound_roles * self.role_attn_heads
            q_all = (
                self.role_q(q_stack)
                .view(bsz, self.num_frames, n_rh, self.head_dim)
                .permute(0, 2, 1, 3)
            )
            k_all = (
                self.role_k(h_rel.float())
                .view(bsz, seq_len, n_rh, self.head_dim)
                .permute(0, 2, 1, 3)
            )

            q_rot = _apply_rope_at_positions(self.role_rope, q_all, t_stack)
            k_rot = _apply_rope_at_positions(self.role_rope, k_all, pos_idx)

            qk_scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * (
                float(self.head_dim) ** -0.5
            )
            qk_scores = (
                qk_scores.view(
                    bsz, self.num_bound_roles, self.role_attn_heads, self.num_frames, seq_len
                )
                .mean(dim=2)
                .permute(0, 2, 1, 3)
            )  # (B, K_e, 4, L)

            rel_delta = (pos_idx.unsqueeze(1) - t_stack.unsqueeze(2)).float()
            dir_feats = torch.stack(
                [(rel_delta < -0.5).float(), (rel_delta.abs() <= 2.5).float(), (rel_delta > 0.5).float()],
                dim=-1,
            )
            dir_weights = self.rel_dir_proj(q_stack).view(
                bsz, self.num_frames, self.num_bound_roles, 3
            )
            dir_bias = torch.einsum("bklc,bkrc->bkrl", dir_feats, dir_weights)

            role_margins = (
                tok_role_logits[..., 1:5].float() - tok_role_logits[..., 0:1].float()
            ).permute(0, 2, 1).unsqueeze(1)
            prior_scale = self.role_logit_prior_scale.float().clamp(min=0.1, max=8.0).view(1, 1, 4, 1)

            role_scores = qk_scores + dir_bias + prior_scale * role_margins
            role_scores = role_scores.masked_fill(~safe_clause_kl.unsqueeze(2), -1e9)
            role_attn = F.softmax(role_scores, dim=-1) * active_frame_mask.float().unsqueeze(-1).unsqueeze(-1)

            tok_role_probs = F.softmax(tok_role_logits.float(), dim=-1)
            arg2_mass = (tok_role_probs[..., ROLE_ARG2].unsqueeze(1) * same_clause_kl.float()).sum(dim=-1)
            arg2_presence = frame_presence * (arg2_mass / (arg2_mass + 0.5))

            # Non-saturating Compositional Polarity (`frame_polarity_logits` + `tanh(0.5 * logit)`)
            pq = self.pol_q(q_stack)
            pk = self.pol_k(h_rel.float())
            pol_attn_scores = torch.einsum("bkd,bld->bkl", pq, pk) * (float(pq.shape[-1]) ** -0.5)
            pol_attn_scores = pol_attn_scores + self.pol_tok_bias(h_rel.float()).squeeze(-1).unsqueeze(1)
            pol_attn_scores = pol_attn_scores.masked_fill(~safe_clause_kl, -1e9)
            pol_attn = F.softmax(pol_attn_scores, dim=-1)
            u_pol_ctx = torch.einsum("bkl,bld->bkd", pol_attn, h_rel.float())

            op_tok = torch.sigmoid(self.pol_op_gate(h_rel.float())) * self.pol_op_val(h_rel.float())
            op_clause_sum = torch.einsum("bkl,bld->bkd", same_clause_kl.float(), op_tok).clamp(-16.0, 16.0)

            max_tok_feat = self.pol_max_proj(h_rel.float()).unsqueeze(1).expand(-1, self.num_frames, -1, -1)
            max_tok_masked = max_tok_feat.masked_fill(~safe_clause_kl.unsqueeze(-1), -1e4)
            op_clause_max = max_tok_masked.max(dim=2).values
            op_clause_max = torch.where(
                active_frame_mask.unsqueeze(-1), op_clause_max, torch.zeros_like(op_clause_max)
            )

            pol_raw_in = torch.cat([q_stack, u_pol_ctx, op_clause_sum, op_clause_max], dim=-1)
            pol_norm_in = _mps_safe_layernorm(self.pol_in_norm, pol_raw_in).float()
            raw_pol_logits = self.pol_mlp(pol_norm_in).squeeze(-1)
            raw_pol_logits = torch.where(
                active_frame_mask, raw_pol_logits, torch.zeros_like(raw_pol_logits)
            )
            frame_polarity = torch.tanh(0.5 * raw_pol_logits) * active_frame_mask.float()

        return {
            "frame_presence": frame_presence,
            "active_frame_mask": active_frame_mask,
            "arg2_presence": arg2_presence,
            "role_attn": role_attn,
            "selected_clause_ids": c_stack,
            "selected_peak_indices": t_stack,
            "same_clause_kl": same_clause_kl,
            "frame_polarity_logits": raw_pol_logits,
            "frame_polarity": frame_polarity,
        }

    def assemble_and_sort_frames(
        self,
        routed: Dict[str, torch.Tensor],
        bound_concepts_64: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Step C: Assemble `256-D` frames from `bound_concepts_64 (B, 4, 4, 64)` & canonical sort."""
        bsz = bound_concepts_64.shape[0]
        dev_type = bound_concepts_64.device.type

        with _fp32_autocast_ctx(dev_type):
            frame_presence = routed["frame_presence"]
            active_frame_mask = routed["active_frame_mask"]
            arg2_presence = routed["arg2_presence"]
            frame_polarity = routed["frame_polarity"]
            raw_pol_logits = routed["frame_polarity_logits"]

            pred_vec = F.normalize(bound_concepts_64[:, :, 0, :], p=2, dim=-1, eps=1e-8)
            arg0_vec = F.normalize(bound_concepts_64[:, :, 1, :], p=2, dim=-1, eps=1e-8)
            arg1_vec = F.normalize(bound_concepts_64[:, :, 2, :], p=2, dim=-1, eps=1e-8)
            arg2_vec = F.normalize(
                bound_concepts_64[:, :, 3, : self.arg2_dim], p=2, dim=-1, eps=1e-8
            )

            g_3d = frame_presence.unsqueeze(-1)
            g_arg2_3d = arg2_presence.unsqueeze(-1)
            pol_axis = self.u_pol.to(device=pred_vec.device, dtype=torch.float32).view(
                1, 1, POL_VEC_DIM
            )
            pol_vec_14 = self.pol_scale * frame_polarity.unsqueeze(-1) * pol_axis
            pol_meta_16 = torch.cat([pol_vec_14, g_3d, g_arg2_3d], dim=-1)

            frames = torch.cat(
                [
                    g_3d * pred_vec,
                    g_3d * arg0_vec,
                    g_3d * arg1_vec,
                    g_arg2_3d * arg2_vec,
                    g_3d * pol_meta_16,
                ],
                dim=-1,
            )  # (B, 4, 256)
            frames = torch.where(active_frame_mask.unsqueeze(-1), frames, torch.zeros_like(frames))

            core_192 = F.normalize(frames[:, :, : 3 * self.concept_dim], p=2, dim=-1, eps=1e-8)
            canon_proj = torch.matmul(
                core_192, self.w_canon.to(device=frames.device, dtype=torch.float32)
            )
            slot_tiebreak = (
                torch.arange(self.num_frames, device=frames.device, dtype=torch.float32).unsqueeze(0)
                * 1e-3
            )
            sort_scores = torch.where(
                frame_presence >= 0.25,
                canon_proj,
                torch.full_like(canon_proj, -1e4) - slot_tiebreak,
            )
            sort_order = torch.argsort(sort_scores, dim=-1, descending=True)

            frames_sorted = frames.gather(1, sort_order.unsqueeze(-1).expand(-1, -1, FRAME_DIM))
            frame_presence_sorted = frame_presence.gather(1, sort_order)
            frame_polarity_sorted = frame_polarity.gather(1, sort_order)
            frame_polarity_logits_sorted = raw_pol_logits.gather(1, sort_order)
            z_ug_1024 = F.normalize(frames_sorted.reshape(bsz, UG_FLAT_DIM), p=2, dim=-1, eps=1e-8)

        return {
            "z_ug_1024": z_ug_1024,
            "frames": frames,
            "frames_sorted": frames_sorted,
            "frame_presence": frame_presence,
            "frame_presence_sorted": frame_presence_sorted,
            "frame_polarity": frame_polarity,
            "frame_polarity_sorted": frame_polarity_sorted,
            "frame_polarity_logits": raw_pol_logits,
            "frame_polarity_logits_sorted": frame_polarity_logits_sorted,
            "arg2_presence": arg2_presence,
            "role_attn": routed["role_attn"],
            "selected_clause_ids": routed["selected_clause_ids"],
            "selected_peak_indices": routed["selected_peak_indices"],
            "sort_order": sort_order,
        }

    def forward(
        self,
        h_rel: torch.Tensor,
        tok_role_logits: torch.Tensor,
        clause_head_logits: torch.Tensor,
        h_tokens_concept_src: torch.Tensor,
        x_ids: torch.Tensor,
        seg: Dict[str, torch.Tensor],
        isolated_concepts_64: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        routed = self.route_syntax(h_rel, tok_role_logits, clause_head_logits, seg)
        soft_64 = self._compute_soft_ste_concepts(
            routed["role_attn"],
            h_tokens_concept_src,
            x_ids=x_ids,
            clause_id=seg["clause_id"],
            valid_mask=seg["valid_mask"],
        )
        if isolated_concepts_64 is not None:
            iso_64 = isolated_concepts_64.to(device=soft_64.device, dtype=soft_64.dtype)
            if torch.is_grad_enabled():
                bound_64 = iso_64 + (soft_64 - soft_64.detach())
            else:
                bound_64 = iso_64
        else:
            bound_64 = soft_64
        return self.assemble_and_sort_frames(routed, bound_64)


# ---------------------------------------------------------------------------
# P1UGRoleFrameEncoder: Two-Pass Constituent Isolation + Tier-2 Freeze (#081)
# ---------------------------------------------------------------------------


def _trim_ascii_spaces(seq: List[int]) -> List[int]:
    if not seq:
        return seq
    lo = 0
    hi = len(seq)
    while lo < hi and seq[lo] == 32:
        lo += 1
    while hi > lo and seq[hi - 1] == 32:
        hi -= 1
    return seq[lo:hi] if lo < hi else seq[:1]


class P1UGRoleFrameEncoder(nn.Module):
    """Phase 1 UG Role-Frame Encoder with Two-Pass Chomskyan Constituent Isolation."""

    def __init__(
        self,
        backbone: HolographicCharEncoderV3CUDA,
        unfreeze_top_layers: int = 2,
        d_rel: int = 256,
        rel_heads: int = 4,
        rel_layers: int = 2,
        num_frames: int = NUM_EVENT_FRAMES,
        dropout: float = 0.10,
        max_span_len: int = 32,
        clause_delim_ids: Sequence[int] = DEFAULT_CLAUSE_DELIM_IDS,
        terminal_punct_ids: Sequence[int] = DEFAULT_TERMINAL_PUNCT_IDS,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_layers = int(backbone.n_layers)
        self.d_model = int(backbone.d_model)
        self.z_span_dim = int(backbone.z_dim)
        self.d_sub = int(backbone.d_sub)
        self.vocab_size = int(backbone.vocab_size)
        self.pad_token_id = int(backbone.pad_token_id)
        self.z_dim = UG_FLAT_DIM
        self.max_span_len = int(max_span_len)

        self.unfreeze_top_layers = max(0, min(int(unfreeze_top_layers), self.n_layers))
        self.n_freeze = self.n_layers - self.unfreeze_top_layers
        self.clause_delim_ids = tuple(int(i) for i in clause_delim_ids)
        self.terminal_punct_ids = tuple(int(i) for i in terminal_punct_ids)

        # Frozen snapshot of top layers + final_ln so pristine `P1 v3` `z_god` & `h_sub` stay exact
        self.frozen_top_layers = nn.ModuleList(
            [copy.deepcopy(self.backbone.layers[i]) for i in range(self.n_freeze, self.n_layers)]
        )
        self.frozen_final_ln = copy.deepcopy(self.backbone.final_ln)

        self._apply_tier2_freeze()

        self.relational_parser = SyntacticRelationalParser(
            d_model=self.d_model,
            d_rel=d_rel,
            n_heads=rel_heads,
            n_layers=rel_layers,
            dropout=dropout,
        )
        self.role_frame_pooler = RoleFramePooler(
            d_model=self.d_model,
            z_span_dim=self.z_span_dim,
            d_rel=d_rel,
            num_frames=num_frames,
        )

        # Pure-function cache mapping `tuple(span_token_ids) -> CPU FP32 (64,) concept unit vector`
        # (valid because `tok_emb`, `layers[0..n_freeze-1]`, `frozen_top_layers`, `frozen_final_ln`,
        # `holo_pooler`, `mu_{zh,en}_span`, and `W_concept_weight` are all 100% frozen!).
        self._span_concept_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

        def _clear_cache_hook(_mod: nn.Module, _inc: Any) -> None:
            self._span_concept_cache.clear()

        self.register_load_state_dict_post_hook(_clear_cache_hook)

    def clear_span_concept_cache(self) -> None:
        self._span_concept_cache.clear()

    def _apply_tier2_freeze(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        for idx in range(self.n_freeze, self.n_layers):
            for p in self.backbone.layers[idx].parameters():
                p.requires_grad_(True)

        if self.unfreeze_top_layers > 0:
            for p in self.backbone.final_ln.parameters():
                p.requires_grad_(True)

        for p in self.frozen_top_layers.parameters():
            p.requires_grad_(False)
        for p in self.frozen_final_ln.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "P1UGRoleFrameEncoder":
        super().train(mode)
        self.backbone.tok_emb.eval()
        for idx in range(self.n_freeze):
            self.backbone.layers[idx].eval()
        self.backbone.holo_pooler.eval()
        self.backbone.char_subspace_proj.eval()
        self.frozen_top_layers.eval()
        self.frozen_final_ln.eval()
        return self

    def get_config(self) -> Dict[str, Any]:
        cfg = dict(self.backbone.get_config())
        cfg.update(
            {
                "ug_version": "p1_ug_role_frame_two_pass_133",
                "n_freeze": self.n_freeze,
                "unfreeze_top_layers": self.unfreeze_top_layers,
                "d_rel": self.relational_parser.d_rel,
                "rel_heads": self.relational_parser.n_heads,
                "rel_layers": self.relational_parser.n_layers,
                "num_frames": self.role_frame_pooler.num_frames,
                "frame_dim": FRAME_DIM,
                "ug_flat_dim": UG_FLAT_DIM,
                "w_concept_frozen": True,
            }
        )
        return cfg

    @torch.no_grad()
    def encode_frozen_p1v3_span_zgod(
        self,
        span_ids: torch.Tensor,
        span_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode isolated constituent token sequences `(M, L_s)` left-aligned at index `0`
        through pristine frozen `P1 v3` (`L0..L_freeze + frozen_top_layers + holo_pooler -> z_god`).
        """
        mask = self.backbone._resolve_attention_mask(span_ids, span_mask)
        bsz, seq_len = span_ids.shape
        valid_key = (mask > 0).view(bsz, 1, 1, seq_len)
        has_any = valid_key.any(dim=-1, keepdim=True)
        full_4d = torch.where(has_any, valid_key, torch.ones_like(valid_key)).expand(
            bsz, 1, seq_len, seq_len
        )
        valid_3d = (mask > 0).unsqueeze(-1)

        with _fp32_autocast_ctx(span_ids.device.type):
            h = self.backbone.get_normalized_embeddings(span_ids).float()
            for idx in range(self.n_freeze):
                h = _run_rope_layer_mps_safe(self.backbone.layers[idx], h, full_4d)
            for flayer in self.frozen_top_layers:
                h = _run_rope_layer_mps_safe(flayer, h, full_4d)
            h = _mps_safe_layernorm(self.frozen_final_ln, h).float()
            h = torch.where(valid_3d, h, torch.zeros_like(h))
            z_god, _ = self.backbone.holo_pooler(h, mask, return_slot_info=False)
            return z_god.float()

    @torch.no_grad()
    def embed_span_id_sequences(
        self,
        span_seqs: Sequence[Sequence[int]],
        device: torch.device,
        batch_size: int = 256,
    ) -> torch.Tensor:
        """Embed a list of raw token-ID spans into `(N, 64)` unit concept vectors via `_span_concept_cache`."""
        if not span_seqs:
            return torch.zeros((0, CONCEPT_SLOT_DIM), device=device, dtype=torch.float32)

        pad_id = self.pad_token_id
        keys: List[Tuple[int, ...]] = []
        missing_keys: List[Tuple[int, ...]] = []
        missing_set = set()

        for seq in span_seqs:
            trimmed = _trim_ascii_spaces([int(t) for t in seq if int(t) != pad_id])[: self.max_span_len]
            key = tuple(trimmed)
            keys.append(key)
            if key and key not in self._span_concept_cache and key not in missing_set:
                missing_set.add(key)
                missing_keys.append(key)

        if missing_keys:
            if len(self._span_concept_cache) > 32768:
                self._span_concept_cache.clear()
                missing_keys = list(dict.fromkeys(k for k in keys if k))

            max_l = max((len(k) for k in missing_keys), default=1)
            packed = torch.full((len(missing_keys), max_l), pad_id, dtype=torch.long)
            is_zh_list: List[bool] = []
            for i, k_tup in enumerate(missing_keys):
                packed[i, : len(k_tup)] = torch.tensor(k_tup, dtype=torch.long)
                is_zh_list.append(any(tid >= 128 for tid in k_tup))

            is_zh_all = torch.tensor(is_zh_list, dtype=torch.bool)
            nb = device.type == "cuda"
            for s in range(0, len(missing_keys), batch_size):
                e = min(s + batch_size, len(missing_keys))
                b_ids = packed[s:e].to(device=device, non_blocking=nb)
                b_mask = (b_ids != pad_id).float()
                b_zgod = self.encode_frozen_p1v3_span_zgod(b_ids, b_mask)
                b_c64 = self.role_frame_pooler.project_isolated_span_zgod(
                    b_zgod, is_zh_all[s:e].to(device=device)
                ).detach().float().cpu()
                for loc_i, k_tup in enumerate(missing_keys[s:e]):
                    self._span_concept_cache[k_tup] = b_c64[loc_i]

        zero_c = torch.zeros(CONCEPT_SLOT_DIM, dtype=torch.float32)
        out_cpu = torch.stack(
            [self._span_concept_cache.get(k, zero_c) if k else zero_c for k in keys],
            dim=0,
        )
        return out_cpu.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def _extract_and_embed_constituents_pass2(
        self,
        x_ids: torch.Tensor,
        tok_role_logits: torch.Tensor,
        routed: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Pass 2: Extract active `(b, k, r)` constituent token spans, re-origin at `0`, & embed."""
        bsz, _seq_len = x_ids.shape
        n_frames = self.role_frame_pooler.num_frames
        x_cpu = x_ids.detach().cpu()
        pred_roles_cpu = tok_role_logits.detach().argmax(dim=-1).cpu()  # (B, L)
        same_cl_cpu = routed["same_clause_kl"].detach().cpu()  # (B, K_e, L)
        f_act_cpu = routed["active_frame_mask"].detach().cpu()  # (B, K_e)
        arg2_pres_cpu = routed["arg2_presence"].detach().cpu()  # (B, K_e)
        attn_cpu = routed["role_attn"].detach().cpu()  # (B, K_e, 4, L)

        span_queries: List[List[int]] = []
        coords: List[Tuple[int, int, int]] = []
        role_ids_target = (ROLE_PRED, ROLE_ARG0, ROLE_ARG1, ROLE_ARG2)

        for b in range(bsz):
            x_row = x_cpu[b].tolist()
            pr_row = pred_roles_cpu[b]
            for k in range(n_frames):
                if not bool(f_act_cpu[b, k].item()):
                    continue
                in_cl = same_cl_cpu[b, k]
                if not bool(in_cl.any().item()):
                    continue
                for r_slot, r_tok_id in enumerate(role_ids_target):
                    sel_mask = in_cl & (pr_row == r_tok_id)
                    if bool(sel_mask.any().item()):
                        idxs = torch.nonzero(sel_mask, as_tuple=False).view(-1).tolist()
                    elif r_slot == 3:
                        # Optional ARG2: leave zero if absent
                        if float(arg2_pres_cpu[b, k].item()) <= 0.15:
                            continue
                        scores = attn_cpu[b, k, r_slot].masked_fill(~in_cl, -1e9)
                        k_top = min(2, int(in_cl.sum().item()))
                        idxs = sorted(torch.topk(scores, k=k_top).indices.tolist())
                    else:
                        # Mandatory core role fallback: top-3 attention tokens in left-to-right order
                        scores = attn_cpu[b, k, r_slot].masked_fill(~in_cl, -1e9)
                        k_top = min(3, int(in_cl.sum().item()))
                        idxs = sorted(torch.topk(scores, k=k_top).indices.tolist())

                    span_toks = _trim_ascii_spaces([x_row[idx] for idx in idxs])[: self.max_span_len]
                    if span_toks:
                        span_queries.append(span_toks)
                        coords.append((b, k, r_slot))

        out_64 = torch.zeros(
            (bsz, n_frames, 4, CONCEPT_SLOT_DIM),
            device=x_ids.device,
            dtype=torch.float32,
        )
        if not span_queries:
            return out_64

        embedded = self.embed_span_id_sequences(span_queries, device=x_ids.device)
        out_cpu = torch.zeros((bsz, n_frames, 4, CONCEPT_SLOT_DIM), dtype=torch.float32)
        emb_cpu = embedded.detach().cpu()
        for q_idx, (b, k, r_slot) in enumerate(coords):
            out_cpu[b, k, r_slot] = emb_cpu[q_idx]
        return out_cpu.to(device=x_ids.device, dtype=torch.float32)

    @torch.no_grad()
    def calibrate_crosslingual_concept_space(
        self,
        zh_span_zgod: torch.Tensor,
        en_span_zgod: torch.Tensor,
        wild_zh_span_zgod: Optional[torch.Tensor] = None,
        wild_en_span_zgod: Optional[torch.Tensor] = None,
        zh_tok_mean: Optional[torch.Tensor] = None,
        en_tok_mean: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Calibrate frozen `mu_zh_span`, `mu_en_span`, and top-64 PCA/SVD `W_concept_weight`
        from isolated frozen `P1 v3` `z_god` vectors (paired `#133` constituents + optional wild spans).
        """
        self._span_concept_cache.clear()
        dev = self.role_frame_pooler.W_concept_weight.device

        z_u = F.normalize(zh_span_zgod.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
        e_u = F.normalize(en_span_zgod.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)

        mu_z = z_u.mean(dim=0)
        mu_e = e_u.mean(dim=0)
        if wild_zh_span_zgod is not None and wild_zh_span_zgod.size(0) >= 32:
            wz_u = F.normalize(wild_zh_span_zgod.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
            mu_z = 0.70 * mu_z + 0.30 * wz_u.mean(dim=0)
        else:
            wz_u = None
        if wild_en_span_zgod is not None and wild_en_span_zgod.size(0) >= 32:
            we_u = F.normalize(wild_en_span_zgod.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
            mu_e = 0.70 * mu_e + 0.30 * we_u.mean(dim=0)
        else:
            we_u = None

        self.role_frame_pooler.mu_zh_span.copy_(mu_z.to(device=dev, dtype=torch.float32))
        self.role_frame_pooler.mu_en_span.copy_(mu_e.to(device=dev, dtype=torch.float32))

        if zh_tok_mean is not None:
            self.role_frame_pooler.mu_zh_tok.copy_(zh_tok_mean.detach().to(device=dev, dtype=torch.float32))
        if en_tok_mean is not None:
            self.role_frame_pooler.mu_en_tok.copy_(en_tok_mean.detach().to(device=dev, dtype=torch.float32))

        zc = F.normalize(z_u - mu_z.unsqueeze(0), p=2, dim=-1, eps=1e-12)
        ec = F.normalize(e_u - mu_e.unsqueeze(0), p=2, dim=-1, eps=1e-12)
        n_pair = min(zc.size(0), ec.size(0))
        raw_centered_cos = float((zc[:n_pair] * ec[:n_pair]).sum(dim=-1).mean().item())

        # Pure PCA/SVD top-64 orthonormal semantic axes (ZERO trainable delta, ZERO random JL noise!)
        svd_blocks: List[torch.Tensor] = [1.5 * zc, 1.5 * ec]
        if wz_u is not None:
            svd_blocks.append(F.normalize(wz_u - mu_z.unsqueeze(0), p=2, dim=-1, eps=1e-12))
        if we_u is not None:
            svd_blocks.append(F.normalize(we_u - mu_e.unsqueeze(0), p=2, dim=-1, eps=1e-12))

        joint = torch.cat(svd_blocks, dim=0)
        c_dim = self.role_frame_pooler.concept_dim
        if self.z_span_dim >= c_dim:
            _, s_vals, vh = torch.linalg.svd(joint, full_matrices=True)
            w_pca = vh[:c_dim, :].to(device=dev, dtype=torch.float32)
            self.role_frame_pooler.W_concept_weight.copy_(w_pca)
            if self.d_model == self.z_span_dim:
                self.role_frame_pooler.tok_ste_proj.copy_(w_pca)
            total_var = float((s_vals ** 2).sum().item())
            top_var = float((s_vals[:c_dim] ** 2).sum().item())
            explained_var_ratio = top_var / max(total_var, 1e-12)
        else:
            explained_var_ratio = 1.0

        w64 = self.role_frame_pooler.W_concept_weight.detach().cpu().to(torch.float64)
        pz = F.normalize(zc[:n_pair] @ w64.t(), p=2, dim=-1, eps=1e-12)
        pe = F.normalize(ec[:n_pair] @ w64.t(), p=2, dim=-1, eps=1e-12)
        proj_pair_cos = float((pz * pe).sum(dim=-1).mean().item())

        return {
            "raw_centered_span_pair_cos": raw_centered_cos,
            "projected_64d_span_pair_cos": proj_pair_cos,
            "pca_top64_explained_var_ratio": explained_var_ratio,
            "num_paired_spans": int(n_pair),
            "num_wild_zh_spans": int(0 if wz_u is None else wz_u.size(0)),
            "num_wild_en_spans": int(0 if we_u is None else we_u.size(0)),
        }

    def encode_ug(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        compute_hsub: bool = True,
        compute_isolated_concepts: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Run Two-Pass UG Role-Frame forward pass + optional 32-D `h_sub` preservation stream."""
        mask = self.backbone._resolve_attention_mask(x, attention_mask)
        seg = build_clause_segmentation(
            x,
            mask,
            clause_delim_ids=self.clause_delim_ids,
            terminal_punct_ids=self.terminal_punct_ids,
            vocab_size=self.vocab_size,
        )
        valid_3d = seg["valid_mask"].unsqueeze(-1)
        intra_4d = seg["intra_attn_4d"]
        dev_type = x.device.type

        with _fp32_autocast_ctx(dev_type):
            # 1. Frozen bottom layers `L0..L{n_freeze-1}` + frozen top snapshot (no grad!)
            with torch.no_grad():
                h0 = self.backbone.get_normalized_embeddings(x).float()
                h_mid = h0
                for idx in range(self.n_freeze):
                    h_mid = _run_rope_layer_mps_safe(self.backbone.layers[idx], h_mid, intra_4d)

                h_froz = h_mid
                for flayer in self.frozen_top_layers:
                    h_froz = _run_rope_layer_mps_safe(flayer, h_froz, intra_4d)
                h_tokens_frozen = _mps_safe_layernorm(self.frozen_final_ln, h_froz).float()
                h_tokens_frozen = torch.where(valid_3d, h_tokens_frozen, torch.zeros_like(h_tokens_frozen))

            # 2. Unfrozen top layers `L{n_freeze}..L{n_layers-1}` + `final_ln` (with grad!)
            h_act = h_mid.detach()
            if torch.is_grad_enabled() and self.unfreeze_top_layers > 0:
                h_act = h_act.requires_grad_(True)
            for idx in range(self.n_freeze, self.n_layers):
                h_act = _run_rope_layer_mps_safe(self.backbone.layers[idx], h_act, intra_4d)
            h_tokens_active = _mps_safe_layernorm(self.backbone.final_ln, h_act).float()
            h_tokens_active = torch.where(valid_3d, h_tokens_active, torch.zeros_like(h_tokens_active))

            # 3. 32-D vocal-cord `h_sub` preservation stream
            if compute_hsub:
                h_sub_cur = self.backbone._project_char_subspace_from_tokens(
                    h_tokens_active, mask, center=True
                )
                with torch.no_grad():
                    h_sub_frozen = self.backbone._project_char_subspace_from_tokens(
                        h_tokens_frozen, mask, center=True
                    )
            else:
                h_sub_cur = torch.zeros(
                    (x.shape[0], x.shape[1], self.d_sub), device=x.device, dtype=torch.float32
                )
                h_sub_frozen = h_sub_cur

            # 4. Pass 1: Syntactic Relational Parser + Event/Role/Polarity Routing
            rel_out = self.relational_parser(h_tokens_active, seg)
            routed = self.role_frame_pooler.route_syntax(
                rel_out["h_rel"],
                rel_out["tok_role_logits"],
                rel_out["clause_head_logits"],
                seg,
            )

            # 5. Pass 2: Chomskyan Constituent Isolation (`re-origin at 0 -> frozen P1 v3 z_god`)
            soft_64 = self.role_frame_pooler._compute_soft_ste_concepts(
                routed["role_attn"],
                h_tokens_frozen,
                x_ids=x,
                clause_id=seg["clause_id"],
                valid_mask=seg["valid_mask"],
            )
            if compute_isolated_concepts:
                iso_64 = self._extract_and_embed_constituents_pass2(
                    x, rel_out["tok_role_logits"], routed
                )
                if torch.is_grad_enabled():
                    bound_64 = iso_64 + (soft_64 - soft_64.detach())
                else:
                    bound_64 = iso_64
            else:
                bound_64 = soft_64

            pool_out = self.role_frame_pooler.assemble_and_sort_frames(routed, bound_64)

        return {
            **pool_out,
            "tok_role_logits": rel_out["tok_role_logits"],
            "clause_head_logits": rel_out["clause_head_logits"],
            "h_rel": rel_out["h_rel"],
            "h_role_tok": rel_out["h_role_tok"],
            "h_tokens_active": h_tokens_active,
            "h_tokens_frozen": h_tokens_frozen,
            "h_sub": h_sub_cur,
            "h_sub_frozen": h_sub_frozen,
            "attention_mask": mask,
            "content_mask": seg["content_mask"],
            "clause_id": seg["clause_id"],
        }

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encode_ug(
            x, attention_mask=attention_mask, compute_hsub=False, compute_isolated_concepts=True
        )["z_ug_1024"]


# ---------------------------------------------------------------------------
# Hard Gate B: FrameNATRealizerProbe (Prototype-Assisted Parallel NAT Probe)
# ---------------------------------------------------------------------------


class _PreLNNATDecoderBlock(nn.Module):
    """Single Pre-LN Cross-Attention + Bidirectional Self-Attention + FFN NAT block (ZERO causal mask)."""

    def __init__(self, d_dec: int = 256, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.d_dec = int(d_dec)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_dec // self.n_heads

        self.cross_q_norm = nn.LayerNorm(self.d_dec)
        self.cross_kv_norm = nn.LayerNorm(self.d_dec)
        self.cross_q = nn.Linear(self.d_dec, self.d_dec, bias=False)
        self.cross_k = nn.Linear(self.d_dec, self.d_dec, bias=False)
        self.cross_v = nn.Linear(self.d_dec, self.d_dec, bias=False)
        self.cross_out = nn.Linear(self.d_dec, self.d_dec)

        self.self_norm = nn.LayerNorm(self.d_dec)
        self.self_q = nn.Linear(self.d_dec, self.d_dec, bias=False)
        self.self_k = nn.Linear(self.d_dec, self.d_dec, bias=False)
        self.self_v = nn.Linear(self.d_dec, self.d_dec, bias=False)
        self.self_out = nn.Linear(self.d_dec, self.d_dec)

        self.ffn_norm = nn.LayerNorm(self.d_dec)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_dec, self.d_dec * 4),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_dec * 4, self.d_dec),
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(
        self,
        h: torch.Tensor,
        mem: torch.Tensor,
        mem_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, l_max, _ = h.shape
        m_len = mem.shape[1]
        dev_type = h.device.type

        with _fp32_autocast_ctx(dev_type):
            hq = _mps_safe_layernorm(self.cross_q_norm, h.float()).float()
            mkv = _mps_safe_layernorm(self.cross_kv_norm, mem.float()).float()

            q = self.cross_q(hq).view(bsz, l_max, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.cross_k(mkv).view(bsz, m_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.cross_v(mkv).view(bsz, m_len, self.n_heads, self.head_dim).transpose(1, 2)

            c_scores = torch.matmul(q, k.transpose(-2, -1)) * (float(self.head_dim) ** -0.5)
            has_mem = mem_valid.any(dim=-1, keepdim=True)
            safe_mem_valid = torch.where(has_mem, mem_valid, torch.ones_like(mem_valid))
            c_scores = c_scores.masked_fill(~safe_mem_valid.view(bsz, 1, 1, m_len), -1e9)
            c_probs = F.softmax(c_scores, dim=-1)
            c_out = (
                torch.matmul(c_probs, v).transpose(1, 2).contiguous().view(bsz, l_max, self.d_dec)
            )
            h = h.float() + self.drop(self.cross_out(c_out))

            hs = _mps_safe_layernorm(self.self_norm, h).float()
            sq = self.self_q(hs).view(bsz, l_max, self.n_heads, self.head_dim).transpose(1, 2)
            sk = self.self_k(hs).view(bsz, l_max, self.n_heads, self.head_dim).transpose(1, 2)
            sv = self.self_v(hs).view(bsz, l_max, self.n_heads, self.head_dim).transpose(1, 2)

            s_scores = torch.matmul(sq, sk.transpose(-2, -1)) * (float(self.head_dim) ** -0.5)
            s_probs = F.softmax(s_scores, dim=-1)
            s_out = (
                torch.matmul(s_probs, sv).transpose(1, 2).contiguous().view(bsz, l_max, self.d_dec)
            )
            h = h + self.drop(self.self_out(s_out))

            hf = _mps_safe_layernorm(self.ffn_norm, h).float()
            h = h + self.drop(self.ffn(hf))
            return h


class FrameNATRealizerProbe(nn.Module):
    """Hard Gate B (#097) Prototype-Assisted Non-Autoregressive Parallel Surface Realizer.

    Bug Fix 3 (Task 133):
      1) Problem: Untied cold-random `nn.Linear(256, V_probe)` had to memorize each entity/verb's
         output classifier row purely from training co-occurrences instead of reading out the
         `64-D` `W_concept` lexical subspace directly.
      2) Method: Add a `64-D` cosine lexical-prototype readout branch
         `token_logits = vocab_head(h) + proto_scale * (normalize(proto_query(h)) @ vocab_concept_64.T)`
         initialized at `proto_scale = 12.0` (with zero prototype rows for closed-class function
         words like `被/把/了/The/was/by`, which `vocab_head` scores via language/voice conditioning).
      3) Caveat: `vocab_concept_64` rows for content tokens must be embedded with the same
         calibrated `W_concept_weight` used to produce `frames`.
    """

    def __init__(
        self,
        vocab_size: int,
        d_dec: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        l_max: int = 32,
        num_frames: int = NUM_EVENT_FRAMES,
        num_langs: int = 2,
        num_voices: int = NUM_VOICES,
        dropout: float = 0.05,
        vocab_concept_64: Optional[torch.Tensor] = None,
        init_proto_scale: float = 12.0,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_dec = int(d_dec)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.l_max = int(l_max)
        self.num_frames = int(num_frames)

        self.pred_proj = nn.Linear(CONCEPT_SLOT_DIM, self.d_dec)
        self.arg0_proj = nn.Linear(CONCEPT_SLOT_DIM, self.d_dec)
        self.arg1_proj = nn.Linear(CONCEPT_SLOT_DIM, self.d_dec)
        self.arg2_proj = nn.Linear(ARG2_SLOT_DIM, self.d_dec)
        self.pol_proj = nn.Linear(POL_META_DIM, self.d_dec)

        self.role_type_emb = nn.Embedding(5, self.d_dec)
        self.frame_slot_emb = nn.Embedding(self.num_frames, self.d_dec)

        self.pos_queries = nn.Parameter(
            torch.randn(self.l_max, self.d_dec) * (self.d_dec ** -0.5)
        )
        self.lang_emb = nn.Embedding(int(num_langs), self.d_dec)
        self.voice_emb = nn.Embedding(int(num_voices), self.d_dec)
        self.cond_mlp = nn.Sequential(
            nn.Linear(self.d_dec * 2, self.d_dec),
            nn.GELU(),
            nn.Linear(self.d_dec, self.d_dec),
        )

        self.blocks = nn.ModuleList(
            [
                _PreLNNATDecoderBlock(self.d_dec, self.n_heads, dropout=dropout)
                for _ in range(self.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_dec)
        self.vocab_head = nn.Linear(self.d_dec, self.vocab_size)

        # 64-D Concept Prototype Readout Head
        self.proto_query = nn.Linear(self.d_dec, CONCEPT_SLOT_DIM)
        self.proto_scale = nn.Parameter(torch.tensor(float(init_proto_scale), dtype=torch.float32))
        init_proto = torch.zeros(self.vocab_size, CONCEPT_SLOT_DIM, dtype=torch.float32)
        if vocab_concept_64 is not None:
            init_proto.copy_(vocab_concept_64.detach().float())
        self.register_buffer("vocab_concept_64", init_proto, persistent=True)

        self.length_head = nn.Sequential(
            nn.Linear(self.d_dec * 2, self.d_dec),
            nn.GELU(),
            nn.Linear(self.d_dec, self.l_max + 1),
        )

    @property
    def token_head(self) -> nn.Linear:
        return self.vocab_head

    @torch.no_grad()
    def set_vocab_prototypes(self, proto_64: torch.Tensor) -> None:
        self.vocab_concept_64.copy_(
            proto_64.detach().to(device=self.vocab_concept_64.device, dtype=torch.float32)
        )

    def _expand_frames_to_memory(
        self,
        frames: torch.Tensor,
        frame_presence: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = frames.shape[0]
        f = frames.float()
        s_pred = self.pred_proj(f[:, :, 0:64])
        s_arg0 = self.arg0_proj(f[:, :, 64:128])
        s_arg1 = self.arg1_proj(f[:, :, 128:192])
        s_arg2 = self.arg2_proj(f[:, :, 192:240])
        s_pol = self.pol_proj(f[:, :, 240:256])

        stacked = torch.stack([s_pred, s_arg0, s_arg1, s_arg2, s_pol], dim=2)  # (B, 4, 5, d_dec)
        r_ids = torch.arange(5, device=frames.device, dtype=torch.long)
        f_ids = torch.arange(self.num_frames, device=frames.device, dtype=torch.long)
        stacked = (
            stacked
            + self.role_type_emb(r_ids).view(1, 1, 5, self.d_dec)
            + self.frame_slot_emb(f_ids).view(1, self.num_frames, 1, self.d_dec)
        )

        f_active = frame_presence > 0.15
        arg2_norm = f[:, :, 192:240].norm(p=2, dim=-1) > 0.10
        mem_valid_4x5 = torch.stack(
            [f_active, f_active, f_active, f_active & arg2_norm, f_active], dim=2
        )

        mem = stacked.view(bsz, self.num_frames * 5, self.d_dec)
        mem_valid = mem_valid_4x5.view(bsz, self.num_frames * 5)
        mem = torch.where(mem_valid.unsqueeze(-1), mem, torch.zeros_like(mem))
        return mem, mem_valid

    def forward(
        self,
        frames: torch.Tensor,
        frame_presence: torch.Tensor,
        target_lang_id: torch.Tensor,
        target_voice_id: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz = frames.shape[0]
        dev_type = frames.device.type

        with _fp32_autocast_ctx(dev_type):
            mem, mem_valid = self._expand_frames_to_memory(frames, frame_presence)
            cond = self.cond_mlp(
                torch.cat([self.lang_emb(target_lang_id), self.voice_emb(target_voice_id)], dim=-1)
            )

            h = self.pos_queries.unsqueeze(0).expand(bsz, -1, -1) + cond.unsqueeze(1)
            for blk in self.blocks:
                h = blk(h, mem, mem_valid)

            h_out = _mps_safe_layernorm(self.out_norm, h).float()
            base_logits = self.vocab_head(h_out)  # (B, L_max, V_probe)

            q_proto = F.normalize(self.proto_query(h_out), p=2, dim=-1, eps=1e-8)  # (B, L_max, 64)
            proto_mat = self.vocab_concept_64.to(device=h_out.device, dtype=torch.float32)  # (V, 64)
            scale = self.proto_scale.float().clamp(min=0.0, max=40.0)
            proto_logits = scale * torch.matmul(q_proto, proto_mat.t())
            token_logits = base_logits + proto_logits

            valid_f = mem_valid.float().unsqueeze(-1)
            mem_pool = (mem * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            length_logits = self.length_head(torch.cat([mem_pool, cond], dim=-1))

        return {
            "token_logits": token_logits,
            "length_logits": length_logits,
        }


__all__ = [
    "ROLE_OTHER",
    "ROLE_PRED",
    "ROLE_ARG0",
    "ROLE_ARG1",
    "ROLE_ARG2",
    "NUM_TOKEN_ROLES",
    "ROLE_NAMES",
    "NUM_EVENT_FRAMES",
    "CONCEPT_SLOT_DIM",
    "ARG2_SLOT_DIM",
    "POL_VEC_DIM",
    "POL_META_DIM",
    "FRAME_DIM",
    "UG_FLAT_DIM",
    "LANG_ZH",
    "LANG_EN",
    "VOICE_ACTIVE",
    "VOICE_PASSIVE_BEI",
    "VOICE_ZH_BA",
    "VOICE_TWO_CLAUSE",
    "NUM_VOICES",
    "DEFAULT_CLAUSE_DELIM_IDS",
    "DEFAULT_TERMINAL_PUNCT_IDS",
    "frame_set_cosine",
    "pairwise_frame_set_cosine",
    "build_clause_segmentation",
    "fit_anchored_procrustes_fp64",
    "SyntacticRelationalParser",
    "RoleFramePooler",
    "P1UGRoleFrameEncoder",
    "FrameNATRealizerProbe",
]
