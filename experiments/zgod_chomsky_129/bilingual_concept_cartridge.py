"""Stage 2A Bilingual Constituent Concept Cartridge & Subword Composer (#134, Epic #129).

Replaces frozen `P1 v3`'s `zho_Hans`-only `PCA-64` lexical projection (`paired_span_cos = 0.070`
in `#133`) with a 100% inference-time `SONAR_200`-free mountable bilingual constituent concept
cartridge distilled into a unified `SONAR_200` `64-D` coordinate system:

  1. `SonarConceptBasis`:
     - Computes per-language bare-span centroids `mu_sonar_zh = zh_u.mean(0)` and
       `mu_sonar_en = en_u.mean(0)` on the `#076`-clean distillation bank (removing bare-word
       language-ID offset `mu_zh != mu_en`, `cos ~ 0.707`, which otherwise injects antipodal
       `+Delta / -Delta` language-ID directions under a single shared midpoint).
     - Fits top-`256` (and top-`64` slice `[:64]`) orthonormal right singular vectors `W_sonar_256`
       in CPU FP64 on L2-normalized `[normalize(zh_u - mu_zh); normalize(en_u - mu_en)]`.

  2. `MountableBilingualConceptHead` (Drop-in Pass-2 Concept Provider for `P1UGRoleFrameEncoder`):
     - English Constituent Path (`AlphaBPECartridge` + `ENBPEConstituentComposer`):
       * Holds frozen `piece_sonar_256 (n_pieces + 1, 256)` (`idx 0 = pad/unk zero`, `1..n_pieces`
         = `SONAR_200 (eng_Latn)` `256-D` projections `project_256(z, is_zh=False)` of
         `cartridge.pieces`, where `[:, :64]` L2-normalized is bit-identical to
         `project_64(z, is_zh=False)`).
       * **Zero-Residual Atomic Anchor**: for single-word 1-piece atomic alphabetic spans without
         digits (`is_single_atomic_piece == True`, e.g. `'hunter'`, `'fox'`, `'knight'`), `delta_64`
         is masked by `0.0` (`torch.where` returning bit-exact `c_base_64`), guaranteeing zero
         drift/overfitting away from `SONAR_200` on unseen `#132` atomic words.
       * For multi-piece words (`['pra', 'ises']`, `['com', 'forts']`) and multi-word / alphanumeric
         NPs (`'acid solution'`, `'Gateway Lyra'`), a 2-layer Pre-LN Transformer composer (`d=256`,
         `n_heads=4`) over piece `256-D` vectors + word/subword-boundary embeddings + frozen `P1 v3`
         span summary `(z_god, h0_mean)` predicts `F.normalize(c_base_64 + composer_gate * delta_64)`.
     - Chinese Constituent Path (`ZHConstituentAdapter`):
       * Maps frozen `P1 v3` isolated span `[F.normalize(z_god), F.normalize(s_pool), F.normalize(h0_mean)]`
         (`3 * d_model = 3072-D`) via closed-form FP64 Ridge-initialized `W_ridge` (`lam=50.0`) +
         zero-last-layer-initialized residual MLP (`3072 -> 512 -> 64`).
       * **Embedded ASCII Identifier Lock**: when a Chinese span contains embedded ASCII identifiers
         (e.g. `"网关Lyra"`, `"服务Atlas"`), extracts the embedded ASCII substring's mounted BPE
         vector `ascii_id_sonar_64` and blends it with the Chinese adapter prediction so `"网关Lyra"`
         and `"Gateway Lyra"` share the exact mounted `"lyra"` BPE signal zero-shot.

  3. Clean Attachment Hook (`attach_bilingual_concept_head` & `Stage2AP1UGRoleFrameEncoder`):
     - Attaches `MountableBilingualConceptHead` onto any `P1UGRoleFrameEncoder` instance (preserving
       100% backward compatibility with `#133` when `concept_head` is `None`), routing Pass-2
       `_extract_and_embed_constituents_pass2` and Gate B `embed_span_id_sequences` through
       `concept_head` with `_span_concept_cache` caching, Stiefel row-orthonormal `tok_ste_proj`,
       and norm-floored `0.20x` straight-through gradient scaling.
"""

from __future__ import annotations

import collections
import hashlib
import math
import re
import types
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.zgod_chomsky_129 import p1_ug_role_frame_model as ug_mod
from model.p15_en_bpe_cartridge import (
    N_SPECIAL,
    AlphaBPECartridge,
    CartridgeStatsAccumulator,
    iter_bpe_train_words,
)
from model.phase0_god_encoder_v4_cuda import (
    _deterministic_orthonormal_rows,
    _mps_safe_layernorm,
)
from model.phase1_charencoder_v3_cuda import (
    HolographicCharEncoderV3CUDA,
    _fp32_autocast_ctx,
)
from training.core.char_tokenizer import CharTokenizer

CONCEPT_DIM_64: int = ug_mod.CONCEPT_SLOT_DIM  # 64
SONAR_BASIS_DIM_256: int = 256
MAX_BPE_PIECES_PER_SPAN: int = 12

DEFAULT_STE_NORM_FLOOR: float = 0.20
DEFAULT_STE_GRAD_SCALE: float = 0.20

# Subword boundary classes for ENBPEConstituentComposer
BOUNDARY_PAD: int = 0
BOUNDARY_WHOLE_WORD: int = 1
BOUNDARY_WORD_PREFIX: int = 2
BOUNDARY_WORD_MIDDLE: int = 3
BOUNDARY_WORD_SUFFIX: int = 4
NUM_BOUNDARY_TYPES: int = 5

_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_DIGIT_RE = re.compile(r"\d")
_CJK_SPAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LEADING_EN_ARTICLES: Tuple[str, ...] = ("the", "a", "an", "to", "by")
SPAN_BOUNDARY_PUNCT_CHARS: str = " \t\r\n,.;:!?，。；：！？、（）()[]【】\"'“”‘’—…"
_DEFAULT_PUNCT_ID_CACHE: Optional[FrozenSet[int]] = None


def is_cjk_constituent(text: str) -> bool:
    """Return True iff `text` contains at least one CJK ideograph (including CJK+ASCII like `网关Lyra`)."""
    return bool(_CJK_SPAN_RE.search(text or ""))


# ---------------------------------------------------------------------------
# 1. Per-Language Bare-Span Centered SONAR_200 64-D / 256-D Concept Basis
# ---------------------------------------------------------------------------


class SonarConceptBasis(nn.Module):
    """Cross-lingual `SONAR_200` coordinate basis (`W_sonar_256` + top-64 slice `[:64]`).

    Bug Fix 1 (Task 134 Rework — Per-Language Bare-Span Centering vs Shared-Midpoint Collapse):
      1) Problem Solved:
         On bare isolated words and short constituents (without full-sentence context), `SONAR_200`
         exhibits distinct language centroids `mu_zh != mu_en` (`cos(mu_zh, mu_en) = 0.7069`,
         `Delta = 0.5 * (mu_zh - mu_en)` with `||Delta||^2 ~ 0.082`). Subtracting a single shared
         midpoint `0.5 * (mu_zh + mu_en)` shifted every Chinese span to `(z - mu_zh) + Delta` and
         every English span to `(e - mu_en) - Delta`, injecting antipodal `+Delta` vs `-Delta`
         (`cos = -1.0`) language-ID vectors that dominated PC1 of the top-64 SVD and collapsed
         cross-lingual `64-D` pair cosine from `0.6308` to `0.1058`.
      2) Resolution Logic:
         Register dedicated per-language centroids `mu_sonar_zh` and `mu_sonar_en` (retaining
         `mu_sonar = 0.5 * (mu_zh + mu_en)` for telemetry compatibility), center each language by
         its own bare-span mean and L2-normalize (`zh_c = normalize(zh_u - mu_zh)`,
         `en_c = normalize(en_u - mu_en)`), fit FP64 SVD on `[zh_c; en_c]`, and route
         `project_256(z, is_zh=...)` / `project_64(z, is_zh=...)` via `is_zh` (`bool` or boolean
         `Tensor`). Because `project_256` projects `z_c` linearly onto `W_sonar_256` without
         256-D renormalization, `F.normalize(project_256(z, is_zh=False)[..., :64], dim=-1)`
         remains bit-identical to `project_64(z, is_zh=False)`.
      3) Subsequent Development Caveats:
         Callers projecting Chinese `SONAR_200 (zho_Hans)` vectors MUST pass `is_zh=True`, while
         English `SONAR_200 (eng_Latn)` pieces/spans pass `is_zh=False` (the default). Any change
         to centering semantics must bump the offline cache fingerprint string.
    """

    def __init__(
        self,
        d_sonar: int = 1024,
        basis_dim: int = SONAR_BASIS_DIM_256,
        concept_dim: int = CONCEPT_DIM_64,
        seed: int = 13401,
    ) -> None:
        super().__init__()
        if int(concept_dim) > int(basis_dim):
            raise ValueError(f"concept_dim ({concept_dim}) cannot exceed basis_dim ({basis_dim})")
        if int(d_sonar) < int(concept_dim):
            raise ValueError(f"d_sonar ({d_sonar}) must be >= concept_dim ({concept_dim})")

        self.d_sonar = int(d_sonar)
        self.basis_dim = int(basis_dim)
        self.concept_dim = int(concept_dim)

        eff_rows = min(self.basis_dim, self.d_sonar)
        init_ortho = _deterministic_orthonormal_rows(eff_rows, self.d_sonar, seed=seed)
        init_w = torch.zeros((self.basis_dim, self.d_sonar), dtype=torch.float32)
        init_w[:eff_rows] = init_ortho

        self.register_buffer(
            "mu_sonar",
            torch.zeros(self.d_sonar, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "mu_sonar_zh",
            torch.zeros(self.d_sonar, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "mu_sonar_en",
            torch.zeros(self.d_sonar, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer("W_sonar_256", init_w, persistent=True)
        self.register_buffer(
            "is_fitted",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )

    @torch.no_grad()
    def fit(
        self,
        zh_sonar: torch.Tensor,
        en_sonar: torch.Tensor,
    ) -> Dict[str, float]:
        """Fit per-language `mu_sonar_{zh,en}` and top-`256` right singular vectors `W_sonar_256` in CPU FP64."""
        if zh_sonar.ndim != 2 or en_sonar.ndim != 2:
            raise ValueError(
                f"Expected 2D tensors (N, D), got zh={tuple(zh_sonar.shape)}, en={tuple(en_sonar.shape)}"
            )
        if zh_sonar.size(1) != self.d_sonar or en_sonar.size(1) != self.d_sonar:
            raise ValueError(
                f"Expected d_sonar={self.d_sonar}, got zh={zh_sonar.size(1)}, en={en_sonar.size(1)}"
            )
        if zh_sonar.size(0) == 0 or en_sonar.size(0) == 0:
            raise ValueError("SonarConceptBasis.fit requires non-empty zh_sonar and en_sonar")

        dev = self.W_sonar_256.device
        zh_u = F.normalize(zh_sonar.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
        en_u = F.normalize(en_sonar.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)

        mu_zh = zh_u.mean(dim=0)
        mu_en = en_u.mean(dim=0)
        mu_shared = 0.5 * (mu_zh + mu_en)

        # Center each language by its OWN bare-span centroid and L2-normalize to strip +/-Delta
        zh_c = F.normalize(zh_u - mu_zh.unsqueeze(0), p=2, dim=-1, eps=1e-12)
        en_c = F.normalize(en_u - mu_en.unsqueeze(0), p=2, dim=-1, eps=1e-12)
        joint = torch.cat([zh_c, en_c], dim=0)  # (N_zh + N_en, D_sonar)

        full_mat = joint.size(0) < joint.size(1)
        _, s_vals, vh = torch.linalg.svd(joint, full_matrices=full_mat)

        eff_rows = min(self.basis_dim, vh.size(0))
        w_out = torch.zeros((self.basis_dim, self.d_sonar), dtype=torch.float64)
        w_out[:eff_rows] = vh[:eff_rows, :]

        # Deterministic sign canonicalization so basis orientation is reproducible across BLAS backends
        max_abs_col = w_out[:eff_rows].abs().argmax(dim=-1, keepdim=True)
        signs = torch.sign(w_out[:eff_rows].gather(1, max_abs_col))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        w_out[:eff_rows] = w_out[:eff_rows] * signs

        self.mu_sonar.copy_(mu_shared.to(device=dev, dtype=torch.float32))
        self.mu_sonar_zh.copy_(mu_zh.to(device=dev, dtype=torch.float32))
        self.mu_sonar_en.copy_(mu_en.to(device=dev, dtype=torch.float32))
        self.W_sonar_256.copy_(w_out.to(device=dev, dtype=torch.float32))
        self.is_fitted.fill_(True)

        s2 = s_vals ** 2
        tot_var = float(s2.sum().item())
        var_64 = float(s2[: min(self.concept_dim, s2.numel())].sum().item()) / max(tot_var, 1e-12)
        var_256 = float(s2[: min(self.basis_dim, s2.numel())].sum().item()) / max(tot_var, 1e-12)
        zh_en_mean_cos = float(
            F.cosine_similarity(mu_zh.unsqueeze(0), mu_en.unsqueeze(0), dim=-1).item()
        )

        return {
            "n_zh": int(zh_u.size(0)),
            "n_en": int(en_u.size(0)),
            "d_sonar": int(self.d_sonar),
            "zh_center_norm": float(mu_zh.norm().item()),
            "en_center_norm": float(mu_en.norm().item()),
            "shared_center_norm": float(mu_shared.norm().item()),
            "zh_en_raw_mean_cos": zh_en_mean_cos,
            "explained_var_top64": var_64,
            "explained_var_top256": var_256,
        }

    def _center_and_normalize(
        self,
        z: torch.Tensor,
        is_zh: Union[bool, torch.Tensor] = False,
    ) -> torch.Tensor:
        z_u = F.normalize(z.float(), p=2, dim=-1, eps=1e-8)
        mu_zh = self.mu_sonar_zh.to(device=z_u.device, dtype=torch.float32)
        mu_en = self.mu_sonar_en.to(device=z_u.device, dtype=torch.float32)
        if isinstance(is_zh, torch.Tensor):
            mask = is_zh.to(device=z_u.device, dtype=torch.bool)
            if mask.ndim < z_u.ndim:
                mask = mask.unsqueeze(-1)
            mu_lang = torch.where(mask, mu_zh, mu_en)
        else:
            mu_lang = mu_zh if bool(is_zh) else mu_en
        return F.normalize(z_u - mu_lang, p=2, dim=-1, eps=1e-8)

    def project_256(
        self,
        z: torch.Tensor,
        is_zh: Union[bool, torch.Tensor] = False,
    ) -> torch.Tensor:
        """Map raw `SONAR_200` vectors `(..., D_sonar)` to `256-D` coordinates `normalize(normalize(z) - mu_lang) @ W_256.T`.

        Note: Unnormalized in `256-D` so that `F.normalize(project_256(z, is_zh)[..., :64], dim=-1)`
        is mathematically identical to `project_64(z, is_zh)`.
        """
        dev_type = z.device.type
        with _fp32_autocast_ctx(dev_type):
            z_c = self._center_and_normalize(z, is_zh=is_zh)
            w256 = self.W_sonar_256.to(device=z_c.device, dtype=torch.float32)
            return F.linear(z_c, w256)

    def project_64(
        self,
        z: torch.Tensor,
        is_zh: Union[bool, torch.Tensor] = False,
    ) -> torch.Tensor:
        """Map raw `SONAR_200` vectors `(..., D_sonar)` to `64-D` unit concept targets."""
        dev_type = z.device.type
        with _fp32_autocast_ctx(dev_type):
            z_c = self._center_and_normalize(z, is_zh=is_zh)
            w64 = self.W_sonar_256[: self.concept_dim].to(device=z_c.device, dtype=torch.float32)
            return F.normalize(F.linear(z_c, w64), p=2, dim=-1, eps=1e-8)


# ---------------------------------------------------------------------------
# 2. Frozen P1 v3 Isolated Constituent Feature Extractor
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_frozen_p1v3_span_features(
    encoder_or_ug: Union[HolographicCharEncoderV3CUDA, ug_mod.P1UGRoleFrameEncoder],
    span_ids: torch.Tensor,
    span_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Extract pristine frozen `P1 v3` isolated span features `(z_god, s_pool, h0_mean)`.

    Accepts either a raw `HolographicCharEncoderV3CUDA` backbone or a `P1UGRoleFrameEncoder`
    (using its `layers[0..n_freeze-1]` + `frozen_top_layers` + `frozen_final_ln` snapshot so
    features remain 100% invariant even after `P1-UG` unfreezes `L4..L5` for syntax).
    """
    if isinstance(encoder_or_ug, ug_mod.P1UGRoleFrameEncoder):
        backbone = encoder_or_ug.backbone
        n_freeze = encoder_or_ug.n_freeze
        top_layers: Iterable[nn.Module] = encoder_or_ug.frozen_top_layers
        final_ln = encoder_or_ug.frozen_final_ln
    else:
        backbone = encoder_or_ug
        n_freeze = backbone.n_layers
        top_layers = ()
        final_ln = backbone.final_ln

    mask = backbone._resolve_attention_mask(span_ids, span_mask)
    bsz, seq_len = span_ids.shape
    valid_key = (mask > 0).view(bsz, 1, 1, seq_len)
    has_any = valid_key.any(dim=-1, keepdim=True)
    full_4d = torch.where(has_any, valid_key, torch.ones_like(valid_key)).expand(
        bsz, 1, seq_len, seq_len
    )
    valid_3d = (mask > 0).unsqueeze(-1)
    mask_f = (mask > 0).to(dtype=torch.float32)
    denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

    with _fp32_autocast_ctx(span_ids.device.type):
        h0 = backbone.get_normalized_embeddings(span_ids).float()
        h0_masked = torch.where(valid_3d, h0, torch.zeros_like(h0))
        h0_mean = h0_masked.sum(dim=1) / denom

        h = h0
        for idx in range(n_freeze):
            h = ug_mod._run_rope_layer_mps_safe(backbone.layers[idx], h, full_4d)
        for flayer in top_layers:
            h = ug_mod._run_rope_layer_mps_safe(flayer, h, full_4d)
        h = _mps_safe_layernorm(final_ln, h).float()
        h = torch.where(valid_3d, h, torch.zeros_like(h))
        z_god, s_pool = backbone.holo_pooler(h, mask, return_slot_info=False)

        feat_zh = torch.cat(
            [
                F.normalize(z_god.float(), p=2, dim=-1, eps=1e-8),
                F.normalize(s_pool.float(), p=2, dim=-1, eps=1e-8),
                F.normalize(h0_mean.float(), p=2, dim=-1, eps=1e-8),
            ],
            dim=-1,
        )
        feat_en_summary = torch.cat(
            [
                F.normalize(z_god.float(), p=2, dim=-1, eps=1e-8),
                F.normalize(h0_mean.float(), p=2, dim=-1, eps=1e-8),
            ],
            dim=-1,
        )

    return {
        "z_god": z_god.float(),
        "s_pool": s_pool.float(),
        "h0_mean": h0_mean.float(),
        "feat_zh": feat_zh.float(),
        "feat_en_summary": feat_en_summary.float(),
    }


# ---------------------------------------------------------------------------
# 3. English Constituent Subword/Phrase Composer (Zero-Residual Atomic Anchor)
# ---------------------------------------------------------------------------


class _PreLNComposerLayer(nn.Module):
    """MPS-safe Pre-LN bidirectional Transformer layer for BPE subword/phrase composition."""

    def __init__(self, d_comp: int = 256, n_heads: int = 4, dropout: float = 0.10) -> None:
        super().__init__()
        if int(d_comp) % int(n_heads) != 0:
            raise ValueError(f"d_comp ({d_comp}) must be divisible by n_heads ({n_heads})")
        self.d_comp = int(d_comp)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_comp // self.n_heads

        self.norm1 = nn.LayerNorm(self.d_comp)
        self.q_proj = nn.Linear(self.d_comp, self.d_comp, bias=False)
        self.k_proj = nn.Linear(self.d_comp, self.d_comp, bias=False)
        self.v_proj = nn.Linear(self.d_comp, self.d_comp, bias=False)
        self.out_proj = nn.Linear(self.d_comp, self.d_comp)

        self.norm2 = nn.LayerNorm(self.d_comp)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_comp, self.d_comp * 2),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_comp * 2, self.d_comp),
        )
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        """Run self-attention over `(M, L_seq, d_comp)` with boolean `key_valid_mask (M, L_seq)`."""
        bsz, seq_len, _ = x.shape
        dev_type = x.device.type
        with _fp32_autocast_ctx(dev_type):
            h = _mps_safe_layernorm(self.norm1, x.float()).float()
            q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-2, -1)) * (float(self.head_dim) ** -0.5)
            scores = scores.masked_fill(~key_valid_mask.view(bsz, 1, 1, seq_len), -1e9)
            probs = F.softmax(scores, dim=-1)
            attn_out = (
                torch.matmul(probs, v)
                .transpose(1, 2)
                .contiguous()
                .view(bsz, seq_len, self.d_comp)
            )
            x_mid = x.float() + self.drop(self.out_proj(attn_out))
            h2 = _mps_safe_layernorm(self.norm2, x_mid).float()
            return x_mid + self.drop(self.ffn(h2))


class ENBPEConstituentComposer(nn.Module):
    """2-layer Transformer subword & NP composer with strict Zero-Residual Atomic Anchor.

    - Sequence tokens (`L_p + 1`, where `L_p <= max_pieces = 12`):
      `[piece_1, ..., piece_{L_p}, p1_summary_token]`
      Each BPE piece receives its precomputed `256-D` `SONAR_200` projection + piece position
      embedding + word-index embedding + subword boundary-type embedding (`whole / prefix /
      middle / suffix`). The final summary token projects frozen `P1 v3` `[z_god, h0_mean]`,
      preserving casing, digits, and alphanumeric identifiers (`Lyra`, `Atlas`, `Kronos`).
    - Zero-Residual Atomic Anchor:
      When `is_single_atomic_piece == True` (`len(words) == 1 and len(pieces) == 1 and not has_digits`),
      `delta_64` is scaled by `0.0` (exact `torch.where` returning `c_base_64`), guaranteeing
      100% pristine `SONAR_200` vectors on unseen atomic words.
    """

    def __init__(
        self,
        p1_summary_in_dim: int = 2048,
        basis_dim: int = SONAR_BASIS_DIM_256,
        d_comp: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        concept_dim: int = CONCEPT_DIM_64,
        max_pieces: int = MAX_BPE_PIECES_PER_SPAN,
        dropout: float = 0.10,
        init_composer_gate: float = 0.25,
    ) -> None:
        super().__init__()
        self.p1_summary_in_dim = int(p1_summary_in_dim)
        self.basis_dim = int(basis_dim)
        self.d_comp = int(d_comp)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.concept_dim = int(concept_dim)
        self.max_pieces = int(max_pieces)

        self.piece_in_norm = nn.LayerNorm(self.basis_dim)
        self.piece_in_proj = nn.Linear(self.basis_dim, self.d_comp)
        self.pos_emb = nn.Embedding(self.max_pieces + 2, self.d_comp)
        self.word_idx_emb = nn.Embedding(self.max_pieces + 2, self.d_comp)
        self.boundary_emb = nn.Embedding(NUM_BOUNDARY_TYPES, self.d_comp, padding_idx=BOUNDARY_PAD)

        self.p1_summary_norm = nn.LayerNorm(self.p1_summary_in_dim)
        self.p1_summary_proj = nn.Sequential(
            nn.Linear(self.p1_summary_in_dim, self.d_comp),
            nn.SiLU(),
            nn.Linear(self.d_comp, self.d_comp),
        )
        self.summary_slot_bias = nn.Parameter(torch.zeros(1, 1, self.d_comp))

        self.layers = nn.ModuleList(
            [_PreLNComposerLayer(d_comp=self.d_comp, n_heads=self.n_heads, dropout=dropout) for _ in range(self.n_layers)]
        )
        self.out_norm = nn.LayerNorm(self.d_comp * 2)
        self.delta_head = nn.Sequential(
            nn.Linear(self.d_comp * 2, self.d_comp),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_comp, self.concept_dim),
        )
        self.composer_gate = nn.Parameter(torch.tensor(float(init_composer_gate), dtype=torch.float32))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            if self.basis_dim == self.d_comp:
                self.piece_in_proj.weight.copy_(torch.eye(self.d_comp))
                self.piece_in_proj.bias.zero_()
            nn.init.normal_(self.pos_emb.weight, std=0.02)
            nn.init.normal_(self.word_idx_emb.weight, std=0.02)
            nn.init.normal_(self.boundary_emb.weight, std=0.02)
            self.boundary_emb.weight[BOUNDARY_PAD].zero_()
            nn.init.normal_(self.delta_head[-1].weight, std=0.02)
            self.delta_head[-1].bias.zero_()

    def forward(
        self,
        piece_embs_256: torch.Tensor,
        piece_valid_mask: torch.Tensor,
        word_indices: torch.Tensor,
        boundary_types: torch.Tensor,
        c_base_64: torch.Tensor,
        is_single_atomic_piece: torch.Tensor,
        p1_summary_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compose English constituents into `(M, 64)` unit vectors, returning `(pred_64, delta_64)`."""
        bsz, l_p, _ = piece_embs_256.shape
        if bsz == 0:
            empty = torch.zeros((0, self.concept_dim), device=piece_embs_256.device, dtype=torch.float32)
            return empty, empty

        # Bug Fix (Task 134 — Pure-Atomic Batch Short-Circuit):
        # 1) Problem: `torch.where(is_single_atomic_piece, c_base_64, composed_64)` still attaches
        #    `composed_64`'s `grad_fn` (`requires_grad=True`) to the output tensor even when 100%
        #    of rows in the batch are single-piece atomic anchors (`is_single_atomic_piece.all()`),
        #    unnecessarily running the 2-layer Transformer and leaving a zero-grad graph attached.
        # 2) Method: When every item in the batch is a single-piece atomic word, return detached
        #    `c_base_64.float()` and an exact zero delta directly without running `self.layers`.
        # 3) Caveat: Mixed batches (`some atomic, some multi-piece`) continue to run `torch.where`
        #    below, which multiplies `delta_64` by `0.0` on atomic rows so atomic rows still emit
        #    bit-exact `c_base_64` and zero parameter gradients.
        if bool(is_single_atomic_piece.bool().all().item()):
            c_exact = c_base_64.float()
            return c_exact, torch.zeros_like(c_exact)

        dev = piece_embs_256.device
        dev_type = dev.type
        with _fp32_autocast_ctx(dev_type):
            p_norm = _mps_safe_layernorm(self.piece_in_norm, piece_embs_256.float()).float()
            pos_ids = torch.arange(l_p, device=dev, dtype=torch.long).clamp(max=self.max_pieces).unsqueeze(0)
            w_ids = word_indices.clamp(min=0, max=self.max_pieces + 1)
            b_ids = boundary_types.clamp(min=0, max=NUM_BOUNDARY_TYPES - 1)

            h_pieces = (
                self.piece_in_proj(p_norm)
                + self.pos_emb(pos_ids)
                + self.word_idx_emb(w_ids)
                + self.boundary_emb(b_ids)
            )
            h_pieces = torch.where(piece_valid_mask.unsqueeze(-1), h_pieces, torch.zeros_like(h_pieces))

            s_in = _mps_safe_layernorm(self.p1_summary_norm, p1_summary_feat.float()).float()
            summary_pos_id = torch.full((1, 1), self.max_pieces + 1, device=dev, dtype=torch.long)
            h_sum_tok = (
                self.p1_summary_proj(s_in).unsqueeze(1)
                + self.pos_emb(summary_pos_id)
                + self.summary_slot_bias
            )  # (M, 1, d_comp)

            h_seq = torch.cat([h_pieces, h_sum_tok], dim=1)  # (M, L_p + 1, d_comp)
            sum_valid = torch.ones((bsz, 1), device=dev, dtype=torch.bool)
            key_valid = torch.cat([piece_valid_mask.bool(), sum_valid], dim=1)  # always >= 1 True key

            for layer in self.layers:
                h_seq = layer(h_seq, key_valid)

            pm_f = piece_valid_mask.float().unsqueeze(-1)
            pooled_pieces = (h_seq[:, :l_p, :] * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp(min=1.0)
            pooled_summary = h_seq[:, l_p, :]

            joint = _mps_safe_layernorm(
                self.out_norm, torch.cat([pooled_pieces, pooled_summary], dim=-1)
            ).float()
            delta_64 = self.delta_head(joint)

            # Zero-Residual Atomic Anchor: scale delta_64 by exact 0.0 for single-word 1-piece spans
            non_atomic_f = (~is_single_atomic_piece.bool()).float().unsqueeze(-1)
            eff_delta = non_atomic_f * delta_64
            composed_64 = F.normalize(
                c_base_64.float() + self.composer_gate.float() * eff_delta,
                p=2,
                dim=-1,
                eps=1e-8,
            )
            out_64 = torch.where(
                is_single_atomic_piece.bool().unsqueeze(-1),
                c_base_64.float(),
                composed_64,
            )

        return out_64, eff_delta


# ---------------------------------------------------------------------------
# 4. Chinese Constituent Adapter (FP64 Ridge Init + Embedded ASCII ID Lock)
# ---------------------------------------------------------------------------


class ZHConstituentAdapter(nn.Module):
    """Chinese (and CJK+ASCII mixed) Constituent Concept Adapter (`3 * d_model -> 64-D`).

    Combines:
      1. Closed-form CPU FP64 Ridge-initialized linear base `W_ridge: Linear(feat_dim, 64, bias=True)`
         (`fit_ridge_init(X_zh, Y_sonar_64, lam=50.0)`).
      2. Residual MLP `LayerNorm -> Linear(feat_dim, 512) -> SiLU -> Dropout(0.1) -> Linear(512, 64)`
         with last linear zero-initialized so step-0 starts at exact Ridge optimum.
      3. Learned bounded blend with `ascii_id_sonar_64` when `has_ascii_id == True` so mixed spans
         like `"网关Lyra"` / `"服务Atlas"` lock zero-shot onto the exact mounted BPE vector of `"lyra"` / `"atlas"`.
    """

    def __init__(
        self,
        feat_dim: int = 3072,
        concept_dim: int = CONCEPT_DIM_64,
        hidden_dim: int = 512,
        dropout: float = 0.10,
        init_ascii_blend_logit: float = 0.20,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.concept_dim = int(concept_dim)
        self.hidden_dim = int(hidden_dim)

        self.W_ridge = nn.Linear(self.feat_dim, self.concept_dim, bias=True)
        self.res_norm = nn.LayerNorm(self.feat_dim)
        self.res_fc1 = nn.Linear(self.feat_dim, self.hidden_dim)
        self.res_act = nn.SiLU()
        self.res_drop = nn.Dropout(float(dropout))
        self.res_fc2 = nn.Linear(self.hidden_dim, self.concept_dim)

        # Bounded blend weight `alpha = 0.25 + 0.55 * sigmoid(logit)` in `(0.25, 0.80)` (init ~0.55)
        self.ascii_blend_logit = nn.Parameter(
            torch.tensor(float(init_ascii_blend_logit), dtype=torch.float32)
        )

        # Zero-initialize final residual layer so step-0 starts at exact closed-form Ridge optimum
        with torch.no_grad():
            self.res_fc2.weight.zero_()
            self.res_fc2.bias.zero_()

    @property
    def ascii_blend_alpha(self) -> torch.Tensor:
        return 0.25 + 0.55 * torch.sigmoid(self.ascii_blend_logit.float())

    @torch.no_grad()
    def fit_ridge_init(
        self,
        X_zh: torch.Tensor,
        Y_sonar_64: torch.Tensor,
        lam: float = 50.0,
    ) -> Dict[str, float]:
        """Solve closed-form unpenalized-intercept FP64 Ridge regression and initialize `W_ridge`."""
        if X_zh.ndim != 2 or Y_sonar_64.ndim != 2:
            raise ValueError(
                f"Expected 2D X_zh and Y_sonar_64, got {tuple(X_zh.shape)} and {tuple(Y_sonar_64.shape)}"
            )
        if X_zh.size(0) != Y_sonar_64.size(0) or X_zh.size(0) == 0:
            raise ValueError(
                f"Mismatched or empty Ridge samples: X={tuple(X_zh.shape)}, Y={tuple(Y_sonar_64.shape)}"
            )
        if X_zh.size(1) != self.feat_dim or Y_sonar_64.size(1) != self.concept_dim:
            raise ValueError(
                f"Shape mismatch: expected ({self.feat_dim}) -> ({self.concept_dim}), "
                f"got ({X_zh.size(1)}) -> ({Y_sonar_64.size(1)})"
            )

        dev = self.W_ridge.weight.device
        x64 = X_zh.detach().cpu().to(torch.float64)
        y64 = F.normalize(Y_sonar_64.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)

        mu_x = x64.mean(dim=0)
        mu_y = y64.mean(dim=0)
        xc = x64 - mu_x.unsqueeze(0)
        yc = y64 - mu_y.unsqueeze(0)

        n_samples, d_in = xc.shape
        reg = max(float(lam), 1e-8)
        if n_samples >= d_in:
            gram = xc.t() @ xc + reg * torch.eye(d_in, dtype=torch.float64)
            rhs = xc.t() @ yc
            w_t = torch.linalg.solve(gram, rhs)  # (D, 64)
        else:
            # Exact Woodbury dual when N < D (fast & exact in tiny tests as well)
            k_mat = xc @ xc.t() + reg * torch.eye(n_samples, dtype=torch.float64)
            alpha = torch.linalg.solve(k_mat, yc)
            w_t = xc.t() @ alpha  # (D, 64)

        bias64 = mu_y - (mu_x @ w_t)
        self.W_ridge.weight.copy_(w_t.t().contiguous().to(device=dev, dtype=torch.float32))
        self.W_ridge.bias.copy_(bias64.to(device=dev, dtype=torch.float32))

        # Re-zero `res_fc2` so step-0 is guaranteed to sit at exact Ridge optimum
        self.res_fc2.weight.zero_()
        self.res_fc2.bias.zero_()

        pred_raw = x64 @ w_t + bias64.unsqueeze(0)
        pred_unit = F.normalize(pred_raw, p=2, dim=-1, eps=1e-12)
        mse = float(((pred_unit - y64) ** 2).mean().item())
        mean_cos = float((pred_unit * y64).sum(dim=-1).mean().item())

        return {
            "n_samples": int(n_samples),
            "ridge_lambda": reg,
            "train_mse": mse,
            "train_mean_cos": mean_cos,
        }

    def forward(
        self,
        feat_zh: torch.Tensor,
        ascii_id_sonar_64: Optional[torch.Tensor] = None,
        has_ascii_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project Chinese span features `(M, 3 * d_model)` into `(M, 64)` unit concept vectors."""
        if feat_zh.size(0) == 0:
            return torch.zeros((0, self.concept_dim), device=feat_zh.device, dtype=torch.float32)

        dev_type = feat_zh.device.type
        with _fp32_autocast_ctx(dev_type):
            xf = feat_zh.float()
            h_res = _mps_safe_layernorm(self.res_norm, xf).float()
            res_out = self.res_fc2(self.res_drop(self.res_act(self.res_fc1(h_res))))
            zh_raw = self.W_ridge(xf) + res_out
            c_zh_64 = F.normalize(zh_raw, p=2, dim=-1, eps=1e-8)

            if ascii_id_sonar_64 is not None and has_ascii_id is not None:
                ascii_f = ascii_id_sonar_64.float()
                ascii_valid = has_ascii_id.bool() & (ascii_f.norm(p=2, dim=-1) > 1e-6)
                if bool(ascii_valid.any()):
                    ascii_u = F.normalize(ascii_f, p=2, dim=-1, eps=1e-8)
                    alpha = self.ascii_blend_alpha
                    blended = F.normalize(
                        (1.0 - alpha) * c_zh_64 + alpha * ascii_u,
                        p=2,
                        dim=-1,
                        eps=1e-8,
                    )
                    c_zh_64 = torch.where(ascii_valid.unsqueeze(-1), blended, c_zh_64)

        return c_zh_64


# ---------------------------------------------------------------------------
# 5. MountableBilingualConceptHead & Clean Attachment onto P1UGRoleFrameEncoder
# ---------------------------------------------------------------------------


class MountableBilingualConceptHead(nn.Module):
    """Drop-in Pass-2 Bilingual Concept Head mounting `AlphaBPECartridge` + `SonarConceptBasis`."""

    def __init__(
        self,
        cartridge: AlphaBPECartridge,
        piece_sonar_256: Optional[torch.Tensor] = None,
        d_model: int = 1024,
        z_span_dim: int = 1024,
        basis_dim: int = SONAR_BASIS_DIM_256,
        concept_dim: int = CONCEPT_DIM_64,
        d_comp: int = 256,
        comp_heads: int = 4,
        comp_layers: int = 2,
        zh_hidden_dim: int = 512,
        max_pieces: int = MAX_BPE_PIECES_PER_SPAN,
        dropout: float = 0.10,
        strip_leading_en_articles: bool = True,
    ) -> None:
        super().__init__()
        self.cartridge = cartridge
        self.n_pieces = int(cartridge.n_pieces)
        self.d_model = int(d_model)
        self.z_span_dim = int(z_span_dim)
        self.basis_dim = int(basis_dim)
        self.concept_dim = int(concept_dim)
        self.max_pieces = int(max_pieces)
        self.strip_leading_en_articles = bool(strip_leading_en_articles)

        init_table = torch.zeros((self.n_pieces + 1, self.basis_dim), dtype=torch.float32)
        if piece_sonar_256 is not None:
            self._validate_and_copy_piece_table(init_table, piece_sonar_256)
        self.register_buffer("piece_sonar_256", init_table, persistent=True)

        lengths = [0.0] + [float(len(p)) for p in cartridge.pieces]
        self.register_buffer(
            "piece_lengths",
            torch.tensor(lengths, dtype=torch.float32),
            persistent=True,
        )

        self.en_composer = ENBPEConstituentComposer(
            p1_summary_in_dim=self.z_span_dim + self.d_model,
            basis_dim=self.basis_dim,
            d_comp=d_comp,
            n_heads=comp_heads,
            n_layers=comp_layers,
            concept_dim=self.concept_dim,
            max_pieces=self.max_pieces,
            dropout=dropout,
        )
        self.zh_adapter = ZHConstituentAdapter(
            feat_dim=self.z_span_dim + 2 * self.d_model,
            concept_dim=self.concept_dim,
            hidden_dim=zh_hidden_dim,
            dropout=dropout,
        )

    def _validate_and_copy_piece_table(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        if src.ndim != 2 or src.size(1) != self.basis_dim:
            raise ValueError(
                f"Expected piece_sonar_256 width {self.basis_dim}, got shape {tuple(src.shape)}"
            )
        if src.size(0) == self.n_pieces:
            dst.zero_()
            dst[1:] = src.detach().to(device=dst.device, dtype=torch.float32)
        elif src.size(0) == self.n_pieces + 1:
            dst.copy_(src.detach().to(device=dst.device, dtype=torch.float32))
            dst[0].zero_()
        else:
            raise ValueError(
                f"Expected {self.n_pieces} or {self.n_pieces + 1} rows in piece_sonar_256, "
                f"got {src.size(0)}"
            )

    @torch.no_grad()
    def set_piece_sonar_256(self, piece_sonar_256: torch.Tensor) -> None:
        """Mount precomputed `(n_pieces, 256)` or `(n_pieces + 1, 256)` `SONAR_200` piece vectors."""
        self._validate_and_copy_piece_table(self.piece_sonar_256, piece_sonar_256)

    def tokenize_en_spans_to_bpe(
        self,
        texts: Sequence[str],
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Tokenize English constituent strings into BPE piece tables + `is_single_atomic_piece` mask."""
        dev = device if device is not None else self.piece_sonar_256.device
        m_spans = len(texts)
        l_max = self.max_pieces

        piece_table_ids = torch.zeros((m_spans, l_max), dtype=torch.long)
        piece_valid = torch.zeros((m_spans, l_max), dtype=torch.bool)
        word_indices = torch.zeros((m_spans, l_max), dtype=torch.long)
        boundary_types = torch.zeros((m_spans, l_max), dtype=torch.long)
        is_atomic = torch.zeros((m_spans,), dtype=torch.bool)
        has_alpha_pieces = torch.zeros((m_spans,), dtype=torch.bool)

        for row_i, raw_text in enumerate(texts):
            txt = raw_text or ""
            has_digits = bool(_DIGIT_RE.search(txt))
            words = [w.lower() for w in _ALPHA_WORD_RE.findall(txt)]
            if self.strip_leading_en_articles:
                while len(words) > 1 and words[0] in _LEADING_EN_ARTICLES:
                    words = words[1:]

            flat_pids: List[int] = []
            flat_wids: List[int] = []
            flat_btypes: List[int] = []

            for w_i, w in enumerate(words):
                en_ids = self.cartridge._encode_lower_word(w)
                n_sub = len(en_ids)
                for sub_k, en_id in enumerate(en_ids):
                    if len(flat_pids) >= l_max:
                        break
                    t_idx = int(en_id - N_SPECIAL) + 1  # 1 .. n_pieces
                    if n_sub == 1:
                        b_type = BOUNDARY_WHOLE_WORD
                    elif sub_k == 0:
                        b_type = BOUNDARY_WORD_PREFIX
                    elif sub_k == n_sub - 1:
                        b_type = BOUNDARY_WORD_SUFFIX
                    else:
                        b_type = BOUNDARY_WORD_MIDDLE
                    flat_pids.append(t_idx)
                    flat_wids.append(min(w_i, l_max))
                    flat_btypes.append(b_type)
                if len(flat_pids) >= l_max:
                    break

            n_p = len(flat_pids)
            if n_p > 0:
                has_alpha_pieces[row_i] = True
                piece_table_ids[row_i, :n_p] = torch.tensor(flat_pids, dtype=torch.long)
                piece_valid[row_i, :n_p] = True
                word_indices[row_i, :n_p] = torch.tensor(flat_wids, dtype=torch.long)
                boundary_types[row_i, :n_p] = torch.tensor(flat_btypes, dtype=torch.long)

            if len(words) == 1 and n_p == 1 and not has_digits:
                # Confirm the single word truly produced 1 piece (wasn't truncated at l_max=1)
                if len(self.cartridge._encode_lower_word(words[0])) == 1:
                    is_atomic[row_i] = True

        pids_dev = piece_table_ids.to(device=dev)
        pvalid_dev = piece_valid.to(device=dev)
        c_base_64 = self._compute_c_base_64_from_ids(pids_dev, pvalid_dev)

        return {
            "piece_table_ids": pids_dev,
            "piece_valid_mask": pvalid_dev,
            "word_indices": word_indices.to(device=dev),
            "boundary_types": boundary_types.to(device=dev),
            "is_single_atomic_piece": is_atomic.to(device=dev),
            "has_alpha_pieces": has_alpha_pieces.to(device=dev),
            "c_base_64": c_base_64,
        }

    def _compute_c_base_64_from_ids(
        self,
        piece_table_ids: torch.Tensor,
        piece_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute length-weighted base BPE vector `F.normalize(sum_j (len_j ** 0.75) * piece_sonar_256[j, :64])`."""
        dev = piece_table_ids.device
        with _fp32_autocast_ctx(dev.type):
            table_64 = self.piece_sonar_256[:, : self.concept_dim].to(
                device=dev, dtype=torch.float32
            )
            lens_all = self.piece_lengths.to(device=dev, dtype=torch.float32)

            picked_64 = F.embedding(piece_table_ids, table_64)  # (M, L_p, 64)
            picked_len = lens_all[piece_table_ids]  # (M, L_p)
            weights = (picked_len.clamp(min=0.0) ** 0.75) * piece_valid_mask.float()
            weighted_sum = (picked_64 * weights.unsqueeze(-1)).sum(dim=1)  # (M, 64)

            has_any = piece_valid_mask.any(dim=-1, keepdim=True)
            normed = F.normalize(weighted_sum, p=2, dim=-1, eps=1e-8)
            return torch.where(has_any, normed, torch.zeros_like(normed))

    @torch.no_grad()
    def extract_embedded_ascii_bpe_64(
        self,
        texts: Sequence[str],
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract `(ascii_id_sonar_64, has_ascii_id)` from embedded ASCII substrings inside ZH spans."""
        dev = device if device is not None else self.piece_sonar_256.device
        ascii_only_texts: List[str] = []
        has_ascii_list: List[bool] = []
        for raw_txt in texts:
            ascii_words = _ALPHA_WORD_RE.findall(raw_txt or "")
            if ascii_words:
                ascii_only_texts.append(" ".join(ascii_words))
                has_ascii_list.append(True)
            else:
                ascii_only_texts.append("")
                has_ascii_list.append(False)

        has_ascii_t = torch.tensor(has_ascii_list, device=dev, dtype=torch.bool)
        if not any(has_ascii_list):
            return (
                torch.zeros((len(texts), self.concept_dim), device=dev, dtype=torch.float32),
                has_ascii_t,
            )

        tok_info = self.tokenize_en_spans_to_bpe(ascii_only_texts, device=dev)
        return tok_info["c_base_64"], (has_ascii_t & tok_info["has_alpha_pieces"])

    def forward_en_from_features(
        self,
        bpe_batch: Dict[str, torch.Tensor],
        feat_en_summary: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run English BPE + `ENBPEConstituentComposer` on pre-tokenized BPE tensors + P1 summary."""
        dev = feat_en_summary.device
        pids = bpe_batch["piece_table_ids"].to(device=dev)
        pvalid = bpe_batch["piece_valid_mask"].to(device=dev)
        wids = bpe_batch["word_indices"].to(device=dev)
        btypes = bpe_batch["boundary_types"].to(device=dev)
        is_atomic = bpe_batch["is_single_atomic_piece"].to(device=dev)

        with _fp32_autocast_ctx(dev.type):
            table_256 = self.piece_sonar_256.to(device=dev, dtype=torch.float32)
            piece_embs_256 = F.embedding(pids, table_256)
            c_base_64 = self._compute_c_base_64_from_ids(pids, pvalid)
            return self.en_composer(
                piece_embs_256=piece_embs_256,
                piece_valid_mask=pvalid,
                word_indices=wids,
                boundary_types=btypes,
                c_base_64=c_base_64,
                is_single_atomic_piece=is_atomic,
                p1_summary_feat=feat_en_summary.float(),
            )

    def forward_zh_from_features(
        self,
        feat_zh: torch.Tensor,
        ascii_id_sonar_64: Optional[torch.Tensor] = None,
        has_ascii_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run `ZHConstituentAdapter` on pre-extracted `3 * d_model` frozen `P1 v3` span features."""
        return self.zh_adapter(
            feat_zh=feat_zh,
            ascii_id_sonar_64=ascii_id_sonar_64,
            has_ascii_id=has_ascii_id,
        )

    def forward_constituents(
        self,
        span_texts: Sequence[str],
        p1_span_feats: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Route mixed ZH / EN isolated constituents to `ZHConstituentAdapter` or `ENBPEConstituentComposer`."""
        m_total = len(span_texts)
        feat_zh_all = p1_span_feats["feat_zh"]
        feat_en_all = p1_span_feats["feat_en_summary"]
        dev = feat_zh_all.device

        if m_total == 0:
            return torch.zeros((0, self.concept_dim), device=dev, dtype=torch.float32)

        zh_idx_list: List[int] = []
        en_idx_list: List[int] = []
        for i, txt in enumerate(span_texts):
            if is_cjk_constituent(txt):
                zh_idx_list.append(i)
            else:
                en_idx_list.append(i)

        out_64 = torch.zeros((m_total, self.concept_dim), device=dev, dtype=torch.float32)

        if zh_idx_list:
            zh_idx_t = torch.tensor(zh_idx_list, device=dev, dtype=torch.long)
            zh_texts = [span_texts[i] for i in zh_idx_list]
            ascii_64, has_ascii = self.extract_embedded_ascii_bpe_64(zh_texts, device=dev)
            zh_pred = self.forward_zh_from_features(
                feat_zh=feat_zh_all.index_select(0, zh_idx_t),
                ascii_id_sonar_64=ascii_64,
                has_ascii_id=has_ascii,
            )
            out_64 = out_64.index_copy(0, zh_idx_t, zh_pred)

        if en_idx_list:
            en_idx_t = torch.tensor(en_idx_list, device=dev, dtype=torch.long)
            en_texts = [span_texts[i] for i in en_idx_list]
            bpe_batch = self.tokenize_en_spans_to_bpe(en_texts, device=dev)
            en_pred, _ = self.forward_en_from_features(
                bpe_batch=bpe_batch,
                feat_en_summary=feat_en_all.index_select(0, en_idx_t),
            )
            out_64 = out_64.index_copy(0, en_idx_t, en_pred)

        return out_64

    def forward(
        self,
        span_ids: torch.Tensor,
        span_texts: Sequence[str],
        encoder_or_ug: Union[HolographicCharEncoderV3CUDA, ug_mod.P1UGRoleFrameEncoder],
        span_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """End-to-end constituent concept forward from packed `(M, L_s)` token IDs + decoded strings."""
        p1_feats = extract_frozen_p1v3_span_features(
            encoder_or_ug=encoder_or_ug,
            span_ids=span_ids,
            span_mask=span_mask,
        )
        return self.forward_constituents(span_texts=span_texts, p1_span_feats=p1_feats)


# ---------------------------------------------------------------------------
# 6. Clean Drop-In Attachment & Character-to-BPE Constituent Span Bridge
# ---------------------------------------------------------------------------


def _is_ascii_alnum_tid(tid: int) -> bool:
    """Return True iff `tid` is an ASCII digit/letter (`[0-9A-Za-z]`) in `CharTokenizer`."""
    return (48 <= tid <= 57) or (65 <= tid <= 90) or (97 <= tid <= 122)


def get_span_boundary_punct_token_ids(
    char_tok: Optional[CharTokenizer] = None,
) -> FrozenSet[int]:
    """Return cached `CharTokenizer` token-ID set for ASCII & CJK boundary punctuation/whitespace."""
    global _DEFAULT_PUNCT_ID_CACHE
    if char_tok is not None:
        cached = getattr(char_tok, "_stage2a_punct_id_set", None)
        if cached is not None:
            return cached
    elif _DEFAULT_PUNCT_ID_CACHE is not None:
        return _DEFAULT_PUNCT_ID_CACHE

    tok = char_tok if char_tok is not None else CharTokenizer()
    unk_id = int(getattr(tok, "unk_token_id", -1))
    ids: Set[int] = set(ug_mod.DEFAULT_CLAUSE_DELIM_IDS) | set(ug_mod.DEFAULT_TERMINAL_PUNCT_IDS)
    for ch in SPAN_BOUNDARY_PUNCT_CHARS:
        if ord(ch) < 128:
            ids.add(ord(ch))
        enc = tok.encode(ch, add_special_tokens=False)
        if len(enc) == 1 and int(enc[0]) != unk_id:
            ids.add(int(enc[0]))

    frozen_ids = frozenset(ids)
    if char_tok is not None:
        setattr(char_tok, "_stage2a_punct_id_set", frozen_ids)
    else:
        _DEFAULT_PUNCT_ID_CACHE = frozen_ids
    return frozen_ids


def trim_span_boundary_punct_ids(
    toks: Sequence[int],
    punct_ids: FrozenSet[int],
    pad_id: int = 256,
) -> List[int]:
    """Filter `pad_id` and strip leading/trailing ASCII & CJK punctuation/whitespace token IDs."""
    arr = [int(t) for t in toks if int(t) != int(pad_id)]
    lo = 0
    hi = len(arr)
    while lo < hi and arr[lo] in punct_ids:
        lo += 1
    while hi > lo and arr[hi - 1] in punct_ids:
        hi -= 1
    return arr[lo:hi]


def pool_ascii_word_role_logits(
    x_ids: torch.Tensor,
    tok_role_logits: torch.Tensor,
    clause_id: Optional[torch.Tensor] = None,
    pad_id: int = 256,
) -> Tuple[torch.Tensor, List[List[Tuple[int, int]]]]:
    """Pool `tok_role_logits` across maximal contiguous clause-local ASCII `[A-Za-z0-9]+` word runs.

    Bug Fix 4 (Task 134 Run-3 Polish — Character-to-BPE Constituent Span Extraction Bridge):
      1) Problem Solved:
         Pass-1 operates at character granularity (`CharTokenizer`, tagging ASCII spaces `' '` as
         `ROLE_OTHER`), while Pass-2 (`AlphaBPECartridge` + `ZHConstituentAdapter`) embeds clean
         constituents. Directly taking per-character `argmax` and `[x_row[idx] for idx in idxs]`
         caused four interface defects: (a) non-adjacent English words dropped `' '` and glued into
         OOV tokens (`"red fox" -> "redfox"`, `"Shard Alpha" -> "ShardAlphab"`), (b) 1 boundary
         letter occasionally sheared across roles (`"fox" + "hunter" -> "fo" + "xhunter"`),
         (c) clause/terminal punctuation (`"；"`, `"。"`) remained attached to Clause-1 spans
         (`"；化学导师"`, `"催化小组。"`), flipping 2-clause canonical `sort_order`, and (d) oblique
         prepositions (`"to Vault Delta"`) retained leading `"to"`/`"by"`.
      2) Resolution Logic:
         (a) Average `tok_role_logits` across maximal contiguous `[A-Za-z0-9]+` runs within each
             clause before `argmax` (leaving CJK characters at character granularity);
         (b) Re-insert ASCII space `32` whenever selected ASCII indices jump across a gap
             (`idxs[m] > idxs[m - 1] + 1`);
         (c) Strip leading/trailing ASCII & CJK punctuation token IDs (`SPAN_BOUNDARY_PUNCT_CHARS`)
             both during Pass-2 extraction and inside `embed_span_id_sequences` before cache lookup;
         (d) Extend `_LEADING_EN_ARTICLES` to `("the", "a", "an", "to", "by")` when `len(words) > 1`.
      3) Subsequent Development Caveats:
         Logit pooling runs on a detached Pass-2 copy of `tok_role_logits`, leaving Pass-1's raw
         `out["tok_role_logits"]` tensor 100% bit-identical (`max_abs_diff == 0.0`). Keep CJK tokens
         (`tid >= 128`) unpooled because adjacent CJK characters frequently span `ARG0 + PRED`
         without whitespace delimiters.
    """
    bsz, seq_len = x_ids.shape
    x_cpu = x_ids.detach().cpu()
    pooled_cpu = tok_role_logits.detach().float().cpu().clone()
    cl_cpu = clause_id.detach().cpu() if clause_id is not None else None
    p_id = int(pad_id)

    word_spans_batch: List[List[Tuple[int, int]]] = []
    for b in range(bsz):
        x_row = x_cpu[b].tolist()
        cl_row = cl_cpu[b].tolist() if cl_cpu is not None else None
        row_spans: List[Tuple[int, int]] = [(i, i + 1) for i in range(seq_len)]
        pos = 0
        while pos < seq_len:
            tid = int(x_row[pos])
            if tid != p_id and _is_ascii_alnum_tid(tid):
                end = pos + 1
                while end < seq_len:
                    nxt_tid = int(x_row[end])
                    if nxt_tid == p_id or not _is_ascii_alnum_tid(nxt_tid):
                        break
                    if cl_row is not None and cl_row[end] != cl_row[pos]:
                        break
                    end += 1
                if end - pos > 1:
                    pooled_cpu[b, pos:end] = pooled_cpu[b, pos:end].mean(dim=0, keepdim=True)
                    span_pair = (pos, end)
                    for k_pos in range(pos, end):
                        row_spans[k_pos] = span_pair
                pos = end
            else:
                pos += 1
        word_spans_batch.append(row_spans)

    return pooled_cpu.to(device=tok_role_logits.device, dtype=tok_role_logits.dtype), word_spans_batch


def reconstruct_constituent_span_ids(
    x_row: Sequence[int],
    idxs: Sequence[int],
    punct_ids: FrozenSet[int],
    pad_id: int = 256,
    max_span_len: int = 48,
) -> List[int]:
    """Reconstruct constituent token IDs from sorted `idxs`, preserving inter-word ASCII spaces
    (`32`) across non-adjacent ASCII runs and trimming leading/trailing punctuation.
    """
    p_id = int(pad_id)
    raw_toks: List[int] = []
    prev_kept_pos: Optional[int] = None
    for pos in idxs:
        p_idx = int(pos)
        tid = int(x_row[p_idx])
        if tid == p_id:
            continue
        if prev_kept_pos is not None and raw_toks:
            prev_tid = int(x_row[prev_kept_pos])
            if p_idx > prev_kept_pos + 1 and prev_tid < 128 and tid < 128:
                if raw_toks[-1] != 32 and tid != 32:
                    raw_toks.append(32)
        raw_toks.append(tid)
        prev_kept_pos = p_idx
    return trim_span_boundary_punct_ids(raw_toks, punct_ids=punct_ids, pad_id=p_id)[
        : int(max_span_len)
    ]


@torch.no_grad()
def _extract_and_embed_constituents_pass2_with_concept_head(
    self: ug_mod.P1UGRoleFrameEncoder,
    x_ids: torch.Tensor,
    tok_role_logits: torch.Tensor,
    routed: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Word-atomic, space-preserving, punctuation-trimmed Pass-2 constituent extractor when
    `MountableBilingualConceptHead` is attached (falling back to `#133` when `None`).
    """
    if getattr(self, "concept_head", None) is None:
        orig_fn = getattr(self, "_orig_133_extract_and_embed_constituents_pass2", None)
        if orig_fn is not None:
            return orig_fn(x_ids, tok_role_logits, routed)
        return ug_mod.P1UGRoleFrameEncoder._extract_and_embed_constituents_pass2(
            self, x_ids=x_ids, tok_role_logits=tok_role_logits, routed=routed
        )

    bsz, seq_len = x_ids.shape
    n_frames = self.role_frame_pooler.num_frames
    char_tok: CharTokenizer = getattr(self, "_concept_char_tokenizer", None) or CharTokenizer()
    punct_ids = get_span_boundary_punct_token_ids(char_tok)
    pad_id = int(self.pad_token_id)

    x_cpu = x_ids.detach().cpu()
    pooled_logits_cpu, word_spans_batch = pool_ascii_word_role_logits(
        x_cpu,
        tok_role_logits.detach().float().cpu(),
        pad_id=pad_id,
    )
    pred_roles_cpu = pooled_logits_cpu.argmax(dim=-1)  # (B, L)
    same_cl_cpu = routed["same_clause_kl"].detach().cpu()  # (B, K_e, L)
    f_act_cpu = routed["active_frame_mask"].detach().cpu()  # (B, K_e)
    arg2_pres_cpu = routed["arg2_presence"].detach().cpu()  # (B, K_e)
    attn_cpu = routed["role_attn"].detach().float().cpu().clone()  # (B, K_e, 4, L)

    # Pool fallback `role_attn` scores across contiguous ASCII words as well
    for b in range(bsz):
        pos = 0
        row_sp = word_spans_batch[b]
        while pos < seq_len:
            ws, we = row_sp[pos]
            if we - ws > 1:
                attn_cpu[b, :, :, ws:we] = attn_cpu[b, :, :, ws:we].mean(dim=-1, keepdim=True)
            pos = we

    span_queries: List[List[int]] = []
    coords: List[Tuple[int, int, int]] = []
    role_ids_target = (
        ug_mod.ROLE_PRED,
        ug_mod.ROLE_ARG0,
        ug_mod.ROLE_ARG1,
        ug_mod.ROLE_ARG2,
    )

    for b in range(bsz):
        x_row = x_cpu[b].tolist()
        pr_row = pred_roles_cpu[b]
        row_sp = word_spans_batch[b]
        is_punct_row = torch.tensor([int(t) in punct_ids for t in x_row], dtype=torch.bool)
        for k in range(n_frames):
            if not bool(f_act_cpu[b, k].item()):
                continue
            in_cl = same_cl_cpu[b, k]
            if not bool(in_cl.any().item()):
                continue
            in_cl_content = in_cl & (~is_punct_row)
            eff_cl = in_cl_content if bool(in_cl_content.any().item()) else in_cl

            for r_slot, r_tok_id in enumerate(role_ids_target):
                sel_mask = eff_cl & (pr_row == r_tok_id)
                if bool(sel_mask.any().item()):
                    idxs = torch.nonzero(sel_mask, as_tuple=False).view(-1).tolist()
                elif r_slot == 3:
                    if float(arg2_pres_cpu[b, k].item()) <= 0.15:
                        continue
                    scores = attn_cpu[b, k, r_slot].masked_fill(~eff_cl, -1e9)
                    k_top = min(2, int(eff_cl.sum().item()))
                    raw_top = torch.topk(scores, k=k_top).indices.tolist()
                    expanded = {
                        p_i
                        for idx in raw_top
                        for p_i in range(row_sp[idx][0], row_sp[idx][1])
                        if bool(eff_cl[p_i].item())
                    }
                    idxs = sorted(expanded)
                else:
                    scores = attn_cpu[b, k, r_slot].masked_fill(~eff_cl, -1e9)
                    k_top = min(3, int(eff_cl.sum().item()))
                    raw_top = torch.topk(scores, k=k_top).indices.tolist()
                    expanded = {
                        p_i
                        for idx in raw_top
                        for p_i in range(row_sp[idx][0], row_sp[idx][1])
                        if bool(eff_cl[p_i].item())
                    }
                    idxs = sorted(expanded)

                span_toks = reconstruct_constituent_span_ids(
                    x_row,
                    idxs,
                    punct_ids=punct_ids,
                    pad_id=pad_id,
                    max_span_len=self.max_span_len,
                )
                if span_toks:
                    span_queries.append(span_toks)
                    coords.append((b, k, r_slot))

    out_64 = torch.zeros(
        (bsz, n_frames, 4, ug_mod.CONCEPT_SLOT_DIM),
        device=x_ids.device,
        dtype=torch.float32,
    )
    if not span_queries:
        return out_64

    embedded = self.embed_span_id_sequences(span_queries, device=x_ids.device)
    out_cpu = torch.zeros((bsz, n_frames, 4, ug_mod.CONCEPT_SLOT_DIM), dtype=torch.float32)
    emb_cpu = embedded.detach().cpu()
    for q_idx, (b, k, r_slot) in enumerate(coords):
        out_cpu[b, k, r_slot] = emb_cpu[q_idx]
    return out_cpu.to(device=x_ids.device, dtype=torch.float32)


@torch.no_grad()
def _embed_span_id_sequences_with_concept_head(
    self: ug_mod.P1UGRoleFrameEncoder,
    span_seqs: Sequence[Sequence[int]],
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Drop-in replacement for `P1UGRoleFrameEncoder.embed_span_id_sequences` delegating to
    `self.concept_head` when attached, while falling back cleanly to `#133` when `None`.
    """
    concept_head: Optional[MountableBilingualConceptHead] = getattr(self, "concept_head", None)
    if concept_head is None:
        return ug_mod.P1UGRoleFrameEncoder.embed_span_id_sequences(
            self, span_seqs=span_seqs, device=device, batch_size=batch_size
        )

    if not span_seqs:
        return torch.zeros((0, ug_mod.CONCEPT_SLOT_DIM), device=device, dtype=torch.float32)

    char_tok: CharTokenizer = getattr(self, "_concept_char_tokenizer", None) or CharTokenizer()
    punct_ids = get_span_boundary_punct_token_ids(char_tok)
    pad_id = self.pad_token_id
    keys: List[Tuple[int, ...]] = []
    missing_keys: List[Tuple[int, ...]] = []
    missing_set = set()

    for seq in span_seqs:
        trimmed = trim_span_boundary_punct_ids(seq, punct_ids=punct_ids, pad_id=pad_id)[
            : self.max_span_len
        ]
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
        missing_texts: List[str] = []
        for i, k_tup in enumerate(missing_keys):
            k_list = list(k_tup)
            packed[i, : len(k_list)] = torch.tensor(k_list, dtype=torch.long)
            decoded_txt = char_tok.decode(k_list, skip_special_tokens=True).strip(
                SPAN_BOUNDARY_PUNCT_CHARS
            )
            missing_texts.append(decoded_txt)

        nb = device.type == "cuda"
        was_training = concept_head.training
        concept_head.eval()
        try:
            for s in range(0, len(missing_keys), batch_size):
                e = min(s + batch_size, len(missing_keys))
                b_ids = packed[s:e].to(device=device, non_blocking=nb)
                b_mask = (b_ids != pad_id).float()
                b_texts = missing_texts[s:e]
                b_c64 = (
                    concept_head(
                        span_ids=b_ids,
                        span_texts=b_texts,
                        encoder_or_ug=self,
                        span_mask=b_mask,
                    )
                    .detach()
                    .float()
                    .cpu()
                )
                for loc_i, k_tup in enumerate(missing_keys[s:e]):
                    self._span_concept_cache[k_tup] = b_c64[loc_i]
        finally:
            if was_training and not getattr(self, "_concept_head_frozen", True):
                concept_head.train(True)

    zero_c = torch.zeros(ug_mod.CONCEPT_SLOT_DIM, dtype=torch.float32)
    out_cpu = torch.stack(
        [self._span_concept_cache.get(k, zero_c) if k else zero_c for k in keys],
        dim=0,
    )
    return out_cpu.to(device=device, dtype=torch.float32)


def attach_bilingual_concept_head(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    concept_head: Optional[MountableBilingualConceptHead],
    char_tokenizer: Optional[CharTokenizer] = None,
    freeze_concept_head: bool = True,
    ste_norm_floor: float = DEFAULT_STE_NORM_FLOOR,
    ste_grad_scale: float = DEFAULT_STE_GRAD_SCALE,
) -> ug_mod.P1UGRoleFrameEncoder:
    """Attach (or detach when `concept_head=None`) `MountableBilingualConceptHead` onto
    `P1UGRoleFrameEncoder`, keeping `#133` source files untouched and 100% backward compatible.

    On-Demand Zero-Shot Hot-Mount Contract (Chomskyan Autonomy of Syntax & Requirement #44):
      - Hot-mounting onto an autonomously trained `P1UGRoleFrameEncoder` requires `0` post-mount
        syntax re-training steps: Pass-1 outputs (`tok_role_logits`, `clause_head_logits`,
        `frame_polarity`, `h_sub`) remain bit-identical (`max_abs_diff == 0.0`), while Pass-2
        constituent slots (`PRED / ARG0 / ARG1` in `frames`) and `embed_span_id_sequences`
        immediately route through `concept_head` using `ug_encoder.frozen_top_layers` /
        `frozen_final_ln` pristine `P1 v3` snapshots.

    Bug Fix 2a (Task 134 Rework — Norm-Floored & Scaled Straight-Through Concept Bridge):
      1) Problem Solved:
         In `RoleFramePooler._compute_soft_ste_concepts`, `F.normalize(pooled, eps=1e-8)` has
         Jacobian `(I - u u^T) / ||pooled||`. Whenever `||pooled||` became small (either from
         shrunk Ridge singular values or uniform step-0 attention canceling across tokens),
         `loss_equiv` (`tau=0.08`, `12.5x`) amplified STE gradients by `~300x`, overpowering
         `loss_role_ce`, shredding Pass-1 role predictions into scattered character soup
         (`29,706` cache misses, `10.2x` slowdown), and degrading `32-D h_sub` to `0.9779`.
      2) Resolution Logic:
         Bind a safe `_compute_soft_ste_concepts` hook on `ug_encoder.role_frame_pooler` (active
         only while `ug_encoder.concept_head is not None`, restoring `#133`'s exact method when
         detached) that clamps `pooled_norm >= ste_norm_floor` (`0.20`) and scales the STE
         gradient by `ste_grad_scale` (`0.20`), capping the effective STE Lipschitz constant at
         `0.20 / 0.20 = 1.0` so semantic STE guidance stays smooth and subordinate to `loss_role_ce`.
      3) Subsequent Development Caveats:
         Always pair this hook with Stiefel row-orthonormal `tok_ste_proj` calibration
         (`calibrate_ste_bridge_to_concept_head`) so `tok_64` retains unit spectral norm.
    """
    ug_encoder.clear_span_concept_cache()
    if char_tokenizer is not None:
        ug_encoder._concept_char_tokenizer = char_tokenizer
    elif not hasattr(ug_encoder, "_concept_char_tokenizer"):
        ug_encoder._concept_char_tokenizer = CharTokenizer()

    ug_encoder._ste_norm_floor = max(float(ste_norm_floor), 1e-4)
    ug_encoder._ste_grad_scale = float(ste_grad_scale)

    pooler = ug_encoder.role_frame_pooler
    if concept_head is None:
        ug_encoder.concept_head = None
        ug_encoder._concept_head_frozen = False
        orig_soft = getattr(pooler, "_orig_133_compute_soft_ste_concepts", None)
        if orig_soft is not None:
            pooler._compute_soft_ste_concepts = orig_soft
        orig_pass2 = getattr(ug_encoder, "_orig_133_extract_and_embed_constituents_pass2", None)
        if orig_pass2 is not None:
            ug_encoder._extract_and_embed_constituents_pass2 = orig_pass2
        return ug_encoder

    target_dev = pooler.W_concept_weight.device
    concept_head = concept_head.to(device=target_dev)
    if freeze_concept_head:
        for p in concept_head.parameters():
            p.requires_grad_(False)
        concept_head.eval()

    ug_encoder.concept_head = concept_head
    ug_encoder._concept_head_frozen = bool(freeze_concept_head)

    if not hasattr(pooler, "_orig_133_compute_soft_ste_concepts"):
        pooler._orig_133_compute_soft_ste_concepts = pooler._compute_soft_ste_concepts
    if not hasattr(ug_encoder, "_orig_133_extract_and_embed_constituents_pass2"):
        ug_encoder._orig_133_extract_and_embed_constituents_pass2 = (
            ug_encoder._extract_and_embed_constituents_pass2
        )
    ug_encoder._extract_and_embed_constituents_pass2 = types.MethodType(
        _extract_and_embed_constituents_pass2_with_concept_head, ug_encoder
    )

    orig_soft_ste = pooler._orig_133_compute_soft_ste_concepts

    def _safe_compute_soft_ste_concepts(
        self_pooler: ug_mod.RoleFramePooler,
        role_attn: torch.Tensor,
        h_tokens_src: torch.Tensor,
        x_ids: torch.Tensor,
        clause_id: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if getattr(ug_encoder, "concept_head", None) is None:
            return orig_soft_ste(
                role_attn,
                h_tokens_src,
                x_ids=x_ids,
                clause_id=clause_id,
                valid_mask=valid_mask,
            )
        dev_type = h_tokens_src.device.type
        with _fp32_autocast_ctx(dev_type):
            is_non_ascii = (x_ids >= 128) & valid_mask
            same_c = clause_id.unsqueeze(2) == clause_id.unsqueeze(1)
            clause_is_zh = (same_c & is_non_ascii.unsqueeze(1)).any(dim=-1)
            mu_zh = self_pooler.mu_zh_tok.to(device=h_tokens_src.device, dtype=torch.float32)
            mu_en = self_pooler.mu_en_tok.to(device=h_tokens_src.device, dtype=torch.float32)
            mu_t = torch.where(clause_is_zh.unsqueeze(-1), mu_zh, mu_en)
            h_u = F.normalize(h_tokens_src.float() - mu_t, p=2, dim=-1, eps=1e-8)
            h_u = torch.where(valid_mask.unsqueeze(-1), h_u, torch.zeros_like(h_u))
            w_tok = self_pooler.tok_ste_proj.to(device=h_u.device, dtype=torch.float32)
            tok_64 = F.linear(h_u, w_tok)
            pooled = torch.einsum("bkrl,bld->bkrd", role_attn, tok_64)

            n_floor = float(getattr(ug_encoder, "_ste_norm_floor", DEFAULT_STE_NORM_FLOOR))
            g_scale = float(getattr(ug_encoder, "_ste_grad_scale", DEFAULT_STE_GRAD_SCALE))
            pooled_norm = pooled.norm(p=2, dim=-1, keepdim=True).clamp(min=n_floor)
            soft_raw = pooled / pooled_norm
            if torch.is_grad_enabled() and g_scale != 1.0:
                return soft_raw.detach() + g_scale * (soft_raw - soft_raw.detach())
            return soft_raw

    pooler._compute_soft_ste_concepts = types.MethodType(_safe_compute_soft_ste_concepts, pooler)

    if not getattr(ug_encoder, "_stage2a_hooks_bound", False):
        orig_train = ug_encoder.train
        orig_get_config = ug_encoder.get_config

        def _train_with_frozen_concept_head(
            self_ug: ug_mod.P1UGRoleFrameEncoder, mode: bool = True
        ) -> ug_mod.P1UGRoleFrameEncoder:
            orig_train(mode)
            ch = getattr(self_ug, "concept_head", None)
            if ch is not None and getattr(self_ug, "_concept_head_frozen", True):
                ch.eval()
            return self_ug

        def _get_config_with_concept_head(
            self_ug: ug_mod.P1UGRoleFrameEncoder,
        ) -> Dict[str, Any]:
            cfg = orig_get_config()
            ch = getattr(self_ug, "concept_head", None)
            if ch is not None:
                cfg["ug_version"] = "p1_ug_role_frame_stage2a_cartridge_134"
                cfg["concept_head"] = "MountableBilingualConceptHead"
                cfg["cartridge_n_pieces"] = int(ch.n_pieces)
                cfg["concept_head_frozen"] = bool(getattr(self_ug, "_concept_head_frozen", True))
                cfg["ste_norm_floor"] = float(
                    getattr(self_ug, "_ste_norm_floor", DEFAULT_STE_NORM_FLOOR)
                )
                cfg["ste_grad_scale"] = float(
                    getattr(self_ug, "_ste_grad_scale", DEFAULT_STE_GRAD_SCALE)
                )
            return cfg

        ug_encoder.embed_span_id_sequences = types.MethodType(
            _embed_span_id_sequences_with_concept_head, ug_encoder
        )
        ug_encoder.train = types.MethodType(_train_with_frozen_concept_head, ug_encoder)
        ug_encoder.get_config = types.MethodType(_get_config_with_concept_head, ug_encoder)
        ug_encoder.attach_bilingual_concept_head = types.MethodType(
            lambda self_ug, ch, char_tok=None, freeze=True: attach_bilingual_concept_head(
                self_ug, ch, char_tokenizer=char_tok, freeze_concept_head=freeze
            ),
            ug_encoder,
        )
        ug_encoder._stage2a_hooks_bound = True

    return ug_encoder


class Stage2AP1UGRoleFrameEncoder(ug_mod.P1UGRoleFrameEncoder):
    """Subclass of `P1UGRoleFrameEncoder` with native `attach_bilingual_concept_head` support."""

    def __init__(
        self,
        backbone: HolographicCharEncoderV3CUDA,
        concept_head: Optional[MountableBilingualConceptHead] = None,
        char_tokenizer: Optional[CharTokenizer] = None,
        freeze_concept_head: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(backbone=backbone, **kwargs)
        self.concept_head: Optional[MountableBilingualConceptHead] = None
        self._concept_head_frozen: bool = bool(freeze_concept_head)
        self._concept_char_tokenizer: CharTokenizer = char_tokenizer or CharTokenizer()
        if concept_head is not None:
            self.attach_bilingual_concept_head(
                concept_head=concept_head,
                char_tokenizer=self._concept_char_tokenizer,
                freeze_concept_head=freeze_concept_head,
            )

    def attach_bilingual_concept_head(
        self,
        concept_head: Optional[MountableBilingualConceptHead],
        char_tokenizer: Optional[CharTokenizer] = None,
        freeze_concept_head: bool = True,
    ) -> "Stage2AP1UGRoleFrameEncoder":
        attach_bilingual_concept_head(
            self,
            concept_head=concept_head,
            char_tokenizer=char_tokenizer,
            freeze_concept_head=freeze_concept_head,
        )
        return self


@torch.no_grad()
def calibrate_ste_bridge_to_concept_head(
    ug_encoder: ug_mod.P1UGRoleFrameEncoder,
    sample_items: Sequence[Dict[str, Any]],
    device: torch.device,
    ridge_lambda: float = 25.0,
) -> Dict[str, float]:
    """Align `role_frame_pooler.{mu_zh_tok, mu_en_tok, tok_ste_proj}` with the attached
    `MountableBilingualConceptHead` `64-D` coordinate system on the row-orthonormal Stiefel manifold.

    Bug Fix 2b (Task 134 Rework — Stiefel Polar Orthonormalization of `tok_ste_proj`):
      1) Problem Solved:
         Writing raw rank-deficient Ridge weights (`N_sp = 192 < d_in = 1024, lam = 25.0`) directly
         into `tok_ste_proj (64, d_in)` shrank its singular values by `~25x` (`||pooled|| ~ 0.03`
         vs `#133`'s `~0.50`), causing `1 / ||pooled||` gradient explosion in `_compute_soft_ste_concepts`.
      2) Resolution Logic:
         Solve the closed-form FP64 Ridge matrix `w_ridge = w_t.t() (64, d_in)` and project it onto
         the Stiefel manifold via its exact FP64 SVD polar factor `w_ortho = u_s @ vh_s`
         (`w_ortho @ w_ortho.T == I_64` when `d_in >= 64`, else `w_ortho.T @ w_ortho == I_{d_in}`),
         preserving exact unit spectral norm `1.0` while maximally rotationally aligning token
         states with `SonarConceptBasis` `64-D`.
      3) Subsequent Development Caveats:
         Never assign unnormalized regression weights to `tok_ste_proj`; verify
         `||tok_ste_proj @ tok_ste_proj.T - I||_max < 1e-5` whenever recalibrating.
    """
    concept_head: Optional[MountableBilingualConceptHead] = getattr(
        ug_encoder, "concept_head", None
    )
    if concept_head is None or not sample_items:
        return {
            "ste_aligned_cos": 0.0,
            "ste_ridge_cos": 0.0,
            "ste_ortho_cos": 0.0,
            "orthonormal_max_err": 0.0,
            "num_spans": 0,
        }

    ug_encoder.eval()
    pad_id = int(ug_encoder.pad_token_id)
    seqs = [it["token_ids"] for it in sample_items]
    max_l = max((len(s) for s in seqs), default=1)
    packed = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            packed[i, : len(s)] = torch.tensor(s[:max_l], dtype=torch.long)

    ids_dev = packed.to(device=device)
    out_tok = ug_encoder.encode_ug(
        ids_dev,
        attention_mask=(ids_dev != pad_id).float(),
        compute_hsub=False,
        compute_isolated_concepts=False,
    )
    htok_cpu = out_tok["h_tokens_frozen"].detach().float().cpu()
    cmask_cpu = out_tok["content_mask"].detach().cpu()

    zh_toks = [
        htok_cpu[i][cmask_cpu[i]]
        for i, it in enumerate(sample_items)
        if it.get("lang") == "zh" and bool(cmask_cpu[i].any())
    ]
    en_toks = [
        htok_cpu[i][cmask_cpu[i]]
        for i, it in enumerate(sample_items)
        if it.get("lang") == "en" and bool(cmask_cpu[i].any())
    ]
    pooler_dev = ug_encoder.role_frame_pooler.tok_ste_proj.device

    mu_zh = (
        torch.cat(zh_toks, dim=0).mean(dim=0)
        if zh_toks
        else torch.zeros(ug_encoder.d_model, dtype=torch.float32)
    )
    mu_en = (
        torch.cat(en_toks, dim=0).mean(dim=0)
        if en_toks
        else torch.zeros(ug_encoder.d_model, dtype=torch.float32)
    )
    ug_encoder.role_frame_pooler.mu_zh_tok.copy_(mu_zh.to(device=pooler_dev, dtype=torch.float32))
    ug_encoder.role_frame_pooler.mu_en_tok.copy_(mu_en.to(device=pooler_dev, dtype=torch.float32))

    span_tok_vecs: List[torch.Tensor] = []
    span_id_queries: List[List[int]] = []
    for i, it in enumerate(sample_items):
        mu_i = mu_zh if it.get("lang") == "zh" else mu_en
        t_ids = it["token_ids"]
        for (_c_idx, _r_id), idxs in it.get("clause_spans", {}).items():
            valid_idxs = [idx for idx in idxs if 0 <= idx < len(t_ids) and idx < max_l]
            if not valid_idxs:
                continue
            h_sp = htok_cpu[i, valid_idxs] - mu_i.unsqueeze(0)
            h_sp_u = F.normalize(h_sp, p=2, dim=-1, eps=1e-8).mean(dim=0)
            span_tok_vecs.append(F.normalize(h_sp_u, p=2, dim=-1, eps=1e-8))
            span_id_queries.append([t_ids[idx] for idx in valid_idxs])

    if len(span_tok_vecs) < 4:
        return {
            "ste_aligned_cos": 0.0,
            "ste_ridge_cos": 0.0,
            "ste_ortho_cos": 0.0,
            "orthonormal_max_err": 0.0,
            "num_spans": len(span_tok_vecs),
        }

    x_mat = torch.stack(span_tok_vecs, dim=0).to(torch.float64)  # (N_sp, d_model)
    y_mat = (
        ug_encoder.embed_span_id_sequences(span_id_queries, device=device)
        .detach()
        .cpu()
        .to(torch.float64)
    )  # (N_sp, 64)

    n_sp, d_in = x_mat.shape
    reg = max(float(ridge_lambda), 1e-6)
    if n_sp >= d_in:
        gram = x_mat.t() @ x_mat + reg * torch.eye(d_in, dtype=torch.float64)
        w_t = torch.linalg.solve(gram, x_mat.t() @ y_mat)
    else:
        k_mat = x_mat @ x_mat.t() + reg * torch.eye(n_sp, dtype=torch.float64)
        w_t = x_mat.t() @ torch.linalg.solve(k_mat, y_mat)

    pred_ridge = F.normalize(x_mat @ w_t, p=2, dim=-1, eps=1e-12)
    ste_ridge_cos = float((pred_ridge * y_mat).sum(dim=-1).mean().item())

    # Project onto row-orthonormal Stiefel manifold via FP64 SVD polar decomposition
    w_ridge = w_t.t().contiguous()  # (64, d_in)
    u_s, _s_vals, vh_s = torch.linalg.svd(w_ridge, full_matrices=False)
    w_ortho = (u_s @ vh_s).contiguous()  # (64, d_in)

    if d_in >= w_ortho.size(0):
        eye_chk = torch.eye(w_ortho.size(0), dtype=torch.float64)
        ortho_err = float(((w_ortho @ w_ortho.t()) - eye_chk).abs().max().item())
    else:
        eye_chk = torch.eye(d_in, dtype=torch.float64)
        ortho_err = float(((w_ortho.t() @ w_ortho) - eye_chk).abs().max().item())

    ug_encoder.role_frame_pooler.tok_ste_proj.copy_(
        w_ortho.to(device=pooler_dev, dtype=torch.float32)
    )
    pred_ortho = F.normalize(x_mat @ w_ortho.t(), p=2, dim=-1, eps=1e-12)
    ste_ortho_cos = float((pred_ortho * y_mat).sum(dim=-1).mean().item())

    return {
        "ste_aligned_cos": ste_ortho_cos,
        "ste_ridge_cos": ste_ridge_cos,
        "ste_ortho_cos": ste_ortho_cos,
        "orthonormal_max_err": ortho_err,
        "num_spans": int(n_sp),
    }


# ---------------------------------------------------------------------------
# 7. Offline Synthetic Stubs for Zero-Network / Zero-HF Sandbox Unit Tests
# ---------------------------------------------------------------------------


class StubSonarTeacher(nn.Module):
    """Deterministic offline cross-lingual stub for `FrozenSonarOnlineTeacherCUDA` (`0` HF downloads).

    Produces reproducible `hidden_size`-D unit vectors where:
      - Registered bilingual concept pairs (`concept_groups`) share high cross-lingual cosine,
      - Bare-span language offsets (`lang_bias_scale`, default mimicking real `SONAR_200` bare-word
        centroids `mu_zh != mu_en`) can be injected cleanly,
      - Embedded ASCII tokens (`Lyra`, `Atlas`, `Kronos`, etc.) inject identical sub-vectors across
        `zho_Hans` and `eng_Latn`,
      - Morphological stems (`comfort` / `comforts` / `comforted`) share stem features plus
        systematic composition shifts.
    """

    def __init__(
        self,
        hidden_size: int = 256,
        src_lang: str = "zho_Hans",
        concept_groups: Sequence[Sequence[str]] = (),
        lang_bias_scale: float = 0.45,
        seed: int = 13499,
    ) -> None:
        super().__init__()
        self._hidden_size = int(hidden_size)
        self.src_lang = str(src_lang)
        self.lang_bias_scale = float(lang_bias_scale)
        self.seed = int(seed)
        self._dummy_param = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)

        self._str_to_group: Dict[str, int] = {}
        self._vec_cache: Dict[str, torch.Tensor] = {}
        for g_idx, grp in enumerate(concept_groups):
            for item in grp:
                norm_k = (item or "").strip().lower()
                if norm_k:
                    self._str_to_group[norm_k] = g_idx

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    def _hash_vec(self, key: str) -> torch.Tensor:
        cached = self._vec_cache.get(key)
        if cached is not None:
            return cached
        digest = hashlib.sha256(f"{self.seed}:{key}".encode("utf-8")).digest()
        seed_int = int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**63 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed_int)
        vec = F.normalize(
            torch.randn(self._hidden_size, generator=gen, dtype=torch.float32), dim=-1
        )
        if len(self._vec_cache) < 32768:
            self._vec_cache[key] = vec
        return vec

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        device: Optional[Union[torch.device, str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_dev = torch.device(device) if device is not None else self._dummy_param.device
        h = self._hidden_size
        if not texts:
            return (
                torch.zeros((0, h), device=out_dev, dtype=torch.float32),
                torch.zeros((0, 0, h), device=out_dev, dtype=torch.float32),
                torch.zeros((0, 0), device=out_dev, dtype=torch.float32),
            )

        shared_bias = 0.55 * self._hash_vec("__global_sonar_center__")
        lang_bias = self.lang_bias_scale * self._hash_vec(f"__lang__:{self.src_lang}")
        rows: List[torch.Tensor] = []

        for raw in texts:
            txt = (raw or "").strip()
            low = txt.lower()
            vec = shared_bias + lang_bias + 0.30 * self._hash_vec(f"exact:{low}")

            g_id = self._str_to_group.get(low)
            if g_id is None and low.endswith("了") and len(low) > 1:
                g_id = self._str_to_group.get(low[:-1])
            if g_id is not None:
                vec = vec + 1.40 * self._hash_vec(f"concept_group:{g_id}")

            # Shared ASCII words & morphological stem coherence
            for w in _ALPHA_WORD_RE.findall(low):
                vec = vec + 0.75 * self._hash_vec(f"ascii_word:{w}")
                for sfx in ("ing", "ed", "es", "s"):
                    if len(w) > len(sfx) + 2 and w.endswith(sfx):
                        vec = vec + 0.55 * self._hash_vec(f"ascii_stem:{w[:-len(sfx)]}")
                        break

            # CJK character n-gram signal
            cjk_chars = [ch for ch in txt if "\u4e00" <= ch <= "\u9fff"]
            for ch in cjk_chars:
                vec = vec + 0.35 * self._hash_vec(f"cjk1:{ch}")
            for i in range(len(cjk_chars) - 1):
                vec = vec + 0.45 * self._hash_vec(f"cjk2:{cjk_chars[i]}{cjk_chars[i + 1]}")

            rows.append(F.normalize(vec, p=2, dim=-1, eps=1e-8))

        e_sonar = torch.stack(rows, dim=0).to(device=out_dev, dtype=torch.float32)
        seq_embs = e_sonar.unsqueeze(1)
        mask = torch.ones((len(texts), 1), device=out_dev, dtype=torch.float32)
        return e_sonar, seq_embs, mask


def build_synthetic_bpe_cartridge(
    atomic_words: Sequence[str] = (
        "hunter",
        "fox",
        "knight",
        "invites",
        "baker",
        "carpenter",
        "tailor",
        "gardener",
        "gateway",
        "lyra",
        "kronos",
        "aegis",
        "service",
        "atlas",
        "acid",
        "solution",
    ),
    subword_pieces: Sequence[str] = (
        "com",
        "forts",
        "pra",
        "ises",
        "swords",
        "man",
        "clean",
        "cleans",
        "cleaned",
        "sculpt",
        "pendul",
        "calibr",
        "oscill",
        "ing",
        "ed",
        "er",
        "or",
        "ist",
        "tion",
    ),
    prior_sentences: Sequence[str] = (),
    vocab_size: int = 320,
    char_tok: Optional[CharTokenizer] = None,
) -> AlphaBPECartridge:
    """Build a fast in-memory `AlphaBPECartridge` for CPU unit tests (0 disk / checkpoint deps)."""
    ctok = char_tok or CharTokenizer()
    wf: collections.Counter = collections.Counter()
    for w in atomic_words:
        lw = w.strip().lower()
        if lw.isascii() and lw.isalpha():
            wf[lw] += 80
    for p in subword_pieces:
        lp = p.strip().lower()
        if lp.isascii() and lp.isalpha():
            wf[lp] += 60

    beats = list(prior_sentences)
    if not beats:
        beats = [
            "the baker calibrates the brass pendulum smoothly",
            "the sculptor polishes the warm lens carefully",
            "magnetic coils oscillate during thermal calibration",
            "storage clusters export encrypted tickets reliably",
        ] * 12
    for b in beats:
        for w in iter_bpe_train_words(b):
            wf.setdefault(w, 4)

    stats = CartridgeStatsAccumulator()
    for b in beats:
        stats.add_beat(b)

    return AlphaBPECartridge.build_from_stats(
        word_freq=wf,
        stats=stats,
        vocab_size=int(vocab_size),
        min_frequency=2,
        char_tok=ctok,
    )


__all__ = [
    "CONCEPT_DIM_64",
    "SONAR_BASIS_DIM_256",
    "MAX_BPE_PIECES_PER_SPAN",
    "DEFAULT_STE_NORM_FLOOR",
    "DEFAULT_STE_GRAD_SCALE",
    "BOUNDARY_PAD",
    "BOUNDARY_WHOLE_WORD",
    "BOUNDARY_WORD_PREFIX",
    "BOUNDARY_WORD_MIDDLE",
    "BOUNDARY_WORD_SUFFIX",
    "SPAN_BOUNDARY_PUNCT_CHARS",
    "is_cjk_constituent",
    "get_span_boundary_punct_token_ids",
    "trim_span_boundary_punct_ids",
    "pool_ascii_word_role_logits",
    "reconstruct_constituent_span_ids",
    "SonarConceptBasis",
    "extract_frozen_p1v3_span_features",
    "ENBPEConstituentComposer",
    "ZHConstituentAdapter",
    "MountableBilingualConceptHead",
    "attach_bilingual_concept_head",
    "Stage2AP1UGRoleFrameEncoder",
    "calibrate_ste_bridge_to_concept_head",
    "StubSonarTeacher",
    "build_synthetic_bpe_cartridge",
]
