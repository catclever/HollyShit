#!/usr/bin/env python3
"""Phase 4 v4.6 Cartridge Left Brain (#126): frozen #098 + mountable LoRA / EN cartridge.

Wraps the **frozen** #098 ``SimplexFlowBrocaV43`` (+ ``AnchorV4ChunkLengthPredictor``) and adds
mountable adapters without touching a single base weight.

Per-beat mode switch (NOT a joint 8k+16k simplex)
-------------------------------------------------
Every beat runs in exactly one of three modes:

* ``zh_exact``  (k=1024 copy beats)   untouched #098 forward / sampler — all LoRA adapters inactive,
  each ``LoRALinear`` returns ``base(x)`` verbatim, so outputs are **bit-exact** with #098.
* ``zh_coarse`` (k=128 free-gen beats) #098 + ``coarse_lora`` (explicitly conditioned: active
  only in this mode — Graveyard #120: never mix exact/coarse in one unconditioned weight).
* ``en``        cartridge vocab ``V_en`` (``AlphaBPECartridge``) + ``en_lora`` + a zero-init
  ``k_mode`` embedding (0 = exact, 1 = coarse) added to ``cond_vec``.

The EN mode is an *EN view* (``EnCartridgeViewV46``) — a ``SimplexFlowBrocaV43`` subclass that
shares every base submodule by reference (blocks + conditioning projections, LoRA-wrapped) and
overrides ``vocab_size / vocab_emb / tok_emb_unit / vocab_head / valid_gate_head /
span_pointer``, so the base ``forward`` / ``compute_loss`` / ``sample_batch_revisable`` logic
(non-autoregressive parallel simplex canvas + revisable rounds, #097) is reused verbatim.

External char-ID contract
-------------------------
``sample_beats`` always returns ``gen_ids`` as #098 CharTokenizer ids (EN beats: cartridge
decode -> text -> ``CharTokenizer.encode``). Cartridge ids are exposed separately as
``gen_word_ids`` (+ ``gen_word_lead`` / ``gen_word_case``).

Adapter files
-------------
``save_adapter_weights`` writes ONLY LoRA tensors (``lora.*``), EN heads (``en.*``) and the
language gate (``gate.*``) to a ``.safetensors`` file — never the base weights. Optional
``storage_dtype=torch.bfloat16`` halves the file; loading casts back to each target's dtype.
"""

from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.p15_en_bpe_cartridge import (
    BOS_ID,
    CASE_LOWER,
    CASE_TITLE,
    CASE_UPPER,
    EOS_ID,
    MASK_ID,
    N_SPECIAL,
    PAD_ID,
    UNK_ID,
    AlphaBPECartridge,
    char_vocab_hash,
    iter_prior_words,
)
from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1

__all__ = [
    "MODES",
    "LoRALinear",
    "inject_lora",
    "strip_lora",
    "EnCartridgeHeadsV46",
    "EnCartridgeViewV46",
    "LangGateV46",
    "noisy_coarse_augment",
    "neutralize_wordless_prior",
    "project_piece_descriptors",
    "CartridgeLeftBrainV46",
    "load_frozen_098",
]

MODES: Tuple[str, ...] = ("zh_exact", "zh_coarse", "en")
COARSE_ADAPTER = "coarse_lora"
EN_ADAPTER = "en_lora"
CHAR_PAD_ID = 256
ADAPTER_FORMAT_VERSION = 2

DEFAULT_BLOCK_TARGETS: Tuple[str, ...] = ("sa_qkv", "sa_out", "ca_q", "ca_kv", "ca_out", "ffn", "adaln")
DEFAULT_TOP_TARGETS: Tuple[str, ...] = (
    "chunk_intent_proj",
    "chunk_feat_proj",
    "z_internal_phrase_proj",
    "macro_feat_proj",
    "macro_kv_proj",
    "ctx_proj",
    "slot_in_proj",
)
_SPECIALS_TO_MASK: Tuple[int, ...] = (UNK_ID, BOS_ID, EOS_ID, MASK_ID)


# ---------------------------------------------------------------------------
# Native multi-adapter LoRA
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` + any number of named LoRA adapters (A kaiming, B zeros, scale a/r).

    With no active adapter ``forward`` returns ``base(x)`` itself (no zero delta is added), which
    is what makes ``zh_exact`` bit-exact with #098.
    """

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base).__name__}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scales: Dict[str, float] = {}
        self.ranks: Dict[str, int] = {}
        self.active_adapter: Optional[str] = None

    # nn.Linear compatibility (some base code reads `.weight.dtype` directly)
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def add_adapter(self, name: str, r: int = 16, alpha: float = 16.0) -> None:
        if name in self.lora_A:
            raise ValueError(f"adapter {name!r} already exists")
        dev, dt = self.base.weight.device, self.base.weight.dtype
        a = torch.empty((int(r), self.in_features), device=dev, dtype=dt)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_A[name] = nn.Parameter(a)
        self.lora_B[name] = nn.Parameter(torch.zeros((self.out_features, int(r)), device=dev, dtype=dt))
        self.scales[name] = float(alpha) / float(r)
        self.ranks[name] = int(r)

    def remove_adapter(self, name: str) -> None:
        if name in self.lora_A:
            del self.lora_A[name]
            del self.lora_B[name]
            self.scales.pop(name, None)
            self.ranks.pop(name, None)
        if self.active_adapter == name:
            self.active_adapter = None

    def set_active_adapter(self, name: Optional[str]) -> None:
        if name is not None and name not in self.lora_A:
            self.active_adapter = None  # adapter not present on this module -> pure base
            return
        self.active_adapter = name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        name = self.active_adapter
        if name is None:
            return out
        a = self.lora_A[name]
        b = self.lora_B[name]
        delta = F.linear(F.linear(x.to(dtype=a.dtype), a), b) * self.scales[name]
        return out + delta.to(dtype=out.dtype)


def _set_submodule(root: nn.Module, qual_name: str, new: nn.Module) -> None:
    parts = qual_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def inject_lora(
    model: nn.Module,
    block_targets: Sequence[str] = DEFAULT_BLOCK_TARGETS,
    top_targets: Sequence[str] = DEFAULT_TOP_TARGETS,
) -> Dict[str, LoRALinear]:
    """Wrap matching ``nn.Linear`` modules in ``LoRALinear`` (idempotent). Returns name -> module.

    Matching: ``blocks.<i>.<t>[...]`` for ``t`` in ``block_targets`` and ``<t>[...]`` for ``t`` in
    ``top_targets`` (first path component). Pass ``block_targets=()`` and e.g.
    ``top_targets=("mlp",)`` for the length predictor.
    """
    bset, tset = set(block_targets), set(top_targets)
    found: Dict[str, LoRALinear] = {}
    to_wrap: List[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            found[name] = mod
            continue
        if not isinstance(mod, nn.Linear) or name.endswith(".base"):
            continue
        parts = name.split(".")
        if parts[0] == "blocks" and len(parts) >= 3:
            hit = parts[2] in bset
        else:
            hit = parts[0] in tset
        if hit:
            to_wrap.append(name)
    for name in to_wrap:
        mod = model.get_submodule(name)
        wrapped = LoRALinear(mod)
        _set_submodule(model, name, wrapped)
        found[name] = wrapped
    return found


def strip_lora(model: nn.Module) -> nn.Module:
    """In-place replace every ``LoRALinear`` by its base ``nn.Linear`` (use on deep copies)."""
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for n in names:
        _set_submodule(model, n, model.get_submodule(n).base)
    return model


# ---------------------------------------------------------------------------
# Language gate
# ---------------------------------------------------------------------------
def noisy_coarse_augment(
    z: torch.Tensor, target_cos: float = 0.65, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Rotate each row of ``z`` to exactly ``cos(z_aug, z) = target_cos`` (norm preserved).

    ``z_aug = |z| * (c * z_hat + sqrt(1 - c^2) * n_perp)`` with ``n_perp`` a random unit direction
    orthogonal to ``z_hat`` — simulates Right-Brain free-gen (coarse) noise for gate training.
    """
    c = float(target_cos)
    if not (-1.0 <= c <= 1.0):
        raise ValueError("target_cos must be in [-1, 1]")
    zf = z.float()
    norm = zf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    z_hat = zf / norm
    n = torch.randn(zf.shape, generator=generator, dtype=torch.float32, device="cpu").to(zf.device)
    n = n - (n * z_hat).sum(dim=-1, keepdim=True) * z_hat
    n = F.normalize(n, p=2, dim=-1, eps=1e-6)
    out = (c * z_hat + math.sqrt(max(0.0, 1.0 - c * c)) * n) * norm
    return out.to(dtype=z.dtype)


class LangGateV46(nn.Module):
    """Beat language gate: ``Linear(d_in -> 2)`` (0 = ZH, 1 = EN) on ``z_chunk_wht`` [+ ``z_macro_wht``]."""

    def __init__(self, d_z: int = 1024, use_macro: bool = True) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.use_macro = bool(use_macro)
        self.proj = nn.Linear(self.d_z * (2 if self.use_macro else 1), 2)

    def forward(self, z_chunk_wht: torch.Tensor, z_macro_wht: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = z_chunk_wht.float()
        if self.use_macro:
            m = torch.zeros_like(x) if z_macro_wht is None else z_macro_wht.to(device=x.device, dtype=torch.float32)
            x = torch.cat([x, m], dim=-1)
        return F.linear(x, self.proj.weight.float(), self.proj.bias.float())

    def loss(self, z_chunk_wht: torch.Tensor, is_en: torch.Tensor, z_macro_wht: Optional[torch.Tensor] = None) -> torch.Tensor:
        return F.cross_entropy(self.forward(z_chunk_wht, z_macro_wht), is_en.to(dtype=torch.long, device=z_chunk_wht.device))

    @torch.no_grad()
    def route(
        self,
        z_chunk_wht: torch.Tensor,
        z_macro_wht: Optional[torch.Tensor] = None,
        texts: Optional[Sequence[str]] = None,
        cart: Optional[AlphaBPECartridge] = None,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Bool (B,) ``is_en``. With ``texts`` + ``cart`` (train time) also requires ``cart.is_encodable``."""
        p_en = F.softmax(self.forward(z_chunk_wht, z_macro_wht), dim=-1)[:, 1]
        is_en = p_en > float(threshold)
        if texts is not None:
            if cart is None:
                raise ValueError("route(texts=...) requires cart")
            enc = torch.tensor([cart.is_encodable(t) for t in texts], dtype=torch.bool, device=is_en.device)
            is_en = is_en & enc
        return is_en


# ---------------------------------------------------------------------------
# EN heads (owned by the cartridge) + EN view
# ---------------------------------------------------------------------------
PIECE_EMB_INIT_SEED = 46126


def _rms_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)


@torch.no_grad()
def project_piece_descriptors(desc: torch.Tensor, d_flow: int, seed: int = PIECE_EMB_INIT_SEED) -> torch.Tensor:
    """Deterministic orthogonal projection ``(N, D) -> (N, d_flow)`` + row RMS-normalisation (CPU fp32).

    Same recipe as ``SimplexFlowBrocaV43._init_vocab_emb_from_tok``: seeded Gaussian matrix, reduced
    QR (orthonormal columns if ``D >= d_flow``, orthonormal rows otherwise), identity if equal.
    """
    x = desc.detach().to(device="cpu", dtype=torch.float32)
    d_in = int(x.size(1))
    if d_in == int(d_flow):
        proj = x
    else:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        mat = torch.randn((d_in, int(d_flow)), generator=g, dtype=torch.float32)
        if d_in >= int(d_flow):
            q, _ = torch.linalg.qr(mat, mode="reduced")
        else:
            q_t, _ = torch.linalg.qr(mat.T, mode="reduced")
            q = q_t.T
        proj = x @ q
    return _rms_rows(proj)


class EnCartridgeHeadsV46(nn.Module):
    """Trainable EN-mode heads sized ``V_en`` (row layout = cartridge layout).

    Rows ``[0, N_SPECIAL)`` specials, ``[N_SPECIAL, pt_off)`` BPE pieces, ``[pt_off, V_en)``
    passthrough chars. Special/passthrough rows are initialised by copying the #098 rows of
    their char id (``<mask>`` uses the char ``<PAD>`` row).

    Piece embedding rows: one full-rank trainable ``piece_emb`` (n_pieces, d_flow), initialised ONCE
    from the piece descriptors (e.g. D5, 2440-d) with a deterministic orthogonal (QR) projection
    ``desc_dim -> d_flow`` (seed ``PIECE_EMB_INIT_SEED``, same recipe as
    ``SimplexFlowBrocaV43._init_vocab_emb_from_tok``) + row RMS-normalisation (base ``vocab_emb``
    rows are unit-RMS). Descriptors are not kept: zero extra FLOPs per step, and a single exact
    save/load path. Without descriptors (mount from ``weights_path``) rows start random unit-RMS
    and are overwritten on load.
    """

    def __init__(
        self,
        base: SimplexFlowBrocaV43,
        base_len_pred: Optional[AnchorV4ChunkLengthPredictor],
        cart: AlphaBPECartridge,
        piece_desc: Optional[torch.Tensor] = None,
        piece_zgod: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        dev = base.vocab_emb.device
        self.vocab_size = int(cart.vocab_size)
        self.n_special = N_SPECIAL
        self.n_pieces = int(cart.n_pieces)
        self.pt_offset = int(cart.passthrough_offset)
        self.d_flow = int(base.d_flow)
        self.d_model = int(base.d_model)
        sc = cart.special_char_ids
        fixed_char_ids = [int(sc[i]) if sc.get(i) is not None else CHAR_PAD_ID for i in range(N_SPECIAL)]
        fixed_char_ids += [int(c) for c in cart.passthrough_char_ids]
        if max(fixed_char_ids) >= base.vocab_size:
            raise ValueError("cartridge passthrough char id exceeds base vocab")
        self.register_buffer("fixed_char_ids", torch.tensor(fixed_char_ids, dtype=torch.long, device=dev))
        # Non-persistent lookup marking passthrough ASCII digits ('0'..'9', char IDs 48..57) in V_en space.
        # Prevents ASCII char-ID heuristics in _compute_rarity_pointer_loss from hitting BPE pieces 48..57.
        digit_tbl = torch.zeros(self.vocab_size, dtype=torch.bool, device=dev)
        for idx_pt, cid in enumerate(cart.passthrough_char_ids):
            if 48 <= int(cid) <= 57:
                digit_tbl[self.pt_offset + idx_pt] = True
        self.register_buffer("is_digit_token", digit_tbl, persistent=False)
        fid = self.fixed_char_ids

        with torch.no_grad():
            # --- simplex input embedding ---
            self.fixed_emb = nn.Parameter(base.vocab_emb.detach()[fid].clone().float())
            if piece_desc is not None:
                if piece_desc.ndim != 2 or piece_desc.size(0) != self.n_pieces:
                    raise ValueError(f"piece_desc must be (n_pieces={self.n_pieces}, D), got {tuple(piece_desc.shape)}")
                init = project_piece_descriptors(piece_desc, self.d_flow)
            else:
                g = torch.Generator(device="cpu").manual_seed(PIECE_EMB_INIT_SEED)
                init = _rms_rows(torch.randn((self.n_pieces, self.d_flow), generator=g, dtype=torch.float32))
            self.piece_emb = nn.Parameter(init.to(dev))

            # --- locked-token conditioning table (frozen buffer, like base tok_emb_unit) ---
            tok = torch.zeros((self.vocab_size, self.d_model), device=dev)
            tok[: self.n_special] = base.tok_emb_unit.detach()[fid[: self.n_special]].float()
            tok[self.pt_offset :] = base.tok_emb_unit.detach()[fid[self.n_special :]].float()
            if piece_zgod is not None:
                if tuple(piece_zgod.shape) != (self.n_pieces, self.d_model):
                    raise ValueError(f"piece_zgod must be ({self.n_pieces}, {self.d_model}), got {tuple(piece_zgod.shape)}")
                tok[self.n_special : self.pt_offset] = F.normalize(piece_zgod.detach().float().to(dev), dim=-1)
            self.register_buffer("en_tok_emb_unit", tok)

            # --- vocab readout head ---
            self.en_vocab_head = nn.Linear(self.d_flow, self.vocab_size).to(dev)
            bw = base.vocab_head.weight.detach().float()
            bb = base.vocab_head.bias.detach().float()
            row_norm = float(bw.norm(dim=-1).mean().item())
            w = torch.zeros((self.vocab_size, self.d_flow), device=dev)
            b = torch.full((self.vocab_size,), float(bb.mean().item()), device=dev)
            w[: self.n_special] = bw[fid[: self.n_special]]
            b[: self.n_special] = bb[fid[: self.n_special]]
            w[self.pt_offset :] = bw[fid[self.n_special :]]
            b[self.pt_offset :] = bb[fid[self.n_special :]]
            w[self.n_special : self.pt_offset] = F.normalize(self.piece_emb, dim=-1) * row_norm
            self.en_vocab_head.weight.copy_(w)
            self.en_vocab_head.bias.copy_(b)

        # --- deep copies (trainable) ---
        self.en_valid_gate_head = copy.deepcopy(base.valid_gate_head)
        self.en_span_pointer = copy.deepcopy(base.span_pointer)
        self.en_span_pointer.vocab_size = self.vocab_size
        self.en_length_predictor: Optional[nn.Module] = (
            strip_lora(copy.deepcopy(base_len_pred)).to(dev) if base_len_pred is not None else None
        )
        self.format_head = nn.Linear(self.d_flow, 5).to(dev)  # [lead_space 2 | case 3]
        self.k_mode_emb = nn.Embedding(2, self.d_flow).to(dev)
        nn.init.zeros_(self.k_mode_emb.weight)
        for p in self.parameters():
            p.requires_grad_(True)

    def vocab_emb_matrix(self) -> torch.Tensor:
        """(V_en, d_flow) simplex input table in cartridge row order (a cheap concat)."""
        return torch.cat([self.fixed_emb[: self.n_special], self.piece_emb, self.fixed_emb[self.n_special :]], dim=0)


class _CaptureNorm(nn.Module):
    """Calls a (shared) norm and keeps its last output so the EN view can expose ``h_f32``."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.last: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        self.last = y
        return y


_SHARED_BASE_ATTRS: Tuple[str, ...] = (
    "z_internal_phrase_proj",
    "z_internal_phrase_order",
    "z_internal_phrase_summary",
    "slot_in_proj",
    "rel_pos_proj",
    "abs_pos_proj",
    "locked_tok_proj",
    "time_embed",
    "slot_time_proj",
    "chunk_intent_proj",
    "chunk_feat_proj",
    "macro_feat_proj",
    "beat_emb",
    "macro_kv_proj",
    "ctx_proj",
    "blocks",
    "cond_norm",
    "kv_norm",
)


class EnCartridgeViewV46(SimplexFlowBrocaV43):
    """EN view of the frozen #098 decoder: shared trunk, cartridge-sized vocab/heads.

    Not registered as a child of the wrapper (avoids duplicate state_dict entries).
    """

    def __init__(self, base: SimplexFlowBrocaV43, heads: EnCartridgeHeadsV46) -> None:
        nn.Module.__init__(self)
        for a in (
            "d_z", "d_model", "d_macro", "d_ctx", "d_flow", "d_ptr", "n_layers", "n_heads",
            "max_beats", "num_sem_slots", "simplex_gamma", "simplex_tau", "stabilize_bf16",
        ):
            setattr(self, a, getattr(base, a))
        self.vocab_size = int(heads.vocab_size)
        self.register_buffer("pos_freqs", base.pos_freqs, persistent=False)
        for a in _SHARED_BASE_ATTRS:
            setattr(self, a, getattr(base, a))
        self.final_norm = _CaptureNorm(base.final_norm)
        self.heads = heads
        self.vocab_head = heads.en_vocab_head
        self.valid_gate_head = heads.en_valid_gate_head
        self.span_pointer = heads.en_span_pointer
        self._k_mode: Optional[torch.Tensor] = None
        self._mask_specials = False

    # overridden tables (properties: base forward reads `self.vocab_emb` / `self.tok_emb_unit`)
    @property
    def vocab_emb(self) -> torch.Tensor:  # type: ignore[override]
        return self.heads.vocab_emb_matrix()

    @property
    def tok_emb_unit(self) -> torch.Tensor:  # type: ignore[override]
        return self.heads.en_tok_emb_unit

    def set_k_mode(self, k_mode: Optional[torch.Tensor]) -> None:
        self._k_mode = None if k_mode is None else k_mode.to(dtype=torch.long)

    def build_conditioning(self, t_global: torch.Tensor, z_chunk_wht: torch.Tensor, **kwargs: Any):  # type: ignore[override]
        cond_vec, kv_bank, kv_valid = super().build_conditioning(t_global, z_chunk_wht, **kwargs)
        bsz = z_chunk_wht.size(0)
        km = self._k_mode
        if km is None:
            km = torch.zeros(bsz, dtype=torch.long, device=z_chunk_wht.device)
        km = km.to(device=z_chunk_wht.device)
        if km.numel() != bsz:
            if km.numel() > 0 and bsz % km.numel() == 0:
                km = km.repeat_interleave(bsz // km.numel())
            else:
                raise ValueError(f"k_mode has {km.numel()} rows but batch is {bsz}")
        cond_vec = cond_vec + self.heads.k_mode_emb(km.clamp(0, 1)).to(dtype=cond_vec.dtype)
        return cond_vec, kv_bank, kv_valid

    def forward(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        p1_hat, gate_logits, aux = super().forward(*args, **kwargs)
        aux["h_f32"] = self.final_norm.last.float()  # type: ignore[union-attr]
        if self._mask_specials:
            ban = torch.zeros(self.vocab_size, dtype=torch.bool, device=p1_hat.device)
            ban[list(_SPECIALS_TO_MASK)] = True
            p1_hat = p1_hat.float().masked_fill(ban, 0.0)
            p1_hat = p1_hat / p1_hat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            aux["log_p1"] = torch.log(p1_hat.clamp(min=1e-12))
        return p1_hat, gate_logits, aux

    def compute_loss(  # type: ignore[override]
        self,
        target_ids: torch.Tensor,
        valid_len: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        format_lead: Optional[torch.Tensor] = None,
        format_case: Optional[torch.Tensor] = None,
        format_weight: float = 0.3,
        pad_token_id: int = PAD_ID,
        max_canvas_len: int = 24,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Base simplex-flow loss over ``V_en`` (+ ``format_weight`` * format-head CE on valid slots)."""
        super_kwargs = dict(kwargs)
        if bool(super_kwargs.get("boost_alnum_ptr", False)) and super_kwargs.get("boost_ptr_mask") is None:
            # Map alnum/entity boost into V_en space (passthrough digits + UPPER/non-initial Title)
            # instead of #098 ASCII byte IDs 48..57 / 65..90 which collide with common BPE pieces.
            dev = z_chunk_wht.device
            t_ids = target_ids.to(device=dev, dtype=torch.long).clamp(0, self.vocab_size - 1)
            en_boost = self.heads.is_digit_token.to(device=dev)[t_ids]
            if format_case is not None:
                fc = format_case.to(device=dev, dtype=torch.long)
                l_t = t_ids.size(1)
                fc_fit = F.pad(fc, (0, l_t - fc.size(1)), value=CASE_LOWER) if fc.size(1) < l_t else fc[:, :l_t]
                pos_t = torch.arange(l_t, device=dev).unsqueeze(0)
                en_boost = en_boost | (fc_fit == CASE_UPPER) | ((fc_fit == CASE_TITLE) & (pos_t > 0))
            super_kwargs["boost_ptr_mask"] = en_boost
            super_kwargs["boost_alnum_ptr"] = False
        total, metrics = super().compute_loss(
            target_ids, valid_len, z_chunk_wht, pad_token_id=pad_token_id, max_canvas_len=max_canvas_len, **super_kwargs
        )
        h = self.final_norm.last
        if format_lead is not None and format_case is not None and h is not None:
            dev = z_chunk_wht.device
            l_cap = h.size(1)
            v_len = valid_len.to(device=dev, dtype=torch.long).clamp(min=1, max=max_canvas_len)
            valid = torch.arange(l_cap, device=dev).unsqueeze(0) < v_len.unsqueeze(1)

            def _fit(t: torch.Tensor) -> torch.Tensor:
                t = t.to(device=dev, dtype=torch.long)
                return F.pad(t, (0, l_cap - t.size(1)), value=0) if t.size(1) < l_cap else t[:, :l_cap]

            lead_t, case_t = _fit(format_lead), _fit(format_case)
            logits = F.linear(h.float(), self.heads.format_head.weight.float(), self.heads.format_head.bias.float())
            if bool(valid.any()):
                loss_lead = F.cross_entropy(logits[..., :2][valid], lead_t[valid].clamp(0, 1))
                loss_case = F.cross_entropy(logits[..., 2:][valid], case_t[valid].clamp(0, 2))
                loss_fmt = loss_lead + loss_case
            else:
                loss_fmt = torch.zeros((), device=dev)
            total = total + float(format_weight) * loss_fmt
            metrics["loss_format"] = float(loss_fmt.detach().item())
            metrics["loss_total"] = float(total.detach().item())
        return total, metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sel(t: Optional[torch.Tensor], idx: torch.Tensor) -> Optional[torch.Tensor]:
    return None if t is None else t[idx.to(t.device)]


def neutralize_wordless_prior(prior_lp: torch.Tensor, has_words: torch.Tensor) -> torch.Tensor:
    """Remove the fake prior bonus of 0-word Best-of-K candidates.

    Bug fix (#126 review): ``prior.logprob_per_word`` returns 0.0 for a candidate with no
    alphabetic word, i.e. a +|logp| bonus over real English (~ -5.7 nats/word), so punctuation /
    digit garbage could win the rerank. Method: per beat (row of the ``(B, K)`` matrices) a 0-word
    candidate gets the MIN prior of that beat's word-bearing candidates; if no candidate in the beat
    has a word (genuinely numeric/punct beat) all stay 0.0 (neutral, tie-broken by RT cosine).
    Caveat: keep this rule if the prior/score is ever changed to a sum instead of a per-word mean.
    """
    big = torch.finfo(prior_lp.dtype).max
    masked = torch.where(has_words, prior_lp, torch.full_like(prior_lp, big))
    row_min = masked.min(dim=1, keepdim=True).values
    any_words = has_words.any(dim=1, keepdim=True)
    fill = torch.where(any_words, row_min, torch.zeros_like(row_min))
    return torch.where(has_words, prior_lp, fill.expand_as(prior_lp))


def _rep(t: Optional[torch.Tensor], k: int) -> Optional[torch.Tensor]:
    return None if t is None else t.repeat_interleave(k, dim=0)


def load_frozen_098(
    p4_ckpt: str = "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors",
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load frozen #098 (+ len predictor, ``stats.g_mean/g_std``, config) via the canonical loader."""
    from model.phase5_v5_pure_zgod_right_brain_cuda import load_frozen_simplex_broca_v43

    return load_frozen_simplex_broca_v43(p4_ckpt, p1_bundle=None, device=device)


# ---------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------
class CartridgeLeftBrainV46(nn.Module):
    """Frozen #098 + ``coarse_lora`` + mountable EN cartridge (``en_lora`` + EN heads) + gate."""

    def __init__(
        self,
        base: SimplexFlowBrocaV43,
        length_predictor: Optional[AnchorV4ChunkLengthPredictor] = None,
        stats: Optional[Dict[str, torch.Tensor]] = None,
        lora_r: int = 16,
        lora_alpha: float = 16.0,
        block_targets: Sequence[str] = DEFAULT_BLOCK_TARGETS,
        top_targets: Sequence[str] = DEFAULT_TOP_TARGETS,
        lora_len_pred: bool = False,
        gate_use_macro: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.length_predictor = length_predictor
        for p in self.base.parameters():
            p.requires_grad_(False)
        if self.length_predictor is not None:
            for p in self.length_predictor.parameters():
                p.requires_grad_(False)

        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.block_targets = tuple(block_targets)
        self.top_targets = tuple(top_targets)
        self.lora_len_pred = bool(lora_len_pred)
        self._lora: Dict[str, LoRALinear] = {}
        for n, m in inject_lora(self.base, self.block_targets, self.top_targets).items():
            self._lora[f"base.{n}"] = m
        self._lora_len: Dict[str, LoRALinear] = {}
        if self.lora_len_pred and self.length_predictor is not None:
            for n, m in inject_lora(self.length_predictor, (), ("mlp",)).items():
                self._lora_len[f"length_predictor.{n}"] = m
        for m in list(self._lora.values()) + list(self._lora_len.values()):
            m.add_adapter(COARSE_ADAPTER, self.lora_r, self.lora_alpha)

        if stats is not None:
            self.register_buffer("g_mean", stats["g_mean"].detach().float().clone(), persistent=False)
            self.register_buffer("g_std", stats["g_std"].detach().float().clone(), persistent=False)
        self.gate = LangGateV46(base.d_z, use_macro=gate_use_macro).to(base.vocab_emb.device)

        self.cart: Optional[AlphaBPECartridge] = None
        self.en_heads: Optional[EnCartridgeHeadsV46] = None
        object.__setattr__(self, "_en_view", None)
        self.mode = "zh_exact"
        self.set_mode("zh_exact")

    # ------------------------------------------------------------------ mode switch
    @property
    def en_view(self) -> EnCartridgeViewV46:
        v = self.__dict__.get("_en_view")
        if v is None:
            raise RuntimeError("no EN cartridge mounted")
        return v

    @property
    def en_available(self) -> bool:
        return self.__dict__.get("_en_view") is not None

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "en" and not self.en_available:
            raise RuntimeError("EN mode unavailable: mount a cartridge first")
        trunk = {"zh_exact": None, "zh_coarse": COARSE_ADAPTER, "en": EN_ADAPTER}[mode]
        for m in self._lora.values():
            m.set_active_adapter(trunk)
        for m in self._lora_len.values():
            m.set_active_adapter(COARSE_ADAPTER if mode == "zh_coarse" else None)
        self.mode = mode

    def whiten(self, z_raw: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "g_mean"):
            raise RuntimeError("no whitening stats (pass stats=... from load_frozen_098)")
        return (z_raw.float() - self.g_mean.to(z_raw.device)) / self.g_std.to(z_raw.device)

    # ------------------------------------------------------------------- mounting
    def mount_cartridge(
        self,
        cart: AlphaBPECartridge,
        weights_path: Optional[str] = None,
        piece_desc: Optional[torch.Tensor] = None,
        piece_zgod: Optional[torch.Tensor] = None,
        desc_encode_fn: Optional[Callable[[List[str]], torch.Tensor]] = None,
        zgod_encode_fn: Optional[Callable[[List[str]], torch.Tensor]] = None,
    ) -> None:
        """Mount an EN cartridge.

        Fresh init needs piece descriptors: ``piece_desc`` (n_pieces, D) — e.g. D5 from
        ``cart.build_p1_piece_descriptors(kind='d5')`` — and ``piece_zgod`` (n_pieces, d_model)
        — z_god-only descriptors; or the equivalent ``*_encode_fn`` callables. When
        ``weights_path`` is given, descriptors are optional (rows are overwritten by the file).
        The EN length predictor is ``strip_lora(deepcopy(self.length_predictor))``: the base
        predictor is frozen, so this recovers the pristine #098 weights on the current device.
        """
        if self.en_available:
            self.unmount_cartridge()
        if piece_desc is None and desc_encode_fn is not None:
            piece_desc = cart.build_piece_descriptors(desc_encode_fn)
        if piece_zgod is None and zgod_encode_fn is not None:
            piece_zgod = cart.build_piece_descriptors(zgod_encode_fn)
        if weights_path is None and (piece_desc is None or piece_zgod is None):
            raise ValueError("fresh mount needs piece_desc and piece_zgod (or encode fns)")
        heads = EnCartridgeHeadsV46(
            self.base,
            self.length_predictor,
            cart,
            piece_desc=piece_desc,
            piece_zgod=piece_zgod,
        )
        self.cart = cart
        self.en_heads = heads
        for m in self._lora.values():
            m.add_adapter(EN_ADAPTER, self.lora_r, self.lora_alpha)
        object.__setattr__(self, "_en_view", EnCartridgeViewV46(self.base, heads))
        if weights_path is not None:
            self.load_adapter_weights(weights_path)
        self.set_mode(self.mode)

    def unmount_cartridge(self) -> None:
        """Back to pure #098 (+ coarse_lora). EN becomes unavailable; en_lora is removed."""
        for m in self._lora.values():
            m.remove_adapter(EN_ADAPTER)
        self.en_heads = None
        self.cart = None
        object.__setattr__(self, "_en_view", None)
        if self.mode == "en":
            self.set_mode("zh_exact")
        else:
            self.set_mode(self.mode)

    # ------------------------------------------------------------- parameter groups
    def _lora_params(self, adapter: str) -> List[Tuple[str, nn.Parameter]]:
        out: List[Tuple[str, nn.Parameter]] = []
        for name, m in list(self._lora.items()) + list(self._lora_len.items()):
            if adapter in m.lora_A:
                out.append((f"lora.{name}.{adapter}.A", m.lora_A[adapter]))
                out.append((f"lora.{name}.{adapter}.B", m.lora_B[adapter]))
        return out

    def trainable_parameters(self, mode: str) -> List[nn.Parameter]:
        """Parameters to optimise for a mode: zh_exact -> [], zh_coarse -> coarse_lora,
        en -> en_lora + EN heads (incl. k_mode), gate -> language gate, all -> everything."""
        if mode == "zh_exact":
            return []
        if mode == "zh_coarse":
            return [p for _, p in self._lora_params(COARSE_ADAPTER)]
        if mode == "en":
            if self.en_heads is None:
                raise RuntimeError("no EN cartridge mounted")
            return [p for _, p in self._lora_params(EN_ADAPTER)] + list(self.en_heads.parameters())
        if mode == "gate":
            return list(self.gate.parameters())
        if mode == "all":
            ps = self.trainable_parameters("zh_coarse") + self.trainable_parameters("gate")
            return ps + (self.trainable_parameters("en") if self.en_heads is not None else [])
        raise ValueError(f"unknown mode {mode!r}")

    def param_count_report(self) -> Dict[str, Any]:
        lora_ids = {id(p) for _, p in self._lora_params(COARSE_ADAPTER) + self._lora_params(EN_ADAPTER)}
        base_n = sum(p.numel() for p in self.base.parameters() if id(p) not in lora_ids)
        if self.length_predictor is not None:
            base_n += sum(p.numel() for p in self.length_predictor.parameters() if id(p) not in lora_ids)
        rep: Dict[str, Any] = {
            "base_frozen_params": int(base_n),
            "coarse_lora": int(sum(p.numel() for _, p in self._lora_params(COARSE_ADAPTER))),
            "en_lora": int(sum(p.numel() for _, p in self._lora_params(EN_ADAPTER))),
            "gate": int(sum(p.numel() for p in self.gate.parameters())),
        }
        if self.en_heads is not None:
            h = self.en_heads
            parts = {
                "fixed_emb": h.fixed_emb.numel(),
                "piece_emb": h.piece_emb.numel(),
                "en_vocab_head": sum(p.numel() for p in h.en_vocab_head.parameters()),
                "en_valid_gate_head": sum(p.numel() for p in h.en_valid_gate_head.parameters()),
                "en_span_pointer": sum(p.numel() for p in h.en_span_pointer.parameters()),
                "en_length_predictor": sum(p.numel() for p in h.en_length_predictor.parameters()) if h.en_length_predictor is not None else 0,
                "format_head": sum(p.numel() for p in h.format_head.parameters()),
                "k_mode_emb": h.k_mode_emb.weight.numel(),
            }
            rep["en_heads"] = {k: int(v) for k, v in parts.items()}
            rep["en_heads_total"] = int(sum(parts.values()))
        en_total = rep["en_lora"] + rep.get("en_heads_total", 0)
        rep["en_mode_trainable_total"] = int(en_total)
        rep["en_mode_frac_of_base"] = round(en_total / max(1, base_n), 4)
        rep["coarse_frac_of_base"] = round(rep["coarse_lora"] / max(1, base_n), 4)
        rep["all_adapters_frac_of_base"] = round((rep["coarse_lora"] + en_total + rep["gate"]) / max(1, base_n), 4)
        return rep

    # --------------------------------------------------------------- persistence
    def adapter_state(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for k, p in self._lora_params(COARSE_ADAPTER) + self._lora_params(EN_ADAPTER):
            sd[k] = p.detach()
        for k, v in self.gate.state_dict().items():
            sd[f"gate.{k}"] = v.detach()
        if self.en_heads is not None:
            for k, v in self.en_heads.state_dict().items():
                sd[f"en.{k}"] = v.detach()
        return sd

    def save_adapter_weights(self, path: str, storage_dtype: Optional[torch.dtype] = None) -> None:
        """Save ONLY adapters + EN heads + gate. ``storage_dtype`` (e.g. ``torch.bfloat16``) downcasts
        floating tensors on disk (~half size); ``None`` keeps exact fp32 for resume."""
        from safetensors.torch import save_file

        def _store(v: torch.Tensor) -> torch.Tensor:
            v = v.detach().cpu()
            if storage_dtype is not None and v.is_floating_point():
                v = v.to(dtype=storage_dtype)
            return v.contiguous().clone()

        sd = {k: _store(v) for k, v in self.adapter_state().items()}
        meta = {
            "format_version": ADAPTER_FORMAT_VERSION,
            "storage_dtype": str(storage_dtype) if storage_dtype is not None else "native",
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "block_targets": list(self.block_targets),
            "top_targets": list(self.top_targets),
            "lora_len_pred": self.lora_len_pred,
            "base": {"d_flow": self.base.d_flow, "n_layers": self.base.n_layers, "vocab_size": self.base.vocab_size},
            "has_en": self.en_heads is not None,
        }
        if self.cart is not None and self.en_heads is not None:
            meta.update(
                {
                    "V_en": self.cart.vocab_size,
                    "n_pieces": self.cart.n_pieces,
                    "char_vocab_sha256": char_vocab_hash(self.cart.char_tok),
                }
            )
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        save_file(sd, path, metadata={"meta": json.dumps(meta)})

    @staticmethod
    def _read_adapter_meta(path: str) -> Dict[str, Any]:
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            md = f.metadata() or {}
        return json.loads(md.get("meta", "{}"))

    def load_adapter_weights(self, path: str, strict: bool = True) -> None:
        """Load adapters; every tensor is cast back to the dtype of its target param/buffer
        (so bf16/fp16 ``storage_dtype`` files load into fp32 models)."""
        from safetensors.torch import load_file

        # Bug Fix / Apple Silicon MPS & BF16-Safe Adapter Loading (#131):
        # (1) Problem: `load_file(path, device=str(self.base.vocab_emb.device))` raised
        #     `safetensors_rust.SafetensorError: device mps:0 is invalid` on Apple Silicon MPS
        #     because the Rust safetensors backend only accepts `"cpu"` or `"cuda:N"`, never
        #     `"mps"` / `"mps:0"`. Placing raw `bfloat16` adapter weights onto MPS prior to
        #     upcasting to `float32` can also fail or degrade on MPS builds.
        # (2) Resolution: Always load safetensors onto `"cpu"` via `load_file(path, device="cpu")`,
        #     cast every floating tensor to its target parameter/buffer dtype (`float32` on MPS/CPU)
        #     ON CPU first, and then transfer to the target parameter/buffer device.
        # (3) Caveat: Keep `device="cpu"` in `load_file` and cast dtype BEFORE `.to(device=...)`
        #     so `bf16` storage files (`phase4_v46_cartridge_adapters_bf16.safetensors`) work
        #     uniformly across CPU, CUDA, and Apple Silicon MPS.
        def _cast_like(src: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            out: Dict[str, torch.Tensor] = {}
            for k, v in src.items():
                if k in target:
                    t = target[k]
                    out[k] = v.to(dtype=t.dtype).to(device=t.device)
                else:
                    out[k] = v
            return out

        meta = self._read_adapter_meta(path)
        if int(meta.get("format_version", -1)) != ADAPTER_FORMAT_VERSION:
            raise ValueError(f"unsupported adapter format {meta.get('format_version')}")
        if int(meta.get("lora_r", -1)) != self.lora_r:
            raise ValueError(f"LoRA rank mismatch: file r={meta.get('lora_r')} vs model r={self.lora_r}")
        sd = load_file(path, device="cpu")
        lora_map = dict(self._lora_params(COARSE_ADAPTER) + self._lora_params(EN_ADAPTER))
        used = set()
        with torch.no_grad():
            for k, p in lora_map.items():
                if k in sd:
                    p.copy_(sd[k].to(dtype=p.dtype).to(device=p.device))
                    used.add(k)
                elif strict and (COARSE_ADAPTER in k or meta.get("has_en")):
                    raise KeyError(f"missing adapter tensor {k}")
            gate_sd = {k[len("gate.") :]: v for k, v in sd.items() if k.startswith("gate.")}
            if gate_sd:
                self.gate.load_state_dict(_cast_like(gate_sd, self.gate.state_dict()), strict=strict)
                used.update(f"gate.{k}" for k in gate_sd)
            en_sd = {k[len("en.") :]: v for k, v in sd.items() if k.startswith("en.")}
            if en_sd:
                if self.en_heads is None or self.cart is None:
                    if strict:
                        raise RuntimeError("file contains EN heads but no cartridge is mounted")
                else:
                    if int(meta.get("V_en", -1)) != self.cart.vocab_size:
                        raise ValueError(f"V_en mismatch: file {meta.get('V_en')} vs cartridge {self.cart.vocab_size}")
                    if meta.get("char_vocab_sha256") != char_vocab_hash(self.cart.char_tok):
                        raise ValueError("char vocab hash mismatch between adapter file and cartridge")
                    self.en_heads.load_state_dict(_cast_like(en_sd, self.en_heads.state_dict()), strict=strict)
                    used.update(f"en.{k}" for k in en_sd)
        extra = set(sd) - used
        if strict and extra:
            raise KeyError(f"unexpected tensors in adapter file: {sorted(extra)[:8]}")

    # ------------------------------------------------------------- forward / loss
    def forward(self, mode: str, *args: Any, k_mode: Optional[torch.Tensor] = None, **kwargs: Any):
        """Mode-switched decoder forward (same signature as ``SimplexFlowBrocaV43.forward``)."""
        self.set_mode(mode)
        if mode == "en":
            self.en_view.set_k_mode(k_mode)
            return self.en_view(*args, **kwargs)
        return self.base(*args, **kwargs)

    def compute_loss(self, mode: str, *args: Any, k_mode: Optional[torch.Tensor] = None, **kwargs: Any):
        """Mode-switched training loss. EN accepts ``format_lead`` / ``format_case`` / ``format_weight``."""
        self.set_mode(mode)
        if mode == "en":
            heads = self.en_heads
            assert heads is not None
            kwargs.setdefault("length_predictor", heads.en_length_predictor)
            self.en_view.set_k_mode(k_mode)
            return self.en_view.compute_loss(*args, **kwargs)
        kwargs.setdefault("length_predictor", self.length_predictor)
        return self.base.compute_loss(*args, **kwargs)

    # ---------------------------------------------------- answer-context resegmentation
    @torch.no_grad()
    def resegment_answer_context(
        self,
        a_ids: torch.Tensor,
        a_tokens: torch.Tensor,
        a_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert char-level Right-Brain answer context into cartridge-level pointer keys.

        Each row's valid (mask) non-special char ids are decoded and re-encoded by the cartridge
        (``strict=False``); every slot's key is the mean of the ``a_tokens`` rows covering its
        char span (absorbed lead space included). ``<unk>`` slots are masked out (not copyable).
        If a row's char ids are not a canonical CharTokenizer encoding (e.g. broken UTF-8 bytes)
        every slot falls back to the mean over the whole row.
        Returns ``(en_a_ids (B, S) long PAD-padded, en_a_tokens (B, S, d), en_a_mask (B, S) bool)``.
        """
        if self.cart is None:
            raise RuntimeError("no EN cartridge mounted")
        cart = self.cart
        ctok = cart.char_tok
        specials = {int(ctok.pad_token_id), int(ctok.unk_token_id), int(ctok.bos_token_id), int(ctok.eos_token_id)}
        bsz, la = a_ids.shape[:2]
        dev = a_tokens.device
        m_bool = a_mask.bool() if a_mask.dtype == torch.bool else (a_mask > 0.5)
        rows: List[Tuple[List[int], List[torch.Tensor], List[bool]]] = []
        ids_cpu = a_ids.detach().to("cpu", dtype=torch.long)
        m_cpu = m_bool.detach().to("cpu")
        for b in range(bsz):
            pos = [j for j in range(la) if bool(m_cpu[b, j]) and int(ids_cpu[b, j]) not in specials]
            cids = [int(ids_cpu[b, j]) for j in pos]
            if not cids:
                rows.append(([], [], []))
                continue
            text = ctok.decode(cids, skip_special_tokens=True)
            enc = cart.encode(text, strict=False)
            aligned = ctok.encode(text, add_special_tokens=False) == cids
            if aligned:
                offs = [0]
                for ch in text:
                    offs.append(offs[-1] + len(ctok.encode(ch, add_special_tokens=False)))
            toks_b = a_tokens[b]
            keys: List[torch.Tensor] = []
            valid: List[bool] = []
            row_mean = toks_b[torch.tensor(pos, device=dev)].float().mean(dim=0)
            for (s, e), sid in zip(enc.char_spans, enc.ids):
                if aligned and offs[e] > offs[s]:
                    sel = torch.tensor(pos[offs[s] : offs[e]], device=dev)
                    keys.append(toks_b[sel].float().mean(dim=0))
                else:
                    keys.append(row_mean)
                valid.append(sid != UNK_ID)
            rows.append((list(enc.ids), keys, valid))
        s_max = max(1, max(len(r[0]) for r in rows))
        d = a_tokens.size(-1)
        out_ids = torch.full((bsz, s_max), PAD_ID, dtype=torch.long, device=dev)
        out_tok = torch.zeros((bsz, s_max, d), dtype=a_tokens.dtype, device=dev)
        out_mask = torch.zeros((bsz, s_max), dtype=torch.bool, device=dev)
        for b, (ids_b, keys_b, valid_b) in enumerate(rows):
            n = len(ids_b)
            if n == 0:
                continue
            out_ids[b, :n] = torch.tensor(ids_b, dtype=torch.long, device=dev)
            out_tok[b, :n] = torch.stack(keys_b).to(dtype=a_tokens.dtype)
            out_mask[b, :n] = torch.tensor(valid_b, dtype=torch.bool, device=dev)
        return out_ids, out_tok, out_mask

    # ----------------------------------------------------------------- sampling
    def _dedup_adjacent(self, ids: List[int], lead: List[int], p1: torch.Tensor) -> List[int]:
        """Forbid identical adjacent piece ids unless the word prior supports the repeat."""
        cart = self.cart
        assert cart is not None
        prior = cart.prior
        out = list(ids)
        for j in range(1, len(out)):
            cur, prev = out[j], out[j - 1]
            if cur != prev or not cart.is_piece_id(cur):
                continue
            piece = cart.id_to_string(cur)
            if prior is not None:
                if lead[j] == 1 and prior._self_bigram_count(piece) >= prior.repeat_min_count:
                    continue
                if lead[j] == 0 and (piece + piece) in prior.word_to_id:
                    continue
            scores = p1[j].clone()
            scores[cur] = -1.0
            scores[list(_SPECIALS_TO_MASK)] = -1.0
            scores[PAD_ID] = -1.0
            out[j] = int(scores.argmax().item())
        return out

    @torch.no_grad()
    def _sample_en(
        self,
        z_chunk_raw: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        k_mode: torch.Tensor,
        encoder: Any,
        z_macro_wht: Optional[torch.Tensor],
        has_macro: Optional[torch.Tensor],
        beat_idx: Optional[torch.Tensor],
        ctx_tokens: Optional[torch.Tensor],
        ctx_mask: Optional[torch.Tensor],
        a_tokens: Optional[torch.Tensor],
        a_ids: Optional[torch.Tensor],
        a_mask: Optional[torch.Tensor],
        k_candidates: int,
        num_rounds: int,
        ode_steps_per_round: int,
        warm_start_t: float,
        revision_enabled: bool,
        canvas_margin: int,
        max_canvas_len: int,
        valid_threshold: float,
        seed: int,
        prior_weight: float,
    ) -> Dict[str, Any]:
        """Best-of-K revisable simplex ODE over ``V_en`` (base ``sample_batch_revisable`` on the EN view)."""
        cart = self.cart
        heads = self.en_heads
        assert cart is not None and heads is not None
        view = self.en_view
        self.set_mode("en")
        bsz, device = z_chunk_wht.size(0), z_chunk_wht.device
        if a_ids is not None and a_tokens is not None and a_mask is not None:
            a_ids, a_tokens, a_mask = self.resegment_answer_context(a_ids, a_tokens, a_mask)
        k = max(1, int(k_candidates))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        view.set_k_mode(k_mode.repeat_interleave(k))
        view._mask_specials = True
        try:
            out = view.sample_batch_revisable(
                z_chunk_wht=_rep(z_chunk_wht, k), z_macro_wht=_rep(z_macro_wht, k), has_macro=_rep(has_macro, k),
                beat_idx=_rep(beat_idx, k), ctx_tokens=_rep(ctx_tokens, k), ctx_mask=_rep(ctx_mask, k),
                a_tokens=_rep(a_tokens, k), a_ids=_rep(a_ids, k), a_mask=_rep(a_mask, k),
                length_predictor=heads.en_length_predictor, num_rounds=num_rounds,
                ode_steps_per_round=ode_steps_per_round, warm_start_t=warm_start_t,
                revision_enabled=revision_enabled, use_utf8_viterbi=False, canvas_margin=canvas_margin,
                max_canvas_len=max_canvas_len, valid_threshold=valid_threshold, pad_token_id=PAD_ID,
                tokenizer=None, generator=gen, whole_word_lock=False,
            )
            h_last = view.final_norm.last
        finally:
            view._mask_specials = False
        assert h_last is not None
        fmt = F.linear(h_last.float(), heads.format_head.weight.float(), heads.format_head.bias.float())
        lead_all = fmt[..., :2].argmax(dim=-1)
        case_all = fmt[..., 2:].argmax(dim=-1)
        ids_all, lens_all, p1_all = out["gen_ids"], out["gen_lens"], out["p1_final"]

        n_cand = bsz * k
        cand_word: List[List[int]] = []
        cand_lead: List[List[int]] = []
        cand_case: List[List[int]] = []
        cand_text: List[str] = []
        cand_char: List[List[int]] = []
        for i in range(n_cand):
            n = int(lens_all[i].item())
            ids_i = [int(x) for x in ids_all[i, :n].tolist()]
            lead_i = [int(x) for x in lead_all[i, :n].tolist()]
            ids_i = self._dedup_adjacent(ids_i, lead_i, p1_all[i])
            case_i = [int(c) if cart.is_piece_id(t) else CASE_LOWER for t, c in zip(ids_i, case_all[i, :n].tolist())]
            txt = cart.decode(ids_i, lead_i, case_i)
            cand_word.append(ids_i)
            cand_lead.append(lead_i)
            cand_case.append(case_i)
            cand_text.append(txt)
            cand_char.append(cart.to_char_ids(txt))

        l_char = max(1, max(len(c) for c in cand_char))
        cid = torch.full((n_cand, l_char), CHAR_PAD_ID, dtype=torch.long, device=device)
        cmask = torch.zeros((n_cand, l_char), dtype=torch.float32, device=device)
        empty = torch.zeros(n_cand, dtype=torch.bool, device=device)
        for i, c in enumerate(cand_char):
            if c:
                cid[i, : len(c)] = torch.tensor(c, dtype=torch.long, device=device)
                cmask[i, : len(c)] = 1.0
            else:
                cmask[i, 0] = 1.0
                empty[i] = True
        z_cand = encoder.encode_dual(cid, attention_mask=cmask, return_hidden=False)["z_god"]
        rt_cos = F.cosine_similarity(
            z_cand.to(device=device, dtype=torch.float32), _rep(z_chunk_raw.float(), k), dim=-1  # type: ignore[arg-type]
        )
        rt_cos = torch.where(empty, torch.full_like(rt_cos, -2.0), rt_cos)
        prior_lp = torch.tensor(
            [cart.prior.logprob_per_word(t) if cart.prior is not None else 0.0 for t in cand_text],
            dtype=torch.float32,
            device=device,
        )
        has_words = torch.tensor(
            [next(iter_prior_words(t), None) is not None for t in cand_text], dtype=torch.bool, device=device
        )
        prior_lp = neutralize_wordless_prior(prior_lp.view(bsz, k), has_words.view(bsz, k)).view(-1)
        scores = (rt_cos + 0.05 * out["gen_confs"].float() + float(prior_weight) * prior_lp).view(bsz, k)
        best = scores.argmax(dim=1)
        win = (torch.arange(bsz, device=device) * k + best).tolist()
        return {
            "word_ids": [cand_word[w] for w in win],
            "lead": [cand_lead[w] for w in win],
            "case": [cand_case[w] for w in win],
            "texts": [cand_text[w] for w in win],
            "char_ids": [cand_char[w] for w in win],
            "rt_cos": rt_cos.view(bsz, k).gather(1, best.unsqueeze(1)).squeeze(1),
            "prior_lp": prior_lp.view(bsz, k).gather(1, best.unsqueeze(1)).squeeze(1),
        }

    @torch.no_grad()
    def sample_beats(
        self,
        z_chunk_raw: torch.Tensor,
        z_chunk_wht: torch.Tensor,
        encoder: Any,
        k_mode: Optional[torch.Tensor] = None,
        is_en: Optional[torch.Tensor] = None,
        z_macro_wht: Optional[torch.Tensor] = None,
        has_macro: Optional[torch.Tensor] = None,
        beat_idx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        a_tokens: Optional[torch.Tensor] = None,
        a_ids: Optional[torch.Tensor] = None,
        a_mask: Optional[torch.Tensor] = None,
        k_candidates: int = 4,
        num_rounds: int = 4,
        ode_steps_per_round: int = 6,
        warm_start_t: float = 0.35,
        revision_enabled: bool = True,
        use_utf8_viterbi: bool = True,
        canvas_margin: int = 4,
        max_canvas_len_zh: int = 16,
        max_canvas_len_en: int = 20,
        valid_threshold: float = 0.5,
        seed: int = 42,
        prior_weight: float = 0.1,
        gate_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """Per-beat routed sampling. ``k_mode`` (B,) 0 = exact (k=1024) / 1 = coarse (k=128).

        ``is_en`` (B,) bool; if ``None`` the language gate decides (when a cartridge is mounted).
        Each route group is sampled separately (seeded with ``seed``) and merged back in order.
        Returns ``gen_ids`` (#098 char ids, ``CHAR_PAD_ID``-padded), ``gen_lens``, ``gen_text``,
        ``gen_word_ids`` / ``gen_word_lead`` / ``gen_word_case`` (PAD-padded; ``None`` if no EN
        beat), ``route`` (list[bool] is_en) and ``mode`` (list[str]).
        """
        bsz, device = z_chunk_wht.size(0), z_chunk_wht.device
        km = torch.zeros(bsz, dtype=torch.long, device=device) if k_mode is None else k_mode.to(device=device, dtype=torch.long)
        if is_en is None:
            is_en = (
                self.gate.route(z_chunk_wht, z_macro_wht, threshold=gate_threshold)
                if self.en_available
                else torch.zeros(bsz, dtype=torch.bool, device=device)
            )
        is_en = is_en.to(device=device, dtype=torch.bool)
        if bool(is_en.any()) and not self.en_available:
            raise RuntimeError("EN beats requested but no cartridge mounted")
        modes = ["en" if bool(is_en[i]) else ("zh_coarse" if int(km[i]) == 1 else "zh_exact") for i in range(bsz)]
        char_rows: List[List[int]] = [[] for _ in range(bsz)]
        texts: List[str] = [""] * bsz
        word_rows: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
        prev_mode = self.mode
        ctok = self.cart.char_tok if self.cart is not None else None
        try:
            for mode in MODES:
                rows = [i for i in range(bsz) if modes[i] == mode]
                if not rows:
                    continue
                idx = torch.tensor(rows, dtype=torch.long, device=device)
                if mode == "en":
                    res = self._sample_en(
                        z_chunk_raw[idx], z_chunk_wht[idx], km[idx], encoder, _sel(z_macro_wht, idx), _sel(has_macro, idx),
                        _sel(beat_idx, idx), _sel(ctx_tokens, idx), _sel(ctx_mask, idx), _sel(a_tokens, idx),
                        _sel(a_ids, idx), _sel(a_mask, idx), k_candidates, num_rounds, ode_steps_per_round,
                        warm_start_t, revision_enabled, canvas_margin, max_canvas_len_en, valid_threshold, seed,
                        prior_weight,
                    )
                    for j, i in enumerate(rows):
                        char_rows[i] = res["char_ids"][j]
                        texts[i] = res["texts"][j]
                        word_rows[i] = (res["word_ids"][j], res["lead"][j], res["case"][j])
                    continue
                self.set_mode(mode)
                if ctok is None:
                    from training.core.char_tokenizer import CharTokenizer

                    ctok = CharTokenizer()
                out = sample_simplex_best_of_k_p1(
                    self.base, self.length_predictor, encoder, ctok, z_chunk_raw[idx], z_chunk_wht[idx],
                    z_macro_wht=_sel(z_macro_wht, idx), has_macro=_sel(has_macro, idx), beat_idx=_sel(beat_idx, idx),
                    ctx_tokens=_sel(ctx_tokens, idx), ctx_mask=_sel(ctx_mask, idx), a_tokens=_sel(a_tokens, idx),
                    a_ids=_sel(a_ids, idx), a_mask=_sel(a_mask, idx), k_candidates=k_candidates,
                    num_rounds=num_rounds, ode_steps_per_round=ode_steps_per_round, warm_start_t=warm_start_t,
                    revision_enabled=revision_enabled, use_utf8_viterbi=use_utf8_viterbi,
                    canvas_margin=canvas_margin, max_canvas_len=max_canvas_len_zh,
                    valid_threshold=valid_threshold, pad_token_id=CHAR_PAD_ID, seed=seed,
                )
                for j, i in enumerate(rows):
                    n = int(out["gen_lens"][j].item())
                    char_rows[i] = [int(x) for x in out["gen_ids"][j, :n].tolist()]
                    texts[i] = out["gen_texts"][j]
        finally:
            self.set_mode(prev_mode if (prev_mode != "en" or self.en_available) else "zh_exact")

        l_char = max(1, max(len(r) for r in char_rows))
        gen_ids = torch.full((bsz, l_char), CHAR_PAD_ID, dtype=torch.long, device=device)
        gen_lens = torch.zeros(bsz, dtype=torch.long, device=device)
        for i, r in enumerate(char_rows):
            if r:
                gen_ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
            gen_lens[i] = len(r)
        out_d: Dict[str, Any] = {
            "gen_ids": gen_ids,
            "gen_lens": gen_lens,
            "gen_text": texts,
            "gen_word_ids": None,
            "gen_word_lead": None,
            "gen_word_case": None,
            "gen_word_lens": None,
            "route": [bool(x) for x in is_en.tolist()],
            "mode": modes,
        }
        if word_rows:
            lw = max(1, max(len(v[0]) for v in word_rows.values()))
            wid = torch.full((bsz, lw), PAD_ID, dtype=torch.long, device=device)
            wld = torch.zeros((bsz, lw), dtype=torch.long, device=device)
            wcs = torch.zeros((bsz, lw), dtype=torch.long, device=device)
            wln = torch.zeros(bsz, dtype=torch.long, device=device)
            for i, (w, l, c) in word_rows.items():
                n = len(w)
                if n:
                    wid[i, :n] = torch.tensor(w, dtype=torch.long, device=device)
                    wld[i, :n] = torch.tensor(l, dtype=torch.long, device=device)
                    wcs[i, :n] = torch.tensor(c, dtype=torch.long, device=device)
                wln[i] = n
            out_d.update({"gen_word_ids": wid, "gen_word_lead": wld, "gen_word_case": wcs, "gen_word_lens": wln})
        return out_d
