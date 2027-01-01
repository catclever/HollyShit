"""Universal Dual-Brain Harness over `UniversalAnchorSpec` (Reusing `model/` One-Way).

Strict Boundary Compliance:
- One-way imports ONLY: `code_anchor/probes/universal_brain_harness.py -> model/`.
- Zero modifications or reverse imports in `model/` or `training/`.
- Strict PyTorch MPS safety (`#131` + MPS LayerNorm gotcha):
    * Uses `MPSafeLayerNorm` and `_fp32_guard` from `model/phase5_v6_reasoning_deltanet.py`
    * ZERO `.index_copy_` calls
    * ZERO unconditional `non_blocking=True` transfers (`non_blocking=(device.type == "cuda")`)
    * FP32 execution on MPS/CPU

Components:
- `SlotFrameCodec`: Encodes/decodes 4-slot AST frames against `L0/L1 ∪ A_active[t]`
- `UniversalSlotAnchorBank`: Per-slot L2 unit-sphere anchor embeddings (`UniversalAnchorSpec`)
- `CallosumIndep4SlotHead`: `#135` Gate-3 `K=4` independent EMA-WTA mode anchors (ZERO shared
  `mu_u`, `u_prev`-free candidate scoring, within-sample `#076`-safe angular repulsion)
- `UniversalDeltaNetRightBrain`: Universal `GatedDeltaNetStreamV6` Right Brain + `CallosumIndep4SlotHead`
  + optional training-only `ExecStateGroundingHead` (`Sigma_t -> Sigma_{t+1}`)
- `NonARSimplexCodeLeftBrain`: Within-beat 100% non-autoregressive (`#097`) SimplexFlow parallel
  code statement realizer (`<= 20` tokens per beat, `#120`)
- Three Gate-1 Snappers (`Continuous-NoSnap`, `Whole-Beat-Snap`, `Slot-Competitive-Snap`)
- Bootstrap 95% CI utilities
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.l0_ast.python_ast_compiler import (
    L1_STATIC_SYMBOLS,
    L1_SYM_TO_ID,
    MAX_PTR_SLOTS,
    OP_TO_ID,
    OP_VOCAB,
    PAD_TOK_ID,
    SPECIAL_SYMBOLS,
    SYNTAX_TOKEN_VOCAB,
    StatementBeatFrame,
    detokenize_statement_surface,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, UniversalAnchorSpec
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    MPSafeLayerNorm,
    _fp32_guard,
)

# ---------------------------------------------------------------------------
# 1. Slot Frame Codec (`L0/L1 ∪ A_active` <-> Integer Anchor IDs)
# ---------------------------------------------------------------------------

NUM_OP_ANCHORS: int = len(OP_VOCAB)
L1_SYM_COUNT: int = len(L1_STATIC_SYMBOLS)
NUM_SYM_ANCHORS: int = L1_SYM_COUNT + MAX_PTR_SLOTS  # L1 static + 64 dynamic A_active slots

NONE_SYM_ID: int = L1_SYM_TO_ID["<NONE>"]
RET_SYM_ID: int = L1_SYM_TO_ID["<RET>"]
BRANCH_SYM_ID: int = L1_SYM_TO_ID["<BRANCH>"]
FRESH_SYM_ID: int = L1_SYM_TO_ID["<FRESH_VAR>"]
UNK_SYM_ID: int = L1_SYM_TO_ID["<UNK_SYM>"]


def select_device(requested: str = "auto") -> torch.device:
    """Select local compute device safely (MPS if available and requested, else CPU)."""
    req = str(requested).strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device_safe(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """MPS-safe transfer: NEVER use `non_blocking=True` on MPS (`#131`)."""
    return tensor.to(device=device, non_blocking=(device.type == "cuda"))


def encode_symbol_to_anchor_id(
    sym: str,
    active_names: Sequence[str],
    is_target_slot: bool = False,
) -> int:
    """Map a symbol name to its anchor index in `[0, NUM_SYM_ANCHORS - 1]`."""
    if sym in L1_SYM_TO_ID:
        return L1_SYM_TO_ID[sym]
    for idx, name in enumerate(active_names[:MAX_PTR_SLOTS]):
        if name == sym:
            return L1_SYM_COUNT + idx
    if is_target_slot:
        return FRESH_SYM_ID
    return UNK_SYM_ID


def decode_anchor_id_to_symbol(
    anchor_id: int,
    active_names: Sequence[str],
    fresh_name: str = "v_new",
) -> str:
    """Decode an anchor ID back to a symbol string or active variable name."""
    if 0 <= anchor_id < L1_SYM_COUNT:
        sym = L1_STATIC_SYMBOLS[anchor_id]
        return fresh_name if sym == "<FRESH_VAR>" else sym
    ptr = anchor_id - L1_SYM_COUNT
    if 0 <= ptr < len(active_names):
        return active_names[ptr]
    return f"__ghost_ptr_{ptr}"


def encode_beat_slot_ids(beat: StatementBeatFrame) -> Tuple[int, int, int, int]:
    """Encode a `StatementBeatFrame` into `(op_id, lhs_id, arg0_id, arg1_id)`."""
    active_names = [s.name for s in beat.active_scope_before]
    s0 = OP_TO_ID.get(beat.op_kind, 0)
    s1 = encode_symbol_to_anchor_id(beat.target_lhs, active_names, is_target_slot=True)
    s2 = encode_symbol_to_anchor_id(beat.arg0_callee, active_names, is_target_slot=False)
    s3 = encode_symbol_to_anchor_id(beat.arg1_args_ctrl, active_names, is_target_slot=False)
    return (s0, s1, s2, s3)


def build_valid_slot_masks(
    n_active: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return boolean valid masks `(mask_target, mask_arg0, mask_arg1)` of shape `(NUM_SYM_ANCHORS,)`.

    Enforces closed lexical scope boundaries `A_active[t]` for Slot-wise Competitive Snapping:
      - `Slot 1 (TARGET_LHS)`: `{<NONE>, <RET>, <BRANCH>, <FRESH_VAR>} ∪ A_active[0..n_active-1]`
      - `Slot 2 (ARG0_CALLEE)`: `L1 builtins & literals ∪ A_active[0..n_active-1]` (+ `<NONE>`)
      - `Slot 3 (ARG1_ARGS_CTRL)`: `L1 builtins & literals ∪ A_active[0..n_active-1]` (+ `<NONE>`)
    """
    n_act = max(0, min(int(n_active), MAX_PTR_SLOTS))

    m_tgt = torch.zeros(NUM_SYM_ANCHORS, dtype=torch.bool, device=device)
    m_tgt[NONE_SYM_ID] = True
    m_tgt[RET_SYM_ID] = True
    m_tgt[BRANCH_SYM_ID] = True
    m_tgt[FRESH_SYM_ID] = True
    if n_act > 0:
        m_tgt[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True

    m_read = torch.zeros(NUM_SYM_ANCHORS, dtype=torch.bool, device=device)
    m_read[NONE_SYM_ID] = True
    # Allow all safe L1 builtins and canonical literals (indices >= len(SPECIAL_SYMBOLS))
    m_read[len(SPECIAL_SYMBOLS) : L1_SYM_COUNT] = True
    if n_act > 0:
        m_read[L1_SYM_COUNT : L1_SYM_COUNT + n_act] = True

    return m_tgt, m_read, m_read.clone()


# ---------------------------------------------------------------------------
# 2. Universal Anchor Bank (Per-Slot Unit-Sphere Geometry)
# ---------------------------------------------------------------------------


class UniversalSlotAnchorBank(nn.Module):
    """Per-slot L2 unit-sphere anchor embeddings conforming to `UniversalAnchorSpec`."""

    def __init__(self, spec: UniversalAnchorSpec = UniversalAnchorSpec()) -> None:
        super().__init__()
        self.spec = spec
        self.num_slots = spec.num_slots
        self.slot_dim = spec.slot_dim

        # Fixed orthonormal-initialized unit-sphere anchor banks (frozen or gently trainable)
        op_w = self._init_well_separated(NUM_OP_ANCHORS, self.slot_dim, seed=101)
        sym_w = self._init_well_separated(NUM_SYM_ANCHORS, self.slot_dim, seed=202)
        self.op_anchors = nn.Parameter(op_w, requires_grad=False)
        self.sym_anchors = nn.Parameter(sym_w, requires_grad=False)

    @staticmethod
    def _init_well_separated(n: int, dim: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        if n <= dim:
            q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float32))
            return F.normalize(q[:n, :dim].contiguous(), p=2, dim=-1, eps=1e-6)
        raw = torch.randn(n, dim, generator=g, dtype=torch.float32)
        return F.normalize(raw, p=2, dim=-1, eps=1e-6)

    def get_op_bank(self) -> torch.Tensor:
        with _fp32_guard(self.op_anchors.device):
            return F.normalize(self.op_anchors.float(), p=2, dim=-1, eps=1e-6)

    def get_sym_bank(self) -> torch.Tensor:
        with _fp32_guard(self.sym_anchors.device):
            return F.normalize(self.sym_anchors.float(), p=2, dim=-1, eps=1e-6)

    def embed_slot_ids(self, slot_ids: torch.Tensor) -> torch.Tensor:
        """Embed `(..., 4)` integer slot IDs into unit-sphere `(..., 4, slot_dim)` frames."""
        op_bank = self.get_op_bank()
        sym_bank = self.get_sym_bank()
        s0 = op_bank[slot_ids[..., 0].clamp(0, NUM_OP_ANCHORS - 1)]
        s1 = sym_bank[slot_ids[..., 1].clamp(0, NUM_SYM_ANCHORS - 1)]
        s2 = sym_bank[slot_ids[..., 2].clamp(0, NUM_SYM_ANCHORS - 1)]
        s3 = sym_bank[slot_ids[..., 3].clamp(0, NUM_SYM_ANCHORS - 1)]
        return torch.stack([s0, s1, s2, s3], dim=-2)


# ---------------------------------------------------------------------------
# 3. Callosum K=4 Independent EMA-WTA Mode Anchors & Universal Right Brain
# ---------------------------------------------------------------------------


class CallosumIndep4SlotHead(nn.Module):
    """`#135` Gate-3 `K=4` Independent EMA-WTA Mode Anchors over 4-slot Universal Frames.

    Strictly follows `#135` S0 rules:
      - ZERO shared regressed `mu_u`
      - `K=4` independent mode projection heads `(mu_k)` with orthogonal mode embeddings
      - Per-slot L2 unit-sphere normalization (`unit_sphere_per_slot=True`)
      - EMA load-balanced WTA winner selection (`branch_load_ema`)
      - Within-sample `#076`-safe angular repulsion (`F.relu(sim_kk - 0.35)`)
      - `u_prev`-free candidate mode scorer
    """

    def __init__(
        self,
        hidden_dim: int,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        num_modes: int = 4,
        ema_decay: float = 0.95,
        ema_balance_strength: float = 0.35,
        repel_cos_threshold: float = 0.35,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.spec = spec
        self.num_slots = spec.num_slots
        self.slot_dim = spec.slot_dim
        self.flat_dim = spec.flat_dim
        self.num_modes = int(num_modes)
        self.ema_decay = float(ema_decay)
        self.ema_balance_strength = float(ema_balance_strength)
        self.repel_cos_threshold = float(repel_cos_threshold)

        self.pre_norm = MPSafeLayerNorm(self.hidden_dim)
        q_dim = max(self.hidden_dim, self.num_modes)
        q_mat, _ = torch.linalg.qr(torch.randn(q_dim, q_dim, dtype=torch.float32))
        self.mode_emb = nn.Parameter(q_mat[: self.num_modes, : self.hidden_dim].contiguous() * 0.40)

        self.mu_weight = nn.Parameter(torch.empty(self.num_modes, self.flat_dim, self.hidden_dim))
        self.mu_bias = nn.Parameter(torch.zeros(self.num_modes, self.flat_dim))
        with torch.no_grad():
            bound = 1.0 / math.sqrt(float(self.hidden_dim))
            for k in range(self.num_modes):
                nn.init.uniform_(self.mu_weight[k], -bound, bound)
            q_d, _ = torch.linalg.qr(
                torch.randn(max(self.flat_dim, self.num_modes), max(self.flat_dim, self.num_modes))
            )
            self.mu_bias.copy_(q_d[: self.num_modes, : self.flat_dim].contiguous() * 0.20)

        # u_prev-free mode selector scoring each of the K independent branches from hidden state
        self.mode_scorer = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 2, self.num_modes),
        )
        self.register_buffer(
            "branch_load_ema",
            torch.full((self.num_modes,), 1.0 / float(self.num_modes), dtype=torch.float32),
            persistent=True,
        )

    def predict_k_frames(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict `K=4` independent 4-slot unit-sphere frames `(N, K, 4, D_slot)` + mode logits `(N, K)`."""
        h_n = self.pre_norm(h)
        h_k = F.silu(h_n.unsqueeze(1) + self.mode_emb.unsqueeze(0))  # (N, K, H)
        h_kn = h_k.transpose(0, 1).contiguous()  # (K, N, H)
        raw_kn = torch.bmm(h_kn, self.mu_weight.transpose(1, 2)) + self.mu_bias.unsqueeze(1)  # (K, N, 4*D)
        raw_nk = raw_kn.transpose(0, 1).view(h.size(0), self.num_modes, self.num_slots, self.slot_dim)
        with _fp32_guard(h.device):
            frames_k = F.normalize(raw_nk.float(), p=2, dim=-1, eps=1e-6)
        mode_logits = self.mode_scorer(h_n)
        return frames_k, mode_logits

    def compute_wta_loss(
        self,
        h: torch.Tensor,
        target_frames: torch.Tensor,
        target_slot_ids: torch.Tensor,
        anchor_bank: UniversalSlotAnchorBank,
        temp: float = 0.10,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute EMA-balanced WTA multi-slot cosine + anchor CE + mode-scorer + repulsion loss."""
        device = h.device
        n = h.size(0)
        k = self.num_modes
        frames_k, mode_logits = self.predict_k_frames(h)  # (N, K, 4, D_slot)

        with _fp32_guard(device):
            tgt_u = F.normalize(target_frames.float(), p=2, dim=-1, eps=1e-6)  # (N, 4, D_slot)
            # Mean per-slot cosine similarity across the 4 slots for each branch k
            slot_cos = (frames_k * tgt_u.unsqueeze(1)).sum(dim=-1)  # (N, K, 4)
            mean_cos = slot_cos.mean(dim=-1)  # (N, K)

            with torch.no_grad():
                ema_cur = self.branch_load_ema.to(device=device, dtype=torch.float32)
                b_ema = -self.ema_balance_strength * (ema_cur - (1.0 / float(k))).unsqueeze(0)
                k_star = (mean_cos.detach() + b_ema).argmax(dim=-1)  # (N,)
                if self.training and n > 0:
                    hist = F.one_hot(k_star, num_classes=k).float().mean(dim=0)
                    self.branch_load_ema.copy_(
                        self.ema_decay * self.branch_load_ema
                        + (1.0 - self.ema_decay) * hist.to(self.branch_load_ema.device)
                    )

            rows = torch.arange(n, device=device)
            win_frame = frames_k[rows, k_star]  # (N, 4, D_slot)

            # 1. Per-slot spherical cosine alignment loss on winner branch
            loss_cos = (1.0 - (win_frame * tgt_u).sum(dim=-1)).mean()

            # 2. Per-slot contrastive classification against unit-sphere anchor banks
            op_bank = anchor_bank.get_op_bank()
            sym_bank = anchor_bank.get_sym_bank()
            logits_s0 = (win_frame[:, 0, :] @ op_bank.T) / temp
            logits_s1 = (win_frame[:, 1, :] @ sym_bank.T) / temp
            logits_s2 = (win_frame[:, 2, :] @ sym_bank.T) / temp
            logits_s3 = (win_frame[:, 3, :] @ sym_bank.T) / temp

            loss_ce = 0.25 * (
                F.cross_entropy(logits_s0, target_slot_ids[:, 0].long())
                + F.cross_entropy(logits_s1, target_slot_ids[:, 1].long())
                + F.cross_entropy(logits_s2, target_slot_ids[:, 2].long())
                + F.cross_entropy(logits_s3, target_slot_ids[:, 3].long())
            )

            # 3. u_prev-free mode scorer predicts winner branch k*
            loss_mode = F.cross_entropy(mode_logits.float(), k_star)

            # 4. Within-sample #076-safe angular repulsion between K branches
            flat_k = F.normalize(frames_k.reshape(n, k, -1), p=2, dim=-1, eps=1e-6)
            sim_kk = torch.bmm(flat_k, flat_k.transpose(1, 2))  # (N, K, K)
            eye = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)
            off_diag = sim_kk.masked_fill(eye, -1.0)
            loss_repel = F.relu(off_diag - self.repel_cos_threshold).pow(2).mean()

            total = loss_cos + 0.50 * loss_ce + 0.25 * loss_mode + 0.05 * loss_repel
            return total, {
                "loss_total": float(total.detach().item()),
                "loss_cos": float(loss_cos.detach().item()),
                "loss_ce": float(loss_ce.detach().item()),
                "loss_mode": float(loss_mode.detach().item()),
            }

    @torch.no_grad()
    def select_best_frame(self, h: torch.Tensor) -> torch.Tensor:
        """Select highest-scoring independent mode frame `(N, 4, D_slot)` without `u_prev`."""
        frames_k, mode_logits = self.predict_k_frames(h)
        k_best = mode_logits.argmax(dim=-1)
        rows = torch.arange(h.size(0), device=h.device)
        return frames_k[rows, k_best]


class UniversalDeltaNetRightBrain(nn.Module):
    """Universal Modality-Agnostic Right Brain (`GatedDeltaNetStreamV6` + `CallosumIndep4SlotHead`)."""

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        num_modes: int = 4,
        exec_state_dim: int = ExecutionStateDeltaSpec().state_summary_dim,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.hidden_dim = int(hidden_dim)
        self.exec_state_dim = int(exec_state_dim)

        self.in_proj = nn.Sequential(
            nn.Linear(spec.flat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )
        self.callosum = CallosumIndep4SlotHead(
            hidden_dim=self.hidden_dim,
            spec=spec,
            num_modes=num_modes,
        )
        # Training-only execution state grounding head (Gate 2 Arm 2B; NEVER called at inference!)
        self.exec_state_head = nn.Linear(self.hidden_dim, self.exec_state_dim)

    def forward_sequence(
        self,
        beat_frames: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run `GatedDeltaNetStreamV6` over `(B, T, 4, D_slot)` -> hidden states `(B, T, H)`."""
        bsz, seq_len, _, _ = beat_frames.shape
        x = self.in_proj(beat_frames.float().reshape(bsz, seq_len, -1))
        return self.deltanet(x, mask=mask)

    def step(
        self,
        beat_frame: torch.Tensor,
        states: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Single recurrent beat step for blind multi-step rollout."""
        x = self.in_proj(beat_frame.float().reshape(beat_frame.size(0), -1))
        return self.deltanet.step(x, states=states)


# ---------------------------------------------------------------------------
# 4. Within-Beat Non-Autoregressive SimplexFlow Left Brain (`#097`, `<= 20` tok)
# ---------------------------------------------------------------------------


class NonARSimplexCodeLeftBrain(nn.Module):
    """100% Non-Autoregressive parallel code statement realizer conditioned on 4-slot frames.

    Takes `z_frame: (B, 4, D_slot)` and refines a parallel simplex distribution over all
    `L = max_beat_tokens` (20) surface tokens simultaneously in 2 flow steps (ZERO AR decoding!).
    """

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        vocab_size: int = len(SYNTAX_TOKEN_VOCAB),
        hidden_dim: int = 192,
        num_flow_steps: int = 2,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.max_len = spec.max_beat_tokens
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.num_flow_steps = max(1, int(num_flow_steps))

        self.slot_proj = nn.Linear(spec.slot_dim, self.hidden_dim)
        self.flat_proj = nn.Linear(spec.flat_dim, self.hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, self.max_len, self.hidden_dim) * 0.05)

        # Learned position-to-slot routing weights (all L positions attend in parallel to 4 slots)
        self.pos_slot_attn = nn.Linear(self.hidden_dim, spec.num_slots)
        self.simplex_emb = nn.Linear(self.vocab_size, self.hidden_dim, bias=False)

        self.refine_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    MPSafeLayerNorm(self.hidden_dim),
                    nn.Linear(self.hidden_dim, self.hidden_dim * 2),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                )
                for _ in range(self.num_flow_steps)
            ]
        )
        # Lightweight parallel token-mixing MLP across positions (non-causal, O(L))
        self.pos_mix = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim),
            nn.Linear(self.max_len, self.max_len),
        )
        self.out_norm = MPSafeLayerNorm(self.hidden_dim)
        self.vocab_head = nn.Linear(self.hidden_dim, self.vocab_size)

    def forward(self, z_frame: torch.Tensor) -> torch.Tensor:
        """Non-AR parallel realization: `(B, 4, D_slot)` -> logits `(B, L=20, V)`."""
        bsz = z_frame.size(0)
        z_f = z_frame.float()
        s_h = self.slot_proj(z_f)  # (B, 4, H)
        g_h = self.flat_proj(z_f.reshape(bsz, -1)).unsqueeze(1)  # (B, 1, H)

        pos = self.pos_emb.expand(bsz, self.max_len, self.hidden_dim)
        # Parallel slot routing per token position
        attn_w = F.softmax(self.pos_slot_attn(pos + g_h), dim=-1)  # (B, L, 4)
        slot_ctx = torch.bmm(attn_w, s_h)  # (B, L, H)

        h = pos + g_h + slot_ctx
        # Start on uniform simplex over vocabulary and run parallel SimplexFlow refinement
        probs = torch.full(
            (bsz, self.max_len, self.vocab_size),
            1.0 / float(self.vocab_size),
            device=z_frame.device,
            dtype=torch.float32,
        )
        logits = torch.zeros_like(probs)
        for blk in self.refine_blocks:
            h_in = h + self.simplex_emb(probs)
            h = h + blk(h_in)
            # Non-causal parallel position mixing
            h_t = self.pos_mix[0](h).transpose(1, 2)
            h = h + self.pos_mix[1](h_t).transpose(1, 2)
            logits = self.vocab_head(self.out_norm(h))
            probs = F.softmax(logits.float(), dim=-1)
        return logits


# ---------------------------------------------------------------------------
# 5. Gate-1 Snapping Arms (1A Continuous-NoSnap vs 1B Whole-Beat vs 1C Slot-Snap)
# ---------------------------------------------------------------------------


@torch.no_grad()
def snap_continuous_noop(z_hat: torch.Tensor) -> torch.Tensor:
    """Arm 1A (Continuous-NoSnap): pass continuous predicted 4-slot frame directly to Left Brain."""
    with _fp32_guard(z_hat.device):
        return F.normalize(z_hat.float(), p=2, dim=-1, eps=1e-6)


@torch.no_grad()
def snap_whole_beat(
    z_hat: torch.Tensor,
    whole_beat_pool: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Arm 1B (Whole-Beat-Snap): snap flattened `4*D_slot` beat to nearest whole beat in pool."""
    with _fp32_guard(z_hat.device):
        q = F.normalize(z_hat.float().reshape(1, -1), p=2, dim=-1, eps=1e-6)
        pool_flat = F.normalize(
            whole_beat_pool.float().reshape(whole_beat_pool.size(0), -1), p=2, dim=-1, eps=1e-6
        )
        sims = (q @ pool_flat.T).squeeze(0)
        best_idx = int(sims.argmax().item())
        return whole_beat_pool[best_idx].clone(), best_idx


@torch.no_grad()
def snap_slot_competitive(
    z_hat: torch.Tensor,
    anchor_bank: UniversalSlotAnchorBank,
    n_active: int,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """Arm 1C (Slot-Competitive-Snap): parallel unit-sphere energy snapping across all 4 slots.

    - Slot 0 snaps onto closed `L0/L1` op anchor bank.
    - Slot 1 snaps onto `A_active[t] ∪ {<NONE>, <RET>, <BRANCH>, <FRESH_VAR>}`.
    - Slots 2 & 3 snap strictly onto live `A_active[t] ∪ L1_safe_builtins_literals`.
    """
    device = z_hat.device
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    m_tgt, m_a0, m_a1 = build_valid_slot_masks(n_active=n_active, device=device)

    with _fp32_guard(device):
        z_u = F.normalize(z_hat.float(), p=2, dim=-1, eps=1e-6)  # (4, D_slot)

        s0_scores = z_u[0] @ op_bank.T
        s0_id = int(s0_scores.argmax().item())

        s1_scores = (z_u[1] @ sym_bank.T).masked_fill(~m_tgt, float("-inf"))
        s1_id = int(s1_scores.argmax().item())

        s2_scores = (z_u[2] @ sym_bank.T).masked_fill(~m_a0, float("-inf"))
        s2_id = int(s2_scores.argmax().item())

        s3_scores = (z_u[3] @ sym_bank.T).masked_fill(~m_a1, float("-inf"))
        s3_id = int(s3_scores.argmax().item())

        snapped = torch.stack(
            [op_bank[s0_id], sym_bank[s1_id], sym_bank[s2_id], sym_bank[s3_id]], dim=0
        )
        return snapped, (s0_id, s1_id, s2_id, s3_id)


# ---------------------------------------------------------------------------
# 6. Bootstrap 95% CI Utilities
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean and deterministic percentile 95% bootstrap CI."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    mean_v = sum(vals) / n
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": mean_v, "ci_lo": lo, "ci_hi": hi, "n": n}


def bootstrap_delta_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for `mean(vals_a - vals_b)` (positive means A > B)."""
    assert len(vals_a) == len(vals_b), "Paired bootstrap requires equal lengths"
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    return bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)
