"""Universal Anchor Frame Protocol shared between domain cortices and `model/`.

Core Principle ("models are universal"):
The cognitive engines in `model/` (GatedDeltaNet Right Brain, K=4 Callosum
Mode/Slot Snapper, and within-beat non-autoregressive SimplexFlow Left Brain)
operate strictly on modality-agnostic structured slot frames and active pointer
pools. Both natural-language UG role frames (#129/#133) and code AST/execution
frames (`code_anchor`) compile into this identical tensor geometry.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class SlotRole(str, Enum):
    """Canonical K_e = 4 universal propositional / statement slot roles.

    Maps isomorphically across modalities:
    - Natural Language (#133): [PRED, ARG0, ARG1, ARG2_POL_META]
    - Code Statement (`code_anchor`): [OP_AST_KIND, TARGET_LHS, ARG0_CALLEE, ARG1_ARGS_CTRL]
    """

    OP_OR_PRED = "op_or_pred"
    TARGET_OR_ARG0 = "target_or_arg0"
    PRIMARY_OR_ARG1 = "primary_or_arg1"
    SECONDARY_OR_META = "secondary_or_meta"


class CartridgeLayer(str, Enum):
    """Four-layer hierarchical semantic anchoring stack for code repositories."""

    L0_SYNTAX = "L0_syntax"          # Zero-learned deterministic parser / AST grammar
    L1_CORE_CODE = "L1_core_code"    # Shared stdlib, builtins, universal dataflow idioms
    L2_DOMAIN = "L2_domain"          # Business-ecosystem cartridge shared across sibling repos
    L3_REPO_SYMBOL = "L3_repo"       # Single-repo private symbols composed from AST definitions


@dataclass(frozen=True)
class UniversalAnchorSpec:
    """Tensor shape & normalization contract for 1 beat entering universal `model/`.

    Attributes:
        num_slots: Number of parallel structural slots per beat (`K_e = 4`).
        slot_dim: Per-slot unit-sphere embedding dimension (`D_slot = 256`, total 1024).
        max_beat_tokens: Maximum non-AR surface tokens/pieces per statement beat (<= 20
            to stay well inside the collision-free SimplexFlow regime, avoiding #120).
        unit_sphere_per_slot: Enforce L2 unit normalization per slot before Straight-Through
            or competitive energy snapping (guards against #035 channel monopoly and
            #040 Jacobian zeroing).
    """

    num_slots: int = 4
    slot_dim: int = 256
    max_beat_tokens: int = 20
    unit_sphere_per_slot: bool = True

    @property
    def flat_dim(self) -> int:
        return self.num_slots * self.slot_dim

    @property
    def slot_order(self) -> Tuple[SlotRole, ...]:
        return (
            SlotRole.OP_OR_PRED,
            SlotRole.TARGET_OR_ARG0,
            SlotRole.PRIMARY_OR_ARG1,
            SlotRole.SECONDARY_OR_META,
        )


@dataclass(frozen=True)
class ActiveSymbolPoolSpec:
    """Contract for `A_active`: in-scope variables / live entities available for pointer snapping."""

    max_active_symbols: int = 64
    symbol_dim: int = 256
    include_type_state_tag: bool = True


@dataclass(frozen=True)
class ExecutionStateDeltaSpec:
    """Training-time execution-trace supervision contract (`Sigma_t -> Sigma_{t+1}`).

    Used only as auxiliary grounding supervision during training and evaluation
    verification; inference runs 100% sandbox-free inside the Right Brain state.
    """

    state_summary_dim: int = 256
    supervise_pre_and_post_state: bool = True
