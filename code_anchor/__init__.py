"""code_anchor: Code-Grounded Semantic Anchoring & Four-Layer Cartridge Cortex.

Boundary Rule (extends #108):
- `model/` and `training/` remain 100% modality-agnostic Universal Brain Engines
  and MUST NEVER import from `code_anchor/`.
- `code_anchor/` compiles deterministic L0 AST syntax, L1 core programming
  primitives, L2 domain cartridges, L3 repo symbol cartridges, and execution
  traces (Sigma_t -> Sigma_{t+1}) into the Universal Anchor Frame Protocol
  consumed by the universal Right Brain, Callosum, and non-AR Left Brain in `model/`.
"""

from code_anchor.protocol import (
    ActiveSymbolPoolSpec,
    CartridgeLayer,
    ExecutionStateDeltaSpec,
    SlotRole,
    UniversalAnchorSpec,
)

__all__ = [
    "ActiveSymbolPoolSpec",
    "CartridgeLayer",
    "ExecutionStateDeltaSpec",
    "SlotRole",
    "UniversalAnchorSpec",
]
