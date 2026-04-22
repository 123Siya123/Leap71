"""Tier 3 — Noyron: physics-aware knowledge modules.

These classes encode engineering principles.  Each exposes ``validate()``
(checks physical consistency of inputs) and ``build()`` (emits a
VoxelField).  They are intended to be composed to build complex machines.
"""

from .knowledge import KnowledgeModule, BuildResult
from .fluid import FluidChannel, darcy_weisbach_pressure_drop, reynolds_number
from .thermal import TPMSHeatExchanger
from .structural import StructuralBracket

__all__ = [
    "KnowledgeModule", "BuildResult",
    "FluidChannel",
    "darcy_weisbach_pressure_drop", "reynolds_number",
    "TPMSHeatExchanger",
    "StructuralBracket",
]
