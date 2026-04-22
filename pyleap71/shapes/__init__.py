"""Tier 2 — ShapeKernel: reusable base shapes, TPMS, beam lattices."""

from .primitives import (
    Sphere,
    Box,
    Cylinder,
    Cone,
    Torus,
    HalfSpace,
    Pipe,
)
from .tpms import (
    Gyroid,
    SchwarzP,
    SchwarzD,
    Neovius,
    Lidinoid,
    TPMSWall,
)
from .beam_lattice import BeamLattice, cubic_lattice_nodes_edges

__all__ = [
    "Sphere", "Box", "Cylinder", "Cone", "Torus", "HalfSpace", "Pipe",
    "Gyroid", "SchwarzP", "SchwarzD", "Neovius", "Lidinoid", "TPMSWall",
    "BeamLattice", "cubic_lattice_nodes_edges",
]
