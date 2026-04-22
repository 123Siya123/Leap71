"""Tier 1 — Geometry Kernel (PicoGK-equivalent)."""

from .bbox import BBox3
from .implicit import Implicit
from .voxels import VoxelField
from .lattice import Lattice
from .mesh import Mesh
from . import io

__all__ = ["BBox3", "Implicit", "VoxelField", "Lattice", "Mesh", "io"]
