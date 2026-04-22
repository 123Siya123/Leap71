"""Thermal knowledge: TPMS heat exchangers.

Gyroids and related minimal surfaces are the state-of-the-art for compact
AM heat exchangers because the surface divides 3-space into two disjoint,
continuous labyrinths — each becomes one fluid stream.  A thin
printed wall of the minimal surface gives very high area-per-volume with
tractable pressure drops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np

from .knowledge import KnowledgeModule, BuildResult
from ..kernel.bbox import BBox3
from ..kernel.implicit import Clip, Intersection, Shell, Negate, Offset
from ..kernel.voxels import VoxelField
from ..shapes.tpms import Gyroid, SchwarzP, SchwarzD, Neovius, Lidinoid, TPMSWall
from ..shapes.primitives import Box


_TPMS_MAP = {
    "gyroid": Gyroid,
    "schwarzp": SchwarzP,
    "schwarzd": SchwarzD,
    "neovius": Neovius,
    "lidinoid": Lidinoid,
}


@dataclass
class TPMSHeatExchanger(KnowledgeModule):
    """Counter-flow TPMS heat exchanger core.

    Emits three outputs:
      * primary ``voxels``: the solid wall (3D-printable core).
      * aux[``fluid_a``]: voxel mask of the fluid-A channel network.
      * aux[``fluid_b``]: voxel mask of the fluid-B channel network.
    """

    size_mm: np.ndarray              # (3,) core dimensions
    cell_size_mm: float = 6.0
    wall_thickness_mm: float = 0.6
    tpms_type: str = "gyroid"
    iso: float = 0.0                 # surface iso-level; 0 is the pure minimal surface
    voxel_size_mm: float = 0.3
    name: str = "TPMSHeatExchanger"

    # Derived at build time
    area_mm2: float = field(default=0.0, init=False)
    volume_mm3: float = field(default=0.0, init=False)

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.size_mm = np.asarray(self.size_mm, dtype=np.float64).reshape(3)

    def validate(self) -> List[str]:
        issues: List[str] = []
        if self.tpms_type not in _TPMS_MAP:
            issues.append(f"unknown tpms_type '{self.tpms_type}'; "
                          f"expected one of {sorted(_TPMS_MAP.keys())}")
        if self.wall_thickness_mm <= 0:
            issues.append("wall_thickness_mm must be > 0")
        if self.wall_thickness_mm > 0.5 * self.cell_size_mm:
            issues.append("wall_thickness_mm > cell_size/2 — fluid channels "
                          "will disappear")
        if self.voxel_size_mm > 0.6 * self.wall_thickness_mm:
            issues.append(
                f"voxel_size ({self.voxel_size_mm}) is too coarse to "
                f"resolve wall_thickness ({self.wall_thickness_mm}); "
                f"use voxel_size <= {0.6 * self.wall_thickness_mm:.2f} mm")
        if np.any(self.size_mm <= 0):
            issues.append("size_mm components must be > 0")
        return issues

    # ------------------------------------------------------------------
    def _build_impl(self, result: BuildResult) -> None:
        result.log(f"[{self.name}] {self.tpms_type} L={self.cell_size_mm}mm, "
                   f"t={self.wall_thickness_mm}mm, vs={self.voxel_size_mm}mm")

        core_bbox = BBox3.from_center_size(
            center=(0.0, 0.0, 0.0), size=self.size_mm)

        tpms_cls = _TPMS_MAP[self.tpms_type]
        tpms = tpms_cls(cell_size=self.cell_size_mm, iso=self.iso)

        # Walls = |tpms| - t/2, clipped to the core bbox.
        wall_implicit = TPMSWall(tpms, self.wall_thickness_mm)
        wall_clipped = Clip(wall_implicit, core_bbox)

        # Fluid A: positive side of the TPMS (f > 0), minus the wall.
        # Fluid B: negative side (f < 0), minus the wall.  Equivalently:
        #   A-domain = clip(tpms - t/2)         (solid at tpms > t/2)
        #   B-domain = clip(-tpms - t/2)        (solid at tpms < -t/2)
        # Here we return masks, not SDFs of the complement.
        fluidA_implicit = Clip(Offset(tpms, self.wall_thickness_mm / 2.0),
                               core_bbox)
        fluidB_implicit = Clip(Offset(Negate(tpms),
                                      self.wall_thickness_mm / 2.0),
                               core_bbox)

        vs = self.voxel_size_mm
        wall = VoxelField.from_implicit(wall_clipped, bbox=core_bbox,
                                        voxel_size=vs, pad=1.0)
        fluid_a = VoxelField.from_implicit(fluidA_implicit, bbox=core_bbox,
                                           voxel_size=vs, pad=1.0)
        fluid_b = VoxelField.from_implicit(fluidB_implicit, bbox=core_bbox,
                                           voxel_size=vs, pad=1.0)

        result.voxels = wall
        result.aux["fluid_a"] = fluid_a
        result.aux["fluid_b"] = fluid_b

        self.volume_mm3 = wall.volume_mm3()
        self.area_mm2 = wall.surface_area_mm2() * 0.5  # wall has two faces

        vol_core = float(np.prod(self.size_mm))
        result.log(f"  solid volume  = {self.volume_mm3:.1f} mm³ "
                   f"({100 * self.volume_mm3 / vol_core:.1f} % of envelope)")
        result.log(f"  fluid A vol   = {fluid_a.volume_mm3():.1f} mm³")
        result.log(f"  fluid B vol   = {fluid_b.volume_mm3():.1f} mm³")
        result.log(f"  heat-transfer surface ≈ {self.area_mm2:.1f} mm² "
                   f"({self.area_mm2 / vol_core:.2f} mm²/mm³)")
