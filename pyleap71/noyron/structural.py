"""Structural knowledge modules — a SIMP-flavoured topology-optimised
bracket.

This is NOT a full FEM-based optimiser — we implement a closed-form
approximation that captures the essential behaviour: material follows
the dominant load path between the fixed supports and the load point, and
is thinned out perpendicular to that path.

For production use this would be driven by a solver (e.g. scipy.sparse +
conjugate-gradient); the approach here is intentionally lightweight but
physically motivated.  The resulting density field is thresholded to
produce a manifold SDF.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence
import numpy as np

from .knowledge import KnowledgeModule, BuildResult
from ..kernel.bbox import BBox3
from ..kernel.voxels import VoxelField
from ..kernel.implicit import Implicit, Clip, Union as IUnion, Offset
from ..shapes.primitives import Sphere, Box, Cylinder


@dataclass
class StructuralBracket(KnowledgeModule):
    """Approximate optimised bracket between one or more supports and a
    load attachment point.

    The algorithm:
      1. For each grid voxel, compute the influence from each load path as
         exp(-d² / 2σ²) where d is distance from the voxel to the
         straight line between the support and the load.
      2. Combine influences multiplicatively (logical AND, so material is
         kept where ALL load paths overlap) or additively (OR) depending
         on ``load_combination``.
      3. Threshold at ``volume_fraction`` to obtain the final shape.

    The resulting geometry naturally follows the load path and tapers
    away from it — a reasonable approximation of a Michell truss.
    """

    supports: np.ndarray             # (S, 3) support locations
    load_point: np.ndarray           # (3,) load attachment
    envelope_mm: np.ndarray          # bounding envelope size (3,)
    envelope_center: np.ndarray = field(
        default_factory=lambda: np.array([0., 0., 0.]))
    strut_sigma_mm: float = 6.0
    volume_fraction: float = 0.2
    load_combination: str = "or"     # 'or' (additive) or 'and' (multiplicative)
    support_boss_radius_mm: float = 4.0
    load_boss_radius_mm: float = 4.0
    voxel_size_mm: float = 0.5
    name: str = "StructuralBracket"

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.supports = np.asarray(self.supports, dtype=np.float64
                                   ).reshape(-1, 3)
        self.load_point = np.asarray(self.load_point, dtype=np.float64
                                     ).reshape(3)
        self.envelope_mm = np.asarray(self.envelope_mm, dtype=np.float64
                                      ).reshape(3)
        self.envelope_center = np.asarray(self.envelope_center,
                                          dtype=np.float64).reshape(3)

    def validate(self) -> List[str]:
        issues: List[str] = []
        if len(self.supports) < 1:
            issues.append("need at least one support")
        if self.load_combination not in ("and", "or"):
            issues.append(f"invalid load_combination: {self.load_combination}")
        if not (0.0 < self.volume_fraction < 1.0):
            issues.append("volume_fraction must be in (0, 1)")
        if self.voxel_size_mm <= 0:
            issues.append("voxel_size_mm must be > 0")
        return issues

    # ------------------------------------------------------------------
    def _build_impl(self, result: BuildResult) -> None:
        result.log(f"[{self.name}] {len(self.supports)} supports, "
                   f"vf={self.volume_fraction:.2f}")

        env = BBox3.from_center_size(self.envelope_center, self.envelope_mm)
        vs = self.voxel_size_mm
        N = np.maximum(np.ceil(self.envelope_mm / vs).astype(int), 1)
        origin = env.vmin.copy()
        xs = origin[0] + (np.arange(N[0]) + 0.5) * vs
        ys = origin[1] + (np.arange(N[1]) + 0.5) * vs
        zs = origin[2] + (np.arange(N[2]) + 0.5) * vs
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        P = np.stack([X, Y, Z], axis=-1)

        sigma = self.strut_sigma_mm
        density = None
        load = self.load_point
        for sup in self.supports:
            ba = load - sup
            l2 = float(np.dot(ba, ba))
            if l2 < 1e-12:
                continue
            pa = P - sup
            t = np.einsum("...i,i->...", pa, ba) / l2
            t_c = np.clip(t, 0.0, 1.0)
            closest = sup + t_c[..., None] * ba
            d = np.linalg.norm(P - closest, axis=-1)
            infl = np.exp(-(d ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
            if density is None:
                density = infl
            elif self.load_combination == "or":
                density = np.maximum(density, infl)
            else:                    # 'and'
                density = density * infl

        if density is None:
            raise ValueError("no valid load paths")

        # Threshold by volume fraction: find τ such that
        #   #{density > τ} / N == volume_fraction
        flat = density.ravel()
        k = int((1.0 - self.volume_fraction) * flat.size)
        tau = np.partition(flat, k)[k]
        sdf = (tau - density).astype(np.float32)          # solid where density > tau
        result.log(f"  density threshold τ = {tau:.4f}")

        vf = VoxelField(sdf, origin, vs)
        # Convert from a binary-ish field into a proper SDF so offsets work.
        vf._redistance(extend_only=False)

        # Add printed bosses for supports & load point so the optimisation
        # doesn't leave them dangling after thresholding.
        boss = None
        for sup in self.supports:
            s = Sphere(sup, self.support_boss_radius_mm)
            boss = s if boss is None else IUnion(boss, s)
        boss = IUnion(boss, Sphere(load, self.load_boss_radius_mm))
        boss_clipped = Clip(boss, env)
        vf = vf.render_implicit(boss_clipped)

        result.voxels = vf
        result.log(f"  volume fraction (actual) = "
                   f"{vf.volume_mm3() / np.prod(self.envelope_mm):.3f}")
