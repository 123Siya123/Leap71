"""Lattice — deferred representation of spheres + capped beams.

Mirrors PicoGK's Lattice class.  Rasterises to a ``VoxelField`` as the union
of each primitive's analytic SDF.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence
import numpy as np

from .bbox import BBox3
from .implicit import Implicit
from .voxels import VoxelField


@dataclass
class _Sphere:
    c: np.ndarray
    r: float


@dataclass
class _Beam:
    a: np.ndarray
    b: np.ndarray
    ra: float
    rb: float
    round_cap: bool = True


class Lattice(Implicit):
    """A lattice is an implicit union of spheres and (possibly tapered)
    capsules.  It is both an :class:`Implicit` (for CSG composition) and
    rasterisable to voxels directly via :meth:`to_voxels`.
    """

    def __init__(self) -> None:
        self._spheres: List[_Sphere] = []
        self._beams: List[_Beam] = []

    # ---- builders --------------------------------------------------------
    def add_sphere(self, center: Sequence[float], radius: float) -> "Lattice":
        self._spheres.append(_Sphere(np.asarray(center, dtype=np.float64),
                                     float(radius)))
        return self

    def add_beam(self, a: Sequence[float], b: Sequence[float],
                 ra: float, rb: Optional[float] = None,
                 round_cap: bool = True) -> "Lattice":
        if rb is None:
            rb = ra
        self._beams.append(_Beam(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64),
            float(ra), float(rb), bool(round_cap)))
        return self

    def add_path(self, points: np.ndarray, radius: float,
                 round_cap: bool = True) -> "Lattice":
        """Convenience: chain of beams following a polyline."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        for i in range(len(pts) - 1):
            self.add_beam(pts[i], pts[i + 1], radius, radius, round_cap)
        return self

    # ---- Implicit interface ---------------------------------------------
    def bbox(self) -> Optional[BBox3]:
        pts = []
        for s in self._spheres:
            pts.append(s.c + s.r)
            pts.append(s.c - s.r)
        for b in self._beams:
            r = max(b.ra, b.rb)
            pts.append(b.a + r)
            pts.append(b.a - r)
            pts.append(b.b + r)
            pts.append(b.b - r)
        if not pts:
            return None
        pts = np.stack(pts, axis=0)
        return BBox3(pts.min(axis=0), pts.max(axis=0))

    def sdf(self, P: np.ndarray) -> np.ndarray:
        d = np.full(P.shape[:-1], np.inf, dtype=np.float64)
        for s in self._spheres:
            d = np.minimum(d, np.linalg.norm(P - s.c, axis=-1) - s.r)
        for b in self._beams:
            d = np.minimum(d, _round_cone_sdf(P, b.a, b.b, b.ra, b.rb))
        return d

    # ---- Rasterisation ---------------------------------------------------
    def to_voxels(self, voxel_size: float = 0.25, pad: float = 1.0,
                  bbox: Optional[BBox3] = None) -> VoxelField:
        bb = bbox if bbox is not None else self.bbox()
        if bb is None:
            raise ValueError("Lattice is empty")
        return VoxelField.from_implicit(self, bbox=bb, voxel_size=voxel_size,
                                        pad=pad)


# ---------------------------------------------------------------------------
# Analytic SDFs
# ---------------------------------------------------------------------------

def _round_cone_sdf(P: np.ndarray, a: np.ndarray, b: np.ndarray,
                    ra: float, rb: float) -> np.ndarray:
    """Signed distance to a round cone with spherical end-caps.

    Iñigo Quilez's exact formula — produces a smooth, C1-continuous surface
    that is tangent to both end-spheres.  Vectorised over P (shape (...,3)).
    """
    ba = b - a
    l2 = float(np.dot(ba, ba))
    if l2 < 1e-20:
        # Degenerate: beam collapses to a sphere of the larger radius.
        return np.linalg.norm(P - a, axis=-1) - max(ra, rb)

    rr = ra - rb
    a2 = l2 - rr * rr
    il2 = 1.0 / l2

    pa = P - a                                           # (...,3)
    y = pa @ ba                                          # (...,)
    z = y - l2                                           # (...,)

    # x2 = |pa * l2 - ba * y|^2  — the perpendicular-squared in axis units.
    tmp = pa * l2 - ba[None, None, None, :] if pa.ndim == 4 else (
        pa * l2 - np.broadcast_to(ba, pa.shape) * y[..., None])
    # Use einsum which broadcasts correctly regardless of input shape.
    q = pa * l2 - ba * y[..., None]
    x2 = np.einsum("...i,...i->...", q, q)

    y2 = y * y * l2
    z2 = z * z * l2

    k = np.sign(rr) * rr * rr * x2

    # Three-way branch: cap-B, cap-A, side.
    cond_capB = np.sign(z) * a2 * z2 > k
    cond_capA = np.sign(y) * a2 * y2 < k
    dist_capB = np.sqrt(np.maximum(x2 + z2, 0.0)) * il2 - rb
    dist_capA = np.sqrt(np.maximum(x2 + y2, 0.0)) * il2 - ra
    dist_side = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - ra

    out = np.where(cond_capB, dist_capB,
                   np.where(cond_capA, dist_capA, dist_side))
    return out
