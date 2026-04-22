"""Analytic SDF primitives — all return :class:`Implicit` instances so they
compose under Boolean, Offset, Shell without any voxel allocation.
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

from ..kernel.bbox import BBox3
from ..kernel.implicit import Implicit


class Sphere(Implicit):
    def __init__(self, center: Sequence[float], radius: float):
        self.c = np.asarray(center, dtype=np.float64).reshape(3)
        self.r = float(radius)

    def sdf(self, P):
        return np.linalg.norm(P - self.c, axis=-1) - self.r

    def bbox(self):
        return BBox3(self.c - self.r, self.c + self.r)


class Box(Implicit):
    """Axis-aligned (optionally rounded) box."""

    def __init__(self, center: Sequence[float], size: Sequence[float],
                 corner_radius: float = 0.0):
        self.c = np.asarray(center, dtype=np.float64).reshape(3)
        self.s = np.asarray(size, dtype=np.float64).reshape(3)
        self.r = float(corner_radius)

    def sdf(self, P):
        # Shrink the box by r then round by r (classic CSG trick).
        q = np.abs(P - self.c) - 0.5 * self.s + self.r
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside - self.r

    def bbox(self):
        return BBox3(self.c - 0.5 * self.s, self.c + 0.5 * self.s)


class HalfSpace(Implicit):
    """A planar half-space; normal points into the OUTSIDE (solid side is
    where (P - p0)·n < 0)."""

    def __init__(self, point: Sequence[float], normal: Sequence[float]):
        self.p0 = np.asarray(point, dtype=np.float64).reshape(3)
        n = np.asarray(normal, dtype=np.float64).reshape(3)
        self.n = n / np.linalg.norm(n)

    def sdf(self, P):
        return np.einsum("...i,i->...", P - self.p0, self.n)

    def bbox(self):
        return None


class Cylinder(Implicit):
    """Finite cylinder from p0 to p1 with radius r (round caps are on by
    default).  If round_caps=False the caps are flat (faster)."""

    def __init__(self, p0: Sequence[float], p1: Sequence[float],
                 radius: float, round_caps: bool = False):
        self.p0 = np.asarray(p0, dtype=np.float64).reshape(3)
        self.p1 = np.asarray(p1, dtype=np.float64).reshape(3)
        self.r = float(radius)
        self.round = bool(round_caps)

    def sdf(self, P):
        ba = self.p1 - self.p0
        l = np.linalg.norm(ba)
        if l < 1e-12:
            return np.linalg.norm(P - self.p0, axis=-1) - self.r
        axis = ba / l
        pa = P - self.p0
        t = np.einsum("...i,i->...", pa, axis)
        perp = pa - t[..., None] * axis
        perp_d = np.linalg.norm(perp, axis=-1)
        if self.round:
            # Round-capped: treat as capsule.
            t_clamp = np.clip(t, 0.0, l)
            closest = self.p0 + t_clamp[..., None] * axis
            return np.linalg.norm(P - closest, axis=-1) - self.r
        # Flat-capped cylinder: 2-D SDF of a line segment crossed with a disk.
        dx = perp_d - self.r          # radial
        dy = np.abs(t - 0.5 * l) - 0.5 * l  # axial (clamped)
        outside = np.sqrt(np.maximum(dx, 0.0) ** 2
                          + np.maximum(dy, 0.0) ** 2)
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        return outside + inside

    def bbox(self):
        r = self.r
        lo = np.minimum(self.p0, self.p1) - r
        hi = np.maximum(self.p0, self.p1) + r
        return BBox3(lo, hi)


class Cone(Implicit):
    """Capped cone — analytic SDF tangent to both end-spheres (reuses the
    Lattice round-cone formula so every primitive is mathematically
    consistent).
    """

    def __init__(self, p0, p1, r0: float, r1: float):
        self.p0 = np.asarray(p0, dtype=np.float64).reshape(3)
        self.p1 = np.asarray(p1, dtype=np.float64).reshape(3)
        self.r0 = float(r0); self.r1 = float(r1)

    def sdf(self, P):
        from ..kernel.lattice import _round_cone_sdf
        return _round_cone_sdf(P, self.p0, self.p1, self.r0, self.r1)

    def bbox(self):
        r = max(self.r0, self.r1)
        lo = np.minimum(self.p0, self.p1) - r
        hi = np.maximum(self.p0, self.p1) + r
        return BBox3(lo, hi)


class Torus(Implicit):
    """Torus centred at `center`, axis=`axis`, major radius R, minor radius r."""

    def __init__(self, center, R: float, r: float,
                 axis: Sequence[float] = (0, 0, 1)):
        self.c = np.asarray(center, dtype=np.float64).reshape(3)
        a = np.asarray(axis, dtype=np.float64).reshape(3)
        self.a = a / np.linalg.norm(a)
        self.R = float(R); self.r = float(r)

    def sdf(self, P):
        q = P - self.c
        z = np.einsum("...i,i->...", q, self.a)
        proj = q - z[..., None] * self.a
        rho = np.linalg.norm(proj, axis=-1)
        d2 = (rho - self.R) ** 2 + z ** 2
        return np.sqrt(d2) - self.r

    def bbox(self):
        e = self.R + self.r
        return BBox3(self.c - e, self.c + e)


class Pipe(Implicit):
    """Pipe along a polyline: union of capsules between consecutive points.

    ``radius`` can be a scalar or a per-point array for variable-radius
    pipes (PicoGK's typical fluid-channel usage).
    """

    def __init__(self, points: Sequence[Sequence[float]], radius):
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if np.isscalar(radius):
            self.radii = np.full(len(self.points), float(radius))
        else:
            self.radii = np.asarray(radius, dtype=np.float64).reshape(-1)
            if len(self.radii) != len(self.points):
                raise ValueError("len(radius) must match len(points)")

    def sdf(self, P):
        from ..kernel.lattice import _round_cone_sdf
        d = np.full(P.shape[:-1], np.inf, dtype=np.float64)
        for i in range(len(self.points) - 1):
            d = np.minimum(d,
                           _round_cone_sdf(P,
                                           self.points[i], self.points[i + 1],
                                           self.radii[i], self.radii[i + 1]))
        return d

    def bbox(self):
        rmax = float(self.radii.max())
        lo = self.points.min(axis=0) - rmax
        hi = self.points.max(axis=0) + rmax
        return BBox3(lo, hi)
