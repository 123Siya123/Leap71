"""Implicit signed-distance-field interface and compositional operators.

Convention: SDF < 0 inside the solid, SDF = 0 on the surface, SDF > 0 outside.
Values are in millimetres (Euclidean distance, to a good approximation — some
composed fields return a Lipschitz-bounded *proxy* of distance rather than
the true Euclidean distance, which is fine for iso-surfacing).
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional
import numpy as np

from .bbox import BBox3


def _as_points(P) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    if P.shape[-1] != 3:
        raise ValueError(f"expected last dim = 3, got shape {P.shape}")
    return P


class Implicit:
    """Abstract procedural SDF.

    Subclasses override :meth:`sdf`.  Composition operators return new
    Implicit instances, they never allocate voxel grids.
    """

    # ---- core API --------------------------------------------------------
    def sdf(self, P: np.ndarray) -> np.ndarray:  # (...,3) -> (...,)
        raise NotImplementedError

    def bbox(self) -> Optional[BBox3]:
        """Optional axis-aligned bounds.  Return None if the shape is
        unbounded (e.g. a TPMS field)."""
        return None

    # ---- convenience -----------------------------------------------------
    def __call__(self, P: np.ndarray) -> np.ndarray:
        return self.sdf(_as_points(P))

    def inside(self, P: np.ndarray) -> np.ndarray:
        return self.sdf(_as_points(P)) <= 0.0

    # ---- operator overloads that mirror PicoGK's +, -, & -----------------
    def __add__(self, other: "Implicit") -> "Implicit":   # union
        return Union(self, other)

    def __sub__(self, other: "Implicit") -> "Implicit":   # difference
        return Difference(self, other)

    def __and__(self, other: "Implicit") -> "Implicit":   # intersection
        return Intersection(self, other)

    def __invert__(self) -> "Implicit":                   # negation (inside/outside swap)
        return Negate(self)


# ---------------------------------------------------------------------------
# Composition operators
# ---------------------------------------------------------------------------

class Union(Implicit):
    """Boolean union: SDF = min(a, b)."""

    def __init__(self, *children: Implicit):
        if not children:
            raise ValueError("Union needs at least one child")
        self.children = list(children)

    def sdf(self, P):
        d = self.children[0].sdf(P)
        for c in self.children[1:]:
            d = np.minimum(d, c.sdf(P))
        return d

    def bbox(self):
        bs = [c.bbox() for c in self.children]
        if any(b is None for b in bs):
            return None
        out = bs[0]
        for b in bs[1:]:
            out = out.union(b)
        return out


class Intersection(Implicit):
    """Boolean intersection: SDF = max(a, b)."""

    def __init__(self, *children: Implicit):
        if not children:
            raise ValueError("Intersection needs at least one child")
        self.children = list(children)

    def sdf(self, P):
        d = self.children[0].sdf(P)
        for c in self.children[1:]:
            d = np.maximum(d, c.sdf(P))
        return d

    def bbox(self):
        bs = [c.bbox() for c in self.children if c.bbox() is not None]
        if not bs:
            return None
        out = bs[0]
        for b in bs[1:]:
            out = out.intersect(b)
        return out


class Difference(Implicit):
    """Boolean difference: SDF = max(a, -b)."""

    def __init__(self, a: Implicit, b: Implicit):
        self.a, self.b = a, b

    def sdf(self, P):
        return np.maximum(self.a.sdf(P), -self.b.sdf(P))

    def bbox(self):
        return self.a.bbox()


class Negate(Implicit):
    """Swap inside/outside.  Inflates the bbox since negation is unbounded."""

    def __init__(self, a: Implicit):
        self.a = a

    def sdf(self, P):
        return -self.a.sdf(P)

    def bbox(self):
        return None


class SmoothUnion(Implicit):
    """Polynomial smooth-min union (Iñigo Quilez).

    k is the blending radius in mm; as k → 0 this reduces to hard union.
    Produces a physically meaningful fillet at the blend region.
    """

    def __init__(self, a: Implicit, b: Implicit, k: float = 1.0):
        self.a, self.b, self.k = a, b, float(k)

    def sdf(self, P):
        da = self.a.sdf(P)
        db = self.b.sdf(P)
        k = self.k
        if k <= 0.0:
            return np.minimum(da, db)
        # Quilez polynomial smooth-min (C1-continuous)
        h = np.clip(0.5 + 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h - k * h * (1.0 - h)

    def bbox(self):
        ba, bb = self.a.bbox(), self.b.bbox()
        if ba is None or bb is None:
            return None
        return ba.union(bb).inflate(self.k)


class Offset(Implicit):
    """Uniform inflation (positive d) / deflation (negative d) by d mm."""

    def __init__(self, a: Implicit, d: float):
        self.a, self.d = a, float(d)

    def sdf(self, P):
        return self.a.sdf(P) - self.d

    def bbox(self):
        b = self.a.bbox()
        return None if b is None else b.inflate(abs(self.d))


class Shell(Implicit):
    """Hollow shell of thickness t centered on the original surface."""

    def __init__(self, a: Implicit, t: float):
        self.a, self.t = a, float(t)

    def sdf(self, P):
        return np.abs(self.a.sdf(P)) - 0.5 * self.t

    def bbox(self):
        b = self.a.bbox()
        return None if b is None else b.inflate(0.5 * self.t)


class Transformed(Implicit):
    """Apply a rigid (or uniform-scaled) transform to the child.

    Stores the *inverse* transform for the SDF evaluation.
    """

    def __init__(self, a: Implicit, translation=(0, 0, 0), rotation=None,
                 scale: float = 1.0):
        self.a = a
        self.translation = np.asarray(translation, dtype=np.float64).reshape(3)
        self.scale = float(scale)
        if rotation is None:
            self.R = np.eye(3)
        else:
            R = np.asarray(rotation, dtype=np.float64)
            if R.shape == (3,):
                self.R = _axis_angle_matrix(R, np.linalg.norm(R))
            elif R.shape == (3, 3):
                self.R = R
            else:
                raise ValueError("rotation must be (3,) axis-angle or 3x3 matrix")
        self.Rinv = self.R.T
        self.sinv = 1.0 / self.scale

    def sdf(self, P):
        q = (P - self.translation) @ self.Rinv.T
        q *= self.sinv
        return self.a.sdf(q) * self.scale

    def bbox(self):
        b = self.a.bbox()
        if b is None:
            return None
        corners = np.array([[b.vmin[0], b.vmin[1], b.vmin[2]],
                            [b.vmax[0], b.vmin[1], b.vmin[2]],
                            [b.vmin[0], b.vmax[1], b.vmin[2]],
                            [b.vmax[0], b.vmax[1], b.vmin[2]],
                            [b.vmin[0], b.vmin[1], b.vmax[2]],
                            [b.vmax[0], b.vmin[1], b.vmax[2]],
                            [b.vmin[0], b.vmax[1], b.vmax[2]],
                            [b.vmax[0], b.vmax[1], b.vmax[2]]])
        world = corners * self.scale @ self.R.T + self.translation
        return BBox3.from_points(world)


class Clip(Implicit):
    """Clip an (often unbounded) implicit to a bounding box.

    Used to turn a TPMS into a finite, boundable solid.
    """

    def __init__(self, a: Implicit, bbox: BBox3):
        self.a = a
        self._bbox = bbox
        half = 0.5 * bbox.size
        self.center = bbox.center
        self.half = half

    def sdf(self, P):
        # SDF of an AABB
        q = np.abs(P - self.center) - self.half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        box_sdf = outside + inside
        return np.maximum(self.a.sdf(P), box_sdf)

    def bbox(self):
        return self._bbox


class Lambda(Implicit):
    """Wrap any Python callable f(P)->sdf as an Implicit."""

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray],
                 bbox: Optional[BBox3] = None):
        self._fn = fn
        self._bbox = bbox

    def sdf(self, P):
        return self._fn(P)

    def bbox(self):
        return self._bbox


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues formula."""
    if angle == 0.0:
        return np.eye(3)
    a = axis / (angle if angle > 0 else 1.0)
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    x, y, z = a
    return np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])
