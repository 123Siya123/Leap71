"""Triply Periodic Minimal Surfaces.

All of these are *implicits* defined by a periodic scalar field ``f(x,y,z)``
and an iso-level.  The field is NOT a Euclidean SDF — it is Lipschitz-
bounded.  To convert to a usable SDF we divide by a Lipschitz constant so
that the zero iso-surface occurs at a realistic distance scale (this keeps
Boolean ops and offsets well-behaved).

The ``TPMSWall`` helper turns a single TPMS into a finite-thickness wall
(bi-continuous material with two fluid domains separated by the minimal
surface) — the canonical construction used by LEAP 71 for heat exchangers.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from ..kernel.bbox import BBox3
from ..kernel.implicit import Implicit


_TWO_PI = 2.0 * np.pi

# Calibration constants used to convert the raw TPMS field value into a
# Euclidean-distance proxy:   sdf_mm ≈ f · L / (2π · K)
# K is chosen so that a requested wall thickness ``t`` reproduces the
# analytic gyroid/Schwarz volume fractions on average.  For the canonical
# three-fold-symmetric surfaces this corresponds roughly to the ensemble
# *average* of |∇f| (≈ √2), not the maximum, which would under-produce
# material elsewhere.
_LIPSCHITZ = {
    "gyroid":   np.sqrt(2.0) * _TWO_PI,
    "schwarzp": np.sqrt(2.0) * _TWO_PI,
    "schwarzd": np.sqrt(2.0) * _TWO_PI,
    "neovius":  5.0 * _TWO_PI,
    "lidinoid": 2.5 * _TWO_PI,
}


class _TPMSBase(Implicit):
    """Base class for TPMS implicits.

    Parameters
    ----------
    cell_size : cell edge length in millimetres.
    iso : iso-level of the raw field; 0 is the minimal surface itself.
    bbox : optional finite bounding box; if None the TPMS is unbounded.
    """

    _name = ""   # subclasses set

    def __init__(self, cell_size: float, iso: float = 0.0,
                 bbox: Optional[BBox3] = None):
        self.L = float(cell_size)
        self.iso = float(iso)
        self._bbox = bbox

    def _field(self, P: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def sdf(self, P):
        L = self.L
        w = _TWO_PI / L
        u = P * w
        val = self._field(u) - self.iso
        return val / _LIPSCHITZ[self._name] * L

    def bbox(self):
        return self._bbox


class Gyroid(_TPMSBase):
    _name = "gyroid"
    def _field(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        return (np.sin(x) * np.cos(y)
                + np.sin(y) * np.cos(z)
                + np.sin(z) * np.cos(x))


class SchwarzP(_TPMSBase):
    _name = "schwarzp"
    def _field(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        return np.cos(x) + np.cos(y) + np.cos(z)


class SchwarzD(_TPMSBase):
    _name = "schwarzd"
    def _field(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        return sx*sy*sz + sx*cy*cz + cx*sy*cz + cx*cy*sz


class Neovius(_TPMSBase):
    _name = "neovius"
    def _field(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        return 3.0 * (np.cos(x) + np.cos(y) + np.cos(z)) \
            + 4.0 * np.cos(x) * np.cos(y) * np.cos(z)


class Lidinoid(_TPMSBase):
    _name = "lidinoid"
    def _field(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        s2x, s2y, s2z = np.sin(2 * x), np.sin(2 * y), np.sin(2 * z)
        c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
        sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
        cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
        return (0.5 * (s2x * cy * sz + s2y * cz * sx + s2z * cx * sy)
                - 0.5 * (c2x * c2y + c2y * c2z + c2z * c2x)
                + 0.15)


class TPMSWall(Implicit):
    """Finite-thickness TPMS wall: shell of half-thickness ``t/2`` around
    the minimal surface.

    SDF = ``|tpms| - t/2``.  The two connected domains on either side of
    the wall become the two fluid channels of a heat exchanger.
    """

    def __init__(self, tpms: _TPMSBase, thickness: float):
        self.tpms = tpms
        self.t = float(thickness)

    def sdf(self, P):
        return np.abs(self.tpms.sdf(P)) - 0.5 * self.t

    def bbox(self):
        return self.tpms.bbox()
