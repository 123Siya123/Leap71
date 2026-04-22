"""Axis-aligned bounding box in millimetre world coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class BBox3:
    vmin: np.ndarray  # shape (3,)
    vmax: np.ndarray  # shape (3,)

    def __post_init__(self) -> None:
        self.vmin = np.asarray(self.vmin, dtype=np.float64).reshape(3)
        self.vmax = np.asarray(self.vmax, dtype=np.float64).reshape(3)
        if np.any(self.vmax < self.vmin):
            raise ValueError(f"BBox3 max < min: {self.vmin} > {self.vmax}")

    @classmethod
    def from_center_size(cls, center, size) -> "BBox3":
        c = np.asarray(center, dtype=np.float64).reshape(3)
        s = np.asarray(size, dtype=np.float64).reshape(3)
        return cls(c - 0.5 * s, c + 0.5 * s)

    @classmethod
    def from_points(cls, pts: np.ndarray) -> "BBox3":
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        return cls(pts.min(axis=0), pts.max(axis=0))

    @property
    def size(self) -> np.ndarray:
        return self.vmax - self.vmin

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.vmin + self.vmax)

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.size))

    def inflate(self, d: float) -> "BBox3":
        d = float(d)
        return BBox3(self.vmin - d, self.vmax + d)

    def union(self, other: "BBox3") -> "BBox3":
        return BBox3(np.minimum(self.vmin, other.vmin),
                     np.maximum(self.vmax, other.vmax))

    def intersect(self, other: "BBox3") -> "BBox3":
        lo = np.maximum(self.vmin, other.vmin)
        hi = np.minimum(self.vmax, other.vmax)
        return BBox3(lo, np.maximum(hi, lo))  # empty bbox if no overlap

    def contains(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p)
        return np.all((p >= self.vmin) & (p <= self.vmax), axis=-1)

    def __repr__(self) -> str:
        return f"BBox3(min={self.vmin.tolist()}, max={self.vmax.tolist()})"
