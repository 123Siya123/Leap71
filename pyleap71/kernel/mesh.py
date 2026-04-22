"""Mesh — triangle soup produced by marching cubes on a VoxelField.

Uses ``skimage.measure.marching_cubes`` (Lorensen & Cline) for robustness
and speed.  Stores vertices and faces as numpy arrays; provides light
wrappers for transformation, merging, and STL export via trimesh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from skimage import measure


@dataclass
class Mesh:
    vertices: np.ndarray          # (N, 3) float32
    faces: np.ndarray             # (M, 3) int32
    normals: Optional[np.ndarray] = None  # (N, 3) float32

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32)
        if self.normals is not None:
            self.normals = np.ascontiguousarray(self.normals, dtype=np.float32)

    # ------------------------------------------------------------------
    @classmethod
    def from_voxel_field(cls, vf, level: float = 0.0) -> "Mesh":
        """Marching cubes on the zero iso-surface of the voxel SDF."""
        arr = vf.sdf
        # marching_cubes needs at least one sample on each side of the
        # level; verify and bail early with an empty mesh otherwise.
        if arr.min() > level or arr.max() < level:
            return cls(np.zeros((0, 3), dtype=np.float32),
                       np.zeros((0, 3), dtype=np.int32))
        verts, faces, normals, _ = measure.marching_cubes(
            arr, level=level, spacing=(vf.vs, vf.vs, vf.vs),
            allow_degenerate=False)
        verts = verts + vf.origin.astype(np.float32) + 0.5 * vf.vs
        return cls(verts.astype(np.float32), faces.astype(np.int32),
                   normals.astype(np.float32))

    # ------------------------------------------------------------------
    @property
    def n_triangles(self) -> int:
        return int(self.faces.shape[0])

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    def bbox(self):
        from .bbox import BBox3
        if self.n_vertices == 0:
            return BBox3([0, 0, 0], [0, 0, 0])
        return BBox3(self.vertices.min(axis=0), self.vertices.max(axis=0))

    def volume_mm3(self) -> float:
        """Signed volume via the divergence theorem (sum of 1/6 (v0·(v1×v2)))."""
        if self.n_triangles == 0:
            return 0.0
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return float(np.abs(np.sum(np.einsum(
            "ij,ij->i", v0, np.cross(v1, v2)))) / 6.0)

    def surface_area_mm2(self) -> float:
        if self.n_triangles == 0:
            return 0.0
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return float(0.5 * np.linalg.norm(
            np.cross(v1 - v0, v2 - v0), axis=1).sum())

    # ------------------------------------------------------------------
    def merge(self, other: "Mesh") -> "Mesh":
        verts = np.vstack([self.vertices, other.vertices])
        faces = np.vstack([self.faces, other.faces + self.n_vertices])
        return Mesh(verts, faces)

    def transformed(self, translation=(0, 0, 0), R=None) -> "Mesh":
        v = self.vertices
        if R is not None:
            v = v @ np.asarray(R, dtype=np.float32).T
        v = v + np.asarray(translation, dtype=np.float32)
        return Mesh(v, self.faces.copy())

    def __repr__(self) -> str:
        return (f"Mesh(V={self.n_vertices}, F={self.n_triangles}, "
                f"vol={self.volume_mm3():.2f}mm^3)")
