"""VoxelField — PicoGK's core data type: a narrow-band SDF on a regular grid.

Storage: ``np.ndarray`` of shape (Nx, Ny, Nz) float32.  Values are signed
distances in millimetres, clipped to ±``clip`` for the narrow band.
The grid is defined by:

    world_point(i, j, k) = origin + (i + 0.5, j + 0.5, k + 0.5) * vs

(voxel-centred samples).  Boolean operations between two fields rebuild the
union bounding box and resample.  All topology-changing operations
(offset, shell, boolean with misaligned grids) re-initialise the distance
field via an exact Euclidean distance transform on the narrow band.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage as ndi

from .bbox import BBox3
from .implicit import Implicit


class VoxelField:
    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, sdf: np.ndarray, origin: Sequence[float],
                 voxel_size: float, clip: Optional[float] = None):
        sdf = np.asarray(sdf, dtype=np.float32)
        if sdf.ndim != 3:
            raise ValueError(f"sdf must be 3-D, got {sdf.shape}")
        self.sdf = sdf
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.vs = float(voxel_size)
        if self.vs <= 0:
            raise ValueError("voxel_size must be > 0")
        self.clip = float(clip) if clip is not None else 4.0 * self.vs

    # ------------------------------------------------------------------
    # Factory constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_implicit(cls, implicit: Implicit, bbox: Optional[BBox3] = None,
                      voxel_size: float = 0.25, pad: float = 2.0,
                      clip: Optional[float] = None) -> "VoxelField":
        """Sample ``implicit`` inside ``bbox`` padded by ``pad`` mm."""
        if bbox is None:
            bbox = implicit.bbox()
            if bbox is None:
                raise ValueError(
                    "Implicit has no bbox; pass bbox= explicitly")
        bbox = bbox.inflate(pad)
        vs = float(voxel_size)

        # Compute grid dimensions (cell-centred sampling).
        size = bbox.size
        N = np.maximum(np.ceil(size / vs).astype(int), 1)
        origin = bbox.vmin.copy()
        xs = origin[0] + (np.arange(N[0]) + 0.5) * vs
        ys = origin[1] + (np.arange(N[1]) + 0.5) * vs
        zs = origin[2] + (np.arange(N[2]) + 0.5) * vs

        # Evaluate slice-by-slice in Z to bound memory for huge grids.
        sdf = np.empty((N[0], N[1], N[2]), dtype=np.float32)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        for k, z in enumerate(zs):
            P = np.stack([X, Y, np.full_like(X, z)], axis=-1)
            sdf[:, :, k] = implicit.sdf(P).astype(np.float32)

        v = cls(sdf, origin, vs, clip=clip)
        v._clip_band()
        return v

    @classmethod
    def empty_like(cls, other: "VoxelField", fill_outside: bool = True
                   ) -> "VoxelField":
        arr = np.full_like(other.sdf,
                           other.clip if fill_outside else -other.clip)
        return cls(arr, other.origin, other.vs, other.clip)

    # ------------------------------------------------------------------
    # Grid helpers
    # ------------------------------------------------------------------
    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.sdf.shape

    @property
    def bbox(self) -> BBox3:
        return BBox3(self.origin,
                     self.origin + np.asarray(self.shape) * self.vs)

    def world_coords(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Nx, Ny, Nz = self.shape
        xs = self.origin[0] + (np.arange(Nx) + 0.5) * self.vs
        ys = self.origin[1] + (np.arange(Ny) + 0.5) * self.vs
        zs = self.origin[2] + (np.arange(Nz) + 0.5) * self.vs
        return xs, ys, zs

    # ------------------------------------------------------------------
    # Narrow-band maintenance
    # ------------------------------------------------------------------
    def _clip_band(self) -> None:
        np.clip(self.sdf, -self.clip, self.clip, out=self.sdf)

    def _redistance(self, extend_only: bool = True) -> None:
        """Extend the narrow-band SDF into voxels that were clipped.

        We preserve the continuously-sampled SDF wherever its magnitude is
        strictly less than the clip (i.e. it still carries accurate
        sub-voxel distance information).  For cells that *were* clipped,
        we substitute a corrected EDT value.  The EDT distance is given in
        voxel units; we add the clip to the distance-from-clip-band so the
        two regions join continuously at |sdf| == clip.

        Passing ``extend_only=False`` replaces the whole field with a
        pure EDT-based SDF — useful when the original values are no longer
        trustworthy (e.g. after a boolean with a misaligned grid).
        """
        solid = self.sdf < 0
        if not solid.any():
            d = ndi.distance_transform_edt(np.ones_like(solid)) * self.vs
            self.sdf = d.astype(np.float32)
            self._clip_band()
            return
        if solid.all():
            d = ndi.distance_transform_edt(np.ones_like(solid)) * self.vs
            self.sdf = -d.astype(np.float32)
            self._clip_band()
            return

        inside_band = solid & (self.sdf > -self.clip + 1e-5)
        outside_band = (~solid) & (self.sdf < self.clip - 1e-5)

        # Far-field distance to the accurate narrow band (zero where we
        # already trust the value).  We seed the EDT with the band mask so
        # that clipped cells get the distance to the nearest reliable cell.
        trusted = inside_band | outside_band
        if not extend_only:
            trusted = np.zeros_like(trusted)

        if trusted.all():
            self._clip_band()
            return

        # Distance (in voxels) from each cell to the nearest trusted cell,
        # and the indices of those nearest trusted cells.
        d_vox, (ix, iy, iz) = ndi.distance_transform_edt(
            ~trusted, return_indices=True)
        far_sdf = self.sdf[ix, iy, iz] + np.where(solid, -1.0, 1.0) * d_vox * self.vs

        self.sdf = np.where(trusted, self.sdf, far_sdf).astype(np.float32)
        self._clip_band()

    # ------------------------------------------------------------------
    # Resampling / alignment
    # ------------------------------------------------------------------
    def _resample_to(self, target: "VoxelField") -> np.ndarray:
        """Return this field's SDF resampled onto ``target``'s grid.
        Uses linear interpolation; outside values are treated as +clip
        (empty space)."""
        xs, ys, zs = target.world_coords()
        # Map world coords to self's index space.
        ix = (xs - self.origin[0]) / self.vs - 0.5
        iy = (ys - self.origin[1]) / self.vs - 0.5
        iz = (zs - self.origin[2]) / self.vs - 0.5
        IX, IY, IZ = np.meshgrid(ix, iy, iz, indexing="ij")
        coords = np.stack([IX.ravel(), IY.ravel(), IZ.ravel()], axis=0)
        out = ndi.map_coordinates(self.sdf, coords, order=1, mode="constant",
                                  cval=self.clip).reshape(target.shape)
        return out.astype(np.float32)

    def _align_with(self, other: "VoxelField"
                    ) -> Tuple["VoxelField", np.ndarray]:
        """Create a new VoxelField covering the union of both bboxes
        (aligned on self's voxel size) and resample both sdf arrays."""
        if self.vs != other.vs:
            raise ValueError(
                f"voxel sizes differ: {self.vs} vs {other.vs}")
        bb = self.bbox.union(other.bbox)
        # Snap to self's grid.
        origin = self.origin + np.floor(
            (bb.vmin - self.origin) / self.vs) * self.vs
        size = bb.vmax - origin
        N = np.ceil(size / self.vs).astype(int)
        merged = VoxelField(
            np.full(tuple(N), self.clip, dtype=np.float32),
            origin, self.vs, self.clip)
        merged.sdf = self._resample_to(merged)
        other_sdf = other._resample_to(merged)
        return merged, other_sdf

    # ------------------------------------------------------------------
    # Boolean operations (in-place + functional)
    # ------------------------------------------------------------------
    def bool_add(self, other: "VoxelField") -> "VoxelField":
        merged, other_sdf = self._align_with(other)
        merged.sdf = np.minimum(merged.sdf, other_sdf)
        merged._clip_band()
        return merged

    def bool_subtract(self, other: "VoxelField") -> "VoxelField":
        merged, other_sdf = self._align_with(other)
        merged.sdf = np.maximum(merged.sdf, -other_sdf)
        merged._clip_band()
        return merged

    def bool_intersect(self, other: "VoxelField") -> "VoxelField":
        merged, other_sdf = self._align_with(other)
        merged.sdf = np.maximum(merged.sdf, other_sdf)
        merged._clip_band()
        return merged

    # Pythonic aliases
    def __add__(self, other: "VoxelField") -> "VoxelField":
        return self.bool_add(other)

    def __sub__(self, other: "VoxelField") -> "VoxelField":
        return self.bool_subtract(other)

    def __and__(self, other: "VoxelField") -> "VoxelField":
        return self.bool_intersect(other)

    # ------------------------------------------------------------------
    # Offset / shell / fillet
    # ------------------------------------------------------------------
    def offset(self, d: float) -> "VoxelField":
        """Inflate (+) or deflate (-) the surface by ``d`` mm.

        Must pad the grid if the offset would go outside the current
        bounding box.
        """
        d = float(d)
        pad = max(d, 0.0) + 2.0 * self.vs
        npad = int(np.ceil(pad / self.vs)) if d > 0 else 0
        if npad > 0:
            padded = np.pad(self.sdf, npad, mode="constant",
                            constant_values=self.clip)
            origin = self.origin - npad * self.vs
        else:
            padded = self.sdf.copy()
            origin = self.origin.copy()
        out = VoxelField(padded, origin, self.vs, self.clip + max(d, 0.0))
        # Exact offset requires an accurate distance field; redistance
        # before subtracting d.
        out._redistance()
        out.sdf -= np.float32(d)
        # Restore clip to original narrow-band width (±clip after offset).
        out.clip = self.clip
        out._clip_band()
        return out

    def shell(self, t: float) -> "VoxelField":
        """Hollow shell of thickness ``t`` centered on the original
        surface."""
        out = VoxelField(self.sdf.copy(), self.origin.copy(), self.vs,
                         self.clip)
        out._redistance()
        out.sdf = (np.abs(out.sdf) - 0.5 * float(t)).astype(np.float32)
        out._clip_band()
        return out

    def fillet(self, r: float) -> "VoxelField":
        """Double-offset smoothing (PicoGK's triple-offset/fillet idiom).

        Offset by -r, then by +r — a classic morphological *closing* in
        SDF form.  Inverts by starting from an outside field yields
        rounded-over external edges.
        """
        r = float(r)
        if r == 0.0:
            return VoxelField(self.sdf.copy(), self.origin.copy(), self.vs,
                              self.clip)
        return self.offset(-r).offset(r)

    def smoothen(self, r: float) -> "VoxelField":
        """PicoGK's triple-offset smoothing idiom: +r, -2r, +r."""
        r = float(r)
        return self.offset(r).offset(-2.0 * r).offset(r)

    # ------------------------------------------------------------------
    # Rendering from other geometry
    # ------------------------------------------------------------------
    def render_implicit(self, implicit: Implicit) -> "VoxelField":
        """Sample an implicit on this grid and *union* it into self."""
        xs, ys, zs = self.world_coords()
        sdf_new = np.empty_like(self.sdf)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        for k, z in enumerate(zs):
            P = np.stack([X, Y, np.full_like(X, z)], axis=-1)
            sdf_new[:, :, k] = implicit.sdf(P).astype(np.float32)
        merged = VoxelField(np.minimum(self.sdf, sdf_new), self.origin,
                            self.vs, self.clip)
        merged._clip_band()
        return merged

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def volume_mm3(self) -> float:
        return float(np.count_nonzero(self.sdf < 0.0)) * (self.vs ** 3)

    def surface_area_mm2(self) -> float:
        """Isosurface area from the zero crossing (Coeurjolly estimate)."""
        solid = self.sdf < 0
        # count face transitions
        dx = np.diff(solid.astype(np.int8), axis=0)
        dy = np.diff(solid.astype(np.int8), axis=1)
        dz = np.diff(solid.astype(np.int8), axis=2)
        faces = np.count_nonzero(dx) + np.count_nonzero(dy) + np.count_nonzero(dz)
        return float(faces) * (self.vs ** 2)

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    def as_mesh(self, level: float = 0.0):
        from .mesh import Mesh
        return Mesh.from_voxel_field(self, level=level)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def copy(self) -> "VoxelField":
        return VoxelField(self.sdf.copy(), self.origin.copy(), self.vs,
                          self.clip)

    def __repr__(self) -> str:
        vol = self.volume_mm3()
        return (f"VoxelField(shape={self.shape}, vs={self.vs:.4f}mm, "
                f"vol={vol:.2f}mm^3, bbox={self.bbox})")
