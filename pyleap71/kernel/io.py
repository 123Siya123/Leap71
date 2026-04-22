"""I/O: STL (via trimesh) and OpenVDB (via pyopenvdb if available).

When pyopenvdb is not installed we fall back to writing a portable ``.npz``
sidecar that preserves the voxel grid and metadata — this keeps the API
stable for downstream tools while still emitting usable data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import warnings
import numpy as np

import trimesh

from .voxels import VoxelField
from .mesh import Mesh


def write_stl(mesh: Mesh, path: str) -> str:
    """Write a binary STL file.  Returns the absolute path written."""
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    if mesh.n_triangles == 0:
        raise ValueError("Cannot write empty mesh to STL")
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces,
                         process=False)
    tm.export(p.as_posix(), file_type="stl")
    return p.as_posix()


def write_obj(mesh: Mesh, path: str) -> str:
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    if mesh.n_triangles == 0:
        raise ValueError("Cannot write empty mesh to OBJ")
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces,
                         process=False)
    tm.export(p.as_posix(), file_type="obj")
    return p.as_posix()


def write_vdb(voxels: VoxelField, path: str,
              grid_name: str = "sdf") -> str:
    """Write an OpenVDB .vdb file if pyopenvdb is available.

    Falls back to a numpy .npz (with matching filename stem) and a warning
    if OpenVDB cannot be imported — this is the sensible behaviour for
    users who don't have VDB installed, and keeps the pipeline working.
    """
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    try:
        import pyopenvdb as vdb  # type: ignore
    except ImportError:
        warnings.warn(
            "pyopenvdb not installed — falling back to .npz sidecar.  "
            "Install openvdb's Python bindings for native VDB output.",
            RuntimeWarning, stacklevel=2)
        npz = p.with_suffix(".npz")
        np.savez_compressed(
            npz,
            sdf=voxels.sdf,
            origin=voxels.origin,
            voxel_size=np.asarray([voxels.vs]),
            clip=np.asarray([voxels.clip]),
            grid_name=np.asarray([grid_name]),
        )
        return npz.as_posix()

    grid = vdb.FloatGrid()
    grid.name = grid_name
    grid.gridClass = vdb.GridClass.LEVEL_SET
    # Background = +clip (empty space).
    grid.background = float(voxels.clip)
    # Copy the dense array.
    grid.copyFromArray(voxels.sdf.astype(np.float32))
    # Transform: world = linear * index + origin
    xform = vdb.createLinearTransform(voxelSize=float(voxels.vs))
    grid.transform = xform
    # Shift origin.  OpenVDB stores an affine, so we add translation.
    xform.postTranslate(tuple(voxels.origin.tolist()))
    vdb.write(p.as_posix(), grids=[grid])
    return p.as_posix()


def write_voxel_preview_png(voxels: VoxelField, path: str,
                            axis: int = 2, level: Optional[int] = None) -> str:
    """Dump a grayscale slice through the SDF for quick QA.

    Saves a single PNG showing the middle-z slice by default.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if level is None:
        level = voxels.shape[axis] // 2
    if axis == 0:
        img = voxels.sdf[level, :, :]
    elif axis == 1:
        img = voxels.sdf[:, level, :]
    else:
        img = voxels.sdf[:, :, level]
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(img.T, origin="lower", cmap="RdBu_r",
               vmin=-voxels.clip, vmax=voxels.clip)
    plt.colorbar(label="SDF (mm)")
    plt.title(Path(path).stem)
    plt.tight_layout()
    plt.savefig(p.as_posix(), dpi=120)
    plt.close()
    return p.as_posix()
