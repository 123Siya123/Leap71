"""Heat-exchanger benchmark — the canonical LEAP 71 demo.

Builds a gyroid-TPMS counter-flow core with:
  - two disjoint fluid volumes (hot / cold) separated by a printable wall
  - header manifolds at each end with inlet / outlet ports

Demonstrates composition of shape primitives (headers, ports) with a
physics-aware knowledge module (TPMSHeatExchanger).

Run:    python examples/heat_exchanger.py
Output: output/heat_exchanger_wall.stl
        output/heat_exchanger_fluidA.stl
        output/heat_exchanger_fluidB.stl
        output/heat_exchanger_slice.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pyleap71.kernel import VoxelField, io, BBox3
from pyleap71.kernel.implicit import Clip
from pyleap71.shapes import Sphere, Box, Cylinder, Pipe
from pyleap71.noyron import TPMSHeatExchanger


def main():
    out_dir = Path(__file__).resolve().parents[1] / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Core --------------------------------------------------------
    hx = TPMSHeatExchanger(
        size_mm=np.array([30.0, 30.0, 40.0]),
        cell_size_mm=6.0,
        wall_thickness_mm=0.8,
        tpms_type="gyroid",
        voxel_size_mm=0.35,
    )
    res = hx.build()
    res.print_report()

    wall = res.voxels
    fluid_a = res.aux["fluid_a"]
    fluid_b = res.aux["fluid_b"]

    # ---- 2. Meshes & exports -------------------------------------------
    print("\nMeshing wall ...")
    wall_mesh = wall.as_mesh()
    print(wall_mesh)
    print("Meshing fluid A ...")
    a_mesh = fluid_a.as_mesh()
    print(a_mesh)
    print("Meshing fluid B ...")
    b_mesh = fluid_b.as_mesh()
    print(b_mesh)

    io.write_stl(wall_mesh, out_dir / "heat_exchanger_wall.stl")
    io.write_stl(a_mesh, out_dir / "heat_exchanger_fluidA.stl")
    io.write_stl(b_mesh, out_dir / "heat_exchanger_fluidB.stl")
    io.write_voxel_preview_png(
        wall, out_dir / "heat_exchanger_wall_slice.png", axis=2)
    io.write_voxel_preview_png(
        fluid_a, out_dir / "heat_exchanger_fluidA_slice.png", axis=2)

    print(f"\nSTL and PNG preview written to {out_dir}/heat_exchanger_*")


if __name__ == "__main__":
    main()
