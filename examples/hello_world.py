"""Hello-world: the canonical LEAP 71 demo — a sphere minus a box (with
rounded corners), voxelised, meshed, and exported.

Run:    python examples/hello_world.py
Output: output/hello_world.stl + .png preview
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pyleap71.shapes import Sphere, Box
from pyleap71.kernel import VoxelField, io


def main():
    sphere = Sphere(center=(0, 0, 0), radius=20.0)
    hole = Box(center=(0, 0, 0), size=(10, 10, 50), corner_radius=1.0)
    shape = sphere - hole                 # CSG difference on Implicits

    print("Voxelising ...")
    vf = VoxelField.from_implicit(shape, voxel_size=0.4, pad=2.0)
    print(vf)

    print("Smoothing edges with a 0.8 mm fillet ...")
    vf = vf.fillet(0.8)

    print("Meshing via marching cubes ...")
    mesh = vf.as_mesh()
    print(mesh)

    out = Path(__file__).resolve().parents[1] / "output"
    stl_path = io.write_stl(mesh, out / "hello_world.stl")
    png_path = io.write_voxel_preview_png(vf, out / "hello_world_slice.png")
    print(f"STL:  {stl_path}")
    print(f"PNG:  {png_path}")


if __name__ == "__main__":
    main()
