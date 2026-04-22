"""Topology-optimised bracket benchmark.

Two fixed supports on the back wall, a load attachment at the front —
the Noyron ``StructuralBracket`` module lays material along the load
paths and thresholds to the target volume fraction.

Run:    python examples/optimized_bracket.py
Output: output/bracket.stl + slice PNG
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pyleap71.kernel import io
from pyleap71.noyron import StructuralBracket


def main():
    out_dir = Path(__file__).resolve().parents[1] / "output"

    bracket = StructuralBracket(
        supports=np.array([[-30.0, 0.0, -25.0],
                           [30.0,  0.0, -25.0]]),
        load_point=np.array([0.0, 40.0, 25.0]),
        envelope_mm=np.array([90.0, 90.0, 70.0]),
        envelope_center=np.array([0.0, 20.0, 0.0]),
        strut_sigma_mm=6.0,
        volume_fraction=0.18,
        load_combination="or",
        support_boss_radius_mm=6.0,
        load_boss_radius_mm=5.0,
        voxel_size_mm=0.6,
    )
    res = bracket.build()
    res.print_report()

    print("Smoothing with 1.0 mm fillet ...")
    vf = res.voxels.fillet(1.0)

    print("Meshing ...")
    mesh = vf.as_mesh()
    print(mesh)

    io.write_stl(mesh, out_dir / "bracket.stl")
    io.write_voxel_preview_png(vf, out_dir / "bracket_slice.png", axis=1)
    print("Done.")


if __name__ == "__main__":
    main()
