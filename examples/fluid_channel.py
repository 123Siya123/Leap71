"""Fluid-channel knowledge-module benchmark.

Routes a pipe through an S-bend under physics constraints: target flow
rate, target velocity, wall thickness, fluid properties.  The module
derives the inner diameter, predicts pressure drop via Darcy-Weisbach,
warns on tight bends, and emits the solid wall as STL.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pyleap71.kernel import io
from pyleap71.noyron import FluidChannel


def main():
    out_dir = Path(__file__).resolve().parents[1] / "output"

    waypoints = np.array([
        [0.0,  0.0, 0.0],
        [0.0, 30.0, 0.0],
        [20.0, 40.0, 0.0],
        [40.0, 40.0, 20.0],
        [40.0,  0.0, 40.0],
    ])

    ch = FluidChannel(
        waypoints=waypoints,
        flow_rate_m3s=2e-4,            # 12 L/min
        target_velocity_ms=2.5,
        wall_thickness_mm=1.2,
        voxel_size_mm=0.4,
    )
    res = ch.build()
    res.print_report()

    mesh = res.voxels.as_mesh()
    print(mesh)
    io.write_stl(mesh, out_dir / "fluid_channel.stl")
    io.write_voxel_preview_png(res.voxels, out_dir / "fluid_channel_slice.png")


if __name__ == "__main__":
    main()
