"""Kernel smoke tests — run directly with python, no pytest required."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pyleap71.kernel.bbox import BBox3
from pyleap71.kernel.implicit import (
    Implicit, Union, Intersection, Difference, Offset, Shell, SmoothUnion,
    Clip,
)
from pyleap71.kernel.voxels import VoxelField
from pyleap71.kernel.lattice import Lattice
from pyleap71.kernel.mesh import Mesh


class Sphere(Implicit):
    def __init__(self, c, r):
        self.c = np.asarray(c, float); self.r = float(r)
    def sdf(self, P):
        return np.linalg.norm(P - self.c, axis=-1) - self.r
    def bbox(self):
        return BBox3(self.c - self.r, self.c + self.r)


class Box(Implicit):
    def __init__(self, center, size, radius=0.0):
        self.c = np.asarray(center, float); self.s = np.asarray(size, float)
        self.r = float(radius)
    def sdf(self, P):
        q = np.abs(P - self.c) - 0.5 * self.s + self.r
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside - self.r
    def bbox(self):
        return BBox3(self.c - 0.5 * self.s, self.c + 0.5 * self.s)


def test_sphere_sdf():
    s = Sphere([0, 0, 0], 5.0)
    pts = np.array([[0, 0, 0], [5, 0, 0], [10, 0, 0]])
    d = s.sdf(pts)
    assert np.allclose(d, [-5, 0, 5]), d
    print("  sphere sdf OK:", d)


def test_boolean_ops():
    a = Sphere([-2, 0, 0], 3)
    b = Sphere([2, 0, 0], 3)
    u = Union(a, b)
    inter = Intersection(a, b)
    diff = Difference(a, b)
    pts = np.array([[0, 0, 0], [-5, 0, 0], [5, 0, 0], [100, 0, 0]])
    du = u.sdf(pts); di = inter.sdf(pts); dd = diff.sdf(pts)
    # At origin both spheres have sdf = -1, so union=-1, inter=-1, diff=1
    assert du[0] < 0 and di[0] < 0 and dd[0] > 0, (du, di, dd)
    # At far point union ~97, intersection ~103, diff ~97
    assert du[3] > 90 and di[3] > 90
    print("  boolean ops OK")


def test_voxel_field_from_sphere():
    s = Sphere([0, 0, 0], 5)
    vf = VoxelField.from_implicit(s, voxel_size=0.5, pad=1.0)
    vol = vf.volume_mm3()
    analytic = (4.0 / 3.0) * np.pi * 5 ** 3
    err = abs(vol - analytic) / analytic
    print(f"  voxel vol = {vol:.2f} mm^3 (analytic {analytic:.2f}), err={err:.3%}")
    assert err < 0.05, err


def test_boolean_voxel_ops():
    a = VoxelField.from_implicit(Sphere([-2, 0, 0], 3), voxel_size=0.3, pad=1)
    b = VoxelField.from_implicit(Sphere([2, 0, 0], 3), voxel_size=0.3, pad=1)
    u = a + b
    i = a & b
    d = a - b
    va, vb, vu, vi, vd = (x.volume_mm3() for x in (a, b, u, i, d))
    print(f"  |A|={va:.1f} |B|={vb:.1f} |A∪B|={vu:.1f} |A∩B|={vi:.1f} "
          f"|A\\B|={vd:.1f}")
    # Basic sanity: |A∪B| = |A| + |B| - |A∩B|
    assert abs(vu - (va + vb - vi)) / vu < 0.05


def test_offset_shell():
    s = Sphere([0, 0, 0], 5)
    vf = VoxelField.from_implicit(s, voxel_size=0.5, pad=4)
    inflated = vf.offset(1.0)
    vol_inflated = inflated.volume_mm3()
    analytic = (4.0 / 3.0) * np.pi * 6 ** 3
    err = abs(vol_inflated - analytic) / analytic
    print(f"  offset(+1) vol={vol_inflated:.2f} (expected {analytic:.2f}) "
          f"err={err:.3%}")
    assert err < 0.05

    shelled = vf.shell(1.0)
    expected = (4.0 / 3.0) * np.pi * (5.5 ** 3 - 4.5 ** 3)
    vol_s = shelled.volume_mm3()
    err_s = abs(vol_s - expected) / expected
    print(f"  shell(1) vol={vol_s:.2f} (expected {expected:.2f}) err={err_s:.3%}")
    assert err_s < 0.10


def test_marching_cubes():
    s = Sphere([0, 0, 0], 5)
    vf = VoxelField.from_implicit(s, voxel_size=0.3, pad=1)
    m = Mesh.from_voxel_field(vf)
    print(f"  sphere mesh: V={m.n_vertices} F={m.n_triangles} "
          f"vol={m.volume_mm3():.2f}")
    analytic_area = 4 * np.pi * 5 ** 2
    print(f"  mesh area={m.surface_area_mm2():.2f} (analytic {analytic_area:.2f})")
    assert m.n_triangles > 0
    assert abs(m.surface_area_mm2() - analytic_area) / analytic_area < 0.05


def test_lattice_beam():
    lat = Lattice()
    lat.add_sphere([0, 0, 0], 2)
    lat.add_sphere([10, 0, 0], 2)
    lat.add_beam([0, 0, 0], [10, 0, 0], 1.0)
    vf = lat.to_voxels(voxel_size=0.3)
    print(f"  lattice: {vf}")
    assert vf.volume_mm3() > 0


if __name__ == "__main__":
    tests = [
        ("sphere sdf", test_sphere_sdf),
        ("boolean ops (implicit)", test_boolean_ops),
        ("voxelise sphere", test_voxel_field_from_sphere),
        ("boolean ops (voxel)", test_boolean_voxel_ops),
        ("offset + shell", test_offset_shell),
        ("marching cubes", test_marching_cubes),
        ("lattice + beam", test_lattice_beam),
    ]
    for name, fn in tests:
        print(f"[{name}]")
        fn()
        print("  PASS\n")
    print("ALL KERNEL TESTS PASSED")
