# pyleap71 — Computational Engineering Framework

A reverse-engineered, open re-implementation of the LEAP 71 / PicoGK / Noyron
software stack. Written in pure Python + NumPy / SciPy. The goal is a working
**Logic-to-Hardware compiler**: code that turns engineering intent and physics
constraints into 3D-printable voxel geometry.

## 1. Design Philosophy (reconstructed from PicoGK / Noyron)

LEAP 71 deliberately breaks with the dominant CAD paradigm:

| Traditional CAD (B-Rep / NURBS)     | PicoGK (implicit / voxel)                     |
|-------------------------------------|-----------------------------------------------|
| Surfaces & trimmed patches          | Signed distance fields (SDFs)                 |
| Boolean ops are fragile             | Booleans are min/max on SDFs — never fail     |
| Topology stored explicitly          | Topology implicit in the scalar field         |
| Fillets/shells are special cases    | Fillets/shells are plain offset arithmetic    |
| Human-driven modelling              | Code-driven generation ("Computational Eng.") |

The Noyron "Large Computational Engineering Model" is *not* a neural network:
it is a hierarchy of **deterministic knowledge modules** that encode physics,
manufacturing constraints and design principles and emit voxel geometry.

## 2. Three-Tier Stack

```
┌───────────────────────────────────────────────────────────────┐
│  Tier 3 — Noyron  (knowledge modules, CEMs)                    │
│     FluidChannel, HeatExchanger, StructuralBracket, ...        │
│     Physics constraints → composition of ShapeKernel shapes    │
├───────────────────────────────────────────────────────────────┤
│  Tier 2 — ShapeKernel  (base shapes, TPMS, lattices, frames)   │
│     Sphere, Box, Pipe, Gyroid, SchwarzP, BeamLattice, ...      │
│     Each emits an Implicit or a Lattice                        │
├───────────────────────────────────────────────────────────────┤
│  Tier 1 — Kernel (PicoGK-equivalent)                           │
│     Implicit, VoxelField, Lattice, Mesh, BBox3, IO              │
│     Boolean ops, offset/shell/fillet, marching cubes, STL/VDB  │
└───────────────────────────────────────────────────────────────┘
```

## 3. Core Data Types (Tier 1)

### 3.1 `Implicit` — procedural signed distance field
```python
class Implicit:
    def sdf(self, P: np.ndarray) -> np.ndarray: ...  # (...,3) -> (...,)
    def bbox(self) -> BBox3: ...                     # optional bounds
```
Convention: **SDF is negative inside, zero on the surface, positive outside**,
and the returned value is approximately the Euclidean distance in millimetres.

Composition is done by wrapping Implicits:
- Union:        `min(a, b)`
- Intersection: `max(a, b)`
- Difference:   `max(a, -b)`
- Smooth union: polynomial smooth-min (Quilez): produces a fillet radius `k`.
- Offset:       `sdf(P) - d`  (inflate by `d`).
- Shell:        `abs(sdf(P)) - t/2`.

### 3.2 `VoxelField` — narrow-band SDF on a regular grid
Stored as a `numpy.ndarray` of `float32` SDF values (in mm) sampled on a
uniform grid. The grid has an origin in world space and a voxel size `vs`.
Boolean ops between voxel fields are min/max on the grids (resampled when
origins differ). The narrow band is represented by clamping values to
`±clip_mm`; the distance field beyond the band is regenerated via
`scipy.ndimage.distance_transform_edt` whenever topology changes (offset,
boolean with misaligned grids).

### 3.3 `Lattice` — primitive skeleton (spheres + beams)
Deferred representation: a list of spheres and capped cones. Rasterises to a
`VoxelField` as a union of their analytic SDFs.

### 3.4 `Mesh` — triangle soup
Holds vertices + faces (`numpy` arrays). Produced from a `VoxelField` by
marching cubes (dual to SDF zero-isosurface). Exported as STL.

### 3.5 `BBox3` — axis-aligned bounding box
Min/max corners, utilities for inflation, padding, point-inclusion.

### 3.6 IO
- `write_stl(mesh, path)` — binary STL via trimesh.
- `write_vdb(voxels, path)` — OpenVDB grid via `pyopenvdb` if installed,
  otherwise falls back to a NumPy `.npz` side-car (+ a warning). This keeps
  the dependency optional while preserving the API shape.

## 4. ShapeKernel (Tier 2)

### 4.1 Primitive BaseShapes
All return `Implicit` instances so they compose without ever materialising a
grid:

- `Sphere(center, radius)`
- `Box(center, size)`  (rounded if `radius>0`)
- `Cylinder(p0, p1, radius)`
- `Cone(p0, r0, p1, r1)`  (capped round cone)
- `Torus(center, major_r, minor_r)`
- `HalfSpace(plane_point, normal)`
- `Pipe(centerline_polyline, radius)`

### 4.2 Triply Periodic Minimal Surfaces (TPMS)
Infinitely extended implicit surfaces, commonly used for heat exchangers and
light-weighting. Given cell size `L`, with `u = 2π x / L`:

| Name          | Implicit formula                                             |
|---------------|-------------------------------------------------------------|
| Gyroid        | `sin u cos v + sin v cos w + sin w cos u`                   |
| SchwarzP      | `cos u + cos v + cos w`                                     |
| SchwarzD      | `sin u sin v sin w + sin u cos v cos w + cos u sin v cos w + cos u cos v sin w` |
| Neovius       | `3(cos u + cos v + cos w) + 4 cos u cos v cos w`            |
| Lidinoid      | `½(sin 2u cos v sin w + sin 2v cos w sin u + sin 2w cos u sin v) − ½(cos 2u cos 2v + cos 2v cos 2w + cos 2w cos 2u) + 0.15` |

Walled lattice (bi-continuous channel material) is obtained by
`|f(x) - iso| - t/2`. Solid side is `f(x) - iso`. These give **two topological
domains** separated by a minimal surface — perfect for two-fluid heat
exchangers.

### 4.3 BeamLattice
Convenience wrapper around `Lattice`: takes a list of nodes and edges, plus a
radius function, and rasterises to a voxel field.

## 5. Noyron Knowledge Modules (Tier 3)

Abstract base:
```python
class KnowledgeModule:
    def validate(self): ...      # check inputs satisfy physics
    def build(self) -> VoxelField: ...
```
Concrete modules shipped in this repo:

- `FluidChannel` — routes a pipe of prescribed inner diameter through a set
  of way-points, respecting a minimum bend radius derived from the Reynolds
  number and target pressure drop (Darcy–Weisbach).
- `HeatExchanger` — counter-flow TPMS heat exchanger. Inputs: two flow
  volumes, wall thickness, cell size. Emits a dual-domain voxel field plus
  masks for each fluid.
- `StructuralBracket` — topology-optimised bracket, approximated by a SIMP-
  style density field that is thresholded to an SDF. Encodes the
  load-path-following design principle.

## 6. The Logic-to-Hardware Pipeline

```
User code  →  KnowledgeModule (physics)  →  ShapeKernel (implicits)  →
Kernel (VoxelField, booleans)  →  Mesh (marching cubes)  →  STL / VDB
```

## 7. Numerical Conventions

- Units: millimetres throughout.
- Voxel size `vs`: default 0.25 mm (tweakable per build).
- Narrow-band clip: `4 * vs`.
- Marching-cubes iso-level: `0.0`.
- SDF sign: **negative inside**, positive outside (same as PicoGK).

## 8. Performance

Pure NumPy vectorisation over the whole grid. `numba`-JITed inner loops for
capped-cone rasterisation. A 256³ grid (~17 M voxels) builds in seconds.

## 9. File Layout

```
pyleap71/
  kernel/         # Tier 1 — PicoGK-equivalent
  shapes/         # Tier 2 — ShapeKernel
  noyron/         # Tier 3 — Knowledge modules
examples/         # Benchmarks / demos
tests/            # Smoke tests
output/           # Generated STL / VDB / PNG artefacts
```
