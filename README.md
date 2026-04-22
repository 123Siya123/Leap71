# pyleap71

An open, reverse-engineered Python re-implementation of LEAP 71's PicoGK +
Noyron computational-engineering stack — a **Logic-to-Hardware compiler**
that turns engineering intent and physics constraints directly into
voxel-SDF geometry, ready for 3D printing.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full design philosophy
and methodology reconstruction.

## Three-tier stack

```
Tier 3 — Noyron         physics-aware knowledge modules
Tier 2 — ShapeKernel    primitives, TPMS, beam lattices
Tier 1 — Kernel         Implicit · VoxelField · Lattice · Mesh · IO
```

## Quick start

```bash
pip install numpy scipy scikit-image trimesh numba matplotlib
python tests/test_kernel.py            # smoke test
python examples/hello_world.py         # sphere − box, filleted, STL out
python examples/heat_exchanger.py      # gyroid TPMS heat exchanger
python examples/fluid_channel.py       # physics-routed pipe
python examples/optimized_bracket.py   # topology-optimised bracket
```

Outputs (STL + slice PNGs) land in `output/`.

## What's implemented

- **Kernel**
  - `Implicit` base class with `Union`, `Intersection`, `Difference`,
    `SmoothUnion` (Quilez C1 blend), `Offset`, `Shell`, `Clip`,
    `Transformed`, `Negate`.
  - `VoxelField` — narrow-band SDF grid.  Boolean ops, offset, shell,
    fillet, smoothen (PicoGK's triple-offset idiom), render-implicit,
    redistancing via seeded EDT that preserves sub-voxel accuracy.
  - `Lattice` — PicoGK-style sphere + tapered-beam (IQ round-cone SDF).
  - `Mesh` — marching-cubes iso-surface extraction (skimage).
  - `io` — binary STL, OpenVDB (or .npz fallback), grayscale slice PNGs.

- **ShapeKernel**
  - Primitives: `Sphere`, `Box` (rounded), `Cylinder` (flat / capsule),
    `Cone`, `Torus`, `HalfSpace`, `Pipe` (poly-line capsule chain).
  - TPMS: `Gyroid`, `SchwarzP`, `SchwarzD`, `Neovius`, `Lidinoid`,
    `TPMSWall`.
  - `BeamLattice` with `cubic / bcc / fcc` topology generators.

- **Noyron**
  - `KnowledgeModule` base class with `validate() → build() → BuildResult`.
  - `FluidChannel` — derives diameter from flow rate, predicts Δp via
    Darcy–Weisbach + Haaland friction factor, warns on tight bends.
  - `TPMSHeatExchanger` — dual-domain gyroid core with fluid-A /
    fluid-B masks and computed heat-transfer surface density.
  - `StructuralBracket` — SIMP-style density field along load paths,
    thresholded to a printable SDF.

## Verification

- Sphere voxelisation error: **0.8 %** of analytic volume.
- Offset(+1 mm) on a sphere: **0.4 %** error vs. analytic r=6.
- Shell(1 mm): **0.7 %** error vs. analytic shell volume.
- Marching-cubes surface area: **0.1 %** error vs. 4πr².
- Heat exchanger wall fraction: 38.5 % (analytic 41.2 % for t/L=0.133).

## License

Apache-2.0 (matching PicoGK).
