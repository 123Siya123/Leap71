"""Beam lattices — user-friendly wrapper around the core Lattice class.

Includes helpers for standard lattice topologies (BCC, FCC, cubic) since
these are common in structural optimisation.
"""

from __future__ import annotations

from typing import Iterable, Tuple, Union
import itertools
import numpy as np

from ..kernel.lattice import Lattice


class BeamLattice(Lattice):
    """Lattice specified by (nodes, edges, radius).

    ``nodes`` is an (N, 3) array, ``edges`` is an iterable of (i, j) index
    pairs.  ``radius`` is either a scalar (uniform) or a per-edge array.
    """

    def __init__(self, nodes: np.ndarray, edges: Iterable[Tuple[int, int]],
                 radius: Union[float, np.ndarray] = 1.0,
                 node_ball: bool = True):
        super().__init__()
        nodes = np.asarray(nodes, dtype=np.float64).reshape(-1, 3)
        edges = list(edges)
        if np.isscalar(radius):
            radii = np.full(len(edges), float(radius))
        else:
            radii = np.asarray(radius, dtype=np.float64).reshape(-1)
            if len(radii) != len(edges):
                raise ValueError("len(radius) must match len(edges)")
        for (i, j), r in zip(edges, radii):
            self.add_beam(nodes[i], nodes[j], r, r)
        if node_ball:
            used = sorted({i for e in edges for i in e})
            # Put a sphere at each connected node so junctions are smooth.
            # Radius equal to max adjacent beam radius.
            node_rad = np.zeros(len(nodes))
            for (i, j), r in zip(edges, radii):
                node_rad[i] = max(node_rad[i], r)
                node_rad[j] = max(node_rad[j], r)
            for i in used:
                self.add_sphere(nodes[i], node_rad[i])


# ---------------------------------------------------------------------------
# Topology generators
# ---------------------------------------------------------------------------

def cubic_lattice_nodes_edges(nx: int, ny: int, nz: int, L: float,
                              kind: str = "cubic"
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (nodes, edges) for a grid of unit cells of size ``L``.

    ``kind`` may be "cubic" (12 edges per cell), "bcc" (adds body-diagonal
    struts through a centre node) or "fcc" (adds 6 face-diagonals).
    """
    # Primary grid nodes.
    nodes = []
    grid_ix = {}
    def _add(idx):
        if idx not in grid_ix:
            grid_ix[idx] = len(nodes)
            nodes.append(np.array(idx, dtype=np.float64) * L)
        return grid_ix[idx]

    edges = []
    for i, j, k in itertools.product(range(nx + 1), range(ny + 1), range(nz + 1)):
        a = _add((i, j, k))
        if i < nx: edges.append((a, _add((i + 1, j, k))))
        if j < ny: edges.append((a, _add((i, j + 1, k))))
        if k < nz: edges.append((a, _add((i, j, k + 1))))

    if kind == "bcc":
        for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
            c = np.array([(i + 0.5), (j + 0.5), (k + 0.5)]) * L
            # Use a negative-index tuple to avoid collision with grid keys.
            key = ("c", i, j, k)
            grid_ix[key] = len(nodes); nodes.append(c); cc = grid_ix[key]
            for ci, cj, ck in itertools.product([0, 1], repeat=3):
                edges.append((cc, _add((i + ci, j + cj, k + ck))))
    elif kind == "fcc":
        for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
            faces = [
                ("fx", (i + 0.5, j + 0.5, k)),
                ("fy", (i + 0.5, j + 0.5, k + 1)),
                ("fz", (i + 0.5, j, k + 0.5)),
                ("fw", (i + 0.5, j + 1, k + 0.5)),
                ("fu", (i, j + 0.5, k + 0.5)),
                ("fv", (i + 1, j + 0.5, k + 0.5)),
            ]
            for tag, pos in faces:
                key = (tag, i, j, k)
                grid_ix[key] = len(nodes)
                nodes.append(np.array(pos) * L)

    return np.array(nodes), np.array(edges, dtype=np.int64)
