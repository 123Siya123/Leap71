"""Fluid-dynamics knowledge: channel routing with Reynolds-aware sizing.

Implements the Darcy–Weisbach pressure drop model and the Haaland
approximation of the Colebrook friction factor so a channel's diameter,
bend radius and wall thickness can be derived from the target flow rate
and allowable pressure drop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, List
import numpy as np

from .knowledge import KnowledgeModule, BuildResult
from ..kernel.voxels import VoxelField
from ..kernel.implicit import Shell
from ..shapes.primitives import Pipe


# ---------------------------------------------------------------------------
# Physics helpers
# ---------------------------------------------------------------------------

def reynolds_number(rho: float, v: float, d: float, mu: float) -> float:
    """Re = ρ·v·d / μ  (SI units)."""
    return rho * v * d / mu


def haaland_friction_factor(Re: float, eps_over_d: float) -> float:
    """Haaland's explicit approximation of the Colebrook equation.

    Valid for turbulent flow (Re > 4000).  For Re < 2300 we fall back to
    the Hagen–Poiseuille laminar formula f = 64/Re.
    """
    if Re < 2300.0:
        return 64.0 / max(Re, 1e-6)
    inv_sqrt_f = -1.8 * np.log10((eps_over_d / 3.7) ** 1.11 + 6.9 / Re)
    return 1.0 / (inv_sqrt_f ** 2)


def darcy_weisbach_pressure_drop(rho: float, v: float, L: float, d: float,
                                 f: float) -> float:
    """Δp = f · (L/d) · ½ρv² (Pa)."""
    return f * (L / d) * 0.5 * rho * v * v


def minimum_bend_radius(d: float, target_kloss: float = 0.2) -> float:
    """Approximate minimum bend radius so that the K-factor stays below
    target_kloss.  Using Crane's empirical tabulation, K ≈ 30·f_T·(1 −
    cos θ)/ (R/d).  For a 90-degree bend this reduces to R/d ≈ 3.0 for
    K_loss = 0.2 in turbulent water flow.
    """
    # Conservative general rule: R/d = 3.0 gives K ≈ 0.2 for a 90° bend.
    return max(1.5 * d, 3.0 * d * (0.2 / max(target_kloss, 1e-3)))


# ---------------------------------------------------------------------------
# Knowledge module
# ---------------------------------------------------------------------------

@dataclass
class FluidChannel(KnowledgeModule):
    """A routed fluid channel (hollow tube) produced from a list of
    way-points plus fluid properties.

    The channel's inner diameter is either user-supplied or derived from
    a target flow velocity + volumetric flow rate:

        d = sqrt(4·Q / (π·v_target))

    ``wall_thickness`` is the printed shell thickness (mm).  The produced
    voxel field is the *solid material* — i.e. the pipe wall — suitable
    for union with other knowledge-module geometries.
    """

    waypoints: np.ndarray
    # Either specify flow_rate_m3s + target_velocity_ms, or inner_diameter_mm
    inner_diameter_mm: float = 0.0
    flow_rate_m3s: float = 0.0
    target_velocity_ms: float = 2.0
    wall_thickness_mm: float = 1.0
    # Fluid (default: water at 20 °C)
    density_kg_m3: float = 998.2
    viscosity_pa_s: float = 1.002e-3
    roughness_mm: float = 0.05   # typical as-printed metal
    # Build config
    voxel_size_mm: float = 0.25
    name: str = "FluidChannel"

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.waypoints = np.asarray(self.waypoints, dtype=np.float64
                                    ).reshape(-1, 3)

    def validate(self) -> List[str]:
        issues: List[str] = []
        if len(self.waypoints) < 2:
            issues.append("need at least two waypoints")
        if self.inner_diameter_mm <= 0 and self.flow_rate_m3s <= 0:
            issues.append("specify inner_diameter_mm OR flow_rate_m3s")
        if self.wall_thickness_mm <= 0:
            issues.append("wall_thickness_mm must be > 0")
        return issues

    # ------------------------------------------------------------------
    def _derive_diameter(self, result: BuildResult) -> float:
        if self.inner_diameter_mm > 0:
            result.log(f"  using prescribed inner diameter "
                       f"d = {self.inner_diameter_mm:.2f} mm")
            return self.inner_diameter_mm
        Q = self.flow_rate_m3s
        v = self.target_velocity_ms
        # Q = v·A, A = π·d²/4
        d_m = np.sqrt(4.0 * Q / (np.pi * v))
        d_mm = d_m * 1000.0
        result.log(f"  derived d from Q={Q:.4g} m³/s, v={v} m/s: "
                   f"d = {d_mm:.2f} mm")
        return d_mm

    def _check_bend_radii(self, d_mm: float, result: BuildResult) -> None:
        R_min = minimum_bend_radius(d_mm)
        pts = self.waypoints
        warnings_found = 0
        for i in range(1, len(pts) - 1):
            a = pts[i - 1] - pts[i]
            b = pts[i + 1] - pts[i]
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            if la < 1e-9 or lb < 1e-9:
                continue
            # Infer an effective corner radius = min(a, b) · tan(θ/2)
            cos_t = np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0)
            theta = np.pi - np.arccos(cos_t)   # deflection angle
            R_eff = min(la, lb) * np.tan((np.pi - theta) / 2.0)
            if R_eff < R_min:
                warnings_found += 1
                result.log(f"  [warn] corner {i}: R_eff={R_eff:.2f} mm "
                           f"< R_min={R_min:.2f} mm")
        if warnings_found == 0:
            result.log(f"  all bends satisfy R >= {R_min:.2f} mm")

    def _check_pressure_drop(self, d_mm: float, result: BuildResult) -> None:
        if self.flow_rate_m3s <= 0:
            return
        pts = self.waypoints
        L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())  # mm
        L_m = L * 1e-3
        d_m = d_mm * 1e-3
        A = np.pi * d_m ** 2 / 4.0
        v = self.flow_rate_m3s / A
        Re = reynolds_number(self.density_kg_m3, v, d_m, self.viscosity_pa_s)
        f = haaland_friction_factor(Re, (self.roughness_mm * 1e-3) / d_m)
        dp = darcy_weisbach_pressure_drop(
            self.density_kg_m3, v, L_m, d_m, f)
        result.log(f"  L = {L:.1f} mm, v = {v:.2f} m/s, "
                   f"Re = {Re:.0f}, f = {f:.4f}")
        result.log(f"  predicted Δp = {dp:.0f} Pa ({dp * 1e-5:.3f} bar)")

    # ------------------------------------------------------------------
    def _build_impl(self, result: BuildResult) -> None:
        result.log(f"[{self.name}] routing {len(self.waypoints)} waypoints")
        d_mm = self._derive_diameter(result)
        self._check_bend_radii(d_mm, result)
        self._check_pressure_drop(d_mm, result)

        inner = Pipe(self.waypoints, d_mm / 2.0)
        outer_radius = d_mm / 2.0 + self.wall_thickness_mm
        outer = Pipe(self.waypoints, outer_radius)
        # Wall = outer ∖ inner
        wall = outer - inner
        vf = VoxelField.from_implicit(
            wall, voxel_size=self.voxel_size_mm, pad=2.0)
        result.voxels = vf

        # Also emit the inner lumen (fluid domain) as aux so downstream
        # modules can reference it.
        inner_vf = VoxelField.from_implicit(
            inner, bbox=outer.bbox(), voxel_size=self.voxel_size_mm, pad=2.0)
        result.aux["fluid_domain"] = inner_vf
