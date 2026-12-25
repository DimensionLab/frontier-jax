# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""The lid-driven cavity of XLB's ``lid_driven_cavity_2d`` example, checked against the
centreline velocities of Ghia, Ghia & Shin (1982)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample

from .lattice import FlowCase

# U. Ghia, K. N. Ghia, C. T. Shin, "High-Re solutions for incompressible flow using the
# Navier-Stokes equations and a multigrid method", J. Comput. Phys. 48 (1982) 387-411.
# Table I: u / U_lid on the vertical line through the cavity centre, at the heights GHIA_Y.
# Table II: v / U_lid on the horizontal line through the centre, at the abscissae GHIA_X.
GHIA_Y = (
    0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172, 0.7344, 0.8516,
    0.9531, 0.9609, 0.9688, 0.9766, 1.0,
)  # fmt: skip
GHIA_U = {
    100: (
        0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581,
        -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.0,
    ),
    400: (
        0.0, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726, -0.17119, -0.11477,
        0.02135, 0.16256, 0.29093, 0.55892, 0.61756, 0.68439, 0.75837, 1.0,
    ),
    1000: (
        0.0, -0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805, -0.10648, -0.06080,
        0.05702, 0.18719, 0.33304, 0.46604, 0.51117, 0.57492, 0.65928, 1.0,
    ),
}  # fmt: skip
GHIA_X = (
    0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5, 0.8047, 0.8594, 0.9063,
    0.9453, 0.9531, 0.9609, 0.9688, 1.0,
)  # fmt: skip
GHIA_V = {
    100: (
        0.0, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454, -0.24533,
        -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.0,
    ),
    400: (
        0.0, 0.18360, 0.19713, 0.20920, 0.22965, 0.28124, 0.30203, 0.30174, 0.05186, -0.38598,
        -0.44993, -0.23827, -0.22847, -0.19254, -0.15663, -0.12146, 0.0,
    ),
    1000: (
        0.0, 0.27485, 0.29012, 0.30353, 0.32627, 0.37095, 0.33075, 0.32235, 0.02526, -0.31966,
        -0.42665, -0.51550, -0.39188, -0.33714, -0.27669, -0.21388, 0.0,
    ),
}  # fmt: skip


class LidDrivenCavity(FlowCase):
    """A square cavity whose top wall slides at constant speed, from rest to steady state.

    Parameters: ``grid`` (lattice nodes per side), ``reynolds`` (lid speed x side /
    viscosity, with the side taken as ``grid - 1`` as upstream does), ``lid_velocity``
    (lattice units; the Mach number is 1.73 times this), ``collision``, ``steps``.

    The side walls and the floor are half-way bounce-back walls, half a lattice spacing
    outside the outermost nodes; the lid is an equilibrium condition on the top row of
    nodes. Node ``i`` of ``n`` is therefore at ``x = (i + 1/2) / n`` and ``y = (j + 1/2) /
    (n - 1/2)`` of the unit cavity, which is where the profiles are compared with the table.
    """

    velocity_set = "D2Q9"
    components = ("u", "v", "w")
    defaults: ClassVar[Mapping[str, Any]] = {
        **FlowCase.defaults,
        "grid": 128,
        "reynolds": 100.0,
        "lid_velocity": 0.1,
        "steps": 40000,
        "log_every": 1000,
        "frame_every": 400,
        "frame_fields": ["u_magnitude", "u", "v"],
    }

    def build(self) -> None:
        self.n = int(self.p["grid"])
        self.reynolds = float(self.p["reynolds"])
        self.velocity_scale = float(self.p["lid_velocity"])
        # films and series are shown in convective times: side / lid speed
        self.time_scale = (self.n - 1) / self.velocity_scale
        self.title = f"Cavity, Re = {self.reynolds:g}, {self.n} x {self.n}"
        super().build()
        self._profiles: dict[str, Any] | None = None

    def grid_shape(self) -> tuple[int, ...]:
        return (self.n, self.n)

    def relaxation(self) -> float:
        viscosity = self.velocity_scale * (self.n - 1) / self.reynolds
        return 1.0 / (3.0 * viscosity + 0.5)

    def boundary_conditions(self, grid: Any) -> list[Any]:
        from xlb.operator.boundary_condition import EquilibriumBC, HalfwayBounceBackBC

        box = grid.bounding_box_indices()
        lid = grid.bounding_box_indices(remove_edges=True)["top"]
        walls = [box["bottom"][d] + box["left"][d] + box["right"][d] for d in range(2)]
        walls = np.unique(np.array(walls), axis=-1).tolist()
        return [
            HalfwayBounceBackBC(indices=walls),
            EquilibriumBC(rho=1.0, u=(self.velocity_scale, 0.0), indices=lid),
        ]

    # -- reference ---------------------------------------------------------------------------

    def table(self) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """Ghia's ``(u on the vertical centreline, v on the horizontal one)`` for the
        Reynolds number of the run, or None when the paper has no table for it."""
        key = int(round(self.reynolds))
        if abs(self.reynolds - key) > 1e-9 or key not in GHIA_U:
            return None
        return GHIA_U[key], GHIA_V[key]

    def centrelines(self, state: Any) -> dict[str, Any]:
        """The two centreline profiles at Ghia's stations, with the table beside them."""
        seen = self._viewed(state)
        n = self.n
        xs = (np.arange(n) + 0.5) / n
        ys = (np.arange(n) + 0.5) / (n - 0.5)
        # the column x = 1/2 and the row y = 1/2 lie between nodes: interpolate linearly
        u_line = np.array([np.interp(0.5, xs, seen["u"][:, j]) for j in range(n)])
        v_line = np.array([np.interp(0.5, ys, seen["v"][i, :]) for i in range(n)])
        # the wall stations of the table are the boundary values themselves: leave them out
        y, x = np.array(GHIA_Y[1:-1]), np.array(GHIA_X[1:-1])
        out: dict[str, Any] = {
            "y": y,
            "x": x,
            "u": np.interp(y, ys, u_line),
            "v": np.interp(x, xs, v_line),
        }
        table = self.table()
        if table is not None:
            out["u_reference"] = np.array(table[0][1:-1])
            out["v_reference"] = np.array(table[1][1:-1])
        return out

    def evaluate(self, state: Any) -> dict[str, float]:
        lines = self.centrelines(state)
        self._profiles = lines
        if "u_reference" not in lines:
            return {}
        du = lines["u"] - lines["u_reference"]
        dv = lines["v"] - lines["v_reference"]
        return {
            "eval/u_rms": float(np.sqrt(np.mean(du**2))),
            "eval/u_max": float(np.max(np.abs(du))),
            "eval/v_rms": float(np.sqrt(np.mean(dv**2))),
            "eval/v_max": float(np.max(np.abs(dv))),
            "eval/centreline_rms": float(np.sqrt(np.mean(np.concatenate([du, dv]) ** 2))),
        }

    def describe(self) -> dict[str, Any]:
        has = self.table() is not None
        return {
            **super().describe(),
            "reynolds": self.reynolds,
            "mach": self.velocity_scale * 3.0**0.5,
            "reference": {
                "kind": "solver",
                "name": "Ghia, Ghia & Shin (1982), Tables I and II: centreline velocities"
                if has
                else f"no table for Re = {self.reynolds:g} (tabulated here: "
                + ", ".join(str(k) for k in sorted(GHIA_U))
                + ")",
                "detail": "u on the vertical and v on the horizontal line through the cavity "
                "centre at the 15 interior stations of the tables, in units of the lid speed",
            },
        }

    # -- views -------------------------------------------------------------------------------

    def fields(self, state: Any) -> Iterable[FieldSample]:
        yield from super().fields(state)
        lines = self._profiles or self.centrelines(state)
        if "u_reference" not in lines:
            return
        for name, axis, line in (("u", "y", "vertical"), ("v", "x", "horizontal")):
            mine, ref = lines[name], lines[f"{name}_reference"]
            yield FieldSample(
                f"centreline-{name}",
                {name: mine, f"{name}_reference": ref, f"{name}_error": np.abs(mine - ref)},
                coords={"x": lines[axis]},
                meta={
                    "title": f"{name} / U_lid along the {line} centreline over {axis}, "
                    f"against Ghia et al. (1982), Re = {self.reynolds:g}"
                },
            )
