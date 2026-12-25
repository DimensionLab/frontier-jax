# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""Flow past a sphere in a duct, XLB's ``flow_past_sphere_3d`` example, with the drag from
XLB's momentum-exchange operator compared with the Schiller-Naumann correlation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from .lattice import FlowCase


def schiller_naumann(reynolds: float) -> float:
    """Drag coefficient of a sphere in an unbounded uniform stream, Re < 800
    (L. Schiller, A. Naumann, Z. Ver. Dtsch. Ing. 77 (1935) 318-320)."""
    return 24.0 / reynolds * (1.0 + 0.15 * reynolds**0.687)


class FlowPastSphere(FlowCase):
    """A sphere held in a rectangular duct behind a parabolic inlet profile.

    Parameters: ``grid`` (nodes in x, y, z; the flow is along x), ``omega`` (relaxation
    rate), ``inlet_velocity`` (peak of the inlet profile, lattice units), ``sphere_radius``
    (lattice nodes; 0 takes a twelfth of the duct height as upstream does), ``steps``.

    The inlet is a regularised velocity condition, the outlet an extrapolation outflow, the
    duct walls full-way and the sphere half-way bounce-back. The sphere sits on the duct
    axis a sixth of the length from the inlet. Drag and lift coefficients use the peak inlet
    velocity and the cross-section ``pi r^2``.
    """

    velocity_set = "D3Q19"
    defaults: ClassVar[Mapping[str, Any]] = {
        **FlowCase.defaults,
        "grid": [256, 64, 64],
        "omega": 1.6,
        "inlet_velocity": 0.04,
        "sphere_radius": 0,
        "steps": 10000,
        "log_every": 500,
        "frame_every": 500,
        "frame_fields": ["u_magnitude"],
    }

    def build(self) -> None:
        nx, ny, nz = (int(n) for n in self.p["grid"])
        self.radius = int(self.p["sphere_radius"]) or ny // 12
        if self.radius < 1:
            raise ValueError("the duct is too small for a sphere: raise grid or sphere_radius")
        self.centre = (nx // 6, ny // 2, nz // 2)
        self.velocity_scale = float(self.p["inlet_velocity"])
        # films and series are shown in sphere diameters travelled at the inlet velocity
        self.time_scale = 2.0 * self.radius / self.velocity_scale
        viscosity = (1.0 / float(self.p["omega"]) - 0.5) / 3.0
        self.reynolds = self.velocity_scale * 2.0 * self.radius / viscosity
        self.title = f"Sphere, Re = {self.reynolds:.3g}, {nx} x {ny} x {nz}"
        self._coefficients: Any = None
        super().build()

    def grid_shape(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self.p["grid"])

    def relaxation(self) -> float:
        return float(self.p["omega"])

    def boundary_conditions(self, grid: Any) -> list[Any]:
        import jax.numpy as jnp
        from xlb.compute_backend import ComputeBackend
        from xlb.operator.boundary_condition import (
            ExtrapolationOutflowBC,
            FullwayBounceBackBC,
            HalfwayBounceBackBC,
            RegularizedBC,
        )
        from xlb.operator.force.momentum_transfer import MomentumTransfer

        nx, ny, nz = grid.shape
        box = grid.bounding_box_indices()
        inner = grid.bounding_box_indices(remove_edges=True)
        sides = ("bottom", "top", "front", "back")
        walls = [sum((box[s][d] for s in sides), []) for d in range(3)]
        walls = np.unique(np.array(walls), axis=-1).tolist()
        x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        cx, cy, cz = self.centre
        inside = np.where((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < self.radius**2)
        sphere = [tuple(inside[d].tolist()) for d in range(3)]
        peak = self.velocity_scale

        def inlet_profile() -> Any:
            """Velocity on the inlet plane ``(3, ny, nz)``: a paraboloid that vanishes on
            the duct walls and peaks on the axis."""
            yy, zz = jnp.meshgrid(jnp.arange(ny), jnp.arange(nz), indexing="ij")
            r2 = (2.0 * yy / (ny - 1.0) - 1.0) ** 2 + (2.0 * zz / (nz - 1.0) - 1.0) ** 2
            ux = peak * jnp.maximum(0.0, 1.0 - r2)
            return jnp.stack([ux, jnp.zeros_like(ux), jnp.zeros_like(ux)])

        self.sphere_bc = HalfwayBounceBackBC(indices=sphere)
        self.momentum = MomentumTransfer(
            self.sphere_bc,
            velocity_set=self.lattice,
            precision_policy=self.policy,
            compute_backend=ComputeBackend.JAX,
        )
        return [
            FullwayBounceBackBC(indices=walls),
            RegularizedBC("velocity", profile=inlet_profile, indices=inner["left"]),
            ExtrapolationOutflowBC(indices=inner["right"]),
            self.sphere_bc,
        ]

    def coefficients(self, state: Any) -> tuple[Any, Any]:
        """``(drag, lift)`` coefficients from the momentum exchanged with the sphere."""
        force = self.momentum(state["f"], state["f"], state["bc_mask"], state["missing_mask"])
        scale = 2.0 / (self.velocity_scale**2 * math.pi * self.radius**2)
        return scale * force[0], scale * force[2]

    def monitor(self, state: Any, rho: Any, u: Any) -> dict[str, Any]:
        cd, cl = self.coefficients(state)
        return {"cd": cd, "cl": cl}

    def evaluate(self, state: Any) -> dict[str, float]:
        import jax

        if self._coefficients is None:
            self._coefficients = jax.jit(self.coefficients)
        cd, cl = (float(v) for v in self._coefficients(state))
        reference = schiller_naumann(self.reynolds)
        return {
            "eval/cd": cd,
            "eval/cd_reference": reference,
            "eval/cd_rel_err": abs(cd - reference) / reference,
            "eval/cl": cl,
            "eval/reynolds": self.reynolds,
        }

    def describe(self) -> dict[str, Any]:
        ny = self.shape[1]
        return {
            **super().describe(),
            "reynolds": self.reynolds,
            "sphere_radius": self.radius,
            "blockage": 2.0 * self.radius / ny,
            "reference": {
                "kind": "experiment",
                "name": "Schiller-Naumann drag correlation, Cd = 24/Re (1 + 0.15 Re^0.687)",
                "detail": "for a sphere in an unbounded uniform stream; here the sphere is a "
                f"staircase of lattice nodes in a duct {ny / (2.0 * self.radius):.1f} diameters "
                "wide behind a parabolic profile, so the drag is expected above the correlation",
            },
        }
