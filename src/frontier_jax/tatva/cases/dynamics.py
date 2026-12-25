# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""A stress wave in an elastic bar by explicit central differences: tatva's 3D
elastodynamics example."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample, SimulateCase

from . import meshes

VTK_TRIANGLE = 5


def rod_tip(
    times: np.ndarray, force: float, length: float, area: float, young: float, density: float
) -> np.ndarray:
    """Axial displacement of the free end of a clamped rod after a force is applied to it
    at time 0 (one-dimensional wave equation): the end moves at ``force / (area density
    c)`` until the reflected wave returns after ``2 length / c``, then back, with period
    ``4 length / c`` and ``c = sqrt(young / density)``."""
    speed = np.sqrt(young / density)
    period = 4.0 * length / speed
    phase = np.mod(times, period)
    rate = force / (area * density * speed)
    return rate * np.where(phase < period / 2, phase, period - phase)


class BarWave(SimulateCase):
    """A bar of tetrahedra clamped at one end, with a force applied suddenly to the other.

    One step is ``substeps`` leapfrog steps with a lumped mass matrix; the internal force
    is the gradient of the strain energy. The time step is ``cfl`` times the shortest mesh
    edge over the dilatational wave speed. Parameters: ``length``, ``width``, ``height``,
    ``cells`` (hexahedral cells per direction, six tetrahedra each), ``youngs_modulus``,
    ``poisson_ratio``, ``density``, ``force``, ``cfl``, ``substeps``, ``steps``.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **SimulateCase.defaults,
        "length": 10.0,
        "width": 1.0,
        "height": 1.0,
        "cells": [40, 3, 3],
        "youngs_modulus": 200.0,
        "poisson_ratio": 0.3,
        "density": 1.0,
        "force": 5.0,
        "cfl": 0.5,
        "substeps": 2,
        "steps": 240,
        "log_every": 20,
        "frame_every": 2,
        "exaggeration": 1.0,
    }

    def build(self) -> None:
        import jax
        import jax.numpy as jnp
        from tatva import Mesh, Operator, element

        p = self.p
        dtype = self.rt.dtype
        self.size = (float(p["length"]), float(p["width"]), float(p["height"]))
        nx, ny, nz = (int(c) for c in p["cells"])
        points, tets = meshes.box_tetrahedra(self.size, (nx, ny, nz))
        self.points, self.elements = points, tets
        self.draw = meshes.boundary_triangles(tets)
        self.nodes = len(points)
        op = Operator(
            Mesh(jnp.asarray(points, dtype=dtype), jnp.asarray(tets, dtype=jnp.int32)),
            element.Tetrahedron4(),
        )
        self.young, nu = float(p["youngs_modulus"]), float(p["poisson_ratio"])
        self.rho, self.force = float(p["density"]), float(p["force"])
        mu = self.young / (2 * (1 + nu))
        lmbda = self.young * nu / ((1 + nu) * (1 - 2 * nu))
        corners = points[tets]
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        shortest = min(
            float(np.linalg.norm(corners[:, a] - corners[:, b], axis=1).min()) for a, b in pairs
        )
        self.dt = float(p["cfl"]) * shortest / float(np.sqrt((lmbda + 2 * mu) / self.rho))
        self.sub = max(1, int(p["substeps"]))
        dt = self.dt

        # lumped mass: the volume that belongs to each node is the derivative of the
        # integral of a nodal field
        volume = jax.jacrev(op.integrate)(jnp.ones((self.nodes,), dtype=dtype))
        mass = jnp.repeat(self.rho * volume, 3)
        clamped = np.flatnonzero(points[:, 0] == 0.0)
        self.end = np.flatnonzero(np.isclose(points[:, 0], self.size[0]))
        hold = np.ones(3 * self.nodes)
        hold[(3 * clamped[:, None] + np.arange(3)).ravel()] = 0.0
        free = jnp.asarray(hold, dtype=dtype)
        load = np.zeros(3 * self.nodes)
        load[3 * self.end] = self.force / len(self.end)
        external = jnp.asarray(load, dtype=dtype)
        end = jnp.asarray(3 * self.end)

        def strain(u: Any) -> Any:
            grad_u = op.grad(jnp.reshape(u, (-1, 3)))
            eps = 0.5 * (grad_u + jnp.swapaxes(grad_u, -1, -2))
            trace = jnp.trace(eps, axis1=-2, axis2=-1)
            return op.integrate(mu * jnp.sum(eps * eps, axis=(-1, -2)) + 0.5 * lmbda * trace**2)

        internal = jax.grad(strain)

        def leap(carry: Any, _: Any) -> tuple[Any, None]:
            u, v = carry
            u = (u + dt * v) * free
            v = (v + dt * (external - internal(u)) / mass * free) * free
            return (u, v), None

        def advance(u: Any, v: Any) -> tuple[Any, Any]:
            return jax.lax.scan(leap, (u, v), None, length=self.sub)[0]

        def energies(u: Any, v: Any) -> dict[str, Any]:
            return {
                "kinetic": 0.5 * jnp.sum(mass * v * v),
                "strain": strain(u),
                "work": jnp.dot(external, u),
                "tip": jnp.mean(u[end]),
            }

        def history(steps: int) -> tuple[Any, Any]:
            def record(carry: Any, _: Any) -> tuple[Any, Any]:
                carry = advance(*carry)
                return carry, energies(*carry)

            return jax.lax.scan(record, (self.u0, self.v0), None, length=steps)

        self.u0 = jnp.zeros((3 * self.nodes,), dtype=dtype)
        self.v0 = 0.5 * dt * external / mass * free
        self._advance = advance
        self._energies = energies
        self._history = jax.jit(history, static_argnums=0)
        self._seen: dict[str, np.ndarray] | None = None

    # -- marching --------------------------------------------------------------------------

    def initial(self, key: Any) -> Any:
        return {"u": self.u0, "v": self.v0}

    def step(self, state: Any, index: Any) -> Any:
        u, v = self._advance(state["u"], state["v"])
        return {"u": u, "v": v}

    def observe(self, state: Any) -> dict[str, Any]:
        e = self._energies(state["u"], state["v"])
        return {
            "kinetic_energy": e["kinetic"],
            "strain_energy": e["strain"],
            "external_work": e["work"],
            "tip_displacement": e["tip"],
        }

    def frame(self, state: Any) -> dict[str, Any]:
        u = np.asarray(state["u"]).reshape(-1, 3)
        v = np.asarray(state["v"]).reshape(-1, 3)
        return {"u_x": u[:, 0], "speed": np.linalg.norm(v, axis=1), "translation": u}

    def cells(self) -> int:
        return 3 * self.nodes * self.sub

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        scale = float(self.p["exaggeration"])
        moved = self.points[None] + scale * np.asarray(frames["translation"])
        return (
            FieldSample(
                "wave",
                {"u_x": frames["u_x"], "speed": frames["speed"]},
                kind="mesh",
                points=self.points,
                cells=self.draw,
                cell_types=np.full(len(self.draw), VTK_TRIANGLE, dtype=np.uint8),
                times=np.asarray(times) * self.sub * self.dt,
                meta={
                    "title": "Stress wave in a clamped bar after a sudden end force",
                    "positions": moved,
                    "fps": 20,
                },
            ),
        )

    # -- reference -------------------------------------------------------------------------

    def _replay(self) -> dict[str, np.ndarray]:
        """The whole run again in one compiled loop, with the monitored quantities of
        every step."""
        if self._seen is None:
            steps = int(self.p["steps"])
            (u, _), seen = self._history(steps)
            times = (np.arange(steps) + 1) * self.sub * self.dt
            _, width, height = self.size
            self._seen = {
                **{k: np.asarray(v) for k, v in seen.items()},
                "times": times,
                "u": np.asarray(u),
                "rod": rod_tip(
                    times, self.force, self.size[0], width * height, self.young, self.rho
                ),
            }
        return self._seen

    def evaluate(self, state: Any) -> dict[str, float]:
        seen = self._replay()
        tip, rod = seen["tip"], seen["rod"]
        balance = seen["kinetic"] + seen["strain"] - seen["work"]
        _, width, height = self.size
        static = self.force * self.size[0] / (self.young * width * height)
        scale = float(np.max(np.abs(seen["u"]))) or 1.0
        return {
            "eval/tip_rel_l2": float(np.linalg.norm(tip - rod) / np.linalg.norm(rod)),
            "eval/energy_balance": float(np.max(np.abs(balance)) / np.max(np.abs(seen["work"]))),
            "eval/tip_peak": float(tip.max()),
            "eval/tip_peak_rel_err": float(abs(tip.max() - 2 * static) / (2 * static)),
            "eval/replay_rel_err": float(
                np.max(np.abs(np.asarray(state["u"]) - seen["u"])) / scale
            ),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "architecture": "tatva Operator on Tetrahedron4, leapfrog with lumped mass",
            "nodes": self.nodes,
            "elements": int(len(self.elements)),
            "dt": self.dt,
            "reference": {
                "kind": "analytic",
                "name": "one-dimensional wave equation of a clamped rod under a step force",
                "detail": "eval/tip_rel_l2 compares the mean axial displacement of the loaded "
                "end over the run with the triangular wave of the rod (speed sqrt(E / rho), "
                "peak 2 F L / (E A)); eval/energy_balance is the largest difference between "
                "kinetic plus strain energy and the work of the force, over the largest "
                "work, the check of the upstream example",
            },
        }

    # -- inference, export, views ----------------------------------------------------------

    def example_inputs(self) -> dict[str, Any]:
        return {
            "u": np.asarray(self.u0).reshape(-1, 3),
            "v": np.asarray(self.v0).reshape(-1, 3),
        }

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """One recorded step (``substeps`` leapfrog steps) from nodal displacements and
        half-step velocities ``(N, 3)``."""
        import jax.numpy as jnp

        u, v = self._advance(jnp.reshape(inputs["u"], (-1,)), jnp.reshape(inputs["v"], (-1,)))
        return {"u_next": jnp.reshape(u, (-1, 3)), "v_next": jnp.reshape(v, (-1, 3))}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        seen = self._replay()
        yield FieldSample(
            "tip",
            {
                "tip_displacement": seen["tip"],
                "tip_displacement_reference": seen["rod"],
                "tip_displacement_error": np.abs(seen["tip"] - seen["rod"]),
            },
            coords={"x": seen["times"]},
            meta={"title": "Axial displacement of the loaded end: tatva and the 1D rod"},
        )
