# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Steady laminar flow between two plates from the 2D Navier-Stokes equations (jinns'
pipe-flow examples), against the Poiseuille solution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample

from .base import JinnsCase, mlp, relative_l2

CONSTRAINTS = ("hard", "soft")


class PipeFlow(JinnsCase):
    """A PINN for velocity ``(u, v)`` and pressure ``p`` in a channel of ``length`` and
    half-height ``radius``, driven by the pressures ``p_in`` and ``p_out``, with density
    ``rho`` and kinematic viscosity ``nu``
    (``jinns.loss.NavierStokesMassConservation2DStatio``).

    ``constraints``: ``hard`` builds the no-slip walls and the two pressures into the
    network output, so no boundary loss is needed; ``soft`` adds them as a boundary loss
    on ``boundary_points`` points. ``observations`` (a count, 0 for none) adds that many
    measurements of the axial velocity taken from the Poiseuille profile, as jinns'
    hard-constraint example does. The network is two parallel MLPs, one for the velocity
    and one for the pressure (``jinns.nn.PPINN_MLP``).
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **JinnsCase.defaults,
        "length": 1.0,
        "radius": 0.05,
        "p_in": 0.1,
        "p_out": 0.0,
        "rho": 1.0,
        "nu": 0.00061,
        "constraints": "hard",
        "observations": 2500,
        "observation_batch": 32,
        "width": 25,
        "depth": 3,
        "points": 10000,
        "batch": 32,
        "boundary_points": 1000,
        "boundary_batch": 128,
        "weights": {"dyn_loss": 1.0, "observations": 1.0, "boundary_loss": 1.0},
        "grid": [128, 64],
        "steps": 50000,
        "optimiser": "adamw",
        "learning_rate": 1e-4,
        "log_every": 500,
        "eval_every": 5000,
    }

    def _profile(self, y: Any) -> Any:
        p = self.p
        drop = float(p["p_in"]) - float(p["p_out"])
        scale = drop / (2.0 * float(p["nu"]) * float(p["rho"]) * float(p["length"]))
        return scale * (float(p["radius"]) ** 2 - y**2)

    def reference(self) -> None:
        p = self.p
        if p["constraints"] not in CONSTRAINTS:
            raise ValueError(
                f"unknown constraints {p['constraints']!r} (known: {', '.join(CONSTRAINTS)})"
            )
        nx, ny = (int(v) for v in p["grid"])
        length, radius = float(p["length"]), float(p["radius"])
        self.x = np.linspace(0.0, length, nx)
        self.y = np.linspace(-radius, radius, ny)
        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        self.grid_points = np.stack([xx.ravel(), yy.ravel()], -1)
        self.u_ref = self._profile(yy)
        self.p_ref = float(p["p_in"]) + (float(p["p_out"]) - float(p["p_in"])) * xx / length

    # -- the jinns problem -----------------------------------------------------------------

    def network(self, key: Any) -> tuple[Any, Any]:
        import jax.numpy as jnp

        p = self.p
        width, depth, act = int(p["width"]), int(p["depth"]), str(p["activation"])
        length, radius = float(p["length"]), float(p["radius"])
        p_in, p_out = float(p["p_in"]), float(p["p_out"])

        def walls_and_pressures(x: Any, out: Any, _: Any) -> Any:
            return jnp.concatenate(
                [
                    out[0:2] * (radius**2 - x[1] ** 2),
                    x[0] / length * p_out
                    + (length - x[0]) / length * p_in
                    - x[0] * (length - x[0]) * out[2:3],
                ],
                axis=-1,
            )

        return self.jinns.nn.PPINN_MLP.create(
            key=key,
            eqx_list_list=[mlp(2, 2, width, depth, act), mlp(2, 1, width, depth, act)],
            eq_type="PDEStatio",
            output_transform=walls_and_pressures if p["constraints"] == "hard" else None,
        )

    def equation_parameters(self) -> dict[str, Any]:
        import jax.numpy as jnp

        return {
            "rho": jnp.asarray(float(self.p["rho"]), self.rt.dtype),
            "nu": jnp.asarray(float(self.p["nu"]), self.rt.dtype),
        }

    def objective(self, params: Any) -> Any:
        import jax.numpy as jnp

        jinns, p = self.jinns, self.p
        soft = p["constraints"] == "soft"
        observed = int(p["observations"]) > 0
        given = dict(p["weights"])
        weights = {"dyn_loss": given.get("dyn_loss", 1.0)}
        if observed:
            weights["observations"] = given.get("observations", 1.0)
        boundary = None
        if soft:
            weights["boundary_loss"] = given.get("boundary_loss", 1.0)
            p_in, p_out = float(p["p_in"]), float(p["p_out"])

            class InletOutletWalls(jinns.loss.BoundaryConditionAbstract):
                """Pressure on the inlet and outlet facets, no slip on the two walls."""

                def equation_u(self, inputs: Any, u: Any, params: Any) -> tuple[Any, ...]:
                    return (
                        u(inputs[..., 0], params)[2:3],
                        u(inputs[..., 1], params)[2:3],
                        u(inputs[..., 2], params)[0:2],
                        u(inputs[..., 3], params)[0:2],
                    )

                def equation_f(self, inputs: Any, params: Any, **_: Any) -> tuple[Any, ...]:
                    return (jnp.array([p_in]), jnp.array([p_out]), jnp.zeros(2), jnp.zeros(2))

            boundary = InletOutletWalls()
        return jinns.loss.LossPDEStatio(
            u=self.u,
            loss_weights=jinns.loss.LossWeightsPDEStatio(**weights),
            dynamic_loss=jinns.loss.NavierStokesMassConservation2DStatio(),
            boundary_condition=boundary,
            obs_slice=jnp.s_[0:1] if observed else None,  # only the axial velocity is observed
            params=params,
        )

    def generators(self, key: Any) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp

        jinns, p = self.jinns, self.p
        length, radius = float(p["length"]), float(p["radius"])
        soft = p["constraints"] == "soft"
        points_key, observed_key = jax.random.split(key)
        points = jinns.data.CubicMeshPDEStatio(
            key=points_key,
            n=int(p["points"]),
            nb=int(p["boundary_points"]) if soft else None,
            omega_batch_size=int(p["batch"]) or None,
            omega_border_batch_size=(int(p["boundary_batch"]) or None) if soft else None,
            dim=2,
            min_pts=(0.0, -radius),
            max_pts=(length, radius),
            method=str(p["sampling"]),
        )
        count = int(p["observations"])
        if count <= 0:
            return points, None
        rng = np.random.default_rng(self.seed())
        where = np.stack([rng.uniform(0.0, length, count), rng.uniform(-radius, radius, count)], -1)
        observed = jinns.data.DataGeneratorObservations(
            key=observed_key,
            obs_batch_size=min(int(p["observation_batch"]), count) or None,
            observed_pinn_in=jnp.asarray(where, self.rt.dtype),
            observed_values=jnp.asarray(self._profile(where[:, 1:2]), self.rt.dtype),
        )
        return points, observed

    # -- results ---------------------------------------------------------------------------

    def _solution(self, state: Any) -> np.ndarray:
        nx, ny = len(self.x), len(self.y)
        return self.on_points(state, self.grid_points).reshape(nx, ny, 3)

    def evaluate(self, state: Any) -> dict[str, float]:
        out = self._solution(state)
        return {
            "eval/rel_l2": relative_l2(out[..., 0], self.u_ref),
            "eval/u_max_abs": float(np.max(np.abs(out[..., 0] - self.u_ref))),
            "eval/v_max_abs": float(np.max(np.abs(out[..., 1]))),
            "eval/p_rel_l2": relative_l2(out[..., 2], self.p_ref),
        }

    def example_inputs(self) -> dict[str, Any]:
        return {
            "x": self.floating(self.grid_points[:, 0]),
            "y": self.floating(self.grid_points[:, 1]),
        }

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        import jax.numpy as jnp

        out = self.apply(state, jnp.stack([inputs["x"], inputs["y"]], -1))
        return {"u": out[:, 0], "v": out[:, 1], "p": out[:, 2]}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        out = self._solution(state)
        yield FieldSample(
            "flow",
            {
                "u": out[..., 0],
                "u_reference": self.u_ref,
                "u_error": np.abs(out[..., 0] - self.u_ref),
                "p": out[..., 2],
                "p_reference": self.p_ref,
                "p_error": np.abs(out[..., 2] - self.p_ref),
                "v": out[..., 1],
            },
            coords={"x": self.x, "y": self.y},
            meta={"title": "Channel flow: jinns PINN against the Poiseuille solution"},
        )

    def describe(self) -> dict[str, Any]:
        return {
            **self.about(),
            "constraints": self.p["constraints"],
            "reference": {
                "kind": "analytic",
                "name": "plane Poiseuille flow",
                "detail": "u = (p_in - p_out) / (2 nu rho L) (R^2 - y^2), v = 0, p linear in x",
            },
        }
