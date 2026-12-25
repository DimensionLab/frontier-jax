# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Inverse problem for the 2D Poisson equation (jinns' example): the solution and the
unknown diffusion coefficient are recovered together from measurements of the solution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample

from .base import JinnsCase, mlp, relative_l2


def solution(x: Any, y: Any) -> Any:
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def diffusion(x: Any, y: Any) -> Any:
    return 1.0 / (1.0 + x**2 + y**2 + (x - 1.0) ** 2 + (y - 1.0) ** 2)


class PoissonInverse(JinnsCase):
    """Recover ``a(x, y)`` in ``-div(a grad u) = f`` on the unit square from
    ``observations`` measurements of ``u`` (optionally with ``observation_noise``), with
    ``a`` known on the boundary only.

    One network has two outputs: the solution and the coefficient (jinns' heterogeneous
    equation parameter read from a network output). The manufactured problem has
    ``u = sin(pi x) sin(pi y)`` and ``a = 1 / (1 + x^2 + y^2 + (x - 1)^2 + (y - 1)^2)``,
    which gives ``f`` in closed form; it is the Poisson inverse problem of the PINNacle
    benchmark (Hao et al., 2023). The metric of the run is the error of the recovered
    coefficient, ``eval/a_rel_l2``.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **JinnsCase.defaults,
        "observations": 2500,
        "observation_noise": 0.0,
        "observation_batch": 32,
        "width": 50,
        "depth": 5,
        "points": 2500,
        "batch": 32,
        "boundary_points": 500,
        "boundary_batch": 32,
        "weights": {"dyn_loss": 10.0, "boundary_loss": 10.0, "observations": 1.0},
        "grid": [96, 96],
        "steps": 100000,
        "optimiser": "adamw",
        "learning_rate": 5e-4,
        "log_every": 500,
        "eval_every": 5000,
    }

    def reference(self) -> None:
        nx, ny = (int(v) for v in self.p["grid"])
        self.x, self.y = np.linspace(0.0, 1.0, nx), np.linspace(0.0, 1.0, ny)
        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        self.grid_points = np.stack([xx.ravel(), yy.ravel()], -1)
        self.u_ref, self.a_ref = solution(xx, yy), diffusion(xx, yy)

    # -- the jinns problem -----------------------------------------------------------------

    def network(self, key: Any) -> tuple[Any, Any]:
        import jax.numpy as jnp

        p = self.p
        return self.jinns.nn.PINN_MLP.create(
            key=key,
            eqx_list=mlp(2, 2, int(p["width"]), int(p["depth"]), str(p["activation"])),
            eq_type="PDEStatio",
            slice_solution=jnp.s_[:1],
        )

    def equation_parameters(self) -> dict[str, Any]:
        import jax.numpy as jnp

        # a placeholder: the coefficient is the second output of the network
        return {"a": jnp.asarray(0.0, self.rt.dtype)}

    def objective(self, params: Any) -> Any:
        import jax
        import jax.numpy as jnp

        jinns = self.jinns

        def coefficient_from_network(x: Any, u: Any, params: Any) -> Any:
            return lambda x, params: u(x, params)[1]

        class Poisson(jinns.loss.PDEStatio):
            """``div(a grad u) + f``, with ``f`` of the manufactured solution."""

            def equation(self, x: Any, u: Any, params: Any) -> Any:
                def value(x: Any, params: Any) -> Any:
                    return jnp.squeeze(u(x, params)[u.slice_solution])

                def flux(x: Any, params: Any) -> Any:
                    return params.eq_params.a(x, params) * jax.jacrev(value, 0)(x, params)

                a, b = x[0], x[1]
                shape = 1.0 + a**2 + b**2 + (a - 1.0) ** 2 + (b - 1.0) ** 2
                sx, sy = jnp.sin(jnp.pi * a), jnp.sin(jnp.pi * b)
                cx, cy = jnp.cos(jnp.pi * a), jnp.cos(jnp.pi * b)
                source = (
                    2.0 * jnp.pi**2 * sx * sy / shape
                    + 2.0
                    * jnp.pi
                    * ((2.0 * a + 1.0) * cx * sy + (2.0 * b + 1.0) * sx * cy)
                    / shape**2
                )
                div = jinns.loss.divergence_rev(x, flux, params, eq_type="PDEStatio")
                return div[None] + source

        class KnownCoefficient(jinns.loss.BoundaryConditionAbstract):
            """The coefficient (second network output) takes its true value on the boundary."""

            @jinns.loss.equation_on_all_facets_equal
            def equation_u(self, x: Any, u: Any, params: Any) -> Any:
                return u(x, params)[1:]

            @jinns.loss.equation_on_all_facets_equal
            def equation_f(self, x: Any, params: Any, **_: Any) -> Any:
                return 1.0 / (1.0 + x[0] ** 2 + x[1] ** 2 + (x[0] - 1.0) ** 2 + (x[1] - 1.0) ** 2)

        return jinns.loss.LossPDEStatio(
            u=self.u,
            loss_weights=jinns.loss.LossWeightsPDEStatio(**dict(self.p["weights"])),
            dynamic_loss=Poisson(
                eq_params_heterogeneity={"a": coefficient_from_network}, params=params
            ),
            boundary_condition=KnownCoefficient(),
            obs_slice=jnp.s_[0:1],  # only the solution is measured
            params=params,
        )

    def generators(self, key: Any) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp

        jinns, p = self.jinns, self.p
        points_key, observed_key = jax.random.split(key)
        points = jinns.data.CubicMeshPDEStatio(
            key=points_key,
            n=int(p["points"]),
            nb=int(p["boundary_points"]),
            omega_batch_size=int(p["batch"]) or None,
            omega_border_batch_size=int(p["boundary_batch"]) or None,
            dim=2,
            min_pts=(0.0, 0.0),
            max_pts=(1.0, 1.0),
            method=str(p["sampling"]),
        )
        count = int(p["observations"])
        rng = np.random.default_rng(self.seed())
        where = rng.uniform(0.0, 1.0, (count, 2))
        values = solution(where[:, 0], where[:, 1])
        values = values + float(p["observation_noise"]) * rng.standard_normal(count)
        observed = jinns.data.DataGeneratorObservations(
            key=observed_key,
            obs_batch_size=min(int(p["observation_batch"]), count) or None,
            observed_pinn_in=jnp.asarray(where, self.rt.dtype),
            observed_values=jnp.asarray(values[:, None], self.rt.dtype),
        )
        return points, observed

    # -- results ---------------------------------------------------------------------------

    def _solution(self, state: Any) -> np.ndarray:
        return self.on_points(state, self.grid_points).reshape(len(self.x), len(self.y), 2)

    def evaluate(self, state: Any) -> dict[str, float]:
        out = self._solution(state)
        return {
            "eval/a_rel_l2": relative_l2(out[..., 1], self.a_ref),
            "eval/a_max_abs": float(np.max(np.abs(out[..., 1] - self.a_ref))),
            "eval/rel_l2": relative_l2(out[..., 0], self.u_ref),
        }

    def example_inputs(self) -> dict[str, Any]:
        return {
            "x": self.floating(self.grid_points[:, 0]),
            "y": self.floating(self.grid_points[:, 1]),
        }

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        import jax.numpy as jnp

        out = self.apply(state, jnp.stack([inputs["x"], inputs["y"]], -1))
        return {"u": out[:, 0], "a": out[:, 1]}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        out = self._solution(state)
        yield FieldSample(
            "recovered",
            {
                "a": out[..., 1],
                "a_reference": self.a_ref,
                "a_error": np.abs(out[..., 1] - self.a_ref),
                "u": out[..., 0],
                "u_reference": self.u_ref,
                "u_error": np.abs(out[..., 0] - self.u_ref),
            },
            coords={"x": self.x, "y": self.y},
            meta={"title": "Poisson inverse problem: recovered coefficient a and solution u"},
        )

    def describe(self) -> dict[str, Any]:
        return {
            **self.about(),
            "recovered": "a(x, y), the second output of the network",
            "reference": {
                "kind": "analytic",
                "name": "manufactured solution and coefficient",
                "detail": "u = sin(pi x) sin(pi y), a = 1 / (1 + x^2 + y^2 + (x-1)^2 + (y-1)^2); "
                "PINNacle Poisson inverse problem (Hao et al., arXiv:2306.08827)",
            },
        }
