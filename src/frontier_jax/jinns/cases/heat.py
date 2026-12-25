# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""A PINN for the 2D heat equation (jinns' example), against the closed-form solution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample

from .base import JinnsCase, mlp, relative_l2


class Heat2D(JinnsCase):
    """A PINN ``u(t, x, y)`` for ``u_t = diffusivity * laplace(u)`` on ``[-1, 1]^2`` over
    ``[0, t_max]``, from ``u = sin(pi x) sin(pi y)`` with ``u = 0`` on the boundary. The
    solution is ``exp(-2 diffusivity pi^2 t) sin(pi x) sin(pi y)``.

    The equation is a ``jinns.loss.PDENonStatio`` written with jinns' Laplacian operator,
    as in jinns' own notebook. Collocation: ``points`` in the domain, ``boundary_points``
    and ``initial_points``, of which every step takes ``batch``, ``boundary_batch`` (per
    side) and ``initial_batch`` (0: all). ``grid`` is ``[nx, ny, nt]`` of the evaluation.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **JinnsCase.defaults,
        "diffusivity": 0.2,
        "t_max": 1.0,
        "width": 16,
        "depth": 2,
        "points": 2048,
        "boundary_points": 2048,
        "initial_points": 2048,
        "batch": 0,
        "boundary_batch": 0,
        "initial_batch": 0,
        "weights": {"dyn_loss": 1.0, "initial_condition": 1.0, "boundary_loss": 1.0},
        "grid": [48, 48, 21],
        "steps": 10000,
        "learning_rate": 1e-3,
    }

    def reference(self) -> None:
        nx, ny, nt = (int(v) for v in self.p["grid"])
        t_max, d = float(self.p["t_max"]), float(self.p["diffusivity"])
        self.x, self.y = np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny)
        self.t = np.linspace(0.0, t_max, nt)
        tt, xx, yy = np.meshgrid(self.t, self.x, self.y, indexing="ij")
        self.grid_points = np.stack([tt.ravel() / t_max, xx.ravel(), yy.ravel()], -1)
        self.u_ref = np.exp(-2.0 * d * np.pi**2 * tt) * np.sin(np.pi * xx) * np.sin(np.pi * yy)

    # -- the jinns problem -----------------------------------------------------------------

    def network(self, key: Any) -> tuple[Any, Any]:
        p = self.p
        return self.jinns.nn.PINN_MLP.create(
            key=key,
            eqx_list=mlp(3, 1, int(p["width"]), int(p["depth"]), str(p["activation"])),
            eq_type="PDENonStatio",
        )

    def equation_parameters(self) -> dict[str, Any]:
        import jax.numpy as jnp

        return {"D": jnp.asarray(float(self.p["diffusivity"]), self.rt.dtype)}

    def objective(self, params: Any) -> Any:
        import jax
        import jax.numpy as jnp

        jinns = self.jinns

        class Heat(jinns.loss.PDENonStatio):
            """``u_t - Tmax * D * laplace(u)`` with time scaled to ``[0, 1]``."""

            def equation(self, t_x: Any, u: Any, params: Any) -> Any:
                du_dt = jax.grad(lambda z: u(z, params).squeeze())(t_x)[0:1]
                lap = jinns.loss.laplacian_rev(t_x, u, params, eq_type="PDENonStatio")
                return du_dt - self.Tmax * params.eq_params.D * lap

        return jinns.loss.LossPDENonStatio(
            u=self.u,
            loss_weights=jinns.loss.LossWeightsPDENonStatio(**dict(self.p["weights"])),
            dynamic_loss=Heat(Tmax=float(self.p["t_max"])),
            boundary_condition=jinns.loss.Dirichlet(),
            initial_condition_fun=lambda x: jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1]),
            params=params,
        )

    def generators(self, key: Any) -> tuple[Any, Any]:
        p = self.p
        points = self.jinns.data.CubicMeshPDENonStatio(
            key=key,
            n=int(p["points"]),
            nb=int(p["boundary_points"]),
            ni=int(p["initial_points"]),
            domain_batch_size=int(p["batch"]) or None,
            border_batch_size=int(p["boundary_batch"]) or None,
            initial_batch_size=int(p["initial_batch"]) or None,
            dim=2,
            min_pts=(-1.0, -1.0),
            max_pts=(1.0, 1.0),
            tmin=0.0,
            tmax=1.0,
            method=str(p["sampling"]),
        )
        return points, None

    # -- results ---------------------------------------------------------------------------

    def _solution(self, state: Any) -> np.ndarray:
        return self.on_points(state, self.grid_points)[:, 0].reshape(self.u_ref.shape)

    def evaluate(self, state: Any) -> dict[str, float]:
        u = self._solution(state)
        return {
            "eval/rel_l2": relative_l2(u, self.u_ref),
            "eval/max_abs": float(np.max(np.abs(u - self.u_ref))),
        }

    def example_inputs(self) -> dict[str, Any]:
        g = self.grid_points
        return {
            "t": self.floating(g[:, 0] * float(self.p["t_max"])),
            "x": self.floating(g[:, 1]),
            "y": self.floating(g[:, 2]),
        }

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        import jax.numpy as jnp

        scaled = jnp.stack([inputs["t"] / float(self.p["t_max"]), inputs["x"], inputs["y"]], -1)
        return {"u": self.apply(state, scaled)[:, 0]}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        u = self._solution(state)
        yield FieldSample(
            "temperature",
            {"u": u, "u_reference": self.u_ref, "u_error": np.abs(u - self.u_ref)},
            coords={"x": self.x, "y": self.y},
            times=self.t,
            meta={"title": "Heat equation 2D: jinns PINN against the closed-form solution"},
        )

    def describe(self) -> dict[str, Any]:
        return {
            **self.about(),
            "reference": {
                "kind": "analytic",
                "name": "separable solution of the heat equation",
                "detail": "u = exp(-2 D pi^2 t) sin(pi x) sin(pi y)",
            },
        }
