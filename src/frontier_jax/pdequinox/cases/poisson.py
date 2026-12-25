# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""A network as a 1D Poisson solver: force field in, displacement out (PDEquinox's
training example), for any PDEquinox architecture."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax import networks
from frontier_jax.case import FieldSample, LearnCase


class PoissonSolver(LearnCase):
    """Learn ``f -> u`` with ``-u'' = f`` on ``(0, L)`` and ``u = 0`` at both ends, from
    box-shaped force fields solved by finite differences.

    Parameters: ``num_points``, ``num_samples`` (a fifth is the test set, a tenth of the
    rest the validation set),
    ``domain_extent``, ``batch``, ``architecture`` with its ``network`` options, and the
    optimiser.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **LearnCase.defaults,
        "num_points": 64,
        "num_samples": 1000,
        "domain_extent": 5.0,
        "batch": 32,
        "architecture": "ClassicUNet",
        "network": {
            "hidden_channels": 32,
            "num_levels": 2,
            "activation": "relu",
            "boundary_mode": "dirichlet",
        },
        "steps": 2500,
        "learning_rate": 3e-4,
        "log_every": 50,
        "eval_every": 500,
        "best_metric": "val/rel_l2",
        "seed": 0,
    }

    def build(self) -> None:
        import jax
        import jax.numpy as jnp

        p = self.p
        n, extent = int(p["num_points"]), float(p["domain_extent"])
        grid = jnp.linspace(0, extent, n + 2)[1:-1]
        dx = grid[1] - grid[0]
        lap = (
            jnp.diag(jnp.ones(n - 1), -1)
            - 2 * jnp.diag(jnp.ones(n), 0)
            + jnp.diag(jnp.ones(n - 1), 1)
        ) / dx**2

        def force(key: Any) -> Any:
            a, b = jax.random.split(key)
            lo = jax.random.uniform(a, (), minval=0.2 * extent, maxval=0.4 * extent)
            hi = jax.random.uniform(b, (), minval=0.6 * extent, maxval=0.8 * extent)
            return jnp.where((grid >= lo) & (grid <= hi), 1.0, 0.0)

        keys = jax.random.split(jax.random.PRNGKey(0), int(p["num_samples"]))
        f = jax.vmap(force)(keys)
        u = jax.vmap(lambda rhs: jnp.linalg.solve(lap, -rhs))(f)
        f, u = f[:, None, :].astype(self.rt.dtype), u[:, None, :].astype(self.rt.dtype)
        split = int(p["num_samples"]) // 5 * 4
        seen = split - split // 10
        self.train_x, self.val_x, self.test_x = f[:seen], f[seen:split], f[split:]
        self.train_y, self.val_y, self.test_y = u[:seen], u[seen:split], u[split:]
        self.grid = np.asarray(grid)

    def init(self, key: Any) -> Any:
        self._model = networks.make(
            str(self.p["architecture"]), 1, 1, 1, key=key, options=self.p["network"]
        )
        return self._model

    def loss(self, state: Any, key: Any, data: Any = None) -> tuple[Any, dict[str, Any]]:
        import jax
        import jax.numpy as jnp

        idx = jax.random.randint(key, (int(self.p["batch"]),), 0, self.train_x.shape[0])
        error = jax.vmap(state)(self.train_x[idx]) - self.train_y[idx]
        return jnp.mean(jnp.square(error)), {}

    def _errors(self, state: Any, x: Any, y: Any) -> tuple[float, float, float]:
        import jax
        import jax.numpy as jnp

        pred = jax.jit(jax.vmap(state))(x)
        per_sample = jax.vmap(lambda a, b: jnp.linalg.norm(a - b) / jnp.linalg.norm(b))(pred, y)
        mse = jnp.mean(jnp.square(pred - y))
        return float(jnp.mean(per_sample)), float(jnp.std(per_sample)), float(mse)

    def validate(self, state: Any) -> dict[str, float]:
        return {"val/rel_l2": self._errors(state, self.val_x, self.val_y)[0]}

    def evaluate(self, state: Any) -> dict[str, float]:
        mean, spread, mse = self._errors(state, self.test_x, self.test_y)
        return {"eval/rel_l2": mean, "eval/rel_l2_std": spread, "eval/mse": mse}

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "architecture": f"pdequinox.arch.{self.p['architecture']}",
            "reference": {
                "kind": "solver",
                "name": "second-order finite differences, direct solve",
                "detail": f"{self.test_x.shape[0]} held-out force fields",
            },
            "selection": "The model with the lowest error on the validation set is reported. "
            "The test set was used for nothing else; the settings are upstream's.",
        }
        if getattr(self, "_model", None) is not None:
            out["parameters"] = networks.count(self._model)
        return out

    def example_inputs(self) -> dict[str, Any]:
        return {"force": np.asarray(self.test_x[:8])}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        import jax

        return {"displacement": jax.vmap(state)(inputs["force"])}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        import jax

        count = min(64, self.test_x.shape[0])
        pred = np.asarray(jax.jit(jax.vmap(state))(self.test_x[:count]))[:, 0].T  # (x, case)
        ref = np.asarray(self.test_y[:count])[:, 0].T
        yield FieldSample(
            "test-cases",
            {
                "displacement": pred,
                "displacement_reference": ref,
                "displacement_error": np.abs(pred - ref),
                "force": np.asarray(self.test_x[:count])[:, 0].T,
            },
            coords={"x": self.grid, "y": np.arange(count, dtype=np.float64)},
            meta={
                "time_axis": "y",
                "title": f"Poisson 1D: {self.p['architecture']} against the direct solve, "
                "held-out cases",
            },
        )
