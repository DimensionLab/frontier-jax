# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""An autoregressive neural operator for any Exponax stepper, trained on trajectories the
stepper generates (Exponax's operator-learning example, in one to three dimensions)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax import networks
from frontier_jax.case import FieldSample, LearnCase

from .solver import initial_condition, make_stepper


class StepperOperator(LearnCase):
    """One-step emulator ``u(t) -> u(t + dt)`` of an Exponax stepper, rolled out on
    initial conditions it has not seen. Training, validation and test trajectories start
    from initial conditions of three separate random streams.

    Parameters: the solver (``stepper``, ``dims``, ``domain_extent``, ``num_points``,
    ``dt``, ``substeps``, ``stepper_args``, ``initial``, ``warmup``: as in
    :class:`~frontier_jax.exponax.cases.solver.Solver`), the data (``train_samples``,
    ``train_horizon``, ``val_samples``, ``test_samples``, ``val_horizon`` (steps of both),
    ``batch``), the network
    (``architecture``: ``periodic_convnet`` or a PDEquinox architecture, with ``network``
    options; ``normalise`` scales the field by the standard deviation of the training data;
    ``residual`` makes the network predict the change over a step), what keeps long rollouts
    stable (``unroll``: steps the network takes on its own output in the loss; ``noise``:
    standard deviation of the noise added to its input, relative to the data), and the
    optimiser.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **LearnCase.defaults,
        "stepper": "Burgers",
        "dims": 1,
        "domain_extent": 1.0,
        "num_points": 100,
        "dt": 0.01,
        "substeps": 1,
        "stepper_args": {"diffusivity": 0.03},
        "initial": {"kind": "fourier", "cutoff": 5},
        "warmup": 0,
        "channel_names": [],
        "train_samples": 200,
        "train_horizon": 50,
        "val_samples": 10,
        "test_samples": 20,
        "val_horizon": 100,
        "batch": 100,
        "architecture": "periodic_convnet",
        "network": {"hidden_channels": 32, "depth": 5},
        "normalise": False,
        "residual": False,
        "unroll": 1,
        "noise": 0.0,
        "steps": 5000,
        "learning_rate": 1e-4,
        "schedule": "exponential",
        "decay_steps": 500,
        "decay_rate": 0.9,
        "log_every": 100,
        "eval_every": 1000,
        "best_metric": "val/nrmse_rollout",
        "seed": 1337,
    }

    def build(self) -> None:
        import exponax as ex
        import jax
        import jax.numpy as jnp

        p = self.p
        self.dims, self.n = int(p["dims"]), int(p["num_points"])
        self.extent = float(p["domain_extent"])
        stepper = make_stepper(p, float(p["dt"]))
        self.interval = float(p["dt"]) * int(p["substeps"])
        warmup = int(p["warmup"])

        def trajectory(key: Any, horizon: int) -> Any:
            u = initial_condition(p["initial"], self.dims, self.n, self.extent, key)
            if warmup:
                u = ex.repeat(stepper, warmup)(u)
            return ex.rollout(stepper, horizon, include_init=True)(u)

        def trajectories(samples: int, horizon: int, seed: int) -> Any:
            keys = jax.random.split(jax.random.PRNGKey(seed), samples)
            # one compiled chunk after the other: a 2D or 3D set does not fit at once
            chunk = max(1, min(samples, int(4e6 // self.n**self.dims) or 1))
            make = jax.jit(
                lambda ks: jax.lax.map(lambda k: trajectory(k, horizon), ks, batch_size=chunk)
            )
            return make(keys).astype(self.rt.dtype)

        self.train_set = trajectories(int(p["train_samples"]), int(p["train_horizon"]), 0)
        self.val = trajectories(int(p["val_samples"]), int(p["val_horizon"]), 773)
        self.test = trajectories(int(p["test_samples"]), int(p["val_horizon"]), 60427)
        self.channels = int(self.train_set.shape[2])
        self.spread = float(jnp.std(self.train_set))
        self.scale = self.spread if p["normalise"] else 1.0
        names = list(p["channel_names"]) or (
            ["u"] if self.channels == 1 else [f"u{i}" for i in range(self.channels)]
        )
        self.names = names[: self.channels]
        self.grid = np.asarray(ex.make_grid(1, self.extent, self.n)[0])

    # -- training --------------------------------------------------------------------------

    def init(self, key: Any) -> Any:
        self._model = networks.make(
            str(self.p["architecture"]),
            self.dims,
            self.channels,
            self.channels,
            key=key,
            options=self.p["network"],
        )
        return self._model

    def data(self) -> Any:
        return self.train_set

    def _step(self, state: Any, u: Any) -> Any:
        out = state(u / self.scale) * self.scale
        return u + out if self.p["residual"] else out

    def loss(self, state: Any, key: Any, data: Any = None) -> tuple[Any, dict[str, Any]]:
        import jax
        import jax.numpy as jnp

        which, when, how = jax.random.split(key, 3)
        batch, unroll = (int(self.p["batch"]),), max(1, int(self.p["unroll"]))
        i = jax.random.randint(which, batch, 0, data.shape[0])
        t = jax.random.randint(when, batch, 0, data.shape[1] - unroll)
        u = data[i, t]
        if float(self.p["noise"]) > 0:
            spread = float(self.p["noise"]) * float(self.spread)
            u = u + spread * jax.random.normal(how, u.shape, u.dtype)
        total = 0.0
        for ahead in range(1, unroll + 1):
            u = jax.vmap(lambda v: self._step(state, v))(u)
            total = total + jnp.mean(jnp.square((u - data[i, t + ahead]) / self.scale))
        return total / unroll, {}

    # -- results ---------------------------------------------------------------------------

    def _rollout(self, state: Any, true: Any) -> Any:
        import equinox as eqx
        import exponax as ex
        import jax

        if getattr(self, "_roll", None) is None:
            horizon = true.shape[1] - 1

            def roll(model: Any, starts: Any) -> Any:
                step = ex.rollout(lambda u: self._step(model, u), horizon, include_init=True)
                return jax.lax.map(step, starts, batch_size=4)

            self._roll = eqx.filter_jit(roll)
        return self._roll(state, true[:, 0])

    def _errors(self, state: Any, true: Any, group: str) -> dict[str, float]:
        import jax
        import jax.numpy as jnp

        pred = self._rollout(state, true)

        def nrmse(a: Any, b: Any) -> Any:  # of one state (channels, *grid)
            return jnp.sqrt(jnp.sum(jnp.square(a - b)) / jnp.sum(jnp.square(b)))

        # nRMSE per time step, averaged over the trajectories
        per_step = np.asarray(jnp.mean(jax.vmap(jax.vmap(nrmse))(pred, true), axis=0))
        return {
            f"{group}/nrmse_step_1": float(per_step[1]),
            f"{group}/nrmse_step_10": float(per_step[min(10, len(per_step) - 1)]),
            f"{group}/nrmse_rollout": float(per_step[1:].mean()),
            f"{group}/nrmse_final": float(per_step[-1]),
        }

    def validate(self, state: Any) -> dict[str, float]:
        return self._errors(state, self.val, "val")

    def evaluate(self, state: Any) -> dict[str, float]:
        return self._errors(state, self.test, "eval")

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "architecture": str(self.p["architecture"]),
            "reference": {
                "kind": "solver",
                "name": f"Exponax {self.p['stepper']} stepper (ETDRK, spectral)",
                "detail": f"{self.p['test_samples']} test initial conditions, "
                f"{self.p['val_horizon']} steps",
            },
            "selection": "The model with the lowest rollout error on the validation trajectories "
            "is reported, and settings were judged on them; the test trajectories come from "
            "another random stream and were used for this evaluation only.",
        }
        if getattr(self, "_model", None) is not None:
            out["parameters"] = networks.count(self._model)
        return out

    def example_inputs(self) -> dict[str, Any]:
        return {"u": np.asarray(self.test[:4, 0])}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        import jax

        return {"u_next": jax.vmap(lambda u: self._step(state, u))(inputs["u"])}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        true = self.test[:2]
        pred = np.asarray(self._rollout(state, true))
        ref = np.asarray(true)
        t = np.arange(ref.shape[1]) * self.interval
        about = f"{self.p['stepper']} {self.dims}D: {self.p['architecture']} against Exponax"
        for i in range(min(2, ref.shape[0])):
            fields: dict[str, Any] = {}
            for c, name in enumerate(self.names):
                u, r = pred[i, :, c], ref[i, :, c]
                if self.dims == 1:  # a space-time image (x, t)
                    u, r = u.T, r.T
                fields |= {name: u, f"{name}_reference": r, f"{name}_error": np.abs(u - r)}
            title = f"{about}, test case {i}"
            if self.dims == 1:
                yield FieldSample(
                    f"rollout-{i}",
                    fields,
                    coords={"x": self.grid, "y": t},
                    meta={"time_axis": "y", "title": title},
                )
            else:
                yield FieldSample(
                    f"rollout-{i}",
                    fields,
                    times=t,
                    spacing=(self.extent / self.n,) * self.dims,
                    meta={"title": title, "fps": 15},
                )
