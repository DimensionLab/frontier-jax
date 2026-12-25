# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""A PINN for the generalised Lotka-Volterra system (jinns' ODE example), against a SciPy
solve of the same system."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample

from .base import JinnsCase, cached, mlp, relative_l2


def lotka_volterra_reference(
    t: np.ndarray,
    start: np.ndarray,
    growth: np.ndarray,
    capacity: np.ndarray,
    interactions: np.ndarray,
) -> np.ndarray:
    """Populations at the times ``t``, shape ``(len(t), species)``: the system
    ``N_i' = N_i (growth_i - sum_j interactions_ij N_j - capacity_i sum_j N_j)`` integrated
    in its logarithm by SciPy's LSODA to tight tolerances."""
    from scipy.integrate import solve_ivp

    def rhs(_: float, log_n: np.ndarray) -> np.ndarray:
        n = np.exp(log_n)
        return growth - interactions @ n - capacity * n.sum()

    solved = solve_ivp(
        rhs,
        (float(t[0]), float(t[-1])),
        np.log(start),
        t_eval=t,
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
    )
    if not solved.success:
        raise RuntimeError(f"the Lotka-Volterra reference solve failed: {solved.message}")
    return np.exp(solved.y.T)


class LotkaVolterra(JinnsCase):
    """A PINN ``t -> (N_1, ..., N_S)`` for interacting populations over ``[0, t_max]``
    (``jinns.loss.GeneralizedLotkaVolterra``, written for the logarithm of the
    populations; the network ends in an exponential so they stay positive).

    Parameters: ``initial`` populations, ``growth_rates``, ``carrying_capacities`` and the
    ``interactions`` matrix (row ``i`` multiplies the populations in equation ``i``),
    ``t_max``; ``points`` collocation times of which every step takes ``batch`` (0: all);
    ``weights`` (jinns scales nothing by itself: the initial condition is weighted by
    ``t_max`` in jinns' own Adam run of this example); ``grid`` evaluation times.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **JinnsCase.defaults,
        "initial": [10.0, 7.0, 4.0],
        "growth_rates": [0.1, 0.5, 0.8],
        "carrying_capacities": [0.04, 0.02, 0.02],
        "interactions": [[0.0, -0.001, -0.001], [-0.001, 0.0, -0.001], [-0.001, -0.001, 0.0]],
        "t_max": 20.0,
        "width": 25,
        "depth": 2,
        "points": 1000,
        "batch": 0,
        "weights": {"dyn_loss": 1.0, "initial_condition": 20.0},
        "grid": 401,
        "steps": 25000,
        "learning_rate": 1e-3,
        "schedule": "exponential",
        "decay_steps": 2500,
        "decay_rate": 0.8,
        "log_every": 250,
        "eval_every": 2500,
    }

    def _arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.p
        start = np.asarray(p["initial"], np.float64)
        growth = np.asarray(p["growth_rates"], np.float64)
        capacity = np.asarray(p["carrying_capacities"], np.float64)
        interactions = np.asarray(p["interactions"], np.float64)
        species = start.size
        if growth.shape != (species,) or capacity.shape != (species,):
            raise ValueError("growth_rates and carrying_capacities need one value per population")
        if interactions.shape != (species, species):
            raise ValueError(f"interactions must be a {species} x {species} matrix")
        return start, growth, capacity, interactions

    def _times(self) -> np.ndarray:
        return np.linspace(0.0, float(self.p["t_max"]), int(self.p["grid"]))

    def _settings(self) -> dict[str, Any]:
        names = ("initial", "growth_rates", "carrying_capacities", "interactions", "t_max", "grid")
        return {k: self.p[k] for k in names}

    def _solve(self) -> dict[str, np.ndarray]:
        return {"n": lotka_volterra_reference(self._times(), *self._arrays())}

    def prepare(self) -> None:
        cached(self.data_dir, "lotka-volterra", self._settings(), self._solve)

    def reference(self) -> None:
        self.t = self._times()
        self.n_ref = cached(self.data_dir, "lotka-volterra", self._settings(), self._solve)["n"]
        self.species = self.n_ref.shape[1]

    # -- the jinns problem -----------------------------------------------------------------

    def network(self, key: Any) -> tuple[Any, Any]:
        import jax.numpy as jnp

        p = self.p
        layers = mlp(
            1, len(p["initial"]), int(p["width"]), int(p["depth"]), str(p["activation"]), jnp.exp
        )
        return self.jinns.nn.PINN_MLP.create(key=key, eqx_list=layers, eq_type="ODE")

    def equation_parameters(self) -> dict[str, Any]:
        import jax.numpy as jnp

        _, growth, capacity, interactions = self._arrays()
        dtype = self.rt.dtype
        return {
            "carrying_capacities": jnp.asarray(capacity, dtype),
            "growth_rates": jnp.asarray(growth, dtype),
            "interactions": tuple(jnp.asarray(row, dtype) for row in interactions),
        }

    def objective(self, params: Any) -> Any:
        import jax.numpy as jnp

        jinns = self.jinns
        start = jnp.asarray(self._arrays()[0], self.rt.dtype)
        return jinns.loss.LossODE(
            u=self.u,
            loss_weights=jinns.loss.LossWeightsODE(**dict(self.p["weights"])),
            dynamic_loss=jinns.loss.GeneralizedLotkaVolterra(Tmax=float(self.p["t_max"])),
            initial_condition=(0.0, start),
            params=params,
        )

    def generators(self, key: Any) -> tuple[Any, Any]:
        p = self.p
        points = self.jinns.data.DataGeneratorODE(
            key=key,
            nt=int(p["points"]),
            tmin=0.0,
            tmax=1.0,
            temporal_batch_size=int(p["batch"]) or None,
            method=str(p["sampling"]),
        )
        return points, None

    # -- results ---------------------------------------------------------------------------

    def _populations(self, state: Any) -> np.ndarray:
        return self.on_points(state, (self.t / float(self.p["t_max"]))[:, None])

    def evaluate(self, state: Any) -> dict[str, float]:
        n = self._populations(state)
        out = {
            "eval/rel_l2": relative_l2(n, self.n_ref),
            "eval/max_abs": float(np.max(np.abs(n - self.n_ref))),
        }
        for i in range(self.species):
            out[f"eval/rel_l2_n{i + 1}"] = relative_l2(n[:, i], self.n_ref[:, i])
        return out

    def example_inputs(self) -> dict[str, Any]:
        return {"t": self.floating(self.t)}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        scaled = (inputs["t"] / float(self.p["t_max"]))[:, None]
        return {"populations": self.apply(state, scaled)}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        n = self._populations(state)
        fields: dict[str, Any] = {}
        for i in range(self.species):
            name = f"N{i + 1}"
            fields[name] = n[:, i]
            fields[f"{name}_reference"] = self.n_ref[:, i]
            fields[f"{name}_error"] = np.abs(n[:, i] - self.n_ref[:, i])
        yield FieldSample(
            "populations",
            fields,
            coords={"x": self.t},
            meta={"title": "Generalised Lotka-Volterra: jinns PINN against the SciPy solve"},
        )

    def describe(self) -> dict[str, Any]:
        return {
            **self.about(),
            "species": self.species,
            "reference": {
                "kind": "solver",
                "name": "SciPy solve_ivp (LSODA) on the logarithm of the populations",
                "detail": "rtol 1e-10, atol 1e-12",
            },
        }
