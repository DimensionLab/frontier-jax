# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""An inverse problem through the solver, XLB's ``differentiable_lbm`` example: find the
initial populations whose density, after a number of lattice steps, shows a target pattern.
The gradient comes from JAX reverse-mode differentiation through XLB's stepper."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample, LearnCase

from .lattice import grid_on, quiet, start

TARGETS = ("n_letter", "circle", "cross", "checkerboard")


def target_pattern(kind: str, n: int, coverage: float) -> np.ndarray:
    """A 0/1 pattern on an ``n x n`` grid (indexed ``[x, y]``): the letter N, a disc, a
    plus sign or a 4 x 4 checkerboard. ``coverage`` sets the size of the first three."""
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    margin = n // 10
    framed = (x >= margin) & (x < n - margin) & (y >= margin) & (y < n - margin)
    if kind == "circle":
        mask = (x - n // 2) ** 2 + (y - n // 2) ** 2 < coverage * n * n / np.pi
    elif kind == "cross":
        half = int(coverage * n / 2) // 2
        across = (np.abs(x - n // 2 + 0.5) < half) & (y >= margin) & (y < n - margin)
        upright = (np.abs(y - n // 2 + 0.5) < half) & (x >= margin) & (x < n - margin)
        mask = across | upright
    elif kind == "checkerboard":
        side = n // 4
        mask = ((x // side + y // side) % 2 == 0) & (x < 4 * side) & (y < 4 * side)
    elif kind == "n_letter":
        bar = int(n * coverage / 3)
        posts = (x < margin + bar) | (x >= n - margin - bar)
        diagonal = margin + ((n - 2 * margin) * (x - margin) / (n - 2 * margin)).astype(int)
        stroke = (y >= diagonal - bar // 2) & (y < diagonal + bar // 2)
        # upstream draws the stroke rising to the right; mirrored here so that it reads as N
        mask = (framed & (posts | stroke))[:, ::-1]
    else:
        raise ValueError(f"unknown target {kind!r} (known: {', '.join(TARGETS)})")
    return mask.astype(np.float32)


class DensityTarget(LearnCase):
    """Initial populations optimised so that the density after ``sim_steps`` lattice steps
    matches a pattern.

    Parameters: ``grid`` (nodes per side of the periodic square), ``reynolds`` (sets the
    viscosity with a reference velocity of 0.1 and the side as length), ``sim_steps``
    (lattice steps between the initial and the compared state), ``target`` (``n_letter``,
    ``circle``, ``cross`` or ``checkerboard``), ``coverage``, ``density_variation`` (the
    pattern spans densities ``1 -/+`` this), and the optimiser (upstream uses plain gradient
    descent with rate 1: ``optimiser: sgd``, ``learning_rate: 1.0``).

    The loss is the mean squared difference between the density, mapped to [0, 1] over the
    allowed range and clipped, and the pattern. After every update the populations are
    clipped to between 0.01 and 10 times their lattice weight, which keeps them positive.
    """

    trains_model: ClassVar[bool] = False
    defaults: ClassVar[Mapping[str, Any]] = {
        **LearnCase.defaults,
        "grid": 128,
        "reynolds": 100.0,
        "sim_steps": 50,
        "target": "n_letter",
        "coverage": 0.5,
        "density_variation": 0.1,
        "collision": "BGK",
        "steps": 150,
        "optimiser": "sgd",
        "learning_rate": 1.0,
        "log_every": 10,
        "eval_every": 50,
    }

    def build(self) -> None:
        import jax
        import jax.numpy as jnp
        from xlb.compute_backend import ComputeBackend
        from xlb.operator.equilibrium import QuadraticEquilibrium
        from xlb.operator.macroscopic import Macroscopic
        from xlb.operator.stepper import IncompressibleNavierStokesStepper

        p = self.p
        self.n = int(p["grid"])
        self.sim_steps = int(p["sim_steps"])
        self.variation = float(p["density_variation"])
        viscosity = 0.1 * self.n / float(p["reynolds"])
        self.omega = float(np.clip(1.0 / (3.0 * viscosity + 0.5), 0.5, 1.99))
        with quiet():
            self.lattice, self.policy = start(self.rt, "D2Q9")
            # the loss is evaluated whole on each device, so its grid lives on one
            self.grid = grid_on((self.n, self.n), _one_device(self.rt))
            common = {
                "velocity_set": self.lattice,
                "precision_policy": self.policy,
                "compute_backend": ComputeBackend.JAX,
            }
            self.macroscopic = Macroscopic(**common)
            equilibrium = QuadraticEquilibrium(**common)
            self.stepper = IncompressibleNavierStokesStepper(
                grid=self.grid, boundary_conditions=[], collision_type=str(p["collision"])
            )
            _, _, bc_mask, missing_mask = self.stepper.prepare_fields()
        dtype = self.policy.compute_precision.jax_dtype
        self.bc_mask, self.missing_mask = jnp.asarray(bc_mask), jnp.asarray(missing_mask)
        self.target = jnp.asarray(
            target_pattern(str(p["target"]), self.n, float(p["coverage"])), dtype=dtype
        )
        # start at the lower end of the density range: a blank frame
        rho = jnp.full((1, self.n, self.n), 1.0 - self.variation, dtype=dtype)
        self.f_start = equilibrium(rho, jnp.zeros((2, self.n, self.n), dtype=dtype))
        weights = jnp.asarray(self.lattice.w, dtype=dtype)[:, None, None]
        self.f_low, self.f_high = 0.01 * weights, 10.0 * weights
        self._final = jax.jit(lambda f: self.density(self.forward(f)))
        self._history = jax.jit(lambda f: (self.density(f), self.forward(f, record=True)))

    # -- the differentiable forward model ---------------------------------------------------

    def forward(self, f: Any, record: bool = False) -> Any:
        """The populations after ``sim_steps`` lattice steps (or, with ``record``, the
        density at every step)."""
        import jax

        def body(g: Any, index: Any) -> tuple[Any, Any]:
            _, g = self.stepper(g, g, self.bc_mask, self.missing_mask, self.omega, index)
            return g, (self.density(g) if record else None)

        last, seen = jax.lax.scan(body, f, jax.numpy.arange(self.sim_steps))
        return seen if record else last

    def density(self, f: Any) -> Any:
        """The density of ``f`` mapped to [0, 1] over the allowed range and clipped."""
        import jax.numpy as jnp

        rho, _ = self.macroscopic(f)
        low = 1.0 - self.variation
        return jnp.clip((rho[0] - low) / (2.0 * self.variation), 0.0, 1.0)

    # -- optimisation ------------------------------------------------------------------------

    def init(self, key: Any) -> Any:
        return {"f": self.f_start}

    def loss(self, state: Any, key: Any, data: Any = None) -> tuple[Any, dict[str, Any]]:
        import jax.numpy as jnp

        final = self.density(self.forward(state["f"]))
        return jnp.mean(jnp.square(final - self.target)), {}

    def project(self, trainable: Any) -> Any:
        import jax.numpy as jnp

        return {"f": jnp.clip(trainable["f"], self.f_low, self.f_high)}

    # -- results -----------------------------------------------------------------------------

    def evaluate(self, state: Any) -> dict[str, float]:
        final, target = np.asarray(self._final(state["f"])), np.asarray(self.target)
        diff = final - target
        return {
            "eval/rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(target)),
            "eval/mse": float(np.mean(diff**2)),
            "eval/max_abs": float(np.max(np.abs(diff))),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "architecture": "xlb IncompressibleNavierStokesStepper D2Q9 "
            f"{self.p['collision']}, differentiated through {self.sim_steps} steps",
            "grid": [self.n, self.n],
            "omega": self.omega,
            "design_variables": int(np.prod(self.f_start.shape)),
            "precision_policy": self.policy.name,
            "reference": {
                "kind": "dataset",
                "name": f"the {self.p['target']} pattern the density is asked to form",
                "detail": "a 0/1 pattern; the density is mapped to [0, 1] over "
                f"1 -/+ {self.variation:g} before the comparison",
            },
        }

    def example_inputs(self) -> dict[str, Any]:
        import jax.numpy as jnp

        from frontier_jax.runtime import parallel

        # placed like the optimised state: a compiled function takes all its arrays from
        # one set of devices
        return {"delta_f": parallel.replicate(self.rt, jnp.zeros_like(self.f_start))}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """The forward model from the optimised initial populations plus ``delta_f``
        ``(9, n, n)``: zeros reproduce the result, anything else is a perturbation of the
        initial condition. Returns the mapped density at the start and after ``sim_steps``."""
        f = state["f"] + inputs["delta_f"].astype(state["f"].dtype)
        return {"density": self.density(self.forward(f)), "density_initial": self.density(f)}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        start_density, seen = (np.asarray(a) for a in self._history(state["f"]))
        final, target = seen[-1], np.asarray(self.target)
        spacing = (1.0 / self.n, 1.0 / self.n)
        name = str(self.p["target"])
        yield FieldSample(
            "final",
            {
                "density": final,
                "density_reference": target,
                "density_error": np.abs(final - target),
                "initial_density": start_density,
            },
            spacing=spacing,
            meta={"title": f"Density after {self.sim_steps} steps against the {name} target"},
        )
        yield FieldSample(
            "evolution",
            {"density": np.concatenate([start_density[None], seen])},
            times=np.arange(self.sim_steps + 1, dtype=np.float64),
            spacing=spacing,
            meta={"title": "Density evolving into the target", "time_label": "step", "fps": 10},
        )


def _one_device(rt: Any) -> Any:
    """The runtime narrowed to its first device, for a grid that is not split."""
    import dataclasses

    return dataclasses.replace(rt, devices=rt.devices[:1]) if rt.parallel else rt
