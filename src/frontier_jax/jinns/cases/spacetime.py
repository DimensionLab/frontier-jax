# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""PINNs for 1D time-dependent PDEs with jinns' own dynamic losses: viscous Burgers
(forward, or inverse for the viscosity) and Fisher-KPP on a bounded domain."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample

from .base import JinnsCase, cached, mlp, relative_l2

EQUATIONS = ("burgers", "fisher_kpp")


def cole_hopf(x: np.ndarray, t: np.ndarray, viscosity: float, nodes: int = 100) -> np.ndarray:
    """``u`` of ``u_t + u u_x = nu u_xx`` on ``[-1, 1]`` with ``u(x, 0) = -sin(pi x)`` and
    ``u(-1, t) = u(1, t) = 0`` at the points ``(x, t)`` (arrays that broadcast): the
    Cole-Hopf solution, its integrals by Gauss-Hermite quadrature (Basdevant et al.,
    Computers & Fluids 14, 1986)."""
    z, w = np.polynomial.hermite.hermgauss(nodes)
    x = np.asarray(x, np.float64)[..., None]
    t = np.asarray(t, np.float64)[..., None]
    y = x - 2.0 * np.sqrt(viscosity * np.maximum(t, 1e-300)) * z
    # the solution is a ratio, so the weight may be scaled to stay below one
    f = np.exp(-(np.cos(np.pi * y) + 1.0) / (2.0 * np.pi * viscosity))
    return -np.sum(w * np.sin(np.pi * y) * f, -1) / np.sum(w * f, -1)


def burgers_exact(x: np.ndarray, t: np.ndarray, viscosity: float) -> np.ndarray:
    """The Cole-Hopf solution on the grid ``x`` by ``t``, shape ``(len(x), len(t))``."""
    return cole_hopf(np.asarray(x)[:, None], np.asarray(t)[None, :], viscosity)


def fisher_kpp_reference(
    x: np.ndarray,
    t: np.ndarray,
    *,
    diffusion: float,
    growth: float,
    competition: float,
    width: float,
    boundary: str,
    refine: int = 8,
) -> np.ndarray:
    """``u(x, t)`` of ``u_t = D u_xx + u (r - g u)`` from a Gaussian of standard deviation
    ``width``: second-order finite differences on a grid ``refine`` times finer than ``x``,
    integrated in time by SciPy's BDF to tight tolerances. Shape ``(len(x), len(t))``."""
    from scipy.integrate import solve_ivp
    from scipy.sparse import diags

    n = (len(x) - 1) * refine + 1
    fine = np.linspace(x[0], x[-1], n)
    dx = fine[1] - fine[0]
    start = np.exp(-0.5 * (fine / width) ** 2) / (width * np.sqrt(2.0 * np.pi))
    dirichlet = boundary == "dirichlet"

    def rhs(_: float, v: np.ndarray) -> np.ndarray:
        if dirichlet:
            full = np.concatenate([[0.0], v, [0.0]])
        else:  # zero normal derivative: mirror the neighbour
            full = np.concatenate([[v[1]], v, [v[-2]]])
        lap = (full[2:] - 2.0 * full[1:-1] + full[:-2]) / dx**2
        return diffusion * lap + v * (growth - competition * v)

    y0 = start[1:-1] if dirichlet else start
    offsets: Any = [-1, 0, 1]
    pattern = diags([1, 1, 1], offsets, shape=(y0.size, y0.size))
    solved = solve_ivp(
        rhs,
        (float(t[0]), float(t[-1])),
        y0,
        t_eval=np.asarray(t, np.float64),
        method="BDF",
        jac_sparsity=pattern,
        rtol=1e-8,
        atol=1e-10,
    )
    if not solved.success:
        raise RuntimeError(f"the Fisher-KPP reference solve failed: {solved.message}")
    out = np.zeros((n, len(t)))
    if dirichlet:
        out[1:-1] = solved.y
    else:
        out[:] = solved.y
    return out[::refine]


class SpaceTime1D(JinnsCase):
    """A PINN ``u(t, x)`` for a 1D time-dependent PDE on ``[-1, 1] x [0, t_max]``.

    ``equation``:

    ``burgers``
        ``u_t + u u_x = viscosity * u_xx``, ``u(x, 0) = -sin(pi x)``, ``u = 0`` at both
        ends (``jinns.loss.BurgersEquation``). The reference is the closed-form Cole-Hopf
        solution. With ``estimate_viscosity`` the viscosity starts at ``initial_viscosity``
        and is recovered from ``observations`` noisy samples of the reference.
    ``fisher_kpp``
        ``u_t = diffusion * u_xx + u (growth - competition * u)`` from a Gaussian of
        standard deviation ``initial_width`` (``jinns.loss.FisherKPP``), with ``boundary``
        ``dirichlet`` or ``neumann``. The reference is a finite-difference solve.

    The network takes time scaled to ``[0, 1]``, as jinns' dynamic losses expect.
    Collocation: ``points`` in the domain, ``boundary_points`` and ``initial_points``, of
    which every step takes ``batch``, ``boundary_batch`` and ``initial_batch`` (``0`` takes
    them all). ``weights`` are jinns' loss weights; ``grid`` is ``[nx, nt]`` of the
    evaluation grid.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **JinnsCase.defaults,
        "equation": "burgers",
        "t_max": 1.0,
        "viscosity": 0.01 / np.pi,
        "estimate_viscosity": False,
        "initial_viscosity": 0.05,
        "observations": 0,
        "observation_noise": 0.01,
        "observation_batch": 256,
        "diffusion": 1.0,
        "growth": 3.0,
        "competition": 3.0,
        "initial_width": 0.2,
        "boundary": "dirichlet",
        "width": 32,
        "depth": 4,
        "points": 8192,
        "boundary_points": 2048,
        "initial_points": 2048,
        "batch": 2048,
        "boundary_batch": 256,
        "initial_batch": 256,
        "weights": {"dyn_loss": 1.0, "initial_condition": 1.0, "boundary_loss": 1.0},
        "grid": [256, 101],
    }

    def _inverse(self) -> bool:
        return self.p["equation"] == "burgers" and bool(self.p["estimate_viscosity"])

    def _grid(self) -> tuple[np.ndarray, np.ndarray]:
        nx, nt = (int(v) for v in self.p["grid"])
        return np.linspace(-1.0, 1.0, nx), np.linspace(0.0, float(self.p["t_max"]), nt)

    def _solve_reference(self) -> dict[str, np.ndarray]:
        p = self.p
        x, t = self._grid()
        if p["equation"] == "burgers":
            return {"u": burgers_exact(x, t, float(p["viscosity"]))}
        return {
            "u": fisher_kpp_reference(
                x,
                t,
                diffusion=float(p["diffusion"]),
                growth=float(p["growth"]),
                competition=float(p["competition"]),
                width=float(p["initial_width"]),
                boundary=str(p["boundary"]),
            )
        }

    def _reference_settings(self) -> dict[str, Any]:
        p = self.p
        names = ("equation", "t_max", "grid")
        names += (
            ("viscosity",)
            if p["equation"] == "burgers"
            else ("diffusion", "growth", "competition", "initial_width", "boundary")
        )
        return {k: p[k] for k in names}

    def prepare(self) -> None:
        if self.p["equation"] not in EQUATIONS:
            raise ValueError(
                f"unknown equation {self.p['equation']!r} (known: {', '.join(EQUATIONS)})"
            )
        cached(self.data_dir, "reference", self._reference_settings(), self._solve_reference)

    def reference(self) -> None:
        self.x, self.t = self._grid()
        self.u_ref = cached(
            self.data_dir, "reference", self._reference_settings(), self._solve_reference
        )["u"]
        tt, xx = np.meshgrid(self.t / float(self.p["t_max"]), self.x, indexing="ij")
        self.grid_points = np.stack([tt.ravel(), xx.ravel()], -1)  # (nt * nx, 2), time first

    # -- the jinns problem -----------------------------------------------------------------

    def network(self, key: Any) -> tuple[Any, Any]:
        p = self.p
        return self.jinns.nn.PINN_MLP.create(
            key=key,
            eqx_list=mlp(2, 1, int(p["width"]), int(p["depth"]), str(p["activation"])),
            eq_type="PDENonStatio",
        )

    def equation_parameters(self) -> dict[str, Any]:
        import jax.numpy as jnp

        p, dtype = self.p, self.rt.dtype
        if p["equation"] == "burgers":
            start = p["initial_viscosity"] if self._inverse() else p["viscosity"]
            return {"nu": jnp.asarray(float(start), dtype)}
        return {
            "D": jnp.asarray([float(p["diffusion"])], dtype),
            "r": jnp.asarray([float(p["growth"])], dtype),
            "g": jnp.asarray([float(p["competition"])], dtype),
        }

    def estimated(self) -> Sequence[str]:
        return ("nu",) if self._inverse() else ()

    def _initial(self) -> Any:
        import jax.numpy as jnp
        from jax.scipy.stats import norm

        if self.p["equation"] == "burgers":
            return lambda x: -jnp.sin(jnp.pi * x)
        width = float(self.p["initial_width"])
        return lambda x: jnp.squeeze(norm.pdf(x, loc=0.0, scale=width))

    def objective(self, params: Any) -> Any:
        jinns, p = self.jinns, self.p
        t_max = float(p["t_max"])
        weights = dict(p["weights"])
        keys = None
        if p["equation"] == "burgers":
            dynamic = jinns.loss.BurgersEquation(Tmax=t_max)
            boundary: Any = jinns.loss.Dirichlet()
            if int(p["observations"]) > 0:
                weights.setdefault("observations", 1.0)
            else:
                weights.pop("observations", None)
            if self._inverse():
                keys = jinns.parameters.DerivativeKeysPDENonStatio.from_str(
                    dyn_loss=jinns.parameters.Params(nn_params=True, eq_params={"nu": True}),
                    boundary_loss="nn_params",
                    initial_condition="nn_params",
                    observations="nn_params",
                    params=params,
                )
        else:
            weights.pop("observations", None)
            dynamic = jinns.loss.FisherKPP(Tmax=t_max)
            boundary = (
                jinns.loss.Neumann() if p["boundary"] == "neumann" else jinns.loss.Dirichlet()
            )
        return jinns.loss.LossPDENonStatio(
            u=self.u,
            loss_weights=jinns.loss.LossWeightsPDENonStatio(**weights),
            dynamic_loss=dynamic,
            boundary_condition=boundary,
            initial_condition_fun=self._initial(),
            derivative_keys=keys,
            params=params,
        )

    def generators(self, key: Any) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp

        jinns, p = self.jinns, self.p
        points_key, observed_key = jax.random.split(key)
        points = jinns.data.CubicMeshPDENonStatio(
            key=points_key,
            n=int(p["points"]),
            nb=int(p["boundary_points"]),
            ni=int(p["initial_points"]),
            domain_batch_size=int(p["batch"]) or None,
            border_batch_size=int(p["boundary_batch"]) or None,
            initial_batch_size=int(p["initial_batch"]) or None,
            dim=1,
            min_pts=(-1.0,),
            max_pts=(1.0,),
            tmin=0.0,
            tmax=1.0,
            method=str(p["sampling"]),
        )
        count = int(p["observations"])
        if p["equation"] != "burgers" or count <= 0:
            return points, None
        rng = np.random.default_rng(self.seed())
        t = rng.uniform(0.0, float(p["t_max"]), count)
        x = rng.uniform(-1.0, 1.0, count)
        values = cole_hopf(x, t, float(p["viscosity"]))
        values = values + float(p["observation_noise"]) * rng.standard_normal(count)
        inputs = np.stack([t / float(p["t_max"]), x], -1)
        observed = jinns.data.DataGeneratorObservations(
            key=observed_key,
            obs_batch_size=min(int(p["observation_batch"]), count) or None,
            observed_pinn_in=jnp.asarray(inputs, self.rt.dtype),
            observed_values=jnp.asarray(values[:, None], self.rt.dtype),
        )
        return points, observed

    def monitored(self, state: Any) -> dict[str, Any]:
        return {"viscosity": state.eq_params.nu} if self._inverse() else {}

    # -- results ---------------------------------------------------------------------------

    def _field(self, state: Any) -> np.ndarray:
        nx, nt = len(self.x), len(self.t)
        return self.on_points(state, self.grid_points)[:, 0].reshape(nt, nx).T  # (x, t)

    def evaluate(self, state: Any) -> dict[str, float]:
        u = self._field(state)
        out = {
            "eval/rel_l2": relative_l2(u, self.u_ref),
            "eval/max_abs": float(np.max(np.abs(u - self.u_ref))),
            "eval/rel_l2_final_time": relative_l2(u[:, -1], self.u_ref[:, -1]),
        }
        if self._inverse():
            true = float(self.p["viscosity"])
            found = float(np.asarray(state.eq_params.nu))
            out["eval/viscosity"] = found
            out["eval/viscosity_rel_err"] = abs(found - true) / true
        return out

    def example_inputs(self) -> dict[str, Any]:
        t_max = float(self.p["t_max"])
        return {
            "t": self.floating(self.grid_points[:, 0] * t_max),
            "x": self.floating(self.grid_points[:, 1]),
        }

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        import jax.numpy as jnp

        scaled = jnp.stack([inputs["t"] / float(self.p["t_max"]), inputs["x"]], -1)
        return {"u": self.apply(state, scaled)[:, 0]}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        u = self._field(state)
        name = "Burgers 1D" if self.p["equation"] == "burgers" else "Fisher-KPP 1D"
        yield FieldSample(
            "solution",
            {"u": u, "u_reference": self.u_ref, "u_error": np.abs(u - self.u_ref)},
            coords={"x": self.x, "y": self.t},
            meta={"time_axis": "y", "title": f"{name}: jinns PINN against the reference"},
        )

    def describe(self) -> dict[str, Any]:
        if self.p["equation"] == "burgers":
            reference = {
                "kind": "analytic",
                "name": "Cole-Hopf solution, Gauss-Hermite quadrature with 100 nodes",
                "detail": "Basdevant et al., Computers & Fluids 14 (1986)",
            }
        else:
            reference = {
                "kind": "solver",
                "name": "second-order finite differences, SciPy BDF in time",
                "detail": "grid 8 times finer than the evaluation grid, rtol 1e-8",
            }
        return {**self.about(), "equation": self.p["equation"], "reference": reference}
