# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""Any Exponax stepper as a simulation: one case for the whole solver showcase."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample, SimulateCase
from frontier_jax.runtime import parallel

#: steppers whose solution is known in closed form on the periodic box
_ANALYTIC = ("Advection", "Diffusion", "AdvectionDiffusion")


def _stepper_class(name: str) -> Any:
    import exponax as ex

    for home in (ex.stepper, ex.stepper.reaction, ex.stepper.generic):
        if hasattr(home, name):
            return getattr(home, name)
    raise ValueError(f"Exponax has no stepper {name!r}")


def initial_condition(spec: Mapping[str, Any], dims: int, n: int, extent: float, key: Any) -> Any:
    """An initial condition ``(channels, *grid)`` from its description."""
    import exponax as ex
    import jax.numpy as jnp

    kind = str(spec.get("kind", "fourier"))
    if kind == "sine":  # the showcase's product of a sine and a cosine
        grid = ex.make_grid(dims, extent, n)
        u = jnp.sin(2 * jnp.pi * grid[0:1] / extent)
        for d in range(1, dims):
            u = u * jnp.cos((d + 1) * 2 * jnp.pi * grid[d : d + 1] / extent)
        return u
    channels = int(spec.get("channels", 1))
    if kind == "fourier":
        one = ex.ic.RandomTruncatedFourierSeries(
            dims, cutoff=int(spec.get("cutoff", 5)), max_one=bool(spec.get("max_one", False))
        )
    elif kind == "gaussian_blobs":
        one = ex.ic.RandomGaussianBlobs(dims)
    elif kind == "diffused_noise":
        one = ex.ic.DiffusedNoise(dims, zero_mean=True, max_one=bool(spec.get("max_one", True)))
    elif kind == "random_field":
        one = ex.ic.GaussianRandomField(
            dims,
            powerlaw_exponent=float(spec.get("exponent", 3.0)),
            max_one=bool(spec.get("max_one", True)),
        )
    elif kind == "gray_scott":
        return ex.ic.RandomMultiChannelICGenerator(
            [ex.ic.RandomGaussianBlobs(dims, one_complement=True), ex.ic.RandomGaussianBlobs(dims)]
        )(n, key=key)
    else:
        raise ValueError(f"unknown initial condition {kind!r}")
    if "clamp" in spec:
        lo, hi = spec["clamp"]
        one = ex.ic.ClampingICGenerator(one, limits=(float(lo), float(hi)))
    if channels > 1:
        return ex.ic.RandomMultiChannelICGenerator([one] * channels)(n, key=key)
    return one(n, key=key) * float(spec.get("scale", 1.0))


def make_stepper(p: Mapping[str, Any], dt: float) -> Any:
    """The Exponax stepper that the parameters ``stepper``, ``dims``, ``domain_extent``,
    ``num_points``, ``stepper_args`` and ``substeps`` describe, with time step ``dt``."""
    import exponax as ex
    import jax.numpy as jnp

    args = {
        k: (jnp.asarray(v) if isinstance(v, (list, tuple)) else v)
        for k, v in dict(p["stepper_args"]).items()
    }
    stepper = _stepper_class(str(p["stepper"]))(
        int(p["dims"]), float(p["domain_extent"]), int(p["num_points"]), dt, **args
    )
    sub = int(p["substeps"])
    return ex.RepeatedStepper(stepper, sub) if sub > 1 else stepper


class Solver(SimulateCase):
    """An Exponax stepper marched from an initial condition.

    Parameters: ``stepper`` (class name in ``exponax.stepper`` or
    ``exponax.stepper.reaction``), ``dims``, ``domain_extent``, ``num_points``, ``dt``,
    ``stepper_args`` (keyword arguments of the stepper), ``initial`` (``kind`` of ``sine``,
    ``fourier``, ``gaussian_blobs``, ``diffused_noise``, ``random_field``, ``gray_scott`` and
    its options),
    ``warmup`` (steps before step 0, to reach the attractor), ``substeps`` (solver steps
    per recorded step), ``ensemble`` (independent initial conditions marched together and,
    on several GPUs, split across them), ``reference`` (``analytic``, ``half_step`` or
    ``none``) and ``reference_steps``.

    For a 3D velocity field (three channels) ``frame_fields`` may also name ``speed`` and
    ``q`` (the Q-criterion, which marks vortices); ``spectrum_range`` ``[k0, k1]`` fits the
    slope of the energy spectrum between two wavenumbers and compares it with Kolmogorov's
    -5/3. ``isosurface`` names the field whose surface at ``isosurface_percentile`` is
    filmed, painted with ``isosurface_colour``.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **SimulateCase.defaults,
        "stepper": "Advection",
        "dims": 2,
        "domain_extent": 1.0,
        "num_points": 100,
        "dt": 0.01,
        "stepper_args": {},
        "initial": {"kind": "sine"},
        "warmup": 0,
        "substeps": 1,
        "ensemble": 1,
        "steps": 40,
        "log_every": 10,
        "frame_every": 1,
        "reference": "half_step",
        "reference_steps": 40,
        "predict_steps": 1,
        "channel_names": [],
        "frame_fields": [],
        "spectrum_range": [],
        "spectrum_samples": 1,
    }

    def build(self) -> None:
        import exponax as ex
        import jax

        p = self.p
        self.dims, self.n = int(p["dims"]), int(p["num_points"])
        self.extent = float(p["domain_extent"])
        self.members = max(1, int(p["ensemble"]))
        if self.rt.parallel and self.members % self.rt.count:
            self.members += self.rt.count - self.members % self.rt.count
        self.stepper = make_stepper(p, float(p["dt"]))
        keys = jax.random.split(jax.random.PRNGKey(self.seed()), self.members)
        u0 = jax.vmap(lambda k: initial_condition(p["initial"], self.dims, self.n, self.extent, k))(
            keys
        )
        if int(p["warmup"]):
            u0 = jax.jit(jax.vmap(ex.repeat(self.stepper, int(p["warmup"]))))(u0)
        self.u0 = u0.astype(self.rt.dtype)
        self._advance = parallel.map_batch(self.rt, self.stepper)
        names = list(p["channel_names"]) or (
            ["u"] if self.u0.shape[1] == 1 else [f"u{i}" for i in range(self.u0.shape[1])]
        )
        self.names = names[: self.u0.shape[1]]
        self._reference: np.ndarray | None = None

    # -- marching --------------------------------------------------------------------------

    def initial(self, key: Any) -> Any:
        return parallel.shard(self.rt, self.u0)

    def step(self, state: Any, index: Any) -> Any:
        return self._advance(state)

    def observe(self, state: Any) -> dict[str, Any]:
        import jax.numpy as jnp

        return {
            "mean_square": jnp.mean(jnp.square(state)),
            "max_abs": jnp.max(jnp.abs(state)),
            "mean": jnp.mean(state),
        }

    def frame(self, state: Any) -> dict[str, Any]:
        wanted = [str(n) for n in self.p["frame_fields"]]
        if not wanted:
            return {name: state[0, c] for c, name in enumerate(self.names)}
        import jax.numpy as jnp

        from frontier_jax.volume import q_criterion

        u = state[0]
        made: dict[str, Any] = {name: lambda c=c: u[c] for c, name in enumerate(self.names)}
        if u.shape[0] == 3 and self.dims == 3:
            made["speed"] = lambda: jnp.sqrt(jnp.sum(jnp.square(u), axis=0))
            made["q"] = lambda: q_criterion(u, (self.extent / self.n,) * 3, (True,) * 3)
        unknown = [n for n in wanted if n not in made]
        if unknown:
            raise ValueError(f"unknown frame field {unknown[0]!r} (known: {', '.join(made)})")
        # half precision: hundreds of volumes stay in memory until they are filmed
        return {n: made[n]().astype(jnp.float16) for n in wanted}

    def cells(self) -> int:
        return self.members * self.n**self.dims * int(self.p["substeps"])

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        spacing = (self.extent / self.n,) * self.dims
        points = " x ".join([str(self.n)] * self.dims)
        title = f"Exponax {self.p['stepper']} {self.dims}D, {points} points"
        return (
            FieldSample(
                "rollout",
                frames,
                times=np.asarray(times) * int(self.p["substeps"]),
                spacing=spacing,
                meta={"title": title, "fps": 20},
            ),
        )

    def volumes(self, frames: dict[str, list[Any]], steps: Any) -> Iterable[Any]:
        if self.dims != 3:
            return
        from frontier_jax.volume import VolumeFilm

        name = str(self.p.get("isosurface") or self.names[0])
        if name not in frames:
            return
        volumes = frames[name]
        last = np.asarray(volumes[-1], dtype=np.float32)
        level = float(np.percentile(last, float(self.p.get("isosurface_percentile", 80))))
        paint = frames.get(str(self.p.get("isosurface_colour") or name), volumes)
        seen = np.asarray(paint[-1], dtype=np.float32)
        z = np.broadcast_to(np.linspace(0.0, 1.0, self.n, dtype=np.float32), last.shape)
        own = paint is volumes  # its own value is constant on the surface: paint the height
        t = np.asarray(steps) * float(self.p["dt"]) * int(self.p["substeps"])
        yield VolumeFilm(
            name=f"isosurface-{name}",
            count=len(volumes),
            volume=lambda i: np.asarray(volumes[i], np.float32),
            level=level,
            size=(1.0, 1.0, 1.0),
            colour=(lambda i: z) if own else (lambda i: np.asarray(paint[i], np.float32)),
            limits=(0.0, 1.0)
            if own
            else (float(np.percentile(seen, 1)), float(np.percentile(seen, 99))),
            title=str(self.p.get("film_title") or f"{self.p['stepper']}: {name} = {level:.2g}"),
            subtitle="Exponax: a classical spectral solver in JAX, not a trained model",
            label="height in the box" if own else str(self.p.get("isosurface_colour")),
            clock=lambda i: f"t = {t[i]:.4g}",
            cmap="plasma" if own else "turbo",
            elevation=26.0,
            zoom=0.64,
            fps=20,
        )

    # -- reference -------------------------------------------------------------------------

    def _exact(self, u0: np.ndarray, t: float) -> np.ndarray:
        """Advection and diffusion of ``u0 (C, *grid)`` for time ``t``, in Fourier space."""
        args = dict(self.p["stepper_args"])
        k1 = 2 * np.pi * np.fft.fftfreq(self.n, d=self.extent / self.n)
        ks = np.meshgrid(*([k1] * self.dims), indexing="ij")
        velocity = np.broadcast_to(np.asarray(args.get("velocity", 0.0), float), (self.dims,))
        nu = np.asarray(args.get("diffusivity", 0.0), float)
        if str(self.p["stepper"]) == "Advection":
            nu = np.zeros(())
        if str(self.p["stepper"]) == "Diffusion":
            velocity = np.zeros(self.dims)
        phase = sum(-1j * velocity[d] * ks[d] for d in range(self.dims))
        if nu.ndim == 2:
            decay = -sum(
                nu[a, b] * ks[a] * ks[b] for a in range(self.dims) for b in range(self.dims)
            )
        else:
            nus = np.broadcast_to(nu, (self.dims,))
            decay = -sum(nus[d] * ks[d] ** 2 for d in range(self.dims))
        axes = tuple(range(1, self.dims + 1))
        return np.fft.ifftn(
            np.fft.fftn(u0, axes=axes) * np.exp((phase + decay) * t), axes=axes
        ).real

    def reference(self, steps: int) -> tuple[np.ndarray, str] | None:
        """Member 0 after ``steps`` recorded steps by the reference, and what it is."""
        import exponax as ex
        import jax

        kind = str(self.p["reference"])
        dt = float(self.p["dt"]) * int(self.p["substeps"])
        u0 = np.asarray(self.u0[0], dtype=np.float64)
        if kind == "analytic":
            if str(self.p["stepper"]) not in _ANALYTIC:
                raise ValueError(f"no closed-form solution for {self.p['stepper']}")
            return self._exact(u0, dt * steps), "closed-form solution in Fourier space"
        if kind == "half_step":
            fine = make_stepper(self.p, float(self.p["dt"]) / 2)
            out = jax.jit(ex.repeat(fine, 2 * steps))(self.u0[0])
            return np.asarray(out), "the same stepper at half the time step"
        return None

    def evaluate(self, state: Any) -> dict[str, float]:
        import exponax as ex
        import jax

        steps = min(int(self.p["steps"]), int(self.p["reference_steps"]))
        out = self._spectrum(state)
        got = self.reference(steps)
        if got is None:
            return out
        ref, _ = got
        if steps == int(self.p["steps"]):
            mine = np.asarray(state[0])
        else:
            mine = np.asarray(jax.jit(ex.repeat(self.stepper, steps))(self.u0[0]))
        self._reference = ref
        self._mine = mine
        err = float(np.linalg.norm(mine - ref) / max(np.linalg.norm(ref), 1e-30))
        return {"eval/rel_l2": err, "eval/reference_steps": float(steps), **out}

    def _spectrum(self, state: Any) -> dict[str, float]:
        """Slope of the energy spectrum over ``spectrum_range``, from ``spectrum_samples``
        states ten steps apart, the first of them ``state``."""
        if len(self.p["spectrum_range"]) != 2:
            return {}
        import equinox as eqx
        import exponax as ex
        import jax

        # one state is noisy at the few largest scales: average it with states that follow
        ahead = ex.repeat(self.stepper, 10)
        onward = eqx.filter_jit(jax.vmap(ahead))
        spectra = []
        for _ in range(max(1, int(self.p["spectrum_samples"]))):
            spectra.append(np.mean([np.asarray(ex.get_spectrum(u)).sum(0) for u in state], axis=0))
            state = onward(state)
        energy = np.mean(spectra, axis=0)
        k0, k1 = (int(k) for k in self.p["spectrum_range"])
        k = np.arange(k0, k1 + 1)
        slope = float(np.polyfit(np.log(k), np.log(energy[k0 : k1 + 1]), 1)[0])
        return {
            "eval/spectral_slope": slope,
            "eval/spectral_slope_err": abs(slope + 5.0 / 3.0),
        }

    def describe(self) -> dict[str, Any]:
        kind = str(self.p["reference"])
        return {
            "architecture": f"exponax.stepper.{self.p['stepper']}",
            "grid": [self.n] * self.dims,
            "ensemble": self.members,
            "reference": {
                "kind": "analytic" if kind == "analytic" else "solver",
                "name": "closed-form solution in Fourier space"
                if kind == "analytic"
                else "the same Exponax stepper at half the time step",
            },
        }

    # -- inference, export, views ----------------------------------------------------------

    def example_inputs(self) -> dict[str, Any]:
        return {"u": np.asarray(self.u0[0])}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        import exponax as ex

        steps = int(self.p["predict_steps"])
        fn = self.stepper if steps == 1 else ex.repeat(self.stepper, steps)
        return {"u_next": fn(inputs["u"])}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        if self._reference is None:
            return ()
        spacing = (self.extent / self.n,) * self.dims
        out: dict[str, Any] = {}
        for c, name in enumerate(self.names):
            out[name] = self._mine[c]
            out[f"{name}_reference"] = self._reference[c]
            out[f"{name}_error"] = np.abs(self._mine[c] - self._reference[c])
        title = f"Exponax {self.p['stepper']} against its reference"
        return (FieldSample("final", out, spacing=spacing, meta={"title": title}),)
