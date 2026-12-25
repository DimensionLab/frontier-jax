# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""XLB's incompressible Navier-Stokes stepper as a Frontier simulation: what every flow
example shares (backend and precision, the grid on the run's devices, the compiled step,
monitored quantities, frames, inference and export)."""

from __future__ import annotations

import contextlib
import io
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample, SimulateCase

log = logging.getLogger(__name__)

VELOCITY_SETS = ("D2Q9", "D3Q19", "D3Q27")
COLLISIONS = ("BGK", "KBC", "SmagorinskyLESBGK")


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """XLB and Warp print while they set up (boundary ids, the Warp banner, the device
    summary). Inside this block that text goes to the debug log instead of the job log."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        yield
    text = buffer.getvalue().strip()
    if text:
        log.debug("%s", text)


def start(rt: Any, velocity_set: str) -> tuple[Any, Any]:
    """Select XLB's JAX backend, the velocity set and the precision of the run, and return
    ``(velocity set, precision policy)``.

    XLB keeps these in a process-wide default that operators read when they are built, so
    every case calls this at the start of its own build, builds its boundary conditions and
    steppers right after, and passes the result explicitly to what it builds later.
    ``float32`` runs use the policy ``FP32FP32``, ``float64`` runs ``FP64FP64``, which is
    also what the runtime has set JAX to.
    """
    import warp
    import xlb
    from xlb.compute_backend import ComputeBackend
    from xlb.operator.boundary_condition.boundary_condition_registry import (
        boundary_condition_registry,
    )
    from xlb.precision_policy import PrecisionPolicy

    if velocity_set not in VELOCITY_SETS:
        known = ", ".join(VELOCITY_SETS)
        raise ValueError(f"unknown velocity set {velocity_set!r} (known: {known})")
    # XLB imports Warp for its other backends and starts it once; nothing here runs on it
    warp.config.quiet = True
    policy = PrecisionPolicy.FP64FP64 if rt.precision == "float64" else PrecisionPolicy.FP32FP32
    lattice = getattr(xlb.velocity_set, velocity_set)(
        precision_policy=policy, compute_backend=ComputeBackend.JAX
    )
    xlb.init(
        velocity_set=lattice, default_backend=ComputeBackend.JAX, default_precision_policy=policy
    )
    # XLB numbers boundary conditions in the order a process creates them and writes the
    # numbers into the boundary mask (one byte, 254 and 255 reserved). A case's conditions
    # are numbered from 1 so that its mask, which is part of the checkpointed state, is the
    # same in every process that builds the case.
    boundary_condition_registry.next_id = 1
    return lattice, policy


def grid_on(shape: Sequence[int], rt: Any) -> Any:
    """XLB's JAX grid of ``shape`` on the devices of the run.

    XLB lays a grid over every device JAX can see and splits it along x. A Frontier run
    computes on the devices it was given (``rt.devices``): one of them for
    ``distribution: single``, all of them for ``distribution: devices``. With more than one
    device the first grid dimension must be a multiple of the device count.
    """
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P
    from xlb.compute_backend import ComputeBackend
    from xlb.grid import grid_factory

    shape = tuple(int(n) for n in shape)
    if rt.parallel and shape[0] % rt.count:
        raise ValueError(
            f"the first grid dimension ({shape[0]}) must be a multiple of the "
            f"{rt.count} devices the run is split across"
        )
    grid = grid_factory(shape, compute_backend=ComputeBackend.JAX)
    if tuple(np.ravel(grid.device_mesh)) != tuple(rt.devices):
        names = ("cardinality", "x", "y", "z")[: len(shape) + 1]
        grid.nDevices = rt.count
        grid.device_mesh = np.array(rt.devices).reshape((1, rt.count) + (1,) * (len(shape) - 1))
        grid.global_mesh = Mesh(grid.device_mesh, axis_names=names)
        grid.sharding = NamedSharding(grid.global_mesh, P(*names))
    return grid


def distribute_stepper(stepper: Any, grid: Any, lattice: Any) -> Any:
    """``stepper`` split along x across the devices of ``grid`` with XLB's own halo
    exchange (:mod:`xlb.distribute`). Streaming is the only operation that reaches across a
    device boundary: it runs per device and the populations that crossed are exchanged with
    ``ppermute``; collision and boundary conditions are local to a lattice site."""
    from xlb.distribute import distribute
    from xlb.distribute.distribute import distribute_operator
    from xlb.operator.boundary_condition.boundary_condition import ImplementationStep

    after_streaming = any(
        bc.implementation_step == ImplementationStep.STREAMING for bc in stepper.boundary_conditions
    )
    if after_streaming:
        return distribute(stepper, grid, lattice)
    # without boundary conditions after streaming XLB wraps the whole step, a route that
    # takes one array result; the stepper returns two buffers, so split its streaming here
    stepper.stream = distribute_operator(stepper.stream, grid, lattice)
    return stepper


class FlowCase(SimulateCase):
    """An XLB lattice Boltzmann flow marched from its initial state.

    A subclass gives the geometry (:meth:`grid_shape`), the relaxation rate
    (:meth:`relaxation`) and the boundary conditions (:meth:`boundary_conditions`), and may
    add a body force, an initial velocity and its own monitored quantities.

    Parameters every flow has: ``collision`` (``BGK``, ``KBC`` or ``SmagorinskyLESBGK``),
    ``steps``, ``log_every``, ``frame_every`` (frames of the film), ``frame_fields`` (which
    of :meth:`views` are kept per frame), ``predict_steps`` (lattice steps one call of the
    exported model advances), ``checkpoint_every``.

    The state is ``{"f", "bc_mask", "missing_mask"}``: the populations and XLB's two
    boundary masks. Velocities in metrics and fields are divided by :attr:`velocity_scale`.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **SimulateCase.defaults,
        "collision": "BGK",
        "frame_fields": [],
        "predict_steps": 1,
    }
    #: lattice of the example
    velocity_set: ClassVar[str] = "D2Q9"
    #: names of the velocity components in fields
    components: ClassVar[tuple[str, ...]] = ("u", "v", "w")

    # -- what a subclass states -------------------------------------------------------------

    def grid_shape(self) -> tuple[int, ...]:
        raise NotImplementedError

    def relaxation(self) -> float:
        """The relaxation rate omega = 1 / (3 nu + 1/2) in lattice units."""
        raise NotImplementedError

    def boundary_conditions(self, grid: Any) -> list[Any]:
        """XLB boundary conditions of the example, in the order the stepper applies them."""
        return []

    def force(self) -> Any:
        """A constant body force per lattice site, or None."""
        return None

    def start_velocity(self, key: Any) -> Any:
        """The velocity at step 0, ``(d, *grid)``; None starts from rest."""
        return None

    def monitor(self, state: Any, rho: Any, u: Any) -> dict[str, Any]:
        """Scalars of the example added to the monitored quantities."""
        return {}

    #: the velocity that fields and metrics are divided by (lid, inlet, friction velocity)
    velocity_scale: float = 1.0
    #: lattice steps per unit of the time shown in films
    time_scale: float = 1.0
    #: heads the films; kept short, the time or slice number is printed beside it
    title: str = "XLB flow"

    # -- building ---------------------------------------------------------------------------

    def _stepper(self) -> Any:
        from xlb.operator.stepper import IncompressibleNavierStokesStepper

        collision = str(self.p["collision"])
        if collision not in COLLISIONS:
            raise ValueError(f"unknown collision {collision!r} (known: {', '.join(COLLISIONS)})")
        if collision == "KBC" and self.velocity_set == "D3Q19":
            raise ValueError("XLB has the KBC collision for D2Q9 and D3Q27, not for D3Q19")
        return IncompressibleNavierStokesStepper(
            grid=self.grid,
            boundary_conditions=self.bcs,
            collision_type=collision,
            force_vector=self.force(),
        )

    def build(self) -> None:
        from xlb.compute_backend import ComputeBackend
        from xlb.operator.equilibrium import QuadraticEquilibrium
        from xlb.operator.macroscopic import Macroscopic

        with quiet():
            self.lattice, self.policy = start(self.rt, self.velocity_set)
            self.shape = tuple(int(n) for n in self.grid_shape())
            if len(self.shape) != self.lattice.d:
                raise ValueError(f"{self.velocity_set} needs a {self.lattice.d}D grid")
            self.grid = grid_on(self.shape, self.rt)
            self.omega = float(self.relaxation())
            if not 0.0 < self.omega < 2.0:
                raise ValueError(
                    f"relaxation rate {self.omega:.4f} is outside (0, 2): lower the Reynolds "
                    "number or the velocity, or refine the grid"
                )
            self.bcs = list(self.boundary_conditions(self.grid))
            common = {
                "velocity_set": self.lattice,
                "precision_policy": self.policy,
                "compute_backend": ComputeBackend.JAX,
            }
            self.macroscopic = Macroscopic(**common)
            self.equilibrium = QuadraticEquilibrium(**common)
            # one stepper stays on a single device: inference, export and evaluation
            self.local = self._stepper()
            f, _, bc_mask, missing_mask = self.local.prepare_fields()
            self.stepper = (
                distribute_stepper(self._stepper(), self.grid, self.lattice)
                if self.rt.parallel
                else self.local
            )
        self._start = {"f": f, "bc_mask": bc_mask, "missing_mask": missing_mask}
        self._views: Any = None

    # -- marching ---------------------------------------------------------------------------

    def initial(self, key: Any) -> Any:
        import jax
        import jax.numpy as jnp

        state = dict(self._start)
        u = self.start_velocity(key)
        if u is not None:
            dtype = self.policy.compute_precision.jax_dtype
            rho = jnp.ones((1, *self.shape), dtype=dtype)
            f = self.equilibrium(rho, jnp.asarray(u, dtype=dtype))
            state["f"] = jax.device_put(f.astype(state["f"].dtype), self.grid.sharding)
        return state

    def advance(self, stepper: Any, f: Any, state: Any, index: Any) -> Any:
        """``f`` one lattice step later. XLB's JAX stepper reads the populations from its
        first buffer and returns the new ones in its second, so one buffer is carried."""
        _, f_next = stepper(f, f, state["bc_mask"], state["missing_mask"], self.omega, index)
        return f_next

    def step(self, state: Any, index: Any) -> Any:
        return {**state, "f": self.advance(self.stepper, state["f"], state, index)}

    def macro(self, f: Any) -> tuple[Any, Any]:
        """``(rho (*grid), u (d, *grid))`` of the populations ``f``, u in lattice units."""
        rho, u = self.macroscopic(f)
        return rho[0], u

    def observe(self, state: Any) -> dict[str, Any]:
        import jax.numpy as jnp

        rho, u = self.macro(state["f"])
        speed2 = jnp.sum(u * u, axis=0)
        scale = self.velocity_scale
        return {
            "kinetic_energy": 0.5 * jnp.mean(speed2) / scale**2,
            "max_speed": jnp.sqrt(jnp.max(speed2)) / scale,
            "max_mach": jnp.sqrt(3.0 * jnp.max(speed2)),
            "mean_density": jnp.mean(rho),
            **self.monitor(state, rho, u),
        }

    def views(self, state: Any) -> dict[str, Any]:
        """Named scalar fields of ``state`` on the grid: the speed, the velocity components
        (divided by :attr:`velocity_scale`) and the density."""
        import jax.numpy as jnp

        rho, u = self.macro(state["f"])
        u = u / self.velocity_scale
        out = {"u_magnitude": jnp.sqrt(jnp.sum(u * u, axis=0))}
        for d in range(self.lattice.d):
            out[self.components[d]] = u[d]
        out["rho"] = rho
        return out

    def _viewed(self, state: Any) -> dict[str, np.ndarray]:
        import jax

        if self._views is None:
            self._views = jax.jit(self.views)
        seen = self._views(state)
        # a compiled function returns its dictionary sorted by name: put the speed first
        order = ["u_magnitude", *self.components[: self.lattice.d], "rho"]
        return {name: np.asarray(seen[name]) for name in [*order, *sorted(set(seen) - set(order))]}

    def frame(self, state: Any) -> dict[str, Any]:
        seen = self._viewed(state)
        wanted = [str(n) for n in self.p["frame_fields"]] or ["u_magnitude"]
        return {name: seen[name] for name in wanted if name in seen}

    def cells(self) -> int:
        return int(np.prod(self.shape))

    def spacing(self) -> tuple[float, ...]:
        """Grid spacing of the fields (the first grid dimension has length 1 by default)."""
        return (1.0 / self.shape[0],) * len(self.shape)

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        meta: dict[str, Any] = {"title": self.title, "fps": 12}
        if len(self.shape) == 3:
            meta["slice_axis"] = 1
        return (
            FieldSample(
                "rollout",
                frames,
                times=np.asarray(times, dtype=np.float64) / self.time_scale,
                spacing=self.spacing(),
                meta=meta,
            ),
        )

    def fields(self, state: Any) -> Iterable[FieldSample]:
        seen = self._viewed(state)
        if len(self.shape) == 2:
            meta = {"title": f"{self.title}: final state"}
            yield FieldSample("final", seen, spacing=self.spacing(), meta=meta)
            return
        # the volume, swept along the flow in films, and the plane through its middle
        yield FieldSample(
            "final", seen, spacing=self.spacing(), meta={"title": self.title, "slice_axis": 0}
        )
        middle = self.shape[1] // 2
        yield FieldSample(
            "midplane",
            {name: value[:, middle, :] for name, value in seen.items()},
            spacing=self.spacing()[:2],
            meta={"title": f"{self.title}: mid-plane y = {middle}"},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "architecture": f"xlb IncompressibleNavierStokesStepper {self.velocity_set} "
            f"{self.p['collision']}",
            "grid": list(self.shape),
            "omega": self.omega,
            "viscosity": (1.0 / self.omega - 0.5) / 3.0,
            "precision_policy": self.policy.name,
            "devices": self.rt.count,
        }

    # -- inference and export ---------------------------------------------------------------

    def example_inputs(self) -> dict[str, Any]:
        # the populations at rest, laid out over the devices of the run as the state is: a
        # compiled function takes all its arrays from one set of devices
        return {"f": self._start["f"]}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """The populations ``f (q, *grid)`` advanced ``predict_steps`` lattice steps, with
        the density and the velocity (lattice units) of the result."""
        import jax

        steps = max(1, int(self.p["predict_steps"]))
        f = inputs["f"].astype(self._start["f"].dtype)
        if steps == 1:
            f = self.advance(self.local, f, state, 0)
        else:
            f = jax.lax.fori_loop(0, steps, lambda i, g: self.advance(self.local, g, state, i), f)
        rho, u = self.macro(f)
        return {"f_next": f, "rho": rho, "u": u}
