# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""What a framework adapter writes for one example.

A :class:`Case` states an example in the terms the shared runtime understands. There are
two kinds:

:class:`LearnCase`
    something is optimised by gradient descent: the weights of a PINN or a neural operator,
    the design variables of a differentiable solver. The case gives the initial state and a
    loss ``loss(state, key)``; the runtime owns the optimiser, the compiled step, the
    devices, metrics, checkpoints and resuming.

:class:`SimulateCase`
    a solver marches in time. The case gives the initial state and one step; the runtime
    owns the compiled loop, the monitored quantities, captured frames and checkpoints.

Both describe their result the same way: :meth:`Case.evaluate` against the reference,
:meth:`Case.predict` as a pure function of named arrays (which is what inference and export
use), and :meth:`Case.fields` for the 2D/3D views.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from .runtime import Runtime


@dataclass
class FieldSample:
    """One 2D/3D result: the arguments of ``Context.fields``."""

    name: str
    fields: dict[str, Any]
    kind: str = "grid"
    coords: dict[str, Any] | None = None
    spacing: Any = None
    origin: Any = None
    points: Any = None
    cells: Any = None
    cell_types: Any = None
    times: Any = None
    units: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def thinned(self, megabytes: float) -> FieldSample:
        """This grid sample with at most ``megabytes`` of values (as float32): frames are
        dropped down to 40 first, then every second, third, ... point is kept. Meshes and
        point sets are left as they are."""
        import numpy as np

        arrays = {k: np.asarray(v) for k, v in self.fields.items()}
        room = megabytes * 1e6 / 4
        total = sum(a.size for a in arrays.values())
        if self.kind != "grid" or total <= room:
            return self
        times = None if self.times is None else np.asarray(self.times)
        note = []
        if times is not None and len(times) > 40:
            step = min(int(np.ceil(total / room)), int(np.ceil(len(times) / 40)))
            arrays = {k: a[::step] for k, a in arrays.items()}
            times = times[::step]
            note.append(f"every {step}. frame")
            total = sum(a.size for a in arrays.values())
        lead = 0 if times is None else 1
        dims = next(iter(arrays.values())).ndim - lead
        stride = 1
        while total / stride**dims > room:
            stride += 1
        spacing, coords = self.spacing, self.coords
        if stride > 1:
            cut = (slice(None),) * lead + (slice(None, None, stride),) * dims
            arrays = {k: a[cut] for k, a in arrays.items()}
            note.append(f"every {stride}. point in each direction")
            if coords is not None:
                coords = {k: np.asarray(v)[::stride] for k, v in coords.items()}
            else:
                given = np.ones(dims) if spacing is None else np.broadcast_to(spacing, (dims,))
                spacing = tuple(float(s) * stride for s in given)
        return replace(
            self,
            fields=arrays,
            times=times,
            spacing=spacing,
            coords=coords,
            meta={**self.meta, "thinned": ", ".join(note)},
        )

    def split(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """``(fields, reference)`` as ``Context.fields`` takes them: ``<name>_reference``
        becomes the reference of ``<name>``. Frontier computes the error map of such a pair
        itself, so ``<name>_error`` is left out; it is for the film."""
        tail = "_reference"
        reference = {
            k.removesuffix(tail): v
            for k, v in self.fields.items()
            if k.endswith(tail) and k.removesuffix(tail) in self.fields
        }
        drop = {f"{k}{end}" for k in reference for end in (tail, "_error")}
        return {k: v for k, v in self.fields.items() if k not in drop}, reference


class Case:
    """One example of one framework. Subclass :class:`LearnCase` or :class:`SimulateCase`."""

    kind: ClassVar[str] = ""
    #: parameters every run of the case has, under the run's own
    defaults: ClassVar[Mapping[str, Any]] = {}

    def __init__(
        self,
        params: Mapping[str, Any],
        rt: Runtime,
        *,
        data_dir: Path,
        smoke: bool = False,
        fetch: Callable[..., Path] | None = None,
    ) -> None:
        self.p: dict[str, Any] = {**self.defaults, **params}
        self.rt = rt
        self.data_dir = Path(data_dir)
        self.smoke = smoke
        self._fetch = fetch
        self._built = False

    # -- data and problem ------------------------------------------------------------------

    def prepare(self) -> None:
        """Put what the example needs on disk below ``data_dir``: a downloaded dataset, a
        reference solution computed once. Called again on every run, so it must be cheap
        when the files are there."""

    def build(self) -> None:
        """Build the problem in memory (domain, equations, reference arrays, network
        definition). Called once per process, after :meth:`prepare`."""

    def ensure_built(self) -> None:
        if not self._built:
            self.prepare()
            self.build()
            self._built = True

    def fetch(self, url: str, name: str | None = None, sha256: str | None = None) -> Path:
        """Download a file into ``data_dir`` once (Frontier's cached, checksummed fetch)."""
        if self._fetch is None:
            raise RuntimeError("this case was made without a fetcher")
        return self._fetch(url, name=name, sha256=sha256)

    def seed(self) -> int:
        return int(self.p.get("seed", 0))

    # -- results ---------------------------------------------------------------------------

    def evaluate(self, state: Any) -> dict[str, float]:
        """Metrics of ``state`` against the example's reference."""
        return {}

    def example_inputs(self) -> dict[str, Any]:
        """Named input arrays of :meth:`predict`, of the shapes an export is made for."""
        raise NotImplementedError

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """The model as a pure JAX function of named arrays. Inference calls it, and an
        export is this function with ``state`` closed over."""
        raise NotImplementedError

    def fields(self, state: Any) -> Iterable[FieldSample]:
        """The 2D/3D results of ``state``. Name a reference ``<field>_reference`` and an
        error map ``<field>_error`` to have them shown beside ``<field>``."""
        return ()

    def describe(self) -> dict[str, Any]:
        """Facts for the run's summary and benchmark records (parameter count, grid, ...)."""
        return {}


class LearnCase(Case):
    """An example that optimises a state by gradient descent."""

    kind = "learn"
    #: False when what is optimised is a design or an initial state, not a model: its records
    #: are filed with the solvers
    trains_model: ClassVar[bool] = True
    defaults: ClassVar[Mapping[str, Any]] = {
        "steps": 1000,
        "optimiser": "adam",
        "learning_rate": 1e-3,
        "schedule": "constant",
        "log_every": 50,
        "eval_every": 0,
        "checkpoint_every": 0,
        "seed": 0,
    }

    def init(self, key: Any) -> Any:
        """The initial state: a tree whose inexact arrays are what is optimised."""
        raise NotImplementedError

    def partition(self, state: Any) -> tuple[Any, Any]:
        """``(trainable, rest)``. The default trains every inexact array of ``state``."""
        import equinox as eqx

        return eqx.partition(state, eqx.is_inexact_array)

    def combine(self, trainable: Any, rest: Any) -> Any:
        import equinox as eqx

        return eqx.combine(trainable, rest)

    def loss(self, state: Any, key: Any, data: Any = None) -> tuple[Any, dict[str, Any]]:
        """``(loss, terms)`` for one step. ``key`` is the randomness of the step (the batch
        of collocation points, the sampled trajectories); ``terms`` are named scalars
        logged as ``train/<name>``. Must be a pure JAX function."""
        raise NotImplementedError

    def validate(self, state: Any) -> dict[str, float] | None:
        """Metrics of ``state`` on validation data, named ``val/...``: what ``eval_every``
        logs while training and the only thing besides the training loss that may choose a
        checkpoint. It must share no sample with the test data of :meth:`evaluate`. A case
        without a data split returns None; ``eval_every`` then logs :meth:`evaluate`, for
        reading only."""
        return None

    def data(self) -> Any:
        """Training arrays too large to compile into the step (a tree of arrays), or None.
        When given, the step is called as ``loss(state, key, data)`` and every device of a
        multi-GPU run holds a copy."""
        return None

    def project(self, trainable: Any) -> Any:
        """Applied to the trainable state after every update (bounds on design variables).
        The default does nothing."""
        return trainable


class SimulateCase(Case):
    """An example that marches a solver in time."""

    kind = "simulate"
    defaults: ClassVar[Mapping[str, Any]] = {
        "steps": 1000,
        "log_every": 100,
        "frame_every": 0,
        "frame_from": 0,
        "checkpoint_every": 0,
        "checkpoint_final": True,
        "seed": 0,
    }
    #: False when one step cannot run inside ``jax.lax.scan`` (a framework whose step is
    #: its own compiled function taking the step index as a Python number)
    scan: bool = True

    def initial(self, key: Any) -> Any:
        """The state at step 0 (a tree of arrays)."""
        raise NotImplementedError

    def step(self, state: Any, index: Any) -> Any:
        """One time step."""
        raise NotImplementedError

    def observe(self, state: Any) -> dict[str, Any]:
        """Scalars monitored while marching, logged as ``sim/<name>``."""
        return {}

    def frame(self, state: Any) -> dict[str, Any] | None:
        """Named arrays kept every ``frame_every`` steps: the time series a view plays."""
        return None

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        """The captured frames (``name -> (T, ...)``) as field samples. The default is one
        grid time series with unit spacing; override to place it or to add a reference."""
        return (FieldSample("rollout", frames, times=times),)

    def volumes(self, frames: dict[str, list[Any]], steps: Any) -> Iterable[Any]:
        """Films of 3D frames as lit isosurfaces
        (:class:`frontier_jax.volume.VolumeFilm`); none by default."""
        return ()

    def cells(self) -> int:
        """Grid cells (or degrees of freedom) advanced per step, for throughput figures."""
        return 0
