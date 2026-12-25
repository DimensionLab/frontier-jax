# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""The Frontier lifecycle for every JAX framework, written once.

A framework's adapter is a subclass of :class:`JaxAdapter` that names its cases::

    class AcmeAdapter(JaxAdapter):
        cases = {"burgers-1d": "frontier_acme.cases.burgers:Burgers"}

Each case is a :class:`frontier_jax.case.Case`. Everything else (device placement, the
compiled loops, sharding over GPUs, the checkpoint format, DLPack in and out, export and
its parity check, fields, films, benchmark records) is this class and
:mod:`frontier_jax.runtime`.
"""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from frontier.frameworks import Adapter, Context, Unsupported

from .case import Case, LearnCase, SimulateCase
from .runtime import Runtime, checkpoint, configure, exchange, parallel
from .runtime import export as exporting


def _import(target: str) -> Any:
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


class JaxAdapter(Adapter):
    """One JAX framework in Frontier. Set :attr:`cases`."""

    #: example id -> ``module:Class`` of its :class:`Case`
    cases: ClassVar[Mapping[str, str]] = {}

    def __init__(self) -> None:
        self.rt: Runtime | None = None
        self.case: Case | None = None
        self.state: Any = None
        self.outcome: Any = None
        self._predict: Any = None

    # -- setting up ------------------------------------------------------------------------

    def runtime(self, ctx: Context) -> Runtime:
        if self.rt is None:
            r = ctx.resources
            self.rt = configure(
                device=r.device if r.device in ("cpu", "cuda") else "auto",
                devices=r.devices,
                gpus=r.gpus or None,
                distribution=r.distribution,
                precision=r.precision,
                rank=r.rank,
                world_size=r.world_size,
                cache_dir=ctx.params.get("compile_cache_dir"),
                compile_cache=bool(ctx.params.get("compile_cache", True)),
                matmul=str(ctx.params.get("matmul_precision", "highest")),
            )
        return self.rt

    def make_case(self, ctx: Context) -> Case:
        """The case of the run's example. A config may also name one directly with the
        parameter ``case: module:Class`` (an example of the user's own)."""
        if self.case is None:
            example = ctx.example.id if ctx.example else ""
            target = ctx.params.get("case") or self.cases.get(example)
            if not target:
                known = ", ".join(sorted(self.cases)) or "none"
                raise Unsupported(
                    f"{ctx.framework.id} has no example {example!r} (examples: {known})"
                )
            cls = _import(str(target))
            params = {k: v for k, v in ctx.params.items() if k != "case"}
            case: Case = cls(
                params, self.runtime(ctx), data_dir=ctx.data_dir, smoke=ctx.smoke, fetch=ctx.fetch
            )
            self.case = case
        return self.case

    def _ready(self, ctx: Context) -> Case:
        case = self.make_case(ctx)
        case.ensure_built()
        return case

    def _state(self, ctx: Context) -> Any:
        if self.state is None:
            if ctx.checkpoint_path is None:
                raise Unsupported("there is no trained state: run the train stage first")
            self.load(ctx)
        return self.state

    # -- stages ----------------------------------------------------------------------------

    def prepare(self, ctx: Context) -> None:
        case = self.make_case(ctx)
        started = time.perf_counter()
        case.prepare()
        ctx.log({"prepare/seconds": time.perf_counter() - started})

    def train(self, ctx: Context) -> None:
        from .loops import fit, march

        case = self._ready(ctx)
        rt = self.runtime(ctx)
        if isinstance(case, LearnCase):
            self.outcome = fit(case, rt, ctx)
        elif isinstance(case, SimulateCase):
            self.outcome = march(case, rt, ctx)
        else:
            raise Unsupported(f"{type(case).__name__} is neither a LearnCase nor a SimulateCase")
        self.state = self.outcome.state
        o = self.outcome
        ctx.log(
            {
                "perf/train_seconds": o.seconds,
                "perf/first_interval_seconds": o.first_interval_seconds,
                "perf/steps_per_s_steady": o.rate,
                "perf/devices": float(rt.count),
            }
        )
        ctx.state["frontier_jax"] = {
            "runtime": rt.info(),
            "case": case.describe(),
            "kind": case.kind,
            "steps": o.step,
            "train_seconds": o.seconds,
            "first_interval_seconds": o.first_interval_seconds,
            "steps_per_s": o.rate,
            "stopped": o.stopped,
        }
        (ctx.out_dir / "jax_runtime.json").write_text(
            json.dumps(ctx.state["frontier_jax"], indent=1)
        )

    def load(self, ctx: Context) -> None:
        import jax

        case = self._ready(ctx)
        if ctx.checkpoint_path is None:
            raise Unsupported("no checkpoint to load")
        key = jax.random.split(jax.random.PRNGKey(case.seed()))[1]
        if isinstance(case, LearnCase):
            trainable, rest = case.partition(case.init(key))
            tree = checkpoint.load(ctx.checkpoint_path, {"params": trainable}, allow_extra=True)
            self.state = case.combine(tree["params"], rest)
        elif isinstance(case, SimulateCase):
            like = {"state": case.initial(jax.random.PRNGKey(case.seed()))}
            self.state = checkpoint.load(ctx.checkpoint_path, like)["state"]
        self._predict = None

    def evaluate(self, ctx: Context) -> Mapping[str, float] | None:
        import numpy as np

        case = self._ready(ctx)
        state = self._state(ctx)
        metrics = {k: float(v) for k, v in case.evaluate(state).items()}
        try:
            inputs = self._place(case.example_inputs())
        except NotImplementedError:
            inputs = None
        if inputs is not None:
            predict = self._predictor(case)
            from .runtime.compile import timed

            _, cold = timed(predict, state, inputs)
            times = [timed(predict, state, inputs)[1] for _ in range(10)]
            metrics["perf/infer_ms"] = 1e3 * float(np.median(times))
            metrics["perf/infer_first_call_ms"] = 1e3 * cold
        from .records import wanted, write_records

        if wanted(ctx.params):
            write_records(ctx, self.runtime(ctx), case, metrics)
        return metrics

    def _place(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """``inputs`` where the state is: a learned state is on the first device, a
        simulation's may be spread over all of them."""
        assert self.rt is not None
        given = exchange.tree_to_jax(inputs, self.rt.device)
        if self.rt.parallel and isinstance(self.case, SimulateCase):
            return parallel.replicate(self.rt, given)
        return given

    def _predictor(self, case: Case) -> Any:
        if self._predict is None:
            import equinox as eqx

            # filter_jit: the state may hold non-array leaves (activation functions)
            self._predict = eqx.filter_jit(case.predict)
        return self._predict

    def infer(self, ctx: Context, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        case = self._ready(ctx)
        state = self._state(ctx)
        return dict(self._predictor(case)(state, self._place(inputs)))

    def export(self, ctx: Context, format: str) -> Path | list[Path] | None:
        import numpy as np

        case = self._ready(ctx)
        state = self._state(ctx)
        try:
            example = case.example_inputs()
        except NotImplementedError:
            raise Unsupported(f"{type(case).__name__} has no predict function to export") from None

        if self.runtime(ctx).parallel:  # an exported program runs on one device
            import jax

            def gathered(a: Any) -> Any:
                return np.asarray(a) if isinstance(a, jax.Array) else a

            state, example = jax.tree.map(gathered, (state, dict(example)))

        def fn(**inputs: Any) -> Any:
            return case.predict(state, inputs)

        try:
            done = exporting.export(format, fn, example, ctx.export_dir / format)
        except exporting.ExportUnsupported as exc:
            raise Unsupported(str(exc)) from exc
        report = {
            "format": done.format,
            "file": done.path.name,
            "sha256": exporting.sha256(done.path),
            "bytes": done.path.stat().st_size,
            "inputs": done.inputs,
            "outputs": done.outputs,
            "parity_max_abs": done.parity,
            "notes": done.notes,
        }
        (done.path.parent / "export_report.json").write_text(json.dumps(report, indent=1))
        ctx.exported(done.path, done.format, inputs=done.inputs, outputs=done.outputs)
        if done.parity is not None:
            ctx.log({f"export/{format}/parity_max_abs": float(done.parity)})
        return done.files or done.path

    def visualise(self, ctx: Context) -> None:
        import numpy as np

        case = self._ready(ctx)
        state = self._state(ctx)
        samples = list(case.fields(state))
        o = self.outcome
        if o is not None and o.frames and isinstance(case, SimulateCase):
            dt = float(case.p.get("dt", 1.0))
            times = np.asarray(o.frame_steps, dtype=np.float64) * dt
            series = {name: np.stack(values) for name, values in o.frames.items()}
            # one copy of the frames is enough: hundreds of 3D volumes fill a machine's memory
            o.frames = {name: list(values) for name, values in series.items()}
            samples.extend(case.series(series, times))
        for s in samples:
            view = s.thinned(float(ctx.params.get("viewer_mb", 64)))
            values, reference = view.split()
            ctx.fields(
                s.name,
                kind=s.kind,
                fields={k: exchange.to_numpy(v) for k, v in values.items()},
                reference={k: exchange.to_numpy(v) for k, v in reference.items()} or None,
                coords=view.coords,
                spacing=view.spacing,
                origin=s.origin,
                points=s.points,
                cells=s.cells,
                cell_types=s.cell_types,
                times=view.times,
                units=s.units,
                meta=view.meta,
            )
        if samples and bool(ctx.params.get("film", True)):
            from .film import render_samples

            for path in render_samples(samples, ctx.out_dir / "films", fps=ctx.params.get("fps")):
                ctx.artifact(path, f"films/{path.name}")
        if isinstance(case, SimulateCase) and o is not None and o.frames:
            from .volume import render_film

            for film in case.volumes(o.frames, np.asarray(o.frame_steps)):
                for path in render_film(film, ctx.out_dir / "films"):
                    ctx.artifact(path, f"films/{path.name}")

    def close(self) -> None:
        self.case = None
        self.state = None
        self.outcome = None
        self._predict = None
