# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""The two loops every JAX framework runs under: optimise (:func:`fit`) and march
(:func:`march`).

Both compile ``log_every`` steps into one program (``jax.lax.scan``), so the host is
visited once per logging interval, not once per step. Between intervals they log, evaluate,
checkpoint and look at the stop request. More than one device goes through
:mod:`frontier_jax.runtime.parallel`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .case import LearnCase, SimulateCase
from .runtime import Runtime, checkpoint, parallel
from .runtime.compile import block


@dataclass
class Outcome:
    """What a loop leaves behind."""

    state: Any
    step: int
    seconds: float
    #: seconds of the first interval, which contains compilation
    first_interval_seconds: float = 0.0
    #: steps per second after the first interval
    rate: float = 0.0
    last: dict[str, float] = field(default_factory=dict)
    frames: dict[str, list[Any]] = field(default_factory=dict)
    frame_steps: list[int] = field(default_factory=list)
    stopped: bool = False


def _scalars(prefix: str, tree: dict[str, Any]) -> dict[str, float]:
    import numpy as np

    out: dict[str, float] = {}
    for name, value in tree.items():
        key = name if "/" in name else f"{prefix}/{name}"
        out[key] = float(np.asarray(value))
    return out


def _keep(directory: Path, keep: set[Path], newest: int = 2) -> None:
    """Remove all but the ``newest`` step checkpoints and those in ``keep``."""
    steps = sorted(p for p in directory.glob("step-*") if p.is_dir())
    for old in steps[:-newest]:
        if old in keep:
            continue
        for item in old.iterdir():
            item.unlink()
        old.rmdir()


def fit(case: LearnCase, rt: Runtime, ctx: Any) -> Outcome:
    """Optimise ``case`` and report through ``ctx``.

    Parameters read from ``case.p``: ``steps``, ``optimiser`` and its settings
    (:mod:`frontier_jax.optim`), ``log_every``, ``eval_every`` (evaluate against the
    reference every so many steps, logged as ``eval/...``), ``checkpoint_every``,
    ``best_metric`` (a ``val/`` key, lower is better; the default is the training loss; the
    test metrics of ``eval/`` are refused, a model chosen by them reports a biased error).
    With a ``val/`` key the returned state is the evaluated one with the lowest value.
    Also
    ``scan`` (``auto``: compile each logging interval into one program on GPUs, step from
    the host on CPUs), ``seed``.
    """
    import jax
    import optax

    from .optim import optimiser

    p = case.p
    steps = max(1, int(p["steps"]))
    interval = max(1, min(int(p.get("log_every", 50)), steps))
    eval_every = int(p.get("eval_every", 0))
    save_every = int(p.get("checkpoint_every", 0))
    best_key = str(p.get("best_metric", "") or "train/loss")
    if best_key.startswith("eval/"):
        raise ValueError(
            f"best_metric {best_key!r} is a test metric; choose checkpoints by a val/ metric "
            "or by train/loss"
        )

    key = jax.random.PRNGKey(case.seed())
    key, init_key = jax.random.split(key)
    trainable, rest = case.partition(case.init(init_key))
    opt, rate = optimiser(p)
    opt_state = opt.init(trainable)
    start = 0
    if ctx.resume_from is not None:
        tree = checkpoint.load(ctx.resume_from, {"params": trainable, "opt": opt_state})
        trainable, opt_state = tree["params"], tree["opt"]
        start = int(checkpoint.read_meta(ctx.resume_from)["step"])
        key = jax.random.fold_in(key, start)
    trainable, opt_state = parallel.replicate(rt, (trainable, opt_state))

    arrays = case.data()
    data = () if arrays is None else (parallel.replicate(rt, arrays),)
    grad = parallel.value_and_grad(
        rt, lambda tr, k, *given: case.loss(case.combine(tr, rest), k, *given)
    )

    def one(carry: Any, k: Any, given: Any) -> tuple[Any, dict[str, Any]]:
        tr, os = carry
        value, terms, grads = grad(tr, k, *given)
        updates, os = opt.update(grads, os, tr)
        tr = case.project(optax.apply_updates(tr, updates))
        return (tr, os), {"loss": value, **terms, "grad_norm": optax.global_norm(grads)}

    # XLA runs convolutions inside a compiled loop on one CPU thread, an order of magnitude
    # slower than the same step called from the host; a GPU has no such penalty and gains
    # from not returning to the host. So: scan on GPUs, a host loop of compiled steps on CPUs.
    scan = p.get("scan", "auto")
    scan = rt.platform != "cpu" if scan == "auto" else bool(scan)
    if scan:

        @jax.jit
        def scanned(tr: Any, os: Any, keys: Any, given: Any) -> tuple[Any, Any, dict[str, Any]]:
            (tr, os), seen = jax.lax.scan(lambda c, k: one(c, k, given), (tr, os), keys)
            return tr, os, jax.tree.map(lambda a: a[-1], seen)

        run = scanned
    else:
        single = jax.jit(one)

        def stepped(tr: Any, os: Any, keys: Any, given: Any) -> tuple[Any, Any, dict[str, Any]]:
            seen: dict[str, Any] = {}
            for k in keys:
                (tr, os), seen = single((tr, os), k, given)
            return tr, os, seen

        run = stepped

    def state_of(tr: Any) -> Any:
        """The state outside the step: on the first device, where the case's arrays are."""
        return case.combine(jax.device_put(tr, rt.device) if rt.parallel else tr, rest)

    def save(step: int, metrics: dict[str, float], best: bool, held: Any = None) -> Path:
        params, optimiser_state = held or (trainable, opt_state)
        path = checkpoint.save(
            ctx.checkpoint_dir / f"step-{step:08d}",
            {"params": params, "opt": optimiser_state},
            step=step,
            framework=getattr(ctx.framework, "id", ""),
            example=getattr(ctx.example, "id", "") if ctx.example else "",
            precision=rt.precision,
            metrics=metrics,
            params=p,
        )
        ctx.checkpoint(path, step=step, metrics=metrics, best=best)
        return path

    began = time.perf_counter()
    first = 0.0
    timed_steps = 0
    timed_seconds = 0.0
    step = start
    last: dict[str, float] = {}
    best_value = float("inf")
    best_path: Path | None = None
    # with validation data the model that is returned is the one that did best on it, which
    # need not be the last: (value, step, arrays, metrics)
    chosen: tuple[float, int, Any, dict[str, float]] | None = None
    stopped = False
    while step < steps:
        n = min(interval, steps - step)
        key, sub = jax.random.split(key)
        t0 = time.perf_counter()
        keys = jax.random.split(sub, n)
        trainable, opt_state, seen = block(run(trainable, opt_state, keys, data))
        took = time.perf_counter() - t0
        if step == start:
            first = took
        else:
            timed_steps += n
            timed_seconds += took
        step += n
        last = _scalars("train", seen)
        last["train/lr"] = float(rate(step))
        last["perf/steps_per_s"] = n / took if took > 0 else 0.0
        evaluated = bool(eval_every) and (step % eval_every < n or step == steps)
        if evaluated:
            seen = case.validate(state_of(trainable))
            if seen is None:
                last.update(_scalars("eval", case.evaluate(state_of(trainable))))
            else:
                last.update(_scalars("val", seen))
        ctx.log(last, step=step)
        ctx.progress(step / steps, f"step {step}/{steps}")
        score = last.get(best_key, last["train/loss"])
        if evaluated and best_key.startswith("val/") and (chosen is None or score < chosen[0]):
            chosen = (score, step, (trainable, opt_state), dict(last))
        improved = score < best_value and (evaluated or best_key == "train/loss")
        due = bool(save_every) and step % save_every < n
        if step == steps or due or ctx.should_stop():
            if improved:
                best_value = score
            path = save(step, last, improved or best_path is None)
            if improved or best_path is None:
                best_path = path
            _keep(ctx.checkpoint_dir, {best_path} if best_path else set())
        if ctx.should_stop() and step < steps:
            stopped = True
            break
    if chosen is not None:
        _, chosen_step, (trainable, _), seen_then = chosen
        if chosen_step != step:
            save(chosen_step, seen_then, True, held=chosen[2])
        ctx.log({"train/selected_step": float(chosen_step)})
    return Outcome(
        state=state_of(trainable),
        step=step,
        seconds=time.perf_counter() - began,
        first_interval_seconds=first,
        rate=timed_steps / timed_seconds if timed_seconds > 0 else 0.0,
        last=last,
        stopped=stopped,
    )


def march(case: SimulateCase, rt: Runtime, ctx: Any) -> Outcome:
    """March ``case`` in time and report through ``ctx``.

    Parameters read from ``case.p``: ``steps``, ``log_every`` (monitored quantities are
    logged as ``sim/...`` this often), ``frame_every`` (keep :meth:`SimulateCase.frame`
    this often, from step ``frame_from`` on), ``checkpoint_every``, ``checkpoint_final``
    (false leaves out the checkpoint of the last step, which for a large 3D lattice is a
    gigabyte; the run then cannot be continued or loaded later), ``seed``.
    """
    import jax
    import numpy as np

    p = case.p
    steps = max(1, int(p["steps"]))
    interval = max(1, min(int(p.get("log_every", 100)), steps))
    frame_every = int(p.get("frame_every", 0))
    frame_from = int(p.get("frame_from", 0))
    save_every = int(p.get("checkpoint_every", 0))

    state = case.initial(jax.random.PRNGKey(case.seed()))
    start = 0
    if ctx.resume_from is not None:
        state = checkpoint.load(ctx.resume_from, {"state": state})["state"]
        start = int(checkpoint.read_meta(ctx.resume_from)["step"])

    if case.scan:

        def run(s: Any, first: Any, n: int) -> Any:
            def body(carry: Any, i: Any) -> tuple[Any, None]:
                return case.step(carry, i), None

            return jax.lax.scan(body, s, first + jax.numpy.arange(n))[0]

        advance = jax.jit(run, static_argnums=2)
    else:

        def advance(s: Any, first: int, n: int) -> Any:
            for i in range(first, first + n):
                s = case.step(s, i)
            return s

    observe = jax.jit(case.observe)
    frames: dict[str, list[Any]] = {}
    frame_steps: list[int] = []

    def capture(step: int) -> None:
        got = case.frame(state)
        if got is None:
            return
        frame_steps.append(step)
        for name, value in got.items():
            frames.setdefault(name, []).append(np.asarray(value))

    def save(step: int, metrics: dict[str, float]) -> None:
        path = checkpoint.save(
            ctx.checkpoint_dir / f"step-{step:08d}",
            {"state": state},
            step=step,
            framework=getattr(ctx.framework, "id", ""),
            example=getattr(ctx.example, "id", "") if ctx.example else "",
            precision=rt.precision,
            metrics=metrics,
            params=p,
        )
        ctx.checkpoint(path, step=step, metrics=metrics, best=True)
        _keep(ctx.checkpoint_dir, set(), newest=1)

    began = time.perf_counter()
    first = 0.0
    timed_steps = 0
    timed_seconds = 0.0
    step = start
    last: dict[str, float] = {}
    stopped = False
    cells = case.cells()
    if frame_every and start == 0 and frame_from == 0:
        capture(0)
    while step < steps:
        n = min(interval - step % interval, steps - step)
        if frame_every and step < frame_from:
            n = min(n, frame_from - step)
        elif frame_every:
            n = min(n, frame_every - step % frame_every)
        t0 = time.perf_counter()
        state = block(advance(state, step, n))
        took = time.perf_counter() - t0
        if step == start:
            first = took
        else:
            timed_steps += n
            timed_seconds += took
        step += n
        last = _scalars("sim", observe(state))
        last["perf/steps_per_s"] = n / took if took > 0 else 0.0
        if cells:
            last["perf/mcells_per_s"] = cells * n / took / 1e6 if took > 0 else 0.0
        ctx.log(last, step=step)
        ctx.progress(step / steps, f"step {step}/{steps}")
        if frame_every and step >= frame_from and step % frame_every == 0:
            capture(step)
        bad = any(not np.isfinite(v) for v in last.values())
        due = bool(save_every) and step % save_every < n
        last_one = step == steps and bool(p.get("checkpoint_final", True))
        if last_one or due or ctx.should_stop() or bad:
            save(step, last)
        if bad:
            raise FloatingPointError(
                f"the simulation produced non-finite values by step {step}: "
                + ", ".join(k for k, v in last.items() if not np.isfinite(v))
            )
        if ctx.should_stop() and step < steps:
            stopped = True
            break
    return Outcome(
        state=state,
        step=step,
        seconds=time.perf_counter() - began,
        first_interval_seconds=first,
        rate=timed_steps / timed_seconds if timed_seconds > 0 else 0.0,
        last=last,
        frames=frames,
        frame_steps=frame_steps,
        stopped=stopped,
    )
