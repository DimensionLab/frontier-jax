# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""The optimiser of a run from its parameters (Optax)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

OPTIMISERS = ("adam", "adamw", "sgd", "rmsprop", "adabelief", "lion")
SCHEDULES = ("constant", "cosine", "exponential", "warmup_cosine", "piecewise")


def schedule(p: Mapping[str, Any]) -> Callable[[Any], Any]:
    """``learning_rate`` shaped by ``schedule`` over ``steps``.

    ``cosine`` decays to ``learning_rate * final_scale``; ``exponential`` multiplies by
    ``decay_rate`` every ``decay_steps``; ``warmup_cosine`` rises over ``warmup_steps``
    first; ``piecewise`` multiplies by ``decay_rate`` at each of ``boundaries``.
    """
    import optax

    lr = float(p.get("learning_rate", 1e-3))
    steps = max(1, int(p.get("steps", 1000)))
    kind = str(p.get("schedule", "constant"))
    final = float(p.get("final_scale", 0.0))
    if kind == "constant":
        return optax.constant_schedule(lr)
    if kind == "cosine":
        return optax.cosine_decay_schedule(lr, steps, alpha=final)
    if kind == "exponential":
        return optax.exponential_decay(
            lr, int(p.get("decay_steps", max(1, steps // 10))), float(p.get("decay_rate", 0.9))
        )
    if kind == "warmup_cosine":
        warm = int(p.get("warmup_steps", max(1, steps // 20)))
        return optax.warmup_cosine_decay_schedule(0.0, lr, warm, steps, end_value=lr * final)
    if kind == "piecewise":
        rate = float(p.get("decay_rate", 0.5))
        return optax.piecewise_constant_schedule(
            lr, {int(b): rate for b in p.get("boundaries", ())}
        )
    raise ValueError(f"unknown schedule {kind!r} (known: {', '.join(SCHEDULES)})")


def optimiser(p: Mapping[str, Any]) -> tuple[Any, Callable[[Any], Any]]:
    """``(optax transformation, learning-rate schedule)`` for the run's parameters:
    ``optimiser``, ``learning_rate``, ``schedule``, ``weight_decay``, ``clip_norm``."""
    import optax

    name = str(p.get("optimiser", "adam"))
    rate = schedule(p)
    decay = float(p.get("weight_decay", 0.0))
    if name == "adam":
        core = optax.adam(rate)
    elif name == "adamw":
        core = optax.adamw(rate, weight_decay=decay)
    elif name == "sgd":
        core = optax.sgd(rate, momentum=float(p.get("momentum", 0.0)) or None)
    elif name == "rmsprop":
        core = optax.rmsprop(rate)
    elif name == "adabelief":
        core = optax.adabelief(rate)
    elif name == "lion":
        core = optax.lion(rate, weight_decay=decay)
    else:
        raise ValueError(f"unknown optimiser {name!r} (known: {', '.join(OPTIMISERS)})")
    clip = float(p.get("clip_norm", 0.0))
    if clip > 0:
        core = optax.chain(optax.clip_by_global_norm(clip), core)
    return core, rate
