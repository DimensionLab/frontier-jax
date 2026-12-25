# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Several GPUs in one process: JAX sharding.

The strategy is data parallelism over a one-axis device mesh. A loss ``loss(state, key)``
that draws its batch from ``key`` becomes one that runs once per device with its own key,
with gradients averaged across devices (:func:`value_and_grad`); a batch of independent
cases (an ensemble of simulations, a set of initial conditions) is placed across devices
and mapped (:func:`shard`). Both go through :func:`jax.shard_map` under ``jit``, the route
JAX documents in place of ``pmap``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .devices import Runtime

Loss = Callable[..., tuple[Any, dict[str, Any]]]


def replicate(rt: Runtime, tree: Any) -> Any:
    """``tree`` on every device of the mesh (parameters, optimiser state, datasets)."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    if not rt.parallel:
        return jax.device_put(tree, rt.device)
    return jax.device_put(tree, NamedSharding(rt.mesh, P()))


def shard(rt: Runtime, tree: Any) -> Any:
    """``tree`` split along its leading axis across the devices. The leading axis must be
    a multiple of the device count."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    if not rt.parallel:
        return jax.device_put(tree, rt.device)
    return jax.device_put(tree, NamedSharding(rt.mesh, P("d")))


def value_and_grad(rt: Runtime, loss: Loss) -> Callable[..., tuple[Any, dict, Any]]:
    """``(state, key, *data) -> (loss, aux, grads)``, the mean over the devices of the
    runtime.

    On one device this is ``jax.value_and_grad``. On ``n`` devices every device evaluates
    ``loss`` with its own key (so ``n`` times the samples per step) and the results are
    averaged, which keeps the step a single compiled function. ``data`` is the same on every
    device.
    """
    import jax

    def one(state: Any, key: Any, *data: Any) -> tuple[Any, dict, Any]:
        (value, aux), grads = jax.value_and_grad(loss, has_aux=True)(state, key, *data)
        return value, aux, grads

    if not rt.parallel:
        return one
    from jax.sharding import PartitionSpec as P

    n = rt.count

    def per_device(state: Any, keys: Any, *data: Any) -> tuple[Any, dict, Any]:
        value, aux, grads = one(state, keys[0], *data)
        return jax.lax.pmean((value, aux, grads), "d")

    def many(state: Any, key: Any, *data: Any) -> tuple[Any, dict, Any]:
        # A loss computes on one device and knows nothing of the others, so the mean below is
        # the only place where they meet. JAX's check of what varies between devices would
        # sum the gradients by itself, and refuses a framework's own ``cond`` in which one
        # branch depends on the key of the device and the other does not; it is not needed.
        mapped = jax.shard_map(
            per_device,
            check_vma=False,
            mesh=rt.mesh,
            in_specs=(P(), P("d"), *(P() for _ in data)),
            out_specs=(P(), P(), P()),
        )
        return mapped(state, jax.random.split(key, n), *data)

    return many


def map_batch(rt: Runtime, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """``fn`` over the leading axis of its argument, split across the devices: an ensemble
    of simulations runs ``count`` shares at once. The leading axis must be a multiple of
    the device count."""
    import jax

    batched = jax.vmap(fn)
    if not rt.parallel:
        return batched
    from jax.sharding import PartitionSpec as P

    return jax.shard_map(batched, mesh=rt.mesh, in_specs=P("d"), out_specs=P("d"))
