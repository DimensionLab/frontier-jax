# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""What every jinns example shares: the network, the ``Params`` tree as the trained state,
jinns' loss object evaluated on a batch drawn from the step's key, and the loss terms jinns
reports."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import LearnCase

ACTIVATIONS = ("tanh", "swish", "gelu", "relu", "sin")


def load_jinns() -> Any:
    """Import jinns.

    CPython 3.12.3 crashes when ``typing.TypeVar`` is given its name by keyword
    (python/cpython#118814, fixed in 3.12.4), which jinns does while it is imported. On
    that interpreter the name is handed over positionally for the duration of the import.
    """
    if "jinns" in sys.modules or sys.version_info[:3] != (3, 12, 3):
        import jinns

        return jinns
    import typing

    import equinox  # noqa: F401  (everything jinns imports is loaded with the real TypeVar)
    import jax  # noqa: F401
    import jaxtyping  # noqa: F401
    import optax  # noqa: F401

    original: Any = typing.TypeVar

    class _Positional(type):
        def __call__(cls, *args: Any, name: str | None = None, **kwargs: Any) -> Any:
            return original(*((name,) if name is not None and not args else args), **kwargs)

        def __instancecheck__(cls, instance: Any) -> bool:
            return isinstance(instance, original)

    class Shim(metaclass=_Positional):
        pass

    setattr(typing, "TypeVar", Shim)  # noqa: B010
    try:
        import jinns
    finally:
        setattr(typing, "TypeVar", original)  # noqa: B010
    return jinns


def activation(name: str) -> Any:
    import jax
    import jax.numpy as jnp

    table = {
        "tanh": jax.nn.tanh,
        "swish": jax.nn.swish,
        "gelu": jax.nn.gelu,
        "relu": jax.nn.relu,
        "sin": jnp.sin,
    }
    if name not in table:
        raise ValueError(f"unknown activation {name!r} (known: {', '.join(ACTIVATIONS)})")
    return table[name]


def mlp(
    inputs: int, outputs: int, width: int, depth: int, act: str = "tanh", last: Any = None
) -> tuple[tuple[Any, ...], ...]:
    """The layer list jinns' network constructors take (``eqx_list``): ``depth`` hidden
    layers of ``width`` units, and ``last`` applied to the output when given."""
    import equinox as eqx

    fn = activation(act)
    sizes = [inputs] + [width] * depth
    layers: list[tuple[Any, ...]] = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [(eqx.nn.Linear, a, b), (fn,)]
    layers.append((eqx.nn.Linear, sizes[-1], outputs))
    if last is not None:
        layers.append((last,))
    return tuple(layers)


def draw(generator: Any, key: Any) -> Any:
    """One batch of a jinns data generator, as a pure function of ``key``.

    jinns generators carry their own key and position and hand back an updated copy with
    every batch. Here the generator stays as it was built and its own ``get_batch`` runs
    with the step's key in place of the stored one, so every step (and every device of a
    multi-GPU run) reshuffles the generator's points with its own key and takes a batch.
    """
    import equinox as eqx
    import jax

    stored = generator.key
    if isinstance(stored, tuple):  # one key per observation set
        new: Any = tuple(jax.random.split(key, len(stored)))
    else:
        new = key
    return eqx.tree_at(lambda g: g.key, generator, new).get_batch()[1]


def terms(components: Any) -> dict[str, Any]:
    """jinns' loss components (dynamic loss, boundary, initial condition, observations,
    normalisation) as named scalars. A term with several parts, one per equation or per
    observation set, is listed as ``<term>_<i>`` beside its sum."""
    import jax

    out: dict[str, Any] = {}
    for name, value in components.items():
        parts = jax.tree.leaves(value)
        if not parts:
            continue
        out[name] = sum(parts[1:], parts[0])
        if len(parts) > 1:
            for i, part in enumerate(parts):
                out[f"{name}_{i}"] = part
    return out


def relative_l2(prediction: Any, reference: Any) -> float:
    a, b = np.asarray(prediction, np.float64), np.asarray(reference, np.float64)
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def cached(directory: Path, name: str, settings: Mapping[str, Any], make: Any) -> dict[str, Any]:
    """Arrays computed once and kept in ``directory``: ``make()`` returns a dict of arrays,
    stored as ``<name>-<hash of settings>.npz`` and read back on later runs."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    file = Path(directory) / f"{name}-{digest}.npz"
    if not file.is_file():
        Path(directory).mkdir(parents=True, exist_ok=True)
        arrays = {k: np.asarray(v) for k, v in make().items()}
        tmp = file.with_name(file.stem + ".tmp.npz")  # numpy only keeps a name ending in .npz
        np.savez(tmp, **arrays)  # pyright: ignore[reportArgumentType]
        tmp.replace(file)
    with np.load(file, allow_pickle=False) as stored:
        return {k: stored[k] for k in stored.files}


class JinnsCase(LearnCase):
    """A jinns problem trained by the shared loop.

    A subclass states the problem with jinns' own objects: :meth:`network` (a jinns PINN
    and its initial weights), :meth:`equation_parameters`, :meth:`objective` (a jinns loss
    object) and :meth:`generators` (jinns data generators). The trained state is the jinns
    ``Params`` tree: the network weights and, for an inverse problem, the equation
    parameters named by :meth:`estimated`.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **LearnCase.defaults,
        "width": 32,
        "depth": 3,
        "activation": "tanh",
        "sampling": "uniform",
        "steps": 10000,
        "learning_rate": 1e-3,
        "log_every": 100,
        "eval_every": 1000,
    }

    # -- the problem, by the subclass ------------------------------------------------------

    def network(self, key: Any) -> tuple[Any, Any]:
        """``(u, weights)`` from a jinns network constructor."""
        raise NotImplementedError

    def equation_parameters(self) -> dict[str, Any]:
        """The ``eq_params`` of the jinns ``Params`` tree, at their initial values."""
        raise NotImplementedError

    def estimated(self) -> Sequence[str]:
        """Names of the equation parameters that are trained with the network."""
        return ()

    def objective(self, params: Any) -> Any:
        """The jinns loss object (``LossODE``, ``LossPDEStatio`` or ``LossPDENonStatio``)."""
        raise NotImplementedError

    def generators(self, key: Any) -> tuple[Any, Any]:
        """``(collocation generator, observation generator or None)``."""
        raise NotImplementedError

    def reference(self) -> None:
        """Set up the reference arrays the case evaluates against."""

    # -- the contract ----------------------------------------------------------------------

    def build(self) -> None:
        import jax

        jinns = load_jinns()
        # jinns keeps one EqParams class per process; a second problem needs it reset
        jinns.parameters.EqParams.clear()
        self.jinns = jinns
        self.reference()
        key = jax.random.PRNGKey(self.seed())
        net_key, data_key = jax.random.split(key)
        self.u, weights = self.network(net_key)
        params = jinns.parameters.Params(nn_params=weights, eq_params=self.equation_parameters())
        self.loss_object = self.objective(params)
        self.points, self.observed = self.generators(data_key)
        self._weights = weights

    def init(self, key: Any) -> Any:
        _, weights = self.network(key)
        self._weights = weights
        return self.jinns.parameters.Params(nn_params=weights, eq_params=self.equation_parameters())

    def partition(self, state: Any) -> tuple[Any, Any]:
        import equinox as eqx
        import jax

        chosen = set(self.estimated())

        def trained(name: str, value: Any) -> Any:
            on = name in chosen
            return jax.tree.map(lambda leaf: on and eqx.is_inexact_array(leaf), value)

        mask = self.jinns.parameters.Params(
            nn_params=jax.tree.map(eqx.is_inexact_array, state.nn_params),
            eq_params={name: trained(name, value) for name, value in state.eq_params.items()},
        )
        return eqx.partition(state, mask)

    def batch(self, key: Any) -> Any:
        import jax

        points_key, observed_key = jax.random.split(key)
        batch = draw(self.points, points_key)
        if self.observed is not None:
            batch = self.jinns.data.append_obs_batch(batch, draw(self.observed, observed_key))
        return batch

    def loss(self, state: Any, key: Any, data: Any = None) -> tuple[Any, dict[str, Any]]:
        value, components = self.loss_object.evaluate(state, self.batch(key))
        return value, {**terms(components), **self.monitored(state)}

    def monitored(self, state: Any) -> dict[str, Any]:
        """Scalars of the state logged with the loss terms (a parameter being recovered)."""
        return {}

    # -- helpers ---------------------------------------------------------------------------

    def apply(self, state: Any, points: Any) -> Any:
        """The network at ``points`` (one row per point, in the order jinns takes them:
        time first)."""
        import jax

        return jax.vmap(lambda z: self.u(z, state))(points)

    def on_points(self, state: Any, points: Any) -> np.ndarray:
        import jax
        import jax.numpy as jnp

        if getattr(self, "_apply", None) is None:
            self._apply = jax.jit(self.apply)
        return np.asarray(self._apply(state, jnp.asarray(points, self.rt.dtype)))

    def floating(self, array: Any) -> np.ndarray:
        return np.asarray(array, np.float64 if self.rt.precision == "float64" else np.float32)

    def about(self) -> dict[str, Any]:
        import equinox as eqx
        import jax

        out: dict[str, Any] = {
            "framework": "jinns",
            "network": type(self.u).__name__,
            "selection": "The model of the last training step is reported; the reference "
            "solution stops nothing and chooses no checkpoint. "
            + (
                f"{int(self.p['observations'])} samples of it are training data. "
                if int(self.p.get("observations", 0) or 0) > 0
                else "It is not training data. "
            )
            + str(self.p.get("settings_note", "")),
        }
        weights = getattr(self, "_weights", None)
        if weights is not None:
            leaves = jax.tree.leaves(eqx.filter(weights, eqx.is_inexact_array))
            out["parameters"] = int(sum(a.size for a in leaves))
        if self.estimated():
            out["estimated"] = list(self.estimated())
        return out
