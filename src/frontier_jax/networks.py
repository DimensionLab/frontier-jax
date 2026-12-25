# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""Networks on grids by name: PDEquinox architectures, and a small periodic ConvNet in
plain Equinox for runs without PDEquinox."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PDEQUINOX = (
    "ConvNet",
    "ClassicResNet",
    "ModernResNet",
    "DilatedResNet",
    "ClassicUNet",
    "ModernUNet",
    "ClassicFNO",
)


def periodic_convnet(
    dims: int, in_channels: int, out_channels: int, width: int, depth: int, *, key: Any
) -> Any:
    """Tanh ConvNet with kernel 3 and periodic padding, ``depth`` hidden layers."""
    import equinox as eqx
    import jax

    class PeriodicConvNet(eqx.Module):
        layers: list

        def __init__(self) -> None:
            channels = [in_channels] + [width] * depth + [out_channels]
            keys = jax.random.split(key, len(channels) - 1)
            self.layers = [
                eqx.nn.Conv(
                    dims, a, b, kernel_size=3, padding="SAME", padding_mode="CIRCULAR", key=k
                )
                for a, b, k in zip(channels[:-1], channels[1:], keys, strict=True)
            ]

        def __call__(self, x: Any) -> Any:
            for layer in self.layers[:-1]:
                x = jax.nn.tanh(layer(x))
            return self.layers[-1](x)

    return PeriodicConvNet()


def make(
    name: str,
    dims: int,
    in_channels: int,
    out_channels: int,
    *,
    key: Any,
    options: Mapping[str, Any] | None = None,
) -> Any:
    """The network ``name`` for ``(channels, *grid)`` arrays. ``periodic_convnet`` is built
    in; the other names are ``pdequinox.arch`` classes and take its keyword arguments
    (``hidden_channels``, ``num_blocks``, ``num_levels``, ``num_modes``, ``boundary_mode``,
    ...)."""
    options = dict(options or {})
    if name == "periodic_convnet":
        return periodic_convnet(
            dims,
            in_channels,
            out_channels,
            int(options.get("hidden_channels", 32)),
            int(options.get("depth", 5)),
            key=key,
        )
    if name not in PDEQUINOX:
        raise ValueError(
            f"unknown architecture {name!r} (known: periodic_convnet, {', '.join(PDEQUINOX)})"
        )
    try:
        import pdequinox
    except ImportError as exc:
        raise ImportError(
            f"architecture {name} needs PDEquinox: "
            "python -m frontier.frameworks provision pdequinox"
        ) from exc
    import jax

    activations = {
        "relu": jax.nn.relu,
        "gelu": jax.nn.gelu,
        "tanh": jax.nn.tanh,
        "swish": jax.nn.swish,
    }
    if isinstance(options.get("activation"), str):
        options["activation"] = activations[options["activation"]]
    options.pop("depth", None)
    return getattr(pdequinox.arch, name)(dims, in_channels, out_channels, key=key, **options)


def count(model: Any) -> int:
    """Trainable parameters of ``model``."""
    import equinox as eqx
    import jax

    return int(sum(a.size for a in jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))))
