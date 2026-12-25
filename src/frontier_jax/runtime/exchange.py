# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Arrays between JAX and everything else, without copies where DLPack allows it.

Frontier hands a framework NumPy, PyTorch or other DLPack arrays (datasets, inference
inputs); a framework hands back JAX arrays (predictions, fields). On one device these
conversions share memory. A copy happens only when the devices differ, and
:func:`shares_memory` tells a test or a benchmark which case it measured.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def to_jax(x: Any, device: Any = None) -> Any:
    """``x`` as a JAX array. DLPack arrays (PyTorch, CuPy, NumPy) are taken without a copy
    on their own device; ``device`` moves the result when it is another one."""
    import jax
    import jax.numpy as jnp

    if isinstance(x, jax.Array):
        out = x
    elif hasattr(x, "__dlpack__") and hasattr(x, "__dlpack_device__"):
        try:
            out = jax.dlpack.from_dlpack(x)
        except (TypeError, RuntimeError, ValueError, BufferError):
            # a dtype or a device JAX has no backend for (float64 without x64, a GPU tensor
            # in a CPU-only JAX): go through host memory
            out = jnp.asarray(np.asarray(_to_host(x)))
    else:
        out = jnp.asarray(x)
    if device is not None and getattr(out, "device", device) != device:
        out = jax.device_put(out, device)
    return out


def to_numpy(x: Any) -> np.ndarray:
    """``x`` in host memory: a view for CPU arrays, a transfer for GPU arrays."""
    if isinstance(x, np.ndarray):
        return x
    try:
        return np.from_dlpack(x)
    except (TypeError, RuntimeError, ValueError, BufferError, AttributeError):
        return np.asarray(_to_host(x))


def to_torch(x: Any) -> Any:
    """``x`` as a PyTorch tensor on the device it is on (GPU arrays stay on the GPU)."""
    import torch

    if isinstance(x, torch.Tensor):
        return x
    try:
        return torch.from_dlpack(x)
    except (TypeError, RuntimeError, ValueError, BufferError):
        return torch.from_numpy(np.array(to_numpy(x)))


def tree_to_numpy(tree: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {name: to_numpy(value) for name, value in tree.items()}


def tree_to_jax(tree: Mapping[str, Any], device: Any = None) -> dict[str, Any]:
    return {name: to_jax(value, device) for name, value in tree.items()}


def shares_memory(a: Any, b: Any) -> bool:
    """Whether two CPU arrays are one buffer (what a zero-copy conversion gives)."""
    try:
        return bool(np.shares_memory(to_numpy(a), to_numpy(b)))
    except (TypeError, RuntimeError, ValueError):
        return False


def _to_host(x: Any) -> Any:
    for name in ("cpu", "get"):  # torch.Tensor.cpu, cupy.ndarray.get
        method = getattr(x, name, None)
        if callable(method):
            try:
                return method()
            except (TypeError, RuntimeError):
                continue
    return x
