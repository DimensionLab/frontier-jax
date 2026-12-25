# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Compilation: what the first call of a jitted function costs, and what the cache saved."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def block(tree: Any) -> Any:
    """Wait for ``tree`` to be computed (JAX dispatches asynchronously on GPUs)."""
    import jax

    return jax.block_until_ready(tree)


def timed(fn: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    """``fn(*args)`` and the seconds it took, results computed."""
    start = time.perf_counter()
    out = block(fn(*args))
    return out, time.perf_counter() - start


def cache_entries(cache_dir: Path | None) -> int:
    """How many compiled programs the persistent cache holds."""
    if cache_dir is None or not cache_dir.is_dir():
        return 0
    return sum(1 for p in cache_dir.iterdir() if p.is_file())
