# SPDX-License-Identifier: Apache-2.0
"""The JAX runtime every framework adapter shares: devices, sharding, compile cache,
checkpoints, DLPack exchange and export. Importing this package does not import JAX."""

from __future__ import annotations

from .devices import Runtime, configure, default_cache_dir

__all__ = ["Runtime", "configure", "default_cache_dir"]
