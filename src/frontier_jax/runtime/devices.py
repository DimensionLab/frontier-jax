# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Devices, precision and the compile cache of a JAX run.

:func:`configure` is the one place that touches JAX's global configuration. Call it before
the first JAX computation of a process; every adapter gets the :class:`Runtime` it returns
and asks it, not JAX, where arrays go.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: set before JAX starts: leave GPU memory to other libraries of the process (PyTorch
#: baselines, ONNX Runtime parity checks) instead of taking 75 % of it up front
_ENV_DEFAULTS = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "TF_CPP_MIN_LOG_LEVEL": "2"}


@dataclass
class Runtime:
    """Where a run computes.

    ``devices`` are the JAX devices the run may use, ``mesh`` a one-axis device mesh over
    them (axis ``"d"``) for sharded computation, ``distribution`` how the run was asked to
    use more than one device, and ``dtype`` the floating-point type of the run.
    """

    devices: tuple[Any, ...]
    platform: str
    precision: str = "float32"
    distribution: str = "single"
    rank: int = 0
    world_size: int = 1
    #: how float32 matrix products are computed: ``highest`` is float32 on every GPU
    matmul: str = "highest"
    cache_dir: Path | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def device(self) -> Any:
        """The first device: where unsharded arrays live."""
        return self.devices[0]

    @property
    def count(self) -> int:
        return len(self.devices)

    @property
    def parallel(self) -> bool:
        """Whether computation is sharded over more than one device."""
        return self.count > 1

    @property
    def dtype(self) -> Any:
        import jax.numpy as jnp

        return jnp.float64 if self.precision == "float64" else jnp.float32

    @property
    def mesh(self) -> Any:
        import numpy as np
        from jax.sharding import Mesh

        return Mesh(np.array(self.devices), ("d",))

    def info(self) -> dict[str, Any]:
        """What a benchmark record needs to know about the runtime."""
        import jax

        return {
            "jax": jax.__version__,
            "platform": self.platform,
            "devices": [str(d) for d in self.devices],
            "device_kind": getattr(self.device, "device_kind", self.platform),
            "device_count": self.count,
            "distribution": self.distribution,
            "precision": self.precision,
            "matmul_precision": self.matmul,
            "compile_cache": str(self.cache_dir) if self.cache_dir else None,
            "notes": list(self.notes),
        }


def default_cache_dir() -> Path:
    """The persistent compile cache: below ``FRONTIER_HOME`` so that it outlives runs."""
    home = os.environ.get("FRONTIER_HOME") or str(Path.home() / ".frontier")
    return Path(home) / "frameworks" / "jax" / "compile-cache"


def configure(
    *,
    device: str = "auto",
    devices: Sequence[int] = (),
    gpus: int | None = None,
    distribution: str = "single",
    precision: str = "float32",
    rank: int = 0,
    world_size: int = 1,
    cache_dir: str | Path | None = None,
    compile_cache: bool = True,
    matmul: str = "highest",
) -> Runtime:
    """Set JAX up for a run and say where it computes.

    ``device`` is ``auto``, ``cpu`` or ``cuda``; ``devices`` are indices into the visible
    GPUs (``CUDA_VISIBLE_DEVICES`` order), all of them when empty, at most ``gpus`` of them
    when that is given. With ``distribution="single"`` only the first device is used. A GPU
    request on a machine whose JAX has no GPU backend falls back to the CPU and says so in
    :attr:`Runtime.notes`; it does not fail, since the same example then still runs.

    ``matmul`` is JAX's default precision of matrix products. JAX's own default lets recent
    NVIDIA GPUs compute them in TF32, with 10 bits of mantissa: enough for a classifier,
    visible in a lattice Boltzmann moment or a PINN residual. The runtime asks for
    ``highest`` (true float32); ``tensorfloat32`` trades it for speed.
    """
    for key, value in _ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)
    # the backends JAX looks for and does not find (TPU, proxy) are not news to a run's log
    logging.getLogger("jax").setLevel(logging.WARNING)
    import jax

    jax.config.update("jax_enable_x64", precision == "float64")
    jax.config.update("jax_default_matmul_precision", matmul)
    notes: list[str] = []
    cache: Path | None = None
    if compile_cache:
        cache = Path(cache_dir) if cache_dir else default_cache_dir()
        try:
            cache.mkdir(parents=True, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", str(cache))
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        except OSError as exc:  # a read-only home: compile without the cache
            notes.append(f"compile cache disabled: {exc}")
            cache = None

    found: list[Any] = []
    platform = "cpu"
    if device in ("auto", "cuda"):
        try:
            found = list(jax.devices("gpu"))
        except RuntimeError:
            found = []
        if found:
            platform = "cuda"
        elif device == "cuda":
            notes.append("a GPU was asked for but this JAX has no GPU backend: running on CPU")
    if not found:
        found = list(jax.devices("cpu"))
    elif devices:
        picked = [found[i] for i in devices if 0 <= i < len(found)]
        found = picked or found
    if gpus and platform == "cuda":
        found = found[: max(1, gpus)]
    if distribution == "single" or platform == "cpu":
        if len(found) > 1 and distribution == "single":
            notes.append(f"{len(found)} devices visible, distribution single uses one")
        found = found[:1]
    jax.config.update("jax_default_device", found[0])
    return Runtime(
        devices=tuple(found),
        platform=platform,
        precision=precision,
        distribution=distribution if len(found) > 1 else "single",
        rank=rank,
        world_size=world_size,
        matmul=matmul,
        cache_dir=cache,
        notes=notes,
    )
