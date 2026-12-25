# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""One checkpoint format for every JAX framework.

A checkpoint is a directory with two files:

``checkpoint.json``
    ``{"format": "frontier-jax-checkpoint", "version": 1, "step", "framework", "example",
    "precision", "jax", "leaves": [{"key", "dtype", "shape"}], "metrics", "params"}``
``arrays.npz``
    one array per leaf of the saved tree, named by the leaf's path in the tree.

Only array leaves are stored. A model is restored into a tree of the same structure
(:func:`load` takes that tree and replaces its arrays), which is how Equinox, Flax and plain
dictionaries of parameters all restore without pickled code. Paths are checked, so a
checkpoint of another architecture is refused with the first path that differs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "frontier-jax-checkpoint"
VERSION = 1


class CheckpointError(ValueError):
    """A checkpoint that cannot be read into the tree it was asked for."""


def _is_array(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, np.generic)


def _leaves(tree: Any) -> list[tuple[str, Any]]:
    import jax

    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(path), leaf) for path, leaf in flat if _is_array(leaf)]


def save(
    path: str | Path,
    tree: Any,
    *,
    step: int = 0,
    framework: str = "",
    example: str = "",
    precision: str = "float32",
    metrics: Mapping[str, float] | None = None,
    params: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``tree`` to the directory ``path`` (replacing it) and return it."""
    import jax

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.asarray(leaf) for key, leaf in _leaves(tree)}
    np.savez(tmp / "arrays.npz", **arrays)  # pyright: ignore[reportArgumentType]
    doc = {
        "format": FORMAT,
        "version": VERSION,
        "step": int(step),
        "framework": framework,
        "example": example,
        "precision": precision,
        "jax": jax.__version__,
        "leaves": [
            {"key": k, "dtype": str(a.dtype), "shape": list(a.shape)} for k, a in arrays.items()
        ],
        "metrics": {k: float(v) for k, v in (metrics or {}).items()},
        "params": _plain(params or {}),
    }
    (tmp / "checkpoint.json").write_text(json.dumps(doc, indent=1))
    if path.exists():
        for item in path.iterdir():
            item.unlink()
        path.rmdir()
    os.replace(tmp, path)
    return path


def read_meta(path: str | Path) -> dict[str, Any]:
    """The ``checkpoint.json`` of a checkpoint directory."""
    file = Path(path) / "checkpoint.json"
    if not file.is_file():
        raise CheckpointError(f"{path} is not a frontier-jax checkpoint (no checkpoint.json)")
    doc = json.loads(file.read_text())
    if doc.get("format") != FORMAT or int(doc.get("version", 0)) > VERSION:
        raise CheckpointError(f"{path}: unknown checkpoint format {doc.get('format')!r}")
    return doc


def load(path: str | Path, like: Any, *, allow_extra: bool = False) -> Any:
    """``like`` with its arrays replaced by the checkpoint's. ``like`` is a tree of the
    structure that was saved (a freshly initialised model and optimiser state);
    ``allow_extra`` accepts a checkpoint that holds more than ``like`` asks for (the model
    without its optimiser state)."""
    import jax
    import jax.numpy as jnp

    read_meta(path)
    with np.load(Path(path) / "arrays.npz", allow_pickle=False) as stored:
        flat, treedef = jax.tree_util.tree_flatten_with_path(like)
        wanted = [jax.tree_util.keystr(p) for p, leaf in flat if _is_array(leaf)]
        missing = [k for k in wanted if k not in stored.files]
        extra = [] if allow_extra else [k for k in stored.files if k not in set(wanted)]
        if missing or extra:
            first = (missing or extra)[0]
            raise CheckpointError(
                f"{path} does not match the model: "
                f"{len(missing)} arrays missing, {len(extra)} unexpected (first: {first})"
            )
        out = []
        for p, leaf in flat:
            if not _is_array(leaf):
                out.append(leaf)
                continue
            value = stored[jax.tree_util.keystr(p)]
            if tuple(value.shape) != tuple(leaf.shape):
                raise CheckpointError(
                    f"{path}: {jax.tree_util.keystr(p)} has shape {value.shape}, "
                    f"the model expects {tuple(leaf.shape)}"
                )
            out.append(jnp.asarray(value, dtype=leaf.dtype))
    return jax.tree_util.tree_unflatten(treedef, out)


def latest(directory: str | Path) -> Path | None:
    """The checkpoint with the highest step below ``directory``."""
    best: tuple[int, Path] | None = None
    root = Path(directory)
    if not root.is_dir():
        return None
    for child in root.iterdir():
        if (child / "checkpoint.json").is_file():
            step = int(json.loads((child / "checkpoint.json").read_text()).get("step", 0))
            if best is None or step >= best[0]:
                best = (step, child)
    return best[1] if best else None


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
