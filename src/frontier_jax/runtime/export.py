# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""A trained JAX function as a file another program runs.

Two formats, for any JAX function of named arrays:

``onnx``
    through ``jax2onnx``; the file is checked against the JAX function with ONNX Runtime
    when that is installed. Operations the converter has no rule for (spectral layers with
    multi-dimensional FFTs, for one) are reported as unsupported with the converter's
    reason, never written half-converted.
``stablehlo``
    ``jax.export``: the compiled program as portable StableHLO bytecode for CPU and CUDA,
    with the weights inside. It runs wherever JAX runs, without the framework that built
    the model (:func:`load_stablehlo`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMATS = ("onnx", "stablehlo")


class ExportUnsupported(RuntimeError):
    """The function cannot be written in the format; the message says why."""


@dataclass
class Exported:
    path: Path
    format: str
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    files: list[Path] = field(default_factory=list)
    parity: float | None = None  # max |file - jax| on the example inputs
    notes: list[str] = field(default_factory=list)


def _specs(arrays: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": n, "dtype": str(np.asarray(a).dtype), "shape": list(np.shape(a))}
        for n, a in arrays.items()
    ]


def _as_outputs(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    if isinstance(result, (tuple, list)):
        return {f"output_{i}": r for i, r in enumerate(result)}
    return {"output": result}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_stablehlo(
    fn: Callable[..., Any], example: Mapping[str, Any], directory: str | Path
) -> Exported:
    """``fn(**example)`` as ``model.stablehlo`` with ``model.json`` beside it.

    The inputs are positional in the order of ``example``; shapes are fixed to the
    example's. The program is exported for CPU and CUDA.
    """
    import jax
    from jax import export as jax_export

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = list(example)
    args = [jax.numpy.asarray(example[n]) for n in names]

    def positional(*xs: Any) -> Any:
        out = _as_outputs(fn(**dict(zip(names, xs, strict=True))))
        return tuple(out.values())

    out_names = list(_as_outputs(fn(**dict(zip(names, args, strict=True)))))
    notes: list[str] = []
    try:
        program = jax_export.export(jax.jit(positional), platforms=("cpu", "cuda"))(*args)
    except Exception as first:  # a lowering that differs per platform: export this one
        try:
            program = jax_export.export(jax.jit(positional))(*args)
            notes.append(f"exported for this platform only: {first}")
        except Exception as exc:
            raise ExportUnsupported(f"jax.export cannot serialise this function: {exc}") from exc
    file = directory / "model.stablehlo"
    file.write_bytes(bytes(program.serialize()))
    outputs = positional(*args)
    out_specs = _specs(dict(zip(out_names, outputs, strict=True)))
    meta = {
        "format": "stablehlo",
        "producer": f"jax {jax.__version__}",
        "platforms": list(program.platforms),
        "inputs": _specs(dict(zip(names, args, strict=True))),
        "outputs": out_specs,
        "sha256": sha256(file),
    }
    (directory / "model.json").write_text(json.dumps(meta, indent=1))
    back = load_stablehlo(directory)(**dict(zip(names, args, strict=True)))
    parity = max(
        float(np.max(np.abs(np.asarray(back[n]) - np.asarray(o)))) if np.size(o) else 0.0
        for n, o in zip(out_names, outputs, strict=True)
    )
    return Exported(
        file,
        "stablehlo",
        meta["inputs"],
        out_specs,
        [file, directory / "model.json"],
        parity,
        notes,
    )


def load_stablehlo(directory: str | Path) -> Callable[..., dict[str, Any]]:
    """The function :func:`export_stablehlo` wrote: ``fn(**inputs) -> {name: array}``."""
    from jax import export as jax_export

    directory = Path(directory)
    meta = json.loads((directory / "model.json").read_text())
    program = jax_export.deserialize(bytearray((directory / "model.stablehlo").read_bytes()))
    in_names = [s["name"] for s in meta["inputs"]]
    out_names = [s["name"] for s in meta["outputs"]]

    def call(**inputs: Any) -> dict[str, Any]:
        import jax.numpy as jnp

        args = [jnp.asarray(inputs[s["name"]], dtype=s["dtype"]) for s in meta["inputs"]]
        result = program.call(*args)
        result = result if isinstance(result, (tuple, list)) else (result,)
        return dict(zip(out_names, result, strict=True))

    call.inputs = in_names  # type: ignore[attr-defined]
    call.outputs = out_names  # type: ignore[attr-defined]
    return call


def export_onnx(
    fn: Callable[..., Any],
    example: Mapping[str, Any],
    directory: str | Path,
    *,
    tolerance: float = 1e-3,
) -> Exported:
    """``fn(**example)`` as ``model.onnx``, checked with ONNX Runtime when it is installed."""
    # importing the converter also imports its own examples and warns about each one it
    # cannot load; none of them matters here
    logging.getLogger("jax2onnx").setLevel(logging.ERROR)
    try:
        import jax2onnx
        import onnx
    except ImportError as exc:
        raise ExportUnsupported("ONNX export needs the packages jax2onnx and onnx") from exc
    import jax.numpy as jnp

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = list(example)
    args = [jnp.asarray(example[n]) for n in names]
    if any(a.dtype == jnp.float64 for a in args):
        raise ExportUnsupported(
            "ONNX export is float32 only here: ONNX Runtime lacks float64 kernels for "
            "several operators; export with resources.precision float32 or use stablehlo"
        )

    def positional(*xs: Any) -> Any:
        out = _as_outputs(fn(**dict(zip(names, xs, strict=True))))
        values = tuple(out.values())
        return values[0] if len(values) == 1 else values

    reference = _as_outputs(fn(**dict(zip(names, args, strict=True))))
    out_names = list(reference)
    try:
        model = jax2onnx.to_onnx(
            positional,
            [tuple(a.shape) for a in args],
            input_names=names,
            output_names=out_names,
        )
    except TypeError:
        try:  # an older converter without the naming arguments
            model = jax2onnx.to_onnx(positional, [tuple(a.shape) for a in args])
        except Exception as exc:
            raise ExportUnsupported(f"jax2onnx cannot convert this function: {exc}") from exc
    except Exception as exc:
        raise ExportUnsupported(f"jax2onnx cannot convert this function: {exc}") from exc
    file = directory / "model.onnx"
    onnx.save(model, str(file))
    in_names = [i.name for i in model.graph.input]
    produced = [o.name for o in model.graph.output]
    inputs = _specs(dict(zip(in_names, args, strict=True)))
    outputs = _specs(dict(zip(produced, reference.values(), strict=True)))
    parity: float | None = None
    notes: list[str] = []
    try:
        import onnxruntime as ort
    except ImportError:
        notes.append("not checked: onnxruntime is not installed")
    else:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(
            str(file), sess_options=options, providers=["CPUExecutionProvider"]
        )
        got = session.run(None, {n: np.asarray(a) for n, a in zip(in_names, args, strict=True)})
        parity = max(
            float(np.max(np.abs(g - np.asarray(r)))) if np.size(g) else 0.0
            for g, r in zip(got, reference.values(), strict=True)
        )
        scale = max(float(np.max(np.abs(np.asarray(r)))) for r in reference.values()) or 1.0
        if parity > tolerance * max(1.0, scale):
            file.unlink()
            raise ExportUnsupported(
                f"the ONNX file disagrees with the JAX model (max difference {parity:.3g}); "
                "it was not kept"
            )
    return Exported(file, "onnx", inputs, outputs, [file], parity, notes)


def export(
    format: str, fn: Callable[..., Any], example: Mapping[str, Any], directory: str | Path
) -> Exported:
    if format == "onnx":
        return export_onnx(fn, example, directory)
    if format == "stablehlo":
        return export_stablehlo(fn, example, directory)
    raise ExportUnsupported(f"unknown export format {format!r} (known: {', '.join(FORMATS)})")
