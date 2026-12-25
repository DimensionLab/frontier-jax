# SPDX-License-Identifier: Apache-2.0
"""Benchmark and evaluation records of a run (``frontier-bench-record/1`` and
``frontier-eval-record/1``), written below ``out_dir/records`` in a job of a Frontier server,
or with the parameter ``records: true``.

One run gives one of each: the timing under ``bench/``, the errors to the reference under
``evals/``. Records carry no paths, host names or account names.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import re
import subprocess
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

_UNITS = {
    "perf/steps_per_s": ("steps/s", "higher"),
    "perf/steps_per_s_steady": ("steps/s", "higher"),
    "perf/train_time_s": ("s", "lower"),
    "perf/compile_s": ("s", "lower"),
    "perf/latency_ms": ("ms", "lower"),
    "perf/infer_first_call_ms": ("ms", "lower"),
    "perf/mcells_per_s": ("1", "higher"),
}


def _slug(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _gpu() -> tuple[str | None, int, float | None]:
    """``(model, count, memory GiB)`` of the visible GPUs, from ``nvidia-smi``."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, 0, None
    rows = [r.split(",") for r in out.strip().splitlines() if r.strip()]
    if not rows:
        return None, 0, None
    return rows[0][0].strip(), len(rows), round(float(rows[0][1]) / 1024, 1)


def hardware(rt: Any, where: str = "local") -> dict[str, Any]:
    doc: dict[str, Any] = {
        "where": where,
        "accelerator_count": 0,
        "cpu": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release().split('-')[0]} {platform.machine()}",
    }
    if rt.platform == "cuda":
        name, _, memory = _gpu()
        doc["accelerator"] = name or str(getattr(rt.device, "device_kind", "GPU"))
        doc["accelerator_count"] = rt.count
        if memory:
            doc["accelerator_memory_gb"] = memory
    return doc


def _metric(key: str, value: float, unit: str, direction: str = "info") -> dict[str, Any]:
    return {"key": key, "value": value, "unit": unit, "direction": direction}


def build(
    *,
    framework: Any,
    example: Any,
    rt: Any,
    case: Any,
    run_state: Mapping[str, Any],
    metrics: Mapping[str, float],
    run_name: str = "",
    where: str = "local",
    date: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """``(bench record, eval record)`` of one run; either is None when there is nothing
    measured for it."""
    date = date or datetime.date.today().isoformat()
    fid = getattr(framework, "id", "jax")
    eid = getattr(example, "id", "") or "custom"
    variant = f"{rt.count}x {rt.platform}, {rt.precision}"
    base = _slug(f"{date}-{fid}-{eid}-{rt.count}{rt.platform}-{rt.precision}")[:96]
    dataset = getattr(example, "dataset", None)
    dataset_doc: dict[str, Any] | None = None
    if dataset is not None and getattr(dataset, "name", ""):
        generated = bool(getattr(dataset, "generated", False))
        dataset_doc = {
            "name": dataset.name,
            "source": f"generated: {fid} example {eid}" if generated else dataset.source,
            "licence": "none (generated)" if generated else (dataset.licence or "unknown"),
            "redistribution": "generated" if generated else "referenced",
        }
    extensions = [{"name": "frontier-jax", "version": _version("frontier-jax") or "0.1.0"}]
    subject = f"{getattr(framework, 'name', fid)} {getattr(framework, 'version', '')}".strip()
    common: dict[str, Any] = {
        "date": date,
        "evidence": "harness",
        "what": {
            "task": "train" if case.kind == "learn" else "rollout",
            "subject": subject,
            "case": eid,
            "variant": variant,
        },
        "code": {"version": _version("frontier") or "0", "extensions": extensions},
        "model": {
            "name": f"{fid}/{eid}",
            "format": "jax",
            "precision": rt.precision,
            **{k: v for k, v in case.describe().items() if k in ("architecture", "parameters")},
        },
        "hardware": hardware(rt, where),
        "settings": {
            k: v
            for k, v in case.p.items()
            if isinstance(v, (str, int, float, bool)) and not str(k).endswith(("_dir", "_note"))
        }
        | {
            "jax": rt.info()["jax"],
            "distribution": rt.distribution,
            "matmul_precision": rt.info().get("matmul_precision", ""),
        }
        | {"matmul_precision": rt.info().get("matmul_precision", "")},
        "reproduce": {
            "commands": [f"frontier run train --config framework/{fid}/{eid}"],
        },
        "source": [{"kind": "harness", "ref": f"run {run_name}" if run_name else f"{fid}/{eid}"}],
    }
    if dataset_doc:
        common["dataset"] = dataset_doc

    perf: list[dict[str, Any]] = []
    if run_state.get("train_seconds"):
        perf.append(_metric("perf/train_time_s", float(run_state["train_seconds"]), "s", "lower"))
    if run_state.get("steps_per_s"):
        perf.append(
            _metric("perf/steps_per_s", float(run_state["steps_per_s"]), "steps/s", "higher")
            | {"note": "after the first logging interval, which contains compilation"}
        )
    if run_state.get("first_interval_seconds"):
        perf.append(
            _metric("perf/compile_s", float(run_state["first_interval_seconds"]), "s", "lower")
            | {"note": "first logging interval: compilation plus its steps"}
        )
    for key, value in metrics.items():
        if key == "perf/infer_ms":
            perf.append(
                _metric("perf/latency_ms", float(value), "ms", "lower")
                | {"stat": "median", "n": 10}
            )
        elif key.startswith(("perf/", "baseline/")) and key != "perf/infer_first_call_ms":
            unit, direction = _UNITS.get(key, ("1", "info"))
            perf.append(_metric(key, float(value), unit, direction))
    bench = None
    if perf:
        bench = {
            "schema": "frontier-bench-record/1",
            "id": base,
            "title": f"{common['what']['subject']} on {eid}: {variant}",
            "suite": _bench_suite(case, rt),
            **common,
            "metrics": perf,
        }
    scores = [
        _metric(key, float(value), "1", _direction(key, example))
        for key, value in metrics.items()
        if key.startswith("eval/")
    ]
    evals = None
    if scores:
        reference = dict(case.describe().get("reference") or {})
        reference.setdefault("kind", "solver")
        reference.setdefault("name", "reference solution of the example")
        evals = {
            "schema": "frontier-eval-record/1",
            "id": base,
            "title": f"{common['what']['subject']} on {eid}: error to the reference, {variant}",
            "suite": "surrogate-accuracy" if _trains(case) else "physics-model-validation",
            **common,
            **(
                {"notes": str(case.describe()["selection"])}
                if case.describe().get("selection")
                else {}
            ),
            "reference": reference,
            "metrics": scores,
        }
        expected = getattr(example, "expected", None) or {}
        checked = [(k, e) for k, e in expected.items() if k in metrics]
        if checked:
            passed = all(e.met(float(metrics[k])) for k, e in checked)
            evals["acceptance"] = {
                "scheme": "expected metrics of the example",
                "result": "met" if passed else "not met",
                "passed": passed,
                "criteria": "; ".join(_criterion(k, e) for k, e in checked),
            }
    return bench, evals


def _criterion(key: str, expected: Any) -> str:
    if expected.direction == "lower":
        return f"{key} <= {expected.value * (1 + expected.tolerance):.6g}"
    return f"{key} >= {expected.value * (1 - expected.tolerance):.6g}"


def _trains(case: Any) -> bool:
    return case.kind == "learn" and bool(getattr(case, "trains_model", True))


def _bench_suite(case: Any, rt: Any) -> str:
    if rt.count > 1:
        return "multi-gpu-scaling"
    return "training-throughput" if _trains(case) else "reference-solver-runtime"


def _direction(key: str, example: Any) -> str:
    expected = (getattr(example, "expected", None) or {}).get(key)
    if expected is not None:
        return str(expected.direction)
    return "lower" if any(w in key for w in ("err", "l2", "rmse", "mae", "residual")) else "info"


def wanted(params: Mapping[str, Any]) -> bool:
    """Whether this run writes its records: what the parameter ``records`` says, else only in a
    job of a Frontier server (a worker sets ``FRONTIER_JOB_ID``)."""
    asked = params.get("records")
    return bool(os.environ.get("FRONTIER_JOB_ID")) if asked is None else bool(asked)


def write_records(ctx: Any, rt: Any, case: Any, metrics: Mapping[str, float]) -> list[Path]:
    """Write the run's records below ``ctx.out_dir/records`` and return the files."""
    run_name = ""
    run = getattr(ctx, "run", None)
    if run is not None:
        run_name = str(getattr(run, "name", "") or "")
    bench, evals = build(
        framework=ctx.framework,
        example=ctx.example,
        rt=rt,
        case=case,
        run_state=ctx.state.get("frontier_jax", {}),
        metrics=metrics,
        run_name=run_name,
        # Frontier keeps the output of a run on a cloud environment below `cloud-runs`
        where="cloud" if "cloud-runs" in Path(ctx.out_dir).parts else "local",
    )
    written: list[Path] = []
    for folder, doc in (("bench", bench), ("evals", evals)):
        if doc is None:
            continue
        path = ctx.out_dir / "records" / folder / doc["suite"] / f"{doc['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2) + "\n")
        written.append(path)
    return written
