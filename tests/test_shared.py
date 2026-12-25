# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""What the six frameworks share: the catalogues, field samples with a reference, records,
and a step spread over two devices."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from frontier.frameworks import registry

from frontier_jax import records
from frontier_jax.adapter import JaxAdapter
from frontier_jax.case import FieldSample

FRAMEWORKS = ("jinns", "exponax", "pdequinox", "xlb", "jaxsso", "tatva")


@pytest.mark.parametrize("name", FRAMEWORKS)
def test_every_example_has_a_case(name: str) -> None:
    framework = registry.get(f"frontier_jax.{name}")
    module, _, cls = framework.runtime.adapter.partition(":")
    adapter = getattr(importlib.import_module(module), cls)
    assert issubclass(adapter, JaxAdapter)
    assert set(framework.examples) == set(adapter.cases)
    for example in framework.examples.values():
        assert example.smoke and example.problem and example.source, example.id
        assert example.plots and example.view.fields, example.id
        assert not [f for f in example.view.fields if f.endswith(("_reference", "_error"))]


def test_every_framework_pins_the_same_jax() -> None:
    pins = {
        name: tuple(
            r
            for r in registry.get(f"frontier_jax.{name}").environment.python
            if r.startswith("jax")
        )
        for name in FRAMEWORKS
    }
    assert len(set(pins.values())) == 1, pins
    jax, plugin = (p.split("==")[1].split(";")[0] for p in pins["jinns"] if "==" in p)
    assert jax == plugin  # jaxlib ignores a CUDA plugin of another version


def test_a_field_with_a_reference_is_split() -> None:
    u, r = np.ones(4), np.zeros(4)
    sample = FieldSample(
        "s", {"u": u, "u_reference": r, "u_error": abs(u - r), "force": u, "x_error": u}
    )
    fields, reference = sample.split()
    assert set(fields) == {"u", "force", "x_error"}  # x has no reference: x_error is a field
    assert set(reference) == {"u"} and reference["u"] is r


def _records(count: int, kind: str = "learn") -> tuple[Any, Any]:
    framework = registry.get("frontier_jax.pdequinox")
    rt = SimpleNamespace(
        count=count,
        platform="cpu",
        precision="float32",
        distribution="devices" if count > 1 else "single",
        device=None,
        info=lambda: {"jax": "0"},
    )
    case = SimpleNamespace(
        kind=kind,
        p={"steps": 10, "data_dir": "/somewhere", "network": {}},
        describe=lambda: {"parameters": 5, "reference": {"kind": "solver", "name": "direct"}},
    )
    return records.build(
        framework=framework,
        example=framework.example("poisson-unet-1d"),
        rt=rt,
        case=case,
        run_state={"train_seconds": 2.0, "steps_per_s": 5.0},
        metrics={"eval/rel_l2": 0.1, "perf/infer_ms": 1.0},
        date="2026-01-02",
    )


def test_records_name_their_suite_and_carry_no_paths() -> None:
    bench, evals = _records(1)
    assert bench["suite"] == "training-throughput" and evals["suite"] == "surrogate-accuracy"
    assert "/somewhere" not in str(bench)
    assert bench["dataset"]["redistribution"] == "generated"
    assert {m["key"] for m in bench["metrics"]} == {
        "perf/train_time_s",
        "perf/steps_per_s",
        "perf/latency_ms",
    }
    assert _records(2)[0]["suite"] == "multi-gpu-scaling"
    assert _records(1, "simulate")[1]["suite"] == "physics-model-validation"


_TWO_DEVICES = """
import jax, jax.numpy as jnp, numpy as np
from frontier_jax.runtime import Runtime, parallel
rt = Runtime(devices=tuple(jax.devices()), platform="cpu", distribution="devices")
assert rt.count == 2
def loss(w, key, data):
    # as frameworks batch: one branch depends on the device's key, the other does not
    order = jax.lax.cond(
        data[0, 0] < 1, lambda: jax.random.permutation(key, 6), lambda: jnp.arange(6)
    )
    row = data[order[0]]
    return jnp.sum(w * row), {"first": row[0]}
data = parallel.replicate(rt, jnp.arange(12.0).reshape(6, 2))
w = parallel.replicate(rt, jnp.ones(2))
key = jax.random.PRNGKey(3)
value, aux, grads = jax.jit(parallel.value_and_grad(rt, loss))(w, key, data)
each = [jax.value_and_grad(loss, has_aux=True)(jnp.ones(2), k, data) for k in jax.random.split(key)]
np.testing.assert_allclose(value, np.mean([v for (v, _), _ in each]))
np.testing.assert_allclose(aux["first"], np.mean([a["first"] for (_, a), _ in each]))
np.testing.assert_allclose(grads, np.mean([g for _, g in each], axis=0))
double = parallel.map_batch(rt, lambda x: 2 * x)(parallel.shard(rt, jnp.arange(4.0)))
np.testing.assert_allclose(double, [0, 2, 4, 6])
"""


def test_a_step_on_two_devices_is_the_mean_of_both() -> None:
    pytest.importorskip("jax")
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    done = subprocess.run(
        [sys.executable, "-c", _TWO_DEVICES], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_no_example_selects_by_a_test_metric() -> None:
    for name in FRAMEWORKS:
        framework = registry.get(f"frontier_jax.{name}")
        module, _, cls = framework.runtime.adapter.partition(":")
        cases = getattr(importlib.import_module(module), cls).cases
        for example in framework.examples.values():
            target, _, case = cases[example.id].partition(":")
            defaults = getattr(importlib.import_module(target), case).defaults
            best = str({**defaults, **example.params}.get("best_metric", ""))
            assert not best.startswith("eval/"), example.id


def test_large_grids_are_thinned_for_the_viewers() -> None:
    big = FieldSample(
        "v", {"q": np.zeros((100, 32, 32, 32), np.float16)}, times=np.arange(100.0), spacing=0.5
    )
    small = big.thinned(1.0)
    assert small.fields["q"].size * 4 <= 1e6
    assert len(small.times) == small.fields["q"].shape[0] and small.spacing[0] > 0.5
    assert big.thinned(1e4) is big


def test_the_model_best_on_validation_is_returned_and_saved(tmp_path: Any) -> None:
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("optax")
    import jax

    from frontier_jax.case import LearnCase
    from frontier_jax.loops import fit
    from frontier_jax.runtime import Runtime, checkpoint

    class Passing(LearnCase):
        """Training drives ``w`` to 10; the validation data like ``w`` near 3."""

        def init(self, key: Any) -> Any:
            return jnp.zeros(())

        def loss(self, state: Any, key: Any, data: Any = None) -> tuple[Any, dict[str, Any]]:
            return (state - 10.0) ** 2, {}

        def validate(self, state: Any) -> dict[str, float]:
            return {"val/away": abs(float(state) - 3.0)}

    rt = Runtime(devices=tuple(jax.devices("cpu")[:1]), platform="cpu")
    params = {"steps": 10, "log_every": 1, "eval_every": 1, "best_metric": "val/away"}
    case = Passing({**params, "optimiser": "sgd", "learning_rate": 0.05}, rt, data_dir=tmp_path)
    saved: list[tuple[Any, bool]] = []
    ctx = SimpleNamespace(
        resume_from=None,
        checkpoint_dir=tmp_path,
        framework=None,
        example=None,
        checkpoint=lambda path, step, metrics, best: saved.append((path, best)),
        log=lambda values, step=None: None,
        progress=lambda fraction, message: None,
        should_stop=lambda: False,
    )
    done = fit(case, rt, ctx)
    assert done.step == 10
    assert abs(float(done.state) - 3.0) < 0.6  # the last value is 6.5
    path, best = saved[-1]
    kept = checkpoint.load(path, {"params": jnp.zeros(())}, allow_extra=True)["params"]
    assert best and float(kept) == float(done.state)


def test_records_are_written_in_a_server_job_or_when_asked(monkeypatch):
    from frontier_jax.records import wanted

    monkeypatch.delenv("FRONTIER_JOB_ID", raising=False)
    assert not wanted({}) and wanted({"records": True})
    monkeypatch.setenv("FRONTIER_JOB_ID", "x")
    assert wanted({}) and not wanted({"records": False})
