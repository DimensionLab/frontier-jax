# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""The XLB adapter: its reference tables, and its examples through the Frontier lifecycle
with parameters small enough for a CPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("xlb")

from frontier.frameworks import registry  # noqa: E402
from frontier.frameworks.context import Context, RecordingSink, Resources  # noqa: E402

from frontier_jax.xlb.adapter import XlbAdapter  # noqa: E402
from frontier_jax.xlb.cases import cavity, inverse, sphere  # noqa: E402

FRAMEWORK = "frontier_jax.xlb"


def _context(tmp_path: Path, example: str, **params: Any) -> tuple[Context, RecordingSink]:
    fw = registry.get(FRAMEWORK)
    ex = fw.example(example)
    sink = RecordingSink()
    ctx = Context(
        framework=fw,
        example=ex,
        out_dir=tmp_path / "out",
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "work",
        params={**ex.params, **ex.smoke, **params},
        smoke=True,
        sink=sink,
        resources=Resources(),
    )
    return ctx, sink


def _lifecycle(ctx: Context) -> tuple[XlbAdapter, dict[str, float]]:
    adapter = XlbAdapter()
    adapter.prepare(ctx)
    adapter.train(ctx)
    metrics = dict(adapter.evaluate(ctx) or {})
    adapter.export(ctx, "stablehlo")
    adapter.visualise(ctx)
    return adapter, metrics


def _logged(sink: RecordingSink, key: str) -> list[float]:
    return [values[key] for _, values in sink.seen.metrics if key in values]


# -- data that needs no solver --------------------------------------------------------------


def test_catalogue_matches_the_adapter() -> None:
    fw = registry.get(FRAMEWORK)
    assert fw.id == "xlb"
    assert set(fw.examples) == set(XlbAdapter.cases)
    assert "devices" in fw.capabilities.distribution
    assert fw.why_not("export:onnx") is not None
    assert fw.why_not("distribution:devices", fw.example("density-target-2d")) is not None


def test_ghia_tables_are_consistent() -> None:
    assert len(cavity.GHIA_Y) == len(cavity.GHIA_X) == 17
    assert list(cavity.GHIA_Y) == sorted(cavity.GHIA_Y)
    assert list(cavity.GHIA_X) == sorted(cavity.GHIA_X)
    assert set(cavity.GHIA_U) == set(cavity.GHIA_V) == {100, 400, 1000}
    for reynolds in cavity.GHIA_U:
        u, v = cavity.GHIA_U[reynolds], cavity.GHIA_V[reynolds]
        assert len(u) == len(v) == 17
        # no-slip floor, the lid moving at unit speed, no flow through the side walls
        assert (u[0], u[-1], v[0], v[-1]) == (0.0, 1.0, 0.0, 0.0)
        # the primary vortex: backflow at mid-height, upward on the left, downward on the right
        assert u[8] < 0 and v[1] > 0 and v[-2] < 0


def test_target_patterns() -> None:
    # the letter N of the upstream example covers 5608 of 128 x 128 nodes (its printed
    # "expected initial loss" of 0.342285)
    assert int(inverse.target_pattern("n_letter", 128, 0.5).sum()) == 5608
    disc = inverse.target_pattern("circle", 64, 0.5)
    assert abs(float(disc.mean()) - 0.5) < 0.01 and disc[32, 32] == 1.0 and disc[0, 0] == 0.0
    board = inverse.target_pattern("checkerboard", 64, 0.5)
    assert float(board.mean()) == 0.5 and board[0, 0] == 1.0 and board[0, 16] == 0.0
    cross = inverse.target_pattern("cross", 64, 0.5)
    assert cross[32, 32] == 1.0 and cross[8, 8] == 0.0
    with pytest.raises(ValueError, match="unknown target"):
        inverse.target_pattern("star", 32, 0.5)


def test_schiller_naumann() -> None:
    assert sphere.schiller_naumann(10.0) == pytest.approx(4.152, abs=2e-3)
    # the Stokes limit
    assert sphere.schiller_naumann(1e-3) * 1e-3 == pytest.approx(24.0, rel=2e-3)


# -- the lifecycle --------------------------------------------------------------------------


@pytest.mark.slow
def test_cavity_lifecycle(tmp_path: Path) -> None:
    ctx, sink = _context(
        tmp_path, "lid-driven-cavity-2d", grid=24, steps=400, log_every=100, frame_every=100
    )
    adapter, metrics = _lifecycle(ctx)

    # mass is conserved and the flow has started
    assert _logged(sink, "sim/mean_density")[-1] == pytest.approx(1.0, abs=1e-3)
    assert 0.5 < _logged(sink, "sim/max_speed")[-1] <= 1.05
    assert _logged(sink, "perf/mcells_per_s")[-1] > 0
    # compared with Ghia's tables; a 24-node cavity after 400 steps is far from them
    assert set(metrics) >= {"eval/u_rms", "eval/u_max", "eval/v_rms", "eval/v_max"}
    assert 0 < metrics["eval/u_rms"] < 0.5

    case = adapter.case
    assert case is not None
    assert case.describe()["reference"]["kind"] == "published benchmark"
    assert case.cells() == 24 * 24

    samples = dict(sink.seen.fields)
    assert set(samples) >= {"final", "centreline-u", "centreline-v", "rollout"}
    assert samples["final"]["fields"]["u_magnitude"].shape == (24, 24)
    assert samples["rollout"]["fields"]["u"].shape == (5, 24, 24)
    assert set(samples["centreline-u"]["fields"]) == {"u"}
    assert set(samples["centreline-u"]["reference"]) == {"u"}
    # the lid row moves at the lid speed, in the direction of x
    assert samples["final"]["fields"]["u"][12, -1] == pytest.approx(1.0, abs=0.02)

    exported = sink.seen.exports[-1]
    assert exported["format"] == "stablehlo" and exported["path"].is_file()
    report = json.loads((exported["path"].parent / "export_report.json").read_text())
    assert report["parity_max_abs"] < 1e-5
    assert [o["name"] for o in report["outputs"]] == ["f_next", "rho", "u"]

    # inference is one lattice step from given populations
    f = np.asarray(case.example_inputs()["f"])
    out = adapter.infer(ctx, {"f": f})
    assert np.asarray(out["f_next"]).shape == f.shape
    assert np.asarray(out["u"]).shape == (2, 24, 24)
    assert float(np.abs(np.asarray(out["u"])).max()) > 0  # the lid has set the fluid moving


@pytest.mark.slow
def test_cavity_restores_from_its_checkpoint(tmp_path: Path) -> None:
    ctx, sink = _context(
        tmp_path, "lid-driven-cavity-2d", grid=16, steps=60, log_every=30, frame_every=0
    )
    first = XlbAdapter()
    first.train(ctx)
    saved = sink.seen.checkpoints[-1]["path"]
    ctx.checkpoint_path = saved
    second = XlbAdapter()
    second.load(ctx)
    assert np.allclose(np.asarray(second.state["f"]), np.asarray(first.state["f"]))
    assert np.array_equal(
        np.asarray(second.state["missing_mask"]), np.asarray(first.state["missing_mask"])
    )


@pytest.mark.slow
def test_cavity_without_a_table_has_no_reference(tmp_path: Path) -> None:
    ctx, _ = _context(
        tmp_path, "lid-driven-cavity-2d", grid=16, steps=20, log_every=10, frame_every=0,
        reynolds=200.0,
    )  # fmt: skip
    adapter = XlbAdapter()
    adapter.train(ctx)
    metrics = adapter.evaluate(ctx) or {}
    assert not any(key.startswith("eval/") for key in metrics)
    assert adapter.case is not None
    assert adapter.case.describe()["reference"]["kind"] == "none"


@pytest.mark.slow
def test_density_target_lifecycle(tmp_path: Path) -> None:
    ctx, sink = _context(
        tmp_path, "density-target-2d", grid=32, sim_steps=10, steps=12, log_every=4, eval_every=4
    )
    adapter, metrics = _lifecycle(ctx)

    losses = _logged(sink, "train/loss")
    # gradient descent through the solver lowers the loss from its blank-frame start
    assert losses[-1] < losses[0] < float(np.mean(np.asarray(adapter.case.target))) + 1e-6
    assert 0 < metrics["eval/rel_l2"] < 1.0
    samples = dict(sink.seen.fields)
    assert "density" in samples["final"]["fields"] and "density" in samples["final"]["reference"]
    assert samples["evolution"]["fields"]["density"].shape == (11, 32, 32)
    # the populations stay within the bounds the projection keeps
    f = np.asarray(adapter.state["f"])
    assert float(f.min()) > 0
    # zeros as the perturbation reproduce the evaluated density
    out = adapter.infer(ctx, adapter.case.example_inputs())
    assert np.allclose(np.asarray(out["density"]), samples["final"]["fields"]["density"], atol=1e-5)


@pytest.mark.slow
def test_sphere_lifecycle_after_a_2d_case(tmp_path: Path) -> None:
    # XLB keeps its velocity set in a process-wide default: a D2Q9 case built first must
    # keep working after a D3Q19 case was built in the same process
    flat, _ = _context(
        tmp_path / "flat", "lid-driven-cavity-2d", grid=16, steps=20, log_every=10, frame_every=0
    )
    cavity_adapter = XlbAdapter()
    cavity_adapter.train(flat)

    ctx, sink = _context(
        tmp_path / "sphere", "flow-past-sphere-3d",
        grid=[40, 16, 16], sphere_radius=2, steps=60, log_every=20, frame_every=20,
    )  # fmt: skip
    adapter, metrics = _lifecycle(ctx)
    assert metrics["eval/cd"] > 0
    assert metrics["eval/cd_reference"] == pytest.approx(
        sphere.schiller_naumann(metrics["eval/reynolds"])
    )
    assert len(_logged(sink, "sim/cd")) == 3
    samples = dict(sink.seen.fields)
    assert samples["final"]["fields"]["u_magnitude"].shape == (40, 16, 16)
    assert samples["midplane"]["fields"]["u_magnitude"].shape == (40, 16)
    assert samples["rollout"]["fields"]["u_magnitude"].shape == (4, 40, 16, 16)

    # the 2D case still evaluates and traces new functions
    again = cavity_adapter.evaluate(flat) or {}
    assert "eval/u_rms" in again


_TWO_DEVICES = """
    import json
    import pathlib
    import sys
    import jax
    import numpy as np
    from frontier.frameworks import registry
    from frontier.frameworks.context import Context, RecordingSink, Resources
    from frontier_jax.runtime.devices import Runtime
    from frontier_jax.xlb.adapter import XlbAdapter
    from frontier_jax.xlb.cases.cavity import LidDrivenCavity

    devices = tuple(jax.devices())[:2]
    if len(devices) < 2:
        print(json.dumps({"skip": f"JAX sees {len(devices)} device"}))
        sys.exit(0)
    platform = "cuda" if devices[0].platform == "gpu" else "cpu"
    out = pathlib.Path(sys.argv[1])
    params = {"grid": 32, "steps": 200, "log_every": 100, "frame_every": 100, "film": False}

    # one device, marched directly
    one = LidDrivenCavity(params, Runtime(devices=devices[:1], platform=platform), data_dir=out)
    one.ensure_built()
    run = jax.jit(lambda s: jax.lax.scan(lambda c, i: (one.step(c, i), None), s,
                                         jax.numpy.arange(200))[0])
    single = run(one.initial(jax.random.PRNGKey(0)))

    # two devices, through the whole lifecycle
    fw = registry.get("frontier_jax.xlb")
    ex = fw.example("lid-driven-cavity-2d")
    sink = RecordingSink()
    ctx = Context(framework=fw, example=ex, out_dir=out / "out", data_dir=out / "data",
                  work_dir=out / "work", params={**ex.params, **ex.smoke, **params}, smoke=True,
                  sink=sink, resources=Resources())
    adapter = XlbAdapter()
    adapter.rt = Runtime(devices=devices, platform=platform, distribution="devices")
    adapter.train(ctx)
    metrics = adapter.evaluate(ctx)
    adapter.export(ctx, "stablehlo")
    adapter.visualise(ctx)
    split = adapter.state["f"]
    print(json.dumps({
        "difference": float(np.max(np.abs(np.asarray(single["f"]) - np.asarray(split)))),
        "devices": [len(single["f"].devices()), len(split.devices())],
        "u_rms": [one.evaluate(single)["eval/u_rms"], metrics["eval/u_rms"]],
        "samples": sorted(name for name, _ in sink.seen.fields),
        "exports": [e["format"] for e in sink.seen.exports],
    }))
"""


@pytest.mark.slow
def test_cavity_split_across_two_devices(tmp_path: Path) -> None:
    """XLB's own distribution (``xlb.distribute``) across two devices gives the populations
    of one device, and the lifecycle (train, evaluate, export, visualise) runs on the split
    grid. Runs on two GPUs where JAX sees them, on two emulated CPU devices otherwise; in a
    child process, since the device count is fixed when JAX starts."""
    env = dict(os.environ)
    env.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_TWO_DEVICES), str(tmp_path)],
        capture_output=True, text=True, env=env, timeout=3600, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    if "skip" in result:
        pytest.skip(result["skip"])
    assert result["devices"] == [1, 2]
    assert result["difference"] < 1e-5
    assert result["u_rms"][0] == pytest.approx(result["u_rms"][1], abs=1e-5)
    assert result["samples"] == ["centreline-u", "centreline-v", "final", "rollout"]
    assert result["exports"] == ["stablehlo"]
