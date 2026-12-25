# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""The JaxSSO adapter: its catalogue, one shape optimisation through every stage, the
SAP2000 benchmark, the grid shell on a small stand-in mesh, and the seismic march."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("JaxSSO")

from frontier.frameworks import registry  # noqa: E402
from frontier.frameworks.context import Context, RecordingSink, Resources  # noqa: E402

from frontier_jax.jaxsso.adapter import JaxssoAdapter  # noqa: E402

FRAMEWORK = "frontier_jax.jaxsso"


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
        params={**ex.params, **ex.smoke, "compile_cache": False, **params},
        smoke=True,
        sink=sink,
        resources=Resources(precision="float64"),
    )
    return ctx, sink


def test_catalogue_matches_the_adapter() -> None:
    fw = registry.get(FRAMEWORK)
    assert fw.id == "jaxsso"
    assert set(fw.examples) == set(JaxssoAdapter.cases)
    assert fw.capabilities.precision == ("float64",)
    assert "precision:float32" in fw.unsupported


@pytest.mark.slow
def test_truss_shape_optimisation_runs_every_stage(tmp_path: Path) -> None:
    ctx, sink = _context(tmp_path, "truss-3d-shape", steps=8, log_every=4, eval_every=4)
    adapter = JaxssoAdapter()
    adapter.prepare(ctx)
    adapter.train(ctx)
    metrics = adapter.evaluate(ctx)
    assert metrics is not None
    # the initial strain energy is the value the upstream notebook prints (3,665.72 J)
    assert metrics["eval/initial_rel_err"] < 1e-5
    assert metrics["eval/strain_energy"] < metrics["eval/strain_energy_initial"]
    assert metrics["eval/reduction"] > 0.05
    logged = [values for _, values in sink.seen.metrics if "train/strain_energy" in values]
    assert logged and np.isfinite(logged[-1]["train/strain_energy"])

    exported = adapter.export(ctx, "stablehlo")
    assert exported
    report = json.loads((ctx.export_dir / "stablehlo" / "export_report.json").read_text())
    assert report["parity_max_abs"] < 1e-9
    assert [o["name"] for o in report["outputs"]] == ["displacement", "strain_energy"]

    out = adapter.infer(ctx, adapter.case.example_inputs())
    assert np.asarray(out["displacement"]).shape == (28, 6)
    np.testing.assert_allclose(
        float(out["strain_energy"]), metrics["eval/strain_energy"], rtol=1e-8
    )

    adapter.visualise(ctx)
    name, payload = sink.seen.fields[-1]
    assert name == "evolution" and payload["kind"] == "mesh"
    assert np.asarray(payload["cells"]).shape == (80, 2)
    frames = len(payload["times"])
    assert frames == 3  # the start and two recorded iterations
    assert np.asarray(payload["fields"]["displacement"]).shape == (frames, 28)
    assert np.asarray(payload["meta"]["positions"]).shape == (frames, 28, 3)


@pytest.mark.slow
def test_bounds_hold_after_every_update(tmp_path: Path) -> None:
    ctx, _ = _context(tmp_path, "truss-3d-shape", steps=6, log_every=3, learning_rate=5.0)
    adapter = JaxssoAdapter()
    adapter.train(ctx)
    case = adapter.case
    x = np.asarray(adapter.state["x"])
    assert np.all(x >= case.s.lower - 1e-12) and np.all(x <= case.s.upper + 1e-12)


@pytest.mark.slow
def test_parabolic_arch_agrees_with_sap2000(tmp_path: Path) -> None:
    ctx, _ = _context(tmp_path, "arch-sap2000", steps=2, log_every=2, eval_every=0)
    adapter = JaxssoAdapter()
    case = adapter._ready(ctx)
    # JaxSSO's own acceptance bound against the SAP2000 strain energy 3503.7935
    assert abs(case.built["energy"] - 3503.7935) / 3503.7935 < 1e-3
    # the sine arch the optimisation starts from bends: its strain energy is far higher
    assert case.start["energy"] > 5 * case.built["energy"]


@pytest.mark.slow
def test_gridshell_on_a_small_mesh_without_a_download(tmp_path: Path) -> None:
    """The grid-shell structure built from a file of the upstream layout, with the
    normalised gradient of the upstream optimiser."""
    import jax

    from frontier_jax.jaxsso.cases.shape import ShapeOptimisation
    from frontier_jax.runtime import configure

    n = 7
    xs, ys = np.meshgrid(np.linspace(0, 12, n), np.linspace(0, 12, n), indexing="ij")
    zs = 2.0 * np.sin(np.pi * xs / 12) * np.sin(np.pi * ys / 12)
    vertices = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            faces += [[a, b, c], [a, c, d]]
    edge = (xs.ravel() == 0) | (xs.ravel() == 12) | (ys.ravel() == 0) | (ys.ravel() == 12)
    path = tmp_path / "Station.json"
    path.write_text(
        json.dumps({"vertices": vertices.tolist(), "faces": faces, "vertex_is_red": edge.tolist()})
    )

    def fetch(url: str, name: str | None = None, sha256: str | None = None) -> Path:
        return path

    rt = configure(device="cpu", precision="float64", compile_cache=False)
    case = ShapeOptimisation(
        {
            "structure": "gridshell_station",
            "solver": "sparse",
            "normalise_gradient": True,
            "optimiser": "sgd",
            "learning_rate": 0.1,
        },
        rt,
        data_dir=tmp_path,
        fetch=fetch,
    )
    case.ensure_built()
    assert case.s.published == {}  # the upstream numbers belong to the upstream mesh
    state = case.init(None)
    (value, terms), grad = jax.value_and_grad(case.loss, has_aux=True)(state, None)
    # the value is the strain energy, the gradient has unit largest entry
    np.testing.assert_allclose(float(value), case.start["energy"], rtol=1e-10)
    np.testing.assert_allclose(float(np.max(np.abs(np.asarray(grad["x"])))), 1.0, rtol=1e-12)
    assert float(terms["relative_strain_energy"]) == pytest.approx(1.0)
    stepped = {"x": state["x"] - 0.1 * grad["x"]}
    assert case.evaluate(stepped)["eval/strain_energy"] < case.start["energy"]


@pytest.mark.slow
def test_bridge_march_matches_one_integration_and_modal_superposition(tmp_path: Path) -> None:
    ctx, sink = _context(
        tmp_path, "bridge-seismic-dynamics", steps=6, substeps=5, log_every=3, frame_every=2
    )
    adapter = JaxssoAdapter()
    adapter.train(ctx)
    metrics = adapter.evaluate(ctx)
    assert metrics is not None
    # stopping and continuing the Newmark integration changes nothing
    assert metrics["eval/restart_rel_err"] < 1e-9
    # the first frequency is the 2.343 Hz of the upstream notebook
    assert metrics["eval/frequency_1_rel_err"] < 1e-3
    assert metrics["eval/rel_l2"] < 2e-2
    adapter.visualise(ctx)
    names = [name for name, _ in sink.seen.fields]
    assert names == ["crown-drift", "earthquake"]
    quake = dict(sink.seen.fields)["earthquake"]
    assert np.asarray(quake["fields"]["displacement"]).shape == (4, 49)
