# SPDX-License-Identifier: Apache-2.0
"""The tatva adapter: its catalogue, the meshes and closed-form references, and each
example through the stages on a small mesh."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("tatva")

from frontier.frameworks import registry  # noqa: E402
from frontier.frameworks.context import Context, RecordingSink, Resources  # noqa: E402

from frontier_jax.tatva.adapter import TatvaAdapter  # noqa: E402
from frontier_jax.tatva.cases import meshes  # noqa: E402
from frontier_jax.tatva.cases.dynamics import rod_tip  # noqa: E402
from frontier_jax.tatva.cases.static import kirsch, uniaxial_neo_hookean  # noqa: E402

FRAMEWORK = "frontier_jax.tatva"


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
    assert fw.id == "tatva"
    assert set(fw.examples) == set(TatvaAdapter.cases)
    assert fw.capabilities.distribution == ("single",)
    assert "distribution:processes" in fw.unsupported


def test_plate_mesh_covers_the_half_plate() -> None:
    points, quads = meshes.plate_with_hole(1.0, 2.0, 0.05, 10, 24, 20.0)
    x, y = np.moveaxis(points[quads], -1, 0)
    signed = 0.5 * np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1)
    assert np.all(signed > 0)  # counter-clockwise
    # the half plate without the half hole (the hole is a polygon of 24 chords)
    np.testing.assert_allclose(signed.sum(), 2.0 - 0.5 * np.pi * 0.05**2, rtol=1e-4)
    assert np.isclose(points[:, 0].max(), 1.0) and points[:, 0].min() == 0.0
    assert np.isclose(np.hypot(*points[:25].T), 0.05).all()


def test_box_mesh_has_positive_tetrahedra_and_a_closed_surface() -> None:
    points, tets = meshes.box_tetrahedra((3.0, 1.0, 2.0), (3, 2, 2))
    p = points[tets]
    volume = (
        np.einsum("ki,ki->k", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6
    )
    assert np.all(volume > 0)
    np.testing.assert_allclose(volume.sum(), 6.0)
    surface = meshes.boundary_triangles(tets)
    assert len(surface) == 2 * 2 * (3 * 2 + 2 * 2 + 3 * 2)
    averaged = meshes.nodal_average(np.ones(len(tets)), tets, len(points))
    np.testing.assert_allclose(averaged, 1.0)


def test_closed_form_references() -> None:
    # Kirsch: three times the remote stress at the top of the hole, the remote stress far away
    edge, far = np.array([0.0, 0.05]), np.array([0.0, 50.0])
    np.testing.assert_allclose(kirsch(edge, 0.05, 2.0), [6.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(kirsch(far, 0.05, 2.0), [2.0, 0.0, 0.0], atol=1e-5)
    # neo-Hookean: no stress at rest, Young's modulus as the initial slope
    mu, lmbda = 500.0, 1000.0
    lateral, stress = uniaxial_neo_hookean(np.array([1.0, 1.0 + 1e-6]), mu, lmbda)
    young = mu * (3 * lmbda + 2 * mu) / (lmbda + mu)
    assert abs(stress[0]) < 1e-9 and abs(lateral[0] - 1.0) < 1e-12
    np.testing.assert_allclose(stress[1] / 1e-6, young, rtol=1e-4)
    # rod: the end reaches twice the static elongation when the reflected wave returns
    speed = np.sqrt(200.0)
    np.testing.assert_allclose(rod_tip(np.array([20.0 / speed]), 5.0, 10.0, 1.0, 200.0, 1.0), 0.5)


@pytest.mark.slow
def test_plate_with_hole_runs_every_stage(tmp_path: Path) -> None:
    ctx, sink = _context(tmp_path, "linear-elasticity", steps=2)
    adapter = TatvaAdapter()
    adapter.prepare(ctx)
    adapter.train(ctx)
    metrics = adapter.evaluate(ctx)
    assert metrics is not None
    assert metrics["eval/residual"] < 1e-9
    # the coarse mesh has the stress of Kirsch's solution around the hole within 3 %
    assert metrics["eval/stress_concentration_rel_err"] < 0.03
    assert metrics["eval/sigma_xx_rel_l2"] < 0.03
    assert 2.0 < metrics["eval/stress_concentration"] < 3.0
    logged = [values for _, values in sink.seen.metrics if "sim/residual" in values]
    assert logged[-1]["sim/load"] == pytest.approx(1.0)

    assert adapter.export(ctx, "stablehlo")
    report = json.loads((ctx.export_dir / "stablehlo" / "export_report.json").read_text())
    assert report["parity_max_abs"] < 1e-9
    # twice the traction, twice the displacement
    case = adapter.case
    once = adapter.infer(ctx, {"traction": np.asarray(0.01)})
    twice = adapter.infer(ctx, {"traction": np.asarray(0.02)})
    np.testing.assert_allclose(
        np.asarray(twice["displacement"]),
        2 * np.asarray(once["displacement"]),
        rtol=1e-8,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(once["displacement"]), case.displacement(adapter.state), rtol=1e-7, atol=1e-12
    )

    adapter.visualise(ctx)
    seen = dict(sink.seen.fields)
    assert set(seen) == {"hole", "loading"}
    assert "sigma_xx" in seen["hole"]["fields"] and "sigma_xx" in seen["hole"]["reference"]
    assert np.asarray(seen["loading"]["fields"]["von_mises"]).shape == (3, case.nodes)


@pytest.mark.slow
def test_neo_hookean_bar_follows_the_closed_form(tmp_path: Path) -> None:
    ctx, sink = _context(tmp_path, "hyperelastic-3d", cells=[4, 1, 1], steps=3)
    adapter = TatvaAdapter()
    adapter.train(ctx)
    metrics = adapter.evaluate(ctx)
    assert metrics is not None
    assert metrics["eval/stretch"] == pytest.approx(1.5)
    assert metrics["eval/stress_rel_err"] < 1e-6
    assert metrics["eval/lateral_stretch_rel_err"] < 1e-6
    assert metrics["eval/curve_rel_l2"] < 1e-6
    adapter.visualise(ctx)
    seen = dict(sink.seen.fields)
    assert set(seen) == {"bar", "stretching", "stress-stretch"}
    assert np.asarray(seen["stretching"]["cells"]).shape[1] == 3


@pytest.mark.slow
def test_bar_wave_balances_energy_and_follows_the_rod(tmp_path: Path) -> None:
    ctx, sink = _context(tmp_path, "elastodynamics-3d", cells=[20, 2, 2], steps=60, frame_every=20)
    adapter = TatvaAdapter()
    adapter.train(ctx)
    metrics = adapter.evaluate(ctx)
    assert metrics is not None
    assert metrics["eval/replay_rel_err"] < 1e-9
    assert metrics["eval/energy_balance"] < 0.05
    assert metrics["eval/tip_rel_l2"] < 0.15
    assert adapter.export(ctx, "stablehlo")
    adapter.visualise(ctx)
    seen = dict(sink.seen.fields)
    assert set(seen) == {"tip", "wave"}
    assert np.asarray(seen["wave"]["fields"]["u_x"]).shape[0] == 4
