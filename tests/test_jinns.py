# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""jinns in Frontier: the reference solutions, how a step's batch follows its key, which
parameters are trained, and the smallest example through every stage."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("equinox")
if importlib.util.find_spec("jinns") is None:
    pytest.skip("jinns is not installed", allow_module_level=True)

from frontier_jax.jinns.cases.base import draw, load_jinns, terms  # noqa: E402

load_jinns()  # CPython 3.12.3 needs jinns imported this way; afterwards a plain import works
pytest.importorskip("jinns")

FRAMEWORK = "frontier_jax.jinns"


def context(tmp_path: Path, example: str, **params: Any) -> tuple[Any, Any]:
    from frontier.frameworks import registry
    from frontier.frameworks.context import Context, RecordingSink, Resources

    framework = registry.get(FRAMEWORK)
    spec = framework.example(example)
    sink = RecordingSink()
    ctx = Context(
        framework=framework,
        example=spec,
        out_dir=tmp_path / "out",
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "work",
        params={**spec.params, **spec.smoke, **params},
        smoke=True,
        sink=sink,
        resources=Resources(),
    )
    return ctx, sink


def case_of(tmp_path: Path, example: str, **params: Any) -> Any:
    from frontier_jax.jinns.adapter import JinnsAdapter

    ctx, _ = context(tmp_path, example, **params)
    case = JinnsAdapter().make_case(ctx)
    case.ensure_built()
    return case


def test_framework_file_is_valid() -> None:
    from frontier.frameworks import registry

    from frontier_jax.jinns.adapter import JinnsAdapter

    framework = registry.get(FRAMEWORK)
    assert framework.id == "jinns"
    assert set(framework.examples) == set(JinnsAdapter.cases)


def test_cole_hopf_solution_of_burgers() -> None:
    from frontier_jax.jinns.cases.spacetime import burgers_exact

    x = np.linspace(-1.0, 1.0, 65)
    u = burgers_exact(x, np.array([0.0, 0.5, 1.0]), 0.01 / np.pi)
    assert u.shape == (65, 3)
    np.testing.assert_allclose(u[:, 0], -np.sin(np.pi * x), atol=1e-9)
    np.testing.assert_allclose(u[[0, -1]], 0.0, atol=1e-9)  # the walls
    np.testing.assert_allclose(u, -u[::-1], atol=1e-9)  # odd in x
    # the front at x = 0 steepens
    middle = len(x) // 2
    slope = np.abs(u[middle + 1] - u[middle - 1])
    assert slope[2] > 5.0 * slope[0]


@pytest.mark.slow
def test_fisher_kpp_reference_keeps_its_boundary_condition() -> None:
    from frontier_jax.jinns.cases.spacetime import fisher_kpp_reference

    x, t = np.linspace(-1.0, 1.0, 21), np.linspace(0.0, 1.0, 5)
    settings = {"diffusion": 1.0, "growth": 3.0, "competition": 3.0, "width": 0.2}
    absorbed = fisher_kpp_reference(x, t, boundary="dirichlet", refine=4, **settings)
    reflected = fisher_kpp_reference(x, t, boundary="neumann", refine=4, **settings)
    assert absorbed.shape == reflected.shape == (21, 5)
    assert np.all(absorbed[[0, -1], 1:] == 0.0)
    assert np.all(reflected[:, -1] > absorbed[:, -1])  # nothing leaves through the ends
    assert np.all(absorbed >= -1e-9)


def test_lotka_volterra_reference_starts_at_the_initial_populations() -> None:
    from frontier_jax.jinns.cases.ode import lotka_volterra_reference

    start = np.array([10.0, 7.0, 4.0])
    n = lotka_volterra_reference(
        np.linspace(0.0, 20.0, 41),
        start,
        np.array([0.1, 0.5, 0.8]),
        np.array([0.04, 0.02, 0.02]),
        -0.001 * (1.0 - np.eye(3)),
    )
    assert n.shape == (41, 3)
    np.testing.assert_allclose(n[0], start, rtol=1e-9)
    assert np.all(n > 0.0)


@pytest.mark.slow
def test_a_batch_is_a_function_of_the_key(tmp_path: Path) -> None:
    import jax

    case = case_of(tmp_path, "burgers-1d")
    one, two = jax.random.PRNGKey(1), jax.random.PRNGKey(2)
    first = draw(case.points, one)
    assert first.domain_batch.shape == (case.p["batch"], 2)
    assert np.array_equal(first.domain_batch, draw(case.points, one).domain_batch)
    assert not np.array_equal(first.domain_batch, draw(case.points, two).domain_batch)
    # the generator itself is left as it was built
    assert np.array_equal(first.domain_batch, draw(case.points, one).domain_batch)


def test_only_the_estimated_equation_parameters_are_trained(tmp_path: Path) -> None:
    import jax

    forward = case_of(tmp_path / "forward", "burgers-1d")
    trainable, rest = forward.partition(forward.init(jax.random.PRNGKey(0)))
    assert trainable.eq_params.nu is None and rest.eq_params.nu is not None
    assert len(jax.tree.leaves(trainable)) == 2 * (forward.p["depth"] + 1)

    inverse = case_of(tmp_path / "inverse", "burgers-1d-inverse")
    state = inverse.init(jax.random.PRNGKey(0))
    trainable, rest = inverse.partition(state)
    assert float(trainable.eq_params.nu) == pytest.approx(inverse.p["initial_viscosity"])
    assert rest.eq_params.nu is None
    assert inverse.observed is not None
    back = inverse.combine(trainable, rest)
    assert jax.tree.structure(back) == jax.tree.structure(state)


@pytest.mark.slow
def test_loss_terms_and_scan(tmp_path: Path) -> None:
    """The loss is pure: it compiles, runs inside ``lax.scan`` and names jinns' terms."""
    import jax

    case = case_of(tmp_path, "burgers-1d-inverse")
    state = case.init(jax.random.PRNGKey(0))
    trainable, rest = case.partition(state)

    def step(carry: Any, key: Any) -> tuple[Any, Any]:
        (value, parts), grads = jax.value_and_grad(
            lambda tr: case.loss(case.combine(tr, rest), key), has_aux=True
        )(carry)
        moved = jax.tree.map(lambda p, g: p - 1e-3 * g, carry, grads)
        return moved, (value, parts, grads.eq_params.nu)

    _, (values, parts, nu_grad) = jax.jit(lambda tr, keys: jax.lax.scan(step, tr, keys))(
        trainable, jax.random.split(jax.random.PRNGKey(1), 3)
    )
    assert values.shape == (3,) and np.all(np.isfinite(values))
    assert {"dyn_loss", "initial_condition", "boundary_loss", "observations", "viscosity"} <= set(
        parts
    )
    assert np.all(np.asarray(nu_grad) != 0.0)  # the viscosity gets a gradient
    weighted = ("dyn_loss", "initial_condition", "boundary_loss", "observations")
    total = sum(parts[k] for k in weighted)
    np.testing.assert_allclose(values, total, rtol=1e-4)  # all weights are one here


def test_terms_names_every_part() -> None:
    jinns = load_jinns()
    import jax.numpy as jnp

    components = jinns.loss._loss_components.ODEComponents(
        dyn_loss=(jnp.asarray(1.0), jnp.asarray(2.0)),
        initial_condition=jnp.asarray(0.5),
        observations=None,
    )
    named = terms(components)
    assert set(named) == {"dyn_loss", "dyn_loss_0", "dyn_loss_1", "initial_condition"}
    assert float(named["dyn_loss"]) == 3.0


@pytest.mark.slow
def test_lotka_volterra_through_every_stage(tmp_path: Path) -> None:
    from frontier_jax.jinns.adapter import JinnsAdapter

    tiny = {"steps": 20, "log_every": 10, "eval_every": 20, "points": 64, "grid": 41, "width": 8}
    ctx, sink = context(tmp_path, "lotka-volterra", **tiny)
    adapter = JinnsAdapter()
    adapter.prepare(ctx)
    assert list((tmp_path / "data").glob("lotka-volterra-*.npz"))
    adapter.train(ctx)
    logged = {key for _, values in sink.seen.metrics for key in values}
    assert {"train/loss", "train/dyn_loss", "train/initial_condition", "eval/rel_l2"} <= logged
    assert sink.seen.checkpoints and sink.seen.checkpoints[-1]["step"] == 20

    metrics = adapter.evaluate(ctx)
    assert np.isfinite(metrics["eval/rel_l2"]) and metrics["eval/rel_l2"] > 0.0
    assert {"eval/rel_l2_n1", "eval/rel_l2_n2", "eval/rel_l2_n3", "perf/infer_ms"} <= set(metrics)

    out = adapter.infer(ctx, {"t": np.linspace(0.0, 20.0, 41, dtype=np.float32)})
    assert np.asarray(out["populations"]).shape == (41, 3)
    assert np.all(np.asarray(out["populations"]) > 0.0)  # the network ends in an exponential

    exported = adapter.export(ctx, "stablehlo")
    files = exported if isinstance(exported, list) else [exported]
    report = json.loads((files[0].parent / "export_report.json").read_text())
    assert report["parity_max_abs"] < 1e-4
    assert [i["name"] for i in report["inputs"]] == ["t"]

    adapter.visualise(ctx)
    sample, payload = sink.seen.fields[-1]
    assert sample == "populations"
    assert {"N1", "N3"} <= set(payload["fields"])
    assert {"N1", "N3"} <= set(payload["reference"])
    assert (tmp_path / "out" / "films" / "populations.png").is_file()

    # a later process restores the model from the checkpoint and gives the same answer
    again, _ = context(tmp_path, "lotka-volterra", **tiny)
    again.checkpoint_path = sink.seen.checkpoints[-1]["path"]
    restored = JinnsAdapter()
    restored.load(again)
    assert restored.evaluate(again)["eval/rel_l2"] == pytest.approx(metrics["eval/rel_l2"])
