# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""An arch bridge under a three-component earthquake, marched with JaxSSO's Newmark-beta
integrator and checked against its modal superposition."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample, SimulateCase

GRAVITY = 9.81
#: peak drifts in mm and the first frequency in Hz printed by the upstream notebook
PUBLISHED = {"deck_uy": 25.85, "crown_uy": 98.82, "pier_ux": 17.58, "deck_uz": 3.30}
PUBLISHED_FREQUENCY = 2.343


def earthquake(times: np.ndarray, seed: int) -> np.ndarray:
    """The synthetic ground acceleration of the upstream example, ``(len(times), 3)`` in
    m/s^2: 48 harmonics between 0.6 and 8.5 Hz shaped by a Kanai-Tajimi soil filter under a
    build-up and decay envelope, scaled to 0.28 g, 0.35 g and 0.16 g along x, y and z."""
    rng = np.random.default_rng(seed)
    envelope = np.where(times < 2.2, (times / 2.2) ** 2, np.exp(-0.42 * (times - 2.2)))
    freqs = np.linspace(0.6, 8.5, 48)
    ground, damping = 2.1, 0.55
    r2 = (freqs / ground) ** 2
    soil = np.sqrt((1.0 + 4.0 * damping**2 * r2) / ((1.0 - r2) ** 2 + 4.0 * damping**2 * r2))
    out = []
    for peak in (0.28, 0.35, 0.16):
        phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
        weights = soil * rng.uniform(0.6, 1.4, size=len(freqs))
        waves = np.sin(2.0 * np.pi * freqs[:, None] * times[None, :] + phases[:, None])
        raw = envelope * np.sum(weights[:, None] * waves, axis=0)
        raw -= np.mean(raw) * envelope
        scaled = peak * GRAVITY * raw / np.max(np.abs(raw))
        scaled[0] = 0.0
        out.append(scaled)
    return np.stack(out, axis=1)


def arch_bridge() -> tuple[Any, dict[str, int]]:
    """The 48 m tied-arch bridge of ``Bridge_Seismic_Dynamics`` as a JaxSSO model, and the
    nodes whose motion is reported: concrete piers and deck slab (MITC-4 shells), steel
    girders, floor beams, twin arch ribs and struts (beam-columns), hangers and wind
    bracing (trusses)."""
    import JaxSSO

    n_bay, span, width, rise, pier = 8, 48.0, 8.0, 10.0, 8.0
    xs = np.linspace(-0.5 * span, 0.5 * span, n_bay + 1)
    ys = np.array([-0.5 * width, 0.0, 0.5 * width])
    model = JaxSSO.Model()

    def deck(iy: int, ix: int) -> int:
        return iy * (n_bay + 1) + ix

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            model.add_node(deck(iy, ix), float(x), float(y), 0.0)
    tag = 3 * (n_bay + 1)
    arch: dict[tuple[int, int], int] = {}
    for s, iy in enumerate((0, 2)):
        arch[(s, 0)], arch[(s, n_bay)] = deck(iy, 0), deck(iy, n_bay)
        for ix in range(1, n_bay):
            z = rise * (1.0 - (2.0 * xs[ix] / span) ** 2)
            model.add_node(tag, float(xs[ix]), float(ys[iy]), float(z))
            arch[(s, ix)] = tag
            tag += 1
    corners = [(0, 0), (2, 0), (0, n_bay), (2, n_bay)]
    mids, bases = [], []
    for iy, ix in corners:
        model.add_node(tag, float(xs[ix]), float(ys[iy]), -0.5 * pier)
        model.add_node(tag + 1, float(xs[ix]), float(ys[iy]), -pier)
        model.add_support(tag + 1, [1, 1, 1, 1, 1, 1])
        mids.append(tag)
        bases.append(tag + 1)
        tag += 2

    steel = (2.0e11, 7.7e10, 7850.0)
    concrete = (3.2e10, 1.33e10, 2500.0)
    beam = 0

    def add_beam(i: int, j: int, material: tuple[float, float, float], section: tuple) -> None:
        nonlocal beam
        young, shear, density = material
        iy_, iz_, j_, area = section
        model.add_beamcol(beam, i, j, young, shear, iy_, iz_, j_, area, rho=density)
        beam += 1

    for k, (iy, ix) in enumerate(corners):  # piers, two elements each
        for i, j in ((bases[k], mids[k]), (mids[k], deck(iy, ix))):
            add_beam(i, j, concrete, (0.173, 0.173, 0.29, 1.44))
    for iy in (0, 1, 2):  # girders: stiffer along the edges
        section = (0.014, 0.005, 0.008, 0.085) if iy != 1 else (0.006, 0.002, 0.003, 0.045)
        for ix in range(n_bay):
            add_beam(deck(iy, ix), deck(iy, ix + 1), steel, section)
    for ix in range(n_bay + 1):  # floor beams
        for iy in (0, 1):
            add_beam(deck(iy, ix), deck(iy + 1, ix), steel, (0.007, 0.0025, 0.0035, 0.048))
    for s in (0, 1):  # arch ribs
        for ix in range(n_bay):
            add_beam(arch[(s, ix)], arch[(s, ix + 1)], steel, (0.022, 0.016, 0.024, 0.11))
    for ix in (2, 3, 4, 5, 6):  # portal struts
        add_beam(arch[(0, ix)], arch[(1, ix)], steel, (0.006, 0.006, 0.009, 0.040))
    truss = 0
    for s, iy in enumerate((0, 2)):  # hangers
        for ix in range(1, n_bay):
            model.add_truss(truss, deck(iy, ix), arch[(s, ix)], steel[0], 0.0045, rho=steel[2])
            truss += 1
    for ix in (2, 3, 4, 5):  # wind bracing
        model.add_truss(truss, arch[(0, ix)], arch[(1, ix + 1)], steel[0], 0.0035, rho=steel[2])
        model.add_truss(truss + 1, arch[(1, ix)], arch[(0, ix + 1)], steel[0], 0.0035, rho=steel[2])
        truss += 2
    quad = 0
    for iy in range(2):  # deck slab; the density includes surfacing and barriers
        for ix in range(n_bay):
            model.add_quad(
                quad,
                deck(iy, ix),
                deck(iy, ix + 1),
                deck(iy + 1, ix + 1),
                deck(iy + 1, ix),
                0.24,
                concrete[0],
                0.20,
                rho=2700.0,
            )
            quad += 1
    watch = {
        "deck": deck(1, n_bay // 2),
        "crown": arch[(0, n_bay // 2)],
        "pier": deck(0, 0),
    }
    return model, watch


class SeismicBridge(SimulateCase):
    """Time history of the bridge under the earthquake.

    One step is ``substeps`` Newmark-beta steps of ``dt`` (average acceleration, Rayleigh
    damping of ``damping`` on modes 1 and 5) by ``JaxSSO.newmark_solve``, continued from
    the displacements and velocities of the step before. Parameters: ``dt``, ``substeps``,
    ``steps``, ``duration`` (length of the generated record in seconds), ``damping``,
    ``modes`` (of the modal superposition used as reference), ``solver`` (``dense``, or
    ``sparse``: SuperLU on the host), ``seed`` (of the ground motion), ``exaggeration``
    (of the displacements in the film).
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **SimulateCase.defaults,
        "dt": 0.02,
        "substeps": 10,
        "steps": 60,
        "duration": 12.0,
        "damping": 0.05,
        "modes": 24,
        "solver": "dense",
        "seed": 2026,
        "exaggeration": 35.0,
        "log_every": 5,
        "frame_every": 1,
    }

    def build(self) -> None:
        import jax
        import jax.numpy as jnp
        import JaxSSO

        p = self.p
        model, self.watch = arch_bridge()
        self.mesh, self.params = JaxSSO.from_model(model)
        mesh, params = self.mesh, self.params
        self.dt, self.sub = float(p["dt"]), max(1, int(p["substeps"]))
        self.solver = str(p["solver"])
        # SuperLU runs on the host through a callback: step it from the host, one compiled
        # chunk per step, instead of inside a scan
        self.scan = self.solver == "dense"
        modal = JaxSSO.modal_solve(mesh, params, n_modes=10, which_solver=self.solver)
        self.frequencies = np.asarray(modal.frequencies_hz)
        self.alpha, self.beta = JaxSSO.rayleigh_coefficients(
            modal.omegas[0], modal.omegas[4], float(p["damping"])
        )
        samples = max(int(round(float(p["duration"]) / self.dt)), int(p["steps"]) * self.sub) + 1
        self.times = np.arange(samples) * self.dt
        self.ground = jnp.asarray(earthquake(self.times, self.seed()), dtype=self.rt.dtype)
        self.crds = np.asarray(params.crds)
        quads = np.asarray(mesh.cnct_quads)
        edges = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
        members = [np.asarray(mesh.cnct_beamcols), np.asarray(mesh.cnct_trusses), edges]
        self.lines = np.unique(np.sort(np.concatenate(members), axis=1), axis=0)
        w = self.watch
        self.dofs = {
            "deck_uy": w["deck"] * 6 + 1,
            "crown_uy": w["crown"] * 6 + 1,
            "pier_ux": w["pier"] * 6,
            "deck_uz": w["deck"] * 6 + 2,
        }

        def history(ground: Any, u0: Any, v0: Any, solver: str) -> Any:
            return JaxSSO.newmark_solve(
                mesh,
                params,
                dt=self.dt,
                ground_accel=ground,
                alpha_m=self.alpha,
                beta_k=self.beta,
                u0=u0,
                v0=v0,
                which_solver=solver,
            )

        def chunk(state: Any, index: Any) -> Any:
            ground = jax.lax.dynamic_slice(self.ground, (index * self.sub, 0), (self.sub + 1, 3))
            result = history(ground, state["u"], state["v"], self.solver)
            return {
                "u": result.u[-1],
                "v": result.v[-1],
                "peak": jnp.maximum(state["peak"], jnp.max(jnp.abs(result.u), axis=0)),
            }

        self._history = history
        self._chunk = jax.jit(chunk)
        self._compared: dict[str, np.ndarray] | None = None

    # -- marching --------------------------------------------------------------------------

    def initial(self, key: Any) -> Any:
        import jax.numpy as jnp

        zero = jnp.zeros((self.mesh.ndof,), dtype=self.rt.dtype)
        return {"u": zero, "v": zero, "peak": zero}

    def step(self, state: Any, index: Any) -> Any:
        return self._chunk(state, index)

    def observe(self, state: Any) -> dict[str, Any]:
        import jax.numpy as jnp

        u = state["u"]
        out = {f"{name}_mm": 1e3 * u[dof] for name, dof in self.dofs.items()}
        out["peak_crown_uy_mm"] = 1e3 * state["peak"][self.dofs["crown_uy"]]
        translations = jnp.reshape(u, (-1, 6))[:, :3]
        out["max_displacement_mm"] = 1e3 * jnp.max(jnp.linalg.norm(translations, axis=1))
        return out

    def frame(self, state: Any) -> dict[str, Any]:
        translations = np.asarray(state["u"]).reshape(-1, 6)[:, :3]
        velocities = np.asarray(state["v"]).reshape(-1, 6)[:, :3]
        return {
            "displacement": 1e3 * np.linalg.norm(translations, axis=1),
            "velocity": np.linalg.norm(velocities, axis=1),
            "translation": translations,
        }

    def cells(self) -> int:
        return int(len(self.mesh.unknown_id)) * self.sub

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        scale = float(self.p["exaggeration"])
        moved = self.crds[None] + scale * np.asarray(frames["translation"])
        return (
            FieldSample(
                "earthquake",
                {
                    "displacement": np.asarray(frames["displacement"]),
                    "velocity": np.asarray(frames["velocity"]),
                },
                kind="mesh",
                points=self.crds,
                cells=self.lines,
                cell_types=np.full(len(self.lines), 3, dtype=np.uint8),
                times=np.asarray(times) * self.sub,
                units={"displacement": "mm", "velocity": "m/s"},
                meta={
                    "title": f"Arch bridge under the earthquake, displacements x {scale:g}",
                    "positions": moved,
                    "fps": 10,
                },
            ),
        )

    # -- reference -------------------------------------------------------------------------

    def _compare(self) -> dict[str, np.ndarray]:
        """The unbroken Newmark history and the modal superposition over the marched part
        of the record."""
        import JaxSSO

        if self._compared is None:
            n = int(self.p["steps"]) * self.sub + 1
            ground = self.ground[:n]
            direct = self._history(ground, None, None, self.solver)
            modal = JaxSSO.modal_transient_solve(
                self.mesh,
                self.params,
                dt=self.dt,
                ground_accel=ground,
                n_modes=int(self.p["modes"]),
                alpha_m=self.alpha,
                beta_k=self.beta,
                which_solver=self.solver,
            )
            self._compared = {"newmark": np.asarray(direct.u), "modal": np.asarray(modal.u)}
        return self._compared

    def evaluate(self, state: Any) -> dict[str, float]:
        both = self._compare()
        newmark, modal = both["newmark"], both["modal"]
        crown = self.dofs["crown_uy"]
        scale = float(np.max(np.abs(newmark))) or 1.0
        out = {
            "eval/rel_l2": float(np.linalg.norm(newmark - modal) / np.linalg.norm(newmark)),
            "eval/crown_rel_l2": float(
                np.linalg.norm(newmark[:, crown] - modal[:, crown])
                / np.linalg.norm(newmark[:, crown])
            ),
            "eval/restart_rel_err": float(
                np.max(np.abs(np.asarray(state["u"]) - newmark[-1])) / scale
            ),
            "eval/frequency_1_hz": float(self.frequencies[0]),
            "eval/frequency_1_rel_err": abs(float(self.frequencies[0]) - PUBLISHED_FREQUENCY)
            / PUBLISHED_FREQUENCY,
        }
        worst = 0.0
        for name, dof in self.dofs.items():
            peak = 1e3 * float(np.max(np.abs(newmark[:, dof])))
            out[f"eval/peak_{name}_mm"] = peak
            worst = max(worst, abs(peak - PUBLISHED[name]) / PUBLISHED[name])
        if self._is_published():
            out["eval/peaks_rel_err"] = worst
        return out

    def _is_published(self) -> bool:
        p = self.p
        return int(p["steps"]) * self.sub == 600 and (
            self.dt,
            float(p["duration"]),
            float(p["damping"]),
            self.seed(),
        ) == (0.02, 12.0, 0.05, 2026)

    def describe(self) -> dict[str, Any]:
        return {
            "architecture": "JaxSSO newmark_solve (Newmark-beta, average acceleration)",
            "nodes": int(self.mesh.n_node),
            "free_dofs": int(len(self.mesh.unknown_id)),
            "elements": {
                "beam_columns": int(self.mesh.n_beamcol),
                "trusses": int(self.mesh.n_truss),
                "shells": int(self.mesh.n_quad),
            },
            "reference": {
                "kind": "solver",
                "name": f"JaxSSO modal superposition with {self.p['modes']} modes",
                "detail": "eval/rel_l2 compares the displacement histories of all degrees of "
                "freedom; eval/peaks_rel_err and eval/frequency_1_rel_err compare peak "
                "drifts and the first frequency with the values printed by "
                "Examples/Bridge_Seismic_Dynamics.ipynb; eval/restart_rel_err compares the "
                "marched state with one unbroken integration",
            },
        }

    # -- inference, export, views ----------------------------------------------------------

    def example_inputs(self) -> dict[str, Any]:
        n = int(self.p["steps"]) * self.sub + 1
        return {"ground_accel": np.asarray(self.ground[:n])}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Drift histories in metres of the bridge at rest under a ground acceleration
        record ``(n, 3)`` in m/s^2 sampled at ``dt``."""
        result = self._history(inputs["ground_accel"], None, None, "dense")
        return {name: result.u[:, dof] for name, dof in self.dofs.items()}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        both = self._compare()
        crown = self.dofs["crown_uy"]
        newmark, modal = 1e3 * both["newmark"][:, crown], 1e3 * both["modal"][:, crown]
        yield FieldSample(
            "crown-drift",
            {
                "crown_uy": newmark,
                "crown_uy_reference": modal,
                "crown_uy_error": np.abs(newmark - modal),
            },
            coords={"x": self.times[: len(newmark)]},
            units={"crown_uy": "mm"},
            meta={
                "title": "Transverse drift of the arch crown: Newmark-beta against "
                f"{self.p['modes']}-mode superposition",
            },
        )
