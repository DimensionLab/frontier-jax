# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Shape optimisation through a JaxSSO solve: one case for every structure."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample, LearnCase

from . import structures

VTK_LINE, VTK_QUAD = 3, 9


class ShapeOptimisation(LearnCase):
    """Minimise the strain energy (the compliance) of a structure over nodal coordinates,
    with the gradient taken through JaxSSO's finite-element solve.

    Parameters: ``structure`` (``truss_bridge``, ``gridshell_station``, ``pressure_shell``
    or ``parabolic_arch``) and its options (see :mod:`.structures`); ``solver`` of the
    optimisation (``dense``, ``sparse``: SuperLU on the host, ``cg``); ``predict_solver``
    of inference and export (``dense`` or ``cg``, which are compiled programs);
    ``normalise_gradient`` (divide the gradient by its largest entry, JaxSSO's normalised
    gradient descent when the optimiser is ``sgd``); the optimiser; ``eval_every`` (how
    often the shape is recorded for the film).
    """

    trains_model: ClassVar[bool] = False
    defaults: ClassVar[Mapping[str, Any]] = {
        **LearnCase.defaults,
        "structure": "truss_bridge",
        "solver": "dense",
        "predict_solver": "dense",
        "normalise_gradient": False,
        "optimiser": "adam",
        "learning_rate": 0.05,
        "steps": 300,
        "log_every": 10,
        "eval_every": 10,
    }

    # -- problem ---------------------------------------------------------------------------

    def _station(self) -> Any:
        return self.fetch(
            structures.STATION_URL, name="Station.json", sha256=structures.STATION_SHA256
        )

    def prepare(self) -> None:
        if str(self.p["structure"]) == "gridshell_station":
            self._station()

    def build(self) -> None:
        import jax
        import jax.numpy as jnp
        import JaxSSO
        from JaxSSO import assemblemodel

        name = str(self.p["structure"])
        if name not in structures.BUILDERS:
            raise ValueError(
                f"unknown structure {name!r} (known: {', '.join(structures.BUILDERS)})"
            )
        builder = getattr(structures, name)
        s = builder(self.p, self._station()) if name == "gridshell_station" else builder(self.p)
        self.s: structures.Structure = s
        self.nodes = int(s.mesh.n_node)
        solver = str(self.p["solver"])

        def objective(x: Any) -> Any:
            return JaxSSO.strain_energy(
                s.mesh, s.params._replace(crds=s.shape(x)), which_solver=solver
            )

        def respond(crds: Any, loads: Any, which: str) -> tuple[Any, Any]:
            params = s.params._replace(crds=crds, nodal_loads=loads)
            u = JaxSSO.fe_solve(s.mesh, params, which_solver=which)
            stiffness = JaxSSO.assemble_k(s.mesh, params)
            return u, 0.5 * jnp.dot(u, assemblemodel.sparse_matvec(stiffness, u))

        self.objective = objective
        self._respond = respond
        self._solve = jax.jit(lambda crds: respond(crds, s.params.nodal_loads, solver))
        self._shape = jax.jit(s.shape)
        self.lower = jnp.asarray(s.lower)
        self.upper = jnp.asarray(s.upper)
        built = self._record(np.asarray(s.params.crds))
        start = self._record(np.asarray(self._shape(jnp.asarray(s.x0))))
        #: the structure as built, and at the first design (they differ when a filter
        #: smooths the design variables)
        self.built, self.start = built, start
        self._snaps: list[dict[str, Any]] = [{**start, "x": np.asarray(s.x0), "iteration": 0}]
        self._evals = 0

    def _record(self, crds: np.ndarray) -> dict[str, Any]:
        """The response of the structure at nodal coordinates ``crds``."""
        u, energy = self._solve(crds)
        return {"crds": np.asarray(crds), "u": np.asarray(u), "energy": float(energy)}

    # -- optimisation ----------------------------------------------------------------------

    def init(self, key: Any) -> Any:
        import jax.numpy as jnp

        return {"x": jnp.asarray(self.s.x0, dtype=self.rt.dtype)}

    def loss(self, state: Any, key: Any, data: Any = None) -> tuple[Any, dict[str, Any]]:
        import jax
        import jax.numpy as jnp

        x = state["x"]
        if bool(self.p["normalise_gradient"]):
            # the value is the strain energy and the gradient is the strain-energy gradient
            # divided by its largest entry: JaxSSO's set_GD_normalized
            at = jax.lax.stop_gradient(x)
            energy, grad = jax.value_and_grad(self.objective)(at)
            grad = grad / jnp.maximum(jnp.max(jnp.abs(grad)), 1e-300)
            value = energy + jnp.vdot(grad, x - at)
        else:
            value = energy = self.objective(x)
        return value, {
            "strain_energy": energy,
            "relative_strain_energy": energy / self.start["energy"],
        }

    def project(self, trainable: Any) -> Any:
        import jax.numpy as jnp

        return {"x": jnp.clip(trainable["x"], self.lower, self.upper)}

    # -- results ---------------------------------------------------------------------------

    def _snapshot(self, state: Any) -> dict[str, Any]:
        x = np.asarray(state["x"])
        last = self._snaps[-1]
        if np.array_equal(x, last["x"]):
            return last
        self._evals += 1
        every, steps = int(self.p.get("eval_every", 0)), int(self.p["steps"])
        iteration = min(self._evals * every, steps) if every else steps
        snap = {**self._record(np.asarray(self._shape(state["x"]))), "x": x}
        snap["iteration"] = max(iteration, last["iteration"] + 1)
        self._snaps.append(snap)
        return snap

    @staticmethod
    def _deflection(snap: Mapping[str, Any]) -> np.ndarray:
        """Translation magnitude per node, in metres."""
        return np.linalg.norm(snap["u"].reshape(-1, 6)[:, :3], axis=1)

    def evaluate(self, state: Any) -> dict[str, float]:
        now = self._snapshot(state)
        s = self.s
        pub = s.published
        base = self.built if s.baseline == "built" else self.start
        out = {
            "eval/strain_energy": now["energy"],
            "eval/strain_energy_initial": base["energy"],
            "eval/reduction": 1.0 - now["energy"] / base["energy"],
            "eval/reduction_factor": base["energy"] / max(now["energy"], 1e-300),
            "eval/max_deflection_mm": 1e3 * float(self._deflection(now).max()),
            "eval/max_deflection_initial_mm": 1e3 * float(self._deflection(base).max()),
        }
        if "initial_strain_energy" in pub:
            mine = self.built if pub.get("initial_is") == "built" else self.start
            ref = float(pub["initial_strain_energy"])
            out["eval/initial_rel_err"] = abs(mine["energy"] - ref) / ref
        if "optimised_strain_energy" in pub:
            out["eval/optimised_vs_upstream"] = now["energy"] / float(
                pub["optimised_strain_energy"]
            )
        return out

    def describe(self) -> dict[str, Any]:
        s = self.s
        pub = s.published
        doc: dict[str, Any] = {
            "architecture": f"JaxSSO finite elements, {self.p['structure']}",
            "nodes": self.nodes,
            "free_dofs": int(len(s.mesh.unknown_id)),
            "members": int(len(s.lines)),
            "shell_elements": int(len(s.quads)),
            "design_variables": int(len(s.x0)),
        }
        if "initial_strain_energy" in pub:
            doc["reference"] = {
                "kind": "solver",
                "name": str(pub["source"]),
                "detail": "eval/initial_rel_err compares the strain energy of the structure "
                + ("as built" if pub.get("initial_is") == "built" else "at the first design")
                + f" with {pub['initial_strain_energy']}"
                + (
                    "; eval/optimised_vs_upstream is the optimised strain energy over "
                    f"{pub['optimised_strain_energy']} ({pub['optimised_by']})"
                    if "optimised_strain_energy" in pub
                    else ""
                ),
            }
        else:
            doc["reference"] = {
                "kind": "model",
                "name": "no published value for these structure options",
                "detail": "eval/reduction is against the structure's own first design",
            }
        return doc

    # -- inference and export --------------------------------------------------------------

    def example_inputs(self) -> dict[str, Any]:
        loads = np.asarray(self.s.params.nodal_loads, dtype=np.float64)
        return {"nodal_loads": loads.reshape(self.nodes, 6)}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """The optimised structure under other nodal loads ``(N, 6)`` (forces and moments
        per node; self-weight and pressure stay as built): displacements and rotations
        ``(N, 6)`` and the strain energy."""
        import jax.numpy as jnp

        loads = jnp.reshape(inputs["nodal_loads"], (-1,))
        u, energy = self._respond(self.s.shape(state["x"]), loads, str(self.p["predict_solver"]))
        return {"displacement": jnp.reshape(u, (-1, 6)), "strain_energy": energy}

    # -- views -----------------------------------------------------------------------------

    def _member_force(self, snap: Mapping[str, Any]) -> np.ndarray:
        """Mean magnitude of the axial force of the members meeting at each node, in kN."""
        s = self.s
        i, j = s.lines[:, 0], s.lines[:, 1]
        d = snap["crds"][j] - snap["crds"][i]
        length = np.linalg.norm(d, axis=1)
        u = snap["u"].reshape(-1, 6)[:, :3]
        force = np.abs(s.axial / length * np.einsum("kd,kd->k", d / length[:, None], u[j] - u[i]))
        total, count = np.zeros(self.nodes), np.zeros(self.nodes)
        for end in (i, j):
            np.add.at(total, end, force)
            np.add.at(count, end, 1.0)
        return 1e-3 * total / np.maximum(count, 1.0)

    def fields(self, state: Any) -> Iterable[FieldSample]:
        self._snapshot(state)
        s, snaps = self.s, self._snaps
        first = snaps[0]["crds"]
        fields: dict[str, Any] = {
            "displacement": np.stack([1e3 * self._deflection(k) for k in snaps]),
            "shape_change": np.stack([np.linalg.norm(k["crds"] - first, axis=1) for k in snaps]),
        }
        units = {"displacement": "mm", "shape_change": "m"}
        if len(s.lines):
            fields["member_force"] = np.stack([self._member_force(k) for k in snaps])
            units["member_force"] = "kN"
        cells = s.quads if len(s.quads) else s.lines
        kind = VTK_QUAD if len(s.quads) else VTK_LINE
        positions = np.stack([k["crds"] for k in snaps])
        points = snaps[-1]["crds"]
        yield FieldSample(
            "evolution",
            fields,
            kind="mesh",
            points=points,
            cells=cells,
            cell_types=np.full(len(cells), kind, dtype=np.uint8),
            times=np.asarray([k["iteration"] for k in snaps], dtype=np.float64),
            units=units,
            meta={
                "title": f"{s.title}, strain energy {snaps[0]['energy']:.4g} -> "
                f"{snaps[-1]['energy']:.4g}",
                "time_label": "step",
                "positions": positions,
                "fps": max(2, min(10, len(snaps) // 3)),
            },
        )
