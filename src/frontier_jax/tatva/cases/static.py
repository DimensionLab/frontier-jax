# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""Static problems stated as an energy on a tatva ``Operator`` and solved by Newton's
method in load increments: a plate with a hole against Kirsch's solution, and a
neo-Hookean bar against the closed-form uniaxial stress-stretch curve."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import numpy as np

from frontier_jax.case import FieldSample, SimulateCase

from . import meshes

VTK_TRIANGLE = 5


class QuasiStatic(SimulateCase):
    """A static equilibrium reached in ``steps`` load increments.

    One step raises the load factor by ``1 / steps`` and runs ``newton_iterations``
    Newton iterations on the total potential energy. The residual is its gradient by
    ``jax.grad``; the tangent is either assembled by tatva's coloured sparse
    differentiation and solved directly (``linear_solver: direct``) or applied
    matrix-free inside conjugate gradients (``cg``).

    A problem sets, in :meth:`problem`: ``dim``, ``points``, ``elements``, ``draw`` (the
    cells shown in views), ``op`` (the tatva operator), ``fixed`` (constrained degrees of
    freedom), ``prescribed`` (their values at load factor 1, a full vector) and
    ``external`` (nodal forces at load factor 1), and gives :meth:`density`.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **SimulateCase.defaults,
        "steps": 10,
        "log_every": 1,
        "frame_every": 1,
        "newton_iterations": 1,
        "linear_solver": "direct",
        "cg_tolerance": 1e-10,
        "cg_iterations": 5000,
        "exaggeration": 1.0,
    }

    dim: int
    points: np.ndarray
    elements: np.ndarray
    draw: np.ndarray
    op: Any
    fixed: np.ndarray
    prescribed: np.ndarray
    external: np.ndarray

    def problem(self) -> None:
        """Set the mesh, the operator, the constraints and the loads."""
        raise NotImplementedError

    def density(self, grad_u: Any) -> Any:
        """Strain energy density at displacement gradients ``(..., dim, dim)``."""
        raise NotImplementedError

    def build(self) -> None:
        import jax
        import jax.numpy as jnp
        from tatva import sparse
        from tatva.lifter import Fixed, Lifter

        self.problem()
        dim, op, dtype = self.dim, self.op, self.rt.dtype
        self.nodes = int(self.points.shape[0])
        size = self.nodes * dim
        lifter = Lifter(size, Fixed(jnp.asarray(np.unique(self.fixed))))
        self.lifter = lifter
        self.free = int(lifter.size_reduced)
        prescribed = jnp.asarray(self.prescribed, dtype=dtype)
        external = jnp.asarray(self.external, dtype=dtype)
        newton = max(1, int(self.p["newton_iterations"]))
        solver = str(self.p["linear_solver"])
        if solver not in ("direct", "cg"):
            raise ValueError(f"unknown linear_solver {solver!r} (known: direct, cg)")
        tolerance, iterations = float(self.p["cg_tolerance"]), int(self.p["cg_iterations"])

        def full(u: Any, load: Any) -> Any:
            return lifter.lift_from_zeros(u) + load * prescribed

        def strain(u_full: Any) -> Any:
            return op.integrate(self.density(op.grad(jnp.reshape(u_full, (-1, dim)))))

        def potential(u: Any, load: Any) -> Any:
            u_full = full(u, load)
            return strain(u_full) - load * jnp.dot(external, u_full)

        residual = jax.grad(potential)
        free = np.asarray(lifter.free_dofs)
        pattern = sparse.pattern_from_mesh(op.mesh, dim).tocsr()[free][:, free]
        pattern.sort_indices()
        tangent = sparse.jacfwd(residual, sparse.ColoredMatrix.from_csr(pattern))

        def update(u: Any, load: Any) -> Any:
            r = residual(u, load)
            if solver == "direct":
                return u - jnp.linalg.solve(tangent(u, load).to_dense(), r)

            def apply(v: Any) -> Any:
                return jax.jvp(lambda w: residual(w, load), (u,), (v,))[1]

            step, _ = jax.scipy.sparse.linalg.cg(apply, -r, tol=tolerance, maxiter=iterations)
            return u + step

        def increment(u: Any, before: Any, load: Any) -> Any:
            # start from the last equilibrium scaled to the new load
            scale = jnp.where(before > 0, load / jnp.where(before > 0, before, 1.0), 1.0)
            u = u * scale
            for _ in range(newton):
                u = update(u, load)
            return u

        def stress(u: Any, load: Any) -> Any:
            """Mean over each element of the derivative of the energy density with respect
            to the displacement gradient: ``(K, dim, dim)``."""
            grad_u = op.grad(jnp.reshape(full(u, load), (-1, dim)))
            at_quads = jax.grad(lambda g: jnp.sum(self.density(g)))(grad_u)
            return jnp.mean(at_quads, axis=1)

        self._full = full
        self._strain = strain
        self._potential = potential
        self._residual = residual
        self._increment = increment
        self._stress = jax.jit(stress)
        self._to_full = jax.jit(full)

    # -- marching --------------------------------------------------------------------------

    def initial(self, key: Any) -> Any:
        import jax.numpy as jnp

        dtype = self.rt.dtype
        return {"u": jnp.zeros((self.free,), dtype=dtype), "load": jnp.zeros((), dtype=dtype)}

    def step(self, state: Any, index: Any) -> Any:
        import jax.numpy as jnp

        load = jnp.asarray((index + 1) / int(self.p["steps"]), dtype=self.rt.dtype)
        return {"u": self._increment(state["u"], state["load"], load), "load": load}

    def observe(self, state: Any) -> dict[str, Any]:
        import jax.numpy as jnp

        u, load = state["u"], state["load"]
        u_full = self._full(u, load)
        moved = jnp.linalg.norm(jnp.reshape(u_full, (-1, self.dim)), axis=1)
        return {
            "load": load,
            "residual": jnp.linalg.norm(self._residual(u, load)),
            "strain_energy": self._strain(u_full),
            "max_displacement": jnp.max(moved),
        }

    def cells(self) -> int:
        return self.free * max(1, int(self.p["newton_iterations"]))

    def displacement(self, state: Any) -> np.ndarray:
        """Nodal displacements ``(N, dim)`` of a state."""
        return np.asarray(self._to_full(state["u"], state["load"])).reshape(-1, self.dim)

    def describe(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "elements": int(self.elements.shape[0]),
            "free_dofs": self.free,
            "linear_solver": str(self.p["linear_solver"]),
        }


def kirsch(points: np.ndarray, radius: float, traction: float) -> np.ndarray:
    """Kirsch's stress field ``(..., 3)`` as ``(xx, yy, xy)`` around a circular hole of
    ``radius`` at the origin of an infinite plate under the remote stress ``traction``
    along x."""
    x, y = points[..., 0], points[..., 1]
    r = np.maximum(np.hypot(x, y), radius)
    theta = np.arctan2(y, x)
    q2, q4 = (radius / r) ** 2, (radius / r) ** 4
    c2, s2 = np.cos(2 * theta), np.sin(2 * theta)
    rr = 0.5 * traction * ((1 - q2) + (1 + 3 * q4 - 4 * q2) * c2)
    tt = 0.5 * traction * ((1 + q2) - (1 + 3 * q4) * c2)
    rt = -0.5 * traction * (1 - 3 * q4 + 2 * q2) * s2
    c, s = np.cos(theta), np.sin(theta)
    xx = rr * c * c + tt * s * s - 2 * rt * s * c
    yy = rr * s * s + tt * c * c + 2 * rt * s * c
    xy = (rr - tt) * s * c + rt * (c * c - s * s)
    return np.stack([xx, yy, xy], axis=-1)


class PlateWithHole(QuasiStatic):
    """A plate with a small circular hole pulled along x: tatva's linear elasticity
    example on a structured quadrilateral mesh.

    The right half of the plate is modelled, with the symmetry line fixed in x, one point
    held in y and the traction applied to the right edge in ``steps`` increments.
    Parameters: ``length``, ``height``, ``radius``; ``n_radial``, ``n_angular`` and
    ``grading`` of the mesh; ``youngs_modulus``, ``poisson_ratio``, ``plane_stress``;
    ``traction``; ``compare_radius`` (in hole radii: where the stress is compared with
    Kirsch's solution for an infinite plate).
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **QuasiStatic.defaults,
        "length": 1.0,
        "height": 2.0,
        "radius": 0.05,
        "n_radial": 24,
        "n_angular": 48,
        "grading": 40.0,
        "youngs_modulus": 1.0,
        "poisson_ratio": 0.3,
        "plane_stress": False,
        "traction": 1e-2,
        "compare_radius": 6.0,
        "steps": 5,
        "newton_iterations": 1,
        "exaggeration": 10.0,
    }

    def problem(self) -> None:
        import jax
        import jax.numpy as jnp
        from tatva import Mesh, Operator, element

        p = self.p
        self.dim = 2
        self.length, self.radius = float(p["length"]), float(p["radius"])
        self.traction = float(p["traction"])
        points, quads = meshes.plate_with_hole(
            self.length,
            float(p["height"]),
            self.radius,
            int(p["n_radial"]),
            int(p["n_angular"]),
            float(p["grading"]),
        )
        self.points, self.elements, self.draw = points, quads, quads
        dtype = self.rt.dtype
        coords = jnp.asarray(points, dtype=dtype)
        self.op = Operator(Mesh(coords, jnp.asarray(quads, dtype=jnp.int32)), element.Quad4())
        young, nu = float(p["youngs_modulus"]), float(p["poisson_ratio"])
        self.mu = young / (2 * (1 + nu))
        if bool(p["plane_stress"]):
            self.lmbda = 2 * nu * self.mu / (1 - nu)
            self.out_of_plane = 0.0
        else:
            self.lmbda = young * nu / ((1 - 2 * nu) * (1 + nu))
            self.out_of_plane = nu

        left = np.flatnonzero(points[:, 0] == 0.0)
        right = np.flatnonzero(np.isclose(points[:, 0], self.length))
        anchor = right[np.argmin(np.abs(points[right, 1]))]
        self.fixed = np.concatenate([2 * left, [2 * anchor + 1]])
        self.prescribed = np.zeros(2 * len(points))
        # the traction as nodal forces: the length of the loaded edge that belongs to each
        # node is the derivative of the edge integral of a nodal field
        order = right[np.argsort(points[right, 1])]
        edge = np.stack([order[:-1], order[1:]], axis=1)
        line = Operator(Mesh(coords, jnp.asarray(edge, dtype=jnp.int32)), element.Line2())
        share = np.asarray(jax.jacrev(line.integrate)(jnp.ones(len(points), dtype=dtype)))
        self.external = np.zeros(2 * len(points))
        self.external[2 * right] = self.traction * share[right]

    def density(self, grad_u: Any) -> Any:
        import jax.numpy as jnp

        strain = 0.5 * (grad_u + jnp.swapaxes(grad_u, -1, -2))
        trace = strain[..., 0, 0] + strain[..., 1, 1]
        return self.mu * jnp.sum(strain * strain, axis=(-1, -2)) + 0.5 * self.lmbda * trace**2

    # -- stresses --------------------------------------------------------------------------

    def _centres(self) -> np.ndarray:
        return self.points[self.elements].mean(axis=1)

    def _element_stress(self, state: Any) -> np.ndarray:
        """``(K, 3)``: xx, yy, xy per element."""
        s = np.asarray(self._stress(state["u"], state["load"]))
        return np.stack([s[:, 0, 0], s[:, 1, 1], 0.5 * (s[:, 0, 1] + s[:, 1, 0])], axis=-1)

    def _von_mises(self, stress: np.ndarray) -> np.ndarray:
        xx, yy, xy = stress[..., 0], stress[..., 1], stress[..., 2]
        zz = self.out_of_plane * (xx + yy)
        return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * xy**2)

    def frame(self, state: Any) -> dict[str, Any]:
        u = self.displacement(state)
        mises = self._von_mises(self._element_stress(state))
        return {
            "displacement": np.linalg.norm(u, axis=1),
            "von_mises": meshes.nodal_average(mises, self.elements, self.nodes),
            "translation": u,
        }

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        scale = float(self.p["exaggeration"])
        return (
            FieldSample(
                "loading",
                {"displacement": frames["displacement"], "von_mises": frames["von_mises"]},
                kind="mesh",
                points=self.points,
                cells=self.draw,
                times=np.asarray(times) / int(self.p["steps"]),
                meta={
                    "title": f"Plate with a hole under tension, displacements x {scale:g}",
                    "time_label": "load",
                    "positions": self.points[None] + scale * np.asarray(frames["translation"]),
                    "fps": 4,
                },
            ),
        )

    def _near(self) -> np.ndarray:
        """Elements whose centre lies within ``compare_radius`` hole radii of the hole."""
        r = np.hypot(*self._centres().T)
        return np.flatnonzero(r <= float(self.p["compare_radius"]) * self.radius)

    def evaluate(self, state: Any) -> dict[str, float]:
        load = float(state["load"])
        applied = load * self.traction
        stress = self._element_stress(state)
        exact = kirsch(self._centres(), self.radius, applied)
        x, y = np.moveaxis(self.points[self.elements], -1, 0)
        area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1))
        near = self._near()

        def rel_l2(rows: np.ndarray, column: int) -> float:
            error = stress[rows, column] - exact[rows, column]
            scale = np.sum(area[rows] * exact[rows, column] ** 2)
            return float(np.sqrt(np.sum(area[rows] * error**2) / scale))

        everywhere = np.arange(len(stress))
        peak = int(np.argmax(stress[:, 0]))
        factor, expected = float(stress[peak, 0] / applied), float(exact[peak, 0] / applied)
        return {
            "eval/sigma_xx_rel_l2": rel_l2(near, 0),
            "eval/sigma_xx_rel_l2_plate": rel_l2(everywhere, 0),
            "eval/stress_concentration": factor,
            "eval/stress_concentration_reference": expected,
            "eval/stress_concentration_rel_err": abs(factor - expected) / expected,
            "eval/residual": float(
                np.linalg.norm(np.asarray(self._residual(state["u"], state["load"])))
            ),
        }

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "architecture": "tatva Operator on Quad4, small-strain linear elasticity",
            "reference": {
                "kind": "analytic",
                "name": "Kirsch's solution for a circular hole in an infinite plate",
                "detail": "eval/sigma_xx_rel_l2 is the area-weighted relative L2 error of the "
                f"element stress sigma_xx within {self.p['compare_radius']} hole radii; "
                "eval/stress_concentration is the largest element sigma_xx over the applied "
                "traction, compared with Kirsch's value at the centre of that element (3 at "
                "the edge of the hole itself); the plate is "
                f"finite ({self.p['length']} x {self.p['height']}, radius {self.p['radius']})",
            },
        }

    # -- inference, export, views ----------------------------------------------------------

    def example_inputs(self) -> dict[str, Any]:
        return {"traction": np.asarray(self.traction, dtype=np.float64)}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """The plate under another traction: nodal displacements ``(N, 2)`` and the element
        stress ``(K, 3)`` as xx, yy, xy. The response is linear, so one Newton iteration
        from rest is the solution."""
        import jax.numpy as jnp

        load = jnp.asarray(inputs["traction"], dtype=self.rt.dtype) / self.traction
        zero = jnp.zeros((self.free,), dtype=self.rt.dtype)
        u = self._increment(zero, jnp.zeros((), dtype=self.rt.dtype), load)
        full = jnp.reshape(self._full(u, load), (-1, 2))
        grad_u = jnp.mean(self.op.grad(full), axis=1)
        strain = 0.5 * (grad_u + jnp.swapaxes(grad_u, -1, -2))
        trace = strain[:, 0, 0] + strain[:, 1, 1]
        xx = 2 * self.mu * strain[:, 0, 0] + self.lmbda * trace
        yy = 2 * self.mu * strain[:, 1, 1] + self.lmbda * trace
        xy = 2 * self.mu * strain[:, 0, 1]
        return {"displacement": full, "stress": jnp.stack([xx, yy, xy], axis=-1)}

    def fields(self, state: Any) -> Iterable[FieldSample]:
        applied = float(state["load"]) * self.traction
        stress = self._element_stress(state)
        near = self._near()
        used = np.unique(self.elements[near])
        local = np.full(self.nodes, -1)
        local[used] = np.arange(len(used))
        cells = local[self.elements[near]]
        mine = meshes.nodal_average(stress[near], cells, len(used))
        exact = meshes.nodal_average(
            kirsch(self._centres()[near], self.radius, applied), cells, len(used)
        )
        fields: dict[str, Any] = {}
        for column, name in enumerate(("sigma_xx", "sigma_yy")):
            fields[name] = mine[:, column]
            fields[f"{name}_reference"] = exact[:, column]
            fields[f"{name}_error"] = np.abs(mine[:, column] - exact[:, column])
        yield FieldSample(
            "hole",
            fields,
            kind="mesh",
            points=self.points[used],
            cells=cells,
            meta={"title": "Stress around the hole against Kirsch's solution"},
        )


def uniaxial_neo_hookean(stretch: np.ndarray, mu: float, lmbda: float) -> tuple[Any, Any]:
    """``(lateral stretch, first Piola-Kirchhoff stress)`` of the compressible neo-Hookean
    solid ``psi = mu / 2 (I1 - 3 - 2 ln J) + lmbda / 2 (ln J)^2`` pulled to ``stretch``
    with free sides. The lateral stretch ``b`` is the root of
    ``mu (b^2 - 1) + lmbda ln(stretch b^2) = 0``."""
    stretch = np.asarray(stretch, dtype=np.float64)
    b = np.ones_like(stretch)
    for _ in range(60):
        value = mu * (b**2 - 1) + lmbda * np.log(stretch * b**2)
        b = b - value / (2 * mu * b + 2 * lmbda / b)
    log_j = np.log(stretch * b**2)
    return b, mu * (stretch - 1 / stretch) + lmbda * log_j / stretch


class NeoHookeanBar(QuasiStatic):
    """A neo-Hookean bar of tetrahedra pulled to ``stretch`` in ``steps`` increments:
    the material, element and Newton solve of tatva's 3D hyperelasticity example under
    uniaxial tension, where the stress is known in closed form.

    Three faces slide on their planes, the far end is moved along x, the sides are free.
    Parameters: ``length``, ``width``, ``height``, ``cells`` (hexahedral cells per
    direction, six tetrahedra each), ``mu``, ``lmbda``, ``stretch``.
    """

    defaults: ClassVar[Mapping[str, Any]] = {
        **QuasiStatic.defaults,
        "length": 10.0,
        "width": 1.0,
        "height": 1.0,
        "cells": [20, 3, 3],
        "mu": 500.0,
        "lmbda": 1000.0,
        "stretch": 1.5,
        "steps": 10,
        "newton_iterations": 6,
    }

    def problem(self) -> None:
        import jax.numpy as jnp
        from tatva import Mesh, Operator, element

        p = self.p
        self.dim = 3
        self.size = (float(p["length"]), float(p["width"]), float(p["height"]))
        nx, ny, nz = (int(c) for c in p["cells"])
        points, tets = meshes.box_tetrahedra(self.size, (nx, ny, nz))
        self.points, self.elements = points, tets
        self.draw = meshes.boundary_triangles(tets)
        coords = jnp.asarray(points, dtype=self.rt.dtype)
        self.op = Operator(Mesh(coords, jnp.asarray(tets, dtype=jnp.int32)), element.Tetrahedron4())
        self.mu, self.lmbda = float(p["mu"]), float(p["lmbda"])
        self.stretch = float(p["stretch"])
        length = self.size[0]
        back = np.flatnonzero(points[:, 0] == 0.0)
        front = np.flatnonzero(np.isclose(points[:, 0], length))
        self.side = np.flatnonzero(np.isclose(points[:, 1], self.size[1]))
        self.fixed = np.concatenate(
            [
                3 * back,
                3 * front,
                3 * np.flatnonzero(points[:, 1] == 0.0) + 1,
                3 * np.flatnonzero(points[:, 2] == 0.0) + 2,
            ]
        )
        self.prescribed = np.zeros(3 * len(points))
        self.prescribed[3 * front] = (self.stretch - 1.0) * length
        self.external = np.zeros(3 * len(points))
        self._curve: list[tuple[float, float]] = []

    def density(self, grad_u: Any) -> Any:
        import jax.numpy as jnp

        f = grad_u + jnp.eye(3, dtype=grad_u.dtype)
        log_j = jnp.log(jnp.linalg.det(f))
        first = jnp.sum(f * f, axis=(-1, -2))
        return 0.5 * self.mu * (first - 3 - 2 * log_j) + 0.5 * self.lmbda * log_j**2

    # -- stress ----------------------------------------------------------------------------

    def _nominal(self, state: Any) -> Any:
        """The force on the moved end over the undeformed cross-section: the derivative of
        the energy with respect to the end displacement."""
        import jax

        work = jax.grad(self._potential, argnums=1)(state["u"], state["load"])
        _, width, height = self.size
        return work / ((self.stretch - 1.0) * self.size[0] * width * height)

    def _stretch(self, load: Any) -> Any:
        return 1.0 + load * (self.stretch - 1.0)

    def observe(self, state: Any) -> dict[str, Any]:
        out = super().observe(state)
        out["stretch"] = self._stretch(state["load"])
        out["stress"] = self._nominal(state)
        return out

    def _nodal_stress(self, state: Any) -> np.ndarray:
        s = np.asarray(self._stress(state["u"], state["load"]))[:, 0, 0]
        return meshes.nodal_average(s, self.elements, self.nodes)

    def frame(self, state: Any) -> dict[str, Any]:
        u = self.displacement(state)
        self._curve.append((float(self._stretch(state["load"])), float(self._nominal(state))))
        return {
            "displacement": np.linalg.norm(u, axis=1),
            "stress_xx": self._nodal_stress(state),
            "translation": u,
        }

    def series(self, frames: dict[str, Any], times: Any) -> Iterable[FieldSample]:
        yield FieldSample(
            "stretching",
            {"displacement": frames["displacement"], "stress_xx": frames["stress_xx"]},
            kind="mesh",
            points=self.points + np.asarray(frames["translation"])[-1],
            cells=self.draw,
            cell_types=np.full(len(self.draw), VTK_TRIANGLE, dtype=np.uint8),
            times=self._stretch(np.asarray(times) / int(self.p["steps"])),
            meta={
                "title": "Neo-Hookean bar in uniaxial tension",
                "time_label": "stretch",
                "positions": self.points[None] + np.asarray(frames["translation"]),
                "fps": 4,
            },
        )
        curve = np.asarray(sorted(set(self._curve)))
        curve = curve[curve[:, 0] > 1.0] if len(curve) else curve
        if len(curve) >= 2:
            _, exact = uniaxial_neo_hookean(curve[:, 0], self.mu, self.lmbda)
            yield FieldSample(
                "stress-stretch",
                {
                    "stress": curve[:, 1],
                    "stress_reference": exact,
                    "stress_error": np.abs(curve[:, 1] - exact),
                },
                coords={"x": curve[:, 0]},
                meta={"title": "Nominal stress against stretch: tatva and the closed form"},
            )

    def evaluate(self, state: Any) -> dict[str, float]:
        stretch = float(self._stretch(state["load"]))
        lateral, exact = uniaxial_neo_hookean(np.asarray(stretch), self.mu, self.lmbda)
        mine = float(self._nominal(state))
        u = self.displacement(state)
        lateral_fe = 1.0 + float(u[self.side, 1].mean()) / self.size[1]
        out = {
            "eval/stretch": stretch,
            "eval/stress": mine,
            "eval/stress_reference": float(exact),
            "eval/stress_rel_err": abs(mine - float(exact)) / abs(float(exact)),
            "eval/lateral_stretch_rel_err": abs(lateral_fe - float(lateral)) / float(lateral),
            "eval/residual": float(
                np.linalg.norm(np.asarray(self._residual(state["u"], state["load"])))
            ),
        }
        curve = np.asarray(sorted(set(self._curve)))
        curve = curve[curve[:, 0] > 1.0] if len(curve) else curve
        if len(curve) >= 2:
            _, along = uniaxial_neo_hookean(curve[:, 0], self.mu, self.lmbda)
            out["eval/curve_rel_l2"] = float(
                np.linalg.norm(curve[:, 1] - along) / np.linalg.norm(along)
            )
        return out

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "architecture": "tatva Operator on Tetrahedron4, compressible neo-Hookean energy",
            "reference": {
                "kind": "analytic",
                "name": "uniaxial tension of the compressible neo-Hookean solid",
                "detail": "eval/stress_rel_err compares the force on the moved end over the "
                "undeformed cross-section with P = mu (s - 1/s) + lmbda ln(J) / s, where the "
                "lateral stretch b solves mu (b^2 - 1) + lmbda ln(s b^2) = 0 and J = s b^2; "
                "eval/curve_rel_l2 does so over all load increments",
            },
        }

    # -- inference, export, views ----------------------------------------------------------

    def example_inputs(self) -> dict[str, Any]:
        return {"stretch": np.asarray(self.stretch, dtype=np.float64)}

    def predict(self, state: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """The bar pulled to another ``stretch`` from rest, in the same number of
        increments: nodal displacements ``(N, 3)`` and the nominal stress."""
        import jax
        import jax.numpy as jnp

        dtype = self.rt.dtype
        steps = int(self.p["steps"])
        target = (jnp.asarray(inputs["stretch"], dtype=dtype) - 1.0) / (self.stretch - 1.0)

        def body(carry: Any, k: Any) -> tuple[Any, None]:
            u, before = carry
            load = target * (k + 1) / steps
            return (self._increment(u, before, load), load), None

        start = (jnp.zeros((self.free,), dtype=dtype), jnp.zeros((), dtype=dtype))
        (u, load), _ = jax.lax.scan(body, start, jnp.arange(steps))
        final = {"u": u, "load": load}
        return {
            "displacement": jnp.reshape(self._full(u, load), (-1, 3)),
            "stress": self._nominal(final),
        }

    def fields(self, state: Any) -> Iterable[FieldSample]:
        stretch = float(self._stretch(state["load"]))
        if stretch <= 1.0:
            return
        _, exact = uniaxial_neo_hookean(np.asarray(stretch), self.mu, self.lmbda)
        u = self.displacement(state)
        mine = self._nodal_stress(state)
        reference = np.full(self.nodes, float(exact))
        yield FieldSample(
            "bar",
            {
                "stress_xx": mine,
                "stress_xx_reference": reference,
                "stress_xx_error": np.abs(mine - reference),
            },
            kind="mesh",
            points=self.points + u,
            cells=self.draw,
            cell_types=np.full(len(self.draw), VTK_TRIANGLE, dtype=np.uint8),
            meta={"title": f"First Piola-Kirchhoff stress P_xx at stretch {stretch:.3g}"},
        )
