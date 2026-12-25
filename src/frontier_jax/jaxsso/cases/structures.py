# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""The structures of the JaxSSO examples: geometry, members, supports, loads, and the map
from design variables to nodal coordinates.

Each builder states one upstream example with JaxSSO's own model builder and returns a
:class:`Structure`: the stateless ``(FEMesh, FEParams)`` pair JaxSSO differentiates
through, plus what the optimisation and the views need.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

#: the grid shell of the upstream example, pinned to the revision it was read at
STATION_URL = (
    "https://raw.githubusercontent.com/GaoyuanWu/JaxSSO/"
    "aeb2b62e226efe19d8700c79e298345261cfc471/Examples/Data/Station.json"
)
STATION_SHA256 = "c391420e5cd371525a14d9b518edb5f1c1cf17b36a1f59a28bdf60710863c3a4"


@dataclass
class Structure:
    """One structure and its design problem."""

    title: str
    mesh: Any  #: JaxSSO ``FEMesh``
    params: Any  #: JaxSSO ``FEParams`` of the structure as built
    #: design variables ``(D,)`` -> nodal coordinates ``(N, 3)``; a pure JAX function
    shape: Callable[[Any], Any]
    x0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    #: two-node members ``(K, 2)`` and their axial stiffness ``EA (K,)``
    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), int))
    axial: np.ndarray = field(default_factory=lambda: np.zeros((0,)))
    quads: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), int))
    #: numbers the upstream example or its tests state, and what they are;
    #: ``initial_is`` says whether the initial number is of the structure as ``built`` or at
    #: the ``start`` of the optimisation (the first design, after any filter)
    published: dict[str, Any] = field(default_factory=dict)
    #: what a reduction of the strain energy is measured from: ``built`` or ``start``
    baseline: str = "start"


def _unbounded(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.full(n, -np.inf), np.full(n, np.inf)


def truss_bridge(p: Mapping[str, Any]) -> Structure:
    """The through-truss bridge of ``Truss_3D_Shape``: two parallel-chord side trusses on
    four pinned corners, traffic loads on the deck nodes and self-weight. The design
    variables are the lateral and vertical coordinates of every top-chord node."""
    import jax.numpy as jnp
    import JaxSSO

    n_bay = int(p.get("bays", 6))
    span, width, depth = float(p.get("span", 18.0)), float(p.get("width", 3.2)), 1.6
    young, area, density = 2.0e11, 1.5e-3, 7850.0
    deck_load = float(p.get("deck_load", -35e3))
    xs = np.linspace(-0.5 * span, 0.5 * span, n_bay + 1)

    def bottom(side: int, ix: int) -> int:
        return side * (n_bay + 1) + ix

    def top(side: int, ix: int) -> int:
        return (2 + side) * (n_bay + 1) + ix

    points = np.zeros((4 * (n_bay + 1), 3))
    for ix, x in enumerate(xs):
        for side, y in enumerate((-0.5 * width, 0.5 * width)):
            points[bottom(side, ix)] = [x, y, 0.0]
            points[top(side, ix)] = [x, y, depth]
    bars: list[tuple[int, int]] = []
    for ix in range(n_bay):  # chords
        for s in (0, 1):
            bars += [(bottom(s, ix), bottom(s, ix + 1)), (top(s, ix), top(s, ix + 1))]
    for ix in range(n_bay + 1):  # deck beams, top struts, hangers
        bars += [(bottom(0, ix), bottom(1, ix)), (top(0, ix), top(1, ix))]
        bars += [(bottom(s, ix), top(s, ix)) for s in (0, 1)]
    for ix in range(n_bay):  # web diagonals and plan bracing
        for s in (0, 1):
            if ix < n_bay // 2:
                bars.append((bottom(s, ix), top(s, ix + 1)))
            else:
                bars.append((top(s, ix), bottom(s, ix + 1)))
        bars += [(bottom(0, ix), bottom(1, ix + 1)), (top(0, ix), top(1, ix + 1))]
    for end in (0, n_bay):  # portal bracing
        bars += [(bottom(0, end), top(1, end)), (bottom(1, end), top(0, end))]
    lines = np.asarray(bars, dtype=int)

    model = JaxSSO.Model()
    for tag, (x, y, z) in enumerate(points):
        model.add_node(tag, float(x), float(y), float(z))
    for tag in (bottom(0, 0), bottom(1, 0), bottom(0, n_bay), bottom(1, n_bay)):
        model.add_support(tag, [1, 1, 1, 0, 0, 0])
    for ix in range(1, n_bay):
        for s in (0, 1):
            model.add_nodal_load(bottom(s, ix), [0.0, 0.0, deck_load, 0.0, 0.0, 0.0])
    for tag, (i, j) in enumerate(lines):
        model.add_truss(tag, int(i), int(j), young, area, rho=density)
    model.set_gravity([0.0, 0.0, -9.81])
    mesh, params = JaxSSO.from_model(model)

    tops = np.array([top(s, ix) for s in (0, 1) for ix in range(n_bay + 1)])
    x0 = points[tops][:, 1:3].reshape(-1)  # (y, z) per top node
    lower = np.tile([-0.5 * width, 0.6], (len(tops), 1))
    upper = np.tile([-0.45, 4.5], (len(tops), 1))
    lower[n_bay + 1 :, 0], upper[n_bay + 1 :, 0] = 0.45, 0.5 * width
    base = params.crds

    def shape(x: Any) -> Any:
        yz = jnp.reshape(x, (-1, 2))
        return base.at[tops, 1].set(yz[:, 0]).at[tops, 2].set(yz[:, 1])

    published: dict[str, Any] = {}
    if (n_bay, span, width, deck_load) == (6, 18.0, 3.2, -35e3):
        published = {
            "initial_strain_energy": 3665.72,
            "initial_is": "start",
            "initial_max_deflection_mm": 25.43,
            "optimised_strain_energy": 1084.87,
            "optimised_by": "MMA (NLopt), 50 iterations",
            "source": "printed by Examples/Truss_3D_Shape.ipynb",
        }
    return Structure(
        title="3D truss bridge: shape of the top chords",
        mesh=mesh,
        params=params,
        shape=shape,
        x0=x0,
        lower=lower.reshape(-1),
        upper=upper.reshape(-1),
        lines=lines,
        axial=np.full(len(lines), young * area),
        published=published,
    )


def gridshell_station(p: Mapping[str, Any], path: Path) -> Structure:
    """The station grid shell of ``Gridshell_Station_Shape``: every mesh edge a beam, the
    marked boundary vertices pinned, a point load on every other node. The design variables
    are the heights of the free nodes, passed through a cone filter of ``filter_radius``."""
    import jax.numpy as jnp
    import JaxSSO

    data = json.loads(Path(path).read_text())
    faces = np.asarray(data["faces"], dtype=int)
    vertices = np.asarray(data["vertices"], dtype=float)
    fixed = np.flatnonzero(np.asarray(data["vertex_is_red"]))
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    lines = np.unique(np.sort(edges, axis=1), axis=0)
    points = vertices - np.array([vertices[:, 0].min(), vertices[:, 1].min(), 0.0])
    n = len(points)
    design = np.setdiff1d(np.arange(n), fixed)

    h, b = 0.2, 0.1  # rectangular section
    young = 37900e5
    shear = young / 2.6
    iy, iz = b * h**3 / 12, h * b**3 / 12
    section = [young, shear, iy, iz, iy + iz, b * h]
    loads = np.zeros((n, 6))
    loads[design, 2] = float(p.get("point_load", 10.0))
    mesh, params = JaxSSO.from_arrays(
        points,
        (fixed[:, None] * 6 + np.arange(3)[None, :]).ravel(),
        cnct_beamcols=lines,
        prop_beamcols=np.tile(section, (len(lines), 1)),
        nodal_loads=loads.ravel(),
    )
    radius = float(p.get("filter_radius", 4.0))
    kernel = JaxSSO.build_kernel_filter(points[:, :2], radius)
    heights, base = jnp.asarray(points[:, 2]), params.crds

    def shape(x: Any) -> Any:
        smooth = JaxSSO.apply_filter(kernel, heights.at[design].set(x))
        return base.at[design, 2].set(smooth[design])

    published: dict[str, Any] = {}
    if (n, radius, float(p.get("point_load", 10.0))) == (2829, 4.0, 10.0):
        published = {
            "initial_strain_energy": 322.0275890225081,
            "initial_is": "start",
            "optimised_strain_energy": 4.196390573301354,
            "optimised_by": "150 steps of max-normalised gradient descent, step 0.1",
            "source": "printed by Examples/Gridshell_Station_Shape.ipynb",
        }
    lower, upper = _unbounded(len(design))
    return Structure(
        title="Station grid shell: heights of the free nodes",
        mesh=mesh,
        params=params,
        shape=shape,
        x0=points[design, 2],
        lower=lower,
        upper=upper,
        lines=lines,
        axial=np.full(len(lines), young * b * h),
        published=published,
    )


def pressure_shell(p: Mapping[str, Any]) -> Structure:
    """The square shell of ``Shell_Pressure_Form_Finding``: MITC-4 quads pinned at the four
    corner regions under a follower pressure. The design variables are the heights of the
    free nodes, between 0 and ``max_height``, passed through a cone filter."""
    import jax.numpy as jnp
    import JaxSSO

    n_div = int(p.get("divisions", 10))
    span = float(p.get("span", 10.0))
    thickness, young, poisson = 0.08, 3.0e10, 0.20
    pressure = float(p.get("pressure", -5000.0))
    radius = float(p.get("filter_radius", 2.6))
    grid = np.linspace(-0.5 * span, 0.5 * span, n_div + 1)

    def node(ix: int, iy: int) -> int:
        return iy * (n_div + 1) + ix

    points = np.zeros(((n_div + 1) ** 2, 3))
    for iy, y in enumerate(grid):
        for ix, x in enumerate(grid):
            rise = 0.15 * np.cos(np.pi * x / span) * np.cos(np.pi * y / span)
            points[node(ix, iy)] = [x, y, rise]
    quads = np.asarray(
        [
            [node(ix, iy), node(ix + 1, iy), node(ix + 1, iy + 1), node(ix, iy + 1)]
            for iy in range(n_div)
            for ix in range(n_div)
        ],
        dtype=int,
    )
    m = n_div
    pinned = sorted(
        {
            node(0, 0),
            node(1, 0),
            node(0, 1),
            node(m, 0),
            node(m - 1, 0),
            node(m, 1),
            node(0, m),
            node(1, m),
            node(0, m - 1),
            node(m, m),
            node(m - 1, m),
            node(m, m - 1),
        }
    )
    design = np.setdiff1d(np.arange(len(points)), pinned)
    model = JaxSSO.Model()
    for tag, (x, y, z) in enumerate(points):
        model.add_node(tag, float(x), float(y), float(z))
    for tag in pinned:
        model.add_support(tag, [1, 1, 1, 0, 0, 0])
    for tag, (a, b, c, d) in enumerate(quads):
        model.add_quad(tag, int(a), int(b), int(c), int(d), thickness, young, poisson)
        model.add_quad_pressure(tag, pressure)
    mesh, params = JaxSSO.from_model(model)
    kernel = JaxSSO.build_kernel_filter(points[design, :2], radius)
    base = params.crds

    def shape(x: Any) -> Any:
        return base.at[design, 2].set(JaxSSO.apply_filter(kernel, jnp.asarray(x)))

    published: dict[str, Any] = {}
    if (n_div, span, pressure, radius) == (10, 10.0, -5000.0, 2.6):
        published = {
            "initial_strain_energy": 12841.29,
            "initial_is": "built",
            "initial_max_deflection_mm": 65.77,
            "optimised_strain_energy": 41.79,
            "optimised_by": "MMA (NLopt), 45 iterations",
            "source": "printed by Examples/Shell_Pressure_Form_Finding.ipynb",
        }
    top = float(p.get("max_height", 3.2))
    return Structure(
        title="Pressure shell: form finding of the heights",
        mesh=mesh,
        params=params,
        shape=shape,
        x0=points[design, 2],
        lower=np.zeros(len(design)),
        upper=np.full(len(design), top),
        quads=quads,
        published=published,
        baseline="built",
    )


def parabolic_arch(p: Mapping[str, Any]) -> Structure:
    """The two-hinged parabolic frame arch JaxSSO checks against SAP2000
    (``tests/fea_problem.py``): 99 beam elements over a 10 m span with a 5 m rise and a
    point load on every interior node. The parabola is the funicular of this load, so the
    optimisation starts from another arch of the same rise (``start``: ``sine``, or
    ``parabola`` to start at the benchmark) and has to find the parabola again. The design
    variables are the interior heights, between ``min_height`` and ``max_height``."""
    import JaxSSO

    n = int(p.get("nodes", 100))
    span, rise, load = 10.0, float(p.get("rise", 5.0)), float(p.get("point_load", 500.0))
    x = np.linspace(0.0, span, n)
    z = -(rise / (span**2 / 4)) * ((x - span / 2) ** 2 - span**2 / 4)
    z[0] = z[-1] = 0.0
    young = 1.999e8
    shear = young / 2.6
    iy, iz, area = 6.572e-05, 3.301e-06, 4.265e-03
    model = JaxSSO.Model()
    for tag in range(n):
        model.add_node(tag, float(x[tag]), 0.0, float(z[tag]))
        if tag in (0, n - 1):
            model.add_support(tag, [1, 1, 1, 1, 0, 1])
        else:
            model.add_nodal_load(tag, nodal_load=[0.0, 0.0, -load, 0.0, 0.0, 0.0])
    lines = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1)
    for tag, (i, j) in enumerate(lines):
        model.add_beamcol(tag, int(i), int(j), young, shear, iy, iz, iy + iz, area)
    mesh, params = JaxSSO.from_model(model)
    design = np.arange(1, n - 1)
    base = params.crds

    def shape(v: Any) -> Any:
        return base.at[design, 2].set(v)

    start = str(p.get("start", "sine"))
    if start == "sine":
        x0 = rise * np.sin(np.pi * x[design] / span)
    elif start == "parabola":
        x0 = z[design]
    else:
        raise ValueError(f"unknown start {start!r} (known: sine, parabola)")
    published: dict[str, Any] = {}
    if (n, rise, load) == (100, 5.0, 500.0):
        published = {
            "initial_strain_energy": 3503.7935,
            "initial_is": "built",
            "optimised_strain_energy": 3503.7935,
            "optimised_by": "the parabola itself, the funicular of this load",
            "source": "SAP2000 strain energy of the parabolic arch in JaxSSO "
            "tests/test_forward.py::test_model_solve",
        }
    lower = np.full(len(design), float(p.get("min_height", 0.0)))
    upper = np.full(len(design), float(p.get("max_height", rise)))
    return Structure(
        title="Two-hinged arch: heights of the interior nodes",
        mesh=mesh,
        params=params,
        shape=shape,
        x0=x0,
        lower=lower,
        upper=upper,
        lines=lines,
        axial=np.full(len(lines), young * area),
        published=published,
    )


BUILDERS = ("truss_bridge", "gridshell_station", "pressure_shell", "parabolic_arch")
