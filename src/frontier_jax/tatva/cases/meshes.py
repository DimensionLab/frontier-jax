# SPDX-License-Identifier: Apache-2.0
"""Structured meshes of the tatva examples, built with NumPy (no mesh generator needed)."""

from __future__ import annotations

import numpy as np


def plate_with_hole(
    length: float, height: float, radius: float, n_radial: int, n_angular: int, grading: float
) -> tuple[np.ndarray, np.ndarray]:
    """The right half of a plate with a central hole: ``x`` in ``[0, length]``, ``y`` in
    ``[-height / 2, height / 2]``, a half hole of ``radius`` at the origin.

    Bilinear quadrilaterals on rays from the hole to the outer edge: ``n_angular``
    divisions over the half circle (rounded up to a multiple of four so that rays meet the
    corners of a square half plate), ``n_radial`` divisions along each ray whose size grows
    by ``grading`` from the hole to the edge. Returns ``(points (N, 2), quads (K, 4))``
    with counter-clockwise quads; node ``ir * (n_angular + 1) + it``.
    """
    n_angular = 4 * max(1, -(-n_angular // 4))
    corner = np.arctan2(height / 2, length)
    quarter = n_angular // 4
    theta = np.concatenate(
        [
            np.linspace(-np.pi / 2, -corner, quarter, endpoint=False),
            np.linspace(-corner, corner, 2 * quarter, endpoint=False),
            np.linspace(corner, np.pi / 2, quarter + 1),
        ]
    )
    cos, sin = np.cos(theta), np.sin(theta)
    with np.errstate(divide="ignore"):
        outer = np.minimum(
            length / np.maximum(cos, 1e-300), (height / 2) / np.maximum(np.abs(sin), 1e-300)
        )
    s = np.linspace(0.0, 1.0, n_radial + 1)
    ramp = (grading**s - 1.0) / (grading - 1.0) if grading != 1.0 else s
    r = radius + (outer[None, :] - radius) * ramp[:, None]  # (n_radial + 1, n_angular + 1)
    points = np.stack([r * cos[None, :], r * sin[None, :]], axis=-1).reshape(-1, 2)
    # the symmetry line and the loaded edge exactly on their coordinates
    points[np.abs(points[:, 0]) < 1e-12 * length, 0] = 0.0
    ir, it = np.meshgrid(np.arange(n_radial), np.arange(n_angular), indexing="ij")
    n0 = (ir * (n_angular + 1) + it).ravel()
    quads = np.stack([n0, n0 + n_angular + 1, n0 + n_angular + 2, n0 + 1], axis=1)
    return points, quads


def box_tetrahedra(
    lengths: tuple[float, float, float], cells: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """A box ``[0, lx] x [0, ly] x [0, lz]`` of ``cells`` hexahedral cells, each split into
    six tetrahedra around its body diagonal. Returns ``(points (N, 3), tets (K, 4))`` with
    positive volumes."""
    (lx, ly, lz), (nx, ny, nz) = lengths, cells
    x, y, z = (
        np.linspace(0.0, lx, nx + 1),
        np.linspace(0.0, ly, ny + 1),
        np.linspace(0.0, lz, nz + 1),
    )
    gz, gy, gx = np.meshgrid(z, y, x, indexing="ij")
    points = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    sx, sy, sz = 1, nx + 1, (nx + 1) * (ny + 1)
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    c = (i * sx + j * sy + k * sz).ravel()
    # the corners of a cell, by their offsets along x, y, z
    v = {(a, b, d): c + a * sx + b * sy + d * sz for a in (0, 1) for b in (0, 1) for d in (0, 1)}
    # the six paths from corner 000 to corner 111, one tetrahedron each
    paths = [
        ((1, 0, 0), (1, 1, 0)),
        ((1, 0, 0), (1, 0, 1)),
        ((0, 0, 1), (1, 0, 1)),
        ((0, 1, 0), (1, 1, 0)),
        ((0, 1, 0), (0, 1, 1)),
        ((0, 0, 1), (0, 1, 1)),
    ]
    tets = np.concatenate(
        [np.stack([v[(0, 0, 0)], v[a], v[b], v[(1, 1, 1)]], axis=1) for a, b in paths]
    )
    p = points[tets]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    volume = np.einsum("ki,ki->k", normal, p[:, 3] - p[:, 0])
    flip = volume < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return points, tets


def boundary_triangles(tets: np.ndarray) -> np.ndarray:
    """The faces of a tetrahedral mesh that belong to one tetrahedron only: its surface,
    ``(F, 3)``."""
    faces = np.concatenate(
        [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]
    )
    key = np.sort(faces, axis=1)
    _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]]


def nodal_average(values: np.ndarray, cells: np.ndarray, nodes: int) -> np.ndarray:
    """Element values ``(K, ...)`` averaged onto the nodes of their cells: ``(N, ...)``."""
    values = np.asarray(values)
    total = np.zeros((nodes, *values.shape[1:]))
    count = np.zeros(nodes)
    for column in range(cells.shape[1]):
        np.add.at(total, cells[:, column], values)
        np.add.at(count, cells[:, column], 1.0)
    return total / np.maximum(count, 1.0).reshape(-1, *([1] * (values.ndim - 1)))
