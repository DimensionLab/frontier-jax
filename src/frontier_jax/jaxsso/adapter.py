# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from frontier_jax.adapter import JaxAdapter

_SHAPE = "frontier_jax.jaxsso.cases.shape:ShapeOptimisation"


class JaxssoAdapter(JaxAdapter):
    """JaxSSO examples. Every shape optimisation is the one :class:`ShapeOptimisation` case
    with another ``structure``; the seismic example marches JaxSSO's Newmark integrator."""

    cases = {
        "truss-3d-shape": _SHAPE,
        "gridshell-station-shape": _SHAPE,
        "shell-pressure-form-finding": _SHAPE,
        "arch-sap2000": _SHAPE,
        "bridge-seismic-dynamics": "frontier_jax.jaxsso.cases.dynamics:SeismicBridge",
    }
