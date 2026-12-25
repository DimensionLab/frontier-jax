# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from frontier_jax.adapter import JaxAdapter


class TatvaAdapter(JaxAdapter):
    """tatva examples: two static problems solved by Newton's method in load increments
    and an explicit wave propagation, each stated as an energy functional on a tatva
    ``Operator``."""

    cases = {
        "linear-elasticity": "frontier_jax.tatva.cases.static:PlateWithHole",
        "hyperelastic-3d": "frontier_jax.tatva.cases.static:NeoHookeanBar",
        "elastodynamics-3d": "frontier_jax.tatva.cases.dynamics:BarWave",
    }
