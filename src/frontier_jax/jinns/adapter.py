# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from frontier_jax.adapter import JaxAdapter

_SPACE_TIME = "frontier_jax.jinns.cases.spacetime:SpaceTime1D"
_PIPE = "frontier_jax.jinns.cases.pipe:PipeFlow"


class JinnsAdapter(JaxAdapter):
    cases = {
        "burgers-1d": _SPACE_TIME,
        "burgers-1d-inverse": _SPACE_TIME,
        "fisher-kpp-1d": _SPACE_TIME,
        "navier-stokes-pipe-2d": _PIPE,
        "navier-stokes-pipe-2d-soft": _PIPE,
        "lotka-volterra": "frontier_jax.jinns.cases.ode:LotkaVolterra",
        "poisson-inverse-2d": "frontier_jax.jinns.cases.poisson:PoissonInverse",
        "heat-2d": "frontier_jax.jinns.cases.heat:Heat2D",
    }
