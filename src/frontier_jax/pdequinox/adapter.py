# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from frontier_jax.adapter import JaxAdapter

_OPERATOR = "frontier_jax.exponax.cases.operator:StepperOperator"
_POISSON = "frontier_jax.pdequinox.cases.poisson:PoissonSolver"


class PdequinoxAdapter(JaxAdapter):
    cases = {
        "poisson-unet-1d": _POISSON,
        "poisson-resnet-1d": _POISSON,
        "poisson-fno-1d": _POISSON,
        "kolmogorov-unet-2d": _OPERATOR,
        "kolmogorov-fno-2d": _OPERATOR,
    }
