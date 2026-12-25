# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from frontier_jax.adapter import JaxAdapter

_SOLVER = "frontier_jax.exponax.cases.solver:Solver"


class ExponaxAdapter(JaxAdapter):
    """Exponax examples. Every solver example is the one :class:`Solver` case with other
    parameters; a run can name any Exponax stepper the same way."""

    cases = {
        "advection-2d": _SOLVER,
        "burgers-1d": _SOLVER,
        "kuramoto-sivashinsky-1d": _SOLVER,
        "korteweg-de-vries-1d": _SOLVER,
        "kolmogorov-flow-2d": _SOLVER,
        "kolmogorov-flow-3d": _SOLVER,
        "gray-scott-2d": _SOLVER,
        "swift-hohenberg-3d": _SOLVER,
        "burgers-3d": _SOLVER,
        "burgers-operator-1d": "frontier_jax.exponax.cases.operator:StepperOperator",
    }
