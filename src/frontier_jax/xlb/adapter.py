# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from frontier_jax.adapter import JaxAdapter


class XlbAdapter(JaxAdapter):
    """XLB examples on the JAX backend. The flow examples share one stepper case
    (:class:`frontier_jax.xlb.cases.lattice.FlowCase`) and differ in geometry, boundary
    conditions and the benchmark they are checked against."""

    cases = {
        "lid-driven-cavity-2d": "frontier_jax.xlb.cases.cavity:LidDrivenCavity",
        "density-target-2d": "frontier_jax.xlb.cases.inverse:DensityTarget",
        "flow-past-sphere-3d": "frontier_jax.xlb.cases.sphere:FlowPastSphere",
        "turbulent-channel-3d": "frontier_jax.xlb.cases.channel:TurbulentChannel",
    }
