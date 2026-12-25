# SPDX-License-Identifier: Apache-2.0
"""JAX physics-AI frameworks in Frontier.

``frontier_jax.runtime`` is the layer every JAX framework shares (devices and sharding,
the compile cache, one checkpoint format, DLPack exchange, ONNX and StableHLO export);
``frontier_jax.adapter.JaxAdapter`` is the Frontier lifecycle written once on top of it;
each framework is a sub-package with a ``framework.toml`` and its cases. Importing this
package imports neither JAX nor any framework.
"""

__version__ = "0.1.0"
