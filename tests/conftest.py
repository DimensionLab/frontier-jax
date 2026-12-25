# SPDX-License-Identifier: Apache-2.0
"""Tests marked ``slow`` train or simulate; they run with ``--run-slow``."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-slow", action="store_true", help="run tests that train or simulate")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: trains or simulates (needs --run-slow)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="trains or simulates: --run-slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
