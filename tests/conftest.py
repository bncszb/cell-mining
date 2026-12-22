"""Shared fixtures: the simulated scenarios from ``cell_mining.simulate``."""

from __future__ import annotations

import polars as pl
import pytest

from cell_mining import simulate


@pytest.fixture(scope="session")
def scenarios() -> dict[str, simulate.Scenario]:
    return simulate.by_name()


@pytest.fixture(scope="session")
def correlation_matrix() -> tuple[pl.DataFrame, pl.DataFrame]:
    return simulate.to_matrix(simulate.correlation_scenarios())


@pytest.fixture(scope="session")
def gap_matrix() -> tuple[pl.DataFrame, pl.DataFrame]:
    return simulate.to_matrix(simulate.gap_scenarios())
