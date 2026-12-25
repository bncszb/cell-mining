"""The scenarios carry the signal they claim, and stack into the shared matrix layout."""

from __future__ import annotations

import numpy as np
import pytest

from cell_mining import matrices, simulate


def test_every_scenario_has_n_cell_lines():
    for s in simulate.catalog():
        assert s.values.shape[1] == simulate.N, s.name
        assert np.isfinite(s.values).all(), s.name
        assert len(s.values) == (1 if s.kind == "gap" else 2), s.name


def test_scenarios_are_deterministic():
    first, second = simulate.catalog(), simulate.catalog()
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.values, b.values)


def test_names_are_unique():
    names = [s.name for s in simulate.catalog()]
    assert len(names) == len(set(names))


def test_to_matrix_layout():
    scenarios = simulate.catalog()
    matrix, info = simulate.to_matrix(scenarios)
    assert matrix.height == sum(len(s.values) for s in scenarios)
    assert matrices.cell_lines(matrix) == simulate.cell_line_names()
    assert info.get_column("feature").to_list() == matrix.get_column(matrices.FEATURE).to_list()
    np.testing.assert_array_equal(
        matrices.feature_values(matrix, "sim:corr_none_b"), simulate.by_name()["corr_none"].values[1]
    )


@pytest.mark.parametrize(
    ("name", "rho"),
    [("corr_strong_pos", 0.9), ("corr_strong_neg", -0.9), ("corr_moderate", 0.5), ("corr_none", 0.0)],
)
def test_exact_correlation(scenarios, name, rho):
    r = np.corrcoef(scenarios[name].values)[0, 1]
    assert r == pytest.approx(rho, abs=1e-12)


def test_outlier_drives_the_correlation(scenarios):
    v = scenarios["corr_outlier"].values
    assert np.corrcoef(v)[0, 1] > 0.6
    assert np.corrcoef(v[:, :-1])[0, 1] == pytest.approx(0.0, abs=1e-12)
