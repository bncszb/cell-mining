"""Widest-gap detection on single features."""

from __future__ import annotations

import numpy as np
import pytest

from cell_mining import distribution, simulate


@pytest.fixture(scope="module")
def gaps(gap_matrix) -> dict[str, dict]:
    matrix, info = gap_matrix
    out = distribution.biggest_gap(matrix, info, min_group=5, min_valid=20)
    return {row["feature"].removeprefix("sim:"): row for row in out.iter_rows(named=True)}


def test_two_clusters(gaps):
    g = gaps["gap_two_clusters"]
    assert (g["n_low"], g["n_high"]) == (20, 40)
    assert 4.5 < g["threshold"] < 7.5
    assert g["gap_frac"] > 0.4
    assert g["eta2"] > 0.95


def test_silenced_minority(gaps):
    g = gaps["gap_silenced"]
    assert (g["n_low"], g["n_high"]) == (6, 54)
    assert g["gap_frac"] > 0.4


def test_no_structure_scores_low(gaps):
    yardstick = distribution.expected_gap_frac(simulate.N, 5)
    assert gaps["gap_none"]["gap_frac"] < 2 * yardstick


def test_edge_outlier_is_not_a_split(gaps):
    g = gaps["gap_edge_outlier"]
    assert min(g["n_low"], g["n_high"]) >= 5
    assert g["gap_frac"] < distribution.expected_gap_frac(simulate.N, 5)


def test_signal_ranks_above_noise(gap_matrix):
    matrix, info = gap_matrix
    order = distribution.biggest_gap(matrix, info).get_column("feature").to_list()
    assert set(order[:2]) == {"sim:gap_two_clusters", "sim:gap_silenced"}


def test_matches_brute_force_with_missing_values():
    rng = np.random.default_rng(1)
    x = rng.lognormal(0, 1, (30, simulate.N))
    x[rng.random(x.shape) < 0.15] = np.nan
    matrix, info = simulate.from_array([f"f{i}" for i in range(len(x))], x)
    got = {r["feature"]: r for r in distribution.biggest_gap(matrix, info, min_group=5).iter_rows(named=True)}

    for i in range(len(x)):
        row = x[i]
        v = np.sort(row[np.isfinite(row)])
        d = np.diff(v)[4 : len(v) - 5]  # splits leaving >= 5 lines on each side
        k = int(d.argmax())
        g = got[f"f{i}"]
        assert g["gap"] == pytest.approx(d[k])
        assert g["n_low"] == k + 5
        assert g["gap_frac"] == pytest.approx(d[k] / (v[-1] - v[0]))
