"""Pairwise-complete Pearson: dense matrix and the streaming ranking."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from cell_mining import correlation, data, simulate


def _r(r: np.ndarray, labels: list[str], a: str, b: str) -> float:
    return float(r[labels.index(a), labels.index(b)])


def test_pearson_recovers_planted_r(correlation_matrix, scenarios):
    matrix, _ = correlation_matrix
    labels = matrix.get_column(data.FEATURE).to_list()
    r, n = correlation.pearson(matrix, min_n=10)
    assert np.allclose(r, r.T, equal_nan=True)
    assert (n == simulate.N).all()
    for s in simulate.correlation_scenarios():
        a, b = s.features
        assert _r(r, labels, a, b) == pytest.approx(np.corrcoef(s.values)[0, 1], abs=1e-5), s.name


def test_pearson_is_pairwise_complete():
    """With missing values, each pair uses only the lines both features are measured in."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, simulate.N))
    x[x > 1.2] = np.nan  # ~12% missing, differently per feature
    matrix, _ = simulate.from_array([f"f{i}" for i in range(4)], x)
    r, n = correlation.pearson(matrix, min_n=10)
    for i in range(4):
        for j in range(i + 1, 4):
            both = np.isfinite(x[i]) & np.isfinite(x[j])
            assert n[i, j] == both.sum()
            assert r[i, j] == pytest.approx(stats.pearsonr(x[i, both], x[j, both]).statistic, abs=1e-5)


def test_min_n_masks_sparse_pairs(correlation_matrix):
    matrix, _ = correlation_matrix
    r, _ = correlation.pearson(matrix, min_n=simulate.N + 1)
    off = ~np.eye(len(r), dtype=bool)
    assert np.isnan(r[off]).all()


def test_rank_pairs_orders_by_abs_r(correlation_matrix):
    matrix, info = correlation_matrix
    pairs, hist = correlation.rank_pairs(matrix, info, top=100, min_n=10, block=3)
    k = matrix.height
    assert pairs.height == k * (k - 1) // 2
    assert hist.get_column("count").sum() == pairs.height
    absr = pairs.get_column("r").abs().to_numpy()
    assert (np.diff(absr) <= 1e-12).all()

    top_two = {frozenset(p) for p in pairs.head(2).select("feature_a", "feature_b").iter_rows()}
    assert top_two == {
        frozenset(simulate.by_name()["corr_strong_pos"].features),
        frozenset(simulate.by_name()["corr_strong_neg"].features),
    }


def test_rank_pairs_keeps_strongest_when_truncated(correlation_matrix):
    """``top`` smaller than the number of pairs forces the consolidation path."""
    matrix, info = correlation_matrix
    full, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10, block=2)
    cut, _ = correlation.rank_pairs(matrix, info, top=5, min_n=10, block=2)
    assert cut.height == 5
    np.testing.assert_allclose(cut.get_column("r").to_numpy(), full.head(5).get_column("r").to_numpy())


def test_rank_pairs_p_values(correlation_matrix, scenarios):
    matrix, info = correlation_matrix
    pairs, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10)
    a, b = scenarios["corr_moderate"].features
    row = pairs.filter(
        ((pl.col("feature_a") == a) & (pl.col("feature_b") == b))
        | ((pl.col("feature_a") == b) & (pl.col("feature_b") == a))
    )
    expected = stats.pearsonr(*scenarios["corr_moderate"].values).pvalue
    assert row.get_column("p").item() == pytest.approx(expected, rel=1e-4)
