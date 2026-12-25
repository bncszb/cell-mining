"""Pairwise-complete Pearson: dense matrix and the streaming ranking."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from cell_mining import correlation, matrices, simulate


def _r(r: np.ndarray, labels: list[str], a: str, b: str) -> float:
    return float(r[labels.index(a), labels.index(b)])


def test_pearson_recovers_planted_r(correlation_matrix, scenarios):
    matrix, _ = correlation_matrix
    labels = matrix.get_column(matrices.FEATURE).to_list()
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

    # Two pairs are r = 1 exactly and lead in either order; then the two 0.9s.
    top = [frozenset(p) for p in pairs.head(4).select("feature_a", "feature_b").iter_rows()]
    assert set(top[:2]) == {
        frozenset(simulate.by_name()["corr_duplicate"].features),
        frozenset(simulate.by_name()["corr_degenerate"].features),
    }
    assert set(top[2:]) == {
        frozenset(simulate.by_name()["corr_strong_pos"].features),
        frozenset(simulate.by_name()["corr_strong_neg"].features),
    }


def test_rank_pairs_keeps_strongest_when_truncated(correlation_matrix):
    """``top`` smaller than the number of pairs forces the consolidation path."""
    matrix, info = correlation_matrix
    full, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10, block=2)
    cut, _ = correlation.rank_pairs(matrix, info, top=5, min_n=10, block=2)
    assert cut.height == 5
    # The same five pairs, with the same strengths. Not the same order: +0.9 and
    # -0.9 tie on |r|, and which comes first is not part of the contract.
    assert _kept(cut) == _kept(full.head(5))
    np.testing.assert_allclose(cut.get_column("r").abs().to_numpy(), full.head(5).get_column("r").abs().to_numpy())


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


def _kept(pairs: pl.DataFrame) -> set[frozenset[str]]:
    return {frozenset(p) for p in pairs.select("feature_a", "feature_b").iter_rows()}


def test_min_abs_r_keeps_only_stronger_pairs(correlation_matrix):
    matrix, info = correlation_matrix
    pairs, hist = correlation.rank_pairs(matrix, info, top=1000, min_abs_r=0.5, min_n=10, block=3)
    assert pairs.height
    assert (pairs.get_column("r").abs() > 0.5).all()
    # The histogram still covers every pair, filtered or not.
    k = matrix.height
    assert hist.get_column("count").sum() == k * (k - 1) // 2

    planted = _kept(pairs)
    for name in ("corr_strong_pos", "corr_strong_neg", "corr_duplicate", "corr_degenerate"):
        assert frozenset(simulate.by_name()[name].features) in planted, name
    # corr_moderate is r = 0.5 exactly, and the cut is strict.
    assert frozenset(simulate.by_name()["corr_moderate"].features) not in planted


def test_drop_perfect_removes_duplicate_features(correlation_matrix):
    matrix, info = correlation_matrix
    pairs, _ = correlation.rank_pairs(matrix, info, top=1000, drop_perfect=True, min_n=10, block=3)
    assert (pairs.get_column("r").abs() < 1.0).all()
    # Everything else survives: only the two perfect pairs go.
    full, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10, block=3)
    assert _kept(full) - _kept(pairs) == {
        frozenset(simulate.by_name()["corr_duplicate"].features),
        frozenset(simulate.by_name()["corr_degenerate"].features),
    }


def test_filters_compose(correlation_matrix):
    matrix, info = correlation_matrix
    pairs, _ = correlation.rank_pairs(matrix, info, top=1000, min_abs_r=0.5, drop_perfect=True, min_n=10, block=3)
    r = pairs.get_column("r").abs()
    assert ((r > 0.5) & (r < 1.0)).all()


def test_floor_holds_when_top_is_never_reached(correlation_matrix):
    """With fewer qualifying pairs than ``top``, consolidation must not drop the floor."""
    matrix, info = correlation_matrix
    pairs, _ = correlation.rank_pairs(matrix, info, top=10_000, min_abs_r=0.8, min_n=10, block=1)
    assert (pairs.get_column("r").abs() > 0.8).all()


def test_min_abs_r_matches_an_unfiltered_run(correlation_matrix):
    matrix, info = correlation_matrix
    full, _ = correlation.rank_pairs(matrix, info, top=10_000, min_n=10)
    cut, _ = correlation.rank_pairs(matrix, info, top=10_000, min_abs_r=0.5, min_n=10)
    expected = full.filter(pl.col("r").abs() > 0.5)
    assert _kept(cut) == _kept(expected)
    np.testing.assert_allclose(cut.get_column("r").abs().to_numpy(), expected.get_column("r").abs().to_numpy())


# --- minority_at_least --------------------------------------------------------


def brute_minority(values: np.ndarray, k: int) -> np.ndarray:
    """Reference: count the measured lines that are not the commonest value."""
    out = []
    for row in values:
        seen = row[np.isfinite(row)]
        if k <= 0:
            out.append(True)
        elif len(seen) < k:
            out.append(False)
        else:
            _, counts = np.unique(seen, return_counts=True)
            out.append(len(seen) - counts.max() >= k)
    return np.array(out)


def test_minority_rejects_the_degenerate_pair(scenarios):
    """Flat but for one line: r = 1, and only this rule catches it."""
    values = scenarios["corr_degenerate"].values
    assert np.corrcoef(values)[0, 1] == 1.0
    assert not correlation.minority_at_least(values, 3).any()
    assert correlation.minority_at_least(values, 1).all()


def test_minority_keeps_real_signal(scenarios):
    for name in ("corr_strong_pos", "corr_strong_neg", "corr_moderate", "corr_none", "corr_duplicate"):
        assert correlation.minority_at_least(scenarios[name].values, 5).all(), name


def test_minority_counts_lines_not_distinct_values():
    """52 zeros plus three different values is four distinct values, three lines."""
    row = np.zeros((1, simulate.N))
    row[0, :3] = [1.0, 2.0, 3.0]
    assert len(np.unique(row)) == 4
    assert correlation.minority_at_least(row, 3)[0]
    assert not correlation.minority_at_least(row, 4)[0]


def test_minority_ignores_unmeasured_lines():
    row = np.full((1, simulate.N), np.nan)
    row[0, :10] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    assert correlation.minority_at_least(row, 3)[0]
    assert not correlation.minority_at_least(row, 4)[0]


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5, 15])
def test_minority_matches_brute_force(k):
    rng = np.random.default_rng(3)
    for _ in range(40):
        values = rng.integers(0, 3, (5, int(rng.integers(1, 14)))).astype(float)
        values[rng.random(values.shape) < 0.25] = np.nan
        np.testing.assert_array_equal(correlation.minority_at_least(values, k), brute_minority(values, k))


def test_minority_handles_fewer_lines_than_k():
    assert not correlation.minority_at_least(np.zeros((1, 2)), 5)[0]
    assert correlation.minority_at_least(np.zeros((1, 2)), 0)[0]
