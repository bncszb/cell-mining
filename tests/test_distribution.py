"""Widest-gap detection on single features."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cell_mining import distribution, matrices, simulate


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


def bits(mask: str) -> set[int]:
    """Cell line indices set in a hex mask."""
    word = int(mask, 16)
    return {i for i in range(distribution.MASK_BITS) if word >> i & 1}


def test_split_masks_match_the_reported_groups(gap_matrix):
    matrix, info = gap_matrix
    gaps = distribution.biggest_gap(matrix, info)
    masks = distribution.split_masks(matrix, gaps)
    assert masks.get_column("feature").to_list() == gaps.get_column("feature").to_list()

    for gap, mask in zip(gaps.iter_rows(named=True), masks.iter_rows(named=True), strict=True):
        values = matrices.feature_values(matrix, gap["feature"])
        low, valid = bits(mask["low"]), bits(mask["valid"])
        assert valid == {i for i, v in enumerate(values) if np.isfinite(v)}
        assert low == {i for i, v in enumerate(values) if v < gap["threshold"]}
        assert len(low) == gap["n_low"]
        assert len(valid - low) == gap["n_high"]


def test_split_masks_mark_missing_values_invalid():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, (5, simulate.N))
    x[:, :8] = np.nan  # the same 8 lines unmeasured in every feature
    matrix, info = simulate.from_array([f"f{i}" for i in range(len(x))], x)
    gaps = distribution.biggest_gap(matrix, info, min_group=5, min_valid=20)
    for mask in distribution.split_masks(matrix, gaps).iter_rows(named=True):
        assert bits(mask["valid"]) == set(range(8, simulate.N))
        assert not bits(mask["low"]) & set(range(8))


def test_split_masks_reject_unknown_features(gap_matrix):
    matrix, info = gap_matrix
    gaps = distribution.biggest_gap(matrix, info)
    with pytest.raises(KeyError, match="not in the matrix"):
        distribution.split_masks(matrix, gaps.with_columns(feature=pl.lit("sim:nope")))


def test_masks_refuse_more_lines_than_bits():
    x = np.zeros((1, distribution.MASK_BITS + 1))
    with pytest.raises(ValueError, match="exceeds"):
        distribution._to_hex(x.astype(bool))
