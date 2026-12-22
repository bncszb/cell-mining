"""The synthetic-lethality scenarios have the shape a detector must find.

There is no detector yet, so these pin down the fixtures plus two facts the
detector must respect:

- On ranks, the empty region is a *square* low/low corner. A hyperbola
  ``u * v <= t`` on ranks does not see it: the lines where only one gene is lost
  sit along the axes, inside the hyperbola, and fill it back up.
- A strong negative correlation also empties the low/low corner, but it empties
  high/high too, so it needs the opposite corner as a control.
"""

from __future__ import annotations

import numpy as np
import pytest

from cell_mining import simulate

Q = 0.25  # corner size, in rank units


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks scaled into (0, 1)."""
    return (np.argsort(np.argsort(x)) + 0.5) / len(x)


def corner(values: np.ndarray, q: float = Q, *, high: bool = False) -> int:
    """Lines with both features in their lowest (or highest) ``q`` fraction."""
    u, v = ranks(values[0]), ranks(values[1])
    if high:
        u, v = 1 - u, 1 - v
    return int(((u < q) & (v < q)).sum())


def under_rank_hyperbola(values: np.ndarray, t: float = 0.05) -> tuple[int, float]:
    """(observed, expected under independence) lines with u * v <= t."""
    u, v = ranks(values[0]), ranks(values[1])
    return int((u * v <= t).sum()), len(u) * t * (1 - np.log(t))


EXPECTED_CORNER = simulate.N * Q**2  # 3.75 under independence


@pytest.mark.parametrize("name", ["sl_hard", "sl_soft"])
def test_no_line_has_both_genes_lost(scenarios, name):
    a, b = scenarios[name].values
    assert not ((a < simulate.LOST_MAX) & (b < simulate.LOST_MAX)).any()


def test_soft_edge_is_a_hyperbola(scenarios):
    """Soft lethality removes lines under a * b = c, including one-gene partial losses."""
    soft = np.prod(scenarios["sl_soft"].values, axis=0)
    none = np.prod(scenarios["sl_none"].values, axis=0)
    c = simulate.LETHAL_PRODUCT
    assert (soft < c / 2).sum() == 0
    assert (none < c / 2).sum() >= 10


def test_control_has_lost_pairs(scenarios):
    a, b = scenarios["sl_none"].values
    assert ((a < simulate.LOST_MAX) & (b < simulate.LOST_MAX)).sum() >= 5


@pytest.mark.parametrize("name", ["sl_hard", "sl_soft"])
def test_rank_corner_is_depleted(scenarios, name):
    assert corner(scenarios[name].values) <= 0.6 * EXPECTED_CORNER
    assert corner(scenarios["sl_none"].values) >= 0.9 * EXPECTED_CORNER


@pytest.mark.parametrize("name", ["sl_hard", "sl_soft"])
def test_rank_hyperbola_misses_lethality(scenarios, name):
    observed, expected = under_rank_hyperbola(scenarios[name].values)
    assert observed > 0.75 * expected


def test_anticorrelation_empties_both_corners(scenarios):
    anti = scenarios["sl_anticorrelated"].values
    assert corner(anti) == 0
    assert corner(anti, high=True) == 0
    for name in ("sl_hard", "sl_soft"):
        assert corner(scenarios[name].values, high=True) >= 0.5 * EXPECTED_CORNER


@pytest.mark.parametrize("name", ["sl_hard", "sl_soft"])
def test_pearson_is_weak_on_lethality(scenarios, name):
    assert abs(np.corrcoef(scenarios[name].values)[0, 1]) < 0.4
