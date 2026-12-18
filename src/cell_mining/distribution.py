"""Find the widest gap in a single feature's values across the cell lines.

``gap_frac`` is the widest interior gap divided by the feature's range, which
makes features comparable without assuming anything about their distributions.
See notebooks/nci60_feature_gaps.py for why the range is the right denominator.
"""

from __future__ import annotations

import dataclasses
from typing import get_type_hints

import numpy as np
import polars as pl

from cell_mining import data


@dataclasses.dataclass
class GapRow:
    """One feature's widest gap; also the result table's schema."""

    feature: str
    type: str
    id: str
    name: str
    n_valid: int
    n_unique: int
    n_low: int
    n_high: int
    threshold: float
    gap: float
    gap_frac: float
    span: float
    eta2: float


GAP_SCHEMA = get_type_hints(GapRow)


def expected_gap_frac(n: int, min_group: int = 5) -> float:
    """Rough yardstick: ``H(n) / n``, the gap_frac of uniformly spread values.

    For reading the measure, not for significance.
    """
    if n < 2 * min_group:
        return float("nan")
    return float(sum(1.0 / i for i in range(1, n)) / n)


def biggest_gap(
    matrix: pl.DataFrame,
    info: pl.DataFrame,
    *,
    min_group: int = 5,
    min_valid: int = 20,
) -> pl.DataFrame:
    """Rank features by the widest gap in their values, relative to their range.

    Args:
        matrix: wide feature matrix, as from ``correlation.feature_matrix``.
        info: the matching info table (feature, type, id, name).
        min_group: smallest group either side of the gap, so an edge outlier
            is not reported as a split.
        min_valid: skip features measured in fewer than this many cell lines.

    Returns:
        One row per scored feature, following :class:`GapRow`, sorted by
        ``gap_frac`` descending.
    """
    labels, x = data.to_numpy(matrix)
    n = x.shape[1]
    m = np.isfinite(x).sum(axis=1).astype(np.int64)

    xs = np.sort(x, axis=1)  # NaNs sort to the end
    rows = np.arange(len(x))
    last = np.minimum(m - 1, n - 1)
    lo_val = xs[rows, 0]
    hi_val = xs[rows, last]
    span = hi_val - lo_val

    # Gap after k = j + 1 values: low = xs[:, :j+1], high = xs[:, j+1:m].
    j = np.arange(n - 1)
    k = j + 1
    gaps = np.where(np.isfinite(xs[:, 1:]) & np.isfinite(xs[:, :-1]), xs[:, 1:] - xs[:, :-1], -np.inf)
    allowed = (
        (k[None, :] >= min_group)
        & (m[:, None] - k[None, :] >= min_group)
        & (m[:, None] >= min_valid)
        & (span[:, None] > 0)
    )
    gaps = np.where(allowed, gaps, -np.inf)

    best = gaps.argmax(axis=1)
    # Gap of 0: every allowed split falls between equal values, so no gap exists.
    scored = gaps[rows, best] > 0

    k_best = best + 1
    below = xs[rows, best]
    above = xs[rows, best + 1]
    gap = above - below
    with np.errstate(invalid="ignore", divide="ignore"):
        gap_frac = gap / span

    # Distinct values: count strict increases in the sorted finite entries.
    within = j[None, :] + 1 < m[:, None]
    steps = np.where(within & np.isfinite(xs[:, 1:]), xs[:, 1:] > xs[:, :-1], False)
    n_unique = np.where(m > 0, 1 + steps.sum(axis=1), 0).astype(np.int64)

    filled = np.where(np.isfinite(xs), xs, 0.0)
    cum = np.cumsum(filled, axis=1)
    total = cum[rows, last]
    total2 = np.cumsum(filled**2, axis=1)[rows, last]
    low_sum = cum[rows, best]
    with np.errstate(invalid="ignore", divide="ignore"):
        tss = total2 - total**2 / m
        diff = (total - low_sum) / (m - k_best) - low_sum / k_best
        eta2 = k_best * (m - k_best) / m * diff**2 / tss

    out = pl.DataFrame(
        {
            "feature": labels,
            "type": info.get_column("type").to_list(),
            "id": info.get_column("id").to_list(),
            "name": info.get_column("name").to_list(),
            "n_valid": m.tolist(),
            "n_unique": n_unique.tolist(),
            "n_low": k_best.astype(np.int64).tolist(),
            "n_high": (m - k_best).tolist(),
            "threshold": ((below + above) / 2).tolist(),
            "gap": gap.tolist(),
            "gap_frac": gap_frac.tolist(),
            "span": span.tolist(),
            "eta2": eta2.tolist(),
        },
        schema=GAP_SCHEMA,
    )
    return out.filter(pl.Series(scored)).sort("gap_frac", descending=True)
