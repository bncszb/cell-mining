"""Find the widest gap in a single feature's values across the cell lines.

``gap_frac`` is the widest interior gap divided by the feature's range, which
makes features comparable without assuming anything about their distributions.
See notebooks/nci60_feature_gaps.py for why the range is the right denominator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import get_type_hints

import numpy as np
import polars as pl

from cell_mining import matrices


@dataclass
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


@dataclass
class MaskRow:
    """One feature's split, as bitmasks over the cell lines; schema for :func:`split_masks`."""

    feature: str
    low: str
    valid: str


GAP_SCHEMA = get_type_hints(GapRow)
MASK_SCHEMA = get_type_hints(MaskRow)

#: Cell lines per mask. 64 bits is one integer in Python, JavaScript and SQL alike.
MASK_BITS = 64


def expected_gap_frac(n: int, min_group: int = 5) -> float:
    """Rough yardstick: ``H(n - 1) / n``, the gap_frac of uniformly spread values.

    Harmonic because gap_frac is the widest of the n - 1 spacings, not the mean
    ``1 / (n - 1)``. For reading the measure, not for significance.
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
    labels, x = matrices.to_numpy(matrix)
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


def _to_hex(bits: np.ndarray) -> list[str]:
    """Pack a boolean (features x cell lines) array into one hex word per row.

    Bit ``i`` of a word is cell line ``i``, so ``int(word) >> i & 1`` in Python
    and ``word >> BigInt(i) & 1n`` in JavaScript both read the same line.
    """
    rows, lines = bits.shape
    if lines > MASK_BITS:
        raise ValueError(f"{lines} cell lines exceeds the {MASK_BITS}-bit mask")
    padded = np.zeros((rows, MASK_BITS), dtype=np.uint8)
    padded[:, :lines] = bits
    # bitorder="little" gives byte j weight 2**(8j) and bit b within it weight 2**b.
    packed = np.packbits(padded, axis=1, bitorder="little").astype(np.uint64)
    weights = np.array([1 << (8 * j) for j in range(MASK_BITS // 8)], dtype=np.uint64)
    return [f"{int(w):0{MASK_BITS // 4}x}" for w in (packed * weights).sum(axis=1)]


def split_masks(matrix: pl.DataFrame, gaps: pl.DataFrame) -> pl.DataFrame:
    """Which cell lines fall on each side of a feature's gap, as hex bitmasks.

    :func:`biggest_gap` reports only the *size* of each group, which is enough
    to rank features but not to compare one feature's split with another's, or
    with a group of cell lines. This adds the membership:

    - ``valid``: the lines where the feature is measured.
    - ``low``: of those, the lines below the feature's threshold. The high
      group is ``valid & ~low``, so it needs no mask of its own.

    Args:
        matrix: the wide matrix the gaps were computed from.
        gaps: rows of :func:`biggest_gap`, or any subset of them.

    Returns:
        One row per feature of ``gaps``, in that order, following :class:`MaskRow`.
    """
    labels, x = matrices.to_numpy(matrix)
    where = {label: i for i, label in enumerate(labels)}
    features = gaps.get_column("feature").to_list()
    try:
        rows = [where[f] for f in features]
    except KeyError as exc:
        raise KeyError(f"{exc.args[0]!r} is in gaps but not in the matrix") from exc

    values = x[rows]
    valid = np.isfinite(values)
    # Equivalently `values < threshold`, but NaN comparisons are false either way.
    low = valid & (values < gaps.get_column("threshold").to_numpy()[:, None])
    return pl.DataFrame(
        {"feature": features, "low": _to_hex(low), "valid": _to_hex(valid)},
        schema=MASK_SCHEMA,
    )
