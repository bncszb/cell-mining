"""Wide matrices: a ``feature`` column plus one column per cell line.

:func:`feature_matrix` stacks the stored types into the one matrix an analysis
runs on; the rest are frame helpers. :mod:`cell_mining.ingest` puts matrices in
the store, this reads them back out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import get_type_hints

import numpy as np
import polars as pl
from sqlalchemy import Engine

from cell_mining import db
from cell_mining.datasets import Dataset

#: Name of the column holding feature ids in every matrix and annotation table.
FEATURE = "feature"


def cell_lines(df: pl.DataFrame) -> list[str]:
    """Cell line columns of a wide matrix, i.e. everything but ``feature``."""
    return [c for c in df.columns if c != FEATURE]


def feature_values(df: pl.DataFrame, feature: str) -> np.ndarray:
    """One feature's values across the cell lines, as a float array with NaNs."""
    row = df.filter(pl.col(FEATURE) == feature)
    if row.height == 0:
        raise KeyError(f"{feature!r} not in matrix")
    return row.drop(FEATURE).to_numpy()[0].astype(np.float64)


def to_numpy(df: pl.DataFrame) -> tuple[list[str], np.ndarray]:
    """Split into (labels, values); values is (n_features, n_cell_lines)."""
    labels = df.get_column(FEATURE).to_list()
    values = df.drop(FEATURE).to_numpy().astype(np.float64)
    return labels, values


def to_long(
    df: pl.DataFrame,
    *,
    drop_nulls: bool = True,
    categorical: bool = False,
) -> pl.DataFrame:
    """Reshape a wide matrix to ``feature``, ``cell_line``, ``value``.

    Args:
        drop_nulls: drop unmeasured combinations, which are otherwise null rows.
        categorical: store label columns as Categorical, ~halving memory.
    """
    out = df.unpivot(index=FEATURE, variable_name="cell_line", value_name="value")
    if drop_nulls:
        out = out.drop_nulls("value")
    if categorical:
        out = out.with_columns(
            pl.col(FEATURE).cast(pl.Categorical),
            pl.col("cell_line").cast(pl.Categorical),
        )
    return out


@dataclass
class InfoRow:
    """One feature of the stacked matrix; schema for ``feature_matrix`` info."""

    feature: str
    type: str
    id: str
    name: str


#: Passing this as pl.DataFrame(schema=...) validates columns and dtypes.
INFO_SCHEMA = get_type_hints(InfoRow)


def minority_at_least(values: np.ndarray, k: int) -> np.ndarray:
    """Whether each row has at least ``k`` values differing from its commonest one.

    A feature that is one value in all but a line or two carries almost no
    information, yet correlates perfectly with any other feature that happens to
    break at the same line: ``xsq:OR4C11`` is zero in 59 of 60 cell lines, and
    its r against a two-valued drug column is exactly 1. Counting *distinct*
    values does not catch this — 52 zeros plus three different values is four
    distinct values and still three informative lines — so count the lines that
    sit away from the modal value instead.

    Args:
        values: (features x cell lines), NaN where not measured.
        k: how many lines must differ from the modal value.

    Returns:
        A boolean per row. Rows measured in fewer than ``k`` lines are False.
    """
    rows, lines = values.shape
    n = np.isfinite(values).sum(axis=1)
    if k <= 0:
        return np.ones(rows, dtype=bool)

    # Sorted ascending, NaN last, so the n measured values occupy [0, n).
    xs = np.sort(values, axis=1)
    # The modal value is a run of equal values in xs. Rejecting a row means
    # finding a run of length >= n - k + 1, and a run that long must cover one
    # of the k windows starting at j = 0 .. k-1 -- so k comparisons settle it,
    # whatever n is, rather than a tally per distinct value.
    index = np.arange(rows)
    big_run = np.zeros(rows, dtype=bool)
    enough = n >= k
    for j in range(min(k, lines)):
        far = j + n - k  # the other end of a run of length n - k + 1
        ok = enough & (far < lines) & (far >= j)
        hit = np.zeros(rows, dtype=bool)
        hit[ok] = xs[index[ok], j] == xs[index[ok], far[ok]]
        big_run |= hit
    return enough & ~big_run


def feature_matrix(
    dataset: Dataset,
    types: list[str] | None = None,
    *,
    eng: Engine | None = None,
    min_valid: int = 50,
    top_var: int | None = None,
    min_mutated: int = 3,
    min_minority: int = 3,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stack stored data types into one wide features x cell lines matrix.

    Args:
        dataset: whose matrices to read; :mod:`cell_mining.ingest` loads them.
        types: which types to stack; None for every type the dataset has.
        min_valid: keep features measured in at least this many cell lines.
        top_var: keep only the N most variable features per type; None keeps all.
        min_mutated: for binary types, require this many non-zero cell lines.
        min_minority: require this many cell lines to differ from the feature's
            modal value, for every type. The same rule as ``min_mutated``, which
            is why "mut" is unaffected by it, generalised to the types that
            needed it too: it drops 571 "xsq" and 606 "act" features and nothing
            else. See :func:`minority_at_least`.

    Returns:
        (matrix, info): matrix has a ``feature`` column ("type:id") plus one
        column per cell line; info follows :class:`InfoRow`.
    """
    eng = eng or db.create()
    names = db.feature_names(dataset, eng)
    mats, infos = [], []
    for t in types or dataset.types:
        df = db.matrix(dataset, t, eng)

        values = df.select(cell_lines(df)).to_numpy()
        finite = np.isfinite(values)
        keep = finite.sum(axis=1) >= min_valid
        if dataset.is_binary(t):
            keep &= (np.where(finite, values, 0.0) > 0).sum(axis=1) >= min_mutated

        measured = np.where(finite, values, np.nan)
        keep &= minority_at_least(measured, min_minority)

        var = np.nanvar(measured, axis=1)
        keep &= np.isfinite(var) & (var > 0)
        if top_var is not None and keep.sum() > top_var:
            best = np.where(keep, var, -np.inf).argsort()[::-1][:top_var]
            keep = np.zeros_like(keep)
            keep[best] = True

        sub = df.filter(keep)
        ids = sub.get_column(FEATURE).to_list()
        mats.append(sub.with_columns((pl.lit(f"{t}:") + pl.col(FEATURE)).alias(FEATURE)))
        infos.append(
            pl.DataFrame(
                {
                    "feature": [f"{t}:{i}" for i in ids],
                    "type": [t] * len(ids),
                    "id": ids,
                    "name": [names.get(f"{t}:{i}") or i for i in ids],
                },
                schema=INFO_SCHEMA,
            )
        )

    return pl.concat(mats), pl.concat(infos)
