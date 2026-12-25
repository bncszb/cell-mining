"""Helpers for wide matrices: a ``feature`` column plus one column per cell line.

Pure frame operations, no I/O. :mod:`cell_mining.ingest` reads matrices in,
:func:`cell_mining.db.matrix` reads them back out.
"""

from __future__ import annotations

import numpy as np
import polars as pl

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
