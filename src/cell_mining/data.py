"""Load CellMiner / CellMinerCDB data exported by scripts/export_cellminer.R.

Matrices are wide, as stored on disk: a ``feature`` column plus one column per
cell line. :func:`to_long` reshapes; :func:`to_numpy` splits into labels and a
numeric array.

Example:
    exp = data.mol("rcellminerData", "exp")
    act = data.drug_activity("rcellminerData")
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from cell_mining.config import settings

#: Name of the column holding feature ids in every matrix and annotation table.
FEATURE = "feature"


def _pkg_dir(package: str) -> Path:
    d = settings.data_dir / package
    if not d.is_dir():
        raise FileNotFoundError(
            f"No export for {package!r} in {settings.data_dir}. Run: Rscript scripts/export_cellminer.R data {package}"
        )
    return d


def _read(path: Path) -> pl.DataFrame:
    # Feature ids must stay strings: NSC drug ids would be inferred as integers.
    # infer_schema_length=None reads every row before deciding a dtype, which
    # these annotation tables need: 'Chromosome' in cop_annot runs 1, 2, 3 ...
    # for ~940 KB and then hits 'X', so inference from the first rows picks
    # Int64 and the read fails. They are a few MB at most, so scanning is cheap.
    return pl.read_csv(path, schema_overrides={FEATURE: pl.String}, infer_schema_length=None)


def _read_matrix(path: Path) -> pl.DataFrame:
    """Read a matrix, declaring every cell line column as Float64.

    Declared, not inferred: inference reads only the first rows, so a column of
    early whole numbers becomes Int64 and then fails on a later decimal, and an
    all-empty column (e.g. ME:MDA-N in 'swa', 'sur') comes back as String.
    """
    header = pl.read_csv(path, n_rows=0).columns
    schema = {c: (pl.String if c == FEATURE else pl.Float64) for c in header}
    return pl.read_csv(path, schema=schema)


def packages() -> list[str]:
    """Exported data packages."""
    return sorted(p.parent.name for p in settings.data_dir.glob("*/manifest.json"))


def manifest(package: str) -> dict:
    """What the R export wrote for this package."""
    return json.loads((_pkg_dir(package) / "manifest.json").read_text())


def mol_types(package: str) -> list[str]:
    """Molecular data types in a package (e.g. 'exp', 'mut', 'cop')."""
    return list(manifest(package)["mol"])


def samples(package: str) -> pl.DataFrame:
    """Cell line metadata, one row per cell line."""
    return pl.read_csv(_pkg_dir(package) / "samples.csv.gz")


def mol(package: str, type: str) -> pl.DataFrame:
    """Molecular matrix: ``feature`` column plus one Float64 column per cell line."""
    return _read_matrix(_pkg_dir(package) / "mol" / f"{type}.csv.gz")


def mol_annot(package: str, type: str) -> pl.DataFrame:
    """Feature annotation for a molecular data type."""
    return _read(_pkg_dir(package) / "mol" / f"{type}_annot.csv.gz")


def drug_activity(package: str, repeats: bool = False) -> pl.DataFrame:
    """Drug activity matrix: ``feature`` column (NSC ids) plus Float64 cell lines."""
    name = "repeat_act" if repeats else "act"
    return _read_matrix(_pkg_dir(package) / "drug" / f"{name}.csv.gz")


def drug_annot(package: str, repeats: bool = False) -> pl.DataFrame:
    """Drug annotation (ID, NAME, MOA, CLINICAL.STATUS)."""
    name = "repeat_act" if repeats else "act"
    return _read(_pkg_dir(package) / "drug" / f"{name}_annot.csv.gz")


def cell_lines(df: pl.DataFrame) -> list[str]:
    """Cell line columns of a wide matrix, i.e. everything but ``feature``."""
    return [c for c in df.columns if c != FEATURE]


def feature_values(df: pl.DataFrame, feature: str) -> np.ndarray:
    """One feature's values across the cell lines, as a float array with NaNs."""
    row = df.filter(pl.col(FEATURE) == feature)
    if row.height == 0:
        raise KeyError(f"{feature!r} not in matrix")
    return row.drop(FEATURE).to_numpy()[0].astype(np.float64)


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


def to_numpy(df: pl.DataFrame) -> tuple[list[str], np.ndarray]:
    """Split into (labels, values); values is (n_features, n_cell_lines)."""
    labels = df.get_column(FEATURE).to_list()
    values = df.drop(FEATURE).to_numpy().astype(np.float64)
    return labels, values
