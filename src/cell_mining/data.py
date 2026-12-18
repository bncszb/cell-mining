"""Load CellMiner / CellMinerCDB data exported by scripts/export_cellminer.R.

Example:
    from cell_mining import data
    data.packages()                       # ['rcellminerData', ...]
    data.mol_types("rcellminerData")      # ['exp', 'xai', 'mut', 'cop', ...]
    exp = data.mol("rcellminerData", "exp")      # genes x cell lines
    act = data.drug_activity("rcellminerData")   # drugs (NSC) x cell lines
    samples = data.samples("rcellminerData")
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

DATA_DIR = Path(
    os.environ.get("CELLMINER_DATA", Path(__file__).resolve().parents[2] / "data")
)


def _pkg_dir(package: str) -> Path:
    d = DATA_DIR / package
    if not d.is_dir():
        raise FileNotFoundError(
            f"No export for {package!r} in {DATA_DIR}. Run: "
            f"Rscript scripts/export_cellminer.R data {package}"
        )
    return d


def _read(path: Path) -> pd.DataFrame:
    # Feature IDs (e.g. drug NSC numbers) must stay strings, not become ints.
    return pd.read_csv(path, index_col="feature", dtype={"feature": str})


def _matrix(path: Path) -> pd.DataFrame:
    return _read(path)


def packages() -> list[str]:
    """Exported data packages."""
    return sorted(p.parent.name for p in DATA_DIR.glob("*/manifest.json"))


def manifest(package: str) -> dict:
    return json.loads((_pkg_dir(package) / "manifest.json").read_text())


def mol_types(package: str) -> list[str]:
    """Molecular data types in a package (e.g. 'exp', 'mut', 'cop')."""
    return list(manifest(package)["mol"])


def samples(package: str) -> pd.DataFrame:
    """Cell line metadata (one row per cell line)."""
    return pd.read_csv(_pkg_dir(package) / "samples.csv.gz")


def mol(package: str, type: str) -> pd.DataFrame:
    """Molecular matrix: rows are features (genes), columns are cell lines."""
    return _matrix(_pkg_dir(package) / "mol" / f"{type}.csv.gz")


def mol_annot(package: str, type: str) -> pd.DataFrame:
    return _read(_pkg_dir(package) / "mol" / f"{type}_annot.csv.gz")


def drug_activity(package: str, repeats: bool = False) -> pd.DataFrame:
    """Drug activity matrix: rows are drugs, columns are cell lines."""
    name = "repeat_act" if repeats else "act"
    return _matrix(_pkg_dir(package) / "drug" / f"{name}.csv.gz")


def drug_annot(package: str, repeats: bool = False) -> pd.DataFrame:
    name = "repeat_act" if repeats else "act"
    return _read(_pkg_dir(package) / "drug" / f"{name}_annot.csv.gz")
