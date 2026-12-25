"""Deprecated: the readers, keyed by package name instead of by dataset.

They moved to :mod:`cell_mining.ingest`, which takes a
:class:`~cell_mining.datasets.Dataset`, and the frame helpers to
:mod:`cell_mining.matrices`. Use those; this module goes away once
``feature_matrix`` reads from the store.
"""

from __future__ import annotations

import polars as pl

from cell_mining import datasets, ingest


def packages() -> list[str]:
    """Exported data packages."""
    return datasets.available()


def mol_types(package: str) -> list[str]:
    """Molecular data types in a package (e.g. 'exp', 'mut', 'cop')."""
    return list(datasets.load(package).mol_types)


def samples(package: str) -> pl.DataFrame:
    """Cell line metadata, one row per cell line."""
    return ingest.read_samples(datasets.load(package))


def mol(package: str, type: str) -> pl.DataFrame:
    """Molecular matrix: ``feature`` column plus one Float64 column per cell line."""
    return ingest.read_matrix(datasets.load(package), type)


def mol_annot(package: str, type: str) -> pl.DataFrame:
    """Feature annotation for a molecular data type."""
    return ingest.read_annot(datasets.load(package), type)


def drug_activity(package: str, repeats: bool = False) -> pl.DataFrame:
    """Drug activity matrix: ``feature`` column (NSC ids) plus Float64 cell lines."""
    return ingest.read_matrix(datasets.load(package), "repeat_act" if repeats else "act")


def drug_annot(package: str, repeats: bool = False) -> pl.DataFrame:
    """Drug annotation (ID, NAME, MOA, CLINICAL.STATUS)."""
    return ingest.read_annot(datasets.load(package), "repeat_act" if repeats else "act")


def coordinates(package: str, type: str) -> pl.DataFrame:
    """Genomic position per feature; see :func:`cell_mining.ingest.coordinates`."""
    return ingest.coordinates(datasets.load(package), type)
