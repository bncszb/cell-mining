"""Ingest reads a written-out export into the store and back without loss.

The export here is built in ``tmp_path``; nothing reads the real ``data/``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from cell_mining import datasets, db, ingest

#: Names carrying the characters that broke an unquoted INSERT: ':' and '-'.
LINES = ["BR:MCF7", "ME:SK-MEL-2", "SA:A-673", "LE:HL-60(TB)"]


@pytest.fixture
def fake(
    export: Path,
    write_manifest: Callable[..., Path],
    write_csv: Callable[[Path, pl.DataFrame], None],
) -> Path:
    """A complete two-type export: one molecular matrix and one drug matrix."""
    d = write_manifest(export, "fake", len(LINES), ["exp"], ["act"])
    write_csv(
        d / "samples.csv.gz",
        pl.DataFrame({"Name": LINES, "OncoTree1": ["Breast", "Skin", "Soft Tissue", "Blood"]}),
    )
    write_csv(
        d / "mol" / "exp.csv.gz",
        pl.DataFrame({"feature": ["TP53", "SLFN11"], **{c: [float(i), None] for i, c in enumerate(LINES)}}),
    )
    write_csv(
        d / "drug" / "act.csv.gz",
        pl.DataFrame({"feature": ["756455"], **{c: [float(i)] for i, c in enumerate(LINES)}}),
    )
    return export


def test_matrices_round_trip_exactly(fake: Path) -> None:
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    assert ingest.matrices(d, eng) == {"exp": 2, "act": 1}
    for type in d.types:
        assert db.matrix(d, type, eng).equals(ingest.read_matrix(d, type))


def test_nulls_survive_the_round_trip(fake: Path) -> None:
    """A null is an unmeasured line, not a zero."""
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.matrices(d, eng, types=["exp"])
    back = db.matrix(d, "exp", eng)
    assert back.filter(pl.col("feature") == "SLFN11").select(LINES).row(0) == (None,) * len(LINES)


def test_cell_line_names_with_punctuation_survive(fake: Path) -> None:
    """':' and '-' are column names here, so every identifier needs quoting."""
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.matrices(d, eng, types=["exp"])
    assert db.matrix(d, "exp", eng).columns == ["feature", *LINES]


def test_reloading_matrices_replaces_rather_than_appends(fake: Path) -> None:
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.matrices(d, eng, types=["exp"])
    ingest.matrices(d, eng, types=["exp"])
    assert db.matrix(d, "exp", eng).height == 2


def test_cell_lines_load_with_their_tissue(fake: Path) -> None:
    eng = db.create(where="sqlite://")
    assert ingest.cell_lines(datasets.load("fake"), eng) == len(LINES)
    with db.session(eng) as s:
        rows = s.query(db.CellLine).order_by(db.CellLine.name).all()
        assert [r.name for r in rows] == sorted(LINES)
        assert {r.package for r in rows} == {"fake"}


def test_each_dataset_gets_its_own_matrix_table(
    fake: Path,
    write_manifest: Callable[..., Path],
    write_csv: Callable[[Path, pl.DataFrame], None],
) -> None:
    """Two datasets' matrices must not land in one table."""
    other = write_manifest(fake, "other", len(LINES), ["exp"], ["act"])
    write_csv(other / "mol" / "exp.csv.gz", pl.DataFrame({"feature": ["TP53"], **{c: [1.0] for c in LINES}}))
    a, b = datasets.load("fake"), datasets.load("other")
    assert db.matrix_name(a, "exp") != db.matrix_name(b, "exp")

    eng = db.create(where="sqlite://")
    ingest.matrices(a, eng, types=["exp"])
    ingest.matrices(b, eng, types=["exp"])
    assert db.matrix(a, "exp", eng).height == 2
    assert db.matrix(b, "exp", eng).height == 1


def test_matrix_rejects_a_type_the_dataset_lacks(fake: Path) -> None:
    with pytest.raises(KeyError, match="no 'cop'"):
        db.matrix(datasets.load("fake"), "cop", db.create(where="sqlite://"))
