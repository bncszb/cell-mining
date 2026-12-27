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
    write_csv(
        d / "drug" / "act_annot.csv.gz",
        pl.DataFrame({"feature": ["756455"], "NSC": ["756455"], "NAME": ["sb-476429-a"]}),
    )
    write_csv(
        d / "mol" / "exp_annot.csv.gz",
        pl.DataFrame({"feature": ["TP53", "SLFN11"], "Chromosome": ["17", "17"], "Start": [7668402, 33678000]}),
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


def test_two_datasets_share_a_key_without_colliding(
    fake: Path,
    write_manifest: Callable[..., Path],
    write_csv: Callable[[Path, pl.DataFrame], None],
) -> None:
    """``exp:TP53`` is a different feature in each panel, and so is ``BR:MCF7``."""
    other = write_manifest(fake, "other", len(LINES), ["exp"], [])
    write_csv(other / "mol" / "exp.csv.gz", pl.DataFrame({"feature": ["TP53"], **{c: [1.0] for c in LINES}}))
    write_csv(other / "mol" / "exp_annot.csv.gz", pl.DataFrame({"feature": ["TP53"], "Chromosome": ["17"]}))
    write_csv(other / "samples.csv.gz", pl.DataFrame({"Name": LINES, "OncoTree1": ["Other"] * len(LINES)}))
    a, b = datasets.load("fake"), datasets.load("other")

    eng = db.create(where="sqlite://")
    ingest.ensure(a, eng, types=["exp"])
    ingest.ensure(b, eng, types=["exp"])

    ids_a = db.feature_ids(a, eng)
    ids_b = db.feature_ids(b, eng)
    assert sorted(ids_a.get_column("key")) == ["exp:SLFN11", "exp:TP53"]
    assert ids_b.get_column("key").to_list() == ["exp:TP53"]
    assert set(ids_a.get_column("id")).isdisjoint(ids_b.get_column("id"))

    with db.session(eng) as s:
        assert s.query(db.CellLine).filter_by(name="BR:MCF7").count() == 2


def test_matrix_rejects_a_type_the_dataset_lacks(fake: Path) -> None:
    with pytest.raises(KeyError, match="no 'cop'"):
        db.matrix(datasets.load("fake"), "cop", db.create(where="sqlite://"))


def test_features_carry_drug_names_and_gene_fallbacks(fake: Path) -> None:
    """A drug gets its annotated name; a gene is its own name."""
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.matrices(d, eng)
    assert ingest.features(d, eng) == 3
    assert db.feature_names(d, eng) == {"exp:TP53": "TP53", "exp:SLFN11": "SLFN11", "act:756455": "sb-476429-a"}


def test_features_need_the_matrices_first(fake: Path) -> None:
    """Ids come from the matrix tables, so an empty store says so plainly."""
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    assert not db.has_matrix(d, "exp", eng)
    with pytest.raises(LookupError, match="run ingest.matrices or ingest.ensure first"):
        ingest.features(d, eng)


def test_features_carry_the_locus_from_the_annotation(fake: Path) -> None:
    """A later genomic-distance filter needs position without re-reading the export."""
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.ensure(d, eng)
    with db.session(eng) as s:
        tp53 = s.query(db.Feature).filter_by(key="exp:TP53").one()
        assert (tp53.chromosome, tp53.start) == ("17", 7668402)
        drug = s.query(db.Feature).filter_by(key="act:756455").one()
        assert drug.chromosome is None  # drugs have no locus


def test_ensure_is_idempotent(fake: Path) -> None:
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    assert ingest.ensure(d, eng) == {"exp": 2, "act": 1}
    assert ingest.ensure(d, eng) == {}
    assert db.matrix(d, "exp", eng).height == 2


def test_ensure_loads_only_what_is_missing(fake: Path) -> None:
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.ensure(d, eng, types=["exp"])
    assert ingest.ensure(d, eng) == {"act": 1}


def test_ensure_loads_the_cell_lines_too(fake: Path) -> None:
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.ensure(d, eng, types=["exp"])
    with db.session(eng) as s:
        assert s.query(db.CellLine).count() == len(LINES)


def test_a_wholly_unmeasured_cell_line_stays_float(
    fake: Path,
    write_manifest: Callable[..., Path],
    write_csv: Callable[[Path, pl.DataFrame], None],
) -> None:
    """An all-null column reads back as Null unless the schema is declared, and
    stacking it against another type then fails. The sarcoma panel has one."""
    d = write_manifest(fake, "blank", len(LINES), ["exp", "mir"], [])
    values = {c: [1.0, 2.0] for c in LINES} | {LINES[0]: [None, None]}
    write_csv(d / "mol" / "exp.csv.gz", pl.DataFrame({"feature": ["A", "B"], **values}))
    write_csv(d / "mol" / "mir.csv.gz", pl.DataFrame({"feature": ["M"], **{c: [3.0] for c in LINES}}))

    dataset = datasets.load("blank")
    eng = db.create(where="sqlite://")
    ingest.matrices(dataset, eng)
    back = db.matrix(dataset, "exp", eng)
    assert back.schema[LINES[0]] == pl.Float64
    assert back[LINES[0]].to_list() == [None, None]
    # the failure this guards: concat across types
    assert pl.concat([back, db.matrix(dataset, "mir", eng)], how="vertical").height == 3


def test_ensure_records_the_manifest_so_the_store_stands_alone(fake: Path) -> None:
    """The store has to carry the type list and line count, or a page built
    from it would still need ``data/`` just to know what it holds."""
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.ensure(d, eng)
    assert db.dataset("fake", eng) == d


def test_ensure_records_the_manifest_even_with_nothing_to_load(fake: Path) -> None:
    """A store ingested before the dataset table existed still gets its row."""
    d = datasets.load("fake")
    eng = db.create(where="sqlite://")
    ingest.ensure(d, eng)
    with db.session(eng) as s:
        s.query(db.DatasetRow).delete()

    assert ingest.ensure(d, eng) == {}  # nothing left to load
    assert db.dataset("fake", eng) == d
