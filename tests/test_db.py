"""The SQLite store: schema, id mapping and the one-row-per-pair invariant.

Everything here runs against an in-memory database and the simulated
scenarios, so the suite still never needs the git-ignored ``data/``.
"""

from __future__ import annotations

import dataclasses

import polars as pl
import pytest
from sqlalchemy import func, inspect, select
from sqlalchemy.orm import aliased

from cell_mining import correlation, db, ingest, simulate


@pytest.fixture
def engine():
    # db.engine, not a bare create_engine: SQLite leaves foreign keys off per
    # connection, so a plain engine would test a schema with no constraints.
    eng = db.engine("sqlite://")
    db.Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def sim():
    """The simulated scenarios as a dataset, so they store like a real export."""
    return simulate.dataset()


@pytest.fixture
def loaded(engine, sim):
    """An engine whose feature table holds every simulated correlation feature."""
    matrix, info = simulate.to_matrix(simulate.correlation_scenarios())
    with db.session(engine) as s:
        s.add_all(
            db.Feature(package=sim.package, key=row["feature"], type=row["type"], gene=row["id"], name=row["name"])
            for row in info.iter_rows(named=True)
        )
    return engine, matrix, info


def test_create_makes_every_table(engine):
    assert set(inspect(engine).get_table_names()) == {"dataset", "cell_line", "feature", "correlation"}


def test_correlation_has_no_rowid(engine):
    """WITHOUT ROWID keeps the pair table a single B-tree in (a, b) order."""
    with engine.connect() as c:
        ddl = c.exec_driver_sql("SELECT sql FROM sqlite_master WHERE name = 'correlation'").scalar_one()
    assert "WITHOUT ROWID" in ddl.upper()


def test_feature_ids_roundtrip(loaded, sim):
    engine, _, info = loaded
    ids = db.feature_ids(sim, engine)
    assert sorted(ids.get_column("key").to_list()) == sorted(info.get_column("feature").to_list())
    assert ids.get_column("id").n_unique() == ids.height


def test_load_correlations_maps_keys_to_ids(loaded, sim):
    engine, matrix, info = loaded
    pairs, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10)
    assert db.load_correlations(pairs, sim, engine) == pairs.height

    with db.session(engine) as s:
        assert s.scalar(select(func.count()).select_from(db.Correlation)) == pairs.height
        a, b = simulate.by_name()["corr_strong_pos"].features
        stored = (
            s.execute(
                select(db.Correlation.r)
                .join(db.Feature, db.Correlation.feature_a_id == db.Feature.id)
                .where(db.Feature.key.in_([a, b]))
                .where(func.abs(db.Correlation.r) > 0.85)
            )
            .scalars()
            .all()
        )
    assert pytest.approx(0.9, abs=1e-6) in [abs(x) for x in stored]


def test_pair_is_stored_once_with_the_lower_id_first(loaded, sim):
    """Either input order gives the same row, so a pair cannot be stored twice."""
    engine, _, _ = loaded
    ids = db.feature_ids(sim, engine)
    a, b = simulate.by_name()["corr_moderate"].features
    forward = pl.DataFrame({"feature_a": [a], "feature_b": [b], "r": [0.5], "n": [60]})
    reversed_ = pl.DataFrame({"feature_a": [b], "feature_b": [a], "r": [0.5], "n": [60]})

    db.load_correlations(forward, sim, engine)
    db.load_correlations(reversed_, sim, engine)

    with db.session(engine) as s:
        rows = s.execute(select(db.Correlation.feature_a_id, db.Correlation.feature_b_id)).all()
    assert len(rows) == 1
    assert rows[0][0] < rows[0][1]
    assert set(rows[0]) == set(ids.filter(pl.col("key").is_in([a, b])).get_column("id").to_list())


def test_load_correlations_rejects_unknown_features(loaded, sim):
    engine, _, _ = loaded
    pairs = pl.DataFrame({"feature_a": ["sim:corr_none_a"], "feature_b": ["sim:nope"], "r": [0.9], "n": [60]})
    with pytest.raises(KeyError, match="not in the database"):
        db.load_correlations(pairs, sim, engine)
    with db.session(engine) as s:
        assert s.scalar(select(func.count()).select_from(db.Correlation)) == 0


def test_relationships_resolve_to_features(loaded, sim):
    engine, matrix, info = loaded
    pairs, _ = correlation.rank_pairs(matrix, info, top=5, min_n=10)
    db.load_correlations(pairs, sim, engine)
    with db.session(engine) as s:
        row = s.scalars(select(db.Correlation).order_by(func.abs(db.Correlation.r).desc()).limit(1)).one()
        assert row.feature_a.key.startswith("sim:")
        assert row.feature_b.key.startswith("sim:")
        assert row.feature_a.id < row.feature_b.id


def test_cell_line_names_are_unique_per_package(engine):
    """The same line is in more than one panel, and is a different row each time."""
    from sqlalchemy.exc import IntegrityError

    with db.session(engine) as s:
        s.add(db.CellLine(name="BR:MCF7", tissue="Breast", package="p"))
        s.add(db.CellLine(name="BR:MCF7", tissue="Breast", package="q"))
    with pytest.raises(IntegrityError), db.session(engine) as s:
        s.add(db.CellLine(name="BR:MCF7", tissue="Breast", package="p"))


def test_partners_reads_both_directions(loaded, sim):
    """A feature is feature_a for some pairs and feature_b for the rest."""
    engine, matrix, info = loaded
    pairs, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10)
    db.load_correlations(pairs, sim, engine)

    # A feature in the middle of the id range, so it lands on both sides: the
    # first feature loaded is feature_a for every pair it is in.
    key = "sim:corr_moderate_a"
    fid = db.feature_ids(sim, engine).filter(pl.col("key") == key).get_column("id").item()
    with db.session(engine) as s:
        as_a = s.scalar(select(func.count()).select_from(db.Correlation).where(db.Correlation.feature_a_id == fid))
        as_b = s.scalar(select(func.count()).select_from(db.Correlation).where(db.Correlation.feature_b_id == fid))
    assert as_a and as_b, "the fixture should put this feature on both sides"

    got = db.partners(sim, key, engine, limit=None)
    assert got.height == as_a + as_b
    assert got.height > max(as_a, as_b), "one direction alone would under-report"
    assert key not in got.get_column("feature").to_list()

    strengths = got.get_column("r").abs().to_list()
    assert strengths == sorted(strengths, reverse=True)
    # Its planted partner is in there at the r the scenario promises.
    planted = got.filter(pl.col("feature") == "sim:corr_moderate_b")
    assert planted.height == 1
    assert planted.get_column("r").item() == pytest.approx(0.5, abs=1e-6)


def test_partners_filters(loaded, sim):
    engine, matrix, info = loaded
    pairs, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10)
    db.load_correlations(pairs, sim, engine)
    strong = db.partners(sim, "sim:corr_moderate_a", engine, limit=None, min_abs_r=0.5)
    assert strong.height
    assert (strong.get_column("r").abs() >= 0.5).all()
    assert db.partners(sim, "sim:corr_moderate_a", engine, limit=2, min_abs_r=0.0).height == 2
    assert db.partners(sim, "sim:corr_moderate_a", engine, types=["nope"]).height == 0


def test_partners_of_an_unknown_feature_is_empty(engine, sim):
    got = db.partners(sim, "sim:nope", engine)
    assert got.height == 0
    assert got.columns == list(db.PARTNER_SCHEMA)


def test_load_correlations_accepts_the_lean_form(loaded, sim):
    """The lean path must store exactly what the wide path does."""
    engine, matrix, info = loaded
    lean, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10, lean=True)
    assert lean.columns == list(correlation.LEAN_SCHEMA)
    assert db.load_correlations(lean, sim, engine, info=info) == lean.height

    wide = correlation.widen(lean, info)
    expected = {
        (min(p), max(p)): r
        for p, r in zip(
            [tuple(sorted(x)) for x in zip(wide.get_column("feature_a"), wide.get_column("feature_b"), strict=True)],
            wide.get_column("r"),
            strict=True,
        )
    }
    with db.session(engine) as s:
        a, b = aliased(db.Feature), aliased(db.Feature)
        rows = s.execute(
            select(a.key, b.key, db.Correlation.r)
            .join(a, db.Correlation.feature_a_id == a.id)
            .join(b, db.Correlation.feature_b_id == b.id)
        ).all()
    assert len(rows) == lean.height
    for ka, kb, r in rows:
        assert expected[(min(ka, kb), max(ka, kb))] == pytest.approx(r)


def test_lean_load_rejects_info_that_is_not_loaded(engine, sim):
    matrix, info = simulate.to_matrix(simulate.correlation_scenarios())
    lean, _ = correlation.rank_pairs(matrix, info, top=10, min_n=10, lean=True)
    with pytest.raises(KeyError, match="not in the database"):
        db.load_correlations(lean, sim, engine, info=info)


def _load_sim_features(eng, info: pl.DataFrame, package: str = "sim") -> None:
    """Features straight from an info table, skipping the on-disk annotations."""
    rows = [
        (package, r["feature"], r["type"], r["id"], r["name"], None, None, None, None)
        for r in info.iter_rows(named=True)
    ]
    db.insert_rows(eng, "feature", ingest.FEATURE_COLUMNS, rows, 1000, conflict_key=("package", "key"))


def test_foreign_keys_are_enforced(engine):
    """A bare create_engine leaves them off, which would hide every broken id."""
    with engine.connect() as c:
        assert c.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
    raw = engine.raw_connection()
    try:
        assert raw.cursor().execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        raw.close()


def test_reloading_features_keeps_ids_and_correlations(engine, sim):
    """Upsert, not replace: REPLACE would renumber features and orphan every pair."""
    matrix, info = simulate.to_matrix(simulate.correlation_scenarios())
    _load_sim_features(engine, info)
    before = db.feature_ids(sim, engine).sort("key")

    lean, _ = correlation.rank_pairs(matrix, info, top=100, min_n=10, lean=True)
    db.load_correlations(lean, sim, engine, info=info)
    strongest = db.partners(sim, "sim:corr_strong_pos_a", engine, limit=1)

    _load_sim_features(engine, info)

    assert db.feature_ids(sim, engine).sort("key").equals(before), "feature ids must survive a re-load"
    with db.session(s_eng := engine) as s:
        assert s.scalar(select(func.count()).select_from(db.Correlation)) == lean.height
        assert (
            s.scalar(
                select(func.count())
                .select_from(db.Correlation)
                .outerjoin(db.Feature, db.Correlation.feature_a_id == db.Feature.id)
                .where(db.Feature.id.is_(None))
            )
            == 0
        ), "no pair may point at a feature that is gone"
    assert db.partners(sim, "sim:corr_strong_pos_a", s_eng, limit=1).equals(strongest)


def test_replace_clears_the_previous_run(engine, sim):
    """Two runs with different thresholds must not pool their pairs."""
    matrix, info = simulate.to_matrix(simulate.correlation_scenarios())
    _load_sim_features(engine, info)

    weak, _ = correlation.rank_pairs(matrix, info, top=100, min_n=10, lean=True)
    strong, _ = correlation.rank_pairs(matrix, info, top=100, min_abs_r=0.8, min_n=10, lean=True)
    assert strong.height < weak.height

    db.load_correlations(weak, sim, engine, info=info)
    db.load_correlations(strong, sim, engine, info=info, replace=True)
    with db.session(engine) as s:
        assert s.scalar(select(func.count()).select_from(db.Correlation)) == strong.height

    db.load_correlations(weak, sim, engine, info=info)  # without replace, the rest comes back
    with db.session(engine) as s:
        assert s.scalar(select(func.count()).select_from(db.Correlation)) == weak.height


def test_reloading_cell_lines_keeps_ids(engine):
    rows = [("BR:MCF7", "Breast", "breast", "p"), ("LE:K-562", "Blood", "leukemia", "p")]
    columns = ["name", "tissue", "tissue_detail", "package"]
    db.insert_rows(engine, "cell_line", columns, rows, 10, conflict_key=("package", "name"))
    with db.session(engine) as s:
        first = s.execute(select(db.CellLine.name, db.CellLine.id).order_by(db.CellLine.name)).all()

    # Same lines, one with corrected metadata.
    db.insert_rows(
        engine,
        "cell_line",
        columns,
        [("BR:MCF7", "Breast", "mammary", "p"), rows[1]],
        10,
        conflict_key=("package", "name"),
    )
    with db.session(engine) as s:
        again = s.execute(select(db.CellLine.name, db.CellLine.id).order_by(db.CellLine.name)).all()
        updated = s.scalar(select(db.CellLine.tissue_detail).where(db.CellLine.name == "BR:MCF7"))
    assert again == first
    assert updated == "mammary", "an upsert should still refresh the columns"


def test_a_load_leaves_another_dataset_alone(engine, sim):
    """replace clears this dataset's pairs, not the whole table."""
    matrix, info = simulate.to_matrix(simulate.correlation_scenarios())
    other = dataclasses.replace(sim, package="other")
    _load_sim_features(engine, info, sim.package)
    _load_sim_features(engine, info, other.package)

    lean, _ = correlation.rank_pairs(matrix, info, top=100, min_n=10, lean=True)
    db.load_correlations(lean, sim, engine, info=info)
    db.load_correlations(lean, other, engine, info=info)
    with db.session(s := engine) as sess:
        assert sess.scalar(select(func.count()).select_from(db.Correlation)) == 2 * lean.height

    strong, _ = correlation.rank_pairs(matrix, info, top=100, min_abs_r=0.8, min_n=10, lean=True)
    db.load_correlations(strong, other, engine, info=info, replace=True)
    with db.session(s) as sess:
        assert sess.scalar(select(func.count()).select_from(db.Correlation)) == lean.height + strong.height

    # Each panel answers for itself, and the key resolves in the right one.
    key = "sim:corr_strong_pos_a"
    assert db.partners(sim, key, engine, limit=None).height > 0
    mine = db.feature_ids(sim, engine).filter(pl.col("key") == key).get_column("id").item()
    theirs = db.feature_ids(other, engine).filter(pl.col("key") == key).get_column("id").item()
    assert mine != theirs


def test_create_rejects_a_store_that_predates_the_schema(engine):
    """An old store must say so, not fail later on a bare "no such column"."""
    with engine.connect() as c:
        c.exec_driver_sql("DROP TABLE feature")
        c.exec_driver_sql("CREATE TABLE feature (id INTEGER PRIMARY KEY, key TEXT, type TEXT, gene TEXT)")
        c.commit()
    with pytest.raises(RuntimeError, match="missing .*package"):
        db.create(engine)


def test_a_dataset_round_trips_through_the_store(engine, sim):
    db.record_dataset(sim, engine)
    assert db.dataset(sim.package, engine) == sim


def test_recording_a_dataset_twice_updates_it(engine, sim):
    db.record_dataset(sim, engine)
    grown = dataclasses.replace(sim, version="2", mol_types=(*sim.mol_types, "cop"))
    db.record_dataset(grown, engine)

    assert db.dataset(sim.package, engine) == grown
    with db.session(engine) as s:
        assert s.scalar(select(func.count()).select_from(db.DatasetRow)) == 1


def test_a_dataset_the_store_lacks_says_what_it_holds(engine, sim):
    db.record_dataset(sim, engine)
    with pytest.raises(LookupError, match=f"'absent' is not in .*holds {sim.package}"):
        db.dataset("absent", engine)


def test_an_empty_store_says_to_run_ingest(engine):
    with pytest.raises(LookupError, match="no dataset.*Run ingest"):
        db.dataset("sim", engine)


def test_the_floor_is_the_weakest_pair_the_store_holds(loaded, sim):
    engine, _, info = loaded
    a, b, c, d = info.get_column("feature").to_list()[:4]
    db.load_correlations(
        pl.DataFrame({"feature_a": [a, c], "feature_b": [b, d], "r": [0.95, 0.82], "n": [60, 60]}), sim, engine
    )
    assert db.correlation_floor(engine) == pytest.approx(0.82)


def test_a_sign_does_not_make_a_pair_weaker(loaded, sim):
    """The floor is on |r|, so a strong negative pair is not the weakest one."""
    engine, _, info = loaded
    a, b, c, d = info.get_column("feature").to_list()[:4]
    db.load_correlations(
        pl.DataFrame({"feature_a": [a, c], "feature_b": [b, d], "r": [-0.95, 0.74], "n": [60, 60]}), sim, engine
    )
    assert db.correlation_floor(engine) == pytest.approx(0.74)


def test_a_store_with_no_pairs_has_no_floor(engine):
    assert db.correlation_floor(engine) is None
