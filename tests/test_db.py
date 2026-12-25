"""The SQLite store: schema, id mapping and the one-row-per-pair invariant.

Everything here runs against an in-memory database and the simulated
scenarios, so the suite still never needs the git-ignored ``data/``.
"""

from __future__ import annotations

import polars as pl
import pytest
from sqlalchemy import create_engine, func, inspect, select

from cell_mining import correlation, db, simulate


@pytest.fixture
def engine():
    eng = create_engine("sqlite://")
    db.Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def loaded(engine):
    """An engine whose feature table holds every simulated correlation feature."""
    matrix, info = simulate.to_matrix(simulate.correlation_scenarios())
    with db.session(engine) as s:
        s.add_all(
            db.Feature(key=row["feature"], type=row["type"], gene=row["id"], name=row["name"])
            for row in info.iter_rows(named=True)
        )
    return engine, matrix, info


def test_create_makes_every_table(engine):
    assert set(inspect(engine).get_table_names()) == {"cell_line", "feature", "correlation"}


def test_correlation_has_no_rowid(engine):
    """WITHOUT ROWID keeps the pair table a single B-tree in (a, b) order."""
    with engine.connect() as c:
        ddl = c.exec_driver_sql("SELECT sql FROM sqlite_master WHERE name = 'correlation'").scalar_one()
    assert "WITHOUT ROWID" in ddl.upper()


def test_feature_ids_roundtrip(loaded):
    engine, _, info = loaded
    ids = db.feature_ids(engine)
    assert sorted(ids.get_column("key").to_list()) == sorted(info.get_column("feature").to_list())
    assert ids.get_column("id").n_unique() == ids.height


def test_load_correlations_maps_keys_to_ids(loaded):
    engine, matrix, info = loaded
    pairs, _ = correlation.rank_pairs(matrix, info, top=1000, min_n=10)
    assert db.load_correlations(pairs, engine) == pairs.height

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


def test_pair_is_stored_once_with_the_lower_id_first(loaded):
    """Either input order gives the same row, so a pair cannot be stored twice."""
    engine, _, _ = loaded
    ids = db.feature_ids(engine)
    a, b = simulate.by_name()["corr_moderate"].features
    forward = pl.DataFrame({"feature_a": [a], "feature_b": [b], "r": [0.5], "n": [60]})
    reversed_ = pl.DataFrame({"feature_a": [b], "feature_b": [a], "r": [0.5], "n": [60]})

    db.load_correlations(forward, engine)
    db.load_correlations(reversed_, engine)

    with db.session(engine) as s:
        rows = s.execute(select(db.Correlation.feature_a_id, db.Correlation.feature_b_id)).all()
    assert len(rows) == 1
    assert rows[0][0] < rows[0][1]
    assert set(rows[0]) == set(ids.filter(pl.col("key").is_in([a, b])).get_column("id").to_list())


def test_load_correlations_rejects_unknown_features(loaded):
    engine, _, _ = loaded
    pairs = pl.DataFrame({"feature_a": ["sim:corr_none_a"], "feature_b": ["sim:nope"], "r": [0.9], "n": [60]})
    with pytest.raises(KeyError, match="not in the database"):
        db.load_correlations(pairs, engine)
    with db.session(engine) as s:
        assert s.scalar(select(func.count()).select_from(db.Correlation)) == 0


def test_relationships_resolve_to_features(loaded):
    engine, matrix, info = loaded
    pairs, _ = correlation.rank_pairs(matrix, info, top=5, min_n=10)
    db.load_correlations(pairs, engine)
    with db.session(engine) as s:
        row = s.scalars(select(db.Correlation).order_by(func.abs(db.Correlation.r).desc()).limit(1)).one()
        assert row.feature_a.key.startswith("sim:")
        assert row.feature_b.key.startswith("sim:")
        assert row.feature_a.id < row.feature_b.id


def test_cell_line_names_are_unique(engine):
    from sqlalchemy.exc import IntegrityError

    with db.session(engine) as s:
        s.add(db.CellLine(name="BR:MCF7", tissue="Breast", package="p"))
    with pytest.raises(IntegrityError), db.session(engine) as s:
        s.add(db.CellLine(name="BR:MCF7", tissue="Breast", package="p"))
