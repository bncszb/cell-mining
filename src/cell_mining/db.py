from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import polars as pl
from sqlalchemy import (
    Column,
    Engine,
    Float,
    ForeignKey,
    Index,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    event,
    func,
    inspect,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from cell_mining.config import settings
from cell_mining.datasets import Dataset

#: Rows per executemany when bulk loading. Large enough to amortize the round
#: trip, small enough that the parameter list stays off the heap's bad side.
BATCH = 50_000

#: Columns :func:`partners` returns.
PARTNER_SCHEMA = {"feature": pl.String, "type": pl.String, "name": pl.String, "r": pl.Float64, "n": pl.Int64}


class Base(DeclarativeBase):
    pass


class CellLine(Base):
    """One of the panel's cell lines, e.g. ``BR:MCF7``."""

    __tablename__ = "cell_line"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String, unique=True, index=True)
    tissue: Mapped[str | None] = mapped_column(String, index=True)
    tissue_detail: Mapped[str | None]
    package: Mapped[str] = mapped_column(String, index=True)

    def __repr__(self) -> str:
        return f"CellLine({self.name!r}, tissue={self.tissue!r})"


class Feature(Base):
    """One measured feature: ``type`` plus ``gene``, keyed as ``type:gene``.

    Genomic coordinates are carried because neighbouring features correlate by
    construction — adjacent genes share a copy-number segment — so telling a
    finding from an artifact needs to know how far apart two features sit.
    """

    __tablename__ = "feature"

    id: Mapped[int] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(String, unique=True, index=True)
    type: Mapped[str] = mapped_column(String, index=True)
    gene: Mapped[str] = mapped_column(String, index=True)
    name: Mapped[str | None]
    chromosome: Mapped[str | None] = mapped_column(String, index=True)
    start: Mapped[int | None]
    end: Mapped[int | None]
    cytoband: Mapped[str | None]

    def __repr__(self) -> str:
        return f"Feature({self.key!r})"


class Correlation(Base):
    """Pearson r between two features, over the cell lines measuring both.

    ``feature_a_id < feature_b_id`` always, so a pair is stored once. The table
    is keyed on that pair and holds no rowid of its own, which makes it a single
    B-tree in pair order: looking up one feature's partners is a range scan.

    ``p`` is not stored. It is a function of ``r`` and ``n`` alone, so storing it
    would add 8 bytes a row (124 MB at 15.5 M rows) to repeat what is already
    there; :func:`cell_mining.correlation.rank_pairs` computes it when needed.
    """

    __tablename__ = "correlation"
    __table_args__ = (
        Index("ix_correlation_b_a", "feature_b_id", "feature_a_id"),
        # An index on |r|, so "give me everything above 0.9" is a range scan
        # rather than a scan of every row.
        Index("ix_correlation_abs_r", func.abs(mapped_column("r", Float))),
        {"sqlite_with_rowid": False},
    )

    feature_a_id: Mapped[int] = mapped_column(ForeignKey("feature.id"), primary_key=True)
    feature_b_id: Mapped[int] = mapped_column(ForeignKey("feature.id"), primary_key=True)
    r: Mapped[float]
    n: Mapped[int]

    feature_a: Mapped[Feature] = relationship(foreign_keys=[feature_a_id])
    feature_b: Mapped[Feature] = relationship(foreign_keys=[feature_b_id])

    def __repr__(self) -> str:
        return f"Correlation({self.feature_a_id}, {self.feature_b_id}, r={self.r:.3f})"


# --- engine ----------------------------------------------------------------------


def url() -> str:
    """The configured database URL, defaulting to sqlite in ``data/``."""
    if settings.database_url:
        return settings.database_url
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{settings.data_dir / 'cell_mining.db'}"


def engine(where: str | None = None, echo: bool = False, **kwargs) -> Engine:
    """An engine for ``where`` or :func:`url`, with SQLite foreign keys turned on.

    SQLite leaves foreign keys off per connection unless asked, so a bare
    ``create_engine`` silently skips every constraint in this schema. Build
    engines here, tests included.
    """
    eng = create_engine(where or url(), echo=echo, **kwargs)

    @event.listens_for(eng, "connect")
    def _pragmas(dbapi_connection, _record):  # pragma: no cover - driver callback
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    return eng


@contextmanager
def session(eng: Engine | None = None) -> Generator[Session]:
    """A session that commits on success and rolls back on failure."""
    eng = eng or engine()
    with Session(eng) as s:
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise


def create(eng: Engine | None = None, where: str | None = None) -> Engine:
    """Create any missing tables and return the engine."""
    eng = eng or engine(where)
    Base.metadata.create_all(eng)
    return eng


# --- loading ---------------------------------------------------------------------


def _quote(identifier: str) -> str:
    """Quote a table or column name for SQLite."""
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def insert_rows(
    eng: Engine,
    table: str,
    columns: list[str],
    rows: list[tuple],
    batch: int = BATCH,
    *,
    conflict_key: str | None = None,
) -> int:
    """Insert tuples through the driver, which the ORM path is far too slow for.

    SQLAlchemy defines and queries the schema; a 15-million-row load goes
    straight to the DBAPI, because building that many dicts or ORM objects costs
    more than the insert itself.

    Args:
        conflict_key: a unique column to upsert on, keeping the existing row's
            id. Required for any table something else references by id:
            ``INSERT OR REPLACE`` would delete the row and insert a new one with
            a *new* id, leaving every pair that cites the old id pointing at
            nothing. Without it, a clashing row is replaced outright, which is
            what ``correlation`` wants — its key is the pair itself.
    """
    # Identifiers are quoted because cell line names are column names in the
    # matrix tables, and they hold '-' and ':' ("A-673", "BR:MCF7").
    placeholders = ", ".join("?" * len(columns))
    names = ", ".join(_quote(c) for c in columns)
    if conflict_key:
        updates = ", ".join(f"{_quote(c)} = excluded.{_quote(c)}" for c in columns if c != conflict_key)
        sql = (
            f"INSERT INTO {_quote(table)} ({names}) VALUES ({placeholders}) "
            f"ON CONFLICT({_quote(conflict_key)}) DO UPDATE SET {updates}"
        )
    else:
        sql = f"INSERT OR REPLACE INTO {_quote(table)} ({names}) VALUES ({placeholders})"
    raw = eng.raw_connection()
    try:
        cur = raw.cursor()
        for start in range(0, len(rows), batch):
            cur.executemany(sql, rows[start : start + batch])
        raw.commit()
        cur.close()
    finally:
        raw.close()
    return len(rows)


# --- matrices --------------------------------------------------------------------
#
# One wide table per dataset and type, mirroring the export: a ``feature`` column
# plus one Float64 column per cell line. Wide, not long, because every analysis
# wants the whole matrix at once -- long costs 6x the disk and 7x the read for
# the same frame, and its one advantage, indexed single-feature lookup, is not
# what the kernels do.
#
# Their columns depend on the dataset, so they cannot be declared up front and
# live in their own MetaData: ``create()`` must not try to build them.

_matrices = MetaData()


def matrix_name(dataset: Dataset, type: str) -> str:
    """Table name holding one dataset's matrix for one type."""
    return f"mx_{dataset.package}_{type}"


def matrix_table(dataset: Dataset, type: str, lines: list[str]) -> Table:
    """Describe the wide table for one type. Cell line names are the columns."""
    name = matrix_name(dataset, type)
    if (existing := _matrices.tables.get(name)) is not None:
        _matrices.remove(existing)
    return Table(
        name,
        _matrices,
        Column("feature", String, primary_key=True),
        *(Column(line, Float) for line in lines),
    )


def matrix(dataset: Dataset, type: str, eng: Engine | None = None) -> pl.DataFrame:
    """One type's wide matrix, as :mod:`cell_mining.ingest` loaded it.

    The schema is declared, not inferred: a cell line measured in no feature at
    all reads back as Null, and stacking that against another type then fails.
    """
    eng = eng or create()
    name = matrix_name(dataset, dataset.check(type))
    columns = [c["name"] for c in inspect(eng).get_columns(name)]
    schema = {c: (pl.String if c == "feature" else pl.Float64) for c in columns}
    with eng.connect() as conn:
        return pl.read_database(f"select * from {_quote(name)}", conn, schema_overrides=schema)


def matrix_keys(dataset: Dataset, type: str, eng: Engine | None = None) -> pl.Series:
    """One type's feature ids, without reading its values."""
    eng = eng or create()
    name = matrix_name(dataset, dataset.check(type))
    with eng.connect() as conn:
        return pl.read_database(
            f"select feature from {_quote(name)}", conn, schema_overrides={"feature": pl.String}
        ).get_column("feature")


def has_matrix(dataset: Dataset, type: str, eng: Engine | None = None) -> bool:
    """Whether this type's matrix has been ingested."""
    eng = eng or create()
    return inspect(eng).has_table(matrix_name(dataset, type))


def feature_names(dataset: Dataset, eng: Engine | None = None) -> dict[str, str]:
    """``key`` to readable name for the dataset's features."""
    eng = eng or create()
    types = list(dataset.types)
    with session(eng) as s:
        rows = s.execute(select(Feature.key, Feature.name).where(Feature.type.in_(types))).all()
    return {key: name for key, name in rows if name}


def feature_ids(eng: Engine | None = None) -> pl.DataFrame:
    """``key`` to ``id`` for every stored feature, for joining before a load."""
    eng = eng or create()
    with session(eng) as s:
        rows = s.execute(select(Feature.key, Feature.id)).all()
    return pl.DataFrame(
        {"key": [r[0] for r in rows], "id": [r[1] for r in rows]},
        schema={"key": pl.String, "id": pl.Int64},
    )


def load_correlations(
    pairs: pl.DataFrame,
    eng: Engine | None = None,
    *,
    info: pl.DataFrame | None = None,
    replace: bool = False,
    batch: int = BATCH,
) -> int:
    """Insert ranked pairs, resolving each feature to its database id.

    Takes either form :func:`cell_mining.correlation.rank_pairs` returns:

    - the wide table, whose ``feature_a`` and ``feature_b`` are keys; or
    - the lean table, whose ``a`` and ``b`` are row numbers in ``info``, which
      must then be passed. This is the form to use in bulk — widening 15 million
      pairs costs gigabytes of repeated strings to build columns this discards.

    Only r and n are stored with the pair. The names and types live in
    ``feature``, and p follows from r and n.

    Args:
        replace: empty the table first. A run with a different ``min_abs_r`` or
            feature set writes a different set of pairs, and without this the
            leftovers from the previous one stay and silently join the results.

    Raises:
        KeyError: if a pair names a feature that is not loaded.
    """
    eng = eng or create()
    ids = feature_ids(eng)

    if info is not None:
        lookup = (
            info.with_row_index("row").select("row", pl.col("feature").alias("key")).join(ids, on="key", how="left")
        )
        unknown = lookup.filter(pl.col("id").is_null())
        if unknown.height:
            raise KeyError(
                f"{unknown.height} features of info are not in the database, "
                f"e.g. {unknown.row(0, named=True)['key']}; load_features first"
            )
        mapped = (
            pairs.select("a", "b", "r", "n")
            .join(lookup.select(pl.col("row").alias("a"), pl.col("id").alias("ida")), on="a", how="left")
            .join(lookup.select(pl.col("row").alias("b"), pl.col("id").alias("idb")), on="b", how="left")
        )
        culprit = "a"
    else:
        mapped = (
            pairs.select("feature_a", "feature_b", "r", "n")
            .join(ids.select(pl.col("key").alias("feature_a"), pl.col("id").alias("ida")), on="feature_a", how="left")
            .join(ids.select(pl.col("key").alias("feature_b"), pl.col("id").alias("idb")), on="feature_b", how="left")
        )
        culprit = "feature_a"

    missing = mapped.filter(pl.col("ida").is_null() | pl.col("idb").is_null())
    if missing.height:
        raise KeyError(
            f"{missing.height} pairs name features not in the database, "
            f"e.g. {missing.row(0, named=True)[culprit]}; load_features first"
        )

    # One row per unordered pair: store it with the lower id first.
    ordered = mapped.select(
        pl.min_horizontal("ida", "idb").alias("feature_a_id"),
        pl.max_horizontal("ida", "idb").alias("feature_b_id"),
        "r",
        "n",
    )
    if replace:
        with session(eng) as s:
            s.execute(delete(Correlation))

    columns = ["feature_a_id", "feature_b_id", "r", "n"]
    return insert_rows(eng, "correlation", columns, list(ordered.iter_rows()), batch)


def partners(
    key: str,
    eng: Engine | None = None,
    *,
    limit: int | None = 50,
    min_abs_r: float | None = None,
    types: list[str] | None = None,
) -> pl.DataFrame:
    """A feature's correlated partners, strongest first, in both directions.

    Each pair is stored once with the lower id first, so a feature is
    ``feature_a`` for some partners and ``feature_b`` for the rest. Querying one
    column silently returns part of the answer — this reads both and reports the
    *other* feature either way.

    Args:
        key: the feature to look up, e.g. ``"xsq:SLFN11"``.
        limit: rows to return; None for all of them.
        min_abs_r: keep only partners at least this strongly correlated.
        types: keep only partners of these data types.

    Returns:
        ``feature``, ``type``, ``name``, ``r``, ``n``; empty if the feature is
        unknown or has no stored pair.
    """
    eng = eng or create()
    with session(eng) as s:
        fid = s.scalar(select(Feature.id).where(Feature.key == key))
        if fid is None:
            return pl.DataFrame(schema=PARTNER_SCHEMA)

        both = (
            select(Correlation.feature_b_id.label("other"), Correlation.r.label("r"), Correlation.n.label("n"))
            .where(Correlation.feature_a_id == fid)
            .union_all(
                select(
                    Correlation.feature_a_id.label("other"), Correlation.r.label("r"), Correlation.n.label("n")
                ).where(Correlation.feature_b_id == fid)
            )
            .subquery()
        )
        q = (
            select(Feature.key, Feature.type, Feature.name, both.c.r, both.c.n)
            .join(Feature, Feature.id == both.c.other)
            .order_by(func.abs(both.c.r).desc())
        )
        if min_abs_r is not None:
            q = q.where(func.abs(both.c.r) >= min_abs_r)
        if types:
            q = q.where(Feature.type.in_(types))
        if limit is not None:
            q = q.limit(limit)
        rows = s.execute(q).all()

    return pl.DataFrame(
        {
            "feature": [r[0] for r in rows],
            "type": [r[1] for r in rows],
            "name": [r[2] for r in rows],
            "r": [r[3] for r in rows],
            "n": [r[4] for r in rows],
        },
        schema=PARTNER_SCHEMA,
    )
