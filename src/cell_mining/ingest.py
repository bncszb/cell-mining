"""The only module that reads the R export; everything else reads the store.

The exported CSVs are a vendor boundary, not a source of truth: they are read
once into SQLite and never again. Analyses take matrices from
:mod:`cell_mining.db`.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from sqlalchemy import Engine

from cell_mining import db
from cell_mining.datasets import Dataset

#: Name of the column holding feature ids in every matrix and annotation table.
FEATURE = "feature"


def _read(path: Path) -> pl.DataFrame:
    """Read an annotation table, keeping feature ids as strings.

    ``infer_schema_length=None`` reads every row before choosing a dtype, which
    these need: ``Chromosome`` in ``cop_annot`` runs 1, 2, 3 ... for ~940 KB and
    then hits ``X``, so inference from the first rows picks Int64 and fails.
    """
    return pl.read_csv(path, schema_overrides={FEATURE: pl.String}, infer_schema_length=None)


def _read_matrix(path: Path) -> pl.DataFrame:
    """Read a matrix, declaring every cell line column as Float64.

    Declared, not inferred: a column of early whole numbers becomes Int64 and
    then fails on a later decimal, and an all-empty column (``ME:MDA-N`` in
    ``swa``, ``sur``) comes back as String.
    """
    header = pl.read_csv(path, n_rows=0).columns
    schema = {c: (pl.String if c == FEATURE else pl.Float64) for c in header}
    return pl.read_csv(path, schema=schema)


def path_for(dataset: Dataset, type: str, *, annot: bool = False) -> Path:
    """Where the export wrote one type's matrix, or its annotation table."""
    section = "drug" if type in dataset.drug_types else "mol"
    return dataset.dir / section / f"{type}{'_annot' if annot else ''}.csv.gz"


def read_matrix(dataset: Dataset, type: str) -> pl.DataFrame:
    """One type's wide matrix, straight from the export."""
    return _read_matrix(path_for(dataset, dataset.check(type)))


def read_annot(dataset: Dataset, type: str) -> pl.DataFrame:
    """One type's annotation table, straight from the export."""
    return _read(path_for(dataset, dataset.check(type), annot=True))


def read_samples(dataset: Dataset) -> pl.DataFrame:
    """Cell line metadata, one row per cell line."""
    return pl.read_csv(dataset.dir / "samples.csv.gz")


#: Annotation column names holding genomic position, per the name each uses.
_COORD_ALIASES = {
    "chromosome": ("Chromosome", "chr"),
    "start": ("Start", "txStart"),
    "end": ("End", "txEnd"),
    "cytoband": ("Cytoband",),
}

#: ``his`` and ``hs4`` pack position into one string: "chr17:41447212-41466266:-".
_PACKED_COORD = r"^(?:chr)?([^:]+):(\d+)-(\d+)"


def coordinates(dataset: Dataset, type: str) -> pl.DataFrame:
    """Genomic position per feature: ``feature``, chromosome, start, end, cytoband.

    The annotation tables disagree three ways, and this reconciles all of them so
    positions from different types can be compared:

    - the column names: ``Chromosome``/``Start`` for most, ``chr``/``txStart``
      for ``xsq``, and a packed ``gene_coordinate`` for ``his`` and ``hs4``;
    - the chromosome spelling: ``cop`` says ``1`` where ``xsq`` says ``chr1``,
      so the prefix is stripped and the name kept as a string, since it runs
      1..22 and then X, Y;
    - ``-1`` for an unknown position, which would otherwise read as a real one.

    A type with no position at all gets nulls rather than an error.
    """
    annot = read_annot(dataset, type)
    out: dict[str, pl.Expr] = {FEATURE: pl.col(FEATURE)}

    if not any(a in annot.columns for aliases in _COORD_ALIASES.values() for a in aliases):
        packed = next((c for c in ("gene_coordinate", "assigned_peak") if c in annot.columns), None)
        if packed is not None:
            groups = pl.col(packed).str.extract_groups(_PACKED_COORD)
            out["chromosome"] = groups.struct[0]
            out["start"] = groups.struct[1].cast(pl.Int64, strict=False)
            out["end"] = groups.struct[2].cast(pl.Int64, strict=False)
            out["cytoband"] = pl.lit(None, pl.String)
            return annot.select(**out)

    for name, aliases in _COORD_ALIASES.items():
        found = next((a for a in aliases if a in annot.columns), None)
        dtype = pl.Int64 if name in ("start", "end") else pl.String
        out[name] = pl.col(found).cast(dtype, strict=False) if found else pl.lit(None, dtype)

    return annot.select(**out).with_columns(
        pl.col("chromosome").str.strip_prefix("chr"),
        pl.when(pl.col("start") >= 0).then(pl.col("start")).alias("start"),
        pl.when(pl.col("end") >= 0).then(pl.col("end")).alias("end"),
    )


def cell_lines(dataset: Dataset, eng: Engine | None = None) -> int:
    """Load the dataset's cell lines from its samples table.

    Upserts on name, so re-running keeps each line's id and anything citing it.
    """
    eng = eng or db.create()
    samples = read_samples(dataset)
    blank = [None] * samples.height
    rows = list(
        zip(
            samples["Name"],
            samples["OncoTree1"] if "OncoTree1" in samples.columns else blank,
            samples["TissueType"] if "TissueType" in samples.columns else blank,
            [dataset.package] * samples.height,
            strict=True,
        )
    )
    columns = ["name", "tissue", "tissue_detail", "package"]
    return db.insert_rows(eng, "cell_line", columns, rows, db.BATCH, conflict_key="name")


def features(info: pl.DataFrame, dataset: Dataset, eng: Engine | None = None) -> int:
    """Load features from a :func:`cell_mining.correlation.feature_matrix` info table.

    Genomic position is joined on from each type's annotation, so a later
    distance filter has it without re-reading the exports.
    """
    eng = eng or db.create()
    coords = pl.concat(
        [
            coordinates(dataset, t).with_columns(type=pl.lit(t))
            for t in info.get_column("type").unique().to_list()
            if t not in dataset.drug_types  # drugs have no locus
        ],
        how="vertical",
    )
    joined = info.join(coords, left_on=["id", "type"], right_on=[FEATURE, "type"], how="left").select(
        pl.col("feature").alias("key"),
        "type",
        pl.col("id").alias("gene"),
        "name",
        "chromosome",
        "start",
        "end",
        "cytoband",
    )
    columns = ["key", "type", "gene", "name", "chromosome", "start", "end", "cytoband"]
    return db.insert_rows(
        eng, "feature", columns, list(joined.select(columns).iter_rows()), db.BATCH, conflict_key="key"
    )


def matrices(
    dataset: Dataset,
    eng: Engine | None = None,
    *,
    types: list[str] | None = None,
) -> dict[str, int]:
    """Load each type's matrix into its own wide table. Returns rows per type.

    Args:
        types: which types to load; None for every type the dataset has.
    """
    eng = eng or db.create()
    loaded = {}
    for type in types or dataset.types:
        df = read_matrix(dataset, type)
        lines = [c for c in df.columns if c != FEATURE]
        table = db.matrix_table(dataset, type, lines)
        with eng.begin() as conn:
            table.drop(conn, checkfirst=True)
            table.create(conn)
        loaded[type] = db.insert_rows(eng, table.name, [FEATURE, *lines], df.rows())
    return loaded
