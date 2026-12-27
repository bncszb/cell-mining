# %% [markdown]
# # NCI-60: correlation between features
#
# Pearson correlation between every molecular feature and drug activity across
# the NCI-60 cell lines, seen two ways: as a clustered heatmap of the matrix,
# and as a ranking of feature pairs by |r|.
#
# 1. **The matrix**, as a clustered heatmap, plus a summary of how often each
#    pair of data types is strongly correlated.
# 2. **The ranking** of feature pairs by |r|.
#
# **Why the two views use different feature sets.** There are ~194k usable
# features, so the 18.9 billion pairs would need 151 GB to store, and a screen
# has only a couple of thousand pixels. The ranking therefore streams all pairs
# and keeps the strongest, subsetting nothing, while the heatmap is drawn from a
# small, most-variable subset.
#
# **Missing values** are handled pairwise: each pair uses the cell lines where
# both features are measured, and pairs sharing fewer than `MIN_N` lines are
# dropped.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap

from cell_mining import correlation, datasets, db, ingest, matrices, progress
from cell_mining.config import settings
from cell_mining.reports.export import datasette_url, export_table

pl.Config(set_tbl_rows=25, set_tbl_width_chars=160, set_fmt_str_lengths=40)

# %% [markdown]
# ## Parameters
#
# `SUBSET` caps the features per data type for the ranking. Keep it small while
# developing; set `CELL_MINING_FULL=1` (or `full=true` in `.env`) for the real
# run over every feature.

# %%
DATASET = datasets.load()  # CELL_MINING_DATASET to override
PACKAGE = DATASET.package
FULL = settings.full

SUBSET = None if FULL else 300  # features per data type for the ranking
HEATMAP_PER_TYPE = 120  # features per data type for the heatmap
TOP_PAIRS = 20_000_000 if FULL else 50_000  # cap on pairs kept by the ranking
MIN_ABS_R = 0.7  # a pair must reach |r| > this to be kept at all
DROP_PERFECT = True  # discard |r| == 1: the same measurement twice, not a finding
MIN_VALID = 50  # feature must be measured in >= this many of the 60 lines
MIN_MINORITY = 3  # >= this many lines must differ from the feature's modal value
MIN_N = 40  # a pair must share >= this many lines
SHOW = 25  # rows shown per table
EXPORT_PAIRS = 60_000  # strongest pairs written to docs/data/ for Datasette Lite

# 'exo' (exome variants) is skipped: ~96% of its features are measured in fewer
# than 50 cell lines, so almost nothing would survive MIN_VALID anyway.
TYPES = [t for t in DATASET.mol_types if t != "exo"] + ["act"]

TYPE_LABELS = {
    "exp": "mRNA expression (z-score)",
    "xai": "mRNA expression (Affymetrix)",
    "xsq": "mRNA expression (RNA-seq)",
    "cop": "copy number",
    "met": "DNA methylation",
    "mut": "mutations",
    "mir": "microRNA",
    "pro": "protein (RPPA)",
    "swa": "protein (SWATH-MS)",
    "his": "histone marks",
    "hs4": "histone marks (H3K4)",
    "sur": "cell surface proteins",
    "mda": "phenotypes / signatures",
    "act": "drug activity",
}
print("full run" if FULL else f"development run, {SUBSET} features per type")

# %% [markdown]
# ## Into the store
#
# The exported CSVs are read once into SQLite and never again: every matrix
# below comes from the database, so the published tables and the queries can
# never disagree. `ensure` is idempotent, so re-running costs nothing once the
# matrices are in.

# %%
engine = db.create()
loaded = ingest.ensure(DATASET, engine, types=TYPES)
print(f"ingested {sum(loaded.values()):,} rows across {len(loaded)} types" if loaded else "already in the store")
print(f"{db.url()}")

# %% [markdown]
# ## The feature set
#
# `MIN_MINORITY` drops features that hold one value in all but a line or two.
# They are not rare measurements but uninformative ones, and they manufacture
# perfect correlations: `xsq:OR4C11` is zero in 59 of 60 lines, so against any
# feature that happens to break at the same line its r is exactly 1. Counting
# *distinct* values would not catch this and would delete `mut`, which is
# low-cardinality by design; counting the lines away from the modal value is the
# rule `feature_matrix` already applied to `mut` as `min_mutated`, so mutations
# are untouched. It removes 1,182 of 182,150 features (0.6%), 571 `xsq` and 606
# `act`.

# %%
matrix, info = matrices.feature_matrix(
    DATASET, TYPES, eng=engine, min_valid=MIN_VALID, top_var=SUBSET, min_minority=MIN_MINORITY
)
n_features = matrix.height
print(f"{n_features:,} features x {len(matrices.cell_lines(matrix))} cell lines")
print(f"{n_features * (n_features - 1) // 2:,} pairs to evaluate")

info.group_by("type", maintain_order=True).len("features").with_columns(
    description=pl.col("type").replace_strict(TYPE_LABELS, default="")
)

# %% [markdown]
# ## The matrix
#
# Drawn from a most-variable subset, ordered by hierarchical clustering on
# `1 - r`. The coloured bar on the left marks each feature's data type.

# %%
hm_matrix, hm_info = matrices.feature_matrix(
    DATASET, TYPES, eng=engine, min_valid=MIN_VALID, top_var=HEATMAP_PER_TYPE, min_minority=MIN_MINORITY
)
hm_r, _ = correlation.pearson(hm_matrix, min_n=MIN_N)
order = correlation.cluster_order(hm_r)

kinds = hm_info.get_column("type").to_list()
unique_kinds = list(dict.fromkeys(kinds))
palette = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[: len(unique_kinds)]
codes = np.array([unique_kinds.index(kinds[i]) for i in order])

fig = plt.figure(figsize=(12, 11))
ax_bar = fig.add_axes((0.06, 0.08, 0.015, 0.84))
ax = fig.add_axes((0.08, 0.08, 0.80, 0.84))
cax = fig.add_axes((0.90, 0.30, 0.015, 0.40))

ax_bar.imshow(codes[:, None], aspect="auto", cmap=ListedColormap(palette), interpolation="nearest")
ax_bar.set_axis_off()
im = ax.imshow(hm_r[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title(f"NCI-60 Pearson correlation, {len(order):,} features (clustered)")
fig.colorbar(im, cax=cax, label="Pearson r")
fig.legend(
    [plt.Rectangle((0, 0), 1, 1, color=palette[i]) for i in range(len(unique_kinds))],
    unique_kinds,
    loc="lower center",
    ncol=len(unique_kinds),
    frameon=False,
    title="data type (bar on the left)",
)
plt.show()

# %% [markdown]
# ### Which data types correlate with which?
#
# Fraction of feature pairs with |r| >= 0.5, for every combination of data
# types. The diagonal compares a type with itself.

# %%
summary = correlation.type_summary(hm_r, hm_info, threshold=0.5)
values = summary.drop("type").to_numpy()
names = summary.get_column("type").to_list()

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(values, cmap="viridis")
ax.set_xticks(range(len(names)), names, rotation=90)
ax.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)):
        if np.isfinite(values[i, j]):
            ax.text(
                j,
                i,
                f"{values[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if values[i, j] < np.nanmax(values) / 2 else "black",
            )
fig.colorbar(im, ax=ax, label="fraction of pairs with |r| >= 0.5")
ax.set_title("Strong correlations between data types")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## The ranking
#
# `rank_pairs` streams every pair and keeps the strongest, so no feature is left
# out. It also returns a histogram over *all* pairs, not only the kept ones.
#
# Two filters run inside the kernel. `MIN_ABS_R` drops anything weaker than
# |r| = 0.7, and `DROP_PERFECT` drops |r| = 1 — pairs that are the same
# measurement twice, such as a gene exported under two names, or neighbouring
# genes sharing one copy-number segment, which hold an identical value in every
# line.
#
# The ranking runs `lean`: two row numbers plus r and n, no names. At the ~15.5
# million pairs above 0.7 the repeated strings are the whole memory cost —
# 1.8 GB against 0.13 GB for five million rows — so they are added back by
# `correlation.widen` only for the slice that gets read.
#
# nbconvert buffers cell output until the render finishes, so progress is also
# written to a file. Follow a running job with
# `just progress nci60_feature_correlation`.

# %%
lean, histogram = correlation.rank_pairs(
    matrix,
    info,
    top=TOP_PAIRS,
    min_abs_r=MIN_ABS_R,
    drop_perfect=DROP_PERFECT,
    min_n=MIN_N,
    lean=True,
    progress=progress.logger("nci60_feature_correlation"),
)
total_pairs = int(histogram.get_column("count").sum())
centres_all = ((histogram["r_low"] + histogram["r_high"]) / 2).to_numpy()
above = int(histogram.filter(pl.Series(abs(centres_all) > MIN_ABS_R))["count"].sum())
print(f"{total_pairs:,} pairs evaluated, {above:,} above |r| = {MIN_ABS_R}, {lean.height:,} kept")
abs_r = np.abs(lean["r"].to_numpy())
# As 1 - |r|: rounding the value itself prints 1.000000 for a pair that is not 1.
print(f"kept |r| ranges {abs_r.min():.4f} .. {abs_r.max():.10f} (1 - max = {1 - abs_r.max():.1e})")

# Everything below reads at most EXPORT_PAIRS rows, so only those are widened.
pairs = correlation.widen(lean.head(EXPORT_PAIRS), info)

# %% [markdown]
# ### Distribution of r over all pairs

# %%
centres = ((histogram["r_low"] + histogram["r_high"]) / 2).to_numpy()
counts = histogram["count"].to_numpy()

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(centres, counts, width=float(centres[1] - centres[0]), color="steelblue")
ax.set_yscale("log")
ax.set_xlabel("Pearson r")
ax.set_ylabel("pairs (log scale)")
ax.set_title(f"All {total_pairs:,} feature pairs")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Into the database
#
# Every pair kept goes to SQLite, not just the slice published as CSV: the full
# set is far too big for the repo (~1.3 GB as the wide CSV) but answers
# "what correlates with SLFN11" in one query. `data/` is git-ignored, so this
# is a local artefact, rebuilt by re-running the notebook.
#
# Loading is skipped on a development run, where the pairs come from a few
# hundred features per type and would poison a database you then query.

# %%
if FULL:
    # replace: this run's pairs are the whole truth, so clear the previous run's.
    loaded = db.load_correlations(lean, DATASET, engine, info=info, replace=True)
    where = db.url()
    on_disk = Path(where.removeprefix("sqlite:///")) if where.startswith("sqlite:///") else None
    size = f" ({on_disk.stat().st_size / 1e9:.2f} GB)" if on_disk and on_disk.exists() else ""
    print(f"{loaded:,} correlations -> {where}{size}")
else:
    print("development run: skipping the database load")

# %% [markdown]
# ### Asking it something
#
# The query the CSV cannot answer: a feature's strongest partners, across every
# data type, without loading the ranking into memory.
#
# Use `db.partners` rather than a hand-written `WHERE feature_a_id = ...`. Each
# pair is stored once with the lower id first, so a feature is `feature_a` for
# some of its partners and `feature_b` for the rest; querying one column
# returns part of the answer and looks like a complete one.

# %%
if FULL:
    for gene in ("xsq:SLFN11", "exp:SLFN11"):
        hits = db.partners(DATASET, gene, engine, limit=8)
        print(f"{gene}: {hits.height} of its strongest partners")
        for row in hits.iter_rows(named=True):
            print(f"  {row['feature']:<28} {(row['name'] or '')[:26]:<28} r = {row['r']:+.3f}")

# %% [markdown]
# ## Export for interactive filtering
#
# The strongest pairs, written to `docs/data/` and linked from the index page.
# Datasette Lite loads it straight from GitHub, giving faceted filtering and SQL
# in the browser.
#
# Only a full run is worth publishing: in development mode the pairs come from a
# few hundred features per type, which would mislead anyone reading the table.

# %%
if FULL:
    export = pairs.head(EXPORT_PAIRS)
    path = export_table(export, "nci60_feature_correlation_pairs")
    print(f"{export.height:,} rows -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(datasette_url("nci60_feature_correlation_pairs"))
else:
    print("development run: skipping export (set CELL_MINING_FULL=1 to publish)")

# %% [markdown]
# ### Strongest pairs overall
#
# `n` is the number of shared cell lines and `p` a two-sided t-test p-value.
# With this many pairs tested, only tiny p-values mean anything: a
# Bonferroni-style cutoff is about `0.05 / total_pairs`.
#
# The top is dominated by the same gene measured on two platforms
# (`same_gene`), e.g. `exp:X` against `xsq:X`. That is expected, and a useful
# check that the pipeline is sound.

# %%
COLS = ["feature_a", "name_a", "feature_b", "name_b", "r", "n", "p", "same_gene"]
print(f"Bonferroni threshold: {0.05 / total_pairs:.2e}")
pairs.select(COLS).head(SHOW)

# %% [markdown]
# ### Across data types, excluding the same gene
#
# The relationships that are not explained by one gene being measured twice.

# %%
pairs.filter(pl.col("cross_type") & ~pl.col("same_gene")).select(COLS[:-1]).head(SHOW)

# %% [markdown]
# ### Drug activity against molecular features
#
# Molecular features that track response to a drug.

# %%
pairs.filter((pl.col("type_a") == "act") ^ (pl.col("type_b") == "act")).select(COLS[:-1]).head(SHOW)

# %% [markdown]
# ### Strongest pair for each combination of data types

# %%
(
    pairs.filter(~pl.col("same_gene"))
    .with_columns(
        types=pl.concat_list(
            pl.min_horizontal("type_a", "type_b"),
            pl.max_horizontal("type_a", "type_b"),
        ).list.join(" / ")
    )
    .group_by("types")
    .first()
    .select("types", "feature_a", "name_a", "feature_b", "name_b", "r", "n")
    .sort(pl.col("r").abs(), descending=True)
)
