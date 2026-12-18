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
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap

from cell_mining import correlation, data, progress, reports
from cell_mining.config import settings

pl.Config(set_tbl_rows=25, set_tbl_width_chars=160, set_fmt_str_lengths=40)

# %% [markdown]
# ## Parameters
#
# `SUBSET` caps the features per data type for the ranking. Keep it small while
# developing; set `CELL_MINING_FULL=1` (or `full=true` in `.env`) for the real
# run over every feature.

# %%
PACKAGE = "rcellminerData"
FULL = settings.full

SUBSET = None if FULL else 300  # features per data type for the ranking
HEATMAP_PER_TYPE = 120  # features per data type for the heatmap
TOP_PAIRS = 1_000_000 if FULL else 50_000  # pairs kept by the ranking
MIN_VALID = 50  # feature must be measured in >= this many of the 60 lines
MIN_N = 40  # a pair must share >= this many lines
SHOW = 25  # rows shown per table
EXPORT_PAIRS = 60_000  # strongest pairs written to docs/data/ for Datasette Lite

# 'exo' (exome variants) is skipped: ~96% of its features are measured in fewer
# than 50 cell lines, so almost nothing would survive MIN_VALID anyway.
TYPES = [t for t in data.mol_types(PACKAGE) if t != "exo"] + ["act"]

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
# ## The feature set

# %%
matrix, info = correlation.feature_matrix(PACKAGE, TYPES, min_valid=MIN_VALID, top_var=SUBSET)
n_features = matrix.height
print(f"{n_features:,} features x {len(data.cell_lines(matrix))} cell lines")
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
hm_matrix, hm_info = correlation.feature_matrix(PACKAGE, TYPES, min_valid=MIN_VALID, top_var=HEATMAP_PER_TYPE)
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
# nbconvert buffers cell output until the render finishes, so progress is also
# written to a file. Follow a running job with
# `just progress nci60_feature_correlation`.

# %%
pairs, histogram = correlation.rank_pairs(
    matrix,
    info,
    top=TOP_PAIRS,
    min_n=MIN_N,
    progress=progress.logger("nci60_feature_correlation"),
)
total_pairs = int(histogram.get_column("count").sum())
print(f"{total_pairs:,} pairs evaluated, strongest {pairs.height:,} kept")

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
    path = reports.export_table(export, "nci60_feature_correlation_pairs")
    print(f"{export.height:,} rows -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(reports.datasette_url("nci60_feature_correlation_pairs"))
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
