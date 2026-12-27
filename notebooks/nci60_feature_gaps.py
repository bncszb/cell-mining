# %% [markdown]
# # NCI-60: which features split the cell lines in two?
#
# Take one feature at a time, lay its values across the 60 cell lines out on a
# line, and look for the widest empty stretch. A gene silenced in some lines and
# not others leaves one wide gap; a smooth spread leaves many similar small ones.
#
# The measure is the gap as a fraction of the feature's full range:
#
# ```
# gap_frac = (widest interior gap) / (max - min)
# ```
#
# **Why divide by the range.** Features are measured in different units, so a
# raw gap is not comparable between them. Dividing by the range is the choice
# that needs no assumption about the shape of any distribution. The obvious
# alternatives are worse, measured over simulations at 60 cell lines:
#
# | condition | gap/range | gap/median gap | variance explained |
# |---|---|---|---|
# | no structure, gaussian | 0.058 | 6.2 | 0.654 |
# | no structure, lognormal | 0.068 | 17.7 | 0.680 |
# | no structure, uniform | 0.073 | 6.2 | 0.757 |
# | two clusters, sd 0.2 | 0.126 | 13.2 | 0.870 |
# | two clusters, sd 0.1 | 0.422 | 68.2 | 0.963 |
# | one far outlier | **0.020** | 6.3 | 0.375 |
#
# `gap/range` lands at 0.058–0.073 whatever the shape, so there is nothing to
# calibrate against; a real split moves it several-fold; and a lone outlier
# pushes it *down*, since the outlier stretches the range while the interior gap
# does not. Dividing by the median gap mostly measures skew — a plain lognormal
# scores higher than a genuine two-cluster split. Dividing by the standard
# deviation is circular, because a wide gap inflates the standard deviation.
#
# `MIN_GROUP` keeps at least a few cell lines on each side, so an edge outlier
# is never reported as a split. Everything is O(features x cell lines), so this
# runs over **every** feature with no subsetting.

# %%
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from cell_mining import datasets, db, distribution, ingest, matrices
from cell_mining.reports.export import datasette_url, export_json, export_table

pl.Config(set_tbl_rows=30, set_tbl_width_chars=170, set_fmt_str_lengths=38)

# %% [markdown]
# ## Parameters

# %%
DATASET = datasets.load()  # CELL_MINING_DATASET to override
PACKAGE = DATASET.package
MIN_VALID = 30  # feature must be measured in >= this many of the 60 lines
MIN_GROUP = 5  # smallest group either side of the gap
MIN_UNIQUE = 10  # distinct values required to count a feature as continuous
SHOW = 20  # rows per table
N_PROFILES = 12  # features drawn in the strip plot

# 'exo' is skipped: almost none of its features clear MIN_VALID.
TYPES = [t for t in DATASET.mol_types if t != "exo"] + ["act"]

# %%
engine = db.create()
loaded = ingest.ensure(DATASET, engine, types=TYPES)
print(f"ingested {sum(loaded.values()):,} rows across {len(loaded)} types" if loaded else "already in the store")

matrix, info = matrices.feature_matrix(DATASET, TYPES, eng=engine, min_valid=MIN_VALID)
print(f"{matrix.height:,} features x {len(matrices.cell_lines(matrix))} cell lines")

gaps = distribution.biggest_gap(matrix, info, min_group=MIN_GROUP, min_valid=MIN_VALID)
yardstick = distribution.expected_gap_frac(DATASET.n_lines, MIN_GROUP)
print(f"{gaps.height:,} of {matrix.height:,} features scored")
print("(the rest have no gap at all: every permitted split is between equal values)")
print(f"evenly spread values would give gap_frac ~ {yardstick:.3f}")

# %% [markdown]
# ## Features that are binary by construction
#
# Mutation calls and the curated `mda` indicators (p53 status, microsatellite
# instability, ...) take two values, so the gap *is* their whole range and
# `gap_frac` is exactly 1.0. They are a correctness check, not a finding, and
# are excluded from the rankings below.
#
# Most mutation calls never reach this table: when fewer than `MIN_GROUP` lines
# carry the mutation, every permitted split falls between equal values, so there
# is no gap at all and the feature is left unscored.

# %%
binary = gaps.filter(pl.col("n_unique") <= 2)
print(f"{binary.height:,} scored features take 2 or fewer distinct values")
print(f"all score gap_frac = 1.0: {bool((binary['gap_frac'] == 1.0).all())}")
binary.group_by("type", maintain_order=True).agg(features=pl.len()).sort("features", descending=True)

# %% [markdown]
# ## The ranking: continuous features with the widest gap

# %%
continuous = gaps.filter(pl.col("n_unique") >= MIN_UNIQUE)
print(f"{continuous.height:,} continuous features")
print(f"{(continuous['gap_frac'] >= 3 * yardstick).mean():.1%} have a gap at least 3x the evenly-spread reference")

COLS = [
    "feature",
    "name",
    "n_valid",
    "n_low",
    "n_high",
    "threshold",
    "gap",
    "span",
    "gap_frac",
    "eta2",
]
continuous.select(COLS).head(SHOW)

# %% [markdown]
# ### Balanced splits only
#
# Both groups holding at least a quarter of the measured lines, which is where a
# gap is most likely to mark a real subtype rather than a few unusual lines.

# %%
balanced = continuous.filter(pl.min_horizontal("n_low", "n_high") >= (pl.col("n_valid") / 4))
print(f"{balanced.height:,} features with both groups >= 25% of measured lines")
balanced.select(COLS).head(SHOW)

# %% [markdown]
# ## What the top features actually look like
#
# The check that matters. One lane per feature: every dot is a cell line,
# coloured by which side of the gap it falls on, dashed line in the gap. Values
# are scaled to each feature's own range, so a lane's gap width is its
# `gap_frac`.

# %%
top = balanced.head(N_PROFILES)
fig, ax = plt.subplots(figsize=(11, 0.5 * N_PROFILES + 1.5))
rng = np.random.default_rng(0)

for lane, row in enumerate(top.iter_rows(named=True)):
    values = matrices.feature_values(matrix, row["feature"])
    ok = np.isfinite(values)
    low, high = np.nanmin(values), np.nanmax(values)
    scaled = (values[ok] - low) / (high - low)
    cut = (row["threshold"] - low) / (high - low)
    ax.scatter(
        scaled,
        np.full(int(ok.sum()), lane) + rng.uniform(-0.16, 0.16, int(ok.sum())),
        c=np.where(scaled >= cut, "#c0392b", "#2c7fb8"),
        s=18,
        alpha=0.85,
        linewidths=0,
    )
    ax.plot([cut, cut], [lane - 0.35, lane + 0.35], "k--", lw=1)

ax.set_yticks(
    range(top.height),
    [f"{r['feature']}  (gap {r['gap_frac']:.2f}, {r['n_low']}/{r['n_high']})" for r in top.iter_rows(named=True)],
    fontsize=8,
)
ax.set_xlabel("value, scaled to the feature's range")
ax.set_title("Widest gaps among continuous features, both groups >= 25% of lines")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Export for interactive filtering
#
# Everything with a gap wider than evenly spread values would give, written to
# `docs/data/` and linked from the index page. Datasette Lite loads it straight
# from GitHub and gives faceted filtering and SQL in the browser.

# %%
scored = continuous.filter(pl.col("gap_frac") >= yardstick)
path = export_table(scored.drop("id", "span", "gap"), "nci60_feature_gaps")
print(f"{scored.height:,} rows -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
print(datasette_url("nci60_feature_gaps"))

# %% [markdown]
# ### Splits, for the gap explorer
#
# The table above gives the *size* of each group but not its membership, so two
# features' splits cannot be compared, and neither can a split be compared with
# a group of cell lines. `split_masks` adds that as a bitmask per feature, which
# is what [the gap explorer](nci60_gap_explorer.html) ranks on.
#
# The page ships every feature the CSV above does, and *opens* at twice the
# yardstick rather than filtering there. The difference matters: SLFN11, the
# best-known on/off gene in this panel, peaks at `gap_frac` 0.149 and would be
# missing from a file cut at 0.155. Its gap is narrow for the reason the top of
# this notebook gives — outliers stretch the range, not the gap — and `eta2`
# 0.85 shows the split is real. A cut that drops it is a cut that lies, so the
# floor stays low and the page's slider decides what to show.

# %%
EXPLORER_DEFAULT_GAP = 2 * yardstick

masks = distribution.split_masks(matrix, scored)

# Keyed by name, not zipped: the masks are indexed by the matrix's column order,
# which the samples table does not have to match.
samples = ingest.read_samples(DATASET)
tissue = dict(zip(samples["Name"], samples["OncoTree1"], strict=True))

payload = {
    "cell_lines": [{"name": c, "tissue": tissue.get(c) or "Unknown"} for c in matrices.cell_lines(matrix)],
    "min_gap_frac": yardstick,
    "default_gap_frac": EXPLORER_DEFAULT_GAP,
    # No "type": it is the feature id's prefix. No "name" when it repeats the id,
    # which is every molecular feature; only drugs carry one. Both to keep the
    # file a third smaller, since the page downloads all of it.
    "columns": ["feature", "name", "n_valid", "n_low", "gap_frac", "eta2", "low", "valid"],
    "rows": scored.join(masks, on="feature", how="left")
    .with_columns(pl.when(pl.col("name") == pl.col("id")).then(pl.lit("")).otherwise(pl.col("name")).alias("name"))
    .select("feature", "name", "n_valid", "n_low", "gap_frac", "eta2", "low", "valid")
    .with_columns(pl.col("gap_frac", "eta2").round(4))
    .rows(),
}
path = export_json(payload, "nci60_gap_explorer")
print(f"{scored.height:,} features -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
print(f"the page opens at gap_frac >= {EXPLORER_DEFAULT_GAP:.3f}, floor {yardstick:.3f}")

# %% [markdown]
# ## Which data types have gaps at all?
#
# Platforms measuring presence or absence (methylation, histone marks) should
# show more two-group structure than continuously varying ones.

# %%
by_type = (
    continuous.group_by("type", maintain_order=True)
    .agg(
        features=pl.len(),
        median_gap_frac=pl.col("gap_frac").median(),
        frac_over_3x=(pl.col("gap_frac") >= 3 * yardstick).mean(),
        median_balance=(pl.min_horizontal("n_low", "n_high") / pl.col("n_valid")).median(),
    )
    .sort("frac_over_3x", descending=True)
)
by_type

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].hist(continuous["gap_frac"].to_numpy(), bins=80, color="steelblue")
axes[0].axvline(yardstick, color="crimson", ls="--", lw=1, label=f"evenly spread ({yardstick:.3f})")
axes[0].set_xlabel("gap_frac (widest gap / range)")
axes[0].set_ylabel("features")
axes[0].set_yscale("log")
axes[0].set_title(f"All {continuous.height:,} continuous features")
axes[0].legend(fontsize=8)

sample = continuous.sample(min(continuous.height, 20_000), seed=0)
balance = sample.select(pl.min_horizontal("n_low", "n_high") / pl.col("n_valid")).to_series().to_numpy()
axes[1].scatter(balance, sample["gap_frac"].to_numpy(), s=4, alpha=0.2, linewidths=0)
axes[1].axhline(yardstick, color="crimson", ls="--", lw=1)
axes[1].set_xlabel("balance: smaller group / measured lines")
axes[1].set_ylabel("gap_frac")
axes[1].set_title("Wide gaps are mostly lopsided splits (sampled)")

plt.tight_layout()
plt.show()

# %% [markdown]
# The right-hand panel is the thing to keep in mind when reading the ranking:
# the widest gaps tend to sit at lopsided splits, because it takes fewer cell
# lines to leave a wide empty stretch. The balanced table above is the stricter,
# more interesting view.
