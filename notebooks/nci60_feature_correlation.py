# %% [markdown]
# # NCI-60: correlation between features
#
# Pearson correlation between molecular features and drug activities across the
# NCI-60 cell lines. Two views:
#
# 1. **The matrix**, as a clustered heatmap of all selected features, plus a summary
#    of how often each pair of data types is strongly correlated.
# 2. **The ranking** of feature pairs by |r|.
#
# **Feature selection.** NCI-60 has ~330k features; a full matrix would need
# ~400 GB, so we keep, per data type, the most variable features that are measured
# in most cell lines (see the parameters below). The exome variants (`exo`) are
# skipped: they are sparse (most are measured in under 50 lines).
#
# **Missing values.** Each pair uses the cell lines measured for both features
# (pairwise-complete), and pairs sharing fewer than `MIN_N` lines are ignored.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from cell_mining import correlation, data

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)

# %% [markdown]
# ## Parameters

# %%
PACKAGE = "rcellminerData"
TYPES = [t for t in data.mol_types(PACKAGE) if t != "exo"] + ["act"]
TOP_VAR = 300  # most variable features kept per data type
MIN_VALID = 50  # feature must be measured in >= this many of the 60 lines
MIN_N = 40  # a pair must share >= this many lines
TOP_PAIRS = 50  # rows shown per ranking table

# Data type descriptions (rcellminer conventions)
TYPE_LABELS = {
    "exp": "mRNA expression (z-score)",
    "xai": "mRNA expression (Affy)",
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

# %% [markdown]
# ## Build the feature matrix

# %%
matrix, info = correlation.feature_matrix(
    PACKAGE, TYPES, min_valid=MIN_VALID, top_var=TOP_VAR
)
print(
    f"{len(matrix):,} features x {matrix.shape[1]} cell lines "
    f"-> {len(matrix) * (len(matrix) - 1) // 2:,} pairs"
)
info["type"].value_counts().rename("features").to_frame().assign(
    description=lambda d: d.index.map(TYPE_LABELS)
)

# %% [markdown]
# ## Correlation matrix

# %%
r, n = correlation.pearson(matrix, min_n=MIN_N)
order = correlation.cluster_order(r)
r_ord = r.loc[order, order]

types = list(dict.fromkeys(info["type"]))
palette = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[: len(types)]
type_codes = info.loc[order, "type"].map({t: i for i, t in enumerate(types)}).to_numpy()

fig = plt.figure(figsize=(12, 11))
ax_bar = fig.add_axes((0.06, 0.08, 0.015, 0.84))
ax = fig.add_axes((0.08, 0.08, 0.80, 0.84))
cax = fig.add_axes((0.90, 0.30, 0.015, 0.40))

ax_bar.imshow(
    type_codes[:, None],
    aspect="auto",
    cmap=ListedColormap(palette),
    interpolation="nearest",
)
ax_bar.set_axis_off()
im = ax.imshow(
    r_ord.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"
)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title(
    f"NCI-60 Pearson correlation, {len(order):,} features (hierarchically clustered)"
)
fig.colorbar(im, cax=cax, label="Pearson r")
handles = [plt.Rectangle((0, 0), 1, 1, color=palette[i]) for i in range(len(types))]
fig.legend(
    handles,
    types,
    loc="lower center",
    ncol=len(types),
    frameon=False,
    title="data type (left bar)",
)
plt.show()

# %% [markdown]
# ### Which data types correlate?
#
# Fraction of feature pairs with |r| >= 0.5 for each combination of data types.
# The diagonal compares a type with itself.

# %%
summary = correlation.type_summary(r, info, threshold=0.5)

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(summary.to_numpy(), cmap="viridis")
ax.set_xticks(range(len(summary)), summary.columns, rotation=90)
ax.set_yticks(range(len(summary)), summary.index)
for i in range(len(summary)):
    for j in range(len(summary)):
        ax.text(
            j,
            i,
            f"{summary.iat[i, j]:.0%}",
            ha="center",
            va="center",
            fontsize=7,
            color="white"
            if summary.iat[i, j] < summary.to_numpy().max() / 2
            else "black",
        )
fig.colorbar(im, ax=ax, label="fraction of pairs with |r| >= 0.5")
ax.set_title("Strong correlations between data types")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Distribution of r

# %%
iu = np.triu_indices(len(r), k=1)
vals = r.to_numpy()[iu]
vals = vals[~np.isnan(vals)]
cross = (info["type"].to_numpy()[iu[0]] != info["type"].to_numpy()[iu[1]])[
    ~np.isnan(r.to_numpy()[iu])
]

fig, ax = plt.subplots(figsize=(8, 4))
bins = np.linspace(-1, 1, 81).tolist()
ax.hist(vals[~cross], bins=bins, alpha=0.6, density=True, label="same data type")
ax.hist(vals[cross], bins=bins, alpha=0.6, density=True, label="different data types")
ax.set_xlabel("Pearson r")
ax.set_ylabel("density")
ax.legend()
ax.set_title(f"{len(vals):,} feature pairs")
plt.show()

# %% [markdown]
# ## Ranking of feature pairs
#
# Pairs ordered by |r|. `n` is the number of shared cell lines, `p` a two-sided
# t-test p-value. With ~10M pairs tested, only very small p-values are meaningful;
# a Bonferroni-style cutoff is roughly 0.05 / number of pairs.

# %%
pairs = correlation.top_pairs(r, n, info, top=200_000)
cols = ["feature_a", "name_a", "feature_b", "name_b", "r", "n", "p", "same_gene"]
fmt = {"r": "{:.3f}", "p": "{:.1e}"}
print(f"Bonferroni threshold: {0.05 / len(vals):.1e}")

# %% [markdown]
# ### All pairs
#
# The top is dominated by the same gene measured on different platforms
# (`same_gene`), e.g. `exp:X` vs `xsq:X`. This is expected and a useful sanity check.

# %%
pairs[cols].head(TOP_PAIRS).style.format(fmt).hide(axis="index")

# %% [markdown]
# ### Different data types, different features
#
# Excludes same-gene pairs: these are the potentially interesting relationships.

# %%
interesting = pairs[pairs["cross_type"] & ~pairs["same_gene"]]
interesting[cols[:-1]].head(TOP_PAIRS).style.format(fmt).hide(axis="index")

# %% [markdown]
# ### Drug activity vs molecular features
#
# Drug-feature pairs, i.e. molecular features that predict drug response.

# %%
drug = pairs[(pairs["type_a"] == "act") ^ (pairs["type_b"] == "act")]
drug[cols[:-1]].head(TOP_PAIRS).style.format(fmt).hide(axis="index")

# %% [markdown]
# ### Most correlated pairs per combination of data types

# %%
pairs.assign(
    types=lambda d: d[["type_a", "type_b"]].apply(
        lambda x: " / ".join(sorted(x)), axis=1
    )
)[lambda d: ~d["same_gene"]].groupby("types").head(1).set_index("types")[
    ["feature_a", "name_a", "feature_b", "name_b", "r", "n"]
].sort_values("r", key=abs, ascending=False).style.format(fmt)
