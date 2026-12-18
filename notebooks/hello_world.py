# %% [markdown]
# # Hello, CellMiner
#
# Example notebook in jupytext "percent" format: a plain `.py` file where
# `# %%` starts a code cell and `# %% [markdown]` starts a markdown cell.
#
# - Run cells interactively in VS Code / PyCharm (Shift+Enter, or "Run Cell").
# - Run the whole file as a script: `uv run python notebooks/hello_world.py`
# - Render to an HTML report in `docs/`: `just report hello_world`
#
# Reusable code lives in `src/cell_mining/` and is imported here; keep notebooks
# for the experiment itself.

# %%
print("Hello, world!")

# %% [markdown]
# ## Load data
#
# `cell_mining.data` reads the CSVs written by `scripts/export_cellminer.R`
# (run `just export` first if `data/` is empty). Matrices are features × cell lines.

# %%
from cell_mining import data

print("Exported packages:", data.packages())
print("NCI-60 molecular data types:", data.mol_types("rcellminerData"))

# %%
exp = data.mol(
    "rcellminerData", "exp"
)  # gene expression (z-scores), genes × cell lines
act = data.drug_activity(
    "rcellminerData"
)  # drug activity -log10(GI50), drugs (NSC) × cell lines
samples = data.samples("rcellminerData")  # one row per cell line

exp.shape, act.shape, samples.shape

# %%
# The last expression of a cell is displayed, like in Jupyter.
samples[["Name", "TissueType", "OncoTree1"]].head()

# %% [markdown]
# ## A classic example: SLFN11 expression vs topotecan activity
#
# SLFN11 is a well-known predictor of response to DNA-damaging drugs such as
# topotecan (NSC 609699). Cell lines with high SLFN11 expression tend to be
# more sensitive.

# %%
import matplotlib.pyplot as plt

gene, nsc = "SLFN11", "609699"
x = exp.loc[gene]
y = act.loc[nsc]
r = x.corr(y)  # Pearson, pairwise complete (NaNs dropped)

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(x, y, s=20, alpha=0.7)
ax.set_xlabel(f"{gene} expression (z-score)")
ax.set_ylabel("Topotecan activity, -log10(GI50)")
ax.set_title(f"NCI-60: {gene} vs topotecan (r = {r:.2f})")
plt.show()
