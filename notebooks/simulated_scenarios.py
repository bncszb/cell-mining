# %% [markdown]
# # Simulated scenarios: what each signal looks like
#
# The scenarios in `cell_mining.simulate` are the fixtures the tests in
# `tests/` run on. Each has 60 cell lines (the NCI-60 size) and a fixed seed.
# This notebook draws every one of them, so you can check by eye that a fixture
# looks like what its test claims.
#
# - **Correlation**: pairs with an exactly planted Pearson r, plus one pair
#   whose r comes from a single outlier.
# - **Gap**: single features that do or do not split the lines in two, with
#   the split `distribution.biggest_gap` reports.
# - **Synthetic lethality**: gene pairs where lines that have lost both genes
#   are missing, drawn on the raw scale and on ranks.
#
# No real data is used: every point on this page is simulated.

# %%
import matplotlib.pyplot as plt
import numpy as np

from cell_mining import distribution, simulate

POINT = "#257de0"  # every simulated cell line
HIGHLIGHT = "#f47230"  # lines that matter for the signal: split groups, corner lines
GUIDE = "#666666"  # thresholds, planted boundaries
Q = 0.25  # rank-corner size, as in tests/test_lethality.py

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10})


def ranks(x: np.ndarray) -> np.ndarray:
    return (np.argsort(np.argsort(x)) + 0.5) / len(x)


def describe(scenarios: list[simulate.Scenario]) -> None:
    for s in scenarios:
        print(f"{s.name:20s} {s.description}")


# %% [markdown]
# ## Correlation
#
# The first four have an exactly planted r. `corr_outlier` is a trap: the 59
# lines on the left are unrelated (r = 0), and one line far out on both axes
# lifts Pearson r to about 0.7. A rank correlation would not be fooled.

# %%
corr = simulate.correlation_scenarios()
describe(corr)

fig, axes = plt.subplots(1, len(corr), figsize=(3.2 * len(corr), 3.3), constrained_layout=True)
for ax, s in zip(axes, corr, strict=True):
    a, b = s.values
    ax.scatter(a, b, s=18, color=POINT, edgecolor="white", linewidth=0.5)
    ax.set_title(f"{s.name}\nPearson r = {np.corrcoef(s.values)[0, 1]:+.2f}")
    ax.set_xlabel("feature a")
axes[0].set_ylabel("feature b")
fig.suptitle("Correlation scenarios (simulated, n = 60)", fontsize=11)
plt.show()

# %% [markdown]
# ## Gap
#
# Each row is one feature: a strip of its 60 values, with the split
# `biggest_gap` reports (orange is the lower group, dashed line the threshold).
# `gap_none` and `gap_edge_outlier` should show a small, uninteresting split.
# In `gap_edge_outlier` the outlier at 14 is *not* the split, because
# `min_group` asks for at least 5 lines on each side.

# %%
gap = simulate.gap_scenarios()
describe(gap)

matrix, info = simulate.to_matrix(gap)
found = {r["feature"]: r for r in distribution.biggest_gap(matrix, info).iter_rows(named=True)}
yardstick = distribution.expected_gap_frac(simulate.N, 5)

rng = np.random.default_rng(0)  # vertical jitter only, so overlapping points stay visible
fig, axes = plt.subplots(len(gap), 1, figsize=(9, 1.5 * len(gap)), constrained_layout=True, sharex=True)
for ax, s in zip(axes, gap, strict=True):
    v = s.values[0]
    g = found[s.features[0]]
    low = v < g["threshold"]
    jitter = rng.uniform(-0.3, 0.3, len(v))
    ax.scatter(v[~low], jitter[~low], s=18, color=POINT, edgecolor="white", linewidth=0.5)
    ax.scatter(v[low], jitter[low], s=18, color=HIGHLIGHT, edgecolor="white", linewidth=0.5)
    ax.axvline(g["threshold"], color=GUIDE, ls="--", lw=1)
    ax.set_yticks([])
    ax.set_ylim(-0.6, 0.6)
    ax.spines["left"].set_visible(False)
    ax.set_title(
        f"{s.name}: n_low = {g['n_low']}, n_high = {g['n_high']}, "
        f"gap_frac = {g['gap_frac']:.3f} (no-structure yardstick {yardstick:.3f})",
        loc="left",
    )
axes[-1].set_xlabel("value")
fig.suptitle("Gap scenarios (simulated, n = 60)", fontsize=11)
plt.show()

# %% [markdown]
# ## Synthetic lethality
#
# **Top row, raw scale.** Each gene is lost (values 0–3) in about a third of
# the lines and expressed (around 7) in the rest. The gray box is "both lost";
# the gray curve is `a * b = 8`, where survival drops in `sl_soft`.
#
# - `sl_hard`: the box is empty, the clean case.
# - `sl_soft`: the empty region has a hyperbola edge. A line can lose most of
#   one gene if the other is high.
# - `sl_none`: same loss rates, nobody dies, so the box is filled.
# - `sl_anticorrelated`: the box is empty too, but only because the genes are
#   strongly anti-correlated.
#
# **Bottom row, ranks.** This is the scale a detector works on, since raw
# scales differ between features. The orange square is the lowest quarter on
# both genes; under independence it holds 60 × 0.25² = 3.75 lines. The
# opposite corner (top right) is the control: lethality empties only low/low,
# while anti-correlation empties both. The dotted curve is the rank hyperbola
# `u * v = 0.05`, drawn to show why it is the wrong region on ranks: lines with
# one gene lost lie along the axes, inside the curve, so the curve stays full
# even when the corner is empty.

# %%
sl = simulate.lethality_scenarios()
describe(sl)

c = simulate.LETHAL_PRODUCT
lost = simulate.LOST_MAX
expected = simulate.N * Q**2
grid = np.linspace(0.05, 1, 200)
hx = np.linspace(c / 11, 11, 300)

fig, axes = plt.subplots(2, len(sl), figsize=(3.2 * len(sl), 6.6), constrained_layout=True)
for j, s in enumerate(sl):
    a, b = s.values

    ax = axes[0, j]
    both_lost = (a < lost) & (b < lost)
    ax.add_patch(plt.Rectangle((0, 0), lost, lost, facecolor=GUIDE, alpha=0.12, edgecolor="none"))
    ax.plot(hx, c / hx, color=GUIDE, lw=1)
    ax.scatter(a[~both_lost], b[~both_lost], s=18, color=POINT, edgecolor="white", linewidth=0.5)
    ax.scatter(a[both_lost], b[both_lost], s=18, color=HIGHLIGHT, edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 11)
    ax.set_title(f"{s.name}\nboth lost: {both_lost.sum()}, Pearson r = {np.corrcoef(s.values)[0, 1]:+.2f}")
    ax.set_xlabel("gene a (raw)")

    ax = axes[1, j]
    u, v = ranks(a), ranks(b)
    low = (u < Q) & (v < Q)
    high = (u > 1 - Q) & (v > 1 - Q)
    ax.add_patch(plt.Rectangle((0, 0), Q, Q, facecolor=HIGHLIGHT, alpha=0.15, edgecolor="none"))
    ax.add_patch(plt.Rectangle((1 - Q, 1 - Q), Q, Q, facecolor=GUIDE, alpha=0.12, edgecolor="none"))
    ax.plot(grid, np.clip(0.05 / grid, 0, 1), color=GUIDE, lw=1, ls=":")
    ax.scatter(u, v, s=18, color=POINT, edgecolor="white", linewidth=0.5)
    ax.scatter(u[low], v[low], s=18, color=HIGHLIGHT, edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(f"low/low {low.sum()}, high/high {high.sum()}\n(expected {expected:.2f} each)")
    ax.set_xlabel("gene a (rank)")
axes[0, 0].set_ylabel("gene b (raw)")
axes[1, 0].set_ylabel("gene b (rank)")
fig.suptitle("Synthetic-lethality scenarios (simulated, n = 60)", fontsize=11)
plt.show()

# %% [markdown]
# **How strong is this at n = 60?** For `sl_hard`, the low/low corner holds 0
# lines where 3.75 are expected. Taking the count as Poisson, that is
# p ≈ e^-3.75 ≈ 0.02: a clean simulated signal is only just visible for one
# pair, and nowhere near surviving a search over many pairs. This is why a real
# search has to limit itself to candidate pairs, or use the larger panels.
