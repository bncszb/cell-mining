"""Matplotlib figures for the pages. Getting one into HTML is :mod:`markup`.

Needs matplotlib, which is a dev dependency: only reports and tests import it,
nothing in the analysis path does.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from cell_mining import matrices

#: Low group, high group. Two hues *and* two markers, so the split is never
#: carried by colour alone.
LOW, HIGH = "#e8710a", "#1f6feb"
LOW_MARKER, HIGH_MARKER = "^", "o"

#: Inches a panel is drawn at. It is written as SVG and scales losslessly, so
#: this does not set how sharp it can get -- it sets how large the text is
#: *relative to* the plot, and that is fixed for both views, because one file
#: is both the thumbnail and the enlargement. Small enough that the title still
#: reads in the grid; the enlargement then has generous labels, which is the
#: right way round.
PANEL = 1.9


def save(fig: Figure, path: Path) -> Path:
    """Write a figure as SVG and clear it, so a long loop leaks nothing.

    SVG because a panel is shown small and enlarged on click: a raster would
    have to carry full-screen pixels at thumbnail size to survive that.

    Text is left to the reader's fonts (``svg.fonttype``) rather than drawn as
    glyph outlines, which halves the file.

    An unchanged panel has to write an identical file, or every rebuild is a
    diff over hundreds of them. Two things otherwise vary per save: the date,
    dropped from the metadata, and the ids matplotlib gives its markers and
    clip paths, which are random unless salted. The salt is the file name, so
    ids stay unique between panels and stable for any one of them.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": path.name}):
        fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    fig.clear()
    plt.close(fig)
    return path


def panel(
    matrix: pl.DataFrame,
    feature: str,
    partner: dict,
    *,
    threshold: float | None = None,
    size: float = PANEL,
) -> Figure | None:
    """One scatter: the feature across, one partner up.

    What it is for is telling a correlation worth having from one that is
    arithmetic. Two features that split the panel in the same place correlate
    strongly without covarying *within* either group, and that reads as two
    clouds with empty space between them; a single far point carrying r reads
    as one dot away from a shapeless cluster. Neither is visible in r.

    Args:
        partner: a row of :func:`cell_mining.db.partners`.
        threshold: the feature's gap threshold, drawn as a vertical line and
            used to colour the points, so a partner that splits at the same
            place is obvious.

    Returns:
        None if the matrix is missing either feature. It is filtered and the
        stored pairs are not, so they do disagree.
    """
    have = set(matrix.get_column(matrices.FEATURE))
    if feature not in have or partner["feature"] not in have:
        return None

    x = matrices.feature_values(matrix, feature)
    y = matrices.feature_values(matrix, partner["feature"])
    both = np.isfinite(x) & np.isfinite(y)
    low = x < threshold if threshold is not None else np.zeros_like(x, dtype=bool)

    fig, ax = plt.subplots(figsize=(size, size * 0.86))
    for mask, colour, marker in ((low, LOW, LOW_MARKER), (~low, HIGH, HIGH_MARKER)):
        keep = both & mask
        ax.scatter(x[keep], y[keep], s=13, c=colour, marker=marker, linewidths=0, alpha=0.85)
    if threshold is not None:
        ax.axvline(threshold, color="#9a9a94", lw=0.9, ls="--", zorder=0)

    ax.set_title(f"{partner['feature']}\nr = {partner['r']:+.2f}   n = {partner['n']}", fontsize=8, linespacing=1.3)
    ax.set_xlabel(feature, fontsize=7.5)
    # Tick count is chosen for the drawn size, which is small here, so it is
    # pinned: the default leaves two y ticks, which reads as no scale at all.
    ax.locator_params(axis="both", nbins=4)
    ax.tick_params(labelsize=6.5, length=2.5, pad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig
