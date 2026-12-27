"""Figures, and the HTML that carries them into a notebook's output.

Needs matplotlib, which is a dev dependency: notebooks and tests import this,
nothing in the analysis path does.
"""

from __future__ import annotations

import base64
import html
import io

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from cell_mining import matrices

#: Low group, high group. Two hues *and* two markers, so the split is never
#: carried by colour alone.
LOW, HIGH = "#e8710a", "#1f6feb"
LOW_MARKER, HIGH_MARKER = "^", "o"

#: Inches per scatter panel. Small enough to scan a row of them at a glance.
PANEL = 1.65


def png_src(fig: Figure, *, dpi: int = 110) -> str:
    """A figure as a ``data:`` URI, closing it so a long loop leaks nothing."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    fig.clear()
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def figure_img(fig: Figure, alt: str, *, dpi: int = 110) -> str:
    """A figure as an ``<img>``, with alt text nbconvert would otherwise warn about."""
    return f'<img alt="{html.escape(alt)}" src="{png_src(fig, dpi=dpi)}">'


def collapsible(summary: str, body: str, *, expanded: bool = False) -> str:
    """One ``<details>`` block.

    Everything shown must be in a single string: nbconvert closes any tag an
    output leaves open, so a ``<details>`` split across two ``display`` calls
    ends up empty with its body outside.
    """
    return f"<details{' open' if expanded else ''}><summary>{summary}</summary>{body}</details>"


def partner_scatters(
    matrix: pl.DataFrame,
    feature: str,
    partners: pl.DataFrame,
    *,
    threshold: float | None = None,
    ncols: int = 5,
    panel: float = PANEL,
) -> tuple[Figure | None, list[str]]:
    """One small scatter per partner: the feature across, the partner up.

    What the panels are for is telling a correlation worth having from one that
    is arithmetic. Two features that both split the panel in the same place
    correlate strongly without covarying *within* either group, and that reads
    as two clouds with empty space between them; a single far point carrying r
    reads as one dot away from a shapeless cluster. Neither is visible in r.

    Args:
        threshold: the feature's gap threshold, drawn as a vertical line and
            used to colour the points, so a partner that splits at the same
            place is obvious.

    Returns:
        (figure, keys plotted). The figure is None when the matrix holds none
        of the partners; ``keys`` is then empty. Partners missing from the
        matrix are skipped, since it is filtered and the stored pairs are not.
    """
    have = set(matrix.get_column(matrices.FEATURE))
    rows = [r for r in partners.iter_rows(named=True) if r["feature"] in have]
    if feature not in have or not rows:
        return None, []

    x = matrices.feature_values(matrix, feature)
    low = x < threshold if threshold is not None else np.zeros_like(x, dtype=bool)

    ncols = max(1, min(ncols, len(rows)))
    nrows = -(-len(rows) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel * ncols, panel * nrows), squeeze=False)

    for ax, row in zip(axes.flat, rows, strict=False):
        y = matrices.feature_values(matrix, row["feature"])
        both = np.isfinite(x) & np.isfinite(y)
        for mask, colour, marker in ((low, LOW, LOW_MARKER), (~low, HIGH, HIGH_MARKER)):
            keep = both & mask
            ax.scatter(x[keep], y[keep], s=11, c=colour, marker=marker, linewidths=0, alpha=0.85)
        if threshold is not None:
            ax.axvline(threshold, color="#9a9a94", lw=0.8, ls="--", zorder=0)
        ax.set_title(f"{row['feature']}\nr = {row['r']:+.2f}  n = {row['n']}", fontsize=7, linespacing=1.3)
        ax.tick_params(labelsize=6, length=2, pad=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for ax in axes.flat[len(rows) :]:
        ax.set_visible(False)

    fig.supxlabel(feature, fontsize=7.5)
    fig.tight_layout(h_pad=1.4, w_pad=0.8)
    return fig, [r["feature"] for r in rows]
