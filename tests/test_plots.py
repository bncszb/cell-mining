"""The diagnostic panels, and the HTML that carries them into a notebook."""

from __future__ import annotations

import matplotlib
import numpy as np
import polars as pl
import pytest

matplotlib.use("Agg")  # before pyplot is imported, so no test opens a window

from cell_mining import matrices, plots, simulate


@pytest.fixture
def matrix() -> pl.DataFrame:
    m, _ = simulate.to_matrix(simulate.correlation_scenarios())
    return m


def partners(*keys: str) -> pl.DataFrame:
    return pl.DataFrame(
        {"feature": list(keys), "type": ["sim"] * len(keys), "name": list(keys), "r": [0.9] * len(keys)},
        schema_overrides={"r": pl.Float64},
    ).with_columns(n=pl.lit(60, pl.Int64))


def test_one_panel_per_partner(matrix: pl.DataFrame) -> None:
    keys = ["sim:corr_moderate_a", "sim:corr_moderate_b"]
    fig, plotted = plots.partner_scatters(matrix, "sim:corr_strong_pos_a", partners(*keys))
    assert plotted == keys
    assert fig is not None
    assert sum(ax.get_visible() for ax in fig.axes) == len(keys)


def test_partners_outside_the_matrix_are_skipped(matrix: pl.DataFrame) -> None:
    """The matrix is filtered and the stored pairs are not, so they disagree."""
    fig, plotted = plots.partner_scatters(matrix, "sim:corr_strong_pos_a", partners("sim:corr_moderate_a", "nope:X"))
    assert plotted == ["sim:corr_moderate_a"]
    assert fig is not None


def test_no_figure_when_nothing_can_be_plotted(matrix: pl.DataFrame) -> None:
    assert plots.partner_scatters(matrix, "sim:corr_strong_pos_a", partners("nope:X")) == (None, [])
    assert plots.partner_scatters(matrix, "nope:X", partners("sim:corr_moderate_a")) == (None, [])


def test_the_threshold_splits_the_points_and_is_drawn(matrix: pl.DataFrame) -> None:
    """Every measured line is drawn once, in the group its value puts it in."""
    key = "sim:corr_strong_pos_a"
    x = matrices.feature_values(matrix, key)
    fig, _ = plots.partner_scatters(matrix, key, partners("sim:corr_moderate_a"), threshold=float(np.nanmedian(x)))
    assert fig is not None
    ax = fig.axes[0]
    assert any(line.get_linestyle() == "--" for line in ax.lines), "the threshold line is missing"

    drawn = sorted(np.asarray(c.get_offsets()).shape[0] for c in ax.collections)
    assert len(drawn) == 2, "one scatter per group"
    assert min(drawn) > 0, "the median should leave both groups populated"
    assert sum(drawn) == int(np.isfinite(x).sum()), "every measured line is drawn exactly once"


def test_figure_img_carries_alt_text_and_a_data_uri(matrix: pl.DataFrame) -> None:
    """nbconvert warns about an image with no alt text, and a reader needs one."""
    fig, _ = plots.partner_scatters(matrix, "sim:corr_strong_pos_a", partners("sim:corr_moderate_a"))
    assert fig is not None
    img = plots.figure_img(fig, 'two & "three"')
    assert img.startswith('<img alt="two &amp; &quot;three&quot;" src="data:image/png;base64,')
    assert img.endswith('">')


def test_collapsible_keeps_the_body_inside() -> None:
    """A details split across two outputs loses its body; this one cannot."""
    assert plots.collapsible("s", "<p>b</p>") == "<details><summary>s</summary><p>b</p></details>"
    assert plots.collapsible("s", "", expanded=True).startswith("<details open>")
