"""The diagnostic scatter panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
import pytest

matplotlib.use("Agg")  # before pyplot is imported, so no test opens a window

from matplotlib.figure import Figure

from cell_mining import matrices, simulate
from cell_mining.reports import plots

KEY = "sim:corr_strong_pos_a"


@pytest.fixture
def matrix() -> pl.DataFrame:
    m, _ = simulate.to_matrix(simulate.correlation_scenarios())
    return m


def partner(key: str = "sim:corr_moderate_a") -> dict:
    return {"feature": key, "r": 0.9, "n": 60}


def a_panel(matrix: pl.DataFrame, key: str = "sim:corr_moderate_a") -> Figure:
    """A panel that must exist; the None case has its own test."""
    fig = plots.panel(matrix, KEY, partner(key))
    assert fig is not None
    return fig


def test_a_panel_is_one_scatter(matrix: pl.DataFrame) -> None:
    fig = plots.panel(matrix, KEY, partner())
    assert fig is not None
    assert len(fig.axes) == 1, "one partner, one axes: each enlarges on its own"


def test_no_panel_when_either_feature_is_missing(matrix: pl.DataFrame) -> None:
    """The matrix is filtered and the stored pairs are not, so they disagree."""
    assert plots.panel(matrix, KEY, partner("nope:X")) is None
    assert plots.panel(matrix, "nope:X", partner()) is None


def test_the_threshold_splits_the_points_and_is_drawn(matrix: pl.DataFrame) -> None:
    """Every measured line is drawn once, in the group its value puts it in."""
    x = matrices.feature_values(matrix, KEY)
    fig = plots.panel(matrix, KEY, partner(), threshold=float(np.nanmedian(x)))
    assert fig is not None
    ax = fig.axes[0]
    assert any(line.get_linestyle() == "--" for line in ax.lines), "the threshold line is missing"

    drawn = sorted(np.asarray(c.get_offsets()).shape[0] for c in ax.collections)
    assert len(drawn) == 2, "one scatter per group"
    assert min(drawn) > 0, "the median should leave both groups populated"
    assert sum(drawn) == int(np.isfinite(x).sum()), "every measured line is drawn exactly once"


def test_the_panel_is_titled_with_the_partner_and_its_r(matrix: pl.DataFrame) -> None:
    fig = plots.panel(matrix, KEY, partner())
    assert fig is not None
    assert "sim:corr_moderate_a" in fig.axes[0].get_title()
    assert "+0.90" in fig.axes[0].get_title()
    assert fig.axes[0].get_xlabel() == KEY


def test_save_writes_svg_into_a_folder_it_creates(matrix: pl.DataFrame, tmp_path: Path) -> None:
    out = plots.save(a_panel(matrix), tmp_path / "deep" / "p.svg")
    assert "<svg" in out.read_text()


def test_save_is_reproducible(matrix: pl.DataFrame, tmp_path: Path) -> None:
    """An unchanged panel must write an identical file, or every rebuild is a diff."""
    first = plots.save(a_panel(matrix), tmp_path / "1" / "p.svg").read_bytes()
    second = plots.save(a_panel(matrix), tmp_path / "2" / "p.svg").read_bytes()
    assert first == second


def test_two_panels_do_not_share_element_ids(matrix: pl.DataFrame, tmp_path: Path) -> None:
    """Ids are salted by file name, so they stay unique if ever inlined together."""
    import re

    def ids(name: str, key: str) -> set[str]:
        body = plots.save(a_panel(matrix, key), tmp_path / name).read_text()
        return set(re.findall(r'id="([a-z][0-9a-f]{8,})"', body))

    a, b = ids("a.svg", "sim:corr_moderate_a"), ids("b.svg", "sim:corr_moderate_b")
    assert a and b
    assert not (a & b)


def test_save_leaves_text_to_the_reader_s_fonts(matrix: pl.DataFrame, tmp_path: Path) -> None:
    """Outlined glyphs double the file for no gain at this size."""
    body = plots.save(a_panel(matrix), tmp_path / "p.svg").read_text()
    assert "sim:corr_moderate_a" in body, "the title should be real text, not glyph paths"
