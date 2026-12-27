"""Exported tables, the landing page, and the widest-gap page.

The page is checked a block at a time rather than by building one: a real
build reads the git-ignored ``data/``.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import polars as pl
import pytest

matplotlib.use("Agg")

from cell_mining import simulate
from cell_mining.config import settings
from cell_mining.reports import gap_partners
from cell_mining.reports.export import export_table
from cell_mining.reports.index import build_index

ROW = {
    "feature": "exp:TP53",
    "name": "TP53",
    "threshold": 0.0,
    "gap_frac": 0.4211,
    "eta2": 0.9312,
    "n_low": 9,
    "n_high": 50,
    "n_valid": 59,
}


@pytest.fixture
def docs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "docs_dir", tmp_path / "docs")
    return tmp_path / "docs"


def partners(*keys: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": list(keys),
            "type": [k.split(":")[0] for k in keys],
            "name": [k.split(":")[1] for k in keys],
            "r": [0.9] * len(keys),
            "n": [59] * len(keys),
        }
    )


def test_export_table_rounds_to_significant_figures(docs_dir: Path) -> None:
    """Decimal places would flatten a tiny p-value to zero."""
    out = export_table(pl.DataFrame({"r": [0.123456789], "p": [1.6e-37]}), "t", round_to=4)
    back = pl.read_csv(out)
    assert back["r"].item() == pytest.approx(0.1235)
    assert back["p"].item() == pytest.approx(1.6e-37)


def test_the_index_cards_a_page_by_its_heading_and_lead(docs_dir: Path) -> None:
    """A hand-built page must stay summarizable or it lands on the index blank."""
    docs_dir.mkdir(parents=True)
    (docs_dir / "a_page.html").write_text("<h1>A title</h1><p>A lead paragraph, long enough to be picked.</p>")
    body = build_index(docs_dir).read_text()
    assert "A title" in body and "A lead paragraph" in body


def test_binary_types_are_dropped_before_ranking() -> None:
    """A mutation call's gap is its whole range, so it would fill the list."""
    gaps = pl.DataFrame(
        {"feature": ["mut:A", "sim:B", "sim:C"], "type": ["mut", "sim", "sim"], "n_unique": [40, 40, 3]}
    )
    kept = gap_partners.continuous(gaps, simulate.dataset(), min_unique=10)
    assert kept.get_column("feature").to_list() == ["sim:B"], "mut by type, sim:C by cardinality"


def test_a_feature_with_no_partners_says_so_and_stays_shut() -> None:
    out = gap_partners.block(pl.DataFrame(), 3, ROW, partners(), expanded=False, min_abs_r=0.5)
    assert "no partners stored" in out
    assert " open>" not in out
    assert "<table" not in out


def test_a_feature_block_carries_its_table_and_one_panel_per_partner(tmp_path: Path) -> None:
    matrix, _ = simulate.to_matrix(simulate.correlation_scenarios())
    row = ROW | {"feature": "sim:corr_strong_pos_a"}
    keys = ("sim:corr_moderate_a", "sim:corr_moderate_b")
    out = gap_partners.block(matrix, 1, row, partners(*keys), expanded=True, min_abs_r=0.5, figures=tmp_path)

    assert out.count("<details") == 1, "everything for a feature is one block"
    assert out.startswith("<details id='f-sim-corr-strong-pos-a' open>")
    assert "<table" in out
    assert out.count("class='zoom'") == len(keys), "each panel enlarges on its own, not all together"
    assert sorted(p.name for p in tmp_path.glob("*.svg")) == [
        "f-sim-corr-strong-pos-a--f-sim-corr-moderate-a.svg",
        "f-sim-corr-strong-pos-a--f-sim-corr-moderate-b.svg",
    ]
    assert "data:image" not in out, "panels are files beside the page, not inlined"


def test_each_panel_gets_its_own_checkbox_id(tmp_path: Path) -> None:
    """One shared id would make every panel open at once."""
    matrix, _ = simulate.to_matrix(simulate.correlation_scenarios())
    row = ROW | {"feature": "sim:corr_strong_pos_a"}
    out = gap_partners.block(
        matrix,
        1,
        row,
        partners("sim:corr_moderate_a", "sim:corr_moderate_b"),
        expanded=True,
        min_abs_r=0.5,
        figures=tmp_path,
    )
    ids = re.findall(r"<input type='checkbox' class='zoom' id='([^']+)'", out)
    assert len(ids) == len(set(ids)) == 2


def test_partners_outside_the_matrix_are_counted_not_dropped_silently(tmp_path: Path) -> None:
    matrix, _ = simulate.to_matrix(simulate.correlation_scenarios())
    row = ROW | {"feature": "sim:corr_strong_pos_a"}
    out = gap_partners.block(
        matrix, 1, row, partners("sim:corr_moderate_a", "act:999"), expanded=False, min_abs_r=0.5, figures=tmp_path
    )
    assert "1 not plotted" in out


def test_the_summary_line_reads_as_one_sentence() -> None:
    line = gap_partners.summary(2, ROW, 4, 0.5)
    assert "2. <code>exp:TP53</code>" in line
    assert "gap_frac 0.421" in line and "eta2 0.931" in line
    assert "9 low / 50 high of 59 measured" in line
    assert "<b>4</b> partners at |r| &ge; 0.5" in line
    assert "<b>1</b> partner at" in gap_partners.summary(1, ROW, 1, 0.5), "singular"


def test_the_page_style_wires_the_zoom() -> None:
    """Lose either selector and clicking a figure does nothing."""
    assert ".zoom:checked + label" in gap_partners.STYLE
    assert "position: fixed" in gap_partners.STYLE
    assert "cursor: zoom-in" in gap_partners.STYLE


def test_the_index_reads_a_lead_paragraph_that_has_a_class(docs_dir: Path) -> None:
    """Pages written here style their lead, so the summarizer must allow attributes."""
    docs_dir.mkdir(parents=True)
    (docs_dir / "p.html").write_text(
        '<h1>T</h1><p class="lead">The styled lead, which is what the card should show.</p>'
        "<p>A later paragraph that should not win.</p>"
    )
    body = build_index(docs_dir).read_text()
    assert "The styled lead" in body
    assert "should not win" not in body
