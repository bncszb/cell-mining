"""Exported tables, the landing page, and the widest-gap page.

Mostly checked a block at a time, plus one whole build against a store the
fixture fills, which is what proves the page needs no export to rebuild.
"""

from __future__ import annotations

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


def test_a_feature_with_no_partners_cannot_be_opened_at_all() -> None:
    """An empty <details> still offers a marker and a cursor and then does
    nothing when clicked, so there is no disclosure to offer."""
    out = gap_partners.block(pl.DataFrame(), 3, ROW, partners(), min_abs_r=0.7, plotted=set())
    assert "no partners stored" in out
    assert "<details" not in out and "<summary" not in out
    assert out.startswith("<div class='flat'")
    assert "<table" not in out


def test_a_feature_block_carries_its_table_and_one_panel_per_partner() -> None:
    matrix, _ = simulate.to_matrix(simulate.correlation_scenarios())
    row = ROW | {"feature": "sim:corr_strong_pos_a"}
    keys = ("sim:corr_moderate_a", "sim:corr_moderate_b")
    out = gap_partners.block(matrix, 1, row, partners(*keys), min_abs_r=0.7, plotted=set())

    assert out.count("<details") == 1, "everything for a feature is one block"
    assert out.startswith("<details id='f-sim-corr-strong-pos-a' open>")
    assert "<table" in out
    assert out.count("class='cm-panel'") == len(keys), "one panel per partner"
    for key in keys:
        assert f'data-y="{key}"' in out
    assert "<img" not in out and "data:image" not in out, "panels are drawn, not shipped"


def test_a_block_collects_the_features_its_panels_need() -> None:
    """The page carries values for exactly what it draws, so the set the block
    fills is what decides the payload's size."""
    matrix, _ = simulate.to_matrix(simulate.correlation_scenarios())
    row = ROW | {"feature": "sim:corr_strong_pos_a"}
    plotted: set[str] = set()
    gap_partners.block(
        matrix,
        1,
        row,
        partners("sim:corr_moderate_a", "act:999"),
        min_abs_r=0.7,
        plotted=plotted,
    )
    assert plotted == {"sim:corr_strong_pos_a", "sim:corr_moderate_a"}, "act:999 is not in the matrix"


def test_partners_outside_the_matrix_are_counted_not_dropped_silently(tmp_path: Path) -> None:
    matrix, _ = simulate.to_matrix(simulate.correlation_scenarios())
    row = ROW | {"feature": "sim:corr_strong_pos_a"}
    out = gap_partners.block(
        matrix,
        1,
        row,
        partners("sim:corr_moderate_a", "act:999"),
        min_abs_r=0.7,
        plotted=set(),
    )
    assert "1 not plotted" in out


def test_the_summary_line_reads_as_one_sentence() -> None:
    line = gap_partners.summary(2, ROW, 4, 0.7)
    assert "2. <code>" in line and ">exp:TP53</a></code>" in line, "the key is a link to the gene"
    assert "gap_frac 0.421" in line and "eta2 0.931" in line
    assert "9 low / 50 high of 59 measured" in line
    assert "<b>4</b> partners at |r| &ge; 0.7" in line
    assert "<b>1</b> partner at" in gap_partners.summary(1, ROW, 1, 0.5), "singular"


def test_the_page_style_covers_both_sizes_of_panel() -> None:
    """Both are drawn by the script, so both need their rules on the page."""
    assert ".cm-panel" in gap_partners.STYLE, "the grid"
    assert ".cm-thumb" in gap_partners.STYLE, "what is drawn into it"
    assert ".cm-viewer" in gap_partners.STYLE, "the enlargement"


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


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A store holding the gap scenarios, built without touching an export.

    ``settings.data_dir`` points at an empty directory, so anything that
    reached for ``data/`` would fail rather than quietly succeed.
    """
    from cell_mining import correlation, db, matrices

    monkeypatch.setattr(settings, "data_dir", tmp_path / "empty")

    dataset = simulate.dataset()
    # Both sets: the gap scenarios give the page something to rank, the
    # correlation ones give the top of that ranking partners to plot.
    matrix, info = simulate.to_matrix(simulate.gap_scenarios() + simulate.correlation_scenarios())
    lines = [c for c in matrix.columns if c != matrices.FEATURE]

    eng = db.create(where="sqlite://")
    db.record_dataset(dataset, eng)
    with db.session(eng) as s:
        s.add_all(db.CellLine(package=dataset.package, name=name, tissue=f"T{i % 3}") for i, name in enumerate(lines))

    # A stored matrix keys rows by bare id, as the export does; the "sim:"
    # prefix is what feature_matrix puts back when it stacks the types.
    stored = matrix.with_columns(pl.col(matrices.FEATURE).str.strip_prefix("sim:"))
    table = db.matrix_table(dataset, "sim", lines)
    with eng.begin() as conn:
        table.create(conn)
    db.insert_rows(eng, table.name, [matrices.FEATURE, *lines], stored.rows())

    with db.session(eng) as s:
        s.add_all(
            db.Feature(package=dataset.package, key=r["feature"], type=r["type"], gene=r["id"], name=r["name"])
            for r in info.iter_rows(named=True)
        )
    pairs, _ = correlation.rank_pairs(matrix, info, top=200, min_abs_r=0.5, min_n=30)
    db.load_correlations(pairs, dataset, eng)
    return eng


def test_the_page_builds_from_the_store_alone(store, docs_dir: Path) -> None:
    """The store is the source of truth: hand someone the database and the
    page rebuilds, with no export on disk to read a manifest out of."""
    out = gap_partners.build_page(simulate.dataset(), store, docs_dir, top_gaps=5, top_partners=3)

    assert out == docs_dir / "gap_partners.html"
    page = out.read_text()
    assert "<details" in page
    assert "class='cm-panel'" in page
    assert not list(docs_dir.rglob("*.svg")), "nothing is written beside the page"
    assert not settings.data_dir.exists(), "nothing reached for the export"


def test_the_page_reports_the_floor_the_store_has_not_the_one_asked_for(store, docs_dir: Path) -> None:
    """A ranking written down to a cutoff returns the same rows for any weaker
    request, so captioning them with the weaker number says something untrue."""
    from cell_mining import db

    floor = db.correlation_floor(store)
    assert floor is not None and floor > 0.1
    page = gap_partners.build_page(simulate.dataset(), store, docs_dir, top_gaps=5, min_abs_r=0.1).read_text()

    assert "|r| &ge; 0.1" not in page, "0.1 is not a threshold this store can answer for"
    assert f"|r| &ge; {round(floor, 3)}" in page or f"|r| &ge; {floor:.2f}" in page
