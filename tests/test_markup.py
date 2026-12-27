"""The HTML pieces the pages are assembled from."""

from __future__ import annotations

import matplotlib
import polars as pl

matplotlib.use("Agg")  # before pyplot is imported, so no test opens a window

from matplotlib.figure import Figure

from cell_mining.reports import markup


def test_an_anchor_survives_the_punctuation_in_a_key() -> None:
    """Keys hold ':' and '-', which are not usable in an id as they stand."""
    assert markup.anchor("exp:SLFN11") == "f-exp-slfn11"
    assert markup.anchor("mda:SLFN11_transcript") == "f-mda-slfn11-transcript"
    assert markup.anchor("act:756455", "z") == "z-act-756455"


def test_anchors_of_one_key_differ_by_prefix() -> None:
    """The block and its zoom checkbox are both on the page and must not clash."""
    assert markup.anchor("exp:TP53") != markup.anchor("exp:TP53", "z")


def test_details_keeps_the_body_inside() -> None:
    out = markup.details("head", "<p>b</p>", id="x", expanded=True)
    assert out == "<details id='x' open><summary>head</summary><p>b</p></details>"
    assert markup.details("h", "").startswith("<details><summary>")


def test_zoomable_wires_the_label_to_the_checkbox() -> None:
    """Lose the matching for/id and clicking the figure does nothing."""
    out = markup.zoomable("<img>", "z-1")
    assert "id='z-1'" in out and "for='z-1'" in out
    assert out.index("<input") < out.index("<label"), "the CSS sibling selector needs this order"


def test_a_table_escapes_cells_and_aligns_numbers() -> None:
    df = pl.DataFrame({"feature": ["exp:A&B"], "r": [0.9], "n": [59]})
    out = markup.table(df, numeric=("r", "n"), headers={"feature": "partner"})
    assert "A&amp;B" in out and "A&B" not in out
    assert "<th>partner</th>" in out
    assert "<td class='num'>+0.900</td>" in out, "a correlation is shown signed"
    assert "<td class='num'>59</td>" in out


def test_a_table_shows_a_null_as_blank() -> None:
    out = markup.table(pl.DataFrame({"name": [None]}, schema={"name": pl.String}))
    assert "<td></td>" in out
    assert "None" not in out


def test_figure_img_carries_alt_text_and_a_data_uri() -> None:
    """Alt text is required: a reader needs it and nbconvert warns without it."""
    fig = Figure()
    fig.add_subplot().plot([1, 2], [1, 2])
    img = markup.figure_img(fig, 'two & "three"')
    assert img.startswith('<img alt="two &amp; &quot;three&quot;" src="data:image/png;base64,')
    assert img.endswith('">')


def test_a_document_is_self_contained() -> None:
    """docs/ is served as static files, so nothing may be fetched or absolute."""
    out = markup.document("T & T", ".a { color: red }", "    <p>hi</p>")
    assert out.startswith("<!DOCTYPE html>")
    assert "<title>T &amp; T</title>" in out
    assert "<style>.a { color: red }</style>" in out
    assert "<p>hi</p>" in out
    assert 'src="/' not in out and "http" not in out
