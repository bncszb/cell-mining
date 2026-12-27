"""The HTML pieces the pages are assembled from."""

from __future__ import annotations

import polars as pl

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


def test_a_panel_names_what_the_script_should_plot() -> None:
    out = markup.panel("exp:B", "r = +0.90", {"x": "swa:A", "y": "exp:B", "threshold": "1.5"})
    assert 'data-x="swa:A"' in out and 'data-y="exp:B"' in out
    assert 'data-threshold="1.5"' in out
    assert out.startswith("<button type='button' class='cm-panel'")


def test_a_flat_block_has_nothing_to_disclose() -> None:
    out = markup.flat("<b>3. exp:TP53</b>", id="f-exp-tp53")
    assert out == "<div class='flat' id='f-exp-tp53'><b>3. exp:TP53</b></div>"
    assert "details" not in out and "summary" not in out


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


def test_a_panel_escapes_its_caption_and_its_data() -> None:
    """A feature key can hold an ampersand or a quote, and these go in attributes."""
    out = markup.panel('a & "b"', "r & n", {"x": 'q"uote'})
    assert 'data-x="q&quot;uote"' in out
    assert "<b>a &amp; &quot;b&quot;</b>" in out
    assert "<span>r &amp; n</span>" in out


def test_a_grid_holds_every_cell() -> None:
    out = markup.grid(["<a>", "<b>"])
    assert out == "<div class='panels'><a><b></div>"


def test_a_document_is_self_contained() -> None:
    """docs/ is served as static files, so nothing may be fetched or absolute."""
    out = markup.document("T & T", ".a { color: red }", "    <p>hi</p>")
    assert out.startswith("<!DOCTYPE html>")
    assert "<title>T &amp; T</title>" in out
    assert "<style>.a { color: red }</style>" in out
    assert "<p>hi</p>" in out
    assert 'src="/' not in out and "http" not in out
