"""The interactive enlargement's inlined data and script."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from sqlalchemy import Engine

from cell_mining import db, simulate
from cell_mining.reports import style, viewer

LINES = ["BR:MCF7", "ME:SK-MEL-2", "LE:HL-60(TB)"]


@pytest.fixture
def engine() -> Engine:
    eng = db.engine("sqlite://")
    db.Base.metadata.create_all(eng)
    with db.session(eng) as s:
        s.add(db.CellLine(name="BR:MCF7", tissue="Breast", package="sim"))
        s.add(db.CellLine(name="ME:SK-MEL-2", tissue="Skin", package="sim"))
    return eng


@pytest.fixture
def matrix() -> pl.DataFrame:
    # b:two is measured in the first line only, so the viewer has to carry a
    # hole without turning it into a number.
    return pl.DataFrame(
        {
            "feature": ["a:one", "b:two"],
            LINES[0]: [0.0, 1.5],
            LINES[1]: [1.0, None],
            LINES[2]: [2.0, None],
        },
        schema={"feature": pl.String, **dict.fromkeys(LINES, pl.Float64)},
    )


def test_the_payload_carries_only_what_a_panel_plots(matrix: pl.DataFrame, engine: Engine) -> None:
    """A feature appears once however many pairs it is in; the rest stay out."""
    data = json.loads(viewer.payload(matrix, {"a:one", "nope:x"}, simulate.dataset(), engine))
    assert list(data["series"]) == ["a:one"]
    assert data["lines"] == LINES


def test_an_unmeasured_line_is_null_not_a_number(matrix: pl.DataFrame, engine: Engine) -> None:
    """A NaN must not reach JSON as NaN: it is not valid JSON and would throw."""
    body = viewer.payload(matrix, {"b:two"}, simulate.dataset(), engine)
    assert "NaN" not in body
    assert json.loads(body)["series"]["b:two"] == [1.5, None, None]


def test_tissues_line_up_with_the_matrix_columns(matrix: pl.DataFrame, engine: Engine) -> None:
    """The script indexes tissues by point, so a shifted list mislabels every one."""
    data = json.loads(viewer.payload(matrix, {"a:one"}, simulate.dataset(), engine))
    assert data["tissues"] == ["Breast", "Skin", None], "an unknown line keeps its slot"
    assert len(data["tissues"]) == len(data["lines"]) == len(data["series"]["a:one"])


def test_values_are_rounded_but_not_mangled(matrix: pl.DataFrame, engine: Engine) -> None:
    m = matrix.with_columns(pl.lit(1.23456789).alias(LINES[0]))
    data = json.loads(viewer.payload(m, {"a:one"}, simulate.dataset(), engine))
    assert data["series"]["a:one"][0] == pytest.approx(1.2346)


def test_the_data_cannot_close_the_script_element() -> None:
    """A feature named with '</script>' would end the element and the page."""
    out = viewer.tag(json.dumps({"series": {"x:</script><b>": [1]}}))
    assert "</script><b>" not in out.split("<script>")[0] + out.split("</script>")[0]
    assert "<\\/script>" in out
    assert out.count("</script>") == 2, "one for the data element, one for the code"


def test_the_script_is_inlined_from_its_own_file() -> None:
    """It lives as .js so it is editable as JavaScript, not as a Python string."""
    assert "cm-data" in viewer.SCRIPT
    assert viewer.SCRIPT.count("\n") > 50


def test_a_mark_names_a_slot_so_the_stylesheet_picks_the_colour() -> None:
    """The script must not hard-code a colour: the page has a light palette and
    a dark one, and only the stylesheet knows which is in force."""
    from cell_mining.reports import style

    assert "--tissue-0" in style.TISSUES and ".cm-mark.t0" in style.TISSUES
    assert "#" not in viewer.SCRIPT.split("cm-mark")[1][:400], "no literal colour beside a mark"


def test_the_tissue_palettes_are_the_same_size() -> None:
    """A slot a mark can take must exist in both modes, or a reader in one of
    them gets an unstyled point."""
    assert len(style.TISSUE_LIGHT) == len(style.TISSUE_DARK)
    for i in range(len(style.TISSUE_LIGHT)):
        assert style.TISSUES.count(f"--tissue-{i}:") == 2, "one light step and one dark"


def test_an_unknown_tissue_still_has_a_colour() -> None:
    assert "--tissue-none" in style.TISSUES and ".cm-mark.tn" in style.TISSUES


def test_numpy_floats_survive_the_json(matrix: pl.DataFrame, engine: Engine) -> None:
    """json.dumps refuses a numpy float, so the values must be cast."""
    body = viewer.payload(matrix, {"a:one"}, simulate.dataset(), engine)
    assert all(not isinstance(v, np.floating) for v in json.loads(body)["series"]["a:one"] if v is not None)
