"""The panels: their data, the script that draws them and its styling.

Every panel is drawn from these values -- small in the grid, and enlarged
when one is clicked, where there is room for what a thumbnail cannot carry:
which cell line each point is, what tissue it comes from, and how the
correlation holds up *within* each side of the split.

The data is inlined rather than fetched, so the page still works opened from
disk -- ``fetch`` is blocked on ``file://``, which is why the gap explorer has
to be served over HTTP.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy import Engine, select

from cell_mining import db, matrices
from cell_mining.datasets import Dataset

#: Rounding for the inlined values. Four figures is far beyond what a scatter
#: can show and roughly halves the payload.
PLACES = 4

SCRIPT = (Path(__file__).parent / "viewer.js").read_text()

STYLE = """
  .cm-viewer[hidden] { display: none; }
  .cm-viewer {
    position: fixed; inset: 0; z-index: 60; display: flex;
    align-items: center; justify-content: center; padding: 2vh 2vw;
    background: rgba(12, 12, 14, .92);
  }
  .cm-viewer figure {
    position: relative; margin: 0; padding: 1rem 1.2rem 1.1rem;
    background: var(--panel); color: var(--ink);
    border-radius: 10px; max-width: 96vw; max-height: 96vh; overflow: auto;
  }
  .cm-viewer header { border: 0; margin: 0 2rem .4rem 0; padding: 0; font-weight: 600; }
  .cm-viewer figcaption { display: flex; flex-wrap: wrap; gap: .3rem 1.1rem; margin-top: .5rem; font-size: .85rem; }
  .cm-viewer .cm-stats { font-variant-numeric: tabular-nums; }
  .cm-viewer .cm-makeup { color: var(--ink); }
  .cm-viewer .cm-hint { color: var(--muted); }
  .cm-viewer .cm-key { margin-top: .35rem; }
  .cm-close {
    position: absolute; top: .5rem; right: .6rem; border: 0; background: none;
    color: var(--muted); font-size: 1.5rem; line-height: 1; cursor: pointer; padding: .1rem .3rem;
  }
  .cm-close:hover { color: var(--ink); }
  body.cm-open { overflow: hidden; }

  .cm-grid { stroke: var(--line); stroke-width: 1; }
  .cm-threshold { stroke: #9a9a94; stroke-width: 1.4; stroke-dasharray: 5 4; }
  .cm-tick { fill: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
  .cm-axis { fill: var(--ink); font-size: 13px; }
  .cm-hit { fill: transparent; }
  .cm-pt:hover > :first-child { stroke: var(--ink); stroke-width: 1.5; }

  .cm-tip[hidden] { display: none; }
  .cm-tip {
    position: fixed; z-index: 61; pointer-events: none; display: grid; gap: .1rem;
    padding: .45rem .6rem; border-radius: 6px; font-size: .8rem; max-width: 220px;
    background: var(--panel); color: var(--ink); border: 1px solid var(--line);
    box-shadow: 0 6px 24px rgba(0, 0, 0, .35);
  }
  .cm-tip span { color: var(--muted); font-variant-numeric: tabular-nums; }
"""


def tissues(dataset: Dataset, eng: Engine, lines: list[str]) -> list[str | None]:
    """Each cell line's tissue, in the matrix's column order."""
    with db.session(eng) as s:
        rows = s.execute(
            select(db.CellLine.name, db.CellLine.tissue).where(db.CellLine.package == dataset.package)
        ).all()
    known = dict(rows)
    return [known.get(line) for line in lines]


def order(found: list[str | None]) -> list[str]:
    """The tissues, in the order their colours are assigned.

    Sorted, so the slot a tissue gets does not move when the ranking does.
    """
    return sorted({t for t in found if t})


def key(names: list[str]) -> str:
    """The legend: a swatch per tissue, then what the two marker shapes mean.

    Built here, not by the script, so it is on the page before anything runs
    and so a swatch reads from the same slot the marks do.
    """
    swatches = "".join(
        f'<span><i style="background: var(--tissue-{i})"></i>{html.escape(name)}</span>' for i, name in enumerate(names)
    )
    shapes = '<span class="shape">&#9650; below the threshold</span><span class="shape">&#9679; above it</span>'
    return f'<div class="cm-key">{swatches}{shapes}</div>'


def payload(matrix: pl.DataFrame, features: set[str], dataset: Dataset, eng: Engine) -> str:
    """The inline JSON the script reads: cell lines, their tissues, and values.

    Only the features some panel plots are included, keyed once each however
    many pairs they appear in.
    """
    lines = matrices.cell_lines(matrix)
    present = sorted(features & set(matrix.get_column(matrices.FEATURE)))
    series = {}
    for key in present:
        values = matrices.feature_values(matrix, key)
        series[key] = [None if not np.isfinite(v) else round(float(v), PLACES) for v in values]
    found = tissues(dataset, eng, lines)
    return json.dumps(
        {"lines": lines, "tissues": found, "tissueNames": order(found), "series": series},
        separators=(",", ":"),
    )


def tag(data: str) -> str:
    """The data and the script, as the elements a page embeds.

    ``</`` is escaped: a feature name carrying it would otherwise end the
    script element early, and the rest of the page with it.
    """
    safe = data.replace("</", "<\\/")
    return f'<script type="application/json" id="cm-data">{safe}</script>\n<script>{SCRIPT}</script>'
