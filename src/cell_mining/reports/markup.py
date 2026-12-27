"""Small HTML pieces the pages are built from, and the document that holds them."""

from __future__ import annotations

import base64
import html
import io
import re
from collections.abc import Iterable

import polars as pl
from matplotlib.figure import Figure


def anchor(key: str, prefix: str = "f") -> str:
    """A DOM id for a feature key, which holds ``:`` and ``-`` (``exp:SLFN11``)."""
    return f"{prefix}-" + re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")


def png_src(fig: Figure, *, dpi: int = 150) -> str:
    """A figure as a ``data:`` URI, clearing it so a long loop leaks nothing."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    fig.clear()
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def figure_img(fig: Figure, alt: str, *, dpi: int = 150) -> str:
    """A figure as an ``<img>``. Alt text is required, not optional."""
    return f'<img alt="{html.escape(alt)}" src="{png_src(fig, dpi=dpi)}">'


def zoomable(img: str, id: str) -> str:
    """Wrap an ``<img>`` so clicking it fills the viewport; see :data:`style.ZOOM`."""
    return f"<input type='checkbox' class='zoom' id='{id}'><label for='{id}'>{img}</label>"


def details(summary: str, body: str, *, id: str | None = None, expanded: bool = False) -> str:
    """One collapsed block."""
    attrs = (f" id='{id}'" if id else "") + (" open" if expanded else "")
    return f"<details{attrs}><summary>{summary}</summary>{body}</details>"


def table(df: pl.DataFrame, *, numeric: Iterable[str] = (), headers: dict[str, str] | None = None) -> str:
    """A plain table, styled by the page rather than by a frame's own repr.

    Args:
        numeric: columns to right-align; floats in them are shown signed.
        headers: column name to the label to show instead.
    """
    headers, numeric = headers or {}, set(numeric)
    head = "".join(f"<th>{html.escape(headers.get(c, c))}</th>" for c in df.columns)
    rows = []
    for row in df.iter_rows(named=True):
        cells = []
        for name, value in row.items():
            num = name in numeric
            if value is None:
                text = ""
            elif isinstance(value, float):
                text = f"{value:+.3f}" if num else f"{value:.3f}"
            else:
                text = str(value)
            cells.append(f"<td class='num'>{html.escape(text)}</td>" if num else f"<td>{html.escape(text)}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def document(title: str, style: str, body: str) -> str:
    """A whole self-contained page: the stylesheet is inlined, nothing is fetched."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{style}</style>
</head>
<body>
  <main>
{body}
  </main>
</body>
</html>
"""
