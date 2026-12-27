"""Small HTML pieces the pages are built from, and the document that holds them."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

import polars as pl


def anchor(key: str, prefix: str = "f") -> str:
    """A DOM id for a feature key, which holds ``:`` and ``-`` (``exp:SLFN11``)."""
    return f"{prefix}-" + re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")


def img(src: str, alt: str) -> str:
    """An ``<img>`` pointing at a file under ``docs/``. Alt text is required."""
    return f'<img alt="{html.escape(alt)}" src="{html.escape(src)}" loading="lazy">'


def zoomable(tag: str, id: str, data: dict[str, str] | None = None) -> str:
    """Wrap an ``<img>`` so clicking it fills the viewport; see :data:`style.ZOOM`.

    Args:
        data: ``data-*`` attributes for the label, which is what a script
            listens on. Without a script the CSS enlargement is what happens.
    """
    attrs = "".join(f' data-{k}="{html.escape(str(v))}"' for k, v in (data or {}).items())
    return f"<input type='checkbox' class='zoom' id='{id}'><label for='{id}'{attrs}>{tag}</label>"


def grid(cells: Iterable[str]) -> str:
    """Lay cells out side by side, wrapping to the page's width."""
    return f"<div class='panels'>{''.join(cells)}</div>"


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


def document(title: str, style: str, body: str, tail: str = "") -> str:
    """A whole self-contained page: everything is inlined, nothing is fetched.

    Args:
        tail: markup for the end of the body, where a script belongs.
    """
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
{tail}
</body>
</html>
"""
