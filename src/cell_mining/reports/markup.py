"""Small HTML pieces the pages are built from, and the document that holds them."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

import polars as pl


def anchor(key: str, prefix: str = "f") -> str:
    """A DOM id for a feature key, which holds ``:`` and ``-`` (``exp:SLFN11``)."""
    return f"{prefix}-" + re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")


def panel(feature: str, caption: str, data: dict[str, str]) -> str:
    """A placeholder a script draws a scatter into, and opens enlarged on click.

    A button rather than an image: the values are already inlined for the
    enlarged view, so drawing from them costs no second copy and no file. The
    caption is what stands there until it is drawn, and if scripting is off.

    Args:
        data: ``data-*`` attributes naming what to plot.
    """
    attrs = "".join(f' data-{k}="{html.escape(str(v))}"' for k, v in data.items())
    return (
        f"<button type='button' class='cm-panel'{attrs}>"
        f"<b>{html.escape(feature)}</b><span>{html.escape(caption)}</span></button>"
    )


def grid(cells: Iterable[str]) -> str:
    """Lay cells out side by side, wrapping to the page's width."""
    return f"<div class='panels'>{''.join(cells)}</div>"


def details(summary: str, body: str, *, id: str | None = None, expanded: bool = False) -> str:
    """One collapsed block."""
    attrs = (f" id='{id}'" if id else "") + (" open" if expanded else "")
    return f"<details{attrs}><summary>{summary}</summary>{body}</details>"


def flat(summary: str, *, id: str | None = None) -> str:
    """A block with nothing inside, so it reads like the rest but cannot open.

    A ``<details>`` holding nothing still offers a marker and a cursor, and
    clicking it does nothing: the row has to say up front that it is all there
    is.
    """
    return f"<div class='flat'{f" id='{id}'" if id else ''}>{summary}</div>"


def link(text: str, href: str) -> str:
    """An external link, opened where it is rather than over the page."""
    return f'<a href="{html.escape(href)}" target="_blank" rel="noopener">{html.escape(text)}</a>'


def table(
    df: pl.DataFrame,
    *,
    numeric: Iterable[str] = (),
    headers: dict[str, str] | None = None,
    linked: tuple[str, str] | None = None,
) -> str:
    """A plain table, styled by the page rather than by a frame's own repr.

    Args:
        numeric: columns to right-align; floats in them are shown signed.
        headers: column name to the label to show instead.
        linked: ``(text column, href column)``. The text becomes a link and the
            href column is not shown; a null href leaves the text plain.
    """
    headers, numeric = headers or {}, set(numeric)
    text_col, href_col = linked or ("", "")
    shown = [c for c in df.columns if c != href_col or not linked]
    head = "".join(f"<th>{html.escape(headers.get(c, c))}</th>" for c in shown)
    rows = []
    for row in df.iter_rows(named=True):
        cells = []
        for name in shown:
            value = row[name]
            if linked and name == text_col and row[href_col]:
                cells.append(f"<td>{link(str(value), row[href_col])}</td>")
                continue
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
