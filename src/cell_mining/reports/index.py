"""The landing page: one card per report in ``docs/``, with its published tables."""

from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path

from cell_mining.config import settings
from cell_mining.reports import markup, style
from cell_mining.reports.export import DATA_SUBDIR, datasette_url, raw_url

TITLE = "cell-mining"
TAGLINE = "Analyses of CellMiner / CellMinerCDB cancer cell line pharmacogenomics."
STYLE = style.BASE + style.CARDS


_TAGS = re.compile(r"<[^>]+>")
_H1 = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL | re.IGNORECASE)
_P = re.compile(r"<p[^>]*>(.*?)</p>", re.DOTALL | re.IGNORECASE)  # a lead paragraph carries a class


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAGS.sub("", fragment))).strip(" ¶\xa0")


def _summarize(path: Path, limit: int = 200) -> tuple[str, str]:
    """(title, summary) from a report's first heading and paragraph."""
    source = path.read_text(errors="ignore")
    heading = _H1.search(source)
    title = _text(heading.group(1)) if heading else path.stem

    summary = ""
    for candidate in _P.findall(source[heading.end() :] if heading else source):
        summary = _text(candidate)
        if len(summary) > 40:
            break
    if len(summary) > limit:
        summary = summary[:limit].rsplit(" ", 1)[0] + "…"
    return title or path.stem, summary


def _data_line(table: Path) -> str:
    """One data row of a card: Datasette Lite link plus a CSV download."""
    with table.open() as fh:
        columns = len(fh.readline().split(","))
        rows = sum(1 for _ in fh)
    return f"""        <p class="data">
          <a href="{html.escape(datasette_url(table.stem))}">Filter {rows:,} rows
            &times; {columns} columns in Datasette Lite</a>
          <span class="meta">&middot; or <a
            href="{html.escape(raw_url(table.stem))}">download the CSV</a>,
            {table.stat().st_size / 1e6:.1f} MB</span>
        </p>
"""


def _tables_for(stem: str, tables: dict[str, Path]) -> list[Path]:
    """Pop the tables a report owns: its own stem, or that stem plus a suffix."""
    owned = [n for n in tables if n == stem or n.startswith(f"{stem}_")]
    return [tables.pop(n) for n in sorted(owned)]


def build_index(docs_dir: Path | None = None) -> Path:
    """Write docs/index.html linking every other HTML report in docs/."""
    docs_dir = docs_dir or settings.docs_dir
    reports = sorted(p for p in docs_dir.glob("*.html") if p.name != "index.html")

    tables = {p.stem: p for p in (docs_dir / DATA_SUBDIR).glob("*.csv")}

    cards = []
    for report in reports:
        title, summary = _summarize(report)
        updated = date.fromtimestamp(report.stat().st_mtime).strftime("%d %b %Y")
        cards.append(f"""      <li class="card">
        <h2><a href="{html.escape(report.name)}">{html.escape(title)}</a></h2>
        <p>{html.escape(summary)}</p>
        <span class="meta">{html.escape(report.stem)} &middot; updated {updated}</span>
{"".join(_data_line(t) for t in _tables_for(report.stem, tables))}      </li>""")

    # Tables with no matching report still get a card of their own.
    for name in sorted(tables):
        cards.append(f"""      <li class="card">
        <h2>{html.escape(name)}</h2>
{_data_line(tables[name])}      </li>""")

    body = (
        "\n".join(cards)
        if cards
        else '      <li class="empty"><p>No reports yet. Run <code>just reports</code>.</p></li>'
    )
    plural = "" if len(reports) == 1 else "s"

    page = f"""    <header>
      <h1>{html.escape(TITLE)}</h1>
      <p class="lead">{html.escape(TAGLINE)}</p>
    </header>
    <ul>
{body}
    </ul>
    <footer>{len(reports)} report{plural} &middot; rebuilt by <code>just reports</code></footer>"""

    out = docs_dir / "index.html"
    out.write_text(markup.document(TITLE, STYLE, page))
    return out
