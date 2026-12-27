"""The landing page: one card per report in ``docs/``, with its published tables."""

from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path

from cell_mining.config import settings
from cell_mining.reports.export import DATA_SUBDIR, datasette_url, raw_url

TITLE = "cell-mining"
TAGLINE = "Analyses of CellMiner / CellMinerCDB cancer cell line pharmacogenomics."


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

    out = docs_dir / "index.html"
    out.write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(TITLE)}</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #fbfbfa;
    --panel: #ffffff;
    --ink: #1a1a18;
    --muted: #6b6b66;
    --line: #e4e4df;
    --accent: #1f6feb;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #16171a;
      --panel: #1e2024;
      --ink: #f0f0ee;
      --muted: #9a9a94;
      --line: #2d3036;
      --accent: #6aa3ff;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 4rem 1.5rem 6rem;
    background: var(--bg);
    color: var(--ink);
    font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  main {{ max-width: 46rem; margin: 0 auto; }}
  header {{
    border-bottom: 1px solid var(--line);
    padding-bottom: 1.5rem;
    margin-bottom: 2rem;
  }}
  h1 {{ margin: 0 0 .4rem; font-size: 1.9rem; letter-spacing: -.02em; }}
  header p {{ margin: 0; color: var(--muted); }}
  ul {{ list-style: none; margin: 0; padding: 0; display: grid; gap: 1rem; }}
  li.card p {{ margin: 0 0 .7rem; color: var(--muted); font-size: .94rem; }}
  a:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
  .meta {{ font-size: .8rem; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .meta a {{ color: var(--muted); }}
  .data {{
    margin: .9rem 0 0;
    padding-top: .8rem;
    border-top: 1px solid var(--line);
    font-size: .88rem;
  }}
  .data a {{ color: var(--accent); }}
  li.card {{
    padding: 1.25rem 1.4rem;
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    transition: border-color .15s ease;
  }}
  li.card:hover {{ border-color: var(--accent); }}
  li.card h2 {{ margin: 0 0 .4rem; font-size: 1.1rem; }}
  li.card h2 a {{ color: var(--accent); text-decoration: none; }}
  li.card h2 a:hover {{ text-decoration: underline; }}
  .empty p {{ color: var(--muted); }}
  code {{
    font-size: .88em;
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: .1rem .35rem;
  }}
  footer {{ margin-top: 3rem; color: var(--muted); font-size: .85rem; }}
  @media (prefers-reduced-motion: reduce) {{
    li.card {{ transition: none; }}
  }}
</style>
</head>
<body>
  <main>
    <header>
      <h1>{html.escape(TITLE)}</h1>
      <p>{html.escape(TAGLINE)}</p>
    </header>
    <ul>
{body}
    </ul>
    <footer>{len(reports)} report{plural} &middot; generated from notebooks/</footer>
  </main>
</body>
</html>
""")
    return out
