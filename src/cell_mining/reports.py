"""Build docs/index.html, the landing page for the rendered HTML reports."""

from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path

from cell_mining.config import settings

TITLE = "cell-mining"
TAGLINE = "Analyses of CellMiner / CellMinerCDB cancer cell line pharmacogenomics."

_TAGS = re.compile(r"<[^>]+>")
_H1 = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL | re.IGNORECASE)
_P = re.compile(r"<p>(.*?)</p>", re.DOTALL | re.IGNORECASE)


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


def build_index(docs_dir: Path | None = None) -> Path:
    """Write docs/index.html linking every other HTML report in docs/."""
    docs_dir = docs_dir or settings.docs_dir
    reports = sorted(p for p in docs_dir.glob("*.html") if p.name != "index.html")

    cards = []
    for report in reports:
        title, summary = _summarize(report)
        updated = date.fromtimestamp(report.stat().st_mtime).strftime("%d %b %Y")
        cards.append(f"""      <li>
        <a href="{html.escape(report.name)}">
          <h2>{html.escape(title)}</h2>
          <p>{html.escape(summary)}</p>
          <span class="meta">{html.escape(report.stem)} &middot; updated {updated}</span>
        </a>
      </li>""")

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
  li a {{
    display: block;
    padding: 1.25rem 1.4rem;
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    text-decoration: none;
    color: inherit;
    transition: border-color .15s ease, transform .15s ease;
  }}
  li a:hover {{ border-color: var(--accent); transform: translateY(-2px); }}
  li a:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
  li h2 {{ margin: 0 0 .4rem; font-size: 1.1rem; color: var(--accent); }}
  li p {{ margin: 0 0 .7rem; color: var(--muted); font-size: .94rem; }}
  .meta {{ font-size: .8rem; color: var(--muted); font-variant-numeric: tabular-nums; }}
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
    li a {{ transition: none; }}
    li a:hover {{ transform: none; }}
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


if __name__ == "__main__":
    print(build_index())
