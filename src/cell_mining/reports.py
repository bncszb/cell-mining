"""Helpers for the HTML reports in docs/ (published on GitHub Pages)."""

from __future__ import annotations

import html
import re
from pathlib import Path

from cell_mining.config import settings


def _title(path: Path) -> str:
    """Use the report's <title>, falling back to the file name."""
    m = re.search(
        r"<title>(.*?)</title>",
        path.read_text(errors="ignore"),
        re.DOTALL | re.IGNORECASE,
    )
    return m.group(1).strip() if m and m.group(1).strip() else path.stem


def build_index(docs_dir: Path | None = None) -> Path:
    """Write docs/index.html linking every other HTML report in docs/."""
    docs_dir = docs_dir or settings.docs_dir
    reports = sorted(p for p in docs_dir.glob("*.html") if p.name != "index.html")
    items = "\n".join(f'    <li><a href="{html.escape(p.name)}">{html.escape(_title(p))}</a></li>' for p in reports)
    out = docs_dir / "index.html"
    out.write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>cell-mining reports</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 42rem; margin: 3rem auto; padding: 0 1rem; line-height: 1.5; }}
  </style>
</head>
<body>
  <h1>cell-mining reports</h1>
  <ul>
{items}
  </ul>
</body>
</html>
""")
    return out


if __name__ == "__main__":
    print(build_index())
