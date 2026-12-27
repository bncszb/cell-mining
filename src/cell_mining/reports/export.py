"""Data files a report publishes beside itself, and the URLs they are served at.

Writes to ``docs/data/``; the pages in ``docs/`` fetch them from there.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import polars as pl

from cell_mining.config import settings

#: Subdirectory of ``docs/`` holding published tables and payloads.
DATA_SUBDIR = "data"


def raw_url(name: str) -> str:
    """raw.githubusercontent.com URL for an exported table."""
    return (
        f"https://raw.githubusercontent.com/{settings.repo}/{settings.branch}"
        f"/{settings.docs_dir.name}/{DATA_SUBDIR}/{name}.csv"
    )


def datasette_url(name: str) -> str:
    """Datasette Lite URL that loads the table for in-browser filtering.

    Only raw.githubusercontent.com works here: it is the one GitHub host that
    sends ``access-control-allow-origin: *``. Pages URLs and release assets do
    not, so Datasette Lite cannot read them.
    """
    return f"https://lite.datasette.io/?csv={quote(raw_url(name), safe='')}"


def export_table(df: pl.DataFrame, name: str, *, round_to: int = 4) -> Path:
    """Write a table to docs/data/<name>.csv for Datasette Lite to load.

    Floats are kept to ``round_to`` significant figures, which roughly halves
    the file; these are committed to the repo, since raw URLs serve git content.
    Significant figures rather than decimal places, so tiny p-values survive:
    rounding 1.6e-37 to 4 decimals gives 0.0.
    """
    out_dir = settings.docs_dir / DATA_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.csv"
    df.with_columns(pl.col(pl.Float64).round_sig_figs(round_to)).write_csv(out)
    return out


def export_json(payload: dict, name: str) -> Path:
    """Write a payload to docs/data/<name>.json, for a page to fetch at load.

    JSON rather than CSV when a page needs more than a table: here the cell
    line order the bitmasks are indexed by has to travel with the rows, and
    one file cannot fall out of step with itself.
    """
    out_dir = settings.docs_dir / DATA_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.json"
    out.write_text(json.dumps(payload, separators=(",", ":")))
    return out
