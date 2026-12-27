"""The only package that writes ``docs/``: published pages and their data files.

- :mod:`~cell_mining.reports.export` writes the tables and payloads a page reads.
- :mod:`~cell_mining.reports.index` writes the landing page linking them.
- :mod:`~cell_mining.reports.notebook` writes a notebook for one to be rendered from.
"""

from __future__ import annotations

from cell_mining.reports.export import DATA_SUBDIR as DATA_SUBDIR
from cell_mining.reports.export import datasette_url as datasette_url
from cell_mining.reports.export import export_json as export_json
from cell_mining.reports.export import export_table as export_table
from cell_mining.reports.export import raw_url as raw_url
from cell_mining.reports.index import TAGLINE as TAGLINE
from cell_mining.reports.index import TITLE as TITLE
from cell_mining.reports.index import build_index as build_index
