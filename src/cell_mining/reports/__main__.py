"""``python -m cell_mining.reports``: rebuild the landing page."""

from __future__ import annotations

from cell_mining.config import settings
from cell_mining.reports.index import build_index

if __name__ == "__main__":
    print(build_index(settings.docs_dir))
