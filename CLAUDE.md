# cell-mining

Analysis of CellMiner / CellMinerCDB cancer cell line data in Python.

## Repo layout

- `src/cell_mining/`: reusable code, i.e. functions used more than once, data loaders and configs. Settings live in `config.py` (pydantic-settings): import `settings` from it rather than reading `os.environ`, and add new knobs there. Override via `CELL_MINING_*` env vars or a git-ignored `.env`. Notebooks import from here (`from cell_mining import data`). If code gets copy-pasted between notebooks, move it here.
- `notebooks/`: experiments and exploratory analysis (Jupyter). Keep them thin and put shared logic in `src/`.
- `tests/`: pytest, run with `just test`. Fixtures are the simulated scenarios in `src/cell_mining/simulate.py` (60 cell lines, fixed seeds, known signal); `notebooks/simulated_scenarios.py` plots each one for checking by eye. Add a scenario there rather than building data inline in a test.
- `docs/`: finished reports as static HTML, published on GitHub Pages (served from `/docs` on `main`). Everything here must be self-contained: no references to the repo's `data/` or other local paths, and assets live inside `docs/`. Most pages are rendered from a notebook by `just report`; `nci60_gap_explorer.html` is instead hand-written and fetches `docs/data/nci60_gap_explorer.json`, which the gaps notebook writes, so `just reports` never rebuilds the page itself. Open it over HTTP (`python -m http.server -d docs`), not from disk: `fetch` is blocked on `file://`.
- `scripts/`: R tooling to install the CellMiner R packages and export their data (`export_cellminer.R` writes to `data/`).
- `data/`: exported data and `cell_mining.db`, git-ignored. The SQLite store (`src/cell_mining/db.py`, SQLAlchemy 2.0) holds results too big to commit, above all the correlation ranking: `|r| > 0.7` is ~15.5M pairs, 1.3 GB as the wide CSV. Features are integer ids there, so pairs carry no repeated strings. Point `CELL_MINING_DATABASE_URL` elsewhere to override. Tests use an in-memory database and never read `data/`. Rebuild with `Rscript scripts/export_cellminer.R data <package ...>`.
- `cellminercdb/`: a clone of CBIIT/cellminercdb (the Shiny app), git-ignored. **Never modify it.** Keep all changes, overrides and app config in this repo.

## Tooling

- Python via `uv` (`uv run ...`, `uv add ...`); Jupyter is in the `dev` dependency group.
- Dataframes are **polars**, not pandas. Matrices are wide (a `feature` column plus one column per cell line) and declare their schema on read rather than relying on dtype inference. Result tables are built from a dataclass via `get_type_hints`, which validates columns and dtypes.
- Bulk inserts go through the DBAPI (`db._executemany`), not the ORM: building millions of dicts costs more than the insert. SQLAlchemy still defines and queries the schema.
- `just check` runs ruff and ty over `src/`, `notebooks/` and `tests/`, and `just test` runs pytest; run both before finishing a change.
- macOS R package builds need `DEVELOPER_DIR=/Library/Developer/CommandLineTools R_MAKEVARS_USER=$PWD/scripts/Makevars.macos` (Xcode/SDK linker mismatch and Homebrew GCC path issue).
