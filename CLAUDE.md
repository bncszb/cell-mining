# cell-mining

Analysis of CellMiner / CellMinerCDB cancer cell line data in Python.

## Repo layout

- `src/cell_mining/`: reusable code, i.e. functions used more than once, data loaders and configs. Settings live in `config.py` (pydantic-settings): import `settings` from it rather than reading `os.environ`, and add new knobs there. Override via `CELL_MINING_*` env vars or a git-ignored `.env`. If code gets copy-pasted between notebooks, move it here. Data flows one way, and each module is the only one doing its job:
  - `datasets.py`: what a dataset *is* — `Dataset` carries the cell line count, the types it has, which are z-scored (`SCALED`) and which are binary. Pass a `Dataset`, never a package string. `settings.dataset` picks the default.
  - `ingest.py`: **the only module that reads `data/`**. Reads the export once into the store; `ensure()` is idempotent, so notebooks can call it every run.
  - `db.py`: the store's schema and its queries. One wide table per dataset and type (`mx_<package>_<type>`), plus `cell_line`, `feature`, `correlation`. `cell_line` and `feature` are keyed per package, not globally — two datasets both hold `exp:TP53` and `BR:MCF7`, and they are different rows — so anything resolving a key takes a `Dataset`. There are no migrations: the store is derived, so `create` refuses a file whose tables predate the schema and tells you to rebuild it.
  - `matrices.py`: `feature_matrix` stacks stored types into the matrix an analysis runs on, plus frame helpers.
  - `correlation.py`, `distribution.py`: the analyses. They take frames and return frames, and touch no I/O.
  - `plots.py`: figures, and the HTML that carries them into a notebook's output. Needs matplotlib, which is a dev dependency, so only notebooks and tests import it. A `<details>` block must be emitted as one string: nbconvert closes any tag an output leaves open, so one split across two `display` calls renders empty.
  - `reports/`: **the only package that writes `docs/`**. `export.py` writes the tables and payloads a page reads, and the URLs they are served at; `index.py` writes the landing page; `notebook.py` generates a notebook in `notebooks/` for a page to be rendered from. A generated notebook is thin like a hand-written one — it queries the store when it runs rather than carrying baked-in results — so only its parameters are fixed at generation. It must land already formatted, since `just check` formats `notebooks/` too.
- `notebooks/`: experiments and exploratory analysis (Jupyter). Keep them thin and put shared logic in `src/`.
- `tests/`: pytest, run with `just test`. Fixtures are the simulated scenarios in `src/cell_mining/simulate.py` (60 cell lines, fixed seeds, known signal); `notebooks/simulated_scenarios.py` plots each one for checking by eye. Add a scenario there rather than building data inline in a test.
- `docs/`: finished reports as static HTML, published on GitHub Pages (served from `/docs` on `main`). Everything here must be self-contained: no references to the repo's `data/` or other local paths, and assets live inside `docs/`. Most pages are rendered from a notebook by `just report`; `nci60_gap_explorer.html` is instead hand-written and fetches `docs/data/nci60_gap_explorer.json`, which the gaps notebook writes, so `just reports` never rebuilds the page itself. Open it over HTTP (`python -m http.server -d docs`), not from disk: `fetch` is blocked on `file://`.
- `scripts/`: R tooling to install the CellMiner R packages and export their data (`export_cellminer.R` writes to `data/`).
- `data/`: the R export and `cell_mining.db`, both git-ignored. Rebuild the export with `Rscript scripts/export_cellminer.R data <package ...>`.
- **The store is the source of truth.** The exported CSVs are a vendor boundary: `ingest` reads them once into SQLite and no analysis reads a file. `docs/` is a build output, derived from the store. The matrices cost ~149 MB and ~3 s a run over reading the gz CSVs directly (0.3 s), which is noise next to one source of truth and a database you can hand to someone. The store also holds what cannot be committed: the correlation ranking at `|r| > 0.7` is ~15.5M pairs, 1.3 GB as the wide CSV. Features are integer ids there, so pairs carry no repeated strings. Point `CELL_MINING_DATABASE_URL` elsewhere to override. Tests build a fake export in `tmp_path` and use an in-memory database; they never read `data/`.
- `cellminercdb/`: a clone of CBIIT/cellminercdb (the Shiny app), git-ignored. **Never modify it.** Keep all changes, overrides and app config in this repo.

## Tooling

- Python via `uv` (`uv run ...`, `uv add ...`); Jupyter is in the `dev` dependency group.
- Dataframes are **polars**, not pandas. Matrices are wide (a `feature` column plus one column per cell line) and declare their schema on read rather than relying on dtype inference. Result tables are built from a dataclass via `get_type_hints`, which validates columns and dtypes.
- Bulk inserts go through the DBAPI (`db.insert_rows`), not the ORM: building millions of dicts costs more than the insert. SQLAlchemy still defines and queries the schema, and polars materializes results via `pl.read_database` rather than transposing rows by hand.
- Quote every SQL identifier. Cell line names are column names in the matrix tables and they hold `:` and `-` (`BR:MCF7`, `A-673`), which an unquoted statement will not parse.
- Never write `__all__`, and do not re-export from a package's `__init__.py` either: a name should be imported from the module that defines it, so a reader can see where it comes from. Let ruff decide what a module exports. Keep docstrings short: a summary line plus a sentence or two.
- `just check` runs ruff and ty over `src/`, `notebooks/` and `tests/`, and `just test` runs pytest; run both before finishing a change.
- macOS R package builds need `DEVELOPER_DIR=/Library/Developer/CommandLineTools R_MAKEVARS_USER=$PWD/scripts/Makevars.macos` (Xcode/SDK linker mismatch and Homebrew GCC path issue).
