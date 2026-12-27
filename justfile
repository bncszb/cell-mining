# Project tasks. Run `just` to list them.

# macOS toolchain workarounds for building R packages from source (see CLAUDE.md)
export DEVELOPER_DIR := if os() == "macos" { "/Library/Developer/CommandLineTools" } else { env("DEVELOPER_DIR", "") }
export R_MAKEVARS_USER := if os() == "macos" { justfile_directory() / "scripts/Makevars.macos" } else { env("R_MAKEVARS_USER", "") }

default:
    @just --list

# --- Checks -------------------------------------------------------------------

check:
    uv run ruff check --fix src notebooks tests
    uv run ruff format src notebooks tests
    uv run ty check

# Run the tests; extra args go to pytest, e.g. `just test -k gap`
test *args:
    uv run pytest {{ args }}

# --- Data ---------------------------------------------------------------------

# Install the R data packages (rcellminerData is always included), e.g. `just r-deps ctrpData`
r-deps *packages:
    Rscript scripts/install_r_deps.R {{ packages }}

# Export R data packages to data/ as CSV, e.g. `just export rcellminerData nciSarcomaData`
export *packages="rcellminerData nciSarcomaData":
    Rscript scripts/export_cellminer.R data {{ packages }}

# --- Reports ------------------------------------------------------------------

# Execute notebooks/<name>.py and render it to docs/<name>.html
report name:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    uv run jupytext --to ipynb "notebooks/{{ name }}.py" -o "$tmp/{{ name }}.ipynb"
    uv run jupyter nbconvert --execute --to html --output-dir docs "$tmp/{{ name }}.ipynb"
    uv run python -m cell_mining.reports

# Build docs/gap_partners.html straight from the store (no notebook, no kernel)
gap-partners:
    uv run python -m cell_mining.reports.gap_partners
    uv run python -m cell_mining.reports

# Follow a running report's progress, e.g. `just progress nci60_feature_correlation`
progress name:
    tail -f .progress/{{ name }}.log

# Render a report over every feature instead of the development subset
report-full name:
    CELL_MINING_FULL=1 just report {{ name }}

# Render every notebook in notebooks/ to docs/, then the pages built directly
reports:
    #!/usr/bin/env bash
    set -euo pipefail
    for f in notebooks/*.py; do just report "$(basename "$f" .py)"; done
    just gap-partners

# --- CellMinerCDB Shiny app ---------------------------------------------------

# Install the R packages the Shiny app needs
app-deps:
    Rscript scripts/install_app_deps.R

# Run the Shiny app from a copy in .app/ so the cellminercdb/ clone stays untouched
app port="3838":
    rsync -a --delete --exclude .git --exclude srcContent.rds cellminercdb/ .app/
    cd .app && R --no-save -e "shiny::runApp(port = {{ port }}, launch.browser = TRUE)"

# Build the app's Docker image
docker-build *args:
    docker build -t cellminercdb {{ args }} .

# Run the app's Docker image on http://localhost:3838
docker-run:
    docker run --rm -p 3838:3838 cellminercdb
