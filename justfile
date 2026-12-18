# Project tasks. Run `just` to list them.

# macOS toolchain workarounds for building R packages from source (see CLAUDE.md)
export DEVELOPER_DIR := if os() == "macos" { "/Library/Developer/CommandLineTools" } else { env("DEVELOPER_DIR", "") }
export R_MAKEVARS_USER := if os() == "macos" { justfile_directory() / "scripts/Makevars.macos" } else { env("R_MAKEVARS_USER", "") }

default:
    @just --list

# --- Checks -------------------------------------------------------------------

# Lint and type-check src/ and notebooks/
check:
    uv run ruff check src notebooks
    uv run ruff format --check src notebooks
    uv run ty check

# Apply ruff's autofixes and formatting
fix:
    uv run ruff check --fix src notebooks
    uv run ruff format src notebooks

# --- Data ---------------------------------------------------------------------

# Install the R data packages (rcellminerData is always included), e.g. `just r-deps ctrpData`
r-deps *packages:
    Rscript scripts/install_r_deps.R {{packages}}

# Export R data packages to data/ as CSV, e.g. `just export rcellminerData nciSarcomaData`
export *packages="rcellminerData nciSarcomaData":
    Rscript scripts/export_cellminer.R data {{packages}}

# --- Reports ------------------------------------------------------------------

# Execute notebooks/<name>.py and render it to docs/<name>.html
report name:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    uv run jupytext --to ipynb "notebooks/{{name}}.py" -o "$tmp/{{name}}.ipynb"
    uv run jupyter nbconvert --execute --to html --output-dir docs "$tmp/{{name}}.ipynb"
    uv run python -m cell_mining.reports

# Render every notebook in notebooks/ to docs/
reports:
    #!/usr/bin/env bash
    set -euo pipefail
    for f in notebooks/*.py; do just report "$(basename "$f" .py)"; done

# --- CellMinerCDB Shiny app ---------------------------------------------------

# Install the R packages the Shiny app needs
app-deps:
    Rscript scripts/install_app_deps.R

# Run the Shiny app from a copy in .app/ so the cellminercdb/ clone stays untouched
app port="3838":
    rsync -a --delete --exclude .git --exclude srcContent.rds cellminercdb/ .app/
    cd .app && R --no-save -e "shiny::runApp(port = {{port}}, launch.browser = TRUE)"

# Build the app's Docker image
docker-build *args:
    docker build -t cellminercdb {{args}} .

# Run the app's Docker image on http://localhost:3838
docker-run:
    docker run --rm -p 3838:3838 cellminercdb
