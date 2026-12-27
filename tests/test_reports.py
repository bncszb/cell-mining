"""The report package: exported tables, and the notebooks it generates.

The generated notebook is checked by compiling it, not by running it: running
would need the real store. Compiling catches what a template actually gets
wrong, which is quoting and escaping.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import polars as pl
import pytest

from cell_mining import simulate
from cell_mining.config import settings
from cell_mining.reports import notebook
from cell_mining.reports.export import export_table


@pytest.fixture
def notebooks_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "notebooks_dir", tmp_path / "notebooks")
    return tmp_path / "notebooks"


@pytest.fixture
def docs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "docs_dir", tmp_path / "docs")
    return tmp_path / "docs"


def test_export_table_rounds_to_significant_figures(docs_dir: Path) -> None:
    """Decimal places would flatten a tiny p-value to zero."""
    df = pl.DataFrame({"r": [0.123456789], "p": [1.6e-37]})
    out = export_table(df, "t", round_to=4)
    assert out == docs_dir / "data" / "t.csv"
    back = pl.read_csv(out)
    assert back["r"].item() == pytest.approx(0.1235)
    assert back["p"].item() == pytest.approx(1.6e-37)


def test_generated_notebook_is_valid_python(notebooks_dir: Path) -> None:
    out = notebook.gap_partners(simulate.dataset(), top_gaps=3, top_partners=2)
    assert out == notebooks_dir / "gap_partners.py"
    compile(out.read_text(), str(out), "exec")


def test_generated_notebook_carries_its_parameters(notebooks_dir: Path) -> None:
    out = notebook.gap_partners(simulate.dataset(), top_gaps=7, top_partners=4, min_abs_r=0.65)
    source = out.read_text()
    assert "TOP_GAPS = 7" in source
    assert "TOP_PARTNERS = 4" in source
    assert "MIN_ABS_R = 0.65" in source
    assert 'datasets.load("sim")' in source


def test_generated_notebook_needs_no_reformatting(notebooks_dir: Path) -> None:
    """``just check`` formats notebooks/ too, so a generated one must land formatted.

    Otherwise every generation shows up as a diff the next check undoes.
    """
    if shutil.which("ruff") is None:
        pytest.skip("ruff is not on PATH")
    out = notebook.gap_partners(simulate.dataset())
    assert 'TYPES = ["sim"]' in out.read_text(), "repr would write single quotes here"
    for args in (["check"], ["format", "--check"]):
        done = subprocess.run(["ruff", *args, str(out)], check=False, capture_output=True, text=True)
        assert done.returncode == 0, f"ruff {args[0]}:\n{done.stdout}{done.stderr}"


def test_generated_notebook_opens_with_a_percent_cell(notebooks_dir: Path) -> None:
    """jupytext reads the percent format; a stray leading line breaks the parse."""
    source = notebook.gap_partners(simulate.dataset()).read_text()
    assert source.startswith("# %% [markdown]\n")
    assert source.endswith("\n")


def test_write_can_refuse_to_clobber(notebooks_dir: Path) -> None:
    """A generated notebook someone has since edited by hand is worth keeping."""
    notebook.write("n", "# %%\n1\n")
    notebook.write("n", "# %%\n2\n")  # overwrite is the default
    assert (notebooks_dir / "n.py").read_text() == "# %%\n2\n"
    with pytest.raises(FileExistsError, match="overwrite=True"):
        notebook.write("n", "# %%\n3\n", overwrite=False)
    assert (notebooks_dir / "n.py").read_text() == "# %%\n2\n"


def test_write_adds_the_trailing_newline(notebooks_dir: Path) -> None:
    assert notebook.write("n", "# %%\n1").read_text() == "# %%\n1\n"
