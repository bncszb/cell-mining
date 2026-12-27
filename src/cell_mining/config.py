from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Where the data lives and how much of it to process."""

    model_config = SettingsConfigDict(
        env_prefix="CELL_MINING_",
        env_file=REPO_ROOT / ".env",
        extra="ignore",
    )

    data_dir: Path = Field(
        default=REPO_ROOT / "data",
        description="Exported CellMiner CSVs, written by scripts/export_cellminer.R.",
    )
    docs_dir: Path = Field(
        default=REPO_ROOT / "docs",
        description="Rendered HTML reports, published on GitHub Pages.",
    )
    notebooks_dir: Path = Field(
        default=REPO_ROOT / "notebooks",
        description="Jupytext percent-format notebooks, rendered by `just report`.",
    )
    progress_dir: Path = Field(
        default=REPO_ROOT / ".progress",
        description="Progress logs for long runs; follow with `just progress <name>`.",
    )
    dataset: str = Field(
        default="rcellminerData",
        description="Default exported package to analyse; see cell_mining.datasets.",
    )
    database_url: str | None = Field(
        default=None,
        description="SQLAlchemy URL; None means sqlite at <data_dir>/cell_mining.db.",
    )
    repo: str = Field(
        default="bncszb/cell-mining",
        description="GitHub owner/name, used to build raw.githubusercontent.com URLs.",
    )
    branch: str = Field(default="main", description="Branch those raw URLs point at.")
    full: bool = Field(
        default=False,
        description="Run over every feature instead of a development subset.",
    )


settings = Settings()
