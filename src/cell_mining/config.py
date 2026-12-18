"""Project settings, read from the environment or a .env file.

Every setting can be overridden with a ``CELL_MINING_`` environment variable or
a line in ``.env`` at the repo root::

    CELL_MINING_DATA_DIR=/somewhere/else/data
    CELL_MINING_FULL=1

Import the ready-made instance rather than constructing your own::

    from cell_mining.config import settings
    settings.data_dir
"""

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
    full: bool = Field(
        default=False,
        description=(
            "Run analyses over every feature instead of a development subset. "
            "The full NCI-60 run covers ~194k features and 18.9 billion pairs."
        ),
    )


settings = Settings()
