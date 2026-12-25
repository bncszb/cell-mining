"""Shared fixtures: the simulated scenarios, and a fake export in ``tmp_path``."""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import polars as pl
import pytest

from cell_mining import datasets, simulate
from cell_mining.config import settings


@pytest.fixture(scope="session")
def scenarios() -> dict[str, simulate.Scenario]:
    return simulate.by_name()


@pytest.fixture(scope="session")
def correlation_matrix() -> tuple[pl.DataFrame, pl.DataFrame]:
    return simulate.to_matrix(simulate.correlation_scenarios())


@pytest.fixture(scope="session")
def gap_matrix() -> tuple[pl.DataFrame, pl.DataFrame]:
    return simulate.to_matrix(simulate.gap_scenarios())


@pytest.fixture
def export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty export directory, used as ``settings.data_dir``.

    ``datasets.load`` is cached, so the cache is cleared either side.
    """
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    datasets.load.cache_clear()
    yield tmp_path
    datasets.load.cache_clear()


@pytest.fixture
def write_manifest() -> Callable[..., Path]:
    """Write a package manifest; returns its directory."""

    def write(root: Path, package: str, n_lines: int, mol: list[str], drug: list[str]) -> Path:
        d = root / package
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(
            json.dumps(
                {
                    "package": package,
                    "version": "1.2.3",
                    "mol": {t: {"n_features": 10, "n_samples": n_lines} for t in mol},
                    "drug": {t: {"n_features": 5, "n_samples": n_lines} for t in drug},
                }
            )
        )
        return d

    return write


@pytest.fixture
def write_csv() -> Callable[[Path, pl.DataFrame], None]:
    """Write a gzipped CSV, as the R export does."""

    def write(path: Path, df: pl.DataFrame) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(df.write_csv().encode()))

    return write
