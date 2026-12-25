"""A dataset is read from its manifest; nothing here touches ``data/``."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from cell_mining import datasets


def test_reads_the_manifest(export: Path, write_manifest: Callable[..., Path]) -> None:
    write_manifest(export, "fake", 60, ["exp", "cop"], ["act"])
    d = datasets.load("fake")
    assert (d.package, d.version, d.n_lines) == ("fake", "1.2.3", 60)
    assert d.mol_types == ("exp", "cop")
    assert d.drug_types == ("act",)
    assert d.types == ("exp", "cop", "act")


def test_available_lists_every_export(export: Path, write_manifest: Callable[..., Path]) -> None:
    write_manifest(export, "b", 60, ["exp"], ["act"])
    write_manifest(export, "a", 71, ["exp"], ["act"])
    assert datasets.available() == ["a", "b"]


@pytest.mark.parametrize(("n_lines", "bits"), [(1, 64), (60, 64), (64, 64), (65, 128), (71, 128), (200, 256)])
def test_mask_covers_every_line_in_whole_words(
    export: Path, write_manifest: Callable[..., Path], n_lines: int, bits: int
) -> None:
    """The 64-bit mask in ``gaps`` is not wide enough for every panel."""
    write_manifest(export, "fake", n_lines, ["exp"], ["act"])
    d = datasets.load("fake")
    assert d.mask_bits == bits
    assert d.mask_bits >= d.n_lines


def test_check_rejects_a_type_the_dataset_lacks(export: Path, write_manifest: Callable[..., Path]) -> None:
    write_manifest(export, "fake", 71, ["exp", "mir"], ["act"])
    d = datasets.load("fake")
    assert d.check("exp") == "exp"
    with pytest.raises(KeyError, match="no 'cop'"):
        d.check("cop")


def test_scaled_and_binary_are_per_type(export: Path, write_manifest: Callable[..., Path]) -> None:
    write_manifest(export, "fake", 60, ["exp", "xai", "mut"], ["act"])
    d = datasets.load("fake")
    assert [t for t in d.types if d.is_scaled(t)] == ["exp", "act"]
    assert [t for t in d.types if d.is_binary(t)] == ["mut"]


def test_disagreeing_line_counts_are_an_error(export: Path) -> None:
    d = export / "fake"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "package": "fake",
                "version": "1",
                "mol": {"exp": {"n_features": 10, "n_samples": 60}},
                "drug": {"act": {"n_features": 5, "n_samples": 59}},
            }
        )
    )
    with pytest.raises(ValueError, match="cell lines across its types"):
        datasets.load("fake")


def test_a_missing_export_says_how_to_build_it(export: Path) -> None:
    with pytest.raises(FileNotFoundError, match="export_cellminer.R"):
        datasets.load("absent")
