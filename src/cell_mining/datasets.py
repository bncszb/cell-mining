"""What a dataset is: its cell lines, its data types, and how their values read.

Replaces passing ``package: str`` around. Facts the manifest records are read
from it; the rest live in the registries below.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

from cell_mining.config import settings

#: Types holding z-scores across the panel rather than measurements. A value
#: means "this line against the others", so it carries no absolute reading and
#: cannot be compared with the same gene in another type.
SCALED = frozenset({"exp", "act"})

#: Types taking two values by construction, so a gap *is* their whole range.
BINARY = frozenset({"mut", "mda"})

#: Cell lines per bitmask word, in :mod:`cell_mining.gaps`. One integer in
#: Python, JavaScript and SQL alike.
MASK_WORD = 64


@dataclasses.dataclass(frozen=True)
class Dataset:
    """One exported CellMiner package."""

    package: str
    version: str
    n_lines: int
    mol_types: tuple[str, ...]
    drug_types: tuple[str, ...]

    @property
    def types(self) -> tuple[str, ...]:
        """Every data type, molecular then drug."""
        return self.mol_types + self.drug_types

    @property
    def dir(self) -> Path:
        """Where the R export wrote this package."""
        return settings.data_dir / self.package

    @property
    def mask_bits(self) -> int:
        """Bitmask width covering every cell line, rounded up to whole words."""
        return MASK_WORD * math.ceil(self.n_lines / MASK_WORD)

    def is_scaled(self, type: str) -> bool:
        """Whether this type's values are z-scores; see :data:`SCALED`."""
        return type in SCALED

    def is_binary(self, type: str) -> bool:
        """Whether this type takes two values by construction; see :data:`BINARY`."""
        return type in BINARY

    def check(self, type: str) -> str:
        """Return ``type`` if this dataset has it, else raise."""
        if type not in self.types:
            raise KeyError(f"{self.package} has no {type!r}; it has {', '.join(self.types)}")
        return type


def available() -> list[str]:
    """Packages exported under ``settings.data_dir``."""
    return sorted(p.parent.name for p in settings.data_dir.glob("*/manifest.json"))


@functools.cache
def load(package: str | None = None) -> Dataset:
    """Read a package's manifest into a :class:`Dataset`.

    Args:
        package: directory under ``settings.data_dir``; None for
            ``settings.dataset``.
    """
    package = package or settings.dataset
    path = settings.data_dir / package / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No export for {package!r} in {settings.data_dir}. Run: Rscript scripts/export_cellminer.R data {package}"
        )
    m = json.loads(path.read_text())

    counts = {t["n_samples"] for section in ("mol", "drug") for t in m[section].values()}
    if len(counts) != 1:
        raise ValueError(f"{package} reports {sorted(counts)} cell lines across its types; expected one count")

    return Dataset(
        package=m["package"],
        version=m["version"],
        n_lines=counts.pop(),
        mol_types=tuple(m["mol"]),
        drug_types=tuple(m["drug"]),
    )
