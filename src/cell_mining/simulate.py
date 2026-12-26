"""Simulated features with a known signal, for tests and for checking plots by eye.

Every scenario has 60 cell lines (the NCI-60 size) and a fixed seed, so it is
the same on every run. There are three kinds:

- ``correlation``: feature pairs with a known Pearson r. Exact scenarios are
  orthogonalized so the sample r equals the target, not just its expectation.
- ``gap``: single features whose values do or do not split in two.
- ``lethality``: synthetic-lethal pairs. Each gene is lost (near zero) in some
  lines and expressed in the rest; a line in which both are lost dies, so it is
  missing from the panel and the low/low corner of the scatter is empty.

:func:`catalog` returns every scenario; :func:`to_matrix` stacks them in the
wide layout that ``correlation`` and ``distribution`` take.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

from cell_mining import matrices
from cell_mining.datasets import Dataset

N = 60
Kind = Literal["correlation", "gap", "lethality"]


@dataclass(frozen=True)
class Scenario:
    """One simulated feature (gap) or feature pair (correlation, lethality)."""

    name: str
    kind: Kind
    description: str
    values: np.ndarray  # (n_features, n_cell_lines): 1 row for gap, 2 for pairs

    @property
    def features(self) -> list[str]:
        """Feature ids, as they appear in :func:`to_matrix`."""
        if len(self.values) == 1:
            return [f"sim:{self.name}"]
        return [f"sim:{self.name}_{s}" for s in "ab"[: len(self.values)]]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _exact_corr(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    """Two standardized rows whose sample Pearson r is exactly ``rho``."""
    z = rng.standard_normal((2, n))
    z -= z.mean(axis=1, keepdims=True)
    x = z[0] / np.linalg.norm(z[0])
    e = z[1] - (z[1] @ x) * x  # orthogonal to x, so r(x, e) = 0 exactly
    e /= np.linalg.norm(e)
    y = rho * x + np.sqrt(1 - rho**2) * e
    return np.stack([x, y]) * np.sqrt(n)


# --- correlation -----------------------------------------------------------------


def _corr(name: str, rho: float, seed: int, description: str) -> Scenario:
    # On a log2-expression-like scale: mean 6, sd 1.
    return Scenario(name, "correlation", description, 6.0 + _exact_corr(_rng(seed), N, rho))


def corr_outlier(seed: int = 15) -> Scenario:
    """59 unrelated lines plus one far away on both axes: a high r from one point."""
    v = 6.0 + _exact_corr(_rng(seed), N - 1, 0.0)
    v = np.concatenate([v, [[18.0], [18.0]]], axis=1)
    return Scenario(
        "corr_outlier",
        "correlation",
        "No relation in 59 lines; one line far out on both axes drives Pearson r to ~0.7. A trap, not a signal.",
        v,
    )


def corr_duplicate(seed: int = 16) -> Scenario:
    """The same measurement twice, on a different scale: r = 1 to the last bit.

    Real in this data, and in two ways: one gene exported under two names (the
    `exp` and `mda` copies of a transcript), and neighbouring genes sharing one
    copy-number segment, which hold the identical value in every line.
    """
    a = 6.0 + _rng(seed).standard_normal(N)
    return Scenario(
        "corr_duplicate",
        "correlation",
        "One feature measured twice: b = 2a + 3, so r = 1 exactly. Not a finding, and what drop_perfect removes.",
        np.stack([a, 2.0 * a + 3.0]),
    )


def corr_degenerate(seed: int = 17) -> Scenario:
    """Both features flat except at one shared line: r = 1 on a single point.

    The real pair this copies is ``xsq:OR4C11`` against ``act:127442``: 53 of
    their 54 shared lines hold one value each, LE:RPMI-8226 holds another, and
    Pearson reads 1.0. Drop that one line and neither feature varies at all.
    Caught by :func:`cell_mining.matrices.minority_at_least`, not by a cut
    on |r|, since the value is a genuine 1.
    """
    a = np.zeros(N)
    b = np.full(N, -0.136)
    a[_rng(seed).integers(N)] = 0.281
    b[a > 0] = 7.212
    return Scenario(
        "corr_degenerate",
        "correlation",
        "Flat except at one shared cell line, so r = 1 off a single point. Degenerate, not a finding.",
        np.stack([a, b]),
    )


# --- gap -------------------------------------------------------------------------


def _gap(name: str, seed: int, description: str, draw: Callable[[np.random.Generator], np.ndarray]) -> Scenario:
    v = draw(_rng(seed))
    assert v.shape == (N,)
    return Scenario(name, "gap", description, v[None, :])


def gap_scenarios() -> list[Scenario]:
    return [
        _gap(
            "gap_two_clusters",
            21,
            "Two tight clusters, 20 lines at 4 and 40 at 8: one wide gap, n_low = 20.",
            lambda r: np.concatenate([r.normal(4, 0.25, 20), r.normal(8, 0.25, 40)]),
        ),
        _gap(
            "gap_silenced",
            22,
            "6 lines silenced near 1, 54 expressed around 7: a minority split, n_low = 6.",
            lambda r: np.concatenate([r.normal(1, 0.2, 6), r.normal(7, 0.5, 54)]),
        ),
        _gap(
            "gap_none",
            23,
            "One gaussian, no split: gap_frac near the yardstick of ~0.08.",
            lambda r: r.normal(6, 1, N),
        ),
        _gap(
            "gap_edge_outlier",
            24,
            "Gaussian plus one line far above: the outlier must not count as a split (min_group), gap_frac stays low.",
            lambda r: np.concatenate([r.normal(6, 1, N - 1), [14.0]]),
        ),
    ]


# --- synthetic lethality ---------------------------------------------------------

LOSS_RATE = 0.35  # fraction of lines in which a gene is lost
LOST_MAX = 3.0  # lost genes are uniform on [0, LOST_MAX]
EXPRESSED = (7.0, 1.2)  # expressed genes: normal(mean, sd)
LETHAL_PRODUCT = 8.0  # soft scenario: lines below a * b = LETHAL_PRODUCT tend to die


def _expression(rng: np.random.Generator, size: int) -> np.ndarray:
    """Nonnegative values like log2(FPKM + 1): lost in LOSS_RATE of lines, else expressed."""
    lost = rng.random(size) < LOSS_RATE
    v = np.where(lost, rng.uniform(0, LOST_MAX, size), rng.normal(*EXPRESSED, size))
    return np.clip(v, 0.0, None)


def _surviving(rng: np.random.Generator, survives: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Draw candidate lines until N survive; ``survives`` gives each one's survival probability."""
    kept: list[np.ndarray] = []
    total = 0
    while total < N:
        a, b = _expression(rng, 4 * N), _expression(rng, 4 * N)
        alive = rng.random(4 * N) < survives(a, b)
        kept.append(np.stack([a[alive], b[alive]]))
        total += int(alive.sum())
    return np.concatenate(kept, axis=1)[:, :N]


def lethality_scenarios() -> list[Scenario]:
    def soft(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(a * b - LETHAL_PRODUCT) / 1.5))

    def hard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return ~((a < LOST_MAX) & (b < LOST_MAX))

    anti = 5.0 + 2.5 * _exact_corr(_rng(34), N, -0.85)
    return [
        Scenario(
            "sl_hard",
            "lethality",
            "Clean synthetic lethality: every line with both genes lost dies, so the low/low corner is an empty square.",
            _surviving(_rng(31), hard),
        ),
        Scenario(
            "sl_soft",
            "lethality",
            f"Soft synthetic lethality: survival falls off below a * b = {LETHAL_PRODUCT:g}, so partial loss of one "
            "gene is tolerated when the other is high. The empty region has a hyperbola edge.",
            _surviving(_rng(32), soft),
        ),
        Scenario(
            "sl_none",
            "lethality",
            "Same loss rates, no lethality: lost/lost lines survive, so the low/low corner is filled (~7 lines).",
            _surviving(_rng(33), lambda a, b: np.ones_like(a)),
        ),
        Scenario(
            "sl_anticorrelated",
            "lethality",
            "Strong negative correlation (r = -0.85): the low/low corner is empty too, but so is high/high. "
            "A false positive for a corner-only test.",
            np.clip(anti, 0.0, None),
        ),
    ]


# --- catalog ---------------------------------------------------------------------


def correlation_scenarios() -> list[Scenario]:
    return [
        _corr("corr_strong_pos", 0.9, 11, "Strong positive linear relation, r = 0.90 exactly."),
        _corr("corr_strong_neg", -0.9, 12, "Strong negative linear relation, r = -0.90 exactly."),
        _corr("corr_moderate", 0.5, 13, "Moderate relation, r = 0.50 exactly."),
        _corr("corr_none", 0.0, 14, "No relation, r = 0 exactly."),
        corr_outlier(),
        corr_duplicate(),
        corr_degenerate(),
    ]


def catalog() -> list[Scenario]:
    """Every scenario, grouped by kind."""
    return correlation_scenarios() + gap_scenarios() + lethality_scenarios()


def by_name() -> dict[str, Scenario]:
    return {s.name: s for s in catalog()}


def dataset() -> Dataset:
    """The scenarios as a dataset, so they can be stored like a real export."""
    return Dataset(package="sim", version="0", n_lines=N, mol_types=("sim",), drug_types=())


def cell_line_names(n: int = N) -> list[str]:
    return [f"SIM:{i:02d}" for i in range(n)]


def from_array(features: list[str], values: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(matrix, info) for a (n_features, n_cell_lines) array; ids are ``features`` minus a ``sim:`` prefix."""
    names = cell_line_names(values.shape[1])
    matrix = pl.DataFrame(
        {matrices.FEATURE: features, **{c: values[:, i] for i, c in enumerate(names)}},
        schema={matrices.FEATURE: pl.String, **dict.fromkeys(names, pl.Float64)},
    )
    ids = [f.removeprefix("sim:") for f in features]
    info = pl.DataFrame(
        {"feature": features, "type": ["sim"] * len(features), "id": ids, "name": ids},
        schema=matrices.INFO_SCHEMA,
    )
    return matrix, info


def to_matrix(scenarios: list[Scenario]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stack scenarios into (matrix, info), like ``matrices.feature_matrix`` returns."""
    return from_array([f for s in scenarios for f in s.features], np.concatenate([s.values for s in scenarios]))
