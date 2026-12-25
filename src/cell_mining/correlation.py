"""Pearson correlation between features, pairwise-complete.

Features are stacked into one wide matrix keyed by ``type:id`` (e.g.
``exp:SLFN11``). The full NCI-60 matrix is ~194k features, so :func:`rank_pairs`
streams the pairs and keeps only the strongest; :func:`pearson` builds a dense
matrix and is for subsets, such as a heatmap.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import get_type_hints

import numpy as np
import polars as pl
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from cell_mining import data


@dataclasses.dataclass
class PairRow:
    """One correlated feature pair; also the result table's schema."""

    feature_a: str
    feature_b: str
    type_a: str
    type_b: str
    name_a: str
    name_b: str
    r: float
    n: int
    p: float
    same_gene: bool
    cross_type: bool


@dataclasses.dataclass
class LeanPairRow:
    """One pair as two row indices into ``info``; schema of the lean ranking."""

    a: int
    b: int
    r: float
    n: int


@dataclasses.dataclass
class InfoRow:
    """One feature of the stacked matrix; schema for ``feature_matrix`` info."""

    feature: str
    type: str
    id: str
    name: str


# Passing these as pl.DataFrame(schema=...) validates columns and dtypes.
PAIR_SCHEMA = get_type_hints(PairRow)
LEAN_SCHEMA = get_type_hints(LeanPairRow)
INFO_SCHEMA = get_type_hints(InfoRow)

#: How close to 1 counts as perfect, for ``rank_pairs(drop_perfect=True)``.
#:
#: Not an arbitrary epsilon. :func:`_corr_block` sums squares and subtracts the
#: square of the sum, which loses precision, so a pair that is exactly 1 in
#: exact arithmetic can come back as 0.99999999999998 — testing ``>= 1.0`` would
#: miss it. Over a 20k-feature sample of the real matrix, ``1 - |r|`` lands
#: either below 1e-13 (937 pairs, duplicate measurements) or above 1e-8 (every
#: other pair), with nothing in between; 1e-12 sits in that empty band.
PERFECT_ATOL = 1e-12


def minority_at_least(values: np.ndarray, k: int) -> np.ndarray:
    """Whether each row has at least ``k`` values differing from its commonest one.

    A feature that is one value in all but a line or two carries almost no
    information, yet correlates perfectly with any other feature that happens to
    break at the same line: ``xsq:OR4C11`` is zero in 59 of 60 cell lines, and
    its r against a two-valued drug column is exactly 1. Counting *distinct*
    values does not catch this — 52 zeros plus three different values is four
    distinct values and still three informative lines — so count the lines that
    sit away from the modal value instead.

    Args:
        values: (features x cell lines), NaN where not measured.
        k: how many lines must differ from the modal value.

    Returns:
        A boolean per row. Rows measured in fewer than ``k`` lines are False.
    """
    rows, lines = values.shape
    n = np.isfinite(values).sum(axis=1)
    if k <= 0:
        return np.ones(rows, dtype=bool)

    # Sorted ascending, NaN last, so the n measured values occupy [0, n).
    xs = np.sort(values, axis=1)
    # The modal value is a run of equal values in xs. Rejecting a row means
    # finding a run of length >= n - k + 1, and a run that long must cover one
    # of the k windows starting at j = 0 .. k-1 -- so k comparisons settle it,
    # whatever n is, rather than a tally per distinct value.
    index = np.arange(rows)
    big_run = np.zeros(rows, dtype=bool)
    enough = n >= k
    for j in range(min(k, lines)):
        far = j + n - k  # the other end of a run of length n - k + 1
        ok = enough & (far < lines) & (far >= j)
        hit = np.zeros(rows, dtype=bool)
        hit[ok] = xs[index[ok], j] == xs[index[ok], far[ok]]
        big_run |= hit
    return enough & ~big_run


def feature_matrix(
    package: str,
    types: list[str],
    *,
    min_valid: int = 50,
    top_var: int | None = None,
    min_mutated: int = 3,
    min_minority: int = 3,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stack data types into one wide features x cell lines matrix.

    Args:
        package: exported data package, e.g. "rcellminerData".
        types: molecular data types and/or "act" (drug activity).
        min_valid: keep features measured in at least this many cell lines.
        top_var: keep only the N most variable features per type; None keeps all.
        min_mutated: for "mut", require at least this many mutated cell lines.
        min_minority: require this many cell lines to differ from the feature's
            modal value, for every type. The same rule as ``min_mutated``, which
            is why "mut" is unaffected by it, generalised to the types that
            needed it too: it drops 571 "xsq" and 606 "act" features and nothing
            else. See :func:`minority_at_least`.

    Returns:
        (matrix, info): matrix has a ``feature`` column ("type:id") plus one
        column per cell line; info follows :class:`InfoRow`.
    """
    mats, infos = [], []
    for t in types:
        if t == "act":
            df = data.drug_activity(package)
            annot = data.drug_annot(package)
            names = dict(zip(annot[data.FEATURE], annot["NAME"], strict=True)) if "NAME" in annot.columns else {}
        else:
            df = data.mol(package, t)
            names = {}

        values = df.select(data.cell_lines(df)).to_numpy()
        finite = np.isfinite(values)
        keep = finite.sum(axis=1) >= min_valid
        if t == "mut":
            keep &= (np.where(finite, values, 0.0) > 0).sum(axis=1) >= min_mutated

        measured = np.where(finite, values, np.nan)
        keep &= minority_at_least(measured, min_minority)

        var = np.nanvar(measured, axis=1)
        keep &= np.isfinite(var) & (var > 0)
        if top_var is not None and keep.sum() > top_var:
            best = np.where(keep, var, -np.inf).argsort()[::-1][:top_var]
            keep = np.zeros_like(keep)
            keep[best] = True

        sub = df.filter(keep)
        ids = sub.get_column(data.FEATURE).to_list()
        mats.append(sub.with_columns((pl.lit(f"{t}:") + pl.col(data.FEATURE)).alias(data.FEATURE)))
        infos.append(
            pl.DataFrame(
                {
                    "feature": [f"{t}:{i}" for i in ids],
                    "type": [t] * len(ids),
                    "id": ids,
                    "name": [str(names.get(i, i)) for i in ids],
                },
                schema=INFO_SCHEMA,
            )
        )

    return pl.concat(mats), pl.concat(infos)


def _prepare(matrix: pl.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Labels plus the arrays the block kernel needs."""
    labels, x = data.to_numpy(matrix)
    mask = np.isfinite(x)
    xz = np.where(mask, x, 0.0)
    return labels, xz, mask.astype(np.float64), xz**2


def _corr_block(
    rows: slice,
    first_col: int,
    xz: np.ndarray,
    mf: np.ndarray,
    xz2: np.ndarray,
    min_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete Pearson r for ``rows`` against columns ``first_col:``.

    Expressed as matrix products over the missingness mask, so every pair's
    sums are computed at once. Entries are NaN where the pair shares fewer than
    ``min_n`` cell lines, or either feature is constant within the shared subset.
    """
    xi, mi = xz[rows], mf[rows]
    mfc, xzc, xz2c = mf[first_col:], xz[first_col:], xz2[first_col:]
    n = mi @ mfc.T
    sx = xi @ mfc.T
    sy = mi @ xzc.T
    sxx = (xi**2) @ mfc.T
    syy = mi @ xz2c.T
    sxy = xi @ xzc.T
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = sxx - sx**2 / n
        vy = syy - sy**2 / n
        r = (sxy - sx * sy / n) / np.sqrt(vx * vy)
    r[(n < min_n) | (vx <= 0) | (vy <= 0)] = np.nan
    return np.clip(r, -1.0, 1.0), n


def pearson(
    matrix: pl.DataFrame,
    *,
    min_n: int = 40,
    block: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense Pearson matrix in the row order of ``matrix``, as (r, n).

    O(k^2) memory, so use on a subset; :func:`rank_pairs` handles the full set.
    """
    labels, xz, mf, xz2 = _prepare(matrix)
    k = len(labels)
    r = np.empty((k, k), dtype=np.float32)
    n = np.empty((k, k), dtype=np.int32)
    for s in range(0, k, block):
        e = min(s + block, k)
        rb, nb = _corr_block(slice(s, e), 0, xz, mf, xz2, min_n)
        r[s:e], n[s:e] = rb, nb
    np.fill_diagonal(r, 1.0)
    return r, n


def cluster_order(r: np.ndarray, method: str = "average") -> np.ndarray:
    """Row order from hierarchical clustering on 1 - r."""
    d = 1.0 - np.nan_to_num(r.astype(np.float64), nan=0.0)
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    z = hierarchy.linkage(squareform(np.clip(d, 0.0, 2.0), checks=False), method=method)
    return hierarchy.leaves_list(z)


def type_summary(r: np.ndarray, info: pl.DataFrame, threshold: float = 0.5) -> pl.DataFrame:
    """Fraction of feature pairs with |r| >= threshold, per pair of data types.

    Returns a square table with a ``type`` column plus one column per type.
    """
    strong = (np.abs(r) >= threshold).astype(float)
    strong[~np.isfinite(r)] = np.nan
    np.fill_diagonal(strong, np.nan)
    kinds = info.get_column("type").to_numpy()
    order = list(dict.fromkeys(kinds.tolist()))
    pos = {t: np.flatnonzero(kinds == t) for t in order}
    cols: dict[str, list] = {"type": order}
    for t2 in order:
        cols[t2] = [float(np.nanmean(strong[np.ix_(pos[t1], pos[t2])])) for t1 in order]
    return pl.DataFrame(cols)


def _top_k(values: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest values, unordered."""
    if values.size <= k:
        return np.arange(values.size)
    return np.argpartition(-values, k - 1)[:k]


Candidates = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _consolidate(parts: list[Candidates], top: int, floor: float) -> tuple[list[Candidates], int, float]:
    """Reduce candidates to the best ``top``, returning the new cutoff.

    The cutoff never falls below ``floor``: with fewer than ``top`` candidates
    there is nothing to raise it, but ``min_abs_r`` still has to hold.
    """
    if not parts:
        return [], 0, floor
    a, b, r, n = (np.concatenate([p[i] for p in parts]) for i in range(4))
    sel = _top_k(np.abs(r), top)
    a, b, r, n = a[sel], b[sel], r[sel], n[sel]
    cutoff = float(np.abs(r).min()) if r.size >= top else floor
    return [(a, b, r, n)], int(r.size), max(cutoff, floor)


def widen(lean: pl.DataFrame, info: pl.DataFrame) -> pl.DataFrame:
    """Expand :class:`LeanPairRow` index pairs into the full :class:`PairRow` table.

    ``info`` must be the table the ranking ran against: the indices are row
    numbers in it. The p-value is computed here rather than stored, being a
    function of r and n alone.
    """
    a = lean.get_column("a").to_numpy()
    b = lean.get_column("b").to_numpy()
    rr = lean.get_column("r").to_numpy()
    nn = lean.get_column("n").to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        t = rr * np.sqrt((nn - 2) / np.maximum(1.0 - rr**2, 1e-12))
    p = 2 * stats.t.sf(np.abs(t), np.maximum(nn - 2, 1))

    lab = info.get_column("feature").to_numpy()
    kinds = info.get_column("type").to_numpy()
    ids = info.get_column("id").to_numpy()
    names = info.get_column("name").to_numpy()

    return pl.DataFrame(
        {
            "feature_a": lab[a].tolist(),
            "feature_b": lab[b].tolist(),
            "type_a": kinds[a].tolist(),
            "type_b": kinds[b].tolist(),
            "name_a": names[a].tolist(),
            "name_b": names[b].tolist(),
            "r": rr.tolist(),
            "n": nn.tolist(),
            "p": p.tolist(),
            "same_gene": (ids[a] == ids[b]).tolist(),
            "cross_type": (kinds[a] != kinds[b]).tolist(),
        },
        schema=PAIR_SCHEMA,
    )


def rank_pairs(
    matrix: pl.DataFrame,
    info: pl.DataFrame,
    *,
    top: int = 1_000_000,
    min_abs_r: float = 0.0,
    drop_perfect: bool = False,
    min_n: int = 40,
    block: int = 128,
    hist_bins: int = 200,
    lean: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stream every feature pair, keeping the ``top`` strongest by |r|.

    The dense matrix is never built: only ``block`` rows at a time, plus at most
    ``2 * top`` candidates, so peak memory is ~``block * n_features * 48`` bytes.

    Args:
        top: pairs to keep, with exact values and ranking. A cap, not a target:
            with ``min_abs_r`` set, far more pairs can qualify than fit in
            memory, and only the strongest ``top`` of them are returned.
        min_abs_r: keep only pairs with ``|r| > min_abs_r``. Applied in the
            kernel, so it costs nothing and bounds nothing: see ``top``.
        drop_perfect: discard pairs with ``|r| == 1`` to within
            :data:`PERFECT_ATOL`. These are not findings but the same
            measurement twice — one gene exported under two names, or
            neighbouring genes on one copy-number segment, which hold an
            identical value in every line.
        min_n: minimum shared cell lines for a pair to count.
        block: rows per step.
        hist_bins: bins for the histogram over *all* pairs, not just kept ones.
        lean: return :class:`LeanPairRow` — two row indices into ``info`` plus r
            and n — rather than :class:`PairRow`. Past a few million pairs the
            repeated names and types cost more memory than everything else
            together, so this is the form to store; :func:`widen` puts the rest
            back for a slice small enough to read.
        progress: called as ``progress(done, total)`` after each block.

    Returns:
        (pairs, histogram): pairs follows :class:`PairRow`, or
        :class:`LeanPairRow` when ``lean``, strongest first; histogram has
        columns ``r_low``, ``r_high``, ``count``.
    """
    labels, xz, mf, xz2 = _prepare(matrix)
    k = len(labels)
    edges = np.linspace(-1.0, 1.0, hist_bins + 1)
    counts = np.zeros(hist_bins, dtype=np.int64)

    parts: list[Candidates] = []
    held = 0
    thresh = min_abs_r  # the floor; raised above it by consolidation

    for s in range(0, k, block):
        e = min(s + block, k)
        rb, nb = _corr_block(slice(s, e), s, xz, mf, xz2, min_n)

        # Strict upper triangle: global column s+j must exceed global row s+i.
        rb[np.arange(k - s)[None, :] <= np.arange(e - s)[:, None]] = np.nan

        finite = np.isfinite(rb)
        vals = rb[finite]
        if vals.size:
            # bincount on quantized values: cheaper than np.histogram here.
            idx = np.clip(((vals + 1.0) * (hist_bins / 2.0)).astype(np.int32), 0, hist_bins - 1)
            counts += np.bincount(idx, minlength=hist_bins)

        # -1.0 marks "never keep": below the kernel's own floor of 0.
        absr = np.where(finite, np.abs(rb), -1.0)
        if drop_perfect:
            absr[absr >= 1.0 - PERFECT_ATOL] = -1.0
        if int((absr > thresh).sum()) > top:
            # Too many to materialize: take this block's best `top`.
            ii, jj = np.unravel_index(_top_k(absr.ravel(), top), absr.shape)
            keep = absr[ii, jj] > thresh
            ii, jj = ii[keep], jj[keep]
        else:
            ii, jj = np.nonzero(absr > thresh)

        if ii.size:
            parts.append(
                (
                    (ii + s).astype(np.int64),
                    (jj + s).astype(np.int64),
                    rb[ii, jj].astype(np.float64),
                    nb[ii, jj].astype(np.int64),
                )
            )
            held += int(ii.size)
            if held > 2 * top:
                parts, held, thresh = _consolidate(parts, top, min_abs_r)

        if progress is not None:
            progress(e, k)

    parts, _, _ = _consolidate(parts, top, min_abs_r)
    if parts:
        a, b, rr, nn = parts[0]
    else:
        a = b = nn = np.empty(0, np.int64)
        rr = np.empty(0, np.float64)

    order = np.argsort(-np.abs(rr), kind="stable")
    a, b, rr, nn = a[order], b[order], rr[order], nn[order]

    pairs = pl.DataFrame({"a": a, "b": b, "r": rr, "n": nn}, schema=LEAN_SCHEMA)
    if not lean:
        pairs = widen(pairs, info)
    histogram = pl.DataFrame({"r_low": edges[:-1], "r_high": edges[1:], "count": counts})
    return pairs, histogram
