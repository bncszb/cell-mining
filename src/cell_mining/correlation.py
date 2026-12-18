"""Feature-feature correlation across data types (e.g. all NCI-60 features).

Features from different data types are stacked into one matrix with ids like
``exp:SLFN11`` or ``act:609699`` (type prefix + feature id), then correlated
pairwise. Missing values are handled pairwise: each pair uses the cell lines
where both features are measured.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from cell_mining import data


def feature_matrix(
    package: str,
    types: list[str],
    *,
    min_valid: int = 50,
    top_var: int | None = None,
    min_mutated: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stack data types into one features x cell lines matrix.

    Args:
        package: exported data package, e.g. "rcellminerData".
        types: molecular data types and/or "act" (drug activity).
        min_valid: keep features measured in at least this many cell lines.
        top_var: keep only the N most variable features per type (None = all).
        min_mutated: for "mut", require at least this many mutated cell lines.

    Returns:
        (matrix, info): matrix indexed by "type:id"; info has columns
        type, id, name (drug name for "act", otherwise the id).
    """
    blocks, infos = [], []
    for t in types:
        if t == "act":
            df = data.drug_activity(package)
            names = data.drug_annot(package).get("NAME", pd.Series(dtype=str))
        else:
            df = data.mol(package, t)
            names = pd.Series(dtype=str)

        df = df[df.notna().sum(axis=1) >= min_valid]
        if t == "mut":
            df = df[(df > 0).sum(axis=1) >= min_mutated]
        var = df.var(axis=1)
        df = df[var > 0]
        if top_var is not None and len(df) > top_var:
            df = df.loc[var[df.index].nlargest(top_var).index]

        info = pd.DataFrame({"type": t, "id": df.index})
        info["name"] = info["id"].map(names).fillna(info["id"]).astype(str)
        info.index = t + ":" + df.index.astype(str)
        df.index = info.index
        blocks.append(df)
        infos.append(info)

    return pd.concat(blocks), pd.concat(infos)


def pearson(
    matrix: pd.DataFrame, *, min_n: int = 20, block: int = 2048
) -> tuple[pd.DataFrame, np.ndarray]:
    """Pairwise-complete Pearson correlation between rows of ``matrix``.

    Vectorized with matrix products (fast for thousands of features). Pairs
    with fewer than ``min_n`` shared cell lines get NaN.

    Returns:
        (r, n): correlation DataFrame (float32) and the matrix of shared
        cell line counts.
    """
    X = matrix.to_numpy(dtype=np.float64)
    M = ~np.isnan(X)
    Xz = np.where(M, X, 0.0)
    Mf = M.astype(np.float64)
    k = len(X)
    r = np.empty((k, k), dtype=np.float32)
    n_all = np.empty((k, k), dtype=np.int32)

    for i in range(0, k, block):
        xi, mi = Xz[i : i + block], Mf[i : i + block]
        n = mi @ Mf.T  # shared observations
        sx = xi @ Mf.T  # sum of x over shared obs
        sy = mi @ Xz.T  # sum of y over shared obs
        sxx = (xi**2) @ Mf.T
        syy = mi @ (Xz**2).T
        sxy = xi @ Xz.T
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sxy - sx * sy / n
            vx = sxx - sx**2 / n
            vy = syy - sy**2 / n
            rb = cov / np.sqrt(vx * vy)
        # Too few shared lines, or a feature constant within the shared subset
        # (r undefined there, even if the feature varies overall).
        rb[(n < min_n) | (vx <= 0) | (vy <= 0)] = np.nan
        r[i : i + block] = np.clip(rb, -1, 1)
        n_all[i : i + block] = n

    np.fill_diagonal(r, 1.0)
    return pd.DataFrame(r, index=matrix.index, columns=matrix.index), n_all


def cluster_order(r: pd.DataFrame, method: str = "average") -> list[str]:
    """Order features by hierarchical clustering on 1 - r."""
    d = 1 - r.fillna(0).to_numpy(dtype=np.float64)
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0)
    z = hierarchy.linkage(squareform(np.clip(d, 0, 2), checks=False), method=method)
    return list(r.index[hierarchy.leaves_list(z)])


def type_summary(
    r: pd.DataFrame, info: pd.DataFrame, threshold: float = 0.5
) -> pd.DataFrame:
    """Fraction of feature pairs with |r| >= threshold, for each pair of data types."""
    a = (r.abs() >= threshold).to_numpy(dtype=float)
    a[np.isnan(r.to_numpy())] = np.nan
    np.fill_diagonal(a, np.nan)
    types = list(dict.fromkeys(info["type"]))
    idx = {t: np.flatnonzero(info["type"].to_numpy() == t) for t in types}
    out = pd.DataFrame(index=types, columns=types, dtype=float)
    for t1 in types:
        for t2 in types:
            out.loc[t1, t2] = np.nanmean(a[np.ix_(idx[t1], idx[t2])])
    return out


def top_pairs(
    r: pd.DataFrame,
    n: np.ndarray,
    info: pd.DataFrame,
    *,
    top: int = 1000,
    same_gene: bool = True,
) -> pd.DataFrame:
    """Rank feature pairs by |r|, strongest first.

    Args:
        top: number of pairs to return.
        same_gene: include pairs of the same id across types (e.g. exp:X vs
            xsq:X); set False to drop these near-trivial pairs.

    Columns: feature_a, feature_b, type_a, type_b, name_a, name_b, r, n,
    p (two-sided t-test), same_gene, cross_type.
    """
    R = r.to_numpy()
    iu, ju = np.triu_indices(len(R), k=1)
    vals = R[iu, ju]
    ok = ~np.isnan(vals)
    ids = info["id"].astype(str).to_numpy()
    if not same_gene:
        ok &= ids[iu] != ids[ju]
    iu, ju, vals = iu[ok], ju[ok], vals[ok]

    k = min(top, len(vals))
    sel = np.argpartition(-np.abs(vals), k - 1)[:k]
    sel = sel[np.argsort(-np.abs(vals[sel]))]
    a, b = iu[sel], ju[sel]

    rr = vals[sel].astype(np.float64)
    nn = n[a, b]
    with np.errstate(divide="ignore"):
        t = rr * np.sqrt((nn - 2) / np.maximum(1 - rr**2, 1e-12))
    p = 2 * stats.t.sf(np.abs(t), nn - 2)

    out = pd.DataFrame(
        {
            "feature_a": r.index[a],
            "feature_b": r.index[b],
            "type_a": info["type"].to_numpy()[a],
            "type_b": info["type"].to_numpy()[b],
            "name_a": info["name"].to_numpy()[a],
            "name_b": info["name"].to_numpy()[b],
            "r": rr,
            "n": nn,
            "p": p,
        }
    )
    out["same_gene"] = ids[a] == ids[b]
    out["cross_type"] = out["type_a"] != out["type_b"]
    return out
