"""``docs/gap_partners.html``: the widest-gap features, each with its partners.

Built straight to HTML rather than rendered from a notebook. The page is read,
not re-run, so a kernel, the echoed source and nbconvert's output wrappers all
cost without paying: owning the markup is what makes click-to-enlarge a few CSS
rules instead of a fight with a transformed ancestor.
"""

from __future__ import annotations

import html
from pathlib import Path

import polars as pl
from sqlalchemy import Engine

from cell_mining import db, distribution, matrices
from cell_mining.config import settings
from cell_mining.datasets import Dataset
from cell_mining.reports import links, markup, style, viewer

#: Page stem in ``docs/``; :mod:`~cell_mining.reports.index` cards it by this.
NAME = "gap_partners"

STYLE = style.BASE + style.DETAILS + style.TABLE + style.PANELS + style.TISSUES + viewer.STYLE

#: Where the panels are written, under ``docs/``. Emptied on every build, so a
PARTNER_HEADERS = {"feature": "partner"}


def continuous(gaps: pl.DataFrame, dataset: Dataset, min_unique: int) -> pl.DataFrame:
    """Drop what is binary by construction: its gap is its whole range.

    The types are taken from the frame, not from the dataset: a frame carrying
    a type the dataset does not declare would otherwise pass straight through.
    """
    binary = [t for t in gaps.get_column("type").unique() if dataset.is_binary(t)]
    return gaps.filter(~pl.col("type").is_in(binary), pl.col("n_unique") >= min_unique)


def summary(rank: int, row: dict, n_partners: int, min_abs_r: float) -> str:
    """The one line shown while a feature's block is collapsed."""
    found = (
        f"<b>{n_partners}</b> partner{'' if n_partners == 1 else 's'} at |r| &ge; {min_abs_r}"
        if n_partners
        else "<span class='none'>no partners stored</span>"
    )
    key = row["feature"]
    url = links.for_key(key)
    shown = markup.link(key, url) if url else html.escape(key)
    return (
        f"<b>{rank}. <code>{shown}</code></b> "
        f"<span class='name'>{html.escape(row['name'] or '')}</span> "
        f"<span class='n'>&middot; gap_frac {row['gap_frac']:.3f} &middot; eta2 {row['eta2']:.3f} "
        f"&middot; {row['n_low']} low / {row['n_high']} high of {row['n_valid']} measured</span> &middot; {found}"
    )


def block(
    matrix: pl.DataFrame,
    rank: int,
    row: dict,
    partners: pl.DataFrame,
    *,
    min_abs_r: float,
    plotted: set[str],
) -> str:
    """One feature: the collapsed headline, its partner table and its panels.

    Args:
        plotted: collects the features a panel draws, so the page carries
            their values and nothing else.
    """
    key = row["feature"]
    head = summary(rank, row, partners.height, min_abs_r)
    if not partners.height:
        return markup.flat(head, id=markup.anchor(key))

    body = markup.table(
        partners.with_columns(pl.col("feature").map_elements(links.for_key, return_dtype=pl.String).alias("url")),
        numeric=("r", "n"),
        headers=PARTNER_HEADERS,
        linked=("feature", "url"),
    )
    have = set(matrix.get_column(matrices.FEATURE))
    cells = []
    for p in partners.iter_rows(named=True):
        if key not in have or p["feature"] not in have:
            continue  # the matrix is filtered and the stored pairs are not
        plotted.update((key, p["feature"]))
        cells.append(
            markup.panel(
                p["feature"],
                f"r = {p['r']:+.2f}   n = {p['n']}",
                {"x": key, "y": p["feature"], "threshold": row["threshold"]},
            )
        )
    if cells:
        body += markup.grid(cells)
    if len(cells) < partners.height:
        body += f"<p class='meta'>{partners.height - len(cells)} not plotted: outside this page's types.</p>"
    return markup.details(head, body, id=markup.anchor(key), expanded=True)


def build_page(
    dataset: Dataset,
    eng: Engine,
    docs_dir: Path,
    *,
    top_gaps: int = 100,
    top_partners: int = 10,
    types: list[str] | None = None,
    min_valid: int = 30,
    min_group: int = 5,
    min_unique: int = 10,
    min_abs_r: float = 0.7,
) -> Path:
    """Write the page, and its panels beside it, and return the page's path.

    Everything is read from the store, ``data/`` included: hand someone the
    database and they can rebuild this page without the export.
    """
    types = list(types or [t for t in dataset.mol_types if t != "exo"] + list(dataset.drug_types[:1]))
    # The ranking was written down to a cutoff; asking for a weaker one returns
    # the same rows, so the page would caption them with a threshold that never
    # applied. Report what the store can actually answer for, rounded: the
    # stored floor carries the noise of a float32 round trip (0.70000000381).
    min_abs_r = round(max(min_abs_r, db.correlation_floor(eng) or min_abs_r), 3)

    matrix, info = matrices.feature_matrix(dataset, types, eng=eng, min_valid=min_valid)
    gaps = distribution.biggest_gap(matrix, info, min_group=min_group, min_valid=min_valid)
    scored = continuous(gaps, dataset, min_unique)
    top = scored.head(top_gaps)

    blocks, with_partners, plotted = [], 0, set()
    for rank, row in enumerate(top.iter_rows(named=True), start=1):
        hits = db.partners(dataset, row["feature"], eng, limit=top_partners, min_abs_r=min_abs_r)
        blocks.append(
            block(
                matrix,
                rank,
                row,
                hits,
                min_abs_r=min_abs_r,
                plotted=plotted,
            )
        )
        with_partners += bool(hits.height)

    body = _body(
        dataset,
        blocks,
        legend=viewer.key(viewer.order(viewer.tissues(dataset, eng, matrices.cell_lines(matrix)))),
        n_scored=scored.height,
        n_shown=top.height,
        with_partners=with_partners,
        yardstick=distribution.expected_gap_frac(dataset.n_lines, min_group),
        types=types,
        min_abs_r=min_abs_r,
    )
    docs_dir.mkdir(parents=True, exist_ok=True)
    out = docs_dir / f"{NAME}.html"
    tail = viewer.tag(viewer.payload(matrix, plotted, dataset, eng))
    out.write_text(markup.document(f"{dataset.package}: widest gaps and their partners", STYLE, body, tail))
    return out


def _body(
    dataset: Dataset,
    blocks: list[str],
    *,
    legend: str,
    n_scored: int,
    n_shown: int,
    with_partners: int,
    yardstick: float,
    types: list[str],
    min_abs_r: float,
) -> str:
    """The page's own content. The h1 and first paragraph are what the index cards."""
    return f"""    <header>
      <h1>{html.escape(dataset.package)}: the widest gaps and what correlates with them</h1>
      <p class="lead">The {n_shown} features that split the cell line panel most sharply, each with the
        partners it correlates with most strongly &mdash; so a split that is a real program can be told
        from one feature's quirk.</p>
      <p class="meta">{n_scored:,} continuous features scored over {dataset.n_lines} cell lines
        &middot; {with_partners} of {n_shown} have a stored partner at |r| &ge; {min_abs_r}
        &middot; evenly spread values would give gap_frac ~ {yardstick:.3f}
        &middot; types: {html.escape(", ".join(types))}</p>
    </header>

    <p><b>gap_frac</b> is the widest empty stretch in a feature's values over its full range, so it asks
      whether the feature splits the panel in two; <b>eta2</b> is how much of its variance that split
      accounts for, so it asks how cleanly. Features that are binary by construction are left out: their
      gap is their whole range and says nothing.</p>
    <p><b>The panels are the point.</b> A feature is in this list for having two groups, so another
      feature that splits the same cell lines scores r ~ 0.9 without covarying <i>within</i> either group
      &mdash; which draws as two clumps with empty space between them rather than one sloped cloud. A
      single far point can carry r on its own just as easily. Neither shows up in r. A point's
      <b>shape</b> is the side of this feature's own split it falls on and the dashed line is the
      threshold between them, so a partner separating at the same place is agreeing about the same cell
      lines. Its <b>colour</b> is the cell line's tissue, which is how a split that is really one lineage
      gives itself away: one colour on one side of the line.</p>
    {legend}
    <p><b>Every feature key is a link</b> to what it is: a gene goes to GeneCards, a drug to its NSC
      record at NCI DTP, an miRNA to miRBase. Phenotypes (<code>mda</code>), assays (<code>sur</code>)
      and variant positions (<code>exo</code>) name no record anywhere, so they stay plain.</p>
    <p><b>Click any panel</b> for the interactive version: hover a point for the cell line behind it and
      its tissue, and read r again <i>within</i> each side of the split. A split that is really one
      lineage shows there &mdash; the low group turns out to be the melanoma panel, say &mdash; and a
      correlation that is only the two groups being apart collapses within each of them.</p>

    <h2>The features</h2>
{chr(10).join("    " + b for b in blocks)}

    <footer>{html.escape(dataset.package)} {html.escape(dataset.version)} &middot; generated by
      <code>cell_mining.reports.gap_partners</code></footer>"""


if __name__ == "__main__":
    # The dependencies are built here and wired in, so build_page reaches for
    # nothing of its own and a caller can hand it another store or directory.
    engine = db.create()
    print(build_page(db.dataset(settings.dataset, engine), engine, settings.docs_dir))
