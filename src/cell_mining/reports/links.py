"""Where to read what a feature is: one external page per kind of id.

A key is ``type:id`` and the id is only as meaningful as the type makes it --
a gene symbol, an miRNA name, an NSC number -- so the type picks the database.
"""

from __future__ import annotations

import re
from urllib.parse import quote

#: Types whose id is an HGNC gene symbol.
GENES = frozenset({"cop", "exp", "his", "hs4", "met", "mut", "pro", "swa", "xai", "xsq"})

#: Types whose id starts with the compound's NSC number.
DRUGS = frozenset({"act", "repeat_act"})

GENE_URL = "https://www.genecards.org/cgi-bin/carddisp.pl?gene={id}"
MIRNA_URL = "https://www.mirbase.org/results/?query={id}"
NSC_URL = "https://dtp.cancer.gov/dtpstandard/servlet/dwindex?searchtype=NSC&outputformat=html&searchlist={id}"

#: ``pro:JAK1_22`` is one antibody against JAK1, and ``repeat_act:100045_8905SR29``
#: is NSC 100045 in one experiment. The database knows neither suffix.
_SUFFIX = re.compile(r"_.*$")


def lookup(type: str, id: str) -> str | None:
    """Where to read what this feature is, or None if nothing holds a page for it.

    ``mda`` (a phenotype), ``sur`` (an assay) and ``exo`` (a genomic position)
    have ids that name no record anywhere, so they get no link.
    """
    if type in GENES:
        return GENE_URL.format(id=quote(_SUFFIX.sub("", id)))
    if type == "mir":
        return MIRNA_URL.format(id=quote(id))
    if type in DRUGS:
        return NSC_URL.format(id=quote(_SUFFIX.sub("", id)))
    return None


def for_key(key: str) -> str | None:
    """:func:`lookup` for a whole ``type:id`` key."""
    type, _, id = key.partition(":")
    return lookup(type, id) if id else None
