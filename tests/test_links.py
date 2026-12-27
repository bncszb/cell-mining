"""Which external database a feature key is looked up in."""

from __future__ import annotations

import pytest

from cell_mining.reports import links


@pytest.mark.parametrize("type", sorted(links.GENES))
def test_every_gene_type_resolves_to_the_same_gene_page(type: str) -> None:
    assert links.lookup(type, "TP53") == links.GENE_URL.format(id="TP53")


def test_an_antibody_suffix_is_dropped_before_the_lookup() -> None:
    """pro:JAK1_22 is one antibody against JAK1, which no database knows by that name."""
    assert links.lookup("pro", "JAK1_22") == links.lookup("exp", "JAK1")


def test_a_drug_is_looked_up_by_its_nsc_number() -> None:
    assert "searchlist=650936" in (links.lookup("act", "650936") or "")
    assert "searchlist=100045" in (links.lookup("repeat_act", "100045_8905SR29") or "")


def test_an_mirna_goes_to_mirbase() -> None:
    assert links.lookup("mir", "hsa-miR-200b") == links.MIRNA_URL.format(id="hsa-miR-200b")


@pytest.mark.parametrize("type", ["mda", "sur", "exo"])
def test_a_free_text_id_gets_no_link(type: str) -> None:
    """A phenotype, an assay and a genomic position name no record anywhere."""
    assert links.lookup(type, "DOUBLING_TIME") is None


def test_a_key_is_split_into_its_type_and_id() -> None:
    assert links.for_key("exp:TP53") == links.lookup("exp", "TP53")
    assert links.for_key("TP53") is None, "no type, so nothing says which database"


def test_an_id_that_would_break_the_url_is_escaped() -> None:
    assert "&" not in (links.lookup("mir", "a&b") or "").removeprefix(links.MIRNA_URL.split("{")[0])
