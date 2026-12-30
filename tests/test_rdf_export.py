"""RDF export: ontology, node IRIs, provenance groups and the SPARQL validation."""
import sqlite3

import pytest

pytest.importorskip("rdflib")
from fg.kg import rdf_export as rx  # noqa: E402

ROWS = [
    ("celine", "Celine", "brand", "creative_director", "hedi slimane", "Hedi Slimane", "designer", "celine brand"),
    ("dior", "Dior", "brand", "creative_director", "hedi slimane", "Hedi Slimane", "designer", "dbpedia"),
    ("dior", "Dior", "brand", "based_in", "paris", "Paris", "place", "wikidata"),
]


def _db(tmp_path, rows=ROWS):
    db = tmp_path / "kg.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE triples (subject_key TEXT, subject TEXT, subject_type TEXT, relation TEXT, "
                "object_key TEXT, object TEXT, object_type TEXT, source TEXT)")
    con.executemany("INSERT INTO triples VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit(); con.close()
    return db


def test_export_and_query(tmp_path):
    db = _db(tmp_path)
    info = rx.export(db, tmp_path / "kg.ttl", tmp_path / "kg.trig")
    assert info["kg_triples"] == 3 and info["nodes"] == 4
    assert info["by_source"] == {"text_extraction": 1, "dbpedia": 1, "wikidata": 1}
    g = rx.load(tmp_path / "kg.ttl")
    rows = rx.run(g, """PREFIX fg: <https://fashiongraph.org/ontology#> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?h WHERE { ?x fg:creative_director ?d . ?d rdfs:label "Hedi Slimane" . ?x rdfs:label ?h } ORDER BY ?h""")
    assert [r["h"] for r in rows] == ["Celine", "Dior"]
    assert rx.validate(g) == []


def test_validate_flags_a_pair_outside_the_ontology(tmp_path):
    bad = ROWS + [("paris", "Paris", "place", "founded_by", "dior", "Dior", "brand", "x")]
    rx.export(_db(tmp_path, bad), tmp_path / "kg.ttl", tmp_path / "kg.trig")
    v = rx.validate(rx.load(tmp_path / "kg.ttl"))
    assert len(v) == 1 and v[0]["p"].endswith("founded_by")


def test_node_iri_is_stable():
    assert str(rx.node_iri("hedi slimane")).endswith("/hedi_slimane")
    assert str(rx.node_iri("comme des garcons")) == str(rx.node_iri("comme  des garcons"))
