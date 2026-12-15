"""OWL axioms: symmetric, inverse, transitive, chains and disjoint classes give the expected inferences."""
import pytest

pytest.importorskip("owlrl")
from rdflib import Graph  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402

from fg.kg import owl  # noqa: E402

FG, R = owl.FG, owl.FGR


def test_reasoner_infers_and_flags(tmp_path):
    g = Graph()
    for s, p, o in [("gucci", "part_of", "kering"), ("kering", "part_of", "artemis"), ("supreme", "collaborated_with", "nike"),
                    ("gucci", "creative_director", "tom_ford"), ("gucci", "based_in", "florence"),
                    ("gucci", "has_tier", "luxury_tier"), ("gucci_fall_1995", "part_of", "gucci")]:
        g.add((R[s], FG[p], R[o]))
    g.add((R.gucci, RDF.type, FG.Brand))
    g.add((R.gucci, RDF.type, FG.Person))     # a clash the disjoint classes must catch
    ttl, out = tmp_path / "g.ttl", tmp_path / "owl.ttl"
    g.serialize(ttl, format="turtle")
    rep = owl.reason(ttl, out, tmp_path / "rep.json")
    new = Graph().parse(out)
    assert (R.gucci, FG.within, R.artemis) in new                     # transitive part_of
    assert (R.nike, FG.collaborated_with, R.supreme) in new           # symmetric
    assert (R.tom_ford, FG.directed, R.gucci) in new                  # inverse
    assert (R.tom_ford, FG.worked_at, R.gucci) in new                 # sub-property
    assert (R.tom_ford, FG.active_in, R.florence) in new              # chain
    assert (R.gucci_fall_1995, FG.in_tier, R.luxury_tier) in new      # chain
    assert rep["disjointness_violations"] == 1
