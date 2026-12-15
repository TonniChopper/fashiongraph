"""OWL axioms for the FashionGraph ontology and an OWL 2 RL reasoner run over the exported graph.

    python -m fg.kg.owl reason       # data/kg/fashion_kg.ttl -> data/kg/fashion_kg_owl.ttl + report

The axioms are written into the ontology part of the RDF export (``fg.kg.rdf_export.ontology_graph``). The
reasoner (``owlrl``) materialises what they entail; only new facts between our own nodes are kept, in a separate
file, so the graph itself and the QA evaluation are unchanged.

Chosen to be safe for this data:
  * symmetric: collaborated_with, goes_with, worn_with
  * inverses: founder_of, has_part, influenced, directed, executive_of, featured_in, designed
  * directed (a creative director's house) and executive_of are kinds of worked_at
  * transitive ``within`` above part_of (Gucci part_of Kering part_of Artémis); is_a is transitive
  * property chains: active_in = worked_at / based_in (designer -> city of a house they worked at),
    worked_in_tier = worked_at / has_tier, in_tier = part_of / has_tier (collection -> tier of its house)
  * all 14 classes pairwise disjoint (a node that is both a brand and a person is an error)

Left out on purpose: functional properties and owl:sameAs. based_in or founded_by declared functional would make
the reasoner conclude that Paris and Milan, or two co-founders, are the same individual. resembles is not symmetric
(each house points to its two nearest neighbours), and influenced_by is not transitive.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from rdflib import BNode, Graph, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS

from fg.kg.ontology import TYPES

FG = Namespace("https://fashiongraph.org/ontology#")
FGR = Namespace("https://fashiongraph.org/resource/")
TTL = Path("data/kg/fashion_kg.ttl")
OUT = Path("data/kg/fashion_kg_owl.ttl")

SYMMETRIC = ("collaborated_with", "goes_with", "worn_with")
INVERSE = {"founded_by": "founder_of", "part_of": "has_part", "influenced_by": "influenced",
           "creative_director": "directed", "executive": "executive_of", "features": "featured_in",
           "by_designer": "designed"}
SUBPROPERTY = {"directed": "worked_at", "executive_of": "worked_at", "part_of": "within"}
TRANSITIVE = ("within", "is_a")
CHAINS = {"active_in": ("worked_at", "based_in"), "worked_in_tier": ("worked_at", "has_tier"),
          "in_tier": ("part_of", "has_tier")}


def class_iri(t: str) -> URIRef:
    return FG[t.capitalize()]


def add_axioms(g: Graph) -> Graph:
    """Write the axioms above into g (the ontology part of the export)."""
    new_props = set(INVERSE.values()) | set(SUBPROPERTY.values()) | set(CHAINS)
    for p in new_props:
        g.add((FG[p], RDF.type, OWL.ObjectProperty))
    for p in SYMMETRIC:
        g.add((FG[p], RDF.type, OWL.SymmetricProperty))
    for p, inv in INVERSE.items():
        g.add((FG[inv], OWL.inverseOf, FG[p]))
    for p, sup in SUBPROPERTY.items():
        g.add((FG[p], RDFS.subPropertyOf, FG[sup]))
    for p in TRANSITIVE:
        g.add((FG[p], RDF.type, OWL.TransitiveProperty))
    for p, chain in CHAINS.items():
        lst = BNode()
        Collection(g, lst, [FG[c] for c in chain])
        g.add((FG[p], OWL.propertyChainAxiom, lst))
    alldis = BNode()
    g.add((alldis, RDF.type, OWL.AllDisjointClasses))
    members = BNode()
    Collection(g, members, [class_iri(t) for t in TYPES])
    g.add((alldis, OWL.members, members))
    return g


def reason(ttl: Path = TTL, out: Path = OUT, report: Path = Path("experiments/out/kg_owl_report.json")) -> dict:
    import owlrl
    t0 = time.time()
    g = Graph()
    g.parse(ttl, format="turtle")
    add_axioms(g)   # also present in exports made after this change; adding twice changes nothing
    before = set(g)
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(g)
    ours = lambda x: isinstance(x, URIRef) and str(x).startswith(str(FGR))  # noqa: E731
    classes = {class_iri(t) for t in TYPES}
    new = Graph()
    new.bind("fg", FG); new.bind("fgr", FGR)
    per = Counter()
    for s, p, o in g:
        if (s, p, o) in before or not ours(s):
            continue
        if p == RDF.type and o in classes or str(p).startswith(str(FG)) and ours(o):
            if s == o:
                continue
            new.add((s, p, o))
            per[o.split("#")[-1] if p == RDF.type else p.split("#")[-1]] += 1
    # consistency: a node in two disjoint classes
    types: dict = {}
    for s, o in g.subject_objects(RDF.type):
        if o in classes and ours(s):
            types.setdefault(s, set()).add(o)
    clashes = sorted(f"{str(s)[len(str(FGR)):]}: {', '.join(sorted(c.split('#')[-1] for c in cs))}"
                     for s, cs in types.items() if len(cs) > 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    new.serialize(out, format="turtle")
    rep = {"input_triples": len(before), "inferred": len(new), "by_property": dict(per.most_common()),
           "disjointness_violations": len(clashes), "violations": clashes[:50],
           "seconds": round(time.time() - t0, 1), "out": str(out)}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"{len(before)} triples in, {len(new)} new facts inferred in {rep['seconds']} s -> {out}")
    print("by property:", dict(per.most_common(20)))
    print(f"disjoint-class violations: {len(clashes)}", clashes[:10])
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["reason"])
    ap.add_argument("--ttl", default=str(TTL))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    reason(Path(a.ttl), Path(a.out))


if __name__ == "__main__":
    main()
