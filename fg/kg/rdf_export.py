"""Export the FashionGraph KG to RDF and query it with SPARQL.

The SQLite store stays the working copy; this module writes a standard RDF view of it:

* ``data/kg/fashion_kg.ttl``  — ontology (12 ``owl:Class`` + 21 ``owl:ObjectProperty`` with their allowed
  type pairs) and every triple, plus ``rdf:type`` and ``rdfs:label`` for each node;
* ``data/kg/fashion_kg.trig`` — the same triples split into one named graph per source
  (runway vision, Polyvore, DBpedia, Wikidata, text extraction, inference, …), so provenance survives the export,
  plus ``fgs:tenures`` and ``fgs:predicted`` (link-prediction candidates, which are never in the .ttl).

Tenures are n-ary: a ``fg:Tenure`` node with ``fg:house``, ``fg:person``, ``fg:role``, ``fg:start``, ``fg:end``.

    python -m fg.kg.rdf_export export                       # write .ttl and .trig
    python -m fg.kg.rdf_export query experiments/sparql/q03_multi_house_designers.rq
    python -m fg.kg.rdf_export validate                     # SPARQL check: no triple outside the allowed pairs
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from rdflib import BNode, Dataset, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from fg.kg.ontology import RELATIONS, TYPES, source_group

FG = Namespace("https://fashiongraph.org/ontology#")
FGR = Namespace("https://fashiongraph.org/resource/")
FGS = Namespace("https://fashiongraph.org/source/")

DB = Path("data/kg/fashion_kg.sqlite")
TTL = Path("data/kg/fashion_kg.ttl")
TRIG = Path("data/kg/fashion_kg.trig")

def class_iri(t: str) -> URIRef:
    return FG[t.capitalize()]


def node_iri(key: str) -> URIRef:
    return FGR[quote(re.sub(r"\s+", "_", key.strip()), safe="_-")]


def ontology_graph(g: Graph) -> Graph:
    """Classes and properties. Each allowed (subject type, object type) pair is an ``fg:allowedPair`` node,
    so the ontology itself can be checked with SPARQL (see ``VALIDATE``)."""
    g.bind("fg", FG); g.bind("fgr", FGR); g.bind("owl", OWL)
    onto = URIRef("https://fashiongraph.org/ontology")
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, RDFS.label, Literal("FashionGraph ontology")))
    for t, desc in TYPES.items():
        g.add((class_iri(t), RDF.type, OWL.Class))
        g.add((class_iri(t), RDFS.label, Literal(t)))
        g.add((class_iri(t), RDFS.comment, Literal(desc)))
    for rel, pairs in RELATIONS.items():
        p = FG[rel]
        g.add((p, RDF.type, OWL.ObjectProperty))
        g.add((p, RDFS.label, Literal(rel.replace("_", " "))))
        subj, obj = {s for s, _ in pairs}, {o for _, o in pairs}
        if len(subj) == 1:
            g.add((p, RDFS.domain, class_iri(next(iter(subj)))))
        if len(obj) == 1:
            g.add((p, RDFS.range, class_iri(next(iter(obj)))))
        for s, o in sorted(pairs):
            b = BNode()
            g.add((p, FG.allowedPair, b))
            g.add((b, FG.subjectClass, class_iri(s)))
            g.add((b, FG.objectClass, class_iri(o)))
    from fg.kg.owl import add_axioms   # symmetric, inverse, transitive, sub-properties, chains, disjoint classes
    return add_axioms(g)


def export(db: Path = DB, ttl: Path = TTL, trig: Path = TRIG) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT subject_key, subject, subject_type, relation, object_key, object, object_type, source "
                       "FROM triples").fetchall()
    con.close()
    labels: dict[str, Counter] = defaultdict(Counter)
    types: dict[str, set] = defaultdict(set)
    for sk, s, st, _, ok, o, ot, _ in rows:
        labels[sk][s] += 1; labels[ok][o] += 1
        types[sk].add(st); types[ok].add(ot)

    g = ontology_graph(Graph())
    ds = Dataset()
    ds.bind("fg", FG); ds.bind("fgr", FGR); ds.bind("fgs", FGS)
    nodes = ds.graph(FGS["nodes"])          # types and labels
    by_source: Counter = Counter()
    for sk, _, _, rel, ok, _, _, src in rows:
        t = (node_iri(sk), FG[rel], node_iri(ok))
        grp = source_group(src)
        g.add(t)
        ds.graph(FGS[grp]).add(t)
        by_source[grp] += 1
    for k, ts in types.items():
        label = labels[k].most_common(1)[0][0]
        for t in ts:
            for gr in (g, nodes):
                gr.add((node_iri(k), RDF.type, class_iri(t)))
        for gr in (g, nodes):
            gr.add((node_iri(k), RDFS.label, Literal(label)))
            gr.add((node_iri(k), FG.key, Literal(k)))
    tenure_rows, predicted = _extra_tables(db)
    g.add((FG.Tenure, RDF.type, OWL.Class))
    g.add((FG.Tenure, RDFS.comment, Literal("a person's job at a house with dates (n-ary relation)")))
    for i, (hk, pk, role, line, start, end, src) in enumerate(tenure_rows):
        n = FGR[f"tenure_{i}"]
        quads = [(n, RDF.type, FG.Tenure), (n, FG.house, node_iri(hk)), (n, FG.person, node_iri(pk)),
                 (n, FG.role, Literal(role)), (n, FG.line, Literal(line)), (n, FG.start, Literal(start, datatype=XSD.date)),
                 (n, FG.source, Literal(src))]
        if end:
            quads.append((n, FG.end, Literal(end, datatype=XSD.date)))
        for q in quads:
            g.add(q)
            ds.graph(FGS["tenures"]).add(q)
    pg = ds.graph(FGS["predicted"])     # link-prediction candidates: TriG only, never in the main graph
    for sk, rel, ok, score in predicted:
        pg.add((node_iri(sk), FG[rel], node_iri(ok)))
    g.add((URIRef("https://fashiongraph.org/ontology"), OWL.versionInfo,
           Literal(time.strftime("%Y-%m-%d"), datatype=XSD.date)))
    ttl.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(ttl, format="turtle")
    ds.serialize(trig, format="trig")
    multi = sum(len(ts) > 1 for ts in types.values())
    info = dict(kg_triples=len(rows), rdf_triples=len(g), nodes=len(types), nodes_with_two_types=multi,
                tenures=len(tenure_rows), predicted=len(predicted),
                by_source=dict(by_source.most_common()), ttl=str(ttl), trig=str(trig))
    print(f"{len(rows)} KG triples + {len(tenure_rows)} tenures -> {len(g)} RDF triples ({len(types)} nodes, "
          f"{multi} with more than one type); {len(predicted)} predicted triples in their own named graph")
    print("by source:", dict(by_source.most_common()))
    print("wrote", ttl, "and", trig)
    return info


def _extra_tables(db: Path) -> tuple[list, list]:
    """Rows of the tables written by fg.kg.infer (tenures) and fg.kg.linkpred (predicted), if present."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    ten = con.execute("SELECT house_key, person_key, role, line, start, end, source FROM tenures").fetchall() \
        if "tenures" in names else []
    pred = con.execute("SELECT subject_key, relation, object_key, score FROM predicted").fetchall() \
        if "predicted" in names else []
    con.close()
    return ten, pred


def load(ttl: Path = TTL) -> Graph:
    g = Graph()
    g.parse(ttl, format="turtle")
    return g


def run(g: Graph, sparql: str) -> list[dict]:
    """SELECT results as dicts of plain strings."""
    res = g.query(sparql)
    return [{str(v): (str(r[v]) if r[v] is not None else "") for v in res.vars} for r in res]


#: Class pairs one property connects in the data, with triple counts (run once per property: a bound
#: predicate keeps rdflib fast).
USED_PAIRS = """
PREFIX fg: <https://fashiongraph.org/ontology#>
SELECT ?sc ?oc (COUNT(*) AS ?n) WHERE { ?s fg:%s ?o . ?s a ?sc . ?o a ?oc . } GROUP BY ?sc ?oc
"""
#: The pairs the ontology allows (stored in the same graph as fg:allowedPair nodes).
ALLOWED_PAIRS = """
PREFIX fg: <https://fashiongraph.org/ontology#>
SELECT ?p ?sc ?oc WHERE { ?p fg:allowedPair ?b . ?b fg:subjectClass ?sc ; fg:objectClass ?oc . }
"""


def validate(g: Graph) -> list[dict]:
    """Triples whose (subject class, property, object class) is not allowed by the ontology. Expected: none.
    One SPARQL query per property plus a set difference (a single FILTER NOT EXISTS query is far slower in rdflib)."""
    allowed = {(r["p"], r["sc"], r["oc"]) for r in run(g, ALLOWED_PAIRS)}
    used = [dict(r, p=str(FG[rel])) for rel in RELATIONS for r in run(g, USED_PAIRS % rel)]
    bad = [r for r in used if (r["p"], r["sc"], r["oc"]) not in allowed]
    print(f"{len(used)} (property, subject class, object class) combinations in use, "
          f"{len(allowed)} allowed; {sum(int(r['n']) for r in used)} typed triples checked; "
          f"{sum(int(r['n']) for r in bad)} violate the ontology")
    return bad


def _print(rows: list[dict], limit: int = 40) -> None:
    if not rows:
        print("(no rows)"); return
    cols = list(rows[0])
    print(" | ".join(cols))
    for r in rows[:limit]:
        print(" | ".join(r[c].replace("https://fashiongraph.org/resource/", "fgr:")
                         .replace("https://fashiongraph.org/ontology#", "fg:") for c in cols))
    if len(rows) > limit:
        print(f"... {len(rows) - limit} more")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "query", "validate"])
    ap.add_argument("file", nargs="?", help=".rq file for `query`")
    ap.add_argument("--ttl", default=str(TTL))
    ap.add_argument("--owl", action="store_true", help="query: also load the reasoner's facts (fg.kg.owl reason)")
    a = ap.parse_args()
    if a.cmd == "export":
        export(ttl=Path(a.ttl))
        return
    g = load(Path(a.ttl))
    if a.owl:
        from fg.kg.owl import OUT
        g.parse(OUT, format="turtle")
    t = time.time()
    rows = validate(g) if a.cmd == "validate" else run(g, Path(a.file).read_text())
    _print(rows)
    print(f"{len(rows)} rows, {time.time() - t:.2f}s")


if __name__ == "__main__":
    main()
