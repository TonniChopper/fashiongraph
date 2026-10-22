"""
Enrich the FashionGraph KG from Wikidata (free, structured, no scraping).

Wikidata models fashion houses (wd:Q3661311) and designers with exactly the
relations our schema wants: founder (P112), parent company (P749), headquarters
(P159), inception (P571), influenced-by (P737). We SPARQL-query them, map each to
a canonical FashionGraph `Triple`, and add them to the graph with source="wikidata".
DBpedia (dbpedia.org/data/<Entity>.json) carries the same fields — e.g. Gucci:
foundedBy Guccio Gucci, parentCompany Kering, keyPerson Demna, founded 1921,
based in Florence — and can be a fallback/cross-check.

Run on a real machine (the public SPARQL endpoint has no URL-length cap):
    python -m fg.kg.wikidata_enrich --limit 400                 # add all fashion houses
    python -m fg.kg.wikidata_enrich --only-existing             # only enrich brands already in the KG
    python -m fg.kg.wikidata_enrich --dry-run                   # print triples, don't write
"""
from __future__ import annotations

import argparse
import sys

from fg.kg.schema import Triple, canonical_entity, is_plausible_entity

WDQS = "https://query.wikidata.org/sparql"
UA = "FashionGraph/0.1 (research; KG enrichment)"

# SPARQL label variable -> (relation, object_type). The ?xLabel suffix is what the
# wikibase:label service emits, so the JSON binding keys carry it too.
REL_MAP = {
    "founderLabel":    ("founded_by", "designer"),
    "parentLabel":     ("part_of", "brand"),
    "hqLabel":         ("based_in", "city"),
    "influencedLabel": ("influenced_by", "brand"),
    # inception handled separately (year -> decade era)
}

QUERY = """
SELECT ?houseLabel ?founderLabel ?parentLabel ?hqLabel ?inception ?influencedLabel WHERE {
  ?house wdt:P31 wd:Q3661311 .
  OPTIONAL { ?house wdt:P112 ?founder. }
  OPTIONAL { ?house wdt:P749 ?parent. }
  OPTIONAL { ?house wdt:P159 ?hq. }
  OPTIONAL { ?house wdt:P571 ?inception. }
  OPTIONAL { ?house wdt:P737 ?influenced. }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
LIMIT %d
"""


def fetch(limit: int) -> list[dict]:
    """Query WDQS and return the raw bindings. Requires `requests`."""
    import requests
    r = requests.get(WDQS, params={"query": QUERY % limit, "format": "json"},
                     headers={"User-Agent": UA, "Accept": "application/sparql-results+json"},
                     timeout=90)
    r.raise_for_status()
    return r.json()["results"]["bindings"]


def _val(binding: dict, key: str) -> str:
    v = binding.get(key)
    return v["value"].strip() if v and v.get("value") else ""


def bindings_to_triples(bindings: list[dict]) -> list[Triple]:
    triples: list[Triple] = []
    for b in bindings:
        house = _val(b, "houseLabel")
        if not house or house.startswith("Q"):            # unlabelled Q-id → skip
            continue
        for var, (rel, otype) in REL_MAP.items():
            obj = _val(b, var)
            if obj and not obj.startswith("Q"):
                triples.append(Triple(house, rel, obj, "brand", otype, "wikidata"))
        inc = _val(b, "inception")                        # e.g. 1921-01-01T00:00:00Z
        if inc[:4].isdigit():
            decade = f"{inc[:3]}0s"                        # 1921 -> 1920s
            triples.append(Triple(house, "from_era", decade, "brand", "era", "wikidata"))
    # keep valid, de-dup
    seen, out = set(), []
    for t in triples:
        if not (t.is_valid() and is_plausible_entity(t.object)):
            continue
        k = (t.subject_key, t.relation, t.object_key)
        if k not in seen:
            seen.add(k); out.append(t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--only-existing", action="store_true",
                    help="only add triples whose brand is already a KG entity")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--db", default=None, help="KG sqlite path (defaults to config)")
    args = ap.parse_args()

    try:
        bindings = fetch(args.limit)
    except Exception as exc:  # noqa: BLE001
        print(f"WDQS query failed: {exc}\nInstall requests, and run on a machine with "
              f"outbound HTTPS (the endpoint rejects over-long URLs behind some proxies).")
        sys.exit(1)
    triples = bindings_to_triples(bindings)
    print(f"{len(bindings)} houses → {len(triples)} valid triples")

    if args.only_existing or not args.dry_run:
        from fg.kg.store import KnowledgeGraph
        kg = KnowledgeGraph(args.db)
        if args.only_existing:
            existing = kg.entity_keys() if hasattr(kg, "entity_keys") else None
            if existing is not None:
                triples = [t for t in triples if t.subject_key in existing]
                print(f"  → {len(triples)} triples on brands already in the KG")
        if args.dry_run:
            for t in triples[:40]:
                print(f"  {t.subject} --{t.relation}--> {t.object}")
        else:
            n = kg.add_triples(triples)
            print(f"added {n} triples (source=wikidata)")
    else:
        for t in triples[:40]:
            print(f"  {t.subject} --{t.relation}--> {t.object}")


if __name__ == "__main__":
    main()
