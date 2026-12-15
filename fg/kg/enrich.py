"""Enrich the FashionGraph KG from open linked-data sources, keyed on the brands
we already have.

Why not class discovery? The obvious Wikidata query ``?x wdt:P31 wd:Q3661311``
("instance of fashion house") returns almost nothing: the major houses are typed
as *business/enterprise* (wd:Q4830453) or *organization* (wd:Q43229), not
"fashion house". So instead of discovering by class we **resolve the brand names
already in the KG** (``subject_type='brand'``) to their linked-data entity and
pull structured facts off it.

Two back-ends (``--source``):
  * **dbpedia** (default, reliable): GET ``dbpedia.org/data/<Resource>.json`` and
    read dbo/dbp predicates — foundedBy, parentCompany, foundingYear,
    location/headquarters. Validated parse; follows redirect nodes; gates on a
    fashion/clothing signal so a stray name ("Bazaar", "Champion") can't inject junk.
  * **wikidata**: resolve each name via the MediaWiki ``wbsearchentities`` API →
    QID, then one SPARQL ``VALUES`` batch for P112/P749/P159/P571/P737.

Every fact becomes a canonical FashionGraph :class:`Triple` (source tagged), run
through :meth:`Triple.is_valid` and de-duplicated before insert.

    python -m fg.kg.enrich --only-existing                 # enrich KG brands (DBpedia)
    python -m fg.kg.enrich --only-existing --dry-run        # print, don't write
    python -m fg.kg.enrich --only-existing --source wikidata
    python -m fg.kg.enrich --only-existing --source both -v
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.parse

from fg.kg.schema import Triple, canonical_entity, is_plausible_entity

DBPEDIA_DATA = "https://dbpedia.org/data/{}.json"
DBO = "http://dbpedia.org/ontology/"
DBP = "http://dbpedia.org/property/"
RES = "http://dbpedia.org/resource/"
UA = "FashionGraph/0.2 (research; KG enrichment; mailto:research@example.org)"

# DBpedia predicate local-name -> (relation, object_type). Entity-valued, read
# from the *ontology* (dbo:) namespace only — dbp: is raw infobox text and
# injects errors (e.g. Armani "part_of LVMH"). keyPerson is intentionally NOT
# mapped: it is usually a CEO/board member and yields role-strings ("Chief
# executive officer") rather than designers.
DBPEDIA_ENTITY_PREDS = {
    "foundedBy":      ("founded_by", "designer"),
    "parentCompany":  ("part_of", "brand"),
    "owningCompany":  ("part_of", "brand"),
}
# Year-bearing predicates (literal or date) -> from_era.
DBPEDIA_YEAR_PREDS = ("foundingYear", "formationYear", "foundingDate", "foundation", "formationDate")
# Location-bearing predicates -> based_in (city).
DBPEDIA_LOC_PREDS = (
    "headquarter", "headquarters", "hqLocationCity", "locationCity",
    "location", "locationCountry", "foundationPlace", "hometown",
)
# Signals that a resolved node is actually fashion-related (gate against bad resolutions).
FASHION_SIGNALS = ("fashion", "clothing", "apparel", "luxury", "couture",
                   "footwear", "textile", "leather", "cosmetic", "perfum")


# --------------------------------------------------------------------------- #
# pure helpers (unit-tested without network)
# --------------------------------------------------------------------------- #
def _local_name(uri: str) -> str:
    """http://dbpedia.org/resource/Cristóbal_Balenciaga -> 'Cristóbal Balenciaga'.

    Also strips a trailing disambiguation qualifier: 'Thomas Rabe (business
    manager)' -> 'Thomas Rabe', 'Alexander McQueen (brand)' -> 'Alexander McQueen'.
    """
    import re
    tail = str(uri).rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    tail = urllib.parse.unquote(tail).replace("_", " ")
    tail = re.sub(r"\s*\([^)]*\)\s*$", "", tail)
    return tail.strip()


def _first_year(text: str) -> str:
    """Pull a 4-digit 18xx/19xx/20xx year from a literal; return '' if none."""
    import re
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", text)
    return m.group(1) if m else ""


def _decade(year: str) -> str:
    """'1919' -> '1910s'."""
    return f"{year[:3]}0s"


def _city(value) -> str:
    """'Paris, France' -> 'Paris'; a bare 'Florence' -> 'Florence'. Coerces to str."""
    return str(value).split(",")[0].strip()


def _is_fashion_node(node: dict) -> bool:
    """True if the node carries a fashion/clothing/luxury signal anywhere plausible."""
    blob_parts: list[str] = []
    for pred in (DBO + "industry", DBP + "industry", DBO + "type", DBP + "type",
                 "http://purl.org/dc/terms/subject",
                 "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"):
        for v in node.get(pred, []):
            blob_parts.append(str(v.get("value", "")))
    blob = " ".join(blob_parts).lower()
    return any(sig in blob for sig in FASHION_SIGNALS)


def _pick_node(data: dict, requested_uri: str) -> dict:
    """Choose the subject node from a DBpedia /data payload, following redirects.

    Prefers the exact requested URI; else a node with founding/parent/industry
    structure; else the richest node.
    """
    if requested_uri in data and data[requested_uri]:
        return data[requested_uri]
    structured = [
        (uri, n) for uri, n in data.items()
        if uri.startswith(RES) and (
            (DBO + "foundedBy") in n or (DBO + "parentCompany") in n or (DBO + "industry") in n
        )
    ]
    if structured:
        return max(structured, key=lambda kv: len(kv[1]))[1]
    res_nodes = [(uri, n) for uri, n in data.items() if uri.startswith(RES)]
    return max(res_nodes, key=lambda kv: len(kv[1]))[1] if res_nodes else {}


def node_to_triples(brand: str, node: dict, *, require_fashion: bool = True) -> list[Triple]:
    """Map one DBpedia subject node to canonical FashionGraph triples.

    Pure function — no network — so it is unit-testable against a saved payload.
    """
    if not node:
        return []
    if require_fashion and not _is_fashion_node(node):
        return []
    out: list[Triple] = []

    for pred, (rel, otype) in DBPEDIA_ENTITY_PREDS.items():
        for v in node.get(DBO + pred, []):  # ontology namespace only (dbp: is noisy)
            if v.get("type") == "uri" and str(v.get("value", "")).startswith(RES):
                out.append(Triple(brand, rel, _local_name(v["value"]), "brand", otype, "dbpedia"))
            elif v.get("type") == "literal" and v.get("value"):
                out.append(Triple(brand, rel, str(v["value"]).strip(), "brand", otype, "dbpedia"))

    year = ""
    for pred in DBPEDIA_YEAR_PREDS:
        for v in node.get(DBO + pred, []) + node.get(DBP + pred, []):
            year = _first_year(str(v.get("value", "")))
            if year:
                break
        if year:
            break
    if year:
        out.append(Triple(brand, "from_era", _decade(year), "brand", "era", "dbpedia"))

    for pred in DBPEDIA_LOC_PREDS:
        got = False
        for v in node.get(DBO + pred, []) + node.get(DBP + pred, []):
            val = v["value"] if v.get("type") == "literal" else _local_name(str(v.get("value", "")))
            city = _city(val)
            if city and any(ch.isalpha() for ch in city) and not _first_year(city):
                out.append(Triple(brand, "based_in", city, "brand", "place", "dbpedia"))
                got = True
                break
        if got:
            break

    # validity + de-dup
    seen, kept = set(), []
    for t in out:
        if not (t.is_valid() and is_plausible_entity(t.object)):
            continue
        k = (t.subject_key, t.relation, t.object_key)
        if k not in seen:
            seen.add(k)
            kept.append(t)
    return kept


def _resource_candidates(brand: str) -> list[str]:
    """DBpedia resource-name candidates for a brand surface form.

    Includes disambiguation suffixes so a name that resolves to the *designer*
    (Alexander McQueen, Alaïa, Ann Demeulemeester) still reaches the brand node.
    """
    name = brand.strip()
    bases = [name.replace(" ", "_")]
    title = "_".join(w if w.isupper() else w.capitalize() for w in name.split())
    if title not in bases:
        bases.append(title)
    suffixes = ["", "_(brand)", "_(fashion_house)"]
    cands: list[str] = []
    for base in bases:
        for suf in suffixes:
            c = base + suf
            if c not in cands:
                cands.append(c)
    return cands


# --------------------------------------------------------------------------- #
# network back-ends
# --------------------------------------------------------------------------- #
def _session():
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "application/json"})
    return s


def dbpedia_triples(brand: str, session, *, require_fashion: bool, verbose: bool) -> list[Triple]:
    for cand in _resource_candidates(brand):
        url = DBPEDIA_DATA.format(urllib.parse.quote(cand))
        try:
            r = session.get(url, timeout=(5, 20))  # (connect, read) — don't hang on a dead endpoint
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"    ! {brand}: request error {exc}", flush=True)
            continue
        if r.status_code != 200:
            continue
        try:
            data = r.json()
        except ValueError:
            continue
        node = _pick_node(data, RES + cand)
        triples = node_to_triples(brand, node, require_fashion=require_fashion)
        if triples:
            if verbose:
                print(f"    ✓ {brand} ← {cand}: {len(triples)} triples")
            return triples
        if node and verbose:
            print(f"    · {brand} ← {cand}: node found, no fashion facts")
    return []


def _wikidata_qids(brands: list[str], session, verbose: bool) -> dict[str, str]:
    """Brand names -> QIDs. Takes the first of 7 search hits whose description is about fashion (so "Supreme" or
    "Palace" do not resolve to the court or the building); results are cached in data/kg/wikidata_qids.json."""
    from fg.kg.tenures import resolve_qids
    qids = resolve_qids(brands, session)
    if verbose:
        print(f"    {len(qids)} of {len(brands)} names resolved to fashion QIDs")
    return qids


def _wikidata_rows(qids: list[str], session) -> list[dict]:
    """One WDQS query for a batch of brand QIDs: founder, parent / owner (not a person), country, HQ, inception."""
    values = " ".join(f"wd:{q}" for q in qids)
    query = f"""
SELECT ?house ?founderLabel ?parentLabel ?ownerLabel ?hqLabel ?inception ?influencedLabel WHERE {{
  VALUES ?house {{ {values} }}
  OPTIONAL {{ ?house wdt:P112 ?founder. }}
  OPTIONAL {{ ?house wdt:P749 ?parent. }}
  OPTIONAL {{ ?house wdt:P127 ?owner. FILTER NOT EXISTS {{ ?owner wdt:P31 wd:Q5. }} }}
  OPTIONAL {{ ?house wdt:P159 ?hq. }}
  OPTIONAL {{ ?house wdt:P571 ?inception. }}
  OPTIONAL {{ ?house wdt:P737 ?influenced. }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}"""
    try:
        r = session.get("https://query.wikidata.org/sparql",
                        params={"query": query, "format": "json"},
                        headers={"Accept": "application/sparql-results+json"}, timeout=90)
        r.raise_for_status()
        return r.json()["results"]["bindings"]
    except Exception as exc:  # noqa: BLE001
        print(f"WDQS batch failed: {exc}")
        return []


def wikidata_triples(brands: list[str], session, verbose: bool) -> list[Triple]:
    qids = _wikidata_qids(brands, session, verbose)
    if not qids:
        return []
    qid_to_brand = {q: b for b, q in qids.items()}
    rows = []
    qlist = list(qids.values())
    for i in range(0, len(qlist), 40):   # small batches: one big VALUES block times out with this many OPTIONALs
        rows += _wikidata_rows(qlist[i:i + 40], session)
        time.sleep(1)
    rel_map = {"founderLabel": ("founded_by", "designer"),
               "parentLabel": ("part_of", "brand"),
               "ownerLabel": ("part_of", "brand"),      # owned by (a group like LVMH or Kering)
               # no country (P17): based_in answers "which city"; a country beside the city reads as a wrong city
               "hqLabel": ("based_in", "place"),
               "influencedLabel": ("influenced_by", "brand")}
    out: list[Triple] = []
    for b in rows:
        qid = b.get("house", {}).get("value", "").rsplit("/", 1)[-1]
        brand = qid_to_brand.get(qid)
        if not brand:
            continue
        for var, (rel, otype) in rel_map.items():
            val = b.get(var, {}).get("value", "").strip()
            if val and not val.startswith("Q"):
                out.append(Triple(brand, rel, val, "brand", otype, "wikidata"))
        inc = b.get("inception", {}).get("value", "")
        if inc[:4].isdigit():
            out.append(Triple(brand, "from_era", _decade(inc[:4]), "brand", "era", "wikidata"))
    seen, kept = set(), []
    for t in out:
        if t.is_valid() and is_plausible_entity(t.object):
            k = (t.subject_key, t.relation, t.object_key)
            if k not in seen:
                seen.add(k)
                kept.append(t)
    return kept


# --------------------------------------------------------------------------- #
# KG access + CLI
# --------------------------------------------------------------------------- #
def kg_brands(db) -> list[str]:
    from fg.kg.store import KnowledgeGraph
    kg = KnowledgeGraph(db)
    rows = kg.conn.execute(
        "SELECT DISTINCT subject FROM triples WHERE subject_type='brand' ORDER BY subject"
    ).fetchall()
    kg.close()
    return [r[0] for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["dbpedia", "wikidata", "both"], default="dbpedia")
    ap.add_argument("--only-existing", action="store_true",
                    help="enrich brands already in the KG (currently the only mode)")
    ap.add_argument("--limit", type=int, default=0, help="cap number of brands (0 = all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-fashion-gate", action="store_true",
                    help="(DBpedia) accept nodes even without a fashion/clothing signal")
    ap.add_argument("--sleep", type=float, default=0.2, help="politeness delay between requests")
    ap.add_argument("--db", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--from-json", help="TEST: load a DBpedia-style JSON file instead of the net")
    ap.add_argument("--brand", help="TEST: brand name to enrich from --from-json")
    args = ap.parse_args()

    # offline test hook
    if args.from_json:
        import json
        data = json.load(open(args.from_json))
        brand = args.brand or next(iter(data)).rsplit("/", 1)[-1].replace("_", " ")
        node = _pick_node(data, RES + brand.replace(" ", "_"))
        triples = node_to_triples(brand, node, require_fashion=not args.no_fashion_gate)
        print(f"{brand}: {len(triples)} triples")
        for t in triples:
            print(f"  {t.subject} --{t.relation}--> {t.object}  [{t.object_type}]")
        return

    brands = kg_brands(args.db)
    if args.limit:
        brands = brands[:args.limit]
    print(f"{len(brands)} KG brands to enrich via {args.source}", flush=True)

    session = _session()
    all_triples: list[Triple] = []

    if args.source in ("dbpedia", "both"):
        for i, b in enumerate(brands, 1):
            all_triples += dbpedia_triples(
                b, session, require_fashion=not args.no_fashion_gate, verbose=args.verbose)
            if args.sleep:
                time.sleep(args.sleep)
            if not args.verbose:
                print(f"\r  …{i}/{len(brands)} brands, {len(all_triples)} triples",
                      end="", flush=True)
        if not args.verbose:
            print(flush=True)

    if args.source in ("wikidata", "both"):
        all_triples += wikidata_triples(brands, session, args.verbose)

    # global de-dup across sources (prefer first seen)
    seen, triples = set(), []
    for t in all_triples:
        k = (t.subject_key, t.relation, t.object_key)
        if k not in seen:
            seen.add(k)
            triples.append(t)

    print(f"→ {len(triples)} valid, de-duplicated triples")
    by_rel: dict[str, int] = {}
    for t in triples:
        by_rel[t.relation] = by_rel.get(t.relation, 0) + 1
    for rel, n in sorted(by_rel.items(), key=lambda kv: -kv[1]):
        print(f"    {n:4d}  {rel}")

    if args.dry_run:
        for t in triples[:50]:
            print(f"  {t.subject} --{t.relation}--> {t.object}")
        print("(dry-run: nothing written)")
        return

    from fg.kg.store import KnowledgeGraph
    kg = KnowledgeGraph(args.db)
    n = kg.add_triples(triples)
    # a fact that text already had keeps one row; Wikidata confirming it makes it a Wikidata fact, so the
    # trusted-founder rule in fg.kg.infer can see it (before, the text row hid the Wikidata one)
    up = 0
    for t in triples:
        up += kg.conn.execute("UPDATE triples SET source = 'wikidata' WHERE subject_key = ? AND relation = ? AND "
                              "object_key = ? AND source != 'wikidata' AND source NOT LIKE 'curated:%' AND "
                              "source NOT LIKE 'wikidata:%'", (t.subject_key, t.relation, t.object_key)).rowcount
    kg.conn.commit()
    kg.close()
    print(f"added {n} new triples (existing ones ignored); {up} existing rows confirmed by Wikidata")


if __name__ == "__main__":
    main()
