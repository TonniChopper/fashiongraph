"""FashionGraph ontology: 14 entity types and 26 relations, each with the type pairs it may connect.

Everything that enters the KG is conformed here:

* a raw type from an extractor (LLM extraction produced 60+ subject and 140+ object types: ``sub_brand``
  next to ``sub-brand``, ``fabric``, ``trend``, ``texture``, ``country``, ``garment_feature``, but also
  ``helicopter_model``, ``airline``, ``lipstick``) is mapped onto one of the 12 types, or dropped;
* a node keeps one type: the majority of its mapped occurrences (so "Hubert de Givenchy", typed
  ``person`` once and ``designer`` many times, is a designer; a node typed only ``person`` is dropped);
* the vague ``associated_with`` is never stored: it is resolved by the types it connects
  (collection → garment = ``features``, collection → colour = ``has_colour``, brand → aesthetic =
  ``known_for``, anything → era = ``from_era``) or dropped;
* every stored triple must use an allowed (subject type, object type) pair for its relation.

    python -m fg.kg.ontology report      # types and relations in the stored KG against the ontology
    python -m fg.kg.ontology clean       # conform the stored KG in place (backup kept next to it)
    python -m fg.kg.ontology diagram     # experiments/paper/fig_ontology.{dot,svg,png}
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

#: The 14 entity types and what each holds.
TYPES: dict[str, str] = {
    "brand": "fashion house, label, sub-brand, line or group (Dior, McQ, LVMH)",
    "designer": "a person who designs for or directs a house (founder, creative director)",
    "collection": "a dated show or collection (Chanel Fall 1998 Ready-to-Wear)",
    "garment": "garments, shoes and accessories (trench coat, platform shoes, handbag)",
    "silhouette": "the shape of a look (A-line, oversized, column)",
    "material": "fabrics and materials (silk, tweed, leather)",
    "colour": "colours and colour schemes",
    "property": "physical qualities of a material or surface, incl. texture and season (breathable, sheer, winter)",
    "technique": "construction and styling devices (draping, asymmetric cut, half-tuck, distressing)",
    "aesthetic": "named styles, movements and trends (minimalism, grunge, quiet luxury)",
    "era": "a decade or year (1990s)",
    "place": "city, region or country (Paris, Italy)",
    "person": "a non-designer tied to a house: executive, owner, or an artist / musician in a collaboration "
              "(Domenico De Sole, Bernard Arnault, Pharrell Williams)",
    "tier": "market tier of a brand from the curated brand list (luxury, premium, street, archive, niche)",
}

#: Raw extractor types -> one of the 12 (keys are normalised: lower case, "-" and " " -> "_").
TYPE_MAP: dict[str, str] = {
    **{t: t for t in TYPES if t not in ("person", "tier")},  # tier only comes from the brand list  # a raw "person" is a designer in a designer role, else dropped
    "sub_brand": "brand", "line": "brand", "label": "brand", "fashion_house": "brand", "company": "brand",
    "house": "brand", "diffusion_line": "brand",
    "show": "collection",
    "accessory": "garment", "dress": "garment", "clothing": "garment", "watch": "garment", "shoe": "garment",
    "shoes": "garment", "bag": "garment", "category": "garment", "jewellery": "garment", "jewelry": "garment",
    "shape": "silhouette", "fit": "silhouette",
    "fabric": "material", "textile": "material", "denim": "material", "leather": "material",
    "color": "colour", "colour_combination": "colour", "color_combination": "colour",
    "texture": "property", "season": "property", "quality": "property", "attribute": "property",
    "garment_feature": "technique", "feature": "technique", "design": "technique", "process": "technique",
    "print": "technique", "weaving_technique": "technique", "craft": "technique", "detail": "technique",
    "trend": "aesthetic", "style": "aesthetic", "movement": "aesthetic", "art_movement": "aesthetic",
    "subculture": "aesthetic", "market_trend": "aesthetic",
    "year": "era", "date": "era", "decade": "era", "period": "era",
    "city": "place", "country": "place", "region": "place", "location": "place",
    "ceo": "person", "executive": "person", "chairman": "person", "businessman": "person",
    "artist": "person", "musician": "person", "celebrity": "person", "rapper": "person", "singer": "person",
    "photographer": "person", "athlete": "person",
    "businesswoman": "person",
}

_STYLE = ("garment", "silhouette", "aesthetic", "material", "colour", "technique", "property")

#: relation -> allowed (subject type, object type) pairs.
RELATIONS: dict[str, set[tuple[str, str]]] = {
    "founded_by": {("brand", "designer"), ("brand", "person")},
    "creative_director": {("brand", "designer")},
    "successor_of": {("designer", "designer")},
    "collaborated_with": set(product(("brand", "designer"), ("brand", "designer"))) | {("brand", "person"),
                                                                                       ("person", "brand")},
    "influenced_by": set(product(("brand", "designer", "collection", "garment", "aesthetic"),
                                 ("brand", "designer", "aesthetic", "era"))),
    "part_of": {("collection", "brand"), ("brand", "brand"), ("collection", "collection")},
    "based_in": {("brand", "place"), ("designer", "place")},
    "uses_material": set(product(("brand", "designer", "collection", "garment"), ("material",))),
    "has_silhouette": set(product(("brand", "designer", "collection", "garment"), ("silhouette",))),
    "from_era": set(product(("brand", "designer", "collection", "garment", "aesthetic", "silhouette",
                             "material", "technique"), ("era",))),
    "known_for": set(product(("brand", "designer"), _STYLE + ("collection",))),
    "features": {("collection", "garment")},
    "uses_technique": {("collection", "technique"), ("garment", "technique")},
    "has_colour": set(product(("collection", "garment"), ("colour",))),
    "has_aesthetic": set(product(("collection", "garment", "silhouette", "material"), ("aesthetic",))),
    "has_texture": set(product(("material", "collection", "garment"), ("property",))),
    "has_property": set(product(("material", "garment"), ("property",))),
    "suits_season": set(product(("material", "garment"), ("property",))),
    "goes_with": {("garment", "garment")},
    "is_a": {("garment", "garment")},              # sub-type -> type (bomber jacket is_a jacket)
    "worn_with": {("brand", "brand")},             # brands combined in one street outfit far above chance
    "executive": {("brand", "person")},            # CEO, president, chairman (not a designer)
    "worked_at": {("designer", "brand"), ("person", "brand")},  # any job at a house, from tenures
    "by_designer": {("collection", "designer")},   # inferred: the show date falls in the director's tenure
    "resembles": {("collection", "collection"), ("brand", "brand")},  # visual: FashionSigLIP centroids
    "has_tier": {("brand", "tier")},               # curated brand list (data/kg/brands.yaml)
}

#: Input-only relation: accepted from extractors, resolved by types, never stored.
VAGUE = "associated_with"

#: Relations whose subject/object are sometimes swapped by extractors ("Michele creative_director Gucci").
FLIPPABLE = {"creative_director", "based_in"}
#: Relations that are often used for a signature ("Burberry has_silhouette raincoats" = known for raincoats).
_LOOSE = {VAGUE, "known_for", "uses_material", "has_silhouette", "features"}
#: Raw person types that mean "designer" when the relation says so (object of founded_by, …).
_PERSON = {"person", "designers", "entrepreneur"}
_DESIGNER_ROLE = {("o", "founded_by"), ("o", "creative_director"), ("o", "successor_of"), ("s", "successor_of")}
#: Roles in which a stored or raw "person" stays a person (executive, staff): keeps `clean` idempotent.
_PERSON_ROLE = {("o", "executive"), ("s", "worked_at"), ("o", "founded_by"), ("o", "collaborated_with"),
                ("s", "collaborated_with")}

_JUNK = re.compile(r"not (explicitly )?(specified|mentioned|stated)|^various\b|\bunknown\b|^none$|^n a$|^n/a$")
#: Polyvore's category list mixes in home and beauty goods; they are not fashion entities.
NOT_FASHION = frozenset({
    "accent chairs", "accent tables", "beauty products", "blankets", "blush", "body moisturizers",
    "candles candleholders", "ceiling lights", "drinkware", "electronics", "eye makeup", "eyeliner", "eyeshadow",
    "face powder", "floor lamps", "floral decor", "font", "food drink", "foundation", "fragrance",
    "hair styling tools", "holiday decorations", "home decor", "lip gloss", "lipstick", "makeup", "makeup brushes",
    "mascara", "men s fragrance", "nail polish", "nail treatments", "office accessories", "rugs", "serveware",
    "small storage", "sofas", "sports outdoors", "stationery", "table lamps", "tech accessories", "throw pillows",
    "vases"})


#: Raw ``source`` values that are datasets or pipelines; anything else is a document or web page an LLM read.
SOURCE_GROUPS: dict[str, str] = {
    "vision:vogue_top15": "runway_vision", "vision:styling": "runway_styling", "vlm_runway": "vlm_runway",
    "polyvore": "polyvore", "richwear": "richwear", "fashionpedia": "fashionpedia",
    "fabric_ontology": "fabric_ontology", "wikidata": "wikidata", "dbpedia": "dbpedia",
    "fashion_product_images": "fashion_product_images", "visuelle2": "visuelle2",
}


def source_group(src: str) -> str:
    """Dataset name; ``curated``, ``wikidata``, ``inference`` or ``visual`` for the deepening step
    (``fg.kg.infer``); ``text_extraction`` for triples an LLM read from a document or web page."""
    if src in SOURCE_GROUPS:
        return SOURCE_GROUPS[src]
    for prefix, group in (("curated:", "curated"), ("list:", "curated"), ("wikidata:", "wikidata"),
                          ("rule:", "inference"), ("visual:", "visual"), ("web:", "web")):
        if src.startswith(prefix):
            return group
    return "text_extraction"


def map_type(raw: str | None, rel: str = "", role: str = "") -> str | None:
    """One of the 12 types for a raw type, or None. A raw person is a designer in a designer role."""
    key = re.sub(r"[\s\-]+", "_", (raw or "").strip().lower())
    if key in TYPE_MAP:
        return TYPE_MAP[key]
    if key in _PERSON and (role, rel) in _DESIGNER_ROLE - {("o", "founded_by")}:
        return "designer"
    if key == "person" and (role, rel) in _PERSON_ROLE:
        return "person"
    if key in _PERSON and (role, rel) in _DESIGNER_ROLE:
        return "designer"
    return None


def resolve(rel: str, s: str, o: str) -> str | None:
    """A relation that fits (s, o): the given one if allowed, else a specific one for vague input."""
    if rel in RELATIONS and (s, o) in RELATIONS[rel]:
        return rel
    if rel not in _LOOSE:
        return None
    if o == "era":
        return "from_era"
    for r in ("features", "uses_technique", "has_colour", "has_aesthetic", "has_texture", "known_for"):
        if (s, o) in RELATIONS[r]:
            return r
    return None


def conform(s_key: str, s_raw: str | None, rel: str, o_key: str, o_raw: str | None,
            s_known: str | None = None, o_known: str | None = None) -> tuple[str, str, str, bool] | None:
    """(subject type, relation, object type, swapped) in the ontology, or None if the triple does not fit.

    s_known / o_known: the node's settled type (e.g. from the stored KG), which wins over the raw type.
    swapped: subject and object must be exchanged (a reversed creative_director / based_in).
    """
    if not s_key or not o_key or s_key == o_key or _JUNK.search(s_key) or _JUNK.search(o_key):
        return None
    if s_key in NOT_FASHION or o_key in NOT_FASHION:
        return None
    s = s_known if s_known in TYPES else map_type(s_raw, rel, "s")
    o = o_known if o_known in TYPES else map_type(o_raw, rel, "o")
    if s is None or o is None:
        return None
    r = resolve(rel, s, o)
    if r:
        return s, r, o, False
    if rel in FLIPPABLE and (o, s) in RELATIONS[rel]:
        return o, rel, s, True
    return None


# ------------------------------------------------------------------ the stored KG
def _db_path() -> Path:
    from fg.kg.store import _default_db_path
    return Path(_default_db_path())


def node_types(rows) -> dict[str, str]:
    """Majority mapped type per node key (ties broken by the order of TYPES). rows: (s_key, s_type, rel, o_key, o_type)."""
    votes: dict[str, Counter] = defaultdict(Counter)
    for sk, st, rel, ok, ot in rows:
        for k, t, role in ((sk, st, "s"), (ok, ot, "o")):
            m = t if t in TYPES else map_type(t, rel, role)  # stored types (incl. person) are kept
            if m:
                votes[k][m] += 1
    order = {t: i for i, t in enumerate(TYPES)}
    return {k: max(c, key=lambda t: (c[t], -order[t])) for k, c in votes.items()}


def stats(con: sqlite3.Connection) -> dict:
    q = lambda sql: dict(con.execute(sql).fetchall())  # noqa: E731
    return dict(triples=con.execute("SELECT COUNT(*) FROM triples").fetchone()[0],
                subject_types=q("SELECT subject_type, COUNT(*) FROM triples GROUP BY 1 ORDER BY 2 DESC"),
                object_types=q("SELECT object_type, COUNT(*) FROM triples GROUP BY 1 ORDER BY 2 DESC"),
                relations=q("SELECT relation, COUNT(*) FROM triples GROUP BY 1 ORDER BY 2 DESC"))


def report(db: Path | None = None) -> dict:
    con = sqlite3.connect(f"file:{db or _db_path()}?mode=ro", uri=True)
    s = stats(con)
    off_t = sorted((set(s["subject_types"]) | set(s["object_types"])) - set(TYPES))
    off_r = sorted(set(s["relations"]) - set(RELATIONS))
    bad = 0
    for st, r, ot in con.execute("SELECT subject_type, relation, object_type FROM triples"):
        bad += r not in RELATIONS or (st, ot) not in RELATIONS[r]
    print(f"{s['triples']} triples; {len(s['subject_types'])} subject types, {len(s['object_types'])} object types, "
          f"{len(s['relations'])} relations")
    print(f"off-ontology types: {len(off_t)}; off-ontology relations: {off_r}; triples outside the allowed pairs: {bad}")
    print("relations:", s["relations"])
    return dict(s, off_types=off_t, off_relations=off_r, outside_pairs=bad)


def clean(db: Path | None = None, out: str = "experiments/out/kg_ontology_report.json") -> dict:
    """Conforms every stored triple to the ontology, in place. A backup is kept next to the DB."""
    db = Path(db or _db_path())
    backup = db.with_name(db.stem + ".before_ontology.sqlite")
    if not backup.exists():
        shutil.copy(db, backup)
    con = sqlite3.connect(db)
    before = stats(con)
    rows = con.execute("SELECT subject_key, subject, subject_type, relation, object_key, object, object_type, source "
                       "FROM triples").fetchall()
    nt = node_types([(r[0], r[2], r[3], r[4], r[6]) for r in rows])
    kept, why, remapped = [], Counter(), Counter()
    for sk, s, st, rel, ok, o, ot, src in rows:
        if sk == ok or _JUNK.search(sk) or _JUNK.search(ok):
            why["junk or self-loop"] += 1; continue
        if sk not in nt or ok not in nt:
            why["node has no type in the ontology"] += 1; continue
        c = conform(sk, st, rel, ok, ot, nt[sk], nt[ok])
        if c is None:
            why[f"pair not allowed for {rel}"] += 1; continue
        if c[1] != rel:
            remapped[f"{rel} -> {c[1]}"] += 1
        if c[3]:
            remapped[f"{rel} reversed"] += 1
            sk, s, ok, o = ok, o, sk, s
        kept.append((sk, s, c[0], c[1], ok, o, c[2], src))
    con.execute("DELETE FROM triples")
    con.executemany("INSERT OR IGNORE INTO triples (subject_key, subject, subject_type, relation, object_key, object, "
                    "object_type, source) VALUES (?,?,?,?,?,?,?,?)", kept)
    con.commit()
    after = stats(con)
    con.close()
    rep = dict(before=before, after=after, dropped=dict(why.most_common()), remapped=dict(remapped.most_common()),
               backup=str(backup))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"before: {before['triples']} triples, {len(before['subject_types'])} subject / "
          f"{len(before['object_types'])} object types, {len(before['relations'])} relations")
    print(f"after:  {after['triples']} triples, {len(after['subject_types'])} subject / "
          f"{len(after['object_types'])} object types, {len(after['relations'])} relations")
    print("dropped:", dict(why.most_common(12)))
    print("remapped:", dict(remapped.most_common(12)))
    print("backup:", backup, "| report:", out)
    return rep


def diagram(db: Path | None = None, out_dir: str = "experiments/paper", min_edges: int = 20) -> Path:
    """The ontology as it is populated: 12 type nodes (entity counts), one edge per type pair listing its relations
    with triple counts; relation/type-pair combinations with fewer than min_edges triples are left out."""
    import subprocess
    con = sqlite3.connect(f"file:{db or _db_path()}?mode=ro", uri=True)
    ents = Counter()
    for k, t in con.execute("SELECT subject_key, subject_type FROM triples UNION SELECT object_key, object_type FROM triples"):
        ents[t] += 1
    edges = con.execute("SELECT subject_type, relation, object_type, COUNT(*) FROM triples GROUP BY 1,2,3").fetchall()
    con.close()
    groups = {"actors": ("brand", "designer", "person", "collection"), "look": ("garment", "silhouette", "technique", "aesthetic"),
              "matter": ("material", "colour", "property"), "context": ("era", "place", "tier")}
    fill = {"actors": "#E8EEF7", "look": "#EEF5E9", "matter": "#FBF1E4", "context": "#F1ECF6"}
    lines = ['digraph ontology {', '  graph [rankdir=LR, fontname="Helvetica", nodesep=0.5, ranksep=1.6, splines=true];',
             '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#555555"];',
             '  edge [fontname="Helvetica", fontsize=9, color="#888888", fontcolor="#444444", arrowsize=0.6];']
    for g, ts in groups.items():
        lines.append(f'  subgraph cluster_{g} {{ label="{g}"; fontsize=10; fontcolor="#777777"; color="#DDDDDD";')
        for t in ts:
            lines.append(f'    {t} [label="{t}\\n{ents.get(t, 0):,} entities", fillcolor="{fill[g]}"];')
        lines.append("  }")
    pairs: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for s, r, o, n in edges:
        if n >= min_edges:
            pairs[(s, o)].append((r, n))
    top = max(sum(n for _, n in v) for v in pairs.values())
    for (s, o), rs in sorted(pairs.items(), key=lambda kv: -sum(n for _, n in kv[1])):
        tot = sum(n for _, n in rs)
        label = "\\n".join(f"{r} {n:,}" for r, n in sorted(rs, key=lambda x: -x[1]))
        lines.append(f'  {s} -> {o} [label="{label}", penwidth={0.7 + 3.0 * (tot / top) ** 0.5:.2f}];')
    lines.append("}")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    dot = out / "fig_ontology.dot"
    dot.write_text("\n".join(lines))
    for fmt_ in ("svg", "png"):
        subprocess.run(["dot", f"-T{fmt_}", "-Gdpi=200" if fmt_ == "png" else "-Gdpi=72", str(dot), "-o",
                        str(out / f"fig_ontology.{fmt_}")], check=True)
    print("wrote", dot, "and .svg/.png")
    return dot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "clean", "diagram"])
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    {"report": report, "clean": clean, "diagram": diagram}[a.cmd](a.db)


if __name__ == "__main__":
    main()
