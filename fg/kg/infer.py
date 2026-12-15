"""Deepen the KG: the time layer (tenures) and rule-based inference. No LLM; every new triple is derived from
triples or tables already in the graph and tagged with the rule that made it.

Rules, in order (after merging collection twins: "chanel fall 2008" from one source and "chanel fall 2008 ready
to wear" from another are one show):

* ``curated:executive`` — executives and owners (``executives_curated.csv``) become ``person`` nodes; their
  ``creative_director`` edges turn into ``executive`` edges.
* ``curated:tenure`` / ``wikidata:tenure`` — each tenure adds ``house creative_director person`` (or
  ``executive``) and ``person worked_at house``; founders noted in the table add ``founded_by``.
* ``rule:by_designer`` — a runway collection is ``by_designer`` the creative director whose tenure covers its
  show date (Spring ready-to-wear is shown the previous September, and so on; menswear is skipped).
* ``rule:successor`` — within a house and line, a director ``successor_of`` the one whose tenure ended last
  before theirs began.
* ``rule:signature`` — a designer is ``known_for`` a technique, material, silhouette, garment, colour or
  aesthetic that appears in at least 25% of their collections, in at least 3, and at least 1.5x more often
  than in all runway collections (top 5 per class).
* ``rule:era`` — a designer ``from_era`` each decade their tenures cover.
* ``rule:trusted_founders`` — where Wikidata, DBpedia or the curated table name a house's founders, text-only
  founders that disagree are dropped.
* ``visual:siglip`` — house ``resembles`` house and collection ``resembles`` an earlier collection, from the
  FashionSigLIP centroids of the runway photos (``fg.kg.visual_links``); only between nodes already in the KG.

    python -m fg.kg.infer            # in place; backup data/kg/fashion_kg.before_deepen.sqlite;
                                     # report experiments/out/kg_deepen_report.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from fg.kg import tenures as T
from fg.kg.ontology import conform, source_group
from fg.kg.schema import canonical_entity, normalize_entity

DB = Path("data/kg/fashion_kg.sqlite")
COLS = "subject_key, subject, subject_type, relation, object_key, object, object_type, source"
DERIVED = ("curated:", "wikidata:tenure", "rule:", "visual:")
FEATURES = {"uses_technique": "technique", "uses_material": "material", "has_silhouette": "silhouette",
            "features": "garment", "has_colour": "colour", "has_aesthetic": "aesthetic"}


def _person_key(name: str, brands: set[str], suffix: str = "_designer") -> str:
    k = normalize_entity(name)
    return k + suffix if k in brands else k


TRUSTED = {"wikidata", "dbpedia", "curated"}


class Graph:
    """Rows keyed by (subject, relation, object), with one type and one display name per node."""

    def __init__(self, rows):
        self.rows: dict[tuple, tuple] = {}
        self.type: dict[str, str] = {}
        names: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            names[r[0]][r[1]] += 1
            names[r[4]][r[5]] += 1
        self.name: dict[str, str] = {k: c.most_common(1)[0][0] for k, c in names.items()}  # most used display
        for r in rows:
            self.put(*r)

    def put(self, sk, s, st, rel, ok, o, ot, src) -> bool:
        c = conform(sk, st, rel, ok, ot, self.type.get(sk, st), self.type.get(ok, ot))
        if c is None:
            return False
        stype, rel, otype, swapped = c
        if swapped:
            sk, s, ok, o = ok, o, sk, s
        if (sk, rel, ok) in self.rows:
            # a duplicate keeps one row: the public-KG / curated source wins over text, so the trusted-founder
            # rule still sees it on the next run (merging "Hermès International" into "hermes" lost it before)
            old = self.rows[(sk, rel, ok)]
            if source_group(src) in TRUSTED and source_group(old[7]) not in TRUSTED:
                self.rows[(sk, rel, ok)] = old[:7] + (src,)
            return False
        self.rows[(sk, rel, ok)] = (sk, s, stype, rel, ok, o, otype, src)
        for k, n, t in ((sk, s, stype), (ok, o, otype)):
            self.type.setdefault(k, t)
            self.name.setdefault(k, n)
        return True

    def add(self, sk, rel, ok, src, st=None, ot=None) -> bool:
        return self.put(sk, self.name.get(sk, sk.removesuffix("_designer").title()), st or self.type.get(sk),
                        rel, ok, self.name.get(ok, ok.removesuffix("_designer").title()), ot or self.type.get(ok), src)

    def retype(self, key: str, new: str) -> int:
        """Give a node a new type; its rows are conformed again (dropped if they no longer fit)."""
        self.type[key] = new
        old = [r for k, r in self.rows.items() if key in (k[0], k[2])]
        for r in old:
            del self.rows[(r[0], r[3], r[4])]
        return sum(self.put(r[0], r[1], new if r[0] == key else r[2], r[3], r[4], r[5],
                            new if r[4] == key else r[6], r[7]) for r in old)

    def objects(self, rel: str) -> dict[str, set]:
        out = defaultdict(set)
        for sk, r, ok in self.rows:
            if r == rel:
                out[sk].add(ok)
        return out


def deepen(db: Path = DB, out: str = "experiments/out/kg_deepen_report.json",
           tenure_list: list[T.Tenure] | None = None, execs: list[dict] | None = None, visual: bool = True) -> dict:
    db = Path(db)
    backup = db.with_name(db.stem + ".before_deepen.sqlite")
    if not backup.exists():
        shutil.copy(db, backup)
    con = sqlite3.connect(db)
    allrows = con.execute(f"SELECT {COLS} FROM triples").fetchall()
    base = [r for r in allrows if not r[7].startswith(DERIVED)]
    # one node per show: "chanel fall 2008" (one source) is "chanel fall 2008 ready to wear" (another)
    cols = {r[0] for r in base if r[2] == "collection"} | {r[4] for r in base if r[6] == "collection"}
    twin = {k: k + " ready to wear" for k in cols
            if re.search(r"(spring|fall) (19|20)\d\d$", k) and k + " ready to wear" in cols}
    # corporate forms that enrichment added after the repair ("Hermès International S.A." -> hermes)
    from fg.kg.repair import _corporate_merge
    corp = _corporate_merge({r[0] for r in base if r[2] == "brand"} | {r[4] for r in base if r[6] == "brand"})
    twin.update(corp)
    base = [(twin.get(sk, sk), s, st, rel, twin.get(ok, ok), o, ot, src) for sk, s, st, rel, ok, o, ot, src in base]
    g = Graph(base)
    n0 = len(g.rows)
    rep: dict = {"start_triples": len(allrows), "base_triples": n0, "merged": {k: v for k, v in twin.items() if k in corp},
                 "collection_twins_merged": len(twin) - len(corp)}
    count = Counter()
    brands = {k for k, t in g.type.items() if t == "brand"}

    # executives and owners
    for e in (T.executives() if execs is None else execs):
        house, pk = canonical_entity(e["house"]), normalize_entity(e["person"])
        for sk, r, ok in [k for k in g.rows if k[2] == pk and k[1] == "creative_director"]:
            del g.rows[(sk, r, ok)]
        g.type[pk] = "person"
        g.name.setdefault(pk, e["person"])
        g.retype(pk, "person")
        if house not in g.type:
            g.type[house], g.name[house] = "brand", e["house"]
        count["executive"] += g.add(house, "executive", pk, "curated:executive", "brand", "person")

    # tenures
    tl = T.load() if tenure_list is None else tenure_list
    founders = defaultdict(set)
    for t in tl:
        house = canonical_entity(t.house)
        if g.type.get(house) not in (None, "brand"):
            continue
        g.type.setdefault(house, "brand")
        g.name.setdefault(house, t.house)
        if t.role == "executive":
            ptype, pk = "person", _person_key(t.person, brands, "_person")
        elif t.role == "worked_at" and g.type.get(_person_key(t.person, brands)) != "designer":
            # Wikidata's employer lists models and staff too: only known designers stay designers
            ptype, pk = "person", _person_key(t.person, brands, "_person")
        else:
            ptype, pk = "designer", _person_key(t.person, brands)
        if g.type.get(pk) not in (None, ptype):
            continue
        g.name.setdefault(pk, t.person)
        g.type.setdefault(pk, ptype)
        src = f"{t.source}:tenure"
        if t.role == "creative_director":
            count["creative_director"] += g.add(house, "creative_director", pk, src, "brand", "designer")
        elif t.role == "executive":
            count["executive"] += g.add(house, "executive", pk, src, "brand", "person")
        count["worked_at"] += g.add(pk, "worked_at", house, src, ptype, "brand")
    for t in tl:
        if "founder" in t.note and t.role == "creative_director":
            house, pk = canonical_entity(t.house), _person_key(t.person, brands)
            founders[house].add(pk)
            count["founded_by"] += g.add(house, "founded_by", pk, f"{t.source}:tenure", "brand", "designer")

    # trusted founders: Wikidata / DBpedia / curated beat text extraction
    trusted = defaultdict(set, {h: set(v) for h, v in founders.items()})
    for sk, _, _, r, ok, _, _, src in base:  # base rows: a public-KG row may be a duplicate of a text row in g
        if r == "founded_by" and source_group(src) in ("wikidata", "dbpedia"):
            trusted[sk].add(ok)
    dropped = []
    for (sk, r, ok), row in list(g.rows.items()):
        if r == "founded_by" and trusted.get(sk) and ok not in trusted[sk] \
                and source_group(row[7]) in ("text_extraction", "web"):
            dropped.append(f"{row[1]} founded_by {row[5]}")
            del g.rows[(sk, r, ok)]
    rep["founders_dropped"] = dropped


    # collection -> designer
    by_house = defaultdict(list)
    for t in tl:
        if t.role == "creative_director" and t.line == "women":
            by_house[canonical_entity(t.house)].append(t)
    part_of = {sk: ok for (sk, r, ok) in g.rows if r == "part_of" and g.type.get(sk) == "collection"}
    designed: dict[str, list[str]] = defaultdict(list)
    unassigned = Counter()
    for col, house in part_of.items():
        p = T.parse_show(col[len(house):] if col.startswith(house) else col)
        if p is None or house not in by_house:
            continue
        d = T.show_date(*p)
        hits = [t for t in by_house[house] if t.covers(d)]
        if not hits:
            unassigned[house] += 1
            continue
        for t in hits:
            pk = _person_key(t.person, brands)
            if g.add(col, "by_designer", pk, "rule:by_designer", "collection", "designer"):
                designed[pk].append(col)
                count["by_designer"] += 1
    rep["collections_without_designer"] = dict(unassigned)

    # successors
    for house, ts in by_house.items():
        ts = sorted(ts, key=lambda t: t.start)
        for b in ts:
            before = [a for a in ts if a is not b and a.end and a.end <= b.start + T.SLACK and a.start < b.start]
            if before:
                last = max(a.end for a in before)
                for a in before:
                    if a.end == last and a.person != b.person:
                        count["successor_of"] += g.add(_person_key(b.person, brands), "successor_of",
                                                       _person_key(a.person, brands), "rule:successor",
                                                       "designer", "designer")

    # designer signatures from their collections
    feats = {rel: g.objects(rel) for rel in FEATURES}
    cols = [c for c in part_of]
    total = Counter()
    for rel, m in feats.items():
        for c in cols:
            for x in m.get(c, ()):
                total[(rel, x)] += 1
    sig = {}
    for pk, cs in designed.items():
        if len(cs) < 6:
            continue
        mine = Counter((rel, x) for rel, m in feats.items() for c in cs for x in m.get(c, ()))
        picks = []
        for (rel, x), n in mine.items():
            share, base_share = n / len(cs), total[(rel, x)] / len(cols)
            if n >= 3 and share >= 0.25 and share / base_share >= 1.5:
                picks.append((rel, x, share / base_share, share))
        out_sig = []
        for rel in FEATURES:
            for rel_, x, lift, share in sorted([p for p in picks if p[0] == rel], key=lambda p: -p[2])[:5]:
                if g.add(pk, "known_for", x, "rule:signature", "designer", FEATURES[rel]):
                    count["signature"] += 1
                    out_sig.append(f"{g.name.get(x, x)} (x{lift:.1f}, {share:.0%})")
        sig[g.name.get(pk, pk)] = out_sig
    rep["signatures"] = sig

    # eras
    eras = {k for k, t in g.type.items() if t == "era"}
    for t in tl:
        if t.role != "creative_director":
            continue
        pk = _person_key(t.person, brands)
        for dec in range(t.start.year // 10 * 10, (t.end or date.today()).year + 1, 10):
            if f"{dec}s" in eras:
                count["era"] += g.add(pk, "from_era", f"{dec}s", "rule:era", "designer", "era")

    # visual resemblance
    from fg.kg import visual_links as V
    if visual and V.NPZ.exists():
        keys, houses, years, C = V.centroids()
        ex = []
        for a, r, b, sim in V.links(keys, houses, years, C):
            want = "brand" if a in houses else "collection"
            if g.type.get(a) == want and g.type.get(b) == want and g.add(a, r, b, "visual:siglip", want, want):
                count[f"resembles_{want}"] += 1
                if want == "collection" and len(ex) < 12 and houses[keys.index(a)] != houses[keys.index(b)]:
                    ex.append(f"{g.name.get(a, a)} -> {g.name.get(b, b)} ({sim:.3f})")
        rep["resembles_examples_across_houses"] = ex

    rows = list(g.rows.values())
    con.execute("DELETE FROM triples")
    con.executemany(f"INSERT OR IGNORE INTO triples ({COLS}) VALUES (?,?,?,?,?,?,?,?)", rows)
    con.execute("DROP TABLE IF EXISTS tenures")
    con.execute("CREATE TABLE tenures (house_key TEXT, house TEXT, person_key TEXT, person TEXT, role TEXT, "
                "line TEXT, start TEXT, end TEXT, source TEXT)")
    con.executemany("INSERT INTO tenures VALUES (?,?,?,?,?,?,?,?,?)",
                    [(canonical_entity(t.house), t.house,
                      _person_key(t.person, brands, "_person") if g.type.get(_person_key(t.person, brands)) != "designer"
                      else _person_key(t.person, brands),
                      t.person, t.role, t.line, t.start.isoformat(), t.end.isoformat() if t.end else None, t.source)
                     for t in tl])
    con.commit()
    con.close()
    rep.update(end_triples=len(rows), added=dict(count), tenures=len(tl), backup=str(backup))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"{len(allrows)} -> {len(rows)} triples; added {dict(count)}; "
          f"{len(dropped)} text founders dropped; report {out}")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DB))
    a = ap.parse_args()
    deepen(Path(a.db))
