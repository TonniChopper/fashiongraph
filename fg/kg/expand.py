"""Grow the KG from the datasets on disk — statistics over expert or catalogue labels, no LLM.

Every triple goes through the ontology (``fg.kg.ontology``) on insert, like everything else.

* ``fashionpedia`` — 46k images with expert labels on every garment (CC BY 4.0). For each of the 13 main
  garment categories and each named sub-type ("bomber jacket", "trench coat", "sheath dress"):
  sub-type ``is_a`` category; the silhouettes, waistlines and lengths (``has_silhouette``), necklines,
  openings, finishes and prints (``uses_technique``), non-textile materials (``uses_material``) that are
  over-represented on it (lift >= 1.5, enough support); accessories and garments worn together in one
  photo (``goes_with``, lift).
* ``products`` — 44k e-commerce products: the catalogue taxonomy (article type ``is_a`` sub-category
  ``is_a`` master category; the majority parent where the catalogue is inconsistent). The catalogue's season
  is the listing season, not what a garment suits, so it is not used.
* ``visuelle`` — VISUELLE 2.0, 5.4k Italian fast-fashion products: fabrics over-represented in each
  garment category (``uses_material``), its season (``suits_season``), category ``is_a`` parent.
* ``richwear`` — brands tagged on 321k wear.jp street outfits: brands that are worn together far more
  often than chance (``worn_with``, lift) — links Japanese street labels to the runway houses.
* ``styling`` — the styling detectors on every runway look: the techniques and styling moves each
  collection shows most compared with other collections (``uses_technique``).

    python -m fg.kg.expand all            # or one of: fashionpedia products visuelle richwear styling
    python -m fg.kg.expand all --dry-run  # count only
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from fg.kg.schema import Triple

RAW = Path("data/raw")


def _lifted(cnt: dict, base: Counter, n_sub: int, n_all: int, min_lift=1.5, min_sup=30, top=6):
    """Items over-represented in a subset: lift = P(item | subset) / P(item), with minimum support."""
    out = []
    for item, k in cnt.items():
        if k < max(min_sup, 0.05 * n_sub):
            continue
        lift = (k / n_sub) / (base[item] / n_all)
        if lift >= min_lift:
            out.append((lift, item, k))
    return [(i, round(l, 2), k) for l, i, k in sorted(out, reverse=True)[:top]]


# ------------------------------------------------------------------ Fashionpedia
_FP_CATS = {"shirt, blouse": "shirt", "top, t-shirt, sweatshirt": "top", "bag, wallet": "bag",
            "tights, stockings": "tights", "headband, head covering, hair accessory": "headband",
            "glasses": "glasses"}
_FP_SKIP = {"symmetrical", "set-in sleeve", "plain (pattern)", "no waistline", "normal waist", "regular (fit)",
            "no special manufacturing technique", "no non-textile material", "no opening", "lining", "zip-up",
            "fly (opening)", "single breasted", "above-the-hip (length)", "wrist-length", "hip (length)",
            "short (length)", "sleeveless", "elbow-length", "three quarter (length)", "collarless", "plastic"}
_FP_GROUP = {"silhouette": "has_silhouette", "waistline": "has_silhouette", "length": "has_silhouette",
             "neckline type": "uses_technique", "opening type": "uses_technique",
             "textile finishing, manufacturing techniques": "uses_technique", "textile pattern": "uses_technique",
             "animal": "uses_technique", "non-textile material type": "uses_material", "leather": "uses_material"}
_REL_TYPE = {"has_silhouette": "silhouette", "uses_technique": "technique", "uses_material": "material"}
_FP_RENAME = {"bead(a)": "beading", "sequin(a)": "sequins", "applique(a)": "appliqué", "rivet(a)": "rivets",
              "dolman (sleeve), batwing (sleeve)": "batwing sleeve", "dress (coat )": "dress coat",
              "letters, numbers": "lettering print", "plant": "botanical print", "cartoon": "cartoon print",
              "dot": "polka dot", "check": "check print", "stripe": "stripes", "floral": "floral print",
              "geometric": "geometric print", "abstract": "abstract print", "fair isle": "fair isle knit"}


def _fp_name(raw: str) -> str:
    if raw in _FP_RENAME:
        return _FP_RENAME[raw]
    return re.sub(r"\s+", " ", re.sub(r"[()]", " ", raw)).strip()


def fashionpedia() -> list[Triple]:
    src = "fashionpedia"
    d = json.load(open(RAW / "fashionpedia-attributes/instances_attributes_train2020.json"))
    attrs = {a["id"]: (a["name"], a["supercategory"]) for a in d["attributes"]}
    cats = {c["id"]: _FP_CATS.get(c["name"], c["name"]) for c in d["categories"]}
    main = {cid for cid in cats if cid <= 12}
    accessory = {cid for cid in cats if 13 <= cid <= 26}
    by_cat, by_nick, base, n_cat, n_nick = defaultdict(Counter), defaultdict(Counter), Counter(), Counter(), Counter()
    img = defaultdict(set)
    for an in d["annotations"]:
        cid = an["category_id"]
        img[an["image_id"]].add(cid)
        if cid not in main:
            continue
        names = [attrs[a] for a in an["attribute_ids"] if a in attrs]
        n_cat[cid] += 1
        base.update(n for n, _ in names)
        by_cat[cid].update(n for n, _ in names)
        for nick in (n for n, g in names if g == "nickname"):
            n_nick[(cid, nick)] += 1
            by_nick[(cid, nick)].update(n for n, _ in names if n != nick)
    group = {n: g for n, g in attrs.values()}
    n_all = sum(n_cat.values())
    out = []

    def add(subject, cnt, n_sub, ref, n_ref):
        for rel_group in ("has_silhouette", "uses_technique", "uses_material"):
            sub = {a: k for a, k in cnt.items() if _FP_GROUP.get(group[a]) == rel_group and a not in _FP_SKIP}
            for a, _, _ in _lifted(sub, ref, n_sub, n_ref):
                out.append(Triple(subject, rel_group, _fp_name(a), "garment", _REL_TYPE[rel_group], src))

    for cid in main:
        add(cats[cid], by_cat[cid], n_cat[cid], base, n_all)
    for (cid, nick), n in n_nick.items():
        if n < 80:
            continue
        name = _fp_name(nick)                        # "bomber (jacket)" -> "bomber jacket"
        out.append(Triple(name, "is_a", cats[cid], "garment", "garment", src))
        if n >= 150:                                # what makes this sub-type distinct within its category
            add(name, by_nick[(cid, nick)], n, by_cat[cid], n_cat[cid])
    # worn together in one photo: main garments and accessories
    n_img = len(img)
    occ = Counter(c for s in img.values() for c in s if c in main | accessory)
    pair = Counter(p for s in img.values() for p in combinations(sorted(c for c in s if c in main | accessory), 2))
    for (a, b), k in pair.items():
        lift = k * n_img / (occ[a] * occ[b])
        if k >= 200 and lift >= 1.3 and (a in main or b in main):
            out.append(Triple(cats[a], "goes_with", cats[b], "garment", "garment", src))
    return out


# ------------------------------------------------------------------ product catalogue
_PLURAL_ONLY = {"jeans", "shorts", "trousers", "leggings", "tights", "pants", "capris", "sunglasses", "glasses",
                "briefs", "boxers", "jeggings", "track pants", "flip flops", "innerwear", "topwear", "bottomwear",
                "loungewear and nightwear", "accessories", "apparel", "footwear", "dress", "headwear", "eyewear"}


def _singular(name: str) -> str:
    n = name.strip().lower()
    if n == "tshirts":
        return "t-shirt"
    if n in _PLURAL_ONLY or not n.endswith("s") or n.endswith("ss"):
        return n
    return n[:-3] + "y" if n.endswith("ies") else n[:-1]


def products() -> list[Triple]:
    import pyarrow.parquet as pq
    src = "fashion_product_images"
    rows = []
    for f in sorted(glob.glob(str(RAW / "fashion-product-images-small/data/*.parquet"))):
        t = pq.read_table(f, columns=["masterCategory", "subCategory", "articleType", "season"])
        rows += t.to_pylist()
    rows = [r for r in rows if r["masterCategory"] in ("Apparel", "Footwear", "Accessories")]
    parent = defaultdict(Counter)                    # a few article types sit under two sub-categories
    for r in rows:
        a, s_, m = _singular(r["articleType"]), _singular(r["subCategory"]), _singular(r["masterCategory"])
        parent[a][s_] += 1; parent[s_][m] += 1
    out = [Triple(x, "is_a", c.most_common(1)[0][0], "garment", "garment", src)
           for x, c in parent.items() if c.most_common(1)[0][0] != x]
    return out


# ------------------------------------------------------------------ VISUELLE 2.0
_V_DROP = {"nice", "hron", "technical", "fluid", "cloth"}
_V_PARENT = ("dress", "coat", "cardigan", "top", "shirt", "skirt", "duster")


def visuelle() -> list[Triple]:
    src = "visuelle2"
    items = {}
    for f in ("stfore_train.csv", "stfore_test.csv"):
        p = RAW / "visuelle" / f
        if p.exists():
            for r in csv.DictReader(open(p)):
                items[(r["external_code"], r["season"])] = (r["category"], r["fabric"], r["season"][:2])
    if not items:
        return []
    base = Counter(fab for _, fab, _ in items.values() if fab not in _V_DROP)
    by, sea, n = defaultdict(Counter), defaultdict(Counter), Counter()
    for cat, fab, s in items.values():
        n[cat] += 1; sea[cat][s] += 1
        if fab not in _V_DROP:
            by[cat][fab] += 1
    out = []
    n_all = sum(n.values())
    ss_share = sum(c["SS"] for c in sea.values()) / n_all
    for cat in n:
        for fab, _, _ in _lifted(by[cat], base, n[cat], sum(base.values()), min_lift=1.5, min_sup=15, top=4):
            out.append(Triple(cat, "uses_material", fab, "garment", "material", src))
        share = sea[cat]["SS"] / n[cat]
        if n[cat] >= 30 and (share >= min(0.95, 1.5 * ss_share) or share <= 1 - min(0.95, 1.5 * (1 - ss_share))):
            out.append(Triple(cat, "suits_season", "summer" if share > 0.5 else "winter", "garment", "property", src))
        words = cat.split()
        if len(words) > 1 and words[-1] in _V_PARENT:
            out.append(Triple(cat, "is_a", words[-1], "garment", "garment", src))
    return out


# ------------------------------------------------------------------ RichWear brands
_RW_ALIAS = {"ユニクロ": "UNIQLO", "無印良品": "MUJI", "しまむら": "Shimamura", "ザラ": "ZARA"}
_RW_JUNK = {"nan", "no brand", "vintage", "clear", "used", "handmade", "古着", "ハンドメイド", "古着屋"}


def richwear(min_brand=300, min_pair=40, min_lift=2.0, top=6) -> list[Triple]:
    src = "richwear"
    p = RAW / "richwear/RichWear/brands.txt"
    if not p.exists():
        return []
    from fg.kg.schema import canonical_entity
    from fg.kg.temporal import HOUSE_NAMES
    houses = {canonical_entity(h) for h in HOUSE_NAMES} | {canonical_entity(v) for v in HOUSE_NAMES.values()}
    outfits, display = [], {}
    for line in open(p, encoding="utf-8", errors="ignore"):
        bs = set()
        for b in line.strip().split(","):
            b = _RW_ALIAS.get(b.strip(), b.strip())
            if not b or b.lower() in _RW_JUNK or not b.isascii():
                continue
            k = canonical_entity(b)
            if len(k) >= 2:
                bs.add(k); display.setdefault(k, b)
        outfits.append(bs)
    n = len(outfits)
    occ = Counter(k for s in outfits for k in s)
    keep = {k for k, c in occ.items() if c >= min_brand or (k in houses and c >= 50)}
    pair = Counter(pp for s in outfits for pp in combinations(sorted(s & keep), 2))
    best = defaultdict(list)
    for (a, b), k in pair.items():
        lift = k * n / (occ[a] * occ[b])
        if k >= (15 if a in houses or b in houses else min_pair) and lift >= min_lift:
            best[a].append((lift, b)); best[b].append((lift, a))
    out, seen = [], set()
    for a, lst in best.items():
        for _, b in sorted(lst, reverse=True)[:top]:
            if frozenset((a, b)) not in seen:
                seen.add(frozenset((a, b)))
                out.append(Triple(display[a], "worn_with", display[b], "brand", "brand", src))
    return out


# ------------------------------------------------------------------ styling on the runway
def styling(top=3, min_z=1.5) -> list[Triple]:
    from fg.kg.temporal import house_name
    from fg.vision.styling import StylingDetector
    det = StylingDetector.load()
    d = np.load("data/embeddings/vogue_top15_fashionsiglip.npz", allow_pickle=True)
    meta = json.loads(str(d["metadata"]))
    E = d["embeddings"]
    keep = np.isin(det.kinds, ["technique", "move"])
    P = np.concatenate([det.proba(E[s:s + 4096])[:, keep] for s in range(0, len(E), 4096)])
    labels = np.array(det.labels)[keep]
    show = np.array([f"{house_name(m['house'])} {m['show'].title()}" for m in meta])
    names, inv = np.unique(show, return_inverse=True)
    S = np.zeros((len(names), P.shape[1])); np.add.at(S, inv, P)
    cnt = np.bincount(inv)
    S /= cnt[:, None]
    Z = (S - S.mean(0)) / (S.std(0) + 1e-8)
    out = []
    for i, coll in enumerate(names):
        if cnt[i] < 8:
            continue
        for j in np.argsort(-Z[i])[:top]:
            if Z[i, j] >= min_z:
                out.append(Triple(coll, "uses_technique", labels[j], "collection", "technique", "vision:styling"))
    return out


SOURCES = {"fashionpedia": fashionpedia, "products": products, "visuelle": visuelle, "richwear": richwear,
           "styling": styling}


def _insert(kg, triples):
    """Collection names carry a year, which Triple.is_valid's noise filter rejects; conform them directly."""
    from fg.kg.ontology import conform
    plain = [t for t in triples if t.subject_type != "collection"]
    added = kg.add_triples(plain)
    coll = []
    for t in triples:
        if t.subject_type == "collection":
            c = conform(t.subject_key, t.subject_type, t.relation, t.object_key, t.object_type,
                        kg.node_type(t.subject_key), kg.node_type(t.object_key))
            if c and not c[3]:
                coll.append((t.subject_key, t.subject, c[0], c[1], t.object_key, t.object, c[2], t.source))
    before = kg.count()
    kg.conn.executemany("INSERT OR IGNORE INTO triples (subject_key, subject, subject_type, relation, object_key, "
                        "object, object_type, source) VALUES (?,?,?,?,?,?,?,?)", coll)
    kg.conn.commit()
    return added + kg.count() - before


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=list(SOURCES) + ["all"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    from fg.kg.store import KnowledgeGraph
    kg = None if a.dry_run else KnowledgeGraph(a.db)
    for name in (list(SOURCES) if a.what == "all" else [a.what]):
        ts = SOURCES[name]()
        rels = Counter(t.relation for t in ts)
        if kg is None:
            print(f"{name:13s} {len(ts):6d} candidate triples {dict(rels)}")
        else:
            print(f"{name:13s} {len(ts):6d} candidates -> {_insert(kg, ts):6d} new triples {dict(rels)}")
    if kg is not None:
        print("KG now:", kg.count(), "triples")
        kg.close()


if __name__ == "__main__":
    main()
