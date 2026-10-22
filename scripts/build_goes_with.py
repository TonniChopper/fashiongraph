"""Build outfit-compatibility knowledge from Polyvore.

Each Polyvore item id is ``<set_id>_<index>``; items sharing a set_id form one
curated outfit. We group the ~94k items (HF ``polyvore`` parquet) into ~21.6k
outfits, read each item's fine-grained ``category`` ("Day Dresses", "Ankle
Booties", …), and learn which categories are worn together.

Raw co-occurrence is dominated by ubiquitous categories (everything pairs with
"Earrings"), so we normalise with **lift** = P(a,b) / (P(a)·P(b)) and also keep
the conditional P(b|a). Lift > 1 means the pair co-occurs more than chance — the
real "goes-with" signal.

Outputs (both idempotent):
  * ``data/kg/compatibility.json`` — runtime table the stylist queries:
    per-category ranked complements with lift/conditional/support.
  * ``goes_with`` edges in the KG for strong, well-supported pairs
    (source="polyvore"), so compatibility is first-class graph knowledge.

    python scripts/build_goes_with.py --dry-run          # stats only
    python scripts/build_goes_with.py                    # write json + KG edges
    python scripts/build_goes_with.py --lift-min 1.3 --support-min 30
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PARQUET_GLOB = "data/raw/polyvore/data/*.parquet"
OUT_JSON = "data/kg/compatibility.json"


def load_outfits(parquet_glob: str) -> list[list[str]]:
    """Group parquet items into outfits (by set_id prefix); return category lists."""
    import pyarrow.parquet as pq
    sets: dict[str, list[str]] = defaultdict(list)
    files = sorted(glob.glob(parquet_glob))
    if not files:
        raise SystemExit(f"no parquet at {parquet_glob} — download Polyvore first")
    for f in files:
        t = pq.read_table(f, columns=["item_ID", "category"])
        for iid, cat in zip(t.column("item_ID").to_pylist(), t.column("category").to_pylist()):
            if iid and cat:
                sets[iid.rsplit("_", 1)[0]].append(cat.strip())
    return [cats for cats in sets.values() if len(cats) >= 2]  # need a pair


def cooccurrence(outfits: list[list[str]]) -> tuple[Counter, Counter, int]:
    """Solo and unordered-pair outfit counts (an outfit counts a category once)."""
    solo: Counter = Counter()
    pair: Counter = Counter()
    for cats in outfits:
        uniq = sorted(set(cats))
        for c in uniq:
            solo[c] += 1
        for a, b in itertools.combinations(uniq, 2):
            pair[(a, b)] += 1
    return solo, pair, len(outfits)


def build_table(solo: Counter, pair: Counter, n: int, *, support_min: int) -> dict:
    """Per-category ranked complements with lift, conditional prob, support."""
    complements: dict[str, list[dict]] = defaultdict(list)
    for (a, b), support in pair.items():
        if support < support_min:
            continue
        lift = (support * n) / (solo[a] * solo[b])
        pmi = math.log(lift) if lift > 0 else 0.0
        complements[a].append({"category": b, "lift": round(lift, 3),
                               "cond": round(support / solo[a], 3),
                               "pmi": round(pmi, 3), "support": support})
        complements[b].append({"category": a, "lift": round(lift, 3),
                               "cond": round(support / solo[b], 3),
                               "pmi": round(pmi, 3), "support": support})
    for a in complements:
        complements[a].sort(key=lambda d: (d["lift"], d["support"]), reverse=True)
    return {
        "source": "polyvore",
        "n_outfits": n,
        "categories": dict(solo),
        "complements": dict(complements),
    }


def to_goes_with_edges(table: dict, *, lift_min: float, support_min: int, max_edges: int):
    """Strong, well-supported category pairs → symmetric goes_with Triples."""
    from fg.kg.schema import Triple
    seen: set[tuple[str, str]] = set()
    rows = []
    for a, comps in table["complements"].items():
        for c in comps:
            b = c["category"]
            if c["lift"] < lift_min or c["support"] < support_min:
                continue
            key = tuple(sorted((a.lower(), b.lower())))
            if key in seen:
                continue
            seen.add(key)
            rows.append((a, b, c["lift"], c["support"]))
    rows.sort(key=lambda r: (r[2], r[3]), reverse=True)
    rows = rows[:max_edges]
    triples = []
    for a, b, _lift, _sup in rows:  # symmetric: emit both directions
        triples.append(Triple(a, "goes_with", b, "garment", "garment", "polyvore"))
        triples.append(Triple(b, "goes_with", a, "garment", "garment", "polyvore"))
    return triples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet-glob", default=PARQUET_GLOB)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--support-min", type=int, default=20,
                    help="min outfits a pair must co-occur in (table + edges)")
    ap.add_argument("--lift-min", type=float, default=1.25,
                    help="min lift for a pair to become a KG goes_with edge")
    ap.add_argument("--max-edges", type=int, default=400, help="cap on KG edges (per direction ×2)")
    ap.add_argument("--db", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    outfits = load_outfits(args.parquet_glob)
    solo, pair, n = cooccurrence(outfits)
    print(f"{n} outfits | {len(solo)} categories | {len(pair)} co-occurring pairs")
    table = build_table(solo, pair, n, support_min=args.support_min)

    # preview a few high-lift complements
    print("\nsample 'complete the look' (by lift, support ≥ {}):".format(args.support_min))
    for cat in ("Day Dresses", "Jackets", "Ankle Booties", "Clutches"):
        comps = table["complements"].get(cat, [])[:4]
        if comps:
            s = ", ".join(f"{c['category']} (lift {c['lift']}, n={c['support']})" for c in comps)
            print(f"  {cat}: {s}")

    edges = to_goes_with_edges(table, lift_min=args.lift_min,
                               support_min=args.support_min, max_edges=args.max_edges)
    print(f"\n{len(edges)} goes_with edges ({len(edges)//2} unordered pairs, "
          f"lift ≥ {args.lift_min}, support ≥ {args.support_min})")

    if args.dry_run:
        print("(dry-run: nothing written)")
        return

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(table, fh)
    print(f"wrote {args.out}")

    from fg.kg.store import KnowledgeGraph
    kg = KnowledgeGraph(args.db)
    added = kg.add_triples(edges)
    kg.close()
    print(f"added {added} new goes_with triples to the KG")


if __name__ == "__main__":
    main()
