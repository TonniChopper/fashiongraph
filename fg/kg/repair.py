"""Entity-resolution repair: fixes the faults the 20-question QA evaluation exposed (experiments/kg_qa_eval.py).

1. **Person vs eponymous house.** The alias map folds "Christian Dior", "Coco Chanel", "Cristóbal Balenciaga"
   into the house node, and "Alexander McQueen", "Louis Vuitton" are both a person and a house. Founders then
   became self-loops (dropped) and designers lost their edges. Here, a full name (two or more words) that an
   extractor typed as a person becomes a designer node of its own; if a house has the same key, the person's
   key gets the suffix ``_designer`` (label unchanged).
2. **Houses typed as designers.** The majority vote typed Celine, Acne Studios and Jacquemus as designers, so
   all their creative-director edges were dropped. ``HOUSE_TYPE_FIXES`` sets them to brand.
3. **Fragments.** Surname-only designers ("Slimane", "Ford") merge into the one full name that ends with them,
   longer forms ("Cristóbal Balenciaga Eizaguirre") into the one shorter full name they start with, and nodes
   that are two people ("Maria Grazia Chiuri and Pierpaolo Piccioli") are split into both;
   corporate forms ("Prada S.p.A.", "Hermès International S.A.", "Balenciaga clothing brand") merge into the house;
   ``NAME_MERGES`` holds hand-checked spelling variants.

The text-extracted rows are re-read from the raw backup (``fashion_kg.before_ontology.sqlite``, which still has
the extractor's own types) and conformed again with the corrected types; dataset rows are kept as they are.

    python -m fg.kg.repair            # in place, backup data/kg/fashion_kg.before_repair.sqlite, report in experiments/out
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from fg.kg.ontology import _DESIGNER_ROLE, conform, map_type, source_group
from fg.kg.schema import canonical_entity, normalize_entity

DB = Path("data/kg/fashion_kg.sqlite")
RAW = Path("data/kg/fashion_kg.before_ontology.sqlite")
TEXTUAL = {"text_extraction", "dbpedia", "wikidata"}

HOUSE_TYPE_FIXES = {"celine": "brand", "acne studios": "brand", "jacquemus": "brand"}
NAME_MERGES = {"claire waight keller": "clare waight keller", "gabrielle bonheur coco chanel": "coco chanel",
               "gabrielle chanel": "coco chanel"}
#: Nodes that are two people read as one name ("Hedi Slimane, Tom Ford"): dropped.
DROP_NODES = {"hedi slimane tom ford"}
_CORP = {"s", "p", "a", "c", "sa", "sas", "sca", "spa", "plc", "se", "ag", "inc", "ltd", "group", "international",
         "malletier", "couture", "clothing", "brand", "house", "fashion"}
COLS = "subject_key, subject, subject_type, relation, object_key, object, object_type, source"


def _rows(db: Path) -> list[tuple]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(f"SELECT {COLS} FROM triples").fetchall()
    con.close()
    return rows


def _node_types(rows) -> dict[str, str]:
    t = {}
    for sk, _, st, _, ok, _, ot, _ in rows:
        t.setdefault(sk, st); t.setdefault(ok, ot)
    return t


def _person_key(display: str, brands: set[str], role: str, rel: str) -> str | None:
    """Own key for a person named in full; None for a one-word name or a house name outside a person role."""
    k = NAME_MERGES.get(normalize_entity(display), normalize_entity(display))
    if len(k.split()) < 2:
        return None
    if k in brands:  # "Alexander McQueen": the person only where the relation says so (founder, director)
        return k + "_designer" if (role, rel) in _DESIGNER_ROLE else None
    return k


def _corporate_merge(brands: set[str]) -> dict[str, str]:
    out = {}
    for b in brands:
        toks = b.split()
        while len(toks) > 1 and toks[-1] in _CORP:
            toks.pop()
        base = canonical_entity(" ".join(toks))
        if base != b and base in brands:
            out[b] = base
    return out


_NOT_NAME = {"of", "the", "for", "and", "previous", "creative", "director", "designer", "founder", "era",
             "collection", "design", "brand", "house"}


def _list_split(designers: set[str]) -> dict[str, list[str]]:
    """'maria grazia chiuri and pierpaolo piccioli', 'miuccia prada patrizio bertelli' -> both people,
    when every part is itself a designer node."""
    full = [d for d in designers if len(d.split()) > 1]
    out = {}
    for d in designers:
        parts = [x.strip() for x in d.split(" and ")] if " and " in d else \
            next(([f, d[len(f) + 1:]] for f in full if d.startswith(f + " ") and d[len(f) + 1:] in designers), [])
        if len(parts) > 1 and all(x in designers and not set(x.split()) & _NOT_NAME for x in parts):
            out[d] = parts
    return out


def _full_name_merge(designers: set[str]) -> dict[str, str]:
    """'cristobal balenciaga eizaguirre' -> 'cristobal balenciaga': a full name plus one more word (not a role word)."""
    full = [d for d in designers if len(d.split()) > 1]
    out = {}
    for d in full:
        m = [f for f in full if f != d and d.startswith(f + " ") and len(d[len(f) + 1:].split()) == 1
             and d.split()[-1] not in _NOT_NAME]
        if len(m) == 1:
            out[d] = m[0]
    return out


def _surname_merge(designers: set[str]) -> dict[str, str]:
    """'slimane' -> 'hedi slimane' when exactly one full name ends with it ('tom ford_designer' counts as 'tom ford')."""
    full = [d for d in designers if len(d.split()) > 1 and d not in DROP_NODES]
    out = {}
    for d in designers:
        if len(d.split()) == 1:
            m = [f for f in full if f.removesuffix("_designer").split()[-1] == d]
            if len(m) == 1:
                out[d] = m[0]
    return out


def repair(db: Path = DB, raw: Path = RAW, out: str = "experiments/out/kg_repair_report.json") -> dict:
    db = Path(db)
    backup = db.with_name(db.stem + ".before_repair.sqlite")
    if not backup.exists():
        shutil.copy(db, backup)
    # the current graph, not the backup: the backup is from the first run and lacks every later source
    # (brand list, web articles, Wikidata); reading it silently reverted those (11 Dec)
    cur = _rows(db)
    types = {**_node_types(cur), **HOUSE_TYPE_FIXES}
    brands = {k for k, t in types.items() if t == "brand"}

    # 1. text rows again from the raw extraction, persons named in full get their own designer node
    new, split = [], Counter()
    for sk, s, st, rel, ok, o, ot, src in _rows(raw):
        if source_group(src) not in TEXTUAL:
            continue
        keys = []
        for k, disp, t, role in ((sk, s, st, "s"), (ok, o, ot, "o")):
            pk = _person_key(disp, brands, role, rel) if map_type(t, rel, role) == "designer" else None
            if pk and pk != k:
                split[f"{disp} -> {pk}"] += 1
            k = NAME_MERGES.get(k, k)
            keys.append((pk, "designer") if pk else (k, types.get(k) or map_type(t, rel, role)))
        (sk2, sknown), (ok2, oknown) = keys
        new.append((sk2, s, st, rel, ok2, o, ot, src, sknown, oknown))
    for r in new:  # nodes only the raw rows know get the type the extractor gave them
        for key, known in ((r[0], r[8]), (r[4], r[9])):
            if known:
                types.setdefault(key, known)

    # 2. merges over every node
    designers = {k for k, t in types.items() if t == "designer"}
    splits = _list_split(designers)
    merge = {**_corporate_merge({k for k, t in types.items() if t == "brand"}), **_surname_merge(designers),
             **_full_name_merge(designers - set(splits)),
             **{k: v for k, v in NAME_MERGES.items() if k in types}}
    def m(k: str) -> str:
        while k in merge:
            k = merge[k]
        return k

    # 3. conform everything with the corrected types
    kept: dict[tuple, tuple] = {}
    why = Counter()
    candidates = [(sk, s, st, rel, ok, o, ot, src, types.get(sk), types.get(ok)) for sk, s, st, rel, ok, o, ot, src in cur]
    expanded = []
    for sk, s, st, rel, ok, o, ot, src, sknown, oknown in candidates + new:
        for sk2 in splits.get(sk, [sk]):
            for ok2 in splits.get(ok, [ok]):
                expanded.append((sk2, s if sk2 == sk else sk2.title(), st, rel, ok2, o if ok2 == ok else ok2.title(),
                                 ot, src, sknown, oknown))
    for sk, s, st, rel, ok, o, ot, src, sknown, oknown in expanded:
        sk, ok = m(sk), m(ok)
        if sk in DROP_NODES or ok in DROP_NODES:
            why["dropped: two names read as one"] += 1
            continue
        sknown, oknown = types.get(sk, sknown), types.get(ok, oknown)
        c = conform(sk, st, rel, ok, ot, sknown, oknown)
        if c is None:
            why[f"dropped {rel}"] += 1
            continue
        stype, r, otype, swapped = c
        if swapped:
            sk, s, ok, o = ok, o, sk, s
        kept.setdefault((sk, r, ok), (sk, s, stype, r, ok, o, otype, src))
    # one type per node: the type it has in the kept rows' majority
    votes: dict[str, Counter] = defaultdict(Counter)
    for sk, _, st, _, ok, _, ot, _ in kept.values():
        votes[sk][st] += 1; votes[ok][ot] += 1
    final_t = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    rows = [r for r in kept.values() if final_t[r[0]] == r[2] and final_t[r[4]] == r[6]]

    con = sqlite3.connect(db)
    con.execute("DELETE FROM triples")
    con.executemany(f"INSERT OR IGNORE INTO triples ({COLS}) VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit()
    n_after = con.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
    con.close()
    rep = dict(before=len(cur), after=n_after, type_fixes=HOUSE_TYPE_FIXES, merges=dict(sorted(merge.items())),
               list_splits=splits,
               person_splits=dict(split.most_common()), dropped=dict(why.most_common()),
               type_conflicts_dropped=len(kept) - len(rows), backup=str(backup))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"{len(cur)} -> {n_after} triples; {len(merge)} merges; {len(splits)} two-person nodes split; "
          f"{len(split)} person names split off; "
          f"{rep['type_conflicts_dropped']} rows dropped on a type conflict; report {out}")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--raw", default=str(RAW))
    a = ap.parse_args()
    repair(Path(a.db), Path(a.raw))
