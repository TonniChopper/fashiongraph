"""Link free-text values to the graph's vocabulary.

Text and VLM extraction wrote many values as phrases ("silicone-coated tweed", "Silk or satin",
"Paris, 11th arrondissement", "cotton-like fabric for the shorts"). Each phrase is its own node with one
fact, so it connects to nothing. This pass moves such facts onto the vocabulary nodes they mention.

* ``string`` (default, no model): a one-fact node of a value type (material, aesthetic, garment, silhouette,
  technique, colour, property, place) whose name contains the name of a well-connected node of the same type
  (degree >= 3, at most three words, whole words; the head noun plural-insensitive) is replaced by that node —
  by every such node when it names several ("lace tulle" -> lace, tulle; "Florence, Tuscany" -> Florence). A
  garment phrase must end with the garment ("bell-bottom jeans" -> jeans). Values made only of generic words
  ("light fabric") are dropped.
* ``embed`` (laptop, needs the vision extra): what is left is compared with the hubs of its type through the
  FashionSigLIP text encoder; a value moves to its nearest hub when the cosine is at least ``--threshold`` and
  clearly ahead of the second hub. Without ``--apply`` it only writes the candidates for review.

    python -m fg.kg.vocab_link                     # string pass, in place; backup .before_vocab.sqlite
    python -m fg.kg.vocab_link embed               # candidates -> experiments/out/vocab_embed_candidates.csv
    python -m fg.kg.vocab_link embed --apply       # move the candidates above the threshold
    python -m fg.kg.vocab_link apply-csv --min-cosine 0.9   # apply the reviewed CSV (rows deleted = rejected)

Run ``python -m fg.kg.infer`` afterwards: signatures and other rules then see the linked values.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

DB = Path("data/kg/fashion_kg.sqlite")
COLS = "subject_key, subject, subject_type, relation, object_key, object, object_type, source"
VALUE_TYPES = {"material", "aesthetic", "garment", "silhouette", "technique", "colour", "property", "place"}
GENERIC = {"fabric", "fabrics", "material", "materials", "textile", "textiles", "light", "heavy", "soft", "fine",
           "various", "other", "different", "luxury", "luxurious", "quality", "high", "garment", "garments",
           "clothing", "clothes", "piece", "pieces", "item", "items", "style", "styles", "look", "looks", "and",
           "or", "of", "the", "a", "with", "for", "in", "like", "type", "types"}


def _sing(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def _tok(key: str) -> list[str]:
    """Words, with only the last one (the head noun) made singular: 'leather miniskirts' -> leather miniskirt,
    while 'tights' inside a phrase stays 'tights' and 'tight' stays 'tight'."""
    t = key.split()
    return t[:-1] + [_sing(t[-1])] if t else t


def _match(hay: list[str], needle: list[str], head: bool) -> bool:
    """needle occurs in hay as whole words; with head=True it must end at hay's last word."""
    n = len(needle)
    if head:
        return hay[-n:] == needle
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1)) or \
        any(hay[i:i + n - 1] + [_sing(hay[i + n - 1])] == needle for i in range(len(hay) - n + 1))


def _load(db: Path):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(f"SELECT {COLS} FROM triples").fetchall()
    con.close()
    deg, typ, name = Counter(), {}, defaultdict(Counter)
    for sk, s, st, _, ok, o, ot, _ in rows:
        for k, t, n in ((sk, st, s), (ok, ot, o)):
            deg[k] += 1
            typ[k] = t
            name[k][n] += 1
    return rows, deg, typ, {k: c.most_common(1)[0][0] for k, c in name.items()}


def leaves(deg, typ) -> list[str]:
    return [k for k, d in deg.items() if d == 1 and typ[k] in VALUE_TYPES]


def hubs(deg, typ) -> dict[str, list[str]]:
    out = defaultdict(list)
    for k, d in deg.items():
        if d >= 3 and typ[k] in VALUE_TYPES and len(k.split()) <= 3 and not any(ch.isdigit() for ch in k):
            out[typ[k]].append(k)
    return out


def string_map(leaf_keys, deg, typ) -> tuple[dict[str, list[str]], list[str]]:
    """leaf -> hubs it names (longest matches only), and the leaves to drop as generic."""
    hub = hubs(deg, typ)
    mapping, drop = {}, []
    for leaf in leaf_keys:
        toks = _tok(leaf)
        if all(t in GENERIC for t in leaf.split()):
            drop.append(leaf)
            continue
        head = typ[leaf] == "garment"  # a garment phrase names its garment last ("western-themed boots")
        found = [h for h in hub[typ[leaf]] if h != leaf and _match(toks, _tok(h), head)]
        found = [h for h in found if not any(h != o and _match(_tok(o), _tok(h), False) for o in found)]
        if found:
            mapping[leaf] = sorted(found)
    return mapping, drop


def apply(db: Path, mapping: dict[str, list[str]], drop: list[str], names: dict[str, str], tag: str,
          out: str) -> dict:
    db = Path(db)
    backup = db.with_name(db.stem + ".before_vocab.sqlite")
    if not backup.exists():
        shutil.copy(db, backup)
    con = sqlite3.connect(db)
    rows = con.execute(f"SELECT {COLS} FROM triples").fetchall()
    new, moved = [], 0
    dropset = set(drop)
    for sk, s, st, rel, ok, o, ot, src in rows:
        if sk in dropset or ok in dropset:
            continue
        subs = [(k, names.get(k, k)) for k in mapping.get(sk, [])] or [(sk, s)]
        objs = [(k, names.get(k, k)) for k in mapping.get(ok, [])] or [(ok, o)]
        moved += sk in mapping or ok in mapping
        for k1, n1 in subs:
            for k2, n2 in objs:
                if k1 != k2:
                    new.append((k1, n1, st, rel, k2, n2, ot, src))
    con.execute("DELETE FROM triples")
    con.executemany(f"INSERT OR IGNORE INTO triples ({COLS}) VALUES (?,?,?,?,?,?,?,?)", new)
    con.commit()
    n_after = con.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
    con.close()
    rep = dict(step=tag, triples_before=len(rows), triples_after=n_after, facts_moved=moved,
               nodes_linked=len(mapping), nodes_dropped=len(drop), backup=str(backup),
               examples={names.get(k, k): [names.get(h, h) for h in v] for k, v in list(mapping.items())[:60]},
               dropped=[names.get(k, k) for k in drop[:60]])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"{tag}: {len(mapping)} values linked, {len(drop)} dropped, {moved} facts moved; "
          f"{len(rows)} -> {n_after} triples; report {out}")
    return rep


def run_string(db: Path = DB, out: str = "experiments/out/vocab_link_report.json") -> dict:
    rows, deg, typ, names = _load(db)
    lv = leaves(deg, typ)
    mapping, drop = string_map(lv, deg, typ)
    rep = apply(db, mapping, drop, names, "string", out)
    _, deg2, typ2, _ = _load(db)
    rep.update(leaves_before=len(lv), leaves_after=len(leaves(deg2, typ2)))
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"one-fact value nodes: {rep['leaves_before']} -> {rep['leaves_after']}")
    return rep


def embed_candidates(leaf_keys, hub_keys, names, encode, threshold: float = 0.85, margin: float = 0.03):
    """[(leaf, hub, cosine, second)] where the best hub clears the threshold and beats the second by margin.
    encode(list[str]) -> unit vectors."""
    import numpy as np
    if not leaf_keys or len(hub_keys) < 2:
        return []
    L = encode([names[k] for k in leaf_keys])
    H = encode([names[k] for k in hub_keys])
    S = L @ H.T
    out = []
    for i, k in enumerate(leaf_keys):
        j1, j2 = np.argsort(-S[i])[:2]
        if S[i, j1] >= threshold and S[i, j1] - S[i, j2] >= margin:
            out.append((k, hub_keys[j1], float(S[i, j1]), float(S[i, j2])))
    return out


def run_embed(db: Path = DB, threshold: float = 0.9, do_apply: bool = False,
              out_csv: str = "experiments/out/vocab_embed_candidates.csv") -> list:
    from fg.vision.embedder import FashionEmbedder
    emb = FashionEmbedder()
    rows, deg, typ, names = _load(db)
    lv, hub = leaves(deg, typ), hubs(deg, typ)
    cands = []
    for t in VALUE_TYPES - {"place"}:
        cands += embed_candidates([k for k in lv if typ[k] == t], hub[t], names, emb.encode_texts, threshold)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["value", "type", "linked_to", "cosine", "second_best"])
        for k, h, s, s2 in sorted(cands, key=lambda x: -x[2]):
            w.writerow([names[k], typ[k], names[h], f"{s:.3f}", f"{s2:.3f}"])
    print(f"{len(cands)} candidates (cosine >= {threshold}) -> {out_csv}")
    if do_apply:
        apply(db, {k: [h] for k, h, _, _ in cands}, [], names, "embed", "experiments/out/vocab_embed_report.json")
    return cands


def apply_csv(db: Path = DB, path: str = "experiments/out/vocab_embed_candidates.csv", min_cosine: float = 0.9,
              out: str = "experiments/out/vocab_embed_report.json") -> dict:
    """Apply reviewed embedding candidates: rows with cosine >= min_cosine whose value is still a one-fact node.
    Delete rows from the CSV to reject them. No model needed."""
    rows, deg, typ, names = _load(db)
    key_of = defaultdict(list)
    for k, n in names.items():
        key_of[(n, typ[k])].append(k)
    hub_of = {(names[k], typ[k]): k for k in deg if deg[k] >= 3}
    mapping = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if float(r["cosine"]) < min_cosine:
            continue
        hub = hub_of.get((r["linked_to"], r["type"]))
        for k in key_of.get((r["value"], r["type"]), []):
            if deg[k] == 1 and hub and hub != k:
                mapping[k] = [hub]
    return apply(db, mapping, [], names, f"embed (csv, cosine >= {min_cosine})", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="string", choices=["string", "embed", "apply-csv"])
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--min-cosine", type=float, default=0.9)
    a = ap.parse_args()
    if a.cmd == "string":
        run_string(Path(a.db))
    elif a.cmd == "apply-csv":
        apply_csv(Path(a.db), min_cosine=a.min_cosine)
    else:
        run_embed(Path(a.db), a.threshold, a.apply)
