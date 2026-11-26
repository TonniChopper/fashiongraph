"""Temporal layer of the knowledge graph — what runway shows looked like, year by year.

Source: Vogue Runway top-15 (87,547 looks, 1,677 shows, 15 houses, 1996–2023), embedded with
the frozen FashionSigLIP (``experiments/vogue_top15.py``).

For every look we read how strongly it expresses each concept of a curated visual vocabulary
(``VOCAB``: silhouettes, garments, materials, colours and prints, details, aesthetics) as the cosine between the look and the concept's
text embedding, after removing each modality's mean (the modality gap). Activations are
z-scored per concept over all looks, then averaged per show. From that:

* **Collection nodes** — every show becomes a ``collection`` node with ``part_of`` its brand,
  ``from_era`` its decade, and its most expressed concepts (``uses_material``, ``has_silhouette``,
  ``features`` a garment, ``has_colour``, ``has_texture``, ``has_aesthetic``), tagged ``source = "vision:vogue_top15"``. They are
  zero-shot readings of the images, not editorial facts.
* **House signatures** — ``brand known_for concept`` for what a house shows more than the other
  houses (effect size over shows), and a ``house_signature`` table per decade. Used to explain a
  designer attribution ("reads as Chanel: tweed, chain belt").
* **concept_trend table** — (concept, house, year) → mean z over that house's shows that year,
  plus ``house = "*"`` for the whole market. This is the time axis the triples lack.

    python -m fg.kg.temporal vocab          # embed the visual vocabulary (M4, torch; once)
    python -m fg.kg.temporal build          # concept matrix  -> data/kg/concept_trends.npz
    python -m fg.kg.temporal write          # triples + concept_trend table into the KG
    python -m fg.kg.temporal remove         # undo `write`
    python -m fg.kg.temporal show "oversized"   # a concept's market series
    python -m fg.kg.temporal signature chanel   # what a house shows more than the others, per decade

Pure numpy + sqlite.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from fg.config import settings
from fg.kg.schema import Triple

logger: logging.Logger = logging.getLogger(__name__)

SOURCE = "vision:vogue_top15"
TRENDS = Path("data/kg/concept_trends.npz")
LOOKS = Path("data/embeddings/vogue_top15_fashionsiglip.npz")
CONCEPTS = Path("data/embeddings/visual_vocab_fashionsiglip.npz")
HOUSE_NAMES = {"christian dior": "Dior", "calvin klein collection": "Calvin Klein", "armani prive": "Giorgio Armani",
               "versace by fendi": "Versace", "hermes": "Hermès", "louis vuitton": "Louis Vuitton",
               "saint laurent": "Saint Laurent", "alexander mcqueen": "Alexander McQueen",
               "ralph lauren": "Ralph Lauren", "calvin klein": "Calvin Klein"}
RELATION_FOR = {"material": "uses_material", "silhouette": "has_silhouette", "garment": "features",
                "colour": "has_colour", "texture": "has_texture", "aesthetic": "has_aesthetic"}


#: Visual vocabulary for the temporal layer: things a runway photo can show. Curated, because the
#: LLM-extracted KG vocabulary is too noisy to stamp onto collections. Type -> KG entity type.
VOCAB: dict[str, list[str]] = {
    "silhouette": [
        "oversized", "fitted", "tailored", "boxy", "cropped", "slim", "wide-leg", "flared", "a-line",
        "bodycon", "draped", "structured shoulders", "padded shoulders", "cinched waist", "peplum",
        "empire waist", "drop waist", "high-waisted", "low-rise", "asymmetric", "voluminous", "layered",
        "column silhouette", "mermaid silhouette", "trapeze", "cocoon", "sheath", "ballgown", "puff sleeves",
        "mini length", "midi length", "maxi length", "sleeveless", "strapless", "one-shoulder",
        "plunging neckline", "turtleneck"],
    "garment": [
        "blazer", "trench coat", "overcoat", "puffer jacket", "leather jacket", "biker jacket",
        "bomber jacket", "cape", "poncho", "cardigan", "knit sweater", "hoodie", "t-shirt", "button-up shirt",
        "blouse", "corset", "bustier", "crop top", "tank top", "slip dress", "shirt dress", "cocktail dress",
        "evening gown", "jumpsuit", "two-piece suit", "tuxedo", "waistcoat", "pencil skirt", "pleated skirt",
        "mini skirt", "maxi skirt", "wide-leg trousers", "cargo pants", "jeans", "leggings", "shorts",
        "tracksuit", "lingerie-inspired", "kimono", "kaftan", "knee-high boots", "ankle boots", "sneakers",
        "stiletto heels", "platform shoes", "loafers", "sandals", "ballet flats", "top handle bag",
        "gloves", "wide-brim hat", "beret", "headscarf", "statement necklace", "chain belt", "sunglasses"],
    "material": [
        "leather", "suede", "denim", "silk", "satin", "chiffon", "tulle", "lace", "velvet", "wool", "tweed",
        "cashmere knit", "cotton poplin", "linen", "jersey", "mesh", "sequins", "feathers", "fur", "shearling",
        "pvc", "latex", "metallic lame", "crochet", "organza", "brocade", "quilted fabric", "neoprene", "nylon"],
    "colour": [
        "all black", "all white", "monochrome", "neutral beige", "camel", "navy", "red", "pink", "pastels",
        "neon colours", "gold", "silver", "colour blocking", "animal print", "leopard print", "florals",
        "stripes", "tartan", "houndstooth", "polka dots", "logo print", "graphic print", "paisley",
        "camouflage", "tie-dye"],
    "texture": [
        "embroidery", "beading", "fringe", "ruffles", "bows", "cut-outs", "sheer", "patchwork", "distressed",
        "pleats", "studs", "crystals"],
    "aesthetic": [
        "minimalism", "maximalism", "quiet luxury", "romantic", "gothic", "punk", "grunge", "bohemian",
        "preppy", "athleisure", "streetwear", "utilitarian", "military", "workwear", "western", "futuristic",
        "space age", "avant-garde", "deconstructed", "androgynous", "hyper-feminine", "glamorous",
        "1970s", "1980s power dressing", "1990s minimalism", "y2k", "1950s retro", "victorian", "baroque",
        "art deco", "folk", "safari", "nautical", "resort wear", "evening glamour", "business formal",
        "casual", "logomania"],
}


def vocab_embed(out: Path = Path("data/embeddings/visual_vocab_fashionsiglip.npz")) -> Path:
    """Text embeddings of VOCAB with the project's FashionSigLIP (run where torch is available)."""
    from fg.vision.embedder import FashionEmbedder
    terms = [t for ts in VOCAB.values() for t in ts]
    types = [ty for ty, ts in VOCAB.items() for _ in ts]
    E = np.asarray(FashionEmbedder().encode_texts([f"an outfit, {t}" for t in terms]), np.float32)
    np.savez_compressed(out, terms=np.array(terms), types=np.array(types), embeddings=E)
    logger.info("visual vocabulary: %d terms -> %s", len(terms), out)
    return out


def house_name(h: str) -> str:
    return HOUSE_NAMES.get(h, h.title())


def build(looks: Path = LOOKS, concepts: Path = CONCEPTS, out: Path = TRENDS, chunk: int = 4096) -> Path:
    """Per-show concept z-scores from look embeddings (chunked; ~1 min on CPU)."""
    d = np.load(looks, allow_pickle=True)
    E = d["embeddings"]
    meta = json.loads(str(d["metadata"]))
    c = np.load(concepts, allow_pickle=True)
    T = c["embeddings"].astype(np.float64)
    T = T - T.mean(0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    mu_img = E.mean(0, dtype=np.float64)
    shows = sorted({m["label"] for m in meta})
    pos = {s: i for i, s in enumerate(shows)}
    sid = np.array([pos[m["label"]] for m in meta])
    S = np.zeros((len(shows), len(T)))
    s1 = np.zeros(len(T)); s2 = np.zeros(len(T))
    for a in range(0, len(E), chunk):
        X = E[a:a + chunk].astype(np.float64) - mu_img
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        A = X @ T.T
        np.add.at(S, sid[a:a + chunk], A)
        s1 += A.sum(0); s2 += (A ** 2).sum(0)
    n = np.bincount(sid, minlength=len(shows))
    mu = s1 / len(E); sd = np.sqrt(s2 / len(E) - mu ** 2)
    Z = (S / n[:, None] - mu) / sd                                  # mean look z per show
    first = {m["label"]: m for m in meta}
    show_meta = [dict(house=first[s]["house"], show=first[s]["show"], year=first[s]["year"],
                      type=first[s]["type"], season=first[s]["season"], n_looks=int(n[i])) for i, s in enumerate(shows)]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, Z=Z.astype(np.float32), concepts=c["terms"], types=c["types"],
                        shows=json.dumps(show_meta), img_mean=mu_img.astype(np.float32),
                        text=T.astype(np.float32), act_mu=mu.astype(np.float32), act_sd=sd.astype(np.float32))
    logger.info("concept trends: %d shows x %d concepts -> %s", *Z.shape, out)
    return out


def load(path: Path = TRENDS):
    d = np.load(path, allow_pickle=True)
    return d["Z"].astype(np.float64), [str(x) for x in d["concepts"]], [str(x) for x in d["types"]], json.loads(str(d["shows"]))


def collection_triples(top_k: int = 5, min_z: float = 1.0, path: Path = TRENDS) -> list[Triple]:
    """Collection nodes with brand, decade and their most expressed concepts."""
    Z, terms, types, shows = load(path)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)          # what distinguishes a show from other shows
    out = []
    for i, s in enumerate(shows):
        brand = house_name(s["house"])
        coll = f"{brand} {s['show'].title()}"
        out.append(Triple(coll, "part_of", brand, "collection", "brand", SOURCE))
        if s["year"] > 0:
            out.append(Triple(coll, "from_era", f"{s['year'] // 10 * 10}s", "collection", "era", SOURCE))
        for j in np.argsort(-Z[i])[:top_k]:
            if Z[i, j] >= min_z:
                out.append(Triple(coll, RELATION_FOR.get(types[j], "associated_with"), terms[j],
                                  "collection", types[j], SOURCE))
    return out


def trend_rows(path: Path = TRENDS) -> list[tuple]:
    """(concept, type, house, year, value, n_shows) for every house-year and the market ("*")."""
    Z, terms, types, shows = load(path)
    groups = defaultdict(list)
    for i, s in enumerate(shows):
        if s["year"] > 0:
            groups[(s["house"], s["year"])].append(i)
            groups[("*", s["year"])].append(i)
    rows = []
    for (h, y), ix in groups.items():
        m = Z[ix].mean(0)
        hn = "*" if h == "*" else house_name(h)
        rows.extend((terms[j], types[j], hn, int(y), float(m[j]), len(ix)) for j in range(len(terms)))
    return rows


def signatures(top_k: int = 8, min_effect: float = 0.5, path: Path = TRENDS) -> dict:
    """What a house shows more than the other houses, overall and per decade (effect size in
    pooled show-level standard deviations)."""
    Z, terms, types, shows = load(path)
    H = np.array([s["house"] for s in shows])
    D = np.array([s["year"] // 10 * 10 if s["year"] > 0 else -1 for s in shows])
    sd = Z.std(0) + 1e-8
    out = {}
    for h in sorted(set(H)):
        m = H == h
        eff = (Z[m].mean(0) - Z[~m].mean(0)) / sd
        entry = dict(overall=[(terms[j], types[j], round(float(eff[j]), 2)) for j in np.argsort(-eff)[:top_k]
                              if eff[j] >= min_effect], decades={})
        for d in sorted(set(D[m])):
            md = m & (D == d)
            if d < 0 or md.sum() < 3:
                continue
            # against the other houses in the same decade: a house's handwriting in its time
            other = (~m) & (D == d)
            e2 = (Z[md].mean(0) - Z[other].mean(0)) / sd
            entry["decades"][f"{d}s"] = [(terms[j], round(float(e2[j]), 2)) for j in np.argsort(-e2)[:top_k]
                                         if e2[j] >= min_effect]
        out[house_name(h)] = entry
    return out


def signature_triples(top_k: int = 8, path: Path = TRENDS) -> list[Triple]:
    out = []
    for brand, e in signatures(top_k, path=path).items():
        for term, typ, _ in e["overall"]:
            out.append(Triple(brand, "known_for", term, "brand", typ, SOURCE))
    return out


_EXPLAIN = None


def explain_look(look_vec: np.ndarray, house: str, k: int = 4, path: Path = TRENDS) -> list[str]:
    """Concepts this look expresses strongly that are also part of the house's signature."""
    global _EXPLAIN
    if _EXPLAIN is None:
        d = np.load(path, allow_pickle=True)
        if "text" not in d.files:
            return []
        sig = {b: {t for t, _, _ in e["overall"]} | {t for ts in e["decades"].values() for t, _ in ts}
               for b, e in signatures(top_k=15, min_effect=0.3, path=path).items()}
        _EXPLAIN = dict(T=d["text"].astype(np.float64), mu_img=d["img_mean"].astype(np.float64),
                        mu=d["act_mu"].astype(np.float64), sd=d["act_sd"].astype(np.float64),
                        terms=[str(t) for t in d["concepts"]], sig=sig)
    e = _EXPLAIN
    x = np.asarray(look_vec, np.float64).reshape(-1)
    x = x / max(np.linalg.norm(x), 1e-8) - e["mu_img"]
    x /= max(np.linalg.norm(x), 1e-8)
    z = (e["T"] @ x - e["mu"]) / e["sd"]
    own = e["sig"].get(house, set())
    ranked = [e["terms"][j] for j in np.argsort(-z) if z[j] > 0.5]
    return [t for t in ranked if t in own][:k]


def _db(db_path: Path | None = None) -> sqlite3.Connection:
    from fg.kg.store import _default_db_path
    return sqlite3.connect(db_path or _default_db_path())


def write(db_path: Path | None = None, top_k: int = 5) -> dict:
    """Adds collection triples and the concept_trend table to the KG (idempotent)."""
    from fg.kg.store import KnowledgeGraph
    kg = KnowledgeGraph(db_path)
    # Collection names carry a year ("Chanel Fall 1998 Ready-To-Wear"), which the extraction-noise
    # filter of Triple.is_valid rejects; these names are structured, so insert them directly.
    from fg.kg.ontology import conform
    before = kg.count()
    rows = []
    for t in collection_triples(top_k) + signature_triples():
        c = conform(t.subject_key, t.subject_type, t.relation, t.object_key, t.object_type)
        if c and not c[3]:
            rows.append((t.subject_key, t.subject.strip(), c[0], c[1], t.object_key, t.object.strip(), c[2], t.source))
    kg.conn.executemany("""INSERT OR IGNORE INTO triples (subject_key, subject, subject_type, relation,
                           object_key, object, object_type, source) VALUES (?,?,?,?,?,?,?,?)""", rows)
    kg.conn.commit()
    added = kg.count() - before
    kg.close()
    con = _db(db_path)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS concept_trend (
            concept TEXT NOT NULL, concept_type TEXT, house TEXT NOT NULL, year INTEGER NOT NULL,
            value REAL NOT NULL, n_shows INTEGER, source TEXT,
            UNIQUE(concept, house, year, source));
        CREATE INDEX IF NOT EXISTS idx_trend_concept ON concept_trend(concept);
        CREATE INDEX IF NOT EXISTS idx_trend_year ON concept_trend(year);""")
    rows = trend_rows()
    con.executemany("INSERT OR REPLACE INTO concept_trend VALUES (?,?,?,?,?,?,?)", [r + (SOURCE,) for r in rows])
    con.executescript("""
        CREATE TABLE IF NOT EXISTS house_signature (
            house TEXT NOT NULL, period TEXT NOT NULL, concept TEXT NOT NULL, effect REAL, source TEXT,
            UNIQUE(house, period, concept, source));""")
    sig_rows = []
    for brand, e in signatures().items():
        sig_rows += [(brand, "all", t, eff, SOURCE) for t, _, eff in e["overall"]]
        for dec, ts in e["decades"].items():
            sig_rows += [(brand, dec, t, eff, SOURCE) for t, eff in ts]
    con.executemany("INSERT OR REPLACE INTO house_signature VALUES (?,?,?,?,?)", sig_rows)
    con.commit(); con.close()
    return dict(triples_added=added, trend_rows=len(rows), signature_rows=len(sig_rows))


def remove(db_path: Path | None = None) -> dict:
    con = _db(db_path)
    n = con.execute("DELETE FROM triples WHERE source = ?", (SOURCE,)).rowcount
    con.execute("DROP TABLE IF EXISTS concept_trend")
    con.execute("DROP TABLE IF EXISTS house_signature")
    con.commit(); con.close()
    return dict(triples_removed=n)


def series(concept: str, house: str = "*", db_path: Path | None = None) -> list[tuple[int, float]]:
    """Year → mean concept z for a house (or the market)."""
    con = _db(db_path)
    try:
        r = con.execute("SELECT year, value FROM concept_trend WHERE concept = ? AND house = ? ORDER BY year",
                        (concept, house)).fetchall()
    except sqlite3.OperationalError:
        r = []
    con.close()
    return [(int(y), float(v)) for y, v in r]


def movers(year: int, house: str = "*", window: int = 3, k: int = 10, db_path: Path | None = None) -> dict:
    """Concepts that rose / fell most: mean of the last `window` years up to `year` vs the window before."""
    con = _db(db_path)
    try:
        rows = con.execute("SELECT concept, concept_type, year, value FROM concept_trend "
                           "WHERE house = ? AND year BETWEEN ? AND ?", (house, year - 2 * window + 1, year)).fetchall()
    except sqlite3.OperationalError:
        rows = []
    con.close()
    now, before, typ = defaultdict(list), defaultdict(list), {}
    for c, t, y, v in rows:
        typ[c] = t
        (now if y > year - window else before)[c].append(v)
    delta = {c: float(np.mean(now[c]) - np.mean(before[c])) for c in now if before.get(c)}
    order = sorted(delta, key=delta.get)
    fmt = lambda cs: [dict(concept=c, type=typ[c], change=round(delta[c], 3)) for c in cs]  # noqa: E731
    return dict(year=year, house=house, rising=fmt(order[::-1][:k]), falling=fmt(order[:k]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Temporal layer of the KG from Vogue Runway.")
    ap.add_argument("cmd", choices=["vocab", "build", "write", "remove", "show", "movers", "signature"])
    ap.add_argument("arg", nargs="?", default="")
    ap.add_argument("--house", default="*")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--top-k", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "vocab":
        vocab_embed()
    elif a.cmd == "build":
        build()
    elif a.cmd == "write":
        print(write(top_k=a.top_k))
    elif a.cmd == "remove":
        print(remove())
    elif a.cmd == "show":
        for y, v in series(a.arg, a.house):
            print(f"{y}  {v:+.2f}  " + "#" * max(0, int((v + 1) * 10)))
    elif a.cmd == "signature":
        sig = signatures()
        for brand, e in sig.items():
            if a.arg and a.arg.lower() not in brand.lower():
                continue
            print(f"{brand}: " + ", ".join(t for t, _, _ in e["overall"]))
            for dec, ts in e["decades"].items():
                print(f"   {dec}: " + ", ".join(t for t, _ in ts))
    else:
        print(json.dumps(movers(a.year, a.house), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
