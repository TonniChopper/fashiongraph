"""Fashion articles scraped earlier with trafilatura (``data/raw/trafilatura``, URL list in ``data/urls.txt``) as a
KG source: runway reviews and industry news from WWD, Vogue, Hypebeast, Dazed, i-D, Harper's Bazaar, Grazia, Coveteur.

    python -m fg.kg.articles stats       # what is there: reviews, news, skipped, collections found (no LLM)
    python -m fg.kg.articles extract     # LLM triples (Ollama), resumable, into data/kg/web_articles/triples.jsonl
    python -m fg.kg.articles extract --kind show --redo   # reviews again (old lines kept in a backup)
    python -m fg.kg.brands load          # loads them together with the brand pages (same cleaning, source web:<url>)

A runway review names one show in its title ("Loewe Fall 2026: Unserious Luxury", "Burberry AW26: ..."). That show
becomes a ``collection`` node in the same naming as the runway photos ("Loewe Fall 2026 Ready-to-Wear") with
``part_of`` its house, and what the review says the clothes look like (garments, materials, colours, silhouettes,
techniques) is moved from the house to that collection: one season's look is not the house signature. News keeps
the extractor's subjects. House-level facts (founder, creative director, city, owner) follow the brand-page rule:
from two pages, or here also when the headline names both sides ("Meryll Rogge takes Marni").
Lifestyle pieces (spa, beauty, deals), pages with under 80 words of text and index pages that are only lists of
headlines or captions are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from fg.kg.schema import Triple, canonical_entity, normalize_entity

RAW = Path("data/raw/trafilatura")
OUT = Path("data/kg/web_articles/triples.jsonl")
MIN_WORDS = 80
LIFESTYLE = re.compile(r"beauty|skincare|\bskin\b|\bspa\b|spas|wellness|perfume|fragrance|makeup|\bnails?\b|\bhair\b|"
                       r"deals|black.friday|recipe|healer|horoscope|relationship|giving.up.goals|remedies|"
                       r"set.the.mood|basketball", re.I)
SEASON = re.compile(r"\b(pre[- ]?fall|resort|cruise|spring(?:[/ -]summer)?|summer|fall(?:[/ -]winter)?|"
                    r"autumn(?:[/ -]winter)?|winter|ss|aw|fw)\s*['’]?\s*(20\d\d|\d\d)\b", re.I)
SHOW_WORDS = re.compile(r"runway|shows?-reviews|collection|ready-to-wear|menswear|couture|fashion-week|review", re.I)
#: In a runway review these describe the season's clothes, so they belong to the collection, not the house.
LOOK = {"features", "has_colour", "uses_technique", "has_aesthetic", "has_texture", "uses_material", "has_silhouette"}
#: A review describes one show; the house facts the extractor adds from it are mostly guesses ("Marni founded_by
#: Meryll Rogge"). Only the creative director is kept from a review (see ``house_fact_ok``).
REVIEW_DROP = {"founded_by", "based_in", "executive", "successor_of", "part_of", "worked_at"}
GENERIC_COLLECTION = re.compile(r"^(the |a |new |this |capsule |latest )*(collection|line|capsule)$", re.I)


NOT_A_HOUSE = re.compile(r"street style|fashion week|trends?\b|\bbest\b|\bshows?\b|runway", re.I)


def _season(s: str) -> str:
    s = s.lower().replace("-", " ")
    if s.startswith(("pre", )):
        return "Pre Fall"
    if s in {"resort", "cruise"}:
        return "Resort"
    if s.startswith(("spring", "summer", "ss")):
        return "Spring"
    return "Fall"                       # fall, fall/winter, autumn, winter, aw, fw


def collection_name(title: str, stem: str = "") -> tuple[str, str] | None:
    """('Loewe Fall 2026 Ready-to-Wear', 'Loewe') when the headline starts with a house and a season, else None.
    'Burberry AW26: ...' -> Fall 2026; 'MFW: How To Watch Gucci's Fall/Winter 2026 Show' -> None (not a review)."""
    m = SEASON.search(title)
    if not m:
        return None
    house = title[:m.start()].strip(" -–—:,")
    mens = re.search(r"\bmen['’]?s$", house, re.I)
    house = re.sub(r"(\s+(summer|spring|autumn|winter|fall|pre|women['’]?s|men['’]?s))+$", "", house, flags=re.I)
    house = re.sub(r"['’]s$", "", house)                       # "Khaite’s Spring 2026"
    if not house or ":" in house or len(house.split()) > 4 or not house[0].isupper() or NOT_A_HOUSE.search(house):
        return None
    year = m.group(2)
    year = year if len(year) == 4 else "20" + year
    season = _season(m.group(1))
    hint = f"{title} {stem}".lower()
    kind = ("Couture" if "couture" in hint else "Bridal" if "bridal" in hint else
            "Menswear" if mens or re.search(r"menswear|\bmen'?s\b|-mens-", hint) else
            "" if season in {"Resort", "Pre Fall"} else "Ready-to-Wear")
    return " ".join(x for x in (house, season, year, kind) if x), house


def listed_house_show(title: str, stem: str = "") -> tuple[str, str] | None:
    """'Pierpaolo Piccioli Channels His Euphoric Charge for Balenciaga FW26' -> Balenciaga Fall 2026: the headline
    has a season and names exactly one house from the brand list."""
    from fg.kg.brands import mentions, read_brands
    m = SEASON.search(title)
    hits = [b["name"] for b in read_brands() if mentions(title, b)] if m else []
    if len(hits) != 1 or re.search(r"teams? up|collab|capsule|\bx\b|\bdrops?\b", title, re.I):
        return None
    return collection_name(f"{hits[0]} {title[m.start():]}", stem)


def prose_share(text: str) -> float:
    """Share of lines that are sentences (12+ words, end like a sentence). Section and index pages came out as
    lists of headlines or photo captions (WWD loads the review body by script): near 0."""
    lines = text.splitlines()
    return sum(len(x.split()) >= 12 and bool(re.search(r"[.!?\"”’)]$", x)) for x in lines) / max(len(lines), 1)


def parse(path: Path) -> dict | None:
    """Header (TITLE, AUTHOR, DATE, URL), then the body without repeated lines and menu crumbs (gallery pages
    repeat the caption once per photo)."""
    raw = path.read_text(errors="ignore")
    head, _, body = raw.partition("\n\n")
    meta = dict(re.findall(r"^(TITLE|AUTHOR|DATE|URL): ?(.*)$", head, re.M))
    if not meta.get("URL"):
        return None
    seen, lines = set(), []
    for line in body.splitlines():
        line = line.strip(" -•\t")
        if len(line.split()) < 6 or line in seen:
            continue
        seen.add(line)
        lines.append(line)
    text = "\n".join(lines)
    title = meta.get("TITLE", "").strip()
    from fg.kg.brands import domain
    a = {"file": path.name, "url": meta["URL"].strip(), "title": title, "date": meta.get("DATE", "")[:10],
         "site": domain(meta["URL"].strip()), "text": text, "words": len(text.split())}
    coll = collection_name(title, path.stem)
    if coll is None and SHOW_WORDS.search(path.stem):
        coll = collection_name(title.split(" at ")[0], path.stem) or listed_house_show(title, path.stem)
    a["kind"] = "show" if coll else "news"
    a["collection"], a["house"] = coll if coll else ("", "")
    return a


def articles(raw: Path = RAW) -> tuple[list[dict], Counter]:
    """Usable articles (one per URL) and why the rest were skipped."""
    out, why, urls = [], Counter(), set()
    for f in sorted(raw.glob("*.txt")):
        a = parse(f)
        if a is None:
            why["no header"] += 1
        elif a["url"] in urls:
            why["duplicate url"] += 1
        elif a["words"] >= MIN_WORDS and prose_share(a["text"]) < 0.3:
            why["headlines or captions, no prose"] += 1
        elif LIFESTYLE.search(f"{a['title']} {f.stem}") and a["kind"] != "show":
            why["lifestyle"] += 1
        elif a["words"] < MIN_WORDS:
            why["under 80 words"] += 1
        else:
            urls.add(a["url"])
            out.append(a)
    return out, why


def chunks(text: str, size: int = 300, most: int = 4) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)][:most]


def context(a: dict) -> str:
    if a["kind"] == "show":
        return (f"Runway review of the collection {a['collection']} by {a['house']} ({a['site']}, {a['date']}). "
                f"Extract mainly what this collection shows: its garments (features), materials (uses_material), "
                f"colours (has_colour), silhouettes (has_silhouette), techniques (uses_technique) and aesthetic "
                f"(has_aesthetic), with subject '{a['collection']}' and subject_type collection. Also the "
                f"designer who made it (creative_director of '{a['house']}') and collaborations.")
    return f"Fashion news ({a['site']}, {a['date']}): {a['title']}."


def forget(kind: str, out: Path = OUT) -> int:
    """Drop the extracted triples and done-markers of one kind of article (backup kept), so they run again."""
    arts, _ = articles()
    urls = {"web:" + a["url"] for a in arts if a["kind"] == kind}
    lines = out.read_text().splitlines() if out.exists() else []
    keep = [x for x in lines if ("web:" + json.loads(x).get("done", "")) not in urls
            and json.loads(x).get("source") not in urls]
    out.with_suffix(f".before_redo_{kind}.jsonl").write_text("\n".join(lines) + "\n")
    out.write_text("\n".join(keep) + ("\n" if keep else ""))
    return len(lines) - len(keep)


def extract(limit: int = 0, backend: str | None = None, model: str | None = None, out: Path = OUT,
            kind: str = "", redo: bool = False) -> None:
    from fg.kg.extractor import extract_triples
    from fg.llm import get_llm
    llm = get_llm(backend, **({"model": model} if model else {}))
    arts, _ = articles()
    if kind:
        arts = [a for a in arts if a["kind"] == kind]
        if redo:
            print(f"removed {forget(kind, out)} old lines of {kind} articles")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(x).get("done") for x in out.read_text().splitlines() if '"done"' in x}
    todo = [a for a in arts if a["url"] not in done][: limit or None]
    with out.open("a") as fh:
        for i, a in enumerate(todo, 1):
            n = 0
            for ch in chunks(a["text"], most=4 if a["kind"] == "show" else 3):
                for t in extract_triples(f"{context(a)}\n{ch}", llm, source="web:" + a["url"]):
                    fh.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")
                    n += 1
            fh.write(json.dumps({"done": a["url"]}) + "\n")
            fh.flush()
            print(f"[{i}/{len(todo)}] {a['kind']:4} {a['title'][:70]}: +{n} triples", flush=True)


# --------------------------------------------------------------------------- #
# read back (used by fg.kg.brands.load): rules apply at read time, so they can change without a new LLM run
# --------------------------------------------------------------------------- #
def _by_source(raw: Path = RAW) -> dict[str, dict]:
    return {"web:" + a["url"]: a for a in articles(raw)[0]}


def raw_rows(out: Path = OUT, raw: Path = RAW) -> list[dict]:
    """Extracted triples as dicts (as in the brand cache), look facts of a review moved to its collection."""
    if not out.exists():
        return []
    meta = _by_source(raw)
    rows = []
    for line in out.read_text().splitlines():
        d = json.loads(line)
        if "done" in d:
            continue
        a = meta.get(d.get("source", ""))
        if d.get("subject_type") == "collection" and GENERIC_COLLECTION.match(d["subject"].strip()) \
                and not (a and a["kind"] == "show"):
            continue                                                    # "collection" with no name
        if a and a["kind"] == "show" and d["relation"] in REVIEW_DROP:
            continue
        if a and a["kind"] == "show":
            house, coll = canonical_entity(a["house"]), a["collection"]
            sk = canonical_entity(d["subject"])
            if d["relation"] in LOOK and (sk == house or d.get("subject_type") == "collection"):
                d = {**d, "subject": coll, "subject_type": "collection"}
            elif d.get("subject_type") == "collection" and (house in sk or GENERIC_COLLECTION.match(d["subject"])):
                d = {**d, "subject": coll}
        rows.append(d)
    return rows


def title_triples(raw: Path = RAW) -> list[Triple]:
    """Collection part_of house, read off the review's headline (no LLM)."""
    return [Triple(a["collection"], "part_of", a["house"], "collection", "brand", src)
            for src, a in _by_source(raw).items() if a["kind"] == "show"]


def headlines(raw: Path = RAW) -> dict[str, str]:
    return {src: f" {normalize_entity(a['title'])} " for src, a in _by_source(raw).items()}


def in_headline(t: Triple, heads: dict[str, str]) -> bool:
    """The headline names both sides ('Meryll Rogge takes Marni'): the article is about exactly this fact."""
    h = heads.get(t.source, "")
    return bool(h) and all(f" {normalize_entity(x)} " in h for x in (t.subject, t.object))


def review_houses(raw: Path = RAW) -> dict[str, tuple[str, str]]:
    """Source of a runway review -> (the house it reviews, the review text)."""
    return {src: (canonical_entity(a["house"]), a["text"]) for src, a in _by_source(raw).items() if a["kind"] == "show"}


def house_fact_ok(t: Triple, heads: dict[str, str], reviews: dict[str, tuple[str, str]]) -> bool:
    """A house fact from a single article is kept when the headline names both sides, or when it is the creative
    director of the reviewed house and the review names him or her at least twice: a name dropped once is usually
    a comparison ("as Celine did with Hedi Slimane"), not the designer of the show."""
    if in_headline(t, heads):
        return True
    house, text = reviews.get(t.source, ("", ""))
    surname = t.object.split()[-1] if t.object.split() else ""
    return t.relation == "creative_director" and house == t.subject_key and len(surname) > 2 \
        and text.count(surname) >= 2


def eponymous_houses(raw: Path = RAW) -> set[str]:
    """Reviewed houses named after a person (Meryll Rogge, Simone Rocha): two words or more, like
    ``brands.eponymous_keys``, so the designer gets her own node next to the label."""
    return {k for k, _ in review_houses(raw).values() if len(k.split()) >= 2}


def stats() -> dict:
    arts, why = articles()
    kinds = Counter(a["kind"] for a in arts)
    n_chunks = sum(len(chunks(a["text"], most=4 if a["kind"] == "show" else 3)) for a in arts)
    rep = {"usable": len(arts), "kinds": dict(kinds), "skipped": dict(why), "chunks": n_chunks,
           "words": sum(a["words"] for a in arts), "sites": dict(Counter(a["site"] for a in arts).most_common()),
           "collections": sorted({a["collection"] for a in arts if a["collection"]})}
    print(json.dumps({k: v for k, v in rep.items() if k != "collections"}, indent=1, ensure_ascii=False))
    print(f"{len(rep['collections'])} collections, e.g.:", "; ".join(rep["collections"][:25]))
    if OUT.exists():
        lines = OUT.read_text().splitlines()
        print(f"extracted so far: {sum('done' in x for x in lines)} articles, "
              f"{sum('done' not in x for x in lines)} triples")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stats", "extract"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", default=None, help="ollama (default) or openai")
    ap.add_argument("--model", default=None)
    ap.add_argument("--kind", choices=["show", "news"], default="", help="extract: only reviews or only news")
    ap.add_argument("--redo", action="store_true", help="extract: forget what was extracted for --kind first")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.limit, a.backend, a.model, kind=a.kind, redo=a.redo)
    else:
        stats()


if __name__ == "__main__":
    main()
