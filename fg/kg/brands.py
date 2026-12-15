"""The curated brand list (data/kg/brands.yaml) and facts about each brand harvested from fashion websites.

    python -m fg.kg.brands harvest --tier street     # search + download articles (internet, no LLM), cached
    python -m fg.kg.brands wiki                      # add the Wikipedia article where the harvest missed it
    python -m fg.kg.brands extract --tier street     # LLM triples from the cached articles (Ollama), resumable
    python -m fg.kg.brands load                      # tiers + web triples into the KG, then ontology clean
    python -m fg.kg.brands check --n 100             # does the article support the triple? (LLM judge)
    python -m fg.kg.brands stats

Every brand gets ``has_tier`` (luxury / premium / street / archive / niche). Articles come from fashion media
(Vogue, BoF, WWD, Highsnobiety, Hypebeast, Dazed, END. Features, Mr Porter Journal, Grailed, ...), the brand's
own site (one page) and the Wikipedia article (via the API). Pages about the brand as a whole (history, guide,
profile) come first; news about single drops or collabs fill the rest, at most 6 of the 12 places. The extractor reads up to 6 windows
of a profile page and 2 windows of a news page, only those that name the brand. Collaborations come from the same articles
(one of the search queries asks for them) as ``collaborated_with``. Triples keep the page as source
(``web:<url>``), so they sit in their own named graph ``fgs:web`` in the RDF export. ``load`` also reads the
runway reviews and news extracted by ``fg.kg.articles`` (same cleaning, same source group).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

from fg.kg.schema import (BRANDS_FILE, Triple, _strip_suffixes, canonical_entity, is_plausible_entity,
                          normalize_entity)

DB = Path("data/kg/fashion_kg.sqlite")
CACHE = Path("data/kg/web_brands")
TIER_SOURCE = "list:brands"

FASHION_SITES = (
    "hypebeast.com", "highsnobiety.com", "vogue.com", "vogue.co.uk", "businessoffashion.com", "wwd.com",
    "gq.com", "gq-magazine.co.uk", "dazeddigital.com", "i-d.co", "i-d.vice.com", "complex.com", "anothermag.com",
    "032c.com", "ssense.com", "grailed.com", "fashionista.com", "esquire.com", "harpersbazaar.com",
    "interviewmagazine.com", "theguardian.com", "nytimes.com", "heddels.com", "fashionunited.com",
    "thefashionlaw.com", "wallpaper.com", "papermag.com", "highxtar.com", "sneakerfreaker.com", "en.wikipedia.org",
    "britannica.com", "fashionhistory.fitnyc.edu", "encyclopedia.com", "endclothing.com", "mrporter.com",
    "fashionbeans.com", "farfetch.com", "vmagazine.com", "lovemagazine.co.uk",
)
#: Searches about the brand itself first (history, founders, what it stands for), news last.
QUERIES = (
    '"{name}" brand history',
    '"{name}" history founder origins',
    '"{name}" everything you need to know',
    '"{name}" brand guide',
    '"{name}" about us story',
    '"{name}" designer interview',
    '"{name}" collaboration',
    '"{name}" site:hypebeast.com',
    '"{name}" site:highsnobiety.com',
)
#: A page about the brand as a whole (history, guide, profile) rather than one drop or one collab.
PROFILE = re.compile(r"histor|origin|story|guide|explain|everything.you.need|need.to.know|what.is|who.is|"
                     r"profile|founder|beginner|introduc|brand.spotlight|101|essential.guide|wiki|about", re.I)
#: News about one release.
NEWS = re.compile(r"\b(drop|drops|release|releases|restock|lookbook|capsule|where.to.buy|sale|price|"
                  r"first.look|official.images|preview|teaser|this.week|weekly|roundup)\b", re.I)


# --------------------------------------------------------------------------- #
# the brand list
# --------------------------------------------------------------------------- #
def read_brands(path: Path = BRANDS_FILE, tier: str | None = None) -> list[dict]:
    """[{name, tier, aliases}] from the YAML list, optionally one tier only."""
    import yaml
    out = []
    for b in yaml.safe_load(Path(path).read_text(encoding="utf-8")).get("brands", []):
        if tier and b["tier"] != tier:
            continue
        out.append({"name": b["name"], "tier": b["tier"], "aliases": list(b.get("aliases") or [])})
    return out


def tier_triples(brands: list[dict]) -> list[Triple]:
    return [Triple(b["name"], "has_tier", f"{b['tier']} tier", "brand", "tier", TIER_SOURCE) for b in brands]


def slug(name: str) -> str:
    return normalize_entity(name).replace(" ", "_") or "brand"


def mentions(text: str, b: dict) -> bool:
    """The brand (or one of its aliases of 3+ characters) occurs in the text as whole words."""
    t = f" {normalize_entity(text)} "
    return any(f" {k} " in t for k in {normalize_entity(n) for n in [b["name"], *b["aliases"]]} if len(k) >= 3)


def domain(url: str) -> str:
    d = urlparse(url).netloc.lower()
    return d[4:] if d.startswith("www.") else d


OWN_SITE_TAILS = {"", "newyork", "nyc", "ny", "official", "store", "shop", "clothing", "brand", "paris", "london",
                  "tokyo", "milano", "studio", "studios", "skateboards", "online", "usa", "uk", "eu", "global"}


def own_site(url: str, b: dict) -> bool:
    """The brand's own website (carhartt-wip.com, supremenewyork.com, stussy.com)."""
    core = re.sub(r"[^a-z0-9]", "", domain(url).rsplit(".", 1)[0].split(".")[-1])
    names = {re.sub(r"[^a-z0-9]", "", normalize_entity(n)) for n in [b["name"], *b["aliases"]]}
    return any(len(n) >= 4 and core.startswith(n) and core[len(n):] in OWN_SITE_TAILS for n in names)


def fashion_site(url: str, b: dict | None = None) -> str | None:
    d = domain(url)
    if b is not None and own_site(url, b):
        return "own site"
    return next((s for s in FASHION_SITES if d == s or d.endswith("." + s)), None)


def page_kind(url: str, title: str, site: str) -> str:
    """'profile' for a page about the brand as a whole, 'news' for one release / collab / show."""
    if site in ("en.wikipedia.org", "britannica.com", "fashionhistory.fitnyc.edu", "encyclopedia.com", "own site"):
        return "profile"
    text = f"{title} {urlparse(url).path}".replace("-", " ").replace("/", " ")
    return "profile" if PROFILE.search(text) and not NEWS.search(text) else "news"


# --------------------------------------------------------------------------- #
# harvest: search + download (internet, no LLM)
# --------------------------------------------------------------------------- #
def pick_results(results: list[dict], b: dict, max_pages: int = 12, max_news: int = 6,
                 per_site: int = 3) -> list[dict]:
    """Results from fashion sites (or the brand's own site) that name the brand. Pages about the brand as a whole
    (Wikipedia, history, guide, profile) come first; news about single drops or collabs fill at most max_news
    places. At most per_site pages per site, one Wikipedia page."""
    seen, cands = set(), []
    for r in results:
        url = r.get("url", "").split("#")[0].split("?")[0]
        site = fashion_site(url, b)
        if not site or url in seen:
            continue
        if site != "own site" and not mentions(f"{r.get('title', '')} {r.get('snippet', '')} "
                                               f"{url.replace('-', ' ').replace('_', ' ')}", b):
            continue
        if site == "en.wikipedia.org":   # Wikipedia comes from its API (wikipedia_page), not from search
            continue
        seen.add(url)
        cands.append({**r, "url": url, "site": site, "kind": page_kind(url, r.get("title", ""), site)})
    about = re.compile(r"about|history|story|heritage|brand", re.I)
    # profiles first; among own-site pages the about / history page; otherwise search order
    cands.sort(key=lambda r: (r["kind"] != "profile", r["site"] == "own site" and not about.search(r["url"])))
    per, out, news = Counter(), [], 0
    for r in cands:
        cap = 1 if r["site"] == "own site" else per_site   # one page of the brand's own site (shop pages are many)
        if per[r["site"]] >= cap or (r["kind"] == "news" and news >= max_news):
            continue
        per[r["site"]] += 1
        news += r["kind"] == "news"
        out.append(r)
        if len(out) >= max_pages:
            break
    return out


WIKI_FASHION = re.compile(r"fashion|clothing|apparel|streetwear|designer|couture|label|brand|skate", re.I)
UA = "FashionGraph/0.1 (student knowledge-graph project, LUH)"


def _wiki_api(session, params: dict, tries: int = 3) -> dict:
    """GET the MediaWiki API with a few retries (timeouts and refused connections happen)."""
    for i in range(tries):
        try:
            return session.get("https://en.wikipedia.org/w/api.php", timeout=20,
                               params={**params, "format": "json"}).json()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return {}


def wikipedia_page(b: dict) -> dict | None:
    """The brand's English Wikipedia article through the MediaWiki API (plain page downloads are refused without
    a proper User-Agent). Specific titles first ("Supreme (brand)"), then the name and the aliases; the lead must
    be about fashion, so "Noah" or "Needles" do not return the prophet or the plant."""
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = UA
    n = b["name"]
    names = [normalize_entity(x) for x in [n, *b["aliases"]]]
    found = []
    # Wikipedia's own search finds titles like "Undercover (fashion label)" or "Max Mara"
    hits = _wiki_api(s, {"action": "query", "list": "search", "srsearch": f'"{n}" fashion', "srlimit": 5})
    found = [h["title"] for h in hits.get("query", {}).get("search", [])
             if any(normalize_entity(h["title"]).startswith(x) for x in names if len(x) >= 3)]
    titles = list(dict.fromkeys([*found, f"{n} (brand)", f"{n} (clothing)", f"{n} (company)", n, *b["aliases"]]))
    for title in titles:
        got = _wiki_api(s, {"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                            "titles": title})
        page = next(iter(got.get("query", {}).get("pages", {}).values()), None)
        if not page:
            continue
        text = page.get("extract", "")
        if "missing" in page or len(text.split()) < 150 or "may refer to" in text[:600]:
            continue
        if WIKI_FASHION.search(text[:1000]):
            return {"url": "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"),
                    "site": "en.wikipedia.org", "kind": "profile", "title": page["title"], "text": text[:20000]}
    return None


def harvest_brand(b: dict, sleep: float = 2.0, max_pages: int = 12, max_news: int = 6) -> dict:
    from fg.tools.web_search import fetch_text, web_search
    results = []
    for q in QUERIES:
        results += web_search(q.format(name=b["name"]), k=10)
        time.sleep(sleep)
    pages = []
    wiki = wikipedia_page(b)
    if wiki:
        pages.append(wiki)
    for r in pick_results(results, b, max_pages=max_pages + 4, max_news=max_news):   # some pages fail to download
        text = fetch_text(r["url"], max_chars=15000)
        if len(text.split()) >= 150 and mentions(text, b):
            pages.append({"url": r["url"], "site": r["site"], "kind": r["kind"], "title": r.get("title", ""),
                          "text": text})
        if len(pages) >= max_pages:
            break
    return {**b, "n_results": len(results), "pages": pages}


def harvest(tier: str | None = None, limit: int = 0, force: bool = False, sleep: float = 2.0,
            max_pages: int = 12, max_news: int = 6, only: str = "") -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    brands = read_brands(tier=tier)[: limit or None]
    if only:   # --brand "Alexander McQueen,Trapstar": just these (with --force to download them again)
        want = {normalize_entity(x) for x in only.split(",")}
        brands = [b for b in brands if normalize_entity(b["name"]) in want]
    for i, b in enumerate(brands, 1):
        f = CACHE / f"{slug(b['name'])}.json"
        if f.exists() and not force:
            continue
        got = harvest_brand(b, sleep=sleep, max_pages=max_pages, max_news=max_news)
        if got["n_results"] == 0:   # the search engine is rate limiting: wait, keep nothing, a rerun retries it
            print(f"[{i}/{len(brands)}] {b['name']}: no search results, pausing 60 s")
            time.sleep(60)
            continue
        f.write_text(json.dumps(got, ensure_ascii=False, indent=1))
        kinds = Counter(p["kind"] for p in got["pages"])
        sites = Counter(p["site"] for p in got["pages"])
        print(f"[{i}/{len(brands)}] {b['name']}: {kinds['profile']} profile + {kinds['news']} news pages "
              f"{dict(sites)}", flush=True)


def add_wiki() -> None:
    """Add the Wikipedia article to cached brands that have none (no new web search)."""
    for f in sorted(CACHE.glob("*.json")):
        data = json.loads(f.read_text())
        if any(p["site"] == "en.wikipedia.org" for p in data["pages"]):
            continue
        wiki = wikipedia_page(data)
        print(f"{data['name']}: {wiki['url'] if wiki else 'no article found'}", flush=True)
        if wiki:
            data["pages"].insert(0, wiki)
            f.write_text(json.dumps(data, ensure_ascii=False, indent=1))


# --------------------------------------------------------------------------- #
# extract: LLM triples from the cached pages (resumable per page)
# --------------------------------------------------------------------------- #
def brand_chunks(text: str, b: dict, size: int = 300, max_chunks: int = 3) -> list[str]:
    """Word windows of the page that name the brand (the rest of a news page is usually about something else)."""
    words = text.split()
    wins = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    return [w for w in wins if mentions(w, b)][:max_chunks]


def extract(tier: str | None = None, limit: int = 0, backend: str | None = None, model: str | None = None,
            only: str = "") -> None:
    from fg.kg.extractor import extract_triples
    from fg.llm import get_llm
    llm = get_llm(backend, **({"model": model} if model else {}))
    files = sorted(CACHE.glob("*.json"))
    names = {slug(b["name"]) for b in read_brands(tier=tier)}
    if only:
        names &= {slug(x) for x in only.split(",")}
    files = [f for f in files if f.stem in names][: limit or None]
    for i, f in enumerate(files, 1):
        data = json.loads(f.read_text())
        out = f.with_suffix(".triples.jsonl")
        done = set()
        if out.exists():
            done = {json.loads(line).get("done") for line in out.read_text().splitlines() if '"done"' in line}
        n = 0
        with out.open("a") as fh:
            for p in data["pages"]:
                if p["url"] in done:
                    continue
                # a profile page is about the brand throughout; from news only the parts that name it
                for chunk in brand_chunks(p["text"], data, max_chunks=6 if p.get("kind") == "profile" else 2):
                    text = f"Article about the fashion brand {data['name']} ({p['site']}).\n{chunk}"
                    for t in extract_triples(text, llm, source="web:" + p["url"]):
                        fh.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")
                        n += 1
                fh.write(json.dumps({"done": p["url"]}) + "\n")
                fh.flush()
        print(f"[{i}/{len(files)}] {data['name']}: +{n} triples", flush=True)


#: Facts about the house itself. News pages get these wrong (a store city as based_in, a collab partner as
#: creative director), so they are kept only from a profile page (Wikipedia, history, guide, own site) or when
#: two pages state them.
CORE = {"founded_by", "based_in", "creative_director", "executive", "part_of", "successor_of", "worked_at"}
#: Computed by our own rules or from images; an LLM reading text does not produce them.
DERIVED = {"has_tier", "by_designer", "resembles", "worn_with"}
PEOPLE = {"founded_by", "creative_director", "executive", "successor_of"}
#: Short concept values; longer ones are sentences ("unconventional marketing tactics and celebrity endorsements").
SHORT = {"known_for", "influenced_by", "has_aesthetic", "uses_material", "uses_technique", "has_silhouette",
         "features", "has_colour", "has_texture", "has_property"}


#: Not a person: "son of Louis Vuitton", "Barbour family", "two friends", "[unspecified founders]".
NOT_A_PERSON = re.compile(r"^(son|daughter|wife|husband|brother|sister|father|mother|nephew|niece|grandson|"
                          r"granddaughter|heirs?) of\b|\b(family|descendants|friends|founders|team|brand|archive|"
                          r"company|sisters|brothers|siblings|children|sons|daughters)\b|^(two|three|four|several|a group|his|her|their|unspecified)\b|^\[", re.I)


def _strip(x: str) -> str:
    """'Yohji Yamamoto (former)' -> 'Yohji Yamamoto'."""
    return re.sub(r"\s*\([^)]*\)", "", x).strip(" ,;.'\"")


STREET = re.compile(r"\d|^(via|rue|avenue|av\.|boulevard|bd|calle|strasse|street|st\.|road|piazza|place|plaza)\b|"
                    r"\b(street|avenue|road|boulevard|strasse)$", re.I)


def _city(x: str) -> str:
    """'10 Avenue George V, Paris' -> 'Paris', 'Via Condotti, Rome' -> 'Rome', 'Brooklyn, NY' -> 'Brooklyn'."""
    parts = [q.strip() for q in x.split(",") if q.strip()]
    keep = [q for q in parts if not STREET.search(q)]
    return keep[0] if keep else (parts[-1] if parts else x)


def _people(x: str) -> list[str]:
    """'Gildas Loaëc and Masaya Kuroki' -> both; 'Zengiaro, Laura Braggion' -> both (a one-word part is completed
    or dropped later); 'Germaine and André Courrèges' stays one name: only its last part has a surname."""
    parts = [q.strip() for q in re.split(r"\s*(?:,|&|\band\b)\s*", x) if q.strip()]
    if len(parts) > 1 and len(parts[0].split()) == 1 and len(parts[-1].split()) >= 2 and " and " in x \
            and "," not in x:
        return [x]                       # 'Germaine and André Courrèges'
    return parts if len(parts) > 1 else [x]


def _page_kinds() -> dict[str, str]:
    kinds = {}
    for f in CACHE.glob("*.json"):
        for p in json.loads(f.read_text()).get("pages", []):
            kinds["web:" + p["url"]] = p.get("kind", "news")
            kinds["web:" + p["url"] + "#site"] = p.get("site", "")
    return kinds


def web_triples(report: dict | None = None) -> list[Triple]:
    """Extracted triples, cleaned: no derived relations, parentheses and addresses cut, lists of people split,
    first-name / surname-only people completed from a full name stated for the same house (else dropped),
    concept values of at most 4 words, and house-level facts only from a profile page or two pages."""
    from fg.kg import articles
    raw = []
    for f in sorted(CACHE.glob("*.triples.jsonl")):
        for line in f.read_text().splitlines():
            d = json.loads(line)
            if "done" not in d:
                raw.append(d)
    raw += articles.raw_rows()          # runway reviews and news from data/raw/trafilatura
    heads, reviews = articles.headlines(), articles.review_houses()
    why = Counter()
    rows = []
    for d in raw:
        rel, s, o = d["relation"], _strip(d["subject"]), _strip(d["object"])
        if rel in DERIVED:
            why["derived relation"] += 1
            continue
        if rel == "based_in":
            o = _city(o)
        if rel in SHORT and len(o.split()) > 4:
            why["long concept value"] += 1
            continue
        for oo in (_people(o) if rel in PEOPLE else [o]):
            if rel in PEOPLE and NOT_A_PERSON.search(oo):   # after the split: "Georges Vuitton, son of Louis Vuitton"
                why["not a person"] += 1
                continue
            rows.append(Triple(s, rel, oo, d.get("subject_type", ""), d.get("object_type", ""), d.get("source", "")))
    # one-word people -> the full name stated for the same house, if exactly one matches
    full: dict[str, set[str]] = {}
    for t in rows:
        if t.relation in PEOPLE and len(t.object.split()) >= 2:
            full.setdefault(t.subject_key, set()).add(t.object)
    named = []
    for t in rows:
        if t.relation in PEOPLE and len(t.object.split()) == 1:
            tok = normalize_entity(t.object)
            m = {n for n in full.get(t.subject_key, ()) if tok in normalize_entity(n).split()}
            if len(m) != 1:
                why["one-word person, no full name"] += 1
                continue
            t = Triple(t.subject, t.relation, m.pop(), t.subject_type, t.object_type, t.source)
        named.append(t)
    # house-level facts: from a profile page, or stated on two pages
    kinds = _page_kinds()
    pages: dict[tuple, set[str]] = {}
    for t in named:
        pages.setdefault((t.subject_key, t.relation, t.object_key), set()).add(t.source)
    out = []
    for t in named:
        srcs = pages[(t.subject_key, t.relation, t.object_key)]
        if t.relation in CORE and len(srcs) < 2 and kinds.get(t.source) != "profile" \
                and not articles.house_fact_ok(t, heads, reviews):
            why["house fact from one news page"] += 1
            continue
        # pages, Wikipedia included, list stores and studios too: a city counts from the brand's own site or
        # when two pages give it
        if t.relation == "based_in" and len(srcs) < 2 and kinds.get(t.source + "#site") != "own site":
            why["city from one page"] += 1
            continue
        if not t.is_valid():
            why["invalid"] += 1
            continue
        out.append(t)
    if report is not None:
        report.update(raw=len(raw), kept=len(out), dropped=dict(why.most_common()))
    return out


# --------------------------------------------------------------------------- #
# load into the KG
# --------------------------------------------------------------------------- #
def eponymous_keys(brands: list[dict]) -> set[str]:
    """Brand keys that are also a person's name (Rick Owens, Raf Simons): two words or more."""
    return {k for k in (_strip_suffixes(normalize_entity(b["name"])) for b in brands) if len(k.split()) >= 2}


def split_person(t: Triple, epo: set[str], houses: set[str]) -> tuple:
    """Row for the store. A designer named like a listed house gets the key '<name>_designer' (as in repair);
    a one-word "designer" named like a listed house (Loewe, Marni) is the house."""
    sk, st, ok, ot = canonical_entity(t.subject), t.subject_type, canonical_entity(t.object), t.object_type
    if st in ("designer", "person") and sk in epo:
        sk += "_designer"
    elif st == "designer" and sk in houses:
        st = "brand"
    if ot in ("designer", "person") and ok in epo:
        ok += "_designer"
    elif ot == "designer" and ok in houses:
        ot = "brand"
    return sk, t.subject, st, t.relation, ok, t.object, ot, t.source


def load(db: Path = DB) -> dict:
    """Replace the brand-list and web rows in the KG, then conform everything to the ontology."""
    from fg.kg.ontology import clean
    backup = db.with_name(db.stem + ".before_brands.sqlite")
    if not backup.exists():
        shutil.copy(db, backup)
    brands = read_brands()
    from fg.kg.articles import eponymous_houses
    epo = eponymous_keys(brands) | eponymous_houses()
    houses = {canonical_entity(b["name"]) for b in brands} - epo
    con = sqlite3.connect(db)
    con.execute("DELETE FROM triples WHERE source = ? OR source LIKE 'web:%'", (TIER_SOURCE,))
    for k in epo:   # stored designer rows of an eponymous house move to the person key
        con.execute("UPDATE OR IGNORE triples SET subject_key = subject_key || '_designer' "
                    "WHERE subject_key = ? AND subject_type = 'designer'", (k,))
        con.execute("UPDATE OR IGNORE triples SET object_key = object_key || '_designer' "
                    "WHERE object_key = ? AND object_type = 'designer'", (k,))
    for k in houses:  # a one-word listed house stored as a designer is the house
        con.execute("UPDATE triples SET subject_type = 'brand' WHERE subject_key = ? AND subject_type = 'designer'", (k,))
        con.execute("UPDATE triples SET object_type = 'brand' WHERE object_key = ? AND object_type = 'designer'", (k,))
    rep: dict = {}
    from fg.kg.articles import title_triples
    tiers, web = tier_triples(brands), web_triples(rep) + title_triples()
    print("web triples:", rep)
    before = con.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
    con.executemany("INSERT OR IGNORE INTO triples (subject_key, subject, subject_type, relation, object_key, object, "
                    "object_type, source) VALUES (?,?,?,?,?,?,?,?)", [split_person(t, epo, houses) for t in tiers + web])
    con.commit()
    added = con.execute("SELECT COUNT(*) FROM triples").fetchone()[0] - before
    con.close()
    print(f"{len(tiers)} tier triples, {len(web)} web triples read; {added} new rows; backup {backup}")
    clean(db)
    return stats(db)


# --------------------------------------------------------------------------- #
# check + stats
# --------------------------------------------------------------------------- #
JUDGE = ("Text:\n{text}\n\nStatement: {s} {r} {o}.\n"
         "Does the text support this statement (stated or clearly implied)? Answer with one word: yes or no.")
SAY = {"known_for": "is known for", "uses_material": "uses", "collaborated_with": "collaborated with",
       "founded_by": "was founded by", "based_in": "is based in", "creative_director": "has or had as creative director",
       "influenced_by": "was influenced by", "features": "features", "worked_at": "worked at",
       "executive": "has or had as an executive", "part_of": "is part of or owned by", "successor_of": "succeeded",
       "has_silhouette": "has the silhouette", "has_texture": "has the texture", "has_colour": "uses the colour",
       "has_aesthetic": "has the aesthetic", "uses_technique": "uses the technique", "has_property": "is",
       "suits_season": "suits", "from_era": "is from", "goes_with": "goes with"}


def _window(text: str, s: str, o: str, size: int = 1200) -> str:
    """The passage around the object (rarer than the subject), plus the one around the subject if elsewhere."""
    low = text.lower()
    parts = []
    for name in (o, s):
        i = low.find(name.lower())
        if i >= 0 and not any(a <= i < b for a, b in parts):
            parts.append((max(0, i - size // 2), i + size // 2))
    if not parts:
        parts = [(0, size)]
    return "\n...\n".join(text[a:b] for a, b in sorted(parts))


def check(n: int = 100, backend: str | None = None, model: str | None = None, seed: int = 0, db: Path = DB,
          out: Path = Path("experiments/out/kg_web_check.csv")) -> float:
    """LLM judge on a random sample of the web triples that are in the KG (after cleaning and the ontology):
    does the source page support it? Writes a CSV that can also be filled in by hand (column 'human')."""
    import csv
    import random
    from fg.llm import get_llm
    from fg.llm.base import Message
    llm = get_llm(backend, **({"model": model} if model else {}))
    pages = {}
    for f in CACHE.glob("*.json"):
        for p in json.loads(f.read_text())["pages"]:
            pages["web:" + p["url"]] = p["text"]
    from fg.kg.articles import articles
    pages.update({"web:" + a["url"]: a["text"] for a in articles()[0]})
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    trip = [r for r in con.execute("SELECT subject, relation, object, source FROM triples WHERE source LIKE 'web:%' "
                                   "ORDER BY subject_key, relation, object_key").fetchall() if r[3] in pages]
    con.close()
    random.Random(seed).shuffle(trip)
    rows, yes = [], 0
    for s, r, o, src in trip[:n]:
        prompt = JUDGE.format(text=_window(pages[src], s, o), s=s, r=SAY.get(r, r.replace("_", " ")), o=o)
        ans = llm.chat([Message("user", prompt)], temperature=0.0, max_tokens=5).strip().lower()
        ok = ans.startswith("yes")
        yes += ok
        rows.append({"subject": s, "relation": r, "object": o, "url": src[4:], "judge": "yes" if ok else "no",
                     "human": ""})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["subject", "relation", "object", "url", "judge", "human"])
        w.writeheader()
        w.writerows(rows)
    rate = yes / max(len(rows), 1)
    print(f"judge says supported: {yes}/{len(rows)} = {rate:.2f}; sample in {out}")
    return rate


def stats(db: Path = DB) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    brands = read_brands()
    per_tier: dict[str, list[int]] = {}
    for b in brands:
        k = canonical_entity(b["name"])
        n = con.execute("SELECT COUNT(*) FROM triples WHERE (subject_key=? OR object_key=?) AND relation!='has_tier'",
                        (k, k)).fetchone()[0]
        per_tier.setdefault(b["tier"], []).append(n)
    web = con.execute("SELECT relation, COUNT(*) FROM triples WHERE source LIKE 'web:%' GROUP BY 1 "
                      "ORDER BY 2 DESC").fetchall()
    con.close()
    rep = {"web_triples": sum(c for _, c in web), "web_by_relation": dict(web),
           "tiers": {t: {"brands": len(v), "with_facts": sum(x > 0 for x in v), "median_triples": sorted(v)[len(v) // 2]}
                     for t, v in per_tier.items()}}
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["harvest", "wiki", "extract", "load", "check", "stats"])
    ap.add_argument("--tier", choices=["luxury", "premium", "street", "archive", "niche"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="harvest: download again even if cached")
    ap.add_argument("--sleep", type=float, default=2.0, help="harvest: pause between searches (s)")
    ap.add_argument("--brand", default="", help="harvest / extract: only these brands, comma-separated")
    ap.add_argument("--max-pages", type=int, default=12, help="harvest: pages per brand (Wikipedia comes extra)")
    ap.add_argument("--max-news", type=int, default=6, help="harvest: of those, news about drops / collabs")
    ap.add_argument("--backend", default=None, help="ollama (default) or openai")
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=100, help="check: sample size")
    ap.add_argument("--db", default=str(DB))
    a = ap.parse_args()
    if a.cmd == "harvest":
        harvest(a.tier, a.limit, a.force, a.sleep, a.max_pages, a.max_news, a.brand)
    elif a.cmd == "wiki":
        add_wiki()
    elif a.cmd == "extract":
        extract(a.tier, a.limit, a.backend, a.model, a.brand)
    elif a.cmd == "load":
        load(Path(a.db))
    elif a.cmd == "check":
        check(a.n, a.backend, a.model, db=Path(a.db))
    else:
        stats(Path(a.db))


if __name__ == "__main__":
    main()
