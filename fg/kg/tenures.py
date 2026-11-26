"""Tenures: who led or worked at which house, with dates — the time layer of the KG.

A tenure is (house, person, role, line, start, end, source). Two sources:

* ``data/kg/tenures_curated.csv`` — creative directors of the 15 runway houses plus Givenchy, Celine, Chloe and
  Jil Sander, written from the houses' public histories. ``from``/``to`` are a season ("Fall 1995", "Resort
  2020": the first and last collection) or a year; an empty ``to`` means ongoing. Boundary seasons we were not
  sure of are left out, so a collection there gets no designer rather than a wrong one.
* ``data/kg/tenures_wikidata.csv`` — written by ``python -m fg.kg.tenures fetch`` (needs internet: run it on the
  laptop). For every house with at least 3 triples (plus the curated houses), resolved to a QID whose Wikidata
  description is about fashion (cached in ``data/kg/wikidata_qids.json``): people with P108 *employer* = house
  (qualifiers P580 start, P582 end, P2868/P794 role) and P169 *chief executive officer*. Requests back off and
  retry on 429/5xx; a batch that times out is retried one house at a time.

``data/kg/executives_curated.csv`` lists executives and owners that text extraction had stored as creative
directors or founders (Domenico De Sole at Gucci, Cédric Charbit at Saint Laurent, …).

    python -m fg.kg.tenures show             # the merged tenure table
    python -m fg.kg.tenures fetch            # Wikidata -> data/kg/tenures_wikidata.csv (internet)
"""
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from fg.kg.schema import canonical_entity, normalize_entity

CURATED = Path("data/kg/tenures_curated.csv")
WIKIDATA = Path("data/kg/tenures_wikidata.csv")
EXECUTIVES = Path("data/kg/executives_curated.csv")
COLS = ["house", "line", "person", "role", "from", "to", "note"]

#: Slack around a tenure's first and last show (pre-collections, couture shown after the ready-to-wear).
SLACK = timedelta(days=45)


@dataclass(frozen=True)
class Tenure:
    house: str          # display name
    person: str         # display name
    role: str           # creative_director | executive | worked_at
    line: str           # women | men
    start: date
    end: date | None    # None = ongoing
    source: str
    note: str = ""

    def covers(self, d: date) -> bool:
        return self.start - SLACK <= d <= (self.end or date(2100, 1, 1)) + SLACK


def show_date(season: str, year: int, kind: str = "ready-to-wear") -> date:
    """Approximate date a collection is shown. Spring ready-to-wear is shown the previous September,
    Fall in February; couture in January (Spring) and July (Fall); Resort the previous May; Pre-Fall the
    previous December."""
    if kind == "resort":
        return date(year - 1, 5, 20)
    if kind == "pre-fall":
        return date(year - 1, 12, 10)
    if kind == "couture":
        return date(year, 1, 20) if season == "spring" else date(year, 7, 5)
    return date(year - 1, 9, 25) if season == "spring" else date(year, 2, 25)


def parse_show(text: str) -> tuple[str, int, str] | None:
    """('fall', 1995, 'ready-to-wear') from 'Fall 1995', 'dior pre fall 2009', 'Spring 2010 Couture', ….
    None for menswear or when no year is found."""
    t = normalize_entity(text)
    m = re.search(r"\b(19|20)\d\d\b", t)
    if not m or "menswear" in t:
        return None
    kind = ("couture" if "couture" in t else "resort" if "resort" in t or "cruise" in t else
            "pre-fall" if "pre fall" in t else "ready-to-wear")
    season = "spring" if "spring" in t else "fall" if "fall" in t else ""
    return season, int(m.group()), kind


def parse_bound(text: str, is_end: bool) -> date | None:
    """A season ('Fall 1995' -> its show date) or a bare year (Jan 1 / Dec 31)."""
    text = (text or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}", text):
        return date(int(text), 12, 31) if is_end else date(int(text), 1, 1)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    p = parse_show(text)
    if p is None:
        raise ValueError(f"cannot read tenure bound {text!r}")
    return show_date(p[0], p[1], p[2])


def read_csv(path: Path, source: str) -> list[Tenure]:
    if not path.exists():
        return []
    out = []
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        start = parse_bound(r["from"], False)
        if start is None:
            continue
        out.append(Tenure(r["house"].strip(), r["person"].strip(), r.get("role") or "creative_director",
                          r.get("line") or "women", start, parse_bound(r["to"], True), source,
                          (r.get("note") or "").strip()))
    return out


def load(curated: Path = CURATED, wikidata: Path = WIKIDATA) -> list[Tenure]:
    """Curated first; a Wikidata tenure is kept only if no curated one has the same house, person and role."""
    cur = read_csv(curated, "curated")
    seen = {(canonical_entity(t.house), normalize_entity(t.person), t.role) for t in cur}
    wd = [t for t in read_csv(wikidata, "wikidata")
          if (canonical_entity(t.house), normalize_entity(t.person), t.role) not in seen]
    return cur + wd


def executives(path: Path = EXECUTIVES) -> list[dict]:
    return list(csv.DictReader(open(path, newline="", encoding="utf-8"))) if path.exists() else []


# ------------------------------------------------------------------ Wikidata (run on the laptop)
_CD = re.compile(r"creative director|artistic director|head designer|chief designer|design director")
_EXEC = re.compile(r"chief executive|\bceo\b|president|chairman|chairwoman|managing director")


def role_of(label: str) -> str:
    """creative_director | executive | worked_at from a Wikidata role label (empty -> worked_at)."""
    lab = (label or "").lower()
    return "creative_director" if _CD.search(lab) else "executive" if _EXEC.search(lab) else "worked_at"


def wikidata_rows(bindings: list[dict], qid_to_house: dict[str, str]) -> list[dict]:
    """CSV rows from SPARQL JSON bindings (variables house, personLabel, roleLabel, start, end, kind)."""
    rows, seen = [], set()
    for b in bindings:
        house = qid_to_house.get(b.get("house", {}).get("value", "").rsplit("/", 1)[-1])
        person = b.get("personLabel", {}).get("value", "")
        if not house or not person or re.fullmatch(r"Q\d+", person):
            continue
        role = "executive" if b.get("kind", {}).get("value") == "ceo" else role_of(b.get("roleLabel", {}).get("value", ""))
        start = b.get("start", {}).get("value", "")[:10]
        end = b.get("end", {}).get("value", "")[:10]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start):
            continue  # a tenure without a start date cannot be placed in time
        key = (house, person, role, start)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(house=house, line="women", person=person, role=role, **{"from": start, "to": end}, note="wikidata"))
    return rows


QUERY = """
SELECT ?house ?personLabel ?roleLabel ?start ?end ?kind WHERE {
  VALUES ?house { %s }
  { ?person p:P108 ?st . ?st ps:P108 ?house . BIND("employer" AS ?kind)
    OPTIONAL { ?st pq:P2868 ?role } OPTIONAL { ?st pq:P794 ?role }
    OPTIONAL { ?st pq:P580 ?start } OPTIONAL { ?st pq:P582 ?end } }
  UNION
  { ?house p:P169 ?st . ?st ps:P169 ?person . BIND("ceo" AS ?kind)
    OPTIONAL { ?st pq:P580 ?start } OPTIONAL { ?st pq:P582 ?end } }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""


QID_CACHE = Path("data/kg/wikidata_qids.json")
#: A search hit counts only if its Wikidata description says it is a fashion business.
_FASHION = re.compile(r"fashion|clothing|apparel|couture|luxury|designer|brand|label|footwear|shoe|handbag|"
                      r"leather|jewel|watch|perfume|cosmetic|textile|retail|maison|house", re.I)


def _get(session, url: str, tries: int = 5, **kw):
    """GET (or POST with data=...) with backoff on 429 / 5xx, which Wikidata returns under load."""
    import time
    wait = 2.0
    for i in range(tries):
        r = session.post(url, **kw) if "data" in kw else session.get(url, **kw)
        if r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
            return r
        retry = r.headers.get("Retry-After", "")
        time.sleep(float(retry) if retry.isdigit() else wait)
        wait *= 2
    r.raise_for_status()
    return r


def resolve_qids(names: list[str], session, cache: Path = QID_CACHE, pause: float = 0.1) -> dict[str, str]:
    """Name -> QID via wbsearchentities: the first of 7 hits whose description is about fashion.
    Results (including misses, as "") are cached, so a rerun only asks for new names."""
    import json
    import time
    done = json.loads(cache.read_text()) if cache.exists() else {}
    for i, n in enumerate(x for x in names if x not in done):
        r = _get(session, "https://www.wikidata.org/w/api.php", params={
            "action": "wbsearchentities", "search": n, "language": "en", "format": "json", "limit": 7,
            "type": "item"}, timeout=30)
        hits = r.json().get("search", [])
        done[n] = next((h["id"] for h in hits if _FASHION.search(h.get("description", ""))), "")
        time.sleep(pause)
        if i % 25 == 24:
            cache.write_text(json.dumps(done, indent=0, ensure_ascii=False))
    cache.write_text(json.dumps(done, indent=0, ensure_ascii=False))
    return {n: q for n, q in done.items() if q and n in names}


def houses_to_fetch(db: Path, min_triples: int = 3) -> list[str]:
    """Display names of houses with at least ``min_triples`` triples (skips one-off street labels), plus every
    house in the curated tenure table."""
    import sqlite3
    from collections import Counter
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    n, disp = Counter(), {}
    for k, name, t in con.execute("SELECT subject_key, subject, subject_type FROM triples UNION ALL "
                                  "SELECT object_key, object, object_type FROM triples"):
        if t == "brand":
            n[k] += 1
            disp.setdefault(k, Counter())[name] += 1
    con.close()
    names = {disp[k].most_common(1)[0][0] for k, c in n.items() if c >= min_triples}
    names |= {t.house for t in read_csv(CURATED, "curated")}
    return sorted(names)


def fetch(db: Path = Path("data/kg/fashion_kg.sqlite"), out: Path = WIKIDATA, batch: int = 8) -> int:
    import time

    import requests
    s = requests.Session()
    s.headers["User-Agent"] = "FashionGraph/0.1 (student knowledge-graph project, LUH)"
    houses = houses_to_fetch(db)
    qids = resolve_qids(houses, s)
    print(f"{len(qids)} of {len(houses)} houses resolved to QIDs (cache {QID_CACHE})")
    q2h = {q: h for h, q in qids.items()}
    items, rows, failed = list(q2h), [], []

    def run(chunk):
        values = " ".join(f"wd:{q}" for q in chunk)
        r = _get(s, "https://query.wikidata.org/sparql", data={"query": QUERY % values},
                 headers={"Accept": "application/sparql-results+json"}, timeout=120)
        return wikidata_rows(r.json()["results"]["bindings"], q2h)

    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        try:
            rows += run(chunk)
        except Exception:  # noqa: BLE001  a heavy batch (a big employer) times out: try one house at a time
            for q in chunk:
                try:
                    rows += run([q])
                except Exception as exc:  # noqa: BLE001
                    failed.append(q2h[q])
                    print(f"  skipped {q2h[q]} ({q}): {exc}")
        time.sleep(1)
        print(f"  {min(i + batch, len(items))}/{len(items)} houses, {len(rows)} tenures")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} tenures -> {out}; {len(failed)} houses failed: {failed[:10]}")
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["show", "fetch"])
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch()
    else:
        for t in load():
            print(f"{t.house:20} {t.line:5} {t.role:17} {t.person:25} {t.start} .. {t.end or 'now'}  [{t.source}]")
