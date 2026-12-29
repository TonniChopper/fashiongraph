"""The page of a fashion house: checked facts, who designed it when, and what its runway looked like.

The graph also holds statements read out of articles by a language model, and some are wrong (it once
read Prada as part of LVMH). So facts about founders, owners, cities and directors are shown only from
Wikidata, DBpedia and the curated tables; words about style come from measurements on runway photos.
"""
from __future__ import annotations

import re
import sqlite3
from collections import Counter
from typing import Any

from fg.kg.schema import canonical_entity

#: Sources whose statements were checked by people, or measured on images.
CHECKED = re.compile(r"^(?:wikidata|dbpedia|curated|list:|vision:|visual:|rule:|fabric_ontology)")
#: Relations with one right answer: a claim from a text is not enough.
HARD = {"founded_by", "part_of", "based_in", "creative_director", "executive", "successor_of", "worked_at", "from_era"}
_COUNTRY = {"italy", "france", "united kingdom", "united states of america", "united states", "japan", "germany",
            "spain", "belgium", "sweden"}


def is_checked(source: str | None) -> bool:
    return bool(CHECKED.match(source or ""))


def split_facts(facts: list[dict]) -> tuple[list[dict], list[dict]]:
    """``(shown as facts, read in articles)``. Facts without a recorded source count as shown."""
    good = [f for f in facts if f.get("source") is None or is_checked(f["source"])
            or f["relation"] not in HARD]
    good.sort(key=lambda f: not is_checked(f.get("source")))
    return good, [f for f in facts if f not in good]


def _rows(kg: Any, sql: str, args: tuple) -> list:
    try:
        return [tuple(r) for r in kg.conn.execute(sql, args).fetchall()]
    except sqlite3.Error:                    # optional tables: absent in a freshly built graph
        return []


def house_keys(kg: Any) -> set[str]:
    """Houses with at least one checked fact worth a page."""
    return {r[0] for r in _rows(kg, "SELECT DISTINCT subject_key FROM triples WHERE subject_type = 'brand' AND "
                                    "relation IN ('founded_by', 'based_in', 'part_of', 'has_tier') AND "
                                    "(source LIKE 'wikidata%' OR source LIKE 'curated%' OR source LIKE 'list:%')", ())}


def signed_houses(kg: Any) -> set[str]:
    """Houses whose signature was measured on runway photos."""
    return {canonical_entity(r[0]) for r in _rows(kg, "SELECT DISTINCT house FROM house_signature", ())}


def house_page(kg: Any, name: str) -> dict | None:
    """Everything checked about a house, ready to draw; ``None`` if the graph does not know it."""
    key = canonical_entity(name)
    rows = _rows(kg, "SELECT relation, object, object_key, source, subject FROM triples WHERE subject_key = ?", (key,))
    good = [r for r in rows if is_checked(r[3])]
    if not good:
        return None
    label = Counter(r[4] for r in rows).most_common(1)[0][0]

    def of(relation: str) -> list[str]:
        found = sorted((r for r in good if r[0] == relation), key=lambda r: not r[3].startswith(("curated", "wikidata")))
        return list(dict.fromkeys(r[1] for r in found))
    own = set(key.split())
    founders = [r for r in good if r[0] == "founded_by" and r[3] != "dbpedia"] or [r for r in good if r[0] == "founded_by"]
    founders.sort(key=lambda r: not own & set(r[2].split("_")[0].split()))
    cities = [c for c in of("based_in") if c.lower() not in _COUNTRY] or of("based_in")
    directors = [dict(name=p, start=int(s[:4]), end=int(e[:4]) if e else None) for p, s, e in _rows(
        kg, "SELECT person, min(start), CASE WHEN count(*) = count(end) THEN max(end) END FROM tenures WHERE "
            "house_key = ? AND role = 'creative_director' AND source = 'curated' AND line = 'women' AND start != '' "
            "GROUP BY person_key ORDER BY min(start)", (key,)) if s]
    words: dict[str, list[str]] = {}
    for period, concept in _rows(kg, "SELECT period, concept FROM house_signature WHERE house = ? COLLATE NOCASE "
                                     "ORDER BY effect DESC", (label,)):
        words.setdefault(period, []).append(concept)
    return dict(key=key, name=label, city=cities[0] if cities else "", group=(of("part_of") or [""])[0],
                founders=[r[1] for r in founders][:2], directors=directors, signature=words.pop("all", [])[:6],
                decades=[dict(period=p, words=w[:4]) for p, w in sorted(words.items())],
                like=of("resembles")[:3], unchecked=len(rows) - len(good))


def page_text(page: dict) -> str:
    """The same in sentences, for the language model and for chat."""
    now = [d["name"] for d in page["directors"] if d["end"] is None]
    parts = [f"{page['name']} is based in {page['city']}." if page["city"] else "",
             f"Founded by {' and '.join(page['founders'])}." if page["founders"] else "",
             f"Part of {page['group']}." if page["group"] else "",
             f"Designed now by {' and '.join(now)}." if now else "",
             f"On its runways it shows more {', '.join(page['signature'][:4])} than other houses." if page["signature"] else ""]
    return " ".join(p for p in parts if p)
