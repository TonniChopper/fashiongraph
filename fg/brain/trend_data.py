"""What the data says about a trend, so that a trend card does not rest on the language model alone.

The runway layer of the knowledge graph (``fg.kg.temporal``) scores every Vogue Runway show of fifteen
houses, from the 1990s to 2024, on a visual vocabulary of ~190 concepts (oversized, streetwear, leather, ...). For a
trend topic the matching concept's yearly mean across all houses is a real curve: whether the runway
has been moving towards it, and which houses carry it most lately. It ends with the archive, so it is the long
view; what happens this season comes from the web search.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

#: Words that say nothing about which concept is meant.
_STOP = {"trend", "trends", "trending", "today", "now", "current", "currently", "latest", "new", "this", "year",
         "season", "fashion", "style", "styles", "look", "looks", "the", "and", "for", "in", "of", "a", "is", "are",
         "still", "rising", "2024", "2025", "2026", "2027", "ss26", "fw26", "aw26", "how", "what", "whats"}
#: Everyday words for concepts of the vocabulary.
_ALIASES = {"street": "streetwear", "street wear": "streetwear", "quietluxury": "quiet luxury", "old money": "quiet luxury",
            "baggy": "oversized", "loose": "oversized", "sporty": "athleisure", "sportswear": "athleisure",
            "gorpcore": "utilitarian", "utility": "utilitarian", "cargo": "cargo pants", "goth": "gothic",
            "boho": "bohemian", "minimal": "minimalism", "minimalist": "minimalism", "maximalist": "maximalism",
            "y2k": "y2k", "leopard": "leopard print", "logo": "logomania", "sheer": "sheer", "denim": "denim",
            "tailoring": "tailored", "suit": "two-piece suit", "trench": "trench coat", "puffer": "puffer jacket"}


@lru_cache(maxsize=1)
def _runway(path: str = "data/kg/concept_trends.npz"):
    if not Path(path).exists():
        return None
    try:
        from fg.kg.temporal import house_name, load
        Z, terms, types, shows = load(Path(path))
    except Exception as exc:  # noqa: BLE001
        logger.info("runway trends unavailable (%s)", exc)
        return None
    years = np.array([s["year"] for s in shows])
    houses = np.array([house_name(s["house"]) for s in shows])
    return Z, terms, types, years, houses


def match(topic: str, terms: list[str]) -> str | None:
    """The vocabulary concept a topic is about, by words (no model needed): longest match wins."""
    t = " " + re.sub(r"[^a-z0-9 -]+", " ", topic.lower()) + " "
    for alias, concept in sorted(_ALIASES.items(), key=lambda x: -len(x[0])):
        if f" {alias} " in t and concept in terms:
            return concept
    hits = [c for c in terms if f" {c} " in t]
    if hits:
        return max(hits, key=len)
    words = [w for w in t.split() if w not in _STOP and len(w) > 3]
    for w in words:                                    # "hoodies" -> "hoodie"
        for c in terms:
            if c.startswith(w.rstrip("s")) or w.startswith(c):
                return c
    return None


def runway_curve(topic: str) -> dict | None:
    """The runway's yearly curve for the concept a topic names, or ``None`` if none matches.

    Returns ``{"concept", "years", "values", "change", "direction", "lately": [houses], "span"}``:
    ``values`` are the yearly means over all shows (in each show's spread, so 0 is an average show),
    ``change`` the mean of the last five years minus the five before."""
    data = _runway()
    if data is None:
        return None
    Z, terms, types, years, houses = data
    concept = match(topic, terms)
    if concept is None:
        return None
    j = terms.index(concept)
    ys = sorted({int(y) for y in years if y > 0})
    vals = [float(Z[years == y, j].mean()) for y in ys]
    if len(ys) < 10:
        return None
    recent, before = np.mean(vals[-5:]), np.mean(vals[-10:-5])
    change = float(recent - before)
    late = years >= ys[-1] - 2
    by_house = {h: float(Z[late & (houses == h), j].mean()) for h in set(houses[late])}
    lately = [h for h, v in sorted(by_house.items(), key=lambda x: -x[1])[:3] if v > 0]
    direction = "rising" if change > 0.15 else "falling" if change < -0.15 else "steady"
    return dict(concept=concept, kind=types[j], years=ys, values=[round(v, 3) for v in vals], change=round(change, 3),
                direction=direction, lately=lately, span=f"{ys[0]}–{ys[-1]}")


def as_text(curve: dict) -> str:
    """The curve in one sentence for the language model."""
    return (f"Runway data ({curve['span']}, 15 houses): '{curve['concept']}' is {curve['direction']} on the runway "
            f"(last five years vs the five before: {curve['change']:+.2f} sd)"
            + (f"; carried most lately by {', '.join(curve['lately'])}" if curve["lately"] else "") + ".")
