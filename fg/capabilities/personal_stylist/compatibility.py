"""Personal Stylist — Outfit Compatibility ("what goes with this").

Runtime side of the Polyvore compatibility knowledge built by
``scripts/build_goes_with.py``. Two questions it answers:

  * **Complete the look** — given the garment categories you already have,
    which categories most naturally complete the outfit (by learned *lift*).
  * **Score an outfit** — how coherent is a set of categories, with the
    weakest pairings surfaced as the reason.

The signal is category-level and interpretable (Polyvore lift / conditional
probability), and it is mirrored into the KG as ``goes_with`` edges, so the
stylist can both *retrieve* compatible categories and *explain* why. Loads
lazily and degrades gracefully: no table → empty, well-typed results.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from fg.capabilities.base import Capability, CapabilityResult

logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_TABLE = "data/kg/compatibility.json"


@dataclass
class Suggestion:
    """One complementary category with its evidence."""

    category: str
    score: float          # aggregated lift across the items you have
    support: int          # outfits backing the strongest contributing pair
    because: list[str] = field(default_factory=list)  # which of your items drove it


class CompatibilityEngine:
    """Queries the learned category-compatibility table.

    Args:
        table: Parsed compatibility table (``{"complements": {...}, ...}``).
            Use :meth:`load` to read it from disk.
    """

    def __init__(self, table: dict | None = None) -> None:
        self.table: dict = table or {}
        comps = self.table.get("complements", {})
        # case-insensitive lookup: lowercased category -> canonical key
        self._index: dict[str, str] = {k.lower(): k for k in comps}

    @classmethod
    def load(cls, path: str = DEFAULT_TABLE) -> "CompatibilityEngine":
        """Loads the table from ``path``; returns an empty engine if absent."""
        if not os.path.exists(path):
            logger.warning("compatibility table not found at %s — run build_goes_with.py", path)
            return cls({})
        with open(path) as fh:
            return cls(json.load(fh))

    @property
    def ready(self) -> bool:
        """True if a non-empty table is loaded."""
        return bool(self.table.get("complements"))

    def _canon(self, category: str) -> str | None:
        return self._index.get(category.strip().lower())

    #: Everyday words → Polyvore category names, for free-text resolution.
    _ALIASES = {
        "jeans": "Jeans", "denim": "Jeans", "boyfriend jeans": "Boyfriend Jeans",
        "booties": "Ankle Booties", "ankle boots": "Ankle Booties",
        "boots": "Ankle Booties", "over the knee boots": "Over-The-Knee Boots",
        "heels": "Pumps", "pumps": "Pumps", "sandals": "Sandals",
        "sneakers": "Athletic Shoes", "trainers": "Athletic Shoes",
        "flats": "Flats", "loafers": "Loafers",
        "dress": "Day Dresses", "day dress": "Day Dresses",
        "cocktail dress": "Cocktail Dresses", "gown": "Gowns", "evening gown": "Gowns",
        "jacket": "Jackets", "blazer": "Blazers", "coat": "Coats",
        "sweater": "Sweaters", "jumper": "Sweaters", "knit": "Sweaters",
        "sweatshirt": "Sweatshirts", "hoodie": "Sweatshirts",
        "skirt": "Skirts", "shorts": "Shorts", "trousers": "Pants", "pants": "Pants",
        "top": "Tops", "shirt": "Tops", "blouse": "Tops", "t-shirt": "Tops", "tee": "Tops",
        "clutch": "Clutches", "bag": "Shoulder Bags", "handbag": "Shoulder Bags",
        "tote": "Totes", "backbag": "Backpacks", "backpack": "Backpacks",
        "earrings": "Earrings", "necklace": "Necklaces", "rings": "Rings",
        "bracelet": "Bracelets & Bangles", "scarf": "Scarves", "belt": "Belts",
        "sunglasses": "Sunglasses", "hat": "Hats", "watch": "Watches",
    }

    def resolve(self, text: str) -> list[str]:
        """Extract known garment categories mentioned in free text.

        Punctuation is normalised to spaces, then surface forms (exact category
        names and alias phrases) are matched longest-first; each match consumes
        its span so a long phrase ("cocktail dress", "ankle boots") blocks the
        shorter generic word ("dress", "boots") from double-counting. Returns
        de-duplicated canonical category names in first-seen order.
        """
        import re
        t = " " + re.sub(r"[^a-z0-9& ]+", " ", text.lower()) + " "
        t = re.sub(r"\s+", " ", t)
        # (surface form, canonical category), longest surface first
        surfaces: list[tuple[str, str]] = [(n, n) for n in self._index]
        surfaces += [(p, c) for p, c in self._ALIASES.items()]
        surfaces.sort(key=lambda sc: len(sc[0]), reverse=True)

        found: list[str] = []
        for surface, cat in surfaces:
            key = self._canon(cat)
            if not key or key in found:
                continue
            for variant in (f" {surface} ", f" {surface}s "):
                if variant in t:
                    found.append(key)
                    t = t.replace(surface, " ", 1)  # consume the span
                    break
        return found

    def complements_of(self, category: str, *, min_lift: float = 1.1) -> list[dict]:
        """Raw ranked complements for a single category (lift ≥ ``min_lift``)."""
        key = self._canon(category)
        if not key:
            return []
        return [c for c in self.table["complements"][key] if c["lift"] >= min_lift]

    def complete_the_look(
        self, have: list[str], *, top_k: int = 5, min_lift: float = 1.1
    ) -> list[Suggestion]:
        """Suggest categories that complete the outfit you already have.

        Aggregates each candidate's lift across the items you hold, so a category
        that complements several of your pieces ranks above one that complements
        just one. Categories already present are excluded.

        Args:
            have: Garment categories currently in the outfit.
            top_k: Max suggestions.
            min_lift: Ignore pairings weaker than this (1.0 = chance).

        Returns:
            Ranked :class:`Suggestion` list.
        """
        present = {self._canon(h) for h in have if self._canon(h)}
        agg: dict[str, dict[str, Any]] = {}
        for h in have:
            hk = self._canon(h)
            if not hk:
                continue
            for c in self.complements_of(hk, min_lift=min_lift):
                cand = c["category"]
                if cand in present:
                    continue
                slot = agg.setdefault(cand, {"score": 0.0, "support": 0, "because": []})
                slot["score"] += c["lift"]
                slot["support"] = max(slot["support"], c["support"])
                slot["because"].append(hk)
        ranked = sorted(agg.items(), key=lambda kv: kv[1]["score"], reverse=True)[:top_k]
        return [Suggestion(cat, round(v["score"], 3), v["support"], v["because"])
                for cat, v in ranked]

    def pair_lift(self, a: str, b: str) -> float | None:
        """Lift of a single category pair, or ``None`` if unknown/unsupported."""
        ak = self._canon(a)
        if not ak:
            return None
        bl = b.strip().lower()
        for c in self.table["complements"][ak]:
            if c["category"].lower() == bl:
                return c["lift"]
        return None

    def score_outfit(self, categories: list[str]) -> dict:
        """Coherence of an outfit from its pairwise lifts.

        Returns ``{"coherence": 0-100, "n_pairs": k, "weakest": [(a,b,lift)...],
        "unknown": [cats not in the table]}``. Coherence is the mean pairwise
        lift squashed to 0–100 (lift 1.0 ≈ 50, higher = more coherent).
        """
        known = [c for c in categories if self._canon(c)]
        unknown = [c for c in categories if not self._canon(c)]
        lifts: list[tuple[str, str, float]] = []
        for i in range(len(known)):
            for j in range(i + 1, len(known)):
                lv = self.pair_lift(known[i], known[j])
                lifts.append((known[i], known[j], lv if lv is not None else 1.0))
        if not lifts:
            return {"coherence": None, "n_pairs": 0, "weakest": [], "unknown": unknown}
        mean_lift = sum(x[2] for x in lifts) / len(lifts)
        coherence = max(0, min(100, round(100 * (1 - 1 / (1 + mean_lift)))))  # lift→0..100, 1.0≈50
        weakest = sorted(lifts, key=lambda x: x[2])[:3]
        return {"coherence": coherence, "n_pairs": len(lifts),
                "weakest": [(a, b, round(l, 2)) for a, b, l in weakest], "unknown": unknown}


class OutfitCompatibility(Capability):
    """Capability wrapper: 'what goes with X' / 'rate this outfit'.

    Request (dict): ``{"have": [categories]}`` for completion, and/or
    ``{"outfit": [categories]}`` to score a full outfit. Produces a readable
    summary plus a structured payload — no LLM required.
    """

    name = "outfit_compatibility"
    intents = ("complete_the_look", "outfit_compatibility", "what_goes_with")

    def __init__(self, engine: CompatibilityEngine | None = None) -> None:
        self.engine = engine or CompatibilityEngine.load()

    def run(self, request: Any, contract: Any = None) -> CapabilityResult:
        if not self.engine.ready:
            return CapabilityResult(
                text="Compatibility knowledge isn't built yet — run "
                     "`python scripts/build_goes_with.py` to learn it from Polyvore.",
                data={"ready": False}, sources=[])
        if isinstance(request, str):
            req: dict = {"have": self.engine.resolve(request)}
        elif isinstance(request, dict):
            req = request
        else:
            req = {"have": list(request or [])}
        have = req.get("have") or []
        outfit = req.get("outfit") or []
        data: dict[str, Any] = {"ready": True, "have": have, "outfit": outfit}
        lines: list[str] = []

        if have:
            sugg = self.engine.complete_the_look(have, top_k=req.get("top_k", 5))
            data["suggestions"] = [s.__dict__ for s in sugg]
            if sugg:
                lines.append("To complete " + ", ".join(have) + ", add:")
                for s in sugg:
                    lines.append(f"  • {s.category} (compatibility {s.score}, "
                                 f"seen in {s.support} outfits)")
            else:
                lines.append("No strong complements found for: " + ", ".join(have))

        if outfit:
            score = self.engine.score_outfit(outfit)
            data["score"] = score
            if score["coherence"] is not None:
                lines.append(f"\nOutfit coherence: {score['coherence']}/100 "
                             f"across {score['n_pairs']} pairs.")
                if score["weakest"]:
                    w = ", ".join(f"{a}↔{b} (lift {l})" for a, b, l in score["weakest"])
                    lines.append(f"Weakest pairings: {w}")
            if score["unknown"]:
                lines.append("Not in the compatibility data: " + ", ".join(score["unknown"]))

        return CapabilityResult(text="\n".join(lines) or "Nothing to evaluate.",
                                data=data, sources=["polyvore"])
