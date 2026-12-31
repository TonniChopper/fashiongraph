"""A stylist's critique of one thing on the canvas: an outfit, a look, a picture or a whole moodboard.

The vision model looks at the pictures together with what the board knows about them (pieces, prices,
house and year, the person's profile) and answers in a fixed shape: a score out of ten, a verdict, what
works, and two or three improvements. Facts that need no model (over budget, not in your size) are added by
code. Each improvement carries an action the canvas can carry out at once, so "what would you change?"
ends in a button, not only in advice.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from fg.brain.cards import _extract_json
from fg.llm.base import Message, encode_image

logger: logging.Logger = logging.getLogger(__name__)

_WHAT = {"outfit": "an outfit put together from shop pieces", "look": "a runway look", "image": "an outfit photo",
         "garment": "a single garment", "moodboard": "a moodboard (a collage that sets a mood for an outfit)"}

_SYSTEM = """You are a frank, warm personal stylist reviewing {what}.
Return ONLY JSON, no prose:
{{"score": <integer 1-10>, "verdict": "<one crisp line>", "works": ["<what works>", "..."],
"improve": [{{"slot": "<outer|top|bottom|dress|shoes|bag|hat|accessory|board>", "change": "<short, concrete: what to wear or add instead>", "why": "<half a line>"}}],
"occasion": "<where this works best>"}}
Rules: two or three points in works, two or three in improve, each specific to what you see (colours, proportions,
textures, silhouette, cohesion), never generic. Judge the clothes and the styling, never anyone's body.
A 10 is rare; most good outfits are 6-8. {more}"""

_SLOT_WORDS = {"outer": "coat", "top": "top", "bottom": "trousers", "dress": "dress", "shoes": "shoes", "bag": "bag",
               "hat": "hat"}


def critique(item: dict, images: list[bytes], *, vlm: Any | None, llm: Any, person: str = "", ask: str = "",
             lang: str = "English", facts: list[str] | None = None) -> dict:
    """Reviews one canvas thing; returns a ``critique`` card.

    Args:
        item: The board entry: ``ref``, ``kind``, ``text`` (what the board says about it).
        images: Its pictures (at most four are looked at).
        vlm: Vision model; without it (or without pictures) the text model judges from the description.
        llm: Text model, the fallback.
        person: The profile in a line (sizes, build, budget).
        ask: The user's words, for an occasion or a worry they named.
        facts: Lines found by code (budget, sizes) that the review must respect.
    """
    kind = _kind(item)
    more = []
    if kind == "moodboard":
        more.append('For a moodboard, judge cohesion and mood; use slot "board" and say what to add or remove.')
    if lang != "English":
        more.append(f"Write every text value in {lang}; keep the JSON keys and slot names in English.")
    system = _SYSTEM.format(what=_WHAT.get(kind, "an outfit"), more=" ".join(more))
    lines = [f"What the board says about it: {item.get('text', '')[:700]}"]
    if person:
        lines.append(f"The person it is for: {person}")
    if facts:
        lines.append("Facts (true, take them into account): " + "; ".join(facts))
    if ask:
        lines.append(f"Their question: {ask[:300]}")
    pics = [encode_image(b) for b in images[:4] if b]
    model = vlm if (vlm is not None and pics) else llm
    msg = Message("user", "\n".join(lines), images=pics if model is vlm else [])
    try:
        raw = model.chat([Message("system", system), msg], temperature=0.3, max_tokens=600)
    except Exception as exc:  # noqa: BLE001 — the vision model may be missing; the text model still can judge
        if model is llm:
            raise
        logger.info("vision critique failed (%s); judging from the description", exc)
        raw = llm.chat([Message("system", system), Message("user", "\n".join(lines))], temperature=0.3, max_tokens=600)
        pics = []
    data = _extract_json(raw) or {}
    card = {
        "type": "critique",
        "target": item.get("ref"),
        "kind": kind,
        "title": _title(item),
        "score": _score(data.get("score")),
        "verdict": str(data.get("verdict") or "").strip() or (raw or "").strip()[:200],
        "works": [str(x) for x in (data.get("works") or [])][:3],
        "improve": [],
        "occasion": str(data.get("occasion") or "").strip(),
        "facts": facts or [],
        "seen": bool(pics),
    }
    for imp in (data.get("improve") or [])[:3]:
        if not isinstance(imp, dict) or not str(imp.get("change", "")).strip():
            continue
        slot = str(imp.get("slot") or "").lower().strip()
        change = str(imp["change"]).strip()
        card["improve"].append({"slot": slot, "change": change, "why": str(imp.get("why") or "").strip(),
                                "action": _action(kind, item.get("ref"), slot, change)})
    card["text"] = f"{card['title']}: {card['score']}/10. {card['verdict']}"
    return card


def _action(kind: str, ref: str | None, slot: str, change: str) -> dict | None:
    """What the canvas does when the person presses the improvement's button."""
    if not ref:
        return None
    if kind == "outfit" and slot in _SLOT_WORDS:
        return {"do": "swap", "on": ref, "slot": slot, "query": change}
    if kind == "outfit":
        return {"do": "refine", "on": ref, "text": change, "change": {"mood": change}}
    if kind == "moodboard":
        return {"do": "pin", "on": ref, "q": change}
    return {"do": "dress", "from": [ref], "mood": change}


def _score(v: Any) -> int | None:
    try:
        return max(1, min(10, int(round(float(re.sub(r"[^\d.]", "", str(v)) or "nan")))))
    except (TypeError, ValueError):
        return None


def _kind(item: dict) -> str:
    k = (item.get("kind") or "").lower()
    return "moodboard" if k in ("frame", "moodboard") else k or "outfit"


def _title(item: dict) -> str:
    t = re.sub(r"\s+", " ", item.get("text", "")).strip()
    m = re.match(r'(?:outfit|moodboard|runway look:?|a picture:?)\s*"?([^",:;]{2,60})', t, re.I)
    return (m[1] if m else t[:50]).strip() or "This"


def outfit_facts(item: dict, budget: float | None) -> list[str]:
    """What code can say about an outfit without looking: over budget, pieces not in the person's size."""
    out = []
    total = item.get("total")
    if budget and total and total > budget:
        out.append(f"it costs {round(total)} €, over the usual budget of {round(budget)} €")
    off = item.get("size_off") or 0
    if off:
        out.append(f"{off} piece{'s' if off > 1 else ''} not in the person's size")
    return out
