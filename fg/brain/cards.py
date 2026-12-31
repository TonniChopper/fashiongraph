"""Typed cards — the structured artifacts the agent places on the canvas.

A plain chat answer is a paragraph; a *card* is a structured object the front end
renders richly and the user can select, refine, and act on. Each capability emits
its own shape:

* ``style``     — outfit combinations with slotted pieces + a colour palette.
* ``brand_dna`` — a brand's signature: aesthetic, values, materials, palette, positioning.
* ``trend``     — a verdict + 0–100 score + evidence for/against (for "rate this trend").
* ``lineage``   — the *knowledge graph's own* relations for an entity (deterministic,
                  no LLM — this is the legible "where does this come from" card).
* ``look``      — a reviewed outfit photo (garments, designers, palette, score).

The LLM-backed cards ask for strict JSON and fall back to a text card if the model
misbehaves, so the canvas never breaks. Palettes come back as human colour names
*and* hex, so the front end can drop real swatches.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from fg.llm.base import Message

logger: logging.Logger = logging.getLogger(__name__)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(raw: str) -> dict | None:
    """Best-effort JSON object extraction from an LLM reply."""
    m = _JSON_RE.search(raw or "")
    start = (raw or "").find("{")
    if not m and start < 0:
        return None
    blob = m.group(0) if m else raw[start:]
    for candidate in (blob, re.sub(r",\s*([}\]])", r"\1", blob), _closed(raw[start:]) if start >= 0 else ""):
        try:
            out = json.loads(candidate)
            return out if isinstance(out, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def _closed(text: str) -> str:
    """A JSON answer that was cut off (the model ran out of tokens), cut back to its last whole element and closed:
    three outfits of which the third broke off become two outfits."""
    stack: list[str] = []
    cut, cut_stack = 0, []
    in_str = esc = loose = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack:
                return ""
            stack.pop()
            if not stack:
                return text[: i + 1]                  # whole after all
            cut, cut_stack = i + 1, list(stack)
        elif ch == ",":
            if stack[-1] == "]":                      # between two elements of a list: a clean place to cut
                cut, cut_stack = i, list(stack)
            elif not cut or loose:
                cut, cut_stack, loose = i, list(stack), True
            continue
        loose = False if ch in "}]" else loose
    return text[:cut] + "".join(reversed(cut_stack)) if cut else ""


def _grounding(context_builder: Any | None, query: str) -> str:
    if context_builder is None:
        return ""
    try:
        return context_builder.build(query, n_rag=4).knowledge_block()
    except Exception as exc:  # noqa: BLE001
        logger.warning("card grounding failed (%s).", exc)
        return ""


def _json_card(llm: Any, system: str, request: str, ctype: str,
               context_builder: Any | None, *, temperature: float = 0.5,
               max_tokens: int = 1400, lang: str | None = None) -> dict:
    """Runs a JSON-mode capability call; falls back to a text card on parse failure. ``lang`` is the
    language the person writes in: the keys stay English, the text values are written in it."""
    know = _grounding(context_builder, request)
    user = request + (f"\n\nGrounding (use if relevant):\n{know}" if know else "")
    if lang and lang.lower() != "english":
        system = f"{system}\nWrite every text value in {lang}; keep the JSON keys in English."
    raw = llm.chat([Message("system", system), Message("user", user)],
                   temperature=temperature, max_tokens=max_tokens)
    data = _extract_json(raw)
    if not data:
        text = (raw or "").strip()
        if text.startswith("{") or text.startswith("```"):     # broken JSON is no answer to show
            raise ValueError(f"the {ctype} card came back as broken JSON")
        return {"type": ctype, "text": text, "raw": True}
    data["type"] = ctype
    return data


# ---------------------------------------------------------------------------
# LLM-backed cards
# ---------------------------------------------------------------------------

_STYLE_SYS = (
    'You are an expert personal stylist. Return ONLY JSON, no prose:\n'
    '{"title": str, "outfits": [{"name": str, '
    '"pieces": [{"slot": str, "item": str}], '
    '"palette": [{"name": str, "hex": str}], "why": str}], "tip": str}\n'
    'Give 2–3 concrete outfits with real garments, colours (with hex), and a short why.'
)
_BRAND_SYS = (
    'You are a fashion brand strategist. Return ONLY JSON, no prose:\n'
    '{"name": str, "aesthetic": str, "values": [str], '
    '"signature_materials": [str], "silhouettes": [str], '
    '"palette": [{"name": str, "hex": str}], "reference_points": [str], '
    '"positioning": str, "tagline": str}'
)
_TREND_SYS = (
    'You are a fashion trend analyst. Return ONLY JSON, no prose:\n'
    '{"topic": str, "verdict": str, "score": int, "trajectory": str, '
    '"evidence_for": [str], "evidence_against": [str]}\n'
    '"score" is 0–100 plausibility/momentum. "verdict" is one crisp line. '
    'When asked to *rate* a trend, weigh evidence honestly on both sides. Use the runway data and the web '
    'findings given with the request as evidence and name them; do not invent studies, numbers or sources. '
    'Three short points for, at most three against.'
)


def build_style_card(llm: Any, request: str, context_builder: Any | None = None, *,
                     lang: str | None = None, person: str = "") -> dict:
    """Styling advice → an outfits card. ``person`` is what the profile says about them (sizes, build)."""
    req = request + (f"\n\nAbout the person (dress for them): {person}" if person else "")
    return _json_card(llm, _STYLE_SYS, req, "style", context_builder, lang=lang)


def build_brand_card(llm: Any, request: str, context_builder: Any | None = None, *, lang: str | None = None) -> dict:
    """Brand brief → a Brand-DNA card."""
    return _json_card(llm, _BRAND_SYS, request, "brand_dna", context_builder, temperature=0.5, lang=lang)


def build_trend_card(llm: Any, request: str, context_builder: Any | None = None, *, lang: str | None = None,
                     findings: str = "", n_sources: int = 0) -> dict:
    """Trend topic → an analysed card. The runway curve of the matching concept (Vogue Runway archive) and what the
    web search found this run go in as evidence and onto the card, and the card says what its score
    rests on: a number with nothing behind it is shown as an estimate."""
    from fg.brain.trend_data import as_text, runway_curve
    curve = runway_curve(request)
    evidence = [x for x in (as_text(curve) if curve else "", findings and f"Found on the web now:\n{findings[:1500]}") if x]
    req = request + ("\n\nEvidence:\n" + "\n".join(evidence) if evidence else "")
    card = _json_card(llm, _TREND_SYS, req, "trend", context_builder, temperature=0.3, lang=lang)
    basis = []
    if curve:
        card["runway"] = curve
        basis.append(f"runway {curve['span']}")
    if n_sources:
        basis.append(f"{n_sources} web source{'s' if n_sources > 1 else ''}")
    card["basis"] = basis
    return card


# ---------------------------------------------------------------------------
# Deterministic card (no LLM) — the graph speaks for itself
# ---------------------------------------------------------------------------

def build_lineage_card(kg: Any, entity: str) -> dict | None:
    """Designer/house lineage straight from the knowledge graph (no LLM).

    Reliable and legible — it shows the *actual* relations the KG holds, which is
    exactly the "where does this come from" evidence the thesis wants on screen.
    Returns ``None`` if the entity isn't in the graph.
    """
    if kg is None:
        return None
    try:
        outgoing = kg.outgoing(entity)
    except Exception:  # noqa: BLE001
        return None
    if not outgoing:
        return None
    from fg.kg.house import split_facts
    shown, hearsay = split_facts(outgoing)
    conns = [
        {"relation": f["relation"].replace("_", " "), "target": f["object"]}
        for f in shown
    ]
    # Group by relation for a tidy card.
    by_rel: dict[str, list[str]] = {}
    for c in conns:
        by_rel.setdefault(c["relation"], []).append(c["target"])
    summary = "; ".join(f"{rel}: {', '.join(t[:4])}" for rel, t in list(by_rel.items())[:5])
    return {
        "type": "lineage",
        "entity": entity,
        "connections": conns[:16],
        "by_relation": {r: t[:6] for r, t in by_rel.items()},
        "unchecked": len(hearsay),
        "text": f"{entity} — {summary}",
    }


def build_compat_card(have: list[str], suggestions: list[dict],
                      score: dict | None = None) -> dict:
    """Outfit-compatibility card (no LLM) — complete-the-look + optional score.

    Deterministic, straight from the Polyvore ``goes_with`` table, so the canvas
    shows the actual learned complements (category + how many outfits back it)
    rather than prose. ``suggestions`` are ``{category, score, support}`` dicts.
    """
    adds = ", ".join(s["category"] for s in suggestions[:5])
    have_txt = ", ".join(have) if have else "your pieces"
    text = f"Goes with {have_txt}: {adds}" if adds else f"No strong complements for {have_txt}"
    card = {
        "type": "compatibility",
        "have": have,
        "suggestions": [
            {"category": s["category"], "score": s.get("score"), "support": s.get("support")}
            for s in suggestions[:8]
        ],
        "text": text,
        "sources": ["polyvore"],
    }
    if score and score.get("coherence") is not None:
        card["coherence"] = score["coherence"]
        card["weakest"] = score.get("weakest", [])
    return card


def build_forecast_card(attributes: dict, fc: dict) -> dict:
    """Sales-forecast card (no LLM) — a normalised trajectory for a sparkline.

    ``fc`` is the payload from ``TrendForecaster.forecast``. The canvas draws
    ``trajectory`` (+ optional band) as a 12-week sparkline and shows the demand /
    confidence read.
    """
    desc = ", ".join(f"{k}={v}" for k, v in (attributes or {}).items() if v) or "product"
    peak = fc.get("peak_week")
    text = (f"{desc}: demand {fc.get('demand','?')} (vol {fc.get('volume_index','?')}), "
            f"{fc.get('shape','?')}"
            + (f", peaks wk {peak+1}" if peak is not None else "")
            + f"; confidence {fc.get('confidence','?')}")
    return {
        "type": "forecast",
        "attributes": attributes,
        "trajectory": fc.get("trajectory", []),
        "band_low": fc.get("band_low", []),
        "band_high": fc.get("band_high", []),
        "demand": fc.get("demand"),
        "volume_index": fc.get("volume_index"),
        "shape": fc.get("shape"),
        "peak_week": peak,
        "confidence": fc.get("confidence"),
        "n_support": fc.get("n_support"),
        "text": text,
        "sources": ["visuelle"],
    }


def build_look_card(review_text: str, garments: list[str], sources: list[str],
                    data: dict | None = None) -> dict:
    """Packages a look review (from /analyze) as a card.

    ``data`` is the capability's structured payload; we lift the polarising flag,
    occasion fit and style viewpoints onto the card so the canvas can badge them.
    """
    data = data or {}
    card = {
        "type": "look",
        "garments": garments,
        "review": review_text,
        "sources": sources,
        "text": review_text[:200],
        "viewpoints": [v[0] if isinstance(v, (list, tuple)) else v
                       for v in (data.get("viewpoints") or [])][:3],
        "polarising": bool(data.get("polarising")),
    }
    pol = data.get("polarisation") or {}
    if card["polarising"] and pol.get("text"):
        card["polarising_text"] = pol["text"]
    fit = data.get("context_fit")
    if fit:
        card["occasion_fit"] = {"verdict": fit.get("verdict"), "score": fit.get("score"),
                                "text": fit.get("text")}
    return card
