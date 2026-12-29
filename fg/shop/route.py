"""One input for everything: decides what a line of text wants, with rules, in no time.

    "an outfit like Prada for 600"   -> shop      real garments
    "Prada", "who founded Prada?"    -> house     the house page, no language model needed
    "cheaper", "all black", "no hat" -> refine    the outfit on screen, with its recipe changed
    "moodboard: rainy Berlin"        -> moodboard a board filled with pictures and colours
    "pictures of wet asphalt"        -> pictures  the picture search
    "is quiet luxury over?"          -> ask       the agent (slow)

The front end shows what was decided and offers the other way, so a wrong guess costs one click.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from fg.shop.query import _FILLER, ShopQuery, english
from fg.shop.vocab import SLOT_OF, colour_of, first_kind

_QUESTION = re.compile(r"^\W*(?:what|why|who|whose|how|when|where|which|is|are|was|were|does|do|did|should|can|could|will|"
                       r"tell|explain|compare|trace|define|rate|analy[sz]e|forecast|predict|style me|describe|"
                       r"что|почему|зачем|кто|чей|как|какая|какой|какие|когда|где|стоит ли|расскажи|объясни|сравни|"
                       r"оцени|опиши)\b|\?\s*$", re.I)
_ABOUT = re.compile(r"\b(?:known for|famous|founde[dr]|found|started|history|story|about|based|belongs?|own(?:s|ed)|"
                    r"designs?|designer|director|signature|lineage|dna|tell me|known|известн\w*|основа\w*|истори\w*|"
                    r"расскажи|про|дизайнер\w*|директор\w*|принадлежит|славится)\b", re.I)
#: Questions the measured signature of a house answers.
_KNOWN = re.compile(r"\b(?:known|famous|signature|style|dna|известн\w*|славится|стил\w*)\b", re.I)
_CHEAPER = re.compile(r"\b(?:cheaper|less expensive|lower budget|дешевле|подешевле|бюджетнее)\b", re.I)
_PRICIER = re.compile(r"\b(?:more expensive|pricier|bigger budget|дороже|подороже)\b", re.I)
_ANOTHER = re.compile(r"^\W*(?:(?:show|give)(?: me)? )?(?:another|a different|different|next|other|something else|"
                      r"друг(?:ой|ую|ое)|ещ[её]|следующ\w*)(?: (?:one|look|outfit|option|образ|лук|вариант))?\W*$", re.I)
_WITHOUT = re.compile(r"\b(?:no|without|drop|remove|skip|lose|less|not|без|убери|убрать|не)\b", re.I)
_SWAP = re.compile(r"\b(?:swap|change|replace|other|another|different|поменяй|замени|друг\w+)\b", re.I)
_MAKE = re.compile(r"\b(?:make|with|in|all|everything|only|more|but|it|them|the|a|bit|little|i want|"
                   r"for|and|or|to|of|сделай|вс[её]|в|с|и|для|более|только|но|чуть|немного)\b", re.I)


def refinement(text: str, q: ShopQuery) -> dict | None:
    """What *text* changes in the outfit on screen, or ``None`` if it asks for something new.

    Keys: ``factor`` (of the current total), ``budget, gender, another, without, swap, colours, mood, avoid``."""
    if _ANOTHER.search(text):
        return dict(another=True)
    if q.house or q.brand or q.outfit or _QUESTION.search(text):
        return None
    out: dict = {}
    if _CHEAPER.search(text):
        out["factor"] = 0.75
    elif _PRICIER.search(text):
        out["factor"] = 1.4
    if q.max_price:
        out["budget"] = q.max_price
    if q.gender:
        out["gender"] = q.gender
    kind = first_kind(text)
    slot = SLOT_OF.get(kind[0]) if kind else None
    colour = colour_of(text)
    without, swap = _WITHOUT.search(text), _SWAP.search(text)
    if slot:
        if without:
            out["without"] = [slot]
        elif colour and (swap or _MAKE.search(text)):
            out["colours"] = {slot: colour}
        elif swap:
            out["swap"] = slot
        else:
            return None                             # "black boots" on its own is a new search
        return out
    if colour and not without:
        out["colours"] = {"all": colour}
    left = q.text
    for rx in (_CHEAPER, _PRICIER, _WITHOUT, _MAKE, _FILLER):
        left = rx.sub(" ", left)
    left = " ".join(w for w in re.findall(r"[^\W\d_][\w-]+", left) if not colour_of(w))
    if left and len(left.split()) <= 3:
        words = english(ShopQuery(text=left)).strip()
        if words:
            out["avoid" if without else "mood"] = words
        elif not out:
            return None
    elif left:
        return None
    return out or None


_BOARD = re.compile(r"^\W*(?:(?:make|build|create|start|собери|сделай|создай)(?: me| мне)? )?(?:a |new |нов\w+ )*"
                    r"(?:mood ?board|мудборд)\w*(?: (?:about|of|for|on|with|like|про|о|об|на тему|в стиле|для|из))?\b[\s:,—-]*(.*)$", re.I)
_PICTURES = re.compile(r"^\W*(?:(?:find|show|search|get|look for|i want|найди|покажи|поищи|хочу)(?: me| мне)? )?(?:some |any |more )*"
                       r"(?:pictures?|photos?|images?|pics|inspiration|references?|vibes?|картин\w+|фото\w*|референс\w*|"
                       r"вдохновени\w+|вайб\w*)(?: (?:of|about|for|with|like|про|о|с|для))?\b[\s:,—-]+(.+)$", re.I)


def route(text: str, q: ShopQuery, *, current: bool = False, houses: Iterable[str] = (),
          signed: Iterable[str] | None = None) -> dict:
    """``{"to": "refine" | "house" | "shop" | "moodboard" | "pictures" | "ask", …}`` for *text* parsed as *q*.

    Args:
        current: An outfit is on screen, so "cheaper" has something to act on.
        houses: Canonical keys the knowledge graph has a page for.
        signed: Those with a measured signature (default: all); only they answer "what is it known for?"."""
    if m := _BOARD.match(text):
        return dict(to="moodboard", q=m[1].strip(" .!"))
    if m := _PICTURES.match(text):
        return dict(to="pictures", q=m[1].strip(" .!?"))
    if current and (change := refinement(text, q)):
        return dict(to="refine", change=change)
    name = q.brand or q.house
    question = bool(_QUESTION.search(text))
    wants = q.kind or q.max_price or q.min_discount or q.outfit or q.house or q.gender or q.colour
    if name and name in set(houses) and (_ABOUT.search(text) if question or q.text else not wants):
        silent = signed is not None and name not in set(signed) and _KNOWN.search(text)
        if not (q.max_price or q.kind or q.outfit or silent) and len(text.split()) <= 9:
            return dict(to="house", house=name)
    if question and not q.max_price:
        return dict(to="ask")
    return dict(to="shop" if name or wants else "ask")
