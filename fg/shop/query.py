"""Free text → what to look for. Rules only (English and Russian), so it is instant and testable.

    "black wool coat under 300, women"     -> coats, black, women, ≤ 300 €, text "black wool coat"
    "an outfit like Prada for 600"         -> a whole look, in the spirit of Prada, ≤ 600 €
    "кожаная куртка Acne до 500"           -> jackets, brand Acne Studios, ≤ 500 €

Words that are not filters stay in ``text`` and go to the image–text encoder.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from fg.kg.schema import canonical_entity
from fg.shop.vocab import colour_of, first_kind

_NUM = r"(\d{1,3}(?:[ .,]\d{3})+|\d{2,6})"
_CUR = r"(?:€|eur(?:o|os)?\b|евро|\$|usd\b|£)"
_MAX = re.compile(rf"(?:under|below|less than|up to|max(?:imum)?|within|budget(?: of| is)?|no more than|<=?|≤|до|"
                  rf"не дороже|максимум|бюджет\w*)\s*{_CUR}?\s*{_NUM}\s*{_CUR}?", re.I)
_MIN = re.compile(rf"(?:over|above|more than|at least|from|от|дороже)\s*{_CUR}?\s*{_NUM}\s*{_CUR}", re.I)
_BARE = re.compile(rf"(?:for|за|на)?\s*(?:{_CUR}\s*{_NUM}|{_NUM}\s*{_CUR})", re.I)
_FOR = re.compile(r"\b(?:for|за)\s+(\d{3,5})\b(?!\s*%)", re.I)
_OFF = re.compile(r"(\d{2})\s*%(?:\s*(?:off|discount|скидк\w*))?|\b(on sale|discounted|sale|со скидк\w*|скидк\w*)\b", re.I)
_MEN = re.compile(r"\b(?:men'?s?|man'?s?|menswear|male|guy'?s?|мужск\w*|мужчин\w*|парн\w*)\b", re.I)
_WOMEN = re.compile(r"\b(?:women'?s?|woman'?s?|womenswear|female|lad(?:y|ies)|girl'?s?|женск\w*|женщин\w*|девушк\w*)\b", re.I)
_OUTFIT = re.compile(r"\b(?:outfits?|(?:full|whole|complete|entire|total) looks?|looks?|head[- ]to[- ]toe|"
                     r"wardrobe|capsule|образ\w*|лук\w*|капсул\w*)\b", re.I)
_SPIRIT = re.compile(r"\b(?:in the (?:spirit|style|vein|mood) of|in style of|inspired by|(?:looks? )?like|à la|a la|"
                     r"reminiscent of|(?:cheaper )?alternatives? to|dupes? (?:of|for)|в духе|в стиле|как у|а-?ля|"
                     r"похож\w* на)\b", re.I)
_VIBE = re.compile(r"\b(?:vibes?|energy|spirit|mood|aesthetics?|вайб\w*|дух\w*|настроени\w*)\b", re.I)
_FILLER = re.compile(r"\b(?:find|show|get|buy|shop|me|please|i|i'm|want|need|looking for|look for|some|something|"
                     r"budget|cheap(?:er)?|affordable|найди|покажи|хочу|нужн\w*|мне|купить|пожалуйста|недорог\w*|"
                     r"бюджет\w*|подбери|собери)\b", re.I)
#: Brands whose names are everyday words: taken as a brand only when capitalised in the query.
_COMMON = {"on", "boss", "theory", "vince", "closed", "rains", "reformation", "frame", "mother", "guess", "gap",
           "coach", "diesel", "represent", "stand", "studio", "kith", "sandro", "paris", "pleasures", "obey", "arte",
           "aspesi", "coperni", "drole", "bally", "off", "white", "vans", "supreme", "puma", "camper", "rhude",
           "jacket", "the row", "our legacy", "museum", "hope", "tods", "cos", "arket", "roberto", "ami", "golden"}
#: ...and that may well open a sentence.
_VERBS = {"on", "off", "stand", "guess", "represent", "hope", "mother", "closed", "supreme"}


@dataclass
class ShopQuery:
    """A parsed request. ``None`` / empty means "not asked for"."""

    raw: str = ""
    text: str = ""                    # what is left for semantic search
    kind: str | None = None           # radar category
    word: str | None = None           # the English garment word ("loafers")
    colour: str | None = None
    gender: str | None = None
    brand: str | None = None          # canonical brand key
    house: str | None = None          # "in the spirit of" this house, not from it
    max_price: float | None = None
    min_price: float | None = None
    min_discount: float = 0.0
    outfit: bool = False


def _number(s: str) -> float:
    return float(re.sub(r"[ .,](?=\d{3}\b)", "", s))


def _find_brand(text: str, brands: Iterable[str]) -> tuple[str, tuple[int, int]] | None:
    """The longest known brand named in *text*: ``(canonical key, span)``."""
    known = set(brands)
    words = [(m.group(), m.start(), m.end()) for m in re.finditer(r"[\w&'’.+-]+", text)]
    for n in range(min(4, len(words)), 0, -1):
        for i in range(len(words) - n + 1):
            chunk = words[i:i + n]
            name = text[chunk[0][1]:chunk[-1][2]].strip(".,'’")
            if len(name) < 2 or re.search("[а-яёіїєґ]", name, re.I):
                continue
            key = canonical_entity(name)
            if key not in known:
                continue
            capital = all(w[0][0].isupper() or not w[0][0].isalpha() for w in chunk)
            garment = n == 1 and (first_kind(name) or colour_of(name))
            opening = i == 0 and (garment or key in _VERBS)     # a capital there says nothing
            if (garment or key in _COMMON) and (not capital or opening):
                continue
            return key, (chunk[0][1], chunk[-1][2])
    return None


def parse(text: str, brands: Iterable[str] = (), houses: Iterable[str] = ()) -> ShopQuery:
    """Parses *text*. ``brands`` / ``houses`` are canonical keys that may be named in it."""
    q = ShopQuery(raw=text)
    rest = f" {text} "

    def cut(m: re.Match) -> None:
        nonlocal rest
        rest = rest[:m.start()] + " " + rest[m.end():]

    if m := _OFF.search(rest):
        q.min_discount = int(m.group(1)) / 100 if m.group(1) else 0.15
        cut(m)
    for rx, name in ((_MAX, "max_price"), (_MIN, "min_price"), (_BARE, "max_price"), (_FOR, "max_price")):
        if getattr(q, name) is None and (m := rx.search(rest)):
            if rx is _FOR and q.min_price:
                continue
            setattr(q, name, _number(next(g for g in m.groups() if g)))
            cut(m)
    if m := _WOMEN.search(rest):
        q.gender = "women"
        cut(m)
    elif m := _MEN.search(rest):
        q.gender = "men"
        cut(m)

    if hit := _find_brand(rest, {*brands, *houses}):
        key, (i, j) = hit
        before, after = rest[:i], rest[j:]
        lead = _SPIRIT.search(before[-40:])
        tail = _VIBE.search(after[:20])
        if (lead or tail) and key in set(houses):
            q.house = key
            if lead:
                before = before[:-40] + before[-40:][:lead.start()] if len(before) > 40 else before[:lead.start()]
            if tail:
                after = after[:tail.start()] + after[tail.end():]
        else:
            q.brand = key
        rest = f"{before} {after}"
    if m := _OUTFIT.search(rest):
        q.outfit = True
        cut(m)
    if k := first_kind(rest):
        q.kind, q.word = k[0], k[1]
        q.outfit = False
    q.colour = colour_of(rest)
    q.text = re.sub(r"\s+", " ", re.sub(r"[?!,;:.]+(?=\s|$)", " ", _FILLER.sub(" ", rest))).strip(" ,-—")
    return q


def english(q: ShopQuery) -> str:
    """The query in words the English-only encoder knows; exact for Latin text, a gist for Cyrillic."""
    if not re.search("[а-яё]", q.text, re.I):
        return q.text
    known = {"кож": "leather", "шерст": "wool", "замш": "suede", "шелк": "silk", "шёлк": "silk", "лен": "linen",
             "лён": "linen", "деним": "denim", "кашемир": "cashmere", "оверсайз": "oversized", "минимал": "minimalist",
             "вечер": "evening", "спорт": "sporty", "длинн": "long", "коротк": "short", "широк": "wide-leg",
             "узк": "slim", "классич": "classic", "тепл": "warm", "зим": "winter", "лет": "summer", "вязан": "knitted",
             "полос": "striped", "клетк": "checked", "клетч": "checked", "укороч": "cropped", "винтаж": "vintage",
             "принт": "printed", "стеган": "quilted", "стёган": "quilted", "высок": "high", "платформ": "platform"}
    words = [q.colour or ""]
    for w in re.findall(r"[а-яё]+|[a-z][a-z'-]+", q.text.lower()):
        if re.match("[a-z]", w):
            words.append(w)
        else:
            words += [en for ru, en in known.items() if w.startswith(ru)]
    return " ".join(w for w in [*words, q.word or ""] if w)
