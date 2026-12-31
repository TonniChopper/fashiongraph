"""What a request is for: the skill that answers it, decided by rules first and by the model only when they cannot tell.

A small local model choosing among a dozen tools picks the wrong one too often ("rate my outfit" became a trend
card). The frequent requests are recognised here, in English and Russian, and go to a fixed pipeline
(:mod:`fg.brain.director`); only what no rule recognises is left to the model, first as a one-word classifier
and then as the free agent.

Skills:
    critique        rate / review an outfit, a look, a picture or a board, and say what to improve
    style_board     style a moodboard: its direction, the pictures it lacks, and an art-directed layout
    compose_board   only the layout: frames, tape, torn edges, cut-outs, crops, layers, colour chips, a title
    board_pictures  add pictures that fit a moodboard
    make_board      a new moodboard from a brief: runway looks of the house and years it names, associative pictures
                    (checked against the brief by the image encoder), words, colours, laid out by hand
    styling         outfit ideas for an occasion or a piece ("what to wear to a gallery opening")
    trend           what is trending (about a topic, or about what the board shows)
    brand           the brand interview (handled by the front end)
"""

from __future__ import annotations

import re
from typing import Any

SKILLS = ("critique", "make_board", "style_board", "compose_board", "board_pictures", "styling", "trend", "chat")

_BOARD = r"(mood\s?board|board|collage|мудборд\w*|доск\w*|коллаж\w*)"
_PICS = r"(pictures?|images?|photos?|inspiration|картин\w*|изображен\w*|фото\w*|вдохновени\w*)"
_RULES: list[tuple[str, re.Pattern]] = [
    ("critique", re.compile(
        r"\b(rate|rating|review|critique|judge|score|grade|feedback|honest opinion|what do you think|"
        r"how (do|does) (it|this|i|my \w+) look|is (it|this) (good|ok|working)|does (it|this) work|"
        r"what (would you|should i|to) (change|improve|fix)|improve|"
        r"оцени\w*|прорейт\w*|рейт\w*|отзыв|что (ты )?думаешь|как (тебе|смотрится|выгляжу|выглядит)|"
        r"что (бы )?(улучшить|поменять|изменить|исправить)|улучш\w*|норм(ально)? ли|подходит ли)\b", re.I)),
    ("board_pictures", re.compile(
        rf"\b(add|find|more|pin|put|bring|get|добав\w*|найд\w*|подбер\w*|прикреп\w*|ещ[её])\b.*\b{_PICS}"
        rf"|\b{_PICS}\b.*\b(that fit|for|to|onto|на|для|к)\b.*\b{_BOARD}", re.I)),
    ("compose_board", re.compile(
        rf"\b(arrange|lay\s?out|compose|decorate|beautify|tidy|make (it|this|my \w+) (beautiful|pretty|aesthetic|organic|look good|nicer|prettier)|"
        rf"разлож\w*|сверста\w*|укрась\w*|оформ\w*|сделай (его |её |ее )?(красив|эстетичн|органичн|аккуратн)\w*)\b.*{_BOARD}"
        rf"|{_BOARD}.*\b(beautiful|pretty|aesthetic|organic|красив\w*|эстетичн\w*|органичн\w*)\b", re.I)),
    ("style_board", re.compile(
        rf"\b(style|direct|direction|make (it|this|my \w+) (appeal|work|cohere|pop)|curate|elevate|"
        rf"стилиз\w*|направлени\w*|сделай (его |её |ее )?(привлекател|стильн)\w*)\b.*{_BOARD}"
        rf"|{_BOARD}.*\b(style|direction|стилиз\w*|направлени\w*)\b", re.I)),
    ("make_board", re.compile(
        rf"\b(make|create|build|start|put together|assemble|curate|сделай|создай|собери|составь)\b\s+(me\s+|мне\s+)?"
        rf"(an?\s+|new\s+|новый\s+|один\s+)?{_BOARD}|^\s*(mood\s?board|мудборд)\s*:"
        # a brief with no word for a board: "inspired by archival McQueen…", "в духе раннего Margiela"
        r"|^\s*(inspired by|inspo\b|archival|the (mood|spirit|world) of|in the (mood|spirit) of|вдохновл\w*|в духе|по мотивам|архивн\w*)", re.I)),
    ("styling", re.compile(
        r"\b(outfit ideas?|looks? for|what (should i|to|do i|can i) wear|how (to|do i|should i|can i) (wear|style)|style me|"
        r"dress me for|capsule|wardrobe for|что надеть|в ч[её]м пойти|как (носить|сочетать|стилизовать)|идеи образ\w*|"
        r"образ\w* (для|на)|подбери образ\w*|одень меня (на|для))\b", re.I)),
    ("trend", re.compile(r"\b(trend\w*|trending|in fashion now|тренд\w*|в моде)\b", re.I)),
]
_LINK = re.compile(r"\b(link|connect|combine|merge|tie|свяж\w*|соедин\w*|объедин\w*)\b", re.I)
_BRAND = re.compile(r"\b(build|create|start|launch|found|make)\b.*\b(brand|label|house)\b|"
                    r"\b(созда|запуст|придума|основа)\w*\b.*\b(бренд|марк|дом)", re.I)


def classify(text: str) -> str | None:
    """The skill a request asks for by its words, or ``None`` when no rule is sure.

    "Link the trend to my moodboard" is left to the agent: it needs several canvas actions."""
    t = text.strip()
    if _BRAND.search(t):
        return "brand"
    if _LINK.search(t):
        return None
    for skill, rule in _RULES:
        if rule.search(t):
            return skill
    return None


_LLM_PROMPT = """Which ONE of these does the request ask for? Answer with the label only.
critique - rate or review an outfit, look, picture or board and say what to improve
make_board - create a new moodboard from a brief
style_board - give a moodboard a style direction and style it
compose_board - arrange a moodboard beautifully (layout, frames, cut-outs, colours)
styling - outfit ideas for an occasion, a place or a piece
board_pictures - add pictures to a moodboard
trend - what is trending
chat - anything else (questions, shopping, history, combining things)

Request: {text}
Label:"""


def classify_llm(llm: Any, text: str) -> str:
    """The model's one-word reading of a request no rule recognised; ``chat`` if it answers anything else."""
    try:
        from fg.llm.base import Message
        raw = llm.chat([Message("user", _LLM_PROMPT.format(text=text[:300]))], temperature=0.0, max_tokens=8)
    except Exception:  # noqa: BLE001
        return "chat"
    word = re.sub(r"[^a-z_]", "", (raw or "").strip().split()[0].lower()) if (raw or "").strip() else ""
    return word if word in SKILLS else "chat"


#: Which kinds of canvas things each skill works on, best first.
TARGETS = {
    "critique": ("outfit", "look", "image", "garment", "moodboard"),
    "style_board": ("moodboard",),
    "compose_board": ("moodboard",),
    "board_pictures": ("moodboard",),
}


def target(skill: str, text: str, board: list[dict]) -> str | None:
    """The canvas thing a skill works on: a ``#n`` in the text, else the selected one, else the newest of the
    kinds the skill takes. ``board`` items have ``ref``, ``kind`` and ``selected``; newest last."""
    kinds = TARGETS.get(skill)
    if not kinds:
        return None
    refs = {b["ref"]: b for b in board}
    for r in re.findall(r"#(\d+)", text):
        if r in refs:
            return r
    for b in board:
        if b.get("selected") and _kind(b) in kinds:
            return b["ref"]
    for k in kinds:
        for b in reversed(board):
            if _kind(b) == k:
                return b["ref"]
    return None


def _kind(item: dict) -> str:
    k = (item.get("kind") or "").lower()
    return "moodboard" if k in ("frame", "moodboard") else k
