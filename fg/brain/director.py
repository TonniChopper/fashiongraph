"""The director: runs a request as a fixed skill when it is a familiar one, and hands it to the agent otherwise.

Every step is an event for the canvas, the same stream the agent uses: ``visit`` (where the stylist goes and
what it does there, so it can be seen moving over the board), ``step``, ``card``, ``action`` and the final
answer. Skills are written as plain code that calls the models only for what needs language or taste, which
is what makes them dependable on a small local model. See ``claude/stylist-system.md`` in the project.
"""

from __future__ import annotations

import logging
import random
import re
import threading
from typing import Any, Callable

from fg.brain import intent
from fg.brain.agent import AgentResult, language_of
from fg.brain.cards import _extract_json
from fg.llm.base import Message

logger: logging.Logger = logging.getLogger(__name__)

Emit = Callable[..., None]

_DIRECTION = """You are a creative director giving a moodboard a clear styling direction.
Return ONLY JSON, no prose:
{"name": "<2-4 word name of the direction>", "summary": "<two sentences: the mood and how to wear it>",
"mood": ["<3-5 mood words a shop search understands>"], "palette": [{"name": "<colour>", "hex": "#rrggbb"}],
"pieces": [{"slot": "<outer|top|bottom|dress|shoes|bag|accessory>", "item": "<a concrete garment>"}],
"moves": ["<3 styling moves>"], "add": ["<2 picture searches for what the board lacks>"],
"houses": ["<designers or houses it recalls>"], "paper": "<white|bone|news|kraft|slate|black: the paper the board is laid on>"}
Build it from what the board actually shows (the concepts, houses and colours given). Be specific, not generic.
"""

_LAYOUT = """You art-direct a moodboard collage. Return ONLY JSON: {"title": "<2-4 evocative words for the board's headline>",
"paper": "<white|bone|news|kraft|slate|black>"}. Pick the paper that makes these pictures sing (dark, moody pictures
often sit best on bone or news; bright ones on white or slate)."""
_PAPERS = {"white", "bone", "news", "kraft", "slate", "black"}

_PLAN = """You plan a moodboard from a brief, like a creative director. Return ONLY JSON, no prose:
{"title": "<2-5 word headline>", "house": "<the fashion house or designer it is about, or null>",
"years": [<first year>, <last year>] or null, "runway": "<3-6 words for which runway looks fit: materials, silhouettes, moods>",
"looks": <how many runway looks the board needs, 0-12: 0-3 when the mood leads and the house is a hint, 4-6 for a balanced
board, 8-12 for an archive study of a house or period>,
"shows": ["<the collections that define this brief, most telling first, as season and year, e.g. \"fall 1996\",
\"spring 1999\" (autumn/winter is fall, spring/summer is spring); the shows people remember the house by, not just any>"],
"associations": ["<2-6 picture searches for associative images: places, nature, art, materials, eras, rituals, objects - things the
mood is made of, not clothes or products, and never the house's or designer's name (a name brings namesakes,
posters and adverts); fewer when the runway carries the board>"], "words": ["<2-3 short phrases for paper clippings: themes, materials or collection
names; never a quote attributed to anyone>"], "palette": ["#rrggbb", "<3-5 colours>"], "paper": "<white|bone|news|kraft|slate|black>"}
Use what you know about the house: its signatures, references and history. Years: only if the brief implies a period
(for example "while he was alive", "the 90s"); for a designer's lifetime, end with their last show."""

_REVIEW = """You are a creative director checking a moodboard before it is shown. The picture is a contact sheet: every
picture of the board with its number. The brief: "{brief}".
Return ONLY JSON: {{"score": <1-10: how well the board answers the brief and holds together>,
"off": [<numbers of pictures that do not belong: off-topic, wrong era or house, product shots, adverts, text-heavy images>],
"missing": "<one picture search for what the board still lacks, or empty>", "why": "<half a line>"}}
Be strict about pictures that have nothing to do with the brief; keep the ones that build the mood even if indirect."""

#: How freely the agent chooses, by the profile's "freedom".
TEMPERATURE = {"strict": 0.2, "balanced": 0.45, "free": 0.8}
#: The skills a flourish may follow: only the creative ones while balanced, every one when free.
FLOURISH = {"strict": set(), "balanced": {"make_board", "style_board", "compose_board", "styling"},
            "free": {"make_board", "style_board", "compose_board", "styling", "critique", "board_pictures", "trend"}}

_FLOURISH = """You just helped on the canvas: {done}
Their request was: "{ask}".
If one more touch of your own would make this better, do exactly ONE: a styling idea that riffs on it somewhere
unexpected but wearable (style), a note on the board, two pictures (pin), or a house's story (kg). After a moodboard,
the touch goes on the board itself (a note or pictures), not into a new card. Do not repeat what
was done and do not ask anything. If nothing would add to it, answer only: Final: nothing to add.
Otherwise end with Final: one short sentence on the idea."""


_BOARD_SKILLS = {"make_board", "style_board", "compose_board", "board_pictures"}


class Director:
    _board_only = False
    #: Pictures already on the canvas; a new board does not bring them again.
    seen: set = set()
    """Skills for the frequent requests, the agent for the rest.

    Args:
        llm: Text model.
        vlm: Callable returning the vision model (or ``None``).
        kg: Knowledge graph, for related houses.
        shopper: The shop (reads street photos for pictures, sizes for facts).
        reader: :class:`fg.brain.pictures.Reader`, words for pictures.
        context_builder: Grounding for the cards.
        make_agent: ``make_agent(**hooks)`` builds the fallback agent with the same hooks.
        emit: ``emit(kind, **data)`` sends an event to the canvas.
    """

    def __init__(self, llm: Any, *, vlm: Callable[[], Any] | None = None, kg: Any | None = None, shopper: Any | None = None,
                 reader: Any | None = None, context_builder: Any | None = None,
                 make_agent: Callable[..., Any] | None = None, emit: Emit | None = None) -> None:
        self.llm, self.kg, self.shopper, self.reader, self.context_builder = llm, kg, shopper, reader, context_builder
        self._vlm = vlm or (lambda: None)
        self._make_agent = make_agent
        self._emit = emit or (lambda kind, **d: None)
        self._stop = threading.Event()
        self.agent: Any | None = None
        self.items: dict[str, dict] = {}
        self.lang = "English"
        self.person = ""
        self.cards: list[dict] = []
        self.actions: list[dict] = []
        self.sources: list[str] = []

    # ---- control ------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()
        if self.agent is not None:
            self.agent.stop()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def emit(self, kind: str, **data: Any) -> None:
        if kind == "card":
            self.cards.append(data["card"])
        if kind == "action":
            self.actions.append(data["action"])
        self._emit(kind, **data)

    def visit(self, ref: str | None, text: str) -> None:
        self.emit("visit", target=ref, text=text)

    def t(self, en: str, ru: str) -> str:
        return ru if self.lang == "Russian" else en

    # ---- entry --------------------------------------------------------
    def run(self, message: str, *, board: list[dict], skill: str | None = None, target: str | None = None,
            context: str = "", history: list[dict] | None = None, person: str = "", budget: float | None = None,
            freedom: str = "balanced") -> AgentResult:
        """Runs one request. ``board`` items: ``ref, kind, text, images, selected, total, size_off, feeds``.

        ``freedom`` is how far the stylist may go beyond the ask: ``strict`` runs the skill and stops; ``balanced``
        lets the agent add one touch of its own after the creative skills; ``free`` after every skill, hands
        unrecognised requests straight to the agent, and lets it choose more freely (a higher temperature)."""
        self.freedom = freedom if freedom in TEMPERATURE else "balanced"
        self.items = {b["ref"]: b for b in board}
        self.board = board
        self.lang = language_of(message)
        self.person, self.budget = person, budget
        self.history = history or []
        skill = skill if skill in intent.SKILLS else intent.classify(message)
        if skill in (None, "brand") and board and not self.stopped and self.freedom != "free":
            self.emit("step", text=self.t("Working out what you need", "Понимаю, что нужно"))
            skill = intent.classify_llm(self.llm, message)
        ref = target if target in self.items else intent.target(skill or "", message, board)
        try:
            if skill == "critique":
                answer = self.critique(ref, message) if ref else self.t(
                    "There is nothing on the board to review yet: add an outfit, a look or a picture.",
                    "На доске пока нечего оценить: добавьте аутфит, образ или картинку.")
            elif skill == "style_board":
                answer = self.style_board(ref, message) if ref else self.t(
                    "There is no moodboard yet. Type “moodboard: …” or press Board.", "Мудборда пока нет. Напишите «moodboard: …» или нажмите Board.")
            elif skill == "make_board":
                answer = self.make_board(message)
            elif skill == "compose_board":
                answer = self.compose_board(ref, message) if ref else self.t(
                    "There is no moodboard to arrange yet.", "Пока нет мудборда, который можно разложить.")
            elif skill == "styling":
                answer = self.styling(message)
            elif skill == "board_pictures":
                answer = self.board_pictures(ref, message) if ref else self.t("There is no moodboard to add pictures to.", "Нет мудборда, куда добавить картинки.")
            elif skill == "trend":
                answer = self.trend(message)
            else:
                return self._agent(message, context, history or [], person)
        except Exception as exc:  # noqa: BLE001 — a model that did not answer ends the skill, not the server
            logger.exception("skill %s failed", skill)
            answer = self.t(f"That did not work: {exc}", f"Не получилось: {exc}")
        else:
            extra = self.flourish(skill, message, answer) if skill in FLOURISH[self.freedom] else ""
            if extra:
                answer = f"{answer}\n\n✦ {extra}"
        return AgentResult(answer, list(dict.fromkeys(self.sources)), 1, [f"skill:{skill}"], cards=self.cards, actions=self.actions)

    # ---- skills -------------------------------------------------------
    def critique(self, ref: str, ask: str) -> str:
        from fg.brain.critique import critique, outfit_facts
        from fg.brain.pictures import load
        item = self.items[ref]
        what = {"outfit": self.t("the outfit", "аутфит"), "moodboard": self.t("the moodboard", "мудборд")}.get(intent._kind(item), self.t("the look", "образ"))
        self.visit(ref, self.t(f"Looking at {what}", f"Смотрю на {what}"))
        images = [b for b in (load(s, self.shopper) for s in item.get("images", [])[:4]) if b]
        facts = outfit_facts(item, self.budget) if intent._kind(item) == "outfit" else []
        vlm = self._vlm() if images else None
        self.visit(ref, self.t("Thinking it over", "Обдумываю"))
        card = critique(item, images, vlm=vlm, llm=self.llm, person=self.person, ask=ask, lang=self.lang, facts=facts)
        self.emit("card", card=card)
        best = card["improve"][0]["change"] if card["improve"] else ""
        score = f"{card['score']}/10. " if card["score"] else ""
        return f"{score}{card['verdict']}" + (self.t(f" First thing I would change: {best}.", f" Первое, что я бы поменял: {best}.") if best else "")

    def board_words(self, item: dict) -> list[str]:
        if self.reader is None:
            return []
        try:
            return self.reader.words(item.get("images", []), self.shopper)
        except Exception as exc:  # noqa: BLE001
            logger.info("could not read the pictures (%s)", exc)
            return []

    def style_board(self, ref: str, ask: str) -> str:
        item = self.items[ref]
        self.visit(ref, self.t("Reading the moodboard", "Читаю мудборд"))
        words = self.board_words(item)
        houses = _houses(item.get("text", ""))
        self.visit(ref, self.t("Finding its direction", "Ищу направление"))
        lines = [f"The moodboard: {item.get('text', '')[:800]}"]
        if words:
            lines.append(f"What its pictures show (from an image encoder): {', '.join(words)}")
        if houses:
            lines.append(f"Runway houses on it: {', '.join(houses)}")
        if self.person:
            lines.append(f"For: {self.person}")
        lines.append(f"The request: {ask[:300]}")
        system = _DIRECTION + (f"\nWrite every text value in {self.lang}; keep the JSON keys in English." if self.lang != "English" else "")
        raw = self.llm.chat([Message("system", system), Message("user", "\n".join(lines))], temperature=0.5, max_tokens=700)
        d = _extract_json(raw) or {}
        mood = [str(m) for m in (d.get("mood") or words[:4])][:5]
        card = {"type": "direction", "target": ref, "name": str(d.get("name") or (words[0] if words else "A direction")),
                "summary": str(d.get("summary") or ""), "mood": mood, "palette": d.get("palette") or [],
                "pieces": [p for p in (d.get("pieces") or []) if isinstance(p, dict)][:6], "moves": [str(m) for m in (d.get("moves") or [])][:3],
                "add": [str(a) for a in (d.get("add") or [])][:2], "houses": houses or [str(h) for h in (d.get("houses") or [])][:3],
                "seen": words}
        card["text"] = f"{card['name']}: {card['summary']}"
        self.emit("card", card=card)
        did = [self.t(f"a direction, “{card['name']}”", f"направление «{card['name']}»")]
        if self.stopped:
            return self.t("Stopped.", "Остановлено.")
        self.visit(ref, self.t("Writing on the board", "Пишу на доске"))
        self.emit("action", action={"do": "note", "on": ref, "text": ", ".join(mood[:3])})
        if card["add"]:
            self.visit(ref, self.t("Finding what the board lacks", "Ищу, чего не хватает"))
            self.emit("action", action=_pin(ref, card["add"][0], 2,
                                            self.pick_pictures(card["add"][:1], f"{card['add'][0]}. {card['name']}: {', '.join(mood)}", per=2)))
            did.append(self.t(f"pictures of {card['add'][0]}", f"картинки: {card['add'][0]}"))
        paper = str(d.get("paper") or "").lower()
        self.visit(ref, self.t("Laying the board out", "Раскладываю доску"))
        self.emit("action", action={"do": "compose", "on": ref, "title": card["name"], "paper": paper if paper in _PAPERS else ""})
        did.append(self.t("the board laid out: edges, cut-outs, colours, a title", "доску в раскладке: края, вырезки, цвета, заголовок"))
        feeds = [r for r in item.get("feeds", []) if r in self.items]
        if feeds:
            self.visit(feeds[0], self.t("Leaning the outfit", "Поворачиваю аутфит"))
            self.emit("action", action={"do": "refine", "on": feeds[0], "text": ", ".join(mood[:3]), "change": {"mood": " ".join(mood[:3])}})
            did.append(self.t("its outfit leaning that way", "её аутфит в эту сторону"))
        house = card["houses"][0] if card["houses"] else None
        if house and self.kg is not None and not self.stopped and re.search(r"(?i)(info|related|history|about|who|lineage|расскаж|информац|истори|кто)", ask):
            self.emit("step", text=self.t(f"Looking up {house} in the graph", f"Ищу {house} в графе"))
            from fg.brain.cards import build_lineage_card
            lin = build_lineage_card(self.kg, house)
            if lin is not None:
                self.emit("card", card=lin)
                did.append(self.t(f"where {house} comes from", f"откуда {house}"))
        return self.t("Done: ", "Готово: ") + ", ".join(did) + "."

    def pick_pictures(self, queries: list[str], brief: str, per: int = 2) -> list[dict]:
        """Pictures for a board, chosen, not just found: for every search a handful of web results, then the image
        encoder checks each against the brief and the search, and only the ones that fit stay. Without an encoder
        the first results are taken."""
        from concurrent.futures import ThreadPoolExecutor

        from fg.tools.images import search_web
        queries = [q for q in queries if q][:5]
        if not queries:
            return []
        with ThreadPoolExecutor(4) as pool:
            found = list(pool.map(lambda q: search_web(q, 8) or [], queries))
        cands = [(qi, p) for qi, rows in enumerate(found)
                 for p in [r for r in rows if r.get("src") not in self.seen and r.get("thumb") not in self.seen][:6]]
        if not cands:
            return []
        self.emit("step", text=self.t("Checking which pictures fit", "Проверяю, какие картинки подходят"))
        scores = None
        if self.reader is not None:
            try:
                scores = self.reader.rank([p.get("thumb") or p["src"] for _, p in cands], brief, self.shopper)
            except Exception as exc:  # noqa: BLE001
                logger.info("could not rank the pictures (%s)", exc)
        out: list[dict] = []
        if scores is None:
            for qi in range(len(queries)):
                out += [p for q, p in cands if q == qi][:per]
            return out
        good = sorted(s for s in scores if s > -1)
        floor = good[len(good) // 3] if good else 0.0       # the weakest third does not make it
        for qi in range(len(queries)):
            mine = sorted(((s, p) for (q, p), s in zip(cands, scores) if q == qi and s >= floor), key=lambda x: -x[0])
            pool = [x for x in mine[: per * 2] if x[0] >= mine[0][0] - 0.02]   # among the near-equal best, not always the same
            pick = sorted(random.sample(range(len(pool)), min(per, len(pool))))
            out += [dict(pool[i][1], fit=round(pool[i][0], 3)) for i in pick]
        return _unique(out)

    def make_board(self, message: str) -> str:
        """A new moodboard from a brief, planned, gathered, checked and laid out.

        1. The brief is read: which house, which years, what the mood is made of (the language model, helped by
           the house found in the text and what the graph knows about it).
        2. Runway looks of that house and period from the archive, spread over the seasons.
        3. Associative pictures from the web, kept only when the image encoder finds them close to the brief.
        4. Words and colours, then the board is laid out by hand on the canvas."""
        brief = re.sub(r"(?i)^\s*(mood\s?board|мудборд)\s*:\s*", "", message).strip() or message
        self.emit("step", text=self.t("Reading the brief", "Читаю бриф"))
        house = self.shopper.find_house(brief) if self.shopper is not None and getattr(self.shopper, "archive", None) is not None else None
        facts = ""
        if house and self.kg is not None:
            try:
                facts = "; ".join(self.kg.facts_as_text(house, limit=12))
            except Exception:  # noqa: BLE001
                facts = ""
        lines = [f"Brief: {brief}"] + ([f"House in the archive: {house}"] if house else []) + ([f"From the knowledge graph: {facts[:700]}"] if facts else [])
        system = _PLAN + (f"\nWrite title and words in {self.lang}; keep the keys and the searches in English." if self.lang != "English" else "")
        raw = self.llm.chat([Message("system", system), Message("user", "\n".join(lines))], temperature=0.6, max_tokens=500)
        plan = _extract_json(raw) or {}
        if not house and plan.get("house") and self.shopper is not None and getattr(self.shopper, "archive", None) is not None:
            house = self.shopper.find_house(str(plan["house"]))
        years = plan.get("years") if isinstance(plan.get("years"), list) and len(plan.get("years") or []) == 2 else None
        try:
            years = [int(years[0]), int(years[1])] if years else None
        except (TypeError, ValueError):
            years = None
        pictures: list[dict] = []
        if self.shopper is not None and getattr(self.shopper, "archive", None) is not None:
            label = (house or "").title() + (f", {years[0]}–{years[1]}" if years else "")
            self.emit("step", text=self.t(f"Going through the runway archive{': ' + label if label else ''}",
                                          f"Листаю архив показов{': ' + label if label else ''}"))
            n = _count(brief, plan.get("looks"), 6 if house else 3)
            if house and n:
                shows = [str(s) for s in (plan.get("shows") or []) if str(s).strip()][:12]
                avoid = {int(m) for s in self.seen for m in re.findall(r"/shop/runway/(\d+)", str(s))}
                pictures += self.shopper.archive_looks(house, years, str(plan.get("runway") or ""), n=n, shows=shows, avoid=avoid)
            elif plan.get("runway") and n:
                pictures += [dict(kind="look", **x) for x in self.shopper.library(str(plan["runway"]), None, n)]
        assoc = [str(a) for a in (plan.get("associations") or []) if str(a).strip()][:6]
        if assoc and not self.stopped:
            self.emit("step", text=self.t(f"Searching: {', '.join(assoc)}", f"Ищу: {', '.join(assoc)}"))
            # judged without the house's name: the encoder reads text, and a poster that says "McQueen" is no mood picture
            plain = re.sub(r"(?i)\b(" + "|".join(map(re.escape, house.split())) + r")\b", "", brief) if house else brief
            mood = ", ".join(str(w) for w in (plan.get("words") or [])[:3])
            pictures += self.pick_pictures(assoc, f"{plain}. {plan.get('runway') or ''}. {mood}", per=1 if len(pictures) >= 10 else 2 if len(pictures) >= 4 else 3)
        if not pictures:
            return self.t("I could not find pictures for that brief. Try other words.", "Не нашёл картинок под этот бриф. Попробуйте другие слова.")
        if not self.stopped:
            pictures, checked = self.review_board(brief, _unique(pictures)[:MAX_PICTURES])
        else:
            checked = ""
        palette = [c for c in (plan.get("palette") or []) if isinstance(c, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", c)][:5]
        words = [str(w) for w in (plan.get("words") or [])][:3]
        title = str(plan.get("title") or brief)[:48]
        paper = str(plan.get("paper") or "").lower()
        self.emit("step", text=self.t("Laying the board out", "Раскладываю доску"))
        pictures = _unique(pictures)
        self.emit("action", action={"do": "board", "title": title, "pictures": pictures[:MAX_PICTURES], "words": words, "palette": palette,
                                    "paper": paper if paper in _PAPERS else ""})
        looks = sum(p.get("kind") == "look" for p in pictures[:MAX_PICTURES])
        bits = []
        if looks:
            bits.append(self.t(f"{looks} runway looks" + (f" from {house.title()}" if house else "") + (f", {years[0]}–{years[1]}" if years else ""),
                               f"{looks} образов с показов" + (f" {house.title()}" if house else "") + (f", {years[0]}–{years[1]}" if years else "")))
        if len(pictures[:MAX_PICTURES]) > looks:
            rest = len(pictures[:MAX_PICTURES]) - looks
            bits.append(self.t(f"{rest} pictures of {', '.join(assoc)}", f"{rest} картинок: {', '.join(assoc)}"))
        return self.t(f"“{title}”: ", f"«{title}»: ") + "; ".join(bits) + self.t(
            ". Pictures that did not fit the brief were left out.", ". Картинки, которые не подошли к брифу, отброшены.") + (f" {checked}" if checked else "")

    def review_board(self, brief: str, pictures: list[dict]) -> tuple[list[dict], str]:
        """The stylist looks over its own board before laying it out, and fixes it once.

        A contact sheet of the numbered pictures goes to the vision model with the brief; it names the pictures that do
        not belong and one search for what is missing. Those are dropped (runway looks of the house only if most of the
        board would survive), the missing search is gathered and checked like the rest. Without a vision model the
        board is left as it is. Returns the pictures and a sentence on what changed (empty when nothing did)."""
        vlm = self._vlm()
        if vlm is None or len(pictures) < 3:
            return pictures, ""
        from fg.brain.pictures import contact_sheet
        self.emit("step", text=self.t("Looking over the board before laying it out", "Проверяю доску, прежде чем раскладывать"))
        read: list[int] = []
        sheet = contact_sheet([p.get("thumb") or p.get("src") or p.get("image") for p in pictures], self.shopper, read=read)
        if sheet is None:
            return pictures, ""
        unreadable = {i for i in range(len(pictures)) if i not in read and pictures[i].get("kind") != "look"}
        from fg.llm.base import encode_image
        try:
            raw = vlm.chat([Message("user", _REVIEW.format(brief=brief[:300]), images=[encode_image(sheet)])], temperature=0.2, max_tokens=200)
        except Exception as exc:  # noqa: BLE001 — a review that cannot run leaves the board as found
            logger.info("board review failed (%s)", exc)
            return pictures, ""
        d = _extract_json(raw) or {}
        off = set()
        for x in d.get("off") or []:
            try:
                off.add(int(x) - 1)
            except (TypeError, ValueError):
                continue
        off = {i for i in off if 0 <= i < len(pictures)}
        if len(off) > len(pictures) // 2:                # it disliked most of it: trust the archive looks, drop the rest
            off = {i for i in off if pictures[i].get("kind") != "look"}
        off |= unreadable                                # a picture that does not open is a blank card on the board
        kept = [p for i, p in enumerate(pictures) if i not in off]
        missing = str(d.get("missing") or "").strip()
        added: list[dict] = []
        if missing and not self.stopped:
            self.emit("step", text=self.t(f"Adding what it lacks: {missing}", f"Добавляю недостающее: {missing}"))
            added = self.pick_pictures([missing], f"{brief}. {missing}", per=2)
        if not off and not added:
            return pictures, self.t("I checked the board and kept it as it was.", "Проверил доску — оставил как есть.")
        parts = []
        if off:
            parts.append(self.t(f"dropped {len(off)} that did not belong", f"убрал {len(off)} лишних"))
        if added:
            parts.append(self.t(f"added {len(added)} of {missing}", f"добавил {len(added)}: {missing}"))
        return kept + added, self.t("Before laying it out I checked it: ", "Перед раскладкой проверил: ") + ", ".join(parts) + "."

    def compose_board(self, ref: str, ask: str = "") -> str:
        """Only the layout: the front end lays the board out like a hand-made collage (frames, tape, torn edges,
        a cut-out, a cropped detail, layers, colour chips, a headline). The model names it and picks the paper."""
        item = self.items[ref]
        self.visit(ref, self.t("Looking at the pictures", "Смотрю на картинки"))
        words = self.board_words(item)
        title, paper = _name(item), ""
        try:
            raw = self.llm.chat([Message("system", _LAYOUT + (f" Write the title in {self.lang}." if self.lang != "English" else "")),
                                 Message("user", f"The board: {item.get('text', '')[:500]}\nIts pictures show: {', '.join(words) or 'unknown'}")],
                                temperature=0.6, max_tokens=80)
            d = _extract_json(raw) or {}
            title = title or str(d.get("title") or "").strip()[:40]
            paper = str(d.get("paper") or "").lower()
        except Exception as exc:  # noqa: BLE001 — the layout works without a title
            logger.info("no title from the model (%s)", exc)
        self.visit(ref, self.t("Laying the board out", "Раскладываю доску"))
        self.emit("action", action={"do": "compose", "on": ref, "title": title or (words[0] if words else ""),
                                    "paper": paper if paper in _PAPERS else ""})
        return self.t("Laid the board out: frames and tape, a cut-out, a detail, its colours and a title. "
                      "Press Undo to go back, or ask again for another layout.",
                      "Разложил доску: рамки и скотч, вырезка, деталь крупно, цвета и заголовок. "
                      "Undo вернёт как было, повторный запрос даст другую раскладку.")

    def styling(self, message: str) -> str:
        """Outfit ideas for an occasion, a place or a piece: a styling card for exactly what was asked."""
        from fg.brain.cards import build_style_card
        self.emit("step", text=self.t("Putting looks together", "Собираю образы"))
        frame = next((b for b in reversed(self.board) if intent._kind(b) == "moodboard"), None)
        request = message
        if frame and re.search(r"(?i)(board|мудборд|доск)", message):
            words = self.board_words(frame)
            self.visit(frame["ref"], self.t("Reading the moodboard", "Читаю мудборд"))
            request += f"\nIn the mood of this moodboard: {', '.join(words) or frame.get('text', '')[:300]}"
        try:
            card = build_style_card(self.llm, request, self.context_builder, lang=self.lang, person=self.person)
        except ValueError:
            return self.t("The looks came out garbled; ask again.", "Образы вышли сломанными; спроси ещё раз.")
        self.emit("card", card=card)
        names = [o.get("name", "") for o in card.get("outfits", []) if isinstance(o, dict)]
        n = len(names)
        ru = "образ" if n % 10 == 1 and n % 100 != 11 else "образа" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "образов"
        return (self.t(f"{n} look{'s' if n != 1 else ''}: {', '.join(names)}. ", f"{n} {ru}: {', '.join(names)}. ") if names else "") + self.t(
            "Press Shop these pieces to see them in stock.", "Кнопка Shop these pieces покажет эти вещи в магазинах.")

    def board_pictures(self, ref: str, message: str = "") -> str:
        item = self.items[ref]
        named = re.search(r"(?i)\b(?:pictures?|images?|photos?|картин\w*|фото\w*|изображен\w*)\s+(?:of|with|про|с)\s+(.+?)"
                          r"(?:\s+(?:to|on|onto|for|на|к|в)\s+(?:my\s+|мой\s+|моём\s+)?(?:mood\s?board|board|мудборд\w*|доск\w*)|[.!?]*$)", message)
        if named:                                       # "add pictures of sea fog to my board": what they named
            q = named[1].strip()
            self.visit(ref, self.t(f"Pinning pictures of {q}", f"Прикрепляю картинки: {q}"))
            self.emit("action", action=_pin(ref, q, 3, self.pick_pictures([q], q, per=3)))
            return self.t(f"Pinned pictures of {q} on the board.", f"Прикрепил картинки на доску: {q}.")
        self.visit(ref, self.t("Reading the moodboard", "Читаю мудборд"))
        words = self.board_words(item)
        q = " ".join(words[:3]) or " ".join(_houses(item.get("text", ""))[:2]) or _name(item) or "editorial fashion"
        self.visit(ref, self.t(f"Pinning pictures of {q}", f"Прикрепляю картинки: {q}"))
        self.emit("action", action=_pin(ref, q, 3, self.pick_pictures([q], f"{q}. {item.get('text', '')[:200]}", per=3)))
        return self.t(f"Pinned pictures of {q} on the board.", f"Прикрепил картинки на доску: {q}.")

    def trend(self, message: str) -> str:
        from fg.brain.cards import build_trend_card
        topic = re.sub(r"(?i)\b(what('?s| is)|whats|is|are|trending|trends?|now|today|currently|in fashion|"
                       r"что|сейчас|в тренде|тренд\w*|в моде|сегодня)\b", " ", message).strip(" ?.!") or "fashion"
        frame = next((b for b in reversed(self.board) if intent._kind(b) == "moodboard"), None)
        if frame and re.search(r"(?i)(board|мудборд|доск|fits?|подходит)", message):
            words = self.board_words(frame)
            if words:
                self.visit(frame["ref"], self.t("Reading the moodboard", "Читаю мудборд"))
                topic = " ".join(words[:2])
        self.emit("step", text=self.t(f"Searching the web for {topic}", f"Ищу в вебе: {topic}"))
        from fg.tools.web_search import web_search
        found = web_search(f"{topic} trend 2026", 5) or []
        self.sources += [r["url"] for r in found if r.get("url")]
        self.emit("step", text=self.t("Weighing the trend", "Взвешиваю тренд"))
        try:
            card = build_trend_card(self.llm, topic, self.context_builder, lang=self.lang,
                                    findings="\n".join(f"- {r['title']}: {r['snippet'][:180]}" for r in found[:6]), n_sources=len(found))
        except ValueError:
            return self.t("The trend card came out garbled; ask again.", "Карточка тренда вышла сломанной; спроси ещё раз.")
        card["sources"] = [r["url"] for r in found[:5] if r.get("url")]
        self.emit("card", card=card)
        return str(card.get("verdict") or card.get("text") or "")

    # ---- a touch of its own -------------------------------------------
    def flourish(self, skill: str, message: str, done: str) -> str:
        """After a skill, the agent may add one idea of its own (a styling riff, a note, pictures, a house's story).
        Short: two steps at most. Returns its sentence, or "" when it had nothing to add."""
        if self._make_agent is None or self.stopped:
            return ""
        self.emit("step", text=self.t("An idea of my own…", "Своя идея…"))
        try:
            self._board_only = skill in _BOARD_SKILLS            # a moodboard's flourish stays on the board: no extra card
            res = self._agent(_FLOURISH.format(done=done[:400], ask=message[:200]), "", self.history, self.person, max_steps=2)
        except Exception as exc:  # noqa: BLE001 — a flourish is a bonus, never a failure
            logger.info("no flourish (%s)", exc)
            return ""
        finally:
            self._board_only = False
        text = (res.answer or "").strip()
        return "" if not text or re.search(r"(?i)nothing to add|нечего добавить", text) or text == "Stopped." else text

    # ---- the agent, for everything else --------------------------------
    def _agent(self, message: str, context: str, history: list[dict], person: str, max_steps: int | None = None) -> AgentResult:
        if self._make_agent is None:
            return AgentResult(self.t("I can not answer that here.", "Здесь я не могу на это ответить."))
        extra = {"max_steps": max_steps} if max_steps else {}
        self.agent = self._make_agent(on_step=lambda m: self._emit("step", text=m),
                                      on_card=lambda c: None if self._board_only else self.emit("card", card=c),
                                      on_action=lambda a: self.emit("action", action=a),
                                      on_visit=lambda r, txt: self._emit("visit", target=r, text=txt),
                                      temperature=TEMPERATURE.get(getattr(self, "freedom", "balanced"), 0.45), **extra)
        self.agent.canvas = self
        if self.stopped:
            self.agent.stop()
        board_text = "\n".join(f"#{b['ref']} ({b.get('kind', '')}) {b.get('text', '')[:320]}" for b in self.board[-30:])
        return self.agent.run(message, context=context, board=board_text, history=history, person=person)

    # ---- what the agent may ask the canvas -----------------------------
    def look(self, ref: str) -> str:
        """The agent's ``look[#n]``: what a canvas thing is and what its pictures show."""
        item = self.items.get(ref)
        if item is None:
            return f"There is no #{ref} on the canvas."
        self.visit(ref, self.t("Looking closer", "Смотрю ближе"))
        words = self.board_words(item)
        return f"#{ref} ({item.get('kind', '')}): {item.get('text', '')[:600]}" + (
            f"\nIts pictures show: {', '.join(words)}." if words else "")

    def review(self, ref: str, ask: str = "") -> str:
        """The agent's ``review[#n]``: a critique card, and its gist for the agent."""
        if ref not in self.items:
            return f"There is no #{ref} on the canvas."
        return self.critique(ref, ask)


#: The most pictures one board gets (more stops reading as a mood).
MAX_PICTURES = 18
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "ten": 10, "twelve": 12, "dozen": 12,
            "один": 1, "одного": 1, "два": 2, "двух": 2, "три": 3, "трёх": 3, "трех": 3, "четыре": 4, "пять": 5, "шесть": 6,
            "восемь": 8, "десять": 10, "двенадцать": 12, "дюжин": 12}


def _unique(pictures: list[dict]) -> list[dict]:
    """Each picture once: two searches can find the same one, and the archive the same look."""
    seen, out = set(), []
    for p in pictures:
        key = p.get("look") if p.get("look") is not None else p.get("src") or p.get("image") or p.get("title")
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _count(brief: str, planned: object, default: int) -> int:
    """How many runway looks: a number the brief says ("12 looks", "три образа") wins, else the plan's, else a default."""
    m = re.search(r"(?i)\b(\d{1,2}|" + "|".join(_NUMBERS) + r")\w*\s+(runway\s+)?(looks?|образ\w*|лук\w*|выход\w*|show\w*)", brief)
    if m:
        w = m[1].lower()
        n = int(w) if w.isdigit() else next(v for k, v in _NUMBERS.items() if w.startswith(k))
        return max(0, min(12, n))
    try:
        return max(0, min(12, int(planned)))           # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _pin(ref: str, q: str, n: int, pictures: list[dict]) -> dict:
    """A pin action: with the pictures the director chose, or (when the web search found none) just the search,
    so the canvas looks in its own sources (runway, street, art)."""
    return {"do": "pin", "on": ref, "q": q, "n": n, **({"pictures": pictures} if pictures else {})}


def _houses(text: str) -> list[str]:
    """Runway houses named on a board ("runway look: Yohji Yamamoto — Fall 2019 …"), most frequent first."""
    found = re.findall(r"runway look:\s*([^—;,\d]+?)\s*(?:—|-|\d)", text)
    seen: dict[str, int] = {}
    for h in found:
        h = h.strip()
        if 2 < len(h) < 40:
            seen[h] = seen.get(h, 0) + 1
    return [h for h, _ in sorted(seen.items(), key=lambda x: -x[1])]


def _name(item: dict) -> str:
    m = re.search(r'moodboard "([^"]+)"', item.get("text", ""))
    return m[1] if m and m[1] != "untitled" else ""
