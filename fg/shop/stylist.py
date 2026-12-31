"""The shop's stylist: turns a request, a photo, a house or a single garment into things to buy.

Everything that dresses a person goes through one path: *a real look → what is worn in each slot →
the closest products in stock → the best combination the budget allows*. Only the way the look is
found differs (your photo, a house's typical recent look, a runway look that wears something like
the piece you picked). Every answer is a plain dict the canvas draws as a card.
"""
from __future__ import annotations

import io
import logging
import re
from collections.abc import Callable, Collection, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from fg import profile as _profile
from fg.config import settings
from fg.kg.schema import canonical_entity
from fg.shop.catalog import Catalog
from fg.shop.crops import crop_weight
from fg.shop.heads import unit
from fg.shop.looks import LookArchive, house_label
from fg.shop.query import ShopQuery, english, parse
from fg.shop.street import StreetPhotos
from fg.shop.taste import Taste
from fg.shop.vocab import KIND_WORDS, SLOT_OF, SLOTS, colour_name, colour_of, first_kind

logger: logging.Logger = logging.getLogger(__name__)

OPTIONS = 8             # alternatives offered per slot
SAME_LOOKING = 0.965    # two results closer than this are the same garment in another listing
SLOT_WORD = {"outer": "Outerwear", "top": "Top", "bottom": "Bottom", "dress": "Dress", "shoes": "Shoes",
             "bag": "Bag", "hat": "Hat"}
#: Garment words narrower than the radar's category: they have to steer the ranking as well.
NARROW = {"loafers", "sandals", "heels", "blazer", "bomber jacket", "puffer jacket", "trench coat", "polo shirt",
          "cardigan", "sweatshirt", "beanie", "cap", "backpack", "tote bag"}
#: Slots given up first when the budget is too small.
DROP_ORDER = ("hat", "bag", "outer")


#: How much a garment loses in a ranking when its shop lists no sizes and the person gave theirs.
SIZE_UNKNOWN = 0.35


class Shopper:
    """Search and styling over the live catalogue.

    Args:
        catalog: The product catalogue.
        archive: Runway references (needed for ``spirit`` and ``around``).
        kg: Knowledge graph, for one line of background per brand.
        embedder: Zero-argument callable returning the ``FashionEmbedder`` (or ``None``); called on the
            first text query, so nothing heavy loads before it is needed.
        taste: Personal votes, if they should influence the ranking.
    """

    def __init__(self, catalog: Catalog, archive: LookArchive | None = None, kg: Any | None = None,
                 embedder: Callable[[], Any] | None = None, taste: Taste | None = None,
                 segmenter: Callable[[], Any] | None = None, profile: Callable[[], dict] | None = None) -> None:
        self.catalog, self.archive, self.kg, self.taste = catalog, archive, kg, taste
        self._embedder = embedder or (lambda: None)
        self.segmenter = segmenter
        self._concepts = _Concepts(catalog, archive)
        self._profile = profile or _profile.load          # sizes, default gender and budget of the person
        self._marks: tuple[Any, np.ndarray | None] = (None, None)

    @property
    def ready(self) -> bool:
        return self.catalog.ready

    # ------------------------------------------------------------------
    # One entry for free text
    # ------------------------------------------------------------------
    def ask(self, text: str, **over: Any) -> dict:
        """Answers a free-text request with the fitting kind of card. ``over`` overrides parsed
        filters (``gender=…``, ``max_price=…``)."""
        self.catalog.refresh()
        q = self.parse(text, **over)
        me = self._profile()
        if (q.outfit or (q.house and not q.kind)) and not q.max_price and me.get("budget"):
            q.max_price = float(me["budget"])          # the person's usual budget, unless they named one
        if q.outfit and self.archive is not None and q.brand in self.archive.houses:
            q.house = q.brand                      # "a Prada outfit" and "an outfit like Prada" ask for the same
        if q.house and not q.kind:
            card = self.spirit(q.house, budget=q.max_price, gender=q.gender)
        elif q.outfit and self.archive is not None:
            card = self.outfit(q)
        else:
            card = self.search(q)
        # the request travels with the card, so "make it cheaper" has something to change
        return dict(card, request=text, text=f'[shop request: "{text}"] {card["text"]}')

    def parse(self, text: str, **over: Any) -> ShopQuery:
        """:func:`fg.shop.query.parse` with the brands in stock and the houses in the archive."""
        q = parse(text, self.catalog.brands, self.archive.houses if self.archive else ())
        for k, v in over.items():
            if v is not None:
                setattr(q, k, v)
        return q

    def vote(self, item_id: int, value: int) -> dict:
        """Remembers a like or a dislike; later results lean on it."""
        if self.taste is None:
            return dict(ok=False)
        i = self._row(item_id)
        it = self.catalog.items[i]
        self.taste.vote(it.id, value, self.catalog.vectors[i], f"{it.brand} {it.title}")
        return dict(ok=True, votes=len(self.taste.votes()))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(self, q: ShopQuery | str, n: int = 8) -> dict:
        """The best matching garments for a text request."""
        c = self.catalog
        if isinstance(q, str):
            q = self.parse(q)
        if not (q.text or q.kind or q.brand or q.house or q.colour or q.min_discount or q.max_price):
            return self._grid(q.raw.strip() or "Shop", [], note="Name a piece, a brand or a house — and a budget.")
        q.gender = q.gender or self._profile().get("gender")
        ok = self._allowed(q.gender)
        if q.kind:
            ok &= c.kind == q.kind
        if q.brand:
            ok &= np.char.startswith(c.brand_key, q.brand)
        if q.max_price:
            ok &= c.price <= q.max_price
        if q.min_price:
            ok &= c.price >= q.min_price
        if q.min_discount:
            ok &= c.discount >= q.min_discount
        other = ""
        if q.colour and (hit := ok & (c.colour == q.colour)).any():
            ok = hit
        elif q.colour:
            other = f"None in {q.colour}; the closest in other colours."
        idx = np.where(ok)[0]
        head = q.raw or q.text
        if not len(idx):
            return self._grid(head, [], note=self._why_empty(q))
        score, how = self._text_scores(q, idx)
        if q.house and self.archive is not None:
            look = self._typical(q.house, q.gender)
            slot = SLOT_OF.get(q.kind or "")
            if look is not None and slot:
                own = self.catalog.brand_key[idx] == q.house
                query = c.heads.translate(self.archive.V[look], slot, "runway")
                score = _z(c.heads.in_slot(c.vectors[idx], slot) @ query) + _z(score) - 9.0 * own
                how = f"in the spirit of {house_label(q.house)}"
        order = self._ranked(idx, score, n)
        return self._grid(head, order, note=other or how)

    def _text_scores(self, q: ShopQuery, idx: np.ndarray) -> tuple[np.ndarray, str]:
        """Meaning (image–text encoder) plus literal words; words alone if there is no encoder."""
        c = self.catalog
        text = english(q)
        words = [w for w in re.findall(r"[a-z0-9]{3,}", q.text.lower())
                 if not first_kind(w) and not colour_of(w)]
        lit = np.zeros(len(idx), np.float32)
        if words:
            for r, i in enumerate(idx.tolist()):
                t = c.items[i].title.lower()
                lit[r] = sum(w in t for w in words) / len(words)
        # colour, brand and garment are filters already; only a description needs the encoder
        described = q.word in NARROW or bool(set(re.findall(r"[a-z-]{3,}", text.lower())) - {
            q.colour, q.word, *(q.word or "").split(), *(q.brand or "").split()} - _KIND_NAMES)
        emb = self._embedder() if described else None
        if emb is not None:
            return _z(c.vectors[idx] @ emb.encode_texts([text])[0]) + 1.5 * lit, ""
        known = _known_words(text) if described else None
        if known is not None:
            return _z(c.vectors[idx] @ known) + 1.5 * lit, ""
        return 3 * lit + c.discount[idx], ""          # nothing to rank by: clear discounts first

    def similar(self, item_id: int, cheaper: bool = False, n: int = 8) -> dict:
        """Garments that look like a given one; ``cheaper`` asks for at most 80% of its price."""
        c = self.catalog
        i = self._row(item_id)
        it, slot = c.items[i], c.items[i].slot
        ok = self._allowed(it.gender if it.gender != "unisex" else None)
        ok &= (c.slot == slot) if slot else (c.kind == (it.kind or ""))
        if cheaper:
            ok &= c.price <= 0.8 * it.price
        ok[i] = False
        idx = np.where(ok)[0]
        P = c.heads.in_slot(c.vectors, slot or "") if c.heads else c.vectors
        order = self._ranked(idx, _z(P[idx] @ P[i]), n, anchor=i)
        what = "Same idea for less" if cheaper else "More like this"
        return self._grid(f"{what}: {it.brand} {it.title}", order,
                          note=f"under {_eur(0.8 * it.price)}" if cheaper else "")

    # ------------------------------------------------------------------
    # Whole looks
    # ------------------------------------------------------------------
    def shop_look(self, look: np.ndarray, *, domain: str = "photo", more: Sequence[tuple[np.ndarray, str]] = (), budget: float | None = None,
                  gender: str | None = None, slots: Sequence[str] | None = None,
                  crops: dict[str, np.ndarray] | None = None, keep: int | None = None,
                  pins: Sequence[int] = (), without: Sequence[str] = (), colours: dict[str, str] | None = None,
                  mood: str = "", avoid: str = "", air: Sequence[np.ndarray] = (), palette: dict[str, float] | None = None,
                  avoid_brand: str | None = None, title: str = "Shop the look",
                  reference: dict | None = None) -> dict:
        """Dresses someone in the products closest to a look.

        Args:
            look: Embedding of the whole photo.
            domain: ``"photo"`` for people's photos, ``"runway"`` for archive looks.
            more: Further ``(look, domain)`` pairs; each slot is then searched halfway between all of them.
            budget: Total in EUR; ``None`` = no limit.
            gender: ``men`` / ``women``; read from the look if not given.
            slots: What to buy; read from the look if not given.
            crops: Optional embeddings of the segmented garments, by slot.
            keep: Row of the product the outfit is built around (fills its slot).
            pins: Rows the person chose along the way; they stay when the rest is fitted again.
            without: Slots to leave out.
            colours: Wanted colour by slot; ``"all"`` is for every slot.
            mood: Words to lean towards ("warmer", "minimalist"); ``avoid`` leans away from its words.
            air: Pictures that are not outfits (a street, a painting): only their feeling counts.
            palette: Basic colours to prefer, with a weight from 0 to 1. A preference, unlike ``colours``.
            avoid_brand: Canonical brand key to leave out.
        """
        c, h = self.catalog, self.catalog.heads
        if h is None:
            return self._grid(title, [], note="Train the shop heads first: python -m fg.shop.heads train")
        looks = [(look, domain), *more]
        gender = gender or self._profile().get("gender") or h.look_gender(look)[0]
        marks = self._size_marks()
        if slots is None:
            seen = [self._slots_in(v, d) for v, d in looks]
            slots = [s for s in SLOTS if sum(s in x for x in seen) * 2 >= len(seen)]
            if "dress" in slots and "bottom" in slots:         # a tie between a dress and separates
                slots = [s for s in slots if s not in ("top", "bottom")]
        fixed = {c.items[i].slot: i for i in (*pins, *((keep,) if keep is not None else ())) if c.items[i].slot}
        if "dress" in fixed:
            slots = [s for s in slots if s not in ("top", "bottom")]
        elif fixed.keys() & {"top", "bottom"}:
            slots = [*(s for s in slots if s != "dress"), "top", "bottom"]
        slots = [s for s in dict.fromkeys(slots) if s not in without]
        fixed = {s: i for s, i in fixed.items() if s not in without}
        money = budget - sum(float(c.price[i]) for i in fixed.values()) if budget else None

        allowed = self._allowed(gender)
        if avoid_brand:
            allowed &= ~np.char.startswith(c.brand_key, avoid_brand)
        lean = [(sign * 0.8, v) for sign, words in ((1, mood), (-1, avoid)) if words
                and (v := self._words_vector(words)) is not None]
        if air:
            lean.append((0.6, unit(sum(unit(v - h.a["photo_mean"]) for v in air))))
        plan = self._colour_plan(looks, slots, palette)
        missing = []
        pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for s in slots:
            idx = np.where(allowed & (c.slot == s))[0]
            want = (colours or {}).get(s) or (colours or {}).get("all")
            if want and len(idx):
                hit = idx[c.colour[idx] == want]
                if len(hit):
                    idx = hit
                else:
                    missing.append(f"no {want} {SLOT_WORD[s].lower()} in stock")
            if marks is not None and len(idx):              # never offer what is sold out in the person's size
                if (marks[idx] >= 0).any():
                    idx = idx[marks[idx] >= 0]
                else:
                    missing.append(f"no {SLOT_WORD[s].lower()} in your size")
            if not len(idx):
                continue
            q = unit(sum(h.translate(v, s, d) for v, d in looks))
            if crops and s in crops:
                q = unit(q + crop_weight() * h.centre(crops[s], domain))
            score = _z(h.in_slot(c.vectors[idx], s) @ q)
            if self.taste is not None:
                score = score + self.taste.scores(c.vectors[idx])
            if marks is not None:
                score = score - SIZE_UNKNOWN * (marks[idx] == 0)
            for weight, v in lean:
                score = score + weight * _z(c.vectors[idx] @ v)
            if s in plan:
                score = score + np.array([plan[s].get(x, plan[s][""]) for x in c.colour[idx]], np.float32)
            order = np.argsort(-score)
            pools[s] = (idx[order], score[order])
        open_slots = {s: p for s, p in pools.items() if s not in fixed}
        chosen, dropped = self._afford(open_slots, money) if money is None or money > 0 else ({}, list(open_slots))
        chosen = self._one_shade({**fixed, **chosen}, open_slots, budget)

        out = []
        spent = sum(float(c.price[i]) for i in chosen.values())
        for s in sorted(chosen, key=SLOTS.index):
            i = chosen[s]
            room = None if budget is None else budget - spent + float(c.price[i])
            opts = [i] if i == keep or s not in pools else self._options(pools[s], i, room)
            out.append(dict(slot=s, label=SLOT_WORD[s], kept=i == keep, options=self._cards(opts, look, domain)))
        total = sum(o["options"][0]["price"] for o in out)
        was = sum(o["options"][0]["old"] or o["options"][0]["price"] for o in out)
        note = ""
        if not out:
            note = "Nothing in stock fits this budget." if budget else "Nothing in stock fits this look."
        elif dropped:
            note = "Left out to stay within budget: " + ", ".join(SLOT_WORD[s].lower() for s in dropped) + "."
        if missing:
            note = f"{note} {'; '.join(missing).capitalize()}.".strip()
        line = "; ".join(f"{o['label']}: {o['options'][0]['brand']} {o['options'][0]['title']} "
                         f"({o['options'][0]['price']} €)" for o in out)
        return dict(type="outfit", title=title, reference=reference, slots=out, budget=budget, total=total, was=was,
                    gender=gender, note=note, as_of=c.as_of,
                    text=f"{title}. {line}. Total {total} €." if out else f"{title}. {note}")

    def make(self, recipe: dict) -> dict:
        """Fits an outfit from its recipe. Every outfit card carries the recipe it was made from, so a new
        budget, a colour or "another look" is the same call with one value changed.

        The start is one of ``look`` (a runway look), ``item_id`` (a garment to build around), ``pieces``
        (a styling card), ``house`` or ``query``, or what is on a moodboard: ``looks, items, words, street,
        palette, tones`` (:meth:`blend`); ``variant`` moves on to the next look. The rest is passed to :meth:`shop_look`: ``budget, gender, pins, without, colours, mood, avoid``."""
        r = {k: v for k, v in recipe.items() if v not in (None, "", [], {}, 0)}
        fit = {k: r[k] for k in ("budget", "gender", "without", "colours", "mood", "avoid") if k in r}
        fit["pins"] = [self.catalog.by_id[i] for i in r.get("pins", []) if i in self.catalog.by_id]
        variant = int(r.get("variant", 0))
        board = {k: r[k] for k in ("looks", "items", "words", "street", "palette", "tones") if k in r}
        if board:
            card = self.blend(**board, **fit)
        elif "pieces" in r:
            card = self.pieces(r["pieces"], budget=r.get("budget"), gender=r.get("gender"),
                               title=r.get("title") or "Shop these pieces")
        elif "item_id" in r:
            card = self.around(r["item_id"], variant=variant, **fit)
        elif recipe.get("look") is not None and self.archive is not None:
            card = self.wear(int(recipe["look"]), **fit)
        elif "house" in r:
            card = self.spirit(r["house"], variant=variant, **fit)
        else:
            card = self.outfit(self.parse(r.get("query", "")), variant, **fit)
        return dict(card, recipe=dict(r, variant=variant)) if card["type"] == "outfit" else card

    def wear(self, look: int, *, title: str = "", **fit: Any) -> dict:
        """One runway look, bought from other labels."""
        if self.archive is None or not 0 <= look < len(self.archive.V):
            raise KeyError("No such look.")
        house = str(self.archive.key[look])
        fit["gender"] = fit.get("gender") or self._profile().get("gender") or str(self.archive.gender[look])
        fit.setdefault("avoid_brand", house)
        return dict(self.shop_look(self.archive.V[look], domain="runway", reference=self.reference(look),
                                   title=title or f"In the spirit of {house_label(house)}", **fit),
                    recipe=dict(look=look, budget=fit.get("budget"), gender=fit["gender"]))

    def blend(self, looks: Sequence[int] = (), items: Sequence[int] = (), photos: Sequence[np.ndarray] = (),
              words: str = "", street: Sequence[int] = (), moods: Sequence[np.ndarray] = (),
              palette: Sequence[str] = (), tones: Sequence[str] = (), **fit: Any) -> dict:
        """An outfit from everything pinned together: runway looks, photos, garments, colours and words.

        ``photos`` show outfits; ``moods`` show anything else. ``palette`` are colours somebody chose,
        ``tones`` those found in the mood pictures (hex); they are preferred, not demanded.

        The garments are worn as they are (one per slot), the pictures set the direction for the rest, and
        words lean it. Without a picture, a runway look that wears the first garment, or fits the words, is used."""
        c, a = self.catalog, self.archive
        rows = [c.by_id[i] for i in items if i in c.by_id]
        refs = [i for i in looks if a is not None and 0 <= i < len(a.V)]
        worn = [self.street.V[i] for i in street if self.street is not None and 0 <= i < len(self.street.V)]
        photos = [*photos, *worn]
        source = [(a.V[i], "runway") for i in refs] + [(v, "photo") for v in photos]
        colours: dict[str, float] = {}
        for weight, chips in ((1.0, palette), (0.45, tones)):
            for chip in chips:
                name = colour_name(chip)
                quiet = 0.5 if name in ("black", "white", "grey", "beige") else 1.0      # these are everywhere anyway
                colours[name] = max(colours.get(name, 0.0), weight * quiet)
        reference = None
        if not source and a is not None:
            row = next((r for r in rows if c.items[r].slot and c.heads.has_slot(c.items[r].slot)), None)
            vec = self._words_vector(f"an outfit, {english(ShopQuery(text=words)) or words}") if words else None
            if row is not None:
                slot = c.items[row].slot
                score = a.wearing(c.heads.in_slot(c.vectors[row], slot), slot)
                found = a.pick(score, gender=fit.get("gender"), slot=slot, since=2012, n=1)
            else:
                parts = [_z(a.centred @ v) for v in (vec, *(unit(m - c.heads.a["photo_mean"]) for m in moods)) if v is not None]
                if colours:
                    parts.append(self._in_colours(colours))
                found = a.pick(sum(parts), gender=fit.get("gender") or "women", since=2012, n=1) if parts else []
            if found:
                source, reference = [(a.V[found[0]], "runway")], self.reference(found[0])
        if not source:
            return self._grid("Your moodboard", [], note="Pin a picture, a colour, a word or a garment to start from.")
        pins = list(fit.pop("pins", []))
        chosen = {c.items[r].slot for r in pins}
        pins += [r for r in reversed(rows) if c.items[r].slot not in chosen]       # the first garment of a slot wins
        mood = " ".join(w for w in (english(ShopQuery(text=words)) if words else "", fit.pop("mood", "")) if w)
        houses = {str(a.key[i]) for i in refs}
        if not fit.get("gender") and refs:
            men = sum(str(a.gender[i]) == "men" for i in refs)
            fit["gender"] = "men" if men * 2 > len(refs) else "women"
        own = houses.pop() if len(houses) == 1 and not rows and not photos else None
        names = list(dict.fromkeys(a.title(i).split(" — ")[0] for i in refs))
        title = (f"In the spirit of {names[0]}" if own else " × ".join(names) if 1 < len(names) <= 3 and not photos
                 else f"Around the {c.items[rows[0]].brand} piece" if len(rows) == 1 and not refs and not photos
                 else "From your photo" if len(source) == 1 and photos else "From your moodboard")
        return self.shop_look(source[0][0], domain=source[0][1], more=source[1:], pins=pins, mood=mood,
                              air=moods, palette=colours, avoid_brand=own, title=title, reference=reference, **fit)

    def _in_colours(self, colours: dict[str, float]) -> np.ndarray:
        """How well every archive look wears the given colours: each where it is worn best."""
        c, a = self.catalog, self.archive
        total = np.zeros(len(a.V), np.float32)
        for name, weight in colours.items():
            worn = []
            for s in ("outer", "top", "bottom", "dress"):
                idx = np.where((c.slot == s) & (c.colour == name))[0][:400]
                if len(idx) >= 5 and c.heads.has_slot(s):
                    worn.append(_z(a.wearing(unit(c.heads.in_slot(c.vectors[idx], s).mean(0)), s)))
            if worn:
                total += weight * np.max(worn, axis=0)
        return total

    @property
    def street(self) -> StreetPhotos | None:
        if "_street" not in self.__dict__:
            self._street = StreetPhotos.load()
        return self._street

    def on_street(self, text: str = "", n: int = 24) -> list[dict]:
        """Street photos for a mood or a garment ("red dress", "grunge")."""
        if self.street is None:
            return []
        words = english(ShopQuery(text=text)) if text.strip() else ""
        q = parse(text)
        words = " ".join(dict.fromkeys(f"{words} {q.colour or ''} {q.word or ''}".split()))
        return self.street.search(words, self._words_vector(words) if words else None, n)

    def library(self, text: str = "", gender: str | None = None, n: int = 40) -> list[dict]:
        """Runway looks for a mood: a house ("Prada 1990s"), a year, or words ("black velvet")."""
        a = self.archive
        if a is None:
            return []
        if not text.strip():
            return self.wall(gender)
        q = parse(text, (), a.houses)
        house = q.brand or q.house
        when = re.search(r"\b(19[89]\d|20[0-2]\d)(s|-е)?\b|\b([089]0|[12]0)(?:'?s|-е)\b", text.lower())
        ok = a.single.copy()
        if house:
            ok &= a.key == house
        if when:
            y = int(when[1]) if when[1] else int(when[3]) + (1900 if when[3] in ("80", "90") else 2000)
            ok &= (a.year // 10 == y // 10) if when[2] or when[3] else a.year == y
        if gender in ("men", "women"):
            ok &= a.gender == gender
        if not ok.any():
            return []
        left = q.text.replace(when[0], " ") if when else q.text
        words = english(ShopQuery(text=left, word=q.word, colour=q.colour)).strip()
        vec = self._words_vector(words) if words else None
        if vec is None and not house and not when:
            return []
        score = a.centred @ vec if vec is not None else a.centred @ unit(a.centred[ok].mean(0))
        return [dict(self.reference(i), house=a.title(i).split(" — ")[0])
                for i in a.pick(np.where(ok, score, -9.0), house=house, gender=gender, n=n) if ok[i]]

    def find_house(self, text: str) -> str | None:
        """The runway house a brief names ("archival McQueen" -> ``alexander mcqueen``): the full name, else its last name."""
        a, t = self.archive, f" {re.sub(r'[^a-z0-9 ]+', ' ', text.lower())} "
        if a is None:
            return None
        names = sorted(set(a.houses), key=len, reverse=True)
        for h in names:
            if f" {h} " in t:
                return h
        for h in names:
            last = h.split()[-1]
            if len(last) > 3 and last not in ("collection", "prive", "fendi") and f" {last} " in t:
                return h
        return None

    def archive_looks(self, house: str | None = None, years: Sequence[int] | None = None, words: str = "",
                      gender: str | None = None, n: int = 6, shows: Sequence[str] = (), seed: int | None = None,
                      avoid: Collection[int] = ()) -> list[dict]:
        """Runway looks for a moodboard: one house, a span of years, leaning to some words.

        ``shows`` are the collections that define the brief ("fall 1996", "SS99"), most telling first: each gets a
        look before anything else. The rest are spread over the house's shows in the span (one look a show, as far
        apart in time as it allows). Within a show one of its strongest looks for the words is picked at random,
        so the same brief does not always bring the same pictures."""
        a = self.archive
        if a is None:
            return []
        ok = a.single.copy()
        if house:
            ok &= a.key == canonical_entity(house)
        if years and len(years) == 2:
            ok &= (a.year >= int(min(years))) & (a.year <= int(max(years)))
        if gender in ("men", "women"):
            ok &= a.gender == gender
        idx = np.where(ok)[0]
        if not len(idx):
            return []
        vec = self._words_vector(words) if words.strip() else None
        score = a.centred[idx] @ (vec if vec is not None else unit(a.centred[idx].mean(0)))
        rng = np.random.default_rng(seed)
        show_of = np.array([a.meta[int(i)]["show"] for i in idx])
        order = sorted(set(show_of), key=lambda s: (int(a.year[idx[np.where(show_of == s)[0][0]]]), "fall" in s))
        out: list[int] = []

        def one(show: str) -> None:
            here = np.array([j for j in np.where(show_of == show)[0] if int(idx[j]) not in avoid])   # not on the canvas yet
            if not len(here):
                return
            top = here[np.argsort(-score[here])][:3]               # one of the three strongest, not always the first
            i = int(idx[top[rng.integers(len(top))]])
            if i not in out:
                out.append(i)
        for want in shows:                                          # the shows the brief is remembered by
            if len(out) >= n:
                break
            s = _show_key(want)
            hit = [o for o in order if s and _show_key(o) == s]
            if hit and hit[0] not in {a.meta[i]["show"] for i in out}:
                one(hit[0])
        rest = [o for o in order if o not in {a.meta[i]["show"] for i in out}]
        k = n - len(out)
        if k > 0 and rest:
            for j in dict.fromkeys(round(i * (len(rest) - 1) / max(1, k - 1)) for i in range(min(k, len(rest)))):
                one(rest[j])
        for second in (False, True):                    # fewer seasons than wanted: other shows first, then second looks
            for r in np.argsort(-score):
                if len(out) >= n:
                    break
                i = int(idx[r])
                if i not in out and (second or a.title(i) not in {a.title(j) for j in out}):
                    out.append(i)
        return [dict(kind="look", **self.reference(i)) for i in sorted(out, key=lambda i: a.year[i])]

    def spirit(self, house: str, *, variant: int = 0, **fit: Any) -> dict:
        """A house's recent handwriting, bought from other brands."""
        house = canonical_entity(house)
        if self.archive is None:
            return self._grid(house_label(house), [], note="The runway archive is not on this machine.")
        i = self._typical(house, fit.get("gender"), variant)
        if i is None:
            return self._grid(house_label(house), [], note=f"No {house_label(house)} looks in the archive.")
        return dict(self.wear(i, **fit), recipe=dict(house=house, variant=variant, budget=fit.get("budget"),
                                                     gender=fit.get("gender")))

    def around(self, item_id: int, *, variant: int = 0, **fit: Any) -> dict:
        """An outfit around one garment, taken from a runway look that wears something like it."""
        c = self.catalog
        row = self._row(item_id)
        it = c.items[row]
        slot = it.slot
        if self.archive is None or not slot or not c.heads.has_slot(slot):
            return self._grid(f"{it.brand} {it.title}", [], note="No runway reference for this kind of piece.")
        gender = fit.get("gender") or (it.gender if it.gender in ("men", "women") else None)
        score = self.archive.wearing(c.heads.in_slot(c.vectors[row], slot), slot)
        picks = self.archive.pick(score, gender=gender, slot=slot, since=2012, n=8)
        if not picks:
            return self._grid(f"{it.brand} {it.title}", [], note="No runway look wears something close enough.")
        fit.update(gender=gender, keep=row, avoid_brand=None)
        return dict(self.wear(picks[variant % len(picks)], title=f"Around the {it.brand} piece", **fit),
                    recipe=dict(item_id=item_id, variant=variant, budget=fit.get("budget"), gender=gender))

    def outfit(self, q: ShopQuery, variant: int = 0, **fit: Any) -> dict:
        """An outfit from words: the runway look that fits them best, shopped within the budget."""
        text = english(q) or "a well-composed outfit"
        vec = self._words_vector(f"an outfit, {text}") if self.archive is not None else None
        if vec is None:
            return self.search(q)
        fit = dict(budget=q.max_price, gender=q.gender) | {k: v for k, v in fit.items() if v}
        house = q.brand if q.brand in self.archive.houses else None
        picks = self.archive.pick(self.archive.centred @ vec, gender=fit["gender"], house=house, since=2012, n=8)
        if not picks:
            return self.search(q)
        return dict(self.wear(picks[variant % len(picks)], avoid_brand=None,
                              title=(q.text or "An outfit").strip().capitalize(), **fit),
                    recipe=dict(query=q.raw, variant=variant, budget=fit["budget"], gender=fit["gender"]))

    def wall(self, gender: str | None = None) -> list[dict]:
        """One typical recent look per house: something to start from."""
        if self.archive is None:
            return []
        out: dict[str, int] = {}
        for h in self.archive.houses:
            i = self._typical(h, gender)
            if i is None or gender not in (None, str(self.archive.gender[i])):
                continue
            name = self.archive.title(i).split(" — ")[0]           # two keys of one house: keep the newer
            if name not in out or self.archive.year[i] > self.archive.year[out[name]]:
                out[name] = i
        return [dict(self.reference(i), house=name) for name, i in out.items()]

    def _words_vector(self, text: str) -> np.ndarray | None:
        emb = self._embedder()
        return emb.encode_texts([text])[0] if emb is not None else _known_words(text)

    def pieces(self, wanted: Sequence[dict], *, budget: float | None = None, gender: str | None = None,
               title: str = "Shop these pieces") -> dict:
        """Finds real products for the pieces of a styling card (``[{"slot", "item"}, …]``)."""
        out, c = [], self.catalog
        parsed = [(w, self.parse(str(w.get("item", "")))) for w in wanted]
        share = budget / max(1, len(parsed)) * 1.4 if budget else None
        for w, q in parsed:
            q.gender, q.max_price = gender or q.gender or self._profile().get("gender"), q.max_price or share
            found = self.search(q, n=OPTIONS)["items"] if q.kind else []
            if found:
                slot = SLOT_OF.get(q.kind, q.kind)
                out.append(dict(slot=slot, label=str(w.get("slot") or SLOT_WORD.get(slot, slot)).capitalize(),
                                kept=False, wanted=str(w.get("item", "")), options=found))
        total = sum(o["options"][0]["price"] for o in out)
        was = sum(o["options"][0]["old"] or o["options"][0]["price"] for o in out)
        missed = len(parsed) - len(out)
        return dict(type="outfit", title=title, reference=None, slots=out, budget=budget, total=total, was=was,
                    gender=gender, as_of=c.as_of, recipe=dict(pieces=list(wanted), title=title, budget=budget, gender=gender),
                    note=f"{missed} piece{'s' if missed > 1 else ''} not found in stock." if missed else "",
                    text=f"{title}: " + "; ".join(f"{o['options'][0]['brand']} {o['options'][0]['title']}" for o in out))

    # ------------------------------------------------------------------
    # Market view of a house (for the lineage card)
    # ------------------------------------------------------------------
    def market(self, entity: str) -> dict | None:
        """What the shops say about a brand right now; ``None`` if it is hardly there."""
        c = self.catalog
        key = canonical_entity(entity)
        idx = np.where(c.brand_key == key)[0] if c.ready else []
        if len(idx) < 5:
            return None
        p = c.price[idx]
        kinds, n = np.unique(c.kind[idx], return_counts=True)
        return dict(items=int(len(idx)), median=round(float(np.median(p))), low=round(float(np.quantile(p, .1))),
                    high=round(float(np.quantile(p, .9))), on_sale=round(float((c.discount[idx] >= .2).mean()), 2),
                    kinds=[str(k) for k in kinds[np.argsort(-n)][:4] if k], as_of=c.as_of)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _row(self, item_id: int) -> int:
        i = self.catalog.by_id.get(int(item_id))
        if i is None:
            raise KeyError(f"item {item_id} is no longer in the catalogue")
        return i

    def _allowed(self, gender: str | None) -> np.ndarray:
        c = self.catalog
        ok = np.ones(len(c), bool)
        if gender in ("men", "women"):
            ok &= (c.gender == gender) | (c.gender == "unisex") | (c.gender == "")
        if self.taste is not None:
            for item_id, v in self.taste.votes().items():
                if v < 0 and item_id in c.by_id:
                    ok[c.by_id[item_id]] = False
        return ok

    def _worn(self, look: np.ndarray, slot: str, domain: str) -> np.ndarray | None:
        """Probability of every basic colour in *slot*. Street photos: the trained head. Runway looks: mostly the
        pixels, because catwalk light and clothes are nothing like the photos the head has learnt from."""
        h = self.catalog.heads
        p = h.worn_colours(look, slot, domain)
        if p is None or domain != "runway" or self.archive is None:
            return p
        i = int(np.argmax(self.archive.V @ look))
        seen = _pixels(i, self.segmenter).get(slot)
        if not seen:
            return p
        q = np.array([seen.get(c, 0.0) for c in h.colours]) + 0.05
        p = p ** (0.6 if slot == "shoes" else 0.25) * q
        return p / p.sum()

    def _colour_plan(self, looks: list[tuple[np.ndarray, str]], slots: Sequence[str],
                     palette: dict[str, float] | None) -> dict[str, dict[str, float]]:
        """``{slot: {colour: log-probability}}``, for the outfit as a whole: what the looks wear in each slot,
        bent towards the palette. A bright colour that no other slot has must be certain to be used."""
        h = self.catalog.heads
        p = {}
        for s in slots:
            seen = [x for v, d in looks if (x := self._worn(v, s, d)) is not None]
            if seen:
                p[s] = np.mean(seen, axis=0)
        if not p:
            return {}
        if palette:
            want = np.array([palette.get(c, 0.0) for c in h.colours]) + 1e-3
            share = 0.55 * min(1.0, max(palette.values()))
            for s in sorted(p, key=lambda s: -float((p[s] * want).max())):      # the surest slot chooses first
                p[s] = (1 - share) * p[s] + share * want / want.sum()
                want[int(p[s].argmax())] *= 0.4                                  # ...and leaves the others the rest
        calm = np.array([c in ("black", "white", "grey", "beige") for c in h.colours])
        for s in list(p):
            others = [x for o, x in p.items() if o != s]
            company = np.max(others, axis=0) if others else np.ones(len(calm))
            stray = ~calm & (company < 0.3)
            p[s] = np.where(stray, p[s] ** 2, p[s])
            p[s] = p[s] / p[s].sum()
        return {s: dict(zip(h.colours, np.log(x + 1e-3).tolist())) | {"": float(np.log(x.mean() / 2))} for s, x in p.items()}

    def _one_shade(self, chosen: dict[str, int], pools: dict[str, tuple[np.ndarray, np.ndarray]],
                   budget: float | None) -> dict[str, int]:
        """Pieces of the same bright colour are matched in shade: lime goes with lime, not with grass green."""
        c, h = self.catalog, self.catalog.heads
        lead = next((s for s in ("outer", "dress", "top", "bottom") if s in chosen
                     and c.colour[chosen[s]] not in ("", "black", "white", "grey")), None)
        if lead is None:
            return chosen
        out = dict(chosen)
        tone = lambda rows: unit((c.vectors[rows] - h.a["product_mean"]) @ h.a["colour_W"] + h.a["colour_b"])  # noqa: E731
        anchor = tone([chosen[lead]])[0]
        for s in out:
            if s == lead or s not in pools or c.colour[out[s]] != c.colour[chosen[lead]]:
                continue
            idx, score = pools[s][0][:120], pools[s][1][:120]
            room = np.inf if budget is None else budget - sum(float(c.price[i]) for o, i in out.items() if o != s)
            ok = (c.colour[idx] == c.colour[chosen[lead]]) & (c.price[idx] <= room)
            if ok.sum() > 1:
                out[s] = int(idx[ok][np.argmax(score[ok] + 6.0 * (tone(idx[ok]) @ anchor))])
        return out

    def _slots_in(self, look: np.ndarray, domain: str) -> list[str]:
        p = self.catalog.heads.presence(look, domain)
        body = ["dress"] if p["dress"] > max(p["bottom"], 0.5) else ["top", "bottom"]
        return [*(["outer"] if p["outer"] > 0.35 else []), *body, "shoes", *(s for s in ("bag", "hat") if p[s] > 0.5)]

    def _typical(self, house: str, gender: str | None, variant: int = 0) -> int | None:
        if self.archive is None or house not in self.archive.houses:
            return None
        score, since = self.archive.spirit(house, gender=gender)
        picks = (self.archive.pick(score, house=house, gender=gender, since=since, n=12)
                 or self.archive.pick(score, house=house, since=since, n=12))
        return picks[variant % len(picks)] if picks else None

    def reference(self, i: int) -> dict:
        return dict(look=int(i), title=self.archive.title(i), house_key=str(self.archive.key[i]),
                    image=f"/shop/runway/{i}.jpg")

    def _size_marks(self) -> np.ndarray | None:
        """Per product: 1 if it comes in the person's size, -1 if it does not, 0 if the shop does not say.
        ``None`` while the profile has no sizes. Worked out once per catalogue and profile."""
        me = self._profile()
        if not any((me.get("sizes") or {}).values()):
            return None
        key = (tuple(sorted((me.get("sizes") or {}).items())), me.get("gender"), self.catalog.generation, len(self.catalog))
        if self._marks[0] != key:
            marks = np.zeros(len(self.catalog), np.int8)
            for r, it in enumerate(self.catalog.items):
                ok = _profile.fits(it.sizes, it.slot or "", me)
                marks[r] = 0 if ok is None else (1 if ok else -1)
            self._marks = (key, marks)
        return self._marks[1]

    # ------------------------------------------------------------------
    # The person's taste: a short consultation, and what they liked
    # ------------------------------------------------------------------
    def consult(self, gender: str | None = None, seed: int | None = None) -> dict:
        """Twenty garments that differ from each other as much as possible, to like or pass on.

        A few minutes of yes / no tells more about a person's taste than any encoder can (the votes go
        into :class:`Taste` and lean every later result). Picks are spread over the slots, and inside a
        slot drawn far apart from each other (k-means++ seeding), so that every answer says something."""
        c = self.catalog
        gender = gender or self._profile().get("gender")
        plan = ({"top": 6, "bottom": 4, "outer": 4, "shoes": 4, "bag": 2} if gender == "men"
                else {"top": 5, "bottom": 3, "dress": 3, "outer": 3, "shoes": 4, "bag": 2})
        rng = np.random.default_rng(seed)
        allowed = self._allowed(gender) & (c.price >= 25)
        rows: list[int] = []
        for slot, k in plan.items():
            idx = np.where(allowed & (c.slot == slot))[0]
            if len(idx) < k:
                continue
            idx = rng.choice(idx, min(len(idx), 800), replace=False)
            V = c.heads.in_slot(c.vectors[idx], slot) if c.heads is not None else unit(c.vectors[idx].astype(np.float32))
            picked = [int(rng.integers(len(idx)))]
            d = np.clip(1 - V @ V[picked[0]], 0, None)
            for _ in range(k - 1):
                w = d ** 2
                j = int(rng.choice(len(idx), p=w / w.sum())) if w.sum() > 0 else int(rng.integers(len(idx)))
                picked.append(j)
                d = np.minimum(d, np.clip(1 - V @ V[j], 0, None))
            rows += [int(idx[j]) for j in picked]
        votes = self.taste.votes() if self.taste is not None else {}
        return dict(type="consult", items=self._cards(rows), votes=len(votes),
                    liked=sum(v > 0 for v in votes.values()), as_of=c.as_of)

    def liked(self) -> dict:
        """The garments the person liked that are still in stock, latest first."""
        votes = self.taste.votes() if self.taste is not None else {}
        rows = [self.catalog.by_id[i] for i, v in reversed(list(votes.items())) if v > 0 and i in self.catalog.by_id]
        return self._grid("Liked", rows[:60], note="" if rows else "Nothing liked yet. Press Like on any garment.")

    def forget_taste(self) -> dict:
        """Starts the taste over."""
        if self.taste is not None:
            self.taste.clear()
        return dict(ok=True, votes=0)

    def _afford(self, pools: dict[str, tuple[np.ndarray, np.ndarray]],
                money: float | None) -> tuple[dict[str, int], list[str]]:
        """One product per slot with the best total score within *money* (exact on a price grid).
        If not every slot can be filled, optional ones are given up first."""
        if money is None:
            return {s: int(idx[0]) for s, (idx, _) in pools.items()}, []
        slots, dropped = list(pools), []
        while slots:
            got = self._knapsack({s: pools[s] for s in slots}, money)
            if got:
                return got, dropped
            victim = next((s for s in DROP_ORDER if s in slots), slots[-1])
            slots.remove(victim)
            dropped.append(victim)
        return {}, dropped

    def _knapsack(self, pools: dict[str, tuple[np.ndarray, np.ndarray]], money: float,
                  cells: int = 400) -> dict[str, int] | None:
        step = money / cells
        best = np.zeros(cells + 1)
        trace = []
        for s, (idx, score) in pools.items():
            cand = _frontier(self.catalog.price[idx], keep=60)
            cost = np.ceil(self.catalog.price[idx[cand]] / step).astype(int)
            new, pick = np.full(cells + 1, -np.inf), np.full(cells + 1, -1)
            for k, w in zip(cand, cost):
                if w > cells:
                    continue
                v = np.full(cells + 1, -np.inf)
                v[w:] = best[:cells + 1 - w] + score[k]
                better = v > new
                new[better], pick[better] = v[better], k
            best = new
            trace.append((s, idx, pick))
        if not np.isfinite(best[-1]):
            return None
        out, left = {}, cells
        for s, idx, pick in reversed(trace):
            k = pick[left]
            out[s] = int(idx[k])
            left -= int(np.ceil(self.catalog.price[idx[k]] / step))
        return out

    def _options(self, pool: tuple[np.ndarray, np.ndarray], first: int, room: float | None) -> list[int]:
        idx = pool[0][:600]
        if room is not None:
            idx = idx[self.catalog.price[idx] <= room]
        return self._distinct([first, *idx.tolist()], OPTIONS)

    def _ranked(self, idx: np.ndarray, score: np.ndarray, n: int, anchor: int | None = None) -> list[int]:
        if self.taste is not None:
            score = score + self.taste.scores(self.catalog.vectors[idx])
        marks = self._size_marks()
        if marks is not None:                              # in the person's size first, sold out in it last
            score = score - SIZE_UNKNOWN * (marks[idx] == 0) - 3.0 * (marks[idx] < 0)
        order = idx[np.argsort(-score)[: n * 12]].tolist()
        return self._distinct(order, n, seen=[anchor] if anchor is not None else [])

    def _distinct(self, order: list[int], n: int, seen: list[int] | None = None) -> list[int]:
        """The first *n* rows of *order* that are not the same garment again."""
        c, out, prior = self.catalog, [], list(seen or [])
        for i in order:
            if i in prior or (prior and float((c.vectors[prior] @ c.vectors[i]).max()) >= SAME_LOOKING):
                continue
            prior.append(i)
            out.append(i)
            if len(out) == n:
                break
        return out

    def _cards(self, rows: list[int], look: np.ndarray | None = None, domain: str = "photo") -> list[dict]:
        """Products as the front end shows them."""
        c = self.catalog
        hist = c.history([c.items[i].id for i in rows])
        votes = self.taste.votes() if self.taste is not None else {}
        marks = self._size_marks()
        out = []
        for i in rows:
            it = c.items[i]
            points = hist.get(it.id, [])
            out.append(dict(
                id=it.id, brand=it.brand, title=it.title, kind=it.kind, slot=it.slot, colour=it.colour,
                gender=it.gender, price=round(it.price), old=round(it.old_price) if it.discount else None,
                off=round(100 * it.discount), shop=it.shop, url=it.url, image=it.image, sizes=list(it.sizes),
                seen=it.seen, also=[dict(shop=s, price=round(p)) for s, p in it.also_at[:3]],
                deal=_deal(points, it.price, it.discount), history=points[-12:],
                why=self._concepts.shared(look, i, domain) if look is not None else [],
                about=self._about(it.brand), vote=votes.get(it.id, 0),
                size_ok=None if marks is None or not marks[i] else bool(marks[i] > 0)))
        return out

    def _grid(self, title: str, rows: list[int], note: str = "") -> dict:
        items = self._cards(rows)
        text = "; ".join(f"{i['brand']} {i['title']}, {i['price']} € ({i['shop']})" for i in items)
        return dict(type="shop", title=title, items=items, note=note, as_of=self.catalog.as_of,
                    text=f"{title}: {text}" if items else f"{title}: {note or 'nothing found'}")

    def _why_empty(self, q: ShopQuery) -> str:
        """Names the filter that leaves nothing, so the answer can be acted on."""
        c = self.catalog
        if q.brand and not np.char.startswith(c.brand_key, q.brand).any():
            return "This brand is not in stock right now."
        ok = self._allowed(q.gender)
        if q.kind:
            ok &= c.kind == q.kind
        if q.brand:
            ok &= np.char.startswith(c.brand_key, q.brand)
        if q.max_price and ok.any():
            return f"Nothing under {_eur(q.max_price)}; the cheapest match is {_eur(float(c.price[ok].min()))}."
        return "Nothing in stock matches all of that."

    def _about(self, brand: str) -> str:
        """One line on a brand from the knowledge graph: who started it, where, who designs it now."""
        if self.kg is None or not brand:
            return ""
        cache = self.__dict__.setdefault("_about_cache", {})
        if brand not in cache:
            try:
                cache[brand] = _brand_line(self.kg, brand)
            except Exception as exc:  # noqa: BLE001 — background colour, never worth failing for
                logger.info("no background for %s (%s)", brand, exc)
                cache[brand] = ""
        return cache[brand]


class _Concepts:
    """Names what a look and a product share, with the KG's visual vocabulary (197 concepts).

    A concept counts when it is clearly present in both, measured against other looks and against
    other products of the same slot."""

    def __init__(self, catalog: Catalog, archive: LookArchive | None) -> None:
        self.c, self.archive, self._gen = catalog, archive, -1
        p = settings.embeddings_dir / "visual_vocab_fashionsiglip.npz"
        self.T = None
        if p.exists() and archive is not None:
            d = np.load(p, allow_pickle=True)
            # garments are what we search for, not what makes two things alike
            use = (np.isin(d["types"], ["material", "colour", "texture", "silhouette", "aesthetic"])
                   & ~np.isin(d["terms"], ["neon colours", "colour blocking", "pastels", "casual", "maximalism",
                                                 "velvet", "linen", "camouflage", "neoprene", "latex", "pvc",
                                                 "polka dots", "organza", "metallic lame"]))
            self.shape = d["types"][use] == "silhouette"
            self.terms = d["terms"][use].tolist()
            T = d["embeddings"][use].astype(np.float32)
            self.T = unit(T - T.mean(0))
            S = archive.centred[:: max(1, len(archive.V) // 4000)] @ self.T.T
            self.look_mu, self.look_sd = S.mean(0), S.std(0)

    def _fit(self) -> None:
        if self._gen == self.c.generation:
            return
        self._gen, self.stats = self.c.generation, {}
        for s in SLOTS:
            idx = np.where(self.c.slot == s)[0]
            if len(idx) > 50:
                S = self.c.heads.in_slot(self.c.vectors[idx[:: max(1, len(idx) // 2000)]], s) @ self.T.T
                self.stats[s] = (S.mean(0), S.std(0))

    def shared(self, look: np.ndarray, row: int, domain: str, n: int = 3) -> list[str]:
        if self.T is None:
            return []
        self._fit()
        slot = self.c.items[row].slot
        if slot not in self.stats:
            return []
        zl = (self.c.heads.centre(look, domain) @ self.T.T - self.look_mu) / self.look_sd
        mu, sd = self.stats[slot]
        zp = (self.c.heads.in_slot(self.c.vectors[row], slot) @ self.T.T - mu) / sd
        both = np.where(zp > 1.5, np.minimum(zl, zp), 0)
        if slot in ("shoes", "bag", "hat"):
            both = np.where(self.shape, 0, both)
        # a colour the product does not have was read off the set, not the clothes
        own = self.c.items[row].colour
        clash = [bool(t and own and t != own) for t in map(colour_of, self.terms)]
        both = np.where(clash, 0, both)
        return [self.terms[j] for j in np.argsort(-both)[:n] if both[j] > 1.0]


#: Plain garment words (coat, coats…): the category filter already covers them.
_KIND_NAMES = {w + s for _, _, en in KIND_WORDS if en not in NARROW for w in en.split() for s in ("", "s", "es")}


@lru_cache(maxsize=1)
def _word_vectors() -> dict[str, np.ndarray]:
    """Text vectors of ~1,400 fashion words the project embedded earlier (materials, silhouettes, moods)."""
    out: dict[str, np.ndarray] = {}
    for name in ("concept_text_fashionsiglip.npz", "visual_vocab_fashionsiglip.npz"):
        p = settings.embeddings_dir / name
        if p.exists():
            d = np.load(p, allow_pickle=True)
            E = d["embeddings"].astype(np.float32)
            out.update(zip((str(t).lower() for t in d["terms"]), unit(E - E.mean(0))))
    return out


def _known_words(text: str) -> np.ndarray | None:
    """A query vector without the encoder: the mean of the known words in *text*."""
    words, table = re.findall(r"[a-z0-9-]+", text.lower()), _word_vectors()
    got, i = [], 0
    while i < len(words):
        n = next((n for n in (3, 2, 1) if " ".join(words[i:i + n]) in table and i + n <= len(words)), 0)
        if n:
            got.append(table[" ".join(words[i:i + n])])
        i += n or 1
    return unit(np.mean(got, axis=0)) if got else None


@lru_cache(maxsize=2048)
def _pixels(look: int, segmenter: Callable[[], Any] | None) -> dict[str, dict[str, float]]:
    """Colours worn in a runway look (:func:`fg.vision.garment_colours.worn`); empty without its photo."""
    raw = LookArchive.image(look)
    if raw is None:
        return {}
    try:
        from PIL import Image

        from fg.vision.garment_colours import worn
        return worn(Image.open(io.BytesIO(raw)), segmenter() if segmenter else None)
    except Exception as exc:  # noqa: BLE001 — a refinement; the trained head remains
        logger.warning("colours of look %d could not be read (%s)", look, exc)
        return {}


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def _eur(x: float) -> str:
    return f"{round(x)} €"


def _frontier(price: np.ndarray, keep: int) -> list[int]:
    """Candidates worth trying, given rows sorted by score: the top ones, and after them only those
    cheaper than everything better."""
    out = list(range(min(keep, len(price))))
    low = float(price[: len(out)].min()) if out else np.inf
    for k in range(len(out), len(price)):
        if price[k] < low:
            out.append(k)
            low = float(price[k])
    return out


def _deal(points: list[tuple[str, float]], price: float, discount: float) -> str:
    """What our own price history says, as opposed to the shop's crossed-out price."""
    before = [p for _, p in points[:-1]]
    if before and price < 0.97 * max(before):
        return f"down from {_eur(max(before))}, seen {points[0][0]}"
    if before and price > 1.03 * min(before):
        return f"was {_eur(min(before))} earlier"
    return "the old price is the shop's own figure" if discount else ""


_ABOUT = ("SELECT object, source FROM triples WHERE subject_key = ? AND relation = ? "
          "AND source NOT LIKE 'vlm%' AND source NOT LIKE 'llm%'")


def _brand_line(kg: Any, brand: str) -> str:
    key = canonical_entity(brand)

    def best(relation: str) -> str:
        rows = [(o, s) for o, s in kg.conn.execute(_ABOUT, (key, relation)) if o and len(o) <= 28 and "," not in o]
        # Wikidata first; among founders, the one the house is named after
        name = set(key.split())
        rows.sort(key=lambda r: (relation == "founded_by" and not name & set(canonical_entity(r[0]).split()),
                                 r[1] != "wikidata", not str(r[1]).startswith("web:")))
        return rows[0][0] if rows else ""
    now = ""
    try:
        r = kg.conn.execute("SELECT person FROM tenures WHERE house_key = ? AND role = 'creative_director' "
                            "AND (end IS NULL OR end = '') ORDER BY start DESC LIMIT 1", (key,)).fetchone()
        now = r[0] if r else ""
    except Exception:  # noqa: BLE001 — the tenures table is optional
        pass
    founder, city = best("founded_by"), best("based_in")
    parts = [city, f"founded by {founder}" if founder else "", f"designed by {now}" if now and now != founder else ""]
    return " · ".join(p for p in parts if p)


def build_shopper(kg: Any | None = None, embedder: Callable[[], Any] | None = None,
                  segmenter: Callable[[], Any] | None = None) -> Shopper:
    """The default shopper over the live radar database and the local runway archive."""
    catalog = Catalog()
    return Shopper(catalog, LookArchive.load(catalog.heads), kg=kg, embedder=embedder, taste=Taste(),
                   segmenter=segmenter)


def _show_key(text: str) -> tuple[str, int] | None:
    """A collection named any usual way, as (season, year): "fall 1996", "Autumn/Winter 1996", "AW96", "FW 1996",
    "fall 1996 ready to wear" → ("fall", 1996); spring/summer and "SS99" → ("spring", 1999). Resort, pre-fall and
    menswear keep their own name, so they only match themselves."""
    t = text.lower().replace("’", "'")
    m = re.search(r"(19|20)?(\d{2})\b", re.sub(r"'(\d{2})\b", r" \1", t))
    if not m:
        return None
    year = int(m.group(0)) if len(m.group(0)) == 4 else (1900 if int(m.group(2)) > 50 else 2000) + int(m.group(2))
    if "resort" in t or "cruise" in t:
        season = "resort"
    elif "pre" in t and "fall" in t:
        season = "pre fall"
    elif re.search(r"autumn|fall|winter|\baw|\bfw|a/w|f/w", t):
        season = "fall"
    elif re.search(r"spring|summer|\bss|s/s", t):
        season = "spring"
    else:
        return None
    return (season + (" menswear" if "mens" in t else ""), year)
