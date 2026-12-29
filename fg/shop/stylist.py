"""The shop's stylist: turns a request, a photo, a house or a single garment into things to buy.

Everything that dresses a person goes through one path: *a real look → what is worn in each slot →
the closest products in stock → the best combination the budget allows*. Only the way the look is
found differs (your photo, a house's typical recent look, a runway look that wears something like
the piece you picked). Every answer is a plain dict the canvas draws as a card.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from fg.config import settings
from fg.kg.schema import canonical_entity
from fg.shop.catalog import Catalog
from fg.shop.crops import crop_weight
from fg.shop.heads import unit
from fg.shop.looks import LookArchive, house_label
from fg.shop.query import ShopQuery, english, parse
from fg.shop.taste import Taste
from fg.shop.vocab import KIND_WORDS, SLOT_OF, SLOTS, colour_of, first_kind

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
                 embedder: Callable[[], Any] | None = None, taste: Taste | None = None) -> None:
        self.catalog, self.archive, self.kg, self.taste = catalog, archive, kg, taste
        self._embedder = embedder or (lambda: None)
        self._concepts = _Concepts(catalog, archive)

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
    def shop_look(self, look: np.ndarray, *, domain: str = "photo", budget: float | None = None,
                  gender: str | None = None, slots: Sequence[str] | None = None,
                  crops: dict[str, np.ndarray] | None = None, keep: int | None = None,
                  avoid_brand: str | None = None, title: str = "Shop the look",
                  reference: dict | None = None) -> dict:
        """Dresses someone in the products closest to a look.

        Args:
            look: Embedding of the whole photo.
            domain: ``"photo"`` for people's photos, ``"runway"`` for archive looks.
            budget: Total in EUR; ``None`` = no limit.
            gender: ``men`` / ``women``; read from the look if not given.
            slots: What to buy; read from the look if not given.
            crops: Optional embeddings of the segmented garments, by slot.
            keep: Row of a product that is already chosen (fills its slot).
            avoid_brand: Canonical brand key to leave out.
        """
        c, h = self.catalog, self.catalog.heads
        if h is None:
            return self._grid(title, [], note="Train the shop heads first: python -m fg.shop.heads train")
        gender = gender or h.look_gender(look)[0]
        if slots is None:
            slots = self._slots_in(look, domain)
        fixed = {c.items[keep].slot: keep} if keep is not None else {}
        if keep is not None:
            slots = [s for s in slots if s not in fixed and not (
                c.items[keep].slot == "dress" and s in ("top", "bottom"))
                and not (c.items[keep].slot in ("top", "bottom") and s == "dress")]
            if c.items[keep].slot in ("top", "bottom"):
                other = "bottom" if c.items[keep].slot == "top" else "top"
                slots = list(dict.fromkeys([*slots, other]))
        money = budget - sum(float(c.price[i]) for i in fixed.values()) if budget else None

        allowed = self._allowed(gender)
        if avoid_brand:
            allowed &= ~np.char.startswith(c.brand_key, avoid_brand)
        pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for s in slots:
            idx = np.where(allowed & (c.slot == s))[0]
            if not len(idx):
                continue
            q = h.translate(look, s, domain)
            if crops and s in crops:
                q = unit(q + crop_weight() * h.centre(crops[s], domain))
            score = _z(h.in_slot(c.vectors[idx], s) @ q)
            if self.taste is not None:
                score = score + self.taste.scores(c.vectors[idx])
            order = np.argsort(-score)
            pools[s] = (idx[order], score[order])
        chosen, dropped = self._afford(pools, money) if money is None or money > 0 else ({}, list(pools))
        chosen = {**fixed, **chosen}

        out = []
        spent = sum(float(c.price[i]) for i in chosen.values())
        for s in sorted(chosen, key=SLOTS.index):
            i = chosen[s]
            room = None if budget is None else budget - spent + float(c.price[i])
            opts = [i] if s in fixed else self._options(pools[s], i, room)
            out.append(dict(slot=s, label=SLOT_WORD[s], kept=s in fixed, options=self._cards(opts, look, domain)))
        total = sum(o["options"][0]["price"] for o in out)
        was = sum(o["options"][0]["old"] or o["options"][0]["price"] for o in out)
        note = ""
        if not out:
            note = "Nothing in stock fits this budget." if budget else "Nothing in stock fits this look."
        elif dropped:
            note = "Left out to stay within budget: " + ", ".join(SLOT_WORD[s].lower() for s in dropped) + "."
        line = "; ".join(f"{o['label']}: {o['options'][0]['brand']} {o['options'][0]['title']} "
                         f"({o['options'][0]['price']} €)" for o in out)
        return dict(type="outfit", title=title, reference=reference, slots=out, budget=budget, total=total, was=was,
                    gender=gender, note=note, as_of=c.as_of,
                    text=f"{title}. {line}. Total {total} €." if out else f"{title}. {note}")

    def spirit(self, house: str, *, budget: float | None = None, gender: str | None = None,
               variant: int = 0) -> dict:
        """A house's recent handwriting, bought from other brands."""
        house = canonical_entity(house)
        if self.archive is None:
            return self._grid(house_label(house), [], note="The runway archive is not on this machine.")
        i = self._typical(house, gender, variant)
        if i is None:
            return self._grid(house_label(house), [], note=f"No {house_label(house)} looks in the archive.")
        ref = self._reference(i)
        return dict(self.shop_look(self.archive.V[i], domain="runway", budget=budget,
                                   gender=gender or str(self.archive.gender[i]), avoid_brand=house,
                                   title=f"In the spirit of {house_label(house)}", reference=ref),
                    again=dict(house=house, budget=budget, gender=gender, variant=variant + 1))

    def around(self, item_id: int, *, house: str | None = None, budget: float | None = None,
               gender: str | None = None, variant: int = 0) -> dict:
        """An outfit around one garment, taken from a runway look that wears something like it."""
        c = self.catalog
        row = self._row(item_id)
        it = c.items[row]
        slot = it.slot
        if self.archive is None or not slot or not c.heads.has_slot(slot):
            return self._grid(f"{it.brand} {it.title}", [], note="No runway reference for this kind of piece.")
        gender = gender or (it.gender if it.gender in ("men", "women") else None)
        score = self.archive.wearing(c.heads.in_slot(c.vectors[row], slot), slot)
        picks = self.archive.pick(score, house=house, gender=gender, slot=slot, since=2005 if house else 2012, n=8)
        if not picks:
            return self._grid(f"{it.brand} {it.title}", [], note="No runway look wears something close enough.")
        i = picks[variant % len(picks)]
        who = f", the {house_label(house)} way" if house else ""
        return dict(self.shop_look(self.archive.V[i], domain="runway", budget=budget,
                                   gender=gender or str(self.archive.gender[i]), keep=row,
                                   title=f"Around the {it.brand} piece{who}", reference=self._reference(i)),
                    again=dict(item_id=item_id, house=house, budget=budget, gender=gender, variant=variant + 1))

    def outfit(self, q: ShopQuery, variant: int = 0) -> dict:
        """An outfit from words: the runway look that fits them best, shopped within the budget."""
        emb = self._embedder()
        if self.archive is None or emb is None:
            return self.search(q)
        text = english(q) or "a well-composed outfit"
        vec = emb.encode_texts([f"an outfit, {text}"])[0]
        house = q.brand if q.brand in self.archive.houses else None
        picks = self.archive.pick(self.archive.centred @ vec, gender=q.gender, house=house, since=2012, n=8)
        if not picks:
            return self.search(q)
        i = picks[variant % len(picks)]
        return dict(self.shop_look(self.archive.V[i], domain="runway", budget=q.max_price,
                                   gender=q.gender or str(self.archive.gender[i]),
                                   title=(q.text or "An outfit").strip().capitalize(), reference=self._reference(i)),
                    again=dict(query=q.raw, budget=q.max_price, gender=q.gender, variant=variant + 1))

    def pieces(self, wanted: Sequence[dict], *, budget: float | None = None, gender: str | None = None,
               title: str = "Shop these pieces") -> dict:
        """Finds real products for the pieces of a styling card (``[{"slot", "item"}, …]``)."""
        out, c = [], self.catalog
        parsed = [(w, self.parse(str(w.get("item", "")))) for w in wanted]
        share = budget / max(1, len(parsed)) * 1.4 if budget else None
        for w, q in parsed:
            q.gender, q.max_price = gender or q.gender, q.max_price or share
            found = self.search(q, n=OPTIONS)["items"] if q.kind else []
            if found:
                slot = SLOT_OF.get(q.kind, q.kind)
                out.append(dict(slot=slot, label=str(w.get("slot") or SLOT_WORD.get(slot, slot)).capitalize(),
                                kept=False, wanted=str(w.get("item", "")), options=found))
        total = sum(o["options"][0]["price"] for o in out)
        was = sum(o["options"][0]["old"] or o["options"][0]["price"] for o in out)
        missed = len(parsed) - len(out)
        return dict(type="outfit", title=title, reference=None, slots=out, budget=budget, total=total, was=was,
                    gender=gender, as_of=c.as_of,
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

    def _slots_in(self, look: np.ndarray, domain: str) -> list[str]:
        p = self.catalog.heads.presence(look, domain)
        body = ["dress"] if p["dress"] > max(p["bottom"], 0.5) else ["top", "bottom"]
        return [*(["outer"] if p["outer"] > 0.5 else []), *body, "shoes", *(s for s in ("bag", "hat") if p[s] > 0.5)]

    def _typical(self, house: str, gender: str | None, variant: int = 0) -> int | None:
        if self.archive is None or house not in self.archive.houses:
            return None
        score, since = self.archive.spirit(house, gender=gender)
        picks = (self.archive.pick(score, house=house, gender=gender, since=since, n=12)
                 or self.archive.pick(score, house=house, since=since, n=12))
        return picks[variant % len(picks)] if picks else None

    def _reference(self, i: int) -> dict:
        return dict(look=i, title=self.archive.title(i), image=f"/shop/runway/{i}.jpg")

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
                about=self._about(it.brand), vote=votes.get(it.id, 0)))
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
    return "was-price as the shop states it" if discount else ""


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


def build_shopper(kg: Any | None = None, embedder: Callable[[], Any] | None = None) -> Shopper:
    """The default shopper over the live radar database and the local runway archive."""
    catalog = Catalog()
    return Shopper(catalog, LookArchive.load(catalog.heads), kg=kg, embedder=embedder, taste=Taste())
