"""The live catalogue — FashionDealRadar's database, opened read-only.

The radar's worker keeps writing to the same SQLite file; nothing here ever does. The database is
in WAL mode, so reading never blocks the scraper. Loading everything (offers and 768-d vectors of
~100k products) takes about a second, so there is no cache to invalidate: the file's timestamp is
checked at most once a minute and the catalogue is simply read again when it has changed.

What is kept: products in stock that their shop still listed ``FRESH_DAYS`` before its last scrape
(relative to the scrape, not to today, so a radar that has been off for a while still works — every
answer carries the date its prices were seen).
"""
from __future__ import annotations

import datetime as dt
import html
import json
import logging
import re
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fg.config import settings
from fg.kg.schema import canonical_entity
from fg.shop.heads import ShopHeads, unit
from fg.shop.vocab import SLOT_OF, colour_of

logger: logging.Logger = logging.getLogger(__name__)

FRESH_DAYS = 9          # the radar re-reads whole catalogues weekly
CHECK_EVERY_S = 60.0
SAME_ITEM = 0.92        # cosine above which two shops' offers are taken as the same garment
MIN_MARGIN = {"kind": 0.1, "colour": 0.15, "gender": 0.2}   # a filled-in label must be this clear
OVERRULE_KIND = 0.45    # ...and this clear to correct a label the shop's title suggested
#: Static rates, like the radar's own ``config/resale.yaml``.
FX = {"EUR": 1.0, "GBP": 1.17, "USD": 0.92, "SEK": 0.088, "CHF": 1.06, "DKK": 0.134, "PLN": 0.23, "CZK": 0.040,
      "UAH": 0.021}

_JUNK_TITLE = {"", "-", "previous", "cyber deal", "nordstrom", "new"}
_NOT_FASHION = re.compile(
    r"\b(serum|parfum|perfume|fragrance|eau|cologne|toothbrush|shampoo|lip\w*|mascara|moisturi[sz]er|candle|makeup|"
    r"foundation|concealer|eyeliner|skincare|spf ?\d+|nail polish|hair ?dryer|diffuser|refill|"
    r"gift ?card|gift with|gutschein|voucher|code|sticker|keyring|key ring|keychain|schlüsselanh\w*|llavero|portachiavi|"
    r"boxers?|briefs?|thong|bralette|lingerie|socks?|socken|calzini|calcetines)\b", re.I)


@dataclass(slots=True)
class Item:
    """One product offer (the cheapest of its twins across shops)."""

    id: int
    brand: str
    title: str
    url: str
    image: str
    shop: str
    price: float                      # EUR
    old_price: float | None           # EUR, the shop's crossed-out price
    seen: str                         # ISO date the price was last seen
    sizes: tuple[str, ...]
    kind_raw: str | None              # as the radar labelled it
    colour_raw: str | None
    gender_raw: str | None
    kind: str | None = None           # after the heads filled the gaps
    colour: str | None = None
    gender: str | None = None         # men | women | unisex | None
    brand_key: str = ""               # node key in the knowledge graph
    also_at: list[tuple[str, float]] = field(default_factory=list)

    @property
    def slot(self) -> str | None:
        return SLOT_OF.get(self.kind or "")

    @property
    def discount(self) -> float:
        return 1 - self.price / self.old_price if self.old_price and self.old_price > self.price else 0.0


def _backup_path() -> Path:
    return settings.data_dir / "shop" / "radar_backup.db"


def _count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with _open(path) as c:
            return c.execute("SELECT count(*) FROM product_embeddings").fetchone()[0]
    except sqlite3.Error as exc:
        logger.warning("cannot read %s (%s)", path, exc)
        return 0


def resolve_db(path: str | Path | None = None) -> Path | None:
    """The database to read: the live one, or the local backup if the live one is missing or empty."""
    if path:
        return Path(path)
    for p in (Path(settings.radar_db), _backup_path()):
        if _count(p):
            return p
    return None


def backup(source: Path | None = None) -> tuple[Path, int]:
    """Copies the live database into ``data/shop``: ``(path, products)``. The radar deletes what it has not
    seen for 30 days, so a pause in scraping can empty it; a copy never replaces a much fuller one."""
    src, out = Path(source or settings.radar_db), _backup_path()
    n, old = _count(src), _count(out)
    if not n or n < old / 2:
        raise ValueError(f"{src} holds {n} products and the existing copy {old}; the copy was left as it is")
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    part.unlink(missing_ok=True)
    c = _open(src)
    try:
        c.execute("VACUUM INTO ?", (str(part),))
    finally:
        c.close()
    part.replace(out)
    return out, n


def _open(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False, timeout=30)


def clean_title(title: str, brand: str) -> tuple[str, str]:
    """``(brand, title)`` fit for display. Some shops put the product name into the brand field and a
    promo label ("Cyber Deal") into the title; many repeat the brand at the start of the title."""
    t = re.sub(r"\s+", " ", html.unescape(title or "")).strip()
    b = re.sub(r"\s+", " ", html.unescape(brand or "")).strip()
    if t.lower() in _JUNK_TITLE:
        t, b = b, ""
    elif t and len(t) < len(b) and b.lower().startswith(t.lower()):
        t, b = b, t
    if b and t.lower().startswith(b.lower()) and len(t) > len(b) + 2:
        t = t[len(b):].lstrip(" -–—:|")
    b = re.sub(r"\s+(women|men|pre-?\s?loved)$", "", b, flags=re.I)      # "Diesel Women" is Diesel
    if t.isupper() and len(t) > 4:
        t = t.capitalize()
    if b.isupper() and len(b) > 4 and " " in b:
        b = b.title()
    return b, t


class Catalog:
    """In-memory view of the radar database: items, vectors, and simple lookups.

    Attributes:
        items: Offers, parallel to the rows of ``vectors``.
        vectors: L2-normalised product vectors (photo + 0.6 × title), ``(N, 768)``.
        db: The file that was read (``None`` if no database is available).
    """

    def __init__(self, db: str | Path | None = None, heads: ShopHeads | None | str = "auto") -> None:
        self._asked = db
        self.heads: ShopHeads | None = ShopHeads.load() if heads == "auto" else heads
        self._training = heads is None
        self._lock = threading.Lock()
        self._checked = 0.0
        self._stamp: tuple = ()
        self.db: Path | None = None
        self.items: list[Item] = []
        self.vectors = np.empty((0, 768), np.float32)
        self.as_of: str | None = None
        self.generation = 0
        self.refresh(force=True)

    def __len__(self) -> int:
        return len(self.items)

    @property
    def ready(self) -> bool:
        return bool(self.items)

    # ---- loading ------------------------------------------------------
    def _file_stamp(self) -> tuple:
        out = []
        for p in (self.db, Path(f"{self.db}-wal")) if self.db else ():
            try:
                st = p.stat()
                out.append((st.st_mtime_ns, st.st_size))
            except FileNotFoundError:
                out.append(None)
        return tuple(out)

    def refresh(self, force: bool = False) -> bool:
        """Reads the database again if it changed (checked at most once a minute)."""
        now = time.monotonic()
        if not force and now - self._checked < CHECK_EVERY_S:
            return False
        with self._lock:
            self._checked = now
            db = resolve_db(self._asked) if force or not self.db or not self.db.exists() else self.db
            if db is None:
                return False
            changed = db != self.db
            self.db = db
            stamp = self._file_stamp()
            if not force and not changed and stamp == self._stamp:
                return False
            t0 = time.perf_counter()
            try:
                self._load()
            except sqlite3.Error as exc:          # mid-migration, locked…: keep serving what we have
                logger.warning("catalogue refresh failed (%s)", exc)
                return False
            self._stamp = stamp
            self.generation += 1
            logger.info("catalogue: %d items from %s in %.1fs", len(self), db.name, time.perf_counter() - t0)
            return True

    def _load(self) -> None:
        with _open(self.db) as c:
            newest = {s: dt.datetime.fromisoformat(t) for s, t in
                      c.execute("SELECT shop_id, max(last_seen) FROM products GROUP BY shop_id")}
            rows = c.execute("""
                SELECT p.id, p.shop_id, s.name, b.name, p.title, p.category, p.gender, p.colors, cp.color,
                       coalesce(p.affiliate_url, p.url), p.image_url, p.last_seen, p.canonical_id,
                       ps.price, ps.old_price, ps.currency, ps.in_stock, ps.sizes, e.vector
                FROM products p
                JOIN shops s ON s.id = p.shop_id
                JOIN product_embeddings e ON e.product_id = p.id
                JOIN (SELECT product_id, max(id) sid FROM price_snapshots GROUP BY product_id) l
                     ON l.product_id = p.id
                JOIN price_snapshots ps ON ps.id = l.sid
                LEFT JOIN brands b ON b.id = p.brand_id
                LEFT JOIN canonical_products cp ON cp.id = p.canonical_id""").fetchall()
        items, vecs, canon, shops = [], [], [], []
        for (pid, shop_id, shop, brand, title, cat, gender, colors, canon_colour, url, image, seen, canonical,
             price, old, cur, in_stock, sizes, vector) in rows:
            if gender == "kids" or not image or len(vector) != 1536:
                continue
            fresh = newest[shop_id] - dt.datetime.fromisoformat(seen) <= dt.timedelta(days=FRESH_DAYS)
            if not self._training and not (in_stock and fresh):
                continue
            b, t = clean_title(title, brand or "")
            if not t or b.startswith("-") or _NOT_FASHION.search(f"{t} {b}"):
                continue
            rate = FX.get(cur, 1.0)
            price = float(price) * rate
            if price < 5:
                continue
            colour = colour_of(_first(colors)) or colour_of(canon_colour or "") or colour_of(t, last=True)
            items.append(Item(
                id=pid, brand=b, title=t, url=url, image=image, shop=shop, price=price,
                old_price=float(old) * rate if old else None, seen=seen[:10], sizes=_sizes(sizes),
                kind_raw=cat, colour_raw=colour, gender_raw=gender, kind=cat, colour=colour, gender=gender,
                brand_key=canonical_entity(b) if b else ""))
            vecs.append(vector)
            canon.append(canonical)
            shops.append(shop_id)
        _find_missing_brands(items)
        V = (np.frombuffer(b"".join(vecs), np.float16).reshape(-1, 768).astype(np.float32)
             if vecs else np.empty((0, 768), np.float32))
        V = unit(V)
        if self.heads is not None and items:
            self._fill_labels(items, V)
        if not self._training:
            items, V = _merge_offers(items, V, canon, shops)
        self.items, self.vectors = items, V
        self.as_of = max((i.seen for i in items), default=None)
        self._index()

    def _fill_labels(self, items: list[Item], V: np.ndarray) -> None:
        """Fills missing kind / colour / gender, and corrects kinds the vector clearly contradicts."""
        for head, names in (("kind", self.heads.kinds), ("colour", self.heads.colours),
                            ("gender", self.heads.genders)):
            idx, margin = self.heads.tag(V, head)
            for it, j, m in zip(items, idx.tolist(), margin.tolist()):
                have = getattr(it, head)
                if (have is None and m >= MIN_MARGIN[head]) or (head == "kind" and have and m >= OVERRULE_KIND):
                    setattr(it, head, names[j])

    def _index(self) -> None:
        a = self.items
        self.by_id = {it.id: i for i, it in enumerate(a)}
        self.price = np.array([it.price for it in a], np.float32)
        self.discount = np.array([it.discount for it in a], np.float32)
        self.slot = np.array([it.slot or "" for it in a], dtype="U8")
        self.kind = np.array([it.kind or "" for it in a], dtype="U12")
        self.colour = np.array([it.colour or "" for it in a], dtype="U8")
        self.gender = np.array([it.gender or "" for it in a], dtype="U8")
        self.brand_key = np.array([it.brand_key for it in a])
        names: dict[str, list[str]] = defaultdict(list)
        for it in a:
            if it.brand_key:
                names[it.brand_key].append(it.brand)
        #: canonical key -> (display name, number of items)
        self.brands = {k: (max(set(v), key=v.count), len(v)) for k, v in names.items()}

    # ---- lookups ------------------------------------------------------
    def history(self, ids: list[int]) -> dict[int, list[tuple[str, float]]]:
        """Price history in EUR, oldest first, one point per change: ``{id: [(date, price), …]}``."""
        if not ids or self.db is None:
            return {}
        out: dict[int, list[tuple[str, float]]] = defaultdict(list)
        with _open(self.db) as c:
            q = ("SELECT product_id, scraped_at, price, currency FROM price_snapshots "
                 f"WHERE product_id IN ({','.join('?' * len(ids))}) ORDER BY product_id, id")
            for pid, at, price, cur in c.execute(q, ids):
                eur = round(float(price) * FX.get(cur, 1.0), 2)
                if not out[pid] or abs(out[pid][-1][1] - eur) > 0.01:
                    out[pid].append((at[:10], eur))
        return dict(out)

    def status(self) -> dict[str, Any]:
        """What is loaded, for the health check and the UI."""
        return {
            "ready": self.ready, "items": len(self), "brands": len(self.brands) if self.ready else 0,
            "shops": len({i.shop for i in self.items}), "as_of": self.as_of,
            "source": None if self.db is None else ("backup" if self.db == _backup_path() else "live"),
            "heads": self.heads is not None}


def _first(colors: str | None) -> str:
    """First entry of the JSON list the radar stores colours in."""
    try:
        return str((json.loads(colors or "[]") or [""])[0])
    except (ValueError, TypeError):
        return ""


def _sizes(raw: str | None) -> tuple[str, ...]:
    found = re.findall(r'"([^"]+)"', raw or "")
    return tuple(s for s in found if s.lower() not in ("u", "onesize", "one size"))[:12]


def _find_missing_brands(items: list[Item]) -> None:
    """Offers whose brand field was unusable: the brand is the known name their title starts with."""
    known = {it.brand.lower(): it.brand for it in items if len(it.brand) > 2}
    for it in items:
        if it.brand:
            continue
        words = it.title.split()
        for n in range(min(4, len(words) - 1), 0, -1):
            name = known.get(" ".join(words[:n]).lower().strip("®™"))
            if name:
                it.brand, it.title = name, " ".join(words[n:])
                it.brand_key = canonical_entity(name)
                break


def _merge_offers(items: list[Item], V: np.ndarray, canon: list, shops: list) -> tuple[list[Item], np.ndarray]:
    """Joins the same garment sold by several shops into its cheapest offer.

    The radar groups products by brand and title, which is right for "La Pochette Rond Carré" and
    wrong for the many garments called just "Cotton T-shirt"; so a pair is merged only when its
    vectors agree as well."""
    groups: dict[Any, list[int]] = defaultdict(list)
    for i, c in enumerate(canon):
        if c is not None:
            groups[c].append(i)
    drop: set[int] = set()
    for idx in groups.values():
        if len({shops[i] for i in idx}) < 2:
            continue
        idx = sorted(idx, key=lambda i: items[i].price)
        for n, i in enumerate(idx):
            if i in drop:
                continue
            for j in idx[n + 1:]:
                if j not in drop and shops[j] != shops[i] and float(V[i] @ V[j]) >= SAME_ITEM:
                    items[i].also_at.append((items[j].shop, items[j].price))
                    drop.add(j)
    keep = np.array([i not in drop for i in range(len(items))], bool)
    return [it for it, k in zip(items, keep) if k], V[keep]
