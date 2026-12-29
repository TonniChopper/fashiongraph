"""The runway archive as a wardrobe of references: 87k dated looks, searchable by what is worn.

A model that scores "what goes with this jacket" does not beat "suggest something black" (see
``docs/SHOP.md``). A stylist who once dressed someone in a similar jacket does. So instead of
inventing combinations, the shop finds a real runway look that wears something close to the piece
and shops the rest of *that* look.
"""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from fg.config import settings
from fg.kg.schema import canonical_entity
from fg.shop.heads import LOOK_WEIGHT, ShopHeads, unit

logger: logging.Logger = logging.getLogger(__name__)

EMBEDDINGS = "vogue_top15_fashionsiglip.npz"
IMAGES = Path("raw") / "vogue_top15" / "data"
_NAMES = {"christian dior": "Dior", "calvin klein collection": "Calvin Klein", "armani prive": "Armani Privé",
          "hermes": "Hermès", "versace by fendi": "Versace by Fendi"}


class LookArchive:
    """Runway looks: vectors, house / year / type, and thumbnails from the local dataset files."""

    def __init__(self, vectors: np.ndarray, meta: list[dict], heads: ShopHeads) -> None:
        self.V = unit(np.asarray(vectors, np.float32))
        self.meta = meta
        self.heads = heads
        self.centred = heads.centre(self.V, "runway")
        self.house = np.array([m["house"] for m in meta])
        self.key = np.array([canonical_entity("dior" if m["house"] == "christian dior" else m["house"])
                             for m in meta])
        self.year = np.array([m["year"] for m in meta])
        #: Lookbook seasons are often shot in groups; as a reference one person has to be in the picture.
        self.single = ~np.isin([m.get("type", "") for m in meta], ["pre-fall", "resort"])
        x = (self.V - heads.a["runway_mean"]) @ heads.a["look_gender_w"] + heads.a["look_gender_b"]
        typ = np.array([m.get("type", "") for m in meta])
        self.gender = np.where(typ == "menswear", "men", np.where(typ == "ready-to-wear",
                                                                  np.where(x > 1.5, "men", "women"), "women"))
        z = (self.V - heads.a["runway_mean"]) @ heads.a["presence_W"] + heads.a["presence_b"]
        self.shows = {s: z[:, j] > 0 for j, s in enumerate(heads.presence_slots)}
        self._norms: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def load(cls, heads: ShopHeads | None) -> "LookArchive | None":
        p = settings.embeddings_dir / EMBEDDINGS
        if heads is None or not p.exists():
            return None
        d = np.load(p, allow_pickle=True)
        return cls(d["embeddings"], json.loads(str(d["metadata"])), heads)

    @property
    def houses(self) -> list[str]:
        """Canonical keys of the houses in the archive."""
        return sorted(set(self.key.tolist()))

    def title(self, i: int) -> str:
        m = self.meta[i]
        house = _NAMES.get(m["house"], m["house"].title().replace("Mcqueen", "McQueen"))
        show = m["show"].title().replace("Ready To Wear", "Ready-to-Wear")
        return f"{house} — {show}"

    # ---- finding references -------------------------------------------
    def wearing(self, product: np.ndarray, slot: str) -> np.ndarray:
        """How close the garment every look shows in *slot* is to a product (vector from
        :meth:`ShopHeads.in_slot`). Same as translating all looks, without building the vectors."""
        W, b = self.heads.a[f"{slot}_W"], self.heads.a[f"{slot}_b"]
        if slot not in self._norms:
            n1, n2 = np.empty(len(self.V), np.float32), np.empty(len(self.V), np.float32)
            for a in range(0, len(self.V), 8192):
                c = self.centred[a:a + 8192]
                t = c @ W + b
                n1[a:a + 8192] = np.linalg.norm(t, axis=1) + 1e-6
                n2[a:a + 8192] = np.linalg.norm(t / n1[a:a + 8192, None] + LOOK_WEIGHT * c, axis=1) + 1e-6
            self._norms[slot] = (n1, n2)
        n1, n2 = self._norms[slot]
        return ((self.centred @ (W @ product) + b @ product) / n1 + LOOK_WEIGHT * (self.centred @ product)) / n2

    def pick(self, score: np.ndarray, *, house: str | None = None, gender: str | None = None,
             slot: str | None = None, since: int = 0, n: int = 6) -> list[int]:
        """The best looks by *score* that satisfy the filters, at most one per show."""
        ok = (self.year >= since) & self.single
        if house:
            ok &= self.key == house
        if gender in ("men", "women"):
            ok &= self.gender == gender
        if slot and slot in self.shows:
            ok &= self.shows[slot]
        idx = np.where(ok)[0]
        out, shows = [], set()
        for i in idx[np.argsort(-score[idx])]:
            show = (self.meta[i]["house"], self.meta[i]["show"])
            if show not in shows:
                shows.add(show)
                out.append(int(i))
            if len(out) == n:
                break
        return out

    def spirit(self, house: str, *, gender: str | None = None, years: int = 5) -> tuple[np.ndarray, int]:
        """``(typicality of every look for the house's recent shows, first year counted)``."""
        own = self.key == house
        since = int(self.year[own].max()) - years + 1
        recent = own & (self.year >= since)
        if gender in ("men", "women") and (recent & (self.gender == gender)).sum() >= 30:
            recent &= self.gender == gender
        return self.centred @ unit(self.centred[recent].mean(0)), since

    def by_decade(self, house: str, n: int = 4) -> dict[str, list[int]]:
        """Typical looks of a house for every decade it shows in: ``{"1990s": [look, …]}``."""
        out = {}
        own = (self.key == house) & self.single
        for start in sorted({int(y) // 10 * 10 for y in self.year[own]}):
            then = own & (self.year // 10 * 10 == start)
            score = np.where(then, self.centred @ unit(self.centred[then].mean(0)), -9.0)
            out[f"{start}s"] = [i for i in self.pick(score, house=house, since=start, n=n) if then[i]]
        return out

    # ---- thumbnails ---------------------------------------------------
    @staticmethod
    def image(i: int) -> bytes | None:
        """JPEG bytes of look *i*, straight from the dataset files (``None`` if they are not here)."""
        return _image(i)


@lru_cache(maxsize=1)
def _groups() -> list[tuple[str, int, int, int]]:
    """``(file, row group, first look, last look + 1)`` over all files, in embedding order."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return []
    out, at = [], 0
    for f in sorted((settings.data_dir / IMAGES).glob("*.parquet")):
        md = pq.ParquetFile(f).metadata
        for g in range(md.num_row_groups):
            n = md.row_group(g).num_rows
            out.append((str(f), g, at, at + n))
            at += n
    return out


@lru_cache(maxsize=12)
def _row_group(file: str, group: int) -> list[bytes]:
    import pyarrow.parquet as pq
    col = pq.ParquetFile(file).read_row_group(group, columns=["image"]).column("image")
    return [v["bytes"] for v in col.to_pylist()]


@lru_cache(maxsize=256)
def _image(i: int) -> bytes | None:
    for file, group, a, b in _groups():
        if a <= i < b:
            return _row_group(file, group)[i - a]
    return None


def house_label(key: str) -> str:
    """Display name of a canonical house key."""
    return {"dior": "Dior", "hermes": "Hermès", "alexander mcqueen": "Alexander McQueen"}.get(
        key, re.sub(r"\b\w", lambda m: m.group().upper(), key))
