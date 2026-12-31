"""The pictures on the canvas, for the stylist: their bytes from any address the board uses, and what they show.

The front end sends, with every request, the addresses of the pictures of each canvas thing. Here they are
read back (uploads, runway looks, street photos, shop photos, data URLs) and described in words without a
language model: the FashionSigLIP encoder compares a picture with a visual vocabulary of ~190 concepts
(oversized, avant-garde, all black, draped, leather, ...). Scores are standardised over the runway archive,
so the words that come out are the ones that set *this* picture apart, not the ones every photo shares.
"""

from __future__ import annotations

import base64
import logging
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import numpy as np

from fg.config import settings

logger: logging.Logger = logging.getLogger(__name__)

#: Concepts that describe almost any outfit photo, or name a garment rather than a look.
_DULL = {"casual", "tailored", "fitted", "layered", "monochrome", "two-piece suit", "button-up shirt", "t-shirt",
         "jeans", "sneakers", "ankle boots", "top handle bag", "sunglasses", "business formal"}


def load(src: str, shopper: Any | None = None) -> bytes | None:
    """The bytes of a picture at a canvas address, or ``None`` if it cannot be read."""
    if not src or not isinstance(src, str):
        return None
    try:
        if src.startswith("data:image"):
            return base64.b64decode(src.split(",", 1)[1])
        if src.startswith("/uploads/"):
            p = settings.data_dir / "uploads" / Path(src).name
            return p.read_bytes() if p.exists() else None
        if src.startswith("/image?"):
            url = parse_qs(urlparse(src).query).get("url", [""])[0]
            return _web(url)
        if src.startswith(("http://", "https://")):
            return _web(src)
        m = re.match(r"/shop/runway/(\d+)\.jpg", src)
        if m:
            from fg.shop.looks import LookArchive
            return LookArchive.image(int(m[1]))
        m = re.match(r"/street/(\d+)\.jpg", src)
        if m and shopper is not None and getattr(shopper, "street", None) is not None:
            path = shopper.street.path(int(m[1]))
            return Path(path).read_bytes() if path else None
    except Exception as exc:  # noqa: BLE001 — a picture that cannot be read is left out, never fatal
        logger.info("picture %s unreadable (%s)", src[:80], exc)
    return None


def _web(url: str) -> bytes | None:
    from fg.tools.images import fetch_image
    return fetch_image(url) if url else None


def contact_sheet(srcs: list[str], shopper: Any | None = None, cell: int = 220, read: list[int] | None = None) -> bytes | None:
    """The pictures of a board side by side, each with its number, as one JPEG: what a vision model looks at to judge
    a whole board in one go. ``None`` if fewer than two pictures can be read. ``read`` gets the indices that opened."""
    import io

    from PIL import Image, ImageDraw
    tiles = []
    for i, s in enumerate(srcs):
        raw = load(s, shopper) if s else None
        if not raw:
            continue
        try:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        im.thumbnail((cell, cell))
        tiles.append((i + 1, im))
        if read is not None:
            read.append(i)
    if len(tiles) < 2:
        return None
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell + 8) + 8, rows * (cell + 8) + 8), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (num, im) in enumerate(tiles):
        x, y = 8 + (k % cols) * (cell + 8), 8 + (k // cols) * (cell + 8)
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        draw.rectangle([x, y, x + 34, y + 26], fill="black")
        draw.text((x + 8, y + 6), str(num), fill="white")
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=85)
    return out.getvalue()


class Reader:
    """Words for pictures from the image encoder; cached per address. Without an encoder it returns nothing."""

    def __init__(self, embedder: Callable[[], Any] | None, archive_vectors: Callable[[], np.ndarray | None] | None = None,
                 vocab: Path | None = None, cache: int = 512) -> None:
        self._embedder = embedder or (lambda: None)
        self._archive = archive_vectors or (lambda: None)
        self._vocab = vocab or settings.embeddings_dir / "visual_vocab_fashionsiglip.npz"
        self._cache: OrderedDict[str, list[str]] = OrderedDict()
        self._size = cache
        self._lock = threading.Lock()
        self._space: tuple[np.ndarray, list[str], np.ndarray, np.ndarray] | None = None

    def _ready(self) -> bool:
        if self._space is not None:
            return True
        if not self._vocab.exists():
            return False
        d = np.load(self._vocab, allow_pickle=True)
        terms = [str(t) for t in d["terms"]]
        T = d["embeddings"].astype(np.float32)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-8
        ref = self._archive()
        if ref is not None and len(ref) > 50:          # standardise each concept over real runway photos
            R = np.asarray(ref[:: max(1, len(ref) // 4000)], np.float32)
            R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-8
            S = R @ T.T
            mu, sd = S.mean(0), S.std(0) + 1e-6
        else:
            mu, sd = np.zeros(len(terms), np.float32), np.ones(len(terms), np.float32)
        self._space = (T, terms, mu, sd)
        return True

    def rank(self, srcs: list[str], text: str, shopper: Any | None = None) -> list[float] | None:
        """How well each picture fits a text (image-text similarity of the encoder), or ``None`` without an encoder.
        Pictures that cannot be read score lowest."""
        emb = self._embedder()
        if emb is None or not srcs:
            return None
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        import io
        with ThreadPoolExecutor(6) as pool:
            raws = list(pool.map(lambda s: load(s, shopper), srcs))
        imgs, where = [], []
        for i, raw in enumerate(raws):
            try:
                imgs.append(Image.open(io.BytesIO(raw)).convert("RGB")); where.append(i)
            except Exception:  # noqa: BLE001
                continue
        out = [-1.0] * len(srcs)
        if not imgs:
            return out
        V = np.asarray(emb.encode_images(imgs), np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
        t = np.asarray(emb.encode_texts([text])[0], np.float32)
        t /= np.linalg.norm(t) + 1e-8
        for i, s in zip(where, V @ t):
            out[i] = float(s)
        return out

    def words(self, srcs: list[str], shopper: Any | None = None, k: int = 6) -> list[str]:
        """What a set of pictures shows together, strongest first (e.g. ``avant-garde, all black, draped``)."""
        srcs = [s for s in srcs if s][:8]
        if not srcs:
            return []
        key = "|".join(srcs)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        emb = self._embedder()
        if emb is None or not self._ready():
            return []
        from PIL import Image
        import io
        imgs = []
        for s in srcs:
            raw = load(s, shopper)
            if raw:
                try:
                    imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                except Exception:  # noqa: BLE001
                    continue
        if not imgs:
            return []
        V = np.asarray(emb.encode_images(imgs), np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
        T, terms, mu, sd = self._space
        z = ((V @ T.T) - mu) / sd
        score = z.mean(0) + 0.5 * z.min(0)              # shared by the pictures, not one outlier
        out = [terms[j] for j in np.argsort(-score) if terms[j] not in _DULL][:k]
        with self._lock:
            self._cache[key] = out
            while len(self._cache) > self._size:
                self._cache.popitem(last=False)
        return out
