"""The colours worn in a picture, read from its pixels: which, in which part of the outfit, and how sure.

The embedding knows that a look has a green jacket only as well as street photos taught it; on a runway
(coloured light, unusual clothes) the pixels know better. With the garment segmenter every garment is
measured on its own; without it the figure is cut out and measured in bands from the shoulders down.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from fg.shop.vocab import colour_name
from fg.vision.cutout import grabcut, plain_background

#: Which part of a standing figure (0 = top of the head, 1 = soles) shows what.
BANDS = {"outer": (.18, .42), "top": (.18, .40), "dress": (.22, .72), "bottom": (.52, .76), "shoes": (.93, 1.)}
_LABELS = {"Upper-clothes": ("outer", "top"), "Skirt": ("bottom",), "Pants": ("bottom",), "Dress": ("dress",),
           "Left-shoe": ("shoes",), "Right-shoe": ("shoes",), "Bag": ("bag",), "Hat": ("hat",)}
HEIGHT = 260


@lru_cache(maxsize=1)
def _names() -> tuple[np.ndarray, list[str]]:
    """Name of every colour on a 16-level grid: ``(index of the name, names)``."""
    names: list[str] = []
    grid = np.empty(4096, np.int16)
    for i in range(4096):
        n = colour_name("#%02x%02x%02x" % tuple(17 * v for v in (i >> 8, i >> 4 & 15, i & 15)))
        if n not in names:
            names.append(n)
        grid[i] = names.index(n)
    return grid, names


def shares(pixels: np.ndarray) -> dict[str, float]:
    """``{colour: share}`` of an ``(n, 3)`` array of RGB pixels."""
    grid, names = _names()
    q = (pixels.astype(np.int32) + 8).clip(0, 255) // 17
    n = np.bincount(grid[(q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]], minlength=len(names))
    return {c: float(k / max(1, len(pixels))) for c, k in zip(names, n)}


def worn(image: Any, segmenter: Any = None) -> dict[str, dict[str, float]]:
    """``{slot: {colour: share}}`` for the person in *image*; slots that cannot be told apart are left out."""
    im = image.convert("RGB")
    im = im.resize((max(60, round(im.width * HEIGHT / im.height)), HEIGHT))
    a = np.asarray(im)
    if segmenter is not None:
        parts: dict[str, list[np.ndarray]] = {}
        for label, mask in segmenter.masks(im).items():
            for slot in _LABELS.get(label, ()):
                if mask.sum() > 40:
                    parts.setdefault(slot, []).append(a[mask])
        if parts:
            return {s: shares(np.concatenate(p)) for s, p in parts.items()}
    mask = None
    if a[:4].mean() > 170:
        mask = plain_background(a)
    if mask is None or not .05 < mask.mean() < .8:
        mask = grabcut(a)
    if mask is None or not .04 < mask.mean() < .8:
        return {}
    rows = np.where(mask.sum(1) > 3)[0]
    top, tall = rows[0], rows[-1] - rows[0] + 1
    if tall < .55 * HEIGHT:                                   # not a standing figure
        return {}
    out = {}
    for slot, (lo, hi) in BANDS.items():
        r = slice(int(top + lo * tall), max(int(top + hi * tall), int(top + lo * tall) + 2))
        band = mask[r]
        xs = np.where(band)[1]
        if len(xs) < 40:
            continue
        lo_x, hi_x = np.quantile(xs, (.2, .8))                # the middle: arms, bags and leftovers hang outside
        inner = band.copy()
        inner[:, :int(lo_x)] = inner[:, int(hi_x) + 1:] = False
        out[slot] = shares(a[r][inner])
    return out
