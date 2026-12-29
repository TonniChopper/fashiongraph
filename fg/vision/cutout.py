"""Scissors: cut the subject of a picture out of its background.

Three ways, cheapest first: a plain studio background is peeled off from the edges; a person is cut out
with the garment segmenter; anything else goes to GrabCut, which separates colours in the middle from
colours at the rim. If none gives a believable shape, nothing is cut and the person uses the lasso.
"""
from __future__ import annotations

from typing import Any

import numpy as np

SIDE = 720            # working size; plenty for a moodboard


def plain_background(rgb: np.ndarray, tolerance: float = 16.0) -> np.ndarray | None:
    """Foreground mask of a picture on an even background, ``None`` if the rim is not even."""
    from scipy import ndimage as nd
    a = rgb.astype(np.float32)
    rim = np.concatenate([a[:4].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3), a[-4:].reshape(-1, 3)])
    base = np.median(rim, 0)
    if (np.abs(rim - base).max(1) < tolerance).mean() < 0.7:
        return None
    near = np.abs(a - base).max(2) < tolerance
    parts, _ = nd.label(near)
    touching = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    return ~np.isin(parts, touching[touching > 0])


def grabcut(rgb: np.ndarray) -> np.ndarray | None:
    """Foreground mask from colour statistics, assuming the subject is in the middle."""
    try:
        import cv2
    except ImportError:
        return None
    if rgb.std() < 6:                          # nothing to tell apart
        return None
    h, w = rgb.shape[:2]
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[int(.04 * h):int(.98 * h), int(.14 * w):int(.86 * w)] = cv2.GC_PR_FGD
    mask[:, :int(.05 * w)] = mask[:, int(.95 * w):] = cv2.GC_BGD
    mask[:max(1, int(.02 * h))] = cv2.GC_BGD
    mask[int(.2 * h):int(.8 * h), int(.44 * w):int(.56 * w)] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(rgb[:, :, ::-1].copy(), mask, None, bg, fg, 5, cv2.GC_INIT_WITH_MASK)
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))


def _whole(mask: np.ndarray) -> np.ndarray:
    """Keeps the large pieces, fills pinholes and smooths the outline."""
    from scipy import ndimage as nd
    mask = nd.binary_opening(mask, iterations=1)
    parts, n = nd.label(mask)
    if n:
        size = np.bincount(parts.ravel())
        size[0] = 0
        mask = np.isin(parts, np.where(size >= .06 * size.max())[0])
    holes, n = nd.label(~mask)
    if n:
        size = np.bincount(holes.ravel())
        mask |= np.isin(holes, np.where(size < .0015 * mask.size)[0])
    return nd.gaussian_filter(mask.astype(np.float32), 1.0) > .5


def cut_out(image: Any, segmenter: Any = None, what: str = "figure") -> tuple[Any, str] | None:
    """``(transparent picture trimmed to the subject, how it was cut)``, or ``None``.

    Args:
        what: ``"figure"`` for the whole subject, ``"clothes"`` for the garments without the person."""
    from PIL import Image
    from scipy import ndimage as nd
    im = image.convert("RGB")
    im.thumbnail((SIDE, SIDE))
    rgb = np.asarray(im)
    ways = [("segmenter", lambda: segmenter.mask(im, clothes=True) if segmenter is not None else None)]
    if what != "clothes":
        ways = [("background", lambda: plain_background(rgb)),
                ("segmenter", lambda: segmenter.mask(im) if segmenter is not None else None),
                ("colours", lambda: grabcut(rgb))]
    for how, way in ways:
        mask = way()
        if mask is None:
            continue
        mask = _whole(mask)
        if not .03 < mask.mean() < .93:
            continue
        soft = np.clip(nd.gaussian_filter(nd.binary_erosion(mask).astype(np.float32), .8), 0, 1)
        out = Image.fromarray(np.dstack([rgb, (soft * 255).astype(np.uint8)]), "RGBA")
        ys, xs = np.where(mask)
        return out.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)), how
    return None
