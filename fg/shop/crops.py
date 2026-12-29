"""Garment crops of a photo as extra evidence for what is worn in each slot.

The look vector mixes the colours of everything in the picture (a yellow skirt can turn into a
yellow shirt). Where the segmenter is available, each garment is cut out and embedded on its own.
How much a crop should count is an empirical question, answered by ``experiments/shop_crops.py`` on
labelled street photos; until that has been run the weight is 0 and crops are not computed at all.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from fg.config import settings
from fg.shop.heads import ShopHeads, unit

logger: logging.Logger = logging.getLogger(__name__)

_SLOT = {"Upper-clothes": "top", "Skirt": "bottom", "Pants": "bottom", "Dress": "dress", "Left-shoe": "shoes",
         "Right-shoe": "shoes", "Bag": "bag", "Hat": "hat"}
PAD = 0.06


def weight_path() -> Path:
    return settings.embeddings_dir / "shop_crops.json"


def crop_weight() -> float:
    """The measured weight of a crop next to the look's own query (0 = not measured, do not use)."""
    try:
        return float(json.loads(weight_path().read_text())["weight"])
    except (OSError, ValueError, KeyError):
        return 0.0


def boxes(regions: list[Any], outer: bool) -> dict[str, tuple[int, int, int, int]]:
    """Segmenter regions → one box per slot. The segmenter has a single class for tops and jackets;
    with ``outer`` that region is read as the jacket, which covers whatever is under it."""
    out: dict[str, tuple[int, int, int, int]] = {}
    for r in regions:
        slot = _SLOT.get(r.label)
        if slot == "top" and outer:
            slot = "outer"
        if slot is None:
            continue
        a, b = r.box, out.get(slot)
        out[slot] = tuple(a) if b is None else (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
    return out


def garment_crops(image: Any, look: np.ndarray, heads: ShopHeads, segmenter: Any, embedder: Any,
                  domain: str = "photo") -> dict[str, np.ndarray]:
    """``{slot: embedding of the cut-out garment}``; empty if the photo cannot be segmented."""
    if segmenter is None or embedder is None:
        return {}
    try:
        found = boxes(segmenter.segment(image, min_area=0.004), heads.presence(look, domain)["outer"] > 0.5)
        if not found:
            return {}
        w, h = image.size
        cuts = []
        for x0, y0, x1, y1 in found.values():
            px, py = PAD * (x1 - x0), PAD * (y1 - y0)
            cuts.append(image.crop((int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(w, x1 + px)),
                                    int(min(h, y1 + py)))))
        return dict(zip(found, unit(np.asarray(embedder.encode_images(cuts), np.float32))))
    except Exception as exc:  # noqa: BLE001 — an extra, never a reason to fail the request
        logger.warning("garment crops failed (%s)", exc)
        return {}
