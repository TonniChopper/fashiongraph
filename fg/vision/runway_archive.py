"""Runway archive — "this looks like Chanel, around 1998".

Merges the Vogue top-15 archive (87,547 looks, 1996–2023) with the local runway set (2,221 looks,
11 houses, 2001–2026) into one visual index, and fits a numpy designer head on it. The
``RunwayLinker`` picks both up automatically when present.

Measured on held-out house-years (every show of a house in a given year left out; 5 folds;
``experiments/handwriting.py``): 22 houses, chance 0.045 —

    single look   top-1 0.66   top-3 0.85      (the previous 11-house head: top-1 0.25)
    whole show    top-1 0.76
    year          k-NN median of the 25 nearest looks: off by 2.4 years on average,
                  right decade 75%, within 3 years 79%

Houses with only a few recent shows (Acne, Bottega Veneta, Celine, Marni, Rick Owens, Jacquemus,
Loewe) are rarely recognised: they need more shows in the archive.

    python -m fg.vision.runway_archive build        # index + head (numpy, ~1 min)
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np

from fg.config import settings
from fg.vision.index import VisualIndex
from fg.vision.runway_classifier import RunwayClassifier

logger: logging.Logger = logging.getLogger(__name__)

ARCHIVE_INDEX = "runway_archive_fashionsiglip.npz"
ARCHIVE_HEAD = "runway_archive_designer_head.npz"
VOGUE = "vogue_top15_fashionsiglip.npz"
DISPLAY = {"christian dior": "Dior", "dior": "Dior", "calvin klein collection": "Calvin Klein",
           "calvin klein": "Calvin Klein", "armani prive": "Giorgio Armani", "hermes": "Hermès",
           "louis vuitton": "Louis Vuitton", "saint laurent": "Saint Laurent",
           "alexander mcqueen": "Alexander McQueen", "ralph lauren": "Ralph Lauren"}
DROP = {"versace by fendi"}


def archive_index_path() -> Path:
    return settings.embeddings_dir / ARCHIVE_INDEX


def archive_head_path() -> Path:
    return settings.embeddings_dir / ARCHIVE_HEAD


def _display(house: str) -> str:
    return DISPLAY.get(house.lower(), house.title() if house.islower() else house)


def build_archive_index(out: Path | None = None) -> VisualIndex:
    """Merges the Vogue archive and the local runway index (no re-embedding)."""
    emb_dir = settings.embeddings_dir
    d = np.load(emb_dir / VOGUE, allow_pickle=True)
    vm = json.loads(str(d["metadata"]))
    keep = np.array([m["house"] not in DROP for m in vm])
    E = [d["embeddings"][keep].astype(np.float32)]
    meta = []
    for m in (m for m, k in zip(vm, keep) if k):
        house, show = _display(m["house"]), m["show"].title().replace("Ready To Wear", "Ready-to-Wear")
        meta.append(dict(source="vogue_top15", designer=house, show=show, year=m["year"], type=m["type"],
                         title=f"{house} — {show}"))
    loc = np.load(emb_dir / settings.runway_index_name, allow_pickle=True)
    for m in json.loads(str(loc["metadata"])):
        y = re.search(r"(19|20)\d\d", f"{m.get('show', '')} {m.get('season', '')}")
        meta.append(dict(m, designer=_display(m.get("designer", "")), year=int(y.group()) if y else -1))
    E.append(loc["embeddings"].astype(np.float32))
    index = VisualIndex(np.concatenate(E), meta)
    index.save(out or archive_index_path())
    return index


def fit_designer_head(index: VisualIndex, l2: float = 10.0, seed: int = 0) -> RunwayClassifier:
    """Ridge one-vs-rest head on the raw embedding (numpy). The softmax temperature is fitted on
    held-out house-years (20%), so the probabilities are not overconfident; the weights are then
    refitted on everything."""
    X = np.c_[index.embeddings.astype(np.float64), np.ones(len(index))]
    y = np.array([m["designer"] for m in index.metadata])
    unit = np.array([f"{m['designer']}|{m.get('year')}" for m in index.metadata])
    classes = sorted(set(y))
    yi = np.searchsorted(classes, y)
    Y = np.eye(len(classes))[yi]

    def ridge(m):
        return np.linalg.solve(X[m].T @ X[m] + l2 * np.eye(X.shape[1]), X[m].T @ Y[m])
    rng = np.random.default_rng(seed)
    units = np.unique(unit)
    held = np.isin(unit, rng.choice(units, len(units) // 5, replace=False))
    S = X[held] @ ridge(~held)
    best, tau = -np.inf, 1.0
    for t in np.geomspace(1, 200, 60):
        L = S * t
        L -= L.max(1, keepdims=True)
        ll = (L[np.arange(len(L)), yi[held]] - np.log(np.exp(L).sum(1))).mean()
        if ll > best:
            best, tau = ll, t
    W = ridge(np.ones(len(X), bool))
    logger.info("designer head: %d houses, temperature %.1f (held-out log-lik %.3f, held-out top-1 %.3f)",
                len(classes), tau, best, float((S.argmax(1) == yi[held]).mean()))
    return RunwayClassifier(classes, (W[:-1].T * tau).astype(np.float32), (W[-1] * tau).astype(np.float32))


def estimate_era(hits: list[dict], designer: str | None = None) -> dict | None:
    """Year estimate from nearest archive looks (median), preferably of the given house."""
    pool = [h for h in hits if h.get("year", -1) > 0 and (designer is None or h.get("designer") == designer)]
    if len(pool) < 3:
        pool = [h for h in hits if h.get("year", -1) > 0]
    if not pool:
        return None
    years = np.array([h["year"] for h in pool])
    year = int(np.median(years))
    lo, hi = int(np.percentile(years, 25)), int(np.percentile(years, 75))
    decade = f"{year // 10 * 10}s"
    part = "early" if year % 10 <= 3 else "mid" if year % 10 <= 6 else "late"
    shows = Counter(h.get("title") for h in pool).most_common(3)
    return dict(year=year, range=(lo, hi), label=f"{part} {decade} (≈{year})",
                closest_shows=[s for s, _ in shows], n=len(pool))


def main() -> None:
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Build the runway archive index + designer head.")
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args()
    index = build_archive_index()
    fit_designer_head(index).save(archive_head_path())
    print(f"archive: {len(index)} looks -> {archive_index_path()}; head -> {archive_head_path()}")


if __name__ == "__main__":
    main()
