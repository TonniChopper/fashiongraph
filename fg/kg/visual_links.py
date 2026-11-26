"""Visual relations from runway photos: FashionSigLIP centroids of every collection (87,547 looks of
data/embeddings/vogue_top15_fashionsiglip.npz).

* house ``resembles`` house — the two houses whose average look is closest (cosine of house centroids);
* collection ``resembles`` an earlier collection — its nearest collection shown at least ``min_gap`` years
  before, kept only when that similarity is in the top ``keep`` share of all such best matches. Read it as
  "this show echoes that one": revivals inside a house, or one house picking up another's earlier look.

Photo style also changes by era (lighting, cameras), which pulls collections of the same years together; the
year gap and the threshold keep the strongest cross-time matches only. Used by ``fg.kg.infer``.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fg.kg.schema import canonical_entity, normalize_entity

NPZ = Path("data/embeddings/vogue_top15_fashionsiglip.npz")
#: Dataset house names -> KG house keys (the KG's collection keys are "<house key> <show>").
HOUSE_ALIAS = {"christian dior": "dior", "calvin klein collection": "calvin klein", "armani prive": "giorgio armani",
               "versace by fendi": "versace"}


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def centroids(npz: Path = NPZ) -> tuple[list[str], list[str], list[int], np.ndarray]:
    """(collection keys, house keys, years, unit centroids), menswear included as its own collections."""
    z = np.load(npz, allow_pickle=True)
    meta, emb = json.loads(str(z["metadata"])), z["embeddings"]
    groups = defaultdict(list)
    for i, m in enumerate(meta):
        if m["house"] != "versace by fendi":  # 50 looks of a one-off collaboration show
            groups[(m["house"], m["show"], m["year"])].append(i)
    keys, houses, years, cents = [], [], [], []
    for (house, show, year), idx in groups.items():
        h = HOUSE_ALIAS.get(house, canonical_entity(house))
        keys.append(normalize_entity(f"{h} {show}"))
        houses.append(h)
        years.append(int(year))
        cents.append(_unit(emb[idx].astype(np.float32)).mean(0))
    return keys, houses, years, _unit(np.stack(cents))


def links(keys, houses, years, C, min_gap: int = 5, keep: float = 0.25, top_houses: int = 2):
    """[(subject, 'resembles', object, cosine)] for houses and collections."""
    out = []
    hs = sorted(set(houses))
    H = _unit(np.stack([C[[i for i, h in enumerate(houses) if h == x]].mean(0) for x in hs]))
    S = H @ H.T
    np.fill_diagonal(S, -1)
    for i, h in enumerate(hs):
        for j in np.argsort(-S[i])[:top_houses]:
            out.append((h, "resembles", hs[j], float(S[i, j])))
    Y = np.array(years)
    sims = C @ C.T
    best = []
    for i in range(len(keys)):
        ok = np.where(Y <= Y[i] - min_gap)[0]
        if len(ok):
            j = ok[np.argmax(sims[i, ok])]
            best.append((i, j, float(sims[i, j])))
    if best:
        cut = np.quantile([b[2] for b in best], 1 - keep)
        out += [(keys[i], "resembles", keys[j], s) for i, j, s in best if s >= cut]
    return out
