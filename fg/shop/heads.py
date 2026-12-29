"""Linear heads between "a look" and "a product", all on frozen FashionSigLIP vectors.

Two problems stand between an outfit photo and a shop catalogue:

1. **Catalogue labels are patchy.** A tenth of the products has no category, a sixth no gender and
   half no colour. ``tag`` fills the gaps from the product vector.
2. **A look is not a garment.** Its vector is a blend of everything worn plus a person and a street,
   so its nearest boots tend to miss the colour of the boots in the photo. ``translate`` maps the
   look vector to the vector of the garment worn in one slot. It is trained on street-style posts
   whose owners listed what they wear ("black Zara boots, camel coat"): for every listed garment
   the target is the centroid of the products of that kind and colour.

The translator alone forgets handwriting — "a black coat" fits every house — so the query keeps
part of the look itself (``LOOK_WEIGHT``). Measured by ``python -m fg.shop.heads train``; the
report is written next to the experiments' outputs.

Everything here is numpy; training takes about a minute on a CPU.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from fg.config import settings
from fg.shop.vocab import SLOT_OF, SLOTS, colour_of

logger: logging.Logger = logging.getLogger(__name__)

HEADS = "shop_heads.npz"
REPORT = "shop_heads_report.json"
#: Share of the look's own (centred) vector in a slot query, relative to the translated part.
LOOK_WEIGHT = 2.0


def heads_path() -> Path:
    return settings.embeddings_dir / HEADS


def unit(x: np.ndarray) -> np.ndarray:
    """L2-normalises the last axis."""
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


class ShopHeads:
    """Trained heads; ``domain`` below is ``"photo"`` (street, user photos) or ``"runway"``."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.a = arrays
        self.kinds = [str(x) for x in arrays["kind_classes"]]
        self.colours = [str(x) for x in arrays["colour_classes"]]
        self.genders = [str(x) for x in arrays["gender_classes"]]
        self.presence_slots = [str(x) for x in arrays["presence_classes"]]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ShopHeads | None":
        """The trained heads, or ``None`` if they have not been trained yet."""
        p = Path(path) if path else heads_path()
        if not p.exists():
            return None
        d = np.load(p, allow_pickle=False)
        return cls({k: d[k] for k in d.files})

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else heads_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **self.a)
        return p

    # ---- products -----------------------------------------------------
    def tag(self, P: np.ndarray, head: str) -> tuple[np.ndarray, np.ndarray]:
        """``(class index, margin over the runner-up)`` of every product for *head*
        (``kind`` | ``colour`` | ``gender``)."""
        S = (P - self.a["product_mean"]) @ self.a[f"{head}_W"] + self.a[f"{head}_b"]
        top = np.partition(S, -2, axis=1)
        return S.argmax(1), top[:, -1] - top[:, -2]

    # ---- looks --------------------------------------------------------
    def centre(self, look: np.ndarray, domain: str = "photo") -> np.ndarray:
        """Removes what all photos of the domain share (street, catwalk, a standing person)."""
        return unit(np.asarray(look, np.float32) - self.a[f"{domain}_mean"])

    def has_slot(self, slot: str) -> bool:
        return f"{slot}_W" in self.a

    def translate(self, look: np.ndarray, slot: str, domain: str = "photo",
                  look_weight: float = LOOK_WEIGHT) -> np.ndarray:
        """Look vector(s) → unit query vector(s) for *slot*, to compare with :meth:`in_slot`."""
        c = self.centre(look, domain)
        if not self.has_slot(slot):
            return c
        return unit(unit(c @ self.a[f"{slot}_W"] + self.a[f"{slot}_b"]) + look_weight * c)

    def in_slot(self, P: np.ndarray, slot: str) -> np.ndarray:
        """Product vectors centred on their slot, so the shared "it is a shoe" part is gone."""
        mu = self.a[f"{slot}_mean"] if f"{slot}_mean" in self.a else self.a["product_mean"]
        return unit(np.asarray(P, np.float32) - mu)

    def presence(self, look: np.ndarray, domain: str = "photo") -> dict[str, float]:
        """Probability that the look shows a garment in each slot."""
        x = np.asarray(look, np.float32) - self.a[f"{domain}_mean"]
        z = np.asarray(x @ self.a["presence_W"] + self.a["presence_b"], np.float64).reshape(-1)
        return {s: float(1 / (1 + np.exp(-v))) for s, v in zip(self.presence_slots, z)}

    def worn_colours(self, look: np.ndarray, slot: str, domain: str) -> np.ndarray | None:
        """Probability of every basic colour (order of ``colours``) for the garment a look shows in *slot*;
        ``None`` for heads trained before this one existed."""
        if f"{slot}_worn_W" not in self.a:
            return None
        z = self.a["worn_heat"] * (self.centre(look, domain) @ self.a[f"{slot}_worn_W"] + self.a[f"{slot}_worn_b"])
        p = np.exp(z - z.max())
        return p / p.sum()

    def look_gender(self, look: np.ndarray) -> tuple[str, float]:
        """``("men" | "women", confidence 0.5–1)`` — menswear or womenswear styling, not the person."""
        x = np.asarray(look, np.float32) - self.a["runway_mean"]
        p = float(1 / (1 + np.exp(-float(x @ self.a["look_gender_w"] + self.a["look_gender_b"]))))
        return ("men", p) if p > 0.5 else ("women", 1 - p)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

_STREET_KIND = {
    "dress": "dresses", "romper": "dresses", "jacket": "jackets", "blazer": "jackets", "vest": "jackets",
    "coat": "coats", "shirt": "shirts", "blouse": "shirts", "top": "tshirts", "sweater": "sweaters",
    "jumper": "sweaters", "cardigan": "sweaters", "sweatshirt": "sweaters", "hoodie": "hoodies",
    "skirt": "skirts", "jeans": "jeans", "pants": "pants", "leggings": "pants", "shorts": "shorts",
    "boots": "boots", "shoes": "shoes", "heels": "shoes", "wedges": "shoes", "sandals": "shoes",
    "flats": "shoes", "pumps": "shoes", "loafers": "shoes", "sneakers": "sneakers",
    "bag": "bags", "purse": "bags", "clutch": "bags", "hat": "hats", "beanie": "hats"}
_STREET_COLOUR = {w: c for c, ws in {
    "black": "black", "white": "white ivory cream eggshell", "grey": "gray grey charcoal heather silver",
    "blue": "blue navy sky teal aquamarine turquoise periwinkle", "red": "red ruby crimson maroon brick magenta",
    "green": "green olive army lime chartreuse forest khaki", "brown": "brown tawny camel tan bronze",
    "beige": "beige nude neutral", "pink": "pink salmon peach coral bubble", "yellow": "yellow mustard gold",
    "orange": "orange carrot burnt", "purple": "purple amethyst"}.items() for w in ws.split()}
_SHADES = {"light", "dark", "hot", "deep", "pale"}

_FASHIONPEDIA_SLOT = {
    "shirt, blouse": "top", "top, t-shirt, sweatshirt": "top", "sweater": "top", "cardigan": "top",
    "jacket": "outer", "vest": "outer", "coat": "outer", "cape": "outer", "pants": "bottom", "shorts": "bottom",
    "skirt": "bottom", "dress": "dress", "jumpsuit": "dress", "shoe": "shoes", "bag, wallet": "bag", "hat": "hat"}


def parse_street_name(name: str) -> list[tuple[str, str]]:
    """``"123-black-zara-boots-camel-h-m-coat_400.jpg"`` → ``[("boots", "black"), ("coats", "brown")]``.

    Only garments whose segment *starts* with a colour count: elsewhere the word may be a brand."""
    toks = re.sub(r"_\d+\.jpg$", "", name).split("-")[1:]
    out, seg, i = [], [], 0
    while i < len(toks):
        kind = _STREET_KIND.get(toks[i])
        if toks[i] == "t" and i + 1 < len(toks) and toks[i + 1] == "shirt":
            kind, i = "tshirts", i + 1
        if kind is None:
            seg.append(toks[i])
        else:
            if seg and (seg[0] in _STREET_COLOUR or seg[0] in _SHADES):
                colour = next((_STREET_COLOUR[w] for w in reversed(seg[:3]) if w in _STREET_COLOUR), None)
                if colour:
                    out.append((kind, colour))
            seg = []
        i += 1
    return out


def _ridge(X: np.ndarray, Y: np.ndarray, l2: float, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted ridge with a free intercept: ``(W, b)``."""
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    w = np.ones(len(X)) if w is None else w / w.mean()
    mx, my = np.average(X, axis=0, weights=w), np.average(Y, axis=0, weights=w)
    Xc = X - mx
    W = np.linalg.solve((Xc * w[:, None]).T @ Xc + l2 * np.eye(X.shape[1]), (Xc * w[:, None]).T @ (Y - my))
    return W.astype(np.float32), (my - mx @ W).astype(np.float32)


def _classifier(X: np.ndarray, y: np.ndarray, classes: list[str], l2: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """One-vs-rest ridge classifier, rare classes weighted up by the square root of their rarity."""
    yi = np.array([classes.index(v) for v in y])
    n = np.bincount(yi, minlength=len(classes))
    return _ridge(X, np.eye(len(classes))[yi], l2, 1 / np.sqrt(n[yi]))


def _platt(s: np.ndarray, y: np.ndarray, steps: int = 60) -> tuple[float, float]:
    """Logistic calibration of a score: ``p = sigmoid(a·s + b)`` (Newton)."""
    A, t, th = np.c_[s, np.ones(len(s))].astype(np.float64), y.astype(np.float64), np.zeros(2)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(A @ th)))
        H = (A * (p * (1 - p) + 1e-6)[:, None]).T @ A
        th += np.linalg.solve(H + 1e-6 * np.eye(2), A.T @ (t - p))
    return float(th[0]), float(th[1])


def _auc(s: np.ndarray, y: np.ndarray) -> float:
    r = np.empty(len(s))
    r[np.argsort(s)] = np.arange(len(s))
    n = int(y.sum())
    return float((r[y].sum() - n * (n - 1) / 2) / (n * (len(y) - n)))


def train(catalog: Any, seed: int = 0) -> tuple[ShopHeads, dict]:
    """Fits every head on the current catalogue and the local look archives.

    Returns the heads and a report with held-out numbers: products are split by brand, street posts
    by the dataset's own split, runway looks by house."""
    rng = np.random.default_rng(seed)
    a: dict[str, np.ndarray] = {}
    rep: dict[str, Any] = {}
    P = catalog.vectors
    kind = np.array([it.kind_raw or "" for it in catalog.items])
    colour = np.array([it.colour_raw or "" for it in catalog.items])
    gender = np.array([it.gender_raw or "" for it in catalog.items])
    brand = np.array([it.brand for it in catalog.items])
    a["product_mean"] = P.mean(0).astype(np.float32)
    X = P - a["product_mean"]
    names = np.unique(brand)
    held = np.isin(brand, rng.choice(names, len(names) // 5, replace=False))

    for head, y in (("kind", kind), ("colour", colour), ("gender", gender)):
        ok = y != ""
        classes = sorted(set(y[ok]))
        W, b = _classifier(X[ok & ~held], y[ok & ~held], classes)
        pred = np.array(classes)[(X[ok & held] @ W + b).argmax(1)]
        true = y[ok & held]
        rep[head] = dict(accuracy=float((pred == true).mean()), n=int(len(true)), classes=len(classes),
                         majority=float(max(np.mean(true == c) for c in classes)))
        if head == "kind":
            slot = np.vectorize(lambda k: SLOT_OF.get(k, k))
            rep["slot"] = dict(accuracy=float((slot(pred) == slot(true)).mean()), n=int(len(true)))
        a[f"{head}_W"], a[f"{head}_b"] = _classifier(X[ok], y[ok], classes)
        a[f"{head}_classes"] = np.array(classes)
        logger.info("%s: %s", head, rep[head])

    # --- street posts: look -> garment per slot
    emb = settings.embeddings_dir
    z = np.load(emb / "fashion144k_fashionsiglip.npz", allow_pickle=True)
    posts = [str(n) for n in z["names"]]
    E = z["embeddings"].astype(np.float32)
    meta = np.load(settings.data_dir / "processed" / "fashion144k_meta.npz", allow_pickle=True)
    split = dict(zip(meta["names"], meta["split"]))
    a["photo_mean"] = E.mean(0)
    C = unit(E - a["photo_mean"])
    worn = [parse_street_name(n) for n in posts]
    rep["translate"] = {}
    for s in SLOTS:
        idx = np.where(np.array([SLOT_OF.get(k) == s for k in kind]))[0]
        a[f"{s}_mean"] = P[idx].mean(0).astype(np.float32)
        known = idx[colour[idx] != ""]
        Q = unit(P[known] - a[f"{s}_mean"])
        kk, cc = kind[known], colour[known]
        centroid = {}
        for k in set(kk):
            for c in set(cc):
                j = np.where((kk == k) & (cc == c))[0]
                if len(j) >= 5:
                    centroid[k, c] = unit(Q[j].mean(0))

        def rows(which: str) -> list[tuple[int, str, str]]:
            return [(i, k, c) for i, l in enumerate(worn) if split.get(posts[i]) == which
                    for k, c in l if (k, c) in centroid]
        tr, va, te = rows("train"), rows("valid"), rows("test")
        rng.shuffle(te)
        te = te[:4000]
        T = np.stack([centroid[k, c] for _, k, c in tr])
        X_tr = C[[i for i, *_ in tr]]

        def hits(R: list, query: np.ndarray, items: np.ndarray) -> tuple[float, float]:
            top = np.argpartition(-(query @ items.T), 10, axis=1)[:, :10]
            return (float((cc[top] == np.array([c for *_, c in R])[:, None]).mean()),
                    float((kk[top] == np.array([k for _, k, _ in R])[:, None]).mean()))

        def query(R: list, W: np.ndarray, b: np.ndarray) -> np.ndarray:
            q = C[[i for i, *_ in R]]
            return unit(unit(q @ W + b) + LOOK_WEIGHT * q)
        fits = [_ridge(X_tr, T, l2) for l2 in (1.0, 3.0, 10.0)]
        W, b = max(fits, key=lambda f: sum(hits(va, query(va, *f), Q)))
        a[f"{s}_W"], a[f"{s}_b"] = W, b
        raw = hits(te, E[[i for i, *_ in te]], P[known])
        new = hits(te, query(te, W, b), Q)
        rnd = rng.integers(0, len(known), (len(te), 10))
        chance = (float((cc[rnd] == np.array([c for *_, c in te])[:, None]).mean()),
                  float((kk[rnd] == np.array([k for _, k, _ in te])[:, None]).mean()))
        rep["translate"][s] = dict(n_train=len(tr), n_test=len(te),
                                   colour_at_10=dict(chance=chance[0], nearest=raw[0], translated=new[0]),
                                   kind_at_10=dict(chance=chance[1], nearest=raw[1], translated=new[1]))
        logger.info("%s: %s", s, rep["translate"][s])

    # --- street posts: the colour worn in each slot, as a probability
    names = [str(c) for c in a["colour_classes"]]
    worn_in = [{SLOT_OF.get(k): c for k, c in w if c in names} for w in worn]
    part = np.array([split.get(p, "") for p in posts])
    a["worn_heat"] = np.float32(7.0)                       # calibrated on the validation split, equal for all slots
    rep["worn_colour"] = {}
    for s in SLOTS:
        y = np.array([names.index(w[s]) if s in w else -1 for w in worn_in])
        tr, te = (y >= 0) & (part == "train"), (y >= 0) & (part == "test")
        W, b = _ridge(C[tr], np.eye(len(names))[y[tr]], 1.0)
        a[f"{s}_worn_W"], a[f"{s}_worn_b"] = W, b
        z = C[te] @ W + b
        rep["worn_colour"][s] = dict(accuracy=float((z.argmax(1) == y[te]).mean()), n=int(te.sum()),
                                     majority=float(np.bincount(y[te]).max() / te.sum()))
        logger.info("%s colour worn: %s", s, rep["worn_colour"][s])

    # --- Fashionpedia: which slots does the photo show at all
    fp = np.load(emb / "fashionpedia_fashionsiglip.npz", allow_pickle=True)
    shown: dict[int, set[str]] = {}
    for part in ("train", "val"):
        path = settings.data_dir / "raw" / "fashionpedia-attributes" / f"instances_attributes_{part}2020.json"
        d = json.loads(path.read_text())
        slot_of = {c["id"]: _FASHIONPEDIA_SLOT.get(c["name"]) for c in d["categories"]}
        for im in d["images"]:
            shown.setdefault(im["id"], set())
        for an in d["annotations"]:
            if slot_of[an["category_id"]]:
                shown[an["image_id"]].add(slot_of[an["category_id"]])
    keep = np.array([int(i) in shown for i in fp["ids"]])
    F = fp["embeddings"][keep].astype(np.float32)
    F = F - F.mean(0)
    Y = np.array([[s in shown[int(i)] for s in SLOTS] for i in fp["ids"][keep]])
    val = fp["split"][keep] == "val"
    W, b = _ridge(F[~val], Y[~val], 3.0)
    S = F @ W + b
    rep["presence_auc"] = {}
    for j, s in enumerate(SLOTS):
        rep["presence_auc"][s] = _auc(S[val, j], Y[val, j])
        k, c = _platt(S[~val, j], Y[~val, j])
        W[:, j], b[j] = W[:, j] * k, b[j] * k + c
    a["presence_W"], a["presence_b"], a["presence_classes"] = W, b, np.array(SLOTS)
    logger.info("presence AUROC %s", rep["presence_auc"])

    # --- runway: menswear or womenswear
    v = np.load(emb / "vogue_top15_fashionsiglip.npz", allow_pickle=True)
    vm = json.loads(str(v["metadata"]))
    R = v["embeddings"].astype(np.float32)
    a["runway_mean"] = R.mean(0)
    typ, house = np.array([m["type"] for m in vm]), np.array([m["house"] for m in vm])
    pick = rng.choice(np.where(np.isin(typ, ["menswear", "ready-to-wear"]))[0], 30000, replace=False)
    y, out = typ[pick] == "menswear", np.isin(house[pick], ["prada", "valentino", "hermes"])
    XR = R[pick] - a["runway_mean"]
    w, b0 = _ridge(XR[~out], y[~out, None], 3.0)
    s = (XR @ w + b0).reshape(-1)
    k, c = _platt(s[~out], y[~out])
    a["look_gender_w"], a["look_gender_b"] = (w[:, 0] * k).astype(np.float32), np.float32(b0[0] * k + c)
    rep["look_gender"] = dict(accuracy=float((((k * s + c) > 0) == y)[out].mean()), auc=_auc(s[out], y[out]),
                              n=int(out.sum()))
    logger.info("look gender %s", rep["look_gender"])
    return ShopHeads(a), rep


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Train the shop heads on the current catalogue.")
    ap.add_argument("cmd", choices=["train"])
    ap.parse_args()
    from fg.shop.catalog import Catalog
    heads, report = train(Catalog(heads=None))
    print("heads ->", heads.save())
    out = settings.repo_root / "experiments" / "out" / REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("report ->", out)


if __name__ == "__main__":
    main()
