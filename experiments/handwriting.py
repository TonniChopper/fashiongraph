"""
Designer handwriting: from one runway photo, which house — and which era — is it?

Corpus: Vogue top-15 (87,547 looks, 1996–2023) + the local runway set (2,221 looks, 2001–2026),
FashionSigLIP embeddings. Evaluation holds out whole shows (5 folds over shows): a model never
sees any look from the show it is asked about, so it has to recognise the house's handwriting,
not the collection.

Methods (all on the frozen embedding):
  knn          vote of the 25 nearest looks, similarity-weighted (the current RunwayLinker)
  prototype    nearest house centroid (the "visual mirror node" of the KG)
  linear       ridge one-vs-rest head on PCA-256 (closed form)
  concepts     the same head on the 197 visual-vocabulary activations only (interpretable, KG terms)
Era: ridge regression of the year (and kNN median year); reported as mean absolute error in years
and the share of looks placed in the right decade.

    python experiments/handwriting.py              # numpy only, ~2 min
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
VOGUE = "data/embeddings/vogue_top15_fashionsiglip.npz"
LOCAL = "data/embeddings/runway_fashionsiglip.npz"
VOCAB = "data/embeddings/visual_vocab_fashionsiglip.npz"
OUT = "experiments/out/handwriting_results.json"
MERGE = {"calvin klein collection": "calvin klein", "armani prive": "giorgio armani", "christian dior": "dior"}
DROP = {"versace by fendi"}


def load_corpus():
    d = np.load(VOGUE, allow_pickle=True)
    meta = json.loads(str(d["metadata"]))
    E = [d["embeddings"].astype(np.float32)]
    rows = [(MERGE.get(m["house"], m["house"]), m["year"], f"v:{m['label']}") for m in meta]
    l = np.load(LOCAL, allow_pickle=True)
    lm = json.loads(str(l["metadata"]))
    import re
    for m in lm:
        y = re.search(r"(19|20)\d\d", m.get("show", "") + " " + m.get("season", ""))
        rows.append((MERGE.get(m["designer"].lower(), m["designer"].lower()), int(y.group()) if y else -1,
                     f"l:{m['designer']}|{m['show']}"))
    E.append(l["embeddings"].astype(np.float32))
    E = np.concatenate(E)
    keep = np.array([h not in DROP and y > 0 for h, y, _ in rows])
    rows = [r for r, k in zip(rows, keep) if k]
    return E[keep], np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def pca(X, tr, k):
    mu = X[tr].mean(0)
    Vt = np.linalg.svd(X[tr][:: max(1, tr.sum() // 20000)] - mu, full_matrices=False)[2][:k]
    return (X - mu) @ Vt.T


def ridge_fit(X, Y, l2, w=None):
    """Closed-form ridge; optional sample weights (class balancing)."""
    Xb = np.c_[X, np.ones(len(X))]
    Xw = Xb if w is None else Xb * w[:, None]
    return np.linalg.solve(Xw.T @ Xb + l2 * np.eye(Xb.shape[1]), Xw.T @ Y)


def ridge_pred(X, W):
    return np.c_[X, np.ones(len(X))] @ W


def topk_acc(scores, y, classes, ks=(1, 3, 5)):
    order = np.argsort(-scores, 1)
    yi = np.searchsorted(classes, y)
    return {f"top{k}": float((order[:, :k] == yi[:, None]).any(1).mean()) for k in ks}


def knn_scores(Xte, Xtr, ytr, yrtr, classes, k=25, block=512):
    S = np.zeros((len(Xte), len(classes))); years = np.zeros(len(Xte))
    yi = np.searchsorted(classes, ytr)
    for a in range(0, len(Xte), block):
        sim = Xte[a:a + block] @ Xtr.T
        nn = np.argpartition(-sim, k, 1)[:, :k]
        w = np.take_along_axis(sim, nn, 1)
        for c in range(len(classes)):
            S[a:a + block, c] = (w * (yi[nn] == c)).sum(1)
        years[a:a + block] = np.median(yrtr[nn], 1)
    return S, years


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-test", type=int, default=6000, help="looks scored per fold (kNN cost)")
    ap.add_argument("--split", choices=["show", "house_year"], default="house_year",
                    help="hold out whole shows, or every show of a house in a given year (stricter)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    E, house, year, show = load_corpus()
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    classes = np.array(sorted(set(house)))
    print(f"{len(E)} looks, {len(set(show))} shows, {len(classes)} houses, years {year.min()}–{year.max()}")
    print("houses:", dict(Counter(house).most_common()))
    C = None
    if os.path.exists(VOCAB):
        v = np.load(VOCAB, allow_pickle=True)
        T = v["embeddings"].astype(np.float64); T -= T.mean(0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        Ec = E - E.mean(0); Ec /= np.linalg.norm(Ec, axis=1, keepdims=True)
        C = (Ec @ T.T).astype(np.float32)
    shows = np.unique(show)
    unit = show if a.split == "show" else np.array([f"{h}|{y}" for h, y in zip(house, year)])
    units = np.unique(unit)
    rng = np.random.default_rng(0)
    fold_of = dict(zip(units, rng.permutation(len(units)) % a.folds))
    fold = np.array([fold_of[u] for u in unit])
    per_house = {c: [] for c in classes}
    res = {m: [] for m in ("knn", "prototype", "linear", "concepts")}
    era = {m: [] for m in ("knn median year", "linear year")}
    show_level = []
    for f in range(a.folds):
        tr, te = fold != f, fold == f
        te_idx = np.where(te)[0]
        te_idx = rng.choice(te_idx, min(a.max_test, len(te_idx)), replace=False)
        Y = (house[tr][:, None] == classes[None]).astype(np.float32)
        # knn
        S, yr_knn = knn_scores(E[te_idx], E[tr], house[tr], year[tr], classes)
        res["knn"].append(topk_acc(S, house[te_idx], classes))
        # prototypes
        P = np.stack([E[tr][house[tr] == c].mean(0) for c in classes])
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        res["prototype"].append(topk_acc(E[te_idx] @ P.T, house[te_idx], classes))
        # linear on PCA-256
        Z = pca(E, tr, 256)
        sd = Z[tr].std(0); Z = Z / sd
        cnt = Counter(house[tr])
        bal = np.array([len(house[tr]) / (len(cnt) * cnt[h]) for h in house[tr]])   # each house weighs the same
        W = ridge_fit(Z[tr], Y, 10.0, bal)
        lin = ridge_pred(Z[te_idx], W)
        res["linear"].append(topk_acc(lin, house[te_idx], classes))
        pred = classes[lin.argmax(1)]
        for c in classes:
            m = house[te_idx] == c
            if m.any():
                per_house[c].append(float((pred[m] == c).mean()))
        wy = ridge_fit(Z[tr], year[tr].astype(np.float64), 10.0)
        yhat = ridge_pred(Z[te_idx], wy)
        for name, yh in (("knn median year", yr_knn), ("linear year", yhat)):
            era[name].append(dict(mae_years=float(np.abs(yh - year[te_idx]).mean()),
                                  decade=float(((np.round(yh) // 10) == (year[te_idx] // 10)).mean()),
                                  within_3y=float((np.abs(yh - year[te_idx]) <= 3).mean())))
        # concepts only
        if C is not None:
            Cz = (C - C[tr].mean(0)) / (C[tr].std(0) + 1e-8)
            Wc = ridge_fit(Cz[tr], Y, 10.0, bal)
            res["concepts"].append(topk_acc(ridge_pred(Cz[te_idx], Wc), house[te_idx], classes))
        # show level: average the head's scores over all looks of each held-out show
        sc = ridge_pred(Z[te], W)
        te_shows = show[te]
        u, inv = np.unique(te_shows, return_inverse=True)
        agg = np.zeros((len(u), len(classes))); np.add.at(agg, inv, sc)
        hs = np.array([house[te][inv == i][0] for i in range(len(u))])
        show_level.append(topk_acc(agg, hs, classes))
        print(f"fold {f}: knn {res['knn'][-1]['top1']:.3f}  proto {res['prototype'][-1]['top1']:.3f}  "
              f"linear {res['linear'][-1]['top1']:.3f}  year MAE {era['linear year'][-1]['mae_years']:.1f}", flush=True)
    avg = lambda L: {k: (round(float(np.mean([d[k] for d in L])), 3), round(float(np.std([d[k] for d in L])), 3))  # noqa: E731
                     for k in L[0]} if L else None
    out = dict(n_looks=int(len(E)), n_shows=int(len(shows)), n_houses=int(len(classes)),
               chance_top1=round(1 / len(classes), 3), majority_top1=round(Counter(house).most_common(1)[0][1] / len(E), 3),
               house={m: avg(L) for m, L in res.items()}, house_show_level=avg(show_level),
               era={m: avg(L) for m, L in era.items()}, split=a.split,
               linear_top1_per_house={c: round(float(np.mean(v)), 3) for c, v in per_house.items() if v})
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
