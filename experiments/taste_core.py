"""
Shared core for the Surrey taste experiments (v2 protocol). Pure numpy.

What changed against the v1 scripts, and why:

* `newton_logistic` — a converged Newton/IRLS solver. The old gradient-descent
  `fit_logistic` (lr 0.5, 500 epochs) does not converge in 768-d, which produced the
  spurious "full-dimensional head overfits -> the signal is low-rank" result.
* `split_mask(by="base")` — Surrey is 266 studio photographs, each present in four
  digitally altered body shapes. The four siblings are near-duplicates (cosine ~0.99), so a
  split over images leaks; the honest split holds out whole base photos.
* `sibling_factor` — the same structure used constructively: the mean of the four siblings
  is the *outfit* code, the deviation from it is the *body* code (a counterfactual
  difference: same photo, only the body changed).
* `human_ceilings` — the ceiling for predicting one person's vote is how well the other
  nine predict it (leave-one-out majority), not the mean majority share.
"""
from __future__ import annotations

import math
import os

import numpy as np

SURREY = "data/raw/surrey-aesthetics"
EMB_DIR = "data/embeddings"
CONF = "experiments/out/confound_baseline_features.npz"
BODY = ["apple", "column", "hourglass", "pear"]


# --------------------------------------------------------------------------- data
def load_surrey(emb=os.path.join(EMB_DIR, "surrey_fashionsiglip.npz"), surrey=SURREY, conf=CONF):
    d = np.load(emb, allow_pickle=True)
    names = [str(n) for n in d["names"]]
    idx = {n: i for i, n in enumerate(names)}
    D = dict(names=names, idx=idx, E=d["embeddings"].astype(np.float64))
    if os.path.exists(conf):
        c = np.load(conf, allow_pickle=True)
        cm = {str(n): c["F"][i] for i, n in enumerate(c["names"])}
        D["C"] = np.stack([cm[n] for n in names]).astype(np.float64)
    cfg = {}
    for i, line in enumerate(open(os.path.join(surrey, "config_state_table.txt"))):
        p = line.split()
        if i and len(p) >= 4:
            cfg[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    cid = np.array([int(n.split("_")[0]) for n in names])
    k = np.array([int(n.split("_")[1].split(".")[0]) for n in names])
    lab = np.array([cfg[str(c)] for c in cid])                       # (body, top, bottom), 1-based
    _, bi = np.unique(lab[:, 1] * 10000 + lab[:, 2] * 1000 + k, return_inverse=True)
    D.update(lab=lab, cid=cid, bi=bi, nb=int(bi.max()) + 1)
    cdir = os.path.join(surrey, "aesthetic_comparisons")

    def read(fn):
        r = [l.split() for l in open(os.path.join(cdir, fn)) if len(l.split()) >= 3]
        return (np.array([idx[x[0]] for x in r]), np.array([idx[x[1]] for x in r]),
                np.array([1.0 if x[2] == "1" else 0.0 for x in r]))
    D["ann"] = {a: read(f"aesthetic_{a:02d}.txt") for a in range(1, 11)}
    if os.path.exists(os.path.join(cdir, "aesthetic_exp.txt")):
        D["expert"] = read("aesthetic_exp.txt")
    D["A"] = np.concatenate([D["ann"][a][0] for a in D["ann"]])
    D["B"] = np.concatenate([D["ann"][a][1] for a in D["ann"]])
    D["Y"] = np.concatenate([D["ann"][a][2] for a in D["ann"]])
    D["who"] = np.concatenate([np.full(len(D["ann"][a][2]), a) for a in D["ann"]])
    return D


def load_encoder(path, names):
    """Align another encoder's npz ({names, embeddings[, scores]}) to `names`."""
    d = np.load(path, allow_pickle=True)
    pos = {str(n): i for i, n in enumerate(d["names"])}
    ix = np.array([pos[n] for n in names])
    sc = d["scores"][ix].astype(np.float64) if "scores" in d.files else None
    if sc is not None and np.isnan(sc).all():
        sc = None
    return d["embeddings"][ix].astype(np.float64), sc


def onehot(v):
    u = np.unique(v)
    return (v[:, None] == u[None, :]).astype(float)


# --------------------------------------------------------------------------- model
def newton_logistic(X, y, l2=1e-2, offset=None, iters=30):
    """L2-regularised logistic regression without intercept, solved to convergence."""
    n, dm = X.shape
    w = np.zeros(dm)
    off = 0.0 if offset is None else offset
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w + off)))
        W = p * (1 - p) + 1e-9
        step = np.linalg.solve((X.T * W) @ X / n + l2 * np.eye(dm), X.T @ (p - y) / n + l2 * w)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def split_mask(D, seed, by="base", frac=0.2):
    """Boolean test mask over images. by="base" holds out whole base photos (no sibling leak)."""
    rng = np.random.default_rng(seed)
    if by == "base":
        perm = rng.permutation(D["nb"])
        tb = np.zeros(D["nb"], bool)
        tb[perm[:int(D["nb"] * frac)]] = True
        return tb[D["bi"]]
    n = len(D["names"])
    te = np.zeros(n, bool)
    te[rng.permutation(n)[:int(n * frac)]] = True
    return te


def prep(F, te, k=None):
    """PCA (fit on train images) to k dims if k, then z-score with train statistics."""
    tr = ~te
    if k and k < F.shape[1]:
        mu = F[tr].mean(0)
        Vt = np.linalg.svd(F[tr] - mu, full_matrices=False)[2]
        F = (F - mu) @ Vt[:k].T
    return (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-8)


def design(parts, te):
    return np.concatenate([prep(F, te, k) for F, k in parts], 1)


def sibling_factor(F, D):
    """(outfit, body) = (mean over the 4 body-shape siblings, deviation from that mean)."""
    G = np.zeros((D["nb"], F.shape[1]))
    np.add.at(G, D["bi"], F)
    G /= np.bincount(D["bi"])[:, None]
    return G[D["bi"]], F - G[D["bi"]]


def factorised(F, D, k_outfit=200, k_body=32):
    o, b = sibling_factor(F, D)
    return [(o, k_outfit), (b, k_body)]


def pair_acc(Z, w, A, B, Y, m):
    return float((((Z[A[m]] - Z[B[m]]) @ w > 0) == (Y[m] > 0.5)).mean())


# --------------------------------------------------------------------------- humans
def bt_items(A, B, Y, n, l2=1e-2, iters=60):
    """Per-image Bradley-Terry utilities from raw votes (diagonal Newton)."""
    u = np.zeros(n)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(u[A] - u[B])))
        g = np.bincount(A, Y - p, n) - np.bincount(B, Y - p, n) - l2 * u
        h = np.bincount(A, p * (1 - p), n) + np.bincount(B, p * (1 - p), n) + l2
        u += 0.7 * g / h
    return u - u.mean()


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


def tenfold_pairs(D):
    """The 1,400 pairs every annotator judged (control slots 10,20,.. and expert slots 5,15,..)."""
    ix = np.r_[np.arange(9, 7000, 10), np.arange(4, 7000, 10)]
    a0, b0 = D["ann"][1][0][ix], D["ann"][1][1][ix]
    V = np.stack([D["ann"][a][2][ix] for a in D["ann"]])            # 10 x 1400 votes
    return a0, b0, V


def human_ceilings(D):
    n = len(D["names"]); ann = D["ann"]
    a0, b0, V = tenfold_pairs(D)
    share = V.mean(0)
    out = dict(
        pairwise_agreement=float(np.mean([(V[i] == V[j]).mean() for i in range(10) for j in range(i + 1, 10)])),
        # how well nine people predict the tenth on the same pair: the ceiling for any
        # model that predicts an individual vote without knowing the individual
        loo_majority=float(np.mean([(V[i] == (np.delete(V, i, 0).mean(0) > 0.5)).mean() for i in range(10)])),
        # the v1 "ceiling": mean majority share. It is not an accuracy — ten coin flips score 0.623
        mean_majority_share=float(np.maximum(share, 1 - share).mean()),
        mean_majority_share_of_coin_flips=float(sum(max(k, 10 - k) / 10 * math.comb(10, k) for k in range(11)) / 2 ** 10),
    )
    orc = []
    for a in ann:                                                    # item-level oracle, leave one annotator out
        o = [b for b in ann if b != a]
        u = bt_items(np.concatenate([ann[b][0] for b in o]), np.concatenate([ann[b][1] for b in o]),
                     np.concatenate([ann[b][2] for b in o]), n)
        orc.append(float((((u[ann[a][0]] - u[ann[a][1]]) > 0) == (ann[a][2] > 0.5)).mean()))
    out["item_oracle_other9"] = float(np.mean(orc))
    rng = np.random.default_rng(0); rel = []
    for _ in range(10):
        p = rng.permutation(10) + 1
        f = lambda hs: bt_items(np.concatenate([ann[a][0] for a in hs]), np.concatenate([ann[a][1] for a in hs]),
                                np.concatenate([ann[a][2] for a in hs]), n)
        rel.append(spearman(f(p[:5]), f(p[5:])))
    out["utility_split_half_spearman"] = float(np.mean(rel))
    out["utility_full_panel_reliability"] = float(2 * np.mean(rel) / (1 + np.mean(rel)))
    if "expert" in D:
        ex = D["expert"][2]; Ve = V[:, 700:]                         # expert slots are the second block
        if len(ex) == Ve.shape[1]:
            out["expert_vs_panel_majority"] = float((ex == (Ve.mean(0) > 0.5)).mean())
            out["expert_vs_single_annotator"] = float(np.mean([(Ve[i] == ex).mean() for i in range(10)]))
    return out


def kmeans_dirs(W, K, seed=0, restarts=20, iters=50):
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    rng = np.random.default_rng(seed); best = None
    for _ in range(restarts):
        C = Wn[rng.choice(len(Wn), K, replace=False)]
        for _ in range(iters):
            z = (Wn @ C.T).argmax(1)
            C = np.stack([Wn[z == k].mean(0) if (z == k).any() else C[k] for k in range(K)])
            C /= np.linalg.norm(C, axis=1, keepdims=True)
        sc = (Wn * C[z]).sum()
        if best is None or sc > best[0]:
            best = (sc, z)
    return best[1]
