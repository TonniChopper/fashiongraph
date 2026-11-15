"""
One taste head for studio and street: Surrey pairwise judgments + Chictopia crowd votes (Fashion144k).

The Surrey head barely transfers to street photos (ρ 0.06, RESULTS §15). Here the same body-blind
Bradley-Terry head is fitted on both sources at once, with the street weight λ swept:

  * Surrey: pairwise votes on outfit codes (body subspace projected out), as in train_taste_head.py;
  * Chictopia: the score with popularity removed — residual of relvotes after a fit on log fans
    (+ fans², time online) on the train split — turned into pairs: two train posts with similar fans
    (|Δfanlog| < 0.25) and a clear score gap (|Δresidual| > 1.5) -> "the higher one wins".

Shared space: centre, project out the Surrey body subspace, PCA-200 over both sources.
Reported per λ: Surrey held-out base-photo accuracy (5 splits), street test ρ with the residual and
with the raw score, accuracy on held-out fan-matched street pairs.

    python experiments/street_taste_head.py               # sweep λ (numpy, ~2 min)
    python experiments/street_taste_head.py --save 0.5    # also fit on everything at λ=0.5 and replace
                                                          # data/embeddings/taste_head.npz (old one kept as .surrey.npz)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, ".")
from fg.config import settings  # noqa: E402
from fg.training.train_taste_head import load_surrey  # noqa: E402
from fg.vision.aesthetics import TasteHead  # noqa: E402

OUT = "experiments/out/street_taste_head_results.json"


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def load_street():
    z = np.load("data/processed/fashion144k_meta.npz", allow_pickle=True)
    m = {k: z[k] for k in ("names", "relvotes", "fanlog", "dt", "split")}
    e = np.load("data/embeddings/fashion144k_fashionsiglip.npz", allow_pickle=True)
    names = e["names"]
    idx = {}
    for i, n in enumerate(m["names"]):
        idx.setdefault(str(n), i)
    rows = np.array([idx[str(n)] for n in names])
    E = e["embeddings"].astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    y, fan, dt, split = m["relvotes"][rows], m["fanlog"][rows], m["dt"][rows], m["split"][rows]
    tr, te = np.isin(split, ["train", "valid"]), split == "test"
    F = np.c_[np.ones(len(y)), fan, fan ** 2, dt]
    beta = np.linalg.lstsq(F[tr], y[tr], rcond=None)[0]
    return dict(E=E, y=y, fan=fan, r=y - F @ beta, tr=tr, te=te)


def street_pairs(S, mask, n, rng, gap=1.5, fan_tol=0.25):
    idx = np.flatnonzero(mask)
    i, j = rng.choice(idx, n), rng.choice(idx, n)
    keep = (np.abs(S["fan"][i] - S["fan"][j]) < fan_tol) & (np.abs(S["r"][i] - S["r"][j]) > gap)
    i, j = i[keep], j[keep]
    return i, j, (S["r"][i] > S["r"][j]).astype(float)


def weighted_logistic(X, y, sw, l2=1e-2, iters=30):
    n, d = X.shape
    w = np.zeros(d)
    sw = sw / sw.sum()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (sw * (p - y)) + l2 * w
        H = (X.T * (sw * p * (1 - p) + 1e-12)) @ X + l2 * np.eye(d)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def fit(D, S, s_train, f_pairs, lam, k_outfit=200, k_body=32, l2=1e-2):
    """Joint head. s_train: boolean over Surrey images; f_pairs: (i, j, y) street training pairs."""
    E, base = D["E"], D["base"]
    nb = int(base.max()) + 1
    G = np.zeros((nb, E.shape[1])); np.add.at(G, base, E)
    G /= np.maximum(np.bincount(base, minlength=nb), 1)[:, None]
    outfit, bodycode = G[base], E - G[base]
    Vb = np.linalg.svd(bodycode[s_train] - bodycode[s_train].mean(0), full_matrices=False)[2][:k_body].T
    mean = S["E"][S["tr"]].mean(0)
    proj = lambda X: (X - mean) - ((X - mean) @ Vb) @ Vb.T  # noqa: E731
    Xs, Xf = proj(outfit), proj(S["E"])
    stack = np.r_[Xs[s_train], Xf[S["tr"]][::4]]
    Vo = np.linalg.svd(stack - stack.mean(0), full_matrices=False)[2][:k_outfit].T
    Zs, Zf = Xs @ Vo, Xf @ Vo
    sd = np.r_[Zs[s_train], Zf[S["tr"]][::4]].std(0) + 1e-8
    Zs, Zf = Zs / sd, Zf / sd
    A, B, Y = D["A"], D["B"], D["Y"]
    m = s_train[A] & s_train[B]
    i, j, yf = f_pairs
    X = np.r_[Zs[A[m]] - Zs[B[m]], Zf[i] - Zf[j]]
    yy = np.r_[Y[m], yf]
    sw = np.r_[np.full(m.sum(), (1 - lam) / max(m.sum(), 1)), np.full(len(i), lam / max(len(i), 1))]
    keep = sw > 0
    w_pca = weighted_logistic(X[keep], yy[keep], sw[keep], l2)
    w = Vo @ (w_pca / sd)
    head = TasteHead(mean, Vb, w, np.zeros(0))
    head.reference = np.sort(proj(S["E"][S["tr"]]) @ w)       # percentile against real street looks
    return head


def utilities(head, X):
    return (X - head.mean - ((X - head.mean) @ head.body_basis) @ head.body_basis.T) @ head.w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", default="0,0.1,0.25,0.5,0.75,0.9,1")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-pairs", type=int, default=400_000, help="street candidate pairs before filtering")
    ap.add_argument("--save", type=float, default=None, help="fit on everything at this λ and ship it")
    a = ap.parse_args()
    D = load_surrey(settings.embeddings_dir / "surrey_fashionsiglip.npz",
                    settings.embeddings_dir.parent / "raw" / "surrey-aesthetics")
    D["E"] = D["E"] / np.linalg.norm(D["E"], axis=1, keepdims=True)
    S = load_street()
    rng = np.random.default_rng(0)
    f_train = street_pairs(S, S["tr"], a.n_pairs, rng)
    ti, tj, ty = street_pairs(S, S["te"], a.n_pairs // 2, rng)
    print(f"Surrey: {len(D['E'])} images, {len(D['Y'])} votes; street: {S['tr'].sum()} train / {S['te'].sum()} test posts, "
          f"{len(f_train[0])} train pairs, {len(ti)} test pairs (fan-matched, clear gap)")
    nb = int(D["base"].max()) + 1
    res = {}
    print(f"\n{'λ':>5s} {'Surrey held-out acc':>20s} {'street ρ residual':>17s} {'ρ raw score':>12s} {'street pair acc':>16s}")
    for lam in [float(x) for x in a.lams.split(",")]:
        acc, rr, ry, pa = [], [], [], []
        for s in range(a.seeds):
            r2 = np.random.default_rng(s)
            tb = np.zeros(nb, bool); tb[r2.permutation(nb)[: nb // 5]] = True
            test = tb[D["base"]]
            head = fit(D, S, ~test, f_train, lam)
            u = utilities(head, D["E"])
            m = test[D["A"]] & test[D["B"]]
            acc.append((((u[D["A"]] - u[D["B"]]) > 0) == (D["Y"] > 0.5))[m].mean())
            uf = utilities(head, S["E"])
            rr.append(spearman(uf[S["te"]], S["r"][S["te"]])); ry.append(spearman(uf[S["te"]], S["y"][S["te"]]))
            pa.append((((uf[ti] - uf[tj]) > 0) == (ty > 0.5)).mean())
        res[lam] = dict(surrey_acc=float(np.mean(acc)), surrey_sd=float(np.std(acc)), street_rho_residual=float(np.mean(rr)),
                        street_rho_score=float(np.mean(ry)), street_pair_acc=float(np.mean(pa)))
        r = res[lam]
        print(f"{lam:5.2f} {r['surrey_acc']:14.3f} ± {r['surrey_sd']:.3f} {r['street_rho_residual']:17.3f} "
              f"{r['street_rho_score']:12.3f} {r['street_pair_acc']:16.3f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({str(k): v for k, v in res.items()}, open(OUT, "w"), indent=1)
    print("wrote", OUT)
    if a.save is not None:
        path = settings.embeddings_dir / "taste_head.npz"
        backup = settings.embeddings_dir / "taste_head.surrey.npz"
        if path.exists() and not backup.exists():
            shutil.copy(path, backup)
        all_pairs = street_pairs(S, S["tr"] | S["te"], a.n_pairs, np.random.default_rng(1))
        head = fit(D, S, np.ones(len(D["E"]), bool), all_pairs, a.save)
        print(f"saved joint head (λ={a.save}) ->", head.save(path), f"(previous kept as {backup.name})")


if __name__ == "__main__":
    main()
