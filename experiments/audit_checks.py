"""
Audit of the Surrey taste experiments — validity checks behind the paper's headline numbers.
Pure numpy on cached artefacts (no model needed). Run from the repo root:

    python experiments/audit_checks.py                 # all sections
    python experiments/audit_checks.py --only siblings ladder --seeds 10

Sections
  siblings  Surrey = 266 base photos x 4 body-shape warps (near-duplicate siblings).
  ladder    Accuracy ladder under the image-disjoint split vs a base-photo-disjoint split.
  solver    Is "full 768-d overfits -> low-rank" a property of the data or of the optimiser?
  vlmdims   Distribution of the VLM AesRec scores + multi-seed rubric vs confound head.
  decode    Are garment cut / body shape linearly decodable from the frozen embedding?
  personas  own / consensus / cross under both splits + split-half reliability of taste vectors.
  context   Image-blind baseline for the context-conditional minimal-pair benchmarks.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re

import numpy as np

SUR = "data/raw/surrey-aesthetics"
EMB = "data/embeddings/surrey_fashionsiglip.npz"
CONF = "experiments/out/confound_baseline_features.npz"
DIMS = "data/embeddings/surrey_aes_dims_400.json"
DIM_NAMES = ["silhouette", "chromaticity", "materiality", "craftsmanship", "wearability",
             "stylistic_synergy", "visual_harmony", "overall_impression"]


# ----------------------------------------------------------------------------- data
def load():
    d = np.load(EMB, allow_pickle=True)
    names = [str(n) for n in d["names"]]
    E = d["embeddings"].astype(np.float64)
    idx = {n: i for i, n in enumerate(names)}
    c = np.load(CONF, allow_pickle=True)
    cmap = {str(n): c["F"][i] for i, n in enumerate(c["names"])}
    C = np.stack([cmap[n] for n in names]).astype(np.float64)
    cfg = {}
    for i, line in enumerate(open(os.path.join(SUR, "config_state_table.txt"))):
        p = line.split()
        if i and len(p) >= 4:
            cfg[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    cid = np.array([int(n.split("_")[0]) for n in names])
    k = np.array([int(n.split("_")[1].split(".")[0]) for n in names])
    lab = np.array([cfg[str(c_)] for c_ in cid])                 # (body, top, bottom)
    # a "base photo" = same top, same bottom, same within-config index; its 4 members
    # differ only in the body-shape warp
    base = lab[:, 1] * 10000 + lab[:, 2] * 1000 + k
    ub, bi = np.unique(base, return_inverse=True)
    ann = {}
    cdir = os.path.join(SUR, "aesthetic_comparisons")
    for a in range(1, 11):
        r = [l.split() for l in open(os.path.join(cdir, f"aesthetic_{a:02d}.txt")) if len(l.split()) >= 3]
        ann[a] = (np.array([idx[x[0]] for x in r]), np.array([idx[x[1]] for x in r]),
                  np.array([1.0 if x[2] == "1" else 0.0 for x in r]))
    A = np.concatenate([ann[a][0] for a in ann]); B = np.concatenate([ann[a][1] for a in ann])
    Y = np.concatenate([ann[a][2] for a in ann])
    return dict(names=names, idx=idx, E=E, C=C, lab=lab, cid=cid, bi=bi, nb=len(ub), ann=ann, A=A, B=B, Y=Y)


def onehot(v):
    u = np.unique(v)
    return (v[:, None] == u[None, :]).astype(float)


# ----------------------------------------------------------------------------- model
def irls(X, y, l2, iters=25):
    """Converged L2-regularised logistic regression (Newton / IRLS), no intercept."""
    n, dm = X.shape
    w = np.zeros(dm)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        W = p * (1 - p) + 1e-9
        step = np.linalg.solve((X.T * W) @ X / n + l2 * np.eye(dm), X.T @ (p - y) / n + l2 * w)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def gd(X, y, l2=1e-2, lr=0.5, epochs=500):
    """The repo's fit_logistic (plain gradient descent), kept for comparison."""
    w = np.zeros(X.shape[1]); n = len(y)
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w)))
        w -= lr * (X.T @ (p - y) / n + l2 * w)
    return w


def test_mask(D, seed, grouped, frac=0.2, n_items=None):
    rng = np.random.default_rng(seed)
    if grouped:                                  # hold out whole base photos (all 4 siblings)
        perm = rng.permutation(D["nb"]); tb = np.zeros(D["nb"], bool); tb[perm[:int(D["nb"] * frac)]] = True
        return tb[D["bi"]]
    n = len(D["names"]); perm = rng.permutation(n); te = np.zeros(n, bool); te[perm[:int(n * frac)]] = True
    return te


def prep(F, te, k=None):
    tr = ~te
    if k:
        mu = F[tr].mean(0); _, _, Vt = np.linalg.svd(F[tr] - mu, full_matrices=False); F = (F - mu) @ Vt[:k].T
    mu = F[tr].mean(0); sd = F[tr].std(0) + 1e-8
    return (F - mu) / sd


def bt_acc(D, parts, seed, grouped, l2=1e-2, fit=irls, rows=None):
    """parts = [(feature_matrix, pca_k or None), ...] concatenated; returns held-out pairwise acc."""
    A, B, Y = rows if rows is not None else (D["A"], D["B"], D["Y"])
    te = test_mask(D, seed, grouped)
    Z = np.concatenate([prep(F, te, k) for F, k in parts], 1)
    trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
    w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], l2)
    return float((((Z[A[tem]] - Z[B[tem]]) @ w > 0) == (Y[tem] > 0.5)).mean())


def ms(x):
    x = np.asarray(x); return f"{x.mean():.3f} ± {x.std():.3f}"


# ----------------------------------------------------------------------------- sections
def sec_siblings(D, a, out):
    E = D["E"]; En = E / np.linalg.norm(E, axis=1, keepdims=True); sim = En @ En.T; np.fill_diagonal(sim, -1)
    nn = sim.argmax(1); lab, cid, bi = D["lab"], D["cid"], D["bi"]
    r = dict(n_images=len(E), n_base_photos=D["nb"],
             images_per_base=sorted(collections.Counter(np.bincount(bi).tolist()).items()),
             nn_is_sibling=float((bi[nn] == bi).mean()), nn_same_config=float((cid[nn] == cid).mean()),
             nn_cosine_median=float(np.median(sim.max(1))),
             pairs_same_base=int((bi[D["A"]] == bi[D["B"]]).sum()), n_comparisons=int(len(D["Y"])),
             left_image_win_rate=float(D["Y"].mean()))
    print(json.dumps(r, indent=1)); out["siblings"] = r


def sec_ladder(D, a, out):
    lab = D["lab"]; S = onehot(lab[:, 0]); G = np.c_[S, onehot(lab[:, 1]), onehot(lab[:, 2])]
    E, C = D["E"], D["C"]; res = {}
    models = [("confounds (10)", [(C, None)], 1e-3), ("body shape (4)", [(S, None)], 1e-3),
              ("body+top+bottom labels (15)", [(G, None)], 1e-3), ("confounds + labels", [(C, None), (G, None)], 1e-3),
              ("frozen PCA-64", [(E, 64)], 1e-2), ("frozen PCA-256", [(E, 256)], 1e-2),
              ("frozen PCA-256 + labels", [(E, 256), (G, None)], 1e-2)]
    print(f"{'model':30s} {'image-disjoint':>16s} {'base-photo-disjoint':>22s}")
    for name, parts, l2 in models:
        im = [bt_acc(D, parts, s, False, l2) for s in range(a.seeds)]
        gr = [bt_acc(D, parts, s, True, l2) for s in range(a.seeds)]
        print(f"{name:30s} {ms(im):>16s} {ms(gr):>22s}", flush=True)
        res[name] = dict(image_disjoint=im, base_disjoint=gr)
    Z = S[D["A"]] - S[D["B"]]; w = irls(Z, D["Y"], 1e-3)
    res["body_shape_utility"] = dict(zip(["apple", "column", "hourglass", "pear"], np.round(w - w.mean(), 3).tolist()))
    print("body-shape BT utilities:", res["body_shape_utility"]); out["ladder"] = res


def sec_solver(D, a, out):
    E = D["E"]; res = {}; seeds = range(min(a.seeds, 3))
    for name, parts, l2, fit in [("full 768-d, repo GD (lr .5, 500 ep, l2 1e-2)", [(E, None)], 1e-2, gd),
                                 ("full 768-d, converged IRLS l2 1e-2", [(E, None)], 1e-2, irls),
                                 ("full 768-d, converged IRLS l2 1e-1", [(E, None)], 1e-1, irls),
                                 ("PCA-256, repo GD", [(E, 256)], 1e-2, gd),
                                 ("PCA-256, converged IRLS l2 1e-2", [(E, 256)], 1e-2, irls)]:
        acc = [bt_acc(D, parts, s, False, l2, fit) for s in seeds]
        print(f"{name:46s} image-disjoint {ms(acc)}", flush=True); res[name] = acc
    out["solver"] = res


def sec_vlmdims(D, a, out):
    dims = json.load(open(DIMS)); res = {"n_scored": len(dims), "distribution": {}}
    for k in DIM_NAMES:
        v = np.round([dims[n][k] for n in dims if k in dims[n]], 1); cnt = collections.Counter(v.tolist())
        top, c = cnt.most_common(1)[0]
        res["distribution"][k] = dict(distinct=len(cnt), sd=float(v.std()), mode=top, mode_share=c / len(v))
        print(f"{k:20s} distinct values {len(cnt):2d} | sd {v.std():.2f} | mode {top} on {c}/{len(v)} images")
    sub = [n for n in dims if n in D["idx"] and all(k in dims[n] for k in DIM_NAMES)]
    si = np.array([D["idx"][n] for n in sub]); pos = {i: j for j, i in enumerate(si)}
    m = np.isin(D["A"], si) & np.isin(D["B"], si)
    A = np.array([pos[i] for i in D["A"][m]]); B = np.array([pos[i] for i in D["B"][m]]); Y = D["Y"][m]
    V = np.array([[dims[n][k] for k in DIM_NAMES] for n in sub]); Cs = D["C"][si]; Es = D["E"][si]

    def run(F, seed, l2, k=None):
        rng = np.random.default_rng(seed); perm = rng.permutation(len(sub)); te = np.zeros(len(sub), bool)
        te[perm[:int(len(sub) * .2)]] = True; Z = prep(F, te, k); trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
        w = irls(Z[A[trm]] - Z[B[trm]], Y[trm], l2)
        return float((((Z[A[tem]] - Z[B[tem]]) @ w > 0) == (Y[tem] > 0.5)).mean()), int(tem.sum())
    acc = {}
    for name, F, k, l2 in [("VLM 8 dims", V, None, 1e-3), ("confounds", Cs, None, 1e-3), ("frozen PCA-64", Es, 64, 1e-2)]:
        r = [run(F, s, l2, k) for s in range(40)]; acc[name] = np.array([x[0] for x in r])
        print(f"{name:14s} 400-image subset, 40 splits: {ms(acc[name])} (≈{np.mean([x[1] for x in r]):.0f} test pairs/split)")
    dd = acc["VLM 8 dims"] - acc["confounds"]
    print(f"paired VLM − confounds: {dd.mean():+.3f} ± {dd.std():.3f}; VLM below confounds in {(dd < 0).mean():.0%} of splits")
    res["heads"] = {k: v.tolist() for k, v in acc.items()}; out["vlmdims"] = res


def sec_decode(D, a, out):
    lab, bi, nb = D["lab"], D["bi"], D["nb"]

    def cv(F, y, k=None, lam=10.0, folds=10):
        perm = np.random.default_rng(0).permutation(nb); cls = np.unique(y); accs = []
        for f in range(folds):
            tb = np.zeros(nb, bool); tb[perm[f::folds]] = True; te = tb[bi]
            Z = np.c_[prep(F, te, k), np.ones(len(y))]; T = (y[~te][:, None] == cls[None, :]).astype(float)
            W = np.linalg.solve(Z[~te].T @ Z[~te] + lam * np.eye(Z.shape[1]), Z[~te].T @ T)
            accs.append((cls[(Z[te] @ W).argmax(1)] == y[te]).mean())
        return float(np.mean(accs))
    tasks = {"top type (5-way)": lab[:, 1], "top: fitted vs loose": np.isin(lab[:, 1], [1, 2]).astype(int),
             "bottom type (6-way)": lab[:, 2], "bottom: skirt vs trousers": (lab[:, 2] >= 4).astype(int),
             "bottom cut: flared/fitted/straight": np.array([{1: 0, 2: 1, 3: 2, 4: 0, 5: 1, 6: 2}[b] for b in lab[:, 2]]),
             "body shape (4-way)": lab[:, 0]}
    res = {}
    print("base-photo-grouped 10-fold CV, ridge one-vs-rest probe")
    for t, y in tasks.items():
        r = dict(majority=float(np.bincount(y).max() / len(y)), confounds=cv(D["C"], y), frozen_pca64=cv(D["E"], y, 64))
        print(f"{t:36s} majority {r['majority']:.3f} | confounds {r['confounds']:.3f} | frozen PCA-64 {r['frozen_pca64']:.3f}")
        res[t] = r
    out["decode"] = res


def sec_personas(D, a, out):
    E, ann = D["E"], D["ann"]; res = {}
    for grouped in (False, True):
        rows = []
        for s in range(min(a.seeds, 5)):
            te = test_mask(D, s, grouped); Z = prep(E, te, 128); W, T, Xp, yp = {}, {}, [], []
            for i, (A, B, y) in ann.items():
                trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]; X = Z[A[trm]] - Z[B[trm]]
                W[i] = irls(X, y[trm], 1e-2); T[i] = (Z[A[tem]] - Z[B[tem]], y[tem]); Xp.append(X); yp.append(y[trm])
            wc = irls(np.vstack(Xp), np.concatenate(yp), 1e-2)
            acc = lambda w, t: (((t[0] @ w) > 0) == (t[1] > 0.5)).mean()
            rows.append((np.mean([acc(W[i], T[i]) for i in ann]), np.mean([acc(wc, T[i]) for i in ann]),
                         np.mean([acc(W[i], T[j]) for i in ann for j in ann if i != j])))
        r = np.array(rows); tag = "base-photo-disjoint" if grouped else "image-disjoint"
        print(f"{tag:20s} own {ms(r[:, 0])} | consensus {ms(r[:, 1])} | someone else's {ms(r[:, 2])}", flush=True)
        res[tag] = dict(own=r[:, 0].tolist(), consensus=r[:, 1].tolist(), cross=r[:, 2].tolist())
    rng = np.random.default_rng(0); Z = prep(E, np.zeros(len(E), bool), 128); H = {}
    for i, (A, B, y) in ann.items():
        p = rng.permutation(len(y)); h1, h2 = p[:len(y) // 2], p[len(y) // 2:]
        H[i] = (irls(Z[A[h1]] - Z[B[h1]], y[h1], 1e-2), irls(Z[A[h2]] - Z[B[h2]], y[h2], 1e-2))
    cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    selfc = [cos(*H[i]) for i in H]; crossc = [cos(H[i][0], H[j][1]) for i in H for j in H if i != j]
    print(f"taste-vector cosine: same annotator, split halves {np.mean(selfc):.3f} | different annotators {np.mean(crossc):.3f}")
    res["split_half_self_cos"] = float(np.mean(selfc)); res["cross_annotator_cos"] = float(np.mean(crossc)); out["personas"] = res


def sec_context(D, a, out):
    res = {}
    for fn in ["experiments/out/context_benchmark.jsonl", "experiments/out/context_benchmark_hard.jsonl"]:
        R = [json.loads(l) for l in open(fn)]; random.seed(0); ix = list(range(len(R))); random.shuffle(ix)
        cut = int(.7 * len(R)); tr = [R[i] for i in ix[:cut]]; te = [R[i] for i in ix[cut:]]
        g, b = collections.Counter(), collections.Counter()
        for r in tr:
            g[r["context_good"]] += 1; b[r["context_bad"]] += 1
        sc = lambda s: (g[s] + 1) / (g[s] + b[s] + 2)          # P(string is the 'good' one), image never seen
        hit = lambda r: (sc(r["context_good"]) > sc(r["context_bad"])) + .5 * (sc(r["context_good"]) == sc(r["context_bad"]))
        r_ = {"overall": sum(map(hit, te)) / len(te)}
        for ax in sorted({r["axis"] for r in R}):
            t = [r for r in te if r["axis"] == ax]; r_[ax] = sum(map(hit, t)) / len(t)
        r_["strings_only_good"] = len(set(g) - set(b)); r_["strings_only_bad"] = len(set(b) - set(g)); r_["strings_both"] = len(set(g) & set(b))
        print(os.path.basename(fn), "image-blind text-prior accuracy:", {k: round(v, 3) if isinstance(v, float) else v for k, v in r_.items()})
        res[os.path.basename(fn)] = r_
    out["context"] = res


SECTIONS = dict(siblings=sec_siblings, ladder=sec_ladder, solver=sec_solver, vlmdims=sec_vlmdims,
                decode=sec_decode, personas=sec_personas, context=sec_context)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SECTIONS), default=list(SECTIONS))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--out", default="experiments/out/audit_checks_results.json")
    a = ap.parse_args()
    D = load(); out = {}
    if os.path.exists(a.out):
        out = json.load(open(a.out))
    for s in a.only:
        print(f"\n=== {s} ===", flush=True); SECTIONS[s](D, a, out)
        json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
