"""
Polarising-look detector from the taste field.

    python experiments/polarisation.py               # 10 seeds, ~2-3 min, numpy only
    python experiments/polarisation.py --seeds 3

Question: on the 1,400 pairs all ten annotators judged, can we predict *how much the panel
splits*, using a model that never saw those pairs or their images?

Protocol
  * cross-fitting over base photos: base photos are cut into 5 folds; for every fold pair
    (i <= j) the model is trained on votes whose two images are both outside folds i and j,
    and predicts the ten-fold pairs with one image in fold i and the other in fold j.
    Every ten-fold pair is predicted once per seed, never from its own images or siblings.
  * target: disagreement = 1 - |2 s - 1|, s = share of the ten votes for look A
    (0 = unanimous, 1 = 5 vs 5). Split vote = majority <= 6/10; near-unanimous = >= 8/10.

Predictors (higher = more contested)
  consensus margin   -|Δφ·w0|                     the v1 detector, now without leakage
  field spread       sd_i sigmoid(Δφ·(w0 + U z_i)) disagreement the field predicts among the
                                                   ten people, rank r = 3
  spread (logits)    sd_i Δφ·(w0 + U z_i)          the same before the sigmoid, which removes the
                                                   mechanical link to a small consensus margin
  "partial | margin" = Spearman with disagreement after removing what the consensus margin explains
  margin + spread    sum of the two predictors' ranks
  controls           confound-only consensus margin; raw embedding distance
  ceiling            disagreement on five annotators vs the other five, Spearman-Brown corrected
                     to ten votes: the best correlation any predictor can reach with the noisy target
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import taste_core as tc                                     # noqa: E402
from taste_core import newton_logistic as fit               # noqa: E402
from taste_v2 import taste_field                            # noqa: E402


def rank(x):
    """Average ranks (ties share a rank)."""
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    xs = x[o]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a) - (len(a) - 1) / 2, rank(b) - (len(b) - 1) / 2
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


def partial(x, y, z):
    """Spearman of x with y after removing the (rank-linear) part explained by z."""
    rx, ry, rz = (rank(v) for v in (x, y, z)); rz = np.c_[np.ones(len(rz)), rz]
    ex = rx - rz @ np.linalg.lstsq(rz, rx, rcond=None)[0]; ey = ry - rz @ np.linalg.lstsq(rz, ry, rcond=None)[0]
    return float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey) + 1e-12))


def auroc(score, pos, neg):
    r = rank(np.r_[score[pos], score[neg]]); n1, n0 = pos.sum(), neg.sum()
    return float((r[:n1].sum() + n1 - n1 * (n1 + 1) / 2) / (n1 * n0))   # ranks are 0-based


def predict_fold(D, te, ids, a0, b0, which, r):
    """Train on votes with both images outside `te`; return predictors for pairs `which`."""
    Z = tc.design([(D["E"], 128)], te)
    Cz = tc.design([(D["C"], None)], te)
    TR, TRc = {}, []
    for a, (A, B, y) in D["ann"].items():
        m = (~te[A]) & (~te[B])
        TR[a] = (Z[A[m]] - Z[B[m]], y[m]); TRc.append((Cz[A[m]] - Cz[B[m]], y[m]))
    wc, Bm, _ = taste_field(TR, ids, r)
    Zs = [fit(TR[i][0] @ Bm, TR[i][1], 1e-3) for i in ids]
    wC = fit(np.vstack([x for x, _ in TRc]), np.concatenate([y for _, y in TRc]), 1e-2)
    dZ = Z[a0[which]] - Z[b0[which]]
    M = np.stack([dZ @ Bm @ z for z in Zs])                         # 10 x n personal margins
    P = 1 / (1 + np.exp(-M))                                          # personal win probabilities
    return dict(margin=-np.abs(dZ @ wc), spread=P.std(0), spread_logit=M.std(0),
                confounds=-np.abs((Cz[a0[which]] - Cz[b0[which]]) @ wC),
                edist=-np.linalg.norm(dZ, axis=1))


def run(D, seeds, r=3, folds=5):
    ids = list(D["ann"]); a0, b0, V = tc.tenfold_pairs(D)
    s = V.mean(0); dis = 1 - np.abs(2 * s - 1); maj = np.maximum(s, 1 - s)
    pos, neg = maj <= 0.6 + 1e-9, maj >= 0.8 - 1e-9
    names = ["margin", "spread", "spread_logit", "margin+spread", "confounds", "edist"]
    rows = {k: dict(spearman=[], auroc=[], auroc_v1_threshold=[], partial_given_margin=[]) for k in names}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fb = rng.integers(0, folds, D["nb"]); fa, fbb = fb[D["bi"][a0]], fb[D["bi"][b0]]
        pred = {k: np.full(len(a0), np.nan) for k in names}
        for i in range(folds):
            for j in range(i, folds):
                which = ((fa == i) & (fbb == j)) | ((fa == j) & (fbb == i))
                if not which.any():
                    continue
                te = np.isin(fb[D["bi"]], [i, j])
                for k, v in predict_fold(D, te, ids, a0, b0, which, r).items():
                    pred[k][which] = v
        pred["margin+spread"] = rank(pred["margin"]) + rank(pred["spread"])
        for k in names:
            rows[k]["spearman"].append(spearman(pred[k], dis))
            rows[k]["auroc"].append(auroc(pred[k], pos, neg))
            rows[k]["auroc_v1_threshold"].append(auroc(pred[k], maj < 0.7, maj >= 0.7))
            rows[k]["partial_given_margin"].append(partial(pred[k], dis, pred["margin"]))
        print(f"  seed {seed}: " + "  ".join(f"{k} {rows[k]['spearman'][-1]:+.3f}" for k in names), flush=True)
    # reliability ceiling: disagreement on 5 random annotators vs the other 5
    rng = np.random.default_rng(0); half = []
    for _ in range(200):
        p = rng.permutation(10); s1, s2 = V[p[:5]].mean(0), V[p[5:]].mean(0)
        half.append(spearman(1 - np.abs(2 * s1 - 1), 1 - np.abs(2 * s2 - 1)))
    return dict(rows=rows, n_pairs=int(len(a0)), n_split=int(pos.sum()), n_unanimous=int(neg.sum()),
                split_half_spearman=float(np.mean(half)), rank=r, folds=folds,
                definition=dict(disagreement="1-|2s-1|", split="majority<=6/10", unanimous="majority>=8/10"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--out", default="experiments/out/polarisation_results.json")
    a = ap.parse_args()
    D = tc.load_surrey()
    res = run(D, a.seeds, a.rank)
    R = res["rows"]; ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x):.3f}"
    print(f"\n{res['n_pairs']} ten-vote pairs: {res['n_split']} split (≤6/10), {res['n_unanimous']} near-unanimous (≥8/10)")
    print(f"{'predictor':22s} {'Spearman w/ disagreement':>26s} {'AUROC split vs unanimous':>26s} {'AUROC v1 (<7/10)':>20s} {'partial | margin':>18s}")
    for k, v in R.items():
        print(f"{k:22s} {ms(v['spearman']):>26s} {ms(v['auroc']):>26s} {ms(v['auroc_v1_threshold']):>20s} {ms(v['partial_given_margin']):>18s}")
    for k in ("spread", "spread_logit", "margin+spread"):
        d = np.array(R[k]["spearman"]) - np.array(R["margin"]["spearman"])
        e = np.array(R[k]["auroc"]) - np.array(R["margin"]["auroc"])
        res[f"paired_{k}_minus_margin"] = dict(spearman=d.tolist(), auroc=e.tolist())
        print(f"paired {k} − margin: Spearman {d.mean():+.3f} ± {d.std():.3f}, AUROC {e.mean():+.3f} ± {e.std():.3f}")
    h = res["split_half_spearman"]; rel = 2 * h / (1 + h); res["ceiling_spearman_approx"] = float(np.sqrt(rel))
    print(f"ceiling: 5 annotators vs the other 5, Spearman {h:.3f}; Spearman-Brown reliability of the 10-vote "
          f"target {rel:.3f} -> a perfect predictor correlates at most ~{np.sqrt(rel):.2f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
