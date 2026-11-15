"""
Ordinary people: does the frozen encoder predict how fashionable Chictopia users found a street look?

Fashion144k (Simo-Serra et al., CVPR 2015): relvotes = fashionability score (1–10) from other users'
votes; fanlog = the poster's log number of fans (a social confound: popular users get votes for
being popular). Official train / valid / test split; the 48k photos we kept (every 3rd).

Reported on the test split (Spearman with the score, and AUROC top-30% vs bottom-30%):
  fans only                    how much is just popularity
  embedding (ridge, PCA-256)   what the look itself carries
  embedding + fans
  embedding, residual          the look's score after removing what fans explain (look-only signal)
  Surrey taste head            zero-shot transfer of the body-blind head (no street training)
  styling techniques           24 technique probabilities as features (interpretable)
Also: which techniques go with higher fashionability (partial on fans).

    python experiments/street_fashionability.py    # numpy, ~1 min
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
OUT = "experiments/out/street_fashionability_results.json"


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def auroc_extremes(s, y, q=0.3):
    lo, hi = np.quantile(y, [q, 1 - q])
    m = (y <= lo) | (y >= hi)
    t = y[m] >= hi
    r = np.argsort(np.argsort(s[m])) + 1
    n1, n0 = t.sum(), (~t).sum()
    return float((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ridge(Xtr, ytr, Xte, l2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd]
    w = np.linalg.solve(A.T @ A + l2 * np.diag([0] + [1] * Xtr.shape[1]), A.T @ ytr)
    return np.c_[np.ones(len(Xte)), (Xte - mu) / sd] @ w


def main():
    m = np.load("data/processed/fashion144k_meta.npz", allow_pickle=True)
    e = np.load("data/embeddings/fashion144k_fashionsiglip.npz", allow_pickle=True)
    idx = {}
    for i, n in enumerate(m["names"]):
        idx.setdefault(str(n), i)
    rows = np.array([idx[str(n)] for n in e["names"]])
    E = e["embeddings"].astype(np.float64); E /= np.linalg.norm(E, axis=1, keepdims=True)
    y, fan, split = m["relvotes"][rows], m["fanlog"][rows], m["split"][rows]
    tr, te = np.isin(split, ["train", "valid"]), split == "test"
    print(f"{len(E)} photos: train+valid {tr.sum()}, test {te.sum()}")
    mu = E[tr].mean(0)
    Vt = np.linalg.svd(E[tr][::2] - mu, full_matrices=False)[2][:256]
    Z = (E - mu) @ Vt.T
    res = {}

    def report(name, s):
        res[name] = dict(spearman=round(spearman(s, y[te]), 3), auroc_top_vs_bottom_30=round(auroc_extremes(s, y[te]), 3))
        print(f"{name:34s} ρ {res[name]['spearman']:+.3f}   AUROC {res[name]['auroc_top_vs_bottom_30']:.3f}")

    F = fan[:, None]
    report("fans only", ridge(F[tr], y[tr], F[te], 1.0))
    report("embedding", ridge(Z[tr], y[tr], Z[te], 100.0))
    report("embedding + fans", ridge(np.c_[Z, F][tr], y[tr], np.c_[Z, F][te], 100.0))
    # look-only: residualise the score on fans (fitted on train), predict the residual
    b = np.polyfit(fan[tr], y[tr], 1)
    r = y - np.polyval(b, fan)
    s = ridge(Z[tr], r[tr], Z[te], 100.0)
    res["embedding -> score beyond fans"] = dict(spearman=round(spearman(s, r[te]), 3))
    print(f"{'embedding -> score beyond fans':34s} ρ {res['embedding -> score beyond fans']['spearman']:+.3f}  (vs residual)")
    try:
        from fg.vision.aesthetics import TasteHead
        h = TasteHead.load()
        report("Surrey taste head (zero-shot)", np.array([h.utility(v) for v in E[te]]))
    except FileNotFoundError:
        pass
    try:
        from fg.vision.styling import StylingDetector
        det = StylingDetector.load()
        P = det.proba(E)
        report(f"styling vocabulary ({len(det.keys)} detectors)", ridge(P[tr], y[tr], P[te], 1.0))
        for kind in ("technique", "detail", "move"):
            j = det.kinds == kind
            if j.any():
                report(f"  only {kind}s ({int(j.sum())})", ridge(P[tr][:, j], y[tr], P[te][:, j], 1.0))
        rr = {f"{det.kinds[j]}:{det.keys[j]}": round(spearman(P[:, j], r), 3) for j in range(len(det.keys))}
        res["technique_vs_score_beyond_fans"] = dict(sorted(rr.items(), key=lambda kv: -kv[1]))
        print("techniques vs score beyond fans (Spearman, all photos):",
              ", ".join(f"{k} {v:+.2f}" for k, v in list(res["technique_vs_score_beyond_fans"].items())[:10]),
              "…", ", ".join(f"{k} {v:+.2f}" for k, v in list(res["technique_vs_score_beyond_fans"].items())[-6:]))
    except FileNotFoundError:
        pass
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
