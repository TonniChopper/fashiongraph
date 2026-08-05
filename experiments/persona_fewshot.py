"""
Experiment 7 — few-shot persona assignment for cold-start annotators
====================================================================

Closes the "few-shot persona assignment" gap named in the Limitations/Conclusion.
Given only k pairwise judgments from an unseen annotator, infer a convex mixture
over the K=3 taste personas that best explains them — the FSPO idea of recovering
a personalised reward from a handful of preferences, with the reward constrained
to a blend of the learned personas.

Leave-one-annotator-out over the 10 Surrey annotators. For held-out annotator h:
  * fit the K=3 personas on the OTHER 9 annotators (no leakage);
  * from k of h's pairs, fit convex weights over the 3 persona utilities
    (softmax-parameterised Bradley-Terry on the k support pairs);
  * evaluate on h's remaining (query) pairs.
Baselines on the same query pairs: consensus (mean of the 9 others' vectors) and
direct few-shot (a full 128-d BT head fit on the k support pairs, which overfits
when k is small). Reference ceiling: full personalisation ≈ 0.763 (from the paper).

Pure numpy on cached embeddings — no external resources.

    python experiments/persona_fewshot.py \
        --emb data/embeddings/surrey_fashionsiglip.npz \
        --out experiments/out/persona_fewshot
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from confound_baseline import fit_logistic, accuracy
from taste_personas import load_annotators, pca_project, design
from taste_mixture import kmeans

PERSONALISED_CEILING = 0.763  # from the paper (Table 4)


def fit_convex(S, y, iters=800, lr=0.3, seed=0):
    """Softmax-parameterised convex weights over persona scores S:(n,K), y:{0,1}."""
    K = S.shape[1]
    theta = np.zeros(K)
    for _ in range(iters):
        w = np.exp(theta - theta.max()); w /= w.sum()
        z = S @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g_z = (p - y)                       # dL/dz per sample
        # dz/dtheta_j = S_j * w_j - (S·w) * w_j  (softmax Jacobian)
        Sw = z
        grad = np.zeros(K)
        for j in range(K):
            grad[j] = np.mean(g_z * (S[:, j] * w[j] - Sw * w[j]))
        theta -= lr * grad
    w = np.exp(theta - theta.max()); w /= w.sum()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="data/embeddings/surrey_fashionsiglip.npz")
    ap.add_argument("--surrey", default="data/raw/surrey-aesthetics")
    ap.add_argument("--out", default="experiments/out/persona_fewshot")
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--ks", default="5,10,20,40")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ks = [int(x) for x in args.ks.split(",")]

    ann = load_annotators(os.path.join(args.surrey, "aesthetic_comparisons"))
    names = list(ann)
    d = np.load(args.emb, allow_pickle=True)
    E = d["embeddings"].astype(np.float64)
    emb = {n: E[i] for i, n in enumerate(list(d["names"]))}
    feat = pca_project(emb, list(emb), args.pca)

    def rows_ok(k): return [r for r in ann[k] if r[0] in feat and r[1] in feat]

    # per-annotator taste vectors (once)
    W = {}
    for a in names:
        X, y = design(rows_ok(a), feat)
        W[a] = fit_logistic(X, y, l2=1e-2, epochs=400, seed=args.seed)
    print(f"{len(names)} annotators, PCA-{args.pca}, K={args.K}")

    rng = np.random.default_rng(args.seed)
    results = {str(k): {"mixture": [], "consensus": [], "direct": []} for k in ks}

    def fit_pooled(members, cap=6000):
        """Fit one BT vector on the pooled pairs of several annotators."""
        rows = [r for a in members for r in rows_ok(a)]
        if len(rows) > cap:
            sel = rng.permutation(len(rows))[:cap]
            rows = [rows[i] for i in sel]
        X, y = design(rows, feat)
        return fit_logistic(X, y, l2=1e-2, epochs=300, seed=args.seed)

    for h in names:                                   # leave-one-annotator-out
        others = [a for a in names if a != h]
        # K personas from the 9 others: cluster their vectors, then FIT each
        # persona on the pooled pairs of its cluster members (as in taste_mixture)
        Wn = np.stack([W[a] / (np.linalg.norm(W[a]) + 1e-9) for a in others])
        lab = kmeans(Wn, args.K, seed=args.seed)
        personas = np.stack([
            fit_pooled([others[i] for i in range(len(others)) if lab[i] == j])
            for j in range(args.K)])
        consensus = fit_pooled(others)

        rh = rows_ok(h)
        for k in ks:
            idx = rng.permutation(len(rh))
            sup = [rh[i] for i in idx[:k]]
            qry = [rh[i] for i in idx[k:]]
            if len(qry) < 50:
                continue
            # persona-score design: s_j = persona_j · (feat[a]-feat[b])
            Xs, ys = design(sup, feat)
            Xq, yq = design(qry, feat)
            Ss = Xs @ personas.T            # (k, K)
            Sq = Xq @ personas.T
            w = fit_convex(Ss, ys, seed=args.seed)
            results[str(k)]["mixture"].append(accuracy(Sq, yq, w))
            results[str(k)]["consensus"].append(accuracy(Xq, yq, consensus))
            wd = fit_logistic(Xs, ys, l2=1e-2, epochs=400, seed=args.seed)
            results[str(k)]["direct"].append(accuracy(Xq, yq, wd))

    print("\n k   mixture  consensus  direct-FS   (ceiling personalised 0.763)")
    summary = {}
    for k in ks:
        m = np.mean(results[str(k)]["mixture"])
        c = np.mean(results[str(k)]["consensus"])
        dfs = np.mean(results[str(k)]["direct"])
        gap = (m - c) / max(1e-9, PERSONALISED_CEILING - c)
        summary[str(k)] = {"mixture": float(m), "consensus": float(c),
                           "direct_fewshot": float(dfs),
                           "frac_gap_closed": float(gap)}
        print(f"{k:>3}   {m:.3f}    {c:.3f}     {dfs:.3f}     gap closed {gap*100:.0f}%")

    json.dump({"personalised_ceiling": PERSONALISED_CEILING, "by_k": summary,
               "K": args.K, "n_annotators": len(names)},
              open(args.out + "_results.json", "w"), indent=2)
    print(f"\nwrote {args.out}_results.json")


if __name__ == "__main__":
    main()
