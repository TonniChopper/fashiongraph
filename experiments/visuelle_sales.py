"""
Does a taste head predict what sells?  Visuelle 2.0 (new products, first 12 weeks of sales).  Numpy only.

Needs data/embeddings/visuelle_fashionsiglip.npz  (python experiments/embed_people.py visuelle, on the M4).

    python experiments/visuelle_sales.py

Target: log total sales over the first 12 weeks, summed over stores, per product; residual after season,
category, colour and fabric (one-hot) so that a head cannot win by recognising a best-selling category.
Predictors (zero-shot, nothing fitted on sales): the Surrey head, the joint head, a street-only head; random
directions as a null. Reference: a ridge on the embedding fitted on sales (5-fold CV) = what images can tell.
Pairwise: products of the same season and category with a clear residual gap.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402

OUT = "experiments/out/visuelle_sales_results.json"


def onehot_cols(vals):
    u = sorted(set(vals)); ix = {v: i for i, v in enumerate(u)}
    M = np.zeros((len(vals), len(u))); M[np.arange(len(vals)), [ix[v] for v in vals]] = 1
    return M[:, 1:]


def main():
    z = np.load("data/embeddings/visuelle_fashionsiglip.npz", allow_pickle=True)
    names = [str(n) for n in z["names"]]; E = z["embeddings"].astype(float)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    row = {n: i for i, n in enumerate(names)}
    prod = defaultdict(lambda: dict(sales=0.0))
    for r in csv.DictReader(open("data/raw/visuelle/sales.csv")):
        p = prod[r["image_path"]]
        p["sales"] += sum(float(r[str(w)]) for w in range(12))
        for k in ("season", "category", "color", "fabric"):
            p[k] = r[k]
    keys = [k for k in prod if k in row]
    y = np.log1p(np.array([prod[k]["sales"] for k in keys]))
    X = E[[row[k] for k in keys]]
    C = np.hstack([np.ones((len(keys), 1))] + [onehot_cols([prod[k][f] for k in keys]) for f in ("season", "category", "color", "fabric")])
    beta = np.linalg.lstsq(C, y, rcond=None)[0]; r = y - C @ beta
    res = dict(n_products=len(keys), r2_of_controls=round(float(1 - r.var() / y.var()), 3))

    from fg.vision.aesthetics import TasteHead
    import team_eval as te_
    import street_taste_head as sth
    from vote_value import street_head_768
    preds = {n: te_.utilities(TasteHead.load(f"data/embeddings/{f}"), X)
             for n, f in (("Surrey head", "taste_head.surrey.npz"), ("joint head", "taste_head.npz"))}
    preds["street-only head"] = street_head_768(sth.load_street(), np.random.default_rng(0))(X)
    rng = np.random.default_rng(0)
    null = [tc.spearman((X - X.mean(0)) @ rng.normal(size=X.shape[1]), r) for _ in range(200)]
    res["random directions: |rho| 95th percentile"] = round(float(np.percentile(np.abs(null), 95)), 3)

    # pairs: same season and category, clear residual gap
    season = np.array([prod[k]["season"] for k in keys]); cat = np.array([prod[k]["category"] for k in keys])
    i, j = rng.integers(0, len(keys), 400000), rng.integers(0, len(keys), 400000)
    m = (season[i] == season[j]) & (cat[i] == cat[j]) & (np.abs(r[i] - r[j]) > 0.5) & (i != j)
    i, j = i[m][:20000], j[m][:20000]
    res["pairs"] = int(len(i))
    for n, u in preds.items():
        rho = tc.spearman(u, r)
        acc = float((((u[i] - u[j]) > 0) == (r[i] > r[j])).mean())
        res[n] = dict(spearman_with_residual=round(float(rho), 3), pair_accuracy=round(acc, 3))
    # reference: ridge on PCA-128 of the embedding, 5-fold CV, fitted on the residual
    fold = rng.permutation(len(keys)) % 5; pred = np.zeros(len(keys))
    for f in range(5):
        tr, te = fold != f, fold == f
        mu = X[tr].mean(0); Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)[2][:128]
        Z = (X - mu) @ Vt.T; sd = Z[tr].std(0); Z /= sd
        w = np.linalg.solve(Z[tr].T @ Z[tr] + 100 * np.eye(128), Z[tr].T @ (r[tr] - r[tr].mean()))
        pred[te] = Z[te] @ w
    res["ridge on the embedding, fitted on sales (5-fold CV)"] = dict(
        spearman_with_residual=round(float(tc.spearman(pred, r)), 3),
        pair_accuracy=round(float((((pred[i] - pred[j]) > 0) == (r[i] > r[j])).mean()), 3))
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
