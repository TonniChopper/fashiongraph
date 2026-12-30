"""
Non-linear heads with enough data (numpy only).

On Surrey (~850 distinct training images per split) MLP heads were 0.01-0.03 below the linear head
(review_checks4.py --only mlp). Chictopia has ~48k street posts with crowd votes, so here the same
2-layer MLP Bradley-Terry head (review_checks4.mlp_bt) is trained on follower-matched street pairs and
compared with the linear head on the same features:

  street   accuracy on follower-matched pairs of held-out test posts
  surrey   accuracy on every individual Surrey vote (the heads never saw Surrey)

    python experiments/review_checks6.py --seed 0 --model linear mlp:128:1e-3:1e-3   # models of one seed
    python experiments/review_checks6.py                                              # summary so far

  The MLP configuration is chosen per seed by accuracy on validation pairs (held-out training posts);
  test pairs and Surrey votes are never used for the choice.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402
import street_taste_head as sth  # noqa: E402
from review_checks4 import mlp_bt  # noqa: E402

OUT = "experiments/out/review_checks6_results.json"


def load_out():
    try:
        return json.load(open(OUT))
    except (OSError, ValueError):
        return {}


def setup(seed, n_pairs):
    rng = np.random.default_rng(seed)
    S = sth.load_street()
    tr_all = np.flatnonzero(S["tr"])
    val_posts = rng.choice(tr_all, int(0.15 * len(tr_all)), replace=False)
    fit_mask = S["tr"].copy(); fit_mask[val_posts] = False
    val_mask = np.zeros_like(S["tr"]); val_mask[val_posts] = True

    # PCA-256 fitted on training posts only, z-scored with training statistics
    mu = S["E"][fit_mask].mean(0)
    Vt = np.linalg.svd(S["E"][fit_mask][::4] - mu, full_matrices=False)[2][:256]
    Z = (S["E"] - mu) @ Vt.T; sd = Z[fit_mask].std(0); Z /= sd

    i, j, y = sth.street_pairs(S, fit_mask, n_pairs, rng)
    vi, vj, vy = sth.street_pairs(S, val_mask, n_pairs // 5, rng)
    ti, tj, ty = sth.street_pairs(S, S["te"], n_pairs // 2, rng)

    D = tc.load_surrey()
    ES = D["E"] / np.linalg.norm(D["E"], axis=1, keepdims=True)
    ZS = (ES - mu) @ Vt.T / sd
    return dict(Z=Z, ZS=ZS, tr=(i, j, y), va=(vi, vj, vy), te=(ti, tj, ty), sv=(D["A"], D["B"], D["Y"]),
                posts=int(len(np.unique(np.r_[i, j]))))


def acc(u, pairs):
    a, b, y = pairs
    return round(float(((u[a] - u[b] > 0) == (y > 0.5)).mean()), 4)


def run(seed, n_pairs, model):
    """model: "linear" or "mlp:<hidden>:<l2>:<lr>". The test pairs and Surrey votes are only scored, never used
    for choosing a model: configurations are compared on the validation pairs."""
    X = setup(seed, n_pairs)
    Z, ZS = X["Z"], X["ZS"]; i, j, y = X["tr"]; vi, vj, vy = X["va"]
    if model == "linear":
        w = tc.newton_logistic(Z[i] - Z[j], y, 1e-2); u, uS = Z @ w, ZS @ w
    else:
        _, h, l2, lr = model.split(":")
        P, util = mlp_bt(Z[i], Z[j], y, Z[vi], Z[vj], vy, hidden=int(h), l2=float(l2), lr=float(lr),
                         epochs=40, seed=seed)
        u, uS = util(Z, P)[0], util(ZS, P)[0]
    return {"validation pairs": acc(u, X["va"]), "street test pairs": acc(u, X["te"]),
            "surrey votes": acc(uS, X["sv"]), "train pairs": int(len(y)), "distinct train posts": X["posts"]}


def summary(out):
    """Per seed: the linear head, and the MLP configuration with the best validation accuracy."""
    rows = {}
    for key, models in out.items():
        if not key.startswith("seed "):
            continue
        mlps = {m: r for m, r in models.items() if m.startswith("mlp")}
        if "linear" not in models or not mlps:
            continue
        best = max(mlps, key=lambda m: mlps[m]["validation pairs"])
        rows[key] = {"linear": models["linear"], "best MLP (by validation)": best, "MLP": mlps[best]}
    if not rows:
        return {}
    s = {"seeds": len(rows), "picked": {k: v["best MLP (by validation)"] for k, v in rows.items()}}
    for m in ("validation pairs", "street test pairs", "surrey votes"):
        lin = [r["linear"][m] for r in rows.values()]; mlp = [r["MLP"][m] for r in rows.values()]
        s[m] = {"linear": round(float(np.mean(lin)), 3), "best MLP": round(float(np.mean(mlp)), 3),
                "gain": round(float(np.mean(np.array(mlp) - np.array(lin))), 3)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--pairs", type=int, default=1000000, help="candidate pairs; about 9%% survive the filter")
    ap.add_argument("--model", nargs="*", default=["linear"], help='"linear" and/or "mlp:<hidden>:<l2>:<lr>"')
    a = ap.parse_args()
    out = load_out()
    if a.seed is not None:
        for m in a.model:
            out.setdefault(f"seed {a.seed}", {})[m] = run(a.seed, a.pairs, m)
            json.dump(out, open(OUT, "w"), indent=1)
    out["summary"] = summary(out)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
