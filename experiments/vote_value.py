"""
What is a taste model worth, in the target's own votes?  (numpy only)

For a source model s and a target t (a person, a crowd, a panel) we fit a Bradley-Terry head on k of the
target's own pairwise votes, either from scratch (prior mean 0) or shrunk toward s (prior mean = s's direction,
rescaled), and score held-out target votes. Vote-equivalent value: how many extra own votes the
from-scratch head needs to match the s-prior head at k (and s alone at k = 0).

    python experiments/vote_value.py [--only surrey street pilot team] [--reps 20]

Targets
  surrey  each of the ten Surrey annotators, base-photo-disjoint splits; sources: consensus of the OTHER nine
          (in-domain), a street head fitted on Chictopia only (cross-domain), a random direction
  street  the Chictopia crowd (follower-matched pairs of test posts); source: the Surrey head (cross-domain)
  pilot   the runway pilot rater, leave-one-house-out; sources: Surrey head, joint head, Claude's head
  team    each of the five panel members, 5-fold within rater; sources: Surrey head, joint head
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402
from taste_core import newton_logistic as fit  # noqa: E402

OUT = "experiments/out/vote_value_results.json"
KS = (0, 5, 10, 20, 40, 80, 160, 320)
LAM = 0.3


def logistic_prior(X, y, m, lam=LAM, iters=40):
    n, d = X.shape
    w = m.copy()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) / n + lam * (w - m)
        H = (X.T * (p * (1 - p) + 1e-9)) @ X / n + lam * np.eye(d)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def ls_dir(u, Z):
    """A source utility u over the target's items, expressed as a direction in the target feature space Z."""
    return unit(np.linalg.lstsq(np.c_[Z, np.ones(len(Z))], u, rcond=None)[0][:Z.shape[1]])


def curve(Xtr, ytr, Xte, yte, priors, rng, reps, ks=KS, acc=None):
    """acc[name][k] += list of hits. priors: name -> unit direction or None (random)."""
    scale = np.linalg.norm(fit(Xtr, ytr, LAM))          # one scalar: how strongly the target's own head is used
    for k in ks:
        if k > len(ytr):
            continue
        for rep in range(1 if k in (0, len(ytr)) else reps):
            sel = rng.choice(len(ytr), k, replace=False) if k else None
            for name, d in priors.items():
                if name == "from scratch" and k == 0:
                    continue
                m = (unit(rng.normal(size=Xtr.shape[1])) if d is None else d) * scale
                w = m if k == 0 else logistic_prior(Xtr[sel], ytr[sel], m)
                acc[name][k].extend(((Xte @ w > 0) == (yte > 0.5)).tolist())
    return acc


def summarise(acc):
    res = {}
    for name, d in acc.items():
        res[name] = {str(k): [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(d.items())}
    scratch = {k: np.mean(v) for k, v in acc.get("from scratch", {}).items()}
    if scratch:
        ks = np.array(sorted(scratch)); a = np.array([scratch[k] for k in ks])
        a = np.maximum.accumulate(a)                       # monotone envelope for interpolation

        def equiv(x):
            if x <= a[0]:
                return 0.0 if x <= 0.5 else float(ks[0]) * max(0.0, (x - 0.5) / max(a[0] - 0.5, 1e-9))
            if x >= a[-1]:
                return float("inf")
            j = np.searchsorted(a, x); lo, hi = ks[j - 1], ks[j]
            t = (x - a[j - 1]) / max(a[j] - a[j - 1], 1e-9)
            return float(np.exp(np.log(lo) + t * (np.log(hi) - np.log(lo))))
        vev = {}
        for name, d in acc.items():
            if name == "from scratch":
                continue
            vev[name] = {str(k): (round(equiv(np.mean(v)) - k, 1) if np.isfinite(equiv(np.mean(v))) else f">{int(ks[-1]) - k}")
                         for k, v in sorted(d.items())}
        res["vote-equivalent value (extra own votes)"] = vev
    return res


# ------------------------------------------------------------------ targets
def street_head_768(S, rng, n=200000):
    """A head fitted on Chictopia only (follower-matched pairs of train posts), in the raw embedding space."""
    import street_taste_head as sth
    i, j, y = sth.street_pairs(S, S["tr"], n, rng)
    mu = S["E"][S["tr"]].mean(0)
    Vt = np.linalg.svd(S["E"][S["tr"]][::4] - mu, full_matrices=False)[2][:256]
    Z = (S["E"] - mu) @ Vt.T; sd = Z[S["tr"]].std(0)
    w = fit((Z[i] - Z[j]) / sd, y, 1e-2)
    return lambda X: ((X - mu) @ Vt.T / sd) @ w


def sec_surrey(out, reps):
    import street_taste_head as sth
    D = tc.load_surrey()
    S = sth.load_street()
    rng = np.random.default_rng(0)
    u_street = street_head_768(S, rng)
    Eu = D["E"] / np.linalg.norm(D["E"], axis=1, keepdims=True)
    ust = u_street(Eu)
    ids = list(D["ann"]); acc = defaultdict(lambda: defaultdict(list))
    for s in range(3):
        te = tc.split_mask(D, s)
        Z = tc.design([(D["E"], 64)], te)
        dst = ls_dir(ust, Z)
        for a in ids:
            A, B, y = D["ann"][a]
            tr_m, te_m = (~te[A]) & (~te[B]), te[A] & te[B]
            Xs, ys = [], []
            for b in ids:
                if b != a:
                    Ab, Bb, yb = D["ann"][b]; t = (~te[Ab]) & (~te[Bb])
                    Xs.append(Z[Ab[t]] - Z[Bb[t]]); ys.append(yb[t])
            cons = unit(fit(np.vstack(Xs), np.concatenate(ys), 1e-2))
            priors = {"from scratch": np.zeros(Z.shape[1]), "consensus of the other nine (in-domain)": cons,
                      "Chictopia street head (cross-domain)": dst, "random direction": None}
            curve(Z[A[tr_m]] - Z[B[tr_m]], y[tr_m], Z[A[te_m]] - Z[B[te_m]], y[te_m], priors, rng, reps, acc=acc)
        print(f"  surrey split {s} done", flush=True)
    out["surrey"] = summarise(acc)


def sec_street(out, reps):
    import street_taste_head as sth
    from fg.vision.aesthetics import TasteHead
    S = sth.load_street()
    rng = np.random.default_rng(1)
    mu = S["E"][S["tr"]].mean(0)
    Vt = np.linalg.svd(S["E"][S["tr"]][::4] - mu, full_matrices=False)[2][:64]
    Z = (S["E"] - mu) @ Vt.T; Z /= Z[S["tr"]].std(0)
    h = TasteHead.load("data/embeddings/taste_head.surrey.npz")
    u = sth.utilities(h, S["E"])
    d_surrey = ls_dir(u, Z)
    i, j, y = sth.street_pairs(S, S["te"], 60000, rng)
    acc = defaultdict(lambda: defaultdict(list))
    n_test = 0
    for rep_pool in range(5):                                      # five independent training pools of 400 pairs
        it, jt, yt = sth.street_pairs(S, S["tr"], 40000, rng)
        sel = rng.choice(len(yt), min(400, len(yt)), replace=False)
        te_sel = rng.choice(len(y), min(3000, len(y)), replace=False)
        n_test = len(te_sel)
        curve(Z[it[sel]] - Z[jt[sel]], yt[sel], Z[i[te_sel]] - Z[j[te_sel]], y[te_sel],
              {"from scratch": np.zeros(64), "Surrey head (cross-domain)": d_surrey, "random direction": None},
              rng, reps, acc=acc)
    res = summarise(acc); res["test pairs per pool"] = n_test
    res["Surrey head zero-shot on raw test pairs"] = round(float((((u[i] - u[j]) > 0) == (y > 0.5)).mean()), 3)
    out["street"] = res


def sec_pilot(out, reps):
    import runway_eval as re_
    import team_eval as te_
    from fg.vision.aesthetics import TasteHead
    P, V = re_.load()
    E = np.load(re_.EMB, allow_pickle=True)["embeddings"].astype(np.float64)
    U = E / np.linalg.norm(E, axis=1, keepdims=True)
    mu = E.mean(0); Vt = np.linalg.svd(E - mu, full_matrices=False)[2][:32]
    Z = (E - mu) @ Vt.T; Z /= Z.std(0)
    dirs = {f"{n} (cross-domain)": ls_dir(te_.utilities(TasteHead.load(f"data/embeddings/{f}"), U), Z)
            for n, f in (("Surrey head", "taste_head.surrey.npz"), ("joint head", "taste_head.npz"))}

    def votes(r):
        vs = V[r]
        ids = [i for i in vs if vs[i] in ("left", "right") and not P[i]["repeat_of"] and P[i]["occasion"] is None]
        a = np.array([P[i]["left_idx"] for i in ids]); b = np.array([P[i]["right_idx"] for i in ids])
        return Z[a] - Z[b], np.array([vs[i] == "left" for i in ids], float), np.array([P[i]["show"].split(" — ")[0] for i in ids])
    X, y, house = votes("andrii")
    cl = [votes(r) for r in ("claude-a", "claude-b", "claude-c")]
    rng = np.random.default_rng(2); acc = defaultdict(lambda: defaultdict(list))
    for h in np.unique(house):
        tr, te = house != h, house == h
        dcl = unit(fit(np.vstack([c[0][c[2] != h] for c in cl]), np.concatenate([c[1][c[2] != h] for c in cl]), LAM))
        priors = {"from scratch": np.zeros(32), **dirs, "Claude's head (same domain, model rater)": dcl, "random direction": None}
        curve(X[tr], y[tr], X[te], y[te], priors, rng, reps, ks=(0, 5, 10, 20, 40, 80), acc=acc)
    out["pilot"] = summarise(acc)


def sec_team(out, reps):
    import team_eval as te_
    from fg.vision.aesthetics import TasteHead
    P, votes = te_.load_votes()
    emb = te_.Emb()
    hum = [v for v in votes if v["domain"] == "team" and v["human"] and v["choice"] in te_.LR]
    ids = sorted({v["id"] for v in hum}); row = {i: k for k, i in enumerate(ids)}
    XL = np.array([emb(P[i], "left") for i in ids]); XR = np.array([emb(P[i], "right") for i in ids])
    allx = np.vstack([XL, XR]); mu = allx.mean(0)
    Vt = np.linalg.svd(allx - mu, full_matrices=False)[2][:32]
    zl, zr = (XL - mu) @ Vt.T, (XR - mu) @ Vt.T; sd = np.vstack([zl, zr]).std(0); zl /= sd; zr /= sd
    Zall = np.vstack([zl, zr])
    dirs = {f"{n} (cross-domain)": ls_dir(np.concatenate([te_.utilities(h, XL), te_.utilities(h, XR)]), Zall)
            for n, h in (("Surrey head", TasteHead.load("data/embeddings/taste_head.surrey.npz")),
                         ("joint head", TasteHead.load("data/embeddings/taste_head.npz")))}
    rng = np.random.default_rng(3); acc = defaultdict(lambda: defaultdict(list))
    for r in sorted({v["rater"] for v in hum}):
        R = [v for v in hum if v["rater"] == r]
        X = np.array([zl[row[v["id"]]] - zr[row[v["id"]]] for v in R]); y = np.array([v["choice"] == "left" for v in R], float)
        fold = rng.permutation(len(R)) % 5
        for f in range(5):
            tr, te = fold != f, fold == f
            curve(X[tr], y[tr], X[te], y[te], {"from scratch": np.zeros(32), **dirs, "random direction": None},
                  rng, reps, ks=(0, 5, 10, 20, 40), acc=acc)
    out["team"] = summarise(acc)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = {}
    secs = dict(surrey=sec_surrey, street=sec_street, pilot=sec_pilot, team=sec_team)
    for k in a.only or secs:
        print(f"\n== {k}", flush=True)
        secs[k](out, a.reps)
        json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
        print(json.dumps(out[k], indent=1, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
