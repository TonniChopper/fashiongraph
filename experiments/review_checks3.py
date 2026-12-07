"""
Third review round (07 Dec 2026). Numpy only.

    python experiments/review_checks3.py

  street_vs_photo  is the street->Surrey transfer explained by photographic features? street head with the ten
                   photo features partialled out; in-domain CV gain over the photo floor; cluster-bootstrap CIs
  vev_ci           vote-equivalent values with bootstrap intervals (Surrey: over annotators; pilot: over houses)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402
from taste_core import newton_logistic as fit  # noqa: E402

OUT = "experiments/out/review_checks3_results.json"


def boot_ci(hits, cluster, B=2000, seed=0):
    hits = np.asarray(hits, float); uk, inv = np.unique(cluster, return_inverse=True)
    s = np.bincount(inv, hits, len(uk)); n = np.bincount(inv, None, len(uk))
    rng = np.random.default_rng(seed)
    bs = [s[ix].sum() / n[ix].sum() for ix in (rng.integers(0, len(uk), len(uk)) for _ in range(B))]
    return [round(float(hits.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def street_vs_photo(out):
    import street_taste_head as sth
    from vote_value import street_head_768
    D = tc.load_surrey(); S = sth.load_street()
    A, B, Y = D["A"], D["B"], D["Y"]; C = D["C"]
    cl = np.minimum(D["bi"][A], D["bi"][B]) * 1000 + np.maximum(D["bi"][A], D["bi"][B])   # cluster: pair of base photos
    res = {}
    for seed in (0, 1, 2):
        u = street_head_768(S, np.random.default_rng(seed))(D["E"])
        Cz = np.c_[np.ones(len(u)), (C - C.mean(0)) / (C.std(0) + 1e-9)]
        r2 = 1 - np.var(u - Cz @ np.linalg.lstsq(Cz, u, rcond=None)[0]) / np.var(u)
        ur = u - Cz @ np.linalg.lstsq(Cz, u, rcond=None)[0]                   # photo features partialled out
        row = dict(zero_shot=boot_ci(((u[A] - u[B]) > 0) == (Y > 0.5), cl),
                   zero_shot_photo_features_removed=boot_ci(((ur[A] - ur[B]) > 0) == (Y > 0.5), cl),
                   share_of_street_utility_explained_by_photo_features=round(float(r2), 3))
        # in-domain, base-photo-disjoint: photo floor vs photo floor + the street utility as one extra feature
        g = defaultdict(list)
        for s in range(10):
            te = tc.split_mask(D, s); trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
            Zc = tc.prep(C, te); Zu = np.c_[Zc, (u - u[~te].mean()) / u[~te].std()]
            for name, Z in (("photo floor (fitted on Surrey)", Zc), ("photo floor + street utility (1 coefficient)", Zu)):
                w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], 1e-3); g[name].append(tc.pair_acc(Z, w, A, B, Y, tem))
        d = np.array(g["photo floor + street utility (1 coefficient)"]) - np.array(g["photo floor (fitted on Surrey)"])
        row["in-domain"] = {k: round(float(np.mean(v)), 3) for k, v in g.items()}
        row["in-domain gain"] = dict(mean=round(float(d.mean()), 3),
                                     corrected_t=round(float(d.mean() / np.sqrt((0.1 + 0.25) * d.var(ddof=1))), 2))
        res[f"seed {seed}"] = row
    out["street_vs_photo"] = res
    print(json.dumps(res, indent=1))


def interp_equiv(ks, a, x):
    a = np.maximum.accumulate(np.asarray(a, float)); ks = np.asarray(ks, float)
    if x <= 0.5:
        return 0.0
    if x <= a[0]:
        return float(ks[0] * (x - 0.5) / max(a[0] - 0.5, 1e-9))
    if x >= a[-1]:
        return float("inf")
    j = np.searchsorted(a, x); t = (x - a[j - 1]) / max(a[j] - a[j - 1], 1e-9)
    return float(np.exp(np.log(ks[j - 1]) + t * (np.log(ks[j]) - np.log(ks[j - 1]))))


def vev_ci(out):
    import street_taste_head as sth
    from vote_value import street_head_768, unit, ls_dir, LAM
    D = tc.load_surrey(); S = sth.load_street()
    ust = street_head_768(S, np.random.default_rng(0))(D["E"])
    ids = list(D["ann"]); ks = (5, 10, 20, 40, 80, 160, 320)
    rng = np.random.default_rng(0)
    per = {a: dict(scratch=defaultdict(list), cons=[], street=[]) for a in ids}
    for s in range(5):
        te = tc.split_mask(D, s); Z = tc.design([(D["E"], 64)], te)
        for a in ids:
            A, B, y = D["ann"][a]; tr, tm = (~te[A]) & (~te[B]), te[A] & te[B]
            Xtr, ytr, Xte, yte = Z[A[tr]] - Z[B[tr]], y[tr], Z[A[tm]] - Z[B[tm]], y[tm]
            Xs, ys = [], []
            for b in ids:
                if b != a:
                    Ab, Bb, yb = D["ann"][b]; t = (~te[Ab]) & (~te[Bb]); Xs.append(Z[Ab[t]] - Z[Bb[t]]); ys.append(yb[t])
            wc = fit(np.vstack(Xs), np.concatenate(ys), 1e-2)
            per[a]["cons"].append(float(((Xte @ wc > 0) == (yte > 0.5)).mean()))
            ds = ust[A[tm]] - ust[B[tm]]
            per[a]["street"].append(float(((ds > 0) == (yte > 0.5)).mean()))
            for k in ks:
                accs = []
                for _ in range(10):
                    sel = rng.choice(len(ytr), k, replace=False)
                    w = fit(Xtr[sel], ytr[sel], LAM); accs.append(((Xte @ w > 0) == (yte > 0.5)).mean())
                per[a]["scratch"][k].append(float(np.mean(accs)))
        print(f"  split {s} done", flush=True)
    A_scr = np.array([[np.mean(per[a]["scratch"][k]) for k in ks] for a in ids])
    A_con = np.array([np.mean(per[a]["cons"]) for a in ids]); A_st = np.array([np.mean(per[a]["street"]) for a in ids])
    def v(ix):
        c = A_scr[ix].mean(0)
        return interp_equiv(ks, c, A_con[ix].mean()), interp_equiv(ks, c, A_st[ix].mean())
    point = v(np.arange(10))
    bs = np.array([v(rng.integers(0, 10, 10)) for _ in range(2000)])
    res = dict(curve=dict(zip(map(str, ks), np.round(A_scr.mean(0), 3).tolist())),
               consensus_zero_shot=round(float(A_con.mean()), 3), street_zero_shot=round(float(A_st.mean()), 3),
               vev_consensus=[round(point[0], 1)] + [round(float(x), 1) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
               vev_street=[round(point[1], 1)] + [round(float(x), 1) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
               note="bootstrap over the ten annotators; 5 splits; scratch curve = mean of 10 draws per k")
    out["vev_ci"] = res
    print(json.dumps(res, indent=1))


def main():
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = {}
    for f in (street_vs_photo, vev_ci):
        print(f"\n== {f.__name__}", flush=True); f(out)
        json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
