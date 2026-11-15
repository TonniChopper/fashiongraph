"""
Does the knowledge graph improve trend prediction? A rolling-origin backtest on Vogue Runway.

Target: how strongly a house's shows in year t+1 express a visual concept (mean look z from
fg.kg.temporal), for every (house, concept) observed in both t and t+1. Everything a model uses
is known at the end of year t; models are refitted every year on targets up to t (ridge,
pooled over houses and concepts). Test years 2006–2023.

Feature sets (each adds to the previous one):
  persistence          y[h,c,t]                      (no model; the bar to beat)
  own history          y[h,c,t], mean of y[h,c,t-2..t], change y[h,c,t]-y[h,c,t-1]
  + market             what all other houses showed in t, and its change since t-1
  + KG neighbours      market change of the concepts linked to c in the KG (co-associated with the
                       same brands/designers/aesthetics in the non-visual sources)
  + visual neighbours  market change of the concepts that co-occur with c in shows up to t
                       (a data-derived graph, the control for "any graph helps")

Metrics per test year, then averaged: error relative to persistence (MAE ratio < 1 = better),
Spearman between predicted and actual change across (house, concept), and how often the sign of
the change is right on the half of cases with the largest actual change.

    python experiments/trend_backtest.py            # numpy only, ~1 min
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from fg.kg.schema import canonical_entity  # noqa: E402
from fg.kg.temporal import load  # noqa: E402

KG = "data/kg/fashion_kg.sqlite"
OUT = "experiments/out/trend_backtest_results.json"


def panel(Z, shows):
    """house x year x concept means, and the market (all houses) per year."""
    houses = sorted({s["house"] for s in shows})
    years = sorted({s["year"] for s in shows if s["year"] > 0})
    H, Y = {h: i for i, h in enumerate(houses)}, {y: i for i, y in enumerate(years)}
    S = np.zeros((len(houses), len(years), Z.shape[1])); N = np.zeros((len(houses), len(years)))
    for i, s in enumerate(shows):
        if s["year"] > 0:
            S[H[s["house"]], Y[s["year"]]] += Z[i]; N[H[s["house"]], Y[s["year"]]] += 1
    P = np.where(N[..., None] > 0, S / np.maximum(N, 1)[..., None], np.nan)
    return P, N, houses, years


def kg_graph(terms, kg=KG, max_hub=15):
    """Concepts linked directly in the non-visual KG, or through a shared neighbour that is not a hub
    (degree <= max_hub; brands and designers link to almost everything and would make the graph flat)."""
    con = sqlite3.connect(kg)
    rows = con.execute("SELECT subject_key, object_key FROM triples WHERE source NOT LIKE 'vision:%'").fetchall()
    con.close()
    nbr = defaultdict(set)
    for a, b in rows:
        nbr[a].add(b); nbr[b].add(a)
    keys = [canonical_entity(t) for t in terms]
    A = np.zeros((len(terms), len(terms)))
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            if i != j and ki in nbr and kj in nbr and (
                    kj in nbr[ki] or any(len(nbr[x]) <= max_hub for x in nbr[ki] & nbr[kj])):
                A[i, j] = 1
    covered = sum(k in nbr for k in keys)
    return A, covered


def visual_graph(Z_train, k=10):
    """Each concept's k most co-expressed concepts across training shows."""
    C = np.corrcoef(Z_train.T)
    np.fill_diagonal(C, -np.inf)
    A = np.zeros_like(C)
    for i in range(len(C)):
        A[i, np.argsort(-C[i])[:k]] = 1
    return A


def rownorm(A):
    d = A.sum(1, keepdims=True)
    return np.where(d > 0, A / np.maximum(d, 1), 0)


def features(P, t, A_kg, A_vis):
    """Feature blocks for predicting t+1 from data up to t; returns dict of (H, C, k) arrays."""
    cur, prev = P[:, t], P[:, t - 1]
    hist = np.nanmean(P[:, max(0, t - 2):t + 1], axis=1)
    own_d = np.nan_to_num(cur - prev)
    # market excluding the house itself
    tot, cnt = np.nansum(P[:, t], 0), np.sum(~np.isnan(P[:, t, 0]))
    tot_p, cnt_p = np.nansum(P[:, t - 1], 0), np.sum(~np.isnan(P[:, t - 1, 0]))
    mkt = (tot[None] - np.nan_to_num(cur)) / np.maximum(cnt - (~np.isnan(cur[:, :1])), 1)
    mkt_all, mkt_prev = tot / max(cnt, 1), tot_p / max(cnt_p, 1)
    mkt_d = mkt_all - mkt_prev
    H = P.shape[0]
    house_mean = np.nanmean(P[:, :t + 1], axis=1)
    blocks = dict(
        house=house_mean[..., None],
        own=np.stack([cur, hist, own_d, house_mean], -1),
        market=np.stack([mkt, np.broadcast_to(mkt_d, cur.shape)], -1),
        kg=np.broadcast_to((rownorm(A_kg) @ mkt_d)[None, :, None], cur.shape + (1,)),
        vis=np.broadcast_to((rownorm(A_vis) @ mkt_d)[None, :, None], cur.shape + (1,)),
    )
    return {k: np.nan_to_num(v.reshape(H * cur.shape[1], -1)) for k, v in blocks.items()}, cur.reshape(-1)


def ridge(X, y, l2=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.linalg.solve(Xs.T @ Xs + l2 * np.diag([0] + [1] * X.shape[1]), Xs.T @ y)
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-test", type=int, default=2006)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    Z, terms, types, shows = load()
    P, N, houses, years = panel(Z, shows)
    A_kg, covered = kg_graph(terms)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    print(f"{len(houses)} houses, years {years[0]}-{years[-1]}, {len(terms)} concepts; "
          f"{covered} concepts are KG nodes, {int(A_kg.sum() / 2)} KG links among them")
    sets = {"house mean so far": ["house"], "own history": ["own"], "+ market": ["own", "market"], "+ KG neighbours": ["own", "market", "kg"],
            "+ visual neighbours": ["own", "market", "vis"]}
    year_idx = {y: i for i, y in enumerate(years)}
    res = defaultdict(lambda: defaultdict(list))
    for ty in years:
        t1 = year_idx[ty]
        if ty < a.first_test or t1 < 3:
            continue
        # visual graph from shows strictly before the test year
        tr_shows = np.array([0 < s["year"] < ty for s in shows])
        A_vis = visual_graph(Z[tr_shows])
        train = defaultdict(list); ytr = []
        for t in range(2, t1 - 1):                                   # targets at t+1 <= t1-1
            F, _ = features(P, t, A_kg, A_vis)
            yy = P[:, t + 1].reshape(-1); ok = ~np.isnan(yy) & ~np.isnan(P[:, t].reshape(-1))
            for k in F:
                train[k].append(F[k][ok])
            ytr.append(yy[ok])
        if not ytr:
            continue
        ytr = np.concatenate(ytr)
        F, cur = features(P, t1 - 1, A_kg, A_vis)
        yte = P[:, t1].reshape(-1)
        ok = ~np.isnan(yte) & ~np.isnan(cur)
        actual_d = yte[ok] - cur[ok]
        big = np.abs(actual_d) >= np.median(np.abs(actual_d))
        mae_p = np.abs(actual_d).mean()
        res["persistence"]["mae_ratio"].append(1.0)
        for name, blocks in sets.items():
            Xtr = np.concatenate([np.concatenate(train[k]) for k in blocks], 1)
            pred = ridge(Xtr, ytr)(np.concatenate([F[k][ok] for k in blocks], 1))
            pd_ = pred - cur[ok]
            res[name]["mae_ratio"].append(float(np.abs(yte[ok] - pred).mean() / mae_p))
            res[name]["spearman_change"].append(spearman(pd_, actual_d))
            res[name]["sign_on_big_moves"].append(float((np.sign(pd_[big]) == np.sign(actual_d[big])).mean()))
    # ---- market-level task: next year's mean over all houses, per concept (less noise) ----
    M = np.array([np.nanmean(P[:, t], 0) for t in range(len(years))])            # years x concepts
    for ty in years:
        t1 = year_idx[ty]
        if ty < a.first_test or t1 < 4:
            continue
        tr_shows = np.array([0 < s["year"] < ty for s in shows])
        A_vis = visual_graph(Z[tr_shows])

        def feats(t):
            d = M[t] - M[t - 1]
            return dict(own=np.c_[M[t], M[max(0, t - 2):t + 1].mean(0), d, M[:t + 1].mean(0)],
                        kg=(rownorm(A_kg) @ d)[:, None], vis=(rownorm(A_vis) @ d)[:, None])
        Xs = defaultdict(list); ys = []
        for t in range(2, t1 - 1):
            f = feats(t)
            for k in f:
                Xs[k].append(f[k])
            ys.append(M[t + 1])
        ys = np.concatenate(ys); f = feats(t1 - 1)
        act = M[t1] - M[t1 - 1]
        for name, blocks in {"market: own history": ["own"], "market: + KG neighbours": ["own", "kg"],
                             "market: + visual neighbours": ["own", "vis"]}.items():
            pred = ridge(np.concatenate([np.concatenate(Xs[k]) for k in blocks], 1), ys)(
                np.concatenate([f[k] for k in blocks], 1))
            res[name]["mae_ratio"].append(float(np.abs(M[t1] - pred).mean() / np.abs(act).mean()))
            res[name]["spearman_change"].append(spearman(pred - M[t1 - 1], act))
            big = np.abs(act) >= np.median(np.abs(act))
            res[name]["sign_on_big_moves"].append(float((np.sign(pred - M[t1 - 1])[big] == np.sign(act[big])).mean()))
    summary = {m: {k: (round(float(np.mean(v)), 3), round(float(np.std(v)), 3)) for k, v in d.items()}
               for m, d in res.items()}
    print(f"\n{'model':22s} {'MAE / persistence':>18s} {'ρ predicted vs actual change':>30s} {'sign on big moves':>18s}")
    for m, d in summary.items():
        f = lambda k: f"{d[k][0]:.3f} ± {d[k][1]:.3f}" if k in d else "—"  # noqa: E731
        print(f"{m:22s} {f('mae_ratio'):>18s} {f('spearman_change'):>30s} {f('sign_on_big_moves'):>18s}")
    # paired KG vs visual vs market
    for x, base in (("+ KG neighbours", "+ market"), ("+ visual neighbours", "+ market"),
                    ("market: + KG neighbours", "market: own history"),
                    ("market: + visual neighbours", "market: own history"),
                    ("own history", "house mean so far")):
        dlt = np.array(res[x]["spearman_change"]) - np.array(res[base]["spearman_change"])
        print(f"{x} vs {base}: Δρ = {dlt.mean():+.4f} ± {dlt.std():.4f} over {len(dlt)} test years")
        summary[f"paired {x} - {base}"] = (round(float(dlt.mean()), 4), round(float(dlt.std()), 4))
    summary["kg_coverage"] = dict(concepts=len(terms), kg_nodes=int(covered), kg_links=int(A_kg.sum() / 2))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
