"""
Checks requested by the review of the arXiv draft (26 Nov 2026). Numpy only, runs on a CPU.

    python experiments/review_checks.py            # all sections
    python experiments/review_checks.py --only field body

Sections
  field     taste field with a leave-one-annotator-out basis (the person never shapes U)
  stats     Nadeau-Bengio corrected resampled t-test for the factorisation gain; gap closure under several floors
  nonlinear random-Fourier-feature (non-linear) BT head vs the linear head, paired by split
  body      is body shape still decodable after the deployed body-blind projection? probe control at equal dims
  band      Surrey: pair cosine distribution, and in-domain accuracy inside the team's 0.55-0.85 sampling band
  pilot     runway pilot: personal head with show- vs house-level folds, bootstrap CIs; Wilson CIs for counts
  team      power (minimum detectable accuracy), ceiling-normalised transfer test, accuracy by pair cosine,
            Claude vs people on the same pairs
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402
from taste_core import newton_logistic as fit  # noqa: E402

OUT = "experiments/out/review_checks_results.json"
SEEDS = range(10)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(p, 3), round(c - h, 3), round(c + h, 3), n


# ------------------------------------------------------------------ field
def sec_field(D, out):
    parts = tc.factorised(D["E"], D, 128, 32)
    ids = list(D["ann"])
    rows = defaultdict(list)
    for s in SEEDS:
        te = tc.split_mask(D, s)
        Z = tc.design(parts, te); TR, TE = {}, {}
        for a, (A, B, y) in D["ann"].items():
            trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
            TR[a] = (Z[A[trm]] - Z[B[trm]], y[trm]); TE[a] = (Z[A[tem]] - Z[B[tem]], y[tem])
        acc = lambda w, t: float((((t[0] @ w) > 0) == (t[1] > 0.5)).mean())  # noqa: E731
        res_all = {}
        wc_all = fit(np.vstack([TR[a][0] for a in ids]), np.concatenate([TR[a][1] for a in ids]), 1e-2)
        for a in ids:
            res_all[a] = fit(TR[a][0], TR[a][1], 0.1, offset=TR[a][0] @ wc_all)
        Vt_all = np.linalg.svd(np.stack([res_all[a] for a in ids]), full_matrices=False)[2]
        r_own, r_cons, r_loo_cons = [], [], []
        per = defaultdict(list)
        for a in ids:
            others = [b for b in ids if b != a]
            wc = fit(np.vstack([TR[b][0] for b in others]), np.concatenate([TR[b][1] for b in others]), 1e-2)
            V = np.stack([fit(TR[b][0], TR[b][1], 0.1, offset=TR[b][0] @ wc) for b in others])
            Vt = np.linalg.svd(V, full_matrices=False)[2]
            r_own.append(acc(fit(*TR[a], 1e-2), TE[a]))
            r_cons.append(acc(wc_all, TE[a])); r_loo_cons.append(acc(wc, TE[a]))
            for r in (1, 2, 3, 4):
                Bm = np.c_[wc, Vt[:r].T]
                per[f"rank {r}, basis without the person"].append(acc(Bm @ fit(TR[a][0] @ Bm, TR[a][1], 1e-3), TE[a]))
                Bm = np.c_[wc_all, Vt_all[:r].T]
                per[f"rank {r}, basis with the person (as in the draft)"].append(acc(Bm @ fit(TR[a][0] @ Bm, TR[a][1], 1e-3), TE[a]))
        rows["consensus (all ten)"].append(np.mean(r_cons))
        rows["consensus (other nine)"].append(np.mean(r_loo_cons))
        rows["own full model (160-d)"].append(np.mean(r_own))
        for k, v in per.items():
            rows[k].append(np.mean(v))
    res = {k: [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)] for k, v in rows.items()}
    cons, own = res["consensus (other nine)"][0], res["own full model (160-d)"][0]
    for k in res:
        res[k].append(round((res[k][0] - cons) / (own - cons), 2))
    out["field"] = res
    for k, v in res.items():
        print(f"  {k:48s} {v[0]:.3f} ± {v[1]:.3f}   share of gain {v[2]:+.0%}")


# ------------------------------------------------------------------ stats
def sec_stats(D, out):
    R = json.load(open("experiments/out/taste_v2_results.json"))["ladder"]
    k_lin = next(k for k in R if "PCA-256" in k); k_fac = next(k for k in R if "factorisation" in k)
    a, b = np.array(R[k_lin]["acc"]), np.array(R[k_fac]["acc"])
    d = b - a; n = len(d); rho = 0.2 / 0.8
    t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    t_corr = d.mean() / np.sqrt((1 / n + rho) * d.var(ddof=1))
    from math import erf, sqrt
    p = lambda t: 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))  # normal approx.  # noqa: E731
    res = dict(diff=round(float(d.mean()), 4), sd=round(float(d.std(ddof=1)), 4), n_splits=n,
               t_naive=round(float(t_naive), 2), t_corrected=round(float(t_corr), 2),
               p_corrected_normal_approx=round(p(t_corr), 3))
    se_lin = np.sqrt((1 / n + rho) * a.var(ddof=1))
    res["frozen head, corrected 95% half-width"] = round(float(1.96 * se_lin), 3)
    ceil = 0.676
    res["gap_closed"] = {f"floor {f}": {m: round((v - f) / (ceil - f), 2) for m, v in (("frozen", a.mean()), ("factorised", b.mean()))}
                         for f in (0.5, 0.521, 0.551, 0.580, 0.617)}
    out["stats"] = res
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ nonlinear
def sec_nonlinear(D, out):
    A, B, Y = D["A"], D["B"], D["Y"]
    rows = defaultdict(list)
    for s in SEEDS:
        te = tc.split_mask(D, s)
        Z = tc.design([(D["E"], 256)], te)
        trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
        w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], 1e-2)
        rows["linear, PCA-256"].append(tc.pair_acc(Z, w, A, B, Y, tem))
        rng = np.random.default_rng(100 + s)
        for gamma in (1.0, 4.0, 16.0):
            W = rng.normal(0, 1 / np.sqrt(gamma * Z.shape[1]), (Z.shape[1], 1024)); b0 = rng.uniform(0, 2 * np.pi, 1024)
            F = np.cos(Z @ W + b0); F = (F - F[~te].mean(0)) / (F[~te].std(0) + 1e-8)
            for l2 in (1e-3, 1e-2):
                w = fit(F[A[trm]] - F[B[trm]], Y[trm], l2)
                rows[f"RFF-1024, bandwidth {gamma}, l2 {l2}"].append(tc.pair_acc(F, w, A, B, Y, tem))
            G = np.c_[Z, F]
            w = fit(G[A[trm]] - G[B[trm]], Y[trm], 1e-2)
            rows[f"linear + RFF, bandwidth {gamma}"].append(tc.pair_acc(G, w, A, B, Y, tem))
        print(f"  split {s} done", flush=True)
    ref = np.array(rows["linear, PCA-256"])
    res = {k: dict(acc=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3),
                   paired=round(float(np.mean(np.array(v) - ref)), 3), paired_sd=round(float(np.std(np.array(v) - ref)), 3))
           for k, v in rows.items()}
    out["nonlinear"] = res
    for k, v in res.items():
        print(f"  {k:40s} {v['acc']:.3f} ± {v['sd']:.3f}   paired {v['paired']:+.3f} ± {v['paired_sd']:.3f}")


# ------------------------------------------------------------------ body
def decode(D, F, y, k, lam, folds=10):
    perm = np.random.default_rng(0).permutation(D["nb"]); cls = np.unique(y); accs = []
    for f in range(folds):
        tb = np.zeros(D["nb"], bool); tb[perm[f::folds]] = True; te = tb[D["bi"]]
        Z = np.c_[tc.prep(F, te, k), np.ones(len(y))]
        T = (y[~te][:, None] == cls[None, :]).astype(float)
        W = np.linalg.solve(Z[~te].T @ Z[~te] + lam * np.eye(Z.shape[1]), Z[~te].T @ T)
        accs.append((cls[(Z[te] @ W).argmax(1)] == y[te]).mean())
    return round(float(np.mean(accs)), 3)


def sec_body(D, out):
    from fg.vision.aesthetics import TasteHead
    E = D["E"]; y = D["lab"][:, 0]
    o, b = tc.sibling_factor(E, D)
    h = TasteHead.load("data/embeddings/taste_head.surrey.npz")
    Xc = E - h.mean
    Pb = Xc - (Xc @ h.body_basis) @ h.body_basis.T if h.body_basis.shape[1] else Xc
    res = {"chance": round(float(np.max(np.bincount(np.unique(y, return_inverse=True)[1])) / len(y)), 3),
           "body basis dims": int(h.body_basis.shape[1])}
    for name, F in (("full embedding", E), ("body code", b), ("body-blind projection (deployed head)", Pb)):
        for k in (32, 256):
            for lam in (1.0, 10.0, 100.0):
                res[f"{name}, PCA-{k}, ridge {lam:g}"] = decode(D, F, y, k, lam)
    out["body"] = res
    for k, v in res.items():
        print(f"  {k:55s} {v}")


# ------------------------------------------------------------------ band
def sec_band(D, out):
    A, B, Y = D["A"], D["B"], D["Y"]
    U = D["E"] / np.linalg.norm(D["E"], axis=1, keepdims=True)
    cos = np.einsum("ij,ij->i", U[A], U[B])
    q = np.percentile(cos, [5, 25, 50, 75, 95])
    band = (cos > 0.55) & (cos < 0.85)
    res = dict(cos_percentiles_5_25_50_75_95=[round(float(x), 3) for x in q], share_in_band=round(float(band.mean()), 3))
    r = defaultdict(list)
    terc = np.percentile(cos, [33.3, 66.7])
    for s in SEEDS:
        te = tc.split_mask(D, s)
        Z = tc.design([(D["E"], 256)], te)
        trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
        w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], 1e-2)
        r["all test pairs"].append(tc.pair_acc(Z, w, A, B, Y, tem))
        r["in 0.55-0.85 band"].append(tc.pair_acc(Z, w, A, B, Y, tem & band))
        r["outside band"].append(tc.pair_acc(Z, w, A, B, Y, tem & ~band))
        for j, (lo, hi) in enumerate(((-1, terc[0]), (terc[0], terc[1]), (terc[1], 2))):
            r[f"cosine tercile {j + 1}"].append(tc.pair_acc(Z, w, A, B, Y, tem & (cos > lo) & (cos <= hi)))
    res["frozen head accuracy"] = {k: [round(float(np.nanmean(v)), 3), round(float(np.nanstd(v)), 3)] for k, v in r.items()}
    out["band"] = res
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ pilot
def boot(hits, keys, B=2000, seed=0):
    hits = np.asarray(hits, float); uk, inv = np.unique(keys, return_inverse=True)
    s = np.bincount(inv, hits, len(uk)); n = np.bincount(inv, None, len(uk))
    rng = np.random.default_rng(seed)
    bs = [s[ix].sum() / n[ix].sum() for ix in (rng.integers(0, len(uk), len(uk)) for _ in range(B))]
    return round(float(hits.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), int(len(hits))


def sec_pilot(D, out):
    import runway_eval as re_
    P, V = re_.load()
    E = np.load(re_.EMB, allow_pickle=True)["embeddings"].astype(np.float64)
    mu = E.mean(0); Vt = np.linalg.svd(E - mu, full_matrices=False)[2][:32]
    Z = (E - mu) @ Vt.T; Z /= Z.std(0)
    vs = V["andrii"]
    ids = [i for i in vs if vs[i] in ("left", "right") and not P[i]["repeat_of"]]
    gen = np.array([P[i]["occasion"] is None for i in ids])
    a = np.array([P[i]["left_idx"] for i in ids]); b = np.array([P[i]["right_idx"] for i in ids])
    y = np.array([1.0 if vs[i] == "left" else 0.0 for i in ids])
    show = np.array([P[i]["show"] for i in ids]); house = np.array([s.split(" — ")[0] for s in show])
    X = Z[a] - Z[b]
    res = dict(n_decisive_general=int(gen.sum()), n_decisive_occasion=int((~gen).sum()),
               n_votes=len(vs), ties=int(sum(v == "tie" for v in vs.values())), n_shows=int(len(set(show[gen]))),
               n_houses=int(len(set(house[gen]))))

    def cv(group, seed, folds=5):
        g = np.unique(group); rng = np.random.default_rng(seed)
        f = dict(zip(g, rng.permutation(len(g)) % folds)); fold = np.array([f[x] for x in group])
        hits = np.full(len(y), np.nan)
        for k in range(folds):
            tr, te = (fold != k) & gen, (fold == k) & gen
            if tr.sum() < 20 or not te.any():
                continue
            w = re_.newton_logistic(X[tr], y[tr], 3e-1)
            hits[te] = ((X[te] @ w > 0) == (y[te] > 0.5))
        return hits

    for name, grp in (("show", show), ("house", house)):
        accs = []; first = None
        for s in range(10):
            h = cv(grp, s); m = ~np.isnan(h); accs.append(float(h[m].mean()))
            if first is None:
                first = boot(h[m], np.array(ids)[m])
        res[f"personal head, folds over {name}s"] = dict(mean_over_10_fold_seeds=round(float(np.mean(accs)), 3),
                                                        sd=round(float(np.std(accs)), 3), seed0_with_ci=first)
    # leave-one-house-out (strictest)
    h = np.full(len(y), np.nan)
    for hh in np.unique(house[gen]):
        tr, te = gen & (house != hh), gen & (house == hh)
        w = re_.newton_logistic(X[tr], y[tr], 3e-1); h[te] = ((X[te] @ w > 0) == (y[te] > 0.5))
    m = ~np.isnan(h)
    res["personal head, leave-one-house-out"] = boot(h[m], np.array(ids)[m])
    R = json.load(open("experiments/out/runway_eval_results.json"))
    occ_fit = R["predictors"]["andrii"]["occasion_text_fit"]["occasion"]
    n_occ = int((~gen).sum())
    res["occasion text fit, Wilson CI (votes treated as independent)"] = wilson(round(occ_fit * n_occ), n_occ)
    oe = R["occasion_effect"]["andrii"]
    res["choice changes with occasion, Wilson CI"] = wilson(round(oe["changes_with_occasion"] * oe["n_pairs"]), oe["n_pairs"])
    res["claude swap consistency (36 swapped repeats each)"] = {r: R["raters"][r]["self_consistency"] for r in R["raters"]}
    res["share 'left' by rater"] = {r: R["raters"][r]["left"] for r in R["raters"]}
    out["pilot"] = res
    print(json.dumps(res, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------ team
def sec_team(D, out):
    import team_eval as te_
    from fg.vision.aesthetics import TasteHead
    P, votes = te_.load_votes()
    emb = te_.Emb()
    heads = {"Surrey head": TasteHead.load("data/embeddings/taste_head.surrey.npz"),
             "joint head": TasteHead.load("data/embeddings/taste_head.npz")}
    H = [v for v in votes if v["human"] and v["domain"] == "team" and v["choice"] in te_.LR]
    keys = [te_.skey(v["key"]) for v in H]
    y = np.array([v["choice"] == "left" for v in H])
    XL = np.array([emb(P[v["id"]], "left") for v in H]); XR = np.array([emb(P[v["id"]], "right") for v in H])
    cos = np.einsum("ij,ij->i", XL, XR)
    R = json.load(open("experiments/out/team_eval_results.json"))
    ceil_rest = R["ceiling_rater_vs_majority"]["rate"]; ceil_pair = R["agreement"]["team humans, all"]["rate"]
    q = (0.645 - 0.5) / (0.676 - 0.5)
    res = dict(n_votes=len(H), n_pairs=len(set(keys)),
               in_domain_share_of_ceiling_margin=round(q, 3),
               expected_if_transfer_proportional={"vs person-vs-rest ceiling": round(0.5 + q * (ceil_rest - 0.5), 3),
                                                  "vs person-vs-person agreement": round(0.5 + q * (ceil_pair - 0.5), 3)},
               cos_percentiles_5_50_95=[round(float(x), 3) for x in np.percentile(cos, [5, 50, 95])])
    from math import erf, sqrt
    for n, h in heads.items():
        d = te_.utilities(h, XL) - te_.utilities(h, XR)
        hit = (d > 0) == y
        m, lo, hi, _ = te_.cluster_ci(hit, [v["key"] for v in H])
        se = (hi - lo) / 3.92
        z = (m - 0.5) / se
        row = dict(acc=round(m, 3), ci=[round(lo, 3), round(hi, 3)], se=round(se, 3),
                   min_detectable_acc_80pct_power=round(0.5 + 2.8 * se, 3),
                   two_sided_p_vs_chance=round(2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2)))), 3))
        for name, e in res["expected_if_transfer_proportional"].items():
            row[f"rejects proportional transfer ({name})"] = bool(hi < e)
        # AUROC-style: correlation of utility gap with the vote (sign-inversion check)
        row["point-biserial r (utility gap vs vote)"] = round(float(np.corrcoef(d, y.astype(float))[0, 1]), 3)
        terc = np.percentile(cos, [33.3, 66.7])
        for j, (lo_, hi_) in enumerate(((-1, terc[0]), (terc[0], terc[1]), (terc[1], 2))):
            mm = (cos > lo_) & (cos <= hi_)
            row[f"cosine tercile {j + 1}"] = round(float(hit[mm].mean()), 3)
        res[n] = row
    # Claude vs people on the same pairs where >= 2 people voted decisively
    by = defaultdict(dict)
    for v in votes:
        if v["domain"] == "team" and v["choice"] in te_.LR:
            by[v["key"]][v["rater"]] = v["winner"]
    hh, ch = [], []
    for k, d in by.items():
        hum = [r for r in d if r.startswith("tg-")]
        if len(hum) < 2:
            continue
        for i in range(len(hum)):
            for j in range(i + 1, len(hum)):
                hh.append((d[hum[i]] == d[hum[j]], te_.skey(k)))
        for c in [r for r in d if r.startswith("claude")]:
            for r in hum:
                ch.append((d[c] == d[r], te_.skey(k)))
    res["same pairs (>=2 people and Claude voted)"] = dict(
        person_vs_person=boot([x for x, _ in hh], [k for _, k in hh]) if hh else None,
        claude_vs_person=boot([x for x, _ in ch], [k for _, k in ch]) if ch else None)
    out["team"] = res
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    global SEEDS
    SEEDS = range(a.seeds)
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = {}
    D = tc.load_surrey()
    secs = dict(field=sec_field, stats=sec_stats, nonlinear=sec_nonlinear, body=sec_body, band=sec_band,
                pilot=sec_pilot, team=sec_team)
    for k in a.only or secs:
        print(f"\n== {k}", flush=True)
        secs[k](D, out)
        json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
