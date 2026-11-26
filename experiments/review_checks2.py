"""
Second round of review checks (26 Nov 2026, evening). Numpy only.

    python experiments/review_checks2.py [--only ceiling prior strat equiv]

  ceiling  head vs nine-predict-the-tenth on the SAME ten-annotator test pairs; also for a person the head never saw
  prior    runway pilot: how many own votes does a new rater need, and is the Surrey consensus (or an LLM rater)
           a useful prior? leave-one-house-out learning curves with prior means: zero / Surrey head / joint head /
           Claude's head / random direction of equal norm
  strat    team panel by source: accuracy, human agreement, and a bootstrap test of proportional transfer that
           propagates the uncertainty of the human reference
  equiv    Claude vs people on the same pairs: TOST equivalence with a +-0.05 margin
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

OUT = "experiments/out/review_checks2_results.json"


def q(x, p):
    return round(float(np.percentile(x, p)), 3)


# ------------------------------------------------------------------ ceiling on the same pairs
def sec_ceiling(out):
    D = tc.load_surrey()
    a0, b0, V = tc.tenfold_pairs(D)                      # 1400 pairs x 10 votes
    A, B, Y = D["A"], D["B"], D["Y"]
    ids = list(D["ann"])
    r = defaultdict(list)
    for s in range(10):
        te = tc.split_mask(D, s)
        Z = tc.design([(D["E"], 256)], te)
        m = te[a0] & te[b0]
        Vm = V[:, m]
        loo = np.mean([(Vm[i] == (np.delete(Vm, i, 0).mean(0) > 0.5)).mean() for i in range(10)])
        r["nine predict the tenth (same pairs)"].append(loo)
        trm = (~te[A]) & (~te[B])
        w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], 1e-2)
        pred = ((Z[a0[m]] - Z[b0[m]]) @ w) > 0
        r["frozen head, trained on all ten (same pairs)"].append(float(np.mean([(Vm[i] == pred).mean() for i in range(10)])))
        accs = []
        for i, a in enumerate(ids):
            Xs, ys = [], []
            for b in ids:
                if b == a:
                    continue
                Ab, Bb, yb = D["ann"][b]
                t = (~te[Ab]) & (~te[Bb]); Xs.append(Z[Ab[t]] - Z[Bb[t]]); ys.append(yb[t])
            w9 = fit(np.vstack(Xs), np.concatenate(ys), 1e-2)
            accs.append(((((Z[a0[m]] - Z[b0[m]]) @ w9) > 0) == Vm[i]).mean())
        r["frozen head, trained without the person (same pairs)"].append(float(np.mean(accs)))
        r["n test pairs"].append(int(m.sum()))
    ref = np.array(r["nine predict the tenth (same pairs)"])
    res = {}
    for k, v in r.items():
        v = np.array(v, float)
        res[k] = dict(mean=round(float(v.mean()), 3), sd=round(float(v.std()), 3))
        if k.startswith("frozen"):
            d = v - ref
            se = np.sqrt((1 / 10 + 0.25) * d.var(ddof=1))
            res[k]["gap_to_ceiling"] = round(float(d.mean()), 3)
            res[k]["gap_corrected_95"] = [round(float(d.mean() - 1.96 * se), 3), round(float(d.mean() + 1.96 * se), 3)]
    out["ceiling"] = res
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ prior / learning curve on the pilot
def logistic_prior(X, y, m, lam, iters=40):
    """argmin mean logistic loss + lam/2 ||w - m||^2 (Newton)."""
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


def sec_prior(out):
    import runway_eval as re_
    from fg.vision.aesthetics import TasteHead
    import team_eval as te_
    P, V = re_.load()
    E = np.load(re_.EMB, allow_pickle=True)["embeddings"].astype(np.float64)
    U = E / np.linalg.norm(E, axis=1, keepdims=True)
    mu = E.mean(0); Vt = np.linalg.svd(E - mu, full_matrices=False)[2][:32]
    Z = (E - mu) @ Vt.T; Z /= Z.std(0)
    us = {n: te_.utilities(TasteHead.load(f"data/embeddings/{f}"), U)
          for n, f in (("Surrey head", "taste_head.surrey.npz"), ("joint head", "taste_head.npz"))}
    # each head expressed in the 32-d look space by least squares over all runway looks (no votes used)
    wZ = {n: np.linalg.lstsq(np.c_[Z, np.ones(len(Z))], u, rcond=None)[0][:32] for n, u in us.items()}

    def votes(r):
        vs = V[r]
        ids = [i for i in vs if vs[i] in ("left", "right") and not P[i]["repeat_of"] and P[i]["occasion"] is None]
        a = np.array([P[i]["left_idx"] for i in ids]); b = np.array([P[i]["right_idx"] for i in ids])
        y = np.array([1.0 if vs[i] == "left" else 0.0 for i in ids])
        house = np.array([P[i]["show"].split(" — ")[0] for i in ids])
        return ids, Z[a] - Z[b], y, house, a, b

    ids, X, y, house, a, b = votes("andrii")
    cl = {}
    for r in ("claude-a", "claude-b", "claude-c"):
        cl[r] = votes(r)
    res = dict(n=len(y), always_left=round(float(y.mean()), 3))
    for n, u in us.items():
        d = u[a] - u[b]; res[f"{n}, same 123 pairs"] = round(float(((d > 0) == (y > 0.5)).mean()), 3)
    ks = (5, 10, 20, 40, 80, 10**6)
    rng = np.random.default_rng(0)
    curves = defaultdict(lambda: defaultdict(list))
    lam = 0.3
    for h in np.unique(house):
        tr, te_m = house != h, house == h
        Xtr, ytr = X[tr], y[tr]
        w_full = fit(Xtr, ytr, lam)
        scale = np.linalg.norm(w_full)
        # Claude's head: all three instances' votes on training houses only
        Xc = np.vstack([c[1][c[3] != h] for c in cl.values()]); yc = np.concatenate([c[2][c[3] != h] for c in cl.values()])
        priors = {"no prior (own votes only)": np.zeros(32),
                  "Surrey head as prior": wZ["Surrey head"] / np.linalg.norm(wZ["Surrey head"]) * scale,
                  "joint head as prior": wZ["joint head"] / np.linalg.norm(wZ["joint head"]) * scale,
                  "Claude's head as prior": (lambda w: w / np.linalg.norm(w) * scale)(fit(Xc, yc, lam)),
                  "random direction as prior": None}
        for k in (0,) + ks:
            for rep in range(1 if k in (0, 10**6) else 30):
                sel = np.arange(tr.sum()) if k >= tr.sum() else rng.choice(tr.sum(), k, replace=False)
                for name, m in priors.items():
                    if m is None:
                        v = rng.normal(size=32); m = v / np.linalg.norm(v) * scale
                    if k == 0:
                        if name.startswith("no prior"):
                            continue
                        w = m
                    else:
                        w = logistic_prior(Xtr[sel], ytr[sel], m, lam)
                    hits = ((X[te_m] @ w > 0) == (y[te_m] > 0.5))
                    curves[name][k if k < 10**6 else "all"].extend(hits.tolist())
    res["leave-one-house-out accuracy by own votes k"] = {
        name: {str(k): round(float(np.mean(v)), 3) for k, v in d.items()} for name, d in curves.items()}
    out["prior"] = res
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ team, stratified by source
def sec_strat(out):
    import team_eval as te_
    from fg.vision.aesthetics import TasteHead
    P, votes = te_.load_votes()
    emb = te_.Emb()
    heads = {"Surrey head": TasteHead.load("data/embeddings/taste_head.surrey.npz"),
             "joint head": TasteHead.load("data/embeddings/taste_head.npz")}
    team = [v for v in votes if v["domain"] == "team" and v["choice"] in te_.LR]
    hum = [v for v in team if v["human"]]
    k_of = lambda v: te_.skey(v["key"])  # noqa: E731
    pairs = defaultdict(dict)
    for v in hum:
        pairs[k_of(v)][v["rater"]] = v["winner"]
    util = {}
    for v in hum:
        if v["id"] not in util:
            xl, xr = emb(P[v["id"]], "left"), emb(P[v["id"]], "right")
            util[v["id"]] = {n: float(te_.utilities(h, xl[None])[0] - te_.utilities(h, xr[None])[0]) for n, h in heads.items()}
    qd = (0.645 - 0.5) / (0.676 - 0.5)
    res = {}
    rng = np.random.default_rng(0)
    for src in ("all", "fashionpedia", "vogue", "fashion144k", "richwear"):
        H = [v for v in hum if src == "all" or v["source"] == src]
        keys = sorted({k_of(v) for v in H})
        by = defaultdict(list)
        for v in H:
            by[k_of(v)].append(v)
        row = dict(n_votes=len(H), n_pairs=len(keys))

        def stats(ks):
            out_ = {}
            for n in heads:
                hits = [(util[v["id"]][n] > 0) == (v["choice"] == "left") for k in ks for v in by[k]]
                out_[n] = np.mean(hits) if hits else np.nan
            agree = []
            for k in ks:
                d = pairs[k]; rs = [r for r in d if r in {v["rater"] for v in by[k]}]
                agree += [d[rs[i]] == d[rs[j]] for i in range(len(rs)) for j in range(i + 1, len(rs))]
            out_["agree"] = np.mean(agree) if agree else np.nan
            out_["n_agree"] = len(agree)
            return out_
        s0 = stats(keys)
        boots = [stats(list(rng.choice(keys, len(keys)))) for _ in range(1000)]
        row["person-person agreement"] = [round(float(s0["agree"]), 3), q([b["agree"] for b in boots], 2.5), q([b["agree"] for b in boots], 97.5), s0["n_agree"]]
        for n in heads:
            acc = [b[n] for b in boots]
            gap = [b[n] - (0.5 + qd * (b["agree"] - 0.5)) for b in boots if not np.isnan(b["agree"])]
            row[n] = dict(acc=[round(float(s0[n]), 3), q(acc, 2.5), q(acc, 97.5)],
                          predicted_if_proportional=round(float(0.5 + qd * (s0["agree"] - 0.5)), 3),
                          acc_minus_predicted_95=[q(gap, 2.5), q(gap, 97.5)] if gap else None)
        res[src] = row
    out["strat"] = res
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ equivalence for Claude
def sec_equiv(out):
    import team_eval as te_
    P, votes = te_.load_votes()
    by = defaultdict(dict)
    for v in votes:
        if v["domain"] == "team" and v["choice"] in te_.LR:
            by[te_.skey(v["key"])][v["rater"]] = v["winner"]
    keys = [k for k, d in by.items() if sum(r.startswith("tg-") for r in d) >= 2 and any(r.startswith("claude") for r in d)]

    def stat(ks):
        hh, ch = [], []
        for k in ks:
            d = by[k]; h = [r for r in d if r.startswith("tg-")]
            hh += [d[h[i]] == d[h[j]] for i in range(len(h)) for j in range(i + 1, len(h))]
            ch += [d[c] == d[r] for c in d if c.startswith("claude") for r in h]
        return np.mean(ch) - np.mean(hh), np.mean(ch), np.mean(hh)
    d0, c0, h0 = stat(keys)
    rng = np.random.default_rng(0)
    bs = np.array([stat(list(rng.choice(keys, len(keys))))[0] for _ in range(2000)])
    lo90, hi90 = np.percentile(bs, [5, 95])
    res = dict(n_pairs=len(keys), claude_person=round(float(c0), 3), person_person=round(float(h0), 3),
               diff=round(float(d0), 3), diff_90ci=[round(float(lo90), 3), round(float(hi90), 3)],
               equivalent_within_0_05=bool(lo90 > -0.05 and hi90 < 0.05),
               equivalent_within_0_10=bool(lo90 > -0.10 and hi90 < 0.10),
               note="human decisive votes only; Claude never answers 'can't choose'")
    # share of pairs where at least one person tied/both-bad: selection the reviewer pointed at
    tie_keys = {te_.skey(v["key"]) for v in votes if v["domain"] == "team" and v["human"] and v["choice"] not in te_.LR}
    res["share of compared pairs where some person did not decide"] = round(float(np.mean([k in tie_keys for k in keys])), 3)
    out["equiv"] = res
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ team: each rater's own head vs transferred heads
def sec_teamown(out):
    import team_eval as te_
    from fg.vision.aesthetics import TasteHead
    P, votes = te_.load_votes()
    emb = te_.Emb()
    hum = [v for v in votes if v["domain"] == "team" and v["human"] and v["choice"] in te_.LR]
    ids = sorted({v["id"] for v in hum})
    XL = np.array([emb(P[i], "left") for i in ids]); XR = np.array([emb(P[i], "right") for i in ids])
    row = {i: k for k, i in enumerate(ids)}
    allx = np.vstack([XL, XR]); mu = allx.mean(0)
    Vt = np.linalg.svd(allx - mu, full_matrices=False)[2][:32]
    zl, zr = (XL - mu) @ Vt.T, (XR - mu) @ Vt.T; sd = np.vstack([zl, zr]).std(0); zl /= sd; zr /= sd
    heads = {n: TasteHead.load(f"data/embeddings/{f}") for n, f in (("Surrey head", "taste_head.surrey.npz"), ("joint head", "taste_head.npz"))}
    du = {n: te_.utilities(h, XL) - te_.utilities(h, XR) for n, h in heads.items()}
    wZ = {n: np.linalg.lstsq(np.c_[np.vstack([zl, zr]), np.ones(2 * len(ids))],
                             np.concatenate([te_.utilities(h, XL), te_.utilities(h, XR)]), rcond=None)[0][:32] for n, h in heads.items()}
    raters = sorted({v["rater"] for v in hum})
    res = dict(votes_per_rater={r: sum(v["rater"] == r for v in hum) for r in raters})
    hits = defaultdict(list); lam = 0.3
    rng = np.random.default_rng(0)
    for r in raters:
        R = [v for v in hum if v["rater"] == r]
        X = np.array([zl[row[v["id"]]] - zr[row[v["id"]]] for v in R]); y = np.array([v["choice"] == "left" for v in R], float)
        fold = rng.permutation(len(R)) % 5
        for f in range(5):
            tr, te = fold != f, fold == f
            w0 = fit(X[tr], y[tr], lam); scale = np.linalg.norm(w0)
            preds = {"own head (4/5 of own votes)": w0,
                     "own head, Surrey prior": logistic_prior(X[tr], y[tr], wZ["Surrey head"] / np.linalg.norm(wZ["Surrey head"]) * scale, lam),
                     "own head, joint prior": logistic_prior(X[tr], y[tr], wZ["joint head"] / np.linalg.norm(wZ["joint head"]) * scale, lam)}
            for n, w in preds.items():
                hits[n] += list(((X[te] @ w) > 0) == (y[te] > 0.5))
            # pooled head from the OTHER raters only (a new person, other people's votes)
            O = [v for v in hum if v["rater"] != r]
            Xo = np.array([zl[row[v["id"]]] - zr[row[v["id"]]] for v in O]); yo = np.array([v["choice"] == "left" for v in O], float)
            hits["other team members' pooled head"] += list(((X[te] @ fit(Xo, yo, lam)) > 0) == (y[te] > 0.5))
            for n in heads:
                hits[n] += list((np.array([du[n][row[v["id"]]] for v, t in zip(R, te) if t]) > 0) == (y[te] > 0.5))
            hits["always left"] += list(y[te] > 0.5)
    res["accuracy (5-fold within rater, pooled over raters)"] = {n: [round(float(np.mean(h)), 3), len(h)] for n, h in hits.items()}
    out["teamown"] = res
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = {}
    secs = dict(ceiling=sec_ceiling, prior=sec_prior, strat=sec_strat, equiv=sec_equiv, teamown=sec_teamown)
    for k in a.only or secs:
        print(f"\n== {k}", flush=True)
        secs[k](out)
        json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
