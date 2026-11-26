"""
What the team's votes say, and a taste head tuned on every pairwise human vote we have.

Sources of pairwise human votes:
  * team  — Telegram bot (experiments/out/vote_bot.sqlite) on people_pairs.jsonl: runway (Vogue top-15),
            RichWear, Fashionpedia, Fashion144k; left / right / tie / both_bad, sometimes under an occasion;
  * pilot — the within-show runway pilot (runway_pairs.jsonl + runway_votes.jsonl, rater "andrii");
  * model raters (claude-*) are reported for comparison and never used for training.

Report:
  1. vote quality — per rater: n, tie / both_bad rate, left share, self-consistency on swapped repeats;
     agreement between raters on the same pair (by source);
  2. zero-shot predictors of team choices — Surrey head, shipped joint head (Surrey + Chictopia),
     a pointwise street ridge (Chictopia score beyond fans), the Chictopia crowd score itself
     (Fashion144k pairs), Claude raters; accuracy with 95% cluster-bootstrap CIs (cluster = pair);
  3. a head tuned on human votes — prior = shipped head (its utility as one feature with a free scale),
     plus a low-rank correction on the embedding, shrunk to zero; config picked by inner CV inside each
     outer fold; grouped 10-fold CV over pairs; paired bootstrap against the shipped head;
  4. "both are bad" and "can't choose" — do low utility / small utility gaps predict them;
  5. decisive factors, people vs Claude.

    python experiments/team_eval.py           # numpy, ~1–2 min
    python experiments/team_eval.py --ship    # also replace data/embeddings/taste_head.npz with the tuned head,
                                              # only if its CI against the shipped head excludes zero
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg.config import settings  # noqa: E402
from fg.vision.aesthetics import TasteHead  # noqa: E402
from street_taste_head import load_street  # noqa: E402

PAIRS = "experiments/out/people_pairs.jsonl"
DB = "experiments/out/vote_bot.sqlite"
OUT = "experiments/out/team_eval_results.json"
LR = ("left", "right")
EMB = "data/embeddings/"


# ------------------------------------------------------------------ data
def _unit(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Emb:
    """Pair image -> FashionSigLIP embedding, for every pair source."""

    def __init__(self):
        z = np.load(EMB + "fashion144k_fashionsiglip.npz")
        self.f144 = {str(n): k for k, n in enumerate(z["names"])}
        self.F144 = z["embeddings"]
        z = np.load(EMB + "fashionpedia_fashionsiglip.npz")
        self.fp = {int(i): k for k, i in enumerate(z["ids"])}
        self.FP = z["embeddings"]
        self.VG = np.load(EMB + "vogue_top15_fashionsiglip.npz", allow_pickle=True)["embeddings"]
        self.RW = np.load(EMB + "richwear_fashionsiglip.npz")["embeddings"]
        self.RP = np.load(EMB + "runway_fashionsiglip.npz", allow_pickle=True)["embeddings"]

    def __call__(self, p, side):
        s, i = p["source"], p[side + "_idx"]
        if s == "fashion144k":
            return _unit(self.F144[self.f144[p[side].split("/")[-1]]])
        if s == "fashionpedia":
            return _unit(self.FP[self.fp[int(i)]])
        return _unit({"vogue": self.VG, "richwear": self.RW, "runway_pilot": self.RP}[s][int(i)])


def load_votes():
    P = {p["id"]: p for p in map(json.loads, open(PAIRS))}
    votes = []
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    for r, i, ch, ms in db.execute("SELECT rater, id, choice, ms FROM votes"):
        if i in P:
            votes.append(dict(rater=f"tg-{r[:6]}", id=i, choice=ch, ms=ms, human=True, domain="team"))
    if os.path.exists("experiments/out/people_votes_claude.jsonl"):
        for v in map(json.loads, open("experiments/out/people_votes_claude.jsonl")):
            votes.append(dict(rater=v["rater"], id=v["id"], choice=v["choice"], ms=None, human=False, domain="team"))
    for p in map(json.loads, open("experiments/out/runway_pairs.jsonl")):
        P["rp:" + p["id"]] = dict(p, id="rp:" + p["id"], source="runway_pilot",
                                  repeat_of=("rp:" + p["repeat_of"]) if p.get("repeat_of") else None)
    for f in ("experiments/out/runway_votes.jsonl", "experiments/out/runway_votes_claude.jsonl"):
        if os.path.exists(f):
            for v in map(json.loads, open(f)):
                votes.append(dict(rater=v["rater"], id="rp:" + v["id"], choice=v["choice"], ms=v.get("ms"),
                                  human=not v["rater"].startswith("claude"), domain="pilot"))
    for v in votes:
        p = P[v["id"]]
        v["key"] = (frozenset((p["left"], p["right"])), p.get("occasion"))
        v["source"] = p["source"]
        v["winner"] = p[v["choice"]] if v["choice"] in LR else None
    return P, votes


# ------------------------------------------------------------------ helpers
def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    r = np.argsort(np.argsort(s)) + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def skey(k):
    """Stable string for a pair key (Python's hash of strings changes between runs)."""
    return "|".join(sorted(k[0])) + "#" + str(k[1])


def cluster_ci(correct, keys, B=2000, seed=0):
    """Mean of `correct` with a 95% bootstrap CI over clusters (pairs)."""
    correct = np.asarray(correct, float)
    uk, inv = np.unique([skey(k) for k in keys], return_inverse=True)
    s = np.bincount(inv, correct, len(uk)); n = np.bincount(inv, None, len(uk))
    rng = np.random.default_rng(seed)
    bs = [s[ix].sum() / n[ix].sum() for ix in (rng.integers(0, len(uk), len(uk)) for _ in range(B))]
    return float(correct.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(uk))


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}] ({t[3]} pairs)"


def utilities(head, X):
    Xc = X - head.mean
    if head.body_basis.shape[1]:
        Xc = Xc - (Xc @ head.body_basis) @ head.body_basis.T
    return Xc @ head.w


def street_ridge():
    """Pointwise ridge on PCA-256: Chictopia score beyond popularity (residual)."""
    S = load_street()
    E, tr = S["E"], S["tr"]
    mu = E[tr].mean(0)
    V = np.linalg.svd(E[tr][::2] - mu, full_matrices=False)[2][:256].T
    Z = (E - mu) @ V; m, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-8
    A = (Z[tr] - m) / sd
    w = np.linalg.solve(A.T @ A + 100 * np.eye(A.shape[1]), A.T @ (S["r"][tr] - S["r"][tr].mean()))
    return (lambda X: (((X - mu) @ V - m) / sd) @ w), S


def logistic(X, y, pen, iters=40):
    """L2-penalised logistic regression without intercept; pen = per-coefficient penalty."""
    n, d = X.shape
    w = np.zeros(d)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) / n + pen * w
        H = (X.T * (p * (1 - p) + 1e-9)) @ X / n + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ship", action="store_true")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--cv-repeats", type=int, default=3, help="outer CV repeated over fold seeds")
    a = ap.parse_args()
    P, votes = load_votes()
    res = {}

    # ---------------------------------------------------------- 1. vote quality
    print("== 1. vote quality")
    by = defaultdict(dict)
    for v in votes:
        by[v["rater"]][v["id"]] = v
    q = {}
    for r, vs in sorted(by.items()):
        ch = [v["choice"] for v in vs.values()]
        lr = [c for c in ch if c in LR]
        cons = [vs[i]["choice"] != vs[P[i]["repeat_of"]]["choice"] for i in vs
                if P[i].get("repeat_of") in vs and vs[i]["choice"] in LR and vs[P[i]["repeat_of"]]["choice"] in LR]
        ms = [v["ms"] for v in vs.values() if v["ms"]]
        q[r] = dict(n=len(ch), tie=round(ch.count("tie") / len(ch), 3), both_bad=round(ch.count("both_bad") / len(ch), 3),
                    left=round(lr.count("left") / max(len(lr), 1), 3), self_consistency=round(float(np.mean(cons)), 3) if cons else None,
                    n_repeats=len(cons), median_s=round(float(np.median(ms)) / 1000, 1) if ms else None)
        print(f"  {r:16s} {q[r]}")
    res["raters"] = q

    def agreement(filt):
        """Same winner on the same pair (and occasion) — over all pairs of raters passing filt."""
        k2 = defaultdict(dict)
        for v in votes:
            if filt(v) and v["choice"] in LR and not P[v["id"]].get("repeat_of"):
                k2[v["key"]][v["rater"]] = v["winner"]
        same = tot = 0
        for d in k2.values():
            w = list(d.values())
            for x in range(len(w)):
                for y in range(x + 1, len(w)):
                    same += w[x] == w[y]; tot += 1
        return (round(same / tot, 3) if tot else None), tot

    hum = lambda v: v["human"]  # noqa: E731
    ag = {"team humans, all": agreement(lambda v: hum(v) and v["domain"] == "team")}
    for s in ("vogue", "richwear", "fashionpedia", "fashion144k"):
        ag[f"team humans, {s}"] = agreement(lambda v, s=s: hum(v) and v["domain"] == "team" and v["source"] == s)
    cw = {v["key"]: v["winner"] for v in votes if v["rater"] == "claude-a" and v["choice"] in LR}
    cm = [cw[v["key"]] == v["winner"] for v in votes if hum(v) and v["domain"] == "team" and v["choice"] in LR
          and v["key"] in cw and not P[v["id"]].get("repeat_of")]
    ag["claude-a vs each team human"] = (round(float(np.mean(cm)), 3) if cm else None, len(cm))
    noisy = [r for r, d in q.items() if r.startswith("tg-") and d["self_consistency"] is not None
             and d["n_repeats"] >= 5 and d["self_consistency"] < 0.65]
    ag["team humans, without self-inconsistent raters"] = agreement(lambda v: hum(v) and v["domain"] == "team"
                                                                     and v["rater"] not in noisy)
    for k, (x, n) in ag.items():
        print(f"  agreement {k:28s} {x} over {n} rater pairs")
    print("  self-inconsistent raters (<0.65 on >=5 repeats):", noisy)
    # ceiling proxy: a rater against the majority of the other raters on the same pair
    k2 = defaultdict(dict)
    for v in votes:
        if hum(v) and v["domain"] == "team" and v["choice"] in LR and not P[v["id"]].get("repeat_of"):
            k2[v["key"]][v["rater"]] = v["winner"]
    hit = []
    for d in k2.values():
        for r, w in d.items():
            o = Counter(x for rr, x in d.items() if rr != r).most_common()
            if sum(c for _, c in o) >= 2 and (len(o) == 1 or o[0][1] > o[1][1]):
                hit.append(w == o[0][0])
    ag_maj = (round(float(np.mean(hit)), 3), len(hit)) if hit else (None, 0)
    print(f"  ceiling proxy — a rater vs the majority of the others: {ag_maj[0]} over {ag_maj[1]} votes")
    res["noisy_raters"] = noisy
    res["ceiling_rater_vs_majority"] = dict(rate=ag_maj[0], n=ag_maj[1])
    res["agreement"] = {k: dict(rate=x, n=n) for k, (x, n) in ag.items()}
    srcc = Counter((v["source"], v["choice"]) for v in votes if hum(v) and v["domain"] == "team")
    res["choices_by_source"] = {s: {c: srcc[(s, c)] for c in ("left", "right", "tie", "both_bad")}
                                for s in ("vogue", "richwear", "fashionpedia", "fashion144k")}
    print("  choices by source:", res["choices_by_source"])

    # ---------------------------------------------------------- embeddings + utilities
    emb = Emb()
    heads = {"Surrey head": TasteHead.load(EMB + "taste_head.surrey.npz"),
             "shipped joint head": TasteHead.load(EMB + "taste_head.npz")}
    ridge, S = street_ridge()
    used = sorted({(p["id"], s) for v in votes for p in [P[v["id"]]] for s in ("left", "right")})
    X = {}
    for pid, s in used:
        X[(pid, s)] = emb(P[pid], s)
    pids = sorted({pid for pid, _ in used})
    XL = np.array([X[(i, "left")] for i in pids]); XR = np.array([X[(i, "right")] for i in pids])
    row = {i: k for k, i in enumerate(pids)}
    U = {n: (utilities(h, XL), utilities(h, XR)) for n, h in heads.items()}
    U["street ridge (Chictopia, beyond fans)"] = (ridge(XL), ridge(XR))

    # ---------------------------------------------------------- 2. zero-shot predictors
    print("\n== 2. zero-shot predictors of human choices (left/right votes)")
    H = [v for v in votes if hum(v) and v["choice"] in LR]
    res["predictors"] = {}
    for dom in ("team", "pilot"):
        D = [v for v in H if v["domain"] == dom]
        y = np.array([v["choice"] == "left" for v in D]); keys = [v["key"] for v in D]
        out = {}
        for n, (ul, ur) in U.items():
            d = np.array([ul[row[v["id"]]] - ur[row[v["id"]]] for v in D])
            out[n] = {"all": cluster_ci((d > 0) == y, keys)}
            for s in sorted({v["source"] for v in D}):
                m = np.array([v["source"] == s for v in D])
                if m.sum() >= 15:
                    out[n][s] = cluster_ci(((d > 0) == y)[m], [k for k, mm in zip(keys, m) if mm])
        if dom == "team":
            fan = [(v, P[v["id"]]["crowd"]) for v in D if P[v["id"]].get("crowd")]
            yy = np.array([v["choice"] == "left" for v, _ in fan]); kk = [v["key"] for v, _ in fan]
            d = np.array([c["left_relvotes"] - c["right_relvotes"] for _, c in fan])
            m = d != 0
            out["Chictopia crowd score (Fashion144k pairs)"] = {"fashion144k": cluster_ci(((d > 0) == yy)[m], [k for k, mm in zip(kk, m) if mm])}
        # model raters as predictors
        for cr in sorted({v["rater"] for v in votes if not v["human"] and v["domain"] == dom}):
            cv = {v["key"]: v["winner"] for v in votes if v["rater"] == cr and v["choice"] in LR}
            m = [v for v in D if v["key"] in cv]
            if m:
                out[f"{cr} (where it voted)"] = {"all": cluster_ci([cv[v["key"]] == v["winner"] for v in m], [v["key"] for v in m])}
        res["predictors"][dom] = out
        print(f"  -- {dom}: {len(D)} votes")
        for n, d in out.items():
            print(f"  {n:42s} " + "; ".join(f"{s}: {fmt(t)}" for s, t in d.items()))

    # ---------------------------------------------------------- 3. tuned head (grouped CV on team votes)
    print("\n== 3. head tuned on human votes (grouped CV over pairs)")
    base = heads["shipped joint head"]

    def rb(Xm):
        Xc = Xm - base.mean
        return Xc - (Xc @ base.body_basis) @ base.body_basis.T

    rng = np.random.default_rng(0)
    sample = np.r_[_unit(emb.F144[rng.choice(len(emb.F144), 3000, replace=False)]),
                   _unit(emb.FP[rng.choice(len(emb.FP), 3000, replace=False)]),
                   _unit(emb.VG[rng.choice(len(emb.VG), 3000, replace=False)]),
                   _unit(emb.RW[rng.choice(len(emb.RW), 3000, replace=False)]), _unit(emb.RP)]
    Rs = rb(sample)
    Vb = np.linalg.svd(Rs - Rs.mean(0), full_matrices=False)[2][:64].T        # unsupervised basis, no vote labels
    sdz = (Rs @ Vb).std(0) + 1e-8
    ZL, ZR = rb(XL) @ Vb / sdz, rb(XR) @ Vb / sdz
    u0 = U["shipped joint head"]; us = U["Surrey head"]; ust = U["street ridge (Chictopia, beyond fans)"]
    sc = lambda t: (t[0] - t[1]) / np.std(np.r_[t[0], t[1]])  # noqa: E731

    def feats(V_, cfg):
        ix = np.array([row[v["id"]] for v in V_])
        d0 = sc(u0)[ix]
        if cfg[0] == "joint":
            return d0[:, None], np.array([0.0])
        if cfg[0] == "stack":
            return np.c_[d0, sc(us)[ix], sc(ust)[ix]], np.full(3, 1e-3)
        k, lam = cfg[1], cfg[2]
        F = np.c_[d0, (ZL - ZR)[ix, :k]]
        return F, np.r_[1e-3, np.full(k, lam)]

    CFGS = [("joint",), ("stack",)] + [("ft", k, lam) for k in (8, 32, 64) for lam in (0.01, 0.1, 1.0)]

    def fit_pred(train, test, cfg):
        if cfg == ("joint",):
            return feats(test, cfg)[0][:, 0]
        F, pen = feats(train, cfg)
        y = np.array([v["choice"] == "left" for v in train], float)
        F2 = np.r_[F, -F]; y2 = np.r_[y, 1 - y]                     # side-symmetric: no position bias learned
        w = logistic(F2, y2, pen)
        return feats(test, cfg)[0] @ w

    team = [v for v in H if v["domain"] == "team"]
    pilot = [v for v in H if v["domain"] == "pilot"]
    uk = sorted({skey(v["key"]) for v in team})
    y = np.array([v["choice"] == "left" for v in team]); keys = [v["key"] for v in team]

    def run_cv(seed):
        fold_of = {k: f for f, k in zip(np.random.default_rng(seed).permutation(len(uk)) % a.folds, uk)}
        pred = {c: np.zeros(len(team)) for c in CFGS}; pred["nested"] = np.zeros(len(team)); chosen = []
        for f in range(a.folds):
            te = [j for j, v in enumerate(team) if fold_of[skey(v["key"])] == f]
            trv = [v for v in team if fold_of[skey(v["key"])] != f] + pilot
            tev = [team[j] for j in te]
            for c in CFGS:
                pred[c][te] = fit_pred(trv, tev, c)
            inner_k = sorted({skey(v["key"]) for v in trv})
            ifold = {k: g for g, k in zip(np.random.default_rng(1000 * seed + f).permutation(len(inner_k)) % 5, inner_k)}
            score = Counter()
            for g in range(5):
                itr = [v for v in trv if ifold[skey(v["key"])] != g]; ite = [v for v in trv if ifold[skey(v["key"])] == g]
                yi = np.array([v["choice"] == "left" for v in ite])
                for c in CFGS:
                    score[c] += ((fit_pred(itr, ite, c) > 0) == yi).sum()
            best = max(CFGS, key=lambda c: (score[c], -CFGS.index(c)))
            chosen.append(best)
            pred["nested"][te] = pred[best][te]
        return pred, chosen

    runs = [run_cv(sd) for sd in range(a.cv_repeats)]
    pred, chosen = runs[0]
    chosen = [c for _, ch in runs for c in ch]
    cvres = {}
    for c in pred:
        cvres[str(c)] = cluster_ci((pred[c] > 0) == y, keys)
        accs = [float(((r[0][c] > 0) == y).mean()) for r in runs]
        cvres[str(c)] = (float(np.mean(accs)),) + cvres[str(c)][1:] + (round(float(np.std(accs)), 3),)
        print(f"  {str(c):24s} {fmt(cvres[str(c)])}  mean over {a.cv_repeats} fold seeds, sd {cvres[str(c)][4]}")
    print("  configs chosen by inner CV:", Counter(map(str, chosen)))
    # paired bootstrap nested vs joint (first fold seed); point estimate = mean over fold seeds
    cj = ((pred[("joint",)] > 0) == y).astype(float); cn = ((pred["nested"] > 0) == y).astype(float)
    ukk, inv = np.unique([skey(k) for k in keys], return_inverse=True)
    dj, dn, nn = (np.bincount(inv, x, len(ukk)) for x in (cj, cn, np.ones_like(cj)))
    bs = []
    r2 = np.random.default_rng(3)
    for _ in range(4000):
        ix = r2.integers(0, len(ukk), len(ukk))
        bs.append((dn[ix].sum() - dj[ix].sum()) / nn[ix].sum())
    mean_diff = float(np.mean([((r[0]["nested"] > 0) == y).mean() - cj.mean() for r in runs]))
    diff = (mean_diff, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    print(f"  nested − shipped: {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]")
    res["tuned_head_cv"] = dict(results=cvres, chosen=dict(Counter(map(str, chosen))), nested_minus_shipped=diff)

    # 3b. Claude as a teacher: correction fitted on Claude's votes on the pilot shows only (images disjoint from
    #     the team pairs), tested on team humans; and on pilot humans leave-one-show-out
    print("\n== 3b. Claude votes as teacher labels")
    cl = [v for v in votes if not v["human"] and v["domain"] == "pilot" and v["choice"] in LR]
    show = lambda v: P[v["id"]].get("show")  # noqa: E731
    teach = {}
    for k, lam in ((32, 0.03), (64, 0.03)):
        cfg = ("ft", k, lam)
        st = fit_pred(cl, team, cfg)   # y, keys: team humans (defined in section 3)
        t1 = cluster_ci((st > 0) == y, keys)
        corr, kk = [], []
        for sh in sorted({show(v) for v in pilot}):
            te = [v for v in pilot if show(v) == sh]
            corr += list((fit_pred([v for v in cl if show(v) != sh], te, cfg) > 0) == np.array([v["choice"] == "left" for v in te]))
            kk += [v["key"] for v in te]
        t2 = cluster_ci(corr, kk)
        teach[str(cfg)] = dict(team=t1, pilot_leave_show_out=t2)
        print(f"  {str(cfg):18s} team humans {fmt(t1)} | pilot humans, leave-show-out {fmt(t2)}")
    res["claude_teacher"] = teach

    # ---------------------------------------------------------- 4. both_bad / tie
    print("\n== 4. 'both are bad' and 'can't choose'")
    T = [v for v in votes if hum(v) and v["domain"] == "team"]
    pct = lambda u: np.searchsorted(base.reference, u) / len(base.reference)  # noqa: E731
    lvl = np.array([(pct(u0[0][row[v["id"]]]) + pct(u0[1][row[v["id"]]])) / 2 for v in T])
    gap = np.array([abs(sc(u0)[row[v["id"]]]) for v in T])
    ch = np.array([v["choice"] for v in T])
    dec = np.isin(ch, LR)
    bb = {"n_both_bad": int((ch == "both_bad").sum()),
          "auroc_low_mean_percentile": auroc(-lvl[dec | (ch == "both_bad")], (ch == "both_bad")[dec | (ch == "both_bad")]),
          "mean_percentile_both_bad": float(lvl[ch == "both_bad"].mean()), "mean_percentile_decisive": float(lvl[dec].mean()),
          "n_tie": int((ch == "tie").sum()),
          "auroc_small_gap_tie": auroc(-gap[dec | (ch == "tie")], (ch == "tie")[dec | (ch == "tie")])}
    for k, v in bb.items():
        print(f"  {k:30s} {v:.3f}" if isinstance(v, float) else f"  {k:30s} {v}")
    res["both_bad_tie"] = bb

    # ---------------------------------------------------------- 5. factors
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    fh = Counter(r[0] for r in db.execute("SELECT factor FROM votes WHERE factor IS NOT NULL"))
    fc = Counter(v["factor"] for v in map(json.loads, open("experiments/out/people_votes_claude.jsonl"))
                 if v["factor"]) if os.path.exists("experiments/out/people_votes_claude.jsonl") else Counter()
    res["factors"] = dict(people=dict(fh.most_common()), claude=dict(fc.most_common()))
    print("\n== 5. decisive factors\n  people:", dict(fh.most_common()), "\n  claude:", dict(fc.most_common()))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print("\nwrote", OUT)

    # ---------------------------------------------------------- ship
    if a.ship:
        if diff[1] <= 0:
            print("not shipping: the tuned head is not reliably better than the shipped one")
            return
        best = Counter(chosen).most_common(1)[0][0]
        if best[0] != "ft":
            print(f"not shipping: inner CV mostly chose {best}, which has no embedding correction")
            return
        F, pen = feats(H, best)
        yy = np.array([v["choice"] == "left" for v in H], float)
        w = logistic(np.r_[F, -F], np.r_[yy, 1 - yy], pen)
        s0 = np.std(np.r_[u0[0], u0[1]])
        k = best[1]
        new_w = base.w * (w[0] / s0) + Vb[:, :k] @ (w[1:] / sdz[:k])
        head = TasteHead(base.mean, base.body_basis, new_w, np.zeros(0))
        head.reference = np.sort(utilities(head, S["E"][S["tr"]]))
        backup = EMB + "taste_head.joint.npz"
        if not os.path.exists(backup):
            shutil.copy(EMB + "taste_head.npz", backup)
        print(f"shipped tuned head {best} ->", head.save(settings.embeddings_dir / "taste_head.npz"), "(previous kept as taste_head.joint.npz)")


if __name__ == "__main__":
    main()
