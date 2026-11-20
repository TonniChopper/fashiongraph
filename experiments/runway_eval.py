"""
Part 3, step 3: what the runway votes say.

    python experiments/runway_eval.py                 # numpy only
    python experiments/runway_eval.py --text          # + occasion text embeddings (FashionEmbedder, M4)

Reads experiments/out/runway_pairs.jsonl and every experiments/out/runway_votes*.jsonl
(people and model raters; model raters have ids starting with "claude"). Reports, per rater:

* self-consistency on the repeated pairs (sides swapped) — the ceiling for predicting that rater
* position bias (share of "left") and tie rate
* agreement with every other rater on the same pairs
* occasion effect: on pairs asked under two occasions, how often the choice changes, against
  how often it changes on a plain repeat (noise)
* predictors, on held-out shows: the Surrey taste head (transfer, no runway training), ten
  photo statistics, and a personal linear head on the frozen embedding fitted on that rater's
  own votes from other shows; with --text also the occasion fit cos(look, occasion) as a
  zero-training predictor of occasion votes.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PAIRS = "experiments/out/runway_pairs.jsonl"
EMB = "data/embeddings/runway_fashionsiglip.npz"
OUT = "experiments/out/runway_eval_results.json"


def newton_logistic(X, y, l2=1e-1, iters=30):
    n, d = X.shape
    w = np.zeros(d)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        step = np.linalg.solve((X.T * (p * (1 - p) + 1e-9)) @ X / n + l2 * np.eye(d), X.T @ (p - y) / n + l2 * w)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def load():
    P = {p["id"]: p for p in map(json.loads, open(PAIRS))}
    votes = defaultdict(dict)
    for f in sorted(glob.glob("experiments/out/runway_votes*.jsonl")):
        for v in map(json.loads, filter(str.strip, open(f))):
            if v["id"] in P:
                votes[v["rater"]][v["id"]] = v["choice"]     # last answer wins
    return P, votes


def y_of(choice):
    return {"left": 1.0, "right": 0.0}.get(choice)


def rater_basics(P, V):
    reps = [(p["repeat_of"], i) for i, p in P.items() if p["repeat_of"]]
    out = {}
    for r, vs in V.items():
        ch = list(vs.values())
        cons = [y_of(vs[o]) != y_of(vs[i]) for o, i in reps
                if o in vs and i in vs and y_of(vs[o]) is not None and y_of(vs[i]) is not None]
        out[r] = dict(n=len(vs), tie=round(ch.count("tie") / max(len(ch), 1), 3),
                      left=round(ch.count("left") / max(ch.count("left") + ch.count("right"), 1), 3),
                      self_consistency=round(float(np.mean(cons)), 3) if cons else None, n_repeats=len(cons))
    return out


def winner(P, i, choice):
    """Index of the chosen look (independent of which side it was shown on)."""
    p = P[i]
    return {"left": p["left_idx"], "right": p["right_idx"]}.get(choice)


def agreement(P, V):
    rs = sorted(V)
    M = {}
    for a in rs:
        for b in rs:
            if a < b:
                common = [i for i in V[a] if i in V[b] and not P[i]["repeat_of"]
                          and V[a][i] != "tie" and V[b][i] != "tie"]
                if common:
                    M[f"{a} | {b}"] = dict(n=len(common), agree=round(float(np.mean(
                        [winner(P, i, V[a][i]) == winner(P, i, V[b][i]) for i in common])), 3))
    return M


def occasion_effect(P, V):
    groups = defaultdict(list)
    for i, p in P.items():
        if p["kind"] == "occasion" and not p["repeat_of"]:
            groups[tuple(sorted((p["left_idx"], p["right_idx"])))].append(i)
    out = {}
    for r, vs in V.items():
        flips = [winner(P, a, vs[a]) != winner(P, b, vs[b]) for a, b in (g for g in groups.values() if len(g) == 2)
                 if vs.get(a) not in (None, "tie") and vs.get(b) not in (None, "tie")]
        if flips:
            out[r] = dict(n_pairs=len(flips), changes_with_occasion=round(float(np.mean(flips)), 3))
    return out


def predictors(P, V, E, use_text=False):
    from fg.vision.aesthetics import TasteHead
    try:
        head = TasteHead.load()
        u_surrey = np.array([head.utility(e) for e in E])
    except FileNotFoundError:
        u_surrey = None
    conf = None
    try:
        from confound_baseline import image_features
        idx_paths = {}
        for p in P.values():
            idx_paths[p["left_idx"]] = p["left"]; idx_paths[p["right_idx"]] = p["right"]
        F = {k: image_features(v) for k, v in idx_paths.items()}
        keys = sorted(F); Fm = np.stack([F[k] for k in keys])
        Fm = (Fm - Fm.mean(0)) / (Fm.std(0) + 1e-8)
        conf = {k: Fm[j] for j, k in enumerate(keys)}
    except Exception as exc:  # noqa: BLE001
        print("photo statistics unavailable:", exc)
    text = None
    if use_text:
        from fg.vision.embedder import FashionEmbedder
        occ = sorted({p["occasion"] for p in P.values() if p["occasion"]})
        T = FashionEmbedder().encode_texts([f"an outfit for {o}" for o in occ])
        text = dict(zip(occ, np.asarray(T, float)))
    mu = E.mean(0)
    Vt = np.linalg.svd(E - mu, full_matrices=False)[2][:32]
    Z = (E - mu) @ Vt.T
    Z /= Z.std(0)
    res = {}
    for r, vs in V.items():
        ids = [i for i in vs if vs[i] != "tie" and not P[i]["repeat_of"]]
        if len(ids) < 30:
            continue
        a = np.array([P[i]["left_idx"] for i in ids]); b = np.array([P[i]["right_idx"] for i in ids])
        y = np.array([y_of(vs[i]) for i in ids]); occ = [P[i]["occasion"] for i in ids]
        show = np.array([P[i]["show"] for i in ids]); gen = np.array([o is None for o in occ])
        row = {}

        def acc(s, m):
            m = m & (s != 0)
            return round(float(((s[m] > 0) == (y[m] > 0.5)).mean()), 3) if m.any() else None
        if u_surrey is not None:
            s = u_surrey[a] - u_surrey[b]
            row["surrey_taste_head"] = dict(general=acc(s, gen), occasion=acc(s, ~gen))
        if conf is not None:
            X = np.stack([conf[i] - conf[j] for i, j in zip(a, b)])
            row["photo_statistics"] = dict(general=_cv(X, y, show, gen, 1e-1), occasion=_cv(X, y, show, ~gen, 1e-1))
        X = Z[a] - Z[b]
        row["personal_head_other_shows"] = dict(general=_cv(X, y, show, gen, 3e-1), occasion=_cv(X, y, show, ~gen, 3e-1))
        if text is not None:
            s = np.array([(E[i] - E[j]) @ text[o] if o else 0.0 for i, j, o in zip(a, b, occ)])
            row["occasion_text_fit"] = dict(occasion=acc(s, ~gen))
            # taste field with a context term: personal head + occasion fit, fitted jointly
            Xc = np.c_[Z[a] - Z[b], s / (s[~gen].std() + 1e-8)]
            row["personal_head_plus_occasion_fit"] = dict(occasion=_cv(Xc, y, show, ~gen, 3e-1))
        res[r] = row
    return res


def _cv(X, y, show, m, l2, folds=5):
    """Accuracy on held-out shows (shows split into folds), restricted to mask m."""
    shows = np.unique(show)
    rng = np.random.default_rng(0)
    f = dict(zip(shows, rng.permutation(len(shows)) % folds))
    fold = np.array([f[s] for s in show])
    hits = []
    for k in range(folds):
        tr, te = (fold != k) & m, (fold == k) & m
        if tr.sum() < 20 or not te.any():
            continue
        w = newton_logistic(X[tr], y[tr], l2)
        hits.extend(((X[te] @ w > 0) == (y[te] > 0.5)).tolist())
    return round(float(np.mean(hits)), 3) if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    P, V = load()
    E = np.load(EMB, allow_pickle=True)["embeddings"].astype(np.float64)
    res = dict(raters=rater_basics(P, V), agreement=agreement(P, V), occasion_effect=occasion_effect(P, V),
               predictors=predictors(P, V, E, a.text))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
