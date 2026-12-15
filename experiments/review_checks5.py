"""
Two follow-up checks asked for in review (numpy only).

  ties    the runway pilot rater answered "can't choose" on about a third of pairs. The paper drops
          them. Here they are (a) scored as half a hit at test time and (b) used as soft labels
          (y = 0.5) in training, leave-one-house-out, as in vote_value.py.
  shared  the Surrey head and a street head fitted on Chictopia only predict each other's votes
          while pointing in different directions. Which named concepts do they agree on?
          Reports the cosine of the two directions, the rank correlation of their utilities on
          each image set, and the concepts (the knowledge-graph vocabulary used in
          name_directions.py) that correlate with both utilities on both image sets.

    python experiments/review_checks5.py [--only ties shared]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402

OUT = "experiments/out/review_checks5_results.json"


# ------------------------------------------------------------------ ties
def sec_ties(out):
    import runway_eval as re_
    import vote_value as vv
    P, V = re_.load()
    E = np.load(re_.EMB, allow_pickle=True)["embeddings"].astype(np.float64)
    mu = E.mean(0); Vt = np.linalg.svd(E - mu, full_matrices=False)[2][:32]
    Z = (E - mu) @ Vt.T; Z /= Z.std(0)                       # same 32-d features as vote_value.sec_pilot
    vs = V["andrii"]
    ids = [i for i in vs if not P[i]["repeat_of"] and P[i]["occasion"] is None]
    a = np.array([P[i]["left_idx"] for i in ids]); b = np.array([P[i]["right_idx"] for i in ids])
    X = Z[a] - Z[b]
    y = np.array([{"left": 1.0, "right": 0.0}.get(vs[i], 0.5) for i in ids])
    tie = y == 0.5
    house = np.array([P[i]["show"].split(" — ")[0] for i in ids])

    rng = np.random.default_rng(0)
    res = {"votes": int(len(y)), "ties": int(tie.sum())}
    for train_ties in (False, True):
        for k in (10, 40, 80, None):
            dec, allv = [], []
            for h in np.unique(house):
                tr, te = house != h, house == h
                pool = np.flatnonzero(tr & (train_ties | ~tie))
                reps = 1 if k is None else 20
                for _ in range(reps):
                    sel = pool if k is None else rng.choice(pool, min(k, len(pool)), replace=False)
                    w = vv.logistic_prior(X[sel], y[sel], np.zeros(X.shape[1]))
                    pick = (X[te] @ w > 0).astype(float)
                    hit = np.where(tie[te], 0.5, pick == y[te])      # a tie earns half a hit, whatever is picked
                    dec.extend(hit[~tie[te]].tolist()); allv.extend(hit.tolist())
            key = f"{'ties as soft labels' if train_ties else 'decisive only'} | k={'all' if k is None else k}"
            res[key] = {"accuracy on decisive votes": round(float(np.mean(dec)), 3),
                        "accuracy with ties as 0.5": round(float(np.mean(allv)), 3)}
    out["ties"] = res


# ------------------------------------------------------------------ shared
def street_direction(S, rng, n=200000):
    """The Chictopia-only head of vote_value.street_head_768, returned as (mean, raw-space direction)."""
    import street_taste_head as sth
    i, j, y = sth.street_pairs(S, S["tr"], n, rng)
    mu = S["E"][S["tr"]].mean(0)
    Vt = np.linalg.svd(S["E"][S["tr"]][::4] - mu, full_matrices=False)[2][:256]
    Z = (S["E"] - mu) @ Vt.T; sd = Z[S["tr"]].std(0)
    w = tc.newton_logistic((Z[i] - Z[j]) / sd, y, 1e-2)
    return mu, Vt.T @ (w / sd)


def sec_shared(out, top=15):
    import street_taste_head as sth
    import name_directions as nd
    from fg.vision.aesthetics import TasteHead
    rng = np.random.default_rng(0)
    D = tc.load_surrey()
    ES = D["E"] / np.linalg.norm(D["E"], axis=1, keepdims=True)
    S = sth.load_street()
    te = np.flatnonzero(S["te"])
    EC = S["E"][rng.choice(te, min(20000, len(te)), replace=False)]   # held-out street posts

    head = TasteHead.load("data/embeddings/taste_head.surrey.npz")
    B = head.body_basis
    wS = head.w - B @ (B.T @ head.w) if B.shape[1] else head.w     # the Surrey head as a raw-space direction
    _, wC = street_direction(S, rng)
    cos = float(wS @ wC / (np.linalg.norm(wS) * np.linalg.norm(wC)))

    t = np.load(nd.TEXT_NPZ, allow_pickle=True)
    terms, T = t["terms"], t["embeddings"].astype(np.float64)
    corr = {}
    rho = {}
    for name, E in (("surrey", ES), ("street", EC)):
        uS, uC = E @ wS, E @ wC
        rho[name] = round(tc.spearman(uS, uC), 3)
        A = nd.activations(E, T)
        for hn, u in (("surrey head", uS), ("street head", uC)):
            uz = (u - u.mean()) / u.std()
            corr[(name, hn)] = A.T @ uz / len(uz)                    # Pearson r with each concept
    C = np.stack([corr[k] for k in corr], 1)                          # concepts x 4
    agree = C.min(1)                                                  # positive on all four = shared reward
    disagree_s = np.minimum(C[:, 0], C[:, 2]) - np.maximum(C[:, 1], C[:, 3])   # Surrey head likes, street does not
    fmt = lambda ix: [[str(terms[i])] + [round(float(v), 2) for v in C[i]] for i in ix]
    out["shared"] = {
        "cosine of the two directions (raw 768-d)": round(cos, 3),
        "spearman of utilities": rho,
        "columns": ["concept", "r surrey-imgs/surrey-head", "r surrey-imgs/street-head",
                    "r street-imgs/surrey-head", "r street-imgs/street-head"],
        "rewarded by both heads": fmt(np.argsort(-agree)[:top]),
        "penalised by both heads": fmt(np.argsort(C.max(1))[:top]),
        "surrey head only": fmt(np.argsort(-disagree_s)[:top]),
        "street head only": fmt(np.argsort(-(np.minimum(C[:, 1], C[:, 3]) - np.maximum(C[:, 0], C[:, 2])))[:top]),
        "concept-level agreement (r between the heads' concept profiles)": {
            "surrey images": round(float(np.corrcoef(C[:, 0], C[:, 1])[0, 1]), 3),
            "street images": round(float(np.corrcoef(C[:, 2], C[:, 3])[0, 1]), 3)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["ties", "shared"])
    args = ap.parse_args()
    out = {}
    try:
        out = json.load(open(OUT))
    except (OSError, ValueError):
        pass
    if "ties" in args.only:
        sec_ties(out)
    if "shared" in args.only:
        sec_shared(out)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
