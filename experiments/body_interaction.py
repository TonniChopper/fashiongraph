"""
Does what looks good depend on the body?  Outfit x body interaction on Surrey (numpy only).

Surrey shows each studio outfit on four digitally altered bodies, so the question can be asked directly.

    python experiments/body_interaction.py

A. Label level. Bradley-Terry utility of every (top, bottom) combination, estimated separately for each body
   shape. If outfits were ranked the same way on every body, the rankings would correlate as well as two
   independent halves of the votes do (reliability). Disattenuated correlation < 1 = an interaction.
B. Model level. Held-out base photos (10 splits): outfit + body main effects vs. the same plus outfit x body
   interaction terms (an outfit head per body shape, shrunk toward the shared one). Accuracy on all pairs and on
   pairs that compare two outfits on the same body.
C. Which combinations change most across bodies (for the paper's examples).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402
from taste_core import newton_logistic as fit  # noqa: E402

OUT = "experiments/out/body_interaction_results.json"
BODY = {1: "apple", 2: "column", 3: "hourglass", 4: "pear"}   # verify against the dataset README


def config_utils(D, A, B, Y):
    """Per-image BT utilities -> mean per (body, top, bottom) cell -> dict body -> vector over (top,bottom)."""
    u = tc.bt_items(A, B, Y, len(D["names"]))
    lab = D["lab"]
    tops, bots = np.unique(lab[:, 1]), np.unique(lab[:, 2])
    out = {}
    for b in np.unique(lab[:, 0]):
        v = []
        for t in tops:
            for o in bots:
                m = (lab[:, 0] == b) & (lab[:, 1] == t) & (lab[:, 2] == o)
                v.append(u[m].mean() if m.any() else np.nan)
        out[int(b)] = np.array(v)
    return out, [(int(t), int(o)) for t in tops for o in bots]


def corr(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def sec_labels(D, res):
    A, B, Y = D["A"], D["B"], D["Y"]
    full, cells = config_utils(D, A, B, Y)
    bodies = sorted(full)
    rng = np.random.default_rng(0)
    rel = defaultdict(list); cross = defaultdict(list)
    for _ in range(20):
        h = rng.random(len(Y)) < 0.5
        u1, _ = config_utils(D, A[h], B[h], Y[h]); u2, _ = config_utils(D, A[~h], B[~h], Y[~h])
        for b in bodies:
            rel[b].append(corr(u1[b], u2[b]))
        for i, b in enumerate(bodies):
            for c in bodies[i + 1:]:
                cross[(b, c)].append(0.5 * (corr(u1[b], u2[c]) + corr(u2[b], u1[c])))
    r = {b: float(np.mean(v)) for b, v in rel.items()}
    out = {"cells_per_body": int(np.sum(~np.isnan(full[bodies[0]]))),
           "split-half reliability per body": {BODY.get(b, b): round(v, 3) for b, v in r.items()}, "pairs": {}}
    for (b, c), v in cross.items():
        raw = float(np.mean(v)); dis = raw / np.sqrt(r[b] * r[c])
        out["pairs"][f"{BODY.get(b, b)} vs {BODY.get(c, c)}"] = dict(raw=round(raw, 3), disattenuated=round(dis, 3),
                                                                     sd_over_splits=round(float(np.std(v)), 3))
    # C. which combinations move most: rank of each cell within each body (full data)
    ranks = {b: (np.argsort(np.argsort(-np.nan_to_num(full[b], nan=-9)))) for b in bodies}
    spread = np.array([max(ranks[b][k] for b in bodies) - min(ranks[b][k] for b in bodies) for k in range(len(cells))])
    top = np.argsort(-spread)[:8]
    out["largest rank changes across bodies (top, bottom ids)"] = [
        dict(cell=cells[k], ranks={BODY.get(b, b): int(ranks[b][k]) + 1 for b in bodies}) for k in top]
    out["median rank change"] = float(np.median(spread))
    res["labels"] = out


def sec_model(D, res):
    A, B, Y = D["A"], D["B"], D["Y"]
    o, bcode = tc.sibling_factor(D["E"], D)
    body = D["lab"][:, 0]; H = tc.onehot(body)
    same = body[A] == body[B]
    rows = defaultdict(list)
    for s in range(10):
        te = tc.split_mask(D, s)
        O = tc.prep(o, te, 32)                      # small outfit space so per-body heads are estimable
        Bc = tc.prep(bcode, te, 32)
        base = np.c_[O, Bc, H]
        inter = np.c_[base, np.concatenate([O * H[:, [k]] for k in range(H.shape[1])], 1)]
        trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
        for name, Z, l2 in (("outfit + body (additive)", base, 1e-2), ("+ outfit x body interaction", inter, 1e-2),
                            ("+ interaction, stronger shrinkage", inter, 1e-1)):
            w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], l2)
            rows[name + " | all"].append(tc.pair_acc(Z, w, A, B, Y, tem))
            rows[name + " | same body"].append(tc.pair_acc(Z, w, A, B, Y, tem & same))
            rows[name + " | different body"].append(tc.pair_acc(Z, w, A, B, Y, tem & ~same))
    out = {}
    for k, v in rows.items():
        out[k] = [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
    for sub in ("all", "same body", "different body"):
        a = np.array(rows[f"outfit + body (additive) | {sub}"]); b = np.array(rows[f"+ outfit x body interaction | {sub}"])
        d = b - a; t = d.mean() / np.sqrt((1 / 10 + 0.25) * d.var(ddof=1))
        out[f"paired gain of interaction | {sub}"] = dict(mean=round(float(d.mean()), 4), corrected_t=round(float(t), 2))
    res["model"] = out


def main():
    D = tc.load_surrey()
    res = {}
    sec_labels(D, res); print(json.dumps(res["labels"], indent=1))
    sec_model(D, res); print(json.dumps(res["model"], indent=1))
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
