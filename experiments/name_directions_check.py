"""
Check the named taste-field directions against Surrey's own garment labels.

The names in name_directions.py come from KG concept text embeddings and never see the labels.
Here the labels test them: for every direction (consensus + top-3 disagreement directions of the
taste field) we report the standardised mean difference of the direction score per label value,
and how much of the score the labels explain (R², all labels / body shape only).

    python experiments/name_directions_check.py          # numpy only, < 1 min
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "experiments")
import taste_core as tc                      # noqa: E402
from taste_v2 import taste_field             # noqa: E402

OUT = "experiments/out/name_directions_check.json"
LABELS = {                                    # from the dataset documentation
    "body": ["apple", "column", "hourglass", "pear"],
    "top": ["fitted top", "fitted jacket", "loose jacket", "loose top", "ruffled top"],
    "bottom": ["flared trousers", "fitted trousers", "straight trousers",
               "flared skirt", "fitted skirt", "straight skirt"],
}
NAMES = ["consensus", "direction 1", "direction 2", "direction 3"]


def r2(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    D = tc.load_surrey()
    lab = D["lab"]                                    # (body, top, bottom), 1-based
    Z = tc.design([(D["E"], 128)], np.zeros(len(D["E"]), bool))
    ids = list(D["ann"])
    TR = {i: (Z[D["ann"][i][0]] - Z[D["ann"][i][1]], D["ann"][i][2]) for i in ids}
    _, B, _ = taste_field(TR, ids, 3)                 # columns: consensus, d1, d2, d3
    S = Z @ B
    dummies = {g: [(lab[:, j] == c).astype(float) for c in range(2, len(LABELS[g]) + 1)]
               for j, g in enumerate(LABELS)}
    res = {}
    for q, nm in enumerate(NAMES):
        s = S[:, q]
        eff = {g: {LABELS[g][c - 1]: round(float((s[lab[:, j] == c].mean() - s[lab[:, j] != c].mean()) / s.std()), 2)
                   for c in range(1, len(LABELS[g]) + 1)} for j, g in enumerate(LABELS)}
        res[nm] = dict(effects=eff, r2_all_labels=round(r2(s, sum(dummies.values(), [])), 3),
                       r2_body_only=round(r2(s, dummies["body"]), 3))
        print(f"{nm:12s} R² labels {res[nm]['r2_all_labels']:.2f}  body only {res[nm]['r2_body_only']:.2f}")
        for g in LABELS:
            print("   ", g, "  ".join(f"{k} {v:+.2f}" for k, v in eff[g].items()))
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
