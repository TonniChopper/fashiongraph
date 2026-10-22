"""
Experiment 3 rung 2 — HARD context pairs (near-neighbour contrast)
==================================================================

Rung 1 (build_context_benchmark.py) scored 0.880, but the wrong context was the
opposite pole (gym vs opera) -- an easy contrast a recogniser passes. This makes
the test hard: the WRONG context is a NEAR NEIGHBOUR on an ordered scale, both
plausible, differing by one step. A coarse object-recogniser should collapse
toward 0.5 here; only genuine fine-grained appropriateness stays above it.

Same minimal-pair logic (same image, two contexts) and the same 0.500 scalar
control. Ordered scales:

  formality:  gala > wedding > business > smart-casual dinner > casual brunch > gym
  season:     heatwave > hot beach > warm spring > mild autumn > cold winter > arctic

For each garment we take the correct bucket (good) and an ADJACENT wrong bucket
(hard_bad) instead of the far end. eval_context.py scores it unchanged.

    python experiments/build_context_hard.py \
        --out experiments/out/context_benchmark_hard.jsonl
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

SCALES = {
    "formality": [
        "a black-tie gala", "a formal wedding", "a business meeting",
        "a smart-casual dinner", "a casual weekend brunch", "an intense gym workout",
    ],
    "season": [
        "a heatwave afternoon", "a hot day at the beach", "a warm spring afternoon",
        "a mild autumn day", "a cold winter morning", "an arctic expedition",
    ],
}
TEMPLATES = [
    "an outfit for {}", "what you would wear to {}", "dressed for {}",
    "an outfit suited to {}", "clothing appropriate for {}",
]

# garment class -> (axis, good bucket indices, adjacent WRONG bucket index)
CLASSES = {
    "formal":  ("formality", [0, 1, 2], 3),   # formal item vs smart-casual dinner
    "sports":  ("formality", [5],       4),   # gym item vs casual brunch
    "cold":    ("season",    [4, 5],    3),   # coat vs mild autumn
    "warm":    ("season",    [0, 1],    2),   # shorts vs warm spring
}
COLD_ARTICLES = {"Sweaters", "Sweatshirts", "Jackets", "Coats",
                 "Nehru Jackets", "Rain Jacket"}
WARM_ARTICLES = {"Shorts", "Sandals", "Flip Flops", "Swimwear", "Capris", "Sarongs"}


def _h(*p):
    return int(hashlib.md5("|".join(map(str, p)).encode()).hexdigest(), 16)


def prompt(scale, idx, key, role):
    tmpl = TEMPLATES[_h(key, role, "t") % len(TEMPLATES)]
    return tmpl.format(SCALES[scale][idx])


def make(records, cls, ref, key):
    axis, good_idxs, bad_idx = CLASSES[cls]
    gi = good_idxs[_h(key, "g") % len(good_idxs)]
    records.append(dict(
        axis=axis, source="fpi", image=ref, cue=f"hard/{cls}",
        context_good=prompt(axis, gi, key, "good"),
        context_bad=prompt(axis, bad_idx, key, "bad"),
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products",
                    default="data/raw/fashion-product-images-small/data/*.parquet")
    ap.add_argument("--out", default="experiments/out/context_benchmark_hard.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    import pyarrow.parquet as pq
    records = []
    cols = ["id", "usage", "articleType", "masterCategory"]
    for f in sorted(glob.glob(args.products)):
        for r in pq.read_table(f, columns=cols).to_pylist():
            if r["masterCategory"] not in ("Apparel", "Footwear"):
                continue
            ref, key, a, u = f"fpi:{r['id']}", r["id"], r["articleType"], r["usage"]
            if u == "Formal":
                make(records, "formal", ref, key)
            elif u == "Sports":
                make(records, "sports", ref, key)
            if a in COLD_ARTICLES:
                make(records, "cold", ref, key)
            elif a in WARM_ARTICLES:
                make(records, "warm", ref, key)

    with open(args.out, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    from collections import Counter
    print(f"HARD (near-neighbour) pairs: {len(records)}  "
          f"by axis {dict(Counter(r['axis'] for r in records))}")
    print(f"distinct phrases: "
          f"{len({r['context_good'] for r in records} | {r['context_bad'] for r in records})}")
    print(f"wrote {args.out}")
    print("\nsamples:")
    for r in records[:6]:
        print(f"  [{r['axis']:9s}] good='{r['context_good']}'  |  bad='{r['context_bad']}'")


if __name__ == "__main__":
    main()
