"""
Pairs of ordinary people's looks for the Telegram bot (team only: Fashion144k's licence allows research
colleagues who accept its terms; Fashionpedia is CC BY 4.0).

Two sources, never mixed inside a pair (a pro Flickr photo vs a Chictopia selfie would be judged on photo
quality, not on the look):
  * fashion144k — Chictopia street-style posts (48k downloaded); each pair keeps both posts' crowd score
    (relvotes) and log fans, so our team's votes can later be compared with the crowd's;
  * fashionpedia — portrait photos where the annotated outfit fills >= 30% of the frame, 2–7 garments.
Pairs are two looks of comparable kind (FashionSigLIP cosine in a mid band) when embeddings exist.
A third of the pairs are asked under two different occasions; 10% are repeats with sides swapped.

    python experiments/people_pairs.py                      # 1500 + 1500 pairs -> experiments/out/people_pairs.jsonl
    python experiments/people_pairs.py --f144k 4000 --fpedia 1000
    python experiments/vote_bot.py run --pairs experiments/out/people_pairs.jsonl
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
from pathlib import Path

import numpy as np

OUT = "experiments/out/people_pairs.jsonl"
FP_IMG = Path("data/processed/people_pairs_images")
F144 = "data/raw/fashion144k/Fashion144k_v1/photos/"
OCCASIONS = ["a job interview", "a wedding (as a guest)", "a night out", "a weekend in the city",
             "a gallery opening", "a regular day at the office", "a first date", "a festival"]


def fashionpedia_candidates(min_cover=0.30):
    import pyarrow.parquet as pq
    keep = []
    for f in sorted(glob.glob("data/raw/fashionpedia/data/*.parquet")):
        for r in pq.read_table(f, columns=["image_id", "width", "height", "objects"]).to_pylist():
            w, h, o = r["width"], r["height"], r["objects"]
            main = [c for c in o["category"] if c <= 12]
            if h < 1.2 * w or not 2 <= len(main) <= 7 or not o["bbox"]:
                continue
            b = np.array(o["bbox"])                       # x1, y1, x2, y2
            if (b[:, 2].max() - b[:, 0].min()) * (b[:, 3].max() - b[:, 1].min()) / (w * h) >= min_cover:
                keep.append((int(r["image_id"]), f))
    return keep


def export_fashionpedia(chosen):
    import pyarrow.parquet as pq
    from PIL import Image
    FP_IMG.mkdir(parents=True, exist_ok=True)
    by_file = {}
    for i, f in chosen:
        if not (FP_IMG / f"{i}.jpg").exists():
            by_file.setdefault(f, set()).add(i)
    for f, ids in by_file.items():
        for r in pq.read_table(f, columns=["image_id", "image"]).to_pylist():
            if r["image_id"] in ids:
                Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(FP_IMG / f"{r['image_id']}.jpg", quality=90)


def embeddings(path, key, names):
    if not os.path.exists(path):
        return None
    z = np.load(path)
    e = {key: z[key], "embeddings": z["embeddings"]}
    pos = {str(n): k for k, n in enumerate(e[key])}
    if not all(str(n) in pos for n in names):
        return None
    E = e["embeddings"][[pos[str(n)] for n in names]].astype(np.float64)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def make_pairs(n, N, E, rng, lo=0.55, hi=0.85):
    """n disjoint pairs; partner drawn from the mid-similarity band when embeddings exist."""
    used, pairs = np.zeros(N, bool), []
    for i in rng.permutation(N):
        if len(pairs) >= n:
            break
        if used[i]:
            continue
        if E is not None:
            sims = E @ E[i]
            ok = np.flatnonzero((sims > lo) & (sims < hi) & ~used)
        else:
            ok = np.flatnonzero(~used)
        ok = ok[ok != i]
        if not len(ok):
            continue
        j = int(rng.choice(ok))
        used[[i, j]] = True
        pairs.append((int(i), j))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f144k", type=int, default=1500, help="Fashion144k pairs")
    ap.add_argument("--fpedia", type=int, default=1500, help="Fashionpedia pairs")
    ap.add_argument("--occasion-share", type=float, default=1 / 3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    votes = []

    if a.f144k:
        z = np.load("data/processed/fashion144k_meta.npz", allow_pickle=True)
        m = {k: z[k] for k in ("names", "have", "relvotes", "fanlog")}   # NpzFile re-reads on every access
        idx = np.flatnonzero(m["have"])
        names = [str(m["names"][i]) for i in idx]
        E = embeddings("data/embeddings/fashion144k_fashionsiglip.npz", "names", names)
        pairs = make_pairs(a.f144k, len(names), E, rng)
        print(f"fashion144k: {len(idx)} photos -> {len(pairs)} pairs" + ("" if E is not None else " (random, no embeddings)"))
        for i, j in pairs:
            gi, gj = idx[i], idx[j]
            votes.append(dict(source="fashion144k", left=F144 + names[i], right=F144 + names[j],
                              left_idx=int(gi), right_idx=int(gj),
                              crowd=dict(left_relvotes=float(m["relvotes"][gi]), right_relvotes=float(m["relvotes"][gj]),
                                         left_fanlog=float(m["fanlog"][gi]), right_fanlog=float(m["fanlog"][gj]))))

    if a.fpedia:
        cand = fashionpedia_candidates()
        ids = [c[0] for c in cand]
        E = embeddings("data/embeddings/fashionpedia_fashionsiglip.npz", "ids", ids)
        pairs = make_pairs(a.fpedia, len(ids), E, rng)
        print(f"fashionpedia: {len(cand)} portrait photos -> {len(pairs)} pairs")
        export_fashionpedia([cand[x] for p in pairs for x in p])
        for i, j in pairs:
            votes.append(dict(source="fashionpedia", left=str(FP_IMG / f"{ids[i]}.jpg"), right=str(FP_IMG / f"{ids[j]}.jpg"),
                              left_idx=ids[i], right_idx=ids[j], crowd=None))

    out = []
    for v in votes:
        if rng.random() < 0.5:                                 # random sides
            v["left"], v["right"] = v["right"], v["left"]
            v["left_idx"], v["right_idx"] = v["right_idx"], v["left_idx"]
            if v["crowd"]:
                c = v["crowd"]
                v["crowd"] = dict(left_relvotes=c["right_relvotes"], right_relvotes=c["left_relvotes"],
                                  left_fanlog=c["right_fanlog"], right_fanlog=c["left_fanlog"])
        if rng.random() < a.occasion_share:
            for o in rng.choice(len(OCCASIONS), 2, replace=False):
                out.append(dict(v, kind="occasion", occasion=OCCASIONS[o]))
        else:
            out.append(dict(v, kind="general", occasion=None))
    out = [out[k] for k in rng.permutation(len(out))]
    for k, v in enumerate(out):
        v["id"], v["repeat_of"] = f"p{k:05d}", None
    for r, k in enumerate(sorted(rng.choice(len(out) // 2, len(out) // 10, replace=False), reverse=True)):
        o = out[k]
        sw = dict(o, left=o["right"], right=o["left"], left_idx=o["right_idx"], right_idx=o["left_idx"],
                  id=f"q{r:05d}", repeat_of=o["id"])
        if o["crowd"]:
            c = o["crowd"]
            sw["crowd"] = dict(left_relvotes=c["right_relvotes"], right_relvotes=c["left_relvotes"],
                               left_fanlog=c["right_fanlog"], right_fanlog=c["left_fanlog"])
        out.insert(min(len(out), k + 25 + int(rng.integers(0, 40))), sw)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for v in out:
            f.write(json.dumps(dict(id=v["id"], kind=v["kind"], occasion=v["occasion"], repeat_of=v["repeat_of"],
                                    source=v["source"], left=v["left"], right=v["right"], left_idx=v["left_idx"],
                                    right_idx=v["right_idx"], crowd=v["crowd"], show=v["source"])) + "\n")
    n_orig = sum(v["repeat_of"] is None for v in out)
    print(f"{len(out)} votes ({n_orig} originals + {len(out) - n_orig} repeats) -> {a.out}")


if __name__ == "__main__":
    main()
