"""
Pairs of ordinary people's looks for the Telegram bot (team only: Fashion144k's licence allows research
colleagues who accept its terms; Fashionpedia is CC BY 4.0).

Two sources, never mixed inside a pair (a pro Flickr photo vs a Chictopia selfie would be judged on photo
quality, not on the look):
  * fashion144k — Chictopia street-style posts (48k downloaded); each pair keeps both posts' crowd score
    (relvotes) and log fans, so our team's votes can later be compared with the crowd's;
  * fashionpedia — portrait photos where the annotated outfit fills >= 30% of the frame, 2–7 garments;
  * richwear — wear.jp street looks 2017–2019 (500x667), pairs inside one gender presentation (zero-shot
    from the embedding: the downloaded part of the archive has no gender file);
  * vogue — runway looks from tonyassi/vogue-runway-top15-512px (15 houses, 1996–2023), the two looks
    from different houses (house, show and year kept for analysis, never shown to the rater).
Pairs are two looks of comparable kind (FashionSigLIP cosine in a mid band) when embeddings exist.
A third of the pairs are asked under two contrasting occasions (experiments/occasions.py); 10% are repeats with sides swapped.

    python experiments/people_pairs.py                      # 1500 + 1500 pairs -> experiments/out/people_pairs.jsonl
    python experiments/people_pairs.py --f144k 4000 --fpedia 1000
    python experiments/people_pairs.py --append --f144k 0 --fpedia 0 --vogue 1500   # add to the existing file,
                                                      # ids kept, so the bot's progress survives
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
VG_IMG = FP_IMG / "vogue"
F144 = "data/raw/fashion144k/Fashion144k_v1/photos/"
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from occasions import contrasting_pair  # noqa: E402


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


def vogue_pairs(n, rng):
    """Runway looks, pairs from two different houses in the mid-similarity band; images exported as jpg."""
    import pyarrow.parquet as pq
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from vogue_top15 import CACHE, RAW, label_names, parse
    names = label_names()
    files = sorted(RAW.rglob("*.parquet"))
    parts = [np.load(CACHE / (f.stem + ".npz")) for f in files]
    E = np.concatenate([p["embeddings"] for p in parts]).astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    lab = np.concatenate([p["labels"] for p in parts])
    src = np.concatenate([[k] * len(p["labels"]) for k, p in enumerate(parts)])
    row = np.concatenate([p["row"] for p in parts])
    meta = [parse(names[int(l)]) for l in lab]
    house = np.array([m["house"] for m in meta])
    used, pairs = np.zeros(len(E), bool), []
    for i in rng.permutation(len(E)):
        if len(pairs) >= n:
            break
        if used[i]:
            continue
        sims = E @ E[i]
        ok = np.flatnonzero((sims > 0.55) & (sims < 0.85) & ~used & (house != house[i]))
        if not len(ok):
            continue
        j = int(rng.choice(ok)); used[[i, j]] = True; pairs.append((int(i), j))
    VG_IMG.mkdir(parents=True, exist_ok=True)
    need = {}
    for i in {x for p in pairs for x in p}:
        if not (VG_IMG / f"{i}.jpg").exists():
            need.setdefault(int(src[i]), {})[int(row[i])] = i
    for k, rows in need.items():
        imgs = pq.read_table(files[k], columns=["image"]).column("image").to_pylist()
        for r, i in rows.items():
            Image.open(io.BytesIO(imgs[r]["bytes"])).convert("RGB").save(VG_IMG / f"{i}.jpg", quality=90)
    print(f"vogue: {len(E)} looks -> {len(pairs)} cross-house pairs")
    look = lambda i: dict(house=meta[i]["house"], show=meta[i]["show"], year=meta[i]["year"])  # noqa: E731
    return [dict(source="vogue", left=str(VG_IMG / f"{i}.jpg"), right=str(VG_IMG / f"{j}.jpg"),
                 left_idx=i, right_idx=j, crowd=None, runway=dict(left=look(i), right=look(j))) for i, j in pairs]


def richwear_pairs(n, rng):
    root = "data/raw/richwear/RichWear/photos/"
    path = "data/embeddings/richwear_fashionsiglip.npz"
    if not os.path.exists(path):
        raise SystemExit("run first: python experiments/embed_people.py richwear")
    z = np.load(path)
    names = [str(x) for x in z["names"]]
    E = z["embeddings"].astype(np.float64); E /= np.linalg.norm(E, axis=1, keepdims=True)
    T = z["gender_text"].astype(np.float64); T /= np.linalg.norm(T, axis=1, keepdims=True)
    woman = E @ (T[1] - T[0]) > 0                              # prompts: [man, woman]
    out = []
    for g, label in ((woman, "woman"), (~woman, "man")):
        idx = np.flatnonzero(g)
        k = int(round(n * len(idx) / len(names)))
        pairs = make_pairs(k, len(idx), E[idx], rng)
        print(f"richwear ({label}): {len(idx)} photos -> {len(pairs)} pairs")
        out += [dict(source="richwear", left=root + names[idx[i]], right=root + names[idx[j]],
                     left_idx=int(idx[i]), right_idx=int(idx[j]), crowd=None, gender=label) for i, j in pairs]
    return out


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
    ap.add_argument("--vogue", type=int, default=1500, help="runway pairs (vogue top-15)")
    ap.add_argument("--richwear", type=int, default=0, help="RichWear street pairs")
    ap.add_argument("--append", action="store_true", help="add the new pairs to --out instead of overwriting it")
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

    if a.vogue:
        votes += vogue_pairs(a.vogue, rng)

    if a.richwear:
        votes += richwear_pairs(a.richwear, rng)

    if a.append and os.path.exists(a.out):                     # never add a pair of photos that is already there
        have = {frozenset((v["left"], v["right"])) for v in map(json.loads, open(a.out))}
        fresh = [v for v in votes if frozenset((v["left"], v["right"])) not in have]
        if len(fresh) < len(votes):
            print(f"skipped {len(votes) - len(fresh)} pairs already in {a.out}")
        votes = fresh
        if not votes:
            return print("nothing new to add")

    out = []
    for v in votes:
        if rng.random() < 0.5:                                 # random sides
            v["left"], v["right"] = v["right"], v["left"]
            v["left_idx"], v["right_idx"] = v["right_idx"], v["left_idx"]
            if v["crowd"]:
                c = v["crowd"]
                v["crowd"] = dict(left_relvotes=c["right_relvotes"], right_relvotes=c["left_relvotes"],
                                  left_fanlog=c["right_fanlog"], right_fanlog=c["left_fanlog"])
            if v.get("runway"):
                v["runway"] = dict(left=v["runway"]["right"], right=v["runway"]["left"])
        if rng.random() < a.occasion_share:
            for o in contrasting_pair(rng):              # two situations from different groups
                out.append(dict(v, kind="occasion", occasion=o))
        else:
            out.append(dict(v, kind="general", occasion=None))
    out = [out[k] for k in rng.permutation(len(out))]
    old = [json.loads(l) for l in open(a.out)] if a.append and os.path.exists(a.out) else []
    taken = {v["id"] for v in old}
    if not taken:
        pre, rpre = "p", "q"
    else:                                                       # a fresh id prefix for every appended batch
        b = next(k for k in range(1, 1000) if not any(t.startswith(f"b{k}") for t in taken))
        pre, rpre = f"b{b}o", f"b{b}r"
    for k, v in enumerate(out):
        v["id"], v["repeat_of"] = f"{pre}{k:05d}", None
    for r, k in enumerate(sorted(rng.choice(len(out) // 2, len(out) // 10, replace=False), reverse=True)):
        o = out[k]
        sw = dict(o, left=o["right"], right=o["left"], left_idx=o["right_idx"], right_idx=o["left_idx"],
                  id=f"{rpre}{r:05d}", repeat_of=o["id"])
        if o["crowd"]:
            c = o["crowd"]
            sw["crowd"] = dict(left_relvotes=c["right_relvotes"], right_relvotes=c["left_relvotes"],
                               left_fanlog=c["right_fanlog"], right_fanlog=c["left_fanlog"])
        if o.get("runway"):
            sw["runway"] = dict(left=o["runway"]["right"], right=o["runway"]["left"])
        out.insert(min(len(out), k + 25 + int(rng.integers(0, 40))), sw)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for v in old:
            f.write(json.dumps(v) + "\n")
        for v in out:
            f.write(json.dumps(dict(id=v["id"], kind=v["kind"], occasion=v["occasion"], repeat_of=v["repeat_of"],
                                    source=v["source"], left=v["left"], right=v["right"], left_idx=v["left_idx"],
                                    right_idx=v["right_idx"], crowd=v["crowd"], runway=v.get("runway"), gender=v.get("gender"),
                                    show=v["source"])) + "\n")
    n_orig = sum(v["repeat_of"] is None for v in out)
    print(f"{len(out)} votes ({n_orig} originals + {len(out) - n_orig} repeats) -> {a.out}"
          + (f" (appended to {len(old)} existing)" if old else ""))


if __name__ == "__main__":
    main()
