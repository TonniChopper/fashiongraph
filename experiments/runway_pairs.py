"""
Part 3, step 1: build the runway pair set for the vote tool.

Pairs are drawn **within one show**, so the venue, light, photographer, casting and brand are
constant by construction and a vote can only be about the look. Three kinds of votes:

* general   "Which look is better?"                                     (default 180 pairs)
* occasion  "Which look is better for <occasion>?" — every occasion pair is asked twice, with
            two different occasions, so we can see whether the occasion changes the choice
            (default 90 pairs x 2 occasions)
* repeat    a copy of an earlier vote with left/right swapped, shown later in the session:
            how consistent the rater is with themselves = the ceiling for any model
            (default 10% of the votes)

Near-duplicate looks (cosine > 0.95 in FashionSigLIP) are never paired. Shows contribute
pairs in proportion to their size. Order is shuffled; every repeat comes after its original.

    python experiments/runway_pairs.py                     # -> experiments/out/runway_pairs.jsonl
    python experiments/runway_pairs.py --general 300 --occasion 150 --seed 1 --out ...
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("data/raw/vogue_runway")
EMB = Path("data/embeddings/runway_fashionsiglip.npz")
OUT = "experiments/out/runway_pairs.jsonl"
OCCASIONS = ["a job interview", "a wedding (as a guest)", "a night out", "a weekend in the city",
             "a gallery opening", "a regular day at the office"]


def load_looks(root: Path = ROOT, emb: Path = EMB):
    """Runway looks in the order of the embedding index (fg.vision.runway.build_runway_index)."""
    looks = []
    for jp in sorted(root.rglob("*.json")):
        png = jp.with_suffix(".png")
        if png.exists():
            info = json.loads(jp.read_text(encoding="utf-8"))
            looks.append(dict(path=str(png), designer=info.get("designer", ""), show=info.get("show", "")))
    E = None
    if emb.exists():
        d = np.load(emb, allow_pickle=True)
        meta = json.loads(str(d["metadata"]))
        assert len(meta) == len(looks) and all(m["designer"] == l["designer"] and m["show"] == l["show"]
                                               for m, l in zip(meta, looks)), "embedding index out of sync"
        E = d["embeddings"].astype(np.float64)
    return looks, E


def sample_pairs(looks, E, n, rng, used, max_cos=0.95):
    """n within-show pairs, shows weighted by size, no near-duplicates, no pair used twice."""
    by_show = defaultdict(list)
    for i, l in enumerate(looks):
        by_show[(l["designer"], l["show"])].append(i)
    shows = [s for s, ix in by_show.items() if len(ix) >= 4]
    w = np.array([len(by_show[s]) for s in shows], float)
    out, tries = [], 0
    while len(out) < n and tries < 100 * n:
        tries += 1
        s = shows[rng.choice(len(shows), p=w / w.sum())]
        a, b = rng.choice(by_show[s], 2, replace=False)
        key = (min(a, b), max(a, b))
        if key in used or (E is not None and E[a] @ E[b] > max_cos):
            continue
        used.add(key)
        out.append((int(a), int(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--general", type=int, default=180)
    ap.add_argument("--occasion", type=int, default=90, help="pairs asked under two occasions each")
    ap.add_argument("--repeat-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    looks, E = load_looks()
    used = set()
    votes = []
    for x, y in sample_pairs(looks, E, a.general, rng, used):
        votes.append(dict(kind="general", a=x, b=y, occasion=None))
    for x, y in sample_pairs(looks, E, a.occasion, rng, used):
        o1, o2 = rng.choice(len(OCCASIONS), 2, replace=False)
        for o in (o1, o2):
            votes.append(dict(kind="occasion", a=x, b=y, occasion=OCCASIONS[o]))
    for v in votes:                                        # random side for every vote
        if rng.random() < 0.5:
            v["a"], v["b"] = v["b"], v["a"]
    order = list(rng.permutation(len(votes)))
    votes = [votes[i] for i in order]
    for i, v in enumerate(votes):
        v["id"] = f"v{i:04d}"
        v["repeat_of"] = None
    n_rep = int(round(a.repeat_frac * len(votes)))
    src = sorted(rng.choice(len(votes) // 2, n_rep, replace=False))   # originals from the first half
    reps = []
    for j, i in enumerate(src):
        o = votes[i]
        reps.append(dict(kind=o["kind"], a=o["b"], b=o["a"], occasion=o["occasion"],
                         id=f"r{j:04d}", repeat_of=o["id"]))
    for r in reps:                                          # insert somewhere after the original
        pos = {v["id"]: k for k, v in enumerate(votes)}[r["repeat_of"]]
        votes.insert(int(rng.integers(pos + 20 if pos + 20 < len(votes) else len(votes), len(votes) + 1)), r)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for v in votes:
            la, lb = looks[v["a"]], looks[v["b"]]
            f.write(json.dumps(dict(id=v["id"], kind=v["kind"], occasion=v["occasion"], repeat_of=v["repeat_of"],
                                    left=la["path"], right=lb["path"], left_idx=v["a"], right_idx=v["b"],
                                    show=f'{la["designer"]} — {la["show"]}')) + "\n")
    kinds = defaultdict(int)
    for v in votes:
        kinds["repeat" if v["repeat_of"] else v["kind"]] += 1
    print(f"{len(looks)} looks, {len({(l['designer'], l['show']) for l in looks})} shows -> {len(votes)} votes "
          f"{dict(kinds)}; ~{len(votes) * 4 // 60} min at 4 s per vote\nwrote {a.out}")


if __name__ == "__main__":
    main()
