"""Replace the occasions in an existing pairs file with the richer list in occasions.py, keeping ids
(so the bot's progress survives) and leaving untouched every pair someone has already voted on.

    python experiments/reoccasion.py --pairs experiments/out/people_pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from occasions import contrasting_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="experiments/out/people_pairs.jsonl")
    ap.add_argument("--db", default="experiments/out/vote_bot.sqlite")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pairs)]
    voted = set()
    if os.path.exists(a.db):
        voted = {r[0] for r in sqlite3.connect(a.db).execute("SELECT DISTINCT id FROM votes")}
    rng = np.random.default_rng(a.seed)
    groups = {}
    for r in rows:
        if r["kind"] == "occasion" and not r["repeat_of"]:
            groups.setdefault(frozenset((r["left"], r["right"])), []).append(r)
    new_occ, changed, kept = {}, 0, 0
    for g in groups.values():
        if any(r["id"] in voted for r in g):
            kept += 1
            continue
        occ = contrasting_pair(rng)
        for r, o in zip(g, occ):
            r["occasion"] = o; new_occ[r["id"]] = o
        changed += 1
    for r in rows:
        if r["repeat_of"] in new_occ and r["id"] not in voted:
            r["occasion"] = new_occ[r["repeat_of"]]
    with open(a.pairs, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{changed} occasion pairs re-drawn, {kept} kept (already voted); "
          f"{len(Counter(r['occasion'] for r in rows if r['occasion']))} distinct occasions now")


if __name__ == "__main__":
    main()
