"""
Street vs runway: does the street (RichWear, wear.jp 2017–2020) follow the runway a year later?

All 344 styling detectors (techniques, garment details, styling moves) are applied to the RichWear photos
and to the Vogue runway archive. The downloaded part of RichWear is clumped in a few months, so street
change is measured only between the same months of consecutive years (Oct 17→Oct 18, Mar–Apr 17→Apr 18,
Dec 18→Dec 19, Jan 19→Jan 20): season is held fixed.

For every comparison, across the 344 detectors (Spearman, then averaged over comparisons):
  lag   runway change one year earlier   vs street change   (runway leads street — "trickle-down")
  same  runway change in the same years  vs street change
  lead  runway change one year later     vs street change   (street leads runway)
Null: the same statistic with detector labels permuted (2000 times).

Also writes the street prevalence per detector and year into the KG table technique_trend
(house "street (wear.jp)", source "vision:styling:richwear") with --write-kg.

    python experiments/street_trends.py [--write-kg] [--women-only]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys

import numpy as np

sys.path.insert(0, ".")
from fg.vision.styling import StylingDetector  # noqa: E402

OUT = "experiments/out/street_trends_results.json"
SOURCE = "vision:styling:richwear"
HOUSE = "street (wear.jp)"
COMPARISONS = [  # (label, months before, months after, year before)
    ("Mar-Apr 2017 -> Apr 2018", ["201703", "201704"], ["201804"], 2017),
    ("Oct 2017 -> Oct 2018", ["201710"], ["201810"], 2017),
    ("Dec 2018 -> Dec 2019", ["201812"], ["201912"], 2018),
    ("Jan 2019 -> Jan 2020", ["201901"], ["202001"], 2019),
]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-kg", action="store_true")
    ap.add_argument("--women-only", action="store_true")
    a = ap.parse_args()
    det = StylingDetector.load()
    z = np.load("data/embeddings/richwear_fashionsiglip.npz")
    names = [str(n) for n in z["names"]]
    E = z["embeddings"].astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    T = z["gender_text"].astype(np.float64); T /= np.linalg.norm(T, axis=1, keepdims=True)
    woman = E @ (T[1] - T[0]) > 0
    month = np.array([re.search(r"(\d{6})\d*_", n).group(1) for n in names])
    keep = woman if a.women_only else np.ones(len(names), bool)
    Ps = det.proba(E)
    print(f"RichWear: {keep.sum()} photos ({woman.mean():.0%} read as women)")

    d = np.load("data/embeddings/runway_archive_fashionsiglip.npz", allow_pickle=True)
    meta = json.loads(str(d["metadata"]))
    Yr = np.array([m.get("year", -1) for m in meta])
    want = np.isin(Yr, np.arange(2015, 2022))
    Pr = np.zeros((len(meta), len(det.keys)), np.float32)
    idx = np.flatnonzero(want)
    for s in range(0, len(idx), 4096):
        Pr[idx[s:s + 4096]] = det.proba(d["embeddings"][idx[s:s + 4096]])
    runway = {y: Pr[Yr == y].mean(0) for y in range(2015, 2022)}

    def street(months):
        m = keep & np.isin(month, months)
        return Ps[m].mean(0), int(m.sum())

    rng = np.random.default_rng(0)
    res = dict(comparisons={}, n_detectors=len(det.keys))
    stats = {k: [] for k in ("lag", "same", "lead")}
    nulls = {k: [] for k in stats}
    for label, before, after, y in COMPARISONS:
        s0, n0 = street(before); s1, n1 = street(after)
        ds = s1 - s0
        dr = {"lag": runway[y] - runway[y - 1], "same": runway[y + 1] - runway[y], "lead": runway[y + 2] - runway[y + 1]}
        row = dict(n_before=n0, n_after=n1)
        for k, v in dr.items():
            row[k] = round(spearman(v, ds), 3)
            stats[k].append(row[k])
            nulls[k].append([spearman(rng.permutation(v), ds) for _ in range(2000)])
        top = np.argsort(-ds)[:5]; bot = np.argsort(ds)[:5]
        row["street_up"] = [det.keys[j] for j in top]; row["street_down"] = [det.keys[j] for j in bot]
        res["comparisons"][label] = row
        print(f"  {label:26s} n {n0}->{n1}  lag {row['lag']:+.3f}  same {row['same']:+.3f}  lead {row['lead']:+.3f}"
              f"   up: {', '.join(row['street_up'][:3])}")
    res["summary"] = {}
    for k in stats:
        m = float(np.mean(stats[k])); null = np.mean(np.array(nulls[k]), axis=0)
        p = float((np.abs(null) >= abs(m)).mean())
        res["summary"][k] = dict(mean_spearman=round(m, 3), p_perm=round(p, 4))
        print(f"  mean over comparisons: {k:5s} ρ {m:+.3f}  (permutation p = {p:.4f})")

    # street vs runway level: which detectors are street-heavy vs runway-heavy (2017–2019 pooled)
    street_all = Ps[keep & np.isin(month, [m for c in COMPARISONS for m in c[1] + c[2]])].mean(0)
    rw_all = np.mean([runway[y] for y in (2017, 2018, 2019)], axis=0)
    ratio = np.log((street_all + 1e-3) / (rw_all + 1e-3))
    kinds = det.kinds
    res["street_heavy"] = [(det.keys[j], round(float(ratio[j]), 2)) for j in np.argsort(-ratio) if kinds[j] != "detail"][:10]
    res["runway_heavy"] = [(det.keys[j], round(float(ratio[j]), 2)) for j in np.argsort(ratio) if kinds[j] != "detail"][:10]
    print("  street-heavy (techniques/moves):", ", ".join(k for k, _ in res["street_heavy"]))
    print("  runway-heavy (techniques/moves):", ", ".join(k for k, _ in res["runway_heavy"]))

    if a.write_kg:
        from fg.kg.store import _default_db_path
        rows = []
        for y in (2017, 2018, 2019):
            m = keep & (np.char.startswith(month.astype(str), str(y)))
            if m.sum() >= 200:
                s = Ps[m].mean(0)
                rows += [(det.keys[j], HOUSE, y, float(s[j]), int(m.sum()), SOURCE) for j in range(len(det.keys))]
        con = sqlite3.connect(_default_db_path())
        con.execute("DELETE FROM technique_trend WHERE source = ?", (SOURCE,))
        con.executemany("INSERT OR REPLACE INTO technique_trend VALUES (?,?,?,?,?,?)", rows)
        con.commit(); con.close()
        print(f"KG: {len(rows)} technique_trend rows for '{HOUSE}' (yearly; season mix differs by year)")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = OUT.replace(".json", "_women.json") if a.women_only else OUT
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
