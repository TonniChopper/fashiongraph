"""
Item 7 (TAD66K half) — does the confound floor generalise outside fashion?

On Surrey, low-level photo confounds barely beat chance (0.573): fashion
preference is semantic, not production value. General-photo aesthetics should be
different — there the photograph *is* the object, so production value is part of
the target. We test that contrast on TAD66K (66k general images, 1–10 aesthetic
scores): fit the same low-level confound vector to the aesthetic score and read
held-out R² and Spearman. Higher here than in fashion sharpens the fashion claim.

Reads a sample straight from the local TAD66K.zip in memory (no extraction).

    python experiments/item7_tad66k.py --n 1200
"""
from __future__ import annotations

import argparse
import io
import json
import os
import zipfile

import numpy as np
from PIL import Image

from confound_baseline import image_features, FEATURE_NAMES
from rich_concept_probe import ridge_r2

ZIP = "data/raw/tad66k/TAD66K.zip"
CSV = "/tmp/tadlabels/labels/merge/test.csv"


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    return float((ra @ rb) / (np.sqrt((ra @ ra) * (rb @ rb)) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--out", default="experiments/out/item7_tad66k")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    rows = [l.strip().split(",") for l in open(CSV)][1:]
    rng = np.random.default_rng(0); rng.shuffle(rows)

    zf = zipfile.ZipFile(ZIP)
    names_in_zip = set(zf.namelist())
    X, y = [], []
    for img, score in rows:
        if len(X) >= args.n:
            break
        if img not in names_in_zip:
            continue
        try:
            b = zf.read(img)
            X.append(image_features(io.BytesIO(b)))
            y.append(float(score))
        except Exception:
            continue
    X = np.asarray(X); y = np.asarray(y)
    print(f"TAD66K: {len(y)} images scored, aesthetic range {y.min():.1f}–{y.max():.1f}")

    # held-out confound -> aesthetic score
    rng2 = np.random.default_rng(1); o = rng2.permutation(len(y)); nt = int(len(y) * 0.2)
    te, tr = o[:nt], o[nt:]
    r2 = ridge_r2(X[tr], y[tr], X[te], y[te], lam=10.0)
    # Spearman of a fitted linear predictor
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Ztr = np.hstack([(X[tr]-mu)/sd, np.ones((len(tr), 1))])
    Zte = np.hstack([(X[te]-mu)/sd, np.ones((len(te), 1))])
    w = np.linalg.solve(Ztr.T@Ztr + 10*np.eye(Ztr.shape[1]), Ztr.T@y[tr])
    rho = spearman(Zte@w, y[te])

    print(f"\nconfound -> aesthetic score:")
    print(f"  held-out R^2      : {r2:+.3f}")
    print(f"  Spearman rho      : {rho:+.3f}")
    print(f"\nContrast: on Surrey FASHION, confounds barely beat chance on pairwise")
    print(f"preference (0.573 vs 0.537). If R^2/rho here are clearly higher, low-level")
    print(f"production value explains general-photo aesthetics far more than fashion taste,")
    print(f"which sharpens the paper's 'semantic, not lighting' claim for fashion.")

    json.dump({"n": int(len(y)), "confound_r2": r2, "confound_spearman": rho,
               "features": FEATURE_NAMES},
              open(args.out + "_results.json", "w"), indent=2)
    print(f"\nwrote {args.out}_results.json")


if __name__ == "__main__":
    main()
