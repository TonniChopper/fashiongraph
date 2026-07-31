"""
Experiment 5 (step 2) — rich concept probe on professional aesthetic dimensions
================================================================================

The richer probe promised in Exp 2.5. Instead of zero-shot text-concept axes
(which explained ~24% of the frozen taste signal), we use the AesRec professional
taxonomy scored per image by a VLM (score_aesthetic_dims.py). Three questions,
all on the SAME image-disjoint split / seed as Exp 1-2:

  (a) TASTE FROM NAMED DIMENSIONS. Fit the Bradley-Terry head on the 8 VLM
      dimension scores. How close to the opaque 0.684 full-frozen critic do 8
      *professional, named* axes get? (compare to zero-shot concepts' 0.599)
  (b) WHICH DIMENSION IS TASTE. Per-dimension univariate accuracy + signed
      weight -> which of silhouette / colour / harmony / craftsmanship … drives
      "better."
  (c) ARE THE DIMENSIONS IN THE FROZEN SPACE. Ridge-probe each VLM dimension
      from frozen FashionSigLIP features (held-out R^2) -> is the professional
      taxonomy linearly encoded in the representation, or does it add outside
      information?

Prereqs: surrey_fashionsiglip.npz (embed_surrey.py) and surrey_aes_dims.json
(score_aesthetic_dims.py). Pure numpy.

    python experiments/rich_concept_probe.py \
        --emb  data/embeddings/surrey_fashionsiglip.npz \
        --dims data/embeddings/surrey_aes_dims.json \
        --out  experiments/out/rich_concept_probe
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from confound_baseline import load_comparisons, fit_logistic, accuracy, design

CONFOUND_FLOOR = 0.573
ZEROSHOT_CONCEPTS = 0.599
FROZEN_FULL = 0.684
HUMAN_CEILING = 0.732


def pca(emb, names, k):
    X = np.stack([emb[n] for n in names]); mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k]


def ridge_r2(Xtr, ytr, Xte, yte, lam=10.0):
    """Held-out R^2 with intercept + train standardisation (no penalty on bias)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    Ztr = np.hstack([Ztr, np.ones((len(Ztr), 1))])
    Zte = np.hstack([Zte, np.ones((len(Zte), 1))])
    d = Ztr.shape[1]
    R = lam * np.eye(d); R[-1, -1] = 0.0            # don't regularise intercept
    w = np.linalg.solve(Ztr.T @ Ztr + R, Ztr.T @ ytr)
    pred = Zte @ w
    ss_res = ((yte - pred) ** 2).sum()
    ss_tot = ((yte - yte.mean()) ** 2).sum() + 1e-9
    return 1 - ss_res / ss_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="data/embeddings/surrey_fashionsiglip.npz")
    ap.add_argument("--dims", default="data/embeddings/surrey_aes_dims.json")
    ap.add_argument("--out", default="experiments/out/rich_concept_probe")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if not os.path.exists(args.dims):
        raise SystemExit(f"missing {args.dims} — run score_aesthetic_dims.py first")

    rows, _ = load_comparisons("data/raw/surrey-aesthetics")
    dims = json.load(open(args.dims))
    dim_names = list(next(iter(dims.values())).keys())
    scored = set(dims)
    rows = [r for r in rows if r[0] in scored and r[1] in scored]
    feat = {n: np.array([dims[n][d] for d in dim_names], float) for n in dims}
    print(f"{len(dims)} images scored on {len(dim_names)} dims; "
          f"{len(rows)} usable comparisons")

    d = np.load(args.emb, allow_pickle=True)
    E = d["embeddings"].astype(np.float64)
    emb = {n: E[i] for i, n in enumerate(list(d["names"]))}

    rng = np.random.default_rng(args.seed)
    imgs = np.array(sorted(scored)); rng.shuffle(imgs)
    nt = int(len(imgs) * args.test_frac)
    test_imgs, train_imgs = set(imgs[:nt].tolist()), set(imgs[nt:].tolist())
    tr = [r for r in rows if r[0] in train_imgs and r[1] in train_imgs]
    te = [r for r in rows if r[0] in test_imgs and r[1] in test_imgs]

    # (a)+(b) BT head on the 8 professional dimensions
    F = np.stack([feat[i] for i in train_imgs if i in feat])
    mu, sd = F.mean(0), F.std(0) + 1e-8
    Xtr, ytr = design(tr, feat, mu, sd)
    Xte, yte = design(te, feat, mu, sd)
    w = fit_logistic(Xtr, ytr, l2=1e-2, epochs=500, seed=args.seed)
    acc_dims = accuracy(Xte, yte, w)
    uni = {}
    for j, name in enumerate(dim_names):
        wj = np.zeros(len(dim_names)); wj[j] = 1.0
        a = accuracy(Xte, yte, wj)
        uni[name] = {"acc": max(a, 1 - a), "weight": float(w[j])}
    ranked = sorted(uni.items(), key=lambda kv: -kv[1]["acc"])

    explained = (acc_dims - CONFOUND_FLOOR) / max(1e-9, FROZEN_FULL - CONFOUND_FLOOR)
    print("\n== (a) taste from 8 professional dimensions (image-disjoint) ==")
    print(f"  confound floor         : {CONFOUND_FLOOR:.3f}")
    print(f"  zero-shot concepts     : {ZEROSHOT_CONCEPTS:.3f}")
    print(f"  AesRec 8 dims (BT head): {acc_dims:.3f}")
    print(f"  full frozen (Exp 2)    : {FROZEN_FULL:.3f}")
    print(f"  human agreement        : {HUMAN_CEILING:.3f}")
    print(f"  -> 8 named dims explain {explained*100:.0f}% of the frozen signal "
          f"above confounds")
    print("\n== (b) which dimension is taste ==")
    for n, s in ranked:
        print(f"    {n:20s} acc {s['acc']:.3f}  w={s['weight']:+.2f}")

    # (c) are the dimensions linearly in the frozen space? ridge probe, R^2
    mu_p, comps = pca(emb, list(emb), 64)
    P = {n: comps @ (emb[n] - mu_p) for n in emb}
    Xtr_e = np.stack([P[i] for i in train_imgs if i in P])
    Xte_e = np.stack([P[i] for i in test_imgs if i in P])
    r2 = {}
    print("\n== (c) is each dimension linearly encoded in frozen FashionSigLIP? ==")
    for j, name in enumerate(dim_names):
        ytr_d = np.array([dims[i][name] for i in train_imgs if i in P])
        yte_d = np.array([dims[i][name] for i in test_imgs if i in P])
        r2[name] = float(ridge_r2(Xtr_e, ytr_d, Xte_e, yte_d, lam=10.0))
        print(f"    {name:20s} R^2 {r2[name]:+.3f}")

    json.dump({
        "confound_floor": CONFOUND_FLOOR, "zeroshot_concepts": ZEROSHOT_CONCEPTS,
        "frozen_full": FROZEN_FULL, "human_ceiling": HUMAN_CEILING,
        "dims_head_accuracy": acc_dims, "fraction_frozen_explained": explained,
        "per_dimension": uni, "dimension_r2_from_frozen": r2,
        "n_images_scored": len(dims), "dims": dim_names,
    }, open(args.out + "_results.json", "w"), indent=2)
    print(f"\nwrote {args.out}_results.json")


if __name__ == "__main__":
    main()
