"""
Experiment 6 — mixture of tastes (taste personas)
=================================================

Direct sequel to Exp 4. There we showed each annotator has a distinct taste
vector (own 0.763 > consensus 0.675) and that taste is ~48% shared / 52%
personal. Full personalisation is the ceiling but needs one model per person.
The council's most original proposal (Response A) was a MIXTURE model: a few
latent taste *personas* that most people fall into. This tests it directly.

  1. Fit the 10 per-annotator taste vectors (as Exp 4), cluster them into K
     personas (k-means on the unit vectors).
  2. Fit one persona taste vector per cluster on the POOLED comparisons of its
     members. Route each annotator to their persona; evaluate on their held-out
     votes. If K personas beat the single consensus while using far fewer
     models than full personalisation, taste is low-K structured -- a mixture.
  3. Describe each persona in interpretable terms by correlating its utility
     with the AesRec VLM dimensions (surrey_aes_dims_*.json).

Pure numpy on cached embeddings -- runs anywhere.

    python experiments/taste_mixture.py \
        --emb  data/embeddings/surrey_fashionsiglip.npz \
        --dims data/embeddings/surrey_aes_dims_400.json \
        --out  experiments/out/taste_mixture
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from confound_baseline import fit_logistic, accuracy
from taste_personas import load_annotators, pca_project, design


def kmeans(X, k, seed=0, iters=100, restarts=8):
    """Tiny spherical k-means on unit vectors; returns best labels."""
    best_lab, best_inertia = None, np.inf
    for r in range(restarts):
        rng = np.random.default_rng(seed + r)
        C = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(iters):
            D = ((X[:, None, :] - C[None]) ** 2).sum(-1)
            lab = D.argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j]
                             for j in range(k)])
            if np.allclose(newC, C):
                C = newC
                break
            C = newC
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia, best_lab = inertia, lab
    return best_lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="data/embeddings/surrey_fashionsiglip.npz")
    ap.add_argument("--dims", default="data/embeddings/surrey_aes_dims_400.json")
    ap.add_argument("--surrey", default="data/raw/surrey-aesthetics")
    ap.add_argument("--out", default="experiments/out/taste_mixture")
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    ann = load_annotators(os.path.join(args.surrey, "aesthetic_comparisons"))
    names_ann = list(ann)
    d = np.load(args.emb, allow_pickle=True)
    img_names = list(d["names"])
    E = d["embeddings"].astype(np.float64)
    emb = {n: E[i] for i, n in enumerate(img_names)}
    feat = pca_project(emb, img_names, args.pca)

    rng = np.random.default_rng(args.seed)
    imgs = np.array(sorted(emb)); rng.shuffle(imgs)
    nt = int(len(imgs) * args.test_frac)
    test_imgs, train_imgs = set(imgs[:nt].tolist()), set(imgs[nt:].tolist())

    def split(rows):
        tr = [r for r in rows if r[0] in train_imgs and r[1] in train_imgs]
        te = [r for r in rows if r[0] in test_imgs and r[1] in test_imgs]
        return tr, te

    tr_ann = {k: split(ann[k])[0] for k in names_ann}
    te_ann = {k: split(ann[k])[1] for k in names_ann}
    te_design = {k: design(te_ann[k], feat) for k in names_ann}

    # per-annotator vectors (for clustering) + personalised / consensus baselines
    W = {}
    for k in names_ann:
        Xtr, ytr = design(tr_ann[k], feat)
        W[k] = fit_logistic(Xtr, ytr, l2=1e-2, epochs=500, seed=args.seed)
    personalised = np.mean([accuracy(*te_design[k], W[k]) for k in names_ann])

    Xp = np.vstack([design(tr_ann[k], feat)[0] for k in names_ann])
    yp = np.concatenate([design(tr_ann[k], feat)[1] for k in names_ann])
    w_cons = fit_logistic(Xp, yp, l2=1e-2, epochs=500, seed=args.seed)
    consensus = np.mean([accuracy(*te_design[k], w_cons) for k in names_ann])

    Wn = np.stack([W[k] / (np.linalg.norm(W[k]) + 1e-9) for k in names_ann])

    print(f"baselines: consensus {consensus:.3f} | personalised {personalised:.3f}\n")
    results = {"consensus": float(consensus), "personalised": float(personalised),
               "annotators": names_ann, "by_k": {}}

    best = None
    for K in (2, 3, 4):
        lab = kmeans(Wn, K, seed=args.seed)
        # fit a persona vector on the pooled comparisons of each cluster
        personas = {}
        for j in range(K):
            members = [names_ann[i] for i in range(len(names_ann)) if lab[i] == j]
            if not members:
                continue
            Xc = np.vstack([design(tr_ann[m], feat)[0] for m in members])
            yc = np.concatenate([design(tr_ann[m], feat)[1] for m in members])
            personas[j] = fit_logistic(Xc, yc, l2=1e-2, epochs=500, seed=args.seed)
        # route each annotator to its cluster persona, eval on held-out
        mix = np.mean([accuracy(*te_design[names_ann[i]], personas[lab[i]])
                       for i in range(len(names_ann))])
        clusters = {j: [names_ann[i] for i in range(len(names_ann)) if lab[i] == j]
                    for j in range(K)}
        gain = mix - consensus
        print(f"K={K}: mixture {mix:.3f}  (gain vs consensus {gain:+.3f})  "
              f"clusters { {j: len(v) for j, v in clusters.items()} }")
        results["by_k"][K] = {"mixture_acc": float(mix), "gain": float(gain),
                              "clusters": clusters}
        if best is None or mix > best[1]:
            best = (K, mix, lab, personas, clusters)

    # ---- describe the winning personas via AesRec VLM dimensions ---------- #
    Kb, mixb, lab, personas, clusters = best
    print(f"\nbest K={Kb}: mixture {mixb:.3f} vs consensus {consensus:.3f} "
          f"(+{mixb-consensus:.3f}), {mixb/personalised*100:.0f}% of the "
          f"personalised ceiling with only {Kb} models")
    print("clusters:")
    for j, mem in clusters.items():
        print(f"  persona {j}: {', '.join(mem)}")

    if os.path.exists(args.dims):
        dims = json.load(open(args.dims))
        dim_names = list(next(iter(dims.values())).keys())
        scored = [n for n in dims if n in feat]
        Fs = np.stack([feat[n] for n in scored])
        Dv = {dn: np.array([dims[n][dn] for n in scored]) for dn in dim_names}
        print("\npersona taste described by AesRec dims "
              "(corr of persona utility with each dim):")
        desc = {}
        for j, w in personas.items():
            u = Fs @ w
            corr = {dn: float(np.corrcoef(u, Dv[dn])[0, 1]) for dn in dim_names}
            top = sorted(corr.items(), key=lambda kv: -kv[1])
            desc[j] = corr
            hi = ", ".join(f"{k}(+{v:.2f})" for k, v in top[:3])
            lo = ", ".join(f"{k}({v:.2f})" for k, v in top[-2:])
            print(f"  persona {j}: likes {hi}  |  least {lo}")
        results["persona_dim_corr"] = desc

    results["best_k"] = Kb
    json.dump(results, open(args.out + "_results.json", "w"), indent=2)
    print(f"\nwrote {args.out}_results.json")


if __name__ == "__main__":
    main()
