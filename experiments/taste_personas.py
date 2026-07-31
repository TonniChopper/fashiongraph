"""
Experiment 4 — taste is not a score, it is a distribution
=========================================================

The innovative one. Every fashion "aesthetic scorer" in the literature collapses
human judgment to a single number by averaging annotators. But Surrey ships the
raw per-annotator votes: 10 fashion-followers, ~7,000 pairwise comparisons each,
who agree with each other only ~61% of the time. That disagreement is not noise
to average away -- it is the structure of taste. Nobody models it.

We model taste as a DISTRIBUTION over people on frozen FashionSigLIP features:

  1. PERSONAL taste vectors. Fit a separate Bradley-Terry taste direction w_k for
     each annotator. Cross-test (train on annotator i, predict annotator j) ->
     a 10x10 matrix. If the diagonal (your own taste) beats the off-diagonal
     (someone else's taste applied to you), individual taste is real and
     learnable -- personalisation beats consensus.

  2. CONSENSUS vs IDIOSYNCRASY. Stack the 10 taste vectors and PCA them. PC1 is
     the shared "consensus taste" axis; the residual is personal taste. The PC1
     variance fraction quantifies how much of fashion taste is universal vs
     personal -- a number the field has never put down.

  3. CONTROVERSY prediction. For pairs judged by several annotators, can frozen
     features predict WHETHER the panel will split (a polarising look) vs agree?
     A "polarising-outfit detector" is a capability no aesthetic scorer has.

All on cached embeddings + numpy -- no model, no GPU. Prereq: embed_surrey.py.

    python experiments/taste_personas.py \
        --emb data/embeddings/surrey_fashionsiglip.npz \
        --out experiments/out/taste_personas
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from confound_baseline import fit_logistic, accuracy


def load_annotators(comp_dir):
    """Return {annotator_name: [(a,b,winner), ...]} for the 10 sets."""
    ann = {}
    for f in sorted(glob.glob(os.path.join(comp_dir, "aesthetic_[0-9]*.txt"))):
        rows = []
        for line in open(f):
            p = line.split()
            if len(p) >= 3:
                a, b, w = p[0], p[1], p[2]
                rows.append((a, b, a if w == "1" else b))
        ann[os.path.basename(f)[:-4]] = rows
    return ann


def pca_project(emb, names, k):
    X = np.stack([emb[n] for n in names])
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    comps = Vt[:k]
    P = (X - mu) @ comps.T
    z_mu, z_sd = P.mean(0), P.std(0) + 1e-8
    return {n: (P[i] - z_mu) / z_sd for i, n in enumerate(names)}


def design(rows, feat):
    X, y = [], []
    for a, b, win in rows:
        if a in feat and b in feat:
            X.append(feat[a] - feat[b])
            y.append(1 if win == a else 0)
    return np.asarray(X), np.asarray(y, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="data/embeddings/surrey_fashionsiglip.npz")
    ap.add_argument("--surrey", default="data/raw/surrey-aesthetics")
    ap.add_argument("--out", default="experiments/out/taste_personas")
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
    print(f"{len(names_ann)} annotators, {len(emb)} images, PCA-{args.pca}")

    # shared image-disjoint split
    rng = np.random.default_rng(args.seed)
    imgs = np.array(sorted(emb)); rng.shuffle(imgs)
    nt = int(len(imgs) * args.test_frac)
    test_imgs, train_imgs = set(imgs[:nt].tolist()), set(imgs[nt:].tolist())

    def split(rows):
        tr = [r for r in rows if r[0] in train_imgs and r[1] in train_imgs]
        te = [r for r in rows if r[0] in test_imgs and r[1] in test_imgs]
        return tr, te

    # ---- 1. per-annotator taste vectors + cross matrix ------------------- #
    W, tests = {}, {}
    for k in names_ann:
        tr, te = split(ann[k])
        Xtr, ytr = design(tr, feat)
        W[k] = fit_logistic(Xtr, ytr, l2=1e-2, epochs=500, seed=args.seed)
        tests[k] = design(te, feat)

    M = np.zeros((len(names_ann), len(names_ann)))
    for i, ki in enumerate(names_ann):
        for j, kj in enumerate(names_ann):
            Xte, yte = tests[kj]
            M[i, j] = accuracy(Xte, yte, W[ki])

    diag = np.diag(M).mean()
    off = M[~np.eye(len(names_ann), dtype=bool)].mean()

    # consensus model (pooled)
    pooled = [r for k in names_ann for r in split(ann[k])[0]]
    Xp, yp = design(pooled, feat)
    w_cons = fit_logistic(Xp, yp, l2=1e-2, epochs=500, seed=args.seed)
    cons_on_own = np.mean([accuracy(*tests[k], w_cons) for k in names_ann])
    pers_gain = diag - cons_on_own

    print("\n== 1. personal taste vectors ==")
    print(f"  personalised (own taste, diagonal) : {diag:.3f}")
    print(f"  cross-taste (someone else's, off)  : {off:.3f}")
    print(f"  consensus model on each annotator  : {cons_on_own:.3f}")
    print(f"  personalisation gain (diag-cons)   : {pers_gain:+.3f}")

    # ---- 2. consensus vs idiosyncrasy (geometry of taste vectors) -------- #
    Wn = np.stack([W[k] / (np.linalg.norm(W[k]) + 1e-9) for k in names_ann])
    cos = Wn @ Wn.T
    off_cos = cos[~np.eye(len(names_ann), dtype=bool)].mean()
    Um, Sm, Vm = np.linalg.svd(Wn - Wn.mean(0), full_matrices=False)
    var = (Sm ** 2) / (Sm ** 2).sum()
    # fraction of taste-vector energy on the shared mean direction
    mean_dir = Wn.mean(0); mean_dir /= np.linalg.norm(mean_dir) + 1e-9
    shared_frac = float(np.mean([(Wn[i] @ mean_dir) ** 2 for i in range(len(Wn))]))

    print("\n== 2. consensus vs personal ==")
    print(f"  mean pairwise cosine of taste vectors : {off_cos:.3f}")
    print(f"  energy on shared consensus direction  : {shared_frac:.3f}")
    print(f"  -> {shared_frac*100:.0f}% of each taste is the shared axis, "
          f"{(1-shared_frac)*100:.0f}% personal")
    # most/least similar annotator pair
    tri = [(cos[i, j], names_ann[i], names_ann[j])
           for i in range(len(names_ann)) for j in range(i+1, len(names_ann))]
    tri.sort()
    print(f"  most-similar pair : {tri[-1][1]},{tri[-1][2]}  cos={tri[-1][0]:.2f}")
    print(f"  most-different    : {tri[0][1]},{tri[0][2]}  cos={tri[0][0]:.2f}")

    # ---- 3. controversy prediction --------------------------------------- #
    # Hypothesis: a pair splits the panel when the two looks are a near-tie in
    # consensus taste. Predict "contested" from the consensus-utility margin
    # (and embedding distance). AUC is used -> robust to class imbalance.
    def auc(scores, labels):
        order = np.argsort(scores)
        r = np.empty(len(scores)); r[order] = np.arange(1, len(scores) + 1)
        pos = labels == 1
        n_pos, n_neg = pos.sum(), (~pos).sum()
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    votes = defaultdict(list)
    for k in names_ann:
        for a, b, win in ann[k]:
            votes[tuple(sorted((a, b)))].append(win)
    multi = {p: v for p, v in votes.items() if len(v) >= 3}
    margin, edist, yc = [], [], []
    for (a, b), v in multi.items():
        if a not in feat or b not in feat:
            continue
        top = max(v.count(a), v.count(b))
        yc.append(1 if (top / len(v)) < 0.7 else 0)      # panel splits
        margin.append(abs(float((feat[a] - feat[b]) @ w_cons)))  # taste-tie margin
        edist.append(float(np.linalg.norm(feat[a] - feat[b])))
    margin, edist, yc = np.array(margin), np.array(edist), np.array(yc, float)
    # smaller consensus margin -> more contested, so score on (-margin)
    auc_margin = auc(-margin, yc)
    auc_edist = auc(-edist, yc)
    print("\n== 3. controversy (polarising-look) prediction ==")
    print(f"  pairs judged by >=3 annotators : {len(yc)}  "
          f"(contested rate {yc.mean():.2f})")
    print(f"  AUC from consensus-taste margin : {auc_margin:.3f}  (0.5 = chance)")
    print(f"  AUC from embedding distance     : {auc_edist:.3f}")
    print("  -> near-ties in consensus taste ARE the polarising looks"
          if auc_margin > 0.55 else
          "  -> controversy not readable from taste-distance alone")
    acc_c, base = auc_margin, 0.5

    results = {
        "personalised_own": diag, "cross_taste_off": off,
        "consensus_on_own": cons_on_own, "personalisation_gain": pers_gain,
        "mean_cosine_taste_vectors": off_cos,
        "shared_consensus_energy_fraction": shared_frac,
        "cross_matrix": M.tolist(), "annotators": names_ann,
        "controversy_auc_margin": auc_margin, "controversy_auc_edist": auc_edist,
        "n_multi_judged": int(len(yc)), "contested_rate": float(yc.mean()),
    }
    json.dump(results, open(args.out + "_results.json", "w"), indent=2)
    print(f"\nwrote {args.out}_results.json")


if __name__ == "__main__":
    main()
