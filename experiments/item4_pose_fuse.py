"""
Item 4 (evaluation) — does a pose embedding recover the silhouette gap?

Fuses a pose/body-geometry embedding (embed_pose.py -> surrey_pose.npz) with the
frozen 768-d FashionSigLIP features and re-tests, on the same protocol as the
paper:

  (A) taste critic (image-disjoint): does frozen ⊕ pose beat the 0.684 critic?
  (B) silhouette / wearability decodability (20-fold CV R²): does frozen ⊕ pose
      lift the near-zero silhouette/wearability R² of the frozen encoder?

Success criterion. FashionSigLIP alone gives silhouette R² ≈ 0.11 ± 0.27 (i.e. ≈0
with large variance). A *meaningful* result is a fused silhouette R² whose CV mean
clears ~0.30 with a std well below the mean (so the CI excludes the frozen band),
and/or any taste-critic lift above 0.684 that holds under bootstrap. A null (pose
adds nothing) is itself informative: the gap is not a missing-geometry artefact.

Pure numpy once the embeddings exist.

    python experiments/item4_pose_fuse.py \
        --emb  data/embeddings/surrey_fashionsiglip.npz \
        --pose data/embeddings/surrey_pose.npz \
        --dims data/embeddings/surrey_aes_dims_400.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from confound_baseline import load_comparisons, fit_logistic, accuracy
from taste_personas import design
from rich_concept_probe import ridge_r2, pca


def zdict(mat, names):
    mu, sd = mat.mean(0), mat.std(0) + 1e-8
    return {n: (mat[i] - mu) / sd for i, n in enumerate(names)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="data/embeddings/surrey_fashionsiglip.npz")
    ap.add_argument("--pose", default="data/embeddings/surrey_pose.npz")
    ap.add_argument("--dims", default="data/embeddings/surrey_aes_dims_400.json")
    ap.add_argument("--surrey", default="data/raw/surrey-aesthetics")
    ap.add_argument("--out", default="experiments/out/item4_pose_fuse")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if not os.path.exists(args.pose):
        raise SystemExit(f"missing {args.pose} — run embed_pose.py first")

    rows, _ = load_comparisons(args.surrey)
    d = np.load(args.emb, allow_pickle=True)
    E = d["embeddings"].astype(np.float64); names = list(d["names"])
    emb = {n: E[i] for i, n in enumerate(names)}
    pz = np.load(args.pose, allow_pickle=True)
    Pe = pz["embeddings"].astype(np.float64); pnames = list(pz["names"])
    pose = {n: Pe[i] for i, n in enumerate(pnames)}
    common = [n for n in names if n in pose]
    print(f"{len(common)} images with both embeddings; pose dim {Pe.shape[1]}")

    mu, comps = pca(emb, common, 64)
    frozen = {n: comps @ (emb[n] - mu) for n in common}
    frozen = zdict(np.stack([frozen[n] for n in common]), common)
    posez = zdict(np.stack([pose[n] for n in common]), common)
    fused = {n: np.concatenate([frozen[n], posez[n]]) for n in common}
    poseonly = {n: posez[n] for n in common}

    # (A) taste critic, image-disjoint
    rng = np.random.default_rng(0); ci = np.array(sorted(common)); rng.shuffle(ci)
    nt = int(len(ci) * 0.2); test = set(ci[:nt]); train = set(ci[nt:])
    def crit(feat):
        tr = [r for r in rows if r[0] in train and r[1] in train and r[0] in feat and r[1] in feat]
        te = [r for r in rows if r[0] in test and r[1] in test and r[0] in feat and r[1] in feat]
        Xtr, ytr = design(tr, feat); Xte, yte = design(te, feat)
        return accuracy(Xte, yte, fit_logistic(Xtr, ytr, l2=1e-2, epochs=500))
    aF, aFP, aP = crit(frozen), crit(fused), crit(poseonly)
    print("\n(A) taste critic (image-disjoint):")
    print(f"  frozen        {aF:.3f}   frozen+pose {aFP:.3f}   pose only {aP:.3f}")

    # (B) 20-fold CV R^2 for silhouette / wearability / harmony
    rB = {}
    if os.path.exists(args.dims):
        dims = json.load(open(args.dims))
        scored = [n for n in common if n in dims]
        def cv(featmap, dim):
            r = []
            for s in range(20):
                rng2 = np.random.default_rng(s); o = rng2.permutation(len(scored))
                k = int(len(scored)*0.2); te = set(o[:k].tolist())
                tr = [scored[i] for i in range(len(scored)) if i not in te]
                ten = [scored[i] for i in range(len(scored)) if i in te]
                Xtr = np.stack([featmap[n] for n in tr]); Xte = np.stack([featmap[n] for n in ten])
                ytr = np.array([dims[n][dim] for n in tr]); yte = np.array([dims[n][dim] for n in ten])
                r.append(ridge_r2(Xtr, ytr, Xte, yte, lam=10.0))
            return float(np.mean(r)), float(np.std(r))
        print("\n(B) CV R^2 (mean ± std):  dim / frozen / frozen+pose / pose-only")
        for dim in ("silhouette", "wearability", "visual_harmony"):
            rf = cv(frozen, dim); rfp = cv(fused, dim); rp = cv(poseonly, dim)
            rB[dim] = {"frozen": rf, "fused": rfp, "pose": rp}
            print(f"  {dim:14s} {rf[0]:+.3f}±{rf[1]:.2f}  {rfp[0]:+.3f}±{rfp[1]:.2f}  "
                  f"{rp[0]:+.3f}±{rp[1]:.2f}")

    json.dump({"taste_critic": {"frozen": aF, "fused": aFP, "pose": aP}, "cv_r2": rB},
              open(args.out + "_results.json", "w"), indent=2)
    print(f"\nwrote {args.out}_results.json")


if __name__ == "__main__":
    main()
