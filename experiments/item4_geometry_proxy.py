"""
Item 4 (proxy) — does explicit body/garment geometry recover the silhouette gap?

FashionSigLIP barely encodes silhouette (held-out R² ~ 0.01) and wearability
(< 0). The proper test fuses a learned pose embedding; as a zero-cost proxy we
use Surrey's own factorial labels — body shape (s), top (t), bottom (b) from the
config table — as an explicit geometry feature, and ask two things on the same
image-disjoint protocol:

  (A) taste critic: does frozen ⊕ geometry beat the 0.684 frozen-only critic?
  (B) silhouette/wearability: does frozen ⊕ geometry (or geometry alone) decode
      the VLM silhouette/wearability scores better than frozen's 0.01 / −0.29?

A positive (A)/(B) means the gap is partly a missing-geometry artefact and a real
pose embedding should help; a null means the gap is deeper. Pure numpy.

    python experiments/item4_geometry_proxy.py
"""
from __future__ import annotations

import json
import os

import numpy as np

from confound_baseline import load_comparisons, fit_logistic, accuracy
from taste_personas import design
from rich_concept_probe import ridge_r2, pca

SURREY = "data/raw/surrey-aesthetics"
EMB = "data/embeddings/surrey_fashionsiglip.npz"
DIMS = "data/embeddings/surrey_aes_dims_400.json"


def load_config_factors(path):
    """config_state_table.txt: config -> (s,t,b)."""
    cfg = {}
    for i, line in enumerate(open(path)):
        p = line.split()
        if i == 0 or len(p) < 4:
            continue
        cfg[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    return cfg


def onehot(val, universe):
    return np.array([1.0 if val == u else 0.0 for u in universe])


def main():
    rows, _ = load_comparisons(SURREY)
    d = np.load(EMB, allow_pickle=True)
    E = d["embeddings"].astype(np.float64)
    names = list(d["names"])
    emb = {n: E[i] for i, n in enumerate(names)}

    cfg = load_config_factors(os.path.join(SURREY, "config_state_table.txt"))
    S = sorted({cfg[c][0] for c in cfg}); T = sorted({cfg[c][1] for c in cfg})
    B = sorted({cfg[c][2] for c in cfg})
    def geo(n):
        c = n.split("_")[0]
        s, t, b = cfg.get(c, (0, 0, 0))
        return np.concatenate([onehot(s, S), onehot(t, T), onehot(b, B)])
    geom = {n: geo(n) for n in emb}
    print(f"geometry feature: shape{len(S)} + top{len(T)} + bottom{len(B)} "
          f"= {len(S)+len(T)+len(B)}-d one-hot")

    # frozen PCA-128, z-scored
    mu, comps = pca(emb, list(emb), 128)
    P = {n: comps @ (emb[n] - mu) for n in emb}
    Pm = np.stack(list(P.values())); z_mu, z_sd = Pm.mean(0), Pm.std(0) + 1e-8
    frozen = {n: (P[n] - z_mu) / z_sd for n in emb}
    fused = {n: np.concatenate([frozen[n], geom[n]]) for n in emb}

    # ---- (A) taste critic: image-disjoint ----
    rng = np.random.default_rng(0)
    imgs = np.array(sorted(emb)); rng.shuffle(imgs)
    nt = int(len(imgs) * 0.2); test = set(imgs[:nt]); train = set(imgs[nt:])
    def crit(feat):
        tr = [r for r in rows if r[0] in train and r[1] in train]
        te = [r for r in rows if r[0] in test and r[1] in test]
        Xtr, ytr = design(tr, feat); Xte, yte = design(te, feat)
        w = fit_logistic(Xtr, ytr, l2=1e-2, epochs=500)
        return accuracy(Xte, yte, w)
    a_frozen = crit(frozen); a_fused = crit(fused); a_geo = crit(geom)
    print("\n(A) taste critic (image-disjoint):")
    print(f"  frozen only        : {a_frozen:.3f}  (paper 0.684)")
    print(f"  frozen + geometry  : {a_fused:.3f}")
    print(f"  geometry only      : {a_geo:.3f}")

    # ---- (B) silhouette / wearability decodability (400 scored imgs) ----
    rB = {}
    if os.path.exists(DIMS):
        dims = json.load(open(DIMS))
        scored = [n for n in dims if n in emb]
        rng2 = np.random.default_rng(1); order = rng2.permutation(len(scored))
        nts = int(len(scored) * 0.2)
        te_i = set(order[:nts].tolist());
        tr_names = [scored[i] for i in range(len(scored)) if i not in te_i]
        te_names = [scored[i] for i in range(len(scored)) if i in te_i]
        def probe(featmap, dim):
            Xtr = np.stack([featmap[n] for n in tr_names])
            Xte = np.stack([featmap[n] for n in te_names])
            ytr = np.array([dims[n][dim] for n in tr_names])
            yte = np.array([dims[n][dim] for n in te_names])
            return ridge_r2(Xtr, ytr, Xte, yte, lam=10.0)
        print("\n(B) held-out R^2 decoding VLM dimension:")
        print(f"  {'dim':12s} {'frozen':>8s} {'frozen+geo':>11s} {'geo only':>9s}")
        for dim in ("silhouette", "wearability", "visual_harmony"):
            rf = probe(frozen, dim); rfg = probe(fused, dim); rg = probe(geom, dim)
            rB[dim] = {"frozen": rf, "fused": rfg, "geo": rg}
            print(f"  {dim:12s} {rf:8.3f} {rfg:11.3f} {rg:9.3f}")

    out = {"taste_critic": {"frozen": a_frozen, "fused": a_fused, "geo": a_geo},
           "dim_r2": rB}
    os.makedirs("experiments/out", exist_ok=True)
    json.dump(out, open("experiments/out/item4_geometry_proxy_results.json", "w"), indent=2)
    print("\nwrote experiments/out/item4_geometry_proxy_results.json")


if __name__ == "__main__":
    main()
