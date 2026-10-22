"""Designer-attribution experiment: k-NN vote vs a trained linear head.

Honest, collection-disjoint evaluation (hold out whole shows, so a test look
never shares a collection with training) averaged over many seeds — because a
single split is high-variance (the oft-quoted top-1 0.42 is one lucky seed; the
robust mean is lower). Reports top-1/3/5 for the k-NN baseline and the logistic
head, plus a data-scaling curve showing accuracy rises with more collections.

    python scripts/eval_runway_attribution.py            # run the experiment
    python scripts/eval_runway_attribution.py --seeds 20
    python scripts/eval_runway_attribution.py --save     # also fit+save the prod head
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KS = (1, 3, 5)


def _hit(ranked, true, k):
    return int(true in ranked[:k])


def _groups(meta):
    return np.array([f"{m.get('designer','?')}|{m.get('show', m.get('season',''))}" for m in meta])


def _knn_vote(Etr, ytr, Ete, nb=10):
    out = []
    for q in Ete:
        s = Etr @ q
        top = np.argsort(-s)[:nb]
        agg = defaultdict(float)
        for j in top:
            agg[ytr[j]] += float(s[j])
        out.append([d for d, _ in sorted(agg.items(), key=lambda kv: -kv[1])])
    return out


def _logreg(Etr, ytr, Ete, C=5.0):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced").fit(Etr, ytr)
    cl = clf.classes_
    return [[cl[i] for i in np.argsort(-p)] for p in clf.predict_proba(Ete)]


def _split(groups, frac, seed):
    rng = np.random.default_rng(seed)
    u = list(np.unique(groups))
    rng.shuffle(u)
    nhold = max(1, int(len(u) * frac))
    held = set(u[:nhold])
    te = np.array([g in held for g in groups])
    return ~te, te


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--save", action="store_true", help="fit + save the production head")
    args = ap.parse_args()

    from fg.vision.index import VisualIndex
    from fg.vision.runway import _default_runway_index_path
    index = VisualIndex.load(_default_runway_index_path())
    E = np.asarray(index.embeddings, dtype=np.float32)
    E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-8, None)
    meta = index.metadata
    des = np.array([m.get("designer", "?") for m in meta])
    labels = sorted(set(des))
    y = np.array([labels.index(x) for x in des])
    groups = _groups(meta)
    print(f"{len(E)} looks · {len(labels)} designers · {len(set(groups.tolist()))} collections")

    base = {k: [] for k in KS}
    head = {k: [] for k in KS}
    for seed in range(args.seeds):
        tr, te = _split(groups, args.holdout, seed)
        if len(set(y[tr].tolist())) < len(labels):
            continue
        yte = y[te]
        for fn, acc in ((_knn_vote, base), (_logreg, head)):
            R = fn(E[tr], y[tr], E[te])
            # map class-id rankings vs label-name rankings uniformly
            for k in KS:
                acc[k].append(np.mean([_hit(R[i], yte[i], k) for i in range(len(yte))]))

    def row(name, acc):
        return f"  {name:16s} " + "  ".join(
            f"{np.mean(acc[k]):.3f}±{np.std(acc[k]):.3f}" for k in KS)

    print(f"\nHonest collection-disjoint, mean±std over {args.seeds} seeds:")
    print("  method            top-1          top-3          top-5")
    print(row("knn-vote", base))
    print(row("linear head", head))
    print(f"  random top-1 ≈ {1/len(labels):.3f}")

    # data-scaling curve (head)
    print("\nData scaling (linear head, honest split) — more collections → accuracy:")
    scale = defaultdict(list)
    for seed in range(max(8, args.seeds)):
        rng = np.random.default_rng(seed)
        u = list(np.unique(groups))
        rng.shuffle(u)
        nhold = max(6, int(len(u) * 0.25))
        held = set(u[:nhold])
        te = np.array([g in held for g in groups])
        pool = u[nhold:]
        for frac in (0.5, 0.75, 1.0):
            use = set(pool[: max(1, int(len(pool) * frac))])
            tr = np.array([g in use for g in groups])
            if len(set(y[tr].tolist())) < len(labels):
                continue
            R = _logreg(E[tr], y[tr], E[te])
            yte = y[te]
            scale[frac].append([np.mean([_hit(R[i], yte[i], k) for i in range(len(yte))]) for k in KS])
    for frac in (0.5, 0.75, 1.0):
        if scale[frac]:
            a = np.mean(scale[frac], 0)
            print(f"  {int(frac*100):3d}% train collections: "
                  f"top1={a[0]:.3f} top3={a[1]:.3f} top5={a[2]:.3f}")

    if args.save:
        from fg.vision.runway_classifier import RunwayClassifier
        head_model = RunwayClassifier.fit_from_index(index)
        p = head_model.save()
        print(f"\nsaved production designer head → {p}")


if __name__ == "__main__":
    main()
