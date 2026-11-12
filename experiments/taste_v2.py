"""
Taste study, v2 protocol — honest split, honest ceiling, and the Counterfactual Taste Field.

    python experiments/taste_v2.py                      # everything (~10 min, numpy only)
    python experiments/taste_v2.py --only ceilings ladder
    python experiments/taste_v2.py --only zoo           # needs data/embeddings/surrey_<enc>.npz
                                                        # from experiments/embed_zoo.py

Protocol
  * every split holds out whole base photos (all four body-shape siblings together);
  * every number is mean ± sd over --seeds splits, and method comparisons are paired by split;
  * the human ceiling is the leave-one-out majority (how well nine annotators predict the
    tenth), reported next to the item-level oracle.

Sections
  ceilings   what a model can be expected to reach
  ladder     confounds -> dataset labels -> frozen encoder -> counterfactual factorisation
  zoo        other frozen encoders, incl. aesthetic-specialised ones, alone and fused
  personal   consensus / own / hard personas / taste field (low-rank person conditioning)
  fewshot    a new person from k votes, everything else learned from the other nine
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

import taste_core as tc
from taste_core import newton_logistic as fit

OUT = "experiments/out/taste_v2_results.json"


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x):.3f}"


def paired(x, ref):
    d = np.asarray(x) - np.asarray(ref)
    return f"{d.mean():+.3f} ± {d.std():.3f}"


# --------------------------------------------------------------------------- pooled evaluation
def eval_pooled(D, parts, seeds, l2=1e-2, tenfold=False):
    """Held-out accuracy on individual votes (all / same-body-shape pairs) and, optionally,
    agreement with the ten-annotator majority on the pairs everyone judged."""
    A, B, Y = D["A"], D["B"], D["Y"]
    same_body = D["lab"][A, 0] == D["lab"][B, 0]
    r = dict(acc=[], same_body=[], maj=[], maj_strong=[])
    if tenfold:
        a0, b0, V = tc.tenfold_pairs(D)
        share = V.mean(0); strength = np.maximum(share, 1 - share)
    for s in seeds:
        te = tc.split_mask(D, s)
        Z = tc.design(parts, te)
        trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
        w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], l2)
        r["acc"].append(tc.pair_acc(Z, w, A, B, Y, tem))
        r["same_body"].append(tc.pair_acc(Z, w, A, B, Y, tem & same_body))
        if tenfold:
            m = te[a0] & te[b0] & (strength > 0.5)
            pred = (Z[a0] - Z[b0]) @ w > 0
            r["maj"].append(float((pred[m] == (share[m] > 0.5)).mean()))
            ms_ = m & (strength >= 0.8)
            r["maj_strong"].append(float((pred[ms_] == (share[ms_] > 0.5)).mean()) if ms_.sum() else np.nan)
    return r


def cv_utility_spearman(D, parts, u_all, lam=10.0, folds=10):
    """Ridge from features to the panel's per-image BT utility; Spearman on held-out base photos."""
    n = len(D["names"]); A, B, Y = D["A"], D["B"], D["Y"]
    perm = np.random.default_rng(0).permutation(D["nb"]); pred = np.zeros(n)
    for f in range(folds):
        tb = np.zeros(D["nb"], bool); tb[perm[f::folds]] = True; te = tb[D["bi"]]
        m = (~te[A]) & (~te[B])
        ut = tc.bt_items(A[m], B[m], Y[m], n)                        # utilities from train-only votes
        Z = np.c_[tc.design(parts, te), np.ones(n)]
        w = np.linalg.solve(Z[~te].T @ Z[~te] + lam * np.eye(Z.shape[1]), Z[~te].T @ ut[~te])
        pred[te] = Z[te] @ w
    return tc.spearman(pred, u_all)


def decode(D, F, y, k=64, lam=10.0, folds=10):
    perm = np.random.default_rng(0).permutation(D["nb"]); cls = np.unique(y); accs = []
    for f in range(folds):
        tb = np.zeros(D["nb"], bool); tb[perm[f::folds]] = True; te = tb[D["bi"]]
        Z = np.c_[tc.prep(F, te, k), np.ones(len(y))]
        T = (y[~te][:, None] == cls[None, :]).astype(float)
        W = np.linalg.solve(Z[~te].T @ Z[~te] + lam * np.eye(Z.shape[1]), Z[~te].T @ T)
        accs.append((cls[(Z[te] @ W).argmax(1)] == y[te]).mean())
    return float(np.mean(accs))


# --------------------------------------------------------------------------- sections
def sec_ceilings(D, a, out):
    c = tc.human_ceilings(D)
    print(f"pairwise agreement between two annotators            {c['pairwise_agreement']:.3f}")
    print(f"leave-one-out majority (9 people predict the 10th)   {c['loo_majority']:.3f}   <- ceiling for a non-personalised model")
    print(f"item oracle (utilities from the other 9 annotators)  {c['item_oracle_other9']:.3f}")
    print(f"mean majority share (the v1 'ceiling')               {c['mean_majority_share']:.3f}   "
          f"(ten coin flips already give {c['mean_majority_share_of_coin_flips']:.3f})")
    if "expert_vs_panel_majority" in c:
        print(f"the dataset's expert vs the panel majority           {c['expert_vs_panel_majority']:.3f}")
    print(f"panel utility ranking: split-half Spearman {c['utility_split_half_spearman']:.3f}, "
          f"full-panel reliability {c['utility_full_panel_reliability']:.3f}")
    out["ceilings"] = c


def sec_ladder(D, a, out):
    seeds = range(a.seeds); lab = D["lab"]; E, C = D["E"], D["C"]
    S = tc.onehot(lab[:, 0]); G = np.c_[S, tc.onehot(lab[:, 1]), tc.onehot(lab[:, 2])]
    o, b = tc.sibling_factor(E, D)
    ceil = out.get("ceilings", tc.human_ceilings(D))["loo_majority"]
    u_all = tc.bt_items(D["A"], D["B"], D["Y"], len(D["names"]))
    models = [
        ("photo confounds (10)", [(C, None)], 1e-3),
        ("body-shape label (4)", [(S, None)], 1e-3),
        ("body+top+bottom labels (15)", [(G, None)], 1e-3),
        ("confounds + labels", [(C, None), (G, None)], 1e-3),
        ("frozen FashionSigLIP, PCA-256", [(E, 256)], 1e-2),
        ("  outfit code only (body-blind)", [(o, 200)], 1e-2),
        ("  body code only", [(b, 32)], 1e-2),
        ("counterfactual factorisation (outfit ⊕ body)", [(o, 200), (b, 32)], 1e-2),
    ]
    res = {}; floor = None; ref = None
    print(f"{'model':46s} {'votes':>14s} {'same-body pairs':>16s} {'vs majority':>14s} {'ρ utility':>10s} {'gap closed':>11s}")
    for name, parts, l2 in models:
        r = eval_pooled(D, parts, seeds, l2, tenfold=True)
        rho = cv_utility_spearman(D, parts, u_all)
        m = float(np.mean(r["acc"]))
        if floor is None:
            floor = m
        gap = (m - floor) / (ceil - floor)
        print(f"{name:46s} {ms(r['acc']):>14s} {ms(r['same_body']):>16s} {ms(r['maj']):>14s} {rho:>10.3f} {gap:>10.0%}", flush=True)
        res[name] = dict(acc=r["acc"], same_body=r["same_body"], vs_majority=r["maj"], vs_strong_majority=r["maj_strong"],
                         utility_spearman=rho, gap_closed=gap)
        if name.startswith("frozen"):
            ref = r["acc"]
        if name.startswith("counterfactual"):
            print(f"{'':46s} paired gain over the plain frozen head: {paired(r['acc'], ref)}")
            print(f"{'':46s} agreement with a 8+/10 panel majority: {ms(r['maj_strong'])}")
    print(f"(ceiling for individual votes = leave-one-out majority {ceil:.3f}; 'gap closed' is floor->ceiling)")
    # what the counterfactual split exposes
    bs = lab[:, 0]
    res["body_shape_decoding"] = dict(from_full_embedding=decode(D, E, bs, 64), from_body_code=decode(D, b, bs, 64), chance=0.25)
    print(f"body shape (4-way) decoded from the full embedding {res['body_shape_decoding']['from_full_embedding']:.3f}, "
          f"from the body code {res['body_shape_decoding']['from_body_code']:.3f} (chance 0.25); "
          f"the body code is {b.var(0).sum() / E.var(0).sum():.1%} of the embedding variance")
    out["ladder"] = res


def sec_zoo(D, a, out):
    seeds = range(a.seeds); E = D["E"]; lab = D["lab"]
    u_all = tc.bt_items(D["A"], D["B"], D["Y"], len(D["names"]))
    fash = tc.factorised(E, D)
    ref = eval_pooled(D, fash, seeds)["acc"]
    ref_plain = eval_pooled(D, [(E, 256)], seeds)["acc"]
    cut = np.array([{1: 0, 2: 1, 3: 2, 4: 0, 5: 1, 6: 2}[x] for x in lab[:, 2]])
    res = {"FashionSigLIP": dict(plain=ref_plain, factorised=ref)}
    print(f"{'encoder':34s} {'dim':>5s} {'plain head':>14s} {'factorised':>14s} {'⊕ FashionSigLIP':>16s} {'paired gain':>15s} "
          f"{'score only':>11s} {'top fit':>8s} {'btm cut':>8s}")
    print(f"{'FashionSigLIP (reference)':34s} {E.shape[1]:>5d} {ms(ref_plain):>14s} {ms(ref):>14s} {'—':>16s} {'—':>15s} {'—':>11s} "
          f"{decode(D, E, np.isin(lab[:, 1], [1, 2]).astype(int)):>8.3f} {decode(D, E, cut):>8.3f}", flush=True)
    paths = sorted(p for p in glob.glob(os.path.join(tc.EMB_DIR, "surrey_*.npz"))
                   if not p.endswith("surrey_fashionsiglip.npz") and "pose" not in p)
    scores = {}
    for p in paths:
        tag = os.path.basename(p)[7:-4]
        F, sc = tc.load_encoder(p, D["names"])
        k = min(256, F.shape[1])
        plain = eval_pooled(D, [(F, k)], seeds)["acc"]
        fac = eval_pooled(D, tc.factorised(F, D, min(200, F.shape[1]), 32), seeds)["acc"]
        fus = eval_pooled(D, fash + tc.factorised(F, D, 64, 16), seeds)["acc"]
        so = eval_pooled(D, [(sc[:, None], None)], seeds, 1e-3)["acc"] if sc is not None else None
        if sc is not None:
            scores[tag] = sc
        res[tag] = dict(dim=int(F.shape[1]), plain=plain, factorised=fac, fused_with_fashion=fus, score_only=so,
                        utility_spearman=cv_utility_spearman(D, [(F, k)], u_all),
                        top_fit=decode(D, F, np.isin(lab[:, 1], [1, 2]).astype(int)), bottom_cut=decode(D, F, cut))
        print(f"{tag:34s} {F.shape[1]:>5d} {ms(plain):>14s} {ms(fac):>14s} {ms(fus):>16s} {paired(fus, ref):>15s} "
              f"{(ms(so) if so else '—'):>11s} {res[tag]['top_fit']:>8.3f} {res[tag]['bottom_cut']:>8.3f}", flush=True)
    ava = {t: v for t, v in scores.items() if not t.startswith("vlm_")}   # photo-aesthetics models only
    if ava:                                                           # their scores as a stronger confound floor
        Sc = np.stack(list(ava.values()), 1)
        fl = eval_pooled(D, [(Sc, None)], seeds, 1e-3)["acc"]
        fl2 = eval_pooled(D, [(D["C"], None), (Sc, None)], seeds, 1e-3)["acc"]
        res["_aesthetic_scores_floor"] = dict(scores=fl, scores_plus_confounds=fl2, models=list(ava))
        print(f"photo-aesthetics scores of {len(ava)} models ({', '.join(ava)}) as the floor: {ms(fl)}; "
              f"with the 10 hand confounds: {ms(fl2)}")
    out["zoo"] = res


def _annotator_sets(D, te, parts):
    Z = tc.design(parts, te); TR, TE = {}, {}
    for a, (A, B, y) in D["ann"].items():
        trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
        TR[a] = (Z[A[trm]] - Z[B[trm]], y[trm]); TE[a] = (Z[A[tem]] - Z[B[tem]], y[tem])
    return TR, TE


def _acc(w, t):
    return float((((t[0] @ w) > 0) == (t[1] > 0.5)).mean())


def taste_field(TR, ids, r, l2_res=0.1):
    """Consensus vector + the top-r directions along which people depart from it."""
    wc = fit(np.vstack([TR[a][0] for a in ids]), np.concatenate([TR[a][1] for a in ids]), 1e-2)
    V = np.stack([fit(TR[a][0], TR[a][1], l2_res, offset=TR[a][0] @ wc) for a in ids])
    Vt = np.linalg.svd(V, full_matrices=False)[2]
    return wc, np.c_[wc, Vt[:r].T], V


def sec_personal(D, a, out):
    ids = list(D["ann"]); res = {}
    feats = {"FashionSigLIP PCA-128": [(D["E"], 128)], "factorised (outfit ⊕ body)": tc.factorised(D["E"], D, 128, 32)}
    for fname, parts in feats.items():
        rows = {}
        for s in range(a.seeds):
            TR, TE = _annotator_sets(D, tc.split_mask(D, s), parts)
            wc, _, V = taste_field(TR, ids, 1)
            W = np.stack([fit(*TR[i], 1e-2) for i in ids])
            rows.setdefault("consensus (1 model)", []).append(np.mean([_acc(wc, TE[i]) for i in ids]))
            rows.setdefault("someone else's taste", []).append(np.mean([_acc(W[i], TE[j]) for i in range(10) for j in ids if ids[i] != j]))
            for K in (2, 3, 4):
                z = tc.kmeans_dirs(W, K)
                P = {c: fit(np.vstack([TR[ids[i]][0] for i in np.where(z == c)[0]]),
                            np.concatenate([TR[ids[i]][1] for i in np.where(z == c)[0]]), 1e-2) for c in set(z)}
                rows.setdefault(f"hard personas, K={K}", []).append(np.mean([_acc(P[z[i]], TE[x]) for i, x in enumerate(ids)]))
            Vt = np.linalg.svd(V, full_matrices=False)[2]
            for r in (1, 2, 3, 4):
                Bm = np.c_[wc, Vt[:r].T]
                rows.setdefault(f"taste field, rank {r} ({r + 1} numbers/person)", []).append(
                    np.mean([_acc(Bm @ fit(TR[i][0] @ Bm, TR[i][1], 1e-3), TE[i]) for i in ids]))
            rows.setdefault("own taste (10 full models)", []).append(np.mean([_acc(W[i], TE[x]) for i, x in enumerate(ids)]))
        print(f"\n[{fname}]")
        cons, own = np.mean(rows["consensus (1 model)"]), np.mean(rows["own taste (10 full models)"])
        for k, v in rows.items():
            print(f"  {k:40s} {ms(v)}   {(np.mean(v) - cons) / (own - cons):>5.0%} of the personalisation gain")
        res[fname] = rows
    out["personal"] = res


def sec_fewshot(D, a, out):
    """A new person from k of their votes. Consensus, the directions along which people
    differ, and the hard personas are all learned from the other nine annotators only.

    population prior: w = w_consensus + V^T alpha, where the rows of V are the other
    annotators' departures from consensus and alpha ~ N(0, c/9 I). The k votes only have to
    choose among the ways people are already known to differ (the pairwise, Bradley-Terry
    counterpart of the rater prior used in personalised aesthetics assessment)."""
    ids = list(D["ann"]); rows = {}; c = 1.0
    parts = tc.factorised(D["E"], D, 128, 32)
    ks = (10, 20, 40, 80, 160, 640)
    for s in range(a.seeds):
        TR, TE = _annotator_sets(D, tc.split_mask(D, s), parts)
        rng = np.random.default_rng(s)
        for new in ids:
            oth = [b for b in ids if b != new]
            wc, _, V = taste_field(TR, oth, 1)
            z9 = tc.kmeans_dirs(wc + V, 3)
            P9 = [fit(np.vstack([TR[oth[i]][0] for i in np.where(z9 == q)[0]]),
                      np.concatenate([TR[oth[i]][1] for i in np.where(z9 == q)[0]]), 1e-2) for q in sorted(set(z9))]
            X, y = TR[new]; perm = rng.permutation(len(y))
            rows.setdefault("consensus of the other nine", {}).setdefault(0, []).append(_acc(wc, TE[new]))
            for k in ks:
                sx = perm[:k]
                al = fit(X[sx] @ V.T, y[sx], 9 / (2 * c * k), offset=X[sx] @ wc)
                rows.setdefault("population prior over people", {}).setdefault(k, []).append(_acc(wc + V.T @ al, TE[new]))
                ll = [-np.mean(np.logaddexp(0, -(2 * y[sx] - 1) * (X[sx] @ p))) for p in P9]
                rows.setdefault("pick one of 3 hard personas", {}).setdefault(k, []).append(_acc(P9[int(np.argmax(ll))], TE[new]))
                if k <= 160:
                    wd = fit(X[sx], y[sx], 1.0)
                    rows.setdefault("their k votes alone", {}).setdefault(k, []).append(_acc(wd, TE[new]))
    for name, d in rows.items():
        print(f"{name:30s} " + "  ".join(f"k={k}: {np.mean(v):.3f}" for k, v in d.items()))
    out["fewshot"] = {n: {str(k): float(np.mean(v)) for k, v in d.items()} for n, d in rows.items()}


SECTIONS = dict(ceilings=sec_ceilings, ladder=sec_ladder, zoo=sec_zoo, personal=sec_personal, fewshot=sec_fewshot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SECTIONS), default=list(SECTIONS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    D = tc.load_surrey()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for s in a.only:
        print(f"\n=== {s} ===", flush=True)
        SECTIONS[s](D, a, out)
        json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
