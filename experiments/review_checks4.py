"""
Fourth review round (07 Dec 2026): is it the fashion encoder or any strong backbone, and is the body x outfit
interaction there in non-linear form?  Numpy only.

    python experiments/review_checks4.py [--only encoders mlp] [--seeds 10]

  encoders  the in-domain parts of the audit (C2 head, C4 body, C5 person) repeated for every frozen encoder
            with cached Surrey embeddings: FashionSigLIP, DINOv2, OpenCLIP, SigLIP
  mlp       2-layer MLP Bradley-Terry heads (Adam, early stopping on a validation split of training base photos)
            vs. the linear head on the same inputs; accuracy on all pairs and on same-body pairs per body shape
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import taste_core as tc  # noqa: E402
from taste_core import newton_logistic as fit  # noqa: E402

OUT = "experiments/out/review_checks4_results.json"
ENCODERS = {"FashionSigLIP": None,
            "DINOv2 ViT-B/14": "data/embeddings/surrey_timm_vit_base_patch14_dinov2_lvd142m.npz",
            "OpenCLIP ViT-B/16": "data/embeddings/surrey_openclip_vit_b_16_laion400m_e32.npz",
            "SigLIP ViT-B/16": "data/embeddings/surrey_timm_vit_base_patch16_siglip_384.npz"}


def corrected_t(d):
    d = np.asarray(d); return float(d.mean() / np.sqrt((1 / len(d) + 0.25) * d.var(ddof=1) + 1e-12))


def decode(D, F, y, k, lam=10.0, folds=10):
    perm = np.random.default_rng(0).permutation(D["nb"]); cls = np.unique(y); accs = []
    for f in range(folds):
        tb = np.zeros(D["nb"], bool); tb[perm[f::folds]] = True; te = tb[D["bi"]]
        Z = np.c_[tc.prep(F, te, k), np.ones(len(y))]
        T = (y[~te][:, None] == cls[None, :]).astype(float)
        W = np.linalg.solve(Z[~te].T @ Z[~te] + lam * np.eye(Z.shape[1]), Z[~te].T @ T)
        accs.append((cls[(Z[te] @ W).argmax(1)] == y[te]).mean())
    return float(np.mean(accs))


def sec_encoders(out, seeds):
    D = tc.load_surrey()
    A, B, Y = D["A"], D["B"], D["Y"]; body = D["lab"][:, 0]; H = tc.onehot(body)
    same_apple = (body[A] == body[B]) & (body[A] == 1)
    ids = list(D["ann"]); res = {}
    for name, path in ENCODERS.items():
        E = D["E"] if path is None else tc.load_encoder(path, D["names"])[0]
        o, bc = tc.sibling_factor(E, D)
        r = defaultdict(list)
        for s in range(seeds):
            te = tc.split_mask(D, s); trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
            Z = tc.design([(E, 256)], te)
            w = fit(Z[A[trm]] - Z[B[trm]], Y[trm], 1e-2); r["C2 linear head"].append(tc.pair_acc(Z, w, A, B, Y, tem))
            O = tc.prep(o, te, 64); Bc = tc.prep(bc, te, 32); base = np.c_[O, Bc, H]
            ap = (body == 1).astype(float)[:, None]; inter = np.c_[base, O * ap]
            for nm, X in (("add", base), ("inter", inter)):
                w = fit(X[A[trm]] - X[B[trm]], Y[trm], 1e-2)
                r[f"C4 apple same-body, {nm}"].append(tc.pair_acc(X, w, A, B, Y, tem & same_apple))
            # C5: rank-3 field, basis from the other nine (factorised 128+32)
            F = tc.design([(o, 128), (bc, 32)], te); TR, TE = {}, {}
            for a, (Aa, Ba, ya) in D["ann"].items():
                t, m = (~te[Aa]) & (~te[Ba]), te[Aa] & te[Ba]
                TR[a] = (F[Aa[t]] - F[Ba[t]], ya[t]); TE[a] = (F[Aa[m]] - F[Ba[m]], ya[m])
            acc = lambda w, t: float((((t[0] @ w) > 0) == (t[1] > 0.5)).mean())  # noqa: E731
            own, cons, fld = [], [], []
            for a in ids:
                oth = [b for b in ids if b != a]
                wc = fit(np.vstack([TR[b][0] for b in oth]), np.concatenate([TR[b][1] for b in oth]), 1e-2)
                V = np.stack([fit(TR[b][0], TR[b][1], 0.1, offset=TR[b][0] @ wc) for b in oth])
                Bm = np.c_[wc, np.linalg.svd(V, full_matrices=False)[2][:3].T]
                own.append(acc(fit(*TR[a], 1e-2), TE[a])); cons.append(acc(wc, TE[a]))
                fld.append(acc(Bm @ fit(TR[a][0] @ Bm, TR[a][1], 1e-3), TE[a]))
            r["C5 consensus (other nine)"].append(np.mean(cons)); r["C5 rank-3, basis from nine"].append(np.mean(fld))
            r["C5 own model"].append(np.mean(own))
        row = {k: round(float(np.mean(v)), 3) for k, v in r.items()}
        d = np.array(r["C4 apple same-body, inter"]) - np.array(r["C4 apple same-body, add"])
        row["C4 interaction gain (corrected t)"] = round(corrected_t(d), 2)
        row["C4 body decoded from body code (PCA-32)"] = round(decode(D, bc, body, 32), 3)
        row["C4 body decoded from full embedding (PCA-32)"] = round(decode(D, E, body, 32), 3)
        res[name] = row
        print(name, json.dumps(row), flush=True)
    out["encoders"] = res


# ------------------------------------------------------------------ MLP heads
def mlp_bt(Xa, Xb, y, Va, Vb, vy, hidden=64, l2=1e-4, lr=3e-3, epochs=60, bs=512, seed=0, patience=6):
    """u(x) = w2 . relu(W1 x + b1); BT loss on pairs; Adam; early stopping on validation pairs."""
    rng = np.random.default_rng(seed); d = Xa.shape[1]
    P = {"W1": rng.normal(0, np.sqrt(2 / d), (d, hidden)), "b1": np.zeros(hidden), "w2": rng.normal(0, np.sqrt(1 / hidden), hidden)}
    M = {k: np.zeros_like(v) for k, v in P.items()}; S = {k: np.zeros_like(v) for k, v in P.items()}
    def util(X, P):
        h = np.maximum(X @ P["W1"] + P["b1"], 0); return h @ P["w2"], h
    def vacc(P):
        return float(((util(Va, P)[0] - util(Vb, P)[0] > 0) == (vy > 0.5)).mean())
    best, bestP, bad, t = -1, None, 0, 0
    for ep in range(epochs):
        perm = rng.permutation(len(y))
        for i in range(0, len(y), bs):
            j = perm[i:i + bs]; ua, ha = util(Xa[j], P); ub, hb = util(Xb[j], P)
            p = 1 / (1 + np.exp(-np.clip(ua - ub, -30, 30))); g = (p - y[j]) / len(j)          # dL/d(ua-ub)
            G = {"w2": g @ (ha - hb) + l2 * P["w2"]}
            da = np.outer(g, P["w2"]) * (ha > 0); db = np.outer(g, P["w2"]) * (hb > 0)
            G["W1"] = Xa[j].T @ da - Xb[j].T @ db + l2 * P["W1"]; G["b1"] = da.sum(0) - db.sum(0)
            t += 1
            for k in P:
                M[k] = 0.9 * M[k] + 0.1 * G[k]; S[k] = 0.999 * S[k] + 0.001 * G[k] ** 2
                P[k] -= lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(S[k] / (1 - 0.999 ** t)) + 1e-8)
        a = vacc(P)
        if a > best:
            best, bestP, bad = a, {k: v.copy() for k, v in P.items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return bestP, util


def sec_mlp(out, seeds):
    D = tc.load_surrey()
    A, B, Y = D["A"], D["B"], D["Y"]; body = D["lab"][:, 0]; H = tc.onehot(body)
    same = body[A] == body[B]
    r = defaultdict(list)
    for s in range(seeds):
        te = tc.split_mask(D, s)
        rng = np.random.default_rng(100 + s)                      # validation = 15% of training base photos
        trb = np.unique(D["bi"][~te]); vb = rng.choice(trb, int(0.15 * len(trb)), replace=False)
        va = np.isin(D["bi"], vb) & ~te
        fitm = (~te[A]) & (~te[B]) & ~va[A] & ~va[B]; valm = va[A] & va[B]; tem = te[A] & te[B]
        for inp_name, Z in (("embedding PCA-64", tc.design([(D["E"], 64)], te)),
                            ("embedding PCA-64 + body one-hot", np.c_[tc.design([(D["E"], 64)], te), H])):
            w = fit(Z[A[fitm]] - Z[B[fitm]], Y[fitm], 1e-2)
            lin = (Z[A] - Z[B]) @ w
            scores = [("linear", lin)]
            for hid in (32, 128):
                P, util = mlp_bt(Z[A[fitm]], Z[B[fitm]], Y[fitm], Z[A[valm]], Z[B[valm]], Y[valm], hidden=hid, seed=s)
                u = util(Z, P)[0]; scores.append((f"MLP-{hid}", u[A] - u[B]))
            if True:
                for nm, sc in scores:
                    hit = (sc > 0) == (Y > 0.5)
                    r[f"{inp_name} | {nm} | all"].append(hit[tem].mean())
                    r[f"{inp_name} | {nm} | same body"].append(hit[tem & same].mean())
                    for b, bn in enumerate(tc.BODY, 1):
                        r[f"{inp_name} | {nm} | same body {bn}"].append(hit[tem & same & (body[A] == b)].mean())
        print(f"  split {s} done", flush=True)
    res = {k: round(float(np.mean(v)), 3) for k, v in r.items()}
    for inp in ("embedding PCA-64", "embedding PCA-64 + body one-hot"):
        for hid in (32, 128):
            for sub in ("all", "same body", "same body apple"):
                d = np.array(r[f"{inp} | MLP-{hid} | {sub}"]) - np.array(r[f"{inp} | linear | {sub}"])
                res[f"gain MLP-{hid} over linear | {inp} | {sub}"] = dict(mean=round(float(d.mean()), 3), corrected_t=round(corrected_t(d), 2))
    out["mlp"] = res
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = {}
    secs = dict(encoders=sec_encoders, mlp=sec_mlp)
    for k in a.only or secs:
        print(f"\n== {k}", flush=True); secs[k](out, a.seeds)
        json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
