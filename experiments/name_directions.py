"""
Name the taste directions with the knowledge graph's vocabulary.

The taste head is linear in the frozen embedding, so "what does it reward" is a direction —
and the encoder has a text tower. We take the fashion vocabulary the project already owns
(garments, silhouettes, materials, aesthetics, textures, properties, colours from the KG, plus
Surrey's own category words), turn each term into a concept activation per image, and ask:

  consensus   how many named concepts does it take to reproduce the consensus critic?
              Greedy forward selection on train comparisons, accuracy on held-out base photos
              at k = 1..40 concepts. This replaces "10 hand-picked concepts explain 24%".
  field       what are the directions along which people disagree (the taste field's U)?
              For each direction: the concepts most associated with its two poles, and which
              annotators sit at each end.

    python experiments/name_directions.py embed    # text tower -> run on the M4 (about a minute)
    python experiments/name_directions.py name     # numpy only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from collections import Counter

import numpy as np

import taste_core as tc
from taste_core import newton_logistic as fit

TEXT_NPZ = os.path.join(tc.EMB_DIR, "concept_text_fashionsiglip.npz")
KG = "data/kg/fashion_kg.sqlite"
KG_TYPES = {"garment", "material", "aesthetic", "silhouette", "trend", "texture", "property", "colour", "era",
            "garment_feature", "accessory"}
NOT_CLOTHING = set("""decor lights light table tables pillow pillows eyeshadow lipstick fragrance tech home candle candles
furniture makeup nail perfume rug rugs lamp lamps mirror mirrors bedding kitchen phone skincare mascara blush foundation
eyeliner cosmetic cosmetics beauty book books chair chairs sofa vase planter storage stationery lip gloss hair wall
bath towel towels frame frames clock clocks""".split())      # the Polyvore co-occurrence edges also carry these
EXTRA = {                                        # Surrey's own vocabulary + the v1 hand concepts
    "silhouette": ["fitted top", "loose top", "ruffled top", "fitted jacket", "loose jacket", "flared trousers",
                   "fitted trousers", "straight trousers", "flared skirt", "fitted skirt", "straight skirt",
                   "pencil skirt", "a-line skirt", "wide-leg trousers", "skinny trousers", "cropped jacket",
                   "oversized fit", "tailored fit", "cinched waist", "boxy cut", "long hemline", "short hemline"],
    "aesthetic": ["minimalist", "ornate", "classic", "dated", "polished", "sloppy", "elegant", "tacky", "modern",
                  "frumpy", "luxurious", "cheap-looking", "cohesive", "mismatched", "sporty", "romantic", "edgy",
                  "preppy", "bohemian", "office wear", "evening wear", "casual wear", "monochrome", "colour-blocked",
                  "pastel colours", "neutral colours", "bright colours", "dark colours", "floral print",
                  "striped", "checked", "plain fabric", "layered outfit", "high heels", "flat shoes", "boots"],
}


def vocabulary(kg=KG, max_terms=1500):
    terms = Counter(); kind = {}
    if os.path.exists(kg):
        c = sqlite3.connect(kg)
        for s, st, o, ot in c.execute("select subject, subject_type, object, object_type from triples"):
            for t, ty in ((s, st), (o, ot)):
                t = re.sub(r"\s+", " ", (t or "").strip().lower())
                if (ty in KG_TYPES and 3 <= len(t) <= 40 and len(t.split()) <= 4 and not re.search(r"\d{4}", t)
                        and not NOT_CLOTHING & set(t.split())):
                    terms[t] += 1; kind.setdefault(t, ty)
    out = [(t, kind[t]) for t, _ in terms.most_common(max_terms)]
    seen = {t for t, _ in out}
    for ty, ts in EXTRA.items():
        out += [(t, ty) for t in ts if t not in seen]
    return out


def embed(a):
    from fg.vision.embedder import FashionEmbedder
    voc = vocabulary(a.kg)
    emb = FashionEmbedder()
    T = np.concatenate([emb.encode_texts([f"an outfit, {t}" for t, _ in voc[i:i + 64]]) for i in range(0, len(voc), 64)])
    np.savez_compressed(a.text, terms=np.array([t for t, _ in voc]), types=np.array([ty for _, ty in voc]),
                        embeddings=T.astype(np.float32))
    print(f"{len(voc)} concepts {dict(Counter(ty for _, ty in voc))}\nwrote {a.text} — now run: python experiments/name_directions.py name")


def activations(E, T):
    """Concept activation of every image: cosine in the shared space after removing each
    modality's mean (the image/text 'modality gap'), z-scored per concept."""
    Ec = E - E.mean(0); Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    Tc = T - T.mean(0); Tc /= np.linalg.norm(Tc, axis=1, keepdims=True) + 1e-9
    A = Ec @ Tc.T
    return (A - A.mean(0)) / (A.std(0) + 1e-9)


def forward_select(Act, A, B, Y, m, kmax):
    """Greedy: add the concept whose activation difference best explains the current residual."""
    n = Act.shape[0]; sel = []; w = np.zeros(0); path = []
    for _ in range(kmax):
        z = (Act[A[m]][:, sel] - Act[B[m]][:, sel]) @ w if sel else np.zeros(m.sum())
        r = Y[m] - 1 / (1 + np.exp(-z))
        g = Act.T @ (np.bincount(A[m], r, n) - np.bincount(B[m], r, n))          # gradient per concept
        g[sel] = 0
        sel.append(int(np.abs(g).argmax()))
        w = fit(Act[A[m]][:, sel] - Act[B[m]][:, sel], Y[m], 1e-3)
        path.append((list(sel), w.copy()))
    return path


def name(a):
    D = tc.load_surrey(); E = D["E"]; A, B, Y = D["A"], D["B"], D["Y"]
    t = np.load(a.text, allow_pickle=True); terms = [str(x) for x in t["terms"]]; types = [str(x) for x in t["types"]]
    Act = activations(E, t["embeddings"].astype(np.float64))
    ks = [k for k in (1, 2, 3, 5, 10, 20, 40) if k <= a.kmax]
    out = {"n_concepts": len(terms)}

    # ---- consensus: accuracy vs number of named concepts (held-out base photos)
    acc = {k: [] for k in ks}; full = []
    for s in range(a.seeds):
        te = tc.split_mask(D, s); trm = (~te[A]) & (~te[B]); tem = te[A] & te[B]
        path = forward_select(Act, A, B, Y, trm, max(ks))
        for k in ks:
            sel, w = path[k - 1]
            acc[k].append(float((((Act[A[tem]][:, sel] - Act[B[tem]][:, sel]) @ w > 0) == (Y[tem] > 0.5)).mean()))
        Z = tc.design([(E, 256)], te); wf = fit(Z[A[trm]] - Z[B[trm]], Y[trm], 1e-2); full.append(tc.pair_acc(Z, wf, A, B, Y, tem))
    floor, top = 0.551, float(np.mean(full))
    print(f"consensus critic from k named concepts (of {len(terms)}), {a.seeds} splits; opaque frozen head = {top:.3f}")
    for k in ks:
        m = float(np.mean(acc[k]))
        print(f"  k={k:<3d} {m:.3f} ± {np.std(acc[k]):.3f}   {(m - floor) / (top - floor):>5.0%} of the frozen signal above the confound floor")
    out["consensus_accuracy_by_k"] = {str(k): acc[k] for k in ks}; out["frozen_head"] = full
    sel, w = forward_select(Act, A, B, Y, np.ones(len(Y), bool), min(15, a.kmax))[-1]
    print("  the first concepts picked on all data (sign = wins when the look has MORE of it):")
    for j, c in enumerate(sel):
        print(f"    {j + 1:>2d}. {'+' if w[j] > 0 else '−'} {terms[c]:28s} [{types[c]}]")
    out["consensus_concepts"] = [dict(term=terms[c], type=types[c], weight=float(w[j])) for j, c in enumerate(sel)]

    # ---- the taste field: name the directions of disagreement
    te = np.zeros(len(E), bool); Z = tc.design([(E, 128)], te); ids = list(D["ann"])
    TR = {i: (Z[D["ann"][i][0]] - Z[D["ann"][i][1]], D["ann"][i][2]) for i in ids}
    wc = fit(np.vstack([TR[i][0] for i in ids]), np.concatenate([TR[i][1] for i in ids]), 1e-2)
    V = np.stack([fit(TR[i][0], TR[i][1], 0.1, offset=TR[i][0] @ wc) for i in ids])
    U, S, Vt = np.linalg.svd(V, full_matrices=False)
    out["field"] = []
    print("\ndirections along which annotators depart from the consensus")
    for j in range(min(a.rank, len(S))):
        score = Z @ Vt[j]                                              # how far each look sits along the direction
        corr = (Act * ((score - score.mean()) / score.std())[:, None]).mean(0)
        o = np.argsort(corr); coord = U[:, j] * S[j]
        pos = [terms[c] for c in o[::-1][:8]]; neg = [terms[c] for c in o[:8]]
        hi = [ids[i] for i in np.argsort(coord)[::-1][:3]]; lo = [ids[i] for i in np.argsort(coord)[:3]]
        print(f"  direction {j + 1} ({S[j] ** 2 / (S ** 2).sum():.0%} of the disagreement)")
        print(f"    annotators {hi} lean towards: {', '.join(pos)}")
        print(f"    annotators {lo} lean towards: {', '.join(neg)}")
        out["field"].append(dict(share=float(S[j] ** 2 / (S ** 2).sum()), plus=pos, minus=neg, annotators_plus=hi, annotators_minus=lo,
                                 top_corr=float(corr[o[-1]]), bottom_corr=float(corr[o[0]])))
    score = Z @ wc; corr = (Act * ((score - score.mean()) / score.std())[:, None]).mean(0); o = np.argsort(corr)
    print(f"  consensus itself: + {', '.join(terms[c] for c in o[::-1][:8])}\n                    − {', '.join(terms[c] for c in o[:8])}")
    out["consensus_poles"] = dict(plus=[terms[c] for c in o[::-1][:8]], minus=[terms[c] for c in o[:8]])
    json.dump(out, open(a.out, "w"), indent=1); print(f"\nwrote {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["embed", "name", "vocab"])
    ap.add_argument("--kg", default=KG)
    ap.add_argument("--text", default=TEXT_NPZ)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--out", default="experiments/out/name_directions_results.json")
    a = ap.parse_args()
    if a.mode == "vocab":
        v = vocabulary(a.kg); print(len(v), dict(Counter(ty for _, ty in v))); print([t for t, _ in v[:40]])
    else:
        (embed if a.mode == "embed" else name)(a)


if __name__ == "__main__":
    main()
