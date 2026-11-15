"""
Can the frozen encoder see styling? Fashionpedia's expert annotations give labels for 24 curated
techniques and ~250 garment details; for those we compare zero-shot text prompts with linear probes.
~60 styling moves (layering, half-tuck, popped collar, tonal dressing, hair, makeup…) have no labels:
they stay zero-shot, calibrated so each fires on roughly the top 2–3% of Fashionpedia images.
Then all detectors are applied to the runway archive (which house uses what, and when) and to the KG.

    python experiments/styling_eval.py labels     # vocabulary + labels from the Fashionpedia JSONs (numpy)
    python experiments/embed_people.py texts      # (M4) prompt embeddings for the whole vocabulary
    python experiments/styling_eval.py            # eval + save detectors (numpy, ~5 min; per-entry cache,
                                                  #   --budget 150 stops early and resumes)
    python experiments/styling_eval.py --write-kg # also -> KG (house known_for, technique_trend)

Evaluation: 80/20 split over images (seeded), AUROC and average precision per entry.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, ".")
from fg.vision.styling import (MOVES, TECHNIQUES, StylingDetector, fashionpedia_vocab,  # noqa: E402
                               load_vocab, vocab_path)

OUT = "experiments/out/styling_eval_results.json"
LABELS = "data/processed/fashionpedia_styling_labels.npz"
SOURCE = "vision:styling"
FP_JSON = ["data/raw/fashionpedia-attributes/instances_attributes_train2020.json",
           "data/raw/fashionpedia-attributes/instances_attributes_val2020.json"]


def build_labels():
    vocab = ([dict(key=k, label=l, kind="technique", attrs=a, cats=c) for k, (l, a, c) in TECHNIQUES.items()]
             + [dict(e, kind="detail") for e in fashionpedia_vocab(FP_JSON[0])]
             + [dict(key=k, label=l, kind="move", attrs=[], cats=[]) for k, l in MOVES.items()])
    ids, Y, split = [], [], []
    for path, sp in zip(FP_JSON, ("train", "val")):
        d = json.load(open(path))
        an_attr = {a["id"]: a["name"] for a in d["attributes"]}
        an_cat = {c["id"]: c["name"] for c in d["categories"]}
        per = {im["id"]: (set(), set()) for im in d["images"]}
        for an in d["annotations"]:
            a, c = per[an["image_id"]]
            c.add(an_cat[an["category_id"]]); a.update(an_attr[x] for x in an["attribute_ids"])
        for i, (a, c) in per.items():
            ids.append(i); split.append(sp)
            Y.append([bool(a & set(e["attrs"]) or c & set(e["cats"])) for e in vocab])
    Y = np.array(Y, bool)
    np.savez_compressed(LABELS, ids=np.array(ids), Y=Y, keys=np.array([e["key"] for e in vocab]), split=np.array(split))
    json.dump([dict(key=e["key"], label=e["label"], kind=e["kind"], group=e.get("group", "")) for e in vocab],
              open(vocab_path(), "w"), indent=0)
    n = {k: sum(e["kind"] == k for e in vocab) for k in ("technique", "detail", "move")}
    print(f"{len(ids)} images; vocabulary {n} -> {vocab_path()}, labels -> {LABELS}")


def auroc(s, y):
    r = np.argsort(np.argsort(s)) + 1
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def avg_precision(s, y):
    o = np.argsort(-s); yy = y[o]
    hits = np.cumsum(yy)
    return float((hits[yy] / (np.flatnonzero(yy) + 1)).mean()) if yy.any() else float("nan")


def logistic(Z, y, l2=1e-2, iters=12, w0=None):
    n, d = Z.shape
    X = np.c_[Z, np.ones(n)]
    w = np.zeros(d + 1) if w0 is None else w0.copy()
    pos = y.mean()
    sw = np.where(y, 0.5 / pos, 0.5 / (1 - pos))            # balanced classes
    R = l2 * np.eye(d + 1); R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (sw * (p - y)) / n + R @ w
        H = (X.T * (sw * p * (1 - p))) @ X / n + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-5:
            break
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="eval", choices=["eval", "labels"])
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--write-kg", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--budget", type=float, default=0, help="stop after N seconds and resume on the next run")
    a = ap.parse_args()
    if a.cmd == "labels":
        return build_labels()
    vocab = load_vocab()
    e = np.load("data/embeddings/fashionpedia_fashionsiglip.npz")
    lab = np.load(LABELS)
    keys = [str(k) for k in lab["keys"]]
    assert keys == [v["key"] for v in vocab], "labels and vocabulary differ: rerun `styling_eval.py labels`"
    tx = np.load("data/embeddings/styling_text_fashionsiglip.npz")
    assert [str(k) for k in tx["keys"]] == keys, "text embeddings are stale: rerun `embed_people.py texts`"
    pos = {int(i): k for k, i in enumerate(lab["ids"])}
    ok = np.array([int(i) in pos for i in e["ids"]])
    E = e["embeddings"][ok].astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    Y = lab["Y"][[pos[int(i)] for i in e["ids"][ok]]]
    kinds = [v["kind"] for v in vocab]
    print(f"{len(E)} images; {kinds.count('technique')} techniques, {kinds.count('detail')} details, "
          f"{kinds.count('move')} zero-shot moves")
    rng = np.random.default_rng(0)
    te = rng.random(len(E)) < 0.2
    tr = ~te
    # zero-shot: cosine with the prompt after removing each modality's mean (linear in the image)
    T = tx["embeddings"].astype(np.float64)
    Tc = T - T.mean(0); Tc /= np.linalg.norm(Tc, axis=1, keepdims=True)
    m_img = E[tr].mean(0)
    S0 = (E - m_img) @ Tc.T
    # probes on PCA-k (fit on train), mapped back to the raw embedding
    mu = m_img
    Vt = np.linalg.svd(E[tr][::2] - mu, full_matrices=False)[2][:a.k]
    Z = (E - mu) @ Vt.T
    sd = Z[tr].std(0)
    Z /= sd
    res, W, b, thr = {}, [], [], []
    import time
    t0 = time.time()
    cache = os.path.join("data/processed/embed_cache", "styling_probes")
    os.makedirs(cache, exist_ok=True)
    for t, v in enumerate(vocab):
        k = v["key"]
        cf = os.path.join(cache, f"{k}.npz")
        if os.path.exists(cf):
            c = np.load(cf)
            W.append(c["w"]); b.append(float(c["b"])); thr.append(float(c["thr"]))
            res[k] = json.loads(str(c["res"]))
            continue
        if a.budget and time.time() - t0 > a.budget:
            print(f"budget reached at {t}/{len(vocab)} — run again to continue"); return
        n_before = len(W)
        y = Y[:, t].astype(bool)
        if v["kind"] == "move" or y[tr].sum() < 10 or y[te].sum() < 3:
            # calibrated zero-shot: p = sigmoid(z - 2), z = standardised score over Fashionpedia images
            s_mu, s_sd = S0[:, t].mean(), S0[:, t].std()
            W.append(Tc[t] / s_sd); b.append(-(m_img @ Tc[t] + s_mu) / s_sd - 2.0); thr.append(0.5)
            res[k] = dict(kind=v["kind"], zero_shot_only=True, fires_on=float((S0[:, t] > s_mu + 2 * s_sd).mean()))
            np.savez(cf, w=W[-1], b=b[-1], thr=thr[-1], res=json.dumps(res[k]))
            continue
        wt = logistic(Z[tr], y[tr])
        s = Z[te] @ wt[:-1] + wt[-1]
        r = dict(kind=v["kind"], group=v.get("group", ""), share=float(y.mean()),
                 zero_shot_auroc=auroc(S0[te, t], y[te]), probe_auroc=auroc(s, y[te]),
                 probe_ap=avg_precision(s, y[te]), chance_ap=float(y[te].mean()))
        res[k] = r
        if v["kind"] == "technique" or t % 25 == 0:
            print(f"{k:28s} share {r['share']:.3f}  zero-shot {r['zero_shot_auroc']:.3f}  "
                  f"probe {r['probe_auroc']:.3f}  AP {r['probe_ap']:.3f} (chance {r['chance_ap']:.3f})", flush=True)
        wa = logistic(Z, y, w0=wt, iters=6)          # final detector on all images, warm-started
        p = 1 / (1 + np.exp(-s))
        cand = np.quantile(p, np.linspace(0.5, 0.995, 60))
        f1 = [2 * (y[te] & (p >= q)).sum() / max((p >= q).sum() + y[te].sum(), 1) for q in cand]
        thr.append(float(cand[int(np.argmax(f1))]))
        wr = Vt.T @ (wa[:-1] / sd)
        W.append(wr); b.append(wa[-1] - mu @ wr)
        np.savez(cf, w=W[-1], b=b[-1], thr=thr[-1], res=json.dumps(res[k]))
    summ = {}
    for kind in ("technique", "detail"):
        rr = [r for r in res.values() if r["kind"] == kind and "probe_auroc" in r]
        summ[kind] = {m: round(float(np.nanmean([r[m] for r in rr])), 3) for m in ("zero_shot_auroc", "probe_auroc")}
        summ[kind]["n"] = len(rr)
        summ[kind]["probe_auroc>=0.8"] = int(sum(r["probe_auroc"] >= 0.8 for r in rr))
    groups = {}
    for r in res.values():
        if r["kind"] == "detail" and "probe_auroc" in r:
            groups.setdefault(r["group"] or "category", []).append(r["probe_auroc"])
    summ["detail_by_group"] = {g: round(float(np.mean(v)), 3) for g, v in sorted(groups.items())}
    print("\nsummary:", json.dumps(summ, indent=1))
    det = StylingDetector(keys, np.array(W), np.array(b), np.array(thr),
                          labels=[v["label"] for v in vocab], kinds=kinds)
    print("saved detectors ->", det.save())
    out = dict(n_images=int(len(E)), entries=res, summary=summ)
    if os.path.exists("data/embeddings/runway_archive_fashionsiglip.npz"):
        out["runway"] = runway(det, a.write_kg)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def runway(det, write_kg):
    """Prevalence per house and year on the runway archive; optionally into the KG."""
    d = np.load("data/embeddings/runway_archive_fashionsiglip.npz", allow_pickle=True)
    meta = json.loads(str(d["metadata"]))
    P = np.concatenate([det.proba(d["embeddings"][s:s + 4096]) for s in range(0, len(meta), 4096)]).astype(np.float32)
    H = np.array([m["designer"] for m in meta]); Yr = np.array([m.get("year", -1) for m in meta])
    keys, labels = det.keys, det.labels
    sig, rows = {}, []
    base = P.mean(0)
    styl = np.isin(det.kinds, ["technique", "move"])            # signatures from stylist-level entries
    for h in sorted(set(H)):
        m = H == h
        if m.sum() < 300:
            continue
        lift = np.where(styl, P[m].mean(0) / base, 0)
        sig[h] = [(keys[j], round(float(lift[j]), 2)) for j in np.argsort(-lift)[:8] if lift[j] >= 1.3]
        for y in sorted(set(Yr[m])):
            my = m & (Yr == y)
            if y > 0 and my.sum() >= 20:
                s = P[my].mean(0)
                rows += [(keys[j], h, int(y), float(s[j]), int(my.sum()), SOURCE) for j in range(len(keys))]
    for y in sorted(set(Yr)):
        my = Yr == y
        if y > 0 and my.sum() >= 50:
            s = P[my].mean(0)
            rows += [(keys[j], "*", int(y), float(s[j]), int(my.sum()), SOURCE) for j in range(len(keys))]
    print("\nhouse signatures in styling (lift over the archive):")
    for h, s in sig.items():
        print(f"  {h:20s} " + ", ".join(f"{k} ×{v}" for k, v in s))
    if write_kg:
        from fg.kg.schema import canonical_entity
        from fg.kg.store import _default_db_path
        lab = dict(zip(keys, labels))
        con = sqlite3.connect(_default_db_path())
        con.execute("DELETE FROM triples WHERE source = ?", (SOURCE,))
        tr = [(canonical_entity(h), h, "brand", "known_for", canonical_entity(lab[k]), lab[k],
               "garment_feature", SOURCE) for h, s in sig.items() for k, _ in s]
        con.executemany("INSERT OR IGNORE INTO triples (subject_key, subject, subject_type, relation, object_key, "
                        "object, object_type, source) VALUES (?,?,?,?,?,?,?,?)", tr)
        con.executescript("""CREATE TABLE IF NOT EXISTS technique_trend (technique TEXT, house TEXT, year INTEGER,
                             share REAL, n_looks INTEGER, source TEXT, UNIQUE(technique, house, year, source));""")
        con.execute("DELETE FROM technique_trend WHERE source = ?", (SOURCE,))
        con.executemany("INSERT OR REPLACE INTO technique_trend VALUES (?,?,?,?,?,?)", rows)
        con.commit(); con.close()
        print(f"KG: {len(tr)} known_for triples, {len(rows)} technique_trend rows")
    return dict(signatures=sig)


if __name__ == "__main__":
    main()
