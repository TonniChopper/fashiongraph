"""
Context-conditional benchmark, v2 — counterbalanced quads.

Why v2. In v1 each record was (image, context_good, context_bad). A baseline that never looks
at the image and only remembers which phrases tend to be the right answer scores 0.76 on the
easy set and 1.00 on the hard set (there the right answer was always the extreme phrase). The
per-image-scalar control (0.500) was correct but not sufficient.

v2 unit = a quad, as in Winoground:

    image_hi, image_lo, ctx_hi, ctx_lo        e.g. a formal shirt, gym shorts,
                                                   "dressed for a job interview", "dressed for a yoga class"

image_hi suits ctx_hi better than ctx_lo; image_lo the other way round. Every phrase is the
right answer exactly once and the wrong answer exactly once, so:

    per-image scalar (beauty / confound score)   0.500 by construction
    image-blind text prior                        0.500 by construction
    random                                        pair 0.500, text 0.250, image 0.250, group 0.167

Levels
  easy   opposite poles: formal vs athletic, cold vs warm, traditional vs athletic
  hard   adjacent steps of an ordered scale: formal vs casual, casual vs athletic,
         hot vs mild, cold vs mild

Ground truth comes from catalogue metadata (usage, articleType), never from a model.

    python experiments/context_v2.py build     # metadata only -> experiments/out/context_quads.jsonl
    python experiments/context_v2.py eval      # needs FashionSigLIP -> run on the M4
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

QUADS = "experiments/out/context_quads.jsonl"
PRODUCTS = "data/raw/fashion-product-images-small/data/*.parquet"

POOLS = {
    "formal": ["a black-tie gala", "a formal wedding ceremony", "a corporate boardroom meeting", "a job interview",
               "an awards dinner", "an evening at the opera", "a diplomatic reception", "a business conference"],
    "casual": ["a casual weekend brunch", "a relaxed coffee with friends", "a lazy Sunday in town",
               "a casual movie night", "running errands on a Saturday", "a laid-back dinner at a friend's place"],
    "athletic": ["an intense gym workout", "a morning run in the park", "a yoga class", "a game of tennis",
                 "a weekend trail hike", "a basketball match", "a cycling session", "a beach volleyball game"],
    "traditional": ["a traditional wedding celebration", "a cultural festival", "a religious ceremony",
                    "a Diwali celebration", "a family festival gathering", "a temple visit"],
    "hot": ["a hot day at the beach", "a tropical summer holiday", "a poolside afternoon", "an outdoor summer festival",
            "a sweltering city afternoon", "a seaside vacation", "a heatwave afternoon"],
    "mild": ["a mild autumn day", "a cool spring morning", "a breezy overcast afternoon", "a mild day in early autumn",
             "a fresh spring evening"],
    "cold": ["a snowy winter morning", "a freezing winter commute", "a ski trip in the mountains", "a cold December evening",
             "a frosty walk outdoors", "a bitter cold night out", "a winter holiday in the north"],
}
TEMPLATES = ["an outfit for {}", "what you would wear to {}", "dressed for {}", "an outfit suited to {}",
             "clothing appropriate for {}"]

COLD_ART = {"Sweaters", "Sweatshirts", "Jackets", "Coats", "Nehru Jackets", "Rain Jacket"}
HOT_ART = {"Shorts", "Sandals", "Flip Flops", "Swimwear", "Capris", "Sarongs"}
CLASSES = {                                   # class -> predicate on a catalogue row
    "formal": lambda r: r["usage"] == "Formal",
    "athletic": lambda r: r["usage"] == "Sports",
    "traditional": lambda r: r["usage"] == "Ethnic",
    "casual_not_formal": lambda r: r["usage"] == "Casual" and r["articleType"] in {"Tshirts", "Jeans", "Shorts", "Flip Flops", "Capris", "Tops"},
    "casual_not_athletic": lambda r: r["usage"] == "Casual" and r["articleType"] in {"Jeans", "Shirts", "Dresses", "Skirts", "Heels", "Flats"},
    "cold": lambda r: r["articleType"] in COLD_ART,
    "hot": lambda r: r["articleType"] in HOT_ART,
    "mild_not_hot": lambda r: r["usage"] != "Sports" and r["articleType"] in {"Jeans", "Trousers", "Casual Shoes", "Formal Shoes"},
    "mild_not_cold": lambda r: r["usage"] != "Sports" and r["articleType"] in {"Tshirts", "Tops", "Dresses"},
}
BOUNDARIES = [                                # (level, axis, class_hi, pool_hi, class_lo, pool_lo)
    ("easy", "formality", "formal", "formal", "athletic", "athletic"),
    ("easy", "season", "cold", "cold", "hot", "hot"),
    ("easy", "occasion", "traditional", "traditional", "athletic", "athletic"),
    ("hard", "formality", "formal", "formal", "casual_not_formal", "casual"),
    ("hard", "formality", "casual_not_athletic", "casual", "athletic", "athletic"),
    ("hard", "season", "hot", "hot", "mild_not_hot", "mild"),
    ("hard", "season", "cold", "cold", "mild_not_cold", "mild"),
]


def _h(*p):
    return int(hashlib.md5("|".join(map(str, p)).encode()).hexdigest(), 16)


def build(a):
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(glob.glob(a.products)):
        rows += pq.read_table(f, columns=["id", "usage", "articleType", "masterCategory"]).to_pylist()
    rows = [r for r in rows if r["masterCategory"] in ("Apparel", "Footwear")]
    members = {c: sorted((r for r in rows if pred(r)), key=lambda r: _h("order", c, r["id"])) for c, pred in CLASSES.items()}
    quads = []
    for level, axis, chi, phi, clo, plo in BOUNDARIES:
        lo_ids = {r["id"] for r in members[clo]}
        hi = [r for r in members[chi] if r["id"] not in lo_ids]      # an item is never on both sides
        n = min(len(hi), len(members[clo]), a.per_boundary)
        for q in range(n):
            rh, rl = hi[q], members[clo][q]
            key = f"{level}/{chi}|{clo}/{q}"
            tmpl = TEMPLATES[_h(key, "t") % len(TEMPLATES)]           # same template on both sides
            quads.append(dict(
                quad=key, level=level, axis=axis, boundary=f"{chi} vs {clo}",
                image_hi=f"fpi:{rh['id']}", image_lo=f"fpi:{rl['id']}",
                ctx_hi=tmpl.format(POOLS[phi][_h(key, "hi") % len(POOLS[phi])]),
                ctx_lo=tmpl.format(POOLS[plo][_h(key, "lo") % len(POOLS[plo])]),
                cue_hi=f"{rh['usage']}/{rh['articleType']}", cue_lo=f"{rl['usage']}/{rl['articleType']}"))
        print(f"{level:5s} {axis:10s} {chi:20s} vs {clo:20s} {n:5d} quads")
    os.makedirs(os.path.dirname(a.quads) or ".", exist_ok=True)
    with open(a.quads, "w") as fh:
        for q in quads:
            fh.write(json.dumps(q) + "\n")
    # the image-blind check, on the flattened (image, good, bad) view
    flat = [(q["ctx_hi"], q["ctx_lo"]) for q in quads] + [(q["ctx_lo"], q["ctx_hi"]) for q in quads]
    good, bad = defaultdict(int), defaultdict(int)
    for g, b in flat:
        good[g] += 1; bad[b] += 1
    worst = max(abs(good[s] - bad[s]) for s in set(good) | set(bad))
    print(f"{len(quads)} quads, {len({q['image_hi'] for q in quads} | {q['image_lo'] for q in quads})} images, "
          f"{len(set(good) | set(bad))} distinct phrases; every phrase is right as often as wrong (max imbalance {worst})")
    print(f"wrote {a.quads}")


def metrics(S):
    """S[:, 0..3] = s(hi,ctx_hi), s(hi,ctx_lo), s(lo,ctx_hi), s(lo,ctx_lo)."""
    hh, hl, lh, ll = S.T
    t_hi, t_lo = hh > hl, ll > lh                 # pick the context for each image
    i_hi, i_lo = hh > lh, ll > hl                 # pick the image for each context
    return dict(pair=float((t_hi.mean() + t_lo.mean()) / 2), text=float((t_hi & t_lo).mean()),
                image=float((i_hi & i_lo).mean()), group=float((t_hi & t_lo & i_hi & i_lo).mean()), n=int(len(S)))


def evaluate(a):
    from fpi_loader import load_fpi_images
    from fg.vision.embedder import FashionEmbedder
    quads = [json.loads(l) for l in open(a.quads)]
    ids = sorted({q[k][4:] for q in quads for k in ("image_hi", "image_lo")})
    print(f"{len(quads)} quads; decoding {len(ids)} product images from parquet…")
    imgs = load_fpi_images(ids, a.products)
    quads = [q for q in quads if q["image_hi"][4:] in imgs and q["image_lo"][4:] in imgs]
    emb = FashionEmbedder()
    ids = sorted({q[k][4:] for q in quads for k in ("image_hi", "image_lo")})
    iv = dict(zip(ids, emb.encode_images([imgs[i] for i in ids], batch_size=64)))
    ctxs = sorted({q[k] for q in quads for k in ("ctx_hi", "ctx_lo")})
    tv = dict(zip(ctxs, emb.encode_texts(ctxs)))
    S = np.array([[iv[q["image_hi"][4:]] @ tv[q["ctx_hi"]], iv[q["image_hi"][4:]] @ tv[q["ctx_lo"]],
                   iv[q["image_lo"][4:]] @ tv[q["ctx_hi"]], iv[q["image_lo"][4:]] @ tv[q["ctx_lo"]]] for q in quads])
    # controls, computed rather than asserted
    Iall = np.stack(list(iv.values())); bias = {c: float((Iall @ tv[c]).mean()) for c in ctxs}       # image-blind text prior
    Sb = np.array([[bias[q["ctx_hi"]], bias[q["ctx_lo"]], bias[q["ctx_hi"]], bias[q["ctx_lo"]]] for q in quads])
    res = {"n_quads": len(quads), "controls": {"text_prior_pair": metrics(Sb)["pair"], "per_image_scalar_pair": 0.5,
                                               "random": dict(pair=0.5, text=0.25, image=0.25, group=1 / 6)}, "by": {}}
    print("\n" + "=" * 104)
    print(f"{'':52s} {'n':>6s} {'pair':>7s} {'text':>7s} {'image':>7s} {'group':>7s}")
    print(f"{'random':52s} {'':>6s} {0.5:>7.3f} {0.25:>7.3f} {0.25:>7.3f} {1 / 6:>7.3f}")
    print(f"{'image-blind text prior (measured)':52s} {len(quads):>6d} {metrics(Sb)['pair']:>7.3f} {metrics(Sb)['text']:>7.3f}")
    groups = [("ALL", lambda q: True)] + [(lv, lambda q, lv=lv: q["level"] == lv) for lv in ("easy", "hard")]
    groups += [(f"{lv} / {b}", lambda q, lv=lv, b=b: q["level"] == lv and q["boundary"] == b)
               for lv in ("easy", "hard") for b in sorted({q["boundary"] for q in quads if q["level"] == lv})]
    for name, f in groups:
        m = np.array([f(q) for q in quads])
        if m.any():
            r = metrics(S[m]); res["by"][name] = r
            print(f"{'FashionSigLIP  ' + name:52s} {r['n']:>6d} {r['pair']:>7.3f} {r['text']:>7.3f} {r['image']:>7.3f} {r['group']:>7.3f}")
    print("=" * 104)
    print("pair = per-image accuracy (comparable to v1); text/image/group = both sides of a quad correct.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out.replace(".json", "_scores.npz"), S=S, quad=np.array([q["quad"] for q in quads]))
    print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "eval"])
    ap.add_argument("--products", default=PRODUCTS)
    ap.add_argument("--quads", default=QUADS)
    ap.add_argument("--per-boundary", type=int, default=600)
    ap.add_argument("--out", default="experiments/out/context_v2_results.json")
    a = ap.parse_args()
    (build if a.mode == "build" else evaluate)(a)


if __name__ == "__main__":
    main()
